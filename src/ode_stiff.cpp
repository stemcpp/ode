#include "stem/ode.h"
#include "events_internal.hpp"

#include "keel/linalg.h"

namespace stem::ode {

using keel::ArenaTemp;
using keel::as;
using keel::Error;
using keel::ErrorCode;
using keel::is_finite;
using keel::Limits;
using keel::max;
using keel::min;
using keel::swap;

namespace {

using detail::append_ode_row;
using detail::compute_num_jac;
using detail::compute_ode_initial_step;
using detail::emit_accepted_step;
using detail::EventTracker;
using detail::finalize_ode_colmajor;
using detail::hermite_deriv;
using detail::hermite_interp;
using detail::rms_weighted;
using detail::validate_ode_inputs;

[[nodiscard]] bool factor_iter_matrix(ArrayRef<f64> jac, f64 gamma, usize d,
                                      Array<f64>& lu, Array<i32>& piv) noexcept {
    for (usize j = 0; j < d; ++j) {
        for (usize i = 0; i < d; ++i) {
            f64 v = -gamma * jac[j * d + i];
            if (i == j) v += 1.0;
            lu[j * d + i] = v;
        }
    }
    const Error err = keel::linalg::lu_factor(
        MutMatRef<f64>(MutArrayRef<f64>(lu.data(), d * d), d, d),
        MutArrayRef<i32>(piv.data(), d));
    return err.is_ok();
}

[[nodiscard]] bool solve_iter_matrix(ArrayRef<f64> lu, ArrayRef<i32> piv, usize d,
                                     MutArrayRef<f64> rhs_vec) noexcept {
    const Error err = keel::linalg::lu_solve(
        MatRef<f64>(lu, d, d), piv, rhs_vec);
    return err.is_ok();
}

[[nodiscard]] bool all_finite(ArrayRef<f64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite(v[i])) return false;
    }
    return true;
}

template <typename EvalFn>
[[nodiscard]] bool run_modified_newton(
    EvalFn&& eval_residual_rhs,
    ArrayRef<f64> lu, ArrayRef<i32> piv, usize d,
    ArrayRef<f64> y_scale_ref, const Options& opts, f64 newton_tol,
    Array<f64>& ycur, Array<f64>& fcur, Array<f64>& rhs_vec,
    usize& num_fevals, bool& out_cancelled) {
    out_cancelled = false;
    f64 prev_ndel = 0.0;
    for (i32 it = 0; it < 4; ++it) {
        ++num_fevals;
        if (!eval_residual_rhs(ArrayRef<f64>(ycur.data(), d), fcur, rhs_vec)) {
            out_cancelled = true;
            return false;
        }
        if (!solve_iter_matrix(lu, piv, d, MutArrayRef<f64>(rhs_vec.data(), d))) {
            return false;
        }
        for (usize i = 0; i < d; ++i) {
            ycur[i] += rhs_vec[i];
        }
        if (!all_finite(ArrayRef<f64>(ycur.data(), d))) return false;
        const f64 ndel = rms_weighted(ArrayRef<f64>(rhs_vec.data(), d),
                                      y_scale_ref,
                                      ArrayRef<f64>(ycur.data(), d), opts);
        if (!is_finite(ndel)) return false;
        if (it == 0 && ndel <= newton_tol) return true;
        if (it > 0) {
            const f64 rate = (prev_ndel > 0.0) ? (ndel / prev_ndel) : 0.0;
            if (rate >= 1.0) return false;
            if (ndel * rate / max(1.0 - rate, 1e-12) <= newton_tol) return true;
        }
        prev_ndel = ndel;
    }
    return false;
}

} // namespace

// ============================================================================
// ode23s (Modified Rosenbrock 2(3))
// ============================================================================

Result<Solution> ode23s(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
                        Allocator* alloc) {
    f64 dir = 1.0;
    KEEL_TRY(validate_ode_inputs(rhs, tspan, y0, opts, dir));

    Solution sol(alloc);
    sol.dim = y0.size();

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> y(d, salloc), f0(d, salloc), f1(d, salloc), f2(d, salloc);
    Array<f64> dfdt(d, salloc), k1(d, salloc), k2(d, salloc), k3(d, salloc);
    Array<f64> ytmp(d, salloc), ynew(d, salloc), er(d, salloc), yint(d, salloc);
    Array<f64> jac(d * d, 0.0, salloc), lu(d * d, 0.0, salloc);
    Array<i32> piv(d, i32{0}, salloc);

    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(f0.data(), d))) {
        return ErrorCode::Cancelled;
    }

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(f0.data(), d), opts, 1.0 / 3.0, ytmp, f1,
                                  sol.num_fevals, h)) {
        return ErrorCode::Cancelled;
    }

    EventTracker events(salloc);
    if (!events.init(opts.events, t0, ArrayRef<f64>(y.data(), d))) {
        return ErrorCode::Cancelled;
    }

    Array<f64> y_rows(salloc);
    Array<f64> yp_rows(salloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    yp_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_ode_row(y_rows, ArrayRef<f64>(y.data(), d));
    append_ode_row(yp_rows, ArrayRef<f64>(f0.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    const f64 d_ros = 1.0 / (2.0 + keel::kSqrt2);
    const f64 e32 = 6.0 + keel::kSqrt2;
    const f64 sqrt_eps = keel::sqrt(Limits<f64>::kEpsilon);

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;
    bool have_jac = false;

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        f64 trial_h = min(h, min(dist_to_end, opts.max_step));
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);
        const f64 tnew = hitting_end ? tf : (t + dh);

        if (!have_jac) {
            if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                                 ytmp, f1, jac, sol.num_fevals)) {
                return ErrorCode::Cancelled;
            }
            f64 dt = dir * sqrt_eps * max(keel::abs(t), 1.0);
            if (dir > 0.0 ? (t + dt > tf) : (t + dt < tf)) {
                dt = -dt;
            }
            const f64 t_pert = t + dt;
            const f64 actual_dt = t_pert - t;
            ++sol.num_fevals;
            if (!rhs(t_pert, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(f1.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) {
                dfdt[i] = (actual_dt != 0.0) ? ((f1[i] - f0[i]) / actual_dt) : 0.0;
            }
            have_jac = true;
        }

        const f64 gamma = dh * d_ros;
        if (!factor_iter_matrix(ArrayRef<f64>(jac.data(), d * d), gamma, d, lu, piv)) {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            h = trial_h * 0.5;
            if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
            continue;
        }

        for (usize i = 0; i < d; ++i) k1[i] = f0[i] + gamma * dfdt[i];
        bool ok = solve_iter_matrix(ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d),
                                    d, MutArrayRef<f64>(k1.data(), d));
        if (ok) {
            for (usize i = 0; i < d; ++i) ytmp[i] = y[i] + 0.5 * dh * k1[i];
            ++sol.num_fevals;
            if (!rhs(t + 0.5 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(f1.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) k2[i] = f1[i] - k1[i];
            ok = solve_iter_matrix(ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d),
                                   d, MutArrayRef<f64>(k2.data(), d));
        }
        if (ok) {
            for (usize i = 0; i < d; ++i) {
                k2[i] += k1[i];
                ynew[i] = y[i] + dh * k2[i];
            }
            ++sol.num_fevals;
            if (!rhs(tnew, ArrayRef<f64>(ynew.data(), d), MutArrayRef<f64>(f2.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) {
                k3[i] = f2[i] - e32 * (k2[i] - f1[i]) - 2.0 * (k1[i] - f0[i]) + gamma * dfdt[i];
            }
            ok = solve_iter_matrix(ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d),
                                   d, MutArrayRef<f64>(k3.data(), d));
        }

        f64 err_norm = Limits<f64>::infinity();
        if (ok && all_finite(ArrayRef<f64>(ynew.data(), d)) &&
            all_finite(ArrayRef<f64>(f2.data(), d)) &&
            all_finite(ArrayRef<f64>(k3.data(), d))) {
            for (usize i = 0; i < d; ++i) {
                er[i] = (dh / 6.0) * (k1[i] - 2.0 * k2[i] + k3[i]);
            }
            err_norm = rms_weighted(ArrayRef<f64>(er.data(), d), ArrayRef<f64>(y.data(), d),
                                    ArrayRef<f64>(ynew.data(), d), opts);
        }

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_interp(theta, dh, ArrayRef<f64>(y.data(), d),
                               ArrayRef<f64>(ynew.data(), d),
                               ArrayRef<f64>(f0.data(), d), ArrayRef<f64>(f2.data(), d), out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_deriv(theta, dh, ArrayRef<f64>(y.data(), d),
                              ArrayRef<f64>(ynew.data(), d),
                              ArrayRef<f64>(f0.data(), d), ArrayRef<f64>(f2.data(), d), out);
            };

            f64 term_t = 0.0;
            Array<f64> term_y(salloc);
            if (!events.detect_step(opts.events, t, dh, d, ArrayRef<f64>(ynew.data(), d),
                                    interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
                return ErrorCode::Cancelled;
            }

            emit_accepted_step(
                emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
                ArrayRef<f64>(term_y.data(), term_y.size()), t, tnew, dh, hitting_end, d,
                ArrayRef<f64>(ynew.data(), d), ArrayRef<f64>(f2.data(), d),
                interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

            t = terminated ? term_t : tnew;
            if (terminated) {
                for (usize i = 0; i < d; ++i) y[i] = term_y[i];
                break;
            }
            swap(y, ynew);
            swap(f0, f2);
            have_jac = false;
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.8 * keel::pow(1.0 / err_norm, 1.0 / 3.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            f64 fac = is_finite(err_norm) ? (0.8 * keel::pow(1.0 / err_norm, 1.0 / 3.0)) : 0.2;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
        }
    }

    if (!terminated && (dir > 0.0 ? (t < tf) : (t > tf))) {
        return ErrorCode::NotConverged;
    }

    finalize_ode_colmajor(y_rows, sol.t.size(), d, sol.y);
    finalize_ode_colmajor(yp_rows, sol.t.size(), d, sol.yp);
    finalize_ode_colmajor(events.ye_rows, sol.te.size(), d, sol.ye);
    return sol;
}

// ============================================================================
// ode23t (Trapezoidal rule with free interpolant)
// ============================================================================

Result<Solution> ode23t(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
                        Allocator* alloc) {
    f64 dir = 1.0;
    KEEL_TRY(validate_ode_inputs(rhs, tspan, y0, opts, dir));

    Solution sol(alloc);
    sol.dim = y0.size();

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> y(d, salloc), f0(d, salloc), f_prev(d, salloc), f_mid(d, salloc);
    Array<f64> ynew(d, salloc), fnew(d, salloc), rhs_vec(d, salloc), er(d, salloc);
    Array<f64> ytmp(d, salloc), yint(d, salloc);
    Array<f64> jac(d * d, 0.0, salloc), lu(d * d, 0.0, salloc);
    Array<i32> piv(d, i32{0}, salloc);

    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(f0.data(), d))) {
        return ErrorCode::Cancelled;
    }

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(f0.data(), d), opts, 1.0 / 3.0, ytmp, fnew,
                                  sol.num_fevals, h)) {
        return ErrorCode::Cancelled;
    }

    if (!compute_num_jac(rhs, t0, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                         ytmp, fnew, jac, sol.num_fevals)) {
        return ErrorCode::Cancelled;
    }
    bool j_current = true;
    bool have_lu = false;
    f64 gamma_lu = 0.0;

    EventTracker events(salloc);
    if (!events.init(opts.events, t0, ArrayRef<f64>(y.data(), d))) {
        return ErrorCode::Cancelled;
    }

    Array<f64> y_rows(salloc);
    Array<f64> yp_rows(salloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    yp_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_ode_row(y_rows, ArrayRef<f64>(y.data(), d));
    append_ode_row(yp_rows, ArrayRef<f64>(f0.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;
    bool have_prev = false;
    f64 s_prev = 0.0;

    const f64 newton_tol = max(10.0 * Limits<f64>::kEpsilon / opts.rel_tol, min(0.03, keel::sqrt(opts.rel_tol)));

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        const f64 trial_h = min(h, min(dist_to_end, opts.max_step));
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);
        const f64 tnew = hitting_end ? tf : (t + dh);
        const f64 gamma = 0.5 * dh;

        if (!have_lu || keel::abs((gamma - gamma_lu) / gamma) > 0.25) {
            if (!factor_iter_matrix(ArrayRef<f64>(jac.data(), d * d), gamma, d, lu, piv)) {
                if (!j_current) {
                    if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                                         ytmp, fnew, jac, sol.num_fevals)) {
                        return ErrorCode::Cancelled;
                    }
                    j_current = true;
                }
                if (!factor_iter_matrix(ArrayRef<f64>(jac.data(), d * d), gamma, d, lu, piv)) {
                    h = trial_h * 0.5;
                    ++failed_in_a_row;
                    if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
                    continue;
                }
            }
            gamma_lu = gamma;
            have_lu = true;
        }

        if (have_prev && keel::abs(s_prev) > 1e-300) {
            const f64 ratio = 0.5 * dh / s_prev;
            for (usize i = 0; i < d; ++i) {
                ynew[i] = y[i] + dh * (f0[i] + ratio * (f0[i] - f_prev[i]));
            }
            if (!all_finite(ArrayRef<f64>(ynew.data(), d))) {
                for (usize i = 0; i < d; ++i) ynew[i] = y[i] + dh * f0[i];
            }
        } else {
            for (usize i = 0; i < d; ++i) ynew[i] = y[i] + dh * f0[i];
        }

        bool cancelled = false;
        const bool got_newton = run_modified_newton(
            [&](ArrayRef<f64> y_cand, Array<f64>& f_cand, Array<f64>& res_out) -> bool {
                if (!rhs(tnew, y_cand, MutArrayRef<f64>(f_cand.data(), d))) return false;
                for (usize i = 0; i < d; ++i) {
                    res_out[i] = y[i] - y_cand[i] + gamma * (f0[i] + f_cand[i]);
                }
                return true;
            },
            ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d), d,
            ArrayRef<f64>(y.data(), d), opts, newton_tol,
            ynew, fnew, rhs_vec, sol.num_fevals, cancelled);
        if (cancelled) return ErrorCode::Cancelled;

        if (!got_newton) {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            if (!j_current) {
                if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                                     ytmp, fnew, jac, sol.num_fevals)) {
                    return ErrorCode::Cancelled;
                }
                j_current = true;
                have_lu = false;
            } else {
                h = trial_h * 0.3;
                have_lu = false;
                if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                    return ErrorCode::NotConverged;
                }
            }
            continue;
        }

        ++sol.num_fevals;
        if (!rhs(tnew, ArrayRef<f64>(ynew.data(), d), MutArrayRef<f64>(fnew.data(), d))) {
            return ErrorCode::Cancelled;
        }

        if (have_prev && keel::abs(dh + s_prev) > 1e-300) {
            const f64 scale = (dh * dh * dh) / (6.0 * (dh + s_prev));
            for (usize i = 0; i < d; ++i) {
                er[i] = scale * ((fnew[i] - f0[i]) / dh - (f0[i] - f_prev[i]) / s_prev);
            }
        } else {
            for (usize i = 0; i < d; ++i) {
                ytmp[i] = 0.5 * (y[i] + ynew[i]) - (dh / 8.0) * (fnew[i] - f0[i]);
            }
            ++sol.num_fevals;
            if (!rhs(t + 0.5 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(f_mid.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) {
                er[i] = (dh / 3.0) * (2.0 * f_mid[i] - f0[i] - fnew[i]);
            }
        }

        const f64 err_norm = rms_weighted(ArrayRef<f64>(er.data(), d), ArrayRef<f64>(y.data(), d),
                                          ArrayRef<f64>(ynew.data(), d), opts);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_interp(theta, dh, ArrayRef<f64>(y.data(), d),
                               ArrayRef<f64>(ynew.data(), d),
                               ArrayRef<f64>(f0.data(), d), ArrayRef<f64>(fnew.data(), d), out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_deriv(theta, dh, ArrayRef<f64>(y.data(), d),
                              ArrayRef<f64>(ynew.data(), d),
                              ArrayRef<f64>(f0.data(), d), ArrayRef<f64>(fnew.data(), d), out);
            };

            f64 term_t = 0.0;
            Array<f64> term_y(salloc);
            if (!events.detect_step(opts.events, t, dh, d, ArrayRef<f64>(ynew.data(), d),
                                    interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
                return ErrorCode::Cancelled;
            }

            emit_accepted_step(
                emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
                ArrayRef<f64>(term_y.data(), term_y.size()), t, tnew, dh, hitting_end, d,
                ArrayRef<f64>(ynew.data(), d), ArrayRef<f64>(fnew.data(), d),
                interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

            t = terminated ? term_t : tnew;
            if (terminated) {
                for (usize i = 0; i < d; ++i) y[i] = term_y[i];
                break;
            }
            for (usize i = 0; i < d; ++i) f_prev[i] = f0[i];
            s_prev = dh;
            have_prev = true;
            swap(y, ynew);
            swap(f0, fnew);
            j_current = false;
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            f64 fac = is_finite(err_norm) ? (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
        }
    }

    if (!terminated && (dir > 0.0 ? (t < tf) : (t > tf))) {
        return ErrorCode::NotConverged;
    }

    finalize_ode_colmajor(y_rows, sol.t.size(), d, sol.y);
    finalize_ode_colmajor(yp_rows, sol.t.size(), d, sol.yp);
    finalize_ode_colmajor(events.ye_rows, sol.te.size(), d, sol.ye);
    return sol;
}

// ============================================================================
// ode23tb (TR-BDF2 stiff solver)
// ============================================================================

Result<Solution> ode23tb(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
                         Allocator* alloc) {
    f64 dir = 1.0;
    KEEL_TRY(validate_ode_inputs(rhs, tspan, y0, opts, dir));

    Solution sol(alloc);
    sol.dim = y0.size();

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> y(d, salloc), f0(d, salloc), y_gam(d, salloc), f_gam(d, salloc);
    Array<f64> base_bdf(d, salloc), ynew(d, salloc), fnew(d, salloc);
    Array<f64> rhs_vec(d, salloc), er(d, salloc), ytmp(d, salloc), yint(d, salloc);
    Array<f64> jac(d * d, 0.0, salloc), lu(d * d, 0.0, salloc);
    Array<i32> piv(d, i32{0}, salloc);

    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(f0.data(), d))) {
        return ErrorCode::Cancelled;
    }

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(f0.data(), d), opts, 1.0 / 3.0, ytmp, fnew,
                                  sol.num_fevals, h)) {
        return ErrorCode::Cancelled;
    }

    if (!compute_num_jac(rhs, t0, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                         ytmp, fnew, jac, sol.num_fevals)) {
        return ErrorCode::Cancelled;
    }
    bool j_current = true;
    bool have_lu = false;
    f64 alpha_lu = 0.0;

    EventTracker events(salloc);
    if (!events.init(opts.events, t0, ArrayRef<f64>(y.data(), d))) {
        return ErrorCode::Cancelled;
    }

    Array<f64> y_rows(salloc);
    Array<f64> yp_rows(salloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    yp_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_ode_row(y_rows, ArrayRef<f64>(y.data(), d));
    append_ode_row(yp_rows, ArrayRef<f64>(f0.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    const f64 gam = 2.0 - keel::kSqrt2;
    const f64 d_tb = 0.5 * gam;
    const f64 w1 = 1.0 / (gam * (2.0 - gam));
    const f64 w0 = ((1.0 - gam) * (1.0 - gam)) / (gam * (2.0 - gam));

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;

    const f64 newton_tol = max(10.0 * Limits<f64>::kEpsilon / opts.rel_tol, min(0.03, keel::sqrt(opts.rel_tol)));

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        const f64 trial_h = min(h, min(dist_to_end, opts.max_step));
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);
        const f64 t_gam = t + gam * dh;
        const f64 tnew = hitting_end ? tf : (t + dh);
        const f64 alpha = d_tb * dh;

        if (!have_lu || keel::abs((alpha - alpha_lu) / alpha) > 0.25) {
            if (!factor_iter_matrix(ArrayRef<f64>(jac.data(), d * d), alpha, d, lu, piv)) {
                if (!j_current) {
                    if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                                         ytmp, fnew, jac, sol.num_fevals)) {
                        return ErrorCode::Cancelled;
                    }
                    j_current = true;
                }
                if (!factor_iter_matrix(ArrayRef<f64>(jac.data(), d * d), alpha, d, lu, piv)) {
                    h = trial_h * 0.5;
                    ++failed_in_a_row;
                    if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
                    continue;
                }
            }
            alpha_lu = alpha;
            have_lu = true;
        }

        // Stage 1: Trapezoidal step to t + gam * dh.
        for (usize i = 0; i < d; ++i) y_gam[i] = y[i] + gam * dh * f0[i];

        bool cancelled = false;
        bool got_newton = run_modified_newton(
            [&](ArrayRef<f64> y_cand, Array<f64>& f_cand, Array<f64>& res_out) -> bool {
                if (!rhs(t_gam, y_cand, MutArrayRef<f64>(f_cand.data(), d))) return false;
                for (usize i = 0; i < d; ++i) {
                    res_out[i] = y[i] - y_cand[i] + alpha * (f0[i] + f_cand[i]);
                }
                return true;
            },
            ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d), d,
            ArrayRef<f64>(y.data(), d), opts, newton_tol,
            y_gam, f_gam, rhs_vec, sol.num_fevals, cancelled);
        if (cancelled) return ErrorCode::Cancelled;

        if (got_newton) {
            ++sol.num_fevals;
            if (!rhs(t_gam, ArrayRef<f64>(y_gam.data(), d), MutArrayRef<f64>(f_gam.data(), d))) {
                return ErrorCode::Cancelled;
            }
            // Stage 2: BDF2 step from (t, t + gam*dh) to t + dh.
            for (usize i = 0; i < d; ++i) {
                base_bdf[i] = w1 * y_gam[i] - w0 * y[i];
                ynew[i] = y_gam[i] + (1.0 - gam) * dh * f_gam[i];
            }
            got_newton = run_modified_newton(
                [&](ArrayRef<f64> y_cand, Array<f64>& f_cand, Array<f64>& res_out) -> bool {
                    if (!rhs(tnew, y_cand, MutArrayRef<f64>(f_cand.data(), d))) return false;
                    for (usize i = 0; i < d; ++i) {
                        res_out[i] = base_bdf[i] - y_cand[i] + alpha * f_cand[i];
                    }
                    return true;
                },
                ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d), d,
                ArrayRef<f64>(y.data(), d), opts, newton_tol,
                ynew, fnew, rhs_vec, sol.num_fevals, cancelled);
            if (cancelled) return ErrorCode::Cancelled;
        }

        if (!got_newton) {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            if (!j_current) {
                if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(f0.data(), d),
                                     ytmp, fnew, jac, sol.num_fevals)) {
                    return ErrorCode::Cancelled;
                }
                j_current = true;
                have_lu = false;
            } else {
                h = trial_h * 0.3;
                have_lu = false;
                if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                    return ErrorCode::NotConverged;
                }
            }
            continue;
        }

        ++sol.num_fevals;
        if (!rhs(tnew, ArrayRef<f64>(ynew.data(), d), MutArrayRef<f64>(fnew.data(), d))) {
            return ErrorCode::Cancelled;
        }

        // Filtered Hosea-Shampine error estimate: M * er = (dh/3) * ((1-gam)*f0 - f_gam + gam*fnew).
        for (usize i = 0; i < d; ++i) {
            er[i] = (dh / 3.0) * ((1.0 - gam) * f0[i] - f_gam[i] + gam * fnew[i]);
        }
        f64 err_norm = Limits<f64>::infinity();
        if (solve_iter_matrix(ArrayRef<f64>(lu.data(), d * d), ArrayRef<i32>(piv.data(), d),
                              d, MutArrayRef<f64>(er.data(), d))) {
            err_norm = rms_weighted(ArrayRef<f64>(er.data(), d), ArrayRef<f64>(y.data(), d),
                                    ArrayRef<f64>(ynew.data(), d), opts);
        }

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_interp(theta, dh, ArrayRef<f64>(y.data(), d),
                               ArrayRef<f64>(ynew.data(), d),
                               ArrayRef<f64>(f0.data(), d), ArrayRef<f64>(fnew.data(), d), out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_deriv(theta, dh, ArrayRef<f64>(y.data(), d),
                              ArrayRef<f64>(ynew.data(), d),
                              ArrayRef<f64>(f0.data(), d), ArrayRef<f64>(fnew.data(), d), out);
            };

            f64 term_t = 0.0;
            Array<f64> term_y(salloc);
            if (!events.detect_step(opts.events, t, dh, d, ArrayRef<f64>(ynew.data(), d),
                                    interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
                return ErrorCode::Cancelled;
            }

            emit_accepted_step(
                emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
                ArrayRef<f64>(term_y.data(), term_y.size()), t, tnew, dh, hitting_end, d,
                ArrayRef<f64>(ynew.data(), d), ArrayRef<f64>(fnew.data(), d),
                interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

            t = terminated ? term_t : tnew;
            if (terminated) {
                for (usize i = 0; i < d; ++i) y[i] = term_y[i];
                break;
            }
            swap(y, ynew);
            swap(f0, fnew);
            j_current = false;
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            f64 fac = is_finite(err_norm) ? (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
        }
    }

    if (!terminated && (dir > 0.0 ? (t < tf) : (t > tf))) {
        return ErrorCode::NotConverged;
    }

    finalize_ode_colmajor(y_rows, sol.t.size(), d, sol.y);
    finalize_ode_colmajor(yp_rows, sol.t.size(), d, sol.yp);
    finalize_ode_colmajor(events.ye_rows, sol.te.size(), d, sol.ye);
    return sol;
}

} // namespace stem::ode
