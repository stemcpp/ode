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

namespace {

using detail::append_ode_row;
using detail::atol_at;
using detail::emit_accepted_step;
using detail::EventTracker;
using detail::finalize_ode_colmajor;
using detail::hermite_deriv;
using detail::hermite_interp;
using detail::rms_weighted;
using detail::validate_options_and_dim;

[[nodiscard]] f64 l2_norm(ArrayRef<f64> v) noexcept {
    f64 sum = 0.0;
    for (usize i = 0; i < v.size(); ++i) {
        sum += v[i] * v[i];
    }
    return keel::sqrt(sum);
}

[[nodiscard]] bool all_finite(ArrayRef<f64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite(v[i])) return false;
    }
    return true;
}

[[nodiscard]] f64 min_atol(ArrayRef<f64> abs_tol, usize d) noexcept {
    f64 m = atol_at(abs_tol, 0);
    if (abs_tol.size() > 1) {
        for (usize i = 1; i < d; ++i) {
            m = min(m, atol_at(abs_tol, i));
        }
    }
    return m;
}

} // namespace

// ============================================================================
// decic (Consistent Initial Conditions for Implicit ODE/DAE)
// ============================================================================

Result<DecicResult> decic(ImplicitRhsFn fn, f64 t0,
                          ArrayRef<f64> y0, ArrayRef<u8> fixed_y0,
                          ArrayRef<f64> yp0, ArrayRef<u8> fixed_yp0,
                          const Options& opts, Allocator* alloc) {
    if (fn.empty() || !is_finite(t0)) return ErrorCode::InvalidArgument;
    const usize d = y0.size();
    KEEL_TRY(validate_options_and_dim(d, opts));
    if (yp0.size() != d) return ErrorCode::InvalidArgument;
    if (!fixed_y0.empty() && fixed_y0.size() != d) return ErrorCode::InvalidArgument;
    if (!fixed_yp0.empty() && fixed_yp0.size() != d) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < d; ++i) {
        if (!is_finite(y0[i]) || !is_finite(yp0[i])) return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<usize> free_y(salloc);
    Array<usize> free_yp(salloc);
    for (usize i = 0; i < d; ++i) {
        const u8 fy = fixed_y0.empty() ? u8{0} : fixed_y0[i];
        const u8 fyp = fixed_yp0.empty() ? u8{0} : fixed_yp0[i];
        if (fy == 0) free_y.push_back(i);
        if (fyp == 0) free_yp.push_back(i);
    }
    const usize ny = free_y.size();
    const usize nyp = free_yp.size();
    const usize nf = ny + nyp;

    DecicResult out(alloc);
    out.y0_mod.resize(d);
    out.yp0_mod.resize(d);
    for (usize i = 0; i < d; ++i) {
        out.y0_mod[i] = y0[i];
        out.yp0_mod[i] = yp0[i];
    }

    Array<f64> r(d, salloc), rt(d, salloc), neg_r(d, salloc);
    Array<f64> yt(d, salloc), ypt(d, salloc), yn(d, salloc), ypn(d, salloc);
    if (!fn(t0, ArrayRef<f64>(out.y0_mod.data(), d), ArrayRef<f64>(out.yp0_mod.data(), d),
            MutArrayRef<f64>(r.data(), d))) {
        return ErrorCode::Cancelled;
    }
    out.resnorm = l2_norm(ArrayRef<f64>(r.data(), d));
    if (!is_finite(out.resnorm)) return ErrorCode::NotConverged;

    const f64 tol = max(1e-13, min(min_atol(opts.abs_tol, d), opts.rel_tol) * 1e-6);
    if (nf == 0 || out.resnorm <= tol) {
        return out;
    }

    Array<f64> jac(d * nf, 0.0, salloc);
    Array<f64> dz(nf, 0.0, salloc);

    for (i32 iter = 0; iter < 50; ++iter) {
        for (usize i = 0; i < d; ++i) {
            yt[i] = out.y0_mod[i];
            ypt[i] = out.yp0_mod[i];
        }

        for (usize k = 0; k < ny; ++k) {
            const usize idx = free_y[k];
            const f64 h = max(1e-8, 1e-8 * keel::abs(out.y0_mod[idx]));
            const f64 saved = yt[idx];
            yt[idx] = saved + h;
            const f64 actual_h = yt[idx] - saved;
            if (!fn(t0, ArrayRef<f64>(yt.data(), d), ArrayRef<f64>(out.yp0_mod.data(), d),
                    MutArrayRef<f64>(rt.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) {
                jac[k * d + i] = (rt[i] - r[i]) / actual_h;
            }
            yt[idx] = saved;
        }

        for (usize k = 0; k < nyp; ++k) {
            const usize idx = free_yp[k];
            const f64 h = max(1e-8, 1e-8 * keel::abs(out.yp0_mod[idx]));
            const f64 saved = ypt[idx];
            ypt[idx] = saved + h;
            const f64 actual_h = ypt[idx] - saved;
            if (!fn(t0, ArrayRef<f64>(out.y0_mod.data(), d), ArrayRef<f64>(ypt.data(), d),
                    MutArrayRef<f64>(rt.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) {
                jac[(ny + k) * d + i] = (rt[i] - r[i]) / actual_h;
            }
            ypt[idx] = saved;
        }

        for (usize i = 0; i < d; ++i) neg_r[i] = -r[i];

        bool solved = false;
        if (nf == d) {
            const Error err = keel::linalg::solve(
                MatRef<f64>(ArrayRef<f64>(jac.data(), d * nf), d, nf),
                ArrayRef<f64>(neg_r.data(), d),
                MutArrayRef<f64>(dz.data(), nf), salloc);
            solved = err.is_ok();
        }
        if (!solved) {
            const Result<usize> ls_res = keel::linalg::lstsq_svd(
                MatRef<f64>(ArrayRef<f64>(jac.data(), d * nf), d, nf),
                ArrayRef<f64>(neg_r.data(), d),
                MutArrayRef<f64>(dz.data(), nf), {}, salloc);
            solved = ls_res.is_ok();
        }
        if (!solved || !all_finite(ArrayRef<f64>(dz.data(), nf))) break;

        f64 alpha = 1.0;
        bool improved = false;
        for (i32 bt = 0; bt < 15; ++bt) {
            for (usize i = 0; i < d; ++i) {
                yn[i] = out.y0_mod[i];
                ypn[i] = out.yp0_mod[i];
            }
            for (usize k = 0; k < ny; ++k) {
                yn[free_y[k]] += alpha * dz[k];
            }
            for (usize k = 0; k < nyp; ++k) {
                ypn[free_yp[k]] += alpha * dz[ny + k];
            }
            if (!fn(t0, ArrayRef<f64>(yn.data(), d), ArrayRef<f64>(ypn.data(), d),
                    MutArrayRef<f64>(rt.data(), d))) {
                return ErrorCode::Cancelled;
            }
            const f64 nn = l2_norm(ArrayRef<f64>(rt.data(), d));
            if (is_finite(nn) && nn < out.resnorm) {
                for (usize i = 0; i < d; ++i) {
                    out.y0_mod[i] = yn[i];
                    out.yp0_mod[i] = ypn[i];
                    r[i] = rt[i];
                }
                out.resnorm = nn;
                improved = true;
                break;
            }
            alpha *= 0.5;
        }

        const f64 step_nrm = alpha * l2_norm(ArrayRef<f64>(dz.data(), nf));
        const f64 state_nrm =
            1.0 + l2_norm(ArrayRef<f64>(out.y0_mod.data(), d)) +
            l2_norm(ArrayRef<f64>(out.yp0_mod.data(), d));
        if (!improved || out.resnorm <= tol || step_nrm <= 1e-12 * state_nrm) {
            break;
        }
    }

    return out;
}

// ============================================================================
// ode15i (Fully Implicit DAE/ODE Solver via Variable-Step BDF1/BDF2)
// ============================================================================

Result<Solution> ode15i(ImplicitRhsFn fn, ArrayRef<f64> tspan,
                        ArrayRef<f64> y0, ArrayRef<f64> yp0,
                        const Options& opts, Allocator* alloc) {
    if (fn.empty()) return ErrorCode::InvalidArgument;
    f64 dir = 1.0;
    if (validate_tspan(tspan, &dir) != TspanIssue::Ok) return ErrorCode::InvalidArgument;
    const usize d = y0.size();
    KEEL_TRY(validate_options_and_dim(d, opts));
    if (yp0.size() != d) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < d; ++i) {
        if (!is_finite(y0[i]) || !is_finite(yp0[i])) return ErrorCode::InvalidArgument;
    }

    Solution sol(alloc);
    sol.dim = d;

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const f64 span = keel::abs(tf - t0);
    const f64 max_step = keel::is_inf(opts.max_step) ? (0.1 * span) : min(opts.max_step, span);
    f64 h = (opts.initial_step > 0.0)
                ? min(opts.initial_step, max_step)
                : min(max_step, max(1e-6, 1e-3 * span));

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> yc(d, salloc), ypc(d, salloc), yprev(d, salloc);
    Array<f64> yguess(d, salloc), yn(d, salloc), ypn(d, salloc);
    Array<f64> r(d, salloc), neg_r(d, salloc), rt(d, salloc);
    Array<f64> yt(d, salloc), ypt(d, salloc), dy_step(d, salloc);
    Array<f64> err_vec(d, salloc), yint(d, salloc);
    Array<f64> jac(d * d, 0.0, salloc);

    for (usize i = 0; i < d; ++i) {
        yc[i] = y0[i];
        ypc[i] = yp0[i];
    }

    EventTracker events(salloc);
    if (!events.init(opts.events, t0, ArrayRef<f64>(yc.data(), d))) {
        return ErrorCode::Cancelled;
    }

    Array<f64> y_rows(salloc);
    Array<f64> yp_rows(salloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    yp_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_ode_row(y_rows, ArrayRef<f64>(yc.data(), d));
    append_ode_row(yp_rows, ArrayRef<f64>(ypc.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    const f64 r_tol = max(1e-10, 0.1 * min_atol(opts.abs_tol, d));
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool have_prev = false;
    f64 hprev = 0.0;
    f64 tc = t0;
    bool terminated = false;

    while ((dir > 0.0 ? (tc < tf) : (tc > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - tc) * dir;
        const f64 trial_h = min(h, min(dist_to_end, max_step));
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 s = hitting_end ? (tf - tc) : (dir * trial_h);
        const f64 tn = hitting_end ? tf : (tc + s);

        f64 a0 = 1.0;
        f64 a1 = -1.0;
        f64 a2 = 0.0;
        const bool use_bdf2 = (have_prev && hprev > 0.0);
        if (use_bdf2) {
            const f64 rho = trial_h / hprev;
            a0 = (1.0 + 2.0 * rho) / (1.0 + rho);
            a1 = -(1.0 + rho);
            a2 = (rho * rho) / (1.0 + rho);
        }

        auto eval_yp = [&](ArrayRef<f64> y_val, MutArrayRef<f64> yp_out) noexcept {
            if (use_bdf2) {
                for (usize i = 0; i < d; ++i) {
                    yp_out[i] = (a0 * y_val[i] + a1 * yc[i] + a2 * yprev[i]) / s;
                }
            } else {
                for (usize i = 0; i < d; ++i) {
                    yp_out[i] = (y_val[i] - yc[i]) / s;
                }
            }
        };

        for (usize i = 0; i < d; ++i) {
            yguess[i] = yc[i] + s * ypc[i];
            yn[i] = yguess[i];
        }

        bool converged = false;
        for (i32 nit = 0; nit < 12; ++nit) {
            eval_yp(ArrayRef<f64>(yn.data(), d), MutArrayRef<f64>(ypn.data(), d));
            ++sol.num_fevals;
            if (!fn(tn, ArrayRef<f64>(yn.data(), d), ArrayRef<f64>(ypn.data(), d),
                    MutArrayRef<f64>(r.data(), d))) {
                return ErrorCode::Cancelled;
            }
            const f64 rnrm = l2_norm(ArrayRef<f64>(r.data(), d));
            if (!is_finite(rnrm)) break;
            if (rnrm <= r_tol) {
                converged = true;
                break;
            }

            for (usize i = 0; i < d; ++i) yt[i] = yn[i];
            for (usize j = 0; j < d; ++j) {
                const f64 dy = max(1e-8, 1e-8 * keel::abs(yn[j]));
                const f64 saved = yt[j];
                yt[j] = saved + dy;
                const f64 actual_dy = yt[j] - saved;
                eval_yp(ArrayRef<f64>(yt.data(), d), MutArrayRef<f64>(ypt.data(), d));
                ++sol.num_fevals;
                if (!fn(tn, ArrayRef<f64>(yt.data(), d), ArrayRef<f64>(ypt.data(), d),
                        MutArrayRef<f64>(rt.data(), d))) {
                    return ErrorCode::Cancelled;
                }
                for (usize i = 0; i < d; ++i) {
                    jac[j * d + i] = (rt[i] - r[i]) / actual_dy;
                }
                yt[j] = saved;
            }

            for (usize i = 0; i < d; ++i) neg_r[i] = -r[i];
            const Error err = keel::linalg::solve(
                MatRef<f64>(ArrayRef<f64>(jac.data(), d * d), d, d),
                ArrayRef<f64>(neg_r.data(), d),
                MutArrayRef<f64>(dy_step.data(), d), salloc);
            if (err.is_err() || !all_finite(ArrayRef<f64>(dy_step.data(), d))) break;

            for (usize i = 0; i < d; ++i) yn[i] += dy_step[i];
            if (!all_finite(ArrayRef<f64>(yn.data(), d))) break;

            if (rms_weighted(ArrayRef<f64>(dy_step.data(), d),
                             ArrayRef<f64>(yc.data(), d),
                             ArrayRef<f64>(yn.data(), d), opts) < 1e-3) {
                converged = true;
                break;
            }
        }

        if (!converged) {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            h = 0.5 * trial_h;
            have_prev = false;
            if ((tc + dir * h) == tc || h <= max(1e-300, keel::abs(tc) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
            continue;
        }

        eval_yp(ArrayRef<f64>(yn.data(), d), MutArrayRef<f64>(ypn.data(), d));
        for (usize i = 0; i < d; ++i) err_vec[i] = yn[i] - yguess[i];
        const f64 raw_err = rms_weighted(ArrayRef<f64>(err_vec.data(), d),
                                         ArrayRef<f64>(yc.data(), d),
                                         ArrayRef<f64>(yn.data(), d), opts);
        const f64 err_est = raw_err / (use_bdf2 ? 3.0 : 2.0);

        if (!is_finite(err_est) || (err_est > 1.0 && trial_h > 1e-12 * max(1.0, span))) {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            const f64 fac = is_finite(err_est)
                                ? max(0.2, 0.8 * keel::pow(1.0 / err_est, 1.0 / 3.0))
                                : 0.25;
            h = trial_h * fac;
            if ((tc + dir * h) == tc || h <= max(1e-300, keel::abs(tc) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
            continue;
        }

        ++sol.num_steps;
        failed_in_a_row = 0;

        auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
            hermite_interp(theta, s, ArrayRef<f64>(yc.data(), d),
                           ArrayRef<f64>(yn.data(), d),
                           ArrayRef<f64>(ypc.data(), d), ArrayRef<f64>(ypn.data(), d), out);
        };
        auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
            hermite_deriv(theta, s, ArrayRef<f64>(yc.data(), d),
                          ArrayRef<f64>(yn.data(), d),
                          ArrayRef<f64>(ypc.data(), d), ArrayRef<f64>(ypn.data(), d), out);
        };

        f64 term_t = 0.0;
        Array<f64> term_y(salloc);
        if (!events.detect_step(opts.events, tc, s, d, ArrayRef<f64>(yn.data(), d),
                                interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
            return ErrorCode::Cancelled;
        }

        emit_accepted_step(
            emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
            ArrayRef<f64>(term_y.data(), term_y.size()), tc, tn, s, hitting_end, d,
            ArrayRef<f64>(yn.data(), d), ArrayRef<f64>(ypn.data(), d),
            interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

        for (usize i = 0; i < d; ++i) {
            yprev[i] = yc[i];
            yc[i] = terminated ? term_y[i] : yn[i];
            ypc[i] = ypn[i];
        }
        hprev = trial_h;
        have_prev = true;
        tc = terminated ? term_t : tn;

        if (terminated) break;

        const f64 fac = (err_est > 1e-300)
                            ? min(2.0, max(0.5, 0.85 * keel::pow(1.0 / err_est, 1.0 / 3.0)))
                            : 2.0;
        h = min(max_step, trial_h * fac);
    }

    if (!terminated && (dir > 0.0 ? (tc < tf) : (tc > tf))) {
        return ErrorCode::NotConverged;
    }

    finalize_ode_colmajor(y_rows, sol.t.size(), d, sol.y);
    finalize_ode_colmajor(yp_rows, sol.t.size(), d, sol.yp);
    finalize_ode_colmajor(events.ye_rows, sol.te.size(), d, sol.ye);
    return sol;
}

} // namespace stem::ode
