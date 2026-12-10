#include "stem/ode.h"
#include "events_internal.hpp"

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
using detail::compute_ode_initial_step;
using detail::emit_accepted_step;
using detail::EventTracker;
using detail::finalize_ode_colmajor;
using detail::validate_ode_inputs;

// Shampine & Reichelt NDF(1..5) constants (index 1..5 valid; 0 unused).
constexpr f64 kHarmonicG[6] = {0.0, 1.0, 1.5, 11.0 / 6.0, 25.0 / 12.0, 137.0 / 60.0};
constexpr f64 kKappa[6]     = {0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0};
constexpr f64 kAlpha[6]     = {
    0.0,
    (1.0 - (-0.1850)) * 1.0,
    (1.0 - (-1.0 / 9.0)) * 1.5,
    (1.0 - (-0.0823)) * (11.0 / 6.0),
    (1.0 - (-0.0415)) * (25.0 / 12.0),
    137.0 / 60.0,
};
constexpr f64 kInvGa[6] = {
    0.0,
    1.0 / kAlpha[1],
    1.0 / kAlpha[2],
    1.0 / kAlpha[3],
    1.0 / kAlpha[4],
    1.0 / kAlpha[5],
};
constexpr f64 kErrConst[6] = {
    0.0,
    (-0.1850 * 1.0 + 0.5) / kAlpha[1],
    ((-1.0 / 9.0) * 1.5 + 1.0 / 3.0) / kAlpha[2],
    (-0.0823 * (11.0 / 6.0) + 0.25) / kAlpha[3],
    (-0.0415 * (25.0 / 12.0) + 0.2) / kAlpha[4],
    (1.0 / 6.0) / kAlpha[5],
};

[[nodiscard]] f64 rms_weighted(ArrayRef<f64> v, ArrayRef<f64> y1, ArrayRef<f64> y2,
                               const Options& opts) noexcept {
    const usize d = v.size();
    f64 sum = 0.0;
    for (usize i = 0; i < d; ++i) {
        const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * max(keel::abs(y1[i]), keel::abs(y2[i]));
        const f64 r = v[i] / sc;
        sum += r * r;
    }
    return keel::sqrt(sum / as<f64>(d));
}

[[nodiscard]] bool compute_num_jac(RhsFn rhs, f64 t, ArrayRef<f64> y, ArrayRef<f64> fy,
                                   Array<f64>& ywork, Array<f64>& fwork, Array<f64>& jac,
                                   usize& fevals) {
    const usize d = y.size();
    const f64 sqrt_eps = keel::sqrt(Limits<f64>::kEpsilon);
    for (usize i = 0; i < d; ++i) ywork[i] = y[i];
    for (usize j = 0; j < d; ++j) {
        const f64 delta = sqrt_eps * max(keel::abs(y[j]), 1.0);
        const f64 y_save = ywork[j];
        ywork[j] = y_save + delta;
        const f64 actual_h = ywork[j] - y_save;
        ++fevals;
        if (!rhs(t, ArrayRef<f64>(ywork.data(), d), MutArrayRef<f64>(fwork.data(), d))) {
            return false;
        }
        for (usize i = 0; i < d; ++i) {
            jac[j * d + i] = (fwork[i] - fy[i]) / actual_h;
        }
        ywork[j] = y_save;
    }
    return true;
}

[[nodiscard]] bool factor_and_prepare(ArrayRef<f64> jac, f64 gamma, usize d,
                                        Array<f64>& lu, Array<usize>& swap_idx) noexcept {
    for (usize j = 0; j < d; ++j) {
        for (usize i = 0; i < d; ++i) {
            f64 v = -gamma * jac[j * d + i];
            if (i == j) v += 1.0;
            lu[j * d + i] = v;
        }
    }
    for (usize k = 0; k < d; ++k) {
        usize p = k;
        f64 best = keel::abs(lu[k * d + k]);
        for (usize i = k + 1; i < d; ++i) {
            const f64 cand = keel::abs(lu[k * d + i]);
            if (cand > best) {
                best = cand;
                p = i;
            }
        }
        if (!(best > 1e-300) || !is_finite(best)) return false;
        swap_idx[k] = p;
        if (p != k) {
            for (usize j = 0; j < d; ++j) {
                keel::swap(lu[j * d + k], lu[j * d + p]);
            }
        }
        const f64 diag = lu[k * d + k];
        for (usize i = k + 1; i < d; ++i) {
            const f64 l = lu[k * d + i] / diag;
            lu[k * d + i] = l;
            for (usize j = k + 1; j < d; ++j) {
                lu[j * d + i] -= l * lu[j * d + k];
            }
        }
    }
    return true;
}

void lu_backsub(ArrayRef<f64> lu, ArrayRef<usize> swap_idx, usize d, MutArrayRef<f64> b) noexcept {
    for (usize k = 0; k < d; ++k) {
        const usize p = swap_idx[k];
        if (p != k) keel::swap(b[k], b[p]);
    }
    for (usize i = 0; i < d; ++i) {
        f64 sum = b[i];
        for (usize j = 0; j < i; ++j) sum -= lu[j * d + i] * b[j];
        b[i] = sum;
    }
    for (usize ii = d; ii-- > 0;) {
        f64 sum = b[ii];
        for (usize j = ii + 1; j < d; ++j) sum -= lu[j * d + ii] * b[j];
        b[ii] = sum / lu[ii * d + ii];
    }
}

// Rescale backward differences `dif(:, 1..order)` when step size changes by `r = h_new / h_old`.
void rescale_dif(f64 r, i32 order, usize d, Array<f64>& dif, Array<f64>& tmp_pts) noexcept {
    // tmp_pts stores (order + 1) x d evaluations of the Newton polynomial at s = -m * r, m = 0..order.
    // Note s = 0 gives offset 0 from y_n, so backward differences drop y_n out identically.
    const usize kp1 = as<usize>(order + 1);
    for (usize m = 0; m < kp1; ++m) {
        const f64 s = -as<f64>(m) * r;
        f64 c[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (i32 j = 1; j <= order; ++j) {
            c[j] = c[j - 1] * (s + as<f64>(j - 1)) / as<f64>(j);
        }
        for (usize i = 0; i < d; ++i) {
            f64 val = 0.0;
            for (i32 j = 1; j <= order; ++j) {
                val += c[j] * dif[as<usize>(j) * d + i];
            }
            tmp_pts[m * d + i] = val;
        }
    }
    for (i32 j = 1; j <= order; ++j) {
        const usize lim = as<usize>(order + 1 - j);
        for (usize m = 0; m < lim; ++m) {
            for (usize i = 0; i < d; ++i) {
                tmp_pts[m * d + i] -= tmp_pts[(m + 1) * d + i];
            }
        }
        for (usize i = 0; i < d; ++i) {
            dif[as<usize>(j) * d + i] = tmp_pts[i];
        }
    }
    for (usize i = 0; i < d; ++i) {
        dif[as<usize>(order + 1) * d + i] = 0.0;
    }
}

void ndf_dense_eval(f64 theta, i32 order, usize d, ArrayRef<f64> ynew, ArrayRef<f64> dif,
                    MutArrayRef<f64> out) noexcept {
    // At theta in [0, 1], s = theta - 1 in [-1, 0] evaluates backward Newton polynomial at tnew.
    const f64 s = theta - 1.0;
    f64 c[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (i32 j = 1; j <= order; ++j) {
        c[j] = c[j - 1] * (s + as<f64>(j - 1)) / as<f64>(j);
    }
    for (usize i = 0; i < d; ++i) {
        f64 val = ynew[i];
        for (i32 j = 1; j <= order; ++j) {
            val += c[j] * dif[as<usize>(j) * d + i];
        }
        out[i] = val;
    }
}

} // namespace

Result<Solution> ode15s(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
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

    Array<f64> y(d, salloc), fy(d, salloc), pred(d, salloc), psi(d, salloc);
    Array<f64> del(d, salloc), ddel(d, salloc), ynew(d, salloc), fnew(d, salloc);
    Array<f64> rhs_vec(d, salloc), err_up_vec(d, salloc), yint(d, salloc);
    Array<f64> dif(d * 7, 0.0, salloc);
    Array<f64> dif_k1_prev(d, 0.0, salloc);
    Array<f64> tmp_pts(d * 7, 0.0, salloc);

    Array<f64> jac(d * d, 0.0, salloc);
    Array<f64> lu(d * d, 0.0, salloc);
    Array<usize> swap_idx(d, usize(0), salloc);

    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(fy.data(), d))) {
        return ErrorCode::Cancelled;
    }

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(fy.data(), d), opts, 0.5, pred, fnew,
                                  sol.num_fevals, h)) {
        return ErrorCode::Cancelled;
    }

    i32 k = 1;
    for (usize i = 0; i < d; ++i) {
        dif[1 * d + i] = (dir * h) * fy[i];
    }

    if (!compute_num_jac(rhs, t0, ArrayRef<f64>(y.data(), d), ArrayRef<f64>(fy.data(), d),
                         pred, fnew, jac, sol.num_fevals)) {
        return ErrorCode::Cancelled;
    }
    bool j_current = true;
    f64 h_lu = 0.0;
    bool have_lu = false;

    EventTracker events(salloc);
    if (!events.init(opts.events, t0, ArrayRef<f64>(y.data(), d))) {
        return ErrorCode::Cancelled;
    }

    Array<f64> y_rows(salloc);
    sol.t.reserve(64);
    y_rows.reserve(64 * d);
    sol.t.push_back(t0);
    append_ode_row(y_rows, ArrayRef<f64>(y.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    i32 nsame = 1;
    bool terminated = false;

    const f64 newton_tol = max(10.0 * Limits<f64>::kEpsilon / opts.rel_tol, min(0.03, keel::sqrt(opts.rel_tol)));

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        f64 trial_h = min(h, min(dist_to_end, opts.max_step));
        const bool hitting_end = (trial_h == dist_to_end);
        if (trial_h < h) {
            rescale_dif(trial_h / h, k, d, dif, tmp_pts);
            h = trial_h;
            nsame = 1;
        }
        const f64 dh = hitting_end ? (tf - t) : (dir * h);
        const f64 tnew = hitting_end ? tf : (t + dh);
        const f64 invga = kInvGa[k];
        const f64 h_invga = dh * invga;

        if (!have_lu || keel::abs((h_invga - h_lu) / h_invga) > 0.25) {
            if (!factor_and_prepare(ArrayRef<f64>(jac.data(), d * d), h_invga, d, lu, swap_idx)) {
                if (!j_current) {
                    if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d),
                                         ArrayRef<f64>(fy.data(), d), pred, fnew, jac, sol.num_fevals)) {
                        return ErrorCode::Cancelled;
                    }
                    j_current = true;
                }
                if (!factor_and_prepare(ArrayRef<f64>(jac.data(), d * d), h_invga, d, lu, swap_idx)) {
                    h *= 0.5;
                    rescale_dif(0.5, k, d, dif, tmp_pts);
                    nsame = 1;
                    ++failed_in_a_row;
                    if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
                    continue;
                }
            }
            h_lu = h_invga;
            have_lu = true;
        }

        // Compute predictor and backward-difference right-hand offset `psi`.
        for (usize i = 0; i < d; ++i) {
            f64 psum = 0.0;
            f64 gsum = 0.0;
            for (i32 j = 1; j <= k; ++j) {
                const f64 dj = dif[as<usize>(j) * d + i];
                psum += dj;
                gsum += kHarmonicG[j] * dj;
            }
            pred[i] = y[i] + psum;
            psi[i] = invga * gsum;
            del[i] = 0.0;
            ynew[i] = pred[i];
        }

        bool got_newton = false;
        f64 prev_ndel = 0.0;
        for (i32 it = 0; it < 4; ++it) {
            ++sol.num_fevals;
            if (!rhs(tnew, ArrayRef<f64>(ynew.data(), d), MutArrayRef<f64>(fnew.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < d; ++i) {
                rhs_vec[i] = h_invga * fnew[i] - psi[i] - del[i];
            }
            lu_backsub(ArrayRef<f64>(lu.data(), d * d), ArrayRef<usize>(swap_idx.data(), d), d,
                       MutArrayRef<f64>(rhs_vec.data(), d));
            for (usize i = 0; i < d; ++i) {
                del[i] += rhs_vec[i];
                ynew[i] = pred[i] + del[i];
            }
            const f64 ndel = rms_weighted(ArrayRef<f64>(rhs_vec.data(), d),
                                          ArrayRef<f64>(y.data(), d),
                                          ArrayRef<f64>(ynew.data(), d), opts);
            bool nan_hit = !is_finite(ndel);
            if (!nan_hit) {
                for (usize i = 0; i < d; ++i) {
                    if (!is_finite(ynew[i])) {
                        nan_hit = true;
                        break;
                    }
                }
            }
            if (nan_hit) break;
            if (it == 0 && ndel <= newton_tol) {
                got_newton = true;
                break;
            }
            if (it > 0) {
                const f64 rate = (prev_ndel > 0.0) ? (ndel / prev_ndel) : 0.0;
                if (rate >= 1.0) break;
                if (ndel * rate / max(1.0 - rate, 1e-12) <= newton_tol) {
                    got_newton = true;
                    break;
                }
            }
            prev_ndel = ndel;
        }

        if (!got_newton) {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            if (!j_current) {
                if (!compute_num_jac(rhs, t, ArrayRef<f64>(y.data(), d),
                                     ArrayRef<f64>(fy.data(), d), pred, fnew, jac, sol.num_fevals)) {
                    return ErrorCode::Cancelled;
                }
                j_current = true;
                have_lu = false;
            } else {
                h *= 0.3;
                rescale_dif(0.3, k, d, dif, tmp_pts);
                nsame = 1;
                have_lu = false;
                if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                    return ErrorCode::NotConverged;
                }
            }
            continue;
        }

        const f64 err_norm =
            kErrConst[k] * rms_weighted(ArrayRef<f64>(del.data(), d), ArrayRef<f64>(y.data(), d),
                                        ArrayRef<f64>(ynew.data(), d), opts);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            failed_in_a_row = 0;

            for (usize i = 0; i < d; ++i) {
                dif_k1_prev[i] = dif[as<usize>(k + 1) * d + i];
                dif[as<usize>(k + 1) * d + i] = del[i];
            }
            for (i32 j = k; j >= 1; --j) {
                for (usize i = 0; i < d; ++i) {
                    dif[as<usize>(j) * d + i] += dif[as<usize>(j + 1) * d + i];
                }
            }

            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                ndf_dense_eval(theta, k, d, ArrayRef<f64>(ynew.data(), d),
                               ArrayRef<f64>(dif.data(), dif.size()), out);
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
                ArrayRef<f64>(ynew.data(), d), interp_fn, yint, sol, y_rows);

            t = terminated ? term_t : tnew;
            for (usize i = 0; i < d; ++i) y[i] = terminated ? term_y[i] : ynew[i];
            j_current = false;

            // Update fy for potential subsequent Jacobian evaluation without stale slope.
            ++sol.num_fevals;
            if (!rhs(t, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(fy.data(), d))) {
                return ErrorCode::Cancelled;
            }

            if (terminated) break;

            // Step-size and order selection (`k` in [1, 5]).
            ++nsame;
            const f64 err_safe = max(err_norm, 1e-16);
            const f64 r_k = 1.0 / (1.2 * keel::pow(err_safe, 1.0 / as<f64>(k + 1)));
            f64 r_best = r_k;
            i32 k_best = k;

            if (k > 1) {
                const f64 e_down =
                    kErrConst[k - 1] * rms_weighted(ArrayRef<f64>(&dif[as<usize>(k) * d], d),
                                                    ArrayRef<f64>(y.data(), d),
                                                    ArrayRef<f64>(y.data(), d), opts);
                const f64 r_down = 1.0 / (1.3 * keel::pow(max(e_down, 1e-16), 1.0 / as<f64>(k)));
                if (r_down > r_best) {
                    r_best = r_down;
                    k_best = k - 1;
                }
            }
            if (k < 5 && nsame >= k + 2) {
                for (usize i = 0; i < d; ++i) {
                    err_up_vec[i] = dif[as<usize>(k + 1) * d + i] - dif_k1_prev[i];
                }
                const f64 e_up =
                    kErrConst[k + 1] * rms_weighted(ArrayRef<f64>(err_up_vec.data(), d),
                                                    ArrayRef<f64>(y.data(), d),
                                                    ArrayRef<f64>(y.data(), d), opts);
                const f64 r_up = 1.0 / (1.4 * keel::pow(max(e_up, 1e-16), 1.0 / as<f64>(k + 2)));
                if (r_up > 1.2 * r_best) {
                    r_best = r_up;
                    k_best = k + 1;
                }
            }

            k = k_best;
            f64 fac = min(10.0, max(0.2, r_best));
            if (fac >= 1.5 || fac < 0.9) {
                const f64 new_h = min(h * fac, opts.max_step);
                const f64 actual_r = new_h / h;
                if (actual_r != 1.0) {
                    rescale_dif(actual_r, k, d, dif, tmp_pts);
                    h = new_h;
                    nsame = 1;
                }
            }
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            f64 fac = is_finite(err_norm)
                          ? (1.0 / (1.2 * keel::pow(max(err_norm, 1.0), 1.0 / as<f64>(k + 1))))
                          : 0.2;
            fac = max(0.1, min(0.5, fac));
            if (k > 1 && failed_in_a_row >= 2) {
                --k;
            }
            h *= fac;
            rescale_dif(fac, k, d, dif, tmp_pts);
            nsame = 1;
            if ((t + dir * h) == t || h <= max(1e-300, keel::abs(t) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
        }
    }

    if (!terminated && (dir > 0.0 ? (t < tf) : (t > tf))) {
        return ErrorCode::NotConverged;
    }

    finalize_ode_colmajor(y_rows, sol.t.size(), d, sol.y);
    finalize_ode_colmajor(events.ye_rows, sol.te.size(), d, sol.ye);
    return sol;
}

} // namespace stem::ode
