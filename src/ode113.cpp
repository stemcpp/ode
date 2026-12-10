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
using keel::swap;

namespace {

using detail::append_ode_row;
using detail::compute_ode_initial_step;
using detail::emit_accepted_step;
using detail::EventTracker;
using detail::finalize_ode_colmajor;
using detail::rms_weighted;
using detail::validate_ode_inputs;

// Compute Adams integration coefficients g[1..m] (g[i] = g_{i,1}) for step dh and psi_new[1..m-1].
void compute_abm_g(i32 m, f64 dh, const f64* psi_new, f64* g_out) noexcept {
    f64 w[15]{};
    for (i32 q = 1; q <= m; ++q) {
        w[q] = 1.0 / as<f64>(q);
    }
    g_out[1] = 1.0;
    for (i32 i = 2; i <= m; ++i) {
        const f64 alpha = dh / psi_new[i - 1];
        const i32 lim = m + 1 - i;
        for (i32 q = 1; q <= lim; ++q) {
            w[q] = w[q] - alpha * w[q + 1];
        }
        g_out[i] = w[1];
    }
}

void abm_dense_eval(f64 theta, f64 dh, i32 k, usize d, const f64* psi_new,
                    ArrayRef<f64> ynew, ArrayRef<f64> phi_new, MutArrayRef<f64> out) noexcept {
    const f64 h_int = (1.0 - theta) * dh;
    if (keel::abs(h_int) < 1e-300) {
        for (usize i = 0; i < d; ++i) out[i] = ynew[i];
        return;
    }
    const i32 m = k + 1;
    f64 w[15]{};
    f64 g_int[15]{};
    for (i32 q = 1; q <= m; ++q) {
        w[q] = 1.0 / as<f64>(q);
    }
    g_int[1] = 1.0;
    if (m >= 2) {
        const f64 eta1 = h_int / psi_new[1];
        for (i32 q = 1; q <= m - 1; ++q) {
            w[q] = -eta1 * w[q + 1];
        }
        g_int[2] = w[1];
    }
    for (i32 i = 3; i <= m; ++i) {
        const f64 c1 = psi_new[i - 2] / psi_new[i - 1];
        const f64 c2 = h_int / psi_new[i - 1];
        const i32 lim = m + 1 - i;
        for (i32 q = 1; q <= lim; ++q) {
            w[q] = c1 * w[q] - c2 * w[q + 1];
        }
        g_int[i] = w[1];
    }
    for (usize c = 0; c < d; ++c) {
        f64 sum = 0.0;
        for (i32 i = 1; i <= m; ++i) {
            sum += g_int[i] * phi_new[as<usize>(i) * d + c];
        }
        out[c] = ynew[c] - h_int * sum;
    }
}

void abm_dense_deriv(f64 theta, f64 dh, i32 k, usize d, const f64* psi_new,
                     ArrayRef<f64> phi_new, MutArrayRef<f64> out) noexcept {
    const f64 h_int = (1.0 - theta) * dh;
    const i32 m = k + 1;
    f64 basis[15]{};
    basis[1] = 1.0;
    if (m >= 2) {
        basis[2] = -h_int / psi_new[1];
    }
    for (i32 i = 3; i <= m; ++i) {
        basis[i] = basis[i - 1] * ((psi_new[i - 2] - h_int) / psi_new[i - 1]);
    }
    for (usize c = 0; c < d; ++c) {
        f64 sum = 0.0;
        for (i32 i = 1; i <= m; ++i) {
            sum += basis[i] * phi_new[as<usize>(i) * d + c];
        }
        out[c] = sum;
    }
}

} // namespace

Result<Solution> ode113(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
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

    Array<f64> y(d, salloc), f0(d, salloc), pred(d, salloc), fp(d, salloc);
    Array<f64> ynew(d, salloc), fnew(d, salloc), err_vec(d, salloc), yint(d, salloc);
    Array<f64> phi(15 * d, 0.0, salloc);
    Array<f64> phi_star(15 * d, 0.0, salloc);
    Array<f64> phi_new(15 * d, 0.0, salloc);

    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(f0.data(), d))) {
        return ErrorCode::Cancelled;
    }
    for (usize i = 0; i < d; ++i) phi[1 * d + i] = f0[i];

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(f0.data(), d), opts, 1.0 / 2.0, pred, fp,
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

    f64 psi[15]{};
    f64 psi_new[15]{};
    f64 beta[15]{};
    f64 g[15]{};

    i32 k = 1;
    i32 n_hist = 0;
    bool phase1 = true;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        const f64 trial_h = min(h, min(dist_to_end, opts.max_step));
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);
        const f64 tnew = hitting_end ? tf : (t + dh);

        const i32 avail_plus = min(as<i32>(13), n_hist + 1);
        const bool can_order_up = (k < 12 && k <= n_hist);
        const i32 g_max = can_order_up ? (k + 2) : (k + 1);

        psi_new[1] = dh;
        for (i32 j = 2; j <= g_max; ++j) {
            psi_new[j] = psi[j - 1] + dh;
        }
        beta[1] = 1.0;
        for (i32 i = 2; i <= avail_plus; ++i) {
            beta[i] = beta[i - 1] * (psi_new[i - 1] / psi[i - 1]);
        }
        for (i32 i = 1; i <= avail_plus; ++i) {
            const f64 bi = beta[i];
            const usize off = as<usize>(i) * d;
            for (usize c = 0; c < d; ++c) {
                phi_star[off + c] = bi * phi[off + c];
            }
        }

        compute_abm_g(g_max, dh, psi_new, g);

        // Predictor (Adams-Bashforth of order k).
        for (usize c = 0; c < d; ++c) {
            f64 sum = 0.0;
            for (i32 i = 1; i <= k; ++i) {
                sum += g[i] * phi_star[as<usize>(i) * d + c];
            }
            pred[c] = y[c] + dh * sum;
        }

        // First Evaluation at predictor.
        ++sol.num_fevals;
        if (!rhs(tnew, ArrayRef<f64>(pred.data(), d), MutArrayRef<f64>(fp.data(), d))) {
            return ErrorCode::Cancelled;
        }

        const usize kp1_off = as<usize>(k + 1) * d;
        for (usize c = 0; c < d; ++c) {
            f64 psum = 0.0;
            for (i32 i = 1; i <= k; ++i) {
                psum += phi_star[as<usize>(i) * d + c];
            }
            const f64 d_kp1 = fp[c] - psum;
            phi_new[kp1_off + c] = d_kp1;
            ynew[c] = pred[c] + dh * g[k + 1] * d_kp1;
            err_vec[c] = dh * (g[k + 1] - g[k]) * d_kp1;
        }

        bool state_ok = true;
        for (usize c = 0; c < d; ++c) {
            if (!is_finite(ynew[c])) {
                state_ok = false;
                break;
            }
        }
        const f64 err_norm =
            state_ok ? rms_weighted(ArrayRef<f64>(err_vec.data(), d), ArrayRef<f64>(y.data(), d),
                                    ArrayRef<f64>(ynew.data(), d), opts)
                     : Limits<f64>::infinity();

        if (state_ok && is_finite(err_norm) && err_norm <= 1.0) {
            // Second Evaluation (PECE) at corrected ynew.
            ++sol.num_fevals;
            if (!rhs(tnew, ArrayRef<f64>(ynew.data(), d), MutArrayRef<f64>(fnew.data(), d))) {
                return ErrorCode::Cancelled;
            }
            for (usize c = 0; c < d; ++c) {
                f64 psum = 0.0;
                for (i32 i = 1; i <= k; ++i) {
                    psum += phi_star[as<usize>(i) * d + c];
                }
                phi_new[kp1_off + c] = fnew[c] - psum;
            }
            if (can_order_up) {
                const usize kp2_off = as<usize>(k + 2) * d;
                for (usize c = 0; c < d; ++c) {
                    phi_new[kp2_off + c] = phi_new[kp1_off + c] - phi_star[kp1_off + c];
                }
            }
            for (i32 i = k; i >= 1; --i) {
                const usize cur_off = as<usize>(i) * d;
                const usize nxt_off = as<usize>(i + 1) * d;
                for (usize c = 0; c < d; ++c) {
                    phi_new[cur_off + c] = phi_star[cur_off + c] + phi_new[nxt_off + c];
                }
            }

            ++sol.num_steps;
            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                abm_dense_eval(theta, dh, k, d, psi_new, ArrayRef<f64>(ynew.data(), d),
                               ArrayRef<f64>(phi_new.data(), phi_new.size()), out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                abm_dense_deriv(theta, dh, k, d, psi_new,
                                ArrayRef<f64>(phi_new.data(), phi_new.size()), out);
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
                for (usize c = 0; c < d; ++c) y[c] = term_y[c];
                break;
            }

            swap(y, ynew);
            swap(phi, phi_new);
            const i32 new_n_hist = min(as<i32>(12), n_hist + 1);
            for (i32 j = 1; j <= new_n_hist; ++j) psi[j] = psi_new[j];
            n_hist = new_n_hist;
            failed_in_a_row = 0;

            // Order and step-size adaptation.
            f64 err_use = err_norm;
            i32 k_next = k;
            if (phase1) {
                if (k < 12 && k <= n_hist && err_norm <= 0.5) {
                    if (can_order_up) {
                        const f64 err_up =
                            keel::abs(dh * (g[k + 2] - g[k + 1])) *
                            rms_weighted(ArrayRef<f64>(&phi[as<usize>(k + 2) * d], d),
                                         ArrayRef<f64>(y.data(), d),
                                         ArrayRef<f64>(y.data(), d), opts);
                        if (is_finite(err_up) && err_up < 0.5 * max(err_norm, 1e-16)) {
                            k_next = k + 1;
                            err_use = err_up;
                        } else {
                            phase1 = false;
                        }
                    } else {
                        k_next = k + 1;
                    }
                } else {
                    phase1 = false;
                }
            }

            if (!phase1) {
                f64 err_km1 = Limits<f64>::infinity();
                if (k > 1) {
                    err_km1 = keel::abs(dh * (g[k] - g[k - 1])) *
                              rms_weighted(ArrayRef<f64>(&phi_star[as<usize>(k) * d], d),
                                           ArrayRef<f64>(y.data(), d),
                                           ArrayRef<f64>(y.data(), d), opts);
                }
                f64 err_kp1 = Limits<f64>::infinity();
                if (can_order_up) {
                    err_kp1 = keel::abs(dh * (g[k + 2] - g[k + 1])) *
                              rms_weighted(ArrayRef<f64>(&phi[as<usize>(k + 2) * d], d),
                                           ArrayRef<f64>(y.data(), d),
                                           ArrayRef<f64>(y.data(), d), opts);
                }
                if (k > 1 && is_finite(err_km1) && err_km1 <= 0.5 * err_norm) {
                    k_next = k - 1;
                    err_use = err_km1;
                } else if (can_order_up && is_finite(err_kp1) && err_kp1 < 0.5 * err_norm) {
                    k_next = k + 1;
                    err_use = err_kp1;
                }
            }

            k = k_next;
            const f64 exp_pow = 1.0 / as<f64>(k + 1);
            f64 fac = (err_use < 1e-300) ? 2.0 : (0.9 * keel::pow(1.0 / err_use, exp_pow));
            if (fac >= 1.9) {
                fac = 2.0;
            } else if (fac > 1.0) {
                fac = 1.0;
            } else {
                fac = max(0.5, min(0.9, fac));
            }
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            phase1 = false;
            if (failed_in_a_row > max_fail) {
                return ErrorCode::NotConverged;
            }
            if (k > 1 && failed_in_a_row >= 2) {
                --k;
            }
            f64 fac = is_finite(err_norm)
                          ? (0.9 * keel::pow(1.0 / max(err_norm, 1.0), 1.0 / as<f64>(k + 1)))
                          : 0.25;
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
