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
using detail::atol_at;
using detail::emit_accepted_step;
using detail::EventTracker;
using detail::finalize_ode_colmajor;
using detail::hermite_deriv;
using detail::hermite_interp;
using detail::rms_weighted;
using detail::validate_options_and_dim;

namespace bs23 {
constexpr f64 kC2 = 1.0 / 2.0;
constexpr f64 kC3 = 3.0 / 4.0;
constexpr f64 kA21 = 1.0 / 2.0;
constexpr f64 kA32 = 3.0 / 4.0;
constexpr f64 kB1 = 2.0 / 9.0;
constexpr f64 kB2 = 1.0 / 3.0;
constexpr f64 kB3 = 4.0 / 9.0;
constexpr f64 kE1 = 2.0 / 9.0 - 7.0 / 24.0;
constexpr f64 kE2 = 1.0 / 3.0 - 1.0 / 4.0;
constexpr f64 kE3 = 4.0 / 9.0 - 1.0 / 3.0;
constexpr f64 kE4 = -1.0 / 8.0;
} // namespace bs23

[[nodiscard]] usize find_interval_mono(ArrayRef<f64> x, f64 tq, f64 dir) noexcept {
    usize lo = 0;
    usize hi = x.size() - 1;
    while (lo + 1 < hi) {
        const usize mid = lo + (hi - lo) / 2;
        if (dir > 0.0 ? (x[mid] <= tq) : (x[mid] >= tq)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

[[nodiscard]] bool eval_dde_lags(
    f64 t_query, ArrayRef<f64> y_cur, ArrayRef<f64> lags, f64 t0,
    HistoryFn history, ArrayRef<f64> hist_x, ArrayRef<f64> hist_y_rows,
    ArrayRef<f64> hist_yp_rows, usize d, Array<f64>& z_buf, Array<f64>& tmp_out) {
    const usize nlags = lags.size();
    if (nlags == 0) return true;
    const usize npts = hist_x.size();

    for (usize j = 0; j < nlags; ++j) {
        MutArrayRef<f64> z_col(&z_buf[j * d], d);
        const f64 tlag = t_query - lags[j];
        if (tlag <= t0) {
            if (!history(tlag, z_col)) return false;
        } else if (lags[j] == 0.0 && tlag >= hist_x[npts - 1]) {
            for (usize i = 0; i < d; ++i) z_col[i] = y_cur[i];
        } else if (npts == 1 || tlag <= hist_x[0]) {
            for (usize i = 0; i < d; ++i) z_col[i] = hist_y_rows[i];
        } else if (tlag >= hist_x[npts - 1]) {
            const usize last = (npts - 1) * d;
            const f64 dt = tlag - hist_x[npts - 1];
            for (usize i = 0; i < d; ++i) {
                z_col[i] = hist_y_rows[last + i] + dt * hist_yp_rows[last + i];
            }
        } else {
            const usize idx = find_interval_mono(hist_x, tlag, 1.0);
            const f64 hseg = hist_x[idx + 1] - hist_x[idx];
            const usize off0 = idx * d;
            const usize off1 = (idx + 1) * d;
            if (hseg <= 1e-15) {
                for (usize i = 0; i < d; ++i) z_col[i] = hist_y_rows[off0 + i];
            } else {
                const f64 theta = (tlag - hist_x[idx]) / hseg;
                hermite_interp(theta, hseg,
                               ArrayRef<f64>(&hist_y_rows[off0], d),
                               ArrayRef<f64>(&hist_y_rows[off1], d),
                               ArrayRef<f64>(&hist_yp_rows[off0], d),
                               ArrayRef<f64>(&hist_yp_rows[off1], d),
                               MutArrayRef<f64>(tmp_out.data(), d));
                for (usize i = 0; i < d; ++i) z_col[i] = tmp_out[i];
            }
        }
    }
    return true;
}

} // namespace

// ============================================================================
// deval (Cubic Hermite Interpolation)
// ============================================================================

Error deval(ArrayRef<f64> sol_x, MatRef<f64> sol_y, MatRef<f64> sol_yp,
            ArrayRef<f64> tint, MutMatRef<f64> sxint_out,
            MutMatRef<f64> spxint_out, Allocator* /*alloc*/) {
    const usize m = sol_x.size();
    const usize d = sol_y.cols();
    if (m == 0 || d == 0 || sol_y.rows() != m || sol_yp.rows() != m || sol_yp.cols() != d) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (!is_finite(sol_x[i])) return ErrorCode::InvalidArgument;
    }
    f64 dir = 1.0;
    if (m >= 2) {
        if (sol_x[m - 1] == sol_x[0]) return ErrorCode::InvalidArgument;
        dir = (sol_x[m - 1] > sol_x[0]) ? 1.0 : -1.0;
        for (usize i = 1; i < m; ++i) {
            if ((sol_x[i] - sol_x[i - 1]) * dir < 0.0) {
                return ErrorCode::InvalidArgument;
            }
        }
    }

    const usize nt = tint.size();
    if (nt == 0) return Error::ok();
    if (sxint_out.rows() != nt || sxint_out.cols() != d) {
        return ErrorCode::InvalidArgument;
    }
    const bool want_deriv = !spxint_out.empty();
    if (want_deriv && (spxint_out.rows() != nt || spxint_out.cols() != d)) {
        return ErrorCode::InvalidArgument;
    }

    for (usize j = 0; j < nt; ++j) {
        const f64 tq = tint[j];
        if (!is_finite(tq)) return ErrorCode::InvalidArgument;

        if (m == 1 || (dir > 0.0 ? (tq <= sol_x[0]) : (tq >= sol_x[0]))) {
            for (usize c = 0; c < d; ++c) {
                sxint_out(j, c) = sol_y(0, c);
                if (want_deriv) spxint_out(j, c) = sol_yp(0, c);
            }
        } else if (dir > 0.0 ? (tq >= sol_x[m - 1]) : (tq <= sol_x[m - 1])) {
            for (usize c = 0; c < d; ++c) {
                sxint_out(j, c) = sol_y(m - 1, c);
                if (want_deriv) spxint_out(j, c) = sol_yp(m - 1, c);
            }
        } else {
            const usize k = find_interval_mono(sol_x, tq, dir);
            const f64 h = sol_x[k + 1] - sol_x[k];
            if (keel::abs(h) < 1e-15) {
                for (usize c = 0; c < d; ++c) {
                    sxint_out(j, c) = sol_y(k, c);
                    if (want_deriv) spxint_out(j, c) = sol_yp(k, c);
                }
            } else {
                const f64 theta = (tq - sol_x[k]) / h;
                const f64 one_m_t = 1.0 - theta;
                const f64 t_tm1 = theta * (theta - 1.0);
                const f64 one_m_2t = 1.0 - 2.0 * theta;
                const f64 tm1 = theta - 1.0;
                const f64 c_dy = 6.0 * theta * one_m_t / h;
                const f64 c_f0 = 1.0 - 4.0 * theta + 3.0 * theta * theta;
                const f64 c_f1 = theta * (3.0 * theta - 2.0);
                for (usize c = 0; c < d; ++c) {
                    const f64 y0k = sol_y(k, c);
                    const f64 y1k = sol_y(k + 1, c);
                    const f64 f0k = sol_yp(k, c);
                    const f64 f1k = sol_yp(k + 1, c);
                    const f64 dy = y1k - y0k;
                    sxint_out(j, c) =
                        one_m_t * y0k + theta * y1k +
                        t_tm1 * (one_m_2t * dy + tm1 * h * f0k + theta * h * f1k);
                    if (want_deriv) {
                        spxint_out(j, c) = c_dy * dy + c_f0 * f0k + c_f1 * f1k;
                    }
                }
            }
        }
    }
    return Error::ok();
}

Error deval(const Solution& sol, ArrayRef<f64> tint,
            MutMatRef<f64> sxint_out, MutMatRef<f64> spxint_out,
            Allocator* alloc) {
    if (sol.dim == 0 || sol.t.empty() ||
        sol.y.size() != sol.t.size() * sol.dim ||
        sol.yp.size() != sol.t.size() * sol.dim) {
        return ErrorCode::InvalidArgument;
    }
    return deval(sol.t.as_ref(), sol.y_view(), sol.yp_view(), tint, sxint_out, spxint_out, alloc);
}

// ============================================================================
// dde23 (Bogacki-Shampine 3(2) with Propagated Discontinuities)
// ============================================================================

Result<Solution> dde23(DdeRhsFn rhs, ArrayRef<f64> lags, HistoryFn history,
                       ArrayRef<f64> tspan, usize dim,
                       const Options& opts, Allocator* alloc) {
    if (rhs.empty() || history.empty()) return ErrorCode::InvalidArgument;
    f64 dir = 1.0;
    if (validate_tspan(tspan, &dir) != TspanIssue::Ok || dir <= 0.0) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY(validate_options_and_dim(dim, opts));
    for (usize j = 0; j < lags.size(); ++j) {
        if (!is_finite(lags[j]) || lags[j] < 0.0) return ErrorCode::InvalidArgument;
    }

    const usize d = dim;
    const f64 df = as<f64>(d);
    const usize nlags = lags.size();
    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];

    f64 min_pos_lag = Limits<f64>::infinity();
    for (usize j = 0; j < nlags; ++j) {
        if (lags[j] > 0.0 && lags[j] < min_pos_lag) {
            min_pos_lag = lags[j];
        }
    }
    const f64 max_step = min(opts.max_step, min_pos_lag);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> y(d, salloc), k1(d, salloc), k2(d, salloc), k3(d, salloc), k4(d, salloc);
    Array<f64> ytmp(d, salloc), ynew(d, salloc), yint(d, salloc), lag_tmp(d, salloc);
    Array<f64> z_buf(d * nlags, 0.0, salloc);

    if (!history(t0, MutArrayRef<f64>(y.data(), d))) {
        return ErrorCode::Cancelled;
    }
    for (usize i = 0; i < d; ++i) {
        if (!is_finite(y[i])) return ErrorCode::InvalidArgument;
    }

    Array<f64> hist_x(salloc);
    Array<f64> hist_y_rows(salloc);
    Array<f64> hist_yp_rows(salloc);
    hist_x.reserve(64);
    hist_y_rows.reserve(64 * d);
    hist_yp_rows.reserve(64 * d);

    if (!eval_dde_lags(t0, ArrayRef<f64>(y.data(), d), lags, t0, history,
                       ArrayRef<f64>(hist_x.data(), hist_x.size()),
                       ArrayRef<f64>(hist_y_rows.data(), hist_y_rows.size()),
                       ArrayRef<f64>(hist_yp_rows.data(), hist_yp_rows.size()),
                       d, z_buf, lag_tmp)) {
        return ErrorCode::Cancelled;
    }

    Solution sol(alloc);
    sol.dim = d;

    auto z_view = [&]() noexcept -> MatRef<f64> {
        return (nlags == 0) ? MatRef<f64>{} : MatRef<f64>(ArrayRef<f64>(z_buf.data(), d * nlags), d, nlags);
    };

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), z_view(), MutArrayRef<f64>(k1.data(), d))) {
        return ErrorCode::Cancelled;
    }

    hist_x.push_back(t0);
    append_ode_row(hist_y_rows, ArrayRef<f64>(y.data(), d));
    append_ode_row(hist_yp_rows, ArrayRef<f64>(k1.data(), d));

    f64 h = opts.initial_step;
    if (!(h > 0.0)) {
        f64 r0 = 0.0;
        for (usize i = 0; i < d; ++i) {
            const f64 sc0 = atol_at(opts.abs_tol, i) + opts.rel_tol * keel::abs(y[i]);
            r0 = max(r0, keel::abs(k1[i]) / sc0);
        }
        h = (r0 > 1e-12) ? (0.1 * keel::pow(opts.rel_tol, 1.0 / 3.0) / r0) : (1e-3 * (tf - t0));
        h = min(h, min(max_step, tf - t0));
        if (!(h > 0.0) || !is_finite(h)) {
            h = min(max_step, max(1e-6, (tf - t0) * 1e-3));
        }
    } else {
        h = min(h, min(max_step, tf - t0));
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
    append_ode_row(yp_rows, ArrayRef<f64>(k1.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 tc = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail = (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 25;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;

    while (tc < tf && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = tf - tc;
        f64 th = min(h, min(dist_to_end, max_step));
        for (usize j = 0; j < nlags; ++j) {
            if (lags[j] > 0.0) {
                for (i32 m = 1; m <= 4; ++m) {
                    const f64 tdisc = t0 + as<f64>(m) * lags[j];
                    if (tdisc > tc + 1e-12 * max(1.0, keel::abs(tc)) && tdisc < tc + th) {
                        th = tdisc - tc;
                    }
                }
            }
        }
        const bool hitting_end = (th == dist_to_end);
        const f64 tnew = hitting_end ? tf : (tc + th);
        const f64 dh = tnew - tc;

        for (usize i = 0; i < d; ++i) ytmp[i] = y[i] + dh * (bs23::kA21 * k1[i]);
        if (!eval_dde_lags(tc + bs23::kC2 * dh, ArrayRef<f64>(ytmp.data(), d), lags, t0, history,
                           ArrayRef<f64>(hist_x.data(), hist_x.size()),
                           ArrayRef<f64>(hist_y_rows.data(), hist_y_rows.size()),
                           ArrayRef<f64>(hist_yp_rows.data(), hist_yp_rows.size()),
                           d, z_buf, lag_tmp)) {
            return ErrorCode::Cancelled;
        }
        ++sol.num_fevals;
        if (!rhs(tc + bs23::kC2 * dh, ArrayRef<f64>(ytmp.data(), d), z_view(),
                 MutArrayRef<f64>(k2.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) ytmp[i] = y[i] + dh * (bs23::kA32 * k2[i]);
        if (!eval_dde_lags(tc + bs23::kC3 * dh, ArrayRef<f64>(ytmp.data(), d), lags, t0, history,
                           ArrayRef<f64>(hist_x.data(), hist_x.size()),
                           ArrayRef<f64>(hist_y_rows.data(), hist_y_rows.size()),
                           ArrayRef<f64>(hist_yp_rows.data(), hist_yp_rows.size()),
                           d, z_buf, lag_tmp)) {
            return ErrorCode::Cancelled;
        }
        ++sol.num_fevals;
        if (!rhs(tc + bs23::kC3 * dh, ArrayRef<f64>(ytmp.data(), d), z_view(),
                 MutArrayRef<f64>(k3.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            ynew[i] = y[i] + dh * (bs23::kB1 * k1[i] + bs23::kB2 * k2[i] + bs23::kB3 * k3[i]);
        }
        if (!eval_dde_lags(tnew, ArrayRef<f64>(ynew.data(), d), lags, t0, history,
                           ArrayRef<f64>(hist_x.data(), hist_x.size()),
                           ArrayRef<f64>(hist_y_rows.data(), hist_y_rows.size()),
                           ArrayRef<f64>(hist_yp_rows.data(), hist_yp_rows.size()),
                           d, z_buf, lag_tmp)) {
            return ErrorCode::Cancelled;
        }
        ++sol.num_fevals;
        if (!rhs(tnew, ArrayRef<f64>(ynew.data(), d), z_view(),
                 MutArrayRef<f64>(k4.data(), d))) {
            return ErrorCode::Cancelled;
        }

        f64 err_norm = 0.0;
        for (usize i = 0; i < d; ++i) {
            const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * max(keel::abs(y[i]), keel::abs(ynew[i]));
            const f64 er = dh * (bs23::kE1 * k1[i] + bs23::kE2 * k2[i] + bs23::kE3 * k3[i] + bs23::kE4 * k4[i]);
            const f64 r = er / sc;
            err_norm += r * r;
        }
        err_norm = keel::sqrt(err_norm / df);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_interp(theta, dh, ArrayRef<f64>(y.data(), d),
                               ArrayRef<f64>(ynew.data(), d),
                               ArrayRef<f64>(k1.data(), d), ArrayRef<f64>(k4.data(), d), out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_deriv(theta, dh, ArrayRef<f64>(y.data(), d),
                              ArrayRef<f64>(ynew.data(), d),
                              ArrayRef<f64>(k1.data(), d), ArrayRef<f64>(k4.data(), d), out);
            };

            f64 term_t = 0.0;
            Array<f64> term_y(salloc);
            if (!events.detect_step(opts.events, tc, dh, d, ArrayRef<f64>(ynew.data(), d),
                                    interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
                return ErrorCode::Cancelled;
            }

            emit_accepted_step(
                emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
                ArrayRef<f64>(term_y.data(), term_y.size()), tc, tnew, dh, hitting_end, d,
                ArrayRef<f64>(ynew.data(), d), ArrayRef<f64>(k4.data(), d),
                interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

            if (terminated) {
                for (usize i = 0; i < d; ++i) y[i] = term_y[i];
                tc = term_t;
                break;
            }

            hist_x.push_back(tnew);
            append_ode_row(hist_y_rows, ArrayRef<f64>(ynew.data(), d));
            append_ode_row(hist_yp_rows, ArrayRef<f64>(k4.data(), d));

            tc = tnew;
            swap(y, ynew);
            swap(k1, k4);
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0));
            fac = min(5.0, max(0.2, fac));
            h = min(dh * fac, max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            if (failed_in_a_row > max_fail) return ErrorCode::NotConverged;
            f64 fac = is_finite(err_norm) ? (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = dh * fac;
            if ((tc + h) == tc || h <= max(1e-300, keel::abs(tc) * 1e-15)) {
                return ErrorCode::NotConverged;
            }
        }
    }

    if (!terminated && tc < tf) {
        return ErrorCode::NotConverged;
    }

    finalize_ode_colmajor(y_rows, sol.t.size(), d, sol.y);
    finalize_ode_colmajor(yp_rows, sol.t.size(), d, sol.yp);
    finalize_ode_colmajor(events.ye_rows, sol.te.size(), d, sol.ye);
    return sol;
}

Result<Solution> dde23(DdeRhsFn rhs, ArrayRef<f64> lags, ArrayRef<f64> history_y0,
                       ArrayRef<f64> tspan, const Options& opts, Allocator* alloc) {
    if (history_y0.empty()) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < history_y0.size(); ++i) {
        if (!is_finite(history_y0[i])) return ErrorCode::InvalidArgument;
    }
    auto const_hist = [&](f64 /*t*/, MutArrayRef<f64> y_out) -> bool {
        for (usize i = 0; i < history_y0.size(); ++i) {
            y_out[i] = history_y0[i];
        }
        return true;
    };
    return dde23(rhs, lags, HistoryFn(const_hist), tspan, history_y0.size(), opts, alloc);
}

} // namespace stem::ode
