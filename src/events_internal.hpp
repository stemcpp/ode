#pragma once

#include "stem/ode.h"

#include "keel/arena.h"

namespace stem::ode::detail {

using keel::as;
using keel::Error;
using keel::ErrorCode;
using keel::is_finite;
using keel::is_nan;
using keel::Limits;
using keel::max;
using keel::min;

[[nodiscard]] inline f64 atol_at(ArrayRef<f64> abs_tol, usize i) noexcept {
    if (abs_tol.empty()) return 1e-6;
    if (abs_tol.size() == 1) return abs_tol[0];
    return abs_tol[i];
}

[[nodiscard]] inline f64 rms_weighted(ArrayRef<f64> v, ArrayRef<f64> y1, ArrayRef<f64> y2,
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

[[nodiscard]] inline Error validate_options_and_dim(
    usize d, const Options& opts) noexcept {
    if (d == 0) return ErrorCode::InvalidArgument;
    if (!is_finite(opts.rel_tol) || !(opts.rel_tol > 0.0)) return ErrorCode::InvalidArgument;
    if (is_nan(opts.max_step) || !(opts.max_step > 0.0)) return ErrorCode::InvalidArgument;
    if (!is_finite(opts.initial_step) || opts.initial_step < 0.0) return ErrorCode::InvalidArgument;
    if (opts.refine < 0 || opts.max_steps <= 0 || opts.max_consecutive_failures <= 0) {
        return ErrorCode::InvalidArgument;
    }
    if (!opts.abs_tol.empty() && opts.abs_tol.size() != 1 && opts.abs_tol.size() != d) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < opts.abs_tol.size(); ++i) {
        if (!is_finite(opts.abs_tol[i]) || !(opts.abs_tol[i] > 0.0)) {
            return ErrorCode::InvalidArgument;
        }
    }
    return Error::ok();
}

[[nodiscard]] inline Error validate_ode_inputs(
    RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts, f64& out_dir) noexcept {
    if (rhs.empty()) return ErrorCode::InvalidArgument;
    if (validate_tspan(tspan, &out_dir) != TspanIssue::Ok) return ErrorCode::InvalidArgument;
    const usize d = y0.size();
    KEEL_TRY(validate_options_and_dim(d, opts));
    for (usize i = 0; i < d; ++i) {
        if (!is_finite(y0[i])) return ErrorCode::InvalidArgument;
    }
    return Error::ok();
}

inline void append_ode_row(Array<f64>& rows, ArrayRef<f64> state) {
    for (usize i = 0; i < state.size(); ++i) {
        rows.push_back(state[i]);
    }
}

inline void finalize_ode_colmajor(const Array<f64>& rows, usize m, usize d, Array<f64>& out_colmajor) {
    out_colmajor.resize(m * d);
    for (usize col = 0; col < d; ++col) {
        for (usize row = 0; row < m; ++row) {
            out_colmajor[col * m + row] = rows[row * d + col];
        }
    }
}

inline void hermite_interp(f64 theta, f64 dh, ArrayRef<f64> y_n, ArrayRef<f64> y_new,
                           ArrayRef<f64> yp_n, ArrayRef<f64> yp_new, MutArrayRef<f64> out) noexcept {
    const f64 one_m_t = 1.0 - theta;
    const f64 t_tm1 = theta * (theta - 1.0);
    const f64 one_m_2t = 1.0 - 2.0 * theta;
    const f64 tm1 = theta - 1.0;
    const usize d = y_n.size();
    for (usize i = 0; i < d; ++i) {
        const f64 dyi = y_new[i] - y_n[i];
        out[i] = one_m_t * y_n[i] + theta * y_new[i] +
                 t_tm1 * (one_m_2t * dyi + tm1 * dh * yp_n[i] + theta * dh * yp_new[i]);
    }
}

inline void hermite_deriv(f64 theta, f64 dh, ArrayRef<f64> y_n, ArrayRef<f64> y_new,
                          ArrayRef<f64> yp_n, ArrayRef<f64> yp_new, MutArrayRef<f64> out) noexcept {
    const usize d = y_n.size();
    if (keel::abs(dh) < 1e-300) {
        for (usize i = 0; i < d; ++i) out[i] = yp_n[i];
        return;
    }
    const f64 c_dy = 6.0 * theta * (1.0 - theta) / dh;
    const f64 c_f0 = 1.0 - 4.0 * theta + 3.0 * theta * theta;
    const f64 c_f1 = theta * (3.0 * theta - 2.0);
    for (usize i = 0; i < d; ++i) {
        out[i] = c_dy * (y_new[i] - y_n[i]) + c_f0 * yp_n[i] + c_f1 * yp_new[i];
    }
}

[[nodiscard]] inline bool compute_num_jac(
    RhsFn rhs, f64 t, ArrayRef<f64> y, ArrayRef<f64> fy,
    Array<f64>& ywork, Array<f64>& fwork, Array<f64>& jac, usize& fevals) {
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

[[nodiscard]] inline bool compute_ode_initial_step(
    RhsFn rhs, f64 t0, f64 tf, f64 dir, ArrayRef<f64> y, ArrayRef<f64> k1, const Options& opts,
    f64 order_exp, Array<f64>& y1, Array<f64>& k2_trial, usize& fevals, f64& out_h) {
    const f64 span_len = keel::abs(tf - t0);
    if (opts.initial_step > 0.0) {
        out_h = min(min(opts.initial_step, opts.max_step), span_len);
        return true;
    }

    const usize d = y.size();
    const f64 df = as<f64>(d);
    f64 d0 = 0.0;
    f64 d1 = 0.0;
    for (usize i = 0; i < d; ++i) {
        const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * keel::abs(y[i]);
        const f64 r0 = y[i] / sc;
        const f64 r1 = k1[i] / sc;
        d0 += r0 * r0;
        d1 += r1 * r1;
    }
    d0 = keel::sqrt(d0 / df);
    d1 = keel::sqrt(d1 / df);

    f64 h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : (0.01 * (d0 / d1));
    h0 = min(h0, span_len);
    h0 = min(h0, opts.max_step);

    for (usize i = 0; i < d; ++i) y1[i] = y[i] + dir * h0 * k1[i];
    ++fevals;
    if (!rhs(t0 + dir * h0, ArrayRef<f64>(y1.data(), d), MutArrayRef<f64>(k2_trial.data(), d))) {
        return false;
    }

    f64 d2 = 0.0;
    for (usize i = 0; i < d; ++i) {
        const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * keel::abs(y[i]);
        const f64 diff = (k2_trial[i] - k1[i]) / sc;
        d2 += diff * diff;
    }
    d2 = keel::sqrt(d2 / df) / h0;

    const f64 max_d12 = max(d1, d2);
    const f64 h1 =
        (!keel::is_finite(max_d12) || max_d12 < 1e-15) ? max(1e-6, h0 * 1e-3)
                                                       : keel::pow(0.01 / max_d12, order_exp);

    f64 h = min(min(100.0 * h0, h1), min(opts.max_step, span_len));
    if (!(h > 0.0) || !keel::is_finite(h)) {
        h = min(span_len, max(1e-6, span_len * 1e-3));
    }
    out_h = h;
    return true;
}

struct EventTracker {
    bool active = false;
    EventSink prev;
    EventSink cur;
    EventSink probe;
    Array<f64> ye_rows;

    explicit EventTracker(Allocator* alloc) noexcept
        : prev(alloc), cur(alloc), probe(alloc), ye_rows(alloc) {}

    [[nodiscard]] bool init(EventsFn ev_fn, f64 t0, ArrayRef<f64> y0) {
        active = !ev_fn.empty();
        if (!active) return true;
        return ev_fn(t0, y0, prev);
    }

    template <typename InterpFn>
    [[nodiscard]] bool detect_step(
        EventsFn ev_fn, f64 t_old, f64 dh, usize d, ArrayRef<f64> y_new,
        const InterpFn& interp_fn, Solution& sol, Array<f64>& yc,
        bool& out_terminated, f64& out_term_t, Array<f64>& out_term_y, Allocator* salloc) {
        out_terminated = false;
        if (!active) return true;

        const f64 t_new = t_old + dh;
        if (!ev_fn(t_new, y_new, cur)) return false;

        const usize ev_n = cur.value.size();
        if (prev.value.size() != ev_n) return false;

        struct Hit {
            f64 theta;
            f64 t;
            usize idx1;
            bool terminal;
            Array<f64> y;
        };
        Array<Hit> hits(salloc);

        for (usize k = 0; k < ev_n; ++k) {
            const f64 v0 = prev.value[k];
            const f64 v1 = cur.value[k];
            const f64 req = (k < cur.direction.size()) ? cur.direction[k] : 0.0;

            const bool rising = (v0 < 0.0 && v1 >= 0.0 && req >= 0.0);
            const bool falling = (v0 > 0.0 && v1 <= 0.0 && req <= 0.0);
            if (!rising && !falling) continue;

            f64 a = 0.0;
            f64 b = 1.0;
            f64 fa = v0;
            f64 fb = v1;
            f64 theta_star = 1.0;
            if (v1 != 0.0) {
                i32 side = 0;
                for (i32 it = 0; it < 60; ++it) {
                    if ((b - a) <= 1e-14 || fb == 0.0) {
                        theta_star = (fb == 0.0 || keel::abs(fb) <= keel::abs(fa)) ? b : a;
                        break;
                    }
                    f64 c = 0.5 * (a + b);
                    if ((it & 3) != 3) {
                        const f64 denom = fb - fa;
                        if (keel::abs(denom) > 0.0) {
                            const f64 sec = b - fb * (b - a) / denom;
                            if (sec > a + 1e-15 * (b - a) && sec < b - 1e-15 * (b - a)) {
                                c = sec;
                            }
                        }
                    }
                    interp_fn(c, MutArrayRef<f64>(yc.data(), d));
                    if (!ev_fn(t_old + dh * c, ArrayRef<f64>(yc.data(), d), probe)) return false;
                    const f64 fc = probe.value[k];
                    theta_star = c;
                    if (fc == 0.0) break;
                    if ((fa < 0.0 && fc < 0.0) || (fa > 0.0 && fc > 0.0)) {
                        a = c;
                        fa = fc;
                        if (side == -1) fb *= 0.5;
                        side = -1;
                    } else {
                        b = c;
                        fb = fc;
                        if (side == +1) fa *= 0.5;
                        side = +1;
                    }
                }
                if (theta_star <= 0.0) theta_star = 1e-15;
            }

            Array<f64> y_hit(d, salloc);
            interp_fn(theta_star, MutArrayRef<f64>(y_hit.data(), d));
            if (!ev_fn(t_old + dh * theta_star, ArrayRef<f64>(y_hit.data(), d), probe)) {
                return false;
            }
            const bool term = (k < probe.isterminal.size()) && (probe.isterminal[k] != 0.0);
            hits.push_back(Hit{theta_star, t_old + dh * theta_star, k + 1, term, keel::move(y_hit)});
        }

        // Insertion sort ascending by theta, tie-breaking by 1-based event index.
        for (usize i = 1; i < hits.size(); ++i) {
            Hit key = keel::move(hits[i]);
            usize j = i;
            while (j > 0 && (hits[j - 1].theta > key.theta ||
                             (hits[j - 1].theta == key.theta && hits[j - 1].idx1 > key.idx1))) {
                hits[j] = keel::move(hits[j - 1]);
                --j;
            }
            hits[j] = keel::move(key);
        }

        for (usize i = 0; i < hits.size(); ++i) {
            sol.te.push_back(hits[i].t);
            append_ode_row(ye_rows, ArrayRef<f64>(hits[i].y.data(), d));
            sol.ie.push_back(as<f64>(hits[i].idx1));
            if (hits[i].terminal) {
                out_terminated = true;
                out_term_t = hits[i].t;
                out_term_y.resize(d);
                for (usize comp = 0; comp < d; ++comp) out_term_y[comp] = hits[i].y[comp];
                break;
            }
        }

        keel::swap(prev, cur);
        return true;
    }
};

template <typename InterpFn, typename DerivFn>
inline void emit_accepted_step(
    bool emit_at_tspan, ArrayRef<f64> tspan, usize& next_span_idx, i32 refine,
    bool terminated, f64 term_t, ArrayRef<f64> term_y,
    f64 t_old, f64 t_new, f64 dh, bool hitting_end, usize d,
    ArrayRef<f64> y_new, ArrayRef<f64> yp_new,
    const InterpFn& interp_fn, const DerivFn& deriv_fn,
    Array<f64>& yint, Solution& sol, Array<f64>& y_rows, Array<f64>& yp_rows) {
    const usize nspan = tspan.size();
    const f64 t_end = terminated ? term_t : t_new;
    ArrayRef<f64> y_end = terminated ? term_y : y_new;
    const f64 end_theta = terminated ? ((term_t - t_old) / dh) : 1.0;

    if (emit_at_tspan) {
        const f64 dir = (dh >= 0.0) ? 1.0 : -1.0;
        while (next_span_idx < nspan) {
            const f64 tt = tspan[next_span_idx];
            if (terminated && (dir > 0.0 ? (tt > term_t + 1e-13) : (tt < term_t - 1e-13))) {
                break;
            }
            const f64 theta = (tt - t_old) / dh;
            if (!hitting_end && !terminated && theta > 1.0 + 1e-12) break;
            const f64 clamped = max(0.0, min(1.0, theta));
            if (!terminated && (keel::abs(clamped - 1.0) < 1e-15 ||
                                (hitting_end && next_span_idx + 1 == nspan))) {
                sol.t.push_back(tt);
                append_ode_row(y_rows, y_new);
                append_ode_row(yp_rows, yp_new);
            } else {
                interp_fn(clamped, MutArrayRef<f64>(yint.data(), d));
                sol.t.push_back(tt);
                append_ode_row(y_rows, ArrayRef<f64>(yint.data(), d));
                deriv_fn(clamped, MutArrayRef<f64>(yint.data(), d));
                append_ode_row(yp_rows, ArrayRef<f64>(yint.data(), d));
            }
            ++next_span_idx;
        }
        if (terminated) {
            sol.t.push_back(term_t);
            append_ode_row(y_rows, term_y);
            deriv_fn(end_theta, MutArrayRef<f64>(yint.data(), d));
            append_ode_row(yp_rows, ArrayRef<f64>(yint.data(), d));
        }
        return;
    }

    if (refine > 1) {
        for (i32 r = 1; r < refine; ++r) {
            const f64 theta = (as<f64>(r) / as<f64>(refine)) * end_theta;
            interp_fn(theta, MutArrayRef<f64>(yint.data(), d));
            sol.t.push_back(t_old + dh * theta);
            append_ode_row(y_rows, ArrayRef<f64>(yint.data(), d));
            deriv_fn(theta, MutArrayRef<f64>(yint.data(), d));
            append_ode_row(yp_rows, ArrayRef<f64>(yint.data(), d));
        }
    }
    sol.t.push_back(t_end);
    append_ode_row(y_rows, y_end);
    if (terminated) {
        deriv_fn(end_theta, MutArrayRef<f64>(yint.data(), d));
        append_ode_row(yp_rows, ArrayRef<f64>(yint.data(), d));
    } else {
        append_ode_row(yp_rows, yp_new);
    }
}

} // namespace stem::ode::detail
