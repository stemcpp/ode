#include "stem/ode.h"
#include "events_internal.hpp"

using namespace keel;

namespace stem::ode {

TspanIssue validate_tspan(ArrayRef<f64> tspan, f64* out_dir) noexcept {
    const usize nspan = tspan.size();
    if (nspan < 2) return TspanIssue::TooShort;
    for (usize i = 0; i < nspan; ++i) {
        if (!is_finite(tspan[i])) return TspanIssue::NonFinite;
    }
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    if (t0 == tf) return TspanIssue::ZeroSpan;
    const f64 dir = (tf > t0) ? 1.0 : -1.0;
    for (usize i = 1; i < nspan; ++i) {
        if ((tspan[i] - tspan[i - 1]) * dir <= 0.0) return TspanIssue::NonMonotonic;
    }
    if (out_dir) *out_dir = dir;
    return TspanIssue::Ok;
}

namespace {

using detail::append_ode_row;
using detail::atol_at;
using detail::compute_ode_initial_step;
using detail::emit_accepted_step;
using detail::EventTracker;
using detail::finalize_ode_colmajor;
using detail::hermite_deriv;
using detail::hermite_interp;
using detail::validate_ode_inputs;

// ============================================================================
// Dormand-Prince 5(4) tableau & Shampine's free 4th-order dense output
// ============================================================================

namespace dp5 {

constexpr f64 kC2 = 1.0 / 5.0;
constexpr f64 kC3 = 3.0 / 10.0;
constexpr f64 kC4 = 4.0 / 5.0;
constexpr f64 kC5 = 8.0 / 9.0;

constexpr f64 kA21 = 1.0 / 5.0;
constexpr f64 kA31 = 3.0 / 40.0;
constexpr f64 kA32 = 9.0 / 40.0;
constexpr f64 kA41 = 44.0 / 45.0;
constexpr f64 kA42 = -56.0 / 15.0;
constexpr f64 kA43 = 32.0 / 9.0;
constexpr f64 kA51 = 19372.0 / 6561.0;
constexpr f64 kA52 = -25360.0 / 2187.0;
constexpr f64 kA53 = 64448.0 / 6561.0;
constexpr f64 kA54 = -212.0 / 729.0;
constexpr f64 kA61 = 9017.0 / 3168.0;
constexpr f64 kA62 = -355.0 / 33.0;
constexpr f64 kA63 = 46732.0 / 5247.0;
constexpr f64 kA64 = 49.0 / 176.0;
constexpr f64 kA65 = -5103.0 / 18656.0;

constexpr f64 kB1 = 35.0 / 384.0;
constexpr f64 kB3 = 500.0 / 1113.0;
constexpr f64 kB4 = 125.0 / 192.0;
constexpr f64 kB5 = -2187.0 / 6784.0;
constexpr f64 kB6 = 11.0 / 84.0;

constexpr f64 kE1 = 71.0 / 57600.0;
constexpr f64 kE3 = -71.0 / 16695.0;
constexpr f64 kE4 = 71.0 / 1920.0;
constexpr f64 kE5 = -17253.0 / 339200.0;
constexpr f64 kE6 = 22.0 / 525.0;
constexpr f64 kE7 = -1.0 / 40.0;

struct DenseCoeffs {
    f64 b1;
    f64 b3;
    f64 b4;
    f64 b5;
    f64 b6;
    f64 b7;
};

[[nodiscard]] DenseCoeffs dense_coeffs(f64 theta) noexcept {
    const f64 t2 = theta * theta;
    const f64 t3 = t2 * theta;
    const f64 t4 = t3 * theta;
    DenseCoeffs c{};
    c.b1 = theta + (-183.0 / 64.0) * t2 + (37.0 / 12.0) * t3 + (-145.0 / 128.0) * t4;
    c.b3 = (1500.0 / 371.0) * t2 + (-1000.0 / 159.0) * t3 + (1000.0 / 371.0) * t4;
    c.b4 = (-125.0 / 32.0) * t2 + (125.0 / 12.0) * t3 + (-375.0 / 64.0) * t4;
    c.b5 = (9477.0 / 3392.0) * t2 + (-729.0 / 106.0) * t3 + (25515.0 / 6784.0) * t4;
    c.b6 = (-11.0 / 7.0) * t2 + (11.0 / 3.0) * t3 + (-55.0 / 28.0) * t4;
    c.b7 = (3.0 / 2.0) * t2 + (-4.0) * t3 + (5.0 / 2.0) * t4;
    return c;
}

void dense_eval(f64 theta, f64 dir, f64 h, ArrayRef<f64> y_n, ArrayRef<f64> k1, ArrayRef<f64> k3,
                ArrayRef<f64> k4, ArrayRef<f64> k5, ArrayRef<f64> k6, ArrayRef<f64> k7,
                MutArrayRef<f64> out) noexcept {
    const DenseCoeffs c = dense_coeffs(theta);
    const usize d = y_n.size();
    const f64 dh = dir * h;
    for (usize i = 0; i < d; ++i) {
        out[i] = y_n[i] + dh * (c.b1 * k1[i] + c.b3 * k3[i] + c.b4 * k4[i] + c.b5 * k5[i] +
                                c.b6 * k6[i] + c.b7 * k7[i]);
    }
}

void dense_deriv(f64 theta, ArrayRef<f64> k1, ArrayRef<f64> k3, ArrayRef<f64> k4,
                 ArrayRef<f64> k5, ArrayRef<f64> k6, ArrayRef<f64> k7,
                 MutArrayRef<f64> out) noexcept {
    const f64 t2 = theta * theta;
    const f64 t3 = t2 * theta;
    const f64 db1 = 1.0 + (-183.0 / 32.0) * theta + (37.0 / 4.0) * t2 + (-145.0 / 32.0) * t3;
    const f64 db3 = (3000.0 / 371.0) * theta + (-1000.0 / 53.0) * t2 + (4000.0 / 371.0) * t3;
    const f64 db4 = (-125.0 / 16.0) * theta + (125.0 / 4.0) * t2 + (-375.0 / 16.0) * t3;
    const f64 db5 = (9477.0 / 1696.0) * theta + (-2187.0 / 106.0) * t2 + (25515.0 / 1696.0) * t3;
    const f64 db6 = (-22.0 / 7.0) * theta + 11.0 * t2 + (-55.0 / 7.0) * t3;
    const f64 db7 = 3.0 * theta - 12.0 * t2 + 10.0 * t3;
    const usize d = k1.size();
    for (usize i = 0; i < d; ++i) {
        out[i] = db1 * k1[i] + db3 * k3[i] + db4 * k4[i] + db5 * k5[i] +
                 db6 * k6[i] + db7 * k7[i];
    }
}

} // namespace dp5

// ============================================================================
// Bogacki-Shampine 3(2) tableau
// ============================================================================

namespace bs23 {

constexpr f64 kC2 = 1.0 / 2.0;
constexpr f64 kC3 = 3.0 / 4.0;

constexpr f64 kA21 = 1.0 / 2.0;
constexpr f64 kA31 = 0.0;
constexpr f64 kA32 = 3.0 / 4.0;

constexpr f64 kB1 = 2.0 / 9.0;
constexpr f64 kB2 = 1.0 / 3.0;
constexpr f64 kB3 = 4.0 / 9.0;

constexpr f64 kE1 = 2.0 / 9.0 - 7.0 / 24.0;
constexpr f64 kE2 = 1.0 / 3.0 - 1.0 / 4.0;
constexpr f64 kE3 = 4.0 / 9.0 - 1.0 / 3.0;
constexpr f64 kE4 = 0.0 - 1.0 / 8.0;

} // namespace bs23

} // namespace

// ============================================================================
// ode45 (Dormand-Prince 5(4))
// ============================================================================

Result<Solution> ode45(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
                       Allocator* alloc) {
    f64 dir = 1.0;
    KEEL_TRY(validate_ode_inputs(rhs, tspan, y0, opts, dir));

    Solution sol(alloc);
    sol.dim = y0.size();

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();
    const f64 df = as<f64>(d);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> y(d, salloc);
    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    Array<f64> k1(d, salloc), k2(d, salloc), k3(d, salloc), k4(d, salloc);
    Array<f64> k5(d, salloc), k6(d, salloc), k7(d, salloc);
    Array<f64> ytmp(d, salloc), y_new(d, salloc), yint(d, salloc);

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(k1.data(), d))) {
        return ErrorCode::Cancelled;
    }

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(k1.data(), d), opts, 1.0 / 5.0, ytmp, k2,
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
    append_ode_row(yp_rows, ArrayRef<f64>(k1.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 4;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail =
        (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        f64 trial_h = min(h, dist_to_end);
        trial_h = min(trial_h, opts.max_step);
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);

        for (usize i = 0; i < d; ++i) ytmp[i] = y[i] + dh * (dp5::kA21 * k1[i]);
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC2 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k2.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA31 * k1[i] + dp5::kA32 * k2[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC3 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k3.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (dp5::kA41 * k1[i] + dp5::kA42 * k2[i] + dp5::kA43 * k3[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC4 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k4.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] +
                      dh * (dp5::kA51 * k1[i] + dp5::kA52 * k2[i] + dp5::kA53 * k3[i] +
                            dp5::kA54 * k4[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dp5::kC5 * dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k5.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] +
                      dh * (dp5::kA61 * k1[i] + dp5::kA62 * k2[i] + dp5::kA63 * k3[i] +
                            dp5::kA64 * k4[i] + dp5::kA65 * k5[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + dh, ArrayRef<f64>(ytmp.data(), d), MutArrayRef<f64>(k6.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            y_new[i] = y[i] +
                       dh * (dp5::kB1 * k1[i] + dp5::kB3 * k3[i] + dp5::kB4 * k4[i] +
                             dp5::kB5 * k5[i] + dp5::kB6 * k6[i]);
        }

        ++sol.num_fevals;
        if (!rhs(t + dh, ArrayRef<f64>(y_new.data(), d), MutArrayRef<f64>(k7.data(), d))) {
            return ErrorCode::Cancelled;
        }

        f64 err_norm = 0.0;
        for (usize i = 0; i < d; ++i) {
            const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * max(keel::abs(y[i]), keel::abs(y_new[i]));
            const f64 er = dh * (dp5::kE1 * k1[i] + dp5::kE3 * k3[i] + dp5::kE4 * k4[i] +
                                 dp5::kE5 * k5[i] + dp5::kE6 * k6[i] + dp5::kE7 * k7[i]);
            const f64 r = er / sc;
            err_norm += r * r;
        }
        err_norm = keel::sqrt(err_norm / df);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            const f64 t_old = t;
            const f64 t_new = hitting_end ? tf : (t + dh);

            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                dp5::dense_eval(theta, dir, trial_h, ArrayRef<f64>(y.data(), d),
                                ArrayRef<f64>(k1.data(), d), ArrayRef<f64>(k3.data(), d),
                                ArrayRef<f64>(k4.data(), d), ArrayRef<f64>(k5.data(), d),
                                ArrayRef<f64>(k6.data(), d), ArrayRef<f64>(k7.data(), d),
                                out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                dp5::dense_deriv(theta, ArrayRef<f64>(k1.data(), d), ArrayRef<f64>(k3.data(), d),
                                 ArrayRef<f64>(k4.data(), d), ArrayRef<f64>(k5.data(), d),
                                 ArrayRef<f64>(k6.data(), d), ArrayRef<f64>(k7.data(), d),
                                 out);
            };

            f64 term_t = 0.0;
            Array<f64> term_y(salloc);
            if (!events.detect_step(opts.events, t_old, dh, d, ArrayRef<f64>(y_new.data(), d),
                                    interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
                return ErrorCode::Cancelled;
            }

            emit_accepted_step(
                emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
                ArrayRef<f64>(term_y.data(), term_y.size()), t_old, t_new, dh, hitting_end, d,
                ArrayRef<f64>(y_new.data(), d), ArrayRef<f64>(k7.data(), d),
                interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

            t = terminated ? term_t : t_new;
            if (terminated) {
                for (usize i = 0; i < d; ++i) y[i] = term_y[i];
                break;
            }
            swap(y, y_new);
            swap(k1, k7);
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * keel::pow(1.0 / err_norm, 1.0 / 5.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            f64 fac = is_finite(err_norm) ? (0.9 * keel::pow(1.0 / err_norm, 1.0 / 5.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if (failed_in_a_row > max_fail) {
                return ErrorCode::NotConverged;
            }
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
// ode23 (Bogacki-Shampine 3(2))
// ============================================================================

Result<Solution> ode23(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0, const Options& opts,
                       Allocator* alloc) {
    f64 dir = 1.0;
    KEEL_TRY(validate_ode_inputs(rhs, tspan, y0, opts, dir));

    Solution sol(alloc);
    sol.dim = y0.size();

    const usize nspan = tspan.size();
    const f64 t0 = tspan[0];
    const f64 tf = tspan[nspan - 1];
    const usize d = y0.size();
    const f64 df = as<f64>(d);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> y(d, salloc);
    for (usize i = 0; i < d; ++i) y[i] = y0[i];

    Array<f64> k1(d, salloc), k2(d, salloc), k3(d, salloc), k4(d, salloc);
    Array<f64> ytmp(d, salloc), y_new(d, salloc), yint(d, salloc);

    ++sol.num_fevals;
    if (!rhs(t0, ArrayRef<f64>(y.data(), d), MutArrayRef<f64>(k1.data(), d))) {
        return ErrorCode::Cancelled;
    }

    f64 h = 0.0;
    if (!compute_ode_initial_step(rhs, t0, tf, dir, ArrayRef<f64>(y.data(), d),
                                  ArrayRef<f64>(k1.data(), d), opts, 1.0 / 3.0, ytmp, k2,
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
    append_ode_row(yp_rows, ArrayRef<f64>(k1.data(), d));

    const bool emit_at_tspan = (nspan > 2);
    const i32 req_refine = (opts.refine > 0) ? opts.refine : 1;
    const i32 refine = emit_at_tspan ? 1 : max(as<i32>(1), req_refine);
    usize next_span_idx = 1;

    f64 t = t0;
    const i32 max_steps = (opts.max_steps > 0) ? opts.max_steps : 100000;
    const i32 max_fail =
        (opts.max_consecutive_failures > 0) ? opts.max_consecutive_failures : 10;
    i32 step_count = 0;
    i32 failed_in_a_row = 0;
    bool terminated = false;

    while ((dir > 0.0 ? (t < tf) : (t > tf)) && step_count < max_steps && !terminated) {
        ++step_count;
        const f64 dist_to_end = (tf - t) * dir;
        f64 trial_h = min(h, dist_to_end);
        trial_h = min(trial_h, opts.max_step);
        const bool hitting_end = (trial_h == dist_to_end);
        const f64 dh = hitting_end ? (tf - t) : (dir * trial_h);

        for (usize i = 0; i < d; ++i) ytmp[i] = y[i] + dh * (bs23::kA21 * k1[i]);
        ++sol.num_fevals;
        if (!rhs(t + bs23::kC2 * dh, ArrayRef<f64>(ytmp.data(), d),
                 MutArrayRef<f64>(k2.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            ytmp[i] = y[i] + dh * (bs23::kA31 * k1[i] + bs23::kA32 * k2[i]);
        }
        ++sol.num_fevals;
        if (!rhs(t + bs23::kC3 * dh, ArrayRef<f64>(ytmp.data(), d),
                 MutArrayRef<f64>(k3.data(), d))) {
            return ErrorCode::Cancelled;
        }

        for (usize i = 0; i < d; ++i) {
            y_new[i] = y[i] + dh * (bs23::kB1 * k1[i] + bs23::kB2 * k2[i] + bs23::kB3 * k3[i]);
        }

        ++sol.num_fevals;
        if (!rhs(t + dh, ArrayRef<f64>(y_new.data(), d), MutArrayRef<f64>(k4.data(), d))) {
            return ErrorCode::Cancelled;
        }

        f64 err_norm = 0.0;
        for (usize i = 0; i < d; ++i) {
            const f64 sc = atol_at(opts.abs_tol, i) + opts.rel_tol * max(keel::abs(y[i]), keel::abs(y_new[i]));
            const f64 er =
                dh * (bs23::kE1 * k1[i] + bs23::kE2 * k2[i] + bs23::kE3 * k3[i] + bs23::kE4 * k4[i]);
            const f64 r = er / sc;
            err_norm += r * r;
        }
        err_norm = keel::sqrt(err_norm / df);

        if (is_finite(err_norm) && err_norm <= 1.0) {
            ++sol.num_steps;
            const f64 t_old = t;
            const f64 t_new = hitting_end ? tf : (t + dh);

            auto interp_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_interp(theta, dh, ArrayRef<f64>(y.data(), d),
                               ArrayRef<f64>(y_new.data(), d),
                               ArrayRef<f64>(k1.data(), d), ArrayRef<f64>(k4.data(), d),
                               out);
            };
            auto deriv_fn = [&](f64 theta, MutArrayRef<f64> out) {
                hermite_deriv(theta, dh, ArrayRef<f64>(y.data(), d),
                              ArrayRef<f64>(y_new.data(), d),
                              ArrayRef<f64>(k1.data(), d), ArrayRef<f64>(k4.data(), d),
                              out);
            };

            f64 term_t = 0.0;
            Array<f64> term_y(salloc);
            if (!events.detect_step(opts.events, t_old, dh, d, ArrayRef<f64>(y_new.data(), d),
                                    interp_fn, sol, yint, terminated, term_t, term_y, salloc)) {
                return ErrorCode::Cancelled;
            }

            emit_accepted_step(
                emit_at_tspan, tspan, next_span_idx, refine, terminated, term_t,
                ArrayRef<f64>(term_y.data(), term_y.size()), t_old, t_new, dh, hitting_end, d,
                ArrayRef<f64>(y_new.data(), d), ArrayRef<f64>(k4.data(), d),
                interp_fn, deriv_fn, yint, sol, y_rows, yp_rows);

            t = terminated ? term_t : t_new;
            if (terminated) {
                for (usize i = 0; i < d; ++i) y[i] = term_y[i];
                break;
            }
            swap(y, y_new);
            swap(k1, k4);
            failed_in_a_row = 0;

            f64 fac = (err_norm < 1e-300) ? 5.0 : (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0));
            fac = min(5.0, max(0.2, fac));
            h = min(trial_h * fac, opts.max_step);
        } else {
            ++sol.num_failed_steps;
            ++failed_in_a_row;
            f64 fac = is_finite(err_norm) ? (0.9 * keel::pow(1.0 / err_norm, 1.0 / 3.0)) : 0.1;
            fac = max(0.1, min(0.5, fac));
            h = trial_h * fac;
            if (failed_in_a_row > max_fail) {
                return ErrorCode::NotConverged;
            }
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
