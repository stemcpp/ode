#pragma once

#include "keel/array.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::ode {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::f64;
using keel::FunctionRef;
using keel::i32;
using keel::Limits;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::StridedVecRef;
using keel::u8;
using keel::usize;

/// RHS callback signature: evaluate dy/dt = f(t, y).
/// `y` and `dydt` both have length `y0.size()`.
/// Return `true` on success, or `false` to abort integration (`ErrorCode::Cancelled`).
using RhsFn = FunctionRef<bool(f64 t, ArrayRef<f64> y, MutArrayRef<f64> dydt)>;

/// Implicit DAE/ODE callback signature: evaluate residual F(t, y, yp) = 0.
/// `y`, `yp`, and `residual_out` all have length `y0.size()`.
/// Return `true` on success, or `false` to abort (`ErrorCode::Cancelled`).
using ImplicitRhsFn = FunctionRef<bool(f64 t, ArrayRef<f64> y, ArrayRef<f64> yp, MutArrayRef<f64> residual_out)>;

/// Delay differential equation callback signature: evaluate dy/dt = f(t, y, Z).
/// `z_lags` has `dim` rows and `lags.size()` columns (column-major; column j is y(t - lags[j])).
/// Return `true` on success, or `false` to abort (`ErrorCode::Cancelled`).
using DdeRhsFn = FunctionRef<bool(f64 t, ArrayRef<f64> y, MatRef<f64> z_lags, MutArrayRef<f64> dydt)>;

/// History callback signature for DDEs: evaluate y(t) for t <= t0 into `y_out` (length `dim`).
/// Return `true` on success, or `false` to abort (`ErrorCode::Cancelled`).
using HistoryFn = FunctionRef<bool(f64 t, MutArrayRef<f64> y_out)>;

/// Boundary condition callback signature for BVPs: evaluate residual g(y(a), y(b)) = 0.
/// `ya`, `yb`, and `res_out` all have length `dim`.
/// Return `true` on success, or `false` to abort (`ErrorCode::Cancelled`).
using BvpBcFn = FunctionRef<bool(ArrayRef<f64> ya, ArrayRef<f64> yb, MutArrayRef<f64> res_out)>;

/// Mutable buffer filled by an @ref EventsFn callback.
struct EventSink {
    Array<f64> value;       ///< Event function values; crossings at zero are detected.
    Array<f64> isterminal;  ///< Non-zero halts integration at the event.
    Array<f64> direction;   ///< +1 rising only, -1 falling only, 0 either direction.

    explicit EventSink(Allocator* alloc = nullptr) noexcept
        : value(alloc), isterminal(alloc), direction(alloc) {}
};

/// Events callback signature: evaluate event functions `[value, isterminal, direction] = events(t, y)`.
/// Return `true` on success, or `false` to abort integration (`ErrorCode::Cancelled`).
using EventsFn = FunctionRef<bool(f64 t, ArrayRef<f64> y, EventSink& out)>;

/// Solver configuration for IVP, DAE, and DDE solvers.
struct Options {
    f64 rel_tol = 1e-3;
    /// Absolute tolerance: empty uses default scalar 1e-6; length 1 is scalar;
    /// length `y0.size()` applies per-component tolerances.
    ArrayRef<f64> abs_tol{};
    f64 max_step = Limits<f64>::infinity();
    /// Initial step size (> 0 to override automatic Hairer-Norsett-Wanner selection).
    f64 initial_step = 0.0;
    /// Output refinement factor for 2-point tspan: 0 uses solver default
    /// (4 for `ode45`, 1 for all other solvers). Ignored when `tspan.size() > 2`.
    i32 refine = 0;
    i32 max_steps = 100000;
    i32 max_consecutive_failures = 10;
    /// Optional event location callback (empty if no event detection).
    EventsFn events = {};
};

/// Result of a successful ODE/DAE/DDE/BVP integration.
struct Solution {
    Array<f64> t;      ///< Time/mesh points, length m.
    Array<f64> y;      ///< States in column-major layout (m x d): entry (step, comp) at comp * m + step.
    Array<f64> yp;     ///< Derivatives in column-major layout (m x d): entry (step, comp) at comp * m + step.
    Array<f64> te;     ///< Event times, length m_ev.
    Array<f64> ye;     ///< Event states in column-major layout (m_ev x d).
    Array<f64> ie;     ///< 1-based event component indices, length m_ev.
    usize dim = 0;     ///< State dimension d.
    usize num_steps = 0;
    usize num_failed_steps = 0;
    usize num_fevals = 0;

    Solution() noexcept = default;
    explicit Solution(Allocator* alloc) noexcept
        : t(alloc), y(alloc), yp(alloc), te(alloc), ye(alloc), ie(alloc) {}

    [[nodiscard]] usize num_points() const noexcept { return t.size(); }

    [[nodiscard]] MatRef<f64> y_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(y.as_ref(), t.size(), dim);
    }

    [[nodiscard]] MatRef<f64> yp_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(yp.as_ref(), t.size(), dim);
    }

    [[nodiscard]] f64 at(usize step, usize comp) const noexcept {
        KEEL_BOUNDS_ASSERT(step < t.size() && comp < dim);
        return y[comp * t.size() + step];
    }

    [[nodiscard]] f64 yp_at(usize step, usize comp) const noexcept {
        KEEL_BOUNDS_ASSERT(step < t.size() && comp < dim);
        return yp[comp * t.size() + step];
    }

    [[nodiscard]] StridedVecRef<f64> yp_at(usize step) const noexcept KEEL_LIFETIMEBOUND {
        return yp_view().row(step);
    }
};

/// Result of consistent initial condition computation (`decic`).
struct DecicResult {
    Array<f64> y0_mod;   ///< Consistent initial state vector, length dim.
    Array<f64> yp0_mod;  ///< Consistent initial derivative vector, length dim.
    f64 resnorm = 0.0;   ///< Euclidean norm ||F(t0, y0_mod, yp0_mod)||_2.

    DecicResult() noexcept = default;
    explicit DecicResult(Allocator* alloc) noexcept
        : y0_mod(alloc), yp0_mod(alloc) {}
};

enum class TspanIssue : u8 {
    Ok = 0,
    TooShort,
    NonFinite,
    ZeroSpan,
    NonMonotonic,
};

[[nodiscard]] TspanIssue validate_tspan(ArrayRef<f64> tspan, f64* out_dir = nullptr) noexcept;

/// Explicit Dormand-Prince 5(4) adaptive Runge-Kutta integrator with FSAL
/// and Shampine's free 4th-order dense output.
[[nodiscard]] Result<Solution> ode45(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                     const Options& opts = {}, Allocator* alloc = nullptr);

/// Explicit Bogacki-Shampine 3(2) adaptive Runge-Kutta integrator with FSAL
/// and cubic Hermite dense output.
[[nodiscard]] Result<Solution> ode23(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                     const Options& opts = {}, Allocator* alloc = nullptr);

/// Variable-order (1..5) stiff Numerical Differentiation Formula (NDF) solver
/// with numerical finite-difference Jacobian, modified Newton iteration, and step/order control.
[[nodiscard]] Result<Solution> ode15s(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                      const Options& opts = {}, Allocator* alloc = nullptr);

/// Modified Rosenbrock 2(3) stiff ODE solver with finite-difference Jacobian and time derivative.
[[nodiscard]] Result<Solution> ode23s(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                      const Options& opts = {}, Allocator* alloc = nullptr);

/// Trapezoidal rule (order 2) moderately stiff solver with free cubic Hermite interpolant
/// and modified Newton iteration.
[[nodiscard]] Result<Solution> ode23t(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                      const Options& opts = {}, Allocator* alloc = nullptr);

/// TR-BDF2 (trapezoidal + BDF2, order 2, L-stable) stiff ODE solver
/// with shared iteration matrix and modified Newton iteration.
[[nodiscard]] Result<Solution> ode23tb(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                       const Options& opts = {}, Allocator* alloc = nullptr);

/// Variable-step, variable-order (1..12) Adams-Bashforth-Moulton PECE solver
/// using Shampine & Gordon modified divided differences.
[[nodiscard]] Result<Solution> ode113(RhsFn rhs, ArrayRef<f64> tspan, ArrayRef<f64> y0,
                                      const Options& opts = {}, Allocator* alloc = nullptr);

/// Compute consistent initial conditions (y0_mod, yp0_mod) satisfying F(t0, y0, yp0) = 0
/// via damped Newton / SVD minimum-norm pseudoinverse on free components.
/// `fixed_y0` and `fixed_yp0` use non-zero for fixed components, 0 for free (empty => all free).
[[nodiscard]] Result<DecicResult> decic(ImplicitRhsFn fn, f64 t0,
                                        ArrayRef<f64> y0, ArrayRef<u8> fixed_y0,
                                        ArrayRef<f64> yp0, ArrayRef<u8> fixed_yp0,
                                        const Options& opts = {}, Allocator* alloc = nullptr);

/// Fully implicit DAE/ODE solver F(t, y, y') = 0 using variable-step BDF1/BDF2
/// and damped/modified Newton iteration.
[[nodiscard]] Result<Solution> ode15i(ImplicitRhsFn fn, ArrayRef<f64> tspan,
                                      ArrayRef<f64> y0, ArrayRef<f64> yp0,
                                      const Options& opts = {}, Allocator* alloc = nullptr);

/// Delay differential equation solver with constant non-negative lags using Bogacki-Shampine 3(2),
/// propagated discontinuity tracking (`t0 + m * lag`, m = 1..4), and cubic Hermite lag interpolation.
[[nodiscard]] Result<Solution> dde23(DdeRhsFn rhs, ArrayRef<f64> lags, HistoryFn history,
                                     ArrayRef<f64> tspan, usize dim,
                                     const Options& opts = {}, Allocator* alloc = nullptr);

/// Overload of @ref dde23 for constant history vector `history_y0` (length `dim`).
[[nodiscard]] Result<Solution> dde23(DdeRhsFn rhs, ArrayRef<f64> lags, ArrayRef<f64> history_y0,
                                     ArrayRef<f64> tspan, const Options& opts = {},
                                     Allocator* alloc = nullptr);

/// Cubic Hermite interpolation of an ODE/DDE/BVP solution `(sol_x, sol_y, sol_yp)` at `tint`.
/// `sol_y` and `sol_yp` have shape `(sol_x.size() x dim)` (column-major, matching `Solution::y_view()`).
/// `sxint_out` must have shape `(tint.size() x dim)`; `spxint_out` is optional (empty or `(tint.size() x dim)`).
[[nodiscard]] keel::Error deval(ArrayRef<f64> sol_x, MatRef<f64> sol_y, MatRef<f64> sol_yp,
                                  ArrayRef<f64> tint, MutMatRef<f64> sxint_out,
                                  MutMatRef<f64> spxint_out = {}, Allocator* alloc = nullptr);

/// Convenience overload of @ref deval accepting a @ref Solution directly.
[[nodiscard]] keel::Error deval(const Solution& sol, ArrayRef<f64> tint,
                                  MutMatRef<f64> sxint_out, MutMatRef<f64> spxint_out = {},
                                  Allocator* alloc = nullptr);

/// 4th-order Lobatto IIIA / Simpson collocation BVP solver with damped Newton and residual-based mesh adaptation.
/// `y_init` has shape `(x_init.size() x dim)` (column-major, matching `Solution::y_view()`).
[[nodiscard]] Result<Solution> bvp4c(RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x_init, MatRef<f64> y_init,
                                     f64 rel_tol = 1e-3, f64 abs_tol = 1e-6, i32 n_max = 1000,
                                     Allocator* alloc = nullptr);

/// High-accuracy BVP solver using Lobatto IIIA collocation with tightened residual/mesh tolerances.
/// `y_init` has shape `(x_init.size() x dim)` (column-major, matching `Solution::y_view()`).
[[nodiscard]] Result<Solution> bvp5c(RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x_init, MatRef<f64> y_init,
                                     f64 rel_tol = 1e-3, f64 abs_tol = 1e-6, i32 n_max = 1000,
                                     Allocator* alloc = nullptr);

} // namespace stem::ode
