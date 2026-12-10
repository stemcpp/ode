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
using keel::Result;
using keel::u8;
using keel::usize;

/// RHS callback signature: evaluate dy/dt = f(t, y).
/// `y` and `dydt` both have length `y0.size()`.
/// Return `true` on success, or `false` to abort integration (`ErrorCode::Cancelled`).
using RhsFn = FunctionRef<bool(f64 t, ArrayRef<f64> y, MutArrayRef<f64> dydt)>;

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

/// Solver configuration for `ode45`, `ode23`, and `ode15s`.
struct Options {
    f64 rel_tol = 1e-3;
    /// Absolute tolerance: empty uses default scalar 1e-6; length 1 is scalar;
    /// length `y0.size()` applies per-component tolerances.
    ArrayRef<f64> abs_tol{};
    f64 max_step = Limits<f64>::infinity();
    /// Initial step size (> 0 to override automatic Hairer-Norsett-Wanner selection).
    f64 initial_step = 0.0;
    /// Output refinement factor for 2-point tspan: 0 uses solver default
    /// (4 for `ode45`, 1 for `ode23` / `ode15s`). Ignored when `tspan.size() > 2`.
    i32 refine = 0;
    i32 max_steps = 100000;
    i32 max_consecutive_failures = 10;
    /// Optional event location callback (empty if no event detection).
    EventsFn events = {};
};

/// Result of a successful ODE integration.
struct Solution {
    Array<f64> t;      ///< Time points, length m.
    Array<f64> y;      ///< States in column-major layout (m x d): entry (step, comp) at comp * m + step.
    Array<f64> te;     ///< Event times, length m_ev.
    Array<f64> ye;     ///< Event states in column-major layout (m_ev x d).
    Array<f64> ie;     ///< 1-based event component indices, length m_ev.
    usize dim = 0;     ///< State dimension d.
    usize num_steps = 0;
    usize num_failed_steps = 0;
    usize num_fevals = 0;

    Solution() noexcept = default;
    explicit Solution(Allocator* alloc) noexcept
        : t(alloc), y(alloc), te(alloc), ye(alloc), ie(alloc) {}

    [[nodiscard]] usize num_points() const noexcept { return t.size(); }

    [[nodiscard]] MatRef<f64> y_view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(y.as_ref(), t.size(), dim);
    }

    [[nodiscard]] f64 at(usize step, usize comp) const noexcept {
        KEEL_BOUNDS_ASSERT(step < t.size() && comp < dim);
        return y[comp * t.size() + step];
    }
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

} // namespace stem::ode
