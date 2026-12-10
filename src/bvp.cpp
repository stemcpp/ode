#include "stem/ode.h"
#include "events_internal.hpp"

#include "keel/linalg.h"

namespace stem::ode {

using keel::ArenaTemp;
using keel::as;
using keel::Error;
using keel::ErrorCode;
using keel::is_finite;
using keel::max;
using keel::min;

namespace {

using detail::finalize_ode_colmajor;
using detail::hermite_deriv;
using detail::hermite_interp;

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

[[nodiscard]] bool eval_bvp_residual(
    RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x, ArrayRef<f64> z,
    usize d, usize n, Array<f64>& f_nodes, Array<f64>& ym, Array<f64>& fm,
    Array<f64>& r_out, usize& fevals) {
    for (usize k = 0; k < n; ++k) {
        ++fevals;
        if (!odefun(x[k], ArrayRef<f64>(&z[k * d], d), MutArrayRef<f64>(&f_nodes[k * d], d))) {
            return false;
        }
    }
    if (!bcfun(ArrayRef<f64>(&z[0], d), ArrayRef<f64>(&z[(n - 1) * d], d),
               MutArrayRef<f64>(r_out.data(), d))) {
        return false;
    }
    for (usize k = 0; k + 1 < n; ++k) {
        const f64 h = x[k + 1] - x[k];
        const f64 xm = 0.5 * (x[k] + x[k + 1]);
        const usize off_k = k * d;
        const usize off_k1 = (k + 1) * d;
        for (usize i = 0; i < d; ++i) {
            ym[i] = 0.5 * (z[off_k + i] + z[off_k1 + i]) -
                    (h / 8.0) * (f_nodes[off_k1 + i] - f_nodes[off_k + i]);
        }
        ++fevals;
        if (!odefun(xm, ArrayRef<f64>(ym.data(), d), MutArrayRef<f64>(fm.data(), d))) {
            return false;
        }
        const usize r_off = d + k * d;
        for (usize i = 0; i < d; ++i) {
            r_out[r_off + i] =
                z[off_k1 + i] - z[off_k + i] -
                (h / 6.0) * (f_nodes[off_k + i] + 4.0 * fm[i] + f_nodes[off_k1 + i]);
        }
    }
    return true;
}

[[nodiscard]] bool build_bvp_jacobian(
    RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x, ArrayRef<f64> z,
    ArrayRef<f64> f_nodes, ArrayRef<f64> r_bc, usize d, usize n,
    Array<f64>& j_all, Array<f64>& j_nodes, Array<f64>& jm,
    Array<f64>& dym0, Array<f64>& dym1,
    Array<f64>& ywork, Array<f64>& fwork, Array<f64>& ym, Array<f64>& fm,
    usize& fevals) {
    const usize ntot = d * n;
    for (usize i = 0; i < ntot * ntot; ++i) j_all[i] = 0.0;

    // Boundary condition Jacobians d(bc)/d(y0) and d(bc)/d(y_{n-1}).
    for (usize j = 0; j < d; ++j) {
        ywork[j] = z[j];
    }
    for (usize j = 0; j < d; ++j) {
        const f64 h = max(1e-8, 1e-8 * keel::abs(z[j]));
        const f64 saved = ywork[j];
        ywork[j] = saved + h;
        const f64 actual_h = ywork[j] - saved;
        if (!bcfun(ArrayRef<f64>(ywork.data(), d), ArrayRef<f64>(&z[(n - 1) * d], d),
                   MutArrayRef<f64>(fwork.data(), d))) {
            return false;
        }
        for (usize i = 0; i < d; ++i) {
            j_all[j * ntot + i] = (fwork[i] - r_bc[i]) / actual_h;
        }
        ywork[j] = saved;
    }

    const usize last_off = (n - 1) * d;
    for (usize j = 0; j < d; ++j) ywork[j] = z[last_off + j];
    for (usize j = 0; j < d; ++j) {
        const f64 h = max(1e-8, 1e-8 * keel::abs(z[last_off + j]));
        const f64 saved = ywork[j];
        ywork[j] = saved + h;
        const f64 actual_h = ywork[j] - saved;
        if (!bcfun(ArrayRef<f64>(&z[0], d), ArrayRef<f64>(ywork.data(), d),
                   MutArrayRef<f64>(fwork.data(), d))) {
            return false;
        }
        for (usize i = 0; i < d; ++i) {
            j_all[(last_off + j) * ntot + i] = (fwork[i] - r_bc[i]) / actual_h;
        }
        ywork[j] = saved;
    }

    // Node Jacobians J_k = df/dy(x_k, y_k).
    for (usize k = 0; k < n; ++k) {
        const usize off = k * d;
        for (usize i = 0; i < d; ++i) ywork[i] = z[off + i];
        for (usize j = 0; j < d; ++j) {
            const f64 h = max(1e-8, 1e-8 * keel::abs(z[off + j]));
            const f64 saved = ywork[j];
            ywork[j] = saved + h;
            const f64 actual_h = ywork[j] - saved;
            ++fevals;
            if (!odefun(x[k], ArrayRef<f64>(ywork.data(), d), MutArrayRef<f64>(fwork.data(), d))) {
                return false;
            }
            for (usize i = 0; i < d; ++i) {
                j_nodes[k * d * d + j * d + i] = (fwork[i] - f_nodes[off + i]) / actual_h;
            }
            ywork[j] = saved;
        }
    }

    // Collocation interval blocks via chain rule.
    for (usize k = 0; k + 1 < n; ++k) {
        const f64 h = x[k + 1] - x[k];
        const f64 xm = 0.5 * (x[k] + x[k + 1]);
        const usize off_k = k * d;
        const usize off_k1 = (k + 1) * d;
        for (usize i = 0; i < d; ++i) {
            ym[i] = 0.5 * (z[off_k + i] + z[off_k1 + i]) -
                    (h / 8.0) * (f_nodes[off_k1 + i] - f_nodes[off_k + i]);
        }
        ++fevals;
        if (!odefun(xm, ArrayRef<f64>(ym.data(), d), MutArrayRef<f64>(fm.data(), d))) {
            return false;
        }
        for (usize i = 0; i < d; ++i) ywork[i] = ym[i];
        for (usize j = 0; j < d; ++j) {
            const f64 del = max(1e-8, 1e-8 * keel::abs(ym[j]));
            const f64 saved = ywork[j];
            ywork[j] = saved + del;
            const f64 actual_del = ywork[j] - saved;
            ++fevals;
            if (!odefun(xm, ArrayRef<f64>(ywork.data(), d), MutArrayRef<f64>(fwork.data(), d))) {
                return false;
            }
            for (usize i = 0; i < d; ++i) {
                jm[j * d + i] = (fwork[i] - fm[i]) / actual_del;
            }
            ywork[j] = saved;
        }

        const f64* jk = &j_nodes[k * d * d];
        const f64* jk1 = &j_nodes[(k + 1) * d * d];
        for (usize j = 0; j < d; ++j) {
            for (usize i = 0; i < d; ++i) {
                const f64 eye = (i == j) ? 0.5 : 0.0;
                dym0[j * d + i] = eye + (h / 8.0) * jk[j * d + i];
                dym1[j * d + i] = eye - (h / 8.0) * jk1[j * d + i];
            }
        }

        const usize row_base = d + k * d;
        for (usize j = 0; j < d; ++j) {
            for (usize i = 0; i < d; ++i) {
                f64 jm_dym0 = 0.0;
                f64 jm_dym1 = 0.0;
                for (usize p = 0; p < d; ++p) {
                    const f64 jm_ip = jm[p * d + i];
                    jm_dym0 += jm_ip * dym0[j * d + p];
                    jm_dym1 += jm_ip * dym1[j * d + p];
                }
                const f64 eye = (i == j) ? 1.0 : 0.0;
                j_all[(off_k + j) * ntot + (row_base + i)] =
                    -eye - (h / 6.0) * (jk[j * d + i] + 4.0 * jm_dym0);
                j_all[(off_k1 + j) * ntot + (row_base + i)] =
                    eye - (h / 6.0) * (jk1[j * d + i] + 4.0 * jm_dym1);
            }
        }
    }
    return true;
}

[[nodiscard]] Result<Solution> solve_bvp_impl(
    RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x_init, MatRef<f64> y_init,
    f64 rel_tol, f64 abs_tol, i32 n_max, usize min_init_pts, f64 tol_scale,
    Allocator* alloc) {
    if (odefun.empty() || bcfun.empty()) return ErrorCode::InvalidArgument;
    f64 dir = 1.0;
    if (validate_tspan(x_init, &dir) != TspanIssue::Ok) return ErrorCode::InvalidArgument;
    const usize n0 = x_init.size();
    const usize d = y_init.cols();
    if (d == 0 || y_init.rows() != n0) return ErrorCode::InvalidArgument;
    if (!is_finite(rel_tol) || !(rel_tol > 0.0) || !is_finite(abs_tol) || !(abs_tol > 0.0) ||
        n_max < 2) {
        return ErrorCode::InvalidArgument;
    }
    for (usize r = 0; r < n0; ++r) {
        for (usize c = 0; c < d; ++c) {
            if (!is_finite(y_init(r, c))) return ErrorCode::InvalidArgument;
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> x(salloc);
    Array<f64> z(salloc);

    const usize max_pts = as<usize>(n_max);
    if (n0 < min_init_pts && max_pts > n0) {
        const usize target_n = min(max_pts, min_init_pts);
        x.resize(target_n);
        z.resize(target_n * d);
        const f64 x0 = x_init[0];
        const f64 xf = x_init[n0 - 1];
        for (usize k = 0; k < target_n; ++k) {
            const f64 s = as<f64>(k) / as<f64>(target_n - 1);
            const f64 xk = x0 + s * (xf - x0);
            x[k] = xk;
            // Piecewise linear interpolation of initial guess y_init.
            usize seg = 0;
            while (seg + 2 < n0 && (dir > 0.0 ? (x_init[seg + 1] < xk) : (x_init[seg + 1] > xk))) {
                ++seg;
            }
            const f64 hseg = x_init[seg + 1] - x_init[seg];
            const f64 w = (keel::abs(hseg) > 1e-300) ? ((xk - x_init[seg]) / hseg) : 0.0;
            for (usize c = 0; c < d; ++c) {
                z[k * d + c] = (1.0 - w) * y_init(seg, c) + w * y_init(seg + 1, c);
            }
        }
    } else {
        x.resize(n0);
        z.resize(n0 * d);
        for (usize k = 0; k < n0; ++k) {
            x[k] = x_init[k];
            for (usize c = 0; c < d; ++c) {
                z[k * d + c] = y_init(k, c);
            }
        }
    }

    const f64 eff_rtol = rel_tol * tol_scale;
    const f64 eff_atol = abs_tol * tol_scale;
    const f64 newton_tol = max(1e-13, min(eff_atol, eff_rtol) * 1e-6);

    Array<f64> ym(d, salloc), fm(d, salloc), ywork(d, salloc), fwork(d, salloc);
    Array<f64> j_nodes_tmp_m(d * d, salloc), dym0(d * d, salloc), dym1(d * d, salloc);
    Array<f64> yq(d, salloc), ypq(d, salloc), fq(d, salloc);

    usize fevals = 0;
    usize mesh_passes = 0;
    bool newton_ok = false;

    for (i32 pass = 0; pass < 8; ++pass) {
        ++mesh_passes;
        const usize n = x.size();
        const usize ntot = d * n;

        Array<f64> f_nodes(ntot, salloc);
        Array<f64> r(ntot, salloc), neg_r(ntot, salloc), rn(ntot, salloc);
        Array<f64> zn(ntot, salloc), dz(ntot, salloc);
        Array<f64> j_all(ntot * ntot, salloc);
        Array<f64> j_nodes(n * d * d, salloc);

        if (!eval_bvp_residual(odefun, bcfun, ArrayRef<f64>(x.data(), n),
                               ArrayRef<f64>(z.data(), ntot), d, n, f_nodes, ym, fm, r, fevals)) {
            return ErrorCode::Cancelled;
        }
        f64 rnrm = l2_norm(ArrayRef<f64>(r.data(), ntot));
        if (!is_finite(rnrm)) return ErrorCode::NotConverged;

        newton_ok = (rnrm <= newton_tol);
        for (i32 iter = 0; iter < 40 && !newton_ok; ++iter) {
            if (!build_bvp_jacobian(odefun, bcfun, ArrayRef<f64>(x.data(), n),
                                    ArrayRef<f64>(z.data(), ntot),
                                    ArrayRef<f64>(f_nodes.data(), ntot),
                                    ArrayRef<f64>(r.data(), d), d, n,
                                    j_all, j_nodes, j_nodes_tmp_m, dym0, dym1,
                                    ywork, fwork, ym, fm, fevals)) {
                return ErrorCode::Cancelled;
            }
            for (usize i = 0; i < ntot; ++i) neg_r[i] = -r[i];

            const Error solve_err = keel::linalg::solve(
                MatRef<f64>(ArrayRef<f64>(j_all.data(), ntot * ntot), ntot, ntot),
                ArrayRef<f64>(neg_r.data(), ntot),
                MutArrayRef<f64>(dz.data(), ntot), salloc);
            if (solve_err.is_err() || !all_finite(ArrayRef<f64>(dz.data(), ntot))) {
                break;
            }

            f64 alpha = 1.0;
            bool improved = false;
            for (i32 bt = 0; bt < 15; ++bt) {
                for (usize i = 0; i < ntot; ++i) zn[i] = z[i] + alpha * dz[i];
                if (!eval_bvp_residual(odefun, bcfun, ArrayRef<f64>(x.data(), n),
                                       ArrayRef<f64>(zn.data(), ntot), d, n, f_nodes, ym, fm, rn, fevals)) {
                    return ErrorCode::Cancelled;
                }
                const f64 nn = l2_norm(ArrayRef<f64>(rn.data(), ntot));
                if (is_finite(nn) && nn < rnrm) {
                    for (usize i = 0; i < ntot; ++i) {
                        z[i] = zn[i];
                        r[i] = rn[i];
                    }
                    rnrm = nn;
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }

            const f64 step_nrm = alpha * l2_norm(ArrayRef<f64>(dz.data(), ntot));
            const f64 z_nrm = l2_norm(ArrayRef<f64>(z.data(), ntot));
            if (rnrm <= newton_tol) {
                newton_ok = true;
                break;
            }
            if (!improved || step_nrm <= 1e-12 * (1.0 + z_nrm)) {
                newton_ok = (rnrm <= max(1e-6, 100.0 * eff_atol));
                break;
            }
        }

        if (!newton_ok) {
            return ErrorCode::NotConverged;
        }

        // Recompute f_nodes at final converged z for residual estimation & Hermite interpolation.
        for (usize k = 0; k < n; ++k) {
            ++fevals;
            if (!odefun(x[k], ArrayRef<f64>(&z[k * d], d), MutArrayRef<f64>(&f_nodes[k * d], d))) {
                return ErrorCode::Cancelled;
            }
        }

        // Residual-based mesh error estimate at 4-point Lobatto interior points.
        const f64 inv_sqrt5 = 1.0 / keel::sqrt(5.0);
        const f64 thetas[2] = {0.5 * (1.0 - inv_sqrt5), 0.5 * (1.0 + inv_sqrt5)};
        Array<f64> interval_err(n - 1, 0.0, salloc);
        bool need_refine = false;
        for (usize k = 0; k + 1 < n; ++k) {
            const f64 h = x[k + 1] - x[k];
            const usize off0 = k * d;
            const usize off1 = (k + 1) * d;
            f64 max_e = 0.0;
            for (usize q = 0; q < 2; ++q) {
                const f64 th = thetas[q];
                hermite_interp(th, h,
                               ArrayRef<f64>(&z[off0], d), ArrayRef<f64>(&z[off1], d),
                               ArrayRef<f64>(&f_nodes[off0], d), ArrayRef<f64>(&f_nodes[off1], d),
                               MutArrayRef<f64>(yq.data(), d));
                hermite_deriv(th, h,
                              ArrayRef<f64>(&z[off0], d), ArrayRef<f64>(&z[off1], d),
                              ArrayRef<f64>(&f_nodes[off0], d), ArrayRef<f64>(&f_nodes[off1], d),
                              MutArrayRef<f64>(ypq.data(), d));
                ++fevals;
                if (!odefun(x[k] + th * h, ArrayRef<f64>(yq.data(), d), MutArrayRef<f64>(fq.data(), d))) {
                    return ErrorCode::Cancelled;
                }
                f64 sum_sq = 0.0;
                for (usize i = 0; i < d; ++i) {
                    const f64 sc = eff_atol + eff_rtol * keel::abs(yq[i]);
                    const f64 r_i = keel::abs(h * (ypq[i] - fq[i])) / sc;
                    sum_sq += r_i * r_i;
                }
                max_e = max(max_e, keel::sqrt(sum_sq / as<f64>(d)));
            }
            interval_err[k] = max_e;
            if (max_e > 1.0) need_refine = true;
        }

        if (!need_refine || n >= max_pts || pass == 7) {
            Solution sol(alloc);
            sol.dim = d;
            sol.num_steps = mesh_passes;
            sol.num_fevals = fevals;
            sol.t.resize(n);
            for (usize k = 0; k < n; ++k) sol.t[k] = x[k];
            finalize_ode_colmajor(z, n, d, sol.y);
            finalize_ode_colmajor(f_nodes, n, d, sol.yp);
            return sol;
        }

        // Adapt mesh by inserting interior points in intervals with interval_err[k] > 1.0.
        Array<f64> x_new(salloc);
        Array<f64> z_new(salloc);
        x_new.reserve(min(max_pts, n * 2));
        z_new.reserve(min(max_pts, n * 2) * d);

        usize remaining_budget = max_pts - n;
        for (usize k = 0; k + 1 < n; ++k) {
            x_new.push_back(x[k]);
            for (usize i = 0; i < d; ++i) z_new.push_back(z[k * d + i]);
            if (interval_err[k] > 1.0 && remaining_budget > 0) {
                const usize sub = (interval_err[k] > 100.0 && remaining_budget >= 2) ? 3 : 2;
                const f64 h = x[k + 1] - x[k];
                const usize off0 = k * d;
                const usize off1 = (k + 1) * d;
                for (usize s = 1; s < sub; ++s) {
                    const f64 th = as<f64>(s) / as<f64>(sub);
                    hermite_interp(th, h,
                                   ArrayRef<f64>(&z[off0], d), ArrayRef<f64>(&z[off1], d),
                                   ArrayRef<f64>(&f_nodes[off0], d), ArrayRef<f64>(&f_nodes[off1], d),
                                   MutArrayRef<f64>(yq.data(), d));
                    x_new.push_back(x[k] + th * h);
                    for (usize i = 0; i < d; ++i) z_new.push_back(yq[i]);
                    --remaining_budget;
                }
            }
        }
        x_new.push_back(x[n - 1]);
        for (usize i = 0; i < d; ++i) z_new.push_back(z[(n - 1) * d + i]);
        keel::swap(x, x_new);
        keel::swap(z, z_new);
    }

    // Final solve if loop exited on pass limit after refinement.
    const usize n = x.size();
    const usize ntot = d * n;
    Array<f64> f_nodes(ntot, salloc);
    for (usize k = 0; k < n; ++k) {
        ++fevals;
        if (!odefun(x[k], ArrayRef<f64>(&z[k * d], d), MutArrayRef<f64>(&f_nodes[k * d], d))) {
            return ErrorCode::Cancelled;
        }
    }
    Solution sol(alloc);
    sol.dim = d;
    sol.num_steps = mesh_passes;
    sol.num_fevals = fevals;
    sol.t.resize(n);
    for (usize k = 0; k < n; ++k) sol.t[k] = x[k];
    finalize_ode_colmajor(z, n, d, sol.y);
    finalize_ode_colmajor(f_nodes, n, d, sol.yp);
    return sol;
}

} // namespace

Result<Solution> bvp4c(RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x_init, MatRef<f64> y_init,
                       f64 rel_tol, f64 abs_tol, i32 n_max, Allocator* alloc) {
    return solve_bvp_impl(odefun, bcfun, x_init, y_init, rel_tol, abs_tol, n_max,
                          usize{25}, 1.0, alloc);
}

Result<Solution> bvp5c(RhsFn odefun, BvpBcFn bcfun, ArrayRef<f64> x_init, MatRef<f64> y_init,
                       f64 rel_tol, f64 abs_tol, i32 n_max, Allocator* alloc) {
    return solve_bvp_impl(odefun, bcfun, x_init, y_init, rel_tol, abs_tol, n_max,
                          usize{41}, 0.1, alloc);
}

} // namespace stem::ode
