#include "keel/format.h"
#include "keel/math.h"
#include <stem/ode.h>
#include "keel/string.h"

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.3g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_exponential_decay() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = -2.0 * y[0];
        return true;
    };

    const keel::f64 tspan[2] = {0.0, 3.0};
    const keel::f64 y0[1] = {1.0};

    stem::ode::Options opts;
    opts.rel_tol = 1e-8;
    const keel::f64 atol[1] = {1e-10};
    opts.abs_tol = atol;

    auto r45 = stem::ode::ode45(rhs, tspan, y0, opts);
    check(r45.is_ok(), "ode45 exp ok");
    const auto& s45 = r45.value();
    check(s45.num_points() > 2, "ode45 exp has points");
    check_near(s45.t[s45.num_points() - 1], 3.0, 1e-15, "ode45 exp tf exact");
    check_near(s45.at(s45.num_points() - 1, 0), keel::exp(-6.0), 1e-7, "ode45 exp end value");
    check_near(s45.y_view()(s45.num_points() - 1, 0), keel::exp(-6.0), 1e-7, "ode45 y_view");

    auto r23 = stem::ode::ode23(rhs, tspan, y0, opts);
    check(r23.is_ok(), "ode23 exp ok");
    const auto& s23 = r23.value();
    check_near(s23.t[s23.num_points() - 1], 3.0, 1e-15, "ode23 exp tf exact");
    check_near(s23.at(s23.num_points() - 1, 0), keel::exp(-6.0), 1e-6, "ode23 exp end value");
}

void test_harmonic_oscillator_tspan() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[1];
        dydt[1] = -y[0];
        return true;
    };

    keel::f64 tspan[21];
    for (keel::usize i = 0; i < 21; ++i) {
        tspan[i] = keel::as<keel::f64>(i) * (keel::kPi / 10.0);
    }
    const keel::f64 y0[2] = {1.0, 0.0};
    const keel::f64 atol[2] = {1e-10, 1e-10};
    stem::ode::Options opts;
    opts.rel_tol = 1e-8;
    opts.abs_tol = atol;

    auto r45 = stem::ode::ode45(rhs, tspan, y0, opts);
    check(r45.is_ok(), "ode45 harmonic ok");
    const auto& s45 = r45.value();
    check(s45.num_points() == 21, "ode45 explicit tspan length");
    check(s45.dim == 2, "ode45 dim == 2");
    for (keel::usize i = 0; i < 21; ++i) {
        check_near(s45.t[i], tspan[i], 1e-14, "ode45 harmonic t");
        check_near(s45.at(i, 0), keel::cos(tspan[i]), 1e-6, "ode45 harmonic cos");
        check_near(s45.at(i, 1), -keel::sin(tspan[i]), 1e-6, "ode45 harmonic -sin");
    }

    auto r23 = stem::ode::ode23(rhs, tspan, y0, opts);
    check(r23.is_ok(), "ode23 harmonic ok");
    const auto& s23 = r23.value();
    check(s23.num_points() == 21, "ode23 explicit tspan length");
    for (keel::usize i = 0; i < 21; ++i) {
        check_near(s23.t[i], tspan[i], 1e-14, "ode23 harmonic t");
        check_near(s23.at(i, 0), keel::cos(tspan[i]), 1e-5, "ode23 harmonic cos");
        check_near(s23.at(i, 1), -keel::sin(tspan[i]), 1e-5, "ode23 harmonic -sin");
    }
}

void test_backward_and_refine() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[0];
        return true;
    };

    const keel::f64 tspan[2] = {2.0, 0.0};
    const keel::f64 y0[1] = {keel::exp(2.0)};
    stem::ode::Options opts;
    opts.rel_tol = 1e-7;
    opts.refine = 1;
    auto r45 = stem::ode::ode45(rhs, tspan, y0, opts);
    check(r45.is_ok(), "ode45 backward ok");
    const auto& s45 = r45.value();
    check_near(s45.t[0], 2.0, 1e-15, "ode45 backward t0");
    check_near(s45.t[s45.num_points() - 1], 0.0, 1e-15, "ode45 backward tf");
    check_near(s45.at(s45.num_points() - 1, 0), 1.0, 1e-6, "ode45 backward y(0)");

    stem::ode::Options opts_r4 = opts;
    opts_r4.refine = 4;
    auto r45_r4 = stem::ode::ode45(rhs, tspan, y0, opts_r4);
    check(r45_r4.is_ok(), "ode45 backward refine=4 ok");
    check(r45_r4.value().num_points() == 1 + 4 * r45_r4.value().num_steps,
          "ode45 refine point count");

    auto r23 = stem::ode::ode23(rhs, tspan, y0, opts_r4);
    check(r23.is_ok(), "ode23 backward refine=4 ok");
    check(r23.value().num_points() == 1 + 4 * r23.value().num_steps, "ode23 refine point count");
    check_near(r23.value().at(r23.value().num_points() - 1, 0), 1.0, 1e-5, "ode23 backward y(0)");
}

void test_errors_and_edge_cases() {
    auto ok_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                     keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[0];
        return true;
    };
    auto const_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                        keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = 1.0;
        return true;
    };
    auto fail_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                       keel::MutArrayRef<keel::f64> /*dydt*/) -> bool { return false; };
    auto nan_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                      keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = keel::kNaN;
        return true;
    };

    const keel::f64 y0[1] = {1.0};
    const keel::f64 short_span[1] = {0.0};
    const keel::f64 degen_span[2] = {1.0, 1.0};
    const keel::f64 nonmono_span[3] = {0.0, 2.0, 1.0};
    const keel::f64 nan_span[2] = {0.0, keel::kNaN};
    const keel::f64 good_span[2] = {0.0, 1.0};

    check(stem::ode::ode45(nullptr, good_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "invalid rhs");
    check(stem::ode::ode45(ok_rhs, short_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "short tspan");
    check(stem::ode::ode45(ok_rhs, nan_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "nan tspan");
    check(stem::ode::ode45(ok_rhs, degen_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "degenerate tspan");
    check(stem::ode::ode45(ok_rhs, nonmono_span, y0).error() == keel::ErrorCode::InvalidArgument,
          "nonmono tspan");
    check(stem::ode::ode45(ok_rhs, good_span, {}).error() == keel::ErrorCode::InvalidArgument,
          "empty state");
    check(stem::ode::ode45(fail_rhs, good_span, y0).error() == keel::ErrorCode::Cancelled,
          "rhs error -> Cancelled");

    auto snan = stem::ode::ode45(nan_rhs, good_span, y0);
    check(snan.error() == keel::ErrorCode::NotConverged, "nan rhs fails cleanly");

    stem::ode::Options one_step;
    one_step.max_steps = 1;
    one_step.initial_step = 1.0;
    auto s1 = stem::ode::ode45(const_rhs, good_span, y0, one_step);
    check(s1.is_ok(), "exact max_steps==1 succeeds when tf reached");
    check_near(s1.value().at(s1.value().num_points() - 1, 0), 2.0, 1e-14, "exact 1-step y(1)==2");

    const keel::f64 bad_atol[2] = {1e-6, 1e-6};
    stem::ode::Options bad_opts;
    bad_opts.abs_tol = bad_atol;
    check(stem::ode::ode23(ok_rhs, good_span, y0, bad_opts).error() ==
              keel::ErrorCode::InvalidArgument,
          "bad abs_tol");

    stem::ode::Options neg_rtol;
    neg_rtol.rel_tol = -1e-3;
    check(stem::ode::ode45(ok_rhs, good_span, y0, neg_rtol).error() ==
              keel::ErrorCode::InvalidArgument,
          "neg rel_tol");

    stem::ode::Options neg_refine;
    neg_refine.refine = -1;
    check(stem::ode::ode45(ok_rhs, good_span, y0, neg_refine).error() ==
              keel::ErrorCode::InvalidArgument,
          "neg refine");

    stem::ode::Options zero_steps;
    zero_steps.max_steps = 0;
    check(stem::ode::ode45(ok_rhs, good_span, y0, zero_steps).error() ==
              keel::ErrorCode::InvalidArgument,
          "zero max_steps");

    stem::ode::Options step_opts;
    step_opts.max_steps = 1;
    step_opts.max_step = 0.01;
    check(stem::ode::ode45(ok_rhs, good_span, y0, step_opts).error() ==
              keel::ErrorCode::NotConverged,
          "too many steps");
}

void dump_f64_array(const char* name, keel::ArrayRef<keel::f64> v) {
    keel::print("%s:", name);
    for (keel::usize i = 0; i < v.size(); ++i) {
        keel::print(" %.17g", v[i]);
    }
    keel::println("");
}

void dump_reference() {
    auto vdp = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = y[1];
        dy[1] = 2.0 * (1.0 - y[0] * y[0]) * y[1] - y[0];
        return true;
    };
    const keel::f64 t_vdp[6] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    const keel::f64 y0_vdp[2] = {2.0, 0.0};
    const keel::f64 atol[1] = {1e-12};
    stem::ode::Options opts;
    opts.rel_tol = 1e-10;
    opts.abs_tol = atol;

    auto s45_vdp = stem::ode::ode45(vdp, t_vdp, y0_vdp, opts).value();
    auto s23_vdp = stem::ode::ode23(vdp, t_vdp, y0_vdp, opts).value();
    dump_f64_array("ode45_vdp", s45_vdp.y.as_ref());
    dump_f64_array("ode23_vdp", s23_vdp.y.as_ref());

    auto lv = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                 keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = 1.5 * y[0] - y[0] * y[1];
        dy[1] = -3.0 * y[1] + y[0] * y[1];
        return true;
    };
    const keel::f64 t_lv[5] = {0.0, 1.5, 3.0, 4.5, 6.0};
    const keel::f64 y0_lv[2] = {10.0, 5.0};
    auto s45_lv = stem::ode::ode45(lv, t_lv, y0_lv, opts).value();
    auto s23_lv = stem::ode::ode23(lv, t_lv, y0_lv, opts).value();
    dump_f64_array("ode45_lv", s45_lv.y.as_ref());
    dump_f64_array("ode23_lv", s23_lv.y.as_ref());

    auto nonaut = [](keel::f64 t, keel::ArrayRef<keel::f64> y,
                     keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = -0.3 * t * y[0] + keel::sin(t);
        return true;
    };
    const keel::f64 t_bk[5] = {4.0, 3.0, 2.0, 1.0, 0.0};
    const keel::f64 y0_bk[1] = {0.5};
    auto s45_bk = stem::ode::ode45(nonaut, t_bk, y0_bk, opts).value();
    auto s23_bk = stem::ode::ode23(nonaut, t_bk, y0_bk, opts).value();
    dump_f64_array("ode45_back", s45_bk.y.as_ref());
    dump_f64_array("ode23_back", s23_bk.y.as_ref());
}

void test_validate_tspan() {
    using stem::ode::TspanIssue;
    const keel::f64 one[1] = {0.0};
    check(stem::ode::validate_tspan(one) == TspanIssue::TooShort, "validate_tspan TooShort");
    const keel::f64 nan_span[2] = {0.0, keel::Limits<keel::f64>::quiet_nan()};
    check(stem::ode::validate_tspan(nan_span) == TspanIssue::NonFinite, "validate_tspan NonFinite");
    const keel::f64 zero_span[2] = {2.0, 2.0};
    check(stem::ode::validate_tspan(zero_span) == TspanIssue::ZeroSpan, "validate_tspan ZeroSpan");
    const keel::f64 non_mono[3] = {0.0, 2.0, 1.0};
    check(stem::ode::validate_tspan(non_mono) == TspanIssue::NonMonotonic, "validate_tspan NonMonotonic");
    const keel::f64 rev_ok[3] = {3.0, 2.0, 0.0};
    keel::f64 dir = 0.0;
    check(stem::ode::validate_tspan(rev_ok, &dir) == TspanIssue::Ok && dir == -1.0,
          "validate_tspan reverse ok");
}

void test_solution_yp_and_deval_existing() {
    auto rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = y[1];
        dydt[1] = -y[0];
        return true;
    };
    const keel::f64 tspan[2] = {0.0, keel::kPi};
    const keel::f64 y0[2] = {1.0, 0.0};
    const keel::f64 atol[1] = {1e-10};
    stem::ode::Options opts;
    opts.rel_tol = 1e-8;
    opts.abs_tol = atol;

    auto r45 = stem::ode::ode45(rhs, tspan, y0, opts);
    auto r23 = stem::ode::ode23(rhs, tspan, y0, opts);
    auto r15 = stem::ode::ode15s(rhs, tspan, y0, opts);
    check(r45.is_ok() && r23.is_ok() && r15.is_ok(), "yp existing solvers ok");

    const keel::f64 tq[3] = {0.5, 1.25, 2.5};
    auto check_sol_yp = [&](const stem::ode::Solution& s, keel::f64 tol, const char* tag) {
        check(s.yp.size() == s.num_points() * s.dim, tag);
        check(s.yp_view().rows() == s.num_points() && s.yp_view().cols() == s.dim, tag);
        const keel::usize last = s.num_points() - 1;
        check_near(s.yp_at(0, 0), 0.0, 1e-14, tag);
        check_near(s.yp_at(0)[1], -1.0, 1e-14, tag);
        check_near(s.yp_at(last, 0), -keel::sin(s.t[last]), tol, tag);
        check_near(s.yp_at(last, 1), -keel::cos(s.t[last]), tol, tag);

        keel::Array<keel::f64> yq(6, 0.0), ypq(6, 0.0);
        keel::MutMatRef<keel::f64> yq_m(yq.as_mut_ref(), 3, 2);
        keel::MutMatRef<keel::f64> ypq_m(ypq.as_mut_ref(), 3, 2);
        check(stem::ode::deval(s, tq, yq_m, ypq_m).is_ok(), tag);
        for (keel::usize i = 0; i < 3; ++i) {
            check_near(yq_m(i, 0), keel::cos(tq[i]), tol, tag);
            check_near(yq_m(i, 1), -keel::sin(tq[i]), tol, tag);
            check_near(ypq_m(i, 0), -keel::sin(tq[i]), tol, tag);
            check_near(ypq_m(i, 1), -keel::cos(tq[i]), tol, tag);
        }
    };
    check_sol_yp(r45.value(), 1e-5, "ode45 yp+deval");
    check_sol_yp(r23.value(), 1e-5, "ode23 yp+deval");
    check_sol_yp(r15.value(), 1e-4, "ode15s yp+deval");
}

void test_stiff_solvers() {
    // Non-autonomous equation: y' = -0.3 * t * y + sin(t), both forward and backward.
    auto nonaut = [](keel::f64 t, keel::ArrayRef<keel::f64> y,
                     keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = -0.3 * t * y[0] + keel::sin(t);
        return true;
    };
    const keel::f64 t_fwd[4] = {0.0, 1.0, 2.5, 4.0};
    const keel::f64 y0_fwd[1] = {0.5};
    const keel::f64 atol1[1] = {1e-9};
    stem::ode::Options opts_ref;
    opts_ref.rel_tol = 1e-8;
    opts_ref.abs_tol = atol1;
    auto ref_fwd = stem::ode::ode45(nonaut, t_fwd, y0_fwd, opts_ref).value();

    stem::ode::Options opts_stiff;
    opts_stiff.rel_tol = 1e-6;
    const keel::f64 atol_s[1] = {1e-8};
    opts_stiff.abs_tol = atol_s;

    auto s23s = stem::ode::ode23s(nonaut, t_fwd, y0_fwd, opts_stiff);
    auto s23t = stem::ode::ode23t(nonaut, t_fwd, y0_fwd, opts_stiff);
    auto s23tb = stem::ode::ode23tb(nonaut, t_fwd, y0_fwd, opts_stiff);
    check(s23s.is_ok() && s23t.is_ok() && s23tb.is_ok(), "stiff nonaut ok");
    for (keel::usize i = 0; i < 4; ++i) {
        check_near(s23s.value().at(i, 0), ref_fwd.at(i, 0), 1e-4, "ode23s nonaut");
        check_near(s23t.value().at(i, 0), ref_fwd.at(i, 0), 1e-4, "ode23t nonaut");
        check_near(s23tb.value().at(i, 0), ref_fwd.at(i, 0), 1e-4, "ode23tb nonaut");
    }

    // Backward integration check.
    const keel::f64 t_bk[2] = {4.0, 0.0};
    const keel::f64 y0_bk[1] = {ref_fwd.at(3, 0)};
    auto b23s = stem::ode::ode23s(nonaut, t_bk, y0_bk, opts_stiff);
    auto b23t = stem::ode::ode23t(nonaut, t_bk, y0_bk, opts_stiff);
    auto b23tb = stem::ode::ode23tb(nonaut, t_bk, y0_bk, opts_stiff);
    check(b23s.is_ok() && b23t.is_ok() && b23tb.is_ok(), "stiff backward ok");
    check_near(b23s.value().at(b23s.value().num_points() - 1, 0), 0.5, 1e-4, "ode23s backward");
    check_near(b23t.value().at(b23t.value().num_points() - 1, 0), 0.5, 1e-4, "ode23t backward");
    check_near(b23tb.value().at(b23tb.value().num_points() - 1, 0), 0.5, 1e-4, "ode23tb backward");

    // Stiff Robertson chemical kinetics on [0, 40]:
    // y1' = -0.04*y1 + 1e4*y2*y3
    // y2' =  0.04*y1 - 1e4*y2*y3 - 3e7*y2^2
    // y3' =  3e7*y2^2
    auto robertson = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                        keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = -0.04 * y[0] + 1.0e4 * y[1] * y[2];
        dy[1] = 0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1];
        dy[2] = 3.0e7 * y[1] * y[1];
        return true;
    };
    const keel::f64 t_rob[2] = {0.0, 40.0};
    const keel::f64 y0_rob[3] = {1.0, 0.0, 0.0};
    const keel::f64 atol_rob[3] = {1e-8, 1e-12, 1e-8};
    stem::ode::Options opts_rob;
    opts_rob.rel_tol = 1e-5;
    opts_rob.abs_tol = atol_rob;

    auto rob15 = stem::ode::ode15s(robertson, t_rob, y0_rob, opts_rob);
    auto rob23s = stem::ode::ode23s(robertson, t_rob, y0_rob, opts_rob);
    auto rob23t = stem::ode::ode23t(robertson, t_rob, y0_rob, opts_rob);
    auto rob23tb = stem::ode::ode23tb(robertson, t_rob, y0_rob, opts_rob);
    check(rob15.is_ok() && rob23s.is_ok() && rob23t.is_ok() && rob23tb.is_ok(),
          "Robertson stiff ok");

    auto check_rob = [&](const stem::ode::Solution& s, const char* msg) {
        const keel::usize n = s.num_points();
        const keel::f64 sum = s.at(n - 1, 0) + s.at(n - 1, 1) + s.at(n - 1, 2);
        check_near(sum, 1.0, 1e-6, msg);
        check_near(s.at(n - 1, 0), rob15.value().at(rob15.value().num_points() - 1, 0), 5e-4, msg);
        check_near(s.at(n - 1, 2), rob15.value().at(rob15.value().num_points() - 1, 2), 5e-4, msg);
    };
    check_rob(rob23s.value(), "ode23s Robertson");
    check_rob(rob23t.value(), "ode23t Robertson");
    check_rob(rob23tb.value(), "ode23tb Robertson");

    // Events on stiff solver (ode23tb): y' = -1, y(0) = 1 -> zero crossing at t = 1.
    auto ev_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                     keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = -1.0;
        return true;
    };
    auto ev_fn = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                    stem::ode::EventSink& out) -> bool {
        out.value.resize(1);
        out.isterminal.resize(1);
        out.direction.resize(1);
        out.value[0] = y[0];
        out.isterminal[0] = 1.0;
        out.direction[0] = -1.0;
        return true;
    };
    stem::ode::Options opts_ev;
    opts_ev.events = ev_fn;
    const keel::f64 t_ev[2] = {0.0, 3.0};
    const keel::f64 y0_ev[1] = {1.0};
    auto r_ev = stem::ode::ode23tb(ev_rhs, t_ev, y0_ev, opts_ev);
    check(r_ev.is_ok(), "ode23tb event ok");
    check(r_ev.value().te.size() == 1, "ode23tb event count");
    if (r_ev.value().te.size() == 1) {
        check_near(r_ev.value().te[0], 1.0, 1e-9, "ode23tb event t");
    }
}

void test_ode113() {
    auto harm = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                   keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = y[1];
        dy[1] = -y[0];
        return true;
    };
    const keel::f64 tspan[2] = {0.0, 2.0 * keel::kPi};
    const keel::f64 y0[2] = {1.0, 0.0};
    const keel::f64 atol[2] = {1e-12, 1e-12};
    stem::ode::Options opts;
    opts.rel_tol = 1e-9;
    opts.abs_tol = atol;

    auto r113 = stem::ode::ode113(harm, tspan, y0, opts);
    check(r113.is_ok(), "ode113 harmonic ok");
    const auto& s = r113.value();
    const keel::usize last = s.num_points() - 1;
    check_near(s.t[last], 2.0 * keel::kPi, 1e-14, "ode113 tf exact");
    check_near(s.at(last, 0), 1.0, 1e-7, "ode113 cos(2pi)");
    check_near(s.at(last, 1), 0.0, 1e-7, "ode113 -sin(2pi)");
    check(s.yp.size() == s.num_points() * 2, "ode113 yp populated");

    // deval on ode113 solution.
    const keel::f64 tq[2] = {keel::kPi / 3.0, 1.5 * keel::kPi};
    keel::Array<keel::f64> yq(4, 0.0), ypq(4, 0.0);
    keel::MutMatRef<keel::f64> yqm(yq.as_mut_ref(), 2, 2);
    keel::MutMatRef<keel::f64> ypqm(ypq.as_mut_ref(), 2, 2);
    check(stem::ode::deval(s, tq, yqm, ypqm).is_ok(), "ode113 deval ok");
    check_near(yqm(0, 0), keel::cos(tq[0]), 1e-6, "ode113 deval cos");
    check_near(yqm(1, 1), -keel::sin(tq[1]), 1e-6, "ode113 deval -sin");

    // Backward tspan + refine.
    const keel::f64 t_bk[2] = {2.0, 0.0};
    const keel::f64 y0_bk[1] = {keel::exp(2.0)};
    const keel::f64 atol_bk[1] = {1e-12};
    auto exp_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                      keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = y[0];
        return true;
    };
    stem::ode::Options opts_bk;
    opts_bk.rel_tol = 1e-9;
    opts_bk.abs_tol = atol_bk;
    opts_bk.refine = 3;
    auto b113 = stem::ode::ode113(exp_rhs, t_bk, y0_bk, opts_bk);
    check(b113.is_ok(), "ode113 backward ok");
    if (b113.is_ok()) {
        check(b113.value().num_points() == 1 + 3 * b113.value().num_steps, "ode113 refine count");
        check_near(b113.value().at(b113.value().num_points() - 1, 0), 1.0, 1e-7, "ode113 backward y(0)");
    }
}

void test_decic_and_ode15i() {
    // Exact test problem from numkit/bundle/tests/numeric_test.cpp:
    // F(t, y, yp) = yp + 2*y = 0, y(0) = 1 => yp(0) = -2, y(t) = exp(-2*t).
    auto f_imp = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                    keel::ArrayRef<keel::f64> yp,
                    keel::MutArrayRef<keel::f64> res) -> bool {
        res[0] = yp[0] + 2.0 * y[0];
        return true;
    };
    const keel::f64 y0[1] = {1.0};
    const keel::u8 fix_y0[1] = {1};
    const keel::f64 yp0[1] = {0.0};
    const keel::u8 fix_yp0[1] = {0};

    auto dc = stem::ode::decic(f_imp, 0.0, y0, fix_y0, yp0, fix_yp0);
    check(dc.is_ok(), "decic scalar ok");
    const auto& ic = dc.value();
    check_near(ic.y0_mod[0], 1.0, 1e-10, "decic y0_mod");
    check_near(ic.yp0_mod[0], -2.0, 1e-8, "decic yp0_mod");
    check(ic.resnorm < 1e-9, "decic resnorm");

    const keel::f64 tspan[2] = {0.0, 1.0};
    auto r15i = stem::ode::ode15i(f_imp, tspan, ic.y0_mod, ic.yp0_mod);
    check(r15i.is_ok(), "ode15i scalar ok");
    const auto& s = r15i.value();
    const keel::usize last = s.num_points() - 1;
    check_near(s.at(last, 0), keel::exp(-2.0), 1e-3, "ode15i exp(-2)");
    check_near(s.yp_at(last, 0), -2.0 * keel::exp(-2.0), 5e-3, "ode15i yp");

    // Index-1 DAE with rectangular decic (underdetermined system: 2 eqs, 3 free vars):
    // F1 = y1' + y1 - y2 = 0
    // F2 = y1 + y2 - 1 = 0  (algebraic constraint!)
    // Exact solution for y1(0) = 0.8 => y2 = 1 - y1, y1' + 2*y1 = 1 => y1(t) = 0.5 + 0.3*exp(-2*t).
    auto dae = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                  keel::ArrayRef<keel::f64> yp,
                  keel::MutArrayRef<keel::f64> res) -> bool {
        res[0] = yp[0] + y[0] - y[1];
        res[1] = y[0] + y[1] - 1.0;
        return true;
    };
    const keel::f64 dae_y0[2] = {0.8, 0.0};
    const keel::u8 dae_fy[2] = {1, 0};
    const keel::f64 dae_yp0[2] = {0.0, 0.0};
    const keel::u8 dae_fyp[2] = {0, 0}; // 3 free vars (y2, yp1, yp2) for 2 equations!
    auto dc_dae = stem::ode::decic(dae, 0.0, dae_y0, dae_fy, dae_yp0, dae_fyp);
    check(dc_dae.is_ok(), "decic rect DAE ok");
    check(dc_dae.value().resnorm < 1e-10, "decic rect DAE resnorm");
    check_near(dc_dae.value().y0_mod[1], 0.2, 1e-9, "decic rect DAE y2(0)");
    check_near(dc_dae.value().yp0_mod[0], -0.6, 1e-8, "decic rect DAE yp1(0)");

    stem::ode::Options opts_dae;
    opts_dae.rel_tol = 1e-6;
    const keel::f64 atol_dae[1] = {1e-8};
    opts_dae.abs_tol = atol_dae;
    auto r_dae = stem::ode::ode15i(dae, tspan, dc_dae.value().y0_mod, dc_dae.value().yp0_mod, opts_dae);
    check(r_dae.is_ok(), "ode15i DAE ok");
    const keel::usize n_dae = r_dae.value().num_points();
    check_near(r_dae.value().at(n_dae - 1, 0), 0.5 + 0.3 * keel::exp(-2.0), 1e-4, "ode15i DAE y1(1)");
    check_near(r_dae.value().at(n_dae - 1, 1), 0.5 - 0.3 * keel::exp(-2.0), 1e-4, "ode15i DAE y2(1)");
}

void test_dde23_and_deval() {
    // Classic DDE: y'(t) = -y(t - 1), history y(t) = 1 for t <= 0, t in [0, 3].
    // Exact piecewise analytical solution:
    //   [0, 1]: 1 - t
    //   [1, 2]: 1 - t + 0.5*(t - 1)^2
    //   [2, 3]: 1 - t + 0.5*(t - 1)^2 - (1/6)*(t - 2)^3
    auto dde_rhs = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> /*y*/,
                      keel::MatRef<keel::f64> z_lags,
                      keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = -z_lags(0, 0);
        return true;
    };
    const keel::f64 lags[1] = {1.0};
    const keel::f64 hist_const[1] = {1.0};
    const keel::f64 tspan[2] = {0.0, 3.0};
    const keel::f64 atol[1] = {1e-9};
    stem::ode::Options opts;
    opts.rel_tol = 1e-6;
    opts.abs_tol = atol;

    auto rdde = stem::ode::dde23(dde_rhs, lags, hist_const, tspan, opts);
    check(rdde.is_ok(), "dde23 constant-lag ok");
    const auto& sol = rdde.value();

    const keel::f64 tq[4] = {0.5, 1.5, 2.5, 3.0};
    keel::Array<keel::f64> yq(4, 0.0), ypq(4, 0.0);
    keel::MutMatRef<keel::f64> yqm(yq.as_mut_ref(), 4, 1);
    keel::MutMatRef<keel::f64> ypqm(ypq.as_mut_ref(), 4, 1);
    check(stem::ode::deval(sol, tq, yqm, ypqm).is_ok(), "dde23 deval ok");

    const keel::f64 exp_y[4] = {
        1.0 - 0.5,
        1.0 - 1.5 + 0.5 * 0.5 * 0.5,
        1.0 - 2.5 + 0.5 * 1.5 * 1.5 - (1.0 / 6.0) * 0.5 * 0.5 * 0.5,
        1.0 - 3.0 + 0.5 * 4.0 - (1.0 / 6.0) * 1.0,
    };
    const keel::f64 exp_yp[4] = {
        -1.0,
        -1.0 + 0.5,
        -1.0 + 1.5 - 0.5 * 0.5 * 0.5,
        -1.0 + 2.0 - 0.5 * 1.0,
    };
    for (keel::usize i = 0; i < 4; ++i) {
        check_near(yqm(i, 0), exp_y[i], 1e-6, "dde23 deval y");
        check_near(ypqm(i, 0), exp_yp[i], 1e-5, "dde23 deval yp");
    }

    // Two-lag system with time-varying HistoryFn.
    auto dde_sys = [](keel::f64 /*t*/, keel::ArrayRef<keel::f64> y,
                      keel::MatRef<keel::f64> z_lags,
                      keel::MutArrayRef<keel::f64> dydt) -> bool {
        dydt[0] = z_lags(0, 0) - 0.5 * y[1];
        dydt[1] = -z_lags(1, 1);
        return true;
    };
    auto hist_fn = [](keel::f64 t, keel::MutArrayRef<keel::f64> y_out) -> bool {
        y_out[0] = keel::cos(t);
        y_out[1] = keel::sin(t);
        return true;
    };
    const keel::f64 lags2[2] = {0.5, 1.0};
    const keel::f64 tspan2[2] = {0.0, 2.0};
    auto rdde2 = stem::ode::dde23(dde_sys, lags2, hist_fn, tspan2, 2, opts);
    check(rdde2.is_ok(), "dde23 2-lag HistoryFn ok");
    check(rdde2.value().dim == 2 && rdde2.value().num_points() > 2, "dde23 2-lag shape");

    // Invalid inputs.
    const keel::f64 neg_lag[1] = {-0.5};
    check(stem::ode::dde23(dde_rhs, neg_lag, hist_const, tspan).error() ==
              keel::ErrorCode::InvalidArgument,
          "dde23 negative lag");
    const keel::f64 rev_span[2] = {1.0, 0.0};
    check(stem::ode::dde23(dde_rhs, lags, hist_const, rev_span).error() ==
              keel::ErrorCode::InvalidArgument,
          "dde23 backward tspan");
}

void test_bvp4c_and_bvp5c() {
    // Exact test problem from numkit/bundle/tests/numeric_test.cpp:
    // y'' + y = 0, y(0) = 0, y(pi/2) = 1 => y(x) = sin(x), y'(x) = cos(x).
    auto ode_bvp = [](keel::f64 /*x*/, keel::ArrayRef<keel::f64> y,
                      keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = y[1];
        dy[1] = -y[0];
        return true;
    };
    auto bc_bvp = [](keel::ArrayRef<keel::f64> ya, keel::ArrayRef<keel::f64> yb,
                     keel::MutArrayRef<keel::f64> res) -> bool {
        res[0] = ya[0];
        res[1] = yb[0] - 1.0;
        return true;
    };

    const keel::usize n_init = 10;
    keel::Array<keel::f64> x_init(n_init, 0.0);
    keel::Array<keel::f64> y_init_buf(n_init * 2, 0.0);
    keel::MutMatRef<keel::f64> y_init(y_init_buf.as_mut_ref(), n_init, 2);
    for (keel::usize k = 0; k < n_init; ++k) {
        x_init[k] = (keel::as<keel::f64>(k) / keel::as<keel::f64>(n_init - 1)) * (keel::kPi * 0.5);
        y_init(k, 0) = 0.0;
        y_init(k, 1) = 1.0;
    }

    auto r4 = stem::ode::bvp4c(ode_bvp, bc_bvp, x_init, y_init);
    auto r5 = stem::ode::bvp5c(ode_bvp, bc_bvp, x_init, y_init);
    check(r4.is_ok() && r5.is_ok(), "bvp4c & bvp5c sin ok");

    const keel::f64 tq[1] = {keel::kPi / 4.0};
    keel::Array<keel::f64> yq(2, 0.0), ypq(2, 0.0);
    keel::MutMatRef<keel::f64> yqm(yq.as_mut_ref(), 1, 2);
    keel::MutMatRef<keel::f64> ypqm(ypq.as_mut_ref(), 1, 2);

    check(stem::ode::deval(r4.value(), tq, yqm, ypqm).is_ok(), "bvp4c deval ok");
    check_near(yqm(0, 0), keel::sin(keel::kPi / 4.0), 1e-4, "bvp4c y(pi/4)");
    check_near(yqm(0, 1), keel::cos(keel::kPi / 4.0), 1e-4, "bvp4c y'(pi/4)");
    check_near(ypqm(0, 1), -keel::sin(keel::kPi / 4.0), 1e-4, "bvp4c y''(pi/4)");

    check(stem::ode::deval(r5.value(), tq, yqm, ypqm).is_ok(), "bvp5c deval ok");
    check_near(yqm(0, 0), keel::sin(keel::kPi / 4.0), 1e-6, "bvp5c y(pi/4)");
    check_near(yqm(0, 1), keel::cos(keel::kPi / 4.0), 1e-6, "bvp5c y'(pi/4)");

    // Boundary-layer BVP: eps * y'' + y' = 0, y(0) = 0, y(1) = 1 with eps = 0.02.
    // Exact solution: y(x) = (1 - exp(-x/eps)) / (1 - exp(-1/eps)).
    const keel::f64 eps = 0.02;
    auto bl_ode = [eps](keel::f64 /*x*/, keel::ArrayRef<keel::f64> y,
                        keel::MutArrayRef<keel::f64> dy) -> bool {
        dy[0] = y[1];
        dy[1] = -y[1] / eps;
        return true;
    };
    const keel::f64 x2[2] = {0.0, 1.0};
    keel::Array<keel::f64> y2_buf(4, 0.0);
    keel::MutMatRef<keel::f64> y2(y2_buf.as_mut_ref(), 2, 2);
    y2(0, 0) = 0.0;
    y2(1, 0) = 1.0;
    y2(0, 1) = 1.0;
    y2(1, 1) = 1.0;

    auto r_bl = stem::ode::bvp4c(bl_ode, bc_bvp, x2, y2, 1e-4, 1e-6, 500);
    check(r_bl.is_ok(), "bvp4c boundary layer ok");
    check(r_bl.value().num_points() > 25, "bvp4c mesh adapted");
    const keel::f64 bl_tq[2] = {0.02, 0.1};
    keel::Array<keel::f64> bl_yq(4, 0.0);
    keel::MutMatRef<keel::f64> bl_yqm(bl_yq.as_mut_ref(), 2, 2);
    check(stem::ode::deval(r_bl.value(), bl_tq, bl_yqm).is_ok(), "bvp4c bl deval ok");
    for (keel::usize i = 0; i < 2; ++i) {
        const keel::f64 exact = (1.0 - keel::exp(-bl_tq[i] / eps)) / (1.0 - keel::exp(-1.0 / eps));
        check_near(bl_yqm(i, 0), exact, 5e-4, "bvp4c boundary layer exact");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_exponential_decay();
    test_harmonic_oscillator_tspan();
    test_backward_and_refine();
    test_errors_and_edge_cases();
    test_validate_tspan();
    test_solution_yp_and_deval_existing();
    test_stiff_solvers();
    test_ode113();
    test_decic_and_ode15i();
    test_dde23_and_deval();
    test_bvp4c_and_bvp5c();
    if (g_failures == 0) {
        keel::println("ALL stem::ode TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
