//! `tests/test_rules.py`, ported: the specification clause by clause. Each
//! test builds a signal that satisfies everything comfortably and disturbs
//! exactly one column, and asserts the value, not just the sign.

use stl_driver_core::config::Horizon;
use stl_driver_core::rules::build_rules;
use stl_driver_core::ruleset::{validate_rules, Rule, RuleSet};
use stl_driver_core::signals::{col, signal_from_columns, Signal, DRIVING_COLUMNS};
use stl_driver_core::stl::{always, gt, lt, smooth, Eval, Interval};
use stl_driver_core::StlDriverConfig;

fn config() -> StlDriverConfig {
    StlDriverConfig::default()
}

fn t() -> usize {
    config().horizon.n_steps
}

fn rules() -> RuleSet {
    RuleSet::new(build_rules(&config()).unwrap(), &DRIVING_COLUMNS).unwrap()
}

fn constant(value: f64) -> Vec<f64> {
    vec![value; t()]
}

fn spike(baseline: f64, value: f64, at: usize) -> Vec<f64> {
    let mut v = constant(baseline);
    v[at] = value;
    v
}

fn robustness(name: &str, signal: &Signal<f64>) -> f64 {
    rules()
        .per_rule(signal, Eval::Exact)
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap()
        .1
}

fn approx(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
        "{got} vs {expected}"
    );
}

fn objective(signal: &Signal<f64>) -> f64 {
    rules().objective(signal, Eval::Exact)
}

// -- legality ---------------------------------------------------------------------

#[test]
fn speed_limit_reports_the_tightest_headroom() {
    let s = signal_from_columns(&[("speed_headroom", spike(4.0, 1.5, 11))]);
    approx(
        robustness("speed_limit", &s),
        1.5 + config().limits.speed_tolerance_mps,
    );
}

#[test]
fn speed_limit_is_violated_by_exceeding_the_tolerance() {
    let s = signal_from_columns(&[("speed_headroom", spike(4.0, -2.0, 6))]);
    approx(
        robustness("speed_limit", &s),
        -2.0 + config().limits.speed_tolerance_mps,
    );
    assert!(robustness("speed_limit", &s) < 0.0);
}

#[test]
fn speed_limit_is_judged_from_the_first_row() {
    // What the plan inherits is taken out of `speed_headroom` itself
    // (`rollout::speed_reference`), so every row counts: a limit that ends
    // within the first second does not free the plan to speed up early.
    let early = signal_from_columns(&[("speed_headroom", spike(4.0, -6.0, 0))]);
    approx(
        robustness("speed_limit", &early),
        -6.0 + config().limits.speed_tolerance_mps,
    );
}

#[test]
fn no_reverse_catches_a_single_negative_speed() {
    let s = signal_from_columns(&[("speed", spike(6.0, -0.4, 23))]);
    approx(robustness("no_reverse", &s), -0.4 + 0.05);
}

#[test]
fn stop_on_red_is_vacuous_when_no_light_governs_us() {
    let l = config().limits;
    let s = signal_from_columns(&[
        ("light_gate", constant(-l.gate_magnitude_m)),
        ("stop_slack", constant(-30.0)),
    ]);
    approx(robustness("stop_on_red", &s), l.gate_magnitude_m);
    let s = signal_from_columns(&[
        ("light_gate", constant(-l.gate_magnitude_m)),
        ("stop_slack", constant(l.saturation_m)),
    ]);
    approx(robustness("stop_on_red", &s), l.saturation_m);
}

#[test]
fn stop_on_red_reports_the_stop_line_overshoot_when_active() {
    let g = config().limits.gate_magnitude_m;
    let s = signal_from_columns(&[
        ("light_gate", constant(g)),
        ("stop_slack", spike(15.0, -2.5, 30)),
    ]);
    approx(robustness("stop_on_red", &s), -2.5);
}

#[test]
fn stop_on_red_is_satisfied_when_the_plan_stops_short() {
    let g = config().limits.gate_magnitude_m;
    let s = signal_from_columns(&[("light_gate", constant(g)), ("stop_slack", constant(3.0))]);
    approx(robustness("stop_on_red", &s), 3.0);
}

#[test]
fn the_gate_is_large_enough_for_a_realistic_overshoot() {
    let g = config().limits.gate_magnitude_m;
    let s = signal_from_columns(&[("light_gate", constant(g)), ("stop_slack", constant(-8.0))]);
    approx(robustness("stop_on_red", &s), -8.0);
}

#[test]
fn stop_at_stop_line_is_vacuous_without_a_line_to_stop_at() {
    let l = config().limits;
    let s = signal_from_columns(&[
        ("sign_gate", constant(-l.gate_magnitude_m)),
        ("sign_slack", constant(-30.0)),
    ]);
    approx(robustness("stop_at_stop_line", &s), l.gate_magnitude_m);
}

#[test]
fn stop_at_stop_line_reports_the_overshoot_while_the_line_is_to_be_stopped_at() {
    let g = config().limits.gate_magnitude_m;
    let s = signal_from_columns(&[
        ("sign_gate", constant(g)),
        ("sign_slack", spike(15.0, -1.5, 30)),
    ]);
    approx(robustness("stop_at_stop_line", &s), -1.5);
    let s = signal_from_columns(&[("sign_gate", constant(g)), ("sign_slack", constant(2.0))]);
    approx(robustness("stop_at_stop_line", &s), 2.0);
    // A red light is no stop line: its columns leave the rule alone.
    let s = signal_from_columns(&[("light_gate", constant(g)), ("stop_slack", constant(-3.0))]);
    assert!(robustness("stop_at_stop_line", &s) >= g);
}

#[test]
fn yield_at_crosswalk_is_vacuous_without_a_pedestrian_to_yield_to() {
    let l = config().limits;
    let s = signal_from_columns(&[
        ("crosswalk_gate", constant(-l.gate_magnitude_m)),
        ("crosswalk_slack", constant(-30.0)),
    ]);
    approx(robustness("yield_at_crosswalk", &s), l.gate_magnitude_m);
}

#[test]
fn yield_at_crosswalk_reports_the_overshoot_while_a_pedestrian_is_at_it() {
    let g = config().limits.gate_magnitude_m;
    let s = signal_from_columns(&[
        ("crosswalk_gate", constant(g)),
        ("crosswalk_slack", spike(15.0, -1.5, 30)),
    ]);
    approx(robustness("yield_at_crosswalk", &s), -1.5);
    // A stop line is no crosswalk: its columns leave the rule alone.
    let s = signal_from_columns(&[("sign_gate", constant(g)), ("sign_slack", constant(-3.0))]);
    assert!(robustness("yield_at_crosswalk", &s) >= g);
}

// -- safety -----------------------------------------------------------------------

#[test]
fn collision_free_reports_the_closest_approach() {
    approx(
        robustness(
            "collision_free",
            &signal_from_columns(&[("clearance", spike(20.0, 0.3, 15))]),
        ),
        0.3,
    );
}

#[test]
fn collision_free_is_violated_by_any_overlap() {
    approx(
        robustness(
            "collision_free",
            &signal_from_columns(&[("clearance", spike(20.0, -0.7, 15))]),
        ),
        -0.7,
    );
}

#[test]
fn safe_headway_reports_the_tightest_following_slack() {
    approx(
        robustness(
            "safe_headway",
            &signal_from_columns(&[("headway_slack", spike(30.0, -1.25, 9))]),
        ),
        -1.25,
    );
}

#[test]
fn stay_on_route_reports_the_remaining_distance() {
    approx(
        robustness(
            "stay_on_route",
            &signal_from_columns(&[("route_slack", spike(40.0, 2.0, t() - 1))]),
        ),
        2.0,
    );
}

// -- lane keeping -----------------------------------------------------------------

#[test]
fn lane_keeping_is_symmetric_and_zero_at_the_boundary() {
    for sign in [1.0, -1.0] {
        let s = signal_from_columns(&[(
            "lateral_offset",
            constant(sign * config().limits.lane_half_width_m),
        )]);
        assert!(robustness("lane_keeping", &s).abs() <= 1e-6);
    }
}

#[test]
fn lane_keeping_reports_the_worst_excursion() {
    let s = signal_from_columns(&[("lateral_offset", spike(0.0, -1.0, 20))]);
    approx(
        robustness("lane_keeping", &s),
        config().limits.lane_half_width_m - 1.0,
    );
}

#[test]
fn lane_keeping_opens_at_half_a_second_not_one_step_later() {
    let half = (0.5 / config().horizon.step_s).round() as usize - 1;
    let w = config().limits.lane_half_width_m;
    approx(
        robustness(
            "lane_keeping",
            &signal_from_columns(&[("lateral_offset", spike(0.0, 3.0, half))]),
        ),
        w - 3.0,
    );
    approx(
        robustness(
            "lane_keeping",
            &signal_from_columns(&[("lateral_offset", spike(0.0, 3.0, half - 1))]),
        ),
        w,
    );
}

// -- comfort ----------------------------------------------------------------------

#[test]
fn comfort_reports_the_tightest_of_its_six_bounds() {
    let s = signal_from_columns(&[
        ("accel", constant(0.5)),
        ("jerk", spike(0.0, 3.6, 17)),
        ("lateral_accel", constant(0.2)),
    ]);
    approx(
        robustness("comfort", &s),
        config().limits.max_jerk_mps3 - 3.6,
    );
}

#[test]
fn comfort_catches_harsh_braking() {
    let s = signal_from_columns(&[("accel", spike(0.0, -5.0, 4))]);
    approx(
        robustness("comfort", &s),
        config().limits.max_decel_mps2 - 5.0,
    );
}

#[test]
fn comfort_catches_a_sharp_lateral_swerve() {
    let s = signal_from_columns(&[("lateral_accel", spike(0.0, 3.0, 8))]);
    approx(
        robustness("comfort", &s),
        config().limits.max_lat_accel_mps2 - 3.0,
    );
}

// -- liveness ---------------------------------------------------------------------

#[test]
fn makes_progress_takes_the_best_moment_in_the_horizon() {
    approx(
        robustness(
            "makes_progress",
            &signal_from_columns(&[("progress_slack", spike(-5.0, 2.0, t() - 1))]),
        ),
        2.0,
    );
}

#[test]
fn makes_progress_fails_when_the_plan_never_covers_the_distance() {
    approx(
        robustness(
            "makes_progress",
            &signal_from_columns(&[("progress_slack", constant(-7.5))]),
        ),
        -7.5,
    );
}

#[test]
fn the_liveness_gate_excuses_an_obstruction_that_is_not_a_lead_vehicle() {
    let s = signal_from_columns(&[
        ("speed", constant(0.0)),
        ("progress_slack", constant(-12.0)),
        ("clearance", constant(0.5)),
    ]);
    assert!(robustness("makes_progress", &s) > 0.0);
}

#[test]
fn the_progress_gate_looks_at_the_whole_horizon_not_just_now() {
    let mut clearance = constant(40.0);
    for c in &mut clearance[20..] {
        *c = 0.5;
    }
    let s = signal_from_columns(&[
        ("speed", constant(0.0)),
        ("progress_slack", constant(-12.0)),
        ("clearance", clearance),
    ]);
    assert!(robustness("makes_progress", &s) > 0.0);
}

#[test]
fn a_genuinely_clear_road_still_demands_progress() {
    let s = signal_from_columns(&[
        ("speed", constant(0.0)),
        ("progress_slack", constant(-12.0)),
    ]);
    assert!(robustness("makes_progress", &s) < 0.0);
}

#[test]
fn the_progress_gate_reads_the_lead_at_its_own_speed_not_the_plans() {
    let gap = config().limits.standstill_gap_m;
    // A plan heading at a stopped vehicle fast enough to eat its RSS
    // distance: its headway slack falls under the standstill gap at the end,
    // but the lead, standing, is still further off than following it takes.
    let mut headway = constant(20.0);
    for h in &mut headway[t() - 5..] {
        *h = 0.5 * gap;
    }
    let s = signal_from_columns(&[
        ("progress_slack", constant(-4.0)),
        ("headway_slack", headway),
        ("lead_room", constant(15.0)),
    ]);
    approx(robustness("makes_progress", &s), -4.0);
    // A plan that closes up on it does queue behind it.
    let mut room = constant(15.0);
    for r in &mut room[t() - 5..] {
        *r = 0.5 * gap;
    }
    let s = signal_from_columns(&[("progress_slack", constant(-4.0)), ("lead_room", room)]);
    assert!(robustness("makes_progress", &s) > 0.0);
}

// -- the specification as a whole ---------------------------------------------------

#[test]
fn spec_robustness_is_the_minimum_over_the_rules() {
    let s = signal_from_columns(&[
        ("clearance", spike(20.0, 0.4, 3)),
        ("headway_slack", spike(30.0, 1.1, 7)),
        ("lateral_offset", spike(0.0, 0.9, 12)),
    ]);
    let lowest = rules()
        .per_rule(&s, Eval::Exact)
        .iter()
        .map(|(_, v)| *v)
        .fold(f64::INFINITY, f64::min);
    approx(rules().spec_robustness(&s), lowest);
}

#[test]
fn an_all_satisfying_signal_has_positive_robustness() {
    assert!(rules().spec_robustness(&signal_from_columns(&[("speed", constant(6.0))])) > 0.0);
}

#[test]
fn hard_violations_are_detected_for_the_fallback() {
    let rules = rules();
    let per_rule = rules.per_rule(
        &signal_from_columns(&[("clearance", spike(20.0, -1.0, 15))]),
        Eval::Exact,
    );
    let hard = rules.hard_rules();
    assert!(per_rule
        .iter()
        .any(|(n, v)| hard.contains(&n.as_str()) && *v < 0.0));
    assert_eq!(
        RuleSet::worst_violated(&per_rule).as_deref(),
        Some("collision_free")
    );
}

#[test]
fn a_soft_violation_does_not_trigger_the_fallback() {
    let rules = rules();
    let per_rule = rules.per_rule(
        &signal_from_columns(&[("lateral_offset", spike(0.0, 1.4, 15))]),
        Eval::Exact,
    );
    let hard = rules.hard_rules();
    assert!(!per_rule
        .iter()
        .any(|(n, v)| hard.contains(&n.as_str()) && *v < 0.0));
    assert_eq!(
        RuleSet::worst_violated(&per_rule).as_deref(),
        Some("lane_keeping")
    );
}

// -- the objective ----------------------------------------------------------------

#[test]
fn the_objective_shows_diminishing_returns_past_the_margin() {
    let at = |c: f64| objective(&signal_from_columns(&[("clearance", constant(c))]));
    let below = at(1.8) - at(0.2);
    let beyond = at(6.6) - at(5.0);
    assert!(below > 0.0);
    assert!(beyond < 0.05 * below);
}

#[test]
fn a_deep_hard_violation_is_penalised_without_limit() {
    let only: Vec<Rule> = build_rules(&config())
        .unwrap()
        .into_iter()
        .filter(|r| r.name == "collision_free")
        .collect();
    let collision_free = RuleSet::new(only, &DRIVING_COLUMNS).unwrap();
    let at = |c: f64| {
        collision_free.objective(
            &signal_from_columns(&[("clearance", constant(c))]),
            Eval::Exact,
        )
    };
    assert!(((at(-1.0) - at(-6.0)) - 50.0).abs() <= 0.05);
    assert!(((at(-6.0) - at(-11.0)) - 50.0).abs() <= 0.05);
}

#[test]
fn a_deep_soft_violation_is_bounded_in_influence() {
    let at = |o: f64| objective(&signal_from_columns(&[("lateral_offset", constant(o))]));
    let near = at(2.0) - at(4.0);
    let far = at(8.0) - at(10.0);
    assert!(far < 0.05 * near);
}

#[test]
fn a_deep_speed_limit_violation_is_penalised_without_limit() {
    // Soft, but every m/s over the target costs the rule's weight however far
    // over it the plan is: saturated, the pull died a couple of m/s over, and
    // `makes_progress` drove the vehicle faster under a limit that dropped.
    let at = |h: f64| objective(&signal_from_columns(&[("speed_headroom", constant(h))]));
    assert!(((at(-2.0) - at(-7.0)) - 10.0).abs() <= 1e-9);
    assert!(((at(-7.0) - at(-12.0)) - 10.0).abs() <= 1e-9);
    // Satisfied, it still saturates at the margin like any soft rule.
    let speed_limit = build_rules(&config())
        .unwrap()
        .into_iter()
        .find(|r| r.name == "speed_limit")
        .unwrap();
    assert!(speed_limit.unbounded_penalty && !speed_limit.hard);
    assert!(at(0.75) - at(0.0) < 2.0 * speed_limit.margin);
}

#[test]
fn an_unbounded_penalty_keeps_a_soft_rule_linear_below_zero_only() {
    let bounded = RuleSet::new(vec![rule(1.0, 1.0)], &DRIVING_COLUMNS).unwrap();
    let unbounded = RuleSet::new(
        vec![rule(1.0, 1.0).with_unbounded_penalty()],
        &DRIVING_COLUMNS,
    )
    .unwrap();
    let speed = |v: f64| signal_from_columns(&[("speed", constant(v))]);
    for v in [-0.5, -3.0, -20.0] {
        approx(unbounded.objective(&speed(v), Eval::Exact), v);
        approx(unbounded.merit_and_robustness(&speed(v)).0, v);
        approx(bounded.objective(&speed(v), Eval::Exact), v.tanh());
    }
    for v in [0.5, 3.0, 20.0] {
        approx(unbounded.objective(&speed(v), Eval::Exact), v.tanh());
    }
    // And it is not hard: no emergency plan.
    assert!(unbounded.hard_rules().is_empty());
}

#[test]
fn the_objective_prefers_progress_once_safety_is_satisfied() {
    let parked = signal_from_columns(&[
        ("speed", constant(0.0)),
        ("progress_slack", constant(-16.0)),
    ]);
    let driving =
        signal_from_columns(&[("speed", constant(8.0)), ("progress_slack", constant(0.5))]);
    assert!(objective(&driving) > objective(&parked));
}

#[test]
fn the_objective_prefers_safety_over_progress_when_they_conflict() {
    let unsafe_moving = signal_from_columns(&[
        ("speed", constant(10.0)),
        ("progress_slack", constant(4.0)),
        ("clearance", constant(-1.0)),
    ]);
    let safe_stopped = signal_from_columns(&[
        ("speed", constant(0.0)),
        ("progress_slack", constant(-16.0)),
        ("clearance", constant(3.0)),
    ]);
    assert!(objective(&safe_stopped) > objective(&unsafe_moving));
}

#[test]
fn every_rule_has_a_description_and_sane_weights() {
    for rule in build_rules(&config()).unwrap() {
        assert!(!rule.description.is_empty(), "{}", rule.name);
        assert!(rule.weight.is_finite() && rule.weight > 0.0);
        assert!(rule.margin > 0.0);
    }
}

#[test]
fn the_rule_set_covers_the_four_declared_families() {
    let mut names: Vec<String> = build_rules(&config())
        .unwrap()
        .into_iter()
        .map(|r| r.name)
        .collect();
    names.sort();
    let mut expected = vec![
        "speed_limit",
        "no_reverse",
        "stop_on_red",
        "stop_at_stop_line",
        "yield_at_crosswalk",
        "stop_at_route_end",
        "collision_free",
        "safe_headway",
        "stay_on_route",
        "lane_keeping",
        "comfort",
        "makes_progress",
    ];
    expected.sort();
    assert_eq!(names, expected);
}

#[test]
fn the_combined_score_equals_the_two_it_replaces() {
    let rules = rules();
    let mut state = 0u64;
    for _ in 0..8 {
        let rows: Vec<Vec<f64>> = (0..t())
            .map(|_| {
                (0..col::N_COLUMNS)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 16.0
                    })
                    .collect()
            })
            .collect();
        let s = Signal::from_rows(&rows);
        let (merit, robustness) = rules.merit_and_robustness(&s);
        approx(merit, rules.objective(&s, Eval::Exact));
        approx(robustness, rules.spec_robustness(&s));
        // `spec_robustness` takes the minimum rather than evaluating the
        // conjunction; the two agree by definition.
        approx(robustness, rules.spec().robustness(&s, Eval::Exact));
    }
}

// -- horizons and validation ------------------------------------------------------

#[test]
fn rule_windows_follow_the_horizon_rather_than_hardcoded_indices() {
    let mut fine = config();
    fine.horizon = Horizon {
        n_steps: 80,
        step_s: 0.05,
    };
    assert_eq!(fine.horizon.index_at(1.0), 19);
    assert_eq!(fine.horizon.rows_within(1.0), 20);
    build_rules(&fine).unwrap();
    let mut tiny = config();
    tiny.horizon = Horizon {
        n_steps: 4,
        step_s: 0.1,
    };
    build_rules(&tiny).unwrap();
}

#[test]
fn index_at_names_the_row_sampled_at_that_time() {
    for step_s in [0.1f64, 0.05, 0.2] {
        let horizon = Horizon {
            n_steps: (4.0 / step_s).round() as usize,
            step_s,
        };
        for row in 0..horizon.n_steps {
            let seconds = (row as f64 + 1.0) * step_s;
            assert_eq!(horizon.index_at(seconds), row);
            assert_eq!(horizon.rows_within(seconds), row + 1);
        }
    }
}

#[test]
fn index_at_and_rows_within_clamp_into_the_horizon() {
    let h = Horizon {
        n_steps: 40,
        step_s: 0.1,
    };
    assert_eq!(h.index_at(0.0), 0);
    assert_eq!(h.index_at(0.5), 4);
    assert_eq!(h.index_at(99.0), 39);
    assert_eq!(h.rows_within(0.0), 0);
    assert_eq!(h.rows_within(1.2), 12);
    assert_eq!(h.rows_within(99.0), 40);
}

fn rule(weight: f64, margin: f64) -> Rule {
    Rule::new(
        "r",
        always(gt(col::SPEED, 0.0), None),
        weight,
        margin,
        false,
        "a rule".into(),
    )
}

#[test]
fn a_rule_whose_interval_overflows_the_horizon_is_rejected() {
    let bad = Rule::new(
        "overflowing",
        always(gt(col::SPEED, 0.0), Some(Interval(0, Some(t() + 3)))),
        1.0,
        1.0,
        false,
        String::new(),
    );
    assert!(validate_rules(&[bad], t()).is_err());
}

#[test]
fn a_hard_rule_with_a_bounded_interval_is_rejected() {
    let bounded = Rule::new(
        "bounded_and_hard",
        always(gt(col::SPEED, 0.0), Some(Interval(0, Some(t() - 1)))),
        1.0,
        1.0,
        true,
        String::new(),
    );
    assert!(validate_rules(&[bounded], t()).is_err());
}

#[test]
fn the_shipped_specification_passes_validation() {
    for cruise in [4.0, 8.0, 20.0] {
        let mut c = config();
        c.cruise_speed_mps = cruise;
        validate_rules(&build_rules(&c).unwrap(), c.horizon.n_steps).unwrap();
    }
}

#[test]
fn a_weight_that_is_not_finite_and_positive_is_rejected() {
    for weight in [f64::NAN, f64::INFINITY, 0.0] {
        assert!(validate_rules(&[rule(weight, 1.0)], t()).is_err());
    }
}

#[test]
fn a_margin_that_is_nan_or_not_positive_is_rejected() {
    for margin in [f64::NAN, 0.0] {
        assert!(validate_rules(&[rule(1.0, margin)], t()).is_err());
    }
}

#[test]
fn an_infinite_margin_is_accepted_as_unsaturated() {
    validate_rules(&[rule(1.0, f64::INFINITY)], t()).unwrap();
    let unsaturated = RuleSet::new(vec![rule(1.0, f64::INFINITY)], &DRIVING_COLUMNS).unwrap();
    for speed in [0.5, 7.0, 40.0] {
        let s = signal_from_columns(&[("speed", constant(speed))]);
        approx(unsaturated.objective(&s, Eval::Exact), speed);
        approx(unsaturated.merit_and_robustness(&s).0, speed);
    }
}

#[test]
fn a_smoothing_temperature_that_is_not_finite_and_positive_is_rejected() {
    for temperature in [f64::NAN, f64::INFINITY, 0.0] {
        assert!(smooth(temperature).is_err());
    }
}

#[test]
fn a_different_specification_can_be_supplied_without_editing_anything() {
    let crawl = RuleSet::new(
        vec![Rule::new(
            "never_exceed_walking_pace",
            always(lt(col::SPEED, 1.4), None),
            1.0,
            1.0,
            true,
            "A deliberately different specification.".into(),
        )],
        &DRIVING_COLUMNS,
    )
    .unwrap();
    assert!(crawl.spec_robustness(&signal_from_columns(&[("speed", constant(9.0))])) < 0.0);
    assert!(crawl.spec_robustness(&signal_from_columns(&[("speed", constant(0.5))])) > 0.0);
}

#[test]
fn a_horizon_that_is_empty_or_runs_backwards_is_rejected() {
    for h in [
        Horizon {
            n_steps: 0,
            step_s: 0.1,
        },
        Horizon {
            n_steps: 40,
            step_s: 0.0,
        },
        Horizon {
            n_steps: 40,
            step_s: -0.1,
        },
        Horizon {
            n_steps: 40,
            step_s: f64::NAN,
        },
    ] {
        let e = h.validate().unwrap_err();
        assert!(e.message().contains("must be positive"));
    }
}

#[test]
fn hard_kept_rows_counts_the_rows_before_a_hard_rule_breaks() {
    let rules = rules();
    let kept = |clearance: Vec<f64>| {
        rules.hard_kept_rows(&signal_from_columns(&[("clearance", clearance)]))
    };
    assert_eq!(kept(constant(8.0)), Some(t()));
    assert_eq!(kept(spike(8.0, -0.1, 25)), Some(25));
    assert_eq!(kept(spike(8.0, -0.1, t() - 1)), Some(t() - 1));
    assert_eq!(kept(spike(8.0, -0.1, 3)), Some(3));
    // Within the first two rows, the fewest any window judges.
    assert_eq!(kept(spike(8.0, -0.1, 1)), Some(0));
    assert_eq!(kept(spike(8.0, -0.1, 0)), Some(0));
    // A soft rule broken changes nothing.
    let signal = signal_from_columns(&[("headway_slack", constant(-3.0))]);
    assert_eq!(rules.hard_kept_rows(&signal), Some(t()));
}
