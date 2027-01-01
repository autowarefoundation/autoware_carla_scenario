//! `tests/test_optimizer.py`, ported: does the search produce good driving?
//!
//! These assert on behaviour -- speed profiles, where the plan stops -- not
//! on numbers, so they hold for the Rust Sobol sequence as for Python's.
//! What the port leaves out, and why, is listed in the crate's README.

mod common;

use common::comfort::{accel_params, rollout};
use common::scenario::{curved_route, straight_route, Scenario};
use stl_driver_core::optimizer::{
    Clock, Optimizer, PlanSolution, BRAKE_ROW, HOLD_ROW, WARM_START_ROW,
};
use stl_driver_core::perception::{read_traffic_light, LightObservation, LightState};
use stl_driver_core::rollout::{Envelope, RolloutInputs, N_PARAMS};
use stl_driver_core::rules::build_rules;
use stl_driver_core::ruleset::RuleSet;
use stl_driver_core::signals::{col, signal_from_columns};
use stl_driver_core::stl::Eval;
use stl_driver_core::turning::turn_zone;
use stl_driver_core::StlDriverConfig;

fn config() -> StlDriverConfig {
    let mut config = StlDriverConfig::default();
    common::measured_errors(&mut config.limits);
    config
}

fn optimizer_for(config: &StlDriverConfig) -> Optimizer {
    Optimizer::new(
        RuleSet::new(
            build_rules(config).unwrap(),
            &stl_driver_core::signals::DRIVING_COLUMNS,
        )
        .unwrap(),
        config.clone(),
    )
}

fn optimizer() -> Optimizer {
    optimizer_for(&config())
}

fn solve(scenario: &Scenario) -> (RolloutInputs, PlanSolution) {
    let inputs = scenario.inputs(&config());
    let solution = optimizer().solve(&inputs, None, None);
    (inputs, solution)
}

fn speeds(solution: &PlanSolution) -> Vec<f64> {
    solution.signal.column(col::SPEED)
}

/// The plan's stations, integrated from its speeds as the rollout does (at
/// the mean of each step's): `progress_slack` no longer reads them past
/// what the target speed allows (#3631).
fn stations(solution: &PlanSolution, inputs: &RolloutInputs) -> Vec<f64> {
    let dt = config().horizon.step_s;
    let mut before = inputs.speed0_mps.max(0.0);
    let mut station = inputs.station0_m;
    speeds(solution)
        .into_iter()
        .map(|speed| {
            station += 0.5 * (before + speed) * dt;
            before = speed;
            station
        })
        .collect()
}

fn rule(solution: &PlanSolution, name: &str) -> f64 {
    solution.per_rule.iter().find(|(n, _)| n == name).unwrap().1
}

fn last(v: &[f64]) -> f64 {
    *v.last().unwrap()
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn min(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

// -- the anti-parking property ------------------------------------------------

#[test]
fn on_an_empty_road_it_drives() {
    let config = config();
    let (inputs, solution) = solve(&Scenario::at(0.0));
    assert!(solution.robustness > 0.0);
    assert!(!solution.needs_fallback);
    assert!(last(&speeds(&solution)) > 3.0);
    assert!(max(&solution.signal.column(col::ACCEL)) > config.limits.max_accel_mps2 * 0.7);
    let travelled: f64 = speeds(&solution).iter().sum::<f64>() * config.horizon.step_s;
    assert!(travelled > inputs.progress_target_m);
}

#[test]
fn from_a_standstill_it_pulls_away_smoothly() {
    let (_, solution) = solve(&Scenario::at(0.0));
    let speed = speeds(&solution);
    assert!(speed.windows(2).all(|w| w[1] - w[0] > -0.5));
    assert!(max(&solution.signal.column(col::ACCEL)) <= config().limits.max_accel_mps2 + 0.3);
}

#[test]
fn at_cruise_it_holds_a_steady_speed() {
    let (_, solution) = solve(&Scenario::at(8.0));
    let speed = speeds(&solution);
    let m = mean(&speed);
    assert!((m - 8.0).abs() <= 1.5);
    // torch's `std` is the sample standard deviation.
    let var = speed.iter().map(|s| (s - m).powi(2)).sum::<f64>() / (speed.len() - 1) as f64;
    assert!(var.sqrt() < 1.5);
}

#[test]
fn it_does_not_exceed_the_posted_limit() {
    let (_, solution) = solve(&Scenario {
        speed_limit_mps: Some(6.0),
        ..Scenario::at(5.0)
    });
    assert!(max(&speeds(&solution)) < 6.0 + config().limits.speed_tolerance_mps + 0.2);
    assert!(rule(&solution, "speed_limit") > -0.1);
}

// -- reacting to the world ------------------------------------------------------

#[test]
fn it_stops_short_of_a_stationary_obstacle() {
    let (_, solution) = solve(&Scenario::at(7.0).obstacle(22.0));
    assert!(min(&solution.signal.column(col::CLEARANCE)) > 0.0);
    let speed = speeds(&solution);
    assert!(last(&speed) < speed[0]);
    assert!(rule(&solution, "collision_free") > 0.0);
}

#[test]
fn it_slows_for_a_slower_vehicle_ahead() {
    let (_, solution) = solve(&Scenario {
        lead_station_m: 28.0,
        ..Scenario::at(9.0).obstacle(30.0)
    });
    assert!(last(&speeds(&solution)) < 6.0);
    assert!(rule(&solution, "safe_headway") > -0.5);
}

#[test]
fn it_stops_before_a_red_light() {
    let (inputs, solution) = solve(&Scenario {
        stop_station_m: 25.0,
        light_active: true,
        ..Scenario::at(7.0)
    });
    assert!(last(&stations(&solution, &inputs)) < 25.0);
    assert!(rule(&solution, "stop_on_red") > 0.0);
    let speed = speeds(&solution);
    assert!(last(&speed) < speed[0] * 0.75);
}

#[test]
fn a_light_turning_red_inside_the_margin_still_leaves_a_plan() {
    let config = config();
    for speed in [4.0, 6.5, 8.0] {
        let observation = LightObservation {
            green_arrows: Default::default(),
            state: LightState::Red,
            distance_m: config.limits.stop_room_m(speed, 0.0) + 1.0,
        };
        let light = read_traffic_light(
            Some(&observation),
            0.0,
            &config,
            speed,
            0.0,
            None,
            None,
            None,
        );
        let (_, solution) = solve(&Scenario {
            stop_station_m: light.stop_station_m,
            light_active: true,
            ..Scenario::at(speed)
        });
        assert!(!solution.needs_fallback, "at {speed} m/s");
        assert!(rule(&solution, "stop_on_red") >= 0.0, "at {speed} m/s");
    }
}

#[test]
fn it_drives_through_a_green_light() {
    let (inputs, solution) = solve(&Scenario {
        stop_station_m: 25.0,
        light_active: false,
        ..Scenario::at(7.0)
    });
    assert!(mean(&speeds(&solution)) > 5.0);
    assert!(last(&stations(&solution, &inputs)) > 25.0);
}

#[test]
fn it_slows_before_the_end_of_the_route() {
    let (inputs, solution) = solve(&Scenario {
        route: straight_route(200.0, 2.0),
        published_length_m: Some(18.0),
        ..Scenario::at(8.0)
    });
    assert!(last(&stations(&solution, &inputs)) < 19.0);
    let speed = speeds(&solution);
    assert!(last(&speed) < speed[0]);
}

#[test]
fn it_stops_at_the_end_of_a_route_that_ends() {
    let (inputs, solution) = solve(&Scenario {
        route: straight_route(200.0, 2.0),
        published_length_m: Some(25.0),
        route_end_station_m: Some(25.0),
        ..Scenario::at(7.0)
    });
    assert!(last(&stations(&solution, &inputs)) < 25.0);
    assert!(rule(&solution, "stop_at_route_end") > 0.0);
    let speed = speeds(&solution);
    assert!(last(&speed) < speed[0] * 0.75);
}

#[test]
fn at_rest_at_the_end_of_a_route_it_stays() {
    let (_, solution) = solve(&Scenario {
        route: straight_route(200.0, 2.0),
        published_length_m: Some(0.5),
        route_end_station_m: Some(0.5),
        ..Scenario::at(0.0)
    });
    assert!(max(&speeds(&solution)) < 0.5);
    assert!(rule(&solution, "makes_progress") >= 0.0);
}

#[test]
fn at_rest_short_of_the_end_of_a_route_it_moves_up() {
    let (_, solution) = solve(&Scenario {
        route: straight_route(200.0, 2.0),
        published_length_m: Some(10.0),
        route_end_station_m: Some(10.0),
        ..Scenario::at(0.0)
    });
    assert!(max(&speeds(&solution)) > 0.3);
    assert!(rule(&solution, "stop_at_route_end") > 0.0);
}

#[test]
fn it_stays_in_lane_on_a_curve() {
    let (_, solution) = solve(&Scenario {
        route: curved_route(45.0, 1.2),
        ..Scenario::at(7.0)
    });
    let offset = solution.signal.column(col::LATERAL_OFFSET);
    assert!(offset
        .iter()
        .all(|o| o.abs() < config().limits.lane_half_width_m));
    assert!(rule(&solution, "lane_keeping") > 0.0);
}

#[test]
fn it_respects_the_lateral_acceleration_bound_on_a_tight_curve() {
    let (_, solution) = solve(&Scenario {
        route: curved_route(25.0, 1.2),
        ..Scenario::at(9.0)
    });
    assert!(last(&speeds(&solution)) < 9.0);
}

#[test]
fn it_recentres_from_a_lateral_offset() {
    let (_, solution) = solve(&Scenario {
        offset0_m: Some(0.9),
        ..Scenario::at(6.0)
    });
    let offset = solution.signal.column(col::LATERAL_OFFSET);
    assert!((offset[0] - 0.9).abs() <= 0.1);
    assert!(last(&offset).abs() < 0.6);
}

// -- when the specification cannot be met ---------------------------------------

#[test]
fn an_unavoidable_obstacle_triggers_the_fallback() {
    let (_, solution) = solve(&Scenario::at(10.0).obstacle(2.0));
    assert!(solution.robustness < 0.0);
    assert!(solution.needs_fallback);
    assert_eq!(solution.worst_rule.as_deref(), Some("collision_free"));
    assert_eq!(solution.imminent_rule.as_deref(), Some("collision_free"));
}

#[test]
fn even_when_failing_it_prefers_slowing_down() {
    let (_, solution) = solve(&Scenario::at(11.0).obstacle(6.0));
    let speed = speeds(&solution);
    assert!(last(&speed) < speed[0]);
}

/// The comfort limit on braking of a bus: 2 m/s^2.
fn gentle() -> StlDriverConfig {
    let mut config = config();
    config.limits.max_decel_mps2 = 2.0;
    config
}

fn least(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

#[test]
fn it_brakes_beyond_comfort_when_no_comfortable_plan_keeps_clear() {
    // At 10 m/s a stop at 2 m/s^2 takes 25 m; the obstacle is 18 m ahead.
    let config = gentle();
    let optimizer = optimizer_for(&config);
    let inputs = Scenario::at(10.0).obstacle(18.0).inputs(&config);
    for params in optimizer.candidates(Envelope::Comfort, None, &inputs) {
        let signal = rollout(&params, &inputs, &config);
        assert!(optimizer.rules.hard_kept_rows(&signal).unwrap() < signal.rows());
    }
    let solution = optimizer.solve(&inputs, None, None);
    assert_eq!(solution.plan.envelope, Envelope::Emergency);
    assert!(rule(&solution, "collision_free") >= 0.0);
    assert!(rule(&solution, "comfort") < 0.0);
    assert!(!solution.needs_fallback);
    assert_eq!(solution.worst_rule.as_deref(), Some("comfort"));
    assert!(least(&solution.signal.column(col::ACCEL)) < -config.limits.max_decel_mps2);
}

#[test]
fn it_keeps_to_comfort_when_a_comfortable_plan_keeps_clear() {
    let config = gentle();
    for scenario in [Scenario::at(10.0).obstacle(45.0), Scenario::at(10.0)] {
        let solution = optimizer_for(&config).solve(&scenario.inputs(&config), None, None);
        assert_eq!(solution.plan.envelope, Envelope::Comfort);
        assert!(rule(&solution, "collision_free") >= 0.0);
    }
}

#[test]
fn a_plan_beyond_comfort_is_carried_on_in_its_own_envelope() {
    let config = gentle();
    let optimizer = optimizer_for(&config);
    let inputs = Scenario::at(10.0).obstacle(18.0).inputs(&config);
    let first = optimizer.solve(&inputs, None, None);
    let again = optimizer.solve(&inputs, Some(&first.plan), None);
    assert_eq!(again.plan.envelope, Envelope::Emergency);
    assert!(rule(&again, "collision_free") >= 0.0);
}

#[test]
fn the_fallback_window_covers_a_comfortable_stop() {
    let bus = optimizer_for(&gentle());
    let window = |speed: f64| bus.fallback_rows(&Scenario::at(speed).inputs(&gentle()));
    // `fallback_window_s` (1.2 s) at a crawl; the time a 2 m/s^2 stop takes,
    // with its jerk-limited ramp, above that; never past the horizon.
    assert_eq!(window(0.0), 12);
    assert_eq!(window(5.0), 28);
    assert_eq!(window(9.0), 40);
    let at_four = optimizer();
    assert_eq!(
        at_four.fallback_rows(&Scenario::at(9.0).inputs(&config())),
        28
    );
}

#[test]
fn an_unavoidable_violation_beyond_the_fixed_window_summons_the_emergency_stop() {
    // A collision 1.2 s to 3 s out that no plan avoids at 2 m/s^2, nor at
    // the emergency rate: a disc closing in at 6 m/s.
    let config = gentle();
    let optimizer = optimizer_for(&config);
    let mut inputs = Scenario::at(10.0).obstacle(30.0).inputs(&config);
    let dt = config.horizon.step_s;
    for (i, row) in inputs.actor_centres.iter_mut().enumerate() {
        row[0][0] = 30.0 - 6.0 * dt * (i + 1) as f64;
    }
    let solution = optimizer.solve(&inputs, None, None);
    assert!(rule(&solution, "collision_free") < 0.0);
    let kept = optimizer.rules.hard_kept_rows(&solution.signal).unwrap();
    assert!(
        kept >= config.horizon.rows_within(1.2),
        "broken after {kept} rows"
    );
    assert!(solution.needs_fallback);
    assert_eq!(solution.imminent_rule.as_deref(), Some("collision_free"));
}

#[test]
fn a_soft_violation_alone_does_not_trigger_the_fallback() {
    let (_, solution) = solve(&Scenario {
        offset0_m: Some(1.6),
        ..Scenario::at(6.0)
    });
    assert!(!solution.needs_fallback);
}

#[test]
fn a_distant_predicted_conflict_does_not_trigger_an_emergency_stop() {
    let (_, solution) = solve(&Scenario::at(9.0).obstacle(34.0));
    assert!(!solution.needs_fallback);
    assert!(solution.imminent_rule.is_none());
    let speed = speeds(&solution);
    assert!(last(&speed) < speed[0]);
}

#[test]
fn a_stationary_ego_does_not_emergency_brake_at_an_approaching_vehicle() {
    let (_, solution) = solve(&Scenario::at(0.0).obstacle(3.0));
    assert!(rule(&solution, "collision_free") < 0.0);
    assert!(!solution.needs_fallback);
}

#[test]
fn a_moving_ego_still_emergency_brakes_for_the_same_obstacle() {
    let (_, solution) = solve(&Scenario::at(9.0).obstacle(3.0));
    assert!(solution.needs_fallback);
    assert_eq!(solution.imminent_rule.as_deref(), Some("collision_free"));
}

#[test]
fn the_fallback_window_is_measured_in_the_opening_of_the_horizon() {
    let optimizer = optimizer();
    let n = config().horizon.n_steps;
    let mut late = vec![8.0; n];
    for v in &mut late[n - 5..] {
        *v = -3.0;
    }
    let signal = signal_from_columns(&[("clearance", late)]);
    assert!(optimizer
        .rules
        .imminent_hard_violation(&signal, 12)
        .is_none());
    let per_rule = optimizer.rules.per_rule(&signal, Eval::Exact);
    assert!(
        per_rule
            .iter()
            .find(|(n, _)| n == "collision_free")
            .unwrap()
            .1
            < 0.0
    );
    let mut early = vec![8.0; n];
    early[3] = -3.0;
    let signal = signal_from_columns(&[("clearance", early)]);
    assert_eq!(
        optimizer
            .rules
            .imminent_hard_violation(&signal, 12)
            .as_deref(),
        Some("collision_free")
    );
}

#[test]
fn selection_does_not_reward_simply_stopping() {
    let optimizer = optimizer();
    let n = config().horizon.n_steps;
    let stopped = signal_from_columns(&[("speed", vec![0.0; n]), ("clearance", vec![0.5; n])]);
    let driving = signal_from_columns(&[("speed", vec![7.0; n])]);
    let (m_stop, r_stop) = optimizer.rules.merit_and_robustness(&stopped);
    let (m_drive, r_drive) = optimizer.rules.merit_and_robustness(&driving);
    assert!(r_stop >= 0.0 && r_drive >= 0.0);
    assert!(m_drive > m_stop);
}

// -- search behaviour -------------------------------------------------------------

#[test]
fn the_same_inputs_give_the_same_plan() {
    let optimizer = optimizer();
    let inputs = Scenario::at(6.0).inputs(&config());
    let first = optimizer.solve(&inputs, None, None);
    let second = optimizer.solve(&inputs, None, None);
    assert_eq!(first.plan, second.plan);
    assert_eq!(first.robustness, second.robustness);
}

#[test]
fn refinement_improves_on_the_best_sample() {
    let config = config();
    let optimizer = optimizer();
    let inputs = Scenario::at(4.0).inputs(&config);
    let sampled = optimizer
        .candidates(Envelope::Comfort, None, &inputs)
        .iter()
        .map(|p| {
            optimizer
                .rules
                .objective(&rollout(p, &inputs, &config), Eval::Exact)
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let solution = optimizer.solve(&inputs, None, None);
    assert!(solution.n_refine_steps > 0);
    assert!(optimizer.rules.objective(&solution.signal, Eval::Exact) >= sampled - 1e-6);
}

#[test]
fn the_search_never_returns_a_worse_plan_than_its_seed() {
    let config = config();
    let optimizer = optimizer();
    for speed in [0.0, 3.0, 7.0, 12.0] {
        let inputs = Scenario::at(speed).inputs(&config);
        let solution = optimizer.solve(&inputs, None, None);
        let candidates = optimizer.candidates(Envelope::Comfort, None, &inputs);
        let braking = rollout(&candidates[candidates.len() - BRAKE_ROW], &inputs, &config);
        assert!(
            solution.robustness >= optimizer.rules.spec_robustness(&braking) - 1e-6,
            "at {speed}"
        );
    }
}

#[test]
fn a_warm_start_is_accepted_and_helps() {
    let optimizer = optimizer();
    let inputs = Scenario::at(6.0).inputs(&config());
    let cold = optimizer.solve(&inputs, None, None);
    let warm = optimizer.solve(&inputs, Some(&cold.plan), None);
    let objective = |s: &PlanSolution| optimizer.rules.objective(&s.signal, Eval::Exact);
    assert!(objective(&warm) >= objective(&cold) - 1e-6);
}

#[test]
fn the_objective_never_prefers_dawdling() {
    let config = config();
    let optimizer = optimizer();
    let limit = 8.0;
    let signal_at = |speed: f64| {
        let inputs = Scenario {
            speed_limit_mps: Some(limit),
            ..Scenario::at(speed)
        }
        .inputs(&config);
        rollout(&[0.0; N_PARAMS], &inputs, &config)
    };
    let score = |speed: f64| optimizer.rules.objective(&signal_at(speed), Eval::Exact);
    let speed_limit = optimizer
        .rules
        .rules()
        .iter()
        .find(|r| r.name == "speed_limit")
        .unwrap();
    let dawdling = speed_limit.formula.robustness(&signal_at(4.0), Eval::Exact);
    let cruising = speed_limit.formula.robustness(&signal_at(6.0), Eval::Exact);
    assert!((dawdling - cruising).abs() < 0.02);
    let climbing: Vec<f64> = [4.0, 5.0, 6.0, 7.0].iter().map(|s| score(*s)).collect();
    assert!(
        climbing.windows(2).all(|w| w[0] <= w[1]),
        "objective falls with speed: {climbing:?}"
    );
    assert!(score(limit + 2.0) < max(&climbing) - 1.0);
}

#[test]
fn the_continuity_rule_finds_last_step_s_plan() {
    let config = config();
    let optimizer = optimizer();
    let warm = accel_params(1.234, &config, 0.0);
    let inputs = Scenario::at(6.0).inputs(&config);
    let candidates = optimizer.candidates(Envelope::Comfort, Some(&warm), &inputs);
    let n = candidates.len();
    assert_eq!(candidates[n - WARM_START_ROW], warm);
    assert_ne!(candidates[n - BRAKE_ROW], warm);
    let braking = rollout(&candidates[n - BRAKE_ROW], &inputs, &config).column(col::SPEED);
    let holding = rollout(&candidates[n - HOLD_ROW], &inputs, &config).column(col::SPEED);
    assert!(last(&braking) < last(&holding) - 2.0);
}

#[test]
fn the_hold_speed_candidate_holds_speed() {
    let config = config();
    let optimizer = optimizer();
    for accel0 in [-2.0, -1.0, 0.0, 1.5] {
        let inputs = Scenario {
            accel0_mps2: accel0,
            ..Scenario::at(6.0)
        }
        .inputs(&config);
        let candidates = optimizer.candidates(Envelope::Comfort, None, &inputs);
        let hold = candidates[candidates.len() - HOLD_ROW];
        let speed = rollout(&hold, &inputs, &config).column(col::SPEED);
        assert!((last(&speed) - 6.0).abs() < 1.6, "from {accel0} m/s^2");
    }
}

#[test]
fn the_sampled_plans_are_lane_shaped() {
    let config = config();
    let optimizer = optimizer();
    let half = config.limits.lane_half_width_m;
    let control: Vec<f64> = optimizer
        .seeds()
        .iter()
        .map(|s| half * s[4].tanh())
        .collect();
    let end: Vec<f64> = optimizer
        .seeds()
        .iter()
        .map(|s| half * s[5].tanh())
        .collect();
    let fraction =
        |f: &dyn Fn(f64) -> bool| end.iter().filter(|e| f(**e)).count() as f64 / end.len() as f64;
    assert!(fraction(&|e| e.abs() < 0.3) > 0.4);
    assert!(fraction(&|e| e.abs() > 0.9 * half) < 0.15);
    for (c, e) in control.iter().zip(&end) {
        assert!(c * e >= -1e-6);
        assert!(c.abs() <= e.abs() + 1e-6);
    }
    assert!(end.iter().map(|e| e.abs()).fold(0.0, f64::max) > 0.8 * half);
}

#[test]
fn nothing_the_search_can_try_breaks_the_comfort_bounds() {
    let config = config();
    let optimizer = optimizer();
    let limits = &config.limits;
    let (lowest, highest) = limits.plan_accel_envelope();
    for accel0 in [lowest, 0.0, highest] {
        let inputs = Scenario {
            accel0_mps2: accel0,
            ..Scenario::at(5.0)
        }
        .inputs(&config);
        for params in optimizer.candidates(Envelope::Comfort, Some(&[0.0; N_PARAMS]), &inputs) {
            let signal = rollout(&params, &inputs, &config);
            assert!(max(&signal.column(col::ACCEL)) <= limits.max_accel_mps2);
            assert!(min(&signal.column(col::ACCEL)) >= -limits.max_decel_mps2);
            assert!(signal
                .column(col::JERK)
                .iter()
                .all(|j| j.abs() <= limits.max_jerk_mps3));
        }
    }
}

#[test]
fn fixed_plans_close_the_batch() {
    let config = config();
    let optimizer = optimizer();
    let inputs = Scenario {
        accel0_mps2: 0.5,
        ..Scenario::at(6.0)
    }
    .inputs(&config);
    let warm = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let batch = optimizer.candidates(Envelope::Comfort, Some(&warm), &inputs);
    let n = batch.len();
    assert_eq!(n, config.optimizer.n_samples + 3);
    assert_eq!(batch[n - WARM_START_ROW], warm);
    assert_eq!(batch[n - HOLD_ROW], accel_params(0.0, &config, 0.5));
    let brake = -config.limits.max_decel_mps2 * 0.9;
    assert_eq!(batch[n - BRAKE_ROW], accel_params(brake, &config, 0.5));
    // Without a warm start, holding speed stands in for it.
    let batch = optimizer.candidates(Envelope::Comfort, None, &inputs);
    assert_eq!(batch[n - WARM_START_ROW], batch[n - HOLD_ROW]);
    // Beyond comfort, the brake levels join the sweep and the stop is the
    // emergency stop.
    let batch = optimizer.candidates(Envelope::Emergency, None, &inputs);
    let n = batch.len();
    assert_eq!(n, config.optimizer.n_samples + 3 + 3);
    assert_eq!(
        batch[n - BRAKE_ROW],
        optimizer.emergency_stop_params(&inputs)
    );
    let levels = optimizer.brake_levels();
    assert!(levels.windows(2).all(|w| w[0] > w[1]));
    assert!(levels[0] < -config.limits.max_decel_mps2);
    assert!(levels[2] > -config.limits.emergency_decel_mps2);
}

#[test]
fn the_candidate_batch_is_the_same_width_with_or_without_a_warm_start() {
    let config = config();
    let optimizer = optimizer();
    let inputs = Scenario::at(6.0).inputs(&config);
    let cold = optimizer.candidates(Envelope::Comfort, None, &inputs);
    let warm = optimizer.candidates(Envelope::Comfort, Some(&[0.0; N_PARAMS]), &inputs);
    assert_eq!(cold.len(), config.optimizer.n_samples + 3);
    assert_eq!(warm.len(), cold.len());
    assert_eq!(cold.last(), warm.last());
}

#[test]
fn alternatives_are_reported_for_inspection() {
    let (_, solution) = solve(&Scenario::at(6.0));
    assert_eq!(
        solution.alternatives.len(),
        config().optimizer.n_reported_candidates
    );
    // The runners-up to the plan driven, never the plan itself.
    assert!(!solution.alternatives.contains(&solution.plan));
}

#[test]
fn every_rule_is_reported() {
    let config = config();
    let (_, solution) = solve(&Scenario::at(6.0));
    let rules = build_rules(&config).unwrap();
    let names: Vec<&str> = solution.per_rule.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        rules.iter().map(|r| r.name.as_str()).collect::<Vec<_>>()
    );
    assert!(solution.per_rule.iter().all(|(_, v)| v.is_finite()));
}

#[test]
fn the_reported_robustness_is_the_minimum_over_rules() {
    let (_, solution) = solve(&Scenario::at(6.0));
    let lowest = solution
        .per_rule
        .iter()
        .map(|(_, v)| *v)
        .fold(f64::INFINITY, f64::min);
    assert!((solution.robustness - lowest).abs() <= 1e-4);
}

#[test]
fn the_search_is_a_fixed_amount_of_work_by_default() {
    let config = config();
    assert!(config.optimizer.time_budget_s.is_none());
    let (_, solution) = solve(&Scenario::at(6.0));
    assert_eq!(solution.n_refine_steps, config.optimizer.n_refine_steps);
}

// -- the time budget, on a clock only the test moves ----------------------------

/// A refinement step's cost on the fake clock. A power of two, so every sum
/// of steps is exact.
const STEP_COST_S: f64 = 1.0 / 64.0;

/// Reads `0` when the solve starts, `sampling` when refinement starts, and
/// `STEP_COST_S` more at the end of every refinement step: the search reads
/// the clock once at its start, at the start and end of every step, and at
/// its end.
struct FakeClock {
    calls: usize,
    sampling_s: f64,
}

impl Clock for FakeClock {
    fn now_s(&mut self) -> f64 {
        let call = self.calls;
        self.calls += 1;
        if call == 0 {
            return 0.0;
        }
        // Calls 1, 2 are step 0's start and end, 3, 4 step 1's, ...
        self.sampling_s + (call / 2) as f64 * STEP_COST_S
    }
}

fn solve_on_a_fake_clock(budget_s: f64, sampling_s: f64) -> PlanSolution {
    let mut config = config();
    config.optimizer.time_budget_s = Some(budget_s);
    let optimizer = optimizer_for(&config);
    let mut clock = FakeClock {
        calls: 0,
        sampling_s,
    };
    optimizer.solve(&Scenario::at(6.0).inputs(&config), None, Some(&mut clock))
}

#[test]
fn the_time_budget_stops_after_exactly_the_steps_that_fit() {
    for fits in [1, 2, 3] {
        assert!(fits < config().optimizer.n_refine_steps);
        let solution = solve_on_a_fake_clock(fits as f64 * STEP_COST_S, 0.0);
        assert_eq!(solution.n_refine_steps, fits);
    }
}

#[test]
fn the_time_budget_predicts_the_step_it_is_about_to_allow() {
    for started in [2, 3] {
        let solution = solve_on_a_fake_clock((started as f64 - 0.5) * STEP_COST_S, 0.0);
        assert_eq!(solution.n_refine_steps, started - 1);
    }
}

#[test]
fn a_budget_below_one_step_overruns_by_at_most_the_first_step() {
    let solution = solve_on_a_fake_clock(STEP_COST_S / 2.0, 0.0);
    assert_eq!(solution.n_refine_steps, 1);
}

#[test]
fn a_budget_spent_by_sampling_takes_no_refinement_step() {
    let solution = solve_on_a_fake_clock(STEP_COST_S / 2.0, STEP_COST_S);
    assert_eq!(solution.n_refine_steps, 0);
    assert_eq!(solution.signal.rows(), config().horizon.n_steps); // still a usable plan
}

#[test]
fn without_a_clock_the_budget_is_not_enforced() {
    let mut config = config();
    config.optimizer.time_budget_s = Some(1e-9);
    let solution = optimizer_for(&config).solve(&Scenario::at(6.0).inputs(&config), None, None);
    assert_eq!(solution.n_refine_steps, config.optimizer.n_refine_steps);
    assert_eq!(solution.solve_seconds, 0.0);
}

/// A hard speed zone ahead -- a turn capped at 2.778 m/s -- under
/// requirements that allow far more braking than speeding up (pace 0.64
/// m/s^2, `pace_decel_mps2` 1.5, `max_decel_mps2` 2.0). The zone's approach
/// curve meets the speed `(v^2 - v_zone^2) / (2 pace_decel_mps2)` before it,
/// not the far longer distance the pace would take; and a plan setting out
/// as far before it as that deceleration takes, its braking built up at
/// the jerk limit, reaches the zone at or below its speed, within comfort.
#[test]
fn a_slow_zone_ahead_is_braked_for_at_the_comfortable_deceleration() {
    let mut config = gentle();
    config.limits.max_accel_mps2 = 0.8;
    config.limits.pace_accel_mps2 = 0.64;
    config.limits.rss_response_accel_mps2 = 0.8;
    config.turning.speed_mps = Some(2.778);
    let limits = config.limits.clone();
    let tolerance = limits.speed_tolerance_mps;
    let decel = limits.pace_decel_mps2;
    assert!(decel > limits.pace_accel_mps2);
    let v = 7.0;
    let mut inputs = Scenario::at(v).inputs(&config);
    let station0 = inputs.station0_m;

    // Where the curve meets the speed: braking at `pace_decel_mps2` from
    // there reaches the zone's held speed at its start.
    let probe = turn_zone(&config, Some((station0 + 100.0, station0 + 120.0))).unwrap();
    let held = probe.limit_m(probe.from_m, tolerance);
    let braking_m = (v * v - held * held) / (2.0 * decel);
    let curve_meets = probe.from_m - braking_m;
    assert!((probe.limit_m(curve_meets, tolerance) - v).abs() < 1e-9);
    assert!(probe.limit_m(curve_meets - 0.5, tolerance) > v);
    assert!(probe.limit_m(curve_meets + 0.5, tolerance) < v);
    let at_pace_m = (v * v - held * held) / (2.0 * limits.pace_accel_mps2);
    assert!(braking_m < 0.5 * at_pace_m, "{braking_m} m, {at_pace_m} m");

    // The zone as far ahead as braking at that deceleration takes, its
    // braking built up from none at the plan's jerk limit: `a / j` s of
    // ramp, over which the speed falls by `a^2 / 2j`.
    let ramp_s = decel / limits.plan_jerk_limit();
    let ramped = v - 0.5 * decel * ramp_s;
    let ramp_m = v * ramp_s - decel * ramp_s * ramp_s / 6.0;
    let from = station0 + ramp_m + (ramped * ramped - held * held) / (2.0 * decel);
    let zone = turn_zone(&config, Some((from, from + 20.0))).unwrap();
    inputs.speed_zones = vec![zone];
    inputs.progress_target_m =
        config.zoned_progress_target_m(inputs.progress_target_m, v, |ahead_m| {
            inputs.limit_at(station0 + ahead_m, tolerance)
        });
    inputs.speed_reference_mps = stl_driver_core::rollout::speed_reference(&inputs, &config);

    let solution = optimizer_for(&config).solve(&inputs, None, None);
    assert_eq!(solution.plan.envelope, Envelope::Comfort);
    assert!(
        rule(&solution, "speed_zone") >= 0.0,
        "{:?}",
        solution.per_rule
    );
    assert!(rule(&solution, "comfort") >= 0.0, "{:?}", solution.per_rule);
    let speeds = speeds(&solution);
    let stations = stations(&solution, &inputs);
    let entry = stations
        .iter()
        .position(|s| *s >= zone.from_m)
        .expect("the plan reaches the zone");
    assert!(
        speeds[entry] <= zone.speed_mps,
        "entered at {} m/s",
        speeds[entry]
    );
}
