//! `tests/test_rollout.py`, ported: the kinematics mean what they say, and
//! the model is differentiable the way the optimizer needs (through
//! `Dual<6>` here, where Python used autograd). What the port leaves out,
//! and why, is listed in the crate's README.

#![allow(clippy::needless_range_loop)]

mod common;

use common::comfort::{accel_params, plan_xy, plan_xy_paced, rollout};
use common::scenario::{curved_route, straight_into_a_bend, straight_route, Scenario};
use stl_driver_core::real::Dual;
use stl_driver_core::rollout::{
    self, braking_need_mps2, knot_params, knot_step_limit, knot_times_s, speed_reference,
    ActorRole, CrossingWay, Envelope, Params, RolloutInputs, N_PARAMS,
};
use stl_driver_core::rules::build_rules;
use stl_driver_core::ruleset::RuleSet;
use stl_driver_core::signals::{col, saturate, Signal, DRIVING_COLUMNS};
use stl_driver_core::stl::{Eval, Formula};
use stl_driver_core::turning::turn_zone;
use stl_driver_core::StlDriverConfig;

fn config() -> StlDriverConfig {
    common::ego_config()
}

/// The hardest a lead vehicle may brake in these scenes, m/s²
/// (`Scenario::lead_brake_mps2`).
const LEAD_BRAKE_MPS2: f64 = 8.0;

fn rules(config: &StlDriverConfig) -> RuleSet {
    RuleSet::new(build_rules(config).unwrap(), &DRIVING_COLUMNS).unwrap()
}

const HOLD: Params = [0.0; N_PARAMS];

fn constant_accel(accel: f64, accel0: f64) -> Params {
    let config = config();
    accel_params(accel, &config, accel0)
}

fn run(params: &Params, scenario: &Scenario) -> Signal<f64> {
    rollout(params, &scenario.inputs(&config()), &config())
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0, f64::max)
}

fn min(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

/// `d score / d params` at `params`.
fn gradient(
    params: &Params,
    score: impl Fn(&Signal<Dual<N_PARAMS>>) -> Dual<N_PARAMS>,
    inputs: &RolloutInputs,
) -> [f64; N_PARAMS] {
    let dual: [Dual<N_PARAMS>; N_PARAMS] = std::array::from_fn(|i| Dual::var(params[i], i));
    score(&rollout(&dual, inputs, &config())).d
}

fn formula(rules: &RuleSet, name: &str) -> Formula {
    rules
        .rules()
        .iter()
        .find(|r| r.name == name)
        .unwrap()
        .formula
        .clone()
}

// -- shape and kinematics -------------------------------------------------------

#[test]
fn the_signal_has_the_shape_the_rules_expect() {
    let signal = run(&HOLD, &Scenario::default());
    assert_eq!(signal.rows(), config().horizon.n_steps);
    assert_eq!(signal.row(0).len(), DRIVING_COLUMNS.len());
    assert!(signal.to_rows().iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn holding_speed_keeps_the_speed() {
    let signal = run(&HOLD, &Scenario::at(7.0));
    assert!(signal
        .column(col::SPEED)
        .iter()
        .all(|s| (s - 7.0).abs() <= 1e-3));
}

#[test]
fn acceleration_ramps_in_from_the_measured_value() {
    let signal = run(&constant_accel(1.0, 0.0), &Scenario::at(2.0));
    let expected = |t: f64| {
        if t <= 1.0 {
            2.0 + t * t / 2.0
        } else {
            2.0 + 0.5 + (t - 1.0)
        }
    };
    let dt = config().horizon.step_s;
    for index in [9, 19, 39] {
        let t = (index + 1) as f64 * dt;
        assert!(
            (signal.get(index, col::SPEED) - expected(t)).abs() <= 0.06,
            "at {t}"
        );
    }
}

#[test]
fn the_opening_jerk_is_bounded() {
    let config = config();
    let signal = run(
        &constant_accel(config.limits.max_accel_mps2 * 0.95, 0.0),
        &Scenario::at(0.0),
    );
    assert!(max_abs(&signal.column(col::JERK)) < config.limits.max_jerk_mps3);
}

#[test]
fn no_plan_can_force_a_jerk_violation_across_the_envelope() {
    // The Python test sweeps the readings `_plausible_acceleration` passes
    // on; the plan envelope is what that confines them to.
    let config = config();
    let limits = &config.limits;
    let (lowest, highest) = limits.plan_accel_envelope();
    let hardest: Params = [3.0, 3.0, 3.0, 3.0, 0.0, 0.0];
    for k in 0..17 {
        let accel0 = lowest + (highest - lowest) * k as f64 / 16.0;
        let scenario = Scenario {
            accel0_mps2: accel0,
            ..Scenario::at(4.0)
        };
        for params in [hardest, hardest.map(|p| -p)] {
            let jerk = run(&params, &scenario).column(col::JERK);
            assert!(max_abs(&jerk) <= limits.max_jerk_mps3, "accel0 {accel0}");
        }
    }
    assert!(knot_step_limit(limits, &config.horizon) < limits.max_jerk_mps3);
}

#[test]
fn a_standstill_is_reported_as_a_standstill() {
    let signal = run(&constant_accel(0.0, 0.0), &Scenario::at(0.0));
    assert!(max_abs(&signal.column(col::SPEED)) < 1e-5);
    assert!(max_abs(&signal.column(col::ACCEL)) < 1e-4);
    assert!(max_abs(&signal.column(col::JERK)) < 1e-3);
}

#[test]
fn the_speed_floor_stops_the_vehicle_rather_than_reversing_it() {
    let signal = run(&constant_accel(-4.0, 0.0), &Scenario::at(0.5));
    let station = signal.column(col::PROGRESS_SLACK);
    assert!(station.windows(2).all(|w| w[1] - w[0] >= -1e-4));
    let n = station.len();
    assert!((station[n - 1] - station[n - 10]).abs() < 0.05);
}

#[test]
fn braking_to_a_stop_is_not_reported_as_reversing() {
    let config = config();
    let signal = run(&constant_accel(-4.0, 0.0), &Scenario::at(0.5));
    assert!(min(&signal.column(col::SPEED)) >= 0.0);
    let per_rule = rules(&config).per_rule(&signal, Eval::Exact);
    assert!(per_rule.iter().find(|(n, _)| n == "no_reverse").unwrap().1 > 0.0);
}

#[test]
fn no_lateral_input_stays_on_the_centreline_of_a_straight_route() {
    let config = config();
    let inputs = Scenario::default().inputs(&config);
    let signal = rollout(&HOLD, &inputs, &config);
    assert!(max_abs(&signal.column(col::LATERAL_OFFSET)) <= 1e-5);
    let (positions, heading) = plan_xy(&HOLD, &inputs, &config);
    assert!(positions.iter().all(|p| p[1].abs() <= 1e-4));
    assert!(max_abs(&heading) <= 1e-4);
}

#[test]
fn a_plan_that_stops_in_a_bend_keeps_the_path_heading() {
    let config = config();
    let radius = 15.0;
    let inputs = Scenario {
        route: curved_route(radius, std::f64::consts::FRAC_PI_2),
        accel0_mps2: -3.0,
        ..Scenario::at(4.0)
    }
    .inputs(&config);
    let params = constant_accel(-3.9, -3.0);
    let (positions, heading) = plan_xy(&params, &inputs, &config);
    let speed = rollout(&params, &inputs, &config).column(col::SPEED);
    let at_rest: Vec<usize> = (0..speed.len()).filter(|i| speed[*i] == 0.0).collect();
    assert!(
        at_rest.len() > config.horizon.n_steps / 2,
        "the plan should stop early"
    );
    let first = at_rest[0];
    let road = positions[first][0].atan2(radius - positions[first][1]);
    assert!(
        road > 5f64.to_radians(),
        "the stop should be well into the bend"
    );
    let tolerance = 2.5f64.to_radians();
    for i in &at_rest {
        assert!((heading[*i] - road).abs() < tolerance);
        assert_eq!(heading[*i], heading[first]);
    }
    assert!((heading[first] - heading[first - 1]).abs() < tolerance);
}

/// The speed along a path the vehicle drives point to point, one row per
/// step from the plan's start, and its change per step.
fn path_speeds(start: [f64; 2], positions: &[[f64; 2]], dt: f64) -> (Vec<f64>, Vec<f64>) {
    let mut previous = start;
    let speeds: Vec<f64> = positions
        .iter()
        .map(|p| {
            let v = (p[0] - previous[0]).hypot(p[1] - previous[1]) / dt;
            previous = *p;
            v
        })
        .collect();
    let accels = speeds.windows(2).map(|w| (w[1] - w[0]) / dt).collect();
    (speeds, accels)
}

/// The highest acceleration over a second of steps, as the controller
/// reads a plan's (its `speed_preview_s`).
fn mean_peak(accels: &[f64], dt: f64) -> f64 {
    accels
        .windows((1.0 / dt).round() as usize)
        .map(|w| w.iter().sum::<f64>() / w.len() as f64)
        .fold(f64::MIN, f64::max)
}

#[test]
fn the_vehicle_is_asked_to_speed_up_along_its_path_no_harder_than_the_plan_does() {
    // Held 2 m outside a bend (to the right of a left turn), the path is
    // longer than the route by a sixth: stepped by the route's station, its
    // points spread at the bend and a vehicle keeping to them in time speeds
    // up beyond `comfort`. Paced, the path's speed is the plan's.
    let config = config();
    let dt = config.horizon.step_s;
    let bounds = Envelope::Comfort.bounds(&config);
    let highest = bounds.highest;
    let inputs = Scenario {
        route: straight_into_a_bend(),
        offset0_m: Some(-2.0),
        accel0_mps2: highest,
        ..Scenario::at(3.0)
    }
    .inputs(&config);
    let mut params = constant_accel(highest, highest);
    params[4..].copy_from_slice(&rollout::offset_params(-2.0, &bounds));
    let speed = rollout(&params, &inputs, &config).column(col::SPEED);
    let start = [0.0, -2.0];

    let (stepped, _) = plan_xy(&params, &inputs, &config);
    let (_, stepped_accel) = path_speeds(start, &stepped, dt);
    let stepped_peak = mean_peak(&stepped_accel, dt);
    assert!(stepped_peak > highest + 0.2, "{stepped_peak}");

    let (paced, headings) = plan_xy_paced(&params, &inputs, &config);
    assert_eq!(paced.len(), stepped.len());
    let (paced_speed, paced_accel) = path_speeds(start, &paced, dt);
    // A chord covers its step at the mean of the speeds at its ends.
    let step_means: Vec<f64> = std::iter::once(inputs.speed0_mps)
        .chain(speed.iter().copied())
        .collect::<Vec<f64>>()
        .windows(2)
        .map(|w| 0.5 * (w[0] + w[1]))
        .collect();
    for (i, (v, want)) in paced_speed.iter().zip(&step_means).enumerate() {
        assert!(
            (v - want).abs() <= 0.01 * want.max(1.0),
            "row {i}: {v} vs {want}"
        );
    }
    let paced_peak = mean_peak(&paced_accel, dt);
    // Within the comfort bound the pacing keeps to (`plan_xy_paced`): the
    // linear interpolation along each sample interval at the bend leaves
    // the mean over a second a few hundredths above the plan's own.
    assert!(paced_peak <= config.limits.max_accel_mps2, "{paced_peak}");
    // The path is the same one, only walked at the plan's pace: off the
    // stepped chords by no more than their sagitta at the bend (2 cm, 2.1 at
    // an envelope of 1.946 m/s²).
    let mut stepped_path = vec![start];
    stepped_path.extend(&stepped);
    for (p, h) in paced.iter().zip(&headings) {
        let off = stepped_path
            .windows(2)
            .map(|w| distance_to_segment(*p, w[0], w[1]))
            .fold(f64::INFINITY, f64::min);
        assert!(off < 0.025, "{p:?} is {off} m off the path");
        assert!(h.is_finite());
    }
}

#[test]
fn a_path_walked_past_the_envelope_but_within_comfort_is_paced() {
    // The scene above, on a vehicle whose acceleration strays 1 m/s² more
    // from what it is asked (a made-up error) and whose comfort limit is
    // 1 m/s² higher: the same envelope. The stepped path asks for more
    // than the envelope and less than the comfort limit; the vehicle,
    // straying by its error, would be driven past that limit, so the path
    // is paced to the envelope.
    let mut config = config();
    config.limits.max_accel_mps2 += 1.0;
    *config.limits.accel_tracking_error_mps2.as_mut().unwrap() += 1.0;
    let dt = config.horizon.step_s;
    let bounds = Envelope::Comfort.bounds(&config);
    let highest = bounds.highest;
    let inputs = Scenario {
        route: straight_into_a_bend(),
        offset0_m: Some(-2.0),
        accel0_mps2: highest,
        ..Scenario::at(3.0)
    }
    .inputs(&config);
    let mut params = constant_accel(highest, highest);
    params[4..].copy_from_slice(&rollout::offset_params(-2.0, &bounds));
    let start = [0.0, -2.0];
    let (stepped, _) = plan_xy(&params, &inputs, &config);
    let stepped_peak = mean_peak(&path_speeds(start, &stepped, dt).1, dt);
    assert!(
        stepped_peak > highest + 0.2 && stepped_peak < config.limits.max_accel_mps2,
        "{stepped_peak}"
    );
    let (paced, _) = plan_xy_paced(&params, &inputs, &config);
    let paced_peak = mean_peak(&path_speeds(start, &paced, dt).1, dt);
    // The few hundredths the interpolation leaves (the test above), well
    // within the error the vehicle may add.
    assert!(
        paced_peak < highest + 0.05,
        "{paced_peak} against {highest}"
    );
}

#[test]
fn a_path_setting_out_faster_than_the_vehicle_is_paced_from_the_vehicles_speed() {
    // Held 2 m outside a bend of 30 m radius, the path is longer than the
    // route throughout by the same fraction: its own change of speed is the
    // plan's, scaled by that fraction, within the envelope, but it sets out
    // faster than the vehicle, which has the route's pace. A vehicle keeping
    // to it in time closes that step on top: over the controller's second,
    // from the speed it has, it is asked for more than the envelope. Paced,
    // the path sets out at the vehicle's pace and is asked for the plan's.
    let config = config();
    let dt = config.horizon.step_s;
    let bounds = Envelope::Comfort.bounds(&config);
    let highest = bounds.highest;
    let accel = 0.8 * highest;
    let inputs = Scenario {
        route: curved_route(30.0, 1.2),
        offset0_m: Some(-2.0),
        accel0_mps2: accel,
        ..Scenario::at(8.0)
    }
    .inputs(&config);
    let mut params = constant_accel(accel, accel);
    params[4..].copy_from_slice(&rollout::offset_params(-2.0, &bounds));
    let start = [0.0, -2.0];
    let span = (1.0 / dt).round() as usize;
    // What a vehicle at the plan's start speed is asked over a second.
    let asked = |positions: &[[f64; 2]]| {
        let (speeds, accels) = path_speeds(start, positions, dt);
        let first = inputs.speed0_mps + 0.5 * accel * dt;
        (
            (speeds[span] - first) / (span as f64 * dt),
            mean_peak(&accels, dt),
        )
    };

    let (stepped, _) = plan_xy(&params, &inputs, &config);
    let (stepped_asked, stepped_own) = asked(&stepped);
    assert!(stepped_own <= highest, "{stepped_own}");
    assert!(stepped_asked > highest + 0.1, "{stepped_asked}");

    let (paced, _) = plan_xy_paced(&params, &inputs, &config);
    assert_ne!(paced, stepped);
    let (paced_asked, paced_own) = asked(&paced);
    assert!(paced_own <= highest, "{paced_own}");
    assert!(
        (paced_asked - accel).abs() < 0.02,
        "{paced_asked} against {accel}"
    );
}

fn distance_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let squared = (dx * dx + dy * dy).max(1e-12);
    let f = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / squared).clamp(0.0, 1.0);
    (p[0] - a[0] - f * dx).hypot(p[1] - a[1] - f * dy)
}

#[test]
fn a_path_on_the_route_is_paced_as_it_is_stepped() {
    let config = config();
    let bounds = Envelope::Comfort.bounds(&config);
    for (route, offset0) in [
        (straight_into_a_bend(), None),
        (curved_route(30.0, 1.2), None),
        (straight_route(300.0, 2.0), Some(1.0)),
    ] {
        let inputs = Scenario {
            route,
            offset0_m: offset0,
            ..Scenario::at(5.0)
        }
        .inputs(&config);
        let mut params = constant_accel(0.5, 0.0);
        params[4..].copy_from_slice(&rollout::offset_params(offset0.unwrap_or(0.0), &bounds));
        assert_eq!(
            plan_xy_paced(&params, &inputs, &config),
            plan_xy(&params, &inputs, &config)
        );
    }
}

/// A plan entirely at rest keeps the ego's own heading (the rig's, 0), on
/// a route at 30 deg to it: the route's heading there is one the ego could
/// take only by driving. (Standing across a junction, a bus was planned to
/// stand turned 39 deg from where it stood.)
#[test]
fn a_plan_entirely_at_rest_keeps_the_egos_heading() {
    let config = config();
    let yaw = 30f64.to_radians();
    let route: Vec<[f64; 2]> = (0..151)
        .map(|i| [2.0 * i as f64 * yaw.cos(), 2.0 * i as f64 * yaw.sin()])
        .collect();
    let inputs = Scenario {
        route,
        ..Scenario::at(0.0)
    }
    .inputs(&config);
    let (positions, heading) = plan_xy(&constant_accel(-2.0, 0.0), &inputs, &config);
    assert!(positions
        .iter()
        .all(|p| (p[0] - positions[0][0]).abs() < 1e-8 && (p[1] - positions[0][1]).abs() < 1e-8));
    assert!(heading.iter().all(|h| *h == 0.0), "{heading:?}");
}

#[test]
fn the_signal_has_no_nan_gradient_at_rest() {
    // Python checks the heading of `plan_xy`, which autograd differentiates;
    // here `plan_xy` is a float-only output, so the gradient checked is the
    // signal's, which runs through the same at-rest branches.
    let config = config();
    for (speed0, accel) in [(0.0, -2.0), (4.0, -3.9)] {
        let inputs = Scenario {
            route: curved_route(15.0, std::f64::consts::FRAC_PI_2),
            ..Scenario::at(speed0)
        }
        .inputs(&config);
        let params = constant_accel(accel, 0.0);
        let dual: [Dual<N_PARAMS>; N_PARAMS] = std::array::from_fn(|i| Dual::var(params[i], i));
        let signal = rollout(&dual, &inputs, &config);
        for t in 0..signal.rows() {
            for c in 0..DRIVING_COLUMNS.len() {
                let x = signal.get(t, c);
                assert!(
                    x.v.is_finite() && x.d.iter().all(|d| d.is_finite()),
                    "row {t} column {c}"
                );
            }
        }
    }
}

#[test]
fn the_plan_starts_from_the_measured_lateral_offset() {
    let signal = run(
        &HOLD,
        &Scenario {
            offset0_m: Some(0.6),
            ..Scenario::default()
        },
    );
    assert!((signal.get(0, col::LATERAL_OFFSET) - 0.6).abs() <= 0.05);
}

#[test]
fn a_curve_produces_lateral_acceleration() {
    let straight = run(&HOLD, &Scenario::default());
    assert!(max_abs(&straight.column(col::LATERAL_ACCEL)) < 0.05);
    let curved = run(
        &HOLD,
        &Scenario {
            route: curved_route(40.0, 1.2),
            ..Scenario::at(8.0)
        },
    );
    let peak = max_abs(&curved.column(col::LATERAL_ACCEL));
    assert!((peak - 1.6).abs() <= 0.25 * 1.6, "{peak}");
}

#[test]
fn lateral_acceleration_stays_finite_at_a_standstill() {
    let signal = run(
        &constant_accel(0.0, 0.0),
        &Scenario {
            route: curved_route(20.0, 1.2),
            ..Scenario::at(0.0)
        },
    );
    let lateral = signal.column(col::LATERAL_ACCEL);
    assert!(lateral.iter().all(|a| a.is_finite()));
    assert!(max_abs(&lateral) < 1.0);
}

// -- environment columns ----------------------------------------------------------

#[test]
fn clearance_saturates_when_the_road_is_empty() {
    let signal = run(&HOLD, &Scenario::default());
    let cap = config().limits.saturation_m;
    assert!(signal
        .column(col::CLEARANCE)
        .iter()
        .all(|c| (c - cap).abs() <= 1e-6));
}

#[test]
fn clearance_falls_as_the_plan_approaches_an_obstacle() {
    let clearance = run(&HOLD, &Scenario::at(6.0).obstacle(25.0)).column(col::CLEARANCE);
    assert!(clearance[0] > *clearance.last().unwrap());
    assert!(min(&clearance) < 5.0);
}

#[test]
fn clearance_accounts_for_the_rear_axle_origin() {
    let config = config();
    let scenario = Scenario {
        actors: vec![(10.0, 0.0, 1.0)],
        ..Scenario::at(0.0)
    };
    let signal = run(&constant_accel(0.0, 0.0), &scenario);
    // From the ego's front bumper, `ego_front_m` ahead of the rear axle.
    let expected = 10.0 - config.limits.ego_front_m() - 1.0 - config.limits.clearance_m();
    let got = signal.get(0, col::CLEARANCE);
    assert!(
        (got - expected).abs() <= 1e-3 * expected.abs(),
        "{got} vs {expected}"
    );
}

#[test]
fn clearance_is_exact_in_dense_traffic() {
    let config = config();
    // Twenty discs spread over 60 m x 12 m (a fixed LCG; Python used torch's
    // generator).
    let mut state = 3u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let actors: Vec<(f64, f64, f64)> = (0..20)
        .map(|_| (uniform() * 60.0, uniform() * 12.0 - 6.0, 1.4))
        .collect();
    let inputs = Scenario {
        actors: actors.clone(),
        ..Scenario::at(5.0)
    }
    .inputs(&config);
    let signal = rollout(&HOLD, &inputs, &config);
    let (positions, heading) = plan_xy(&HOLD, &inputs, &config);
    let limits = &config.limits;
    let (half_length, half_width) = (limits.ego_length_m / 2.0, limits.ego_width_m / 2.0);
    for (t, p) in positions.iter().enumerate() {
        // Each disc's centre to the ego's box, its centre
        // `ego_rear_axle_to_centre_m` ahead of the rear axle.
        let (c, s) = (heading[t].cos(), heading[t].sin());
        let centre = [
            p[0] + limits.ego_rear_axle_to_centre_m * c,
            p[1] + limits.ego_rear_axle_to_centre_m * s,
        ];
        let mut exact = f64::INFINITY;
        for (x, y, r) in &actors {
            let (dx, dy) = (x - centre[0], y - centre[1]);
            let qx = (dx * c + dy * s).abs() - half_length;
            let qy = (dy * c - dx * s).abs() - half_width;
            let to_box = if qx > 0.0 && qy > 0.0 {
                qx.hypot(qy)
            } else {
                qx.max(qy)
            };
            exact = exact.min(to_box - r - limits.clearance_m());
        }
        let got = signal.get(t, col::CLEARANCE);
        assert!(
            (got - exact).abs() <= 1e-3 + 2e-3 * exact.abs(),
            "row {t}: {got} vs {exact}"
        );
    }
}

#[test]
fn headway_saturates_with_no_lead_vehicle() {
    let signal = run(&HOLD, &Scenario::default());
    let cap = config().limits.saturation_m;
    assert!(signal
        .column(col::HEADWAY_SLACK)
        .iter()
        .all(|c| (c - cap).abs() <= 1e-6));
}

fn rss_distance(speed: f64, lead_speed: f64, config: &StlDriverConfig) -> f64 {
    let l = &config.limits;
    let rho = l.rss_response();
    let required = speed * rho
        + 0.5 * l.rss_response_accel_mps2 * rho * rho
        + (speed + rho * l.rss_response_accel_mps2).powi(2) / (2.0 * l.max_decel_mps2)
        - lead_speed.powi(2) / (2.0 * LEAD_BRAKE_MPS2);
    required.max(l.standstill_gap_m)
}

fn ego_front_m(config: &StlDriverConfig) -> f64 {
    config.limits.ego_rear_axle_to_centre_m + config.limits.ego_length_m / 2.0
}

#[test]
fn headway_tightens_as_we_close_on_a_lead() {
    let config = config();
    let slack = run(
        &HOLD,
        &Scenario {
            lead_station_m: 30.0,
            ..Scenario::at(8.0)
        },
    )
    .column(col::HEADWAY_SLACK);
    assert!(slack[0] > *slack.last().unwrap());
    let expected = 30.0 - ego_front_m(&config) - rss_distance(8.0, 0.0, &config);
    assert!((slack[0] - expected).abs() <= 1.0);
}

#[test]
fn the_config_reports_the_front_bumper() {
    let config = config();
    assert!((config.limits.ego_front_m() - ego_front_m(&config)).abs() < 1e-12);
    assert!((ego_front_m(&config) - 3.75).abs() < 1e-12);
}

#[test]
fn headway_is_measured_from_the_front_bumper() {
    let config = config();
    let limits = &config.limits;
    let front = ego_front_m(&config);
    let slack = run(
        &constant_accel(0.0, 0.0),
        &Scenario {
            lead_station_m: front + 0.5,
            ..Scenario::at(0.0)
        },
    )
    .column(col::HEADWAY_SLACK);
    assert!((slack[0] - (0.5 - limits.standstill_gap_m)).abs() <= 1e-3);
    assert!(slack.iter().all(|s| *s < 0.0));
    let speed = 8.0;
    let required = rss_distance(speed, speed, &config);
    let slack0 = run(
        &HOLD,
        &Scenario {
            lead_station_m: front + required,
            lead_speed_mps: speed,
            ..Scenario::at(speed)
        },
    )
    .get(0, col::HEADWAY_SLACK);
    assert!((slack0 + speed * config.horizon.step_s).abs() <= 0.05);
}

#[test]
fn a_lead_at_our_own_speed_needs_far_less_room_than_a_stopped_one() {
    let config = config();
    assert!(rss_distance(8.0, 8.0, &config) < rss_distance(8.0, 0.0, &config) - 3.0);
    let moving = run(
        &HOLD,
        &Scenario {
            lead_station_m: 20.0,
            lead_speed_mps: 8.0,
            ..Scenario::at(8.0)
        },
    );
    let halted = run(
        &HOLD,
        &Scenario {
            lead_station_m: 20.0,
            lead_speed_mps: 0.0,
            ..Scenario::at(8.0)
        },
    );
    assert!(moving.get(0, col::HEADWAY_SLACK) > halted.get(0, col::HEADWAY_SLACK));
}

#[test]
fn a_stopped_lead_still_demands_the_full_stopping_distance() {
    let config = config();
    assert!((rss_distance(2.0, 12.0, &config) - config.limits.standstill_gap_m).abs() < 1e-12);
    assert!(rss_distance(10.0, 0.0, &config) > 100.0 / (2.0 * config.limits.max_decel_mps2));
}

#[test]
fn the_light_gate_carries_the_configured_magnitude() {
    let gate = config().limits.gate_magnitude_m;
    let off = run(
        &HOLD,
        &Scenario {
            light_active: false,
            ..Scenario::default()
        },
    );
    let on = run(
        &HOLD,
        &Scenario {
            light_active: true,
            ..Scenario::default()
        },
    );
    assert!(off.column(col::LIGHT_GATE).iter().all(|g| *g == -gate));
    assert!(on.column(col::LIGHT_GATE).iter().all(|g| *g == gate));
}

#[test]
fn route_slack_measures_distance_to_the_published_end() {
    let signal = run(
        &HOLD,
        &Scenario {
            route: straight_route(24.0, 2.0),
            ..Scenario::at(6.0)
        },
    );
    assert!(signal.get(signal.rows() - 1, col::ROUTE_SLACK).abs() <= 0.3);
}

#[test]
fn saturation_is_near_transparent_at_the_scales_the_rules_use() {
    let cap = config().limits.saturation_m;
    for value in [0.1, 0.5, 1.0, 3.0, 5.0] {
        for sign in [1.0, -1.0] {
            let s: f64 = saturate(sign * value, cap);
            assert!((s - sign * value).abs() <= 0.003 * value);
        }
    }
    assert!(saturate(1e6, cap) <= cap);
    assert!(saturate(-1e6, cap) >= -cap);
}

#[test]
fn speed_headroom_tracks_the_posted_limit() {
    let scale = config().limits.speed_headroom_scale_mps;
    // The last row: any plan can be under the limit by then.
    let last = config().horizon.n_steps - 1;
    let headroom = |speed: f64, limit: f64| {
        run(
            &HOLD,
            &Scenario {
                speed_limit_mps: Some(limit),
                ..Scenario::at(speed)
            },
        )
        .get(last, col::SPEED_HEADROOM)
    };
    assert!((headroom(11.5, 10.0) + 1.5).abs() <= 0.05);
    assert!((headroom(9.8, 10.0) - 0.2).abs() <= 0.05);
    assert!(headroom(4.0, 10.0) <= scale + 1e-6);
    assert!((headroom(4.0, 10.0) - scale).abs() <= 0.02);
    assert!(headroom(9.0, 10.0) < headroom(8.0, 10.0));
}

fn with_reference(scenario: &Scenario) -> RolloutInputs {
    let cfg = config();
    let mut inputs = scenario.inputs(&cfg);
    inputs.speed_reference_mps = speed_reference(&inputs, &cfg);
    inputs
}

/// The speed reference over a limit that just dropped below the speed: a
/// comfortable slow-down, braking at no more than `pace_decel_mps2` with
/// its acceleration changing no faster than the plan's jerk limit, that
/// eases off to arrive at the limit.
#[test]
fn the_speed_reference_slows_down_comfortably_and_eases_into_the_limit() {
    let cfg = config();
    let limits = &cfg.limits;
    let dt = cfg.horizon.step_s;
    let scenario = Scenario {
        speed_limit_mps: Some(2.0),
        ..Scenario::at(8.0)
    };
    let reference = speed_reference(&with_reference(&scenario), &cfg);
    let mut speeds = vec![8.0];
    speeds.extend(&reference);
    let accel: Vec<f64> = speeds.windows(2).map(|w| (w[1] - w[0]) / dt).collect();
    for a in &accel {
        assert!(*a <= 1e-9 && *a >= -limits.pace_decel_mps2 - 1e-9, "{a}");
    }
    for w in accel.windows(2) {
        assert!((w[1] - w[0]).abs() / dt <= limits.plan_jerk_limit() + 1e-6);
    }
    assert!(reference.last().unwrap() < &3.0, "slows down");
    // From under the limit it is never above the speed now.
    let under = Scenario {
        speed_limit_mps: Some(10.0),
        ..Scenario::at(8.0)
    };
    assert!(speed_reference(&with_reference(&under), &cfg)
        .iter()
        .all(|v| *v <= 8.0 + 1e-9));
}

/// Requirements that allow far more braking than speeding up (pace 0.64
/// m/s^2, `pace_decel_mps2` 1.5): the speed reference slows down to a
/// limit that dropped below the speed at the comfortable deceleration, not
/// at the pace speeding up is held to.
#[test]
fn the_speed_reference_slows_down_at_the_comfortable_deceleration_not_the_pace() {
    let mut cfg = config();
    cfg.limits.max_accel_mps2 = 0.8;
    cfg.limits.pace_accel_mps2 = 0.64;
    cfg.limits.max_decel_mps2 = 2.0;
    let limits = &cfg.limits;
    let dt = cfg.horizon.step_s;
    let scenario = Scenario {
        speed_limit_mps: Some(2.0),
        ..Scenario::at(8.0)
    };
    let mut inputs = scenario.inputs(&cfg);
    inputs.speed_reference_mps = speed_reference(&inputs, &cfg);
    let mut speeds = vec![8.0];
    speeds.extend(&inputs.speed_reference_mps);
    let hardest = speeds
        .windows(2)
        .map(|w| (w[1] - w[0]) / dt)
        .fold(f64::INFINITY, f64::min);
    assert!(
        (hardest + limits.pace_decel_mps2).abs() < 1e-9,
        "braked at {hardest} m/s^2"
    );
}

/// Over a limit that just dropped below the speed, a row is judged against
/// the speed reference where that is above the limit: slowing down as the
/// reference does is not a violation, holding the speed is, and more so
/// every row.
#[test]
fn speed_headroom_does_not_blame_a_comfortable_slow_down() {
    let cfg = config();
    let scenario = Scenario {
        speed_limit_mps: Some(2.0),
        ..Scenario::at(12.0)
    };
    let inputs = with_reference(&scenario);
    let reference = inputs.speed_reference_mps.clone();
    let brake = rollout(&[-1e3, -1e3, -1e3, -1e3, 0.0, 0.0], &inputs, &cfg);
    let hold = rollout(&HOLD, &inputs, &cfg);
    for t in 0..cfg.horizon.n_steps {
        let reachable = reference[t].max(2.0);
        assert!(brake.get(t, col::SPEED_HEADROOM) >= -1e-9, "row {t}");
        assert!(
            (hold.get(t, col::SPEED_HEADROOM) - (reachable - hold.get(t, col::SPEED))).abs()
                <= 1e-9,
            "row {t}"
        );
    }
    assert!(hold.get(0, col::SPEED_HEADROOM) > -0.1);
    assert!(hold.get(cfg.horizon.n_steps - 1, col::SPEED_HEADROOM) < -5.0);
}

/// At or under the limit with no acceleration to ramp off, every row is
/// judged against it, the first ones too: speeding up in the first second
/// is a violation as much as later.
#[test]
fn speed_headroom_judges_every_row_from_under_the_limit() {
    let cfg = config();
    let scenario = Scenario {
        speed_limit_mps: Some(2.5),
        ..Scenario::at(2.4)
    };
    let inputs = with_reference(&scenario);
    assert!(inputs.speed_reference_mps.iter().all(|v| *v <= 2.4 + 1e-9));
    let speed_up = rollout(&[3.0, 3.0, 0.0, 0.0, 0.0, 0.0], &inputs, &cfg);
    let over: Vec<usize> = (0..cfg.horizon.n_steps)
        .filter(|t| speed_up.get(*t, col::SPEED) > 2.5)
        .collect();
    assert!(over.first().is_some_and(|t| *t < cfg.horizon.index_at(1.0)));
    for t in over {
        let expected = 2.5 - speed_up.get(t, col::SPEED);
        assert!((speed_up.get(t, col::SPEED_HEADROOM) - expected).abs() <= 1e-9);
    }
}

// -- differentiability ------------------------------------------------------------

#[test]
fn the_rollout_gradient_matches_finite_differences() {
    // `gradcheck` on a short horizon, in double precision: every column.
    let mut config = config();
    config.horizon.n_steps = 8;
    let inputs = Scenario::at(5.0).inputs(&config);
    let params: Params = [0.0; N_PARAMS];
    let dual: [Dual<N_PARAMS>; N_PARAMS] = std::array::from_fn(|i| Dual::var(params[i], i));
    let analytic = rollout(&dual, &inputs, &config);
    let eps = 1e-6;
    for i in 0..N_PARAMS {
        let mut up = params;
        up[i] += eps;
        let mut down = params;
        down[i] -= eps;
        let (hi, lo) = (
            rollout(&up, &inputs, &config),
            rollout(&down, &inputs, &config),
        );
        for t in 0..analytic.rows() {
            for c in 0..DRIVING_COLUMNS.len() {
                let numeric = (hi.get(t, c) - lo.get(t, c)) / (2.0 * eps);
                let got = analytic.get(t, c).d[i];
                assert!(
                    (got - numeric).abs() <= 1e-4 + 1e-3 * numeric.abs(),
                    "d{}/dp{i} at {t}: {got} vs {numeric}",
                    DRIVING_COLUMNS[c]
                );
            }
        }
    }
}

#[test]
fn the_lateral_gradient_survives_the_station_lookup() {
    let config = config();
    let inputs = Scenario {
        route: curved_route(50.0, 1.2),
        ..Scenario::at(7.0)
    }
    .inputs(&config);
    let rules = rules(&config);
    let params: Params = [0.1, -0.2, 0.05, 0.0, 0.3, -0.4];
    let analytic = gradient(&params, |s| rules.objective(s, Eval::Softmax(4.0)), &inputs);
    let score = |p: &Params| rules.objective(&rollout(p, &inputs, &config), Eval::Softmax(4.0));
    let step = 1e-3;
    for i in 0..N_PARAMS {
        let mut up = params;
        up[i] += step;
        let mut down = params;
        down[i] -= step;
        let numeric = (score(&up) - score(&down)) / (2.0 * step);
        assert!(
            (analytic[i] - numeric).abs() <= 2e-2 + 5e-2 * numeric.abs(),
            "p{i}: {} vs {numeric}",
            analytic[i]
        );
    }
    assert!(max_abs(&analytic[4..]) > 1e-3);
}

#[test]
fn the_longitudinal_gradient_points_the_right_way() {
    let config = config();
    let inputs = Scenario::at(9.0).obstacle(43.0).inputs(&config);
    let rules = rules(&config);
    let clearance = rollout(&HOLD, &inputs, &config).column(col::CLEARANCE);
    assert!(0.0 < min(&clearance) && min(&clearance) < 2.0);
    let g = gradient(&HOLD, |s| rules.objective(s, Eval::Softmax(4.0)), &inputs);
    assert!(g[..4].iter().sum::<f64>() < 0.0);
}

/// A plan that ends in a road user's way ([`CrossingWay`]) -- its front
/// past where it reaches the way, its rear not past it by the time the road
/// user comes, going on at the speed it ends at -- reads a breach on its
/// last row's clearance, however far past the horizon the road user comes:
/// no more than a touch within the clearance. One ending short of the way,
/// or past it in time, reads as before; no other row changes.
#[test]
fn a_plan_that_ends_in_a_way_a_road_user_is_yet_to_come_along_reads_a_breach() {
    let config = config();
    let floor = config.limits.clearance_m();
    // The ways' stations from where the ego is.
    let scene = |speed: f64, ways: Vec<CrossingWay>| {
        let mut inputs = Scenario::at(speed).inputs(&config);
        let s0 = inputs.station0_m;
        inputs.crossing_ways = ways
            .into_iter()
            .map(|w| CrossingWay {
                enter_m: s0 + w.enter_m,
                leave_m: s0 + w.leave_m,
                ..w
            })
            .collect();
        rollout(&constant_accel(0.0, 0.0), &inputs, &config).column(col::CLEARANCE)
    };
    let way = |from: f64, to: f64, arrives_s: f64| CrossingWay {
        enter_m: from,
        leave_m: to,
        arrives_s,
    };
    let close = |a: f64, b: f64, tol: f64| assert!((a - b).abs() <= tol, "{a} vs {b}");
    let clear = scene(0.0, Vec::new());
    let n = clear.len();
    // At rest, the ego's front 1 m into a way the road user reaches in 10 s,
    // or within the horizon: a breach, how far short of past the rear is,
    // saturated at the clearance.
    for arrives_s in [10.0, 2.0] {
        let stood = scene(0.0, vec![way(-1.0, 8.0, arrives_s)]);
        assert_eq!(stood[..n - 1], clear[..n - 1]);
        let last = stood[n - 1];
        assert!(last < 0.0 && last > -floor, "{last}");
        close(last, saturate(-8.0, floor), 1e-12);
    }
    // Short of it, or past it: as before.
    assert_eq!(scene(0.0, vec![way(0.5, 8.0, 10.0)]), clear);
    assert_eq!(scene(0.0, vec![way(-9.0, -0.5, 10.0)]), clear);
    // At 3 m/s, 12 m on at the end, the rear 20 m short of past the way at
    // the start: the road user coming in 10 s, the ego is past by then
    // (12 + 3 x 6 > 20); coming in 5 s, it is not (12 + 3 < 20).
    let moving = scene(3.0, Vec::new());
    assert_eq!(scene(3.0, vec![way(-1.0, 20.0, 10.0)]), moving);
    let late = scene(3.0, vec![way(-1.0, 20.0, 5.0)]);
    close(late[n - 1], saturate(12.0 + 3.0 - 20.0, floor), 1e-9);
}

#[test]
fn gradients_cannot_escape_an_already_colliding_plan() {
    let config = config();
    let rules = rules(&config);
    let collision_free = formula(&rules, "collision_free");
    let pull = |inputs: &RolloutInputs| -> f64 {
        gradient(
            &HOLD,
            |s| collision_free.robustness(s, Eval::Softmax(4.0)),
            inputs,
        )[..4]
            .iter()
            .map(|g| g.abs())
            .sum()
    };
    let colliding = Scenario::at(9.0).obstacle(18.0).inputs(&config);
    assert!(min(&rollout(&HOLD, &colliding, &config).column(col::CLEARANCE)) < 0.0);
    let near_miss = Scenario::at(9.0).obstacle(43.0).inputs(&config);
    assert!(pull(&near_miss) > 10.0 * pull(&colliding));
}

#[test]
fn gradients_flow_from_every_rule_to_the_parameters() {
    let config = config();
    let rules = rules(&config);
    let common = Scenario {
        route: curved_route(60.0, 1.2),
        actors: vec![(30.0, 1.0, 1.4)],
        lead_station_m: 45.0,
        published_length_m: Some(70.0),
        ..Scenario::at(7.0)
    };
    let scenarios = [
        Scenario {
            stop_station_m: 50.0,
            light_active: true,
            ..common.clone()
        },
        Scenario {
            light_active: false,
            ..common.clone()
        },
        Scenario {
            sign_station_m: 50.0,
            ..common.clone()
        },
        Scenario {
            crosswalk_station_m: 50.0,
            ..common.clone()
        },
        Scenario {
            speed0_mps: config.limits.default_speed_limit_mps - 0.2,
            ..common.clone()
        },
        Scenario {
            route_end_station_m: Some(30.0),
            ..common.clone()
        },
    ];
    let params: Params = [0.2, -0.1, 0.1, 0.0, 0.2, -0.1];
    let mut dead: Vec<&str> = rules.names();
    for scenario in &scenarios {
        let inputs = scenario.inputs(&config);
        for rule in rules.rules() {
            let g = gradient(
                &params,
                |s| rule.formula.robustness(s, Eval::Softmax(4.0)),
                &inputs,
            );
            if max_abs(&g) > 1e-9 {
                dead.retain(|n| *n != rule.name);
            }
        }
    }
    assert!(
        dead.is_empty(),
        "rules with no gradient to the plan in any scenario: {dead:?}"
    );
}

#[test]
fn a_vacuous_rule_contributes_no_gradient() {
    let config = config();
    let rules = rules(&config);
    let stop_on_red = formula(&rules, "stop_on_red");
    let inputs = Scenario {
        light_active: false,
        ..Scenario::at(7.0)
    }
    .inputs(&config);
    let g = gradient(
        &HOLD,
        |s| stop_on_red.robustness(s, Eval::Softmax(4.0)),
        &inputs,
    );
    assert!(max_abs(&g) < 1e-9);
}

#[test]
fn rollout_is_deterministic() {
    let params: Params = [0.3, -0.2, 0.1, 0.4, 0.2, -0.3];
    assert_eq!(
        run(&params, &Scenario::default()),
        run(&params, &Scenario::default())
    );
}

#[test]
fn the_dual_rollout_agrees_with_the_float_one() {
    // The Rust counterpart of `test_vmap_matches_a_python_loop`: the search
    // scores with `f64` and refines with `Dual`, which must be one model.
    let config = config();
    let inputs = Scenario::at(6.0).obstacle(30.0).inputs(&config);
    let params: Params = [0.3, -0.2, 0.1, 0.4, 0.2, -0.3];
    let dual: [Dual<N_PARAMS>; N_PARAMS] = std::array::from_fn(|i| Dual::var(params[i], i));
    assert_eq!(
        rollout(&dual, &inputs, &config).values(),
        rollout(&params, &inputs, &config)
    );
}

#[test]
fn the_route_table_covers_any_plan_the_optimizer_can_produce() {
    let config = config();
    let inputs = Scenario::at(config.limits.default_speed_limit_mps).inputs(&config);
    let signal = rollout(
        &constant_accel(config.limits.max_accel_mps2 * 0.999, 0.0),
        &inputs,
        &config,
    );
    // From its speeds: `progress_slack` reads no further than the target
    // speed allows.
    let dt = config.horizon.step_s;
    let mut before = inputs.speed0_mps;
    let travelled: f64 = signal
        .column(col::SPEED)
        .iter()
        .map(|speed| {
            let step = 0.5 * (before + speed) * dt;
            before = *speed;
            step
        })
        .sum();
    let table_length = (inputs.route_xy.len() - 1) as f64 * inputs.route_ds;
    assert!(inputs.station0_m + travelled < table_length);
}

#[test]
fn a_batch_of_random_parameters_never_produces_nans() {
    let config = config();
    let rules = rules(&config);
    let inputs = Scenario {
        lead_station_m: 25.0,
        stop_station_m: 30.0,
        light_active: true,
        ..Scenario::at(6.0).obstacle(20.0)
    }
    .inputs(&config);
    let mut state = 0u64;
    for _ in 0..64 {
        let params: Params = std::array::from_fn(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 6.0 - 3.0
        });
        let g = gradient(&params, |s| rules.objective(s, Eval::Softmax(2.0)), &inputs);
        assert!(g.iter().all(|x| x.is_finite()));
        assert!(rules
            .objective(&rollout(&params, &inputs, &config), Eval::Exact)
            .is_finite());
    }
}

#[test]
fn the_stopping_distance_is_one_formula_for_floats_and_duals() {
    let config = config();
    for speed in [0.0, 3.0, 8.0, 15.0] {
        let d: Dual<1> = config.limits.stopping_distance(Dual::var(speed, 0));
        assert_eq!(d.v, config.limits.stopping_distance(speed));
        assert_eq!(
            config.limits.stopping_distance(speed),
            config.limits.stopping_distance_m(speed)
        );
    }
}

// -- road users coming up from behind -------------------------------------

/// A disc 1.8 m to the left of the rig, level with it, held there: closer
/// than `collision_free` allows.
fn beside_the_ego(offset0_m: Option<f64>, following: bool) -> RolloutInputs {
    let scenario = Scenario {
        actors: vec![(1.0, 1.8, 0.6)],
        offset0_m,
        ..Scenario::default()
    };
    let mut inputs = scenario.inputs(&config());
    if following {
        inputs.actor_role = vec![ActorRole::Follower];
    }
    inputs
}

fn least_clearance(params: &Params, inputs: &RolloutInputs) -> f64 {
    min(&rollout(params, inputs, &config()).column(col::CLEARANCE))
}

#[test]
fn a_road_user_coming_up_from_behind_keeps_its_own_gap() {
    let cap = config().limits.saturation_m;
    assert!(least_clearance(&HOLD, &beside_the_ego(None, false)) < 0.0);
    let inputs = beside_the_ego(None, true);
    let signal = rollout(&HOLD, &inputs, &config());
    for column in [col::CLEARANCE, col::OBSTRUCTION] {
        assert!((min(&signal.column(column)) - saturate(cap, cap)).abs() < 1e-9);
    }
}

#[test]
fn moving_across_into_a_followers_path_is_the_egos_doing() {
    // A disc keeping pace with the plan, 2.8 m to the left of where the
    // ego starts, which is a metre off the centreline: right of it, the
    // plan comes back towards the disc; left of it, away.
    let config = config();
    let dt = config.horizon.step_s;
    let clearance = |offset0: f64| {
        let mut inputs = beside_the_ego(Some(offset0), true);
        for (t, row) in inputs.actor_centres.iter_mut().enumerate() {
            row[0] = [1.0 + 6.0 * (t + 1) as f64 * dt, offset0 + 2.8];
        }
        least_clearance(&HOLD, &inputs)
    };
    assert!(clearance(-1.0) < 0.0);
    assert!(clearance(1.0) > 0.0);
}

#[test]
fn turning_through_a_junction_the_ego_yields_to_what_comes_up_beside_it() {
    let turn = Some((-10.0, 1000.0));
    let mut inputs = beside_the_ego(None, true);
    inputs.turning_m = turn;
    assert!(least_clearance(&HOLD, &inputs) < 0.0);
    // Not turning: still the follower's gap.
    inputs.turning_m = None;
    assert!(least_clearance(&HOLD, &inputs) > 0.0);
    // Nor one following right behind: it follows the ego through the turn.
    let mut inputs = Scenario {
        actors: vec![(-4.0, 0.0, 0.6)],
        ..Scenario::default()
    }
    .inputs(&config());
    inputs.actor_role = vec![ActorRole::Follower];
    inputs.turning_m = turn;
    assert!(least_clearance(&HOLD, &inputs) > 0.0);
}

#[test]
fn a_follower_counts_once_it_is_clear_ahead() {
    // Level with the rig and 4 m/s faster than the plan, 1.8 m to the
    // left: by the horizon's end it is well ahead.
    let config = config();
    let mut inputs = beside_the_ego(None, true);
    let dt = config.horizon.step_s;
    for (t, row) in inputs.actor_centres.iter_mut().enumerate() {
        row[0][0] = 1.0 + 10.0 * (t + 1) as f64 * dt;
    }
    let free = least_clearance(&HOLD, &inputs);
    assert!(free > 0.0 && free < config.limits.saturation_m - 1.0);
}

#[test]
fn the_emergency_envelope_brakes_beyond_comfort_within_a_step() {
    let config = config();
    let limits = &config.limits;
    let inputs = Scenario::at(10.0).inputs(&config);
    let emergency = Envelope::Emergency.bounds(&config);
    assert_eq!(emergency.lowest, -limits.emergency_decel_mps2);
    assert_eq!(emergency.highest, limits.plan_accel_envelope().1);
    let stop = knot_params([emergency.lowest; 4], &emergency, 0.0);
    let accel = rollout::rollout(&stop, &inputs, &config, &emergency).column(col::ACCEL);
    assert!(
        (accel[0] + limits.emergency_decel_mps2).abs() < 1e-9,
        "{accel:?}"
    );
    assert!(accel
        .iter()
        .all(|a| (*a + limits.emergency_decel_mps2).abs() < 1e-9));
    // The same parameters in the comfort envelope stay inside it.
    let comfortable = rollout(&stop, &inputs, &config).column(col::ACCEL);
    assert!(comfortable
        .iter()
        .all(|a| *a >= limits.plan_accel_envelope().0 - 1e-12));
    // The comfort envelope is the plain one, knot for knot.
    let comfort = Envelope::Comfort.bounds(&config);
    assert_eq!(comfort.times, knot_times_s(&config.horizon));
    assert_eq!(comfort.steps, [knot_step_limit(limits, &config.horizon); 4]);
    // Past the first step, the emergency profile keeps the jerk limit.
    let params: Params = [-3.0, 3.0, 3.0, -3.0, 0.0, 0.0];
    let jerk = rollout::rollout(&params, &inputs, &config, &emergency).column(col::JERK);
    assert!(jerk[1..]
        .iter()
        .all(|j| j.abs() <= limits.max_jerk_mps3 + 1e-9));
}

/// A hard zone seen late -- at 10.7 m/s, 30 m short of a turn capped at
/// 2.778 m/s, where braking at `pace_decel_mps2` no longer reaches its speed
/// at its start -- is kept by a plan that ramps its braking in at the jerk
/// limit and holds it at what meeting the zone there then needs
/// (`braking_need_mps2`). Braking at `(v^2 - v_zone^2) / (2 * distance)`,
/// what meeting it would need with no ramp, is still over the zone's speed
/// where it starts, and braking at the comfortable deceleration is further
/// over: neither is let off (`zone_headroom` reads below zero).
#[test]
fn a_zone_seen_late_is_kept_by_braking_as_hard_as_it_needs() {
    let mut cfg = config();
    // A plan may brake at up to 1.96 m/s².
    cfg.limits.max_decel_mps2 = 1.96 + cfg.limits.accel_tracking_error_mps2.unwrap();
    cfg.turning.speed_mps = Some(2.778);
    let tolerance = cfg.limits.speed_tolerance_mps;
    let v = 10.7;
    let mut inputs = Scenario::at(v).inputs(&cfg);
    let from = inputs.station0_m + 30.0;
    let zone = turn_zone(&cfg, Some((from, from + 20.0))).unwrap();
    inputs.speed_zones = vec![zone];
    inputs.speed_reference_mps = speed_reference(&inputs, &cfg);
    let held = zone.limit_m(zone.from_m, tolerance);
    let unramped = (v * v - held * held) / (2.0 * 30.0);
    assert!(unramped > cfg.limits.pace_decel_mps2, "{unramped}");
    let need = braking_need_mps2(&inputs, &cfg);
    assert!(need > unramped, "{need} {unramped}");
    assert!(need < -cfg.limits.plan_accel_envelope().0, "{need}");
    // Every knot as far down as the jerk limit takes it (`tanh(-10)`, short
    // of -1 by 4e-9), the profile held at the braking given.
    let headroom = |brake: f64| {
        let mut inputs = inputs.clone();
        inputs.braking_need_mps2 = Some(brake);
        min(
            &rollout(&[-10.0, -10.0, -10.0, -10.0, 0.0, 0.0], &inputs, &cfg)
                .column(col::ZONE_HEADROOM),
        )
    };
    assert!(headroom(need) > -1e-6, "{}", headroom(need));
    assert!(headroom(unramped) < -1e-3, "{}", headroom(unramped));
    assert!(headroom(cfg.limits.pace_decel_mps2) < -0.1);
}

/// A road user standing beside the ego's path, its box 1.2 m clear of the
/// ego's side: `collision_free` keeps the clearance from it, and, its kind
/// given lateral bounds, the RSS lateral safe distance on top -- each side
/// accelerating towards the other at its bound for `rss_response_s`, then
/// braking out: `a rho^2` for each at rest; or, bounded by a lateral speed
/// alone, coming on at it. Ahead of the ego, out of the
/// boxes' overlap along its heading, the safe distance is not asked for.
#[test]
fn a_road_user_beside_is_kept_the_rss_lateral_distance_from() {
    use stl_driver_core::perception::ActorSlice;
    let mut config = config();
    let scenario = Scenario::at(0.0);
    let half_width = config.limits.ego_width_m / 2.0;
    use stl_driver_core::road_users::Lateral;
    let beside = |x: f64, config: &StlDriverConfig, bounds: Option<Lateral>| {
        let mut inputs = Scenario {
            actors: vec![(x, half_width + 1.2 + 0.5, 0.5)],
            ..scenario.clone()
        }
        .inputs(config);
        let n = config.horizon.n_steps;
        inputs.actor_headings = vec![vec![[1.0, 0.0]]; n];
        inputs.actor_slices = vec![ActorSlice {
            ahead_m: 0.0,
            half_length_m: 2.0,
            half_width_m: 0.5,
            lateral_bounds: bounds,
        }];
        rollout(&HOLD, &inputs, config).get(0, col::CLEARANCE)
    };
    let x = config.limits.ego_rear_axle_to_centre_m;
    let plain = beside(x, &config, None);
    assert!(
        (plain - (1.2 - config.limits.clearance_m())).abs() < 1e-5,
        "{plain}"
    );
    config.road_users.vehicle_lateral_accel_max_mps2 = Some(1.0);
    config.road_users.vehicle_lateral_decel_mps2 = Some(1.0);
    let by_accel = Lateral {
        accel_max_mps2: Some(1.0),
        decel_mps2: Some(1.0),
        ..Lateral::default()
    };
    let rho = config.limits.rss_response();
    let ego = config.limits.max_lat_accel_mps2 * rho * rho;
    let actor = 1.0 * rho * rho;
    let kept = beside(x, &config, Some(by_accel));
    assert!(
        (kept - (plain - ego - actor)).abs() < 1e-4,
        "{kept} vs {plain}"
    );
    // Well ahead, no longer beside: the clearance alone.
    let ahead = beside(x + 30.0, &config, Some(by_accel));
    let ahead_plain = beside(x + 30.0, &config, None);
    assert!((ahead - ahead_plain).abs() < 1e-12);
    // A vehicle bounded by its lateral speed alone (R157's 1.8 m/s), with no
    // lateral braking given: it comes on at that speed through the response
    // and on for as long as the ego then takes to brake out the sideways
    // speed it may have reached by then -- `a rho / a`, `rho` again.
    let by_speed = Lateral {
        speed_max_mps: Some(1.8),
        ..Lateral::default()
    };
    let kept = beside(x, &config, Some(by_speed));
    assert!(
        (kept - (plain - ego - 1.8 * 2.0 * rho)).abs() < 1e-4,
        "{kept} vs {plain}"
    );
}

/// With the ego's heading given (`offset_slope0`), a plan's path sets out
/// along it whatever offsets the plan asks for -- from rest as under way --
/// and the plan's heading does not step where it sets out: its first
/// row's heading is the ego's to within the turn its first metres of
/// path make. Without it the path sets out at whatever slope its first
/// control point gives.
#[test]
fn a_path_sets_out_along_the_egos_heading() {
    let config = config();
    for (speed, tolerance) in [(0.0, 1e-12), (0.5, 1e-3), (6.0, 5e-3)] {
        let mut inputs = Scenario::at(speed).inputs(&config);
        let slope0 = 0.05;
        inputs.offset_slope0 = Some(slope0);
        for lateral in [[1.0, -1.0], [-1.5, 0.5], [0.0, 0.0]] {
            let mut params = constant_accel(if speed == 0.0 { 0.0 } else { 0.5 }, 0.0);
            params[4] = lateral[0];
            params[5] = lateral[1];
            let (positions, _) = plan_xy(&params, &inputs, &config);
            let state = rollout::kinematics(
                &params,
                &inputs,
                &config,
                &Envelope::Comfort.bounds(&config),
            );
            // The slope where the path sets out, from its first two rows.
            let ds = state.station[0] - inputs.station0_m;
            let near = state.offset_s[0] - (state.offset_ss[0] * ds);
            assert!(
                (near - slope0).abs() <= tolerance,
                "{speed} {lateral:?}: {near}"
            );
            assert!(positions[0][0] >= 0.0);
        }
    }
    // Free, the path sets out askew of the ego.
    let inputs = Scenario::at(0.5).inputs(&config);
    let mut params = constant_accel(0.5, 0.0);
    params[4] = 1.0;
    params[5] = -1.0;
    let state = rollout::kinematics(
        &params,
        &inputs,
        &config,
        &Envelope::Comfort.bounds(&config),
    );
    assert!(state.offset_s[0].abs() > 0.05, "{}", state.offset_s[0]);
}

/// With the ego's heading given, a plan's path changes its curvature no
/// faster than the ego's wheels turn as the plan drives it (`steering`) --
/// whatever offsets the plan asks for, from rest as under way: between
/// any two rows by no more than the rate over the row's time (the rising
/// one while `|k|` grows, the falling one while it shrinks, at the share
/// of the lock the wheels have at the faster row's speed); and it sets out
/// bending within a row's worth of the rate of the curvature the ego is
/// steering (`offset_curve0`).
#[test]
fn a_path_changes_its_curvature_no_faster_than_the_wheels_turn() {
    let config = config();
    let plant = config.steering.plant().unwrap();
    let dt = config.horizon.step_s;
    let bounds = Envelope::Comfort.bounds(&config);
    for speed in [0.0, 2.0, 6.0, 11.0] {
        for curve0 in [0.0, 0.05, -0.1] {
            let mut inputs = Scenario::at(speed).inputs(&config);
            inputs.offset_slope0 = Some(0.02);
            inputs.offset_curve0 = curve0;
            for lateral in [[3.0, -3.0], [-1.5, 0.5], [0.0, 2.0], [0.0, 0.0]] {
                let mut params = constant_accel(if speed == 0.0 { 1.0 } else { 0.0 }, 0.0);
                params[4] = lateral[0];
                params[5] = lateral[1];
                let state = rollout::kinematics(&params, &inputs, &config, &bounds);
                let what = format!("{speed} m/s, {curve0} /m, {lateral:?}");
                let first = state.offset_ss[0];
                let fall = plant.curvature_rate_at(0.0, false);
                assert!(
                    (first - curve0).abs() <= 2.0 * fall * dt + 1e-9,
                    "{what}: sets out at {first}"
                );
                for (i, w) in state.offset_ss.windows(2).enumerate() {
                    let faster = state.speed[i].max(state.speed[i + 1]);
                    let shrinking = w[0] * w[1] >= 0.0 && w[1].abs() < w[0].abs();
                    let rate = plant.curvature_rate_at(faster, !shrinking);
                    assert!(
                        (w[1] - w[0]).abs() <= rate * dt + 1e-9,
                        "{what}: row {i}: {} to {}",
                        w[0],
                        w[1]
                    );
                }
            }
        }
    }
}

/// The span a path settles over is the shortest that keeps the rate, and
/// no shorter than the speed asks for: at rest, the plan going nowhere, it
/// is that; a sharper move, or a faster plan, lengthens it.
#[test]
fn the_span_is_the_shortest_that_keeps_the_curvature_rate() {
    use stl_driver_core::rollout::{rate_bounded_span_m, SetOut};
    let plant = common::made_up_steering().plant().unwrap();
    let shape = SetOut {
        d0: 0.0,
        slope0: 0.0,
        curve0: 0.0,
    };
    let still = [(0.0, 0.0), (0.0, 0.0)];
    assert_eq!(
        rate_bounded_span_m(8.0, &shape, [2.0, 2.0], &still, &plant),
        8.0
    );
    let profile =
        |v: f64| -> Vec<(f64, f64)> { (0..=40).map(|i| (v * 0.1 * i as f64, v)).collect() };
    let gentle = rate_bounded_span_m(8.0, &shape, [0.5, 0.5], &profile(4.0), &plant);
    let sharp = rate_bounded_span_m(8.0, &shape, [2.0, 2.0], &profile(4.0), &plant);
    let fast = rate_bounded_span_m(8.0, &shape, [2.0, 2.0], &profile(8.0), &plant);
    assert!(
        gentle >= 8.0 && sharp > gentle && fast > sharp,
        "{gentle} {sharp} {fast}"
    );
    // Wheels with less lock at speed bend the path slower: a longer span.
    let mut weaker = plant.clone();
    weaker.curve = vec![[0.0, 1.0], [10.0, 0.5]];
    let weak = rate_bounded_span_m(8.0, &shape, [2.0, 2.0], &profile(8.0), &weaker);
    assert!(weak > fast, "{weak} {fast}");
    // A straight run, nothing to bend: the speed's span.
    assert_eq!(
        rate_bounded_span_m(8.0, &shape, [0.0, 0.0], &profile(8.0), &plant),
        8.0
    );
}

/// NTFTL-0-1 #1 on a made-up bus (turning no tighter than 8.0 m): at
/// 2 m/s, 1.7 m off a straight route, heading along it, the plan settling
/// back onto the route. Over the speed's 8 m span the sextic's curvature
/// peaks at 8.13 x 1.7 / 64 = 0.22 /m, near twice what the bus may turn
/// (the campaign's plans turned at 20 deg/m on a straight, and its box
/// swung over 1 m outside the plan's); its span is lengthened until the
/// path, the route's curvature with the offset's, keeps within the bound
/// at every row.
#[test]
fn a_path_turns_no_tighter_than_the_ego_may() {
    let mut config = config();
    config.limits.max_curvature_per_m = Some(1.0 / 8.0);
    let bounds = Envelope::Comfort.bounds(&config);
    for (speed, d0) in [(2.0, 1.7), (2.0, -1.7), (6.0, 3.0), (0.0, 1.0)] {
        let mut inputs = Scenario {
            offset0_m: Some(d0),
            ..Scenario::at(speed)
        }
        .inputs(&config);
        inputs.offset_slope0 = Some(0.0);
        let mut params = constant_accel(if speed == 0.0 { 1.0 } else { 0.0 }, 0.0);
        params[4] = 0.0;
        params[5] = 0.0;
        let state = rollout::kinematics(&params, &inputs, &config, &bounds);
        for (i, k) in state.offset_ss.iter().enumerate() {
            let bound = config.max_curvature_at(state.speed[i]);
            assert!(
                k.abs() <= bound + 1e-9,
                "{speed} m/s, {d0} m: row {i}: {k} past {bound}"
            );
        }
        // Still settling back, not standing off.
        if speed > 0.0 {
            assert!(state.offset.last().unwrap().abs() < d0.abs());
        }
    }
}

/// A shift held the same all along keeps the shifted route turnable: inside
/// a bend of 6 m radius, for an ego turning no tighter than 5 m, no further
/// than (1 - 5/6) x 6 = 1 m (the table's sampled curvature, 0.95 m);
/// outside it, and on a straight, without bound.
#[test]
fn a_held_shift_is_no_further_inside_a_bend_than_keeps_it_turnable() {
    use stl_driver_core::frenet::{turnable_room, turnable_shift, RouteTable};
    let radius = 6.0;
    let mut route: Vec<[f64; 2]> = (0..20).map(|i| [i as f64 - 20.0, 0.0]).collect();
    route.extend((0..=40).map(|i| {
        let a = std::f64::consts::FRAC_PI_2 * i as f64 / 40.0;
        [radius * a.sin(), radius * (1.0 - a.cos())]
    }));
    route.extend((1..20).map(|i| [radius, radius + i as f64]));
    let table = RouteTable::build(&route, 0.5, 60.0, 0.0).unwrap();
    let (left, right) = turnable_shift(&table, 0.0, 1.0 / 5.0);
    assert!((left - 1.0).abs() < 0.1, "{left}");
    assert!(right.is_infinite());
    assert_eq!(
        turnable_room(&table, 5.0, 1.0 / 5.0),
        (f64::INFINITY, f64::INFINITY)
    );
    // Where the bend alone is tighter than the ego may turn, it is the
    // route's: no bound there.
    let middle = 20.0 + radius * std::f64::consts::FRAC_PI_4;
    assert_eq!(turnable_room(&table, middle, 1.0 / 8.0).0, f64::INFINITY);
    assert!(turnable_room(&table, middle, 1.0 / 5.0).0 < 1.1);
}

/// Replanned while the ego has not yet followed (its offset and heading
/// where they were), a plan does not set out tighter than the last one's
/// curvature and the bound: it is not let ratchet past what the ego may
/// turn a row's turn of the wheels at a time. (Each plan set out at the last
/// one's curvature and a row's turn more, and a bus going round a parked car
/// at walking pace, lagging, was planned tighter and tighter, to well past
/// what it may turn, its box swinging over a metre outside the plan's.)
#[test]
fn replans_the_ego_lags_do_not_ratchet_past_the_bound() {
    let config = config();
    let bounds = Envelope::Comfort.bounds(&config);
    // Heading away from the offset asked, as a bus that has not yet
    // followed its plans round is.
    for (speed, lateral, slope) in [(1.2, 3.0f64, -0.3), (1.2, -3.0, 0.3), (0.8, 2.5, -0.4)] {
        let mut inputs = Scenario::at(speed).inputs(&config);
        inputs.offset_slope0 = Some(slope);
        let mut params = constant_accel(0.0, 0.0);
        params[4] = lateral;
        params[5] = lateral;
        for replan in 0..20 {
            let state = rollout::kinematics(&params, &inputs, &config, &bounds);
            for (i, k) in state.offset_ss.iter().enumerate() {
                let allowed = config.max_curvature_at(state.speed[i]);
                assert!(
                    !state.turnable || k.abs() <= allowed + 1e-6,
                    "{speed} m/s to {lateral} m, replan {replan}: row {i}: {k} past {allowed}"
                );
            }
            inputs.offset_curve0 = state.offset_ss[0];
        }
    }
}

/// The bound on a path's curvature is signed: where the offset curves
/// against the route's bend the two take from each other, and the bound
/// holds every curvature in its box. (Summed in size, a bus on a pass's
/// taper, heading off it and curving back, was read as turning half as
/// tight again as it may, at any span, and stood behind a pedestrian for
/// good.)
#[test]
fn the_path_curvature_bound_is_signed_and_holds_its_box() {
    use stl_driver_core::rollout::{path_curvature, path_curvature_reach};
    // A left bend, the offset curving right: they nearly cancel.
    let against = path_curvature_reach([0.1, 0.1], [1.0, 1.0], [-0.15, -0.15], [0.0, 0.0]);
    assert!((against - 0.05).abs() < 1e-12, "{against}");
    let with = path_curvature_reach([0.1, 0.1], [1.0, 1.0], [0.15, 0.15], [0.0, 0.0]);
    assert!((with - 0.25).abs() < 1e-12, "{with}");
    // Every point of a box is within the bound for it.
    let (k, q, d2, s) = ([-0.05, 0.08], [0.85, 1.1], [-0.3, 0.2], [0.0, 0.16]);
    let most = path_curvature_reach(k, q, d2, s);
    let n = 12;
    for i in 0..=n {
        for j in 0..=n {
            for l in 0..=n {
                for m in 0..=n {
                    let at = |r: [f64; 2], t: usize| r[0] + (r[1] - r[0]) * t as f64 / n as f64;
                    let kappa = path_curvature(at(k, i), at(q, j), at(d2, l), at(s, m).sqrt());
                    assert!(kappa.abs() <= most + 1e-12, "{kappa} past {most}");
                }
            }
        }
    }
}

/// From rest, heading off its way and steering back as tight as it may, a
/// plan sets out no tighter than its span needs: the longer the span, the
/// gentler the start. (Set out as over the shortest span
/// whatever span it settled in, the start was at the edge of what the ego
/// may turn and every span broke it at once: the ego stood for good.)
#[test]
fn a_plan_from_rest_heading_off_its_way_can_turn_back() {
    let config = config();
    let bounds = Envelope::Comfort.bounds(&config);
    // A route that wavers a little, as a shifted one does: its curvature
    // about +-0.03 /m.
    let wavering: Vec<[f64; 2]> = (0..400)
        .map(|i| {
            let x = i as f64 * 0.5 - 20.0;
            [x, 0.076 * (std::f64::consts::TAU * x / 10.0).sin()]
        })
        .collect();
    for (offset0, slope) in [(1.0, 0.33f64), (-1.0, -0.33), (0.5, 0.4)] {
        let mut inputs = Scenario {
            route: wavering.clone(),
            offset0_m: Some(offset0),
            ..Scenario::at(0.0)
        }
        .inputs(&config);
        inputs.offset_slope0 = Some(slope);
        // Steering back as tight as it may, as the last plan set out.
        inputs.offset_curve0 = -slope.signum() * config.max_curvature_at(0.0);
        let mut params = constant_accel(0.5, 0.0);
        params[4..].copy_from_slice(&rollout::offset_params(0.0, &bounds));
        let state = rollout::kinematics(&params, &inputs, &config, &bounds);
        assert!(state.turnable, "{offset0} m off, slope {slope}");
        // The offset's own curvature: within what the ego may turn and the
        // route's wavering it rides.
        for (i, kappa) in state.offset_ss.iter().enumerate() {
            let allowed = config.max_curvature_at(state.speed[i]) + 0.035;
            assert!(kappa.abs() <= allowed, "row {i}: {kappa} past {allowed}");
        }
    }
}

/// While a pass is under way ([`RolloutInputs::lane_room_m`]), `lane_keeping`
/// reads the offset against the road the pass was granted: past the lane's
/// half width but within that room it holds, with nothing to spare; past
/// the room it fails by the metres past it, as it fails past the half width
/// outside a pass. NBD-NEAR-1 #6 (Odaiba): a bus standing at the edge of
/// the band round its pass's shifted route, heading out of it, on road the
/// pass was given -- every plan that moved overshot the band, and
/// `lane_keeping` failing for it kept the bus standing behind the
/// pedestrian.
#[test]
fn lane_keeping_reads_a_pass_against_the_room_it_was_granted() {
    let config = config();
    let half = config.limits.lane_half_width_m;
    let rules = rules(&config);
    let lane = |inputs: &RolloutInputs| {
        rules
            .per_rule(&rollout(&HOLD, inputs, &config), Eval::Exact)
            .into_iter()
            .find(|(name, _)| name == "lane_keeping")
            .unwrap()
            .1
    };
    for side in [1.0, -1.0] {
        // At rest 0.5 m past the band's edge, on the one side or the other.
        let scenario = Scenario {
            offset0_m: Some(side * (half + 0.5)),
            ..Scenario::at(0.0)
        };
        let mut inputs = scenario.inputs(&config);
        let rows = inputs.route_xy.len();
        let outside = lane(&inputs);
        assert!((outside + 0.5).abs() < 1e-9, "no pass: {outside}");
        // The room on that side 1.0 m past the band's edge, the other's at it.
        let room = |far: f64| if side > 0.0 { [far, half] } else { [half, far] };
        inputs.lane_room_m = vec![room(half + 1.0); rows];
        let within = lane(&inputs);
        assert!(within.abs() < 1e-9, "within the room: {within}");
        // The room 0.2 m past the band's edge: 0.3 m past it.
        inputs.lane_room_m = vec![room(half + 0.2); rows];
        let past = lane(&inputs);
        assert!((past + 0.3).abs() < 1e-9, "past the room: {past}");
        // No narrower than the band where the room is.
        inputs.lane_room_m = vec![room(0.0); rows];
        let narrow = lane(&inputs);
        assert!((narrow - outside).abs() < 1e-9, "a narrow room: {narrow}");
    }
}

#[test]
fn a_plan_at_walking_pace_turns_where_its_route_bends_not_at_once() {
    // A route bent by 9 deg at one waypoint, as one shifted round a vehicle
    // is at each of its waypoints. The route table joins its samples with
    // straight lines, so the path has the corner; read off chords a few
    // centimetres long, the plan's heading turned by half the corner within
    // one of them (4.5 deg in 6 cm, at walking pace). It turns as the path
    // does: as the table's tangent, which spreads the bend over the samples
    // about the corner.
    let config = config();
    let bend = 9f64.to_radians();
    let mut route: Vec<[f64; 2]> = (0..=2).map(|i| [-3.0 + 2.0 * i as f64, 0.0]).collect();
    route.extend((1..=20).map(|i| {
        [
            1.0 + 2.0 * i as f64 * bend.cos(),
            2.0 * i as f64 * bend.sin(),
        ]
    }));
    let inputs = Scenario {
        route,
        ..Scenario::at(0.6)
    }
    .inputs(&config);
    let (positions, headings) = plan_xy_paced(&constant_accel(0.0, 0.0), &inputs, &config);
    assert!(
        positions.iter().any(|p| p[0] > 2.0),
        "the plan passes the corner"
    );
    let steepest = headings
        .windows(2)
        .map(|w| (w[1] - w[0]).abs().to_degrees())
        .fold(0.0, f64::max);
    assert!(steepest < 1.0, "{steepest} deg in one step");
    // And it still points the way the path runs.
    let n = positions.len();
    let last = (positions[n - 1][1] - positions[n - 11][1])
        .atan2(positions[n - 1][0] - positions[n - 11][0]);
    assert!((headings[n - 1] - last).abs() < 0.5f64.to_radians());
}

/// A straight of 6 m into a left bend of `radius_m`, sampled every metre
/// of the straight and 80 times along the bend (40 m of it, or 3 rad).
fn six_metres_into_a_bend(radius_m: f64) -> Vec<[f64; 2]> {
    let sweep = (40.0 / radius_m).min(3.0);
    let mut route: Vec<[f64; 2]> = (0..6).map(|i| [i as f64, 0.0]).collect();
    route.extend((0..80).map(|i| {
        let a = sweep * i as f64 / 79.0;
        [6.0 + radius_m * a.sin(), radius_m * (1.0 - a.cos())]
    }));
    route
}

/// How a path held `offset_m` to the left of [`six_metres_into_a_bend`]
/// is walked while the plan brakes at the envelope's lowest from `speed0`,
/// stepped and paced: the speed between consecutive points, the first step
/// that does not move, the hardest single-step and 1 s mean deceleration.
struct Braking {
    speeds: Vec<f64>,
    stop: Option<usize>,
    worst_step: f64,
    worst_mean: f64,
}

fn brake_along_a_bend(radius_m: f64, offset_m: f64, speed0: f64) -> (Braking, Braking, f64) {
    let config = config();
    let dt = config.horizon.step_s;
    let bounds = Envelope::Comfort.bounds(&config);
    let inputs = Scenario {
        route: six_metres_into_a_bend(radius_m),
        offset0_m: Some(offset_m),
        accel0_mps2: bounds.lowest,
        ..Scenario::at(speed0)
    }
    .inputs(&config);
    let mut params = constant_accel(bounds.lowest, bounds.lowest);
    params[4..].copy_from_slice(&rollout::offset_params(offset_m, &bounds));
    // The plan itself comes to rest within the horizon.
    let speed = rollout(&params, &inputs, &config).column(col::SPEED);
    assert!(speed.last().is_some_and(|v| *v == 0.0), "{speed:?}");
    let span = (1.0 / dt).round() as usize;
    let walk = |positions: &[[f64; 2]]| {
        let (speeds, accels) = path_speeds([0.0, offset_m], positions, dt);
        Braking {
            stop: speeds.iter().position(|v| *v < 1e-6),
            worst_step: accels.iter().copied().fold(f64::MAX, f64::min),
            worst_mean: accels
                .windows(span)
                .map(|w| w.iter().sum::<f64>() / span as f64)
                .fold(f64::MAX, f64::min),
            speeds,
        }
    };
    (
        walk(&plan_xy(&params, &inputs, &config).0),
        walk(&plan_xy_paced(&params, &inputs, &config).0),
        bounds.lowest,
    )
}

#[test]
fn a_path_inside_a_bend_is_paced_to_stop_where_the_plan_does() {
    // Braking at the envelope into a bend at an inside offset, the path is
    // shorter than the route. Paced by the route's lengths it ran out rows
    // before the plan's stop and stopped in one step (#3936): at a 20 m
    // radius and 0.5 m inside, at row 23 for 26, -9.4 m/s² in a step and
    // -4.7 over a second. Paced by the path's share of the route, it stops
    // on the plan's row, braking no harder than the stepped path, and over
    // a second no harder than the envelope.
    for (radius, offset, speed0) in [(20.0, 0.5, 10.0), (15.0, 1.0, 10.0), (10.0, 0.5, 10.0)] {
        let (stepped, paced, lowest) = brake_along_a_bend(radius, offset, speed0);
        let case = format!("r = {radius} m, d = {offset} m");
        assert!(stepped.stop.is_some(), "{case}");
        assert_eq!(paced.stop, stepped.stop, "{case}");
        assert!(
            paced.worst_step >= stepped.worst_step && paced.worst_step > lowest - 0.2,
            "{case}: {} against {}",
            paced.worst_step,
            stepped.worst_step
        );
        assert!(
            paced.worst_mean >= lowest - 0.01,
            "{case}: {}",
            paced.worst_mean
        );
    }
}

#[test]
fn a_path_inside_a_bend_slows_to_its_stop_as_the_plan_does() {
    // 2 m inside a 10 m bend from 9 m/s: paced by the route's lengths the
    // last steps read 1.94, 0.90, 0, the plan's 1.94, 1.55, 1.16, 0.77,
    // 0.38. Scaled to the path, its speed falls by the plan's steps to the
    // plan's stop.
    let (stepped, paced, lowest) = brake_along_a_bend(10.0, 2.0, 9.0);
    let stop = paced.stop.expect("a stop");
    assert_eq!(Some(stop), stepped.stop);
    let tail = &paced.speeds[stop - 6..stop];
    for w in tail.windows(2) {
        let step = (w[1] - w[0]) / 0.1;
        assert!(step < 0.0 && step > lowest - 0.1, "{tail:?}");
    }
    assert!(paced.worst_mean >= lowest - 0.01, "{}", paced.worst_mean);
}

#[test]
fn a_path_outside_a_bend_brakes_as_it_was_paced() {
    // Outside the bend the path is longer than its route: paced by the
    // route's lengths as before, to the plan's stop at the plan's pace.
    for (radius, offset) in [(12.0, -2.0), (20.0, -1.0)] {
        let (stepped, paced, lowest) = brake_along_a_bend(radius, offset, 10.0);
        assert_eq!(paced.stop, stepped.stop);
        assert!(paced.worst_mean >= lowest - 0.05, "{}", paced.worst_mean);
        assert!(paced.worst_step >= stepped.worst_step);
    }
}

/// `makes_progress` pays for no distance past what the target speed allows
/// (#3631): from the target, a plan speeding up reads no more progress than
/// one holding it; from above a lower limit, a plan staying fast reads no
/// more than one slowing down to it more gently than the speed reference
/// does. A plan falling short still reads short.
#[test]
fn progress_is_paid_for_no_further_than_the_target_speed_allows() {
    let cfg = config();
    let progress = |params: &Params, inputs: &RolloutInputs| {
        *rollout(params, inputs, &cfg)
            .column(col::PROGRESS_SLACK)
            .last()
            .unwrap()
    };
    let duration = cfg.horizon.duration_s();

    // At the target, and no reference: the target's distance.
    let mut at_target = Scenario::at(4.0).inputs(&cfg);
    at_target.speed_limit_mps = 4.0;
    at_target.progress_target_m = cfg.paced_progress_target_m(4.0, 4.0);
    let ceiling = rollout::progress_ceiling_m(&at_target, &cfg);
    assert!((ceiling - 4.0 * duration).abs() < 1e-9, "{ceiling}");
    let held = progress(&HOLD, &at_target);
    let faster = progress(&constant_accel(1.0, 0.0), &at_target);
    let slower = progress(&constant_accel(-0.5, 0.0), &at_target);
    assert!(held > 0.0, "{held}");
    assert!((faster - held).abs() < 1e-3, "{faster} vs {held}");
    assert!(slower < held - 0.5, "{slower} vs {held}");

    // From 12 m/s above a limit of 2: the reference's slow-down.
    let mut above = Scenario::at(12.0).inputs(&cfg);
    above.speed_limit_mps = 2.0;
    above.progress_target_m = cfg.paced_progress_target_m(2.0, 12.0);
    above.speed_reference_mps = speed_reference(&above, &cfg);
    let ceiling = rollout::progress_ceiling_m(&above, &cfg);
    assert!(ceiling > 2.0 * duration + 1.0, "{ceiling}");
    let stays = progress(&HOLD, &above);
    let eases = progress(&constant_accel(-0.5, 0.0), &above);
    assert!((stays - eases).abs() < 1e-3, "{stays} vs {eases}");
    let surplus = ceiling - above.progress_target_m;
    assert!((stays - saturate(surplus, cfg.limits.saturation_m)).abs() < 1e-6);
}

/// A config asking for `headway_s` of time headway.
fn with_time_headway(headway_s: f64) -> StlDriverConfig {
    let mut config = config();
    config.limits.time_headway_s = Some(headway_s);
    config
}

/// The scenario's inputs with its lead moving on at its speed over the
/// horizon, rear and centre.
fn moving_lead(scenario: &Scenario, config: &StlDriverConfig) -> RolloutInputs {
    let mut inputs = scenario.inputs(config);
    let dt = config.horizon.step_s;
    for t in 0..config.horizon.n_steps {
        let moved = scenario.lead_speed_mps * (t + 1) as f64 * dt;
        inputs.lead_station_m[t] = scenario.lead_station_m + moved;
        inputs.lead_centre_station_m[t] = scenario.lead_centre_station_m() + moved;
    }
    inputs
}

#[test]
fn no_time_headway_is_asked_for_without_a_requirement_or_a_lead() {
    let cap = config().limits.saturation_m;
    let followed = Scenario {
        lead_station_m: 12.0,
        lead_speed_mps: 6.0,
        ..Scenario::at(8.0)
    };
    let free = rollout(&HOLD, &followed.inputs(&config()), &config());
    assert!(free
        .column(col::TIME_HEADWAY_SLACK)
        .iter()
        .all(|s| *s == cap));
    assert!(!rules(&config()).names().contains(&"time_headway"));
    let config = with_time_headway(2.0);
    let alone = rollout(&HOLD, &Scenario::at(8.0).inputs(&config), &config);
    assert!(alone
        .column(col::TIME_HEADWAY_SLACK)
        .iter()
        .all(|s| *s == cap));
    let rule = build_rules(&config)
        .unwrap()
        .into_iter()
        .find(|r| r.name == "time_headway")
        .expect("a time_headway rule");
    assert!(!rule.hard);
    assert!(rule.priority > 0);
}

/// In reach, the column is the centre-to-centre gap along the route less
/// the headway times the planned speed.
#[test]
fn a_time_headway_in_reach_is_the_centre_gap_less_the_headway() {
    let config = with_time_headway(1.5);
    let scenario = Scenario {
        lead_station_m: 40.0,
        lead_speed_mps: 8.0,
        ..Scenario::at(8.0)
    };
    let signal = rollout(&HOLD, &moving_lead(&scenario, &config), &config);
    let centre_gap = scenario.lead_centre_station_m() - config.limits.ego_rear_axle_to_centre_m;
    let expected = saturate(centre_gap - 1.5 * 8.0, config.limits.saturation_m);
    for slack in signal.column(col::TIME_HEADWAY_SLACK) {
        assert!((slack - expected).abs() < 1e-6, "{slack} for {expected}");
    }
}

/// Short of the headway after a cut-in -- 0.9 s at 11 m/s behind a lead
/// at 10 -- no plan has it at once. The plan braking as hard as the comfort
/// envelope allows, ramped in at the jerk bound as the search's seeds are,
/// keeps the rule; one braking at `pace_decel_mps2` breaks
/// it, and holding the speed breaks it more, the longer it holds.
#[test]
fn short_of_a_time_headway_braking_at_the_envelope_keeps_it() {
    let config = with_time_headway(1.5);
    let speed = 11.0;
    let centre = config.limits.ego_rear_axle_to_centre_m;
    let scenario = Scenario {
        // The lead's centre 0.9 s ahead of the ego's.
        lead_station_m: centre + 0.9 * speed - 2.25,
        lead_speed_mps: 10.0,
        ..Scenario::at(speed)
    };
    let inputs = moving_lead(&scenario, &config);
    let rules = RuleSet::new(build_rules(&config).unwrap(), &DRIVING_COLUMNS).unwrap();
    let robustness = |params: &Params| {
        let signal = rollout(params, &inputs, &config);
        let per_rule = rules.per_rule(&signal, Eval::Exact);
        let (_, r) = per_rule.iter().find(|(n, _)| n == "time_headway").unwrap();
        (*r, signal.column(col::TIME_HEADWAY_SLACK))
    };
    // Every knot a whole step down from the last: ramped in at the jerk
    // bound, clamped at the envelope's floor (`Optimizer::headway_params`).
    let mut hardest = HOLD;
    hardest[..4].fill((-rollout::MAX_PARAM_FRACTION).atanh());
    let (braking, _) = robustness(&hardest);
    assert!(
        braking > -1e-9,
        "braking at the envelope broke it: {braking}"
    );
    let (paced, _) = robustness(&constant_accel(-config.limits.pace_decel_mps2, 0.0));
    assert!(paced < -0.1, "braking at the pace kept it: {paced}");
    let (holding, slack) = robustness(&HOLD);
    assert!(holding < paced, "holding the speed: {holding}");
    assert!(slack.last().unwrap() < &slack[0]);
}

/// While the headway is out of reach, a comfortable plan may brake as hard
/// as the envelope allows (`braking_need_mps2`); in reach, the need is what
/// it was.
#[test]
fn a_time_headway_out_of_reach_lets_a_plan_brake_at_the_envelope() {
    let config = with_time_headway(1.5);
    let floor = -config.limits.plan_accel_envelope().0;
    let at = |ahead_s: f64| {
        let centre = config.limits.ego_rear_axle_to_centre_m;
        let scenario = Scenario {
            lead_station_m: centre + ahead_s * 11.0 - 2.25,
            lead_speed_mps: 11.0,
            ..Scenario::at(11.0)
        };
        let inputs = moving_lead(&scenario, &config);
        let mut free = config.clone();
        free.limits.time_headway_s = None;
        (
            braking_need_mps2(&inputs, &config),
            braking_need_mps2(&inputs, &free),
        )
    };
    let (short, _) = at(0.9);
    assert!(short >= floor, "{short} for {floor}");
    let (kept, free) = at(3.0);
    assert_eq!(kept, free);
    assert!(kept < floor);
}
