//! `tests/test_signalling.py`, `test_passing.py`, `test_fallback.py` and
//! `test_road.py`, ported: the turn indicators, passing a stopped vehicle,
//! the emergency plan and keeping an offset on the road -- through the
//! module functions and through whole policy steps.

mod common;

use common::scenario::{curved_route, straight_route};
use common::Strips;
use stl_driver_core::fallback::{emergency_brake_plan, hold_plan, PlanPoint};
use stl_driver_core::frenet::{distance_behind_start, shift_route, RouteTable};
use stl_driver_core::geometry::Pose;
use stl_driver_core::passing::{
    find_stopped_obstacle, is_parked, pass_back_m, pass_offsets, pass_shift, runs_the_route_way,
    taper_m, way_round_is_clear, LaneBeside, Obstacle, PassGeometry, PassSweep, Passing, Sight,
    VehicleBox, UNSEEN_HALF_LENGTH_M,
};
use stl_driver_core::perception::{standing_aside, Actor, LightObservation, LightState};
use stl_driver_core::policy::{route_lane_change, RouteLaneChange};
use stl_driver_core::road::{offsets_on_road, PrecomputedExtents, RoadMap};
use stl_driver_core::rules::build_signalling_rules;
use stl_driver_core::ruleset::{Rule, RuleSet};
use stl_driver_core::signalling::{
    choose_indicator, choose_indicator_in, indicator_command, scol, swing_ahead_deg,
    turn_start_ahead_m, Signalling, Situation, TurnIndicator, SIGNALLING_COLUMNS,
};
use stl_driver_core::stl::gt;
use stl_driver_core::turning::JunctionTurn;
use stl_driver_core::{Error, StepInput, StepOutput, StlDriver, StlDriverConfig};

type P2 = [f64; 2];

const TIME_NOW_US: i64 = 1_700_000_000_000_000;

/// The defaults these tests were written to, when `collision_free` kept a
/// fixed 0.6 m from every actor and a pass 0.6 m beside what it passed: a
/// requirement's gap of 0.6 m (`collision_margin_m`, `side_margin_m`) over
/// a vehicle that tracks its plan exactly. The geometry they check is the
/// same at any clearance; the numbers they quote are at that one.
fn config() -> StlDriverConfig {
    let mut config = common::ego_config();
    config.limits.collision_margin_m = 0.6;
    config.limits.ego_tracking_error_m = Some(0.0);
    config.passing.side_margin_m = 0.6;
    config
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}

fn with_z(route: &[P2]) -> Vec<[f64; 3]> {
    route.iter().map(|p| [p[0], p[1], 0.0]).collect()
}

/// A policy step as `test_policy.context` builds one: the ego at the local
/// origin, at `speed_mps`.
fn context(route: &[[f64; 3]], speed_mps: f64, time_now_us: i64) -> StepInput {
    StepInput {
        time_now_us,
        route: route.to_vec(),
        anchor: Some(Pose::identity()),
        speed_mps,
        accel_mps2: Some(0.0),
        actors: Vec::new(),
        traffic_light: None,
        speed_limit_mps: 0.0,
        velocity_limit_mps: None,
        lateral_offset_m: 0.0,
        road_extents: None,
        junction_ahead_m: None,
        junction_exit_m: None,
        junction_turn: None,
        stop_lines: Vec::new(),
        speed_limits: Vec::new(),
        crosswalks: Vec::new(),
        actor_lanes: Vec::new(),
        driving_side: None,
        actor_range_m: None,
        lane_change_offsets_m: Vec::new(),
        lane_changes_at: Vec::new(),
        lanes_beside: Vec::new(),
        lane_centres_m: Vec::new(),
    }
}

fn scalar(output: &StepOutput, name: &str) -> f64 {
    output.scalar(name).unwrap_or_else(|| panic!("no {name}"))
}

// -- signalling -------------------------------------------------------------------

/// A route along x that turns `angle_deg` (left positive) after
/// `straight_m` on an arc of `radius_m`, then runs on 60 m.
fn turn_route(straight_m: f64, angle_deg: f64, radius_m: f64, behind_m: f64) -> Vec<P2> {
    let mut points: Vec<P2> = Vec::new();
    let mut x = -behind_m;
    while x < straight_m {
        points.push([x, 0.0]);
        x += 1.0;
    }
    let sign = if angle_deg >= 0.0 { 1.0 } else { -1.0 };
    let sweep = angle_deg.abs().to_radians();
    let centre = [straight_m, sign * radius_m];
    for i in 0..30 {
        let a = sweep * i as f64 / 29.0;
        points.push([
            centre[0] + radius_m * a.sin(),
            centre[1] - sign * radius_m * a.cos(),
        ]);
    }
    let end = *points.last().unwrap();
    let heading = sign * sweep;
    for d in 1..60 {
        points.push([
            end[0] + d as f64 * heading.cos(),
            end[1] + d as f64 * heading.sin(),
        ]);
    }
    points
}

fn turn(straight_m: f64, angle_deg: f64) -> Vec<P2> {
    turn_route(straight_m, angle_deg, 10.0, 5.0)
}

fn choose(route: &[P2], lit: TurnIndicator) -> TurnIndicator {
    let config = config();
    let rules = RuleSet::new(
        build_signalling_rules(&config).unwrap(),
        &SIGNALLING_COLUMNS,
    )
    .unwrap();
    choose_indicator(&rules, route, lit, 0.0, None, &config.signalling).0
}

#[test]
fn a_straight_route_is_not_signalled() {
    assert_eq!(
        choose(&turn(200.0, 0.0), TurnIndicator::Disable),
        TurnIndicator::Disable
    );
}

#[test]
fn a_turn_30_m_ahead_is_signalled_towards_its_side() {
    assert_eq!(
        choose(&turn(30.0, 90.0), TurnIndicator::Disable),
        TurnIndicator::EnableLeft
    );
    assert_eq!(
        choose(&turn(30.0, -90.0), TurnIndicator::Disable),
        TurnIndicator::EnableRight
    );
}

#[test]
fn a_turn_far_ahead_is_not_signalled_yet() {
    assert_eq!(
        choose(&turn(80.0, -90.0), TurnIndicator::Disable),
        TurnIndicator::Disable
    );
}

#[test]
fn a_gentle_bend_is_not_signalled() {
    assert_eq!(
        choose(&turn_route(10.0, -25.0, 60.0, 5.0), TurnIndicator::Disable),
        TurnIndicator::Disable
    );
}

#[test]
fn a_lit_indicator_stays_lit_round_the_corner_and_goes_out_after() {
    let partway = turn_route(0.0, -25.0, 10.0, 0.0);
    assert_eq!(
        choose(&partway, TurnIndicator::EnableRight),
        TurnIndicator::EnableRight
    );
    assert_eq!(
        choose(&partway, TurnIndicator::Disable),
        TurnIndicator::Disable
    );
    assert_eq!(
        choose(&turn(200.0, 0.0), TurnIndicator::EnableRight),
        TurnIndicator::Disable
    );
}

#[test]
fn the_swing_is_measured_from_the_ego_and_held_past_the_route_end() {
    let signalling = config().signalling;
    let swing = swing_ahead_deg(&turn(5.0, 90.0)[..40], &signalling);
    assert_eq!(swing.len(), signalling.n_samples());
    close(swing[0], 0.0, 1e-6);
    let peak = swing.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    close(*swing.last().unwrap(), peak, 1e-9);
    assert!(peak > 45.0);
}

#[test]
fn only_a_change_is_commanded() {
    let on = TurnIndicator::EnableLeft;
    assert_eq!(indicator_command(on, TurnIndicator::Disable), on);
    assert_eq!(indicator_command(on, on), TurnIndicator::NoCommand);
    assert_eq!(
        indicator_command(TurnIndicator::Disable, on),
        TurnIndicator::Disable
    );
}

#[test]
fn the_policy_signals_a_turn_once_and_reports_why() {
    let mut driver = StlDriver::new(config()).unwrap();
    let input = context(&with_z(&turn(25.0, -90.0)), 6.0, TIME_NOW_US);
    let first = driver.step(&input);
    assert_eq!(first.turn_indicator, TurnIndicator::EnableRight);
    assert_eq!(
        scalar(&first, "turn_indicator"),
        TurnIndicator::EnableRight as i32 as f64
    );
    assert!(scalar(&first, "stl_signal_enable_right") > 0.0);
    assert!(scalar(&first, "stl_signal_disable") < 0.0);
    assert_eq!(driver.step(&input).turn_indicator, TurnIndicator::NoCommand);
}

#[test]
fn the_policy_says_nothing_on_a_straight_road() {
    let mut driver = StlDriver::new(config()).unwrap();
    let output = driver.step(&context(&with_z(&turn(200.0, 0.0)), 6.0, TIME_NOW_US));
    assert_eq!(output.turn_indicator, TurnIndicator::NoCommand);
}

#[test]
fn the_signalling_rules_can_be_replaced() {
    let always_left = vec![Rule::new(
        "always_left",
        gt(scol::INDICATE_LEFT, 0.0),
        1.0,
        1.0,
        false,
        String::new(),
    )];
    let mut driver = StlDriver::with_rules(config(), None, Some(always_left), None).unwrap();
    let output = driver.step(&context(&with_z(&turn(200.0, 0.0)), 6.0, TIME_NOW_US));
    assert_eq!(output.turn_indicator, TurnIndicator::EnableLeft);
}

#[test]
fn a_wide_turn_is_signalled_from_30_m_before_it_starts() {
    // On a 40 m radius the route swings 40 deg only 28 m into the turn, past
    // the 45 m lookahead from 25 m before it: the start is what counts.
    let wide = |straight_m: f64| turn_route(straight_m, -90.0, 40.0, 5.0);
    let start = turn_start_ahead_m(&wide(25.0), -1.0, None, &config().signalling).unwrap();
    assert!((24.0..=27.0).contains(&start), "{start}");
    assert_eq!(
        turn_start_ahead_m(&wide(25.0), 1.0, None, &config().signalling),
        None
    );
    assert_eq!(
        choose(&wide(25.0), TurnIndicator::Disable),
        TurnIndicator::EnableRight
    );
    assert_eq!(
        choose(&wide(28.0), TurnIndicator::Disable),
        TurnIndicator::EnableRight
    );
    // Beyond 30 m, not yet; and it stays on all the way to the turn.
    assert_eq!(
        choose(&wide(35.0), TurnIndicator::Disable),
        TurnIndicator::Disable
    );
    for straight_m in [20.0, 10.0, 2.0, 0.0] {
        assert_eq!(
            choose(&wide(straight_m), TurnIndicator::EnableRight),
            TurnIndicator::EnableRight,
            "{straight_m} m before the turn"
        );
    }
}

#[test]
fn at_a_signalised_junction_the_turn_starts_at_the_stop_line() {
    // Across a wide junction: the route runs straight 20 m past the stop
    // line before it bends.
    let across = turn_route(45.0, -90.0, 12.0, 5.0);
    let signalling = config().signalling;
    assert_eq!(turn_start_ahead_m(&across, -1.0, None, &signalling), None);
    assert_eq!(
        turn_start_ahead_m(&across, -1.0, Some(25.0), &signalling),
        Some(25.0)
    );
    // A light with no turn after it says nothing.
    assert_eq!(
        turn_start_ahead_m(&turn(200.0, 0.0), -1.0, Some(25.0), &signalling),
        None
    );
    let mut input = context(&with_z(&across), 8.0, TIME_NOW_US);
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(driver.step(&input).turn_indicator, TurnIndicator::NoCommand);
    input.traffic_light = Some(LightObservation {
        green_arrows: Default::default(),
        state: LightState::Green,
        distance_m: 25.0,
    });
    assert_eq!(
        driver.step(&input).turn_indicator,
        TurnIndicator::EnableRight
    );
}

#[test]
fn a_turn_deep_in_a_long_junction_is_signalled_from_before_its_entry() {
    // Odaiba: the junction's lanes run straight 85 m before they bend, so
    // from 28 m before its entry the bend is past the lookahead. The
    // junction's span (the map's) says the turn is made in it.
    let route = turn_route(113.0, -90.0, 12.0, 5.0);
    let signalling = config().signalling;
    let junction = Some((28.0, 140.0));
    assert_eq!(
        turn_start_ahead_m(&route, -1.0, Some(28.0), &signalling),
        None
    );
    let situation = Situation::read_in(&route, 0.0, Some(28.0), junction, &signalling);
    assert_eq!(situation.turn_start_m, [None, Some(28.0)]);
    let rules = RuleSet::new(
        build_signalling_rules(&config()).unwrap(),
        &SIGNALLING_COLUMNS,
    )
    .unwrap();
    let chosen = |situation: &Situation| {
        choose_indicator_in(
            &rules,
            &route,
            TurnIndicator::Disable,
            situation,
            &signalling,
        )
        .0
    };
    assert_eq!(chosen(&situation), TurnIndicator::EnableRight);
    // Not from further away than `turn_lead_m`, nor at a junction gone
    // straight through.
    let far = Situation::read_in(&route, 0.0, Some(45.0), Some((45.0, 140.0)), &signalling);
    assert_eq!(far.turn_start_m, [None, None]);
    let straight = turn_route(200.0, 0.0, 12.0, 5.0);
    let through = Situation::read_in(&straight, 0.0, Some(28.0), junction, &signalling);
    assert_eq!(through.turn_start_m, [None, None]);
    // The policy reads the span from the map's junction ahead.
    let mut input = context(&with_z(&route), 8.0, TIME_NOW_US);
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(driver.step(&input).turn_indicator, TurnIndicator::NoCommand);
    input.junction_ahead_m = Some(28.0);
    input.junction_exit_m = Some(140.0);
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(
        driver.step(&input).turn_indicator,
        TurnIndicator::EnableRight
    );
}

#[test]
fn the_turn_lead_is_counted_from_the_ego_front() {
    // The front reaches 30 m before the junction first: a long ego's rear
    // axle is still more than 30 m short of it (v37.20, Odaiba AXFTR-NEAR-1:
    // the rule, read at the ego's centre, found the indicator off there).
    let route = turn_route(200.0, 0.0, 12.0, 5.0);
    let signalling = config().signalling;
    let right = Some(JunctionTurn::Right);
    let front_m = config().limits.ego_front_m();
    assert!(front_m > 1.0, "{front_m}");
    let entry_m = signalling.turn_lead_m + front_m - 0.5;
    let junction = Some((entry_m, entry_m + 70.0));
    let from_axle =
        Situation::read_tagged(&route, 0.0, Some(entry_m), junction, right, &signalling);
    assert_eq!(from_axle.turn_start_m, [None, None]);
    let from_front = Situation::read_from(
        &route,
        0.0,
        Some(entry_m),
        junction,
        right,
        front_m,
        &signalling,
    );
    assert_eq!(from_front.turn_start_m, [None, Some(entry_m)]);
    assert!((from_front.lead_m(entry_m) - (signalling.turn_lead_m - 0.5)).abs() < 1e-9);
    // The policy counts from the front.
    let mut input = context(&with_z(&route), 8.0, TIME_NOW_US);
    input.junction_ahead_m = Some(entry_m);
    input.junction_exit_m = Some(entry_m + 70.0);
    input.junction_turn = right;
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(
        driver.step(&input).turn_indicator,
        TurnIndicator::EnableRight
    );
    // Not while the front is still short of it.
    let far_m = signalling.turn_lead_m + front_m + 0.5;
    input.junction_ahead_m = Some(far_m);
    input.junction_exit_m = Some(far_m + 70.0);
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(driver.step(&input).turn_indicator, TurnIndicator::NoCommand);
}

#[test]
fn a_turn_the_map_tags_is_signalled_however_little_the_route_swings() {
    // Odaiba: a lane tagged `right` that only bears off to the lane beside,
    // a few degrees across a junction 70 m long. Autoware signals it from
    // the tag; the swing alone is no turn.
    let route = turn_route(200.0, 0.0, 12.0, 5.0);
    let signalling = config().signalling;
    let junction = Some((28.0, 100.0));
    let untagged = Situation::read_in(&route, 0.0, Some(28.0), junction, &signalling);
    assert_eq!(untagged.turn_start_m, [None, None]);
    let right = Some(JunctionTurn::Right);
    let tagged = Situation::read_tagged(&route, 0.0, Some(28.0), junction, right, &signalling);
    assert_eq!(tagged.turn_start_m, [None, Some(28.0)]);
    // Inside it, until the exit.
    let inside = Situation::read_tagged(
        &route,
        0.0,
        Some(0.0),
        Some((0.0, 40.0)),
        right,
        &signalling,
    );
    assert_eq!(inside.turn_start_m, [None, Some(0.0)]);
    // Not from further away than `turn_lead_m`, nor when tagged straight.
    let far = Situation::read_tagged(
        &route,
        0.0,
        Some(45.0),
        Some((45.0, 100.0)),
        right,
        &signalling,
    );
    assert_eq!(far.turn_start_m, [None, None]);
    let straight = Some(JunctionTurn::Straight);
    let through = Situation::read_tagged(&route, 0.0, Some(28.0), junction, straight, &signalling);
    assert_eq!(through.turn_start_m, [None, None]);
    // The policy reads the tag with the span.
    let mut input = context(&with_z(&route), 8.0, TIME_NOW_US);
    input.junction_ahead_m = Some(28.0);
    input.junction_exit_m = Some(100.0);
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(driver.step(&input).turn_indicator, TurnIndicator::NoCommand);
    input.junction_turn = right;
    let mut driver = StlDriver::new(config()).unwrap();
    assert_eq!(
        driver.step(&input).turn_indicator,
        TurnIndicator::EnableRight
    );
}

#[test]
fn a_long_gentle_curve_is_still_not_signalled() {
    // 40 deg over 70 m: the swing is not reached within the lookahead of the
    // start, so it is a curve, not a turn.
    let curve = turn_route(10.0, 40.5, 100.0, 5.0);
    assert_eq!(
        turn_start_ahead_m(&curve, 1.0, None, &config().signalling),
        None
    );
    assert_eq!(
        choose(&curve, TurnIndicator::Disable),
        TurnIndicator::Disable
    );
}

fn choose_across(lane_change_m: f64, lit: TurnIndicator) -> TurnIndicator {
    choose_across_before(200.0, 0.0, lane_change_m, lit)
}

#[test]
fn a_lane_change_is_signalled_towards_its_side_until_the_ego_is_across() {
    use TurnIndicator::{Disable, EnableLeft, EnableRight};
    assert_eq!(choose_across(3.5, Disable), EnableLeft);
    assert_eq!(choose_across(-3.5, Disable), EnableRight);
    // A lane's worth of move, not a wobble about the route.
    assert_eq!(choose_across(1.2, Disable), Disable);
    assert_eq!(choose_across(-1.2, Disable), Disable);
    // Kept on while moving across, out once settled.
    assert_eq!(choose_across(0.8, EnableLeft), EnableLeft);
    assert_eq!(choose_across(0.3, EnableLeft), Disable);
    assert_eq!(choose_across(-0.8, EnableRight), EnableRight);
}

/// The plan's lateral position 4 s ahead.
fn plan_end_y(output: &StepOutput) -> f64 {
    output.trajectory.last().unwrap().y
}

#[test]
fn the_ego_signals_for_3_s_before_moving_across_to_its_route() {
    // The ego one lane to the right of its route.
    let route: Vec<P2> = (0..150).map(|i| [i as f64 * 2.0 - 4.0, 3.5]).collect();
    let input = |t_s: f64| context(&with_z(&route), 6.0, TIME_NOW_US + (t_s * 1e6) as i64);
    let mut driver = StlDriver::new(config()).unwrap();
    let first = driver.step(&input(0.0));
    assert_eq!(first.turn_indicator, TurnIndicator::EnableLeft);
    close(scalar(&first, "lane_change_m"), 3.5, 1e-6);
    assert_eq!(scalar(&first, "lane_change_held"), 1.0);
    assert!(plan_end_y(&first).abs() < 0.3, "{}", plan_end_y(&first));
    let mut t = 0.0;
    while t < 2.85 {
        t += 0.1;
        let held = driver.step(&input(t));
        assert_eq!(held.turn_indicator, TurnIndicator::NoCommand);
        assert_eq!(scalar(&held, "lane_change_held"), 1.0, "at {t} s");
        assert!(plan_end_y(&held).abs() < 0.3, "at {t} s");
    }
    let across = driver.step(&input(3.0));
    assert_eq!(across.turn_indicator, TurnIndicator::NoCommand);
    assert!(across.scalar("lane_change_held").is_none());
    assert!(plan_end_y(&across) > 1.5, "{}", plan_end_y(&across));
}

/// A held lane change keeps the ego to its lane, not to wherever it is: an
/// ego that has come 0.4 m off its lane towards the route while it waits
/// (a plan's drift, or a move that set out and was then held for a car
/// coming up) is taken back into it, where held at where it was it stayed
/// out and drifted on (SIFLCL-LCREAR-1 #4: 0.45 m out over 12 s).
#[test]
fn a_held_lane_change_keeps_the_ego_to_its_lane_not_to_where_it_is() {
    // The route one lane to the ego's left; the ego `off` metres left of
    // where it set out, `t_s` in.
    let input = |off: f64, t_s: f64| {
        let route: Vec<P2> = (0..150)
            .map(|i| [i as f64 * 2.0 - 4.0, 3.5 - off])
            .collect();
        context(&with_z(&route), 6.0, TIME_NOW_US + (t_s * 1e6) as i64)
    };
    let mut driver = StlDriver::new(config()).unwrap();
    let first = driver.step(&input(0.0, 0.0));
    assert_eq!(scalar(&first, "lane_change_held"), 1.0);
    let held = driver.step(&input(0.4, 0.1));
    assert_eq!(scalar(&held, "lane_change_held"), 1.0);
    // Its lane is 0.4 m to its right now.
    assert!(
        (plan_end_y(&held) + 0.4).abs() < 0.3,
        "{}",
        plan_end_y(&held)
    );
}

// -- the route's own lane change ---------------------------------------------------

/// How far a route drawn across two lanelets side by side -- lanes 3.5 m
/// wide along the local x axis -- has moved onto the lane to its left
/// (`side` +1) or right (-1) at `x`, moving across between `from_x` and
/// `to_x`.
fn moved_across(x: f64, from_x: f64, to_x: f64, side: f64) -> f64 {
    let w = ((x - from_x) / (to_x - from_x)).clamp(0.0, 1.0);
    side * 3.5 * w * w * (3.0 - 2.0 * w)
}

/// A step of an ego at `(ego_x, ego_y)` whose route runs at `y(x)` across
/// lanes 3.5 m wide (the lane about y = 0 and those beside it), at
/// `speed_mps`, `t_s` in: the route in the ego's frame, 1 m apart from
/// `behind_m` behind the ego (the runtime starts it level with the ego),
/// and, with `map`, what the policy reads off the map's lanes -- each
/// waypoint's offset from the centre of the lane the first one is on, and
/// where it moves onto the next lane.
fn lanes_step(
    y: &dyn Fn(f64) -> f64,
    (ego_x, ego_y): (f64, f64),
    behind_m: f64,
    speed_mps: f64,
    t_s: f64,
    map: bool,
) -> StepInput {
    let heading = (y(ego_x + 0.5) - y(ego_x - 0.5)).atan2(1.0);
    let (sin, cos) = heading.sin_cos();
    let xs: Vec<f64> = (0..120).map(|i| ego_x - behind_m + i as f64).collect();
    let route: Vec<[f64; 3]> = xs
        .iter()
        .map(|&x| {
            let (dx, dy) = (x - ego_x, y(x) - ego_y);
            [cos * dx + sin * dy, -sin * dx + cos * dy, 0.0]
        })
        .collect();
    let mut input = context(&route, speed_mps, TIME_NOW_US + (t_s * 1e6).round() as i64);
    if map {
        let lane = |x: f64| ((y(x) + 1.75) / 3.5).floor();
        let first = lane(xs[0]) * 3.5;
        input.lane_change_offsets_m = xs.iter().map(|&x| y(x) - first).collect();
        input.lane_centres_m = xs.iter().map(|&x| lane(x) * 3.5 - first).collect();
        input.lane_changes_at = (1..xs.len())
            .filter(|&i| lane(xs[i]) != lane(xs[i - 1]))
            .collect();
    }
    input
}

/// [`lanes_step`] for an ego on a route that moves across once.
fn route_change_step(
    ego_x: f64,
    (from_x, to_x, side): (f64, f64, f64),
    speed_mps: f64,
    t_s: f64,
    map: bool,
) -> StepInput {
    let y = move |x: f64| moved_across(x, from_x, to_x, side);
    lanes_step(&y, (ego_x, y(ego_x)), 0.0, speed_mps, t_s, map)
}

fn read_change(input: &StepInput, under_way: Option<f64>) -> Option<RouteLaneChange> {
    let signalling = config().signalling;
    route_lane_change(
        &input.route,
        &input.lane_change_offsets_m,
        &input.lane_centres_m,
        &input.lane_changes_at,
        under_way,
        0.0,
        signalling.turn_lead_m,
        signalling.lane_change_min_m,
        signalling.lane_change_settled_m,
    )
}

#[test]
fn the_route_lane_change_is_read_at_the_ego() {
    let y = |x: f64| moved_across(x, 10.0, 40.0, 1.0);
    let input = lanes_step(&y, (0.0, 0.0), 4.0, 8.0, 0.0, true);
    let change = read_change(&input, None).unwrap();
    // Sets out some 10 to 14 m ahead; the whole lane to go.
    assert!((10.0..15.0).contains(&change.start_m), "{}", change.start_m);
    close(change.route_m, 3.5, 1e-9);
    close(change.from_m, 0.0, 1e-9);
    assert_eq!(change.side, 1.0);
    // Half way across, the route level with the ego is on the lane beside
    // already: no lane change on it, but the one under way is read on.
    let mid = route_change_step(26.0, (10.0, 40.0, 1.0), 8.0, 0.0, true);
    assert!(mid.lane_changes_at.is_empty());
    assert!(read_change(&mid, None).is_none());
    let rest = read_change(&mid, Some(1.0)).unwrap();
    close(rest.route_m, 3.5 - y(26.0), 0.01);
    // A lane that bends, the same lane all along, is none.
    let mut bend = input.clone();
    bend.lane_changes_at.clear();
    assert!(read_change(&bend, None).is_none());
    // Not one per waypoint, or not finite: not read.
    let mut short = input.clone();
    short.lane_change_offsets_m.pop();
    assert!(read_change(&short, None).is_none());
    let mut bad = input;
    bad.lane_change_offsets_m[3] = f64::NAN;
    assert!(read_change(&bad, None).is_none());
}

/// Only the first lane change ahead counts, to where the route settles
/// after it: a route that moves left and then back right is a lane change
/// to the left, then one to the right, not the little the two leave
/// between them.
#[test]
fn only_the_first_of_two_lane_changes_is_read() {
    let y = |x: f64| moved_across(x, 40.0, 70.0, 1.0) + moved_across(x, 95.0, 125.0, -1.0);
    let first = read_change(&lanes_step(&y, (0.0, 0.0), 0.0, 8.0, 0.0, true), None).unwrap();
    assert_eq!(first.side, 1.0);
    close(first.route_m, 3.5, 1e-9);
    let mut driver = StlDriver::new(config()).unwrap();
    let mid = driver.step(&lanes_step(&y, (20.0, 0.0), 0.0, 8.0, 0.0, true));
    assert_eq!(mid.turn_indicator, TurnIndicator::EnableLeft);
    close(scalar(&mid, "route_lane_change_m"), 3.5, 1e-6);
    // Part way across to the left: still the left one, not the way back.
    for (i, x) in [45.0, 55.0, 62.0].into_iter().enumerate() {
        let step = driver.step(&lanes_step(&y, (x, y(x)), 0.0, 8.0, 4.0 + i as f64, true));
        assert_eq!(scalar(&step, "turn_indicator"), 2.0, "at x {x}");
        assert!(scalar(&step, "lane_change_m") > 0.5, "at x {x}");
    }
    // Across and on to the way back: that one is to the right.
    let back = read_change(&lanes_step(&y, (80.0, 3.5), 0.0, 8.0, 0.0, true), None).unwrap();
    assert_eq!(back.side, -1.0);
    close(back.route_m, -3.5, 1e-9);
}

/// A lane change the map says is there but that moves less than a lane's
/// worth across (lanelets overlapping at a junction's mouth) is none, and
/// does not hide the one after it.
#[test]
fn a_lane_change_of_less_than_a_lane_is_skipped_for_the_next() {
    let y = |x: f64| moved_across(x, 40.0, 70.0, 1.0);
    let mut input = lanes_step(&y, (0.0, 0.0), 0.0, 8.0, 0.0, true);
    // A step of 0.3 m onto a "lane beside" at x 10 to 13 first.
    for (i, o) in input.lane_change_offsets_m.iter_mut().enumerate() {
        *o += 0.1 * (i as f64 - 10.0).clamp(0.0, 3.0);
    }
    for c in input.lane_centres_m.iter_mut().skip(11) {
        *c += 0.3;
    }
    input.lane_changes_at.insert(0, 11);
    let change = read_change(&input, None).unwrap();
    assert!(change.start_m > 30.0, "{}", change.start_m);
    close(change.from_m, 0.3, 1e-9);
    close(change.route_m, 3.8, 1e-9);
}

/// An ego whose route changes lanes, the map says, signals and waits as it
/// does for a lane change it measures: the indicator lit from `turn_lead_m`
/// before the route moves across, the move held until it has been lit for
/// `lane_change_lead_s`, kept lit across and put out once in the new lane.
#[test]
fn a_route_lane_change_is_signalled_held_and_put_out_once_across() {
    for side in [1.0, -1.0] {
        let lit = if side > 0.0 {
            TurnIndicator::EnableLeft
        } else {
            TurnIndicator::EnableRight
        };
        let change = (10.0, 40.0, side);
        let mut driver = StlDriver::new(config()).unwrap();
        // Well short of it: nothing to signal yet.
        let far = driver.step(&route_change_step(-60.0, change, 8.0, 0.0, true));
        assert_eq!(scalar(&far, "turn_indicator"), 1.0);
        assert!(far.scalar("lane_change_held").is_none());
        // Within `turn_lead_m` of where it sets out: lit, and held.
        let near = driver.step(&route_change_step(-10.0, change, 8.0, 1.0, true));
        assert_eq!(near.turn_indicator, lit, "side {side}");
        close(scalar(&near, "lane_change_m"), side * 3.5, 1e-3);
        close(scalar(&near, "route_lane_change_m"), side * 3.5, 1e-3);
        assert_eq!(scalar(&near, "lane_change_held"), 1.0);
        // Held to its lane: the plan stays on it, where the route moves
        // across.
        assert!(plan_end_y(&near).abs() < 0.3, "{}", plan_end_y(&near));
        let mut t = 1.0;
        while t < 3.85 {
            t += 0.1;
            let held = driver.step(&route_change_step(-10.0, change, 8.0, t, true));
            assert_eq!(held.turn_indicator, TurnIndicator::NoCommand, "at {t} s");
            assert_eq!(scalar(&held, "lane_change_held"), 1.0, "at {t} s");
        }
        // Lit for `lane_change_lead_s`: it follows the route across.
        let going = driver.step(&route_change_step(-10.0, change, 8.0, 4.0, true));
        assert_eq!(going.turn_indicator, TurnIndicator::NoCommand);
        assert!(going.scalar("lane_change_held").is_none());
        assert!(side * plan_end_y(&going) > 1.0, "{}", plan_end_y(&going));
        // Past the lanes' shared bound: still lit, not held back, though the
        // route level with the ego is on the new lane.
        for (i, x) in [24.0, 28.0, 32.0].into_iter().enumerate() {
            let across = driver.step(&route_change_step(x, change, 8.0, 5.0 + i as f64, true));
            assert_eq!(across.turn_indicator, TurnIndicator::NoCommand, "at x {x}");
            assert_eq!(scalar(&across, "turn_indicator"), lit as i32 as f64);
            assert!(across.scalar("lane_change_held").is_none());
        }
        // In the new lane: put out.
        let done = driver.step(&route_change_step(45.0, change, 8.0, 8.0, true));
        assert_eq!(done.turn_indicator, TurnIndicator::Disable);
    }
}

/// Driven closed loop -- the ego where it is asked, on its route unless
/// held -- with the route level with the ego or from a little behind: lit
/// before it moves off its lane, on until it has settled on the new one,
/// out after.
#[test]
fn a_route_lane_change_stays_lit_until_the_ego_is_across() {
    let y = |x: f64| moved_across(x, 40.0, 70.0, 1.0);
    for behind_m in [0.0, 4.0] {
        let mut driver = StlDriver::new(config()).unwrap();
        let (mut x, mut ego_y, mut lit) = (0.0, 0.0, TurnIndicator::Disable);
        let mut lit_at: Option<f64> = None;
        let mut off_at: Option<f64> = None;
        for step in 0..120 {
            let output = driver.step(&lanes_step(
                &y,
                (x, ego_y),
                behind_m,
                8.0,
                step as f64 * 0.1,
                true,
            ));
            if output.turn_indicator != TurnIndicator::NoCommand {
                lit = output.turn_indicator;
                if lit == TurnIndicator::EnableLeft && lit_at.is_none() {
                    lit_at = Some(ego_y);
                }
                if lit == TurnIndicator::Disable && lit_at.is_some() && off_at.is_none() {
                    off_at = Some(ego_y);
                }
            }
            if ego_y > 0.1 && ego_y < 3.0 {
                assert_eq!(
                    lit,
                    TurnIndicator::EnableLeft,
                    "behind {behind_m}: at y {ego_y}"
                );
            }
            let held = output.scalar("lane_change_held").is_some();
            x += 0.8;
            if !held {
                ego_y = y(x);
            }
        }
        assert!(lit_at.is_some_and(|y| y < 0.1), "{lit_at:?}");
        assert!(
            off_at.is_some_and(|y| y > 3.0),
            "behind {behind_m}: {off_at:?}"
        );
    }
}

/// The closed loop of [`a_route_lane_change_stays_lit_until_the_ego_is_across`]
/// on route `y`, each step's input changed by `tweak` (from how far along the
/// ego is): each step's `(x, y, indicator lit, held, command sent)`.
fn lane_change_loop(
    y: &dyn Fn(f64, f64) -> f64,
    until_x: f64,
    tweak: &dyn Fn(f64, &mut StepInput),
) -> Vec<(f64, f64, TurnIndicator, bool, TurnIndicator)> {
    let mut driver = StlDriver::new(config()).unwrap();
    let (mut x, mut ego_y, mut lit) = (0.0, 0.0, TurnIndicator::Disable);
    let mut log = Vec::new();
    let mut step = 0;
    while x < until_x {
        let at = x;
        let mut input = lanes_step(&|q| y(q, at), (x, ego_y), 0.0, 8.0, step as f64 * 0.1, true);
        tweak(x, &mut input);
        let output = driver.step(&input);
        if output.turn_indicator != TurnIndicator::NoCommand {
            lit = output.turn_indicator;
        }
        let held = output.scalar("lane_change_held").is_some();
        log.push((x, ego_y, lit, held, output.turn_indicator));
        x += 0.8;
        step += 1;
        if !held {
            ego_y = y(x, x);
        }
    }
    log
}

/// The indicator goes on once, before the ego leaves its lane, and out once
/// it has settled on the one to its left: never off and on again between.
fn lit_once_across(log: &[(f64, f64, TurnIndicator, bool, TurnIndicator)]) {
    let sent: Vec<_> = log
        .iter()
        .filter(|e| e.4 != TurnIndicator::NoCommand)
        .map(|e| (e.0, e.1, e.4))
        .collect();
    assert_eq!(
        sent.iter().map(|e| e.2).collect::<Vec<_>>(),
        vec![TurnIndicator::EnableLeft, TurnIndicator::Disable],
        "{sent:?}"
    );
    assert!(sent[0].1.abs() < 0.05, "{sent:?}");
    assert!(sent[1].1 > 3.0, "{sent:?}");
    // Held only on its own lane, before it sets out.
    for e in log.iter().filter(|e| e.3) {
        assert!(e.1.abs() < 0.05, "held at {:?}", (e.0, e.1));
    }
    assert!(log.iter().any(|e| e.3), "never held");
}

/// A route that wobbles a millimetre or two about the lanes' centres, as a
/// route drawn from a map's points does: the lane change is measured on
/// the lanes' centres, so the indicator neither flickers nor is held once
/// the ego is on its way.
#[test]
fn a_route_s_wobble_neither_flickers_the_indicator_nor_holds_the_move() {
    for wobble in [0.001, 0.02] {
        let y = move |q: f64, _: f64| moved_across(q, 40.0, 70.0, 1.0) + wobble * (2.0 * q).sin();
        lit_once_across(&lane_change_loop(&y, 95.0, &|_, _| {}));
    }
}

/// A waypoint sent twice -- inside the move across, or where the route
/// crosses onto the new lane -- changes nothing.
#[test]
fn a_waypoint_sent_twice_does_not_move_the_lane_the_change_sets_out_from() {
    let y = |q: f64, _: f64| moved_across(q, 40.0, 70.0, 1.0);
    for at_x in [52.0, 55.0] {
        let twice = move |x: f64, input: &mut StepInput| {
            let k = ((at_x - x).round().max(0.0) as usize).min(input.route.len() - 2);
            input.route.insert(k, input.route[k]);
            input
                .lane_change_offsets_m
                .insert(k, input.lane_change_offsets_m[k]);
            input.lane_centres_m.insert(k, input.lane_centres_m[k]);
            for c in input.lane_changes_at.iter_mut() {
                if *c > k {
                    *c += 1;
                }
            }
        };
        lit_once_across(&lane_change_loop(&y, 95.0, &twice));
    }
    // The change's waypoint the same as the one before it: the step onto
    // the new lane is read off the lanes' centres, not the route's.
    let mut input = route_change_step(0.0, (40.0, 70.0, 1.0), 8.0, 0.0, true);
    let c = input.lane_changes_at[0];
    input.lane_change_offsets_m[c] = input.lane_change_offsets_m[c - 1];
    let change = read_change(&input, None).unwrap();
    assert_eq!(change.side, 1.0);
    close(change.route_m, 3.5, 1e-9);
}

/// A lane change given up part way -- the route sent back onto the lane it
/// set out from -- is not remembered: the ego is signalled back, not on.
#[test]
fn a_lane_change_the_route_gives_up_is_let_go() {
    let y = |q: f64, at: f64| {
        let on = moved_across(q, 40.0, 70.0, 1.0);
        if at < 57.0 || q < 58.0 {
            on
        } else {
            moved_across(58.0, 40.0, 70.0, 1.0) * (1.0 - ((q - 58.0) / 24.0).clamp(0.0, 1.0))
        }
    };
    let log = lane_change_loop(&y, 110.0, &|_, _| {});
    // Back on its own lane, at rest, with its indicator out.
    let last = log.last().unwrap();
    assert!(last.1.abs() < 0.05, "{last:?}");
    assert_eq!(last.2, TurnIndicator::Disable, "{last:?}");
    for e in log.iter().filter(|e| e.0 > 60.0) {
        assert_ne!(
            e.2,
            TurnIndicator::EnableLeft,
            "still left at {:?}",
            (e.0, e.1)
        );
    }
}

/// A route that runs off its lane's centre all along -- by more than it
/// takes for a move across to have begun -- still sets out where it starts
/// to move: the move is read off the route's own offsets, against where it
/// ran along its lane, not off the lane's centre.
#[test]
fn a_route_off_its_lane_s_centre_is_signalled_from_where_it_moves() {
    let y = |x: f64| 0.15 + moved_across(x, 40.0, 70.0, 1.0);
    // The lanes' centres at y 0 and 3.5, the route 0.15 m left of them.
    let input = lanes_step(&y, (-60.0, 0.15), 0.0, 8.0, 0.0, true);
    assert!(input.lane_centres_m.iter().all(|c| *c == 0.0 || *c == 3.5));
    let change = read_change(&input, None).unwrap();
    assert!(
        (100.0..106.0).contains(&change.start_m),
        "{}",
        change.start_m
    );
    let log = lane_change_loop(&|q, _| y(q), 95.0, &|_, _| {});
    let first_lit = log
        .iter()
        .find(|e| e.4 == TurnIndicator::EnableLeft)
        .unwrap();
    // From `turn_lead_m` (and the ego's front) before x 43, not 100 m out.
    assert!(first_lit.0 > 5.0, "{first_lit:?}");
}

/// Two lane changes the other way close together -- left, and at once back
/// right -- are signalled one after the other: the right one not while the
/// ego is still on its way left.
#[test]
fn a_lane_change_back_right_at_once_waits_for_the_one_left() {
    let y = |q: f64, _: f64| moved_across(q, 40.0, 70.0, 1.0) + moved_across(q, 72.0, 102.0, -1.0);
    let log = lane_change_loop(&y, 130.0, &|_, _| {});
    for e in &log {
        if e.0 < 70.0 && e.1 < 3.0 {
            assert_ne!(e.2, TurnIndicator::EnableRight, "right at {:?}", (e.0, e.1));
        }
    }
    assert!(log
        .iter()
        .any(|e| e.2 == TurnIndicator::EnableRight && e.1 > 3.0));
    let last = log.last().unwrap();
    assert!(last.1.abs() < 0.05, "{last:?}");
}

/// Lit early enough, the route's lane change is not held at all: the ego
/// drives on along its route across.
#[test]
fn a_route_lane_change_signalled_long_enough_is_not_held() {
    let change = (25.0, 55.0, 1.0);
    let mut driver = StlDriver::new(config()).unwrap();
    let first = driver.step(&route_change_step(0.0, change, 8.0, 0.0, true));
    assert_eq!(first.turn_indicator, TurnIndicator::EnableLeft);
    let later = driver.step(&route_change_step(24.0, change, 8.0, 3.0, true));
    assert!(later.scalar("lane_change_held").is_none());
    assert_eq!(scalar(&later, "turn_indicator"), 2.0);
}

/// Within `turn_lead_m` of a turn the other way the turn's indicator is
/// lit, so the route's lane change would never be signalled: it is not
/// held for it, where it would wait behind the turn for good.
#[test]
fn a_route_lane_change_gives_way_to_a_turn_the_other_way() {
    let change = (10.0, 40.0, 1.0);
    let mut driver = StlDriver::new(config()).unwrap();
    for step in 0..60 {
        let mut input = route_change_step(-5.0, change, 8.0, step as f64 * 0.1, true);
        input.junction_ahead_m = Some(20.0);
        input.junction_exit_m = Some(40.0);
        input.junction_turn = Some(JunctionTurn::Right);
        let output = driver.step(&input);
        assert!(output.scalar("lane_change_held").is_none(), "step {step}");
        assert_eq!(scalar(&output, "lane_change_unsignalled"), 1.0);
    }
}

/// A lane that merely bends across as far -- the map says the route stays
/// on its lane, or says nothing -- is not signalled: it is driven as it
/// bends, as before.
#[test]
fn a_lane_that_bends_as_far_is_not_signalled() {
    let change = (10.0, 40.0, 1.0);
    let mut driver = StlDriver::new(config()).unwrap();
    for (i, x) in [-10.0, 0.0, 10.0, 25.0, 45.0].into_iter().enumerate() {
        let mut input = route_change_step(x, change, 8.0, i as f64, i % 2 == 1);
        input.lane_changes_at.clear();
        let output = driver.step(&input);
        assert_eq!(scalar(&output, "turn_indicator"), 1.0, "at x {x}");
        assert!(output.scalar("lane_change_held").is_none(), "at x {x}");
        assert!(output.scalar("route_lane_change_m").is_none(), "at x {x}");
    }
}

/// The ego at 8 m/s one lane to the right of its route, a car `car` in
/// view throughout (the same where it is, relative to the ego): driven
/// past the indicator's lead, the last step.
fn across_with(car: Actor) -> StepOutput {
    let route: Vec<P2> = (0..150).map(|i| [i as f64 * 2.0 - 40.0, 3.5]).collect();
    let mut driver = StlDriver::new(config()).unwrap();
    let lead = config().signalling.lane_change_lead_s;
    let mut output = None;
    for step in 0..=((lead / 0.1).round() as i64 + 2) {
        let mut input = context(&with_z(&route), 8.0, TIME_NOW_US + step * 100_000);
        input.speed_limit_mps = 13.9;
        input.actors = vec![car];
        output = Some(driver.step(&input));
    }
    output.unwrap()
}

/// A car in the lane the route moves into, its centre at `x`, at `speed`.
fn car_in_the_route_lane(x: f64, speed_mps: f64) -> Actor {
    Actor {
        velocity_mps: [speed_mps, 0.0, 0.0],
        ..stopped_car(x, 3.5, 0.0)
    }
}

/// A lane change onto the route waits, its indicator lit, while a faster car
/// comes up behind in the lane it moves into, and goes once that car would
/// not be alongside before the ego is across (#3563): one slower than the
/// ego falls back, and one ahead of the ego's front is `collision_free`'s.
#[test]
fn a_lane_change_waits_for_a_faster_car_coming_up_in_the_lane_it_moves_into() {
    let waiting = across_with(car_in_the_route_lane(-15.0, 12.0));
    assert_eq!(waiting.turn_indicator, TurnIndicator::NoCommand);
    assert_eq!(scalar(&waiting, "lane_change_held"), 1.0);
    assert_eq!(scalar(&waiting, "lane_change_way_blocked"), 1.0);
    assert!(plan_end_y(&waiting).abs() < 0.3, "{}", plan_end_y(&waiting));
    // Beside the ego, faster: waited for too.
    let beside = across_with(car_in_the_route_lane(0.0, 10.0));
    assert_eq!(scalar(&beside, "lane_change_way_blocked"), 1.0);
    for clear in [
        // Slower than the ego, behind it.
        car_in_the_route_lane(-8.0, 6.0),
        // Far enough back not to come alongside before the ego is across.
        car_in_the_route_lane(-150.0, 12.0),
        // Ahead of the ego's front, slower: followed, not waited for.
        car_in_the_route_lane(12.0, 6.0),
        // Coming up behind in the ego's own lane.
        Actor {
            velocity_mps: [12.0, 0.0, 0.0],
            ..stopped_car(-15.0, 0.0, 0.0)
        },
    ] {
        let going = across_with(clear);
        assert!(
            going.scalar("lane_change_way_blocked").is_none(),
            "{:?}",
            clear.pose
        );
        assert!(
            going.scalar("lane_change_held").is_none(),
            "{:?}",
            clear.pose
        );
        assert!(plan_end_y(&going) > 1.5, "{}", plan_end_y(&going));
    }
}

#[test]
fn an_asked_offset_of_a_lane_is_a_lane_change_too() {
    let mut input = context(&with_z(&turn(200.0, 0.0)), 6.0, TIME_NOW_US);
    input.lateral_offset_m = -3.5;
    let mut driver = StlDriver::new(config()).unwrap();
    let output = driver.step(&input);
    assert_eq!(output.turn_indicator, TurnIndicator::EnableRight);
    assert_eq!(scalar(&output, "lane_change_held"), 1.0);
    // Settled on the offset: the indicator goes out.
    let mut settled = context(
        &with_z(
            &turn(200.0, 0.0)
                .iter()
                .map(|p| [p[0], p[1] + 3.5])
                .collect::<Vec<_>>(),
        ),
        6.0,
        TIME_NOW_US + 5_000_000,
    );
    settled.lateral_offset_m = -3.5;
    assert_eq!(driver.step(&settled).turn_indicator, TurnIndicator::Disable);
}

/// The indicator for moving `lane_change_m` across with `lit` showing, on
/// a route that turns `angle_deg` `turn_m` ahead.
fn choose_across_before(
    turn_m: f64,
    angle_deg: f64,
    lane_change_m: f64,
    lit: TurnIndicator,
) -> TurnIndicator {
    let config = config();
    let rules = RuleSet::new(
        build_signalling_rules(&config).unwrap(),
        &SIGNALLING_COLUMNS,
    )
    .unwrap();
    choose_indicator(
        &rules,
        &turn(turn_m, angle_deg),
        lit,
        lane_change_m,
        None,
        &config.signalling,
    )
    .0
}

/// Back into its lane after going round a parked vehicle, a few metres
/// before a junction it turns away from that side at: the turn's indicator
/// stays on. (The lane change's came on instead, the turn's going out
/// inside the 30 m the law asks it to be shown for.)
#[test]
fn within_30_m_of_a_turn_its_indicator_outranks_a_lane_change_the_other_way() {
    use TurnIndicator::{Disable, EnableLeft, EnableRight};
    for lit in [Disable, EnableLeft, EnableRight] {
        assert_eq!(choose_across_before(24.0, -90.0, 2.3, lit), EnableRight);
        assert_eq!(choose_across_before(24.0, 90.0, -2.3, lit), EnableLeft);
        // Still across, the lane change's indicator lit.
        assert_eq!(choose_across_before(24.0, -90.0, 0.8, lit), EnableRight);
    }
    // Farther off, the lane change is signalled.
    assert_eq!(choose_across_before(45.0, -90.0, 2.3, Disable), EnableLeft);
    // A turn the same way is signalled either way.
    assert_eq!(choose_across_before(24.0, 90.0, 2.3, Disable), EnableLeft);
}

/// [`within_30_m_of_a_turn_its_indicator_outranks_a_lane_change_the_other_way`]
/// as the policy moves: the way back into its lane after going round
/// something, away from a turn within 30 m, is not held back for an
/// indicator that would never come on; a lane change the route asks for is.
#[test]
fn a_way_back_from_a_pass_away_from_a_turn_within_30_m_is_not_held_back() {
    // The ego 2.3 m to the right of its route, which turns right 24 m on.
    let near: Vec<P2> = turn(24.0, -90.0)
        .iter()
        .map(|p| [p[0], p[1] + 2.3])
        .collect();
    let step = |route: &[P2], returning: bool| {
        let mut driver = StlDriver::new(config()).unwrap();
        driver.memory_mut().pass_back = returning;
        driver.step(&context(&with_z(route), 4.0, TIME_NOW_US))
    };
    let output = step(&near, true);
    assert_eq!(output.turn_indicator, TurnIndicator::EnableRight);
    close(scalar(&output, "lane_change_m"), 2.3, 1e-6);
    assert!(output.scalar("lane_change_held").is_none());
    assert_eq!(scalar(&output, "lane_change_unsignalled"), 1.0);
    // Not back from a pass: held, the turn's indicator on.
    let output = step(&near, false);
    assert_eq!(output.turn_indicator, TurnIndicator::EnableRight);
    assert_eq!(scalar(&output, "lane_change_held"), 1.0);
    assert!(output.scalar("lane_change_unsignalled").is_none());
    // Farther from the turn, held until signalled for 3 s either way.
    let far: Vec<P2> = turn(60.0, -90.0)
        .iter()
        .map(|p| [p[0], p[1] + 2.3])
        .collect();
    for returning in [true, false] {
        let output = step(&far, returning);
        assert_eq!(output.turn_indicator, TurnIndicator::EnableLeft);
        assert_eq!(scalar(&output, "lane_change_held"), 1.0);
        assert!(output.scalar("lane_change_unsignalled").is_none());
    }
}

#[test]
fn no_driver_drives_an_ego_whose_turning_is_not_given() {
    let refusal = |config: StlDriverConfig| match StlDriver::new(config) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("a driver was made"),
    };
    let no_steering = refusal(StlDriverConfig {
        steering: Default::default(),
        ..common::ego_config()
    });
    assert!(
        no_steering.contains("steering is not given"),
        "{no_steering}"
    );
    assert!(no_steering.contains("lock_rad"), "{no_steering}");
    let mut half = common::ego_config();
    half.steering.curve = None;
    let no_curve = refusal(half);
    assert!(
        no_curve.contains("curve not given") && !no_curve.contains("lock_rad"),
        "{no_curve}"
    );
    let mut no_turn = common::ego_config();
    no_turn.limits.max_curvature_per_m = None;
    let no_turn = refusal(no_turn);
    assert!(no_turn.contains("limits.max_curvature_per_m"), "{no_turn}");
    // Nor one whose tracking errors are not: each vehicle's own, measured,
    // and no default for any.
    for (name, mode) in [
        ("ego_tracking_error_m", "measure_errors.py position"),
        ("accel_tracking_error_mps2", "measure_errors.py accel"),
    ] {
        let mut config = common::ego_config();
        if name == "ego_tracking_error_m" {
            config.limits.ego_tracking_error_m = None;
        } else {
            config.limits.accel_tracking_error_mps2 = None;
        }
        let refused = refusal(config);
        assert!(
            refused.contains(&format!("limits.{name} is not given")) && refused.contains(mode),
            "{refused}"
        );
    }
    // Nor one whose response time cannot be reckoned: the session's timing
    // and the vehicle's lag, unless the response time is given.
    for (name, what) in [
        ("replan_period_s", "lend_session_timing"),
        ("tick_s", "lend_session_timing"),
        ("actuation_lag_s", "measure_errors.py latency"),
    ] {
        let mut config = common::ego_config();
        match name {
            "replan_period_s" => config.limits.replan_period_s = None,
            "tick_s" => config.limits.tick_s = None,
            _ => config.limits.actuation_lag_s = None,
        }
        let refused = refusal(config.clone());
        assert!(
            refused.contains(&format!("limits.{name} is not given")) && refused.contains(what),
            "{refused}"
        );
        config.limits.rss_response_s = Some(0.2);
        assert!(StlDriver::new(config).is_ok(), "{name}");
    }
    let limits = &common::ego_config().limits;
    assert!((limits.rss_response() - 0.15).abs() < 1e-12);
    let lagging = stl_driver_core::config::Limits {
        actuation_lag_s: Some(0.07),
        ..limits.clone()
    };
    assert!((lagging.rss_response() - 0.22).abs() < 1e-12);
    let leading = stl_driver_core::config::Limits {
        actuation_lag_s: Some(-0.013),
        ..limits.clone()
    };
    assert!((leading.rss_response() - 0.15).abs() < 1e-12);
    assert_eq!(StlDriverConfig::default().limits.rss_response_s, None);
    assert_eq!(StlDriverConfig::default().limits.ego_tracking_error_m, None);
    assert_eq!(
        StlDriverConfig::default().limits.accel_tracking_error_mps2,
        None
    );
    assert!(StlDriver::new(common::ego_config()).is_ok());
}

#[test]
fn inconsistent_signalling_constants_are_refused() {
    let base = Signalling::default();
    for bad in [
        Signalling {
            lookahead_m: 0.0,
            ..base.clone()
        },
        Signalling {
            sample_m: -1.0,
            ..base.clone()
        },
        Signalling {
            on_deg: 10.0,
            off_deg: 20.0,
            ..base.clone()
        },
        Signalling {
            turn_lead_m: -1.0,
            ..base.clone()
        },
        Signalling {
            turn_start_deg: 50.0,
            ..base.clone()
        },
        Signalling {
            lane_change_settled_m: 2.0,
            ..base.clone()
        },
    ] {
        assert!(bad.validate().is_err());
    }
}

// -- passing ----------------------------------------------------------------------

/// One car stopped at `(x, y)` in the rig (= local) frame.
fn stopped_car(x: f64, y: f64, yaw_deg: f64) -> Actor {
    Actor {
        pose: Pose::from_xyz_yaw(x, y, 0.0, yaw_deg.to_radians()),
        velocity_mps: [0.0, 0.0, 0.0],
        size_m: [3.9, 1.8],
        heading_unknown: false,
        pedestrian: false,
        two_wheeler: false,
        static_object: false,
    }
}

fn drive_for(car: Actor, red: bool, seconds: f64) -> StepOutput {
    drive_under(car, red.then_some(30.0), seconds)
}

/// [`drive_for`] with a red light whose line is `red_at_m` ahead of the
/// rig, or none.
fn drive_under(car: Actor, red_at_m: Option<f64>, seconds: f64) -> StepOutput {
    let mut driver = StlDriver::new(config()).unwrap();
    let route = with_z(&straight_route(300.0, 2.0));
    let mut output = None;
    for step in 0..=((seconds / 0.1).round() as i64) {
        let mut input = context(&route, 0.0, TIME_NOW_US + step * 100_000);
        input.actors = vec![car];
        input.speed_limit_mps = 13.9;
        input.traffic_light = Some(if let Some(distance_m) = red_at_m {
            LightObservation {
                green_arrows: Default::default(),
                state: LightState::Red,
                distance_m,
            }
        } else {
            LightObservation {
                green_arrows: Default::default(),
                state: LightState::None,
                distance_m: -1.0,
            }
        });
        output = Some(driver.step(&input));
    }
    output.unwrap()
}

/// Where a parked car 3.9 m long stands, its centre, for its rear to be
/// 20 m ahead of the ego's front bumper: room to go round it from rest
/// (`PassGeometry::hold_back_m`).
fn ahead_of_bumper() -> f64 {
    config().limits.ego_front_m() + 20.0 + 1.95
}

#[test]
fn a_parked_car_is_passed_after_the_wait_on_its_free_side() {
    let wait = config().passing.wait_s;
    let before = drive_for(stopped_car(ahead_of_bumper(), 0.9, 0.0), false, wait - 0.5);
    assert_eq!(scalar(&before, "passing"), 0.0);
    let after = drive_for(stopped_car(ahead_of_bumper(), 0.9, 0.0), false, wait + 0.3);
    assert_eq!(scalar(&after, "passing"), 1.0);
    let shift = scalar(&after, "pass_shift_m");
    assert!(shift < 0.0); // to the right
    assert!(scalar(&after, "stl_pass_go") > scalar(&after, "stl_pass_stay"));
    // Far enough that, beside the car, `collision_free` holds: between the
    // two boxes, abreast of each other.
    let car = obstacle(10.0, 13.9, 0.9, 0.9, 1.0);
    let clear = box_clearance(&car, shift);
    assert!(clear >= -1e-6, "{clear}");
}

/// A parked car to go round on the right, `ahead_of_bumper()` ahead, and a
/// car coming up behind in the lane the pass moves into at 8.3 m/s, held
/// `behind_m` behind the rig origin: driven for `seconds` from rest.
fn wait_with_a_car_coming_up(behind_m: f64, seconds: f64) -> StepOutput {
    let mut driver = StlDriver::new(config()).unwrap();
    let route = with_z(&straight_route(300.0, 2.0));
    let coming = Actor {
        velocity_mps: [8.3, 0.0, 0.0],
        ..stopped_car(-behind_m, -3.2, 0.0)
    };
    let mut output = None;
    for step in 0..=((seconds / 0.1).round() as i64) {
        let mut input = context(&route, 0.0, TIME_NOW_US + step * 100_000);
        input.actors = vec![stopped_car(ahead_of_bumper(), 0.9, 0.0), coming];
        input.speed_limit_mps = 13.9;
        output = Some(driver.step(&input));
    }
    output.unwrap()
}

/// The passing rules call for going round a parked car, but a car is
/// coming up behind in the lane the pass moves into: the pass waits for
/// it, the ego keeping to its lane with the indicator on; once nothing is
/// coming it sets out.
#[test]
fn a_pass_waits_for_a_car_coming_up_in_the_lane_it_moves_into() {
    let seconds = config().passing.wait_s + 0.3;
    let waiting = wait_with_a_car_coming_up(15.0, seconds);
    assert_eq!(scalar(&waiting, "passing"), 0.0);
    assert_eq!(scalar(&waiting, "pass_way_blocked"), 1.0);
    // How long and how far ahead the way round was looked over.
    assert!(scalar(&waiting, "pass_horizon_s") > config().horizon.duration_s());
    assert!(scalar(&waiting, "pass_back_m") > 32.0);
    assert!(scalar(&waiting, "stl_pass_go") > scalar(&waiting, "stl_pass_stay"));
    assert_eq!(
        scalar(&waiting, "turn_indicator"),
        TurnIndicator::EnableRight as i32 as f64
    );
    assert!(plan_end_y(&waiting).abs() < 0.3, "{}", plan_end_y(&waiting));
    // Far enough back not to reach the ego before it is back in its lane
    // past the parked car, a plan horizon on.
    let going = wait_with_a_car_coming_up(150.0, seconds);
    assert_eq!(scalar(&going, "passing"), 1.0);
    assert!(going.scalar("pass_way_blocked").is_none());
    assert!(going.scalar("pass_horizon_s").is_none());
}

/// A pass round two cars parked one after the other, widened beside them,
/// stays the same pass when the first drops out of the group -- pulls
/// away, or goes unseen for a step: the widening it won is kept beside the
/// second. (Known by the first car's box alone, the pass was taken for a
/// new one, and its widening and stall timer started again beside the
/// second.)
#[test]
fn a_joined_pass_keeps_its_widening_when_the_first_car_drops_out() {
    let mut driver = StlDriver::new(config()).unwrap();
    let route = with_z(&straight_route(300.0, 2.0));
    // Both within `passing.reach_m` of the ego, so seen as one group
    // from the first step.
    let first = stopped_car(ahead_of_bumper() - 10.0, 0.9, 0.0);
    let second = stopped_car(ahead_of_bumper() - 2.0, 0.9, 0.0);
    let step = |driver: &mut StlDriver, k: i64, actors: Vec<Actor>| {
        let mut input = context(&route, 0.0, TIME_NOW_US + k * 100_000);
        input.actors = actors;
        input.speed_limit_mps = 13.9;
        driver.step(&input)
    };
    let steps = ((config().passing.wait_s + 0.3) / 0.1).round() as i64;
    for k in 0..steps {
        step(&mut driver, k, vec![first, second]);
    }
    let output = step(&mut driver, steps, vec![first, second]);
    assert_eq!(scalar(&output, "passing"), 1.0);
    driver.memory_mut().pass_widen_m = 0.4;
    let output = step(&mut driver, steps + 1, vec![second]);
    assert_eq!(scalar(&output, "passing"), 1.0);
    close(driver.memory().pass_widen_m, 0.4, 1e-12);
}

/// While a parked car's pass is waited out, the indicator shows the side
/// the pass will move to, so it has been on for `lane_change_lead_s` by
/// the time it sets out, and the ego stops where it waits.
#[test]
fn the_side_of_a_pass_is_signalled_while_it_waits() {
    let output = drive_for(stopped_car(ahead_of_bumper(), 0.9, 0.0), false, 0.5);
    assert_eq!(scalar(&output, "passing"), 0.0);
    assert_eq!(
        scalar(&output, "turn_indicator"),
        TurnIndicator::EnableRight as i32 as f64
    );
    assert!(scalar(&output, "lane_change_m") < -1.5);
    // And the ego is to stop where a pass from rest still takes its whole
    // shift on short of the car: an end to the route, there.
    assert!(scalar(&output, "stl_rule_stop_at_route_end") < 20.0);
}

/// The ego one lane right of its route, a car parked in the route's lane
/// ahead -- or a wall the passing rules take for one: while its pass is
/// waited out, the move across to the route is still held until the
/// indicator has been lit for `lane_change_lead_s`. (The pending pass let
/// the ego drive straight for the route, the indicator lit a step before.)
#[test]
fn a_lane_change_waits_for_its_indicator_while_a_pass_is_pending() {
    let route: Vec<P2> = (0..150).map(|i| [i as f64 * 2.0 - 4.0, 3.5]).collect();
    let car = stopped_car(ahead_of_bumper(), 3.5 + 0.9, 0.0);
    let input = |t_s: f64| {
        let mut input = context(&with_z(&route), 6.0, TIME_NOW_US + (t_s * 1e6) as i64);
        input.actors = vec![car];
        input.speed_limit_mps = 13.9;
        input
    };
    let mut driver = StlDriver::new(config()).unwrap();
    let first = driver.step(&input(0.0));
    assert_eq!(scalar(&first, "passing"), 0.0);
    assert_eq!(scalar(&first, "pass_obstacle_parked"), 1.0);
    assert_eq!(first.turn_indicator, TurnIndicator::EnableLeft);
    assert_eq!(scalar(&first, "lane_change_held"), 1.0);
    assert!(plan_end_y(&first).abs() < 0.3, "{}", plan_end_y(&first));
    let mut t = 0.0;
    while t < 2.85 {
        t += 0.1;
        let held = driver.step(&input(t));
        assert_eq!(scalar(&held, "passing"), 0.0, "at {t} s");
        assert_eq!(scalar(&held, "lane_change_held"), 1.0, "at {t} s");
        assert!(
            plan_end_y(&held).abs() < 0.3,
            "at {t} s: {}",
            plan_end_y(&held)
        );
    }
    let across = driver.step(&input(3.0));
    assert!(across.scalar("lane_change_held").is_none());
    // Across, while it stops where the pending pass waits.
    assert!(plan_end_y(&across) > 0.5, "{}", plan_end_y(&across));
}

/// A car parked on the left of the route, its rear 20 m ahead of the
/// ego's bumper, and the route turning left 28 m on: once the passing rules
/// call for going round it on the right, the way out sets out, unsignalled
/// -- the left turn's indicator is the one lit within 30 m of it
/// (`signal_<side>_lane_change`), so the right one would never have been lit
/// for `lane_change_lead_s`, and the ego stood behind the car for good
/// (AXF-NEAR-1 on Odaiba: a pedestrian at the road's edge 12 m past a
/// junction, the road on past the route's end turning left 22 m from the
/// stopped ego).
#[test]
fn a_pass_away_from_a_turn_within_30_m_sets_out_unsignalled() {
    let drive = |angle_deg: f64| {
        let mut driver = StlDriver::new(config()).unwrap();
        let route = with_z(&turn(28.0, angle_deg));
        let car = stopped_car(ahead_of_bumper(), 0.9, 0.0);
        let steps = ((config().passing.wait_s + 1.0) / 0.1).round() as i64;
        let mut output = None;
        for k in 0..=steps {
            let mut input = context(&route, 0.0, TIME_NOW_US + k * 100_000);
            input.actors = vec![car];
            input.speed_limit_mps = 13.9;
            output = Some(driver.step(&input));
        }
        output.unwrap()
    };
    let output = drive(90.0);
    assert_eq!(scalar(&output, "passing"), 1.0);
    assert!(scalar(&output, "pass_shift_m") < -config().signalling.lane_change_min_m);
    assert_eq!(output.turn_indicator, TurnIndicator::NoCommand);
    assert_eq!(
        scalar(&output, "turn_indicator"),
        TurnIndicator::EnableLeft as i32 as f64
    );
    assert!(output.scalar("lane_change_held").is_none());
    assert_eq!(scalar(&output, "lane_change_unsignalled"), 1.0);
    // The plan heads out to the right: more than a seventh of the shift on
    // by its end (the shift is 1.65 m, sized on the boxes). From rest the
    // path sets out along the ego's heading and bends from there, which
    // puts 0.32 m on by the end; the path free to set out askew put 0.42 m
    // on, its first point 1.5 mm ahead already turned 0.49 deg -- a
    // curvature of 5.5 /m, far past any full lock.
    let shift = scalar(&output, "pass_shift_m");
    assert!(
        plan_end_y(&output) < 0.15 * shift,
        "{} {shift}",
        plan_end_y(&output)
    );
}

/// An ego on its way back to its lane after going round one car is not
/// held where it is by the pending pass of the next: the hold is for a
/// move out of its lane, measured from that lane.
#[test]
fn a_pending_pass_does_not_hold_an_ego_on_its_way_back_to_its_lane() {
    let route = with_z(&straight_route(300.0, 2.0));
    let mut driver = StlDriver::new(config()).unwrap();
    // Its lane is the route's; it is 2 m right of it, coming back.
    driver.memory_mut().lane_anchor_m = Some(0.0);
    let shifted: Vec<[f64; 3]> = route.iter().map(|p| [p[0], p[1] + 2.0, p[2]]).collect();
    let mut input = context(&shifted, 6.0, TIME_NOW_US);
    input.actors = vec![stopped_car(ahead_of_bumper(), 2.0 + 0.9, 0.0)];
    input.speed_limit_mps = 13.9;
    let output = driver.step(&input);
    assert_eq!(scalar(&output, "passing"), 0.0);
    assert_eq!(scalar(&output, "pass_obstacle_parked"), 1.0);
    assert!(output.scalar("lane_change_held").is_none());
}

/// The way round a car parked 0.9 m left of the route, 10 m ahead, on the
/// right, is it clear of a car at `(x, y)` moving at `velocity`?
fn way_round_clear_of(x: f64, y: f64, velocity: P2) -> bool {
    way_round_clear_of_under(&config(), x, y, velocity)
}

/// [`way_round_clear_of`], under `config`.
fn way_round_clear_of_under(config: &StlDriverConfig, x: f64, y: f64, velocity: P2) -> bool {
    way_round_clear_seen(config, &[(x, y, velocity)], None)
}

/// The way round a car parked 0.9 m left of the route, 10 m ahead, on the
/// right, under `config`: is it clear of the cars at `(x, y)` moving at
/// `velocity`, the road seen as far as `sight` says?
fn way_round_clear_seen(
    config: &StlDriverConfig,
    cars: &[(f64, f64, P2)],
    sight: Option<&Sight>,
) -> bool {
    let config = config.clone();
    let geometry = PassGeometry::new(&config);
    let table = RouteTable::build(&straight_route(300.0, 2.0), 1.0, 120.0, 0.0).unwrap();
    let parked = Obstacle {
        boxes: vec![([12.0, 0.9], [1.0, 0.0], 3.9, 1.8)],
        ..parked_from_10_m(14.0)
    };
    let shift = pass_shift(&parked, &geometry, 0.0, &config.passing);
    assert!(shift < -1.5, "{shift}");
    let boxes: Vec<VehicleBox> = cars
        .iter()
        .map(|&(x, y, velocity)| VehicleBox {
            heading: [velocity[0].signum(), 0.0],
            ..vehicle([x, y], velocity[0].hypot(velocity[1]))
        })
        .collect();
    let velocities: Vec<P2> = cars.iter().map(|c| c.2).collect();
    // From rest, the target speed the cruise speed.
    let sweep = pass_sweep_from(&config, 0.0, 14.0);
    way_round_is_clear(
        &boxes,
        &velocities,
        &table,
        0.0,
        Some(&parked),
        shift,
        &sweep,
        &geometry,
        &config.passing,
        sight,
    )
}

#[test]
fn the_way_round_is_clear_only_of_traffic_that_stays_out_of_it() {
    // Coming up behind in the lane the pass moves into, or the other way
    // along it: in the way.
    assert!(!way_round_clear_of(-20.0, -3.2, [8.3, 0.0]));
    assert!(!way_round_clear_of(40.0, -3.2, [-8.3, 0.0]));
    // Too far behind to reach the ego before it is back in its lane, or
    // already past the parked car going away: clear.
    assert!(way_round_clear_of(-120.0, -3.2, [8.3, 0.0]));
    assert!(way_round_clear_of(25.0, -3.2, [8.3, 0.0]));
    // On the other side, or behind the ego in its own lane: not where the
    // pass goes.
    assert!(way_round_clear_of(-20.0, 3.2, [8.3, 0.0]));
    assert!(way_round_clear_of(-12.0, 0.0, [8.3, 0.0]));
    // Standing still in the lane the pass moves into, or creeping through
    // it the other way slower than counts as moving: in the way all the
    // same -- nothing else looks for it there, and the ego would go round
    // into it. Standing on the other side, or short of where the ego can
    // get to, it is not.
    assert!(!way_round_clear_of(20.0, -3.2, [0.0, 0.0]));
    assert!(!way_round_clear_of(40.0, -3.2, [-0.2, 0.0]));
    assert!(way_round_clear_of(20.0, 3.2, [0.0, 0.0]));
    assert!(way_round_clear_of(-20.0, -3.2, [0.0, 0.0]));
}

/// A car coming the other way 5 m right of the route leaves a pass round
/// the parked car more than a metre abreast; but it is in the lane the pass
/// moves into, and holds the pass up within `passing.oncoming_gap_m`. A car
/// going the same way there does not: it is behind or ahead of the ego,
/// and `collision_free`'s.
#[test]
fn oncoming_traffic_in_the_lane_a_pass_moves_into_holds_it_up() {
    let mut config = config();
    assert!(config.passing.oncoming_gap_m > 0.0);
    assert!(!way_round_clear_of_under(&config, 40.0, -5.0, [-8.3, 0.0]));
    assert!(way_round_clear_of_under(&config, 25.0, -5.0, [8.3, 0.0]));
    // Past it, going away: clear.
    assert!(way_round_clear_of_under(&config, -30.0, -5.0, [-8.3, 0.0]));
    // Without the gap, only a box forecast within the clearance is.
    config.passing.oncoming_gap_m = 0.0;
    assert!(way_round_clear_of_under(&config, 40.0, -5.0, [-8.3, 0.0]));
    assert!(!way_round_clear_of_under(&config, 40.0, -3.2, [-8.3, 0.0]));
}

/// A car parked 0.9 m left of the route, from 10 m ahead to `front_m`.
fn parked_from_10_m(front_m: f64) -> Obstacle {
    obstacle(10.0, front_m, 0.9, 0.9, 1.0)
}

/// How long and how far going round a car parked from 10 m ahead to
/// `front_m` keeps an ego starting at `speed` out of its lane, the target
/// speed `config`'s cruise speed.
fn pass_sweep_from(config: &StlDriverConfig, speed: f64, front_m: f64) -> PassSweep {
    let geometry = PassGeometry::new(config);
    let target = config.cruise_speed_mps;
    let back = pass_back_m(
        config,
        &geometry,
        0.0,
        &parked_from_10_m(front_m),
        speed,
        target,
    );
    PassSweep::new(config, 0.0, back, speed, target)
}

#[test]
fn the_way_round_is_looked_over_until_the_ego_is_back_in_its_lane() {
    let config = config();
    let geometry = PassGeometry::new(&config);
    let plan_s = config.horizon.duration_s();
    // From rest: back in its lane once its rear is past the car and its
    // plans have settled back onto the route, as far on as a plan settles
    // at the speed the ego can have there -- speeding up as fast as a plan
    // may -- in a plan horizon: short of the 32 m (8 m/s x 4 s) it settles
    // over at the cruise speed. Got to speeding up at the pace to the
    // cruise speed; and a plan horizon on, as far as its plans see.
    let sweep = pass_sweep_from(&config, 0.0, 14.0);
    let let_go = 14.0 + geometry.ego_rear_m;
    let there = (2.0 * config.limits.plan_accel_envelope().1 * let_go).sqrt();
    assert!(there < config.cruise_speed_mps, "{there}");
    let back = let_go + there * plan_s;
    close(sweep.back_m, back, 1e-12);
    // Rolling up at the cruise speed, it settles over the 32 m.
    close(
        pass_sweep_from(&config, 8.0, 14.0).back_m,
        let_go + 32.0,
        1e-12,
    );
    let pace = config.limits.pace_accel_mps2;
    let ramp_s = 8.0 / pace;
    let ramp_m = 0.5 * pace * ramp_s * ramp_s;
    close(
        sweep.horizon_s,
        ramp_s + (back - ramp_m) / 8.0 + plan_s,
        1e-9,
    );
    // Well over the plan horizon it used to look over.
    assert!(sweep.horizon_s > 2.0 * plan_s, "{}", sweep.horizon_s);
    // Under way, or with less to get past, sooner.
    assert!(pass_sweep_from(&config, 5.0, 14.0).horizon_s < sweep.horizon_s);
    assert!(pass_sweep_from(&config, 0.0, 12.0).horizon_s < sweep.horizon_s);
    assert!(pass_sweep_from(&config, 0.0, 20.0).horizon_s > sweep.horizon_s);
    // At a standstill imposed on it, the ego is reckoned to creep round.
    let mut stopped = config.clone();
    stopped.cruise_speed_mps = 0.0;
    let held = pass_sweep_from(&stopped, 0.0, 14.0);
    assert!(held.horizon_s.is_finite() && held.horizon_s > sweep.horizon_s);
    // Where the ego can have got by a time: from where it is, as fast as a
    // plan may go, and no farther than back in its lane.
    close(sweep.reach_m(0.0), 0.0, 1e-12);
    assert!(sweep.reach_m(2.0) > 0.0 && sweep.reach_m(2.0) < 4.0 + 1e-9);
    close(sweep.reach_m(sweep.horizon_s), back, 1e-12);
    // The numbers `docs/RULES.md` quotes, with the default settings: about
    // 12.3 s looked over, and a 4.6 m car's centre held within about 53 m
    // ahead (the band's 49.8 m -- to the ego's front bumper and
    // `collision_margin_m` -- half the car and `collision_margin_m`).
    close(sweep.horizon_s, 12.35, 0.05);
    close(back + geometry.ego_ahead_m, 49.8, 0.1);
    close(
        back + geometry.ego_ahead_m + 2.3 + config.limits.clearance_m(),
        52.7,
        0.1,
    );
}

#[test]
fn traffic_further_off_than_a_plan_horizon_can_still_block_the_way_round() {
    // 8 m/s from 100 m: more than 4 s off the parked car, but it reaches
    // the ego while the ego is still out of its lane.
    assert!(!way_round_clear_of(100.0, -3.2, [-8.0, 0.0]));
    // From 200 m it does not; faster, it does again.
    assert!(way_round_clear_of(200.0, -3.2, [-8.0, 0.0]));
    assert!(!way_round_clear_of(200.0, -3.2, [-13.9, 0.0]));
    // The same for a car coming up behind in the lane the pass moves into.
    assert!(!way_round_clear_of(-100.0, -3.2, [13.9, 0.0]));
    assert!(way_round_clear_of(-200.0, -3.2, [13.9, 0.0]));
}

/// How far ahead the way round a car parked from 10 m ahead has to be
/// seen, from rest (#3721): its band's far end, half an unseen car and the
/// clearance, and as far as a car at `unseen_speed_mps` comes over the
/// sweep.
#[test]
fn the_sight_a_pass_needs_is_its_band_and_how_far_unseen_traffic_comes() {
    let config = config();
    let geometry = PassGeometry::new(&config);
    let sweep = pass_sweep_from(&config, 0.0, 14.0);
    let band_m = sweep.reach_m(sweep.horizon_s) + geometry.ego_ahead_m;
    close(
        sweep.sight_needed_m(&geometry, 0.0),
        band_m + geometry.collision_margin_m + UNSEEN_HALF_LENGTH_M,
        1e-12,
    );
    close(
        sweep.sight_needed_m(&geometry, 10.0) - sweep.sight_needed_m(&geometry, 0.0),
        10.0 * sweep.horizon_s,
        1e-9,
    );
    // The numbers `docs/RULES.md` quotes: about 225 m at 13.9 m/s, within
    // the default `actor_horizon_m` of 300 m and beyond the 150 m it was;
    // about 156 m at 8.33 m/s (30 km/h), beyond 150 m too.
    let at_50_kmh = sweep.sight_needed_m(&geometry, 13.9);
    close(at_50_kmh, 224.6, 1.0);
    assert!(at_50_kmh < 300.0 && at_50_kmh > 150.0, "{at_50_kmh}");
    let at_30_kmh = sweep.sight_needed_m(&geometry, 8.33);
    close(at_30_kmh, 155.8, 1.0);
    assert!(at_30_kmh > 150.0, "{at_30_kmh}");
    // Waiting where a pass from rest still takes its whole shift on
    // (`hold_back_m`, about 24 m behind a 4.6 m car's rear with the
    // default settings), the ego has farther to go: about 268 m at
    // 13.9 m/s, beyond 250 m but within the 300 m default, and 189 m at
    // 8.33 m/s. Rolling up
    // at the cruise speed, it is out of the lane for less: about 231 m at
    // 13.9 m/s.
    let defaults = common::ego_config();
    let geometry = PassGeometry::new(&defaults);
    let car = Obstacle {
        boxes: vec![([32.3, 0.9], [1.0, 0.0], 4.6, 1.8)],
        ..obstacle(30.0, 34.6, 0.9, 0.9, 1.0)
    };
    let station0 = car.rear_m - geometry.hold_back_m(&car, &defaults.passing);
    close(car.rear_m - station0, 23.7, 0.1);
    let cruise = defaults.cruise_speed_mps;
    let back = pass_back_m(&defaults, &geometry, station0, &car, 0.0, cruise);
    let waiting = PassSweep::new(&defaults, station0, back, 0.0, cruise);
    let waiting_50_kmh = waiting.sight_needed_m(&geometry, 13.9);
    close(waiting_50_kmh, 268.0, 1.0);
    assert!(
        waiting_50_kmh > 250.0 && waiting_50_kmh < 300.0,
        "{waiting_50_kmh}"
    );
    close(waiting.sight_needed_m(&geometry, 8.33), 188.6, 1.0);
    let back = pass_back_m(&defaults, &geometry, station0, &car, cruise, cruise);
    let rolling = PassSweep::new(&defaults, station0, back, cruise, cruise);
    let at_speed = rolling.sight_needed_m(&geometry, 13.9);
    close(at_speed, 231.3, 1.0);
    assert!(at_speed < 300.0, "{at_speed}");
}

/// Waiting where a pass from rest still takes its whole shift on, with
/// the default settings, on a 50 km/h road and nothing reported: the
/// default `actor_horizon_m` of 300 m covers the way round and the pass
/// sets out; 250 m would not, and it would wait for good (#3721).
#[test]
fn the_default_actor_range_covers_a_pass_from_where_the_ego_waits() {
    let defaults = common::ego_config();
    let geometry = PassGeometry::new(&defaults);
    let table = RouteTable::build(&straight_route(300.0, 2.0), 1.0, 120.0, 0.0).unwrap();
    let car = Obstacle {
        boxes: vec![([32.3, 0.9], [1.0, 0.0], 4.6, 1.8)],
        ..obstacle(30.0, 34.6, 0.9, 0.9, 1.0)
    };
    let station0 = car.rear_m - geometry.hold_back_m(&car, &defaults.passing);
    let limit = 13.9;
    let target = defaults.target_speed_mps(limit, None);
    let back = pass_back_m(&defaults, &geometry, station0, &car, 0.0, target);
    let sweep = PassSweep::new(&defaults, station0, back, 0.0, target);
    let shift = pass_shift(&car, &geometry, 0.0, &defaults.passing);
    let clear = |range_m: f64| {
        let sight = Sight {
            range_m,
            unseen_speed_mps: defaults.unseen_traffic_speed_mps(limit),
            same_way: false,
        };
        way_round_is_clear(
            &[],
            &[],
            &table,
            0.0,
            Some(&car),
            shift,
            &sweep,
            &geometry,
            &defaults.passing,
            Some(&sight),
        )
    };
    assert!(clear(300.0));
    assert!(!clear(250.0));
}

/// Unseen traffic comes at the posted limit; where the road gives none
/// (0), as fast as the driver itself would go without one.
#[test]
fn unseen_traffic_comes_at_the_limit_or_the_fastest_the_ego_would_go() {
    let mut config = config();
    close(config.unseen_traffic_speed_mps(8.33), 8.33, 1e-12);
    let fallback = config
        .cruise_speed_mps
        .max(config.limits.default_speed_limit_mps);
    close(config.unseen_traffic_speed_mps(0.0), fallback, 1e-12);
    close(config.unseen_traffic_speed_mps(f64::NAN), fallback, 1e-12);
    close(config.unseen_traffic_speed_mps(-3.0), fallback, 1e-12);
    close(config.unseen_traffic_speed_mps(0.0), 13.9, 1e-12);
    config.cruise_speed_mps = 20.0;
    close(config.unseen_traffic_speed_mps(0.0), 20.0, 1e-12);
}

/// The issue's case (#3721): an oncoming car at 13.9 m/s from 200 m, the
/// runtime reporting road users within 150 m. The car is not reported,
/// and the road beyond 150 m is not known to be empty: the pass waits.
/// Seeing 250 m (the issue's figure), the car is reported, and holds the pass as any oncoming
/// car does; gone, the way round is clear. Told no range, the driver
/// counts the unseen road as empty, as it did before.
#[test]
fn a_pass_waits_while_the_road_it_needs_is_beyond_the_actor_range() {
    let config = config();
    let limit = 13.9;
    let seen = |range_m: f64| Sight {
        range_m,
        unseen_speed_mps: config.unseen_traffic_speed_mps(limit),
        same_way: false,
    };
    let oncoming = (200.0, -3.2, [-13.9, 0.0]);
    // Within 150 m nothing is reported: held for the unseen road.
    assert!(!way_round_clear_seen(&config, &[], Some(&seen(150.0))));
    // Told no range, the same empty report reads as a clear way round.
    assert!(way_round_clear_seen(&config, &[], None));
    // Within 250 m the car is reported and holds the pass itself: the
    // range alone would not.
    assert!(way_round_clear_seen(&config, &[], Some(&seen(250.0))));
    assert!(!way_round_clear_seen(
        &config,
        &[oncoming],
        Some(&seen(250.0))
    ));
    assert!(!way_round_clear_seen(&config, &[oncoming], None));
    // A speed limit of 0 (unknown) assumes the driver's own fallback, 13.9
    // m/s by default: held within 150 m as well.
    let unknown = Sight {
        range_m: 150.0,
        unseen_speed_mps: config.unseen_traffic_speed_mps(0.0),
        same_way: false,
    };
    assert!(!way_round_clear_seen(&config, &[], Some(&unknown)));
    // On a 30 km/h road the 156 m needed is beyond 150 m, within 160 m;
    // on a 20 km/h one, within 150 m.
    let slow = |range_m: f64, limit_mps: f64| Sight {
        range_m,
        unseen_speed_mps: config.unseen_traffic_speed_mps(limit_mps),
        same_way: false,
    };
    assert!(!way_round_clear_seen(
        &config,
        &[],
        Some(&slow(150.0, 8.33))
    ));
    assert!(way_round_clear_seen(&config, &[], Some(&slow(160.0, 8.33))));
    assert!(way_round_clear_seen(&config, &[], Some(&slow(150.0, 5.56))));
}

/// A parked car the passing rules call for going round, nothing else
/// reported, the runtime saying it reports road users within `range_m`
/// (`None`: says nothing), driven from rest for longer than the wait.
fn pass_with_actor_range(range_m: Option<f64>, speed_limit_mps: f64) -> StepOutput {
    pass_with_lanes_beside(range_m, speed_limit_mps, None)
}

/// [`pass_with_actor_range`], the map saying the lanes beside every route
/// waypoint's run `beside` (`[left, right]`), when given.
fn pass_with_lanes_beside(
    range_m: Option<f64>,
    speed_limit_mps: f64,
    beside: Option<[Option<LaneBeside>; 2]>,
) -> StepOutput {
    let mut driver = StlDriver::new(config()).unwrap();
    let route = with_z(&straight_route(300.0, 2.0));
    let seconds = config().passing.wait_s + 0.3;
    let mut output = None;
    for step in 0..=((seconds / 0.1).round() as i64) {
        let mut input = context(&route, 0.0, TIME_NOW_US + step * 100_000);
        input.actors = vec![stopped_car(ahead_of_bumper(), 0.9, 0.0)];
        input.speed_limit_mps = speed_limit_mps;
        input.actor_range_m = range_m;
        if let Some(beside) = beside {
            input.lanes_beside = vec![beside; route.len()];
        }
        output = Some(driver.step(&input));
    }
    output.unwrap()
}

/// Through a whole policy step: a pass the reported range does not cover
/// waits, reporting how far it needs to see and how far it does; one it
/// covers sets out, and so does one the runtime gives no range for, or an
/// infinite one.
#[test]
fn a_policy_pass_waits_for_the_sight_it_needs() {
    let held = pass_with_actor_range(Some(150.0), 13.9);
    assert_eq!(scalar(&held, "passing"), 0.0);
    assert_eq!(scalar(&held, "pass_way_blocked"), 1.0);
    assert_eq!(scalar(&held, "pass_sight_range_m"), 150.0);
    let needed = scalar(&held, "pass_sight_needed_m");
    assert!(needed > 150.0, "{needed}");
    // Next to how long and how far the way round is looked over.
    let horizon_s = scalar(&held, "pass_horizon_s");
    assert!(needed > 13.9 * horizon_s, "{needed} {horizon_s}");
    // Seeing as far as it needs, it sets out.
    let going = pass_with_actor_range(Some(needed + 1.0), 13.9);
    assert_eq!(scalar(&going, "passing"), 1.0);
    assert!(going.scalar("pass_sight_needed_m").is_none());
    // Told no range, or an unbounded one, it sets out as it always did.
    for range_m in [None, Some(f64::INFINITY), Some(f64::NAN)] {
        let output = pass_with_actor_range(range_m, 13.9);
        assert_eq!(scalar(&output, "passing"), 1.0, "{range_m:?}");
        assert!(output.scalar("pass_way_blocked").is_none());
    }
    // A speed limit of 0 reckons unseen traffic at the fallback.
    let unknown = pass_with_actor_range(Some(150.0), 0.0);
    assert_eq!(scalar(&unknown, "passing"), 0.0);
    close(scalar(&unknown, "pass_sight_needed_m"), needed, 1e-9);
}

/// Into a lane that runs the route's way, no one may lawfully come the
/// other way: the way round is seen far enough when an unseen road user
/// coming up behind in it at the unseen speed could not reach the band's
/// back end (the ego's rear, which stays put: a pass may stop out in the
/// next lane) within the time looked over, and one going the route's way
/// ahead, at a speed of 0 or more, could not reach its far end.
#[test]
fn into_a_lane_that_runs_the_route_way_the_sight_needed_is_behind_as_well_as_ahead() {
    let config = config();
    let geometry = PassGeometry::new(&config);
    let sweep = pass_sweep_from(&config, 0.0, 14.0);
    close(
        sweep.sight_behind_m(&geometry, 0.0),
        geometry.ego_behind_m + geometry.collision_margin_m + UNSEEN_HALF_LENGTH_M,
        1e-12,
    );
    close(
        sweep.sight_behind_m(&geometry, 10.0) - sweep.sight_behind_m(&geometry, 0.0),
        10.0 * sweep.horizon_s,
        1e-9,
    );
    // Behind, the band does not reach on as it does ahead: the reach ahead
    // less the rear overhang shorter.
    let (from_m, to_m) = sweep.band_m(&geometry);
    close(from_m, -geometry.ego_behind_m, 1e-12);
    close(
        sweep.sight_needed_m(&geometry, 13.9) - sweep.sight_behind_m(&geometry, 13.9),
        to_m - from_m - 2.0 * geometry.ego_behind_m,
        1e-9,
    );
    let sight = |same_way: bool| Sight {
        range_m: 300.0,
        unseen_speed_mps: 13.9,
        same_way,
    };
    // Not known to run the route's way: coming the other way, as before.
    close(
        sight(false).needed_m(&sweep, &geometry),
        sweep.sight_needed_m(&geometry, 13.9),
        1e-12,
    );
    // Running it: the farther of behind at the unseen speed and ahead at 0.
    let same = sight(true).needed_m(&sweep, &geometry);
    close(
        same,
        sweep
            .sight_behind_m(&geometry, 13.9)
            .max(sweep.sight_needed_m(&geometry, 0.0)),
        1e-12,
    );
    close(same, sweep.sight_behind_m(&geometry, 13.9), 1e-12);
    // The number `docs/RULES.md` quotes: about 176 m at 13.9 m/s, where
    // the other way it is about 225 m.
    close(same, 176.3, 1.0);
    // With no unseen speed to speak of, ahead is the farther.
    let still = Sight {
        unseen_speed_mps: 0.0,
        ..sight(true)
    };
    close(
        still.needed_m(&sweep, &geometry),
        sweep.sight_needed_m(&geometry, 0.0),
        1e-12,
    );
    // A range between the two: covered into a lane that runs the route's
    // way, not into one that may not.
    let between = |same_way: bool| Sight {
        range_m: 0.5 * (same + sweep.sight_needed_m(&geometry, 13.9)),
        ..sight(same_way)
    };
    assert!(between(true).covers(&sweep, &geometry));
    assert!(!between(false).covers(&sweep, &geometry));
    let short = Sight {
        range_m: same - 1.0,
        ..sight(true)
    };
    assert!(!short.covers(&sweep, &geometry));
}

/// The lane beside runs the route's way over a stretch only where every
/// waypoint on it, and the ones either side, say so on that side.
#[test]
fn a_lane_runs_the_route_way_only_where_every_waypoint_along_the_band_says_so() {
    use LaneBeside::{Opposite, Same};
    let stations: Vec<f64> = (0..11).map(|i| 10.0 * i as f64).collect();
    let right_same = vec![[Some(Opposite), Some(Same)]; stations.len()];
    // On the right (negative side): the same way; on the left: not.
    assert!(runs_the_route_way(&right_same, &stations, -1.0, -3.0, 55.0));
    assert!(!runs_the_route_way(&right_same, &stations, 1.0, -3.0, 55.0));
    // No side, or `beside` of another length, or none: not known.
    assert!(!runs_the_route_way(&right_same, &stations, 0.0, -3.0, 55.0));
    assert!(!runs_the_route_way(
        &right_same[1..],
        &stations,
        -1.0,
        -3.0,
        55.0
    ));
    assert!(!runs_the_route_way(&[], &stations, -1.0, -3.0, 55.0));
    // Past the route's end, nothing is said.
    assert!(!runs_the_route_way(
        &right_same,
        &stations,
        -1.0,
        -3.0,
        101.0
    ));
    // One waypoint saying the other way, or nothing, within the stretch or
    // the first one past it: not the same way. Past that, it does not count.
    for (i, says) in [(3, Some(Opposite)), (4, None), (6, Some(Opposite))] {
        let mut beside = right_same.clone();
        beside[i][1] = says;
        assert!(
            !runs_the_route_way(&beside, &stations, -1.0, -3.0, 55.0),
            "{i}"
        );
    }
    let mut beside = right_same.clone();
    beside[7][1] = Some(Opposite);
    assert!(runs_the_route_way(&beside, &stations, -1.0, -3.0, 55.0));
    // The last waypoint before the stretch counts, the ones before it not.
    let mut beside = right_same.clone();
    beside[1][1] = None;
    assert!(!runs_the_route_way(&beside, &stations, -1.0, 15.0, 55.0));
    assert!(runs_the_route_way(&beside, &stations, -1.0, 20.0, 55.0));
}

/// Through a whole policy step: a pass round a car parked on the left
/// goes right, and the runtime reports road users a little short of what
/// the way round needs seen for one coming the other way. Into a lane the
/// map says runs the route's way it sets out; into one it says runs the
/// other way, or says nothing of, or where only the lane on the other side
/// runs the route's way, it waits as before.
#[test]
fn a_policy_pass_into_a_lane_that_runs_the_route_way_needs_less_sight() {
    use LaneBeside::{Opposite, Same};
    let held = pass_with_actor_range(Some(150.0), 13.9);
    let oncoming_m = scalar(&held, "pass_sight_needed_m");
    let range = Some(oncoming_m - 1.0);
    let going = pass_with_lanes_beside(range, 13.9, Some([Some(Opposite), Some(Same)]));
    assert_eq!(scalar(&going, "passing"), 1.0);
    for beside in [
        None,
        Some([Some(Opposite), Some(Opposite)]),
        Some([Some(Same), None]),
        Some([None, None]),
    ] {
        let output = pass_with_lanes_beside(range, 13.9, beside);
        assert_eq!(scalar(&output, "passing"), 0.0, "{beside:?}");
        close(scalar(&output, "pass_sight_needed_m"), oncoming_m, 1e-9);
    }
    // Seeing less than it needs behind, it waits too, and says how far.
    let short = pass_with_lanes_beside(Some(100.0), 13.9, Some([None, Some(Same)]));
    assert_eq!(scalar(&short, "passing"), 0.0);
    let behind_m = scalar(&short, "pass_sight_needed_m");
    assert!(behind_m > 100.0 && behind_m < oncoming_m, "{behind_m}");
    let enough = pass_with_lanes_beside(Some(behind_m), 13.9, Some([None, Some(Same)]));
    assert_eq!(scalar(&enough, "passing"), 1.0);
}

/// `lanes_beside` is read from the step's JSON: `same`, `opposite` or
/// `null` on each side.
#[test]
fn lanes_beside_is_read_from_the_steps_json() {
    let input: StepInput = serde_json::from_value(serde_json::json!({
        "time_now_us": 0,
        "lanes_beside": [["same", null], [null, "opposite"]],
    }))
    .unwrap();
    assert_eq!(
        input.lanes_beside,
        vec![
            [Some(LaneBeside::Same), None],
            [None, Some(LaneBeside::Opposite)]
        ]
    );
    let bad = serde_json::from_value::<StepInput>(serde_json::json!({
        "time_now_us": 0,
        "lanes_beside": [["sideways", null]],
    }));
    assert!(bad.is_err());
}

/// `actor_range_m` is read from the step's JSON, as `"inf"` too, and is
/// optional.
#[test]
fn the_actor_range_is_read_from_the_step_input() {
    let base = serde_json::json!({"time_now_us": 0});
    let read = |extra: serde_json::Value| -> StepInput {
        let mut value = base.clone();
        if let serde_json::Value::Object(fields) = extra {
            value.as_object_mut().unwrap().extend(fields);
        }
        serde_json::from_value(value).unwrap()
    };
    assert_eq!(read(serde_json::json!({})).actor_range(), None);
    assert_eq!(
        read(serde_json::json!({"actor_range_m": null})).actor_range(),
        None
    );
    assert_eq!(
        read(serde_json::json!({"actor_range_m": 250.0})).actor_range(),
        Some(250.0)
    );
    assert_eq!(
        read(serde_json::json!({"actor_range_m": "inf"})).actor_range(),
        None
    );
    assert_eq!(
        read(serde_json::json!({"actor_range_m": -1.0})).actor_range(),
        Some(0.0)
    );
}

/// A pedestrian-sized obstacle standing still `offset_m` left of the
/// route's centre, along it.
fn pedestrian(offset_m: f64) -> Obstacle {
    Obstacle {
        boxes: vec![([0.0, 0.0], [1.0, 0.0], 0.33, 0.33)],
        keeps_to_lights: false,
        ..obstacle(20.0, 20.33, offset_m, 0.165, 1.0)
    }
}

/// The clearance `collision_free` measures between an ego driving `shift`
/// off the route and `obstacle`, abreast of it: between the sides of their
/// boxes, less the collision margin.
fn box_clearance(obstacle: &Obstacle, shift: f64) -> f64 {
    let config = config();
    (obstacle.offset_m - shift).abs()
        - config.limits.ego_width_m / 2.0
        - obstacle.half_width_m
        - config.limits.clearance_m()
}

#[test]
fn the_shift_round_a_pedestrian_keeps_collision_free_clear() {
    let config = config();
    let geometry = PassGeometry::new(&config);
    let ped = pedestrian(1.1);
    let shift = pass_shift(&ped, &geometry, 0.0, &config.passing);
    // Golden: the ego's half width (1.0 m), the pedestrian's (0.165 m, its
    // own box, not floored) and the 0.6 m margin -- the boxes
    // `collision_free` measures, and nothing round them.
    close(shift, 1.1 - 1.765, 1e-12);
    close(box_clearance(&ped, shift), 0.0, 1e-12);
    // The edge-to-edge gap is the collision margin: more than the side
    // margin asks for.
    let gap = (1.1 - shift) - 1.0 - 0.165;
    close(gap, config.limits.clearance_m(), 1e-12);
    assert!(gap > config.passing.side_margin_m, "{gap}");
    assert!(is_parked(&ped, &geometry, &config.passing));
}

#[test]
fn the_side_margin_is_the_edge_to_edge_gap_of_a_pass() {
    let mut config = config();
    config.passing.side_margin_m = 1.0;
    let geometry = PassGeometry::new(&config);
    let ped = pedestrian(1.1);
    let shift = pass_shift(&ped, &geometry, 0.0, &config.passing);
    close((1.1 - shift) - 1.0 - 0.165, 1.0, 1e-12);
    close(
        box_clearance(&ped, shift),
        1.0 - config.limits.clearance_m(),
        1e-12,
    );
}

#[test]
fn a_stalled_pass_widens_its_shift() {
    let config = config();
    let ped = pedestrian(1.1);
    let geometry = PassGeometry::new(&config);
    let shift = pass_shift(&ped, &geometry, 0.0, &config.passing);
    let wider = pass_shift(&ped, &geometry, 0.4, &config.passing);
    close(wider, shift - 0.4, 1e-12);
}

#[test]
fn what_holds_the_ego_up_is_an_obstacle_though_the_boxes_clear() {
    // 1.3 m off the centre, the pedestrian's side is 0.135 m clear of the
    // ego's; but `collision_free` cannot hold beside it, and it is followed.
    let person = |y: f64| VehicleBox {
        length_m: 0.33,
        width_m: 0.33,
        ..vehicle([12.0, y], 0.0)
    };
    close(find(person(1.3)).unwrap().offset_m, 1.3, 1e-9);
    close(find(person(-1.3)).unwrap().offset_m, -1.3, 1e-9);
    assert!(find(person(2.5)).is_none());
}

#[test]
fn a_car_queued_in_the_middle_of_the_lane_is_not_passed() {
    let output = drive_for(
        stopped_car(ahead_of_bumper(), 0.0, 0.0),
        false,
        config().passing.wait_s + 1.0,
    );
    assert_eq!(scalar(&output, "passing"), 0.0);
}

#[test]
fn a_car_waiting_at_a_red_light_is_not_passed() {
    let output = drive_for(
        stopped_car(ahead_of_bumper(), 0.9, 0.0),
        true,
        config().passing.wait_s + 1.0,
    );
    assert_eq!(scalar(&output, "passing"), 0.0);
}

/// A pedestrian standing still at the lane's edge is no road user a red
/// light holds: it is gone round, the line far enough on for the ego to be
/// past it before it stops there. With the line just past the pedestrian,
/// the ego would stop at it beside the pedestrian, and waits. The same box
/// reported as a vehicle may be queued at the light, and is waited behind
/// as long as it is red.
#[test]
fn a_pedestrian_short_of_a_red_light_is_passed_with_room_beyond_it() {
    let front = config().limits.ego_front_m();
    let (size, at) = (0.37, front + 10.0 + 0.185);
    let pedestrian = Actor {
        size_m: [size, size],
        pedestrian: true,
        ..stopped_car(at, 0.9, 0.0)
    };
    let wait = config().passing.wait_s + 1.0;
    let output = drive_under(pedestrian, Some(80.0), wait);
    assert_eq!(scalar(&output, "passing"), 1.0);
    let output = drive_under(pedestrian, Some(at + front), wait);
    assert_eq!(scalar(&output, "passing"), 0.0);
    let car = Actor {
        pedestrian: false,
        ..pedestrian
    };
    let output = drive_under(car, Some(80.0), wait);
    assert_eq!(scalar(&output, "passing"), 0.0);
    let output = drive_under(car, None, wait);
    assert_eq!(scalar(&output, "passing"), 1.0);
}

#[test]
fn a_car_stopped_across_our_path_is_not_passed() {
    let output = drive_for(
        stopped_car(ahead_of_bumper(), 0.9, 70.0),
        false,
        config().passing.wait_s + 1.0,
    );
    assert_eq!(scalar(&output, "passing"), 0.0);
}

#[test]
fn a_car_whose_heading_is_unknown_is_not_passed() {
    // Its pose holds a stand-in heading along the lane: the lane could as
    // well lie across it, and then it is stopped across our path (#3630).
    let car = Actor {
        heading_unknown: true,
        ..stopped_car(ahead_of_bumper(), 0.9, 0.0)
    };
    let output = drive_for(car, false, config().passing.wait_s + 1.0);
    assert_eq!(scalar(&output, "passing"), 0.0);
}

#[test]
fn the_ego_pulls_away_from_beside_a_vehicle_stopped_in_the_next_lane() {
    let output = drive_for(
        stopped_car(config().limits.ego_front_m() - 1.0, 2.6, 0.0),
        false,
        0.5,
    );
    assert!(scalar(&output, "plan_mean_speed_mps") > 0.5);
}

#[test]
fn the_ego_drives_on_past_a_car_of_unknown_heading_wholly_beside_the_lane() {
    // Followed whenever it could reach into the lane at some heading (#3651),
    // but not when even its diagonal leaves it beside the lane.
    let side = 3.9_f64.hypot(1.8);
    let offset = config().limits.lead_capture_half_width_m + side / 2.0 + 0.3;
    let car = Actor {
        size_m: [side, side],
        heading_unknown: true,
        ..stopped_car(15.0, offset, 0.0)
    };
    let output = drive_for(car, false, 0.5);
    // Captured as the lead, it would hold the plan to about 1 m/s.
    assert!(scalar(&output, "plan_mean_speed_mps") > 2.0);
}

fn obstacle(
    rear_m: f64,
    front_m: f64,
    offset_m: f64,
    half_width_m: f64,
    alignment: f64,
) -> Obstacle {
    Obstacle {
        rear_m,
        front_m,
        offset_m,
        half_width_m,
        boxes: vec![([0.0, 0.0], [1.0, 0.0], 0.0, 0.0)],
        alignment,
        rss_abreast_m: 0.0,
        max_shift_m: f64::INFINITY,
        keeps_to_lights: true,
    }
}

/// Passing geometry of boxes alone: an ego 2 m wide, 3.75 m ahead of and
/// 1 m behind its origin, and no collision margin.
fn box_geometry() -> PassGeometry {
    PassGeometry {
        ego_half_width_m: 1.0,
        ego_front_m: 3.75,
        ego_rear_m: 1.0,
        ego_ahead_m: 3.75,
        ego_behind_m: 1.0,
        collision_margin_m: 0.0,
        footprint_max_inflation_m: 0.15,
        lead_capture_half_width_m: 0.0,
        ..PassGeometry::new(&config())
    }
}

#[test]
fn parked_means_off_centre_along_the_lane_and_passable() {
    let passing = config().passing;
    let parked = |offset: f64, half_width: f64, alignment: f64| {
        is_parked(
            &obstacle(10.0, 14.0, offset, half_width, alignment),
            &box_geometry(),
            &passing,
        )
    };
    assert!(parked(0.9, 0.9, 1.0));
    assert!(parked(0.9, 0.9, -1.0)); // facing us, still along the lane
    assert!(!parked(0.1, 0.9, 1.0)); // queued in the middle
    assert!(!parked(0.9, 0.9, 60f64.to_radians().cos())); // across the lane
                                                          // Too wide to go round on a road leaving a shift of 2.5 m.
    let narrow = Obstacle {
        max_shift_m: 2.5,
        ..obstacle(10.0, 14.0, 0.5, 2.5, 1.0)
    };
    assert!(!is_parked(&narrow, &box_geometry(), &passing));
    assert!(parked(0.5, 2.5, 1.0)); // with no map saying, it is not
}

fn find(actor: VehicleBox) -> Option<Obstacle> {
    let config = config();
    let table = RouteTable::build(&straight_route(300.0, 2.0), 1.0, 120.0, 0.0).unwrap();
    find_stopped_obstacle(
        &[actor],
        &table,
        0.0,
        0.0,
        false,
        &PassGeometry::new(&config),
        &config.passing,
    )
}

fn vehicle(centre: P2, speed_mps: f64) -> VehicleBox {
    VehicleBox {
        centre,
        heading: [1.0, 0.0],
        speed_mps,
        length_m: 3.9,
        width_m: 1.8,
        heading_unknown: false,
        kind: stl_driver_core::road_users::RoadUserKind::Vehicle,
    }
}

#[test]
fn a_moving_car_is_not_an_obstacle() {
    assert!(find(vehicle([12.0, 0.9], 3.0)).is_none());
    close(find(vehicle([12.0, 0.9], 0.0)).unwrap().offset_m, 0.9, 1e-9);
}

#[test]
fn a_car_beside_the_lane_is_not_an_obstacle() {
    assert!(find(vehicle([12.0, 3.2], 0.0)).is_none());
}

#[test]
fn a_car_whose_heading_is_unknown_is_never_aligned_and_so_never_parked() {
    let known = find(vehicle([12.0, 0.9], 0.0)).unwrap();
    let unknown = find(VehicleBox {
        heading_unknown: true,
        ..vehicle([12.0, 0.9], 0.0)
    })
    .unwrap();
    close(known.alignment, 1.0, 1e-9);
    assert_eq!(unknown.alignment, 0.0);
    let geometry = PassGeometry::new(&config());
    assert!(is_parked(&known, &geometry, &config().passing));
    assert!(!is_parked(&unknown, &geometry, &config().passing));
}

/// The obstacle among stopped cars at `centres`, the ego's rig at
/// `station0_m` along a straight route, a pass `under_way` or not.
fn find_among(centres: &[P2], station0_m: f64, under_way: bool) -> Option<Obstacle> {
    let config = config();
    let table = RouteTable::build(&straight_route(300.0, 2.0), 1.0, 120.0, 0.0).unwrap();
    let actors: Vec<VehicleBox> = centres.iter().map(|c| vehicle(*c, 0.0)).collect();
    find_stopped_obstacle(
        &actors,
        &table,
        station0_m,
        0.0,
        under_way,
        &PassGeometry::new(&config),
        &config.passing,
    )
}

#[test]
fn cars_parked_one_after_the_other_on_one_side_are_one_obstacle() {
    let geometry = PassGeometry::new(&config());
    let one = find_among(&[[12.0, 0.9]], 0.0, false).unwrap();
    let shift = pass_shift(&one, &geometry, 0.0, &config().passing);
    let merge_gap = geometry.merge_gap_m(shift, shift, 0.0);
    // Each taper laid out from rest at `pace_accel_mps2`, within
    // `max_lat_accel_mps2`, and the ego's discs clear at either end.
    assert!((30.0..45.0).contains(&merge_gap), "{merge_gap}");
    // 3.9 m long: room for one car between them, for a few, and for the
    // ego to get back in between.
    for (second, joined) in [(22.0, true), (37.0, true), (62.0, false)] {
        let o = find_among(&[[12.0, 0.9], [second, 0.9]], 0.0, false).unwrap();
        close(o.rear_m, 12.0 - 1.95, 1e-9);
        let front = if joined { second } else { 12.0 };
        close(o.front_m, front + 1.95, 1e-9);
        assert_eq!(o.boxes[0].0, [12.0, 0.9]);
    }
    // Three in a row, the last beyond `reach_m` of the ego.
    let o = find_among(&[[12.0, 0.9], [22.0, 0.9], [32.0, 0.9]], 0.0, false).unwrap();
    close(o.front_m, 32.0 + 1.95, 1e-9);
    // Every one of them is gone round, the first the one it is known by.
    let centres: Vec<P2> = o.boxes.iter().map(|b| b.0).collect();
    assert_eq!(centres, [[12.0, 0.9], [22.0, 0.9], [32.0, 0.9]]);
}

#[test]
fn the_parked_car_that_needs_the_wider_shift_sizes_the_one_obstacle() {
    let passing = config().passing;
    let geometry = PassGeometry::new(&config());
    let o = find_among(&[[12.0, 0.9], [22.0, 0.5]], 0.0, false).unwrap();
    close(o.offset_m, 0.5, 1e-9);
    let alone = find_among(&[[22.0, 0.5]], 0.0, false).unwrap();
    close(
        pass_shift(&o, &geometry, 0.0, &passing),
        pass_shift(&alone, &geometry, 0.0, &passing),
        1e-9,
    );
}

#[test]
fn cars_on_either_side_or_queued_are_not_one_obstacle_with_a_parked_one() {
    for second in [[22.0, -0.9], [22.0, 0.0]] {
        let o = find_among(&[[12.0, 0.9], second], 0.0, false).unwrap();
        close(o.front_m, 12.0 + 1.95, 1e-9);
    }
    // Nor is a parked car beyond one queued in the middle of the lane.
    let o = find_among(&[[12.0, 0.0], [22.0, 0.9]], 0.0, false).unwrap();
    close(o.front_m, 12.0 + 1.95, 1e-9);
}

#[test]
fn cars_gone_round_as_one_are_held_until_the_ego_is_past_the_last() {
    let ego_rear = config().limits.ego_rear_m();
    // Past the first car's front, beside the gap.
    let o = find_among(&[[12.0, 0.9], [37.0, 0.9]], 17.0, true).unwrap();
    close(o.rear_m, 12.0 - 1.95, 1e-9);
    close(o.front_m, 37.0 + 1.95, 1e-9);
    let past = 37.0 + 1.95 + ego_rear + 0.1;
    assert!(find_among(&[[12.0, 0.9], [37.0, 0.9]], past, true).is_none());
    // One gone round on its own is let go of once the ego is past it.
    let past_one = 12.0 + 1.95 + ego_rear + 0.1;
    let o = find_among(&[[12.0, 0.9], [62.0, 0.9]], past_one, true);
    assert!(o.is_none(), "{o:?}");
}

/// A car the ego is already past starts no group before a pass is under
/// way -- a route starting beside it, say: the pass to come goes round the
/// one ahead alone, sized by it and from where the ego is.
#[test]
fn a_car_the_ego_is_past_joins_no_group_before_a_pass_is_under_way() {
    let cars = [[12.0, 0.9], [37.0, 0.9]];
    let o = find_among(&cars, 17.0, false).unwrap();
    close(o.rear_m, 37.0 - 1.95, 1e-9);
    close(o.front_m, 37.0 + 1.95, 1e-9);
    let centres: Vec<P2> = o.boxes.iter().map(|b| b.0).collect();
    assert_eq!(centres, [[37.0, 0.9]]);
    // Still beside the ego, it starts one all the same.
    let o = find_among(&cars, 12.0, false).unwrap();
    close(o.rear_m, 12.0 - 1.95, 1e-9);
    close(o.front_m, 37.0 + 1.95, 1e-9);
}

/// Two parked cars `merge_gap_m` apart are as close as can be gone round
/// one at a time: the pass round the first has given its shift all back
/// exactly where the pass round the second starts to take it on.
#[test]
fn a_pass_gives_its_shift_back_where_the_next_takes_it_on_at_the_merge_gap() {
    let config = config();
    let passing = &config.passing;
    let geometry = PassGeometry::new(&config);
    let first = obstacle(30.0, 34.0, 0.9, 0.9, 1.0);
    let shift = pass_shift(&first, &geometry, 0.0, passing);
    let at = first.front_m + geometry.merge_gap_m(shift, shift, 0.0);
    let second = obstacle(at, at + 4.0, 0.9, 0.9, 1.0);
    let end = first.front_m + geometry.run_out_m(shift, 0.0);
    let stations = [end - 0.5, end, end + 0.5];
    let off = pass_offsets(&stations, 0.0, 0.0, &first, &geometry, 0.0, passing);
    let on = pass_offsets(&stations, 0.0, 0.0, &second, &geometry, 0.0, passing);
    assert!(off[0] != 0.0 && on[0] == 0.0, "{off:?} {on:?}");
    close(off[1], 0.0, 1e-9);
    close(on[1], 0.0, 1e-9);
    assert!(off[2] == 0.0 && on[2] != 0.0, "{off:?} {on:?}");
}

/// A taper of `across` m, set out on at `v0` m/s and sped up along at
/// `pace` m/s^2: its peak curvature, and the lateral acceleration of that
/// curvature at the speed reached by its end -- as `taper_m` reckons it,
/// the sextic's curvature `A 60 u (1 - u)^2 (2 - 5 u) / L^2` peaking short
/// of where the ego is fastest.
fn taper_peaks(across: f64, v0: f64, length: f64, pace: f64) -> (f64, f64) {
    let peak = (0..=100_000)
        .map(|k| {
            let u = f64::from(k) / 100_000.0;
            (across * 60.0 * u * (1.0 - u) * (1.0 - u) * (2.0 - 5.0 * u) / (length * length)).abs()
        })
        .fold(0.0, f64::max);
    (peak, (v0 * v0 + 2.0 * pace * length) * peak)
}

/// The taper a pass takes its shift on over is as short as the limits
/// allow: no tighter than `max_curvature_per_m`, within
/// `max_lat_accel_mps2` at the speed reached along it, and at one of the
/// two exactly; longer the faster it is set out on.
#[test]
fn a_taper_is_as_short_as_the_turning_and_lateral_limits_allow() {
    let limits = config().limits;
    let (kappa, a_lat, pace) = (
        limits.max_curvature_per_m.unwrap(),
        limits.max_lat_accel_mps2,
        limits.pace_accel_mps2,
    );
    let mut last = 0.0;
    for v0 in [0.0, 2.0, 5.0, 9.6, 13.9] {
        for across in [0.3, 1.0, 2.0, 3.5] {
            let length = taper_m(across, v0, kappa, a_lat, pace);
            let (curvature, lateral) = taper_peaks(across, v0, length, pace);
            assert!(
                curvature <= kappa + 1e-9,
                "{across} m at {v0} m/s: {curvature}"
            );
            assert!(lateral <= a_lat + 1e-9, "{across} m at {v0} m/s: {lateral}");
            let tight = (curvature - kappa).abs() < 1e-6 || (lateral - a_lat).abs() < 1e-6;
            assert!(
                tight,
                "{across} m at {v0} m/s: {length} m, {curvature} {lateral}"
            );
            if across == 2.0 {
                assert!(length > last, "{length} at {v0} m/s");
                last = length;
            }
        }
    }
    close(taper_m(0.0, 9.6, kappa, a_lat, pace), 0.0, 0.0);
}

/// A parked vehicle is seen far enough off to stop, at the comfortable
/// rate, where a pass round it waits -- the whole taper from rest short of
/// it -- however fast the ego comes up; `reach_m` is only the least.
#[test]
fn a_stopped_vehicle_is_seen_in_time_to_wait_for_its_pass() {
    let config = config();
    let passing = &config.passing;
    let geometry = PassGeometry::new(&config);
    let parked = obstacle(30.0, 33.9, 0.9, 0.9, 1.0);
    let hold = geometry.hold_back_m(&parked, passing);
    let shift = pass_shift(&parked, &geometry, 0.0, passing);
    close(
        hold,
        geometry.ego_ahead_m + geometry.taper_m(shift, 0.0),
        1e-12,
    );
    for v in [0.0, 5.0, 8.0, 13.9] {
        let reach = geometry.reach_m(&parked, v, passing);
        let needed = config.limits.stopping_distance_m(v) + hold - geometry.ego_front_m;
        assert!(
            reach >= passing.reach_m && reach >= needed - 1e-9,
            "{v}: {reach}"
        );
    }
    assert!(geometry.reach_m(&parked, 13.9, passing) > passing.reach_m);
}

#[test]
fn the_shift_ramps_on_holds_alongside_and_ramps_off() {
    let passing = config().passing;
    let stations: Vec<f64> = (0..80).map(f64::from).collect();
    let offsets = pass_offsets(
        &stations,
        0.0,
        0.0,
        &obstacle(30.0, 34.0, 0.9, 0.9, 1.0),
        &box_geometry(),
        0.0,
        &passing,
    );
    let shift = 0.9 - 0.9 - (1.0 + passing.side_margin_m);
    close(offsets[0], 0.0, 1e-12);
    close(offsets[30], shift, 1e-12);
    close(offsets[34], shift, 1e-12);
    close(*offsets.last().unwrap(), 0.0, 1e-12);
    assert!(offsets[..27].windows(2).all(|w| w[1] - w[0] <= 1e-9));
}

#[test]
fn inconsistent_passing_constants_are_refused() {
    let base = Passing::default();
    for bad in [
        Passing {
            wait_s: 0.0,
            ..base.clone()
        },
        Passing {
            aside_m: -0.1,
            ..base.clone()
        },
        Passing {
            aligned_deg: 120.0,
            ..base.clone()
        },
    ] {
        assert!(bad.validate().is_err());
    }
}

#[test]
fn something_standing_off_our_path_is_no_reason_to_wait() {
    let config = config();
    let table = RouteTable::build(&straight_route(300.0, 2.0), 1.0, 120.0, 0.0).unwrap();
    let centres: Vec<Vec<P2>> = (0..config.horizon.n_steps)
        .map(|k| vec![[6.0, 3.4], [12.0, 0.0], [6.0 + 0.5 * k as f64, 3.4]])
        .collect();
    let excused = standing_aside(&centres, &[1.0, 1.0, 1.0], &table, 0.0, &config.limits);
    assert_eq!(excused, vec![1.0, 0.0, 0.0]);
}

// -- the emergency plan -------------------------------------------------------------

fn braking_distance(speed_mps: f64) -> f64 {
    let config = config();
    let decel = config.limits.emergency_decel_mps2;
    let moving_s = config.horizon.duration_s().min(speed_mps / decel);
    speed_mps * moving_s - 0.5 * decel * moving_s * moving_s
}

fn shifted(route: Vec<P2>, lead_m: f64, lateral_m: f64) -> Vec<P2> {
    route
        .into_iter()
        .map(|p| [p[0] + lead_m, p[1] + lateral_m])
        .collect()
}

fn routes() -> Vec<(&'static str, Vec<P2>)> {
    vec![
        (
            "straight, 1 cm ahead",
            shifted(straight_route(300.0, 2.0), 0.01, 0.0),
        ),
        (
            "straight, 1.4 m ahead",
            shifted(straight_route(300.0, 2.0), 1.4, 0.0),
        ),
        (
            "bend, 1 mm ahead",
            shifted(curved_route(60.0, 1.2), 0.001, 0.0),
        ),
        (
            "bend, 1.4 m ahead and 0.4 m left",
            shifted(curved_route(60.0, 1.2), 1.4, 0.4),
        ),
    ]
}

fn locate(route: &[P2]) -> (RouteTable, f64, f64) {
    let config = config();
    let table = RouteTable::build(
        route,
        config.route_table_ds_m,
        config.route_table_length_m(None),
        distance_behind_start(route, [0.0, 0.0]),
    )
    .unwrap();
    let (s, d) = table.project([0.0, 0.0]);
    (table, s, d)
}

fn brake(speed: f64, located: &(RouteTable, f64, f64)) -> Vec<PlanPoint> {
    emergency_brake_plan(
        TIME_NOW_US,
        speed,
        &config(),
        Some(&located.0),
        located.1,
        located.2,
    )
}

#[test]
fn the_emergency_plan_starts_at_the_ego_and_only_moves_forward() {
    let config = config();
    let dt = config.horizon.step_s;
    for (name, route) in routes() {
        let located = locate(&route);
        assert!(located.1 > 0.5, "{name}");
        for speed in [2.0, 10.0] {
            let plan = brake(speed, &located);
            let first_step = speed * dt - 0.5 * config.limits.emergency_decel_mps2 * dt * dt;
            close(plan[0].x.hypot(plan[0].y), first_step, 0.02);
            assert!(plan[0].x > 0.0);
            let positions: Vec<P2> = std::iter::once([0.0, 0.0])
                .chain(plan.iter().map(|p| [p.x, p.y]))
                .collect();
            let stations: Vec<f64> = positions.iter().map(|p| located.0.project(*p).0).collect();
            assert!(stations.windows(2).all(|w| w[1] - w[0] >= -1e-6), "{name}");
            assert!(stations[1] > stations[0]);
            for (k, p) in plan.iter().enumerate() {
                let step = [
                    positions[k + 1][0] - positions[k][0],
                    positions[k + 1][1] - positions[k][1],
                ];
                assert!(step[0] * p.yaw.cos() + step[1] * p.yaw.sin() >= -1e-6);
            }
            // And stops at the braking distance, the offset held.
            let (last_s, _) = located
                .0
                .project([plan.last().unwrap().x, plan.last().unwrap().y]);
            close(last_s - located.1, braking_distance(speed), 5e-3);
            for p in &plan {
                close(located.0.project([p.x, p.y]).1, located.2, 5e-3);
            }
        }
    }
}

#[test]
fn on_a_straight_route_the_stop_is_that_far_ahead_of_the_rig() {
    let located = locate(&shifted(straight_route(300.0, 2.0), 0.01, 0.0));
    for speed in [2.0, 10.0] {
        let plan = brake(speed, &located);
        close(plan.last().unwrap().x, braking_distance(speed), 1e-6);
        assert!(plan
            .iter()
            .all(|p| p.y.abs() <= 1e-9 && p.yaw.abs() <= 1e-9));
    }
}

#[test]
fn the_emergency_plan_faces_along_the_bend_and_keeps_that_at_rest() {
    let located = locate(&shifted(curved_route(60.0, 1.2), 0.001, 0.0));
    let plan = brake(10.0, &located);
    let stations: Vec<f64> = plan
        .iter()
        .map(|p| located.0.project([p.x, p.y]).0)
        .collect();
    for (p, s) in plan.iter().zip(&stations) {
        let (_, t) = located.0.frenet_to_xy(*s, 0.0);
        close(p.yaw, t[1].atan2(t[0]), 1e-3);
    }
    assert!(plan.last().unwrap().yaw > 0.05);
    let at_rest: Vec<usize> = (0..stations.len() - 1)
        .filter(|k| stations[k + 1] - stations[*k] < 1e-9)
        .collect();
    assert!(at_rest.len() > 10);
    for p in &plan[at_rest[0]..] {
        close(p.yaw, plan.last().unwrap().yaw, 1e-9);
    }
}

/// An emergency plan made at rest stands where the ego stands and points the
/// way it points (the rig's x), not along the route there: on a route at
/// 30 deg to the ego, its heading is 0 throughout.
#[test]
fn an_emergency_plan_made_at_rest_keeps_the_egos_heading() {
    let yaw = 30f64.to_radians();
    let route: Vec<P2> = (0..151)
        .map(|i| {
            [
                2.0 * i as f64 * yaw.cos() - 10.0,
                2.0 * i as f64 * yaw.sin() - 5.0,
            ]
        })
        .collect();
    let located = locate(&route);
    let plan = brake(0.0, &located);
    assert!(plan.iter().all(|p| p.yaw == 0.0), "{:?}", plan[0]);
    let first = (plan[0].x, plan[0].y);
    assert!(plan.iter().all(|p| (p.x, p.y) == first));
}

/// The policy's emergency plan, made under way while the ego is askew of its
/// route, sets out along the ego's heading and does not turn it onto the
/// route's in the first step. (Laid along the route's tangent, a bus going
/// round a parked car askew of its route was asked to turn the whole of that
/// in the stop's first step.)
#[test]
fn the_emergency_plan_sets_out_along_the_egos_heading() {
    let config = config();
    for skew_deg in [12.0f64, -12.0] {
        let yaw = skew_deg.to_radians();
        let route: Vec<P2> = (0..151)
            .map(|i| {
                let s = i as f64 - 10.0;
                [s * yaw.cos(), s * yaw.sin()]
            })
            .collect();
        let mut driver = StlDriver::new(config.clone()).unwrap();
        let mut input = context(&with_z(&route), 10.0, TIME_NOW_US);
        // A car stopped across the way, too near to stop short of.
        let ahead = config.limits.ego_front_m() + 2.0;
        input.actors = vec![stopped_car(ahead, 0.0, 90.0)];
        let output = driver.step(&input);
        assert_eq!(scalar(&output, "stl_fallback"), 1.0, "{skew_deg}");
        let plan = &output.trajectory;
        let first = plan[0].yaw;
        assert!(
            first.abs() < yaw.abs() / 4.0,
            "{skew_deg}: sets out at {first}"
        );
        assert!(plan.windows(2).all(|w| w[1].x >= w[0].x - 1e-9));
    }
}

#[test]
fn without_a_route_the_emergency_plan_brakes_straight_ahead() {
    let config = config();
    let plan = emergency_brake_plan(TIME_NOW_US, 10.0, &config, None, 0.0, 0.0);
    close(plan.last().unwrap().x, braking_distance(10.0), 1e-6);
    close(
        plan.last().unwrap().x,
        100.0 / (2.0 * config.limits.emergency_decel_mps2),
        1e-9,
    );
    assert!(plan.iter().all(|p| p.y == 0.0));
}

#[test]
fn the_hold_plan_starts_at_the_rig() {
    let config = config();
    let plan = hold_plan(TIME_NOW_US, 5.0, &config);
    assert!(0.0 < plan[0].x && plan[0].x < 5.0 * config.horizon.step_s + 1e-9);
    assert!(plan.windows(2).all(|w| w[1].x >= w[0].x));
    assert!(plan
        .iter()
        .all(|p| p.y == 0.0 && p.timestamp_us > TIME_NOW_US));
}

// -- keeping an offset on the road -----------------------------------------------------

struct Road {
    left: f64,
    right: f64,
    asked: Option<(Vec<P2>, Vec<f64>)>,
}

impl Road {
    fn new(left: f64, right: f64) -> Road {
        Road {
            left,
            right,
            asked: None,
        }
    }
}

impl RoadMap for Road {
    fn drivable_extent(
        &mut self,
        points: &[P2],
        headings: &[f64],
        _reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        self.asked = Some((points.to_vec(), headings.to_vec()));
        Ok((
            vec![self.left; points.len()],
            vec![self.right; points.len()],
        ))
    }
}

fn straight_rig(n: usize) -> Vec<[f64; 3]> {
    (0..n).map(|i| [2.0 * i as f64, 0.0, 0.0]).collect()
}

fn kept(offset: f64, road: &mut Road, anchor: Pose) -> Vec<f64> {
    offsets_on_road(
        &straight_rig(10),
        &anchor,
        &[offset; 10],
        road,
        1.0,
        0.15,
        20.0,
        2.5,
    )
    .unwrap()
}

#[test]
fn an_offset_towards_the_edge_stops_short_of_it() {
    assert!(kept(-3.5, &mut Road::new(5.25, 1.75), Pose::identity())
        .iter()
        .all(|o| (o + 0.6).abs() < 1e-9));
}

#[test]
fn an_offset_with_room_is_driven_as_asked() {
    assert!(kept(3.5, &mut Road::new(5.25, 1.75), Pose::identity())
        .iter()
        .all(|o| *o == 3.5));
}

#[test]
fn no_offset_asks_nothing_of_the_map() {
    let mut road = Road::new(5.25, 1.75);
    assert!(kept(0.0, &mut road, Pose::identity())
        .iter()
        .all(|o| *o == 0.0));
    assert!(road.asked.is_none());
}

#[test]
fn a_lane_narrower_than_the_car_keeps_the_route() {
    assert!(kept(-1.0, &mut Road::new(0.9, 0.9), Pose::identity())
        .iter()
        .all(|o| *o == 0.0));
    assert!(kept(1.0, &mut Road::new(0.9, 0.9), Pose::identity())
        .iter()
        .all(|o| *o == 0.0));
}

#[test]
fn a_route_on_no_road_the_map_knows_drives_the_offset_as_asked() {
    assert!(kept(-3.5, &mut Road::new(0.0, 0.0), Pose::identity())
        .iter()
        .all(|o| *o == -3.5));
}

#[test]
fn the_road_is_asked_in_the_maps_frame() {
    let mut road = Road::new(5.25, 1.75);
    kept(
        -1.0,
        &mut road,
        Pose::from_xyz_yaw(100.0, 50.0, 0.0, std::f64::consts::FRAC_PI_2),
    );
    let (points, headings) = road.asked.unwrap();
    for (p, rig) in points.iter().zip(straight_rig(10)) {
        close(p[0], 100.0, 1e-9);
        close(p[1], 50.0 + rig[0], 1e-9);
    }
    assert!(headings
        .iter()
        .all(|h| (h - std::f64::consts::FRAC_PI_2).abs() < 1e-12));
}

fn kept_on(offset: f64, spans: &[(f64, f64)], bridge_m: f64) -> (Vec<f64>, usize) {
    kept_across(offset, Strips::new(spans), bridge_m)
}

fn kept_across(offset: f64, mut road: Strips, bridge_m: f64) -> (Vec<f64>, usize) {
    let kept = offsets_on_road(
        &straight_rig(10),
        &Pose::identity(),
        &[offset; 10],
        &mut road,
        1.0,
        0.15,
        20.0,
        bridge_m,
    )
    .unwrap();
    (kept, road.asked)
}

/// The oncoming lane 1.7 m past the edge of the ego's, nothing mapped
/// between -- as a map leaves an area painted between two solid lines where
/// a median widens towards a junction.
const PARTED: [(f64, f64); 2] = [(-6.4, -3.2), (-1.5, 1.5)];

#[test]
fn an_offset_goes_on_across_an_unmapped_strip_to_the_road_beyond() {
    let (kept, asked) = kept_on(-3.5, &PARTED, 2.5);
    assert!(kept.iter().all(|o| *o == -3.5), "{kept:?}");
    assert_eq!(asked, 2);
    // As far as the far side of the road beyond, less the room kept.
    let (kept, _) = kept_on(-6.0, &PARTED, 2.5);
    assert!(
        kept.iter().all(|o| (o + 6.4 - 1.15).abs() < 1e-9),
        "{kept:?}"
    );
}

/// [`PARTED`] from `parts_at_m` along the route on, one wide stretch
/// before it: where a median starts to open between the ego's lane and the
/// oncoming one.
struct Parting {
    parts_at_m: f64,
    road: Strips,
}

impl RoadMap for Parting {
    fn drivable_extent(
        &mut self,
        points: &[[f64; 2]],
        headings: &[f64],
        reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let (mut left, mut right) = self.road.drivable_extent(points, headings, reach_m)?;
        for (k, p) in points.iter().enumerate() {
            if p[0] < self.parts_at_m {
                let mut whole = Strips::new(&[(PARTED[0].0, PARTED[1].1)]);
                let (l, r) = whole.drivable_extent(&[*p], &[headings[k]], reach_m)?;
                (left[k], right[k]) = (l[0], r[0]);
            }
        }
        Ok((left, right))
    }

    fn can_bridge(&self) -> bool {
        true
    }

    fn barriers_across(&mut self, from: &[[f64; 2]], to: &[[f64; 2]]) -> Result<Vec<bool>, Error> {
        self.road.barriers_across(from, to)
    }
}

#[test]
fn the_first_waypoint_where_the_road_parts_is_carried_across_unprobed() {
    // Waypoints every 2 m; the road parts between the first two. The first
    // waypoint is on the whole road, which ends short of the offset asked:
    // probed, it has no road beyond to bridge to. The second, on the parted
    // road, is the one left out of the probing; the third is probed and
    // bridged. The second is carried across as far as the nearer of the
    // two, not held to its own lane.
    let mut road = Parting {
        parts_at_m: 1.0,
        road: Strips::new(&PARTED),
    };
    let kept = offsets_on_road(
        &straight_rig(10),
        &Pose::identity(),
        &[-7.0; 10],
        &mut road,
        1.0,
        0.15,
        20.0,
        2.5,
    )
    .unwrap();
    close(kept[0], -(6.4 - 1.15), 1e-9);
    for (i, o) in kept.iter().enumerate().skip(1) {
        close(*o, -(6.4 - 1.15), 1e-9);
        assert!(*o < -1.0, "waypoint {i}: {kept:?}");
    }
}

#[test]
fn a_strip_wider_than_road_bridge_m_ends_the_road() {
    for (spans, bridge_m) in [
        (vec![(-7.4, -4.2), (-1.5, 1.5)], 2.5),
        (PARTED.to_vec(), 1.5),
        (PARTED.to_vec(), 0.0),
    ] {
        let (kept, _) = kept_on(-3.5, &spans, bridge_m);
        assert!(
            kept.iter().all(|o| (o + 0.35).abs() < 1e-9),
            "{spans:?} across {bridge_m} m: {kept:?}"
        );
    }
}

/// A kerb, a road border or the like across the unmapped area parts the
/// road beyond from the ego's: it is not driven onto.
#[test]
fn an_unmapped_area_with_a_barrier_across_it_ends_the_road() {
    for barrier in [-2.5, -1.5, -3.2] {
        let (kept, _) = kept_across(-3.5, Strips::with_barriers(&PARTED, &[barrier]), 2.5);
        assert!(
            kept.iter().all(|o| (o + 0.35).abs() < 1e-9),
            "a barrier at {barrier}: {kept:?}"
        );
    }
    // One beyond the road found is not across the area.
    let (kept, _) = kept_across(-3.5, Strips::with_barriers(&PARTED, &[-6.4]), 2.5);
    assert!(kept.iter().all(|o| *o == -3.5), "{kept:?}");
}

#[test]
fn an_offset_the_road_has_room_for_asks_nothing_past_its_edge() {
    let (kept, asked) = kept_on(0.3, &PARTED, 2.5);
    assert!(kept.iter().all(|o| *o == 0.3), "{kept:?}");
    assert_eq!(asked, 1);
}

#[test]
fn road_extents_given_with_the_step_are_not_bridged() {
    let left = [1.5; 10];
    let right = [1.5; 10];
    let mut road = PrecomputedExtents {
        left: &left,
        right: &right,
    };
    let kept = offsets_on_road(
        &straight_rig(10),
        &Pose::identity(),
        &[-3.5; 10],
        &mut road,
        1.0,
        0.15,
        20.0,
        2.5,
    )
    .unwrap();
    assert!(kept.iter().all(|o| (o + 0.35).abs() < 1e-9), "{kept:?}");
}

struct Unreadable {
    asked: usize,
}

impl RoadMap for Unreadable {
    fn drivable_extent(
        &mut self,
        _: &[P2],
        _: &[f64],
        _: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        self.asked += 1;
        Err(Error::new("no Lanelet2 map"))
    }
}

#[test]
fn an_unreadable_map_is_forgotten_with_its_session() {
    let mut driver = StlDriver::new(config()).unwrap();
    let mut input = context(&with_z(&straight_route(300.0, 2.0)), 6.0, TIME_NOW_US);
    input.lateral_offset_m = 3.5;
    let mut unreadable = Unreadable { asked: 0 };
    for k in 0..3 {
        input.time_now_us = TIME_NOW_US + k * 100_000;
        driver.step_with_road(&input, Some(&mut unreadable));
    }
    assert_eq!(unreadable.asked, 1);
    assert!(driver.memory().road_unreadable);
    // A new session (`on_session_close` in Python) asks again.
    driver.reset();
    let mut road = Road::new(1.75, 1.75);
    driver.step_with_road(&input, Some(&mut road));
    assert!(road.asked.is_some());
}

#[test]
fn a_route_shifts_by_an_offset_per_waypoint() {
    let route = straight_rig(3);
    let shifted = shift_route(&route, &[0.0, -0.5, -1.0]);
    for (k, expected) in [0.0, -0.5, -1.0].iter().enumerate() {
        close(shifted[k][1], *expected, 1e-12);
        close(shifted[k][0], route[k][0], 1e-12);
    }
}

#[test]
fn it_keeps_an_offset_on_the_road_through_precomputed_extents() {
    // The JSON path: `road_extents` in the step's input instead of a map.
    let config = config();
    let mut driver = StlDriver::new(config.clone()).unwrap();
    let route = with_z(&straight_route(300.0, 2.0));
    let mut input = context(&route, 6.0, TIME_NOW_US);
    input.lateral_offset_m = -3.5;
    input.road_extents = Some(stl_driver_core::policy::RoadExtents {
        left_m: vec![5.25; route.len()],
        right_m: vec![1.75; route.len()],
    });
    let trace = driver.step_traced(&input);
    let inputs = trace.inputs.expect("a solved step");
    // The route the plan follows is shifted right, but only to the edge.
    let edge = 1.75 - config.limits.ego_width_m / 2.0 - config.limits.tracking_error_m();
    let (_, offset0) = {
        let table = RouteTable {
            ds: inputs.route_ds,
            xy: inputs.route_xy.clone(),
            tangent: inputs.route_tangent.clone(),
            curvature: inputs.route_curvature.clone(),
            published_length_m: inputs.published_length_m,
            route_start_m: 0.0,
        };
        table.project([0.0, 0.0])
    };
    close(offset0, edge, 0.05);
}

// -- a hook: a cyclist coming up from behind on the side of the turn -----------

fn cyclist_behind(y: f64) -> Actor {
    Actor {
        pose: Pose::from_xyz_yaw(-8.0, y, 0.0, 0.0),
        velocity_mps: [5.0, 0.0, 0.0],
        size_m: [1.8, 0.6],
        heading_unknown: false,
        pedestrian: true,
        two_wheeler: false,
        static_object: false,
    }
}

/// Turning left at a junction 26 m ahead under a 10 km/h cap, a cyclist
/// going straight on 8 m behind on the left -- the kerb side, in Japan --
/// is given way to: the ego stops short of the junction (Road Traffic Act,
/// arts. 34 and 37), rather than keep ahead of it through the turn. One on
/// the other side is not.
#[test]
fn a_cyclist_coming_up_on_the_side_of_the_turn_is_given_way_to() {
    let mut config = config();
    config.turning.speed_mps = Some(2.778);
    let route = with_z(&turn_route(30.0, 90.0, 12.0, 5.0));
    let step = |actor: Actor| {
        let mut input = context(&route, 5.0, TIME_NOW_US);
        input.junction_ahead_m = Some(26.0);
        input.junction_exit_m = Some(56.0);
        input.actors = vec![actor];
        StlDriver::new(config.clone()).unwrap().step(&input)
    };
    let kerb = step(cyclist_behind(1.8));
    assert_eq!(scalar(&kerb, "hook_yielding_to"), 1.0);
    assert_eq!(scalar(&kerb, "crosswalk_active"), 1.0);
    // Short of the junction's entry at the end of the plan.
    let last = kerb.trajectory.last().unwrap();
    assert!(last.x + config.limits.ego_front_m() < 26.0, "{} m", last.x);
    let other = step(cyclist_behind(-1.8));
    assert!(other.scalar("hook_yielding_to").is_none());
}

/// The same hook gives way to a motorcycle (a two-wheeler, not a pedestrian)
/// coming up on the kerb side, rather than keep ahead of it through the
/// turn over the cap (#4325). A car there is not a hook's road user.
#[test]
fn a_motorcycle_coming_up_on_the_side_of_the_turn_is_given_way_to() {
    let mut config = config();
    config.turning.speed_mps = Some(2.778);
    let route = with_z(&turn_route(30.0, 90.0, 12.0, 5.0));
    let step = |actor: Actor| {
        let mut input = context(&route, 5.0, TIME_NOW_US);
        input.junction_ahead_m = Some(26.0);
        input.junction_exit_m = Some(56.0);
        input.actors = vec![actor];
        StlDriver::new(config.clone()).unwrap().step(&input)
    };
    let motorcycle = Actor {
        velocity_mps: [7.0, 0.0, 0.0],
        size_m: [2.2, 0.8],
        pedestrian: false,
        two_wheeler: true,
        static_object: false,
        ..cyclist_behind(1.8)
    };
    let yielded = step(motorcycle);
    assert_eq!(scalar(&yielded, "hook_yielding_to"), 1.0);
    let last = yielded.trajectory.last().unwrap();
    assert!(last.x + config.limits.ego_front_m() < 26.0, "{} m", last.x);
    let car = Actor {
        two_wheeler: false,
        static_object: false,
        size_m: [4.5, 1.8],
        ..motorcycle
    };
    assert!(step(car).scalar("hook_yielding_to").is_none());
}

// -- a turn across oncoming traffic going straight on ------------------------

/// A car at (x, y) driving along -x at `speed_mps` (along +x if negative).
fn oncoming_car(x: f64, y: f64, speed_mps: f64) -> Actor {
    let yaw = if speed_mps >= 0.0 {
        std::f64::consts::PI
    } else {
        0.0
    };
    Actor {
        pose: Pose::from_xyz_yaw(x, y, 0.0, yaw),
        velocity_mps: [-speed_mps, 0.0, 0.0],
        size_m: [4.5, 1.9],
        heading_unknown: false,
        pedestrian: false,
        two_wheeler: false,
        static_object: false,
    }
}

/// Its lane: straight on along the way it drives, 200 m.
fn lane_of(actor: &Actor) -> Vec<Vec<[f64; 2]>> {
    let [x, y, _] = actor.pose.position;
    let dx = actor.velocity_mps[0].signum() * 200.0;
    vec![vec![[x, y], [x + dx, y]]]
}

/// Turning right at a junction 26 m ahead under a 10 km/h cap, where traffic
/// keeps left, a car coming the other way going straight on, in the oncoming
/// lane 3.5 m to the right, is given way to: the ego stops short of where its
/// turn meets the car's way (Road Traffic Act, art. 37), rather than speed up
/// through the turn to keep ahead of it. One going the ego's way is not.
#[test]
fn an_oncoming_car_going_straight_on_is_given_way_to_at_a_turn_across_it() {
    let mut config = config();
    config.turning.speed_mps = Some(2.778);
    config.driving_side = Some("left".to_string());
    let route = with_z(&turn_route(30.0, -90.0, 12.0, 5.0));
    let step_on = |config: &StlDriverConfig, map_side: Option<&str>, actor: Actor| {
        let mut input = context(&route, 5.0, TIME_NOW_US);
        input.junction_ahead_m = Some(26.0);
        input.junction_exit_m = Some(56.0);
        input.actor_lanes = vec![lane_of(&actor)];
        input.actors = vec![actor];
        input.driving_side = map_side.map(str::to_string);
        StlDriver::new(config.clone()).unwrap().step(&input)
    };
    let step = |actor: Actor| step_on(&config, None, actor);
    // Keeping left as the map says it does, the setting left unset, too.
    let unset = StlDriverConfig {
        driving_side: None,
        ..config.clone()
    };
    let by_map = step_on(&unset, Some("left"), oncoming_car(70.0, -3.5, 8.0));
    assert_eq!(scalar(&by_map, "oncoming_yielding_to"), 1.0);
    // Where traffic keeps right -- by default, the map saying nothing -- the
    // right turn is the kerb-side one: the oncoming car gives way.
    let keeping_right = step_on(&unset, None, oncoming_car(70.0, -3.5, 8.0));
    assert!(keeping_right.scalar("oncoming_yielding_to").is_none());
    let oncoming = step(oncoming_car(70.0, -3.5, 8.0));
    assert_eq!(scalar(&oncoming, "oncoming_yielding_to"), 1.0);
    assert_eq!(scalar(&oncoming, "crosswalk_active"), 1.0);
    // Short of the car's way, y = -3.5 less half the two widths, at the end
    // of the plan.
    let last = oncoming.trajectory.last().unwrap();
    let way_y = -3.5 + 0.5 * (config.limits.ego_width_m + 1.9);
    assert!(last.y > way_y, "stopped at y = {} m", last.y);
    let ahead = step(oncoming_car(70.0, -3.5, -8.0));
    assert!(ahead.scalar("oncoming_yielding_to").is_none());
}

// -- keep_lateral: a gap beside a kind of road user, or a speed ----------------

/// The plan's speed over each of its steps, m/s.
fn plan_speeds(output: &StepOutput) -> Vec<f64> {
    output
        .trajectory
        .windows(2)
        .map(|w| {
            let dt = (w[1].timestamp_us - w[0].timestamp_us) as f64 * 1e-6;
            (w[1].x - w[0].x).hypot(w[1].y - w[0].y) / dt
        })
        .collect()
}

/// On a straight road at 6 m/s, a cyclist coming up 8 m behind at 9 m/s,
/// 0.6 m from the ego's side: with a rule asking 1.0 m beside a cyclist
/// coming up from behind, or else 3 m/s (made-up values), the ego is under
/// 3 m/s by the time the cyclist comes abreast, about 2 s on, and stays so.
/// Without the rule it keeps its speed; with the cyclist 1.2 m from its
/// side, the gap is kept and the speed too.
#[test]
fn a_cyclist_coming_up_close_beside_holds_the_ego_to_the_rules_speed() {
    let route = with_z(&(0..120).map(|i| [i as f64, 0.0]).collect::<Vec<_>>());
    let base = config();
    let half = base.limits.ego_width_m / 2.0;
    let mut ruled = base.clone();
    ruled.keep_lateral.bicycle_behind_gap_m = Some(1.0);
    ruled.keep_lateral.bicycle_behind_or_speed_mps = Some(3.0);
    ruled.road_users.bicycle_lateral_speed_max_mps = Some(0.5);
    ruled.road_users.bicycle_decel_max_mps2 = Some(3.0);
    let step = |config: &StlDriverConfig, gap: f64| {
        let mut input = context(&route, 6.0, TIME_NOW_US);
        input.actors = vec![Actor {
            velocity_mps: [9.0, 0.0, 0.0],
            two_wheeler: true,
            static_object: false,
            ..cyclist_behind(half + 0.3 + gap)
        }];
        plan_speeds(&StlDriver::new(config.clone()).unwrap().step(&input))
    };
    let held = step(&ruled, 0.6);
    let n = held.len();
    eprintln!(
        "FREE {:?}",
        step(
            &{
                let mut c = base.clone();
                c.road_users = ruled.road_users.clone();
                c
            },
            0.6
        )
    );
    let late = &held[n / 2..];
    assert!(late.iter().all(|v| *v <= 3.0 + 1e-6), "{held:?}");
    let mut free_config = base.clone();
    free_config.road_users = ruled.road_users.clone();
    let free = step(&free_config, 0.6);
    assert!(free[n / 2..].iter().all(|v| *v > 4.5), "{free:?}");
    let kept = step(&ruled, 1.2);
    assert!(kept[n / 2..].iter().all(|v| *v > 4.5), "{kept:?}");
}

/// A lane change held 6.3 m inside a turn of 6 m radius, `ahead_m` on, at
/// 2.2 m/s, on the made-up ego (turning no tighter than 4 m): the plan the
/// policy drives, with whether it is the emergency stop.
fn held_inside_a_tight_turn(ahead_m: f64, side: f64) -> (Vec<PlanPoint>, StepOutput) {
    // The route turns right (left) and the ego is 6.3 m to its right
    // (left): inside the turn.
    let route: Vec<P2> = turn_route(ahead_m, -90.0 * side, 6.0, 5.0)
        .iter()
        .map(|p| [p[0], p[1] + 6.3 * side])
        .collect();
    let mut driver = StlDriver::new(config()).unwrap();
    let output = driver.step(&context(&with_z(&route), 2.2, TIME_NOW_US));
    assert_eq!(scalar(&output, "lane_change_held"), 1.0);
    (output.trajectory.clone(), output)
}

/// Every step of `plan` goes forward and turns no tighter than the ego may
/// (between two points, the heading's change over the chord: within a part
/// in 10^3 of the arc's).
fn assert_turnable(plan: &[PlanPoint], what: &str) {
    let bound = config().max_curvature_at(0.0);
    for w in plan.windows(2) {
        let step = [w[1].x - w[0].x, w[1].y - w[0].y];
        let length = step[0].hypot(step[1]);
        assert!(
            w[1].x.is_finite() && step[0] * w[0].yaw.cos() + step[1] * w[0].yaw.sin() >= -1e-6,
            "{what}: a step backwards at {:?}",
            w[0]
        );
        if length < 0.05 {
            continue;
        }
        let turn = (w[1].yaw - w[0].yaw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        assert!(
            turn.abs() / length <= bound * 1.001,
            "{what}: {} /m at {:?}",
            turn.abs() / length,
            w[0]
        );
    }
}

/// STFTR-NEAR-1 #2, the turn 20 m ahead. Held where the ego is, the shifted
/// route folded over itself (6.3 m inside a 6 m bend): the plan had no
/// finite point. Held no further inside than keeps the shifted route
/// turnable (2 m here), and settled onto it over a span that keeps the path
/// within the ego's turn, every step of the plan goes forward and turns no
/// tighter than the ego may.
#[test]
fn a_lane_change_held_inside_a_tight_turn_keeps_its_plan_turnable() {
    for side in [1.0, -1.0] {
        let (plan, _) = held_inside_a_tight_turn(20.0, side);
        assert_turnable(&plan, &format!("20 m, side {side}"));
    }
}

/// The same, the turn 8 m ahead: at the speed the ego has, no span the plans
/// can settle over keeps the path within its turn (the nearest turned at
/// 0.35 /m, the ego at most 0.25), and holding its offset folds in the bend.
/// The plan it drives is one slow enough that a span is turnable, and
/// stops short of the bend: every step forward, none tighter than the ego
/// may -- not the emergency stop, and not the nearest of the unturnable ones.
#[test]
fn a_lane_change_held_with_no_turnable_span_slows_until_one_is() {
    for side in [1.0, -1.0] {
        let what = format!("8 m, side {side}");
        let (plan, output) = held_inside_a_tight_turn(8.0, side);
        assert_turnable(&plan, &what);
        let last = plan.last().unwrap();
        assert!(last.x < 8.0, "{what}: ends at {last:?}");
        assert_eq!(scalar(&output, "stl_fallback"), 0.0, "{what}");
    }
}

/// The ego's own lane -- a shoulder, a lane beside the route's that ends --
/// closed from `closed_from_x` on: the road reaches 5.25 m left of the
/// route before it (the ego's lane and half the route's), 1.75 m after.
struct EndingLane {
    closed_from_x: f64,
}

impl RoadMap for EndingLane {
    fn drivable_extent(
        &mut self,
        points: &[P2],
        _headings: &[f64],
        _reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let left = points
            .iter()
            .map(|p| {
                if p[0] < self.closed_from_x {
                    5.25
                } else {
                    1.75
                }
            })
            .collect();
        Ok((left, vec![1.75; points.len()]))
    }
}

/// The ego at 8 m/s one lane left of its route, a faster car coming up
/// behind in the route's lane throughout: driven past the indicator's lead,
/// the last step, on `road`.
fn held_beside_the_route(road: &mut dyn RoadMap) -> StepOutput {
    let route: Vec<P2> = (0..150).map(|i| [i as f64 * 2.0 - 40.0, -3.5]).collect();
    let mut driver = StlDriver::new(config()).unwrap();
    let lead = config().signalling.lane_change_lead_s;
    let mut output = None;
    for step in 0..=((lead / 0.1).round() as i64 + 2) {
        let mut input = context(&with_z(&route), 8.0, TIME_NOW_US + step * 100_000);
        input.speed_limit_mps = 13.9;
        input.actors = vec![Actor {
            velocity_mps: [12.0, 0.0, 0.0],
            ..stopped_car(-15.0, -3.5, 0.0)
        }];
        output = Some(driver.step_with_road(&input, Some(&mut *road)));
    }
    output.unwrap()
}

/// A lane change held while the lane the ego keeps to meanwhile runs out
/// ahead -- a shoulder tapering to its end beside the lane it moves into --
/// stops the ego with its front short of where the road runs out, to wait
/// there for the way across; before, the held route ran on past the lane's
/// end and the ego drove into the road's edge waiting for a car coming up
/// behind to go by. A lane that goes on is driven on as before.
#[test]
fn a_held_lane_change_stops_short_of_where_its_lane_runs_out() {
    let front = config().limits.ego_front_m();
    let ending = held_beside_the_route(&mut EndingLane {
        closed_from_x: 30.0,
    });
    assert_eq!(scalar(&ending, "lane_change_held"), 1.0);
    assert_eq!(scalar(&ending, "lane_change_way_blocked"), 1.0);
    let hold = scalar(&ending, "lane_change_held_lane_end_m");
    let furthest = ending
        .trajectory
        .iter()
        .fold(f64::NEG_INFINITY, |m, p| m.max(p.x));
    assert!(
        furthest + front <= 30.0,
        "front reaches {} (hold {hold})",
        furthest + front
    );
    let on = held_beside_the_route(&mut EndingLane { closed_from_x: 1e9 });
    assert_eq!(scalar(&on, "lane_change_held"), 1.0);
    assert!(on.scalar("lane_change_held_lane_end_m").is_none());
    let furthest_on = on
        .trajectory
        .iter()
        .fold(f64::NEG_INFINITY, |m, p| m.max(p.x));
    assert!(furthest_on + front > 30.5, "{}", furthest_on + front);
}

/// The ego's lane missing over `x` in `gap` only (m along the route), there
/// 1.75 m of road left of the route; elsewhere 5.25 m.
struct GapInLane {
    gap: (f64, f64),
}

impl RoadMap for GapInLane {
    fn drivable_extent(
        &mut self,
        points: &[P2],
        _headings: &[f64],
        _reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let left = points
            .iter()
            .map(|p| {
                if p[0] > self.gap.0 && p[0] < self.gap.1 {
                    1.75
                } else {
                    5.25
                }
            })
            .collect();
        Ok((left, vec![1.75; points.len()]))
    }
}

/// A held lane change whose lane goes on ahead is not stopped by where the
/// road has no room for it elsewhere: behind the ego (a lane that opened
/// behind it), beside it, or over a short stretch ahead it goes on past.
#[test]
fn a_held_lane_change_is_not_stopped_by_a_lane_that_goes_on() {
    for gap in [(-40.0, -10.0), (-3.0, 3.0), (20.0, 26.0)] {
        let output = held_beside_the_route(&mut GapInLane { gap });
        assert_eq!(scalar(&output, "lane_change_held"), 1.0, "{gap:?}");
        assert!(
            output.scalar("lane_change_held_lane_end_m").is_none(),
            "{gap:?}"
        );
        let furthest = output
            .trajectory
            .iter()
            .fold(f64::NEG_INFINITY, |m, p| m.max(p.x));
        assert!(furthest > 30.0, "{gap:?}: {furthest}");
    }
}

/// Round a bend, the held route (inside it) is shorter than the published
/// one: where the ego stops is found on the route the plan drives, so its
/// front stays short of where its lane closes. Found on the published one,
/// it stopped over a metre past (24 deg of a bend, 3.5 m inside).
#[test]
fn a_held_lane_change_stops_short_of_its_lane_s_end_round_a_bend() {
    // Straight along y = -3.5 to x = 0, then a left turn of radius 43.5 m
    // round (0, 40): the ego, at the origin, is 3.5 m inside it, in a lane
    // of radius 40 that closes 25 deg round the bend.
    struct ClosesRoundTheBend;
    impl RoadMap for ClosesRoundTheBend {
        fn drivable_extent(
            &mut self,
            points: &[P2],
            _headings: &[f64],
            _reach_m: f64,
        ) -> Result<(Vec<f64>, Vec<f64>), Error> {
            let closed = |p: &P2| p[0] > 0.0 && p[0].atan2(40.0 - p[1]) > 25f64.to_radians();
            let left = points
                .iter()
                .map(|p| if closed(p) { 1.75 } else { 5.25 })
                .collect();
            Ok((left, vec![1.75; points.len()]))
        }
    }
    let radius = 43.5f64;
    let mut route: Vec<P2> = (0..20).map(|i| [-40.0 + 2.0 * i as f64, -3.5]).collect();
    let mut a = 0.0;
    while a <= std::f64::consts::FRAC_PI_2 {
        route.push([radius * a.sin(), 40.0 - radius * a.cos()]);
        a += 2.0 / radius;
    }
    route.extend((1..60).map(|i| [radius, 40.0 + 2.0 * i as f64]));
    let mut driver = StlDriver::new(config()).unwrap();
    let lead = config().signalling.lane_change_lead_s;
    let mut output = None;
    for step in 0..=((lead / 0.1).round() as i64 + 2) {
        let mut input = context(&with_z(&route), 4.0, TIME_NOW_US + step * 100_000);
        input.speed_limit_mps = 13.9;
        input.actors = vec![Actor {
            velocity_mps: [12.0, 0.0, 0.0],
            ..stopped_car(-15.0, -3.5, 0.0)
        }];
        output = Some(driver.step_with_road(&input, Some(&mut ClosesRoundTheBend)));
    }
    let output = output.unwrap();
    assert_eq!(scalar(&output, "lane_change_held"), 1.0);
    scalar(&output, "lane_change_held_lane_end_m");
    // Along the ego's lane (radius 40), the front's furthest reach.
    let furthest = output
        .trajectory
        .iter()
        .map(|p| 40.0 * p.x.atan2(40.0 - p.y))
        .fold(f64::NEG_INFINITY, f64::max);
    let front = config().limits.ego_front_m();
    // A waypoint and more short; stopped by the published route's stations,
    // 0.2 m short.
    assert!(
        furthest + front <= 40.0 * 25f64.to_radians() - 1.0,
        "front {:.2} m round the bend, the lane closes at {:.2}",
        furthest + front,
        40.0 * 25f64.to_radians()
    );
}
