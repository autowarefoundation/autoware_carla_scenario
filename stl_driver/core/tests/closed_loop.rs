//! Closed loop on a straight road: a red light that turns green, and a lead
//! vehicle beyond it. The ego must stop short of the line while it is red,
//! never touch the lead, and make progress once it is green.

mod common;

use common::{Strips, World};
use stl_driver_core::crosswalk::CrosswalkObservation;
use stl_driver_core::geometry::Pose;
use stl_driver_core::perception::Actor;
use stl_driver_core::policy::RoadExtents;
use stl_driver_core::signalling::TurnIndicator;
use stl_driver_core::{StlDriver, StlDriverConfig};

#[test]
fn stops_for_red_follows_the_lead_and_goes_on_green() {
    let config = common::ego_config();
    let front = config.limits.ego_front_m();
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    let mut furthest_on_red = f64::NEG_INFINITY;
    let mut min_gap = f64::INFINITY;
    let mut fallbacks = 0;
    for _ in 0..400 {
        let output = driver.step(&world.input());
        assert_eq!(output.trajectory.len(), 40);
        if output.scalar("stl_fallback") == Some(1.0) {
            fallbacks += 1;
        }
        world.advance(&output);
        if world.red() {
            furthest_on_red = furthest_on_red.max(world.x + front);
        }
        if let Some(lx) = world.lead_x {
            min_gap = min_gap.min((lx - 2.25) - (world.x + front));
        }
    }
    assert!(
        furthest_on_red <= world.stop_line_x,
        "the front crossed the line on red: {furthest_on_red}"
    );
    assert!(min_gap > 0.0, "touched the lead: {min_gap}");
    assert!(
        world.x > world.stop_line_x + 20.0,
        "made too little progress: {}",
        world.x
    );
    assert_eq!(fallbacks, 0, "needed the emergency plan");
    // By the end it has caught up with the lead and follows it.
    let lead = world.lead_x.unwrap();
    assert!(
        lead - world.x < 25.0,
        "never caught up: lead {lead}, ego {}",
        world.x
    );
}

/// A stop line no light governs, 40 m on, from 5 m/s with nothing ahead:
/// a full stop with the front at or before the line, a stand of at least
/// `stop_sign.dwell_s` there, and on past it, the line done with.
#[test]
fn stops_at_a_stop_line_stands_and_goes_on() {
    let config = common::ego_config();
    let front = config.limits.ego_front_m();
    let dwell = config.stop_sign.dwell_s;
    let standstill = config.stop_sign.standstill_mps;
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.green_at_s = 0.0;
    world.lead_x = None;
    world.stop_sign_x = Some(40.0);
    let line = 40.0;
    let mut furthest_before_stand = f64::NEG_INFINITY;
    let mut stood_s: f64 = 0.0;
    let mut longest_stand_s: f64 = 0.0;
    let mut stood_at = None;
    let mut fallbacks = 0;
    for _ in 0..300 {
        let output = driver.step(&world.input());
        if output.scalar("stl_fallback") == Some(1.0) {
            fallbacks += 1;
        }
        let dt = 0.1;
        world.advance(&output);
        if world.speed <= standstill {
            stood_s += dt;
            if stood_s > longest_stand_s {
                longest_stand_s = stood_s;
                stood_at = Some(world.x);
            }
        } else {
            stood_s = 0.0;
        }
        if longest_stand_s < dwell {
            furthest_before_stand = furthest_before_stand.max(world.x + front);
        }
    }
    assert!(
        furthest_before_stand <= line,
        "the front crossed the line before standing: {furthest_before_stand}"
    );
    let stood_at = stood_at.expect("never stood still");
    assert!(
        longest_stand_s >= dwell - 1e-9,
        "stood for {longest_stand_s} s only"
    );
    assert!(
        line - (stood_at + front) < 2.5,
        "stood {} m short of the line",
        line - (stood_at + front)
    );
    assert!(
        world.x > line + 20.0,
        "did not go on past the line: {}",
        world.x
    );
    assert_eq!(fallbacks, 0, "needed the emergency plan");
}

/// The SIF-WAIT-1 pattern: a pedestrian waits 1 m beyond the kerb-side end
/// of a crosswalk 50 m on, under a green light, and crosses -- at 1.4 m/s,
/// to 1 m beyond the other end, where they stand -- only once the ego has
/// slowed under 0.5 m/s within 20 m of them. The ego stops with its front
/// before the near edge, stays there while they cross, and then goes on.
#[test]
fn yields_to_a_pedestrian_waiting_at_a_crosswalk() {
    let config = common::ego_config();
    let front = config.limits.ego_front_m();
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.green_at_s = 0.0;
    world.lead_x = None;
    let (near, far, half) = (50.0, 54.0, 8.0);
    let crosswalk = CrosswalkObservation {
        id: 1,
        route_m: 0.0,
        position: [near, 0.0],
        outline: vec![[near, -half], [far, -half], [far, half], [near, half]],
        ends: [[[near, -half], [far, -half]], [[near, half], [far, half]]],
        road_ends: None,
    };
    let x = 0.5 * (near + far);
    let mut y: f64 = -half - 1.0;
    let mut crossing = false;
    let mut furthest_while_on = f64::NEG_INFINITY;
    let mut stood = false;
    let mut fallbacks = 0;
    for _ in 0..450 {
        let mut input = world.input();
        // The route starts at the rig.
        input.crosswalks = vec![CrosswalkObservation {
            route_m: near - world.x,
            ..crosswalk.clone()
        }];
        let walking = crossing && y < half + 1.0;
        input.actors.push(Actor {
            pose: Pose::from_xyz_yaw(x, y, 0.0, std::f64::consts::FRAC_PI_2),
            velocity_mps: [0.0, if walking { 1.4 } else { 0.0 }, 0.0],
            size_m: [0.5, 0.5],
            heading_unknown: false,
            pedestrian: true,
            two_wheeler: false,
            static_object: false,
        });
        let output = driver.step(&input);
        if output.scalar("stl_fallback") == Some(1.0) {
            fallbacks += 1;
        }
        world.advance(&output);
        if !crossing && world.speed < 0.5 && x - world.x <= 20.0 {
            crossing = true;
        }
        if world.speed <= 0.1 && world.x > 1.0 {
            stood = true;
        }
        if walking {
            y = (y + 0.14).min(half + 1.0);
        }
        // Until they are off the far end.
        if y <= half {
            furthest_while_on = furthest_while_on.max(world.x + front);
        }
    }
    assert!(crossing, "the pedestrian never crossed");
    assert!(stood, "never stopped for the pedestrian");
    assert!(
        furthest_while_on <= near,
        "the front reached the crosswalk before the pedestrian was off it: {furthest_while_on}"
    );
    assert!(
        near - furthest_while_on < 2.5,
        "stood {} m short of the crosswalk",
        near - furthest_while_on
    );
    assert!(world.x > far + 20.0, "did not go on: {}", world.x);
    assert_eq!(fallbacks, 0, "needed the emergency plan");
}

/// A stop line beyond a red light: the light is waited out, the line
/// stopped at once, and the run goes on.
#[test]
fn a_line_stopped_at_is_not_stopped_at_again() {
    let mut driver = StlDriver::new(common::ego_config()).unwrap();
    let mut world = World::new();
    world.speed = 0.0;
    world.green_at_s = 0.0;
    world.lead_x = None;
    world.stop_sign_x = Some(10.0);
    let mut stands = 0;
    let mut standing = false;
    for _ in 0..250 {
        let output = driver.step(&world.input());
        world.advance(&output);
        let now = world.speed <= 0.1 && world.x > 1.0;
        if now && !standing {
            stands += 1;
        }
        standing = now;
    }
    assert_eq!(stands, 1, "stood still {stands} times");
    assert!(world.x > 40.0, "did not go on: {}", world.x);
}

#[test]
fn no_route_holds() {
    let mut driver = StlDriver::new(common::ego_config()).unwrap();
    let mut input = World::new().input();
    input.route.clear();
    let output = driver.step(&input);
    assert_eq!(output.scalar("stl_no_route"), Some(1.0));
    assert_eq!(output.trajectory.len(), 40);
}

/// An empty straight under an 8 m/s limit, from rest: the policy settles
/// near 6.6 m/s on torch's Sobol points (6.38 since a plan's envelope is the
/// comfort bounds less the vehicle's tracking error, #4293). Which speed it
/// settles at depends on the exact points: on a sequence of its own
/// (SplitMix64-scrambled) the core settled at 6.24 m/s here, and at 5.47 m/s
/// against the Python suite's fake world where torch's points give 6.49 --
/// every sampled plan losing to the carried one by the continuity margin
/// (#3569). 6.3 tells the two apart.
#[test]
fn cruises_an_empty_road_on_torchs_points() {
    let mut driver = StlDriver::new(common::ego_config()).unwrap();
    let mut world = World::new();
    world.speed = 0.0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    let mut speeds = Vec::new();
    for _ in 0..150 {
        let output = driver.step(&world.input());
        world.advance(&output);
        speeds.push(world.speed);
    }
    let settled = speeds[100..].iter().sum::<f64>() / 50.0;
    assert!(settled > 6.3, "settled at {settled} m/s");
    assert!(speeds.iter().all(|s| *s <= 8.0 + 1e-6), "over the limit");
}

/// Where the route of [`slows_down_for_a_turn_through_a_junction`] is
/// `s` m along, and its heading there: straight along x to 60 m, then, for a
/// turn, a quarter circle left 20 m long and straight along y.
fn turn_route(s: f64, turn: bool) -> ([f64; 2], f64) {
    let radius = 20.0 / std::f64::consts::FRAC_PI_2;
    if !turn || s <= 60.0 {
        ([s, 0.0], 0.0)
    } else if s <= 80.0 {
        let a = (s - 60.0) / radius;
        ([60.0 + radius * a.sin(), radius * (1.0 - a.cos())], a)
    } else {
        (
            [60.0 + radius, radius + s - 80.0],
            std::f64::consts::FRAC_PI_2,
        )
    }
}

/// A junction `entry_x` m ahead and 20 m long, the cap at 2.5 m/s, the ego
/// starting at `v0`: the peak speed while its front is in the junction and
/// its rear axle not yet out, the peak once 30 m past it, and how often it
/// needed the emergency plan. The route turns through the junction when
/// `turn`, and goes straight through it otherwise.
fn through_a_junction(turn: bool, v0: f64, entry_x: f64) -> (f64, f64, usize) {
    let mut config = common::ego_config();
    config.turning.speed_mps = Some(2.5);
    let run = junction_run(config, turn, v0, entry_x);
    (run.inside_peak, run.after_peak, run.fallbacks)
}

/// What [`junction_run`] saw.
#[derive(Debug)]
struct JunctionRun {
    /// The peak speed while the ego's front is in the junction and its rear
    /// axle not yet out.
    inside_peak: f64,
    /// The peak speed once 30 m past the junction.
    after_peak: f64,
    /// How often the emergency plan was needed.
    fallbacks: usize,
    /// The hardest the ego braked, step to step, m/s^2 (positive).
    hardest_braking: f64,
}

/// [`through_a_junction`] under `config`, its turn cap as `config` sets.
fn junction_run(config: StlDriverConfig, turn: bool, v0: f64, entry_x: f64) -> JunctionRun {
    let front = config.limits.ego_front_m();
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.speed = v0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    let exit_x = entry_x + 20.0;
    // `turn_route` turns at 60 m.
    let shift = 60.0 - entry_x;
    let mut run = JunctionRun {
        inside_peak: 0.0,
        after_peak: 0.0,
        fallbacks: 0,
        hardest_braking: 0.0,
    };
    for _ in 0..300 {
        // `world.x` is how far along the route the ego is.
        let mut input = world.input();
        let (here, heading) = turn_route(world.x + shift, turn);
        let (sin, cos) = heading.sin_cos();
        input.route = (0..80)
            .map(|i| {
                let (p, _) = turn_route(world.x + shift + i as f64 * 2.0, turn);
                let (dx, dy) = (p[0] - here[0], p[1] - here[1]);
                [cos * dx + sin * dy, -sin * dx + cos * dy, 0.0]
            })
            .collect();
        if world.x < exit_x {
            input.junction_ahead_m = Some((entry_x - world.x).max(0.0));
            input.junction_exit_m = Some(exit_x - world.x);
        }
        let output = driver.step(&input);
        if output.scalar("stl_fallback") == Some(1.0) {
            run.fallbacks += 1;
        }
        world.advance(&output);
        run.hardest_braking = run.hardest_braking.max(-world.accel);
        if world.x + front >= entry_x && world.x <= exit_x {
            run.inside_peak = run.inside_peak.max(world.speed);
        }
        if world.x > exit_x + 30.0 {
            run.after_peak = run.after_peak.max(world.speed);
        }
    }
    assert!(world.x > exit_x + 30.0, "stuck at {}", world.x);
    run
}

/// A junction from 60 m to 80 m ahead, the cap at 2.5 m/s: turning through
/// it, the ego slows down before it, is at the cap by the time its front
/// enters, holds it inside, and speeds up again once out. The same junction
/// gone straight through is not slowed for.
#[test]
fn slows_down_for_a_turn_through_a_junction() {
    let (inside, after, fallbacks) = through_a_junction(true, 7.0, 60.0);
    assert_eq!(fallbacks, 0, "needed the emergency plan");
    assert!(inside <= 2.5, "turned at {inside} m/s");
    assert!(after > 5.0, "did not speed up again: {after} m/s");
    let (straight, _, _) = through_a_junction(false, 7.0, 60.0);
    assert!(straight > 5.0, "slowed for going straight: {straight} m/s");
}

/// A turn seen late -- faster and closer than a comfortable slow-down to the
/// cap allows -- is still braked for, harder, to the cap: the hard zone is
/// not given up on because its approach curve is out of comfortable reach.
/// From 12 m/s 30 m out (26 m to the front's entry), even the envelope's
/// braking, built up at the jerk limit, only just reaches the zone's 2 m/s
/// at the entry; the bound there is a little looser.
#[test]
fn slows_down_for_a_turn_seen_late() {
    for (v0, entry_x, bound) in [(13.9, 45.0, 2.5), (12.0, 30.0, 3.0)] {
        let (inside, _, fallbacks) = through_a_junction(true, v0, entry_x);
        assert_eq!(fallbacks, 0, "needed the emergency plan");
        assert!(
            inside <= bound,
            "from {v0} m/s, {entry_x} m out: turned at {inside} m/s"
        );
    }
}

/// A campaign's limits, whose requirements allow far more braking than
/// speeding up (`max_accel_mps2` 0.8, pace 0.64 m/s^2; `max_decel_mps2`
/// 2.0), and the Odaiba turn cap of 2.778 m/s: an ego coming up at 8.5 to
/// 10.7 m/s 40 m short of a turn is at the cap by the time its front
/// enters, and never brakes harder than the requirements allow. With room
/// to spare (from 8.5 m/s) it brakes no harder than `pace_decel_mps2`:
/// braked into at the pace, it started gently and finished at 1.75 m/s^2.
/// From 10.7 m/s even that deceleration no longer reaches the cap in time,
/// and the zone is braked into as hard as meeting it needs: braking at
/// `pace_decel_mps2` alone, the ego turned at 2.8 m/s.
#[test]
fn slows_down_for_a_turn_at_the_comfortable_deceleration_when_the_pace_is_low() {
    let cap = 2.778;
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.111,
        ..common::ego_config()
    };
    config.turning.speed_mps = Some(cap);
    config.limits.max_accel_mps2 = 0.8;
    config.limits.pace_accel_mps2 = 0.64;
    config.limits.rss_response_accel_mps2 = 0.8;
    config.limits.max_decel_mps2 = 2.0;
    let decel = config.limits.pace_decel_mps2;
    assert!(decel > config.limits.pace_accel_mps2);
    for v0 in [8.5, 9.6, 10.7] {
        let run = junction_run(config.clone(), true, v0, 40.0);
        let what = format!("from {v0} m/s: {run:?}");
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {what}");
        assert!(run.inside_peak <= cap, "turned too fast: {what}");
        assert!(
            run.hardest_braking <= config.limits.max_decel_mps2,
            "braked too hard: {what}"
        );
        if v0 == 8.5 {
            // At the pace exactly, to rounding: walked along its own path
            // (`plan_xy_paced`), the plan's points sit where their lengths
            // sum, which leaves the last bits.
            assert!(
                run.hardest_braking <= decel + 1e-9,
                "braked too hard: {what}"
            );
        }
    }
}

/// What [`turn_with_a_cyclist`] saw.
struct CyclistRun {
    /// The ego's speed at each step.
    speeds: Vec<f64>,
    /// Whether the cyclist was behind the ego's centre then.
    behind: Vec<bool>,
    /// The peak speed with the ego's front in the junction.
    inside_peak: f64,
    /// How far the cyclist's rear was past the ego's front as the ego's
    /// front entered the junction.
    cyclist_ahead_at_entry: Option<f64>,
    /// The least distance between the two centres.
    nearest: f64,
    fallbacks: usize,
    final_x: f64,
}

/// The turn of [`slows_down_for_a_turn_through_a_junction`] capped at
/// `cap`, from 40 m short of the junction at 6 m/s, with or without a
/// cyclist coming up from behind on the inside: 1.8 m left of the lane's
/// centre, 12 m behind the ego's centre, 1.5 m/s faster, riding straight on
/// through the junction -- across the ego's path as it turns.
fn turn_with_a_cyclist(cap: f64, cyclist: bool) -> CyclistRun {
    let mut config = common::ego_config();
    config.turning.speed_mps = Some(cap);
    let limits = config.limits.clone();
    let (front, rear_axle_to_centre) = (limits.ego_front_m(), limits.ego_rear_axle_to_centre_m);
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.x = 20.0;
    world.speed = 6.0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    let (entry_x, exit_x) = (60.0, 80.0);
    let (cyclist_y, cyclist_speed, cyclist_size) = (1.8, 7.5, [1.5, 0.7]);
    let mut cyclist_x = world.x + rear_axle_to_centre - 12.0;
    let mut run = CyclistRun {
        speeds: Vec::new(),
        behind: Vec::new(),
        inside_peak: 0.0,
        cyclist_ahead_at_entry: None,
        nearest: f64::INFINITY,
        fallbacks: 0,
        final_x: 0.0,
    };
    for _ in 0..300 {
        let mut input = world.input();
        let (here, heading) = turn_route(world.x, true);
        let (sin, cos) = heading.sin_cos();
        let to_rig = |p: [f64; 2]| {
            let (dx, dy) = (p[0] - here[0], p[1] - here[1]);
            [cos * dx + sin * dy, -sin * dx + cos * dy]
        };
        input.route = (0..80)
            .map(|i| {
                let r = to_rig(turn_route(world.x + i as f64 * 2.0, true).0);
                [r[0], r[1], 0.0]
            })
            .collect();
        if world.x < exit_x {
            input.junction_ahead_m = Some((entry_x - world.x).max(0.0));
            input.junction_exit_m = Some(exit_x - world.x);
        }
        if cyclist {
            // The anchor is the straight-line pose `world.input` gives: put
            // the cyclist where the rig frame has it, as seen from there.
            let rig = to_rig([cyclist_x, cyclist_y]);
            input.actors = vec![Actor {
                pose: Pose::from_xyz_yaw(world.x + rig[0], rig[1], 0.0, -heading),
                velocity_mps: [cos * cyclist_speed, -sin * cyclist_speed, 0.0],
                size_m: cyclist_size,
                heading_unknown: false,
                pedestrian: false,
                two_wheeler: false,
                static_object: false,
            }];
        }
        let output = driver.step(&input);
        if output.scalar("stl_fallback") == Some(1.0) {
            run.fallbacks += 1;
        }
        let dt = (output.trajectory[0].timestamp_us - world.time_us) as f64 * 1e-6;
        world.advance(&output);
        cyclist_x += cyclist_speed * dt;

        let (p, h) = turn_route(world.x, true);
        let centre = [
            p[0] + h.cos() * rear_axle_to_centre,
            p[1] + h.sin() * rear_axle_to_centre,
        ];
        if cyclist {
            run.nearest = run
                .nearest
                .min((cyclist_x - centre[0]).hypot(cyclist_y - centre[1]));
        }
        run.speeds.push(world.speed);
        run.behind.push(cyclist && cyclist_x < centre[0]);
        if world.x + front >= entry_x && world.x <= exit_x {
            run.inside_peak = run.inside_peak.max(world.speed);
            run.cyclist_ahead_at_entry
                .get_or_insert((cyclist_x - cyclist_size[0] / 2.0) - (world.x + front));
        }
    }
    run.final_x = world.x;
    run
}

/// With the cyclist of [`turn_with_a_cyclist`] coming up from behind, the
/// ego does not run from it -- never faster than on the same road without
/// it while the cyclist is behind it -- keeps to the cap, and lets the
/// cyclist go by before it turns across its path. (Before the follower was
/// left to keep its own gap, the ego sped off ahead of it, far over the
/// cap.)
#[test]
fn yields_to_a_cyclist_coming_up_on_the_inside_of_a_turn() {
    let cap = 2.78;
    let alone = turn_with_a_cyclist(cap, false);
    let run = turn_with_a_cyclist(cap, true);
    let fled = (0..run.speeds.len())
        .filter(|i| run.behind[*i])
        .map(|i| run.speeds[i] - alone.speeds[i])
        .fold(f64::NEG_INFINITY, f64::max);
    // Not to the hundredth: a different search on another road.
    assert!(fled <= 0.2, "ran {fled} m/s faster from the cyclist");
    assert!(
        run.inside_peak <= cap + 0.05,
        "turned at {} m/s",
        run.inside_peak
    );
    let ahead = run
        .cyclist_ahead_at_entry
        .expect("never entered the junction");
    assert!(
        ahead > 0.0,
        "turned in with the cyclist {ahead} m from passing"
    );
    assert!(
        run.nearest > 1.5,
        "came within {} m of the cyclist",
        run.nearest
    );
    assert_eq!(run.fallbacks, 0, "needed the emergency plan");
    assert!(run.final_x > 90.0, "stuck at {}", run.final_x);
}

/// What [`turn_across_a_truck`] saw.
#[derive(Debug)]
struct OncomingRun {
    /// The least gap between the ego's box and the truck's.
    nearest: f64,
    /// Whether the ego stopped for the truck (`oncoming_yielding_to`).
    yielded: bool,
    /// How many steps `safe_headway` had a vehicle to follow (its slack
    /// short of `limits.saturation_m`): the truck, the only one there.
    followed: usize,
    fallbacks: usize,
    final_x: f64,
}

/// [`turn_route`]'s turn mirrored, to the right.
fn right_turn_route(s: f64) -> ([f64; 2], f64) {
    let (p, a) = turn_route(s, true);
    ([p[0], -p[1]], -a)
}

/// Where traffic keeps left, the ego turning right through the junction of
/// [`turn_with_a_cyclist`] under a 10 km/h cap, from 40 m short of it at
/// 6 m/s, across a truck [`TRUCK_SIZE`] coming the other way, `start_m`
/// along its lane from where the junction starts, going straight on in the
/// oncoming lane 3.5 m right of the ego's at 8 m/s, never giving way. With
/// `bend`, that lane comes in round a bend: beyond 30 m past where the
/// junction starts it curves away to the right on a `bend` m radius, over
/// 30 degrees, so that coming round it the truck heads in towards the ego's
/// route ahead, as an S-curved oncoming lane does.
fn turn_across_a_truck(start_m: f64, bend: Option<f64>) -> OncomingRun {
    turn_across(start_m, bend, 8.0, TRUCK_SIZE, (20.0, 6.0))
}

/// [`turn_across_a_truck`] with a road user `size` m driving its lane at
/// `speed` m/s.
fn turn_across(
    start_m: f64,
    bend: Option<f64>,
    speed: f64,
    size: [f64; 2],
    (ego_x, ego_speed): (f64, f64),
) -> OncomingRun {
    let mut config = common::ego_config();
    config.turning.speed_mps = Some(2.778);
    config.driving_side = Some("left".to_string());
    let limits = config.limits.clone();
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.x = ego_x;
    world.speed = ego_speed;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    let (entry_x, exit_x) = (60.0, 80.0);
    let truck_speed = speed;
    // Where the truck is `m` along its lane from where the junction
    // starts, and its heading, driving it towards the junction.
    let on_way = |m: f64| -> ([f64; 2], f64) {
        let straight_m = 30.0;
        let Some(radius) = bend.filter(|_| m > straight_m) else {
            return ([entry_x + m, -3.5], std::f64::consts::PI);
        };
        let top = 30f64.to_radians();
        let turned = ((m - straight_m) / radius).min(top);
        let past = (m - straight_m - radius * turned).max(0.0);
        let (sin, cos) = turned.sin_cos();
        let x = entry_x + straight_m + radius * sin + past * cos;
        let y = -3.5 - radius * (1.0 - cos) - past * sin;
        ([x, y], std::f64::consts::PI - turned)
    };
    let mut truck_m = start_m;
    let mut run = OncomingRun {
        nearest: f64::INFINITY,
        yielded: false,
        followed: 0,
        fallbacks: 0,
        final_x: 0.0,
    };
    for _ in 0..400 {
        let mut input = world.input();
        let (here, heading) = right_turn_route(world.x);
        let (sin, cos) = heading.sin_cos();
        // The rig frame, as seen from the straight-line pose `world.input`
        // gives.
        let to_local = |p: [f64; 2]| {
            let (dx, dy) = (p[0] - here[0], p[1] - here[1]);
            [world.x + cos * dx + sin * dy, -sin * dx + cos * dy]
        };
        input.route = (0..80)
            .map(|i| {
                let r = to_local(right_turn_route(world.x + i as f64 * 2.0).0);
                [r[0] - world.x, r[1], 0.0]
            })
            .collect();
        if world.x < exit_x {
            input.junction_ahead_m = Some((entry_x - world.x).max(0.0));
            input.junction_exit_m = Some(exit_x - world.x);
        }
        let (xy, truck_yaw) = on_way(truck_m);
        let at = to_local(xy);
        let v = [truck_speed * truck_yaw.cos(), truck_speed * truck_yaw.sin()];
        input.actors = vec![Actor {
            pose: Pose::from_xyz_yaw(at[0], at[1], 0.0, truck_yaw - heading),
            velocity_mps: [cos * v[0] + sin * v[1], -sin * v[0] + cos * v[1], 0.0],
            size_m: size,
            heading_unknown: false,
            pedestrian: false,
            two_wheeler: false,
            static_object: false,
        }];
        input.actor_lanes = vec![vec![(0..=300)
            .map(|k| to_local(on_way(truck_m - k as f64).0))
            .collect()]];
        let output = driver.step(&input);
        if output.scalar("stl_fallback") == Some(1.0) {
            run.fallbacks += 1;
        }
        run.yielded |= output
            .scalar("oncoming_yielding_to")
            .is_some_and(|n| n > 0.0);
        if output
            .scalar("min_headway_slack_m")
            .is_some_and(|m| m < limits.saturation_m)
        {
            run.followed += 1;
        }
        let dt = (output.trajectory[0].timestamp_us - world.time_us) as f64 * 1e-6;
        world.advance(&output);
        truck_m -= truck_speed * dt;

        let (p, h) = right_turn_route(world.x);
        let ego = Vehicle {
            xy: [
                p[0] + h.cos() * limits.ego_rear_axle_to_centre_m,
                p[1] + h.sin() * limits.ego_rear_axle_to_centre_m,
            ],
            yaw: h,
            speed: world.speed,
            size: [limits.ego_length_m, limits.ego_width_m],
        };
        let (xy, yaw) = on_way(truck_m);
        let truck = Vehicle {
            xy,
            yaw,
            speed: truck_speed,
            size,
        };
        run.nearest = run.nearest.min(ego.gap(&truck));
    }
    run.final_x = world.x;
    run
}

/// An 8.2 m truck, 2.5 m wide.
const TRUCK_SIZE: [f64; 2] = [8.2, 2.5];

/// The ego of [`turn_across_a_truck`], the truck started where the ego
/// stops for it inside the turn as it comes by, yields to it -- short of
/// where the truck's box, swept along its lane, reaches the ego's way --
/// stands clear of it as it goes by, then turns.
#[test]
fn stands_clear_of_a_long_truck_coming_the_other_way_at_a_turn_across_it() {
    for start_m in [130.0, 150.0] {
        let run = turn_across_a_truck(start_m, None);
        let case = format!("truck from {start_m} m: {run:?}");
        assert!(run.yielded, "never yielded to the truck: {case}");
        assert!(run.nearest > 0.0, "ran into the truck: {case}");
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {case}");
        assert!(run.final_x > 90.0, "stuck: {case}");
    }
}

/// The truck of [`turn_across_a_truck`] following a vehicle ahead in the
/// ego's lane would be a misread: it is coming the other way. Whether its
/// lane runs straight on past the junction or comes round a bend that heads
/// it in towards the ego's route -- its front within the lane's capture half
/// width of the route, ahead -- `safe_headway` never takes it for the
/// vehicle ahead. (It did: it kept a following distance behind it as
/// behind one standing there.)
/// A van 5 m long and 1.9 m wide.
const VAN_SIZE: [f64; 2] = [5.0, 1.9];

/// The ego of [`turn_across`] setting out from rest `ego_x` m along the road
/// (the junction starts at 60 m) across a slow van coming the other way at
/// `speed` (1.5 or 2.2 m/s), `start_m` along its lane from where the
/// junction starts, never giving way: far enough off that the ego may be
/// taken to go first, near enough that it is not far first. Its plans stopped
/// in the van's way inside the turn, the van reaching it there only after
/// the horizon, which such a plan read as clear -- or taken to come where
/// its way enters the ego's, not where it first reaches it, the van came
/// before the ego had gone through -- and the van ran into it standing
/// there, every time. It goes on through, or waits short of the van's way,
/// and is never hit.
#[test]
fn does_not_stop_in_the_way_of_a_slow_van_coming_the_other_way() {
    for (ego_x, start_m, speed) in [
        (50.0, 38.0, 2.2),
        (56.0, 30.0, 2.2),
        (60.0, 26.0, 2.2),
        (48.0, 32.0, 1.5),
        (56.0, 28.0, 1.5),
    ] {
        let run = turn_across(start_m, None, speed, VAN_SIZE, (ego_x, 0.0));
        let case = format!("from {ego_x} m, the van at {speed} m/s from {start_m} m: {run:?}");
        assert!(run.nearest > 0.0, "the van ran into the ego: {case}");
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {case}");
        assert!(run.final_x > 90.0, "stuck: {case}");
    }
}

#[test]
fn a_truck_coming_the_other_way_round_a_bend_is_not_followed() {
    for bend in [None, Some(25.0)] {
        let run = turn_across_a_truck(130.0, bend);
        let case = format!("bend {bend:?}: {run:?}");
        assert_eq!(run.followed, 0, "followed the oncoming truck: {case}");
        assert!(run.yielded, "never yielded to the truck: {case}");
        assert!(run.nearest > 0.0, "ran into the truck: {case}");
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {case}");
        assert!(run.final_x > 90.0, "stuck: {case}");
    }
}

/// What [`pass_a_pedestrian`] saw.
#[derive(Debug)]
struct PassRun {
    /// Where the ego's centre ended up along the road.
    final_x: f64,
    /// The least gap between the ego's side and the pedestrian's while
    /// abreast of it.
    side_gap: f64,
    /// The least clearance `collision_free` measures to the pedestrian.
    clearance: f64,
    fallbacks: usize,
    widened: f64,
    /// How far on the ego's front got while the light was red.
    furthest_front_on_red: f64,
}

/// A red light ahead of [`pass_a_pedestrian_by`]'s pedestrian, and what
/// the runtime reports the pedestrian as.
#[derive(Clone, Copy)]
struct PassSetting {
    /// Where the light's stop line is along the road; it stays red.
    red_line_x: Option<f64>,
    /// Reported as a pedestrian (a `walker.`), not as a vehicle.
    pedestrian: bool,
}

/// A pedestrian standing still `ped_y` left of the centre of an empty
/// straight lane, `ped_x` ahead of the rig origin of an ego starting at rest
/// on the lane's centre, driven for `steps` policy steps with the plan's
/// first pose taken as the next one (lateral motion included).
fn pass_a_pedestrian(
    config: StlDriverConfig,
    speed0: f64,
    ped_x: f64,
    ped_y: f64,
    steps: usize,
) -> PassRun {
    let setting = PassSetting {
        red_line_x: None,
        pedestrian: false,
    };
    pass_a_pedestrian_by(config, speed0, ped_x, ped_y, steps, setting)
}

/// [`pass_a_pedestrian`] with a red light ahead, or the pedestrian
/// reported as one ([`PassSetting`]).
fn pass_a_pedestrian_by(
    config: StlDriverConfig,
    speed0: f64,
    ped_x: f64,
    ped_y: f64,
    steps: usize,
    setting: PassSetting,
) -> PassRun {
    let limits = config.limits.clone();
    let (ego_offsets, ego_radius) = config.ego_footprint();
    let ped_size = [0.33, 0.33];
    let (_, ped_radius) = stl_driver_core::perception::footprint_discs(
        ped_size[0],
        ped_size[1],
        limits.footprint_max_inflation_m,
    );
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.speed = speed0;
    world.lead_x = None;
    (world.green_at_s, world.stop_line_x) = match setting.red_line_x {
        Some(line_x) => (f64::INFINITY, line_x),
        None => (0.0, 1e6),
    };
    world.speed_limit = 13.9;
    let (mut y, mut yaw) = (0.0f64, 0.0f64);
    let mut run = PassRun {
        final_x: 0.0,
        side_gap: f64::INFINITY,
        clearance: f64::INFINITY,
        fallbacks: 0,
        widened: 0.0,
        furthest_front_on_red: f64::NEG_INFINITY,
    };
    for _ in 0..steps {
        let mut input = world.input();
        let (sin, cos) = yaw.sin_cos();
        let to_rig = |px: f64, py: f64| {
            let (dx, dy) = (px - world.x, py - y);
            [cos * dx + sin * dy, -sin * dx + cos * dy]
        };
        input.route = (0..80)
            .map(|i| {
                let r = to_rig(world.x + i as f64 * 2.0, 0.0);
                [r[0], r[1], 0.0]
            })
            .collect();
        input.anchor = Some(Pose::from_xyz_yaw(world.x, y, 0.0, yaw));
        input.actors = vec![Actor {
            pose: Pose::from_xyz_yaw(ped_x, ped_y, 0.0, 0.0),
            velocity_mps: [0.0, 0.0, 0.0],
            size_m: ped_size,
            heading_unknown: false,
            pedestrian: setting.pedestrian,
            two_wheeler: false,
            static_object: false,
        }];
        let output = driver.step(&input);
        if output.scalar("stl_fallback") == Some(1.0) {
            run.fallbacks += 1;
        }
        run.widened = run
            .widened
            .max(output.scalar("pass_widen_m").unwrap_or(0.0));
        let first = output.trajectory[0];
        let x0 = world.x;
        world.advance(&output);
        world.x = x0 + cos * first.x - sin * first.y;
        y += sin * first.x + cos * first.y;
        yaw += first.yaw;

        let (sin, cos) = yaw.sin_cos();
        if world.red() {
            run.furthest_front_on_red = run
                .furthest_front_on_red
                .max(world.x + cos * limits.ego_front_m());
        }
        let centre = [
            world.x + cos * limits.ego_rear_axle_to_centre_m,
            y + sin * limits.ego_rear_axle_to_centre_m,
        ];
        if (centre[0] - ped_x).abs() <= (limits.ego_length_m + ped_size[0]) / 2.0 {
            let gap = (ped_y - centre[1]).abs() - (limits.ego_width_m + ped_size[1]) / 2.0;
            run.side_gap = run.side_gap.min(gap);
        }
        for o in &ego_offsets {
            let disc = [world.x + cos * o, y + sin * o];
            let d = (disc[0] - ped_x).hypot(disc[1] - ped_y);
            run.clearance = run
                .clearance
                .min(d - ego_radius - ped_radius - limits.clearance_m());
        }
    }
    run.final_x = world.x;
    run
}

/// How a cyclist darting out from the kerb ([`a_cyclist_darting_out`]) went.
struct DartOut {
    /// The least gap between the cyclist and the ego's footprint, m.
    nearest: f64,
    /// Steps whose plan braked beyond comfort.
    beyond_comfort: usize,
    /// Steps that needed the emergency plan.
    fallbacks: usize,
    final_x: f64,
}

/// A bus-like ego at 9 m/s under a 2 m/s^2 comfort limit on braking, and a
/// cyclist standing at the left kerb, 3 m from the lane's centre and 28 m
/// ahead of the ego's front, who sets off across the lane at 0.3 s --
/// speeding up across it at 2.5 m/s^2 to 1 m/s, and forward to 1 m/s --
/// and rides on off the far side.
fn a_cyclist_darting_out() -> DartOut {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.1,
        ..common::ego_config()
    };
    config.limits.max_decel_mps2 = 2.0;
    config.limits.max_accel_mps2 = 0.8;
    let limits = config.limits.clone();
    let (front, rear_axle_to_centre) = (limits.ego_front_m(), limits.ego_rear_axle_to_centre_m);
    let (half_length, half_width) = (limits.ego_length_m / 2.0, limits.ego_width_m / 2.0);
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.speed = 9.0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    world.speed_limit = 11.1;
    let cyclist_size: [f64; 2] = [1.5, 0.87];
    let radius = 0.5 * cyclist_size[0].hypot(cyclist_size[1]);
    let (mut cx, mut cy) = (world.x + front + 28.0, 3.0);
    let (mut vx, mut vy) = (0.0f64, 0.0f64);
    let mut run = DartOut {
        nearest: f64::INFINITY,
        beyond_comfort: 0,
        fallbacks: 0,
        final_x: 0.0,
    };
    for _ in 0..120 {
        let mut input = world.input();
        let heading = if vx.hypot(vy) > 0.1 {
            vy.atan2(vx)
        } else {
            -std::f64::consts::FRAC_PI_2
        };
        input.actors = vec![Actor {
            pose: Pose::from_xyz_yaw(cx, cy, 0.0, heading),
            velocity_mps: [vx, vy, 0.0],
            size_m: cyclist_size,
            heading_unknown: false,
            pedestrian: false,
            two_wheeler: false,
            static_object: false,
        }];
        let output = driver.step(&input);
        if output.scalar("stl_beyond_comfort") == Some(1.0) {
            run.beyond_comfort += 1;
        }
        if output.scalar("stl_fallback") == Some(1.0) {
            run.fallbacks += 1;
        }
        let dt = (output.trajectory[0].timestamp_us - world.time_us) as f64 * 1e-6;
        world.advance(&output);
        if world.time_s() > 0.3 {
            vy = (vy - 2.5 * dt).max(-1.0);
            vx = (vx + 2.5 * dt).min(1.0);
        }
        cx += vx * dt;
        cy += vy * dt;
        // From the cyclist's bounding circle to the ego's box.
        let centre = world.x + rear_axle_to_centre;
        let dx = ((cx - centre).abs() - half_length).max(0.0);
        let dy = (cy.abs() - half_width).max(0.0);
        run.nearest = run.nearest.min(dx.hypot(dy) - radius);
    }
    run.final_x = world.x;
    run
}

/// A slow, heavy vehicle: it cruises at 11.1 m/s, so a plan takes 44 m to
/// settle a lateral offset (`rollout::kinematics`), and once the ego stands
/// beside an obstacle no plan moves it across quickly.
fn bus() -> StlDriverConfig {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.1111,
        ..common::ego_config()
    };
    config.limits.max_accel_mps2 = 0.8;
    config.limits.max_decel_mps2 = 2.0;
    config
}

/// A pedestrian standing still at the lane's edge -- 1.1 m left of its
/// centre, or 1.3 m with its side 0.2 m clear of the ego's path -- is gone
/// round after the wait, `collision_free` holding all the way and the
/// emergency plan never needed. The shift round it is sized by the discs
/// that rule judges by: sized by the boxes alone, 0.2 m short of the rule
/// beside it, the ego came too near and braked hard. And one that stands
/// clear of the ego's path but still in its lane, followed as a lead, is
/// passed rather than queued behind for ever.
#[test]
fn goes_round_a_pedestrian_standing_at_the_lane_edge() {
    let side_margin = common::ego_config().passing.side_margin_m;
    for ped_y in [1.1, 1.3] {
        let run = pass_a_pedestrian(bus(), 0.0, 50.0, ped_y, 400);
        assert!(run.final_x > 70.0, "stuck behind the pedestrian: {run:?}");
        assert!(run.clearance >= 0.0, "broke collision_free: {run:?}");
        assert!(run.side_gap >= side_margin, "passed too close: {run:?}");
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {run:?}");
    }
}

/// A pedestrian standing at the lane's edge, with a red light's line
/// further on than the ego needs to get past it: the light is not what the
/// pedestrian stands for, so it is gone round as with no light, and the ego
/// stops at the line. (Held back for the light, the ego stood behind the
/// pedestrian for as long as the light was red.) The same box reported as
/// a vehicle is still waited behind: it may be queued at the light.
#[test]
fn goes_round_a_pedestrian_at_the_lane_edge_short_of_a_red_light() {
    let front = bus().limits.ego_front_m();
    let (ped_x, line_x) = (30.0, 100.0);
    let by = |pedestrian| {
        let setting = PassSetting {
            red_line_x: Some(line_x),
            pedestrian,
        };
        pass_a_pedestrian_by(bus(), 0.0, ped_x, 1.1, 400, setting)
    };
    let run = by(true);
    assert!(
        run.final_x > ped_x + 20.0,
        "stuck behind the pedestrian: {run:?}"
    );
    assert!(
        run.furthest_front_on_red <= line_x,
        "crossed the line on red: {run:?}"
    );
    assert!(run.clearance >= 0.0, "broke collision_free: {run:?}");
    assert!(
        run.side_gap >= bus().passing.side_margin_m,
        "passed too close: {run:?}"
    );
    assert_eq!(run.fallbacks, 0, "needed the emergency plan: {run:?}");
    let run = by(false);
    assert!(
        run.final_x + front < ped_x,
        "went round what may be queued: {run:?}"
    );
}

/// From a standstill 2.6 m short of a pedestrian at the lane's edge, no
/// plan forward can take on the shift before it is beside it: the pass
/// stalls, widens its shift until a plan gets by, and goes round. (Without
/// the widening it waited there for ever.) A red light far beyond the
/// pedestrian is not what holds it there, and it widens all the same.
#[test]
fn a_pass_stalled_beside_its_obstacle_widens_until_it_gets_by() {
    let under_red = PassSetting {
        red_line_x: Some(80.0),
        pedestrian: true,
    };
    for run in [
        pass_a_pedestrian(bus(), 0.0, 6.5, 1.1, 300),
        pass_a_pedestrian_by(bus(), 0.0, 6.5, 1.1, 300, under_red),
    ] {
        assert!(run.widened > 0.0, "never widened: {run:?}");
        assert!(run.final_x > 20.0, "stuck behind the pedestrian: {run:?}");
        assert!(run.clearance >= 0.0, "broke collision_free: {run:?}");
        assert!(
            run.furthest_front_on_red <= 80.0,
            "crossed the line on red: {run:?}"
        );
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {run:?}");
    }
}

/// `passing.side_margin_m` is the least edge-to-edge gap of a pass: at
/// 1.0 m, the ego keeps a metre between its side and the pedestrian's.
#[test]
fn the_side_margin_is_the_least_gap_beside_what_is_passed() {
    let mut config = bus();
    config.passing.side_margin_m = 1.0;
    let run = pass_a_pedestrian(config, 0.0, 50.0, 1.1, 400);
    assert!(run.final_x > 70.0, "stuck behind the pedestrian: {run:?}");
    assert!(run.side_gap >= 1.0, "passed too close: {run:?}");
    assert!(run.clearance >= 0.0, "broke collision_free: {run:?}");
}

/// [`a_cyclist_darting_out`]: braking at the comfort limit cannot keep
/// clear of the cyclist, so every comfortable plan breaks `collision_free`,
/// and the policy brakes harder than comfort allows rather than driving the
/// plan that, as forecast, races past in front of the cyclist -- and goes on
/// once the cyclist is across. (It used to hold its speed, brake at the
/// comfort limit only once the cyclist was in its lane, and run into it.)
#[test]
fn brakes_beyond_comfort_for_a_cyclist_darting_out() {
    let run = a_cyclist_darting_out();
    assert!(run.beyond_comfort > 0, "never braked beyond comfort");
    assert!(
        run.nearest > 0.5,
        "came within {} m of the cyclist",
        run.nearest
    );
    assert!(run.final_x > 40.0, "stuck at {}", run.final_x);
    assert_eq!(run.fallbacks, 0, "needed the emergency plan");
}

/// A vehicle of the closed loop round a parked one: where its centre is, its
/// heading, its speed along it and its size.
#[derive(Clone, Copy, Debug)]
struct Vehicle {
    xy: [f64; 2],
    yaw: f64,
    speed: f64,
    size: [f64; 2],
}

impl Vehicle {
    fn at(x: f64, y: f64, yaw: f64, speed: f64) -> Vehicle {
        Vehicle {
            xy: [x, y],
            yaw,
            speed,
            size: [4.5, 2.0],
        }
    }

    fn corners(&self) -> [[f64; 2]; 4] {
        let (sin, cos) = self.yaw.sin_cos();
        let (l, w) = (self.size[0] / 2.0, self.size[1] / 2.0);
        let at = |a: f64, b: f64| {
            [
                self.xy[0] + a * l * cos - b * w * sin,
                self.xy[1] + a * l * sin + b * w * cos,
            ]
        };
        [at(1.0, 1.0), at(1.0, -1.0), at(-1.0, -1.0), at(-1.0, 1.0)]
    }

    /// The gap between two boxes, as `collision_free` measures it: apart,
    /// the least distance between them (from a corner of one to a side of
    /// the other -- two convex polygons apart come nearest at a vertex of
    /// one); overlapping, minus the least overlap along the four sides'
    /// normals. (The separation along the axis that separates them most,
    /// taken before, is no distance where they come nearest corner to
    /// corner: there it reads short of it. A truck's rear corner and a
    /// car's front one, 0.716 m apart, read 0.592 m.)
    fn gap(&self, other: &Vehicle) -> f64 {
        let (a, b) = (self.corners(), other.corners());
        let half_pi = std::f64::consts::FRAC_PI_2;
        let separation = [self.yaw, self.yaw + half_pi, other.yaw, other.yaw + half_pi]
            .iter()
            .map(|yaw| {
                let axis = [yaw.cos(), yaw.sin()];
                let span = |box_: &[[f64; 2]; 4]| {
                    box_.iter()
                        .map(|q| q[0] * axis[0] + q[1] * axis[1])
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                            (lo.min(v), hi.max(v))
                        })
                };
                let ((a_lo, a_hi), (b_lo, b_hi)) = (span(&a), span(&b));
                (b_lo - a_hi).max(a_lo - b_hi)
            })
            .fold(f64::NEG_INFINITY, f64::max);
        if separation <= 0.0 {
            return separation;
        }
        // From corner `p` to the side `q`-`r`.
        let to_side = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
            let (dx, dy) = (r[0] - q[0], r[1] - q[1]);
            let t =
                (((p[0] - q[0]) * dx + (p[1] - q[1]) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
            (p[0] - q[0] - t * dx).hypot(p[1] - q[1] - t * dy)
        };
        let mut nearest = f64::INFINITY;
        for i in 0..4 {
            for j in 0..4 {
                let k = (j + 1) % 4;
                nearest = nearest
                    .min(to_side(a[i], b[j], b[k]))
                    .min(to_side(b[i], a[j], a[k]));
            }
        }
        nearest
    }
}

/// What [`round_a_parked_car`] saw.
#[derive(Debug)]
struct ParkedRun {
    /// Where the ego's rear axle ended up along the road.
    final_x: f64,
    /// The least gap between the ego's box and any other's.
    nearest: f64,
    /// How far the ego's centre had moved off its lane, at most, while
    /// traffic was still to come by in the lane it moves into.
    out_before_clear: f64,
    /// When the indicator first showed the side of the pass, and when the
    /// ego's centre was first 0.5 m off its lane, s.
    signalled_s: Option<f64>,
    moved_out_s: Option<f64>,
}

/// The tightest a car steers, 1/m: a 2.8 m wheelbase at 35 degrees.
const MAX_CURVATURE: f64 = 0.25;

/// An ego on the centre of a straight lane along x, starting at `speed0`,
/// with `parked` standing still ahead and `traffic` driving straight on at
/// its own speed, never giving way: driven for `steps` policy steps with
/// the plan's first pose and speed taken as the next ones. `clear` tells,
/// from the traffic and the ego's rear axle x, whether all of it that the
/// pass has to let by has come by.
fn round_a_parked_car(
    speed0: f64,
    parked: Vehicle,
    traffic: Vec<Vehicle>,
    steps: usize,
    clear: impl Fn(&[Vehicle], f64) -> bool,
) -> ParkedRun {
    round_parked_cars(
        common::ego_config(),
        speed0,
        &[parked],
        Ground::Unbounded,
        traffic,
        steps,
        clear,
    )
}

/// Where [`round_parked_cars`] has road.
#[derive(Clone)]
enum Ground {
    /// Everywhere: the policy has no map.
    Unbounded,
    /// `[left, right]` either side of the lane's centre, as a step's input
    /// carries it.
    Extents([f64; 2]),
    /// Over each `(low y, high y)` across the road, as a map says.
    Mapped(Vec<(f64, f64)>),
}

/// [`round_a_parked_car`], with every one of `parked` standing still ahead,
/// on `ground`.
fn round_parked_cars(
    config: StlDriverConfig,
    speed0: f64,
    parked: &[Vehicle],
    ground: Ground,
    traffic: Vec<Vehicle>,
    steps: usize,
    clear: impl Fn(&[Vehicle], f64) -> bool,
) -> ParkedRun {
    round_parked_cars_seen(config, speed0, parked, ground, traffic, steps, clear, None)
}

/// How far the runtime reports road users, m, on a road posted at a
/// limit, m/s ([`round_parked_cars_seen`]).
#[derive(Clone, Copy)]
struct Seen {
    range_m: f64,
    limit_mps: f64,
}

/// [`round_parked_cars`], on a road posted at `seen`'s limit (else
/// 13.9 m/s), the runtime reporting only the road users whose centre is
/// within its range of the ego's rig, and saying so (`actor_range_m`).
#[allow(clippy::too_many_arguments)]
fn round_parked_cars_seen(
    config: StlDriverConfig,
    speed0: f64,
    parked: &[Vehicle],
    ground: Ground,
    mut traffic: Vec<Vehicle>,
    steps: usize,
    clear: impl Fn(&[Vehicle], f64) -> bool,
    seen: Option<Seen>,
) -> ParkedRun {
    let limits = config.limits.clone();
    let mut driver = StlDriver::new(config).unwrap();
    let mut map = match &ground {
        Ground::Mapped(spans) => Some(Strips::new(spans)),
        _ => None,
    };
    let mut world = World::new();
    world.speed = speed0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    world.speed_limit = seen.map_or(13.9, |seen| seen.limit_mps);
    let (mut y, mut yaw) = (0.0f64, 0.0f64);
    let mut lit = TurnIndicator::Disable;
    let mut run = ParkedRun {
        final_x: 0.0,
        nearest: f64::INFINITY,
        out_before_clear: 0.0,
        signalled_s: None,
        moved_out_s: None,
    };
    let side = -parked[0].xy[1].signum();
    let toward = if side > 0.0 {
        TurnIndicator::EnableLeft
    } else {
        TurnIndicator::EnableRight
    };
    for _ in 0..steps {
        let mut input = world.input();
        let (sin, cos) = yaw.sin_cos();
        let to_rig = |px: f64, py: f64| {
            let (dx, dy) = (px - world.x, py - y);
            [cos * dx + sin * dy, -sin * dx + cos * dy]
        };
        input.route = (0..80)
            .map(|i| {
                let r = to_rig(world.x + i as f64 * 2.0, 0.0);
                [r[0], r[1], 0.0]
            })
            .collect();
        input.anchor = Some(Pose::from_xyz_yaw(world.x, y, 0.0, yaw));
        if let Ground::Extents([left, right]) = ground {
            input.road_extents = Some(RoadExtents {
                left_m: vec![left; input.route.len()],
                right_m: vec![right; input.route.len()],
            });
        }
        input.actor_range_m = seen.map(|seen| seen.range_m);
        let in_range = |v: &Vehicle| {
            seen.is_none_or(|seen| (v.xy[0] - world.x).hypot(v.xy[1] - y) <= seen.range_m)
        };
        input.actors = parked
            .iter()
            .chain(&traffic)
            .filter(|v| in_range(v))
            .map(|v| Actor {
                pose: Pose::from_xyz_yaw(v.xy[0], v.xy[1], 0.0, v.yaw),
                velocity_mps: [v.speed * v.yaw.cos(), v.speed * v.yaw.sin(), 0.0],
                size_m: v.size,
                heading_unknown: false,
                pedestrian: false,
                two_wheeler: false,
                static_object: false,
            })
            .collect();
        let trace = match map.as_mut() {
            Some(map) => driver.step_traced_with_road(&input, Some(map)),
            None => driver.step_traced(&input),
        };
        let output = &trace.output;
        if output.turn_indicator != TurnIndicator::NoCommand {
            lit = output.turn_indicator;
        }
        if lit == toward && run.signalled_s.is_none() {
            run.signalled_s = Some(world.time_s());
        }
        let first = output.trajectory[0];
        let dt = (first.timestamp_us - world.time_us) as f64 * 1e-6;
        // The plan's own speed: a first pose a step away from rest reads
        // as a slower start than the plan makes. The emergency plan's from
        // its first pose.
        match trace
            .solution
            .as_ref()
            .filter(|_| output.scalar("stl_fallback") == Some(0.0))
        {
            Some(solution) => {
                world.speed = solution.signal.get(0, 0);
                // A car standing still is not braking, whatever the plan
                // standing it there commands.
                world.accel = solution.signal.get(0, 1);
                if world.speed <= 0.0 {
                    world.accel = world.accel.max(0.0);
                }
            }
            None => {
                // Covered at the mean of the step's speeds, as every plan's
                // stations are integrated: it ends at twice the chord's.
                let speed = (2.0 * first.x.hypot(first.y) / dt - world.speed).max(0.0);
                world.accel = (speed - world.speed) / dt;
                world.speed = speed;
            }
        }
        world.time_us = first.timestamp_us;
        world.x += cos * first.x - sin * first.y;
        y += sin * first.x + cos * first.y;
        // Turned no tighter than a car can steer (`MAX_CURVATURE`): a plan
        // from rest heads off sideways before it has moved.
        let turn = MAX_CURVATURE * first.x.hypot(first.y);
        yaw += first.yaw.clamp(-turn, turn);
        for v in traffic.iter_mut() {
            v.xy[0] += v.speed * v.yaw.cos() * dt;
            v.xy[1] += v.speed * v.yaw.sin() * dt;
        }

        let ego = Vehicle {
            xy: [
                world.x + yaw.cos() * limits.ego_rear_axle_to_centre_m,
                y + yaw.sin() * limits.ego_rear_axle_to_centre_m,
            ],
            yaw,
            speed: world.speed,
            size: [limits.ego_length_m, limits.ego_width_m],
        };
        for v in parked.iter().chain(&traffic) {
            run.nearest = run.nearest.min(ego.gap(v));
        }
        let out = ego.xy[1] * side;
        if !clear(&traffic, world.x) {
            run.out_before_clear = run.out_before_clear.max(out);
        }
        if out > 0.5 && run.moved_out_s.is_none() {
            run.moved_out_s = Some(world.time_s());
        }
    }
    run.final_x = world.x;
    run
}

/// Going round a car parked in its lane into the next lane the same way,
/// with a faster car coming up behind in that lane: the ego waits in its
/// lane, the indicator on, until the car has gone by, and only then moves
/// out and round. (It moved out a little at a time, its plans each moving
/// it too little sideways to count the car coming up behind, and was hit.)
#[test]
fn waits_for_a_car_coming_up_beside_before_going_round_a_parked_one() {
    for (parked_x, behind_x) in [(12.0, -30.0), (10.0, -25.0), (18.0, -40.0)] {
        let parked = Vehicle::at(parked_x, 0.6, 0.0, 0.0);
        let behind = Vehicle::at(behind_x, -3.2, 0.0, 8.3);
        // Gone by once its rear is past the ego's front.
        let clear = |traffic: &[Vehicle], x: f64| traffic[0].xy[0] - 2.25 > x + 3.75;
        let run = round_a_parked_car(0.0, parked, vec![behind], 150, clear);
        let case = format!("parked at {parked_x}, car behind at {behind_x}: {run:?}");
        assert!(run.nearest > 0.3, "{case}");
        assert!(
            run.out_before_clear < 0.5,
            "moved out in front of it: {case}"
        );
        assert!(run.final_x > parked_x + 10.0, "never went round: {case}");
        let (signalled, moved) = (run.signalled_s.unwrap(), run.moved_out_s.unwrap());
        assert!(moved - signalled >= 3.0, "moved out unsignalled: {case}");
    }
}

/// Going round a car parked in its lane, set a little across it, into the
/// lane of oncoming traffic: the ego waits in its lane, far enough back to
/// get round, while the traffic comes by, then goes round. (Held up by the
/// traffic part way through the pass, it crept on along its lane, leaving
/// the move out behind it, and ended up so close behind the car that no
/// plan could get round it -- or across the oncoming lane.)
#[test]
fn waits_in_its_lane_for_oncoming_traffic_then_goes_round_a_parked_car() {
    for parked_yaw_deg in [-10.0f64, 0.0, 10.0] {
        let parked = Vehicle::at(40.0, -0.7, parked_yaw_deg.to_radians(), 0.0);
        let oncoming = (0..2)
            .map(|k| Vehicle::at(75.0 + 20.0 * k as f64, 3.6, std::f64::consts::PI, 5.0))
            .collect();
        // Come by once each one's rear is behind the ego's rear axle.
        let clear = |traffic: &[Vehicle], x: f64| traffic.iter().all(|v| v.xy[0] + 2.25 < x);
        let run = round_a_parked_car(5.0, parked, oncoming, 300, clear);
        let case = format!("parked at {parked_yaw_deg} deg: {run:?}");
        assert!(run.nearest > 0.3, "{case}");
        assert!(
            run.out_before_clear < 0.5,
            "moved out into the traffic: {case}"
        );
        assert!(run.final_x > 55.0, "never went round: {case}");
    }
}

/// Going round a car parked in its lane, from rest, into the lane of an
/// oncoming car that never gives way, started at a sweep of distances: the
/// ego goes round only if the car cannot reach it before it is back in its
/// lane, and otherwise waits in its lane until the car has come by. (The way
/// round was looked over a fixed 4 s: an oncoming car farther off than that
/// when the pass set out still met the ego, which was slower getting past
/// the parked car and back than 4 s, in the oncoming lane.)
#[test]
fn going_round_a_parked_car_from_rest_waits_until_oncoming_traffic_cannot_meet_it() {
    let config = common::ego_config();
    // Straight away: once the passing rules have waited and the indicator
    // has been on for its lead.
    let straight_away = config.passing.wait_s + config.signalling.lane_change_lead_s;
    for (speed, starts) in [
        (8.0, vec![60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 200.0]),
        (13.9, vec![100.0, 160.0, 220.0, 300.0]),
    ] {
        for &start in &starts {
            let parked = Vehicle::at(12.0, -0.7, 0.0, 0.0);
            let oncoming = vec![Vehicle::at(start, 3.6, std::f64::consts::PI, speed)];
            // Come by once its rear is behind the ego's rear axle.
            let clear = |traffic: &[Vehicle], x: f64| traffic[0].xy[0] + 2.25 < x;
            let run = round_a_parked_car(0.0, parked, oncoming, 400, clear);
            let case = format!("oncoming at {speed} m/s from {start} m: {run:?}");
            assert!(run.nearest > 0.3, "{case}");
            assert!(run.final_x > 30.0, "never went round: {case}");
            if start == *starts.last().unwrap() {
                // Far enough off to go round before it comes by.
                let moved = run.moved_out_s.unwrap();
                assert!(moved < straight_away, "waited for it: {case}");
            } else {
                assert!(
                    run.out_before_clear < 0.5,
                    "moved out into the oncoming car's way: {case}"
                );
            }
        }
    }
}

/// Going round two cars parked one after the other in the ego's lane, at
/// the kerb's side of it, slow to speed up: with room between them for one
/// car or a few, the ego goes round both as one; with room enough to get
/// back in between, round one and then the other. (It went round only the
/// nearer: close together, its shift was given back into the second, and
/// it stood beside the first for ever; farther apart, it signalled for the
/// second only once nearly back in its lane, and was held so long that,
/// close behind it, it could no longer get round.)
#[test]
fn goes_round_two_cars_parked_one_after_the_other() {
    let mut config = common::ego_config();
    config.limits.max_accel_mps2 = 0.9;
    for spacing in [10.0, 25.0, 50.0] {
        for y in [-0.55, -0.4] {
            let parked = [
                Vehicle::at(40.0, y, 0.0, 0.0),
                Vehicle::at(40.0 + spacing, y, 0.0, 0.0),
            ];
            let run = round_parked_cars(
                config.clone(),
                6.5,
                &parked,
                Ground::Unbounded,
                Vec::new(),
                450,
                |_, _| true,
            );
            let case = format!("{spacing} m apart, {y} m off the lane: {run:?}");
            assert!(run.nearest > 0.3, "{case}");
            assert!(run.final_x > parked[1].xy[0] + 10.0, "never got by: {case}");
        }
    }
}

/// [`goes_round_two_cars_parked_one_after_the_other`] on a road reaching
/// little beyond the next lane, the second car nearer the lane's centre
/// than the first: with room for the shift beside both, the pass goes by
/// the second too. (Only the first was excused as what was gone round: the
/// second, close beside the ego, held it up as if it were in the way, and
/// the ego came to a stand beside the two for ever.) On a road leaving
/// less than the clearance beside them, the ego does not go round: what is
/// gone round is excused from `collision_free`, and the pass cut back to
/// the road went by 0.55 m from a car the clearance asked 0.94 m of.
#[test]
fn goes_round_two_cars_parked_one_after_the_other_on_a_narrow_road() {
    let mut config = common::ego_config();
    config.limits.max_accel_mps2 = 0.9;
    for (first, second) in [([26.0, -0.9], [36.0, -0.45]), ([18.0, -1.0], [24.0, -0.6])] {
        let parked = [
            Vehicle::at(first[0], first[1], 0.0, 0.0),
            Vehicle::at(second[0], second[1], 0.0, 0.0),
        ];
        for (left, gets_by) in [(4.5, true), (2.8, false)] {
            let run = round_parked_cars(
                config.clone(),
                6.5,
                &parked,
                Ground::Extents([left, 3.0]),
                Vec::new(),
                400,
                |_, _| true,
            );
            let case = format!("{first:?} and {second:?}, {left} m left: {run:?}");
            assert!(run.nearest > 0.3, "{case}");
            assert_eq!(run.final_x > second[0] + 10.0, gets_by, "{case}");
        }
    }
}

/// Going round two cars parked one after the other, a little more than a
/// car's length apart, on a road posted at 50 km/h whose road users are
/// reported as far as 300 m: from where the ego waits behind them, the way
/// round both as one needs more than 300 m of sight, the way round the
/// first alone less, and the gap leaves room to get back into the lane
/// between them and set out round the second from there. The ego goes
/// round the first, back into its lane, and then round the second.
/// (Gone round only as one, the pass waited behind the first for good with
/// no road user in sight.)
#[test]
fn goes_round_two_parked_cars_in_stages_where_the_way_round_both_is_not_seen() {
    let seen = Seen {
        range_m: 300.0,
        limit_mps: 13.9,
    };
    for (gap, speed0) in [(36.0, 0.0), (40.0, 6.5)] {
        let first = Vehicle::at(40.0, -0.9, 0.0, 0.0);
        let second = Vehicle::at(40.0 + 4.5 + gap, -0.9, 0.0, 0.0);
        let run = round_parked_cars_seen(
            common::ego_config(),
            speed0,
            &[first, second],
            Ground::Unbounded,
            Vec::new(),
            500,
            |_, _| true,
            Some(seen),
        );
        let case = format!("{gap} m apart, from {speed0} m/s: {run:?}");
        assert!(run.nearest > 0.3, "{case}");
        assert!(run.final_x > second.xy[0] + 10.0, "never got by: {case}");
    }
    // A car coming the other way at the limit, out of range when the ego
    // sets out: wherever it meets the ego, the ego is in its lane.
    for start in [360.0, 420.0, 480.0] {
        let first = Vehicle::at(40.0, -0.9, 0.0, 0.0);
        let second = Vehicle::at(40.0 + 4.5 + 36.0, -0.9, 0.0, 0.0);
        let oncoming = Vehicle::at(start, 3.6, std::f64::consts::PI, seen.limit_mps);
        // Near: from a little ahead of the ego's front to its rear.
        let clear = |traffic: &[Vehicle], x: f64| {
            let t = traffic[0].xy[0];
            t - 2.25 > x + 20.0 || t + 2.25 < x - 5.0
        };
        let run = round_parked_cars_seen(
            common::ego_config(),
            0.0,
            &[first, second],
            Ground::Unbounded,
            vec![oncoming],
            600,
            clear,
            Some(seen),
        );
        let case = format!("oncoming from {start} m: {run:?}");
        assert!(run.nearest > 0.3, "{case}");
        assert!(run.out_before_clear < 0.5, "out as it met it: {case}");
        assert!(run.final_x > second.xy[0] + 10.0, "never got by: {case}");
    }
}

/// Going round a car parked in the ego's lane, into the lane of oncoming
/// traffic where a car stands facing the ego a little beyond it -- still,
/// or creeping on at 0.08 m/s or 0.23 m/s, slower than counts as moving
/// (`stopped_speed_mps`) -- in the band the pass sweeps: the ego does not
/// go round, and keeps to its lane. (Only road users moving faster than
/// that were looked for in the way round, and the stopped ones gathered
/// were only those in the ego's own lane: the ego went round into the
/// lane the car stood in, stopped head on to it, and the creeping car
/// drove on into it.)
#[test]
fn does_not_go_round_into_a_car_standing_or_creeping_in_the_way_round() {
    for speed in [0.0, 0.08, 0.23] {
        let parked = Vehicle::at(30.0, -0.7, 0.0, 0.0);
        let standing = Vehicle::at(42.0, 2.6, std::f64::consts::PI, speed);
        let run = round_parked_cars(
            common::ego_config(),
            5.0,
            &[parked],
            Ground::Unbounded,
            vec![standing],
            300,
            |_, _| false,
        );
        let case = format!("standing car at {speed} m/s: {run:?}");
        assert!(run.nearest > 0.3, "{case}");
        assert!(run.out_before_clear < 0.5, "went round into it: {case}");
    }
}

/// Going round a car parked at the kerb's side of the ego's lane, on a map
/// with nothing mapped between that lane's edge and the oncoming lane's for
/// 1.7 m -- an area painted between two solid lines, where a median widens
/// towards a junction -- and that runs on to another lane beyond the kerb's
/// side the same way. (The pass was kept to
/// the ego's own lane, too narrow to get by in: the ego stood behind the
/// car for good, its indicator on.)
#[test]
fn goes_round_a_parked_car_across_an_unmapped_painted_area() {
    let parked = [Vehicle {
        size: [4.6, 1.8],
        ..Vehicle::at(30.0, 0.6, 0.0, 0.0)
    }];
    let ground = Ground::Mapped(vec![(-9.7, -6.4), (-6.4, -3.2), (-1.5, 1.5), (3.0, 6.3)]);
    let run = round_parked_cars(
        common::ego_config(),
        6.0,
        &parked,
        ground.clone(),
        Vec::new(),
        300,
        |_, _| true,
    );
    assert!(run.nearest > 0.3, "{run:?}");
    assert!(
        run.final_x > parked[0].xy[0] + 10.0,
        "never got by: {run:?}"
    );
    // Kept to its own lane, it does not.
    let mut config = common::ego_config();
    config.limits.road_bridge_m = 0.0;
    let run = round_parked_cars(config, 6.0, &parked, ground, Vec::new(), 300, |_, _| true);
    assert!(run.final_x < parked[0].xy[0], "{run:?}");
}

/// A truck (8.0 m x 2.9 m) parked at the kerb, passed by a car whose side
/// margin is a metre and whose limits are a campaign's (pace 0.64 m/s^2,
/// braking 2 m/s^2): seen from a cruise far off, it is gone round with the
/// whole taper its speed needs; seen too late for that -- the car coming
/// up at 9.6 m/s or 5 m/s with less room than the taper takes -- the car
/// stops behind it first and goes round from rest. Either way the gap
/// beside it, the least distance box to box, is never under the margin.
/// (Committed a few metres before the truck at 2.2 m/s, the shift was taken
/// on over 6 m, the car arrived yawed and crept by at 0.98 m, #4193.)
#[test]
fn goes_round_a_parked_truck_with_its_whole_taper_or_from_rest() {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.111,
        ..common::ego_config()
    };
    config.limits.max_accel_mps2 = 0.8;
    config.limits.pace_accel_mps2 = 0.64;
    config.limits.rss_response_accel_mps2 = 0.8;
    config.limits.max_decel_mps2 = 2.0;
    config.limits.collision_margin_m = 1.0;
    config.limits.ego_width_m = 2.096;
    config.limits.ego_length_m = 4.552;
    config.passing.side_margin_m = 1.0;
    for (x, y, v0) in [
        (80.0, 0.75, 9.6),
        (35.0, 0.75, 9.6),
        (30.0, 0.6, 5.0),
        (25.0, 0.75, 0.0),
    ] {
        let parked = [Vehicle {
            size: [8.004, 2.912],
            ..Vehicle::at(x, y, 0.0, 0.0)
        }];
        let run = round_parked_cars(
            config.clone(),
            v0,
            &parked,
            Ground::Unbounded,
            Vec::new(),
            500,
            |_, _| true,
        );
        let what = format!("truck at ({x}, {y}), from {v0} m/s: {run:?}");
        assert!(run.final_x > x + 20.0, "never got by: {what}");
        assert!(run.nearest >= 1.0, "passed too close: {what}");
    }
}

/// SIF-NEAR-1 #1 on cmm, its scene on a made-up bus (7.0 m x 2.5 m,
/// turning no tighter than 8.0 m): a child standing 1.1 m left of the
/// route, the bus at rest with its rig 12.9 m short of the child's rear,
/// 1.0 m kept from it. On mini-carla the bus set out on a pass laid as a
/// half cosine, whose curvature its wheels could not step to, the pass
/// laid out afresh from where it was at every step while it was in its
/// lane, and it braked to a stop 0.3 m short of the child. Laid out as the
/// plans drive it, from where it set out, the pass gets by with the gap.
/// (This loop turns the ego as the plan asks at once, so it does not by
/// itself bring back the old failure; `goes_round_a_parked_truck_with_its_whole_taper_or_from_rest`'s
/// truck at 35 m does, laid out afresh.)
#[test]
fn a_pass_set_out_from_rest_is_laid_out_from_where_it_set_out() {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.111,
        ..common::ego_config()
    };
    config.limits.ego_length_m = 7.0;
    config.limits.ego_width_m = 2.5;
    config.limits.max_curvature_per_m = Some(1.0 / 8.0);
    config.limits.collision_margin_m = 1.0;
    config.limits.ego_tracking_error_m = Some(0.0);
    config.passing.side_margin_m = 1.0;
    let child = [Vehicle {
        size: [0.37, 0.37],
        ..Vehicle::at(12.9 + 0.185, 1.1, 0.0, 0.0)
    }];
    let run = round_parked_cars(
        config,
        0.0,
        &child,
        Ground::Unbounded,
        Vec::new(),
        400,
        |_, _| true,
    );
    assert!(run.final_x > 30.0, "never got by: {run:?}");
    assert!(run.nearest >= 1.0 - 1e-6, "passed too close: {run:?}");
}

/// A truck (8.0 m x 2.9 m) parked 0.65 m off the lane's centre, its rear
/// 11.65 m ahead of a car coming up at 6.85 m/s (NIF-CWSTOP-1 #5, the
/// campaign's settings: a 4.55 m x 2.10 m car, cruising at 11.1 m/s): too
/// close to go round at speed, the car stops behind it and goes round from
/// rest, with the side margin to spare. (The loop fed the plan standing the
/// car still back as its measured deceleration, -3.9 m/s^2, so no plan
/// could pull away within the horizon, and it stood there for good.)
#[test]
fn goes_round_a_truck_seen_too_late_from_a_standstill() {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.111,
        ..common::ego_config()
    };
    config.limits.ego_width_m = 2.096;
    config.limits.ego_length_m = 4.552;
    // The campaign's car kept 0.6 m from every actor and beside a pass (a
    // requirement's gap; its own tracking error is not measured). At the
    // default clearance, the largest measured of any vehicle (a bus's,
    // 0.942 m), the shift round the truck is 0.65 + 1.456 + 1.048 + 0.992 =
    // 4.15 m, past `max_shift_m` (3.5 m): no way round.
    config.limits.collision_margin_m = 0.6;
    config.limits.ego_tracking_error_m = Some(0.0);
    config.passing.side_margin_m = 0.6;
    let margin = config.passing.side_margin_m;
    let truck = |rear_m: f64| {
        [Vehicle {
            size: [8.004, 2.912],
            ..Vehicle::at(rear_m + 4.002, 0.65, 0.0, 0.0)
        }]
    };
    let run = round_parked_cars(
        config.clone(),
        6.85,
        &truck(11.65),
        Ground::Unbounded,
        Vec::new(),
        400,
        |_, _| true,
    );
    assert!(run.final_x > 40.0, "never got by: {run:?}");
    assert!(run.nearest >= margin, "passed too close: {run:?}");
    // Stopped with its rig 6.44 m behind the truck, where the campaign's
    // car came to rest: the pass, taken on from rest over the tightest
    // taper a car turns (7.03 m for its 2.50 m shift), swings the car's
    // front-left corner to within 0.577 m of the truck's rear corner, short
    // of `collision_margin_m` (0.6 m) -- no plan following it keeps
    // `collision_free` -- so it keeps behind rather than squeeze by: in its
    // lane, its box no nearer the truck's rear than `collision_free` keeps
    // it. (Set out on, it pulled its nose out into the next lane and stood
    // there for good.)
    let front_m = config.limits.ego_front_m() + config.limits.clearance_m();
    let run = round_parked_cars(
        config,
        0.0,
        &truck(6.44),
        Ground::Unbounded,
        Vec::new(),
        200,
        |_, _| true,
    );
    assert!(run.moved_out_s.is_none(), "squeezed out: {run:?}");
    assert!(run.final_x + front_m <= 6.44, "squeezed up: {run:?}");
    assert!(run.nearest >= margin, "came too close: {run:?}");
}

/// A pedestrian (0.37 m square) standing still at the kerb, its centre
/// `offset_m` off the lane's centre and its rear `ahead_m` ahead of the
/// ego's front bumper.
fn kerbside_pedestrian(config: &StlDriverConfig, ahead_m: f64, offset_m: f64) -> Vehicle {
    Vehicle {
        size: [0.37, 0.37],
        ..Vehicle::at(
            config.limits.ego_front_m() + ahead_m + 0.185,
            offset_m,
            0.0,
            0.0,
        )
    }
}

/// A made-up bus (7.0 m x 2.5 m, turning no tighter than 8.0 m; the 1.0 m
/// lateral gap of NBS-NEAR-1 #5's campaign as both
/// `side_margin_m` and `collision_margin_m`) coming up at 8.96 m/s on a
/// pedestrian at the kerb, 1.1 m right of its lane's centre, 16.7 m ahead
/// of its front: it gets by, the required gap kept between the boxes --
/// the shift sized on the boxes `collision_free` measures (1.36 m, a lane
/// offset, unsignalled), no longer on the discs round them (1.67 m).
#[test]
fn a_bus_goes_round_a_pedestrian_at_the_kerb() {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 11.111,
        ..common::ego_config()
    };
    let limits = &mut config.limits;
    limits.ego_length_m = 7.0;
    limits.ego_width_m = 2.5;
    limits.max_curvature_per_m = Some(1.0 / 8.0);
    limits.max_accel_mps2 = 1.0;
    limits.max_decel_mps2 = 2.5;
    limits.pace_accel_mps2 = 1.0 - limits.accel_tracking_error_mps2.unwrap();
    limits.collision_margin_m = 1.0;
    config.passing.side_margin_m = 1.0;
    let ped = kerbside_pedestrian(&config, 16.7, -1.1);
    let run = round_parked_cars(
        config.clone(),
        8.96,
        &[ped],
        Ground::Unbounded,
        Vec::new(),
        120,
        |_, _| true,
    );
    assert!(run.final_x > ped.xy[0] + 10.0, "never got by: {run:?}");
    assert!(run.nearest >= 1.0 - 1e-6, "passed too close: {run:?}");
}

/// A car (the defaults, the same 1.0 m gap asked for) coming up at 8 m/s
/// on a pedestrian at the kerb 0.9 m right of its lane's centre, 15 m ahead
/// of its front: it gets by, the required gap kept between the boxes.
#[test]
fn a_car_goes_round_a_pedestrian_at_the_kerb() {
    let mut config = common::ego_config();
    config.limits.collision_margin_m = 1.0;
    config.passing.side_margin_m = 1.0;
    let ped = kerbside_pedestrian(&config, 15.0, -0.9);
    let run = round_parked_cars(
        config.clone(),
        8.0,
        &[ped],
        Ground::Unbounded,
        Vec::new(),
        120,
        |_, _| true,
    );
    assert!(run.final_x > ped.xy[0] + 10.0, "never got by: {run:?}");
    assert!(run.nearest >= 1.0 - 1e-6, "passed too close: {run:?}");
}

/// A run on an empty straight under a `posted` limit, from `v0`, the runtime
/// setting the ego a velocity limit of `before` until `drop_s`, then
/// `after` (`None`: none set); the ego's speed each step.
fn under_a_velocity_limit(
    v0: f64,
    posted: f64,
    before: Option<f64>,
    after: Option<f64>,
    drop_s: f64,
    steps: usize,
) -> Vec<f64> {
    let mut driver = StlDriver::new(common::ego_config()).unwrap();
    let mut world = World::new();
    world.speed = v0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    world.speed_limit = posted;
    let mut speeds = Vec::with_capacity(steps);
    for _ in 0..steps {
        let mut input = world.input();
        // 200 m of road ahead, as the runtime walks it.
        let start = (world.x / 2.0).floor() * 2.0;
        input.route = (0..100)
            .map(|i| [start + i as f64 * 2.0, 0.0, 0.0])
            .collect();
        input.traffic_light = None;
        input.velocity_limit_mps = if world.time_s() < drop_s - 1e-9 {
            before
        } else {
            after
        };
        let output = driver.step(&input);
        world.advance(&output);
        speeds.push(world.speed);
    }
    speeds
}

/// Over its last `n` steps, the least and the most of `speeds`.
fn settled(speeds: &[f64], n: usize) -> (f64, f64) {
    let tail = &speeds[speeds.len() - n..];
    (
        tail.iter().copied().fold(f64::INFINITY, f64::min),
        tail.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// A low velocity limit holds within `speed_limit`'s tolerance whichever
/// side the ego comes to it from (#3631). From 12 m/s to a limit of 2 it
/// settled at about 3 m/s, and from rest about 3.1: `makes_progress` paid
/// for distance past what the limit allows, worth more than `speed_limit`
/// charged for the speed it took. At each limit, it still makes progress.
#[test]
fn a_low_velocity_limit_holds_from_above_and_from_below() {
    let tolerance = StlDriverConfig::default().limits.speed_tolerance_mps;
    for limit in [1.0, 2.0, 3.0, 5.0] {
        let cases = [
            (
                "from above",
                under_a_velocity_limit(12.0, 20.0, Some(12.0), Some(limit), 5.0, 250),
            ),
            (
                "from rest",
                under_a_velocity_limit(0.0, 20.0, Some(limit), Some(limit), 0.0, 250),
            ),
        ];
        for (side, speeds) in cases {
            let (low, high) = settled(&speeds, 50);
            assert!(
                high <= limit + tolerance,
                "{side} to {limit} m/s: settled up to {high} m/s"
            );
            assert!(
                low >= limit - tolerance,
                "{side} to {limit} m/s: settled down to {low} m/s"
            );
        }
    }
}

/// A velocity limit above the cruise speed is driven to and held
/// (`test_it_drives_to_a_velocity_limit_above_its_cruise_and_holds_it` in
/// the Python suite): not paying for speed past the target kept it from
/// getting there no later than the Python test asks.
#[test]
fn a_velocity_limit_above_the_cruise_is_driven_to_and_held() {
    let speeds = under_a_velocity_limit(0.0, 8.33, Some(19.44), Some(19.44), 0.0, 150);
    let held = &speeds[110..];
    let tolerance = StlDriverConfig::default().limits.speed_tolerance_mps;
    assert!(held.iter().all(|s| *s > 0.97 * 19.44), "{held:?}");
    assert!(held.iter().all(|s| *s < 19.44 + tolerance), "{held:?}");
}

/// What [`a_car_cutting_in`] saw.
#[derive(Debug)]
struct CutInRun {
    /// When the ego first braked (its acceleration below -0.5 m/s^2), s.
    braked_s: Option<f64>,
    /// The hardest it braked, m/s^2 (negative).
    hardest_mps2: f64,
    /// Steps whose plan braked beyond comfort.
    beyond_comfort: usize,
    /// Steps that needed the emergency plan.
    fallbacks: usize,
    /// The least gap between the two boxes, m.
    nearest: f64,
}

/// The made-up lateral bounds of a vehicle in these scenes
/// (`road_users.vehicle_lateral_*`): 1.6 m/s^2 and 1.2 m/s sideways.
const CUT_IN_LATERAL_ACCEL_MPS2: f64 = 1.6;
const CUT_IN_LATERAL_SPEED_MPS: f64 = 1.2;

/// The ego at 7.1 m/s on the centre of a straight lane along x, and a car in
/// the next lane to the left, 3.5 m over, its rear 6.45 m ahead of the ego's
/// front at 2.85 m/s, that cuts in straight away: across towards the ego's
/// lane at its lateral bounds -- speeding up at 1.6 m/s^2 to 1.2 m/s, braking
/// that at 1.6 m/s^2 to settle on the lane's centre -- and on at its speed.
/// With `map`, the ego is told the car's way along its lane (its lane's
/// centre); without, nothing says where its lane is, no acceleration is read
/// (`perception::ActorTracks`), and it is predicted as the decay alone did.
fn a_car_cutting_in(map: bool) -> CutInRun {
    let mut config = common::ego_config();
    config.road_users.vehicle_lateral_accel_max_mps2 = Some(CUT_IN_LATERAL_ACCEL_MPS2);
    config.road_users.vehicle_lateral_speed_max_mps = Some(CUT_IN_LATERAL_SPEED_MPS);
    config.road_users.vehicle_decel_max_mps2 = Some(8.0);
    let limits = config.limits.clone();
    let front = limits.ego_front_m();
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.speed = 7.1;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    let mut car = Vehicle::at(world.x + front + 6.45 + 2.25, 3.5, 0.0, 2.85);
    let mut vy = 0.0f64;
    let mut run = CutInRun {
        braked_s: None,
        hardest_mps2: 0.0,
        beyond_comfort: 0,
        fallbacks: 0,
        nearest: f64::INFINITY,
    };
    for _ in 0..60 {
        let mut input = world.input();
        input.actors = vec![Actor {
            pose: Pose::from_xyz_yaw(car.xy[0], car.xy[1], 0.0, car.yaw),
            velocity_mps: [car.speed * car.yaw.cos(), vy, 0.0],
            size_m: car.size,
            heading_unknown: false,
            pedestrian: false,
            two_wheeler: false,
            static_object: false,
        }];
        if map {
            // Its way starts where it is and runs on along its lane's
            // centre: ours once it is more over ours than its own.
            let lane_y = if car.xy[1] > 1.75 { 3.5 } else { 0.0 };
            let x = car.xy[0];
            input.actor_lanes = vec![vec![vec![
                [x, car.xy[1]],
                [x + 1.0, lane_y],
                [x + 5.0, lane_y],
                [x + 40.0, lane_y],
            ]]];
        }
        let output = driver.step(&input);
        if output.scalar("stl_beyond_comfort") == Some(1.0) {
            run.beyond_comfort += 1;
        }
        if output.scalar("stl_fallback") == Some(1.0) {
            run.fallbacks += 1;
        }
        let dt = (output.trajectory[0].timestamp_us - world.time_us) as f64 * 1e-6;
        world.advance(&output);
        run.hardest_mps2 = run.hardest_mps2.min(world.accel);
        if world.accel < -0.5 && run.braked_s.is_none() {
            run.braked_s = Some(world.time_s());
        }
        // Across at its bounds, braking in time to stop on our centre.
        let y = car.xy[1];
        let braking = vy * vy / (2.0 * CUT_IN_LATERAL_ACCEL_MPS2);
        vy = if y - braking <= 0.0 {
            (vy + CUT_IN_LATERAL_ACCEL_MPS2 * dt).min(0.0)
        } else {
            (vy - CUT_IN_LATERAL_ACCEL_MPS2 * dt).max(-CUT_IN_LATERAL_SPEED_MPS)
        };
        car.xy[0] += car.speed * dt;
        car.xy[1] = (y + vy * dt).max(0.0);
        let ego = Vehicle {
            xy: [world.x + limits.ego_rear_axle_to_centre_m, 0.0],
            yaw: 0.0,
            speed: world.speed,
            size: [limits.ego_length_m, limits.ego_width_m],
        };
        run.nearest = run.nearest.min(ego.gap(&car));
    }
    run
}

#[test]
fn brakes_early_and_within_comfort_for_a_car_cutting_in() {
    let max_decel = common::ego_config().limits.max_decel_mps2;
    let seen = a_car_cutting_in(true);
    let decayed = a_car_cutting_in(false);
    // Predicted from its lateral rate alone, decayed, the car reaches our
    // lane late: the ego brakes at 0.7 s, then at up to 7 m/s^2, beyond the
    // 4 m/s^2 it may brake by in comfort.
    assert!(
        decayed.hardest_mps2 < -max_decel,
        "the decay alone kept to comfort: {decayed:?}"
    );
    // Its shift read as it sets out -- from its third sighting, two plan
    // periods in -- the ego brakes from then on, earlier, and never harder
    // than comfort allows.
    let (early, late) = (seen.braked_s.unwrap(), decayed.braked_s.unwrap());
    assert!(
        early <= 0.45 && early < late,
        "braked at {early} s, not before {late} s"
    );
    assert!(
        seen.hardest_mps2 >= -max_decel,
        "braked beyond comfort: {seen:?}"
    );
    for run in [&seen, &decayed] {
        assert!(run.nearest > 0.5, "came too near: {run:?}");
        assert_eq!(run.fallbacks, 0, "needed the emergency plan: {run:?}");
    }
}

/// What a cut-in left the ego with, over `steps` steps of 0.1 s.
struct CutIn {
    /// The time headway, centre to centre over the ego's speed, each step.
    headways: Vec<f64>,
    /// The ego's acceleration each step, m/s².
    accels: Vec<f64>,
    /// How many steps needed the emergency plan.
    fallbacks: usize,
}

/// A car cuts in 0.9 s ahead of the ego, centre to centre, at 10 m/s
/// while the ego does 11 on a road it may do 12 on, and holds its speed:
/// the ego under `time_headway_s` (`None`, no requirement), from the
/// moment the car is in its lane.
fn after_a_cut_in(time_headway_s: Option<f64>, steps: usize) -> CutIn {
    let mut config = StlDriverConfig {
        cruise_speed_mps: 12.0,
        ..common::ego_config()
    };
    config.limits.time_headway_s = time_headway_s;
    let centre = config.limits.ego_rear_axle_to_centre_m;
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.speed = 11.0;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    world.speed_limit = 12.0;
    world.lead_speed = 10.0;
    world.lead_x = Some(centre + 0.9 * world.speed);
    let (mut headways, mut accels, mut fallbacks) = (Vec::new(), Vec::new(), 0);
    for _ in 0..steps {
        let mut input = world.input();
        let start = (world.x / 2.0).floor() * 2.0;
        input.route = (0..100)
            .map(|i| [start + i as f64 * 2.0, 0.0, 0.0])
            .collect();
        input.traffic_light = None;
        let output = driver.step(&input);
        if output.scalar("stl_fallback") == Some(1.0) {
            fallbacks += 1;
        }
        world.advance(&output);
        let gap = world.lead_x.unwrap() - (world.x + centre);
        headways.push(gap / world.speed.max(1e-3));
        accels.push(world.accel);
    }
    CutIn {
        headways,
        accels,
        fallbacks,
    }
}

/// The first step from which the headway stays at least `headway_s` (less
/// a hundredth of a second), as a time, s; `None` if it never does.
fn recovered_by_s(run: &CutIn, headway_s: f64) -> Option<f64> {
    let last_short = run.headways.iter().rposition(|h| *h < headway_s - 0.01);
    match last_short {
        None => Some(0.0),
        Some(k) if k + 1 < run.headways.len() => Some((k + 1) as f64 * 0.1),
        Some(_) => None,
    }
}

/// Right after a cut-in a requirement's 1.5 s of time headway is out of
/// reach; the ego brakes towards it as hard as the comfort envelope allows
/// and keeps it within a scenario's usual 2 s of grace (from 1.4 s on).
/// Without the requirement `safe_headway` alone asks for the gap, and the
/// RSS distance is as far out of reach: the soft rule traded off, the ego
/// barely braked and the headway stayed at 0.7-0.9 s for the 10 s.
#[test]
fn recovers_a_time_headway_after_a_cut_in() {
    let headway_s = 1.5;
    let kept = after_a_cut_in(Some(headway_s), 100);
    let free = after_a_cut_in(None, 100);
    let by = recovered_by_s(&kept, headway_s);
    let free_by = recovered_by_s(&free, headway_s);
    assert_eq!(kept.fallbacks, 0);
    let by = by.expect("never kept the headway");
    assert!(by <= 2.0, "kept the headway only from {by} s");
    let decel = StlDriverConfig::default().limits.max_decel_mps2;
    let hardest = kept.accels.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(hardest > -decel, "braked at {hardest} m/s²");
    assert!(
        free_by.is_none_or(|free_by| free_by > by + 1.0),
        "free by {free_by:?}"
    );
}

/// How a pass from rest round a pedestrian under a reported range went
/// ([`pass_a_pedestrian_from_rest_seen_to`]).
#[derive(Debug)]
struct SeenPass {
    final_x: f64,
    /// Where along the road the ego's rear got past the pedestrian's
    /// front, and its speed then.
    let_go: Option<(f64, f64)>,
    /// Where it was back within `lane_change_settled_m` of its lane's
    /// centre after that.
    back_x: Option<f64>,
    /// The sight the way round was last reckoned to need while held.
    sight_needed: Option<f64>,
}

/// An ego at rest on an empty straight road posted at `limit_mps`, a
/// pedestrian standing still `ped_x` ahead of its rig and `ped_y` left of
/// the lane's centre, the runtime reporting road users as far as
/// `range_m`; driven for `steps` policy steps as [`pass_a_pedestrian`]
/// drives it.
fn pass_a_pedestrian_from_rest_seen_to(
    config: StlDriverConfig,
    ped_x: f64,
    ped_y: f64,
    limit_mps: f64,
    range_m: f64,
    steps: usize,
) -> SeenPass {
    let limits = config.limits.clone();
    let settled = config.signalling.lane_change_settled_m;
    let ego_rear = limits.ego_length_m / 2.0 - limits.ego_rear_axle_to_centre_m;
    let ped_size = [0.33, 0.33];
    let mut driver = StlDriver::new(config).unwrap();
    let mut world = World::new();
    world.speed = 0.0;
    world.lead_x = None;
    world.green_at_s = 0.0;
    world.stop_line_x = 1e6;
    world.speed_limit = limit_mps;
    let (mut y, mut yaw) = (0.0f64, 0.0f64);
    let mut run = SeenPass {
        final_x: 0.0,
        let_go: None,
        back_x: None,
        sight_needed: None,
    };
    for _ in 0..steps {
        let mut input = world.input();
        input.actor_range_m = Some(range_m);
        let (sin, cos) = yaw.sin_cos();
        let to_rig = |px: f64, py: f64| {
            let (dx, dy) = (px - world.x, py - y);
            [cos * dx + sin * dy, -sin * dx + cos * dy]
        };
        input.route = (0..80)
            .map(|i| {
                let r = to_rig(world.x + i as f64 * 2.0, 0.0);
                [r[0], r[1], 0.0]
            })
            .collect();
        input.anchor = Some(Pose::from_xyz_yaw(world.x, y, 0.0, yaw));
        input.actors = vec![Actor {
            pose: Pose::from_xyz_yaw(ped_x, ped_y, 0.0, 0.0),
            velocity_mps: [0.0, 0.0, 0.0],
            size_m: ped_size,
            heading_unknown: false,
            pedestrian: true,
            two_wheeler: false,
            static_object: false,
        }];
        let output = driver.step(&input);
        if let Some(needed) = output.scalar("pass_sight_needed_m") {
            run.sight_needed = Some(needed);
        }
        let first = output.trajectory[0];
        let x0 = world.x;
        world.advance(&output);
        world.x = x0 + cos * first.x - sin * first.y;
        y += sin * first.x + cos * first.y;
        yaw += first.yaw;
        if run.let_go.is_none() && world.x - ego_rear > ped_x + ped_size[0] / 2.0 {
            run.let_go = Some((world.x, world.speed));
        }
        if run.let_go.is_some() && run.back_x.is_none() && y.abs() < settled {
            run.back_x = Some(world.x);
        }
    }
    run.final_x = world.x;
    run
}

/// From rest 10 m behind a pedestrian at the lane's edge on a 60 km/h
/// road, road users reported as far as 300 m (the runtime's default
/// `actor_horizon_m`): the pass is let go of at the speed the ego has
/// got to by then, and the plans settle it back onto the route over as
/// far as a plan does at that speed, not the cruise speed's 44 m. The way
/// round, reckoned so, needs less than the range, and the ego goes round
/// -- back in its lane by then. (Reckoned at the cruise speed, it needed
/// more than 300 m of sight, and the ego waited behind the pedestrian for
/// good.)
#[test]
fn goes_round_a_pedestrian_from_rest_with_the_sight_the_runtime_gives() {
    let mut config = bus();
    config.limits.max_accel_mps2 = 1.0;
    config.limits.pace_accel_mps2 = 1.0;
    let (ped_x, limit, range) = (10.0, 16.7, 300.0);
    let run = pass_a_pedestrian_from_rest_seen_to(config.clone(), ped_x, 1.7, limit, range, 400);
    assert!(
        run.final_x > ped_x + 40.0,
        "stuck behind the pedestrian: {run:?}"
    );
    let (let_go_x, speed) = run.let_go.expect("never got past the pedestrian");
    let back_x = run.back_x.expect("never got back into its lane");
    let settle = stl_driver_core::rollout::offset_settle_at_m(&config, speed);
    assert!(
        back_x <= let_go_x + settle,
        "back in its lane later than reckoned: {run:?}, settle {settle}"
    );
    if let Some(needed) = run.sight_needed {
        assert!(needed <= range, "held for sight: {run:?}");
    }
}
