//! Closed loop on a straight road: a red light that turns green, and a lead
//! vehicle beyond it. The ego must stop short of the line while it is red,
//! never touch the lead, and make progress once it is green.

mod common;

use common::World;
use stl_driver_core::geometry::Pose;
use stl_driver_core::perception::Actor;
use stl_driver_core::{StlDriver, StlDriverConfig};

#[test]
fn stops_for_red_follows_the_lead_and_goes_on_green() {
    let config = StlDriverConfig::default();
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

#[test]
fn no_route_holds() {
    let mut driver = StlDriver::new(StlDriverConfig::default()).unwrap();
    let mut input = World::new().input();
    input.route.clear();
    let output = driver.step(&input);
    assert_eq!(output.scalar("stl_no_route"), Some(1.0));
    assert_eq!(output.trajectory.len(), 40);
}

/// An empty straight under an 8 m/s limit, from rest: the policy settles
/// near 6.6 m/s on torch's Sobol points. Which speed it settles at depends on
/// the exact points: on a sequence of its own (SplitMix64-scrambled) the core
/// settled at 6.24 m/s here, and at 5.47 m/s against the Python suite's fake
/// world where torch's points give 6.49 -- every sampled plan losing to the
/// carried one by the continuity margin (#3569). 6.4 tells the two apart.
#[test]
fn cruises_an_empty_road_on_torchs_points() {
    let mut driver = StlDriver::new(StlDriverConfig::default()).unwrap();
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
    assert!(settled > 6.4, "settled at {settled} m/s");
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
    let mut config = StlDriverConfig::default();
    config.turning.speed_mps = Some(2.5);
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
    let mut inside_peak: f64 = 0.0;
    let mut after_peak: f64 = 0.0;
    let mut fallbacks = 0;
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
            fallbacks += 1;
        }
        world.advance(&output);
        if world.x + front >= entry_x && world.x <= exit_x {
            inside_peak = inside_peak.max(world.speed);
        }
        if world.x > exit_x + 30.0 {
            after_peak = after_peak.max(world.speed);
        }
    }
    assert!(world.x > exit_x + 30.0, "stuck at {}", world.x);
    (inside_peak, after_peak, fallbacks)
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
    let mut config = StlDriverConfig::default();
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
        ..StlDriverConfig::default()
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
