//! Closed loop on a straight road: a red light that turns green, and a lead
//! vehicle beyond it. The ego must stop short of the line while it is red,
//! never touch the lead, and make progress once it is green.

mod common;

use common::World;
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
