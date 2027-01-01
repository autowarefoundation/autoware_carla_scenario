//! `tests/test_perception.py`, ported: reading the world -- frames, the
//! disc forecast, the lead vehicle and the traffic light.

mod common;

use common::comfort::rollout;
use common::scenario::{curved_route, straight_route, Scenario};
use stl_driver_core::frenet::RouteTable;
use stl_driver_core::geometry::Pose;
use stl_driver_core::perception::{
    coming_from_behind, crossing_ahead, crossing_lead, footprint_discs, forecast_actors,
    pad_actor_discs, read_traffic_light, Actor, ActorForecast, ActorSlice, LightObservation,
    LightState, SAME_STOP_LINE_M,
};
use stl_driver_core::rollout::N_PARAMS;
use stl_driver_core::signals::col;
use stl_driver_core::StlDriverConfig;

/// The hardest a lead vehicle may brake in these scenes, m/s²
/// (`road_users.vehicle_decel_max_mps2`).
const LEAD_BRAKE_MPS2: f64 = 8.0;

fn config() -> StlDriverConfig {
    let mut config = StlDriverConfig::default();
    config.road_users.vehicle_decel_max_mps2 = Some(LEAD_BRAKE_MPS2);
    common::measured_errors(&mut config.limits);
    config
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}

fn actor(x: f64, y: f64, yaw: f64, vx: f64, length: f64, width: f64) -> Actor {
    Actor {
        pose: Pose::from_xyz_yaw(x, y, 0.0, yaw),
        velocity_mps: [vx, 0.0, 0.0],
        size_m: [length, width],
        heading_unknown: false,
        pedestrian: false,
        two_wheeler: false,
    }
}

fn car(x: f64, y: f64) -> Actor {
    actor(x, y, 0.0, 0.0, 4.5, 2.0)
}

fn table() -> RouteTable {
    let c = config();
    RouteTable::build(
        &straight_route(300.0, 2.0),
        c.route_table_ds_m,
        c.route_table_length_m(None),
        0.0,
    )
    .unwrap()
}

fn forecast(actors: &[Actor]) -> ActorForecast {
    forecast_actors(actors, &Pose::identity(), &table(), 0.0, &config(), None)
}

fn mean(points: &[[f64; 2]]) -> [f64; 2] {
    let n = points.len() as f64;
    [
        points.iter().map(|p| p[0]).sum::<f64>() / n,
        points.iter().map(|p| p[1]).sum::<f64>() / n,
    ]
}

fn ego_front_m() -> f64 {
    let l = config().limits;
    l.ego_rear_axle_to_centre_m + l.ego_length_m / 2.0
}

/// `headway_slack` now, for the lead this forecast found.
fn headway_slack_now(f: &ActorForecast, speed0: f64, lead_speed: f64) -> f64 {
    let config = config();
    let inputs = Scenario {
        lead_station_m: f.lead_station_m[0],
        lead_speed_mps: lead_speed,
        ..Scenario::at(speed0)
    }
    .inputs(&config);
    rollout(&[0.0; N_PARAMS], &inputs, &config).get(0, col::HEADWAY_SLACK)
}

fn light(state: LightState, distance_m: f64) -> LightObservation {
    LightObservation {
        green_arrows: Default::default(),
        state,
        distance_m,
    }
}

// -- frames -------------------------------------------------------------------------

#[test]
fn actors_are_brought_into_the_rig_frame() {
    let anchor = Pose::from_xyz_yaw(120.0, -45.0, 0.0, 0.9);
    let local = anchor.transform_point([18.0, 2.5, 0.0]);
    let f = forecast_actors(
        &[car(local[0], local[1])],
        &anchor,
        &table(),
        0.0,
        &config(),
        None,
    );
    let c = mean(&f.centres[0]);
    close(c[0], 18.0, 1e-3);
    close(c[1], 2.5, 1e-3);
}

#[test]
fn an_identity_anchor_leaves_positions_untouched() {
    let c = mean(&forecast(&[car(30.0, 1.0)]).centres[0]);
    close(c[0], 30.0, 1e-3);
    close(c[1], 1.0, 1e-3);
}

#[test]
fn actor_velocity_is_rotated_but_not_translated() {
    let mut straight = config();
    straight.limits.frenet_prediction = false;
    let anchor = Pose::from_xyz_yaw(500.0, 300.0, 0.0, std::f64::consts::FRAC_PI_2);
    let local = anchor.transform_point([25.0, 0.0, 0.0]);
    let f = forecast_actors(
        &[actor(local[0], local[1], 0.0, 10.0, 4.5, 2.0)],
        &anchor,
        &table(),
        0.0,
        &straight,
        None,
    );
    let (a, b) = (mean(&f.centres[0]), mean(&f.centres[9]));
    close(b[0] - a[0], 0.0, 1e-2);
    close(b[1] - a[1], -9.0, 1e-2);
}

#[test]
fn a_stationary_actor_stays_put() {
    let f = forecast(&[car(25.0, 0.0)]);
    for (a, b) in f.centres[0].iter().zip(f.centres.last().unwrap()) {
        close(a[0], b[0], 1e-5);
        close(a[1], b[1], 1e-5);
    }
}

#[test]
fn a_moving_actor_is_extrapolated_at_constant_velocity() {
    let f = forecast(&[actor(25.0, 0.0, 0.0, 6.0, 4.5, 2.0)]);
    let dt = config().horizon.step_s;
    for index in [0, 9, 39] {
        close(
            mean(&f.centres[index])[0],
            25.0 + 6.0 * (index + 1) as f64 * dt,
            1e-3,
        );
    }
}

#[test]
fn an_actor_is_covered_by_discs_that_span_its_length() {
    let (length, width) = (4.8, 2.0);
    let f = forecast(&[actor(20.0, 0.0, 0.0, 0.0, length, width)]);
    assert_eq!(f.n_actors, 1);
    let n = f.radii.len();
    assert!(n >= 2);
    let spacing = length / n as f64;
    let xs: Vec<f64> = f.centres[0].iter().map(|c| c[0]).collect();
    close(
        xs.iter().copied().fold(f64::INFINITY, f64::min),
        20.0 - length / 2.0 + spacing / 2.0,
        1e-3,
    );
    close(
        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        20.0 + length / 2.0 - spacing / 2.0,
        1e-3,
    );
    close(f.radii[0], (spacing / 2.0).hypot(width / 2.0), 1e-3);
}

#[test]
fn the_footprint_is_not_inflated_into_the_next_lane() {
    let tolerance = config().limits.footprint_max_inflation_m;
    for (length, width) in [(4.5, 2.0), (2.2, 0.9), (12.0, 2.6), (0.4, 0.4)] {
        let (_, radius) = footprint_discs(length, width, tolerance);
        assert!(radius >= width / 2.0);
        assert!(radius - f64::max(width, 0.5) / 2.0 <= tolerance + 1e-6);
    }
    let (offsets, radius) = footprint_discs(4.5, 2.0, tolerance);
    for corner in [(2.25, 1.0), (2.25, -1.0), (-2.25, 1.0), (-2.25, -1.0)] {
        let nearest = offsets
            .iter()
            .map(|o| (corner.0 - o).hypot(corner.1))
            .fold(f64::INFINITY, f64::min);
        assert!(nearest <= radius + 1e-6);
    }
}

#[test]
fn discs_follow_the_actors_heading() {
    let length = 4.8;
    let f = forecast(&[actor(
        20.0,
        0.0,
        std::f64::consts::FRAC_PI_2,
        0.0,
        length,
        2.0,
    )]);
    let ptp = |v: Vec<f64>| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - v.iter().copied().fold(f64::INFINITY, f64::min)
    };
    assert!(ptp(f.centres[0].iter().map(|c| c[0]).collect()) < 1e-3);
    let spacing = length / f.radii.len() as f64;
    close(
        ptp(f.centres[0].iter().map(|c| c[1]).collect()),
        length - spacing,
        1e-3,
    );
}

// -- the lead vehicle -----------------------------------------------------------------

#[test]
fn an_in_lane_vehicle_ahead_becomes_the_lead() {
    let f = forecast(&[car(30.0, 0.0)]);
    assert!(f.lead_station_m.iter().all(|s| s.is_finite()));
    assert!(f.lead_station_m[0] < 30.0 && f.lead_station_m[0] > 24.0);
}

#[test]
fn a_vehicle_in_the_next_lane_is_not_the_lead() {
    let f = forecast(&[car(30.0, 3.6)]);
    assert!(f.lead_station_m.iter().all(|s| s.is_infinite()));
    assert!(f.radii.len() >= 2);
}

#[test]
fn a_vehicle_behind_us_is_not_the_lead() {
    assert!(forecast(&[car(-15.0, 0.0)])
        .lead_station_m
        .iter()
        .all(|s| s.is_infinite()));
}

#[test]
fn the_nearest_of_several_in_lane_vehicles_wins() {
    let f = forecast(&[car(60.0, 0.0), car(25.0, 0.0), car(40.0, 0.0)]);
    assert!(f.lead_station_m[0] < 25.0 && f.lead_station_m[0] > 20.0);
}

#[test]
fn the_lead_moves_away_as_it_drives_off() {
    let f = forecast(&[actor(25.0, 0.0, 0.0, 8.0, 4.5, 2.0)]);
    assert!(*f.lead_station_m.last().unwrap() > f.lead_station_m[0] + 2.0);
}

#[test]
fn a_stopped_car_half_a_metre_off_the_bumper_violates_safe_headway() {
    let gap = config().limits.standstill_gap_m;
    for bumper_gap in [0.5, 1.0, 2.0] {
        let f = forecast(&[car(ego_front_m() + bumper_gap + 2.25, 0.0)]);
        let slack = headway_slack_now(&f, 0.0, 0.0);
        close(slack, bumper_gap - gap, 1e-3);
        assert!(slack < 0.0);
    }
}

#[test]
fn the_following_distance_is_kept_from_the_front_bumper() {
    let l = config().limits;
    let speed = 8.0;
    let rho = l.rss_response();
    let required = speed * rho
        + 0.5 * l.rss_response_accel_mps2 * rho * rho
        + (speed + rho * l.rss_response_accel_mps2).powi(2) / (2.0 * l.max_decel_mps2)
        - speed * speed / (2.0 * LEAD_BRAKE_MPS2);
    let f = forecast(&[actor(
        ego_front_m() + required + 2.25,
        0.0,
        0.0,
        speed,
        4.5,
        2.0,
    )]);
    close(headway_slack_now(&f, speed, speed), 0.0, 1e-3);
}

#[test]
fn the_lead_is_reported_at_its_rear_bumper() {
    close(forecast(&[car(20.0, 0.0)]).lead_station_m[0], 17.75, 1e-3);
}

#[test]
fn a_long_vehicle_elsewhere_does_not_move_the_lead() {
    let bus = actor(40.0, 30.0, 0.0, 0.0, 12.0, 2.5);
    let alone = forecast(&[car(20.0, 0.0)]);
    let with_bus = forecast(&[car(20.0, 0.0), bus]);
    for (a, b) in alone.lead_station_m.iter().zip(&with_bus.lead_station_m) {
        close(*a, *b, 1e-6);
    }
    close(with_bus.lead_station_m[0], 17.75, 1e-3);
}

#[test]
fn a_lead_at_an_angle_reaches_back_by_its_corner() {
    let yaw: f64 = 0.3;
    let f = forecast(&[actor(20.0, 0.0, yaw, 0.0, 4.5, 2.0)]);
    close(
        f.lead_station_m[0],
        20.0 - 2.25 * yaw.cos() - yaw.sin(),
        1e-3,
    );
}

#[test]
fn a_lead_on_a_bend_is_reported_at_its_inner_rear_corner() {
    let config = config();
    let radius = 60.0;
    let curved = RouteTable::build(
        &curved_route(radius, 1.2),
        config.route_table_ds_m,
        config.route_table_length_m(None),
        0.0,
    )
    .unwrap();
    let angle: f64 = 25.0 / radius;
    let heading = [angle.cos(), angle.sin()];
    let centre = [radius * angle.sin(), radius * (1.0 - angle.cos())];
    let f = forecast_actors(
        &[actor(centre[0], centre[1], angle, 0.0, 4.5, 2.0)],
        &Pose::identity(),
        &curved,
        0.0,
        &config,
        None,
    );
    let inner = [
        centre[0] - 2.25 * heading[0] - heading[1],
        centre[1] - 2.25 * heading[1] + heading[0],
    ];
    let expected = radius * inner[0].atan2(radius - inner[1]);
    assert!(expected < 25.0 - 2.25);
    close(f.lead_station_m[0], expected, 0.01);
}

#[test]
fn a_stopped_queue_closes_to_the_standstill_gap() {
    let gap = config().limits.standstill_gap_m;
    let centre = ego_front_m() + gap + 2.25;
    let bus = actor(40.0, 30.0, 0.0, 0.0, 12.0, 2.5);
    close(
        headway_slack_now(&forecast(&[car(centre, 0.0)]), 0.0, 0.0),
        0.0,
        1e-3,
    );
    close(
        headway_slack_now(&forecast(&[car(centre, 0.0), bus]), 0.0, 0.0),
        0.0,
        1e-3,
    );
    close(
        headway_slack_now(&forecast(&[car(centre - 0.1, 0.0)]), 0.0, 0.0),
        -0.1,
        1e-3,
    );
}

#[test]
fn a_vehicle_cutting_in_beside_our_front_half_is_the_lead() {
    let l = config().limits;
    let f = forecast(&[car(l.ego_rear_axle_to_centre_m + 1.1, 1.2), car(40.0, 0.0)]);
    assert!(f.lead_station_m[0] < ego_front_m());
    assert!(headway_slack_now(&f, 0.0, 0.0) < -l.standstill_gap_m);
}

#[test]
fn a_vehicle_reaching_into_our_front_half_is_followed() {
    assert!(forecast(&[car(0.0, 0.0)])
        .lead_station_m
        .iter()
        .all(|s| s.is_finite()));
}

#[test]
fn the_lead_is_chosen_from_where_vehicles_are_now() {
    assert!(forecast(&[actor(-1.0, 0.0, 0.0, 5.0, 4.5, 2.0)])
        .lead_station_m
        .iter()
        .all(|s| s.is_infinite()));
}

#[test]
fn a_vehicle_level_with_our_back_half_is_not_the_lead() {
    assert!(forecast(&[car(-1.0, 1.2)])
        .lead_station_m
        .iter()
        .all(|s| s.is_infinite()));
}

/// An actor whose heading could not be read, as `policy._actor` sends it: the
/// identity as a stand-in heading and a square as wide as its diagonal, at
/// `(x, y)` along and across the route, with the map turned `map_yaw` from
/// the local frame.
fn forecast_heading_unknown(x: f64, y: f64, map_yaw: f64) -> ActorForecast {
    let side = 4.5_f64.hypot(2.0);
    let anchor = Pose::from_xyz_yaw(0.0, 0.0, 0.0, map_yaw);
    let local = anchor.transform_point([x, y, 0.0]);
    let unknown = Actor {
        pose: Pose::from_xyz_yaw(local[0], local[1], 0.0, 0.0),
        velocity_mps: [0.0; 3],
        size_m: [side, side],
        heading_unknown: true,
        pedestrian: false,
        two_wheeler: false,
    };
    forecast_actors(&[unknown], &anchor, &table(), 0.0, &config(), None)
}

#[test]
fn an_actor_of_unknown_heading_overlapping_the_lane_is_the_lead_however_the_map_lies() {
    // Its square reaches into the lane, but its stand-in heading may lay its
    // disc centres along the road, all of them beside it (#3651).
    let side = 4.5_f64.hypot(2.0);
    for offset in [1.8, 2.4, 3.0, -3.0] {
        for map_yaw in [0.0, std::f64::consts::FRAC_PI_2] {
            let f = forecast_heading_unknown(15.0, offset, map_yaw);
            assert!(
                f.lead_station_m.iter().all(|s| s.is_finite()),
                "offset {offset}, map yaw {map_yaw}: {:?}",
                f.lead_station_m
            );
            close(f.lead_station_m[0], 15.0 - side / 2.0, 1e-3);
        }
    }
}

#[test]
fn an_actor_of_unknown_heading_wholly_beside_the_lane_is_not_the_lead() {
    let reach = config().limits.lead_capture_half_width_m + 4.5_f64.hypot(2.0) / 2.0;
    for offset in [reach + 0.05, -(reach + 0.05), reach + 3.0] {
        for map_yaw in [0.0, std::f64::consts::FRAC_PI_2] {
            let f = forecast_heading_unknown(15.0, offset, map_yaw);
            assert!(
                f.lead_station_m.iter().all(|s| s.is_infinite()),
                "offset {offset}, map yaw {map_yaw}: {:?}",
                f.lead_station_m
            );
        }
    }
}

#[test]
fn an_empty_scene_is_handled() {
    let f = forecast(&[]);
    assert_eq!(f.radii.len(), 0);
    assert_eq!(f.n_actors, 0);
    assert_eq!(f.centres.len(), config().horizon.n_steps);
    assert!(f.centres.iter().all(|row| row.is_empty()));
    assert!(f.lead_station_m.iter().all(|s| s.is_infinite()));
}

#[test]
fn a_zero_sized_actor_does_not_produce_a_degenerate_disc() {
    assert!(forecast(&[actor(20.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
        .radii
        .iter()
        .all(|r| *r > 0.0));
}

// -- the traffic light --------------------------------------------------------------

fn read(
    observation: Option<LightObservation>,
    station0: f64,
    speed: f64,
) -> stl_driver_core::perception::TrafficLight {
    read_traffic_light(
        observation.as_ref(),
        station0,
        &config(),
        speed,
        0.0,
        None,
        None,
        None,
    )
}

#[test]
fn a_stopping_light_yields_a_stop_station() {
    for state in [LightState::Red, LightState::Yellow] {
        let l = read(Some(light(state, 22.0)), 5.0, 0.0);
        assert!(l.active);
        close(
            l.stop_station_m,
            5.0 + 22.0 - config().limits.ego_front_m(),
            1e-9,
        );
    }
}

#[test]
fn a_non_stopping_light_imposes_nothing() {
    for state in [
        LightState::Green,
        LightState::None,
        LightState::Off,
        LightState::Unknown,
    ] {
        let l = read(Some(light(state, 22.0)), 0.0, 0.0);
        assert!(!l.active);
        assert!(l.stop_station_m.is_infinite());
    }
}

#[test]
fn a_negative_distance_means_no_light_applies() {
    assert!(!read(Some(light(LightState::Red, -1.0)), 0.0, 0.0).active);
}

#[test]
fn no_light_report_is_handled_rather_than_assumed_away() {
    let l = read(None, 0.0, 0.0);
    assert!(!l.active);
    assert!(l.stop_station_m.is_infinite());
}

#[test]
fn a_stop_line_inside_the_margin_is_still_satisfiable() {
    let l = read(Some(light(LightState::Red, 1.5)), 12.0, 0.0);
    assert!(l.active);
    assert!(l.stop_station_m >= 12.0);
}

#[test]
fn a_stop_line_beyond_the_margin_keeps_its_margin() {
    close(
        read(Some(light(LightState::Red, 30.0)), 5.0, 0.0).stop_station_m,
        5.0 + 30.0 - config().limits.ego_front_m(),
        1e-9,
    );
}

#[test]
fn a_margin_that_gave_way_is_held_for_the_same_line() {
    let config = config();
    let limits = &config.limits;
    let speed = 6.5;
    let distance = limits.stop_room_m(speed, 0.0) + 1.5;
    let red = light(LightState::Red, distance);
    let first = read_traffic_light(
        Some(&red),
        0.0,
        &config,
        speed,
        0.0,
        Some(&Pose::identity()),
        None,
        None,
    );
    close(first.margin_m, 1.5, 1e-9);
    let line = first.line_xy.unwrap();
    close(line[0], distance, 1e-9);
    close(line[1], 0.0, 1e-9);
    let (lowest, _) = limits.plan_accel_envelope();
    let nearer = light(LightState::Red, distance - 2.0);
    let later = |anchor: &Pose, previous| {
        read_traffic_light(
            Some(&nearer),
            2.0,
            &config,
            5.0,
            lowest,
            Some(anchor),
            previous,
            None,
        )
    };
    let moved = Pose::from_xyz_yaw(2.0, 0.0, 0.0, 0.0);
    let afresh = later(&moved, None);
    assert!(afresh.margin_m > first.margin_m + 0.5);
    let held = later(&moved, Some(&first));
    close(held.margin_m, first.margin_m, 1e-9);
    close(held.stop_station_m, first.stop_station_m, 1e-9);
    let elsewhere = Pose::from_xyz_yaw(2.0, 2.0 * SAME_STOP_LINE_M, 0.0, 0.0);
    close(
        later(&elsewhere, Some(&first)).margin_m,
        afresh.margin_m,
        1e-9,
    );
}

// -- padding --------------------------------------------------------------------------

#[test]
fn padding_discs_leaves_the_clearance_unchanged() {
    let config = config();
    let f = forecast(&[car(20.0, 0.5)]);
    let (centres, radii) = pad_actor_discs(&f.centres, &f.radii, 8);
    assert_eq!(radii.len(), 8);
    let scenario = |actors: Vec<(f64, f64, f64)>| Scenario {
        actors,
        ..Scenario::at(6.0)
    };
    let as_actors = |c: &[Vec<[f64; 2]>], r: &[f64]| {
        (0..r.len())
            .map(|k| (c[0][k][0], c[0][k][1], r[k]))
            .collect::<Vec<_>>()
    };
    let plain = rollout(
        &[0.0; N_PARAMS],
        &scenario(as_actors(&f.centres, &f.radii)).inputs(&config),
        &config,
    );
    let padded = rollout(
        &[0.0; N_PARAMS],
        &scenario(as_actors(&centres, &radii)).inputs(&config),
        &config,
    );
    assert_eq!(plain.column(col::CLEARANCE), padded.column(col::CLEARANCE));
}

#[test]
fn padding_an_empty_scene_reads_as_an_empty_scene() {
    let config = config();
    let f = forecast(&[]);
    let (centres, radii) = pad_actor_discs(&f.centres, &f.radii, 4);
    let actors: Vec<(f64, f64, f64)> = (0..radii.len())
        .map(|k| (centres[0][k][0], centres[0][k][1], radii[k]))
        .collect();
    let signal = rollout(
        &[0.0; N_PARAMS],
        &Scenario {
            actors,
            ..Scenario::at(6.0)
        }
        .inputs(&config),
        &config,
    );
    assert!(signal
        .column(col::CLEARANCE)
        .iter()
        .all(|c| (c - config.limits.saturation_m).abs() < 1e-6));
}

#[test]
fn too_many_discs_drop_the_farthest() {
    let f = forecast(&[car(10.0, 0.0), car(60.0, 0.0), car(30.0, 0.0)]);
    let (centres, radii) = pad_actor_discs(&f.centres, &f.radii, 4);
    assert_eq!(radii.len(), 4);
    assert!(centres[0].iter().all(|c| c[0] < 40.0));
}

#[test]
fn what_comes_up_from_behind_keeps_its_own_gap() {
    // Moving on along the route at 8 m/s: a cyclist alongside, one behind,
    // one past the ego's front and clear of it; a parked car beside the
    // ego; and padding.
    let config = config();
    let dt = config.horizon.step_s;
    let rows = |x: f64, y: f64, speed: f64| -> Vec<[f64; 2]> {
        (1..=config.horizon.n_steps)
            .map(|t| [x + speed * t as f64 * dt, y])
            .collect()
    };
    let discs = [
        (rows(0.0, 1.8, 8.0), 0.6, true),
        (rows(-10.0, 0.0, 8.0), 0.6, true),
        (rows(9.0, 1.8, 8.0), 0.6, false),
        (rows(2.0, 2.5, 0.0), 1.2, false),
        (rows(1e4, 1e4, 0.0), 0.0, false),
    ];
    let centres: Vec<Vec<[f64; 2]>> = (0..config.horizon.n_steps)
        .map(|t| discs.iter().map(|d| d.0[t]).collect())
        .collect();
    let radii: Vec<f64> = discs.iter().map(|d| d.1).collect();
    let expected: Vec<bool> = discs.iter().map(|d| d.2).collect();
    assert_eq!(
        coming_from_behind(&centres, &radii, &table(), 0.0, 0.0, &config),
        expected
    );
}

#[test]
fn what_the_ego_catches_up_is_not_coming_up_from_behind() {
    // NBD-BREAR-1 #3 at 37.55 s, in the rig frame: a cyclist (2 discs of
    // radius 0.5) at 3.9 m/s, 2.3 m to the left, 0.6 m ahead of the ego's
    // front and still within reach of it, as the ego overtakes it at
    // 6.5 m/s. It is the ego that comes up on it: the cyclist counts for
    // `collision_free`. The same cyclist gaining on an ego at 3 m/s keeps
    // its own gap.
    let config = config();
    let dt = config.horizon.step_s;
    let front = config.limits.ego_front_m();
    let centres: Vec<Vec<[f64; 2]>> = (1..=config.horizon.n_steps)
        .map(|t| {
            let x = front + 0.6 + 3.9 * t as f64 * dt;
            vec![[x, 2.3], [x + 0.75, 2.3]]
        })
        .collect();
    let radii = vec![0.5, 0.5];
    assert_eq!(
        coming_from_behind(&centres, &radii, &table(), 0.0, 6.5, &config),
        vec![false, false]
    );
    assert_eq!(
        coming_from_behind(&centres, &radii, &table(), 0.0, 3.0, &config),
        vec![true, true]
    );
}

#[test]
fn a_road_user_coming_across_into_the_way_ahead_is_crossing() {
    // NXF-DART-1: a cyclist setting off across the road ahead. It comes into
    // the ego's width round the route within the forecast; one standing at
    // the side, one walking along it, one in the way already, one behind,
    // and padding are not crossing.
    let config = config();
    let dt = config.horizon.step_s;
    let front = config.limits.ego_front_m();
    let rows = |x: f64, y: f64, vx: f64, vy: f64| -> Vec<[f64; 2]> {
        (1..=config.horizon.n_steps)
            .map(|t| [x + vx * t as f64 * dt, y + vy * t as f64 * dt])
            .collect()
    };
    let discs = [
        (rows(front + 30.0, 3.5, 0.0, -1.2), 0.5, true),
        (rows(front + 30.0, 3.5, 0.0, 0.0), 0.5, false),
        (rows(front + 30.0, 3.5, 1.2, 0.0), 0.5, false),
        (rows(front + 30.0, 3.5, 0.0, 1.2), 0.5, false),
        (rows(front + 30.0, 0.0, 0.0, 0.0), 0.5, false),
        (rows(-10.0, 3.5, 0.0, -1.2), 0.5, false),
        (rows(1e4, 1e4, 0.0, 0.0), 0.0, false),
    ];
    let centres: Vec<Vec<[f64; 2]>> = (0..config.horizon.n_steps)
        .map(|t| discs.iter().map(|d| d.0[t]).collect())
        .collect();
    let radii: Vec<f64> = discs.iter().map(|d| d.1).collect();
    let expected: Vec<bool> = discs.iter().map(|d| d.2).collect();
    assert_eq!(
        crossing_ahead(&centres, &radii, &table(), 0.0, &config.limits),
        expected
    );
}

#[test]
fn the_nearest_road_user_crossing_ahead_is_kept_behind_as_a_lead() {
    let config = config();
    let dt = config.horizon.step_s;
    let n = config.horizon.n_steps;
    let centres: Vec<Vec<[f64; 2]>> = (0..n)
        .map(|t| {
            let t = t as f64 * dt;
            vec![
                [30.0 + 2.0 * t, 3.5 - 1.2 * t],
                [20.0, 3.5 - 1.2 * t],
                [10.0, 0.0],
            ]
        })
        .collect();
    let radii = vec![0.5, 0.5, 0.5];
    let slices = vec![
        ActorSlice {
            decel_max_mps2: Some(6.0),
            ..Default::default()
        },
        ActorSlice {
            decel_max_mps2: None,
            ..Default::default()
        },
        ActorSlice::default(),
    ];
    let (at, speed, brake) = crossing_lead(
        &centres,
        &radii,
        &slices,
        &[true, false, false],
        &table(),
        dt,
    );
    assert_eq!(at.len(), n);
    assert!((at[0] - 29.5).abs() < 0.05, "{}", at[0]);
    assert!((speed[0] - 2.0).abs() < 0.05, "{}", speed[0]);
    assert_eq!(brake[0], 6.0);
    let (at, _, brake) = crossing_lead(
        &centres,
        &radii,
        &slices,
        &[true, true, false],
        &table(),
        dt,
    );
    assert!((at[0] - 19.5).abs() < 0.05);
    assert!(brake[0].is_infinite());
    assert!(
        crossing_lead(&centres, &radii, &slices, &[false; 3], &table(), dt)
            .0
            .is_empty()
    );
}
