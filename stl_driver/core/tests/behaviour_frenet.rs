//! `tests/test_frenet.py`, ported: the route coordinate system, mostly sign
//! conventions -- a flipped lateral sign steers confidently the wrong way.

mod common;

use common::scenario::{curved_route, straight_route};
use stl_driver_core::frenet::{distance_behind_start, RouteTable};

type P2 = [f64; 2];

fn straight() -> Vec<P2> {
    straight_route(300.0, 2.0)
}

fn table_for(route: &[P2], ds: f64, length_m: f64) -> RouteTable {
    RouteTable::build(route, ds, length_m, 0.0).unwrap()
}

fn rotated(route: &[P2], yaw: f64, shift: P2) -> Vec<P2> {
    let (s, c) = yaw.sin_cos();
    route
        .iter()
        .map(|p| {
            [
                c * p[0] - s * p[1] + shift[0],
                s * p[0] + c * p[1] + shift[1],
            ]
        })
        .collect()
}

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}

#[test]
fn the_origin_projects_to_the_start_of_a_route_that_starts_there() {
    let (s, d) = table_for(&straight(), 1.0, 200.0).project([0.0, 0.0]);
    close(s, 0.0, 1e-6);
    close(d, 0.0, 1e-6);
}

#[test]
fn station_measures_distance_along_the_route() {
    close(
        table_for(&straight(), 1.0, 200.0).project([37.0, 0.0]).0,
        37.0,
        1e-6,
    );
}

#[test]
fn offset_is_positive_to_the_left_and_negative_to_the_right() {
    let table = table_for(&straight(), 1.0, 200.0);
    close(table.project([10.0, 1.5]).1, 1.5, 1e-6);
    close(table.project([10.0, -1.5]).1, -1.5, 1e-6);
}

#[test]
fn a_route_shifted_left_puts_the_ego_to_its_right() {
    let route: Vec<P2> = straight().iter().map(|p| [p[0], p[1] + 1.0]).collect();
    close(
        table_for(&route, 1.0, 200.0).project([0.0, 0.0]).1,
        -1.0,
        1e-3,
    );
}

#[test]
fn projection_round_trips_on_a_straight_route() {
    let table = table_for(&straight(), 1.0, 200.0);
    for point in [[12.0, 0.8], [45.0, -1.1], [90.0, 0.0]] {
        let (s, d) = table.project(point);
        let (back, _) = table.frenet_to_xy(s, d);
        close(back[0], point[0], 1e-3);
        close(back[1], point[1], 1e-3);
    }
}

#[test]
fn projection_round_trips_on_a_curve() {
    let table = table_for(&curved_route(60.0, 1.2), 1.0, 120.0);
    for (s, d) in [(5.0, 0.0), (20.0, 0.9), (40.0, -0.7), (60.0, 0.4)] {
        let (point, _) = table.frenet_to_xy(s, d);
        let (rs, rd) = table.project(point);
        close(rs, s, 0.02);
        close(rd, d, 0.02);
    }
}

#[test]
fn the_table_is_uniformly_spaced() {
    let table = table_for(&straight(), 0.5, 50.0);
    for w in table.xy.windows(2) {
        close(
            ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt(),
            0.5,
            1e-6,
        );
    }
}

#[test]
fn the_table_extends_past_the_published_route() {
    let table = table_for(&straight_route(80.0, 2.0), 1.0, 200.0);
    close(table.published_length_m, 80.0, 1e-9);
    assert!(table.table_length_m() >= 200.0);
    close(table.lookup(150.0).0[0], 150.0, 1e-3);
}

#[test]
fn tangents_are_unit_length() {
    for t in &table_for(&curved_route(60.0, 1.2), 1.0, 120.0).tangent {
        close((t[0] * t[0] + t[1] * t[1]).sqrt(), 1.0, 1e-6);
    }
}

#[test]
fn a_degenerate_route_is_rejected_rather_than_producing_nonsense() {
    let e = RouteTable::build(&[[0.0, 0.0]], 1.0, 200.0, 0.0).unwrap_err();
    assert!(e.message().contains("at least two points"), "{e}");
    let e = RouteTable::build(&[[0.0, 0.0]; 4], 1.0, 200.0, 0.0).unwrap_err();
    assert!(e.message().contains("zero length"), "{e}");
}

#[test]
fn projection_handles_points_behind_the_route_start() {
    let table = table_for(&straight(), 1.0, 200.0);
    let (s, d) = table.project([-2.0, 0.0]);
    close(s, -2.0, 1e-6);
    close(d, 0.0, 1e-6);
    let (s, d) = table.project([-5.0, 1.5]);
    close(s, -5.0, 1e-6);
    close(d, 1.5, 1e-6);
}

#[test]
fn a_table_reaching_back_gives_a_point_behind_the_route_start_its_station() {
    for yaw in [0.0f64, 0.7, -2.5] {
        for ds in [1.0, 2.0] {
            let heading = [yaw.cos(), yaw.sin()];
            let route = rotated(&straight(), yaw, [1.4 * heading[0], 1.4 * heading[1]]);
            let behind = distance_behind_start(&route, [0.0, 0.0]);
            close(behind, 1.4, 1e-9);
            let table = RouteTable::build(&route, ds, 200.0, behind).unwrap();
            let (s, d) = table.project([0.0, 0.0]);
            close(s - table.route_start_m, -1.4, 1e-6);
            close(d, 0.0, 1e-6);
            close(table.published_length_m - table.route_start_m, 300.0, 1e-9);
            let plain = RouteTable::build(&route, ds, 200.0, 0.0).unwrap();
            let start = (table.route_start_m / ds).round() as usize;
            for (a, b) in table.xy[start..].iter().zip(&plain.xy) {
                close(a[0], b[0], 1e-9);
                close(a[1], b[1], 1e-9);
            }
            for (a, b) in table.curvature[start + 2..]
                .iter()
                .zip(&plain.curvature[2..])
            {
                close(*a, *b, 1e-9);
            }
            let point = [37.0 * heading[0], 37.0 * heading[1]];
            close(
                table.project(point).0 - table.route_start_m,
                plain.project(point).0,
                1e-6,
            );
        }
    }
}

#[test]
fn the_ego_on_or_ahead_of_the_route_start_extends_nothing() {
    let route = straight();
    assert_eq!(distance_behind_start(&route, [0.0, 0.0]), 0.0);
    assert_eq!(distance_behind_start(&route, [5.0, 3.0]), 0.0);
    let table = RouteTable::build(&route, 1.0, 200.0, 0.0).unwrap();
    assert_eq!(table.route_start_m, 0.0);
    close(table.published_length_m, 300.0, 1e-9);
}

#[test]
fn the_table_reaches_back_along_the_first_segment_of_a_curve() {
    let shifted: Vec<P2> = curved_route(60.0, 1.2)
        .iter()
        .map(|p| [p[0] + 2.5, p[1]])
        .collect();
    let table = RouteTable::build(
        &shifted,
        1.0,
        200.0,
        distance_behind_start(&shifted, [0.0, 0.0]),
    )
    .unwrap();
    let mut first = [shifted[1][0] - shifted[0][0], shifted[1][1] - shifted[0][1]];
    let n = (first[0] * first[0] + first[1] * first[1]).sqrt();
    first = [first[0] / n, first[1] / n];
    for (point, expected) in [([0.0, 0.0], -2.5), ([1.0, 0.2], -1.5)] {
        let relative = [point[0] - shifted[0][0], point[1] - shifted[0][1]];
        let (s, d) = table.project(point);
        close(
            s - table.route_start_m,
            relative[0] * first[0] + relative[1] * first[1],
            1e-6,
        );
        close(d, first[0] * relative[1] - first[1] * relative[0], 1e-6);
        close(s - table.route_start_m, expected, 1e-2);
    }
}

#[test]
fn station_is_exact_between_grid_points_on_a_straight_route() {
    for ds in [1.0, 2.0] {
        let table = table_for(&straight(), ds, 200.0);
        for k in 0..1800 {
            let station = k as f64 * 0.05;
            let lateral = if k % 3 == 0 { 0.8 } else { -0.5 };
            let (s, d) = table.project([station, lateral]);
            close(s, station, 1e-6);
            close(d, lateral, 1e-6);
        }
    }
}

#[test]
fn station_is_exact_between_grid_points_on_a_curve() {
    let table = table_for(&curved_route(20.0, 1.5), 1.0, 40.0);
    for k in 0..290 {
        let station = k as f64 * 0.1;
        let (s, d) = table.project(table.frenet_to_xy(station, 0.0).0);
        close(s, station, 1e-6);
        close(d, 0.0, 1e-6);
    }
}

#[test]
fn projection_round_trips_off_grid_on_a_curve() {
    let table = table_for(&curved_route(20.0, 1.5), 1.0, 40.0);
    for (s, d) in [
        (10.7, 0.0),
        (10.7, 1.5),
        (10.9, -1.5),
        (15.55, 0.9),
        (20.95, -0.7),
    ] {
        let (rs, rd) = table.project(table.frenet_to_xy(s, d).0);
        close(rs, s, 0.05);
        close(rd, d, 0.01);
    }
}

#[test]
fn projection_handles_points_beyond_the_table_end() {
    let table = table_for(&straight(), 1.0, 50.0);
    let (s, d) = table.project([table.table_length_m() + 3.0, 0.4]);
    close(s, table.table_length_m() + 3.0, 1e-6);
    close(d, 0.4, 1e-6);
}

#[test]
fn stations_beyond_either_end_are_extrapolated_along_the_end_segments() {
    let table = table_for(
        &rotated(&curved_route(60.0, 1.2), 0.4, [3.0, -1.0]),
        1.0,
        60.0,
    );
    let end = table.table_length_m();
    let m = table.xy.len();
    let first = [
        (table.xy[1][0] - table.xy[0][0]) / table.ds,
        (table.xy[1][1] - table.xy[0][1]) / table.ds,
    ];
    let last = [
        (table.xy[m - 1][0] - table.xy[m - 2][0]) / table.ds,
        (table.xy[m - 1][1] - table.xy[m - 2][1]) / table.ds,
    ];
    for past in [0.5, 3.0, 25.0] {
        let (p0, t0) = table.frenet_to_xy(-past, 0.0);
        let (p1, t1) = table.frenet_to_xy(end + past, 0.0);
        for i in 0..2 {
            close(p0[i], table.xy[0][i] - past * first[i], 1e-9);
            close(p1[i], table.xy[m - 1][i] + past * last[i], 1e-9);
            close(t0[i], table.tangent[0][i], 1e-9);
            close(t1[i], table.tangent[m - 1][i], 1e-9);
        }
    }
}

#[test]
fn projection_round_trips_beyond_either_end() {
    let table = table_for(
        &rotated(&curved_route(60.0, 1.2), -0.9, [0.0, 2.0]),
        1.0,
        60.0,
    );
    let end = table.table_length_m();
    for past in [0.5, 3.0, 25.0] {
        for (s, d) in [
            (-past, 0.0),
            (-past, 1.2),
            (end + past, -0.8),
            (-past, 0.6),
            (-past, -1.5),
            (end + past, 0.0),
        ] {
            let (rs, rd) = table.project(table.frenet_to_xy(s, d).0);
            close(rs, s, 1e-6);
            close(rd, d, 1e-6);
        }
    }
}

#[test]
fn curvature_is_right_at_both_ends_of_the_table() {
    let radius = 20.0;
    let route: Vec<P2> = (0..400)
        .map(|i| {
            let a = 4.0 * i as f64 / 399.0;
            [radius * a.sin(), radius * (1.0 - a.cos())]
        })
        .collect();
    for k in &table_for(&route, 1.0, 60.0).curvature {
        close(*k, 1.0 / radius, 2e-3 / radius);
    }
}
