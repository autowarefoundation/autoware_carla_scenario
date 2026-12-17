//! Closed-loop tests of the ported STL driver, after
//! `stl_driver/tests/test_closed_loop.py`: a vehicle that drives exactly the
//! first step of each plan, on a straight or curved route, with a red light
//! or a slow leader.

use acs_preview::stl::{DriveInput, StlConfig, StlDriver, WorldActor};

struct Run {
    stations: Vec<f64>,
    speeds: Vec<f64>,
    max_route_error: f64,
    fallbacks: usize,
    min_gap: f64,
}

/// A route along `centre(s)`, `length` long.
fn route_points(length: f64, curve: Option<f64>) -> Vec<[f64; 2]> {
    // Less than one turn of a curve, so that the nearest point is the one.
    let length = curve.map_or(length, |r| length.min(1.5 * std::f64::consts::PI * r));
    (0..=(length as usize))
        .map(|i| {
            let s = i as f64;
            match curve {
                None => [s, 0.0],
                Some(r) => {
                    let a = s / r;
                    [r * a.sin(), r * (1.0 - a.cos())]
                }
            }
        })
        .collect()
}

fn station_of(route: &[[f64; 2]], p: [f64; 2]) -> (f64, f64) {
    let mut best = (f64::INFINITY, 0.0);
    let mut acc = 0.0;
    for w in route.windows(2) {
        let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
        let len = d[0].hypot(d[1]);
        let f = (((p[0] - w[0][0]) * d[0] + (p[1] - w[0][1]) * d[1]) / (len * len)).clamp(0.0, 1.0);
        let q = [w[0][0] + f * d[0], w[0][1] + f * d[1]];
        let e = (p[0] - q[0]).hypot(p[1] - q[1]);
        if e < best.0 {
            best = (e, acc + f * len);
        }
        acc += len;
    }
    (best.1, best.0)
}

/// `steps` policy steps of 0.1 s. `light_at`: station of a red light's
/// line. `leader`: start station and speed of a vehicle ahead in the lane.
fn run(
    steps: usize,
    speed0: f64,
    curve: Option<f64>,
    light_at: Option<f64>,
    leader: Option<(f64, f64)>,
) -> Run {
    let config = StlConfig::default();
    let mut driver = StlDriver::new(config.clone());
    let full = route_points(400.0, curve);
    let mut position = full[0];
    let mut yaw = 0.0f64;
    let mut speed = speed0;
    let mut accel = 0.0;
    let mut out = Run {
        stations: vec![],
        speeds: vec![],
        max_route_error: 0.0,
        fallbacks: 0,
        min_gap: f64::INFINITY,
    };
    for step in 0..steps {
        let t = step as f64 * 0.1;
        let (s0, err) = station_of(&full, position);
        out.max_route_error = out.max_route_error.max(err);
        let start = s0.floor() as usize;
        let route: Vec<[f64; 2]> = full[start..(start + 81).min(full.len())].to_vec();
        let light = light_at.and_then(|line| {
            let d = line - s0;
            (d >= 0.0).then(|| (d, full[line as usize]))
        });
        let mut actors = vec![];
        if let Some((s_lead, v_lead)) = leader {
            let s = s_lead + v_lead * t;
            let centre = full[s as usize];
            let next = full[s as usize + 1];
            let h = (next[1] - centre[1]).atan2(next[0] - centre[0]);
            actors.push(WorldActor {
                centre,
                velocity: [v_lead * h.cos(), v_lead * h.sin()],
                yaw: h,
                length: 4.5,
                width: 1.9,
            });
            // Bumper to bumper: the ego's front is 3.75 m ahead of its rear axle.
            out.min_gap = out.min_gap.min(s - 2.25 - (s0 + 3.75));
        }
        let plan = driver.drive(&DriveInput {
            time_s: t,
            position,
            yaw,
            speed_mps: speed,
            accel_mps2: accel,
            route,
            light,
            actors,
            speed_limit_mps: 0.0,
            velocity_limit_mps: None,
        });
        if plan.emergency {
            out.fallbacks += 1;
        }
        let next = plan.positions[0];
        let v = plan.speeds[0];
        accel = (v - speed) / 0.1;
        speed = v;
        let d = [next[0] - position[0], next[1] - position[1]];
        if d[0].hypot(d[1]) > 1e-4 {
            yaw = d[1].atan2(d[0]);
        }
        position = next;
        out.speeds.push(speed);
        out.stations.push(station_of(&full, position).0);
    }
    out
}

#[test]
fn it_drives_the_route_and_tracks_it_closely() {
    let r = run(150, 0.0, Some(60.0), None, None);
    assert!(
        *r.stations.last().unwrap() > 40.0,
        "{:?}",
        r.stations.last()
    );
    assert!(r.max_route_error < 1.5, "{}", r.max_route_error);
    assert_eq!(r.fallbacks, 0);
}

#[test]
fn it_keeps_below_the_target_speed() {
    let r = run(200, 0.0, None, None, None);
    let top = r.speeds.iter().cloned().fold(0.0, f64::max);
    // The cruise speed (8 m/s) plus the rule's tolerance.
    assert!(top < 8.5, "{top}");
    assert!(top > 6.0, "{top}");
}

#[test]
fn it_pulls_away_from_a_standstill() {
    let r = run(60, 0.0, None, None, None);
    assert!(r.speeds[0] < 0.5);
    assert!(r.speeds[r.speeds.len() - 20..].iter().sum::<f64>() / 20.0 > 1.5);
    assert!(*r.stations.last().unwrap() > 8.0);
}

#[test]
fn it_stops_for_a_red_light() {
    let r = run(200, 5.0, None, Some(30.0), None);
    let furthest = r.stations.iter().cloned().fold(0.0, f64::max);
    assert!(furthest < 30.0, "{furthest}");
    let settled = r.speeds[r.speeds.len() - 10..].iter().sum::<f64>() / 10.0;
    assert!(settled < 0.5, "{settled}");
    // At the margin, not far short of it.
    assert!(furthest > 30.0 - 4.0 - 2.5, "{furthest}");
    assert_eq!(r.fallbacks, 0);
}

#[test]
fn it_does_not_reverse() {
    let r = run(200, 6.0, None, Some(25.0), None);
    assert!(r.speeds.iter().all(|v| *v >= 0.0));
    assert!(r.stations.windows(2).all(|w| w[1] >= w[0] - 1e-6));
}

#[test]
fn it_keeps_headway_behind_a_slow_leader() {
    let r = run(300, 6.0, None, None, Some((25.0, 3.0)));
    // Never closer than the standstill gap's worth, and it does follow.
    assert!(r.min_gap > 2.0, "{}", r.min_gap);
    let tail = r.speeds[r.speeds.len() - 30..].iter().sum::<f64>() / 30.0;
    assert!((tail - 3.0).abs() < 0.8, "{tail}");
}

#[test]
fn a_step_is_fast_enough() {
    let config = StlConfig::default();
    let mut driver = StlDriver::new(config);
    let full = route_points(200.0, Some(80.0));
    let actors: Vec<WorldActor> = (0..8)
        .map(|i| WorldActor {
            centre: full[15 + 10 * i],
            velocity: [3.0, 0.0],
            yaw: 0.0,
            length: 4.5,
            width: 1.9,
        })
        .collect();
    let input = DriveInput {
        time_s: 0.0,
        position: full[0],
        yaw: 0.0,
        speed_mps: 6.0,
        accel_mps2: 0.0,
        route: full[..81].to_vec(),
        light: None,
        actors,
        speed_limit_mps: 0.0,
        velocity_limit_mps: None,
    };
    let start = std::time::Instant::now();
    let n = 10;
    for _ in 0..n {
        driver.drive(&input);
    }
    let per = start.elapsed().as_secs_f64() / n as f64;
    eprintln!("STL step: {:.2} ms", per * 1e3);
    // Generous for an unoptimised build; the release figure is in the README.
    assert!(per < 0.5);
}
