//! Yielding to oncoming traffic at a turn across it (`yield_at_crosswalk`'s
//! stop): a vehicle turning right (left, where traffic keeps right) at a
//! junction must not hinder one coming the other way going straight on or
//! turning left (Japan's Road Traffic Act, art. 37; the Vienna Convention's
//! art. 18.4). The ego stops short of where its turn meets the oncoming
//! road user's way, inside the junction, until it has gone past. See
//! `docs/RULES.md`, `yield_at_crosswalk`.
//!
//! Only on that turn: which one it is, the driving side says
//! ([`StlDriverConfig::across_side`]). On the kerb-side turn (a left turn
//! where traffic keeps left) it is the oncoming road user turning across
//! that gives way, and its way, which can join the ego's exit, is not read:
//! inside a junction a right-of-way turner into the exit of a turn across
//! and a kerb-side merger into the exit of a kerb-side turn look alike.
//!
//! A road user's way is its lane's: the lanelet it is on and those that
//! follow, as the policy reads them off the map (`StepInput::actor_lanes`),
//! driven at the speed it has now. A straight line from its velocity missed
//! a truck on a curved lane, which turned into the stopped ego's way off its
//! line.
use crate::config::StlDriverConfig;
use crate::frenet::{RouteTable, P2};
use crate::geometry::Pose;
use crate::hook::{time_to_cover, Band, HookTurn};
use crate::perception::{Actor, TrafficLight};
use crate::rollout::CrossingWay;

/// What [`read_oncoming`] found: the road users it yields to, and when the
/// first of them reaches the ego's way, s, for the debug scalars; and every
/// way of an oncoming road user it read that crosses the ego's still to come,
/// yielded to or not, for `collision_free` to read a plan's end against
/// ([`CrossingWay`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OncomingReading {
    pub yielding_to: usize,
    pub arrives_s: f64,
    pub ways: Vec<CrossingWay>,
}

/// Where to stop for oncoming road users whose way crosses the turn ahead,
/// as a crosswalk's stop: the station and gate `yield_at_crosswalk` reads.
///
/// Nothing is read unless `turn` goes to the side a turn across oncoming
/// traffic goes to: the left where traffic keeps right, the right where it
/// keeps left (`config.driving_side`, else `map_side`, the side the map
/// says, else the right; [`StlDriverConfig::across_side`]).
///
/// A vehicle or a two-wheeler (not a pedestrian: [`Actor::pedestrian`]
/// without [`Actor::two_wheeler`]) is yielded to when it is coming the other
/// way -- its velocity against the route where the junction starts --
/// faster than `crosswalk.walking_mps`, and one of its ways along its lanes
/// (`lanes`, in the rig's `local` frame; none, and it is not read) enters the
/// band the ego's body sweeps through the junction -- where it drives, at its
/// offset off the route `offset0_m`, out to half the ego's width and half of
/// what the road user's body covers across the route either side, its width
/// and its length as its way runs at an angle to the route ([`Band`]) --
/// anywhere between where its way enters the band and where it leaves it,
/// before the ego's rear could be past where that
/// way leaves the band, driving on from its speed at `limits.pace_accel_mps2`
/// up to the speed the turn's cap is held at, or the target speed (as
/// [`crate::hook::read_hook`]). It is taken to drive its way at the speed it
/// has now. It comes when its body is first over the band anywhere along
/// that stretch, not where the way enters it: a way running in across the
/// turn reaches the stretch's far end -- where the ego is last -- first.
/// Read where the way enters the band, a slow van coming in so was taken
/// to come after the ego had gone through, when it came before.
///
/// The ego stops with its front where its route meets the band of the
/// nearest such way: the stop station is that station less `ego_front_m`.
/// One it can no longer stop short of (`limits.stop_room_m` from this
/// state), or whose band its front is in already, is not stopped for:
/// stopped there, the ego would stand where the road user is to go, so it
/// goes on through and `collision_free` keeps clear of it. Once it stops
/// (`previous`), it keeps stopping for every road user whose way still
/// crosses its own while it is to come: one that slows for the stopped ego
/// is let by, not cut off.
///
/// Every way of such a road user (yielded to or not) that crosses the band
/// anywhere the ego's body is still to sweep -- from its rear on, until its
/// rear is out of the junction -- is in the reading's `ways`: where the
/// ego's front reaches it and its rear is past it, and the soonest the road
/// user's body reaches the band between the two ([`CrossingWay`]). Going
/// through, the ego counts on `collision_free` to keep clear; and a plan
/// that ends stopped in a way its road user reaches only after the horizon
/// meets nothing within it. Read against these, it is the collision it is.
#[allow(clippy::too_many_arguments)]
pub fn read_oncoming(
    actors: &[Actor],
    lanes: &[Vec<Vec<P2>>],
    anchor: &Pose,
    table: &RouteTable,
    station0_m: f64,
    offset0_m: f64,
    turn: Option<HookTurn>,
    map_side: Option<&str>,
    config: &StlDriverConfig,
    speed_mps: f64,
    accel_mps2: f64,
    target_speed_mps: f64,
    previous: Option<&TrafficLight>,
) -> (TrafficLight, OncomingReading) {
    let inactive = (TrafficLight::inactive(), OncomingReading::default());
    let Some(turn) = turn else {
        return inactive;
    };
    // The kerb-side turn: the oncoming road user gives way.
    if turn.side * config.across_side(map_side) <= 0.0 {
        return inactive;
    }
    let limits = &config.limits;
    let front = station0_m + limits.ego_front_m();
    let rear = station0_m - limits.ego_rear_m();
    if rear >= turn.exit_m || table.len() < 2 {
        return inactive;
    }
    // Its front out of the junction, nothing is stopped for; its rear still
    // in, the ways it is still to be past are read.
    let stops = front < turn.exit_m;
    let through_mps = config.turning.speed_mps.map_or(target_speed_mps, |cap| {
        (cap - limits.speed_tolerance_mps)
            .max(0.5 * cap)
            .min(target_speed_mps)
    });
    let held = previous.is_some_and(|p| p.active);
    let room = limits.ego_front_m() + limits.stop_room_m(speed_mps, accel_mps2);
    let (_, entry_tangent, _) = table.lookup(turn.entry_m);
    let to_rig = anchor.inverse();
    let mut line: Option<(f64, P2)> = None;
    let mut reading = OncomingReading {
        yielding_to: 0,
        arrives_s: f64::INFINITY,
        ways: Vec::new(),
    };
    for (actor, ways) in actors.iter().zip(lanes) {
        if (actor.pedestrian && !actor.two_wheeler) || actor.heading_unknown || ways.is_empty() {
            continue;
        }
        let v = to_rig.rotate(actor.velocity_mps);
        let v: P2 = [v[0], v[1]];
        let speed = v[0].hypot(v[1]);
        // Coming the other way, and moving.
        if speed <= config.crosswalk.walking_mps
            || v[0] * entry_tangent[0] + v[1] * entry_tangent[1] >= 0.0
        {
            continue;
        }
        let band = Band::of(actor, offset0_m, limits.ego_width_m);
        let mut found: Option<(f64, f64)> = None;
        for way in ways {
            let rig: Vec<P2> = way
                .iter()
                .map(|p| {
                    let q = to_rig.transform_point([p[0], p[1], 0.0]);
                    [q[0], q[1]]
                })
                .collect();
            if let Some(way) = crossing_way(
                &band,
                table,
                &rig,
                turn.entry_m.max(rear),
                turn.exit_m,
                speed,
            ) {
                reading.ways.push(CrossingWay {
                    enter_m: way.enter_m - limits.ego_front_m(),
                    leave_m: way.leave_m + limits.ego_rear_m(),
                    arrives_s: way.arrives_s,
                });
            }
            if !stops {
                continue;
            }
            let Some(CrossingWay {
                enter_m: in_m,
                leave_m: out_m,
                arrives_s,
            }) = crossing_way(
                &band,
                table,
                &rig,
                turn.entry_m.max(front),
                turn.exit_m,
                speed,
            )
            else {
                continue;
            };
            // Already in its way, or too near to stop short of it: go on through.
            if in_m <= front || (!held && in_m - station0_m < room) {
                continue;
            }
            let past_m = out_m + limits.ego_rear_m() - station0_m;
            let first =
                arrives_s <= time_to_cover(past_m, speed_mps, through_mps, limits.pace_accel_mps2);
            if !(first || held) {
                continue;
            }
            if found.is_none_or(|(m, _)| in_m < m) {
                found = Some((in_m, arrives_s));
            }
            reading.arrives_s = reading.arrives_s.min(arrives_s);
        }
        let Some((in_m, _)) = found else {
            continue;
        };
        reading.yielding_to += 1;
        if line.is_none_or(|(m, _)| in_m < m) {
            line = Some((in_m, table.lookup(in_m).0));
        }
    }
    let Some((at, xy)) = line else {
        let reading = OncomingReading {
            ways: reading.ways,
            ..OncomingReading::default()
        };
        return (TrafficLight::inactive(), reading);
    };
    let local = anchor.transform_point([xy[0], xy[1], 0.0]);
    let stop = TrafficLight {
        stop_station_m: at - limits.ego_front_m(),
        active: true,
        margin_m: 0.0,
        line_xy: Some([local[0], local[1]]),
    };
    (stop, reading)
}

/// Where `way` crosses `band` between stations `from_m` and `to_m`: the
/// stations it enters and leaves the band at (the route's, not yet the
/// ego's rig's), and the soonest, s, a road user driving it at `speed_mps`
/// has its body over the band anywhere between the two -- read at the
/// station it enters at and at each of the route table's stations up to
/// where it leaves.
fn crossing_way(
    band: &Band,
    table: &RouteTable,
    way: &[P2],
    from_m: f64,
    to_m: f64,
    speed_mps: f64,
) -> Option<CrossingWay> {
    let ((in_m, ahead_m), out_m) = band.crossing(table, way, from_m, to_m)?;
    let first = (in_m / table.ds).ceil() as usize;
    let last = (out_m / table.ds).floor() as usize;
    let soonest_m = (first..=last)
        .filter_map(|i| band.reaches(table, way, i as f64 * table.ds))
        .fold(ahead_m, f64::min);
    Some(CrossingWay {
        enter_m: in_m,
        leave_m: out_m,
        arrives_s: soonest_m / speed_mps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight to x = 30, a quarter circle right of radius 12, then south.
    fn right_turn() -> RouteTable {
        let r = 12.0;
        let mut xy: Vec<P2> = (0..30).map(|i| [i as f64, 0.0]).collect();
        for k in 0..19 {
            let a = k as f64 / 18.0 * std::f64::consts::FRAC_PI_2;
            xy.push([30.0 + r * a.sin(), -r * (1.0 - a.cos())]);
        }
        xy.extend((1..60).map(|i| [30.0 + r, -r - i as f64]));
        RouteTable::build(&xy, 1.0, 110.0, 0.0).unwrap()
    }

    fn car(x: f64, y: f64, vx: f64) -> Actor {
        Actor {
            pose: Pose {
                position: [x, y, 0.0],
                quat_xyzw: [0.0, 0.0, 1.0, 0.0],
            },
            velocity_mps: [vx, 0.0, 0.0],
            size_m: [4.5, 1.9],
            heading_unknown: false,
            pedestrian: false,
            two_wheeler: false,
            static_object: false,
        }
    }

    /// A straight lane through `actor`, the way it drives.
    fn straight_lane(actor: &Actor) -> Vec<Vec<P2>> {
        let [x, y, _] = actor.pose.position;
        let dx = actor.velocity_mps[0].signum() * 200.0;
        vec![vec![[x, y], [x + dx, y]]]
    }

    /// Traffic keeping left, as these tests lay it out (the oncoming lane at
    /// y = -3.5, right of the ego's): a right turn is across it.
    fn capped() -> StlDriverConfig {
        let mut config = StlDriverConfig::default();
        config.turning.speed_mps = Some(2.778);
        config.driving_side = Some("left".to_string());
        config
    }

    fn origin() -> Pose {
        Pose {
            position: [0.0; 3],
            quat_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }

    const RIGHT: HookTurn = HookTurn {
        entry_m: 30.0,
        exit_m: 52.0,
        side: -1.0,
    };

    fn read_at(
        actors: &[Actor],
        station: f64,
        speed: f64,
        previous: Option<&TrafficLight>,
    ) -> (TrafficLight, OncomingReading) {
        let lanes: Vec<_> = actors.iter().map(straight_lane).collect();
        read_along(actors, &lanes, station, speed, previous)
    }

    fn read_along(
        actors: &[Actor],
        lanes: &[Vec<Vec<P2>>],
        station: f64,
        speed: f64,
        previous: Option<&TrafficLight>,
    ) -> (TrafficLight, OncomingReading) {
        read_oncoming(
            actors,
            lanes,
            &origin(),
            &right_turn(),
            station,
            0.0,
            Some(RIGHT),
            None,
            &capped(),
            speed,
            0.0,
            8.333,
            previous,
        )
    }

    #[test]
    fn an_oncoming_car_going_straight_is_yielded_to_short_of_its_lane() {
        // Its lane 3.5 m to the right; the turn meets it about x = 38.5.
        let (stop, reading) = read_at(&[car(80.0, -3.5, -10.0)], 30.0, 2.0, None);
        assert!(stop.active);
        assert_eq!(reading.yielding_to, 1);
        let config = capped();
        let front = stop.stop_station_m + config.limits.ego_front_m();
        assert!(front > 30.0 && front < 39.4, "front {front}");
    }

    #[test]
    fn not_one_going_the_same_way_nor_far_off_nor_a_cyclist() {
        assert!(!read_at(&[car(80.0, -3.5, 10.0)], 30.0, 2.0, None).0.active);
        assert!(
            !read_at(&[car(400.0, -3.5, -10.0)], 30.0, 2.0, None)
                .0
                .active
        );
        let mut walker = car(80.0, -3.5, -5.0);
        walker.pedestrian = true;
        assert!(!read_at(&[walker], 30.0, 2.0, None).0.active);
        // A two-wheeler is given way to, as fast as the car.
        let mut rider = car(80.0, -3.5, -10.0);
        (rider.pedestrian, rider.two_wheeler) = (true, true);
        assert!(read_at(&[rider], 30.0, 2.0, None).0.active);
    }

    #[test]
    fn its_way_is_its_lanes_not_a_straight_line() {
        // Heading along -x at y = 6, left of the turn: a straight line from its
        // velocity never meets the ego's way. Its lane bends right onto
        // y = -3.5 before the junction, across the ego's turn.
        let truck = car(80.0, 6.0, -10.0);
        let bending = vec![vec![[80.0, 6.0], [50.0, 6.0], [40.0, -3.5], [0.0, -3.5]]];
        let (stop, reading) = read_along(&[truck], &[bending], 30.0, 2.0, None);
        assert!(stop.active);
        assert_eq!(reading.yielding_to, 1);
        let straight = straight_lane(&truck);
        assert!(!read_along(&[truck], &[straight], 30.0, 2.0, None).0.active);
        // No lane, no way to read: not yielded to.
        assert!(!read_along(&[truck], &[vec![]], 30.0, 2.0, None).0.active);
    }

    #[test]
    fn the_front_stops_where_the_route_meets_its_band() {
        let config = capped();
        let actor = car(80.0, -3.5, -10.0);
        let (stop, _) = read_at(&[actor], 30.0, 2.0, None);
        let band = Band::of(&actor, 0.0, config.limits.ego_width_m);
        let ((in_m, _), _) = band
            .crossing(
                &right_turn(),
                &straight_lane(&actor)[0],
                RIGHT.entry_m,
                RIGHT.exit_m,
            )
            .unwrap();
        // No margin: the front at the band's edge, the stop line there.
        assert!((stop.stop_station_m + config.limits.ego_front_m() - in_m).abs() < 1e-9);
        assert_eq!(stop.margin_m, 0.0);
        // Inside the turn, short of the car's lane.
        let (p, _, _) = right_turn().lookup(in_m);
        assert!(
            in_m > RIGHT.entry_m && p[1] < 0.0 && p[1] > -3.5,
            "{in_m} {p:?}"
        );
    }

    /// A straight route along x, from 0 to 120 m.
    fn straight_route() -> RouteTable {
        let xy: Vec<P2> = (0..=120).map(|i| [i as f64, 0.0]).collect();
        RouteTable::build(&xy, 1.0, 120.0, 0.0).unwrap()
    }

    /// A band 1 m either side of the route, for a body 8.2 m by 2.5 m.
    const TRUCK_BAND: Band = Band {
        offset_m: 0.0,
        ego_half_m: 1.0,
        length_m: 8.2,
        width_m: 2.5,
    };

    /// Whether the box of `band`'s road user, centred at `c` and headed
    /// along the unit `e`, covers any of the stretch across the straight
    /// route at `x` the ego covers: sampled along the stretch.
    fn box_reaches(band: &Band, c: P2, e: P2, x: f64) -> bool {
        let reach = 0.5 * band.length_m.hypot(band.width_m);
        if (c[0] - x).abs() > reach {
            return false;
        }
        (0..=200).any(|k| {
            let y = band.offset_m - band.ego_half_m + 2.0 * band.ego_half_m * k as f64 / 200.0;
            let d = [x - c[0], y - c[1]];
            let along = d[0] * e[0] + d[1] * e[1];
            let aside = -d[0] * e[1] + d[1] * e[0];
            along.abs() <= 0.5 * band.length_m && aside.abs() <= 0.5 * band.width_m
        })
    }

    /// The first station, to 1 cm, at which the box of `band`'s road user,
    /// moved along `way` in steps of 1 cm, centred on it and headed along
    /// it, covers any of the ego's stretch (sampled every 1 cm across).
    fn first_reached(band: &Band, way: &[P2]) -> Option<f64> {
        let mut poses = Vec::new();
        for pair in way.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let run = (b[0] - a[0]).hypot(b[1] - a[1]);
            let e = [(b[0] - a[0]) / run, (b[1] - a[1]) / run];
            let n = (run / 0.01).ceil() as usize;
            poses.extend((0..=n).map(|k| {
                let m = run * k as f64 / n as f64;
                ([a[0] + m * e[0], a[1] + m * e[1]], e)
            }));
        }
        let reached = |x: f64| poses.iter().any(|(c, e)| box_reaches(band, *c, *e, x));
        // By decimetres, then by centimetres over the last one.
        let coarse = (0..=1200).map(|i| i as f64 * 0.1).find(|x| reached(*x))?;
        (0..=10)
            .map(|i| coarse - 0.1 + i as f64 * 0.01)
            .find(|x| reached(*x))
    }

    #[test]
    fn a_straight_way_at_an_angle_is_read_where_its_width_sweeps_the_band() {
        // A way at 20 degrees to the route, crossing it at x = 60, coming
        // down it (-x) from the left. Its box sweeps the strip its width
        // makes about the way, W / cos 20 across the route: the first station
        // whose stretch (|y| <= 1) it meets is where the strip's edge meets
        // the stretch's right-hand end, (1 + 1.25 / cos 20) / tan 20 short of
        // x = 60. Read exactly, not at the station after.
        let theta = 20f64.to_radians();
        let u = [-theta.cos(), -theta.sin()];
        let start = [60.0 - 60.0 * u[0], -60.0 * u[1]];
        let way = vec![start, [60.0 + 60.0 * u[0], 60.0 * u[1]]];
        let ((in_m, ahead), _) = TRUCK_BAND
            .crossing(&straight_route(), &way, 10.0, 110.0)
            .unwrap();
        let entry = 60.0 - (1.0 + 1.25 / theta.cos()) / theta.tan();
        assert!((in_m - entry).abs() < 1e-9, "{in_m} vs {entry}");
        // It reaches that end by its side, from when its front does: its
        // centre half its length short of the end's foot on its way.
        let foot = (entry - start[0]) * u[0] + (-1.0 - start[1]) * u[1];
        assert!(
            (ahead - (foot - 4.1)).abs() < 1e-6,
            "{ahead} vs {}",
            foot - 4.1
        );
        // As a box swept along it finds, to the sampling's step.
        let sampled = first_reached(&TRUCK_BAND, &way).unwrap();
        assert!((in_m - sampled).abs() <= 0.01 + 1e-9, "{in_m} vs {sampled}");
        // Its length adds nothing across the route on a straight way: a
        // shorter body of the same width reads the same entry.
        let short = Band {
            length_m: 1.0,
            ..TRUCK_BAND
        };
        let ((short_in, _), _) = short
            .crossing(&straight_route(), &way, 10.0, 110.0)
            .unwrap();
        assert!((short_in - in_m).abs() < 1e-9);
    }

    #[test]
    fn a_long_body_on_a_bend_is_read_where_its_corner_reaches() {
        // Coming down the route (-x) on its left, a way that runs in at
        // 20 degrees then bends, on a 20 m radius, to run alongside 2.45 m
        // off it: the strip its width sweeps about the way stays 0.2 m clear
        // of the band (1 m + half of 2.5 m). Round the bend the truck's
        // front runs on along its heading while the way turns off it: its
        // front corner reaches into the band.
        let (r, theta, y_end) = (20.0, 20f64.to_radians(), 2.45);
        // The bend ends at x = 40, where the way runs alongside.
        let centre = [40.0, y_end + r];
        let mut way: Vec<P2> = Vec::new();
        // In along the tangent to the bend's start.
        let start = [centre[0] + r * theta.sin(), centre[1] - r * theta.cos()];
        let (ux, uy) = (-theta.cos(), -theta.sin());
        way.push([start[0] - 40.0 * ux, start[1] - 40.0 * uy]);
        for k in 0..=40 {
            let a = theta * (1.0 - k as f64 / 40.0);
            way.push([centre[0] + r * a.sin(), centre[1] - r * a.cos()]);
        }
        way.push([-20.0, y_end]);
        let strip_clear = way
            .iter()
            .map(|p| p[1] - 1.25 - 1.0)
            .fold(f64::INFINITY, f64::min);
        assert!((strip_clear - 0.2).abs() < 1e-9, "{strip_clear}");
        // Its centre with half its width, as read before, never in the band.
        let centre_only = Band {
            length_m: 0.0,
            ..TRUCK_BAND
        };
        assert!(centre_only
            .crossing(&straight_route(), &way, 0.0, 110.0)
            .is_none());
        // Its box swept along it: it is.
        let ((in_m, _), out_m) = TRUCK_BAND
            .crossing(&straight_route(), &way, 0.0, 110.0)
            .expect("its corner reaches the band");
        assert!(in_m < out_m, "{in_m} {out_m}");
        // Where a box moved along the way in steps of 1 cm first reaches it,
        // to a centimetre (the chord of the bend's polyline aside).
        let sampled = first_reached(&TRUCK_BAND, &way).unwrap();
        assert!((in_m - sampled).abs() <= 0.02, "{in_m} vs {sampled}");
    }

    #[test]
    fn a_road_user_whose_way_runs_along_the_route_reads_its_width_alone() {
        // Alongside a straight route, a body however long covers its width
        // across it: the band before, half the ego's and half its width.
        let band = Band {
            length_m: 12.0,
            ..TRUCK_BAND
        };
        let beside = |y: f64| band.crossing(&straight_route(), &[[80.0, y], [0.0, y]], 10.0, 60.0);
        assert!(beside(-2.25).is_some());
        assert!(beside(-2.26).is_none());
        // Already there at the first station read: its front there when its
        // centre is half its length on, 64 m along its way.
        let ((in_m, ahead), _) = beside(-2.0).unwrap();
        assert_eq!((in_m, ahead), (10.0, 64.0));
    }

    #[test]
    fn it_comes_when_its_body_first_reaches_the_stretch_of_the_band_it_crosses() {
        // The oncoming lane crosses the turn at about 45 degrees, coming from
        // the far side: the car reaches the far end of the stretch, where the
        // ego is last, before it reaches where its way enters the band.
        let actor = car(80.0, -3.5, -10.0);
        let (stop, reading) = read_at(&[actor], 30.0, 2.0, None);
        assert!(stop.active);
        let band = Band::of(&actor, 0.0, capped().limits.ego_width_m);
        let lane = &straight_lane(&actor)[0];
        let ((_, ahead_m), _) = band
            .crossing(&right_turn(), lane, RIGHT.entry_m, RIGHT.exit_m)
            .unwrap();
        assert!(reading.arrives_s < ahead_m / 10.0 - 0.1, "{reading:?}");
        // As soon as a box moved along its lane in steps of 1 cm first
        // covers any of the stretch (to a centimetre of its travel).
        let (in_m, out_m) = (
            reading.ways[0].enter_m + capped().limits.ego_front_m(),
            reading.ways[0].leave_m - capped().limits.ego_rear_m(),
        );
        let soonest = (0..=8000)
            .map(|k| k as f64 * 0.01)
            .find(|m| {
                let c = [80.0 - m, -3.5];
                let mut station = in_m;
                let mut hit = false;
                while station <= out_m && !hit {
                    let (p, t, _) = right_turn().lookup(station);
                    let n = [-t[1], t[0]];
                    hit = (0..=20).any(|j| {
                        let y = -band.ego_half_m + 2.0 * band.ego_half_m * j as f64 / 20.0;
                        let q = [p[0] + y * n[0], p[1] + y * n[1]];
                        (q[0] - c[0]).abs() <= 0.5 * band.length_m
                            && (q[1] - c[1]).abs() <= 0.5 * band.width_m
                    });
                    station += 0.05;
                }
                hit
            })
            .unwrap();
        // Read at the route table's stations (1 m apart here): to half a
        // metre of its travel.
        assert!(
            (reading.arrives_s * 10.0 - soonest).abs() < 0.5,
            "{} vs {soonest}",
            reading.arrives_s * 10.0
        );
    }

    #[test]
    fn every_way_still_to_be_swept_is_read_until_the_rear_is_out() {
        let config = capped();
        let actor = car(80.0, -3.5, -10.0);
        // Short of the turn: the way, where the ego's rig is when its front
        // reaches it and when its rear is past it, as the yield reads it.
        let (stop, reading) = read_at(&[actor], 30.0, 2.0, None);
        assert_eq!(reading.ways.len(), 1);
        let way = reading.ways[0];
        let front = stop.stop_station_m + config.limits.ego_front_m();
        assert!((way.enter_m + config.limits.ego_front_m() - front).abs() < 1e-9);
        assert!(way.leave_m > way.enter_m + config.limits.ego_length_m);
        // Its front in the way: not stopped for, still read, the ego in it.
        let (stop, reading) = read_at(&[actor], 37.0, 2.0, None);
        assert!(!stop.active);
        assert_eq!(reading.ways.len(), 1);
        assert!(reading.ways[0].enter_m < 37.0 && reading.ways[0].leave_m > 37.0);
        // Its front out of the junction, its rear not: still read.
        let rear_in = RIGHT.exit_m - config.limits.ego_front_m() + 0.1;
        assert!(rear_in - config.limits.ego_rear_m() < RIGHT.exit_m);
        // A lane crossing where the turn ends, y = -11.9.
        let far = car(150.0, -11.9, -10.0);
        let (_, reading) = read_at(&[far], rear_in, 2.0, None);
        assert_eq!(reading.ways.len(), 1, "{reading:?}");
        assert!(reading.ways[0].leave_m > rear_in);
        // Its rear out: nothing. Nor for a car standing, nor gone by.
        let out = RIGHT.exit_m + config.limits.ego_rear_m() + 0.1;
        assert!(read_at(&[far], out, 2.0, None).1.ways.is_empty());
        let standing = car(80.0, -3.5, -0.1);
        assert!(read_at(&[standing], 30.0, 2.0, None).1.ways.is_empty());
        assert!(read_at(&[car(20.0, -3.5, -10.0)], 30.0, 2.0, None)
            .1
            .ways
            .is_empty());
    }

    #[test]
    fn not_once_in_its_way_nor_too_near_to_stop_short_of_it() {
        // Front past where its way enters the band: going on through.
        assert!(!read_at(&[car(80.0, -3.5, -10.0)], 37.0, 2.0, None).0.active);
        // At 8 m/s, 4 m short of it: cannot stop short, so goes on.
        assert!(!read_at(&[car(80.0, -3.5, -10.0)], 31.0, 8.0, None).0.active);
    }

    #[test]
    fn one_given_way_to_is_let_by_while_it_comes() {
        let (stop, _) = read_at(&[car(80.0, -3.5, -10.0)], 30.0, 2.0, None);
        // Slowed to 3 m/s far off: would no longer arrive first, still waited for.
        let (held, _) = read_at(&[car(150.0, -3.5, -3.0)], 31.0, 0.0, Some(&stop));
        assert!(held.active);
        // Gone past the turn: let go.
        assert!(
            !read_at(&[car(20.0, -3.5, -10.0)], 31.0, 0.0, Some(&stop))
                .0
                .active
        );
    }

    /// Straight to x = 30, a quarter circle left of radius 12, then north.
    fn left_turn() -> RouteTable {
        let r = 12.0;
        let mut xy: Vec<P2> = (0..30).map(|i| [i as f64, 0.0]).collect();
        for k in 0..19 {
            let a = k as f64 / 18.0 * std::f64::consts::FRAC_PI_2;
            xy.push([30.0 + r * a.sin(), r * (1.0 - a.cos())]);
        }
        xy.extend((1..60).map(|i| [30.0 + r, r + i as f64]));
        RouteTable::build(&xy, 1.0, 110.0, 0.0).unwrap()
    }

    const LEFT: HookTurn = HookTurn {
        entry_m: 30.0,
        exit_m: 52.0,
        side: 1.0,
    };

    fn sided(side: Option<&str>) -> StlDriverConfig {
        let mut config = capped();
        config.driving_side = side.map(str::to_string);
        config
    }

    /// `read_oncoming` at station 30 and 2 m/s, for `config`, the map saying
    /// `map_side`.
    fn read_turn(
        actors: &[Actor],
        lanes: &[Vec<Vec<P2>>],
        (table, turn): (RouteTable, HookTurn),
        config: &StlDriverConfig,
        map_side: Option<&str>,
    ) -> (TrafficLight, OncomingReading) {
        read_oncoming(
            actors,
            lanes,
            &origin(),
            &table,
            30.0,
            0.0,
            Some(turn),
            map_side,
            config,
            2.0,
            0.0,
            8.333,
            None,
        )
    }

    /// Whether [`read_turn`] stops.
    fn stops(
        actor: Actor,
        lanes: &[Vec<Vec<P2>>],
        turn: (RouteTable, HookTurn),
        side: Option<&str>,
        map_side: Option<&str>,
    ) -> bool {
        read_turn(&[actor], lanes, turn, &sided(side), map_side)
            .0
            .active
    }

    #[test]
    fn a_kerb_side_turn_reads_no_oncoming_way_that_joins_its_exit() {
        // #4413: keeping left, the ego turns left (north, onto x = 42). An
        // oncoming car on the lane right of the ego's comes round to its
        // right into that same exit: it turns across the ego's way and gives
        // way to it (art. 37), so it is not read, from the setting or the map.
        let car = car(80.0, -3.5, -10.0);
        let merging = vec![vec![
            [80.0, -3.5],
            [50.0, -3.5],
            [44.0, 0.0],
            [42.0, 6.0],
            [42.0, 80.0],
        ]];
        let lanes = [merging];
        let turn = || (left_turn(), LEFT);
        // Read whatever the side, it would be given way to: its way enters
        // the band where the two converge. (Keeping right, this car would be
        // on the wrong side of the road; the point is only that its way
        // reaches the band.)
        assert!(stops(car, &lanes, turn(), Some("right"), None));
        let (stop, reading) = read_turn(&[car], &lanes, turn(), &sided(Some("left")), None);
        assert!(!stop.active);
        assert_eq!(reading.yielding_to, 0);
        assert!(!stops(car, &lanes, turn(), None, Some("left")));
    }

    #[test]
    fn keeping_left_a_right_turn_still_gives_way_across_oncoming_traffic() {
        // The turn across: the map's side, or the setting's, says so.
        let car = car(80.0, -3.5, -10.0);
        let lanes = [straight_lane(&car)];
        for (side, map_side) in [
            (Some("left"), None),
            (None, Some("left")),
            (Some("left"), Some("right")),
        ] {
            let config = sided(side);
            let (stop, reading) =
                read_turn(&[car], &lanes, (right_turn(), RIGHT), &config, map_side);
            assert!(stop.active, "{side:?} {map_side:?}");
            assert_eq!(reading.yielding_to, 1);
        }
    }

    #[test]
    fn traffic_keeps_right_by_default_and_the_rule_mirrors() {
        // By default, and where the map says nothing, traffic keeps right: a
        // right turn is the kerb-side turn and reads no oncoming car, even
        // one whose way crosses it. The setting wins over the map.
        let across = car(80.0, -3.5, -10.0);
        let lanes = [straight_lane(&across)];
        let turn = || (right_turn(), RIGHT);
        assert!(!stops(across, &lanes, turn(), None, None));
        assert!(!stops(across, &lanes, turn(), Some("right"), None));
        assert!(!stops(across, &lanes, turn(), Some("right"), Some("left")));
        // And a left turn is across: the oncoming lane left of the ego's,
        // at y = 3.5, straight on, is given way to short of it.
        let mirrored = car(80.0, 3.5, -10.0);
        let lanes = [straight_lane(&mirrored)];
        for side in [None, Some("right")] {
            let config = sided(side);
            let (stop, reading) =
                read_turn(&[mirrored], &lanes, (left_turn(), LEFT), &config, None);
            assert!(stop.active);
            assert_eq!(reading.yielding_to, 1);
            let front = stop.stop_station_m + config.limits.ego_front_m();
            assert!(front > 30.0 && front < 39.4, "front {front}");
        }
        // Keeping left, that left turn is the kerb-side one.
        assert!(!stops(
            mirrored,
            &lanes,
            (left_turn(), LEFT),
            Some("left"),
            None
        ));
    }
}
