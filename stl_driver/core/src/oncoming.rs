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

/// What [`read_oncoming`] found, for the debug scalars: the road users it
/// yields to, and when the first of them reaches the ego's way, s.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OncomingReading {
    pub yielding_to: usize,
    pub arrives_s: f64,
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
/// before the ego's rear could be past where that
/// way leaves the band, driving on from its speed at `limits.pace_accel_mps2`
/// up to the speed the turn's cap is held at, or the target speed (as
/// [`crate::hook::read_hook`]). It is taken to drive its way at the speed it
/// has now.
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
    if front >= turn.exit_m || table.len() < 2 {
        return inactive;
    }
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
            let Some(((in_m, ahead_m), out_m)) =
                lane_crossing(table, &rig, band, turn.entry_m.max(front), turn.exit_m)
            else {
                continue;
            };
            // Already in its way, or too near to stop short of it: go on through.
            if in_m <= front || (!held && in_m - station0_m < room) {
                continue;
            }
            let arrives_s = ahead_m / speed;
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
        return inactive;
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

/// Where a road user going along `way` (a polyline in the rig frame, from
/// where it is) crosses the ego's `band`, between stations `from_m` and
/// `to_m`, the band as wide at each point as the way runs there: the station it enters it at and how far along its way
/// it goes to get there, and the station it leaves it at; `None` when it does
/// not. Read station by station, where the route's normal there meets the
/// way (the nearest such point along the way within the band); from `from_m`
/// when it is in the band there already.
pub(crate) fn lane_crossing(
    table: &RouteTable,
    way: &[P2],
    band: Band,
    from_m: f64,
    to_m: f64,
) -> Option<((f64, f64), f64)> {
    if way.len() < 2 {
        return None;
    }
    let mut arc = Vec::with_capacity(way.len());
    arc.push(0.0);
    for pair in way.windows(2) {
        let last = *arc.last().unwrap_or(&0.0);
        arc.push(last + (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]));
    }
    let first = (from_m / table.ds).ceil().max(0.0) as usize;
    let last = ((to_m / table.ds).floor().max(0.0) as usize).min(table.len() - 1);
    let mut entered: Option<(f64, f64)> = None;
    let mut left = None;
    for i in first..=last {
        let station = i as f64 * table.ds;
        let (p, t, _) = table.lookup(station);
        let n = [-t[1], t[0]];
        // The nearest point along the way on the route's normal at `p`, in the band.
        let mut ahead: Option<f64> = None;
        for (k, pair) in way.windows(2).enumerate() {
            let (a, b) = (pair[0], pair[1]);
            let fa = (a[0] - p[0]) * t[0] + (a[1] - p[1]) * t[1];
            let fb = (b[0] - p[0]) * t[0] + (b[1] - p[1]) * t[1];
            if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) || fa == fb {
                continue;
            }
            let u = fa / (fa - fb);
            let q = [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])];
            let across = (q[0] - p[0]) * n[0] + (q[1] - p[1]) * n[1];
            let length = arc[k + 1] - arc[k];
            let heading = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
            if band.holds(across, heading, t) {
                let along = arc[k] + u * (arc[k + 1] - arc[k]);
                if ahead.is_none_or(|m| along < m) {
                    ahead = Some(along);
                }
            }
        }
        match (ahead, entered) {
            (Some(along), None) => entered = Some((station, along)),
            (Some(_), Some(_)) | (None, None) => {}
            (None, Some(_)) => {
                left = Some(station);
                break;
            }
        }
    }
    entered.map(|e| (e, left.unwrap_or(to_m)))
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
        let (stop, reading) = read_at(&[car(80.0, -3.5, -10.0)], 26.0, 2.0, None);
        assert!(stop.active);
        assert_eq!(reading.yielding_to, 1);
        let config = capped();
        let front = stop.stop_station_m + config.limits.ego_front_m();
        assert!(front > 30.0 && front < 39.4, "front {front}");
    }

    #[test]
    fn not_one_going_the_same_way_nor_far_off_nor_a_cyclist() {
        assert!(!read_at(&[car(80.0, -3.5, 10.0)], 26.0, 2.0, None).0.active);
        assert!(
            !read_at(&[car(400.0, -3.5, -10.0)], 26.0, 2.0, None)
                .0
                .active
        );
        let mut walker = car(80.0, -3.5, -5.0);
        walker.pedestrian = true;
        assert!(!read_at(&[walker], 26.0, 2.0, None).0.active);
        // A two-wheeler is given way to, as fast as the car.
        let mut rider = car(80.0, -3.5, -10.0);
        (rider.pedestrian, rider.two_wheeler) = (true, true);
        assert!(read_at(&[rider], 26.0, 2.0, None).0.active);
    }

    #[test]
    fn its_way_is_its_lanes_not_a_straight_line() {
        // Heading along -x at y = 6, left of the turn: a straight line from its
        // velocity never meets the ego's way. Its lane bends right onto
        // y = -3.5 before the junction, across the ego's turn.
        let truck = car(80.0, 6.0, -10.0);
        let bending = vec![vec![[80.0, 6.0], [50.0, 6.0], [40.0, -3.5], [0.0, -3.5]]];
        let (stop, reading) = read_along(&[truck], &[bending], 26.0, 2.0, None);
        assert!(stop.active);
        assert_eq!(reading.yielding_to, 1);
        let straight = straight_lane(&truck);
        assert!(!read_along(&[truck], &[straight], 26.0, 2.0, None).0.active);
        // No lane, no way to read: not yielded to.
        assert!(!read_along(&[truck], &[vec![]], 26.0, 2.0, None).0.active);
    }

    #[test]
    fn the_front_stops_where_the_route_meets_its_band() {
        let config = capped();
        let actor = car(80.0, -3.5, -10.0);
        let (stop, _) = read_at(&[actor], 26.0, 2.0, None);
        let band = Band::of(&actor, 0.0, config.limits.ego_width_m);
        let ((in_m, _), _) = lane_crossing(
            &right_turn(),
            &straight_lane(&actor)[0],
            band,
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

    /// Whether two boxes, each its centre, its heading (a unit vector) and
    /// its length and width, overlap: separated along none of their sides'
    /// normals.
    fn overlap(a: (P2, P2, [f64; 2]), b: (P2, P2, [f64; 2])) -> bool {
        let corners = |(c, h, [l, w]): (P2, P2, [f64; 2])| {
            let n = [-h[1], h[0]];
            [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)].map(|(i, j)| {
                [
                    c[0] + 0.5 * (i * l * h[0] + j * w * n[0]),
                    c[1] + 0.5 * (i * l * h[1] + j * w * n[1]),
                ]
            })
        };
        let (ca, cb) = (corners(a), corners(b));
        [a.1, [-a.1[1], a.1[0]], b.1, [-b.1[1], b.1[0]]]
            .iter()
            .all(|axis| {
                let span = |box_: &[P2; 4]| {
                    box_.iter()
                        .map(|q| q[0] * axis[0] + q[1] * axis[1])
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                            (lo.min(v), hi.max(v))
                        })
                };
                let ((a_lo, a_hi), (b_lo, b_hi)) = (span(&ca), span(&cb));
                a_hi > b_lo && b_hi > a_lo
            })
    }

    /// The ego's box standing with its front at `front_m` along the route,
    /// laid along the route where its front is, as the band reads it.
    fn ego_box(table: &RouteTable, front_m: f64, config: &StlDriverConfig) -> (P2, P2, [f64; 2]) {
        let limits = &config.limits;
        let (p, t, _) = table.lookup(front_m);
        let half = 0.5 * limits.ego_length_m;
        (
            [p[0] - half * t[0], p[1] - half * t[1]],
            t,
            [limits.ego_length_m, limits.ego_width_m],
        )
    }

    /// Whether `actor`, driven along its straight lane from where it is,
    /// ever overlaps the ego standing with its front at `front_m`.
    fn runs_into(actor: &Actor, front_m: f64) -> bool {
        let table = right_turn();
        let ego = ego_box(&table, front_m, &capped());
        let [x, y, _] = actor.pose.position;
        let heading = [actor.velocity_mps[0].signum(), 0.0];
        (0..4000).any(|i| {
            let c = [x + heading[0] * i as f64 * 0.02, y];
            overlap(ego, (c, heading, actor.size_m))
        })
    }

    #[test]
    fn a_long_truck_skewed_to_the_route_is_yielded_to_where_its_body_reaches() {
        // An 8 m truck on the oncoming lane: where the ego would stop, the
        // turn runs some 25 degrees off it, and the truck's length reaches
        // about 1.7 m across the route where its width alone reaches 1.1 m.
        let config = capped();
        let mut truck = car(80.0, -3.5, -10.0);
        truck.size_m = [8.2, 2.5];
        let (stop, reading) = read_at(&[truck], 26.0, 2.0, None);
        assert!(stop.active);
        assert_eq!(reading.yielding_to, 1);
        let front = stop.stop_station_m + config.limits.ego_front_m();
        // Its width alone: the band before, as with its heading unknown.
        let width_only = Band {
            any_heading: true,
            ..Band::of(&truck, 0.0, config.limits.ego_width_m)
        };
        let ((before, _), _) = lane_crossing(
            &right_turn(),
            &straight_lane(&truck)[0],
            width_only,
            RIGHT.entry_m,
            RIGHT.exit_m,
        )
        .unwrap();
        assert!(front < before - 0.5, "front {front}, before {before}");
        // Stopped where its width alone reads clear, the ego stands in the
        // truck's way; where its body reaches, it does not.
        assert!(runs_into(&truck, before));
        assert!(!runs_into(&truck, front), "front {front}");
    }

    #[test]
    fn a_road_user_whose_way_runs_along_the_route_reads_its_width_alone() {
        // Along the route, or straight against it, a body covers its width
        // across it, however long it is.
        let mut truck = car(80.0, -3.5, -10.0);
        truck.size_m = [12.0, 2.5];
        let band = Band::of(&truck, 0.0, 2.0);
        for u in [[1.0, 0.0], [-1.0, 0.0]] {
            assert!((band.half_m(u, [1.0, 0.0]) - 0.5 * (2.0 + 2.5)).abs() < 1e-12);
        }
        // Square across it, its length.
        assert!((band.half_m([0.0, 1.0], [1.0, 0.0]) - 0.5 * (2.0 + 12.0)).abs() < 1e-12);
        // Its heading unknown, its size the square that covers it at any
        // heading: that square's side, at any angle.
        let square = Band {
            any_heading: true,
            length_m: 12.0,
            width_m: 12.0,
            ..band
        };
        assert!((square.half_m([0.6, 0.8], [1.0, 0.0]) - 0.5 * (2.0 + 12.0)).abs() < 1e-12);
        // A way beside a straight route reads the same band as before.
        let straight = RouteTable::build(
            &(0..120).map(|i| [i as f64, 0.0]).collect::<Vec<_>>(),
            1.0,
            119.0,
            0.0,
        )
        .unwrap();
        let beside = |y: f64| lane_crossing(&straight, &[[80.0, y], [0.0, y]], band, 10.0, 60.0);
        assert!(beside(-2.25).is_some());
        assert!(beside(-2.26).is_none());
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
        let (stop, _) = read_at(&[car(80.0, -3.5, -10.0)], 26.0, 2.0, None);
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

    /// `read_oncoming` at station 26 (4 m short of the junction) and 2 m/s, for `config`, the map saying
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
            26.0,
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
