//! Yielding to a road user coming up from behind on the side the ego turns
//! to (`yield_at_crosswalk`'s stop, for a hook): a pedestrian or two-wheeler
//! going straight on beside the ego, on the side of a turn it is about to
//! make through a junction, is given way to. A vehicle turning left (right,
//! on the right) must not cut across one going straight on from behind on
//! that side (Japan's Road Traffic Act, arts. 34 and 37; the Vienna
//! Convention's art. 16): the ego stops short of where its turn crosses the
//! road user's way until the road user is clear ahead of its front. See
//! `docs/RULES.md`, `yield_at_crosswalk`.
//!
//! Without it the plan, which keeps clear of such a road user only once it
//! is beside the turning ego or ahead of it (`rollout::Followers`), could
//! keep it behind by speeding up through the turn, over the turn's speed
//! cap.
use crate::config::StlDriverConfig;
use crate::frenet::{RouteTable, P2};
use crate::geometry::Pose;
use crate::perception::{stop_short_of, Actor, TrafficLight};

/// A turn through the junction ahead, as [`read_hook`] reads it: where the
/// junction starts and ends, stations of the route table, and the side it
/// turns to, +1 left and -1 right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HookTurn {
    pub entry_m: f64,
    pub exit_m: f64,
    pub side: f64,
}

/// The band the ego's body sweeps along its route, as a road user crossing
/// it reads it: where the ego drives, `offset_m` off the route (left
/// positive), out to half the ego's width either side -- at each station,
/// the stretch across the route there that the ego's body covers -- and the
/// road user's body, `length_m` long and `width_m` wide, as it goes along
/// its way.
///
/// The road user's body is its box, centred on its way and headed along it,
/// swept along the way ([`Band::crossing`]): not its centre with its width
/// about it. On a bend the box's corners leave the strip its width sweeps
/// about the way -- the outer front corner runs on along the tangent while
/// the way turns off it -- and a truck on an oncoming lane that curved off
/// towards the ego's flank reached the ego standing where its centre, with
/// half its width, read clear. On a straight way at an angle to the route
/// the box sweeps its width's strip, `W / cos θ` across the route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Band {
    pub offset_m: f64,
    pub ego_half_m: f64,
    pub length_m: f64,
    pub width_m: f64,
}

impl Band {
    /// The band `actor` reads, the ego driving `offset_m` off the route. An
    /// actor whose heading is unknown is the square its size is, which
    /// covers it at any heading.
    pub(crate) fn of(actor: &Actor, offset_m: f64, ego_width_m: f64) -> Self {
        Band {
            offset_m,
            ego_half_m: 0.5 * ego_width_m,
            length_m: actor.size_m[0],
            width_m: actor.size_m[1],
        }
    }

    /// Where a road user going along `way` (a polyline from where it is,
    /// its body's centre on it and headed along it) first reaches the
    /// stretch across the route the ego's body covers at `station_m`: how
    /// far along its way its centre is then, m; `None` when its body never
    /// does.
    ///
    /// Along each straight run of the way the box sweeps the run's length;
    /// where that sweep meets the stretch is read exactly, in the box's own
    /// axes: the stretch's points within half the box's width of the run,
    /// and how far along the run the box then reaches them.
    pub(crate) fn reaches(&self, table: &RouteTable, way: &[P2], station_m: f64) -> Option<f64> {
        let (p, t, _) = table.lookup(station_m);
        let n = [-t[1], t[0]];
        let near = self.offset_m - self.ego_half_m;
        let far = self.offset_m + self.ego_half_m;
        let ends = [
            [p[0] + near * n[0], p[1] + near * n[1]],
            [p[0] + far * n[0], p[1] + far * n[1]],
        ];
        let (half_l, half_w) = (0.5 * self.length_m, 0.5 * self.width_m);
        let mut arc = 0.0;
        let mut first: Option<f64> = None;
        for pair in way.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let run = (b[0] - a[0]).hypot(b[1] - a[1]);
            if run > 0.0 {
                let e = [(b[0] - a[0]) / run, (b[1] - a[1]) / run];
                let f = [-e[1], e[0]];
                // The stretch's ends in the box's axes, the box centred at `a`.
                let along = ends.map(|q| (q[0] - a[0]) * e[0] + (q[1] - a[1]) * e[1]);
                let aside = ends.map(|q| (q[0] - a[0]) * f[0] + (q[1] - a[1]) * f[1]);
                // The part of the stretch (0 at its near end, 1 at its far
                // one) within half the box's width of the run's line.
                let span = within(aside[0], aside[1], half_w);
                if let Some((lo, hi)) = span {
                    let at = |k: f64| along[0] + k * (along[1] - along[0]);
                    let (min, max) = (at(lo).min(at(hi)), at(lo).max(at(hi)));
                    // The box, moved `shift` along the run, covers
                    // `shift - L/2 ..= shift + L/2` of it.
                    if min - half_l <= run && max + half_l >= 0.0 {
                        let shift = (min - half_l).max(0.0);
                        let m = arc + shift;
                        if first.is_none_or(|x| m < x) {
                            first = Some(m);
                        }
                    }
                }
            }
            arc += run;
        }
        first
    }

    /// Where a road user going along `way` crosses the band between
    /// stations `from_m` and `to_m`: the station its body enters it at and
    /// how far along its way its centre is then, and the station it leaves
    /// it at; `None` when it does not. Read station by station; the station
    /// it enters at is then found between the last one it had not reached
    /// and the first it has, to the precision of the numbers (halving the
    /// stretch until it halves no further); from `from_m` when it is in the
    /// band there already.
    pub(crate) fn crossing(
        &self,
        table: &RouteTable,
        way: &[P2],
        from_m: f64,
        to_m: f64,
    ) -> Option<((f64, f64), f64)> {
        if way.len() < 2 || table.len() < 2 {
            return None;
        }
        let first = (from_m / table.ds).ceil().max(0.0) as usize;
        let last = ((to_m / table.ds).floor().max(0.0) as usize).min(table.len() - 1);
        let mut clear: Option<f64> = None;
        let mut entered: Option<(f64, f64)> = None;
        let mut left = None;
        for i in first..=last {
            let station = i as f64 * table.ds;
            match (self.reaches(table, way, station), entered) {
                (Some(ahead), None) => {
                    entered = Some(self.entry(table, way, clear, from_m, (station, ahead)));
                }
                (Some(_), Some(_)) => {}
                (None, None) => clear = Some(station),
                (None, Some(_)) => {
                    left = Some(station);
                    break;
                }
            }
        }
        entered.map(|e| (e, left.unwrap_or(to_m)))
    }

    /// Where between `clear` (the last station read that the road user does
    /// not reach, or none) -- else `from_m` -- and `reached` it first reaches
    /// the band, and how far along its way it is then.
    fn entry(
        &self,
        table: &RouteTable,
        way: &[P2],
        clear: Option<f64>,
        from_m: f64,
        reached: (f64, f64),
    ) -> (f64, f64) {
        let mut lo = match clear {
            Some(station) => station,
            None if from_m < reached.0 => match self.reaches(table, way, from_m) {
                Some(ahead) => return (from_m, ahead),
                None => from_m,
            },
            None => return reached,
        };
        let mut hi = reached;
        loop {
            let mid = 0.5 * (lo + hi.0);
            if mid <= lo || mid >= hi.0 {
                return hi;
            }
            match self.reaches(table, way, mid) {
                Some(ahead) => hi = (mid, ahead),
                None => lo = mid,
            }
        }
    }
}

/// The part `lo..=hi` of `0..=1` over which `y0 + k (y1 - y0)` is within
/// `half` of 0, if any.
fn within(y0: f64, y1: f64, half: f64) -> Option<(f64, f64)> {
    let dy = y1 - y0;
    if dy == 0.0 {
        return (y0.abs() <= half).then_some((0.0, 1.0));
    }
    let (ka, kb) = ((-half - y0) / dy, (half - y0) / dy);
    let (lo, hi) = (ka.min(kb).max(0.0), ka.max(kb).min(1.0));
    (lo <= hi).then_some((lo, hi))
}

/// What [`read_hook`] found, for the debug scalars: the road users it
/// yields to, and when the first of them reaches the ego's way, s.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HookReading {
    pub yielding_to: usize,
    pub arrives_s: f64,
}

/// Where to stop for road users coming up from behind on the side of the
/// turn ahead (`read_hook`), as a crosswalk's stop: the station and gate
/// `yield_at_crosswalk` reads.
///
/// A road user is yielded to when it is a pedestrian, a cyclist or a
/// motorcyclist ([`Actor::pedestrian`], [`Actor::two_wheeler`]) on the turn's side of the route, not yet clear
/// ahead of the ego's front ([`crate::config::Limits::clear_ahead_m`]),
/// moving on along the route, and its way crosses the ego's: going straight
/// on as it goes now, it enters the band the ego's body sweeps through the
/// junction (where it drives, at its offset off the route `offset0_m`, out
/// to half the ego's width and half of what the road user's body covers
/// across the route either side, [`Band`]) -- or is in it already -- before
/// the ego's rear could be past where it leaves it, driving on from its speed at
/// `limits.pace_accel_mps2` up to the speed the turn's cap
/// (`turning.speed_mps`) is held at, or the target speed.
///
/// Once it stops for road users (`previous`), it keeps stopping for every
/// one still coming up on that side, moving on along the route (faster than
/// `crosswalk.walking_mps`; slower, it stands), whose way
/// still crosses its own, until it is clear ahead -- whenever it would now
/// reach the ego's way: a road user that slows as the ego stops for it is
/// let by, not cut off. One that stands is no longer waited for.
///
/// The ego stops with its front short of the junction's entry while it has
/// not reached it, else short of where the road user's way enters the band,
/// placed as a red light's stop is ([`stop_short_of`]); too near to stop
/// short of that (`limits.stop_room_m` from this state), it stops as soon
/// as it can -- the road user is still behind it, and is let by -- rather
/// than keep ahead of it.
#[allow(clippy::too_many_arguments)]
pub fn read_hook(
    actors: &[Actor],
    anchor: &Pose,
    table: &RouteTable,
    station0_m: f64,
    offset0_m: f64,
    turn: Option<HookTurn>,
    config: &StlDriverConfig,
    speed_mps: f64,
    accel_mps2: f64,
    target_speed_mps: f64,
    previous: Option<&TrafficLight>,
) -> (TrafficLight, HookReading) {
    let inactive = (TrafficLight::inactive(), HookReading::default());
    let Some(turn) = turn else {
        return inactive;
    };
    let limits = &config.limits;
    let front = station0_m + limits.ego_front_m();
    if front >= turn.exit_m || table.len() < 2 {
        return inactive;
    }
    let (offsets, radius) = config.ego_footprint();
    let clear_ahead = station0_m + limits.clear_ahead_m(&offsets, radius);
    // The speed a hard zone is held at (`rollout::SpeedZone::limit`): the
    // soonest the ego goes through the turn.
    let through_mps = config.turning.speed_mps.map_or(target_speed_mps, |cap| {
        (cap - limits.speed_tolerance_mps)
            .max(0.5 * cap)
            .min(target_speed_mps)
    });
    let held = previous.is_some_and(|p| p.active);
    let to_rig = anchor.inverse();
    let mut line: Option<(f64, P2)> = None;
    let mut reading = HookReading {
        yielding_to: 0,
        arrives_s: f64::INFINITY,
    };
    for actor in actors.iter().filter(|a| a.pedestrian || a.two_wheeler) {
        let c = to_rig.transform_point(actor.pose.position);
        let v = to_rig.rotate(actor.velocity_mps);
        let (c, v) = ([c[0], c[1]], [v[0], v[1]]);
        let speed = v[0].hypot(v[1]);
        let (s, d) = table.project(c);
        let reach = 0.5 * actor.size_m[0].hypot(actor.size_m[1]);
        if turn.side * d <= 0.0 || s - reach >= clear_ahead || speed <= 0.0 {
            continue;
        }
        let along = {
            let (_, t, _) = table.lookup(s);
            v[0] * t[0] + v[1] * t[1]
        };
        // Slower along the route than a pedestrian walks, it stands
        // (`crosswalk.walking_mps`).
        if along <= config.crosswalk.walking_mps {
            continue;
        }
        // Where its way crosses the ego's: the band the ego's body sweeps,
        // out to its half width and half of what the road user's covers
        // across the route, on either side.
        let band = Band::of(actor, offset0_m, limits.ego_width_m);
        let Some(((in_m, ahead_m), out_m)) =
            crossing(table, c, v, band, turn.entry_m.max(front), turn.exit_m)
        else {
            continue;
        };
        let arrives_s = ahead_m / speed;
        let past_m = out_m + limits.ego_rear_m() - station0_m;
        // Once given way to, a road user is let by: a road user slowing as
        // the ego stops for it is not then cut off.
        let first =
            arrives_s <= time_to_cover(past_m, speed_mps, through_mps, limits.pace_accel_mps2);
        if !(first || held) {
            continue;
        }
        reading.yielding_to += 1;
        reading.arrives_s = reading.arrives_s.min(arrives_s);
        let at = if front < turn.entry_m {
            turn.entry_m
        } else {
            in_m
        };
        if line.is_none_or(|(m, _)| at < m) {
            line = Some((at, table.lookup(at).0));
        }
    }
    let Some((at, xy)) = line else {
        return inactive;
    };
    // Too near to stop short of it, the ego stops as soon as it can: the
    // road user is still behind, and is let by.
    let distance =
        (at - station0_m).max(limits.ego_front_m() + limits.stop_room_m(speed_mps, accel_mps2));
    let local = anchor.transform_point([xy[0], xy[1], 0.0]);
    let stop = stop_short_of(
        distance,
        Some([local[0], local[1]]),
        station0_m,
        limits,
        speed_mps,
        accel_mps2,
        previous,
    );
    (stop, reading)
}

/// Where a road user at `c` going straight on at `v` crosses the ego's
/// `band`, between stations `from_m` and `to_m`: [`Band::crossing`] along
/// the straight way from where it is, out to where its body could no longer
/// reach any station read.
pub(crate) fn crossing(
    table: &RouteTable,
    c: P2,
    v: P2,
    band: Band,
    from_m: f64,
    to_m: f64,
) -> Option<((f64, f64), f64)> {
    let speed = v[0].hypot(v[1]);
    let u = [v[0] / speed, v[1] / speed];
    if table.len() < 2 {
        return None;
    }
    // Past the farthest the band's stretches are from it, and its body's
    // half diagonal, its body reaches none of them.
    let first = (from_m / table.ds).ceil().max(0.0) as usize;
    let last = ((to_m / table.ds).floor().max(0.0) as usize).min(table.len() - 1);
    let body = 0.5 * band.length_m.hypot(band.width_m);
    let across = band.offset_m.abs() + band.ego_half_m;
    let reach = (first..=last)
        .map(|i| {
            let (p, _, _) = table.lookup(i as f64 * table.ds);
            (p[0] - c[0]).hypot(p[1] - c[1]) + across + body
        })
        .fold(0.0, f64::max);
    let way = [c, [c[0] + reach * u[0], c[1] + reach * u[1]]];
    band.crossing(table, &way, from_m, to_m)
}

/// How long the ego takes to cover `distance_m` from `speed_mps`, speeding
/// up at `accel_mps2` to `top_mps` -- or at `top_mps` from the start when it
/// is going faster: the soonest it could be there, s.
pub(crate) fn time_to_cover(distance_m: f64, speed_mps: f64, top_mps: f64, accel_mps2: f64) -> f64 {
    if distance_m <= 0.0 {
        return 0.0;
    }
    let v0 = speed_mps.max(0.0);
    if v0 >= top_mps || accel_mps2 <= 0.0 {
        return if v0 >= top_mps {
            distance_m / top_mps
        } else if v0 > 0.0 {
            distance_m / v0
        } else {
            f64::INFINITY
        };
    }
    let ramp_s = (top_mps - v0) / accel_mps2;
    let ramp_m = v0 * ramp_s + 0.5 * accel_mps2 * ramp_s * ramp_s;
    if distance_m <= ramp_m {
        (-v0 + (v0 * v0 + 2.0 * accel_mps2 * distance_m).sqrt()) / accel_mps2
    } else {
        ramp_s + (distance_m - ramp_m) / top_mps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight() -> RouteTable {
        let xy: Vec<P2> = (0..120).map(|i| [i as f64, 0.0]).collect();
        RouteTable::build(&xy, 1.0, 119.0, 0.0).unwrap()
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

    fn cyclist(x: f64, y: f64, speed: f64) -> Actor {
        Actor {
            pose: Pose {
                position: [x, y, 0.0],
                quat_xyzw: [0.0, 0.0, 0.0, 1.0],
            },
            velocity_mps: [speed, 0.0, 0.0],
            size_m: [1.8, 0.6],
            heading_unknown: false,
            pedestrian: true,
            two_wheeler: false,
            static_object: false,
        }
    }

    fn capped() -> StlDriverConfig {
        let mut config = StlDriverConfig::default();
        config.turning.speed_mps = Some(2.778);
        config
    }

    fn origin() -> Pose {
        Pose {
            position: [0.0; 3],
            quat_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }

    const LEFT: HookTurn = HookTurn {
        entry_m: 30.0,
        exit_m: 52.0,
        side: 1.0,
    };

    fn read(actors: &[Actor], table: &RouteTable, speed: f64) -> (TrafficLight, HookReading) {
        read_hook(
            actors,
            &origin(),
            table,
            12.0,
            0.0,
            Some(LEFT),
            &capped(),
            speed,
            0.0,
            8.333,
            None,
        )
    }

    #[test]
    fn a_cyclist_closing_from_behind_on_the_turn_side_is_yielded_to_at_the_entry() {
        let table = left_turn();
        let (stop, reading) = read(&[cyclist(4.0, 2.4, 5.0)], &table, 5.0);
        assert!(stop.active);
        assert_eq!(reading.yielding_to, 1);
        // Front short of the junction's entry.
        let config = capped();
        assert!(stop.stop_station_m + config.limits.ego_front_m() <= 30.0 + 1e-9);
    }

    #[test]
    fn not_one_on_the_other_side_nor_one_going_the_other_way_nor_far_behind() {
        let table = left_turn();
        assert!(!read(&[cyclist(4.0, -2.4, 5.0)], &table, 5.0).0.active);
        assert!(!read(&[cyclist(4.0, 2.4, -5.0)], &table, 5.0).0.active);
        assert!(!read(&[cyclist(-80.0, 2.4, 5.0)], &table, 5.0).0.active);
        // Nor one clear ahead of the ego's front.
        assert!(!read(&[cyclist(25.0, 2.4, 5.0)], &table, 5.0).0.active);
    }

    #[test]
    fn not_without_a_turn_and_as_soon_as_it_can_when_too_near() {
        let table = straight();
        let none = read_hook(
            &[cyclist(4.0, 2.4, 5.0)],
            &origin(),
            &table,
            12.0,
            0.0,
            None,
            &capped(),
            5.0,
            0.0,
            8.333,
            None,
        );
        assert!(!none.0.active);
        // 1 m short of the entry at 5 m/s: too late to stop before it, it
        // stops as soon as it can.
        let table = left_turn();
        let late = read_hook(
            &[cyclist(4.0, 2.4, 5.0)],
            &origin(),
            &table,
            25.25,
            0.0,
            Some(LEFT),
            &capped(),
            5.0,
            0.0,
            8.333,
            None,
        );
        assert!(late.0.active);
        let limits = &capped().limits;
        let soonest = 25.25 + limits.stop_room_m(5.0, 0.0);
        assert!((late.0.stop_station_m - soonest).abs() < 1e-9);
    }

    #[test]
    fn one_given_way_to_is_let_by_even_slowing_until_it_stands() {
        let table = left_turn();
        // Far behind and slow: not yet reaching the ego's way first.
        let slow = cyclist(-10.0, 2.4, 1.5);
        assert!(!read(&[slow], &table, 0.0).0.active);
        // But once stopped for, it is let by...
        let (stopping, _) = read(&[cyclist(4.0, 2.4, 5.0)], &table, 5.0);
        let held = |actor: Actor| {
            read_hook(
                &[actor],
                &origin(),
                &table,
                12.0,
                0.0,
                Some(LEFT),
                &capped(),
                0.0,
                0.0,
                8.333,
                Some(&stopping),
            )
            .0
            .active
        };
        assert!(held(slow));
        // ...until it stands.
        assert!(!held(cyclist(-10.0, 2.4, 0.2)));
    }

    #[test]
    fn the_time_to_cover_a_distance_speeds_up_to_the_top_speed() {
        assert!((time_to_cover(10.0, 2.0, 2.0, 1.0) - 5.0).abs() < 1e-12);
        // 0 to 2 m/s in 2 s over 2 m, then 8 m at 2 m/s.
        assert!((time_to_cover(10.0, 0.0, 2.0, 1.0) - 6.0).abs() < 1e-12);
        assert!((time_to_cover(10.0, 5.0, 2.0, 1.0) - 5.0).abs() < 1e-12);
        assert_eq!(time_to_cover(0.0, 0.0, 2.0, 1.0), 0.0);
    }
}
