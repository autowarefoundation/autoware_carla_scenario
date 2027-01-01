//! Yielding at a crosswalk (`yield_at_crosswalk`): a pedestrian on a
//! crosswalk the route crosses ahead, or at either of its ends waiting to
//! step onto it, is given way to. The vehicle stops with its front before
//! the crosswalk's near edge, as at a red light, and goes on once no
//! pedestrian is at the crosswalk any more -- not only off the ego's own
//! lane: off the crosswalk. See `docs/RULES.md`, `yield_at_crosswalk`.
//!
//! Where the crosswalks are is the policy's to read off the map set's
//! Lanelet2 map; where the pedestrians are is the runtime's actors, those
//! it marks as pedestrians.

use serde::{Deserialize, Serialize};

use crate::config::{py_float, StlDriverConfig};
use crate::frenet::{dist, RouteTable, P2};
use crate::perception::{stop_short_of, Actor, TrafficLight};
use crate::turning::JunctionSpan;
use crate::Error;

/// The longest gap between two steps the tracking of pedestrians that have
/// left a crosswalk bridges, s: a longer one is read as this long.
pub(crate) const MAX_TRACK_INTERVAL_S: f64 = 1.0;
/// How far a pedestrian is taken to have moved, at most, between two steps
/// of `MAX_TRACK_INTERVAL_S` or less: a brisk walk, m/s.
const TRACK_SPEED_MPS: f64 = 2.5;
/// And how far, m, whatever the interval: the noise of a measured position.
pub(crate) const TRACK_SLOP_M: f64 = 0.5;

/// The settings of yielding at a crosswalk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Crosswalk {
    /// How far beyond either end of the crosswalk, m, a pedestrian still
    /// counts as at it: waiting at the kerb to cross, unless walking away.
    #[serde(with = "crate::jsonf::num")]
    pub kerb_zone_m: f64,
    /// The speed, m/s, a pedestrian beyond an end walks away from the
    /// crosswalk at, at least, to no longer count as at it; slower, it
    /// stands.
    #[serde(with = "crate::jsonf::num")]
    pub walking_mps: f64,
    /// How long, s, the ego stands at the crosswalk for pedestrians that
    /// only stand beyond its ends before it takes them for not crossing and
    /// goes on: one that steps onto the crosswalk is given way to again.
    #[serde(with = "crate::jsonf::num")]
    pub kerb_patience_s: f64,
    /// The speed at or under which the ego stands, m/s.
    #[serde(with = "crate::jsonf::num")]
    pub standstill_mps: f64,
    /// How far short of where it stops for the crosswalk a standstill
    /// still counts as at it, m: further back -- queueing behind a vehicle
    /// -- `kerb_patience_s` does not run.
    #[serde(with = "crate::jsonf::num")]
    pub at_stop_m: f64,
    /// Whether the ego, going on a green arrow, gives way to pedestrians
    /// only waiting beyond the ends of the crosswalks it crosses in that
    /// junction: `yield` (the default) does, as at any crosswalk; `proceed`
    /// goes on, the arrow's phase holding them at a red. Those on the
    /// crosswalk are given way to either way.
    pub waiting_on_green_arrow: WaitingOnGreenArrow,
}

/// What the ego does, going on a green arrow, for pedestrians only waiting
/// at a crosswalk it crosses (`Crosswalk::waiting_on_green_arrow`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WaitingOnGreenArrow {
    /// Gives way to them, as at any crosswalk.
    #[default]
    Yield,
    /// Goes on: the phase that lights the arrow holds them at a red.
    Proceed,
}

impl Default for Crosswalk {
    fn default() -> Self {
        Crosswalk {
            kerb_zone_m: 2.0,
            walking_mps: 0.3,
            kerb_patience_s: 5.0,
            standstill_mps: 0.1,
            at_stop_m: 2.0,
            waiting_on_green_arrow: WaitingOnGreenArrow::Yield,
        }
    }
}

impl Crosswalk {
    pub fn validate(&self) -> Result<(), Error> {
        for (name, value, positive) in [
            ("kerb_zone_m", self.kerb_zone_m, false),
            ("walking_mps", self.walking_mps, true),
            ("kerb_patience_s", self.kerb_patience_s, false),
            ("standstill_mps", self.standstill_mps, true),
            ("at_stop_m", self.at_stop_m, false),
        ] {
            let bad = !value.is_finite() || value < 0.0 || (positive && value == 0.0);
            if bad {
                let must = if positive {
                    "positive"
                } else {
                    "finite and not negative"
                };
                return Err(Error::new(format!(
                    "{name} must be {must}, got {}",
                    py_float(value)
                )));
            }
        }
        Ok(())
    }
}

/// A crosswalk the route crosses, as the policy reads it off the map: how
/// far along the published route, from its first point, the ego's front,
/// across its width, first touches it (its near edge: before the route
/// itself enters it when crossed askew), where the route enters it, and
/// the crosswalk itself, in the local frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrosswalkObservation {
    /// The crosswalk's id on the map, which tells it from the others.
    pub id: i64,
    pub route_m: f64,
    pub position: P2,
    /// Its outline, a polygon.
    pub outline: Vec<P2>,
    /// Its outline's two ends, where a pedestrian steps onto it from the
    /// pavement: each a segment across it.
    pub ends: [[P2; 2]; 2],
    /// Where the road's edges cross it, as segments across it like `ends`,
    /// when the policy can tell: a crosswalk drawn onto the pavement is on
    /// the road only between them. `None` reads as `ends`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub road_ends: Option<[[P2; 2]; 2]>,
}

/// The pedestrians that have left a crosswalk, or were taken for not
/// crossing it, where they were last step.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LeftCrosswalk {
    pub id: i64,
    pub positions: Vec<P2>,
}

/// What the driver carries of crosswalks from one step to the next.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CrosswalkMemory {
    /// Last step's reading of the crosswalk yielded at, for its margin,
    /// and which crosswalk it was.
    pub reading: Option<TrafficLight>,
    pub reading_id: Option<i64>,
    /// Since when, us, the ego has stood at that crosswalk for pedestrians
    /// that only stand beyond its ends; `None` while it does not.
    pub standing_since_us: Option<i64>,
    /// Per crosswalk ahead, the pedestrians beyond its ends that are not
    /// waiting to cross it: they came off it, or the ego's patience with
    /// them ran out.
    pub left: Vec<LeftCrosswalk>,
    /// The time of the last step, us.
    pub time_us: Option<i64>,
    /// The crosswalks ahead the ego crosses going on a green arrow: those
    /// whose near edge is before the end of the junction the arrow lets it
    /// into ([`arrow_crosswalks`]).
    #[serde(default)]
    pub on_arrow: Vec<i64>,
    /// What this step found, for the debug scalars.
    #[serde(skip)]
    pub found: CrosswalkReading,
}

impl CrosswalkMemory {
    /// Nothing to yield for: no reading, no wait.
    fn clear(&mut self) -> TrafficLight {
        self.reading = None;
        self.reading_id = None;
        self.standing_since_us = None;
        TrafficLight::inactive()
    }
}

/// Where the pedestrians are at one crosswalk ([`pedestrians_at`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtCrosswalk {
    /// How many are on it.
    pub on: usize,
    /// How many are beyond an end, walking onto it or along the kerb.
    pub walking: usize,
    /// Where those standing beyond an end are.
    pub standing: Vec<P2>,
    /// Where those on it, and those beyond an end that are not waiting to
    /// cross, are: the next step's [`LeftCrosswalk`].
    pub gone: Vec<P2>,
}

impl AtCrosswalk {
    pub fn any(&self) -> bool {
        self.on + self.walking + self.standing.len() > 0
    }
}

/// What [`read_crosswalk`] found, for the debug scalars.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrosswalkReading {
    /// The crosswalk yielded at; `None` when none.
    pub id: Option<i64>,
    /// How many pedestrians are on it, walking beyond its ends, standing
    /// there.
    pub on: usize,
    pub walking: usize,
    pub standing: usize,
}

/// Whether `p` lies in `polygon` (even-odd rule).
pub fn in_polygon(p: P2, polygon: &[P2]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (polygon[i], polygon[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Distance from `p` to the segment `a`-`b`.
fn to_segment(p: P2, a: P2, b: P2) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let length2 = d[0] * d[0] + d[1] * d[1];
    let s = if length2 > 0.0 {
        (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / length2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    dist(p, [a[0] + s * d[0], a[1] + s * d[1]])
}

fn midpoint(segment: &[P2; 2]) -> P2 {
    [
        0.5 * (segment[0][0] + segment[1][0]),
        0.5 * (segment[0][1] + segment[1][1]),
    ]
}

/// Where the pedestrians among `actors` are at `crosswalk`
/// (`kerb_zone_m`, `walking_mps`): on it -- in its outline, between the
/// road's edges -- or beyond one of its ends, on the outline's stretch over
/// the pavement or within `kerb_zone_m` beyond the outline's end, and not
/// walking away. One beyond an end found within `track_m` of where one of
/// `left` was is not waiting to cross.
pub fn pedestrians_at(
    crosswalk: &CrosswalkObservation,
    actors: &[Actor],
    settings: &Crosswalk,
    left: &[P2],
    track_m: f64,
) -> AtCrosswalk {
    let mut at = AtCrosswalk::default();
    let mids = [midpoint(&crosswalk.ends[0]), midpoint(&crosswalk.ends[1])];
    let road = crosswalk.road_ends.unwrap_or(crosswalk.ends);
    let road_mids = [midpoint(&road[0]), midpoint(&road[1])];
    // Away from the crosswalk, beyond end `k`.
    let out = |k: usize| [mids[k][0] - mids[1 - k][0], mids[k][1] - mids[1 - k][1]];
    for actor in actors.iter().filter(|a| a.pedestrian) {
        let p = [actor.pose.position[0], actor.pose.position[1]];
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let inside = in_polygon(p, &crosswalk.outline);
        // How far beyond end `k` -- of `of` -- along the crosswalk, scaled.
        let ahead = |of: &[P2; 2], k: usize| {
            let o = out(k);
            (p[0] - of[k][0]) * o[0] + (p[1] - of[k][1]) * o[1]
        };
        // On it: over the road, between the road's edges.
        if inside && ahead(&road_mids, 0) < 0.0 && ahead(&road_mids, 1) < 0.0 {
            at.on += 1;
            at.gone.push(p);
            continue;
        }
        // Beyond an end: on the outline past the road's edge, over the
        // pavement, or within `kerb_zone_m` beyond the outline's end.
        let beyond = (0..2).find(|&k| {
            (inside && ahead(&road_mids, k) >= 0.0)
                || (ahead(&mids, k) >= 0.0
                    && to_segment(p, crosswalk.ends[k][0], crosswalk.ends[k][1])
                        <= settings.kerb_zone_m)
        });
        let Some(k) = beyond else {
            continue;
        };
        if left.iter().any(|q| dist(*q, p) <= track_m) {
            at.gone.push(p);
            continue;
        }
        let o = out(k);
        let norm = o[0].hypot(o[1]);
        let v = actor.velocity_mps;
        let away = if norm > 0.0 {
            (v[0] * o[0] + v[1] * o[1]) / norm
        } else {
            0.0
        };
        if away > settings.walking_mps {
            continue;
        }
        if v[0].hypot(v[1]) > settings.walking_mps {
            at.walking += 1;
        } else {
            at.standing.push(p);
        }
    }
    at
}

/// Where to stop for the crosswalk ahead (`read_crosswalk`), the station and
/// gate `yield_at_crosswalk` reads.
///
/// The crosswalk is the first of `observed` (in order along the route)
/// whose near edge the reference point has not reached, with a pedestrian
/// at it ([`pedestrians_at`]), that the ego can still stop for: with its
/// front before the near edge (`Limits::stop_room_m` from this state), or
/// the one it already stopped for, which it keeps stopping for while the
/// pedestrian is there. One it can no longer stop before is left to
/// `collision_free`. The stop is placed as a red light's is
/// ([`stop_short_of`]): its front (`Limits::ego_front_m` ahead of the rear
/// axle) at the near edge.
///
/// Pedestrians that only stand beyond the ends, the ego having stood at
/// the crosswalk for them -- at or under `standstill_mps`, within
/// `at_stop_m` of where it stops -- for `kerb_patience_s`, are taken for not
/// crossing: they are not waited for again unless they step onto it.
#[allow(clippy::too_many_arguments)]
pub fn read_crosswalk(
    observed: &[CrosswalkObservation],
    actors: &[Actor],
    table: &RouteTable,
    station0_m: f64,
    config: &StlDriverConfig,
    speed_mps: f64,
    accel_mps2: f64,
    time_now_us: i64,
    memory: &mut CrosswalkMemory,
) -> (TrafficLight, CrosswalkReading) {
    let settings = &config.crosswalk;
    let limits = &config.limits;
    let interval_s = memory
        .time_us
        .map_or(MAX_TRACK_INTERVAL_S, |t| (time_now_us - t) as f64 * 1e-6)
        .clamp(0.0, MAX_TRACK_INTERVAL_S);
    memory.time_us = Some(time_now_us);
    let track_m = TRACK_SLOP_M + TRACK_SPEED_MPS * interval_s;
    let room = limits.stop_room_m(speed_mps, accel_mps2);
    let previous_left = std::mem::take(&mut memory.left);
    let mut chosen = None;
    for crosswalk in observed {
        if !crosswalk.route_m.is_finite() || !crosswalk.position.iter().all(|v| v.is_finite()) {
            continue;
        }
        let distance = table.route_start_m + crosswalk.route_m - station0_m;
        if distance < 0.0 {
            continue;
        }
        let left = previous_left
            .iter()
            .find(|l| l.id == crosswalk.id)
            .map_or(&[][..], |l| &l.positions[..]);
        let mut at = pedestrians_at(crosswalk, actors, settings, left, track_m);
        if settings.waiting_on_green_arrow == WaitingOnGreenArrow::Proceed
            && memory.on_arrow.contains(&crosswalk.id)
        {
            // Going on a green arrow: those only waiting are held at a red.
            at.walking = 0;
            let standing = std::mem::take(&mut at.standing);
            at.gone.extend(standing);
        }
        let mine = memory.reading_id == Some(crosswalk.id);
        if chosen.is_none() && at.any() {
            let held = mine && memory.reading.is_some_and(|r| r.active);
            if held || distance - limits.ego_front_m() >= room {
                let out_of_patience = at.on == 0
                    && at.walking == 0
                    && mine
                    && waited_s(memory, time_now_us) >= settings.kerb_patience_s - 1e-9;
                if !out_of_patience {
                    chosen = Some((crosswalk, distance, at.clone()));
                } else {
                    // Out of patience: those standing are not crossing.
                    let standing = std::mem::take(&mut at.standing);
                    at.gone.extend(standing);
                }
            }
        }
        memory.left.push(LeftCrosswalk {
            id: crosswalk.id,
            positions: at.gone,
        });
    }
    let Some((crosswalk, distance, at)) = chosen else {
        return (memory.clear(), CrosswalkReading::default());
    };
    let mine = memory.reading_id == Some(crosswalk.id);
    let previous = memory.reading.filter(|_| mine);
    let reading = stop_short_of(
        distance,
        Some(crosswalk.position),
        station0_m,
        limits,
        speed_mps,
        accel_mps2,
        previous.as_ref(),
    );
    let at_stop =
        speed_mps <= settings.standstill_mps && distance - reading.margin_m <= settings.at_stop_m;
    let only_standing = at.on == 0 && at.walking == 0;
    if !mine || !at_stop || !only_standing {
        memory.standing_since_us = None;
    }
    if at_stop && only_standing {
        memory.standing_since_us.get_or_insert(time_now_us);
    }
    memory.reading = Some(reading);
    memory.reading_id = Some(crosswalk.id);
    let found = CrosswalkReading {
        id: Some(crosswalk.id),
        on: at.on,
        walking: at.walking,
        standing: at.standing.len(),
    };
    (reading, found)
}

/// The crosswalks of `observed` the ego crosses going on a green arrow into
/// `junction`: those whose near edge is before its end, in the route's
/// coordinates (`CrosswalkObservation::route_m`, `JunctionSpan::exit_m`).
pub fn arrow_crosswalks(observed: &[CrosswalkObservation], junction: &JunctionSpan) -> Vec<i64> {
    observed
        .iter()
        .filter(|c| c.route_m.is_finite() && c.route_m <= junction.exit_m)
        .map(|c| c.id)
        .collect()
}

/// How long, s, the ego has stood at the crosswalk for pedestrians that
/// only stand; 0 while it does not.
pub fn waited_s(memory: &CrosswalkMemory, time_now_us: i64) -> f64 {
    memory
        .standing_since_us
        .map_or(0.0, |since| (time_now_us - since) as f64 * 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Pose;

    fn straight() -> RouteTable {
        let xy: Vec<P2> = (0..200).map(|i| [i as f64, 0.0]).collect();
        RouteTable::build(&xy, 1.0, 150.0, 0.0).unwrap()
    }

    /// A crosswalk 4 m wide whose near edge the route reaches at `near_m`,
    /// running across the road from y = -8 to y = +8; the route is the
    /// local frame's x axis.
    fn crosswalk_at(near_m: f64) -> CrosswalkObservation {
        let (x0, x1) = (near_m, near_m + 4.0);
        CrosswalkObservation {
            id: 7,
            route_m: near_m,
            position: [near_m, 0.0],
            outline: vec![[x0, -8.0], [x1, -8.0], [x1, 8.0], [x0, 8.0]],
            ends: [[[x0, -8.0], [x1, -8.0]], [[x0, 8.0], [x1, 8.0]]],
            road_ends: None,
        }
    }

    fn pedestrian(x: f64, y: f64, vy: f64) -> Actor {
        Actor {
            pose: Pose::from_xyz_yaw(x, y, 0.0, 0.0),
            velocity_mps: [0.0, vy, 0.0],
            size_m: [0.5, 0.5],
            heading_unknown: false,
            pedestrian: true,
            two_wheeler: false,
            static_object: false,
        }
    }

    struct Run {
        config: StlDriverConfig,
        table: RouteTable,
        crosswalk: CrosswalkObservation,
        memory: CrosswalkMemory,
    }

    impl Run {
        fn new(near_m: f64) -> Run {
            Run {
                config: StlDriverConfig::default(),
                table: straight(),
                crosswalk: crosswalk_at(near_m),
                memory: CrosswalkMemory::default(),
            }
        }

        fn step(&mut self, t_us: i64, station: f64, speed: f64, actors: &[Actor]) -> TrafficLight {
            read_crosswalk(
                std::slice::from_ref(&self.crosswalk),
                actors,
                &self.table,
                station,
                &self.config,
                speed,
                0.0,
                t_us,
                &mut self.memory,
            )
            .0
        }
    }

    #[test]
    fn no_pedestrian_or_no_crosswalk_is_nothing_to_yield_for() {
        let mut run = Run::new(40.0);
        assert!(!run.step(0, 0.0, 5.0, &[]).active);
        // A vehicle on the crosswalk is no pedestrian.
        let car = Actor {
            pedestrian: false,
            two_wheeler: false,
            static_object: false,
            ..pedestrian(41.0, 0.0, 0.0)
        };
        assert!(!run.step(100_000, 0.0, 5.0, &[car]).active);
        let none = read_crosswalk(
            &[],
            &[pedestrian(41.0, 0.0, 0.0)],
            &run.table,
            0.0,
            &run.config,
            5.0,
            0.0,
            0,
            &mut CrosswalkMemory::default(),
        );
        assert!(!none.0.active);
        assert_eq!(none.0.stop_station_m, f64::INFINITY);
    }

    #[test]
    fn a_pedestrian_on_the_crosswalk_is_stopped_for_at_the_near_edge() {
        let mut run = Run::new(40.0);
        // On the far half: not in the ego's lane, still on the crosswalk.
        let reading = run.step(0, 0.0, 5.0, &[pedestrian(42.0, 6.0, 0.0)]);
        assert!(reading.active);
        assert_eq!(reading.margin_m, run.config.limits.ego_front_m());
        assert!((reading.stop_station_m - (40.0 - run.config.limits.ego_front_m())).abs() < 1e-9);
    }

    /// A long vehicle (a bus: the fuso.mitsubishi's front is 5.80 m ahead of
    /// its rear axle) stops with its front at the near edge, not over it:
    /// the margin is its own front, measured from the rear axle.
    #[test]
    fn a_long_vehicle_stops_with_its_front_short_of_the_near_edge() {
        let mut run = Run::new(40.0);
        run.config.limits.ego_length_m = 8.184;
        run.config.limits.ego_width_m = 3.16;
        run.config.limits.ego_rear_axle_to_centre_m = 1.711;
        let front = run.config.limits.ego_front_m();
        assert!((front - 5.803).abs() < 1e-9);
        let reading = run.step(0, 0.0, 5.0, &[pedestrian(42.0, 6.0, 0.0)]);
        assert!(reading.active);
        assert!((reading.margin_m - front).abs() < 1e-9);
        assert!((reading.stop_station_m + front - 40.0).abs() < 1e-9);
        // Still held there while the pedestrian is on it.
        let held = run.step(100_000, 40.0 - front, 0.0, &[pedestrian(42.0, 4.0, 0.0)]);
        assert!(held.active);
        assert!(held.stop_station_m + front <= 40.0 + 1e-9);
    }

    #[test]
    fn going_on_a_green_arrow_those_only_waiting_are_passed_if_so_set() {
        let waiting = [pedestrian(42.0, -9.0, 0.0)];
        let on = [pedestrian(42.0, 6.0, 0.0)];
        // Yield, the default: waited for, arrow or not.
        let mut run = Run::new(40.0);
        run.memory.on_arrow = vec![7];
        assert!(run.step(0, 0.0, 5.0, &waiting).active);
        // Proceed: passed going on the arrow, not at another crosswalk.
        let mut run = Run::new(40.0);
        run.config.crosswalk.waiting_on_green_arrow = WaitingOnGreenArrow::Proceed;
        run.memory.on_arrow = vec![7];
        assert!(!run.step(0, 0.0, 5.0, &waiting).active);
        // One on the crosswalk is given way to all the same.
        assert!(run.step(100_000, 0.0, 5.0, &on).active);
        let mut other = Run::new(40.0);
        other.config.crosswalk.waiting_on_green_arrow = WaitingOnGreenArrow::Proceed;
        other.memory.on_arrow = vec![8];
        assert!(other.step(0, 0.0, 5.0, &waiting).active);
    }

    #[test]
    fn the_crosswalks_crossed_on_an_arrow_are_those_before_the_junctions_end() {
        let junction = JunctionSpan {
            entry_m: 30.0,
            exit_m: 45.0,
            turn: None,
        };
        let inside = crosswalk_at(40.0);
        let past = CrosswalkObservation {
            id: 8,
            ..crosswalk_at(60.0)
        };
        assert_eq!(arrow_crosswalks(&[inside, past], &junction), vec![7]);
    }

    #[test]
    fn a_pedestrian_beyond_an_end_waits_unless_walking_away() {
        let mut run = Run::new(40.0);
        // 1 m beyond the end, standing.
        assert!(run.step(0, 0.0, 5.0, &[pedestrian(42.0, -9.0, 0.0)]).active);
        // Walking towards the crosswalk.
        assert!(
            run.step(100_000, 0.0, 5.0, &[pedestrian(42.0, -9.0, 1.2)])
                .active
        );
        // Walking away from it.
        let mut away = Run::new(40.0);
        assert!(
            !away
                .step(0, 0.0, 5.0, &[pedestrian(42.0, -9.0, -1.2)])
                .active
        );
        // Further out than the kerb zone, or to the side of the crosswalk.
        let mut far = Run::new(40.0);
        assert!(
            !far.step(0, 0.0, 5.0, &[pedestrian(42.0, -10.5, 0.0)])
                .active
        );
        assert!(
            !far.step(100_000, 0.0, 5.0, &[pedestrian(47.0, 0.0, 0.0)])
                .active
        );
    }

    /// The SIF-WAIT-1 pattern: a pedestrian waits at the kerb end, crosses
    /// once the ego has stopped, and stands beyond the other end. The ego
    /// stops, stays while the pedestrian crosses, and goes on once they are
    /// off the crosswalk -- not as soon as they are out of its own lane.
    #[test]
    fn waiting_then_crossing_then_gone() {
        let mut run = Run::new(40.0);
        let stop = 40.0 - run.config.limits.ego_front_m();
        // Approaching: the pedestrian waits 1 m beyond the kerb-side end.
        let r = run.step(0, 10.0, 5.0, &[pedestrian(42.0, -9.0, 0.0)]);
        assert!(r.active);
        assert!((r.stop_station_m - stop).abs() < 1e-9);
        // Stopped at the crosswalk; the pedestrian sets off.
        let mut t = 100_000;
        assert!(
            run.step(t, stop, 0.0, &[pedestrian(42.0, -9.0, 0.0)])
                .active
        );
        let mut y = -9.0;
        while y < 9.0 {
            t += 100_000;
            y += 0.14;
            let r = run.step(t, stop, 0.0, &[pedestrian(42.0, y, 1.4)]);
            // Until they step off the far end.
            assert_eq!(r.active, y <= 8.0, "y = {y}");
        }
        // Standing 1 m beyond the far end: off the crosswalk, not waiting.
        for k in 0..30 {
            t += 100_000;
            let r = run.step(t, stop, 0.0, &[pedestrian(42.0, 9.0, 0.0)]);
            assert!(!r.active, "step {k}");
        }
        // Moving off, still not.
        assert!(
            !run.step(t + 100_000, stop + 0.2, 1.0, &[pedestrian(42.0, 9.0, 0.0)])
                .active
        );
    }

    /// A crosswalk drawn 1.5 m onto the pavement past each road edge (the road
    /// from y = -8 to y = +8): the ends are the road's edges. A pedestrian
    /// who crosses and stands on its pavement part, still in its outline, is
    /// off the crosswalk; one standing there before crossing waits.
    #[test]
    fn the_part_of_a_crosswalk_over_the_pavement_is_its_kerb() {
        let mut run = Run::new(40.0);
        run.crosswalk.outline = vec![[40.0, -9.5], [44.0, -9.5], [44.0, 9.5], [40.0, 9.5]];
        run.crosswalk.road_ends = Some(run.crosswalk.ends);
        run.crosswalk.ends = [[[40.0, -9.5], [44.0, -9.5]], [[40.0, 9.5], [44.0, 9.5]]];
        let stop = 40.0 - run.config.limits.ego_front_m();
        // Waiting on the pavement part of the outline: at the crosswalk.
        let mut t = 0;
        assert!(
            run.step(t, stop, 0.0, &[pedestrian(42.0, -9.0, 0.0)])
                .active
        );
        let (_, found) = read_crosswalk(
            std::slice::from_ref(&run.crosswalk),
            &[pedestrian(42.0, -9.0, 0.0)],
            &run.table,
            stop,
            &run.config,
            0.0,
            0.0,
            t + 50_000,
            &mut run.memory.clone(),
        );
        assert_eq!((found.on, found.standing), (0, 1));
        let mut y = -9.0;
        while y < 9.0 {
            t += 100_000;
            y = (y + 0.14_f64).min(9.0);
            let walking = if y < 9.0 { 1.4 } else { 0.0 };
            let r = run.step(t, stop, 0.0, &[pedestrian(42.0, y, walking)]);
            assert_eq!(r.active, y <= 8.0, "y = {y}");
        }
        // Standing on the pavement part beyond the far edge: not waited for.
        for k in 0..30 {
            t += 100_000;
            assert!(
                !run.step(t, stop, 0.0, &[pedestrian(42.0, 9.0, 0.0)]).active,
                "{k}"
            );
        }
    }

    #[test]
    fn standing_beyond_an_end_is_waited_for_only_so_long() {
        let mut run = Run::new(40.0);
        // Standing a little short of the stop (within `at_stop_m`), so that
        // moving off it keeps the front short of the near edge.
        let stop = 40.0 - run.config.limits.ego_front_m() - 0.5;
        let waiting = [pedestrian(42.0, -9.0, 0.0)];
        let patience = run.config.crosswalk.kerb_patience_s;
        let mut t = 0;
        assert!(run.step(t, stop, 0.0, &waiting).active);
        let patience_us = (patience * 1e6).round() as i64;
        while t + 100_000 < patience_us {
            t += 100_000;
            assert!(run.step(t, stop, 0.0, &waiting).active, "t = {t}");
        }
        t = patience_us;
        assert!(!run.step(t, stop, 0.0, &waiting).active);
        // Still standing there as the ego moves off: not waited for again.
        assert!(!run.step(t + 100_000, stop + 0.1, 0.5, &waiting).active);
        // Stepping onto the crosswalk, it is.
        assert!(
            run.step(t + 200_000, stop + 0.2, 0.0, &[pedestrian(42.0, -7.5, 1.2)])
                .active
        );
    }

    #[test]
    fn the_patience_does_not_run_while_the_ego_is_short_of_the_crosswalk() {
        // Queueing 10 m short of where it stops.
        let mut run = Run::new(40.0);
        let waiting = [pedestrian(42.0, -9.0, 0.0)];
        for k in 0..100 {
            assert!(
                run.step(k * 100_000, 26.0, 0.0, &waiting).active,
                "step {k}"
            );
        }
    }

    #[test]
    fn a_crosswalk_the_ego_can_no_longer_stop_before_is_left_to_collision_free() {
        let config = StlDriverConfig::default();
        let front = config.limits.ego_front_m();
        // At rest with its front 0.5 m over the near edge.
        let mut run = Run::new(40.0);
        let on = [pedestrian(42.0, 4.0, 0.0)];
        assert!(!run.step(0, 40.0 - front + 0.5, 0.0, &on).active);
        // Fast and close: too close to stop before the edge.
        let mut fast = Run::new(40.0);
        assert!(!fast.step(0, 35.0, 8.0, &on).active);
        // The next crosswalk is still yielded at.
        let mut two = Run::new(40.0);
        let mut next = crosswalk_at(80.0);
        next.id = 8;
        let on_next = [pedestrian(42.0, 4.0, 0.0), pedestrian(82.0, 4.0, 0.0)];
        let (reading, found) = read_crosswalk(
            &[two.crosswalk.clone(), next],
            &on_next,
            &two.table,
            35.0,
            &two.config,
            8.0,
            0.0,
            0,
            &mut two.memory,
        );
        assert!(reading.active);
        assert_eq!(found.id, Some(8));
        assert!((reading.stop_station_m - (80.0 - two.config.limits.ego_front_m())).abs() < 1e-9);
    }

    #[test]
    fn a_crosswalk_stopped_for_holds_the_ego_where_it_stands() {
        // Stopped for it, and overshot: the front a little over the edge.
        let mut run = Run::new(40.0);
        let on = [pedestrian(42.0, 4.0, 0.0)];
        assert!(run.step(0, 20.0, 4.0, &on).active);
        let r = run.step(100_000, 36.5, 0.0, &on);
        assert!(r.active);
        assert!((r.stop_station_m - 36.5).abs() < 1e-9);
    }

    #[test]
    fn the_settings_are_checked() {
        let bad = Crosswalk {
            walking_mps: 0.0,
            ..Crosswalk::default()
        };
        assert_eq!(
            bad.validate().unwrap_err().message(),
            "walking_mps must be positive, got 0.0"
        );
        let bad = Crosswalk {
            kerb_zone_m: -1.0,
            ..Crosswalk::default()
        };
        assert_eq!(
            bad.validate().unwrap_err().message(),
            "kerb_zone_m must be finite and not negative, got -1.0"
        );
        assert!(Crosswalk::default().validate().is_ok());
    }
}
