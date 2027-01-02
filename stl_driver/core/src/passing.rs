//! Passing a stopped vehicle, decided by STL (`passing.py`).
//!
//! The driving rules keep the ego in a corridor round its route, so a vehicle
//! stopped in that corridor is something the ego would queue behind for
//! ever: every rule holds while it waits, and `makes_progress` excuses it.
//! When the passing rules ([`crate::rules::build_passing_rules`]) say so, the
//! route is shifted sideways round the vehicle and the driving rules plan on
//! the shifted route -- `collision_free` still guards the manoeuvre.
//!
//! The signal is the ego's recent past, sampled every `sample_s` from now
//! backwards (index 0 is now): `BLOCKED`, `PARKED`, `RED`, the candidate
//! `PASS`, and `PASSING`, what the policy did last step. "Stay" and "pass"
//! are both evaluated and the more robust taken; a tie keeps what the policy
//! was doing.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::config::StlDriverConfig;
use crate::frenet::{dist, RouteTable, P2};
use crate::perception::{disc_layout, discs_in_lane, shared_disc_count};
use crate::road_users::RoadUserKind;
use crate::rollout::is_zero;
use crate::ruleset::RuleSet;
use crate::signals::Signal;
use crate::steering::Plant;
use crate::Error;

/// The constants the passing rules and the shift are written with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Passing {
    /// How long a stopped vehicle has to have blocked us before we go round,
    /// s: long enough that one pulling away is not overtaken.
    #[serde(with = "crate::jsonf::num")]
    pub wait_s: f64,
    /// Spacing of the history signal, s.
    #[serde(with = "crate::jsonf::num")]
    pub sample_s: f64,
    /// Below this speed a vehicle counts as stopped, m/s.
    #[serde(with = "crate::jsonf::num")]
    pub stopped_speed_mps: f64,
    /// How far ahead of the ego's front a stopped vehicle blocks us, at
    /// least, m: farther at speed, as far as the ego needs to stop where a
    /// pass round it can still take its shift on
    /// ([`PassGeometry::reach_m`]).
    #[serde(with = "crate::jsonf::num")]
    pub reach_m: f64,
    /// How far off the route's centreline a stopped vehicle's centre must sit
    /// to count as parked rather than queued, m.
    #[serde(with = "crate::jsonf::num")]
    pub aside_m: f64,
    /// Largest angle between a stopped vehicle and the route at which it
    /// still lies along the lane and can be parked, deg.
    #[serde(with = "crate::jsonf::num")]
    pub aligned_deg: f64,
    /// A requirement's room between the ego's side and the side of what it
    /// passes, m: the least edge-to-edge gap of a pass. The shift keeps more
    /// when `collision_free` needs more (the clearance,
    /// [`PassClearance::centre_gap_m`]). 0, the default, is no requirement.
    #[serde(with = "crate::jsonf::num")]
    pub side_margin_m: f64,
    /// How near the band a pass sweeps a road user coming the other way
    /// keeps it from setting out, edge to edge, m: about a lane's width, so
    /// that one in the lane the pass moves into holds it up however much
    /// room it would leave abreast -- as a stack that goes round only into
    /// a lane clear of oncoming traffic does. 0 holds the pass up only for
    /// one forecast within `collision_margin_m` of the band.
    #[serde(with = "crate::jsonf::num")]
    pub oncoming_gap_m: f64,
    /// Magnitude of the gate columns.
    #[serde(with = "crate::jsonf::num")]
    pub gate: f64,
}

impl Default for Passing {
    fn default() -> Self {
        Passing {
            wait_s: 3.0,
            sample_s: 0.1,
            stopped_speed_mps: 0.3,
            reach_m: 20.0,
            aside_m: 0.3,
            aligned_deg: 30.0,
            side_margin_m: 0.0,
            oncoming_gap_m: 3.0,
            gate: 10.0,
        }
    }
}

impl Passing {
    /// Samples in the history signal: now and `wait_s` back.
    pub fn n_samples(&self) -> usize {
        crate::config::round_half_even(self.wait_s / self.sample_s) as usize + 1
    }

    /// Index of the oldest sample.
    pub fn last(&self) -> usize {
        self.n_samples() - 1
    }

    pub fn validate(&self) -> Result<(), Error> {
        for (name, value) in [
            ("wait_s", self.wait_s),
            ("sample_s", self.sample_s),
            ("stopped_speed_mps", self.stopped_speed_mps),
            ("reach_m", self.reach_m),
            ("aligned_deg", self.aligned_deg),
            ("gate", self.gate),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::new(format!(
                    "{name} must be positive, got {}",
                    crate::config::py_float(value)
                )));
            }
        }
        if self.side_margin_m.is_nan() || self.side_margin_m < 0.0 {
            return Err(Error::new(format!(
                "side_margin_m must not be negative, got {}",
                crate::config::py_float(self.side_margin_m)
            )));
        }
        if !self.oncoming_gap_m.is_finite() || self.oncoming_gap_m < 0.0 {
            return Err(Error::new(format!(
                "oncoming_gap_m must be non-negative, got {}",
                crate::config::py_float(self.oncoming_gap_m)
            )));
        }
        if self.aligned_deg > 90.0 {
            return Err(Error::new(format!(
                "aligned_deg must be at most 90, got {}",
                crate::config::py_float(self.aligned_deg)
            )));
        }
        if !self.aside_m.is_finite() || self.aside_m < 0.0 {
            return Err(Error::new(format!(
                "aside_m must be non-negative, got {}",
                crate::config::py_float(self.aside_m)
            )));
        }
        Ok(())
    }
}

/// Column index of each quantity in the passing signal (`PCol`).
pub mod pcol {
    pub const BLOCKED: usize = 0;
    pub const PARKED: usize = 1;
    pub const RED: usize = 2;
    pub const PASS: usize = 3;
    pub const PASSING: usize = 4;
    pub const N_COLUMNS: usize = 5;
}

/// The passing signal's column names.
pub const PASSING_COLUMNS: [&str; pcol::N_COLUMNS] =
    ["blocked", "parked", "red", "pass", "passing"];

/// A vehicle in the rig frame, as [`find_stopped_obstacle`] takes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleBox {
    pub centre: P2,
    /// Unit heading along its length.
    pub heading: P2,
    pub speed_mps: f64,
    pub length_m: f64,
    pub width_m: f64,
    /// `heading` is a stand-in for one the runtime could not report.
    pub heading_unknown: bool,
    /// The kind of road user it is: what the RSS lateral safe distance
    /// from it is reckoned from ([`PassGeometry::rss_abreast_m`]).
    pub kind: RoadUserKind,
}

/// A box: its centre, unit heading along its length, length and width.
pub type BoxXY = (P2, P2, f64, f64);

/// How far outside a box gone round a point still counts as on it, m.
pub const ON_BOX_M: f64 = 0.5;

/// How near the centres of two boxes, seen a step apart, are to be taken
/// for one vehicle's, m.
pub const SAME_BOX_M: f64 = 1.0;

/// Whether `p` lies in `b` grown by `margin_m`.
pub fn in_box(p: P2, (centre, heading, length_m, width_m): BoxXY, margin_m: f64) -> bool {
    let r = [p[0] - centre[0], p[1] - centre[1]];
    let along = r[0] * heading[0] + r[1] * heading[1];
    let across = r[0] * -heading[1] + r[1] * heading[0];
    along.abs() <= length_m / 2.0 + margin_m && across.abs() <= width_m / 2.0 + margin_m
}

/// Whether `p` is on one of `boxes`, the vehicles a pass goes round: in
/// one, grown by [`ON_BOX_M`].
pub fn on_any_box(boxes: &[BoxXY], p: P2) -> bool {
    boxes.iter().any(|&b| in_box(p, b, ON_BOX_M))
}

/// Whether `a` and `b` are the vehicles of one pass: a vehicle of one is
/// one of the other, its centre within [`SAME_BOX_M`]. A group gone round
/// stays the same pass as long as any one of its vehicles is still in it.
pub fn share_a_box(a: &[BoxXY], b: &[BoxXY]) -> bool {
    a.iter()
        .any(|&(p, ..)| b.iter().any(|&(q, ..)| dist(p, q) < SAME_BOX_M))
}

/// How far the road lets the ego's centreline go either side of the route,
/// along it: at each route waypoint's station, its drivable extent there
/// less the ego's half width and its tracking error (`ego_tracking_error_m`, as
/// [`crate::road::offsets_on_road`] keeps offsets on the road). With no map
/// (`Default`) there is no bound.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShiftRoom {
    pub stations_m: Vec<f64>,
    pub left_m: Vec<f64>,
    pub right_m: Vec<f64>,
}

impl ShiftRoom {
    /// The least room to the left (`left`) or the right over stations
    /// `from_m` to `to_m`, and at the waypoints either side of that span,
    /// m: infinite where the map gives none.
    pub fn over(&self, from_m: f64, to_m: f64, left: bool) -> f64 {
        let side = if left { &self.left_m } else { &self.right_m };
        let n = self.stations_m.len();
        let first = self
            .stations_m
            .iter()
            .rposition(|s| *s <= from_m)
            .unwrap_or(0);
        let last = self
            .stations_m
            .iter()
            .position(|s| *s >= to_m)
            .unwrap_or(n.saturating_sub(1));
        (first..=last.max(first))
            .filter_map(|i| side.get(i).copied())
            .fold(f64::INFINITY, f64::min)
    }
}

/// A stopped vehicle in our corridor, in the route's Frenet frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "ObstacleFields", into = "ObstacleFields")]
pub struct Obstacle {
    /// Nearest and farthest station of its box along the route, m.
    pub rear_m: f64,
    pub front_m: f64,
    /// Signed offset of its centre from the route, positive left, m.
    pub offset_m: f64,
    /// Half its extent across the route, m: how far across from its centre
    /// its box -- what `collision_free` measures the ego's box to -- reaches.
    pub half_width_m: f64,
    /// The box of every vehicle it stands for -- more than one when
    /// vehicles are joined as one ([`Obstacle::joined`]) -- in the rig
    /// frame, nearest first: the one the ego comes to first. Never empty.
    pub boxes: Vec<BoxXY>,
    /// Cosine of the angle between it and the route, either way along; 0
    /// (across the lane) when its heading is unknown.
    pub alignment: f64,
    /// How much further than the clearance `collision_free` keeps from it
    /// abreast, m: the RSS lateral safe distance from a road user of its
    /// kind ([`PassGeometry::rss_abreast_m`]), the largest of those joined.
    pub rss_abreast_m: f64,
    /// The largest shift the road leaves the ego on the side it goes round
    /// it, beside it ([`ShiftRoom::over`]): infinite where no map says, m.
    pub max_shift_m: f64,
    /// Whether a traffic light may be what holds it there
    /// ([`RoadUserKind::keeps_to_lights`]): one of those joined is a
    /// vehicle, a motorcycle or a bicycle. A pedestrian or a prop standing
    /// in the lane waits for no light, and a red one ahead does not make
    /// it traffic.
    pub keeps_to_lights: bool,
}

/// An [`Obstacle`] as the golden fixtures write it: its first box flat,
/// the boxes joined on to it after. The `disc_reach_m` older fixtures carry
/// is read past: `collision_free` measures the boxes themselves.
#[derive(Serialize, Deserialize)]
struct ObstacleFields {
    rear_m: f64,
    front_m: f64,
    offset_m: f64,
    half_width_m: f64,
    centre_xy: P2,
    heading_xy: P2,
    length_m: f64,
    width_m: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    joined_boxes: Vec<BoxXY>,
    alignment: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    rss_abreast_m: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_shift_m: Option<f64>,
    #[serde(default = "yes", skip_serializing_if = "is_yes")]
    keeps_to_lights: bool,
}

fn yes() -> bool {
    true
}

fn is_yes(b: &bool) -> bool {
    *b
}

impl From<ObstacleFields> for Obstacle {
    fn from(f: ObstacleFields) -> Obstacle {
        let first = (f.centre_xy, f.heading_xy, f.length_m, f.width_m);
        Obstacle {
            rear_m: f.rear_m,
            front_m: f.front_m,
            offset_m: f.offset_m,
            half_width_m: f.half_width_m,
            boxes: std::iter::once(first).chain(f.joined_boxes).collect(),
            alignment: f.alignment,
            rss_abreast_m: f.rss_abreast_m,
            max_shift_m: f.max_shift_m.unwrap_or(f64::INFINITY),
            keeps_to_lights: f.keeps_to_lights,
        }
    }
}

impl From<Obstacle> for ObstacleFields {
    fn from(o: Obstacle) -> ObstacleFields {
        let mut boxes = o.boxes.into_iter();
        let (centre_xy, heading_xy, length_m, width_m) = boxes
            .next()
            .expect("an obstacle stands for one vehicle at least");
        ObstacleFields {
            rear_m: o.rear_m,
            front_m: o.front_m,
            offset_m: o.offset_m,
            half_width_m: o.half_width_m,
            centre_xy,
            heading_xy,
            length_m,
            width_m,
            joined_boxes: boxes.collect(),
            alignment: o.alignment,
            rss_abreast_m: o.rss_abreast_m,
            max_shift_m: o.max_shift_m.is_finite().then_some(o.max_shift_m),
            keeps_to_lights: o.keeps_to_lights,
        }
    }
}

impl Obstacle {
    /// How far off the centreline it sits, m.
    pub fn aside(&self) -> f64 {
        self.offset_m.abs()
    }

    /// It and `next`, parked on from it on the same side, as one obstacle:
    /// from its rear to the farther front, as far across as whichever needs
    /// the wider shift ([`pass_shift`]), `next`'s boxes after its own.
    pub fn joined(
        mut self,
        next: Obstacle,
        geometry: &PassGeometry,
        passing: &Passing,
    ) -> Obstacle {
        let wider = |o: &Obstacle| pass_shift(o, geometry, 0.0, passing).abs();
        if wider(&next) > wider(&self) {
            self.offset_m = next.offset_m;
            self.half_width_m = next.half_width_m;
            self.alignment = next.alignment;
        }
        self.rear_m = self.rear_m.min(next.rear_m);
        self.front_m = self.front_m.max(next.front_m);
        self.rss_abreast_m = self.rss_abreast_m.max(next.rss_abreast_m);
        self.max_shift_m = self.max_shift_m.min(next.max_shift_m);
        self.keeps_to_lights |= next.keeps_to_lights;
        self.boxes.extend(next.boxes);
        self
    }
}

/// The four corners of a box: `+along+across, +along-across, -along+across,
/// -along-across`.
pub(crate) fn corners(centre: P2, heading: P2, length: f64, width: f64) -> [P2; 4] {
    crate::rollout::box_corners(centre, heading, [length / 2.0, width / 2.0])
}

/// The nearest stopped vehicle in our corridor, ahead or still alongside
/// (`find_stopped_obstacle`): one whose box reaches across the ego's side,
/// or that holds up an ego driving the route all the same -- beside it
/// `collision_free` could not hold, or perception follows it as a lead (a
/// disc's centre within `lead_capture_half_width_m`) -- so the ego would
/// queue behind it for ever.
///
/// Parked vehicles one after another on the same side, each less than
/// [`PassGeometry::merge_gap_m`] at `speed_mps` on from the last, are one
/// obstacle
/// ([`Obstacle::joined`]), held until the ego's rear is past the last one's
/// front: going round only the first, the shift would be given back into
/// the next. Only a pass `under_way` holds on to vehicles the ego is already
/// past: otherwise one behind it would size a pass that has yet to start.
/// One is found as far ahead as [`PassGeometry::reach_m`] at `speed_mps`.
#[allow(clippy::too_many_arguments)]
pub fn find_stopped_obstacle(
    actors: &[VehicleBox],
    table: &RouteTable,
    station0_m: f64,
    speed_mps: f64,
    under_way: bool,
    geometry: &PassGeometry,
    passing: &Passing,
) -> Option<Obstacle> {
    find_stopped_obstacle_in(
        actors,
        table,
        station0_m,
        speed_mps,
        under_way,
        geometry,
        passing,
        &ShiftRoom::default(),
    )
}

/// [`find_stopped_obstacle`] on a road that leaves the ego `room` to go
/// round in.
#[allow(clippy::too_many_arguments)]
pub fn find_stopped_obstacle_in(
    actors: &[VehicleBox],
    table: &RouteTable,
    station0_m: f64,
    speed_mps: f64,
    under_way: bool,
    geometry: &PassGeometry,
    passing: &Passing,
    room: &ShiftRoom,
) -> Option<Obstacle> {
    find_stopped_obstacle_staged(
        actors,
        table,
        station0_m,
        speed_mps,
        under_way,
        geometry,
        passing,
        room,
        &[],
    )
}

/// [`find_stopped_obstacle_in`] while a staged pass ([`stage_wait_m`]) goes
/// round only the vehicles of `stage`: one that is not of the stage is not
/// joined on to those that are, so the pass lets go of the stage's last
/// one as it would of a lone vehicle, and the next is a pass of its own.
/// With `stage` empty, the same as [`find_stopped_obstacle_in`].
#[allow(clippy::too_many_arguments)]
pub fn find_stopped_obstacle_staged(
    actors: &[VehicleBox],
    table: &RouteTable,
    station0_m: f64,
    speed_mps: f64,
    under_way: bool,
    geometry: &PassGeometry,
    passing: &Passing,
    room: &ShiftRoom,
    stage: &[BoxXY],
) -> Option<Obstacle> {
    let members = stopped_obstacle_members(
        actors, table, station0_m, speed_mps, under_way, geometry, passing, room, stage,
    );
    members
        .into_iter()
        .reduce(|obstacle, next| obstacle.joined(next, geometry, passing))
}

/// The vehicles, one [`Obstacle`] each and nearest first, that
/// [`find_stopped_obstacle_staged`] joins into the obstacle it finds: empty
/// where it finds none. Joined in this order ([`Obstacle::joined`]), any
/// leading run of them is the obstacle a pass round only those would go
/// round.
#[allow(clippy::too_many_arguments)]
pub fn stopped_obstacle_members(
    actors: &[VehicleBox],
    table: &RouteTable,
    station0_m: f64,
    speed_mps: f64,
    under_way: bool,
    geometry: &PassGeometry,
    passing: &Passing,
    room: &ShiftRoom,
    stage: &[BoxXY],
) -> Vec<Obstacle> {
    // Laid out as perception lays out every actor in view.
    let n_discs = shared_disc_count(
        actors.iter().map(|a| [a.length_m, a.width_m]),
        geometry.footprint_max_inflation_m,
    );
    let mut found: Vec<Obstacle> = actors
        .iter()
        .filter(|a| a.speed_mps <= passing.stopped_speed_mps)
        .filter_map(|a| blocking(a, table, geometry, n_discs, room))
        .collect();
    // `sort_by` is stable: of equal rears, the first actor leads.
    found.sort_by(|a, b| a.rear_m.total_cmp(&b.rear_m));
    let shift = |o: &Obstacle| room_shift(o, geometry, 0.0, passing);
    let merge_gap_m = |first: &Obstacle, next: &Obstacle| {
        geometry.merge_gap_m(shift(first), shift(next), speed_mps)
    };
    // Let go of once the ego's rear is past its front.
    let let_go_m = station0_m - geometry.ego_rear_m;
    let held = |o: &Obstacle| o.front_m >= let_go_m;
    // A joined obstacle is parked if the ones joined are.
    let parked = |o: &Obstacle| is_parked(o, geometry, passing);
    // Where a staged pass's vehicles end: the next is not of the stage.
    let staged = |o: &Obstacle| share_a_box(&o.boxes, stage);
    let mut found = found.into_iter().filter(|o| under_way || held(o));
    let Some(first) = found.next() else {
        return Vec::new();
    };
    // The group so far, joined, and the vehicles it stands for.
    let mut obstacle = first.clone();
    let mut members = vec![first];
    for next in found {
        let joins = next.offset_m.signum() == obstacle.offset_m.signum()
            && next.rear_m - obstacle.front_m < merge_gap_m(&obstacle, &next)
            && parked(&obstacle)
            && parked(&next)
            && (staged(&next) || !staged(&obstacle));
        if joins {
            obstacle = obstacle.joined(next.clone(), geometry, passing);
            members.push(next);
        } else if held(&obstacle) {
            break;
        } else {
            obstacle = next.clone();
            members = vec![next];
        }
    }
    let reach = geometry.reach_m(&obstacle, speed_mps, passing);
    if held(&obstacle) && obstacle.rear_m <= station0_m + geometry.ego_front_m + reach {
        members
    } else {
        Vec::new()
    }
}

/// Where the ego's rig can wait, back in its lane, between `first` -- the
/// vehicles a staged pass goes round -- and `next`, the one after them
/// that they would otherwise be joined with ([`Obstacle::joined`]), m along
/// the route: where a pass round `next` waits ([`PassGeometry::hold_back_m`]),
/// or, where that is short of it, where a pass round `first` set out at
/// `speed_mps` has given its shift all back ([`PassGeometry::run_out_m`]);
/// if a pass round `next` setting out from rest there clears it all the
/// way round ([`pass_clears`]). `None` if not: the gap is too short for the
/// ego to get back into its lane between them and out again round `next`,
/// and the two are gone round as one. A staged pass looks over the way
/// round as far as the ego is back in its lane after `first` only, and
/// waits there for the way round `next` (`docs/RULES.md`, passing).
#[allow(clippy::too_many_arguments)]
pub fn stage_wait_m(
    table: &RouteTable,
    first: &Obstacle,
    next: &Obstacle,
    speed_mps: f64,
    geometry: &PassGeometry,
    widen_m: f64,
    passing: &Passing,
) -> Option<f64> {
    let shift = room_shift(first, geometry, widen_m, passing);
    let back_m = first.front_m + geometry.run_out_m(shift, speed_mps);
    let wait_m = back_m.max(next.rear_m - geometry.hold_back_m(next, passing));
    (wait_m + geometry.ego_ahead_m <= next.rear_m
        && pass_clears(table, wait_m, 0.0, next, geometry, 0.0, passing))
    .then_some(wait_m)
}

/// `a`, a stopped vehicle, as an [`Obstacle`] if it is in our corridor
/// ([`find_stopped_obstacle`]), its discs laid out `n_discs` to a vehicle.
fn blocking(
    a: &VehicleBox,
    table: &RouteTable,
    geometry: &PassGeometry,
    n_discs: usize,
    room: &ShiftRoom,
) -> Option<Obstacle> {
    let projected = corners(a.centre, a.heading, a.length_m, a.width_m).map(|c| table.project(c));
    let rear = projected.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let front = projected
        .iter()
        .map(|p| p.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let (centre_s, centre_offset) = table.project(a.centre);
    let near_edge = projected
        .iter()
        .map(|p| p.1.abs())
        .fold(f64::INFINITY, f64::min);
    let low = projected.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let high = projected
        .iter()
        .map(|p| p.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let straddles = low < 0.0 && 0.0 < high;
    let (disc_offsets, _) = disc_layout(a.length_m, a.width_m, n_discs);
    let half_width = projected
        .iter()
        .map(|p| (p.1 - centre_offset).abs())
        .fold(f64::NEG_INFINITY, f64::max);
    let rss_abreast_m = geometry.rss_abreast_m(a.kind);
    let blocks = straddles
        || near_edge < geometry.ego_half_width_m
        || centre_offset.abs() < geometry.abreast_gap_m(half_width, rss_abreast_m)
        || discs_in_lane(
            a.centre,
            a.heading,
            a.length_m,
            a.width_m,
            &disc_offsets,
            a.heading_unknown,
            table,
            geometry.lead_capture_half_width_m,
        );
    if !blocks {
        return None;
    }
    let (ahead_s, _) = table.project([a.centre[0] + a.heading[0], a.centre[1] + a.heading[1]]);
    Some(Obstacle {
        rear_m: rear,
        front_m: front,
        offset_m: centre_offset,
        half_width_m: half_width,
        boxes: vec![(a.centre, a.heading, a.length_m, a.width_m)],
        // An unknown heading is never taken for one along the lane: the
        // stand-in would make it parked, and passable, by how the road
        // happens to lie.
        alignment: if a.heading_unknown {
            0.0
        } else {
            (ahead_s - centre_s).abs().min(1.0)
        },
        rss_abreast_m,
        // Gone round on the side away from its centre: the right of one
        // on the left.
        max_shift_m: room.over(
            rear - geometry.ego_ahead_m,
            front + geometry.ego_behind_m,
            centre_offset < 0.0,
        ),
        keeps_to_lights: a.kind.keeps_to_lights(),
    })
}

/// What the passing rules read of the past: `(time_s, blocked, parked,
/// red)` per policy step, newest last.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PassingHistory {
    pub entries: VecDeque<(f64, bool, bool, bool)>,
}

impl PassingHistory {
    pub fn record(&mut self, time_s: f64, blocked: bool, parked: bool, red: bool, keep_s: f64) {
        self.entries.push_back((time_s, blocked, parked, red));
        while self
            .entries
            .front()
            .is_some_and(|e| e.0 < time_s - keep_s - 1.0)
        {
            self.entries.pop_front();
        }
    }
}

/// The `[n_samples, 5]` signal for one candidate (`passing_signal`): sample
/// `k` holds the newest entry at or before `now_s - k * sample_s`; a time
/// before the oldest entry reads as not blocked.
pub fn passing_signal(
    history: &PassingHistory,
    now_s: f64,
    candidate: bool,
    passing_now: bool,
    passing: &Passing,
) -> Signal<f64> {
    let gate = passing.gate;
    let flag = |on: bool| if on { gate } else { -gate };
    let n = passing.n_samples();
    let mut signal = Signal::<f64>::filled(n, pcol::N_COLUMNS, -gate);
    let times: Vec<f64> = history.entries.iter().map(|e| e.0).collect();
    for k in 0..n {
        let at = now_s - k as f64 * passing.sample_s + 1e-6;
        let count = times.partition_point(|t| *t <= at);
        if count == 0 {
            continue;
        }
        let (_, blocked, parked, red) = history.entries[count - 1];
        signal.set(k, pcol::BLOCKED, flag(blocked));
        signal.set(k, pcol::PARKED, flag(parked));
        signal.set(k, pcol::RED, flag(red));
    }
    for k in 0..n {
        signal.set(k, pcol::PASS, flag(candidate));
        signal.set(k, pcol::PASSING, flag(passing_now));
    }
    signal
}

/// Whether the passing rules are better satisfied by passing than by
/// staying, and both scores, `(stay, go)`; a tie keeps `passing_now`
/// (`choose_pass`).
pub fn choose_pass(
    rules: &RuleSet,
    history: &PassingHistory,
    now_s: f64,
    passing_now: bool,
    passing: &Passing,
) -> (bool, (f64, f64)) {
    let score = |candidate| {
        rules.spec_robustness(&passing_signal(
            history,
            now_s,
            candidate,
            passing_now,
            passing,
        ))
    };
    let stay = score(false);
    let go = score(true);
    if go == stay {
        return (passing_now, (stay, go));
    }
    (go > stay, (stay, go))
}

/// How long a pass has to have stood still before it widens its shift, s:
/// the passing rules have already waited `Passing::wait_s` to commit to it.
pub(crate) const STALL_WAIT_S: f64 = 1.0;

/// How fast a stalled pass widens its shift, m/s.
pub(crate) const STALL_WIDEN_MPS: f64 = 0.5;

/// The ego as passing sees it, from the config alone: its box, which
/// `collision_free` judges it by (`rollout::clearance`).
#[derive(Clone, Debug, PartialEq)]
pub struct PassGeometry {
    /// Half the ego's width, m.
    pub ego_half_width_m: f64,
    /// Rig origin to the front and to the rear bumper, m.
    pub ego_front_m: f64,
    pub ego_rear_m: f64,
    /// How far ahead of and behind the rig origin `collision_free` keeps
    /// the ego's box from anything: its bumpers and the clearance, m.
    pub ego_ahead_m: f64,
    pub ego_behind_m: f64,
    /// The clearance `collision_free` keeps from every actor
    /// ([`crate::config::Limits::clearance_m`]), m.
    pub collision_margin_m: f64,
    /// How much further `collision_free` keeps from a road user standing
    /// beside the ego, the ego moving straight on, for the RSS lateral safe
    /// distance, by kind ([`RoadUserKind::ALL`]'s order): 0 for a kind with
    /// no lateral bounds given ([`crate::road_users::RoadUsers`]), m.
    pub rss_abreast_by_kind_m: [f64; RoadUserKind::ALL.len()],
    pub footprint_max_inflation_m: f64,
    pub lead_capture_half_width_m: f64,
    /// The limits a move across is laid out within ([`taper_m`]): the
    /// tightest the specification lets the ego turn, 1/m (`None`: no
    /// bound), and its wheels' steering (`None`: not given) -- the ego
    /// turns no tighter than either at the speed
    /// ([`PassGeometry::max_curvature_at`]) -- the lateral acceleration
    /// `comfort` allows, m/s^2, and the acceleration `makes_progress` paces
    /// the ego at, m/s^2.
    pub max_curvature_per_m: Option<f64>,
    pub steering: Option<Plant>,
    pub max_lat_accel_mps2: f64,
    pub pace_accel_mps2: f64,
    /// `Limits::stopping_terms`: a comfortable stop from `v` takes
    /// `v^2 / 2 brake + v ramp`, m.
    pub stop_brake_mps2: f64,
    pub stop_ramp_s: f64,
    /// How far apart along the route [`pass_clears`] looks at the ego's
    /// box: where `collision_free` judges a plan creeping round, one row of
    /// the horizon at `creep_speed_mps` apart, m.
    pub crawl_step_m: f64,
}

impl PassGeometry {
    pub fn new(config: &StlDriverConfig) -> PassGeometry {
        let limits = &config.limits;
        PassGeometry {
            ego_half_width_m: limits.ego_width_m / 2.0,
            ego_front_m: limits.ego_front_m(),
            ego_rear_m: limits.ego_rear_m(),
            ego_ahead_m: limits.ego_front_m() + limits.clearance_m(),
            ego_behind_m: limits.ego_rear_m() + limits.clearance_m(),
            collision_margin_m: limits.clearance_m(),
            rss_abreast_by_kind_m: RoadUserKind::ALL.map(|kind| rss_abreast_m(config, kind)),
            footprint_max_inflation_m: limits.footprint_max_inflation_m,
            lead_capture_half_width_m: limits.lead_capture_half_width_m,
            max_curvature_per_m: limits.max_curvature_per_m,
            steering: config.steering.plant(),
            max_lat_accel_mps2: limits.max_lat_accel_mps2,
            pace_accel_mps2: limits.pace_accel_mps2,
            stop_brake_mps2: limits.stopping_terms().0,
            stop_ramp_s: limits.stopping_terms().1,
            crawl_step_m: limits.creep_speed_mps * config.horizon.step_s,
        }
    }

    /// The tightest the ego may turn at `speed_mps`, 1/m: the less of the
    /// specification's bound and its wheels' at the speed
    /// (`StlDriverConfig::max_curvature_at`); infinite with neither.
    pub fn max_curvature_at(&self, speed_mps: f64) -> f64 {
        crate::steering::max_curvature_at(
            self.max_curvature_per_m,
            self.steering.as_ref(),
            speed_mps,
        )
    }

    /// How far the ego travels moving `across_m` sideways, setting out at
    /// `speed_mps` ([`taper_m`]), turning no tighter than it may at the
    /// speed it has reached by the taper's end -- the fastest along it, and
    /// where its wheels have the least lock -- and with its wheels given
    /// ([`PassGeometry::steering`]), changing its curvature no faster than
    /// they turn ([`rate_bounded_taper_m`]), at the rising rate with the
    /// least lock along the taper.
    /// The length and that speed are found together, the length growing
    /// (and the bounds tightening) step by step until neither moves, m.
    pub fn taper_m(&self, across_m: f64, speed_mps: f64) -> f64 {
        let v = speed_mps.max(0.0);
        let across = across_m.abs();
        let length_at = |end_speed: f64| {
            let shape = taper_m(
                across_m,
                speed_mps,
                self.max_curvature_at(end_speed),
                self.max_lat_accel_mps2,
                self.pace_accel_mps2,
            );
            shape.max(self.steering.as_ref().map_or(0.0, |p| {
                let k_rate = p.curvature_rate(p.least_authority(v, end_speed), true);
                rate_bounded_taper_m(across, v, self.pace_accel_mps2, k_rate, shape)
            }))
        };
        let mut length = length_at(v);
        for _ in 0..64 {
            let end_speed = (v * v + 2.0 * self.pace_accel_mps2 * length).sqrt();
            let longer = length_at(end_speed).max(length);
            if longer - length <= longer * 1e-12 {
                return longer;
            }
            length = longer;
        }
        length
    }

    /// The shortest a move `across_m` sideways can be at all: at a crawl,
    /// turning as tightly as the ego can at rest ([`taper_m`] at rest, its
    /// curvature bound alone), m.
    pub fn tightest_taper_m(&self, across_m: f64) -> f64 {
        (across_m.abs() * TAPER_CURVE_PEAK / self.max_curvature_at(0.0)).sqrt()
    }

    /// Room a comfortable stop from `speed_mps` takes, m
    /// (`Limits::stopping_distance_m`).
    pub fn stopping_m(&self, speed_mps: f64) -> f64 {
        let v = speed_mps.max(0.0);
        v * v / (2.0 * self.stop_brake_mps2) + v * self.stop_ramp_s
    }

    /// How much further across than its half width the ego's box reaches
    /// from the rig turned to any heading: a corner, at most
    /// `hypot(max(front, rear), half width)` from the rig, m. The most a
    /// bend beside an obstacle can ask a pass to widen by
    /// ([`least_clearing_widen`]).
    pub fn turned_reach_m(&self) -> f64 {
        self.ego_front_m
            .max(self.ego_rear_m)
            .hypot(self.ego_half_width_m)
            - self.ego_half_width_m
    }

    /// How far behind `obstacle`'s rear the ego's rig waits while a pass
    /// round it is pending: where a pass setting out from rest still takes
    /// its whole shift on before the ego's box comes within
    /// `collision_margin_m` of it, m ([`PassGeometry::lead_in_m`] at rest).
    pub fn hold_back_m(&self, obstacle: &Obstacle, passing: &Passing) -> f64 {
        let shift = room_shift(obstacle, self, 0.0, passing);
        self.lead_in_m(shift, 0.0)
    }

    /// How a pass of `shift_m` from the ego's lane can set out, going at
    /// `speed_mps` with `room_m` between the ego's rig and where its box
    /// would come within `collision_margin_m` of the obstacle's rear
    /// (`obstacle.rear_m - ego_ahead_m - station0_m`), judged by whether
    /// each way of doing it fits:
    ///
    /// * [`SetOut::AtSpeed`]: the shift taken on at this speed fits
    ///   ([`PassGeometry::taper_m`]);
    /// * [`SetOut::StopFirst`]: it does not, but a comfortable stop
    ///   ([`PassGeometry::stopping_m`]) leaves room for the shift from rest
    ///   at the tightest the ego turns ([`PassGeometry::tightest_taper_m`]);
    /// * [`SetOut::Neither`]: neither fits.
    ///
    /// Passing at speed is the first choice where it fits: stopping where
    /// the shift could be taken on at speed would hold the ego up for
    /// nothing.
    pub fn set_out(&self, room_m: f64, shift_m: f64, speed_mps: f64) -> SetOut {
        if room_m >= self.taper_m(shift_m, speed_mps) {
            SetOut::AtSpeed
        } else if room_m - self.stopping_m(speed_mps) >= self.tightest_taper_m(shift_m) {
            SetOut::StopFirst
        } else {
            SetOut::Neither
        }
    }

    /// How far ahead of the ego's front `obstacle` blocks us, going at
    /// `speed_mps`: `passing.reach_m`, or, farther, as far as the ego needs
    /// to stop comfortably where a pass round it waits
    /// ([`PassGeometry::hold_back_m`]), m.
    pub fn reach_m(&self, obstacle: &Obstacle, speed_mps: f64, passing: &Passing) -> f64 {
        let hold = self.hold_back_m(obstacle, passing) - self.ego_front_m;
        passing.reach_m.max(self.stopping_m(speed_mps) + hold)
    }

    /// How far apart across the route the ego's centreline and the centre of
    /// an actor whose box reaches `half_width_m` across must be, abreast,
    /// for `collision_free` to hold: the two boxes' half widths and
    /// `collision_margin_m` between their sides.
    pub fn abreast_gap_m(&self, half_width_m: f64, rss_abreast_m: f64) -> f64 {
        self.ego_half_width_m + half_width_m + (self.collision_margin_m + rss_abreast_m)
    }

    /// How much further than the clearance `collision_free` keeps from a
    /// road user of `kind` standing beside the ego, m.
    pub fn rss_abreast_m(&self, kind: RoadUserKind) -> f64 {
        // `RoadUserKind::ALL` lists the kinds in their declared order.
        self.rss_abreast_by_kind_m[kind as usize]
    }

    /// How far before an obstacle's rear a pass of `shift_m` setting out
    /// at `speed_mps` starts to take its shift on ([`pass_offsets`]): its
    /// taper, and the ego's box `collision_margin_m` clear of the obstacle,
    /// m.
    pub fn lead_in_m(&self, shift_m: f64, speed_mps: f64) -> f64 {
        self.ego_ahead_m + self.taper_m(shift_m, speed_mps)
    }

    /// How far past an obstacle's front a pass of `shift_m` at `speed_mps`
    /// has given its shift all back ([`pass_offsets`]): the ego's box
    /// clear of it, and a taper, m.
    pub fn run_out_m(&self, shift_m: f64, speed_mps: f64) -> f64 {
        self.ego_behind_m + self.taper_m(shift_m, speed_mps)
    }

    /// The least gap between two stopped vehicles one after the other, gone
    /// round at `speed_mps` with shifts `first_m` and `next_m`, that a pass
    /// round the first gives its shift back in and a pass round the second
    /// takes it on again ([`pass_offsets`]), m.
    pub fn merge_gap_m(&self, first_m: f64, next_m: f64, speed_mps: f64) -> f64 {
        self.run_out_m(first_m, speed_mps) + self.lead_in_m(next_m, speed_mps)
    }
}

/// How far the ego travels moving `across_m` sideways along the shape a
/// pass lays its shift out in ([`taper_share`]), setting out at `speed_mps`
/// and speeding up at `pace_accel_mps2` all the way, m. The offset
/// `A S(s / L)` has curvature `A S''(u) / L^2`, peaking at
/// `A K / L^2`, `K` [`TAPER_CURVE_PEAK`]. It turns no tighter than
/// `max_curvature_per_m` (no bound if infinite), and at the speed it has
/// reached by its end its lateral acceleration is within
/// `max_lat_accel_mps2`: `L >= sqrt(A K / k)` and
/// `A K (v^2 + 2 a L) <= a_lat L^2`.
pub fn taper_m(
    across_m: f64,
    speed_mps: f64,
    max_curvature_per_m: f64,
    max_lat_accel_mps2: f64,
    pace_accel_mps2: f64,
) -> f64 {
    let across = across_m.abs();
    if across == 0.0 {
        return 0.0;
    }
    let k = TAPER_CURVE_PEAK;
    let tightest = (across * k / max_curvature_per_m).sqrt();
    let v = speed_mps.max(0.0);
    let b = across * k * pace_accel_mps2;
    let comfortable =
        (b + (b * b + max_lat_accel_mps2 * across * k * v * v).sqrt()) / max_lat_accel_mps2;
    tightest.max(comfortable)
}

/// The share of a move across made `u` of the way along it, `u` in
/// `[0, 1]`: the path the plans drive ([`crate::rollout::kinematics`]) set
/// out from the lane, along it and not turning, and settled at the shift,
/// along the route and not turning -- the sextic Bezier whose first three
/// control points are 0 and last four 1, `S(u) = sum_{i=3}^{6} C(6, i) u^i
/// (1 - u)^(6 - i)`. Its curvature starts and ends at 0, so a pass asks the
/// wheels to turn from where they are, not to step to a lock.
pub fn taper_share(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let q = 1.0 - u;
    let u3 = u * u * u;
    20.0 * u3 * q * q * q + 15.0 * u3 * u * q * q + 6.0 * u3 * u * u * q + u3 * u * u * u
}

/// [`taper_share`]'s slope, `S'(u) = 60 u^2 (1 - u)^3`.
fn taper_share_slope(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let q = 1.0 - u;
    60.0 * u * u * q * q * q
}

/// The largest `|S''(u)|` of [`taper_share`]: `S'' = 60 u (1 - u)^2 (2 - 5 u)`
/// peaks where `S''' = 60 (1 - u) (2 - 16 u + 20 u^2)` is 0, at
/// `u = (4 - sqrt 6) / 10`: 8.13 (the half cosine's was `pi^2 / 2`).
pub const TAPER_CURVE_PEAK: f64 = {
    // sqrt(6) to f64 precision: a const cannot take a square root.
    let u = (4.0 - 2.449_489_742_783_178) / 10.0;
    60.0 * u * (1.0 - u) * (1.0 - u) * (2.0 - 5.0 * u)
};

/// [`taper_share`]'s third derivative, `S'''(u) = 60 (1 - u) (2 - 16 u +
/// 20 u^2)`: the curvature changes by `A S''' / L^3` per metre along it.
fn taper_share_third(u: f64) -> f64 {
    60.0 * (1.0 - u) * (2.0 - 16.0 * u + 20.0 * u * u)
}

/// Where along a taper its curvature's rate is looked at
/// ([`rate_bounded_taper_m`]), as shares of it.
const TAPER_RATE_SAMPLES: usize = 400;

/// The shortest taper of `across_m`, from `length_m` on, along which the
/// curvature changes no faster than `curvature_rate` (1/(m s)) setting out
/// at `speed_mps` and speeding up at `pace_accel_mps2`: at `u` of the way
/// the ego is going `sqrt(v^2 + 2 a u L)`, and the curvature changes at
/// that speed times `A |S'''(u)| / L^3`. Its largest over the taper
/// shrinks as the taper grows; found by doubling, then bisecting to a part
/// in 10^9, m.
fn rate_bounded_taper_m(
    across_m: f64,
    speed_mps: f64,
    pace_accel_mps2: f64,
    curvature_rate: f64,
    length_m: f64,
) -> f64 {
    let keeps = |length: f64| {
        (0..=TAPER_RATE_SAMPLES).all(|i| {
            let u = i as f64 / TAPER_RATE_SAMPLES as f64;
            let v = (speed_mps * speed_mps + 2.0 * pace_accel_mps2 * u * length).sqrt();
            v * across_m * taper_share_third(u).abs() / length.powi(3) <= curvature_rate
        })
    };
    if length_m <= 0.0 {
        return length_m;
    }
    crate::rollout::double_then_bisect(length_m, keeps, usize::MAX, 1e-9)
        .expect("the curvature's rate shrinks as the taper grows")
}

/// How far a box distance worked out along a pass may part from the same
/// gap reckoned across the route, m: the last bits of the rounding, not a
/// margin. Abreast of an obstacle the shift keeps `collision_margin_m`
/// between the boxes exactly ([`pass_shift`]), which the box distance at
/// the rig placed by the route table reads a few ulps short.
pub const BOX_ROUNDING_M: f64 = 1e-9;

/// How a pass can set out from the ego's lane ([`PassGeometry::set_out`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetOut {
    /// Now, at the ego's speed.
    AtSpeed,
    /// Once the ego has stopped short of the obstacle, from rest.
    StopFirst,
    /// Neither fits: the ego stops as it can, short of the obstacle, and
    /// `collision_free` judges whether a pass from there gets by.
    Neither,
}

/// [`PassGeometry::rss_abreast_m`]: the RSS lateral safe distance from a road
/// user of `kind` at rest beside an ego moving straight on; 0 for a kind
/// with no lateral bounds given.
fn rss_abreast_m(config: &StlDriverConfig, kind: RoadUserKind) -> f64 {
    use crate::road_users::{lateral_stop_s, lateral_travel_m, rss_lateral_m};
    let limits = &config.limits;
    let rho = limits.rss_response();
    let bound = limits.max_lat_accel_mps2;
    let ego = lateral_travel_m(0.0, bound, bound, rho);
    let beyond = lateral_stop_s(0.0, bound, bound, rho);
    config.road_users.of(kind).lateral().map_or(0.0, |other| {
        rss_lateral_m(ego, other.travel_m(0.0, rho, beyond))
    })
}

/// How far sideways to go round `obstacle`, positive left, unclipped
/// (`pass_shift`): the ego's centreline keeps from its centre the larger of
/// what `collision_free` needs and
/// `side_margin_m` between the two boxes' sides -- the least edge-to-edge
/// gap of a pass -- and `widen_m` more (a stalled pass's widening). Both
/// are reckoned on the same boxes, the ego's and the obstacle's: the gap
/// between their sides is the larger of `side_margin_m` and
/// `collision_margin_m`, and nothing else.
pub fn pass_shift(
    obstacle: &Obstacle,
    geometry: &PassGeometry,
    widen_m: f64,
    passing: &Passing,
) -> f64 {
    let boxes = geometry.ego_half_width_m + obstacle.half_width_m + passing.side_margin_m;
    let collision = geometry.abreast_gap_m(obstacle.half_width_m, obstacle.rss_abreast_m);
    let gap = boxes.max(collision) + widen_m;
    if obstacle.offset_m >= 0.0 {
        // Parked on the left: go round it on the right.
        return (obstacle.offset_m - gap).min(0.0);
    }
    (obstacle.offset_m + gap).max(0.0)
}

/// [`pass_shift`], cut back to the room the road leaves beside `obstacle`
/// ([`Obstacle::max_shift_m`]).
pub fn room_shift(
    obstacle: &Obstacle,
    geometry: &PassGeometry,
    widen_m: f64,
    passing: &Passing,
) -> f64 {
    pass_shift(obstacle, geometry, widen_m, passing)
        .clamp(-obstacle.max_shift_m, obstacle.max_shift_m)
}

/// Whether `obstacle` is parked: off the centre of the lane, along it, and
/// passable within the room the road leaves beside it (`is_parked`).
/// Passable is the ego's box abreast of it, the shift cut back to that room,
/// keeping `collision_margin_m` from its box -- the floor `collision_free`
/// holds every plan to. What a shift asks for beyond that (the side margin,
/// the RSS distance abreast) the road may cut back, as
/// [`crate::road::offsets_on_road`] cuts a pass back, and `collision_free`
/// judges the plans that drive it.
pub fn is_parked(obstacle: &Obstacle, geometry: &PassGeometry, passing: &Passing) -> bool {
    let shift = room_shift(obstacle, geometry, 0.0, passing);
    let abreast =
        (obstacle.offset_m - shift).abs() - geometry.ego_half_width_m - obstacle.half_width_m;
    obstacle.aside() >= passing.aside_m
        && obstacle.alignment.abs() >= passing.aligned_deg.to_radians().cos()
        && abreast >= geometry.collision_margin_m - BOX_ROUNDING_M
}

/// How often over its horizon [`way_round_is_clear`] looks, s.
const WAY_ROUND_STEP_S: f64 = 0.5;

/// Where a pass round `obstacle` has the ego back in its lane, m: once its
/// rear is past the obstacle's front, where [`find_stopped_obstacle`] lets
/// go of it, and the plans' lateral offset has settled onto the route again
/// over as far as a plan settles it at the speed the ego has there
/// ([`crate::rollout::offset_settle_at_m`]) -- the ego at `speed_mps` now,
/// speeding up towards `target_speed_mps` as fast as a plan may go
/// ([`PassSweep::reach_m`]'s motion), so no sooner than it can be.
/// Reckoned at the cruise speed whatever the speed (44 m at 11.1 m/s), a
/// pass from rest round a pedestrian, let go of at a walking pace or
/// little more and back in its lane in a few metres, was taken to keep the
/// ego out of it several seconds longer than it is, and waited for good
/// for a sight of the road beyond what the runtime reports
/// ([`PassSweep::sight_needed_m`]). Never behind `station0_m`, the station
/// of the ego's rig now.
pub fn pass_back_m(
    config: &StlDriverConfig,
    geometry: &PassGeometry,
    station0_m: f64,
    obstacle: &Obstacle,
    speed_mps: f64,
    target_speed_mps: f64,
) -> f64 {
    let let_go_m = (obstacle.front_m + geometry.ego_rear_m).max(station0_m);
    let limits = &config.limits;
    let top_mps = target_speed_mps.max(0.0) + limits.speed_tolerance_mps;
    let speed0_mps = speed_mps.max(0.0);
    let accel_mps2 = limits.plan_accel_envelope().1;
    let there_mps = (speed0_mps * speed0_mps + 2.0 * accel_mps2 * (let_go_m - station0_m))
        .sqrt()
        .min(top_mps.max(speed0_mps));
    let_go_m + crate::rollout::offset_settle_at_m(config, there_mps)
}

/// How long and how far a move across into the next lane keeps the ego in
/// that lane before it is back out of the way, from `station0_m` to
/// `back_m` (`docs/RULES.md`, passing): what [`way_round_is_clear`] has to
/// look over. A pass round a stopped vehicle ends at [`pass_back_m`]; the
/// sweep itself knows nothing of the vehicle, and serves a lane change the
/// same way (#3563).
///
/// The time to get to `back_m` is reckoned as `makes_progress` paces the
/// ego: speeding up from its speed at `pace_accel_mps2` to the target speed
/// (never below `creep_speed_mps`) and holding it
/// ([`crate::rollout::ramp_time_s`]) -- plus one plan horizon: until it is
/// back, its plans see what comes within that horizon, and an ego still
/// out of its lane stops for it there rather than get back. How far the
/// ego can have got by a time is reckoned the other way, as fast as a plan
/// may go: speeding up at the plan envelope's highest acceleration to
/// `speed_tolerance_mps` over the target.
///
/// Only road users the runtime reports are looked at. Where the runtime
/// says how far it reports them ([`Sight`]), the road beyond is not taken
/// for empty: [`PassSweep::sight_needed_m`] is how far ahead the sweep has
/// to see, and [`way_round_is_clear`] holds a pass that needs more
/// (`docs/RULES.md`, #3721).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassSweep {
    /// Station of the ego's rig now, and where it is back in its lane, m.
    pub station0_m: f64,
    pub back_m: f64,
    /// How long until the ego is back in its lane, and a plan horizon on, s.
    pub horizon_s: f64,
    speed0_mps: f64,
    top_mps: f64,
    accel_mps2: f64,
}

impl PassSweep {
    pub fn new(
        config: &StlDriverConfig,
        station0_m: f64,
        back_m: f64,
        speed_mps: f64,
        target_speed_mps: f64,
    ) -> PassSweep {
        let limits = &config.limits;
        // Two motions, on purpose: the time out of the lane at the pace the
        // ego is expected to keep (slow, so long), the reach by a time as
        // fast as a plan may go (so far) -- each the cautious end.
        let pace_mps = target_speed_mps.max(limits.creep_speed_mps);
        let envelope_mps = target_speed_mps.max(0.0) + limits.speed_tolerance_mps;
        let horizon_s = crate::rollout::ramp_time_s(
            speed_mps.clamp(0.0, pace_mps),
            pace_mps,
            limits.pace_accel_mps2,
            back_m - station0_m,
        ) + config.horizon.duration_s();
        PassSweep {
            station0_m,
            back_m,
            horizon_s,
            speed0_mps: speed_mps.clamp(0.0, envelope_mps),
            top_mps: envelope_mps,
            accel_mps2: limits.plan_accel_envelope().1,
        }
    }

    /// The farthest along the route the ego's rig can be `t_s` from now,
    /// out of its lane, m.
    pub fn reach_m(&self, t_s: f64) -> f64 {
        let ahead =
            crate::rollout::ramp_distance_m(self.speed0_mps, self.top_mps, self.accel_mps2, t_s);
        (self.station0_m + ahead).min(self.back_m)
    }

    /// How far ahead of the ego's rig, along the route, the road has to be
    /// seen for this sweep to judge the way round, m: where an unseen road
    /// user ([`UNSEEN_HALF_LENGTH_M`]) coming the other way at
    /// `unseen_speed_mps` would have to be now not to come within
    /// `collision_margin_m` of the band's far end ([`PassSweep::reach_m`]
    /// and the ego's front) within [`PassSweep::horizon_s`]. One nearer is
    /// forecast in the band, as a reported one would be, by
    /// [`way_round_is_clear`].
    ///
    /// With the default settings, from rest just behind a parked car, it is
    /// about `53 m + 12.3 s x unseen_speed_mps`: 225 m at 13.9 m/s.
    pub fn sight_needed_m(&self, geometry: &PassGeometry, unseen_speed_mps: f64) -> f64 {
        let far_m = self.reach_m(self.horizon_s) + geometry.ego_ahead_m;
        far_m - self.station0_m
            + geometry.collision_margin_m
            + UNSEEN_HALF_LENGTH_M
            + unseen_speed_mps.max(0.0) * self.horizon_s
    }

    /// How far behind the ego's rig, along the route, the road has to be
    /// seen for this sweep to judge the way round into a lane that runs the
    /// route's way ([`LaneBeside::Same`]), m: where an unseen road user
    /// ([`UNSEEN_HALF_LENGTH_M`]) coming up behind in it at
    /// `unseen_speed_mps` would have to be now not to come within
    /// `collision_margin_m` of the band's back end (the ego's rear where it
    /// is now) within [`PassSweep::horizon_s`]. The back end stays where it
    /// is, as [`way_round_is_clear`] holds it (a pass may stop out in the
    /// next lane), so the ego's own speed is not taken off the closing
    /// speed: the unseen road user closes at its whole speed.
    ///
    /// With the default settings, from rest just behind a parked car, it is
    /// the ego's rear overhang, the clearance and half a car plus
    /// `12.3 s x unseen_speed_mps`: about 176 m at 13.9 m/s, where ahead
    /// ([`PassSweep::sight_needed_m`]) it is about 225 m.
    pub fn sight_behind_m(&self, geometry: &PassGeometry, unseen_speed_mps: f64) -> f64 {
        geometry.ego_behind_m
            + geometry.collision_margin_m
            + UNSEEN_HALF_LENGTH_M
            + unseen_speed_mps.max(0.0) * self.horizon_s
    }

    /// How far along the route the band the ego sweeps reaches, back end
    /// and far end, m: from its rear where it is now to its front as far
    /// as it can have got by [`PassSweep::horizon_s`] -- the stretch the
    /// lane beside is read over ([`runs_the_route_way`]).
    pub fn band_m(&self, geometry: &PassGeometry) -> (f64, f64) {
        (
            self.station0_m - geometry.ego_behind_m,
            self.reach_m(self.horizon_s) + geometry.ego_ahead_m,
        )
    }
}

/// Half the length of the road user [`PassSweep::sight_needed_m`] imagines
/// just beyond the runtime's actor range, m: a 5 m car's. The range is
/// reckoned to a road user's centre, as the runtime filters them
/// (`actor_horizon_m`).
pub const UNSEEN_HALF_LENGTH_M: f64 = 2.5;

/// Which way the lane beside the route runs, as the map relates the two
/// (`StepInput::lanes_beside`): the route's way -- a lanelet sharing the
/// bound with the route's the same way round, Lanelet2's left/right -- or
/// the other way, one sharing it inverted (or a lanelet that may be driven
/// either way). Where the map says neither, nothing is known of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LaneBeside {
    Same,
    Opposite,
}

/// Whether the lane on `side` of the route (positive left) runs the
/// route's way all along `from_m` to `to_m`, as `beside` says (one
/// `[left, right]` per route waypoint, the waypoints at `stations_m`):
/// every waypoint there says so, and so do the last one before it and the
/// first one past it, between which the stretch lies (the route starts
/// level with the ego, so behind its first waypoint the first one says).
/// Anything else -- `beside` of another length, a waypoint saying the other
/// way or nothing, a route that ends short of `to_m`, no side (`side` 0)
/// -- is not known to be such a lane.
pub fn runs_the_route_way(
    beside: &[[Option<LaneBeside>; 2]],
    stations_m: &[f64],
    side: f64,
    from_m: f64,
    to_m: f64,
) -> bool {
    if beside.is_empty() || beside.len() != stations_m.len() || side == 0.0 || side.is_nan() {
        return false;
    }
    let k = if side > 0.0 { 0 } else { 1 };
    let first = stations_m.iter().rposition(|s| *s <= from_m).unwrap_or(0);
    let last = stations_m
        .iter()
        .position(|s| *s >= to_m)
        .unwrap_or(stations_m.len() - 1);
    // A route that ends short of the stretch does not say what lies past it.
    stations_m[last] >= to_m && (first..=last).all(|i| beside[i][k] == Some(LaneBeside::Same))
}

/// How far the runtime reports road users, and how fast one it does not
/// report may come (#3721): the road beyond `range_m` is not known to be
/// empty, so it may hold one at `unseen_speed_mps` -- the posted limit,
/// or, where the road gives none, the fastest the driver would itself go
/// without one ([`StlDriverConfig::unseen_traffic_speed_mps`]). Into a
/// lane not known to run the route's way, it is one coming the other way;
/// into one that does (`same_way`), where one coming the other way may not
/// lawfully be, one coming up behind in it ([`Sight::needed_m`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight {
    /// How far from the ego road users are reported, m
    /// (`StepInput::actor_range_m`).
    pub range_m: f64,
    /// How fast an unseen road user is taken to come, m/s.
    pub unseen_speed_mps: f64,
    /// Whether the lane the way round moves into runs the route's way all
    /// along the band ([`runs_the_route_way`]).
    pub same_way: bool,
}

impl Sight {
    /// How far the road `sweep` needs to see, m. Into a lane not known to
    /// run the route's way: ahead, for an unseen road user coming the
    /// other way ([`PassSweep::sight_needed_m`]). Into one that does: the
    /// farther of behind, for one coming up behind in it at the unseen
    /// speed ([`PassSweep::sight_behind_m`]), and ahead, for one going the
    /// route's way there, which moves on at a speed of 0 or more and so
    /// comes no nearer the band than one standing (`sight_needed_m` at 0).
    pub fn needed_m(&self, sweep: &PassSweep, geometry: &PassGeometry) -> f64 {
        if self.same_way {
            sweep
                .sight_behind_m(geometry, self.unseen_speed_mps)
                .max(sweep.sight_needed_m(geometry, 0.0))
        } else {
            sweep.sight_needed_m(geometry, self.unseen_speed_mps)
        }
    }

    /// Whether the road `sweep` needs to see ([`Sight::needed_m`]) is
    /// within the range.
    pub fn covers(&self, sweep: &PassSweep, geometry: &PassGeometry) -> bool {
        self.needed_m(sweep, geometry) <= self.range_m
    }
}

/// The band [`way_round_is_clear`] keeps traffic out of, and the times it
/// looks at.
struct WayRound {
    side: f64,
    here_m: f64,
    ego_m: f64,
    margin_m: f64,
    /// Across, from where the ego is towards the side it moves to, m.
    swept_m: f64,
    /// Along the route from; to, by each time looked at: `(t, to)`.
    from_m: f64,
    steps: Vec<(f64, f64)>,
    /// How fast the band's back end moves on along the route, m/s: 0 for
    /// a pass, which may stop out in the next lane; the ego's speed for a
    /// lane change ([`way_across_is_clear`]).
    trail_mps: f64,
    /// How far from the rig a point in the band can be, its own extent
    /// aside, m.
    reach_m: f64,
    /// How much further off the band a road user coming the other way is
    /// still in it, m ([`Passing::oncoming_gap_m`]).
    oncoming_gap_m: f64,
}

impl WayRound {
    fn new(
        table: &RouteTable,
        here_m: f64,
        shift_m: f64,
        sweep: &PassSweep,
        geometry: &PassGeometry,
        trail_mps: f64,
    ) -> WayRound {
        // Towards where the ego moves: the side of the shift for a pass,
        // set out on from its lane; the side of the route for a lane change,
        // from beside it.
        let side = (shift_m - here_m).signum();
        let ego_m = geometry.ego_half_width_m;
        let margin_m = geometry.collision_margin_m;
        let swept_m = side * (shift_m - here_m) + ego_m;
        let from_m = sweep.station0_m - geometry.ego_behind_m;
        let horizon_s = sweep.horizon_s;
        let n = (horizon_s / WAY_ROUND_STEP_S).ceil() as usize;
        let steps: Vec<(f64, f64)> = (0..=n)
            .map(|k| {
                let t = (k as f64 * WAY_ROUND_STEP_S).min(horizon_s);
                (t, sweep.reach_m(t) + geometry.ego_ahead_m)
            })
            .collect();
        let to_m = steps.iter().fold(f64::NEG_INFINITY, |m, s| m.max(s.1));
        // A point the band holds projects within this of the ego's station
        // along the route, the table's polyline no longer than its
        // stations, and at most this far off the route square to an
        // interpolated tangent -- twice which bounds its true distance off
        // the polyline for any turn under 60 degrees a grid step.
        let along = (sweep.station0_m - from_m).max(to_m - sweep.station0_m) + margin_m;
        let across = here_m.abs() + swept_m + margin_m;
        let rig = table.lookup(sweep.station0_m).0;
        WayRound {
            side,
            here_m,
            ego_m,
            margin_m,
            swept_m,
            from_m,
            steps,
            trail_mps,
            reach_m: along + 2.0 * across + rig[0].hypot(rig[1]),
            oncoming_gap_m: 0.0,
        }
    }

    /// The band, a road user coming the other way in it within `gap_m`
    /// further of it.
    fn with_oncoming_gap(mut self, gap_m: f64) -> WayRound {
        let gap = gap_m.max(0.0);
        self.reach_m += 2.0 * (gap - self.oncoming_gap_m);
        self.oncoming_gap_m = gap;
        self
    }

    /// `actor`, moving at `velocity`, cannot get near enough the band to
    /// be in it within the horizon: a cheap test before projecting it.
    fn out_of_reach(&self, actor: &VehicleBox, velocity: P2) -> bool {
        let horizon_s = self.steps.last().map_or(0.0, |s| s.0);
        let extent = actor.length_m / 2.0 + 2.0 * (actor.width_m / 2.0);
        actor.centre[0].hypot(actor.centre[1]) - velocity[0].hypot(velocity[1]) * horizon_s
            > self.reach_m + extent
    }

    /// `actor`, moving at `velocity`, is forecast in the band.
    fn holds(&self, actor: &VehicleBox, velocity: P2, table: &RouteTable) -> bool {
        let (half_length, half_width) = (actor.length_m / 2.0, actor.width_m / 2.0);
        // Coming the other way: moving against the route where it is.
        let oncoming = self.oncoming_gap_m > 0.0 && {
            let tangent = table.lookup(table.project(actor.centre).0).1;
            velocity[0] * tangent[0] + velocity[1] * tangent[1] < 0.0
        };
        let margin_m = if oncoming {
            self.margin_m + self.oncoming_gap_m
        } else {
            self.margin_m
        };
        self.steps.iter().any(|&(t, to)| {
            let (s, d) = table.project([
                actor.centre[0] + velocity[0] * t,
                actor.centre[1] + velocity[1] * t,
            ]);
            let across = self.side * (d - self.here_m);
            let in_band = across > self.ego_m && across - half_width - margin_m < self.swept_m;
            let from = self.from_m + self.trail_mps * t;
            let alongside =
                s + half_length + self.margin_m > from && s - half_length - self.margin_m < to;
            in_band && alongside
        })
    }
}

/// Whether the way round is clear until the ego is back in its lane
/// (`docs/RULES.md`, passing): no road user -- in the lane the ego moves
/// into, standing there, coming up behind in it or coming the other way --
/// is forecast, at constant velocity over `sweep.horizon_s`, to be on the
/// ego's side of where it is now and within `collision_margin_m` of the
/// band the ego sweeps moving `shift_m` across from `here_m`, anywhere from
/// beside the ego to as far as it can have got by then
/// ([`PassSweep::reach_m`]) -- or, coming the other way (moving against
/// the route, however slowly), within `passing.oncoming_gap_m` further of
/// it. `velocities` are the actors' velocities in the rig frame, in
/// `actors`' order; `gone_round`, the obstacle a pass goes round, is not
/// traffic.
///
/// A road user standing in the band, or creeping through it, counts as
/// much as one moving: [`find_stopped_obstacle`] gathers only what stands
/// in the ego's own lane, so one standing in the lane the pass moves into
/// was checked by nothing, and the ego went round into it and stood head
/// on to it; one creeping the other way drove on into the ego.
///
/// With `sight`, how far the runtime reports road users, the way round is
/// also not clear while the sweep needs to see farther than that
/// ([`Sight::covers`]): the road beyond may hold a road user that nothing
/// reports coming the other way, or, into a lane that runs the route's
/// way, coming up behind in it (#3721). Without it, road no reported
/// actor covers counts as empty.
#[allow(clippy::too_many_arguments)]
pub fn way_round_is_clear(
    actors: &[VehicleBox],
    velocities: &[P2],
    table: &RouteTable,
    here_m: f64,
    gone_round: Option<&Obstacle>,
    shift_m: f64,
    sweep: &PassSweep,
    geometry: &PassGeometry,
    passing: &Passing,
    sight: Option<&Sight>,
) -> bool {
    if sight.is_some_and(|sight| !sight.covers(sweep, geometry)) {
        return false;
    }
    let band = WayRound::new(table, here_m, shift_m, sweep, geometry, 0.0)
        .with_oncoming_gap(passing.oncoming_gap_m);
    actors.iter().zip(velocities).all(|(a, v)| {
        gone_round.is_some_and(|o| on_any_box(&o.boxes, a.centre))
            || band.out_of_reach(a, *v)
            || !band.holds(a, *v, table)
    })
}

/// Whether a lane change -- onto the route from beside it, or to an offset
/// the runtime asks for -- may set out (`docs/RULES.md`, signalling; #3563):
/// no road user coming up from behind, moving at more than
/// `stopped_speed_mps` and not yet clear ahead of the ego's front, is
/// forecast, at constant velocity over `sweep.horizon_s`, within
/// `collision_margin_m` of the band the ego sweeps moving across from
/// `here_m` to `target_m`, alongside the ego as it goes on at its speed now:
/// from its rear, moving on at that speed, to as far as it can have got by
/// then ([`PassSweep::reach_m`]).
///
/// Such a road user answers for its own gap once the ego is in its lane
/// ahead of it, but not for the ego's moving into its path: the ego yields
/// to it, as one changing lanes does to traffic in the lane it moves into.
/// What is ahead of the ego's front is left to `collision_free`: the ego
/// may move in behind a slower vehicle and follow it. Unlike a pass, the
/// band's back end keeps up with the ego: a road user slower than the ego
/// falls back from it and is no reason to wait, where a pass, which may
/// stop out in the next lane, waits for it.
#[allow(clippy::too_many_arguments)]
pub fn way_across_is_clear(
    actors: &[VehicleBox],
    velocities: &[P2],
    table: &RouteTable,
    here_m: f64,
    target_m: f64,
    speed_mps: f64,
    sweep: &PassSweep,
    geometry: &PassGeometry,
    passing: &Passing,
) -> bool {
    let band = WayRound::new(table, here_m, target_m, sweep, geometry, speed_mps.max(0.0));
    let front_m = sweep.station0_m + geometry.ego_ahead_m;
    actors.iter().zip(velocities).all(|(a, v)| {
        a.speed_mps <= passing.stopped_speed_mps
            || band.out_of_reach(a, *v)
            || table.project(a.centre).0 - a.length_m / 2.0 >= front_m
            || !band.holds(a, *v, table)
    })
}

/// The lateral offset at each route waypoint that takes the ego round
/// `obstacle`, positive left (`pass_offsets`), for a pass that set out at
/// `speed_mps`: taken on, along [`taper_share`]'s sextic, from
/// `ramp_from_m` -- or, from farther back, a taper ahead of where the ego's
/// box comes within `collision_margin_m` of its rear -- to there, and given
/// back over a taper once its front has cleared it. A pass that set out late has only what room is
/// left, which it takes on from rest (the policy stops it first), as slowly
/// as `comfort` holds it to -- and never over less than the ego can turn
/// across in at full lock ([`PassGeometry::tightest_taper_m`]): then the
/// shift is all on a little past where the ego's box comes within
/// `collision_margin_m` of the obstacle, and `collision_free` judges whether
/// a plan gets by.
#[allow(clippy::too_many_arguments)]
pub fn pass_offsets(
    waypoint_stations_m: &[f64],
    ramp_from_m: f64,
    speed_mps: f64,
    obstacle: &Obstacle,
    geometry: &PassGeometry,
    widen_m: f64,
    passing: &Passing,
) -> Vec<f64> {
    let profile = PassProfile::new(ramp_from_m, speed_mps, obstacle, geometry, widen_m, passing);
    waypoint_stations_m
        .iter()
        .map(|s| profile.at(*s).0)
        .collect()
}

/// The shape [`pass_offsets`] lays a pass out in, along the route.
struct PassProfile {
    shift: f64,
    ramp_on_from: f64,
    ramp_length: f64,
    off_to: f64,
    off_taper: f64,
}

impl PassProfile {
    fn new(
        ramp_from_m: f64,
        speed_mps: f64,
        obstacle: &Obstacle,
        geometry: &PassGeometry,
        widen_m: f64,
        passing: &Passing,
    ) -> PassProfile {
        let shift = room_shift(obstacle, geometry, widen_m, passing);
        let full_from = obstacle.rear_m - geometry.ego_ahead_m;
        let ramp_on_from = ramp_from_m.max(obstacle.rear_m - geometry.lead_in_m(shift, speed_mps));
        let off_taper = geometry.taper_m(shift, speed_mps);
        PassProfile {
            shift,
            ramp_on_from,
            ramp_length: (full_from - ramp_on_from).max(geometry.tightest_taper_m(shift)),
            off_to: obstacle.front_m + geometry.ego_behind_m + off_taper,
            off_taper,
        }
    }

    /// The offset at station `s`, and its rate along the route.
    fn at(&self, s: f64) -> (f64, f64) {
        let (on, on_rate) = if self.ramp_length > 0.0 {
            (
                (s - self.ramp_on_from) / self.ramp_length,
                1.0 / self.ramp_length,
            )
        } else {
            (1.0, 0.0)
        };
        let (off, off_rate) = if self.off_taper > 0.0 {
            ((self.off_to - s) / self.off_taper, -1.0 / self.off_taper)
        } else {
            (1.0, 0.0)
        };
        let (u, rate) = if on <= off {
            (on, on_rate)
        } else {
            (off, off_rate)
        };
        let slope = if u > 0.0 && u < 1.0 {
            self.shift * taper_share_slope(u) * rate
        } else {
            0.0
        };
        (self.shift * taper_share(u), slope)
    }
}

/// Whether a pass round `obstacle`, set out on now from `ramp_from_m` at
/// `speed_mps` and laid out as [`pass_offsets`] lays it, keeps the ego's
/// box `collision_margin_m` clear of every box the obstacle stands for, all
/// the way round and back -- the ego's box turned the way the pass moves it
/// ([`crate::rollout::ego_heading`]), as `collision_free` turns it. Taken on
/// over the tightest taper from too close behind, a long ego's corner
/// swings into the obstacle's: then no plan following the pass keeps
/// `collision_free`, and it is not set out on. Looked at every
/// [`PassGeometry::crawl_step_m`] along the route.
#[allow(clippy::too_many_arguments)]
pub fn pass_clears(
    table: &RouteTable,
    ramp_from_m: f64,
    speed_mps: f64,
    obstacle: &Obstacle,
    geometry: &PassGeometry,
    widen_m: f64,
    passing: &Passing,
) -> bool {
    use crate::rollout::{box_distance, ego_heading, ActorShape, EgoBox, MIN_ONE_LESS_KD};
    let profile = PassProfile::new(ramp_from_m, speed_mps, obstacle, geometry, widen_m, passing);
    let shapes: Vec<ActorShape> = obstacle
        .boxes
        .iter()
        .map(|&(centre, heading, length, width)| ActorShape::Box {
            centre,
            heading,
            half: [length / 2.0, width / 2.0],
        })
        .collect();
    let ahead = (geometry.ego_front_m - geometry.ego_rear_m) / 2.0;
    let half = [
        (geometry.ego_front_m + geometry.ego_rear_m) / 2.0,
        geometry.ego_half_width_m,
    ];
    let step = geometry.crawl_step_m;
    let n = ((profile.off_to - ramp_from_m) / step).ceil().max(0.0) as usize;
    (0..=n).all(|i| {
        let s = (ramp_from_m + i as f64 * step).min(profile.off_to);
        let (d, slope) = profile.at(s);
        let (p, t, k) = table.lookup(s);
        let rig = [p[0] - d * t[1], p[1] + d * t[0]];
        let heading = ego_heading(t, (1.0 - k * d).max(MIN_ONE_LESS_KD), slope);
        let ego = EgoBox {
            centre: [rig[0] + heading[0] * ahead, rig[1] + heading[1] * ahead],
            heading,
            half,
        };
        shapes.iter().all(|shape| {
            box_distance(&ego, shape).0 >= geometry.collision_margin_m - BOX_ROUNDING_M
        })
    })
}

/// How finely [`least_clearing_widen`] finds the widening, m: the one it
/// returns clears, and one this much narrower may not.
pub const WIDEN_SEARCH_M: f64 = 1e-6;

/// The least widening, from `widen_m` up to `max_widen_m`, of a pass round
/// `obstacle` set out on now from `ramp_from_m` at `speed_mps` that clears
/// all the way round ([`pass_clears`]); `None` if not even the widest does.
/// The shift is sized abreast of a straight ([`pass_shift`]); where the
/// route bends beside the obstacle the ego's turned box reaches further,
/// and the shift that keeps `collision_margin_m` is wider. Bisected to
/// [`WIDEN_SEARCH_M`].
#[allow(clippy::too_many_arguments)]
pub fn least_clearing_widen(
    table: &RouteTable,
    ramp_from_m: f64,
    speed_mps: f64,
    obstacle: &Obstacle,
    geometry: &PassGeometry,
    widen_m: f64,
    max_widen_m: f64,
    passing: &Passing,
) -> Option<f64> {
    let clears = |w: f64| {
        pass_clears(
            table,
            ramp_from_m,
            speed_mps,
            obstacle,
            geometry,
            w,
            passing,
        )
    };
    if clears(widen_m) {
        return Some(widen_m);
    }
    if max_widen_m <= widen_m || !clears(max_widen_m) {
        return None;
    }
    let (mut lo, mut hi) = (widen_m, max_widen_m);
    while hi - lo > WIDEN_SEARCH_M {
        let mid = 0.5 * (lo + hi);
        if clears(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::{footprint_discs, slice_layout};
    use crate::rollout::{box_distance, ActorShape, EgoBox};

    /// A made-up bus (7.0 m x 2.5 m, turning no tighter than 8.0 m) on
    /// NBS-NEAR-1's campaign settings: the
    /// required lateral gap (1.0 m) as both `side_margin_m` and
    /// `collision_margin_m`, its acceleration and deceleration bounds.
    fn bus() -> StlDriverConfig {
        let mut config = StlDriverConfig::default();
        config.limits.ego_length_m = 7.0;
        config.limits.ego_width_m = 2.5;
        config.limits.max_curvature_per_m = Some(1.0 / 8.0);
        config.limits.max_accel_mps2 = 1.0;
        config.limits.max_decel_mps2 = 2.5;
        // Made up, as the bus is.
        config.limits.accel_tracking_error_mps2 = Some(0.054);
        config.limits.rss_response_s = Some(0.15);
        config.limits.pace_accel_mps2 = 1.0 - 0.054;
        config.limits.collision_margin_m = 1.0;
        config.passing.side_margin_m = 1.0;
        config
    }

    /// A car on the defaults, with the same 1.0 m gap asked for.
    fn car() -> StlDriverConfig {
        let mut config = StlDriverConfig::default();
        config.limits.collision_margin_m = 1.0;
        config.passing.side_margin_m = 1.0;
        config
    }

    /// A pedestrian (0.37 m square) standing still `offset_m` off the
    /// route, its rear `rear_m` along it.
    fn pedestrian(rear_m: f64, offset_m: f64) -> (Obstacle, ActorShape) {
        let size = 0.37;
        let centre = [rear_m + size / 2.0, offset_m];
        let slice = slice_layout(size, size, 1)[0];
        let obstacle = Obstacle {
            rear_m,
            front_m: rear_m + size,
            offset_m,
            half_width_m: size / 2.0,
            boxes: vec![(centre, [1.0, 0.0], size, size)],
            alignment: 1.0,
            rss_abreast_m: 0.0,
            max_shift_m: f64::INFINITY,
            keeps_to_lights: false,
        };
        let shape = ActorShape::Box {
            centre,
            heading: [1.0, 0.0],
            half: [slice.half_length_m, slice.half_width_m],
        };
        (obstacle, shape)
    }

    /// What `collision_free` reads, its margin taken off, for the ego's rig
    /// at `x` along a straight route, `shift` across.
    fn collision_free_at(config: &StlDriverConfig, x: f64, shift: f64, shape: &ActorShape) -> f64 {
        let ego = EgoBox::at([x, shift], [1.0, 0.0], &config.limits);
        box_distance(&ego, shape).0 - config.limits.clearance_m()
    }

    /// The RSS lateral distance a pass keeps is the one from the obstacle's
    /// own kind: a parked car is not given a pedestrian's 1.944 m/s
    /// sideways, and a kind with no bounds none. With a lateral acceleration
    /// bound as well as the speed bound, a car at rest reaches only what the
    /// ramp at it gives within the response, not the speed at once.
    #[test]
    fn the_rss_distance_abreast_is_the_obstacles_kinds() {
        let mut config = StlDriverConfig::default();
        config.road_users.vehicle_lateral_speed_max_mps = Some(1.8);
        config.road_users.pedestrian_lateral_speed_max_mps = Some(1.944);
        // A made-up response time, given as such.
        config.limits.rss_response_s = Some(0.15);
        let rho = config.limits.rss_response();
        let a = config.limits.max_lat_accel_mps2;
        // The ego's own: a rho^2 / 2 in the response and as much again
        // braking it out at the same bound, which takes rho.
        let ego = a * rho * rho;
        let geometry = PassGeometry::new(&config);
        let close = |x: f64, y: f64| assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        close(
            geometry.rss_abreast_m(RoadUserKind::Vehicle),
            ego + 1.8 * 2.0 * rho,
        );
        close(
            geometry.rss_abreast_m(RoadUserKind::Pedestrian),
            ego + 1.944 * 2.0 * rho,
        );
        close(geometry.rss_abreast_m(RoadUserKind::Motorcycle), 0.0);
        let car = VehicleBox {
            centre: [20.0, 1.0],
            heading: [1.0, 0.0],
            speed_mps: 0.0,
            length_m: 4.5,
            width_m: 1.8,
            heading_unknown: false,
            kind: RoadUserKind::Vehicle,
        };
        let route: Vec<P2> = (0..=50).map(|i| [2.0 * i as f64, 0.0]).collect();
        let table = RouteTable::build(&route, 1.0, 100.0, 0.0).unwrap();
        let n_discs =
            crate::perception::shared_disc_count([[4.5, 1.8]], geometry.footprint_max_inflation_m);
        let obstacle =
            blocking(&car, &table, &geometry, n_discs, &ShiftRoom::default()).expect("in the way");
        close(
            obstacle.rss_abreast_m,
            geometry.rss_abreast_m(RoadUserKind::Vehicle),
        );
        // A made-up 1 m/s^2 sideways: rho at it, then on at a rho for the
        // rho the ego takes to brake out its own.
        config.road_users.vehicle_lateral_accel_max_mps2 = Some(1.0);
        let geometry = PassGeometry::new(&config);
        close(
            geometry.rss_abreast_m(RoadUserKind::Vehicle),
            ego + 0.5 * rho * rho + rho * rho,
        );
    }

    /// A: the shift is sized on the boxes `collision_free` measures, and
    /// beside the obstacle `collision_free` holds exactly -- the side
    /// margin between the boxes, nothing round them.
    #[test]
    fn the_shift_and_collision_free_agree_on_the_boxes() {
        for config in [bus(), car()] {
            let geometry = PassGeometry::new(&config);
            let passing = &config.passing;
            let (ped, shape) = pedestrian(20.0, -1.1);
            let shift = pass_shift(&ped, &geometry, 0.0, passing);
            let ego_half = config.limits.ego_width_m / 2.0;
            let gap = passing.side_margin_m.max(config.limits.clearance_m());
            assert!((shift - (-1.1 + ego_half + 0.185 + gap)).abs() < 1e-12);
            // Abreast of it, the rig `ego_rear_axle_to_centre_m` behind the
            // body's centre.
            let abreast = ped.rear_m + 0.185 - config.limits.ego_rear_axle_to_centre_m;
            let clear = collision_free_at(&config, abreast, shift, &shape);
            assert!(
                (clear - (gap - config.limits.clearance_m())).abs() < 1e-9,
                "{clear}"
            );
            // The discs round the boxes would have asked for more: the
            // ego's own reach past its side, and the pedestrian's disc
            // floored at 0.5 m.
            let (_, ego_radius) = config.ego_footprint();
            let ped_radius = crate::perception::disc_layout(0.37, 0.37, 1).1;
            let discs = ego_radius + ped_radius + config.limits.clearance_m();
            assert!(discs > ego_half + 0.185 + config.limits.clearance_m() + 0.2);
            assert_eq!(footprint_discs(7.0, 2.5, 0.15).0.len(), 6);
            assert!(blocking_gap_holds(&geometry, &ped));
        }
    }

    /// Beside it, `blocking` reads the obstacle as in the way exactly where
    /// `collision_free` would not hold abreast of it.
    fn blocking_gap_holds(geometry: &PassGeometry, obstacle: &Obstacle) -> bool {
        (geometry.abreast_gap_m(obstacle.half_width_m, obstacle.rss_abreast_m)
            - (geometry.ego_half_width_m + obstacle.half_width_m + geometry.collision_margin_m))
            .abs()
            < 1e-12
    }

    /// The room a pass round an obstacle has is the road's beside it, on
    /// the side it goes round: the least over the stations its box is
    /// abreast of, the waypoints either side included; none with no map.
    #[test]
    fn the_room_to_go_round_is_the_roads_beside_the_obstacle() {
        let room = ShiftRoom {
            stations_m: (0..10).map(|i| i as f64 * 2.0).collect(),
            left_m: vec![3.0, 3.0, 3.0, 2.0, 2.5, 2.5, 1.0, 3.0, 3.0, 3.0],
            right_m: vec![0.5; 10],
        };
        // Stations 7 to 11: the waypoints at 6 to 12.
        assert_eq!(room.over(7.0, 11.0, true), 1.0);
        assert_eq!(room.over(7.0, 10.0, true), 2.0);
        assert_eq!(room.over(0.5, 3.0, true), 3.0);
        assert_eq!(room.over(7.0, 11.0, false), 0.5);
        assert_eq!(ShiftRoom::default().over(0.0, 10.0, true), f64::INFINITY);
        // A car on the right is gone round on the left, within that room.
        let config = StlDriverConfig::default();
        let geometry = PassGeometry::new(&config);
        let route: Vec<P2> = (0..60).map(|i| [i as f64, 0.0]).collect();
        let table = RouteTable::build(&route, 1.0, 50.0, 0.0).unwrap();
        let car = VehicleBox {
            centre: [20.0, -0.9],
            heading: [1.0, 0.0],
            speed_mps: 0.0,
            length_m: 4.0,
            width_m: 1.8,
            heading_unknown: false,
            kind: RoadUserKind::Vehicle,
        };
        let stations: Vec<f64> = (0..60).map(f64::from).collect();
        let left: Vec<f64> = stations
            .iter()
            .map(|s| if *s > 30.0 { 0.5 } else { 1.7 })
            .collect();
        let room = ShiftRoom {
            stations_m: stations,
            left_m: left,
            right_m: vec![0.0; 60],
        };
        let o = find_stopped_obstacle_in(
            &[car],
            &table,
            0.0,
            0.0,
            false,
            &geometry,
            &config.passing,
            &room,
        )
        .unwrap();
        assert_eq!(o.max_shift_m, 1.7);
    }

    /// The shape a pass is laid out in is the path the plans drive set out
    /// from the lane and settled at the shift: the rollout's sextic with its
    /// first three control points 0 and its last four 1, slope and all, its
    /// curvature 0 at both ends and peaking at [`TAPER_CURVE_PEAK`].
    #[test]
    fn the_taper_is_the_sextic_the_plans_drive() {
        let c = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let mut peak = 0.0f64;
        for i in 0..=1000 {
            let u = i as f64 / 1000.0;
            let (d, slope, curve) = crate::rollout::sextic_at(&c, u, 1.0 - u, 1.0);
            assert!((d - taper_share(u)).abs() < 1e-12, "{u}");
            assert!((slope - taper_share_slope(u)).abs() < 1e-9, "{u}");
            peak = peak.max(curve.abs());
            if i == 0 || i == 1000 {
                assert!(curve.abs() < 1e-12);
            }
        }
        assert!(peak <= TAPER_CURVE_PEAK + 1e-12 && TAPER_CURVE_PEAK - peak < 1e-4);
    }

    /// The truck of NIF-CWSTOP-1 #5 (8.004 m x 2.912 m, its centre 0.65 m
    /// left of the route) and the campaign's car (4.552 m x 2.096 m): gone
    /// round from rest over the tightest taper the plans can drive (8.94 m
    /// for its 2.45 m shift, [`taper_share`]), the car's box, turned the way
    /// the pass moves it, swings into the truck's margin from 6.44 m behind,
    /// where the campaign's car came to rest, and from 7.58 m, which kept it
    /// under the half cosine; from 8.95 m it keeps the margin.
    #[test]
    fn a_pass_from_rest_clears_only_where_its_turned_box_does() {
        let mut config = StlDriverConfig::default();
        // The campaign's settings then: 0.6 m kept from every actor and
        // beside a pass (a requirement's gap; the car's own tracking error
        // is not measured).
        config.limits.collision_margin_m = 0.6;
        config.limits.ego_tracking_error_m = Some(0.0);
        config.passing.side_margin_m = 0.6;
        config.limits.ego_width_m = 2.096;
        config.limits.ego_length_m = 4.552;
        // A made-up specification: a 4 m turning radius.
        config.limits.max_curvature_per_m = Some(0.25);
        let geometry = PassGeometry::new(&config);
        let passing = &config.passing;
        let route: Vec<P2> = (0..120).map(|i| [i as f64, 0.0]).collect();
        let table = RouteTable::build(&route, 1.0, 100.0, 0.0).unwrap();
        let truck = |rear_m: f64| Obstacle {
            rear_m,
            front_m: rear_m + 8.004,
            offset_m: 0.65,
            half_width_m: 1.456,
            boxes: vec![([rear_m + 4.002, 0.65], [1.0, 0.0], 8.004, 2.912)],
            alignment: 1.0,
            rss_abreast_m: 0.0,
            max_shift_m: f64::INFINITY,
            keeps_to_lights: true,
        };
        let shift = pass_shift(&truck(6.44), &geometry, 0.0, passing);
        assert!((shift + 2.454).abs() < 1e-9, "{shift}");
        assert!((geometry.tightest_taper_m(shift) - 8.94).abs() < 0.01);
        assert!(!pass_clears(
            &table,
            0.0,
            0.0,
            &truck(6.44),
            &geometry,
            0.0,
            passing
        ));
        let clears =
            |rear_m: f64| pass_clears(&table, 0.0, 0.0, &truck(rear_m), &geometry, 0.0, passing);
        assert!(!clears(7.583));
        assert!(!clears(8.85));
        assert!(clears(8.95));
        // Laid out, the pass is the same either way: it is the turned box
        // that tells them apart.
        let profile = PassProfile::new(0.0, 0.0, &truck(6.44), &geometry, 0.0, passing);
        let stations: Vec<f64> = (0..40).map(|i| i as f64 * 0.5).collect();
        let offsets = pass_offsets(&stations, 0.0, 0.0, &truck(6.44), &geometry, 0.0, passing);
        for (s, d) in stations.iter().zip(&offsets) {
            assert_eq!(profile.at(*s).0, *d);
        }
        // The slope the box is turned by is the offset's own.
        for s in [1.0, 3.5, 6.0] {
            let h = 1e-6;
            let numeric = (profile.at(s + h).0 - profile.at(s - h).0) / (2.0 * h);
            assert!((profile.at(s).1 - numeric).abs() < 1e-6);
        }
    }

    /// B: a pass sets out at speed when its taper fits; else the ego stops
    /// first only where a comfortable stop leaves room for the shift from
    /// rest; else neither fits.
    #[test]
    fn a_pass_sets_out_as_the_room_allows() {
        for (config, speed) in [(bus(), 8.96), (car(), 8.0)] {
            let geometry = PassGeometry::new(&config);
            let (ped, _) = pedestrian(20.0, -1.1);
            let shift = pass_shift(&ped, &geometry, 0.0, &config.passing);
            let at_speed = geometry.taper_m(shift, speed);
            let stop_first = geometry.stopping_m(speed) + geometry.tightest_taper_m(shift);
            assert_eq!(geometry.set_out(at_speed, shift, speed), SetOut::AtSpeed);
            if stop_first < at_speed {
                let between = 0.5 * (stop_first + at_speed);
                assert_eq!(geometry.set_out(between, shift, speed), SetOut::StopFirst);
            }
            let short = at_speed.min(stop_first) - 0.1;
            assert_eq!(geometry.set_out(short, shift, speed), SetOut::Neither);
            // From rest, a stop takes nothing: the tightest taper is enough.
            assert_eq!(
                geometry.set_out(geometry.tightest_taper_m(shift), shift, 0.0),
                if geometry.taper_m(shift, 0.0) <= geometry.tightest_taper_m(shift) {
                    SetOut::AtSpeed
                } else {
                    SetOut::StopFirst
                }
            );
        }
    }

    /// The bus at 8.96 m/s, as NBS-NEAR-1 #5's came up, a pedestrian at the
    /// kerb (its centre 1.1 m right of the route): sized on the discs round
    /// the boxes the shift would be 0.3 m wider; it is sized on the boxes.
    /// Laid out as the plans drive it ([`taper_share`]), the 1.34 m shift
    /// at that speed takes 23.2 m within the lateral acceleration `comfort`
    /// allows, and the bus's front is 18.6 m short of the pedestrian (the
    /// half cosine's 17.6 m, whose curvature stepped to its peak at once,
    /// fitted): it does not set out at speed, nor can it stop comfortably
    /// (19.2 m) first -- it stops as it can and `collision_free` judges a
    /// pass from there.
    #[test]
    fn the_bus_coming_up_on_a_pedestrian_at_the_kerb_does_not_set_out_at_speed() {
        let config = bus();
        let geometry = PassGeometry::new(&config);
        let speed = 8.96;
        let (ped, _) = pedestrian(24.5, -1.1);
        let shift = pass_shift(&ped, &geometry, 0.0, &config.passing);
        let (_, ego_radius) = config.ego_footprint();
        let ped_radius = crate::perception::disc_layout(0.37, 0.37, 1).1;
        let disc_shift = -1.1 + ego_radius + ped_radius + config.limits.clearance_m();
        assert!(disc_shift - shift > 0.29, "{shift} {disc_shift}");
        let room = ped.rear_m - geometry.ego_ahead_m;
        let taper = geometry.taper_m(shift, speed);
        assert!(
            (taper - 23.23).abs() < 0.01 && room < taper,
            "{taper} {room}"
        );
        assert!(geometry.stopping_m(speed) > room);
        assert_eq!(geometry.set_out(room, shift, speed), SetOut::Neither);
    }

    /// The cheap test never lets off a road user the band would hold: the
    /// verdicts are the same as projecting every one of them.
    #[test]
    fn out_of_reach_traffic_is_never_in_the_way_round() {
        let config = StlDriverConfig::default();
        let geometry = PassGeometry::new(&config);
        let straight: Vec<P2> = (0..151).map(|i| [i as f64 * 2.0, 0.0]).collect();
        // A tight left turn, 25 m round, and a gentle one.
        let turn = |radius: f64| -> Vec<P2> {
            (0..200)
                .map(|i| {
                    let a = i as f64 * 1.5 / radius;
                    [radius * a.sin(), radius * (1.0 - a.cos())]
                })
                .collect()
        };
        let (mut rejected, mut held) = (0, 0);
        for route in [straight, turn(25.0), turn(80.0)] {
            let table = RouteTable::build(&route, 1.0, 250.0, 30.0).unwrap();
            for (here, shift, speed) in [(0.0, -2.6, 0.0), (0.4, 2.9, 6.0), (-0.3, -3.1, 12.0)] {
                let back = 14.0 + geometry.ego_rear_m + crate::rollout::offset_settle_m(&config);
                let sweep = PassSweep::new(&config, 0.0, back, speed, config.cruise_speed_mps);
                let band = WayRound::new(&table, here, shift, &sweep, &geometry, 0.0);
                for i in -30..=30 {
                    for j in -12..=12 {
                        for v in [
                            [0.0f64, 0.0],
                            [-14.0, 0.0],
                            [9.0, 0.0],
                            [3.0, -4.0],
                            [0.0, 8.0],
                        ] {
                            let actor = VehicleBox {
                                centre: [i as f64 * 10.0, j as f64 * 10.0],
                                heading: [1.0, 0.0],
                                speed_mps: v[0].hypot(v[1]),
                                length_m: 4.6,
                                width_m: 2.0,
                                heading_unknown: false,
                                kind: RoadUserKind::Vehicle,
                            };
                            let holds = band.holds(&actor, v, &table);
                            held += usize::from(holds);
                            if band.out_of_reach(&actor, v) {
                                rejected += 1;
                                assert!(!holds, "{:?} {v:?}", actor.centre);
                            }
                        }
                    }
                }
            }
        }
        assert!(rejected > 0 && held > 0, "{rejected} {held}");
    }
}
