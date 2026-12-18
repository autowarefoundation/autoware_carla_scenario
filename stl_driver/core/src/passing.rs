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

use crate::frenet::{RouteTable, P2};
use crate::ruleset::RuleSet;
use crate::signals::Signal;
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
    /// How far ahead of the ego's front a stopped vehicle blocks us, m.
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
    /// Room kept between the ego's side and the side of what it passes, m:
    /// the least edge-to-edge gap of a pass. The shift keeps more when
    /// `collision_free` needs more ([`PassClearance::centre_gap_m`]).
    #[serde(with = "crate::jsonf::num")]
    pub side_margin_m: f64,
    /// Largest shift asked for, m: about a lane.
    #[serde(with = "crate::jsonf::num")]
    pub max_shift_m: f64,
    /// Distance over which the shift is taken on and given back, m.
    #[serde(with = "crate::jsonf::num")]
    pub taper_m: f64,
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
            side_margin_m: 0.6,
            max_shift_m: 3.5,
            taper_m: 12.0,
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
            ("side_margin_m", self.side_margin_m),
            ("max_shift_m", self.max_shift_m),
            ("taper_m", self.taper_m),
            ("gate", self.gate),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::new(format!(
                    "{name} must be positive, got {}",
                    crate::config::py_float(value)
                )));
            }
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
}

/// A stopped vehicle in our corridor, in the route's Frenet frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Obstacle {
    /// Nearest and farthest station of its box along the route, m.
    pub rear_m: f64,
    pub front_m: f64,
    /// Signed offset of its centre from the route, positive left, m.
    pub offset_m: f64,
    /// Half its extent across the route, m.
    pub half_width_m: f64,
    /// Its box in the rig frame.
    pub centre_xy: P2,
    pub heading_xy: P2,
    pub length_m: f64,
    pub width_m: f64,
    /// Cosine of the angle between it and the route, either way along; 0
    /// (across the lane) when its heading is unknown.
    pub alignment: f64,
}

impl Obstacle {
    /// How far off the centreline it sits, m.
    pub fn aside(&self) -> f64 {
        self.offset_m.abs()
    }
}

/// The four corners of a box: `+along+across, +along-across, -along+across,
/// -along-across`.
pub(crate) fn corners(centre: P2, heading: P2, length: f64, width: f64) -> [P2; 4] {
    let along = [heading[0] * length / 2.0, heading[1] * length / 2.0];
    let across = [-heading[1] * width / 2.0, heading[0] * width / 2.0];
    let at = |a: f64, c: f64| {
        [
            centre[0] + a * along[0] + c * across[0],
            centre[1] + a * along[1] + c * across[1],
        ]
    };
    [at(1.0, 1.0), at(1.0, -1.0), at(-1.0, 1.0), at(-1.0, -1.0)]
}

/// The nearest stopped vehicle in our corridor, ahead or still alongside
/// (`find_stopped_obstacle`): one whose box reaches across the ego's side,
/// or that holds up an ego driving the route all the same
/// ([`PassClearance::holds_up`]).
pub fn find_stopped_obstacle(
    actors: &[VehicleBox],
    table: &RouteTable,
    station0_m: f64,
    ego_front_m: f64,
    ego_rear_m: f64,
    clearance: &PassClearance,
    passing: &Passing,
) -> Option<Obstacle> {
    let mut best: Option<Obstacle> = None;
    for a in actors {
        if a.speed_mps > passing.stopped_speed_mps {
            continue;
        }
        let projected: Vec<(f64, f64)> = corners(a.centre, a.heading, a.length_m, a.width_m)
            .iter()
            .map(|c| table.project(*c))
            .collect();
        let (centre_s, centre_offset) = table.project(a.centre);
        let (ahead_s, _) = table.project([a.centre[0] + a.heading[0], a.centre[1] + a.heading[1]]);
        let rear = projected.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let front = projected
            .iter()
            .map(|p| p.0)
            .fold(f64::NEG_INFINITY, f64::max);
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
        if front < station0_m - ego_rear_m || rear > station0_m + ego_front_m + passing.reach_m {
            continue;
        }
        let candidate = Obstacle {
            rear_m: rear,
            front_m: front,
            offset_m: centre_offset,
            half_width_m: projected
                .iter()
                .map(|p| (p.1 - centre_offset).abs())
                .fold(f64::NEG_INFINITY, f64::max),
            centre_xy: a.centre,
            heading_xy: a.heading,
            length_m: a.length_m,
            width_m: a.width_m,
            // An unknown heading is never taken for one along the lane: the
            // stand-in would make it parked, and passable, by how the road
            // happens to lie.
            alignment: if a.heading_unknown {
                0.0
            } else {
                (ahead_s - centre_s).abs().min(1.0)
            },
        };
        if !straddles && near_edge >= clearance.ego_half_width_m && !clearance.holds_up(&candidate)
        {
            continue;
        }
        if best.is_none_or(|b| candidate.rear_m < b.rear_m) {
            best = Some(candidate);
        }
    }
    best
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

/// Whether each point lies in the box grown by `margin_m` (`inside_box`).
pub fn inside_box(
    points: &[P2],
    centre: P2,
    heading: P2,
    length_m: f64,
    width_m: f64,
    margin_m: f64,
) -> Vec<bool> {
    points
        .iter()
        .map(|p| {
            let r = [p[0] - centre[0], p[1] - centre[1]];
            let along = r[0] * heading[0] + r[1] * heading[1];
            let across = r[0] * -heading[1] + r[1] * heading[0];
            along.abs() <= length_m / 2.0 + margin_m && across.abs() <= width_m / 2.0 + margin_m
        })
        .collect()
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

/// Room the shift keeps beyond what `collision_free` needs, m: without it a
/// pass sized exactly to the rule's boundary leaves the plan no robustness
/// to make progress with.
pub const CLEARANCE_EPSILON_M: f64 = 0.05;

/// How long a pass has to have stood still before it widens its shift, s:
/// the passing rules have already waited `Passing::wait_s` to commit to it.
pub const STALL_WAIT_S: f64 = 1.0;

/// How fast a stalled pass widens its shift, m/s ([`PassClearance::widen_m`]).
pub const STALL_WIDEN_MPS: f64 = 0.5;

/// What the shift round an obstacle has to keep clear of it: the same
/// clearance model `collision_free` judges a plan by (`rollout::clearance`:
/// the distance between the ego's discs and the obstacle's, less both radii
/// and `Limits::collision_margin_m`), and the edge-to-edge room
/// `Passing::side_margin_m` asks for, whichever is more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassClearance {
    /// Half the ego's width, m.
    pub ego_half_width_m: f64,
    /// Radius of the ego's collision discs, which sit on its centreline, m
    /// (`StlDriverConfig::ego_footprint`).
    pub ego_disc_radius_m: f64,
    /// `Limits::collision_margin_m`.
    pub collision_margin_m: f64,
    /// `Limits::footprint_max_inflation_m`: how an obstacle's box is covered
    /// with discs (`perception::footprint_discs`).
    pub footprint_max_inflation_m: f64,
    /// `Limits::lead_capture_half_width_m`: how near the route a disc's
    /// centre makes its actor one to follow.
    pub lead_capture_half_width_m: f64,
    /// Extra room a pass that has stalled abreast of its obstacle has
    /// widened by, m (`STALL_WIDEN_MPS`); 0 otherwise.
    pub widen_m: f64,
}

impl PassClearance {
    /// The clearance `config`'s ego and `collision_free` call for.
    pub fn new(config: &crate::config::StlDriverConfig) -> PassClearance {
        let limits = &config.limits;
        let (_, radius) = config.ego_footprint();
        PassClearance {
            ego_half_width_m: limits.ego_width_m / 2.0,
            ego_disc_radius_m: radius,
            collision_margin_m: limits.collision_margin_m,
            footprint_max_inflation_m: limits.footprint_max_inflation_m,
            lead_capture_half_width_m: limits.lead_capture_half_width_m,
            widen_m: 0.0,
        }
    }

    /// The same, widened by `widen_m`.
    pub fn widened(self, widen_m: f64) -> PassClearance {
        PassClearance { widen_m, ..self }
    }

    /// Whether `obstacle`, standing where it does, holds up an ego driving
    /// the route's centre though their boxes do not overlap: beside it,
    /// `collision_free` could not hold, or perception takes it for one to
    /// follow (a disc's centre within `lead_capture_half_width_m`), and the
    /// ego would queue behind it for ever.
    pub fn holds_up(&self, obstacle: &Obstacle) -> bool {
        let aside = obstacle.aside();
        let discs = self.ego_disc_radius_m
            + disc_reach_m(obstacle, self.footprint_max_inflation_m)
            + self.collision_margin_m;
        let axis = obstacle.length_m.max(0.5) / 2.0 * across(obstacle);
        aside < discs || aside - axis < self.lead_capture_half_width_m
    }

    /// How far the ego's centreline has to keep from `obstacle`'s centre,
    /// across the route, while abreast of it: far enough that
    /// `collision_free` holds with `CLEARANCE_EPSILON_M` to spare, and that
    /// the gap between the two boxes' sides is at least `side_margin_m`.
    pub fn centre_gap_m(&self, obstacle: &Obstacle, passing: &Passing) -> f64 {
        let boxes = self.ego_half_width_m + obstacle.half_width_m + passing.side_margin_m;
        let discs = self.ego_disc_radius_m
            + disc_reach_m(obstacle, self.footprint_max_inflation_m)
            + self.collision_margin_m
            + CLEARANCE_EPSILON_M;
        boxes.max(discs) + self.widen_m.max(0.0)
    }
}

/// How far across the route the discs covering `obstacle` reach from its
/// centre, m, whatever number of discs perception lays it out with: it uses
/// at least as many as its own box needs (`perception::disc_count`, the most
/// any actor in view needs) and at most 16, and every disc lies on the box's
/// long axis, turned from the route by `acos(alignment)`.
pub fn disc_reach_m(obstacle: &Obstacle, max_inflation_m: f64) -> f64 {
    let length = obstacle.length_m.max(0.5);
    let width = obstacle.width_m.max(0.5);
    let across = across(obstacle);
    let fewest = crate::perception::disc_count(length, width, max_inflation_m);
    (fewest..=16)
        .map(|n| {
            let half_spacing = length / n as f64 / 2.0;
            (length / 2.0 - half_spacing) * across + half_spacing.hypot(width / 2.0)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The sine of the angle between `obstacle`'s long axis and the route.
fn across(obstacle: &Obstacle) -> f64 {
    (1.0 - obstacle.alignment * obstacle.alignment)
        .max(0.0)
        .sqrt()
}

/// How far sideways to go round `obstacle`, positive left, unclipped
/// (`pass_shift`): to [`PassClearance::centre_gap_m`] from its centre.
pub fn pass_shift(obstacle: &Obstacle, clearance: &PassClearance, passing: &Passing) -> f64 {
    let gap = clearance.centre_gap_m(obstacle, passing);
    if obstacle.offset_m >= 0.0 {
        // Parked on the left: go round it on the right.
        return (obstacle.offset_m - gap).min(0.0);
    }
    (obstacle.offset_m + gap).max(0.0)
}

/// Whether `obstacle` is parked: off the centre of the lane, along it, and
/// passable within the largest shift (`is_parked`).
pub fn is_parked(obstacle: &Obstacle, clearance: &PassClearance, passing: &Passing) -> bool {
    obstacle.aside() >= passing.aside_m
        && obstacle.alignment.abs() >= passing.aligned_deg.to_radians().cos()
        && pass_shift(obstacle, clearance, passing).abs() <= passing.max_shift_m
}

/// The lateral offset at each route waypoint that takes the ego round
/// `obstacle`, positive left (`pass_offsets`): taken on from `ramp_from_m`
/// to where the ego's front reaches its rear (over at least 3 m), and given
/// back over `taper_m` once its front has cleared the ego's rear. "Front"
/// and "rear" are how far the ego reaches ahead of and behind its origin:
/// the policy passes its discs' reach, `collision_margin_m` included.
pub fn pass_offsets(
    waypoint_stations_m: &[f64],
    ramp_from_m: f64,
    obstacle: &Obstacle,
    clearance: &PassClearance,
    ego_front_m: f64,
    ego_rear_m: f64,
    passing: &Passing,
) -> Vec<f64> {
    let shift =
        pass_shift(obstacle, clearance, passing).clamp(-passing.max_shift_m, passing.max_shift_m);
    let full_from = obstacle.rear_m - ego_front_m;
    let ramp_on_from = ramp_from_m.max(full_from - passing.taper_m);
    let ramp_length = (full_from - ramp_on_from).max(3.0);
    let full_to = obstacle.front_m + ego_rear_m;
    waypoint_stations_m
        .iter()
        .map(|s| {
            let on = ((s - ramp_on_from) / ramp_length).clamp(0.0, 1.0);
            let off = (1.0 - (s - full_to) / passing.taper_m).clamp(0.0, 1.0);
            shift * on.min(off)
        })
        .collect()
}
