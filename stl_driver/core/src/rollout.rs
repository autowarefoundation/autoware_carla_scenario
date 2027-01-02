//! Plan parameters in, STL signal out -- differentiably (`rollout.py`).
//!
//! Written once over [`Real`]: at `f64` for sampling and scoring, at
//! [`crate::real::Dual`]`<N_PARAMS>` where the gradient stage needs the
//! objective's gradient. The derivative conventions are torch's: the clamps
//! that remain on the live path pass no gradient on their boundary, the
//! station index is taken from the value alone (a detached floor) while the
//! fractional part stays live, and an exact minimum's gradient reaches only
//! the element that attains it.
//!
//! Nothing plan-independent is computed here: the route table, the actor
//! forecast and the stop station arrive in [`RolloutInputs`].

use serde::{Deserialize, Serialize};

use crate::config::{Horizon, Limits, StlDriverConfig};
use crate::frenet::P2;
use crate::jsonf;
use crate::perception::{ActorSlice, PADDING_DISTANCE_M};
use crate::real::Real;
use crate::signals::{col, saturate, Signal};
use crate::steering::Plant;

/// Four longitudinal acceleration knots plus two lateral control offsets.
/// Small on purpose: the optimizer explores this space by quasi-random
/// sampling, and sampling density falls off fast with dimension. The same
/// in every mode -- passing and road offsets shift the route, not the plan.
pub const N_PARAMS: usize = 6;

/// A plan's parameters, unconstrained.
pub type Params = [f64; N_PARAMS];

/// How many points the acceleration profile is pinned at, `t = 0` included.
const N_KNOTS: usize = 5;

/// Below this path speed (m/s) a step counts as at rest.
const REST_SPEED_MPS: f64 = 1e-3;

/// Everything about the current step that does not depend on the plan
/// (`RolloutInputs`), field for field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RolloutInputs {
    // -- route --------------------------------------------------------------
    /// `(M, 2)` uniform centreline in the rig frame.
    pub route_xy: Vec<P2>,
    /// `(M, 2)` unit tangents.
    pub route_tangent: Vec<P2>,
    /// `(M,)` signed curvature, positive for a left turn.
    pub route_curvature: Vec<f64>,
    /// Station spacing of the table.
    pub route_ds: f64,
    /// Arc length of the route as published; beyond it the table extrapolates.
    pub published_length_m: f64,
    // -- ego ----------------------------------------------------------------
    pub station0_m: f64,
    pub offset0_m: f64,
    /// `d'` the ego has now, the rate its offset changes with station along
    /// its own heading (`tan` of its angle to the route, by `1 - k d`):
    /// where a plan's path sets out from ([`kinematics`]). `None` (an older
    /// fixture) leaves the path's first slope free.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_slope0: Option<f64>,
    /// `d''` of the path the ego is driving where it is now, 1/m: the
    /// previous plan's at the row this step starts at (plans are made a row
    /// apart), 0 where that plan held its offset or there was none. Where a
    /// path with `offset_slope0` sets out with, so its curvature does not
    /// step from the one the ego is steering.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offset_curve0: f64,
    pub speed0_mps: f64,
    pub accel0_mps2: f64,
    // -- environment --------------------------------------------------------
    /// `(T, A, 2)` predicted actor disc centres, rig frame; `A` may be 0.
    pub actor_centres: Vec<Vec<P2>>,
    /// `(A,)` disc radii.
    pub actor_radii: Vec<f64>,
    /// `(T, A, 2)` the unit heading of the actor each disc stands for, rig
    /// frame, and `(A,)` the slice of that actor's box the disc stands for
    /// ([`ActorSlice`]): what `collision_free` measures the ego's box to
    /// ([`clearance`]). Without them (an older fixture) a disc is the
    /// circle `actor_radii` gives it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actor_headings: Vec<Vec<P2>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actor_slices: Vec<ActorSlice>,
    /// How many vehicles those discs came from, for reporting.
    pub n_actors: usize,
    /// How many of the discs are real rather than padding, for reporting.
    pub n_forecast_discs: usize,
    /// `(E,)` ego footprint disc offsets along the heading from the rear
    /// axle, and their shared radius.
    pub ego_disc_offsets: Vec<f64>,
    pub ego_disc_radius: f64,
    /// `(T,)` station of the vehicle we follow; `+inf` when none.
    #[serde(with = "jsonf::vec")]
    pub lead_station_m: Vec<f64>,
    /// `(T,)` that vehicle's speed along the route; 0 when there is none.
    pub lead_speed_mps: Vec<f64>,
    /// `(T,)` station of that vehicle's box centre; `+inf` when none: what
    /// `time_headway` measures the gap to. Empty (an older fixture) reads
    /// the rear, `lead_station_m`, as the centre -- the shorter gap.
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "jsonf::vec")]
    pub lead_centre_station_m: Vec<f64>,
    /// The hardest that vehicle may brake, m/s² (its kind's
    /// `decel_max_mps2`, [`crate::road_users`]). `None`, not given: it may
    /// stop at once, and the RSS following distance credits it no braking
    /// distance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lead_brake_mps2: Option<f64>,
    /// Station of the stop line when a light governs us; `+inf` when none.
    #[serde(with = "jsonf::num")]
    pub stop_station_m: f64,
    /// `+gate` when a red or amber light applies, `-gate` otherwise.
    pub light_gate: f64,
    /// Station of a stop line no light governs, while it is still to be
    /// stopped at (`stop_sign::read_stop_line`); `+inf` when none.
    #[serde(default = "no_station", with = "jsonf::num")]
    pub sign_station_m: f64,
    /// `+gate` while that line is to be stopped at, `-gate` otherwise; read
    /// as `-gate_magnitude_m`'s default when missing.
    #[serde(default = "no_gate")]
    pub sign_gate: f64,
    /// Station to stop at for a crosswalk a pedestrian is at
    /// (`crosswalk::read_crosswalk`); `+inf` when none.
    #[serde(default = "no_station", with = "jsonf::num")]
    pub crosswalk_station_m: f64,
    /// `+gate` while the ego is to yield there, `-gate` otherwise; read as
    /// `-gate_magnitude_m`'s default when missing.
    #[serde(default = "no_gate")]
    pub crosswalk_gate: f64,
    /// The speed to hold ourselves to (`StlDriverConfig::target_speed_mps`).
    pub speed_limit_mps: f64,
    /// Distance `makes_progress` asks the plan to cover.
    pub progress_target_m: f64,
    /// `(A,)` what each disc is to the plan; missing entries (and an empty
    /// list) are [`ActorRole::Obstacle`]. Read from `actor_excused` too, an
    /// older `(A,)` of 1 for [`ActorRole::Aside`] (above 0.5 counts).
    #[serde(
        default,
        alias = "actor_excused",
        deserialize_with = "roles",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub actor_role: Vec<ActorRole>,
    /// Station of the end of a route that ends; `+inf` when it goes on, and
    /// `None` reads as `+inf`.
    #[serde(default, with = "jsonf::opt")]
    pub route_end_station_m: Option<f64>,
    /// Stretches of the route with a lower limit than `speed_limit_mps`
    /// (a turn through a junction, `turning.speed_mps`); usually none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speed_zones: Vec<SpeedZone>,
    /// Per row, the speed `speed_limit` reads no lower a limit as
    /// ([`speed_reference`]); empty for the limit alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speed_reference_mps: Vec<f64>,
    /// The hardest braking the situation asks of a plan, m/s^2 (positive)
    /// ([`braking_need_mps2`]): what `brake_as_needed` holds a plan's braking
    /// to. `None` holds it to nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub braking_need_mps2: Option<f64>,
    /// Where the ego turns through a junction, as `(from, to)` stations of
    /// its rear axle: its front in the junction until its rear axle is out
    /// (`turning::turn_span`); `None` for no turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turning_m: Option<(f64, f64)>,
    /// `(M,)` per table row, while a pass is under way, how far left and
    /// right of the centreline the road the pass was sized on lets the ego's
    /// centreline go, m: the room the pass was granted
    /// (`passing::ShiftRoom`, an adjacent or oncoming lane included),
    /// measured from the shifted route, and never less than
    /// `lane_half_width_m`. What `lane_keeping` reads the offset against
    /// ([`lane_offset`]). Empty outside a pass: the lane's half width either
    /// side.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lane_room_m: Vec<[f64; 2]>,
    /// The ways of road users coming across the route ahead
    /// ([`CrossingWay`], `oncoming::read_oncoming`): what `collision_free`
    /// reads the plan's last row against, the ego taken to go on at the
    /// speed it ends at (`stood_in_a_way`). Usually none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crossing_ways: Vec<CrossingWay>,
}

/// A road user's way across the route ahead, as the ego's rig stations
/// read it: from `enter_m`, where the ego's front reaches the way (the road
/// user's body swept along it, `hook::Band`), to `leave_m`, where its rear
/// is past it; the road user's body reaching it `arrives_s` from now,
/// driving on at the speed it has.
///
/// A plan that ends in it, its rear not past it by the time the road user
/// comes, leaves the ego standing where the road user is to go. Within the
/// horizon the forecast may not meet it there -- the road user still on its
/// way, or met only after -- and stopping in the way read as clearer than
/// going on through, so the ego stood in it and was hit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossingWay {
    pub enter_m: f64,
    pub leave_m: f64,
    pub arrives_s: f64,
}

impl RolloutInputs {
    pub fn n_actor_discs(&self) -> usize {
        self.actor_radii.len()
    }

    /// The limit `speed_limit` holds the plan to at `station`: the lesser of
    /// `speed_limit_mps` and every speed zone's there, a zone's as
    /// [`SpeedZone::limit_m`] says with the rule's `tolerance_mps`. Generic so
    /// the rollout keeps its gradient.
    pub fn limit_at<R: Real>(&self, station: R, tolerance_mps: f64) -> R {
        self.lowest_zone(station, tolerance_mps, false, self.speed_limit_mps)
            .unwrap_or(R::cst(self.speed_limit_mps))
    }

    /// The least of the hard zones' limits at `station` (the `speed_zone`
    /// rule's), with `speed_limit`'s `tolerance_mps`; `None` where none
    /// applies.
    pub fn hard_limit_at<R: Real>(&self, station: R, tolerance_mps: f64) -> Option<R> {
        self.lowest_zone(station, tolerance_mps, true, f64::INFINITY)
    }

    /// The least zone limit at `station` under `above`, of the hard zones
    /// alone when `hard_only`.
    fn lowest_zone<R: Real>(
        &self,
        station: R,
        tolerance_mps: f64,
        hard_only: bool,
        above: f64,
    ) -> Option<R> {
        let mut lowest: Option<R> = None;
        for zone in self.speed_zones.iter().filter(|z| z.hard || !hard_only) {
            // Checked in f64 first: the zone's curve is only built where it
            // binds.
            let limit = zone.limit_m(station.v(), tolerance_mps);
            if limit < lowest.map_or(above, |l| l.v()) {
                lowest = Some(zone.limit(station, tolerance_mps));
            }
        }
        lowest
    }
}

/// What a predicted disc is to the plan (`RolloutInputs::actor_role`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActorRole {
    /// Counts for `collision_free` and as an obstruction.
    #[default]
    Obstacle,
    /// Standing still off the ego's path: counts for `collision_free`, but
    /// is no reason to wait (`perception::standing_aside`).
    Aside,
    /// A road user coming up from behind, which keeps its own gap to the
    /// ego (`perception::coming_from_behind`; `docs/RULES.md`,
    /// `collision_free`): counts for neither until the plan answers for it.
    Follower,
}

/// No stop line no light governs: `sign_station_m`'s default.
fn no_station() -> f64 {
    f64::INFINITY
}

/// Its gate then, `-gate_magnitude_m` at the default magnitude.
fn no_gate() -> f64 {
    -crate::config::Limits::default().gate_magnitude_m
}

/// [`RolloutInputs::actor_role`] from roles, or from `actor_excused`'s
/// numbers; `null` for none.
fn roles<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<ActorRole>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Entry {
        Role(ActorRole),
        Excused(f64),
    }
    let entries: Option<Vec<Entry>> = Option::deserialize(deserializer)?;
    Ok(entries
        .unwrap_or_default()
        .into_iter()
        .map(|e| match e {
            Entry::Role(role) => role,
            Entry::Excused(x) if x > 0.5 => ActorRole::Aside,
            Entry::Excused(_) => ActorRole::Obstacle,
        })
        .collect())
}

/// A lower speed limit over a stretch of the route, in route-table stations:
/// `speed_mps` from `from_m` to `to_m`, and before `from_m` the speed from
/// which braking at `decel_mps2` reaches it at `from_m`, so a plan starts
/// slowing early enough.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeedZone {
    pub from_m: f64,
    pub to_m: f64,
    pub speed_mps: f64,
    pub decel_mps2: f64,
    /// `speed_limit` lets a plan exceed a limit by its tolerance; a hard
    /// zone is held that much under `speed_mps` (no lower than half of it),
    /// so it is kept to.
    pub hard: bool,
}

impl SpeedZone {
    /// The zone's limit at `station`, with the rule's `tolerance_mps`;
    /// meaningless past `to_m`, where [`SpeedZone::limit_m`] is `+inf`.
    fn limit<R: Real>(&self, station: R, tolerance_mps: f64) -> R {
        let speed = if self.hard {
            (self.speed_mps - tolerance_mps).max(0.5 * self.speed_mps)
        } else {
            self.speed_mps
        };
        if station.v() >= self.from_m {
            R::cst(speed)
        } else {
            ((-station + self.from_m) * (2.0 * self.decel_mps2) + speed * speed).sqrt()
        }
    }

    /// [`SpeedZone::limit`] at `f64`, `+inf` past `to_m`.
    pub fn limit_m(&self, station: f64, tolerance_mps: f64) -> f64 {
        if station > self.to_m {
            f64::INFINITY
        } else {
            self.limit(station, tolerance_mps)
        }
    }
}

/// Times at which the acceleration profile is pinned, spread over the
/// horizon; the first is the measured acceleration, not a parameter.
pub fn knot_times_s(horizon: &Horizon) -> [f64; N_KNOTS] {
    let duration = horizon.duration_s();
    knot_times_from(duration / (N_KNOTS - 1) as f64, duration)
}

/// Knot times with the first parameter knot at `first_s` and the rest
/// evenly from there to `duration_s`.
fn knot_times_from(first_s: f64, duration_s: f64) -> [f64; N_KNOTS] {
    let spacing = (duration_s - first_s) / (N_KNOTS - 2) as f64;
    let mut out = [0.0; N_KNOTS];
    for (i, t) in out.iter_mut().enumerate().skip(1) {
        *t = first_s + (i - 1) as f64 * spacing;
    }
    out
}

/// The largest acceleration change one knot interval may carry: bounding the
/// change bounds the jerk of the piecewise-linear profile by construction.
pub fn knot_step_limit(limits: &Limits, horizon: &Horizon) -> f64 {
    step_limit_for(limits, horizon.duration_s() / (N_KNOTS - 1) as f64)
}

/// The jerk-bounded acceleration change over an interval of `spacing_s`.
fn step_limit_for(limits: &Limits, spacing_s: f64) -> f64 {
    limits.plan_jerk_limit() * spacing_s
}

/// Which accelerations a plan's parameters map to: the same parameters are
/// a different plan in each, so a plan is its parameters *and* its envelope
/// ([`Plan`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Envelope {
    /// Within the comfort bounds (`Limits::plan_accel_envelope`), the
    /// acceleration changing at no more than the plan's jerk limit, its knots
    /// spread evenly over the horizon: every plan an ordinary step drives.
    #[default]
    Comfort,
    /// Braking down to `Limits::emergency_decel_mps2`, reached within one
    /// plan step as the emergency plan does ([`crate::fallback`]), and the
    /// knots after it spread over the rest of the horizon at the plan's jerk
    /// limit. What the optimizer searches when no comfortable plan keeps the
    /// hard rules (`optimizer`): `comfort` is a soft rule, and breaking it is
    /// the right price for keeping one that is hard.
    Emergency,
}

/// A plan: its parameters, and the envelope they map through.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub params: Params,
    #[serde(default)]
    pub envelope: Envelope,
}

/// An [`Envelope`] made concrete for a config: the accelerations a knot may
/// take, the knots' times, how far each interval may move the profile, and
/// how far either side of the route a lateral parameter reaches. It depends
/// on the config alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeBounds {
    pub envelope: Envelope,
    pub lowest: f64,
    pub highest: f64,
    pub times: [f64; N_KNOTS],
    pub steps: [f64; N_KNOTS - 1],
    pub lane_half_width_m: f64,
}

impl Envelope {
    pub fn bounds(self, config: &StlDriverConfig) -> EnvelopeBounds {
        let (limits, horizon) = (&config.limits, &config.horizon);
        let (lowest, highest) = limits.plan_accel_envelope();
        let duration = horizon.duration_s();
        let (lowest, times, steps) = match self {
            Envelope::Comfort => (
                lowest,
                knot_times_s(horizon),
                [knot_step_limit(limits, horizon); N_KNOTS - 1],
            ),
            Envelope::Emergency => {
                let lowest = -limits.emergency_decel_mps2.max(-lowest);
                // The first knot one plan step in (no later than the even
                // spacing would put it), the rest evenly over what is left.
                let first = horizon.step_s.min(duration / (N_KNOTS - 1) as f64);
                let times = knot_times_from(first, duration);
                let mut steps = [step_limit_for(limits, times[2] - times[1]); N_KNOTS - 1];
                // Anywhere in the envelope within the first step.
                steps[0] = highest - lowest;
                (lowest, times, steps)
            }
        };
        EnvelopeBounds {
            envelope: self,
            lowest,
            highest,
            times,
            steps,
            lane_half_width_m: limits.lane_half_width_m,
        }
    }
}

/// The largest fraction of its bound a parameter is laid out at
/// ([`atanh_clamped`]): a knot a plan is seeded with walks at most this
/// much of a step from the last.
pub const MAX_PARAM_FRACTION: f64 = 0.999;

/// `atanh`, kept off the asymptote where it is infinite.
pub(crate) fn atanh_clamped(fraction: f64) -> f64 {
    fraction
        .clamp(-MAX_PARAM_FRACTION, MAX_PARAM_FRACTION)
        .atanh()
}

/// Parameters whose acceleration knots walk towards `knots`, each as far
/// as one step of `bounds` from the last allows, and whose path holds the
/// route's centre: the inverse of [`map_params`], from the measured
/// acceleration.
pub fn knot_params(knots: [f64; 4], bounds: &EnvelopeBounds, accel0_mps2: f64) -> Params {
    let (lowest, highest) = (bounds.lowest, bounds.highest);
    let mut current = accel0_mps2.clamp(lowest, highest);
    let mut logits = [0.0; N_PARAMS];
    for ((logit, knot), step) in logits.iter_mut().zip(knots).zip(bounds.steps) {
        let delta = (knot.clamp(lowest, highest) - current).clamp(-step, step);
        current += delta;
        *logit = atanh_clamped(delta / step);
    }
    logits
}

/// The lateral parameters of a path that holds `offset_m` from the route:
/// the inverse of [`map_params`]'s lateral mapping.
pub fn offset_params(offset_m: f64, bounds: &EnvelopeBounds) -> [f64; 2] {
    [atanh_clamped(offset_m / bounds.lane_half_width_m); 2]
}

/// Unconstrained parameters to acceleration knots and lateral offsets
/// (`_map_params`): jerk-bounded changes from the measured acceleration,
/// walked. The knots are left unclamped: [`kinematics`] clamps the profile
/// between them just inside the envelope, so that a walk past the envelope
/// reaches it at the walk's own jerk and holds it there. Clamping the knots
/// instead made every ramp into the envelope a straight line to the next
/// knot, a quarter of the horizon away, at a jerk that fell as the measured
/// acceleration neared the envelope: replanned every step, the braking crept
/// up to the envelope instead of ramping in at the jerk limit, and a turn
/// seen late was entered at 3.7 m/s for its 2.
fn map_params<R: Real>(
    params: &[R; N_PARAMS],
    accel0: f64,
    bounds: &EnvelopeBounds,
) -> ([R; N_KNOTS], [R; 2]) {
    let mut knots = [R::cst(accel0); N_KNOTS];
    let mut sum = R::cst(accel0);
    for i in 0..4 {
        sum += params[i].tanh() * bounds.steps[i];
        knots[i + 1] = sum;
    }
    let offsets = [
        params[4].tanh() * bounds.lane_half_width_m,
        params[5].tanh() * bounds.lane_half_width_m,
    ];
    (knots, offsets)
}

/// The piecewise-linear acceleration profile at `t` (`_interpolate_knots`):
/// half-open segments, the first closed; past the final knot, the last value.
fn interpolate_knots<R: Real>(knots: &[R; N_KNOTS], t: f64, times: &[f64; N_KNOTS]) -> R {
    if t > times[N_KNOTS - 1] {
        return knots[N_KNOTS - 1];
    }
    for i in 0..N_KNOTS - 1 {
        let (a, b) = (times[i], times[i + 1]);
        let inside = if i == 0 {
            t >= a && t <= b
        } else {
            t > a && t <= b
        };
        if inside {
            let w = ((t - a) / (b - a)).clamp(0.0, 1.0);
            return knots[i] + (knots[i + 1] - knots[i]) * w;
        }
    }
    R::cst(0.0)
}

/// The integrated plan (`_kinematics`).
#[derive(Clone, Debug)]
pub struct Kinematics<R> {
    pub raw_speed: Vec<R>,
    pub speed: Vec<R>,
    pub station: Vec<R>,
    pub accel: Vec<R>,
    pub jerk: Vec<R>,
    pub offset: Vec<R>,
    /// `d'`, the offset's rate along the route, while the plan's offset is
    /// still settling (0 before it sets out and once it has settled), as
    /// `offset_ss` is `d''`.
    pub offset_s: Vec<R>,
    pub offset_ss: Vec<R>,
    /// Whether the plan's path turns no tighter than the ego may, nor its
    /// curvature changes faster than its wheels turn, wherever it moves
    /// ([`bounded_span_m`]): the plan a search may drive. A plan whose
    /// offsets no span keeps within them does not set out across: it holds
    /// the offset the ego is at, and is turnable only if that is.
    pub turnable: bool,
}

/// Distance over which a plan's lateral offset settles from the ego's to
/// where the plan takes it, m: `max(8 m, cruise x horizon)`.
pub fn offset_settle_m(config: &StlDriverConfig) -> f64 {
    8.0f64.max(config.cruise_speed_mps * config.horizon.duration_s())
}

/// Distance over which a plan from `speed_mps` settles its lateral offset,
/// m, as [`kinematics`] lays its path out: as far as the ego covers in the
/// horizon at that speed, 8 m at least and [`offset_settle_m`] at most.
pub fn offset_settle_at_m(config: &StlDriverConfig, speed_mps: f64) -> f64 {
    8.0f64
        .max(speed_mps.max(0.0) * config.horizon.duration_s())
        .min(offset_settle_m(config))
}

/// Distance covered in `duration_s` speeding up from `speed0_mps` at
/// `accel_mps2` to `top_mps` and holding it there, m: the motion
/// `makes_progress`'s pace and a pass's look ahead are reckoned with.
/// `speed0_mps` is at most `top_mps`.
pub fn ramp_distance_m(speed0_mps: f64, top_mps: f64, accel_mps2: f64, duration_s: f64) -> f64 {
    let ramp_s = duration_s.min((top_mps - speed0_mps) / accel_mps2);
    let ramp_m = speed0_mps * ramp_s + 0.5 * accel_mps2 * ramp_s.powi(2);
    let end_speed = speed0_mps + accel_mps2 * ramp_s;
    ramp_m + end_speed * (duration_s - ramp_s)
}

/// How long the motion of [`ramp_distance_m`] takes to cover `distance_m`,
/// s: its inverse. `top_mps` is positive.
pub fn ramp_time_s(speed0_mps: f64, top_mps: f64, accel_mps2: f64, distance_m: f64) -> f64 {
    let distance = distance_m.max(0.0);
    let ramp_s = (top_mps - speed0_mps) / accel_mps2;
    let ramp_m = (top_mps * top_mps - speed0_mps * speed0_mps) / (2.0 * accel_mps2);
    if distance >= ramp_m {
        return ramp_s + (distance - ramp_m) / top_mps;
    }
    ((speed0_mps * speed0_mps + 2.0 * accel_mps2 * distance).sqrt() - speed0_mps) / accel_mps2
}

/// The furthest `makes_progress` pays a plan to go over the horizon, m:
/// as far as the target speed allows, the speed reference's distance where
/// it is above the target ([`speed_reference`]: slowing down to a limit
/// that dropped below the speed) and the target's elsewhere. A plan from
/// below the target cannot reach it; one from above it covers it slowing
/// down as the reference does, so nothing is paid for staying over the
/// target. Zones are not read: the ceiling is the scalar target's, and
/// `zoned_progress_target_m` keeps the distance asked for short of them.
pub fn progress_ceiling_m(inputs: &RolloutInputs, config: &StlDriverConfig) -> f64 {
    let target = inputs.speed_limit_mps.max(0.0);
    let step = config.horizon.step_s;
    // At the mean of each step's speeds, as the rollout integrates.
    let mut before = inputs.speed0_mps.max(target);
    let mut covered = 0.0;
    for t in 0..config.horizon.n_steps {
        let reference = inputs.speed_reference_mps.get(t).copied().unwrap_or(0.0);
        let speed = reference.max(target);
        covered += 0.5 * (before + speed) * step;
        before = speed;
    }
    covered
}

/// The integrated plan of `params` in `bounds`.
pub fn kinematics<R: Real>(
    params: &[R; N_PARAMS],
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    bounds: &EnvelopeBounds,
) -> Kinematics<R> {
    let horizon = &config.horizon;
    let dt = horizon.step_s;
    let n = horizon.n_steps;
    let (knots, offsets) = map_params(params, inputs.accel0_mps2, bounds);
    // A comfortable plan brakes no harder than the situation asks for
    // ([`braking_need_mps2`]); the emergency envelope as hard as it allows.
    let lowest = match (bounds.envelope, inputs.braking_need_mps2) {
        (Envelope::Comfort, Some(need)) => bounds.lowest.max(-need),
        _ => bounds.lowest,
    };
    let times = bounds.times;
    let reference = offset_settle_m(config);
    let d0 = inputs.offset0_m;
    let bend = (offsets[1] - offsets[0] * 2.0 + d0) * 2.0 / (reference * reference);
    let mut k = Kinematics {
        raw_speed: Vec::with_capacity(n),
        speed: Vec::with_capacity(n),
        station: Vec::with_capacity(n),
        accel: Vec::with_capacity(n),
        jerk: Vec::with_capacity(n),
        offset: Vec::with_capacity(n),
        offset_s: Vec::with_capacity(n),
        offset_ss: Vec::with_capacity(n),
        turnable: true,
    };
    let mut accel_sum = R::cst(0.0);
    let mut speed_sum = R::cst(0.0);
    let mut previous = R::cst(inputs.accel0_mps2);
    let mut speed_before = R::cst(inputs.speed0_mps.max(0.0));
    for i in 0..n {
        let t = (i + 1) as f64 * dt;
        let commanded = interpolate_knots(&knots, t, &times).clamp(lowest, bounds.highest);
        accel_sum += commanded;
        // Floored at zero by a clamp, not a softplus: a softplus reports a
        // stopped car as creeping, and the phantom acceleration that implies
        // puts `comfort` out of reach of any plan pulling away from rest.
        let raw_speed = accel_sum * dt + inputs.speed0_mps;
        let speed = raw_speed.clamp_min(0.0);
        // The distance a step covers at the mean of its speeds, the exact one
        // under its constant acceleration: the speed at its end alone puts
        // every station `accel * dt^2 / 2` further on per step, and a tracker
        // that reads the plan's speeds off its points (time_indexed) then
        // chases a speed `accel * dt / 2` above the plan's, accelerating
        // harder than the plan does.
        speed_sum += (speed_before + speed) * 0.5;
        speed_before = speed;
        let station = speed_sum * dt + inputs.station0_m;
        k.raw_speed.push(raw_speed);
        k.speed.push(speed);
        k.station.push(station);
        // Acceleration and jerk as commanded, not differenced from the
        // floored speed, whose kink at rest is no jerk anyone feels.
        k.accel.push(commanded);
        k.jerk.push((commanded - previous) / dt);
        previous = commanded;
    }
    // With the ego's heading known, the path is a sextic Bezier that sets
    // out along it with the curvature the ego is steering and settles along
    // the route with none: its first three control points on the ego's
    // offset, heading and curvature, its last three at the offset it
    // settles at, so neither the heading nor the curvature the path asks
    // for steps. (A path free to set out at any angle asked a vehicle at
    // rest to turn 13 deg in the plan's first 0.1 s.) It settles over as
    // far as the ego covers in the horizon at the speed it has (8 m at
    // least -- the floor of `offset_settle_m` -- and `offset_settle_m` at
    // most), or further, as far as keeps the curvature changing no faster
    // than the ego's wheels can turn ([`rate_bounded_span_m`]), and as far
    // as keeps the path, the route's curvature with the offset's, no
    // tighter than the ego may turn at the speed (`max_curvature_at`,
    // [`bounded_span_m`]): a 1.7 m offset settled over 8 m asked a bus at
    // 2 m/s to turn at 20 deg/m on a straight.
    let plant = config.steering.plant();
    // `config.max_curvature_at`, on the plant built once here.
    let max_curvature_at = |speed: f64| {
        crate::steering::max_curvature_at(config.limits.max_curvature_per_m, plant.as_ref(), speed)
    };
    let sextic = inputs.offset_slope0.map(|slope0| {
        let base = offset_settle_at_m(config, inputs.speed0_mps);
        // Where the path sets out bending: as the free path through the
        // plan's offsets would (the quartic with the ego's heading over
        // the span), but no further from the curvature the ego is steering
        // than its wheels turn in the one plan interval (a row) it has
        // before the plan after this one ([`Plant::reachable`]): at rest as
        // under way, the wheels turn at their rate whether or not the ego
        // moves.
        let curve0 = inputs.offset_curve0;
        // The route's own curvature on a piece: the least and the largest at
        // the table's samples about it.
        let route_bend = |from: f64, to: f64| -> (f64, f64) {
            let size = inputs.route_curvature.len();
            let index = |s: f64| ((s / inputs.route_ds).floor().max(0.0) as usize).min(size - 1);
            let (a, b) = (index(from.min(to)), (index(from.max(to)) + 1).min(size - 1));
            inputs.route_curvature[a..=b]
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), k| {
                    (lo.min(*k), hi.max(*k))
                })
        };
        // The most the offset may curve where the path sets out and still
        // keep the path within what the ego may turn at its speed
        // (`max_curvature_at`, [`path_curvature`] solved for the
        // offset's curvature) -- or within what it is steering, if that is
        // more. Past both, each plan set out at the last one's curvature and
        // a row's turn of the wheels more: the plans of a bus going round a
        // parked car at walking pace, lagging them, tightened step by step
        // to well past what it may turn, and its box swung over a metre
        // outside the plan's.
        let set_out_room = {
            let (lo, hi) = route_bend(inputs.station0_m, inputs.station0_m);
            let bend = if lo.abs() > hi.abs() { lo } else { hi };
            let q = 1.0 - bend * d0;
            let allowed = max_curvature_at(inputs.speed0_mps.max(0.0));
            let (lo, hi) = if q > 0.0 && allowed.is_finite() {
                // [`path_curvature`] is `k c / q + c^3 x / q^2`, `x` the
                // offset's curvature and `k s^2 / q`: within `+-allowed`.
                let slope_sq = slope0 * slope0;
                let c = 1.0 / (1.0 + slope_sq / (q * q)).sqrt();
                let x = |kappa: f64| (kappa - bend * c / q) * q * q / (c * c * c);
                let shift = bend * slope_sq / q;
                (x(-allowed) - shift, x(allowed) - shift)
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            };
            (lo.min(curve0), hi.max(curve0))
        };
        // Over the span it settles in, not `base` alone: set out as the
        // quartic over `base` would, the curvature had no span to ease
        // into, and a plan that had to set out at the edge of what the ego
        // may turn (heading off its way, from rest) broke it at once at
        // every span, and the ego stood for good.
        let shape_for = |first: f64, span: f64| {
            let wanted = {
                let c1 = d0 + slope0 * span / 4.0;
                12.0 * (first - 2.0 * c1 + d0) / (span * span)
            };
            SetOut {
                d0,
                slope0,
                curve0: match &plant {
                    Some(p) => {
                        let (lo, hi) = p.reachable(curve0, inputs.speed0_mps, dt);
                        // (The room takes in the curvature steered, so the
                        // two ranges meet.)
                        wanted.clamp(lo.max(set_out_room.0), hi.min(set_out_room.1))
                    }
                    None => wanted.clamp(set_out_room.0, set_out_room.1),
                },
            }
        };
        let profile: Vec<(f64, f64)> = std::iter::once((inputs.station0_m, inputs.speed0_mps))
            .chain(k.station.iter().zip(&k.speed).map(|(s, v)| (s.v(), v.v())))
            .collect();
        let fit = |pair: [f64; 2]| {
            let span = bounded_span_m(
                base,
                &|span| shape_for(pair[0], span),
                pair,
                &profile,
                plant.as_ref(),
                &route_bend,
                &max_curvature_at,
            );
            (shape_for(pair[0], span.unwrap_or(base)), span)
        };
        // No span keeps the offsets asked for within what the ego may turn:
        // the plan does not set out across, but holds the offset the ego is
        // at -- and is no plan to drive unless that keeps within it (a plan
        // slower, or stopping short, may: the search's filter).
        let (shape, span, settles_at, turnable) = match fit([offsets[0].v(), offsets[1].v()]) {
            (shape, Some(span)) => (shape, span, offsets, true),
            _ => {
                let held = [R::cst(d0), R::cst(d0)];
                match fit([d0, d0]) {
                    (shape, Some(span)) => (shape, span, held, true),
                    (shape, None) => (shape, base, held, false),
                }
            }
        };
        let [c0, c1, c2] = shape.controls(span);
        (
            span,
            turnable,
            [
                R::cst(c0),
                R::cst(c1),
                R::cst(c2),
                settles_at[0],
                settles_at[1],
                settles_at[1],
                settles_at[1],
            ],
        )
    });
    k.turnable = sextic.as_ref().is_none_or(|(_, turnable, _)| *turnable);
    for i in 0..n {
        let station = k.station[i];
        // Lateral offset as a function of distance travelled, so braking
        // does not also swerve: a Bezier from the measured offset.
        let span = sextic.as_ref().map_or(reference, |(span, _, _)| *span);
        let raw_progress = (station - inputs.station0_m) / span;
        let p = raw_progress.clamp(0.0, 1.0);
        let q = -p + 1.0;
        let (offset, slope, curve, inside) = match &sextic {
            None => {
                let offset = q * q * d0 + p * q * offsets[0] * 2.0 + p * p * offsets[1];
                // The Bezier's slope along the route: `dd/dp / reference`.
                let slope =
                    (q * (offsets[0] - d0) + p * (offsets[1] - offsets[0])) * 2.0 / reference;
                let inside = raw_progress.v() > 0.0 && raw_progress.v() < 1.0;
                (offset, slope, bend, inside)
            }
            Some((span, _, c)) => {
                let (offset, slope, curve) = sextic_at(c, p, q, *span);
                // At rest, where it sets out, the path already points the
                // way the ego does.
                (offset, slope, curve, raw_progress.v() < 1.0)
            }
        };
        k.offset.push(offset);
        k.offset_s.push(if inside { slope } else { R::cst(0.0) });
        k.offset_ss.push(if inside { curve } else { R::cst(0.0) });
    }
    k
}

pub(crate) fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

/// Where a plan's sextic path sets out from: the ego's offset, the slope of
/// its heading and the curvature it is steering, all against the route.
#[derive(Clone, Copy, Debug)]
pub struct SetOut {
    pub d0: f64,
    pub slope0: f64,
    pub curve0: f64,
}

impl SetOut {
    /// The first three control points of a sextic over `span` that sets
    /// out at `d0` with slope `slope0` and curvature `curve0`:
    /// `B'(0) = 6 (c1 - c0)` and `B''(0) = 30 (c2 - 2 c1 + c0)`, over `span`
    /// and `span^2`.
    pub fn controls(&self, span: f64) -> [f64; 3] {
        let c1 = self.d0 + self.slope0 * span / 6.0;
        let c2 = 2.0 * c1 - self.d0 + self.curve0 * span * span / 30.0;
        [self.d0, c1, c2]
    }
}

/// The offset, its slope and its second derivative along the route of the
/// sextic Bezier `c` over `span`, at `p` of the way (`q = 1 - p`).
pub(crate) fn sextic_at<R: Real>(c: &[R; 7], p: R, q: R, span: f64) -> (R, R, R) {
    let bernstein = |coefficients: &[R], degree: usize| -> R {
        let mut sum = R::cst(0.0);
        let mut choose = 1.0;
        for (i, b) in coefficients.iter().enumerate() {
            let mut term = *b * choose;
            for _ in 0..(degree - i) {
                term = term * q;
            }
            for _ in 0..i {
                term = term * p;
            }
            sum += term;
            choose = choose * (degree - i) as f64 / (i + 1) as f64;
        }
        sum
    };
    let first: Vec<R> = (0..6).map(|i| c[i + 1] - c[i]).collect();
    let second: Vec<R> = (0..5).map(|i| first[i + 1] - first[i]).collect();
    (
        bernstein(c, 6),
        bernstein(&first, 5) * 6.0 / span,
        bernstein(&second, 4) * 30.0 / (span * span),
    )
}

/// The shortest span, from `base` on, over which the sextic that sets out
/// as `shape` and passes `offsets` (its free control point, then the offset
/// it settles at) changes its curvature no faster than the ego's wheels
/// let it (`plant`, [`Plant::curvature_rate`]) along the plan's speed
/// profile (`profile`: `(station, speed)` where it starts and at every
/// row). `dk/dt = v d3`, with `d3` the third derivative of the offset along
/// the route: a cubic Bernstein polynomial in the progress `p` along the
/// span, `120 / span^3` times the control points' third differences; the
/// curvature `d2`, a quartic, `30 / span^2` times their second ones.
/// Between two rows `|d3|` is no larger than the largest of the cubic's
/// control points on that piece of the span (its blossom at the piece's
/// ends), the speed no larger than the faster row's, and the share of the
/// lock the wheels have no smaller than the least between the two rows'
/// speeds -- so the bound holds everywhere along the plan, by construction,
/// not only at the rows. The rate is the falling one only on a piece where
/// the curvature is sure to be shrinking: the quartic's control points on
/// it all of one sign and the cubic's none of that sign; else the rising
/// one. Past the span the path runs along the route, `d3` 0. Found by
/// doubling, then bisecting to a part in 10^12. The route's own curvature
/// is not in it: a route that turns faster than this is the route's.
pub fn rate_bounded_span_m(
    base: f64,
    shape: &SetOut,
    offsets: [f64; 2],
    profile: &[(f64, f64)],
    plant: &Plant,
) -> f64 {
    bounded_span_m(
        base,
        &|_| *shape,
        offsets,
        profile,
        Some(plant),
        &|_, _| (0.0, 0.0),
        &|_| f64::INFINITY,
    )
    // A long enough span bends as slowly as any rate asks.
    .unwrap_or(f64::INFINITY)
}

/// [`rate_bounded_span_m`], the wheels' rate bound only with `plant` given,
/// and also as far as keeps the path no tighter than the ego may turn: on
/// each piece of the span between two rows, the path's curvature, bounded
/// from the route's there (`route_bend(from_station, to_station)`, its least
/// and largest, signed) and the offset's (the sextic's, its slope's and its
/// curvature's control points on the piece, which bound them there), keeps
/// within `limit(speed)` at the faster row's speed -- or within what the ego
/// is steering where it sets out, if that is more: what it steers now it
/// can. Riding `d` off a bend of curvature `k` tightens it to
/// `k / (1 - k d)`, and the offset's own bending adds to that
/// ([`path_curvature_reach`]). Where the route alone turns tighter than the
/// ego may, the piece is the route's, as the rate bound leaves the route's
/// own curvature to the route.
///
/// The shortest span that keeps both, found by doubling from `base`, then
/// bisecting to a part in 10^12. A span that settles later leaves the offset
/// larger where a bend comes, so a longer span need not keep what a shorter
/// one breaks: where none of the doublings keeps both, none -- no span of
/// these offsets is one the ego can drive.
pub fn bounded_span_m(
    base: f64,
    shape_at: &dyn Fn(f64) -> SetOut,
    offsets: [f64; 2],
    profile: &[(f64, f64)],
    plant: Option<&Plant>,
    route_bend: &dyn Fn(f64, f64) -> (f64, f64),
    limit: &dyn Fn(f64) -> f64,
) -> Option<f64> {
    let station0 = profile.first().map_or(0.0, |r| r.0);
    // What does not depend on the span, read once rather than at each span
    // tried: the route's bend where the plan sets out, and on each piece
    // the plan moves over its speed, what the ego may turn at it, the
    // route's bend there and the least share of the lock the wheels have.
    let bend_now = route_bend(station0, station0);
    let pieces: Vec<Piece> = profile
        .windows(2)
        // (A station that is not a number makes a piece, as it always has.)
        .filter(|w| w[1].0 > w[0].0 || w[0].0.is_nan() || w[1].0.is_nan())
        .map(|w| {
            let speed = w[0].1.max(w[1].1).max(0.0);
            Piece {
                from: w[0].0,
                to: w[1].0,
                speed,
                allowed: limit(speed),
                bend: route_bend(w[0].0, w[1].0),
                authority: plant.map(|plant| plant.least_authority(w[0].1, w[1].1)),
            }
        })
        .collect();
    // Whether no piece asks for more than it may at `span`: its worst ratio
    // of what it asks to what it may no more than 1. A ratio that is not a
    // number counts for none, as the largest of them leaves it out; the
    // first piece past 1 settles it.
    let keeps = |span: f64| -> bool {
        let shape = shape_at(span);
        let steering_now = {
            let (lo, hi) = bend_now;
            let k = if lo.abs() > hi.abs() { lo } else { hi };
            let q = 1.0 - k * shape.d0;
            if q > 0.0 {
                path_curvature(k, q, shape.curve0, shape.slope0).abs()
            } else {
                0.0
            }
        };
        let [c0, c1, c2] = shape.controls(span);
        let (f, e) = (offsets[0], offsets[1]);
        let c = [c0, c1, c2, f, e, e, e];
        let scale3 = 120.0 / (span * span * span);
        let b: [f64; 4] =
            std::array::from_fn(|i| scale3 * (c[i + 3] - 3.0 * c[i + 2] + 3.0 * c[i + 1] - c[i]));
        let scale2 = 30.0 / (span * span);
        let k: [f64; 5] = std::array::from_fn(|i| scale2 * (c[i + 2] - 2.0 * c[i + 1] + c[i]));
        let scale1 = 6.0 / span;
        let slope: [f64; 6] = std::array::from_fn(|i| scale1 * (c[i + 1] - c[i]));
        let largest_of = |xs: &[f64]| xs.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        // A piece the plan stands still over is no path to turn on: left
        // out of `pieces`.
        pieces.iter().all(|part| {
            let at = |s: f64| ((s - station0) / span).clamp(0.0, 1.0);
            let (lo, hi) = (at(part.from), at(part.to));
            let speed = part.speed;
            // Past the span the offset is held: still riding the route.
            let (d, d1, d2, d3) = if lo >= 1.0 {
                ([e; 7], [0.0; 6], [0.0; 5], [0.0; 4])
            } else {
                (
                    piece(&c, lo, hi),
                    piece(&slope, lo, hi),
                    piece(&k, lo, hi),
                    piece(&b, lo, hi),
                )
            };
            let mut ratio = 0.0f64;
            let allowed = part.allowed;
            let (k_lo, k_hi) = part.bend;
            let bend = k_lo.abs().max(k_hi.abs());
            if allowed.is_finite() && bend < allowed {
                let (d_lo, d_hi) = d
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                        (a.min(*x), b.max(*x))
                    });
                let kd = [k_lo * d_lo, k_lo * d_hi, k_hi * d_lo, k_hi * d_hi];
                let fold = |f: fn(f64, f64) -> f64, from: f64, xs: &[f64]| {
                    xs.iter().fold(from, |m, x| f(m, *x))
                };
                let q_lo = 1.0 - fold(f64::max, f64::NEG_INFINITY, &kd);
                let q_hi = 1.0 - fold(f64::min, f64::INFINITY, &kd);
                ratio = if q_lo <= 0.0 {
                    f64::INFINITY
                } else {
                    let d1_lo = fold(f64::min, f64::INFINITY, &d1);
                    let d1_hi = fold(f64::max, f64::NEG_INFINITY, &d1);
                    let slope_sq = if d1_lo <= 0.0 && d1_hi >= 0.0 {
                        [0.0, (d1_lo * d1_lo).max(d1_hi * d1_hi)]
                    } else {
                        let (a, b) = (d1_lo * d1_lo, d1_hi * d1_hi);
                        [a.min(b), a.max(b)]
                    };
                    let tightest = path_curvature_reach(
                        [k_lo, k_hi],
                        [q_lo, q_hi],
                        [
                            fold(f64::min, f64::INFINITY, &d2),
                            fold(f64::max, f64::NEG_INFINITY, &d2),
                        ],
                        slope_sq,
                    );
                    (tightest - CURVATURE_ROUNDING) / allowed.max(steering_now)
                };
            }
            if let (Some(plant), Some(authority)) = (plant, part.authority) {
                let sign = if d2.iter().all(|x| *x > 0.0) {
                    1.0
                } else if d2.iter().all(|x| *x < 0.0) {
                    -1.0
                } else {
                    0.0
                };
                let shrinking = sign != 0.0 && d3.iter().all(|x| sign * x <= 0.0);
                let rate = plant.curvature_rate(authority, !shrinking);
                let asked = largest_of(&d3) * speed;
                if asked > 0.0 {
                    ratio = ratio.max(if rate > 0.0 {
                        asked / rate
                    } else {
                        f64::INFINITY
                    });
                }
            }
            ratio <= 1.0 || ratio.is_nan()
        })
    };
    // A span 2^40 times the base is past any plan: its pieces are the
    // offset where it sets out.
    double_then_bisect(base, keeps, 40, 1e-12)
}

/// A piece of a plan between two rows, as [`bounded_span_m`] reads it at
/// every span: the stations it runs between, the faster row's speed (not
/// negative), what the ego may turn at that speed, the route's least and
/// largest curvature over it and, with a plant, the least share of the lock
/// the wheels have between the rows' speeds.
struct Piece {
    from: f64,
    to: f64,
    speed: f64,
    allowed: f64,
    bend: (f64, f64),
    authority: Option<f64>,
}

/// The least of `base` and its doublings `base 2^k`, `k` in `1..=doublings`,
/// that `keeps`, bisected down from it towards the last that did not until
/// the two are within `relative` of it: `base` if it keeps itself, `None`
/// if none of the doublings does.
pub(crate) fn double_then_bisect(
    base: f64,
    keeps: impl Fn(f64) -> bool,
    doublings: usize,
    relative: f64,
) -> Option<f64> {
    if keeps(base) {
        return Some(base);
    }
    let (mut lo, mut hi) = (base, base * 2.0);
    let mut doubled = 0;
    while !keeps(hi) {
        doubled += 1;
        if doubled >= doublings {
            return None;
        }
        lo = hi;
        hi *= 2.0;
    }
    while hi - lo > hi * relative {
        let mid = 0.5 * (lo + hi);
        if keeps(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(hi)
}

/// The curvature of a path at offset `d` off a route, 1/m, signed as the
/// route's: the Frenet curvature
/// `(k + cos^2(t) (d'' + k d' tan(t)) / q) cos(t) / q`, `q = 1 - k d`,
/// `tan(t) = d' / q`, for a route curving `k`, the offset curving `d''` and
/// sloping `d'` along it.
pub fn path_curvature(k: f64, q: f64, offset_curve: f64, offset_slope: f64) -> f64 {
    let slope_sq = offset_slope * offset_slope;
    let c = 1.0 / (1.0 + slope_sq / (q * q)).sqrt();
    (k * c + c * c * c * (offset_curve + k * slope_sq / q) / q) / q
}

/// The most a path can curve, either way, 1/m, on a piece where the route
/// curves `k` in `[k_lo, k_hi]`, `q = 1 - k d` lies in `[q_lo, q_hi]`
/// (positive) and the offset's curvature and the square of its slope along
/// the route in `d2` and `d1_sq` ([`path_curvature`]): at the corners of
/// that box, and where the curvature turns over as the cosine of the
/// heading off the route goes from its least to 1. Signed: where the
/// offset curves against the route the two take from each other. (Summed
/// in size, a bus on a pass's taper, heading off it and curving back, was
/// read as turning half as tight again as it may, at any span, and stood
/// behind a pedestrian for good.)
pub fn path_curvature_reach(
    [k_lo, k_hi]: [f64; 2],
    [q_lo, q_hi]: [f64; 2],
    [d2_lo, d2_hi]: [f64; 2],
    [s_lo, s_hi]: [f64; 2],
) -> f64 {
    let mut most = 0.0f64;
    let c_lo = 1.0 / (1.0 + s_hi / (q_lo * q_lo)).sqrt();
    for k in [k_lo, k_hi] {
        for q in [q_lo, q_hi] {
            for d2 in [d2_lo, d2_hi] {
                for slope_sq in [s_lo, s_hi] {
                    // `k c / q + c^3 x / q^2`, over the cosine `c`.
                    let x = d2 + k * slope_sq / q;
                    let at = |c: f64| (k * c / q + c * c * c * x / (q * q)).abs();
                    most = most.max(at(c_lo)).max(at(1.0));
                    if x != 0.0 {
                        let turn_sq = -k * q / (3.0 * x);
                        if turn_sq > c_lo * c_lo && turn_sq < 1.0 {
                            most = most.max(at(turn_sq.sqrt()));
                        }
                    }
                }
            }
        }
    }
    most
}

/// How far past its room [`bounded_span_m`] lets an offset's curvature be,
/// 1/m: rounding, not turning.
const CURVATURE_ROUNDING: f64 = 1e-12;

/// The blossom (polar form) of the Bernstein polynomial `b` at `lo` taken
/// `N - 1 - his` times and `hi` `his` times: de Casteljau's steps, one
/// parameter each. At `[a, a, b]` and the like, the control points of the
/// polynomial on `[a, b]`.
fn blossom<const N: usize>(b: &[f64; N], lo: f64, hi: f64, his: usize) -> f64 {
    let mut level = *b;
    for step in 0..N - 1 {
        let u = if step < N - 1 - his { lo } else { hi };
        for i in 0..N - 1 - step {
            level[i] = level[i] * (1.0 - u) + level[i + 1] * u;
        }
    }
    level[0]
}

/// The control points of the Bernstein polynomial `b` on `[lo, hi]`: its
/// blossom at `lo` repeated, then `hi` taking over one at a time.
fn piece<const N: usize>(b: &[f64; N], lo: f64, hi: f64) -> [f64; N] {
    std::array::from_fn(|j| blossom(b, lo, hi, j))
}

/// Centreline point, unit tangent and curvature at a station
/// (`_lookup_centreline`): the index from the value alone, the fractional
/// part live; the point extrapolated past the table's ends, the tangent and
/// curvature held there.
#[inline]
pub(crate) fn lookup_centreline<R: Real>(
    station: R,
    inputs: &RolloutInputs,
) -> ([R; 2], [R; 2], R) {
    let size = inputs.route_xy.len();
    let index_real = station / inputs.route_ds;
    let lower = (index_real.v().floor().max(0.0) as usize).min(size - 2);
    let weight = index_real - lower as f64;
    let held = weight.clamp(0.0, 1.0);
    let (a, b) = (inputs.route_xy[lower], inputs.route_xy[lower + 1]);
    let w0 = -weight + 1.0;
    let point = [weight * b[0] + w0 * a[0], weight * b[1] + w0 * a[1]];
    let h0 = -held + 1.0;
    let (ta, tb) = (inputs.route_tangent[lower], inputs.route_tangent[lower + 1]);
    let tx = held * tb[0] + h0 * ta[0];
    let ty = held * tb[1] + h0 * ta[1];
    let length = (tx * tx + ty * ty).sqrt().clamp_min(1e-9);
    let curvature = held * inputs.route_curvature[lower + 1] + h0 * inputs.route_curvature[lower];
    (point, [tx / length, ty / length], curvature)
}

/// The offset `lane_keeping` reads at `station` (`col::LATERAL_OFFSET`): the
/// offset `offset_m` itself within the lane's half width `half_width_m` of
/// the centreline. While a pass is under way ([`RolloutInputs::lane_room_m`])
/// the corridor reaches as far as the room the pass was granted: beyond the
/// half width the offset reads as the half width, plus only how far it lies
/// past that room. Within the room the rule holds, with nothing to spare;
/// past it, it fails by the metres past it, as it fails past the half width
/// outside a pass.
pub fn lane_offset<R: Real>(
    offset_m: R,
    station: R,
    inputs: &RolloutInputs,
    half_width_m: f64,
) -> R {
    if inputs.lane_room_m.len() < 2 || offset_m.v().abs() <= half_width_m {
        return offset_m;
    }
    let size = inputs.lane_room_m.len();
    let index = (station.v() / inputs.route_ds).max(0.0);
    let lower = (index.floor() as usize).min(size - 2);
    let w = (index - lower as f64).clamp(0.0, 1.0);
    let (a, b) = (inputs.lane_room_m[lower], inputs.lane_room_m[lower + 1]);
    let side = if offset_m.v() > 0.0 { 0 } else { 1 };
    let room = (a[side] + w * (b[side] - a[side])).max(half_width_m);
    let sign = if side == 0 { 1.0 } else { -1.0 };
    let past = offset_m * sign - room;
    if past.v() <= 0.0 {
        R::cst(sign * half_width_m)
    } else {
        (past + half_width_m) * sign
    }
}

/// `sqrt(dx^2 + dy^2)`, with no derivative at exactly zero (torch's norm).
#[inline]
fn hypot_r<R: Real>(dx: R, dy: R) -> R {
    let s = dx * dx + dy * dy;
    if s.v() == 0.0 {
        R::cst(0.0)
    } else {
        s.sqrt()
    }
}

/// The planned path in the rig frame, positions and headings (`plan_xy`):
/// shared with [`rollout`], the path the rules judge, before
/// [`plan_xy_paced`] re-times it for the vehicle.
pub fn plan_xy(
    params: &Params,
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    bounds: &EnvelopeBounds,
) -> (Vec<P2>, Vec<f64>) {
    let state = kinematics(params, inputs, config, bounds);
    let mut positions = Vec::with_capacity(state.station.len());
    let mut directions = Vec::with_capacity(state.station.len());
    for ((s, d), slope) in state.station.iter().zip(&state.offset).zip(&state.offset_s) {
        let (_, p) = place(*s, *d, inputs);
        positions.push(p);
        directions.push(path_direction(*s, *d, *slope, inputs));
    }
    let headings = headings_along(&positions, &directions, config.horizon.step_s);
    (positions, headings)
}

/// Which way the path `c(s) + d n(s)` runs at station `s`, `d` to the left
/// of the route, its offset changing at `slope` per metre: [`ego_heading`],
/// what `collision_free` turns the ego's box by.
fn path_direction(s: f64, d: f64, slope: f64, inputs: &RolloutInputs) -> P2 {
    let (_, tangent, curvature) = lookup_centreline(s, inputs);
    ego_heading(tangent, (1.0 - curvature * d).max(MIN_ONE_LESS_KD), slope)
}

/// How far the path [`plan_xy_paced`] re-times may run ahead of or behind
/// the route's own length before a point is moved, m: rounding, not motion.
const PACE_TOLERANCE_M: f64 = 1e-9;

/// [`plan_xy`]'s path, paced: each point placed where the path's own length
/// equals the route length the rollout covers by then, so the speed along
/// the path is the plan's, which the plan envelope bounds; for a plan that
/// stops on a path shorter than its route, that length scaled to the path
/// ([`rest_scale`]), so it stops on the plan's row. The rules judge
/// [`plan_xy`]. Pacing only a path that would be driven outside the plan
/// envelope (`bounds`), from the speed the vehicle sets out at on
/// ([`outpaces`]), keeps every other plan's output as it was:
/// always on, it changes closed-loop driving for any offset or curved plan,
/// and a gate on the envelope's inset flipped chaotically. Flipping the
/// gate moves the points along the path by no more than its extra length,
/// or, for a plan that stops on a shorter path, by the length the scale
/// takes off the route (`route_m[i] * (1 - scale)`).
pub fn plan_xy_paced(
    params: &Params,
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    bounds: &EnvelopeBounds,
) -> (Vec<P2>, Vec<f64>) {
    let state = kinematics(params, inputs, config, bounds);
    let n = state.station.len();
    // Sample 0 is where the plan starts, then one per row.
    let stations: Vec<f64> = std::iter::once(inputs.station0_m)
        .chain(state.station.iter().copied())
        .collect();
    let offsets: Vec<f64> = std::iter::once(inputs.offset0_m)
        .chain(state.offset.iter().copied())
        .collect();
    let slopes: Vec<f64> = std::iter::once(inputs.offset_slope0.unwrap_or(0.0))
        .chain(state.offset_s.iter().copied())
        .collect();
    let placed: Vec<(P2, P2)> = stations
        .iter()
        .zip(&offsets)
        .map(|(s, d)| place(*s, *d, inputs))
        .collect();
    let centre: Vec<P2> = placed.iter().map(|(c, _)| *c).collect();
    let path: Vec<P2> = placed.iter().map(|(_, p)| *p).collect();
    let route_m = cumulative_length(&centre);
    let path_m = cumulative_length(&path);

    let dt = config.horizon.step_s;
    // The accelerations a path may be driven at before it is paced: the
    // plan envelope's, which [`crate::config::Limits::plan_accel_envelope`]
    // insets from the comfort limits by the vehicle's measured
    // `accel_tracking_error_mps2`, or an emergency's braking where that
    // reaches further. The vehicle follows the path's own speed, and its
    // acceleration strays from it by up to that error: a path walked faster
    // than the envelope but within the comfort limits is driven past them.
    let pace = outpaces(&path_m, &route_m, dt, (bounds.lowest, bounds.highest));
    let scale = rest_scale(&path_m, &route_m);
    let mut positions = Vec::with_capacity(n);
    let mut directions = Vec::with_capacity(n);
    let mut k = 0;
    for i in 1..=n {
        let wanted = route_m[i] * scale;
        // Unpaced, or where the path has run no longer than the route so far
        // (the lengths are cumulative: up to the first point that differs).
        if !pace || (path_m[i] - wanted).abs() <= PACE_TOLERANCE_M {
            positions.push(placed[i].1);
            directions.push(path_direction(stations[i], offsets[i], slopes[i], inputs));
            continue;
        }
        // The sample interval the wanted length falls in; past the last
        // sample (a path shorter than the route), the last one, extended.
        while k + 1 < n && path_m[k + 1] < wanted {
            k += 1;
        }
        let span = path_m[k + 1] - path_m[k];
        let f = if span > PACE_TOLERANCE_M {
            ((wanted - path_m[k]) / span).max(0.0)
        } else {
            0.0
        };
        let s = stations[k] + f * (stations[k + 1] - stations[k]);
        let d = offsets[k] + f.min(1.0) * (offsets[k + 1] - offsets[k]);
        let slope = slopes[k] + f.min(1.0) * (slopes[k + 1] - slopes[k]);
        let (_, p) = place(s, d, inputs);
        positions.push(p);
        directions.push(path_direction(s, d, slope, inputs));
    }
    let headings = headings_along(&positions, &directions, dt);
    (positions, headings)
}

/// What [`plan_xy_paced`] scales the route's lengths by before it looks them
/// up along the path, `path_m` and `route_m` cumulative from the plan's
/// start: the path's length over the route's for a plan that comes to rest
/// within the horizon on a path shorter than its route (inside a bend), 1
/// for any other.
///
/// Paced by the route's own lengths, such a path ran out before the plan's
/// stop row: every point from there sat on the rest point, so it was walked
/// at the route's speed and stopped in one step (from 1.9 m/s to 0, 2 m
/// inside a 10 m bend), three to six rows before the plan (#3936). Scaled,
/// the stop row lands on the path's end, and the path is walked at the
/// plan's speed times the one ratio: its deceleration is the plan's times
/// that ratio, and what the shorter path takes off the vehicle's speed is
/// taken from the first step on rather than at the stop: over a second,
/// at about the envelope's deceleration. A plan still moving at the
/// horizon has path beyond its last point to run on, and a path no shorter
/// than its route (on it, outside a bend) has room for the route's
/// lengths: both are paced by them as before, the scale exactly 1.
fn rest_scale(path_m: &[f64], route_m: &[f64]) -> f64 {
    let n = route_m.len();
    if n < 2 {
        return 1.0;
    }
    let (path, route) = (path_m[n - 1], route_m[n - 1]);
    let at_rest = route - route_m[n - 2] <= PACE_TOLERANCE_M;
    if at_rest && path < route - PACE_TOLERANCE_M {
        path / route
    } else {
        1.0
    }
}

/// Over how long a path's change of speed is read, s: a vehicle keeping to
/// a plan in time follows its speed, not each step's chord. It mirrors the
/// time-indexed controller's `speed_preview_s` (1 s).
const PACE_WINDOW_S: f64 = 1.0;

/// Whether a vehicle keeping in time to points `path_m` along a path, one
/// every `dt`, would speed up or slow down outside `(lowest, highest)` over
/// some [`PACE_WINDOW_S`]: between two of the path's own steps, or from the
/// speed it has to the path's a window on.
///
/// The vehicle sets out at the route's pace, not the path's: the rollout
/// starts the station at the vehicle's speed, so a path longer than the
/// route (unwinding an offset, outside a bend) starts faster than the
/// vehicle by that much more, `route_m` the route's length at the same
/// samples. A tracker keeping to the plan in time closes that step as well
/// as the path's own change of speed, on every plan, since each sets out
/// from the vehicle's speed again: a bus unwinding a pass at the envelope,
/// its path starting a little above its speed and its own change of speed
/// within the envelope, was driven past the comfort limit for as long as
/// the unwinding lasted.
fn outpaces(path_m: &[f64], route_m: &[f64], dt: f64, (lowest, highest): (f64, f64)) -> bool {
    let speeds: Vec<f64> = path_m.windows(2).map(|w| (w[1] - w[0]) / dt).collect();
    let span = ((PACE_WINDOW_S / dt).round() as usize).max(1);
    let outside = |from: f64, to: f64| {
        let accel = (to - from) / (span as f64 * dt);
        accel > highest || accel < lowest
    };
    // The route's first step, against the path's a window on.
    let set_out = route_m.get(1).map(|m| (m - route_m[0]) / dt);
    set_out
        .zip(speeds.get(span))
        .is_some_and(|(from, to)| outside(from, *to))
        || speeds.windows(span + 1).any(|w| outside(w[0], w[span]))
}

/// The route's centre at station `s` and the point `d` to the left of it:
/// one centreline lookup.
fn place(s: f64, d: f64, inputs: &RolloutInputs) -> (P2, P2) {
    let (p, t, _) = lookup_centreline(s, inputs);
    (p, [p[0] - d * t[1], p[1] + d * t[0]])
}

/// Length along a polyline to each of its points, 0 at the first. Not
/// `frenet::arc_lengths`: that one sums `sqrt(dx^2 + dy^2)`, this `hypot`,
/// and the two part in the last bits.
fn cumulative_length(points: &[P2]) -> Vec<f64> {
    let mut lengths = Vec::with_capacity(points.len());
    let mut total = 0.0;
    for (i, p) in points.iter().enumerate() {
        if i > 0 {
            let q = points[i - 1];
            total += (p[0] - q[0]).hypot(p[1] - q[1]);
        }
        lengths.push(total);
    }
    lengths
}

/// Headings along a path sampled every `dt`, in the rig frame: where it
/// moves, the way the path itself runs there (`directions`,
/// [`path_direction`]); at rest, the heading of the last step that moved;
/// before any has, the ego's own -- the rig's, 0. (The route's tangent there
/// stood in for it: a bus stopped across a junction was planned to stand
/// turned 39 deg from where it stood, a heading it can take only by
/// driving.)
///
/// Not the chords between the points: the route table joins its samples,
/// 1 m apart, with straight lines, and a route shifted round a vehicle
/// bends at each of its waypoints, 2 m apart, by as much as the shift turns
/// over them. Read off chords a few centimetres long, a plan at walking pace
/// turned by each such corner at once -- 9 deg within 6 cm, on a pass shifted
/// over the three waypoints left of a route ending at a stop -- a turn no
/// vehicle makes, and its box was put that far round from the vehicle's.
fn headings_along(positions: &[P2], directions: &[P2], dt: f64) -> Vec<f64> {
    let n = positions.len();
    let mut headings = Vec::with_capacity(n);
    let mut carried: Option<f64> = None;
    for i in 0..n {
        let (a, b, scale) = if n < 2 {
            (i, i, 1.0)
        } else if i == 0 {
            (0, 1, 1.0)
        } else if i == n - 1 {
            (n - 2, n - 1, 1.0)
        } else {
            (i - 1, i + 1, 0.5)
        };
        let v = [
            (positions[b][0] - positions[a][0]) * scale / dt,
            (positions[b][1] - positions[a][1]) * scale / dt,
        ];
        let heading = if (v[0] * v[0] + v[1] * v[1]).sqrt() > REST_SPEED_MPS {
            let h = directions[i][1].atan2(directions[i][0]);
            carried = Some(h);
            h
        } else {
            carried.unwrap_or(0.0)
        };
        headings.push(heading);
    }
    headings
}

/// Per row, how fast the vehicle may still be without breaking `speed_limit`
/// while it slows down to a limit below its speed: a comfortable slow-down
/// from the measured speed and acceleration to the scalar limit (the posted
/// one, or a velocity limit), its acceleration changing at no more than the
/// plan's jerk limit, and easing off to arrive at the limit rather than
/// reach it at full braking. It brakes at `pace_decel_mps2`, or, for a stop
/// request (a target of 0), at three fifths of the envelope's braking --
/// stopped from 12 m/s in 5.7 s, the ramps in -- easing off at half the jerk
/// limit, so that the vehicle comes to rest gently and is held there.
///
/// A speed zone is not slowed down to comfortably: its approach curve is
/// the limit, and a vehicle above the curve (a zone seen late, or a vehicle
/// that lags) is held only to braking as hard as meeting the zone's speed at
/// its start needs, up to the envelope's braking; inside a zone, over its
/// speed, as hard as the envelope allows. Never above the measured speed
/// except while a measured positive acceleration ramps off: by at most
/// `accel0^2 / (2 jerk)`, what no plan can avoid either.
pub fn speed_reference(inputs: &RolloutInputs, config: &StlDriverConfig) -> Vec<f64> {
    let limits = &config.limits;
    let dt = config.horizon.step_s;
    let jerk = limits.plan_jerk_limit();
    let (lowest, highest) = limits.plan_accel_envelope();
    let tolerance = limits.speed_tolerance_mps;
    let stop = inputs.speed_limit_mps <= 0.0;
    let (brake, ease_jerk) = if stop {
        (-lowest * 0.6, 0.5 * jerk)
    } else {
        (limits.pace_decel_mps2, jerk)
    };
    let mut speed = inputs.speed0_mps.max(0.0);
    let mut accel = if inputs.accel0_mps2.is_finite() {
        inputs.accel0_mps2.clamp(lowest, highest)
    } else {
        0.0
    };
    let mut station = inputs.station0_m;
    let mut out = Vec::with_capacity(config.horizon.n_steps);
    for _ in 0..config.horizon.n_steps {
        // Braking that eases off to nothing at the limit: `a^2 / (2 jerk)`
        // is the speed shed while the braking ramps down.
        let excess = speed - inputs.speed_limit_mps;
        let eased = if excess > 0.0 {
            brake.min((2.0 * ease_jerk * excess).sqrt())
        } else {
            0.0
        };
        let mut needed: f64 = 0.0;
        for zone in &inputs.speed_zones {
            let zone_speed = zone.limit_m(zone.from_m, tolerance);
            if station > zone.to_m || speed <= zone_speed {
                continue;
            }
            let gap = zone.from_m - station;
            needed = needed.max(if gap > 0.0 {
                ramped_braking_mps2(speed, accel, gap, zone_speed, jerk, dt, -lowest)
            } else {
                f64::INFINITY
            });
        }
        let wanted = -eased.max(needed.min(-lowest));
        accel += (wanted - accel).clamp(-jerk * dt, jerk * dt);
        let before = speed;
        speed = (speed + accel * dt).max(0.0);
        // At the mean of the step's speeds, as `kinematics` integrates.
        station += 0.5 * (before + speed) * dt;
        out.push(speed);
    }
    out
}

/// The least braking, m/s^2 (positive), that -- ramped into from `accel` at
/// `jerk`, then held -- sheds `speed` to `zone_speed` within `gap`, stepped
/// as [`speed_reference`] steps; `hardest` where not even that does.
/// `(v^2 - v_zone^2) / (2 * gap)` alone leaves out the ramp: braking at it
/// only once ramped in, the vehicle is still over the zone's speed where it
/// starts.
fn ramped_braking_mps2(
    speed: f64,
    accel: f64,
    gap: f64,
    zone_speed: f64,
    jerk: f64,
    dt: f64,
    hardest: f64,
) -> f64 {
    let meets = |brake: f64| {
        let (mut v, mut a, mut s) = (speed, accel, 0.0);
        // Bounded: once ramped in, the speed falls by `brake * dt` a step.
        for _ in 0..100_000 {
            if v <= zone_speed {
                return true;
            }
            if s >= gap {
                return false;
            }
            a += (-brake - a).clamp(-jerk * dt, jerk * dt);
            let before = v;
            v = (v + a * dt).max(0.0);
            s += 0.5 * (before + v) * dt;
        }
        false
    };
    if !meets(hardest) {
        return hardest;
    }
    // No ramp needs less than what braking at once does.
    let mut low = ((speed * speed - zone_speed * zone_speed) / (2.0 * gap)).min(hardest) * 0.5;
    let mut high = hardest;
    while high - low > 1e-4 {
        let mid = 0.5 * (low + high);
        if meets(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    high
}

/// Turn plan parameters into the `[T, D]` signal the rules read (`rollout`),
/// the plan's accelerations mapped through `bounds`: only what the
/// parameters command depends on the envelope -- every rule, `comfort`
/// included, reads the signal as it would any other plan's.
pub fn rollout<R: Real>(
    params: &[R; N_PARAMS],
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    bounds: &EnvelopeBounds,
) -> Signal<R> {
    turnable_rollout(params, inputs, config, bounds).0
}

/// [`rollout`], with whether the plan is one the ego can drive
/// ([`Kinematics::turnable`]): what the search's filter reads.
pub fn turnable_rollout<R: Real>(
    params: &[R; N_PARAMS],
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    bounds: &EnvelopeBounds,
) -> (Signal<R>, bool) {
    let limits = &config.limits;
    let cap = limits.saturation_m;
    let state = kinematics(params, inputs, config, bounds);
    let turnable = state.turnable;
    let n = state.station.len();

    let stopping = limits.stopping_distance(inputs.speed0_mps);
    let gap = limits.liveness_stop_gap_m;
    let route_end = inputs.route_end_station_m;
    let stop_station = match route_end {
        Some(end) => inputs.stop_station_m.min(end),
        None => inputs.stop_station_m,
    }
    .min(inputs.sign_station_m)
    .min(inputs.crosswalk_station_m);
    // The lesser of free-flow progress and what the stop line (or the end of
    // a route that ends) leaves room for, less the room the stop takes and
    // the gap a stopped vehicle may leave; floored a little below zero.
    let reachable = (stop_station - inputs.station0_m - stopping - gap).max(-gap);
    let demanded = inputs.progress_target_m.min(reachable);
    let scale = limits.speed_headroom_scale_mps;
    let tolerance = limits.speed_tolerance_mps;
    // A target of 0 is a request to stop. `makes_progress` then asks for
    // the distance the speed reference covers stopping comfortably and pays
    // for nothing beyond it: asking for nothing, braking hard to the stop
    // scored best; paying for surplus distance bought a creep inside
    // `speed_limit`'s tolerance once stopped.
    let stop_requested = inputs.speed_limit_mps <= 0.0;
    let stopping_m = limits.pace_fraction
        * inputs.speed_reference_mps.iter().sum::<f64>()
        * config.horizon.step_s;
    // Nor does it pay for distance past what the target speed allows: no
    // more than holding the target, or, above it, slowing down to it as the
    // speed reference does. Paying for surplus beyond it bought speed over
    // the target, which `speed_limit` costs less than `makes_progress`
    // paid: under a low velocity limit the ego settled well over the
    // tolerance (#3631).
    let surplus_m = (progress_ceiling_m(inputs, config) - demanded).max(0.0);
    // A hard zone is kept by a plan under its limit, or slowing at least as
    // the plan braking at `pace_decel_mps2` does (`docs/RULES.md`,
    // `speed_zone`).
    let braking = inputs
        .speed_zones
        .iter()
        .any(|z| z.hard)
        .then(|| pace_braking_speeds(inputs, config));
    let mut followers = Followers::new(inputs, limits);
    // What `time_headway` asks of each row short of the headway itself: the
    // shortfall the plan braking at the envelope's floor still has there
    // (`docs/RULES.md`, `time_headway`).
    let headway_allowance = limits
        .time_headway_s
        .map(|headway| time_headway_allowance_m(inputs, config, headway));

    let mut data = Vec::with_capacity(n * col::N_COLUMNS);
    for t in 0..n {
        let speed = state.speed[t];
        let station = state.station[t];
        let offset = state.offset[t];
        let (point, tangent, curvature) = lookup_centreline(station, inputs);
        let position = [
            point[0] - offset * tangent[1],
            point[1] + offset * tangent[0],
        ];

        // Lateral acceleration in the road's own frame: riding at offset `d`
        // on a bend of curvature `k` tightens the radius to `k / (1 - k d)`,
        // and steering across the road adds the offset profile's own `d''`.
        let denominator = (-(curvature * offset) + 1.0).clamp_min(MIN_ONE_LESS_KD);
        let lateral_accel = speed * speed * (curvature / denominator + state.offset_ss[t]);
        // Which way the ego points, as the plan moves it (`ego_heading`):
        // what `collision_free` turns its box by.
        let heading = ego_heading(tangent, denominator, state.offset_s[t]);

        let roles = match followers.as_mut() {
            Some(f) => {
                let pose = (position.map(|x| x.v()), tangent.map(|x| x.v()));
                f.row(t, station.v(), offset.v(), pose, inputs, limits)
            }
            None => &inputs.actor_role,
        };
        let lateral = EgoLateral {
            normal: [-tangent[1].v(), tangent[0].v()],
            velocity_mps: speed.v() * state.offset_s[t].v(),
            step_s: config.horizon.step_s,
        };
        let (mut clearance, obstruction) =
            clearance(position, heading, t, inputs, roles, &lateral, config);
        if t + 1 == n {
            let end_s = n as f64 * config.horizon.step_s;
            clearance = stood_in_a_way(clearance, station, speed, end_s, inputs, limits);
        }
        let headway = headway_slack(station, speed, t, inputs, limits);
        let lead_room = headway_slack(
            station,
            R::cst(inputs.lead_speed_mps[t].max(0.0)),
            t,
            inputs,
            limits,
        );
        let time_headway = match &headway_allowance {
            Some(allowance) => match lead_centre_at(inputs, t) {
                Some(lead_centre) => {
                    let headway = limits.time_headway_s.unwrap_or(0.0);
                    let raw =
                        -station - limits.ego_rear_axle_to_centre_m + lead_centre - speed * headway;
                    saturate(raw - allowance[t], cap)
                }
                None => R::cst(cap),
            },
            None => R::cst(cap),
        };
        // How far short of a stop station the vehicle can still stop.
        let slack_to = |stop_station_m: f64| {
            saturate(
                -station + stop_station_m - limits.stopping_distance(speed),
                cap,
            )
        };
        let stop_slack = slack_to(inputs.stop_station_m);
        let sign_slack = slack_to(inputs.sign_station_m);
        let crosswalk_slack = slack_to(inputs.crosswalk_station_m);
        let mut route_slack = saturate(-station + inputs.published_length_m, cap);
        let progress_slack = if stop_requested {
            saturate(
                (station - inputs.station0_m - stopping_m.min(reachable)).clamp_max(0.0),
                cap,
            )
        } else {
            saturate(
                (station - inputs.station0_m - demanded).clamp_max(surplus_m),
                cap,
            )
        };
        // Capped above only: further under the limit than the tolerance is
        // not more legal; below zero it reads its true magnitude. Read
        // against no lower a limit than the speed reference: over a limit
        // that dropped below the speed, a plan slowing down to it as
        // comfortably as the reference does is not blamed for the speed it
        // has not shed yet.
        let limit = inputs.limit_at(station, tolerance);
        let allowed = match inputs.speed_reference_mps.get(t) {
            Some(reference) if *reference > limit.v() => R::cst(*reference),
            _ => limit,
        };
        // Stopping, the tolerance shrinks with the reference to nothing at
        // rest: a stopped vehicle is held stopped, not let creep.
        let raw_headroom = if stop_requested {
            -speed + allowed - (tolerance - allowed.v().clamp(0.0, tolerance))
        } else {
            -speed + allowed
        };
        let speed_headroom = headroom(raw_headroom, scale);
        let zone_headroom = match (&braking, inputs.hard_limit_at(station, tolerance)) {
            (Some(braking), Some(limit)) if braking[t] > limit.v() => {
                headroom(-speed + braking[t], scale)
            }
            (_, Some(limit)) => headroom(-speed + limit, scale),
            (_, None) => R::cst(scale),
        };
        let route_end_slack = match route_end {
            None => R::cst(cap),
            Some(end) => {
                if end.is_finite() {
                    // Where the route ends, `stop_at_route_end` keeps the plan
                    // short of it and `stay_on_route` stands aside.
                    route_slack = R::cst(cap);
                }
                saturate(-station + end - limits.stopping_distance(speed), cap)
            }
        };

        let row = [
            speed,
            state.accel[t],
            state.jerk[t],
            lane_offset(offset, station, inputs, limits.lane_half_width_m),
            lateral_accel,
            clearance,
            headway,
            stop_slack,
            R::cst(inputs.light_gate),
            route_slack,
            progress_slack,
            speed_headroom,
            obstruction,
            route_end_slack,
            zone_headroom,
            sign_slack,
            R::cst(inputs.sign_gate),
            crosswalk_slack,
            R::cst(inputs.crosswalk_gate),
            lead_room,
            time_headway,
        ];
        data.extend_from_slice(&row);
    }
    (Signal::new(col::N_COLUMNS, data), turnable)
}

/// `clearance` on a plan's last row, at `end_s`, the ego at `station` and
/// `speed` there, read against the ways crossing the route ahead
/// ([`CrossingWay`]). A plan that ends in a way -- its front past where the
/// ego reaches it, and its rear not past it by the time its road user comes,
/// the ego going on at the speed it ends at (from the horizon's end, if the
/// road user comes before it) -- is one that leaves the ego where the road
/// user is to go: its clearance reads no more than that breach, how far the
/// ego's rear is short of being past, saturated at `limits.clearance_m()`
/// -- as a touch within the clearance, never as an overlap, so no plan
/// that runs into something within the horizon ranks above one that stands
/// in a way a road user is yet to come along. A plan that ends short of
/// every way, or past it in time, reads as before.
fn stood_in_a_way<R: Real>(
    clearance: R,
    station: R,
    speed: R,
    end_s: f64,
    inputs: &RolloutInputs,
    limits: &Limits,
) -> R {
    let floor = limits.clearance_m().max(f64::EPSILON);
    let mut least = clearance;
    for way in &inputs.crossing_ways {
        let short = -station + way.enter_m;
        let past = speed * (way.arrives_s - end_s).max(0.0) + station - way.leave_m;
        if short.v() >= 0.0 || past.v() >= 0.0 {
            continue;
        }
        let breach = saturate(past, floor);
        if breach.v() < least.v() {
            least = breach;
        }
    }
    least
}

/// A limit less a speed, capped above only: further under the limit than
/// `scale` is not more legal; below zero it reads its true magnitude.
fn headroom<R: Real>(raw: R, scale: f64) -> R {
    if raw.v() > 0.0 {
        (raw / scale).tanh() * scale
    } else {
        raw
    }
}

/// The hardest braking the situation asks of a plan, m/s^2 (positive):
/// what `brake_as_needed` holds a plan's braking to. Computed once a solve,
/// from the measured state and the same quantities the rules that ask for
/// braking read, the greatest of
///
/// * `pace_decel_mps2`, the comfortable slow-down to a lower speed ahead;
/// * the braking of the speeds `speed_limit` holds the plan to, row to row:
///   the speed reference's ([`speed_reference`]) -- a limit that dropped, a
///   stop request, a hard zone seen late, the measured braking easing off --
///   and under a stop request its tolerance shrinking to nothing at rest;
/// * the braking the `speed_zone` stand-in asks for ([`pace_braking_speeds`]);
/// * stopping at a stop line with a light, sign or crosswalk to stop for, or
///   at the end of a route that ends, as `stopping_distance` counts the room
///   a stop takes: `v^2 / (2 * (distance - v * ramp))`, the ramp the
///   braking builds up over (`Limits::stopping_terms`);
/// * slowing to the lead's speed, as it is forecast, at the standstill gap
///   behind it, the same way;
/// * with a time headway to keep (`limits.time_headway_s`), the envelope's
///   braking while the plan braking that hard is still short of it
///   ([`time_headway_allowance_m`]): what `time_headway` asks for then.
///
/// The envelope's braking or more, where nothing in the envelope is held
/// back. A collision is not in it: `collision_free` is hard, and ranked
/// ahead of any rule without a priority.
pub fn braking_need_mps2(inputs: &RolloutInputs, config: &StlDriverConfig) -> f64 {
    let limits = &config.limits;
    let dt = config.horizon.step_s;
    let tolerance = limits.speed_tolerance_mps;
    let speed = inputs.speed0_mps.max(0.0);
    let station0 = inputs.station0_m;
    let mut need = limits.pace_decel_mps2;
    // The speeds `speed_limit` holds the plan to: the reference, and under
    // a stop request its tolerance shrinking with it to nothing at rest, as
    // the rule reads it (`rollout`).
    let held = |v: f64| {
        if inputs.speed_limit_mps <= 0.0 {
            (v - (tolerance - v.clamp(0.0, tolerance))).max(0.0)
        } else {
            v
        }
    };
    let mut before = held(speed);
    for v in &inputs.speed_reference_mps {
        need = need.max((before - held(*v)) / dt);
        before = held(*v);
    }
    for zone in inputs.speed_zones.iter().filter(|z| z.hard) {
        let zone_speed = zone.limit_m(zone.from_m, tolerance);
        if station0 <= zone.to_m && speed > zone_speed {
            need = need.max(zone_braking_mps2(inputs, config, zone.from_m, zone_speed));
        }
    }
    let (_, ramp) = limits.stopping_terms();
    let to_slow = |at_m: f64, to_mps: f64| {
        if !at_m.is_finite() || speed <= to_mps {
            return 0.0;
        }
        let room = at_m - station0 - speed * ramp;
        if room <= 0.0 {
            f64::INFINITY
        } else {
            (speed * speed - to_mps * to_mps) / (2.0 * room)
        }
    };
    let gated = [
        (inputs.light_gate, inputs.stop_station_m),
        (inputs.sign_gate, inputs.sign_station_m),
        (inputs.crosswalk_gate, inputs.crosswalk_station_m),
    ];
    for (gate, at) in gated {
        if gate > 0.0 {
            need = need.max(to_slow(at, 0.0));
        }
    }
    if let Some(end) = inputs.route_end_station_m {
        need = need.max(to_slow(end, 0.0));
    }
    let behind = limits.ego_front_m() + limits.standstill_gap_m;
    for (lead, lead_speed) in inputs.lead_station_m.iter().zip(&inputs.lead_speed_mps) {
        need = need.max(to_slow(lead - behind, lead_speed.max(0.0)));
    }
    if let Some(headway) = limits.time_headway_s {
        if time_headway_allowance_m(inputs, config, headway)
            .iter()
            .any(|a| *a < 0.0)
        {
            need = need.max(-limits.plan_accel_envelope().0);
        }
    }
    need
}

/// The speeds of the plan that brakes at `pace_decel_mps2` as soon as its
/// jerk allows -- or, where that no longer meets a hard zone's speed at its
/// start (a zone seen late), at the least braking that, ramped into at the
/// jerk limit, still meets it there ([`zone_braking_mps2`]), up to the
/// envelope's braking: as the speed reference does ([`speed_reference`]).
/// Braking at the pace alone, a vehicle over the curve was let into the
/// zone over its speed.
fn pace_braking_speeds(inputs: &RolloutInputs, config: &StlDriverConfig) -> Vec<f64> {
    let limits = &config.limits;
    let dt = config.horizon.step_s;
    let jerk = limits.plan_jerk_limit();
    let (lowest, highest) = limits.plan_accel_envelope();
    let tolerance = limits.speed_tolerance_mps;
    let mut brake = limits.pace_decel_mps2;
    for zone in inputs.speed_zones.iter().filter(|z| z.hard) {
        let zone_speed = zone.limit_m(zone.from_m, tolerance);
        if inputs.station0_m <= zone.to_m && inputs.speed0_mps > zone_speed {
            brake = brake.max(zone_braking_mps2(inputs, config, zone.from_m, zone_speed));
        }
    }
    let brake = brake.min(-lowest);
    let mut speed = inputs.speed0_mps.max(0.0);
    let mut accel = if inputs.accel0_mps2.is_finite() {
        inputs.accel0_mps2.clamp(lowest, highest)
    } else {
        0.0
    };
    (0..config.horizon.n_steps)
        .map(|_| {
            accel += (-brake - accel).clamp(-jerk * dt, jerk * dt);
            speed = (speed + accel * dt).max(0.0);
            speed
        })
        .collect()
}

/// The least braking, from `pace_decel_mps2` up to the envelope's, that --
/// ramped into from the measured acceleration at the jerk limit, then held
/// -- is at no more than `zone_speed` at station `from_m`, m/s^2
/// (positive); the envelope's where none is ([`ramped_braking_mps2`]).
/// `(v^2 - v_zone^2) / (2 * distance)` leaves the ramp out: a vehicle
/// braking at that only once the ramp is done is still over the zone's
/// speed where it starts, asks for more on every step, and was let into a
/// turn seen late at 3.7 m/s for its 2.
fn zone_braking_mps2(
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    from_m: f64,
    zone_speed: f64,
) -> f64 {
    let limits = &config.limits;
    let (lowest, highest) = limits.plan_accel_envelope();
    let hardest = -lowest;
    let gap = from_m - inputs.station0_m;
    if gap <= 0.0 {
        return hardest;
    }
    let accel = if inputs.accel0_mps2.is_finite() {
        inputs.accel0_mps2.clamp(lowest, highest)
    } else {
        0.0
    };
    let needed = ramped_braking_mps2(
        inputs.speed0_mps.max(0.0),
        accel,
        gap,
        zone_speed,
        limits.plan_jerk_limit(),
        config.horizon.step_s,
        hardest,
    );
    needed.max(limits.pace_decel_mps2.min(hardest))
}

/// Station of the lead's centre on row `t` (`lead_centre_station_m`, or
/// its rear where that is not given); `None` with no lead there.
fn lead_centre_at(inputs: &RolloutInputs, t: usize) -> Option<f64> {
    let rear = inputs.lead_station_m[t];
    if !rear.is_finite() {
        return None;
    }
    let centre = inputs.lead_centre_station_m.get(t).copied().unwrap_or(rear);
    centre.is_finite().then_some(centre)
}

/// Per row, the time headway shortfall `time_headway` excuses, m (0 or
/// less): that of the plan braking as hard as a comfortable plan may (the
/// floor of [`Limits::plan_accel_envelope`]: `max_decel_mps2` less the
/// acceleration tracking band) from the measured state, the braking ramped
/// in at the plan's own jerk bound ([`Limits::plan_jerk_limit`]), as far of
/// it as a plan's knots are laid out at ([`MAX_PARAM_FRACTION`]) --
/// `min(0, gap - headway_s * v)` along it, the gap centre to centre to the
/// lead as forecast. A plan falling no further short than that, row by
/// row, keeps the rule: short of the headway after a cut-in, it asks for the
/// quickest comfortable recovery, not for the headway at once. The
/// requirement is broken for as long as the headway is short, and a
/// scenario's grace (how long it may be short) is not the driver's to
/// know: the quickest recovery a lawful ego can make is the one that meets
/// any grace that can be met. Row `t` is the state at `(t + 1) * step_s`,
/// its station at the mean of the step's speeds, as [`kinematics`]
/// integrates: it is the plan the search is seeded with while the headway
/// is out of reach (`Optimizer::headway_params`), so that one plan keeps
/// the rule exactly. Ramped in at the whole jerk bound, which no seeded
/// plan reaches, the plan braking hardest broke the rule by 5 mm.
pub fn time_headway_allowance_m(
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
    headway_s: f64,
) -> Vec<f64> {
    let limits = &config.limits;
    let dt = config.horizon.step_s;
    let jerk = limits.plan_jerk_limit() * MAX_PARAM_FRACTION;
    let (lowest, highest) = limits.plan_accel_envelope();
    let brake = -lowest;
    let mut speed = inputs.speed0_mps.max(0.0);
    let mut accel = if inputs.accel0_mps2.is_finite() {
        inputs.accel0_mps2.clamp(lowest, highest)
    } else {
        0.0
    };
    let mut station = inputs.station0_m;
    (0..config.horizon.n_steps)
        .map(|t| {
            accel += (-brake - accel).clamp(-jerk * dt, jerk * dt);
            let before = speed;
            speed = (speed + accel * dt).max(0.0);
            station += 0.5 * (before + speed) * dt;
            match lead_centre_at(inputs, t) {
                Some(lead) => {
                    let gap = lead - station - limits.ego_rear_axle_to_centre_m;
                    (gap - headway_s * speed).min(0.0)
                }
                None => 0.0,
            }
        })
        .collect()
}

/// A follower's state along a plan ([`Followers`]).
#[derive(Clone, Copy, PartialEq)]
enum Follow {
    /// Not yet in the forecast.
    Unseen,
    /// Seen first on this side of the ego, +1 left and -1 right, and
    /// whether beside the ego's path then.
    Seen(f64, bool),
    /// Clear ahead of the ego's front: an obstacle from then on.
    Ahead,
}

/// Each disc's role row by row, the [`ActorRole::Follower`]s resolved:
/// left out of the row unless the plan answers for it there (`docs/RULES.md`,
/// `collision_free`).
struct Followers {
    follow: Vec<Follow>,
    /// The roles of the row at hand.
    row: Vec<ActorRole>,
    /// How far ahead of the rear axle a disc's near edge is clear ahead.
    clear_ahead_m: f64,
}

impl Followers {
    /// `None` without a follower.
    fn new(inputs: &RolloutInputs, limits: &Limits) -> Option<Followers> {
        if !inputs.actor_role.contains(&ActorRole::Follower) {
            return None;
        }
        Some(Followers {
            follow: vec![Follow::Unseen; inputs.actor_role.len()],
            row: inputs.actor_role.clone(),
            clear_ahead_m: limits.clear_ahead_m(&inputs.ego_disc_offsets, inputs.ego_disc_radius),
        })
    }

    /// The roles on row `t`, the ego's rear axle at `station` and `offset`,
    /// at a position facing a tangent (`pose`): a follower is an obstacle
    /// once clear ahead of the ego's front, and on a row where the ego has
    /// moved sideways towards it or is turning through a junction with it
    /// beside its path; otherwise it is left out.
    fn row(
        &mut self,
        t: usize,
        station: f64,
        offset: f64,
        (p, tg): ([f64; 2], [f64; 2]),
        inputs: &RolloutInputs,
        limits: &Limits,
    ) -> &[ActorRole] {
        let turning = inputs
            .turning_m
            .is_some_and(|(from, to)| (from..=to).contains(&station));
        let moved = offset - inputs.offset0_m;
        let centres = &inputs.actor_centres[t];
        for (k, follow) in self.follow.iter_mut().enumerate() {
            if inputs.actor_role[k] != ActorRole::Follower {
                continue;
            }
            let (dx, dy) = (centres[k][0] - p[0], centres[k][1] - p[1]);
            let answers = if *follow == Follow::Ahead || centres[k] == [PADDING_DISTANCE_M; 2] {
                // Out of the forecast on this row (behind the ego), it is
                // out of reach.
                true
            } else if dx * tg[0] + dy * tg[1] - inputs.actor_radii[k] >= self.clear_ahead_m {
                *follow = Follow::Ahead;
                true
            } else {
                let (side, beside) = match *follow {
                    Follow::Seen(side, beside) => (side, beside),
                    _ => {
                        let across = tg[0] * dy - tg[1] * dx;
                        let side = if across >= 0.0 { 1.0 } else { -1.0 };
                        let beside = across.abs() >= 0.5 * limits.ego_width_m;
                        *follow = Follow::Seen(side, beside);
                        (side, beside)
                    }
                };
                (turning && beside) || moved * side > 0.5 * limits.lane_half_width_m
            };
            self.row[k] = if answers {
                ActorRole::Obstacle
            } else {
                ActorRole::Follower
            };
        }
        &self.row
    }
}

/// The floor on `1 - k d`, riding at offset `d` on a bend of curvature `k`,
/// that the lateral acceleration and [`ego_heading`] take.
pub(crate) const MIN_ONE_LESS_KD: f64 = 0.1;

/// The unit heading of the ego riding `d` to the left of a route whose unit
/// tangent is `tangent`, its offset changing at `d'` per metre along it:
/// the direction of the path `c(s) + d(s) n(s)`, `t (1 - k d) + n d'`
/// (`one_less_kd` is `1 - k d`, floored as the lateral acceleration floors
/// it). Generic, so `collision_free`'s gradient reaches the plan's yaw.
pub(crate) fn ego_heading<R: Real>(tangent: [R; 2], one_less_kd: R, offset_s: R) -> [R; 2] {
    let normal = [-tangent[1], tangent[0]];
    let x = tangent[0] * one_less_kd + normal[0] * offset_s;
    let y = tangent[1] * one_less_kd + normal[1] * offset_s;
    let length = hypot_r(x, y);
    [x / length, y / length]
}

/// Distance from the ego's box to the nearest predicted actor, and to the
/// nearest that can obstruct us (`_clearance`), less `collision_margin_m`:
/// the exact signed distance between the ego's box -- `ego_length_m` by
/// `ego_width_m`, its centre `ego_rear_axle_to_centre_m` ahead of the rig
/// origin, pointing along `heading`, the plan's own ([`ego_heading`]: its
/// corners swing out as it moves across, which the route's tangent would
/// leave out) -- and the slice of an actor's box each
/// of its discs stands for ([`ActorSlice`]; the disc's circle where the
/// inputs carry no slices), whose gradient reaches only the slice and the
/// feature attaining it ([`BoxFeature`]). The slices are compared by value,
/// and only the one attaining the minimum is carried at `R`. A disc counts
/// for each as its role on the row says ([`ActorRole`]).
///
/// From a road user whose kind has lateral bounds given
/// ([`crate::road_users::RoadUsers`]) and that is beside the ego on the row
/// -- the two boxes overlapping along the ego's heading, where no
/// longitudinal distance keeps them apart -- the clearance is kept beyond
/// the RSS lateral safe distance too ([`rss_lateral_extra_m`]).
fn clearance<R: Real>(
    position: [R; 2],
    heading: [R; 2],
    t: usize,
    inputs: &RolloutInputs,
    roles: &[ActorRole],
    lateral: &EgoLateral,
    config: &StlDriverConfig,
) -> (R, R) {
    let limits = &config.limits;
    let cap = limits.saturation_m;
    if inputs.actor_radii.is_empty() {
        return (R::cst(cap), R::cst(cap));
    }
    let ego = EgoBox::at(position.map(|x| x.v()), heading.map(|x| x.v()), limits);
    let ego_radius = ego.half[0].hypot(ego.half[1]);
    let margin = |a: usize, shape: &ActorShape| {
        limits.clearance_m() + rss_lateral_extra_m(&ego, shape, t, a, inputs, lateral, limits)
    };
    // (value, actor disc, feature, whether the cap stands in for a disc
    // left out, the disc's margin where it was worked out)
    let mut clear = (f64::INFINITY, 0usize, BoxFeature::Overlap(0), false, None);
    let mut obstruct = (f64::INFINITY, 0usize, BoxFeature::Overlap(0), false, None);
    let mut measured: Option<(ActorShape, f64, BoxFeature)> = None;
    for a in 0..inputs.actor_radii.len() {
        let role = roles.get(a).copied().unwrap_or_default();
        let (g, feature, m) = if role == ActorRole::Follower {
            (cap, BoxFeature::Overlap(0), None)
        } else {
            let shape = actor_shape(inputs, t, a);
            // The padding discs are one shape over and over: it is measured
            // once.
            if let Some((g, feature)) = measured.filter(|m| m.0 == shape).map(|m| (m.1, m.2)) {
                (g, feature, None)
            } else {
                // Circles round the two apart are no nearer than the shapes
                // in them: a shape whose circle is no nearer than the nearest
                // yet cannot be the nearest, and its exact distance is not
                // needed.
                let circles = circle_gap(&ego, ego_radius, &shape);
                let m = margin(a, &shape);
                let apart = circles - m;
                let obstacle = role == ActorRole::Obstacle;
                if circles > 0.0 && apart >= clear.0 && (!obstacle || apart >= obstruct.0) {
                    if !obstacle && cap < obstruct.0 {
                        obstruct = (cap, a, BoxFeature::Overlap(0), true, None);
                    }
                    continue;
                }
                let (d, feature) = box_distance(&ego, &shape);
                let g = d - m;
                measured = Some((shape, g, feature));
                (g, feature, Some(m))
            }
        };
        if g < clear.0 {
            clear = (g, a, feature, role == ActorRole::Follower, m);
        }
        let obstacle = role == ActorRole::Obstacle;
        let value = if obstacle { g } else { cap };
        if value < obstruct.0 {
            obstruct = (value, a, feature, !obstacle, m);
        }
    }
    let pair = |(_, a, feature, left_out, m): (f64, usize, BoxFeature, bool, Option<f64>)| -> R {
        if left_out {
            return R::cst(cap);
        }
        let shape = actor_shape(inputs, t, a);
        let m = m.unwrap_or_else(|| margin(a, &shape));
        feature_distance(&EgoBox::at(position, heading, limits), &shape, feature) - m
    };
    let clearance = saturate(pair(clear), cap);
    if roles.iter().all(|r| *r == ActorRole::Obstacle) {
        return (clearance, clearance);
    }
    let obstruction = saturate(pair(obstruct), cap);
    (clearance, obstruction)
}

/// The ego's sideways motion on a row, in the road's frame: the route's
/// unit normal there, and the rate the plan moves the ego along it, m/s
/// (its speed times the rate its offset changes with station).
struct EgoLateral {
    normal: P2,
    velocity_mps: f64,
    /// The spacing of the rows, s.
    step_s: f64,
}

/// How much further than the clearance `collision_free` keeps disc `a` of
/// row `t` from the ego for the RSS lateral safe distance, m
/// ([`crate::road_users::rss_lateral_m`]): 0 unless the road user's kind has
/// lateral bounds given and it is beside the ego (the boxes overlap along
/// the ego's heading). Each side's sideways speed towards the other, in the
/// road's frame -- the ego's as the plan moves it, the road user's as its
/// prediction moves it between rows -- is carried for the response time
/// ([`crate::config::Limits::rss_response`]) at the most it may accelerate towards the other and
/// then braked out at the least it brakes by: the ego's both
/// `max_lat_accel_mps2`, the road user's its kind's.
fn rss_lateral_extra_m(
    ego: &EgoBox<f64>,
    shape: &ActorShape,
    t: usize,
    a: usize,
    inputs: &RolloutInputs,
    lateral: &EgoLateral,
    limits: &Limits,
) -> f64 {
    use crate::road_users::{lateral_stop_s, lateral_travel_m, rss_lateral_m};
    let Some(bounds) = inputs.actor_slices.get(a).and_then(|s| s.lateral_bounds) else {
        return 0.0;
    };
    let ActorShape::Box {
        centre,
        heading,
        half,
    } = *shape
    else {
        return 0.0;
    };
    let along = ego.heading;
    let (dx, dy) = (centre[0] - ego.centre[0], centre[1] - ego.centre[1]);
    if (dx * along[0] + dy * along[1]).abs() > ego.half[0] + half_extent(along, heading, half) {
        return 0.0;
    }
    let n = lateral.normal;
    let side = if dx * n[0] + dy * n[1] >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let rows = &inputs.actor_centres;
    let (from, to) = if t == 0 { (0, 1) } else { (t - 1, t) };
    let step = lateral.step_s;
    let actor_mps = match (rows.get(from), rows.get(to)) {
        (Some(p), Some(q)) if rows.len() > 1 => {
            let v = [(q[a][0] - p[a][0]) / step, (q[a][1] - p[a][1]) / step];
            v[0] * n[0] + v[1] * n[1]
        }
        _ => 0.0,
    };
    let rho = limits.rss_response();
    let ego_bound = limits.max_lat_accel_mps2;
    let ego_toward = side * lateral.velocity_mps;
    // A road user with no lateral braking given goes on towards the ego for
    // as long as the ego takes to have braked out its own sideways motion.
    let beyond = lateral_stop_s(ego_toward, ego_bound, ego_bound, rho);
    rss_lateral_m(
        lateral_travel_m(ego_toward, ego_bound, ego_bound, rho),
        bounds.travel_m(-side * actor_mps, rho, beyond),
    )
}

/// The ego's box on a row: its centre, unit heading, and half its length
/// and width.
pub(crate) struct EgoBox<R> {
    pub centre: [R; 2],
    pub heading: [R; 2],
    pub half: [f64; 2],
}

impl<R: Real> EgoBox<R> {
    /// The ego's box with its rig origin at `position`, pointing along the
    /// unit `tangent`.
    pub(crate) fn at(position: [R; 2], tangent: [R; 2], limits: &Limits) -> EgoBox<R> {
        let ahead = limits.ego_rear_axle_to_centre_m;
        EgoBox {
            centre: [
                position[0] + tangent[0] * ahead,
                position[1] + tangent[1] * ahead,
            ],
            heading: tangent,
            half: [limits.ego_length_m / 2.0, limits.ego_width_m / 2.0],
        }
    }
}

/// What `collision_free` measures the ego's box to for one disc of the
/// forecast: the slice of its actor's box ([`ActorSlice`]), or, without
/// one, the disc itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ActorShape {
    Box {
        centre: P2,
        heading: P2,
        half: [f64; 2],
    },
    Circle {
        centre: P2,
        radius: f64,
    },
}

/// Disc `a` of row `t` as [`clearance`] measures it.
fn actor_shape(inputs: &RolloutInputs, t: usize, a: usize) -> ActorShape {
    let centre = inputs.actor_centres[t][a];
    match (inputs.actor_slices.get(a), inputs.actor_headings.get(t)) {
        (Some(slice), Some(row)) => {
            let heading = row[a];
            ActorShape::Box {
                centre: [
                    centre[0] + heading[0] * slice.ahead_m,
                    centre[1] + heading[1] * slice.ahead_m,
                ],
                heading,
                half: [slice.half_length_m, slice.half_width_m],
            }
        }
        _ => ActorShape::Circle {
            centre,
            radius: inputs.actor_radii[a],
        },
    }
}

/// Where the signed distance between the ego's box and an actor's shape is
/// attained ([`box_distance`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum BoxFeature {
    /// Apart: corner `i` of the ego's box, to the actor's shape.
    EgoCorner(usize),
    /// Apart: corner `i` of the actor's box (its centre, for a circle), to
    /// the ego's box.
    ActorCorner(usize),
    /// Overlapping, by as little as along axis `k`: the ego's heading and
    /// its normal, then the actor's.
    Overlap(usize),
}

/// The four corners of a box centred at `centre`, pointing along `heading`,
/// `half` its length and width: `+along+across, +along-across,
/// -along+across, -along-across` ([`BoxFeature`] indexes them so).
pub(crate) fn box_corners<R: Real>(centre: [R; 2], heading: [R; 2], half: [f64; 2]) -> [[R; 2]; 4] {
    let along = [heading[0] * half[0], heading[1] * half[0]];
    let across = [-heading[1] * half[1], heading[0] * half[1]];
    let at = |a: f64, c: f64| {
        [
            centre[0] + along[0] * a + across[0] * c,
            centre[1] + along[1] * a + across[1] * c,
        ]
    };
    [at(1.0, 1.0), at(1.0, -1.0), at(-1.0, 1.0), at(-1.0, -1.0)]
}

/// Signed distance from `p` to the box centred at `centre`, pointing along
/// `heading`, `half` its length and width: how far outside it, or, inside,
/// minus how far in from its nearest side.
fn point_to_box<R: Real>(p: [R; 2], centre: [R; 2], heading: [R; 2], half: [f64; 2]) -> R {
    let (dx, dy) = (p[0] - centre[0], p[1] - centre[1]);
    let qx = (dx * heading[0] + dy * heading[1]).abs() - half[0];
    let qy = (dy * heading[0] - dx * heading[1]).abs() - half[1];
    if qx.v() > 0.0 && qy.v() > 0.0 {
        hypot_r(qx, qy)
    } else if qx.v() >= qy.v() {
        qx
    } else {
        qy
    }
}

/// How far two boxes overlap along the unit axis `w`: the sum of their
/// half extents along it less how far apart their centres are along it;
/// negative when `w` separates them.
fn axis_overlap<R: Real>(
    w: [R; 2],
    a: ([R; 2], [R; 2], [f64; 2]),
    b: ([R; 2], [R; 2], [f64; 2]),
) -> R {
    let apart = (w[0] * (b.0[0] - a.0[0]) + w[1] * (b.0[1] - a.0[1])).abs();
    half_extent(w, a.1, a.2) + half_extent(w, b.1, b.2) - apart
}

/// How far a box pointing along `heading`, `half` its length and width,
/// reaches either way from its centre along the unit axis `w`.
fn half_extent<R: Real>(w: [R; 2], heading: [R; 2], half: [f64; 2]) -> R {
    let along = w[0] * heading[0] + w[1] * heading[1];
    let across = w[1] * heading[0] - w[0] * heading[1];
    along.abs() * half[0] + across.abs() * half[1]
}

/// The axis `k` of [`BoxFeature::Overlap`]: the ego's heading and its
/// normal, then the actor's.
fn overlap_axis<R: Real>(k: usize, ego: [R; 2], actor: [R; 2]) -> [R; 2] {
    let h = if k < 2 { ego } else { actor };
    if k.is_multiple_of(2) {
        h
    } else {
        [-h[1], h[0]]
    }
}

/// The gap between the circles round the ego's box and an actor's shape:
/// where it is positive the shapes are apart, by no less than it.
/// `ego_radius` is the ego's circle's, `ego.half[0].hypot(ego.half[1])`.
fn circle_gap(ego: &EgoBox<f64>, ego_radius: f64, shape: &ActorShape) -> f64 {
    let (centre, radius) = match *shape {
        ActorShape::Box { centre, half, .. } => (centre, half[0].hypot(half[1])),
        ActorShape::Circle { centre, radius } => (centre, radius),
    };
    (centre[0] - ego.centre[0]).hypot(centre[1] - ego.centre[1]) - ego_radius - radius
}

/// [`feature_distance`] at its minimum: the exact signed distance between
/// the ego's box and `shape`, and the feature attaining it. Apart, it is
/// the least distance from a corner of either box to the other (two
/// convex polygons apart come nearest at a vertex of one); overlapping,
/// minus the least overlap along the four sides' normals (the separating
/// axis theorem's penetration depth). It is zero where they touch, either
/// way. A circle is its centre's signed distance to the ego's box, less its
/// radius.
pub(crate) fn box_distance(ego: &EgoBox<f64>, shape: &ActorShape) -> (f64, BoxFeature) {
    match *shape {
        ActorShape::Circle { .. } => {
            let f = BoxFeature::ActorCorner(0);
            (feature_distance(ego, shape, f), f)
        }
        ActorShape::Box {
            centre,
            heading,
            half,
        } => {
            let overlaps: [f64; 4] =
                std::array::from_fn(|k| feature_distance(ego, shape, BoxFeature::Overlap(k)));
            if overlaps.iter().all(|o| *o < 0.0) {
                let k = (0..4)
                    .max_by(|i, j| overlaps[*i].total_cmp(&overlaps[*j]))
                    .unwrap_or(0);
                return (overlaps[k], BoxFeature::Overlap(k));
            }
            // [`feature_distance`]'s corner features, each box's corners
            // worked out once.
            let ego_corners = box_corners(ego.centre, ego.heading, ego.half);
            let actor_corners = box_corners(centre, heading, half);
            (0..4)
                .map(|i| {
                    let d = point_to_box(ego_corners[i], centre, heading, half);
                    (d, BoxFeature::EgoCorner(i))
                })
                .chain((0..4).map(|i| {
                    let d = point_to_box(actor_corners[i], ego.centre, ego.heading, ego.half);
                    (d, BoxFeature::ActorCorner(i))
                }))
                .fold((f64::INFINITY, BoxFeature::Overlap(0)), |m, x| {
                    if x.0 < m.0 {
                        x
                    } else {
                        m
                    }
                })
        }
    }
}

/// The signed distance between the ego's box and `shape` as `feature`
/// reckons it ([`box_distance`]), at `R`: the actor's shape is fixed, the
/// ego's box moves with the plan.
pub(crate) fn feature_distance<R: Real>(
    ego: &EgoBox<R>,
    shape: &ActorShape,
    feature: BoxFeature,
) -> R {
    let lift = |p: P2| [R::cst(p[0]), R::cst(p[1])];
    match (*shape, feature) {
        (ActorShape::Circle { centre, radius }, _) => {
            point_to_box(lift(centre), ego.centre, ego.heading, ego.half) - radius
        }
        (
            ActorShape::Box {
                centre,
                heading,
                half,
            },
            BoxFeature::EgoCorner(i),
        ) => point_to_box(
            box_corners(ego.centre, ego.heading, ego.half)[i],
            lift(centre),
            lift(heading),
            half,
        ),
        (
            ActorShape::Box {
                centre,
                heading,
                half,
            },
            BoxFeature::ActorCorner(i),
        ) => point_to_box(
            box_corners(lift(centre), lift(heading), half)[i],
            ego.centre,
            ego.heading,
            ego.half,
        ),
        (
            ActorShape::Box {
                centre,
                heading,
                half,
            },
            BoxFeature::Overlap(k),
        ) => -axis_overlap(
            overlap_axis(k, ego.heading, lift(heading)),
            (ego.centre, ego.heading, ego.half),
            (lift(centre), lift(heading), half),
        ),
    }
}

/// Gap to the lead vehicle beyond the RSS safe longitudinal distance,
/// bumper to bumper (`_headway_slack`); exactly `cap` with no lead.
fn headway_slack<R: Real>(
    station: R,
    speed: R,
    t: usize,
    inputs: &RolloutInputs,
    limits: &Limits,
) -> R {
    let cap = limits.saturation_m;
    let lead = inputs.lead_station_m[t];
    if !lead.is_finite() {
        return R::cst(cap);
    }
    let lead_speed = inputs.lead_speed_mps[t].max(0.0);
    let rho = limits.rss_response();
    let accel = limits.rss_response_accel_mps2;
    let brake = limits.max_decel_mps2;
    let lead_brake = inputs.lead_brake_mps2.unwrap_or(f64::INFINITY);
    let reaction = speed * rho + 0.5 * accel * rho * rho;
    let ours = (speed + rho * accel).square() / (2.0 * brake);
    let required = (reaction + ours - lead_speed * lead_speed / (2.0 * lead_brake))
        .clamp_min(limits.standstill_gap_m);
    let gap = -station + lead - limits.ego_front_m();
    saturate(gap - required, cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Dual;

    fn ego(centre: P2, yaw: f64, half: [f64; 2]) -> EgoBox<f64> {
        EgoBox {
            centre,
            heading: [yaw.cos(), yaw.sin()],
            half,
        }
    }

    fn rect(centre: P2, yaw: f64, half: [f64; 2]) -> ActorShape {
        ActorShape::Box {
            centre,
            heading: [yaw.cos(), yaw.sin()],
            half,
        }
    }

    /// Points round the boundary of a box, `n` to a side.
    fn boundary(centre: P2, yaw: f64, half: [f64; 2], n: usize) -> Vec<P2> {
        let (c, s) = (yaw.cos(), yaw.sin());
        let mut out = Vec::new();
        for i in 0..=n {
            let u = 2.0 * i as f64 / n as f64 - 1.0;
            for (a, b) in [(u, 1.0), (u, -1.0), (1.0, u), (-1.0, u)] {
                let (x, y) = (a * half[0], b * half[1]);
                out.push([centre[0] + c * x - s * y, centre[1] + s * x + c * y]);
            }
        }
        out
    }

    #[test]
    fn the_distance_between_boxes_is_exact() {
        let half = [3.5, 1.25];
        let e = ego([0.0, 0.0], 0.0, half);
        // Side by side, abreast: the gap between their sides.
        let (d, _) = box_distance(&e, &rect([0.0, 3.0], 0.0, [0.185, 0.185]));
        assert!((d - (3.0 - 1.25 - 0.185)).abs() < 1e-12, "{d}");
        // Nose to tail.
        let (d, _) = box_distance(&e, &rect([10.0, 0.0], 0.0, [2.0, 1.0]));
        assert!((d - (10.0 - 3.5 - 2.0)).abs() < 1e-12, "{d}");
        // Corner to corner, diagonally apart.
        let (d, _) = box_distance(&e, &rect([3.5 + 4.0, 1.25 + 3.0], 0.0, [0.0, 0.0]));
        assert!((d - 5.0).abs() < 1e-12, "{d}");
        // Overlapping by 0.3 m across: minus the overlap.
        let (d, f) = box_distance(&e, &rect([0.0, 1.25 + 1.0 - 0.3], 0.0, [2.0, 1.0]));
        assert!((d + 0.3).abs() < 1e-12, "{d}");
        assert!(matches!(f, BoxFeature::Overlap(_)));
        // A circle: its centre's distance to the box, less its radius.
        let circle = ActorShape::Circle {
            centre: [0.0, 3.0],
            radius: 0.5,
        };
        let (d, _) = box_distance(&e, &circle);
        assert!((d - (3.0 - 1.25 - 0.5)).abs() < 1e-12, "{d}");
        // Apart at any angle, the least distance between the boundaries.
        let mut state = 7u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..200 {
            let yaw_e = uniform() * 6.3;
            let e = ego([uniform() * 4.0, uniform() * 4.0], yaw_e, half);
            let centre = [uniform() * 20.0 - 10.0, uniform() * 20.0 - 10.0];
            let (yaw_a, half_a) = (uniform() * 6.3, [uniform() * 2.0, uniform()]);
            let (d, _) = box_distance(&e, &rect(centre, yaw_a, half_a));
            let a = boundary(centre, yaw_a, half_a, 400);
            let b = boundary(e.centre, yaw_e, half, 400);
            let sampled = a
                .iter()
                .flat_map(|p| b.iter().map(move |q| (p[0] - q[0]).hypot(p[1] - q[1])))
                .fold(f64::INFINITY, f64::min);
            if d > 0.0 {
                assert!(
                    d <= sampled + 1e-9 && sampled - d < 0.02,
                    "{d} vs {sampled}"
                );
            }
        }
    }

    /// A long ego (7.0 m x 2.5 m, turning no tighter than 8.0 m) moving
    /// across by a pass's shift at full lock, abreast of a box 0.5 m off its
    /// side: its box along the route's tangent keeps clear of it, but the
    /// ego points the way it moves, and its front corner swings out into
    /// the box. `collision_free` measures the box turned by the plan's yaw.
    #[test]
    fn the_ego_box_turns_with_the_plan() {
        let mut config = StlDriverConfig::default();
        config.limits.ego_length_m = 7.0;
        config.limits.ego_width_m = 2.5;
        config.limits.max_curvature_per_m = Some(1.0 / 8.0);
        let limits = &config.limits;
        let geometry = crate::passing::PassGeometry::new(&config);
        // The shift round a pedestrian at the kerb, taken on over the
        // tightest taper: its steepest slope is `shift pi / 2 L`, midway.
        let shift = 1.356;
        let taper = geometry.tightest_taper_m(shift);
        let slope = shift * std::f64::consts::PI / (2.0 * taper);
        let rig = [0.0, shift / 2.0];
        let half_width = limits.ego_width_m / 2.0;
        // Beside the ego's front half, 0.5 m off its left side.
        let front = limits.ego_front_m();
        let beside = rect(
            [front - 1.0, rig[1] + half_width + 0.5 + 0.5],
            0.0,
            [1.0, 0.5],
        );
        let along_route = EgoBox::at(rig, [1.0, 0.0], limits);
        let (apart, _) = box_distance(&along_route, &beside);
        assert!((apart - 0.5).abs() < 1e-12, "{apart}");
        let heading = ego_heading([1.0, 0.0], 1.0, slope);
        assert!((heading[1].atan2(heading[0]) - slope.atan()).abs() < 1e-12);
        let turned = EgoBox::at(rig, heading, limits);
        let (overlap, feature) = box_distance(&turned, &beside);
        assert!(overlap < 0.0, "{overlap}");
        assert!(matches!(feature, BoxFeature::Overlap(_)), "{feature:?}");
        // The gradient reaches the offset's slope, and so the plan's yaw.
        let at = |slope: f64| {
            box_distance(
                &EgoBox::at(rig, ego_heading([1.0, 0.0], 1.0, slope), limits),
                &beside,
            )
            .0
        };
        let x = Dual::<6>::var(slope, 0);
        let one = Dual::<6>::cst(1.0);
        let zero = Dual::<6>::cst(0.0);
        let dual_heading = ego_heading([one, zero], one, x);
        let dual_rig = [Dual::<6>::cst(rig[0]), Dual::<6>::cst(rig[1])];
        let dual = feature_distance(
            &EgoBox::at(dual_rig, dual_heading, limits),
            &beside,
            feature,
        );
        assert!((dual.v() - overlap).abs() < 1e-12);
        let h = 1e-6;
        let numeric = (at(slope + h) - at(slope - h)) / (2.0 * h);
        assert!(
            (dual.d[0] - numeric).abs() < 1e-5,
            "{} vs {numeric}",
            dual.d[0]
        );
        assert!(dual.d[0] < 0.0);
    }

    /// The gradient of the feature attaining the distance is the distance's
    /// own, against finite differences, for an ego moving and turning.
    #[test]
    fn the_box_distance_carries_its_gradient() {
        let half = [2.35, 1.0];
        let shape = rect([6.0, 2.5], 0.4, [2.0, 0.9]);
        for (x0, y0, yaw0) in [(0.0, 0.0, 0.1), (1.0, 0.8, 0.3), (2.5, 1.5, -0.2)] {
            let at = |x: f64, y: f64, yaw: f64| box_distance(&ego([x, y], yaw, half), &shape);
            let (d, feature) = at(x0, y0, yaw0);
            let x = Dual::<6>::var(x0, 0);
            let y = Dual::<6>::var(y0, 1);
            let yaw = Dual::<6>::var(yaw0, 2);
            let e = EgoBox {
                centre: [x, y],
                // The heading to first order about `yaw0`: exact there, and
                // with its derivative.
                heading: [
                    Dual::cst(yaw0.cos()) - (yaw - yaw0) * yaw0.sin(),
                    Dual::cst(yaw0.sin()) + (yaw - yaw0) * yaw0.cos(),
                ],
                half,
            };
            let dual = feature_distance(&e, &shape, feature);
            assert!((dual.v() - d).abs() < 1e-12);
            let h = 1e-6;
            for (k, (dx, dy, dyaw)) in [(h, 0.0, 0.0), (0.0, h, 0.0), (0.0, 0.0, h)]
                .iter()
                .enumerate()
            {
                let numeric = (at(x0 + dx, y0 + dy, yaw0 + dyaw).0
                    - at(x0 - dx, y0 - dy, yaw0 - dyaw).0)
                    / (2.0 * h);
                assert!(
                    (dual.d[k] - numeric).abs() < 1e-5,
                    "{k}: {} vs {numeric}",
                    dual.d[k]
                );
            }
        }
    }

    #[test]
    fn the_ramp_time_is_the_inverse_of_the_ramp_distance() {
        // From rest to 8 m/s at 1.5 m/s^2: 5.33 s and 21.3 m of speeding up.
        for (speed0, distance) in [
            (0.0, 5.0),
            (0.0, 21.0),
            (0.0, 47.0),
            (3.0, 30.0),
            (8.0, 40.0),
        ] {
            let t = ramp_time_s(speed0, 8.0, 1.5, distance);
            assert!((ramp_distance_m(speed0, 8.0, 1.5, t) - distance).abs() < 1e-9);
        }
        assert!(
            (ramp_time_s(0.0, 8.0, 1.5, 47.0) - (16.0 / 3.0 + (47.0 - 64.0 / 3.0) / 8.0)).abs()
                < 1e-12
        );
        assert_eq!(ramp_time_s(5.0, 8.0, 1.5, -1.0), 0.0);
    }
}
