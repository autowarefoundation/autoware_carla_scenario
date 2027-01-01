//! Every tunable in one place: `stl_driver/config.py`, with the same names and
//! the same defaults.
//!
//! These defaults are the single source of truth: the Python package reads
//! them from here (through the binding), so a value changes in one place.
//! Every struct deserializes with defaults, so a partial JSON object sets the
//! fields it names and keeps the rest; [`config_from_value`] is
//! `config_from_mapping`, with its checks and its error messages.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::crosswalk::Crosswalk;
use crate::keep_lateral::KeepLateral;
use crate::passing::Passing;
use crate::road_users::RoadUsers;
use crate::signalling::Signalling;
use crate::steering::Steering;
use crate::stop_sign::StopSign;
use crate::turning::Turning;
use crate::Error;

/// The planning grid.
///
/// `step_s` matches the runtime's `policy_timestep_s` so that consecutive
/// plans line up, and `n_steps` covers four seconds -- long enough that the
/// controller's speed-dependent pure-pursuit lookahead (4-20 m) always falls
/// inside the plan.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Horizon {
    pub n_steps: usize,
    #[serde(with = "crate::jsonf::num")]
    pub step_s: f64,
}

impl Default for Horizon {
    fn default() -> Self {
        Horizon {
            n_steps: 40,
            step_s: 0.1,
        }
    }
}

/// Python's `round`: half to even.
pub(crate) fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

impl Horizon {
    pub fn duration_s(&self) -> f64 {
        self.n_steps as f64 * self.step_s
    }

    /// The signal row sampled at `seconds` from now, clamped into the
    /// horizon.
    ///
    /// Row `k` of a plan's signal is the state at `(k + 1) * step_s`: the
    /// rollout and the forecast both sample at `step_s, 2 * step_s, ...`, and
    /// "now" is not a row. So the row for a time is one less than the number
    /// of steps to it. STL intervals are indices, not seconds: every rule
    /// that wants a wall-clock window goes through here.
    pub fn index_at(&self, seconds: f64) -> usize {
        let row = round_half_even(seconds / self.step_s) as i64 - 1;
        row.clamp(0, self.n_steps as i64 - 1) as usize
    }

    /// How many signal rows fall within the first `seconds`, clamped to the
    /// horizon: `signal[..rows_within(s)]` is the plan up to and including
    /// the row at `s`.
    pub fn rows_within(&self, seconds: f64) -> usize {
        (round_half_even(seconds / self.step_s) as i64).clamp(0, self.n_steps as i64) as usize
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.n_steps == 0 {
            return Err(Error::new(format!(
                "n_steps must be positive, got {}",
                self.n_steps
            )));
        }
        if !self.step_s.is_finite() || self.step_s <= 0.0 {
            return Err(Error::new(format!(
                "step_s must be positive, got {}",
                py_float(self.step_s)
            )));
        }
        Ok(())
    }
}

/// The physical and legal envelope the rules assert.
///
/// These are the numbers that give the specification its meaning; a reader
/// who wants to know what "comfortable" means should find the answer here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits {
    // -- legality ---------------------------------------------------------
    /// Allowed overshoot of the target speed -- the lower of the cruise speed
    /// and the posted limit (`StlDriverConfig::target_speed_mps`) -- before
    /// `speed_limit` is violated.
    #[serde(with = "crate::jsonf::num")]
    pub speed_tolerance_mps: f64,
    /// Fallback cap when the runtime reports no speed limit (0 means unknown).
    #[serde(with = "crate::jsonf::num")]
    pub default_speed_limit_mps: f64,
    /// How much room under the limit still counts as more room.
    ///
    /// `speed_headroom` reads exactly above the limit and saturates below it,
    /// over this scale. Without the saturation `speed_limit` paid for every
    /// metre per second given up while `makes_progress` saturated, so on an
    /// empty road under an 8 m/s limit the objective's happiest cruise was
    /// 6.5 m/s. Swept on that road (best legal cruise, cost of 1 m/s over):
    /// 0.50 -> 7.25 / 2.33, 0.75 -> 7.00 / 2.46, 1.00 -> 6.75 / 2.53,
    /// unsaturated -> 6.75 / 2.67. 0.5 is too narrow the other way (plans
    /// crossed the limit on 2.5% of steps); 0.75 keeps the approach under
    /// gradient while refusing to pay for a dawdle.
    #[serde(with = "crate::jsonf::num")]
    pub speed_headroom_scale_mps: f64,
    /// A published route shorter than this ends where it ends, and the
    /// vehicle stops there (`stop_at_route_end`). The runtime publishes a
    /// fixed length of road ahead (80 m) wherever the road goes on, so a
    /// shorter one is a route that stops. 0 turns stopping at a route's end
    /// off.
    #[serde(with = "crate::jsonf::num")]
    pub route_ends_within_m: f64,

    // -- safety -----------------------------------------------------------
    /// A requirement's least gap between the ego's box and every predicted
    /// actor's, m: a floor on the clearance kept ([`Limits::clearance_m`]),
    /// which is otherwise the ego's own tracking error
    /// (`ego_tracking_error_m`). 0, the default, is no requirement. A
    /// campaign sets it to a requirement's lateral gap.
    #[serde(with = "crate::jsonf::num")]
    pub collision_margin_m: f64,
    /// How far the vehicle's box strays outside the box its plan put it in,
    /// m: the clearance `collision_free` keeps between the planned box and
    /// every predicted actor's ([`Limits::clearance_m`]), so that the box as
    /// driven, not only the one planned, keeps clear. The box as driven lies
    /// inside the planned box grown by this much (both are convex), so no
    /// gap to another box is less than the planned gap less it, whichever
    /// way the box strayed.
    ///
    /// A property of the vehicle and of what tracks the plan: measured, not
    /// chosen (`tools/measure_errors.py position`; per vehicle,
    /// `stl_driver.config.EGO_TRACKING_ERROR_M`): over every tick of every
    /// run, the most a corner of the box as driven
    /// stood outside the plan's box at the plan's pose and heading at that
    /// time. What other road users may do is not in it: that is RSS's.
    ///
    /// The vehicle's, never the driver's: `None` by default -- one
    /// vehicle's is no other's -- and a session refuses an ego without it
    /// ([`StlDriverConfig::check_ego`]). A config not checked reckons none
    /// strayed ([`Limits::tracking_error_m`]).
    #[serde(with = "crate::jsonf::opt")]
    pub ego_tracking_error_m: Option<f64>,
    /// The longitudinal safe distance follows Responsibility-Sensitive Safety
    /// (Shalev-Shwartz, Shammah & Shashua 2017):
    ///
    /// `d = v_r*rho + a*rho^2/2 + (v_r + rho*a)^2 / 2*b_min - v_f^2 / 2*b_max`
    ///
    /// The last term credits the lead for the distance its own braking takes,
    /// which a fixed time headway leaves out. `b_min` is the braking the
    /// ego commits to, the plans' own bound (`max_decel_mps2`, which a
    /// campaign sets to its requirement's); `b_max` the lead's kind's
    /// `decel_max_mps2` (`road_users`), the scenario's -- not given, the lead
    /// may stop at once and is credited none.
    ///
    /// `rho`: the ego's response time, s ([`Limits::rss_response`]). Given,
    /// it is taken as it is; `None`, the default, it is reckoned at run time
    /// from the session's timing and the vehicle's lag: the longest a plan
    /// waits for the next (`replan_period_s`), the tick a hazard waits to be
    /// seen (`tick_s`), and the lag of the vehicle's acceleration behind a
    /// plan's command (`actuation_lag_s`, not less than 0).
    #[serde(with = "crate::jsonf::opt")]
    pub rss_response_s: Option<f64>,
    /// How long a plan waits for the next, s: the period the runtime asks the
    /// policy for plans at -- the session's, lent as it starts
    /// (`EgoPolicy.lend_session_timing`). No default.
    #[serde(with = "crate::jsonf::opt")]
    pub replan_period_s: Option<f64>,
    /// The simulation's tick, s: a hazard that appears between ticks is first
    /// seen at the next -- the session's, lent as it starts. No default.
    #[serde(with = "crate::jsonf::opt")]
    pub tick_s: Option<f64>,
    /// How far the vehicle's acceleration lags behind the plan's command, s:
    /// the vehicle's, measured (`tools/measure_errors.py latency`, its
    /// `lag_s`; per vehicle, `stl_driver.config.ACTUATION_LAG_S`); may be
    /// negative, as a fit, and counts as 0 then. No default: one vehicle's
    /// is no other's.
    #[serde(with = "crate::jsonf::opt")]
    pub actuation_lag_s: Option<f64>,
    /// What we might still be doing during that delay.
    #[serde(with = "crate::jsonf::num")]
    pub rss_response_accel_mps2: f64,
    /// A requirement's least time headway to the vehicle ahead, s: the
    /// centre-to-centre gap along the route over the ego's speed
    /// (`time_headway`, `docs/RULES.md`). The scenario's, never the
    /// driver's: `None` by default, no rule. A campaign sets it to a
    /// requirement's "keep at least `T_h` s behind the vehicle ahead".
    #[serde(with = "crate::jsonf::opt")]
    pub time_headway_s: Option<f64>,
    /// Never ride closer than this, whatever the arithmetic says.
    #[serde(with = "crate::jsonf::num")]
    pub standstill_gap_m: f64,
    /// Half-width of the corridor `lane_keeping` allows.
    #[serde(with = "crate::jsonf::num")]
    pub lane_half_width_m: f64,
    /// How wide an unmapped painted area between lanelets, between the road
    /// the ego is on and road beyond it, the road is taken to go on across
    /// when no barrier lies across it (`road`), m: a map leaves such an area
    /// between two solid lines where a painted median widens towards a
    /// junction, or a turn pocket splits off. Narrower than a lane, so no
    /// lane the map left out lies in it; 0 takes the road to end at every
    /// such area.
    #[serde(with = "crate::jsonf::num")]
    pub road_bridge_m: f64,

    // -- comfort ----------------------------------------------------------
    /// What `comfort` asserts. These bounds belong to the *specification*;
    /// what a *plan* may command is tighter -- see
    /// `accel_tracking_error_mps2` and [`Limits::plan_accel_envelope`].
    #[serde(with = "crate::jsonf::num")]
    pub max_accel_mps2: f64,
    #[serde(with = "crate::jsonf::num")]
    pub max_decel_mps2: f64,
    #[serde(with = "crate::jsonf::num")]
    pub max_jerk_mps3: f64,
    #[serde(with = "crate::jsonf::num")]
    pub max_lat_accel_mps2: f64,
    /// The tightest the specification lets the ego turn, 1/m: the
    /// reciprocal of the smallest turning radius it gives the ego's vehicle.
    /// The scenario's, never the driver's: `None` by default, and a session
    /// refuses an ego without it, and so does a driver
    /// ([`StlDriverConfig::check_ego`]).
    /// The ego turns no tighter than this nor than its own wheels let it
    /// at the speed ([`StlDriverConfig::max_curvature_at`]); a move across,
    /// round a parked vehicle, is laid out within both (`passing::taper_m`).
    #[serde(with = "crate::jsonf::opt")]
    pub max_curvature_per_m: Option<f64>,
    /// The hardest a plan may brake, beyond `max_decel_mps2`: only a plan
    /// the search turns to when no comfortable one keeps the hard rules
    /// ([`crate::rollout::Envelope::Emergency`]), and the fallback plan.
    #[serde(with = "crate::jsonf::num")]
    pub emergency_decel_mps2: f64,
    /// How far inside the jerk bound a plan keeps itself, as a fraction of it.
    ///
    /// Landing exactly on a bound leaves the rule reading exactly zero, where
    /// float error alone decides whether it counts as satisfied. Derived here
    /// rather than at each use: the opening jerk is the difference between
    /// the measured acceleration and the first knot over one 0.1 s tick, so
    /// two callers insetting differently put ten times their disagreement
    /// into the jerk. The acceleration bounds are kept inside by
    /// `accel_tracking_error_mps2` instead.
    #[serde(with = "crate::jsonf::num")]
    pub plan_bound_inset: f64,
    /// How far the vehicle's acceleration strays from the plan's, m/s²: a plan
    /// keeps this far inside `max_accel_mps2` and `max_decel_mps2`
    /// ([`Limits::plan_accel_envelope`]), so that the acceleration the vehicle
    /// delivers, not only the one planned, keeps to them.
    ///
    /// A property of the vehicle and of what tracks the plan, not of the
    /// specification: measured, not chosen (`tools/measure_errors.py accel`;
    /// per vehicle, `stl_driver.config.ACCEL_TRACKING_ERROR_MPS2`): the most
    /// the vehicle's acceleration, as CARLA reports it, stayed above the
    /// plan's ceiling for 0.5 s on end -- how long a comfort requirement lets
    /// a bound be exceeded for. Positive: with nothing left between it and
    /// the bound, a plan pinned there reads exactly zero.
    ///
    /// The vehicle's, never the driver's: `None` by default -- one
    /// vehicle's is no other's -- and a session refuses an ego without it
    /// ([`StlDriverConfig::check_ego`]). A config not checked keeps its
    /// plans to the bounds themselves ([`Limits::plan_accel_envelope`]).
    #[serde(with = "crate::jsonf::opt")]
    pub accel_tracking_error_mps2: Option<f64>,

    // -- liveness ---------------------------------------------------------
    /// `makes_progress` asks for this fraction of what free-flow travel over
    /// the horizon would cover: a floor on effort, not a demand to speed.
    #[serde(with = "crate::jsonf::num")]
    pub progress_fraction: f64,
    /// Where the runtime sets the ego a velocity limit, `makes_progress` asks
    /// instead for this fraction of what holding that speed covers, reached
    /// at `pace_accel_mps2` (or straight away from above it).
    #[serde(with = "crate::jsonf::num")]
    pub pace_fraction: f64,
    /// The acceleration that pace is reached at: inside `max_accel_mps2`, so
    /// that a pull-away to the speed set can keep `comfort`.
    #[serde(with = "crate::jsonf::num")]
    pub pace_accel_mps2: f64,
    /// The deceleration a comfortable slow-down brakes at, towards a lower
    /// speed ahead -- a speed zone, the turning speed through a junction,
    /// a limit below the speed -- inside `max_decel_mps2`. Apart from
    /// `pace_accel_mps2`: requirements often allow braking well beyond the
    /// acceleration they allow, and braking at the pace instead started a
    /// slow-down too late to keep to (`docs/RULES.md`, `speed_limit`).
    #[serde(with = "crate::jsonf::num")]
    pub pace_decel_mps2: f64,
    /// Surplus distance beyond the progress target that stops earning reward.
    /// Finite on purpose -- an unbounded liveness reward would eventually
    /// outbid a hard safety rule.
    #[serde(with = "crate::jsonf::num")]
    pub progress_margin_m: f64,
    /// Below this the vehicle counts as stopped rather than crawling.
    #[serde(with = "crate::jsonf::num")]
    pub creep_speed_mps: f64,
    /// Clearance below which something counts as obstructing us, for the
    /// purpose of excusing a lack of progress. Gating on the lead vehicle
    /// alone missed most of what stops a car: crossing traffic, a vehicle
    /// alongside at a junction.
    #[serde(with = "crate::jsonf::num")]
    pub liveness_clearance_m: f64,
    /// How little room to stop must be left before a red light excuses being
    /// stopped rather than merely slowing: how close to its stop station
    /// (`ego_front_m` short of the line, the front at the line) the rear axle
    /// must come before it may settle.
    #[serde(with = "crate::jsonf::num")]
    pub liveness_stop_gap_m: f64,

    // -- geometry ---------------------------------------------------------
    /// Ego body dimensions, used to build its collision footprint.
    #[serde(with = "crate::jsonf::num")]
    pub ego_length_m: f64,
    #[serde(with = "crate::jsonf::num")]
    pub ego_width_m: f64,
    /// Distance from the rig origin (the rear axle) to the centre of the body.
    #[serde(with = "crate::jsonf::num")]
    pub ego_rear_axle_to_centre_m: f64,
    /// How much wider than the true body a footprint may be.
    ///
    /// Two discs per car inflate a 2.0 m body to 3.0 m, which leaves 0.29 m
    /// to a vehicle one 3.5 m lane away. Capping the inflation instead, and
    /// using however many discs that takes, keeps the approximation honest
    /// where it matters (`perception::footprint_discs`).
    #[serde(with = "crate::jsonf::num")]
    pub footprint_max_inflation_m: f64,
    /// Lateral half-extent within which an actor's *centre* counts as being
    /// in our lane, and so as something to follow.
    #[serde(with = "crate::jsonf::num")]
    pub lead_capture_half_width_m: f64,

    // -- prediction -------------------------------------------------------
    /// Predict other vehicles along the road rather than in a straight line.
    pub frenet_prediction: bool,
    /// Time constant on an actor's lateral rate relative to our route. 0
    /// integrates it unchanged over the whole horizon. Not for one seen
    /// setting out across into our lane, whose lateral acceleration is
    /// carried on instead, within its kind's lateral bounds
    /// (`perception::ActorTracks`, `docs/RULES.md`).
    #[serde(with = "crate::jsonf::num")]
    pub prediction_lateral_decay_s: f64,
    /// How far off the route Frenet coordinates still describe a vehicle
    /// usefully; beyond it the straight line is the more honest model.
    #[serde(with = "crate::jsonf::num")]
    pub frenet_prediction_half_width_m: f64,
    /// How near a predicted disc must come before the rollout is told about
    /// it: a floor, raised by `StlDriverConfig::actor_reach_m` to cover the
    /// ego's own reach at the config's top speed.
    #[serde(with = "crate::jsonf::num")]
    pub actor_reach_m: f64,

    // -- numerics ---------------------------------------------------------
    /// How many actor footprint discs the rollout is given, always: discs
    /// beyond it are dropped farthest-first (only the nearest can decide a
    /// minimum), and the rest padded with discs nothing can reach.
    pub max_actor_discs: usize,
    /// Distance-like columns saturate here rather than running to infinity.
    #[serde(with = "crate::jsonf::num")]
    pub saturation_m: f64,
    /// Magnitude of the +-gate columns that drive the implications.
    ///
    /// `Implies(a, b)` is `max(-rho_a, rho_b)`, so this one number sets both
    /// the value of a vacuously-true rule (`+gate`) and the floor on an
    /// active violation (`-gate`). 20 m comfortably brackets both.
    #[serde(with = "crate::jsonf::num")]
    pub gate_magnitude_m: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            speed_tolerance_mps: 0.5,
            default_speed_limit_mps: 13.9,
            speed_headroom_scale_mps: 0.75,
            route_ends_within_m: 60.0,
            collision_margin_m: 0.0,
            ego_tracking_error_m: None,
            rss_response_s: None,
            replan_period_s: None,
            tick_s: None,
            actuation_lag_s: None,
            rss_response_accel_mps2: 2.0,
            time_headway_s: None,
            standstill_gap_m: 2.5,
            lane_half_width_m: 1.2,
            road_bridge_m: 2.5,
            max_accel_mps2: 2.0,
            max_decel_mps2: 4.0,
            max_jerk_mps3: 4.0,
            max_lat_accel_mps2: 2.5,
            max_curvature_per_m: None,
            emergency_decel_mps2: 7.0,
            plan_bound_inset: 0.98,
            accel_tracking_error_mps2: None,
            progress_fraction: 0.5,
            pace_fraction: 0.98,
            pace_accel_mps2: 1.5,
            pace_decel_mps2: 1.5,
            progress_margin_m: 5.0,
            creep_speed_mps: 1.0,
            liveness_clearance_m: 2.0,
            liveness_stop_gap_m: 1.0,
            ego_length_m: 4.7,
            ego_width_m: 2.0,
            ego_rear_axle_to_centre_m: 1.4,
            footprint_max_inflation_m: 0.15,
            lead_capture_half_width_m: 1.7,
            frenet_prediction: true,
            prediction_lateral_decay_s: 1.5,
            frenet_prediction_half_width_m: 8.0,
            actor_reach_m: 60.0,
            max_actor_discs: 48,
            saturation_m: 100.0,
            gate_magnitude_m: 20.0,
        }
    }
}

impl Limits {
    /// Accelerations a plan may command, as `(lowest, highest)`.
    pub fn plan_accel_envelope(&self) -> (f64, f64) {
        let error = self.accel_tracking_error_mps2.unwrap_or(0.0);
        (-(self.max_decel_mps2 - error), self.max_accel_mps2 - error)
    }

    /// The ego's response time RSS reckons with, s: `rss_response_s` where
    /// given; else the longest a plan waits for the next, the lag of the
    /// vehicle's response (not less than 0) and the tick a hazard waits to
    /// be seen: `replan_period_s + max(actuation_lag_s, 0) + tick_s`. A part
    /// not given counts as 0, which only a config
    /// [`StlDriverConfig::check_ego`] has not passed has.
    pub fn rss_response(&self) -> f64 {
        self.rss_response_s.unwrap_or_else(|| {
            self.replan_period_s.unwrap_or(0.0)
                + self.actuation_lag_s.unwrap_or(0.0).max(0.0)
                + self.tick_s.unwrap_or(0.0)
        })
    }

    /// [`Limits::ego_tracking_error_m`], m; 0 where it is not given, which
    /// only a config [`StlDriverConfig::check_ego`] has not passed is.
    pub fn tracking_error_m(&self) -> f64 {
        self.ego_tracking_error_m.unwrap_or(0.0)
    }

    /// The clearance kept between the ego's planned box and every predicted
    /// actor's, m: the ego's tracking error, or a requirement's gap
    /// (`collision_margin_m`) where that is the larger.
    pub fn clearance_m(&self) -> f64 {
        self.collision_margin_m.max(self.tracking_error_m())
    }

    /// Distance from the rig origin, at the rear axle, to the front bumper.
    pub fn ego_front_m(&self) -> f64 {
        self.ego_rear_axle_to_centre_m + self.ego_length_m / 2.0
    }

    /// How far ahead of the rig origin a disc's near edge must be for no
    /// ego disc (`StlDriverConfig::ego_footprint`'s `offsets` and `radius`)
    /// to reach it within the collision margin.
    pub fn clear_ahead_m(&self, offsets: &[f64], radius: f64) -> f64 {
        offsets.iter().copied().fold(0.0f64, f64::max) + radius + self.clearance_m()
    }

    /// How far behind the rig origin a disc's near edge must be for no ego
    /// disc to reach it within the collision margin.
    pub fn clear_behind_m(&self, offsets: &[f64], radius: f64) -> f64 {
        offsets.iter().map(|o| -o).fold(0.0f64, f64::max) + radius + self.clearance_m()
    }

    /// Distance from the rig origin back to the rear bumper.
    pub fn ego_rear_m(&self) -> f64 {
        self.ego_length_m - self.ego_front_m()
    }

    /// The largest rate of change of acceleration a plan may command.
    pub fn plan_jerk_limit(&self) -> f64 {
        self.max_jerk_mps3 * self.plan_bound_inset
    }

    /// `(braking rate, ramp coefficient)` of a stop a plan can make.
    pub fn stopping_terms(&self) -> (f64, f64) {
        let (lowest, _) = self.plan_accel_envelope();
        let brake = -lowest;
        (brake, brake / (2.0 * self.plan_jerk_limit()))
    }

    /// How long a stop a plan can make takes from `speed_mps`: `v / b` at
    /// the braking rate, plus the ramp coefficient of
    /// [`Limits::stopping_terms`] for the braking to build up; 0 at rest.
    pub fn stopping_time_s(&self, speed_mps: f64) -> f64 {
        if speed_mps <= 0.0 {
            return 0.0;
        }
        let (brake, ramp) = self.stopping_terms();
        speed_mps / brake + ramp
    }

    /// `v^2 / 2b + v * b / 2j` at `speed`, unfloored, generic so the rollout
    /// keeps its gradient: the one place the formula is written.
    pub fn stopping_distance<R: crate::real::Real>(&self, speed: R) -> R {
        let (brake, ramp) = self.stopping_terms();
        speed * speed / (2.0 * brake) + speed * ramp
    }

    /// Room a plan needs to stop from `speed_mps`, as `stop_on_red` counts it.
    pub fn stopping_distance_m(&self, speed_mps: f64) -> f64 {
        self.stopping_distance(speed_mps.max(0.0))
    }

    /// The most room `stop_on_red` will ask for while a plan stops: along
    /// the hardest stop a plan can make (braking harder at the jerk limit
    /// from `accel_mps2`), the distance covered plus what the rule then asks
    /// for, at its peak.
    pub fn stop_room_m(&self, speed_mps: f64, accel_mps2: f64) -> f64 {
        let (brake, _) = self.stopping_terms();
        let jerk = self.plan_jerk_limit();
        let speed0 = speed_mps.max(0.0);
        let accel0 = accel_mps2.max(-brake).min(self.plan_accel_envelope().1);
        let ramp_s = (accel0 + brake) / jerk;
        let mut peak = self.stopping_distance_m(speed0);
        let samples = 64;
        for i in 1..=samples {
            let t = ramp_s * i as f64 / samples as f64;
            let speed = speed0 + accel0 * t - 0.5 * jerk * t * t;
            if speed <= 0.0 {
                break;
            }
            let covered = speed0 * t + 0.5 * accel0 * t * t - jerk * t * t * t / 6.0;
            peak = peak.max(covered + self.stopping_distance_m(speed));
        }
        peak
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.gate_magnitude_m.is_finite() {
            return Err(Error::new(format!(
                "gate_magnitude_m must be finite, got {}",
                py_float(self.gate_magnitude_m)
            )));
        }
        // A stop station is `ego_front_m` short of its line
        // (`perception::stop_short_of`): a plan overrunning it with its front
        // still short of the line reads a slack down to `-ego_front_m`, which
        // `-gate` must not clip.
        if self.gate_magnitude_m <= self.ego_front_m() {
            return Err(Error::new(format!(
                "gate_magnitude_m must exceed ego_front_m ({}), how far short of a \
                 line the ego stops, or ordinary stop-line overshoots would be clipped",
                py_float(self.ego_front_m())
            )));
        }
        if !self.route_ends_within_m.is_finite() || self.route_ends_within_m < 0.0 {
            return Err(Error::new(format!(
                "route_ends_within_m must be finite and not negative, got {}",
                py_float(self.route_ends_within_m)
            )));
        }
        if !self.road_bridge_m.is_finite() || self.road_bridge_m < 0.0 {
            return Err(Error::new(format!(
                "road_bridge_m must be finite and not negative, got {}",
                py_float(self.road_bridge_m)
            )));
        }
        for (name, value) in [
            ("collision_margin_m", self.collision_margin_m),
            ("ego_tracking_error_m", self.tracking_error_m()),
        ] {
            if value.is_nan() || value < 0.0 {
                return Err(Error::new(format!(
                    "{name} must not be negative, got {}",
                    py_float(value)
                )));
            }
        }
        for (name, value) in [
            ("rss_response_s", self.rss_response_s),
            ("replan_period_s", self.replan_period_s),
            ("tick_s", self.tick_s),
        ] {
            if let Some(value) = value {
                if !(value.is_finite() && value > 0.0) {
                    return Err(Error::new(format!(
                        "{name} must be positive, got {}",
                        py_float(value)
                    )));
                }
            }
        }
        if let Some(headway) = self.time_headway_s {
            if !(headway.is_finite() && headway > 0.0) {
                return Err(Error::new(format!(
                    "time_headway_s must be positive, got {}",
                    py_float(headway)
                )));
            }
        }
        if let Some(lag) = self.actuation_lag_s {
            if !lag.is_finite() {
                return Err(Error::new(format!(
                    "actuation_lag_s must be finite, got {}",
                    py_float(lag)
                )));
            }
        }
        if !(self.plan_bound_inset > 0.0 && self.plan_bound_inset <= 1.0) {
            return Err(Error::new(
                "plan_bound_inset must be a fraction of the comfort bounds",
            ));
        }
        for (name, value) in [
            ("max_accel_mps2", self.max_accel_mps2),
            ("max_decel_mps2", self.max_decel_mps2),
            ("max_jerk_mps3", self.max_jerk_mps3),
            ("max_lat_accel_mps2", self.max_lat_accel_mps2),
            ("emergency_decel_mps2", self.emergency_decel_mps2),
            // Magnitudes, as `max_decel_mps2` is: at zero or below the speed
            // reference never slows (or never speeds up), and NaN poisons
            // every speed the reference reckons from them.
            ("pace_accel_mps2", self.pace_accel_mps2),
            ("pace_decel_mps2", self.pace_decel_mps2),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::new(format!(
                    "{name} must be positive, got {}",
                    py_float(value)
                )));
            }
        }
        if let Some(k) = self.max_curvature_per_m {
            if !k.is_finite() || k <= 0.0 {
                return Err(Error::new(format!(
                    "max_curvature_per_m must be positive, got {}",
                    py_float(k)
                )));
            }
        }
        if let Some(error) = self.accel_tracking_error_mps2 {
            if !(error.is_finite()
                && error > 0.0
                && error < self.max_accel_mps2.min(self.max_decel_mps2))
            {
                return Err(Error::new(format!(
                    "accel_tracking_error_mps2 must be positive and below max_accel_mps2 ({}) \
                     and max_decel_mps2 ({}), got {}",
                    py_float(self.max_accel_mps2),
                    py_float(self.max_decel_mps2),
                    py_float(error)
                )));
            }
        }
        Ok(())
    }
}

/// Search budget and shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OptimizerConfig {
    /// Quasi-random seeds drawn once at construction and reused every step.
    pub n_samples: usize,
    /// Adam steps applied to each seed, all of them taken unless
    /// `time_budget_s` is set. Chosen to be what the search used to *reach*
    /// under a 70 ms wall-clock bound (3.9 to 4.5 steps), so that making the
    /// count fixed changed when the work happens rather than how much.
    pub n_refine_steps: usize,
    /// How many starting points the gradient stage descends from at once.
    /// Descending from one finds the nearest local optimum; selection is
    /// lexicographic (satisfying first, then the objective), so a braking
    /// seed winning on robustness can no longer trap the vehicle at a halt.
    pub n_refine_seeds: usize,
    #[serde(with = "crate::jsonf::num")]
    pub learning_rate: f64,
    /// Inverse temperature schedule for the smoothed objective: start soft so
    /// every timestep contributes gradient, finish sharp so the last steps
    /// optimize something close to the true min.
    #[serde(with = "crate::jsonf::num")]
    pub temperature_start: f64,
    #[serde(with = "crate::jsonf::num")]
    pub temperature_end: f64,
    /// Wall-clock bound on the whole search, or `None` to always take every
    /// refinement step.
    ///
    /// `None` by default, deliberately: a fixed amount of work, so that the
    /// same situation produces the same plan. Under a wall-clock bound it
    /// does not. Enforced by predicting whether the next step fits, and only
    /// with a clock given to the optimizer (`optimizer::Clock`): the core
    /// itself never reads one.
    #[serde(with = "crate::jsonf::opt")]
    pub time_budget_s: Option<f64>,
    /// Fixed for reproducibility -- the runtime's rollouts are seeded, and a
    /// policy that re-randomised would make them irreproducible.
    pub seed: u64,
    /// How far into the horizon a hard-rule violation must fall to count as
    /// imminent enough for the emergency plan, at the least: the window is
    /// the longer of this and the time a comfortable stop from the current
    /// speed takes ([`Limits::stopping_time_s`],
    /// [`crate::optimizer::Optimizer::fallback_rows`]).
    #[serde(with = "crate::jsonf::num")]
    pub fallback_window_s: f64,
    /// How much better a different plan must be, in merit (the exact
    /// weighted objective), before it is preferred over continuing last
    /// step's. Without it the parameter vector jumped clear across its own
    /// box on 48% of steps, and the commanded speed jittered.
    #[serde(with = "crate::jsonf::num")]
    pub continuity_margin: f64,
    /// Candidates echoed back as `sampled_trajectories_in_rig`.
    pub n_reported_candidates: usize,
    /// Threads torch may use. Kept so a settings file written for the Python
    /// policy still loads; the core is single-threaded and ignores it.
    pub torch_threads: usize,
    /// Compile the search with `torch.compile`. Kept for settings files;
    /// ignored here (there is nothing to compile).
    pub compile_search: bool,
    /// Where torch runs the search. Kept for settings files; ignored here.
    pub device: String,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        OptimizerConfig {
            n_samples: 64,
            n_refine_steps: 4,
            n_refine_seeds: 8,
            learning_rate: 0.3,
            temperature_start: 2.0,
            temperature_end: 8.0,
            time_budget_s: None,
            seed: 0,
            fallback_window_s: 1.2,
            continuity_margin: 0.3,
            n_reported_candidates: 4,
            torch_threads: 4,
            compile_search: true,
            device: "cpu".to_string(),
        }
    }
}

impl OptimizerConfig {
    /// The counts that must be at least one; every other count may be zero.
    pub const AT_LEAST_ONE: [&'static str; 3] = ["n_samples", "n_refine_seeds", "torch_threads"];

    pub fn validate(&self) -> Result<(), Error> {
        for (name, value) in [
            ("n_samples", self.n_samples),
            ("n_refine_seeds", self.n_refine_seeds),
            ("torch_threads", self.torch_threads),
        ] {
            if value < 1 {
                return Err(Error::new(format!(
                    "{name} must be at least 1, got {value}"
                )));
            }
        }
        // Zero is a legitimate "off": no gradient movement, no emergency
        // window beyond the rows the fallback always judges and a
        // comfortable stop's, no preference for the previous plan.
        for (name, value) in [
            ("learning_rate", self.learning_rate),
            ("fallback_window_s", self.fallback_window_s),
            ("continuity_margin", self.continuity_margin),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(Error::new(format!(
                    "{name} must be finite and not negative, got {}",
                    py_float(value)
                )));
            }
        }
        // Inverse temperatures: a negative one would turn the soft minimum
        // into a soft maximum.
        for (name, value) in [
            ("temperature_start", self.temperature_start),
            ("temperature_end", self.temperature_end),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(Error::new(format!(
                    "{name} must be positive, got {}",
                    py_float(value)
                )));
            }
        }
        if let Some(budget) = self.time_budget_s {
            if !budget.is_finite() || budget <= 0.0 {
                return Err(Error::new(format!(
                    "time_budget_s must be positive or None, got {}",
                    py_float(budget)
                )));
            }
        }
        Ok(())
    }
}

/// Everything the policy needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StlDriverConfig {
    /// Speed the policy aims for when nothing else binds. Capped by the
    /// posted limit when the runtime reports one.
    #[serde(with = "crate::jsonf::num")]
    pub cruise_speed_mps: f64,
    pub horizon: Horizon,
    pub limits: Limits,
    pub optimizer: OptimizerConfig,
    /// When the turn indicators are switched on and off (`signalling`).
    pub signalling: Signalling,
    /// When and how a stopped vehicle is passed (`passing`).
    pub passing: Passing,
    /// How slowly a turn through a junction is taken (`turning`).
    pub turning: Turning,
    /// How long the ego stands at a stop line no light governs (`stop_sign`).
    pub stop_sign: StopSign,
    /// When the ego gives way to a pedestrian at a crosswalk (`crosswalk`).
    pub crosswalk: Crosswalk,
    /// What other road users may do sideways, by kind: the bounds of the
    /// RSS lateral safe distance (`road_users`). None by default.
    pub road_users: RoadUsers,
    /// A requirement's least sideways gap from each kind of road user
    /// abreast of the ego, or the speed kept under without it
    /// (`keep_lateral`). None by default.
    pub keep_lateral: KeepLateral,
    /// The ego's steering, as its physics control gives it
    /// ([`crate::steering`]). None by default.
    pub steering: Steering,
    /// The side of the road traffic keeps to, `"right"` or `"left"`: which
    /// turn crosses the oncoming flow and gives way to it
    /// (`oncoming::read_oncoming`), a left turn where traffic keeps right
    /// and a right turn where it keeps left. `None` (the default) is the
    /// side the map says (`StepInput::driving_side`, its OpenDRIVE's road
    /// `rule`), or the right -- CARLA's towns' -- where nothing says.
    pub driving_side: Option<String>,
    /// Spacing of the resampled route table. Uniform on purpose: it turns
    /// the station lookup into index arithmetic.
    #[serde(with = "crate::jsonf::num")]
    pub route_table_ds_m: f64,
    /// Extra table length beyond what the fastest plan could reach, so the
    /// lookup never clamps at the end of a route.
    #[serde(with = "crate::jsonf::num")]
    pub route_table_margin_m: f64,
}

impl Default for StlDriverConfig {
    fn default() -> Self {
        StlDriverConfig {
            cruise_speed_mps: 8.0,
            horizon: Horizon::default(),
            limits: Limits::default(),
            optimizer: OptimizerConfig::default(),
            signalling: Signalling::default(),
            passing: Passing::default(),
            turning: Turning::default(),
            stop_sign: StopSign::default(),
            crosswalk: Crosswalk::default(),
            road_users: RoadUsers::default(),
            keep_lateral: KeepLateral::default(),
            steering: Steering::default(),
            driving_side: None,
            route_table_ds_m: 1.0,
            route_table_margin_m: 20.0,
        }
    }
}

impl StlDriverConfig {
    /// Refuse to drive an ego whose turning is not given: its steering
    /// (`steering`, the vehicle's physics) and the tightest its
    /// specification lets it turn (`limits.max_curvature_per_m`); nor one
    /// whose tracking errors are not (`limits.ego_tracking_error_m`,
    /// `limits.accel_tracking_error_mps2`: the vehicle's, measured). None
    /// has a default. A config without them is a config (each section
    /// checks what it is given), but no driver drives by one
    /// ([`crate::StlDriver::new`]); worded as
    /// `stl_driver.config.STLDriverConfig.check_ego`.
    pub fn check_ego(&self) -> Result<(), Error> {
        let missing = self.steering.missing();
        if !missing.is_empty() {
            return Err(Error::new(format!(
                "the ego's steering is not given ({}): it is the vehicle's, read off its \
                 physics control as the session starts (EgoPolicy.lend_vehicle_steering)",
                missing.join(", ")
            )));
        }
        if self.limits.max_curvature_per_m.is_none() {
            return Err(Error::new(
                "limits.max_curvature_per_m is not given: the tightest the ego may turn is its \
                 specification's (the smallest turning radius it gives the ego)",
            ));
        }
        for (name, absent, what, mode) in [
            (
                "ego_tracking_error_m",
                self.limits.ego_tracking_error_m.is_none(),
                "how far the vehicle's box strays outside its plan's",
                "position",
            ),
            (
                "accel_tracking_error_mps2",
                self.limits.accel_tracking_error_mps2.is_none(),
                "how far the vehicle's acceleration strays from its plan's",
                "accel",
            ),
        ] {
            if absent {
                return Err(Error::new(format!(
                    "limits.{name} is not given: it is {what}, measured for each vehicle \
                     (stl_driver.config's table, by blueprint); for one not measured, measure it \
                     from its runs (stl_driver/tools/measure_errors.py {mode}) and set \
                     limits.{name}"
                )));
            }
        }
        // The response time RSS reckons with, unless given: the session's
        // timing and the vehicle's lag.
        let limits = &self.limits;
        if limits.rss_response_s.is_none() {
            for (name, absent) in [
                ("replan_period_s", limits.replan_period_s.is_none()),
                ("tick_s", limits.tick_s.is_none()),
            ] {
                if absent {
                    return Err(Error::new(format!(
                        "limits.{name} is not given: it is the session's timing, which the \
                         runtime lends as the session starts (EgoPolicy.lend_session_timing); \
                         the ego's response time (limits.rss_response_s) is reckoned from it"
                    )));
                }
            }
            if limits.actuation_lag_s.is_none() {
                return Err(Error::new(
                    "limits.actuation_lag_s is not given: it is how far the vehicle's \
                     acceleration lags behind the plan's command, measured for each vehicle \
                     (stl_driver.config's table, by blueprint); for one not measured, measure \
                     it from its runs (stl_driver/tools/measure_errors.py latency, its lag_s) \
                     and set limits.actuation_lag_s",
                ));
            }
        }
        Ok(())
    }

    /// The tightest the ego may turn at `speed_mps`, 1/m: the less of the
    /// specification's bound (`limits.max_curvature_per_m`) and its wheels'
    /// at the speed (`steering`, [`crate::steering::Plant::max_curvature_at`]);
    /// infinite with neither given.
    pub fn max_curvature_at(&self, speed_mps: f64) -> f64 {
        crate::steering::max_curvature_at(
            self.limits.max_curvature_per_m,
            self.steering.plant().as_ref(),
            speed_mps,
        )
    }

    /// The ego's collision discs, as offsets from the rig origin (shifted
    /// forward from the body centre by `ego_rear_axle_to_centre_m`), and
    /// their shared radius.
    pub fn ego_footprint(&self) -> (Vec<f64>, f64) {
        let l = &self.limits;
        let (offsets, radius) = crate::perception::footprint_discs(
            l.ego_length_m,
            l.ego_width_m,
            l.footprint_max_inflation_m,
        );
        (
            offsets
                .into_iter()
                .map(|o| o + l.ego_rear_axle_to_centre_m)
                .collect(),
            radius,
        )
    }

    /// The side a turn across oncoming traffic goes to, +1 left and -1
    /// right: the left where traffic keeps right, the right where it keeps
    /// left. Traffic keeps to `driving_side` when set, else to `map_side`
    /// (the side the map says, `StepInput::driving_side`), else to the right.
    pub fn across_side(&self, map_side: Option<&str>) -> f64 {
        match self.driving_side.as_deref().or(map_side) {
            Some(LEFT) => -1.0,
            _ => 1.0,
        }
    }

    /// The speed to aim for, given what the runtime reports as the limits.
    /// A velocity limit the runtime sets wins over both the cruise speed and
    /// the posted limit.
    pub fn target_speed_mps(&self, speed_limit_mps: f64, velocity_limit_mps: Option<f64>) -> f64 {
        if let Some(v) = velocity_limit_mps {
            return v.max(0.0);
        }
        let limit = if speed_limit_mps > 0.0 {
            speed_limit_mps
        } else {
            self.limits.default_speed_limit_mps
        };
        self.cruise_speed_mps.min(limit)
    }

    /// How far the resampled route must reach to cover any plan.
    pub fn route_table_length_m(&self, velocity_limit_mps: Option<f64>) -> f64 {
        self.top_speed_mps(velocity_limit_mps) * self.horizon.duration_s()
            + self.route_table_margin_m
    }

    /// How near a predicted disc must come to be kept for `collision_free`:
    /// the ego's own reach, floored at `Limits::actor_reach_m`.
    pub fn actor_reach_m(&self, velocity_limit_mps: Option<f64>) -> f64 {
        let l = &self.limits;
        let reach = self.top_speed_mps(velocity_limit_mps) * self.horizon.duration_s()
            + l.ego_front_m()
            + l.clearance_m();
        l.actor_reach_m.max(reach)
    }

    /// How fast a road user the runtime does not report may come, m/s
    /// ([`crate::passing::Sight`], #3721): the posted limit, when the road
    /// gives one (`speed_limit_mps` positive and finite). Where it gives
    /// none (0, unknown), the fastest this driver would itself go without a
    /// limit -- its cruise speed or `default_speed_limit_mps`, whichever is
    /// faster -- since the road is then taken to allow that: traffic is
    /// given no less than the ego gives itself.
    pub fn unseen_traffic_speed_mps(&self, speed_limit_mps: f64) -> f64 {
        if speed_limit_mps.is_finite() && speed_limit_mps > 0.0 {
            speed_limit_mps
        } else {
            self.top_speed_mps(None)
        }
    }

    fn top_speed_mps(&self, velocity_limit_mps: Option<f64>) -> f64 {
        let mut top = self
            .cruise_speed_mps
            .max(self.limits.default_speed_limit_mps);
        if let Some(v) = velocity_limit_mps {
            top = top.max(v);
        }
        top
    }

    /// Distance `makes_progress` asks for under a velocity limit the runtime
    /// set: `pace_fraction` of speeding up to the target at `pace_accel_mps2`
    /// and holding it to the horizon's end. Above the target, of holding the
    /// target: no more than `speed_limit` allows, which a slow-down from the
    /// current speed would not be.
    pub fn paced_progress_target_m(&self, target_speed_mps: f64, current_speed_mps: f64) -> f64 {
        let l = &self.limits;
        let target = target_speed_mps.max(0.0);
        let v0 = current_speed_mps.max(0.0).min(target);
        l.pace_fraction
            * crate::rollout::ramp_distance_m(
                v0,
                target,
                l.pace_accel_mps2,
                self.horizon.duration_s(),
            )
    }

    /// Distance `makes_progress` asks the plan to cover: scaled by the speed
    /// we start from as well as the one we aim for, since a target from rest
    /// is otherwise unreachable. Above the target, the start counts as the
    /// target: no more than `speed_limit` allows.
    pub fn progress_target_m(&self, target_speed_mps: f64, current_speed_mps: f64) -> f64 {
        let target = target_speed_mps.max(0.0);
        let average = 0.5 * (current_speed_mps.max(0.0).min(target) + target);
        self.limits.progress_fraction * average * self.horizon.duration_s()
    }

    /// Distance `makes_progress` asks for where speed zones lie ahead: no
    /// more than `unzoned_m`, nor than a plan speeding up at
    /// `pace_accel_mps2` from `current_speed_mps` and never over
    /// `limit_at(distance ahead)` covers over the horizon, less
    /// `progress_margin_m` (what `makes_progress` rewards past what it asks
    /// for), so the plan is not drawn up against a zone.
    pub fn zoned_progress_target_m(
        &self,
        unzoned_m: f64,
        current_speed_mps: f64,
        limit_at: impl Fn(f64) -> f64,
    ) -> f64 {
        let l = &self.limits;
        let step = self.horizon.step_s;
        let mut covered = 0.0;
        let mut speed = current_speed_mps.max(0.0);
        for _ in 0..self.horizon.n_steps {
            let before = speed;
            speed = (speed + l.pace_accel_mps2 * step).min(limit_at(covered).max(0.0));
            // At the mean of the step's speeds, as the rollout integrates.
            covered += 0.5 * (before + speed) * step;
        }
        unzoned_m.min((covered - l.progress_margin_m).max(0.0))
    }

    /// Every `__post_init__` check of `config.py`, `signalling.py` and
    /// `passing.py`.
    pub fn validate(&self) -> Result<(), Error> {
        for (_, check) in self.section_checks() {
            check?;
        }
        self.validate_own()
    }

    /// Each section's own checks, by the name of the section.
    fn section_checks(&self) -> [(&'static str, Result<(), Error>); 11] {
        [
            ("horizon", self.horizon.validate()),
            ("limits", self.limits.validate()),
            ("optimizer", self.optimizer.validate()),
            ("signalling", self.signalling.validate()),
            ("passing", self.passing.validate()),
            ("turning", self.turning.validate()),
            ("stop_sign", self.stop_sign.validate()),
            ("crosswalk", self.crosswalk.validate()),
            ("road_users", self.road_users.validate()),
            ("keep_lateral", self.keep_lateral.validate()),
            ("steering", self.steering.validate()),
        ]
    }

    /// The checks of the top-level fields.
    fn validate_own(&self) -> Result<(), Error> {
        if !self.cruise_speed_mps.is_finite() || self.cruise_speed_mps <= 0.0 {
            return Err(Error::new(format!(
                "cruise_speed_mps must be positive, got {}",
                py_float(self.cruise_speed_mps)
            )));
        }
        if let Some(side) = &self.driving_side {
            check_driving_side(side, "driving_side")?;
        }
        if !self.route_table_ds_m.is_finite() || self.route_table_ds_m <= 0.0 {
            return Err(Error::new(format!(
                "route_table_ds_m must be positive, got {}",
                py_float(self.route_table_ds_m)
            )));
        }
        Ok(())
    }

    /// The defaults as JSON: what the Python package reads its defaults from.
    pub fn defaults_json() -> Value {
        serde_json::to_value(StlDriverConfig::default()).expect("the config serializes")
    }
}

/// What `driving_side` may be set to: keep left, or keep right.
pub const LEFT: &str = "left";
pub const RIGHT: &str = "right";

/// Refuse a driving side (`side`, the setting at `place`) that is neither
/// [`LEFT`] nor [`RIGHT`].
pub fn check_driving_side(side: &str, place: &str) -> Result<(), Error> {
    if side == LEFT || side == RIGHT {
        return Ok(());
    }
    Err(Error::new(format!(
        "{place} must be 'left' or 'right', got {}",
        py_repr(&Value::String(side.to_string()))
    )))
}

/// `config_from_mapping`: `base` (the defaults if `None`) with the settings
/// `mapping` names changed.
///
/// `mapping` is nested the way the structs are -- `{"cruise_speed_mps": 11.1,
/// "limits": {"max_accel_mps2": 1.0}}`. A key that is no setting, a mapping
/// where a value goes (or the reverse), a value of the wrong kind or one the
/// checks refuse is an error, worded as Python words it.
pub fn config_from_value(
    mapping: &Value,
    base: Option<&StlDriverConfig>,
) -> Result<StlDriverConfig, Error> {
    let default = StlDriverConfig::default();
    let base = base.unwrap_or(&default);
    let current = serde_json::to_value(base).expect("the config serializes");
    let merged = replaced(&current, mapping, "config")?;
    let config: StlDriverConfig =
        serde_json::from_value(merged.clone()).map_err(|e| Error::new(format!("config: {e}")))?;
    // A section's own check names the field, not where it sits in the
    // mapping: prefix the path, as the type errors carry it.
    for (section, check) in config.section_checks() {
        check.map_err(|e| placed(e, &merged[section], &format!("config.{section}")))?;
    }
    config
        .validate_own()
        .map_err(|e| placed(e, &merged, "config"))?;
    Ok(config)
}

/// `error`, from the checks of the struct `fields` serializes, with `place`
/// in front: `config.limits.max_accel_mps2 must be ...` where the message
/// starts with a field's name, else `config.signalling: need ...`.
fn placed(error: Error, fields: &Value, place: &str) -> Error {
    let message = error.message();
    let first = message.split(' ').next().unwrap_or_default();
    if fields.get(first).is_some() {
        Error::new(format!("{place}.{message}"))
    } else {
        Error::new(format!("{place}: {message}"))
    }
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// A float as Python's `str` writes it (`-1.0`, `1e-07`, `inf`, `nan`).
pub(crate) fn py_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let text = format!("{value:?}");
    match text.split_once('e') {
        Some((mantissa, exponent)) => {
            let (sign, digits) = match exponent.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exponent),
            };
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => text,
    }
}

/// A JSON value as Python's `repr` writes the value `json.loads` gives, so
/// that the error messages read as the Python package's.
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => py_float(f),
            _ => n.to_string(),
        },
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn replaced(settings: &Value, mapping: &Value, place: &str) -> Result<Value, Error> {
    let Value::Object(map) = mapping else {
        return Err(Error::new(format!(
            "{place} must be a mapping, got {}",
            kind(mapping)
        )));
    };
    let Value::Object(fields) = settings else {
        unreachable!("only structs are replaced into");
    };
    let mut out = fields.clone();
    for (key, value) in map {
        let Some(current) = fields.get(key) else {
            let mut known: Vec<&String> = fields.keys().collect();
            known.sort();
            let known: Vec<String> = known
                .into_iter()
                .map(|k| py_repr(&Value::String(k.clone())))
                .collect();
            return Err(Error::new(format!(
                "{place}.{key} is no setting; one of [{}]",
                known.join(", ")
            )));
        };
        out.insert(
            key.clone(),
            setting(current, value, &format!("{place}.{key}"))?,
        );
    }
    Ok(Value::Object(out))
}

/// The number a value stands for, where it is one: a JSON number, `"nan"`,
/// `"inf"` or `"-inf"` (`jsonf`), or an integer JSON cannot carry exactly,
/// written `"int:<digits>"` (the Python package writes one outside
/// -2**63 .. 2**64 - 1 so).
enum Numeric {
    Whole(i128),
    Float(f64),
    /// An integer too large even for `i128`, by its digits.
    Huge(String),
}

fn numeric(value: &Value) -> Option<Numeric> {
    match value {
        Value::Number(n) => Some(if let Some(i) = n.as_i64() {
            Numeric::Whole(i128::from(i))
        } else if let Some(u) = n.as_u64() {
            Numeric::Whole(i128::from(u))
        } else {
            Numeric::Float(n.as_f64()?)
        }),
        Value::String(text) => match text.as_str() {
            "nan" => Some(Numeric::Float(f64::NAN)),
            "inf" => Some(Numeric::Float(f64::INFINITY)),
            "-inf" => Some(Numeric::Float(f64::NEG_INFINITY)),
            other => {
                let digits = other.strip_prefix("int:")?;
                let body = digits.strip_prefix('-').unwrap_or(digits);
                if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                Some(match digits.parse::<i128>() {
                    Ok(i) => Numeric::Whole(i),
                    Err(_) => Numeric::Huge(digits.to_string()),
                })
            }
        },
        _ => None,
    }
}

/// A whole-number setting: every count is unsigned, and so is the seed,
/// which takes what torch's seeding took, -2**63 .. 2**64 - 1, a negative one
/// as the unsigned number with its bits (as torch reads it).
fn whole_setting(number: Numeric, value: &Value, place: &str) -> Result<Value, Error> {
    let name = place.rsplit('.').next().unwrap_or(place);
    let whole = match number {
        Numeric::Whole(i) => Ok(i),
        Numeric::Huge(digits) => Err(digits),
        Numeric::Float(f) if !f.is_finite() => {
            return Err(Error::new(format!(
                "{place} must be a finite number, got {}",
                py_float(f)
            )));
        }
        Numeric::Float(f) if f.fract() != 0.0 => {
            return Err(Error::new(format!(
                "{place} must be a whole number, got {}",
                py_repr(value)
            )));
        }
        // Exact: a whole f64 at or beyond 2**64 is still a whole number.
        Numeric::Float(f) if f.abs() < 1e38 => Ok(f as i128),
        Numeric::Float(f) => Err(format!("{f:.0}")),
    };
    let (low, high) = if name == "seed" {
        (-(1_i128 << 63), (1_i128 << 64) - 1)
    } else {
        (0, (1_i128 << 64) - 1)
    };
    match whole {
        Ok(i) if (low..=high).contains(&i) => Ok(if i < 0 {
            Value::from(i as i64 as u64)
        } else {
            Value::from(i as u64)
        }),
        Ok(i) if i < 0 => Err(Error::new(if name == "seed" {
            format!("{place} must be from -2**63 to 2**64 - 1, got {i}")
        } else if name == "n_steps" {
            format!("{place} must be positive, got {i}")
        } else if OptimizerConfig::AT_LEAST_ONE.contains(&name) {
            format!("{place} must be at least 1, got {i}")
        } else {
            format!("{place} must not be negative, got {i}")
        })),
        too_large => {
            let shown = match too_large {
                Ok(i) => i.to_string(),
                Err(digits) => digits,
            };
            Err(Error::new(if name == "seed" {
                format!("{place} must be from -2**63 to 2**64 - 1, got {shown}")
            } else {
                format!("{place} must be at most 2**64 - 1, got {shown}")
            }))
        }
    }
}

/// The settings that take `None` as well as a number.
const OPTIONAL: [&str; 4] = [
    ".optimizer.time_budget_s",
    ".turning.speed_mps",
    ".limits.max_curvature_per_m",
    ".limits.time_headway_s",
];
/// The settings that take `None` as well as a text.
const OPTIONAL_TEXT: [&str; 1] = ["config.driving_side"];

fn setting(current: &Value, value: &Value, place: &str) -> Result<Value, Error> {
    if current.is_object() {
        return replaced(current, value, place);
    }
    if OPTIONAL_TEXT.contains(&place) {
        if !(value.is_null() || value.is_string()) {
            return Err(Error::new(format!(
                "{place} must be str or None, got {}",
                py_repr(value)
            )));
        }
        return Ok(value.clone());
    }
    // The fields that may hold `None` (`OPTIONAL`) are a float or `None`:
    // typed by that, not by what they hold now.
    if value.is_null() && (current.is_null() || OPTIONAL.iter().any(|o| place.ends_with(o))) {
        return Ok(Value::Null);
    }
    // The steering curve, a list of `[km/h, share]` pairs or `None`: its
    // pairs are checked as it is read (`Steering::validate`).
    if place.ends_with(".steering.curve") {
        if value.is_null() || value.is_array() {
            return Ok(value.clone());
        }
        return Err(Error::new(format!(
            "{place} must be a list of [km/h, share] pairs, got {}",
            py_repr(value)
        )));
    }
    let expected = if current.is_null() {
        "float"
    } else {
        kind(current)
    };
    if current.is_boolean() || value.is_boolean() {
        if !(current.is_boolean() && value.is_boolean()) {
            return Err(Error::new(format!(
                "{place} must be {expected}, got {}",
                py_repr(value)
            )));
        }
        return Ok(value.clone());
    }
    if current.is_string() {
        if !value.is_string() {
            return Err(Error::new(format!(
                "{place} must be str, got {}",
                py_repr(value)
            )));
        }
        return Ok(value.clone());
    }
    if current.is_number() || current.is_null() {
        let Some(number) = numeric(value) else {
            return Err(Error::new(format!(
                "{place} must be a number, got {}",
                py_repr(value)
            )));
        };
        if let Value::Number(n) = current {
            if !n.is_f64() {
                return whole_setting(number, value, place);
            }
        }
        // A float setting. One that is not finite travels as text
        // (`jsonf`) and is refused, or not, by the checks.
        return Ok(match number {
            Numeric::Whole(i) => Value::from(i as f64),
            Numeric::Float(f) if f.is_finite() => Value::from(f),
            Numeric::Float(_) => value.clone(),
            Numeric::Huge(digits) => {
                return Err(Error::new(format!(
                    "{place} must be a finite number, got {digits}"
                )));
            }
        });
    }
    Ok(value.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn horizon_rows() {
        let h = Horizon::default();
        assert_eq!(h.index_at(0.5), 4);
        assert_eq!(h.index_at(4.0), 39);
        assert_eq!(h.rows_within(1.2), 12);
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(-2.5), -2.0);
        assert_eq!(round_half_even(2.4), 2.0);
    }

    #[test]
    fn the_paced_progress_target_never_asks_for_more_than_the_target_allows() {
        let config = StlDriverConfig::default();
        let (fraction, duration) = (config.limits.pace_fraction, config.horizon.duration_s());
        // Above the target: the target's own distance, not a slow-down's,
        // which lies over the limit.
        for (target, speed) in [(0.0, 12.0), (2.0, 6.6), (5.0, 10.0), (5.0, 5.0)] {
            let demanded = config.paced_progress_target_m(target, speed);
            assert!((demanded - fraction * target * duration).abs() < 1e-12);
        }
        // Below it, a pull-away at the pace.
        let from_rest = config.paced_progress_target_m(19.44, 0.0);
        let pull_away = 0.5 * config.limits.pace_accel_mps2 * duration * duration;
        assert!((from_rest - fraction * pull_away).abs() < 1e-12);
    }

    #[test]
    fn the_progress_target_never_asks_for_more_than_the_target_allows() {
        let config = StlDriverConfig::default();
        let scale = config.limits.progress_fraction * config.horizon.duration_s();
        for (target, speed) in [(0.0, 12.0), (5.0, 12.0), (5.0, 5.0)] {
            let demanded = config.progress_target_m(target, speed);
            assert!((demanded - scale * target).abs() < 1e-12);
        }
        // Below it, the average of the two speeds.
        assert!((config.progress_target_m(8.0, 2.0) - scale * 5.0).abs() < 1e-12);
    }

    #[test]
    fn a_partial_mapping_changes_only_what_it_names() {
        let config = config_from_value(
            &json!({"cruise_speed_mps": 11, "limits": {"max_accel_mps2": 1.0},
                    "horizon": {"n_steps": 30.0}}),
            None,
        )
        .unwrap();
        assert_eq!(config.cruise_speed_mps, 11.0);
        assert_eq!(config.limits.max_accel_mps2, 1.0);
        assert_eq!(config.limits.max_decel_mps2, 4.0);
        assert_eq!(config.horizon.n_steps, 30);
    }

    #[test]
    fn mistakes_are_refused_as_python_refuses_them() {
        let cases = [
            (json!({"cruise": 1.0}), "config.cruise is no setting"),
            (
                json!({"limits": 1.0}),
                "config.limits must be a mapping, got float",
            ),
            (
                json!({"horizon": {"n_steps": 2.5}}),
                "config.horizon.n_steps must be a whole number",
            ),
            (
                json!({"limits": {"frenet_prediction": 1}}),
                "config.limits.frenet_prediction must be bool",
            ),
            (
                json!({"limits": {"max_jerk_mps3": "x"}}),
                "config.limits.max_jerk_mps3 must be a number",
            ),
            (
                json!({"limits": {"max_jerk_mps3": -1.0}}),
                "max_jerk_mps3 must be positive",
            ),
            (
                json!({"horizon": {"n_steps": 0}}),
                "n_steps must be positive",
            ),
            (json!([1]), "config must be a mapping, got list"),
        ];
        for (mapping, message) in cases {
            let error = config_from_value(&mapping, None).unwrap_err().to_string();
            assert!(error.contains(message), "{error} lacks {message}");
        }
    }

    #[test]
    fn the_time_budget_takes_a_number_where_it_was_none() {
        let config =
            config_from_value(&json!({"optimizer": {"time_budget_s": 0.05}}), None).unwrap();
        assert_eq!(config.optimizer.time_budget_s, Some(0.05));
        // And back to `None`, which its type takes.
        let again = config_from_value(
            &json!({"optimizer": {"time_budget_s": null}}),
            Some(&config),
        )
        .unwrap();
        assert_eq!(again.optimizer.time_budget_s, None);
        let error = config_from_value(&json!({"optimizer": {"time_budget_s": "0.05"}}), None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("config.optimizer.time_budget_s must be a number"),
            "{error}"
        );
    }

    #[test]
    fn the_turn_speed_cap_is_off_unless_set() {
        assert_eq!(StlDriverConfig::default().turning.speed_mps, None);
        let config = config_from_value(&json!({"turning": {"speed_mps": 2.5}}), None).unwrap();
        assert_eq!(config.turning.speed_mps, Some(2.5));
        let again =
            config_from_value(&json!({"turning": {"speed_mps": null}}), Some(&config)).unwrap();
        assert_eq!(again.turning.speed_mps, None);
        let error = config_from_value(&json!({"turning": {"speed_mps": -1.0}}), None)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "config.turning.speed_mps must be positive or None, got -1.0"
        );
    }

    #[test]
    fn no_time_headway_is_asked_for_unless_set() {
        assert_eq!(StlDriverConfig::default().limits.time_headway_s, None);
        let config = config_from_value(&json!({"limits": {"time_headway_s": 2.0}}), None).unwrap();
        assert_eq!(config.limits.time_headway_s, Some(2.0));
        let again =
            config_from_value(&json!({"limits": {"time_headway_s": null}}), Some(&config)).unwrap();
        assert_eq!(again.limits.time_headway_s, None);
        for bad in [0.0, -1.0] {
            let error = config_from_value(&json!({"limits": {"time_headway_s": bad}}), None)
                .unwrap_err()
                .to_string();
            assert!(error.contains("time_headway_s must be positive"), "{error}");
        }
    }

    #[test]
    fn traffic_keeps_right_unless_the_setting_or_the_map_says_left() {
        let default = StlDriverConfig::default();
        assert_eq!(default.driving_side, None);
        // Keeping right, a turn across oncoming traffic is a left turn.
        assert_eq!(default.across_side(None), 1.0);
        assert_eq!(default.across_side(Some("right")), 1.0);
        // The map's side, where the setting says none.
        assert_eq!(default.across_side(Some("left")), -1.0);
        let left = config_from_value(&json!({"driving_side": "left"}), None).unwrap();
        assert_eq!(left.driving_side.as_deref(), Some("left"));
        assert_eq!(left.across_side(None), -1.0);
        // The setting wins over the map.
        let right = config_from_value(&json!({"driving_side": "right"}), Some(&left)).unwrap();
        assert_eq!(right.across_side(Some("left")), 1.0);
        assert_eq!(left.across_side(Some("right")), -1.0);
        let unset = config_from_value(&json!({"driving_side": null}), Some(&left)).unwrap();
        assert_eq!(unset.driving_side, None);
        for (mapping, message) in [
            (
                json!({"driving_side": "up"}),
                "config.driving_side must be 'left' or 'right', got 'up'",
            ),
            (
                json!({"driving_side": 1}),
                "config.driving_side must be str or None, got 1",
            ),
        ] {
            let error = config_from_value(&mapping, None).unwrap_err().to_string();
            assert_eq!(error, message);
        }
        let wrong = StlDriverConfig {
            driving_side: Some("LHT".to_string()),
            ..StlDriverConfig::default()
        };
        assert_eq!(
            wrong.validate().unwrap_err().to_string(),
            "driving_side must be 'left' or 'right', got 'LHT'"
        );
    }

    #[test]
    fn a_float_that_is_not_finite_arrives_as_text_and_is_refused() {
        let cases = [
            (
                json!({"cruise_speed_mps": "nan"}),
                "cruise_speed_mps must be positive, got nan",
            ),
            (
                json!({"cruise_speed_mps": "-inf"}),
                "cruise_speed_mps must be positive, got -inf",
            ),
            (
                json!({"limits": {"gate_magnitude_m": "inf"}}),
                "gate_magnitude_m must be finite, got inf",
            ),
            (
                json!({"horizon": {"n_steps": "inf"}}),
                "config.horizon.n_steps must be a finite number, got inf",
            ),
            (
                json!({"cruise_speed_mps": "fast"}),
                "must be a number, got 'fast'",
            ),
        ];
        for (mapping, message) in cases {
            let error = config_from_value(&mapping, None).unwrap_err().to_string();
            assert!(error.contains(message), "{error} lacks {message}");
        }
        // And a config holding one round-trips through JSON as such.
        let mut config = StlDriverConfig::default();
        config.limits.route_ends_within_m = f64::INFINITY;
        let text = serde_json::to_string(&config).unwrap();
        let back: StlDriverConfig = serde_json::from_str(&text).unwrap();
        assert_eq!(back.limits.route_ends_within_m, f64::INFINITY);
    }

    #[test]
    fn the_pace_accelerations_must_be_positive_and_finite() {
        let defaults = StlDriverConfig::default();
        assert!(defaults.limits.validate().is_ok());
        assert!(defaults.validate().is_ok());
        for name in ["pace_accel_mps2", "pace_decel_mps2"] {
            for (value, shown) in [
                (json!(0.0), "0.0"),
                (json!(-1.5), "-1.5"),
                (json!("nan"), "nan"),
            ] {
                let error = config_from_value(&json!({"limits": {name: value}}), None)
                    .unwrap_err()
                    .to_string();
                let message = format!("{name} must be positive, got {shown}");
                assert!(error.contains(&message), "{error} lacks {message}");
            }
        }
    }

    #[test]
    fn the_optimizer_checks_its_ranges_by_name() {
        let cases = [
            (
                json!({"optimizer": {"n_samples": 0}}),
                "config.optimizer.n_samples must be at least 1, got 0",
            ),
            (
                json!({"optimizer": {"torch_threads": -3}}),
                "config.optimizer.torch_threads must be at least 1, got -3",
            ),
            (
                json!({"optimizer": {"n_refine_steps": -1}}),
                "config.optimizer.n_refine_steps must not be negative, got -1",
            ),
            (
                json!({"optimizer": {"learning_rate": "nan"}}),
                "config.optimizer.learning_rate must be finite and not negative, got nan",
            ),
            (
                json!({"optimizer": {"temperature_end": 0.0}}),
                "config.optimizer.temperature_end must be positive, got 0.0",
            ),
            (
                json!({"optimizer": {"time_budget_s": 0.0}}),
                "config.optimizer.time_budget_s must be positive or None, got 0.0",
            ),
            (
                json!({"optimizer": {"device": 7}}),
                "config.optimizer.device must be str, got 7",
            ),
            (
                json!({"optimizer": {"seed": "int:18446744073709551616"}}),
                "config.optimizer.seed must be from -2**63 to 2**64 - 1",
            ),
            (
                json!({"optimizer": {"seed": "int:-9223372036854775809"}}),
                "config.optimizer.seed must be from -2**63 to 2**64 - 1",
            ),
            (
                json!({"optimizer": {"seed": 1e300}}),
                "config.optimizer.seed must be from -2**63 to 2**64 - 1",
            ),
            (
                json!({"cruise_speed_mps": "int:1".to_string() + &"0".repeat(400)}),
                "config.cruise_speed_mps must be a finite number",
            ),
            (
                json!({"signalling": {"off_deg": 170.0}}),
                "config.signalling: need 0 < off_deg",
            ),
        ];
        for (mapping, message) in cases {
            let error = config_from_value(&mapping, None).unwrap_err().to_string();
            assert!(error.contains(message), "{error} lacks {message}");
        }
        // A negative seed is the unsigned number with its bits, as torch read it.
        let config = config_from_value(&json!({"optimizer": {"seed": -1}}), None).unwrap();
        assert_eq!(config.optimizer.seed, u64::MAX);
        let config = config_from_value(&json!({"optimizer": {"seed": 7.0}}), None).unwrap();
        assert_eq!(config.optimizer.seed, 7);
    }

    #[test]
    fn stopping_distance_at_five() {
        let l = Limits {
            accel_tracking_error_mps2: Some(0.054),
            ..Limits::default()
        };
        let d = l.stopping_distance_m(5.0);
        // Braking at 4.0 - 0.054 m/s², the jerk limit 4.0 * 0.98.
        assert!((d - (25.0 / (2.0 * 3.946) + 5.0 * 3.946 / (2.0 * 3.92))).abs() < 1e-9);
    }
}
