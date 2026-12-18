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
use crate::perception::PADDING_DISTANCE_M;
use crate::real::Real;
use crate::signals::{col, saturate, Signal};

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
    pub speed0_mps: f64,
    pub accel0_mps2: f64,
    // -- environment --------------------------------------------------------
    /// `(T, A, 2)` predicted actor disc centres, rig frame; `A` may be 0.
    pub actor_centres: Vec<Vec<P2>>,
    /// `(A,)` disc radii.
    pub actor_radii: Vec<f64>,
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
    /// Station of the stop line when a light governs us; `+inf` when none.
    #[serde(with = "jsonf::num")]
    pub stop_station_m: f64,
    /// `+gate` when a red or amber light applies, `-gate` otherwise.
    pub light_gate: f64,
    /// The speed to hold ourselves to (`StlDriverConfig::target_speed_mps`).
    pub speed_limit_mps: f64,
    /// Distance `makes_progress` asks the plan to cover.
    pub progress_target_m: f64,
    /// `(A,)` 1 for a disc that counts for `collision_free` but not as an
    /// obstruction (above 0.5 counts); `None` for none.
    #[serde(default)]
    pub actor_excused: Option<Vec<f64>>,
    /// Station of the end of a route that ends; `+inf` when it goes on, and
    /// `None` reads as `+inf`.
    #[serde(default, with = "jsonf::opt")]
    pub route_end_station_m: Option<f64>,
    /// Stretches of the route with a lower limit than `speed_limit_mps`
    /// (a turn through a junction, `turning.speed_mps`); usually none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speed_zones: Vec<SpeedZone>,
    /// `(A,)` 1 for a disc of a road user coming up from behind -- not past
    /// the ego's front now -- (above 0.5 counts); `None` for none. Such a
    /// road user answers for its own gap to the ego: it counts for
    /// `collision_free` only once it is clear ahead of the ego's front, or
    /// where the ego moves across into its path -- sideways towards it, or
    /// through a [`SpeedZone::crossing`] zone, where the ego yields to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_following: Option<Vec<f64>>,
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
        let mut limit = R::cst(self.speed_limit_mps);
        for zone in &self.speed_zones {
            // Checked in f64 first: the zone's curve is only built where it
            // binds.
            if zone.limit_m(station.v(), tolerance_mps) < limit.v() {
                limit = zone.limit(station, tolerance_mps);
            }
        }
        limit
    }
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
    /// Whether the ego crosses the paths of road users beside it in the
    /// zone (a turn through a junction): there it yields to those coming up
    /// from behind ([`RolloutInputs::actor_following`]).
    #[serde(default)]
    pub crossing: bool,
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

    /// Whether `station` lies in the zone proper, its approach excluded.
    pub fn contains(&self, station: f64) -> bool {
        (self.from_m..=self.to_m).contains(&station)
    }
}

/// Times at which the acceleration profile is pinned, spread over the
/// horizon; the first is the measured acceleration, not a parameter.
pub fn knot_times_s(horizon: &Horizon) -> [f64; N_KNOTS] {
    let spacing = horizon.duration_s() / (N_KNOTS - 1) as f64;
    let mut out = [0.0; N_KNOTS];
    for (i, t) in out.iter_mut().enumerate() {
        *t = i as f64 * spacing;
    }
    out
}

/// The largest acceleration change one knot interval may carry: bounding the
/// change bounds the jerk of the piecewise-linear profile by construction.
pub fn knot_step_limit(limits: &Limits, horizon: &Horizon) -> f64 {
    let spacing = horizon.duration_s() / (N_KNOTS - 1) as f64;
    limits.plan_jerk_limit() * spacing
}

/// Unconstrained parameters to physical acceleration knots and lateral
/// offsets (`_map_params`): jerk-bounded changes from the measured
/// acceleration, walked and then clamped just inside the envelope.
fn map_params<R: Real>(
    params: &[R; N_PARAMS],
    accel0: f64,
    config: &StlDriverConfig,
) -> ([R; N_KNOTS], [R; 2]) {
    let limits = &config.limits;
    let step = knot_step_limit(limits, &config.horizon);
    let (lowest, highest) = limits.plan_accel_envelope();
    let mut knots = [R::cst(accel0); N_KNOTS];
    let mut sum = R::cst(accel0);
    for i in 0..4 {
        sum += params[i].tanh() * step;
        knots[i + 1] = sum;
    }
    for k in knots.iter_mut() {
        *k = k.clamp(lowest, highest);
    }
    let offsets = [
        params[4].tanh() * limits.lane_half_width_m,
        params[5].tanh() * limits.lane_half_width_m,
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
    pub offset_ss: Vec<R>,
}

pub fn kinematics<R: Real>(
    params: &[R; N_PARAMS],
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
) -> Kinematics<R> {
    let horizon = &config.horizon;
    let dt = horizon.step_s;
    let n = horizon.n_steps;
    let (knots, offsets) = map_params(params, inputs.accel0_mps2, config);
    let times = knot_times_s(horizon);
    let reference = 8.0f64.max(config.cruise_speed_mps * horizon.duration_s());
    let d0 = inputs.offset0_m;
    let bend = (offsets[1] - offsets[0] * 2.0 + d0) * 2.0 / (reference * reference);
    let mut k = Kinematics {
        raw_speed: Vec::with_capacity(n),
        speed: Vec::with_capacity(n),
        station: Vec::with_capacity(n),
        accel: Vec::with_capacity(n),
        jerk: Vec::with_capacity(n),
        offset: Vec::with_capacity(n),
        offset_ss: Vec::with_capacity(n),
    };
    let mut accel_sum = R::cst(0.0);
    let mut speed_sum = R::cst(0.0);
    let mut previous = R::cst(inputs.accel0_mps2);
    for i in 0..n {
        let t = (i + 1) as f64 * dt;
        let commanded = interpolate_knots(&knots, t, &times);
        accel_sum += commanded;
        // Floored at zero by a clamp, not a softplus: a softplus reports a
        // stopped car as creeping, and the phantom acceleration that implies
        // puts `comfort` out of reach of any plan pulling away from rest.
        let raw_speed = accel_sum * dt + inputs.speed0_mps;
        let speed = raw_speed.clamp_min(0.0);
        speed_sum += speed;
        let station = speed_sum * dt + inputs.station0_m;
        // Lateral offset as a function of distance travelled, so braking
        // does not also swerve: a quadratic Bezier from the measured offset.
        let raw_progress = (station - inputs.station0_m) / reference;
        let p = raw_progress.clamp(0.0, 1.0);
        let q = -p + 1.0;
        let offset = q * q * d0 + p * q * offsets[0] * 2.0 + p * p * offsets[1];
        let inside = raw_progress.v() > 0.0 && raw_progress.v() < 1.0;
        k.raw_speed.push(raw_speed);
        k.speed.push(speed);
        k.station.push(station);
        // Acceleration and jerk as commanded, not differenced from the
        // floored speed, whose kink at rest is no jerk anyone feels.
        k.accel.push(commanded);
        k.jerk.push((commanded - previous) / dt);
        k.offset.push(offset);
        k.offset_ss.push(if inside { bend } else { R::cst(0.0) });
        previous = commanded;
    }
    k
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
/// shared with [`rollout`] so what the rules judge and what the vehicle is
/// asked to drive cannot drift apart.
pub fn plan_xy(
    params: &Params,
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
) -> (Vec<P2>, Vec<f64>) {
    let state = kinematics(params, inputs, config);
    let mut positions = Vec::with_capacity(state.station.len());
    let mut tangents = Vec::with_capacity(state.station.len());
    for (s, d) in state.station.iter().zip(&state.offset) {
        let (p, t, _) = lookup_centreline(*s, inputs);
        positions.push([p[0] - d * t[1], p[1] + d * t[0]]);
        tangents.push(t);
    }
    let dt = config.horizon.step_s;
    let n = positions.len();
    let mut headings = Vec::with_capacity(n);
    let mut carried: Option<f64> = None;
    for i in 0..n {
        // Central differences, one-sided at the ends.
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
        // At rest, keep the heading of the last step that moved; before any
        // has, the route's tangent at the station.
        let heading = if (v[0] * v[0] + v[1] * v[1]).sqrt() > REST_SPEED_MPS {
            let h = v[1].atan2(v[0]);
            carried = Some(h);
            h
        } else {
            carried.unwrap_or_else(|| tangents[i][1].atan2(tangents[i][0]))
        };
        headings.push(heading);
    }
    (positions, headings)
}

/// Turn plan parameters into the `[T, D]` signal the rules read (`rollout`).
pub fn rollout<R: Real>(
    params: &[R; N_PARAMS],
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
) -> Signal<R> {
    let limits = &config.limits;
    let cap = limits.saturation_m;
    let state = kinematics(params, inputs, config);
    let n = state.station.len();

    let stopping = limits.stopping_distance(inputs.speed0_mps);
    let gap = limits.liveness_stop_gap_m;
    let route_end = inputs.route_end_station_m;
    let stop_station = match route_end {
        Some(end) => inputs.stop_station_m.min(end),
        None => inputs.stop_station_m,
    };
    // The lesser of free-flow progress and what the stop line (or the end of
    // a route that ends) leaves room for, less the room the stop takes and
    // the gap a stopped vehicle may leave; floored a little below zero.
    let reachable = (stop_station - inputs.station0_m - stopping - gap).max(-gap);
    let demanded = inputs.progress_target_m.min(reachable);
    let scale = limits.speed_headroom_scale_mps;
    let excused: Option<Vec<bool>> = inputs
        .actor_excused
        .as_ref()
        .map(|e| e.iter().map(|x| *x > 0.5).collect());
    let mut followers = Followers::new(inputs, config);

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
        let denominator = (-(curvature * offset) + 1.0).clamp_min(0.1);
        let lateral_accel = speed * speed * (curvature / denominator + state.offset_ss[t]);

        let ignored = Followers::ignored(
            &mut followers,
            t,
            station.v(),
            offset.v(),
            position,
            tangent,
            inputs,
        );
        let (clearance, obstruction) = clearance(
            position,
            tangent,
            t,
            inputs,
            excused.as_deref(),
            ignored.as_deref(),
            limits,
        );
        let headway = headway_slack(station, speed, t, inputs, limits);
        let stop_slack = saturate(
            -station + inputs.stop_station_m - limits.stopping_distance(speed),
            cap,
        );
        let mut route_slack = saturate(-station + inputs.published_length_m, cap);
        let progress_slack = saturate(station - inputs.station0_m - demanded, cap);
        // Capped above only: further under the limit than the tolerance is
        // not more legal; below zero it reads its true magnitude.
        let raw_headroom = -speed + inputs.limit_at(station, limits.speed_tolerance_mps);
        let speed_headroom = if raw_headroom.v() > 0.0 {
            (raw_headroom / scale).tanh() * scale
        } else {
            raw_headroom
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
            offset,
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
        ];
        data.extend_from_slice(&row);
    }
    Signal::new(col::N_COLUMNS, data)
}

/// Which discs of road users coming up from behind
/// ([`RolloutInputs::actor_following`]) the plan does not answer for yet,
/// row by row. A disc counts from the row where it is clear ahead of the
/// ego's front on; and on any row where the ego has moved sideways towards
/// it, or is in a crossing zone with it beside the ego's path -- its centre
/// out past the ego's side when first seen -- rather than behind the ego,
/// where it follows the ego through.
struct Followers {
    following: Vec<bool>,
    passed: Vec<bool>,
    /// Which side of the ego each disc was first seen on: +1 left, -1
    /// right, 0 not yet.
    side: Vec<f64>,
    /// Whether it was beside the ego's path then.
    beside: Vec<bool>,
    /// How far ahead of the rear axle, along the route, a disc's near edge
    /// is clear ahead of the ego: no ego disc can reach it from there.
    clear_ahead_m: f64,
    half_width_m: f64,
    offset0_m: f64,
    /// How far sideways the ego may move towards such a disc before it is
    /// moving into its path.
    sideways_m: f64,
}

impl Followers {
    fn new(inputs: &RolloutInputs, config: &StlDriverConfig) -> Option<Followers> {
        let following: Vec<bool> = inputs
            .actor_following
            .as_ref()?
            .iter()
            .map(|x| *x > 0.5)
            .collect();
        if !following.iter().any(|f| *f) {
            return None;
        }
        let front_disc = inputs
            .ego_disc_offsets
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        let limits = &config.limits;
        Some(Followers {
            passed: vec![false; following.len()],
            side: vec![0.0; following.len()],
            beside: vec![false; following.len()],
            following,
            clear_ahead_m: front_disc + inputs.ego_disc_radius + limits.collision_margin_m,
            half_width_m: 0.5 * limits.ego_width_m,
            offset0_m: inputs.offset0_m,
            sideways_m: 0.5 * limits.lane_half_width_m,
        })
    }

    /// `(A,)` true for the discs row `t` leaves out; `None` for none.
    fn ignored<R: Real>(
        this: &mut Option<Followers>,
        t: usize,
        station: f64,
        offset: f64,
        position: [R; 2],
        tangent: [R; 2],
        inputs: &RolloutInputs,
    ) -> Option<Vec<bool>> {
        let f = this.as_mut()?;
        let crossing = inputs
            .speed_zones
            .iter()
            .any(|z| z.crossing && z.contains(station));
        let (p, tg) = (
            [position[0].v(), position[1].v()],
            [tangent[0].v(), tangent[1].v()],
        );
        let moved = offset - f.offset0_m;
        let centres = &inputs.actor_centres[t];
        let mut out = vec![false; f.following.len()];
        for k in 0..f.following.len() {
            // Out of the forecast on this row (behind the ego) counts: it is
            // out of reach.
            if !f.following[k] || f.passed[k] || centres[k] == [PADDING_DISTANCE_M; 2] {
                continue;
            }
            let (dx, dy) = (centres[k][0] - p[0], centres[k][1] - p[1]);
            let across = tg[0] * dy - tg[1] * dx;
            if f.side[k] == 0.0 {
                f.side[k] = if across >= 0.0 { 1.0 } else { -1.0 };
                f.beside[k] = across.abs() >= f.half_width_m;
            }
            if dx * tg[0] + dy * tg[1] - inputs.actor_radii[k] >= f.clear_ahead_m {
                f.passed[k] = true;
                continue;
            }
            out[k] = !(crossing && f.beside[k]) && moved * f.side[k] <= f.sideways_m;
        }
        Some(out)
    }
}

/// Distance from the ego footprint to the nearest predicted actor, and to
/// the nearest that can obstruct us (`_clearance`): the exact minimum over
/// every pair of discs, whose gradient reaches only the pair attaining it.
/// The pairs are compared by value, and only that pair is carried at `R`.
/// Discs `ignored` marks count for neither.
fn clearance<R: Real>(
    position: [R; 2],
    tangent: [R; 2],
    t: usize,
    inputs: &RolloutInputs,
    excused: Option<&[bool]>,
    ignored: Option<&[bool]>,
    limits: &Limits,
) -> (R, R) {
    let cap = limits.saturation_m;
    if inputs.actor_radii.is_empty() {
        return (R::cst(cap), R::cst(cap));
    }
    let centres = &inputs.actor_centres[t];
    let p = [position[0].v(), position[1].v()];
    let tg = [tangent[0].v(), tangent[1].v()];
    let fixed = inputs.ego_disc_radius + limits.collision_margin_m;
    // (value, ego disc, actor disc, whether the value stands in for a disc
    // left out)
    let mut clear = (f64::INFINITY, 0usize, 0usize, false);
    let mut obstruct = (f64::INFINITY, 0usize, 0usize, false);
    for (e, o) in inputs.ego_disc_offsets.iter().enumerate() {
        let ego = [p[0] + o * tg[0], p[1] + o * tg[1]];
        for (a, c) in centres.iter().enumerate() {
            let left_out = ignored.is_some_and(|x| x[a]);
            let g = if left_out {
                cap
            } else {
                let (dx, dy) = (ego[0] - c[0], ego[1] - c[1]);
                (dx * dx + dy * dy).sqrt() - fixed - inputs.actor_radii[a]
            };
            if g < clear.0 {
                clear = (g, e, a, left_out);
            }
            let excuse = left_out || excused.is_some_and(|x| x[a]);
            let value = if excuse { cap } else { g };
            if value < obstruct.0 {
                obstruct = (value, e, a, excuse);
            }
        }
    }
    let pair = |(_, e, a, left_out): (f64, usize, usize, bool)| -> R {
        if left_out {
            return R::cst(cap);
        }
        let o = inputs.ego_disc_offsets[e];
        let c = inputs.actor_centres[t][a];
        let dx = position[0] + tangent[0] * o - c[0];
        let dy = position[1] + tangent[1] * o - c[1];
        hypot_r(dx, dy) - inputs.ego_disc_radius - inputs.actor_radii[a] - limits.collision_margin_m
    };
    let clearance = saturate(pair(clear), cap);
    if excused.is_none() && ignored.is_none() {
        return (clearance, clearance);
    }
    let obstruction = saturate(pair(obstruct), cap);
    (clearance, obstruction)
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
    let rho = limits.rss_response_s;
    let accel = limits.rss_response_accel_mps2;
    let brake = limits.rss_brake_mps2;
    let lead_brake = limits.rss_lead_brake_mps2;
    let reaction = speed * rho + 0.5 * accel * rho * rho;
    let ours = (speed + rho * accel).square() / (2.0 * brake);
    let required = (reaction + ours - lead_speed * lead_speed / (2.0 * lead_brake))
        .clamp_min(limits.standstill_gap_m);
    let gap = -station + lead - limits.ego_front_m();
    saturate(gap - required, cap)
}
