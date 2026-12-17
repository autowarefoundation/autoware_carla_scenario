//! Plan parameters in, STL signal out: `stl_driver/src/stl_driver/rollout.py`
//! without torch. The same six parameters, the same kinematics and the same
//! fourteen columns; no gradient is needed (the search does not descend), so
//! the code is plain arithmetic over the horizon.

use super::config::StlConfig;
use super::route::{RouteTable, P2};

/// Four longitudinal acceleration knots plus two lateral control offsets.
pub const N_PARAMS: usize = 6;
pub type Params = [f64; N_PARAMS];

/// How many points the acceleration profile is pinned at, `t = 0` included.
const N_KNOTS: usize = 5;

/// Column index of each quantity in a signal row (`signals.Col`).
pub mod col {
    pub const SPEED: usize = 0;
    pub const ACCEL: usize = 1;
    pub const JERK: usize = 2;
    pub const LATERAL_OFFSET: usize = 3;
    pub const LATERAL_ACCEL: usize = 4;
    pub const CLEARANCE: usize = 5;
    pub const HEADWAY_SLACK: usize = 6;
    pub const STOP_SLACK: usize = 7;
    pub const LIGHT_GATE: usize = 8;
    pub const ROUTE_SLACK: usize = 9;
    pub const PROGRESS_SLACK: usize = 10;
    pub const SPEED_HEADROOM: usize = 11;
    pub const OBSTRUCTION: usize = 12;
    pub const ROUTE_END_SLACK: usize = 13;
    pub const N_COLUMNS: usize = 14;
}

pub type Row = [f64; col::N_COLUMNS];

/// `[T, D]`: row `k` is the state at `(k + 1) * step_s`.
pub type Signal = Vec<Row>;

/// Squash a distance-like quantity into `(-cap, cap)` (`signals.saturate`).
pub fn saturate(value: f64, cap: f64) -> f64 {
    cap * (value / cap).tanh()
}

/// Everything about the current step that does not depend on the plan
/// (`RolloutInputs`).
#[derive(Clone, Debug)]
pub struct RolloutInputs {
    pub table: RouteTable,
    pub station0_m: f64,
    pub offset0_m: f64,
    pub speed0_mps: f64,
    pub accel0_mps2: f64,
    /// `T x A` predicted actor disc centres, rig frame, row-major by time.
    pub actor_centres: Vec<P2>,
    pub actor_radii: Vec<f64>,
    /// Per disc: counts for `collision_free` but not as an obstruction.
    pub actor_excused: Vec<bool>,
    pub n_actors: usize,
    pub ego_disc_offsets: Vec<f64>,
    pub ego_disc_radius: f64,
    /// `(T,)` station of the vehicle we follow; `+inf` when none.
    pub lead_station_m: Vec<f64>,
    pub lead_speed_mps: Vec<f64>,
    pub stop_station_m: f64,
    pub light_gate: f64,
    pub speed_limit_mps: f64,
    pub progress_target_m: f64,
    /// `+inf` when the route goes on.
    pub route_end_station_m: f64,
}

impl RolloutInputs {
    pub fn n_actor_discs(&self) -> usize {
        self.actor_radii.len()
    }
}

/// Times at which the acceleration profile is pinned.
pub fn knot_times_s(config: &StlConfig) -> [f64; N_KNOTS] {
    let spacing = config.horizon.duration_s() / (N_KNOTS - 1) as f64;
    let mut out = [0.0; N_KNOTS];
    for (i, t) in out.iter_mut().enumerate() {
        *t = i as f64 * spacing;
    }
    out
}

/// The largest acceleration change one knot interval may carry.
pub fn knot_step_limit(config: &StlConfig) -> f64 {
    let spacing = config.horizon.duration_s() / (N_KNOTS - 1) as f64;
    config.limits.plan_jerk_limit() * spacing
}

/// Unconstrained parameters to acceleration knots and lateral offsets.
fn map_params(params: &Params, accel0: f64, config: &StlConfig) -> ([f64; N_KNOTS], [f64; 2]) {
    let l = &config.limits;
    let step = knot_step_limit(config);
    let (lowest, highest) = l.plan_accel_envelope();
    let mut knots = [0.0; N_KNOTS];
    knots[0] = accel0;
    let mut sum = accel0;
    for i in 0..4 {
        sum += step * params[i].tanh();
        knots[i + 1] = sum;
    }
    // The walk is cumulative before the clamp, as upstream's cumsum.
    for k in knots.iter_mut() {
        *k = k.clamp(lowest, highest);
    }
    let offsets = [
        l.lane_half_width_m * params[4].tanh(),
        l.lane_half_width_m * params[5].tanh(),
    ];
    (knots, offsets)
}

fn interpolate_knots(knots: &[f64; N_KNOTS], t: f64, times: &[f64; N_KNOTS]) -> f64 {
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
            return knots[i] + w * (knots[i + 1] - knots[i]);
        }
    }
    0.0
}

/// The integrated plan (`_kinematics`).
#[derive(Clone, Debug, Default)]
pub struct Kinematics {
    pub speed: Vec<f64>,
    pub station: Vec<f64>,
    pub accel: Vec<f64>,
    pub jerk: Vec<f64>,
    pub offset: Vec<f64>,
    pub offset_ss: Vec<f64>,
}

pub fn kinematics(params: &Params, inputs: &RolloutInputs, config: &StlConfig) -> Kinematics {
    let h = config.horizon;
    let dt = h.step_s;
    let n = h.n_steps;
    let (knots, offsets) = map_params(params, inputs.accel0_mps2, config);
    let times = knot_times_s(config);
    let mut k = Kinematics {
        speed: Vec::with_capacity(n),
        station: Vec::with_capacity(n),
        accel: Vec::with_capacity(n),
        jerk: Vec::with_capacity(n),
        offset: Vec::with_capacity(n),
        offset_ss: Vec::with_capacity(n),
    };
    let reference = (8.0f64).max(config.cruise_speed_mps * h.duration_s());
    let mut raw_speed = inputs.speed0_mps;
    let mut station = inputs.station0_m;
    let mut previous_accel = inputs.accel0_mps2;
    let d0 = inputs.offset0_m;
    let curvature_ss = 2.0 * (d0 - 2.0 * offsets[0] + offsets[1]) / (reference * reference);
    for i in 0..n {
        let t = (i + 1) as f64 * dt;
        let commanded = interpolate_knots(&knots, t, &times);
        raw_speed += commanded * dt;
        let speed = raw_speed.max(0.0);
        station += speed * dt;
        let raw_progress = (station - inputs.station0_m) / reference;
        let p = raw_progress.clamp(0.0, 1.0);
        let offset =
            (1.0 - p) * (1.0 - p) * d0 + 2.0 * p * (1.0 - p) * offsets[0] + p * p * offsets[1];
        let inside = raw_progress > 0.0 && raw_progress < 1.0;
        k.speed.push(speed);
        k.station.push(station);
        k.accel.push(commanded);
        k.jerk.push((commanded - previous_accel) / dt);
        k.offset.push(offset);
        k.offset_ss.push(if inside { curvature_ss } else { 0.0 });
        previous_accel = commanded;
    }
    k
}

/// The planned path in the rig frame: positions and headings (`plan_xy`).
pub fn plan_xy(
    params: &Params,
    inputs: &RolloutInputs,
    config: &StlConfig,
) -> (Vec<P2>, Vec<f64>, Kinematics) {
    let k = kinematics(params, inputs, config);
    let mut positions = Vec::with_capacity(k.station.len());
    let mut tangents = Vec::with_capacity(k.station.len());
    for (s, d) in k.station.iter().zip(&k.offset) {
        let (p, t) = inputs.table.frenet_to_xy(*s, *d);
        positions.push(p);
        tangents.push(t);
    }
    let dt = config.horizon.step_s;
    let n = positions.len();
    let mut headings = Vec::with_capacity(n);
    let mut last_moving: Option<f64> = None;
    #[allow(clippy::needless_range_loop)] // indexes neighbours, as numpy.gradient does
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
        let moving = v[0].hypot(v[1]) > 1e-3;
        let heading = if moving {
            let h = v[1].atan2(v[0]);
            last_moving = Some(h);
            h
        } else {
            last_moving.unwrap_or_else(|| tangents[i][1].atan2(tangents[i][0]))
        };
        headings.push(heading);
    }
    (positions, headings, k)
}

/// Turn plan parameters into the signal the rules read (`rollout`).
pub fn rollout(params: &Params, inputs: &RolloutInputs, config: &StlConfig) -> Signal {
    let l = &config.limits;
    let cap = l.saturation_m;
    let k = kinematics(params, inputs, config);
    let n = k.station.len();
    let n_discs = inputs.n_actor_discs();
    let stopping0 = l.stopping_distance(inputs.speed0_mps);
    let gap = l.liveness_stop_gap_m;
    let stop_station = inputs.stop_station_m.min(inputs.route_end_station_m);
    let reachable = (stop_station - inputs.station0_m - stopping0 - gap).max(-gap);
    let demanded = inputs.progress_target_m.min(reachable);
    let route_ends = inputs.route_end_station_m.is_finite();
    let scale = l.speed_headroom_scale_mps;
    let mut signal = Vec::with_capacity(n);
    for t in 0..n {
        let speed = k.speed[t];
        let station = k.station[t];
        let offset = k.offset[t];
        let (point, tangent, curvature) = inputs.table.lookup(station);
        let normal = [-tangent[1], tangent[0]];
        let position = [point[0] + offset * normal[0], point[1] + offset * normal[1]];
        let denominator = (1.0 - curvature * offset).max(0.1);
        let lateral_accel = speed * speed * (curvature / denominator + k.offset_ss[t]);

        // Clearance: the exact minimum over ego and actor disc pairs.
        let (clearance, obstruction) = if n_discs == 0 {
            (cap, cap)
        } else {
            let mut clear = f64::INFINITY;
            let mut obstruct = f64::INFINITY;
            let row = &inputs.actor_centres[t * n_discs..(t + 1) * n_discs];
            for offset_e in &inputs.ego_disc_offsets {
                let e = [
                    position[0] + offset_e * tangent[0],
                    position[1] + offset_e * tangent[1],
                ];
                for (a, centre) in row.iter().enumerate() {
                    // sqrt, not hypot: wasm has sqrt as an instruction, and
                    // libm's hypot is several times slower (no overflow here).
                    let (dx, dy) = (e[0] - centre[0], e[1] - centre[1]);
                    let d = (dx * dx + dy * dy).sqrt()
                        - inputs.ego_disc_radius
                        - inputs.actor_radii[a]
                        - l.collision_margin_m;
                    if d < clear {
                        clear = d;
                    }
                    if !inputs.actor_excused[a] && d < obstruct {
                        obstruct = d;
                    }
                }
            }
            (saturate(clear, cap), saturate(obstruct.min(1e9), cap))
        };

        // Headway (RSS), bumper to bumper.
        let lead = inputs.lead_station_m[t];
        let headway = if !lead.is_finite() {
            cap
        } else {
            let lead_speed = inputs.lead_speed_mps[t].max(0.0);
            let rho = l.rss_response_s;
            let a = l.rss_response_accel_mps2;
            let required = (speed * rho
                + 0.5 * a * rho * rho
                + (speed + rho * a).powi(2) / (2.0 * l.rss_brake_mps2)
                - lead_speed * lead_speed / (2.0 * l.rss_lead_brake_mps2))
                .max(l.standstill_gap_m);
            saturate((lead - station) - l.ego_front_m() - required, cap)
        };

        let stop_slack = saturate(
            (inputs.stop_station_m - station) - l.stopping_distance(speed),
            cap,
        );
        let mut route_slack = saturate(inputs.table.published_length_m - station, cap);
        let progress_slack = saturate((station - inputs.station0_m) - demanded, cap);
        let raw_headroom = inputs.speed_limit_mps - speed;
        let headroom = if raw_headroom > 0.0 {
            scale * (raw_headroom / scale).tanh()
        } else {
            raw_headroom
        };
        let route_end_slack = if route_ends {
            route_slack = cap;
            saturate(
                (inputs.route_end_station_m - station) - l.stopping_distance(speed),
                cap,
            )
        } else {
            cap
        };
        let mut row = [0.0; col::N_COLUMNS];
        row[col::SPEED] = speed;
        row[col::ACCEL] = k.accel[t];
        row[col::JERK] = k.jerk[t];
        row[col::LATERAL_OFFSET] = offset;
        row[col::LATERAL_ACCEL] = lateral_accel;
        row[col::CLEARANCE] = clearance;
        row[col::HEADWAY_SLACK] = headway;
        row[col::STOP_SLACK] = stop_slack;
        row[col::LIGHT_GATE] = inputs.light_gate;
        row[col::ROUTE_SLACK] = route_slack;
        row[col::PROGRESS_SLACK] = progress_slack;
        row[col::SPEED_HEADROOM] = headroom;
        row[col::OBSTRUCTION] = obstruction;
        row[col::ROUTE_END_SLACK] = route_end_slack;
        signal.push(row);
    }
    signal
}
