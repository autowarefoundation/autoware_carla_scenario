//! The policy step (`stl_driver/src/stl_driver/policy.py`, `EgoPolicy.drive`):
//! anchor the plan at the measured state, read the light and the traffic,
//! search, and fall back to the emergency stop when a hard rule is about to
//! break and braking can help.
//!
//! The world here is right-handed (x east, y north, yaw counter-clockwise);
//! the rig frame has its origin at the rear axle, x forward and y left.

use super::config::StlConfig;
use super::fallback::{emergency_brake_plan, hold_plan};
use super::optimizer::RobustnessOptimizer;
use super::perception::{
    forecast_actors, read_traffic_light, standing_aside, ActorObs, TrafficLight,
};
use super::rollout::{plan_xy, Params, RolloutInputs};
use super::route::{distance_behind_start, RouteTable, P2};

/// A road user in the world frame.
#[derive(Clone, Debug)]
pub struct WorldActor {
    pub centre: P2,
    pub velocity: P2,
    pub yaw: f64,
    pub length: f64,
    pub width: f64,
}

/// What the policy is told each step.
#[derive(Clone, Debug)]
pub struct DriveInput {
    pub time_s: f64,
    /// The rear axle, world frame.
    pub position: P2,
    pub yaw: f64,
    pub speed_mps: f64,
    pub accel_mps2: f64,
    /// The route ahead, world frame, from about the ego onwards.
    pub route: Vec<P2>,
    /// Distance from the rear axle to the stop line of a red or amber light
    /// governing us, and where that line is (world frame).
    pub light: Option<(f64, P2)>,
    pub actors: Vec<WorldActor>,
    /// The posted limit; 0 when unknown.
    pub speed_limit_mps: f64,
    /// The velocity limit the scenario set for the ego.
    pub velocity_limit_mps: Option<f64>,
}

/// The plan to drive, world frame.
#[derive(Clone, Debug, Default)]
pub struct DriveOutput {
    /// Row `k` is the plan at `(k + 1) * step_s`.
    pub positions: Vec<P2>,
    pub speeds: Vec<f64>,
    pub emergency: bool,
    pub no_route: bool,
    pub per_rule: Vec<(&'static str, f64)>,
    pub robustness: f64,
    pub worst_rule: Option<&'static str>,
    pub imminent_rule: Option<&'static str>,
    pub n_evaluations: usize,
}

/// What one rollout carries from one step to the next (`_RolloutMemory`).
#[derive(Clone, Debug, Default)]
struct Memory {
    warm_start: Option<Params>,
    anchor_accel_mps2: Option<f64>,
    anchor_time_s: Option<f64>,
    light: Option<TrafficLight>,
}

pub struct StlDriver {
    pub config: StlConfig,
    optimizer: RobustnessOptimizer,
    memory: Memory,
}

struct Frame {
    origin: P2,
    cos: f64,
    sin: f64,
}

impl Frame {
    fn to_rig(&self, p: P2) -> P2 {
        let d = [p[0] - self.origin[0], p[1] - self.origin[1]];
        [
            self.cos * d[0] + self.sin * d[1],
            -self.sin * d[0] + self.cos * d[1],
        ]
    }
    fn vec_to_rig(&self, v: P2) -> P2 {
        [
            self.cos * v[0] + self.sin * v[1],
            -self.sin * v[0] + self.cos * v[1],
        ]
    }
    fn to_world(&self, p: P2) -> P2 {
        [
            self.origin[0] + self.cos * p[0] - self.sin * p[1],
            self.origin[1] + self.sin * p[0] + self.cos * p[1],
        ]
    }
}

impl StlDriver {
    pub fn new(config: StlConfig) -> StlDriver {
        StlDriver {
            optimizer: RobustnessOptimizer::new(&config),
            config,
            memory: Memory::default(),
        }
    }

    pub fn reset(&mut self) {
        self.memory = Memory::default();
    }

    /// The measured acceleration, held to what the plan bounds allow and to
    /// what the jerk limit lets it have changed by (`_plausible_acceleration`).
    fn plausible_acceleration(&mut self, measured: f64, time_s: f64) -> f64 {
        if !measured.is_finite() {
            return 0.0;
        }
        let l = &self.config.limits;
        let (lowest, highest) = l.plan_accel_envelope();
        let mut plausible = measured.clamp(lowest, highest);
        if let Some(previous) = self.memory.anchor_accel_mps2 {
            let interval = self
                .memory
                .anchor_time_s
                .map(|t| (time_s - t).max(0.0))
                .unwrap_or(self.config.horizon.step_s);
            let step = l.plan_jerk_limit() * interval;
            plausible = plausible.clamp(previous - step, previous + step);
        }
        self.memory.anchor_accel_mps2 = Some(plausible);
        self.memory.anchor_time_s = Some(time_s);
        plausible
    }

    pub fn drive(&mut self, input: &DriveInput) -> DriveOutput {
        let frame = Frame {
            origin: input.position,
            cos: input.yaw.cos(),
            sin: input.yaw.sin(),
        };
        let accel = self.plausible_acceleration(input.accel_mps2, input.time_s);
        let config = self.config.clone();
        let route: Vec<P2> = input.route.iter().map(|p| frame.to_rig(*p)).collect();
        let table = RouteTable::build(
            &route,
            config.route_table_ds_m,
            config.route_table_length_m(input.velocity_limit_mps),
            distance_behind_start(&route, [0.0, 0.0]),
        );
        let Ok(table) = table else {
            let (positions, speeds) = hold_plan(input.speed_mps, &config);
            return DriveOutput {
                positions: positions.into_iter().map(|p| frame.to_world(p)).collect(),
                speeds,
                no_route: true,
                ..Default::default()
            };
        };
        let (station0, offset0) = table.project([0.0, 0.0]);

        let light = read_traffic_light(
            input.light.map(|l| l.0),
            input.light.map(|l| l.1),
            station0,
            &config,
            input.speed_mps,
            accel,
            self.memory.light.as_ref(),
        );
        self.memory.light = Some(light.clone());

        let actors: Vec<ActorObs> = input
            .actors
            .iter()
            .map(|a| ActorObs {
                centre: frame.to_rig(a.centre),
                velocity: frame.vec_to_rig(a.velocity),
                yaw: a.yaw - input.yaw,
                length: a.length,
                width: a.width,
            })
            .collect();
        let forecast =
            forecast_actors(&actors, &table, station0, &config, input.velocity_limit_mps);
        let excused = standing_aside(&forecast, &table, station0, &config);
        let target_speed = config.target_speed_mps(input.speed_limit_mps, input.velocity_limit_mps);
        let route_end = if config.limits.route_ends_within_m > 0.0
            && table.published_length_m - station0 < config.limits.route_ends_within_m
        {
            table.published_length_m
        } else {
            f64::INFINITY
        };
        let (ego_offsets, ego_radius) = config.ego_footprint();
        let gate = config.limits.gate_magnitude_m;
        let inputs = RolloutInputs {
            station0_m: station0,
            offset0_m: offset0,
            speed0_mps: input.speed_mps.max(0.0),
            accel0_mps2: accel,
            actor_centres: forecast.centres.clone(),
            actor_radii: forecast.radii.clone(),
            actor_excused: excused,
            n_actors: forecast.n_actors,
            ego_disc_offsets: ego_offsets,
            ego_disc_radius: ego_radius,
            lead_station_m: forecast.lead_station_m.clone(),
            lead_speed_mps: forecast.lead_speed_mps.clone(),
            stop_station_m: light.stop_station_m,
            light_gate: if light.active { gate } else { -gate },
            speed_limit_mps: target_speed,
            progress_target_m: match input.velocity_limit_mps {
                None => config.progress_target_m(target_speed, input.speed_mps),
                Some(_) => config.paced_progress_target_m(target_speed, input.speed_mps),
            },
            route_end_station_m: route_end,
            table,
        };
        let solution = self.optimizer.solve(&inputs, self.memory.warm_start);
        let mut out = DriveOutput {
            per_rule: solution.per_rule.clone(),
            robustness: solution.robustness,
            worst_rule: solution.worst_rule,
            imminent_rule: solution.imminent_rule,
            n_evaluations: solution.n_evaluations,
            ..Default::default()
        };
        if solution.needs_fallback {
            self.memory.warm_start = None;
            let (positions, speeds) =
                emergency_brake_plan(input.speed_mps, &config, &inputs.table, station0, offset0);
            out.positions = positions.into_iter().map(|p| frame.to_world(p)).collect();
            out.speeds = speeds;
            out.emergency = true;
            return out;
        }
        self.memory.warm_start = Some(solution.params);
        let (positions, _, kinematics) = plan_xy(&solution.params, &inputs, &config);
        out.positions = positions.into_iter().map(|p| frame.to_world(p)).collect();
        out.speeds = kinematics.speed;
        out
    }
}
