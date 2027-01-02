//! A minimal closed-loop world for the integration tests: a straight road
//! along the local x axis, a light with a stop line, a stop line no light
//! governs, and a lead vehicle.
#![allow(dead_code)]

pub mod comfort;
pub mod scenario;

use stl_driver_core::geometry::Pose;
use stl_driver_core::perception::{Actor, LightObservation, LightState};
use stl_driver_core::road::RoadMap;
use stl_driver_core::stop_sign::{StopLineKind, StopLineObservation};
use stl_driver_core::{Error, StepInput, StepOutput};

pub struct World {
    pub time_us: i64,
    pub x: f64,
    pub speed: f64,
    pub accel: f64,
    pub stop_line_x: f64,
    pub green_at_s: f64,
    pub lead_x: Option<f64>,
    pub lead_speed: f64,
    pub speed_limit: f64,
    /// Where a stop line no light governs crosses the road; `None` for none.
    pub stop_sign_x: Option<f64>,
}

impl World {
    pub fn new() -> World {
        World {
            time_us: 0,
            x: 0.0,
            speed: 5.0,
            accel: 0.0,
            stop_line_x: 40.0,
            green_at_s: 8.0,
            lead_x: Some(60.0),
            lead_speed: 3.0,
            speed_limit: 8.0,
            stop_sign_x: None,
        }
    }

    pub fn time_s(&self) -> f64 {
        self.time_us as f64 * 1e-6
    }

    pub fn red(&self) -> bool {
        self.time_s() < self.green_at_s
    }

    pub fn input(&self) -> StepInput {
        let route: Vec<[f64; 3]> = (0..80).map(|i| [i as f64 * 2.0, 0.0, 0.0]).collect();
        let distance = self.stop_line_x - self.x;
        let traffic_light = Some(LightObservation {
            green_arrows: Default::default(),
            state: if self.red() {
                LightState::Red
            } else {
                LightState::Green
            },
            distance_m: if distance >= 0.0 { distance } else { -1.0 },
        });
        let actors = self
            .lead_x
            .map(|lx| Actor {
                pose: Pose::from_xyz_yaw(lx, 0.0, 0.0, 0.0),
                velocity_mps: [self.lead_speed, 0.0, 0.0],
                size_m: [4.5, 2.0],
                heading_unknown: false,
                pedestrian: false,
                two_wheeler: false,
                static_object: false,
            })
            .into_iter()
            .collect();
        StepInput {
            time_now_us: self.time_us,
            route,
            anchor: Some(Pose::from_xyz_yaw(self.x, 0.0, 0.0, 0.0)),
            speed_mps: self.speed,
            accel_mps2: Some(self.accel),
            actors,
            traffic_light,
            speed_limit_mps: self.speed_limit,
            velocity_limit_mps: None,
            lateral_offset_m: 0.0,
            road_extents: None,
            junction_ahead_m: None,
            junction_exit_m: None,
            junction_turn: None,
            // The route starts at the rig: the line is as far along it as
            // it is ahead, and the map says nothing of one behind.
            stop_lines: self
                .stop_sign_x
                .filter(|sx| *sx >= self.x)
                .map(|sx| StopLineObservation {
                    route_m: sx - self.x,
                    position: [sx, 0.0],
                    kind: StopLineKind::StopSign,
                })
                .into_iter()
                .collect(),
            speed_limits: Vec::new(),
            crosswalks: Vec::new(),
            actor_lanes: Vec::new(),
            driving_side: None,
            actor_range_m: None,
            lane_change_offsets_m: Vec::new(),
            lane_changes_at: Vec::new(),
            lanes_beside: Vec::new(),
            lane_centres_m: Vec::new(),
        }
    }

    /// Drive the first pose of the plan, as a perfect controller would.
    pub fn advance(&mut self, output: &StepOutput) {
        let first = output.trajectory[0];
        let dt = (first.timestamp_us - self.time_us) as f64 * 1e-6;
        // The step's chord is covered at the mean of its speeds (the plan's
        // stations integrate its speed exactly): the speed it ends at is
        // twice the chord's less the one it began at.
        let speed = (2.0 * first.x.hypot(first.y) / dt - self.speed).max(0.0);
        self.accel = (speed - self.speed) / dt;
        self.speed = speed;
        self.x += first.x;
        self.time_us = first.timestamp_us;
        let red = self.red();
        if let Some(lx) = self.lead_x.as_mut() {
            // The lead waits at the light too.
            let stop_at = self.stop_line_x - 2.0;
            let mut next = *lx + self.lead_speed * dt;
            if red && *lx < stop_at && next > stop_at {
                next = stop_at;
            }
            *lx = next;
        }
    }
}

/// A straight road along x in the map's frame, drivable over each of
/// `spans` across it, `(low y, high y)`, and nowhere else, with a barrier
/// (a road border, say) along it at each y of `barriers`; how often it was
/// asked where the road is.
pub struct Strips {
    pub spans: Vec<(f64, f64)>,
    pub barriers: Vec<f64>,
    pub asked: usize,
}

impl Strips {
    pub fn new(spans: &[(f64, f64)]) -> Strips {
        Strips {
            spans: spans.to_vec(),
            barriers: Vec::new(),
            asked: 0,
        }
    }

    pub fn with_barriers(spans: &[(f64, f64)], barriers: &[f64]) -> Strips {
        Strips {
            barriers: barriers.to_vec(),
            ..Strips::new(spans)
        }
    }
}

impl RoadMap for Strips {
    fn drivable_extent(
        &mut self,
        points: &[[f64; 2]],
        headings: &[f64],
        reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        self.asked += 1;
        Ok(points
            .iter()
            .zip(headings)
            .map(|(p, h)| {
                let across = h.cos();
                self.spans
                    .iter()
                    .find(|(lo, hi)| *lo <= p[1] && p[1] <= *hi)
                    .map_or((0.0, 0.0), |(lo, hi)| {
                        (
                            ((hi - p[1]) / across).min(reach_m),
                            ((p[1] - lo) / across).min(reach_m),
                        )
                    })
            })
            .unzip())
    }

    fn can_bridge(&self) -> bool {
        true
    }

    fn barriers_across(&mut self, from: &[[f64; 2]], to: &[[f64; 2]]) -> Result<Vec<bool>, Error> {
        Ok(from
            .iter()
            .zip(to)
            .map(|(a, b)| {
                let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
                self.barriers.iter().any(|y| lo <= *y && *y <= hi)
            })
            .collect())
    }
}

/// A made-up ego's steering: 35 deg of lock on a 2.8 m wheelbase, CARLA's
/// default steering curve (`(0, 1), (20, 0.9), (60, 0.8), (120, 0.7)` in
/// km/h, as mini-carla's public blueprints give the default one) and
/// mini-carla's steering input rates (`STEERING_RATE`, typesafe_carla
/// `1.7.0-20261221` `simulator/src/world.rs:128`).
pub fn made_up_steering() -> stl_driver_core::steering::Steering {
    stl_driver_core::steering::Steering {
        lock_rad: Some(35f64.to_radians()),
        wheelbase_m: Some(2.8),
        curve: Some(vec![[0.0, 1.0], [20.0, 0.9], [60.0, 0.8], [120.0, 0.7]]),
        input_rate_rise_per_s: Some(2.5),
        input_rate_fall_per_s: Some(5.0),
    }
}

/// The default config driving the made-up ego ([`made_up_steering`]) to a
/// made-up specification that lets it turn no tighter than a 4 m radius --
/// what its wheels allow at rest.
pub fn ego_config() -> stl_driver_core::config::StlDriverConfig {
    let mut config = stl_driver_core::config::StlDriverConfig {
        steering: made_up_steering(),
        ..Default::default()
    };
    config.limits.max_curvature_per_m = Some(0.25);
    measured_errors(&mut config.limits);
    config
}

/// The made-up ego's tracking errors and lag, measured for each vehicle,
/// and a session's timing (none has a default): made up, at what the tests were written against.
#[allow(dead_code)]
pub fn measured_errors(limits: &mut stl_driver_core::config::Limits) {
    limits.ego_tracking_error_m = Some(MADE_UP_TRACKING_ERROR_M);
    limits.accel_tracking_error_mps2 = Some(MADE_UP_ACCEL_TRACKING_ERROR_MPS2);
    // A session's timing and a made-up lag: a 0.15 s response.
    limits.replan_period_s = Some(MADE_UP_REPLAN_PERIOD_S);
    limits.tick_s = Some(MADE_UP_TICK_S);
    limits.actuation_lag_s = Some(MADE_UP_ACTUATION_LAG_S);
}

/// A made-up session's replan period and tick, s ([`measured_errors`]).
pub const MADE_UP_REPLAN_PERIOD_S: f64 = 0.1;
pub const MADE_UP_TICK_S: f64 = 0.05;
/// The made-up ego's actuation lag, s ([`measured_errors`]).
pub const MADE_UP_ACTUATION_LAG_S: f64 = 0.0;

/// The made-up ego's tracking error, m ([`ego_config`]).
pub const MADE_UP_TRACKING_ERROR_M: f64 = 0.942;

/// The made-up ego's acceleration tracking error, m/s² ([`ego_config`]).
pub const MADE_UP_ACCEL_TRACKING_ERROR_MPS2: f64 = 0.054;
