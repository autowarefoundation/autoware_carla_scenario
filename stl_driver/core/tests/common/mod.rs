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
            crosswalks: Vec::new(),
            actor_lanes: Vec::new(),
            driving_side: None,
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
