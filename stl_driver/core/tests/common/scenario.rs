//! Rollout inputs for hand-described situations, as the Python tests'
//! `conftest.py` builds them (`make_inputs`, `stationary_actor`, the
//! routes), so that a ported test can state its scenario in one line.

use stl_driver_core::frenet::RouteTable;
use stl_driver_core::rollout::RolloutInputs;
use stl_driver_core::StlDriverConfig;

/// A straight route ahead in the rig frame, as the runtime would publish.
pub fn straight_route(length_m: f64, spacing_m: f64) -> Vec<[f64; 2]> {
    let n = (length_m / spacing_m).floor() as usize + 1;
    (0..n).map(|i| [i as f64 * spacing_m, 0.0]).collect()
}

/// A constant-radius left turn starting at the rig origin.
pub fn curved_route(radius_m: f64, sweep_rad: f64) -> Vec<[f64; 2]> {
    (0..120)
        .map(|i| {
            let a = sweep_rad * i as f64 / 119.0;
            [radius_m * a.sin(), radius_m * (1.0 - a.cos())]
        })
        .collect()
}

/// A straight run of 12 m, then a left bend of radius 12 m.
pub fn straight_into_a_bend() -> Vec<[f64; 2]> {
    let radius = 12.0;
    let mut route: Vec<[f64; 2]> = (0..12).map(|i| [i as f64, 0.0]).collect();
    route.extend((0..60).map(|i| {
        let a = 1.5 * i as f64 / 59.0;
        [12.0 + radius * a.sin(), radius * (1.0 - a.cos())]
    }));
    route
}

/// A scenario: an empty straight road at a steady 6 m/s unless told
/// otherwise (`make_inputs`).
#[derive(Clone)]
pub struct Scenario {
    pub route: Vec<[f64; 2]>,
    pub speed0_mps: f64,
    pub accel0_mps2: f64,
    pub offset0_m: Option<f64>,
    /// Discs held over the horizon: `(ahead, lateral, radius)`.
    pub actors: Vec<(f64, f64, f64)>,
    pub lead_station_m: f64,
    pub lead_speed_mps: f64,
    pub stop_station_m: f64,
    pub light_active: bool,
    /// A stop line no light governs, still to be stopped at: its stop
    /// station; `+inf` for none.
    pub sign_station_m: f64,
    /// Station to stop at for a crosswalk a pedestrian is at; `+inf` for none.
    pub crosswalk_station_m: f64,
    pub speed_limit_mps: Option<f64>,
    pub published_length_m: Option<f64>,
    pub route_end_station_m: Option<f64>,
}

impl Default for Scenario {
    fn default() -> Self {
        Scenario {
            route: straight_route(300.0, 2.0),
            speed0_mps: 6.0,
            accel0_mps2: 0.0,
            offset0_m: None,
            actors: Vec::new(),
            lead_station_m: f64::INFINITY,
            lead_speed_mps: 0.0,
            stop_station_m: f64::INFINITY,
            light_active: false,
            sign_station_m: f64::INFINITY,
            crosswalk_station_m: f64::INFINITY,
            speed_limit_mps: None,
            published_length_m: None,
            route_end_station_m: None,
        }
    }
}

impl Scenario {
    /// The lead's centre: half a 4.5 m car ahead of its rear.
    pub fn lead_centre_station_m(&self) -> f64 {
        self.lead_station_m + 2.25
    }

    pub fn at(speed0_mps: f64) -> Scenario {
        Scenario {
            speed0_mps,
            ..Scenario::default()
        }
    }

    /// One stationary obstacle, as a single disc of radius 1.4 m.
    pub fn obstacle(mut self, ahead_m: f64) -> Scenario {
        self.actors.push((ahead_m, 0.0, 1.4));
        self
    }

    pub fn inputs(&self, config: &StlDriverConfig) -> RolloutInputs {
        let table = RouteTable::build(
            &self.route,
            config.route_table_ds_m,
            config.route_table_length_m(None),
            0.0,
        )
        .expect("a route");
        let (station0, offset0) = match self.offset0_m {
            None => table.project([0.0, 0.0]),
            Some(offset) => (0.0, offset),
        };
        let n_steps = config.horizon.n_steps;
        let limit = self
            .speed_limit_mps
            .unwrap_or(config.limits.default_speed_limit_mps);
        let gate = config.limits.gate_magnitude_m;
        let target = config.target_speed_mps(limit, None);
        let (ego_offsets, ego_radius) = config.ego_footprint();
        RolloutInputs {
            route_xy: table.xy.clone(),
            route_tangent: table.tangent.clone(),
            route_curvature: table.curvature.clone(),
            route_ds: table.ds,
            published_length_m: self.published_length_m.unwrap_or(table.published_length_m),
            station0_m: station0,
            offset0_m: offset0,
            offset_slope0: None,
            offset_curve0: 0.0,
            speed0_mps: self.speed0_mps,
            accel0_mps2: self.accel0_mps2,
            actor_centres: (0..n_steps)
                .map(|_| self.actors.iter().map(|(x, y, _)| [*x, *y]).collect())
                .collect(),
            actor_radii: self.actors.iter().map(|(_, _, r)| *r).collect(),
            actor_headings: Vec::new(),
            actor_slices: Vec::new(),
            n_actors: self.actors.len() / 2,
            n_forecast_discs: self.actors.len(),
            ego_disc_offsets: ego_offsets,
            ego_disc_radius: ego_radius,
            lead_station_m: vec![self.lead_station_m; n_steps],
            lead_speed_mps: vec![self.lead_speed_mps; n_steps],
            lead_centre_station_m: vec![self.lead_centre_station_m(); n_steps],
            // The hardest the lead may brake: 8 m/s² in every scene here.
            lead_brake_mps2: Some(8.0),
            stop_station_m: self.stop_station_m,
            light_gate: if self.light_active { gate } else { -gate },
            sign_station_m: self.sign_station_m,
            sign_gate: if self.sign_station_m.is_finite() {
                gate
            } else {
                -gate
            },
            crosswalk_station_m: self.crosswalk_station_m,
            crosswalk_gate: if self.crosswalk_station_m.is_finite() {
                gate
            } else {
                -gate
            },
            speed_limit_mps: limit,
            progress_target_m: config.progress_target_m(target, self.speed0_mps),
            actor_role: Vec::new(),
            route_end_station_m: self.route_end_station_m,
            speed_zones: Vec::new(),
            speed_reference_mps: Vec::new(),
            braking_need_mps2: None,
            turning_m: None,
            lane_room_m: Vec::new(),
            crossing_ways: Vec::new(),
        }
    }
}
