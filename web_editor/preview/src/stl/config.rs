//! Every tunable in one place: `stl_driver/src/stl_driver/config.py`, with
//! the same names and the same defaults.

/// The planning grid (`Horizon`).
#[derive(Clone, Copy, Debug)]
pub struct Horizon {
    pub n_steps: usize,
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

impl Horizon {
    pub fn duration_s(&self) -> f64 {
        self.n_steps as f64 * self.step_s
    }

    /// The signal row sampled at `seconds` from now: row `k` is the state at
    /// `(k + 1) * step_s`.
    pub fn index_at(&self, seconds: f64) -> usize {
        let row = (seconds / self.step_s).round() as i64 - 1;
        row.clamp(0, self.n_steps as i64 - 1) as usize
    }

    /// How many rows fall within the first `seconds`.
    pub fn rows_within(&self, seconds: f64) -> usize {
        ((seconds / self.step_s).round() as i64).clamp(0, self.n_steps as i64) as usize
    }
}

/// The physical and legal envelope the rules assert (`Limits`).
#[derive(Clone, Debug)]
pub struct Limits {
    pub speed_tolerance_mps: f64,
    pub default_speed_limit_mps: f64,
    pub speed_headroom_scale_mps: f64,
    pub stop_line_margin_m: f64,
    pub route_ends_within_m: f64,
    pub collision_margin_m: f64,
    pub rss_response_s: f64,
    pub rss_response_accel_mps2: f64,
    pub rss_brake_mps2: f64,
    pub rss_lead_brake_mps2: f64,
    pub standstill_gap_m: f64,
    pub lane_half_width_m: f64,
    pub max_accel_mps2: f64,
    pub max_decel_mps2: f64,
    pub max_jerk_mps3: f64,
    pub max_lat_accel_mps2: f64,
    pub emergency_decel_mps2: f64,
    pub plan_bound_inset: f64,
    pub progress_fraction: f64,
    pub pace_fraction: f64,
    pub pace_accel_mps2: f64,
    pub progress_margin_m: f64,
    pub creep_speed_mps: f64,
    pub liveness_clearance_m: f64,
    pub liveness_stop_gap_m: f64,
    pub ego_length_m: f64,
    pub ego_width_m: f64,
    pub ego_rear_axle_to_centre_m: f64,
    pub footprint_max_inflation_m: f64,
    pub lead_capture_half_width_m: f64,
    pub frenet_prediction: bool,
    pub prediction_lateral_decay_s: f64,
    pub frenet_prediction_half_width_m: f64,
    pub actor_reach_m: f64,
    pub saturation_m: f64,
    pub gate_magnitude_m: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            speed_tolerance_mps: 0.5,
            default_speed_limit_mps: 13.9,
            speed_headroom_scale_mps: 0.75,
            stop_line_margin_m: 4.0,
            route_ends_within_m: 60.0,
            collision_margin_m: 0.6,
            rss_response_s: 0.5,
            rss_response_accel_mps2: 2.0,
            rss_brake_mps2: 4.0,
            rss_lead_brake_mps2: 8.0,
            standstill_gap_m: 2.5,
            lane_half_width_m: 1.2,
            max_accel_mps2: 2.0,
            max_decel_mps2: 4.0,
            max_jerk_mps3: 4.0,
            max_lat_accel_mps2: 2.5,
            emergency_decel_mps2: 7.0,
            plan_bound_inset: 0.98,
            progress_fraction: 0.5,
            pace_fraction: 0.98,
            pace_accel_mps2: 1.5,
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
            saturation_m: 100.0,
            gate_magnitude_m: 20.0,
        }
    }
}

impl Limits {
    /// Accelerations a plan may command, `(lowest, highest)`.
    pub fn plan_accel_envelope(&self) -> (f64, f64) {
        (
            -self.max_decel_mps2 * self.plan_bound_inset,
            self.max_accel_mps2 * self.plan_bound_inset,
        )
    }

    /// From the rig origin (rear axle) to the front bumper.
    pub fn ego_front_m(&self) -> f64 {
        self.ego_rear_axle_to_centre_m + self.ego_length_m / 2.0
    }

    /// From the rig origin back to the rear bumper.
    pub fn ego_rear_m(&self) -> f64 {
        self.ego_length_m - self.ego_front_m()
    }

    pub fn plan_jerk_limit(&self) -> f64 {
        self.max_jerk_mps3 * self.plan_bound_inset
    }

    /// `(braking rate, ramp coefficient)` of a stop a plan can make.
    pub fn stopping_terms(&self) -> (f64, f64) {
        let (lowest, _) = self.plan_accel_envelope();
        let brake = -lowest;
        (brake, brake / (2.0 * self.plan_jerk_limit()))
    }

    /// `v^2 / 2b + v * b / 2j`, unfloored.
    pub fn stopping_distance(&self, speed: f64) -> f64 {
        let (brake, ramp) = self.stopping_terms();
        speed * speed / (2.0 * brake) + speed * ramp
    }

    pub fn stopping_distance_m(&self, speed_mps: f64) -> f64 {
        self.stopping_distance(speed_mps.max(0.0))
    }

    /// The most room `stop_on_red` will ask for while a plan stops.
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
}

/// Search budget and shape (`OptimizerConfig`; the torch-only settings are
/// left out).
#[derive(Clone, Debug)]
pub struct OptimizerConfig {
    pub n_samples: usize,
    /// Rounds of the local refinement (Adam steps upstream).
    pub n_refine_steps: usize,
    pub n_refine_seeds: usize,
    /// First step of the coordinate search, in parameter (logit) units; it
    /// halves every round. Stands in for upstream's Adam `learning_rate`.
    pub refine_step: f64,
    pub seed: u64,
    pub fallback_window_s: f64,
    pub continuity_margin: f64,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        OptimizerConfig {
            n_samples: 64,
            n_refine_steps: 4,
            n_refine_seeds: 4,
            refine_step: 0.6,
            seed: 0,
            fallback_window_s: 1.2,
            continuity_margin: 0.3,
        }
    }
}

/// Everything the policy needs (`STLDriverConfig`; the signalling and
/// passing settings are left out with the features they configure).
#[derive(Clone, Debug)]
pub struct StlConfig {
    pub cruise_speed_mps: f64,
    pub horizon: Horizon,
    pub limits: Limits,
    pub optimizer: OptimizerConfig,
    pub route_table_ds_m: f64,
    pub route_table_margin_m: f64,
}

impl Default for StlConfig {
    fn default() -> Self {
        StlConfig {
            cruise_speed_mps: 8.0,
            horizon: Horizon::default(),
            limits: Limits::default(),
            optimizer: OptimizerConfig::default(),
            route_table_ds_m: 1.0,
            route_table_margin_m: 20.0,
        }
    }
}

/// Offsets (along the length, from the centre) and the shared radius of the
/// discs covering a `length` x `width` box (`perception.footprint_discs`).
pub fn footprint_discs(length_m: f64, width_m: f64, max_inflation_m: f64) -> (Vec<f64>, f64) {
    let length = length_m.max(0.5);
    let width = width_m.max(0.5);
    let half_width = width / 2.0;
    let limit = half_width + max_inflation_m.max(1e-3);
    let reach_sq = limit * limit - half_width * half_width;
    let n = if reach_sq <= 0.0 {
        1
    } else {
        ((length / (2.0 * reach_sq.sqrt())).ceil() as usize).max(1)
    }
    .min(16);
    let spacing = length / n as f64;
    let offsets = (0..n)
        .map(|i| (i as f64 + 0.5) * spacing - length / 2.0)
        .collect();
    (offsets, (spacing / 2.0).hypot(half_width))
}

impl StlConfig {
    /// The ego's collision discs, as offsets from the rig origin (rear axle).
    pub fn ego_footprint(&self) -> (Vec<f64>, f64) {
        let l = &self.limits;
        let (offsets, radius) =
            footprint_discs(l.ego_length_m, l.ego_width_m, l.footprint_max_inflation_m);
        (
            offsets
                .into_iter()
                .map(|o| o + l.ego_rear_axle_to_centre_m)
                .collect(),
            radius,
        )
    }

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

    fn top_speed_mps(&self, velocity_limit_mps: Option<f64>) -> f64 {
        let mut top = self
            .cruise_speed_mps
            .max(self.limits.default_speed_limit_mps);
        if let Some(v) = velocity_limit_mps {
            top = top.max(v);
        }
        top
    }

    pub fn route_table_length_m(&self, velocity_limit_mps: Option<f64>) -> f64 {
        self.top_speed_mps(velocity_limit_mps) * self.horizon.duration_s()
            + self.route_table_margin_m
    }

    pub fn actor_reach_m(&self, velocity_limit_mps: Option<f64>) -> f64 {
        let l = &self.limits;
        let reach = self.top_speed_mps(velocity_limit_mps) * self.horizon.duration_s()
            + l.ego_front_m()
            + l.collision_margin_m;
        l.actor_reach_m.max(reach)
    }

    pub fn paced_progress_target_m(&self, target_speed_mps: f64, current_speed_mps: f64) -> f64 {
        let l = &self.limits;
        let v0 = current_speed_mps.max(0.0);
        let target = target_speed_mps.max(0.0);
        let duration = self.horizon.duration_s();
        let ramp_s = duration.min((target - v0).abs() / l.pace_accel_mps2);
        let sign = if target >= v0 { 1.0 } else { -1.0 };
        let ramp_m = v0 * ramp_s + 0.5 * sign * l.pace_accel_mps2 * ramp_s * ramp_s;
        let end_speed = v0 + sign * l.pace_accel_mps2 * ramp_s;
        l.pace_fraction * (ramp_m + end_speed * (duration - ramp_s))
    }

    pub fn progress_target_m(&self, target_speed_mps: f64, current_speed_mps: f64) -> f64 {
        let average = 0.5 * (current_speed_mps.max(0.0) + target_speed_mps.max(0.0));
        self.limits.progress_fraction * average * self.horizon.duration_s()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizon_rows() {
        let h = Horizon::default();
        assert_eq!(h.index_at(0.5), 4);
        assert_eq!(h.rows_within(1.2), 12);
        assert_eq!(h.index_at(100.0), 39);
    }

    #[test]
    fn footprint_matches_upstream() {
        // Five discs with the default body and inflation (config.py).
        let (offsets, radius) = StlConfig::default().ego_footprint();
        assert_eq!(offsets.len(), 5);
        assert!((radius - (0.47f64).hypot(1.0)).abs() < 1e-9);
        assert!((offsets[2] - 1.4).abs() < 1e-9);
    }

    #[test]
    fn stopping_distance_at_five() {
        let l = Limits::default();
        // 3.2 m + 2.5 m at 5 m/s (rollout.py `_stop_slack`).
        let d = l.stopping_distance_m(5.0);
        assert!((d - (25.0 / (2.0 * 3.92) + 5.0 * 3.92 / (2.0 * 3.92))).abs() < 1e-9);
        assert!(l.stop_room_m(8.0, 0.0) > l.stopping_distance_m(8.0));
    }
}
