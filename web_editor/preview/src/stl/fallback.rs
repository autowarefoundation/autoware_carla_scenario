//! What to drive when the specification cannot be satisfied
//! (`stl_driver/src/stl_driver/fallback.py`): brake, harder than comfort
//! allows, along the route; or, with no route, coast straight ahead.

use super::config::StlConfig;
use super::route::{RouteTable, P2};

/// Distance covered by the end of each plan step under a constant
/// deceleration, integrated exactly, and the speed there.
pub fn braking_profile(
    speed_mps: f64,
    decel_mps2: f64,
    config: &StlConfig,
) -> (Vec<f64>, Vec<f64>) {
    let h = config.horizon;
    let mut speed = speed_mps.max(0.0);
    let mut travelled = 0.0;
    let mut distances = Vec::with_capacity(h.n_steps);
    let mut speeds = Vec::with_capacity(h.n_steps);
    for _ in 0..h.n_steps {
        let moving = if decel_mps2 > 0.0 {
            h.step_s.min(speed / decel_mps2)
        } else {
            h.step_s
        };
        travelled += speed * moving - 0.5 * decel_mps2 * moving * moving;
        speed = (speed - decel_mps2 * h.step_s).max(0.0);
        distances.push(travelled);
        speeds.push(speed);
    }
    (distances, speeds)
}

/// Stop as quickly as the vehicle can, along the route, holding the offset
/// (`emergency_brake_plan`). Positions and speeds per step, rig frame.
pub fn emergency_brake_plan(
    speed_mps: f64,
    config: &StlConfig,
    table: &RouteTable,
    station0_m: f64,
    offset0_m: f64,
) -> (Vec<P2>, Vec<f64>) {
    let (travelled, speeds) =
        braking_profile(speed_mps, config.limits.emergency_decel_mps2, config);
    let positions = travelled
        .iter()
        .map(|d| table.frenet_to_xy(station0_m + d, offset0_m).0)
        .collect();
    (positions, speeds)
}

/// Straight ahead in the rig frame, easing off (`hold_plan`).
pub fn hold_plan(speed_mps: f64, config: &StlConfig) -> (Vec<P2>, Vec<f64>) {
    let (travelled, speeds) =
        braking_profile(speed_mps, config.limits.max_decel_mps2 * 0.4, config);
    (travelled.iter().map(|d| [*d, 0.0]).collect(), speeds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_at_v_squared_over_2a() {
        let c = StlConfig::default();
        let (d, s) = braking_profile(7.0, 7.0, &c);
        assert!((d.last().unwrap() - 3.5).abs() < 1e-9);
        assert_eq!(*s.last().unwrap(), 0.0);
    }
}
