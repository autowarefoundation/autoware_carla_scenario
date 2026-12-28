//! What to drive when the specification cannot be satisfied (`fallback.py`).
//!
//! Before a route arrives nothing is wrong: hold the heading and ease off
//! ([`hold_plan`]). When every plan breaks a hard rule within the fallback
//! window something is: brake, harder than comfort allows, along the route
//! ([`emergency_brake_plan`]). The emergency plan bypasses the optimizer on
//! purpose -- a specification says what good driving looks like, and a
//! planner that could always find *something* would hide that it failed.

use serde::{Deserialize, Serialize};

use crate::config::{round_half_even, StlDriverConfig};
use crate::frenet::{RouteTable, P2};

/// One pose of a planned trajectory in the rig frame, at `timestamp_us`.
/// The plan is flat: `z` is 0, and the orientation is the yaw alone.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanPoint {
    pub timestamp_us: i64,
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
}

/// Continue straight ahead in the rig frame, easing off at 0.4 of
/// `max_decel_mps2`: used before a route arrives.
pub fn hold_plan(time_now_us: i64, speed_mps: f64, config: &StlDriverConfig) -> Vec<PlanPoint> {
    let travelled = braking_distances(speed_mps, config.limits.max_decel_mps2 * 0.4, config);
    lay_out_straight(time_now_us, &travelled, config)
}

/// Stop as quickly as the vehicle can (`emergency_decel_mps2`), along the
/// route when there is one -- from where the ego is on it (`station0_m`,
/// `offset0_m`), the offset held and the heading the route's tangent once
/// it has moved, the ego's own (the rig's, 0) until then: a plan made at rest
/// stands where the ego stands, pointing the way it points -- and straight
/// ahead when there is not.
pub fn emergency_brake_plan(
    time_now_us: i64,
    speed_mps: f64,
    config: &StlDriverConfig,
    route: Option<&RouteTable>,
    station0_m: f64,
    offset0_m: f64,
) -> Vec<PlanPoint> {
    let travelled = braking_distances(speed_mps, config.limits.emergency_decel_mps2, config);
    let Some(table) = route.filter(|t| t.len() >= 2) else {
        return lay_out_straight(time_now_us, &travelled, config);
    };
    let mut positions = Vec::with_capacity(travelled.len());
    let mut headings = Vec::with_capacity(travelled.len());
    for d in &travelled {
        let (p, t) = table.frenet_to_xy(station0_m + d, offset0_m);
        positions.push(p);
        headings.push(if *d > 0.0 { t[1].atan2(t[0]) } else { 0.0 });
    }
    trajectory(time_now_us, &positions, &headings, config)
}

/// Distance covered by the end of each plan step under a constant
/// deceleration, integrated exactly: the stop is `v^2 / 2a` ahead
/// (`_braking_distances`).
pub fn braking_distances(speed_mps: f64, decel_mps2: f64, config: &StlDriverConfig) -> Vec<f64> {
    let horizon = &config.horizon;
    let step_s = horizon.step_s;
    let mut speed = speed_mps.max(0.0);
    let mut travelled = 0.0;
    (0..horizon.n_steps)
        .map(|_| {
            let moving_s = if decel_mps2 > 0.0 {
                step_s.min(speed / decel_mps2)
            } else {
                step_s
            };
            travelled += speed * moving_s - 0.5 * decel_mps2 * moving_s * moving_s;
            speed = (speed - decel_mps2 * step_s).max(0.0);
            travelled
        })
        .collect()
}

fn lay_out_straight(
    time_now_us: i64,
    travelled: &[f64],
    config: &StlDriverConfig,
) -> Vec<PlanPoint> {
    let positions: Vec<P2> = travelled.iter().map(|d| [*d, 0.0]).collect();
    trajectory(time_now_us, &positions, &vec![0.0; travelled.len()], config)
}

/// The step between two poses of a plan, in microseconds.
pub fn step_us(config: &StlDriverConfig) -> i64 {
    round_half_even(config.horizon.step_s * 1e6) as i64
}

/// Poses one plan step apart, from one step after `time_now_us`: strictly
/// increasing and strictly later than now, as the driver service requires.
pub fn trajectory(
    time_now_us: i64,
    positions: &[P2],
    headings: &[f64],
    config: &StlDriverConfig,
) -> Vec<PlanPoint> {
    let step = step_us(config);
    positions
        .iter()
        .zip(headings)
        .enumerate()
        .map(|(i, (p, h))| PlanPoint {
            timestamp_us: time_now_us + (i as i64 + 1) * step,
            x: p[0],
            y: p[1],
            yaw: *h,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn braking_stops_where_physics_says() {
        let config = StlDriverConfig::default();
        let decel = config.limits.emergency_decel_mps2;
        let d = braking_distances(8.0, decel, &config);
        assert!((d.last().unwrap() - 64.0 / (2.0 * decel)).abs() < 1e-9);
        assert!(d.windows(2).all(|w| w[1] >= w[0]));
    }

    #[test]
    fn stamps_start_one_step_ahead() {
        let config = StlDriverConfig::default();
        let plan = hold_plan(1_000, 0.0, &config);
        assert_eq!(plan.len(), config.horizon.n_steps);
        assert_eq!(plan[0].timestamp_us, 101_000);
        assert!(plan.iter().all(|p| p.x == 0.0 && p.yaw == 0.0));
    }
}
