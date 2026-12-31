// SPDX-License-Identifier: Apache-2.0
//! The posted speeds along the route, from the map: each a speed zone
//! `speed_limit` keeps to, braked into at `limits.pace_decel_mps2`.
//!
//! The runtime's `speed_limit_mps` is one number for where the ego is, and a
//! velocity limit the runtime sets stands in for it altogether
//! ([`StlDriverConfig::target_speed_mps`]). A stack driving a Lanelet2 map
//! keeps under each lanelet's `speed_limit` as well -- the lanes through a
//! junction often post a low one -- and slows ahead of a lower one: zones
//! give both.

use serde::{Deserialize, Serialize};

use crate::config::StlDriverConfig;
use crate::frenet::RouteTable;
use crate::rollout::SpeedZone;

/// A stretch of the route under one posted speed: from and to how far
/// along the published route, from its first point, m, and the speed, m/s.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeedLimitObservation {
    pub from_m: f64,
    pub to_m: f64,
    pub speed_mps: f64,
}

/// The speed zones of `limits` on `table`: those that are finite, run
/// forwards and post a positive speed. Not hard: a posted speed is kept to
/// as `speed_limit` keeps the runtime's, within its tolerance.
pub fn posted_zones(
    config: &StlDriverConfig,
    limits: &[SpeedLimitObservation],
    table: &RouteTable,
) -> Vec<SpeedZone> {
    limits
        .iter()
        .filter(|l| {
            l.from_m.is_finite()
                && l.to_m.is_finite()
                && l.to_m > l.from_m
                && l.speed_mps.is_finite()
                && l.speed_mps > 0.0
        })
        .map(|l| SpeedZone {
            from_m: table.route_start_m + l.from_m,
            to_m: table.route_start_m + l.to_m,
            speed_mps: l.speed_mps,
            decel_mps2: config.limits.pace_decel_mps2,
            hard: false,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limit(from_m: f64, to_m: f64, speed_mps: f64) -> SpeedLimitObservation {
        SpeedLimitObservation {
            from_m,
            to_m,
            speed_mps,
        }
    }

    #[test]
    fn a_posted_speed_is_a_soft_zone_braked_into_at_the_pace() {
        let config = StlDriverConfig::default();
        let xy: Vec<[f64; 2]> = (0..100).map(|i| [i as f64, 0.0]).collect();
        let table = RouteTable::build(&xy, 1.0, 80.0, 0.0).unwrap();
        let zones = posted_zones(
            &config,
            &[
                limit(10.0, 30.0, 2.5),
                limit(30.0, 30.0, 1.0),
                limit(f64::NAN, 40.0, 1.0),
                limit(40.0, 50.0, 0.0),
            ],
            &table,
        );
        assert_eq!(
            zones,
            vec![SpeedZone {
                from_m: table.route_start_m + 10.0,
                to_m: table.route_start_m + 30.0,
                speed_mps: 2.5,
                decel_mps2: config.limits.pace_decel_mps2,
                hard: false,
            }]
        );
    }

    #[test]
    fn a_step_reads_the_posted_speeds() {
        let input: crate::policy::StepInput = serde_json::from_str(
            r#"{"time_now_us": 0, "route": [[0, 0, 0], [1, 0, 0]],
                "anchor": {"position": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1]},
                "speed_mps": 0,
                "speed_limits": [{"from_m": 0, "to_m": 5, "speed_mps": 2.5}]}"#,
        )
        .unwrap();
        assert_eq!(input.speed_limits, vec![limit(0.0, 5.0, 2.5)]);
    }
}
