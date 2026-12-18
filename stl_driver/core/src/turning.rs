//! Slowing down to turn at a junction.
//!
//! Traffic law in several countries has a vehicle turn at an intersection
//! slowly enough to stop at once (often read as about 10 km/h). With
//! `turning.speed_mps` set, a turn through a junction on the route caps the
//! speed `speed_limit` holds the plan to -- aiming `limits.speed_tolerance_mps`
//! under it, the overshoot that rule allows: at the cap from where the ego's
//! front enters the junction until its rear axle leaves it, and before that
//! along a braking curve at `limits.pace_accel_mps2` down to the cap, so the
//! plan starts slowing early enough to be at the cap at the entry. A junction
//! the route goes straight through is not capped.
//!
//! Where a junction starts and ends comes from the map (`StepInput`'s
//! `junction_ahead_m`, `junction_exit_m` and `junction_turn_deg`); without a
//! map there is no cap.

use serde::{Deserialize, Serialize};

use crate::config::{py_float, StlDriverConfig};
use crate::real::Real;
use crate::Error;

/// The settings of the turn speed cap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Turning {
    /// The most a turn through a junction is taken at, m/s; `None` (the
    /// default) for no cap.
    #[serde(with = "crate::jsonf::opt")]
    pub speed_mps: Option<f64>,
    /// How much the route has to swing between the junction's entry and its
    /// exit to be a turn, degrees: less is going straight through.
    #[serde(with = "crate::jsonf::num")]
    pub min_angle_deg: f64,
}

impl Default for Turning {
    fn default() -> Self {
        Turning {
            speed_mps: None,
            min_angle_deg: 30.0,
        }
    }
}

impl Turning {
    pub fn validate(&self) -> Result<(), Error> {
        if let Some(speed) = self.speed_mps {
            if !speed.is_finite() || speed <= 0.0 {
                return Err(Error::new(format!(
                    "speed_mps must be positive or None, got {}",
                    py_float(speed)
                )));
            }
        }
        if !(self.min_angle_deg > 0.0 && self.min_angle_deg < 180.0) {
            return Err(Error::new(format!(
                "min_angle_deg must be between 0 and 180, got {}",
                py_float(self.min_angle_deg)
            )));
        }
        Ok(())
    }
}

/// A speed cap over a stretch of the route, in route-table stations of the
/// rig (rear axle).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnCap {
    /// Station from which the cap holds in full: where the ego's front
    /// enters the junction.
    pub entry_station_m: f64,
    /// Station past which there is no cap: where the rear axle leaves it.
    pub exit_station_m: f64,
    /// The cap, m/s.
    pub speed_mps: f64,
    /// The braking rate of the curve leading down to the cap, m/s^2.
    pub decel_mps2: f64,
}

impl TurnCap {
    /// The cap at `station`, `None` past the exit: the cap inside, and before
    /// the entry the speed from which braking at `decel_mps2` reaches it at
    /// the entry. Generic so the rollout keeps its gradient.
    pub fn at<R: Real>(&self, station: R) -> Option<R> {
        let s = station.v();
        if s > self.exit_station_m {
            None
        } else if s >= self.entry_station_m {
            Some(R::cst(self.speed_mps))
        } else {
            Some(
                ((-station + self.entry_station_m) * (2.0 * self.decel_mps2)
                    + self.speed_mps * self.speed_mps)
                    .sqrt(),
            )
        }
    }

    /// [`TurnCap::at`] at `f64`, `+inf` past the exit.
    pub fn at_m(&self, station: f64) -> f64 {
        self.at(station).unwrap_or(f64::INFINITY)
    }

    /// How far a plan could go in `duration_s` from `station0_m` at
    /// `speed0_mps`, speeding up at `accel_mps2` towards `target_mps` and
    /// never faster than the cap: what `makes_progress` may ask for.
    pub fn reachable_m(
        &self,
        station0_m: f64,
        speed0_mps: f64,
        target_mps: f64,
        accel_mps2: f64,
        duration_s: f64,
        step_s: f64,
    ) -> f64 {
        let mut station = station0_m;
        let mut speed = speed0_mps.max(0.0);
        let steps = (duration_s / step_s).round().max(1.0) as usize;
        for _ in 0..steps {
            let limit = target_mps.min(self.at_m(station)).max(0.0);
            speed = (speed + accel_mps2 * step_s).min(limit);
            station += speed * step_s;
        }
        station - station0_m
    }
}

/// The cap this step, if a turn is to be capped, and whether the ego is
/// committed to that turn (kept in the driver's memory).
///
/// `entry_m` and `exit_m` are how far along the published route, from its
/// first point, the junction ahead starts and ends (`entry_m` 0 inside it),
/// and `turn_deg` how much the route swings from its entry (from the ego,
/// inside) to its exit. Approaching a junction, a swing of at least
/// `min_angle_deg` makes it a turn; inside one, it stays a turn once it was
/// one, since what is left of the swing shrinks as the turn is made.
pub fn turn_cap(
    config: &StlDriverConfig,
    entry_m: Option<f64>,
    exit_m: Option<f64>,
    turn_deg: Option<f64>,
    route_start_m: f64,
    turning: &mut bool,
) -> Option<TurnCap> {
    let Some(speed) = config.turning.speed_mps else {
        *turning = false;
        return None;
    };
    let entry = entry_m.filter(|m| m.is_finite() && *m >= 0.0);
    let (Some(entry), Some(exit)) = (entry, exit_m.filter(|m| m.is_finite())) else {
        *turning = false;
        return None;
    };
    if exit < entry {
        *turning = false;
        return None;
    }
    let swing = turn_deg.filter(|d| d.is_finite()).map_or(0.0, f64::abs);
    let is_turn = swing >= config.turning.min_angle_deg;
    *turning = if entry > 0.0 {
        is_turn
    } else {
        *turning || is_turn
    };
    if !*turning {
        return None;
    }
    // `speed_limit` lets a plan overshoot its limit by `speed_tolerance_mps`:
    // aim that much under the cap (but no lower than half of it), so the
    // overshoot still keeps to it.
    let aim = (speed - config.limits.speed_tolerance_mps).max(0.5 * speed);
    Some(TurnCap {
        entry_station_m: route_start_m + entry - config.limits.ego_front_m(),
        exit_station_m: route_start_m + exit,
        speed_mps: aim,
        decel_mps2: config.limits.pace_accel_mps2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capped(speed: f64) -> StlDriverConfig {
        let mut config = StlDriverConfig::default();
        config.turning.speed_mps = Some(speed);
        config
    }

    #[test]
    fn off_by_default() {
        let mut turning = true;
        let config = StlDriverConfig::default();
        let cap = turn_cap(
            &config,
            Some(20.0),
            Some(40.0),
            Some(90.0),
            0.0,
            &mut turning,
        );
        assert_eq!(cap, None);
        assert!(!turning);
    }

    #[test]
    fn a_turn_is_capped_and_straight_through_is_not() {
        let config = capped(2.5);
        let mut turning = false;
        let cap = turn_cap(
            &config,
            Some(20.0),
            Some(40.0),
            Some(-85.0),
            1.0,
            &mut turning,
        )
        .expect("a right turn is capped");
        assert!(turning);
        assert_eq!(cap.entry_station_m, 21.0 - config.limits.ego_front_m());
        assert_eq!(cap.exit_station_m, 41.0);
        assert_eq!(cap.speed_mps, 2.5 - config.limits.speed_tolerance_mps);
        let mut turning = false;
        assert_eq!(
            turn_cap(
                &config,
                Some(20.0),
                Some(40.0),
                Some(5.0),
                0.0,
                &mut turning
            ),
            None
        );
        assert!(!turning);
    }

    #[test]
    fn a_turn_stays_capped_while_its_swing_runs_out() {
        let config = capped(2.5);
        let mut turning = false;
        assert!(turn_cap(
            &config,
            Some(5.0),
            Some(25.0),
            Some(90.0),
            0.0,
            &mut turning
        )
        .is_some());
        // Inside, most of the swing done: still the same turn.
        assert!(turn_cap(&config, Some(0.0), Some(3.0), Some(10.0), 0.0, &mut turning).is_some());
        // Past it: no junction ahead releases the cap.
        assert_eq!(turn_cap(&config, None, None, None, 0.0, &mut turning), None);
        assert!(!turning);
        // Inside a junction gone straight into, a small swing is no turn.
        assert_eq!(
            turn_cap(
                &config,
                Some(0.0),
                Some(10.0),
                Some(10.0),
                0.0,
                &mut turning
            ),
            None
        );
    }

    #[test]
    fn the_cap_brakes_down_to_the_entry_and_ends_at_the_exit() {
        let cap = TurnCap {
            entry_station_m: 50.0,
            exit_station_m: 70.0,
            speed_mps: 2.0,
            decel_mps2: 1.5,
        };
        assert_eq!(cap.at_m(60.0), 2.0);
        assert_eq!(cap.at_m(50.0), 2.0);
        assert!(cap.at_m(71.0).is_infinite());
        let before: f64 = cap.at_m(30.0);
        assert!((before - (4.0_f64 + 2.0 * 1.5 * 20.0).sqrt()).abs() < 1e-12);
        // Braking along the curve at its own rate lands on the cap.
        let v0 = before;
        let distance = (v0 * v0 - 4.0) / (2.0 * 1.5);
        assert!((30.0 + distance - 50.0).abs() < 1e-9);
    }

    #[test]
    fn progress_is_what_the_cap_leaves() {
        let cap = TurnCap {
            entry_station_m: 0.0,
            exit_station_m: 100.0,
            speed_mps: 2.0,
            decel_mps2: 1.5,
        };
        let reach = cap.reachable_m(10.0, 8.0, 8.0, 1.5, 4.0, 0.1);
        assert!((reach - 8.0).abs() < 1e-9, "{reach}");
    }

    #[test]
    fn settings_are_checked() {
        let mut turning = Turning::default();
        assert!(turning.validate().is_ok());
        turning.speed_mps = Some(0.0);
        assert!(turning.validate().is_err());
        turning.speed_mps = Some(f64::NAN);
        assert!(turning.validate().is_err());
        turning.speed_mps = Some(2.8);
        turning.min_angle_deg = 180.0;
        assert!(turning.validate().is_err());
    }
}
