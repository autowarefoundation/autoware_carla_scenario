//! What other road users may do, by kind: the bounds the RSS lateral safe
//! distance is reckoned from (`docs/RULES.md`, `collision_free`).
//!
//! The driver plans against each road user's nominal prediction, and keeps a
//! fallback safe from every planned state against the worst the road user
//! may do within its ranges -- Responsibility-Sensitive Safety
//! (Shalev-Shwartz, Shammah & Shashua 2017). Along the route that is the
//! RSS following distance (`headway`); across it, the lateral safe distance
//! here. The bounds are the scenario's, not the driver's: a road user kind
//! with none given has its lateral safe distance left unchecked, and the
//! tool that reads a scenario's ranges into these settings
//! (`tools/road_user_bounds.py`) refuses a scenario with a kind it has no
//! range for rather than invent one.

use serde::{Deserialize, Serialize};

use crate::config::py_float;
use crate::Error;

/// The kinds of road user the bounds are given for, as the runtime tells
/// them apart (`perception::Actor`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadUserKind {
    #[default]
    Vehicle,
    Bicycle,
    Motorcycle,
    Pedestrian,
}

/// The lateral bounds of each kind of road user, m/s²: the most it may
/// accelerate sideways, towards the ego, during the response time, and the
/// least it then brakes its sideways motion by. `None` is not given.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoadUsers {
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_lateral_accel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_lateral_brake_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_lateral_accel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_lateral_brake_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_lateral_accel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_lateral_brake_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_lateral_accel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_lateral_brake_mps2: Option<f64>,
}

impl RoadUsers {
    /// `[accel, brake]` of `kind`, both given; `None` otherwise.
    pub fn lateral(&self, kind: RoadUserKind) -> Option<[f64; 2]> {
        let (accel, brake) = match kind {
            RoadUserKind::Vehicle => (
                self.vehicle_lateral_accel_mps2,
                self.vehicle_lateral_brake_mps2,
            ),
            RoadUserKind::Bicycle => (
                self.bicycle_lateral_accel_mps2,
                self.bicycle_lateral_brake_mps2,
            ),
            RoadUserKind::Motorcycle => (
                self.motorcycle_lateral_accel_mps2,
                self.motorcycle_lateral_brake_mps2,
            ),
            RoadUserKind::Pedestrian => (
                self.pedestrian_lateral_accel_mps2,
                self.pedestrian_lateral_brake_mps2,
            ),
        };
        Some([accel?, brake?])
    }

    pub fn validate(&self) -> Result<(), Error> {
        for (kind, accel, brake) in [
            (
                "vehicle",
                self.vehicle_lateral_accel_mps2,
                self.vehicle_lateral_brake_mps2,
            ),
            (
                "bicycle",
                self.bicycle_lateral_accel_mps2,
                self.bicycle_lateral_brake_mps2,
            ),
            (
                "motorcycle",
                self.motorcycle_lateral_accel_mps2,
                self.motorcycle_lateral_brake_mps2,
            ),
            (
                "pedestrian",
                self.pedestrian_lateral_accel_mps2,
                self.pedestrian_lateral_brake_mps2,
            ),
        ] {
            if accel.is_some() != brake.is_some() {
                return Err(Error::new(format!(
                    "{kind}_lateral_accel_mps2 and {kind}_lateral_brake_mps2 are given \
                     together or not at all"
                )));
            }
            if let Some(a) = accel {
                if a.is_nan() || a < 0.0 || a.is_infinite() {
                    return Err(Error::new(format!(
                        "{kind}_lateral_accel_mps2 must be finite and not negative, got {}",
                        py_float(a)
                    )));
                }
            }
            if let Some(b) = brake {
                if !b.is_finite() || b <= 0.0 {
                    return Err(Error::new(format!(
                        "{kind}_lateral_brake_mps2 must be positive, got {}",
                        py_float(b)
                    )));
                }
            }
        }
        Ok(())
    }
}

/// How far a road user moving sideways at `toward_mps` towards the other
/// (negative: away) can come towards it, m, accelerating at `accel_mps2`
/// towards it for `response_s` and then braking its sideways motion at
/// `brake_mps2`: signed, a road user moving away credited with the way it
/// goes on moving away.
pub fn lateral_travel_m(toward_mps: f64, accel_mps2: f64, brake_mps2: f64, response_s: f64) -> f64 {
    let after = toward_mps + response_s * accel_mps2;
    toward_mps * response_s
        + 0.5 * accel_mps2 * response_s * response_s
        + after * after.abs() / (2.0 * brake_mps2)
}

/// The RSS lateral safe distance between two road users, beyond the
/// fluctuation margin (Shalev-Shwartz, Shammah & Shashua 2017, Definition
/// 4), m: what each can come towards the other ([`lateral_travel_m`]), the
/// two summed, and no less than 0.
pub fn rss_lateral_m(ego: f64, other: f64) -> f64 {
    (ego + other).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_at_rest_need_what_each_can_close_in_the_response_and_brake_out() {
        // a rho^2/2 + (a rho)^2 / 2b each: 0.125 + 0.125 at 1 m/s^2, 0.5 s.
        let each = lateral_travel_m(0.0, 1.0, 1.0, 0.5);
        assert!((each - 0.25).abs() < 1e-12);
        assert!((rss_lateral_m(each, each) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn one_moving_away_is_credited_with_the_way_it_goes_on() {
        // 1 m/s away, accelerating towards at 1 m/s^2 for 0.5 s: -0.5 +
        // 0.125 over the response, then -(0.5)^2/2 braking out.
        let away = lateral_travel_m(-1.0, 1.0, 1.0, 0.5);
        assert!((away - (-0.5 + 0.125 - 0.125)).abs() < 1e-12);
        assert_eq!(rss_lateral_m(away, 0.0), 0.0);
    }

    #[test]
    fn the_bounds_are_given_together() {
        let mut users = RoadUsers::default();
        assert_eq!(users.lateral(RoadUserKind::Vehicle), None);
        users.vehicle_lateral_accel_mps2 = Some(1.0);
        assert!(users.validate().is_err());
        users.vehicle_lateral_brake_mps2 = Some(2.0);
        users.validate().unwrap();
        assert_eq!(users.lateral(RoadUserKind::Vehicle), Some([1.0, 2.0]));
        assert_eq!(users.lateral(RoadUserKind::Pedestrian), None);
        users.vehicle_lateral_brake_mps2 = Some(0.0);
        assert!(users.validate().is_err());
    }
}
