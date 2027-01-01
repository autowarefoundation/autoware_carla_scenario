//! What other road users may do, by kind: the bounds RSS reckons from
//! (`docs/RULES.md`, `collision_free` and `safe_headway`).
//!
//! The driver plans against each road user's nominal prediction, and keeps a
//! fallback safe from every planned state against the worst the road user
//! may do within the scenario's ranges -- Responsibility-Sensitive Safety
//! (Shalev-Shwartz, Shammah & Shashua 2017). Along the route that is the
//! following distance, from the lead's `decel_max_mps2`; across it, the
//! lateral safe distance here, from a lateral speed or acceleration bound.
//!
//! The bounds are the scenario's -- the specification's ODD, overridden
//! where the document gives a value -- never the driver's: there are no
//! defaults. A session refuses a road user of a kind the settings give no
//! bounds for ([`RoadUsers::check`]; `stl_driver.policy`). The core, asked
//! to plan against one all the same, reckons the worst it can: a lead whose
//! braking is not bounded may stop at once; across, there is no worst to
//! reckon, and none is.

use serde::{Deserialize, Serialize};

use crate::config::py_float;
use crate::Error;

/// The kinds of road user the bounds are given for, as the runtime tells
/// them apart (`perception::Actor::kind`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadUserKind {
    #[default]
    Vehicle,
    Bicycle,
    Motorcycle,
    Pedestrian,
    /// An obstacle that does not move: a prop (a cone, a barricade). Its
    /// bounds are its nature, not the scenario's: it moves neither sideways
    /// nor along ([`RoadUsers::of`]), so no setting gives them and
    /// [`RoadUsers::check`] never refuses one.
    Static,
}

impl RoadUserKind {
    pub const ALL: [RoadUserKind; 5] = [
        RoadUserKind::Vehicle,
        RoadUserKind::Bicycle,
        RoadUserKind::Motorcycle,
        RoadUserKind::Pedestrian,
        RoadUserKind::Static,
    ];

    pub fn name(self) -> &'static str {
        match self {
            RoadUserKind::Vehicle => "vehicle",
            RoadUserKind::Bicycle => "bicycle",
            RoadUserKind::Motorcycle => "motorcycle",
            RoadUserKind::Pedestrian => "pedestrian",
            RoadUserKind::Static => "static",
        }
    }

    /// Whether it keeps to the lights the ego keeps to, so that a red one
    /// ahead may be what it stands still in the lane for: a vehicle, a
    /// motorcycle or a bicycle (a light vehicle under the Road Traffic Act)
    /// queues at the line as the ego does. A pedestrian standing in the
    /// carriageway is held by no vehicle's light, and a prop by none.
    pub fn keeps_to_lights(self) -> bool {
        matches!(
            self,
            RoadUserKind::Vehicle | RoadUserKind::Bicycle | RoadUserKind::Motorcycle
        )
    }
}

/// How one kind of road user may move sideways, towards the ego: what the
/// RSS lateral safe distance from it is reckoned from. `None` is not given;
/// one of the two bounds is ([`Bounds::lateral`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Lateral {
    /// The fastest it may move sideways, m/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_max_mps: Option<f64>,
    /// The hardest it may accelerate sideways, m/s².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accel_max_mps2: Option<f64>,
    /// The least it brakes its sideways motion by once it responds, m/s².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decel_mps2: Option<f64>,
}

impl Lateral {
    /// How far it can come sideways towards the ego, m, moving towards it at
    /// `toward_mps` now (negative: away): through the response time
    /// `response_s` speeding up towards it at `accel_max_mps2` -- at once
    /// to `speed_max_mps`, with only a speed bound -- never past
    /// `speed_max_mps`; then braking that out at `decel_mps2` or, with no
    /// lateral braking given, going on at the speed it has reached for
    /// `beyond_s`, the rest of the time the check spans. Signed: one
    /// moving away is credited with the way it goes on moving away.
    pub fn travel_m(&self, toward_mps: f64, response_s: f64, beyond_s: f64) -> f64 {
        let cap = self.speed_max_mps.unwrap_or(f64::INFINITY);
        let u = toward_mps.min(cap);
        let (during, end) = match self.accel_max_mps2 {
            None => (cap.max(u) * response_s, cap.max(u)),
            Some(a) => {
                // Up to the cap in `to_cap`, then at it.
                let to_cap = if a > 0.0 {
                    ((cap - u) / a).clamp(0.0, response_s)
                } else {
                    response_s
                };
                let end = u + a * to_cap;
                (
                    u * to_cap + 0.5 * a * to_cap * to_cap + end * (response_s - to_cap),
                    end,
                )
            }
        };
        let after = match self.decel_mps2 {
            Some(b) => end * end.abs() / (2.0 * b),
            None => end * beyond_s.max(0.0),
        };
        during + after
    }
}

/// The bounds of one kind of road user. `None` is not given.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bounds {
    pub lateral: Lateral,
    /// The hardest it may accelerate along its way, m/s².
    pub accel_max_mps2: Option<f64>,
    /// The hardest it may brake along its way, m/s² (positive).
    pub decel_max_mps2: Option<f64>,
}

impl Bounds {
    /// Its sideways motion, where bounded: by a speed or an acceleration.
    pub fn lateral(&self) -> Option<Lateral> {
        let l = self.lateral;
        (l.speed_max_mps.is_some() || l.accel_max_mps2.is_some()).then_some(l)
    }
}

/// The bounds of each kind of road user, flat, as a settings file names
/// them: `<kind>_lateral_speed_max_mps`, `<kind>_lateral_accel_max_mps2`,
/// `<kind>_lateral_decel_mps2`, `<kind>_accel_max_mps2` and
/// `<kind>_decel_max_mps2`, for `vehicle`, `bicycle`, `motorcycle` and
/// `pedestrian`. All `None` by default: the driver has none of its own.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoadUsers {
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_lateral_speed_max_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_lateral_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_lateral_decel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_decel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_lateral_speed_max_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_lateral_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_lateral_decel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_decel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_lateral_speed_max_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_lateral_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_lateral_decel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_decel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_lateral_speed_max_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_lateral_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_lateral_decel_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_accel_max_mps2: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_decel_max_mps2: Option<f64>,
}

impl RoadUsers {
    pub fn of(&self, kind: RoadUserKind) -> Bounds {
        if kind == RoadUserKind::Static {
            // At rest and staying so: no way sideways, none along. How hard
            // it brakes is left unset, the worst a lead may do: stop at once,
            // as it has.
            return Bounds {
                lateral: Lateral {
                    speed_max_mps: Some(0.0),
                    accel_max_mps2: None,
                    decel_mps2: None,
                },
                accel_max_mps2: Some(0.0),
                decel_max_mps2: None,
            };
        }
        let s = self;
        let (speed, accel, decel, along_accel, along_decel) = match kind {
            RoadUserKind::Vehicle => (
                s.vehicle_lateral_speed_max_mps,
                s.vehicle_lateral_accel_max_mps2,
                s.vehicle_lateral_decel_mps2,
                s.vehicle_accel_max_mps2,
                s.vehicle_decel_max_mps2,
            ),
            RoadUserKind::Bicycle => (
                s.bicycle_lateral_speed_max_mps,
                s.bicycle_lateral_accel_max_mps2,
                s.bicycle_lateral_decel_mps2,
                s.bicycle_accel_max_mps2,
                s.bicycle_decel_max_mps2,
            ),
            RoadUserKind::Motorcycle => (
                s.motorcycle_lateral_speed_max_mps,
                s.motorcycle_lateral_accel_max_mps2,
                s.motorcycle_lateral_decel_mps2,
                s.motorcycle_accel_max_mps2,
                s.motorcycle_decel_max_mps2,
            ),
            RoadUserKind::Pedestrian => (
                s.pedestrian_lateral_speed_max_mps,
                s.pedestrian_lateral_accel_max_mps2,
                s.pedestrian_lateral_decel_mps2,
                s.pedestrian_accel_max_mps2,
                s.pedestrian_decel_max_mps2,
            ),
            RoadUserKind::Static => unreachable!("a static obstacle's bounds are its own"),
        };
        Bounds {
            lateral: Lateral {
                speed_max_mps: speed,
                accel_max_mps2: accel,
                decel_mps2: decel,
            },
            accel_max_mps2: along_accel,
            decel_max_mps2: along_decel,
        }
    }

    /// Refuse a road user of `kind` whose bounds RSS needs and the settings
    /// do not give: a lateral speed or acceleration bound, and the hardest
    /// it may brake.
    pub fn check(&self, kind: RoadUserKind) -> Result<(), Error> {
        if kind == RoadUserKind::Static {
            return Ok(());
        }
        let bounds = self.of(kind);
        let name = kind.name();
        if bounds.lateral().is_none() {
            return Err(Error::new(format!(
                "a {name} is in view and road_users gives neither \
                 {name}_lateral_speed_max_mps nor {name}_lateral_accel_max_mps2: how it \
                 may move sideways is the scenario's to bound (its ODD, or the document)"
            )));
        }
        if bounds.decel_max_mps2.is_none() {
            return Err(Error::new(format!(
                "a {name} is in view and road_users gives no {name}_decel_max_mps2: how \
                 hard it may brake is the scenario's to bound (its ODD, or the document)"
            )));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), Error> {
        for kind in RoadUserKind::ALL {
            let b = self.of(kind);
            let name = kind.name();
            for (field, value, zero_ok) in [
                ("lateral_speed_max_mps", b.lateral.speed_max_mps, true),
                ("lateral_accel_max_mps2", b.lateral.accel_max_mps2, true),
                ("lateral_decel_mps2", b.lateral.decel_mps2, false),
                ("accel_max_mps2", b.accel_max_mps2, true),
                ("decel_max_mps2", b.decel_max_mps2, false),
            ] {
                if let Some(v) = value {
                    if !v.is_finite() || v < 0.0 || (!zero_ok && v == 0.0) {
                        return Err(Error::new(format!(
                            "{name}_{field} must be finite and {}, got {}",
                            if zero_ok { "not negative" } else { "positive" },
                            py_float(v)
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// How far a road user moving sideways at `toward_mps` towards the other
/// (negative: away) can come towards it, m, accelerating at `accel_mps2`
/// towards it for `response_s` and then braking its sideways motion at
/// `brake_mps2`: the ego's own share, its bounds its `max_lat_accel_mps2`.
pub fn lateral_travel_m(toward_mps: f64, accel_mps2: f64, brake_mps2: f64, response_s: f64) -> f64 {
    let after = toward_mps + response_s * accel_mps2;
    toward_mps * response_s
        + 0.5 * accel_mps2 * response_s * response_s
        + after * after.abs() / (2.0 * brake_mps2)
}

/// How long the ego takes, after the response, to have braked out its
/// sideways motion towards the other ([`lateral_travel_m`]), s: how long
/// past the response the lateral check spans, for a road user with no
/// lateral braking given ([`Lateral::travel_m`]).
pub fn lateral_stop_s(toward_mps: f64, accel_mps2: f64, brake_mps2: f64, response_s: f64) -> f64 {
    (toward_mps + response_s * accel_mps2).max(0.0) / brake_mps2
}

/// The RSS lateral safe distance between two road users, beyond the
/// fluctuation margin (Shalev-Shwartz, Shammah & Shashua 2017, Definition
/// 4), m: what each can come towards the other, the two summed, and no
/// less than 0.
pub fn rss_lateral_m(ego: f64, other: f64) -> f64 {
    (ego + other).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lateral(speed: Option<f64>, accel: Option<f64>, decel: Option<f64>) -> Lateral {
        Lateral {
            speed_max_mps: speed,
            accel_max_mps2: accel,
            decel_mps2: decel,
        }
    }

    #[test]
    fn two_at_rest_need_what_each_can_close_in_the_response_and_brake_out() {
        // a rho^2/2 + (a rho)^2 / 2b each: 0.125 + 0.125 at 1 m/s^2, 0.5 s.
        let each = lateral_travel_m(0.0, 1.0, 1.0, 0.5);
        assert!((each - 0.25).abs() < 1e-12);
        let other = lateral(None, Some(1.0), Some(1.0)).travel_m(0.0, 0.5, 9.0);
        assert!((other - 0.25).abs() < 1e-12);
        assert!((rss_lateral_m(each, other) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_static_obstacle_needs_no_bounds_and_moves_nowhere() {
        // No setting gives them, and none is asked for.
        let users = RoadUsers::default();
        users.check(RoadUserKind::Static).unwrap();
        assert!(users.check(RoadUserKind::Vehicle).is_err());
        users.validate().unwrap();
        let b = users.of(RoadUserKind::Static);
        let lateral = b.lateral().expect("bounded: it does not move sideways");
        assert_eq!(lateral.travel_m(0.0, 0.5, 3.0), 0.0);
        assert_eq!(b.accel_max_mps2, Some(0.0));
        // The worst a lead may do: stop at once, as it has.
        assert_eq!(b.decel_max_mps2, None);
        assert_eq!(RoadUserKind::Static.name(), "static");
    }

    #[test]
    fn a_speed_bound_alone_moves_at_it_through_the_response_and_beyond() {
        // 1.8 m/s (R157), 0.5 s: 0.9 m in the response; braked out at
        // 1 m/s^2, 1.62 m more; with no braking given, on at 1.8 m/s for
        // what the check spans beyond (2 s here).
        let b = lateral(Some(1.8), None, Some(1.0));
        assert!((b.travel_m(0.0, 0.5, 3.0) - (0.9 + 1.62)).abs() < 1e-12);
        let b = lateral(Some(1.8), None, None);
        assert!((b.travel_m(0.0, 0.5, 2.0) - (0.9 + 3.6)).abs() < 1e-12);
        assert!((b.travel_m(0.0, 0.5, 0.0) - 0.9).abs() < 1e-12);
    }

    #[test]
    fn an_accel_bound_ramps_up_to_the_speed_bound() {
        // From rest at 2 m/s^2 for 0.5 s: 0.25 m, at 1 m/s, braked out at
        // 1 m/s^2: 0.5 m more.
        let b = lateral(None, Some(2.0), Some(1.0));
        assert!((b.travel_m(0.0, 0.5, 3.0) - 0.75).abs() < 1e-12);
        // Capped at 0.6 m/s after 0.3 s: 0.09 + 0.12 in the response, then
        // 0.18 braking out.
        let b = lateral(Some(0.6), Some(2.0), Some(1.0));
        assert!((b.travel_m(0.0, 0.5, 3.0) - (0.21 + 0.18)).abs() < 1e-12);
    }

    #[test]
    fn one_moving_away_is_credited_with_the_way_it_goes_on() {
        // 1 m/s away, accelerating towards at 1 m/s^2 for 0.5 s: -0.5 +
        // 0.125 over the response, then -(0.5)^2/2 braking out.
        let away = lateral(None, Some(1.0), Some(1.0)).travel_m(-1.0, 0.5, 0.0);
        assert!((away - (-0.5 + 0.125 - 0.125)).abs() < 1e-12);
        assert_eq!(rss_lateral_m(away, 0.0), 0.0);
    }

    #[test]
    fn a_kind_without_bounds_is_refused() {
        let mut users = RoadUsers::default();
        assert!(users.check(RoadUserKind::Vehicle).is_err());
        users.vehicle_lateral_speed_max_mps = Some(1.8);
        assert!(users.check(RoadUserKind::Vehicle).is_err());
        users.vehicle_decel_max_mps2 = Some(6.0);
        users.check(RoadUserKind::Vehicle).unwrap();
        assert!(users.check(RoadUserKind::Pedestrian).is_err());
        users.pedestrian_lateral_accel_max_mps2 = Some(1.0);
        users.pedestrian_decel_max_mps2 = Some(2.0);
        users.check(RoadUserKind::Pedestrian).unwrap();
        users.validate().unwrap();
        users.vehicle_lateral_decel_mps2 = Some(0.0);
        assert!(users.validate().is_err());
    }
}
