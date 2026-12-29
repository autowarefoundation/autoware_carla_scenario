//! How the ego's wheels answer the steer, and so how tight, and how fast,
//! a path it drives may bend (`StlDriverConfig::steering`).
//!
//! The steering is the vehicle's, read off its physics control as it runs
//! -- never the driver's: there are no defaults. No driver drives an ego
//! whose steering is not given ([`crate::StlDriverConfig::check_ego`], at
//! [`crate::StlDriver::new`]; a session refuses it the same way,
//! `stl_driver.config.STLDriverConfig.check_ego`). A config may hold none
//! -- a policy's does until a session lends it one -- and is checked but
//! not driven by ([`crate::StlDriver::check_rules`]).
//!
//! The model is mini-carla's (typesafe_carla `1.7.0-20261221`), which steers
//! a vehicle as Chaos does:
//!
//! * the `[-1, 1]` steer the vehicle is given is followed at a rate, one
//!   while its magnitude grows or it leaves 0 and another while it falls
//!   back (`STEERING_RATE`, `simulator/src/world.rs:128`;
//!   `interp_input`, `world.rs:143-148`): `input_rate_rise_per_s` and
//!   `input_rate_fall_per_s`;
//! * the wheels are at that input times the front wheels' `max_steer_angle`
//!   (`lock_rad`) times the blueprint's `steering_curve` (`curve`) at the
//!   speed, at once (`world.rs:617-622`, `641`, `687-688`; the curve,
//!   `simulator/src/powertrain.rs:262-275`);
//! * and the vehicle turns on them as a kinematic bicycle of its wheelbase
//!   (`wheelbase_m`; `world.rs:713-715`).
//!
//! So no wheel turns past `lock * authority(v)`, and the curvature
//! `tan(delta) / L` is no more than [`Plant::max_curvature_at`]. And the
//! wheel angle changes no faster than `rate * lock * authority(v)` rad/s;
//! the curvature changes as `delta' / (L cos^2 delta)`, which is least --
//! `delta' / L` -- going straight, where a path sets out bending:
//! [`Plant::curvature_rate_at`], at the rising rate while `|k|` grows and
//! the falling one while it shrinks.

use serde::{Deserialize, Serialize};

use crate::config::py_float;
use crate::Error;

/// The ego's steering as its physics control gives it: all `None` by
/// default, the driver has none of its own; given, all of it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Steering {
    /// The front wheels' `max_steer_angle`, rad: the wheel angle full steer
    /// gives where the steering curve is 1.
    #[serde(with = "crate::jsonf::opt")]
    pub lock_rad: Option<f64>,
    /// Front axle to rear, m.
    #[serde(with = "crate::jsonf::opt")]
    pub wheelbase_m: Option<f64>,
    /// The `steering_curve`: `[km/h, share of the lock]`, in increasing
    /// speed (two points at one speed: the later one holds from there on).
    pub curve: Option<Vec<[f64; 2]>>,
    /// How fast the steer input may grow, or leave 0, /s of the `[-1, 1]`
    /// steer.
    #[serde(with = "crate::jsonf::opt")]
    pub input_rate_rise_per_s: Option<f64>,
    /// How fast it may fall back towards 0, /s.
    #[serde(with = "crate::jsonf::opt")]
    pub input_rate_fall_per_s: Option<f64>,
}

/// [`Steering`] given in full.
#[derive(Clone, Debug, PartialEq)]
pub struct Plant {
    pub lock_rad: f64,
    pub wheelbase_m: f64,
    pub curve: Vec<[f64; 2]>,
    pub input_rate_rise_per_s: f64,
    pub input_rate_fall_per_s: f64,
}

impl Steering {
    /// The settings not given, by name.
    pub fn missing(&self) -> Vec<&'static str> {
        [
            ("lock_rad", self.lock_rad.is_none()),
            ("wheelbase_m", self.wheelbase_m.is_none()),
            ("curve", self.curve.is_none()),
            (
                "input_rate_rise_per_s",
                self.input_rate_rise_per_s.is_none(),
            ),
            (
                "input_rate_fall_per_s",
                self.input_rate_fall_per_s.is_none(),
            ),
        ]
        .into_iter()
        .filter_map(|(name, absent)| absent.then_some(name))
        .collect()
    }

    /// The steering, if all of it is given.
    pub fn plant(&self) -> Option<Plant> {
        Some(Plant {
            lock_rad: self.lock_rad?,
            wheelbase_m: self.wheelbase_m?,
            curve: self.curve.clone()?,
            input_rate_rise_per_s: self.input_rate_rise_per_s?,
            input_rate_fall_per_s: self.input_rate_fall_per_s?,
        })
    }

    pub fn validate(&self) -> Result<(), Error> {
        let missing = self.missing();
        if !missing.is_empty() && missing.len() < 5 {
            return Err(Error::new(format!(
                "steering is the vehicle's, given all or not at all: {} not given",
                missing.join(", ")
            )));
        }
        for (name, value) in [
            ("lock_rad", self.lock_rad),
            ("wheelbase_m", self.wheelbase_m),
            ("input_rate_rise_per_s", self.input_rate_rise_per_s),
            ("input_rate_fall_per_s", self.input_rate_fall_per_s),
        ] {
            if let Some(v) = value {
                if !(v.is_finite() && v > 0.0) {
                    return Err(Error::new(format!(
                        "{name} must be finite and positive, got {}",
                        py_float(v)
                    )));
                }
            }
        }
        if let Some(lock) = self.lock_rad {
            if lock >= std::f64::consts::FRAC_PI_2 {
                return Err(Error::new(format!(
                    "lock_rad must be short of a right angle, got {}",
                    py_float(lock)
                )));
            }
        }
        let mut last = f64::NEG_INFINITY;
        for [kmh, share] in self.curve.iter().flatten() {
            if !(kmh.is_finite() && *kmh >= last && *share > 0.0 && *share <= 1.0) {
                return Err(Error::new(format!(
                    "curve must be [km/h, share] in increasing speed, each share in (0, 1], \
                     got [{}, {}]",
                    py_float(*kmh),
                    py_float(*share)
                )));
            }
            last = *kmh;
        }
        Ok(())
    }
}

impl Plant {
    /// The share of the lock the wheels have at `speed_mps`: the curve at
    /// the speed in km/h, held beyond its ends, linear between points, a
    /// point at the same speed as the one before it skipped
    /// (`Powertrain::steer_authority`, `powertrain.rs:262-275`); 1 with no
    /// curve.
    pub fn authority(&self, speed_mps: f64) -> f64 {
        let c = &self.curve;
        let kmh = speed_mps.abs() * 3.6;
        let Some(first) = c.first() else {
            return 1.0;
        };
        if kmh <= first[0] {
            return first[1];
        }
        for w in c.windows(2) {
            if kmh <= w[1][0] && w[1][0] > w[0][0] {
                return w[0][1] + (w[1][1] - w[0][1]) * (kmh - w[0][0]) / (w[1][0] - w[0][0]);
            }
        }
        c[c.len() - 1][1]
    }

    /// The least [`Plant::authority`] at any speed between `a_mps` and
    /// `b_mps`: at an end or at a point of the curve between them, the curve
    /// being linear in between.
    pub fn least_authority(&self, a_mps: f64, b_mps: f64) -> f64 {
        let (lo, hi) = (a_mps.abs().min(b_mps.abs()), a_mps.abs().max(b_mps.abs()));
        self.curve
            .iter()
            .map(|p| p[0] / 3.6)
            .filter(|v| *v > lo && *v < hi)
            .chain([lo, hi])
            .map(|v| self.authority(v))
            .fold(f64::INFINITY, f64::min)
    }

    /// The tightest the ego can turn at `speed_mps`, 1/m:
    /// `tan(lock * authority(v)) / L`.
    pub fn max_curvature_at(&self, speed_mps: f64) -> f64 {
        (self.lock_rad * self.authority(speed_mps)).tan() / self.wheelbase_m
    }

    /// How fast the curvature can change with the share of the lock the
    /// wheels have being `authority`, 1/(m s): `rate * lock * authority /
    /// L`, at the rising rate if `growing` (`|k|` grows, or leaves 0), else
    /// the falling one.
    pub fn curvature_rate(&self, authority: f64, growing: bool) -> f64 {
        let rate = if growing {
            self.input_rate_rise_per_s
        } else {
            self.input_rate_fall_per_s
        };
        rate * self.lock_rad * authority / self.wheelbase_m
    }

    /// [`Plant::curvature_rate`] at `speed_mps`.
    pub fn curvature_rate_at(&self, speed_mps: f64, growing: bool) -> f64 {
        self.curvature_rate(self.authority(speed_mps), growing)
    }

    /// The curvatures the ego can reach from `curve0` in `dt_s` at
    /// `speed_mps`: away from 0 at the rising rate, towards it at the
    /// falling one, and on past it at the rising one again.
    pub fn reachable(&self, curve0: f64, speed_mps: f64, dt_s: f64) -> (f64, f64) {
        let rise = self.curvature_rate_at(speed_mps, true) * dt_s;
        let fall = self.curvature_rate_at(speed_mps, false);
        // Moving back towards 0, then past it.
        let back = |k: f64| -> f64 {
            let to_zero = k.abs() / fall;
            if to_zero >= dt_s {
                k - k.signum() * fall * dt_s
            } else {
                -k.signum() * self.curvature_rate_at(speed_mps, true) * (dt_s - to_zero)
            }
        };
        if curve0 > 0.0 {
            (back(curve0), curve0 + rise)
        } else if curve0 < 0.0 {
            (curve0 - rise, back(curve0))
        } else {
            (-rise, rise)
        }
    }
}

/// The tightest the ego may turn at `speed_mps`, 1/m: the less of the
/// specification's bound `spec_per_m` and the wheels' at the speed
/// (`plant`, [`Plant::max_curvature_at`]); infinite with neither given.
pub fn max_curvature_at(spec_per_m: Option<f64>, plant: Option<&Plant>, speed_mps: f64) -> f64 {
    let spec = spec_per_m.unwrap_or(f64::INFINITY);
    let wheels = plant.map_or(f64::INFINITY, |p| p.max_curvature_at(speed_mps));
    spec.min(wheels)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up vehicle: a 40 deg lock, a 3 m wheelbase, a curve to half
    /// the lock at 50 km/h.
    pub fn made_up() -> Steering {
        Steering {
            lock_rad: Some(40f64.to_radians()),
            wheelbase_m: Some(3.0),
            curve: Some(vec![[0.0, 1.0], [50.0, 0.5], [50.0, 0.5]]),
            input_rate_rise_per_s: Some(2.0),
            input_rate_fall_per_s: Some(4.0),
        }
    }

    #[test]
    fn the_authority_is_mini_carlas() {
        let p = made_up().plant().unwrap();
        assert_eq!(p.authority(0.0), 1.0);
        assert!((p.authority(25.0 / 3.6) - 0.75).abs() < 1e-12);
        assert!((p.authority(80.0 / 3.6) - 0.5).abs() < 1e-12);
        assert!((p.least_authority(0.0, 30.0) - 0.5).abs() < 1e-12);
        assert!((p.least_authority(0.0, 25.0 / 3.6) - 0.75).abs() < 1e-12);
        let none = Plant {
            curve: Vec::new(),
            ..p
        };
        assert_eq!(none.authority(30.0), 1.0);
    }

    #[test]
    fn the_bounds_are_the_wheels() {
        let p = made_up().plant().unwrap();
        let lock = 40f64.to_radians();
        assert!((p.max_curvature_at(0.0) - lock.tan() / 3.0).abs() < 1e-12);
        assert!((p.max_curvature_at(25.0 / 3.6) - (0.75 * lock).tan() / 3.0).abs() < 1e-12);
        assert!((p.curvature_rate_at(0.0, true) - 2.0 * lock / 3.0).abs() < 1e-12);
        assert!((p.curvature_rate_at(0.0, false) - 4.0 * lock / 3.0).abs() < 1e-12);
    }

    #[test]
    fn it_reaches_away_from_zero_slower_than_back() {
        let p = made_up().plant().unwrap();
        let (rise, fall) = (
            p.curvature_rate_at(0.0, true),
            p.curvature_rate_at(0.0, false),
        );
        let (lo, hi) = p.reachable(0.1, 0.0, 0.01);
        assert!((hi - (0.1 + rise * 0.01)).abs() < 1e-12);
        assert!((lo - (0.1 - fall * 0.01)).abs() < 1e-12);
        // Back through 0 and on at the rising rate.
        let k0 = fall * 0.005;
        let (lo, _) = p.reachable(k0, 0.0, 0.01);
        assert!((lo + rise * 0.005).abs() < 1e-12);
        let (lo, hi) = p.reachable(-0.1, 0.0, 0.01);
        assert!((lo + 0.1 + rise * 0.01).abs() < 1e-12 && (hi + 0.1 - fall * 0.01).abs() < 1e-12);
    }

    #[test]
    fn it_is_given_all_or_not_at_all() {
        Steering::default().validate().unwrap();
        assert_eq!(Steering::default().missing().len(), 5);
        made_up().validate().unwrap();
        let part = Steering {
            curve: None,
            ..made_up()
        };
        assert!(part
            .validate()
            .unwrap_err()
            .to_string()
            .contains("curve not given"));
        let wrong = Steering {
            curve: Some(vec![[20.0, 1.0], [10.0, 0.5]]),
            ..made_up()
        };
        assert!(wrong.validate().is_err());
    }
}
