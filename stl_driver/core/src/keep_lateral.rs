//! A requirement's least sideways gap from a kind of road user while the ego
//! is abreast of it, or else a speed the ego keeps under (`keep_lateral`).
//!
//! Some rules ask a driver either to keep a gap beside a road user or, where
//! it cannot, to go slowly: Japan's Road Traffic Act art. 18(3) asks a
//! vehicle passing a cyclist to keep a sufficient interval, or else to go
//! at a safe speed for the interval it has, and the National Police
//! Agency's guidance puts that at about 1 m, or else 20 to 30 km/h.
//! The values are the scenario's -- its specification, as its requirements
//! map them -- never the driver's: there are no defaults, and a kind with
//! none has no rule.
//!
//! The ego keeps the gap where it already has it; where it does not, and a
//! road user of that kind will be abreast of it within the horizon --
//! coming up from behind faster than the ego goes, or being caught up by
//! the ego, each its own rule ([`KeepFrom`]) -- the plans are held under the speed
//! from where the ego would be when it comes abreast ([`zone`]), a hard
//! [`SpeedZone`] as a turn's law cap is.

use serde::{Deserialize, Serialize};

use crate::config::py_float;
use crate::frenet::{RouteTable, P2};
use crate::passing::VehicleBox;
use crate::road_users::RoadUserKind;
use crate::rollout::SpeedZone;
use crate::Error;

/// How a road user comes abreast of the ego: up from behind, faster along
/// the route than the ego, or caught up by the ego, slower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeepFrom {
    Behind,
    Ahead,
}

impl KeepFrom {
    pub const ALL: [KeepFrom; 2] = [KeepFrom::Behind, KeepFrom::Ahead];

    pub fn name(self) -> &'static str {
        match self {
            KeepFrom::Behind => "behind",
            KeepFrom::Ahead => "ahead",
        }
    }
}

/// One rule: keep `gap_m` edge to edge sideways while abreast of a road
/// user, or go no faster than `or_speed_mps`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepRule {
    pub gap_m: f64,
    pub or_speed_mps: f64,
}

/// The rules, flat, as a settings file names them: `<kind>_<from>_gap_m`
/// and `<kind>_<from>_or_speed_mps`, for `vehicle`, `bicycle`,
/// `motorcycle` and `pedestrian`, coming abreast from `behind` or `ahead`
/// ([`KeepFrom`]). All `None` by default: no rule. A rule given its gap is
/// given its speed, and the other way round.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KeepLateral {
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_behind_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_behind_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_ahead_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub vehicle_ahead_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_behind_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_behind_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_ahead_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub bicycle_ahead_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_behind_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_behind_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_ahead_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub motorcycle_ahead_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_behind_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_behind_or_speed_mps: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_ahead_gap_m: Option<f64>,
    #[serde(with = "crate::jsonf::opt")]
    pub pedestrian_ahead_or_speed_mps: Option<f64>,
}

impl KeepLateral {
    fn fields(&self, kind: RoadUserKind, from: KeepFrom) -> (Option<f64>, Option<f64>) {
        let s = self;
        match (kind, from) {
            (RoadUserKind::Vehicle, KeepFrom::Behind) => {
                (s.vehicle_behind_gap_m, s.vehicle_behind_or_speed_mps)
            }
            (RoadUserKind::Vehicle, KeepFrom::Ahead) => {
                (s.vehicle_ahead_gap_m, s.vehicle_ahead_or_speed_mps)
            }
            (RoadUserKind::Bicycle, KeepFrom::Behind) => {
                (s.bicycle_behind_gap_m, s.bicycle_behind_or_speed_mps)
            }
            (RoadUserKind::Bicycle, KeepFrom::Ahead) => {
                (s.bicycle_ahead_gap_m, s.bicycle_ahead_or_speed_mps)
            }
            (RoadUserKind::Motorcycle, KeepFrom::Behind) => {
                (s.motorcycle_behind_gap_m, s.motorcycle_behind_or_speed_mps)
            }
            (RoadUserKind::Motorcycle, KeepFrom::Ahead) => {
                (s.motorcycle_ahead_gap_m, s.motorcycle_ahead_or_speed_mps)
            }
            (RoadUserKind::Pedestrian, KeepFrom::Behind) => {
                (s.pedestrian_behind_gap_m, s.pedestrian_behind_or_speed_mps)
            }
            (RoadUserKind::Pedestrian, KeepFrom::Ahead) => {
                (s.pedestrian_ahead_gap_m, s.pedestrian_ahead_or_speed_mps)
            }
            // It does not come abreast: the ego comes by it, as by any
            // obstacle, with the clearance every box keeps.
            (RoadUserKind::Static, _) => (None, None),
        }
    }

    /// The rule for `kind` coming abreast `from`, if the settings give one.
    pub fn rule(&self, kind: RoadUserKind, from: KeepFrom) -> Option<KeepRule> {
        match self.fields(kind, from) {
            (Some(gap_m), Some(or_speed_mps)) => Some(KeepRule {
                gap_m,
                or_speed_mps,
            }),
            _ => None,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        for kind in RoadUserKind::ALL {
            for from in KeepFrom::ALL {
                let name = format!("{}_{}", kind.name(), from.name());
                let (gap, speed) = self.fields(kind, from);
                if gap.is_some() != speed.is_some() {
                    return Err(Error::new(format!(
                        "keep_lateral gives half of a rule: {name}_gap_m and \
                         {name}_or_speed_mps go together"
                    )));
                }
                for (field, value) in [("gap_m", gap), ("or_speed_mps", speed)] {
                    if let Some(v) = value {
                        if !v.is_finite() || v <= 0.0 {
                            return Err(Error::new(format!(
                                "{name}_{field} must be finite and positive, got {}",
                                py_float(v)
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// The ego as [`zone`] reads it: its rig's station and offset on the route,
/// its speed along it, its rig origin to its bumpers and half its width, m.
#[derive(Clone, Copy, Debug)]
pub struct EgoAlong {
    pub station_m: f64,
    pub offset_m: f64,
    pub speed_mps: f64,
    pub front_m: f64,
    pub rear_m: f64,
    pub half_width_m: f64,
}

/// How far along the route the ego goes in `t_s`, braking from its speed at
/// `decel_mps2` to `cap_mps` and holding that: as the plans the zone holds
/// to drive, at their least braking, m.
fn capped_travel_m(ego: &EgoAlong, cap_mps: f64, decel_mps2: f64, t_s: f64) -> f64 {
    let v0 = ego.speed_mps.max(0.0);
    if v0 <= cap_mps {
        return v0 * t_s;
    }
    let braking_s = (v0 - cap_mps) / decel_mps2;
    if t_s <= braking_s {
        v0 * t_s - 0.5 * decel_mps2 * t_s * t_s
    } else {
        0.5 * (v0 + cap_mps) * braking_s + cap_mps * (t_s - braking_s)
    }
}

/// How far ahead along the route the ego is when a road user whose box spans
/// `along` (rear, front, relative to the ego's rig) and goes on at
/// `along_mps` first comes abreast of the ego's box (`-rear_m` to
/// `front_m`), looked for every `step_s` over `horizon_s`, the ego going as
/// [`capped_travel_m`] has it: `None` if not within the horizon.
fn abreast_at_m(
    along: (f64, f64),
    along_mps: f64,
    ego: &EgoAlong,
    cap_mps: f64,
    decel_mps2: f64,
    horizon_s: f64,
    step_s: f64,
) -> Option<f64> {
    let n = (horizon_s / step_s).ceil() as usize;
    (0..=n).find_map(|i| {
        let t = (i as f64 * step_s).min(horizon_s);
        let travel = capped_travel_m(ego, cap_mps, decel_mps2, t);
        let moved = along_mps * t - travel;
        (along.0 + moved < ego.front_m && along.1 + moved > -ego.rear_m).then_some(travel)
    })
}

/// The hard speed zone `keep_lateral` holds the plans to this step, if any
/// road user of a kind with a rule will be abreast of the ego within
/// `horizon_s` with less than its gap: from where the ego, braking to the
/// rule's speed at `decel_mps2`, would be when the first comes abreast
/// ([`abreast_at_m`], every `step_s`), on along the route, at the lowest of
/// their speeds; braked into at `decel_mps2`. Each road user
/// is read from its box in the rig frame (`boxes`) and its velocity there
/// (`velocities`); its sideways gap is its box's, across the route, from
/// the ego's, now.
#[allow(clippy::too_many_arguments)]
pub fn zone(
    rules: &KeepLateral,
    boxes: &[VehicleBox],
    velocities: &[P2],
    table: &RouteTable,
    ego: &EgoAlong,
    horizon_s: f64,
    step_s: f64,
    decel_mps2: f64,
) -> Option<SpeedZone> {
    let mut found: Option<(f64, f64)> = None;
    for (b, v) in boxes.iter().zip(velocities) {
        let (station, offset) = table.project(b.centre);
        let (_, tangent, _) = table.lookup(station);
        // Its box's half extents along the route and across it.
        let along_cos = (b.heading[0] * tangent[0] + b.heading[1] * tangent[1]).abs();
        let along_sin = (b.heading[0] * tangent[1] - b.heading[1] * tangent[0]).abs();
        let half_along = along_cos * b.length_m / 2.0 + along_sin * b.width_m / 2.0;
        let half_across = along_sin * b.length_m / 2.0 + along_cos * b.width_m / 2.0;
        let gap = (offset - ego.offset_m).abs() - half_across - ego.half_width_m;
        let along_mps = v[0] * tangent[0] + v[1] * tangent[1];
        let relative = along_mps - ego.speed_mps;
        let from = if relative > 0.0 {
            KeepFrom::Behind
        } else {
            KeepFrom::Ahead
        };
        let Some(rule) = rules.rule(b.kind, from) else {
            continue;
        };
        if gap >= rule.gap_m {
            continue;
        }
        let centre = station - ego.station_m;
        let Some(at) = abreast_at_m(
            (centre - half_along, centre + half_along),
            along_mps,
            ego,
            rule.or_speed_mps,
            decel_mps2,
            horizon_s,
            step_s,
        ) else {
            continue;
        };
        found = Some(match found {
            None => (at, rule.or_speed_mps),
            Some((a0, s0)) => (a0.min(at), s0.min(rule.or_speed_mps)),
        });
    }
    let (at, speed_mps) = found?;
    Some(SpeedZone {
        from_m: ego.station_m + at,
        to_m: f64::INFINITY,
        speed_mps,
        decel_mps2,
        // A requirement's cap: kept to, not exceeded by the rule's tolerance.
        hard: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules() -> KeepLateral {
        KeepLateral {
            bicycle_behind_gap_m: Some(1.0),
            bicycle_behind_or_speed_mps: Some(5.0),
            ..KeepLateral::default()
        }
    }

    fn cyclist(x: f64, y: f64) -> VehicleBox {
        VehicleBox {
            centre: [x, y],
            heading: [1.0, 0.0],
            speed_mps: 0.0,
            length_m: 1.8,
            width_m: 0.6,
            heading_unknown: false,
            kind: RoadUserKind::Bicycle,
        }
    }

    /// The rig at the table's station of the origin.
    const AT: f64 = 51.0;

    fn ego(speed_mps: f64) -> EgoAlong {
        EgoAlong {
            station_m: AT,
            offset_m: 0.0,
            speed_mps,
            front_m: 5.0,
            rear_m: 1.5,
            half_width_m: 1.25,
        }
    }

    fn table() -> RouteTable {
        let route: Vec<P2> = (0..80).map(|i| [i as f64, 0.0]).collect();
        RouteTable::build(&route, 1.0, 100.0, 50.0).unwrap()
    }

    fn zone_of(b: VehicleBox, v: P2) -> Option<SpeedZone> {
        zone(&rules(), &[b], &[v], &table(), &ego(2.0), 6.0, 0.1, 1.0)
    }

    /// A cyclist coming up 10 m behind at 6 m/s on an ego at 2 m/s, 0.5 m
    /// beside its box: abreast once its front is past the ego's rear,
    /// (10 - 1.5 - 0.9) / 4 = 1.9 s on, looked for at 2.0 s, so the ego is
    /// held under 5 m/s from 4.0 m ahead on. With 1.0 m beside it, it is
    /// not; nor is one the ego catches up, the rule being for those from
    /// behind; nor one that does not come abreast within the horizon.
    #[test]
    fn a_cyclist_coming_up_close_beside_caps_the_speed() {
        let close = cyclist(-10.0, 1.25 + 0.3 + 0.5);
        let z = zone_of(close, [6.0, 0.0]).unwrap();
        assert_eq!(table().project([0.0, 0.0]).0, AT);
        assert!((z.from_m - AT - 4.0).abs() < 1e-9, "{z:?}");
        assert_eq!(z.speed_mps, 5.0);
        assert!(z.hard && z.to_m.is_infinite());
        assert!(zone_of(cyclist(-10.0, 1.25 + 0.3 + 1.0), [6.0, 0.0]).is_none());
        assert!(zone_of(cyclist(10.0, 1.25 + 0.3 + 0.5), [1.0, 0.0]).is_none());
        assert!(zone_of(cyclist(-40.0, 1.25 + 0.3 + 0.5), [6.0, 0.0]).is_none());
        // Already abreast: from where the ego is.
        let z = zone_of(cyclist(1.0, -(1.25 + 0.3 + 0.2)), [4.0, 0.0]).unwrap();
        assert_eq!(z.from_m, AT);
    }

    /// An ego faster than the rule's speed is reckoned braking to it: at
    /// 8 m/s braking at 1 m/s^2 to 5 m/s, it covers 7.5 m in 1 s and
    /// 19.5 + 5 = 24.5 m in 4 s -- and a cyclist 10 m behind at 9 m/s comes
    /// abreast of it within the horizon, as it would not of an ego going on
    /// at 8 m/s.
    #[test]
    fn the_ego_is_reckoned_slowing_to_the_rules_speed() {
        let fast = EgoAlong {
            speed_mps: 8.0,
            ..ego(8.0)
        };
        assert!((capped_travel_m(&fast, 5.0, 1.0, 1.0) - 7.5).abs() < 1e-12);
        assert!((capped_travel_m(&fast, 5.0, 1.0, 4.0) - 24.5).abs() < 1e-12);
        let c = cyclist(-10.0, 1.25 + 0.3 + 0.5);
        let braking = abreast_at_m((-10.9, -9.1), 9.0, &fast, 5.0, 1.0, 6.0, 0.1).unwrap();
        // Going on at 8 m/s, it gains 1 m/s and is not abreast in 6 s.
        assert!(abreast_at_m((-10.9, -9.1), 9.0, &fast, 8.0, 1.0, 6.0, 0.1).is_none());
        let z = zone(
            &rules(),
            &[c],
            &[[9.0, 0.0]],
            &table(),
            &fast,
            6.0,
            0.1,
            1.0,
        )
        .unwrap();
        assert!((z.from_m - AT - braking).abs() < 1e-9);
    }

    /// A kind with no rule has none; a rule is given whole or not at all.
    #[test]
    fn a_rule_is_the_scenarios_and_whole() {
        let mut car = cyclist(-10.0, 2.0);
        car.kind = RoadUserKind::Vehicle;
        assert!(zone_of(car, [6.0, 0.0]).is_none());
        assert!(KeepLateral::default().validate().is_ok());
        assert!(rules().validate().is_ok());
        let part = KeepLateral {
            bicycle_behind_or_speed_mps: None,
            ..rules()
        };
        assert!(part.validate().is_err());
        let zero = KeepLateral {
            bicycle_behind_or_speed_mps: Some(0.0),
            ..rules()
        };
        assert!(zero.validate().is_err());
    }
}
