//! Stopping at a stop line no traffic light governs (`stop_sign`): a stop
//! sign's or a road marking's. The vehicle comes to a full stop with its
//! front at or before the line, stands for `dwell_s`, and then goes on as at
//! any junction, the line done with; see `docs/RULES.md`, `stop_at_stop_line`.
//! A detection area's line is read with its kind and not stopped at: Autoware
//! stops there only for an obstacle in the area, which the collision rules
//! already keep clear of.

use serde::{Deserialize, Serialize};

use crate::config::{py_float, StlDriverConfig};
use crate::frenet::{dist, RouteTable, P2};
use crate::perception::{stop_short_of, TrafficLight, SAME_STOP_LINE_M};
use crate::Error;

/// The settings of stopping at a stop line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StopSign {
    /// How long the vehicle stands at the line before it goes on, s.
    #[serde(with = "crate::jsonf::num")]
    pub dwell_s: f64,
    /// The speed at or under which it stands, m/s: the scenario conditions'
    /// standstill (`STANDSTILL_SPEED_MPS` in autoware_carla_scenario).
    #[serde(with = "crate::jsonf::num")]
    pub standstill_mps: f64,
    /// How far short of where it stops for the line (`stop_line_margin_m`
    /// before it) a standstill still counts as at the line, m: one further
    /// back -- behind a vehicle queueing at it -- does not, and the vehicle
    /// moves up and stops again.
    #[serde(with = "crate::jsonf::num")]
    pub at_line_m: f64,
}

impl Default for StopSign {
    fn default() -> Self {
        StopSign {
            dwell_s: 1.0,
            standstill_mps: 0.1,
            at_line_m: 2.0,
        }
    }
}

impl StopSign {
    pub fn validate(&self) -> Result<(), Error> {
        for (name, value, positive) in [
            ("dwell_s", self.dwell_s, false),
            ("standstill_mps", self.standstill_mps, true),
            ("at_line_m", self.at_line_m, false),
        ] {
            let bad = !value.is_finite() || value < 0.0 || (positive && value == 0.0);
            if bad {
                let must = if positive {
                    "positive"
                } else {
                    "finite and not negative"
                };
                return Err(Error::new(format!(
                    "{name} must be {must}, got {}",
                    py_float(value)
                )));
            }
        }
        Ok(())
    }
}

/// What put a stop line no light governs on the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopLineKind {
    /// A stop sign's line: stopped at.
    StopSign,
    /// A stop line painted on the road: stopped at.
    RoadMarking,
    /// A detection area's line: not stopped at (the module docs say why).
    DetectionArea,
}

impl StopLineKind {
    /// Whether the vehicle stops and stands at a line of this kind.
    pub fn stops(self) -> bool {
        matches!(self, StopLineKind::StopSign | StopLineKind::RoadMarking)
    }
}

/// A stop line the route crosses, as the policy reads it off the map: how
/// far along the published route, from its first point, the route crosses
/// it, where, in the local frame, and what kind of line it is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StopLineObservation {
    pub route_m: f64,
    pub position: P2,
    pub kind: StopLineKind,
}

/// What the driver carries of stop lines from one step to the next.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StopSignMemory {
    /// Last step's reading of the line ahead, for its margin.
    pub reading: Option<TrafficLight>,
    /// Since when, us, the ego has stood at that line; `None` while it does
    /// not.
    pub stopped_since_us: Option<i64>,
    /// The line it last stood at for the dwell, local frame: done with while
    /// it is still ahead of the reference point. Any earlier one is behind.
    pub last_stopped: Option<P2>,
}

impl StopSignMemory {
    /// Nothing to stop for: no reading, no wait.
    fn clear(&mut self) -> TrafficLight {
        self.reading = None;
        self.stopped_since_us = None;
        TrafficLight::inactive()
    }
}

/// Where to stop for the stop line ahead (`read_stop_line`), the station and
/// gate `stop_at_stop_line` reads.
///
/// The line is the first of `observed` (in order along the route) of a kind
/// that is stopped at ([`StopLineKind::stops`]) that lies ahead of the
/// reference point and is not the one last stood at. Active from the moment
/// the route is seen to cross it until the ego has stood at it -- at or
/// under `standstill_mps`, within `at_line_m` of where it stops for it --
/// for `dwell_s`; that line is then done with. The stop is placed as a red
/// light's is ([`stop_short_of`]): `stop_line_margin_m` short of the line,
/// which keeps the front of the ego behind it.
#[allow(clippy::too_many_arguments)]
pub fn read_stop_line(
    observed: &[StopLineObservation],
    table: &RouteTable,
    station0_m: f64,
    config: &StlDriverConfig,
    speed_mps: f64,
    accel_mps2: f64,
    time_now_us: i64,
    memory: &mut StopSignMemory,
) -> TrafficLight {
    let settings = &config.stop_sign;
    let done = memory.last_stopped;
    let ahead = observed
        .iter()
        .filter(|o| o.kind.stops())
        .filter(|o| o.route_m.is_finite() && o.position.iter().all(|v| v.is_finite()))
        .map(|o| (table.route_start_m + o.route_m - station0_m, o.position))
        .find(|(distance, xy)| {
            *distance >= 0.0 && done.is_none_or(|d| dist(d, *xy) > SAME_STOP_LINE_M)
        });
    let Some((distance, xy)) = ahead else {
        return memory.clear();
    };
    let reading = stop_short_of(
        distance,
        Some(xy),
        station0_m,
        &config.limits,
        speed_mps,
        accel_mps2,
        memory.reading.as_ref(),
    );
    let at_line =
        speed_mps <= settings.standstill_mps && distance - reading.margin_m <= settings.at_line_m;
    if !at_line {
        memory.stopped_since_us = None;
    } else {
        let since = *memory.stopped_since_us.get_or_insert(time_now_us);
        if (time_now_us - since) as f64 * 1e-6 >= settings.dwell_s - 1e-9 {
            memory.last_stopped = Some(xy);
            return memory.clear();
        }
    }
    memory.reading = Some(reading);
    reading
}

/// How long, s, the ego has stood at the line ahead; 0 while it does not.
pub fn waited_s(memory: &StopSignMemory, time_now_us: i64) -> f64 {
    memory
        .stopped_since_us
        .map_or(0.0, |since| (time_now_us - since) as f64 * 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight() -> RouteTable {
        let xy: Vec<P2> = (0..200).map(|i| [i as f64, 0.0]).collect();
        RouteTable::build(&xy, 1.0, 150.0, 0.0).unwrap()
    }

    fn line_at(route_m: f64) -> StopLineObservation {
        StopLineObservation {
            route_m,
            position: [route_m + 100.0, 50.0],
            kind: StopLineKind::StopSign,
        }
    }

    #[test]
    fn a_line_ahead_is_stopped_at_its_margin() {
        let config = StlDriverConfig::default();
        let mut memory = StopSignMemory::default();
        let reading = read_stop_line(
            &[line_at(30.0)],
            &straight(),
            0.0,
            &config,
            5.0,
            0.0,
            0,
            &mut memory,
        );
        assert!(reading.active);
        assert_eq!(reading.margin_m, config.limits.stop_line_margin_m);
        assert!((reading.stop_station_m - 26.0).abs() < 1e-9);
    }

    #[test]
    fn the_ego_stands_for_the_dwell_and_then_the_line_is_done_with() {
        let config = StlDriverConfig::default();
        let table = straight();
        let mut memory = StopSignMemory::default();
        let line = line_at(30.0);
        // At rest 4.5 m short of the line: the rear axle 0.5 m short of
        // where it stops.
        let step = |memory: &mut StopSignMemory, t_us: i64, speed: f64| {
            read_stop_line(&[line], &table, 25.5, &config, speed, 0.0, t_us, memory)
        };
        assert!(step(&mut memory, 0, 0.05).active);
        assert!(step(&mut memory, 500_000, 0.0).active);
        assert!((waited_s(&memory, 500_000) - 0.5).abs() < 1e-9);
        // Moving again resets the wait.
        assert!(step(&mut memory, 600_000, 0.5).active);
        assert_eq!(memory.stopped_since_us, None);
        assert!(step(&mut memory, 700_000, 0.0).active);
        assert!(step(&mut memory, 1_600_000, 0.0).active);
        assert!(!step(&mut memory, 1_700_000, 0.0).active);
        assert_eq!(memory.last_stopped, Some(line.position));
        // Done with: never stopped at again, though it is still ahead.
        assert!(!step(&mut memory, 1_800_000, 0.0).active);
        assert!(!step(&mut memory, 5_000_000, 0.0).active);
    }

    #[test]
    fn standing_well_short_of_the_line_is_not_stopping_at_it() {
        // Behind a vehicle queueing at the line: 10 m short of it.
        let config = StlDriverConfig::default();
        let mut memory = StopSignMemory::default();
        for k in 0..30 {
            let reading = read_stop_line(
                &[line_at(30.0)],
                &straight(),
                20.0,
                &config,
                0.0,
                0.0,
                k * 100_000,
                &mut memory,
            );
            assert!(reading.active, "step {k}");
        }
        assert_eq!(memory.last_stopped, None);
    }

    #[test]
    fn a_line_behind_or_no_line_is_nothing_to_stop_for() {
        let config = StlDriverConfig::default();
        let mut memory = StopSignMemory::default();
        let behind = read_stop_line(
            &[line_at(10.0)],
            &straight(),
            12.0,
            &config,
            5.0,
            0.0,
            0,
            &mut memory,
        );
        assert!(!behind.active);
        let none = read_stop_line(&[], &straight(), 0.0, &config, 5.0, 0.0, 0, &mut memory);
        assert!(!none.active);
        assert_eq!(none.stop_station_m, f64::INFINITY);
    }

    #[test]
    fn a_detection_area_s_line_is_not_stopped_at() {
        let config = StlDriverConfig::default();
        let mut memory = StopSignMemory::default();
        let area = StopLineObservation {
            kind: StopLineKind::DetectionArea,
            ..line_at(20.0)
        };
        let reading = read_stop_line(&[area], &straight(), 0.0, &config, 5.0, 0.0, 0, &mut memory);
        assert!(!reading.active);
        // A road marking's further on is.
        let marking = StopLineObservation {
            kind: StopLineKind::RoadMarking,
            ..line_at(40.0)
        };
        let reading = read_stop_line(
            &[area, marking],
            &straight(),
            0.0,
            &config,
            5.0,
            0.0,
            0,
            &mut memory,
        );
        assert!((reading.stop_station_m - 36.0).abs() < 1e-9);
    }

    #[test]
    fn the_first_line_ahead_not_done_with_is_the_one_stopped_at() {
        let config = StlDriverConfig::default();
        let lines = [line_at(10.0), line_at(30.0), line_at(60.0)];
        let mut memory = StopSignMemory::default();
        // The first is behind the reference point.
        let reading = read_stop_line(&lines, &straight(), 12.0, &config, 5.0, 0.0, 0, &mut memory);
        assert!((reading.stop_station_m - 26.0).abs() < 1e-9);
        // The second done with: the third.
        memory.last_stopped = Some(lines[1].position);
        let reading = read_stop_line(&lines, &straight(), 27.0, &config, 0.0, 0.0, 0, &mut memory);
        assert!((reading.stop_station_m - 56.0).abs() < 1e-9);
    }

    #[test]
    fn the_settings_are_checked() {
        let bad = StopSign {
            standstill_mps: 0.0,
            ..StopSign::default()
        };
        assert_eq!(
            bad.validate().unwrap_err().message(),
            "standstill_mps must be positive, got 0.0"
        );
        let bad = StopSign {
            dwell_s: -1.0,
            ..StopSign::default()
        };
        assert_eq!(
            bad.validate().unwrap_err().message(),
            "dwell_s must be finite and not negative, got -1.0"
        );
        assert!(StopSign::default().validate().is_ok());
    }
}
