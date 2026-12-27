//! The turn speed cap (`turning.speed_mps`): a speed zone over a turn
//! through a junction; see `docs/RULES.md`, `speed_limit`.

use serde::{Deserialize, Serialize};

use crate::config::{py_float, StlDriverConfig};
use crate::frenet::RouteTable;
use crate::rollout::SpeedZone;
use crate::Error;

/// The settings of the turn speed cap.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Turning {
    /// The most a turn through a junction is taken at, m/s; `None` (the
    /// default) for no cap.
    #[serde(with = "crate::jsonf::opt")]
    pub speed_mps: Option<f64>,
}

impl Turning {
    pub fn validate(&self) -> Result<(), Error> {
        match self.speed_mps {
            Some(speed) if !speed.is_finite() || speed <= 0.0 => Err(Error::new(format!(
                "speed_mps must be positive or None, got {}",
                py_float(speed)
            ))),
            _ => Ok(()),
        }
    }
}

/// The junction ahead, from the map: how far along the published route,
/// from its first point, it starts (0 inside it) and ends, m, and the turn
/// the map says the route makes through it, when it says one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JunctionSpan {
    pub entry_m: f64,
    pub exit_m: f64,
    pub turn: Option<JunctionTurn>,
}

/// The turn a route makes through a junction, as the map tags the lanelets
/// it runs along there (Lanelet2's `turn_direction`): `straight` when every
/// one is straight, else the one other tag they carry.
///
/// Autoware lights an indicator from the tag, not from how far the lane
/// swings: a lane tagged `right` that only bears off to the lane beside
/// (Odaiba has such, a few degrees across a junction 70 m long) is a right
/// turn, and the rules that ask for a right turn's indicator and its speed
/// cap ask for them there too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JunctionTurn {
    Left,
    Right,
    Straight,
}

impl JunctionTurn {
    /// The side it turns to, +1 left and -1 right; `None` for straight.
    pub fn side(self) -> Option<f64> {
        match self {
            JunctionTurn::Left => Some(1.0),
            JunctionTurn::Right => Some(-1.0),
            JunctionTurn::Straight => None,
        }
    }
}

/// Where the ego turns through the junction ahead, as `(from, to)` stations
/// of its rear axle, and whether it is in such a turn (`turning`, kept in
/// the driver's memory).
///
/// A turn is a swing of the route between the junction's entry and its exit
/// of at least `signalling.on_deg`, the swing that lights an indicator, or a
/// left or right turn as the map tags it ([`JunctionTurn`]). The
/// span runs from where the ego's front enters the junction to where its
/// rear axle leaves it. Inside the junction the entry is the ego, so what is
/// left of the swing shrinks as the turn is made: once a turn, it stays one
/// until the ego is out (the indicator goes off earlier, at `off_deg`).
pub fn turn_span(
    config: &StlDriverConfig,
    junction: Option<JunctionSpan>,
    table: &RouteTable,
    turning: &mut bool,
) -> Option<(f64, f64)> {
    turn_span_on(config, junction, table, &[], turning)
}

/// [`turn_span`], with the swing read off `route_xy` (the route as published,
/// rig frame, from the ego) when it has two points or more, else off `table`.
///
/// The table runs only as far as the plan can reach (`route_table_length_m`,
/// some 80 m): past its end it holds its last heading, so across a junction
/// longer than that -- one running straight for most of its length before it
/// bends, as Odaiba's do -- the swing out to the exit read off it is none,
/// and the turn would go uncapped. The published route reaches the exit.
pub fn turn_span_on(
    config: &StlDriverConfig,
    junction: Option<JunctionSpan>,
    table: &RouteTable,
    route_xy: &[[f64; 2]],
    turning: &mut bool,
) -> Option<(f64, f64)> {
    let Some(junction) = junction else {
        *turning = false;
        return None;
    };
    let entry = table.route_start_m + junction.entry_m;
    let exit = table.route_start_m + junction.exit_m;
    let swing_deg = if route_xy.len() >= 2 {
        crate::signalling::swing_between(
            route_xy,
            junction.entry_m,
            junction.exit_m,
            config.signalling.sample_m,
        )
        .abs()
    } else {
        let (a, b) = (table.lookup(entry).1, table.lookup(exit).1);
        (a[0] * b[1] - a[1] * b[0])
            .atan2(a[0] * b[0] + a[1] * b[1])
            .abs()
            .to_degrees()
    };
    let tagged = junction.turn.and_then(JunctionTurn::side).is_some();
    let is_turn = tagged || swing_deg >= config.signalling.on_deg;
    *turning = is_turn || (*turning && junction.entry_m == 0.0);
    turning.then_some((entry - config.limits.ego_front_m(), exit))
}

/// The speed zone over a turn's span ([`turn_span`]) when
/// `turning.speed_mps` caps it.
pub fn turn_zone(config: &StlDriverConfig, span: Option<(f64, f64)>) -> Option<SpeedZone> {
    let (speed_mps, (from_m, to_m)) = (config.turning.speed_mps?, span?);
    Some(SpeedZone {
        from_m,
        to_m,
        speed_mps,
        decel_mps2: config.limits.pace_decel_mps2,
        // A law's cap: kept to, not exceeded by the rule's tolerance.
        hard: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight along x to 60 m, a quarter circle left 20 m long, then
    /// straight along y; the route from its `from`th metre on.
    fn left_turn(from: usize) -> RouteTable {
        let radius = 20.0 / std::f64::consts::FRAC_PI_2;
        let mut xy: Vec<[f64; 2]> = (0..60).map(|i| [i as f64, 0.0]).collect();
        for i in 0..20 {
            let a = i as f64 / radius;
            xy.push([60.0 + radius * a.sin(), radius * (1.0 - a.cos())]);
        }
        xy.extend((0..60).map(|i| [60.0 + radius, radius + i as f64]));
        RouteTable::build(&xy[from..], 1.0, 140.0, 0.0).unwrap()
    }

    fn straight() -> RouteTable {
        let xy: Vec<[f64; 2]> = (0..140).map(|i| [i as f64, 0.0]).collect();
        RouteTable::build(&xy, 1.0, 140.0, 0.0).unwrap()
    }

    fn capped(speed: f64) -> StlDriverConfig {
        let mut config = StlDriverConfig::default();
        config.turning.speed_mps = Some(speed);
        config
    }

    /// [`turn_zone`] over the junction `span` (entry, exit), if any.
    fn zone(
        config: &StlDriverConfig,
        table: &RouteTable,
        span: Option<(f64, f64)>,
        turning: &mut bool,
    ) -> Option<SpeedZone> {
        let junction = span.map(|(entry_m, exit_m)| JunctionSpan {
            entry_m,
            exit_m,
            turn: None,
        });
        turn_zone(config, turn_span(config, junction, table, turning))
    }

    #[test]
    fn a_turn_past_the_tables_end_is_read_off_the_published_route() {
        // A junction straight for 85 m before it bends: the table (80 m)
        // ends before the bend, the published route does not.
        let radius = 20.0 / std::f64::consts::FRAC_PI_2;
        let mut xy: Vec<[f64; 2]> = (0..115).map(|i| [i as f64, 0.0]).collect();
        for i in 0..20 {
            let a = i as f64 / radius;
            xy.push([115.0 + radius * a.sin(), -radius * (1.0 - a.cos())]);
        }
        xy.extend((0..60).map(|i| [115.0 + radius, -radius - i as f64]));
        let table = RouteTable::build(&xy, 1.0, 80.0, 0.0).unwrap();
        let config = capped(2.5);
        let junction = Some(JunctionSpan {
            entry_m: 28.0,
            exit_m: 145.0,
            turn: None,
        });
        let mut turning = false;
        assert_eq!(turn_span(&config, junction, &table, &mut turning), None);
        let span = turn_span_on(&config, junction, &table, &xy, &mut turning);
        assert!(turning);
        let (from, to) = span.unwrap();
        assert!((from - (28.0 - config.limits.ego_front_m())).abs() < 1e-9);
        assert!((to - 145.0).abs() < 1e-9);
        // Straight through, read off the route, is still no turn.
        let straight: Vec<[f64; 2]> = (0..200).map(|i| [i as f64, 0.0]).collect();
        let mut turning = false;
        assert_eq!(
            turn_span_on(&config, junction, &table, &straight, &mut turning),
            None
        );
    }

    #[test]
    fn a_turn_the_map_tags_is_capped_however_little_it_swings() {
        // Odaiba's right turns that only bear off to the lane beside: the
        // route swings a few degrees, the map says right.
        let straight: Vec<[f64; 2]> = (0..200).map(|i| [i as f64, 0.0]).collect();
        let table = RouteTable::build(&straight, 1.0, 80.0, 0.0).unwrap();
        let config = capped(2.5);
        let span = |turn| {
            Some(JunctionSpan {
                entry_m: 28.0,
                exit_m: 100.0,
                turn,
            })
        };
        for turn in [JunctionTurn::Left, JunctionTurn::Right] {
            let mut turning = false;
            let zone = turn_zone(
                &config,
                turn_span_on(&config, span(Some(turn)), &table, &straight, &mut turning),
            )
            .expect("a tagged turn is capped");
            assert!(turning);
            assert!((zone.from_m - (28.0 - config.limits.ego_front_m())).abs() < 1e-9);
            assert!((zone.to_m - 100.0).abs() < 1e-9);
        }
        let mut turning = false;
        let through = span(Some(JunctionTurn::Straight));
        assert_eq!(
            turn_span_on(&config, through, &table, &straight, &mut turning),
            None
        );
    }

    #[test]
    fn the_cap_is_off_by_default_and_the_turn_still_seen() {
        let mut turning = false;
        let config = StlDriverConfig::default();
        assert_eq!(
            zone(&config, &left_turn(0), Some((59.0, 81.0)), &mut turning),
            None
        );
        assert!(turning);
    }

    #[test]
    fn a_turn_is_capped_and_straight_through_is_not() {
        let config = capped(2.5);
        let mut turning = false;
        let ahead = zone(&config, &left_turn(0), Some((59.0, 81.0)), &mut turning)
            .expect("a left turn is capped");
        assert!(turning);
        assert_eq!(ahead.from_m, 59.0 - config.limits.ego_front_m());
        assert_eq!(ahead.to_m, 81.0);
        assert_eq!(ahead.speed_mps, 2.5);
        let mut turning = false;
        assert_eq!(
            zone(&config, &straight(), Some((59.0, 81.0)), &mut turning),
            None
        );
        assert!(!turning);
    }

    #[test]
    fn a_turn_stays_capped_while_its_swing_runs_out() {
        let config = capped(2.5);
        let late = left_turn(75);
        let mut turning = false;
        assert!(zone(&config, &left_turn(0), Some((59.0, 81.0)), &mut turning).is_some());
        // Inside, most of the swing done: still the same turn.
        assert!(zone(&config, &late, Some((0.0, 6.0)), &mut turning).is_some());
        // Past it: no junction ahead releases the cap.
        assert_eq!(zone(&config, &late, None, &mut turning), None);
        assert!(!turning);
        // Inside a junction gone straight into, a small swing is no turn.
        assert_eq!(zone(&config, &late, Some((0.0, 6.0)), &mut turning), None);
    }
}
