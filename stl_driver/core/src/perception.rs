//! What the world looks like this step, reduced to numbers the rules can
//! read (`perception.py`).
//!
//! Other actors are moved from the runtime's `local` frame into the rig frame
//! (the ego pose `anchor` maps rig to local, so `anchor.inverse()` brings an
//! actor in), predicted over the horizon, and the one we follow picked out;
//! the traffic light becomes a stop station. None of it depends on the plan.

use serde::{Deserialize, Serialize};

use crate::config::{Limits, StlDriverConfig};
use crate::frenet::{dist, RouteTable, P2};
use crate::geometry::Pose;
use crate::jsonf;
use crate::passing::corners;
use crate::road_users::RoadUserKind;
use crate::turning::JunctionTurn;

/// Where padding discs, and the discs pushed aside as behind the ego, are
/// put: far enough that `saturate` reads them as the "nothing there" the
/// empty case reports, and that no plan within the route table's reach can
/// approach one.
pub const PADDING_DISTANCE_M: f64 = 1.0e4;

/// How far apart, in the local frame, two sightings of a stop line can be and
/// still be the same line. The runtime reports the distance along the ego's
/// heading, not to a point, so the position read back from it drifts
/// sideways as the heading turns; lines of different junctions are tens of
/// metres apart.
pub const SAME_STOP_LINE_M: f64 = 3.0;

/// Cover a vehicle's box with discs, bounding how much wider it becomes
/// (`footprint_discs`): offsets along the body from its centre, and the
/// shared radius.
///
/// `n` discs spaced `L/n` apart need a radius of `hypot(L/2n, W/2)` to reach
/// the corners -- always more than the half-width. That lateral surplus
/// decides whether a vehicle in an adjacent lane reads as a collision, so `n`
/// is the smallest that keeps it within `max_inflation_m` (at most 16).
pub fn footprint_discs(length_m: f64, width_m: f64, max_inflation_m: f64) -> (Vec<f64>, f64) {
    let n = disc_count(length_m.max(0.5), width_m.max(0.5), max_inflation_m);
    disc_layout(length_m, width_m, n)
}

/// `n` discs along a box, each side floored at 0.5 m (`disc_layout`): their
/// offsets along the body from its centre, and their shared radius, which
/// reaches the corners.
pub fn disc_layout(length_m: f64, width_m: f64, n: usize) -> (Vec<f64>, f64) {
    let length = length_m.max(0.5);
    let width = width_m.max(0.5);
    let spacing = length / n as f64;
    let offsets = (0..n)
        .map(|i| (i as f64 + 0.5) * spacing - length / 2.0)
        .collect();
    let radius = (spacing / 2.0).hypot(width / 2.0);
    (offsets, radius)
}

/// The slice of an actor's box one of its discs stands for, in the actor's
/// frame: how far ahead of the disc's centre along its heading the slice's
/// centre is, and half the slice's length and width, m. The `n` slices of
/// an actor ([`slice_layout`]) tile its box exactly, end to end along it:
/// what `collision_free` measures the ego's box to
/// (`rollout::clearance`), with no more room round it than the box has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActorSlice {
    pub ahead_m: f64,
    pub half_length_m: f64,
    pub half_width_m: f64,
    /// How the road user the slice is of may move sideways
    /// ([`crate::road_users::Bounds::lateral`]): what the RSS lateral safe
    /// distance from it is reckoned from; `None` where its kind has none
    /// given, and it is then not reckoned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lateral_bounds: Option<crate::road_users::Lateral>,
}

/// The slices of a `length_m` by `width_m` box that its `n` discs
/// ([`disc_layout`]) stand for, in the discs' order: `n` equal lengths of
/// the box itself, unfloored -- the box [`crate::passing`] sizes a pass
/// by -- each centred where the disc is, but for a box shorter than the
/// discs' 0.5 m floor.
pub fn slice_layout(length_m: f64, width_m: f64, n: usize) -> Vec<ActorSlice> {
    let (offsets, _) = disc_layout(length_m, width_m, n);
    let length = length_m.max(0.0);
    let spacing = length / n as f64;
    offsets
        .iter()
        .enumerate()
        .map(|(i, o)| ActorSlice {
            ahead_m: (i as f64 + 0.5) * spacing - length / 2.0 - o,
            half_length_m: spacing / 2.0,
            half_width_m: width_m.max(0.0) / 2.0,
            lateral_bounds: None,
        })
        .collect()
}

/// How many discs every actor in view is laid out with (`disc_forecast`):
/// as many as the one that needs most ([`footprint_discs`]).
pub(crate) fn shared_disc_count(
    sizes: impl IntoIterator<Item = [f64; 2]>,
    max_inflation_m: f64,
) -> usize {
    sizes
        .into_iter()
        .map(|s| disc_count(s[0].max(0.5), s[1].max(0.5), max_inflation_m))
        .max()
        .unwrap_or(1)
}

/// Whether an actor is in our lane ([`Boxes::in_lane`], `lead_capture_half_width_m`):
/// one of its discs' centres, `disc_offsets` along `heading` from `centre`,
/// within `half_width` of the route; for one whose heading is unknown, the
/// circle inscribed in its square (`length` x `width`, floored at 0.5 m).
#[allow(clippy::too_many_arguments)]
pub(crate) fn discs_in_lane(
    centre: P2,
    heading: P2,
    length: f64,
    width: f64,
    disc_offsets: &[f64],
    heading_unknown: bool,
    table: &RouteTable,
    half_width: f64,
) -> bool {
    if heading_unknown {
        let radius = length.max(0.5).min(width.max(0.5)) / 2.0;
        return table.project(centre).1.abs() < half_width + radius;
    }
    disc_offsets.iter().any(|o| {
        let p = [centre[0] + o * heading[0], centre[1] + o * heading[1]];
        table.project(p).1.abs() < half_width
    })
}

/// How many discs [`footprint_discs`] covers a box with.
fn disc_count(length: f64, width: f64, max_inflation_m: f64) -> usize {
    let half_width = width / 2.0;
    let limit = half_width + max_inflation_m.max(1e-3);
    let reach_sq = limit * limit - half_width * half_width;
    let n = if reach_sq <= 0.0 {
        1
    } else {
        ((length / (2.0 * reach_sq.sqrt())).ceil() as usize).max(1)
    };
    n.min(16)
}

/// A traffic light's state, as the runtime reports it
/// (`TrafficLightState`, without its `TRAFFIC_LIGHT_STATE_` prefix).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LightState {
    #[default]
    Unknown,
    None,
    Red,
    Yellow,
    Green,
    Off,
}

/// The light governing the ego, as the runtime reports it: its state, the
/// distance to its stop line along the ego's heading, negative when no
/// stop line applies (no light, or one already crossed), and its arrow
/// lamps lit green beside the state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightObservation {
    #[serde(default)]
    pub state: LightState,
    #[serde(default = "minus_one")]
    pub distance_m: f64,
    #[serde(default)]
    pub green_arrows: GreenArrows,
}

/// The arrow lamps lit green beside a light's round one, written as the
/// turns they point (`["right"]`): each lets that turn go whatever the round
/// lamp shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Vec<JunctionTurn>", into = "Vec<JunctionTurn>")]
pub struct GreenArrows {
    pub left: bool,
    pub right: bool,
    pub straight: bool,
}

impl GreenArrows {
    /// Whether an arrow lets `turn` go.
    pub fn lets(&self, turn: JunctionTurn) -> bool {
        match turn {
            JunctionTurn::Left => self.left,
            JunctionTurn::Right => self.right,
            JunctionTurn::Straight => self.straight,
        }
    }
}

impl From<Vec<JunctionTurn>> for GreenArrows {
    fn from(turns: Vec<JunctionTurn>) -> Self {
        GreenArrows {
            left: turns.contains(&JunctionTurn::Left),
            right: turns.contains(&JunctionTurn::Right),
            straight: turns.contains(&JunctionTurn::Straight),
        }
    }
}

impl From<GreenArrows> for Vec<JunctionTurn> {
    fn from(arrows: GreenArrows) -> Self {
        [
            JunctionTurn::Left,
            JunctionTurn::Right,
            JunctionTurn::Straight,
        ]
        .into_iter()
        .filter(|turn| arrows.lets(*turn))
        .collect()
    }
}

fn minus_one() -> f64 {
    -1.0
}

/// The light governing the ego, reduced to a station and a gate
/// (`TrafficLight`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrafficLight {
    /// Station the plan must not pass, or `+inf` when no light applies.
    #[serde(with = "jsonf::num")]
    pub stop_station_m: f64,
    /// `true` when a red or amber light governs us.
    pub active: bool,
    /// How far short of the line the stop station is; `+inf` when inactive.
    #[serde(with = "jsonf::num")]
    pub margin_m: f64,
    /// Where the line is in the local frame; `None` when inactive or when no
    /// anchor was given to place it with.
    pub line_xy: Option<P2>,
}

impl TrafficLight {
    pub fn inactive() -> TrafficLight {
        TrafficLight {
            stop_station_m: f64::INFINITY,
            active: false,
            margin_m: f64::INFINITY,
            line_xy: None,
        }
    }
}

/// Whether the light ahead stops us (`light_requires_stop`): a red one
/// with its stop line still ahead, and an amber one only while the vehicle
/// can still stop short of the line within its limits: `distance_m` (to the
/// rear axle) no less than `Limits::stop_room_m` from this state, the room
/// `stop_short_of` lets the margin give way to. An amber light forbids
/// going past the line unless the vehicle is too near it to stop safely
/// when the light shows (Japan's Road Traffic Act Enforcement Order,
/// Article 2), so one that comes on too late to stop for is driven through.
/// Once past the line, the thing to do is clear the intersection, not stop
/// dead inside it. A green arrow for `turn` -- the route's way through the
/// junction the light governs -- lets us go whatever the round lamp shows
/// ([`goes_on_green_arrow`]).
pub fn light_requires_stop(
    light: Option<&LightObservation>,
    limits: &Limits,
    speed_mps: f64,
    accel_mps2: f64,
    turn: Option<JunctionTurn>,
) -> bool {
    light.is_some_and(|l| {
        l.distance_m >= 0.0
            && !goes_on_green_arrow(Some(l), turn)
            && match l.state {
                LightState::Red => true,
                LightState::Yellow => l.distance_m >= limits.stop_room_m(speed_mps, accel_mps2),
                _ => false,
            }
    })
}

/// Whether the light ahead would stop us but for a green arrow for `turn`:
/// red or amber, its line still ahead, the arrow of the route's way through
/// the junction lit. A turn the map does not tag (`None`) is let go by none.
pub fn goes_on_green_arrow(light: Option<&LightObservation>, turn: Option<JunctionTurn>) -> bool {
    light.is_some_and(|l| {
        l.distance_m >= 0.0
            && matches!(l.state, LightState::Red | LightState::Yellow)
            && turn.is_some_and(|turn| l.green_arrows.lets(turn))
    })
}

/// Where to stop for the light ahead, if any (`read_traffic_light`).
///
/// The margin short of the line gives way only to what the vehicle can no
/// longer stop short of (`Limits::stop_room_m` from this state), and a margin
/// that gave way stays given way while the same line governs us (`previous`,
/// matched by the line's position in the local frame).
#[allow(clippy::too_many_arguments)]
pub fn read_traffic_light(
    light: Option<&LightObservation>,
    station0_m: f64,
    config: &StlDriverConfig,
    speed_mps: f64,
    accel_mps2: f64,
    anchor: Option<&Pose>,
    previous: Option<&TrafficLight>,
    turn: Option<JunctionTurn>,
) -> TrafficLight {
    let Some(observed) =
        light.filter(|l| light_requires_stop(Some(l), &config.limits, speed_mps, accel_mps2, turn))
    else {
        return TrafficLight::inactive();
    };
    let distance = observed.distance_m;
    let line_xy = anchor.map(|anchor| {
        let p = anchor.transform_point([distance, 0.0, 0.0]);
        [p[0], p[1]]
    });
    stop_short_of(
        distance,
        line_xy,
        station0_m,
        &config.limits,
        speed_mps,
        accel_mps2,
        previous,
    )
}

/// Where to stop for a line `distance_m` ahead, at `line_xy` in the local
/// frame (`None` when it cannot be placed): `Limits::ego_front_m` short of
/// it, the rear axle (where `distance_m` and stations are measured) to the
/// front bumper, so the front stops at the line; less what the vehicle can
/// no longer stop short of, and no more than a margin that gave way for the
/// same line last step (`previous`). The stop station of a red light
/// (`read_traffic_light`), of a stop line without one
/// (`stop_sign::read_stop_line`), of a crosswalk (`crosswalk::read_crosswalk`)
/// and of a hook (`hook::read_hook`) alike.
pub fn stop_short_of(
    distance_m: f64,
    line_xy: Option<P2>,
    station0_m: f64,
    limits: &Limits,
    speed_mps: f64,
    accel_mps2: f64,
    previous: Option<&TrafficLight>,
) -> TrafficLight {
    let stoppable = (distance_m - limits.stop_room_m(speed_mps, accel_mps2)).max(0.0);
    let mut margin = limits.ego_front_m().min(stoppable);
    if let (Some(xy), Some(prev)) = (line_xy, previous) {
        if let (true, Some(prev_xy)) = (prev.active, prev.line_xy) {
            if dist(prev_xy, xy) <= SAME_STOP_LINE_M {
                margin = margin.min(prev.margin_m);
            }
        }
    }
    TrafficLight {
        stop_station_m: station0_m + (distance_m - margin).max(0.0),
        active: true,
        margin_m: margin,
        line_xy,
    }
}

/// Another actor as the runtime reports it, in the `local` frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Actor {
    /// Local frame to the centre of its bounding box (`pose_local_to_aabb`).
    pub pose: Pose,
    /// Linear velocity, resolved in the local frame, m/s.
    #[serde(default)]
    pub velocity_mps: [f64; 3],
    /// Bounding box length (x) and width (y), m.
    pub size_m: [f64; 2],
    /// `true` when the runtime's orientation could not be read: `pose`
    /// carries a stand-in, and the passing rules never take it for one that
    /// lies along the lane. `size_m` is then the square `policy._actor` sends
    /// to cover the actor at any heading, so `min(l, w)` is its side.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub heading_unknown: bool,
    /// `true` for a pedestrian (a `walker.` the runtime reports) or a cyclist
    /// (one of CARLA's bicycle blueprints): what `yield_at_crosswalk` gives
    /// way to (`crosswalk::pedestrians_at`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pedestrian: bool,
    /// `true` for a cyclist or motorcyclist (one of CARLA's bicycle or
    /// motorcycle blueprints): with pedestrians, what a hook gives way to
    /// (`hook::read_hook`), a two-wheeler going straight on along the kerb
    /// side of a turn.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub two_wheeler: bool,
    /// `true` for an obstacle that does not move: a `static.` actor the
    /// runtime reports (a prop: a cone, a barricade).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub static_object: bool,
}

impl Actor {
    /// The kind of road user it is, as its bounds are given by
    /// ([`crate::road_users::RoadUsers`]): a cyclist is a pedestrian and a
    /// two-wheeler, a motorcyclist a two-wheeler alone.
    pub fn kind(&self) -> RoadUserKind {
        if self.static_object {
            return RoadUserKind::Static;
        }
        match (self.pedestrian, self.two_wheeler) {
            (true, true) => RoadUserKind::Bicycle,
            (false, true) => RoadUserKind::Motorcycle,
            (true, false) => RoadUserKind::Pedestrian,
            (false, false) => RoadUserKind::Vehicle,
        }
    }
}

/// Heading of a local-frame orientation once brought into the rig frame.
fn yaw_in_rig(to_rig: &Pose, quat_local_xyzw: [f64; 4]) -> f64 {
    to_rig
        .compose(&Pose {
            position: [0.0; 3],
            quat_xyzw: quat_local_xyzw,
        })
        .yaw()
}

/// Every actor as the passing rules take it: box, heading, speed, in the rig
/// frame (`_actors_in_rig`).
pub fn actors_in_rig(actors: &[Actor], anchor: &Pose) -> Vec<crate::passing::VehicleBox> {
    let to_rig = anchor.inverse();
    actors
        .iter()
        .map(|a| {
            let c = to_rig.transform_point(a.pose.position);
            let yaw = yaw_in_rig(&to_rig, a.pose.quat_xyzw);
            crate::passing::VehicleBox {
                centre: [c[0], c[1]],
                heading: [yaw.cos(), yaw.sin()],
                speed_mps: a.velocity_mps[0].hypot(a.velocity_mps[1]),
                length_m: a.size_m[0],
                width_m: a.size_m[1],
                heading_unknown: a.heading_unknown,
                kind: a.kind(),
            }
        })
        .collect()
}

/// Where every other actor is expected to be over the horizon
/// (`ActorForecast`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActorForecast {
    /// `(T, A, 2)` predicted disc centres in the rig frame.
    pub centres: Vec<Vec<P2>>,
    /// `(A,)` disc radii.
    pub radii: Vec<f64>,
    /// `(T, A, 2)` the heading of the actor each disc stands for, and `(A,)`
    /// the slice of its box the disc stands for ([`ActorSlice`]).
    #[serde(default)]
    pub headings: Vec<Vec<P2>>,
    #[serde(default)]
    pub slices: Vec<ActorSlice>,
    /// `(T,)` station of the vehicle we follow; `+inf` where none.
    #[serde(with = "jsonf::vec")]
    pub lead_station_m: Vec<f64>,
    /// `(T,)` that vehicle's speed along the route; 0 where none.
    pub lead_speed_mps: Vec<f64>,
    /// `(T,)` station of that vehicle's box centre; `+inf` where none: what
    /// a time headway is measured to (`time_headway`).
    #[serde(default, with = "jsonf::vec")]
    pub lead_centre_station_m: Vec<f64>,
    /// The hardest that vehicle may brake, m/s²: its kind's
    /// `decel_max_mps2` ([`crate::road_users`]); `None` where not given.
    pub lead_brake_mps2: Option<f64>,
    /// How many actors the forecast came from.
    pub n_actors: usize,
}

impl ActorForecast {
    pub fn n_discs(&self) -> usize {
        self.radii.len()
    }
}

/// Each actor's box over the horizon, for the lead's geometry (`_Boxes`).
struct Boxes {
    centres: Vec<Vec<P2>>,
    headings: Vec<Vec<P2>>,
    lengths: Vec<f64>,
    widths: Vec<f64>,
    centres_now: Vec<P2>,
    headings_now: Vec<P2>,
    disc_offsets: Vec<Vec<f64>>,
    heading_unknown: Vec<bool>,
}

impl Boxes {
    /// Whether actor `a`, centred at `centre` and pointing along `heading`,
    /// is in our lane: one of its disc centres within `half_width` of the
    /// route. An actor whose heading is unknown has its discs laid along a
    /// stand-in, so which of them reach the lane would depend on how the map
    /// lies (#3651). It is in the lane instead when the circle inscribed in
    /// its square -- whose diameter is the actor's diagonal, so the circle
    /// covers it at any heading -- reaches within `half_width`: wherever its
    /// discs could lie, whatever its real heading.
    fn in_lane(
        &self,
        a: usize,
        centre: P2,
        heading: P2,
        table: &RouteTable,
        half_width: f64,
    ) -> bool {
        discs_in_lane(
            centre,
            heading,
            self.lengths[a],
            self.widths[a],
            &self.disc_offsets[a],
            self.heading_unknown[a],
            table,
            half_width,
        )
    }
}

/// Predict other actors over the horizon, in the rig frame
/// (`forecast_actors`): along the road (`Limits::frenet_prediction`) where
/// the route describes them, else in a straight line; the vehicle we follow
/// picked out; discs nobody can reach dropped.
pub fn forecast_actors(
    actors: &[Actor],
    anchor: &Pose,
    table: &RouteTable,
    station0_m: f64,
    config: &StlDriverConfig,
    velocity_limit_mps: Option<f64>,
) -> ActorForecast {
    forecast_actors_with(
        actors,
        anchor,
        table,
        station0_m,
        config,
        velocity_limit_mps,
        &[],
    )
}

/// [`forecast_actors`], with each actor's lateral acceleration towards the
/// route as [`ActorTracks::observe`] found it from the steps before
/// (`lateral_accels`, in the actors' order; empty, or `None` for an actor,
/// where none was found).
pub fn forecast_actors_with(
    actors: &[Actor],
    anchor: &Pose,
    table: &RouteTable,
    station0_m: f64,
    config: &StlDriverConfig,
    velocity_limit_mps: Option<f64>,
    lateral_accels: &[Option<f64>],
) -> ActorForecast {
    let n_steps = config.horizon.n_steps;
    if actors.is_empty() {
        return ActorForecast {
            centres: vec![Vec::new(); n_steps],
            radii: Vec::new(),
            headings: vec![Vec::new(); n_steps],
            slices: Vec::new(),
            lead_station_m: vec![f64::INFINITY; n_steps],
            lead_speed_mps: vec![0.0; n_steps],
            lead_centre_station_m: vec![f64::INFINITY; n_steps],
            lead_brake_mps2: None,
            n_actors: 0,
        };
    }
    let (centres, velocities, yaws) = observed_in_rig(actors, anchor);
    let sizes: Vec<[f64; 2]> = actors.iter().map(|a| a.size_m).collect();

    let shifts = lateral_shifts(actors, lateral_accels, config);
    let (mut discs, mut radii, mut boxes) =
        disc_forecast(&centres, &velocities, &yaws, &shifts, &sizes, table, config);
    let mut shapes = disc_shapes(&boxes, &sizes);
    let n_per_actor = boxes.disc_offsets.first().map_or(0, Vec::len);
    for (k, slice) in shapes.1.iter_mut().enumerate() {
        if let Some(actor) = actors.get(k / n_per_actor.max(1)) {
            slice.lateral_bounds = config.road_users.of(actor.kind()).lateral();
        }
    }
    boxes.heading_unknown = actors.iter().map(|a| a.heading_unknown).collect();
    let offsets: Vec<Vec<f64>> = discs
        .iter()
        .map(|row| row.iter().map(|p| table.project(*p).1).collect())
        .collect();
    let along = along_route_speeds(&centres, &velocities, table);
    // Coming the other way, and moving: faster than a pedestrian walks
    // (`crosswalk.walking_mps`), against the route where it is -- as the
    // oncoming yield and a pass read it.
    let oncoming: Vec<bool> = velocities
        .iter()
        .zip(&along)
        .map(|(v, a)| *a < 0.0 && v[0].hypot(v[1]) > config.crosswalk.walking_mps)
        .collect();
    let half_width = config.limits.lead_capture_half_width_m;
    let in_lane: Vec<Vec<bool>> = boxes
        .centres
        .iter()
        .zip(&boxes.headings)
        .map(|(row, heads)| {
            (0..actors.len())
                .map(|a| boxes.in_lane(a, row[a], heads[a], table, half_width))
                .collect()
        })
        .collect();
    let (lead_station, lead_speed, followed) = lead_station(
        &boxes, &in_lane, &along, &oncoming, table, station0_m, config,
    );
    let lead_centre_station_m = lead_centre_stations(&boxes, &lead_station, followed, table);
    let lead_brake_mps2 = followed
        .and_then(|f| actors.get(f))
        .and_then(|a| config.road_users.of(a.kind()).decel_max_mps2);
    drop_traffic_out_of_lane(&mut discs, &mut radii, &mut shapes, &offsets, config);
    drop_traffic_behind(&mut discs, &config.limits);
    drop_traffic_out_of_reach(
        &mut discs,
        &mut radii,
        &mut shapes,
        config.actor_reach_m(velocity_limit_mps),
    );
    let (headings, slices) = shapes;
    ActorForecast {
        centres: discs,
        radii,
        headings,
        slices,
        lead_station_m: lead_station,
        lead_speed_mps: lead_speed,
        lead_centre_station_m,
        lead_brake_mps2,
        n_actors: actors.len(),
    }
}

/// Each actor's box centre, velocity and heading as observed, in the rig
/// frame: what [`forecast_actors`] predicts from.
fn observed_in_rig(actors: &[Actor], anchor: &Pose) -> (Vec<P2>, Vec<P2>, Vec<f64>) {
    let to_rig = anchor.inverse();
    let mut centres = Vec::with_capacity(actors.len());
    let mut velocities = Vec::with_capacity(actors.len());
    let mut yaws = Vec::with_capacity(actors.len());
    for a in actors {
        let c = to_rig.transform_point(a.pose.position);
        centres.push([c[0], c[1]]);
        // A free vector: rotated, not translated.
        let v = to_rig.rotate(a.velocity_mps);
        velocities.push([v[0], v[1]]);
        yaws.push(yaw_in_rig(&to_rig, a.pose.quat_xyzw));
    }
    (centres, velocities, yaws)
}

/// Where [`forecast_actors`] expects each actor's box centre to be, and which
/// way it expects the box to point, at each row of the horizon (`(T, A)`
/// each, in the rig frame): the prediction alone, before any disc is laid
/// or dropped. What `tools/measure_errors.py prediction` measures against
/// where the actors went. Each is predicted as on its first sighting, with
/// none before to read a lateral acceleration from ([`ActorTracks`]): its
/// lateral rate decayed.
pub fn predict_actor_boxes(
    actors: &[Actor],
    anchor: &Pose,
    table: &RouteTable,
    config: &StlDriverConfig,
) -> (Vec<Vec<P2>>, Vec<Vec<P2>>) {
    let (centres, velocities, yaws) = observed_in_rig(actors, anchor);
    let times: Vec<f64> = (1..=config.horizon.n_steps)
        .map(|i| i as f64 * config.horizon.step_s)
        .collect();
    let shifts = vec![None; actors.len()];
    predict_centres(&centres, &velocities, &yaws, &shifts, table, &times, config)
}

/// Cover each actor with discs and predict them (`_disc_forecast`). All
/// actors share the largest actor's disc count, so the result stays
/// rectangular; discs are laid out actor by actor.
fn disc_forecast(
    centres: &[P2],
    velocities: &[P2],
    yaws: &[f64],
    shifts: &[Option<LateralShift>],
    sizes: &[[f64; 2]],
    table: &RouteTable,
    config: &StlDriverConfig,
) -> (Vec<Vec<P2>>, Vec<f64>, Boxes) {
    let horizon = &config.horizon;
    let times: Vec<f64> = (1..=horizon.n_steps)
        .map(|i| i as f64 * horizon.step_s)
        .collect();
    let lengths: Vec<f64> = sizes.iter().map(|s| s[0].max(0.5)).collect();
    let widths: Vec<f64> = sizes.iter().map(|s| s[1].max(0.5)).collect();
    let n_discs = shared_disc_count(
        sizes.iter().copied(),
        config.limits.footprint_max_inflation_m,
    );
    let (disc_offsets, actor_radii): (Vec<Vec<f64>>, Vec<f64>) = lengths
        .iter()
        .zip(&widths)
        .map(|(l, w)| disc_layout(*l, *w, n_discs))
        .unzip();

    let (predicted, headings) =
        predict_centres(centres, velocities, yaws, shifts, table, &times, config);
    let discs: Vec<Vec<P2>> = predicted
        .iter()
        .zip(&headings)
        .map(|(row, heads)| {
            let mut out = Vec::with_capacity(row.len() * n_discs);
            for (a, (c, h)) in row.iter().zip(heads).enumerate() {
                for o in &disc_offsets[a] {
                    out.push([c[0] + o * h[0], c[1] + o * h[1]]);
                }
            }
            out
        })
        .collect();
    let radii = actor_radii
        .iter()
        .flat_map(|r| std::iter::repeat_n(*r, n_discs))
        .collect();
    let boxes = Boxes {
        centres: predicted,
        headings,
        lengths,
        widths,
        centres_now: centres.to_vec(),
        headings_now: yaws.iter().map(|y| [y.cos(), y.sin()]).collect(),
        disc_offsets,
        heading_unknown: vec![false; centres.len()],
    };
    (discs, radii, boxes)
}

/// Each disc's actor heading per row, and the slice of its actor's box it
/// stands for ([`slice_layout`]), laid out as [`disc_forecast`] lays the
/// discs out.
type Shapes = (Vec<Vec<P2>>, Vec<ActorSlice>);

fn disc_shapes(boxes: &Boxes, sizes: &[[f64; 2]]) -> Shapes {
    let n_discs = boxes.disc_offsets.first().map_or(0, Vec::len);
    let headings = boxes
        .headings
        .iter()
        .map(|row| {
            row.iter()
                .flat_map(|h| std::iter::repeat_n(*h, n_discs))
                .collect()
        })
        .collect();
    let slices = sizes
        .iter()
        .flat_map(|s| slice_layout(s[0], s[1], n_discs))
        .collect();
    (headings, slices)
}

/// Where each actor's centre will be, and which way it will point
/// (`_predict_centres`): `(T, A)` each.
///
/// Along the road each keeps its speed; across it, its lateral rate decays
/// (`prediction_lateral_decay_s`), unless `shifts` has it moving across
/// into our lane ([`LateralShift`]): then it keeps accelerating as it was
/// seen to, no faster sideways than its kind may, and stops at the centre
/// of our lane.
fn predict_centres(
    centres: &[P2],
    velocities: &[P2],
    yaws: &[f64],
    shifts: &[Option<LateralShift>],
    table: &RouteTable,
    times: &[f64],
    config: &StlDriverConfig,
) -> (Vec<Vec<P2>>, Vec<Vec<P2>>) {
    let limits = &config.limits;
    let heading_now: Vec<P2> = yaws.iter().map(|y| [y.cos(), y.sin()]).collect();
    let straight: Vec<Vec<P2>> = times
        .iter()
        .map(|t| {
            centres
                .iter()
                .zip(velocities)
                .map(|(c, v)| [c[0] + v[0] * t, c[1] + v[1] * t])
                .collect()
        })
        .collect();
    let straight_headings = vec![heading_now.clone(); times.len()];
    if !limits.frenet_prediction {
        return (straight, straight_headings);
    }
    let projected: Vec<(f64, f64)> = centres.iter().map(|c| table.project(*c)).collect();
    // Frenet coordinates describe only the space the route parameterises:
    // not behind the table's start, past its end, or far to one side.
    let describable: Vec<bool> = projected
        .iter()
        .map(|(s, d)| {
            *s > 1e-3
                && *s < table.table_length_m() - 1e-3
                && d.abs() <= limits.frenet_prediction_half_width_m
        })
        .collect();
    if !describable.iter().any(|d| *d) {
        return (straight, straight_headings);
    }
    let mut along = Vec::with_capacity(centres.len());
    let mut across = Vec::with_capacity(centres.len());
    for ((s, d), v) in projected.iter().zip(velocities) {
        let (_, t) = table.frenet_to_xy(*s, *d);
        along.push(v[0] * t[0] + v[1] * t[1]);
        across.push(v[0] * -t[1] + v[1] * t[0]);
    }
    // A vehicle's lateral rate relative to our road is the least persistent
    // part of its motion: decayed, it keeps the first seconds of a cut-in
    // without manufacturing conflicts from a road that bends.
    let decay = limits.prediction_lateral_decay_s;
    let mut predicted = straight.clone();
    let mut headings = straight_headings.clone();
    for (ti, t) in times.iter().enumerate() {
        let lateral = if decay > 0.0 {
            decay * (1.0 - (-t / decay).exp())
        } else {
            *t
        };
        for a in 0..centres.len() {
            if !describable[a] {
                continue;
            }
            let s = projected[a].0 + along[a] * t;
            let (d, rate) = match shifts.get(a).copied().flatten() {
                Some(shift) => shift.offset_at(projected[a].1, across[a], *t),
                None => (projected[a].1 + across[a] * lateral, across[a]),
            };
            let (p, rt) = table.frenet_to_xy(s, d);
            predicted[ti][a] = p;
            // Pointed the way it goes: along the road, turned by however
            // much of its motion is across it; a stationary vehicle keeps the
            // heading it was observed with.
            if along[a].hypot(rate) > 0.1 {
                let rn = [-rt[1], rt[0]];
                let dir = [
                    rt[0] * along[a] + rn[0] * rate,
                    rt[1] * along[a] + rn[1] * rate,
                ];
                let norm = dir[0].hypot(dir[1]).max(1e-9);
                headings[ti][a] = [dir[0] / norm, dir[1] / norm];
            }
        }
    }
    (predicted, headings)
}

/// An actor seen moving across into our lane: accelerating sideways
/// towards the route at `accel_mps2` (signed, positive left, as the route's
/// offsets are), as [`ActorTracks::observe`] found it persist, within its
/// kind's `lateral_accel_max_mps2`; and the fastest its kind may move
/// sideways, `lateral_speed_max_mps` (`None` where not given).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LateralShift {
    pub accel_mps2: f64,
    pub speed_max_mps: Option<f64>,
}

impl LateralShift {
    /// Its offset from the route `t` s on, and its lateral rate then, from
    /// offset `d0` and lateral rate `v0` now: `d0 + v t + a t^2 / 2`, with
    /// `|v|` never above `speed_max_mps` (one already faster is held to it),
    /// and no further than the route -- the centre of the lane it is moving
    /// into -- where it stops moving across.
    pub fn offset_at(&self, d0: f64, v0: f64, t: f64) -> (f64, f64) {
        let a = self.accel_mps2;
        let cap = self.speed_max_mps.unwrap_or(f64::INFINITY).max(0.0);
        let u = v0.clamp(-cap, cap);
        // Up to the cap in `to_cap`, then at it.
        let to_cap = if a.abs() > 1e-9 {
            ((cap - u * a.signum()) / a.abs()).clamp(0.0, t)
        } else {
            t
        };
        let rate_at_cap = u + a * to_cap;
        let travel = u * to_cap + 0.5 * a * to_cap * to_cap + rate_at_cap * (t - to_cap);
        let d = d0 + travel;
        // Stopped at the route: it only ever moves towards it.
        if d0 != 0.0 && d * d0.signum() <= 0.0 {
            return (0.0, 0.0);
        }
        (d, rate_at_cap)
    }
}

/// Each actor's [`LateralShift`], from the lateral accelerations
/// [`ActorTracks::observe`] found (`accels`, in the actors' order): `None`
/// where none was found, or its kind has no `lateral_accel_max_mps2` to
/// bound one by; else the acceleration held to that bound.
fn lateral_shifts(
    actors: &[Actor],
    accels: &[Option<f64>],
    config: &StlDriverConfig,
) -> Vec<Option<LateralShift>> {
    actors
        .iter()
        .enumerate()
        .map(|(i, actor)| {
            let a = accels.get(i).copied().flatten()?;
            let bounds = config.road_users.of(actor.kind()).lateral;
            let max = bounds.accel_max_mps2?;
            (max > 0.0 && a.is_finite()).then(|| LateralShift {
                accel_mps2: a.clamp(-max, max),
                speed_max_mps: bounds.speed_max_mps,
            })
        })
        .collect()
}

/// How many sightings of an actor its lateral acceleration is read from
/// ([`ActorTracks::observe`]): the fewest that fit a slope to its lateral
/// rate and check that the rate changed the same way at each step -- two
/// changes, three sightings. At the driver's plan period that is two
/// periods of sightings; no more are waited for.
pub const LATERAL_ACCEL_SIGHTINGS: usize = 3;

/// One sighting of an actor, for [`ActorTracks`]: when, where in the local
/// frame, its velocity there, and its offset from the route and lateral
/// rate relative to it as that step's route had them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LateralSample {
    pub time_s: f64,
    pub position: P2,
    pub velocity_mps: P2,
    pub offset_m: f64,
    pub across_mps: f64,
    /// The offset from the route of the centre of the lane it is on, where
    /// the map says ([`lane_centre_offset`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_offset_m: Option<f64>,
}

/// What the driver carries from step to step of how each actor has been
/// moving across the route: its last [`LATERAL_ACCEL_SIGHTINGS`]
/// sightings, oldest first, one track per actor in the order the last
/// step's actors came. The runtime reports no identity the
/// core reads, so a sighting joins the track whose last sighting its
/// velocity carries nearest to it, as the crosswalk's tracking of
/// pedestrians does and within its bounds: no longer a gap between
/// sightings than that tracking bridges (`crosswalk::MAX_TRACK_INTERVAL_S`),
/// and no further off than its position noise (`crosswalk::TRACK_SLOP_M`)
/// and what the road user's bounds let it accelerate away by over the gap
/// ([`track_reach_m`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActorTracks {
    pub tracks: Vec<Vec<LateralSample>>,
}

impl ActorTracks {
    /// Add this step's sightings of `actors` (local frame; the route `table`
    /// in the rig frame `anchor` maps to local) at `time_now_us`, with their
    /// ways along the map's lanes (`lanes`, `StepInput::actor_lanes`: empty
    /// where the map cannot say), and read
    /// off each one's lateral acceleration towards the route: `Some(a)`
    /// (m/s², signed as the route's offsets) where the criterion below
    /// holds, else `None`, in the actors' order.
    ///
    /// The criterion, each part guarding the prediction against reading a
    /// lateral motion that will not go on as one that will:
    ///
    /// - **persistent**: over its last [`LATERAL_ACCEL_SIGHTINGS`]
    ///   sightings, its lateral rate changed the same way at every step,
    ///   and the acceleration is the slope the rates fit (least squares): a
    ///   single noisy reading is not a shift;
    /// - **towards us**: the acceleration points at the route from the
    ///   side the actor is on. One moving away from our lane has its rate
    ///   decayed, which keeps it in our lane longer, not shorter;
    /// - **speeding up**: the actor is not moving against the way it
    ///   accelerates. One braking its lateral motion keeps the decay;
    /// - **setting out, not weaving**: the actor is out from the centre of
    ///   its own lane -- as the map has it ([`lane_centre_offset`]) -- the
    ///   way it accelerates, and no faster sideways than setting out from
    ///   rest there at its kind's `lateral_accel_max_mps2` could have made
    ///   it (`v^2 <= 2 a_max (d - centre)`). A vehicle weaving in its lane
    ///   accelerates back towards its lane's centre: on its far side that is
    ///   towards us, but it is not out from the centre our way; on ours it
    ///   is away from us; and crossing the centre it is moving across faster
    ///   than it could have got from rest there. So it never reads as one.
    ///   Without a map to say where its lane's centre is, none is read:
    ///   from its sightings alone a slow weave and a shift setting out look
    ///   alike over the horizon.
    ///
    /// No magnitude is asked of the acceleration: the tests above are what
    /// tell a shift from a weave, and the kind's `lateral_accel_max_mps2`
    /// bounds what is carried on ([`LateralShift`]).
    pub fn observe(
        &mut self,
        actors: &[Actor],
        anchor: &Pose,
        table: &RouteTable,
        lanes: &[Vec<Vec<P2>>],
        time_now_us: i64,
        config: &StlDriverConfig,
    ) -> Vec<Option<f64>> {
        let now = time_now_us as f64 * 1e-6;
        let (centres, velocities, _) = observed_in_rig(actors, anchor);
        let mut sightings = Vec::with_capacity(actors.len());
        for (i, a) in actors.iter().enumerate() {
            let (s, d) = table.project(centres[i]);
            let (_, t) = table.frenet_to_xy(s, d);
            let v = velocities[i];
            sightings.push(LateralSample {
                time_s: now,
                position: [a.pose.position[0], a.pose.position[1]],
                velocity_mps: [a.velocity_mps[0], a.velocity_mps[1]],
                offset_m: d,
                across_mps: v[0] * -t[1] + v[1] * t[0],
                lane_offset_m: lanes
                    .get(i)
                    .and_then(|ways| lane_centre_offset(ways, anchor, table)),
            });
        }
        let previous = std::mem::take(&mut self.tracks);
        // Each sighting with the nearest track its last sighting carries
        // within reach, nearest pairs first, each track taken once.
        let mut pairs = Vec::new();
        for (i, seen) in sightings.iter().enumerate() {
            for (k, track) in previous.iter().enumerate() {
                let Some(last) = track.last() else { continue };
                let dt = now - last.time_s;
                if !(dt > 0.0 && dt <= crate::crosswalk::MAX_TRACK_INTERVAL_S) {
                    continue;
                }
                let expected = [
                    last.position[0] + last.velocity_mps[0] * dt,
                    last.position[1] + last.velocity_mps[1] * dt,
                ];
                let gap = dist(expected, seen.position);
                if gap <= track_reach_m(&actors[i], dt, config) {
                    pairs.push((gap, i, k));
                }
            }
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut joined: Vec<Option<usize>> = vec![None; sightings.len()];
        let mut taken = vec![false; previous.len()];
        for (_, i, k) in pairs {
            if joined[i].is_none() && !taken[k] {
                joined[i] = Some(k);
                taken[k] = true;
            }
        }
        let mut accels = Vec::with_capacity(sightings.len());
        for (i, seen) in sightings.into_iter().enumerate() {
            let mut track: Vec<LateralSample> =
                joined[i].map(|k| previous[k].clone()).unwrap_or_default();
            track.push(seen);
            // The sightings the acceleration is read from, and no more.
            if track.len() > LATERAL_ACCEL_SIGHTINGS {
                track.drain(..track.len() - LATERAL_ACCEL_SIGHTINGS);
            }
            let accel_max = config
                .road_users
                .of(actors[i].kind())
                .lateral
                .accel_max_mps2;
            accels.push(lateral_accel(&track, accel_max));
            self.tracks.push(track);
        }
        accels
    }
}

/// How far from where its last sighting's velocity carries it, `dt` s on, a
/// road user may be seen and still be the same one, m: the crosswalk
/// tracking's position noise (`crosswalk::TRACK_SLOP_M`), and what its
/// kind's bounds (`road_users`) let it accelerate away by meanwhile --
/// along its way at the larger of `accel_max_mps2` and `decel_max_mps2`,
/// across at `lateral_accel_max_mps2` -- `|a| dt^2 / 2`; a bound not given
/// adds nothing.
pub fn track_reach_m(actor: &Actor, dt: f64, config: &StlDriverConfig) -> f64 {
    let bounds = config.road_users.of(actor.kind());
    let along = bounds
        .accel_max_mps2
        .unwrap_or(0.0)
        .max(bounds.decel_max_mps2.unwrap_or(0.0));
    let across = bounds.lateral.accel_max_mps2.unwrap_or(0.0);
    crate::crosswalk::TRACK_SLOP_M + 0.5 * along.hypot(across) * dt * dt
}

/// The offset from the route (rig frame; `anchor` maps it to local) of the
/// centre of the lane a road user is on, from its `ways` along the map's
/// lanes (local frame): each starts where it is, then runs along its lane's
/// centreline from just ahead of it, so the centre beside it is where the
/// line through the first two centreline points passes it. Of several ways
/// -- lanes it is in more than one of -- the nearest. `None` with none.
pub fn lane_centre_offset(ways: &[Vec<P2>], anchor: &Pose, table: &RouteTable) -> Option<f64> {
    let to_rig = anchor.inverse();
    ways.iter()
        .filter(|w| w.len() >= 3)
        .filter_map(|w| {
            let (p, a, b) = (w[0], w[1], w[2]);
            let along = [b[0] - a[0], b[1] - a[1]];
            let length2 = along[0] * along[0] + along[1] * along[1];
            if length2 < 1e-12 {
                return None;
            }
            let f = ((p[0] - a[0]) * along[0] + (p[1] - a[1]) * along[1]) / length2;
            let foot = [a[0] + f * along[0], a[1] + f * along[1]];
            let rig = to_rig.transform_point([foot[0], foot[1], 0.0]);
            Some((dist(p, foot), table.project([rig[0], rig[1]]).1))
        })
        .min_by(|x, y| x.0.total_cmp(&y.0))
        .map(|(_, d)| d)
}

/// An actor's lateral acceleration towards the route from its track,
/// oldest sighting first, where [`ActorTracks::observe`]'s criterion holds;
/// `accel_max` its kind's `lateral_accel_max_mps2` (`None`: none is read).
fn lateral_accel(track: &[LateralSample], accel_max: Option<f64>) -> Option<f64> {
    let accel_max = accel_max.filter(|a| *a > 0.0)?;
    let now = track.last()?;
    if track.len() < LATERAL_ACCEL_SIGHTINGS {
        return None;
    }
    let window: Vec<&LateralSample> = track[track.len() - LATERAL_ACCEL_SIGHTINGS..]
        .iter()
        .collect();
    // Least squares: the slope of the lateral rate over the window.
    let n = window.len() as f64;
    let mean_t = window.iter().map(|s| s.time_s).sum::<f64>() / n;
    let mean_v = window.iter().map(|s| s.across_mps).sum::<f64>() / n;
    let (mut stv, mut stt) = (0.0, 0.0);
    for s in &window {
        stv += (s.time_s - mean_t) * (s.across_mps - mean_v);
        stt += (s.time_s - mean_t).powi(2);
    }
    if stt <= 0.0 {
        return None;
    }
    let a = stv / stt;
    if !a.is_finite() || a == 0.0 {
        return None;
    }
    let persistent = window
        .windows(2)
        .all(|w| (w[1].across_mps - w[0].across_mps) * a.signum() > 0.0);
    let towards = now.offset_m * a < 0.0;
    let speeding_up = now.across_mps * a >= 0.0;
    // Where its lane's centre is, the map has to say: from its sightings
    // alone a slow weave and a shift setting out look alike.
    let centre = now.lane_offset_m?;
    // Out from its lane's centre the way it accelerates, and no faster
    // sideways than setting out from rest there at its bound could have
    // made it: v^2 <= 2 a_max (d - centre).
    let out = (now.offset_m - centre) * a.signum();
    let setting_out = out >= 0.0 && now.across_mps.powi(2) <= 2.0 * accel_max * out;
    (persistent && towards && speeding_up && setting_out).then_some(a)
}

/// Each actor's speed resolved along the route (`_along_route_speeds`).
fn along_route_speeds(centres: &[P2], velocities: &[P2], table: &RouteTable) -> Vec<f64> {
    centres
        .iter()
        .zip(velocities)
        .map(|(c, v)| {
            let (s, d) = table.project(*c);
            let (_, t) = table.frenet_to_xy(s, d);
            v[0] * t[0] + v[1] * t[1]
        })
        .collect()
}

/// The nearest and farthest station a box reaches along the route, from its
/// four corners (`_box_stations`).
fn box_stations(
    table: &RouteTable,
    centre: P2,
    heading: P2,
    length: f64,
    width: f64,
) -> (f64, f64) {
    let stations = corners(centre, heading, length, width).map(|c| table.project(c).0);
    (
        stations.iter().copied().fold(f64::INFINITY, f64::min),
        stations.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// Rear of the in-lane vehicle we follow, and its speed, per timestep
/// (`_lead_station`). Who we follow is decided now -- the nearest whose
/// front is past the middle of our body, whose discs are in our lane, and
/// that is not coming the other way (`oncoming`: moving against the route
/// where it is) -- and that vehicle is followed for the whole horizon while
/// it stays in it. One coming the other way is not one to keep a following
/// distance behind: an oncoming vehicle whose lane bends across the ego's
/// route ahead, or alongside it, reaches within the lane's half width of it
/// without being in the ego's lane going its way, and followed as standing
/// it stopped the ego short of where it yielded to it, in its sweep. The
/// oncoming yield and `collision_free` keep clear of it.
fn lead_station(
    boxes: &Boxes,
    in_lane: &[Vec<bool>],
    along: &[f64],
    oncoming: &[bool],
    table: &RouteTable,
    station0_m: f64,
    config: &StlDriverConfig,
) -> (Vec<f64>, Vec<f64>, Option<usize>) {
    let limits = &config.limits;
    let n_steps = in_lane.len();
    let n_actors = boxes.lengths.len();
    let none = (vec![f64::INFINITY; n_steps], vec![0.0; n_steps], None);
    if n_actors == 0 {
        return none;
    }
    let mut followed: Option<(usize, f64)> = None;
    for a in 0..n_actors {
        let (rear, front) = box_stations(
            table,
            boxes.centres_now[a],
            boxes.headings_now[a],
            boxes.lengths[a],
            boxes.widths[a],
        );
        let in_lane_now = boxes.in_lane(
            a,
            boxes.centres_now[a],
            boxes.headings_now[a],
            table,
            limits.lead_capture_half_width_m,
        );
        let ahead =
            front > station0_m + limits.ego_rear_axle_to_centre_m && in_lane_now && !oncoming[a];
        // `argmin` over the candidates' rears: the first of equal ones.
        if ahead && followed.is_none_or(|(_, r)| rear < r) {
            followed = Some((a, rear));
        }
    }
    let Some((f, _)) = followed else {
        return none;
    };
    let mut lead = Vec::with_capacity(n_steps);
    let mut speed = Vec::with_capacity(n_steps);
    for t in 0..n_steps {
        let (rear, _) = box_stations(
            table,
            boxes.centres[t][f],
            boxes.headings[t][f],
            boxes.lengths[f],
            boxes.widths[f],
        );
        if in_lane[t][f] {
            lead.push(rear);
            speed.push(along[f]);
        } else {
            lead.push(f64::INFINITY);
            speed.push(0.0);
        }
    }
    (lead, speed, Some(f))
}

/// Where the centre of the followed vehicle's box (`followed`) projects
/// onto the route, per timestep, on the rows it is followed on (`lead`, its
/// rear, finite); `+inf` elsewhere.
fn lead_centre_stations(
    boxes: &Boxes,
    lead: &[f64],
    followed: Option<usize>,
    table: &RouteTable,
) -> Vec<f64> {
    lead.iter()
        .enumerate()
        .map(|(t, rear)| match followed {
            Some(f) if rear.is_finite() => table.project(boxes.centres[t][f]).0,
            _ => f64::INFINITY,
        })
        .collect()
}

/// Keep only the discs (columns) `keep` marks.
fn retain_discs(
    discs: &mut [Vec<P2>],
    radii: &mut Vec<f64>,
    (headings, slices): &mut Shapes,
    keep: &[bool],
) {
    if keep.iter().all(|k| *k) {
        return;
    }
    fn retain<T>(v: &mut Vec<T>, keep: &[bool]) {
        let mut i = 0;
        v.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
    for row in discs.iter_mut() {
        retain(row, keep);
    }
    for row in headings.iter_mut() {
        retain(row, keep);
    }
    retain(radii, keep);
    retain(slices, keep);
}

/// Drop discs no plan could ever touch, because they stay beside the road
/// for the whole horizon (`_drop_traffic_out_of_lane`).
fn drop_traffic_out_of_lane(
    discs: &mut [Vec<P2>],
    radii: &mut Vec<f64>,
    shapes: &mut Shapes,
    offsets: &[Vec<f64>],
    config: &StlDriverConfig,
) {
    if radii.is_empty() {
        return;
    }
    let (_, ego_radius) = config.ego_footprint();
    let limits = &config.limits;
    let keep: Vec<bool> = radii
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let reach = limits.lane_half_width_m + ego_radius + limits.clearance_m() + r;
            let nearest = offsets
                .iter()
                .map(|row| row[k].abs())
                .fold(f64::INFINITY, f64::min);
            nearest <= reach
        })
        .collect();
    retain_discs(discs, radii, shapes, &keep);
}

/// Keep only the discs whose closest approach to the rig origin over the
/// horizon is within `reach_m` (`_drop_traffic_out_of_reach`).
fn drop_traffic_out_of_reach(
    discs: &mut [Vec<P2>],
    radii: &mut Vec<f64>,
    shapes: &mut Shapes,
    reach_m: f64,
) {
    if radii.is_empty() {
        return;
    }
    let keep: Vec<bool> = (0..radii.len())
        .map(|k| {
            discs
                .iter()
                .map(|row| row[k][0].hypot(row[k][1]))
                .fold(f64::INFINITY, f64::min)
                <= reach_m
        })
        .collect();
    retain_discs(discs, radii, shapes, &keep);
}

/// Push discs behind the rear bumper (along the rig's `+x`) out of the
/// collision check, per timestep (`_drop_traffic_behind`): our plan only
/// moves forward, so it cannot cause a collision with something behind.
fn drop_traffic_behind(discs: &mut [Vec<P2>], limits: &Limits) {
    let rear_extent = limits.ego_rear_axle_to_centre_m - limits.ego_length_m / 2.0;
    let threshold = rear_extent - limits.clearance_m();
    for row in discs.iter_mut() {
        for p in row.iter_mut() {
            if p[0] < threshold {
                *p = [PADDING_DISTANCE_M, PADDING_DISTANCE_M];
            }
        }
    }
}

/// A fixed number of discs, whatever the traffic (`pad_actor_discs`):
/// beyond `capacity` the farthest go (judged by closest approach to the rig
/// origin over the horizon, nearest first, a stable order); short of it,
/// padding discs of radius 0 at [`PADDING_DISTANCE_M`].
pub fn pad_actor_discs(
    centres: &[Vec<P2>],
    radii: &[f64],
    capacity: usize,
) -> (Vec<Vec<P2>>, Vec<f64>) {
    let order = pad_order(centres, radii.len(), capacity);
    (
        pad_rows(centres, &order, [PADDING_DISTANCE_M; 2]),
        pad_row(radii, &order, 0.0),
    )
}

/// [`pad_actor_discs`], and the headings and slices of the discs it keeps,
/// in its order, the order worked out once: a padding disc's slice is a
/// point, pointing along the rig's `+x`. `slices` holds one per disc, as
/// `radii` does.
pub fn pad_actors(
    centres: &[Vec<P2>],
    radii: &[f64],
    headings: &[Vec<P2>],
    slices: &[ActorSlice],
    capacity: usize,
) -> ((Vec<Vec<P2>>, Vec<f64>), Shapes) {
    debug_assert_eq!(slices.len(), radii.len());
    let order = pad_order(centres, radii.len(), capacity);
    (
        (
            pad_rows(centres, &order, [PADDING_DISTANCE_M; 2]),
            pad_row(radii, &order, 0.0),
        ),
        (
            pad_rows(headings, &order, [1.0, 0.0]),
            pad_row(slices, &order, ActorSlice::default()),
        ),
    )
}

/// Which of `n` discs fill each of `capacity` places, `None` for padding.
fn pad_order(centres: &[Vec<P2>], n: usize, capacity: usize) -> Vec<Option<usize>> {
    if n <= capacity {
        return (0..capacity).map(|k| (k < n).then_some(k)).collect();
    }
    let nearest: Vec<f64> = (0..n)
        .map(|k| {
            centres
                .iter()
                .map(|row| row[k][0].hypot(row[k][1]))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| nearest[*a].total_cmp(&nearest[*b]));
    order.truncate(capacity);
    order.into_iter().map(Some).collect()
}

fn pad_row<T: Copy>(row: &[T], order: &[Option<usize>], padding: T) -> Vec<T> {
    order
        .iter()
        .map(|k| k.map_or(padding, |k| row[k]))
        .collect()
}

fn pad_rows<T: Copy>(rows: &[Vec<T>], order: &[Option<usize>], padding: T) -> Vec<Vec<T>> {
    rows.iter()
        .map(|row| pad_row(row, order, padding))
        .collect()
}

/// A disc forecast to move less than this over the horizon is standing
/// still ([`standing_aside`]), m.
pub const STILL_M: f64 = 0.5;

/// `(A,)` 1 for a disc of something standing still off our path, 0
/// otherwise (`EgoPolicy._standing_aside`): `collision_free`'s business, but
/// no reason to wait. Standing still is moving less than [`STILL_M`] over
/// the horizon as forecast; off our path is clear of the ego's width round
/// the route, or behind the ego.
pub fn standing_aside(
    centres: &[Vec<P2>],
    radii: &[f64],
    table: &RouteTable,
    station0_m: f64,
    limits: &Limits,
) -> Vec<f64> {
    if radii.is_empty() || centres.is_empty() {
        return vec![0.0; radii.len()];
    }
    let first = &centres[0];
    let last = &centres[centres.len() - 1];
    (0..radii.len())
        .map(|k| {
            let still = dist(last[k], first[k]) < STILL_M;
            let (s, d) = table.project(first[k]);
            let clear_of_path = d.abs() - radii[k] > limits.ego_width_m / 2.0 + 0.3;
            let behind = s < station0_m - limits.ego_rear_m();
            if still && (clear_of_path || behind) {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// `(A,)` whether a disc is a road user coming up from behind
/// ([`crate::rollout::ActorRole::Follower`]): one moving on along the route
/// faster than the ego is going now (`ego_speed_mps`) and not yet clear
/// ahead of the ego's front, or pushed out of the forecast for being behind
/// the ego. Padding, and what stands still, are not. One the ego is
/// catching up -- slower along the route than the ego, ahead of it or
/// beside it -- is not coming up from behind: the ego is, and keeps its
/// gap to it as to any obstacle.
pub fn coming_from_behind(
    centres: &[Vec<P2>],
    radii: &[f64],
    table: &RouteTable,
    station0_m: f64,
    ego_speed_mps: f64,
    config: &StlDriverConfig,
) -> Vec<bool> {
    let padding = [PADDING_DISTANCE_M, PADDING_DISTANCE_M];
    let (offsets, ego_radius) = config.ego_footprint();
    let clear_ahead = station0_m + config.limits.clear_ahead_m(&offsets, ego_radius);
    let dt = config.horizon.step_s;
    (0..radii.len())
        .map(|k| {
            if radii[k] <= 0.0 {
                return false;
            }
            let seen: Vec<(usize, P2)> = centres
                .iter()
                .enumerate()
                .map(|(t, row)| (t, row[k]))
                .filter(|(_, p)| *p != padding)
                .collect();
            match (centres.first(), seen.first(), seen.last()) {
                (Some(first), _, _) if first[k] == padding => true,
                (_, Some(&(t0, first)), Some(&(t1, last))) => {
                    let start = table.project(first).0;
                    let end = table.project(last).0;
                    let gaining =
                        t1 > t0 && (end - start) / ((t1 - t0) as f64 * dt) > ego_speed_mps;
                    start - radii[k] < clear_ahead && end - start > 0.5 && gaining
                }
                _ => false,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_green_arrow_for_the_routes_turn_lets_it_go_on_a_red() {
        let limits = Limits::default();
        let red_right = LightObservation {
            state: LightState::Red,
            distance_m: 20.0,
            green_arrows: vec![JunctionTurn::Right].into(),
        };
        let stops = |turn| light_requires_stop(Some(&red_right), &limits, 0.0, 0.0, turn);
        assert!(!stops(Some(JunctionTurn::Right)));
        assert!(stops(Some(JunctionTurn::Left)));
        assert!(stops(Some(JunctionTurn::Straight)));
        // A turn the map does not tag goes on no arrow.
        assert!(stops(None));
        assert!(goes_on_green_arrow(
            Some(&red_right),
            Some(JunctionTurn::Right)
        ));
        // Past the line, or on a green, it is no arrow that lets it go.
        let crossed = LightObservation {
            distance_m: -1.0,
            ..red_right
        };
        assert!(!goes_on_green_arrow(
            Some(&crossed),
            Some(JunctionTurn::Right)
        ));
        let green = LightObservation {
            state: LightState::Green,
            ..red_right
        };
        assert!(!goes_on_green_arrow(
            Some(&green),
            Some(JunctionTurn::Right)
        ));
    }

    #[test]
    fn green_arrows_read_as_the_turns_they_point() {
        let light: LightObservation = serde_json::from_str(
            r#"{"state": "RED", "distance_m": 5.0, "green_arrows": ["left", "straight"]}"#,
        )
        .unwrap();
        assert!(
            light.green_arrows.left && light.green_arrows.straight && !light.green_arrows.right
        );
        let none: LightObservation = serde_json::from_str(r#"{"state": "RED"}"#).unwrap();
        assert_eq!(none.green_arrows, GreenArrows::default());
        assert_eq!(
            serde_json::to_value(light.green_arrows).unwrap(),
            serde_json::json!(["left", "straight"])
        );
    }

    /// A straight route along x, and the default config with a vehicle's
    /// lateral bounds given: 1.6 m/s² and 1.0 m/s.
    fn lateral_scene() -> (RouteTable, StlDriverConfig) {
        let mut config = StlDriverConfig::default();
        config.road_users.vehicle_lateral_accel_max_mps2 = Some(1.6);
        config.road_users.vehicle_lateral_speed_max_mps = Some(1.0);
        let route: Vec<P2> = (0..150).map(|i| [i as f64 * 2.0, 0.0]).collect();
        let table = RouteTable::build(
            &route,
            config.route_table_ds_m,
            config.route_table_length_m(None),
            0.0,
        )
        .unwrap();
        (table, config)
    }

    fn vehicle_at(x: f64, y: f64, vx: f64, vy: f64) -> Actor {
        Actor {
            pose: Pose::from_xyz_yaw(x, y, 0.0, vy.atan2(vx)),
            velocity_mps: [vx, vy, 0.0],
            size_m: [4.5, 2.0],
            heading_unknown: false,
            pedestrian: false,
            two_wheeler: false,
            static_object: false,
        }
    }

    /// Feed one vehicle's sightings, `(t, y, vy)` at 0.1 s steps driving
    /// along x at 5 m/s, to a fresh [`ActorTracks`] -- with its lane's
    /// centre `lane_y` as the map's ways give it, where given -- and predict
    /// it from the last: its predicted offsets from the route over the
    /// horizon, and the lateral acceleration the tracks found.
    fn predicted_offsets(
        sightings: &[(f64, f64, f64)],
        lane_y: Option<f64>,
        table: &RouteTable,
        config: &StlDriverConfig,
    ) -> (Vec<f64>, Option<f64>) {
        let mut tracks = ActorTracks::default();
        let mut found = None;
        let mut last = None;
        for &(t, y, vy) in sightings {
            let x = 10.0 + 5.0 * t;
            let actor = vehicle_at(x, y, 5.0, vy);
            let lanes: Vec<Vec<Vec<P2>>> = lane_y
                .map(|c| vec![vec![[x, y], [x + 1.0, c], [x + 2.0, c], [x + 3.0, c]]])
                .into_iter()
                .collect();
            found = tracks.observe(
                &[actor],
                &Pose::identity(),
                table,
                &lanes,
                (t * 1e6).round() as i64,
                config,
            )[0];
            last = Some(actor);
        }
        let actor = last.unwrap();
        let shifts = lateral_shifts(&[actor], &[found], config);
        let times: Vec<f64> = (1..=config.horizon.n_steps)
            .map(|i| i as f64 * config.horizon.step_s)
            .collect();
        let (centres, velocities, yaws) = observed_in_rig(&[actor], &Pose::identity());
        let (predicted, _) =
            predict_centres(&centres, &velocities, &yaws, &shifts, table, &times, config);
        let offsets = predicted
            .iter()
            .map(|row| table.project(row[0]).1)
            .collect();
        (offsets, found)
    }

    /// In the next lane, 3.5 m to the left, at rest sideways until
    /// `start_s`; from then on accelerating towards us at 1.2 m/s², for
    /// 0.4 s: `(t, y, vy)` at 0.1 s steps.
    fn setting_out(start_s: f64) -> Vec<(f64, f64, f64)> {
        (0..=((start_s + 0.4) * 10.0).round() as usize)
            .map(|i| {
                let t = i as f64 * 0.1;
                let u = (t - start_s).max(0.0);
                (t, 3.5 - 0.6 * u * u, -1.2 * u)
            })
            .collect()
    }

    #[test]
    fn a_vehicle_setting_out_across_from_rest_is_predicted_into_our_lane() {
        let (table, config) = lateral_scene();
        // As the map has its lane, seen for 1 s.
        for (sightings, lane_y) in [(setting_out(0.6), Some(3.5))] {
            let (offsets, found) = predicted_offsets(&sightings, lane_y, &table, &config);
            let a = found.expect("a shift setting out is read");
            assert!((a + 1.2).abs() < 0.05, "{a}");
            // Within 2 s its centre is in our lane (the lead capture's
            // 1.7 m), and it stops at our lane's centre, never past it.
            assert!(
                offsets[19] < config.limits.lead_capture_half_width_m,
                "{offsets:?}"
            );
            assert!(offsets.iter().all(|d| *d >= -1e-9), "{offsets:?}");
            assert!(offsets.last().unwrap().abs() < 1e-9);
            // Never faster sideways than a vehicle may move: 1.0 m/s.
            let mut before = sightings.last().unwrap().1;
            for d in &offsets {
                assert!(before - d <= 1.0 * 0.1 + 1e-9, "{before} to {d}");
                before = *d;
            }
            // Decayed as before, it would still be out of our lane in 2 s.
            assert!(offsets_decayed(&sightings, &table, &config)[19] > 2.5);
        }
        // Without a map to say where its lane is, none is read, however
        // long it was seen keeping to it.
        let (_, found) = predicted_offsets(&setting_out(4.0), None, &table, &config);
        assert_eq!(found, None);
    }

    /// What the decay alone predicts of the last of `sightings`.
    fn offsets_decayed(
        sightings: &[(f64, f64, f64)],
        table: &RouteTable,
        config: &StlDriverConfig,
    ) -> Vec<f64> {
        let (t, y, vy) = *sightings.last().unwrap();
        let (centres, velocities, yaws) =
            observed_in_rig(&[vehicle_at(10.0 + 5.0 * t, y, 5.0, vy)], &Pose::identity());
        let times: Vec<f64> = (1..=config.horizon.n_steps)
            .map(|i| i as f64 * config.horizon.step_s)
            .collect();
        let (decayed, _) =
            predict_centres(&centres, &velocities, &yaws, &[None], table, &times, config);
        decayed.iter().map(|row| table.project(row[0]).1).collect()
    }

    #[test]
    fn a_vehicle_weaving_in_its_lane_is_not_predicted_to_cut_in() {
        let (table, config) = lateral_scene();
        // 0.15 to 0.5 m either way of its lane's centre, 3.5 m to the left,
        // at periods from 2 s (up to 4.9 m/s² sideways) to 8 s, the map
        // saying where its lane is: the acceleration it is seen with is
        // never carried on, and it is predicted as the decay alone predicts.
        for (amplitude, period) in [0.15, 0.3, 0.5]
            .into_iter()
            .flat_map(|a| [2.0, 3.0, 4.0, 6.0, 8.0].map(|p| (a, p)))
        {
            let w = std::f64::consts::TAU / period;
            let sightings: Vec<(f64, f64, f64)> = (0..=120)
                .map(|i| {
                    let t = i as f64 * 0.1;
                    (
                        t,
                        3.5 + amplitude * (w * t).sin(),
                        amplitude * w * (w * t).cos(),
                    )
                })
                .collect();
            for n in 1..=sightings.len() {
                let (offsets, found) =
                    predicted_offsets(&sightings[..n], Some(3.5), &table, &config);
                let at = sightings[n - 1].0;
                assert_eq!(
                    found, None,
                    "{amplitude} m, period {period} s, at {at:.1} s"
                );
                assert_eq!(offsets, offsets_decayed(&sightings[..n], &table, &config));
            }
        }
    }

    #[test]
    fn a_vehicle_braking_its_shift_keeps_the_decay() {
        let (table, config) = lateral_scene();
        // Moving across towards us at 0.8 m/s, braking that at 1.0 m/s².
        let sightings: Vec<(f64, f64, f64)> = (0..=5)
            .map(|i| {
                let t = i as f64 * 0.1;
                (t, 3.0 - 0.8 * t + 0.5 * t * t, -0.8 + 1.0 * t)
            })
            .collect();
        let (offsets, found) = predicted_offsets(&sightings, Some(3.5), &table, &config);
        assert_eq!(found, None);
        // What the decay alone predicts: the lateral rate now, 0.3 m/s,
        // integrated with its 1.5 s time constant.
        let (y, vy) = (sightings[5].1, sightings[5].2);
        let decay = config.limits.prediction_lateral_decay_s;
        for (i, d) in offsets.iter().enumerate() {
            let t = (i + 1) as f64 * 0.1;
            let expected = y + vy * decay * (1.0 - (-t / decay).exp());
            assert!((d - expected).abs() < 1e-6, "{d} vs {expected}");
        }
    }

    #[test]
    fn the_lane_centre_is_read_off_the_ways_the_map_gives() {
        let (table, _) = lateral_scene();
        // Its way starts where it is, 0.3 m left of its lane's centre, and
        // runs along the centre from a metre ahead.
        let ways = vec![vec![[20.0, 3.8], [21.0, 3.5], [23.0, 3.5]]];
        let centre = lane_centre_offset(&ways, &Pose::identity(), &table).unwrap();
        assert!((centre - 3.5).abs() < 1e-9, "{centre}");
        assert_eq!(lane_centre_offset(&[], &Pose::identity(), &table), None);
    }

    #[test]
    fn a_kind_with_no_lateral_accel_bound_keeps_the_decay() {
        let (_, mut config) = lateral_scene();
        config.road_users.vehicle_lateral_accel_max_mps2 = None;
        let shifts = lateral_shifts(&[vehicle_at(0.0, 3.5, 5.0, 0.0)], &[Some(-1.0)], &config);
        assert_eq!(shifts, vec![None]);
        // And one with a bound is held to it.
        let (_, config) = lateral_scene();
        let shifts = lateral_shifts(&[vehicle_at(0.0, 3.5, 5.0, 0.0)], &[Some(-3.0)], &config);
        assert_eq!(shifts[0].unwrap().accel_mps2, -1.6);
    }

    #[test]
    fn footprint_of_a_car() {
        let (offsets, radius) = footprint_discs(4.5, 2.0, 0.15);
        // radius within the tolerance of the half-width, reaching the corners
        assert!(radius <= 1.0 + 0.15 + 1e-12);
        let spacing = 4.5 / offsets.len() as f64;
        assert!(((spacing / 2.0).hypot(1.0) - radius).abs() < 1e-12);
        assert!((offsets[0] + 4.5 / 2.0 - spacing / 2.0).abs() < 1e-12);
    }

    #[test]
    fn padding_and_truncation() {
        let centres = vec![vec![[5.0, 0.0], [1.0, 0.0], [3.0, 0.0]]; 2];
        let radii = vec![0.5, 0.6, 0.7];
        let (c, r) = pad_actor_discs(&centres, &radii, 2);
        assert_eq!(r, vec![0.6, 0.7]);
        assert_eq!(c[0], vec![[1.0, 0.0], [3.0, 0.0]]);
        let (c, r) = pad_actor_discs(&centres, &radii, 5);
        assert_eq!(r, vec![0.5, 0.6, 0.7, 0.0, 0.0]);
        assert_eq!(c[1][4], [PADDING_DISTANCE_M; 2]);
    }

    #[test]
    fn light_needs_a_stopping_state_and_a_line_ahead() {
        let limits = StlDriverConfig::default().limits;
        let stops =
            |light: Option<&LightObservation>| light_requires_stop(light, &limits, 0.0, 0.0, None);
        let red = LightObservation {
            green_arrows: Default::default(),
            state: LightState::Red,
            distance_m: 10.0,
        };
        assert!(stops(Some(&red)));
        let crossed = LightObservation {
            green_arrows: Default::default(),
            distance_m: -1.0,
            ..red
        };
        assert!(!stops(Some(&crossed)));
        let green = LightObservation {
            green_arrows: Default::default(),
            state: LightState::Green,
            ..red
        };
        assert!(!stops(Some(&green)));
        assert!(!stops(None));
    }

    #[test]
    fn an_amber_light_too_near_to_stop_for_is_driven_through() {
        let limits = StlDriverConfig::default().limits;
        let speed = 8.0;
        // Exactly the room to stop short of the line, and a step nearer.
        let room = limits.stop_room_m(speed, 0.0);
        let amber = |distance_m| LightObservation {
            green_arrows: Default::default(),
            state: LightState::Yellow,
            distance_m,
        };
        assert!(light_requires_stop(
            Some(&amber(room)),
            &limits,
            speed,
            0.0,
            None
        ));
        assert!(!light_requires_stop(
            Some(&amber(room - 0.1)),
            &limits,
            speed,
            0.0,
            None
        ));
        // A red light stops us however near it is.
        let red = LightObservation {
            green_arrows: Default::default(),
            state: LightState::Red,
            ..amber(room - 0.1)
        };
        assert!(light_requires_stop(Some(&red), &limits, speed, 0.0, None));
        // Too near at speed, but not once slow enough to stop.
        assert!(light_requires_stop(
            Some(&amber(room - 0.1)),
            &limits,
            0.0,
            0.0,
            None
        ));
    }
}
