//! The policy step (`policy.py`'s `EgoPolicy.drive`), as a pure function of
//! its input and the driver's memory.
//!
//! [`StlDriver::step`] takes one [`StepInput`] -- plain data a binding
//! translates a runtime's `DriveContext` into -- and returns one
//! [`StepOutput`]: the trajectory, the turn-indicator command and every
//! debug scalar the Python policy reports, under the same names. What the
//! policy carries from one step to the next is [`Memory`], held inside the
//! driver: one driver per session.

use serde::{Deserialize, Serialize};

use crate::config::StlDriverConfig;
use crate::crosswalk::{arrow_crosswalks, read_crosswalk, CrosswalkMemory, CrosswalkObservation};
use crate::fallback::{hold_plan, trajectory, PlanPoint};
use crate::frenet::{
    distance_behind_start, shift_route, turnable_room, turnable_shift, RouteTable, P2,
};
use crate::geometry::Pose;
use crate::hook::{read_hook, HookReading, HookTurn};
use crate::jsonf;
use crate::keep_lateral::{EgoAlong, KeepLateral};
use crate::oncoming::{read_oncoming, OncomingReading};
use crate::optimizer::{Clock, Optimizer, PlanSolution};
use crate::passing::{
    choose_pass, find_stopped_obstacle, is_parked, least_clearing_widen, on_any_box, pass_back_m,
    pass_offsets, pass_shift, room_shift, runs_the_route_way, share_a_box, stage_wait_m,
    stopped_obstacle_members, way_across_is_clear, way_round_is_clear, BoxXY, LaneBeside, Obstacle,
    PassGeometry, PassSweep, PassingHistory, SetOut, ShiftRoom, Sight, STALL_WAIT_S,
    STALL_WIDEN_MPS,
};
use crate::perception::{
    actors_in_rig, coming_from_behind, forecast_actors_with, goes_on_green_arrow, pad_actors,
    read_traffic_light, standing_aside, Actor, ActorTracks, LightObservation, TrafficLight,
};
use crate::road::{offsets_on_road, PrecomputedExtents, RoadMap};
use crate::rollout::{
    braking_need_mps2, kinematics, plan_xy_paced, speed_reference, ActorRole, Envelope, Plan,
    RolloutInputs,
};
use crate::rules::{build_passing_rules, build_rules, build_signalling_rules};
use crate::ruleset::{validate_rules, Rule, RuleSet};
use crate::signalling::{
    choose_indicator_in, indicator_command, Situation, TurnIndicator, SIGNALLING_COLUMNS,
};
use crate::signals::Signal;
use crate::signals::{col, DRIVING_COLUMNS};
use crate::speed_limit::{posted_zones, SpeedLimitObservation};
use crate::stop_sign::{read_stop_line, waited_s, StopLineObservation, StopSignMemory};
use crate::turning::{turn_span_on, turn_zone, JunctionSpan, JunctionTurn};
use crate::Error;

/// The longest interval the acceleration anchor is rate-limited over: a
/// longer gap between two steps is treated as this long.
pub const MAX_ANCHOR_INTERVAL_S: f64 = 1.0;

/// How far, m, the road cuts a held lane change's offset back ahead of the
/// ego for the lane it keeps to to count as running out
/// (`Memory::lane_end_hold_xy`): a lane that ends, not one a little narrow
/// for the ego off its centre, or an edge drawn a few centimetres in.
pub const LANE_END_RUNS_OUT_M: f64 = 0.5;

/// Where a lane running out starts to: the road cuts the held offset back
/// by more than this, m, from there on to where it runs out.
pub const LANE_END_CUT_M: f64 = 0.02;

/// How far, m, the route has to have left the lane it sets out on for its
/// move across onto the lane beside to have begun
/// ([`RouteLaneChange::start_m`]): past a route's wobble about the lane's
/// centre, short of where an ego tracking it has moved off its lane.
pub const ROUTE_LANE_CHANGE_START_M: f64 = 0.1;

/// The route's own lane change, read at the ego
/// ([`StepInput::lane_change_offsets_m`], [`route_lane_change`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteLaneChange {
    /// How far along the route from the ego its move across begins, m:
    /// where it has left the centre of the lane it sets out from by
    /// [`ROUTE_LANE_CHANGE_START_M`]; negative once the ego is past there.
    pub start_m: f64,
    /// How far across the route still moves ahead of the ego, m, positive
    /// left: the centre of the lane it moves onto less where the route is
    /// at the ego.
    pub route_m: f64,
    /// How far off the lane the route's first waypoint is on the route is
    /// at the ego, m ([`StepInput::lane_change_offsets_m`]).
    pub at_ego_m: f64,
    /// The centre of the lane the move sets out from, in the same terms.
    pub from_m: f64,
    /// The centre of the lane it moves onto.
    pub to_m: f64,
    /// The side it moves to: +1 left, -1 right.
    pub side: f64,
    /// Whether the route is on the new lane at the ego already, the ego
    /// still on its way across (the lane change remembered): not held.
    pub under_way: bool,
}

/// The route's lane change the ego has still to make, for an ego at the
/// rig's origin `ego_off_m` off the route (positive left): with
/// `under_way` (the side of the lane change the ego is making), the one the
/// route has made by the ego, while the ego is more than `settled_m` short
/// of the centre of the lane the route is on there; else the first of
/// `changes_at` (the waypoints where the map says the route moves onto the
/// lane beside) from the centre of one lane to that of the next, at least
/// `min_m` apart, that the ego is not yet within `settled_m` of the end of
/// -- measured on the lanes' centres (`centres`), not on the route's
/// wobble about them. One the other way starting within `lead_m` ahead,
/// before the route has settled on the new lane, comes before the one under
/// way: the route gave that up. A second lane change, back or on, is the next one,
/// not part of the first. `None` when the offsets and centres are not one
/// per waypoint, not finite, or the route makes no such change.
#[allow(clippy::too_many_arguments)]
pub fn route_lane_change(
    route: &[[f64; 3]],
    offsets: &[f64],
    centres: &[f64],
    changes_at: &[usize],
    under_way: Option<f64>,
    ego_off_m: f64,
    lead_m: f64,
    min_m: f64,
    settled_m: f64,
) -> Option<RouteLaneChange> {
    let n = route.len();
    if n < 2
        || offsets.len() != n
        || centres.len() != n
        || !offsets.iter().chain(centres).all(|o| o.is_finite())
    {
        return None;
    }
    let xy: Vec<P2> = route.iter().map(|p| [p[0], p[1]]).collect();
    let arc = crate::frenet::arc_lengths(&xy);
    // The foot of the ego on the route: its segment, station and the
    // offset there.
    let mut best = f64::INFINITY;
    let mut at = (0, 0.0, offsets[0]);
    for (i, w) in xy.windows(2).enumerate() {
        let d = [w[1][0] - w[0][0], w[1][1] - w[0][1]];
        let length2 = d[0] * d[0] + d[1] * d[1];
        let t = if length2 > 0.0 {
            (-(w[0][0] * d[0] + w[0][1] * d[1]) / length2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let foot = [w[0][0] + t * d[0], w[0][1] + t * d[1]];
        let d2 = foot[0] * foot[0] + foot[1] * foot[1];
        if d2 < best {
            best = d2;
            at = (
                i,
                arc[i] + t * (arc[i + 1] - arc[i]),
                offsets[i] + t * (offsets[i + 1] - offsets[i]),
            );
        }
    }
    let (segment, station, at_ego_m) = at;
    // Where the ego is, off the lane the route's first waypoint is on.
    let ego_m = at_ego_m + ego_off_m;
    let next = changes_at
        .iter()
        .filter(|&&c| c > 0 && c < n)
        .find_map(|&c| {
            let (from_m, to_m) = (centres[c - 1], centres[c]);
            if (to_m - from_m).abs() < min_m {
                return None;
            }
            // Done: the ego past it and settled on the new lane.
            if arc[c] <= station && (to_m - ego_m).abs() < settled_m {
                return None;
            }
            let side = if to_m > from_m { 1.0 } else { -1.0 };
            // Where it leaves the lane it sets out from: where it is
            // `ROUTE_LANE_CHANGE_START_M` towards the new lane from where
            // it ran along that lane -- the median of its offsets there,
            // since the last lane change, whatever it wobbles or however
            // far off the lane's centre it runs -- the last such waypoint
            // before it.
            let since = changes_at
                .iter()
                .copied()
                .filter(|&p| p < c)
                .max()
                .unwrap_or(0);
            let mut along: Vec<f64> = offsets[since..c].iter().map(|o| side * o).collect();
            along.sort_by(f64::total_cmp);
            let settled = along[along.len() / 2];
            let mut start = c;
            while start > since && side * offsets[start - 1] > settled + ROUTE_LANE_CHANGE_START_M {
                start -= 1;
            }
            Some((
                c,
                RouteLaneChange {
                    start_m: arc[start] - station,
                    route_m: to_m - at_ego_m,
                    at_ego_m,
                    from_m,
                    to_m,
                    side,
                    under_way: false,
                },
            ))
        });
    if let Some(side) = under_way {
        let to_m = centres[segment];
        // A lane change the route makes the other way within `lead_m`
        // before it has settled on the new lane comes first: the route gave
        // up the one under way. One after it has is the next one, made once
        // this one is done.
        let given_up = next.is_some_and(|(c, change)| {
            change.side != side
                && change.start_m <= lead_m
                && !(segment..c.max(segment)).any(|j| (offsets[j] - to_m).abs() < settled_m)
        });
        if !given_up && side * (to_m - ego_m) > settled_m {
            return Some(RouteLaneChange {
                start_m: -station,
                route_m: to_m - at_ego_m,
                at_ego_m,
                from_m: to_m - side * (to_m - ego_m).abs(),
                to_m,
                side,
                under_way: true,
            });
        }
    }
    next.map(|(_, change)| change)
}

/// How far the road reaches either side of each route waypoint, as a map
/// would say (`MapFiles.drivable_extent`), computed by the caller.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadExtents {
    pub left_m: Vec<f64>,
    pub right_m: Vec<f64>,
}

/// One step's input: what the Python policy reads off a `DriveContext`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepInput {
    /// The step's time (`DriveContext.time_now_us`).
    pub time_now_us: i64,
    /// Route waypoints in the rig frame (`route_waypoints_in_rig`).
    #[serde(default)]
    pub route: Vec<[f64; 3]>,
    /// The ego pose, rig to local (`latest_pose`); `None` before the first.
    #[serde(default)]
    pub anchor: Option<Pose>,
    /// The ego's speed, m/s.
    #[serde(default)]
    pub speed_mps: f64,
    /// The measured longitudinal acceleration; `None` without a dynamic state
    /// (read as 0). Non-finite values may be written `"nan"`, `"inf"`.
    #[serde(default, with = "crate::jsonf::opt")]
    pub accel_mps2: Option<f64>,
    /// Other actors, in the local frame.
    #[serde(default)]
    pub actors: Vec<Actor>,
    /// The light governing the ego, when the runtime reports one.
    #[serde(default)]
    pub traffic_light: Option<LightObservation>,
    /// The posted speed limit; 0 when unknown.
    #[serde(default)]
    pub speed_limit_mps: f64,
    /// A velocity limit the runtime set for the ego; `None` for none.
    #[serde(default, with = "crate::jsonf::opt")]
    pub velocity_limit_mps: Option<f64>,
    /// How far off its route the runtime asks the ego to drive, positive
    /// left; 0 for none.
    #[serde(default)]
    pub lateral_offset_m: f64,
    /// Where the road is around each route waypoint, when a map can say;
    /// `None` drives lateral offsets as asked.
    #[serde(default)]
    pub road_extents: Option<RoadExtents>,
    /// How far along the route ahead the next junction starts, m, when a
    /// map can say (0 inside one); `None` when unknown or none is near.
    #[serde(default, with = "crate::jsonf::opt")]
    pub junction_ahead_m: Option<f64>,
    /// How far along the route ahead that junction ends, m, when a map can
    /// say; `None` when unknown.
    #[serde(default, with = "crate::jsonf::opt")]
    pub junction_exit_m: Option<f64>,
    /// The turn the map tags the route's way through that junction
    /// (`left`, `right` or `straight`), when it says one; `None` reads the
    /// turn off how far the route swings alone.
    #[serde(default)]
    pub junction_turn: Option<JunctionTurn>,
    /// The stop lines no light governs that the route crosses, in order
    /// along it, when a map can say; empty when unknown or none. Which one
    /// is stopped at is `stop_sign::read_stop_line`'s to choose.
    #[serde(default)]
    pub stop_lines: Vec<StopLineObservation>,
    /// The posted speeds along the route, in order along it, when a map can
    /// say; empty when unknown or none. Each is a speed zone
    /// ([`crate::speed_limit`]), under a velocity limit the runtime sets too.
    #[serde(default)]
    pub speed_limits: Vec<SpeedLimitObservation>,
    /// The crosswalks the route crosses, in order along it, when a map can
    /// say; empty when unknown or none. Which one is yielded at is
    /// `crosswalk::read_crosswalk`'s to choose.
    #[serde(default)]
    pub crosswalks: Vec<CrosswalkObservation>,
    /// Each of `actors`' ways along the map's lanes, in their order: from
    /// where it is, along the lanelet it is on and those that follow, every
    /// branch, through the first junction it goes through (the policy's
    /// `lane_paths`), polylines in the local frame. Empty when the map cannot
    /// say; an actor on no lane has none. What `oncoming::read_oncoming`
    /// reads a road user's way along.
    #[serde(default)]
    pub actor_lanes: Vec<Vec<Vec<P2>>>,
    /// The side of the road traffic keeps to on the map, `"left"` or
    /// `"right"`, when it says (the policy reads its OpenDRIVE's road
    /// `rule`); `None` when it does not. The config's `driving_side` wins
    /// over it ([`StlDriverConfig::across_side`]).
    #[serde(default)]
    pub driving_side: Option<String>,
    /// How far from the ego the runtime reports road users, m, when it says
    /// (the runtime's `actor_horizon_m`, or its forward sensors' range when
    /// that is shorter): road beyond it is unseen, not empty. `None` -- or
    /// infinite -- for unknown, and then road no reported actor covers
    /// counts as empty, as it did before the runtime said (#3721).
    #[serde(default, with = "crate::jsonf::opt")]
    pub actor_range_m: Option<f64>,
    /// How the route runs along the map's lanes, when a map can say: how
    /// far off the lane its first waypoint is on the route is at each of its
    /// waypoints, m, positive left, one per `route` waypoint, measured on
    /// along the lanes it goes through -- 0 along that lane, a lane's width
    /// once on the lane beside it (the policy's `LanePaths.route_lanes`).
    /// Empty when the map cannot say; of another length than `route`, or
    /// not finite, it is not read. [`route_lane_change`] reads it.
    #[serde(default)]
    pub lane_change_offsets_m: Vec<f64>,
    /// Where the centre of the lane each route waypoint is on is, in the
    /// same terms as `lane_change_offsets_m`, one per waypoint: 0 along the
    /// lane the first is on, about a lane's width on the lane beside it.
    /// What a lane change is measured on (where the route is headed on each
    /// lane), not the route's wobble about the centre. Empty when the map
    /// cannot say.
    #[serde(default)]
    pub lane_centres_m: Vec<f64>,
    /// The waypoints where the route moves onto the lane beside, as the
    /// map relates the two (a lanelet sharing a bound with the one it
    /// leaves), in order: its lane changes. Not a lane that bends, nor a
    /// turn. Empty for none, or when the map cannot say.
    #[serde(default)]
    pub lane_changes_at: Vec<usize>,
    /// Which way the lane beside each route waypoint's lane runs, one
    /// `[left, right]` per `route` waypoint, as the map relates them
    /// (`same`: a lanelet sharing the bound the same way round; `opposite`:
    /// one sharing it inverted, or one that may be driven either way;
    /// `null`: neither, or the waypoint is on no lane). Empty when the map
    /// cannot say; of another length than `route` it is not read. A pass
    /// into a lane that runs the route's way all along the band reckons
    /// unseen traffic coming up behind in it, not coming the other way
    /// ([`Sight::needed_m`]).
    #[serde(default)]
    pub lanes_beside: Vec<[Option<LaneBeside>; 2]>,
}

impl StepInput {
    /// The range road users are reported within, m, when the runtime gives
    /// a finite one (`actor_range_m`); a negative one reads as 0.
    pub fn actor_range(&self) -> Option<f64> {
        self.actor_range_m
            .filter(|m| m.is_finite())
            .map(|m| m.max(0.0))
    }

    /// The junction ahead, when the map says where it starts and ends.
    pub fn junction(&self) -> Option<JunctionSpan> {
        let entry_m = self
            .junction_ahead_m
            .filter(|m| m.is_finite() && *m >= 0.0)?;
        let exit_m = self
            .junction_exit_m
            .filter(|m| m.is_finite() && *m >= entry_m)?;
        Some(JunctionSpan {
            entry_m,
            exit_m,
            turn: self.junction_turn,
        })
    }
}

/// One step's output (`DriveResult`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepOutput {
    pub trajectory: Vec<PlanPoint>,
    /// The runners-up, for inspection (`sampled_trajectories_in_rig`).
    #[serde(default)]
    pub sampled_trajectories: Vec<Vec<PlanPoint>>,
    pub turn_indicator: TurnIndicator,
    /// The step explained in the specification's terms, in the order the
    /// Python policy builds its dictionary.
    #[serde(with = "jsonf::map")]
    pub debug_scalars: Vec<(String, f64)>,
}

impl StepOutput {
    /// A debug scalar by name.
    pub fn scalar(&self, name: &str) -> Option<f64> {
        self.debug_scalars
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
    }
}

/// One step's output with what produced it: the rollout inputs the search
/// was given and its solution, when there was a search.
#[derive(Clone, Debug, PartialEq)]
pub struct StepTrace {
    pub output: StepOutput,
    pub inputs: Option<RolloutInputs>,
    pub solution: Option<PlanSolution>,
}

/// `boxes` carried by `pose`: from the rig frame to the local one, or back
/// by its inverse.
fn moved_boxes(pose: &Pose, boxes: &[BoxXY]) -> Vec<BoxXY> {
    boxes
        .iter()
        .map(|&(centre, heading, length, width)| {
            let c = pose.transform_point([centre[0], centre[1], 0.0]);
            let h = pose.rotate([heading[0], heading[1], 0.0]);
            ([c[0], c[1]], [h[0], h[1]], length, width)
        })
        .collect()
}

/// What [`StlDriver::pass_offsets`] makes of a stopped vehicle in the way.
enum Pass {
    /// Nothing to go round.
    None,
    /// A parked vehicle the passing rules have not yet called for going
    /// round, `shift` m off the route (positive left).
    Pending { shift: f64 },
    /// Going round: the offset at each route waypoint, the waypoint where
    /// the ego is headed, and the room the road leaves either side of the
    /// route there (`None` with no map to say).
    Going {
        offsets: Vec<f64>,
        target: usize,
        room: Option<ShiftRoom>,
    },
}

/// A staged pass ([`stage_wait_m`]): round the first of parked vehicles
/// that would otherwise be gone round as one, back into the ego's lane
/// between them, and there waiting for the way round the next.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PassStage {
    /// The boxes of the vehicles it goes round, local frame, nearest first.
    pub boxes: Vec<BoxXY>,
    /// Where, in the local frame, the ego's rig waits after them: on the
    /// route as published, where the pass has given its shift all back.
    pub wait_xy: P2,
}

/// What one rollout carries from one step to the next (`_RolloutMemory`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    /// Last step's answer, to start this step's search from.
    #[serde(default)]
    pub warm_start: Option<Plan>,
    /// `d''` of last step's plan at its first row, where this step starts
    /// ([`RolloutInputs::offset_curve0`]); `None` where last step's plan was
    /// no optimized one (a hold, a fallback) or there was none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_curve0: Option<f64>,
    /// The acceleration the last plan was anchored at, and when.
    pub anchor_accel_mps2: Option<f64>,
    pub anchor_time_us: Option<i64>,
    /// Last step's reading of the light.
    pub light: Option<TrafficLight>,
    /// The stop lines no light governs: the one ahead, and those stopped at.
    #[serde(default)]
    pub stop_sign: StopSignMemory,
    /// The crosswalk yielded at, and who has left the crosswalks ahead.
    #[serde(default)]
    pub crosswalk: CrosswalkMemory,
    /// Last step's stop for road users coming up from behind on the side of
    /// the turn ahead (`hook::read_hook`), and what it found.
    #[serde(default)]
    pub hook: Option<TrafficLight>,
    #[serde(skip)]
    pub hook_found: HookReading,
    /// The stop for oncoming vehicles going straight on across the turn
    /// ahead (`oncoming::read_oncoming`), and what it found.
    #[serde(default)]
    pub oncoming: Option<TrafficLight>,
    #[serde(skip)]
    pub oncoming_found: OncomingReading,
    /// Set once the map has failed to say where the road is.
    pub road_unreadable: bool,
    /// The turn indicator last shown.
    pub indicator: TurnIndicator,
    /// When it was switched to that, us; `None` before the first step.
    #[serde(default)]
    pub indicator_since_us: Option<i64>,
    /// What the passing rules read of the past.
    pub passing_history: PassingHistory,
    /// How each other actor has been moving across the route: what its
    /// predicted lateral acceleration is read from
    /// ([`crate::perception::ActorTracks`]).
    #[serde(default)]
    pub actor_tracks: ActorTracks,
    /// Where, in the local frame, the ego began going round a stopped
    /// vehicle; `None` when it is not.
    pub pass_start_xy: Option<P2>,
    /// The boxes of the vehicles being gone round -- more than one when
    /// gone round as one ([`Obstacle::joined`]) -- local frame, nearest
    /// first: `(centre, heading, length, width)`. Empty when no pass is
    /// under way.
    #[serde(default)]
    pub passed_boxes: Vec<BoxXY>,
    /// How far the pass under way has widened its shift since it stalled
    /// ([`StlDriver::track_pass_stall`]), m.
    #[serde(default)]
    pub pass_widen_m: f64,
    /// How far the road beside the pass's obstacle lets its shift widen,
    /// m: infinite with no map. Set every step a pass is looked for.
    #[serde(skip, default = "unbounded")]
    pub pass_widen_room_m: f64,
    /// Whether the light the last plan stopped for bears on the pass, as
    /// the passing rules read it (`red`, [`StlDriver::pass_offsets`]): one
    /// the obstacle may be queued at, or one the ego would stop for beside
    /// it. Set every step a pass is looked for.
    #[serde(skip)]
    pub pass_red: bool,
    /// How fast the ego went as the pass under way set out from its lane,
    /// m/s: what its tapers are laid out for ([`pass_offsets`]).
    #[serde(default)]
    pub pass_speed_mps: f64,
    /// Where, on the route as published, the ego's rig waits while a pass
    /// round a parked vehicle is pending: as far back as a pass setting out
    /// from rest takes its shift on over ([`PassGeometry::hold_back_m`]).
    /// `None` with no pass pending.
    #[serde(default)]
    pub pass_hold_m: Option<f64>,
    /// The staged pass under way, or waiting between its vehicles for the
    /// way round the next: `None` with none.
    #[serde(default)]
    pub pass_stage: Option<PassStage>,
    /// Where, in this step's rig frame, the ego's rig waits while a staged
    /// pass is under way or waits ([`PassStage::wait_xy`]): a point, as
    /// `lane_end_hold_xy` is, the plan running along the shifted route
    /// while it goes round. `None` with no staged pass.
    #[serde(skip)]
    pub pass_wait_xy: Option<P2>,
    /// Where, in this step's rig frame, the ego's front stops while a lane
    /// change is held and the lane it keeps to meanwhile runs out ahead: a
    /// point of the held route short of where the road no longer has room
    /// for it (a shoulder tapering to its end, a lane that ends), so it
    /// waits there for the way across rather than driving on into the
    /// road's edge. A point, not a station, because the plan runs along the
    /// held route, whose stations differ from the published one's round a
    /// bend. `None` while no lane change is held, or the lane goes on.
    #[serde(default)]
    pub lane_end_hold_xy: Option<[f64; 2]>,
    /// Since when, s, the pass under way has stood still; `None` while it
    /// moves.
    #[serde(default)]
    pub pass_stalled_since: Option<f64>,
    /// Whether the ego is making a turn through a junction ([`turn_span`]).
    #[serde(default)]
    pub turning: bool,
    /// The ego's offset from the route as published when it last kept to
    /// its lane -- not moving across, not going round anything -- m: until
    /// it is `lane_change_settled_m` off it, a pass may still wait for the
    /// way round to clear.
    #[serde(default)]
    pub lane_anchor_m: Option<f64>,
    /// The side of the route's own lane change the ego is making, +1 left
    /// or -1 right ([`route_lane_change`]), from when it is signalled until
    /// the ego has settled on the new lane: the route starts level with the
    /// ego, so once the ego is past where the route moves onto the lane
    /// beside the map no longer says it changes lanes there.
    #[serde(default)]
    pub route_lane_change_side: Option<f64>,
    /// Whether the ego has gone round something and is not back in its
    /// lane yet (within `lane_change_settled_m` of where it is asked to
    /// drive).
    #[serde(default)]
    pub pass_back: bool,
}

impl StepTrace {
    fn bare(output: StepOutput) -> StepTrace {
        StepTrace {
            output,
            inputs: None,
            solution: None,
        }
    }
}

/// Debug scalars, in insertion order, a later value replacing an earlier.
#[derive(Default)]
struct Scalars(Vec<(String, f64)>);

impl Scalars {
    fn set(&mut self, name: impl Into<String>, value: f64) {
        let name = name.into();
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some(entry) => entry.1 = value,
            None => self.0.push((name, value)),
        }
    }

    fn extend(&mut self, other: Scalars) {
        for (n, v) in other.0 {
            self.set(n, v);
        }
    }
}

/// Where the ego is: the route table and its `(station, offset)` on it.
type Frame = (RouteTable, f64, f64);

fn unbounded() -> f64 {
    f64::INFINITY
}

/// The STL driver (`EgoPolicy`), for one session.
pub struct StlDriver {
    config: StlDriverConfig,
    signalling_rules: RuleSet,
    passing_rules: RuleSet,
    optimizer: Optimizer,
    /// The ego as passing sees it: fixed by the config.
    pass_geometry: PassGeometry,
    memory: Memory,
    clock: Option<Box<dyn Clock + Send>>,
    /// The step's phases, timed when a clock is given for them
    /// ([`StlDriver::set_profile_clock`]).
    profile: Option<StepProfile>,
}

/// How long the phases of the last step took, s, read off a clock of its
/// own: nothing on the decision path reads it.
struct StepProfile {
    clock: Box<dyn Clock + Send>,
    last_s: f64,
    spans: Vec<(&'static str, f64)>,
}

impl std::fmt::Debug for StlDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StlDriver")
            .field("config", &self.config)
            .field("memory", &self.memory)
            .finish_non_exhaustive()
    }
}

impl StlDriver {
    /// A driver with the default rule sets for `config`.
    pub fn new(config: StlDriverConfig) -> Result<StlDriver, Error> {
        StlDriver::with_rules(config, None, None, None)
    }

    /// A driver whose specification, signalling or passing rules may be
    /// replaced; a replacement is validated against this config's horizons
    /// as the Python policy does. An ego whose turning is not given is
    /// refused ([`StlDriverConfig::check_ego`]).
    pub fn with_rules(
        config: StlDriverConfig,
        rules: Option<Vec<Rule>>,
        signalling_rules: Option<Vec<Rule>>,
        passing_rules: Option<Vec<Rule>>,
    ) -> Result<StlDriver, Error> {
        config.validate()?;
        config.check_ego()?;
        StlDriver::assembled(config, rules, signalling_rules, passing_rules)
    }

    /// Refuse what [`StlDriver::with_rules`] refuses but the ego: a config
    /// that is not one, or rules that do not fit its horizons. For a policy
    /// that holds a config with no vehicle in it, before any session lends
    /// it one (the Python `EgoPolicy`).
    pub fn check_rules(
        config: StlDriverConfig,
        rules: Option<Vec<Rule>>,
        signalling_rules: Option<Vec<Rule>>,
        passing_rules: Option<Vec<Rule>>,
    ) -> Result<(), Error> {
        config.validate()?;
        StlDriver::assembled(config, rules, signalling_rules, passing_rules).map(|_| ())
    }

    fn assembled(
        config: StlDriverConfig,
        rules: Option<Vec<Rule>>,
        signalling_rules: Option<Vec<Rule>>,
        passing_rules: Option<Vec<Rule>>,
    ) -> Result<StlDriver, Error> {
        let rules = match rules {
            Some(r) => {
                validate_rules(&r, config.horizon.n_steps)?;
                r
            }
            None => build_rules(&config)?,
        };
        let signalling = match signalling_rules {
            Some(r) => {
                validate_rules(&r, config.signalling.n_samples())?;
                r
            }
            None => build_signalling_rules(&config)?,
        };
        let passing = match passing_rules {
            Some(r) => {
                validate_rules(&r, config.passing.n_samples())?;
                r
            }
            None => build_passing_rules(&config)?,
        };
        Ok(StlDriver {
            signalling_rules: RuleSet::new(signalling, &SIGNALLING_COLUMNS)?,
            passing_rules: RuleSet::new(passing, &crate::passing::PASSING_COLUMNS)?,
            optimizer: Optimizer::new(RuleSet::new(rules, &DRIVING_COLUMNS)?, config.clone()),
            pass_geometry: PassGeometry::new(&config),
            config,
            memory: Memory::default(),
            clock: None,
            profile: None,
        })
    }

    pub fn config(&self) -> &StlDriverConfig {
        &self.config
    }

    pub fn rules(&self) -> &RuleSet {
        &self.optimizer.rules
    }

    pub fn signalling_rules(&self) -> &RuleSet {
        &self.signalling_rules
    }

    pub fn passing_rules(&self) -> &RuleSet {
        &self.passing_rules
    }

    pub fn optimizer(&self) -> &Optimizer {
        &self.optimizer
    }

    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut Memory {
        &mut self.memory
    }

    /// Forget everything carried between steps, as at a session's start.
    pub fn reset(&mut self) {
        self.memory = Memory::default();
    }

    /// Give the driver a clock: the solve is then timed
    /// (`stl_solve_seconds`) and `OptimizerConfig::time_budget_s` applies.
    pub fn set_clock(&mut self, clock: Option<Box<dyn Clock + Send>>) {
        self.clock = clock;
    }

    /// Time each step's phases on `clock` (`None`: time none, the default):
    /// [`StlDriver::take_profile`] hands them over. Only the timing reads
    /// it, so a step plans the same with it as without.
    pub fn set_profile_clock(&mut self, clock: Option<Box<dyn Clock + Send>>) {
        self.profile = clock.map(|clock| StepProfile {
            clock,
            last_s: 0.0,
            spans: Vec::new(),
        });
    }

    /// The phases of the last step, in order, each with the seconds it
    /// took: `core.route` (where the ego is on its route, going round, the
    /// indicator), `core.inputs` (the rollout's inputs: the road users'
    /// predictions, the rules' gates), `core.search` (the optimizer's) and
    /// `core.output` (the plan's trajectories and debug scalars). A step
    /// with no plan to make has only the phases it went through. Empty
    /// while no profile clock is set.
    pub fn take_profile(&mut self) -> Vec<(&'static str, f64)> {
        self.profile
            .as_mut()
            .map(|p| std::mem::take(&mut p.spans))
            .unwrap_or_default()
    }

    /// Ends the phase `name` of the step being profiled, if one is.
    fn mark(&mut self, name: &'static str) {
        if let Some(p) = self.profile.as_mut() {
            let now = p.clock.now_s();
            p.spans.push((name, now - p.last_s));
            p.last_s = now;
        }
    }

    /// One policy step, reading the road from `input.road_extents`.
    pub fn step(&mut self, input: &StepInput) -> StepOutput {
        self.step_traced(input).output
    }

    /// [`StlDriver::step`], with the rollout inputs and the solution.
    pub fn step_traced(&mut self, input: &StepInput) -> StepTrace {
        match &input.road_extents {
            Some(extents) => {
                let mut road = PrecomputedExtents {
                    left: &extents.left_m,
                    right: &extents.right_m,
                };
                self.step_traced_with_road(input, Some(&mut road))
            }
            None => self.step_traced_with_road(input, None),
        }
    }

    /// One policy step, asking `road` where the road is (`None`: lateral
    /// offsets are driven as asked).
    pub fn step_with_road(
        &mut self,
        input: &StepInput,
        road: Option<&mut dyn RoadMap>,
    ) -> StepOutput {
        self.step_traced_with_road(input, road).output
    }

    /// [`StlDriver::step_with_road`], with the rollout inputs and the
    /// solution.
    pub fn step_traced_with_road(
        &mut self,
        input: &StepInput,
        road: Option<&mut dyn RoadMap>,
    ) -> StepTrace {
        if let Some(p) = self.profile.as_mut() {
            p.spans.clear();
            p.last_s = p.clock.now_s();
        }
        let trace = self.planned_step(input, road);
        self.mark("core.output");
        trace
    }

    /// [`StlDriver::step_traced_with_road`], its phases marked.
    fn planned_step(&mut self, input: &StepInput, mut road: Option<&mut dyn RoadMap>) -> StepTrace {
        let config = self.config.clone();
        let speed_mps = input.speed_mps;
        let accel =
            self.plausible_acceleration(input.accel_mps2.unwrap_or(0.0), Some(input.time_now_us));
        // The curvature last step's plan steers at where this step starts:
        // kept only for a step that ends in an optimized plan.
        let offset_curve0 = self.memory.offset_curve0.take();
        let route = &input.route;
        let Some(anchor) = input.anchor.filter(|_| route.len() >= 2) else {
            // Not an error: the route has not arrived yet.
            return StepTrace::bare(StepOutput {
                trajectory: hold_plan(input.time_now_us, speed_mps, &config),
                sampled_trajectories: Vec::new(),
                turn_indicator: TurnIndicator::NoCommand,
                debug_scalars: vec![
                    ("stl_no_route".into(), 1.0),
                    ("current_speed_mps".into(), speed_mps),
                ],
            });
        };

        let velocity_limit = input.velocity_limit_mps.filter(|v| v.is_finite());
        let target_speed = config.target_speed_mps(input.speed_limit_mps, velocity_limit);
        let offset = if input.lateral_offset_m.is_finite() {
            input.lateral_offset_m
        } else {
            0.0
        };
        // Where the ego is on the route as published.
        let published = self.locate_ego(route, velocity_limit).ok();
        let ego_offset = published.as_ref().map(|f| f.2);
        let mut offset_here = offset;
        let mut pass_scalars = Scalars::default();
        let mut shifted: Option<Vec<[f64; 3]>> = None;
        let mut unshifted: Option<Frame> = None;
        let mut passing = false;
        // While a pass is under way, the room either side of its shifted
        // route at each waypoint ([`RolloutInputs::lane_room_m`]).
        let mut lane_room: Option<Vec<[f64; 2]>> = None;
        // Where a pass round a stopped vehicle takes the ego, off the route.
        let mut pass_target: Option<f64> = None;
        // Set again below while a pass is pending, or staged.
        self.memory.pass_hold_m = None;
        self.memory.pass_wait_xy = None;
        // Set again below while a lane change is held short of its lane's end.
        self.memory.lane_end_hold_xy = None;
        if offset != 0.0 {
            // As far as keeps the shifted route turnable, as a held lane.
            let offset = match published.as_ref() {
                Some((table, station0, _)) => {
                    let (left, right) =
                        turnable_shift(table, *station0, config.max_curvature_at(speed_mps));
                    offset.clamp(-right, left)
                }
                None => offset,
            };
            let asked = vec![offset; route.len()];
            let offsets = self.offsets_on_road(
                route,
                &anchor,
                &asked,
                road.as_mut().map(|r| &mut **r as &mut dyn RoadMap),
            );
            offset_here = offsets[0];
            shifted = Some(shift_route(route, &offsets));
        } else if let Some(frame) = published.clone() {
            let (pass, scalars) = self.pass_offsets(
                route,
                &anchor,
                input,
                &frame,
                target_speed,
                road.as_mut().map(|r| &mut **r as &mut dyn RoadMap),
            );
            pass_scalars = scalars;
            match pass {
                Pass::Going {
                    offsets,
                    target,
                    room,
                } => {
                    passing = true;
                    let asked = offsets;
                    let offsets = self.offsets_on_road(
                        route,
                        &anchor,
                        &asked,
                        road.as_mut().map(|r| &mut **r as &mut dyn RoadMap),
                    );
                    if offsets != asked {
                        // What the road leaves of `pass_shift_m`.
                        pass_scalars.set("pass_shift_on_road_m", widest_shift(&offsets));
                    }
                    pass_target = Some(offsets[target]);
                    // How far either side of the shifted route the room
                    // reaches, at each waypoint.
                    lane_room = room.map(|room| {
                        offsets
                            .iter()
                            .enumerate()
                            .map(|(i, o)| {
                                let side = |m: &[f64]| m.get(i).copied().unwrap_or(f64::INFINITY);
                                [side(&room.left_m) - o, side(&room.right_m) + o]
                            })
                            .collect::<Vec<[f64; 2]>>()
                    });
                    shifted = Some(shift_route(route, &offsets));
                }
                Pass::Pending { shift } => {
                    pass_target = Some(shift);
                    unshifted = Some(frame);
                }
                Pass::None => unshifted = Some(frame),
            }
        }

        // How far the ego has to move across to where it is asked to drive:
        // a lane change, or out round a stopped vehicle -- the indicator
        // goes on while the pass waits, so it has been lit for as long as a
        // lane change's by the time the pass sets out. A pass waited out
        // keeps the ego to its lane, so it is measured from there: from
        // where the ego is, an ego still on its way back from going round
        // one vehicle would not signal for going round the next until it
        // was nearly back, and would be held once more when it may go.
        let pending = pass_target.is_some() && !passing;
        // The route's own lane change, onto the lane beside, as the map
        // says (`lane_change_offsets_m`): an ego that tracks the route
        // never sees itself off it, so what the route still moves across
        // is added to the move. It counts from `turn_lead_m` before the
        // move begins, or as far as the ego goes in `lane_change_lead_s`
        // when that is farther: lit there, the indicator has been on for
        // as long as a lane change's by the time the route moves across,
        // and the move is held until it has (`holds_lane`). Not while
        // going round something: a pass's move is measured as it is.
        // A lane change the ego is making is read on until it has settled
        // on the new lane, where the map no longer says the route changes
        // lanes (`Memory::route_lane_change_side`).
        let lead_m = config
            .signalling
            .turn_lead_m
            .max(speed_mps.max(0.0) * config.signalling.lane_change_lead_s)
            + config.limits.ego_front_m();
        let route_change = route_lane_change(
            route,
            &input.lane_change_offsets_m,
            &input.lane_centres_m,
            &input.lane_changes_at,
            self.memory.route_lane_change_side,
            ego_offset.unwrap_or(0.0),
            lead_m,
            config.signalling.lane_change_min_m,
            config.signalling.lane_change_settled_m,
        )
        .filter(|c| ego_offset.is_some() && pass_target.is_none() && c.start_m <= lead_m);
        let route_change_m = route_change.map_or(0.0, |c| c.route_m);
        let lane_change_m = match (ego_offset, pass_target) {
            (Some(here), Some(target)) => {
                let from = if pending {
                    self.memory.lane_anchor_m.unwrap_or(here)
                } else {
                    here
                };
                target - from
            }
            (Some(here), None) => offset_here - here + route_change_m,
            (None, _) => 0.0,
        };
        // Remembered while it counts -- signalled, under way -- and let go
        // once the ego is within `lane_change_settled_m` of the new lane's
        // centre, when a pass starts, or when the route no longer changes
        // lanes that way ([`route_lane_change`] finds none).
        self.memory.route_lane_change_side = route_change.map(|c| c.side);
        // Read off the route as published: a side shift is not a turn.
        // Where the next junction starts: as the map says, else at the stop
        // line of a light that governs the ego.
        let junction_entry_m = input
            .junction_ahead_m
            .or(input.traffic_light.map(|light| light.distance_m))
            .filter(|m| m.is_finite() && *m >= 0.0);
        let junction = input.junction();
        let (indicator, mut indicator_scalars, situation) = self.indicator(
            route,
            lane_change_m,
            junction_entry_m,
            junction,
            input.time_now_us,
        );
        for (name, value) in [
            ("junction_ahead_m", input.junction_ahead_m),
            ("junction_exit_m", input.junction_exit_m),
        ] {
            if let Some(v) = value.filter(|v| v.is_finite()) {
                indicator_scalars.set(name, v);
            }
        }
        if let Some(change) = route_change {
            // How far ahead the route's lane change sets out, and how far
            // across it still moves.
            indicator_scalars.set("route_lane_change_ahead_m", change.start_m);
            indicator_scalars.set("route_lane_change_m", change.route_m);
        }
        // Hold the move the ego makes now. While a pass waits the ego drives
        // the route as published, so the route's own lane change, measured
        // from the ego's lane as a pass is, still waits for the indicator; an
        // ego returning to its lane after one pass is not held by the next.
        let move_m = match (pending, ego_offset) {
            (true, Some(here)) => offset_here - self.memory.lane_anchor_m.unwrap_or(here),
            _ => lane_change_m,
        };
        // The route's lane change is held only while the ego is still on
        // the lane it sets out on: once across part way, it goes on.
        let route_across = route_change.zip(ego_offset).is_some_and(|(c, here)| {
            c.under_way
                || (here + c.at_ego_m - c.from_m).abs()
                    >= self.config.signalling.lane_change_settled_m
        });
        let mut held =
            ego_offset.filter(|_| !route_across && self.holds_lane(move_m, input.time_now_us));
        // Going round something, out or back, within `turn_lead_m` of a turn
        // the other way, the move is not held: the turn's indicator is lit
        // instead of the move's (`signal_<side>_lane_change`), which would
        // never come on. Held, the ego would stand in the oncoming lane for
        // good on its way back, and behind what it goes round on its way out
        // (AXF-NEAR-1, Odaiba: a pedestrian at the road's edge 22 m before a
        // left turn). It moves unsignalled; a lane change the route or the
        // runtime asks for still waits.
        let returning = !passing && self.memory.pass_back;
        let [left_turn, right_turn] = situation.turn_start_m;
        let turn_away = if move_m > 0.0 { right_turn } else { left_turn };
        // So is the route's own lane change: the map says where it is, and
        // held it would wait behind the turn for good.
        if held.is_some()
            && (returning || passing || route_change.is_some())
            && turn_away.is_some_and(|m| situation.lead_m(m) < self.config.signalling.turn_lead_m)
        {
            held = None;
            indicator_scalars.set("lane_change_unsignalled", 1.0);
        }
        // A lane change, the route's or the runtime's, not yet set out on
        // waits too, its indicator lit, while a road user coming up behind
        // in the lane it moves into would be alongside the ego before it is
        // across (`way_across_is_clear`, #3563). Not the way back from going
        // round something: that would leave the ego standing out of its lane.
        if held.is_none() && pass_target.is_none() && !returning {
            if let (Some(here), Some(frame)) = (ego_offset, published.as_ref()) {
                // The way across is looked over for a move off the route;
                // the route's own lane change is not (yet) waited for so.
                if self.lane_change_blocked(
                    input,
                    &anchor,
                    frame,
                    offset_here,
                    move_m - route_change_m,
                    target_speed,
                ) {
                    held = Some(here);
                    indicator_scalars.set("lane_change_way_blocked", 1.0);
                }
            }
        }
        if passing {
            self.memory.pass_back = true;
        } else if lane_change_m.abs() < self.config.signalling.lane_change_settled_m {
            self.memory.pass_back = false;
        }
        if let Some(here) = held {
            // Not across before the indicator has been lit for
            // `lane_change_lead_s`, or while the way across is not clear:
            // keep to the ego's lane meanwhile -- where it last kept to one
            // (`lane_anchor_m`), not where it is. Held where it is, the plan
            // started from wherever the last one left it: a little off the
            // lane each step went unchecked (0.45 m out over 12 s waiting
            // for a car coming up in the next lane, SIFLCL-LCREAR-1 #4), and
            // a move that set out and was then held stayed part way across
            // -- the car coming up slowed for it and the ego went in ahead
            // of it. Held only while it has not left its lane
            // (`lane_change_settled_m`), so this is a step back into it. A
            // pass held so sets out from the ego's lane once it may.
            let lane = self.memory.lane_anchor_m.unwrap_or(here);
            // Held no further inside a bend ahead than keeps the shifted
            // route turnable (`turnable_shift`): held 6.3 m inside a
            // junction's turn, the shifted route folded over itself and
            // the plans along it turned at 20 to 60 deg/m.
            let lane = match published.as_ref() {
                Some((table, station0, _)) => {
                    let (left, right) =
                        turnable_shift(table, *station0, config.max_curvature_at(speed_mps));
                    lane.clamp(-right, left)
                }
                None => lane,
            };
            // Where the road no longer has room for the ego that far off the
            // route ahead -- its lane narrowing to an end beside the one it
            // moves into, cut back by `LANE_END_RUNS_OUT_M` -- it stops
            // short, its front at the last waypoint before the narrowing
            // begins (cut back by `LANE_END_CUT_M`; the edge comes in
            // between the two), and waits there for the way across
            // (`stop_before_m`). Its front where the edge already came in,
            // its corner was at the edge (a shoulder tapering to its end,
            // the edge coming in across the ego's path). Kept on, the held
            // route ran on past the lane's end, and the ego drove into the
            // road's edge waiting for a car coming up behind to go by. Only
            // a lane that runs out ahead of the ego, with no room after it,
            // stops it: not one that opened behind it, nor a narrower
            // stretch it goes on past.
            // The route's own lane change held, the ego keeps to the lane
            // the route sets out on: the route shifted back off the lane
            // beside by as far as it has moved onto it at each waypoint.
            let asked: Vec<f64> = match route_change {
                Some(change) => input
                    .lane_change_offsets_m
                    .iter()
                    .map(|o| lane + change.from_m - o)
                    .collect(),
                None => vec![lane; route.len()],
            };
            let on_road = self.offsets_on_road(
                route,
                &anchor,
                &asked,
                road.as_mut().map(|r| &mut **r as &mut dyn RoadMap),
            );
            let held_route = shift_route(route, &asked);
            if let Some((table, station0, _)) = published.as_ref() {
                let cut = |i: usize| (asked[i] - on_road[i]).abs();
                let ahead = |i: usize| table.project([route[i][0], route[i][1]]).0 > *station0;
                // Runs out: cut back that far, and no room again after, to
                // the route's end -- a stretch a little narrow, an island, a
                // gap in the map, opens up again and is driven on.
                let runs_out = |i: usize| {
                    ahead(i)
                        && cut(i) > LANE_END_RUNS_OUT_M
                        && (i..route.len()).all(|j| cut(j) > LANE_END_CUT_M)
                };
                if let Some(out) = (0..route.len()).find(|&i| runs_out(i)) {
                    let mut start = out;
                    while start > 0 && ahead(start - 1) && cut(start - 1) > LANE_END_CUT_M {
                        start -= 1;
                    }
                    let last_room = held_route[start.saturating_sub(1)];
                    let point = [last_room[0], last_room[1]];
                    self.memory.lane_end_hold_xy = Some(point);
                    indicator_scalars.set(
                        "lane_change_held_lane_end_m",
                        table.project(point).0 - station0 - config.limits.ego_front_m(),
                    );
                }
            }
            shifted = Some(held_route);
            unshifted = None;
            lane_room = None;
            indicator_scalars.set("lane_change_held", 1.0);
        }
        // The ego's own lane: where it last kept to one, held while it moves
        // across or goes round something.
        if let Some(here) = ego_offset {
            let across =
                passing || lane_change_m.abs() >= self.config.signalling.lane_change_settled_m;
            if !across || self.memory.lane_anchor_m.is_none() {
                self.memory.lane_anchor_m = Some(here);
            }
        }
        let route: Vec<[f64; 3]> = shifted.unwrap_or_else(|| route.clone());

        let frame = match unshifted {
            Some(f) => Ok(f),
            None => self.locate_ego(&route, velocity_limit),
        };
        let frame = match frame {
            Ok(f) => f,
            Err(_) => {
                // A degenerate route: coasting is the right answer.
                let mut scalars = Scalars::default();
                scalars.set("stl_bad_route", 1.0);
                scalars.set("current_speed_mps", speed_mps);
                scalars.extend(indicator_scalars);
                return StepTrace::bare(StepOutput {
                    trajectory: hold_plan(input.time_now_us, speed_mps, &config),
                    sampled_trajectories: Vec::new(),
                    turn_indicator: indicator,
                    debug_scalars: scalars.0,
                });
            }
        };
        self.mark("core.route");
        let mut inputs =
            self.build_inputs(&anchor, input, speed_mps, accel, velocity_limit, &frame);
        inputs.offset_curve0 = offset_curve0.unwrap_or(0.0);
        if let Some(room) = lane_room {
            inputs.lane_room_m = lane_room_rows(&frame.0, &route, &room);
        }
        self.mark("core.inputs");

        let warm_start = self.memory.warm_start;
        let clock = self.clock.as_deref_mut().map(|c| c as &mut dyn Clock);
        let solution = self.optimizer.solve(&inputs, warm_start.as_ref(), clock);
        self.mark("core.search");
        if passing && held.is_none() {
            self.track_pass_stall(input, &inputs, &solution);
        }

        let mut scalars = self.debug_scalars(&solution, &inputs, speed_mps);
        scalars.extend(indicator_scalars);
        scalars.extend(pass_scalars);
        if inputs.sign_gate > 0.0 {
            scalars.set(
                "stop_line_waited_s",
                waited_s(&self.memory.stop_sign, input.time_now_us),
            );
        }
        let crosswalk = self.memory.crosswalk.found;
        if let Some(id) = crosswalk.id {
            scalars.set("crosswalk_id", id as f64);
            scalars.set("crosswalk_pedestrians_on", crosswalk.on as f64);
            scalars.set("crosswalk_pedestrians_walking", crosswalk.walking as f64);
            scalars.set("crosswalk_pedestrians_standing", crosswalk.standing as f64);
            scalars.set(
                "crosswalk_waited_s",
                crate::crosswalk::waited_s(&self.memory.crosswalk, input.time_now_us),
            );
        }
        let hook = self.memory.hook_found;
        if self.memory.hook.is_some() {
            scalars.set("hook_yielding_to", hook.yielding_to as f64);
            scalars.set("hook_arrives_s", hook.arrives_s);
        }
        let oncoming = &self.memory.oncoming_found;
        if self.memory.oncoming.is_some() {
            scalars.set("oncoming_yielding_to", oncoming.yielding_to as f64);
            scalars.set("oncoming_arrives_s", oncoming.arrives_s);
        }
        if offset != 0.0 {
            scalars.set("lateral_offset_asked_m", offset);
            scalars.set("lateral_offset_on_road_m", offset_here);
        }

        if solution.needs_fallback {
            // Not the optimizer's best plan: it breaks a rule we said we
            // would never break.
            self.memory.warm_start = None;
            // The emergency stop as the search lays it out
            // (`Optimizer::emergency_stop_params`): braking at
            // `emergency_decel_mps2`, the offset held, its path setting out
            // along the ego's heading. (Laid along the route's tangent, a
            // bus going round a parked car, askew of its route, was asked to
            // turn the whole of that in the stop's first step.)
            let stop = Plan {
                params: self.optimizer.emergency_stop_params(&inputs),
                envelope: Envelope::Emergency,
            };
            let output = StepOutput {
                trajectory: self.to_trajectory(&stop, &inputs, input.time_now_us),
                sampled_trajectories: Vec::new(),
                turn_indicator: indicator,
                debug_scalars: scalars.0,
            };
            return StepTrace {
                output,
                inputs: Some(inputs),
                solution: Some(solution),
            };
        }
        self.memory.warm_start = Some(solution.plan);
        self.memory.offset_curve0 = kinematics(
            &solution.plan.params,
            &inputs,
            &self.config,
            self.optimizer.bounds(solution.plan.envelope),
        )
        .offset_ss
        .first()
        .copied();
        let output = StepOutput {
            trajectory: self.to_trajectory(&solution.plan, &inputs, input.time_now_us),
            sampled_trajectories: solution
                .alternatives
                .iter()
                .map(|plan| self.to_trajectory(plan, &inputs, input.time_now_us))
                .collect(),
            turn_indicator: indicator,
            debug_scalars: scalars.0,
        };
        StepTrace {
            output,
            inputs: Some(inputs),
            solution: Some(solution),
        }
    }

    /// The turn-indicator command, chosen by the signalling rules, and what
    /// to report about it (`_indicator`). `lane_change_m` is how far the ego
    /// has to move across, positive to the left.
    fn indicator(
        &mut self,
        route: &[[f64; 3]],
        lane_change_m: f64,
        junction_entry_m: Option<f64>,
        junction: Option<JunctionSpan>,
        time_now_us: i64,
    ) -> (TurnIndicator, Scalars, Situation) {
        let lit = self.memory.indicator;
        let xy: Vec<P2> = route.iter().map(|p| [p[0], p[1]]).collect();
        let situation = Situation::read_from(
            &xy,
            lane_change_m,
            junction_entry_m,
            junction.map(|j| (j.entry_m, j.exit_m)),
            junction.and_then(|j| j.turn),
            self.config.limits.ego_front_m(),
            &self.config.signalling,
        );
        let (wanted, scores) = choose_indicator_in(
            &self.signalling_rules,
            &xy,
            lit,
            &situation,
            &self.config.signalling,
        );
        if wanted != lit || self.memory.indicator_since_us.is_none() {
            self.memory.indicator_since_us = Some(time_now_us);
        }
        self.memory.indicator = wanted;
        let mut scalars = Scalars::default();
        scalars.set("turn_indicator", wanted as i32 as f64);
        for (candidate, score) in scores {
            scalars.set(format!("stl_signal_{}", candidate.lower_name()), score);
        }
        if lane_change_m.abs() >= self.config.signalling.lane_change_settled_m {
            scalars.set("lane_change_m", lane_change_m);
        }
        (indicator_command(wanted, lit), scalars, situation)
    }

    /// Whether a lane change of `lane_change_m` has to wait: it is one to
    /// signal (`Signalling::lane_change_min_m`) and its side's indicator has
    /// not been lit for `Signalling::lane_change_lead_s` yet.
    fn holds_lane(&self, lane_change_m: f64, time_now_us: i64) -> bool {
        let signalling = &self.config.signalling;
        if lane_change_m.abs() < signalling.lane_change_min_m {
            return false;
        }
        let side = if lane_change_m > 0.0 {
            TurnIndicator::EnableLeft
        } else {
            TurnIndicator::EnableRight
        };
        let lit_s = match self.memory.indicator_since_us {
            Some(since) if self.memory.indicator == side => {
                (time_now_us - since) as f64 / 1_000_000.0
            }
            _ => return true,
        };
        lit_s < signalling.lane_change_lead_s
    }

    /// Whether a lane change of `move_m` to `target_m` across the route as
    /// published (`frame`) has to wait for traffic: it is one to signal
    /// (`Signalling::lane_change_min_m`), the ego has not yet left its lane
    /// (by `lane_change_settled_m`), and the way across is not clear
    /// ([`way_across_is_clear`]) until the ego is across -- its offset
    /// settled, [`crate::rollout::offset_settle_m`] on -- and a plan
    /// horizon after ([`PassSweep`]).
    fn lane_change_blocked(
        &self,
        input: &StepInput,
        anchor: &Pose,
        frame: &Frame,
        target_m: f64,
        move_m: f64,
        target_speed: f64,
    ) -> bool {
        let signalling = &self.config.signalling;
        let (table, station0, here) = frame;
        let in_lane = self
            .memory
            .lane_anchor_m
            .is_none_or(|lane| (here - lane).abs() < signalling.lane_change_settled_m);
        if move_m.abs() < signalling.lane_change_min_m || !in_lane {
            return false;
        }
        let actors = actors_in_rig(&input.actors, anchor);
        let to_rig = anchor.inverse();
        let velocities: Vec<P2> = input
            .actors
            .iter()
            .map(|a| {
                let v = to_rig.rotate(a.velocity_mps);
                [v[0], v[1]]
            })
            .collect();
        let back = station0 + crate::rollout::offset_settle_m(&self.config);
        let sweep = PassSweep::new(&self.config, *station0, back, input.speed_mps, target_speed);
        !way_across_is_clear(
            &actors,
            &velocities,
            table,
            *here,
            target_m,
            input.speed_mps,
            &sweep,
            &self.pass_geometry,
            &self.config.passing,
        )
    }

    /// The shift round a stopped vehicle when the passing rules call for one
    /// (`_pass_offsets`), or the one they are waiting to call for.
    fn pass_offsets(
        &mut self,
        route: &[[f64; 3]],
        anchor: &Pose,
        input: &StepInput,
        frame: &Frame,
        target_speed: f64,
        road: Option<&mut dyn RoadMap>,
    ) -> (Pass, Scalars) {
        let (table, station0, here) = frame;
        let actors = actors_in_rig(&input.actors, anchor);
        let was_passing = self.memory.pass_start_xy.is_some();
        // Each waypoint's station on the route table.
        let stations: Vec<f64> = route
            .iter()
            .map(|p| table.project([p[0], p[1]]).0)
            .collect();
        // The map is read only with a vehicle to go round.
        let map_room = match road {
            Some(road)
                if find_stopped_obstacle(
                    &actors,
                    table,
                    *station0,
                    input.speed_mps,
                    was_passing,
                    &self.pass_geometry,
                    &self.config.passing,
                )
                .is_some() =>
            {
                self.shift_room(route, anchor, &stations, road)
            }
            _ => ShiftRoom::default(),
        };
        // And no further inside a bend than keeps the shifted route
        // turnable ([`turnable_room`]).
        let room = {
            let kmax = self.config.max_curvature_at(input.speed_mps);
            let turn: Vec<(f64, f64)> = stations
                .iter()
                .map(|s| turnable_room(table, *s, kmax))
                .collect();
            let side = |map: &[f64], i: usize| map.get(i).copied().unwrap_or(f64::INFINITY);
            ShiftRoom {
                left_m: turn
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.0.min(side(&map_room.left_m, i)))
                    .collect(),
                right_m: turn
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.1.min(side(&map_room.right_m, i)))
                    .collect(),
                stations_m: stations.clone(),
            }
        };
        // The road a pass goes round on, as `lane_keeping` is to read it
        // while the pass is under way: only where the map gave one.
        let lane_room = (!map_room.stations_m.is_empty()).then(|| room.clone());
        let passing = &self.config.passing;
        let geometry = &self.pass_geometry;
        let memory = &mut self.memory;
        // A staged pass goes round only the vehicles of its stage, and once
        // it has let go of them the next is a pass of its own.
        let to_rig = anchor.inverse();
        let stage_boxes = memory
            .pass_stage
            .as_ref()
            .map_or_else(Vec::new, |stage| moved_boxes(&to_rig, &stage.boxes));
        let members = stopped_obstacle_members(
            &actors,
            table,
            *station0,
            input.speed_mps,
            was_passing,
            geometry,
            passing,
            &room,
            &stage_boxes,
        );
        let join = |members: &[Obstacle]| {
            members
                .iter()
                .cloned()
                .reduce(|obstacle, next| obstacle.joined(next, geometry, passing))
        };
        let mut obstacle = join(&members);
        // Past the stage's vehicles: waiting, back in its lane, for the way
        // round the next.
        let stage_over = !stage_boxes.is_empty()
            && obstacle
                .as_ref()
                .is_none_or(|o| !share_a_box(&o.boxes, &stage_boxes));
        // How far the stall may widen the pass: what the road leaves
        // beside the obstacle.
        memory.pass_widen_room_m = obstacle.as_ref().map_or(f64::INFINITY, |o| {
            (o.max_shift_m - pass_shift(o, geometry, 0.0, passing).abs()).max(0.0)
        });
        // The light the last plan stopped for (`read_traffic_light`): an
        // amber one counts only where it could still be stopped for. It
        // holds a pass back where it may be what the obstacle stands still
        // for -- one that keeps to lights, queued at it -- or where the ego,
        // gone round, would stop for it with its rear not yet past the
        // obstacle: at the line beside what it set out to pass. A pedestrian
        // standing at the lane's edge short of a red light further on is
        // gone round as with no light; held back for the light, the ego
        // stood behind the pedestrian until the light changed.
        let red = memory
            .light
            .filter(|light| light.active)
            .is_some_and(|light| {
                obstacle.as_ref().is_none_or(|o| {
                    o.keeps_to_lights
                        || light.line_xy.is_none_or(|xy| {
                            let line = anchor.inverse().transform_point([xy[0], xy[1], 0.0]);
                            let stop_m = table.project([line[0], line[1]]).0 - geometry.ego_front_m;
                            stop_m - geometry.ego_rear_m < o.front_m
                        })
                })
            });
        // Judged without the widening: a stall must not turn the obstacle
        // into one too far out to go round.
        let parked = obstacle
            .as_ref()
            .is_some_and(|o| is_parked(o, geometry, passing));
        memory.pass_red = red;
        let now_s = input.time_now_us as f64 * 1e-6;
        memory
            .passing_history
            .record(now_s, obstacle.is_some(), parked, red, passing.wait_s);
        let (go, (stay_score, go_score)) = choose_pass(
            &self.passing_rules,
            &memory.passing_history,
            now_s,
            was_passing,
            passing,
        );
        // Where going round takes the ego, off the route.
        let shift = |o: &Obstacle, widen: f64| room_shift(o, geometry, widen, passing);
        // Until the ego has left its lane, the pass sets out only once the
        // way round is clear of traffic, and from where the ego is: held
        // up, it keeps to its lane behind the vehicle, as far back as a
        // lead is followed, with the whole move still ahead of it.
        let in_lane = memory
            .lane_anchor_m
            .is_none_or(|lane| (here - lane).abs() < self.config.signalling.lane_change_settled_m);
        // How long and how far going round keeps the ego out of its lane.
        let sweep_round = |o: &Obstacle| {
            let back = pass_back_m(
                &self.config,
                geometry,
                *station0,
                o,
                input.speed_mps,
                target_speed,
            );
            PassSweep::new(&self.config, *station0, back, input.speed_mps, target_speed)
        };
        let mut sweep = obstacle.as_ref().map(sweep_round);
        // How far the runtime reports road users, when it says: the road
        // beyond is unseen, and may hold one coming at the limit (#3721) --
        // the other way, or, into a lane the map says runs the route's way
        // all along the band, up behind in it.
        let unseen_speed_mps = self.config.unseen_traffic_speed_mps(input.speed_limit_mps);
        // Towards the side the pass moves, as `way_round_is_clear` reads it.
        let widen_m = memory.pass_widen_m;
        let sight_round = |o: &Obstacle, sweep: &PassSweep| {
            input.actor_range().map(|range_m| {
                let side = (shift(o, widen_m) - *here).signum();
                let (from_m, to_m) = sweep.band_m(geometry);
                Sight {
                    range_m,
                    unseen_speed_mps,
                    same_way: runs_the_route_way(
                        &input.lanes_beside,
                        &stations,
                        side,
                        from_m,
                        to_m,
                    ),
                }
            })
        };
        let clear = |o: &Obstacle, sweep: &PassSweep| {
            let sight = sight_round(o, sweep);
            let to_rig = anchor.inverse();
            let velocities: Vec<P2> = input
                .actors
                .iter()
                .map(|a| {
                    let v = to_rig.rotate(a.velocity_mps);
                    [v[0], v[1]]
                })
                .collect();
            way_round_is_clear(
                &actors,
                &velocities,
                table,
                *here,
                Some(o),
                shift(o, memory.pass_widen_m),
                sweep,
                geometry,
                passing,
                sight.as_ref(),
            )
        };
        // From its lane, a pass sets out at speed only with room left
        // before the vehicle to take its shift on at that speed
        // ([`PassGeometry::set_out`]); with less, the ego stops first --
        // where it can stop comfortably and still have room for the shift
        // from rest, or, if it cannot, as soon as it can -- and sets out
        // from rest over what room there is, as slowly as `comfort` then
        // asks.
        // Either way, only a pass whose box, turned the way the pass moves
        // it, keeps clear of the vehicle all the way round
        // ([`pass_clears`]): from too close behind, a long ego's corner
        // swings into it, and the ego, out of its lane with no plan that
        // gets by, would stand there for good.
        // Where the pass, sized abreast of a straight, keeps short of the
        // margin -- on a bend, where the turned box reaches further --
        // it is widened to the least shift that clears all the way round
        // ([`least_clearing_widen`]): no wider than the road leaves, nor
        // than the turned box can reach past the ego's half width.
        let room = |o: &Obstacle| -> Option<f64> {
            let max_widen = memory
                .pass_widen_room_m
                .min(geometry.turned_reach_m())
                .max(memory.pass_widen_m);
            let widen = least_clearing_widen(
                table,
                *station0,
                input.speed_mps,
                o,
                geometry,
                memory.pass_widen_m,
                max_widen,
                passing,
            )?;
            let fits = input.speed_mps <= passing.stopped_speed_mps
                || geometry.set_out(
                    o.rear_m - geometry.ego_ahead_m - *station0,
                    shift(o, widen),
                    input.speed_mps,
                ) == SetOut::AtSpeed;
            fits.then_some(widen)
        };
        // A pass under way goes on out of its lane -- but not on round the
        // vehicle after a staged pass's: that one sets out from the ego's
        // lane, as any pass does.
        let set_out = memory.pass_start_xy.is_some() && !stage_over;
        // Parked vehicles gone round as one (`Obstacle::joined`) whose way
        // round needs to be seen farther than the runtime reports road
        // users (`Sight::covers`) are gone round in stages where they can
        // be: round as many of the first of them as the sight covers, if
        // the ego can be back in its lane after them and set out round the
        // next from there (`stage_wait_m`). From rest behind two cars a
        // car's length or two apart, the way round both needed more sight
        // than the runtime gave, and the ego waited behind them for good
        // though the way round each was seen.
        let mut stage = None;
        if go && in_lane && !set_out && stage_boxes.is_empty() && members.len() > 1 {
            let unseen = |o: &Obstacle, sweep: &PassSweep| {
                sight_round(o, sweep).is_some_and(|sight| !sight.covers(sweep, geometry))
            };
            if obstacle
                .as_ref()
                .zip(sweep.as_ref())
                .is_some_and(|(o, sweep)| unseen(o, sweep))
            {
                stage = (1..members.len()).rev().find_map(|k| {
                    let first = join(&members[..k])?;
                    let wait_m = stage_wait_m(
                        table,
                        &first,
                        &members[k],
                        input.speed_mps,
                        geometry,
                        memory.pass_widen_m,
                        passing,
                    )?;
                    let sweep = sweep_round(&first);
                    (!unseen(&first, &sweep)).then_some((first, sweep, wait_m))
                });
            }
        }
        let stage_wait_m = stage.map(|(first, stage_sweep, wait_m)| {
            obstacle = Some(first);
            sweep = Some(stage_sweep);
            wait_m
        });
        let mut room_widen = None;
        let going = obstacle.as_ref().filter(|o| {
            go && ((!in_lane && !stage_over)
                || (in_lane
                    && (set_out || {
                        room_widen = room(o);
                        room_widen.is_some()
                    })
                    && sweep.is_some_and(|sweep| clear(o, &sweep))))
        });
        // A staged pass is remembered from when it sets out until the pass
        // round the next sets out, or until the ego is back in its lane
        // past where it was to wait: it has nothing more to wait for there.
        let wait_station = |stage: &PassStage| {
            let p = to_rig.transform_point([stage.wait_xy[0], stage.wait_xy[1], 0.0]);
            table.project([p[0], p[1]]).0
        };
        let waits = memory
            .pass_stage
            .as_ref()
            .is_some_and(|stage| !in_lane || *station0 <= wait_station(stage));
        memory.pass_stage = match (going, stage_wait_m) {
            (Some(first), Some(wait_m)) => {
                let at = table.lookup(wait_m).0;
                let wait = anchor.transform_point([at[0], at[1], 0.0]);
                Some(PassStage {
                    boxes: moved_boxes(anchor, &first.boxes),
                    wait_xy: [wait[0], wait[1]],
                })
            }
            (Some(_), None) if !stage_over => memory.pass_stage.take(),
            (None, _) if stage_over && waits => memory.pass_stage.take(),
            _ => None,
        };
        // It stops there while going round, and while the next is in the
        // way: not for nothing.
        memory.pass_wait_xy = memory
            .pass_stage
            .as_ref()
            .filter(|_| !stage_over || obstacle.is_some())
            .map(|stage| {
                let p = to_rig.transform_point([stage.wait_xy[0], stage.wait_xy[1], 0.0]);
                [p[0], p[1]]
            });
        let blocked = go && obstacle.is_some() && going.is_none();
        match going {
            None => memory.pass_start_xy = None,
            Some(_) if memory.pass_start_xy.is_none() => {
                let p = anchor.transform_point([0.0; 3]);
                memory.pass_start_xy = Some([p[0], p[1]]);
                memory.pass_speed_mps = input.speed_mps.max(0.0);
            }
            Some(_) => {}
        }
        let start_xy = memory.pass_start_xy;
        let passed_boxes = going.map_or_else(Vec::new, |g| moved_boxes(anchor, &g.boxes));
        // A widening belongs to the vehicles it was won against: it is kept
        // while any of them is still gone round, though the one the ego
        // came to first has dropped out of the group.
        if !share_a_box(&memory.passed_boxes, &passed_boxes) {
            memory.pass_widen_m = 0.0;
            memory.pass_stalled_since = None;
        }
        if let (Some(_), Some(widen)) = (going, room_widen) {
            memory.pass_widen_m = memory.pass_widen_m.max(widen);
        }
        memory.passed_boxes = passed_boxes;
        let mut scalars = Scalars::default();
        scalars.set("passing", if going.is_some() { 1.0 } else { 0.0 });
        scalars.set("stl_pass_stay", stay_score);
        scalars.set("stl_pass_go", go_score);
        if let Some(wait) = memory.pass_wait_xy {
            // A staged pass: how far ahead along the route the ego waits
            // after the vehicles it goes round.
            scalars.set("pass_stage_wait_m", table.project(wait).0 - station0);
        }
        if blocked {
            scalars.set("pass_way_blocked", 1.0);
            if let (Some(sweep), Some(o)) = (&sweep, &obstacle) {
                scalars.set("pass_horizon_s", sweep.horizon_s);
                scalars.set("pass_back_m", sweep.back_m - station0);
                if let Some(sight) = sight_round(o, sweep) {
                    // How far the way round has to be seen, and how far
                    // road users are reported.
                    scalars.set("pass_sight_needed_m", sight.needed_m(sweep, geometry));
                    scalars.set("pass_sight_range_m", sight.range_m);
                }
            }
        }
        if let Some(o) = &obstacle {
            scalars.set("pass_obstacle_offset_m", o.offset_m);
            scalars.set("pass_obstacle_half_width_m", o.half_width_m);
            scalars.set("pass_obstacle_ahead_m", o.rear_m - station0);
            scalars.set("pass_obstacle_alignment", o.alignment);
            scalars.set("pass_obstacle_parked", if parked { 1.0 } else { 0.0 });
        }
        memory.pass_hold_m = None;
        let (Some(going), Some(start_xy)) = (going, start_xy) else {
            // A parked vehicle the passing rules are waiting out: where going
            // round it takes the ego, for the indicator.
            let waited = obstacle.as_ref().filter(|_| parked && !red);
            let pending = waited.map(|o| shift(o, 0.0));
            // Between a staged pass's vehicles the ego waits where it is
            // back in its lane (`pass_wait_xy`), nearer the next than it
            // would hold back from a lone one: the gap leaves no more.
            memory.pass_hold_m = waited
                .filter(|_| memory.pass_stage.is_none())
                .map(|o| o.rear_m - geometry.hold_back_m(o, passing));
            return (
                pending.map_or(Pass::None, |shift| Pass::Pending { shift }),
                scalars,
            );
        };
        let start_rig = anchor
            .inverse()
            .transform_point([start_xy[0], start_xy[1], 0.0]);
        let (ramp_from, _) = table.project([start_rig[0], start_rig[1]]);
        let widen = self.memory.pass_widen_m;
        if widen > 0.0 {
            scalars.set("pass_widen_m", widen);
        }
        let offsets = pass_offsets(
            &stations,
            ramp_from,
            self.memory.pass_speed_mps,
            going,
            geometry,
            widen,
            passing,
        );
        scalars.set("pass_shift_m", widest_shift(&offsets));
        // Where the ego is headed: beside the vehicle, until it is there.
        let target_m = going.rear_m.max(*station0);
        let target = stations
            .iter()
            .position(|s| *s >= target_m)
            .unwrap_or(stations.len() - 1);
        (
            Pass::Going {
                offsets,
                target,
                room: lane_room,
            },
            scalars,
        )
    }

    /// Where the plan stops before (`RolloutInputs::route_end_station_m`):
    /// the end of a route that ends, or, while a pass round a parked vehicle
    /// is pending, where it waits ([`Memory::pass_hold_m`]) -- if the ego
    /// can still stop there comfortably. One it can no longer stop at is
    /// left to the lead it follows and to `collision_free`, and the pass
    /// sets out from where the ego stops, if a car can get round from there.
    fn stop_before_m(&self, table: &RouteTable, station0_m: f64, speed_mps: f64) -> f64 {
        let end = route_end_station_m(table, station0_m, &self.config);
        let limits = &self.config.limits;
        // Held short of its lane's end: as a pass's wait, and seen too late
        // to stop there comfortably, as soon as a comfortable stop can.
        let hold = self
            .memory
            .lane_end_hold_xy
            .map(|point| table.project(point).0 - limits.ego_front_m());
        let end = match hold {
            Some(hold) if hold - station0_m >= limits.stopping_distance_m(speed_mps) => {
                end.min(hold)
            }
            Some(_) => end.min(station0_m + limits.stopping_distance_m(speed_mps)),
            None => end,
        };
        // A staged pass waits between its vehicles where it is back in its
        // lane: it is sized so that the ego can (`stage_wait_m`).
        let pass_hold = self
            .memory
            .pass_hold_m
            .or(self.memory.pass_wait_xy.map(|point| table.project(point).0));
        match pass_hold {
            Some(hold) if hold - station0_m >= limits.stopping_distance_m(speed_mps) => {
                end.min(hold)
            }
            // Seen too late to stop there: stop as soon as a comfortable
            // stop can, short of the vehicle.
            Some(_) if speed_mps > self.config.passing.stopped_speed_mps => {
                end.min(station0_m + limits.stopping_distance_m(speed_mps))
            }
            _ => end,
        }
    }

    /// Widen a pass that has stalled, a last resort: the ego has stood
    /// still for longer than `STALL_WAIT_S`, and the plan chosen does not
    /// move either, with nothing else to wait for -- no light holding it,
    /// no [`ActorRole::Obstacle`] in view (traffic in the lane it moves
    /// into, a queue ahead). The shift is sized for `collision_free` beside
    /// the obstacle, but a plan's lateral offset settles over
    /// `max(8 m, cruise x horizon)` (`rollout::kinematics`), and a pass
    /// decided only a few metres short of the obstacle can leave the ego
    /// behind it with every plan forward breaking the rule. The shift then grows at
    /// `STALL_WIDEN_MPS`, as far as the road allows beside the obstacle, until
    /// a plan gets by, and keeps that width until the pass (or its
    /// obstacle) changes.
    fn track_pass_stall(
        &mut self,
        input: &StepInput,
        inputs: &RolloutInputs,
        solution: &PlanSolution,
    ) {
        let passing = &self.config.passing;
        let stopped = passing.stopped_speed_mps;
        let memory = &mut self.memory;
        // The light this step's plan stops for (`read_traffic_light`), as it
        // bears on the pass: not one further on than the ego needs to get
        // past a pedestrian standing in the lane (`pass_red`). Stalled 2.6 m
        // short of one, a red light far beyond it kept the pass from
        // widening, and the ego stood there until the light changed.
        let light_holds = memory.light.is_some_and(|light| light.active) && memory.pass_red;
        if inputs.speed0_mps >= stopped {
            memory.pass_stalled_since = None;
            return;
        }
        let traffic = inputs
            .actor_role
            .iter()
            .take(inputs.n_forecast_discs)
            .any(|role| *role == ActorRole::Obstacle);
        let stalled = (solution.needs_fallback || plan_mean_speed(&solution.signal) < stopped)
            && !traffic
            && !light_holds;
        if !stalled {
            memory.pass_stalled_since = None;
            return;
        }
        let now_s = input.time_now_us as f64 * 1e-6;
        let since = *memory.pass_stalled_since.get_or_insert(now_s);
        // This step's length, from the passing history it just recorded.
        let entries = &memory.passing_history.entries;
        let dt = match entries.len() {
            n if n >= 2 => (entries[n - 1].0 - entries[n - 2].0).clamp(0.0, 0.5),
            _ => 0.0,
        };
        if now_s - since > STALL_WAIT_S {
            memory.pass_widen_m =
                (memory.pass_widen_m + STALL_WIDEN_MPS * dt).min(memory.pass_widen_room_m);
        }
    }

    /// How far the road lets the ego's centreline go either side of the
    /// route at each waypoint ([`ShiftRoom`]): the offsets
    /// [`Self::offsets_on_road`] leaves of one asked for without bound
    /// either way, so a pass is sized on the road it will be kept to --
    /// the drivable extent the map gives, an adjacent or opposite lane
    /// included, less the ego's half width and how far its box strays from
    /// the plan's (`ego_tracking_error_m`).
    fn shift_room(
        &mut self,
        route: &[[f64; 3]],
        anchor: &Pose,
        stations_m: &[f64],
        road: &mut dyn RoadMap,
    ) -> ShiftRoom {
        let n = route.len();
        let left = self.offsets_on_road(route, anchor, &vec![f64::INFINITY; n], Some(&mut *road));
        let right = self.offsets_on_road(route, anchor, &vec![f64::NEG_INFINITY; n], Some(road));
        ShiftRoom {
            stations_m: stations_m.to_vec(),
            left_m: left,
            right_m: right.iter().map(|r| -r).collect(),
        }
    }

    /// The lateral offset at each waypoint, kept on the road the map shows
    /// (`_offsets_on_road`); as asked without a map, or once the map has
    /// failed to say.
    fn offsets_on_road(
        &mut self,
        route: &[[f64; 3]],
        anchor: &Pose,
        asked: &[f64],
        road: Option<&mut dyn RoadMap>,
    ) -> Vec<f64> {
        let Some(road) = road else {
            return asked.to_vec();
        };
        if self.memory.road_unreadable {
            return asked.to_vec();
        }
        let limits = &self.config.limits;
        match offsets_on_road(
            route,
            anchor,
            asked,
            road,
            limits.ego_width_m / 2.0,
            limits.tracking_error_m(),
            20.0,
            limits.road_bridge_m,
        ) {
            Ok(offsets) => offsets,
            Err(_) => {
                self.memory.road_unreadable = true;
                asked.to_vec()
            }
        }
    }

    /// Confine the measured acceleration to the plan's envelope, moving no
    /// faster than the jerk limit allows since the last anchor
    /// (`_plausible_acceleration`).
    fn plausible_acceleration(&mut self, measured_mps2: f64, time_now_us: Option<i64>) -> f64 {
        if !measured_mps2.is_finite() {
            return 0.0;
        }
        let limits = &self.config.limits;
        let (lowest, highest) = limits.plan_accel_envelope();
        let mut plausible = measured_mps2.clamp(lowest, highest);
        if let Some(previous) = self.memory.anchor_accel_mps2 {
            let interval = self.anchor_interval_s(self.memory.anchor_time_us, time_now_us);
            let step = limits.plan_jerk_limit() * interval;
            plausible = plausible.max(previous - step).min(previous + step);
        }
        self.memory.anchor_accel_mps2 = Some(plausible);
        self.memory.anchor_time_us = time_now_us;
        plausible
    }

    /// The time the anchor's rate limit covers (`_anchor_interval_s`).
    fn anchor_interval_s(&self, previous_us: Option<i64>, now_us: Option<i64>) -> f64 {
        let nominal = self.config.horizon.step_s;
        let (Some(previous), Some(now)) = (previous_us, now_us) else {
            return nominal;
        };
        let elapsed = (now - previous) as f64 * 1e-6;
        if !elapsed.is_finite() || elapsed <= 0.0 {
            return nominal;
        }
        elapsed.min(MAX_ANCHOR_INTERVAL_S)
    }

    /// The route table and the ego's `(station, offset)` on it
    /// (`_locate_ego`).
    fn locate_ego(&self, route: &[[f64; 3]], velocity_limit: Option<f64>) -> Result<Frame, Error> {
        locate_ego(&self.config, route, velocity_limit)
    }

    /// The speed `keep_lateral` holds the plans under this step, where a
    /// road user of a kind it gives a rule for will be abreast of the ego
    /// with less than its gap ([`crate::keep_lateral::zone`]).
    fn keep_lateral_zone(
        &self,
        anchor: &Pose,
        input: &StepInput,
        frame: &Frame,
        speed_mps: f64,
    ) -> Option<crate::rollout::SpeedZone> {
        let config = &self.config;
        if config.keep_lateral == KeepLateral::default() {
            return None;
        }
        let (table, station0, offset0) = frame;
        let to_rig = anchor.inverse();
        let velocities: Vec<P2> = input
            .actors
            .iter()
            .map(|a| {
                let v = to_rig.rotate(a.velocity_mps);
                [v[0], v[1]]
            })
            .collect();
        let limits = &config.limits;
        crate::keep_lateral::zone(
            &config.keep_lateral,
            &actors_in_rig(&input.actors, anchor),
            &velocities,
            table,
            &EgoAlong {
                station_m: *station0,
                offset_m: *offset0,
                speed_mps,
                front_m: limits.ego_front_m(),
                rear_m: limits.ego_rear_m(),
                half_width_m: limits.ego_width_m / 2.0,
            },
            config.horizon.duration_s(),
            config.horizon.step_s,
            limits.pace_decel_mps2,
        )
    }

    /// Everything the rollout needs that does not depend on the plan
    /// (`_build_inputs`).
    fn build_inputs(
        &mut self,
        anchor: &Pose,
        input: &StepInput,
        speed_mps: f64,
        accel_mps2: f64,
        velocity_limit: Option<f64>,
        frame: &Frame,
    ) -> RolloutInputs {
        let config = &self.config;
        let (table, station0, offset0) = frame;
        let light = read_traffic_light(
            input.traffic_light.as_ref(),
            *station0,
            config,
            speed_mps,
            accel_mps2,
            Some(anchor),
            self.memory.light.as_ref(),
            input.junction_turn,
        );
        self.memory.light = Some(light);
        // The crosswalks crossed going on a green arrow, taken as the ego
        // sets out on it -- inside the junction no light governs us -- and
        // kept while they are ahead; a light that stops us ends them.
        let on_arrow = &mut self.memory.crosswalk.on_arrow;
        if goes_on_green_arrow(input.traffic_light.as_ref(), input.junction_turn) {
            if let Some(junction) = input.junction() {
                *on_arrow = arrow_crosswalks(&input.crosswalks, &junction);
            }
        } else if light.active {
            on_arrow.clear();
        }
        on_arrow.retain(|id| {
            input
                .crosswalks
                .iter()
                .any(|c| c.id == *id && table.route_start_m + c.route_m - *station0 >= 0.0)
        });
        let sign = read_stop_line(
            &input.stop_lines,
            table,
            *station0,
            config,
            speed_mps,
            accel_mps2,
            input.time_now_us,
            &mut self.memory.stop_sign,
        );
        let (crosswalk, found) = read_crosswalk(
            &input.crosswalks,
            &input.actors,
            table,
            *station0,
            config,
            speed_mps,
            accel_mps2,
            input.time_now_us,
            &mut self.memory.crosswalk,
        );
        self.memory.crosswalk.found = found;
        let lateral_accels = self.memory.actor_tracks.observe(
            &input.actors,
            anchor,
            table,
            &input.actor_lanes,
            input.time_now_us,
            config,
        );
        let forecast = forecast_actors_with(
            &input.actors,
            anchor,
            table,
            *station0,
            config,
            velocity_limit,
            &lateral_accels,
        );
        let target_speed = config.target_speed_mps(input.speed_limit_mps, velocity_limit);
        let (ego_offsets, ego_radius) = config.ego_footprint();
        let ((centres, radii), (headings, slices)) = pad_actors(
            &forecast.centres,
            &forecast.radii,
            &forecast.headings,
            &forecast.slices,
            config.limits.max_actor_discs,
        );
        let mut excused = standing_aside(&centres, &radii, table, *station0, &config.limits);
        // What is gone round -- every vehicle gone round as one -- is passed
        // close by on purpose.
        if !radii.is_empty() && !self.memory.passed_boxes.is_empty() {
            let passed = moved_boxes(&anchor.inverse(), &self.memory.passed_boxes);
            for (e, p) in excused.iter_mut().zip(&centres[0]) {
                if on_any_box(&passed, *p) {
                    *e = 1.0;
                }
            }
        }
        let following =
            coming_from_behind(&centres, &radii, table, *station0, input.speed_mps, config);
        let roles = excused
            .iter()
            .zip(following)
            .map(|(excused, following)| match (following, *excused > 0.5) {
                (true, _) => ActorRole::Follower,
                (false, true) => ActorRole::Aside,
                (false, false) => ActorRole::Obstacle,
            })
            .collect();
        let gate = config.limits.gate_magnitude_m;
        let published: Vec<[f64; 2]> = input.route.iter().map(|p| [p[0], p[1]]).collect();
        let turn = turn_span_on(
            config,
            input.junction(),
            table,
            &published,
            &mut self.memory.turning,
        );
        // Road users coming up from behind on the side of the turn ahead
        // are yielded to as at a crosswalk: the nearer of the two stops.
        let hook_turn = turn.and(input.junction()).and_then(|j| {
            let side = j.turn.and_then(JunctionTurn::side).or_else(|| {
                let swing = crate::signalling::swing_between(
                    &published,
                    j.entry_m,
                    j.exit_m,
                    config.signalling.sample_m,
                );
                (swing.abs() >= config.signalling.on_deg).then(|| swing.signum())
            })?;
            Some(HookTurn {
                entry_m: table.route_start_m + j.entry_m,
                exit_m: table.route_start_m + j.exit_m,
                side,
            })
        });
        let (hook, hook_found) = read_hook(
            &input.actors,
            anchor,
            table,
            *station0,
            *offset0,
            hook_turn,
            config,
            speed_mps,
            accel_mps2,
            target_speed,
            self.memory.hook.as_ref(),
        );
        self.memory.hook = Some(hook).filter(|h| h.active);
        self.memory.hook_found = hook_found;
        // Oncoming road users whose lanes cross the turn ahead, too, on a
        // turn across their flow.
        let (oncoming, oncoming_found) = read_oncoming(
            &input.actors,
            &input.actor_lanes,
            anchor,
            table,
            *station0,
            *offset0,
            hook_turn,
            input.driving_side.as_deref(),
            config,
            speed_mps,
            accel_mps2,
            target_speed,
            self.memory.oncoming.as_ref(),
        );
        self.memory.oncoming = Some(oncoming).filter(|h| h.active);
        self.memory.oncoming_found = oncoming_found;
        let (yield_station_m, yield_active) = [&crosswalk, &hook, &oncoming]
            .into_iter()
            .filter(|stop| stop.active)
            .map(|stop| stop.stop_station_m)
            .fold((crosswalk.stop_station_m, false), |(m, any), at| {
                (if any { m.min(at) } else { at }, true)
            });
        let mut inputs = RolloutInputs {
            route_xy: table.xy.clone(),
            route_tangent: table.tangent.clone(),
            route_curvature: table.curvature.clone(),
            route_ds: table.ds,
            published_length_m: table.published_length_m,
            station0_m: *station0,
            offset0_m: *offset0,
            offset_slope0: offset_slope0(table, *station0, *offset0),
            offset_curve0: 0.0,
            speed0_mps: speed_mps,
            accel0_mps2: accel_mps2,
            actor_centres: centres,
            actor_radii: radii,
            actor_headings: headings,
            actor_slices: slices,
            n_actors: forecast.n_actors,
            n_forecast_discs: forecast.n_discs(),
            ego_disc_offsets: ego_offsets,
            ego_disc_radius: ego_radius,
            lead_station_m: forecast.lead_station_m,
            lead_speed_mps: forecast.lead_speed_mps,
            lead_centre_station_m: forecast.lead_centre_station_m,
            lead_brake_mps2: forecast.lead_brake_mps2,
            stop_station_m: light.stop_station_m,
            light_gate: if light.active { gate } else { -gate },
            sign_station_m: sign.stop_station_m,
            sign_gate: if sign.active { gate } else { -gate },
            crosswalk_station_m: yield_station_m,
            crosswalk_gate: if yield_active { gate } else { -gate },
            speed_limit_mps: target_speed,
            progress_target_m: match velocity_limit {
                None => config.progress_target_m(target_speed, speed_mps),
                Some(_) => config.paced_progress_target_m(target_speed, speed_mps),
            },
            actor_role: roles,
            route_end_station_m: Some(self.stop_before_m(table, *station0, speed_mps)),
            speed_zones: turn_zone(config, turn)
                .into_iter()
                .chain(self.keep_lateral_zone(anchor, input, frame, speed_mps))
                .chain(posted_zones(config, &input.speed_limits, &frame.0))
                .collect(),
            turning_m: turn,
            lane_room_m: Vec::new(),
            speed_reference_mps: Vec::new(),
            braking_need_mps2: None,
            crossing_ways: self.memory.oncoming_found.ways.clone(),
        };
        if !inputs.speed_zones.is_empty() {
            inputs.progress_target_m =
                config.zoned_progress_target_m(inputs.progress_target_m, speed_mps, |ahead_m| {
                    inputs.limit_at(*station0 + ahead_m, config.limits.speed_tolerance_mps)
                });
        }
        // Once a solve: every rollout of it reads the same.
        inputs.speed_reference_mps = speed_reference(&inputs, config);
        inputs.braking_need_mps2 = Some(braking_need_mps2(&inputs, config));
        inputs
    }

    fn to_trajectory(
        &self,
        plan: &Plan,
        inputs: &RolloutInputs,
        time_now_us: i64,
    ) -> Vec<PlanPoint> {
        let bounds = self.optimizer.bounds(plan.envelope);
        let (positions, headings) = plan_xy_paced(&plan.params, inputs, &self.config, bounds);
        trajectory(time_now_us, &positions, &headings, &self.config)
    }

    /// The step, explained in the specification's own terms
    /// (`_debug_scalars`).
    fn debug_scalars(
        &self,
        solution: &PlanSolution,
        inputs: &RolloutInputs,
        speed_mps: f64,
    ) -> Scalars {
        let mut s = Scalars::default();
        s.set("stl_robustness", solution.robustness);
        s.set(
            "stl_fallback",
            if solution.needs_fallback { 1.0 } else { 0.0 },
        );
        s.set("stl_solve_seconds", solution.solve_seconds);
        s.set("stl_refine_steps", solution.n_refine_steps as f64);
        // Every candidate is evaluated in the one path there is.
        s.set("stl_vmap", 1.0);
        s.set("current_speed_mps", speed_mps);
        s.set("route_length_m", inputs.published_length_m);
        s.set("n_actor_discs", inputs.n_forecast_discs as f64);
        s.set(
            "n_actor_discs_dropped",
            inputs
                .n_forecast_discs
                .saturating_sub(inputs.n_actor_discs()) as f64,
        );
        s.set("n_actors", inputs.n_actors as f64);
        s.set(
            "light_active",
            if inputs.light_gate > 0.0 { 1.0 } else { 0.0 },
        );
        s.set(
            "stop_line_active",
            if inputs.sign_gate > 0.0 { 1.0 } else { 0.0 },
        );
        s.set(
            "crosswalk_active",
            if inputs.crosswalk_gate > 0.0 {
                1.0
            } else {
                0.0
            },
        );
        for (name, value) in &solution.per_rule {
            s.set(format!("stl_rule_{name}"), *value);
        }
        if let Some(rule) = &solution.imminent_rule {
            s.set(format!("stl_fallback_rule_{rule}"), 1.0);
        }
        if solution.plan.envelope == Envelope::Emergency {
            // No comfortable plan kept the hard rules: this one brakes
            // harder than comfort allows to.
            s.set("stl_beyond_comfort", 1.0);
        }
        let signal = &solution.signal;
        s.set("target_speed_mps", inputs.speed_limit_mps);
        if !inputs.speed_zones.is_empty() {
            s.set(
                "zone_speed_limit_mps",
                inputs.limit_at(inputs.station0_m, self.config.limits.speed_tolerance_mps),
            );
        }
        s.set("plan_mean_speed_mps", plan_mean_speed(signal));
        s.set(
            "min_clearance_m",
            signal
                .column(col::CLEARANCE)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
        );
        s.set(
            "min_headway_slack_m",
            signal
                .column(col::HEADWAY_SLACK)
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
        );
        s
    }
}

/// `d'` of the ego's own heading at `station`, `offset` on `table`: the rig
/// frame's x, the way the ego points, against the route's tangent there --
/// `tan` of the angle between them, by `1 - k d` -- where a plan's path sets
/// out from ([`RolloutInputs::offset_slope0`]). `None` for an ego pointing
/// across the route or back along it (within 60 deg of square to it), where
/// a path along the route does not set out from its heading.
pub fn offset_slope0(table: &RouteTable, station: f64, offset: f64) -> Option<f64> {
    let (_, tangent, curvature) = table.lookup(station);
    // The rig's x, [1, 0], on the route's tangent and normal.
    let (along, across) = (tangent[0], -tangent[1]);
    (along > 0.5).then_some(across / along * (1.0 - curvature * offset))
}

/// The route table, long enough for the fastest plan under
/// `velocity_limit`, reaching back over the ego, and the ego's `(station,
/// offset)` on it (`_locate_ego`).
pub fn locate_ego(
    config: &StlDriverConfig,
    route: &[[f64; 3]],
    velocity_limit: Option<f64>,
) -> Result<Frame, Error> {
    let xy: Vec<P2> = route.iter().map(|p| [p[0], p[1]]).collect();
    let table = RouteTable::build(
        &xy,
        config.route_table_ds_m,
        config.route_table_length_m(velocity_limit),
        distance_behind_start(&xy, [0.0, 0.0]),
    )?;
    let (station, offset) = table.project([0.0, 0.0]);
    Ok((table, station, offset))
}

/// Station of the end of the route where it ends; `+inf` where it goes on
/// (`route_end_station_m`).
pub fn route_end_station_m(table: &RouteTable, station0_m: f64, config: &StlDriverConfig) -> f64 {
    let within = config.limits.route_ends_within_m;
    if within > 0.0 && table.published_length_m - station0_m < within {
        table.published_length_m
    } else {
        f64::INFINITY
    }
}

/// The plan's mean speed over the horizon, m/s.
fn plan_mean_speed(signal: &Signal<f64>) -> f64 {
    let speeds = signal.column(col::SPEED);
    speeds.iter().sum::<f64>() / speeds.len().max(1) as f64
}

/// A pass's shift as one number (`pass_shift_m`): the largest offset off
/// the route, signed by the side the offsets lie on overall.
fn widest_shift(offsets: &[f64]) -> f64 {
    let largest = offsets.iter().fold(0.0f64, |m, o| m.max(o.abs()));
    let sum: f64 = offsets.iter().sum();
    if sum > 0.0 {
        largest
    } else if sum < 0.0 {
        -largest
    } else {
        0.0
    }
}

/// [`RolloutInputs::lane_room_m`] per row of `table`: the room at each
/// waypoint of `route`, by its station, linear between them and held past
/// the ends.
fn lane_room_rows(table: &RouteTable, route: &[[f64; 3]], room: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let stations: Vec<f64> = route
        .iter()
        .map(|p| table.project([p[0], p[1]]).0)
        .collect();
    (0..table.xy.len())
        .map(|j| {
            let s = j as f64 * table.ds;
            let k = stations.partition_point(|x| *x <= s);
            if k == 0 {
                room[0]
            } else if k >= stations.len() {
                room[stations.len() - 1]
            } else {
                let (s0, s1) = (stations[k - 1], stations[k]);
                let w = if s1 > s0 {
                    ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                [0, 1].map(|i| room[k - 1][i] + w * (room[k][i] - room[k - 1][i]))
            }
        })
        .collect()
}
