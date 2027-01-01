"""Example scenario: Ego vehicle passes through an intersection on expected roads.

This scenario spawns the ego vehicle on a configurable lanelet, sets all
traffic lights to green, and verifies that the vehicle traverses the expected
OpenDRIVE roads.  Each road check uses a
:class:`~autoware_carla_scenario.StickyCondition` so that the condition latches
once the vehicle visits the road, and the conditions are combined with
:class:`~autoware_carla_scenario.AndCondition` to assert the full route.

The ego is routed along ``expected_route_lanelet_ids`` rather than turned at
the junction by a generic turn, which may take a sibling fork out of it
(#4617): the route's lanelets are the waypoints of the ego's
:class:`~autoware_carla_scenario.RoutingAction`
(:meth:`~autoware_carla_scenario.BaseScenario.derive_waypoints_from_route`),
and its last lanelet is the goal.  That fixes the road the ego comes out on;
the lane it takes through the junction is its driver's (an Autoware ego plans
the route's, a TrafficManager ego picks the connector inside the junction
itself).  The optional ``turn_direction`` (``"left"`` / ``"right"`` /
``"straight"``) names the movement, which the indicator checks below judge; it
does not steer, and it must be the movement of the route's first junction
-- its first run of tagged lanelets, read as the framework's route search
reads it (:func:`check_turn_matches_route`).  An optional
``min_speed_kmh`` adds a :class:`~autoware_carla_scenario.SpeedCondition` fail
condition.

More fail conditions judge how the ego turns, from the start until it is
through the junction: ``turn_indicator_before_m`` fails a run whose ego, that
close to the junction and not yet in it, does not show the indicator of its
turn;
``max_steering_reversals`` one whose steering turned back that many times (the
``steering_reversals`` metric); and ``max_turn_indicator_changes``, counted
apart from the steering, one whose indicators changed that many times (the
``turn_indicator_changes`` metric).

Typical usage
-------------
Straight-through::

    uv run scenario scenario=intersection_passing/straight

Left turn::

    uv run scenario scenario=intersection_passing/left_turn

Its route and turn checks are tested with CARLA stubbed, in
``test/carla_scenario/test_intersection_passing.py``.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence

import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    EGO_ROLE_NAME,
    AndCondition,
    BaseScenario,
    ComparisonRule,
    EgoConfig,
    ElapsedTimeCondition,
    EntityLanePositionCondition,
    EntityPositionDistanceCondition,
    EntityRole,
    GroundProjectionConfig,
    Lanelet2Pose,
    MetricCondition,
    NotCondition,
    PersistentCondition,
    SpawnTransform,
    SpeedCondition,
    StickyCondition,
    TimeoutCondition,
    TrafficLightTarget,
    TrafficSignalAction,
    TurnIndicatorCondition,
    TurnIndicatorState,
    VehicleEntity,
    VehicleEntityConfig,
    snap_to_carla_road,
)
from autoware_carla_scenario.failure import FailureCategory
from autoware_carla_scenario.lanelet_junction import TURN_DIRECTION_TAG

from autoware_carla_scenario.coordinate import MapManager, route_road_ids
from autoware_carla_scenario.metrics import STEERING_REVERSALS, TURN_INDICATOR_CHANGES
from autoware_carla_scenario.odd import lanelet_in_junction
from autoware_carla_scenario.route.geometry import junction_turn
from .configs import IntersectionPassingConfig

logger = logging.getLogger(__name__)


def _is_junction_lanelet(lanelet_id: int) -> bool:
    """Whether the lanelet is in a junction, as the ODD reads it
    (:func:`~autoware_carla_scenario.odd.probes.lanelet_in_junction`)."""
    return lanelet_in_junction(
        MapManager.get_instance().lanelet_map.laneletLayer[lanelet_id]
    )


def _junction_turn(lanelet_id: int) -> Optional[str]:
    """A junction lanelet's ``turn_direction`` tag as the map has it
    (``"left"``, ``"right"``, ``"straight"``), or ``None`` for a lanelet in
    no junction (:func:`_is_junction_lanelet`): an untagged one, or a turn
    pocket or its flare before the junction, tagged for the blinker (#3083)
    -- so the run the turn is checked on starts where the indicator checks
    measure from."""
    if not _is_junction_lanelet(lanelet_id):
        return None
    attributes = (
        MapManager.get_instance().lanelet_map.laneletLayer[lanelet_id].attributes
    )
    return str(attributes[TURN_DIRECTION_TAG])


def _run_movement(lanelet_ids: Sequence[int]) -> str:
    """The movement a run of junction lanelets makes, as the framework's route
    search reads it (:func:`~autoware_carla_scenario.route.geometry.junction_turn`):
    ``"straight"``, the one non-straight tag, or ``"mixed"``."""
    manager = MapManager.get_instance()
    layer = manager.lanelet_map.laneletLayer
    return junction_turn(manager.features, [layer[int(i)] for i in lanelet_ids])


def check_turn_matches_route(
    turn_direction: Optional[str],
    route_lanelet_ids: Sequence[int],
    junction_tag: Callable[[int], Optional[str]],
    run_movement: Callable[[Sequence[int]], str],
) -> None:
    """Refuse a ``turn_direction`` that is not the route's movement.

    The ego drives ``expected_route_lanelet_ids`` (#4617), so
    ``turn_direction`` -- what the indicator checks judge the turn by -- has
    to be the movement of the junction it takes first: the route's first run
    of consecutive junction lanelets (*junction_tag* reads a junction
    lanelet's ``turn_direction`` tag, ``None`` for a lanelet in no junction:
    an untagged one, or a turn pocket tagged for the blinker), the one those
    checks measure from.  A junction may be drawn as a chain of tagged
    lanelets -- a short ``straight`` one into the ``right`` one that turns,
    say -- so the run's movement is what *run_movement* reads off the whole
    run, the framework's rule
    (:func:`~autoware_carla_scenario.route.geometry.junction_turn`):
    ``straight`` only when every lanelet is, else its one non-straight tag,
    else ``mixed``.  The config is accepted only when ``turn_direction`` is
    that movement: ``straight`` on a turning chain would switch every
    indicator check off.  A ``mixed`` run, turning both ways, is no movement
    ``turn_direction`` can name, and is refused.  ``None`` names no movement,
    and no check judges one, so it is never refused; nor is a route with no
    junction lanelet, which names no movement to compare against (logged).

    Raises:
        ValueError: If *turn_direction* is not the run's movement, or the run
            is ``mixed``, naming the run's lanelets, their tags and its
            movement.
    """
    if turn_direction is None:
        return
    ids = [int(i) for i in route_lanelet_ids]
    run: list[tuple[int, str]] = []
    for lanelet_id in ids:
        tag = junction_tag(lanelet_id)
        if tag is not None:
            run.append((lanelet_id, tag))
        elif run:
            break
    if not run:
        logger.info(
            "scenario.expected_route_lanelet_ids %s has no junction lanelet: "
            "turn_direction %r is not checked against the map",
            ids,
            turn_direction,
        )
        return
    movement = run_movement([i for i, _ in run])
    if movement == turn_direction:
        return
    shown_run = ", ".join(f"{i} ({tag!r})" for i, tag in run)
    where = (
        f"the first junction of scenario.expected_route_lanelet_ids {ids} -- "
        f"lanelets {shown_run}"
    )
    if movement == "mixed":
        raise ValueError(
            f"scenario.turn_direction is {turn_direction!r}, but {where} -- "
            "turns both ways (movement 'mixed'), which no turn_direction "
            "names. Route through a junction that turns one way."
        )
    raise ValueError(
        f"scenario.turn_direction is {turn_direction!r}, but {where} -- makes "
        f"the movement {movement!r}. The ego drives the route, so the "
        "indicator checks would judge the wrong turn. Set "
        f"scenario.turn_direction to {movement!r}, or route through a "
        f"{turn_direction!r} junction."
    )


#: The indicator a turn is signalled with.
_TURN_INDICATOR: dict[str, TurnIndicatorState] = {
    "left": TurnIndicatorState.LEFT,
    "right": TurnIndicatorState.RIGHT,
}

#: The indicator of the other side, which a turn is not signalled with.
_OPPOSITE_INDICATOR: dict[str, TurnIndicatorState] = {
    "left": TurnIndicatorState.RIGHT,
    "right": TurnIndicatorState.LEFT,
}


class IntersectionPassingScenario(BaseScenario):
    """Spawn the ego and verify it crosses expected roads through an intersection.

    The scenario:

    1. Snaps a Lanelet2 pose to the CARLA road surface for the ego spawn, and
       routes the ego along ``expected_route_lanelet_ids``: its lanelets after
       the spawn's are the route's waypoints and the last one its goal,
       unless a goal or waypoints are configured.  Every ego is sent along
       that route -- an Autoware one plans it, one a traffic backend drives
       is handed it as its path -- so it comes out of the junction on the
       route's exit road, not a sibling fork's (#4617).  A TrafficManager
       ego still picks the connector inside the junction itself.
    2. Sets every traffic light in the world to green so the ego proceeds
       without stopping.
    3. ``turn_direction`` names the movement the route takes: the indicator
       checks below judge it.  It steers nothing, and a config whose
       ``turn_direction`` is not the movement of the route's first junction
       (its first run of tagged lanelets: ``straight`` only if every one is,
       else the one non-straight tag; ``mixed`` is refused) is refused
       (:func:`check_turn_matches_route`).
    4. Registers a pass condition: an :class:`AndCondition` of sticky
       :class:`EntityLanePositionCondition` instances, one per expected road.
       The road the route ends on counts once the ego's front bumper is on
       it: an ego sent to the start of it may stop a little short.
    5. If ``min_speed_kmh`` is set, registers a :class:`SpeedCondition` that
       fails the scenario when the ego drops below the threshold.
    6. If ``turn_indicator_before_m`` is set, fails the scenario once the ego,
       having come that close to the junction and not yet in it, has not shown
       the indicator of its turn for ``turn_indicator_grace_seconds``.
    7. If ``max_steering_reversals`` is set, fails it once the steering has
       turned back that many times; if ``max_turn_indicator_changes`` is, once
       the indicators have changed that many times.  Each is counted on its own.
       If ``opposite_turn_indicator_fails`` is set, fails it once the ego, not
       yet on the road the route ends on, has shown the other side's
       indicator for ``turn_indicator_grace_seconds``.
    8. Registers a :class:`TimeoutCondition` as a fail-safe.

    Once all expected roads have been visited the scenario passes.
    """

    _config: IntersectionPassingConfig

    def __init__(
        self,
        ego_config: EgoConfig,
        spawn_pose: Lanelet2Pose,
        config: IntersectionPassingConfig | None = None,
        ground_projection: GroundProjectionConfig | None = None,
    ) -> None:
        super().__init__(
            ego_config, spawn_pose=spawn_pose, ground_projection=ground_projection
        )
        self._config = config or IntersectionPassingConfig()

    def setup(self) -> None:
        """Snap ego spawn to CARLA road, set lights to green, register conditions."""
        world = self.world
        cfg = self._config

        # The ego drives the route, so the movement the indicator checks
        # judge has to be the route's.
        check_turn_matches_route(
            cfg.turn_direction,
            cfg.expected_route_lanelet_ids,
            _junction_turn,
            _run_movement,
        )

        # --- Route the ego to the end of the route this scenario asserts ---
        # The scenario already declares where the ego is meant to end up, and
        # the last lanelet of that route is where the pass condition latches --
        # the finish line.  A goal given in the config wins.
        self.derive_goal_from_route(cfg.expected_route_lanelet_ids)
        # ... and the way there is the route itself: its lanelets are the
        # waypoints, so the ego is sent out of the junction on the route's
        # exit road rather than whichever fork a turn at the junction would
        # pick (#4617).  After the goal, which it compares against.
        self.derive_waypoints_from_route(cfg.expected_route_lanelet_ids)

        # --- Compute ego spawn from Lanelet2Pose via OpenDrivePose ---
        self._setup_ego_spawn()

        # --- Spawn NPC vehicles ---
        for i, npc_cfg in enumerate(cfg.npc_vehicles, start=1):
            npc_pose = Lanelet2Pose(
                lanelet_id=npc_cfg.spawn_lanelet_id, s=npc_cfg.spawn_s
            )
            # Snapped as the Lanelet2 pose it was authored as.
            npc_snapped = snap_to_carla_road(
                npc_pose, world, ground_projection=self._ground_projection
            )
            npc_entity = VehicleEntity(
                VehicleEntityConfig(
                    role_name=str(EntityRole.npc(i)),
                    spawn_location=SpawnTransform(npc_snapped.to_carla_transform()),
                    vehicle_type=npc_cfg.vehicle_type,
                    initial_speed_kmh=npc_cfg.initial_speed_kmh,
                    spawn_retry_max_count=self.ego_config.spawn_retry_max_count,
                    spawn_retry_t_step=self.ego_config.spawn_retry_t_step,
                    spawn_retry_z_step=self.ego_config.spawn_retry_z_step,
                    ground_projection=self._ground_projection,
                )
            )
            npc_entity.spawn(world)
            self.register_entity(npc_entity)
            logger.info(
                "Spawned NPC %s on lanelet %d (s=%.1f)",
                EntityRole.npc(i),
                npc_cfg.spawn_lanelet_id,
                npc_cfg.spawn_s,
            )

        # --- Set all traffic lights to green ---
        self.register_init(
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
                label="set_all_green",
            )
        )

        # --- Build unique route road IDs from lanelet IDs ---
        road_ids = route_road_ids(list(cfg.expected_route_lanelet_ids))

        # --- Register sticky lane-position conditions ---
        # The goal is the start of the last lanelet, where the ego's centre
        # stops, or a little short of it: its front bumper is on the road the
        # route ends on by then, its centre may never be (#4377).
        sticky_conditions = [
            StickyCondition(
                EntityLanePositionCondition.anywhere_on_road(
                    EGO_ROLE_NAME,
                    rid,
                    reference_point=(
                        "front_bumper" if rid == road_ids[-1] else "origin"
                    ),
                    label=f"ego_on_road_{rid}",
                )
            )
            for rid in road_ids
        ]

        # The road alone is any of its lanes, either way: the route's last
        # lanelet itself is the lane the turn has to come out on.
        if cfg.pass_on_last_lanelet:
            last = int(cfg.expected_route_lanelet_ids[-1])
            sticky_conditions.append(
                StickyCondition(
                    EntityLanePositionCondition(
                        EGO_ROLE_NAME,
                        Lanelet2Pose(lanelet_id=last, s=0.0),
                        reference_point="front_bumper",
                        label=f"ego_on_lanelet_{last}",
                    )
                )
            )

        if len(sticky_conditions) == 1:
            # A turn's route is often its junction and the road after it alone.
            self.register_pass_condition(sticky_conditions[0])
        else:
            self.register_pass_condition(AndCondition(sticky_conditions))

        # --- Fail: speed drops below minimum (if configured) ---
        # Wrapped with ElapsedTimeCondition so the check only activates after
        # a grace period, giving the ego time to reach cruising speed.
        if cfg.min_speed_kmh is not None:
            self.register_fail_condition(
                AndCondition(
                    [
                        ElapsedTimeCondition(
                            cfg.speed_check_delay_seconds,
                            label="speed_check_delay",
                        ),
                        SpeedCondition(
                            entity_name=EGO_ROLE_NAME,
                            value=cfg.min_speed_kmh / 3.6,
                            rule=ComparisonRule.LESS_THAN,
                            label="ego_min_speed",
                        ),
                    ]
                ),
                category=FailureCategory.PROGRESS,
            )

        # --- Fail: no indicator for the turn, close to the junction ---
        # From that close to the junction's mouth (the start of the route's
        # first junction lanelet, at its stop line; the route's first lanelet
        # when none is tagged) until the ego is on that lanelet: the
        # approach.  Each is latched, as the distance grows again inside the
        # junction.  In it, a driver cancels the indicator as the turn
        # straightens out; one that flickers there is turn_indicator_changes'.
        if cfg.turn_indicator_before_m is not None and cfg.turn_direction:
            route = list(cfg.expected_route_lanelet_ids)
            entry = next((i for i in route if _is_junction_lanelet(i)), route[0])
            mouth = Lanelet2Pose(lanelet_id=entry, s=0.0)
            near_junction = StickyCondition(
                EntityPositionDistanceCondition(
                    EGO_ROLE_NAME,
                    mouth,
                    cfg.turn_indicator_before_m,
                    ComparisonRule.LESS_THAN_OR_EQUAL,
                    label="ego_near_junction",
                )
            )
            in_junction = StickyCondition(
                EntityLanePositionCondition(
                    EGO_ROLE_NAME, mouth, label="ego_in_junction"
                )
            )
            signalling = TurnIndicatorCondition(
                EGO_ROLE_NAME,
                _TURN_INDICATOR[cfg.turn_direction],
                label=f"ego_signals_{cfg.turn_direction}",
            )
            self.register_fail_condition(
                PersistentCondition(
                    AndCondition(
                        [
                            near_junction,
                            NotCondition(in_junction, holds_when_pending=True),
                            NotCondition(signalling, holds_when_pending=True),
                        ]
                    ),
                    cfg.turn_indicator_grace_seconds,
                    label=f"no_{cfg.turn_direction}_indicator",
                ),
                category=FailureCategory.SIGNALLING,
            )
            # An approach shorter than the grace -- 5 m at 40 km/h is 0.45 s --
            # never fails the check above: the ego is in the junction first.
            # So it also fails on entering the junction without having shown
            # the indicator anywhere on the approach.
            signalled_on_approach = StickyCondition(
                AndCondition([near_junction, signalling]),
                label=f"ego_signalled_{cfg.turn_direction}",
            )
            self.register_fail_condition(
                AndCondition(
                    [
                        in_junction,
                        NotCondition(signalled_on_approach, holds_when_pending=True),
                    ],
                    label=f"no_{cfg.turn_direction}_indicator_into_junction",
                ),
                category=FailureCategory.SIGNALLING,
            )

        # --- Fail: the steering turned back, or the indicators changed, too
        # often (each counted apart from the other) ---
        for metric, limit in (
            (STEERING_REVERSALS, cfg.max_steering_reversals),
            (TURN_INDICATOR_CHANGES, cfg.max_turn_indicator_changes),
        ):
            if limit is not None:
                self.register_fail_condition(
                    MetricCondition(
                        metric,
                        ComparisonRule.GREATER_THAN_OR_EQUAL,
                        float(limit),
                        label=metric,
                    )
                )

        # --- Fail: the other side's indicator, until out of the junction ---
        # Out of it -- on the road the route ends on, any lane, latched -- the
        # other side's indicator is the next turn's.
        if (
            cfg.opposite_turn_indicator_fails
            and cfg.turn_direction in _OPPOSITE_INDICATOR
        ):
            exit_road = road_ids[-1]
            out_of_junction = StickyCondition(
                EntityLanePositionCondition.anywhere_on_road(
                    EGO_ROLE_NAME, exit_road, label=f"ego_out_on_road_{exit_road}"
                )
            )
            opposite = TurnIndicatorCondition(
                EGO_ROLE_NAME,
                _OPPOSITE_INDICATOR[cfg.turn_direction],
                label=f"ego_signals_opposite_of_{cfg.turn_direction}",
            )
            self.register_fail_condition(
                PersistentCondition(
                    AndCondition(
                        [
                            NotCondition(out_of_junction, holds_when_pending=True),
                            opposite,
                        ]
                    ),
                    cfg.turn_indicator_grace_seconds,
                    label=f"opposite_indicator_for_{cfg.turn_direction}",
                ),
                category=FailureCategory.SIGNALLING,
            )

        # --- Fail-safe timeout ---
        self.register_fail_condition(
            TimeoutCondition(cfg.timeout_seconds, label="scenario_timeout")
        )

    def is_done(self) -> bool:
        """Always ``False`` — termination is driven by pass/fail conditions."""
        return False
