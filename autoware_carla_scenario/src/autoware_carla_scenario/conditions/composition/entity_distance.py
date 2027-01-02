"""Relative-distance condition between two entities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Optional, Union

from ...coordinate.assigned_route import AlongRoute, along_assigned_route
from ...coordinate.lane_distance import lane_lateral, lane_offset, lane_separation
from ...coordinate.poses import CarlaWorldPose
from ...coordinate.transform import in_one_lane, to_lanelet2
from ...entity_role import EntityRole
from ...enum_settings import bool_setting, enum_setting
from ...kinematics import Vector3
from ..base import ScenarioResult, find_actor_by_role_name
from ..entity_existence import find_present_actor_by_role_name
from ..comparison import ComparisonRule, ScalarComparisonRule
from .base import CompositionCondition, DistanceCoordinateSystem, actor_id
from .distance_measure import (
    RelativeDistanceType,
    free_along_road,
    half_extent_along,
    separation,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

#: How far along its lane (m), from the start of its lanelet, a vehicle is
#: looked for in another's lane (*in_its_lane*): as far as a lane-frame
#: measurement reaches (:mod:`~autoware_carla_scenario.coordinate.lane_distance`).
_IN_ONE_LANE_M = 200.0


class EntityDistanceCondition(CompositionCondition):
    """Pass condition on the distance from a *source* entity to a *target* entity.

    By default the measured value is the Euclidean distance between the two
    actors' centres, ignoring the ``z`` component -- which is what a scenario
    author means by "how far apart are these two cars".

    Three things change what is being asked, and all of them change the answer
    at the ranges scenarios care about:

    * *coordinate_system* picks the frame.  The entity frame measures the
      straight line between the two; the lane frame measures along the road
      they share, which on a curve is the longer and more useful number.
    * *distance_type* picks the axis.  A car in the next lane is 20 m away
      in a straight line and 2 m away longitudinally, and a
      following-distance or cut-in scenario means the second.  In the lane
      frame, a lateral one is across the source's lane: how far the target
      is beside the source there.
    * *edge_to_edge* measures between the bounding boxes rather than between
      the centres.  The difference is about a vehicle length, which at a 5 m
      threshold is most of the threshold.  Along the road, each box's reach
      along the way the source faces comes off, as
      :class:`~autoware_carla_scenario.conditions.relative_clearance.RelativeClearanceCondition`'s
      *free_space* takes it.

    This is the relational counterpart of
    :class:`~autoware_carla_scenario.conditions.composition.speed.SpeedCondition`:
    it reads as ``source -> target | Distance | <rule> <value> m``.

    Args:
        source: ``role_name`` of the entity the distance is measured *from*.
        target: ``role_name`` of the entity the distance is measured *to*.
        value: Threshold distance in metres.
        rule: Comparison operator applied to ``distance`` vs *value*.
        vertical: Include the ``z`` component in the distance when ``True``.
            Only meaningful for :attr:`RelativeDistanceType.EUCLIDEAN` in the
            entity frame.
        distance_type: Which component of the separation to measure.  Defaults
            to :attr:`RelativeDistanceType.EUCLIDEAN`, the previous behaviour.
            In the lane frame euclidean and longitudinal both measure along
            the road, and lateral across the source's lane: the target, in
            it or in a lane beside it, projected onto the lanelets the source
            drives on straight on ahead and straight back behind it, and the
            difference of the two offsets from that lane's centreline
            (:func:`~autoware_carla_scenario.coordinate.lane_distance.lane_lateral`)
            -- OpenSCENARIO's lateral distance in the ``lane`` coordinate
            system.
        edge_to_edge: Measure between the bounding boxes rather than the
            centres, clamped at zero once they overlap.  Off by default;
            OpenSCENARIO's ``freespace``.  In the lane frame the distance
            along the road less each box's reach along the way the source
            faces (a half length, or a half width for one square across),
            keeping its sign when *signed*; across the lane, each box's
            reach across it (a half width for one along it), clamped at zero
            in the same way.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        signed: Measure which side of the source the target is on, rather
            than how far apart.  In the lane frame, ahead (positive) or behind
            (negative) the source along the road, the way it faces
            (:func:`~autoware_carla_scenario.coordinate.lane_distance.lane_offset`):
            ``value=-30`` with ``LESS_THAN_OR_EQUAL`` reads "at least 30 m
            behind the source"; across it (a lateral *distance_type*), to the
            left of the source's lane, the way it runs (positive), or to its
            right.  In the entity frame, with a longitudinal or
            lateral *distance_type*, ahead (positive) or behind along the
            source's heading, or to its left (positive) or right; with
            *edge_to_edge*, the gap between the boxes, zero while they overlap
            along that axis -- so a target whose box is wholly ahead of the
            source's front is ``> 0``, one wholly behind its rear ``< 0``.
            In the route frame, ahead (positive) or behind along the
            scenario's route, or to its left (positive) or right, boxes
            included in the same way.  Off by default; not for a euclidean
            distance, which has no side.
        in_its_lane: Only in the lane frame: measure only while the target
            is in the source's lane, ahead or behind -- on a lanelet the one
            behind can reach without changing lanes
            (:func:`~autoware_carla_scenario.coordinate.in_one_lane`) -- and
            nothing (the condition does not hold) while it is in a lane
            beside or on a road no lane joins.  What scenario_simulator_v2
            measures along the lane: a vehicle in the next lane has no
            distance along it, so "behind the ego" means behind it in its
            lane.  Off by default: along the road, whichever lane each is in.
            Across the lane (a lateral *distance_type*), a target is then
            measured only in the source's lane itself, not in a lane beside
            it, as scenario_simulator_v2 reads a lateral distance with its
            default routing.
        coordinate_system: :attr:`~DistanceCoordinateSystem.ENTITY` (default)
            measures the straight line between the two.
            :attr:`~DistanceCoordinateSystem.LANE` measures along the roads
            that connect them, which on a curve is the longer and more useful
            number, and which reaches through a junction by the shortest chain
            of roads that joins the two.
            :attr:`~DistanceCoordinateSystem.ROUTE` measures along the
            scenario's route (the difference of the two route s) or across
            it (of their offsets from its reference line), following the
            route through a turn: where a road user crossing the road the
            route turns into is in the ego's way, and whether ahead of it.
        label: Human-readable identifier for this condition.

    Raises:
        ValueError: If *tolerance* is negative, if *distance_type* or
            *coordinate_system* names no member, or if a combination asks for
            two incompatible measurements at once:

            * *vertical* with a directional *distance_type*, or in the lane
              frame.  Longitudinal, lateral and along-the-road are all
              ground-plane, so asking for height as well is a contradiction
              rather than a refinement.
            * a euclidean distance, or *vertical*, in the route frame, which
              has only its two ground-plane axes.

            Each is refused rather than resolved, because resolving it silently
            would leave the document saying something the run does not do.
    """

    # Declared for the static check (docs/typecheck.md).
    _target: str
    _vertical: bool
    _distance_type: RelativeDistanceType
    _edge_to_edge: bool
    _coordinate_system: DistanceCoordinateSystem
    _signed: bool
    _in_its_lane: bool
    _joined: dict[tuple[int, int], bool]
    _near: dict[str, float]
    _comparison: ScalarComparisonRule

    def __init__(
        self,
        source: Union[EntityRole, str],
        target: Union[EntityRole, str],
        value: float,
        rule: ComparisonRule = ComparisonRule.LESS_THAN,
        vertical: bool = False,
        distance_type: RelativeDistanceType = RelativeDistanceType.EUCLIDEAN,
        edge_to_edge: bool = False,
        tolerance: float = 1e-6,
        coordinate_system: DistanceCoordinateSystem = (DistanceCoordinateSystem.ENTITY),
        *,
        label: str,
        signed: bool = False,
        in_its_lane: bool = False,
    ) -> None:
        # "false" would read as true (#3468).
        vertical = bool_setting("vertical", vertical)
        edge_to_edge = bool_setting("edge_to_edge", edge_to_edge)
        signed = bool_setting("signed", signed)
        in_its_lane = bool_setting("in_its_lane", in_its_lane)
        # A name as text ("LANE") matched no member and measured the entity
        # frame (#3296).
        distance_type = enum_setting(
            "distance_type", RelativeDistanceType, distance_type
        )
        coordinate_system = enum_setting(
            "coordinate_system", DistanceCoordinateSystem, coordinate_system
        )
        in_lane = coordinate_system is DistanceCoordinateSystem.LANE
        on_route = coordinate_system is DistanceCoordinateSystem.ROUTE
        if on_route and (vertical or distance_type is RelativeDistanceType.EUCLIDEAN):
            raise ValueError(
                "a route-frame distance is measured along the route or across "
                "it: choose a longitudinal or lateral distance_type, without "
                "vertical"
            )
        if signed and not in_lane and distance_type is RelativeDistanceType.EUCLIDEAN:
            raise ValueError(
                "signed says which side of the source the target is on: "
                "measure in the lane frame, or a longitudinal or lateral "
                "distance in the entity or route frame; a euclidean distance "
                "has no side"
            )
        if vertical and in_lane:
            raise ValueError(
                "a lane-frame distance is measured along the road and has no "
                "vertical component; drop vertical=True, or measure in the "
                "entity frame"
            )
        if vertical and distance_type is not RelativeDistanceType.EUCLIDEAN:
            raise ValueError(
                "vertical applies to a euclidean distance; "
                f"{distance_type.value} is a ground-plane component"
            )
        if in_its_lane and not in_lane:
            raise ValueError(
                "in_its_lane asks whether the target is in the source's lane, "
                "along the road: measure in the lane frame"
            )
        super().__init__(entity_name=source, label=label)
        # Kept as its string, the one thing every use of it reads.
        self._target = str(target)
        self._vertical = vertical
        self._distance_type = distance_type
        self._edge_to_edge = edge_to_edge
        self._coordinate_system = coordinate_system
        self._signed = signed
        self._in_its_lane = in_its_lane
        # Whether a lanelet joins another in one lane: the map does not change.
        self._joined = {}
        # Where each was last found along the route: a route through the
        # same place twice is followed pass by pass.
        self._near = {}
        self._comparison = ScalarComparisonRule(
            field="distance", rule=rule, value=value, tolerance=tolerance
        )

    def prepare(self, world: "carla.World") -> None:
        """Build the map's routing graph now, before the run moves, rather
        than on the first check that asks whether the two are in one lane
        (*in_its_lane*), or across the source's lane (a lateral distance in
        the lane frame, which walks it): on a city map that takes tens of
        seconds."""
        super().prepare(world)
        across_lane = (
            self._coordinate_system is DistanceCoordinateSystem.LANE
            and self._distance_type is RelativeDistanceType.LATERAL
        )
        if not self._in_its_lane and not across_lane:
            return
        from ...coordinate.map_manager import MapManager  # noqa: PLC0415

        try:
            MapManager.get_instance().routing_graph
        except RuntimeError:
            # No map: the condition reads nothing, as it would then.
            pass

    def reset(self) -> None:
        """Forget where the two were last found along the route
        (:meth:`BaseCondition.reset`)."""
        super().reset()
        self._near = {}

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "source": str(self._entity_name),
                "target": str(self._target),
                "value": self._comparison.value,
                "rule": self._comparison.rule.name,
                "vertical": self._vertical,
                "distance_type": self._distance_type.name,
                "edge_to_edge": self._edge_to_edge,
                "coordinate_system": self._coordinate_system.name,
                "signed": self._signed,
                "in_its_lane": self._in_its_lane,
            }
        )
        return details

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def _measure(self, world: "carla.World") -> Optional[float]:
        """Return the source-to-target distance, or ``None`` if unavailable."""
        assert self._entity_name is not None  # noqa: S101
        source = find_actor_by_role_name(world, self._entity_name)
        target = find_present_actor_by_role_name(world, self._target)
        if source is None or target is None:
            return None

        if (
            self._coordinate_system is DistanceCoordinateSystem.LANE
            and self._distance_type is RelativeDistanceType.LATERAL
        ):
            return self._across_lane(source, target)

        if self._coordinate_system is DistanceCoordinateSystem.LANE:
            # Unsigned, so neither entity has to be moving for this to mean
            # something -- unlike a headway, a separation has no direction.
            if self._in_its_lane and not self._in_one_lane(source, target):
                return None
            src_loc = source.get_location()
            tgt_loc = target.get_location()
            yaw = float(source.get_transform().rotation.yaw)
            along: Optional[float]
            route = self._on_route(source, target)
            if route is not None:
                along = route.gap if self._signed else abs(route.gap)
                if not self._edge_to_edge:
                    return along
                return free_along_road(source, target, along, yaw)
            if self._signed:
                along = lane_offset(
                    CarlaWorldPose(x=src_loc.x, y=src_loc.y, z=src_loc.z, yaw=yaw),
                    CarlaWorldPose(x=tgt_loc.x, y=tgt_loc.y, z=tgt_loc.z, yaw=0.0),
                )
            else:
                along = lane_separation(
                    CarlaWorldPose(x=src_loc.x, y=src_loc.y, z=src_loc.z, yaw=0.0),
                    CarlaWorldPose(x=tgt_loc.x, y=tgt_loc.y, z=tgt_loc.z, yaw=0.0),
                )
            if along is None or not self._edge_to_edge:
                return along
            return free_along_road(source, target, along, yaw)

        if self._coordinate_system is DistanceCoordinateSystem.ROUTE:
            from .route_distance import route_place, route_separation  # noqa: PLC0415

            source_place = route_place(source, self._near.get("source"))
            target_place = route_place(target, self._near.get("target"))
            self._near = {"source": source_place.s, "target": target_place.s}
            return route_separation(
                source,
                target,
                source_place,
                target_place,
                distance_type=self._distance_type,
                edge_to_edge=self._edge_to_edge,
                signed=self._signed,
            )

        return separation(
            source,
            target,
            distance_type=self._distance_type,
            edge_to_edge=self._edge_to_edge,
            vertical=self._vertical,
            signed=self._signed,
        )

    def _across_lane(
        self, source: "carla.Actor", target: "carla.Actor"
    ) -> Optional[float]:
        """The distance across the source's lane from *source* to *target*
        (:func:`~...coordinate.lane_distance.lane_lateral`), between the
        boxes with *edge_to_edge*: less each box's reach across the lane
        where it is, clamped at zero while they overlap, keeping its sign."""
        route = self._on_route(source, target)
        if route is not None:
            across_offset = route.offset
            source_left = route.source.left
            target_left = route.target.left
        else:
            src_loc = source.get_location()
            tgt_loc = target.get_location()
            yaw = float(source.get_transform().rotation.yaw)
            target_yaw = float(target.get_transform().rotation.yaw)
            across = lane_lateral(
                CarlaWorldPose(x=src_loc.x, y=src_loc.y, z=src_loc.z, yaw=yaw),
                CarlaWorldPose(x=tgt_loc.x, y=tgt_loc.y, z=tgt_loc.z, yaw=target_yaw),
                in_its_lane=self._in_its_lane,
            )
            if across is None:
                return None
            across_offset = across.offset
            source_left = across.source_left
            target_left = across.target_left
        offset = across_offset if self._signed else abs(across_offset)
        if not self._edge_to_edge:
            return offset
        reach = half_extent_along(
            source, Vector3(source_left[0], source_left[1], 0.0)
        ) + half_extent_along(target, Vector3(target_left[0], target_left[1], 0.0))
        return math.copysign(max(0.0, abs(offset) - reach), offset)

    def _on_route(
        self, source: "carla.Actor", target: "carla.Actor"
    ) -> Optional[AlongRoute]:
        """The two on the route assigned to the source, which the lane frame
        measures along where it has one and the target is abreast of it
        (:mod:`~...coordinate.assigned_route`); ``None`` otherwise, and with
        *in_its_lane*, which asks about the source's lane itself."""
        if self._in_its_lane:
            return None
        src_loc = source.get_location()
        tgt_loc = target.get_location()
        return along_assigned_route(
            str(self._entity_name),
            actor_id(source),
            (src_loc.x, src_loc.y),
            (tgt_loc.x, tgt_loc.y),
        )

    def _in_one_lane(self, source: "carla.Actor", target: "carla.Actor") -> bool:
        """Whether *target* is in *source*'s lane, ahead or behind
        (*in_its_lane*): on the lanelets each is read on, joined without a
        lane change within a measurement's reach.  Not, when either is off
        the map or no map is loaded."""
        ids = []
        for actor in (source, target):
            loc = actor.get_location()
            yaw = float(actor.get_transform().rotation.yaw)
            try:
                pose = to_lanelet2(CarlaWorldPose(x=loc.x, y=loc.y, z=loc.z, yaw=yaw))
            except (RuntimeError, ValueError, KeyError, AttributeError):
                return False
            ids.append(int(pose.lanelet_id))
        key = (ids[0], ids[1])
        joined = self._joined.get(key)
        if joined is None:
            try:
                joined = in_one_lane(ids[0], ids[1], _IN_ONE_LANE_M)
            except (RuntimeError, ValueError, KeyError, AttributeError):
                return False
            self._joined[key] = joined
        return joined

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result when the distance satisfies the comparison rule."""
        distance = self._measure(world)
        if distance is None:
            return None

        if not self._comparison.satisfied(distance):
            return None

        in_lane = self._coordinate_system is DistanceCoordinateSystem.LANE
        lateral = self._distance_type is RelativeDistanceType.LATERAL
        if in_lane and lateral:
            measure = "left across lane" if self._signed else "across lane"
        elif self._signed:
            measure = (
                "ahead along lane"
                if in_lane
                else "ahead"
                if self._distance_type is RelativeDistanceType.LONGITUDINAL
                else "left"
            )
        else:
            measure = "along lane" if in_lane else self._distance_type.value
        if self._coordinate_system is DistanceCoordinateSystem.ROUTE:
            measure += " on route"
        rule_text = self._comparison.rule.text
        return ScenarioResult(
            passed=True,
            message=(
                f"Distance '{self._entity_name}' -> '{self._target}'"
                f" [{measure}]"
                f" ({distance:.2f} m) {rule_text}"
                f" {self._comparison.value:.2f} m at {elapsed:.2f}s"
            ),
            elapsed_seconds=elapsed,
        )
