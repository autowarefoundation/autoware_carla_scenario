"""Distance from an entity to a fixed place on the map."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional, Union

from ...enum_settings import bool_setting
from ...coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ...coordinate.transform import to_carla_location
from ...trajectory.model import (
    MapPose,
    RelativeLanePose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
    TrajectoryVertex,
    placed_against_entity,
)
from ...entity_role import EntityRole
from ...kinematics import Vector3
from ...utils.clearance import actor_vertical_span_at
from ..base import ScenarioResult, find_actor_by_role_name
from ..comparison import ComparisonRule, ScalarComparisonRule
from .base import CompositionCondition
from .distance_measure import RelativeDistanceType

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)


class EntityPositionDistanceCondition(CompositionCondition):
    """Pass condition on the distance from an entity to a place on the map.

    The sibling of :class:`EntityDistanceCondition`, which measures between two
    *entities*.  This one measures to a place: a stop line, a conflict point,
    the mouth of a junction, or a spot written against an entity (20 m ahead
    of the ego in its lane, say).  Both readings are wanted
    and neither substitutes for the other, which is why this is a second
    condition rather than a target that may be either.

    Like the other distance conditions the measurement is horizontal by
    default: two points on a slope are not far apart because of the height
    between them.

    .. note::
        The *position* is resolved to a CARLA world location **in this
        constructor**, and resolving a Lanelet2 pose reads the map, so
        :class:`~autoware_carla_scenario.coordinate.map_manager.MapManager`
        must be initialised first.  Conditions are built inside a scenario's
        ``setup()``, against a live world, so that holds there; a
        :class:`CarlaWorldPose` needs no map and can be built anywhere.

        Resolving once rather than on every tick is not only cheaper: it means
        a lanelet that does not exist on the map fails while the scenario is
        being built, rather than silently never firing during the run.

        Any other position a trajectory vertex takes -- a route pose, placed on
        the scenario's route -- is resolved when it is first measured to; one
        that cannot be placed holds nothing, said once.

        A place written against an entity -- a
        :class:`~autoware_carla_scenario.trajectory.model.RelativeLanePose`,
        against its ``entity_ref``; a route pose without an anchor, against
        the ego -- moves with it, so it is placed afresh on every tick.
        While that entity is not in the scene (not spawned yet, gone, or
        parked under the map) the place is nowhere and nothing is measured,
        as for an absent second entity of :class:`EntityDistanceCondition`.

    Args:
        entity_name: The ``role_name`` attribute of the actor to measure from.
        position: Where to measure to, as a Lanelet2, OpenDRIVE or CARLA world
            pose, or any position a trajectory vertex takes (a route pose,
            or a pose relative to an entity, say).  Unlike :class:`EntityLanePositionCondition`, which uses only
            the lane a pose names, this uses the point: ``s`` along the lanelet
            is part of the answer.
        value: Threshold distance in metres.
        rule: Comparison operator applied to ``distance`` vs *value*.
        vertical: Include the height difference in the measurement.  Off by
            default.  The height is measured from the bottom of the entity's
            bounding box -- where it stands -- not from its origin: a CARLA
            walker's origin is in the middle of its box, so a pedestrian
            standing on the place reads ``0``, as a vehicle does (#4331).  An
            entity with no box to read is measured from its origin.
        distance_type: Which component of the separation is measured:
            the straight line (the default), or along or across the
            place's lane -- the way the lane runs there, as
            :func:`~autoware_carla_scenario.trajectory.resolve.resolve_along_lane`
            places a pose that states no heading, or else (a crossing
            place) as a spawn there faces it
            (:func:`~autoware_carla_scenario.trajectory.resolve.heading_without_yaw`,
            #4403); a place with no heading either way is not measured.
            Across reads how far the
            entity is from the lane's centreline at the place, whatever the
            place's ``s``: a route pose put on the lane beside the route at
            the entity's route ``s`` is abreast of it only where the two
            lanes run alike, and where one bends away at a lanelet's end and
            the other does not (a lane that merges) the straight line also
            counts how far ahead or behind the place is (#4272).  Height
            is left out of both.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        label: Human-readable identifier for this condition.
        signed: Along the place's lane only: how far the place is ahead of
            the entity, the way the lane runs, negative once the entity is
            past it, rather than how far apart -- so ``value=0`` with
            ``GREATER_THAN`` reads "not yet at the place".  Off by default.
        edge_to_edge: Measure from the entity's bounding box rather than
            from its origin (OpenSCENARIO's ``freespace``): the straight
            line to the nearest point of its box on the ground, ``0`` with
            the place inside it; along or across the lane, what is left of
            the separation beyond the box's reach that way, ``0`` within it
            -- signed, as ssv2 measures it, the front's distance to a place
            ahead of the entity's origin and the rear's to one behind it,
            negative once the front is past it.  An entity with no box is
            measured from its origin.  Off by default.

    Raises:
        ValueError: If *tolerance* is negative, or *signed* is asked of a
            distance that is not along the place's lane.
    """

    # Declared for the static check (docs/typecheck.md).
    # The position, held as a vertex.
    _at: TrajectoryVertex
    _target: Optional[Vector3]
    # False when the place has no height: neither its own nor the road's.
    _height_known: bool
    # Placed against an entity, afresh on every tick (placed_against_entity).
    _follows: bool
    _unplaced: bool
    _said_unplaced: bool
    _placed_on_build: bool
    _vertical: bool
    _distance_type: RelativeDistanceType
    _signed: bool
    _edge_to_edge: bool
    # The way the place's lane runs there, CARLA yaw (degrees); ``None`` until
    # placed, or for a place with no heading.
    _heading_deg: Optional[float]
    _comparison: ScalarComparisonRule

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        position: Union[
            CarlaWorldPose,
            Lanelet2Pose,
            OpenDrivePose,
            MapPose,
            RelativeLanePose,
            RouteLanePose,
            RouteOppositePose,
            RouteCrossingPose,
            RouteCrosswalkPose,
            RouteRoadsidePose,
        ],
        value: float,
        rule: ComparisonRule = ComparisonRule.LESS_THAN,
        vertical: bool = False,
        tolerance: float = 1e-6,
        distance_type: RelativeDistanceType = RelativeDistanceType.EUCLIDEAN,
        *,
        label: str,
        signed: bool = False,
        edge_to_edge: bool = False,
    ) -> None:
        super().__init__(entity_name=entity_name, label=label)
        signed = bool_setting("signed", signed)
        self._edge_to_edge = bool_setting("edge_to_edge", edge_to_edge)
        # First, so a bad tolerance is refused before the place is looked up.
        self._comparison = ScalarComparisonRule(
            field="distance", rule=rule, value=value, tolerance=tolerance
        )
        self._at = TrajectoryVertex(position)
        self._distance_type = RelativeDistanceType(distance_type)
        if signed and self._distance_type is not RelativeDistanceType.LONGITUDINAL:
            raise ValueError(
                "signed is a distance along the place's lane (ahead of the "
                "entity, or past it); measure distance_type=LONGITUDINAL"
            )
        self._signed = signed
        self._heading_deg = None
        self._target = None
        self._height_known = True
        self._follows = placed_against_entity(position)
        self._unplaced = False
        self._said_unplaced = False
        # A map pose now (a lanelet the map lacks fails here); any other
        # when it is first measured to.
        held = self._at.position
        if isinstance(held, Lanelet2Pose):
            lane: Lanelet2Pose = held
            self._target = self._located(to_carla_location(lane))
        elif isinstance(held, OpenDrivePose):
            road: OpenDrivePose = held
            self._target = self._located(to_carla_location(road))
        elif isinstance(held, CarlaWorldPose):
            world_pose: CarlaWorldPose = held
            self._target = self._located(to_carla_location(world_pose))
        self._placed_on_build = self._target is not None
        if self._placed_on_build and self._directional:
            from ...trajectory.resolve import resolve_along_lane  # noqa: PLC0415

            self._heading_deg = resolve_along_lane(held)[3]
        self._vertical = bool_setting("vertical", vertical)

    @property
    def _directional(self) -> bool:
        return self._distance_type is not RelativeDistanceType.EUCLIDEAN

    @staticmethod
    def _located(location: "carla.Location") -> Vector3:
        return Vector3(float(location.x), float(location.y), float(location.z))

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        target = self._target
        if target is not None:
            details.update({"target_x": target.x, "target_y": target.y})
            if self._height_known:
                details["target_z"] = target.z
        else:
            details["position"] = type(self._at.position).__name__
        details.update(
            {
                "vertical": self._vertical,
                "distance_type": self._distance_type.name,
                "signed": self._signed,
                "edge_to_edge": self._edge_to_edge,
                "value": self._comparison.value,
                "rule": self._comparison.rule.name,
            }
        )
        return details

    def reset(self) -> None:
        """Place a position that is not a map pose afresh next time it is
        measured to (:meth:`CompositionCondition.reset`): a route pose is
        placed on the run's route, which may be another."""
        super().reset()
        self._unplaced = False
        self._said_unplaced = False
        if not self._placed_on_build:
            self._target = None
            self._heading_deg = None
            self._height_known = True

    def _place(self, world: "carla.World", z_hint: float = 0.0) -> Optional[Vector3]:
        """The place in CARLA's world, placed the first time it is asked for
        (on every call, one placed against an entity); ``None`` while that
        entity is not in the scene, or (said once) when it cannot be placed.

        A place with no height of its own (a :class:`MapPose` without ``z``, a
        crosswalk or roadside pose) stands on the road under it, read once from
        the run's map near *z_hint* (the entity's height: where roads are
        stacked, the road it is on); where none can be read the height is
        unknown and left out of a vertical measurement."""
        target = self._target
        if self._unplaced or (target is not None and not self._follows):
            return target
        from ...trajectory.resolve import (  # noqa: PLC0415
            heading_without_yaw,
            resolve_along_lane,
            resolve_position,
            road_height,
        )
        from ..entity_existence import ReferenceAbsentError, ReferencePoses  # noqa: PLC0415

        reference = ReferencePoses(world, present_only=True)
        try:
            resolve = resolve_along_lane if self._directional else resolve_position
            x, y, z, yaw = resolve(self._at.position, reference.pose)
            if yaw is None and self._directional:
                # No heading of its own that resolve_along_lane fills in (a
                # crossing place): along the lane it is on, as a spawn there
                # and PlaceClearCondition face it (heading_without_yaw,
                # #4403).
                yaw = heading_without_yaw(self._at.position, reference.pose)
        except ReferenceAbsentError:
            # Waited for, quietly: the place is nowhere until it is there.
            self._target = None
            return None
        except ValueError as exc:
            # A fixed place will not resolve on a later call; one that moves
            # with an entity may, so it is tried again, said once.
            self._target = None
            if not self._follows:
                self._unplaced = True
            if not self._said_unplaced:
                self._said_unplaced = True
                logger.warning("%s: no place to measure to: %s", self.label, exc)
            return None
        self._height_known = True
        height = 0.0
        if z is not None:
            height = float(z)
        else:
            surface = road_height(world)(float(x), float(y), z_hint)
            if surface is not None:
                height = float(surface)
            else:
                self._height_known = False
        placed = Vector3(float(x), float(y), height)
        self._target = placed
        self._heading_deg = None if yaw is None else float(yaw)
        return placed

    def _measure(self, world: "carla.World") -> Optional[float]:
        """Return the distance from the entity to the place, or ``None``."""
        assert self._entity_name is not None  # noqa: S101
        entity = find_actor_by_role_name(world, self._entity_name)
        if entity is None:
            return None
        location = entity.get_location()
        # Where the entity stands: the bottom of its box, which for a vehicle
        # is within a few cm of its origin and for a walker half its height
        # below (#4331).  The road under a place with no height is read near
        # it, too.
        feet = actor_vertical_span_at(entity, float(location.z))[0]
        target = self._place(world, feet)
        if target is None:
            return None

        if self._edge_to_edge:
            return self._edge_to_edge_gap(entity, target, feet)
        dx, dy = target.x - location.x, target.y - location.y
        if self._directional:
            heading = self._heading_deg
            if heading is None:
                return None
            yaw = math.radians(heading)
            along = dx * math.cos(yaw) + dy * math.sin(yaw)
            across = -dx * math.sin(yaw) + dy * math.cos(yaw)
            if self._distance_type is RelativeDistanceType.LATERAL:
                return abs(across)
            return along if self._signed else abs(along)
        dz = 0.0
        if self._vertical and self._height_known:
            dz = target.z - feet
        offset = Vector3(
            dx,
            dy,
            dz,
        )
        return offset.magnitude()

    def _edge_to_edge_gap(
        self, entity: "carla.Actor", target: Vector3, feet: float
    ) -> Optional[float]:
        """The distance from *entity*'s bounding box to *target*
        (*edge_to_edge*), measured as :meth:`_measure` measures from its
        origin otherwise."""
        from ...utils.polygon import polygon_distance  # noqa: PLC0415
        from .distance_measure import (  # noqa: PLC0415
            _box_centre,
            _ground_corners,
            half_extent_along,
        )

        centre = _box_centre(entity)
        dx, dy = target.x - centre.x, target.y - centre.y
        if self._directional:
            heading = self._heading_deg
            if heading is None:
                return None
            yaw = math.radians(heading)
            way = Vector3(math.cos(yaw), math.sin(yaw), 0.0)
            side = Vector3(-math.sin(yaw), math.cos(yaw), 0.0)
            if self._distance_type is RelativeDistanceType.LATERAL:
                across = abs(-dx * math.sin(yaw) + dy * math.cos(yaw))
                return max(0.0, across - half_extent_along(entity, side))
            along = dx * math.cos(yaw) + dy * math.sin(yaw)
            reach = half_extent_along(entity, way)
            if self._signed:
                # As ssv2 measures free space along the lane: from the front
                # to a place ahead of the entity's origin, and from the rear
                # to one behind it -- negative once the front is past it.
                origin = entity.get_location()
                ahead = (target.x - origin.x) * math.cos(yaw) + (
                    target.y - origin.y
                ) * math.sin(yaw)
                return along - reach if ahead >= 0.0 else along + reach
            return max(0.0, abs(along) - reach)
        ground = polygon_distance(
            _ground_corners(entity, centre), [(target.x, target.y)]
        )
        if not (self._vertical and self._height_known):
            return ground
        # Above or below the box, beyond its height, the other leg.
        height = target.z - feet
        top = 2.0 * half_extent_along(entity, Vector3(0.0, 0.0, 1.0))
        over = max(0.0, height - top, -height)
        return math.hypot(ground, over)

    @property
    def _component(self) -> str:
        if not self._directional:
            return ""
        return f" [{self._distance_type.value}]"

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result once the distance satisfies the rule."""
        distance = self._measure(world)
        if distance is None:
            return None
        if not self._comparison.satisfied(distance):
            return None

        return ScenarioResult(
            passed=True,
            message=(
                f"Entity '{self._entity_name}' is {distance:.2f} m from the"
                f" position{self._component}, which is {self._comparison.rule.text}"
                f" {self._comparison.value:.2f} m"
            ),
            elapsed_seconds=elapsed,
        )
