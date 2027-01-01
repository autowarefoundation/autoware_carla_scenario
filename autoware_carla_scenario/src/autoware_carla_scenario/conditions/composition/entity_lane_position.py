"""Entity-lane-position scenario pass condition."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional, Union

from ...coordinate.map_manager import MapManager
from ...coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ...coordinate.transform import (
    lane_change_target_lanelets,
    lanelet_length,
    on_lanelet,
    project_onto_lanelet,
    project_onto_road,
    road_traffic_rule,
    to_opendrive,
)
from ...entity_role import EntityRole
from ...traffic_side import SideByTraffic, TrafficSide
from ...measures import bumpers_of
from ...metrics import _driving_lane_at
from ..base import ScenarioResult, find_actor_by_role_name
from ..comparison import ScalarComparisonRule
from .base import CompositionCondition

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

_VALID_FIELDS = {"s", "t"}

#: The points of an entity a position condition can read: its origin (the
#: actor's location), or the middle of its front bumper (its origin moved
#: forward along its heading by the front of its bounding box), where a stop
#: short of a line is judged.
REFERENCE_POINTS = ("origin", "front_bumper")


def refuse_unknown_reference_point(reference_point: str) -> None:
    """Raise :class:`ValueError` unless *reference_point* is in :data:`REFERENCE_POINTS`."""
    if reference_point not in REFERENCE_POINTS:
        raise ValueError(
            f"reference_point must be one of {REFERENCE_POINTS},"
            f" got {reference_point!r}"
        )


class EntityLanePositionCondition(CompositionCondition):
    """Pass condition that triggers when a named entity is on a specified lane.

    The lane, and the ``s`` / ``t`` its comparison *rules* bound, are read in the
    frame the position was given in:

    * A :class:`Lanelet2Pose` names a lanelet.  The entity has to be within that
      lanelet's bounds, and ``s`` / ``t`` are the lanelet's own -- ``s`` from its
      start along its direction of travel, ``t`` positive to the left of it,
      measured from the line of the nearest centerline segment as
      :func:`~...coordinate.transform.to_lanelet2` measures it (past either end,
      the end segment's line extended; see
      :func:`~...coordinate.transform.project_onto_lanelet`).  This is not the OpenDRIVE road's ``s`` whenever the lanelet runs against
      the road's reference line (every lane with a positive id does) or starts
      partway along it: a stretch written as lanelet ``s`` 75-95 on such a lane
      used to be checked as road ``s`` 75-95, at the other end of the lane.
    * An :class:`OpenDrivePose` or a :class:`CarlaWorldPose` names an OpenDRIVE
      road and lane.  The entity's position is converted to an
      :class:`OpenDrivePose`, the condition matches on its ``road_id`` and
      ``lane_id``, and ``s`` / ``t`` are the road's, along its reference line.
      The entity has to be on a driving lane first (:func:`_on_a_driving_lane`):
      the conversion snaps a point to the nearest driving lane however far off
      it is, so without that a walker on the sidewalk, or a car in a parking
      lot beside the road, would be "on" the lane next to it (#2528).

    The lane is named by a *position* in whichever frame the author thinks in.
    A scenario is written in Lanelet2 -- that is the map an author reads and the
    frame the constraint sweeper resolves spawns in -- while the runtime works
    in OpenDRIVE, so the address is normalised once here, at construction, by
    :func:`~autoware_carla_scenario.coordinate.transform.to_opendrive`.  Doing
    it here rather than in each caller is deliberate: an OpenDRIVE road is *not*
    a lane, and a caller that resolved only the road turned "the entity is on
    lanelet 183" into "the entity is anywhere on road 83" -- which is also true
    while it sits in the neighbouring lane 184, so a cut-in scenario passed
    without the cut-in.

    A condition that means *any* lane of a road is built with
    :meth:`anywhere_on_road` instead.  When comparison *rules* are also
    specified, :func:`project_onto_road` is used to obtain accurate ``s``/``t``
    values on the confirmed road.

    An :class:`EntityExistenceCondition` guard ensures the entity is present
    before the position check runs.

    .. note::
        :class:`~autoware_carla_scenario.coordinate.map_manager.MapManager` must
        be initialised before :meth:`check`, and before *this constructor* when
        *position* is anything but an :class:`OpenDrivePose` -- resolving a
        lanelet to a road and lane reads the map.  Conditions are built inside
        the scenario's ``setup()``, against a live world, so that holds there;
        an :class:`OpenDrivePose` needs no map and can be built anywhere.

    Args:
        entity_name: The ``role_name`` attribute of the actor to track.
        position: Where the entity must be, as a Lanelet2, OpenDRIVE or CARLA
            world pose.  Only the lane it names is used -- say *where along it*
            with *rules*, which are what the runtime compares ``s``/``t``
            against.
        rules: Optional comparison rules applied to the ``s`` and/or ``t``
            coordinates of the resolved :class:`OpenDrivePose`.
        reference_point: Which point of the entity is matched, one of
            :data:`REFERENCE_POINTS`: ``"origin"`` (the actor's location, the
            default) or ``"front_bumper"`` (its origin moved forward along its
            heading to the front of its bounding box; the origin for an actor
            without one).
        label: Human-readable name for the condition.

    Raises:
        ValueError: If any rule has a ``field`` other than ``'s'`` or ``'t'``,
            or *reference_point* is not one of :data:`REFERENCE_POINTS`.
    """

    # Declared for the static check (docs/typecheck.md).
    _road_id: str
    _lane_id: Optional[int]
    _lanelet_id: Optional[int]
    _lanelet_ids: list[int]
    _rules: list[ScalarComparisonRule]
    _reference_point: str

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        position: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose],
        rules: Optional[list[ScalarComparisonRule]] = None,
        *,
        reference_point: str = "origin",
        label: str,
    ) -> None:
        address = to_opendrive(position)
        super().__init__(entity_name=entity_name, label=label)
        self._road_id = address.road_id
        self._lane_id = address.lane_id
        # The frame the author addressed the lane in, which is the frame its
        # rules' s and t are in: a lanelet's own, or the OpenDRIVE road's.
        self._lanelet_id = (
            position.lanelet_id if isinstance(position, Lanelet2Pose) else None
        )
        # The lanelets the entity may be on, any one of them: the one named.
        lanelet_ids: list[int] = []
        if isinstance(position, Lanelet2Pose):
            lanelet_ids.append(position.lanelet_id)
        self._lanelet_ids = lanelet_ids
        rule_list: list[ScalarComparisonRule] = []
        if rules:
            rule_list = rules
        self._rules = rule_list

        for rule in self._rules:
            if rule.field not in _VALID_FIELDS:
                raise ValueError(
                    f"ScalarComparisonRule field must be 's' or 't', got '{rule.field}'"
                )
        self._reference_point = "origin"
        self._use_reference_point(reference_point)

    @classmethod
    def anywhere_on_road(
        cls,
        entity_name: Union[EntityRole, str],
        road_id: str,
        rules: Optional[list[ScalarComparisonRule]] = None,
        *,
        reference_point: str = "origin",
        label: str,
    ) -> "EntityLanePositionCondition":
        """Build a condition satisfied on any lane of *road_id*.

        A road is rarely a place a scenario means -- it carries several lanes,
        going both ways -- so reach for this only where the lane genuinely does
        not matter.  Stopping short of a stop line is the case that motivated
        it: the stop is at an ``s`` along the road, and which lane the vehicle
        waits in is not being asserted.

        It exists as its own constructor rather than as a lane the caller
        leaves out, so that "I could not work out the lane" -- the mistake this
        class is built to prevent -- cannot be spelled the same way as "the
        lane does not matter here".

        Args:
            entity_name: The ``role_name`` attribute of the actor to track.
            road_id: The OpenDRIVE road the entity must be on.
            rules: Optional comparison rules on ``s`` and/or ``t``.
            reference_point: Which point of the entity is matched, as for
                the constructor.
            label: Human-readable name for the condition.
        """
        # An address always names a lane, so one is supplied and then dropped:
        # the road is what this condition matches on.  Going through __init__
        # rather than around it keeps one construction path.
        # Not ``cls``: a subclass's constructor need not take these arguments.
        condition = EntityLanePositionCondition(
            entity_name,
            OpenDrivePose(road_id=road_id, lane_id=0, s=0.0),
            rules,
            reference_point=reference_point,
            label=label,
        )
        condition._match_any_lane()
        return condition

    def _match_any_lane(self) -> None:
        """Match on the road alone, whichever of its lanes the entity is in."""
        self._lane_id = None

    def _use_reference_point(self, reference_point: str) -> None:
        """Match *reference_point* of the entity (:data:`REFERENCE_POINTS`)."""
        refuse_unknown_reference_point(reference_point)
        self._reference_point = reference_point

    def _point_judged(self) -> str:
        """The point the messages say was judged, as a prefix of the entity.

        Nothing for the origin, so its messages read as they always have;
        ``"front bumper of "`` for the front bumper.
        """
        if self._reference_point == "origin":
            return ""
        return self._reference_point.replace("_", " ") + " of "

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "frame": "lanelet2" if self._lanelet_id is not None else "opendrive",
                "lanelet_id": self._lanelet_id,
                "road_id": self._road_id,
                "lane_id": self._lane_id,
                "rules": [r.to_dict() for r in self._rules],
                "reference_point": self._reference_point,
            }
        )
        return details

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result if the named entity is on the specified road and lane.

        The entity is guaranteed to exist by the
        :class:`EntityExistenceCondition` guard.

        Args:
            world: The CARLA world instance.
            elapsed: Elapsed time in seconds since the scenario started.

        Returns:
            :class:`ScenarioResult` with ``passed=True`` if the entity is on the
            specified road and lane and all rules are satisfied, ``None`` otherwise.
        """
        assert self._entity_name is not None
        entity = find_actor_by_role_name(world, self._entity_name)
        if entity is None:
            return None

        loc = entity.get_location()
        x = float(loc.x)
        y = float(loc.y)
        if self._reference_point == "front_bumper":
            # Forward is (cos yaw, sin yaw) in CARLA's frame, as
            # Transform.get_forward_vector() gives it, less the pitch.
            front = bumpers_of(entity).front
            yaw = math.radians(float(entity.get_transform().rotation.yaw))
            x += front * math.cos(yaw)
            y += front * math.sin(yaw)
        carla_pose = CarlaWorldPose(x=x, y=y, z=loc.z)

        if self._lanelet_id is not None:
            return self._check_on_lanelet(carla_pose, elapsed)

        # to_opendrive() snaps to the nearest driving lane at any distance, so
        # being off every driving lane has to be asked first (#2528).
        if not _on_a_driving_lane(carla_pose):
            logger.debug(
                "EntityLanePositionCondition: '%s' is on no driving lane "
                "at (%.1f, %.1f, %.1f) t=%.2fs",
                self._entity_name,
                x,
                y,
                loc.z,
                elapsed,
            )
            return None

        # Always use to_opendrive() first — it finds the nearest road and
        # therefore acts as the authoritative "is the entity on this road?" check.
        od_pose = to_opendrive(carla_pose)

        if od_pose.road_id != self._road_id:
            logger.debug(
                "EntityLanePositionCondition: '%s' on road='%s' lane=%d "
                "(want road='%s') at (%.1f, %.1f, %.1f) t=%.2fs",
                self._entity_name,
                od_pose.road_id,
                od_pose.lane_id,
                self._road_id,
                x,
                y,
                loc.z,
                elapsed,
            )
            return None

        if self._lane_id is not None and od_pose.lane_id != self._lane_id:
            logger.debug(
                "EntityLanePositionCondition: '%s' on road='%s' lane=%d "
                "(want lane=%d) at t=%.2fs",
                self._entity_name,
                od_pose.road_id,
                od_pose.lane_id,
                self._lane_id,
                elapsed,
            )
            return None

        # Without a lane to pin it -- anywhere_on_road() -- and with rules to
        # satisfy, use project_onto_road() for accurate s/t on the specific road
        # (to_opendrive() may pick a slightly different nearest point when roads
        # are close together).
        if self._lane_id is None and self._rules:
            od_pose = project_onto_road(carla_pose, self._road_id)

        # Evaluate s/t comparison rules.
        field_values = {"s": od_pose.s, "t": od_pose.t}
        for rule in self._rules:
            actual = field_values[rule.field]
            if not rule.satisfied(actual):
                logger.debug(
                    "EntityLanePositionCondition: '%s' rule %s %s %.3f "
                    "not satisfied (actual %.3f) at t=%.2fs",
                    self._entity_name,
                    rule.field,
                    rule.rule.name,
                    rule.value,
                    actual,
                    elapsed,
                )
                return None

        lane_desc = "(any lane)" if self._lane_id is None else f"lane {self._lane_id}"
        msg = (
            f"{self._point_judged()}Entity '{self._entity_name}'"
            f" is on road '{self._road_id}'"
            f" {lane_desc} (s={od_pose.s:.2f}, t={od_pose.t:.2f}) at {elapsed:.2f}s"
        )
        logger.info(
            "EntityLanePositionCondition: MATCHED — %s'%s' on road='%s' %s"
            " (s=%.2f, t=%.2f)",
            self._point_judged(),
            self._entity_name,
            self._road_id,
            lane_desc,
            od_pose.s,
            od_pose.t,
        )

        return ScenarioResult(
            passed=True,
            message=msg,
            elapsed_seconds=elapsed,
        )

    def _check_on_lanelet(
        self, carla_pose: CarlaWorldPose, elapsed: float
    ) -> Optional[ScenarioResult]:
        """The Lanelet2 half of :meth:`_check`: on one of the lanelets, in its frame.

        The first of ``_lanelet_ids`` the entity is on and whose rules hold
        decides; with none of them, the condition never holds.
        """
        for lanelet_id in self._lanelet_ids:
            result = self._check_on_one_lanelet(carla_pose, lanelet_id, elapsed)
            if result is not None:
                return result
        return None

    def _check_on_one_lanelet(
        self, carla_pose: CarlaWorldPose, lanelet_id: int, elapsed: float
    ) -> Optional[ScenarioResult]:
        """On *lanelet_id*, with the rules holding in its frame."""
        if not on_lanelet(carla_pose, lanelet_id):
            logger.debug(
                "EntityLanePositionCondition: '%s' not on lanelet %d at "
                "(%.1f, %.1f, %.1f) t=%.2fs",
                self._entity_name,
                lanelet_id,
                carla_pose.x,
                carla_pose.y,
                carla_pose.z,
                elapsed,
            )
            return None

        ll2_pose = project_onto_lanelet(carla_pose, lanelet_id)
        field_values = {"s": ll2_pose.s, "t": ll2_pose.t}
        for rule in self._rules:
            actual = field_values[rule.field]
            if not rule.satisfied(actual):
                logger.debug(
                    "EntityLanePositionCondition: '%s' rule %s %s %.3f "
                    "not satisfied on lanelet %d (actual %.3f) at t=%.2fs",
                    self._entity_name,
                    rule.field,
                    rule.rule.name,
                    rule.value,
                    lanelet_id,
                    actual,
                    elapsed,
                )
                return None

        msg = (
            f"{self._point_judged()}Entity '{self._entity_name}'"
            f" is on lanelet {lanelet_id}"
            f" (s={ll2_pose.s:.2f}, t={ll2_pose.t:.2f}) at {elapsed:.2f}s"
        )
        logger.info(
            "EntityLanePositionCondition: MATCHED — %s'%s' on lanelet %d"
            " (s=%.2f, t=%.2f)",
            self._point_judged(),
            self._entity_name,
            lanelet_id,
            ll2_pose.s,
            ll2_pose.t,
        )
        return ScenarioResult(passed=True, message=msg, elapsed_seconds=elapsed)


#: The lanes :class:`EntityLaneOfCondition` can mean, relative to a position's.
LANE_RELATIONS: tuple[str, ...] = ("same", "left", "right", "any")


def _on_a_driving_lane(pose: CarlaWorldPose) -> bool:
    """Whether *pose* is on one of the run's OpenDRIVE driving lanes.

    Asked as the ``offroad`` metric asks it, of the map the OpenDRIVE
    conversion reads (:attr:`MapManager.carla_map`):
    ``get_waypoint(project_to_road=False, lane_type=Driving)``, and, where
    that finds no lane in the narrow band it misses inside a lane next to the
    lane beside it, the lane the point projects to or one beside it when the
    point is within its half width and 0.1 m
    (:func:`~autoware_carla_scenario.metrics._driving_lane_at`, #1997).  A
    point on a sidewalk, a shoulder or off the road is on none.

    ``True`` when there is no CARLA map to ask: the brute-force conversion
    then used cannot tell, and the condition matches as it always did.
    """
    held = MapManager.get_instance().carla_map
    if held is None:
        return True
    import typesafe_carla.carla as carla  # noqa: PLC0415

    carla_map: carla.Map = held
    found = _driving_lane_at(
        carla_map, (pose.x, pose.y), pose.z, int(carla.LaneType.Driving)
    )
    return found is not None


def beside_lane_id(lane_id: int, side: str, traffic_rule: str = "RHT") -> int:
    """The OpenDRIVE lane on *side* (``"left"`` / ``"right"``) of *lane_id*.

    The lane a lane change *side* from *lane_id* ends on, left and right as
    seen by a vehicle driving the lane.  OpenDRIVE numbers lanes increasing to
    the left of the road's reference line, looking along it (``s``
    increasing), and *traffic_rule* -- the road's ``rule``
    (:func:`~autoware_carla_scenario.coordinate.road_traffic_rule`), ``"RHT"``
    or ``"LHT"`` -- says which lanes drive along it: the negative ones in
    right-hand traffic, the positive ones in left-hand traffic.  A lane driven
    along the reference line has ``id + 1`` on its left; one driven against
    it, ``id - 1``.  The centre lane, ``0``, is no lane to drive on and is
    stepped over: left of ``-1`` in right-hand traffic is ``1``, across the
    centre line.

    The sign of *lane_id* alone does not decide it: on a left-hand-traffic
    road it means the opposite of what it does on a right-hand one.

    Raises:
        ValueError: If *side* is not ``"left"`` or ``"right"``, or
            *traffic_rule* not ``"RHT"`` or ``"LHT"``, or *lane_id* is
            ``0``.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    traffic_side = TrafficSide.from_opendrive_rule(traffic_rule)
    if lane_id == 0:
        raise ValueError("lane 0 is the centre lane, which has no side to change to")
    # The lanes driven along the reference line are those on its kerb side:
    # the right (negative ids) in right-hand traffic, the left in left-hand.
    kerb = SideByTraffic.KERB.resolve(traffic_side)
    along_reference_line = (lane_id < 0) == (kerb == "right")
    # Towards higher ids is left looking along the reference line.
    step = 1 if (side == "left") == along_reference_line else -1
    beside = lane_id + step
    return beside + step if beside == 0 else beside


def _road_has_lane(road_id: str, lane_id: int) -> bool:
    """Whether OpenDRIVE road *road_id* has a lane *lane_id* in any section.

    Raises:
        KeyError: If the loaded road network has no road *road_id*.
        RuntimeError: If :class:`MapManager` is not initialized.
    """
    road = MapManager.get_instance().road_network.roads[road_id]
    for section in road.lane_sections:
        for lane in section.left_lanes:
            if lane.id == lane_id:
                return True
        for lane in section.right_lanes:
            if lane.id == lane_id:
                return True
    return False


class EntityLaneOfCondition(EntityLanePositionCondition):
    """The entity is on the lane of a position, beside it, or on its road.

    Where :class:`EntityLanePositionCondition` takes the lane it names, this
    one takes a *position* -- a spawn, the start of a junction lanelet -- and a
    relation to that position's lane:

    * ``same``: the OpenDRIVE lane under the position, anywhere along its road.
      Wider than the lanelet the position is on, which ends where the lanelet
      does.
    * ``left`` / ``right``: the lane beside it, where a lane change from the
      position ends.  For a :class:`Lanelet2Pose` it is read in the Lanelet2
      frame (:func:`~autoware_carla_scenario.coordinate.lane_change_target_lanelets`):
      the lanelet beside the position's -- the routing graph's ``left`` /
      ``right``, else its ``adjacentLeft`` / ``adjacentRight`` -- and the
      lanelets ahead of it before the next junction (and those of its lane
      before it that lie beside the position, where it starts after the
      position), less any the position's own lane reaches too; the entity is
      on any one of them.  With no lane beside, the condition never holds: a
      scenario asserting that a change is *refused* may name a side with no
      lane.  For an
      :class:`OpenDrivePose` or a :class:`CarlaWorldPose` it is the OpenDRIVE
      lane beside the one under the position, on the same road
      (:func:`beside_lane_id`, by the road's traffic rule).  An OpenDRIVE map
      may build a carriageway as one road per lane, with the lane beside on
      another road, which is why a lanelet is not resolved that way (#1085);
      where the road has no lane there, the condition could never hold, and
      it is refused at construction -- name the position as a
      :class:`Lanelet2Pose` instead (#2639).
    * ``any``: any lane of the road under the position
      (:meth:`EntityLanePositionCondition.anywhere_on_road`).

    Args:
        entity_name: The ``role_name`` attribute of the actor to track.
        position: The reference position.  Only the lane under it is used.
        lane: One of :data:`LANE_RELATIONS`.
        label: Human-readable name for the condition.

    Raises:
        ValueError: If *lane* is not one of :data:`LANE_RELATIONS`, or is
            ``"left"`` / ``"right"`` of an :class:`OpenDrivePose` or a
            :class:`CarlaWorldPose` whose road has no lane on that side.
    """

    # Declared for the static check (docs/typecheck.md).
    _relation: str
    _beside_lanelets: bool

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        position: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose],
        lane: str = "same",
        *,
        label: str,
    ) -> None:
        if lane not in LANE_RELATIONS:
            raise ValueError(f"lane must be one of {LANE_RELATIONS}, got {lane!r}")
        beside_lanelets = False
        if isinstance(position, Lanelet2Pose) and lane in ("left", "right"):
            beside_lanelets = True
            reference: Lanelet2Pose = position
            targets = lane_change_target_lanelets(
                reference.lanelet_id, lane, s=reference.s
            )
            # Named by the first target, beside the position, so the road and
            # lane the details report are where the change ends; with no
            # target, by the position itself, and matching on no lanelet.
            named = reference
            if targets:
                along = min(reference.s, lanelet_length(targets[0]))
                named = Lanelet2Pose(lanelet_id=targets[0], s=along)
            super().__init__(entity_name, named, label=label)
            self._lanelet_ids = targets
        else:
            address = to_opendrive(position)
            if lane in ("left", "right"):
                beside = beside_lane_id(
                    address.lane_id, lane, road_traffic_rule(address.road_id)
                )
                if not _road_has_lane(address.road_id, beside):
                    raise ValueError(
                        f"road {address.road_id} has no lane {lane} of lane"
                        f" {address.lane_id} (lane {beside} does not exist), so"
                        " the condition could never hold; the lane beside may"
                        " be on another road -- give the position as a"
                        " Lanelet2Pose to resolve it in the Lanelet2 frame"
                    )
                address = replace(address, lane_id=beside)
            super().__init__(entity_name, address, label=label)
        self._relation = lane
        self._beside_lanelets = beside_lanelets
        if lane == "any":
            self._match_any_lane()

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details["relation"] = self._relation
        if self._beside_lanelets:
            # Every lanelet the entity may be on; the first, if any, is the
            # one the road and lane are read off.
            details["lanelet_ids"] = list(self._lanelet_ids)
            if not self._lanelet_ids:
                details.update({"lanelet_id": None, "road_id": None, "lane_id": None})
        return details
