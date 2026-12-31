"""Pass condition that holds while a place on the map is clear of road users."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union

from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ..trajectory.model import (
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
from ..trajectory.gap import POINT_BOX, Box
from .base import BaseCondition, ScenarioResult
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["PlaceClearCondition"]


#: Where a condition's place can be: a map pose, or any position a trajectory
#: vertex takes.
PlacePosition = Union[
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
]


class Spot(NamedTuple):
    """Where a place is in CARLA's world: its heading in degrees, and the
    height of the road there, where known (#1588)."""

    x: float
    y: float
    z: Optional[float]
    yaw: float


class PlacedSpot:
    """A condition's place, found in CARLA's world: once a run, or on every
    call for one written against an entity (:func:`placed_against_entity`).

    Args:
        position: The place.
        label: The condition's label, for what is said of it in the log.
        box: What is looked at there, for a route pose written by its
            ``gap`` to an entity's box (:mod:`~..trajectory.gap`): a point
            by default.
    """

    # Declared for the static check (docs/typecheck.md).
    # The position, held as a vertex.
    _at: TrajectoryVertex
    _label: str
    _spot: Optional[Spot]
    _follows: bool
    _unplaced: bool
    _said_unplaced: bool
    _box: Box

    def __init__(
        self, position: PlacePosition, label: str, box: Box = POINT_BOX
    ) -> None:
        self._at = TrajectoryVertex(position)
        self._label = label
        self._box = box
        self._follows = placed_against_entity(position)
        self.reset()

    def reset(self) -> None:
        """Place it afresh next time it is asked for: a route pose is placed
        on the run's route, which may be another."""
        self._spot = None
        self._unplaced = False
        self._said_unplaced = False

    def details(self) -> dict[str, Any]:
        """The place as written, and where it was last found."""
        details: dict[str, Any] = {}
        position = self._at.position
        if isinstance(position, Lanelet2Pose):
            lane: Lanelet2Pose = position
            details["lanelet_id"] = int(lane.lanelet_id)
            details["s"] = float(lane.s)
            details["t"] = float(lane.t)
        else:
            details["position"] = type(position).__name__
        spot = self._spot
        if spot is not None:
            details["x"], details["y"] = spot.x, spot.y
        return details

    def locate(self, world: "carla.World") -> Optional[Spot]:
        """Where the place is now; ``None`` while the entity it is written
        against is not in the scene, or where it cannot be placed (said
        once; a fixed place is not tried again)."""
        if self._spot is None or self._follows:
            if self._unplaced:
                return None
            self._spot = self._placed(world)
        return self._spot

    def _placed(self, world: "carla.World") -> Optional[Spot]:
        """:meth:`locate`, worked out afresh."""
        from ..trajectory.resolve import (  # noqa: PLC0415
            heading_without_yaw,
            resolve_along_lane,
            resolve_position,
        )
        from ..trajectory.gap import settle_gap_in_run  # noqa: PLC0415
        from .entity_existence import ReferenceAbsentError, ReferencePoses  # noqa: PLC0415

        reference = ReferencePoses(world, present_only=True)
        position = self._at.position
        try:
            position = settle_gap_in_run(position, reference.pose, self._box, world)
            if self._follows:
                # Without a heading of its own, along the lane it is placed
                # on: no lane is looked up for it afterwards (lane_place).
                x0, y0, z0, yaw0 = resolve_along_lane(position, reference.pose)
            else:
                x0, y0, z0, yaw0 = resolve_position(position, reference.pose)
        except ReferenceAbsentError:
            # Waited for, quietly: the place is nowhere until it is there.
            return None
        except ValueError as exc:
            # A fixed place will not resolve on a later tick; one that moves
            # with an entity may, so it is tried again, said once.
            if not self._follows:
                self._unplaced = True
            if not self._said_unplaced:
                self._said_unplaced = True
                logger.warning("%s: no place to look at: %s", self._label, exc)
            return None
        yaw_deg = 0.0
        if yaw0 is not None:
            yaw_deg = float(yaw0)
        else:
            # No heading of its own (a route pose without a yaw): the way a
            # spawn there faces it (heading_without_yaw) -- along the lane it
            # is on, else along the route (a roadside place) or across the
            # crosswalk, not East (#4134).
            unstated = heading_without_yaw(position, reference.pose)
            if unstated is not None:
                yaw_deg = float(unstated)
        # On the level of road it is on: one on a bridge over it, or under
        # one, does not stand on it (#1588).
        height = None
        if z0 is not None:
            height = float(z0)
        return Spot(x0, y0, height, yaw_deg)


class PlaceClearCondition(BaseCondition):
    """Pass condition that holds while no vehicle's or walker's bounding box
    comes within *margin* of a rectangle *length* by *width* at *position*.

    The rectangle faces along the lane at a Lanelet2 *position*, turned by
    its ``heading``; any other position faces the way it resolves to (a
    route pose is placed on the scenario's route when the place is first
    looked at).  A place written against an entity -- a
    :class:`~..trajectory.model.RelativeLanePose`, against its
    ``entity_ref``; a route pose without an anchor, against the ego -- moves
    with it, so it is placed afresh on every tick, facing along the lane it
    is placed on where it states no ``yaw``; while that entity is not in
    the scene (not spawned yet, gone, or parked under the map) the place is
    nowhere and the condition does not hold.  Any other place without a
    ``yaw`` faces the way a spawn there faces it: along the lane it is on,
    else along the route (a roadside place) or across the crosswalk (a
    crosswalk place), not East.  An actor parked under the map
    (spawned out of sight) does not count; one put on the place this very
    tick, which the world's snapshot does not show yet, does.  Typically an
    entity's appearance spot, so that it is not brought in on top of another
    road user.  While the world cannot be read (a simulator time-out, say)
    the place is not known to be clear, so the condition does not hold
    (said once, as a warning).  Other road users'
    outlines are their bounding boxes where they stand, ahead of a car's
    origin; the rectangle itself is centred on *position*, no actor's box
    being known to it (a vehicle spawned on *position* puts its origin there,
    its body a metre or so further on).  A route pose written by its
    ``gap`` to an entity's box (:mod:`~..trajectory.gap`) is settled for
    the rectangle: the gap is to its near end.

    Args:
        position: The place's centre: a Lanelet2 pose, or any position a
            trajectory vertex takes (a route pose, or a pose relative to an
            entity, say).
        length: Its length (m), along its heading.
        width: Its width (m).
        margin: How near (m) another's outline may come.
    """

    # Declared for the static check (docs/typecheck.md).
    _place: PlacedSpot
    _length: float
    _width: float
    _margin: float
    _said_blocker: int
    _said_unreadable: bool

    def __init__(
        self,
        position: PlacePosition,
        length: float,
        width: float,
        margin: float = 0.3,
        *,
        label: str,
    ) -> None:
        super().__init__(label=label)
        if isinstance(length, bool) or not is_finite(length) or length <= 0.0:
            raise ValueError("length must be positive and finite")
        if isinstance(width, bool) or not is_finite(width) or width <= 0.0:
            raise ValueError("width must be positive and finite")
        if isinstance(margin, bool) or not is_finite(margin) or margin < 0.0:
            raise ValueError("margin must be non-negative and finite")
        self._place = PlacedSpot(
            position, label, Box(float(length) / 2.0, float(width) / 2.0)
        )
        self._length = float(length)
        self._width = float(width)
        self._margin = float(margin)
        self._said_blocker = -1
        self._said_unreadable = False

    def reset(self) -> None:
        """Place it afresh next time it is looked at (:meth:`BaseCondition.reset`):
        a route pose is placed on the run's route, which may be another."""
        super().reset()
        self._place.reset()
        self._said_blocker = -1
        self._said_unreadable = False

    def get_details(self) -> dict[str, Any]:
        details: dict[str, Any] = {
            "length": self._length,
            "width": self._width,
            "margin": self._margin,
        }
        details.update(self._place.details())
        return details

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result while the place is clear.

        Args:
            world: The CARLA world instance.
            elapsed: Simulated seconds since the run began.

        Returns:
            ScenarioResult with passed=True while nothing stands there,
            ``None`` while something does (its actor said once), while the
            world cannot be read (said once), or while the place is nowhere.
        """
        spot = self._place.locate(world)
        if spot is None:
            return None
        x, y, z, yaw = spot
        blocker = _occupant(
            world,
            x,
            y,
            yaw,
            self._length / 2.0,
            self._width / 2.0,
            self._margin,
            z,
        )
        if blocker == _UNREADABLE:
            if not self._said_unreadable:
                self._said_unreadable = True
                logger.warning(
                    "%s: the world could not be read at %.2fs; the place (%.1f, %.1f)"
                    " is not taken as clear",
                    self.label,
                    elapsed,
                    x,
                    y,
                )
            return None
        # Read again: a later outage is said too.
        self._said_unreadable = False
        if blocker >= 0:
            if blocker != self._said_blocker:
                self._said_blocker = blocker
                logger.info(
                    "%s: actor %d stands on the place (%.1f, %.1f) at %.2fs",
                    self.label,
                    blocker,
                    x,
                    y,
                    elapsed,
                )
            return None
        self._said_blocker = -1
        return ScenarioResult(
            passed=True,
            message=f"The place ({x:.1f}, {y:.1f}) is clear at {elapsed:.2f}s",
            elapsed_seconds=elapsed,
        )


# What _occupant() returns when the world cannot be read.
_UNREADABLE = -2


def _occupant(
    world: "carla.World",
    x: float,
    y: float,
    yaw: float,
    half_length: float,
    half_width: float,
    margin: float,
    z: Optional[float],
) -> int:
    """The id of a road user whose outline comes within *margin* of the
    rectangle at CARLA ``(x, y)`` facing *yaw*, on the level of road at
    height *z* (``None``: on any), ``-1`` where there is none, or
    ``_UNREADABLE`` where the world cannot be read: a simulator time-out is
    not a clear place."""
    from ..utils.clearance import overlaps  # noqa: PLC0415

    try:
        found = overlaps(world, -1, x, y, yaw, half_length, half_width, margin, z=z)
    except (AttributeError, RuntimeError):
        return _UNREADABLE
    return -1 if found is None else int(found)
