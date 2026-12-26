"""Conditions on whether an entity sees another, or a place: blind spots.

What hides is in two layers (:class:`SightLayer`), taken together or one at a
time: every other road user's and prop's bounding box where it stands now, and
the map's static background.
"""

from __future__ import annotations

import logging
import math
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union

from ...coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ...entity_role import EntityRole
from ...enum_settings import enum_setting
from ...number_settings import finite_number_setting
from ...trajectory.model import (
    MapPose,
    RelativeLanePose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
)
from ...utils.clearance import HIDDEN_BELOW_M
from ...utils.sight_box import Point3, SightBox
from ..base import ScenarioResult, find_actor_by_role_name
from ..entity_existence import find_present_actor_by_role_name
from ..place_clear import PlaceClearCondition
from .base import CompositionCondition

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ...driver.actor_visibility import StaticBackground

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_EYE_HEIGHT_M",
    "EntitySightCondition",
    "PlaceSightCondition",
    "SightLayer",
    "SightState",
]

#: How far above the bottom of its bounding box an entity looks from (m), as
#: :data:`~autoware_carla_scenario.route.sight.EYE_HEIGHT_M` for a route
#: search's sight distances: a car driver's eye.
DEFAULT_EYE_HEIGHT_M = 1.2

#: What can hide something: the road users and the props.
_OCCLUDERS = ("vehicle.*", "walker.*", "static.prop.*")

#: What the static background is called among what hides something.
_BACKGROUND = "the static background"


class SightState(Enum):
    """What a sight condition waits for.

    Attributes:
        HIDDEN: Nothing of the target is seen: it is in a blind spot.
        VISIBLE: Some of it is seen.
    """

    HIDDEN = auto()
    VISIBLE = auto()


class SightLayer(Enum):
    """What a sight condition lets hide its target.

    Attributes:
        ALL: Both layers, each sight line cut by either.
        DYNAMIC: The bounding boxes of the road users and props in the scene
            (the actors, whether they move or stand still) alone, as if the
            map had no buildings.
        STATIC: The map's static background alone, as if the road were
            empty: the point cloud map of a content pack's Autoware map.
    """

    ALL = auto()
    DYNAMIC = auto()
    STATIC = auto()


class _Sight(NamedTuple):
    """How a target is seen: whether at all, and what cuts sight lines to
    it (names, in the order met)."""

    visible: bool
    hidden_by: tuple[str, ...]


class _SightCondition(CompositionCondition):
    """What the two sight conditions share: an observer, and what hides."""

    # Declared for the static check (docs/typecheck.md).
    _state: SightState
    _eye_height: float
    _layer: SightLayer
    _background: Optional["StaticBackground"]
    _background_read: bool
    _hidden_by: tuple[str, ...]

    def __init__(
        self,
        observer: Union[EntityRole, str],
        state: SightState,
        eye_height: float,
        layer: SightLayer,
        *,
        label: str,
    ) -> None:
        super().__init__(entity_name=observer, label=label)
        self._state = enum_setting("state", SightState, state)
        self._eye_height = finite_number_setting("eye_height", eye_height)
        if self._eye_height < 0.0:
            raise ValueError(f"eye_height must not be negative, got {eye_height}")
        self._layer = enum_setting("layer", SightLayer, layer)
        self._background = None
        self._background_read = False
        self._hidden_by = ()

    def reset(self) -> None:
        """Forget the last run's map and what hid the target
        (:meth:`CompositionCondition.reset`)."""
        super().reset()
        self._background = None
        self._background_read = False
        self._hidden_by = ()

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "observer": str(self._entity_name),
                "state": self._state.name,
                "eye_height": self._eye_height,
                "layer": self._layer.name,
                "hidden_by": list(self._hidden_by),
            }
        )
        return details

    def _look(
        self,
        world: "carla.World",
        observer: "carla.Actor",
        target: SightBox,
        target_id: Optional[int] = None,
    ) -> _Sight:
        """How *observer* sees *target* now (the box of actor *target_id*,
        where it is one's).  Neither hides itself."""
        eye = SightBox.of_actor(observer).eye(self._eye_height)
        skipped = {int(observer.id), target_id}
        occluders: list[tuple[str, SightBox]] = []
        actors = world.get_actors()
        for pattern in () if self._layer is SightLayer.STATIC else _OCCLUDERS:
            for actor in actors.filter(pattern):
                if int(actor.id) in skipped:
                    continue
                if float(actor.get_location().z) < HIDDEN_BELOW_M:
                    continue
                name = str(actor.attributes.get("role_name", "")) or (
                    f"{actor.type_id} ({int(actor.id)})"
                )
                occluders.append((name, SightBox.of_actor(actor)))
        # In the order met; a dict keeps it.
        hidden_by: dict[str, None] = {}
        clear: list[Point3] = []
        for point in target.samples():
            for name, box in occluders:
                if box.cuts(eye, point):
                    hidden_by[name] = None
                    break
            else:
                clear.append(point)
        background = self._static_background() if clear else None
        if background is not None:
            # The background is in the local frame: CARLA's with y flipped.
            seen = background.visible(
                (eye[0], -eye[1], eye[2]), [(x, -y, z) for x, y, z in clear]
            )
            if not all(seen):
                hidden_by[_BACKGROUND] = None
            return _Sight(any(seen), tuple(hidden_by))
        return _Sight(bool(clear), tuple(hidden_by))

    def _static_background(self) -> Optional["StaticBackground"]:
        """The run's static background, read when it is first needed;
        ``None`` where the map has none or it is not asked for.

        Raises:
            ValueError: For :attr:`SightLayer.STATIC` on a map without one:
                nothing could ever hide.
        """
        if self._layer is SightLayer.DYNAMIC:
            return None
        if not self._background_read:
            from ...driver.renderer import static_background  # noqa: PLC0415

            self._background = static_background(self.label)
            self._background_read = True
        if self._background is None and self._layer is SightLayer.STATIC:
            raise ValueError(
                f"{self.label}: layer STATIC needs the point cloud map of a "
                "content pack's Autoware map (docs/logical_scenarios.md, Sight "
                "distances), which this run's map does not have"
            )
        return self._background

    def _outcome(
        self, sight: _Sight, what: str, elapsed: float
    ) -> Optional[ScenarioResult]:
        """A pass result when *what* is seen, or not, as waited for."""
        self._hidden_by = sight.hidden_by
        if sight.visible is not (self._state is SightState.VISIBLE):
            return None
        if sight.visible:
            message = f"'{self._entity_name}' sees {what} at {elapsed:.2f}s"
        else:
            message = (
                f"{what} is hidden from '{self._entity_name}' by "
                f"{', '.join(sight.hidden_by)} at {elapsed:.2f}s"
            )
        return ScenarioResult(passed=True, message=message, elapsed_seconds=elapsed)


class EntitySightCondition(_SightCondition):
    """Pass condition on whether *observer* sees *target*: with the default
    :attr:`SightState.HIDDEN`, that the target is in a blind spot.

    The observer looks all round from *eye_height* above the bottom of its
    bounding box, at its middle.  It sees the target when the straight line to
    any of 18 points of the target's box -- its centre, corners and side
    middles seen from above, at half its height and at its top -- is cut
    neither by another road user's or prop's bounding box (as it stands now,
    in three dimensions: one sees over a low car) nor by the map's static
    background, or by the one of the two *layer* names.  So a target half hidden is seen.  There is no range limit
    and no field of view: combine it with a distance condition for one.
    While either is not in the scene (absent, or parked under the map)
    neither state holds.

    Args:
        observer: ``role_name`` of the entity that looks.
        target: ``role_name`` of the entity looked for.
        state: Whether it is to be hidden or visible.
        eye_height: Where the observer looks from (m).
        layer: What hides: :attr:`SightLayer.ALL`, the road users and props
            alone (``DYNAMIC``) or the map's static background alone
            (``STATIC``).  On a map without a static background
            (docs/logical_scenarios.md, "Sight distances") ``ALL`` is the road
            users and props, said once in the log, and ``STATIC`` raises a
            ``ValueError`` when it is checked.
        label: Human-readable identifier for this condition.
    """

    # Declared for the static check (docs/typecheck.md).
    _target: str

    def __init__(
        self,
        observer: Union[EntityRole, str],
        target: Union[EntityRole, str],
        state: SightState = SightState.HIDDEN,
        eye_height: float = DEFAULT_EYE_HEIGHT_M,
        layer: SightLayer = SightLayer.ALL,
        *,
        label: str,
    ) -> None:
        super().__init__(observer, state, eye_height, layer, label=label)
        # Kept as its string, the one thing every use of it reads.
        self._target = str(target)

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details["target"] = self._target
        return details

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result while the target is seen, or not, as asked."""
        assert self._entity_name is not None  # noqa: S101
        observer = find_actor_by_role_name(world, self._entity_name)
        target = find_present_actor_by_role_name(world, self._target)
        if observer is None or target is None:
            return None
        sight = self._look(world, observer, SightBox.of_actor(target), int(target.id))
        return self._outcome(sight, f"'{self._target}'", elapsed)


class PlaceSightCondition(_SightCondition):
    """Pass condition on whether *observer* sees a place: whether a box of
    *length* by *width* by *height* standing at *position* would be seen, as
    :class:`EntitySightCondition` sees an entity's.

    For what is not in the scene yet: with the default
    :attr:`SightState.HIDDEN`, the trigger of a spawn that brings a pedestrian
    in only while the place is in the blind spot of a truck passing by.  The
    place is placed as :class:`~autoware_carla_scenario.conditions.PlaceClearCondition`
    places its own (one written against an entity moves with it), and one with
    no height of its own stands on the road there.  A road user standing on
    the place hides it: once the entity has been brought in, ask of the
    entity.

    Args:
        observer: ``role_name`` of the entity that looks.
        position: Where the box stands: a Lanelet2 pose, or any position a
            trajectory vertex takes.
        state: Whether it is to be hidden or visible.
        length: Its length (m), along its heading; a pedestrian's by default,
            as the two below.
        width: Its width (m).
        height: Its height (m).
        eye_height: As :class:`EntitySightCondition`'s.
        layer: As :class:`EntitySightCondition`'s.
        label: Human-readable identifier for this condition.
    """

    # Declared for the static check (docs/typecheck.md).
    _place: PlaceClearCondition
    _length: float
    _width: float
    _height: float

    def __init__(
        self,
        observer: Union[EntityRole, str],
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
        state: SightState = SightState.HIDDEN,
        length: float = 0.6,
        width: float = 0.6,
        height: float = 1.7,
        eye_height: float = DEFAULT_EYE_HEIGHT_M,
        layer: SightLayer = SightLayer.ALL,
        *,
        label: str,
    ) -> None:
        super().__init__(observer, state, eye_height, layer, label=label)
        if isinstance(height, bool) or not math.isfinite(height) or height <= 0.0:
            raise ValueError("height must be positive and finite")
        # Checks the length and the width, and finds the place.
        self._place = PlaceClearCondition(position, length, width, label=label)
        self._length = float(length)
        self._width = float(width)
        self._height = float(height)

    def reset(self) -> None:
        """Place it afresh in the next run (:meth:`PlaceClearCondition.reset`)."""
        super().reset()
        self._place.reset()

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        place = self._place.get_details()
        place.pop("margin")
        details.update(place)
        details["height"] = self._height
        return details

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result while the place is seen, or not, as asked."""
        assert self._entity_name is not None  # noqa: S101
        observer = find_actor_by_role_name(world, self._entity_name)
        if observer is None:
            return None
        spot = self._place.place(world)
        if spot is None:
            return None
        x, y, yaw = spot
        z = self._place.place_z
        if z is None:
            z = _road_z(world, x, y, float(observer.get_location().z))
        target = SightBox.standing(
            x, y, z, yaw, self._length, self._width, self._height
        )
        return self._outcome(
            self._look(world, observer, target),
            f"the place ({x:.1f}, {y:.1f})",
            elapsed,
        )


def _road_z(world: "carla.World", x: float, y: float, near: float) -> float:
    """The height of the road at CARLA ``(x, y)``, the one nearest *near*
    where roads are stacked; *near* itself where none can be read."""
    from ...coordinate.map_manager import run_carla_map  # noqa: PLC0415
    from ...trajectory.resolve import road_height  # noqa: PLC0415

    surface = road_height(run_carla_map(world))(x, y, near)
    return near if surface is None else float(surface)
