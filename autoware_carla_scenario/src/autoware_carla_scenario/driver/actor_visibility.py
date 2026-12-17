"""Which road users the ego's sensors see, for the ground truth a policy is sent.

:class:`~autoware_carla_scenario.driver.renderer.RendererDataBuilder` reports
the other road users within ``driver.actor_horizon_m`` of the ego.  With
``driver.actor_sensors`` set it reports only the ones at least one of those
sensors sees: a sensor mounted on the ego sees an actor when part of the
actor's footprint lies within its range and its horizontal field of view, and,
with ``driver.actor_occlusion``, when the straight line from the sensor to that
part crosses no other reported actor's footprint.

The check is planar, in the ground plane of the local frame: no height, no
vertical field of view, and nothing but the road users and props hides one
another -- not buildings, terrain or the ego's own body, of which neither CARLA's
actor list nor mini-carla has a geometry.  Each footprint is the actor's
bounding box seen from above, and an actor counts as seen when any of nine
points on it is: its centre, its four corners and the middles of its four
sides.  So a car half hidden behind a truck is still seen, as a detector would
see it, and one wholly behind is not.

This module holds no CARLA: it works on poses and sizes, so it is tested
without a world.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

from ..kinematics.angle import normalize_angle_rad
from ..number_settings import finite_number_setting, number_setting
from ..utils.polygon import Point, cross, oriented_box, point_segment_distance
from .geometry import Pose

__all__ = [
    "DEFAULT_ACTOR_SENSOR_LOGICAL_ID",
    "ActorFootprint",
    "ActorSensorConfig",
    "SensorView",
    "visible_actors",
]

#: The ``logical_id`` of an ``actor_sensors`` entry that names none.
DEFAULT_ACTOR_SENSOR_LOGICAL_ID: str = "actor_sensor"

#: Points shorter than this (m) from a sensor are at its mount: in every
#: direction, so in its field of view.
_AT_MOUNT_M: float = 1e-9


@dataclass(frozen=True)
class ActorSensorConfig:
    """One sensor on the ego whose view decides which road users a policy is told of.

    It renders nothing: it only limits ``renderer_data.actors``, and the
    live T4Scene's boxes (``driver.t4_scene``) alike.  The mount uses
    CARLA's convention relative to the ego vehicle's origin, as a camera's and
    a LiDAR's do (x forward, y right; yaw in degrees, positive turning right).
    """

    logical_id: str = DEFAULT_ACTOR_SENSOR_LOGICAL_ID
    """A name for the sensor, unique among ``driver.actor_sensors``."""

    position_x: float = 0.0
    """Mount, forward of the ego's origin (m)."""

    position_y: float = 0.0
    """Mount, right of the ego's origin (m)."""

    yaw: float = 0.0
    """Heading of the view's centre, from the ego's forward axis, in degrees;
    positive turns right (CARLA's convention).  180 looks backwards."""

    horizontal_fov_deg: float = 360.0
    """Width of the view in the ground plane, in degrees: more than 0, at most
    360 (all round, a roof LiDAR's)."""

    range_m: float = 100.0
    """How far the sensor sees, in metres: positive, or infinite."""

    def __post_init__(self) -> None:
        if not isinstance(self.logical_id, str) or not self.logical_id:
            raise ValueError(
                "actor sensor logical_id must be a non-empty string, "
                f"got {self.logical_id!r}"
            )
        for key in ("position_x", "position_y", "yaw"):
            object.__setattr__(
                self, key, finite_number_setting(key, getattr(self, key))
            )
        fov = finite_number_setting("horizontal_fov_deg", self.horizontal_fov_deg)
        if not 0.0 < fov <= 360.0:
            raise ValueError(
                f"horizontal_fov_deg must be more than 0 and at most 360, got {fov}"
            )
        object.__setattr__(self, "horizontal_fov_deg", fov)
        reach = number_setting("range_m", self.range_m)
        if not reach > 0.0:
            raise ValueError(f"range_m must be positive, got {reach}")
        object.__setattr__(self, "range_m", reach)

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, Any], key: Optional[str] = None
    ) -> "ActorSensorConfig":
        """Return a sensor built from a plain mapping (e.g. a Hydra node).

        A null setting is its default, as an absent one.

        Args:
            mapping: The sensor's settings.
            key: Where the entry sits (``driver.actor_sensors[0]``): an error
                is prefixed with it and the sensor's logical id.

        Raises:
            ValueError: If *mapping* holds a key this config does not define,
                or a setting out of its domain.
        """
        from ..utils.config import (  # noqa: PLC0415
            checked_options,
            entry_id,
            null_as_default,
        )

        try:
            return cls(**null_as_default(cls, checked_options(cls, mapping)))
        except ValueError as error:
            if key is None:
                raise
            raise ValueError(
                f"{key} ({entry_id(mapping, DEFAULT_ACTOR_SENSOR_LOGICAL_ID)!r}): "
                f"{error}"
            ) from error

    def view(self, ego: Pose) -> "SensorView":
        """Where this sensor is and looks, in the local frame, on an ego at *ego*.

        Args:
            ego: The ego vehicle's origin (its CARLA transform) in the local
                frame, where y points left: the mount's y and yaw flip into it.
        """
        mount = ego @ Pose.from_xyz_yaw(
            self.position_x, -self.position_y, 0.0, -math.radians(self.yaw)
        )
        return SensorView(
            x=float(mount.position[0]),
            y=float(mount.position[1]),
            heading=mount.yaw,
            half_fov=math.radians(self.horizontal_fov_deg) / 2.0,
            range_m=self.range_m,
        )


@dataclass(frozen=True)
class SensorView:
    """A sensor placed in the local frame: where it is and what it covers."""

    x: float
    y: float
    heading: float
    """Direction of the view's centre, radians, counter-clockwise from +x."""
    half_fov: float
    """Half the view's width, radians; pi or more is all round."""
    range_m: float

    def covers(self, point: Point) -> bool:
        """Whether *point* is within this sensor's range and field of view."""
        dx = point[0] - self.x
        dy = point[1] - self.y
        distance = math.hypot(dx, dy)
        if distance > self.range_m:
            return False
        if self.half_fov >= math.pi or distance < _AT_MOUNT_M:
            return True
        return (
            abs(normalize_angle_rad(math.atan2(dy, dx) - self.heading)) <= self.half_fov
        )


@dataclass(frozen=True)
class ActorFootprint:
    """An actor's bounding box seen from above, in the local frame."""

    x: float
    y: float
    yaw: float
    """Radians, counter-clockwise from +x."""
    length: float
    """Along the actor's own x."""
    width: float
    """Along the actor's own y."""

    def corners(self) -> List[Point]:
        """The four corners, counter-clockwise (the local frame is right-handed)."""
        return oriented_box(
            self.x, self.y, self.yaw, self.length / 2.0, self.width / 2.0
        )


def _samples(corners: Sequence[Point], centre: Point) -> List[Point]:
    """The points that count for seeing a box: centre, corners, side middles."""
    middles = [
        (
            (corners[i][0] + corners[i - 1][0]) / 2.0,
            (corners[i][1] + corners[i - 1][1]) / 2.0,
        )
        for i in range(4)
    ]
    return [centre, *corners, *middles]


def _segments_cross(p: Point, q: Point, a: Point, b: Point) -> bool:
    """Whether segment *pq* crosses segment *ab* at a point inside both.

    Strict, unlike :func:`~autoware_carla_scenario.utils.polygon.segments_cross`:
    a sight line grazing a corner is not blocked by it.
    """
    return (
        cross(a, b, p) * cross(a, b, q) < 0.0 and cross(p, q, a) * cross(p, q, b) < 0.0
    )


def _inside(point: Point, corners: Sequence[Point]) -> bool:
    """Whether *point* is strictly inside the convex, counter-clockwise *corners*.

    Strict, unlike :func:`~autoware_carla_scenario.utils.polygon.point_in_box`.
    """
    return all(cross(corners[i - 1], corners[i], point) > 0.0 for i in range(4))


@dataclass(frozen=True)
class _Occluder:
    """A footprint as a sight line meets it: its corners and bounding circle."""

    corners: List[Point]
    centre: Point
    radius: float

    def hides(self, start: Point, end: Point) -> bool:
        """Whether this footprint hides *end* from *start*."""
        # Most occluders are nowhere near the line: one distance rules them out.
        if point_segment_distance(self.centre, start, end) > self.radius:
            return False
        corners = self.corners
        if _inside(start, corners) or _inside(end, corners):
            return True
        if any(
            _segments_cross(start, end, corners[i - 1], corners[i]) for i in range(4)
        ):
            return True
        # A line through two opposite corners crosses no side strictly; its
        # middle is then inside.
        return _inside(((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0), corners)


def visible_actors(
    sensors: Sequence[SensorView],
    footprints: Sequence[ActorFootprint],
    *,
    occlusion: bool,
) -> List[bool]:
    """Which of *footprints* at least one of *sensors* sees, in their order.

    Args:
        sensors: The sensors, placed in the local frame.
        footprints: The candidate actors.  With *occlusion*, each hides the
            others; the ego is not among them, so it hides nothing.
        occlusion: Whether another actor between a sensor and a point hides
            the point.

    Returns:
        One flag per footprint.
    """
    occluders = [
        _Occluder(
            corners=footprint.corners(),
            centre=(footprint.x, footprint.y),
            radius=math.hypot(footprint.length, footprint.width) / 2.0,
        )
        for footprint in footprints
    ]

    def seen(index: int, sensor: SensorView, point: Point) -> bool:
        if not sensor.covers(point):
            return False
        if not occlusion:
            return True
        origin = (sensor.x, sensor.y)
        return not any(
            other.hides(origin, point)
            for other_index, other in enumerate(occluders)
            if other_index != index
        )

    return [
        any(
            seen(index, sensor, point)
            for point in _samples(occluder.corners, occluder.centre)
            for sensor in sensors
        )
        for index, occluder in enumerate(occluders)
    ]
