"""Snap a pose onto the actual CARLA road surface.

A pose converted to CARLA world coordinates (:func:`.transform.to_carla_world`)
carries its map's idea of the height, which need not be where the rendered
road surface is.  :func:`snap_to_carla_road` keeps the horizontal position the
pose names -- a :class:`Lanelet2Pose`'s from its own lanelet, an
:class:`OpenDrivePose`'s from its road's reference line, neither projected onto
the other map -- or, for a :class:`CarlaWorldPose`, moves it onto the nearest
road with the CARLA waypoint API; z comes from a ray cast down onto the ground
from the pose's own level of road (#1874).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Union, overload

import typesafe_carla.carla as carla

from ..number_settings import is_finite
from ..value_text import shown
from .poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose

logger = logging.getLogger(__name__)

#: Maximum distance (m) to the nearest spawn point before a warning is emitted.
_SPAWN_POINT_WARN_DISTANCE: float = 10.0

#: How far (m) a spawn point may be above or below a pose's own height and
#: still be taken for the same level of road (#1874).  The ray that finds the
#: ground starts above its estimate, so an estimate taken off a spawn point on
#: a deck over the pose lands it on the deck, and one off a road under the
#: pose lands it under the bridge; an overpass is 4.5 m or more over the road
#: below.  CARLA's own maps hold spawn points half a metre over the road, so
#: this leaves the Lanelet2 height some 2 m to be off by; it is
#: ``actions.background_traffic._OTHER_LEVEL_M`` (2 m) with that half metre.
_SAME_LEVEL_M: float = 2.5


@dataclass(frozen=True)
class GroundProjectionConfig:
    """Tunable parameters for the ground-projection z-refinement.

    The ray is cast downward from ``z_estimate + ray_distance_upper`` and
    searches a total of ``ray_distance_upper + ray_distance_lower`` metres,
    i.e. from ``z_estimate + upper`` to ``z_estimate - lower``.  Both must be
    finite and non-negative and their sum positive (:func:`check_ray_distances`):
    a ray of no length never hits, so it is refused with a ``ValueError``.

    The scenario runner builds this config from its
    ``entity.ground_projection_ray_distance_*`` values (5 m up, 10 m down as
    shipped).  The defaults here search less deeply below the estimate: they
    are used where no config is passed, such as the best-effort height lookups
    of trajectory runs and walker placement, which keep the estimate on a miss
    instead of dropping onto a surface further below (a road under a bridge
    whose deck has no ground mesh).
    """

    #: Search range (m) above the estimated z.
    ray_distance_upper: float = 5.0

    #: Search range (m) below the estimated z.
    ray_distance_lower: float = 5.0

    #: Minimum absolute z delta (m) to log an info message.
    z_log_threshold: float = 0.01

    def __post_init__(self) -> None:
        check_ray_distances(
            self.ray_distance_upper,
            self.ray_distance_lower,
            "ray_distance_upper",
            "ray_distance_lower",
        )


def check_ray_distances(
    upper: float, lower: float, upper_name: str, lower_name: str
) -> None:
    """Refuse a ground-projection ray that cannot hit, or whose range is nonsense.

    The ray starts *upper* metres above the z estimate and searches
    ``upper + lower`` metres down, so each must be finite and non-negative and
    the two together positive.  A ray of no length (or a negative or NaN one)
    misses every surface, and every pose keeps its estimate; a negative range
    on one side is refused too, as a search range below zero means nothing
    (#1416).

    Args:
        upper: The search range above the z estimate (m).
        lower: The search range below the z estimate (m).
        upper_name: What the message calls *upper*, such as the config key.
        lower_name: What the message calls *lower*.

    Raises:
        ValueError: naming the value refused.
    """
    # is_finite, not math.isfinite: an int too big for a float (10**400) is
    # refused as an infinity is, not with a bare OverflowError (#4576).
    if not is_finite(upper) or upper < 0.0:
        raise ValueError(
            f"{upper_name} must be non-negative and finite, got {shown(upper)}"
        )
    if not is_finite(lower) or lower < 0.0:
        raise ValueError(
            f"{lower_name} must be non-negative and finite, got {shown(lower)}"
        )
    if upper + lower <= 0.0:
        raise ValueError(
            f"{upper_name} + {lower_name} must be positive (the ray's length), "
            f"got {upper} + {lower}"
        )


@overload
def snap_to_carla_road(
    pose: Lanelet2Pose,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig = ...,
) -> CarlaWorldPose: ...


@overload
def snap_to_carla_road(
    pose: OpenDrivePose,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig = ...,
) -> CarlaWorldPose: ...


@overload
def snap_to_carla_road(
    pose: CarlaWorldPose,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig = ...,
) -> CarlaWorldPose: ...


def snap_to_carla_road(
    pose: Union[CarlaWorldPose, Lanelet2Pose, OpenDrivePose],
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig = GroundProjectionConfig(),
) -> CarlaWorldPose:
    """Snap a pose onto the CARLA drivable surface.

    When given a :class:`Lanelet2Pose`, x and y come from the lanelet the pose
    names -- ``s`` along its centreline, ``t`` across it -- and are **not**
    projected onto an OpenDRIVE road or moved to a CARLA lane centre.  Only the
    height is taken from CARLA.  Where the Lanelet2 and CARLA road geometries
    disagree the returned position follows the Lanelet2 map, which is the map
    the pose was written against and the one Autoware plans on; a caller that
    needs a position on the XODR network wants an :class:`OpenDrivePose`,
    below.

    When given an :class:`OpenDrivePose`, x, y and yaw come from the pose
    itself -- ``s`` along the road's reference line, ``t`` across it, and
    ``heading`` from the road's direction (:func:`.transform.to_carla_world`)
    -- and ``lane_id`` is context only, as :class:`OpenDrivePose` says.  The
    height comes from CARLA: ``carla.Map.get_waypoint_xodr(road_id, lane_id,
    s)`` names the road surface at ``s``, whose height starts the ray cast
    onto the ground, so no spawn-point z approximation is needed.

    When given a :class:`CarlaWorldPose`, the function uses the CARLA waypoint
    API to project x/y onto the nearest road.

    For Lanelet2 and CARLA-world inputs z is estimated on the pose's own level
    of road -- the Lanelet2 pose's height, or the waypoint's, which CARLA picks
    nearest the CARLA pose's height -- or from the CARLA spawn point nearest in
    plan within :data:`_SAME_LEVEL_M` of it (spawn-point elevations match the
    physics-engine ground plane), then refined by a ray cast onto the ground.
    A spawn point on a deck over the pose, or on a road under it, is never
    used: the ray would find that level instead (#1874).

    If the pose cannot be matched to any road, a warning is logged and the
    original pose (or its CARLA equivalent) is returned unchanged.

    Parameters
    ----------
    pose:
        A Lanelet2, OpenDRIVE, or CARLA world pose to snap.
    world:
        An active ``carla.World`` instance.
    ground_projection:
        Parameters for the ground-projection z-refinement.  Defaults to
        :class:`GroundProjectionConfig` with its default values.

    Returns
    -------
    CarlaWorldPose
        A new pose snapped to the road surface.
    """
    if isinstance(pose, Lanelet2Pose):
        return _snap_lanelet2_to_its_centreline(
            pose, world, ground_projection=ground_projection
        )
    if isinstance(pose, OpenDrivePose):
        return _snap_opendrive_via_waypoint_xodr(
            pose, world, ground_projection=ground_projection
        )
    return _snap_carla_via_waypoint(pose, world, ground_projection=ground_projection)


# ---------------------------------------------------------------------------
# Lanelet2Pose path – read the lanelet the pose names
# ---------------------------------------------------------------------------


def _snap_lanelet2_to_its_centreline(
    pose: Lanelet2Pose,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig,
) -> CarlaWorldPose:
    """Place a Lanelet2 pose where its own lanelet says, and put it on the ground.

    A :class:`Lanelet2Pose` is a Frenet pose on one named lanelet: ``s`` along
    that lanelet's centreline, ``t`` across it. Everything needed to turn it into
    a position is therefore in the lanelet, and the map Autoware plans on is the
    Lanelet2 one -- so the lanelet's own answer is not an approximation of the
    right answer, it *is* the right answer.

    This used to go round by OpenDRIVE: project the centreline point onto the
    road's reference line for ``(s, t)``, move ``t`` to the lane centre, convert
    back through the XODR geometry. The stated reason was to land on the surface
    CARLA trusts, but the only part of the pose CARLA is actually the authority
    on is its height, which is read off the ground below. The round trip bought
    nothing for x and y and cost a great deal:

    * ``t`` was laid off the pose's own heading rather than the line it was
      measured against, so a lanelet running against its road's reference line
      -- the common case on a left-hand-traffic map converted from Lanelet2 --
      came back reflected by 2t, up to 3.5 m;
    * the lane centre it corrected to followed a lane id that, for those same
      lanelets, named the lane on the other side of the reference line, moving a
      goal into the opposing lane;
    * the projection took the nearest vertex of the reference line over the
      whole road, so a road that passes near itself resolved ``s`` onto the
      wrong stretch;
    * and the heading had to be taken back off the lanelet anyway, for exactly
      the reason the position now is.

    None of those can arise from reading the lanelet directly.

    Height still comes from CARLA: a ray cast finds the ground, so a pose
    written on a map with its own idea of elevation still lands on the road.
    The ray starts from the pose's own level: the spawn point nearest in plan
    whose elevation (the one the physics engine uses) is within
    :data:`_SAME_LEVEL_M` of the lanelet's height, else that height itself.
    The spawn point nearest in plan regardless of height used to be taken,
    and where roads are stacked that one can be on the deck over the lanelet
    or the road under it, which the ray then found instead (#1874).
    """
    from .transform import to_carla_world  # noqa: PLC0415

    on_lanelet = to_carla_world(pose)

    snapped_z = _z_from_nearest_spawn_point(
        on_lanelet.x, on_lanelet.y, world, z_hint=on_lanelet.z
    )
    base_z = snapped_z if snapped_z is not None else on_lanelet.z
    refined_z = refine_z_with_ground_projection(
        on_lanelet.x,
        on_lanelet.y,
        base_z,
        world,
        ground_projection=ground_projection,
    )

    result = CarlaWorldPose(
        x=on_lanelet.x,
        y=on_lanelet.y,
        z=refined_z,
        roll=on_lanelet.roll,
        pitch=on_lanelet.pitch,
        yaw=on_lanelet.yaw,
    )

    logger.info(
        "snap (Lanelet2): lanelet %d s=%.2f t=%.2f -> CARLA (%.2f, %.2f, %.3f) yaw=%.1f",
        pose.lanelet_id,
        pose.s,
        pose.t,
        result.x,
        result.y,
        result.z,
        result.yaw,
    )
    return result


# ---------------------------------------------------------------------------
# OpenDrivePose path – snap via get_waypoint_xodr
# ---------------------------------------------------------------------------


def _snap_opendrive_via_waypoint_xodr(
    pose: OpenDrivePose,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig,
) -> CarlaWorldPose:
    """Place an OpenDRIVE pose at its own ``(s, t)`` and heading, at CARLA's height.

    x, y and yaw are the pose's own (:func:`.transform.to_carla_world`): ``t``
    and ``heading`` say where across the road the pose is and which way it
    faces, and ``lane_id`` is context only (:class:`OpenDrivePose`).  This
    used to take x, y and yaw from the waypoint ``get_waypoint_xodr(road_id,
    lane_id, s)`` returns -- the centre of lane ``lane_id``, facing along it --
    so ``t`` and ``heading`` were dropped (#2221).  The waypoint still gives
    the height: CARLA resolves the road surface at ``s`` against its own
    OpenDRIVE geometry, and the ray cast onto the ground starts from it.
    Where it returns ``None`` -- ``lane_id`` names no lane of the road at
    ``s`` -- the ray starts from the OpenDRIVE map's own height at the pose
    instead, so the pose is still put on the ground (#2545).
    """
    # Imported here rather than at the top, as elsewhere in this module.
    from .map_manager import run_carla_map  # noqa: PLC0415

    from .transform import to_carla_world  # noqa: PLC0415

    carla_map = run_carla_map(world)
    placed = to_carla_world(pose)

    waypoint = carla_map.get_waypoint_xodr(
        int(pose.road_id),
        pose.lane_id,
        pose.s,
    )
    if waypoint is None:
        # lane_id is context only, and may name no lane at s (#2545): the
        # pose is still placed, and still put on the ground, from the map's
        # own height there.
        logger.warning(
            "get_waypoint_xodr(road=%s, lane=%d, s=%.2f) returned None; "
            "casting the ground ray from the OpenDRIVE map's height instead",
            pose.road_id,
            pose.lane_id,
            pose.s,
        )
        z_estimate = placed.z
    else:
        z_estimate = waypoint.transform.location.z

    refined_z = refine_z_with_ground_projection(
        placed.x,
        placed.y,
        z_estimate,
        world,
        ground_projection=ground_projection,
    )

    result = CarlaWorldPose(
        x=placed.x,
        y=placed.y,
        z=refined_z,
        yaw=placed.yaw,
    )

    logger.info(
        "snap (OpenDRIVE): road='%s' lane=%d s=%.2f t=%.2f -> "
        "CARLA (%.2f, %.2f, %.3f) yaw=%.1f",
        pose.road_id,
        pose.lane_id,
        pose.s,
        pose.t,
        result.x,
        result.y,
        result.z,
        result.yaw,
    )

    return result


# ---------------------------------------------------------------------------
# CarlaWorldPose path – snap via waypoint API
# ---------------------------------------------------------------------------


def _snap_carla_via_waypoint(
    pose: CarlaWorldPose,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig,
) -> CarlaWorldPose:
    """Snap a CARLA world pose using the waypoint API.

    Uses ``get_waypoint()`` to project the pose onto the nearest road -- at
    its own height, as CARLA picks the road nearest in 3D, so a pose on a deck
    stays on the deck and one under it on the road below (#1874) -- and takes
    z from the waypoint's level of road (:func:`_z_from_nearest_spawn_point`,
    hinted with the waypoint's height).  The original yaw is preserved.
    """
    from .map_manager import run_carla_map  # noqa: PLC0415

    carla_map = run_carla_map(world)

    waypoint = carla_map.get_waypoint(
        carla.Location(x=pose.x, y=pose.y, z=pose.z),
    )
    if waypoint is None:
        logger.warning(
            "get_waypoint() returned None for (%.2f, %.2f); "
            "returning original pose unchanged",
            pose.x,
            pose.y,
        )
        return pose

    snapped_x = waypoint.transform.location.x
    snapped_y = waypoint.transform.location.y
    road_z = waypoint.transform.location.z

    snapped_z = _z_from_nearest_spawn_point(snapped_x, snapped_y, world, z_hint=road_z)
    base_z = snapped_z if snapped_z is not None else road_z
    refined_z = refine_z_with_ground_projection(
        snapped_x, snapped_y, base_z, world, ground_projection=ground_projection
    )

    result = CarlaWorldPose(
        x=snapped_x,
        y=snapped_y,
        z=refined_z,
        roll=pose.roll,
        pitch=pose.pitch,
        yaw=pose.yaw,
    )

    logger.debug(
        "snap (CARLA): (%.2f, %.2f, %.2f) -> (%.2f, %.2f, %.2f)",
        pose.x,
        pose.y,
        pose.z,
        result.x,
        result.y,
        result.z,
    )

    return result


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------


def _z_from_nearest_spawn_point(
    x: float, y: float, world: "carla.World", z_hint: float | None = None
) -> float | None:
    """Return z from the nearest CARLA spawn point, or ``None`` if unavailable.

    With *z_hint* (the height of the pose's own level of road) only spawn
    points within :data:`_SAME_LEVEL_M` of it are considered, so a spawn point
    on a deck over the pose or a road under it, however near in plan, is not
    taken (#1874); ``None`` when there is none.  Of those considered, the one
    nearest in plan is taken (:func:`_nearest_spawn_z`).
    """
    from .map_manager import run_carla_map  # noqa: PLC0415

    return _nearest_spawn_z(run_carla_map(world).get_spawn_points(), x, y, z_hint)


def _nearest_spawn_z(
    spawn_points: list[carla.Transform],
    x: float,
    y: float,
    z_hint: float | None = None,
) -> float | None:
    """The z of the spawn point nearest ``(x, y)`` in plan, on *z_hint*'s level.

    Without *z_hint* every spawn point is considered; with it, only those
    within :data:`_SAME_LEVEL_M` of it.  ``None`` when none is.  Emits a
    warning when the one taken is more than :data:`_SPAWN_POINT_WARN_DISTANCE`
    metres away.
    """
    best_dist2 = float("inf")
    best_z: float | None = None
    for sp in spawn_points:
        if z_hint is not None and abs(sp.location.z - z_hint) > _SAME_LEVEL_M:
            continue
        d2 = (sp.location.x - x) ** 2 + (sp.location.y - y) ** 2
        if d2 < best_dist2:
            best_dist2 = d2
            best_z = sp.location.z

    if best_z is not None:
        dist = math.sqrt(best_dist2)
        if dist > _SPAWN_POINT_WARN_DISTANCE:
            logger.warning(
                "Nearest spawn point is %.1fm away from (%.1f, %.1f); "
                "z=%.2f may be inaccurate",
                dist,
                x,
                y,
                best_z,
            )

    return best_z


def refine_z_with_ground_projection(
    x: float,
    y: float,
    z_estimate: float,
    world: "carla.World",
    *,
    ground_projection: GroundProjectionConfig = GroundProjectionConfig(),
) -> float:
    """Refine *z_estimate* by casting a downward ray via ``world.ground_projection``.

    A ray is cast from ``(x, y, z_estimate + offset)`` downward.  If the ray
    hits the physics-mesh ground surface, the hit-point's z coordinate is
    returned.

    Parameters
    ----------
    x, y:
        CARLA world horizontal coordinates.
    z_estimate:
        The best z estimate from existing logic (spawn-point / waypoint), on
        the pose's own level of road: the ray finds the first surface below
        ``z_estimate + ray_distance_upper``.
    world:
        An active ``carla.World`` instance.
    ground_projection:
        Parameters controlling the ray search range and logging threshold.
        Defaults to :class:`GroundProjectionConfig` with its default values.

    Returns
    -------
    float
        The refined z coordinate.

    Raises
    ------
    RuntimeError
        If ``ground_projection`` is unavailable, fails, or returns no hit.
        A missing ground hit indicates that the spawn location is outside the
        physics mesh (e.g. off-road or the map is not loaded correctly).
    """
    cfg = ground_projection
    origin = carla.Location(
        x=x,
        y=y,
        z=z_estimate + cfg.ray_distance_upper,
    )
    search_distance = cfg.ray_distance_upper + cfg.ray_distance_lower

    try:
        result = world.ground_projection(origin, search_distance)
    except AttributeError:
        raise RuntimeError(
            "world.ground_projection() is not available in this CARLA version. "
            "A CARLA build that supports ground_projection is required."
        ) from None
    except RuntimeError as exc:
        raise RuntimeError(
            f"world.ground_projection() failed at ({x:.2f}, {y:.2f}, "
            f"{origin.z:.2f}): {exc}. "
            "The physics mesh may not be loaded."
        ) from exc

    if result is None:
        raise RuntimeError(
            f"ground_projection returned no hit at ({x:.2f}, {y:.2f}) "
            f"with z_estimate={z_estimate:.3f}. "
            "The spawn location is likely outside the drivable surface "
            "or the CARLA map is not loaded correctly."
        )

    if result.label == carla.CityObjectLabel.NONE:
        logger.warning(
            "ground_projection hit at (%.2f, %.2f) has CityObjectLabel.NONE. "
            "Enable semantic tags on the map's ground meshes for more "
            "reliable ground detection.",
            x,
            y,
        )

    ground_z = result.location.z
    delta = ground_z - z_estimate
    if abs(delta) > cfg.z_log_threshold:
        logger.info(
            "ground_projection refined z: %.3f -> %.3f (delta=%.3f) at (%.1f, %.1f)",
            z_estimate,
            ground_z,
            delta,
            x,
            y,
        )
    return ground_z
