"""Place a :class:`~.model.Trajectory` in CARLA world coordinates.

Kept apart from :mod:`.model` because this is the half that needs the loaded
map: a :class:`~.model.MapPose` goes through the map's projector offset, a
Lanelet2 or OpenDRIVE pose through :func:`~autoware_carla_scenario.coordinate.to_carla_world`,
a :class:`~.model.RelativeLanePose` through the lanelet pose it names from where
its reference entity is (:mod:`.relative_lane`), and a vertex that states no
height is put on the road surface under it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union, cast

from ..coordinate.map_manager import MapManager
from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from .model import (
    MapPose,
    RelativeLanePose,
    ResolvedTrajectory,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
    Trajectory,
    TrajectoryPosition,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..entity_role import EntityRole

__all__ = [
    "PositionResolver",
    "ReferencePose",
    "map_pose_to_carla",
    "position_resolver",
    "resolve_along_lane",
    "resolve_position",
    "resolve_trajectory",
    "road_height",
]

# The signatures below spell these aliases out: the static check
# (docs/typecheck.md) reads a callable or a union through an alias as no type.

#: Turns one vertex position into its ``(x, y, z, yaw_deg)`` in CARLA world
#: coordinates.
PositionResolver = Callable[
    [TrajectoryPosition], Tuple[float, float, Optional[float], Optional[float]]
]

#: Where a :class:`~.model.RelativeLanePose`'s reference entity is now, by its
#: ``entity_ref`` (``None`` for the entity the action moves).
ReferencePose = Callable[[Optional[Union["EntityRole", str]]], CarlaWorldPose]


def map_pose_to_carla(
    pose: MapPose,
    mgrs_offset: Tuple[float, float],
    z_offset: float,
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """``(x, y, z, yaw_deg)`` of a map-frame pose in CARLA world coordinates.

    The inverse of :func:`~autoware_carla_scenario.coordinate.to_map_frame`:
    subtract the projector offset, flip y (North to South) and the heading's
    sense (counter-clockwise radians to clockwise degrees).  ``z`` and the yaw
    stay ``None`` when the pose does not state them.
    """
    from ..coordinate.transform import map_xy_to_carla  # noqa: PLC0415

    x, y = map_xy_to_carla(pose.x, pose.y, mgrs_offset)
    return (
        x,
        y,
        None if pose.z is None else pose.z - z_offset,
        None if pose.yaw is None else -math.degrees(pose.yaw),
    )


def _resolved(
    x: float, y: float, z: Optional[float], yaw: Optional[float]
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """``(x, y, z, yaw_deg)``: a function, so Codon 0.19 makes a float of *z*
    and *yaw* the Optional the tuple holds, which it does not in a tuple
    display (docs/typecheck.md)."""
    return x, y, z, yaw


def position_resolver(
    reference: Optional[
        Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]
    ] = None,
) -> Callable[
    [
        Union[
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
    ],
    Tuple[float, float, Optional[float], Optional[float]],
]:
    """A :func:`resolve_position` bound to *reference*, for a whole trajectory.

    The reference entities' lanelet poses are looked up once each and reused
    for every vertex relative to them, so every vertex of one resolution is
    placed against the same instant.
    """
    lanes: dict[str, Lanelet2Pose] = {}
    ego_on_route: list[float] = []

    def resolve(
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
    ) -> Tuple[float, float, Optional[float], Optional[float]]:
        # The route classes spelled out, rather than unpacked from
        # ROUTE_POSITIONS, which the static check cannot unpack.
        if isinstance(
            position,
            (
                RouteLanePose,
                RouteOppositePose,
                RouteCrossingPose,
                RouteCrosswalkPose,
                RouteRoadsidePose,
            ),
        ):
            return _resolve_route_position(position, reference, ego_on_route)
        if not isinstance(position, RelativeLanePose):
            # With the reference, which a pose of any other class does not
            # read, so Codon types it as this one (docs/typecheck.md).
            return resolve_position(position, reference)
        if reference is None:
            raise ValueError(
                "a RelativeLanePose is placed against its reference entity, "
                "and no reference pose was given to resolve it with"
            )
        from ..coordinate.transform import to_carla_world  # noqa: PLC0415
        from .relative_lane import (  # noqa: PLC0415
            reference_lane_pose_of,
            relative_lane_pose,
        )

        # Named as the class: Codon does not narrow a union by isinstance().
        relative: RelativeLanePose = position
        key = "" if relative.entity_ref is None else str(relative.entity_ref)
        if key not in lanes:
            lanes[key] = reference_lane_pose_of(reference(relative.entity_ref))
        manager = MapManager.get_instance()
        lane = relative_lane_pose(
            manager.lanelet_map, manager.routing_graph, lanes[key], relative
        )
        pose = to_carla_world(lane)
        return _resolved(
            pose.x, pose.y, pose.z, None if relative.yaw is None else pose.yaw
        )

    return resolve


def _ego_route_s(
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
    ego_on_route: list[float],
) -> float:
    """The ego's route s, looked up once for the whole trajectory.

    A function of its own rather than a closure in :func:`position_resolver`:
    Codon 0.19 does not pass a closure's captures on to another closure it
    calls (docs/typecheck.md).
    """
    if not ego_on_route:
        if reference is None:
            raise ValueError(
                "a route pose without an anchor is placed against the ego, "
                "and no reference pose was given to resolve it with"
            )
        from ..conditions.route_progress import (  # noqa: PLC0415
            route_s_of_carla_point,
        )
        from ..constants import EGO_ROLE_NAME  # noqa: PLC0415

        ego = reference(EGO_ROLE_NAME)
        ego_on_route.append(route_s_of_carla_point(ego.x, ego.y)[0])
    return ego_on_route[0]


def _resolve_route_position(
    position: Union[
        RouteLanePose,
        RouteOppositePose,
        RouteCrossingPose,
        RouteCrosswalkPose,
        RouteRoadsidePose,
    ],
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
    ego_on_route: list[float],
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """``(x, y, z, yaw_deg)`` of a route pose, on the scenario's route.

    The ego's route s is looked up (:func:`_ego_route_s`) only for a pose
    without an anchor; a crossing or a crosswalk has none.
    """
    # Each class on its own, named as the class: Codon reads no attribute of
    # a union, and places one class at a time (docs/typecheck.md).
    if isinstance(position, RouteLanePose):
        on_lane: RouteLanePose = position
        return _place_on_route(
            on_lane, on_lane.anchor is None, on_lane.yaw, reference, ego_on_route
        )
    if isinstance(position, RouteOppositePose):
        opposite: RouteOppositePose = position
        return _place_on_route(
            opposite, opposite.anchor is None, opposite.yaw, reference, ego_on_route
        )
    if isinstance(position, RouteRoadsidePose):
        roadside: RouteRoadsidePose = position
        return _place_on_route(
            roadside, roadside.anchor is None, roadside.yaw, reference, ego_on_route
        )
    if isinstance(position, RouteCrossingPose):
        crossing: RouteCrossingPose = position
        return _place_on_route(crossing, False, crossing.yaw, reference, ego_on_route)
    if isinstance(position, RouteCrosswalkPose):
        crosswalk: RouteCrosswalkPose = position
        return _place_on_route(crosswalk, False, crosswalk.yaw, reference, ego_on_route)
    raise TypeError(f"not a route pose: {type(position).__name__}")


def _place_on_route(
    pose: Union[
        RouteLanePose,
        RouteOppositePose,
        RouteCrossingPose,
        RouteCrosswalkPose,
        RouteRoadsidePose,
    ],
    needs_ego: bool,
    yaw: Optional[float],
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
    ego_on_route: list[float],
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """:func:`_resolve_route_position` of one route pose, its anchor read."""
    from ..coordinate.transform import to_carla_world  # noqa: PLC0415
    from ..route.active import scenario_route_frame  # noqa: PLC0415
    from ..route.positions import resolve_route_pose  # noqa: PLC0415

    frame = scenario_route_frame()
    ego_s: Optional[float] = None
    if needs_ego:
        ego_s = _ego_route_s(reference, ego_on_route)
    placed = resolve_route_pose(pose, frame, ego_s)
    if isinstance(placed, MapPose):
        manager = MapManager.get_instance()
        return map_pose_to_carla(placed, manager.mgrs_offset, manager.z_offset)
    world = to_carla_world(placed)
    return _resolved(world.x, world.y, world.z, None if yaw is None else world.yaw)


def resolve_position(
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
    reference: Optional[
        Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]
    ] = None,
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """``(x, y, z, yaw_deg)`` of any vertex position in CARLA world coordinates.

    Uses the initialized :class:`~autoware_carla_scenario.coordinate.MapManager`
    for every frame but CARLA's own.

    Args:
        position: The vertex position.
        reference: Where a :class:`~.model.RelativeLanePose`'s reference entity
            is; needed only for one.

    Raises:
        ValueError: For a relative pose without a *reference*, or one that
            names a lane the map does not have.
    """
    if isinstance(
        position,
        (
            RelativeLanePose,
            RouteLanePose,
            RouteOppositePose,
            RouteCrossingPose,
            RouteCrosswalkPose,
            RouteRoadsidePose,
        ),
    ):
        return position_resolver(reference)(position)
    if isinstance(position, CarlaWorldPose):
        # Named as the class: Codon reads no attribute of a union.
        world: CarlaWorldPose = position
        return _resolved(world.x, world.y, world.z, world.yaw)
    if isinstance(position, MapPose):
        manager = MapManager.get_instance()
        return map_pose_to_carla(position, manager.mgrs_offset, manager.z_offset)
    if isinstance(position, (Lanelet2Pose, OpenDrivePose)):
        from ..coordinate.transform import to_carla_world  # noqa: PLC0415

        pose = to_carla_world(position)
        return _resolved(pose.x, pose.y, pose.z, pose.yaw)
    raise TypeError(f"unsupported trajectory position: {type(position).__name__}")


def resolve_along_lane(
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
    reference: Optional[
        Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]
    ] = None,
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """:func:`resolve_position`, a pose that states no heading facing along
    the lane it is placed on.

    A :class:`~.model.RelativeLanePose`, :class:`~.model.RouteLanePose`,
    :class:`~.model.RouteOppositePose` or :class:`~.model.RouteRoadsidePose`
    with ``yaw`` ``None`` resolves to no yaw (a trajectory takes its
    direction from the path); here it is resolved as the same pose with
    ``yaw=0.0`` -- along its target lane, or the route for a roadside pose --
    at the same place.  What a place written against an entity faces: no lane
    is looked up for it afterwards
    (:func:`~autoware_carla_scenario.route.active.lane_place` places neither
    a relative pose nor one counted from the ego).  Any other position is
    resolved as it is.
    """
    # Each class on its own, named as the class: Codon reads no attribute of
    # a union (docs/typecheck.md).
    if isinstance(position, RelativeLanePose):
        relative: RelativeLanePose = position
        if relative.yaw is None:
            return resolve_position(
                RelativeLanePose(
                    ds=relative.ds,
                    offset=relative.offset,
                    d_lane=relative.d_lane,
                    yaw=0.0,
                    entity_ref=relative.entity_ref,
                ),
                reference,
            )
    if isinstance(position, RouteLanePose):
        on_lane: RouteLanePose = position
        if on_lane.yaw is None:
            return resolve_position(
                RouteLanePose(
                    ds=on_lane.ds,
                    offset=on_lane.offset,
                    d_lane=on_lane.d_lane,
                    yaw=0.0,
                    anchor=on_lane.anchor,
                ),
                reference,
            )
    if isinstance(position, RouteOppositePose):
        opposite: RouteOppositePose = position
        if opposite.yaw is None:
            return resolve_position(
                RouteOppositePose(
                    ds=opposite.ds,
                    lane=opposite.lane,
                    offset=opposite.offset,
                    yaw=0.0,
                    anchor=opposite.anchor,
                ),
                reference,
            )
    if isinstance(position, RouteRoadsidePose):
        roadside: RouteRoadsidePose = position
        if roadside.yaw is None:
            return resolve_position(
                RouteRoadsidePose(
                    ds=roadside.ds,
                    side=roadside.side,
                    kerb_distance=roadside.kerb_distance,
                    yaw=0.0,
                    anchor=roadside.anchor,
                ),
                reference,
            )
    return resolve_position(position, reference)


def road_height(
    carla_map: carla.Map,
) -> Callable[[float, float, float], Optional[float]]:
    """The road surface's height under a point, read from *carla_map*.

    The callable returned takes ``(x, y, z_hint)``.  CARLA projects a point
    onto the road nearest it in 3D, so where roads are stacked (an overpass
    over a lower road) the deck read is the one nearest *z_hint*: give it the
    height the caller already knows of the point (a resolved pose's, the last
    known vertex's), or 0 when it knows none.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    def height(x: float, y: float, z_hint: float = 0.0) -> Optional[float]:
        try:
            waypoint = carla_map.get_waypoint(
                carla.Location(x=x, y=y, z=z_hint), project_to_road=True
            )
        except (AttributeError, RuntimeError, TypeError):
            return None
        if waypoint is None:
            return None
        return float(waypoint.transform.location.z)

    return height


def resolve_trajectory(
    trajectory: Trajectory,
    ground: Optional[Callable[[float, float, float], Optional[float]]] = None,
    *,
    resolve: Optional[
        Callable[
            [
                Union[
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
            ],
            Tuple[float, float, Optional[float], Optional[float]],
        ]
    ] = None,
    reference: Optional[
        Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]
    ] = None,
) -> ResolvedTrajectory:
    """Every vertex of *trajectory* in CARLA world coordinates.

    Args:
        trajectory: The trajectory as written.
        ground: Height of the ground at a CARLA point, for the vertices that
            state none, called with ``(x, y, z_hint)`` where *z_hint* is the
            last height known along the path -- before the first, the first
            height known, and 0 only when no vertex has one -- so that the
            road read where roads are stacked is the one the path is on
            (:func:`road_height`).  ``None`` -- or a point it cannot answer
            for -- puts such a vertex at the last height known along the path
            and, before the first known height, at that first height; at 0
            only when no vertex has a height.
        resolve: Turns one position into ``(x, y, z, yaw_deg)``; the default
            uses the loaded map (:func:`position_resolver`).  Injected by the
            tests.
        reference: Where the reference entities of its
            :class:`~.model.RelativeLanePose` vertices are, for the default
            *resolve*.

    Raises:
        ValueError: If a vertex cannot be placed, naming the vertex.
    """
    # The default resolver and the one given are two types to Codon, which
    # types a variable once (docs/typecheck.md): each goes to _resolve_vertices.
    if resolve is None:
        return _resolve_vertices(
            trajectory,
            ground,
            position_resolver(reference),
            _lane_ways(trajectory, reference),
        )
    return _resolve_vertices(trajectory, ground, resolve, [])


def _way_point(
    x: float, y: float, z: Optional[float]
) -> Tuple[float, float, Optional[float]]:
    """``(x, y, z)``: a function, so Codon makes the Optional the list holds
    of *z* (as :func:`_resolved`)."""
    return x, y, z


#: How far apart (m) the points are that a stretch between two route poses
#: follows its lanes by (:func:`_lane_ways`).
LANE_STEP_M = 2.0


def _lane_placement(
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
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
    ego_on_route: list[float],
) -> Optional[Lanelet2Pose]:
    """The lanelet pose a route pose on a lane is placed at -- a ``lane``,
    ``opposite`` or ``crossing`` vertex -- or ``None`` for any other (or one
    that cannot be placed, which resolving it says)."""
    from ..route.active import scenario_route_frame  # noqa: PLC0415
    from ..route.positions import resolve_route_pose  # noqa: PLC0415

    none: Optional[Lanelet2Pose] = None
    try:
        placed: Union[Lanelet2Pose, MapPose, None] = None
        # Each class on its own, named as the class (docs/typecheck.md).
        if isinstance(position, RouteLanePose):
            on_lane: RouteLanePose = position
            ego_s: Optional[float] = None
            if on_lane.anchor is None:
                ego_s = _ego_route_s(reference, ego_on_route)
            placed = resolve_route_pose(on_lane, scenario_route_frame(), ego_s)
        elif isinstance(position, RouteOppositePose):
            opposite: RouteOppositePose = position
            opposite_s: Optional[float] = None
            if opposite.anchor is None:
                opposite_s = _ego_route_s(reference, ego_on_route)
            placed = resolve_route_pose(opposite, scenario_route_frame(), opposite_s)
        elif isinstance(position, RouteCrossingPose):
            crossing: RouteCrossingPose = position
            placed = resolve_route_pose(crossing, scenario_route_frame(), None)
    except ValueError:
        return none
    if isinstance(placed, Lanelet2Pose):
        found: Lanelet2Pose = placed
        return found
    return none


def _lane_ways(
    trajectory: Trajectory,
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
) -> list[list[Tuple[float, float, Optional[float]]]]:
    """The points (CARLA world ``(x, y, z)``) each stretch of *trajectory*
    follows its lanes by: between two route poses placed on lanes (``lane``,
    ``opposite``, ``crossing``), every :data:`LANE_STEP_M` along the way
    through following lanelets from one to the next, offset as they are
    (:func:`~.relative_lane.lane_between`) -- so the path keeps to a curved
    road or a turn through a junction instead of cutting it straight.  No
    points for a stretch without such a way (a lane change, a pose of
    another kind), and none at all for a closed trajectory or one any of
    whose vertices departs on a time or a condition (those count vertices
    as written).
    """
    from ..coordinate.transform import to_carla_world  # noqa: PLC0415
    from .relative_lane import lane_between  # noqa: PLC0415

    vertices = trajectory.vertices
    ways: list[list[Tuple[float, float, Optional[float]]]] = []
    for _index in range(len(vertices) - 1):
        ways.append([])
    if trajectory.closed:
        return ways
    for vertex in vertices:
        if vertex.advance is not None:
            return ways
    ego_on_route: list[float] = []
    placements: list[Optional[Lanelet2Pose]] = []
    for vertex in vertices:
        placements.append(_lane_placement(vertex.position, reference, ego_on_route))
    if all(placement is None for placement in placements):
        return ways
    manager = MapManager.get_instance()
    for index in range(len(vertices) - 1):
        start = placements[index]
        end = placements[index + 1]
        if start is None or end is None:
            continue
        here: Lanelet2Pose = start
        there: Lanelet2Pose = end
        poses = lane_between(
            manager.lanelet_map, manager.routing_graph, here, there, LANE_STEP_M
        )
        if poses is None:
            continue
        found: list[Lanelet2Pose] = poses
        for pose in found:
            world = to_carla_world(pose)
            ways[index].append(_way_point(world.x, world.y, world.z))
    return ways


def _resolve_vertices(
    trajectory: Trajectory,
    ground: Optional[Callable[[float, float, float], Optional[float]]],
    resolve: Callable[
        [
            Union[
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
        ],
        Tuple[float, float, Optional[float], Optional[float]],
    ],
    ways: list[list[Tuple[float, float, Optional[float]]]],
) -> ResolvedTrajectory:
    """:func:`resolve_trajectory` with the resolver decided; *ways* the
    points to follow between each vertex and the next (:func:`_lane_ways`;
    none, or fewer lists than stretches, for straight lines), which the
    resolved trajectory holds among its points, saying where the written
    vertices are (``vertex_points``)."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[Optional[float]] = []
    yaws: list[Optional[float]] = []
    # Where each written vertex goes among the points, the ones that follow
    # the lanes between them included (#2860).
    written: list[int] = []
    for index, vertex in enumerate(trajectory.vertices):
        written.append(len(xs))
        try:
            x, y, z, yaw = resolve(vertex.position)
        except ValueError as exc:
            raise ValueError(
                f"trajectory {trajectory.name!r}, vertex {index}: {exc}"
            ) from exc
        xs.append(x)
        ys.append(y)
        zs.append(z)
        yaws.append(yaw)
        if index < len(ways):
            # Facing along the path between them: no yaw of their own.
            for wx, wy, wz in ways[index]:
                xs.append(wx)
                ys.append(wy)
                zs.append(wz)
                yaws.append(None)
    if ground is not None:
        surface: Callable[[float, float, float], Optional[float]] = ground
        # The ground is read near the height last known along the path (before
        # the first, the first stated, or 0), so a vertex with none stays on
        # the road the path is on where roads are stacked.
        hint = 0.0
        for value in zs:
            if value is not None:
                hint = float(value)
                break
        for index in range(len(zs)):
            stated = zs[index]
            if stated is None:
                read = surface(xs[index], ys[index], hint)
                zs[index] = read
                if read is not None:
                    hint = float(read)
            else:
                hint = float(stated)
    # The first height known, or 0; then each vertex's, or the last known.
    # Statements rather than next() and conditional expressions, each of
    # whose values Codon would have to type as one (docs/typecheck.md).
    known = 0.0
    for value in zs:
        if value is not None:
            known = value
            break
    heights: list[float] = []
    for value in zs:
        if value is not None:
            known = value
        heights.append(known)
    times: Optional[list[float]] = None
    if trajectory.is_timed:
        # Timed: every vertex carries a time.
        times = [float(cast(float, vertex.time)) for vertex in trajectory.vertices]
    return ResolvedTrajectory(
        xs=xs,
        ys=ys,
        zs=heights,
        yaws=yaws,
        times=times,
        closed=trajectory.closed,
        vertex_points=written,
    )
