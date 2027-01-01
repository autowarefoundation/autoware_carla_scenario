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
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union, cast

from ..coordinate.map_manager import MapManager
from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from .lane_shift import LaneShift, plan_lane_shift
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
    TrajectoryVertex,
    shifts_lanes,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..entity_role import EntityRole

__all__ = [
    "PositionResolver",
    "ReferencePose",
    "heading_without_yaw",
    "map_pose_to_carla",
    "position_resolver",
    "resolve_along_lane",
    "resolve_position",
    "resolve_trajectory",
    "road_height",
    "road_height_near",
]

# The signatures below spell these aliases out.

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
    """``(x, y, z, yaw_deg)``."""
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
        # ROUTE_POSITIONS.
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
            # read.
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
    """The ego's route s, looked up once for the whole trajectory."""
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
    without an anchor; a crossing or a crosswalk has none.  A pose with a
    ``gap`` not settled yet is settled for a point placed there
    (:func:`~.gap.settle_gap_in_run`): what puts a thing there settles it
    for the thing's box first.
    """
    from .gap import settle_gap_in_run  # noqa: PLC0415

    position = settle_gap_in_run(position, reference)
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
    :class:`~.model.RouteOppositePose`, :class:`~.model.RouteRoadsidePose` or
    :class:`~.model.RouteCrosswalkPose` with ``yaw`` ``None`` resolves to no
    yaw (a trajectory takes its direction from the path); here it is resolved
    as the same pose with ``yaw=0.0`` -- along its target lane, the route for
    a roadside pose, or across the crosswalk for a crosswalk pose -- at the
    same place.  What a place written against an entity faces: no lane
    is looked up for it afterwards
    (:func:`~autoware_carla_scenario.route.active.lane_place` places neither
    a relative pose nor one counted from the ego).  Any other position is
    resolved as it is.
    """
    if (
        isinstance(
            position,
            (
                RelativeLanePose,
                RouteLanePose,
                RouteOppositePose,
                RouteRoadsidePose,
                RouteCrosswalkPose,
            ),
        )
        and position.yaw is None
    ):
        return resolve_position(replace(position, yaw=0.0), reference)
    return resolve_position(position, reference)


def heading_without_yaw(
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
) -> Optional[float]:
    """The heading (deg) of a place that states none of its own (a route
    pose without a ``yaw``): along the lane it is on, where it is on one
    (:func:`~autoware_carla_scenario.route.active.lane_place`); else -- a
    roadside place, or a crosswalk one, on no lane -- as
    :func:`resolve_along_lane` faces it: along the route, or across the
    crosswalk, rather than East.  ``None`` where neither gives a heading.

    The one way a spawn and the place it is checked clear at
    (``SpawnAction``, ``PlaceClearCondition``) face such a place, so the
    two cannot drift apart (#4134).
    """
    # Imported here: route.active imports trajectory.model (a cycle at the
    # top of the module).
    from ..route.active import lane_place  # noqa: PLC0415

    along = lane_place(position)
    if along is not None:
        return resolve_position(along, reference)[3]
    return resolve_along_lane(position, reference)[3]


def road_height(
    world: carla.World,
) -> Callable[[float, float, float], Optional[float]]:
    """The road surface's height under a point, as the simulator has it.

    The callable returned takes ``(x, y, z_hint)``.  The run's map picks the
    road: CARLA projects a point onto the road nearest it in 3D, so where
    roads are stacked (an overpass over a lower road) the deck read is the
    one nearest *z_hint* -- give it the height the caller already knows of the
    point (a resolved pose's, the last known vertex's), or 0 when it knows
    none.  The height is then the simulator's own surface there, a ray cast
    down onto it from that deck (``World.ground_projection``, from
    :class:`~..coordinate.snap.GroundProjectionConfig`'s distances): a
    waypoint's height is its road's reference line, as LibCarla reads no
    OpenDRIVE superelevation, and a lane on a banked road is off it by its
    offset times the bank's tangent (0.76 m on a roadgen map,
    autoware_carla_scenario#4317).  The waypoint's height where the ray
    finds nothing, finds an actor standing there (a vehicle's roof is not the
    road), or the simulator has no ground projection.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from ..coordinate.map_manager import run_carla_map  # noqa: PLC0415
    from ..coordinate.snap import GroundProjectionConfig  # noqa: PLC0415

    carla_map = run_carla_map(world)
    ray = GroundProjectionConfig()
    label = carla.CityObjectLabel
    actors = {
        label.Car,
        label.Truck,
        label.Bus,
        label.Motorcycle,
        label.Bicycle,
        label.Rider,
        label.Pedestrians,
        label.Train,
        label.Dynamic,
    }

    def height(x: float, y: float, z_hint: float = 0.0) -> Optional[float]:
        try:
            waypoint = carla_map.get_waypoint(
                carla.Location(x=x, y=y, z=z_hint), project_to_road=True
            )
        except (AttributeError, RuntimeError, TypeError):
            return None
        if waypoint is None:
            return None
        deck = float(waypoint.transform.location.z)
        try:
            hit = world.ground_projection(
                carla.Location(x=x, y=y, z=deck + ray.ray_distance_upper),
                ray.ray_distance_upper + ray.ray_distance_lower,
            )
        except (AttributeError, RuntimeError, TypeError):
            return deck
        if hit is None or getattr(hit, "label", None) in actors:
            return deck
        return float(hit.location.z)

    return height


def road_height_near(world: carla.World, x: float, y: float, hint: float) -> float:
    """The road surface's height under CARLA ``(x, y)``, read near *hint*
    (:func:`road_height`, as a trajectory reads a vertex without a height);
    *hint* where CARLA has no road there."""
    try:
        surface = road_height(world)(x, y, hint)
    except (AttributeError, RuntimeError):
        return hint
    if surface is None:
        return hint
    return float(surface)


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
    speed: Optional[float] = None,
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
        speed: The speed (m/s) the run goes at, which a lane shift
            (a ``lane`` vertex's ``lateral_speed`` or
            ``lateral_acceleration``, :mod:`.lane_shift`) is drawn for; read
            only for one.

    Raises:
        ValueError: If a vertex cannot be placed, naming the vertex; for a
            lane shift without a *speed*, with an injected *resolve* (it is
            drawn on the loaded map's route), or whose vertex is moved on
            past the next one.
    """
    if resolve is None:
        shifted, shifts = _lane_shifts(trajectory, reference, speed)
        ways = _lane_ways(shifted, reference)
        for index, points in shifts.items():
            ways[index] = points
        return _resolve_vertices(shifted, ground, position_resolver(reference), ways)
    if any(shifts_lanes(vertex.position) for vertex in trajectory.vertices):
        raise ValueError(
            f"trajectory {trajectory.name!r}: a lane shift (lateral_speed, "
            "lateral_acceleration) is drawn on the scenario's route on the "
            "loaded map, not with a resolver of its own"
        )
    return _resolve_vertices(trajectory, ground, resolve, [])


def _lane_shifts(
    trajectory: Trajectory,
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
    speed: Optional[float],
) -> tuple[Trajectory, dict[int, list[Tuple[float, float, Optional[float]]]]]:
    """*trajectory* with each lane shift's vertex (:func:`~.model.shifts_lanes`)
    moved on along the route as far as its move takes (and its bounds
    dropped), and, by the index of the stretch arriving at it, the points
    (CARLA world ``(x, y, z)``) that stretch is drawn by
    (:func:`~.lane_shift.plan_lane_shift`).  As it is, and no points, with
    no lane shift.

    Raises:
        ValueError: Naming the vertex: without a *speed*, where a place
            cannot be given, or where the vertex moved on passes the next
            one.
    """
    vertices = list(trajectory.vertices)
    if not any(shifts_lanes(vertex.position) for vertex in vertices):
        return trajectory, {}
    from ..coordinate.transform import (  # noqa: PLC0415
        carla_xy_to_map,
        map_xy_to_carla,
    )
    from ..route.active import scenario_route_frame  # noqa: PLC0415

    name = trajectory.name
    if speed is None:
        raise ValueError(
            f"trajectory {name!r}: a lane shift (lateral_speed, "
            "lateral_acceleration) is drawn for the speed the run goes at, "
            "and none was given"
        )
    run_speed: float = speed
    frame = scenario_route_frame()
    manager = MapManager.get_instance()
    offset = manager.mgrs_offset
    resolver = position_resolver(reference)
    ego_on_route: list[float] = []
    shifts: dict[int, list[Tuple[float, float, Optional[float]]]] = {}
    for index in range(1, len(vertices)):
        position = vertices[index].position
        if not isinstance(position, RouteLanePose) or not position.shifts_lanes:
            continue
        try:
            shift, written_s, placed = _plan_shift(
                position,
                vertices[index - 1].position,
                reference,
                resolver,
                ego_on_route,
                run_speed,
            )
            if index + 1 < len(vertices) and shift.vertex_s > written_s:
                nx, ny, _z, _yaw = resolver(vertices[index + 1].position)
                next_s, _gap = frame.project(
                    *carla_xy_to_map(nx, ny, offset), shift.vertex_s
                )
                if next_s <= shift.vertex_s:
                    raise ValueError(
                        f"its lane shift takes it on to route s="
                        f"{shift.vertex_s:.1f} m, past the next vertex (route s="
                        f"{next_s:.1f} m): put the next vertex further on, or "
                        "start the shift earlier"
                    )
        except ValueError as exc:
            raise ValueError(f"trajectory {name!r}, vertex {index}: {exc}") from exc
        vertices[index] = TrajectoryVertex(placed, vertices[index].advance)
        # On the road under them, as a vertex without a height is
        # (_resolve_vertices): the points are off any one lanelet.
        points: list[Tuple[float, float, Optional[float]]] = []
        for x, y, _s in shift.points:
            cx, cy = map_xy_to_carla(x, y, offset)
            points.append(_way_point(cx, cy, None))
        shifts[index - 1] = points
    return Trajectory(name, vertices, trajectory.closed), shifts


def _plan_shift(
    position: RouteLanePose,
    before: TrajectoryPosition,
    reference: Optional[Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose]],
    resolver: Callable[
        [TrajectoryPosition], Tuple[float, float, Optional[float], Optional[float]]
    ],
    ego_on_route: list[float],
    speed: float,
) -> tuple[LaneShift, float, RouteLanePose]:
    """The lane shift arriving at *position* from *before*, the route s
    *position* is written at, and *position* placed where the shift puts it
    (its ``gap`` settled, its bounds dropped)."""
    from ..coordinate.poses import Lanelet2Pose  # noqa: PLC0415
    from ..coordinate.transform import carla_xy_to_map, to_carla_world  # noqa: PLC0415
    from ..route.active import scenario_route_frame  # noqa: PLC0415
    from ..route.positions import resolve_route_pose, route_base_s  # noqa: PLC0415

    from .gap import settle_gap_in_run  # noqa: PLC0415

    frame = scenario_route_frame()
    offset = MapManager.get_instance().mgrs_offset
    pose: RouteLanePose = replace(
        settle_gap_in_run(position, reference),
        lateral_speed=None,
        lateral_acceleration=None,
    )
    ego_s: Optional[float] = None
    if pose.anchor is None:
        ego_s = _ego_route_s(reference, ego_on_route)
    base = route_base_s(frame, pose.anchor, ego_s)

    def target(s: float) -> tuple[float, float]:
        placed = resolve_route_pose(replace(pose, ds=s - base), frame, ego_s)
        assert isinstance(placed, Lanelet2Pose)
        world = to_carla_world(placed)
        return carla_xy_to_map(world.x, world.y, offset)

    sx, sy, _z, _yaw = resolver(before)
    written_s = base + pose.ds
    shift = plan_lane_shift(
        frame,
        carla_xy_to_map(sx, sy, offset),
        target,
        written_s,
        speed,
        position.lateral_speed,
        position.lateral_acceleration,
        LANE_STEP_M,
    )
    return shift, written_s, replace(pose, ds=shift.vertex_s - base)


def _way_point(
    x: float, y: float, z: Optional[float]
) -> Tuple[float, float, Optional[float]]:
    """``(x, y, z)``."""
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

    from .gap import settle_gap_in_run  # noqa: PLC0415

    none: Optional[Lanelet2Pose] = None
    try:
        position = settle_gap_in_run(position, reference)
        placed: Union[Lanelet2Pose, MapPose, None] = None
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
