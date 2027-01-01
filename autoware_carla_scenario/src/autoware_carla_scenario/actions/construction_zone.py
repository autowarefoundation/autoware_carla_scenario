"""TeraSim's construction zone as an action: cones, barriers and signs on a lane (#402).

:class:`ConstructionZoneAction` lays out TeraSim's ``ConstructionAdversity``
or, with ``layout="urban"``, its ``UrbanConstructionAdversity`` on one
intersection approach (:mod:`~..adversity.construction`) along a lane of the Lanelet2 map, from
``start_s`` to ``end_s`` metres along it -- past its lanelet's end, on along
the straightest successors -- and from ``start_time`` to ``end_time``
(scenario seconds; ``None`` for good) it stands the objects there as CARLA
props, each added and removed by a :class:`~.spawn.SpawnAction` (named
``<label>#<k>/<zone>/<n>``, *k* numbering the zone actions, so two zones of
one label own their own props, #2013).  Then, as TeraSim's ``initialize``:

* the traffic backend's background vehicles in the zone are taken off the
  road (``clear_traffic``);
* with ``close_lane`` (TeraSim's ``full_lane``), the backend is told the lane
  is closed (:meth:`~..traffic.base.TrafficBackend.close_lane`: SUMO stops
  routing traffic onto it; the TrafficManager cannot, and says so).

TeraSim's ``full_lane`` places no object, only closes the lane; in CARLA a
closure nobody sees is one Autoware drives into, so the objects are always
placed.  At ``end_time`` the props are removed and the lane reopened; a zone
whose ``end_time`` has passed before it would be placed is never placed (said
once).  When the run ends, the lane is reopened and the runner takes the
props away with every other (:func:`~.spawn.clear_props`).

With a ``route_pose`` (a :class:`~..trajectory.model.RouteLanePose`), the zone
is placed on the scenario's route rather than on a lanelet of one map: as it is
placed, the pose is resolved on the route, and ``start_s`` and ``end_s`` count
from where it lands, along that lane.  A pose the route cannot place is said
once and the zone is not placed.

A kind of object whose prop the server does not have is skipped, said once;
a zone with none of its props is refused at setup
(:meth:`ConstructionZoneAction.required_blueprints`; docs/adversity.md).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import operator
from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable, Optional

import lanelet2.core
import lanelet2.geometry

from ..enum_settings import bool_setting
from ..adversity.construction import (
    BARRIER,
    CONE,
    DEFAULT_CONSTRUCTION,
    SIGN,
    ConstructionSettings,
    construction_layout,
)
from ..conditions.base import (
    BaseCondition,
    ScenarioResult,
    find_actor_by_role_name,
)
from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose
from ..coordinate.transform import on_lanelet, project_onto_lanelet, to_carla_world
from ..route.geometry import MapFeatures
from ..traffic.base import TrafficBackend
from ..trajectory.model import RouteLanePose
from ..trajectory.relative_lane import (
    _arc,
    _centreline,
    _point_at,
    advance_along_lane,
)
from ..trajectory.resolve import road_height
from .background_traffic import _BackendAction
from .base import BaseAction, TickTiming
from .spawn import SpawnAction, check_prop_blueprint, remove_prop, standing_prop
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from lanelet2.core import ConstLanelet

__all__ = ["DEFAULT_PROP_BLUEPRINTS", "ConstructionZoneAction"]

logger = logging.getLogger(__name__)

#: The CARLA prop each kind of object is.
DEFAULT_PROP_BLUEPRINTS: dict[str, str] = {
    CONE: "static.prop.constructioncone",
    BARRIER: "static.prop.streetbarrier",
    SIGN: "static.prop.warningconstruction",
}

#: The lane width (m) a lanelet whose bounds cannot be read is taken to be.
_DEFAULT_LANE_WIDTH_M = 3.5

#: Slack (m) on whether a barricade's piece fits within a lane's bound, for
#: the rounding of the bounds' distances.
_FIT_M = 1e-6

#: How many zone actions have been made: numbers each one's prop names, which
#: its label alone does not make unique (#2013).  A list, so a method can
#: count it up without ``global``.
_ZONES_MADE: list[int] = [0]


class ConstructionZoneAction(_BackendAction):
    """A construction zone on lanelet *lanelet_id*'s lane, from *start_s* to
    *end_s*, from *start_time* until *end_time*.

    Args:
        lanelet_id: The lanelet the lane is measured from.
        start_s: Where the work starts, metres along it; for an urban
            layout (``settings.layout == "urban"``), where the approach
            starts, the warning signs from there.
        end_s: Where it ends; past the lanelet's end, along the straightest
            successors.  Urban: the intersection the approach ends at.
        settings: TeraSim's layout numbers (zones, spacing, tapers, side,
            and the layout: :data:`~..adversity.construction.URBAN_CONSTRUCTION`
            is TeraSim's ``UrbanConstructionAdversity``).
        start_time: When the zone appears (s from the scenario's start).
        end_time: When it is cleared away; ``None`` never.
        close_lane: Tell the traffic backend the lane is closed (TeraSim's
            ``full_lane``).
        clear_traffic: Take the backend's background vehicles in the zone off
            the road when it appears.
        blueprints: The CARLA prop of each kind of object
            (:data:`DEFAULT_PROP_BLUEPRINTS`).
        condition: Starts the action; at once by default.
        timing: Tick phase.
        label: Human-readable identifier, in logs; the props are named by
            it and the action's number (``<label>#<k>/...``).
        route_pose: Where on the scenario's route the lane is measured from,
            in place of *lanelet_id* (then ignored): a lane route pose
            (``ds``, ``d_lane``, ``anchor``; no ``anchor`` counts from the
            ego when the zone is placed), resolved on the route when the
            zone is placed.  *start_s* and *end_s* count from where it lands.
        close_road: Close the whole road, not only the lane: at *start_s*
            and at *end_s* a barricade of barriers stands across every lane
            of the road there, of both directions (read off the map,
            :meth:`~..route.geometry.MapFeatures.lanes_across`), from the
            outer bound of the outermost lane on one side to the other's;
            and the traffic backend's closure and clearing (*close_lane*,
            *clear_traffic*) take in each of those lanes between the two.

    Raises:
        ValueError: a *lanelet_id* that is not an integer (a boolean, a
            fraction, a string), a boolean *start_s*, *end_s*, *start_time*
            or *end_time*, a non-finite *start_s* or *end_s*,
            *end_s* not after *start_s*, a negative or non-finite
            *start_time*, an *end_time* not after it, or a *route_pose* that
            is not a lane route pose, or one with an ``offset`` or a ``yaw``
            (the zone's side and offset say where across the lane it is).
    """

    # Declared for the static check (docs/typecheck.md).
    _lanelet_id: int
    _start_s: float
    _end_s: float
    _route_pose: Optional[RouteLanePose]
    _settings: ConstructionSettings
    _start_time: float
    _end_time: Optional[float]
    _close_lane: bool
    _clear_traffic: bool
    _close_road: bool
    _blueprints: dict[str, str]
    _prefix: str
    _props: list[str]
    _closed: list[str]
    _placed: bool
    _cleared: bool
    _elapsed: float

    def __init__(
        self,
        lanelet_id: int,
        start_s: float,
        end_s: float,
        settings: ConstructionSettings = DEFAULT_CONSTRUCTION,
        start_time: float = 0.0,
        end_time: Optional[float] = None,
        *,
        close_lane: bool = True,
        clear_traffic: bool = True,
        blueprints: Optional[dict[str, str]] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        label: str = "construction_zone",
        route_pose: Optional[RouteLanePose] = None,
        close_road: bool = False,
    ) -> None:
        # A boolean is no lanelet, distance or time, though Python counts it
        # as 0 or 1 (#2899).
        # operator.index() refuses a fraction and a string, and takes a numpy
        # integer, as a traffic light's ids are read (#2273).
        lanelet = 0
        try:
            if isinstance(lanelet_id, bool):
                raise TypeError("a boolean is not an id")
            lanelet = operator.index(lanelet_id)
        except TypeError:
            raise ValueError(f"{label}: lanelet_id must be an integer") from None
        for name, value in (
            ("start_s", start_s),
            ("end_s", end_s),
            ("start_time", start_time),
        ):
            if isinstance(value, bool):
                raise ValueError(f"{label}: {name} must be a number")
        if end_time is not None and isinstance(end_time, bool):
            raise ValueError(f"{label}: end_time must be a number")
        # An infinite zone would be laid out for ever (#1479).
        if not is_finite(start_s) or not is_finite(end_s):
            raise ValueError(f"{label}: start_s and end_s must be finite")
        if not end_s > start_s:
            raise ValueError(f"{label}: end_s must be after start_s")
        # NaN fails every comparison, so a NaN start_time would never place it.
        if not is_finite(start_time) or start_time < 0.0:
            raise ValueError(f"{label}: start_time must be finite and not negative")
        if end_time is not None and not end_time > start_time:
            raise ValueError(f"{label}: end_time must be after start_time")
        if route_pose is not None:
            if not isinstance(route_pose, RouteLanePose):
                raise ValueError(
                    f"{label}: route_pose must be a lane route pose "
                    f"('lane ds=... anchor=...'), not {type(route_pose).__name__}"
                )
            if (
                route_pose.offset != 0.0
                or route_pose.yaw is not None
                or route_pose.gap is not None
            ):
                raise ValueError(
                    f"{label}: route_pose takes ds, d_lane and anchor; the "
                    "zone's side and work_zone_offset place it across the lane"
                )
        end: BaseCondition = _Cleared(self, label)
        super().__init__(
            label, condition=condition, timing=timing, once=True, until=end
        )
        self._lanelet_id = lanelet
        self._start_s = float(start_s)
        self._end_s = float(end_s)
        self._route_pose = route_pose
        self._settings = settings
        self._start_time = float(start_time)
        self._end_time = end_time
        self._close_lane = bool_setting("close_lane", close_lane)
        self._clear_traffic = bool_setting("clear_traffic", clear_traffic)
        self._close_road = bool_setting("close_road", close_road)
        chosen = dict(DEFAULT_PROP_BLUEPRINTS)
        if blueprints is not None:
            chosen.update(blueprints)
        # Refused here, not once the props are placed mid-run (#3298).
        for kind, blueprint in chosen.items():
            check_prop_blueprint(f"{label}: blueprints[{kind!r}]", blueprint)
        self._blueprints = chosen
        _ZONES_MADE[0] += 1
        self._prefix = f"{label}#{_ZONES_MADE[0]}"
        self._props = []
        self._closed = []
        self._placed = False
        self._cleared = False
        self._elapsed = 0.0

    @property
    def needs_tick_loop(self) -> bool:
        """When a tick has to reach a time: a zone that appears after
        *start_time* 0, or is cleared away at an *end_time*.  One that stands
        from the start for the whole run is placed once, which the
        initialization phase does before the ego is started -- so the ego
        reads a world with the zone already in it."""
        # The tolerance execute() places the zone with at elapsed 0.
        return self._start_time > 1e-9 or self._end_time is not None

    def required_blueprints(self) -> Mapping[str, frozenset[str]]:
        """The props of the kinds of object the zone places, at least one of
        which the server must have.  Its kinds do not depend on the lane's
        width; with a *route_pose*, where the zone lands on the route (which
        decides whether it has a warning zone) is not known before the run,
        so every kind's prop counts."""
        kinds = set(self._blueprints)
        if self._route_pose is None:
            # Which side it closes from does not change its kinds; a kerb or
            # opposite side is not known before the map is.
            settings = dataclasses.replace(self._settings, side="right")
            try:
                kinds = {
                    item.kind
                    for item in construction_layout(
                        self._start_s,
                        self._end_s,
                        _DEFAULT_LANE_WIDTH_M,
                        settings,
                    )
                }
            except ValueError:
                pass  # refused when the zone is placed, naming why
        if self._close_road:
            kinds.add(BARRIER)
        if not kinds:
            return {}
        return {self.label: frozenset(self._blueprints[kind] for kind in kinds)}

    @property
    def cleared(self) -> bool:
        """Whether the zone has come and gone."""
        return self._cleared

    @property
    def prop_count(self) -> int:
        """How many of the zone's props stand in the world now."""
        return len(self._props)

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Remember the scenario time, which :meth:`execute` is not given."""
        self._elapsed = elapsed
        BaseAction.tick(self, world, elapsed)

    def execute(self, world: "carla.World") -> None:
        """Place the zone at its start time, clear it away at its end time."""
        if self._cleared:
            return
        # elapsed is a running sum of the tick, so a time that is a whole
        # number of ticks can come out a hair short of it; without the
        # tolerance the zone would appear (and go) one tick late.
        over = False
        closes = 0.0
        if self._end_time is not None:
            closes = self._end_time
            over = self._elapsed >= closes - 1e-9
        if not self._placed and over:
            # Its window closed before it was placed (a trigger, or a long
            # tick, after end_time): placing it would only spawn and destroy
            # every prop, close and reopen the lane, and take real background
            # vehicles off the road for a zone that never stands (#2719).
            # Read with _clear's tolerance, so a zone due to go on this very
            # tick is not placed either.
            logger.warning(
                "%s: not placed -- at %.3f s its window (%.3f s to %.3f s) has closed",
                self.label,
                self._elapsed,
                self._start_time,
                closes,
            )
            self._cleared = True
            return
        if not self._placed and self._elapsed >= self._start_time - 1e-9:
            self._place(world)
        if self._placed and over:
            self._clear(world)

    def close(self) -> None:
        """Reopen the lane if the run ends with the zone standing; the runner
        takes its props away with every other."""
        BaseAction.close(self)  # named, as in tick
        self._props = []
        self._reopen(None)

    def reset(self) -> None:
        """Place the zone afresh in the next run (:meth:`BaseAction.reset`);
        a lane still closed is reopened first, as :meth:`close` does."""
        BaseAction.reset(self)  # named, as in tick
        self._props = []
        self._reopen(None)
        self._placed = False
        self._cleared = False
        self._elapsed = 0.0

    # -- placing -------------------------------------------------------------

    def _lane_start(self, world: "carla.World") -> Optional[tuple[int, float]]:
        """The lanelet the zone's lane is measured from, and how far along it
        ``s`` 0 is: *lanelet_id* and 0, or where *route_pose* lands on the
        scenario's route; ``None`` (said) where the route cannot place it."""
        if self._route_pose is None:
            return self._lanelet_id, 0.0
        pose: RouteLanePose = self._route_pose
        # Imported here, as the other route-pose readers do: route.active
        # imports trajectory.model at its top.
        from ..route.active import scenario_route_frame  # noqa: PLC0415
        from ..route.positions import resolve_route_pose  # noqa: PLC0415

        try:
            ego_s: Optional[float] = None
            if pose.anchor is None:
                ego_s = _ego_route_s(world)
            placed = resolve_route_pose(pose, scenario_route_frame(), ego_s)
        except ValueError as exc:
            logger.warning(
                "%s: not placed -- its route pose is on no lane of the "
                "scenario's route: %s",
                self.label,
                exc,
            )
            return None
        if not isinstance(placed, Lanelet2Pose):
            logger.warning("%s: not placed -- its route pose is on no lane", self.label)
            return None
        on: Lanelet2Pose = placed
        return int(on.lanelet_id), float(on.s)

    def _place(self, world: "carla.World") -> None:
        self._placed = True
        found = self._lane_start(world)
        if found is None:
            # Nothing stands, so nothing is cleared away at end_time.
            self._cleared = True
            return
        lanelet_id, base = found
        start_s = base + self._start_s
        end_s = base + self._end_s
        from ..route.active import map_features  # noqa: PLC0415

        features = map_features()
        start: ConstLanelet = features.map.laneletLayer[lanelet_id]
        # The lane's width and a kerb or opposite side are the map's where
        # the zone starts: on the lanelet start_s lands on, along the lane as
        # the props are, not at the end of lanelet_id it runs past (#4512).
        # The whole zone is laid out for that width.
        try:
            at_id, at_s = advance_along_lane(
                features.map, features.graph, lanelet_id, 0.0, start_s
            )
        except ValueError:
            # The walk leaves the lane (past its last lanelet, or too many
            # hops): read on lanelet_id, as before.
            at_id, at_s = lanelet_id, start_s
        at: ConstLanelet = features.map.laneletLayer[at_id]
        width = _lane_width(at, at_s)
        try:
            side = features.placement_side(self._settings.side, at, at_s)
        except ValueError as exc:
            logger.warning("%s: not placed -- %s", self.label, exc)
            self._cleared = True
            return
        settings = dataclasses.replace(self._settings, side=side)
        objects = construction_layout(start_s, end_s, width, settings)
        # The lanes across the road where the zone starts and where it ends,
        # which a road closure's barricades stand across.
        across_in: list[tuple["ConstLanelet", float, bool]] = []
        across_out: list[tuple["ConstLanelet", float, bool]] = []
        if self._close_road:
            across_in = _across(features, lanelet_id, start_s)
            across_out = _across(features, lanelet_id, end_s)
            if not across_in or not across_out:
                logger.warning(
                    "%s: the road is not closed -- the lane ends before the "
                    "zone's %s",
                    self.label,
                    "start" if not across_in else "end",
                )
        backend = (
            self._require_backend() if self._clear_traffic or self._close_lane else None
        )
        if backend is not None:
            driver: TrafficBackend = backend
            road = _road_spans(features, across_in, across_out, end_s - start_s)
            if self._clear_traffic:
                own = _spans(features, start, start_s, end_s)
                self._clear_zone(world, driver, own + road)
            closed = [item.s for item in objects if item.kind != SIGN]
            if self._close_lane and road:
                self._close(world, driver, road)
            elif self._close_lane and closed:
                self._close(
                    world, driver, _spans(features, start, min(closed), max(closed))
                )
        # Fetched once for every prop of the zone, and a missing prop said once.
        library = world.get_blueprint_library()
        # Each prop reads the road near its lanelet's own height (SpawnAction),
        # so a zone on a road under an overpass stands on that road.
        ground = road_height(world)
        needed = {item.kind for item in objects}
        if across_in or across_out:
            needed.add(BARRIER)
        available: dict[str, "carla.ActorBlueprint"] = {}
        for kind in needed:
            found = library.filter(self._blueprints[kind])
            if len(found) > 0:
                available[kind] = found[0]
        missing = needed - available.keys()
        if missing:
            logger.warning(
                "%s: CARLA has no prop %s; those objects are skipped",
                self.label,
                ", ".join(
                    f"{self._blueprints[kind]!r} for a {kind}"
                    for kind in sorted(missing)
                ),
            )
        for index, item in enumerate(objects):
            if item.kind not in available:
                continue
            try:
                on_id, along = advance_along_lane(
                    features.map,
                    features.graph,
                    lanelet_id,
                    0.0,
                    item.s,
                )
            except ValueError:
                continue  # past the lane's last lanelet
            name = f"{self._prefix}/{item.zone}/{index}"
            added = SpawnAction(
                name=name,
                position=Lanelet2Pose(on_id, along, item.t),
                blueprint=self._blueprints[item.kind],
                label=self.label,
            )
            if added.apply(world, library, ground, available[item.kind]):
                self._props.append(name)
        if BARRIER in available:
            for zone, across in (
                ("barricade_in", across_in),
                ("barricade_out", across_out),
            ):
                self._barricade(
                    world, zone, across, library, ground, available[BARRIER]
                )
        logger.info(
            "%s: %d of %d objects placed on lanelet %d from s=%.1f to %.1f",
            self.label,
            len(self._props),
            len(objects),
            lanelet_id,
            start_s,
            end_s,
        )

    def _barricade(
        self,
        world: "carla.World",
        zone: str,
        across: list[tuple["ConstLanelet", float, bool]],
        library: "carla.BlueprintLibrary",
        ground: "Callable[[float, float, float], Optional[float]]",
        prop: "carla.ActorBlueprint",
    ) -> None:
        """Stand barriers across each lane of *across* (``(lanelet, s,
        same)``), broadside on, abutting, from the lane's right bound to its
        left: the barricade of a road closure, named ``<zone>``.

        A barrier's breadth across the lane is its box's length, read off
        the first one put down (at the first lane's centre): turned a right
        angle from the lane, its own ``x`` lies across it.  The rest stand
        that far apart out from the centre, and the outermost on each side
        against the bound (overlapping its neighbour), so no gap is left
        between the bounds (:func:`_barricade_offsets`)."""
        if not across:
            return
        blueprint = self._blueprints[BARRIER]
        breadth: Optional[float] = None
        index = 0

        def put(lanelet_id: int, s: float, t: float) -> bool:
            nonlocal index
            name = f"{self._prefix}/{zone}/{index}"
            index += 1
            added = SpawnAction(
                name=name,
                position=Lanelet2Pose(lanelet_id, s, t, heading=math.pi / 2.0),
                blueprint=blueprint,
                label=self.label,
            )
            if not added.apply(world, library, ground, prop):
                return False
            self._props.append(name)
            return True

        first, first_s, _same = across[0]
        name = f"{self._prefix}/{zone}/{index}"
        if put(int(first.id), first_s, 0.0):
            actor = standing_prop(name)
            if actor is not None:
                extent = float(actor.bounding_box.extent.x)
                if math.isfinite(extent) and extent > 0.0:
                    breadth = 2.0 * extent
        if breadth is None:
            logger.warning(
                "%s: the road is not closed at its %s -- no barrier %r stood "
                "to read its breadth from",
                self.label,
                zone,
                blueprint,
            )
            return
        width: float = breadth
        for number, (lanelet, s, _same) in enumerate(across):
            right, left = _bound_offsets(lanelet, s)
            for t in _barricade_offsets(right, left, width):
                if number == 0 and t == 0.0:
                    continue  # the first one, put down already
                put(int(lanelet.id), s, t)

    def _clear_zone(
        self,
        world: "carla.World",
        backend: TrafficBackend,
        spans: list[tuple[int, float, float]],
    ) -> None:
        """Take the backend's background vehicles in *spans* off the road,
        but one an adversity drives, which is left to it (#3419)."""
        held = backend.released_background(world)
        for handle, (x, y, z) in backend.background_vehicles(world).items():
            if handle in held:
                continue
            # Without its height (None), the vehicle is placed in plan view.
            by_height = z is not None
            pose = CarlaWorldPose(x, y, z if z is not None else 0.0)
            for lanelet_id, s_from, s_to in spans:
                if not on_lanelet(pose, lanelet_id, by_height=by_height):
                    continue
                s = project_onto_lanelet(pose, lanelet_id).s
                if s_from <= s <= s_to:
                    backend.remove_background(world, handle)
                    break

    def _close(
        self,
        world: "carla.World",
        backend: TrafficBackend,
        spans: list[tuple[int, float, float]],
    ) -> None:
        """Have the backend close the lane of each of *spans*, at its middle on
        the centreline."""
        for lanelet_id, s_from, s_to in spans:
            middle = to_carla_world(
                Lanelet2Pose(lanelet_id, (s_from + s_to) / 2.0, 0.0)
            )
            handle = backend.close_lane(world, middle.to_carla_transform())
            # Each closure is reopened once, also two of one lane (the
            # backend counts them, #1294).
            if handle is not None:
                self._closed.append(handle)

    # -- clearing away -------------------------------------------------------

    def _clear(self, world: "carla.World") -> None:
        self._teardown(world)
        self._cleared = True
        logger.info("%s: cleared away", self.label)

    def _teardown(self, world: "carla.World") -> None:
        """Remove the props and reopen the lane."""
        for name in self._props:
            remove_prop(name)
        self._props = []
        self._reopen(world)

    def _reopen(self, world: Optional["carla.World"]) -> None:
        if self._backend is not None:
            backend: TrafficBackend = self._backend
            for handle in self._closed:
                backend.reopen_lane(world, handle)
        self._closed = []


class _Cleared(BaseCondition):
    """Holds once the zone it watches has come and gone."""

    _action: ConstructionZoneAction

    def __init__(self, action: ConstructionZoneAction, label: str) -> None:
        super().__init__(label=f"{label}_cleared")
        self._action = action

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        if not self._action.cleared:
            return None
        return ScenarioResult(
            passed=True,
            message=f"{self._action.label} cleared away",
            elapsed_seconds=elapsed,
        )


def _ego_route_s(world: "carla.World") -> float:
    """The ego's route s now, which a route pose without an anchor counts from.

    Raises:
        ValueError: With no ego in the world, or no route.
    """
    from ..conditions.route_progress import route_s_of_carla_point  # noqa: PLC0415
    from ..constants import EGO_ROLE_NAME  # noqa: PLC0415

    ego = find_actor_by_role_name(world, EGO_ROLE_NAME)
    if ego is None:
        raise ValueError(
            "a route pose without an anchor counts from the ego, which is not "
            "in the world"
        )
    location = ego.get_location()
    return route_s_of_carla_point(location.x, location.y)[0]


def _spans(
    features: MapFeatures, start: "ConstLanelet", s_from: float, s_to: float
) -> list[tuple[int, float, float]]:
    """The lanelets from *s_from* to *s_to* along the lane, as ``(id, from,
    to)`` in each one's own ``s``."""
    spans: list[tuple[int, float, float]] = []
    lanelet: ConstLanelet = start
    begins = 0.0
    for _hop in range(64):
        length = features.length(lanelet)
        if begins + length >= s_from:
            spans.append(
                (
                    int(lanelet.id),
                    max(s_from - begins, 0.0),
                    min(s_to - begins, length),
                )
            )
        if begins + length >= s_to:
            break
        following = features.straightest_following(lanelet)
        if following is None:
            break
        ahead: ConstLanelet = following
        begins += length
        lanelet = ahead
    return spans


def _across(
    features: MapFeatures, lanelet_id: int, s: float
) -> list[tuple["ConstLanelet", float, bool]]:
    """``(lanelet, s, same)`` of every lane across the road *s* metres along
    the lane from lanelet *lanelet_id*'s start (past its end, along the
    straightest successors): each lane's lanelet abreast of that point, how
    far along it the point is, and whether it runs the zone's way
    (:meth:`~..route.geometry.MapFeatures.lanes_across`).  None past the
    lane's last lanelet."""
    try:
        on_id, along = advance_along_lane(
            features.map, features.graph, lanelet_id, 0.0, s
        )
    except ValueError:
        return []
    lanelet: ConstLanelet = features.map.laneletLayer[on_id]
    x, y = _point_at(_centreline(lanelet), along)
    return [
        (each, _arc(each, x, y)[0], same)
        for each, same in features.lanes_across(lanelet, x, y)
    ]


def _road_spans(
    features: MapFeatures,
    across_in: list[tuple["ConstLanelet", float, bool]],
    across_out: list[tuple["ConstLanelet", float, bool]],
    length: float,
) -> list[tuple[int, float, float]]:
    """The lanelets of every lane of a closed road between its barricades, as
    :func:`_spans`: a lane that runs the zone's way from where the zone
    starts, one that runs the other way from where it ends, each on along
    its own lane for the zone's *length*."""
    spans: list[tuple[int, float, float]] = []
    for across, ahead in ((across_in, True), (across_out, False)):
        for lanelet, s, same in across:
            if same == ahead:
                spans += _spans(features, lanelet, s, s + length)
    return spans


def _bound_offsets(lanelet: "ConstLanelet", s: float) -> tuple[float, float]:
    """How far (m) *lanelet*'s right and left bounds are off its centreline
    at *s*."""
    x, y = _point_at(_centreline(lanelet), s)
    centre = lanelet2.core.BasicPoint2d(x, y)
    return (
        _bound_distance(lanelet.rightBound, centre),
        _bound_distance(lanelet.leftBound, centre),
    )


def _barricade_offsets(right: float, left: float, breadth: float) -> list[float]:
    """The offsets (m off the centreline, positive to the left) of the
    pieces, each *breadth* across, that close a lane *right* and *left*
    metres from its centreline to its bounds: one on the centreline, then
    abutting outwards on each side while a piece stays within the bound, and
    one more against the bound where a gap is left, overlapping the last."""
    offsets = [0.0]
    half = breadth / 2.0
    for edge, sign in ((left, 1.0), (right, -1.0)):
        reach = half  # how far out the pieces on this side cover
        step = 1
        while step * breadth + half <= edge + _FIT_M:
            offsets.append(sign * step * breadth)
            reach = step * breadth + half
            step += 1
        if reach < edge - _FIT_M:
            offsets.append(sign * (edge - half))
    return offsets


def _bound_distance(
    bound: "lanelet2.core.ConstLineString3d", centre: "lanelet2.core.BasicPoint2d"
) -> float:
    """How far (m) *centre* is off *bound*; the arc coordinates' distance is
    signed."""
    return abs(
        float(
            lanelet2.geometry.toArcCoordinates(
                lanelet2.geometry.to2D(bound), centre
            ).distance
        )
    )


def _lane_width(lanelet: "ConstLanelet", s: float) -> float:
    """The width (m) of *lanelet* at *s*, between its bounds."""
    x, y = _point_at(_centreline(lanelet), s)
    centre = lanelet2.core.BasicPoint2d(x, y)
    width = _bound_distance(lanelet.leftBound, centre) + _bound_distance(
        lanelet.rightBound, centre
    )
    if not math.isfinite(width) or width <= 0.0:
        return _DEFAULT_LANE_WIDTH_M
    return width
