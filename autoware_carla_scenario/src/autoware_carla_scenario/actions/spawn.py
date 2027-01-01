"""Put something into the scene mid-run -- the counterpart of :mod:`.despawn`.

**A declared road user.**  One transcribed from a recording enters the scene
somewhere -- turns in, comes into the sensors' range -- while a run is under
way.  A declarative scenario declares such an entity without spawning it
(``spawn.hidden``: registered, so it can be named, but ``pending``, with no
place and no actor in CARLA, its box read at setup), and
:class:`SpawnAction` spawns it on its place, cleared for that box, facing its
heading, at a speed, then tells its traffic backend it is there
(:meth:`~..traffic.base.TrafficBackend.entered`), kept off autopilot.  A
hand-written scenario may still spawn one out of the world itself (parked
under the map, its physics off, its traffic backend kept off it), and the
action brings that actor in the same way.  What then drives it -- typically
its :class:`~.routing.RoutingAction`, triggered on this action completing (an
``action_state`` condition on it) -- takes it from there.

**A prop** (``static.prop.*``: a cone, a barrier, a sign, a box) is part of
the environment, not an entity: nothing drives it and nothing asks where it
is, so it is kept by *name* in this module rather than in the entity registry,
spawned when the action fires, and removed by name
(:class:`~.despawn.DespawnAction` with *name*, or :func:`remove_prop`).  The
runner takes every prop away (:func:`clear_props`) when a run ends and before
the next one starts, as it clears the entities.  (PropAction until 1.0.)

**Its place** is written in any frame a trajectory vertex takes
(:data:`~..trajectory.model.TrajectoryPosition`: CARLA's, Lanelet2's,
OpenDRIVE's, Autoware's ``map``, relative to an entity's lane, or along the
ego's route), or in another entity's own frame
(:class:`~..trajectory.relative_to.RelativeObjectPose`, a card's
``relative_to``).  Whether to wait for the place to be clear is the trigger's to
say (a ``place_clear`` condition on the same place).  If a road user stands
there all the same when it fires -- the trigger gave up waiting -- the thing is
put on the nearest clear place up to *shift_max* metres on along its lane (a
Lanelet2 place), or where it was due with none, saying what stood there.  Two
things put on one place on the same tick do not both land there: each claims
its place for the frame (:func:`~autoware_carla_scenario.utils.clearance.claim_spot`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Union

from ..enum_settings import bool_setting
from ..conditions.base import BaseCondition
from ..conditions.entity_existence import ReferencePoses
from ..constants import EGO_ROLE_NAME
from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ..entity_role import EntityRole, canonical_role_name, resolve_selected
from ..seed import check_whole_number
from ..value_text import shown
from ..trajectory.model import (
    MapPose,
    RelativeLanePose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
    TrajectoryVertex,
    near_side_to_centre,
    placed_against_entity,
)
from ..route.active import lane_place
from ..trajectory.relative_to import (
    RelativeObjectPose,
    check_relative_to,
    in_frame_of,
    placed_against_itself,
)
from ..trajectory.gap import Box, actor_box, has_gap, settle_gap_in_run
from ..trajectory.resolve import (
    heading_without_yaw,
    resolve_along_lane,
    resolve_position,
    road_height,
    road_height_near,
)
from ..utils.clearance import HIDDEN_BELOW_M
from .base import BaseAction, TickTiming
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..entity.pedestrian_entity import PedestrianEntity
    from ..entity.vehicle_entity import VehicleEntity

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_PROP_BLUEPRINT",
    "SHIFT_STEP_M",
    "SpawnAction",
    "check_prop_blueprint",
    "clear_props",
    "prop_name",
    "remove_prop",
    "standing_props",
]

#: The prop a :class:`SpawnAction` adds when no blueprint is given.
DEFAULT_PROP_BLUEPRINT = "static.prop.constructioncone"


def check_prop_blueprint(label: str, blueprint: object) -> None:
    """Refuse a prop *blueprint* that is not one ``static.prop.*`` id.

    Raises:
        ValueError: A blueprint of another family (a vehicle, a walker), or a
            glob (``*``, ``?``, ``[``), naming *label* (#3298).
    """
    if (
        not isinstance(blueprint, str)
        or not blueprint.startswith("static.prop.")
        or any(char in blueprint for char in "*?[")
    ):
        raise ValueError(
            f"{label}: a prop's blueprint must be one CARLA prop id "
            f"(static.prop.*, no wildcards), not {shown(blueprint)}"
        )


#: Metres apart the places on along its lane a spawn whose place is taken
#: tries.
SHIFT_STEP_M: float = 2.0
#: Metres a prop on the road surface is raised, so CARLA does not refuse it
#: as colliding with the ground.
_LIFT_M = 0.05
#: Half the size (m) a prop is taken to have where its place is looked at,
#: centred on its origin: not spawned yet, it has no bounding box (nor its
#: offset) to read -- a CARLA blueprint carries none.
_PROP_HALF_M = 0.5
#: The braking (m/s²) a place entered at speed has to leave room ahead for.
_ENTRY_BRAKING_MPS2 = 4.0
#: The room (m) a vehicle entering at speed keeps beyond that.
_ENTRY_GAP_M = 2.0
#: What was brought in, by actor id: the frame and the speed (m/s) it
#: entered at (_speed_ahead).
_ENTERED: dict[int, tuple[int, float]] = {}
#: How deep (m) under the map a hidden entity is parked (``HIDDEN_DEPTH_M``):
#: an entity of a scenario that declares no spawn for it
#: (:meth:`SpawnAction.declare_spawn`) is brought in this far above where it
#: waits -- only while it is parked there (below ``HIDDEN_BELOW_M``), never
#: from where it stands in the scene (#3456).
_PARKED_DEPTH_M: float = 500.0
#: Where an entity was brought in, by ``(world id, role name)``: the frame and
#: the CARLA pose it was put at.  A client sees an actor's new transform only
#: from the next tick on, so a place written against it on the same frame
#: (another spawn of the same phase) is placed against this
#: (:class:`_BroughtInReferences`).  Put again on that frame (a ``POSITION``
#: trajectory), it is replaced (:func:`note_brought_in`); hidden or despawned
#: again, it is forgotten (:func:`forget_brought_in`).
_BROUGHT_IN: dict[tuple[int, str], tuple[int, CarlaWorldPose]] = {}

#: The props standing now, by name.
_STANDING: dict[str, "carla.Actor"] = {}
#: The ``(length, width)`` (m) a pending entity's place is cleared for when
#: its box could not be read before the clock started.
_PENDING_SIZE_M: dict[str, tuple[float, float]] = {
    "vehicle": (4.8, 2.0),
    "walker": (0.7, 0.7),
}
#: Metres above its place a pending entity is spawned, before it is put on it.
_PENDING_LIFT_M: float = 0.5


def standing_props() -> list[str]:
    """The names of the props standing now."""
    return list(_STANDING.keys())


def standing_prop(name: str) -> Optional["carla.Actor"]:
    """The actor of the prop *name* standing now; ``None`` for none."""
    return _STANDING.get(name)


def prop_name(actor_id: int) -> Optional[str]:
    """The name of the standing prop whose actor is *actor_id*; ``None`` for
    one no :class:`SpawnAction` added (or one taken away since)."""
    for name, actor in _STANDING.items():
        if actor.id == actor_id:
            return name
    return None


def remove_prop(name: str) -> bool:
    """Destroy the prop *name*; whether there was one."""
    if name not in _STANDING:
        return False
    actor = _STANDING.pop(name)
    try:
        actor.destroy()
    except RuntimeError:
        pass  # gone with the world already
    return True


def clear_props() -> None:
    """Take every prop away.  Called by the runner when a run ends and before
    the next starts: a batch runs several scenarios against one world."""
    for name in list(_STANDING.keys()):
        remove_prop(name)
    _BROUGHT_IN.clear()
    # The entry speeds too: written on every spawn, by an actor id the next
    # run's world may reuse, and nothing else forgets them (#1599).
    _ENTERED.clear()


def _brought_in_key(world_id: int, role: str) -> tuple[int, str]:
    """The key of :data:`_BROUGHT_IN` for *role* in the world *world_id*:
    a selector (``selector:<id>``) by the entity it picked this tick, so a
    move recorded through one and a place read through the other meet."""
    return world_id, resolve_selected(role)


def note_brought_in(world: "carla.World", role: str, pose: CarlaWorldPose) -> None:
    """Record that *role* was put at the CARLA *pose* on this frame: a place
    written against it on the same frame reads it there
    (:class:`_BroughtInReferences`), the world showing the new pose only from
    the next tick on.  Called by every path that teleports an entity into the
    scene or moves one in it (a SpawnAction, a TeleportAction, a
    ``POSITION``-mode trajectory); nothing is
    recorded where the frame cannot be read."""
    frame = _frame(world)
    if frame >= 0:
        _BROUGHT_IN[_brought_in_key(_world_id(world), role)] = (frame, pose)


def forget_brought_in(world: "carla.World", role: str) -> None:
    """Forget where *role* was put on this frame (:func:`note_brought_in`), if
    it was: hidden again, despawned or taken away since, it is no longer there,
    so a place written against it reads it as the world shows it (absent).
    Called by every path that hides, despawns or removes an entity -- a road
    user or a prop entity."""
    key = _brought_in_key(_world_id(world), role)
    if key in _BROUGHT_IN:
        _BROUGHT_IN.pop(key)


def _frame(world: "carla.World") -> int:
    """The world's frame now, or ``-1`` where it cannot be read."""
    try:
        return int(world.get_snapshot().frame)
    except (AttributeError, RuntimeError):
        return -1


def _world_id(world: "carla.World") -> int:
    """The world's id, or ``-1`` where it has none (a test double)."""
    try:
        return int(world.id)
    except AttributeError:
        return -1


class _BroughtInReferences:
    """The reference poses a spawn's place is resolved against: an entity
    brought in on this very frame where it was put (:data:`_BROUGHT_IN`; the
    world still shows it parked under the map), any other where it is now if
    it is in the scene (:class:`~..conditions.entity_existence.ReferencePoses`
    with ``present_only``)."""

    # Declared for the static check (docs/typecheck.md).
    _world_id: int
    _frame: int
    _present: ReferencePoses

    def __init__(self, world: "carla.World") -> None:
        self._world_id = _world_id(world)
        self._frame = _frame(world)
        self._present = ReferencePoses(world, present_only=True)

    def pose(self, entity_ref: Optional[Union[EntityRole, str]]) -> CarlaWorldPose:
        """Where *entity_ref* is now (:meth:`ReferencePoses.pose`)."""
        if entity_ref is not None and self._frame >= 0:
            key = _brought_in_key(self._world_id, str(entity_ref))
            if key in _BROUGHT_IN:
                frame, put = _BROUGHT_IN[key]
                if frame == self._frame:
                    return put
        return self._present.pose(entity_ref)


class SpawnAction(BaseAction):
    """Bring a vehicle or pedestrian spawned out of the world into the scene
    (not the ego), or add the prop *name*.

    Args:
        entity_name: ``role_name`` of the vehicle or pedestrian; or give
            *name*, for a prop.
        condition: When it enters; ``None`` at once.
        timing: Tick phase.
        label: Human-readable identifier.
        once: Whether it fires at most once (the default).
        position: Its place, in any frame a trajectory vertex takes; its
            heading is the position's (a Lanelet2 pose's is along its lane
            turned by its ``heading``; one with none faces along the lane it
            is on -- a :class:`~..trajectory.model.RelativeLanePose` or a
            route pose -- and 0 where it is on none); or a
            :class:`~..trajectory.relative_to.RelativeObjectPose`, in another
            entity's frame, facing its heading turned by its ``yaw``, on the
            road surface under it.  A place written
            against an entity (a ``RelativeLanePose``'s or a
            ``RelativeObjectPose``'s ``entity_ref``, never the entity
            spawned; the ego, for a route pose without an ``anchor``) is
            placed against
            where that entity stands when the action fires -- or, brought in
            by a SpawnAction on that very frame (which the world shows only
            from the next tick on), where it was put; while it is not in the
            scene (not spawned yet, gone, or spawned hidden and parked under
            the map, and not brought in on this frame) the place cannot be
            resolved (said): an entity is brought in where it was declared
            (on a repeating spawn's later fire, one in the scene is left
            where it stands), a prop is not added.  An entity's
            ``None`` (or a Lanelet2 pose on lanelet 0 or less, what a card
            leaves empty): where it was declared to spawn
            (:meth:`declare_spawn`), through the same clearance check --
            or, in a scenario that declares none, right above where it
            waits under the map; one in the scene already (not parked
            under the map, or brought in on this frame) is left where it
            stands (said once a run per action, as a warning unless this
            action brought it in: a repeating spawn's later fires, which
            leave it there with a declared spawn too, #3491).  A
            prop needs one.
        shift_max: How far (m) on along its lane (a Lanelet2 place, or a
            route pose on a lane counted from an anchor) it may be
            put instead, at the nearest place clear of road users, when its
            place is taken as it fires; 0 (the default) puts it there all the
            same, and a prop is not looked at then.
        length: The length (m) of the place it needs, along its heading, where
            its actor's outline does not say it -- a bicycle ridden by a
            walker mesh; 0 (the default): its actor's bounding box.
        width: Its width (m), likewise.
        lanes: The lanelets, in order, a shift runs along -- the way its
            route goes on from its place; it goes no further than their last.
            Empty (the default): on along the lane, the straightest way where
            it branches.
        speed: The speed (m/s) an entity enters at, along its heading.
        name: A prop's name; a :class:`~.despawn.DespawnAction` removes it by
            this name.  One standing already of that name is replaced.
        blueprint: The CARLA prop it is: one ``static.prop.*`` id.
        on_ground: Stand a prop on the road surface under it, rather than at
            the position's own height.
        actor_prop: The ``static.prop.*`` blueprint the entity is, when it
            is a prop (a document's ``kind: prop`` entity): it is put in as a
            prop of that blueprint, named and spawned under *entity_name*
            (its ``role_name``), which a condition names it by -- at this
            action's place, or, with none of its own (or one that cannot be
            resolved), where it was declared to spawn
            (:meth:`declare_spawn`).  A :class:`~.despawn.DespawnAction`
            given it too takes it away.  ``None`` (the default): a road
            user, or a prop by *name*.

    Raises:
        ValueError: For the ego (``"Ego"``, or ``"ego"`` or ``"hero"`` in any
            case), which is in the scene from the start; for neither or both
            of *entity_name* and *name* (a blank one is none); a prop with
            no *position*, or one on lanelet 0 or less; a negative,
            non-finite or boolean *shift_max*, *speed*, *length* or *width*;
            a place relative to the entity spawned itself; a prop
            *blueprint* or *actor_prop* that is not one
            ``static.prop.*`` id (a glob, a vehicle, a walker); an
            *actor_prop* with no *entity_name*; *lanes* that are not lanelet ids above 0
            (a string, a boolean, a fraction) (#3298).  A scenario with a
            prop whose *blueprint* the server does not have is refused at
            setup (:meth:`required_blueprints`; docs/adversity.md).
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    # A Spawn card's prop's own name; "" for an entity (a prop entity too).
    _name: str
    # The static.prop.* blueprint of a prop entity (actor_prop); None else.
    _actor_prop: Optional[str]
    # The position, held as a vertex.
    _at: Optional[TrajectoryVertex]
    # A place in another entity's frame, resolved as it fires (no vertex).
    _relative_object: Optional[RelativeObjectPose]
    _shift_max: float
    _speed: float
    _given_speed: float
    _blueprint: str
    _on_ground: bool
    _ahead: float
    _length: float
    _width: float
    _lanes: list[int]
    _spawned: list[tuple[str, int]]
    _declared_given: bool
    _declared: Optional[TrajectoryVertex]
    _declared_lane: Optional[Lanelet2Pose]
    # Whether it was said this run that the entity stands in the scene already.
    _said_in_scene: bool
    # The actor ids this action brought in this run.
    _brought: set[int]
    _refused: Optional[str]

    def __init__(
        self,
        entity_name: Optional[Union[EntityRole, str]] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "spawn",
        once: bool = True,
        position: Optional[
            Union[
                CarlaWorldPose,
                Lanelet2Pose,
                OpenDrivePose,
                MapPose,
                RelativeLanePose,
                RelativeObjectPose,
                RouteLanePose,
                RouteOppositePose,
                RouteCrossingPose,
                RouteCrosswalkPose,
                RouteRoadsidePose,
            ]
        ] = None,
        shift_max: float = 0.0,
        speed: float = 0.0,
        name: Optional[str] = None,
        blueprint: str = DEFAULT_PROP_BLUEPRINT,
        on_ground: bool = True,
        lanes: Optional[Sequence[int]] = (),
        length: float = 0.0,
        width: float = 0.0,
        actor_prop: Optional[str] = None,
    ) -> None:
        # A blank name (what a card's empty text field may hold) is none.
        prop_name = ""
        if name is not None:
            given_name: str = name
            if given_name.strip() != "":
                prop_name = given_name
        # So is a blank entity name: no entity has it, so it would bring in
        # nothing and say so only when it fires (#3797).
        role = "" if entity_name is None else str(entity_name)
        if role.strip() == "":
            role = ""
        if (role == "") == (prop_name == ""):
            raise ValueError(
                f"{label}: spawn an entity or a prop (a name), one of the two"
            )
        if actor_prop is not None:
            if role == "":
                raise ValueError(f"{label}: a prop entity is put in by its role")
            check_prop_blueprint(label, actor_prop)
            blueprint = actor_prop
        # As the lookups read it: "ego" and "hero", in any case, are the ego
        # too (#2273).
        if role != "" and canonical_role_name(role) == str(EGO_ROLE_NAME):
            raise ValueError(f"{label}: the ego is in the scene from the start")
        if role == "" and position is None:
            raise ValueError(f"{label}: adding prop '{prop_name}' needs a position")
        check_relative_to(label, role, position)
        # NaN passes `< 0.0` and would reach the placement and the speed.  A
        # boolean is refused too: True would be read as 1 m or 1 m/s (#2532).
        if isinstance(shift_max, bool) or not is_finite(shift_max) or shift_max < 0.0:
            raise ValueError(
                f"{label}: shift_max must be finite and not negative, "
                f"not {shown(shift_max)}"
            )
        if isinstance(speed, bool) or not is_finite(speed) or speed < 0.0:
            raise ValueError(
                f"{label}: speed must be finite and not negative, not {shown(speed)}"
            )
        if isinstance(length, bool) or not is_finite(length) or length < 0.0:
            raise ValueError(
                f"{label}: length must be finite and not negative, not {shown(length)}"
            )
        if isinstance(width, bool) or not is_finite(width) or width < 0.0:
            raise ValueError(
                f"{label}: width must be finite and not negative, not {shown(width)}"
            )
        # A prop's blueprint is the one prop it names: as a glob, "*" took
        # whichever blueprint the library listed first, and a vehicle or a
        # walker stood as a prop no condition could name (#3298).
        if role == "":
            check_prop_blueprint(label, blueprint)
        # A string was iterated one character a lanelet, True read as lanelet
        # 1 and 2.7 as 2 (#3298).
        given_lanes: list[int] = []
        if lanes is not None:
            if isinstance(lanes, (str, bytes)) or not hasattr(lanes, "__iter__"):
                raise ValueError(
                    f"{label}: lanes must be a list of lanelet ids, not {shown(lanes)}"
                )
            for index, lanelet in enumerate(lanes):
                lane_id = check_whole_number(f"{label}: lanes[{index}]", lanelet)
                if lane_id <= 0:
                    raise ValueError(
                        f"{label}: lanes[{index}] must be a lanelet id above 0, "
                        f"not {lane_id}"
                    )
                given_lanes.append(lane_id)
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        self._entity_name = role
        self._name = prop_name
        self._actor_prop = actor_prop
        at: Optional[TrajectoryVertex] = None
        self._relative_object = None
        if isinstance(position, RelativeObjectPose):
            self._relative_object = position
        elif position is not None:
            at = TrajectoryVertex(position)
            if role == "":
                placed: TrajectoryVertex = at
                where = placed.position
                if isinstance(where, Lanelet2Pose):
                    on_lane: Lanelet2Pose = where
                    if int(on_lane.lanelet_id) <= 0:
                        # An entity's "where it was declared to spawn": a
                        # prop has no such place, and would never be added.
                        raise ValueError(
                            f"{label}: adding prop '{prop_name}' needs a "
                            f"lanelet (got {int(on_lane.lanelet_id)}) or a "
                            "route pose"
                        )
        self._at = at
        self._shift_max = float(shift_max)
        self._speed = float(speed)
        # As given: a run may slow the entry behind a slower road user.
        self._given_speed = self._speed
        self._blueprint = blueprint
        self._on_ground = bool_setting("on_ground", on_ground)
        self._ahead = 0.0
        self._length = float(length)
        self._width = float(width)
        # A card leaves the list empty (None): no lanes.
        self._lanes = given_lanes
        self._spawned = []
        self._declared_given = False
        self._declared = None
        self._declared_lane = None
        self._said_in_scene = False
        self._brought = set()
        self._refused = None

    @property
    def entity_name(self) -> str:
        """``role_name`` of the entity brought in (a prop entity's too);
        ``""`` for a prop by name."""
        return self._entity_name

    @property
    def _prop_name(self) -> str:
        """The name the prop it puts in stands under: a Spawn card's prop's
        own, or a prop entity's role (*actor_prop*); ``""`` for a road user."""
        if self._actor_prop is not None:
            return self._entity_name
        return self._name

    def declare_spawn(
        self, pose: Optional[CarlaWorldPose], lane: Optional[Lanelet2Pose] = None
    ) -> None:
        """Say where the entity was declared to spawn: the CARLA *pose* it is
        brought in at with no place of its own (or one that cannot be
        resolved) -- on a later fire of a repeating spawn, only once it is
        parked under the map again (one in the scene is left where it
        stands) -- through the clearance check its own place would go
        through, shifted along *lane* (its Lanelet2 spawn) within
        *shift_max* where that is taken.  ``None``: it has no such place (a
        spawn on lanelet 0 or less), and with no place of its own it is not
        brought in (said).  Not called: right above where it waits under
        the map, as a hand-written scenario hides it."""
        self._declared_given = True
        if pose is None:
            self._declared = None
        else:
            declared: CarlaWorldPose = pose
            self._declared = TrajectoryVertex(declared)
        self._declared_lane = lane

    def reset(self) -> None:
        """Enter at the speed given again (:meth:`BaseAction.reset`): an
        earlier run may have slowed it behind a road user of its own."""
        super().reset()
        self._speed = self._given_speed
        self._ahead = 0.0
        self._spawned = []
        self._said_in_scene = False
        self._brought = set()
        self._refused = None

    def take_spawns(self) -> list[tuple[str, int]]:
        """The ``(role, actor id)`` brought in since the last call, for the log."""
        out = self._spawned
        self._spawned = []
        return out

    def required_blueprints(self) -> Mapping[str, frozenset[str]]:
        """A prop's blueprint, which the server must have; an entity's is
        its own entity's to check."""
        if not self._prop_name:
            return {}
        return {self.label: frozenset({self._blueprint})}

    def execute(self, world: "carla.World") -> None:
        """Bring the entity in, or add the prop; a once-only spawn that
        leaves its road user or prop out of the scene is :attr:`refused`."""
        if self.apply(world) or not self._once or self._in_scene(world):
            return
        what = f"prop '{self._name}'" if self._prop_name else f"'{self._entity_name}'"
        self._refused = f"{self.label}: {what} was not brought into the scene"

    @property
    def refused(self) -> Optional[str]:
        """What a once-only spawn that fired could not bring into the scene
        (its road user, still out of it or parked under the map, or its prop:
        CARLA refused it, or it had no place), said; ``None`` while nothing
        is.  The scenario it belongs to was not set up
        (:class:`~..conditions.spawn_refused.SpawnRefusedCondition`)."""
        return self._refused

    def _in_scene(self, world: "carla.World") -> bool:
        """Whether the entity this spawn brings in stands in the scene: a
        prop it did not add is not."""
        if self._prop_name:
            return False
        from ._trajectory_run import _entity_actor  # noqa: PLC0415

        actor = _entity_actor(self._entity_name)
        if actor is None:
            return False
        found: "carla.Actor" = actor
        return not self._parked(world, float(found.get_transform().location.z))

    def apply(
        self,
        world: "carla.World",
        library: Optional["carla.BlueprintLibrary"] = None,
        ground: Optional[Callable[[float, float, float], Optional[float]]] = None,
        prop: Optional["carla.ActorBlueprint"] = None,
    ) -> bool:
        """Spawn now; whether it was done.

        For an action built on this one, which applies it itself rather than
        registering it, and may place many props in one tick: *library* is
        the world's blueprint library and *ground* the road height under a
        point, read near a hint height
        (:func:`~..trajectory.resolve.road_height`), and *prop* the prop's
        blueprint found in it, fetched once for them all.
        """
        if self._prop_name:
            return self._add_prop(world, library, ground, prop)
        return self._bring_in(world)

    # -- a declared road user ------------------------------------------------

    def _bring_in(self, world: "carla.World") -> bool:
        from ._trajectory_run import _entity_actor  # noqa: PLC0415

        actor = _entity_actor(self._entity_name)
        if actor is None:
            pending = _pending_entity(self._entity_name)
            if pending is not None:
                return self._bring_in_pending(world, pending)
            # A repeating spawn fires on every tick its trigger holds: said
            # once a run, not on each of them (#2430).
            if self._report_missing():
                logger.warning(
                    "%s: '%s' is not in the world", self.label, self._entity_name
                )
            return False
        found: "carla.Actor" = actor
        from ._trajectory_run import _is_walker  # noqa: PLC0415

        extent = found.bounding_box.extent
        place = self._entry_place(
            world,
            int(found.id),
            2.0 * float(extent.x),
            2.0 * float(extent.y),
            walker=_is_walker(found),
            found=found,
            # Read only for a place written by its gap to another's box.
            box=actor_box(found) if self._placed_by_gap() else None,
        )
        if place is None:
            if self._declared_given:
                # A repeating spawn's later fire on the entity it brought in,
                # in the scene since: left where it stands (#3491).
                if int(found.id) in self._brought:
                    standing = found.get_transform()
                    z = float(standing.location.z)
                    if not self._parked(world, z):
                        self._say_in_scene(int(found.id), z)
                return False
            # Not declared (a hand-written scenario's): right above where
            # it waits under the map -- if it waits there.  One in the scene
            # (never hidden, or brought in already: a repeating spawn's
            # second fire) was lifted 500 m and fell (#3456).
            standing = found.get_transform()
            if not self._parked(world, float(standing.location.z)):
                self._say_in_scene(int(found.id), float(standing.location.z))
                return False
            place = (
                standing.location.x,
                standing.location.y,
                standing.location.z + _PARKED_DEPTH_M,
                standing.rotation.yaw,
            )
        self._enter(world, found, place)
        return True

    def _say_in_scene(self, actor_id: int, z: float) -> None:
        """Say, once a run, that the entity stands in the scene at height
        *z* and is left there: a warning, unless this action brought it in
        (a repeating spawn firing again, the normal case: debug)."""
        if self._said_in_scene:
            return
        self._said_in_scene = True
        why = "it has no place of its own"
        if self._has_own_place():
            why = "its own place could not be resolved or was taken"
        level = logging.DEBUG if actor_id in self._brought else logging.WARNING
        logger.log(
            level,
            "%s: '%s' is not brought in: it stands in the scene already "
            "(z=%.1f), not parked under the map, and %s; left where it stands",
            self.label,
            self._entity_name,
            z,
            why,
        )

    def _parked(self, world: "carla.World", z: float) -> bool:
        """Whether the entity's actor, standing at height *z*, is parked
        under the map: below ``HIDDEN_BELOW_M`` -- the one definition every
        reader of the world shares (#2191) -- and not brought in on this
        frame, which the world shows only from the next tick on."""
        if z >= HIDDEN_BELOW_M:
            return False
        frame = _frame(world)
        if frame < 0:
            return True
        key = _brought_in_key(_world_id(world), self._entity_name)
        if key not in _BROUGHT_IN:
            return True
        put_frame, _put_pose = _BROUGHT_IN[key]
        return put_frame != frame

    def _bring_in_pending(
        self, world: "carla.World", entity: "Union[VehicleEntity, PedestrianEntity]"
    ) -> bool:
        """Spawn the entity declared but not spawned yet (``pending``) on
        its place -- its own, or else where it was declared to spawn --
        cleared for the box read before the clock started; ``False`` with
        no place, or one CARLA refuses (said: it stays pending, and a
        repeating spawn tries again)."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        from ..entity.pedestrian_entity import PedestrianEntity  # noqa: PLC0415

        walker = isinstance(entity, PedestrianEntity)
        length, width = _PENDING_SIZE_M["walker" if walker else "vehicle"]
        size = entity.deferred_size
        box: Optional[Box] = None
        if size is not None:
            length, width = size
            if self._placed_by_gap():
                # The box of the blueprint it spawns as, read before the clock
                # started: what a gap is measured to (trajectory.gap).
                cx, cy = (0.0, 0.0)
                if entity.deferred_centre is not None:
                    cx, cy = entity.deferred_centre
                box = Box(length / 2.0, width / 2.0, cx, cy)
        # Where its box sits off its origin (a car's about 1.3 m ahead, #4367):
        # the rectangle its place is cleared and claimed for, as an actor's
        # in the world is (#884).  A walker's is taken at its origin.
        offset: Optional[tuple[float, float]] = None
        if not walker:
            offset = entity.deferred_centre
        place = self._entry_place(
            world, -1, length, width, walker=walker, box=box, offset=offset
        )
        if place is None:
            if not self._declared_given:
                logger.warning(
                    "%s: '%s' is not brought in: it has no place",
                    self.label,
                    self._entity_name,
                )
            return False
        x, y, z, yaw = place
        # Spawned a little above its place, clear of the road's mesh, then
        # put on it (_put).
        spot = carla.Transform(
            carla.Location(x=x, y=y, z=z + _PENDING_LIFT_M), carla.Rotation(yaw=yaw)
        )
        actor = entity.spawn_deferred(world, spot)
        if actor is None:
            logger.warning(
                "%s: CARLA refused to spawn '%s' at (%.1f, %.1f)",
                self.label,
                self._entity_name,
                x,
                y,
            )
            return False
        spawned: "carla.Actor" = actor
        entity.enter_traffic(world)
        self._enter(world, spawned, place)
        return True

    def _entry_place(
        self,
        world: "carla.World",
        actor_id: int,
        length: float,
        width: float,
        *,
        walker: bool,
        found: Optional["carla.Actor"] = None,
        box: Optional[Box] = None,
        offset: Optional[tuple[float, float]] = None,
    ) -> Optional[tuple[float, float, float, float]]:
        """Where to put a road user *length* x *width* (the action's own
        ``length`` / ``width`` where given) entering at the speed given,
        with the room to stop ahead of it clear: its place, or -- with none,
        when a spawn was declared for it -- where it was declared to spawn;
        ``None`` when there is neither (said where a declared spawn was
        expected) or it is taken beyond *shift_max*.  *actor_id* is its
        actor's (``-1``: none yet); *found* its actor where it has one: once
        this action brought it in this run, it goes back where it was
        declared only while it is parked under the map again -- a repeating
        spawn's later fire leaves it where it stands in the scene (#3491).
        *box* is its bounding box as spawned (``None``: not known), which a
        place written by its ``gap`` to another's box is settled for
        (:mod:`~..trajectory.gap`).  *offset* is where its box's centre is
        off its origin, forward and to the right (m), for one with no actor
        yet (``None``: at its origin; an actor's is read from it): the
        rectangle cleared, the room to stop ahead of it and the place
        claimed are its box's (#4367)."""
        # At the speed given, each time it is brought in: an earlier fire of a
        # repeating spawn may have slowed it behind a road user (#2597).
        self._speed = self._given_speed
        # Entering at speed, it needs the room to stop ahead of it clear too
        # (a car put 0.3 m behind a slower one ran into it).
        self._ahead = self._speed * self._speed / (2.0 * _ENTRY_BRAKING_MPS2)
        if self._speed > 0.0 and not walker:
            self._ahead += _ENTRY_GAP_M
        half_length = (self._length if self._length > 0.0 else length) / 2.0
        half_width = (self._width if self._width > 0.0 else width) / 2.0
        place = self._place(
            world, actor_id, half_length, half_width, box, offset=offset
        )
        if place is not None or not self._declared_given:
            return place
        if found is not None:
            actor: "carla.Actor" = found
            if int(actor.id) in self._brought and not self._parked(
                world, float(actor.get_transform().location.z)
            ):
                return None
        # Where it was declared to spawn (#2014).
        declared = self._declared
        if declared is None:
            why = "it has no place of its own"
            if self._has_own_place():
                why = "its own place could not be resolved"
            logger.warning(
                "%s: '%s' is not brought in: %s, and no spawn was declared "
                "for it here (lanelet 0 or less, or one this map does not "
                "have)",
                self.label,
                self._entity_name,
                why,
            )
            return None
        at: TrajectoryVertex = declared
        return self._place_vertex(
            world,
            at,
            self._declared_lane,
            actor_id,
            half_length,
            half_width,
            box,
            offset=offset,
        )

    def _enter(
        self,
        world: "carla.World",
        found: "carla.Actor",
        place: tuple[float, float, float, float],
    ) -> None:
        """Put *found* on *place* at the speed given, and note it brought in."""
        x, y, z, yaw = place
        # Where it is put, as its next tick shows it: a walker stood on the
        # ground under the place and raised by half its height.
        put_z = _put(world, found, x, y, z, yaw, self._speed)
        _keep_entry_speed(found, self._speed)
        frame = _frame(world)
        if frame >= 0:
            _ENTERED[int(found.id)] = (frame, self._speed)
        # Read by a place written against it on this frame: the world shows
        # where it is put only from the next tick on.
        note_brought_in(world, self._entity_name, CarlaWorldPose(x, y, put_z, yaw=yaw))
        self._spawned.append((self._entity_name, int(found.id)))
        self._brought.add(int(found.id))
        logger.info(
            "%s: '%s' spawned at (%.1f, %.1f) at %.1f m/s",
            self.label,
            self._entity_name,
            x,
            y,
            self._speed,
        )

    def _placed_by_gap(self) -> bool:
        """Whether its place of its own is written by its ``gap`` to
        another's box (:mod:`~..trajectory.gap`)."""
        vertex = self._at
        if vertex is None:
            return False
        at: TrajectoryVertex = vertex
        return has_gap(at.position)

    def _has_own_place(self) -> bool:
        """Whether it was given a place of its own: not none, nor a Lanelet2
        pose on lanelet 0 or less (an entity's declared spawn)."""
        vertex = self._at
        if vertex is None:
            return self._relative_object is not None
        at: TrajectoryVertex = vertex
        position = at.position
        if isinstance(position, Lanelet2Pose):
            given: Lanelet2Pose = position
            return int(given.lanelet_id) > 0
        return True

    # -- a prop --------------------------------------------------------------

    def _add_prop(
        self,
        world: "carla.World",
        library: Optional["carla.BlueprintLibrary"],
        ground: Optional[Callable[[float, float, float], Optional[float]]],
        prop: Optional["carla.ActorBlueprint"],
    ) -> bool:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        if prop is None:
            blueprints = world.get_blueprint_library() if library is None else library
            found = blueprints.filter(self._blueprint)
            if len(found) == 0:
                # Refused at setup (required_blueprints); an action applied
                # by hand is not checked there.
                logger.warning("%s: CARLA has no prop %r", self.label, self._blueprint)
                return False
            prop = found[0]
        name = self._prop_name
        place = self._place(world, -1, _PROP_HALF_M, _PROP_HALF_M)
        declared = self._declared
        if place is None and self._actor_prop is not None and declared is not None:
            # A prop entity: where it was declared to spawn, as an entity is.
            place = self._place_vertex(
                world, declared, self._declared_lane, -1, _PROP_HALF_M, _PROP_HALF_M
            )
        if place is None:
            if self._actor_prop is not None:
                logger.warning(
                    "%s: prop '%s' has no place to be put at", self.label, name
                )
            return False
        x, y, z, yaw = place
        height = z
        if self._on_ground:
            # Read near the place's own height, so that a prop on a road
            # under an overpass stays on that road (not the deck above).
            if ground is None:
                surface = road_height(world)(x, y, z)
            else:
                given: Callable[[float, float, float], Optional[float]] = ground
                surface = given(x, y, z)
            if surface is not None:
                height = float(surface) + _LIFT_M
        transform = carla.Transform(
            carla.Location(x=x, y=y, z=height), carla.Rotation(yaw=yaw)
        )
        if self._actor_prop is not None and prop.has_attribute("role_name"):
            # The role conditions find it by (a collision's target, a
            # distance), as they find a road user.
            prop.set_attribute("role_name", self._entity_name)
        # A name already standing is replaced; taken away first, as it may
        # stand on the very spot.
        remove_prop(name)
        actor = world.try_spawn_actor(prop, transform)
        if actor is None:
            if self._actor_prop is not None:
                # The one standing before (if any) was taken away above.
                forget_brought_in(world, self._entity_name)
            logger.warning(
                "%s: CARLA refused prop '%s' at (%.1f, %.1f)",
                self.label,
                name,
                x,
                y,
            )
            return False
        spawned: "carla.Actor" = actor
        _STANDING[name] = spawned
        if self._actor_prop is not None:
            # A prop entity, which a place may be written against: read where
            # it was put on this frame, as a road user brought in is.
            note_brought_in(
                world, self._entity_name, CarlaWorldPose(x, y, height, yaw=yaw)
            )
        logger.info(
            "%s: prop '%s' (%s) added at (%.1f, %.1f)",
            self.label,
            name,
            self._blueprint,
            x,
            y,
        )
        return True

    # -- the place -----------------------------------------------------------

    def _place(
        self,
        world: "carla.World",
        actor_id: int,
        half_length: float,
        half_width: float,
        box: Optional[Box] = None,
        *,
        offset: Optional[tuple[float, float]] = None,
    ) -> Optional[tuple[float, float, float, float]]:
        """CARLA ``(x, y, z, yaw)`` to put the thing at: its place, or the
        nearest clear one on along its lane within *shift_max* if that is
        taken (said either way); ``None`` with no place of its own (an
        entity's declared spawn) or one that cannot be resolved (said) --
        among them one written against an entity that is not in the scene
        (not spawned yet, gone, or spawned hidden and parked under the map,
        and not brought in on this frame: :class:`_BroughtInReferences`).
        A place written against an entity
        (:func:`~..trajectory.model.placed_against_entity`) with no ``yaw``
        faces along the lane it is placed on.  *offset*: the thing's box
        centre off its origin, with no actor yet (:meth:`_entry_place`)."""
        vertex = self._at
        written: object = self._relative_object
        if vertex is not None:
            written = vertex.position
        if placed_against_itself(self._entity_name, written):
            logger.warning(
                "%s: no place to spawn at: its reference picked '%s' itself "
                "this tick",
                self.label,
                self._entity_name,
            )
            return None
        if vertex is None:
            vertex = self._in_frame_vertex(world)
            if vertex is None:
                return None
        at: TrajectoryVertex = vertex
        position = at.position
        if isinstance(position, Lanelet2Pose):
            given: Lanelet2Pose = position
            if int(given.lanelet_id) <= 0:
                return None  # an entity's declared spawn
        return self._place_vertex(
            world, at, None, actor_id, half_length, half_width, box, offset=offset
        )

    def _in_frame_vertex(self, world: "carla.World") -> Optional[TrajectoryVertex]:
        """A place in another entity's frame (*relative_to*), resolved against
        where that entity is now (:class:`_BroughtInReferences`) as a CARLA
        pose on the road surface under it; ``None`` with no such place, or
        while that entity is not in the scene (said)."""
        relative = self._relative_object
        if relative is None:
            return None
        pose: RelativeObjectPose = relative
        reference = _BroughtInReferences(world)
        try:
            x, y, z, yaw = in_frame_of(pose, reference.pose(pose.entity_ref))
        except ValueError as exc:
            logger.warning("%s: no place to spawn at: %s", self.label, exc)
            return None
        ground = road_height_near(world, x, y, z)
        return TrajectoryVertex(CarlaWorldPose(x, y, ground, yaw=yaw))

    def _place_vertex(
        self,
        world: "carla.World",
        at: TrajectoryVertex,
        lane_given: Optional[Lanelet2Pose],
        actor_id: int,
        half_length: float,
        half_width: float,
        box: Optional[Box] = None,
        *,
        offset: Optional[tuple[float, float]] = None,
    ) -> Optional[tuple[float, float, float, float]]:
        """:meth:`_place` for the place *at*: shifted along *lane_given*
        where given, else along the lane *at* is on.  A roadside place
        written to the thing's near side is out by its half extent across
        the route (*half_length* x *half_width*, as it is spawned, #4288).
        A place written by its ``gap`` to another's box is settled for
        *box*, the thing's own bounding box as spawned, and the other's as
        it is (:func:`~..trajectory.gap.settle_gap_in_run`); with no *box*
        (a prop, whose box is known only once it is put) it is refused,
        said.  Every rectangle cleared and claimed is centred *offset* off
        the origin where given (:meth:`_entry_place`)."""
        position = at.position
        if isinstance(position, RouteRoadsidePose):
            roadside: RouteRoadsidePose = position
            position = near_side_to_centre(roadside, half_length, half_width)
        # An entity parked under the map (spawned hidden, not brought in yet)
        # is not in the scene: nothing is placed against it, as against one
        # not in the world -- unless brought in on this very frame, which the
        # world does not show yet: then where it was put.
        reference = _BroughtInReferences(world)
        if has_gap(position):
            if box is None:
                logger.warning(
                    "%s: no place to spawn at: a gap is measured to the box of "
                    "what is spawned, and its box is not known before it is put",
                    self.label,
                )
                return None
            own: Box = box
            try:
                position = settle_gap_in_run(position, reference.pose, own, world)
            except ValueError as exc:
                logger.warning("%s: no place to spawn at: %s", self.label, exc)
                return None
        try:
            if placed_against_entity(position):
                # Without a heading of its own, along the lane it is placed
                # on: no lane is looked up for it afterwards (lane_place).
                x0, y0, z0, yaw0 = resolve_along_lane(position, reference.pose)
            else:
                x0, y0, z0, yaw0 = resolve_position(position, reference.pose)
        except ValueError as exc:
            logger.warning("%s: no place to spawn at: %s", self.label, exc)
            return None
        # A place with no height of its own (a MapPose without z, a
        # crosswalk or roadside route pose) is on the road surface under it,
        # as a trajectory's vertex is (#3441).
        if z0 is None:
            due_z = road_height_near(world, x0, y0, _height_hint(position, reference))
        else:
            due_z = float(z0)
        due_yaw = 0.0
        if yaw0 is not None:
            due_yaw = float(yaw0)
        else:
            # No heading of its own (a route pose without a yaw): along the
            # lane it is on, else along the route or across the crosswalk --
            # as PlaceClearCondition faces it (heading_without_yaw).
            unstated = heading_without_yaw(position, reference.pose)
            if unstated is not None:
                due_yaw = float(unstated)
        due = (x0, y0, due_z, due_yaw)
        if self._shift_max <= 0.0 and self._prop_name:
            return due  # a prop not asked to look for a clear place
        x, y, z, yaw = due
        blocker = _taken(
            world,
            actor_id,
            x,
            y,
            yaw,
            half_length,
            half_width,
            self._ahead,
            z=z,
            offset=offset,
        )
        if blocker >= 0 and self._ahead > 0.0:
            beside = _taken(
                world, actor_id, x, y, yaw, half_length, half_width, z=z, offset=offset
            )
            if beside < 0:
                # Only the room to stop in is taken, by one ahead: shifted on
                # it would be put past that one (vehicle_135 past vehicle_117,
                # bicycle_89 past bicycle_87).  It keeps its place, entering
                # no faster than it can stop short of the one ahead as that
                # goes on.
                self._enter_behind(
                    world, actor_id, blocker, due, half_length, half_width, offset
                )
                blocker = -1
        if blocker < 0:
            self._claim(world, actor_id, due, half_length, half_width, offset)
            return due
        on_lane = lane_place(position)
        if lane_given is not None:
            on_lane = lane_given
        if on_lane is not None:
            lane: Lanelet2Pose = on_lane
            shift = SHIFT_STEP_M
            while shift <= self._shift_max + 1e-9:
                on = _along_lane(lane, shift, self._lanes)
                if on is None:
                    break
                further: Lanelet2Pose = on
                x1, y1, z1, yaw1 = resolve_position(further, reference.pose)
                if z1 is None:
                    there_z = road_height_near(world, x1, y1, due_z)
                else:
                    there_z = float(z1)
                there_yaw = 0.0
                if yaw1 is not None:
                    there_yaw = float(yaw1)
                there = (x1, y1, there_z, there_yaw)
                other = _taken(
                    world,
                    actor_id,
                    there[0],
                    there[1],
                    there[3],
                    half_length,
                    half_width,
                    self._ahead,
                    z=there[2],
                    offset=offset,
                )
                if other < 0:
                    logger.warning(
                        "%s: spawns %.0f m on along its lane: actor %d stands "
                        "where it was due",
                        self.label,
                        shift,
                        blocker,
                    )
                    self._claim(world, actor_id, there, half_length, half_width, offset)
                    return there
                shift += SHIFT_STEP_M
        logger.warning(
            "%s: spawns where it was due, on actor %d standing there (no clear "
            "place within %.0f m on along its lane)",
            self.label,
            blocker,
            self._shift_max,
        )
        self._claim(world, actor_id, due, half_length, half_width, offset)
        return due

    def _enter_behind(
        self,
        world: "carla.World",
        actor_id: int,
        blocker: int,
        due: tuple[float, float, float, float],
        half_length: float,
        half_width: float,
        offset: Optional[tuple[float, float]] = None,
    ) -> None:
        """Slow the entry speed until the room it needs behind *blocker* --
        to brake to *blocker*'s speed and the gap kept -- is clear (said),
        down to standing; measured from its box, *offset* off its origin
        where given (:meth:`_entry_place`)."""
        x, y, z, yaw = due
        braking = self._speed * self._speed / (2.0 * _ENTRY_BRAKING_MPS2)
        gap = max(self._ahead - braking, 0.0)
        ahead_speed = _speed_ahead(world, blocker, yaw)
        slower = 0.0
        for factor in (1.0, 0.75, 0.5, 0.25):
            trying = self._speed * factor
            room = max(trying * trying - ahead_speed * ahead_speed, 0.0)
            room = room / (2.0 * _ENTRY_BRAKING_MPS2) + gap
            taken = _taken(
                world,
                actor_id,
                x,
                y,
                yaw,
                half_length,
                half_width,
                room,
                z=z,
                offset=offset,
            )
            if taken < 0:
                slower = trying
                break
        if slower < self._speed:
            logger.info(
                "%s: enters at %.1f m/s, not %.1f: actor %d is %s ahead",
                self.label,
                slower,
                self._speed,
                blocker,
                "close" if ahead_speed <= 0.0 else f"{ahead_speed:.1f} m/s",
            )
            self._speed = slower

    def _claim(
        self,
        world: "carla.World",
        actor_id: int,
        place: tuple[float, float, float, float],
        half_length: float,
        half_width: float,
        offset: Optional[tuple[float, float]] = None,
    ) -> None:
        _hold(
            world,
            actor_id,
            place[0],
            place[1],
            place[3],
            half_length,
            half_width,
            z=place[2],
            offset=offset,
        )


def _height_hint(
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
    reference: _BroughtInReferences,
) -> float:
    """The height to read the road under *position* near, so that where
    roads are stacked the one read is the one the place is on.

    It matters only for a pose that resolves without a height of its own: a
    :class:`~..trajectory.model.MapPose` without ``z``, a
    :class:`~..trajectory.model.RouteCrosswalkPose` or a
    :class:`~..trajectory.model.RouteRoadsidePose`.  The rule: a
    :class:`~..trajectory.model.RelativeLanePose` reads near its
    ``entity_ref``'s height; a route pose (any ``Route*`` pose, with an
    ``anchor`` or without: each lies on the ego's route) near the ego's;
    any other near 0 -- and so does one whose entity cannot be read (not in
    the scene, or a ``RelativeLanePose`` without an ``entity_ref``)."""
    against: Optional[Union[EntityRole, str]] = None
    if isinstance(position, RelativeLanePose):
        relative: RelativeLanePose = position
        against = relative.entity_ref
    elif isinstance(
        position,
        (
            RouteLanePose,
            RouteOppositePose,
            RouteCrossingPose,
            RouteCrosswalkPose,
            RouteRoadsidePose,
        ),
    ):
        against = EGO_ROLE_NAME
    if against is None:
        return 0.0
    try:
        return float(reference.pose(against).z)
    except ValueError:
        return 0.0


def _along_lane(
    pose: Lanelet2Pose, distance: float, lanes: Optional[list[int]] = None
) -> Optional[Lanelet2Pose]:
    """*pose* moved *distance* m on along *lanes* (in order, from the one it
    is on) -- or, with none, along its lane -- or ``None`` where they end
    first."""
    from ..coordinate import lanelet_length  # noqa: PLC0415
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..trajectory.relative_lane import advance_along_lane  # noqa: PLC0415

    if lanes:
        given: list[int] = lanes
        if int(pose.lanelet_id) not in given:
            return None
        index = given.index(int(pose.lanelet_id))
        s = float(pose.s) + distance
        while index < len(given):
            length = lanelet_length(given[index])
            if s <= length:
                return Lanelet2Pose(
                    lanelet_id=given[index], s=s, t=pose.t, heading=pose.heading
                )
            s -= length
            index += 1
        return None
    mm = MapManager.get_instance()
    try:
        lanelet_id, along = advance_along_lane(
            mm.lanelet_map,
            mm.routing_graph,
            int(pose.lanelet_id),
            float(pose.s),
            distance,
        )
    except ValueError:
        return None
    return Lanelet2Pose(lanelet_id=lanelet_id, s=along, t=pose.t, heading=pose.heading)


def _keep_entry_speed(actor: "carla.Actor", speed: float) -> None:
    """A vehicle brought in before the clock starts (an ``init`` card) is
    held still until it does: have it start the run at *speed* then."""
    from ..entity.vehicle_entity import hold_entry_speed, warmup_done  # noqa: PLC0415
    from ._trajectory_run import _is_walker  # noqa: PLC0415

    if speed > 0.0 and not warmup_done() and not _is_walker(actor):
        hold_entry_speed(int(actor.id), speed)


def _pending_entity(
    name: str,
) -> "Optional[Union[VehicleEntity, PedestrianEntity]]":
    """The entity *name* names if it is declared but not spawned yet, a
    vehicle first; else ``None``."""
    from ..entity.registry import (  # noqa: PLC0415
        find_pedestrian_entity,
        find_vehicle_entity,
    )
    from ..entity.vehicle_entity import VehicleEntity  # noqa: PLC0415

    vehicle = find_vehicle_entity(name)
    if isinstance(vehicle, VehicleEntity):
        return vehicle if vehicle.pending else None
    pedestrian = find_pedestrian_entity(name)
    if pedestrian is not None and pedestrian.pending:
        return pedestrian
    return None


def _put(
    world: "carla.World",
    actor: "carla.Actor",
    x: float,
    y: float,
    z: float,
    yaw: float,
    speed: float,
) -> float:
    """Put *actor* at CARLA ``(x, y, z)`` facing *yaw*, physics on, moving at
    *speed*: a walker stood on the ground under it (the lane's height is the
    road's, and a walker set into a raised kerb's mesh never moves).  The z
    its origin was put at."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from ..coordinate.snap import refine_z_with_ground_projection  # noqa: PLC0415
    from ._trajectory_run import _as_walker, _is_walker, _walker_speed  # noqa: PLC0415

    walker = _is_walker(actor)
    actor.set_simulate_physics(True)
    lift = 0.0
    if walker:
        try:
            z = refine_z_with_ground_projection(x, y, z, world)
        except RuntimeError:
            pass
        lift = float(actor.bounding_box.extent.z)
    put_z = z + lift
    actor.set_transform(
        carla.Transform(carla.Location(x=x, y=y, z=put_z), carla.Rotation(yaw=yaw))
    )
    heading = math.radians(yaw)
    direction = carla.Vector3D(math.cos(heading), math.sin(heading), 0.0)
    if walker:
        _as_walker(actor).apply_control(
            carla.WalkerControl(direction=direction, speed=_walker_speed(speed))
        )
    else:
        actor.set_target_velocity(
            carla.Vector3D(speed * direction.x, speed * direction.y, 0.0)
        )
    return put_z


def _taken(
    world: "carla.World",
    actor_id: int,
    x: float,
    y: float,
    yaw: float,
    half_length: float,
    half_width: float,
    ahead: float = 0.0,
    *,
    z: float,
    offset: Optional[tuple[float, float]] = None,
) -> int:
    """The id of a road user whose outline overlaps the rectangle of
    *actor_id* put with its origin at CARLA ``(x, y)`` facing *yaw* -- centred
    on its bounding box, a car's ahead of its origin -- stretched *ahead* m
    further forward (the room to stop in), with a 0.3 m margin; or ``-1``.
    Only one on the level of road at height *z* there (#1588).  The box's
    offset from the origin is read from *actor_id*'s actor, or is *offset*
    (forward, right; m) for one with no actor yet (``-1``), its blueprint's
    read before the clock started (#4367)."""
    from ..utils.clearance import overlaps  # noqa: PLC0415

    heading = math.radians(yaw)
    try:
        bx, by = _box_at(world, actor_id, x, y, yaw, offset)
    except (AttributeError, RuntimeError):
        bx, by = x, y
    cx = bx + math.cos(heading) * ahead / 2.0
    cy = by + math.sin(heading) * ahead / 2.0
    try:
        found = overlaps(
            world, actor_id, cx, cy, yaw, half_length + ahead / 2.0, half_width, z=z
        )
    except (AttributeError, RuntimeError):
        return -1
    return -1 if found is None else int(found)


def _speed_ahead(world: "carla.World", blocker: int, yaw: float) -> float:
    """*blocker*'s speed (m/s) the way *yaw* faces: brought in on this tick,
    the one it enters at (it has none yet, nor its new heading, and in the
    room ahead it is taken to go this way: vehicle_117, bicycle_87)."""
    from ..entity.vehicle_entity import entry_speeds, warmup_done  # noqa: PLC0415

    if not warmup_done():
        held = entry_speeds().get(int(blocker))
        if held is not None:
            return held
    try:
        frame = int(world.get_snapshot().frame)
    except (AttributeError, RuntimeError):
        frame = -1
    entered = _ENTERED.get(int(blocker))
    if entered is not None and entered[0] == frame:
        return entered[1]
    try:
        other = world.get_actor(blocker)
        if other is None:
            return 0.0
        velocity = other.get_velocity()
    except (AttributeError, RuntimeError):
        return 0.0
    heading = math.radians(yaw)
    return max(
        float(velocity.x) * math.cos(heading) + float(velocity.y) * math.sin(heading),
        0.0,
    )


def _hold(
    world: "carla.World",
    actor_id: int,
    x: float,
    y: float,
    yaw: float,
    half_length: float,
    half_width: float,
    *,
    z: float,
    offset: Optional[tuple[float, float]] = None,
) -> None:
    """Hold the place -- *actor_id*'s box, its origin put at ``(x, y)`` on
    the road at height *z*, centred *offset* off it for one with no actor
    yet (:func:`_taken`) -- for this frame (two put on one place on one
    tick do not both land there)."""
    from ..utils.clearance import claim_spot  # noqa: PLC0415

    try:
        cx, cy = _box_at(world, actor_id, x, y, yaw, offset)
        claim_spot(world, actor_id, cx, cy, yaw, half_length, half_width, z=z)
    except (AttributeError, RuntimeError):
        pass


def _box_at(
    world: "carla.World",
    actor_id: int,
    x: float,
    y: float,
    yaw: float,
    offset: Optional[tuple[float, float]],
) -> tuple[float, float]:
    """Where *actor_id*'s box is centred with its origin put at ``(x, y)``
    facing *yaw*: *offset* (forward, right; m) off it for one with no actor
    yet (``-1``) whose box offset is known, else as
    :func:`~..utils.clearance.box_centre` reads it (the origin for one with
    no actor and no *offset*: a prop, a walker)."""
    from ..utils.clearance import box_centre  # noqa: PLC0415

    if actor_id < 0 and offset is not None:
        given: tuple[float, float] = offset
        forward, right = given
        if forward == 0.0 and right == 0.0:
            return x, y
        heading = math.radians(yaw)
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        return (
            x + forward * cos_h - right * sin_h,
            y + forward * sin_h + right * cos_h,
        )
    return box_centre(world, actor_id, x, y, yaw)
