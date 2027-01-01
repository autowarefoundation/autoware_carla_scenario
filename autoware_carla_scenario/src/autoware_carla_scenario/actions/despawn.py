"""Take a road user out of the world for good.

A road user transcribed from a recording leaves the scene somewhere -- turns
off, drives out of the sensors' range -- and an NPC whose route has ended
would otherwise drive on wherever its traffic backend takes it.
:class:`DespawnAction` removes it: typically triggered when the entity's own
:class:`~.routing.RoutingAction` completes (an ``action_state`` condition on
it), so the NPC leaves where its route ends.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional, Union, cast

from ..conditions.base import BaseCondition
from ..constants import EGO_ROLE_NAME
from ..entity.registry import (
    find_pedestrian_entity,
    find_vehicle_entity,
    unregister_entity,
)
from ..entity_role import EntityRole, canonical_role_name
from .base import BaseAction, TickTiming, stop_control_of

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["DespawnAction", "despawn_entity"]


class DespawnAction(BaseAction):
    """Remove a vehicle or a pedestrian from the world (not the ego).

    When it fires the entity is handed back by its traffic backend (the
    TrafficManager or SUMO stops driving it and forgets it), the collision
    log stops listening to it, its actor is destroyed and the entity is
    unregistered, so every later lookup of its role finds nothing: an action
    still naming it logs that once and does nothing, a condition on it reads
    it as absent.  The runs holding a control domain of it (a lane change, a
    speed ramp under way) are stopped, as an override stops them, and give
    back everything they hold, so an entity spawned again under its name is
    free to command (#3317).  A run must not despawn the entity it holds
    from its own ``execute``: it would be stopped under itself.
    Instantaneous.

    With *name* instead of *entity_name* it takes away the prop a
    :class:`~.spawn.SpawnAction` added by that name; with *actor_prop* too,
    the entity *entity_name* is a prop, which it takes away (a
    :class:`~.spawn.SpawnAction`'s *actor_prop*).

    Args:
        entity_name: ``role_name`` of the vehicle or pedestrian; or give
            *name*.
        condition: When it leaves; ``None`` at once.
        timing: Tick phase.
        label: Human-readable identifier.
        once: Whether it fires at most once (the default; a second run finds
            nothing to remove).
        name: The name of a prop to take away.
        actor_prop: The ``static.prop.*`` blueprint the entity is, when it is
            a prop (a document's ``kind: prop`` entity), put in under its
            role; ``None`` (the default): a road user, or a prop by *name*.
            Only whether it is given matters: the prop is taken away by its
            role, whichever blueprint it is.

    Raises:
        ValueError: For the ego (``"Ego"``, or ``"ego"`` or ``"hero"`` in any
            case), which a run is measured on; for neither or
            both of *entity_name* and *name* (a blank one is none); an
            *actor_prop* with no *entity_name*.
    """

    _entity_name: str
    # A Spawn card's prop's own name; "" for an entity (a prop entity too).
    _name: str
    # Whether the entity is a prop (actor_prop given), standing under its role.
    _prop_entity: bool
    _despawned: list[tuple[str, int]]

    def __init__(
        self,
        entity_name: Optional[Union[EntityRole, str]] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "despawn",
        once: bool = True,
        name: Optional[str] = None,
        actor_prop: Optional[str] = None,
    ) -> None:
        # A blank name (what a card's empty text field may hold) is none.
        prop_name = ""
        if name is not None:
            given_name: str = name
            if given_name.strip() != "":
                prop_name = given_name
        # So is a blank entity name: no entity has it, so it would despawn
        # nothing and say so only when it fires (#3797).
        role = "" if entity_name is None else str(entity_name)
        if role.strip() == "":
            role = ""
        if (role == "") == (prop_name == ""):
            raise ValueError(
                f"{label}: despawn an entity or a prop (a name), one of the two"
            )
        # As the lookups read it: "ego" and "hero", in any case, are the ego
        # too (#2271).
        if role != "" and canonical_role_name(role) == str(EGO_ROLE_NAME):
            raise ValueError(f"{label}: the ego cannot be despawned")
        if actor_prop is not None and role == "":
            raise ValueError(f"{label}: a prop entity is taken away by its role")
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        self._entity_name = role
        self._name = prop_name
        self._prop_entity = actor_prop is not None
        self._despawned = []

    @property
    def entity_name(self) -> str:
        """``role_name`` of the entity removed."""
        return self._entity_name

    def reset(self) -> None:
        """Forget what earlier runs removed (:meth:`BaseAction.reset`)."""
        super().reset()
        self._despawned = []

    def take_despawns(self) -> list[tuple[str, int]]:
        """The ``(role, actor id)`` removed since the last call, for the log."""
        out = self._despawned
        self._despawned = []
        return out

    def execute(self, world: "carla.World") -> None:
        """Hand the entity back, stop hearing it, destroy it, forget it; or
        take the prop away."""
        # A prop entity stands under its role, as a Spawn card's prop does
        # under its name.
        name = self._entity_name if self._prop_entity else self._name
        if name:
            from .spawn import forget_brought_in, remove_prop  # noqa: PLC0415

            if self._prop_entity:
                # Taken away, it is no longer where it was put on this frame.
                forget_brought_in(world, self._entity_name)
            if remove_prop(name):
                logger.info("%s: prop '%s' removed", self.label, name)
            elif self._report_missing():
                # Gone already: a repeating despawn finds it so on every
                # firing, said once (#2719).
                logger.warning("%s: no prop '%s' to remove", self.label, name)
            return
        actor_id = despawn_entity(world, self._entity_name, self.label, warn=False)
        if actor_id is None:
            # Gone already: a repeating despawn finds it so on every firing,
            # said once (#2719, as #2430 for the other actions).
            if self._report_missing():
                logger.warning(
                    "%s: '%s' is not in the world", self.label, self._entity_name
                )
            return
        gone: int = actor_id
        self._despawned.append((self._entity_name, gone))


def despawn_entity(
    world: "carla.World", name: str, label: str, *, warn: bool = True
) -> Optional[int]:
    """Take the vehicle or pedestrian *name* out of the world: its traffic
    backend lets go of it, the collision log stops hearing it, its actor is
    destroyed and the entity unregistered, and the runs holding its control
    are stopped, as an override stops them (:func:`~.base.stop_control_of`,
    #3317).  Its actor's id (``-1`` if it had
    none), or ``None`` when no such entity is in the world (logged, unless
    *warn* is false: the caller says so itself).

    A run must not call it from its own ``execute`` on an entity it holds a
    control domain of: it would be stopped, to ``completeState``, in the
    middle of its own tick (#3317)."""
    actor: Optional["carla.Actor"] = None
    vehicle = find_vehicle_entity(name)
    if vehicle is not None:
        actor = cast("Optional[carla.Actor]", getattr(vehicle, "actor", None))
        vehicle.release_from_traffic(world)
        _forget(actor)
        # BackendDriven, the mixin, declares no destroy(); the entities it
        # is mixed into do (docs/typecheck.md).
        if hasattr(vehicle, "destroy"):
            try:
                cast("Callable[[], None]", getattr(vehicle, "destroy"))()
            except RuntimeError:
                _already_gone(label, name)
    else:
        pedestrian = find_pedestrian_entity(name)
        if pedestrian is None:
            if warn:
                logger.warning("%s: '%s' is not in the world", label, name)
            return None
        actor = pedestrian.actor
        pedestrian.release_from_traffic(world)
        _forget(actor)
        try:
            pedestrian.destroy()
        except RuntimeError:
            _already_gone(label, name)
    unregister_entity(name)
    # The runs holding its control end, as an override ends them: else they
    # wait for ever on an entity gone, and keep its domains from one spawned
    # again under its name (#3317).
    stop_control_of(world, name, label)
    # Brought in on this frame, it is not where a SpawnAction put it any more.
    from .spawn import forget_brought_in  # noqa: PLC0415

    forget_brought_in(world, name)
    actor_id = -1
    if actor is not None:
        gone: "carla.Actor" = actor
        actor_id = int(gone.id)
    logger.info("%s: '%s' despawned", label, name)
    return actor_id


def _already_gone(label: str, name: str) -> None:
    """Its actor was destroyed before (by CARLA, a backend): nothing to do."""
    logger.info("%s: '%s' was already gone from the world", label, name)


def _forget(actor: Optional["carla.Actor"]) -> None:
    """Have the collision log let go of *actor* before it is destroyed."""
    if actor is None:
        return
    found: "carla.Actor" = actor
    _release_collision_sensor(int(found.id))


def _release_collision_sensor(actor_id: int) -> None:
    """Stop the run's collision log listening to *actor_id*."""
    from ..collision_events import release_actor  # noqa: PLC0415

    release_actor(actor_id)
