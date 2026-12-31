"""The live entities of a run, addressable by role name.

Actions name the thing they act on rather than holding it:
``LaneChangeAction("Ego", ...)`` says *who*, and finds the CARLA actor with
:func:`~autoware_carla_scenario.conditions.base.find_actor_by_role_name` when it
runs.  The world is the registry there -- every actor carries its ``role_name``
as an attribute -- so nothing else was needed.

That stops working the moment an action needs the *entity* rather than its
actor.  A route is not something you can apply to an actor: an
:class:`~autoware_carla_scenario.entity.autoware_entity.AutowareEgoEntity`
delivers it over the bridge it owns, and the CARLA world knows nothing about
that.  This module is the missing half -- the same lookup, for entities -- so
that an action which calls a method on an entity can still name it rather than
be handed it.

The registry is per-run.  :class:`~autoware_carla_scenario.ScenarioRunner`
clears it before each scenario, because a batch runs several against one world
and an entity from the previous scenario answering to ``"npc1"`` would be worse
than no entity at all.

Entities are kept by kind, so that an action can look up the kind it acts on
with a type (docs/typecheck.md): :func:`find_vehicle_entity` returns what a
traffic backend drives, the ego included, and :func:`find_pedestrian_entity` a
pedestrian.  A role is looked up as the actor lookups read it
(:func:`~autoware_carla_scenario.entity_role.canonical_role_name`): ``"ego"``
and ``"hero"``, in any case, name the ego registered as ``"Ego"``.  An object
of neither kind -- a test double, a duck-typed entity of a scenario package --
is kept as both, so every lookup returns it, as
:func:`find_entity_by_role_name` returns an entity of any kind.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

from ..entity_role import (
    EntityRole,
    canonical_role_name,
    clear_selected,
    resolve_selected,
)
from .commanded_speed import clear_commanded
from ..traffic.driven import BackendDriven
from .pedestrian_entity import PedestrianEntity

logger = logging.getLogger(__name__)

#: Role name -> the live entity answering to it, for the current scenario: the
#: vehicles (whatever a traffic backend drives, the ego included) ...
_VEHICLES: dict[str, BackendDriven] = {}
#: ... and the pedestrians.  An entity of neither kind is in both.
_PEDESTRIANS: dict[str, PedestrianEntity] = {}


def _key(role_name: Union[EntityRole, str]) -> str:
    """The key *role_name* is kept under: as
    :func:`~autoware_carla_scenario.entity_role.canonical_role_name` reads it,
    so ``"ego"`` and ``"hero"`` (in any case) find the ego registered as
    ``"Ego"``, as the actor lookups do (#2271)."""
    return canonical_role_name(resolve_selected(str(role_name)))


def register_entity(role_name: Union[EntityRole, str], entity: Any) -> None:
    """Make *entity* findable by its role name.

    Re-registering a role replaces it, which is what a scenario that respawns
    an entity means.

    Args:
        role_name: The role the entity answers to.
        entity: The entity object.
    """
    key = _key(role_name)
    if isinstance(entity, BackendDriven):
        register_vehicle_entity(key, entity)
        return
    if isinstance(entity, PedestrianEntity):
        register_pedestrian_entity(key, entity)
        return
    # Of neither kind: every lookup returns it, and it answers what it can.
    unregister_entity(key)
    _VEHICLES[key] = entity
    _PEDESTRIANS[key] = entity


def register_vehicle_entity(
    role_name: Union[EntityRole, str], entity: BackendDriven
) -> None:
    """Make the vehicle *entity* findable by its role name.

    :func:`register_entity` for a caller that knows it holds a vehicle (one a
    traffic backend drives, the ego included): typed, so the static check
    follows it (docs/typecheck.md).
    """
    key = _key(role_name)
    unregister_entity(key)
    _VEHICLES[key] = entity


def register_pedestrian_entity(
    role_name: Union[EntityRole, str], entity: PedestrianEntity
) -> None:
    """Make the pedestrian *entity* findable by its role name.

    The pedestrian counterpart of :func:`register_vehicle_entity`.
    """
    key = _key(role_name)
    unregister_entity(key)
    _PEDESTRIANS[key] = entity


def unregister_entity(role_name: Union[EntityRole, str]) -> None:
    """Forget the entity registered under *role_name*, if any."""
    key = _key(role_name)
    if key in _VEHICLES:
        del _VEHICLES[key]
    if key in _PEDESTRIANS:
        del _PEDESTRIANS[key]


def find_entity_by_role_name(role_name: Union[EntityRole, str]) -> Optional[Any]:
    """Return the live entity answering to *role_name*, or ``None``.

    The entity counterpart of
    :func:`~autoware_carla_scenario.conditions.base.find_actor_by_role_name`:
    that one reaches the actor a role names, this one reaches the object
    driving it.

    Args:
        role_name: The role to look up.  Accepts :class:`EntityRole` and
            plain ``str``.

    Returns:
        The entity, or ``None`` when no entity has that role in this run.
    """
    key = _key(role_name)
    if key in _VEHICLES:
        return _VEHICLES[key]
    if key in _PEDESTRIANS:
        return _PEDESTRIANS[key]
    return None


def find_vehicle_entity(role_name: Union[EntityRole, str]) -> Optional[BackendDriven]:
    """Return the vehicle answering to *role_name*, or ``None``.

    A vehicle is what a traffic backend drives: an NPC vehicle or the ego.

    Args:
        role_name: The role to look up.

    Returns:
        The vehicle, or ``None`` when no entity has that role in this run or
        the one that has is a pedestrian.
    """
    key = _key(role_name)
    if key in _VEHICLES:
        return _VEHICLES[key]
    return None


def find_pedestrian_entity(
    role_name: Union[EntityRole, str],
) -> Optional[PedestrianEntity]:
    """Return the pedestrian answering to *role_name*, or ``None``.

    Args:
        role_name: The role to look up.

    Returns:
        The pedestrian, or ``None`` when no entity has that role in this run
        or the one that has is a vehicle.
    """
    key = _key(role_name)
    if key in _PEDESTRIANS:
        return _PEDESTRIANS[key]
    return None


def fail_if_pedestrian(role_name: str, method: str) -> None:
    """Raise :class:`AttributeError` when *role_name* is a pedestrian.

    For a vehicle action that did not find its vehicle: a pedestrian cannot
    take *method* (``change_lane``, ``set_desired_speed``,
    ``turn_at_junction``).  The vehicle lookup does not find one, but the
    actions used to look up an entity of any kind and call *method* on it,
    which raised; they still raise, rather than reading as an entity that is
    not there.
    """
    found = find_pedestrian_entity(role_name)
    if found is None:
        return
    walker: PedestrianEntity = found
    raise AttributeError(
        f"'{type(walker).__name__}' object has no attribute '{method}'"
    )


def clear_entities() -> None:
    """Drop every registration.  Called by the runner before each scenario."""
    _VEHICLES.clear()
    _PEDESTRIANS.clear()
    clear_selected()
    clear_commanded()
