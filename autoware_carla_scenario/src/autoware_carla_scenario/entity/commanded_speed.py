"""The speed each vehicle was last commanded, by the scenario's actions.

A traffic backend holds the target it was given (``set_desired_speed``)
until it is given another; it does not say what that was.  An action that
caps a vehicle's speed (:class:`~autoware_carla_scenario.actions.speed_cap.SpeedCapAction`)
needs it: it sends the lower of that target and its cap, and the target
again once the cap no longer binds.  So the actions that command a speed do
it through :func:`command_speed`, which keeps the target here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from ..entity_role import EntityRole, canonical_role_name

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

#: Role name -> the speed last commanded, km/h.
_COMMANDED: dict[str, float] = {}


def command_speed(
    entity: Any,
    world: "carla.World",
    role_name: Union[EntityRole, str],
    speed_kmh: float,
) -> None:
    """Command *entity* (``role_name``) to aim for *speed_kmh*, and keep it
    as its target."""
    _COMMANDED[canonical_role_name(str(role_name))] = speed_kmh
    entity.set_desired_speed(world, speed_kmh)


def commanded_kmh(role_name: Union[EntityRole, str]) -> Optional[float]:
    """The speed *role_name* was last commanded, km/h; ``None`` when no
    action has commanded one (the driver's own)."""
    return _COMMANDED.get(canonical_role_name(str(role_name)))


def clear_commanded() -> None:
    """Forget every target: a run starts with none."""
    _COMMANDED.clear()
