"""The arrow lamps lit green on the run's traffic lights.

A junction can let a turn go while its round lamp is red by lighting that
turn's arrow green. A CARLA light has one lamp, so the runtime keeps the arrows
itself: whoever sets a light (the ``traffic_signal`` action, a signal
controller's phase) says which arrows it lights, and the light's other readers
(the driver's renderer, the trajectory recorder) ask here.

The arrows are lit with the state they were set beside: once the light shows
another state -- CARLA cycled an unfrozen light on, a reset restored it -- they
are out, as a real head's arrows go out when its phase ends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Union

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

#: The ways an arrow points, in the order they are told: a route's turns
#: (``route.model.PATH_TURNS``), Lanelet2's bulb ``arrow`` ``left``, ``right``
#: and ``up``.
ARROWS: tuple[str, ...] = ("left", "right", "straight")

#: Actor id -> (the state set, the arrows lit beside it).
_LIT: dict[int, tuple[int, tuple[str, ...]]] = {}


#: The way a document names no arrow, and joins several: ``left+straight``.
NO_ARROWS = "none"
ARROW_JOIN = "+"


def arrows_setting(
    label: str, value: Union[Iterable[str], str, None]
) -> tuple[str, ...]:
    """*value* -- arrows by name, as a list or joined by ``+`` (``"none"``: no
    arrow) -- in :data:`ARROWS` order, once each.

    Raises:
        ValueError: naming *label*, for an arrow not in :data:`ARROWS`, or a
            value neither a list nor a string.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        names = [] if value == NO_ARROWS else value.split(ARROW_JOIN)
    elif isinstance(value, (list, tuple)):
        names = list(value)
    else:
        raise ValueError(
            f"{label}: green_arrows is a list of {list(ARROWS)}, got {value!r}"
        )
    for name in names:
        if name not in ARROWS:
            raise ValueError(
                f"{label}: green_arrows must each be one of {list(ARROWS)}, "
                f"got {name!r}"
            )
    return tuple(arrow for arrow in ARROWS if arrow in names)


def set_green_arrows(
    light: "carla.Actor",
    state: Union["carla.TrafficLightState", int],
    arrows: tuple[str, ...],
) -> None:
    """Light *arrows* green on *light*, which was just set to *state*.

    Empty puts its arrows out: a light set without arrows shows none.
    Only the actor's id is read, so a traffic light listed as an actor
    (``world.get_actors().filter(...)``) is taken as it is.
    """
    if arrows:
        _LIT[int(light.id)] = (int(state), arrows)
    elif _LIT:  # none lit anywhere (the usual run): nothing to put out
        _LIT.pop(int(light.id), None)


def green_arrows(
    light: "carla.TrafficLight",
    state: Union["carla.TrafficLightState", int, None] = None,
) -> tuple[str, ...]:
    """The arrows lit green on *light*, in :data:`ARROWS` order, while it
    shows *state* (``None``: the state it shows now, ``get_state()``)."""
    lit = _LIT.get(int(light.id))
    if lit is None:
        return ()
    set_with, arrows = lit
    shown = light.get_state() if state is None else state
    if int(shown) != set_with:
        return ()
    return arrows


def clear_green_arrows() -> None:
    """Put every light's arrows out: the world's lights were reset."""
    _LIT.clear()
