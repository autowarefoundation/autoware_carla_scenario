"""Validated entity role names for CARLA actors.

CARLA uses the ``role_name`` blueprint attribute to identify actors.  This
module provides a type-safe wrapper that validates role names at construction
time, preventing silent typos and enforcing a consistent naming convention.

Valid role names:
- ``"Ego"`` -- the ego vehicle (fixed string).
- ``<category><N>`` -- a lowercase alphabetic category followed by a positive
  integer, e.g. ``npc1``, ``vehicle2``, ``pedestrian3``.
"""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING, Iterator, Optional, Union

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


#: Matched whole (``fullmatch``): with ``match``, ``$`` would let a trailing
#: newline through (``"npc1\n"``, from a YAML block scalar, say).
_PATTERN = re.compile(r"Ego|[a-z]+[1-9]\d*")

#: The role names CARLA's native Autoware interface serves (CARLA 1.0,
#: ``ros2_autoware_control``): it drives only a vehicle registered under one of
#: them.  An actor with one of them, in any case, *is* the ego to the framework
#: -- :func:`canonical_role_name` reads it as ``"Ego"`` -- so an ego spawned
#: for that interface (#2038) is found by ``EGO_ROLE_NAME`` like any other.
#: No :class:`EntityRole` can be one of them: the pattern has no ``ego`` or
#: ``hero`` (an NPC's name ends in its number).
EGO_ROLE_ALIASES: tuple[str, str] = ("ego", "hero")

#: The role name an ego registered with CARLA's native Autoware interface is
#: spawned under.
NATIVE_AUTOWARE_EGO_ROLE_NAME: str = "ego"


#: What an entity selector's role name starts with: no entity's can
#: (:class:`EntityRole`'s pattern has no ``:``).  A field that names a
#: selector holds ``selector:<id>``, and the lookups read it as the entity the
#: selector has picked (:func:`resolve_selected`).
SELECTOR_ROLE_PREFIX = "selector:"

#: Selector role name -> the role name of the entity it picked this tick;
#: ``None`` when it picked none.  Set by the selectors' update each tick
#: (``autoware_carla_scenario.entity.selection``), cleared between runs.
_SELECTED: dict[str, Optional[str]] = {}


def resolve_selected(role_name: str) -> str:
    """*role_name*, or the role name of the entity the selector it names has
    picked (:data:`SELECTOR_ROLE_PREFIX`).  A selector that picked none --
    or has not been updated yet -- reads as itself: a role no actor has, so
    a lookup finds nothing, as for an entity not in the scene."""
    if role_name.startswith(SELECTOR_ROLE_PREFIX):
        picked = _SELECTED.get(role_name)
        if picked is not None:
            return picked
    return role_name


def set_selected(selector_role: str, picked: Optional[str]) -> None:
    """Make *selector_role* read as *picked* (``None``: as nothing)."""
    _SELECTED[selector_role] = picked


def selected(selector_role: str) -> Optional[str]:
    """The role name *selector_role* picked this tick, else ``None``."""
    return _SELECTED.get(selector_role)


def clear_selected() -> None:
    """Forget every pick: a run starts with none."""
    _SELECTED.clear()


def canonical_role_name(role_name: str) -> str:
    """*role_name* as the framework names it: ``"Ego"`` for the ego.

    The ego is ``"Ego"`` (``EGO_ROLE_NAME``) and, spawned for CARLA's native
    Autoware interface, ``ego`` or ``hero`` (:data:`EGO_ROLE_ALIASES`, matched
    in any case); every one of them reads as ``"Ego"``.  Any other role name
    is returned as it is.
    """
    lowered = role_name.lower()
    for alias in EGO_ROLE_ALIASES:
        if lowered == alias:
            return "Ego"
    return role_name


def _refuse_ego_role_name(role_name: str, what: str, allow_ego: bool = False) -> None:
    """Refuse *role_name* for *what* (``"an NPC vehicle"``, say) if
    :func:`canonical_role_name` reads it as the ego's.

    A name given as a plain string skips :class:`EntityRole`'s pattern, so
    an NPC could be named ``ego`` or ``hero`` (:data:`EGO_ROLE_ALIASES`, in
    any case) -- and then be taken for the ego by every lookup, condition,
    metric and the end-of-run sweep, with no warning (#2046).  With
    *allow_ego*, ``"Ego"`` itself passes, as :class:`EntityRole` lets it: a
    config the ego's own is built on (``VehicleEntityConfig``) names the ego
    that way; every alias is still refused.

    Raises:
        ValueError: naming *what* and the role name.
    """
    if canonical_role_name(role_name) != "Ego":
        return
    if allow_ego and role_name == "Ego":
        return
    raise ValueError(
        f"Invalid role name {role_name!r} for {what}: the framework reads "
        "'Ego', 'ego' and 'hero', in any case, as the ego. Name it "
        "<lowercase-category><positive-integer> (e.g. 'npc1', 'vehicle2')."
    )


class EntityRole:
    """Validated CARLA actor role name.

    The role name must match either the fixed string ``"Ego"`` or the pattern
    ``<category><N>`` where *category* is one or more lowercase ASCII letters
    and *N* is a positive integer (no leading zeros).

    Use the factory methods :meth:`ego` and :meth:`npc` for convenient,
    discoverable construction.

    Args:
        value: Raw role-name string to validate.

    Raises:
        ValueError: If *value* does not match the allowed pattern.
    """

    __slots__ = ("_value",)
    # Declared for the static check (docs/typecheck.md); to Python it is a
    # bare annotation.
    _value: str

    def __init__(self, value: str) -> None:
        if not _PATTERN.fullmatch(value):
            raise ValueError(
                f"Invalid entity role name {value!r}. "
                "Must be 'Ego' or <lowercase-category><positive-integer> "
                "(e.g. 'npc1', 'vehicle2')."
            )
        self._value = value

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def ego(cls) -> EntityRole:
        """Return the role for the ego vehicle (``"Ego"``)."""
        return cls("Ego")

    @classmethod
    def npc(cls, n: int) -> EntityRole:
        """Return a numbered NPC role (e.g. ``npc1``, ``npc2``).

        Args:
            n: Positive integer suffix.

        Raises:
            ValueError: If *n* is not a positive integer.
        """
        if n < 1:
            raise ValueError(f"NPC number must be a positive integer, got {n}")
        return cls(f"npc{n}")

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        """Return the raw role-name string for CARLA API compatibility."""
        return self._value

    def __repr__(self) -> str:
        return f"EntityRole({self._value!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EntityRole):
            return self._value == other._value
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._value)


def _role_name(actor: "carla.Actor") -> Optional[str]:
    """The ``role_name`` attribute of *actor*, or ``None`` if it has none.

    As :func:`canonical_role_name` reads it: the ego's is ``"Ego"`` whether
    it was spawned as ``Ego`` or, for CARLA's native Autoware interface, as
    ``ego``.
    """
    attributes = actor.attributes
    if "role_name" not in attributes:
        return None
    return canonical_role_name(attributes["role_name"])


class _RoleNames:
    """:func:`_role_name` of each actor, by id, for one world's episode.

    ``actor.attributes`` builds a dict through the FFI on every read, and
    the per-tick readers ask every actor (#2336).  An actor's role name is
    a blueprint attribute, fixed at its spawn.  As ``metric_frames``'
    ``FrameRecorder._static`` and ``utils.clearance``'s kinds, the cache
    trusts an id within its scope, which is one world (held and compared
    with ``is``: a world freed and another made may get the same ``id()``)
    and that world's episode (``world.id``, which a world load changes):
    another world -- the next run's -- or another episode starts it afresh.
    """

    world: Optional["carla.World"]
    episode: int
    names: dict[int, Optional[str]]
    # The role name each was spawned under, as it is (``hero``, say).
    raw: dict[int, Optional[str]]

    def __init__(self) -> None:
        self.world = None
        self.episode = -1
        self.names = {}
        self.raw = {}


_ROLE_NAMES = _RoleNames()


def _role_name_in(world: "carla.World", actor: "carla.Actor") -> Optional[str]:
    """:func:`_role_name` of *actor*, one of *world*'s, read once for the
    world's episode (:class:`_RoleNames`)."""
    return _role_name_by_id(_role_names_in(world), actor)


def _role_names_in(world: "carla.World") -> dict[int, Optional[str]]:
    """What :class:`_RoleNames` holds for *world*'s episode, started afresh
    for another world or episode."""
    episode = int(world.id) if hasattr(world, "id") else 0
    held = _ROLE_NAMES.world
    if held is None or held is not world or episode != _ROLE_NAMES.episode:
        _ROLE_NAMES.world = world
        _ROLE_NAMES.episode = episode
        _ROLE_NAMES.names = {}
        _ROLE_NAMES.raw = {}
    return _ROLE_NAMES.names


def _role_name_by_id(
    names: dict[int, Optional[str]], actor: "carla.Actor"
) -> Optional[str]:
    """:func:`_role_name` of *actor*, read once into *names*
    (:func:`_role_names_in`)."""
    key = int(actor.id)
    if key in names:
        return names[key]
    name = _role_name(actor)
    names[key] = name
    return name


def _raw_role_name_in(world: "carla.World", actor: "carla.Actor") -> Optional[str]:
    """The ``role_name`` attribute of *actor*, one of *world*'s, as it was
    spawned (``hero`` rather than ``"Ego"``), or ``None`` if it has none.

    Only the ego's differs from :func:`_role_name_in`'s
    (:func:`canonical_role_name` returns any other as it is); its own is
    read once for the world's episode (:class:`_RoleNames`).
    """
    name = _role_name_in(world, actor)
    if name is None or name != "Ego":
        return name
    key = int(actor.id)
    if key in _ROLE_NAMES.raw:
        return _ROLE_NAMES.raw[key]
    raw: Optional[str] = None
    attributes = actor.attributes
    if "role_name" in attributes:
        spawned: str = attributes["role_name"]
        raw = spawned
    _ROLE_NAMES.raw[key] = raw
    return raw


def find_actor_in_list(
    actors: Union[carla.ActorList, list[carla.Actor]],
    role_name: Union["EntityRole", str],
) -> Optional["carla.Actor"]:
    """Find a single actor by its ``role_name`` in a pre-fetched actor list.

    Args:
        actors: Pre-fetched actors (e.g. ``world.get_actors()``, or a list).
        role_name: The ``role_name`` attribute value to search for.
            Accepts both :class:`EntityRole` and plain ``str``.

    Returns:
        The matching actor, or ``None`` if no actor with that role name exists.
        The ego is found by ``"Ego"`` under any of its role names
        (:func:`canonical_role_name`).
    """
    name = canonical_role_name(str(role_name))
    return next(
        (a for a in actors if _role_name(a) == name),
        None,
    )


#: The id of the actor last found for a role name, by ``(world id, role
#: name)``. ``world.id`` is CARLA's episode id, which a map load or a world
#: reload changes, so an entry never outlives the world it was found in.
_ACTOR_IDS: dict[tuple[int, str], int] = {}


def find_actor_in_world(
    world: "carla.World", role_name: Union["EntityRole", str]
) -> Optional["carla.Actor"]:
    """Find a single actor of *world* by its ``role_name``.

    The same answer as ``find_actor_in_list(world.get_actors(), role_name)``,
    without walking every actor on the map each time: the id found for a role
    name is remembered, and a later call looks that one actor up by id
    (``world.get_actor()``, served from the client's actor cache). The entry
    is used only while that actor is alive and still has this role name;
    otherwise the world is scanned again.

    Args:
        world: The CARLA world instance.
        role_name: The ``role_name`` attribute value to search for.
            Accepts both :class:`EntityRole` and plain ``str``.

    Returns:
        The matching actor, or ``None`` if no actor with that role name exists.
    """
    name = canonical_role_name(resolve_selected(str(role_name)))
    key = (world.id, name)
    if key in _ACTOR_IDS:
        # get_actor() can still return an actor destroyed in this episode
        # (with is_alive False): LibCarla clears its actor cache only when an
        # episode starts.
        cached = world.get_actor(_ACTOR_IDS[key])
        if cached is not None and cached.is_alive and _role_name(cached) == name:
            return cached
        del _ACTOR_IDS[key]
    actors = world.get_actors()
    if _HELD.depth:
        actor = _HELD.find(world, actors, name)
    else:
        actor = find_actor_in_list(actors, name)
    if actor is not None:
        _ACTOR_IDS[key] = actor.id
    return actor


class _HeldActors:
    """The actors of one ``world.get_actors()`` by role name, kept while
    :func:`held_actor_lookups` holds them.

    Looking for a role name no actor has -- an entity not spawned yet, or gone
    again -- walks every actor of the world, and on a city map with its
    traffic lights and signs that is hundreds of them, each made through the
    FFI: the conditions that guard on an entity being there ask for it every
    tick.  While held, the walk is made once and its answer read again, for
    as long as the world holds as many actors as it did then and while
    nothing spawns or destroys one in between: what
    :func:`held_actor_lookups` says of where it is held.

    The first actor with a role name in the list's order is the one kept, as
    :func:`find_actor_in_list` returns it; the role names are read as
    :func:`_role_name_in` reads them, once an id for the world's episode.
    """

    world: Optional["carla.World"]
    episode: int
    count: int
    by_name: dict[Optional[str], "carla.Actor"]
    depth: int

    def __init__(self) -> None:
        self.depth = 0
        self.forget()

    def forget(self) -> None:
        self.world = None
        self.episode = -1
        self.count = -1
        self.by_name = {}

    def find(
        self,
        world: "carla.World",
        actors: Union["carla.ActorList", list["carla.Actor"]],
        name: str,
    ) -> Optional["carla.Actor"]:
        """``find_actor_in_list(actors, name)``, *actors* being
        ``world.get_actors()`` as it is now."""
        episode = int(world.id) if hasattr(world, "id") else 0
        count = len(actors)
        if self.world is not world or self.episode != episode or self.count != count:
            names = _role_names_in(world)
            by_name: dict[Optional[str], "carla.Actor"] = {}
            for actor in actors:
                by_name.setdefault(_role_name_by_id(names, actor), actor)
            self.world = world
            self.episode = episode
            self.count = count
            self.by_name = by_name
        return self.by_name.get(name)


_HELD = _HeldActors()


@contextlib.contextmanager
def held_actor_lookups() -> Iterator[None]:
    """Within it, :func:`find_actor_in_world` walks the world's actors once
    for the role names it does not find by id, and reads the walk again
    (:class:`_HeldActors`).

    Hold it only where no actor is spawned or destroyed -- the scenario
    runner holds it while it checks a tick's conditions, which only read the
    world.  A change in how many actors there are is seen and the actors
    walked again; a spawn and a destroy that leave the count as it was are
    not.
    """
    _HELD.depth += 1
    try:
        yield
    finally:
        _HELD.depth -= 1
        if not _HELD.depth:
            _HELD.forget()
