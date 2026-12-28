"""An entity's kind, its default blueprint and its colour, as plain values.

What :mod:`authoring.models` says of an entity's kind that reads no
pydantic model: the blueprint each kind gets when nothing says otherwise
(:data:`DEFAULT_MODELS`, :data:`AUTO_MODEL`, :data:`PEDESTRIAN_AUTO_MODELS`),
the kind an entity performs actions as (:func:`actor_kind`), what each kind
may be given (:data:`BLUEPRINT_FAMILIES`, :data:`PROP_KINDS`,
:data:`SPEED_KINDS`, :data:`SIZED_KINDS`), and the colours an entity may name
and the blueprint ``color`` attribute each stands for (:data:`NAMED_COLORS`,
:data:`COLOR_KINDS`, :func:`color_attribute`).  Kept
apart from the models, which import pydantic; :mod:`authoring.models`
re-exports every name here.
"""

from __future__ import annotations

__all__ = [
    "AUTO_MODEL",
    "BLUEPRINT_FAMILIES",
    "COLOR_KINDS",
    "DEFAULT_MODELS",
    "NAMED_COLORS",
    "PEDESTRIAN_AUTO_MODELS",
    "PROP_KINDS",
    "SIZED_KINDS",
    "SPEED_KINDS",
    "actor_kind",
    "color_attribute",
]

#: The CARLA blueprint an entity of each kind gets when nothing says otherwise.
#: A pedestrian is not a vehicle with a different model -- it spawns from a
#: different blueprint family, is driven by nothing, and has no goal -- so the
#: default has to follow the kind rather than sit on the field.
DEFAULT_MODELS: dict[str, str] = {
    "ego": "vehicle.mini.cooper",
    "vehicle": "vehicle.mini.cooper",
    # Whichever motorcycle the running CARLA has: which ones a build has
    # differs between builds (``entity.MotorcycleEntity``).
    "motorcycle": "auto",
    # Whichever bicycle the running CARLA has (``entity.BicycleEntity``).
    "bicycle": "auto",
    # 0001-0014 are gone from CARLA 0.10; 0015 is in every release.
    "pedestrian": "walker.pedestrian.0015",
    # A static obstacle: one ``static.prop.*`` blueprint, placed and named as
    # an entity (``actions.spawn.SpawnAction``'s prop, under the entity's
    # role); the Spawn card's own default prop.
    "prop": "static.prop.constructioncone",
}
#: A kind that performs actions as another kind does: an action spec names the
#: kinds it is for (``ActionSpec.actor_kinds``), and a motorcycle or a
#: bicycle may do whatever a vehicle may.
_ACTS_AS: dict[str, str] = {"motorcycle": "vehicle", "bicycle": "vehicle"}


def actor_kind(kind: str) -> str:
    """The kind an entity of *kind* is matched against an action's
    ``actor_kinds`` as."""
    return _ACTS_AS.get(kind, kind)


#: The CARLA blueprint family an entity of each kind spawns from: its
#: ``vehicle_type`` names a blueprint of it.
BLUEPRINT_FAMILIES: dict[str, str] = {
    "ego": "vehicle.",
    "vehicle": "vehicle.",
    "motorcycle": "vehicle.",
    "bicycle": "vehicle.",
    "pedestrian": "walker.",
    "prop": "static.prop.",
}
#: The kinds put in the scene as a Spawn card's prop is
#: (``actions.spawn.SpawnAction``, under the entity's role): those spawned from
#: a ``static.prop.*`` blueprint, which nothing drives.
PROP_KINDS: frozenset[str] = frozenset(
    kind for kind, family in BLUEPRINT_FAMILIES.items() if family == "static.prop."
)
#: The kinds an ``Entity.initial_speed_kmh`` other than 0 may be given: those
#: spawned from a ``vehicle.*`` blueprint.  A pedestrian stands until a walk
#: tells it how fast to go, and a prop is a static obstacle.
SPEED_KINDS: frozenset[str] = frozenset(
    kind for kind, family in BLUEPRINT_FAMILIES.items() if family == "vehicle."
)
#: The kinds an ``Entity.size`` may be written on: every kind but a prop,
#: which is the blueprint it names, and which no size chooses.
SIZED_KINDS: frozenset[str] = frozenset(BLUEPRINT_FAMILIES) - PROP_KINDS


#: An entity's ``vehicle_type`` that names no blueprint: for a vehicle, the
#: vehicle of the running CARLA nearest the entity's ``Entity.size``,
#: chosen when it is spawned (:mod:`autoware_carla_scenario.entity.fit`); for a
#: motorcycle or a bicycle, whichever motorcycle or bicycle the running CARLA
#: has, or with a size the one of its kind nearest it.
AUTO_MODEL = "auto"
#: A pedestrian's ``vehicle_type`` naming no blueprint: a walker of the
#: running CARLA chosen by its blueprint's ``age`` when it is spawned -- any
#: (``auto``), a child's or an adult's -- the first by id, so every run on
#: one server spawns the same one (``entity.pedestrian_entity.ANY_WALKER``,
#: ``ANY_CHILD``, ``ANY_ADULT``, which a test holds these to).
PEDESTRIAN_AUTO_MODELS: tuple[str, ...] = (AUTO_MODEL, "auto:child", "auto:adult")


#: The colours an entity's ``Entity.color`` may name, and the ``R,G,B``
#: (0-255) each is.  Euro NCAP's obstruction vehicles are "of a dark colour"
#: (AEB C2C protocol, Appendix B): ``black`` or ``dark_grey`` say so.
NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (10, 10, 10),
    "dark_grey": (50, 50, 50),
    "grey": (128, 128, 128),
    "silver": (192, 192, 192),
    "white": (245, 245, 245),
    "red": (200, 20, 20),
    "dark_red": (100, 10, 10),
    "blue": (20, 40, 200),
    "dark_blue": (10, 20, 80),
    "green": (20, 160, 40),
    "dark_green": (10, 60, 20),
    "yellow": (230, 200, 20),
    "orange": (240, 120, 20),
}
#: The kinds of entity a colour is applied to: those spawned from a vehicle
#: blueprint, whose ``color`` attribute it sets -- the kinds that have an
#: initial speed (:data:`SPEED_KINDS`), by the same family.
COLOR_KINDS: frozenset[str] = SPEED_KINDS


def color_attribute(text: str) -> str:
    """The blueprint ``color`` attribute *text* (an ``Entity.color``)
    stands for: ``"R,G,B"``, each 0-255.

    *text* is ``"R,G,B"`` -- three whole numbers 0-255, spaces allowed -- or a
    name of :data:`NAMED_COLORS`, in any case, with ``-`` or a space for
    ``_`` and ``gray`` for ``grey``.

    Raises:
        ValueError: When it is neither, saying what it should be.
    """
    raw = str(text).strip()
    name = raw.lower().replace("-", "_").replace(" ", "_").replace("gray", "grey")
    if name in NAMED_COLORS:
        return ",".join(str(c) for c in NAMED_COLORS[name])
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        channels = [int(part) for part in parts]
        if all(0 <= c <= 255 for c in channels):
            return ",".join(str(c) for c in channels)
    raise ValueError(
        f"{raw!r} is no colour: write it R,G,B (three whole numbers 0-255, "
        "e.g. 50,50,50) or one of " + ", ".join(sorted(NAMED_COLORS)) + "."
    )
