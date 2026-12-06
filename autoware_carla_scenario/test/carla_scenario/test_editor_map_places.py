"""The places a scenario names on its map (``editor.map_places``).

The ``_Old*`` classes below are ``editor/scenario_map.py``'s ``MapPoint``,
``MapAreaView`` and ``MapView`` as they were before they moved into the
library check, copied verbatim but for their names (their annotations, never
evaluated, are left as they were).  What ``editor.map_places`` has now, and
``editor.scenario_map`` re-exports, must behave the same: the same fields and
defaults, the same properties, equality, hashing, repr and frozenness, on
every input.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pytest

from autoware_carla_scenario.editor import map_places, map_preview, scenario_map

# -- the oracles: editor/scenario_map.py as it was -----------------------------


@dataclass(frozen=True)
class _OldMapPoint:
    """One lanelet a scenario names, ready to be drawn and listed.

    :attr:`kind`, :attr:`title` and :attr:`role` are the slot's own -- see
    :class:`~autoware_carla_scenario.authoring.models.LaneletSlot` -- so a
    primitive that declares a new lanelet field is drawn without this module
    learning anything about it.

    Attributes:
        kind: ``spawn``, ``goal`` or ``watched`` -- what the place is *for*,
            which is what decides the glyph it is drawn with.
        owner_id: The object the inspector opens when the point is clicked.
        entity_id: The actor the point belongs to, for the track colour, or
            ``None`` when nothing about the place names an actor.
        title: Who or what names the place ("Ego", "Position (Lanelet2)").
        role: What the place is to them ("spawn", "goal", "lanelet").
        lanelet_id: The lanelet drawn.  ``0`` means nothing is chosen yet.
        detail: Where along the lanelet, when the document says.
        note: How the id was arrived at -- pinned, bound from a search, or the
            default a search falls back to.
        bound: Whether :attr:`lanelet_id` came from binding a search pattern
            rather than from the document.
    """

    kind: str
    owner_id: str
    entity_id: Optional[str]
    title: str
    role: str
    lanelet_id: int
    detail: str = ""
    note: str = ""
    bound: bool = False

    @property
    def placed(self) -> bool:
        """Whether this point has a lanelet to draw at all."""
        return self.lanelet_id > 0


@dataclass(frozen=True)
class _OldMapAreaView:
    """One area a condition measures to, as the map outlines it.

    Attributes:
        owner_id: The condition, which the inspector opens when it is clicked.
        entity_id: The actor measured, for the colour, or ``None``.
        title: The card's title ("Distance to an area").
        preview: What it matches on the map.
    """

    owner_id: str
    entity_id: Optional[str]
    title: str
    preview: map_preview.AreaPreview


@dataclass
class _OldMapView:
    """The scenario as places on its map, with one search pattern bound.

    Attributes:
        points: Every lanelet the document names, in document order.
        swept_key: The slot a sweep enumerates, or ``""`` when nothing is
            searched.
        swept_label: That slot, named to a person.
        pattern: Which match is bound, zero-based.
        pattern_count: How many lanelets the search matched, which is also
            whether a pattern is bound at all.
        error: Why no pattern could be bound.
        dropped: Why the sweep drops the bound pattern -- its spawn's offset
            binding fails on it -- or ``""`` when the sweep runs it.
        has_map: Whether there is a Lanelet2 file to draw the places *on*.  It
            is the resolved file rather than ``map.lanelet2_path``, because a
            scenario naming a map repository leaves that field empty and its
            map lives in the cache -- gating the drawing on the field meant a
            git-sourced map drew nothing while the viewer's own ``map.osm``
            served it perfectly well.
        map_hint: Why there is none, for the empty state to say.
    """

    points: list[MapPoint] = field(default_factory=list)
    swept_key: str = ""
    swept_label: str = ""
    pattern: int = 0
    pattern_count: int = 0
    error: str = ""
    dropped: str = ""
    has_map: bool = False
    map_hint: str = ""
    areas: list[MapAreaView] = field(default_factory=list)

    @property
    def highlight_ids(self) -> list[int]:
        """The lanelets the map outlines: every place, each named once.

        The viewer has a single highlight channel, so the outline says "this
        scenario touches here" and the pins say which place is which.
        """
        seen: list[int] = []
        for point in self.points:
            if point.placed and point.lanelet_id not in seen:
                seen.append(point.lanelet_id)
        for area in self.areas:
            for lanelet_id in area.preview.lanelet_ids:
                if lanelet_id not in seen:
                    seen.append(lanelet_id)
        return seen

    @property
    def areas_unmatched(self) -> bool:
        """Whether an area waits on the map being parsed to be outlined."""
        return any(not area.preview.map_loaded for area in self.areas)

    @property
    def searching(self) -> bool:
        """Whether a lanelet in this scenario is left to a search."""
        return bool(self.swept_key)

    @property
    def next_pattern(self) -> int:
        """The pattern after this one, wrapping at the last."""
        if self.pattern_count < 1:
            return 0
        return (self.pattern + 1) % self.pattern_count

    @property
    def previous_pattern(self) -> int:
        """The pattern before this one, wrapping at the first."""
        if self.pattern_count < 1:
            return 0
        return (self.pattern - 1) % self.pattern_count


# The oracles' annotations, never evaluated, name the classes as they were.
MapPoint = _OldMapPoint
MapAreaView = _OldMapAreaView


# -- the differential tests -----------------------------------------------------

_PAIRS = [
    (_OldMapPoint, map_places.MapPoint),
    (_OldMapAreaView, map_places.MapAreaView),
    (_OldMapView, map_places.MapView),
]

_PROPERTIES: dict[str, tuple[str, ...]] = {
    "MapPoint": ("placed",),
    "MapAreaView": (),
    "MapView": (
        "highlight_ids",
        "areas_unmatched",
        "searching",
        "next_pattern",
        "previous_pattern",
    ),
}


def test_scenario_map_re_exports_the_checked_values() -> None:
    assert scenario_map.MapPoint is map_places.MapPoint
    assert scenario_map.MapAreaView is map_places.MapAreaView
    assert scenario_map.MapView is map_places.MapView
    assert map_places.AreaPreview is map_preview.AreaPreview


def _type(annotation: Any) -> Any:
    # The old annotation reached AreaPreview through map_preview, which
    # re-exports the same class; the new module imports it directly.
    if annotation == "map_preview.AreaPreview":
        return "AreaPreview"
    return annotation


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=lambda c: c.__name__)
def test_the_classes_declare_the_old_fields(old: type, new: type) -> None:
    assert new.__name__ == old.__name__.removeprefix("_Old")
    assert dataclasses.is_dataclass(new)

    def shape(cls: type) -> list[tuple[Any, ...]]:
        return [
            (
                f.name,
                _type(f.type),
                f.default,
                f.default_factory,
                f.init,
                f.repr,
                f.compare,
                f.hash,
            )
            for f in dataclasses.fields(cls)
        ]

    assert shape(new) == shape(old)
    old_params = old.__dataclass_params__  # type: ignore[attr-defined]
    new_params = new.__dataclass_params__  # type: ignore[attr-defined]
    assert repr(new_params) == repr(old_params)
    assert (new.__hash__ is None) == (old.__hash__ is None)
    assert new.__doc__ == old.__doc__
    for prop in _PROPERTIES[new.__name__]:
        assert getattr(new, prop).__doc__ == getattr(old, prop).__doc__


def _plain(value: Any) -> Any:
    """*value* with NaN made comparable and oracle names dropped."""
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (_repr(value), _plain(list(dataclasses.astuple(value))))
    return value


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    """What *call* does: its value, or the type and message it raised."""
    try:
        value = call()
    except Exception as exc:  # noqa: BLE001 -- compared, not handled
        # An oracle's class is named _Old<name>, which its messages repeat.
        return ("raised", type(exc).__name__, str(exc).replace("_Old", ""))
    return ("returned", type(value).__name__, _plain(value))


def _repr(instance: Any) -> str:
    """The repr of *instance* without the ``_Old`` prefix of an oracle."""
    return repr(instance).replace("_Old", "")


_TEXTS = ("", "x", "Ego", "spawn", " ", "scenario.npc.lanelet_id", "goal")


def _random_id(rng: random.Random) -> Any:
    return rng.choice(
        [
            0,
            -1,
            1,
            rng.randint(-5, 5),
            rng.randint(0, 3000),
            rng.randint(0, 3000),
            rng.randint(0, 3000),
            None,
            2.5,
            math.nan,
        ]
    )


def _random_ids(rng: random.Random) -> list[Any]:
    return [
        rng.choice([rng.randint(0, 6), _random_id(rng)])
        for _ in range(rng.randint(0, 4))
    ]


def _random_preview(rng: random.Random) -> map_preview.AreaPreview:
    return map_preview.AreaPreview(
        lanelet_ids=_random_ids(rng),
        polygon_count=rng.randint(0, 2),
        description=rng.choice(_TEXTS),
        map_loaded=rng.random() < 0.6,
        error=rng.choice(("", "", "no map")),
    )


def _random_kwargs(
    name: str, rng: random.Random, old: bool, complete: bool = False
) -> dict[str, Any]:
    """Keyword arguments for one *name*, each field given or left out.

    A required field is left out now and then, unless *complete*.  Nested
    points and areas are built with the oracle's classes when *old*, with the
    new ones otherwise, from the same draws.
    """
    choices: dict[str, Callable[[], Any]]
    required: tuple[str, ...]
    if name == "MapPoint":
        choices = {
            "kind": lambda: rng.choice(("spawn", "goal", "watched")),
            "owner_id": lambda: rng.choice(_TEXTS),
            "entity_id": lambda: rng.choice((None, "Ego", "NPC1")),
            "title": lambda: rng.choice(_TEXTS),
            "role": lambda: rng.choice(_TEXTS),
            "lanelet_id": lambda: _random_id(rng),
            "detail": lambda: rng.choice(_TEXTS),
            "note": lambda: rng.choice(_TEXTS),
            "bound": lambda: rng.random() < 0.5,
        }
        required = ("kind", "owner_id", "entity_id", "title", "role", "lanelet_id")
    elif name == "MapAreaView":
        choices = {
            "owner_id": lambda: rng.choice(_TEXTS),
            "entity_id": lambda: rng.choice((None, "Ego", "NPC1")),
            "title": lambda: rng.choice(_TEXTS),
            "preview": lambda: _random_preview(rng),
        }
        required = ("owner_id", "entity_id", "title", "preview")
    else:
        point = _OldMapPoint if old else map_places.MapPoint
        area = _OldMapAreaView if old else map_places.MapAreaView
        choices = {
            "points": lambda: [
                point(**_random_kwargs("MapPoint", rng, old, complete=True))
                for _ in range(rng.randint(0, 4))
            ],
            "swept_key": lambda: rng.choice(_TEXTS),
            "swept_label": lambda: rng.choice(_TEXTS),
            "pattern": lambda: rng.randint(-4, 40),
            "pattern_count": lambda: rng.choice((0, 0, 1, 2, 3, 7, 37, -1, -3)),
            "error": lambda: rng.choice(_TEXTS),
            "dropped": lambda: rng.choice(_TEXTS),
            "has_map": lambda: rng.random() < 0.5,
            "map_hint": lambda: rng.choice(_TEXTS),
            "areas": lambda: [
                area(**_random_kwargs("MapAreaView", rng, old, complete=True))
                for _ in range(rng.randint(0, 3))
            ],
        }
        required = ()
    kwargs = {key: make() for key, make in choices.items() if rng.random() < 0.8}
    if required and (complete or rng.random() < 0.97):
        for key in required:
            if key not in kwargs:
                kwargs[key] = choices[key]()
    return kwargs


def _behaviour(cls: type, kwargs: dict[str, Any], other: dict[str, Any]) -> list[Any]:
    """Everything observable about *cls* built from *kwargs*: construction,
    fields, properties, repr, equality with one built from *other*, hashing,
    and whether a field can be set."""
    name = cls.__name__.removeprefix("_Old")
    built = _outcome(lambda: cls(**kwargs))
    if built[0] == "raised":
        return [built]
    instance = cls(**kwargs)
    twin = cls(**kwargs)
    seen: list[Any] = [("fields", _plain(list(dataclasses.astuple(instance))))]
    seen.append(("repr", _repr(instance)))
    for prop in _PROPERTIES[name]:
        seen.append((prop, _outcome(lambda: getattr(instance, prop))))
    seen.append(("eq-self", _outcome(lambda: instance == twin)))
    seen.append(("eq-other", _outcome(lambda: instance == cls(**other))))
    seen.append(("hash", _outcome(lambda: hash(instance) == hash(twin))))
    first = dataclasses.fields(cls)[0].name
    seen.append(
        ("set", _outcome(lambda: setattr(instance, first, getattr(twin, first))))
    )
    return seen


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=lambda c: c.__name__)
def test_the_classes_match_the_old_code_on_random_inputs(old: type, new: type) -> None:
    name = new.__name__
    for case in range(3000):
        seeds = (20261206 + case, 1 + case)
        # The same draws build the old value from the oracles and the new one
        # from map_places, so nested points and areas match class for class.
        new_kwargs = _random_kwargs(name, random.Random(seeds[0]), old=False)
        old_kwargs = _random_kwargs(name, random.Random(seeds[0]), old=True)
        pick_same = random.Random(seeds[1]).random() < 0.4
        if pick_same:
            new_other, old_other = new_kwargs, old_kwargs
        else:
            new_other = _random_kwargs(name, random.Random(seeds[1]), old=False)
            old_other = _random_kwargs(name, random.Random(seeds[1]), old=True)
        assert _behaviour(new, new_kwargs, new_other) == _behaviour(
            old, old_kwargs, old_other
        ), case


def test_the_defaults_are_fresh_per_instance() -> None:
    for cls in (_OldMapView, map_places.MapView):
        a, b = cls(), cls()
        assert a.points is not b.points
        assert a.areas is not b.areas


def test_highlight_ids_lists_each_lanelet_once_in_order() -> None:
    preview = map_preview.AreaPreview(lanelet_ids=[5, 3, 9])
    view = map_places.MapView(
        points=[
            map_places.MapPoint("spawn", "Ego", "Ego", "Ego", "spawn", 3),
            map_places.MapPoint("goal", "Ego", "Ego", "Ego", "goal", 0),
            map_places.MapPoint("watched", "c", None, "C", "lanelet", 3),
        ],
        areas=[map_places.MapAreaView("c2", None, "Area", preview)],
    )
    assert view.highlight_ids == [3, 5, 9]
    assert view.areas_unmatched
    assert (view.next_pattern, view.previous_pattern) == (0, 0)
