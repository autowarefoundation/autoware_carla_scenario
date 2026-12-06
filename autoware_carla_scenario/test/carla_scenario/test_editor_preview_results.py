"""What the Scenario Editor's map preview answers (``editor.preview_results``).

The ``_Old*`` classes below are ``editor/map_preview.py``'s ``SpawnOffset``,
``PreviewResult``, ``MapStatus`` and ``AreaPreview`` as they were before they
moved into the library check, copied verbatim but for their names.  What
``editor.preview_results`` has now, and ``editor.map_preview`` re-exports,
must behave the same: the same fields and defaults, the same properties,
equality, hashing, repr and frozenness, on every input.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from autoware_carla_scenario.editor import map_preview, preview_results

# -- the oracles: editor/map_preview.py as it was ------------------------------


@dataclass(frozen=True)
class _OldSpawnOffset:
    """Where a swept spawn's derived ``s`` puts it for one pick.

    Attributes:
        lanelet_id: The lanelet the spawn is on: the pick, the predecessor
            a ``stop_line_offset`` walks back to when the pick is too short,
            or the lanelet after the pick it walks forward to when the stop
            line is more than the offset past the pick's end (#2730).
        s: The offset along :attr:`lanelet_id`, or ``None`` when there is
            none to show.
        moved: Whether :attr:`lanelet_id` is not the pick.
        walked_forward: Whether it is a lanelet after the pick, from which
            the sweep then derives the case's other lanelets (#2730).
        error: Why the binding failed, which is also whether the sweep drops
            the pick.
    """

    lanelet_id: int
    s: Optional[float] = None
    moved: bool = False
    walked_forward: bool = False
    error: str = ""

    @property
    def dropped(self) -> bool:
        """Whether the sweep skips this pick because the binding failed."""
        return bool(self.error)


@dataclass
class _OldPreviewResult:
    """What a lanelet-search preview found.

    Attributes:
        searching: Whether the slot's lanelet is left to a constraint search.  A
            pinned one has nothing to evaluate: its lanelet is the one the
            picker is already outlining.
        matched_ids: Lanelet IDs satisfying the constraints.
        total: Lanelets in the map, for "37 of 812".
        constraint_count: How many top-level constraints were evaluated.
        map_loaded: Whether a map was available.
        error: Why the map or the constraints could not be evaluated.
    """

    searching: bool = True
    matched_ids: list[int] = field(default_factory=list)
    total: int = 0
    constraint_count: int = 0
    map_loaded: bool = False
    error: str = ""

    @property
    def highlight_ids(self) -> list[int]:
        """The lanelets the open map should outline: the matches.

        The viewer has a single highlight channel -- one outline colour, no
        second class -- so the set has to mean exactly one thing, and here it
        means "what the search found".  A pinned lanelet asks for no preview at
        all: the picker outlines it from the field itself.
        """
        return list(self.matched_ids)


@dataclass
class _OldMapStatus:
    """What the Scenario inspector says about the map, without fetching it.

    Everything here is answerable from disk, because the inspector re-renders on
    every keystroke: downloading a map is a button, not a consequence of typing
    into the field above it.

    Attributes:
        source: The source URI as the document holds it.
        error: Why the source cannot be used, if it cannot be parsed.
        cached: Whether the Lanelet2 map is on this machine already.
        provisioned: Whether it was found unpacked under the map root -- that
            is, downloaded by Autoware's own setup rather than by this editor.
        pinned: Whether the source names an exact commit.
        commit: The commit the cached copy is at, when that is known.
        lanelet2_path: The Lanelet2 file, once cached.
        xodr_path: The OpenDRIVE file, once it exists.
    """

    source: str = ""
    error: str = ""
    cached: bool = False
    provisioned: bool = False
    pinned: bool = False
    commit: str = ""
    lanelet2_path: Optional[Path] = None
    xodr_path: Optional[Path] = None

    @property
    def has_source(self) -> bool:
        """Whether the scenario names a map repository at all."""
        return bool(self.source)

    @property
    def needs_opendrive(self) -> bool:
        """Whether the map has no OpenDRIVE yet.

        Not a blocker for authoring.  A scenario is written against Lanelet2 --
        lanelets are what a spawn, a goal and a search all name -- so the
        preview and a sweep work without one.  A *run* needs it, and takes it
        from CARLA when it loads the world.
        """
        return self.cached and self.xodr_path is None


@dataclass
class _OldAreaPreview:
    """What an area of the map matches on the document's map.

    Attributes:
        lanelet_ids: The lanelets in it, which the map outlines.
        polygon_count: How many polygons of the polygon layer are in it; the
            viewer outlines lanelets only, so these are counted, not drawn.
        surface_count: How many raised or grooved parts of the roads' surface
            are in it, read from the OpenDRIVE map's OpenCRG grids; counted,
            not drawn, as polygons are.
        skipped: What of those grids could not be read, each said in words.
        description: The area in words ("crosswalks (lanelet 587)"), or
            ``""`` when its fields cannot be read (:attr:`error` says why).
        map_loaded: Whether the map was parsed, so the match is known.
        error: Why the area could not be matched -- one no map could hold, a
            picked lanelet of another ground -- or ``""``.
    """

    lanelet_ids: list[int] = field(default_factory=list)
    polygon_count: int = 0
    surface_count: int = 0
    skipped: list[str] = field(default_factory=list)
    description: str = ""
    map_loaded: bool = False
    error: str = ""

    @property
    def empty(self) -> bool:
        """Whether the map was matched and nothing on it is in the area: the
        run would say so, and the card never hold."""
        return (
            self.map_loaded
            and not self.error
            and not (self.lanelet_ids or self.polygon_count or self.surface_count)
        )


_PAIRS: list[tuple[type, type]] = [
    (_OldSpawnOffset, preview_results.SpawnOffset),
    (_OldPreviewResult, preview_results.PreviewResult),
    (_OldMapStatus, preview_results.MapStatus),
    (_OldAreaPreview, preview_results.AreaPreview),
]
_PROPERTIES: dict[str, tuple[str, ...]] = {
    "SpawnOffset": ("dropped",),
    "PreviewResult": ("highlight_ids",),
    "MapStatus": ("has_source", "needs_opendrive"),
    "AreaPreview": ("empty",),
}


def test_map_preview_re_exports_the_checked_values() -> None:
    assert map_preview.SpawnOffset is preview_results.SpawnOffset
    assert map_preview.PreviewResult is preview_results.PreviewResult
    assert map_preview.MapStatus is preview_results.MapStatus
    assert map_preview.AreaPreview is preview_results.AreaPreview


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=lambda c: c.__name__)
def test_the_classes_declare_the_old_fields(old: type, new: type) -> None:
    assert new.__name__ == old.__name__.removeprefix("_Old")
    assert dataclasses.is_dataclass(new)

    def shape(cls: type) -> list[tuple[Any, ...]]:
        return [
            (
                f.name,
                f.type,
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


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    """What *call* does: its value, or the type and message it raised."""
    try:
        value = call()
    except Exception as exc:  # noqa: BLE001 -- compared, not handled
        # An oracle's class is named _Old<name>, which its messages repeat.
        return ("raised", type(exc).__name__, str(exc).replace("_Old", ""))
    return ("returned", type(value).__name__, _plain(value))


def _plain(value: Any) -> Any:
    """*value* with NaN made comparable."""
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _repr(instance: Any) -> str:
    """The repr of *instance* without the ``_Old`` prefix of an oracle."""
    return repr(instance).removeprefix("_Old")


_TEXTS = ("", "x", "error", " ", "map://a?ref=1", "crosswalks (lanelet 587)")
_PATHS = (None, Path("a.osm"), Path("/m/b.xodr"), Path("."))


def _random_float(rng: random.Random) -> Optional[float]:
    return rng.choice(
        [
            None,
            0.0,
            -0.0,
            1.5,
            -2.25,
            math.inf,
            -math.inf,
            math.nan,
            rng.uniform(-1e3, 1e3),
        ]
    )


def _random_ids(rng: random.Random) -> list[int]:
    return [rng.randint(-5, 1000) for _ in range(rng.randint(0, 4))]


def _random_kwargs(name: str, rng: random.Random) -> dict[str, Any]:
    """Keyword arguments for one *name*, each field given or left out."""
    choices: dict[str, Callable[[], Any]]
    if name == "SpawnOffset":
        choices = {
            "lanelet_id": lambda: rng.randint(-3, 3000),
            "s": lambda: _random_float(rng),
            "moved": lambda: rng.random() < 0.5,
            "walked_forward": lambda: rng.random() < 0.5,
            "error": lambda: rng.choice(_TEXTS),
        }
    elif name == "PreviewResult":
        choices = {
            "searching": lambda: rng.random() < 0.5,
            "matched_ids": lambda: _random_ids(rng),
            "total": lambda: rng.randint(0, 900),
            "constraint_count": lambda: rng.randint(0, 5),
            "map_loaded": lambda: rng.random() < 0.5,
            "error": lambda: rng.choice(_TEXTS),
        }
    elif name == "MapStatus":
        choices = {
            "source": lambda: rng.choice(_TEXTS),
            "error": lambda: rng.choice(_TEXTS),
            "cached": lambda: rng.random() < 0.5,
            "provisioned": lambda: rng.random() < 0.5,
            "pinned": lambda: rng.random() < 0.5,
            "commit": lambda: rng.choice(("", "abc123", "0" * 40)),
            "lanelet2_path": lambda: rng.choice(_PATHS),
            "xodr_path": lambda: rng.choice(_PATHS),
        }
    else:
        choices = {
            "lanelet_ids": lambda: _random_ids(rng),
            "polygon_count": lambda: rng.randint(0, 3),
            "surface_count": lambda: rng.randint(0, 3),
            "skipped": lambda: [rng.choice(_TEXTS) for _ in range(rng.randint(0, 2))],
            "description": lambda: rng.choice(_TEXTS),
            "map_loaded": lambda: rng.random() < 0.5,
            "error": lambda: rng.choice(_TEXTS),
        }
    kwargs = {key: make() for key, make in choices.items() if rng.random() < 0.7}
    if name == "SpawnOffset" and rng.random() < 0.9:
        kwargs.setdefault("lanelet_id", rng.randint(0, 10))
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
    seen.append(("eq-self", instance == twin))
    seen.append(("eq-other", _outcome(lambda: instance == cls(**other))))
    seen.append(("hash", _outcome(lambda: hash(instance) == hash(twin))))
    first = dataclasses.fields(cls)[0].name
    seen.append(
        ("set", _outcome(lambda: setattr(instance, first, getattr(twin, first))))
    )
    return seen


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=lambda c: c.__name__)
def test_the_classes_match_the_old_code_on_random_inputs(old: type, new: type) -> None:
    rng = random.Random(20261207)
    name = new.__name__
    for _ in range(3000):
        kwargs = _random_kwargs(name, rng)
        other = rng.choice([kwargs, _random_kwargs(name, rng)])
        if "lanelet_id" not in other and name == "SpawnOffset":
            other = dict(other, lanelet_id=0)
        assert _behaviour(new, kwargs, other) == _behaviour(old, kwargs, other), kwargs


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=lambda c: c.__name__)
def test_the_defaults_are_fresh_per_instance(old: type, new: type) -> None:
    kwargs = {"lanelet_id": 1} if new.__name__ == "SpawnOffset" else {}
    for cls in (old, new):
        a, b = cls(**kwargs), cls(**kwargs)
        for f in dataclasses.fields(cls):
            if f.default_factory is not dataclasses.MISSING:
                assert getattr(a, f.name) is not getattr(b, f.name)


def test_highlight_ids_is_a_copy() -> None:
    result = preview_results.PreviewResult(matched_ids=[3, 1])
    ids = result.highlight_ids
    ids.append(9)
    assert result.matched_ids == [3, 1]
