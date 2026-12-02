"""Binding the set-level constraints wherever they sit in a constraint tree.

``find_matching_lanelets`` caches what each ``previous_of`` / ``following_of``
/ ``has_adjacent`` matches before it evaluates the tree.  The constraints of
the module say what they bind (``Constraint._bind_set_level``); a constraint
that only has an ``evaluate()`` -- not derived from ``Constraint`` -- is still
walked through its ``constraints`` / ``constraint``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from autoware_carla_scenario.sweeper import constraints as constraints_module
from autoware_carla_scenario.sweeper.constraints import (
    AndConstraint,
    Constraint,
    EqualsConstraint,
    FollowingOfConstraint,
    HasAdjacentConstraint,
    InSetConstraint,
    LaneletLengthConstraint,
    NotConstraint,
    OnRouteConstraint,
    OrConstraint,
    PreviousOfConstraint,
    create_routing_graph,
    find_matching_lanelets,
    parse_constraint,
)
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

_DATA = Path(__file__).resolve().parents[3] / "data"


class _Layer:
    """A lanelet layer: iterated over, and looked up by id."""

    def __init__(self, ids: list[int]) -> None:
        # No subtype: a road, as find_matching_lanelets reads it (#2730).
        self._lanelets = {i: SimpleNamespace(id=i, attributes={}) for i in ids}

    def __iter__(self) -> Any:
        return iter(self._lanelets.values())

    def __getitem__(self, lanelet_id: int) -> SimpleNamespace:
        return self._lanelets[lanelet_id]


class _Graph:
    """A routing graph of the chain 1 -> 2 -> 3 -> 4, with 5 left of 3."""

    _following: ClassVar[dict[int, list[int]]] = {1: [2], 2: [3], 3: [4]}
    _previous: ClassVar[dict[int, list[int]]] = {2: [1], 3: [2], 4: [3]}

    def following(self, lanelet: SimpleNamespace) -> list[SimpleNamespace]:
        return [SimpleNamespace(id=i) for i in self._following.get(lanelet.id, [])]

    def previous(self, lanelet: SimpleNamespace) -> list[SimpleNamespace]:
        return [SimpleNamespace(id=i) for i in self._previous.get(lanelet.id, [])]

    def left(self, lanelet: SimpleNamespace) -> SimpleNamespace | None:
        return SimpleNamespace(id=5) if lanelet.id == 3 else None

    def right(self, lanelet: SimpleNamespace) -> SimpleNamespace | None:
        return None


# Stand-ins for lanelet2's map and routing graph, so typed `Any`.
_MAP: Any = SimpleNamespace(laneletLayer=_Layer([1, 2, 3, 4, 5]))
_GRAPH: Any = _Graph()


class _DuckIs:
    """A constraint that only has evaluate(): no Constraint base.

    Built through :func:`_duck_is`, typed ``Any``: a duck-typed constraint
    works at run time but is no ``Constraint`` to a type checker.
    """

    def __init__(self, *ids: int) -> None:
        self.ids = ids

    def evaluate(self, lanelet: Any) -> bool:
        return bool(lanelet.id in self.ids)


def _duck_is(*ids: int) -> Any:
    return _DuckIs(*ids)


def _lanelet(lanelet_id: int) -> Any:
    """A stand-in for a lanelet2 lanelet, so typed ``Any``."""
    return SimpleNamespace(id=lanelet_id)


class _DuckAll:
    """A duck-typed composite holding its children as ``constraints``."""

    def __init__(self, *constraints: Any) -> None:
        self.constraints = constraints

    def evaluate(self, lanelet: Any) -> bool:
        return all(c.evaluate(lanelet) for c in self.constraints)


class _DuckNot:
    """A duck-typed composite holding its child as ``constraint``."""

    def __init__(self, constraint: Any) -> None:
        self.constraint = constraint

    def evaluate(self, lanelet: Any) -> bool:
        return not self.constraint.evaluate(lanelet)


class _AnyOf(Constraint):
    """A Constraint of someone else's, with children but no _bind_set_level."""

    def __init__(self, *constraints: Any) -> None:
        self.constraints = constraints

    def evaluate(self, lanelet: Any) -> bool:
        return any(c.evaluate(lanelet) for c in self.constraints)


def _match(*constraints: Any) -> list[int]:
    return find_matching_lanelets(list(constraints), _MAP, _GRAPH)


def test_set_level_constraints_are_bound_inside_the_combinators() -> None:
    previous = PreviousOfConstraint((EqualsConstraint(3),))
    following = FollowingOfConstraint((EqualsConstraint(1),))
    adjacent = HasAdjacentConstraint("left")
    assert _match(AndConstraint((previous, NotConstraint(adjacent)))) == [2]
    assert _match(OrConstraint((following, adjacent))) == [2, 3]


def test_a_duck_typed_constraint_still_matches() -> None:
    assert _match(_duck_is(2, 3)) == [2, 3]
    assert _match(AndConstraint((_duck_is(2, 3), HasAdjacentConstraint("left")))) == [3]
    assert _match(PreviousOfConstraint((_duck_is(4),))) == [3]


def test_a_duck_typed_composite_has_its_children_bound() -> None:
    assert _match(_DuckAll(PreviousOfConstraint((EqualsConstraint(3),)))) == [2]
    assert _match(_DuckNot(FollowingOfConstraint((EqualsConstraint(1),)))) == [
        1,
        3,
        4,
        5,
    ]


def test_a_derived_constraint_with_children_has_them_bound() -> None:
    assert _match(_AnyOf(PreviousOfConstraint((EqualsConstraint(3),)))) == [2]


def test_an_unbound_set_level_constraint_has_no_cached_ids() -> None:
    previous = PreviousOfConstraint((EqualsConstraint(3),))
    with pytest.raises(AttributeError):
        previous.evaluate(_lanelet(2))
    # The cache is no part of the comparison, the hash or the repr.
    _match(previous)
    assert previous == PreviousOfConstraint((EqualsConstraint(3),))
    assert hash(previous) == hash(PreviousOfConstraint((EqualsConstraint(3),)))
    assert "_cached_ids" not in repr(previous)


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def _neighbours(
    lanelet_map: Any, graph: Any, ids: set[int], previous: bool
) -> set[int]:
    """The lanelets one step before (or after) *ids*, read off the graph."""
    found: set[int] = set()
    for lanelet_id in ids:
        lanelet = lanelet_map.laneletLayer[lanelet_id]
        steps = graph.previous(lanelet) if previous else graph.following(lanelet)
        found.update(step.id for step in steps)
    return found


@pytest.mark.parametrize("cls", [PreviousOfConstraint, FollowingOfConstraint])
@pytest.mark.parametrize("prebuilt", [True, False])
def test_a_nested_set_level_tree_builds_one_graph_and_binds_once(
    nishishinjuku: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    cls: Any,
    prebuilt: bool,
) -> None:
    """#2372: no graph per nesting level, no child computed twice."""
    lanelet_map, graph = nishishinjuku
    adjacent_ids = HasAdjacentConstraint("left").find_matching_ids(lanelet_map, graph)
    once = _neighbours(lanelet_map, graph, adjacent_ids, cls is PreviousOfConstraint)
    expected = sorted(
        _neighbours(lanelet_map, graph, once, cls is PreviousOfConstraint)
    )

    builds: list[Any] = []
    adjacency_computations: list[Any] = []
    real_find = HasAdjacentConstraint.find_matching_ids

    def counted_build(lanelet_map: Any) -> Any:
        builds.append(lanelet_map)
        return graph

    def counted_find(self: Any, *args: Any, **kwargs: Any) -> set[int]:
        adjacency_computations.append(self)
        return real_find(self, *args, **kwargs)

    monkeypatch.setattr(constraints_module, "create_routing_graph", counted_build)
    monkeypatch.setattr(HasAdjacentConstraint, "find_matching_ids", counted_find)

    tree = cls((cls((HasAdjacentConstraint("left"),)),))
    matched = find_matching_lanelets([tree], lanelet_map, graph if prebuilt else None)
    assert matched == expected
    if cls is PreviousOfConstraint:
        assert len(matched) == 205
    assert len(builds) == (0 if prebuilt else 1)
    assert len(adjacency_computations) == 1


def test_the_base_class_is_not_a_constraint_itself() -> None:
    with pytest.raises(TypeError):
        Constraint()  # type: ignore[abstract]


def test_an_id_of_non_ascii_digits_is_refused_by_field() -> None:
    """#1612: ``"²".isdigit()`` is true but ``int("²")`` raises.

    #1676: refused by key, as ``in_set`` refuses it, not kept to match nothing.
    """
    assert EqualsConstraint("12").value == 12
    with pytest.raises(ValueError, match=r"equals\.value"):
        EqualsConstraint("²")


def test_quoted_ids_name_their_lanelets_in_in_set() -> None:
    """#1670: a digit string is an id, as ``equals`` reads one."""
    constraint = parse_constraint({"type": "in_set", "values": ["2", 4, "9"]})
    assert constraint == InSetConstraint((2, 4, 9))
    assert _match(constraint) == [2, 4]


def test_quoted_ids_name_their_lanelets_in_on_route() -> None:
    """#1670: a quoted route is that route, not one matching nothing."""
    constraint = parse_constraint({"type": "on_route", "lanelet_ids": ["1", "3"]})
    assert constraint == OnRouteConstraint((1, 3))
    assert _match(constraint) == [1, 3]


@pytest.mark.parametrize("cls", [InSetConstraint, OnRouteConstraint])
def test_valid_ids_match_as_before(cls: Any) -> None:
    """Ints, and whole floats (``equals`` matches ``2.0`` too), are kept."""
    assert _match(cls((2, 4))) == [2, 4]
    assert _match(cls((2.0, 4))) == [2, 4]
    assert _match(EqualsConstraint(2.0)) == [2]  # type: ignore[arg-type]
    assert _match(cls()) == ([] if cls is InSetConstraint else [1, 2, 3, 4, 5])


@pytest.mark.parametrize(
    ("type_id", "key"), [("in_set", "values"), ("on_route", "lanelet_ids")]
)
@pytest.mark.parametrize("bad", [True, 2.5, "two", "", " 2", "-2", "²", None])
def test_an_invalid_id_is_refused_by_field(type_id: str, key: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=rf"{type_id}\.{key}"):
        parse_constraint({"type": type_id, key: [1, bad]})


@pytest.mark.parametrize(
    ("type_id", "key"), [("in_set", "values"), ("on_route", "lanelet_ids")]
)
def test_a_string_is_no_list_of_ids(type_id: str, key: str) -> None:
    with pytest.raises(ValueError, match=rf"{type_id}\.{key}"):
        parse_constraint({"type": type_id, key: "12"})


@pytest.mark.parametrize(
    ("type_id", "key"), [("in_set", "values"), ("on_route", "lanelet_ids")]
)
def test_an_unresolved_reference_still_parses(type_id: str, key: str) -> None:
    """The editor and an export parse before Hydra resolves ``${...}``."""
    constraint = parse_constraint({"type": type_id, key: "${map.ids}"})
    assert _match(constraint) == []


@pytest.mark.parametrize("bad", ["10", True, float("nan"), float("inf"), None])
def test_lanelet_length_refuses_a_value_that_is_no_finite_number(bad: Any) -> None:
    """#1670: refused by key when parsed, not a bare TypeError when matched."""
    with pytest.raises(ValueError, match=r"lanelet_length\.value"):
        parse_constraint({"type": "lanelet_length", "value": bad})


def test_lanelet_length_keeps_a_valid_value() -> None:
    assert LaneletLengthConstraint(value=10).value == 10
    assert LaneletLengthConstraint("less_than", 5.5).value == 5.5


def test_lanelet_length_refuses_an_int_too_large_for_a_float() -> None:
    """Not a bare OverflowError: refused by key, the value described."""
    for huge in (10**400, -(10**400)):
        with pytest.raises(ValueError, match=r"lanelet_length\.value"):
            LaneletLengthConstraint(value=huge)
    # Too long for repr(): shown by its size.
    with pytest.raises(ValueError, match=r"lanelet_length\.value.*about 10\*\*"):
        LaneletLengthConstraint(value=10**5000)


def test_lanelet_length_takes_numpy_numbers_but_no_bool() -> None:
    np = pytest.importorskip("numpy")
    for number in (np.int64(10), np.float32(5.5), np.float64(2.0)):
        assert LaneletLengthConstraint(value=number).value == number
    for bad in (np.bool_(True), np.float32("nan"), np.float64("inf")):
        with pytest.raises(ValueError, match=r"lanelet_length\.value"):
            LaneletLengthConstraint(value=bad)


@pytest.mark.parametrize(
    ("type_id", "key"), [("in_set", "values"), ("on_route", "lanelet_ids")]
)
@pytest.mark.parametrize("bad", [None, 5, 2.0, True])
def test_a_non_iterable_is_no_list_of_ids(type_id: str, key: str, bad: Any) -> None:
    with pytest.raises(ValueError, match=rf"{type_id}\.{key}"):
        parse_constraint({"type": type_id, key: bad})


def test_an_empty_route_is_still_no_route() -> None:
    empties: tuple[Any, ...] = ([], ())
    for empty in empties:
        assert _match(parse_constraint({"type": "on_route", "lanelet_ids": empty})) == [
            1,
            2,
            3,
            4,
            5,
        ]
        assert _match(parse_constraint({"type": "in_set", "values": empty})) == []


@pytest.mark.parametrize(
    ("type_id", "key"), [("in_set", "values"), ("on_route", "lanelet_ids")]
)
@pytest.mark.parametrize("bad", ["${x} junk", "${a}${b}", "junk ${x}", "${}"])
def test_only_one_whole_reference_skips_validation(
    type_id: str, key: str, bad: str
) -> None:
    with pytest.raises(ValueError, match=rf"{type_id}\.{key}"):
        parse_constraint({"type": type_id, key: bad})
    # One reference, spaces around it, is still left for Hydra.
    assert _match(parse_constraint({"type": type_id, key: " ${map.ids} "})) == []


@pytest.mark.parametrize("cls", [InSetConstraint, OnRouteConstraint])
def test_whole_numbers_of_any_kind_name_their_lanelets(cls: Any) -> None:
    """numpy floats, Fractions and Decimals matched on master, and still do."""
    from decimal import Decimal
    from fractions import Fraction

    np = pytest.importorskip("numpy")
    ids = (np.float32(2.0), np.int64(3), Fraction(4, 1), Decimal("5"))
    constraint = cls(ids)
    assert _match(constraint) == [2, 3, 4, 5]
    assert all(type(i) is int for i in constraint._lookup)


@pytest.mark.parametrize(
    "bad",
    [
        "numpy-half",
        "numpy-nan",
        "numpy-bool",
        "fraction-half",
        "decimal-half",
        "decimal-nan",
        "decimal-inf",
    ],
)
def test_numbers_with_a_fraction_or_no_value_are_refused(bad: str) -> None:
    from decimal import Decimal
    from fractions import Fraction

    np = pytest.importorskip("numpy")
    value = {
        "numpy-half": np.float32(2.5),
        "numpy-nan": np.float32("nan"),
        "numpy-bool": np.bool_(True),
        "fraction-half": Fraction(5, 2),
        "decimal-half": Decimal("2.5"),
        "decimal-nan": Decimal("NaN"),
        "decimal-inf": Decimal("Infinity"),
    }[bad]
    with pytest.raises(ValueError, match=r"in_set\.values"):
        InSetConstraint((1, value))


def test_an_id_too_long_to_show_is_refused_by_field() -> None:
    """A huge non-whole element is described, not a bare repr() ValueError."""
    from fractions import Fraction

    with pytest.raises(ValueError, match=r"in_set\.values: .*Fraction"):
        InSetConstraint((Fraction(10**5000 + 1, 2),))  # type: ignore[arg-type]


def test_equals_keeps_valid_ids_as_before() -> None:
    """#1676: ints, digit strings and whole numbers still name their lanelet."""
    from decimal import Decimal
    from fractions import Fraction

    for value in (2, "2", 2.0, Fraction(2, 1), Decimal("2")):
        constraint = parse_constraint({"type": "equals", "value": value})
        assert constraint == EqualsConstraint(2)
        assert type(constraint.value) is int  # type: ignore[attr-defined]
        assert _match(constraint) == [2]
    assert EqualsConstraint().value == 0
    assert _match(EqualsConstraint(1001.0)) == []  # type: ignore[arg-type]


def test_equals_takes_numpy_ids_but_no_bool() -> None:
    np = pytest.importorskip("numpy")
    for value in (np.int64(3), np.float32(3.0)):
        assert _match(EqualsConstraint(value)) == [3]
    for bad in (np.bool_(True), np.float32(2.5), np.float64("nan")):
        with pytest.raises(ValueError, match=r"equals\.value"):
            EqualsConstraint(bad)


@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        2.5,
        float("nan"),
        float("inf"),
        " 2",
        "2 ",
        "-2",
        "",
        "two",
        "Any",
        "ANY",
        " any",
        "any ",
        None,
        [2],
    ],
)
def test_equals_refuses_an_invalid_id_by_field(bad: Any) -> None:
    """#1676: as ``in_set`` and ``on_route`` refuse it since #1670.

    ``True`` (YAML 1.1's ``yes`` / ``on``) no longer matches lanelet 1, and
    text other than the exact ``"any"`` wildcard no longer matches nothing.
    """
    with pytest.raises(ValueError, match=r"equals\.value"):
        parse_constraint({"type": "equals", "value": bad})


def test_equals_any_is_still_the_exact_wildcard() -> None:
    constraint = parse_constraint({"type": "equals", "value": "any"})
    assert constraint == EqualsConstraint("any")
    assert _match(constraint) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("reference", ["${sweep.lanelet}", " ${sweep.lanelet} "])
def test_equals_keeps_an_unresolved_reference(reference: str) -> None:
    """The editor and an export parse before Hydra resolves ``${...}``."""
    constraint = parse_constraint({"type": "equals", "value": reference})
    assert constraint.value == reference  # type: ignore[attr-defined]
    assert _match(constraint) == []


@pytest.mark.parametrize("bad", ["${x} junk", "${a}${b}", "${}"])
def test_equals_refuses_more_than_one_whole_reference(bad: str) -> None:
    with pytest.raises(ValueError, match=r"equals\.value"):
        parse_constraint({"type": "equals", "value": bad})


def test_an_invalid_equals_inside_a_tree_is_refused() -> None:
    """Inside ``not``, an id matching nothing would have matched everything."""
    with pytest.raises(ValueError, match=r"equals\.value"):
        parse_constraint(
            {"type": "not", "constraint": {"type": "equals", "value": "Any"}}
        )


def test_only_vehicle_lanelets_are_matched_but_inner_sets_see_every_one() -> None:
    """A crosswalk, walkway or road shoulder is no pick, whatever the
    constraints say; ``previous_of`` still finds what is before one (#2730)."""
    layer = _Layer([1, 2, 3, 4, 5])
    for lanelet_id, subtype in ((2, "crosswalk"), (4, "road_shoulder"), (5, "road")):
        layer[lanelet_id].attributes = {"subtype": subtype}
    lanelet_map: Any = SimpleNamespace(laneletLayer=layer)
    assert find_matching_lanelets([EqualsConstraint("any")], lanelet_map, _GRAPH) == [
        1,
        3,
        5,
    ]
    # 1 is before the crosswalk 2; 3 before the shoulder 4.
    previous = PreviousOfConstraint((InSetConstraint((2, 4)),))
    assert find_matching_lanelets([previous], lanelet_map, _GRAPH) == [1, 3]


def test_no_pedestrian_lanelet_or_shoulder_matches_on_nishishinjuku() -> None:
    """``not has_adjacent``, ``lanelet_length`` and ``not is_junction`` hold on
    an empty attribute: the first three constraints of ``lane_change_fail/left``
    matched 47 crosswalks, 3 road shoulders and a walkway (#2730)."""
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    constraint = parse_constraint(
        {
            "type": "and",
            "constraints": [
                {
                    "type": "not",
                    "constraint": {"type": "has_adjacent", "value": "left"},
                },
                {
                    "type": "lanelet_length",
                    "rule": "greater_than_or_equal",
                    "value": 15.0,
                },
                {"type": "not", "constraint": {"type": "is_junction"}},
            ],
        }
    )
    matched = find_matching_lanelets(
        [constraint], lanelet_map, create_routing_graph(lanelet_map)
    )
    subtypes = {str(lanelet_map.laneletLayer[i].attributes["subtype"]) for i in matched}
    assert matched and subtypes == {"road"}
    # The road shoulder pedestrian_dart_out spawned its ego on.
    assert 3013132 not in matched
