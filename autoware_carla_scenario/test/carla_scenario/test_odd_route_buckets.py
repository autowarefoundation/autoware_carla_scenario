"""The metres a planned route spends in each bucket (``odd.route_buckets``).

The ``_OLD_*`` constants and ``_old_*()`` functions below are
``odd/route.py``'s ``MISSING_BUCKET``, ``UNDECIDED_BUCKET``,
``_round_buckets()`` and ``_in_bucket_order()``, and the loops of
``combine_route_coverage()`` that summed a batch's metres and listed the
labels no route reaches, as they were before they moved into the library
check, copied verbatim but for their names (and the loops wrapped in a
function).  What ``odd.route`` has now must do the same: return the same
value, of the same type and in the same order, or raise the same exception
with the same message.
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from autoware_carla_scenario.odd import route, route_buckets

# -- the oracles: odd/route.py as it was ---------------------------------------

_OLD_MISSING_BUCKET = "<missing>"
_OLD_UNDECIDED_BUCKET = "<undecided>"


def _old_round_buckets(
    buckets: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    return {a: {k: round(v, 3) for k, v in b.items()} for a, b in buckets.items()}


def _old_in_bucket_order(
    odd: Any, expected: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """*expected* with each attribute's buckets in its cover item's order, then the rest."""
    out: dict[str, dict[str, float]] = {}
    for attribute in odd.attributes:
        if attribute.item is None or attribute.name not in expected:
            continue
        buckets = expected[attribute.name]
        order = {label: i for i, label in enumerate(attribute.item.labels)}
        out[attribute.name] = dict(
            sorted(
                buckets.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0])
            )
        )
    for name, buckets in expected.items():
        out.setdefault(name, buckets)
    return out


def _old_sum(expected: dict[str, dict[str, float]], routes: list[Any]) -> None:
    for route_ in routes:
        for attribute_name, buckets in route_.expected_m.items():
            total = expected.setdefault(attribute_name, {})
            for label, metres in buckets.items():
                total[label] = total.get(label, 0.0) + metres


def _old_missing(item: Any, outside: set[str], reached: dict[str, float]) -> list[str]:
    missing = [
        label
        for label in item.labels
        if label not in outside and reached.get(label, 0.0) <= 0.0
    ]
    return missing


# -- examples ------------------------------------------------------------------


def test_route_re_exports_the_checked_helpers() -> None:
    assert route.MISSING_BUCKET == route_buckets.MISSING_BUCKET == _OLD_MISSING_BUCKET
    assert (
        route.UNDECIDED_BUCKET
        == route_buckets.UNDECIDED_BUCKET
        == _OLD_UNDECIDED_BUCKET
    )
    assert route._round_buckets is route_buckets.round_buckets
    assert route._in_label_order is route_buckets.in_label_order
    assert route._add_buckets is route_buckets.add_buckets
    assert route._unreached_labels is route_buckets.unreached_labels


def test_round_buckets() -> None:
    assert route_buckets.round_buckets({"a": {"x": 1.23456, "y": 2}}) == {
        "a": {"x": 1.235, "y": 2}
    }


def test_in_label_order_puts_unknown_labels_last_by_label() -> None:
    ordered = route_buckets.in_label_order(
        {"z": 1.0, "b": 2.0, "a": 3.0, "c": 4.0}, ["c", "a"]
    )
    assert list(ordered) == ["c", "a", "b", "z"]


def test_add_buckets_adds_in_place() -> None:
    total = {"a": 1.0}
    route_buckets.add_buckets(total, {"a": 2.0, "b": 0.5})
    assert total == {"a": 3.0, "b": 0.5}


def test_unreached_labels_leaves_out_reached_and_outside_ones() -> None:
    assert route_buckets.unreached_labels(
        ["a", "b", "c", "d"], {"b"}, {"a": 1.0, "c": 0.0, "d": -1.0}
    ) == ["c", "d"]


# -- the differential check ----------------------------------------------------


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    try:
        result = call()
    except Exception as error:  # noqa: BLE001 -- compared, not handled
        return ("raised", type(error), str(error))
    return ("returned", _shape(result))


def _shape(value: Any) -> Any:
    """*value* with its order and types kept, NaN compared by its repr."""
    if isinstance(value, dict):
        return ("dict", [(_shape(k), _shape(v)) for k, v in value.items()])
    if isinstance(value, list):
        return ("list", [_shape(v) for v in value])
    return (type(value).__name__, repr(value))


_LABELS = [
    "",
    "a",
    "b",
    "B",
    "a b",
    "0",
    "10",
    "9",
    _OLD_MISSING_BUCKET,
    _OLD_UNDECIDED_BUCKET,
    chr(0xE9),
    "e" + chr(0x301),
    chr(0x212A),
    "\U0001f600",
    chr(0),
    "\n",
]

_METRES: list[Any] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.0005,
    0.0015,
    2.675,
    1e-300,
    1e300,
    5e-324,
    1.7976931348623157e308,
    float("inf"),
    float("-inf"),
    float("nan"),
    0,
    3,
    True,
    10**30,
]


def _metre(rng: random.Random) -> Any:
    pick = rng.random()
    if pick < 0.3:
        return rng.choice(_METRES)
    if pick < 0.6:
        return rng.uniform(-1e4, 1e4)
    if pick < 0.8:
        return round(rng.uniform(-100.0, 100.0), rng.randint(0, 6))
    if pick < 0.95:
        return math.ldexp(rng.random(), rng.randint(-1074, 1023))
    return rng.choice([None, "1", [1.0]])


def _buckets(rng: random.Random, typed: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for _ in range(rng.randint(0, 6)):
        metres = _metre(rng)
        if typed and not isinstance(metres, (int, float)):
            metres = 1.0
        out[rng.choice(_LABELS)] = metres
    return out


def _labels(rng: random.Random) -> list[str]:
    return [rng.choice(_LABELS) for _ in range(rng.randint(0, 7))]


def test_the_helpers_do_what_the_old_code_did() -> None:
    rng = random.Random(3014)
    for _ in range(3000):
        # round_buckets(): typed metres, and now and then one of another type.
        nested = {
            rng.choice(_LABELS): _buckets(rng, rng.random() < 0.9)
            for _ in range(rng.randint(0, 4))
        }
        assert _outcome(lambda: route._round_buckets(nested)) == _outcome(
            lambda: _old_round_buckets(nested)
        ), nested

        # _in_bucket_order(), through in_label_order(), with a stand-in ODD.
        expected = {
            name: _buckets(rng)
            for name in rng.sample(["p", "q", "r", "s"], rng.randint(0, 4))
        }
        attributes = [
            SimpleNamespace(
                name=name,
                item=None
                if rng.random() < 0.2
                else SimpleNamespace(labels=_labels(rng)),
            )
            for name in rng.sample(["p", "q", "r", "t"], rng.randint(0, 4))
        ]
        odd: Any = SimpleNamespace(attributes=attributes)
        assert _outcome(lambda: route._in_bucket_order(odd, expected)) == _outcome(
            lambda: _old_in_bucket_order(odd, expected)
        ), (attributes, expected)

        # The batch's sum, through add_buckets().
        routes = [
            SimpleNamespace(
                expected_m={
                    rng.choice("pqrs"): _buckets(rng, rng.random() < 0.9)
                    for _ in range(rng.randint(0, 3))
                }
            )
            for _ in range(rng.randint(0, 4))
        ]
        start = {name: _buckets(rng) for name in rng.sample("pqrs", rng.randint(0, 4))}
        new_total = {k: dict(v) for k, v in start.items()}
        old_total = {k: dict(v) for k, v in start.items()}

        def new_sum(total: dict[str, Any] = new_total) -> dict[str, Any]:
            for route_ in routes:
                for attribute_name, buckets in route_.expected_m.items():
                    route._add_buckets(total.setdefault(attribute_name, {}), buckets)
            return total

        def old_sum(total: dict[str, Any] = old_total) -> dict[str, Any]:
            _old_sum(total, routes)
            return total

        assert _outcome(new_sum) == _outcome(old_sum), routes

        # The labels no route reaches.
        item = SimpleNamespace(labels=_labels(rng))
        outside = set(rng.sample(_LABELS, rng.randint(0, 4)))
        reached = _buckets(rng, rng.random() < 0.9)
        assert _outcome(
            lambda: route._unreached_labels(item.labels, outside, reached)
        ) == _outcome(lambda: _old_missing(item, outside, reached)), (
            item.labels,
            outside,
            reached,
        )


@pytest.mark.parametrize("labels", [[], ["a"], ["a", "a", "b"]])
def test_in_label_order_with_repeated_labels(labels: list[str]) -> None:
    buckets = {"b": 1.0, "a": 2.0, "c": 3.0}
    odd: Any = SimpleNamespace(
        attributes=[SimpleNamespace(name="x", item=SimpleNamespace(labels=labels))]
    )
    assert _shape(route._in_bucket_order(odd, {"x": buckets})) == _shape(
        _old_in_bucket_order(odd, {"x": buckets})
    )
