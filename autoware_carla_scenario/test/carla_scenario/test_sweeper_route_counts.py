"""A route sweep's case count and the parameters drawn for each case
(``sweeper.route_counts``, #2813), against what ``sweeper.expand`` computed
before it was split out, and that expand still computes the same through it."""

from __future__ import annotations

import random
from typing import Mapping, Sequence

import pytest

from autoware_carla_scenario.sweeper import expand
from autoware_carla_scenario.sweeper.case_choice import override_key
from autoware_carla_scenario.sweeper.route_counts import (
    DRAWN_PARAMS_KEY,
    route_case_key,
    route_case_of,
    with_route_counts,
    without_case_count,
)

# -- What sweeper.expand computed before the split (PARAMS_KEY inlined) --------

_MASTER_DRAWN_PARAMS_KEY = "scenario.route.drawn_params"


def _master_route_case_of(
    case: Sequence[str], index_of: Mapping[tuple[str, ...], int], lengths: set[int]
) -> int | None:
    for length in lengths:
        found = index_of.get(tuple(case[:length]))
        if found is not None:
            return found
    return None


def _master_with_route_counts(
    cases: list[list[str]],
    route_cases: Sequence[Sequence[str]],
    judged: Sequence[Sequence[str]],
    held: Sequence[Sequence[str]],
    grid_keys: set[str],
) -> list[list[str]]:
    PARAMS_KEY = "scenario.params"
    index_of = {tuple(case): i for i, case in enumerate(route_cases)}
    lengths = {len(case) for case in route_cases}
    dropped = {_master_route_case_of(case, index_of, lengths) for case in judged} - {
        _master_route_case_of(case, index_of, lengths) for case in held
    }
    dropped.discard(None)
    count = f"scenario.route.case_count={len(route_cases) - len(dropped)}"
    prefix = f"{PARAMS_KEY}."
    out: list[list[str]] = []
    for case in cases:
        drawn = sorted(
            {
                key[len(prefix) :]
                for key in (override_key(o) for o in case)
                if key.startswith(prefix) and key not in grid_keys
            }
        )
        rewritten = [
            count if override_key(o) == "scenario.route.case_count" else o for o in case
        ]
        if drawn:
            rewritten.append(f"++{_MASTER_DRAWN_PARAMS_KEY}=[{','.join(drawn)}]")
        out.append(rewritten)
    return out


def _master_without_case_count(case: Sequence[str]) -> list[str]:
    return [o for o in case if override_key(o) != "scenario.route.case_count"]


# -- Examples -----------------------------------------------------------------


def test_a_route_case_the_relations_dropped_is_not_counted() -> None:
    route_cases = [["a=1"], ["a=2"], ["a=3"]]
    cases = [["a=1", "scenario.route.case_count=3", "scenario.params.v=4"]]
    out = with_route_counts(
        cases,
        route_cases,
        judged=[["a=1", "x=1"], ["a=2", "x=1"]],
        held=[["a=1", "x=1"]],
        grid_keys=set(),
        params_key="scenario.params",
    )
    assert out == [
        ["a=1", "scenario.route.case_count=2", "scenario.params.v=4"]
        + [f"++{DRAWN_PARAMS_KEY}=[v]"]
    ]


def test_a_grid_key_is_not_named_as_drawn() -> None:
    out = with_route_counts(
        [["scenario.params.g=1", "++scenario.params.d=2"]],
        [],
        [],
        [],
        {"scenario.params.g"},
        "scenario.params",
    )
    assert out == [
        ["scenario.params.g=1", "++scenario.params.d=2", f"++{DRAWN_PARAMS_KEY}=[d]"]
    ]


def test_without_case_count() -> None:
    assert without_case_count(["a=1", "++scenario.route.case_count=4", "b=2"]) == [
        "a=1",
        "b=2",
    ]


def test_route_case_key_tells_cases_apart() -> None:
    assert route_case_key(["1:a"]) != route_case_key(["1", "a"])
    assert route_case_key(["a", "b"]) != route_case_key(["ab"])
    assert route_case_key([]) != route_case_key([""])
    assert route_case_key(["a", "b"]) == route_case_key(("a", "b"))


def test_route_case_of() -> None:
    route_cases = [["a=1"], ["a=1", "b=2"]]
    index_of = {route_case_key(c): i for i, c in enumerate(route_cases)}
    assert route_case_of(["a=1", "b=2", "c=3"], index_of, {2}) == 1
    assert route_case_of(["a=1", "c=3"], index_of, {1, 2}) == 0
    assert route_case_of(["c=3"], index_of, {1, 2}) is None


def test_expand_keeps_its_names() -> None:
    assert expand.DRAWN_PARAMS_KEY == _MASTER_DRAWN_PARAMS_KEY
    assert expand._without_case_count is without_case_count


# -- Against the code before the split ----------------------------------------

_ATOMS = (
    "a=1",
    "a=2",
    "+c=3",
    "++d=4",
    "scenario.route.case_count=7",
    "++scenario.route.case_count=1",
    "scenario.params.p=1",
    "++scenario.params.q=2.5",
    "scenario.params=3",
    "scenario.params.=0",
    "",
    "=",
    "nokey",
    "1:a",
    "a:b",
)


@pytest.mark.parametrize("seed", range(4))
def test_matches_the_code_before_the_split(seed: int) -> None:
    rng = random.Random(seed)

    def seq(n: int) -> list[str]:
        return [rng.choice(_ATOMS) for _ in range(n)]

    for _ in range(500):
        route_cases = [seq(rng.randint(0, 3)) for _ in range(rng.randint(0, 4))]
        if route_cases and rng.random() < 0.3:
            base = rng.choice(route_cases)
            route_cases.append(base[: rng.randint(0, len(base))])

        def from_route() -> list[str]:
            if route_cases and rng.random() < 0.8:
                return [*rng.choice(route_cases), *seq(rng.randint(0, 2))]
            return seq(rng.randint(0, 4))

        judged = [from_route() for _ in range(rng.randint(0, 5))]
        held = [c for c in judged if rng.random() < 0.5]
        cases = [from_route() for _ in range(rng.randint(0, 4))]
        grid_keys = set(rng.sample(["scenario.params.p", "a"], rng.randint(0, 2)))
        want = _master_with_route_counts(cases, route_cases, judged, held, grid_keys)
        assert (
            expand._with_route_counts(cases, route_cases, judged, held, grid_keys)
            == want
        )
        assert (
            with_route_counts(
                cases, route_cases, judged, held, grid_keys, "scenario.params"
            )
            == want
        )
        for case in cases:
            assert without_case_count(case) == _master_without_case_count(case)
        lengths = {len(c) for c in route_cases}
        old_index = {tuple(c): i for i, c in enumerate(route_cases)}
        new_index = {route_case_key(c): i for i, c in enumerate(route_cases)}
        for case in judged:
            assert route_case_of(case, new_index, lengths) == _master_route_case_of(
                case, old_index, lengths
            )
