"""The validator's trigger-cycle and step-order checks, moved into the checked
:mod:`~autoware_carla_scenario.authoring.trigger_order`.

The validator walked the document for them; the checks now take the
references, the stuck actions, the columns and the titles it reads off it,
rewritten for Codon (``dict.get()`` with a ``()`` default as a membership
test, a list built without ``*`` unpacking).  These tests hold them to the
code they replace over many generated graphs, issue for issue and in the
same order, exceptions included.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any

import pytest

from autoware_carla_scenario.authoring.trigger_order import (
    cycle_path,
    cycle_sets,
    step_order_warnings,
    trigger_cycle_findings,
)

# ---------------------------------------------------------------------------
# The code the validator ran before, verbatim but for the names.
# ---------------------------------------------------------------------------


def _old_cycle_sets(
    edges: dict[str, set[str]], order: dict[str, int]
) -> list[set[str]]:
    reach: dict[str, set[str]] = {}
    for start in edges:
        seen: set[str] = set()
        queue = deque(edges[start])
        while queue:
            node = queue.popleft()
            if node not in seen:
                seen.add(node)
                queue.extend(edges.get(node, ()))
        reach[start] = seen

    found: list[set[str]] = []
    covered: set[str] = set()
    for start in sorted(edges, key=lambda a: order[a]):
        if start in covered or start not in reach[start]:
            continue
        members = {n for n in reach[start] if start in reach.get(n, ())}
        covered |= members
        found.append(members)
    return found


def _old_path(
    source: str,
    target: str,
    edges: dict[str, set[str]],
    members: set[str],
    order: dict[str, int],
) -> list[str]:
    parents: dict[str, str] = {}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for succ in sorted(edges.get(node, ()), key=lambda a: order[a]):
            if succ not in members:
                continue
            if succ == target:
                path = [node]
                while path[-1] != source:
                    path.append(parents[path[-1]])
                return [*reversed(path), target]
            if succ not in parents:
                parents[succ] = node
                queue.append(succ)
    return [source, target]


class _Collector:
    def __init__(self) -> None:
        self.issues: list[tuple[str, str, str, str]] = []

    def error(self, path: str, message: str, object_id: str) -> None:
        self.issues.append(("error", path, message, object_id))

    def warn(self, path: str, message: str, object_id: str) -> None:
        self.issues.append(("warning", path, message, object_id))


def _old_cycles(
    out: _Collector, edges: dict[str, set[str]], stuck: set[str], order: dict[str, int]
) -> None:
    stuck_edges = {a: edges[a] & stuck for a in stuck}

    def names(members: set[str]) -> str:
        return ", ".join(repr(a) for a in sorted(members, key=lambda a: order[a]))

    deadlocked: list[set[str]] = []
    for members in _old_cycle_sets(stuck_edges, order):
        deadlocked.append(members)
        first = min(members, key=lambda a: order[a])
        cycle = _old_path(first, first, stuck_edges, members, order)
        out.error(
            f"actions[{order[first]}].trigger",
            f"Triggers wait on each other in a cycle: {' -> '.join(cycle)}. "
            f"Each of {names(members)} needs another of them to fire first, so "
            "none of them ever fires. Make one of them wait on something "
            "outside the cycle.",
            first,
        )
    for members in _old_cycle_sets(edges, order):
        if members in deadlocked:
            continue
        source = min(members - stuck, key=lambda a: order[a])
        target = min(edges[source] & members, key=lambda a: order[a])
        cycle = [source, *_old_path(target, source, edges, members, order)]
        out.warn(
            f"actions[{order[source]}].trigger",
            f"Triggers refer to each other in a cycle: {' -> '.join(cycle)}. "
            "Not every link is needed -- one sits under an Any with another "
            "way to hold, or a Not that holds while its child is pending, or "
            f"waits for Standby -- so the cycle need not keep {names(members)} "
            "from firing, but none of them can be drawn after everything it "
            "waits on.",
            source,
        )


def _old_step(
    out: _Collector,
    stated: dict[str, Any],
    titles: dict[str, str],
    dependencies: dict[str, set[str]],
) -> None:
    for action_id, needs in dependencies.items():
        if action_id not in stated:
            continue
        for need in sorted(needs):
            if need not in stated or stated[action_id] > stated[need]:
                continue
            out.warn(
                f"ui.nodes.{action_id}.column_hint",
                f"{titles[action_id]!r} waits on {titles[need]!r} but is drawn "
                f"in step {stated[action_id] + 1}, not after step "
                f"{stated[need] + 1}. Nothing inside a step is ordered; the "
                f"canvas repairs this on the next save.",
                action_id,
            )


def _outcome(fn: Any, *args: Any) -> tuple[Any, ...]:
    try:
        return ("ok", fn(*args))
    except Exception as exc:  # noqa: BLE001 -- the same error, whichever it is
        return ("raised", type(exc), str(exc))


def _new_cycles(
    edges: dict[str, set[str]], stuck: set[str], order: dict[str, int]
) -> list[tuple[str, str, str, str]]:
    return trigger_cycle_findings(edges, stuck, order)


def _old_cycle_issues(
    edges: dict[str, set[str]], stuck: set[str], order: dict[str, int]
) -> list[tuple[str, str, str, str]]:
    out = _Collector()
    _old_cycles(out, edges, stuck, order)
    return out.issues


def _new_step(
    stated: dict[str, Any], titles: dict[str, str], dependencies: dict[str, set[str]]
) -> list[tuple[str, str, str, str]]:
    return [
        ("warning", where, message, action_id)
        for where, message, action_id in step_order_warnings(
            stated, titles, dependencies
        )
    ]


def _old_step_issues(
    stated: dict[str, Any], titles: dict[str, str], dependencies: dict[str, set[str]]
) -> list[tuple[str, str, str, str]]:
    out = _Collector()
    _old_step(out, stated, titles, dependencies)
    return out.issues


def _graph(
    rng: random.Random, malformed: bool
) -> tuple[list[str], dict[str, set[str]], dict[str, int]]:
    ids = rng.sample(["a", "b", "c", "d", "e", "f", "", "a'b"], rng.randint(0, 8))
    extra = ["zz"] if malformed else []
    edges = {
        a: {b for b in ids + extra if rng.random() < 0.3 and (malformed or b != a)}
        for a in ids
        if rng.random() < 0.85
    }
    order = {a: i for i, a in enumerate(ids)}
    if malformed and order and rng.random() < 0.3:
        del order[rng.choice(list(order))]
    return ids, edges, order


@pytest.mark.parametrize("seed", range(4))
def test_the_checks_match_the_validator_s_old_code(seed: int) -> None:
    rng = random.Random(seed)
    for case in range(1500):
        malformed = case % 3 == 0
        ids, edges, order = _graph(rng, malformed)
        assert _outcome(cycle_sets, edges, order) == _outcome(
            _old_cycle_sets, edges, order
        )
        members = set(rng.sample(ids, rng.randint(0, len(ids))))
        source = rng.choice([*ids, "zz"])
        target = rng.choice([*ids, "zz"])
        assert _outcome(cycle_path, source, target, edges, members, order) == (
            _outcome(_old_path, source, target, edges, members, order)
        )
        pool = [*ids, "zz"] if malformed else list(edges)
        stuck = {a for a in pool if rng.random() < 0.5}
        assert _outcome(_new_cycles, edges, stuck, order) == _outcome(
            _old_cycle_issues, edges, stuck, order
        )
        stated: dict[str, Any] = {
            a: rng.randint(-1, 4) for a in ids if rng.random() < 0.7
        }
        if malformed and stated and rng.random() < 0.2:
            stated[rng.choice(list(stated))] = None
        titles = {
            a: rng.choice([a, f"t'{a}"])
            for a in ids
            if not malformed or rng.random() < 0.9
        }
        assert _outcome(_new_step, stated, titles, edges) == _outcome(
            _old_step_issues, stated, titles, edges
        )


def test_a_deadlock_is_an_error_and_a_wider_cycle_a_warning() -> None:
    order = {"a_one": 0, "a_two": 1, "a_three": 2}
    edges = {
        "a_one": {"a_two", "a_three"},
        "a_two": {"a_one"},
        "a_three": {"a_one"},
    }
    found = trigger_cycle_findings(edges, {"a_one", "a_two"}, order)
    assert [(severity, path, ref) for severity, path, _, ref in found] == [
        ("error", "actions[0].trigger", "a_one"),
        ("warning", "actions[2].trigger", "a_three"),
    ]
    assert "a_one -> a_two -> a_one" in found[0][2]
    assert "a_three -> a_one -> a_three" in found[1][2]


def test_an_action_drawn_level_with_what_it_waits_on_is_warned_of() -> None:
    found = step_order_warnings(
        {"a_one": 0, "a_two": 0}, {"a_one": "One", "a_two": "Two"}, {"a_two": {"a_one"}}
    )
    assert found == [
        (
            "ui.nodes.a_two.column_hint",
            "'Two' waits on 'One' but is drawn in step 1, not after step 1. "
            "Nothing inside a step is ordered; the canvas repairs this on the "
            "next save.",
            "a_two",
        )
    ]
