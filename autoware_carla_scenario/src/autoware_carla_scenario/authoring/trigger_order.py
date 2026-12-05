"""The order a document's triggers set its actions in: cycles and steps.

What :mod:`authoring.validator` checks of the order the actions' triggers
put them in -- the actions whose triggers wait on each other in a cycle
(:func:`trigger_cycle_findings`, #2771, over the strongly connected sets of
the triggers' references, :func:`cycle_sets`, and the shortest path round
one, :func:`cycle_path`), and a stored layout that draws an action level
with, or ahead of, an action it waits on (:func:`step_order_warnings`) --
over plain dicts and sets of action ids the validator reads off the
document.  Kept apart from the validator, which imports pydantic, so the
static check compiles these rules.  The validator turns the findings they
return back into its issues, in the order they are returned, and still
walks the condition trees itself: which actions a trigger refers to, and
which of them never fire.
"""

from __future__ import annotations

from collections import deque

__all__ = [
    "cycle_path",
    "cycle_sets",
    "step_order_warnings",
    "trigger_cycle_findings",
]


def cycle_sets(edges: dict[str, set[str]], order: dict[str, int]) -> list[set[str]]:
    """The strongly connected sets of two or more nodes of *edges*, in *order*.

    The documents are small (tens of actions), so each node's reach is simply
    searched rather than run through Tarjan's algorithm.
    """
    reach: dict[str, set[str]] = {}
    for start in edges:
        seen: set[str] = set()
        queue = deque(edges[start])
        while queue:
            node = queue.popleft()
            if node not in seen:
                seen.add(node)
                if node in edges:
                    queue.extend(edges[node])
        reach[start] = seen

    found: list[set[str]] = []
    covered: set[str] = set()
    for start in sorted(edges, key=lambda a: order[a]):
        if start in covered or start not in reach[start]:
            continue
        members = {n for n in reach[start] if n in reach and start in reach[n]}
        covered |= members
        found.append(members)
    return found


def cycle_path(
    source: str,
    target: str,
    edges: dict[str, set[str]],
    members: set[str],
    order: dict[str, int],
) -> list[str]:
    """The shortest path of one edge or more from *source* to *target* within
    *members*, both ends included: a cycle when they are the same node."""
    parents: dict[str, str] = {}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        successors: set[str] = edges[node] if node in edges else set()
        for succ in sorted(successors, key=lambda a: order[a]):
            if succ not in members:
                continue
            if succ == target:
                path = [node]
                while path[-1] != source:
                    path.append(parents[path[-1]])
                found = list(reversed(path))
                found.append(target)
                return found
            if succ not in parents:
                parents[succ] = node
                queue.append(succ)
    return [source, target]  # pragma: no cover -- both are on one cycle


def _names(members: set[str], order: dict[str, int]) -> str:
    """*members* quoted, in *order*, for a message."""
    return ", ".join(repr(a) for a in sorted(members, key=lambda a: order[a]))


def trigger_cycle_findings(
    edges: dict[str, set[str]], stuck: set[str], order: dict[str, int]
) -> list[tuple[str, str, str, str]]:
    """The cycles of actions whose triggers wait on each other (#2771), as
    ``(severity, path, message, action id)``: an error for each cycle among
    the actions that never fire (*stuck*), then a warning for each other
    cycle of references.

    *edges* maps each triggered action's id to the ids of the actions its
    trigger refers to (not its own), *stuck* is the largest set of those
    actions each of whose triggers the set itself blocks, and *order* is
    each action's index in the document.
    """
    found: list[tuple[str, str, str, str]] = []
    stuck_edges = {a: edges[a] & stuck for a in stuck}

    deadlocked: list[set[str]] = []
    for members in cycle_sets(stuck_edges, order):
        deadlocked.append(members)
        first = min(members, key=lambda a: order[a])
        cycle = cycle_path(first, first, stuck_edges, members, order)
        found.append(
            (
                "error",
                f"actions[{order[first]}].trigger",
                f"Triggers wait on each other in a cycle: {' -> '.join(cycle)}. "
                f"Each of {_names(members, order)} needs another of them to fire "
                "first, so none of them ever fires. Make one of them wait on "
                "something outside the cycle.",
                first,
            )
        )
    for members in cycle_sets(edges, order):
        if members in deadlocked:
            continue
        # Not all of them are stuck, or the stuck ones alone would form this
        # same set: start the cycle shown at one that can fire.
        source = min(members - stuck, key=lambda a: order[a])
        target = min(edges[source] & members, key=lambda a: order[a])
        cycle = [source]
        cycle.extend(cycle_path(target, source, edges, members, order))
        found.append(
            (
                "warning",
                f"actions[{order[source]}].trigger",
                f"Triggers refer to each other in a cycle: {' -> '.join(cycle)}. "
                "Not every link is needed -- one sits under an Any with another "
                "way to hold, or a Not that holds while its child is pending, or "
                f"waits for Standby -- so the cycle need not keep "
                f"{_names(members, order)} from firing, but none of them can be "
                "drawn after everything it waits on.",
                source,
            )
        )
    return found


def step_order_warnings(
    stated: dict[str, int],
    titles: dict[str, str],
    dependencies: dict[str, set[str]],
) -> list[tuple[str, str, str]]:
    """The actions a stored layout draws level with, or ahead of, an action
    their trigger waits on, as ``(path, message, action id)`` warnings.

    *stated* is the column each action's ``ui`` node states, by action id
    (only the actions whose node is stored), *titles* each action's title (or
    its type), and *dependencies* the ids each action's trigger waits on
    (:meth:`~.models.ScenarioDocument.action_dependencies`).
    """
    found: list[tuple[str, str, str]] = []
    for action_id, needs in dependencies.items():
        if action_id not in stated:
            continue
        for need in sorted(needs):
            if need not in stated or stated[action_id] > stated[need]:
                continue
            found.append(
                (
                    f"ui.nodes.{action_id}.column_hint",
                    f"{titles[action_id]!r} waits on {titles[need]!r} but is drawn "
                    f"in step {stated[action_id] + 1}, not after step "
                    f"{stated[need] + 1}. Nothing inside a step is ordered; the "
                    f"canvas repairs this on the next save.",
                    action_id,
                )
            )
    return found
