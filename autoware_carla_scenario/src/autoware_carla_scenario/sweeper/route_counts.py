"""How many cases a route sweep's logical scenario has, and what was drawn for each.

The pure half of :mod:`.expand`'s case count of a route sweep (#2813): each
case's ``scenario.route.case_count``, rewritten to the number of route cases
(the grid's combinations times their matches) that ``sweep.relations`` keep,
and the document parameters drawn for it, named under
:data:`DRAWN_PARAMS_KEY`.  The cases are given as their overrides and the key
document parameters are under as text, so nothing here reads a sweep, the
map or a config, and the library check compiles it (docs/typecheck.md);
:mod:`.expand` lays the cases out and uses it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

from .case_choice import override_key

__all__ = [
    "CASE_COUNT_KEY",
    "DRAWN_PARAMS_KEY",
    "route_case_key",
    "route_case_of",
    "with_route_counts",
    "without_case_count",
]

#: The key a route case's count of the logical scenario's cases is under.
CASE_COUNT_KEY = "scenario.route.case_count"

#: The key a route case names the parameters drawn for it with: those its
#: gate case does not key by (docs/gate.md, "Case coverage").
DRAWN_PARAMS_KEY = "scenario.route.drawn_params"


def route_case_key(overrides: Sequence[str]) -> str:
    """One text that tells *overrides* apart from every other sequence of
    overrides: each override after its length and a colon.  A route case's
    key in :func:`route_case_of`'s index (a text, where a tuple of any
    length is not a key Codon can hold)."""
    parts: List[str] = []
    for override in overrides:
        parts.append(f"{len(override)}:{override}")
    return "".join(parts)


def route_case_of(
    case: Sequence[str], index_of: Dict[str, int], lengths: Set[int]
) -> Optional[int]:
    """The index of the route case *case* was made from (each case of a
    route sweep starts with the overrides of its route case, whose
    :func:`route_case_key` *index_of* maps to its index, of one of
    *lengths*), or ``None``."""
    for length in lengths:
        key = route_case_key(case[:length])
        if key in index_of:
            return index_of[key]
    return None


def with_route_counts(
    cases: List[List[str]],
    route_cases: Sequence[Sequence[str]],
    judged: Sequence[Sequence[str]],
    held: Sequence[Sequence[str]],
    grid_keys: Set[str],
    params_key: str,
) -> List[List[str]]:
    """*cases*, each with ``scenario.route.case_count`` rewritten to the
    number of *route_cases* (the grid's combinations times their matches)
    that ``sweep.relations`` keep, and the document parameters drawn for it
    named (:data:`DRAWN_PARAMS_KEY`).

    A route case the relations dropped -- an N/A cell of the grid -- is not
    a case of the logical scenario, and a gate's case coverage must not
    count it against the runs (#2813): one is dropped when the relations
    judged cases of it (*judged*: one per route case, or the cases drawn
    from the ODD on it) and kept none (*held*).  A route case the ODD drew
    no case on still counts, as it does without relations.  The count is
    per route case, not per sample drawn for it.

    A parameter a case sets (``<params_key>.<name>``, *params_key* being
    ``scenario.params``) that is not one of *grid_keys* (enumerated or
    derived) was drawn for it: a distribution's sample or the ODD's.  Its
    run records it beside its gate case, not as part of the case, so the
    samples of one grid cell on one match are one case, as ``case_count``
    counts them (#2813).  A case with none drawn names none, as before."""
    index_of: Dict[str, int] = {}
    for i, route_case in enumerate(route_cases):
        index_of[route_case_key(route_case)] = i
    lengths: Set[int] = {len(route_case) for route_case in route_cases}
    judged_cases: Set[int] = set()
    for case in judged:
        found = route_case_of(case, index_of, lengths)
        if found is not None:
            judged_cases.add(found)
    held_cases: Set[int] = set()
    for case in held:
        found = route_case_of(case, index_of, lengths)
        if found is not None:
            held_cases.add(found)
    dropped = judged_cases - held_cases
    count = f"{CASE_COUNT_KEY}={len(route_cases) - len(dropped)}"
    prefix = f"{params_key}."
    out: List[List[str]] = []
    for case in cases:
        drawn = sorted(
            {
                key[len(prefix) :]
                for key in (override_key(o) for o in case)
                if key.startswith(prefix) and key not in grid_keys
            }
        )
        # In place: a case's overrides keep their order.
        rewritten = [count if override_key(o) == CASE_COUNT_KEY else o for o in case]
        if drawn:
            rewritten.append(f"++{DRAWN_PARAMS_KEY}=[{','.join(drawn)}]")
        out.append(rewritten)
    return out


def without_case_count(case: Sequence[str]) -> List[str]:
    """*case*'s overrides but the ones setting ``scenario.route.case_count``."""
    return [o for o in case if override_key(o) != CASE_COUNT_KEY]
