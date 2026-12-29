"""Which base case of a sweep each case drawn from the ODD is put on.

The pure half of :mod:`.expand`'s ODD sampling over a sweep with cases of its
own (constraints or a route search): the lanelet a base case is on, read off
its overrides; whether a drawn case's buckets for the attributes the map
decides fit a base case's; and, for each drawn case, the base case on a
lanelet in the most of the buckets it drew, the one run least so far among
equals.  A drawn case is given here by its buckets (``sample.buckets``), so
nothing here reads the sampler, the map or a config; :mod:`.expand` uses it.

And the overrides a case is written as: the config key one names
(:func:`override_key`), and a binding's write of one that must agree with
any other write of it (:func:`write_override`).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "case_lanelet",
    "choose_cases",
    "fits",
    "override_key",
    "write_override",
]


#: The key a route case names its spawn lanelet with.
_SPAWN_LANELET_KEY = "ego.spawn_lanelet_id"


def case_lanelet(case: Sequence[str]) -> Optional[int]:
    """The lanelet a base case is on, read off its overrides: its
    ``ego.spawn_lanelet_id`` (a route case's spawn), else its first
    ``*lanelet_id`` override.  The spawn first: a route case starts with
    its grid combination, which may set another ``*lanelet_id`` (#2919).

    A lanelet case is on the constraints' pick, which its overrides name only
    until a ``stop_line_offset`` walk-back moves the target key off it, so
    :mod:`.expand` carries each lanelet case's pick to the ODD's readings
    itself and reads this only for a case it holds no pick for (#2454)."""
    for item in case:
        key, _, value = item.lstrip("+").partition("=")
        if key == _SPAWN_LANELET_KEY:
            try:
                return int(value)
            except ValueError:
                return None
    for item in case:
        key, _, value = item.lstrip("+").partition("=")
        if key.endswith("lanelet_id"):
            try:
                return int(value)
            except ValueError:
                return None
    return None


def fits(
    drawn: Mapping[str, Optional[str]],
    buckets: Dict[str, str],
    attributes: Sequence[str],
) -> bool:
    """Whether a base case in *buckets* is in every bucket a drawn case drew
    (*drawn*, its ``buckets``) for those of *attributes* it drew.  A bucket
    drawn as ``None`` is undecided: only a base case that leaves the
    attribute undecided (out of *buckets*) is in it (#4435)."""
    for a in attributes:
        if a in drawn and buckets.get(a) != drawn[a]:
            return False
    return True


def choose_cases(
    drawn: Sequence[Mapping[str, Optional[str]]],
    buckets: List[Dict[str, str]],
    attributes: Sequence[str],
) -> Tuple[List[int], int]:
    """The base case for each drawn case (*drawn*, their ``buckets``), by
    index: one on a lanelet in every bucket the case drew for *attributes*,
    else in as many of them as any; among those, the one run least so far
    (the first of equals), so the cases are spread over as many lanelets as
    the buckets allow.  A bucket drawn as ``None`` is undecided, as in
    :func:`fits`.  Returns the indices and how many matched fully.

    Raises ValueError if there is a drawn case but no base case."""
    chosen: List[int] = []
    uses: List[int] = [0] * len(buckets)
    full = 0
    for sample in drawn:
        wanted: Dict[str, Optional[str]] = {}
        for a in attributes:
            if a in sample:
                wanted[a] = sample[a]
        scores: List[int] = []
        for b in buckets:
            score = 0
            for a, label in wanted.items():
                if b.get(a) == label:
                    score += 1
            scores.append(score)
        best = max(scores) if scores else 0
        if best == len(wanted):
            full += 1
        # The first of the best-scoring cases that is run least so far.
        index = -1
        for i in range(len(scores)):
            if scores[i] == best and (index < 0 or uses[i] < uses[index]):
                index = i
        if index < 0:
            raise ValueError("min() arg is an empty sequence")
        uses[index] += 1
        chosen.append(index)
    return chosen, full


def override_key(override: str) -> str:
    """The config key a Hydra override names: ``a.b`` of ``a.b=1``,
    ``+a.b=1``, ``++a.b=1`` and ``~a.b``."""
    return override.lstrip("~+").split("=", 1)[0]


def write_override(
    values: Dict[str, Tuple[str, Optional[str]]],
    key: str,
    value: str,
    writer: str,
    lanelet_id: int,
) -> None:
    """Set *key* to *value* in *values*, refusing a write that disagrees.

    A key without a writer holds the pick, which any write replaces.

    Raises:
        ValueError: If *key* was already written by another writer with a
            different value.
    """
    previous = values.get(key)
    if previous is not None and previous[1] is not None and previous[0] != value:
        raise ValueError(
            f"sweep.bindings disagree about {key} on lanelet {lanelet_id}: "
            f"{previous[1]} sets it to {previous[0]}, {writer} to {value}. "
            "Give a stop_line_approach binding the offset of its spawn's "
            "stop_line_offset, or drop one of the two."
        )
    written: Optional[str] = writer
    values[key] = (value, written)
