"""How a case of one session is matched with the same case of another.

A case is keyed by its scenario and the overrides it ran with, less the
positional ones and Hydra's own (:func:`override_key`), and its outcome is
one of ``pass``, ``fail``, ``error`` or ``none`` (:func:`outcome_of`).
``scenario-difftest`` pairs the cases of two sets of runs so.
"""

from __future__ import annotations

from typing import Optional


__all__ = [
    "HYDRA_PREFIXES",
    "POSITIONAL_OVERRIDES",
    "outcome_of",
    "override_key",
    "own_override",
    "scenario_of",
]

#: An override that names the case by its position (the ODD sampler's
#: encoded case; a route case's place among the matches and their number,
#: which another match changes -- the expander leaves them out of the draws'
#: seed too, #2607), not by what it runs: left out of a case's key, so that
#: a case keeps its pair when a sweep's order or size changes (#3492).
POSITIONAL_OVERRIDES = (
    "odd_case=",
    "scenario.route.index=",
    "scenario.route.case_count=",
)

#: Overrides of a run that are not the case (Hydra's own).
HYDRA_PREFIXES = ("hydra.", "hydra/")


def scenario_of(label: str) -> str:
    """A case's label without its case number (``oneplanner/cut_in``)."""
    return label.split("#", 1)[0]


def outcome_of(errored: bool, passed: Optional[bool]) -> str:
    """``pass``, ``fail``, ``error`` (raised, or no result), or ``none``."""
    if errored:
        return "error"
    if passed is None:
        return "none"
    return "pass" if passed else "fail"


def own_override(override: str) -> bool:
    """Whether *override* says what the case runs: neither positional nor
    Hydra's own."""
    bare = override.lstrip("+")
    if any(bare.startswith(prefix) for prefix in POSITIONAL_OVERRIDES):
        return False
    return not any(bare.startswith(prefix) for prefix in HYDRA_PREFIXES)


def override_key(scenario: str, overrides: list[str]) -> Optional[str]:
    """What a case of *scenario* ran, by its *overrides* (less the positional
    ones and Hydra's, without a leading ``+``, sorted), to match it in another
    session; ``None`` when none is left."""
    own = sorted([o.lstrip("+") for o in overrides if own_override(o)])
    if not own:
        return None
    return f"{scenario}|" + "|".join(own)
