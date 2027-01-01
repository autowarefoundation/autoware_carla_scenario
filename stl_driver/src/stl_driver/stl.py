# SPDX-License-Identifier: Apache-2.0
"""Signal Temporal Logic to write rules in: a small DSL that builds the core's
formula tree.

A formula here is plain data. It is evaluated by the Rust core
(``stl_driver._core``), which reads it as JSON (`Formula.to_ast`); nothing
in this module computes a robustness itself. The semantics are the core's
(``core/src/stl.rs``):

* ``column(name, Col.X) > c`` is ``x - c``, ``< c`` is ``c - x``.
* ``And``/``Or`` take the min/max of their operands (``a & b``, ``a | b``),
  ``Not`` negates (``~a``), ``Implies(a, b)`` is ``max(-a, b)``.
* ``Always``/``Eventually`` take the min/max over a window of timestep
  *indices* ``[a, b]`` (``None`` for unbounded), and a rule's robustness is
  the value at ``t = 0``.

Every rule reads the ``[T, D]`` signal of one of three schemas: the plan's
(`Col`), the route ahead's (`SCol`, for the signalling rules) and the recent
past's (`PCol`, for the passing rules). Their columns are *slacks* --
quantities that should stay positive -- so each rule compares against 0.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from stl_driver import _core
from stl_driver.config import _dumps

__all__ = [
    "Always",
    "And",
    "Col",
    "Eventually",
    "Formula",
    "Implies",
    "Not",
    "Or",
    "PCol",
    "Predicate",
    "Rule",
    "RuleSet",
    "SCol",
    "column",
    "validate_rules",
]


class Col(IntEnum):
    """Column index of each quantity in the driving signal (one row per plan step)."""

    #: Speed along the plan, m/s; never negative.
    SPEED = 0
    #: Longitudinal acceleration as commanded, m/s^2.
    ACCEL = 1
    #: Longitudinal jerk, m/s^3.
    JERK = 2
    #: Signed offset from the route centreline, positive left, m; while a pass
    #: is under way, past the lane's half width, as ``lane_keeping`` reads it
    #: against the road the pass was granted (the core's ``rollout::lane_offset``).
    LATERAL_OFFSET = 3
    #: Lateral acceleration implied by the planned path, m/s^2.
    LATERAL_ACCEL = 4
    #: Clearance to the nearest predicted actor, less the collision margin, m.
    CLEARANCE = 5
    #: Bumper-to-bumper gap to the lead less the RSS safe distance, m.
    HEADWAY_SLACK = 6
    #: Room left to stop at the stop line, m.
    STOP_SLACK = 7
    #: ``+gate_magnitude_m`` when a red or amber light governs us, ``-gate`` else.
    LIGHT_GATE = 8
    #: Distance from the plan to the end of the published route, m.
    ROUTE_SLACK = 9
    #: Distance covered so far, less what `makes_progress` asks for, m.
    PROGRESS_SLACK = 10
    #: Target speed less the planned speed, saturated below the limit, m/s.
    SPEED_HEADROOM = 11
    #: `CLEARANCE` to the actors that can obstruct us, m.
    OBSTRUCTION = 12
    #: Room left to stop at the end of a route that ends, m.
    ROUTE_END_SLACK = 13
    #: The hard speed zones' limit less the planned speed, saturated below it
    #: like `SPEED_HEADROOM`; the saturation where none applies, m/s.
    ZONE_HEADROOM = 14
    #: Room left to stop at a stop line no light governs, m.
    SIGN_SLACK = 15
    #: ``+gate_magnitude_m`` while such a line is still to be stopped at,
    #: ``-gate`` else.
    SIGN_GATE = 16
    #: Room left to stop before a crosswalk a pedestrian is at, m.
    CROSSWALK_SLACK = 17
    #: ``+gate_magnitude_m`` while a pedestrian is at that crosswalk,
    #: ``-gate`` else.
    CROSSWALK_GATE = 18
    #: Bumper-to-bumper gap to the lead less the RSS safe distance at the
    #: lead's own speed, m: what ``makes_progress`` is gated on.
    LEAD_ROOM = 19
    #: Centre-to-centre gap to the lead along the route less
    #: ``limits.time_headway_s`` times the planned speed, m -- or, where the
    #: plan braking as hard as the comfort envelope allows is short of that
    #: too, less that plan's shortfall (``time_headway``, docs/RULES.md); the
    #: saturation with no lead or no such requirement.
    TIME_HEADWAY_SLACK = 20


class SCol(IntEnum):
    """Column index of each quantity in the signalling signal (one row per
    `Signalling.sample_m` of route ahead)."""

    #: The route's heading less the ego's, degrees, positive to the left.
    LEFT_SWING = 0
    #: The same, positive to the right.
    RIGHT_SWING = 1
    #: ``+gate_deg`` when the candidate shows the left indicator, ``-gate_deg`` else.
    INDICATE_LEFT = 2
    INDICATE_RIGHT = 3
    #: ``+gate_deg`` when the left indicator is lit now, ``-gate_deg`` else.
    LIT_LEFT = 4
    LIT_RIGHT = 5
    #: `Signalling.turn_lead_m` less how far ahead the next left turn starts,
    #: m; ``-gate_deg`` when none starts within it.
    LEFT_TURN_LEAD = 6
    RIGHT_TURN_LEAD = 7
    #: ``+gate_deg`` while the ego has to move `Signalling.lane_change_min_m`
    #: or more to the left to where it is asked to drive, ``-gate_deg`` else.
    LEFT_LANE_CHANGE = 8
    RIGHT_LANE_CHANGE = 9
    #: ``+gate_deg`` while it is still more than
    #: `Signalling.lane_change_settled_m` to the right of where it is asked to
    #: drive (so has to move left), ``-gate_deg`` else.
    LEFT_ACROSS = 10
    RIGHT_ACROSS = 11


class PCol(IntEnum):
    """Column index of each quantity in the passing signal (one row per
    `Passing.sample_s` of the past, now first)."""

    BLOCKED = 0
    PARKED = 1
    RED = 2
    PASS = 3
    PASSING = 4


#: Which schema each column enum is, as the core names it.
SCHEMAS: dict[type[IntEnum], str] = {Col: "driving", SCol: "signalling", PCol: "passing"}


class Formula:
    """An STL formula: build with the classes below and the operators."""

    def to_ast(self) -> dict[str, Any]:
        """The formula as the core reads it (``core/src/stl.rs``'s ``Formula``)."""
        raise NotImplementedError

    def to_json(self) -> str:
        return _dumps(self.to_ast())

    def __and__(self, other: Formula) -> And:
        # `a & b & c` is one conjunction of three, as STLCG++ flattened it.
        if isinstance(self, And):
            return And(*self.args, other)
        return And(self, other)

    def __or__(self, other: Formula) -> Or:
        if isinstance(self, Or):
            return Or(*self.args, other)
        return Or(self, other)

    def __invert__(self) -> Not:
        return Not(self)

    def robustness(self, signal: Any, *, temperature: float | None = None) -> float:
        """The robustness on ``signal`` (``[T, D]`` rows): its value at ``t = 0``,
        exact, or softmax-smoothed at the inverse ``temperature``. Evaluated by
        the core."""
        return _core.robustness(self.to_json(), _rows(signal), temperature)

    def trace(self, signal: Any, *, temperature: float | None = None) -> list[float]:
        """The robustness at every row of ``signal``."""
        return _core.trace(self.to_json(), _rows(signal), temperature)


def _rows(signal: Any) -> list[list[float]]:
    rows = signal.tolist() if hasattr(signal, "tolist") else signal
    return [[float(value) for value in row] for row in rows]


@dataclass(frozen=True)
class Column:
    """A named column of a signal; compare it with a number to make a predicate."""

    name: str
    index: int

    def __gt__(self, value: float) -> Predicate:  # type: ignore[override]
        return Predicate(self, ">", float(value))

    def __ge__(self, value: float) -> Predicate:  # type: ignore[override]
        return Predicate(self, ">=", float(value))

    def __lt__(self, value: float) -> Predicate:  # type: ignore[override]
        return Predicate(self, "<", float(value))

    def __le__(self, value: float) -> Predicate:  # type: ignore[override]
        return Predicate(self, "<=", float(value))


def column(name: str, index: int) -> Column:
    """Column ``index`` of the signal, called ``name`` where it is shown."""
    return Column(name, int(index))


@dataclass(frozen=True, eq=True)
class Predicate(Formula):
    """``column cmp value``: ``x - c`` for ``>``, ``c - x`` for ``<``."""

    column: Column
    cmp: str
    value: float

    def to_ast(self) -> dict[str, Any]:
        return {
            "op": "predicate",
            "column": self.column.index,
            "cmp": self.cmp,
            "value": self.value,
        }

    def __str__(self) -> str:
        return f"{self.column.name} {self.cmp} {self.value:g}"


@dataclass(frozen=True, eq=True)
class Not(Formula):
    arg: Formula

    def to_ast(self) -> dict[str, Any]:
        return {"op": "not", "arg": self.arg.to_ast()}

    def __str__(self) -> str:
        return f"¬({self.arg})"


class _Nary(Formula):
    op = ""
    symbol = ""

    def __init__(self, *args: Formula) -> None:
        if not args:
            raise ValueError(f"an {type(self).__name__} needs at least one operand")
        self.args: tuple[Formula, ...] = tuple(args)

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and other.args == self.args  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.args))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, self.args))})"

    def to_ast(self) -> dict[str, Any]:
        return {"op": self.op, "args": [arg.to_ast() for arg in self.args]}

    def __str__(self) -> str:
        return f" {self.symbol} ".join(f"({arg})" for arg in self.args)


class And(_Nary):
    """The conjunction: the minimum of its operands."""

    op = "and"
    symbol = "∧"


class Or(_Nary):
    """The disjunction: the maximum of its operands."""

    op = "or"
    symbol = "∨"


@dataclass(frozen=True, eq=True)
class Implies(Formula):
    """``max(-lhs, rhs)``."""

    lhs: Formula
    rhs: Formula

    def to_ast(self) -> dict[str, Any]:
        return {"op": "implies", "lhs": self.lhs.to_ast(), "rhs": self.rhs.to_ast()}

    def __str__(self) -> str:
        return f"({self.lhs}) ⇒ ({self.rhs})"


def _interval(interval: Sequence[float | None] | None) -> tuple[int, int | None] | None:
    if interval is None:
        return None
    lower, upper = interval
    if lower is None or not float(lower).is_integer() or lower < 0:
        raise ValueError(f"an interval is [lower, upper] in timestep indices, got {interval!r}")
    if upper is None or (isinstance(upper, float) and math.isinf(upper) and upper > 0):
        return int(lower), None
    # A fractional bound would be cut down a step by `int`, and a window ending
    # before it starts is empty: the core would have nothing to reduce over.
    if not float(upper).is_integer():
        raise ValueError(f"an interval is [lower, upper] in timestep indices, got {interval!r}")
    if upper < lower:
        raise ValueError(f"interval [{int(lower)}, {int(upper)}] is empty")
    return int(lower), int(upper)


class _Temporal(Formula):
    op = ""
    symbol = ""

    def __init__(self, arg: Formula, interval: Sequence[float | None] | None = None) -> None:
        self.arg = arg
        #: ``(lower, upper)`` in timestep indices, ``upper`` ``None`` for
        #: unbounded; ``None`` for ``[0, inf)``.
        self.interval = _interval(interval)

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and other.arg == self.arg  # type: ignore[attr-defined]
            and other.interval == self.interval  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.arg, self.interval))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.arg!r}, interval={self.interval!r})"

    def to_ast(self) -> dict[str, Any]:
        interval = None if self.interval is None else list(self.interval)
        return {"op": self.op, "arg": self.arg.to_ast(), "interval": interval}

    def __str__(self) -> str:
        if self.interval is None:
            window = ""
        else:
            lower, upper = self.interval
            window = f"[{lower}, {'inf' if upper is None else upper}]"
        return f"{self.symbol}{window}({self.arg})"


class Always(_Temporal):
    """``arg`` holds at every step of the window: the minimum over it."""

    op = "always"
    symbol = "□"


class Eventually(_Temporal):
    """``arg`` holds at some step of the window: the maximum over it."""

    op = "eventually"
    symbol = "◇"


@dataclass(frozen=True)
class Rule:
    """One named clause of the specification.

    ``weight`` is its pull in the objective the search ascends; ``margin`` how
    much slack is enough (the objective saturates the rule around it); ``hard``
    whether a violation may summon the emergency plan; ``priority``, above 0,
    ranks plans keeping the rule (or breaking it least) ahead of the objective
    (``core/src/ruleset.rs``'s ``Rule::priority``); ``unbounded_penalty``
    whether a violation is scored as a hard rule's is -- linearly, without
    limit -- although the rule is soft.
    """

    name: str
    formula: Formula
    weight: float
    margin: float
    hard: bool = False
    #: One line, surfaced by ``stl-driver explain``.
    description: str = ""
    unbounded_penalty: bool = False
    priority: int = 0

    def to_ast(self) -> dict[str, Any]:
        """The rule as the core reads it (``core/src/ruleset.rs``'s ``Rule``)."""
        return {
            "name": self.name,
            "formula": self.formula.to_ast(),
            "weight": float(self.weight),
            "margin": float(self.margin),
            "hard": bool(self.hard),
            **({"priority": int(self.priority)} if self.priority else {}),
            "description": self.description,
            "unbounded_penalty": bool(self.unbounded_penalty),
        }


def _rules_json(rules: Sequence[Rule]) -> str:
    # An infinite margin (a rule left unsaturated) is written as the core reads
    # it, "inf".
    return _dumps([rule.to_ast() for rule in rules])


def validate_rules(rules: Sequence[Rule], n_steps: int) -> None:
    """Catch the mistakes that would otherwise surface as strange behaviour:
    duplicate names, a window past an ``n_steps`` signal, a hard rule with a
    bounded window, a weight or margin that is not positive.

    Raises:
        ValueError: worded as the core words it.
    """
    _core.validate_rules(_rules_json(rules), int(n_steps))


class RuleSet:
    """A specification: rules, evaluated together by the core."""

    def __init__(self, rules: Sequence[Rule]) -> None:
        if not rules:
            raise ValueError("cannot conjoin an empty set of formulas")
        self.rules: tuple[Rule, ...] = tuple(rules)

    def __len__(self) -> int:
        return len(self.rules)

    def __iter__(self) -> Iterator[Rule]:
        return iter(self.rules)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(rule.name for rule in self.rules)

    @property
    def hard_rules(self) -> tuple[str, ...]:
        return tuple(rule.name for rule in self.rules if rule.hard)

    def to_json(self) -> str:
        """The rules as the core reads them: a JSON list of rules."""
        return _rules_json(self.rules)

    def per_rule(self, signal: Any) -> dict[str, float]:
        """Each rule's exact robustness on ``signal``."""
        return {rule.name: rule.formula.robustness(signal) for rule in self.rules}

    def spec_robustness(self, signal: Any) -> float:
        """The specification's robustness: the conjunction of every rule."""
        return And(*(rule.formula for rule in self.rules)).robustness(signal)
