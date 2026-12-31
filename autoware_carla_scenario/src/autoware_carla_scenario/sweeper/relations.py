"""Relations between a sweep's parameters, solved with Z3.

A distribution in ``sweep.constraints`` draws one parameter on its own.  A
scenario often needs its parameters to stand in a relation to each other --
the ego faster than the car it follows, a gap long enough for the speed --
which no distribution of one parameter can say.  ``sweep.relations`` lists
them, each a Python-like expression over the config's keys::

    sweep:
      constraints:
        ego.initial_speed_kmh:
          - {type: uniform, low: 20.0, high: 60.0}
        scenario.lead_speed_kmh:
          - {type: uniform, low: 10.0, high: 50.0}
        scenario.gap_m:
          - {type: normal, mean: 30.0, std: 10.0, low: 5.0}
      relations:
        - ego.initial_speed_kmh > scenario.lead_speed_kmh + 5
        - scenario.gap_m >= (ego.initial_speed_kmh - scenario.lead_speed_kmh) / 3.6 * 2
        - scenario.npc_lanelet_id != ego.spawn_lanelet_id
        - scenario.weather in ["rain", "fog"] or ego.initial_speed_kmh > 30
      samples: 10

The relations apply **after** the sweep is expanded: the map's part -- which
lanelets, what is adjacent, where the stop line is -- is the constraints' and
bindings' (:mod:`.constraints`, :mod:`.bindings`), and each case they expand
to has its values.  A key a relation names is either

* a parameter drawn from a distribution: a real number the relations solve
  for, or
* a value the case holds: one the case sets (a binding's, a route match's,
  an ODD sample's, an override's), else the scenario config's own: a
  constant of that case, a number (an int such as a lanelet ID, or a float),
  a string (an enum's name too) or a bool.

An expression is made of keys (``a.b.c``), numbers, strings, ``True`` and
``False``, ``+ - * /``, ``abs()``, ``min()``, ``max()``, the comparisons
``< <= > >= == !=`` (chained too: ``0 < a < b``), ``in [...]`` and ``not in
[...]`` (a list of literals), and ``and``, ``or``, ``not``; a bool key is a
condition of its own.  ``key[i]`` (a whole number ``i`` from 0) is the
``i``-th element of a list the case holds -- ``scenario.route.segment_ends[0]``,
where a route match's first segment ends, so a relation can keep a distance
the case draws within the road its route found -- a constant of that case,
and the relation is refused for a case whose list is shorter or holds no
number there.  ``< <= > >=`` and arithmetic take numbers; ``==``,
``!=`` and ``in`` take two values of one type.  It is parsed, never run.  A
division by zero fails the relation, and ``and`` and ``or`` short-circuit,
as in Python.

For each case the relations are handed to the SMT solver Z3
(:class:`RelationSolver`):

1. With the case's values and the distributions' bounds, the relations must
   be satisfiable.  A case for which they are not is dropped (the log says
   how many, and for the first the relations that conflict: Z3's unsat
   core); a sweep with no case left is an error.  Relations over values alone are so a filter of cases.
2. Each drawn parameter's range is narrowed to the values the relations
   leave it (Z3's ``Optimize``, minimising and maximising it over the
   relations' closure).  Narrowing never removes a value a solution has, so
   the draws below are distributed exactly as before, only drawn faster.  A
   relation non-linear in the drawn parameters (a product of two, or a
   division by one) is left out, so it narrows no range (the linear
   relations still do): Z3 does not optimise non-linear arithmetic.
3. Values are drawn from the distributions, truncated to the narrowed ranges,
   until a draw meets every relation: the values are the distributions'
   *conditioned on the relations*.  A parameter in no relation is drawn on
   its own as before, so adding a relation moves only the values it relates.
4. If no draw meets them in :data:`MAX_REJECTIONS` tries (an equality, say,
   which a continuous draw meets with probability 0), the parameters are
   drawn one after another, in key order, each from its distribution
   truncated to the range the relations leave it given the values drawn
   before it.  A parameter none of whose draws fits takes one of up to
   :data:`_SEQUENTIAL_MODELS` values the relations allow, found in Z3's
   models and picked with the draw's rng (a lone value is taken without
   touching the rng) -- every draw still meets the relations, but the values
   are no longer exactly the conditioned distribution, which a warning says.

Every step is deterministic: the draws come from the same seeds as the
distributions' (:func:`~.distributions.fnv1a`), and Z3 is asked for bounds
and satisfiability, which do not depend on its search, and, in step 4's
fallback, for models: which values it collects there depend on Z3's
enumeration, the same from run to run with a given Z3 version.
"""

from __future__ import annotations

import ast
import enum
import logging
import math
import operator
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Mapping, Sequence

from ..nesting import NestedTooDeep, check_expression_depth
from .constraints import _real_number
from .distributions import NormalDistribution

__all__ = [
    "MAX_REJECTIONS",
    "indexed_key",
    "Relation",
    "RelationSolver",
    "RelationsUnsatisfiable",
    "Term",
    "constant_value",
    "element_value",
    "parse_relation",
    "parse_relations",
    "parse_term",
    "rename_keys",
    "type_of",
]

logger = logging.getLogger(__name__)

#: How many draws a case tries against the relations before it draws its
#: parameters one after another (step 4 of the module's description).
MAX_REJECTIONS = 1000

#: How many times a parameter drawn on its own (step 4) is drawn again before
#: it takes a value Z3's models give it.
_SEQUENTIAL_RETRIES = 32

#: How many distinct values Z3's models give a parameter whose draws all
#: failed (step 4); the case's rng picks one of them, so a key the relations
#: leave a few values does not take Z3's first model in every case (#3409).
_SEQUENTIAL_MODELS = 8

#: The types of a relation's values.
NUM, STR, BOOL = "number", "string", "bool"


class RelationsUnsatisfiable(ValueError):
    """The relations have no solution for a case."""


def indexed_key(key: str) -> tuple[str, int] | None:
    """``(list key, index)`` of an element key ``a.b[i]`` (:func:`parse_relation`
    spells ``a.b[i]`` so); ``None`` for a plain key."""
    if not key.endswith("]") or "[" not in key:
        return None
    base, _, index = key[:-1].rpartition("[")
    return (base, int(index)) if index.isdigit() else None


def element_value(value: Any, index: int) -> Any:
    """The *index*-th element of *value* (a list a case holds, or an OmegaConf
    ListConfig) as a relation's constant (:func:`constant_value`); ``None`` if
    *value* is no list or is shorter."""
    if isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        items = list(value)
    except TypeError:
        return None
    return constant_value(items[index]) if index < len(items) else None


def constant_value(value: Any) -> Any:
    """*value* (a config value) as a relation's constant: a float for a
    finite number, the string for a string or an enum (its name), the bool;
    ``None`` for anything else (null, a list, a mapping, an infinity), which
    a relation cannot name."""
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, enum.Enum):
        return value.name
    number = _real_number(value)
    return number if math.isfinite(number) else None


def type_of(value: Any) -> str:
    """The relations' type of a constant (:func:`constant_value`'s):
    :data:`BOOL`, :data:`STR` or :data:`NUM`."""
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, str):
        return STR
    return NUM


# -- Expressions -----------------------------------------------------------------
#
# An expression is a small tree, built from Python's own parser (``ast``, mode
# "eval") and accepted only in the shapes below; nothing of it is ever run by
# Python.  A key's type is only known for a case (a drawn key is a number; a
# constant has its value's type), so the tree is typed twice: once as parsed,
# with what its literals and operators say, and again for each case.  Unary
# minus is ``0 - x``.


@dataclass(frozen=True)
class _Lit:
    value: Any  # Fraction, str or bool


@dataclass(frozen=True)
class _Key:
    key: str


@dataclass(frozen=True)
class _Arith:
    op: str  # "+", "-", "*", "/"
    left: Any
    right: Any


@dataclass(frozen=True)
class _Call:
    name: str  # "abs", "min", "max"
    args: tuple[Any, ...]


@dataclass(frozen=True)
class _Compare:
    op: str  # "<", "<=", ">", ">=", "==", "!="
    left: Any
    right: Any


@dataclass(frozen=True)
class _In:
    item: Any
    options: tuple[_Lit, ...]
    negated: bool


@dataclass(frozen=True)
class _BoolOp:
    op: str  # "and", "or"
    operands: tuple[Any, ...]


@dataclass(frozen=True)
class _Not:
    operand: Any


#: The arithmetic and comparison operators: on floats and on Z3 terms alike.
_ARITH: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}
_COMPARE: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
_AST_ARITH: dict[type, str] = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_AST_COMPARE: dict[type, str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_ORDERING = frozenset(["<", "<=", ">", ">="])
#: A comparison negated: ``not (a < b)`` is ``a >= b``.
_NEGATED = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
#: A comparison's closure: ``a < b`` relaxed to ``a <= b``; ``!=`` to true.
_RELAXED = {"<": "<=", ">": ">=", "<=": "<=", ">=": ">=", "==": "==", "!=": None}
_FUNCTIONS = {"abs": (1, 1), "min": (2, None), "max": (2, None)}


def _show(tree: Any) -> str:
    """*tree* written back as an expression, for errors."""
    if isinstance(tree, _Lit):
        if isinstance(tree.value, Fraction):
            return f"{float(tree.value):g}"
        return repr(tree.value)
    if isinstance(tree, _Key):
        return tree.key
    if isinstance(tree, (_Arith, _Compare)):
        return f"({_show(tree.left)} {tree.op} {_show(tree.right)})"
    if isinstance(tree, _Call):
        return f"{tree.name}({', '.join(_show(a) for a in tree.args)})"
    if isinstance(tree, _In):
        options = ", ".join(_show(o) for o in tree.options)
        return f"{_show(tree.item)} {'not in' if tree.negated else 'in'} [{options}]"
    if isinstance(tree, _BoolOp):
        return "(" + f" {tree.op} ".join(_show(o) for o in tree.operands) + ")"
    if isinstance(tree, _Not):
        return f"not {_show(tree.operand)}"
    return repr(tree)


def _dotted(node: ast.AST) -> str | None:
    """The key ``a.b.c`` an ``ast.Name``/``ast.Attribute`` chain spells."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _node(node: ast.AST, label: str) -> Any:
    """*node* of an expression, as a tree; refused, naming *label*, if it is
    anything but the shapes the module's description lists."""
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, (bool, str)):
            return _Lit(value)
        if isinstance(value, (int, float)):
            if not math.isfinite(value):
                raise ValueError(f"{label}: {value!r} is not a finite number")
            return _Lit(Fraction(value))
        raise ValueError(f"{label}: {value!r} is not a number, string or bool")
    if isinstance(node, (ast.Name, ast.Attribute)):
        key = _dotted(node)
        if key is None:
            raise ValueError(f"{label}: {ast.unparse(node)!r} is not a key")
        return _Key(key)
    if isinstance(node, ast.Subscript):
        # An element of a list the case holds: ``key[i]``, a whole number i.
        key = _dotted(node.value)
        index = node.slice
        if (
            key is None
            or not isinstance(index, ast.Constant)
            or isinstance(index.value, bool)
            or not isinstance(index.value, int)
            or index.value < 0
        ):
            raise ValueError(
                f"{label}: {ast.unparse(node)!r} is not an element of a key "
                "(key[i], a whole number i from 0)"
            )
        return _Key(f"{key}[{index.value}]")
    if isinstance(node, ast.UnaryOp):
        operand = _node(node.operand, label)
        if isinstance(node.op, ast.Not):
            return _Not(operand)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            if isinstance(operand, _Lit) and isinstance(operand.value, Fraction):
                return _Lit(-operand.value)
            return _Arith("-", _Lit(Fraction(0)), operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_ARITH:
        return _Arith(
            _AST_ARITH[type(node.op)], _node(node.left, label), _node(node.right, label)
        )
    if isinstance(node, ast.BoolOp):
        return _BoolOp(
            "and" if isinstance(node.op, ast.And) else "or",
            tuple(_node(v, label) for v in node.values),
        )
    if isinstance(node, ast.Compare):
        return _compare(node, label)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in _FUNCTIONS or node.keywords:
            raise ValueError(
                f"{label}: {name}() is not a function a relation takes "
                "(abs, min, max)"
            )
        least, most = _FUNCTIONS[name]
        if len(node.args) < least or (most is not None and len(node.args) > most):
            wanted = (
                f"{least} argument" if least == most else f"{least} or more arguments"
            )
            raise ValueError(f"{label}: {name}() takes {wanted}, got {len(node.args)}")
        return _Call(name, tuple(_node(a, label) for a in node.args))
    raise ValueError(
        f"{label}: {ast.unparse(node)!r} is not something a relation takes "
        "(keys, literals, + - * /, abs/min/max, comparisons, in [...], "
        "and/or/not)"
    )


def _compare(node: ast.Compare, label: str) -> Any:
    """A comparison, chained ones split into an ``and`` of pairs."""
    operands = [node.left, *node.comparators]
    pairs: list[Any] = []
    for i, op in enumerate(node.ops):
        left = _node(operands[i], label)
        right_node = operands[i + 1]
        if isinstance(op, (ast.In, ast.NotIn)):
            if not isinstance(right_node, (ast.List, ast.Tuple, ast.Set)):
                raise ValueError(
                    f"{label}: 'in' takes a list of literals "
                    f'([1, 2] or ["rain", "fog"]), got {ast.unparse(right_node)!r}'
                )
            options = tuple(_node(e, label) for e in right_node.elts)
            for option, element in zip(options, right_node.elts):
                if not isinstance(option, _Lit):
                    raise ValueError(
                        f"{label}: {ast.unparse(element)!r} is not a literal "
                        "(a number, a string, True or False)"
                    )
            if not options:
                raise ValueError(f"{label}: 'in' takes a list of at least one value")
            pairs.append(_In(left, options, isinstance(op, ast.NotIn)))
            continue
        if type(op) not in _AST_COMPARE:
            raise ValueError(
                f"{label}: {type(op).__name__} is no comparison a relation "
                f"takes (use {' '.join(_COMPARE)}, in, not in)"
            )
        pairs.append(_Compare(_AST_COMPARE[type(op)], left, _node(right_node, label)))
    return pairs[0] if len(pairs) == 1 else _BoolOp("and", tuple(pairs))


def _keys(tree: Any) -> frozenset[str]:
    """The keys *tree* names."""
    if isinstance(tree, _Key):
        return frozenset([tree.key])
    if isinstance(tree, _Not):
        return _keys(tree.operand)
    if isinstance(tree, (_Arith, _Compare)):
        return _keys(tree.left) | _keys(tree.right)
    if isinstance(tree, _In):
        return _keys(tree.item)
    if isinstance(tree, _Call):
        return frozenset().union(*(_keys(a) for a in tree.args))
    if isinstance(tree, _BoolOp):
        return frozenset().union(*(_keys(o) for o in tree.operands))
    return frozenset()


def _type(tree: Any, types: Mapping[str, str], label: str) -> str | None:
    """The type of *tree* (:data:`NUM`, :data:`STR`, :data:`BOOL`; ``None``
    for a key whose type *types* does not know yet), refusing, naming
    *label*, an operand of the wrong type."""

    def need(sub: Any, wanted: str, where: str) -> None:
        got = _type(sub, types, label)
        if got is not None and got != wanted:
            whose = (
                f" (the case sets {sub.key} to a {got})"
                if isinstance(sub, _Key)
                else ""
            )
            raise ValueError(
                f"{label}: {where} takes a {wanted}, but {_show(sub)} is a "
                f"{got}{whose}"
            )

    if isinstance(tree, _Lit):
        return type_of(tree.value)
    if isinstance(tree, _Key):
        return types.get(tree.key)
    if isinstance(tree, _Arith):
        need(tree.left, NUM, f"'{tree.op}'")
        need(tree.right, NUM, f"'{tree.op}'")
        return NUM
    if isinstance(tree, _Call):
        for arg in tree.args:
            need(arg, NUM, f"{tree.name}()")
        return NUM
    if isinstance(tree, _Compare):
        if tree.op in _ORDERING:
            need(tree.left, NUM, f"'{tree.op}'")
            need(tree.right, NUM, f"'{tree.op}'")
        else:
            left = _type(tree.left, types, label)
            right = _type(tree.right, types, label)
            if left is not None and right is not None and left != right:
                raise ValueError(
                    f"{label}: '{tree.op}' compares values of one type, but "
                    f"{_show(tree.left)} is a {left} and {_show(tree.right)} "
                    f"a {right}"
                )
        return BOOL
    if isinstance(tree, _In):
        kinds = {type_of(o.value) for o in tree.options}
        if len(kinds) > 1:
            raise ValueError(
                f"{label}: the list of 'in' mixes "
                + " and ".join(f"{kind}s" for kind in sorted(kinds))
            )
        need(tree.item, next(iter(kinds)), "'in' over that list")
        return BOOL
    if isinstance(tree, _BoolOp):
        for operand in tree.operands:
            need(operand, BOOL, f"'{tree.op}'")
        return BOOL
    if isinstance(tree, _Not):
        need(tree.operand, BOOL, "'not'")
        return BOOL
    raise TypeError(f"not an expression: {tree!r}")


def _evaluate(tree: Any, values: Mapping[str, Any], *, exact: bool = False) -> Any:
    """*tree* on plain values: a float, a string or a bool.  With *exact*, a
    number is a :class:`~fractions.Fraction` (a float's binary value), and so
    is the arithmetic: what Z3 makes of *tree* on these values."""
    if isinstance(tree, _Lit):
        if isinstance(tree.value, Fraction) and not exact:
            return float(tree.value)
        return tree.value
    if isinstance(tree, _Key):
        value = values[tree.key]
        if exact and not isinstance(value, (bool, str)):
            return Fraction(value)
        return value

    def sub(part: Any) -> Any:
        return _evaluate(part, values, exact=exact)

    if isinstance(tree, _Arith):
        return _ARITH[tree.op](sub(tree.left), sub(tree.right))
    if isinstance(tree, _Call):
        args = [sub(a) for a in tree.args]
        if tree.name == "abs":
            return abs(args[0])
        return min(args) if tree.name == "min" else max(args)
    if isinstance(tree, _Compare):
        return _COMPARE[tree.op](sub(tree.left), sub(tree.right))
    if isinstance(tree, _In):
        found = sub(tree.item) in [sub(o) for o in tree.options]
        return found != tree.negated
    if isinstance(tree, _BoolOp):
        if tree.op == "and":
            return all(sub(o) for o in tree.operands)
        return any(sub(o) for o in tree.operands)
    if isinstance(tree, _Not):
        return not sub(tree.operand)
    raise TypeError(f"not an expression: {tree!r}")


def _fold(tree: Any, constants: Mapping[str, Any]) -> Any:
    """*tree* with each largest part that names no key but *constants*, and
    that Python evaluates (:func:`_evaluate`) otherwise than Z3's exact
    arithmetic on the floats' binary values does, replaced by Python's value:
    a term by its float, a condition by its bool.  Z3 then decides the rest
    on the values Python has: in exact arithmetic ``36 / 3.6`` is a hair
    under 10, in Python it is 10 (#4055).  A part both evaluate alike is
    kept as it is, so Z3 is handed what it was before.

    A part that divides by zero in one of the two (or overflows, or comes out
    infinite) is kept and its operands folded instead, so Z3 sees the divisor
    Python sees, and fails the comparison where :meth:`Relation.holds` fails
    the relation."""
    if _keys(tree) <= constants.keys():
        try:
            value = _evaluate(tree, constants)
        except (ZeroDivisionError, OverflowError):
            value = None
        try:
            exact = _evaluate(tree, constants, exact=True)
        except ZeroDivisionError:
            exact = None
        if isinstance(value, (bool, str)):
            return tree if value == exact else _Lit(value)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return tree if Fraction(value) == exact else _Lit(Fraction(value))
        if value is None and exact is None:
            # Both divide by zero: Z3 fails it as Python does.
            return tree
    if isinstance(tree, _Arith):
        return _Arith(
            tree.op, _fold(tree.left, constants), _fold(tree.right, constants)
        )
    if isinstance(tree, _Compare):
        return _Compare(
            tree.op, _fold(tree.left, constants), _fold(tree.right, constants)
        )
    if isinstance(tree, _Call):
        return _Call(tree.name, tuple(_fold(a, constants) for a in tree.args))
    if isinstance(tree, _In):
        return _In(_fold(tree.item, constants), tree.options, tree.negated)
    if isinstance(tree, _BoolOp):
        return _BoolOp(tree.op, tuple(_fold(o, constants) for o in tree.operands))
    if isinstance(tree, _Not):
        return _Not(_fold(tree.operand, constants))
    return tree


def _nonlinear(tree: Any, free: frozenset[str]) -> bool:
    """Whether *tree* is non-linear in the *free* keys (Z3's variables, the
    others being values): it multiplies two terms that both name a free key,
    or divides by one that does.  ``abs``, ``min`` and ``max`` are piecewise
    linear."""
    if isinstance(tree, _Arith):
        if tree.op == "*" and _keys(tree.left) & free and _keys(tree.right) & free:
            return True
        if tree.op == "/" and _keys(tree.right) & free:
            return True
        return _nonlinear(tree.left, free) or _nonlinear(tree.right, free)
    if isinstance(tree, _Compare):
        return _nonlinear(tree.left, free) or _nonlinear(tree.right, free)
    if isinstance(tree, _Call):
        return any(_nonlinear(a, free) for a in tree.args)
    if isinstance(tree, _In):
        return _nonlinear(tree.item, free)
    if isinstance(tree, _BoolOp):
        return any(_nonlinear(o, free) for o in tree.operands)
    if isinstance(tree, _Not):
        return _nonlinear(tree.operand, free)
    return False


@dataclass(frozen=True)
class Relation:
    """One relation of ``sweep.relations``: its text, where it is, and its
    parsed expression (a condition)."""

    text: str
    label: str
    formula: Any = field(repr=False)
    #: The keys it names.
    keys: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _keys(self.formula))

    def check_types(self, types: Mapping[str, str]) -> None:
        """Refuse the relation if, with the keys' *types*, an operand has the
        wrong type or the whole is not a condition.

        Raises:
            ValueError: Naming the relation and the operand.
        """
        kind = _type(self.formula, types, self.label)
        if kind not in (None, BOOL):
            raise ValueError(
                f"{self.label}: {self.text!r} is a {kind}, where a condition "
                "(a comparison, and/or/not, a bool key) is expected"
            )

    def holds(self, values: Mapping[str, Any]) -> bool:
        """Whether the relation holds for *values* (key -> value), every key
        of it among them.  A division by zero makes it fail."""
        try:
            return bool(_evaluate(self.formula, values))
        except ZeroDivisionError:
            return False


def parse_relation(text: Any, label: str) -> Relation:
    """The relation *text* spells (*label* names it in errors, such as
    ``sweep.relations[0]``).

    Raises:
        ValueError: Naming *label*, if *text* is not a string, does not
            parse, or is not a condition made of the shapes the module's
            description lists.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            f"{label} must be a relation such as 'a.x > b.y + 1', got {text!r}"
        )
    try:
        check_expression_depth(text.strip())
        parsed = ast.parse(text.strip(), mode="eval")
    except NestedTooDeep as exc:
        raise ValueError(f"{label}: {text!r} is nested too deep: {exc}") from exc
    except SyntaxError as exc:
        raise ValueError(f"{label}: {text!r} does not parse: {exc.msg}") from exc
    relation = Relation(
        text=text.strip(), label=label, formula=_node(parsed.body, label)
    )
    relation.check_types({})
    return relation


def parse_relations(value: Any) -> list[Relation]:
    """``sweep.relations`` (*value*: a list of strings, or ``None``), parsed.

    Raises:
        ValueError: Naming the section or the item, if it is not a list of
            relations.
    """
    if value is None:
        return []
    # A list, or OmegaConf's ListConfig; not a string or a mapping.
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise ValueError(
            "sweep.relations must be a list of relations "
            f"(- a.x > b.y), got {type(value).__name__}"
        )
    return [
        parse_relation(text, f"sweep.relations[{i}]") for i, text in enumerate(value)
    ]


@dataclass(frozen=True)
class Term:
    """A number worked out of other keys' values, in the relations' grammar
    (keys, numbers, ``+ - * /``, ``abs``/``min``/``max``): what a
    ``sweep.derived`` key is set to (:mod:`.grid`)."""

    text: str
    label: str
    tree: Any = field(repr=False)
    #: The keys it names.
    keys: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", _keys(self.tree))

    def value(self, values: Mapping[str, Any]) -> float:
        """The term's number for *values* (key -> value), every key of it
        among them.

        Raises:
            ValueError: Naming the term, if it divides by zero, a value is
                not a number (a bool or a string is refused as
                ``sweep.relations`` refuse it, :meth:`Relation.check_types`;
                the term must still be a number), or the result is not
                finite.
        """
        kind = _type(
            self.tree,
            {key: type_of(values[key]) for key in self.keys if key in values},
            self.label,
        )
        if kind not in (None, NUM):
            raise ValueError(
                f"{self.label}: {self.text!r} is a {kind}, where a number is "
                "expected"
            )
        try:
            result = _evaluate(self.tree, values)
        except ZeroDivisionError:
            raise ValueError(f"{self.label}: {self.text!r} divides by zero") from None
        except TypeError:
            raise ValueError(
                f"{self.label}: {self.text!r} takes numbers, got "
                f"{ {key: values.get(key) for key in sorted(self.keys)} }"
            ) from None
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            raise ValueError(
                f"{self.label}: {self.text!r} is a condition, where a number is "
                "expected"
            )
        number = float(result)
        if not math.isfinite(number):
            raise ValueError(f"{self.label}: {self.text!r} is not finite ({number})")
        return number


def parse_term(text: Any, label: str) -> Term:
    """The term *text* spells (*label* names it in errors, such as
    ``sweep.derived.<key>``).

    Raises:
        ValueError: Naming *label*, if *text* is not a non-blank string or a
            number, does not parse, is not made of the shapes the module's
            description lists, or is a condition rather than a number.
    """
    if isinstance(text, bool) or not isinstance(text, (str, int, float)):
        raise ValueError(
            f"{label} must be an expression such as 'a.x / 2 + 1', got {text!r}"
        )
    source = str(text).strip()
    if not source:
        raise ValueError(f"{label} must be an expression, got a blank")
    try:
        check_expression_depth(source)
        parsed = ast.parse(source, mode="eval")
    except NestedTooDeep as exc:
        raise ValueError(f"{label}: {source!r} is nested too deep: {exc}") from exc
    except SyntaxError as exc:
        raise ValueError(f"{label}: {source!r} does not parse: {exc.msg}") from exc
    tree = _node(parsed.body, label)
    kind = _type(tree, {}, label)
    if kind not in (None, NUM):
        raise ValueError(f"{label}: {source!r} is a {kind}, where a number is expected")
    return Term(text=source, label=label, tree=tree)


class _Renamer(ast.NodeTransformer):
    def __init__(self, mapping: Mapping[str, str]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802 -- ast's name
        return ast.copy_location(
            ast.Name(id=self.mapping.get(node.id, node.id), ctx=node.ctx), node
        )


def rename_keys(text: str, mapping: Mapping[str, str]) -> str:
    """*text* (a relation or a term) with every bare key *mapping* names
    replaced by its value (``vut_speed`` -> ``scenario.params.vut_speed``).
    A text that does not parse is returned as written, for the parser to
    refuse where it is read."""
    try:
        check_expression_depth(str(text).strip())
        tree = ast.parse(str(text).strip(), mode="eval")
    except (SyntaxError, NestedTooDeep):
        return str(text)
    return ast.unparse(_Renamer(mapping).visit(tree))


# -- Z3 ----------------------------------------------------------------------------


def _z3() -> Any:
    """The z3 module, imported on first use: a sweep without relations never
    loads the solver."""
    from ..platform_dependency import import_dependency  # noqa: PLC0415

    return import_dependency("z3", "z3-solver", "`sweep.relations`")


def _exact(value: float | Fraction) -> str:
    """*value* as the exact rational Z3 reads (a float is a dyadic
    rational): no decimal rounding between the draw and the check."""
    fraction = Fraction(value)
    return f"{fraction.numerator}/{fraction.denominator}"


def _z3_value(z3: Any, value: Any) -> Any:
    """A constant as a Z3 value of its type."""
    if isinstance(value, bool):
        return z3.BoolVal(value)
    if isinstance(value, str):
        return z3.StringVal(value)
    return z3.RealVal(_exact(value))


def _z3_term(z3: Any, tree: Any, env: Mapping[str, Any]) -> Any:
    """*tree* as a Z3 expression of its type; *env* maps a key to its Z3
    variable or constant.  Z3's ``x / 0`` is a value it may choose freely:
    :func:`_z3_defined` says when the term has no division by zero."""
    if isinstance(tree, _Lit):
        return _z3_value(z3, tree.value)
    if isinstance(tree, _Key):
        return env[tree.key]
    if isinstance(tree, _Arith):
        return _ARITH[tree.op](
            _z3_term(z3, tree.left, env), _z3_term(z3, tree.right, env)
        )
    if isinstance(tree, _Call):
        args = [_z3_term(z3, a, env) for a in tree.args]
        if tree.name == "abs":
            return z3.If(args[0] >= 0, args[0], -args[0])
        result = args[0]
        for arg in args[1:]:
            better = arg < result if tree.name == "min" else arg > result
            result = z3.If(better, arg, result)
        return result
    # A condition where a value is compared (a bool key == True).
    return _z3_formula(z3, tree, env)


def _z3_all(z3: Any, parts: Sequence[Any]) -> Any:
    """The conjunction of *parts*; true when there are none."""
    if not parts:
        return z3.BoolVal(True)
    return parts[0] if len(parts) == 1 else z3.And(*parts)


def _z3_any(z3: Any, parts: Sequence[Any]) -> Any:
    """The disjunction of *parts*; false when there are none."""
    if not parts:
        return z3.BoolVal(False)
    return parts[0] if len(parts) == 1 else z3.Or(*parts)


def _z3_defined(z3: Any, tree: Any, env: Mapping[str, Any]) -> list[Any]:
    """When evaluating term *tree* (:func:`_evaluate`) divides by nothing
    that is zero: a condition per divisor (and per condition used as a
    value), all of which must hold.  Every operand of a term is evaluated,
    so a term is defined when all its operands are."""
    if isinstance(tree, (_Lit, _Key)):
        return []
    if isinstance(tree, _Arith):
        found = _z3_defined(z3, tree.left, env) + _z3_defined(z3, tree.right, env)
        if tree.op == "/":
            found.append(_z3_term(z3, tree.right, env) != 0)
        return found
    if isinstance(tree, _Call):
        return [d for arg in tree.args for d in _z3_defined(z3, arg, env)]
    # A condition used as a value: defined when it is true or false.
    true, false = _z3_condition(z3, tree, env, relax=False)
    return [z3.Or(true, false)]


def _z3_condition(
    z3: Any, tree: Any, env: Mapping[str, Any], *, relax: bool
) -> tuple[Any, Any]:
    """Condition *tree* as two Z3 booleans: when :func:`_evaluate` gives
    true, and when it gives false.  Neither holds where it divides by zero
    (:meth:`Relation.holds` fails): ``not`` swaps the two, and ``and`` and
    ``or`` short-circuit as Python's do, so an operand after the one that
    decides is not evaluated.  With *relax*, a comparison is its closure
    (see :func:`_z3_formula`) and a division by zero is not ruled out: both
    only add solutions, since each boolean is monotone in its comparisons."""
    if isinstance(tree, _Not):
        true, false = _z3_condition(z3, tree.operand, env, relax=relax)
        return false, true
    if isinstance(tree, _BoolOp):
        parts = [_z3_condition(z3, o, env, relax=relax) for o in tree.operands]
        # The operands before the deciding one evaluated to the other value.
        deciding = 0 if tree.op == "or" else 1
        settled = [
            _z3_all(z3, [p[1 - deciding] for p in parts[:i]] + [part[deciding]])
            for i, part in enumerate(parts)
        ]
        through = _z3_all(z3, [p[1 - deciding] for p in parts])
        decided = _z3_any(z3, settled)
        return (decided, through) if tree.op == "or" else (through, decided)
    if isinstance(tree, (_Key, _Lit)):
        # A bool key or literal.
        value = _z3_term(z3, tree, env)
        return value, z3.Not(value)
    if isinstance(tree, _In):
        item = _z3_term(z3, tree.item, env)
        options = [_z3_value(z3, o.value) for o in tree.options]
        member = z3.Or(*[item == o for o in options])
        # Only a real's "not one of" is relaxed: a string's or bool's is exact.
        if relax and z3.is_arith(item):
            other = z3.BoolVal(True)
        else:
            other = z3.And(*[item != o for o in options])
        sides = (other, member) if tree.negated else (member, other)
        defined = [] if relax else _z3_defined(z3, tree.item, env)
        return _z3_all(z3, [*defined, sides[0]]), _z3_all(z3, [*defined, sides[1]])
    if isinstance(tree, _Compare):
        left = _z3_term(z3, tree.left, env)
        right = _z3_term(z3, tree.right, env)
        defined = (
            []
            if relax
            else _z3_defined(z3, tree.left, env) + _z3_defined(z3, tree.right, env)
        )
        results = []
        for op in (tree.op, _NEGATED[tree.op]):
            # Only a comparison of reals has a closure to relax to; one of
            # strings or bools stays exact.
            if relax and z3.is_arith(left):
                relaxed = _RELAXED[op]
                if relaxed is None:
                    results.append(z3.BoolVal(True))
                    continue
                op = relaxed
            results.append(_z3_all(z3, [*defined, _COMPARE[op](left, right)]))
        return results[0], results[1]
    raise TypeError(f"not a condition: {tree!r}")


def _z3_formula(
    z3: Any,
    tree: Any,
    env: Mapping[str, Any],
    *,
    negate: bool = False,
    relax: bool = False,
) -> Any:
    """Condition *tree* as a Z3 boolean that holds exactly where
    :meth:`Relation.holds` does (a division by zero fails it), or, if
    *negate*, where it evaluates to false; with every comparison replaced
    by its closure if *relax* (``<`` by ``<=``, ``!=`` dropped): the set it
    describes then holds the original's, and its bounds are the original's
    bounds, which Z3's ``Optimize`` finds without infinitesimals."""
    true, false = _z3_condition(z3, tree, env, relax=relax)
    return false if negate else true


def _as_float(z3: Any, value: Any) -> float | None:
    """A Z3 numeral as a float; ``None`` for anything else (an infinity, an
    infinitesimal, an algebraic number Z3 did not reduce)."""
    if z3.is_int_value(value):
        # An objective's optimum comes back as an integer when it is one.
        return float(value.as_long())
    if z3.is_rational_value(value):
        return float(Fraction(value.numerator_as_long(), value.denominator_as_long()))
    if z3.is_algebraic_value(value):
        return float(Fraction(value.approx(20).as_fraction()))
    return None


def _format_value(value: Any) -> str:
    """A constant as an override writes it, for errors."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return repr(value)


# -- Solving and drawing -------------------------------------------------------------


@dataclass
class _Case:
    """What the solver keeps for the constants of a case (a signature):
    the relations in Z3, each relation's expression with the case's values
    folded (``None`` for one decided on them alone), the ranges the
    relations leave each related key, and whether drawing until a draw
    meets them has failed once (so the warning is given once)."""

    constants: dict[str, Any]
    env: dict[str, Any]
    formulas: list[Any]
    relaxed: list[Any]
    bounds: list[Any]
    trees: list[Any]
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    sequential: bool = False


def _draw_in(distribution: Any, low: float, high: float, rng: random.Random) -> float:
    """A value of *distribution* truncated to ``[low, high]``: *low* if that
    is one point."""
    if not low < high:
        return low
    truncated = distribution.truncated(low, high)
    if (
        isinstance(truncated, NormalDistribution)
        and not truncated.mass() > 1e-300
        and math.isfinite(high - low)
    ):
        # The normal has no probability left there (the interval is far in
        # its tail): uniform over it keeps the draw inside, not at a bound.
        return rng.uniform(low, high)
    return float(truncated.draw(rng))


class RelationSolver:
    """The relations of a sweep over the distributions it draws from.

    *distributions* maps each drawn key to its distribution
    (:mod:`.distributions`); *relations* are ``sweep.relations``, parsed.
    A relation naming no drawn key is a filter of cases.

    Raises:
        ValueError: If a relation compares a drawn key (a number) with a
            literal of another type.
    """

    def __init__(
        self, relations: Sequence[Relation], distributions: Mapping[str, Any]
    ) -> None:
        self.relations = list(relations)
        self.distributions = dict(distributions)
        keys = frozenset().union(*(r.keys for r in self.relations))
        #: The drawn keys some relation names, in key order.
        self.related = sorted(keys & set(self.distributions))
        #: The keys the relations name that no distribution draws: each case
        #: must hold a value for them.
        self.constant_keys = sorted(keys - set(self.distributions))
        drawn = {key: NUM for key in self.distributions}
        for relation in self.relations:
            relation.check_types(drawn)
        self._cases: dict[tuple[Any, ...], _Case] = {}

    def _case(self, values: Mapping[str, Any]) -> _Case:
        """What the solver keeps for *values* (a case's: key -> a float, a
        string or a bool), built and type-checked on first use.

        Raises:
            ValueError: Naming the relation, if a key it names is neither
                drawn nor held by the case, or the case's values give an
                operand the wrong type.
        """
        constants: dict[str, Any] = {}
        for key in self.constant_keys:
            if values.get(key) is None:
                relation = next(r for r in self.relations if key in r.keys)
                raise ValueError(
                    f"{relation.label}: {relation.text!r} names {key}, which "
                    "is neither drawn from a distribution in sweep.constraints "
                    "nor set to a number, a string or a bool by the case or "
                    "the scenario's config"
                )
            constants[key] = values[key]
        signature = tuple((k, type_of(v), v) for k, v in constants.items())
        case = self._cases.get(signature)
        if case is not None:
            return case
        types = {key: type_of(value) for key, value in constants.items()}
        types.update({key: NUM for key in self.related})
        for relation in self.relations:
            relation.check_types(types)
        z3 = _z3()
        env = {key: z3.Real(key) for key in self.related}
        env.update({key: _z3_value(z3, value) for key, value in constants.items()})
        bounds: list[Any] = []
        for key in self.related:
            distribution = self.distributions[key]
            if math.isfinite(distribution.low):
                bounds.append(env[key] >= z3.RealVal(_exact(distribution.low)))
            if math.isfinite(distribution.high):
                bounds.append(env[key] <= z3.RealVal(_exact(distribution.high)))
        # A relation of the case's values alone is decided as Python decides
        # it (Relation.holds, as the tags and the editor do): in Z3's exact
        # arithmetic on the floats' binary values, `36 / 3.6 >= 10` failed
        # and the case was dropped (#3243).
        decided = {
            i: z3.BoolVal(r.holds(constants))
            for i, r in enumerate(self.relations)
            if r.keys <= constants.keys()
        }
        # One that mixes them with drawn keys has its parts of the case's
        # values alone folded to their Python values first: `v / 3.6 >= 10
        # and d < 3` dropped the case at v = 36 just the same (#4055).
        folded = {
            i: _fold(r.formula, constants)
            for i, r in enumerate(self.relations)
            if i not in decided
        }
        case = _Case(
            constants=constants,
            env=env,
            formulas=[
                decided[i] if i in decided else _z3_formula(z3, folded[i], env)
                for i in range(len(self.relations))
            ],
            relaxed=[
                decided[i]
                if i in decided
                else _z3_formula(z3, folded[i], env, relax=True)
                for i in range(len(self.relations))
            ],
            bounds=bounds,
            trees=[folded.get(i) for i in range(len(self.relations))],
        )
        self._check(case)
        case.ranges = self._ranges(case, self.related, {})
        self._cases[signature] = case
        return case

    def check(self, values: Mapping[str, Any] | None = None) -> None:
        """Check the relations have a solution for a case of *values*.

        Raises:
            RelationsUnsatisfiable: Naming the relations that conflict (with
                the case's values and the distributions' bounds), if they
                have none.
            ValueError: If a key a relation names is neither drawn nor held
                by the case, has the wrong type, or Z3 cannot decide.
        """
        self._case(values or {})

    def _check(self, case: _Case) -> None:
        """Refuse *case* when its relations have no solution, naming the
        relations that conflict (Z3's unsat core)."""
        z3 = _z3()
        solver = z3.Solver()
        for i, bound in enumerate(case.bounds):
            solver.assert_and_track(bound, f"bound{i}")
        for i, formula in enumerate(case.formulas):
            solver.assert_and_track(formula, f"relation{i}")
        result = solver.check()
        if result == z3.sat:
            return
        if result == z3.unsat:
            core = {str(name) for name in solver.unsat_core()}
            named = [
                f"{r.label} ({r.text})"
                for i, r in enumerate(self.relations)
                if f"relation{i}" in core
            ]
            given = ", ".join(
                f"{k}={_format_value(v)}" for k, v in sorted(case.constants.items())
            )
            raise RelationsUnsatisfiable(
                "sweep.relations cannot all hold"
                + (" within the distributions' bounds" if self.related else "")
                + (f" (with {given})" if given else "")
                + ": "
                + ("; ".join(named) if named else "the bounds alone conflict")
                + (" conflict" if len(named) > 1 else " cannot hold" if named else "")
            )
        raise ValueError(
            "Z3 could not decide whether sweep.relations can hold "
            f"({solver.reason_unknown()}); simplify them (a product of two "
            "drawn parameters, say, is non-linear)"
        )

    def _ranges(
        self, case: _Case, keys: Sequence[str], fixed: Mapping[str, Any]
    ) -> dict[str, tuple[float, float]]:
        """Each of *keys*: the interval the relations leave it, with the
        *fixed* values (key -> its Z3 value, exact) and within its
        distribution's bounds.  One
        ``Optimize`` holds the relations; each bound is one objective of its
        own (``push``/``pop``).  Not Z3's box mode, which several objectives
        could share: z3 4.15 answers it with wrong bounds.

        A relation non-linear in the keys not *fixed* (:func:`_nonlinear`,
        on its expression with the case's values folded: ``gap >= v / 3.6 *
        ttc`` with ``v`` and ``ttc`` drawn) is left out of the ``Optimize``,
        which bounds every key over the linear relations alone: Z3 does not
        optimise non-linear arithmetic, and minimising waited out the whole
        timeout per bound to come back ``unknown`` (#4416).  A key the
        non-linear relation names keeps the bounds the linear ones give it
        (``gap <= 5`` beside it still narrows ``gap``).  Leaving a
        relation out only widens a range, so no solution is lost; whether a
        case can hold is :meth:`_check`'s, with a ``Solver``.  A key fixed to
        a value that is no rational (an algebraic model value) is no constant
        of linear arithmetic, so it counts as not fixed here."""
        z3 = _z3()
        free = frozenset(
            key
            for key in self.related
            if key not in fixed or not z3.is_rational_value(fixed[key])
        )
        nonlinear = {
            i
            for i, tree in enumerate(case.trees)
            if tree is not None and _nonlinear(tree, free)
        }
        opt = z3.Optimize()
        # A safety net, as before: what is left is linear arithmetic, which
        # Z3 optimises in milliseconds (but for a key fixed to an algebraic
        # value, which waits it out as it did).
        opt.set("timeout", 10_000)
        opt.add(
            *(r for i, r in enumerate(case.relaxed) if i not in nonlinear),
            *case.bounds,
        )
        for key, value in fixed.items():
            opt.add(case.env[key] == value)

        def bound(key: str, sense: str) -> float | None:
            opt.push()
            try:
                handle = (
                    opt.minimize(case.env[key])
                    if sense == "min"
                    else opt.maximize(case.env[key])
                )
                # Non-linear, or timed out: no bound of the relations'.
                if opt.check() != z3.sat:
                    return None
                return _as_float(z3, handle.value())
            finally:
                opt.pop()

        ranges: dict[str, tuple[float, float]] = {}
        for key in keys:
            least = bound(key, "min")
            most = bound(key, "max")
            low = self.distributions[key].low
            high = self.distributions[key].high
            low = low if least is None else max(low, least)
            high = high if most is None else min(high, most)
            # Rounding can leave a pinned key's bounds a hair apart, crossed.
            ranges[key] = (low, max(high, low))
        return ranges

    def draw(self, values: Mapping[str, Any], rng: random.Random) -> dict[str, float]:
        """A value of every related key for one draw of a case of *values*
        (the constants), from *rng*: the distributions conditioned on the
        relations (steps 2-4 of the module's description).

        Raises:
            RelationsUnsatisfiable: If the relations have no solution for
                the case.
            ValueError: If the solver finds no value for a key while drawing
                them one after another (#2691), naming the relations.
        """
        case = self._case(values)
        if not self.related:
            return {}
        # Every draw tries the rejection loop, and the sequential step draws
        # from the rng as it was before the loop: what a case draws depends
        # on its own rng alone, not on whether an earlier draw of the same
        # constants (another case of the sweep, another sample) failed the
        # loop, so a case keeps its values whichever cases come before it
        # (#2868).
        start = rng.getstate()
        for _ in range(MAX_REJECTIONS):
            drawn = {
                key: _draw_in(self.distributions[key], *case.ranges[key], rng)
                for key in self.related
            }
            scope = {**case.constants, **drawn}
            if all(r.holds(scope) for r in self.relations):
                return drawn
        rng.setstate(start)
        if not case.sequential:
            # Said once for the case's constants.
            case.sequential = True
            logger.warning(
                "No draw met sweep.relations in %d tries (an equality, or a "
                "narrow region); drawing %s one after another within what the "
                "relations leave each, so their values are not exactly the "
                "distributions conditioned on the relations",
                MAX_REJECTIONS,
                ", ".join(self.related),
            )
        z3 = _z3()
        try:
            return self._draw_sequentially(case, rng)
        except z3.Z3Exception as exc:
            # Not a refusal of the case (step 1 found a solution): Z3 failed
            # on the way.  Name the relations rather than leave its error.
            raise ValueError(self._failed(f"Z3 failed ({exc})")) from exc

    def _failed(self, why: str) -> str:
        """An error that drawing the related keys failed for *why*, naming
        the relations."""
        return (
            f"sweep.relations could not be drawn one after another "
            f"({', '.join(self.related)}): {why}; the relations: "
            + "; ".join(f"{r.label} ({r.text})" for r in self.relations)
        )

    def _draw_sequentially(self, case: _Case, rng: random.Random) -> dict[str, float]:
        """Step 4: each related key in turn, drawn within the range the
        relations leave it given the keys drawn before it; one solver, a
        value tried at a time (``push``/``pop``).

        The solver holds each key's value as Z3 has it: a float drawn is
        exact (a dyadic rational), but Z3's model value, taken when no draw
        fits, may not be (``3 * b == a`` gives ``b`` a third), and pinning its
        float would leave no solution for the keys after it (#2691).  The
        case gets the float.

        Raises:
            ValueError: Naming the relations, if Z3 finds no value for a key
                (it gave up: a non-linear relation, say).
        """
        z3 = _z3()
        solver = z3.Solver()
        solver.add(*case.formulas, *case.bounds)
        drawn: dict[str, float] = {}
        # Each drawn key's value in the solver, exact.
        pinned: dict[str, Any] = {}
        for key in self.related:
            low, high = (
                case.ranges[key]
                if not pinned
                else self._ranges(case, [key], pinned)[key]
            )
            for _ in range(_SEQUENTIAL_RETRIES):
                candidate = _draw_in(self.distributions[key], low, high, rng)
                exact = z3.RealVal(_exact(candidate))
                solver.push()
                solver.add(case.env[key] == exact)
                fits = solver.check() == z3.sat
                solver.pop()
                if fits:
                    value = candidate
                    break
            else:
                result = solver.check()
                if result != z3.sat:
                    raise ValueError(
                        self._failed(
                            f"Z3 found no value for {key} "
                            f"({result}: {solver.reason_unknown()})"
                        )
                    )
                exact = self._pick_model_value(case, key, solver, rng)
                found = _as_float(z3, exact)
                value = low if found is None else found
                if found is None:
                    exact = z3.RealVal(_exact(value))
                else:
                    # The float when it is a solution as well: a value Z3
                    # gives exactly as a float pins the keys after it as before.
                    solver.push()
                    solver.add(case.env[key] == z3.RealVal(_exact(value)))
                    rounded = solver.check() == z3.sat
                    solver.pop()
                    if rounded:
                        exact = z3.RealVal(_exact(value))
            drawn[key] = value
            pinned[key] = exact
            solver.add(case.env[key] == exact)
        return drawn

    @staticmethod
    def _pick_model_value(
        case: _Case, key: str, solver: Any, rng: random.Random
    ) -> Any:
        """A value of *key* Z3's models give, picked with *rng*: up to
        ``_SEQUENTIAL_MODELS`` distinct ones, each found value blocked to find
        the next, so a key the relations leave a few values draws among them
        rather than always taking the first model (#3409); a single value
        draws nothing from *rng*.  *solver* is satisfiable and is left as it
        was."""
        z3 = _z3()
        var = case.env[key]
        values = [solver.model().eval(var, model_completion=True)]
        solver.push()
        try:
            while len(values) < _SEQUENTIAL_MODELS:
                solver.add(var != values[-1])
                if solver.check() != z3.sat:
                    break
                values.append(solver.model().eval(var, model_completion=True))
        finally:
            solver.pop()
        if len(values) == 1:
            # No choice: leave the rng as it was, so the keys drawn after it
            # draw what they drew before (``randrange(1)`` still draws).
            return values[0]
        return values[rng.randrange(len(values))]
