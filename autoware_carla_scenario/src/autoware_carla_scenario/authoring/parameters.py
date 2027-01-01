"""Document parameters and the expressions that read them.

A test protocol is rarely one scenario: Euro NCAP's CCRs is the same drive at
every VUT speed from 10 to 80 km/h and every impact location across the car's
width.  A :class:`~.models.ScenarioDocument` is written once for all of them:

* ``parameters`` declare the numbers the scenario is written in
  (:class:`~.models.DocumentParameter`: a name, a default, a unit, a range);
* any action or condition parameter, a route vertex, a spawn card's
  ``route_pose``, an entity's initial speed and fixed spawn ``s``, an entity's or an action's
  ``enabled``, the timeout and the route search's distances, lengths and
  sight distances may be an **expression** over them, written ``${...}``;
* the document's ``sweep`` (:class:`~.models.DocumentSweep`) says which
  values a sweep runs them at -- the grid -- with the sweeper's own
  machinery (``docs/logical_scenarios.md``, "Parameters and the grid").

A value that is entirely one ``${expr}`` is that expression's number; a
``${expr}`` inside a longer text (``"lane ds=${-2 * gap} offset=${o}"``) is
replaced by the number, formatted (:func:`format_number`).  An expression is
parsed with :mod:`ast` and walked here -- never ``eval``-ed -- and may hold
numbers, parameter names, ``+ - * / ** %``, a unary ``-`` or ``+``,
parentheses, the functions of :data:`EXPRESSION_FUNCTIONS` (trigonometry in
radians among them) and the constant ``pi`` (:data:`EXPRESSION_CONSTANTS`),
the comparisons ``< <= > >= == !=`` (chained too), ``and`` / ``or`` / ``not`` and
``a if c else b``.  Anything else -- an attribute (``a.b``), a subscript, a
call to another function, a string -- is refused, naming it.

A ``${...}`` whose text is a dotted key or names a resolver
(``${map.no_3d_model_lanelet_ids}``, ``${oc.env:HOME}``) is a Hydra
interpolation, which the run's config resolves: it is left as written
(:func:`is_hydra_reference`).

A run's values (:func:`parameter_values`) are the parameters' defaults, each
overridden by ``scenario.params.<name>`` when the run sets it -- what an
expanded case of the sweep writes.  :func:`resolve_document` returns the
document with every expression replaced by its number at those values: what
the compiler, the validator and a run work on.

This module imports neither CARLA nor lanelet2, nor (at import time) the
document models, which import it.
"""

from __future__ import annotations

import ast
import functools
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Optional, cast

from ..nesting import NestedTooDeep, check_expression_depth
from ..route.model import SEGMENT_LENGTH_KEYS
from .expression_math import (
    _ARITY,
    _arity_text,
    _inverse,
    _round,
    _sqrt,
    binary_value,
    compare_numbers,
    divides_by_zero,
    finite_value,
)
from .expression_math import ExpressionError as ExpressionError
from .expression_math import format_number as format_number

if TYPE_CHECKING:
    from .models import ScenarioDocument

__all__ = [
    "PARAMS_KEY",
    "choice_index",
    "kind_choice_indices",
    "EXPRESSION_CONSTANTS",
    "EXPRESSION_FUNCTIONS",
    "Expression",
    "ExpressionError",
    "PARAMETER_NAME_PATTERN",
    "document_expression_sites",
    "evaluate_expression",
    "expression_names",
    "expression_texts",
    "format_number",
    "has_expression",
    "is_expression",
    "is_hydra_reference",
    "parameter_values",
    "parse_expression",
    "resolve_document",
    "resolve_route_dict",
    "substitute",
]

#: What a parameter's name must look like: a lower_snake identifier, so it is
#: a name in an expression and a Hydra key (``scenario.params.<name>``).
PARAMETER_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
#: The Hydra key a run's parameter values are under:
#: ``scenario.params.<name>``.
PARAMS_KEY = "scenario.params"

#: One ``${...}`` in a text.  An expression holds no brace of its own.
_PLACEHOLDER = re.compile(r"\$\{([^{}]*)\}")
#: A Hydra interpolation: a dotted key (``map.no_3d_model_lanelet_ids``) or a
#: resolver call (``oc.env:HOME``).  Never an expression: an expression has no
#: attribute access, and no ``:`` outside ``a if c else b``... which has none.
#: A key's segments may be digits (``${waypoints.0.x}``, an OmegaConf list
#: index), so ``gap-1.5`` matches too: a text that is a well-formed
#: expression is never a key (``${gap-1.5}`` is ``gap`` minus 1.5, not the key
#: ``gap-1`` + ``.5``; see :func:`is_hydra_reference`).  ``${a-b.c}`` stays a
#: key: as an expression it would read the attribute ``c`` of ``b``.
_HYDRA_KEY = re.compile(r"^\s*[A-Za-z_][\w-]*(\.[\w-]+)+\s*$")
_HYDRA_RESOLVER = re.compile(r"^\s*[A-Za-z_][\w.-]*\s*:")

#: The functions an expression may call, by name.
EXPRESSION_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": lambda value: float(abs(value)),
    "min": lambda *values: float(min(values)),
    "max": lambda *values: float(max(values)),
    "sqrt": _sqrt,
    "round": _round,
    "floor": lambda value: float(math.floor(value)),
    "ceil": lambda value: float(math.ceil(value)),
    # Angles in radians, as the document's headings are; radians() and
    # degrees() convert a protocol's degrees.
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": _inverse("asin", math.asin),
    "acos": _inverse("acos", math.acos),
    "atan": math.atan,
    "atan2": math.atan2,
    "hypot": math.hypot,
    "radians": math.radians,
    "degrees": math.degrees,
}
#: The constants an expression may name, by name.  A parameter may not be
#: named so.
EXPRESSION_CONSTANTS: dict[str, float] = {"pi": math.pi}
#: The symbol of each binary operator an expression takes, as
#: :func:`~.expression_math.binary_value` reads it.
_BINARY: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Mod: "%",
    ast.Pow: "**",
}
#: The symbol of each comparison an expression takes, as
#: :func:`~.expression_math.compare_numbers` reads it.
_COMPARE: dict[type, str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}


@dataclass(frozen=True)
class Expression:
    """A parsed expression.

    Attributes:
        text: The expression as written (inside ``${...}``), stripped.
        tree: Its :mod:`ast` tree, checked: only the forms this module
            evaluates.
        names: The parameter names it reads.
    """

    text: str
    tree: ast.expr
    names: frozenset[str]


def _refuse(node: ast.AST, text: str, why: str) -> ExpressionError:
    return ExpressionError(f"{ast.unparse(node)!r} in {text!r}: {why}")


def _check(node: ast.AST, text: str, names: set[str]) -> None:
    """Refuse every form :func:`_evaluate` does not take; gather the names."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _refuse(node, text, "only numbers are allowed")
        return
    if isinstance(node, ast.Name):
        if node.id in EXPRESSION_FUNCTIONS:
            raise _refuse(node, text, f"{node.id} is a function; call it")
        if node.id not in EXPRESSION_CONSTANTS:
            names.add(node.id)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.USub, ast.UAdd, ast.Not)
    ):
        _check(node.operand, text, names)
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        _check(node.left, text, names)
        _check(node.right, text, names)
        return
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            _check(value, text, names)
        return
    if isinstance(node, ast.Compare):
        if not all(type(op) in _COMPARE for op in node.ops):
            raise _refuse(node, text, "only < <= > >= == != compare")
        _check(node.left, text, names)
        for comparator in node.comparators:
            _check(comparator, text, names)
        return
    if isinstance(node, ast.IfExp):
        for part in (node.test, node.body, node.orelse):
            _check(part, text, names)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ARITY:
            raise _refuse(
                node,
                text,
                "only " + ", ".join(sorted(EXPRESSION_FUNCTIONS)) + " may be called",
            )
        if node.keywords:
            raise _refuse(node, text, "keyword arguments are not allowed")
        least, most = _ARITY[node.func.id]
        count = len(node.args)
        if count < least or (most is not None and count > most):
            raise _refuse(
                node, text, f"{node.func.id} takes {_arity_text(least, most)}"
            )
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise _refuse(arg, text, "* is not allowed")
            _check(arg, text, names)
        return
    if isinstance(node, ast.Attribute):
        raise _refuse(node, text, "attribute access is not allowed")
    if isinstance(node, ast.Subscript):
        raise _refuse(node, text, "subscripts are not allowed")
    raise _refuse(node, text, "not something an expression takes")


def parse_expression(text: str) -> Expression:
    """Parse *text* (an expression without its ``${ }``).

    Raises:
        ExpressionError: When it is empty, does not parse, is nested too
            deep to walk, or holds a form an expression may not (see the
            module docstring).
    """
    return _parse_source(str(text).strip())


@functools.lru_cache(maxsize=4096)
def _parse_source(source: str) -> Expression:
    """:func:`parse_expression` of a stripped *source*, cached: a grid
    evaluates the same few expressions at every point, and the editor
    validates on every keystroke.  An :class:`Expression` is never changed,
    so the cached one is shared; a refusal is not cached."""
    if not source:
        raise ExpressionError("an empty expression, ${}")
    names: set[str] = set()
    try:
        check_expression_depth(source)
    except NestedTooDeep:
        raise ExpressionError(_too_deep(source)) from None
    try:
        tree = ast.parse(source, mode="eval").body
        _check(tree, source, names)
    except SyntaxError as exc:
        raise ExpressionError(f"{source!r} does not parse: {exc.msg}") from None
    except (RecursionError, MemoryError):
        # ast.parse() raises MemoryError for a source nested deeper than its
        # parser's stack (``------1``), and RecursionError building or
        # walking a deep tree (``++++1``, a sum of thousands of terms;
        # Python 3.11 refuses while building it, the others while walking).
        raise ExpressionError(_too_deep(source)) from None
    return Expression(source, tree, frozenset(names))


def _too_deep(text: str) -> str:
    return f"{text!r} is nested too deep"


def _number(value: Any) -> float:
    return float(value)


def _evaluate(node: ast.AST, values: Mapping[str, float], text: str) -> Any:
    """The value of a checked *node* (a float, or a bool from a comparison)."""
    if isinstance(node, ast.Constant):
        return float(cast(float, node.value))
    if isinstance(node, ast.Name):
        if node.id in EXPRESSION_CONSTANTS:
            return EXPRESSION_CONSTANTS[node.id]
        if node.id not in values:
            raise ExpressionError(f"{text!r} names {node.id!r}, which is no parameter")
        return float(values[node.id])
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, values, text)
        if isinstance(node.op, ast.Not):
            return not operand
        return -_number(operand) if isinstance(node.op, ast.USub) else _number(operand)
    if isinstance(node, ast.BinOp):
        left = _number(_evaluate(node.left, values, text))
        right = _number(_evaluate(node.right, values, text))
        symbol = _BINARY[type(node.op)]
        if divides_by_zero(symbol, right):
            raise ExpressionError(
                f"{text!r} divides by zero ({ast.unparse(node.right)} is 0)"
            )
        return binary_value(symbol, left, right, text)
    if isinstance(node, ast.BoolOp):
        result: Any = None
        for value_node in node.values:
            result = _evaluate(value_node, values, text)
            if isinstance(node.op, ast.And) and not result:
                return result
            if isinstance(node.op, ast.Or) and result:
                return result
        return result
    if isinstance(node, ast.Compare):
        left = _number(_evaluate(node.left, values, text))
        for op, comparator in zip(node.ops, node.comparators):
            right = _number(_evaluate(comparator, values, text))
            if not compare_numbers(_COMPARE[type(op)], left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        if _evaluate(node.test, values, text):
            return _evaluate(node.body, values, text)
        return _evaluate(node.orelse, values, text)
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)  # noqa: S101 -- _check made sure
        args = [_number(_evaluate(arg, values, text)) for arg in node.args]
        return EXPRESSION_FUNCTIONS[node.func.id](*args)
    raise ExpressionError(f"{text!r}: {ast.unparse(node)!r} cannot be evaluated")


def evaluate_expression(
    expression: "Expression | str", values: Mapping[str, float]
) -> float:
    """The number *expression* is at *values* (parameter name -> number).

    Raises:
        ExpressionError: When it does not parse, is nested too deep, names a
            name *values* does not hold, divides by zero, or is not finite.
    """
    parsed = (
        expression
        if isinstance(expression, Expression)
        else parse_expression(expression)
    )
    try:
        value = _number(_evaluate(parsed.tree, values, parsed.text))
    except RecursionError:
        # Checked when parsed, but evaluated from a deeper stack.
        raise ExpressionError(_too_deep(parsed.text)) from None
    except (OverflowError, ValueError) as exc:
        if isinstance(exc, ExpressionError):
            raise
        raise ExpressionError(f"{parsed.text!r}: {exc}") from None
    return finite_value(value, parsed.text)


_EXACT_INTEGER_LIMIT = 2.0**53
"""Below it in magnitude a float holds every integer exactly."""


def _as_value(value: float) -> "int | float":
    """*value* as an entire ``${expr}`` stands for: a whole number an ``int``
    (an integer field reads it), else the float rounded to 12 significant
    digits (``0.1 + 0.2`` is ``0.3``, and a near-integer is an ``int``).

    An exact whole number below 2**53 in magnitude is kept exactly: a 13- to
    16-digit lanelet id is not rounded to another one (#4118)."""
    exact = float(value)
    if exact.is_integer() and abs(exact) < _EXACT_INTEGER_LIMIT:
        return int(exact)
    rounded = float(format_number(value))
    if rounded.is_integer() and abs(rounded) < 1e15:
        return int(rounded)
    return rounded


@functools.lru_cache(maxsize=4096)
def is_hydra_reference(text: str) -> bool:
    """Whether the inside of a ``${...}`` is a Hydra interpolation (a dotted
    key, a resolver call) rather than an expression.

    A dotted key that is also a well-formed expression (``gap-1.e5``: ``gap``
    minus ``1.e5``) is the expression: a real key never is one, since an
    expression refuses attribute access."""
    if _HYDRA_RESOLVER.match(text):
        return True
    return bool(_HYDRA_KEY.match(text)) and not _is_well_formed(text)


def _is_well_formed(text: str) -> bool:
    try:
        parse_expression(text)
    except ExpressionError:
        return False
    return True


def _placeholders(text: str) -> Iterator["re.Match[str]"]:
    for match in _PLACEHOLDER.finditer(text):
        if not is_hydra_reference(match.group(1)):
            yield match


def is_expression(value: Any) -> bool:
    """Whether *value* is a text that is entirely one ``${expr}`` (an
    expression, not a Hydra interpolation)."""
    if not isinstance(value, str):
        return False
    match = _PLACEHOLDER.fullmatch(value.strip())
    return match is not None and not is_hydra_reference(match.group(1))


def mask_placeholders(text: str, mask: str) -> str:
    """*text* with each ``${...}`` in it -- an expression or a Hydra
    interpolation, found as :func:`substitute` finds them -- replaced by
    *mask*: for reading the rest of a text (its ``key=value`` pairs, say)
    before its expressions are resolved, an expression with blanks or commas
    in it then splitting nothing."""
    return _PLACEHOLDER.sub(lambda _match: mask, text)


def has_expression(value: Any) -> bool:
    """Whether *value* -- a text, or a list or mapping holding texts -- holds
    a ``${expr}`` anywhere."""
    if isinstance(value, str):
        return next(_placeholders(value), None) is not None
    if isinstance(value, Mapping):
        return any(has_expression(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_expression(item) for item in value)
    return False


def expression_names(value: Any) -> set[str]:
    """The parameter names every ``${expr}`` in *value* reads (one that does
    not parse reads none)."""
    names: set[str] = set()
    for text in expression_texts(value):
        try:
            names |= parse_expression(text).names
        except ExpressionError:
            continue
    return names


def expression_texts(value: Any) -> Iterator[str]:
    """The text inside every ``${expr}`` of *value* (a text, list or
    mapping), in order; Hydra interpolations left out."""
    if isinstance(value, str):
        for match in _placeholders(value):
            yield match.group(1)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from expression_texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from expression_texts(item)


def substitute(value: Any, values: Mapping[str, float]) -> Any:
    """*value* with every ``${expr}`` replaced, at *values*.

    A text that is entirely one ``${expr}`` becomes its number (an ``int``
    when whole); a ``${expr}`` inside a longer text is replaced by
    :func:`format_number` of it.  Lists and mappings are walked (a mapping's
    keys are kept); anything else, a Hydra interpolation included, is
    returned as it is.

    Raises:
        ExpressionError: When an expression does not parse or evaluate.
    """
    if isinstance(value, str):
        whole = _PLACEHOLDER.fullmatch(value.strip())
        if whole is not None and not is_hydra_reference(whole.group(1)):
            return _as_value(evaluate_expression(whole.group(1), values))
        if next(_placeholders(value), None) is None:
            return value
        return _PLACEHOLDER.sub(
            lambda m: (
                m.group(0)
                if is_hydra_reference(m.group(1))
                else format_number(evaluate_expression(m.group(1), values))
            ),
            value,
        )
    if isinstance(value, Mapping):
        return {key: substitute(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute(item, values) for item in value]
    if isinstance(value, tuple):
        return tuple(substitute(item, values) for item in value)
    return value


# ---------------------------------------------------------------------------
# A document's values
# ---------------------------------------------------------------------------


def parameter_values(
    document: "ScenarioDocument", overrides: Optional[Mapping[str, Any]] = None
) -> dict[str, float]:
    """The value of every declared parameter for a run of *document*.

    The parameters' defaults, each replaced by *overrides*' value
    (``scenario.params``: name -> value) where it holds one; ``None`` leaves
    the default.

    Raises:
        ValueError: When an override names no parameter or is not a finite
            number (a boolean, a blank, a word), naming its key.
    """
    values = {p.name: float(p.default) for p in document.parameters}
    for name, raw in (overrides or {}).items():
        if raw is None:
            continue
        key = f"{PARAMS_KEY}.{name}"
        if str(name) not in values:
            known = ", ".join(sorted(values)) or "none"
            raise ValueError(
                f"{key} names no parameter of document {document.id!r} "
                f"(its parameters: {known})"
            )
        if isinstance(raw, bool):
            raise ValueError(f"{key} must be a number, not a boolean ({raw!r})")
        try:
            number = float(str(raw).strip()) if isinstance(raw, str) else float(raw)
        except OverflowError:
            raise ValueError(f"{key} must be a finite number, got {raw!r}") from None
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number, got {raw!r}") from None
        if not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number, got {raw!r}")
        values[str(name)] = number
    return values


def _size_sites(path: str, size: Any) -> list[tuple[str, Any]]:
    """The places of an entity's *size* at *path* an expression may be
    written: each dimension, or each bound of a dimension's range."""
    sites: list[tuple[str, Any]] = []
    for key in ("length", "width", "height"):
        value = getattr(size, key)
        if value is None:
            continue
        if hasattr(value, "min"):
            for bound in ("min", "max"):
                if getattr(value, bound) is not None:
                    sites.append((f"{path}.{key}.{bound}", getattr(value, bound)))
        else:
            sites.append((f"{path}.{key}", value))
    return sites


def document_expression_sites(document: "ScenarioDocument") -> list[tuple[str, Any]]:
    """Every place of *document* an expression may be written, as
    ``(path, value)`` with the validator's paths: the timeout, each entity's
    initial speed, ``enabled``, size, model choice (``vehicle_type.by``),
    posture choice (``posture.by``) and
    kind choice (``kind.by``, and each choice's size), each action's
    ``enabled``, each action's
    and condition's params (triggers, waypoint
    conditions and assertions, nested ones too; at ``<card>.<key>``, as the
    validator's field checks name them, so the follow-on problems of an
    expression's error are left unsaid, #2874), and the route search's
    distances and ranges (:func:`_segment_ranges`)."""
    sites: list[tuple[str, Any]] = [("timeout_seconds", document.timeout_seconds)]
    for index, entity in enumerate(document.entities):
        sites.append((f"entities[{index}].initial_speed_kmh", entity.initial_speed_kmh))
        sites.append((f"entities[{index}].spawn.s.value", entity.spawn.s.value))
        sites.append((f"entities[{index}].enabled", entity.enabled))
        if entity.size is not None:
            sites.extend(_size_sites(f"entities[{index}].size", entity.size))
        if not isinstance(entity.vehicle_type, str):
            sites.append((f"entities[{index}].vehicle_type.by", entity.vehicle_type.by))
        if not isinstance(entity.posture, str):
            sites.append((f"entities[{index}].posture.by", entity.posture.by))
        if not isinstance(entity.kind, str):
            sites.append((f"entities[{index}].kind.by", entity.kind.by))
            for option_index, option in enumerate(entity.kind.choices):
                if option.size is not None:
                    path = f"entities[{index}].kind.choices[{option_index}].size"
                    sites.extend(_size_sites(path, option.size))

    def condition(path: str, node: Any) -> None:
        for key, value in node.params.items():
            sites.append((f"{path}.{key}", value))
        for child_index, child in enumerate(node.children):
            condition(f"{path}.children[{child_index}]", child)

    for index, action in enumerate(document.actions):
        path = f"actions[{index}]"
        sites.append((f"{path}.enabled", action.enabled))
        for key, value in action.params.items():
            sites.append((f"{path}.{key}", value))
        if action.trigger is not None:
            condition(f"{path}.trigger", action.trigger)
        for gate_index, gate in enumerate(action.advance_conditions):
            condition(
                f"{path}.advance_conditions[{gate_index}].condition", gate.condition
            )
    for verdict, nodes in document.assertions.by_verdict():
        for index, node in enumerate(nodes):
            condition(f"assertions.{verdict}[{index}]", node)
    if document.route is not None:
        sites.extend(_route_sites(document.route.to_sweep_dict()))
    return sites


#: The keys of a route search an expression may be written in.
_ROUTE_DISTANCE_KEYS = ("ego_spawn_s", "ego_goal_margin", "road_user_width_m")


#: The keys of a route search's ``kerb_pass`` an expression may be written in.
_KERB_PASS_KEYS = ("width_m", "clearance_m", "ego_offset_m", "from_ds", "to_ds")


def _kerb_pass_resolved(route: dict[str, Any], fn: Callable[[Any], Any]) -> None:
    """Replace each of *route*'s ``kerb_pass`` numbers (:data:`_KERB_PASS_KEYS`)
    by ``fn(number)``, in a copy of the ``kerb_pass``."""
    kerb_pass = route.get("kerb_pass")
    if not isinstance(kerb_pass, Mapping):
        return
    out = dict(kerb_pass)
    for key in _KERB_PASS_KEYS:
        if key in out:
            out[key] = fn(out[key])
    route["kerb_pass"] = out


def _segment_range_items(
    segment: Mapping[str, Any],
) -> Iterator[tuple[str, Any, str]]:
    """Each range of the route *segment* an expression may be written in --
    its ranges of metres (:data:`~..route.model.SEGMENT_LENGTH_KEYS`) and its
    paths' ``before`` / ``after`` -- as ``(path, holder, key)``: *path* the
    range's path in the segment (``paths[0].before``), the range
    ``holder[key]``."""
    for key in SEGMENT_LENGTH_KEYS:
        if isinstance(segment.get(key), Mapping):
            yield key, segment, key
    paths = segment.get("paths")
    if isinstance(paths, list):
        for index, junction_path in enumerate(paths):
            if not isinstance(junction_path, Mapping):
                continue
            for reach in ("before", "after"):
                if isinstance(junction_path.get(reach), Mapping):
                    yield f"paths[{index}].{reach}", junction_path, reach


def _segment_width_items(
    segment: Mapping[str, Any],
) -> Iterator[tuple[str, Any, str]]:
    """Each road user's width of the route *segment* an expression may be
    written in -- its paths' ``width_m`` (#4339) -- as
    :func:`_segment_range_items` gives a range."""
    paths = segment.get("paths")
    if isinstance(paths, list):
        for index, junction_path in enumerate(paths):
            if isinstance(junction_path, Mapping) and "width_m" in junction_path:
                yield f"paths[{index}].width_m", junction_path, "width_m"


def _segment_ranges(
    segment: Mapping[str, Any], fn: Callable[[str, Mapping[str, Any]], Any]
) -> dict[str, Any]:
    """A copy of the route *segment* with each of its ranges
    (:func:`_segment_range_items`) replaced by ``fn(path, range)``."""
    out = dict(segment)
    if isinstance(out.get("paths"), list):
        out["paths"] = [
            dict(junction_path) if isinstance(junction_path, Mapping) else junction_path
            for junction_path in out["paths"]
        ]
    for path, holder, key in _segment_range_items(out):
        holder[key] = fn(path, holder[key])
    return out


def _segment_widths(
    segment: Mapping[str, Any], fn: Callable[[Any], Any]
) -> dict[str, Any]:
    """A copy of the route *segment* with each of its widths
    (:func:`_segment_width_items`) replaced by ``fn(width)``."""
    out = dict(segment)
    if isinstance(out.get("paths"), list):
        out["paths"] = [
            dict(junction_path) if isinstance(junction_path, Mapping) else junction_path
            for junction_path in out["paths"]
        ]
    for _path, holder, key in _segment_width_items(out):
        holder[key] = fn(holder[key])
    return out


def _route_sites(route: Mapping[str, Any]) -> list[tuple[str, Any]]:
    sites: list[tuple[str, Any]] = []
    for key in _ROUTE_DISTANCE_KEYS:
        if key in route:
            sites.append((f"route.{key}", route[key]))
    kerb_pass = route.get("kerb_pass")
    if isinstance(kerb_pass, Mapping):
        for key in _KERB_PASS_KEYS:
            if key in kerb_pass:
                sites.append((f"route.kerb_pass.{key}", kerb_pass[key]))
    for index, segment in enumerate(route.get("segments") or []):
        if not isinstance(segment, Mapping):
            continue
        for path, holder, key in _segment_range_items(segment):
            for bound in ("min", "max"):
                value = holder[key].get(bound)
                if value is not None:
                    sites.append((f"route.segments[{index}].{path}.{bound}", value))
        for path, holder, key in _segment_width_items(segment):
            sites.append((f"route.segments[{index}].{path}", holder[key]))
    return sites


def resolve_route_dict(
    route: Mapping[str, Any], values: Mapping[str, float]
) -> dict[str, Any]:
    """A ``sweep.route`` mapping with its expressions evaluated at *values*
    (only the keys an expression may be written in: the distances and the
    ranges' bounds, :func:`_segment_ranges`; the rest is copied).

    Raises:
        ExpressionError: When one does not evaluate.
    """
    out: dict[str, Any] = dict(route)
    for key in _ROUTE_DISTANCE_KEYS:
        if key in out:
            out[key] = substitute(out[key], values)
    _kerb_pass_resolved(out, lambda number: substitute(number, values))
    if "segments" in route:

        def resolved(_path: str, bounds: Mapping[str, Any]) -> Any:
            return substitute(dict(bounds), values)

        out["segments"] = [
            _segment_widths(
                _segment_ranges(segment, resolved),
                lambda width: substitute(width, values),
            )
            if isinstance(segment, Mapping)
            else segment
            for segment in route.get("segments") or []
        ]
    return out


def choice_index(by: str, count: int, values: Mapping[str, float]) -> int:
    """The index of the choice a :class:`~.models.ModelChoice`, a
    :class:`~.models.PostureChoice` or a
    :class:`~.models.KindChoice` of *count* choices, chosen *by*, makes at
    *values*: *by*'s value.

    Raises:
        ExpressionError: When *by* does not evaluate, or its value is not a
            whole number from 0 to ``count - 1``.
    """
    index = substitute(by, values)
    if not isinstance(index, int) or not 0 <= index < count:
        raise ExpressionError(
            f"{by} is {format_number(float(index))}, which is no index of the "
            f"choices: a whole number from 0 to {count - 1} chooses one"
        )
    return index


def kind_choice_indices(
    document: "ScenarioDocument", values: Mapping[str, float], *, strict: bool = True
) -> dict[int, int]:
    """The index of the choice each entity of *document* whose ``kind`` a
    parameter chooses (:class:`~.models.KindChoice`) takes at *values*
    (:func:`choice_index`), by the entity's index.  With *strict* off, one
    whose ``by`` does not evaluate takes its first choice, as
    :func:`resolve_document` takes it.

    Raises:
        ExpressionError: With *strict*, when a ``by`` does not evaluate or is
            no index of its choices.
    """
    taken: dict[int, int] = {}
    for index, entity in enumerate(document.entities):
        if isinstance(entity.kind, str):
            continue
        try:
            taken[index] = choice_index(
                entity.kind.by, len(entity.kind.choices), values
            )
        except ExpressionError:
            if strict:
                raise
            taken[index] = 0
    return taken


def resolve_document(
    document: "ScenarioDocument",
    params: Optional[Mapping[str, Any]] = None,
    *,
    values: Optional[Mapping[str, float]] = None,
    strict: bool = True,
) -> "ScenarioDocument":
    """*document* with every expression replaced by its number.

    The values are :func:`parameter_values` with *params*, unless *values*
    gives them.  The result is a copy holding no ``parameters`` and no
    ``sweep`` -- a concrete scenario -- and the original is not changed.
    A document with no expression and no parameter is returned as a copy all
    the same.

    An ``enabled`` expression (an entity's, an action's) becomes ``True``
    where its value is not 0 and ``False`` where it is; the disabled entity
    or action stays in the document, for the compiler to leave out
    (:func:`~.compiler.compile_document`).  A ``vehicle_type`` chosen by a
    parameter (:class:`~.models.ModelChoice`) becomes the choice it makes
    (:func:`choice_index`), as does a ``posture`` chosen by one
    (:class:`~.models.PostureChoice`), and so does a ``kind`` chosen by one
    (:class:`~.models.KindChoice`, :func:`kind_choice_indices`): the
    choice's kind, blueprint, size and colour become the entity's.

    With *strict* off (the validator's), an expression that does not
    evaluate is left as written, and a typed number field holding one (an
    entity's initial speed, the timeout) is set to ``nan``, an ``enabled``
    to ``True``, a route distance to 0, a route range's bound left open, a
    size to 1 m and a model or kind choice to its first choice: the validator
    reports the expression itself.

    Raises:
        ValueError: From :func:`parameter_values`.
        ExpressionError: With *strict*, when an expression does not evaluate.
    """
    from .models import ScenarioDocument  # noqa: PLC0415 -- models import this

    numbers = dict(values) if values is not None else parameter_values(document, params)

    def sub(value: Any) -> Any:
        # Not strict, an expression that does not evaluate is kept as
        # written, and only it: its siblings in a mapping or a list (a
        # node's ``params``) are substituted all the same.
        try:
            return substitute(value, numbers)
        except ExpressionError:
            if strict:
                raise
            if isinstance(value, Mapping):
                return {key: sub(item) for key, item in value.items()}
            if isinstance(value, list):
                return [sub(item) for item in value]
            if isinstance(value, tuple):
                return tuple(sub(item) for item in value)
            return value

    def number(value: Any, fallback: Any = math.nan) -> Any:
        if not is_expression(value):
            return value
        try:
            return substitute(value, numbers)
        except ExpressionError:
            if strict:
                raise
            return fallback

    def flag(value: Any) -> Any:
        # An ``enabled``: true where the expression is not 0.  One that does
        # not evaluate (not strict) is enabled: the validator reports it.
        if not is_expression(value):
            return value
        resolved = number(value, 1)
        return bool(resolved != 0)

    def chosen(choice: Mapping[str, Any]) -> int:
        # The index of a model choice's pick; one that does not evaluate
        # (not strict) its first: the validator reports the expression.
        try:
            return choice_index(choice["by"], len(choice["choices"]), numbers)
        except ExpressionError:
            if strict:
                raise
            return 0

    kinds = kind_choice_indices(document, numbers, strict=strict)

    def chosen_kind(index: int, entity: dict[str, Any]) -> None:
        # The choice's kind and model become the entity's; a model it leaves
        # out is the kind's default (the model fills an unset blueprint).
        option = entity["kind"]["choices"][kinds[index]]
        entity["kind"] = option["kind"]
        entity["size"] = option["size"]
        entity["color"] = option["color"]
        if option["vehicle_type"] is None:
            entity.pop("vehicle_type", None)
        else:
            entity["vehicle_type"] = option["vehicle_type"]

    data = document.model_dump(mode="python", by_alias=True)
    data["parameters"] = []
    data["sweep"] = None
    data["timeout_seconds"] = number(data["timeout_seconds"])
    for index, entity in enumerate(data["entities"]):
        if isinstance(entity["kind"], Mapping):
            chosen_kind(index, entity)
        entity["initial_speed_kmh"] = number(entity["initial_speed_kmh"])
        entity["spawn"]["s"]["value"] = number(entity["spawn"]["s"]["value"])
        entity["enabled"] = flag(entity["enabled"])
        if entity.get("size") is not None:
            for key in ("length", "width", "height"):
                # Not evaluating: a length the field takes; the validator
                # reports the expression.
                held = entity["size"].get(key)
                if isinstance(held, Mapping):
                    entity["size"][key] = {
                        bound: None if value is None else number(value, 1.0)
                        for bound, value in held.items()
                    }
                elif held is not None:
                    entity["size"][key] = number(held, 1.0)
        model = entity.get("vehicle_type")
        if isinstance(model, Mapping):
            entity["vehicle_type"] = model["choices"][chosen(model)]
        posture = entity.get("posture")
        if isinstance(posture, Mapping):
            entity["posture"] = posture["choices"][chosen(posture)]

    def condition(node: dict[str, Any]) -> None:
        node["params"] = sub(node["params"])
        for child in node.get("children") or []:
            condition(child)

    for action in data["actions"]:
        action["enabled"] = flag(action["enabled"])
        action["params"] = sub(action["params"])
        if action.get("trigger") is not None:
            condition(action["trigger"])
        for gate in action.get("advance_conditions") or []:
            condition(gate["condition"])
    for verdict in ("pass", "fail", "invalid"):
        for node in data["assertions"].get(verdict) or []:
            condition(node)
    if data.get("route") is not None:
        route = data["route"]
        # Not evaluating: the distance's own default, a bound left open.
        for key in _ROUTE_DISTANCE_KEYS:
            # A width that does not evaluate checks none; the validator
            # reports the expression.
            fallback = None if key == "road_user_width_m" else 0.0
            route[key] = number(route.get(key), fallback)
        # A kerb pass whose numbers do not evaluate: the validator reports
        # the expression; a number its field takes stands in.
        _kerb_pass_resolved(route, lambda value: number(value, 1.0))

        def bounds_open(_path: str, bounds: Mapping[str, Any]) -> dict[str, Any]:
            return {
                **bounds,
                "min": number(bounds.get("min"), None),
                "max": number(bounds.get("max"), None),
            }

        route["segments"] = [
            _segment_widths(
                _segment_ranges(segment, bounds_open),
                lambda width: number(width, None),
            )
            for segment in route.get("segments") or []
        ]
    return ScenarioDocument.model_validate(data)
