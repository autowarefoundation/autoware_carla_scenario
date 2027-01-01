"""scenario_simulator_v2's parameters and expressions, as the document's.

An OpenSCENARIO attribute may name a parameter (``$speed``) or compute an
expression over them (``${$a + 1}``); a TIER IV ``ScenarioModifier`` is a
name substituted into the text.  The document has parameters too
(:class:`~autoware_carla_scenario.authoring.models.DocumentParameter`), read by
``${...}`` expressions without the ``$`` on each name.  So a value is read
here as a :class:`Value`: what it is now, and -- where it was computed from
parameters the document can carry -- the document expression that computes
it, so that a sweep over those parameters still changes it.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

from ..authoring.expression_math import ExpressionError, binary_value, divides_by_zero
from .tree import Node, attr, child, children

#: OpenSCENARIO's numeric parameter types: the ones a document parameter can be.
NUMERIC_TYPES = frozenset(
    {"double", "int", "integer", "unsignedInt", "unsignedShort", "float"}
)


class Unsupported(Exception):
    """The document has no equivalent; the message says what."""


@dataclass(frozen=True)
class Value:
    """A value as read: *value* now (text, a number or a bool), and *expr*,
    the body of a document expression over the document's parameters that
    computes it, when it depends on parameters the document carries."""

    value: Any
    expr: Optional[str] = None
    #: The source parameters it was computed from.
    refs: frozenset[str] = frozenset()


@dataclass
class Parameter:
    """A parameter declaration as the scenario reads it."""

    name: str
    type: str
    value: str
    #: Set by a ParameterSetAction / ParameterModifyAction: its value changes
    #: during the run, so no document parameter can stand for it.
    changes: bool = False
    #: Varied by a sweep (a modifier or a distribution's parameter).
    varied: bool = False
    #: Values the sweep gives it, if it is varied.
    sweep_values: list[float] = field(default_factory=list)
    #: Declared inside an element (a catalog entry, a story, a maneuver):
    #: its value is written where it is read, as the document's parameters
    #: are the scenario's own.
    local: bool = False


def _snake(name: str) -> str:
    base = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    base = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_") or "p"
    return base if base[0].isalpha() else f"p_{base}"


def _format(number: float) -> str:
    if float(number).is_integer() and abs(number) < 1e15:
        return str(int(number))
    return repr(float(number))


_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "max": max,
    "min": min,
    "pow": pow,
    "round": round,
    "sign": lambda x: math.copysign(1.0, x) if x else 0.0,
    "sqrt": math.sqrt,
}
#: What the document's expressions call the same functions; ``None`` where it
#: has no such function (the value is then a literal).
_DOCUMENT_FUNCTIONS = {
    "abs": "abs",
    "ceil": "ceil",
    "floor": "floor",
    "max": "max",
    "min": "min",
    "round": "round",
    "sqrt": "sqrt",
}
_SYMBOLS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Mod: "%",
    ast.Pow: "**",
}
_PARAMETER = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)")
#: A whole value naming a parameter: outside an expression a name may hold
#: ``-`` (``$initial-lane-id``), which inside one is a minus.
_REFERENCE = re.compile(r"\$([A-Za-z_][\w-]*(?:::[A-Za-z_][\w-]*)*)")


class Values:
    """Reads attribute text against a scenario's parameters.

    *parameters* maps a name (``speed``, or a scoped ``story::speed``) to its
    :class:`Parameter`; :meth:`exposed` is what the conversion made document
    parameters of, by source name.
    """

    def __init__(self, parameters: Mapping[str, Parameter]) -> None:
        self.parameters: dict[str, Parameter] = dict(parameters)
        #: Source name -> document parameter name, for those an expression used.
        self.exposed: dict[str, str] = {}
        #: Varied parameters a value took as a literal: the sweep does not vary it.
        self.pinned: dict[str, list[str]] = {}
        self._doc_names: set[str] = set()
        self._stack: list[str] = []

    # ---------------------------------------------------------- scoping

    def scoped(self, declarations: Iterable[tuple[str, str, str]]) -> "Values":
        """Values read inside an element declaring parameters (a catalog
        entry with its reference's assignments, a story): those first.  The
        scoped reader shares what was exposed and pinned."""
        inner = Values(self.parameters)
        for name, type_, value in declarations:
            inner.parameters[name] = Parameter(name, type_, value, local=True)
        inner.exposed = self.exposed
        inner.pinned = self.pinned
        inner._doc_names = self._doc_names
        return inner

    def document_name(self, name: str) -> str:
        """The document parameter *name* (a source name) is, made on first use."""
        if name not in self.exposed:
            base = _snake(name.rsplit("::", 1)[-1])
            candidate, n = base, 2
            while candidate in self._doc_names:
                candidate, n = f"{base}_{n}", n + 1
            self._doc_names.add(candidate)
            self.exposed[name] = candidate
        return self.exposed[name]

    def _exposable(self, name: str) -> bool:
        p = self.parameters.get(name)
        return (
            p is not None
            and p.type in NUMERIC_TYPES
            and not p.changes
            and not p.local
            and "::" not in name
            and _is_number(p.value)
            and name not in self._stack
        )

    def _lookup(self, name: str) -> Parameter:
        if name in self.parameters:
            return self.parameters[name]
        # ``$story::speed``: a scoped name; the last part as declared anywhere.
        tail = name.rsplit("::", 1)[-1]
        if tail in self.parameters:
            return self.parameters[tail]
        raise Unsupported(f"parameter ${name} is not declared")

    # ---------------------------------------------------------- reading

    def read(self, text: Optional[str]) -> Value:
        """The :class:`Value` of attribute text *text*."""
        if text is None:
            raise Unsupported("a value is missing")
        stripped = text.strip()
        if stripped.startswith("${") and stripped.endswith("}"):
            return self._expression(stripped[2:-1])
        if stripped.startswith("$") and _REFERENCE.fullmatch(stripped):
            name = stripped[1:]
            parameter = self._lookup(name)
            if parameter.name in self._stack:
                raise Unsupported(f"parameter ${name} is defined by itself")
            self._stack.append(parameter.name)
            try:
                inner = self.read(parameter.value)
            finally:
                self._stack.pop()
            if self._exposable(parameter.name):
                return Value(
                    _number(inner.value),
                    self.document_name(parameter.name),
                    frozenset({parameter.name}),
                )
            return Value(inner.value, None, inner.refs | {parameter.name})
        return Value(stripped)

    def text(self, text: Optional[str]) -> str:
        v = self.read(text).value
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float):
            return _format(v)
        return str(v)

    def number(self, text: Optional[str], *, what: str = "a value") -> float:
        """*text* as a number, taken as it is now: a sweep over the parameters
        it reads does not change where it is used."""
        value = self.read(text)
        self._pin(value, what)
        return _number(value.value)

    def quantity(
        self, text: Optional[str], *, scale: float = 1.0, offset: float = 0.0
    ) -> Any:
        """*text* times *scale*, plus *offset*: a number, or a document
        expression (``"${...}"``) where it was computed from parameters."""
        value = self.read(text)
        number = _number(value.value) * scale + offset
        if value.expr is None:
            return number
        body = value.expr if _atomic(value.expr) else f"({value.expr})"
        if scale != 1.0:
            body = f"{body} * {_format(scale)}"
        if offset:
            body = (
                f"{body} + {_format(offset)}"
                if offset > 0
                else f"{body} - {_format(-offset)}"
            )
        return "${" + body + "}"

    def _pin(self, value: Value, what: str) -> None:
        for name in value.refs:
            p = self.parameters.get(name)
            if p is not None and p.varied:
                self.pinned.setdefault(name, []).append(what)

    # ---------------------------------------------------------- expressions

    def _expression(self, source: str) -> Value:
        names: dict[str, str] = {}

        def placeholder(match: re.Match[str]) -> str:
            key = f"__p{len(names)}"
            names[key] = match.group(1)
            return key

        text = _PARAMETER.sub(placeholder, source)
        text = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", text))
        # `${ $a + $b }`: Python reads a leading space as an indent.
        text = text.strip()
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError:
            raise Unsupported(f"cannot compute ${{{source}}}") from None
        refs: set[str] = set()
        number = self._eval(tree.body, names, source, refs)
        expr = self._document_expression(tree.body, names)
        return Value(
            number, expr if expr is not None and refs else None, frozenset(refs)
        )

    def _eval(
        self, node: ast.AST, names: dict[str, str], source: str, refs: set[str]
    ) -> Any:
        if isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float, bool)
        ):
            return node.value
        if isinstance(node, ast.Name) and node.id in names:
            value = self.read("$" + names[node.id])
            refs.update(value.refs)
            refs.add(self._lookup(names[node.id]).name)
            return _number(value.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SYMBOLS:
            symbol = _SYMBOLS[type(node.op)]
            left = self._eval(node.left, names, source, refs)
            right = self._eval(node.right, names, source, refs)
            if divides_by_zero(symbol, float(right)):
                raise Unsupported(f"{source!r} divides by zero")
            try:
                result = binary_value(symbol, float(left), float(right), source)
            except ExpressionError as error:
                raise Unsupported(str(error)) from None
            # Whole numbers stay whole, as Python's own operators keep them.
            whole = all(
                isinstance(x, int) and not isinstance(x, bool) for x in (left, right)
            )
            return int(result) if whole and symbol != "/" and right >= 0 else result
        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd, ast.Not)
        ):
            operand = self._eval(node.operand, names, source, refs)
            if isinstance(node.op, ast.Not):
                return not operand
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BoolOp):
            values = [self._eval(v, names, source, refs) for v in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
        ):
            args = [self._eval(a, names, source, refs) for a in node.args]
            return _FUNCTIONS[node.func.id](*args)
        raise Unsupported(f"cannot compute ${{{source}}}")

    def _document_expression(
        self, node: ast.AST, names: dict[str, str]
    ) -> Optional[str]:
        """The document's spelling of *node*, or ``None`` where it has none
        (a parameter it cannot carry, a function it lacks)."""
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return _format(float(node.value))
        if isinstance(node, ast.Name) and node.id in names:
            parameter = self._lookup(names[node.id])
            if not self._exposable(parameter.name):
                return None
            return self.document_name(parameter.name)
        if isinstance(node, ast.BinOp) and type(node.op) in _SYMBOLS:
            left = self._document_expression(node.left, names)
            right = self._document_expression(node.right, names)
            if left is None or right is None:
                return None
            return f"({left} {_SYMBOLS[type(node.op)]} {right})"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = self._document_expression(node.operand, names)
            if operand is None:
                return None
            return f"(-{operand})" if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "pow" and len(node.args) == 2:
                base = self._document_expression(node.args[0], names)
                exponent = self._document_expression(node.args[1], names)
                if base is None or exponent is None:
                    return None
                return f"({base} ** {exponent})"
            function = _DOCUMENT_FUNCTIONS.get(node.func.id)
            if function is None:
                return None
            args = [self._document_expression(a, names) for a in node.args]
            if any(a is None for a in args):
                return None
            return f"{function}({', '.join(a for a in args if a is not None)})"
        return None


def _atomic(expr: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|\(.*\)", expr))


def _grouped(expr: str) -> bool:
    """Whether *expr* is one operand wherever it is put: a name, a number,
    or one parenthesised group (``(a) + (b)`` is two)."""
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[0-9.]+(?:[eE][-+]?[0-9]+)?", expr):
        return True
    if not (expr.startswith("(") and expr.endswith(")")):
        return False
    depth = 0
    for i, c in enumerate(expr):
        depth += (c == "(") - (c == ")")
        if depth == 0 and i < len(expr) - 1:
            return False
    return depth == 0


def shifted(value: Any, by: float) -> Any:
    """*value* -- a number, or a document expression (``"${...}"``, as
    :meth:`Values.quantity` writes one) -- plus *by*: a number for a number,
    else the expression with *by* added (``${t0}`` by 2 is ``${t0 + 2}``,
    ``${a * 2}`` by -1 ``${(a * 2) - 1}``)."""
    if not isinstance(value, str):
        return value + by
    text = value.strip()
    if not (text.startswith("${") and text.endswith("}")):
        raise ValueError(f"{value!r} is not a document expression")
    if not by:
        return value
    body = text[2:-1].strip()
    if not _grouped(body):
        body = f"({body})"
    sign = "+" if by > 0 else "-"
    return "${" + f"{body} {sign} {_format(abs(by))}" + "}"


def _is_number(text: Any) -> bool:
    """Whether *text* is a finite number: what a document parameter can hold.
    ``INF`` is read as the value it is, where it is used, and is no
    parameter of the document (whose values are finite)."""
    try:
        return math.isfinite(float(text))
    except (TypeError, ValueError):
        return False


def _number(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    # A boolean parameter's value as written: OpenSCENARIO spells it so.
    if text.lower() in ("true", "false"):
        return 1.0 if text.lower() == "true" else 0.0
    if text in ("inf", "INF", "Infinity"):
        return math.inf
    if text in ("-inf", "-INF", "-Infinity"):
        return -math.inf
    try:
        return float(text)
    except ValueError:
        raise Unsupported(f"{text!r} is not a number") from None


def declarations(node: Optional[Node]) -> list[tuple[str, str, str]]:
    """The ``ParameterDeclarations`` of *node*: (name, type, value)."""
    return [
        (
            attr(d, "name") or "",
            attr(d, "parameterType") or "string",
            attr(d, "value") or "",
        )
        for d in children(child(node, "ParameterDeclarations"), "ParameterDeclaration")
    ]
