"""Render :mod:`autoware_carla_scenario.authoring._builders_generated`.

A builder used to be written out by hand for every primitive, and nearly all of
that writing was the same three moves: rename a field to the constructor's
keyword, lift a select's string into an enum, and pass the pieces the build
context holds.  The constructor already states all three -- in its signature --
so this module reads the signature and writes the builder.

It runs at development time, not at import time, and that is the point.  The
editor process imports :mod:`.registry` without CARLA installed, so nothing
there may introspect a runtime class; a generator that runs where CARLA *is*
installed can, and the code it emits is ordinary Python that mypy still checks
and a reader can still follow.  Generating also moves the failure: a spec that
names a keyword no constructor takes now breaks the build instead of breaking a
scenario against a live simulator.

Usage::

    uv run python -m autoware_carla_scenario.authoring.codegen          # write
    uv run python -m autoware_carla_scenario.authoring.codegen --check  # verify
"""

from __future__ import annotations

import argparse
import difflib
import json
import enum
import importlib
import inspect
import sys
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, cast

from ..conditions.base import BaseCondition
from ..templating import code_environment
from ..utils.card_target import target_module

# The generator's error and whether its rendered lines fit the formatter's
# width; every name stays importable from here.
from .codegen_lines import LINE_LENGTH as LINE_LENGTH
from .codegen_lines import GenerationError as GenerationError
from .codegen_lines import check_arguments_fit as _check_arguments_fit
from .codegen_lines import raise_line as _raise_line
from .registry import (
    BuiltPart,
    ActionSpec,
    ArgumentChoice,
    ConditionSpec,
    FieldSpec,
    action_specs,
    condition_specs,
)

__all__ = ["GenerationError", "diff_against_disk", "generate", "main"]

#: Where the rendered module lands, and the template that renders it.
_HERE = Path(__file__).parent

#: The CARLA client module, as the runtime imports it (``import ... as carla``).
_CARLA_MODULE = "typesafe_carla.carla"
TEMPLATES_DIR = _HERE / "templates"
OUTPUT_PATH = _HERE / "_builders_generated.py"
TEMPLATE_NAME = "builders.py.jinja"

#: Constructor parameters filled from the :class:`~.compiler.BuildContext`
#: rather than from a field.  A runtime class that grows one of these needs no
#: spec change: the generator sees it in the signature and wires it up.
CTX_PARAMS: dict[str, str] = {
    # The live mapping, not a copy: an ``action_completed`` condition may name
    # an action that is instantiated after it.
    "actions": "ctx.actions",
}

#: Field kinds holding text the document supplies, as opposed to a number or a
#: list ``coerce_params`` has already converted.  A parameter that accepts these
#: *and* something else is handed a ``str``, so that whatever a hand-edited
#: document put there reaches the runtime as the kind of value the editor means.
TEXT_KINDS: frozenset = frozenset({"text", "select", "entity", "action"})

#: What a :attr:`~.registry.BuiltPart.sources` name stands for: the expression
#: that builds it from the compiled node and the build context, and the import
#: that expression needs.  Parts of a node that are not fields -- its waypoint
#: conditions are condition trees, not parameters -- reach a builder this way.
COMPILED_SOURCES: dict[str, tuple[str, str]] = {
    "advance_conditions": (
        "instantiate_advance_conditions(compiled, ctx)",
        "from .builders import instantiate_advance_conditions",
    ),
}

#: Action constructor parameters the dispatcher passes positionally, or that
#: are filled from the compiled action rather than from a field.
ACTION_PARAMS: dict[str, str] = {
    "condition": "condition",
    "timing": "timing",
    "once": "compiled.node.once",
    "overrides": "compiled.node.overrides",
    # The actor's resolved kind decides, when the action is built, whether
    # it puts in or takes away a prop entity (``CompiledAction.actor_prop``).
    "actor_prop": "compiled.actor_prop",
}


# ---------------------------------------------------------------------------
# Runtime introspection
# ---------------------------------------------------------------------------


def _import_localns() -> dict[str, Any]:
    """Return the namespace needed to resolve the runtime's own annotations.

    Several constructors annotate a type they only import under
    ``TYPE_CHECKING`` -- ``carla.TrafficLightState``, ``BaseAction`` -- so
    :func:`typing.get_type_hints` cannot resolve them from module globals
    alone.  Handing it the framework's public names, and CARLA (typesafe_carla's
    ``typesafe_carla.carla``, under the name the runtime imports it as), closes
    that gap without asking the runtime to import anything it does not need.
    """
    namespace: dict[str, Any] = {"carla": importlib.import_module(_CARLA_MODULE)}
    for module_name in (
        "autoware_carla_scenario.actions",
        "autoware_carla_scenario.conditions",
        "autoware_carla_scenario.coordinate",
        "autoware_carla_scenario.trajectory",
        "autoware_carla_scenario.driver.control",
    ):
        module = importlib.import_module(module_name)
        namespace.update(
            {name: getattr(module, name) for name in dir(module) if name[0] != "_"}
        )
    return namespace


def _resolve_target(target: str) -> tuple[Any, str, str]:
    """Return ``(class, module path, class name)`` for a ``"..mod:Name"`` target."""
    try:
        relative, name = target.split(":", 1)
    except ValueError as exc:
        raise GenerationError(
            f"target {target!r} must be written '<relative module>:<class name>'"
        ) from exc
    absolute = target_module(relative)
    try:
        module = importlib.import_module(absolute)
        return getattr(module, name), relative, name
    except (ImportError, AttributeError) as exc:
        raise GenerationError(f"target {target!r} does not resolve: {exc}") from exc


@dataclass(frozen=True)
class _Parameter:
    """One constructor parameter, with its annotation resolved."""

    name: str
    annotation: Any
    has_default: bool
    keyword_only: bool


def _parameters(cls: Any, localns: dict[str, Any]) -> "list[_Parameter]":
    """Return *cls*'s constructor parameters, ``self`` excluded."""
    try:
        hints = typing.get_type_hints(cls.__init__, localns=localns)
    except NameError as exc:  # pragma: no cover -- guarded by _import_localns
        raise GenerationError(
            f"cannot resolve the annotations of {cls.__name__}.__init__: {exc}. "
            f"Add the missing name to codegen._import_localns."
        ) from exc
    signature = inspect.signature(cls.__init__)
    return [
        _Parameter(
            name=name,
            annotation=hints.get(name, parameter.annotation),
            has_default=parameter.default is not inspect.Parameter.empty,
            keyword_only=parameter.kind is inspect.Parameter.KEYWORD_ONLY,
        )
        for name, parameter in list(signature.parameters.items())[1:]
    ]


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


def _import_line(obj: Any, name: str, preferred: str) -> str:
    """Return the import statement that brings *name* into a builder.

    The package is preferred over the defining module when it re-exports the
    name, so generated code reads like the hand-written builders it replaces
    (``from ..conditions import SpeedCondition``, not the module it lives in).
    """
    absolute = "autoware_carla_scenario" + preferred[1:].replace("..", ".")
    package = importlib.import_module(absolute)
    if getattr(package, name, None) is obj:
        return f"from {preferred} import {name}"
    return _home_import_line(obj, name)


def _home_import_line(obj: Any, name: str) -> str:
    """The import of *name* from the module that defines *obj*."""
    defining = getattr(obj, "__module__", "")
    if not defining.startswith("autoware_carla_scenario."):
        raise GenerationError(f"cannot place an import for {name!r} ({defining})")
    return "from .." + defining[len("autoware_carla_scenario.") :] + f" import {name}"


def _enum_import_line(enum_type: Any, name: str) -> str:
    """The import of enum *name*, the same in every builder whatever it
    builds: from the top-level package it lives in when that re-exports it
    (``from ..conditions import ComparisonRule``), else from its own module
    (``RequestedIndicator``, which ``conditions`` re-exports and ``actions``
    does not, from ``..utils.turn_indicator``)."""
    defining = getattr(enum_type, "__module__", "")
    parts = defining.split(".")
    if len(parts) > 2 and parts[0] == "autoware_carla_scenario":
        package = importlib.import_module(".".join(parts[:2]))
        if getattr(package, name, None) is enum_type:
            return f"from ..{parts[1]} import {name}"
    return _home_import_line(enum_type, name)


def _enum_expression(
    enum_type: Any,
    source: str,
    options: "tuple[str, ...]",
    where: str,
    package: str,
) -> tuple[str, Optional[str]]:
    """Return the expression lifting *source* into *enum_type*, and its import.

    A select's option values are matched against the enum's member *names* and
    its member *values*, so the registry may spell them either way -- which it
    does: ``ComparisonRule`` is chosen by name, ``TurnDirection`` by value.
    Deciding here rather than per builder is what makes the option lists and
    the enums impossible to drift apart: an option matching neither is an error
    now, where before it only surfaced as a ``KeyError`` at build time.
    """
    if _is_carla_type(enum_type):
        # CARLA's enums (``carla.TrafficLightState``) are read off the module
        # the runtime imports with ``getattr`` and checked with ``hasattr``,
        # whatever kind of class the client makes them.  Checking matters most
        # here: this is the mirror the registry cannot import, and an option
        # that no longer names a member would otherwise raise only against a
        # live simulator.
        unknown = [option for option in options if not hasattr(enum_type, option)]
        if unknown:
            raise GenerationError(
                f"{where}: options {unknown} are not members of "
                f"carla.{enum_type.__name__}; the select has drifted from CARLA"
            )
        return (
            f"getattr(carla.{enum_type.__name__}, str({source}))",
            f"import {_CARLA_MODULE} as carla",
        )

    name = enum_type.__name__
    names = {member.name for member in enum_type}
    values = {str(member.value) for member in enum_type}
    if not options:
        raise GenerationError(f"{where}: enum field has no options to check")
    by_name = all(option in names for option in options)
    by_upper = all(option.upper() in names for option in options)
    by_value = all(option in values for option in options)
    if not (by_name or by_upper or by_value):
        unknown = [
            option
            for option in options
            if option not in names
            and option.upper() not in names
            and option not in values
        ]
        raise GenerationError(
            f"{where}: options {unknown} name neither a member nor a value of "
            f"{name}; the select and the enum have drifted apart"
        )
    _check_unambiguous(enum_type, options, by_name, by_upper, by_value, where)
    if by_name:
        expression = f"{name}[str({source})]"
    elif by_upper:
        expression = f"{name}[str({source}).upper()]"
    else:
        expression = f"{name}(str({source}))"
    return expression, _enum_import_line(enum_type, name)


def _check_unambiguous(
    enum_type: Any,
    options: "tuple[str, ...]",
    by_name: bool,
    by_upper: bool,
    by_value: bool,
    where: str,
) -> None:
    """Fail when reading an option as a name and as a value disagree.

    Both readings are accepted because the registry uses both, so an enum whose
    member names and values cross over -- ``LEFT = "right"`` -- would let the
    order the readings are tried in decide the meaning.  Nothing in the tree is
    shaped that way today; this makes sure nothing quietly becomes so.
    """
    readings = []
    if by_name:
        readings.append({option: enum_type[option] for option in options})
    if by_upper:
        readings.append({option: enum_type[option.upper()] for option in options})
    if by_value:
        readings.append({option: enum_type(option) for option in options})
    first = readings[0]
    for other in readings[1:]:
        disagree = [option for option in options if first[option] is not other[option]]
        if disagree:
            raise GenerationError(
                f"{where}: options {disagree} mean different members read as a "
                f"name and read as a value of {enum_type.__name__}"
            )


def _constant_expression(dotted: str) -> tuple[str, str]:
    """Return the expression and import for a ``"..mod:Name.MEMBER"`` constant."""
    holder, _, member = dotted.partition(":")
    name, _, attribute = member.partition(".")
    obj, relative, _ = _resolve_target(f"{holder}:{name}")
    if attribute and not hasattr(obj, attribute):
        raise GenerationError(f"constant {dotted!r} has no attribute {attribute!r}")
    return member, _import_line(obj, name, relative)


# ---------------------------------------------------------------------------
# Rendering model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderedCase:
    """One branch of a discriminated argument, as source text."""

    when: str
    expr: str


@dataclass(frozen=True)
class RenderedChoice:
    """A discriminated argument, as source text."""

    kwarg: str
    discriminator: str
    cases: "tuple[RenderedCase, ...]"
    raise_line: str


@dataclass(frozen=True)
class RenderedPart:
    """One call inside a built argument, as keyword/expression pairs.

    Kept as pairs rather than joined source so the template can put one keyword
    per line with a trailing comma.  That is a *magic trailing comma*, which
    ``ruff-format`` leaves exactly as written -- this generator renders what the
    formatter would write, and a call whose width it would otherwise have to
    predict is how that contract gets broken.
    """

    pieces: "tuple[tuple[str, str], ...]"
    when_present: str = ""


@dataclass(frozen=True)
class RenderedBuild:
    """An argument the builder assembles before the constructor call."""

    kwarg: str
    #: ``"single"``, ``"list"`` or ``"over"`` -- see :class:`BuiltArgument`.
    mode: str
    #: The constructor every part calls.
    cls: str = ""
    parts: "tuple[RenderedPart, ...]" = ()
    over: str = ""


@dataclass(frozen=True)
class RenderedBuilder:
    """Everything the template needs to write one builder."""

    name: str
    type_id: str
    node: str
    cls: str
    article: str
    imports: "tuple[str, ...]"
    choices: "tuple[RenderedChoice, ...]"
    builds: "tuple[RenderedBuild, ...]"
    args: "tuple[tuple[str, str], ...]"
    uses_params: bool
    needs_actor_assert: bool
    #: The target only ever reports a failure (its class sets
    #: ``REPORTS_ONLY_FAILURE``): a persistent block never fires around it.
    failure_only: bool = False
    #: The target is judged once the run is over (its class sets
    #: ``IS_POST_RUN``): it reads nothing while the run goes on, so it is no
    #: trigger, waypoint condition or child of a composition.
    post_run: bool = False

    @property
    def overrides(self) -> bool:
        """Whether the builder passes the card's *overrides* (the constructor
        takes control domains of an entity)."""
        return any(name == "overrides" for name, _ in self.args)

    @property
    def once(self) -> bool:
        """Whether the builder passes the card's *once* (the constructor can
        fire more than once)."""
        return any(name == "once" for name, _ in self.args)


def _is_carla_type(annotation: type) -> bool:
    """Whether *annotation* comes from the CARLA client library,
    typesafe_carla's ``typesafe_carla.carla``.

    Asked of the module rather than read off ``__module__``, so the generated
    file does not depend on how the client spells its own module name.
    """
    module = importlib.import_module(_CARLA_MODULE)
    return getattr(module, annotation.__name__, None) is annotation


def _is_enum(annotation: Any) -> bool:
    """Whether *annotation* is an enum a select is lifted into."""
    return isinstance(annotation, type) and (
        issubclass(annotation, enum.Enum) or _is_carla_type(annotation)
    )


def _names_every_option(enum_type: Any, options: "tuple[str, ...]") -> bool:
    """Whether every one of *options* reads as a member of *enum_type*, the
    ways :func:`_enum_expression` reads them (one way for all)."""
    if _is_carla_type(enum_type):
        return all(hasattr(enum_type, option) for option in options)
    names = {member.name for member in enum_type}
    values = {str(member.value) for member in enum_type}
    return (
        all(option in names for option in options)
        or all(option.upper() in names for option in options)
        or all(option in values for option in options)
    )


def _enum_type(
    annotation: Any, options: "tuple[str, ...]", where: str
) -> Optional[type]:
    """The enum a select with *options* is lifted into for a parameter
    annotated *annotation*: the annotation itself, or -- of a union of enums
    only (a ``TurnIndicatorAction``'s ``state`` takes a
    ``RequestedIndicator`` or a ``TurnIndicatorState``) -- the one member
    that names every option; ``None`` for any other annotation.

    Raises:
        GenerationError: No member of the union, or more than one, names
            every option: which to lift into is not the order it is written in.
    """
    if _is_enum(annotation):
        return cast(type, annotation)
    members = typing.get_args(annotation)
    if not (
        typing.get_origin(annotation) in (typing.Union, types.UnionType)
        and members
        and all(_is_enum(each) for each in members)
    ):
        return None
    covering = [each for each in members if _names_every_option(each, options)]
    if len(covering) != 1:
        named = [each.__name__ for each in members]
        raise GenerationError(
            f"{where}: {len(covering)} of the enums {named} name every option "
            f"{list(options)}; exactly one must, to say which the select is "
            "lifted into"
        )
    return cast(type, covering[0])


def _field_expression(
    field: FieldSpec,
    parameter: _Parameter,
    where: str,
    package: str,
    source: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Return the expression feeding *parameter* from *field*.

    No ``float()`` or ``int()`` appears here on purpose: ``coerce_params`` has
    already converted the value to the type ``FieldSpec.kind`` declares.  The
    hand-written builders converted a second time, and the ``or default``
    idiom they used to do it turned a deliberate ``0.0`` back into the default.

    *source* is where the value is read from: the node's ``params`` by
    default, a record's ``item`` for a ``record_list`` field's sub-field.
    """
    if source is None:
        source = f'params["{field.name}"]'
    annotation = parameter.annotation
    options = tuple(option.value for option in field.options)
    lifted = _enum_type(annotation, options, where)
    if lifted is not None:
        return _enum_expression(lifted, source, options, where, package)
    if annotation is str or (
        field.kind in TEXT_KINDS and str in typing.get_args(annotation)
    ):
        # ``coerce_params`` converts every numeric kind and leaves the text-like
        # ones as the document wrote them, so this is where a text field's type
        # is settled.  It covers the parameters that accept a union as well as
        # the ones annotated plainly: ``validate_document`` compares a select
        # against its options as ``str(value)``, so a value that is not a string
        # but reads as a valid option passes validation and arrives here as it
        # was written.
        #
        # For an ``entity`` field this is defence rather than conversion --
        # ``_compile_condition`` has already replaced the id with a role name --
        # and it is kept uniform on purpose: a rule that holds for every text
        # kind needs no per-kind exception to stay true when one of those
        # guarantees moves.
        #
        # An optional one is the exception that has to be made, and only
        # because ``str`` is total: ``str(None)`` is the string ``"None"``,
        # which is a perfectly good role name as far as every later step is
        # concerned, so an unset entity field would arrive at the runtime as a
        # vehicle called "None" rather than as no vehicle at all.
        if _optional(field, annotation):
            return f"(str({source}) if {source} is not None else None)", None
        return f"str({source})", None
    return source, None


def _built_field_expression(field: FieldSpec) -> str:
    """Return the expression passing *field* to a ``builds`` target.

    A text field is settled as :func:`_field_expression` settles one fed to
    the constructor directly: ``coerce_params`` leaves text as the document
    wrote it, so a number written there reaches the helper as a number, and
    a helper that parses the text would raise on it at setup (#2630).

    A field whose default is ``None`` may arrive unset, and has to stay
    ``None`` rather than become the string ``"None"``.  An ``entity`` or
    ``action`` one is passed as it is: the validator has matched it against
    the document's own ids, so it is already a string or unset, and the
    conditional ``str()`` would be wider than the formatter leaves one line.
    """
    source = f'params["{field.name}"]'
    if field.kind not in TEXT_KINDS:
        return source
    if field.default is not None:
        return f"str({source})"
    if field.kind in ("entity", "action"):
        return source
    return f"(str({source}) if {source} is not None else None)"


def _optional(field: FieldSpec, annotation: Any) -> bool:
    """Whether *field* may be left unset and its parameter accepts ``None``.

    Both halves are required.  A field the spec marks optional whose parameter
    is not ``Optional`` is a spec bug rather than a value to pass through, and
    an ``Optional`` parameter behind a required field never receives ``None``.
    """
    return not field.required and type(None) in typing.get_args(annotation)


def _build_one(
    spec: "ConditionSpec | ActionSpec", localns: dict[str, Any]
) -> RenderedBuilder:
    """Turn one spec and its target constructor into a rendered builder."""
    cls, relative, class_name = _resolve_target(spec.target)
    where = f"{spec.type_id} -> {class_name}"
    is_action = isinstance(spec, ActionSpec)

    fields = {field.name: field for field in spec.fields}
    unknown = {name for name, _ in spec.argmap} - set(fields)
    if unknown:
        raise GenerationError(f"{where}: argmap names absent fields {sorted(unknown)}")
    by_kwarg = _fields_by_kwarg(spec, fields, where)

    imports = [_import_line(cls, class_name, relative)]
    choices, consumed = _render_choices(spec, fields, where, imports)
    builds, built_from = _render_builds(spec, fields, where, imports)
    consumed |= built_from
    parameters = {parameter.name: parameter for parameter in _parameters(cls, localns)}
    records = _record_builds(
        parameters, by_kwarg, consumed, where, relative, localns, imports
    )
    builds += records
    consumed |= {build.over for build in records}
    built = {build.kwarg for build in builds}

    constants = _render_constants(spec, by_kwarg, parameters, where, imports)

    args: list[tuple[str, str]] = []
    uses_params = bool(choices)
    for name, parameter in parameters.items():
        if name in constants:
            args.append((name, constants[name]))
            continue
        if name in built:
            # Assembled in the prelude; the constructor takes the local.
            args.append((name, name))
            uses_params = True
            continue
        expression = _argument(
            spec, name, parameter, by_kwarg, consumed, choices, where, relative, imports
        )
        if expression is None:
            continue
        if "params[" in expression:
            uses_params = True
        args.append((name, expression))

    _check_required(parameters, args, where)
    _check_all_fields_used(by_kwarg, parameters, consumed, where)
    _check_arguments_fit(args, where)
    failure_only = not is_action and bool(getattr(cls, "REPORTS_ONLY_FAILURE", False))
    post_run = not is_action and bool(getattr(cls, "IS_POST_RUN", False))

    return RenderedBuilder(
        name=spec.builder,
        type_id=spec.type_id,
        node="Action" if is_action else "Condition",
        cls=class_name,
        article="an" if class_name[0] in "AEIOU" else "a",
        imports=tuple(dict.fromkeys(imports)),
        choices=choices,
        builds=builds,
        args=tuple(args),
        uses_params=uses_params,
        needs_actor_assert=isinstance(spec, ActionSpec) and spec.actor_required,
        failure_only=failure_only,
        post_run=post_run,
    )


def _fields_by_kwarg(
    spec: "ConditionSpec | ActionSpec", fields: dict[str, FieldSpec], where: str
) -> dict[str, FieldSpec]:
    """Map each constructor keyword to the field feeding it.

    A field with no argmap entry feeds the keyword of its own name; one with
    several entries feeds each of them.  Two fields feeding one keyword is a
    spec bug, reported rather than letting the later one win silently.
    """
    targets: dict[str, list[str]] = {}
    for name, kwarg in spec.argmap:
        targets.setdefault(name, []).append(kwarg)
    by_kwarg: dict[str, FieldSpec] = {}
    for name, field in fields.items():
        for kwarg in targets.get(name, [name]):
            if kwarg in by_kwarg:
                raise GenerationError(
                    f"{where}: fields {by_kwarg[kwarg].name!r} and {name!r} "
                    f"both feed {kwarg!r}"
                )
            by_kwarg[kwarg] = field
    return by_kwarg


def _render_constants(
    spec: "ConditionSpec | ActionSpec",
    by_kwarg: dict[str, FieldSpec],
    parameters: "dict[str, _Parameter]",
    where: str,
    imports: list[str],
) -> dict[str, str]:
    """Render the spec's fixed arguments, keyword -> expression.

    A constant naming no parameter, or a parameter a field already feeds, is a
    spec bug: the first would be dropped and the second would make the field a
    control that does nothing.
    """
    rendered: dict[str, str] = {}
    for kwarg, source in spec.constants:
        if kwarg not in parameters:
            raise GenerationError(
                f"{where}: constant for {kwarg!r}, which the constructor does "
                f"not take"
            )
        if kwarg in by_kwarg:
            raise GenerationError(
                f"{where}: {kwarg!r} is both a constant and fed by field "
                f"{by_kwarg[kwarg].name!r}"
            )
        if kwarg in rendered:
            raise GenerationError(f"{where}: duplicate constants for {kwarg!r}")
        rendered[kwarg] = _built_constant(source, imports)
    return rendered


def _record_item_class(annotation: Any) -> Any:
    """The class of a list parameter's items: ``X`` of ``list[X]``,
    ``Sequence[X]`` or ``tuple[X, ...]``, else None."""
    if typing.get_origin(annotation) not in (list, tuple, Sequence):
        return None
    args = [arg for arg in typing.get_args(annotation) if arg is not Ellipsis]
    if len(args) != 1 or not isinstance(args[0], type):
        return None
    return args[0]


def _record_builds(
    parameters: dict[str, _Parameter],
    by_kwarg: dict[str, FieldSpec],
    consumed: set[str],
    where: str,
    package: str,
    localns: dict[str, Any],
    imports: list[str],
) -> "tuple[RenderedBuild, ...]":
    """Render a ``record_list`` field as one item-class call per record.

    The item class is the parameter's annotation (``list[AdversitySpec]``),
    and each of the field's ``item_fields`` feeds the item constructor's
    keyword of its name, through :func:`_field_expression` -- so a select is
    lifted into its enum there as it is at the top level.  The item
    constructor gets the checks a target does: every item field reaches a
    keyword, and every keyword without a default is fed.
    """
    rendered: list[RenderedBuild] = []
    for name, parameter in parameters.items():
        field = by_kwarg.get(name)
        if field is None or field.kind != "record_list" or field.name in consumed:
            continue
        item_cls = _record_item_class(parameter.annotation)
        if item_cls is None:
            raise GenerationError(
                f"{where}: record list {field.name!r} feeds {name!r}, which is "
                f"not annotated as a list of one class"
            )
        item_where = f"{where} [{field.name}: {item_cls.__name__}]"
        item_parameters = {p.name: p for p in _parameters(item_cls, localns)}
        pieces: list[tuple[str, str]] = []
        for item in field.item_fields:
            item_parameter = item_parameters.get(item.name)
            if item_parameter is None:
                raise GenerationError(
                    f"{item_where}: field {item.name!r} reaches no argument"
                )
            expression, import_line = _field_expression(
                item, item_parameter, item_where, package, f'item["{item.name}"]'
            )
            if import_line:
                imports.append(import_line)
            pieces.append((item.name, expression))
        _check_required(item_parameters, pieces, item_where)
        imports.append(_import_line(item_cls, item_cls.__name__, package))
        rendered.append(
            RenderedBuild(
                kwarg=name,
                mode="over",
                cls=item_cls.__name__,
                over=field.name,
                parts=(RenderedPart(pieces=tuple(pieces)),),
            )
        )
    return tuple(rendered)


def _render_builds(
    spec: "ConditionSpec | ActionSpec",
    fields: dict[str, FieldSpec],
    where: str,
    imports: list[str],
) -> "tuple[tuple[RenderedBuild, ...], set[str]]":
    """Render every :class:`BuiltArgument`, returning the fields they consume.

    The checks are the point of saying this in the spec rather than by hand: a
    part naming a field that does not exist, or a shape that sets neither
    ``parts`` nor ``over``, fails generation instead of rendering a builder
    that raises at scenario setup.
    """
    rendered: list[RenderedBuild] = []
    consumed: set[str] = set()

    for build in spec.builds:
        cls, relative, class_name = _resolve_target(build.target)
        imports.append(_import_line(cls, class_name, relative))

        def one_call(
            part: BuiltPart, extra: "tuple[tuple[str, str], ...]" = ()
        ) -> "tuple[tuple[str, str], ...]":
            """Return the keyword/expression pairs for one call."""
            pieces: list[tuple[str, str]] = list(extra)
            for kwarg, constant in part.constants:
                pieces.append((kwarg, _built_constant(constant, imports)))
            for kwarg, field_name in part.args:
                if field_name not in fields:
                    raise GenerationError(
                        f"{where}: build for {build.kwarg!r} names absent field "
                        f"{field_name!r}"
                    )
                consumed.add(field_name)
                pieces.append((kwarg, _built_field_expression(fields[field_name])))
            for kwarg, source in part.sources:
                if source not in COMPILED_SOURCES:
                    raise GenerationError(
                        f"{where}: build for {build.kwarg!r} names unknown source "
                        f"{source!r}; known: {sorted(COMPILED_SOURCES)}"
                    )
                if source == "advance_conditions" and not (
                    isinstance(spec, ActionSpec) and spec.vertex_conditions
                ):
                    raise GenerationError(
                        f"{where}: only an action spec with vertex_conditions "
                        f"has advance conditions to pass"
                    )
                expression, import_line = COMPILED_SOURCES[source]
                imports.append(import_line)
                pieces.append((kwarg, expression))
            return tuple(pieces)

        if build.over:
            if build.over not in fields:
                raise GenerationError(
                    f"{where}: build for {build.kwarg!r} maps over absent field "
                    f"{build.over!r}"
                )
            if not build.item_kwarg:
                raise GenerationError(
                    f"{where}: build for {build.kwarg!r} maps over "
                    f"{build.over!r} but names no item_kwarg"
                )
            consumed.add(build.over)
            part = build.parts[0] if build.parts else BuiltPart()
            rendered.append(
                RenderedBuild(
                    kwarg=build.kwarg,
                    mode="over",
                    cls=class_name,
                    over=build.over,
                    parts=(
                        RenderedPart(
                            pieces=one_call(part, ((build.item_kwarg, "item"),))
                        ),
                    ),
                )
            )
            continue

        if not build.parts:
            raise GenerationError(
                f"{where}: build for {build.kwarg!r} sets neither parts nor over"
            )

        parts = tuple(
            RenderedPart(pieces=one_call(part), when_present=part.when_present)
            for part in build.parts
        )
        for part in build.parts:
            if part.when_present and part.when_present not in fields:
                raise GenerationError(
                    f"{where}: build for {build.kwarg!r} is conditional on absent "
                    f"field {part.when_present!r}"
                )
            if part.when_present:
                consumed.add(part.when_present)
        rendered.append(
            RenderedBuild(
                kwarg=build.kwarg,
                mode=(
                    "single"
                    if len(parts) == 1 and not parts[0].when_present
                    else "list"
                ),
                cls=class_name,
                parts=parts,
            )
        )

    return tuple(rendered), consumed


def _built_constant(source: str, imports: list[str]) -> str:
    """Return a built argument's constant, importing it when it names a class.

    A bare literal -- ``0.0``, ``"s"`` -- is source text and stands as written;
    anything shaped like a target is resolved so that a renamed enum member
    fails generation rather than at scenario setup.
    """
    if ":" not in source:
        return source
    expression, import_line = _constant_expression(source)
    imports.append(import_line)
    return expression


def _render_choices(
    spec: "ConditionSpec | ActionSpec",
    fields: dict[str, FieldSpec],
    where: str,
    imports: list[str],
) -> "tuple[tuple[RenderedChoice, ...], set[str]]":
    """Render every :class:`ArgumentChoice`, returning the fields they consume."""
    rendered: list[RenderedChoice] = []
    consumed: set[str] = set()
    for choice in spec.choices:
        discriminator = fields.get(choice.discriminator)
        if discriminator is None or discriminator.kind != "select":
            raise GenerationError(
                f"{where}: choice for {choice.kwarg!r} discriminates on "
                f"{choice.discriminator!r}, which is not a select field"
            )
        consumed.add(choice.discriminator)
        _check_exhaustive(choice, discriminator, where)

        cases: list[RenderedCase] = []
        for case in choice.cases:
            if bool(case.constant) == bool(case.field):
                raise GenerationError(
                    f"{where}: case {case.when!r} must set exactly one of "
                    f"constant and field"
                )
            if case.constant:
                expression, import_line = _constant_expression(case.constant)
                imports.append(import_line)
            else:
                if case.field not in fields:
                    raise GenerationError(
                        f"{where}: case {case.when!r} names absent field "
                        f"{case.field!r}"
                    )
                consumed.add(case.field)
                expression = f'params["{case.field}"]'
            cases.append(RenderedCase(when=json.dumps(case.when), expr=expression))
        rendered.append(
            RenderedChoice(
                kwarg=choice.kwarg,
                discriminator=choice.discriminator,
                cases=tuple(cases),
                raise_line=_raise_line(spec.type_id, choice.discriminator, where),
            )
        )
    return tuple(rendered), consumed


def _check_exhaustive(
    choice: ArgumentChoice, discriminator: FieldSpec, where: str
) -> None:
    """Fail unless every option of *discriminator* has exactly one case."""
    options = [option.value for option in discriminator.options]
    cased = [case.when for case in choice.cases]
    missing = [option for option in options if option not in cased]
    extra = [when for when in cased if when not in options]
    if missing:
        raise GenerationError(
            f"{where}: {choice.discriminator!r} offers {missing} with no case "
            f"for {choice.kwarg!r}. Every option needs one -- an option that "
            f"falls through is the bug this check exists to catch."
        )
    if extra:
        raise GenerationError(
            f"{where}: cases for {extra} that {choice.discriminator!r} never offers"
        )
    if len(set(cased)) != len(cased):
        raise GenerationError(f"{where}: duplicate cases for {choice.kwarg!r}")


def _argument(
    spec: "ConditionSpec | ActionSpec",
    name: str,
    parameter: _Parameter,
    by_kwarg: dict[str, FieldSpec],
    consumed: set[str],
    choices: "tuple[RenderedChoice, ...]",
    where: str,
    package: str,
    imports: list[str],
) -> Optional[str]:
    """Return the expression for constructor parameter *name*, or ``None``.

    ``None`` means "leave it to its default": a parameter no field feeds and no
    context supplies is one the registry has chosen not to expose, and the
    constructor's own default is the single place its value should live.
    """
    if any(choice.kwarg == name for choice in choices):
        return name
    if name == "label":
        return "compiled.label"
    if name in CTX_PARAMS:
        return CTX_PARAMS[name]
    if isinstance(spec, ActionSpec):
        if name in ACTION_PARAMS:
            return ACTION_PARAMS[name]
        if name == "entity_name" and (spec.actor_required or spec.actor_optional):
            return "compiled.actor_role"
    elif isinstance(spec, ConditionSpec):
        child = _children_expression(spec, name, parameter)
        if child is not None:
            return child
    field = by_kwarg.get(name)
    if field is None or field.name in consumed:
        return None
    expression, import_line = _field_expression(field, parameter, where, package)
    if import_line:
        imports.append(import_line)
    return expression


def _children_expression(
    spec: ConditionSpec, name: str, parameter: _Parameter
) -> Optional[str]:
    """Return how a composite or wrapper hands its children to the constructor.

    Which parameter that is comes from the signature rather than a convention:
    ``AndCondition`` calls it ``conditions`` and ``NotCondition`` calls it
    ``condition``, and the shape -- many or exactly one -- is what the spec's
    ``kind`` already says.
    """
    if spec.kind == "composite" and typing.get_origin(parameter.annotation) in (
        list,
        tuple,
        Sequence,
    ):
        return "children"
    if spec.kind == "wrapper" and _is_condition_annotation(parameter.annotation):
        return "children[0]"
    return None


def _is_condition_annotation(annotation: Any) -> bool:
    """Whether *annotation* is a single condition -- what a wrapper wraps.

    Read off the annotation rather than off the parameter name, so a wrapper
    that calls its child ``inner`` is recognised the same as one that calls it
    ``condition``.
    """
    origin = typing.get_origin(annotation)
    if origin is typing.Union:
        return any(
            _is_condition_annotation(arg)
            for arg in typing.get_args(annotation)
            if arg is not type(None)
        )
    return isinstance(annotation, type) and issubclass(annotation, BaseCondition)


def _check_required(
    parameters: dict[str, _Parameter],
    args: "list[tuple[str, str]]",
    where: str,
) -> None:
    """Fail when a parameter with no default is left unfilled."""
    filled = {name for name, _ in args}
    missing = [
        name
        for name, parameter in parameters.items()
        if not parameter.has_default and name not in filled
    ]
    if missing:
        raise GenerationError(
            f"{where}: nothing supplies the required argument(s) {missing}. "
            f"Add a field, an argmap entry, or hand-write the builder."
        )


def _check_all_fields_used(
    by_kwarg: dict[str, FieldSpec],
    parameters: dict[str, _Parameter],
    consumed: set[str],
    where: str,
) -> None:
    """Fail when a field reaches no constructor argument.

    An editable field the runtime never receives is a control that does
    nothing, which is worse than a missing one: the author sets it and the
    scenario ignores them.
    """
    stranded = [
        field.name
        for kwarg, field in by_kwarg.items()
        if kwarg not in parameters and field.name not in consumed
    ]
    if stranded:
        raise GenerationError(
            f"{where}: field(s) {stranded} reach no constructor argument. "
            f"Fix the argmap, or hand-write the builder."
        )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def generate() -> str:
    """Return the rendered source of the generated builders module."""
    localns = _import_localns()
    specs: "list[ConditionSpec | ActionSpec]" = [
        *(spec for spec in condition_specs() if spec.target),
        *(spec for spec in action_specs() if spec.target),
    ]
    builders = [_build_one(spec, localns) for spec in specs]
    environment = code_environment(TEMPLATES_DIR)
    return environment.get_template(TEMPLATE_NAME).render(builders=builders)


def diff_against_disk(rendered: str) -> str:
    """Return a unified diff of the committed module against *rendered*.

    An empty string means they agree.  The diff itself is the useful part of a
    drift failure: it says which spec moved, which is what the reader needs.
    """
    current = OUTPUT_PATH.read_text(encoding="utf-8") if OUTPUT_PATH.exists() else ""
    if current == rendered:
        return ""
    return "".join(
        difflib.unified_diff(
            current.splitlines(keepends=True),
            rendered.splitlines(keepends=True),
            fromfile=f"committed/{OUTPUT_PATH.name}",
            tofile=f"generated/{OUTPUT_PATH.name}",
            n=1,
        )
    )


def main(argv: "list[str] | None" = None) -> int:
    """Write the generated module, or check that the file on disk matches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the file on disk is not what would be generated",
    )
    args = parser.parse_args(argv)

    rendered = generate()
    if args.check:
        stale = diff_against_disk(rendered)
        if stale:
            print(stale, file=sys.stderr)
            print(
                "Regenerate with:\n"
                "    uv run python -m autoware_carla_scenario.authoring.codegen",
                file=sys.stderr,
            )
            return 1
        return 0
    OUTPUT_PATH.write_text(rendered, encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
