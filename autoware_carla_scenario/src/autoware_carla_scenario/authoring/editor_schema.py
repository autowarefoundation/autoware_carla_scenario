"""The schema the web Scenario Editor generates its forms from.

The editor is a static web application (``web_editor/``, served at the
documentation site's ``/editor/``); it imports no Python.  What it knows of the
Scenario IR -- the document's JSON Schema, every action, condition, spawn
constraint and binding type with each of its fields, the entity kinds' default
blueprints and colours, and the documents a new scenario starts from -- is
:func:`editor_schema`, written as JSON by ``scenario-document schema``
(:mod:`.document_cli`) to ``web_editor/app/src/generated/editor_schema.json``.

Every :class:`~.registry.FieldSpec` attribute is carried over, so that a form
control can be generated from it alone: the kind of control, the label, the
default, the options of a select, the bounds, the unit, whether it is
required, what kind of place a lanelet field names, and the fields of a
record.  What the specs say for the code generator only (the builder, the
runtime class, the argument map) is left out.

The output is deterministic: the specs in the registry's order, and mappings
whose keys keep the order they are built in once dumped
(:func:`dump_editor_schema`) -- the order the editor writes a document in.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from typing import Any, get_args

from .entity_kinds import (
    AUTO_MODEL,
    BLUEPRINT_FAMILIES,
    COLOR_KINDS,
    DEFAULT_MODELS,
    NAMED_COLORS,
    PEDESTRIAN_AUTO_MODELS,
    PROP_KINDS,
    SIZED_KINDS,
    actor_kind,
)
from .models import DOCUMENT_FORMAT_VERSION, ScenarioDocument
from .registry import (
    ACTION_PHASES,
    COMPARISON_RULES,
    INT_KINDS,
    INT_LIST_KINDS,
    PHASE_HELP,
    SEARCHABLE_LANELET_KINDS,
    ActionSpec,
    BindingSpec,
    ConditionSpec,
    ConditionVisual,
    ConstraintSpec,
    FieldKind,
    FieldSpec,
    SelectOption,
    action_specs,
    binding_specs,
    condition_specs,
    constraint_specs,
)
from .starter import blank_document, new_document

__all__ = [
    "EDITOR_SCHEMA_VERSION",
    "dump_editor_schema",
    "editor_schema",
]

#: The version of the schema's own layout (not of the document format, which
#: is ``format_version``).  Raised when a key the editor reads changes meaning.
EDITOR_SCHEMA_VERSION = 1

#: Spec attributes the code generator reads and a form does not: the builder,
#: the runtime class and how its constructor's arguments are filled.
_CODEGEN_ONLY = frozenset(
    {"builder", "target", "argmap", "choices", "builds", "constants"}
)


def _jsonable(value: Any) -> Any:
    """*value* as plain JSON: tuples and sets as lists (a set sorted), a
    dataclass as the mapping of its fields, a non-finite float as a string."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass(value)
    raise TypeError(f"{type(value).__name__} is not JSON-serialisable: {value!r}")


def _dataclass(value: Any, keep: frozenset[str] = frozenset()) -> dict[str, Any]:
    """The fields of a dataclass instance, :data:`_CODEGEN_ONLY` left out
    (except the names in *keep*)."""
    return {
        field.name: _jsonable(getattr(value, field.name))
        for field in dataclasses.fields(value)
        if field.name not in _CODEGEN_ONLY or field.name in keep
    }


def _option(option: SelectOption) -> dict[str, Any]:
    """*option*; its ``aliases`` only where it has some, which the editor's
    validation reads as the option (``offside`` for ``opposite``)."""
    out: dict[str, Any] = {"value": option.value, "label": option.label}
    if option.aliases:
        out["aliases"] = list(option.aliases)
    return out


def _field(spec: FieldSpec) -> dict[str, Any]:
    """Every attribute of *spec*, its options and record fields included."""
    out = _dataclass(spec)
    out["options"] = [_option(option) for option in spec.options]
    out["item_fields"] = [_field(item) for item in spec.item_fields]
    return out


def _fields(fields: tuple[FieldSpec, ...]) -> list[dict[str, Any]]:
    return [_field(spec) for spec in fields]


def _visual(visual: ConditionVisual) -> dict[str, Any]:
    # A visual's ``target`` names the field a card reads its target from,
    # not a runtime class: the editor needs it.
    return _dataclass(visual, keep=frozenset({"target"}))


def _action(spec: ActionSpec) -> dict[str, Any]:
    out = _dataclass(spec)
    out["fields"] = _fields(spec.fields)
    out["actor_required"] = spec.actor_required
    return out


def _condition(spec: ConditionSpec) -> dict[str, Any]:
    out = _dataclass(spec)
    out["fields"] = _fields(spec.fields)
    out["visual"] = _visual(spec.visual)
    out["accepts_children"] = spec.accepts_children
    return out


def _constraint(spec: ConstraintSpec) -> dict[str, Any]:
    out = _dataclass(spec)
    out["fields"] = _fields(spec.fields)
    out["max_children"] = spec.max_children
    out["accepts_children"] = spec.accepts_children
    return out


def _binding(spec: BindingSpec) -> dict[str, Any]:
    out = _dataclass(spec)
    out["fields"] = _fields(spec.fields)
    out["fixed"] = {name: _jsonable(value) for name, value in spec.fixed}
    return out


#: An id :func:`~.models.new_id` makes: a prefix and eight random hex digits.
_RANDOM_ID = re.compile(r"\b([a-z]+)_[0-9a-f]{8}\b")


def _stable_ids(document: dict[str, Any]) -> dict[str, Any]:
    """*document* with each random id (:data:`_RANDOM_ID`) renamed
    ``<prefix>_<n>``, numbered in the order the ids first appear, wherever it
    is written (a value, or a key of ``ui.nodes``), so that the template is
    the same on every run."""
    text = json.dumps(document)
    names: dict[str, str] = {}
    counts: dict[str, int] = {}

    def rename(match: re.Match[str]) -> str:
        old = match.group(0)
        if old not in names:
            prefix = match.group(1)
            counts[prefix] = counts.get(prefix, 0) + 1
            names[old] = f"{prefix}_{counts[prefix]}"
        return names[old]

    renamed: dict[str, Any] = json.loads(_RANDOM_ID.sub(rename, text))
    return renamed


def _template(document: ScenarioDocument) -> dict[str, Any]:
    """*document* as it is saved (``to_yaml_dict``), its ids made stable and
    checked to load back as a document."""
    data = _stable_ids(document.to_yaml_dict())
    ScenarioDocument.model_validate(data)
    return data


def _entity_kinds() -> dict[str, Any]:
    """Each entity kind's default blueprint, the kind it acts as and what it
    may be given, and the colours an entity may name."""
    return {
        # In the order the editor offers them: the ego first, a prop last.
        "kinds": list(DEFAULT_MODELS),
        "default_models": dict(DEFAULT_MODELS),
        "acts_as": {kind: actor_kind(kind) for kind in DEFAULT_MODELS},
        "auto_model": AUTO_MODEL,
        "pedestrian_auto_models": list(PEDESTRIAN_AUTO_MODELS),
        "named_colors": {name: list(rgb) for name, rgb in NAMED_COLORS.items()},
        "color_kinds": sorted(COLOR_KINDS),
        "blueprint_families": dict(BLUEPRINT_FAMILIES),
        "prop_kinds": sorted(PROP_KINDS),
        "sized_kinds": sorted(SIZED_KINDS),
    }


def editor_schema() -> dict[str, Any]:
    """Everything the web Scenario Editor reads of the Scenario IR.

    Keys:
        ``schema_version``: :data:`EDITOR_SCHEMA_VERSION`.
        ``format_version``: the document format this describes
            (:data:`~.models.DOCUMENT_FORMAT_VERSION`).
        ``document_schema``: :class:`~.models.ScenarioDocument`'s JSON Schema.
        ``actions``, ``conditions``, ``constraints``, ``bindings``: each
            registered spec, in the registry's order, with its fields.
        ``field_kinds``: every :data:`~.registry.FieldKind`, and
            ``int_kinds``, ``int_list_kinds``, ``searchable_lanelet_kinds``,
            the groupings the validator branches on.
        ``phases``: the action phases, in the order a run performs them,
            each with its help; ``comparison_rules``: the comparison rules.
        ``entity_kinds``: :func:`_entity_kinds`.
        ``templates``: ``starter`` (the worked cut-in example) and ``blank``
            (the smallest valid document), as a document is saved.
    """
    return {
        "schema_version": EDITOR_SCHEMA_VERSION,
        "format_version": DOCUMENT_FORMAT_VERSION,
        "document_schema": ScenarioDocument.model_json_schema(),
        "actions": [_action(spec) for spec in action_specs()],
        "conditions": [_condition(spec) for spec in condition_specs()],
        "constraints": [_constraint(spec) for spec in constraint_specs()],
        "bindings": [_binding(spec) for spec in binding_specs()],
        "field_kinds": list(get_args(FieldKind)),
        "int_kinds": list(INT_KINDS),
        "int_list_kinds": list(INT_LIST_KINDS),
        "searchable_lanelet_kinds": sorted(SEARCHABLE_LANELET_KINDS),
        "phases": [
            {**_option(phase), "help": PHASE_HELP.get(phase.value, "")}
            for phase in ACTION_PHASES
        ],
        "comparison_rules": [_option(rule) for rule in COMPARISON_RULES],
        "entity_kinds": _entity_kinds(),
        "templates": {
            "starter": _template(new_document()),
            "blank": _template(blank_document()),
        },
    }


def dump_editor_schema(schema: dict[str, Any] | None = None) -> str:
    """*schema* (by default :func:`editor_schema`) as the JSON text written to
    the editor: two-space indents, a final newline.  Keys keep the order they
    are built in -- the model's field order for the document schema and the
    templates, the specs' attribute order -- which is deterministic, and is
    the order the editor writes a document in."""
    data = editor_schema() if schema is None else schema
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
