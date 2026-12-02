"""Turn HTML form submissions into typed IR parameters.

The inspector renders controls from :class:`FieldSpec` metadata, so parsing
them back is metadata-driven too: this module never looks at a primitive's
``type``, only at the kinds of fields its spec declares.

The whole numbers a form posts -- a list field's items and a record list's
row count -- are parsed by :mod:`.form_values`, which the library check
compiles (#2135).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

from ..trajectory.authoring import (
    parse_relative_vertices,
    parse_route_vertices,
    parse_vertices,
)
from ..authoring.hydra_config import MAP_EXCLUSION_REF
from ..authoring.registry import (
    INT_KINDS,
    INT_LIST_KINDS,
    REFERENCE_PATTERN,
    FieldSpec,
    default_params,
    read_bool,
)
from .form_values import LIST_SEPARATORS as _LIST_SEPARATORS  # noqa: F401  (its old name)
from .form_values import MAX_RECORDS as _MAX_RECORDS  # noqa: F401  (its old name)
from .form_values import parse_int_text as _parse_int_text
from .form_values import parse_list_int as _parse_list_int
from .form_values import row_count as _row_count

__all__ = [
    "bool_choice",
    "field_present",
    "is_nullable_bool",
    "merge_params",
    "parse_int_list",
    "parse_params",
    "parse_record",
    "parse_records",
    "parse_value",
]

#: A ``record_list`` field posts each record's fields as ``<field>.<i>.<sub>``,
#: with ``<field>.__rows`` saying how many records the form holds -- so an
#: empty list, and a record whose checkboxes are all clear, still parse -- and
#: ``<field>.__op`` naming the row button pressed: ``add``, or ``delete``,
#: ``up`` or ``down`` with ``:<i>`` (``partials/fields.html`` writes them).
_ROWS = "__rows"
_OP = "__op"

#: A ``record`` field posts its fields as ``<field>.<sub>``, with
#: ``<field>.__record`` saying the form holds it -- so a record whose
#: checkboxes are all clear still parses (``partials/fields.html``).
_RECORD = "__record"

#: What a nullable bool's three-way select posts for each choice: keep the
#: run's setting (``None``), on, off.
_KEEP = ""
_ON = "on"
_OFF = "off"


def is_nullable_bool(spec: FieldSpec) -> bool:
    """Whether *spec* is a bool whose unset value means "keep the run's".

    Such a field has three states, which a checkbox cannot show or post, so the
    inspector renders it as a select of keep / on / off instead.
    """
    return spec.kind == "bool" and spec.default is None and not spec.required


def bool_choice(value: Any) -> str:
    """Return the option of a nullable bool's select that *value* stands for.

    ``None`` and blank text are "keep the run's"; anything else is read as the
    compiler reads a bool (:func:`~autoware_carla_scenario.authoring.registry.read_bool`).
    A stored spelling that is neither true nor false shows as *Off*, as it
    always has; the validator reports it, so the author sees it is wrong.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return _KEEP
    return _ON if read_bool(value) else _OFF


def _parse_bool(raw: Any) -> bool:
    """Return the bool a posted *raw* spells, as the compiler reads one.

    Raises:
        ValueError: If *raw* spells neither true nor false.
    """
    flag = read_bool(raw)
    if flag is None:
        raise ValueError(f"must be true or false, got {raw!r}")
    return flag


def parse_int_list(raw: Any, *, reference: str | None = None) -> Any:
    """Return *raw* as a list of ints, or *reference* when *raw* is exactly it.

    An interpolation is kept only when the field takes one -- *reference*, the
    one the validator accepts there (``${map.no_3d_model_lanelet_ids}`` for an
    ``int_list_or_ref`` field) -- so a form is refused what the document would
    be refused for, beside the field, rather than stored and left to fail.

    Raises:
        ValueError: If an item is not a whole number, naming that item, or
            *raw* is an interpolation other than *reference*.
    """
    if isinstance(raw, (list, tuple)):
        return [_parse_list_int(str(v).strip()) for v in raw if str(v).strip()]
    text = str(raw or "").strip()
    if not text:
        return []
    if reference is not None and text == reference:
        return text
    if REFERENCE_PATTERN.fullmatch(text):
        if reference is not None:
            raise ValueError(f"must be whole numbers or {reference}, got {text!r}")
        raise ValueError(f"must be whole numbers, got {text!r}")
    return _parse_int_text(text)


#: The kinds a ``${...}`` expression may be posted for: the numbers, and the
#: trajectories whose text a vertex's number may be written in.
_EXPRESSION_KINDS = frozenset(
    {
        *INT_KINDS,
        "number",
        "trajectory",
        "relative_lane_trajectory",
        "route_trajectory",
        "text",
    }
)


def _holds_expression(text: str) -> bool:
    from ..authoring.parameters import has_expression  # noqa: PLC0415

    return has_expression(text)


def parse_value(spec: FieldSpec, raw: Any, *, present: bool) -> Any:
    """Return the value for one field, given what the form submitted.

    Args:
        spec: The field being parsed.
        raw: The submitted value (``None`` when the key was absent).
        present: Whether the key was present at all -- the only way to read an
            unchecked checkbox, which submits nothing.
    """
    if is_nullable_bool(spec):
        # A three-way select: blank keeps the run's setting.
        if not present or raw is None or (isinstance(raw, str) and not raw.strip()):
            return None
        return _parse_bool(raw)
    if spec.kind == "bool":
        # A checkbox: absent (or blank) is off, and a checked one posts "on".
        if not present or (isinstance(raw, str) and not raw.strip()):
            return False
        return _parse_bool("on" if raw is None else raw)

    text = raw if raw is not None else ""
    if isinstance(text, str):
        text = text.strip()

    if text == "":
        if spec.required or _blank_default(spec):
            # One spelling of "left blank" per field (#2816): a field whose
            # default is itself blank (``[]``, ``""``) stores that default, as
            # a new node is seeded with, so a form posted unchanged stores
            # what it was rendered from.  Copied, so no two nodes share a list,
            # and a tuple default stored as the list a draft holds.
            if isinstance(spec.default, (list, tuple)):
                return list(spec.default)
            return copy.deepcopy(spec.default)
        return None

    if (
        isinstance(text, str)
        and _holds_expression(text)
        and spec.kind in _EXPRESSION_KINDS
    ):
        # An expression over the document's parameters (``${...}``), kept as
        # written: it is a number only once a run's values are known, and
        # the validator evaluates it at every point of the grid.
        return text

    if spec.kind in INT_KINDS:
        return int(text)
    if spec.kind == "number":
        number = float(text)
        # "nan" and "inf" parse, but no field means them (the validator's
        # _coercible_float, and the service's _as_float, #934).
        if not math.isfinite(number):
            raise ValueError(f"must be a finite number, got {raw!r}")
        return number
    if spec.kind == "int_list_or_ref":
        return parse_int_list(text, reference=MAP_EXCLUSION_REF)
    if spec.kind in INT_LIST_KINDS:
        return parse_int_list(text)
    if spec.kind == "trajectory":
        return [list(row) for row in parse_vertices(text)]
    if spec.kind == "relative_lane_trajectory":
        return [list(row) for row in parse_relative_vertices(text)]
    if spec.kind == "route_trajectory":
        return parse_route_vertices(text)
    return text


def _blank_default(spec: FieldSpec) -> bool:
    """Whether *spec*'s default renders as a blank control (``[]``, ``""``)."""
    default = spec.default
    return isinstance(default, (list, tuple, str)) and len(default) == 0


def _settled(spec: FieldSpec, value: Any, *, present: bool) -> Any:
    """Return what *value* stored for *spec* means, as the compiler reads it.

    An absent key is the field's default (the compiler's
    ``params.get(name)``, coerced), and so is an optional field's ``None`` or
    blank text -- for a field whose default is ``None`` that is ``None``
    itself.  A required field's ``None`` is kept: the validator tells it from
    the default.
    """
    if not present:
        return spec.default
    blank = value is None or (isinstance(value, str) and not value.strip())
    if blank and not spec.required:
        return spec.default
    if spec.kind == "record_list" and isinstance(value, (list, tuple)):
        return [
            {
                sub.name: _settled(sub, row.get(sub.name), present=sub.name in row)
                for sub in spec.item_fields
            }
            if isinstance(row, Mapping)
            else row
            for row in value
        ]
    if isinstance(value, tuple):
        return list(value)
    return value


def merge_params(
    fields: "Sequence[FieldSpec]",
    params: dict[str, Any],
    parsed: Mapping[str, Any],
) -> None:
    """Store *parsed* -- a form's :func:`parse_params` -- into *params*.

    A field whose posted value means what the stored one does is left as
    stored: an absent key and its default, or an optional field's ``None``,
    ``""`` and ``[]`` where that is its default, are one value to the
    compiler.  So an inspector form posted unchanged leaves the node's params
    exactly as they were and the draft is not saved (#2759, #2816), whichever
    of those spellings a draft -- an older one, a starter, a hand-edited one
    -- holds.
    """
    by_name = {spec.name: spec for spec in fields}
    for name, value in parsed.items():
        spec = by_name.get(name)
        if spec is not None:
            stored = _settled(spec, params.get(name), present=name in params)
            if stored == _settled(spec, value, present=True):
                continue
        params[name] = value


def parse_params(
    fields: "Sequence[FieldSpec]", form: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the ``params`` mapping described by *fields* for this submission.

    Fields the form did not mention keep their default, so a partial form (an
    inspector section that only shows some controls) never silently blanks the
    rest.

    Raises:
        ValueError: If a numeric field was given something that is not a number.
            Callers surface this to the user rather than storing a broken value.
    """
    params: dict[str, Any] = {}
    for spec in fields:
        if not field_present(spec, form):
            params[spec.name] = spec.default
            continue
        if spec.kind == "record_list":
            params[spec.name] = parse_records(spec, form)
            continue
        if spec.kind == "record":
            params[spec.name] = parse_record(spec, form)
            continue
        present = spec.name in form
        try:
            params[spec.name] = parse_value(spec, form.get(spec.name), present=present)
        except ValueError as exc:
            raise ValueError(f"{spec.label}: {exc}") from exc
    return params


def field_present(spec: FieldSpec, form: Mapping[str, Any]) -> bool:
    """Whether *form* posts *spec*'s field at all.

    A checkbox always counts -- an unchecked one posts nothing, and absence is
    its value -- and a ``record_list`` counts when it posts its row count.  A
    nullable bool is a select, not a checkbox, so it counts only when posted:
    a form that leaves it out keeps the stored value rather than storing
    ``False``.
    """
    if is_nullable_bool(spec):
        return spec.name in form
    if spec.kind == "bool":
        return True
    if spec.kind == "record_list":
        return f"{spec.name}.{_ROWS}" in form
    if spec.kind == "record":
        return f"{spec.name}.{_RECORD}" in form
    return spec.name in form


def parse_record(spec: FieldSpec, form: Mapping[str, Any]) -> Any:
    """Return the one record a ``record`` field posts, or ``None`` when every
    one of its fields is left blank (an unset record).

    Raises:
        ValueError: If one of its fields cannot be parsed.
    """
    prefix = f"{spec.name}."
    posted: dict[str, Any] = {}
    for key, value in form.items():
        if key.startswith(prefix) and key[len(prefix) :] != _RECORD:
            posted[key[len(prefix) :]] = value
    if all(str(value).strip() == "" for value in posted.values()):
        return None
    try:
        return parse_params(spec.item_fields, posted)
    except ValueError as exc:
        raise ValueError(f"{spec.label}: {exc}") from exc


def parse_records(spec: FieldSpec, form: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the records a ``record_list`` field's rows post, with the row
    button pressed (if any) applied.

    Raises:
        ValueError: If a record's field cannot be parsed, or the row count or
            the button is malformed.
    """
    count = _row_count(str(form[f"{spec.name}.{_ROWS}"]))
    # Each row's fields, by row, in one pass over the form.
    posted: list[dict[str, Any]] = [{} for _ in range(count)]
    prefix = f"{spec.name}."
    for key, value in form.items():
        if not key.startswith(prefix):
            continue
        slot, _, sub = key[len(prefix) :].partition(".")
        if sub and slot.isascii() and slot.isdigit() and int(slot) < count:
            posted[int(slot)][sub] = value
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(posted):
        try:
            rows.append(parse_params(spec.item_fields, row))
        except ValueError as exc:
            raise ValueError(f"row {index + 1}: {exc}") from exc
    op = str(form.get(f"{spec.name}.{_OP}") or "")
    if op:
        _apply_row_op(spec, rows, op)
    return rows


def _apply_row_op(spec: FieldSpec, rows: list[dict[str, Any]], op: str) -> None:
    """Add a record of defaults, or delete or move the one *op* names."""
    if op == "add":
        rows.append(default_params(spec.item_fields))
        return
    verb, _, where = op.partition(":")
    index = int(where)
    if not 0 <= index < len(rows):
        raise ValueError(f"no row {index + 1}")
    if verb == "delete":
        del rows[index]
    elif verb in ("up", "down"):
        other = index - 1 if verb == "up" else index + 1
        if 0 <= other < len(rows):
            rows[index], rows[other] = rows[other], rows[index]
    else:
        raise ValueError(f"unknown row action {op!r}")
