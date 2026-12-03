"""The document's parameters and its sweep as the editor's inspector edits them.

Both are lists of records, edited as any ``record_list`` field is (``docs/
scenario_editor.md``, "A list of records"): a block of controls per record,
with buttons to add, remove and move one, rendered and parsed from the
:class:`~autoware_carla_scenario.authoring.registry.FieldSpec` here.  The
sweep's records are the editor's own shape of
:class:`~autoware_carla_scenario.authoring.models.DocumentSweep` --
``constraints`` as one row per parameter with its kind's fields beside it --
turned to and from the document by :func:`sweep_rows` and
:func:`sweep_from_rows`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

from ..authoring.registry import FieldSpec, SelectOption

if TYPE_CHECKING:
    from ..authoring.models import DocumentSweep, ScenarioDocument

__all__ = [
    "PARAMETERS_FIELD",
    "parameter_rows",
    "sweep_fields",
    "sweep_from_rows",
    "sweep_rows",
]

#: The Parameters table: one record per declared parameter.
PARAMETERS_FIELD = FieldSpec(
    name="parameters",
    label="Parameters",
    kind="record_list",
    default=(),
    item_fields=(
        FieldSpec("name", "Name", "text", "", help="lower_snake; ${name} reads it"),
        FieldSpec("default", "Default", "number", 0.0),
        FieldSpec("unit", "Unit", "text", "", required=False),
        FieldSpec("description", "Description", "text", "", required=False),
        FieldSpec("min", "Min", "number", None, required=False),
        FieldSpec("max", "Max", "number", None, required=False),
    ),
)

#: The kinds a sweep row takes a parameter's values by.
_KINDS = (
    SelectOption("values", "Values (each a case)"),
    SelectOption("uniform", "Uniform (drawn)"),
    SelectOption("normal", "Normal (drawn)"),
)


def _parameter_options(document: "ScenarioDocument") -> tuple[SelectOption, ...]:
    return tuple(SelectOption(p.name, p.name) for p in document.parameters)


def sweep_fields(document: "ScenarioDocument") -> dict[str, FieldSpec]:
    """The sweep's ``record_list`` fields, by form name, their parameter
    selects offering *document*'s parameters."""
    options = _parameter_options(document)
    return {
        "sweep_grid": FieldSpec(
            name="sweep_grid",
            label="Values",
            kind="record_list",
            default=(),
            item_fields=(
                FieldSpec("parameter", "Parameter", "select", None, options),
                FieldSpec("kind", "Kind", "select", "values", _KINDS),
                FieldSpec(
                    "values",
                    "Values",
                    "text",
                    "",
                    required=False,
                    help="comma-separated; each is a case (kind Values)",
                ),
                FieldSpec("low", "Low", "number", None, required=False),
                FieldSpec("high", "High", "number", None, required=False),
                FieldSpec("mean", "Mean", "number", None, required=False),
                FieldSpec("std", "Std", "number", None, required=False),
            ),
        ),
        "sweep_derived": FieldSpec(
            name="sweep_derived",
            label="Derived",
            kind="record_list",
            default=(),
            item_fields=(
                FieldSpec("parameter", "Parameter", "select", None, options),
                FieldSpec(
                    "expression",
                    "Expression",
                    "text",
                    "",
                    help="over other parameters: vut_speed_kmh / 2",
                ),
            ),
        ),
        "sweep_relations": FieldSpec(
            name="sweep_relations",
            label="Relations",
            kind="record_list",
            default=(),
            item_fields=(
                FieldSpec(
                    "condition",
                    "Condition",
                    "text",
                    "",
                    help="a case it does not hold for is dropped",
                ),
            ),
        ),
        "sweep_tags": FieldSpec(
            name="sweep_tags",
            label="Tags",
            kind="record_list",
            default=(),
            item_fields=(
                FieldSpec("tag", "Tag", "text", "", help="lowercase, digits, _"),
                FieldSpec(
                    "condition",
                    "Condition",
                    "text",
                    "",
                    help="a case carries the tag where it holds",
                ),
            ),
        ),
    }


def parameter_rows(document: "ScenarioDocument") -> list[dict[str, Any]]:
    """The Parameters table's records."""
    return [p.model_dump(mode="json") for p in document.parameters]


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def sweep_rows(document: "ScenarioDocument") -> dict[str, list[dict[str, Any]]]:
    """The sweep's records, by form name: the document's sweep as the
    inspector shows it."""
    sweep = document.sweep
    rows: dict[str, list[dict[str, Any]]] = {
        "sweep_grid": [],
        "sweep_derived": [],
        "sweep_relations": [],
        "sweep_tags": [],
    }
    if sweep is None:
        return rows
    for name, items in sweep.constraints.items():
        item = (
            dict(items[0]) if len(items) == 1 and isinstance(items[0], Mapping) else {}
        )
        kind = str(item.get("type") or "values")
        values = item.get("values")
        rows["sweep_grid"].append(
            {
                "parameter": name,
                "kind": kind,
                "values": ", ".join(_number_text(v) for v in values)
                if isinstance(values, list)
                and all(isinstance(v, (int, float)) for v in values)
                else ("" if values is None else str(values)),
                "low": item.get("low"),
                "high": item.get("high"),
                "mean": item.get("mean"),
                "std": item.get("std"),
            }
        )
    rows["sweep_derived"] = [
        {"parameter": name, "expression": text} for name, text in sweep.derived.items()
    ]
    rows["sweep_relations"] = [{"condition": text} for text in sweep.relations]
    rows["sweep_tags"] = [
        {"tag": tag, "condition": text} for tag, text in sweep.tags.items()
    ]
    return rows


def _values(text: Any, row: int) -> list[float]:
    """A row's comma-separated values as numbers.

    Raises:
        ValueError: Naming the row, for a value that is no finite number.
    """
    values: list[float] = []
    for cell in re.split(r"[\s,]+", str(text or "").strip()):
        if not cell:
            continue
        try:
            number = float(cell)
        except ValueError:
            raise ValueError(f"Values row {row}: {cell!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"Values row {row}: {cell!r} is not a finite number")
        values.append(number)
    return values


def _unique_key(
    seen: dict[str, int], key: str, row: int, table: str, noun: str
) -> None:
    """Record that row *row* of the *table* rows names *key*; refuse a
    second row naming it (a blank one too), which would replace the first
    in the sweep's mapping without a word (#2877)."""
    first = seen.get(key)
    if first is not None:
        named = f"the {noun} {key!r}" if key else f"no {noun}"
        hint = (
            f"name the {noun} of each row (a row added names none until then)"
            if not key
            else f"give each row its own {noun}"
        )
        raise ValueError(f"{table} rows {first} and {row} both name {named}: {hint}")
    seen[key] = row


def sweep_from_rows(
    rows: Mapping[str, list[dict[str, Any]]],
    samples: Optional[int],
    seed: Optional[int],
) -> Optional["DocumentSweep"]:
    """The document's sweep the inspector's records say, or ``None`` when
    they say nothing.

    A row naming no parameter or tag, or holding no expression, is kept as
    written: the validator names it, and the row's own button removes it.
    Two rows of a table naming the same parameter or tag (two naming none
    included) are refused: the sweep keeps one of each, and the second would
    replace the first without a word (#2877).

    Raises:
        ValueError: For a values cell that is no number, or two rows of a
            table naming the same parameter or tag.
    """
    from ..authoring.models import DocumentSweep  # noqa: PLC0415 -- pydantic

    constraints: dict[str, list[dict[str, Any]]] = {}
    grid_names: dict[str, int] = {}
    for index, row in enumerate(rows.get("sweep_grid", []), start=1):
        name = str(row.get("parameter") or "")
        _unique_key(grid_names, name, index, "Values", "parameter")
        kind = str(row.get("kind") or "values")
        item: dict[str, Any] = {"type": kind}
        if kind == "values":
            item["values"] = _values(row.get("values"), index)
        else:
            keys = (
                ("low", "high") if kind == "uniform" else ("mean", "std", "low", "high")
            )
            for key in keys:
                if row.get(key) is not None:
                    item[key] = row[key]
        constraints[name] = [item]
    derived: dict[str, str] = {}
    derived_names: dict[str, int] = {}
    for index, row in enumerate(rows.get("sweep_derived", []), start=1):
        name = str(row.get("parameter") or "")
        _unique_key(derived_names, name, index, "Derived", "parameter")
        derived[name] = str(row.get("expression") or "")
    relations = [
        str(row.get("condition") or "") for row in rows.get("sweep_relations", [])
    ]
    tags: dict[str, str] = {}
    tag_names: dict[str, int] = {}
    for index, row in enumerate(rows.get("sweep_tags", []), start=1):
        tag = str(row.get("tag") or "")
        _unique_key(tag_names, tag, index, "Tags", "tag")
        tags[tag] = str(row.get("condition") or "")
    sweep = DocumentSweep(
        constraints=constraints,
        derived=derived,
        relations=relations,
        tags=tags,
        samples=samples,
        seed=seed,
    )
    if sweep.empty and samples is None and seed is None:
        return None
    return sweep
