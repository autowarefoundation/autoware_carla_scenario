"""Sample cover items during a run and write what they hit (openodd's collector).

The scenario runner drives openodd's :class:`~openodd.CoverageCollector`:
``start`` when the clock starts, ``tick`` after every world tick, ``end`` when
the tick loop is over, each given the ``carla.World``.  :class:`CoverageCollector`
here is that collector with this framework's defaults: the CARLA backend
(:data:`~autoware_carla_scenario.odd.backend.CARLA_BACKEND`), which says where
the ego is, and the framework named in the file's ``generator``.

What a coverage file holds -- hits and exposure per bucket, the ODD's ticks,
cells and samples, and the ODD's archive beside it -- is openodd's; see its
:mod:`openodd.collector` and ``docs/coverage.md``.  This framework adds what
its scenario measures mean:

* the cover item of an ODD attribute mapped onto a measure whose definition is
  past its first version is named for that version
  (``odd.dynamic.vehicle_ahead_gap@v2``), so openodd's merge, which keys an
  item by its name, buckets, event and criteria -- not its text -- never adds
  hits of one definition to another's (docs/odd.md, "Measure versions").
  The attribute itself is named so (``dynamic.vehicle_ahead_gap@v2``)
  wherever the file names it beside its values: the item's ``attribute``,
  ``odd.cells``, ``odd.samples`` and the recorded ``case``.  openodd keys
  what it computes per cell or per attribute by those names -- cell
  flakiness and the ODD matrix by the cells' attributes, the case plot and
  the drift view by the case's and the samples' -- so the runs of two
  definitions are never pooled there either.  The ODD's definition
  (``structure``, ``modules``, ``unmeasured``) is left as the ODD wrote it:
  openodd reads none of it to join runs.  A file written before #2800
  named only the item; :func:`with_measure_versions` reads it as one
  written since;
  ``@v<n>``, not ``#<n>``: ``#<n>`` is openodd's own suffix for an item it
  meets defined differently, and its sampler pools those;
  :func:`current_measure_coverage` is the coverage a sampler reads instead;
* ``measures``: each measure the ODD maps, with its version, unit and text,
  and for the vehicle-ahead measures how many frames each definition read
  them (:func:`~autoware_carla_scenario.measures.vehicle_ahead_definitions`);
* ``rules.vehicles``, where the run's weather rules differ by vehicle
  (``environment.rules.vehicles``): each entry's pattern, the files its rules
  were read from with their sha256, and its grip's parts with their basis.
  openodd's ``rules.files`` and ``rules.parts`` are the default rules',
  which every vehicle no entry names follows (docs/odd.md, "Rules by
  vehicle").  A run whose rules do not differ by vehicle has no
  ``rules.vehicles``.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from collections.abc import Mapping
from importlib import metadata
from types import SimpleNamespace
from typing import Any, Optional

from openodd import Backend
from openodd.collector import COVERAGE_SCHEMA, CROSS_SEPARATOR, ODD_ARCHIVE_SUFFIX
from openodd.collector import CoverageCollector as _CoverageCollector

# Re-exported: these were defined here before coverage.item_names (#824).
from .item_names import VERSION_MARK as VERSION_MARK
from .item_names import _split_versioned, versioned_item_name

logger = logging.getLogger(__name__)

__all__ = [
    "COVERAGE_SCHEMA",
    "CROSS_SEPARATOR",
    "FRAMEWORK_DISTRIBUTION",
    "ODD_ARCHIVE_SUFFIX",
    "CoverageCollector",
    "current_measure_coverage",
    "prepare_measures",
    "with_measure_versions",
    "versioned_item_name",
]

#: This framework's distribution, named in a coverage file's ``generator``.
FRAMEWORK_DISTRIBUTION = "autoware-carla-scenario"


def _framework() -> dict[str, Optional[str]]:
    try:
        version: Optional[str] = metadata.version(FRAMEWORK_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        version = None
    return {"framework": f"{FRAMEWORK_DISTRIBUTION}=={version}" if version else None}


class _Renamed:
    """A merged entry read under another name."""

    def __init__(self, entry: Any, name: str) -> None:
        self.name = name
        self.buckets = list(entry.buckets)
        self.target = entry.target
        self.cover_by = getattr(entry, "cover_by", "hits")
        self._entry = entry

    def amount(self, bucket: str) -> float:
        return float(self._entry.amount(bucket))


def current_measure_coverage(coverage: Any, odd: Any) -> Any:
    """*coverage* (a merged report) as a sampler of *odd* should read it.

    The items of attributes mapped onto a measure past its first version
    (:func:`versioned_item_name`) are kept only as the measure's current
    version reads them, under the attribute's own item name, so a
    coverage-driven sweep aims at what the current definition has not
    covered -- never at hits of an older definition, nor both added up.
    Any other item is kept as it is.  Of the recorded cases (``cases``,
    which a flaky search observes), one that names such an attribute for the
    current version is read under the attribute's own name, as the search
    draws it; one that names it for any other version, or bare -- a run of
    version 1, its outcome staged and measured by the old definition -- is
    left out, so the search never fits one boundary to both definitions'
    outcomes.  Read the files with :func:`with_measure_versions` first (the
    framework's loaders do), or a version 2 file written before #2800, whose
    case names the attribute bare, reads as version 1.  *coverage* itself
    when nothing is versioned."""
    from ..measures import measure_version  # noqa: PLC0415

    if coverage is None or odd is None:
        return coverage
    current = {
        name: measure_version(key)
        for name, key in _measured_items(odd).items()
        if measure_version(key) > 1
    }
    if not current:
        return coverage
    attributes = {
        name: measure_version(key)
        for name, key in _measured_attributes(odd).items()
        if measure_version(key) > 1
    }
    entries: list[Any] = []
    for entry in coverage.entries:
        base, version, rest = _split_versioned(str(entry.name))
        if base not in current:
            entries.append(entry)
        elif version == current[base]:
            entries.append(_Renamed(entry, base + rest))
    cases = []
    for case in getattr(coverage, "cases", ()):
        read = _current_case(case, attributes)
        if read is not None:
            cases.append(read)
    return SimpleNamespace(entries=entries, cases=cases)


def _current_case(case: Any, current: Mapping[str, int]) -> Any:
    """A recorded case (openodd's ``CaseRun``) as a search of the current
    versions reads it: the attributes of *current* (attribute -> its
    measure's current version) named for that version read under their own
    names; ``None`` when it names one for another version or bare."""
    space = case.space or []
    names = [*case.values, *case.buckets, *(dim.get("name") for dim in space)]
    back: dict[str, str] = {}
    for name in names:
        base, version, rest = _split_versioned(str(name))
        if rest or base not in current:
            continue
        if version != current[base]:
            return None
        back[str(name)] = base
    if not back:
        return case
    return dataclasses.replace(
        case,
        values={back.get(k, k): v for k, v in case.values.items()},
        buckets={back.get(k, k): v for k, v in case.buckets.items()},
        space=None
        if case.space is None
        else [
            {**dim, "name": back.get(dim.get("name"), dim.get("name"))} for dim in space
        ],
    )


def prepare_measures(odd: Any, scenario: Any = None) -> None:
    """Build what the measures *odd* maps read before the run's first tick:
    the routing graph, for the vehicle-ahead measures
    (:func:`~autoware_carla_scenario.measures.prepare_vehicle_ahead`).

    Only for a key *scenario* reads with the built-in measure: one it replaced
    (``register_measure``) reads what its own reader reads, and the routing
    graph -- tens of seconds on a large map -- is then not built up front
    for nothing.  Without a *scenario*, every key *odd* maps counts."""
    from ..measures import (  # noqa: PLC0415
        BUILT_IN_MEASURES,
        VEHICLE_AHEAD_GAP_M,
        VEHICLE_AHEAD_RELATIVE_SPEED_KPH,
        prepare_vehicle_ahead,
    )

    keys = set(_measured_items(odd).values()) if odd is not None else set()
    keys &= {VEHICLE_AHEAD_GAP_M, VEHICLE_AHEAD_RELATIVE_SPEED_KPH}
    if scenario is not None:
        measures = scenario.measures
        keys = {key for key in keys if measures.get(key) is BUILT_IN_MEASURES[key]}
    if keys:
        prepare_vehicle_ahead()


def _measured_items(odd: Any) -> dict[str, str]:
    """ODD cover item -> the measure key its attribute reads."""
    from ..odd.scenario_measure import ScenarioMeasure  # noqa: PLC0415

    found: dict[str, str] = {}
    for attribute in getattr(odd, "attributes", ()):
        item = getattr(attribute, "item", None)
        probe = getattr(attribute, "probe", None)
        if item is not None and isinstance(probe, ScenarioMeasure):
            found[item.name] = probe.key
    return found


def _measured_attributes(odd: Any) -> dict[str, str]:
    """ODD attribute with a cover item -> the measure key it reads."""
    from ..odd.scenario_measure import ScenarioMeasure  # noqa: PLC0415

    return {
        attribute.name: attribute.probe.key
        for attribute in getattr(odd, "attributes", ())
        if getattr(attribute, "item", None) is not None
        and isinstance(getattr(attribute, "probe", None), ScenarioMeasure)
    }


def _versioned_attributes(doc: Mapping[str, Any]) -> dict[str, str]:
    """Attribute -> the name it is written under in *doc*: for each item
    named for a version past the first (``odd.X@v2``) whose ``attribute`` is
    ``X`` itself, ``X`` -> ``X@v2``; an item named otherwise renames
    nothing."""
    found: dict[str, str] = {}
    items = doc.get("items")
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict):
            continue
        name, attribute = item.get("name"), item.get("attribute")
        if not isinstance(name, str) or not isinstance(attribute, str):
            continue
        base, version, rest = _split_versioned(name)
        if version > 1 and not rest and base == f"odd.{attribute}":
            found[attribute] = versioned_item_name(attribute, version)
    return found


def with_measure_versions(doc: Any) -> Any:
    """A coverage document with every attribute of a versioned item named for
    its version, as :class:`CoverageCollector` writes it since #2800.

    A file written before named only the item (``odd.X@v2``) and left the
    attribute bare in the item's ``attribute``, ``odd.cells``,
    ``odd.samples`` and the ``case``; read through this, it joins the files
    written since, whose runs measured with the same definition.  A file of
    version 1 has no versioned item and stays apart.  *doc* itself when
    there is nothing to rename (any file written since, any unversioned one,
    anything not a coverage document); a renamed copy otherwise."""
    if not isinstance(doc, dict):
        return doc
    renamed = _versioned_attributes(doc)
    if not renamed:
        return doc
    out = copy.deepcopy(doc)
    _rename_attributes(out, renamed)
    return out


def _rename_attributes(doc: dict[str, Any], renamed: Mapping[str, str]) -> None:
    """Name the attributes of *renamed* (attribute -> its versioned name)
    so wherever *doc* names them beside what was measured or drawn: each
    item's ``attribute``, ``odd.cells``, ``odd.samples`` and the ``case``.
    In place; *doc* is left as it is when *renamed* is empty."""

    def name(value: Any) -> Any:
        return renamed.get(value, value) if isinstance(value, str) else value

    if not renamed:
        return
    items = doc.get("items")
    for item in items if isinstance(items, list) else ():
        if isinstance(item, dict) and "attribute" in item:
            item["attribute"] = name(item["attribute"])
    odd = doc.get("odd")
    if isinstance(odd, dict):
        cells = odd.get("cells")
        if isinstance(cells, dict) and isinstance(cells.get("attributes"), list):
            cells["attributes"] = [name(a) for a in cells["attributes"]]
        samples = odd.get("samples")
        columns = samples.get("attributes") if isinstance(samples, dict) else None
        for column in columns if isinstance(columns, list) else ():
            if isinstance(column, dict) and "name" in column:
                column["name"] = name(column["name"])
    case = doc.get("case")
    if isinstance(case, dict):
        for field in ("values", "buckets"):
            if isinstance(case.get(field), dict):
                case[field] = {name(k): v for k, v in case[field].items()}
        space = case.get("space")
        for dim in space if isinstance(space, list) else ():
            if isinstance(dim, dict) and "name" in dim:
                dim["name"] = name(dim["name"])


class CoverageCollector(_CoverageCollector):
    """openodd's collector, measuring with the CARLA backend by default, and
    writing what the scenario measures it reads mean (the module docstring)."""

    def __init__(
        self,
        items: list[Any],
        crosses: Optional[list[Any]] = None,
        odd: Any = None,
        *,
        backend: Optional[Backend] = None,
        generator: Optional[Mapping[str, Optional[str]]] = None,
        effect_measures: Optional[Mapping[str, str]] = None,
    ) -> None:
        """*effect_measures* maps an effect -- a quantity of the rules a case
        draws (``case.quantities``) -- to the scenario measure that reads it
        (:attr:`BaseScenario._effect_measures`): the run measures each over
        its first seconds, beside the ODD and counting toward no grade
        (openodd's ``effects``, written as ``effects.samples``), so the drift
        view can set what the run staged against what the case drew."""
        from ..odd.backend import CARLA_BACKEND  # noqa: PLC0415 - odd imports coverage
        from ..odd.scenario_measure import scenario_measure  # noqa: PLC0415

        super().__init__(
            items,
            crosses,
            odd,
            backend=backend or CARLA_BACKEND,
            generator=_framework() if generator is None else generator,
            effects={
                q: scenario_measure(k) for q, k in (effect_measures or {}).items()
            },
        )
        self._measured_items = _measured_items(odd) if odd is not None else {}
        self._definitions: dict[str, int] = {}

    def _rules(self) -> Optional[dict[str, Any]]:
        """openodd's record of the rules the backend followed, and, where the
        CARLA backend's rules differ by vehicle, each vehicle's: its pattern,
        files and grip parts, as ``rules.vehicles``
        (:func:`~autoware_carla_scenario.weather_rules.vehicle_rule_records`).
        A run whose rules do not differ by vehicle records openodd's alone."""
        from ..odd.backend import CARLA_BACKEND  # noqa: PLC0415 - odd imports coverage
        from ..weather_rules import vehicle_rule_records  # noqa: PLC0415

        rules = super()._rules()
        if rules is None or self._backend is not CARLA_BACKEND:
            return rules
        try:
            vehicles = vehicle_rule_records()
        except Exception:
            logger.warning(
                "coverage: could not record the rules by vehicle", exc_info=True
            )
            return rules
        if vehicles:
            rules["vehicles"] = vehicles
        return rules

    def end(self, context: Any, elapsed: float) -> None:
        """Sample the items on the end, and keep which definitions the
        vehicle-ahead measures read with (the runner forgets them as the run
        ends, before the file is written)."""
        from ..measures import vehicle_ahead_definitions  # noqa: PLC0415

        super().end(context, elapsed)
        self._definitions = vehicle_ahead_definitions()

    def to_dict(self, scenario: str) -> dict[str, Any]:
        """openodd's coverage document, with measure items and attributes
        versioned and the measures the ODD reads described."""
        from ..measures import (  # noqa: PLC0415
            BUILT_IN_MEASURES,
            VEHICLE_AHEAD_GAP_M,
            VEHICLE_AHEAD_RELATIVE_SPEED_KPH,
            measure_version,
            vehicle_ahead_definitions,
        )

        doc = super().to_dict(scenario)
        renamed = {
            name: versioned_item_name(name, measure_version(key))
            for name, key in self._measured_items.items()
        }
        for item in doc.get("items") or ():
            if item.get("name") in renamed:
                item["name"] = renamed[item["name"]]
        for cross in doc.get("crosses") or ():
            if isinstance(cross.get("items"), list):
                cross["items"] = [renamed.get(n, n) for n in cross["items"]]
        _rename_attributes(doc, _versioned_attributes(doc))
        definitions = self._definitions or vehicle_ahead_definitions()
        measures: dict[str, Any] = {}
        for key in sorted(set(self._measured_items.values())):
            entry: dict[str, Any] = {"version": measure_version(key)}
            if key in BUILT_IN_MEASURES:
                entry["unit"] = BUILT_IN_MEASURES[key].unit
                entry["text"] = BUILT_IN_MEASURES[key].text
            if key in (VEHICLE_AHEAD_GAP_M, VEHICLE_AHEAD_RELATIVE_SPEED_KPH):
                entry["definitions"] = dict(definitions)
            measures[key] = entry
        if measures:
            doc["measures"] = measures
        return doc
