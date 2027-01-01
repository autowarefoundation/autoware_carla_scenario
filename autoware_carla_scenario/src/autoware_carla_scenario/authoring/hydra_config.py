"""Render a :class:`ScenarioDocument` as the framework's Hydra scenario config.

An authored scenario is configured exactly like a hand-written one: a
``# @package _global_`` YAML that sets the ``scenario`` group, the ``ego`` group
and -- when an entity spawns by constraint search -- the ``sweep`` section the
existing :class:`~autoware_carla_scenario.sweeper.LaneletConstraintSweeper`
already understands.  Nothing here is editor-specific; the file this module
produces is one a human could have written.

The document decides
--------------------
A run of an exported package builds its scenario from the document as it is
when the run starts -- the one it ships, edited or not, or the one
``<PKG>_DOCUMENT_PATH`` points at -- so no value of the scenario is copied into
the config.  A key the config declares only so that it can be overridden is
``null``, which :class:`~autoware_carla_scenario.declarative.DeclarativeScenario`
reads as "the document's"; a key the runner reads before the scenario is built
(the ego's) names the document's value with ``${scenario_document:'<id>',...}``
(:func:`document_ref`,
:data:`~autoware_carla_scenario.registry.SCENARIO_DOCUMENT_RESOLVER`).
Either way a ``key=value`` override -- the command line's, the sweeper's,
an expansion's -- replaces it and wins.

What the sweeper and ``scenario-expand`` read is the config, though, never the
document, so that much is copied as it is at export time
(:func:`build_scenario_config`): the searches (``sweep.constraints``,
``sweep.bindings``, ``sweep.route`` with the map's exclusion list as its
``sweep.exclude``, :data:`ROUTE_EXCLUDED_KEYS`), which override keys are declared
(``scenario.spawn_overrides``, ``scenario.param_overrides``,
``scenario.route``), and a non-empty exclusion list written in place of
:data:`MAP_EXCLUSION_REF` (or, on the document's own map, its map group,
:func:`build_map_group_config`).  A package whose document changes any of
these has to be re-exported: until then a plain run follows the new document
while a sweep still enumerates the old search's matches and overrides the
document with them.

Spawn keys
----------
The ego's spawn reaches the runner through the framework's own
``ego.spawn_lanelet_id`` / ``ego.spawn_s`` keys, which is what the sweeper
overrides today, with its lateral offset and heading as ``ego.spawn_t`` /
``ego.spawn_heading``.  Other entities get a declared ``scenario.spawn_overrides``
sub-tree, all ``null``, so that they are addressable by the same plain
``key=value`` override mechanism -- the keys are written into the generated
YAML precisely so that Hydra's struct mode accepts them.  So does
``scenario.timeout_seconds``, ``null`` too.

Ego keys
--------
The ego's goal travels the same way as its spawn, as ``ego.goal_lanelet_id`` /
``ego.goal_s``, and which stack drives it as ``ego.entity``.  Those are the keys
the runner turns into the ego's configuration, so a document that sends the ego
somewhere has to write them rather than hand the goal over some editor-only
channel.  They read the document (:func:`document_ref`), and an ego with no
goal reads as the ``ego`` group's own ``null``: an ego the TrafficManager drives
may have no destination, and a document being edited into shape should not
send it to a lanelet nobody chose.

Route keys
----------
A logical scenario -- one with a route search (:attr:`ScenarioDocument.route`)
-- renders its search as ``sweep.route`` and declares the ``scenario.route``
keys a concrete match is carried in (:data:`ROUTE_CONFIG_DEFAULTS`).
``scenario-expand`` (and the sweeper) find the matches and write those keys,
and the ego's spawn and goal, per match; a run that was not expanded leaves
them empty and the scenario searches the map it runs on itself.

Parameters and their sweep
--------------------------
A document with ``parameters`` declares each as ``scenario.params.<name>:
null`` -- "the document's default" -- so that a run (``scenario.params.vut_speed_kmh=30``)
and every case of a sweep can set it, and ``scenario.case_tags: []``, the
tags an expanded case carries.  The ego's initial speed, which may be an
expression over them, reads them too (:func:`document_ref` with
``${scenario.params}``).  The document's ``sweep`` is rendered into the
config's (:func:`document_sweep_dict`), each parameter name spelled as its key,
``scenario.params.<name>``, with the parameters' defaults as
``sweep.defaults``: what the sweeper and ``scenario-expand`` read, copied at
export time like the searches.  A route search written with expressions keeps
them in ``sweep.route`` as written, escaped (``\\${...}``) so Hydra leaves
them; the expansion evaluates them per case, at ``sweep.defaults`` -- written
beside the route search for a document with no sweep too (#4459) -- where the
case sets no value.

Map group
---------
The framework's ``config.yaml`` composes the ``scenario`` group *before* the
``map`` group, so whatever map group a run selects overrides the ``map`` keys a
scenario config writes -- and a scenario config cannot select another one
(Hydra refuses ``override /map`` from a group composed before ``map``).  That
is harmless for a document on a built-in group, which names the group's own
map -- so long as the files it names are the group's: a ``lanelet2_path`` or
``xodr_path`` the group sets differently would be dropped without a word, and
the validator refuses it (:func:`unused_map_paths`, #4335).  A document
that names its map by ``source`` or ``directory`` describes a map no built-in
group does, so an export ships it as a map group of its own
(:func:`build_map_group_config`, ``conf/map/<own_map_group>.yaml``) that sets
every ``map`` key, and the package is run with ``map=<own_map_group>``
(:func:`run_map_group`).  A run that composes another map group anyway --
the default one, when ``map=<own_map_group>`` is left out -- is refused before
anything starts (:func:`own_map_mismatch`, :func:`scenario_map_refusal`), on
every path that composes it: a run, a batch, a sweep, ``scenario-expand`` and
``scenario-odd route``.  So is a built-in
scenario's config written for one map's lanelet ids, which says so with
``scenario.required_map`` (:func:`required_map_refusal`), on any other map.

Excluded lanelets
-----------------
``in_set`` constraints name the map's exclusion list by reference,
``${map.no_3d_model_lanelet_ids}``, and the document's own list
(:attr:`MapRef.no_3d_model_lanelet_ids <.models.MapRef>`, the editor's
"Excluded lanelet IDs") decides what that reference means: a non-empty list
replaces the map group's, an empty one inherits it
(:func:`effective_no_3d_model_lanelet_ids`, which the editor's preview reads
too).  On a built-in group the ``map`` keys a scenario config writes lose to
the group, so a non-empty list cannot reach the run as ``map.*``: the export
writes it in place of every reference instead (:func:`build_scenario_config`),
exactly as a hand-written scenario writes ``values: [3, 4, 41]``.  An empty
list leaves the reference for Hydra to resolve against the group.  A document
on its own map group writes its list (empty or not) into that group, and its
references stay as they are.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml

from .models import Entity, LaneletSlot, ScenarioDocument
from .parameters import PARAMS_KEY
from .persistence import dump_yaml

_logger = logging.getLogger(__name__)

__all__ = [
    "MAP_EXCLUSION_REF",
    "PACKAGE_GLOBAL_HEADER",
    "ROUTE_CONFIG_DEFAULTS",
    "ROUTE_EXCLUDED_KEYS",
    "build_map_group_config",
    "build_scenario_config",
    "document_ref",
    "dump_map_group_config",
    "effective_no_3d_model_lanelet_ids",
    "map_group_no_3d_model_lanelet_ids",
    "map_group_shipped",
    "map_groups_named",
    "document_sweep_dict",
    "dump_scenario_config",
    "own_map_group",
    "own_map_mismatch",
    "param_override_key",
    "required_map_refusal",
    "run_map_group",
    "scenario_map_refusal",
    "slot_lanelet_key",
    "spawn_lanelet_key",
    "spawn_s_binding",
    "spawn_s_key",
    "swept_entity",
    "swept_slot",
    "unused_map_paths",
]

#: Hydra needs this on the first line for a config that writes into the root.
PACKAGE_GLOBAL_HEADER = "# @package _global_"

#: Value accepted by ``in_set`` in place of a literal list: the map's exclusion
#: list, resolved from the composed ``map`` config as the sweep YAML does (see
#: "Excluded lanelets" above for what an export writes instead).
MAP_EXCLUSION_REF = "${map.no_3d_model_lanelet_ids}"

#: The keys of a route case an export excludes the map's lanelets from
#: (``sweep.exclude``): the ego's spawn and goal, and every lanelet of the
#: route it drives.  A route search has no constraint to name the map's
#: exclusion list in, so without these it spawns and drives on lanelets
#: CARLA does not draw (#2454).  A run that is not expanded reads the same
#: list from ``scenario.route_exclude``, which the export also writes, and
#: excludes it from the same keys (#3835).
ROUTE_EXCLUDED_KEYS = (
    "ego.spawn_lanelet_id",
    "ego.goal_lanelet_id",
    "scenario.route.lanelet_ids",
)

#: The framework's own Hydra config directory, whose ``map`` groups are the
#: built-in ones.  It is the primary config directory of every run, so a group
#: found here wins over one of the same name a scenario package registers.
_FRAMEWORK_CONF_DIR = Path(__file__).resolve().parent.parent / "examples" / "conf"

#: The ``scenario.route`` keys a route match is carried in, empty: declared so
#: Hydra's struct mode accepts the overrides an expansion writes (see
#: :meth:`autoware_carla_scenario.route.model.RouteMatch.to_config`).
ROUTE_CONFIG_DEFAULTS: dict[str, Any] = {
    "index": 0,
    "lanelet_ids": [],
    "start_s": 0.0,
    "end_s": 0.0,
    "segment_kinds": [],
    "segment_ends": [],
    "segment_lanelet_counts": [],
    "junction_turns": [],
    # How many cases the expansion found on the run's map (docs/gate.md).
    "case_count": 0,
    # The parameters the expansion drew for the case, which its gate case
    # does not key by (docs/gate.md); written with ``++`` so that a package
    # exported before it was declared takes it too.
    "drawn_params": [],
}


def spawn_lanelet_key(entity: Entity) -> str:
    """Return the Hydra key holding *entity*'s spawn lanelet ID."""
    if entity.kind == "ego":
        return "ego.spawn_lanelet_id"
    return f"scenario.spawn_overrides.{entity.id}.lanelet_id"


def spawn_s_key(entity: Entity) -> str:
    """Return the Hydra key holding *entity*'s longitudinal spawn offset."""
    if entity.kind == "ego":
        return "ego.spawn_s"
    return f"scenario.spawn_overrides.{entity.id}.s"


def param_override_key(node_id: str, field: str) -> str:
    """Return the Hydra key holding one searched action/condition parameter.

    Declared as its own sub-tree for the same reason spawns are: the sweeper
    drives a run with plain ``key=value`` overrides, so a lanelet it chooses has
    to be *addressable*, and Hydra's struct mode only accepts a key the exported
    YAML already declares.
    """
    return f"scenario.param_overrides.{node_id}.{field}"


def slot_lanelet_key(document: ScenarioDocument, slot: LaneletSlot) -> str | None:
    """Return the Hydra key holding *slot*'s lanelet id, or ``None``.

    ``None`` means the slot has no override channel and so cannot be swept: the
    goal of a vehicle that is not the ego, which the export does not render at
    all and :mod:`.validator` reports separately.
    """
    entity = document.entity(slot.owner_id)
    if slot.field == "spawn" and entity is not None:
        return spawn_lanelet_key(entity)
    if slot.field == "goal":
        return (
            "ego.goal_lanelet_id"
            if entity is not None and entity.kind == "ego"
            else None
        )
    return param_override_key(slot.owner_id, slot.field)


def swept_slot(document: ScenarioDocument) -> LaneletSlot | None:
    """Return the lanelet slot the sweep drives, if any.

    The lanelet-constraint sweeper enumerates a single target key per run, so
    at most one lanelet in a scenario can be searched for; the first searched
    slot in document order wins and :mod:`.validator` flags the rest.
    """
    for slot in document.searched_lanelet_slots():
        if slot_lanelet_key(document, slot) is not None:
            return slot
    return None


def spawn_s_binding(
    document: ScenarioDocument, slot: LaneletSlot
) -> tuple[str, dict[str, Any]] | None:
    """Return the binding that derives the swept *slot*'s spawn offset, if any.

    The offset binding belongs to the spawn whose lanelet is being enumerated:
    it derives "15 m before *this* lanelet's stop line", so it says nothing
    when the sweep is driving some other slot.  The answer is the ``s`` key it
    writes and the binding as ``sweep.bindings`` carries it, or ``None`` when
    *slot* is not a spawn or its ``s`` is not derived.  One rule for the sweep
    the export writes and for the editor's map, which draws one of its runs.
    """
    target = document.entity(slot.owner_id) if slot.field == "spawn" else None
    if (
        target is None
        or target.spawn.s.mode != "derived"
        or target.spawn.s.binding is None
    ):
        return None
    return spawn_s_key(target), target.spawn.s.binding.to_sweep_dict()


def swept_entity(document: ScenarioDocument) -> Entity | None:
    """Return the entity whose *spawn* drives the sweep, if any.

    A narrower question than :func:`swept_slot` since a search may now name a
    goal or a condition's lanelet instead, and the answer is ``None`` when it
    does: no entity's spawn is being enumerated then.
    """
    slot = swept_slot(document)
    if slot is None or slot.field != "spawn":
        return None
    return document.entity(slot.owner_id)


def document_ref(
    document: ScenarioDocument, path: str, *, with_params: bool = False
) -> str:
    """Return the interpolation that reads *path* of *document* at run time.

    ``${scenario_document:'<id>',<path>}``, resolved against the document the
    package registered under the scenario's id
    (:data:`~autoware_carla_scenario.registry.SCENARIO_DOCUMENT_RESOLVER`):
    the document as it is when the key is read, not as it was exported.

    The id is quoted: OmegaConf's grammar reads an unquoted ``true``,
    ``false``, ``null``, ``nan`` or ``inf`` as a boolean, ``None`` or a float,
    and the resolver would look up a scenario of that name.  The model's
    pattern (``^[a-z][a-z0-9_]*$``) leaves no quote or backslash to escape.
    An export from before the quote (``${scenario_document:<id>,<path>}``)
    still resolves for any other id.

    *with_params* passes the run's ``scenario.params`` as the third
    argument, ``${scenario.params}``: a value written as an expression over
    the document's parameters is then its number at the run's values.
    """
    from ..registry import SCENARIO_DOCUMENT_RESOLVER  # noqa: PLC0415

    params = f",${{{PARAMS_KEY}}}" if with_params else ""
    return f"${{{SCENARIO_DOCUMENT_RESOLVER}:'{document.id}',{path}{params}}}"


#: The ``ego`` keys an export writes, and the attribute of the document each
#: reads (:func:`document_ref`).  Those that may hold an expression over the
#: document's parameters are :data:`_EGO_EXPRESSION_KEYS`.
_EGO_DOCUMENT_KEYS: dict[str, str] = {
    "vehicle_type": "ego.vehicle_type",
    "initial_speed_kmh": "ego.initial_speed_kmh",
    "spawn_lanelet_id": "ego.spawn.lanelet_id",
    "spawn_s": "ego.spawn.s.value",
    # Across the lane and turned against it, as an NPC's spawn is: the
    # runner builds the ego's pose from these keys alone.
    "spawn_t": "ego.spawn.t",
    "spawn_heading": "ego.spawn.heading",
    "entity": "ego.driven_by",
    # ``null`` (the ego group's own) for an ego with no goal.
    "goal_lanelet_id": "ego.goal.lanelet_id",
    "goal_s": "ego.goal.s",
}


#: The ``ego`` keys whose document value may be an expression.
_EGO_EXPRESSION_KEYS = frozenset({"initial_speed_kmh", "spawn_s"})


def _param_key(name: str) -> str:
    """The config key of the document parameter *name*."""
    return f"{PARAMS_KEY}.{name}"


def document_sweep_dict(document: ScenarioDocument) -> dict[str, Any]:
    """The document's ``sweep`` as the config's ``sweep`` holds it.

    Every parameter name -- a constraint's key, a derived key, a name in a
    derived term, a relation or a tag's condition -- spelled as its config
    key, ``scenario.params.<name>``, and the parameters' defaults as
    ``sweep.defaults``, for those to read where a case sets no value (its
    config key is ``null``).  Empty for a document with no sweep.
    """
    from ..sweeper.relations import rename_keys  # noqa: PLC0415

    sweep = document.sweep
    if sweep is None or sweep.empty:
        return {}
    names = {p.name: _param_key(p.name) for p in document.parameters}

    def key(name: str) -> str:
        return names.get(name, name)

    out: dict[str, Any] = {}
    if sweep.constraints:
        out["constraints"] = {
            key(name): [dict(item) for item in items]
            for name, items in sweep.constraints.items()
        }
    if sweep.derived:
        out["derived"] = {
            key(name): rename_keys(text, names) for name, text in sweep.derived.items()
        }
    if sweep.relations:
        out["relations"] = [rename_keys(text, names) for text in sweep.relations]
    if sweep.tags:
        out["tags"] = {
            tag: rename_keys(text, names) for tag, text in sweep.tags.items()
        }
    if sweep.samples is not None:
        out["samples"] = sweep.samples
    if sweep.seed is not None:
        out["seed"] = sweep.seed
    out["defaults"] = _sweep_defaults(document)
    return out


def _sweep_defaults(document: ScenarioDocument) -> dict[str, Any]:
    """The parameters' defaults as ``sweep.defaults`` holds them, each under
    its config key: what a case that sets no value reads (#4459).

    When a relation reads ``scenario.timeout_seconds``, with the document's
    own ``timeout_seconds`` (a number) under that key: the run's timeout
    where the case sets none (a route search's ``timeout`` sets it per
    match), so a case whose road user takes longer to clear than the run
    may last is no case."""
    from ..sweeper.expand import TIMEOUT_KEY  # noqa: PLC0415

    defaults: dict[str, Any] = {
        _param_key(p.name): p.default for p in document.parameters
    }
    timeout = document.timeout_seconds
    reads = document.sweep is not None and any(
        TIMEOUT_KEY in text for text in document.sweep.relations
    )
    if reads and isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        defaults[TIMEOUT_KEY] = timeout
    return defaults


def _escaped(tree: Any) -> Any:
    """*tree* with every ``${`` escaped (``\\${``), so OmegaConf leaves a
    route search's expressions as written: the expansion evaluates them per
    case (:mod:`autoware_carla_scenario.sweeper.expand`), and they name the
    document's parameters, not config keys."""
    if isinstance(tree, dict):
        return {key: _escaped(value) for key, value in tree.items()}
    if isinstance(tree, list):
        return [_escaped(value) for value in tree]
    if isinstance(tree, str) and "${" in tree:
        return tree.replace("${", "\\${")
    return tree


def _merge_sweeps(base: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
    """*base* (a route search's or a lanelet search's sweep) with the
    document's grid (:func:`document_sweep_dict`) added: its constraints
    beside the lanelet constraint, its other sections as they are."""
    merged = dict(base)
    for section, value in grid.items():
        if section == "constraints":
            merged["constraints"] = {**merged.get("constraints", {}), **value}
        else:
            merged[section] = value
    return merged


def _entity_spawn_overrides(document: ScenarioDocument) -> dict[str, Any]:
    """Return the declared ``scenario.spawn_overrides`` tree for non-ego entities.

    Every value is ``null``, "the document's": the keys are declared only so
    that an override (the sweeper's) can set them.
    """
    return {
        entity.id: {"lanelet_id": None, "s": None}
        for entity in document.entities
        if entity.kind != "ego"
    }


def _param_override_defaults(document: ScenarioDocument) -> dict[str, Any]:
    """Return the declared ``scenario.param_overrides`` tree, node by node.

    Only searched and derived parameters are declared.  A pinned lanelet already reaches the
    runtime in the document itself, and declaring a key for every lanelet a
    primitive can name would fill the config with addresses nothing writes to.
    Each is ``null``, "the document's", as a spawn override is.
    """
    tree: dict[str, Any] = {}
    for slot in document.lanelet_slots():
        if slot.field in ("spawn", "goal") or not (slot.searching or slot.deriving):
            continue
        tree.setdefault(slot.owner_id, {})[slot.field] = None
    return tree


def _map_overrides(document: ScenarioDocument) -> dict[str, Any]:
    """Return the ``map`` keys the document actually pins.

    Only non-empty values are emitted so that everything else still falls
    through to whichever built-in ``map`` group the run selects.

    ``no_3d_model_lanelet_ids`` is written only for a document that names its
    own map by ``source`` or ``directory``, and then even when it is empty: a
    built-in group describes a *different* map, and inheriting that map's
    exclusion list would hand this scenario a set of lanelet ids that mean
    nothing on the map it actually runs on.  The ``map`` group is composed
    after the scenario, though, so these keys alone do not keep a built-in
    group's paths, name and list out of the run: that is what the document's
    own map group (:func:`build_map_group_config`) is for.  On a built-in group
    the key would lose to the group's own list whatever it said, so a
    non-empty list reaches the run through the constraints that reference it
    instead (:func:`_pinned_exclusions`).
    """
    map_ref = document.map
    overrides: dict[str, Any] = {}
    if map_ref.name:
        overrides["name"] = map_ref.name
    if map_ref.source:
        overrides["source"] = map_ref.source
    if map_ref.directory:
        overrides["directory"] = map_ref.directory
    if map_ref.xodr_path:
        overrides["xodr_path"] = map_ref.xodr_path
    if map_ref.lanelet2_path:
        overrides["lanelet2_path"] = map_ref.lanelet2_path
    if map_ref.source or map_ref.directory:
        overrides["no_3d_model_lanelet_ids"] = list(map_ref.no_3d_model_lanelet_ids)
    return overrides


def _map_group_file(name: str) -> Path | None:
    """Return the ``map/<name>.yaml`` a run would compose, or ``None``.

    The framework's config directory is searched first, then every scenario
    package's, which are loaded only when the framework has no such group:
    a built-in group needs no plugin import.
    """
    path = _FRAMEWORK_CONF_DIR / "map" / f"{name}.yaml"
    if path.is_file():
        return path

    from ..registry import get_conf_dirs, load_scenario_plugins  # noqa: PLC0415

    load_scenario_plugins()
    for conf_dir in get_conf_dirs():
        path = Path(conf_dir) / "map" / f"{name}.yaml"
        if path.is_file():
            return path
    return None


def map_group_shipped(name: str) -> bool:
    """Whether the framework or an installed scenario package ships the
    ``map`` group *name*: one a run can compose."""
    name = (name or "").strip()
    return bool(name) and _map_group_file(name) is not None


def map_group_no_3d_model_lanelet_ids(group: str) -> list[int] | None:
    """Return the ``no_3d_model_lanelet_ids`` the ``map`` group *group* sets.

    Read from ``map/<group>.yaml`` in the framework's config directory, else in
    the first scenario package's that ships one
    (:func:`~autoware_carla_scenario.registry.get_conf_dirs`), the order a run
    searches them in.  Nothing is composed: the list is read as written,
    under the file's ``map:`` section when it has one.

    A group the framework does not ship loads the scenario packages first
    (:func:`~autoware_carla_scenario.registry.load_scenario_plugins`, once
    per process): a process that never did -- the scenario editor -- would
    otherwise not see the package's conf dir, and its map preview would match
    lanelets a run of the package excludes (#2035).

    Returns:
        The ids, or ``None`` when no such group is found or it sets no literal
        list (an interpolation, say) -- nothing this side of Hydra can resolve.
    """
    name = (group or "").strip()
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    path = _map_group_file(name)
    if path is None:
        return None
    section = _map_group_section(path)
    if section is None:
        return None
    ids = section.get("no_3d_model_lanelet_ids")
    if ids is None:
        return []
    if not isinstance(ids, list):
        return None
    try:
        return [int(value) for value in ids]
    except (TypeError, ValueError):
        return None


def effective_no_3d_model_lanelet_ids(document: ScenarioDocument) -> list[int]:
    """Return the list ``${map.no_3d_model_lanelet_ids}`` means for a run of
    *document*.

    The document's own list when it is not empty, or when the document ships
    its own map group (:func:`own_map_group`), which carries the list as it
    is; otherwise the built-in group's (:func:`map_group_no_3d_model_lanelet_ids`),
    empty when that cannot be read.  The editor's preview evaluates
    constraints with this, so a search matches there what a run of the export
    enumerates.
    """
    ids = list(document.map.no_3d_model_lanelet_ids)
    if ids or own_map_group(document) is not None:
        return ids
    return map_group_no_3d_model_lanelet_ids(document.map.group) or []


def _pinned_exclusions(document: ScenarioDocument) -> list[int] | None:
    """Return the literal list an export writes for ``${map.no_3d_model_lanelet_ids}``.

    ``None`` leaves the reference for Hydra: when the document's list is empty
    (the built-in group's is inherited), and when the document ships its own
    map group, whose list is the document's.  A non-empty list on a built-in
    group cannot reach the run as ``map.no_3d_model_lanelet_ids`` -- the group
    is composed after the scenario and its own list wins -- so it is written
    into the constraints themselves.
    """
    if own_map_group(document) is not None:
        return None
    ids = list(document.map.no_3d_model_lanelet_ids)
    return ids or None


def _substitute_exclusions(tree: Any, ids: list[int]) -> Any:
    """Return *tree* with every ``${map.no_3d_model_lanelet_ids}`` set to *ids*."""
    if isinstance(tree, dict):
        return {key: _substitute_exclusions(value, ids) for key, value in tree.items()}
    if isinstance(tree, list):
        return [_substitute_exclusions(value, ids) for value in tree]
    if isinstance(tree, str) and tree.strip() == MAP_EXCLUSION_REF:
        return list(ids)
    return tree


def own_map_group(document: ScenarioDocument) -> str | None:
    """Return the name of the map group an export of *document* ships, if any.

    Only a document that names its map by ``source`` or ``directory`` gets one
    (see the module docstring); one on a built-in group runs on that group and
    ships none.  The name is derived from the document's id -- by convention
    unique among installed scenario packages, though nothing enforces it: two
    packages shipping the same id collide on their ``conf/scenario`` files and
    on this group alike -- and its ``_map`` suffix keeps it apart from the
    built-in groups, named after the map they describe: a scenario called
    ``town10hd_opt`` must not shadow that group.
    """
    map_ref = document.map
    if not (map_ref.source or map_ref.directory):
        return None
    return f"{document.id}_map"


def run_map_group(document: ScenarioDocument) -> str:
    """Return the ``map=<group>`` a run of *document* selects."""
    return own_map_group(document) or document.map.group


def _map_value(map_config: Any, key: str) -> str | None:
    """``map.<key>`` of a composed ``map`` node (or a dict), stripped; ``None``
    when unset or empty -- as :func:`~...maps.config.resolve_map_paths` reads it."""
    if map_config is None:
        return None
    try:
        value = map_config.get(key)
    except AttributeError:
        return None
    if value is None:
        return None
    return str(value).strip() or None


def own_map_mismatch(document: ScenarioDocument, map_config: Any) -> str | None:
    """Say how the run's composed *map_config* is not *document*'s own map.

    ``None`` when it is, and for a document on a built-in group, which has no
    own map group (:func:`own_map_group`): the group it names is the map.

    The document's map group is composed after the scenario, so a run that
    leaves ``map=<own_map_group>`` out composes the default group instead, and
    that group's keys win over the ones the scenario's config writes.  Two
    things identify the map a run is on, and both are compared with the
    document:

    * ``map.name``, the CARLA world.  Every map group sets it, so a group
      describing another map -- the default one -- always differs here.
    * Where the map comes from: ``map.directory``, which wins over
      ``map.source`` (:func:`~...maps.config.resolve_map_paths`), else
      ``map.source``.  A directory the document does not name is accepted: no
      built-in group sets one, so it is the run's own local copy of the map
      (``map.directory=...``, as ``resolve_map_paths`` documents).  A source
      that is not the document's is another map, or another revision of it,
      whose lanelet ids are not the ones the document names; two spellings
      of one source are the same (:func:`_same_source`).

    ``map.lanelet2_path`` and ``map.xodr_path`` are not compared: an explicit
    file wins over the source by design, which is how a run points at a local
    or patched copy of the same map (``map.xodr_path=/tmp/patched.xodr``),
    and a group that sets them for another map sets that map's name as well.

    Returns:
        What differs, naming the keys, or ``None``.
    """
    if own_map_group(document) is None:
        return None
    map_ref = document.map
    want_name = (map_ref.name or "").strip() or None
    name = _map_value(map_config, "name")
    if want_name is not None and name != want_name:
        return f"map.name is {name!r}, not the document's {want_name!r}"
    want_directory = (map_ref.directory or "").strip() or None
    want_source = (map_ref.source or "").strip() or None
    directory = _map_value(map_config, "directory")
    source = _map_value(map_config, "source")
    if directory is not None:
        # The document's own, or the run's local copy of its map.
        return None
    if want_directory is not None:
        return (
            f"map.directory is unset (map.source {_shown(source)!r}), not the "
            f"document's {want_directory!r}"
        )
    if not _same_source(source, want_source):
        return (
            f"map.source is {_shown(source)!r}, not the document's "
            f"{_shown(want_source)!r}"
        )
    return None


def _shown(source: str | None) -> str | None:
    """*source* as a message shows it: any credentials in it redacted."""
    if source is None:
        return None
    from ..maps.source import redacted_url  # noqa: PLC0415

    return redacted_url(source)


def _same_source(source: str | None, want: str | None) -> bool:
    """Whether two ``map.source`` values name the same map: compared as
    :class:`~...maps.source.MapSource` parses them, so two spellings of one
    source (``git+...@<ref>#<path>``, a browser URL, a trailing slash) agree;
    as text when either does not parse."""
    if source is None or want is None:
        return source == want
    from ..maps.source import MapSource, MapSourceError  # noqa: PLC0415

    try:
        return MapSource.parse(source) == MapSource.parse(want)
    except MapSourceError:
        return source == want


#: ``${oc.env:VAR}`` or ``${oc.env:VAR,default}``: the one interpolation a map
#: group's path is read through here (the Nishishinjuku group's).
_OC_ENV = re.compile(r"^\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)(?:,(.*))?\}$")


def _group_path_values(value: Any) -> list[str] | None:
    """The paths a map group's ``lanelet2_path``/``xodr_path`` *value* may
    compose to here: itself, or an ``${oc.env:VAR,default}``'s default and
    the variable's value when it is set.  ``[]`` for a key the group leaves
    unset; ``None`` for any other interpolation, which only Hydra resolves."""
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    if "${" not in text:
        return [text]
    match = _OC_ENV.match(text)
    if match is None:
        return None
    values: list[str] = []
    default = (match.group(2) or "").strip().strip("'\"").strip()
    if default:
        values.append(default)
    env = os.environ.get(match.group(1), "").strip()
    if env:
        values.append(env)
    return values or None


def _same_path(path: str, other: str) -> bool:
    """Whether two map file paths name the same file: compared as absolute,
    normalised paths (``~`` expanded), as a run reads them from its working
    directory; nothing is read from disk."""

    def normal(text: str) -> str:
        return os.path.abspath(os.path.expanduser(text.strip()))

    return normal(path) == normal(other)


def unused_map_paths(document: ScenarioDocument) -> list[tuple[str, str, str]]:
    """The map file paths *document* names that a run of its export ignores.

    A document on a built-in group -- no ``source``, no ``directory``, so it
    ships no map group of its own (:func:`own_map_group`) -- runs on that
    group, which is composed after the scenario: every ``map`` key the group
    sets wins over the scenario config's (see the module docstring).  A
    ``lanelet2_path`` or ``xodr_path`` that is not the group's own file would
    be written into ``conf/scenario/<id>.yaml`` and then silently replaced by
    the group's (#4335).

    Nothing is reported for an empty path, for a key the group leaves unset
    (the document's path stands then), for a group neither the framework nor
    an installed scenario package ships (:func:`_map_group_file`), or for a
    group value written with an interpolation other than ``${oc.env:...}``.

    Returns:
        ``(key, document's path, group's path)`` for each ignored path, in
        ``lanelet2_path``, ``xodr_path`` order.
    """
    map_ref = document.map
    if own_map_group(document) is not None:
        return []
    paths = [
        (key, (getattr(map_ref, key) or "").strip())
        for key in ("lanelet2_path", "xodr_path")
    ]
    if not any(value for _, value in paths):
        return []
    group = (map_ref.group or "").strip()
    if not group or "/" in group or "\\" in group or group.startswith("."):
        return []
    path = _map_group_file(group)
    if path is None:
        return []
    section = _map_group_section(path)
    if section is None:
        return []
    unused: list[tuple[str, str, str]] = []
    for key, value in paths:
        if not value:
            continue
        accepted = _group_path_values(section.get(key))
        if not accepted:
            continue
        if not any(_same_path(value, want) for want in accepted):
            unused.append((key, value, accepted[0]))
    return unused


def scenario_map_refusal(
    cfg: Any, documents: dict[str, ScenarioDocument | None] | None = None
) -> str | None:
    """Say why the composed run config *cfg* is refused for its map, or ``None``.

    The scenario's document is the one its package registered with its builder
    (:func:`~autoware_carla_scenario.registry.register_scenario_document`),
    so the scenario packages must be loaded first
    (:func:`~autoware_carla_scenario.registry.load_scenario_plugins`);
    the composed ``map`` is compared with it by :func:`own_map_mismatch`.  A
    scenario with no registered document, or one on a built-in group, is not
    refused for it; neither is one whose document cannot be loaded, which its
    builder refuses with its own message.  Nothing is resolved, fetched or
    read but the document.

    A built-in scenario's config that names the map its lanelet ids were
    written for, ``scenario.required_map`` (the shipped ``adversity`` cases',
    on Town10HD_Opt), is refused first on any other map
    (:func:`required_map_refusal`, #2253).

    Args:
        cfg: The composed config (a ``DictConfig`` or a dict).
        documents: The documents already loaded, by scenario name: filled
            here, so a batch loads each scenario's once.

    Returns:
        The refusal, naming what differs and the ``map=<group>`` to run the
        scenario with, or ``None``.
    """
    from ..registry import get_scenario_document  # noqa: PLC0415

    scenario_name = (cfg.get("scenario") or {}).get("name")
    if not scenario_name:
        return None
    required = required_map_refusal(cfg)
    if required is not None:
        return required
    key = str(scenario_name)
    loaded = {} if documents is None else documents
    if key not in loaded:
        try:
            loaded[key] = get_scenario_document(key)
        except Exception:  # noqa: BLE001 - the builder refuses it, by name
            _logger.debug("scenario %s: its document did not load", key, exc_info=True)
            loaded[key] = None
    document = loaded[key]
    if document is None:
        return None
    mismatch = own_map_mismatch(document, cfg.get("map"))
    if mismatch is None:
        return None
    return (
        f"scenario {document.id!r} runs on the map its document names, but "
        f"{mismatch}.  Run it with map={run_map_group(document)}, the map "
        "group its package ships"
    )


def required_map_refusal(cfg: Any) -> str | None:
    """Say why *cfg* is refused for its ``scenario.required_map``, or ``None``.

    A scenario config whose lanelet ids are one map's -- the shipped
    ``adversity`` cases are placed on Town10HD_Opt -- names that map's
    ``map.name`` as ``scenario.required_map``.  It cannot select the map group
    itself (see the module docstring), so a run that leaves ``map=<group>``
    out composes the default map, where those ids name other lanelets or none
    (#2253).  The composed ``map.name`` is compared with it as
    :func:`own_map_mismatch` compares a document's: stripped, exactly.  No
    ``scenario.required_map`` (absent, null or blank) is no requirement.
    Nothing is resolved, fetched or read but the ``map`` groups' files, for
    the group to suggest.

    Returns:
        The refusal, naming the scenario, the map it requires, the composed
        ``map.name`` and the ``map=<group>`` to run it with, or ``None``.
    """
    scenario = cfg.get("scenario") or {}
    try:
        value = scenario.get("required_map")
    except AttributeError:
        return None
    if value is None:
        return None
    required = str(value).strip()
    if not required:
        return None
    name = _map_value(cfg.get("map"), "name")
    if name == required:
        return None
    label = str(scenario.get("name") or "")
    kind = scenario.get("kind")
    if kind is not None:
        label = f"{label} ({kind})"
    groups = map_groups_named(required)
    if groups:
        hint = "Run it with " + " or ".join(f"map={group}" for group in groups)
    else:
        hint = f"Run it on a map group whose map.name is {required!r}"
    return (
        f"scenario {label!r} requires map {required!r} (scenario.required_map: "
        f"its lanelet ids are that map's), but map.name is {name!r}.  {hint}"
    )


def map_groups_named(name: str) -> list[str]:
    """The ``map`` groups whose ``map.name`` is *name*, sorted.

    The framework's groups, and when none of them is, every scenario
    package's (:func:`~autoware_carla_scenario.registry.get_conf_dirs`), as
    :func:`_map_group_file` searches them.  Each file is read as written,
    nothing composed; one that does not load is skipped.
    """
    found = _map_groups_named_in(_FRAMEWORK_CONF_DIR / "map", name)
    if found:
        return found
    from ..registry import get_conf_dirs, load_scenario_plugins  # noqa: PLC0415

    load_scenario_plugins()
    for conf_dir in get_conf_dirs():
        for group in _map_groups_named_in(Path(conf_dir) / "map", name):
            if group not in found:
                found.append(group)
    return sorted(found)


def _map_group_section(path: Path) -> dict[Any, Any] | None:
    """The settings a map group file at *path* holds: its ``map`` section,
    or the whole file when it has none; ``None`` for a file that does not
    load or holds no mapping."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        _logger.debug("map group %s did not load", path, exc_info=True)
        return None
    if not isinstance(data, dict):
        return None
    nested = data.get("map")
    return nested if isinstance(nested, dict) else data


def _map_groups_named_in(directory: Path, name: str) -> list[str]:
    """The groups in *directory* whose ``map.name`` is *name*, sorted."""
    if not directory.is_dir():
        return []
    groups: list[str] = []
    for path in sorted(directory.glob("*.yaml")):
        section = _map_group_section(path)
        if section is None:
            continue
        if str(section.get("name") or "").strip() == name:
            groups.append(path.stem)
    return groups


def build_map_group_config(document: ScenarioDocument) -> dict[str, Any] | None:
    """Return the document's own ``map`` group as a plain dict, or ``None``.

    ``None`` for a document on a built-in group (:func:`own_map_group`).
    Otherwise every key a ``map`` group can set is written, the ones the
    document leaves empty as ``null`` (the switches as ``false``):
    selecting this group replaces the built-in one, and a key it left out would
    fall back to the base config, not to anything about this map.
    """
    if own_map_group(document) is None:
        return None
    map_ref = document.map
    return {
        "map": {
            "name": map_ref.name,
            "source": map_ref.source or None,
            "directory": map_ref.directory or None,
            "lanelet2_path": map_ref.lanelet2_path or None,
            "xodr_path": map_ref.xodr_path or None,
            "projector_type": None,
            # Never on by default: installing an OpenDRIVE replaces the road
            # network of the CARLA installation itself, an opt-in only the
            # Nishishinjuku group makes, for assets that ship without one.  A
            # document's xodr_path is what the run reads geometry from; a run
            # that does want it installed asks with map.overwrite_xodr=true.
            "overwrite_xodr": False,
            # As is this one: map.generate_xodr=true asks for it.
            "generate_xodr": False,
            "no_3d_model_lanelet_ids": list(map_ref.no_3d_model_lanelet_ids),
        }
    }


def dump_map_group_config(document: ScenarioDocument) -> str | None:
    """Return the document's own ``map`` group as YAML text, or ``None``."""
    config = build_map_group_config(document)
    if config is None:
        return None
    return f"{PACKAGE_GLOBAL_HEADER}\n{dump_yaml(config)}"


def build_scenario_config(
    document: ScenarioDocument, *, document_path: str | None = None
) -> dict[str, Any]:
    """Return the Hydra scenario config for *document* as a plain dict.

    Args:
        document: The scenario to render.
        document_path: Value for ``scenario.document_path``.  Omitted when
            ``None``, which is the normal case: an exported package resolves
            the path from its own location instead of hard-coding it.
    """
    scenario: dict[str, Any] = {
        "name": document.id,
        # Declared so that ``scenario.timeout_seconds=...`` is accepted; null
        # runs the document's own timeout.
        "timeout_seconds": None,
    }
    if document_path is not None:
        scenario["document_path"] = document_path
    overrides = _entity_spawn_overrides(document)
    if overrides:
        scenario["spawn_overrides"] = overrides

    config: dict[str, Any] = {"scenario": scenario}

    map_overrides = _map_overrides(document)
    if map_overrides:
        config["map"] = map_overrides

    if document.parameters:
        # Declared so a run and each case of a sweep can set them; null is
        # the document's default.
        scenario["params"] = {p.name: None for p in document.parameters}
        scenario["case_tags"] = []

    if document.ego is not None:
        config["ego"] = {
            key: document_ref(
                document,
                path,
                with_params=bool(document.parameters) and key in _EGO_EXPRESSION_KEYS,
            )
            for key, path in _EGO_DOCUMENT_KEYS.items()
        }

    # Every searched parameter gets its key declared, whether or not it is the
    # one this run sweeps: a key Hydra's struct mode has never seen is a key an
    # override cannot set, and which slot the sweeper drives is decided per run.
    param_defaults = _param_override_defaults(document)
    if param_defaults:
        scenario["param_overrides"] = param_defaults

    if document.route is not None:
        # A logical scenario: the route search drives the expansion, and the
        # match it picks reaches the run through these keys.
        scenario["route"] = {
            key: list(value) if isinstance(value, list) else value
            for key, value in ROUTE_CONFIG_DEFAULTS.items()
        }
        # The same list for a run that is not expanded, which searches the
        # map itself and takes match_index of what is left (#3835).
        scenario["route_exclude"] = MAP_EXCLUSION_REF
        config["sweep"] = _merge_sweeps(
            {
                # With the anchors the scenario reads on it: a match on
                # which one does not resolve makes no case.
                "route": _escaped(document.route_search_dict()),
                "exclude": {key: MAP_EXCLUSION_REF for key in ROUTE_EXCLUDED_KEYS},
            },
            document_sweep_dict(document),
        )
        if document.parameters:
            # The route search may read a parameter (``${gap_m}``) whose
            # config key is null until a case sets it: without a sweep of the
            # document's own, nothing else writes the defaults it reads
            # (#4459).
            config["sweep"].setdefault("defaults", _sweep_defaults(document))
        return _with_pinned_exclusions(config, document)

    slot = swept_slot(document)
    if slot is not None:
        target_key = slot_lanelet_key(document, slot)
        assert target_key is not None  # noqa: S101 -- swept_slot only returns keyed slots
        sweep: dict[str, Any] = {
            "constraints": {target_key: slot.choice.sweep_constraint_dicts()}
        }
        bindings: dict[str, Any] = {}
        offset = spawn_s_binding(document, slot)
        if offset is not None:
            bindings[offset[0]] = offset[1]
        # Every lanelet derived from the pick is a binding onto its own key:
        # the sweeper resolves each one against the lanelet it picked.
        for derived in document.derived_lanelet_slots():
            key = slot_lanelet_key(document, derived)
            if key is not None and derived.choice.binding is not None:
                bindings[key] = derived.choice.binding.to_sweep_dict()
        if bindings:
            sweep["bindings"] = bindings
        config["sweep"] = sweep

    grid = document_sweep_dict(document)
    if grid:
        config["sweep"] = _merge_sweeps(config.get("sweep", {}), grid)

    return _with_pinned_exclusions(config, document)


def _with_pinned_exclusions(
    config: dict[str, Any], document: ScenarioDocument
) -> dict[str, Any]:
    """Return *config* with the document's exclusion list written in place of
    the references to it, when a run would not see it otherwise
    (:func:`_pinned_exclusions`)."""
    ids = _pinned_exclusions(document)
    if ids is None:
        return config
    return {
        key: value if key == "map" else _substitute_exclusions(value, ids)
        for key, value in config.items()
    }


def dump_scenario_config(
    document: ScenarioDocument, *, document_path: str | None = None
) -> str:
    """Return the Hydra scenario config for *document* as YAML text."""
    body = dump_yaml(build_scenario_config(document, document_path=document_path))
    return f"{PACKAGE_GLOBAL_HEADER}\n{body}"
