"""The digest of a concrete scenario: what a run is, its seed aside (docs/wosac.md).

Whether two runs are rollouts of one scenario -- one initial state, futures
that differ only by chance -- cannot be told from what they did: a future
that differs may be chance, or a parameter that differs.  It is told from
what they were asked to run: :func:`scenario_hash` digests the part of a run's
config that says what is simulated, its seed aside, so that runs of one hash
and different seeds are rollouts of one scenario.  The ``scenario`` command
gives each scenario it builds the hash of its config
(:attr:`~autoware_carla_scenario.BaseScenario.scenario_hash`), and the runner
writes it, with the seed, into the run's trajectory log, where
``scenario-wosac`` reads them.

What it digests is the scenario's class and :data:`SCENARIO_SECTIONS` of the
config -- the scenario and its parameters, the map, the ego's spawn and goal,
the environment, the controls, the background traffic, the traffic backend,
the ODD and the case drawn from it -- with the settings that say where a run
connects (:func:`_is_endpoint`: hosts, addresses, ports and ROS domains,
which a SLURM task moves to its own slot) left out.  What drives the ego (its
stack's settings, ``driver``, ``autoware``, ``ros2``) is not the scenario
and is left out too; how a run is recorded or reported (``rerun``,
``metrics``, ...) does not change what is simulated.  A component's own seed
(``background_traffic.seed``) is part of it: one pinned, so that every
rollout places the same vehicles, is what the scenario is.

Where the map's files sit is not the scenario either: the ``map`` section's
paths (:func:`_is_map_path`: ``xodr_path``, ``lanelet2_path``,
``directory``, any ``*_path`` or ``*_dir``) are left out, so a run reading
the map from an absolute path, another checkout or a
``NISHISHINJUKU_XODR_PATH`` digests as one reading the default relative
path (#2481).  The map is told by ``map.name``, and by ``map.source`` and
``map.pack`` (which name a revision) where they are set.  The files' content
is not read here; the run's trajectory log records each map file's SHA-256
(its ``map`` record, docs/trajectory_log.md).  Nor are the credentials a
string ``map.source`` may carry in its URL: the user name and token of an
http(s) (or ftp) source's URL are not part of the hash, an ssh user name is
(:func:`~autoware_carla_scenario.maps.source.url_without_credentials`), so
runs reaching one repository with another token, as ``oauth2:PAT@``,
``gitlab-ci-token:JOB@`` or ``PAT@``, another user's or CI's, are rollouts
of one scenario (#4050).  A source without userinfo digests as it always
did.

Nor is :data:`MAP_SWEEP_SETTINGS` -- ``map.no_3d_model_lanelet_ids``, the
lanelets a sweep's constraints keep its picks off
(``${map.no_3d_model_lanelet_ids}``) -- which nothing reads at run time: a
concrete case's picks are already resolved into its config, so
``detect-no-3d-model`` adding or reordering an id in a map's config changes
nothing simulated, and leaves the hash as it was (#2676).

Nor is :data:`SCENARIO_RECORD_SETTINGS` -- ``scenario.case_tags``,
``scenario.route.case_count``, ``scenario.route.drawn_params``,
``scenario.route.kerb_offset_m`` and ``scenario.route.speed_limit_kmh``
(what a route search measured on the match for its relations, which the
match pins) -- which a
declarative run only logs and records beside its gate case: an expansion
rewrites ``case_count`` (how many cases it found) into every case, so a
sweep's grid grown by a value leaves its cases' hashes as they were, and
the drawn parameters' values are digested in ``scenario.params`` (#2951).
Nor is :data:`SCENARIO_SWEEP_SETTINGS` -- ``scenario.route_exclude``, the
map's exclusion list again, which a declarative run reads only when it was
not expanded (#3835).

Nor are where the traffic backend keeps its files and how it is watched or
recorded: of ``traffic.options``, :data:`TRAFFIC_LOCAL_OPTIONS` --
``cache_dir`` (where converted SUMO networks are cached on this machine),
``binary`` (the SUMO executable, ``sumo-gui`` to watch) and ``fcd_output``
(whether SUMO's floating car data is recorded) -- are left out, so a SLURM
node with a cache of its own runs rollouts of the same scenario (#2620).
The options that say what is simulated stay in, a ``net_path`` or a
``route_path`` among them: the network and demand they name are the
scenario.  Of a ``traffic=sumo`` run's, :data:`SUMO_DEMAND_DEFAULTS` --
the demand's ``period_s`` and ``end_s``, and the ambient traffic's
``fringe_factor`` and ``use_safe_weights`` -- are left out where they hold
their defaults: ``conf/traffic/sumo.yaml`` declares them at their defaults
(#3372), which a run without them reads as well, so a run that declares
them and one that does not are one scenario, and a run that set one to a
value of its own (``+traffic.options.ambient.use_safe_weights=false``
before they were declared) hashes as it did.

The ``odd`` section is digested as written: a registered name
(``default``), a ``package.module:function``, or an OpenODD YAML file's
path, which counts as written -- the same file under another path digests
as another scenario, and the file's content is not read.  Give the runs one
spelling of it (a path relative to where they run, or a registered name).

A number is digested by its value, not its YAML spelling: a whole float is
digested as the integer it equals, so ``15`` and ``15.0`` are one
(``scenario.timeout_seconds=15`` against a YAML's ``15.0``, #2481).

Of the other sections, the settings in :data:`SCENARIO_SETTINGS` are part of
it too: ``server.fog_density_scale`` scales how thick ``environment.fog_density``
renders, to the cameras and to the LiDARs' fog alike, so it is the world's
fog as much as the environment's own number is (#2300).  It is digested only
when it is set: ``null``, the server's own scale, leaves the digest what it
was before it was digested at all.

This module imports the standard library and
:mod:`autoware_carla_scenario.maps.source`, for the rule that reads a URL's
userinfo; importing it loads the :mod:`autoware_carla_scenario.maps`
package, which imports nothing but the standard library and the package's
own modules (no CARLA, no Lanelet2).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .maps.source import url_without_credentials

__all__ = [
    "MAP_SWEEP_SETTINGS",
    "OTHER_SECTIONS",
    "SCENARIO_RECORD_SETTINGS",
    "SCENARIO_SECTIONS",
    "SCENARIO_SETTINGS",
    "SCENARIO_SWEEP_SETTINGS",
    "SUMO_DEMAND_DEFAULTS",
    "TRAFFIC_LOCAL_OPTIONS",
    "scenario_hash",
]

#: The top-level sections of a run's config that say what is simulated.
SCENARIO_SECTIONS: tuple[str, ...] = (
    "scenario",
    "map",
    "ego",
    "entity",
    "environment",
    "controls",
    "scenario_rules",
    "background_traffic",
    "traffic",
    "odd",
    "odd_case",
)

#: The top-level sections of a run's config that do not: the seed, what
#: drives the ego, where a run connects and how it is checked, recorded and
#: run.  Every section the ``scenario`` command's config has is one or the
#: other (``test_scenario_hash.py`` checks), so a new section has to be put
#: on one side rather than be left out of the hash unseen.
OTHER_SECTIONS: tuple[str, ...] = (
    "seed",
    "server",
    "traffic_manager",
    "driver",
    "autoware",
    "ros2",
    "hils",
    "launcher",
    "backends",
    "typecheck",
    "rerun",
    "metrics",
    "canvas",
    "video",
    "sweep",
    "t4",
    "t4scene",
)

#: The settings of :data:`OTHER_SECTIONS` that say what is simulated, as
#: ``(section, key)``: digested when set (not ``None``), the rest of their
#: section left out.  ``server.fog_density_scale`` is
#: ``carla.Weather.FogDensityScale``, which scales how thick the
#: environment's ``fog_density`` renders, LiDAR fog included.
SCENARIO_SETTINGS: tuple[tuple[str, str], ...] = (("server", "fog_density_scale"),)

#: The ``traffic.options`` that say where a run's traffic backend keeps its
#: files on this machine, or how it is watched or recorded, not what it
#: simulates: the SUMO network cache (``cache_dir``, the ``sumo`` and
#: ``hybrid`` backends'), the SUMO executable (``binary``) and whether its
#: floating car data is recorded (``fcd_output``).  Left out of the digest.
TRAFFIC_LOCAL_OPTIONS: tuple[str, ...] = ("cache_dir", "binary", "fcd_output")

#: The ``traffic=sumo`` demand options ``conf/traffic/sumo.yaml`` declared
#: only in #3372, as ``(key path below traffic.options, default)``: the
#: defaults of :class:`~.traffic.sumo.config.AmbientTrafficConfig`,
#: :class:`~.traffic.sumo.config.PedestrianConfig` and
#: :class:`~.traffic.sumo.config.BicycleConfig`
#: (``test_scenario_hash_sumo_demand.py`` checks).  One holding its default
#: is left out of the digest, so that the group declaring them changed no
#: hash: a run without them is a run with them at their defaults.  One
#: holding another value, of another type included (``1`` for ``True``), is
#: digested as it always was.
SUMO_DEMAND_DEFAULTS: tuple[tuple[tuple[str, str], Any], ...] = (
    (("ambient", "period_s"), None),
    (("ambient", "end_s"), 3600.0),
    (("ambient", "fringe_factor"), 5.0),
    (("ambient", "use_safe_weights"), True),
    (("pedestrians", "period_s"), None),
    (("pedestrians", "end_s"), 3600.0),
    (("bicycles", "period_s"), None),
    (("bicycles", "end_s"), 3600.0),
)

#: The ``map`` settings read only by a sweep's constraints
#: (``${map.no_3d_model_lanelet_ids}``, already resolved into a concrete
#: case) and by the editor: nothing simulated reads them.  Left out of the
#: digest (#2676).
MAP_SWEEP_SETTINGS: tuple[str, ...] = ("no_3d_model_lanelet_ids",)

#: The ``scenario`` settings a run only logs and records beside its gate
#: case, as key paths below ``scenario``: the case's tags, how many cases
#: its expansion found, and which of ``scenario.params`` it drew.  Nothing
#: simulated reads them.  Left out of the digest whatever the scenario's
#: class, so a scenario's config gives these keys no other meaning (#2951).
SCENARIO_RECORD_SETTINGS: tuple[tuple[str, ...], ...] = (
    ("case_tags",),
    ("route", "case_count"),
    ("route", "drawn_params"),
    # The kerb's distance a route search measures on the match for its
    # sweep's relations (route.model.KERB_OFFSET_KEY): the match, which the
    # route's other keys pin, says it, and a run never reads it.
    ("route", "kerb_offset_m"),
    # The speed limit a route search reads off the road the ego starts on,
    # for its sweep's relations (route.model.SPEED_LIMIT_KEY): the match
    # says it too, and a run never reads it.
    ("route", "speed_limit_kmh"),
)

#: The ``scenario`` settings that, like :data:`MAP_SWEEP_SETTINGS`, hold the
#: map's exclusion list: ``scenario.route_exclude``
#: (``${map.no_3d_model_lanelet_ids}``), which only a declarative run that was
#: not expanded reads, to search its route off those lanelets (#3835).  An
#: expanded case has its route already resolved into its config, which its
#: hash pins; an unexpanded run does not, so its hash does not pin which
#: route it drives once the map's list changes.  Left out of the digest, as
#: the map's own list is.
SCENARIO_SWEEP_SETTINGS: tuple[tuple[str, ...], ...] = (("route_exclude",),)

#: Settings named so say where a run connects, not what it simulates.
_ENDPOINTS = frozenset(("host", "address", "port"))


def _is_endpoint(key: str) -> bool:
    """Whether a setting named *key* says where a run connects: a host, an
    address, a port (``port``, ``tm_port``, ...) or a ROS domain
    (``domain_id``, ``ros_domain_ids``, ``ROS_DOMAIN_ID``)."""
    name = key.lower()
    return name in _ENDPOINTS or name.endswith("_port") or "domain_id" in name


def _is_map_path(key: str) -> bool:
    """Whether a ``map`` setting named *key* says where the map's files sit
    on this machine (``xodr_path``, ``lanelet2_path``, ``directory``, any
    ``*_path`` or ``*_dir``) rather than which map it is."""
    name = key.lower()
    return name in ("path", "directory") or name.endswith(("_path", "_dir"))


def _drop(section: Any, path: tuple[str, ...]) -> None:
    """Remove the setting at key *path* from the mapping *section* (a copy
    :func:`_canonical` made), where it is there."""
    for key in path[:-1]:
        section = section.get(key) if isinstance(section, dict) else None
    if isinstance(section, dict):
        section.pop(path[-1], None)


def _is_default(item: Any, default: Any) -> bool:
    """Whether the option value *item* (as :func:`_canonical` has it) is
    *default*, of its type: ``None`` only for ``None``, a bool only for that
    bool, a number only for a number (not a bool) of the same value."""
    if default is None or isinstance(default, bool):
        return item is default
    return (
        isinstance(item, (int, float))
        and not isinstance(item, bool)
        and item == default
    )


def _drop_sumo_demand_defaults(options: dict[str, Any]) -> None:
    """Remove from the ``traffic.options`` *options* (a copy
    :func:`_canonical` made) the :data:`SUMO_DEMAND_DEFAULTS` that hold
    their defaults."""
    for (group, key), default in SUMO_DEMAND_DEFAULTS:
        section = options.get(group)
        if (
            isinstance(section, dict)
            and key in section
            and _is_default(section[key], default)
        ):
            del section[key]


def _canonical(value: Any) -> Any:
    """*value* as it is digested: every mapping's endpoint settings
    (:func:`_is_endpoint`) left out, at any depth, and every whole float
    (``15.0``) the integer it equals, so that equal numbers digest alike."""
    if isinstance(value, Mapping):
        named = ((str(key), item) for key, item in value.items())
        return {key: _canonical(item) for key, item in named if not _is_endpoint(key)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def scenario_hash(config: Mapping[str, Any], scenario_class: str) -> str:
    """The SHA-256 (hex) of the concrete scenario *config* runs.

    Args:
        config: A run's config, resolved, as plain mappings and lists (what
            ``OmegaConf.to_container(cfg, resolve=True)`` returns).  Only its
            :data:`SCENARIO_SECTIONS` are read, without their endpoint
            settings, the ``map`` section's paths and
            :data:`MAP_SWEEP_SETTINGS`, the credentials of a string
            ``map.source`` (:func:`~.maps.source.url_without_credentials`), the
            :data:`SCENARIO_RECORD_SETTINGS` and
            :data:`SCENARIO_SWEEP_SETTINGS` of ``scenario``, the
            :data:`TRAFFIC_LOCAL_OPTIONS` of ``traffic.options`` (and, of
            a ``sumo`` backend's, the :data:`SUMO_DEMAND_DEFAULTS` at their
            defaults), and the
            :data:`SCENARIO_SETTINGS` set in it; ``seed`` is not one of them.
            A number is digested by its value: ``15`` and ``15.0`` are one,
            as are ``0.01`` and ``1e-2``.
        scenario_class: The scenario's class, by its qualified name
            (``module.QualName``): the code a run of the config runs.

    The digest is of the canonical JSON of both (keys sorted, a value JSON
    has no type for written as its ``str()``), so it does not depend on the
    order the config holds its keys in.
    """
    sections = {
        key: _canonical(config[key]) for key in SCENARIO_SECTIONS if key in config
    }
    map_section = sections.get("map")
    if isinstance(map_section, dict):
        sections["map"] = {
            key: item
            for key, item in map_section.items()
            if not _is_map_path(key) and key not in MAP_SWEEP_SETTINGS
        }
        source = sections["map"].get("source")
        if isinstance(source, str):
            # The repository, whoever's token reaches it: a URL without
            # userinfo comes back as it was (#4050).
            sections["map"]["source"] = url_without_credentials(source)
    for path in (*SCENARIO_RECORD_SETTINGS, *SCENARIO_SWEEP_SETTINGS):
        _drop(sections.get("scenario"), path)
    traffic = sections.get("traffic")
    if isinstance(traffic, dict):
        options = traffic.get("options")
        if isinstance(options, dict):
            traffic["options"] = {
                key: item
                for key, item in options.items()
                if key not in TRAFFIC_LOCAL_OPTIONS
            }
            if traffic.get("backend") == "sumo":
                _drop_sumo_demand_defaults(traffic["options"])
    for section, key in SCENARIO_SETTINGS:
        settings = config.get(section)
        value = settings.get(key) if isinstance(settings, Mapping) else None
        if value is None:
            continue
        # Dotted, so it names no section of its own.
        sections[f"{section}.{key}"] = _canonical(value)
    text = json.dumps(
        {"class": scenario_class, "config": sections},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    # surrogateescape: a file name argv held in bytes that are not UTF-8
    # (os.fsdecode's lone surrogates) hashes as those bytes, not a crash
    # (#3218); valid text encodes as before.
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()
