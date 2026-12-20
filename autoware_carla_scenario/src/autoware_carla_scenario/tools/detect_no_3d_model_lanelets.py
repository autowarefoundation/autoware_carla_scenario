"""Detect lanelets without a matching 3D model in CARLA.

For each lanelet in the Lanelet2 map, this script:

1. Computes the midpoint position (s = length / 2, t = 0) on the centerline.
2. Converts the position to CARLA world coordinates.
3. Performs a downward ground projection (ray cast) at that position.
4. Records the lanelet ID if no ground hit is detected.

The detected lanelet IDs are written to the map configuration YAML file
under ``no_3d_model_lanelet_ids`` -- in its ``map:`` section when it has one,
at the top level otherwise.  The file is edited as text, so comments and
layout survive; when that cannot be done safely the file is left untouched.

The map files are resolved from the configuration's ``map`` settings the
way ``uv run scenario`` resolves them
(:func:`~autoware_carla_scenario.maps.config.resolve_map_paths`):
``lanelet2_path`` and ``xodr_path`` (``~`` and ``${oc.env:...}`` work),
``directory``, ``source``, ``projector_type`` and ``overwrite_xodr``.  A map
that carries no OpenDRIVE (e.g. ``town10hd_opt.yaml``, which has only
``map.source``) has it read back out of the loaded world and cached, as a run
does.

Usage, from the repository root (where ``nishishinjuku.yaml``'s default
``data/`` paths resolve)::

    uv run detect-no-3d-model \\
        autoware_carla_scenario/src/autoware_carla_scenario/examples/conf/map/nishishinjuku.yaml

    # With verbose logging
    uv run detect-no-3d-model -v \\
        autoware_carla_scenario/src/autoware_carla_scenario/examples/conf/map/town10hd_opt.yaml

Coordinate systems
------------------
Lanelet2 (MGRS absolute):  x = East, y = North, z = Up
CARLA world (left-hand):   x = East, y = South, z = Up

A map point's plan position is converted as a run converts it
(:func:`~autoware_carla_scenario.coordinate.transform.map_xy_to_carla`: the
MGRS offset subtracted, y flipped); its height is ``z - z_offset``.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import copy
import os
from collections.abc import Sequence
from typing import Any, NoReturn

import typesafe_carla.carla as carla
import lanelet2.geometry
import yaml
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from tqdm import tqdm

from autoware_carla_scenario.coordinate.map_manager import MapManager, run_carla_map
from autoware_carla_scenario.coordinate.snap import (
    _nearest_spawn_z,
    check_ray_distances,
)
from autoware_carla_scenario.coordinate.transform import (
    _interpolate_at_s as _interpolate_at_s_4,
)
from autoware_carla_scenario.coordinate.transform import map_xy_to_carla
from autoware_carla_scenario.maps import (
    MapCacheError,
    MapPaths,
    MapResolutionError,
    MapSourceError,
    capture_opendrive,
    resolve_map_paths,
)
from autoware_carla_scenario.maps.opendrive import (
    install_xodr,
    map_asset_env_var,
    map_asset_path,
)
from autoware_carla_scenario.maps.pack import MapPackError
from autoware_carla_scenario.scenario_config import EntityConfig
from autoware_carla_scenario.serve_cli import port

# The file writers and how their errors are reported are
# tools.file_writes' (#2135); the names they had here stay importable from here.
from autoware_carla_scenario.tools.file_writes import (
    _describe_os_error as _describe_os_error,
)
from autoware_carla_scenario.tools.file_writes import (
    _PartialWriteError as _PartialWriteError,
)
from autoware_carla_scenario.tools.file_writes import (
    _write_atomically as _write_atomically,
)
from autoware_carla_scenario.tools.file_writes import (
    _write_in_place as _write_in_place,
)

# The YAML text it writes is tools.yaml_text's (#2364); the names
# it had here stay importable from here.
from autoware_carla_scenario.tools.yaml_text import NO_3D_MODEL_KEY as NO_3D_MODEL_KEY
from autoware_carla_scenario.tools.yaml_text import (
    comment_start as _comment_start,
)
from autoware_carla_scenario.tools.yaml_text import (
    format_value as _format_value,
)
from autoware_carla_scenario.tools.yaml_text import (
    insert_after_line as _insert_after_line,
)
from autoware_carla_scenario.tools.yaml_text import (
    key_line_tail as _key_line_tail_at,
)

logger = logging.getLogger(__name__)

#: The runner's ground-projection search range, so a lanelet is flagged only
#: where a run's own ray (``entity.ground_projection_ray_distance_*``) would
#: miss too.  ``EntityConfig``'s defaults are the shipped ``entity`` values.
DEFAULT_RAY_DISTANCE_UPPER: float = EntityConfig.ground_projection_ray_distance_upper
DEFAULT_RAY_DISTANCE_LOWER: float = EntityConfig.ground_projection_ray_distance_lower


# ---------------------------------------------------------------------------
# Main detection logic
# ---------------------------------------------------------------------------


def detect_no_3d_model_lanelets(
    world: carla.World,
    lanelet_map: lanelet2.core.LaneletMap,
    mgrs_offset: tuple[float, float],
    z_offset: float,
    *,
    ray_distance_upper: float = DEFAULT_RAY_DISTANCE_UPPER,
    ray_distance_lower: float = DEFAULT_RAY_DISTANCE_LOWER,
) -> list[int]:
    """Return sorted list of lanelet IDs that have no ground geometry in CARLA.

    For each lanelet, the midpoint (s = length / 2, t = 0) is computed and
    converted to CARLA world coordinates.  A downward ray is cast from
    ``z_estimate + ray_distance_upper`` with a total search distance of
    ``ray_distance_upper + ray_distance_lower``.  ``z_estimate`` is the one a
    run starts its ray from (``coordinate.snap``): the spawn point nearest in
    plan within ``snap._SAME_LEVEL_M`` of the lanelet's height, else that
    height -- so a lanelet under a deck is checked on its own level, as a run
    places it (#1874).

    - If the ray hits nothing (``result is None``), the lanelet is recorded.
    - If the ray hits geometry with ``CityObjectLabel.NONE``, a warning is
      logged but the lanelet is **not** recorded (geometry exists, just no
      semantic tag).
    - If ``ground_projection`` raises ``RuntimeError`` (mesh not loaded),
      the lanelet is recorded.

    Parameters
    ----------
    world:
        An active ``carla.World`` instance.
    lanelet_map:
        A loaded ``lanelet2.LaneletMap`` instance.
    mgrs_offset:
        ``(offset_x, offset_y)`` for converting MGRS to XODR coordinates.
    z_offset:
        ``lanelet2_z - carla_z`` vertical offset.
    ray_distance_upper:
        Search range (m) above the estimated z.
    ray_distance_lower:
        Search range (m) below the estimated z.

    Returns
    -------
    list[int]
        Sorted lanelet IDs where ground projection found no hit.

    Raises
    ------
    ValueError
        A negative or non-finite distance, or a ray of no length (one that
        cannot hit would flag every lanelet).
    """
    check_ray_distances(
        ray_distance_upper,
        ray_distance_lower,
        "ray_distance_upper",
        "ray_distance_lower",
    )
    no_model_ids: list[int] = []
    total = len(lanelet_map.laneletLayer)
    # Read once: the same for every lanelet.
    spawn_points = run_carla_map(world).get_spawn_points()

    for lanelet in tqdm(
        lanelet_map.laneletLayer, total=total, desc="Checking lanelets"
    ):
        length = lanelet2.geometry.length2d(lanelet)
        if length < 1e-6:
            logger.warning("Lanelet %d has near-zero length, skipping", lanelet.id)
            continue

        points = [(p.x, p.y, p.z) for p in lanelet.centerline]
        s_mid = length / 2.0
        mgrs_x, mgrs_y, mgrs_z, _ = _interpolate_at_s_4(points, s_mid)

        # MGRS -> CARLA world coordinates
        carla_x, carla_y = map_xy_to_carla(mgrs_x, mgrs_y, mgrs_offset)
        on_lanelet_z = mgrs_z - z_offset
        spawn_z = _nearest_spawn_z(spawn_points, carla_x, carla_y, on_lanelet_z)
        carla_z = spawn_z if spawn_z is not None else on_lanelet_z

        origin = carla.Location(
            x=carla_x,
            y=carla_y,
            z=carla_z + ray_distance_upper,
        )
        search_distance = ray_distance_upper + ray_distance_lower

        try:
            result = world.ground_projection(origin, search_distance)
        except AttributeError:
            raise RuntimeError(
                "world.ground_projection() is not available in this CARLA version. "
                "A CARLA build that supports ground_projection is required."
            ) from None
        except RuntimeError as exc:
            logger.warning(
                "ground_projection raised RuntimeError for lanelet %d "
                "at (%.2f, %.2f, %.2f): %s",
                lanelet.id,
                carla_x,
                carla_y,
                carla_z,
                exc,
            )
            no_model_ids.append(lanelet.id)
            continue

        if result is None:
            logger.info(
                "No ground hit for lanelet %d at (%.2f, %.2f, %.2f)",
                lanelet.id,
                carla_x,
                carla_y,
                carla_z,
            )
            no_model_ids.append(lanelet.id)
            continue

        if result.label == carla.CityObjectLabel.NONE:
            logger.warning(
                "Ground hit at lanelet %d has CityObjectLabel.NONE "
                "at (%.2f, %.2f); geometry exists but has no semantic tag",
                lanelet.id,
                carla_x,
                carla_y,
            )

        logger.debug(
            "Lanelet %d: hit z=%.3f (estimate=%.3f, delta=%.3f)",
            lanelet.id,
            result.location.z,
            carla_z,
            result.location.z - carla_z,
        )

    return sorted(no_model_ids)


# ---------------------------------------------------------------------------
# YAML update
# ---------------------------------------------------------------------------


class YamlUpdateError(ValueError):
    """The map configuration YAML cannot be updated safely as text."""


def _scalar_key(node: yaml.Node) -> str | None:
    """Return the string value of a plain or quoted string key, else ``None``."""
    if isinstance(node, yaml.ScalarNode) and node.tag == "tag:yaml.org,2002:str":
        return str(node.value)
    return None


def _find_key(
    mapping: yaml.MappingNode, key: str
) -> tuple[yaml.Node, yaml.Node] | None:
    """Return the ``(key, value)`` node pair for *key* in *mapping*, if any."""
    matches = [(k, v) for k, v in mapping.value if _scalar_key(k) == key]
    if len(matches) > 1:
        raise YamlUpdateError(f"duplicate key {key!r}")
    return matches[0] if matches else None


def _content_end(node: yaml.Node, text: str) -> int:
    """Return the index just past the last character of *node*'s own text.

    A block collection's ``end_mark`` lies at the next token, past any blank
    lines and comments that follow it, so for those the end of the last
    child is used instead.  A block scalar (``|`` or ``>``) ends past the
    line breaks (and blank lines) after its last line, so those are left out.
    """
    if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        last = node.value[-1]
        return _content_end(
            last[1] if isinstance(node, yaml.MappingNode) else last, text
        )
    end = int(node.end_mark.index)
    if isinstance(node, yaml.ScalarNode) and node.style in ("|", ">"):
        start = int(node.start_mark.index)
        while end > start and text[end - 1] in " \t\r\n":
            end -= 1
    return end


def _content_start(node: yaml.Node) -> int:
    """Return the index of the first character of *node*'s content.

    A node's ``start_mark`` lies at its anchor or tag, if it has one, so for a
    block collection the start of its first child is used instead.
    """
    if isinstance(node, yaml.CollectionNode) and not node.flow_style and node.value:
        first = node.value[0]
        return _content_start(first[0] if isinstance(node, yaml.MappingNode) else first)
    return int(node.start_mark.index)


def _key_line_tail(text: str, key_node: yaml.Node, value_node: yaml.Node) -> str:
    """Return the text after the key's ``:`` up to the end of its line when
    the value's content starts on a later line, ``""`` otherwise:
    :func:`.yaml_text.key_line_tail`, at the nodes' indices."""
    return _key_line_tail_at(
        text, int(key_node.end_mark.index), _content_start(value_node)
    )


def _line_end(text: str, index: int) -> int:
    """Return the index of the first line break (``\n`` or ``\r``) at or
    after *index*, or ``len(text)`` when the line is the last one."""
    line_end = len(text)
    for line_break in ("\n", "\r"):
        found_at = text.find(line_break, index)
        if found_at != -1:
            line_end = min(line_end, found_at)
    return line_end


def _value_on_key_line(text: str, key_node: yaml.Node, value_node: yaml.Node) -> bool:
    """Return whether *value_node*'s content starts on its key's line.

    :func:`_key_line_tail` returns ``""`` both then and when the key's line is
    empty after the ``:`` (a block list starting on the next line), so it
    cannot tell the two apart.
    """
    colon = text.find(":", int(key_node.end_mark.index))
    return _content_start(value_node) <= _line_end(text, colon)


def _target_path(data: dict[Any, Any]) -> tuple[str, ...]:
    """Return where the key lives: under ``map:`` if present, else top level.

    This mirrors ``_map_section``, which reads the map settings from
    ``raw.get("map", raw)``.
    """
    return ("map",) if "map" in data else ()


def update_no_3d_model_lanelet_ids_text(text: str, lanelet_ids: Sequence[int]) -> str:
    """Return *text* with ``no_3d_model_lanelet_ids`` set to *lanelet_ids*.

    The key is set in the ``map:`` section when the document has one and at
    the top level otherwise -- the same place ``_resolve_map_config`` reads
    the map settings from.  The edit is textual, so comments, ``${...}``
    interpolations, layout and line endings (LF or CRLF) survive:

    * an existing value in any style (a block list, indented or not, a flow
      list, an empty value, ``null``, a scalar) is replaced -- a non-empty
      flow list stays a flow list, anything else becomes a block list
      (``[]`` when *lanelet_ids* is empty);
    * a missing key is added after the last entry of its section.

    The result is parsed again and must equal the original document with
    only that one value changed.

    Raises
    ------
    YamlUpdateError
        If *text* is not a YAML mapping, the section to edit is not a block
        mapping (e.g. ``map: {name: X}``), the key is duplicated, or the edit
        would change anything else in the document.
    """
    ids = [int(lid) for lid in lanelet_ids]
    newline = "\r\n" if "\r\n" in text else "\n"

    try:
        original = yaml.safe_load(text)
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    # ValueError: an integer of more digits than Python turns from text;
    # RecursionError: a document nested too deep (#2971).
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise YamlUpdateError(f"not valid YAML: {exc}") from exc
    if not isinstance(original, dict) or not isinstance(root, yaml.MappingNode):
        raise YamlUpdateError("expected a YAML mapping at the top level")

    path = _target_path(original)
    label = ".".join((*path, NO_3D_MODEL_KEY))
    section: yaml.Node = root
    for name in path:
        found = (
            _find_key(section, name) if isinstance(section, yaml.MappingNode) else None
        )
        if found is None:  # safe_load found it, so the composer does too
            raise YamlUpdateError(f"cannot set {label}: {name!r} not found")
        section = found[1]
    if not isinstance(section, yaml.MappingNode):
        raise YamlUpdateError(
            f"cannot set {label}: {'.'.join(path)!r} is not a mapping"
        )
    if section.flow_style:
        where = repr(".".join(path)) if path else "the top level"
        raise YamlUpdateError(
            f"cannot set {label}: {where} is a flow mapping ({{...}}), which "
            "cannot be edited as text; rewrite it as a block mapping"
        )

    first_key = section.value[0][0]
    indent = " " * int(first_key.start_mark.column)
    existing = _find_key(section, NO_3D_MODEL_KEY)
    if existing is not None:
        key_node, value_node = existing
        start = int(key_node.start_mark.index)
        if value_node.start_mark.index < key_node.end_mark.index:
            # The composer hands back the anchored node for an alias.
            raise YamlUpdateError(
                f"cannot set {label}: its value is an alias (*name); "
                "replace it with a list"
            )
        end = max(_content_end(value_node, text), int(key_node.end_mark.index))
        # A non-empty flow list stays one; ``[]`` is only a placeholder.
        flow = bool(
            isinstance(value_node, yaml.SequenceNode)
            and value_node.flow_style
            and value_node.value
        )
        tail = _key_line_tail(text, key_node, value_node)
        if ids and not flow and _value_on_key_line(text, key_node, value_node):
            # The value starts on the key's line (``key: []  # c``), so a
            # comment after it is on the key's line too: it stays there rather
            # than following the block list's last item.  A value that starts
            # on a later line (a block list) ends on its last item's line, and
            # a comment after that item stays with the item it follows.
            line_end = _line_end(text, end)
            rest = text[end:line_end]
            comment = rest[_comment_start(rest) :]
            if comment:
                tail = comment
                end = line_end
        replacement = _format_value(ids, indent, newline, flow=flow, tail=tail)
        result = text[:start] + replacement + text[end:]
    else:
        # After the line holding the section's last value.
        last_end = _content_end(section.value[-1][1], text)
        entry = indent + _format_value(ids, indent, newline, flow=False) + newline
        result = _insert_after_line(text, last_end, entry, newline)

    expected = copy.deepcopy(original)
    target = expected
    for name in path:
        target = target[name]
    target[NO_3D_MODEL_KEY] = ids
    try:
        reparsed = yaml.safe_load(result)
    except yaml.YAMLError as exc:
        raise YamlUpdateError(
            f"setting {label} as text would produce invalid YAML: {exc}"
        ) from exc
    if reparsed != expected:
        raise YamlUpdateError(
            f"setting {label} as text would change more than that value"
        )
    return result


def _update_yaml(yaml_path: Path, lanelet_ids: list[int]) -> None:
    """Set ``no_3d_model_lanelet_ids`` in the map configuration YAML.

    The file is edited as text (see :func:`update_no_3d_model_lanelet_ids_text`)
    and replaced atomically (a symlink's target, not the link itself); when
    the edit cannot be made safely, :class:`YamlUpdateError` is raised and
    the file is left untouched.  A file that cannot be read or written
    raises ``OSError``.
    """
    raw = yaml_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise YamlUpdateError(f"{yaml_path}: not UTF-8: {exc}") from exc
    try:
        updated = update_no_3d_model_lanelet_ids_text(text, lanelet_ids)
    except YamlUpdateError as exc:
        raise YamlUpdateError(f"{yaml_path}: {exc}") from exc
    if updated == text:
        return

    _write_atomically(Path(os.path.realpath(yaml_path)), updated.encode("utf-8"))


# ---------------------------------------------------------------------------
# Map resolution
# ---------------------------------------------------------------------------


class MapConfigError(ValueError):
    """The map configuration cannot be read or does not name a usable map.

    The message is a single line, which :func:`main` prints as it is.
    """


def _one_line(exc: BaseException) -> str:
    """Return *exc*'s message on one line (YAML errors span several)."""
    return " ".join(str(exc).split()) or type(exc).__name__


def _map_section(yaml_path: Path) -> DictConfig:
    """Load *yaml_path* and return its ``map:`` section, or the whole file.

    The YAML may have the settings nested under a ``map:`` key (Hydra package
    style, as in ``examples/conf/map/*.yaml``) or at the top level.
    """
    try:
        raw = OmegaConf.load(yaml_path)
    except (OSError, UnicodeDecodeError) as exc:
        raise MapConfigError(f"{yaml_path}: cannot read: {_one_line(exc)}") from exc
    except RecursionError as exc:
        # A document nested too deep (#2971); OmegaConf's message spells out
        # the whole key, some tens of thousands of characters.
        raise MapConfigError(f"{yaml_path}: not valid YAML: nested too deep") from exc
    # ValueError: an integer of more digits than Python turns from text
    # (#2971).
    except (yaml.YAMLError, OmegaConfBaseException, ValueError) as exc:
        raise MapConfigError(f"{yaml_path}: not valid YAML: {_one_line(exc)}") from exc
    if not isinstance(raw, DictConfig):
        raise MapConfigError(f"{yaml_path}: expected a YAML mapping, got a sequence")
    try:
        map_cfg = raw.get("map", raw)
    except OmegaConfBaseException as exc:
        raise MapConfigError(f"{yaml_path}: {_one_line(exc)}") from exc
    if not isinstance(map_cfg, DictConfig):
        raise MapConfigError(
            f"{yaml_path}: expected 'map' to be a mapping, "
            f"got {type(map_cfg).__name__}"
        )
    return map_cfg


def _resolve_map_config(yaml_path: Path, *, allow_fetch: bool = True) -> MapPaths:
    """Return the map files the config at *yaml_path* names, without CARLA.

    The ``map`` settings are resolved by
    :func:`~autoware_carla_scenario.maps.config.resolve_map_paths`, exactly as
    ``uv run scenario`` resolves them: ``map.lanelet2_path`` and
    ``map.xodr_path`` (``~`` expanded, ``${oc.env:...}`` interpolated),
    ``map.directory``, ``map.source``, ``map.pack``, ``map.projector_type``
    and ``map.overwrite_xodr``.

    A map with no OpenDRIVE of its own (a ``map.source`` or ``map.directory``
    that ships none) is accepted: :func:`_opendrive_for` reads it back out of
    the loaded world, as the runner does.

    Args:
        yaml_path: The map configuration YAML.
        allow_fetch: Whether a ``map.source`` that is not cached yet may be
            cloned.

    Raises:
        MapConfigError: If the file cannot be read or parsed, or does not name
            a usable map.
    """
    map_cfg = _map_section(yaml_path)
    try:
        paths = resolve_map_paths(map_cfg, allow_fetch=allow_fetch)
    except (
        MapSourceError,
        MapCacheError,
        MapResolutionError,
        OmegaConfBaseException,
        # A map.pack that cannot be fetched or does not carry the map: a
        # RuntimeError, PackAccessError (no GitHub token, say) too (#3840),
        # as sweeper.expand reports it.
        MapPackError,
        # The map cache's own directory, say.
        OSError,
        # A map.* setting refused, naming it: a boolean path, map.overwrite_xodr
        # that is no switch (#2143, #2165).
        ValueError,
    ) as exc:
        raise MapConfigError(f"{yaml_path}: {_one_line(exc)}") from exc

    if not paths.name:
        raise MapConfigError(f"{yaml_path}: map.name is not set")
    if paths.lanelet2_path is None:
        raise MapConfigError(
            f"{yaml_path}: names no Lanelet2 map; set map.lanelet2_path, "
            "map.directory or map.source"
        )
    if not paths.lanelet2_path.is_file():
        raise MapConfigError(
            f"{yaml_path}: Lanelet2 file not found: {paths.lanelet2_path}"
        )
    install = paths.install_xodr
    if install is not None and not install.is_file():
        raise MapConfigError(f"{yaml_path}: XODR file not found: {install}")
    if install is None and paths.opendrive_path is None:
        raise MapConfigError(
            f"{yaml_path}: names no OpenDRIVE; set map.xodr_path, or "
            "map.directory or map.source to read one back from CARLA"
        )
    if paths.overwrite_xodr and install is None:
        raise MapConfigError(
            f"{yaml_path}: map.overwrite_xodr needs an OpenDRIVE to install; "
            "set map.xodr_path or leave overwrite_xodr off"
        )
    return paths


def _deploy_pack(paths: MapPaths, host: str, port: int, timeout: float) -> None:
    """Mount the content pack ``map.pack`` names on the server, if any.

    What ``ScenarioQueue`` does before it loads the map: a map that comes in
    a content pack is on the server only once the pack is mounted there.  The
    pack is the one :func:`~autoware_carla_scenario.examples.run.build_map_pack`
    builds for a run -- the very artifact the map files were read from --
    installed into the default packs directory (``$AUTOWARE_CARLA_SCENARIO_PACKS_DIR``,
    else ``~/.autoware_carla_scenario/packs``), and deployed with
    :meth:`~autoware_carla_scenario.maps.pack.MapPack.deploy`.  A server that
    already has the map from that pack is used as it is; nothing is unmounted
    afterwards, as a run unmounts nothing (#3840).

    Raises:
        MapPackError: The pack cannot be fetched, installed or mounted
            (PackAccessError too).
    """
    if not paths.pack:
        return
    # Lazily: only a config naming a pack needs the run's helper.
    from autoware_carla_scenario.examples.run import (  # noqa: PLC0415
        build_map_pack,
    )

    pack = build_map_pack(OmegaConf.create({}), paths)
    if pack is None:  # pragma: no cover -- paths.pack is set
        return
    logger.info("Deploying the content pack %s ...", pack.reference)
    pack.deploy(host, port, paths.name, timeout=timeout)


def _load_world(
    client: carla.Client,
    paths: MapPaths,
    *,
    host: str = "localhost",
    port: int = 2000,
    timeout: float = 10.0,
) -> carla.World:
    """Load the map in CARLA the way the runner does.

    A map from a content pack (``map.pack``) has its pack mounted on the
    server at *host*:*port* first (:func:`_deploy_pack`), as
    ``ScenarioQueue`` mounts it.  With ``map.overwrite_xodr`` the OpenDRIVE
    is installed into the CARLA asset first
    (``ScenarioRunner.load_map_by_overwriting_xodr``); otherwise the map is
    loaded by name with the road network CARLA ships
    (``ScenarioRunner.load_map_by_name``).

    Args:
        client: The client connected to *host*:*port*.
        paths: The resolved map (:func:`_resolve_map_config`).
        host: The CARLA server's host, which a pack is mounted on.
        port: The CARLA server's port.
        timeout: The client timeout for mounting the pack, in seconds.

    Raises:
        MapConfigError: If the OpenDRIVE is to be installed and the
            ``<MAP_NAME>_PATH`` variable naming its destination is not set.
        MapPackError: If the map's content pack cannot be mounted.
    """
    _deploy_pack(paths, host, port, timeout)
    install = paths.install_xodr
    if paths.overwrite_xodr and install is not None:
        env_var = map_asset_env_var(paths.name)
        dest = map_asset_path(paths.name)
        if dest is None:
            raise MapConfigError(
                f"map.overwrite_xodr is set but {env_var} is not; set it to the "
                f"internal .xodr file of {paths.name} inside the CARLA installation"
            )
        logger.info("Overwriting CARLA XODR: %s -> %s", install, dest)
        install_xodr(install, dest)
    logger.info("Loading CARLA map %s ...", paths.name)
    return client.load_world(paths.name)


def _opendrive_for(paths: MapPaths, world: carla.World) -> Path:
    """Return the OpenDRIVE to read geometry from, once *world* is loaded.

    The configured (or shipped) file when there is one; otherwise the one
    read back out of CARLA into the map cache, written from *world* the first
    time -- what ``ScenarioQueue`` does for a map that carries no OpenDRIVE.
    """
    if paths.install_xodr is not None:
        return paths.install_xodr
    destination = paths.opendrive_path
    if destination is None:  # _resolve_map_config refuses such a config
        raise MapConfigError(f"{paths.name}: no OpenDRIVE to read")
    if destination.is_file():
        return destination
    written = capture_opendrive(world, destination, paths.name)
    logger.info("Wrote the town's OpenDRIVE to %s", written)
    return written


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _fail(message: str) -> NoReturn:
    """Print *message* as one line on stderr and exit with status 1."""
    print(f"detect-no-3d-model: error: {message}", file=sys.stderr)
    sys.exit(1)


def _build_parser() -> argparse.ArgumentParser:
    """Return the ``detect-no-3d-model`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="detect-no-3d-model",
        description=(
            "Detect lanelets without a matching 3D model in CARLA and "
            "write the IDs to a map configuration YAML file.  "
            "The map files are resolved from the config's map settings "
            "(lanelet2_path, xodr_path, directory, source, pack) as "
            "`uv run scenario` resolves them."
        ),
    )
    parser.add_argument(
        "yaml_path",
        type=Path,
        help=(
            "Path to the map configuration YAML (e.g. autoware_carla_scenario/"
            "src/autoware_carla_scenario/examples/conf/map/nishishinjuku.yaml)"
        ),
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="CARLA server hostname (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=port,
        default=2000,
        help="CARLA server port, 1-65535 (default: 2000)",
    )
    parser.add_argument(
        "--ray-upper",
        type=float,
        default=DEFAULT_RAY_DISTANCE_UPPER,
        help=(
            "Ray search range above z estimate in metres, as the runner's "
            "entity.ground_projection_ray_distance_upper; non-negative, and "
            "with --ray-lower a positive length (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--ray-lower",
        type=float,
        default=DEFAULT_RAY_DISTANCE_LOWER,
        help=(
            "Ray search range below z estimate in metres, as the runner's "
            "entity.ground_projection_ray_distance_lower; non-negative "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="CARLA client timeout in seconds, positive (default: 10.0)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    return parser


def _check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a ray or timeout the detection cannot run with, by
    ``parser.error`` (exit 2), before CARLA is connected to or the YAML read.

    A ray of no length, or a negative or non-finite one, hits nothing: every
    lanelet would be flagged and written to the YAML (#1416).
    """
    try:
        check_ray_distances(
            args.ray_upper, args.ray_lower, "--ray-upper", "--ray-lower"
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        parser.error(f"--timeout must be positive and finite, got {args.timeout}")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for detecting lanelets without a CARLA 3D model.

    Ctrl-C prints one line, not a traceback, and exits 130 (#2333).
    """
    try:
        _main(argv)
    except KeyboardInterrupt:
        print("detect-no-3d-model: interrupted", file=sys.stderr)  # noqa: T201
        sys.exit(130)


def _main(argv: Sequence[str] | None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _check_args(parser, args)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # ------------------------------------------------------------------
    # Resolve the map files from the YAML, before connecting to CARLA
    # ------------------------------------------------------------------
    if not args.yaml_path.is_file():
        _fail(f"YAML config not found: {args.yaml_path}")
    try:
        paths = _resolve_map_config(args.yaml_path)
    except MapConfigError as exc:
        _fail(str(exc))
    lanelet2_path = paths.lanelet2_path
    assert lanelet2_path is not None  # _resolve_map_config checked it
    logger.info("Map name: %s", paths.name)
    logger.info("XODR:     %s", paths.install_xodr or paths.opendrive_path)
    logger.info("Lanelet2: %s", lanelet2_path)

    # ------------------------------------------------------------------
    # Connect to CARLA and load the map
    # ------------------------------------------------------------------
    logger.info("Connecting to CARLA at %s:%d ...", args.host, args.port)
    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    try:
        version = client.get_server_version()
        logger.info("Connected to CARLA server version %s", version)
    except RuntimeError as exc:
        _fail(f"cannot connect to the CARLA server: {_one_line(exc)}")

    try:
        world = _load_world(
            client, paths, host=args.host, port=args.port, timeout=args.timeout
        )
        xodr_path = _opendrive_for(paths, world)
    except MapConfigError as exc:
        _fail(str(exc))
    except (OSError, RuntimeError) as exc:
        _fail(f"cannot load CARLA map {paths.name}: {_one_line(exc)}")

    # ------------------------------------------------------------------
    # Initialize MapManager (loads lanelet2, computes mgrs_offset & z_offset)
    # ------------------------------------------------------------------
    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(
        xodr_path=xodr_path,
        lanelet2_path=lanelet2_path,
        carla_world=world,
        projector_type=paths.projector_type,
    )
    logger.info(
        "Loaded Lanelet2 map with %d lanelets",
        len(mm.lanelet_map.laneletLayer),
    )
    logger.info("MGRS offset: (%.4f, %.4f)", mm.mgrs_offset[0], mm.mgrs_offset[1])
    logger.info("z_offset: %.4f", mm.z_offset)

    # ------------------------------------------------------------------
    # Detect lanelets without 3D model
    # ------------------------------------------------------------------
    no_model_ids = detect_no_3d_model_lanelets(
        world=world,
        lanelet_map=mm.lanelet_map,
        mgrs_offset=mm.mgrs_offset,
        z_offset=mm.z_offset,
        ray_distance_upper=args.ray_upper,
        ray_distance_lower=args.ray_lower,
    )

    total = len(mm.lanelet_map.laneletLayer)
    logger.info(
        "Detection complete: %d / %d lanelets have no 3D model",
        len(no_model_ids),
        total,
    )
    if no_model_ids:
        logger.info("Lanelet IDs without 3D model: %s", no_model_ids)

    # ------------------------------------------------------------------
    # Update YAML config
    # ------------------------------------------------------------------
    _write_detected_ids(args.yaml_path, no_model_ids)


def _write_detected_ids(yaml_path: Path, lanelet_ids: list[int]) -> None:
    """Write *lanelet_ids* into *yaml_path*, or say how to do it by hand.

    Runs after the long ray-cast pass, so a failure must not be a
    traceback that loses the result: whether the edit was refused
    (:class:`YamlUpdateError`) or the file could not be read or written
    (``OSError``: a read-only filesystem, an unreadable file, a directory
    and file that are both unwritable, a write in place that failed half
    way), the detected IDs are printed and the process exits with status 1.
    """
    try:
        _update_yaml(yaml_path, lanelet_ids)
    except YamlUpdateError as exc:
        logger.error("%s; the file was not changed", exc)
        logger.error("Set %s by hand to: %s", NO_3D_MODEL_KEY, lanelet_ids)
        sys.exit(1)
    except _PartialWriteError as exc:
        logger.error(
            "%s; the file may have been left incomplete",
            _describe_os_error(yaml_path, exc),
        )
        logger.error("Set %s by hand to: %s", NO_3D_MODEL_KEY, lanelet_ids)
        sys.exit(1)
    except OSError as exc:
        logger.error("%s; the file was not changed", _describe_os_error(yaml_path, exc))
        logger.error("Set %s by hand to: %s", NO_3D_MODEL_KEY, lanelet_ids)
        sys.exit(1)
    logger.info("Updated %s with %d lanelet IDs", yaml_path, len(lanelet_ids))


if __name__ == "__main__":
    main()
