"""The names of a map set's files, and the id a map set is written under.

What :mod:`.hdmap_export` writes and reads that needs neither roadgen nor the
file system: the file names a set holds, where each format is written, and
:func:`map_id_for`. :mod:`.hdmap_export` re-exports every name here.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..utils.cache_dir import user_cache_dir

__all__ = [
    "CROSSWALKS_FILE",
    "IR_FILE",
    "MANIFEST_FILE",
    "MAP_FORMATS",
    "PROJECTOR_FILE",
    "READ_FILE",
    "READ_TRACE_FILE",
    "SOURCE_FILE",
    "STOP_LINES_FILE",
    "converted_by_another_roadgen",
    "default_map_dir",
    "file_digest",
    "map_id_for",
    "read_json",
    "read_manifest",
]

#: The file listing what a map set holds; written last, so a set without it is
#: incomplete.
MANIFEST_FILE = "manifest.json"
SOURCE_FILE = "map.xodr"
IR_FILE = "map.ir.json"
#: What roadgen actually read: the source with CARLA's departures fixed. Kept,
#: because the read trace names it and records its digest.
READ_FILE = "map.roadgen.xodr"
READ_TRACE_FILE = "map.roadgen.xodr.read.trace.json"
#: The projection a given Lanelet2 map is read with, copied when it sits beside it.
PROJECTOR_FILE = "map_projector_info.yaml"
#: The stop lines no traffic light governs, in the ``local`` frame, written
#: beside the set's formats by a run (:mod:`.stop_signs`) and listed in the
#: manifest's ``"stop_lines"`` with its version: not one of the formats, as it
#: is read off the run's own Lanelet2 map.
STOP_LINES_FILE = "stop_lines.json"
#: The crosswalks (Lanelet2 ``subtype=crosswalk`` lanelets), in the ``local``
#: frame, written beside the set's formats by a run (:mod:`.crosswalks`) and
#: listed in the manifest's ``"crosswalks"`` with its version, as
#: :data:`STOP_LINES_FILE` is.
CROSSWALKS_FILE = "crosswalks.json"

#: Where each format is written, relative to the set's directory.
MAP_FORMATS: Dict[str, str] = {
    "lanelet2": "lanelet2_map.osm",
    "opendrive": "roadgen.xodr",
    "osm": "openstreetmap.osm",
    "clipgt": "clipgt",
    # A CommonRoad 2020a scenario: the lanelets, signs, lights and
    # intersections, with the planning problem its schema requires.
    "commonroad": "commonroad.xml",
    # The run's Lanelet2 map as a tier4/T4Scene MapResource, for a policy
    # reading T4Scenes (``driver.t4_scene``); never converted by roadgen.
    "t4": "t4_map.pb",
}


def read_json(path: Path) -> Any:
    """The JSON document at ``path``; ``None`` if it cannot be read or parsed."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_manifest(directory: Path) -> Dict[str, Any]:
    """The manifest of the complete set in ``directory``; empty if there is none."""
    manifest = read_json(directory / MANIFEST_FILE)
    return manifest if isinstance(manifest, dict) else {}


def file_digest(path: Path) -> bytes:
    """The SHA-256 of the file at ``path``, read 1 MiB at a time: a map file
    can be large, and is never held whole for this."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.digest()


def default_map_dir() -> Path:
    """Where the map sets go when ``driver.map_dir`` is unset:
    ``$XDG_CACHE_HOME/autoware_carla_scenario/driver_maps``, or under
    ``~/.cache`` without an absolute one (:func:`.user_cache_dir`).

    Per user and kept between runs, so a map is converted once and every later
    run reuses its set (:func:`.export_map`).

    Raises:
        RuntimeError: With no home directory and no absolute
            ``XDG_CACHE_HOME`` (``Path.home()``'s error).
    """
    return user_cache_dir() / "autoware_carla_scenario" / "driver_maps"


def map_id_for(
    map_name: str, opendrive: str, provided: Optional[Mapping[str, bytes]] = None
) -> str:
    """``<map name>-<first 12 hex digits of a SHA-256 of the map's content>``.

    The content is the OpenDRIVE, and with ``provided`` -- format name to the
    SHA-256 of a file given rather than converted, and ``<format>:projector``
    to that of the projector copied in beside it -- those digests too; without
    it the id digests the OpenDRIVE alone. Either way the id names the map's
    content, so a driver holding an older copy of a map with the same name (or
    one given another Lanelet2 file) cannot mistake it for this one.
    """
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", map_name.rsplit("/", 1)[-1]) or "map"
    digest = hashlib.sha256(opendrive.encode())
    # An explicit branch rather than ``provided or {}``: an empty mapping and
    # None both add nothing.
    entries: List[Tuple[str, bytes]] = []
    if provided is not None:
        entries = sorted(provided.items())
    for format_name, file_digest in entries:
        digest.update(b"\0" + format_name.encode() + b"\0" + file_digest)
    return f"{name}-{digest.hexdigest()[:12]}"


def converted_by_another_roadgen(set_version: str, installed_version: str) -> bool:
    """Whether the formats a set's roadgen ``set_version`` converted (its
    manifest's ``roadgen_version``) are to be converted again by the installed
    roadgen ``installed_version``: whenever the two differ (#2446).

    :func:`map_id_for` digests the inputs only, so a set converted by an older
    roadgen keeps its id; its converted formats count as missing instead, and
    the set is written again under that id. The formats given rather than
    converted are another matter: their files are the input.
    """
    return set_version != installed_version
