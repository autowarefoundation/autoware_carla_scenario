"""roadgen's trace between a run's OpenDRIVE and its Lanelet2 map.

Where roadgen wrote one of the two maps from the other, it recorded which
element of one each element of the other became: a road's lanes the lanelets,
a signal the traffic light's linestring, a controller the regulatory element.
:func:`map_trace` finds that record for the two files a run loads, so a CARLA
light (an OpenDRIVE signal, ``get_opendrive_id()``) is bound to the regulatory
elements that show it by what roadgen wrote, not by where its stop waypoints
happen to lie.  Two layouts carry one:

* A Lanelet2 map roadgen converted from the OpenDRIVE
  (:func:`~.derived_lanelet2.lanelet2_from_opendrive`, a driver's map set,
  :func:`~..driver.hdmap_export.export_map`): the set holds the IR dump, the
  OpenDRIVE's read trace and the Lanelet2 export's trace, and a copy of the
  OpenDRIVE it read.
* An OpenDRIVE roadgen converted from the Lanelet2 map, with its export trace
  beside it (``<file>.xodr.trace.json``: :func:`~.derived_opendrive.opendrive_from_lanelet2`,
  or ``roadgen`` run by hand).  The other half -- which IR element each
  lanelet, linestring and regulatory element became -- is read off the
  Lanelet2 map by roadgen once and kept under the map cache's ``.derived``
  directory (:func:`lanelet2_read_trace`); :meth:`roadgen.Trace.load` refuses
  the pair unless both describe the same IR, so an OpenDRIVE written from
  another map, or by another roadgen, is not traced.

Anything else (CARLA's own OpenDRIVE beside a Lanelet2 map drawn for it, a map
with ``Controller_TL_<id>`` names) has no trace: :func:`map_trace` is then
``None``, and the callers fall back on the names and the geometry.

roadgen is imported on use; without it there is no trace.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .cache import DERIVED_SUBDIR, map_root

if TYPE_CHECKING:
    import roadgen

logger = logging.getLogger(__name__)

__all__ = [
    "EXPORT_TRACE_SUFFIX",
    "lanelet2_read_trace",
    "lanelet2_trace_dir",
    "map_trace",
]

#: What roadgen names the trace of a file it exported, after the file.
EXPORT_TRACE_SUFFIX = ".trace.json"

#: The IR dump and the read trace of a Lanelet2 map, in its directory under
#: :func:`lanelet2_trace_dir`.
_IR_FILE = "map.ir.json"
_READ_TRACE_FILE = "lanelet2_map.osm.read.trace.json"


def lanelet2_trace_dir() -> Path:
    """Where the read traces of Lanelet2 maps are kept, one directory each."""
    return map_root() / DERIVED_SUBDIR / "lanelet2_read_trace"


def _roadgen_version() -> str:
    try:
        return version("roadgen")
    except PackageNotFoundError:
        return ""


def _digest(path: Path) -> str:
    from ..driver.hdmap_files import file_digest  # noqa: PLC0415

    return file_digest(path).hex()


def lanelet2_read_trace(lanelet2_path: Path) -> Optional[tuple[Path, Path]]:
    """The IR dump and the read trace of the Lanelet2 map *lanelet2_path*:
    which IR element each of its lanelets, linestrings and regulatory
    elements became when roadgen reads it.  Read once per map content and
    roadgen version, under :func:`lanelet2_trace_dir`; ``None`` without
    roadgen, or when roadgen cannot read the map."""
    installed = _roadgen_version()
    if not installed:
        return None
    key = hashlib.sha256(
        f"{_digest(lanelet2_path)}\0{installed}".encode("utf-8")
    ).hexdigest()[:16]
    target = lanelet2_trace_dir() / key
    ir, read = target / _IR_FILE, target / _READ_TRACE_FILE
    if ir.is_file() and read.is_file():
        return ir, read
    import roadgen  # noqa: PLC0415

    try:
        converted = roadgen.read_lanelet2(str(lanelet2_path))
    except ValueError as error:
        logger.info("roadgen cannot read %s for its trace: %s", lanelet2_path, error)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written whole into a scratch directory and renamed into place: a reader
    # finds both files or neither, whatever other process writes meanwhile.
    scratch = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{key}."))
    try:
        converted.export_ir(str(scratch / _IR_FILE))
        converted.write_read_trace(str(scratch / _READ_TRACE_FILE))
        try:
            scratch.rename(target)
        except OSError:
            if not (ir.is_file() and read.is_file()):
                raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return ir, read


def _set_trace(lanelet2_path: Path, xodr_path: Path) -> Optional[tuple[Path, ...]]:
    """The IR, read trace and Lanelet2 trace of the map set *lanelet2_path*
    is in, when roadgen converted it from the OpenDRIVE *xodr_path*."""
    from ..driver.hdmap_files import (  # noqa: PLC0415
        SOURCE_FILE,
        read_manifest,
    )

    directory = lanelet2_path.parent
    manifest = read_manifest(directory)
    entry = (manifest.get("formats") or {}).get("lanelet2") or {}
    if (
        not manifest.get("roadgen_version")
        or entry.get("provided")
        or entry.get("path") != lanelet2_path.name
        or not entry.get("trace")
    ):
        return None
    files = (
        directory / str(manifest.get("ir")),
        directory / str(manifest.get("read_trace")),
        directory / str(entry["trace"]),
    )
    source = directory / str(manifest.get("source") or SOURCE_FILE)
    if not all(path.is_file() for path in (*files, source)):
        return None
    if _digest(source) != _digest(xodr_path):
        return None  # converted from another OpenDRIVE
    return files


def map_trace(lanelet2_path: Path, xodr_path: Path) -> Optional[roadgen.Trace]:
    """roadgen's trace between the Lanelet2 map *lanelet2_path* and the
    OpenDRIVE *xodr_path*, when roadgen wrote one from the other (the module
    docstring); ``None`` otherwise, or without roadgen."""
    if not _roadgen_version():
        return None
    import roadgen  # noqa: PLC0415

    lanelet2_path, xodr_path = Path(lanelet2_path), Path(xodr_path)
    files = _set_trace(lanelet2_path, xodr_path)
    if files is None:
        exported = xodr_path.with_name(xodr_path.name + EXPORT_TRACE_SUFFIX)
        if not exported.is_file():
            return None
        read = lanelet2_read_trace(lanelet2_path)
        if read is None:
            return None
        files = (*read, exported)
    try:
        # The files are the cache's own, or roadgen's beside a map: the
        # content digests above tie them to the maps, and a file they name
        # need not be where it was when it was written (a scratch directory,
        # another machine's path).  Loading still refuses traces of two IRs.
        return roadgen.Trace.load(*(str(path) for path in files), check_files=False)
    except ValueError as error:
        logger.info(
            "No roadgen trace between %s and %s: %s",
            lanelet2_path.name,
            xodr_path.name,
            error,
        )
        return None
