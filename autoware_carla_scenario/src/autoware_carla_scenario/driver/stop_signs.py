"""The stop lines no traffic light governs, written into the map set for the policy.

The wire carries the light that governs the ego and where its stop line is
(``CarlaRendererData.ego_traffic_light``, :mod:`.stop_lines`), and nothing of a
stop sign: ``carla_driver.v0`` comes from carla_driver_interface, which has no
field for one, and this repository cannot add one.  A stop sign is static,
though, as the map is, and a policy reads the map from the map set
(:mod:`.hdmap_export`).  So a run writes the stop lines of its own Lanelet2 map
beside the set's formats, as :data:`~.hdmap_files.STOP_LINES_FILE`, in the
``local`` frame the policy plans in, and lists the file and its version in the
set's manifest (``"stop_lines"``); the policy finds where its route crosses one
on a lanelet the line lies across (stl_driver's ``stop_at_stop_line``,
``stl_driver/docs/RULES.md``).

Which lines are listed is the map's stop-line index's answer
(:func:`~autoware_carla_scenario.route.geometry.unsignalled_stop_lines`), the
one route search reads: the lines a vehicle stops at that no traffic light
governs, a stop sign's and a road marking's
(:data:`~autoware_carla_scenario.route.stop_index.UNSIGNALISED_KINDS`), each
with its kind and the lanelets it lies across (their outlines and the way each
runs there), a junction's own lines past its entry left out.  Never a traffic
light's; never a detection area's, which a vehicle stops at only for an
obstacle in the area (the collision rules already keep clear of one); and
never a ``stop_line`` line string nothing refers to -- Autoware does not stop
there either.  So the policy stops at every line listed: which lines are
stopped at is said here, once.

The run's map, not the set's: a set converted from OpenDRIVE has no stop
signs of its own, and a given one may carry no ``local_x``/``local_y``.  The
file holds a key, a digest of that map's content and the run's offset
(:func:`stop_lines_key`); a run finding the file with its own key leaves it
as it is, and writes it whole (:func:`~..atomic_file.write_text_atomically`)
otherwise.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

from ..atomic_file import write_text_atomically
from .hdmap_files import MANIFEST_FILE, STOP_LINES_FILE, read_json, read_manifest

if TYPE_CHECKING:
    from ..route.geometry import MapFeatures, UnsignalledStopLine

logger = logging.getLogger(__name__)

__all__ = [
    "STOP_LINES_VERSION",
    "stop_lines_document",
    "stop_lines_key",
    "write_stop_lines",
]

#: The version of :data:`~.hdmap_files.STOP_LINES_FILE`'s layout, which the
#: manifest's ``"stop_lines"`` entry repeats (the policy reads the file's):
#: 3 lists only the lines a vehicle stops at; 2 listed a detection area's too;
#: 1 had a heading per line, and no manifest entry.
STOP_LINES_VERSION = 3


def stop_lines_key(map_digest: str, offset: Tuple[float, float]) -> str:
    """What the file is written from: the Lanelet2 map whose content's
    SHA-256 is *map_digest* (hex), moved by *offset*, in this version's
    layout."""
    ox, oy = offset
    text = f"{STOP_LINES_VERSION}\0{map_digest}\0{float(ox)!r}\0{float(oy)!r}"
    return hashlib.sha256(text.encode()).hexdigest()


def stop_lines_document(
    lines: Sequence["UnsignalledStopLine"], offset: Tuple[float, float], key: str
) -> Dict[str, Any]:
    """*lines*, in the Lanelet2 map's frame, as the file holds them: in the
    ``local`` frame, the map's less *offset* (the run's ``mgrs_offset``:
    ``local = lanelet2 - offset``, as CARLA's ``x`` and its ``-y`` are)."""
    ox, oy = offset

    def local(points: Sequence[Tuple[float, float]]) -> List[List[float]]:
        return [[x - ox, y - oy] for x, y in points]

    return {
        "version": STOP_LINES_VERSION,
        "frame": "local",
        "key": key,
        "stop_lines": [
            {
                "kind": line.kind,
                "element_id": line.element_id,
                "line_id": line.line_id,
                "points": local(line.points),
                "lanelets": [
                    {
                        "id": lanelet.lanelet_id,
                        "s": lanelet.s,
                        "outline": local(lanelet.outline),
                        "heading_rad": lanelet.heading_rad,
                    }
                    for lanelet in line.lanelets
                ],
            }
            for line in lines
        ],
    }


def write_stop_lines(
    directory: Path,
    features: "MapFeatures",
    offset: Tuple[float, float],
    map_digest: str,
) -> bool:
    """Write the stop lines of *features*' map, whose file's SHA-256 is
    *map_digest*, into the map set at *directory*, and list the file in the
    set's manifest.

    Each is written only when it does not already hold this: returns whether
    the stop-line file was.  A map without any lines writes an empty list, so
    a policy reads that there are none.  A directory without a manifest is no
    map set, and gets the file alone.
    """
    from ..route.geometry import unsignalled_stop_lines  # noqa: PLC0415 -- lanelet2

    directory = Path(directory)
    key = stop_lines_key(map_digest, offset)
    path = directory / STOP_LINES_FILE
    held = read_json(path)
    written = not (
        isinstance(held, dict)
        and held.get("version") == STOP_LINES_VERSION
        and held.get("key") == key
    )
    if written:
        lines = unsignalled_stop_lines(features)
        write_text_atomically(
            path, json.dumps(stop_lines_document(lines, offset, key), indent=1) + "\n"
        )
        logger.info(
            "wrote %d stop line(s) no traffic light governs to %s", len(lines), path
        )
    _list_in_manifest(directory, key)
    return written


def _list_in_manifest(directory: Path, key: str) -> None:
    """Name the stop-line file, its version and key in the manifest of the set
    at *directory*, unless it already does: after the file, so the manifest
    never names one not there."""
    manifest = read_manifest(directory)
    if not manifest:
        return
    entry = {"path": STOP_LINES_FILE, "version": STOP_LINES_VERSION, "key": key}
    if manifest.get("stop_lines") == entry:
        return
    manifest["stop_lines"] = entry
    write_text_atomically(directory / MANIFEST_FILE, json.dumps(manifest, indent=1))
