"""The crosswalks of the run's map, written into the map set for the policy.

As :mod:`.stop_signs` does for the stop lines no traffic light governs: the
wire (``carla_driver.v0``, carla_driver_interface's, which this repository
does not change) carries the pedestrians, as actors, but nothing of where a
crosswalk is.  A crosswalk is static, though, as the map is, and a policy
reads the map from the map set (:mod:`.hdmap_export`).  So a run writes the
crosswalks of its own Lanelet2 map beside the set's formats, as
:data:`~.hdmap_files.CROSSWALKS_FILE`, in the ``local`` frame the policy
plans in, and lists the file and its version in the set's manifest
(``"crosswalks"``); the policy finds the crosswalks its route crosses and
gives way to a pedestrian at one (stl_driver's ``yield_at_crosswalk``,
``stl_driver/docs/RULES.md``).

Every lanelet of subtype ``crosswalk`` is listed
(:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.is_crosswalk`),
by id, with its two bounds as the map draws them: they run the way a
pedestrian walks across, so the crosswalk's ends -- where one steps onto it
from the kerb -- join their first points and their last.

The run's map, not the set's, for the reasons :mod:`.stop_signs` gives; the
file holds a key, a digest of that map's content and the run's offset
(:func:`crosswalks_key`), and a run finding the file with its own key leaves
it as it is.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

from ..atomic_file import write_text_atomically
from .hdmap_files import CROSSWALKS_FILE, MANIFEST_FILE, read_json, read_manifest

if TYPE_CHECKING:
    from ..route.geometry import MapFeatures

logger = logging.getLogger(__name__)

__all__ = [
    "CROSSWALKS_VERSION",
    "MapCrosswalk",
    "crosswalks_document",
    "crosswalks_key",
    "map_crosswalks",
    "write_crosswalks",
]

#: The version of :data:`~.hdmap_files.CROSSWALKS_FILE`'s layout, which the
#: manifest's ``"crosswalks"`` entry repeats (the policy reads the file's).
CROSSWALKS_VERSION = 1

#: A crosswalk: its lanelet id and its left and right bounds, ``(x, y)``
#: points in the Lanelet2 map's frame.
MapCrosswalk = Tuple[
    int, Tuple[Tuple[float, float], ...], Tuple[Tuple[float, float], ...]
]


def crosswalks_key(map_digest: str, offset: Tuple[float, float]) -> str:
    """What the file is written from: the Lanelet2 map whose content's
    SHA-256 is *map_digest* (hex), moved by *offset*, in this version's
    layout."""
    ox, oy = offset
    text = (
        f"crosswalks\0{CROSSWALKS_VERSION}\0{map_digest}\0{float(ox)!r}\0{float(oy)!r}"
    )
    return hashlib.sha256(text.encode()).hexdigest()


def map_crosswalks(features: "MapFeatures") -> List[MapCrosswalk]:
    """Every crosswalk of *features*' map, by lanelet id."""
    from ..route.geometry import MapFeatures  # noqa: PLC0415 -- lanelet2

    found: List[MapCrosswalk] = []
    for lanelet in features.map.laneletLayer:
        if not MapFeatures.is_crosswalk(lanelet):
            continue
        left = tuple((float(p.x), float(p.y)) for p in lanelet.leftBound)
        right = tuple((float(p.x), float(p.y)) for p in lanelet.rightBound)
        if len(left) >= 2 and len(right) >= 2:
            found.append((int(lanelet.id), left, right))
    found.sort(key=lambda crosswalk: crosswalk[0])
    return found


def crosswalks_document(
    crosswalks: Sequence[MapCrosswalk], offset: Tuple[float, float], key: str
) -> Dict[str, Any]:
    """*crosswalks*, in the Lanelet2 map's frame, as the file holds them: in
    the ``local`` frame, the map's less *offset* (the run's ``mgrs_offset``)."""
    ox, oy = offset

    def local(points: Sequence[Tuple[float, float]]) -> List[List[float]]:
        return [[x - ox, y - oy] for x, y in points]

    return {
        "version": CROSSWALKS_VERSION,
        "frame": "local",
        "key": key,
        "crosswalks": [
            {"id": lanelet_id, "left": local(left), "right": local(right)}
            for lanelet_id, left, right in crosswalks
        ],
    }


def write_crosswalks(
    directory: Path,
    features: "MapFeatures",
    offset: Tuple[float, float],
    map_digest: str,
) -> bool:
    """Write the crosswalks of *features*' map, whose file's SHA-256 is
    *map_digest*, into the map set at *directory*, and list the file in the
    set's manifest.

    Each is written only when it does not already hold this: returns whether
    the crosswalk file was.  A map without any writes an empty list, so a
    policy reads that there are none.  A directory without a manifest is no
    map set, and gets the file alone.
    """
    directory = Path(directory)
    key = crosswalks_key(map_digest, offset)
    path = directory / CROSSWALKS_FILE
    held = read_json(path)
    written = not (
        isinstance(held, dict)
        and held.get("version") == CROSSWALKS_VERSION
        and held.get("key") == key
    )
    if written:
        crosswalks = map_crosswalks(features)
        write_text_atomically(
            path,
            json.dumps(crosswalks_document(crosswalks, offset, key), indent=1) + "\n",
        )
        logger.info("wrote %d crosswalk(s) to %s", len(crosswalks), path)
    _list_in_manifest(directory, key)
    return written


def _list_in_manifest(directory: Path, key: str) -> None:
    """Name the crosswalk file, its version and key in the manifest of the set
    at *directory*, unless it already does: after the file, so the manifest
    never names one not there."""
    manifest = read_manifest(directory)
    if not manifest:
        return
    entry = {"path": CROSSWALKS_FILE, "version": CROSSWALKS_VERSION, "key": key}
    if manifest.get("crosswalks") == entry:
        return
    manifest["crosswalks"] = entry
    write_text_atomically(directory / MANIFEST_FILE, json.dumps(manifest, indent=1))
