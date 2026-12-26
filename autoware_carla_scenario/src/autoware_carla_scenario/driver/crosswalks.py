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
from the kerb -- join their first points and their last.  A map often draws
a crosswalk past the kerb, onto the pavement: each also says which stretch of
it lies over the road (``road_m``, :func:`road_stretch`), where a pedestrian
is crossing -- over any road lanelet of the map, a junction's included, not
only the route's.

The run's map, not the set's, for the reasons :mod:`.stop_signs` gives; the
file holds a key, a digest of that map's content and the run's offset
(:func:`crosswalks_key`), and a run finding the file with its own key leaves
it as it is.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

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
    "road_stretch",
    "write_crosswalks",
]

#: The version of :data:`~.hdmap_files.CROSSWALKS_FILE`'s layout, which the
#: manifest's ``"crosswalks"`` entry repeats (the policy reads the file's).
CROSSWALKS_VERSION = 1

#: A crosswalk: its lanelet id, its left and right bounds, ``(x, y)`` points
#: in the Lanelet2 map's frame, and the stretch of it over the road
#: (:func:`road_stretch`), ``None`` when none is.
MapCrosswalk = Tuple[
    int,
    Tuple[Tuple[float, float], ...],
    Tuple[Tuple[float, float], ...],
    Optional[Tuple[float, float]],
]

#: How finely, m, a crosswalk's centreline is walked for where it is over
#: the road.
_SAMPLE_M = 0.2


def crosswalks_key(map_digest: str, offset: Tuple[float, float]) -> str:
    """What the file is written from: the Lanelet2 map whose content's
    SHA-256 is *map_digest* (hex), moved by *offset*, in this version's
    layout."""
    ox, oy = offset
    text = (
        f"crosswalks\0{CROSSWALKS_VERSION}\0road_m\0{map_digest}"
        f"\0{float(ox)!r}\0{float(oy)!r}"
    )
    return hashlib.sha256(text.encode()).hexdigest()


def _in_polygon(x: float, y: float, polygon: Sequence[Tuple[float, float]]) -> bool:
    """Even-odd rule."""
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        (xi, yi), (xj, yj) = polygon[i], polygon[j]
        if (yi > y) != (yj > y) and x < xi + (y - yi) * (xj - xi) / (yj - yi):
            inside = not inside
        j = i
    return inside


def _resampled(
    points: Sequence[Tuple[float, float]], n: int
) -> List[Tuple[float, float]]:
    """*points*, a polyline, as *n* points evenly along its length."""
    arc = [0.0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        arc.append(arc[-1] + math.hypot(x1 - x0, y1 - y0))
    out = []
    j = 0
    for k in range(n):
        s = arc[-1] * k / (n - 1)
        while j < len(arc) - 2 and arc[j + 1] < s:
            j += 1
        span = arc[j + 1] - arc[j]
        t = 0.0 if span <= 0.0 else (s - arc[j]) / span
        (x0, y0), (x1, y1) = points[j], points[j + 1]
        out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


#: A road lanelet as :func:`road_stretch` reads it: its box ``(min x, min y,
#: max x, max y)`` and its outline.
RoadOutline = Tuple[Tuple[float, float, float, float], List[Tuple[float, float]]]


def road_stretch(
    left: Sequence[Tuple[float, float]],
    right: Sequence[Tuple[float, float]],
    roads: Sequence[RoadOutline],
) -> Optional[Tuple[float, float]]:
    """The stretch of the crosswalk between *left* and *right* that lies over
    the road: from the first to the last point of its centreline (walked
    every :data:`_SAMPLE_M`) in any of *roads*, as distances along the
    crosswalk from the middle of its first end towards the middle of its
    last; ``None`` when no point is."""
    (l0, r0), (l1, r1) = (left[0], right[0]), (left[-1], right[-1])
    ax, ay = 0.5 * (l0[0] + r0[0]), 0.5 * (l0[1] + r0[1])
    bx, by = 0.5 * (l1[0] + r1[0]), 0.5 * (l1[1] + r1[1])
    length = math.hypot(bx - ax, by - ay)
    if not length > 0.0:
        return None
    ux, uy = (bx - ax) / length, (by - ay) / length
    n = max(2, int(math.ceil(length / _SAMPLE_M)) + 1)
    centre = [
        (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        for a, b in zip(_resampled(left, n), _resampled(right, n))
    ]
    xs = [p[0] for p in centre]
    ys = [p[1] for p in centre]
    near = [
        outline
        for (x0, y0, x1, y1), outline in roads
        if x0 <= max(xs) and min(xs) <= x1 and y0 <= max(ys) and min(ys) <= y1
    ]
    over = [
        (x - ax) * ux + (y - ay) * uy
        for x, y in centre
        if any(_in_polygon(x, y, outline) for outline in near)
    ]
    if not over:
        return None
    return (max(0.0, min(over)), min(length, max(over)))


def map_crosswalks(features: "MapFeatures") -> List[MapCrosswalk]:
    """Every crosswalk of *features*' map, by lanelet id, with the stretch of
    it over any road lanelet of the map (:meth:`MapFeatures.is_road`: a
    junction's too, whether the route takes it or not)."""
    from ..route.geometry import MapFeatures, lanelet_outline  # noqa: PLC0415

    roads: List[RoadOutline] = []
    for lanelet in features.map.laneletLayer:
        if MapFeatures.is_road(lanelet):
            outline = lanelet_outline(lanelet)
            if len(outline) >= 3:
                xs = [p[0] for p in outline]
                ys = [p[1] for p in outline]
                roads.append(((min(xs), min(ys), max(xs), max(ys)), outline))
    found: List[MapCrosswalk] = []
    for lanelet in features.map.laneletLayer:
        if not MapFeatures.is_crosswalk(lanelet):
            continue
        left = tuple((float(p.x), float(p.y)) for p in lanelet.leftBound)
        right = tuple((float(p.x), float(p.y)) for p in lanelet.rightBound)
        if len(left) >= 2 and len(right) >= 2:
            road = road_stretch(left, right, roads)
            found.append((int(lanelet.id), left, right, road))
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
            {
                "id": lanelet_id,
                "left": local(left),
                "right": local(right),
                # Along the crosswalk, so the same in either frame.
                **({} if road is None else {"road_m": [road[0], road[1]]}),
            }
            for lanelet_id, left, right, road in crosswalks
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
