"""An OpenDRIVE map for a map that has only a Lanelet2 one, converted by roadgen.

The other way round from :mod:`.derived_lanelet2`.  An HD map published for
Autoware is a Lanelet2 map and nothing else, and where it describes no CARLA
town there is no road network to take from CARLA (:mod:`.opendrive`) either.
``map.generate_xodr`` has roadgen convert the Lanelet2 map, and mini-carla, which
needs only an OpenDRIVE, drives on the result.

It is asked for, never assumed: a Lanelet2 map *of* a CARLA town also ships no
OpenDRIVE, and there the town's own roads are the right ones.

The OpenDRIVE has to line up with the Lanelet2 map as
:class:`~..coordinate.map_manager.MapManager` reads it:

* A ``mgrs`` or ``utm`` map is read on the UTM grid, which is the grid roadgen
  writes in, about the middle of the map.  Its ``geoReference`` says where that
  is, and the MapManager offsets by it exactly.
* Any other map has a frame its latitudes and longitudes do not give in UTM
  (``Local`` maps need not even have meaningful ones).  Its points are handed to
  roadgen in that frame, standing on a UTM grid of their own, and the roads are
  moved back to the frame's origin.

The result is kept under the map cache's ``.derived`` directory, named by the
Lanelet2 map's content, how it is read and the roadgen that converted it.

Lanelet2 and roadgen are imported on use: this package imports neither.
"""

from __future__ import annotations

import hashlib
import logging
import math
import tempfile
import xml.etree.ElementTree as ET
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .cache import DERIVED_SUBDIR, _write_atomically, map_root
from .resolver import _short_map_name
from .trace import EXPORT_TRACE_SUFFIX

if TYPE_CHECKING:
    import lanelet2

logger = logging.getLogger(__name__)

__all__ = ["derived_opendrive_dir", "opendrive_from_lanelet2"]

#: Counted up when this module writes another OpenDRIVE for the same map
#: (2: with roadgen's export trace beside it, :mod:`.trace`).
_FORMAT = 2

#: The projections roadgen's own frame is a translation of.
_UTM_GRID_PROJECTORS = ("mgrs", "utm")

#: Where a map read in a frame of its own stands while roadgen reads it: on the
#: central meridian of a UTM zone, far from the equator, which roadgen refuses a
#: map to cross (every CARLA town's latitudes do).
_ANCHOR_LAT, _ANCHOR_LON = 35.0, 141.0


def derived_opendrive_dir() -> Path:
    """The directory the converted maps are kept in, one directory each."""
    return map_root() / DERIVED_SUBDIR / "opendrive_from_lanelet2"


def opendrive_from_lanelet2(
    lanelet2_path: Path, map_name: str = "", projector_type: Optional[str] = None
) -> Path:
    """Return the OpenDRIVE roadgen converts *lanelet2_path* to, converting it once.

    Args:
        lanelet2_path: The Lanelet2 map.  The ``map_projector_info.yaml`` beside
            it says how it is read, as for a run.
        map_name: What the file is named after; ``map.xodr`` without one.
        projector_type: ``map.projector_type``, over the descriptor's.

    Raises:
        FileNotFoundError: If *lanelet2_path* is not an existing file.
        ImportError: If roadgen is not installed, naming the map.
        ValueError: If the map cannot be converted, naming it and why.
    """
    import lanelet2  # noqa: PLC0415

    from ..coordinate.projection import (  # noqa: PLC0415
        LOCAL_XY,
        map_origin,
        missing_map_file,
        read_map_origin,
        resolve_projector,
    )

    lanelet2_path = Path(lanelet2_path)
    if not lanelet2_path.is_file():
        raise FileNotFoundError(
            missing_map_file("Lanelet2", lanelet2_path, "lanelet2_path")
        )
    origin, _ = map_origin(lanelet2_path)
    projector, projection = resolve_projector(
        lanelet2_path, lanelet2.io.Origin(*origin), projector_type
    )
    on_utm_grid = projection in _UTM_GRID_PROJECTORS
    if not on_utm_grid and projection != LOCAL_XY:
        if read_map_origin(lanelet2_path) is None:
            raise ValueError(
                f"{lanelet2_path} cannot be converted to OpenDRIVE: a map read with "
                f"{projection} needs the map_origin of a map_projector_info.yaml "
                "beside it"
            )

    source = lanelet2_path.read_bytes()
    digest = hashlib.sha256(source)
    # A UTM grid is the same wherever it is anchored.
    frame = "utm grid" if on_utm_grid else f"{projection} {origin!r}"
    digest.update(f"\0{_FORMAT}\0{frame}\0{_roadgen_version()}".encode())
    destination = (
        derived_opendrive_dir()
        / digest.hexdigest()[:16]
        / f"{_short_map_name(map_name) or 'map'}.xodr"
    )
    if destination.is_file():
        return destination

    if on_utm_grid:
        text, trace = _convert(lanelet2_path, lanelet2_path)
    else:
        text, trace = _convert_in_own_frame(
            source,
            lanelet2_path,
            None if projection == LOCAL_XY else projector,
            origin,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The trace first: the OpenDRIVE is what says the directory is complete.
    # Which element of the Lanelet2 map each road, lane and signal came from
    # (:func:`~.trace.map_trace`); the roads an own frame moves keep their ids.
    _write_atomically(
        destination.with_name(destination.name + EXPORT_TRACE_SUFFIX), trace
    )
    _write_atomically(destination, text)
    logger.info(
        "OpenDRIVE converted from %s by roadgen: %s", lanelet2_path, destination
    )
    return destination


def _roadgen_version() -> str:
    """The installed roadgen's version, ``""`` when it is not installed."""
    try:
        return version("roadgen")
    except PackageNotFoundError:
        return ""


def _convert(path: Path, named: Path) -> tuple[str, str]:
    """The OpenDRIVE text roadgen converts the Lanelet2 file *path* to, and
    the text of its export trace.

    *named* is the map the messages name, of which *path* may be a copy.
    """
    try:
        import roadgen  # noqa: PLC0415
    except ImportError as error:
        raise ImportError(
            f"map.generate_xodr: converting {named} to OpenDRIVE needs roadgen, a "
            "dependency of autoware-carla-scenario on Linux x86_64 and aarch64: "
            "install it (pip install 'roadgen>=0.77.0'), or give map.xodr_path"
        ) from error
    try:
        converted = roadgen.read_lanelet2(str(path))
        with tempfile.TemporaryDirectory() as scratch:
            written = Path(scratch) / "map.xodr"
            converted.export_opendrive(str(written))
            text = written.read_text(encoding="utf-8")
            trace = written.with_name(written.name + EXPORT_TRACE_SUFFIX).read_text(
                encoding="utf-8"
            )
    except ValueError as error:
        raise ValueError(
            f"roadgen cannot convert {named} to OpenDRIVE: {error}"
        ) from error
    notes = converted.read_warnings()
    if notes:
        logger.warning(
            "What the OpenDRIVE converted from %s does not say as the map does:\n%s",
            named,
            "\n".join(f"  - {note}" for note in notes),
        )
    return text, trace


def _convert_in_own_frame(
    source: bytes,
    named: Path,
    projector: Optional["lanelet2.projection.Projector"],
    origin: tuple[float, float, float],
) -> tuple[str, str]:
    """The OpenDRIVE of a map whose frame is not a UTM grid's, in that frame,
    and the text of its export trace.

    *projector* places the nodes; without one their local tags do.  *origin* is
    where the frame starts, which the ``geoReference`` then states.
    """
    import lanelet2  # noqa: PLC0415

    from ..coordinate.projection import _parse_geo_reference  # noqa: PLC0415

    grid = lanelet2.projection.UtmProjector(
        lanelet2.io.Origin(_ANCHOR_LAT, _ANCHOR_LON)
    )
    osm = ET.fromstring(source)
    for node in osm.iter("node"):
        x, y = _frame_xy(node, projector, named)
        gps = grid.reverse(lanelet2.core.BasicPoint3d(x, y, 0.0))
        node.set("lat", repr(float(gps.lat)))
        node.set("lon", repr(float(gps.lon)))
        # They are right, but not about the anchor: roadgen would say so.
        for tag in node.findall("tag"):
            if tag.get("k") in ("local_x", "local_y", "mgrs_code"):
                node.remove(tag)
    with tempfile.TemporaryDirectory() as scratch:
        moved = Path(scratch) / "lanelet2_map.osm"
        ET.ElementTree(osm).write(moved, encoding="utf-8", xml_declaration=True)
        text, trace = _convert(moved, named)

    lat, lon, _ = _parse_geo_reference(text)
    start = grid.forward(lanelet2.core.GPSPoint(lat, lon, 0.0))
    return _moved(text, float(start.x), float(start.y), origin), trace


def _frame_xy(
    node: ET.Element,
    projector: Optional["lanelet2.projection.Projector"],
    named: Path,
) -> tuple[float, float]:
    """Where *node* is in its map's frame, in metres."""
    import lanelet2  # noqa: PLC0415

    try:
        if projector is None:
            tags = {tag.get("k"): tag.get("v") for tag in node.findall("tag")}
            x, y = float(tags["local_x"] or ""), float(tags["local_y"] or "")
        else:
            point = projector.forward(
                lanelet2.core.GPSPoint(
                    float(node.attrib["lat"]), float(node.attrib["lon"]), 0.0
                )
            )
            x, y = float(point.x), float(point.y)
    except (KeyError, ValueError) as error:
        needs = "local_x and local_y tags" if projector is None else "lat and lon"
        raise ValueError(
            f"{named} cannot be converted to OpenDRIVE: node {node.get('id')} has no "
            f"usable {needs} ({error})"
        ) from error
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(
            f"{named} cannot be converted to OpenDRIVE: node {node.get('id')} is at "
            f"({x}, {y})"
        )
    return x, y


def _moved(text: str, dx: float, dy: float, origin: tuple[float, float, float]) -> str:
    """The OpenDRIVE *text* with its roads moved by (*dx*, *dy*), its frame
    starting at *origin*."""
    root = ET.fromstring(text)
    for geometry in root.iterfind("road/planView/geometry"):
        geometry.set("x", repr(float(geometry.attrib["x"]) + dx))
        geometry.set("y", repr(float(geometry.attrib["y"]) + dy))
    header = root.find("header")
    if header is not None:
        for side, by in (("west", dx), ("east", dx), ("south", dy), ("north", dy)):
            if side in header.attrib:
                header.set(side, repr(float(header.attrib[side]) + by))
        reference = header.find("geoReference")
        if reference is not None:
            # Fixed point: a PROJ number has no exponent everywhere.
            reference.text = (
                f"+proj=tmerc +lat_0={origin[0]:.12f} +lon_0={origin[1]:.12f} "
                "+k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
            )
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
