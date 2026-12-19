"""Which projection a Lanelet2 map wants, and the projector that reads it.

Lanelet2 stores geography, not metres: a map is read *through* a projection,
and reading one map two different ways puts the same lanelet in two different
places.  That is not a rounding difference.  The MGRS correction the coordinate
stack applies is a single translation, so it only holds while the whole map
projects into one continuous MGRS square; a map whose ``geoReference`` sits on a
100 km grid line -- or on the lon 0 UTM zone boundary, where the CARLA towns put
theirs -- has half its geometry land tens of kilometres from the rest.

So the choice lives here, in one module, rather than in each place that happens
to load a map.  Two do: :class:`~...coordinate.map_manager.MapManager` during a
run, and ``sweeper.map_loader`` before CARLA is even started.  They resolve the
spawn a scenario uses -- the sweeper picks the lanelet, the run poses the
vehicle on it -- so a disagreement between them is a vehicle placed somewhere
the sweep never looked.

Which projection a map wants is not a guess.  Autoware ships it beside the map
in ``map_projector_info.yaml``, and that is what this module reads -- both the
projection and, when the descriptor carries one, the origin it is anchored at.
"""

from __future__ import annotations

import logging
import math
import re
import weakref
from pathlib import Path
from typing import Any, Optional, cast

# autoware_lanelet2_extension_python must be imported before lanelet2.  Its
# `regulatory_elements` module is what registers the Autoware-specific ones
# (road_marking, detection_area, ...) with the Lanelet2 parser -- without it an
# Autoware map fails to load.  Every loader in this package goes through this
# module, so importing it here covers all of them.
import autoware_lanelet2_extension_python.regulatory_elements  # noqa: F401
from autoware_lanelet2_extension_python.projection import (
    MGRSProjector,
    TransverseMercatorProjector,
)
import lanelet2.core
import lanelet2.io
import lanelet2.projection

from ..number_settings import finite_number_setting

logger = logging.getLogger(__name__)

#: Autoware's projection descriptor, written next to the Lanelet2 map.
PROJECTOR_INFO_FILENAME = "map_projector_info.yaml"

#: Lanelet2 projector to read each Autoware ``projector_type`` with.
#:
#: Each one is the projector Autoware itself builds for that type
#: (``get_lanelet2_projector()`` in autoware_core's
#: ``autoware_geography_utils``).  Despite its name, ``LocalCartesianUTM`` is
#: read with ``UtmProjector`` at the map origin, not with
#: ``LocalCartesianProjector``: that one is ``LocalCartesian``'s, and the two
#: part by tens of metres across a city-sized map.
#:
#: ``Local`` maps store the map frame in the ``local_x``/``local_y`` tags, and
#: :data:`LOCAL_XY` reads it from there, as Autoware's own loader does.
PROJECTOR_BY_AUTOWARE_TYPE = {
    "Local": "local_xy",
    "LocalCartesian": "local_cartesian",
    "LocalCartesianUTM": "utm",
    "MGRS": "mgrs",
    "TransverseMercator": "transverse_mercator",
}

#: Used when no descriptor is found, which is what every map did before this
#: module read one.
DEFAULT_PROJECTOR = "mgrs"

#: Reads each node at its ``local_x``/``local_y`` (and ``local_z``, when it has
#: one), the map frame itself.  A node without them is read from its lat/lon
#: through ``UtmProjector`` at the map origin -- what ``utm`` reads every node
#: from, and what this reading used to be.  UTM reproduces the local tags only
#: where the lat/lon were themselves derived from them with UTM (the official
#: CARLA towns), but it is the only projection here that stays continuous
#: across a UTM zone boundary, which is where a CARLA geoReference of (0, 0)
#: sits.
LOCAL_XY = "local_xy"

#: Farther apart than this (m), a ``local_xy`` map's local tags and lat/lon
#: are warned about: a tool that reads the other one places the map elsewhere,
#: and the map is read again through :data:`AUTOWARE_PARSER`.
LOCAL_READINGS_TOLERANCE = 0.01

#: Lanelet2's Autoware parser: it takes every node from its ``local_x`` /
#: ``local_y`` while the map is built, and orients each lanelet on what it took.
#:
#: Moving the nodes after a stock load cannot do the second part.  Which bound
#: of a lanelet is its left one is settled while the map is built, from the
#: geometry it was built on; a map whose lat/lon say something else -- which
#: ``projector_type: Local`` allows, and Autoware's format says plainly -- has
#: that settled on geometry about to be thrown away, and comes back with its
#: lanes running backwards.  So a map whose two readings disagree is read again
#: through this parser.  Needs simple-lanelet2 1.4, the release whose
#: ``lanelet2.io.load`` can name one.
AUTOWARE_PARSER = "autoware_osm_handler"


def _projector_info(lanelet2_path: Path) -> dict[str, Any]:
    """Return the map's descriptor as a mapping, empty when there is none.

    Both things read out of it -- the projection and the origin -- come through
    here, so "is there a descriptor, and is it usable" is decided once
    (:func:`read_projector_info`).
    """
    info = read_projector_info(lanelet2_path)
    return {} if info is None else info


def read_projector_info(lanelet2_path: Path) -> Optional[dict[str, Any]]:
    """Return the map's descriptor as read, or ``None`` when there is none.

    A descriptor that cannot be read, or whose root is not a mapping, counts
    as none, with a warning.  The trajectory log records what this returns
    (trajectory_recorder), so it records the descriptor the run read the map
    with.

    yaml is imported here, the one place that reads it.
    """
    import yaml  # type: ignore[import-untyped]

    from ..maps.resolver import projector_info_path  # noqa: PLC0415

    # The resolver's own test: a descriptor that is a link out of the map
    # directory, dangles or names a directory is ignored, as if absent, with a
    # warning (docs/maps.md).  A plain is_file() follows a link anywhere, which
    # let a repository have a file elsewhere on the host read as its projection.
    found = projector_info_path(Path(lanelet2_path).parent)
    if found is None:
        return None
    info_path: Path = found
    try:
        info = yaml.safe_load(info_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        # UnicodeDecodeError is a ValueError, not an OSError: a descriptor
        # with one legacy Shift-JIS or Latin-1 comment is unreadable too.
        logger.warning("Could not read %s; falling back", info_path, exc_info=True)
        return None
    if not isinstance(info, dict):
        # yaml.safe_load is happy with a list or a bare scalar at the root, and
        # .get() on either is an AttributeError rather than the fallback.
        logger.warning(
            "%s is not a mapping (%s); falling back",
            info_path,
            type(info).__name__,
        )
        return None
    return info


def read_projector_type(lanelet2_path: Path) -> Optional[str]:
    """Return the projector named by the map's ``map_projector_info.yaml``.

    ``None`` when there is no descriptor beside the map, or it names a
    projection this module cannot read the map with.
    """
    info_path = Path(lanelet2_path).parent / PROJECTOR_INFO_FILENAME
    info = _projector_info(Path(lanelet2_path))
    if not info:
        return None
    autoware_type = info.get("projector_type")
    projector = (
        PROJECTOR_BY_AUTOWARE_TYPE.get(autoware_type)
        if isinstance(autoware_type, str)
        else None
    )
    if projector is None:
        logger.warning(
            "%s names projector_type %r, which this module does not read; "
            "falling back to %s",
            info_path,
            autoware_type,
            DEFAULT_PROJECTOR,
        )
        return None
    logger.info("%s says projector_type %s", info_path.name, autoware_type)
    return projector


#: Where a CARLA town's Lanelet2 map is anchored.  Its nodes carry lat/lon
#: derived from ``local_x``/``local_y`` against an origin of (0, 0), which is
#: what ``projector_type: Local`` means and what the town's own OpenDRIVE
#: ``geoReference`` says too (``+lat_0=0 +lon_0=0``).
NULL_ISLAND = (0.0, 0.0, 0.0)

#: The ellipsoid of a ``geoReference`` whose false origin has to be converted.
#: The converter writes every ``geoReference`` on WGS84.
_WGS84_SEMI_MAJOR_AXIS = 6378137.0
_WGS84_FLATTENING = 1.0 / 298.257223563


def read_map_origin(lanelet2_path: Path) -> Optional[tuple[float, float, float]]:
    """Return the ``map_origin`` in the map's descriptor, if it names one.

    Autoware writes an origin beside maps whose projection needs one --
    ``LocalCartesianUTM``, ``LocalCartesian`` and ``TransverseMercator``.  A
    ``Local`` or ``MGRS`` map carries none, because neither projection is
    anchored by one.

    Each coordinate has to be a finite number, the latitude within [-90, 90]
    and the longitude within [-180, 180]; a quoted number (``"35.6"``) is read
    as that number, and a missing or null ``altitude`` is 0.

    Returns:
        ``(latitude, longitude, altitude)``, or ``None`` when the descriptor is
        missing, unreadable, or names no origin.

    Raises:
        ValueError: naming the descriptor and the field, when it names an
            origin that is not one -- a ``map_origin`` that is not a mapping, a
            missing latitude or longitude, a coordinate that is no finite
            number (``true``, ``.nan``, text) or out of its range.  Every point
            on the map moves with the origin, so it is refused rather than
            replaced by the OpenDRIVE ``geoReference`` (#3311).
    """
    origin = _projector_info(Path(lanelet2_path)).get("map_origin")
    if origin is None:
        return None
    info_path = Path(lanelet2_path).parent / PROJECTOR_INFO_FILENAME
    if not isinstance(origin, dict):
        raise ValueError(
            f"{info_path}: map_origin must be a mapping of latitude, longitude "
            f"and altitude, got {type(origin).__name__}"
        )
    # A bool, a NaN, an infinity or text used to be read by float(): true as
    # latitude 1, a NaN as a map that projects to NaN everywhere (#3311).
    values = {**origin}
    if values.get("altitude") is None:
        values["altitude"] = 0.0
    coordinates: list[float] = []
    for name, bound in (("latitude", 90.0), ("longitude", 180.0), ("altitude", None)):
        if name not in values:
            raise ValueError(f"{info_path}: map_origin.{name} is missing")
        try:
            # text=True: a quoted number ("35.6") reads as that number, as
            # yaml-cpp reads it too; "nan", "inf" and true stay refused.
            value = finite_number_setting(f"map_origin.{name}", values[name], text=True)
        except ValueError as exc:
            raise ValueError(f"{info_path}: {exc}") from None
        if bound is not None and not -bound <= value <= bound:
            raise ValueError(
                f"{info_path}: map_origin.{name} must be within "
                f"[{-bound:g}, {bound:g}], got {value!r}"
            )
        coordinates.append(value)
    return coordinates[0], coordinates[1], coordinates[2]


#: A number in a PROJ string, as one regex group: an optional sign, digits
#: with an optional fraction (or a bare fraction) and an optional exponent.
#: Python writes a float below 1e-4 with an exponent (`5e-05`), and PROJ
#: accepts a leading `+` (`+lon_0=+141`) (#2296).
_PROJ_NUMBER = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


def _parse_geo_reference(xodr_content: str) -> tuple[float, float, float]:
    """Extract (lat, lon, alt) from the geoReference PROJ string in an XODR file.

    Parameters
    ----------
    xodr_content:
        Full text content of the .xodr file.

    Returns
    -------
    tuple[float, float, float]
        (latitude, longitude, altitude).  Altitude defaults to 0.0 if absent.

    Raises
    ------
    ValueError
        If lat_0 or lon_0 cannot be found.
    """
    # Extract the geoReference element content
    geo_ref_match = re.search(
        r"<geoReference>\s*<!\[CDATA\[(.*?)\]\]>\s*</geoReference>",
        xodr_content,
        re.DOTALL,
    )
    if geo_ref_match is None:
        # Fallback: try without CDATA wrapper
        geo_ref_match = re.search(
            r"<geoReference>(.*?)</geoReference>",
            xodr_content,
            re.DOTALL,
        )
    if geo_ref_match is None:
        raise ValueError("No <geoReference> element found in XODR file.")

    proj_string = str(geo_ref_match.group(1))

    lat_match = re.search(r"\+lat_0=" + _PROJ_NUMBER, proj_string)
    lon_match = re.search(r"\+lon_0=" + _PROJ_NUMBER, proj_string)

    if lat_match is None:
        raise ValueError(f"Could not find +lat_0 in geoReference: {proj_string!r}")
    if lon_match is None:
        raise ValueError(f"Could not find +lon_0 in geoReference: {proj_string!r}")

    lat = float(lat_match.group(1))
    lon = float(lon_match.group(1))

    alt_match = re.search(r"\+h_0=" + _PROJ_NUMBER, proj_string)
    alt = float(alt_match.group(1)) if alt_match else 0.0

    # A false origin moves the frame's (0, 0) away from (lat_0, lon_0): the
    # converter writes `+lat_0=0 +lon_0=141 +x_0=... +y_0=...` for an MGRS map.
    if "+proj=tmerc" in proj_string:
        false_easting = _proj_float(proj_string, r"\+x_0=" + _PROJ_NUMBER, 0.0)
        false_northing = _proj_float(proj_string, r"\+y_0=" + _PROJ_NUMBER, 0.0)
        if false_easting != 0.0 or false_northing != 0.0:
            scale = _proj_float(proj_string, r"\+k(?:_0)?=" + _PROJ_NUMBER, 1.0)
            lat, lon = _tmerc_frame_origin(
                lat, lon, scale, false_easting, false_northing
            )

    return lat, lon, alt


def _proj_float(proj_string: str, pattern: str, default: float) -> float:
    """Return the number *pattern* captures in a PROJ string, or *default*."""
    match = re.search(pattern, proj_string)
    return float(match.group(1)) if match is not None else default


def _tmerc_frame_origin(
    lat_0: float,
    lon_0: float,
    scale: float,
    false_easting: float,
    false_northing: float,
) -> tuple[float, float]:
    """Return the (lat, lon) of (0, 0) in a WGS84 transverse Mercator frame.

    Krüger's series to the third order, accurate to about a millimetre within
    3000 km of the central meridian.
    """
    n = _WGS84_FLATTENING / (2.0 - _WGS84_FLATTENING)
    rectifying_radius = (
        _WGS84_SEMI_MAJOR_AXIS / (1.0 + n) * (1.0 + n**2 / 4.0 + n**4 / 64.0)
    )
    alpha = (
        n / 2.0 - 2.0 * n**2 / 3.0 + 5.0 * n**3 / 16.0,
        13.0 * n**2 / 48.0 - 3.0 * n**3 / 5.0,
        61.0 * n**3 / 240.0,
    )
    beta = (
        n / 2.0 - 2.0 * n**2 / 3.0 + 37.0 * n**3 / 96.0,
        n**2 / 48.0 + n**3 / 15.0,
        17.0 * n**3 / 480.0,
    )
    delta = (
        2.0 * n - 2.0 * n**2 / 3.0 - 2.0 * n**3,
        7.0 * n**2 / 3.0 - 8.0 * n**3 / 5.0,
        56.0 * n**3 / 15.0,
    )

    # The meridian arc from the equator to lat_0, in units of the radius.
    sin_lat = math.sin(math.radians(lat_0))
    k = 2.0 * math.sqrt(n) / (1.0 + n)
    conformal = math.atan(math.sinh(math.atanh(sin_lat) - k * math.atanh(k * sin_lat)))
    xi_0 = conformal
    for j in range(1, 4):
        xi_0 += alpha[j - 1] * math.sin(2.0 * j * conformal)

    xi = xi_0 - false_northing / (scale * rectifying_radius)
    eta = -false_easting / (scale * rectifying_radius)
    xi_p = xi
    eta_p = eta
    for j in range(1, 4):
        xi_p -= beta[j - 1] * math.sin(2.0 * j * xi) * math.cosh(2.0 * j * eta)
        eta_p -= beta[j - 1] * math.cos(2.0 * j * xi) * math.sinh(2.0 * j * eta)

    chi = math.asin(math.sin(xi_p) / math.cosh(eta_p))
    lat = chi
    for j in range(1, 4):
        lat += delta[j - 1] * math.sin(2.0 * j * chi)
    lon = math.radians(lon_0) + math.atan2(math.sinh(eta_p), math.cos(xi_p))
    return math.degrees(lat), math.degrees(lon)


#: The built-in ``map`` groups, whose ``${oc.env:VAR,default}`` paths
#: :func:`missing_map_file` reads.
_MAP_CONF_DIR = Path(__file__).resolve().parent.parent / "examples" / "conf" / "map"


def _env_fallback_variable(path: Path) -> str:
    """Return the variable a built-in map group reads *path* from, or ``""``.

    A group names its files ``${oc.env:VAR,default}``; *path* matching a
    ``default`` means the run fell back to it because ``VAR`` is unset.
    """
    marker = "${oc.env:"
    for conf in sorted(_MAP_CONF_DIR.glob("*.yaml")):
        for line in conf.read_text(encoding="utf-8").splitlines():
            start = line.find(marker)
            end = line.find("}", start)
            if start < 0 or end < 0:
                continue
            variable, _, default = line[start + len(marker) : end].partition(",")
            if default.strip() and Path(default.strip()) == path:
                return variable.strip()
    return ""


def missing_map_file(kind: str, path: Path, setting: str) -> str:
    """Return the error for a map file *path* that does not exist.

    A relative path is resolved against the current directory, which is why
    the built-in maps' defaults (``data/...``) are found only from the
    repository root (#2340); the message says so, and names the variable and
    the ``map.<setting>=`` override that point at the file instead.

    Args:
        kind: What the file is, e.g. ``"Lanelet2"``.
        path: The path that was looked for.
        setting: The ``map`` setting that names it, e.g. ``"lanelet2_path"``.
    """
    message = f"{kind} file not found: {path}"
    if path.is_absolute():
        return message
    message += (
        f" (a relative path, resolved against the current directory {Path.cwd()})"
    )
    variable = _env_fallback_variable(path)
    if variable:
        message += (
            f"; it is the default the map config falls back to: set {variable}"
            f" or pass map.{setting}=<path> to point at the file"
        )
    return message


def map_origin(
    lanelet2_path: Path, xodr_path: Optional[Path] = None
) -> tuple[tuple[float, float, float], str]:
    """Return where a map is anchored, and what said so.

    In order of authority: the map's own ``map_projector_info.yaml``, which is
    what Autoware itself reads; the OpenDRIVE ``geoReference``, which describes
    the same world when there is one; and (0, 0), which is where a map recorded
    on a CARLA town sits and is the only remaining answer for a map with no
    OpenDRIVE and no stated origin.

    This lives beside :func:`resolve_projector` because the two answer halves of
    one question -- how to read a map's geometry -- and both loaders in this
    framework have to give the same answer to both.  The sweeper picks the
    lanelet a vehicle spawns on and the run poses the vehicle on it; anchoring
    them differently puts the vehicle somewhere the sweep never looked.

    The one map anchored without either is the Lanelet2 map roadgen converts
    an OpenDRIVE-only map to (:mod:`..maps.derived_lanelet2`) whose OpenDRIVE
    has no usable ``geoReference``: it is anchored at (0, 0) (#3533).  It is
    read with ``local_xy``, from its local tags in the OpenDRIVE's own frame,
    so the origin places nothing; it only feeds the check of the nodes'
    lat/lon against those tags.  For a missing or empty ``geoReference`` --
    common in hand-written maps and RoadRunner exports -- roadgen wrote the
    lat/lon about (0, 0) too, and the two agree.  For one that is present but
    not readable here (no ``+lat_0``, say), roadgen wrote them where its PROJ
    string puts them: the check then warns that they disagree, and the map is
    still read, in the right place, from its local tags.

    Raises:
        ValueError: If a given OpenDRIVE file lacks a valid ``geoReference``
            (except for a map roadgen converted from it), or the descriptor
            names an origin that is not one (:func:`read_map_origin`, #3311).
    """
    stated = read_map_origin(lanelet2_path)
    if stated is not None:
        origin: tuple[float, float, float] = stated
        return origin, PROJECTOR_INFO_FILENAME
    if xodr_path is not None:
        path = Path(xodr_path)
        try:
            geo_origin = _parse_geo_reference(path.read_text(encoding="utf-8"))
        except ValueError as error:
            if not _converted_by_roadgen(lanelet2_path):
                raise
            # Read with local_xy from its local tags, in the OpenDRIVE's own
            # frame: the origin only feeds the lat/lon check against them.
            logger.info(
                "%s; %s was converted from it by roadgen and is read from its "
                "local tags: anchoring it at latitude 0, longitude 0",
                error,
                Path(lanelet2_path).name,
            )
            return NULL_ISLAND, f"roadgen's default for {path.name}"
        return geo_origin, path.name
    return NULL_ISLAND, "the CARLA town default"


def _converted_by_roadgen(lanelet2_path: Path) -> bool:
    """Whether *lanelet2_path* is a Lanelet2 map roadgen converted from an
    OpenDRIVE-only map (:mod:`..maps.derived_lanelet2`), by where it is kept:
    under that module's directory of the map cache.  The projection it is read
    with is not checked."""
    from ..maps.derived_lanelet2 import derived_lanelet2_dir  # noqa: PLC0415

    return derived_lanelet2_dir() in Path(lanelet2_path).resolve().parents


def make_projector(
    projector_type: str, origin: "lanelet2.io.Origin"
) -> lanelet2.projection.Projector:
    """Return the Lanelet2 projector named by *projector_type*, at *origin*.

    Every one of them is a ``lanelet::Projector`` in C++, which is what
    ``lanelet2.io.load()`` takes; Python's binding registers none as derived
    from ``Projector`` (nor do lanelet2's stubs), hence the casts.
    """
    if projector_type == "mgrs":
        return MGRSProjector(origin)
    if projector_type in ("utm", LOCAL_XY):
        return cast(
            lanelet2.projection.Projector, lanelet2.projection.UtmProjector(origin)
        )
    if projector_type == "local_cartesian":
        return cast(
            lanelet2.projection.Projector,
            lanelet2.projection.LocalCartesianProjector(origin),
        )
    if projector_type == "transverse_mercator":
        return TransverseMercatorProjector(origin)
    raise ValueError(
        f"Unknown projector_type {projector_type!r}; expected one of "
        f"{sorted(set(PROJECTOR_BY_AUTOWARE_TYPE.values()))}"
    )


def resolve_projector(
    lanelet2_path: Path,
    origin: "lanelet2.io.Origin",
    projector_type: Optional[str] = None,
) -> tuple[lanelet2.projection.Projector, str]:
    """Return the projector to read *lanelet2_path* with, and its name.

    *projector_type* forces the choice; leave it ``None`` to take it from the
    map's own descriptor, and ``mgrs`` when there is no descriptor.
    """
    if projector_type is not None:
        name: str = projector_type
    else:
        name = read_projector_type(lanelet2_path) or DEFAULT_PROJECTOR
    return make_projector(name, origin), name


def _worst_local_offset(lanelet_map: lanelet2.core.LaneletMap) -> float:
    """How far the furthest point sits from its own ``local_x``/``local_y``.

    Zero for a map with no local tags at all, and for one read through
    :data:`AUTOWARE_PARSER`, which put every point on them.
    """
    worst = 0.0
    for point in lanelet_map.pointLayer:
        attributes = point.attributes
        if "local_x" not in attributes or "local_y" not in attributes:
            continue
        worst = max(
            worst,
            math.hypot(
                point.x - float(attributes["local_x"]),
                point.y - float(attributes["local_y"]),
            ),
        )
    return worst


def _read_local_tags(
    lanelet_map: lanelet2.core.LaneletMap, lanelet2_path: Path, worst: float = 0.0
) -> lanelet2.core.LaneletMap:
    """Return *lanelet_map* with its points at their local tags.

    Every point carrying ``local_x``/``local_y`` moves there (``local_z`` too,
    when it has one); one without them keeps its lat/lon reading.  *worst* is
    how far the two readings were found to disagree before anything moved
    (:func:`_worst_local_offset` of the stock reading), and is logged as a
    warning beyond :data:`LOCAL_READINGS_TOLERANCE`: the map it is given may
    already have been read through :data:`AUTOWARE_PARSER`, where nothing is
    left to measure.

    The map is rebuilt from its primitives once they move, so no spatial index
    built from where they were is left to answer a search.
    """
    tagged = 0
    untagged = 0
    for point in lanelet_map.pointLayer:
        attributes = point.attributes
        if "local_x" not in attributes or "local_y" not in attributes:
            untagged += 1
            continue
        tagged += 1
        x = float(attributes["local_x"])
        y = float(attributes["local_y"])
        point.x = x
        point.y = y
        if "local_z" in attributes:
            point.z = float(attributes["local_z"])

    if tagged == 0:
        logger.warning(
            "%s is a Local map, but no node carries local_x/local_y; "
            "reading every node from its lat/lon",
            lanelet2_path.name,
        )
        return lanelet_map
    logger.info(
        "Reading %s from local_x/local_y (%d nodes; %d without them from "
        "their lat/lon)",
        lanelet2_path.name,
        tagged,
        untagged,
    )
    if worst > LOCAL_READINGS_TOLERANCE:
        logger.warning(
            "%s: the lat/lon of its nodes and their local_x/local_y disagree "
            "by up to %.3f m; read from local_x/local_y (projector_type utm "
            "reads the lat/lon)",
            lanelet2_path.name,
            worst,
        )

    rebuilt = lanelet2.core.LaneletMap()
    for layer in (
        lanelet_map.pointLayer,
        lanelet_map.lineStringLayer,
        lanelet_map.polygonLayer,
        lanelet_map.laneletLayer,
        lanelet_map.areaLayer,
        lanelet_map.regulatoryElementLayer,
    ):
        for element in layer:
            rebuilt.add(element)
    return rebuilt


def load_lanelet2(
    lanelet2_path: Path,
    origin: "lanelet2.io.Origin",
    projector_type: Optional[str] = None,
) -> tuple[lanelet2.core.LaneletMap, lanelet2.projection.Projector, str]:
    """Load *lanelet2_path*, anchored at *origin*; the one way this package does.

    The projector is :func:`resolve_projector`'s; under :data:`LOCAL_XY` (a
    ``projector_type: Local`` map) the points are then moved to their local
    tags.

    Returns:
        The map, the projector its lat/lon were read with, and its name.

    Raises:
        ValueError: For a *projector_type* this module does not know.
    """
    path = Path(lanelet2_path)
    projector, name = resolve_projector(path, origin, projector_type)
    lanelet_map = lanelet2.io.load(str(path), projector)
    if name != LOCAL_XY:
        _record_source(lanelet_map, path)
        return lanelet_map, projector, name
    worst = _worst_local_offset(lanelet_map)
    if worst > LOCAL_READINGS_TOLERANCE:
        # The lat/lon the lanelets were oriented on are not this map's frame.
        # Only the parser can orient them on the frame, and only while it
        # builds the map, so the map is built again -- which costs a second
        # read of a map that is wrong without it, and nothing for one whose
        # readings agree (every official CARLA town).
        lanelet_map = lanelet2.io.load(str(path), projector, parser=AUTOWARE_PARSER)
    lanelet_map = _read_local_tags(lanelet_map, path, worst)
    _record_source(lanelet_map, path)
    return lanelet_map, projector, name


#: Where each map :func:`load_lanelet2` read came from.
_SOURCES: "weakref.WeakKeyDictionary[lanelet2.core.LaneletMap, Path]" = (
    weakref.WeakKeyDictionary()
)


def _record_source(lanelet_map: lanelet2.core.LaneletMap, path: Path) -> None:
    try:
        _SOURCES[lanelet_map] = path.absolute()
    except TypeError:  # a map type that takes no weak reference
        logger.debug("Cannot record where %r was read from", lanelet_map)


def lanelet2_source(lanelet_map: lanelet2.core.LaneletMap) -> Optional[Path]:
    """The file :func:`load_lanelet2` read *lanelet_map* from, or ``None``
    for a map it did not read: what finds the point cloud map beside it, for a
    route search's sight distances (route/sight.py)."""
    return _SOURCES.get(lanelet_map)
