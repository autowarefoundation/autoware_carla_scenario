"""An OpenDRIVE map for a map that has only a Lanelet2 one, converted by roadgen.

The mirror of :mod:`.derived_lanelet2`.  A map published for Autoware is a
Lanelet2 file and no OpenDRIVE one.  Where it describes a CARLA town, the roads
are CARLA's and are read from there (:mod:`.opendrive`).  Where it describes a
place no simulator has, a backend that runs on an ``.xodr`` alone (mini-carla)
is given the one roadgen converts the Lanelet2 map to.  It is kept under the
map cache's ``.derived`` directory, named by the Lanelet2 file's content and
the roadgen that converted it, so a run converts a map once.

The lanelets keep their ids: the scenario, the sweep and the run go on reading
the Lanelet2 file itself, and the OpenDRIVE is only the roads under it.  Each
traffic light's ``<signal>`` names the Lanelet2 regulatory elements it shows, in
a ``<userData>`` of the code
:data:`~..utils.traffic_light.LANELET2_ELEMENT_CODE`, which is how a scenario's
light is found on such a map.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from lxml import etree

from ..driver.hdmap_files import file_digest
from ..utils.traffic_light import LANELET2_ELEMENT_CODE
from .cache import DERIVED_SUBDIR, map_root
from .opendrive import OpenDriveUnavailable

if TYPE_CHECKING:
    import roadgen

logger = logging.getLogger(__name__)

__all__ = ["derived_opendrive_dir", "opendrive_from_lanelet2"]

#: Raised when what this module writes changes, so that a map converted by an
#: earlier version of it is converted again.
_LAYOUT = 1

#: The projections a map is read with that keep to one grid whatever the origin
#: is.  roadgen reads the nodes' latitudes and longitudes in UTM metres, so the
#: OpenDRIVE is the Lanelet2 map moved by a translation under these, which is
#: all the ``MapManager`` takes up; under the others (a ``Local`` map's own
#: frame, a plane tangent at the origin) it would be turned or somewhere else.
_GRID_PROJECTIONS = ("mgrs", "utm")


def derived_opendrive_dir() -> Path:
    """The directory the converted maps are kept in, one directory each."""
    return map_root() / DERIVED_SUBDIR / "opendrive_from_lanelet2"


def opendrive_from_lanelet2(
    lanelet2_path: Path, projector_type: Optional[str] = None
) -> Path:
    """Return the OpenDRIVE map roadgen converts *lanelet2_path* to, converting
    it once.

    Args:
        lanelet2_path: The Lanelet2 map.
        projector_type: The projection the run reads it with, as
            ``map.projector_type`` gives it; ``None`` for the map's own.

    Raises:
        OpenDriveUnavailable: The map cannot be converted: roadgen is missing or
            too old, the map is read with a projection the OpenDRIVE would not
            line up under, or roadgen cannot read it.
    """
    source = Path(lanelet2_path).expanduser().resolve()
    refused = (
        f"the map has no OpenDRIVE file, and its Lanelet2 map {source} "
        "cannot be converted to one: "
    )
    if not source.is_file():
        raise OpenDriveUnavailable(f"{refused}it is not a file")
    projection = _projection(source, projector_type)
    if projection not in _GRID_PROJECTIONS:
        raise OpenDriveUnavailable(
            f"{refused}it is read with the {projection} projection, under which "
            "the two would not line up (only "
            f"{' and '.join(_GRID_PROJECTIONS)} are supported); give map.xodr_path"
        )
    try:
        import roadgen  # noqa: PLC0415
    except ImportError as error:
        raise OpenDriveUnavailable(
            f"{refused}that needs roadgen, a dependency of autoware-carla-scenario "
            "on Linux x86_64 and aarch64; install it, or give map.xodr_path"
        ) from error
    if getattr(roadgen, "read_lanelet2", None) is None:
        raise OpenDriveUnavailable(
            f"{refused}roadgen {roadgen.__version__} does not read Lanelet2 "
            "(roadgen.read_lanelet2); install a newer one, or give map.xodr_path"
        )

    root = derived_opendrive_dir()
    digest = file_digest(source).hex()[:16]
    target = root / f"{source.stem}-{digest}-roadgen{roadgen.__version__}-{_LAYOUT}"
    path = target / f"{source.stem}.xodr"
    if path.is_file():
        logger.info("OpenDRIVE map converted from %s before: %s", source.name, path)
        return path

    logger.info(
        "Converting %s to OpenDRIVE with roadgen, once; a large map takes some seconds",
        source,
    )
    root.mkdir(parents=True, exist_ok=True)
    # Built beside its place and moved there whole, so that another process on
    # the same cache never reads half a map.
    scratch = Path(tempfile.mkdtemp(dir=root, prefix=f".{target.name}."))
    try:
        _convert(source, scratch / path.name)
        try:
            os.rename(scratch, target)
        except OSError:
            # Another process converted the same bytes meanwhile.
            if not path.is_file():
                raise
    except (RuntimeError, ValueError) as error:
        raise OpenDriveUnavailable(f"{refused}{error}") from error
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    logger.info("OpenDRIVE map converted from %s by roadgen: %s", source.name, path)
    return path


def _projection(lanelet2_path: Path, projector_type: Optional[str]) -> str:
    """The projection the ``MapManager`` reads the map with
    (:func:`~..coordinate.projection.resolve_projector`)."""
    from ..coordinate.projection import (  # noqa: PLC0415 -- it loads lanelet2
        DEFAULT_PROJECTOR,
        read_projector_type,
    )

    return projector_type or read_projector_type(lanelet2_path) or DEFAULT_PROJECTOR


def _convert(source: Path, xodr: Path) -> None:
    """Write *source*'s OpenDRIVE map to *xodr*, roadgen's traces beside it."""
    import roadgen  # noqa: PLC0415

    # By name: roadgen's 0.48 stubs, the oldest the package allows, lack it.
    read_lanelet2: Callable[[str], roadgen.Map] = getattr(roadgen, "read_lanelet2")
    road_map = read_lanelet2(str(source))
    for note in road_map.read_warnings():
        logger.info("%s: %s", source.name, note)
    road_map.export_opendrive(str(xodr))
    read = xodr.with_name(f"{xodr.name}.read.trace.json")
    road_map.write_read_trace(str(read))
    _name_elements(
        xodr, _signals_by_way(read, xodr.with_name(f"{xodr.name}.trace.json")), source
    )


def _signals_by_way(read: Path, written: Path) -> dict[str, str]:
    """The ``<signal>`` id of each Lanelet2 way that became a traffic light or a
    sign, by the way's id: the trace of the reading joined to the writing's."""
    signals = {
        str(link["ir"]): str(link["ref"]).partition(":")[2]
        for link in json.loads(written.read_text(encoding="utf-8"))["links"]
        if str(link["ref"]).startswith("signal:")
    }
    return {
        str(link["ref"]).partition(":")[2]: signals[str(link["ir"])]
        for link in json.loads(read.read_text(encoding="utf-8"))["links"]
        if str(link["ref"]).startswith("linestring:") and str(link["ir"]) in signals
    }


def _light_elements(lanelet2_path: Path) -> dict[str, list[str]]:
    """The ways each traffic light regulatory element of the map refers to, by
    the element's id."""
    elements: dict[str, list[str]] = {}
    for _, relation in etree.iterparse(
        str(lanelet2_path), tag="relation", huge_tree=True
    ):
        tags = {tag.get("k"): tag.get("v") for tag in relation.iterchildren("tag")}
        if (
            tags.get("type") == "regulatory_element"
            and tags.get("subtype") == "traffic_light"
        ):
            elements[str(relation.get("id"))] = [
                str(member.get("ref"))
                for member in relation.iterchildren("member")
                if member.get("role") == "refers"
            ]
        relation.clear()
    return elements


def _name_elements(xodr: Path, signals: dict[str, str], lanelet2_path: Path) -> None:
    """Write the Lanelet2 regulatory elements each ``<signal>`` of *xodr* shows
    into it, *signals* being the signal of each way."""
    shown: dict[str, list[str]] = {}
    for element, ways in _light_elements(lanelet2_path).items():
        for way in dict.fromkeys(ways):
            if way in signals:
                shown.setdefault(signals[way], []).append(element)
    parser = etree.XMLParser(huge_tree=True, strip_cdata=False)
    document = etree.parse(str(xodr), parser)
    for signal in document.getroot().iter("signal"):
        for element in shown.get(str(signal.get("id")), ()):
            etree.SubElement(
                signal, "userData", code=LANELET2_ELEMENT_CODE, value=element
            )
    document.write(str(xodr), encoding="UTF-8", xml_declaration=True)
