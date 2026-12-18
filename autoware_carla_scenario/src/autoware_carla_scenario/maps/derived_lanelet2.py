"""A Lanelet2 map for a map that has only an OpenDRIVE one, converted by roadgen.

A map is often an OpenDRIVE file and nothing else. The framework's Lanelet2
side (the MapManager: spawn snapping, routes, lanelet conditions) then reads
the Lanelet2 map roadgen converts the OpenDRIVE to -- the same conversion, and
the same files, as a driver policy's map set (``driver.map_dir``,
:func:`~..driver.hdmap_export.export_map`). It is kept under the map cache's
``.derived`` directory, named by the OpenDRIVE's content and the roadgen that
converted it, so a run converts a map once.

roadgen writes the Lanelet2 map in the OpenDRIVE's own frame through its
``local_x`` / ``local_y`` tags, which is the frame CARLA's world is in, y
mirrored: it is read with :data:`~..coordinate.projection.LOCAL_XY`, and the two
maps need no offset to line up.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from ..coordinate.projection import LOCAL_XY
from .cache import DERIVED_SUBDIR, map_root

logger = logging.getLogger(__name__)

__all__ = [
    "DERIVED_LANELET2_PROJECTION",
    "derived_lanelet2_dir",
    "lanelet2_from_opendrive",
    "lanelet2_side",
]

#: How a converted Lanelet2 map is read.
DERIVED_LANELET2_PROJECTION = LOCAL_XY


def derived_lanelet2_dir() -> Path:
    """The directory the converted maps are kept in, one map set each."""
    return map_root() / DERIVED_SUBDIR / "lanelet2_from_opendrive"


def lanelet2_from_opendrive(xodr_path: Path) -> Path:
    """Return the Lanelet2 map roadgen converts *xodr_path* to, converting it once.

    Raises:
        ImportError: roadgen is not installed (the ``map`` extra), naming the
            OpenDRIVE that needed it.
    """
    from ..driver.hdmap_export import export_map  # noqa: PLC0415
    from ..driver.hdmap_files import MAP_FORMATS  # noqa: PLC0415

    xodr_path = Path(xodr_path)
    root = derived_lanelet2_dir()
    try:
        map_id = export_map(
            xodr_path.read_text(encoding="utf-8"), xodr_path.stem, root, ("lanelet2",)
        )
    except ImportError as error:
        raise ImportError(
            f"the map has no Lanelet2 map, and converting its OpenDRIVE {xodr_path} "
            f"to one needs roadgen, a dependency of autoware-carla-scenario on "
            f"Linux x86_64 and aarch64: install it (pip install 'roadgen>=0.47.2'), "
            f"or give map.lanelet2_path"
        ) from error
    path = root / map_id / MAP_FORMATS["lanelet2"]
    logger.info("Lanelet2 map converted from %s by roadgen: %s", xodr_path.name, path)
    return path


def lanelet2_side(
    lanelet2_path: Optional[Path],
    xodr_path: Optional[Path],
    projector_type: Optional[str],
) -> tuple[Optional[Path], Optional[str]]:
    """The Lanelet2 map a map's files stand for, and the projection to read it with.

    A map that names a Lanelet2 file is read as it is.  One that has only an
    OpenDRIVE file stands for the Lanelet2 map roadgen converts that file to
    (:func:`lanelet2_from_opendrive`), read with
    :data:`DERIVED_LANELET2_PROJECTION`.  A run and a sweep both ask this way, so
    the lanelets a sweep picks are the ones the run places vehicles on.

    Returns:
        ``(lanelet2_path, projector_type)``.  The converted map and
        :data:`DERIVED_LANELET2_PROJECTION` for a map with only an OpenDRIVE
        file; otherwise the two arguments unchanged, so ``lanelet2_path`` is
        ``None`` for a map with neither file.

    Raises:
        ImportError: The map has only an OpenDRIVE file and roadgen is not
            installed, naming that file.
    """
    if lanelet2_path is not None or xodr_path is None or not Path(xodr_path).is_file():
        return lanelet2_path, projector_type
    return lanelet2_from_opendrive(Path(xodr_path)), DERIVED_LANELET2_PROJECTION
