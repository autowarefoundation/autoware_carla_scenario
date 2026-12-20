"""The stop lines no traffic light governs, written into the map set for the policy.

The wire carries the light that governs the ego and where its stop line is
(``CarlaRendererData.ego_traffic_light``, :mod:`.stop_lines`), and nothing of a
stop sign: ``carla_driver.v0`` has no field for one.  A stop sign is static,
though, as the map is, and a policy reads the map from the map set
(:mod:`.hdmap_export`).  So every run writes the stop lines of its own Lanelet2
map beside the set's formats, as :data:`~.hdmap_files.STOP_LINES_FILE`, in the
``local`` frame the policy plans in; the policy finds where its route crosses
one (stl_driver's ``stop_at_stop_line``, ``stl_driver/docs/RULES.md``).

Which lines count is the map's stop-line index's answer
(:func:`~autoware_carla_scenario.route.geometry.unsignalled_stop_lines`), the
one route search reads: a stop sign's and a road marking's, the line of a
regulatory element a lanelet refers to, a junction's own lines past its entry
left out; never a traffic light's, never a detection area's (the vehicle
stops there only for an obstacle in the area), and never a ``stop_line``
line string nothing refers to -- Autoware does not stop there either.

The run's map, not the set's: a set converted from OpenDRIVE has no stop
signs of its own, and a given one may carry no ``local_x``/``local_y``.  The
file is written by every run, whole (:func:`~..atomic_file.write_text_atomically`),
so a set another run wrote, or one reused from the cache, has it as this
version reads the map.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

from ..atomic_file import write_text_atomically
from .hdmap_files import STOP_LINES_FILE

if TYPE_CHECKING:
    from ..route.geometry import MapFeatures, UnsignalledStopLine

logger = logging.getLogger(__name__)

__all__ = ["STOP_LINES_VERSION", "stop_lines_document", "write_stop_lines"]

#: The version of :data:`~.hdmap_files.STOP_LINES_FILE`'s layout.
STOP_LINES_VERSION = 1


def stop_lines_document(
    lines: Sequence["UnsignalledStopLine"], offset: Tuple[float, float]
) -> Dict[str, Any]:
    """*lines*, in the Lanelet2 map's frame, as the file holds them: in the
    ``local`` frame, the map's less *offset* (the run's ``mgrs_offset``:
    ``local = lanelet2 - offset``, as CARLA's ``x`` and its ``-y`` are)."""
    ox, oy = offset
    return {
        "version": STOP_LINES_VERSION,
        "frame": "local",
        "stop_lines": [
            {
                "element_id": line.element_id,
                "line_id": line.line_id,
                "points": [[x - ox, y - oy] for x, y in line.points],
                "heading_rad": line.heading_rad,
            }
            for line in lines
        ],
    }


def write_stop_lines(
    directory: Path, features: "MapFeatures", offset: Tuple[float, float]
) -> List["UnsignalledStopLine"]:
    """Write the stop lines of *features*' map into the map set at *directory*.

    Returns the lines written (none on a map without any: the file is
    written all the same, so a policy reads that there are none).
    """
    from ..route.geometry import unsignalled_stop_lines  # noqa: PLC0415 -- lanelet2

    lines = unsignalled_stop_lines(features)
    write_text_atomically(
        Path(directory) / STOP_LINES_FILE,
        json.dumps(stop_lines_document(lines, offset), indent=1) + "\n",
    )
    logger.info(
        "wrote %d stop line(s) no traffic light governs to %s",
        len(lines),
        Path(directory) / STOP_LINES_FILE,
    )
    return lines
