"""The OpenDRIVE road network the framework reads, behind one API.

Everything in the framework that reads OpenDRIVE geometry or structure --
the pose conversions (:mod:`..coordinate.transform`), the along-road distance
(:mod:`..coordinate.lane_distance`), the conditions addressed by road and
lane, the traffic-light lookups and the z offset -- reads it through
:class:`OpenDriveNetwork`, never through the library that parsed the file.
Which library that is, is this module's business alone: today pyxodr, built
and remembered per map content by :mod:`.road_network_cache`; roadgen next
(autowarefoundation/autoware_carla_scenario#3876).

What the framework takes from a map is small, and this is all of it:

* the document's XML (:attr:`OpenDriveNetwork.root`, each road's, each lane
  section's and each lane's element), which the attributes, links, junction
  connections, lane widths, lane offsets and controllers are read from;
* each road's reference line, sampled in the OpenDRIVE frame, with the
  elevation at each vertex (:attr:`OpenDriveRoad.reference_line`,
  :attr:`OpenDriveRoad.elevations`);
* each road's lane sections and their lanes, innermost first on either side.

The roads are read on first use (:attr:`OpenDriveNetwork.roads`): a caller
after the controllers alone (a T4 scene conversion) never builds them.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from lxml import etree

__all__ = [
    "OpenDriveLane",
    "OpenDriveLaneSection",
    "OpenDriveNetwork",
    "OpenDriveRoad",
    "open_road_network",
]


class OpenDriveLane:
    """One lane of a lane section: its OpenDRIVE id and its ``<lane>`` element."""

    __slots__ = ("id", "xml")

    def __init__(self, lane_id: int, xml: etree._Element) -> None:
        #: The OpenDRIVE lane id: positive left of the reference line,
        #: negative right of it.
        self.id = lane_id
        #: The ``<lane>`` element (its ``<width>`` records, its ``type``).
        self.xml = xml

    def __repr__(self) -> str:
        return f"OpenDriveLane(id={self.id})"


class OpenDriveLaneSection:
    """One ``<laneSection>``: where it starts and its lanes on either side.

    Its lanes are read on first use, each side on its own: a lane the backend
    cannot build raises where it is asked for, not when its road is read.
    """

    def __init__(self, xml: etree._Element, backend: Any) -> None:
        #: The ``<laneSection>`` element.
        self.xml = xml
        #: Where along its road it starts (m), its ``s``.
        self.s = float(xml.attrib.get("s", "0.0"))
        self._backend = backend

    @functools.cached_property
    def left_lanes(self) -> tuple[OpenDriveLane, ...]:
        """The lanes left of the reference line, innermost first."""
        return tuple(
            OpenDriveLane(lane.id, lane.lane_xml) for lane in self._backend.left_lanes
        )

    @functools.cached_property
    def right_lanes(self) -> tuple[OpenDriveLane, ...]:
        """The lanes right of the reference line, innermost first."""
        return tuple(
            OpenDriveLane(lane.id, lane.lane_xml) for lane in self._backend.right_lanes
        )

    def __repr__(self) -> str:
        return f"OpenDriveLaneSection(s={self.s})"


class OpenDriveRoad:
    """One ``<road>``: its XML, its sampled reference line and its lanes.

    The reference line and the elevations are as the backend sampled them,
    shapes ``(N, 2)`` and ``(N,)``; a road too short to be sampled may have
    fewer than two vertices (#2545), which callers place by its first
    ``<geometry>`` instead.  The lane sections are read on first use.
    """

    def __init__(
        self,
        road_id: str,
        xml: etree._Element,
        reference_line: npt.NDArray[np.float64],
        elevations: npt.NDArray[np.float64],
        backend: Any = None,
    ) -> None:
        #: The OpenDRIVE road id.
        self.id = road_id
        #: The ``<road>`` element (``length``, ``rule``, ``junction``,
        #: ``<link>``, ``<planView>``, ``<elevationProfile>``, ``<lanes>``).
        self.xml = xml
        #: The reference line's vertices in the OpenDRIVE frame, ``(N, 2)``.
        self.reference_line = reference_line
        #: The elevation (m) at each vertex of :attr:`reference_line`, ``(N,)``.
        self.elevations = elevations
        self._backend = backend

    @property
    def length(self) -> Optional[float]:
        """The road's ``length`` attribute (m); ``None`` where it has none or
        it is not a number."""
        try:
            return float(self.xml.attrib["length"])
        except (KeyError, TypeError, ValueError):
            return None

    @functools.cached_property
    def lane_sections(self) -> tuple[OpenDriveLaneSection, ...]:
        """The road's lane sections in the order of their ``s``; empty when it
        has none (or the backend could not build them)."""
        backend = self._backend
        if backend is None:
            return ()
        return tuple(
            OpenDriveLaneSection(section.lane_section_xml, section)
            for section in backend.lane_sections
        )

    def __repr__(self) -> str:
        return f"OpenDriveRoad(id={self.id!r}, vertices={len(self.reference_line)})"


class OpenDriveNetwork:
    """An OpenDRIVE document as the framework reads it.

    Made by :func:`open_road_network`.  :attr:`root` is there at once;
    :attr:`roads` are built on first use (some seconds on a large map, then
    remembered per map content by :mod:`.road_network_cache`).
    """

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self._roads: Optional[dict[str, OpenDriveRoad]] = None

    @property
    def root(self) -> etree._Element:
        """The document's ``<OpenDRIVE>`` element: its ``<junction>``s and
        ``<controller>``s are read from it."""
        root: etree._Element = self._backend.root
        return root

    @property
    def roads(self) -> Mapping[str, OpenDriveRoad]:
        """Every road by its OpenDRIVE id, in the document's order; built on
        first use."""
        roads = self._roads
        if roads is None:
            from .road_network_cache import load_roads  # noqa: PLC0415

            load_roads(self._backend)
            roads = {
                str(road_id): OpenDriveRoad(
                    str(road_id),
                    road.road_xml,
                    road.reference_line,
                    road.z_coordinates,
                    road,
                )
                for road_id, road in self._backend.road_ids_to_object.items()
            }
            self._roads = roads
        return roads

    def __repr__(self) -> str:
        built = "not built" if self._roads is None else f"{len(self._roads)} roads"
        return f"OpenDriveNetwork({built})"


def open_road_network(xodr_path: Path) -> OpenDriveNetwork:
    """The OpenDRIVE file at *xodr_path*, parsed, its roads not built yet.

    The file is read once.  Its roads are built on first use of
    :attr:`OpenDriveNetwork.roads`.
    """
    from .road_network_cache import open_road_network as parse  # noqa: PLC0415

    return OpenDriveNetwork(parse(xodr_path))
