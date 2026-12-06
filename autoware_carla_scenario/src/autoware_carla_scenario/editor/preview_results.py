"""What the Scenario Editor's map preview answers: where a swept spawn's
derived ``s`` puts it for one pick, what a lanelet search and an area match,
and what is known about the document's map without fetching it.

Plain values, kept apart from :mod:`.map_preview` (which parses the map with
lanelet2 and reads the document's pydantic models) so the library check
compiles them; :mod:`.map_preview` re-exports them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

__all__ = [
    "AreaPreview",
    "MapStatus",
    "PreviewResult",
    "SpawnOffset",
]


@dataclass(frozen=True)
class SpawnOffset:
    """Where a swept spawn's derived ``s`` puts it for one pick.

    Attributes:
        lanelet_id: The lanelet the spawn is on: the pick, the predecessor
            a ``stop_line_offset`` walks back to when the pick is too short,
            or the lanelet after the pick it walks forward to when the stop
            line is more than the offset past the pick's end (#2730).
        s: The offset along :attr:`lanelet_id`, or ``None`` when there is
            none to show.
        moved: Whether :attr:`lanelet_id` is not the pick.
        walked_forward: Whether it is a lanelet after the pick, from which
            the sweep then derives the case's other lanelets (#2730).
        error: Why the binding failed, which is also whether the sweep drops
            the pick.
    """

    lanelet_id: int
    s: Optional[float] = None
    moved: bool = False
    walked_forward: bool = False
    error: str = ""

    @property
    def dropped(self) -> bool:
        """Whether the sweep skips this pick because the binding failed."""
        return bool(self.error)


@dataclass
class PreviewResult:
    """What a lanelet-search preview found.

    Attributes:
        searching: Whether the slot's lanelet is left to a constraint search.  A
            pinned one has nothing to evaluate: its lanelet is the one the
            picker is already outlining.
        matched_ids: Lanelet IDs satisfying the constraints.
        total: Lanelets in the map, for "37 of 812".
        constraint_count: How many top-level constraints were evaluated.
        map_loaded: Whether a map was available.
        error: Why the map or the constraints could not be evaluated.
    """

    searching: bool = True
    matched_ids: list[int] = field(default_factory=list)
    total: int = 0
    constraint_count: int = 0
    map_loaded: bool = False
    error: str = ""

    @property
    def highlight_ids(self) -> list[int]:
        """The lanelets the open map should outline: the matches.

        The viewer has a single highlight channel -- one outline colour, no
        second class -- so the set has to mean exactly one thing, and here it
        means "what the search found".  A pinned lanelet asks for no preview at
        all: the picker outlines it from the field itself.
        """
        return list(self.matched_ids)


@dataclass
class MapStatus:
    """What the Scenario inspector says about the map, without fetching it.

    Everything here is answerable from disk, because the inspector re-renders on
    every keystroke: downloading a map is a button, not a consequence of typing
    into the field above it.

    Attributes:
        source: The source URI as the document holds it.
        error: Why the source cannot be used, if it cannot be parsed.
        cached: Whether the Lanelet2 map is on this machine already.
        provisioned: Whether it was found unpacked under the map root -- that
            is, downloaded by Autoware's own setup rather than by this editor.
        pinned: Whether the source names an exact commit.
        commit: The commit the cached copy is at, when that is known.
        lanelet2_path: The Lanelet2 file, once cached.
        xodr_path: The OpenDRIVE file, once it exists.
    """

    source: str = ""
    error: str = ""
    cached: bool = False
    provisioned: bool = False
    pinned: bool = False
    commit: str = ""
    lanelet2_path: Optional[Path] = None
    xodr_path: Optional[Path] = None

    @property
    def has_source(self) -> bool:
        """Whether the scenario names a map repository at all."""
        return bool(self.source)

    @property
    def needs_opendrive(self) -> bool:
        """Whether the map has no OpenDRIVE yet.

        Not a blocker for authoring.  A scenario is written against Lanelet2 --
        lanelets are what a spawn, a goal and a search all name -- so the
        preview and a sweep work without one.  A *run* needs it, and takes it
        from CARLA when it loads the world.
        """
        return self.cached and self.xodr_path is None


@dataclass
class AreaPreview:
    """What an area of the map matches on the document's map.

    Attributes:
        lanelet_ids: The lanelets in it, which the map outlines.
        polygon_count: How many polygons of the polygon layer are in it; the
            viewer outlines lanelets only, so these are counted, not drawn.
        surface_count: How many raised or grooved parts of the roads' surface
            are in it, read from the OpenDRIVE map's OpenCRG grids; counted,
            not drawn, as polygons are.
        skipped: What of those grids could not be read, each said in words.
        description: The area in words ("crosswalks (lanelet 587)"), or
            ``""`` when its fields cannot be read (:attr:`error` says why).
        map_loaded: Whether the map was parsed, so the match is known.
        error: Why the area could not be matched -- one no map could hold, a
            picked lanelet of another ground -- or ``""``.
    """

    lanelet_ids: list[int] = field(default_factory=list)
    polygon_count: int = 0
    surface_count: int = 0
    skipped: list[str] = field(default_factory=list)
    description: str = ""
    map_loaded: bool = False
    error: str = ""

    @property
    def empty(self) -> bool:
        """Whether the map was matched and nothing on it is in the area: the
        run would say so, and the card never hold."""
        return (
            self.map_loaded
            and not self.error
            and not (self.lanelet_ids or self.polygon_count or self.surface_count)
        )
