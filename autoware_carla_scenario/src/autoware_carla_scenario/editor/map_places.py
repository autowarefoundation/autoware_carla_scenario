"""The places a scenario names on its map, as the Scenario Editor draws them:
each lanelet (:class:`MapPoint`), each area a condition measures to
(:class:`MapAreaView`), and the whole drawing with one search pattern bound
(:class:`MapView`).

Plain values, kept apart from :mod:`.scenario_map` (which gathers them from the
document's pydantic models and binds the pattern through
:mod:`~autoware_carla_scenario.authoring.hydra_config`) so the library check
compiles them; :mod:`.scenario_map` re-exports them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .preview_results import AreaPreview

__all__ = ["MapAreaView", "MapPoint", "MapView"]


@dataclass(frozen=True)
class MapPoint:
    """One lanelet a scenario names, ready to be drawn and listed.

    :attr:`kind`, :attr:`title` and :attr:`role` are the slot's own -- see
    :class:`~autoware_carla_scenario.authoring.models.LaneletSlot` -- so a
    primitive that declares a new lanelet field is drawn without this module
    learning anything about it.

    Attributes:
        kind: ``spawn``, ``goal`` or ``watched`` -- what the place is *for*,
            which is what decides the glyph it is drawn with.
        owner_id: The object the inspector opens when the point is clicked.
        entity_id: The actor the point belongs to, for the track colour, or
            ``None`` when nothing about the place names an actor.
        title: Who or what names the place ("Ego", "Position (Lanelet2)").
        role: What the place is to them ("spawn", "goal", "lanelet").
        lanelet_id: The lanelet drawn.  ``0`` means nothing is chosen yet.
        detail: Where along the lanelet, when the document says.
        note: How the id was arrived at -- pinned, bound from a search, or the
            default a search falls back to.
        bound: Whether :attr:`lanelet_id` came from binding a search pattern
            rather than from the document.
    """

    kind: str
    owner_id: str
    entity_id: Optional[str]
    title: str
    role: str
    lanelet_id: int
    detail: str = ""
    note: str = ""
    bound: bool = False

    @property
    def placed(self) -> bool:
        """Whether this point has a lanelet to draw at all."""
        return self.lanelet_id > 0


@dataclass(frozen=True)
class MapAreaView:
    """One area a condition measures to, as the map outlines it.

    Attributes:
        owner_id: The condition, which the inspector opens when it is clicked.
        entity_id: The actor measured, for the colour, or ``None``.
        title: The card's title ("Distance to an area").
        preview: What it matches on the map.
    """

    owner_id: str
    entity_id: Optional[str]
    title: str
    preview: AreaPreview


@dataclass
class MapView:
    """The scenario as places on its map, with one search pattern bound.

    Attributes:
        points: Every lanelet the document names, in document order.
        swept_key: The slot a sweep enumerates, or ``""`` when nothing is
            searched.
        swept_label: That slot, named to a person.
        pattern: Which match is bound, zero-based.
        pattern_count: How many lanelets the search matched, which is also
            whether a pattern is bound at all.
        error: Why no pattern could be bound.
        dropped: Why the sweep drops the bound pattern -- its spawn's offset
            binding fails on it -- or ``""`` when the sweep runs it.
        has_map: Whether there is a Lanelet2 file to draw the places *on*.  It
            is the resolved file rather than ``map.lanelet2_path``, because a
            scenario naming a map repository leaves that field empty and its
            map lives in the cache -- gating the drawing on the field meant a
            git-sourced map drew nothing while the viewer's own ``map.osm``
            served it perfectly well.
        map_hint: Why there is none, for the empty state to say.
    """

    points: list[MapPoint] = field(default_factory=list)
    swept_key: str = ""
    swept_label: str = ""
    pattern: int = 0
    pattern_count: int = 0
    error: str = ""
    dropped: str = ""
    has_map: bool = False
    map_hint: str = ""
    areas: list[MapAreaView] = field(default_factory=list)

    @property
    def highlight_ids(self) -> list[int]:
        """The lanelets the map outlines: every place, each named once.

        The viewer has a single highlight channel, so the outline says "this
        scenario touches here" and the pins say which place is which.
        """
        seen: list[int] = []
        for point in self.points:
            if point.placed and point.lanelet_id not in seen:
                seen.append(point.lanelet_id)
        for area in self.areas:
            for lanelet_id in area.preview.lanelet_ids:
                if lanelet_id not in seen:
                    seen.append(lanelet_id)
        return seen

    @property
    def areas_unmatched(self) -> bool:
        """Whether an area waits on the map being parsed to be outlined."""
        return any(not area.preview.map_loaded for area in self.areas)

    @property
    def searching(self) -> bool:
        """Whether a lanelet in this scenario is left to a search."""
        return bool(self.swept_key)

    @property
    def next_pattern(self) -> int:
        """The pattern after this one, wrapping at the last."""
        if self.pattern_count < 1:
            return 0
        return (self.pattern + 1) % self.pattern_count

    @property
    def previous_pattern(self) -> int:
        """The pattern before this one, wrapping at the first."""
        if self.pattern_count < 1:
            return 0
        return (self.pattern - 1) % self.pattern_count
