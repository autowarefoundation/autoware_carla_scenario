"""Sides of the road named by the traffic: the kerb and the offside.

The one model of "a side named by the traffic" for the whole package (#3783):
:class:`SideByTraffic` (``KERB`` / ``OFFSIDE``) and :meth:`SideByTraffic.resolve`,
which turns one into ``"left"`` or ``"right"`` by the :class:`TrafficSide` --
the side a lane's opposite traffic keeps to.  Lanelet2 placements, route
searches, turn indicators and the OpenDRIVE kerb-side helpers resolve
through it.  ``utils.light_lanes`` and ``traffic.sumo.network`` read an
OpenDRIVE rule leniently (:meth:`TrafficSide.from_opendrive_rule_lenient`):
any rule but ``LHT`` is right-hand traffic there, where
:meth:`TrafficSide.from_opendrive_rule` refuses one.

Documents keep their own spellings and are mapped onto the enum only where
they are parsed (:meth:`SideByTraffic.parse`):

* a placement's ``side`` (:data:`PLACEMENT_WORDS`): ``kerb``, and
  ``opposite`` or its alias ``offside``;
* a route search (:data:`ROUTE_WORDS`): ``kerb`` and ``offside`` only, since
  ``opposite`` there is a junction approach;
* a turn indicator's ``state``: the ``KERB`` / ``OFFSIDE`` members of
  ``utils.turn_indicator.RequestedIndicator``.

Plain data: no Lanelet2, no CARLA, so the editor can import it.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Literal, Mapping, Optional, Union

__all__ = [
    "PLACEMENT_NAMES",
    "PLACEMENT_WORDS",
    "ROUTE_WORDS",
    "PlacementSide",
    "Side",
    "SideByTraffic",
    "TrafficSide",
    "TrafficSideLike",
    "unknown_traffic_side",
]

#: A side of the road by direction, as a vehicle driving the lane sees it.
Side = Literal["left", "right"]

#: A placement's ``side`` as a document spells it once parsed:
#: ``route.model.PLACEMENT_SIDES``, spelled out because a ``Literal`` is read
#: by the static check (test_route_traffic_names holds the two together).
PlacementSide = Literal["left", "right", "kerb", "opposite"]


class TrafficSide(Enum):
    """The side of a lane its opposite traffic keeps to.

    Attributes:
        LEFT: Right-hand traffic (OpenDRIVE's ``RHT``): the kerb is on the
            right.
        RIGHT: Left-hand traffic (``LHT``): the kerb is on the left.
    """

    LEFT = "left"
    RIGHT = "right"

    @classmethod
    def of(cls, value: TrafficSideLike) -> TrafficSide:
        """*value* -- a member, or ``"left"`` / ``"right"`` as
        ``route.geometry.MapFeatures.traffic_side`` returns it -- as a member.

        Raises:
            ValueError: *value* is neither.
        """
        if isinstance(value, TrafficSide):
            return value
        if value == "left":
            return cls.LEFT
        if value == "right":
            return cls.RIGHT
        raise ValueError(f"traffic side must be 'left' or 'right', got {value!r}")

    @classmethod
    def from_opendrive_rule(cls, rule: str) -> TrafficSide:
        """The traffic side of an OpenDRIVE road whose ``rule`` is *rule*
        (``coordinate.road_traffic_rule``): ``"RHT"`` is :attr:`LEFT`,
        ``"LHT"`` :attr:`RIGHT`.  Case matters, as it does in OpenDRIVE.

        Raises:
            ValueError: *rule* is neither.
        """
        if rule == "RHT":
            return cls.LEFT
        if rule == "LHT":
            return cls.RIGHT
        raise ValueError(f"traffic_rule must be 'RHT' or 'LHT', got {rule!r}")

    @classmethod
    def from_opendrive_rule_lenient(cls, rule: Optional[str]) -> TrafficSide:
        """The traffic side of an OpenDRIVE road whose ``rule`` is *rule*,
        refusing none: ``"LHT"`` is :attr:`RIGHT`, anything else -- ``"RHT"``,
        no rule (``None``), a rule OpenDRIVE does not know -- is :attr:`LEFT`,
        OpenDRIVE's default right-hand traffic.  Taken as given: a caller that
        reads ``" lht "`` as left-hand traffic strips and upper-cases it
        first (``traffic.sumo.network``).

        For readers that must not fail on a map they only survey
        (``utils.light_lanes``, ``traffic.sumo.network``); a placement
        resolved on the map uses :meth:`from_opendrive_rule`.
        """
        return cls.RIGHT if rule == "LHT" else cls.LEFT

    @property
    def opendrive_rule(self) -> str:
        """This side as an OpenDRIVE road's ``rule``: ``"RHT"`` for
        :attr:`LEFT`, ``"LHT"`` for :attr:`RIGHT`
        (:meth:`from_opendrive_rule`'s inverse)."""
        return "RHT" if self is TrafficSide.LEFT else "LHT"

    @property
    def side(self) -> Side:
        """This side as ``"left"`` or ``"right"``."""
        return "left" if self is TrafficSide.LEFT else "right"

    @property
    def other(self) -> Side:
        """The side that is not this one, as ``"left"`` or ``"right"``."""
        return "right" if self is TrafficSide.LEFT else "left"


#: What names a traffic side: a :class:`TrafficSide`, or its ``"left"`` /
#: ``"right"``.
TrafficSideLike = Union[TrafficSide, str]


def unknown_traffic_side(where: str) -> ValueError:
    """The error for *where*, which names a side by the traffic, on a map
    that does not tell its traffic side."""
    return ValueError(
        f"{where} names a side by the traffic, and the map does not tell its "
        "traffic side: no two-way road on it says where opposite traffic "
        "keeps to"
    )


class SideByTraffic(Enum):
    """A side of a lane named by the traffic, not by the direction.

    Attributes:
        KERB: The side away from the lane's opposite traffic: the left in
            left-hand traffic, the right in right-hand traffic.
        OFFSIDE: The side the lane's opposite traffic is on: the right in
            left-hand traffic, the left in right-hand traffic.  Placements
            also spell it ``opposite``.
    """

    KERB = "kerb"
    OFFSIDE = "offside"

    def resolve(self, traffic_side: TrafficSideLike) -> Side:
        """This side as ``"left"`` or ``"right"`` where opposite traffic
        keeps to *traffic_side*.

        Raises:
            ValueError: *traffic_side* names no traffic side
                (:meth:`TrafficSide.of`).
        """
        towards = TrafficSide.of(traffic_side)
        return towards.side if self is SideByTraffic.OFFSIDE else towards.other

    def on_map(
        self,
        traffic_side: Callable[[], Optional[TrafficSideLike]],
        where: str,
    ) -> Side:
        """:meth:`resolve` by the traffic side *traffic_side* returns
        (``route.geometry.MapFeatures.traffic_side``), asked now.

        Raises:
            ValueError: *traffic_side* returns ``None``: the map does not
                tell its traffic side (:func:`unknown_traffic_side`, naming
                *where*).
        """
        side = traffic_side()
        if side is None:
            raise unknown_traffic_side(where)
        return self.resolve(side)

    @classmethod
    def parse(
        cls,
        value: Any,
        where: str,
        words: Optional[Mapping[str, SideByTraffic]] = None,
    ) -> SideByTraffic:
        """*value*, a document's word for a side by the traffic, as a member:
        looked up, stripped, in *words* (:data:`ROUTE_WORDS` when not given;
        :data:`PLACEMENT_WORDS` for a placement's ``side``).

        Raises:
            ValueError: *value* is none of *words*, naming *where*.
        """
        table = ROUTE_WORDS if words is None else words
        found = table.get(value.strip()) if isinstance(value, str) else None
        if found is None:
            raise ValueError(f"{where} must be one of {list(table)}, got {value!r}")
        return found


#: The words a route search names a side by the traffic with: ``opposite``
#: is not one, since there it is a junction approach.
ROUTE_WORDS: Mapping[str, SideByTraffic] = {
    "kerb": SideByTraffic.KERB,
    "offside": SideByTraffic.OFFSIDE,
}
#: The words a placement's ``side`` names a side by the traffic with:
#: ``offside`` is an alias of ``opposite`` (:data:`PLACEMENT_NAMES`).
PLACEMENT_WORDS: Mapping[str, SideByTraffic] = {
    "kerb": SideByTraffic.KERB,
    "opposite": SideByTraffic.OFFSIDE,
    "offside": SideByTraffic.OFFSIDE,
}
#: How a parsed placement spells each side by the traffic: its canonical
#: word (``route.model.TRAFFIC_SIDES``), which outputs carry.
PLACEMENT_NAMES: Mapping[SideByTraffic, str] = {
    SideByTraffic.KERB: "kerb",
    SideByTraffic.OFFSIDE: "opposite",
}
