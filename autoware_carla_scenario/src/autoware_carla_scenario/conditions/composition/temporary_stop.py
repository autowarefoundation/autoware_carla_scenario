"""Temporary stop condition for detecting standstill at specified positions.

A stop position is matched in the frame it was given in.  One given as a
lanelet is a stretch of that lanelet, in its own ``s``; one given in OpenDRIVE
(or as a CARLA world position) is a stretch of the OpenDRIVE road, in the road's
``s``.  When the margin around it runs past the end of the lanelet or road,
additional :class:`EntityLanePositionCondition` instances are created for the
lanelets or roads before and after it and combined via :class:`OrCondition`.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

import numpy as np

from ...coordinate.map_manager import MapManager
from ...coordinate.poses import AnyPose, Lanelet2Pose, OpenDrivePose
from ...coordinate.transform import lanelet_length, to_opendrive
from ..and_condition import AndCondition
from ..base import BaseCondition, ScenarioResult
from ..comparison import ComparisonRule, ScalarComparisonRule
from ...entity_role import EntityRole
from ..or_condition import OrCondition
from ..persistent import PersistentCondition
from .base import CompositionCondition
from .entity_lane_position import (
    EntityLanePositionCondition,
    refuse_unknown_reference_point,
)
from .speed import STANDSTILL_SPEED_MPS, SpeedCondition

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

#: How near (m, on the ground plane) a junction's connecting road must start
#: or end to a road's end to be taken as touching it, where its links do not
#: say (:meth:`TemporaryStopCondition._junction_roads`).
_CONTACT_TOLERANCE_M = 1.0


def _s_between(s_lo: float, s_hi: float) -> list[ScalarComparisonRule]:
    """The rules of a stretch ``s_lo <= s <= s_hi``, in the frame of the
    position condition they are given to."""
    return [
        ScalarComparisonRule(
            field="s", rule=ComparisonRule.GREATER_THAN_OR_EQUAL, value=s_lo
        ),
        ScalarComparisonRule(
            field="s", rule=ComparisonRule.LESS_THAN_OR_EQUAL, value=s_hi
        ),
    ]


class TemporaryStopCondition(CompositionCondition):
    """Pass when entity temporarily stops at any of the given positions.

    For each stop position, constructs a composite condition:
    ``PersistentCondition(AndCondition(position_cond, SpeedCondition))``.

    When the margin around a stop position spans across OpenDRIVE road
    boundaries, multiple :class:`EntityLanePositionCondition` instances
    (one per road segment) are wrapped in an :class:`OrCondition`.  The margin
    spills onto the roads before and after the stop's road, a junction's
    connecting roads included (those touching that end of the road), as a
    :class:`Lanelet2Pose`'s spills onto the lanelets before and after its
    lanelet, a junction's included.

    When multiple stop positions are given, they are combined with
    :class:`OrCondition` — stopping at any one position is sufficient.

    An :class:`EntityExistenceCondition` guard ensures the entity is present
    before the inner conditions are evaluated.

    Args:
        entity_name: The ``role_name`` attribute of the actor to track.
        stop_positions: One or more poses where a stop is expected.  A
            :class:`Lanelet2Pose` is matched on its lanelet, in the lanelet's own
            ``s`` (from its start along its direction of travel); any other pose
            is converted to an :class:`OpenDrivePose` and matched on its road,
            in the road's ``s``, in any lane.
        s_margin: Arc-length margin (m) around each stop position.
            The entity must be within ``[s - s_margin, s + s_margin]``, in the
            frame of the position.
        speed_threshold: Maximum speed (m/s) considered as stopped.
        stop_duration: Minimum consecutive seconds the entity must remain
            stopped at the position.
        reference_point: Which point of the entity has to be within the
            margin, one of
            :data:`~.entity_lane_position.REFERENCE_POINTS`: ``"origin"`` (the
            actor's location, the default) or ``"front_bumper"`` (the front of
            its bounding box, ahead of it along its heading).  A vehicle stops
            with its front bumper short of a stop line, its origin half a car
            further back: CARLA's Traffic Manager halts on entering a stop
            sign's trigger box, which ends 1.5 m before the sign.

    Raises:
        ValueError: If *stop_positions* is empty, *s_margin* is not positive,
            *speed_threshold* is negative, *stop_duration* is not positive
            and finite (NaN fails every comparison, so a NaN duration would
            never fire), or *reference_point* is not one of
            :data:`~.entity_lane_position.REFERENCE_POINTS`.
    """

    # Declared for the static check (docs/typecheck.md).
    _reference_point: str

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        stop_positions: Sequence[AnyPose],
        s_margin: float = 5.0,
        speed_threshold: float = STANDSTILL_SPEED_MPS,
        stop_duration: float = 1.0,
        *,
        reference_point: str = "origin",
        label: str,
    ) -> None:
        if not stop_positions:
            raise ValueError("stop_positions must not be empty")
        if not math.isfinite(s_margin) or s_margin <= 0:
            raise ValueError("s_margin must be positive and finite")
        if not math.isfinite(speed_threshold) or speed_threshold < 0:
            raise ValueError("speed_threshold must be non-negative and finite")
        if not math.isfinite(stop_duration) or stop_duration <= 0:
            raise ValueError("stop_duration must be positive and finite")
        # Up front, once: building the stretches below queries the map.
        refuse_unknown_reference_point(reference_point)

        # list[BaseCondition], not list[PersistentCondition]: OrCondition takes
        # a list of BaseCondition, and Codon does not upcast a list.
        persistent_conditions: list[BaseCondition] = []
        for pose in stop_positions:
            # In the frame the position was given in: a lanelet is a lane, with
            # an s of its own that runs the other way from the road's on every
            # lane against the road's reference line.
            if isinstance(pose, Lanelet2Pose):
                position_conds = self._build_lanelet_conditions(
                    entity_name, pose, s_margin, label=label
                )
            else:
                # Build position conditions spanning multiple roads if needed
                position_conds = self._build_position_conditions(
                    entity_name, to_opendrive(pose), s_margin, label=label
                )
            # Assigned, not _use_reference_point(): it was checked above.
            for position in position_conds:
                position._reference_point = reference_point
            if len(position_conds) == 1:
                position_cond: BaseCondition = position_conds[0]
            else:
                # Upcast for the static check: Codon does not take a
                # list[EntityLanePositionCondition] as a list[BaseCondition].
                position_members: list[BaseCondition] = []
                for member in position_conds:
                    position_members.append(member)
                position_cond = OrCondition(position_members)

            speed_cond = SpeedCondition(
                entity_name=entity_name,
                value=speed_threshold,
                rule=ComparisonRule.LESS_THAN_OR_EQUAL,
                label=f"{label}_speed",
            )
            and_members: list[BaseCondition] = [position_cond, speed_cond]
            and_cond = AndCondition(and_members)
            persistent = PersistentCondition(and_cond, duration=stop_duration)
            persistent_conditions.append(persistent)

        if len(persistent_conditions) == 1:
            child: BaseCondition = persistent_conditions[0]
        else:
            child = OrCondition(persistent_conditions)

        super().__init__(child=child, entity_name=entity_name, label=label)
        self._reference_point = reference_point

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details["reference_point"] = self._reference_point
        return details

    # ------------------------------------------------------------------
    # Margin / road-boundary helpers
    # ------------------------------------------------------------------

    @classmethod
    def _build_position_conditions(
        cls,
        entity_name: Union[EntityRole, str],
        od_pose: OpenDrivePose,
        s_margin: float,
        *,
        label: str,
    ) -> list[EntityLanePositionCondition]:
        """Build EntityLanePositionConditions, splitting across roads when needed.

        If the margin range ``[s - s_margin, s + s_margin]`` stays within the
        road, a single condition is returned.  When the range overflows past
        ``s < 0`` (road start) or ``s > road_length`` (road end), additional
        conditions for the predecessor / successor roads, and the roads beyond
        them as far as the margin reaches, are appended
        (:meth:`_spill_onto_roads`).  Each direction is walked on its own, so a
        short ring of roads reached from both ends gets both stretches.
        """
        road_length = cls._get_road_length(od_pose.road_id)
        s_min = od_pose.s - s_margin
        s_max = od_pose.s + s_margin

        conditions: list[EntityLanePositionCondition] = []

        # --- Main road (clamped to valid range) ---
        clamped_min = max(0.0, s_min)
        clamped_max = min(road_length, s_max)
        conditions.append(
            cls._make_road_segment_condition(
                entity_name, od_pose.road_id, clamped_min, clamped_max, label=label
            )
        )
        logger.info(
            "Position condition: road='%s' s=[%.1f, %.1f] (road_length=%.1f)",
            od_pose.road_id,
            clamped_min,
            clamped_max,
            road_length,
        )

        # --- Overflow before road start (s - margin < 0) ---
        if s_min < 0:
            conditions += cls._spill_onto_roads(
                entity_name, od_pose.road_id, -s_min, False, label=label
            )

        # --- Overflow beyond road end (s + margin > road_length) ---
        if s_max > road_length:
            conditions += cls._spill_onto_roads(
                entity_name, od_pose.road_id, s_max - road_length, True, label=label
            )

        return conditions

    @classmethod
    def _spill_onto_roads(
        cls,
        entity_name: Union[EntityRole, str],
        road_id: str,
        overflow: float,
        past_end: bool,
        *,
        label: str,
    ) -> list[EntityLanePositionCondition]:
        """The stretches of *overflow* metres beyond one end of *road_id*.

        *past_end* says which end the margin leaves *road_id* through: its end
        (into its successors) or its start (into its predecessors).  Each
        linked road is entered at its own contact point and takes what it can
        hold from there -- ``[0, overflow]`` entered at its start,
        ``[length - overflow, length]`` entered at its end -- and passes the
        rest on through its other end, along every branch, until nothing is
        left.  A map converted from Lanelet2 has roads as short as lanelets,
        so a margin often reaches past the next road (#837).

        A road reached along more than one branch gets the most any of them
        brings, whatever order the links are listed in (#2367): one stretch
        per road and contact point, in the order the walk first reaches them
        (:meth:`_reach_roads`).  *road_id* itself is never re-entered.
        """
        reach: dict[tuple[str, str], float] = {
            (road_id, "start"): math.inf,
            (road_id, "end"): math.inf,
        }
        order: list[tuple[str, str]] = []
        cls._reach_roads(road_id, overflow, past_end, reach, order)
        direction = "successor" if past_end else "predecessor"
        conditions: list[EntityLanePositionCondition] = []
        for linked_id, contact in order:
            linked_length = cls._get_road_length(linked_id)
            linked_overflow = reach[(linked_id, contact)]
            if contact == "start":
                lo = 0.0
                hi = min(linked_overflow, linked_length)
            else:
                lo = max(0.0, linked_length - linked_overflow)
                hi = linked_length
            conditions.append(
                cls._make_road_segment_condition(
                    entity_name, linked_id, lo, hi, label=label
                )
            )
            logger.info(
                "  + %s road='%s' s=[%.1f, %.1f] (contact=%s, length=%.1f)",
                direction,
                linked_id,
                lo,
                hi,
                contact,
                linked_length,
            )
        return conditions

    @classmethod
    def _reach_roads(
        cls,
        road_id: str,
        overflow: float,
        past_end: bool,
        reach: dict[tuple[str, str], float],
        order: list[tuple[str, str]],
    ) -> None:
        """Walk *overflow* metres on from one end of *road_id*.

        *reach* keeps the largest overflow any branch brings to each
        ``(road, contact)``; *order* lists them as first reached.  The road
        with the most left is walked on next, as in a shortest-path search,
        so each is walked on once, with the most any branch brings it (walking
        depth-first, and again whenever a branch brings more, takes time
        exponential in the forks the margin crosses).  A road passes on what
        it was given less its length, never more, so a loop, or a zero-length
        road, ends the walk.  The keys already in *reach* -- *road_id*'s own
        -- are never walked.
        """
        walked: set[tuple[str, str]] = set(reach.keys())
        current = road_id
        carried = overflow
        leaves_at_end = past_end
        passes_on = True
        while True:
            if passes_on:
                for linked_id, contact in cls._find_linked_roads(
                    current, "successor" if leaves_at_end else "predecessor"
                ):
                    key = (linked_id, contact)
                    if key in walked:
                        continue
                    if key in reach:
                        if carried <= reach[key]:
                            continue
                    else:
                        order.append(key)
                    reach[key] = carried
            # The road not yet walked with the most left (the first reached
            # of a tie).
            best = -1
            for index in range(len(order)):
                if order[index] not in walked and (
                    best < 0 or reach[order[index]] > reach[order[best]]
                ):
                    best = index
            if best < 0:
                return
            current, contact = order[best]
            walked.add((current, contact))
            carried = reach[(current, contact)] - cls._get_road_length(current)
            passes_on = carried > 0.0
            # Entered at its start, the margin leaves it through its end.
            leaves_at_end = contact == "start"

    @classmethod
    def _build_lanelet_conditions(
        cls,
        entity_name: Union[EntityRole, str],
        pose: Lanelet2Pose,
        s_margin: float,
        *,
        label: str,
    ) -> list[EntityLanePositionCondition]:
        """The Lanelet2 counterpart of :meth:`_build_position_conditions`.

        ``[s - s_margin, s + s_margin]`` on the lanelet, in its own ``s``; what
        runs past its start is taken from the end of the lanelets before it,
        and what runs past its end from the start of the lanelets after it
        (the routing graph's previous and following lanelets, as far as the
        margin reaches).  Each direction is walked on its own, as the road
        path is, so a short ring of lanelets reached from both ends gets both
        stretches.
        """
        length = cls._get_lanelet_length(pose.lanelet_id)
        s_min = pose.s - s_margin
        s_max = pose.s + s_margin

        conditions = [
            cls._make_lanelet_segment_condition(
                entity_name,
                pose.lanelet_id,
                max(0.0, s_min),
                min(length, s_max),
                label=label,
            )
        ]
        logger.info(
            "Position condition: lanelet=%d s=[%.1f, %.1f] (length=%.1f)",
            pose.lanelet_id,
            max(0.0, s_min),
            min(length, s_max),
            length,
        )
        if s_min < 0:
            conditions += cls._spill_onto_lanelets(
                entity_name, pose.lanelet_id, -s_min, "previous", label=label
            )
        if s_max > length:
            conditions += cls._spill_onto_lanelets(
                entity_name, pose.lanelet_id, s_max - length, "following", label=label
            )
        return conditions

    @classmethod
    def _spill_onto_lanelets(
        cls,
        entity_name: Union[EntityRole, str],
        lanelet_id: int,
        overflow: float,
        direction: str,
        *,
        label: str,
    ) -> list[EntityLanePositionCondition]:
        """The stretches of *overflow* metres beyond *lanelet_id* in *direction*.

        A lanelet map cuts a road into lanelets, often short ones, so a margin
        can reach past the next lanelet into the one after it: each lanelet
        takes what it can hold and passes the rest on, along every branch, until
        nothing is left.  A lanelet reached along more than one branch gets the
        most any of them brings, whatever order the routing graph lists them in
        (#2367): one stretch per lanelet, in the order the walk first reaches
        them (:meth:`_reach_lanelets`).  *lanelet_id* itself is never re-entered.
        """
        reach: dict[int, float] = {lanelet_id: math.inf}
        order: list[int] = []
        cls._reach_lanelets(lanelet_id, overflow, direction, reach, order)
        conditions: list[EntityLanePositionCondition] = []
        for linked in order:
            linked_length = cls._get_lanelet_length(linked)
            linked_overflow = reach[linked]
            if direction == "previous":
                lo, hi = max(0.0, linked_length - linked_overflow), linked_length
            else:
                lo, hi = 0.0, min(linked_overflow, linked_length)
            conditions.append(
                cls._make_lanelet_segment_condition(
                    entity_name, linked, lo, hi, label=label
                )
            )
            logger.info("  + %s lanelet=%d s=[%.1f, %.1f]", direction, linked, lo, hi)
        return conditions

    @classmethod
    def _reach_lanelets(
        cls,
        lanelet_id: int,
        overflow: float,
        direction: str,
        reach: dict[int, float],
        order: list[int],
    ) -> None:
        """Walk *overflow* metres on from *lanelet_id* in *direction*.

        *reach* keeps the largest overflow any branch brings to each lanelet;
        *order* lists them as first reached.  The lanelet with the most left
        is walked on next, as in a shortest-path search, so each is walked on
        once, with the most any branch brings it (walking depth-first, and
        again whenever a branch brings more, takes time exponential in the
        forks the margin crosses).  A lanelet passes on what it was given less
        its length, never more, so a loop, or a zero-length lanelet, ends the
        walk.  The lanelets already in *reach* -- *lanelet_id* -- are never
        walked.
        """
        walked: set[int] = set(reach.keys())
        current = lanelet_id
        carried = overflow
        passes_on = True
        while True:
            if passes_on:
                for linked in cls._find_linked_lanelets(current, direction):
                    if linked in walked:
                        continue
                    if linked in reach:
                        if carried <= reach[linked]:
                            continue
                    else:
                        order.append(linked)
                    reach[linked] = carried
            # The lanelet not yet walked with the most left (the first reached
            # of a tie).
            best = -1
            for index in range(len(order)):
                if order[index] not in walked and (
                    best < 0 or reach[order[index]] > reach[order[best]]
                ):
                    best = index
            if best < 0:
                return
            current = order[best]
            walked.add(current)
            carried = reach[current] - cls._get_lanelet_length(current)
            passes_on = carried > 0.0

    @staticmethod
    def _make_lanelet_segment_condition(
        entity_name: Union[EntityRole, str],
        lanelet_id: int,
        s_lo: float,
        s_hi: float,
        *,
        label: str,
    ) -> EntityLanePositionCondition:
        """Create an EntityLanePositionCondition for a stretch of one lanelet."""
        return EntityLanePositionCondition(
            entity_name,
            Lanelet2Pose(lanelet_id=lanelet_id, s=0.0),
            rules=_s_between(s_lo, s_hi),
            label=label,
        )

    @staticmethod
    def _get_lanelet_length(lanelet_id: int) -> float:
        """The length of a lanelet's centerline."""
        return lanelet_length(lanelet_id)

    @staticmethod
    def _find_linked_lanelets(lanelet_id: int, direction: str) -> list[int]:
        """The lanelets the routing graph puts before or after *lanelet_id*.

        Args:
            lanelet_id: The lanelet to query.
            direction: ``"previous"`` or ``"following"``.
        """
        mm = MapManager.get_instance()
        lanelet = mm.lanelet_map.laneletLayer[lanelet_id]
        graph = mm.routing_graph
        linked = (
            graph.previous(lanelet)
            if direction == "previous"
            else graph.following(lanelet)
        )
        return [other.id for other in linked]

    @staticmethod
    def _make_road_segment_condition(
        entity_name: Union[EntityRole, str],
        road_id: str,
        s_lo: float,
        s_hi: float,
        *,
        label: str,
    ) -> EntityLanePositionCondition:
        """Create an EntityLanePositionCondition for a road segment.

        The lane is deliberately not part of it: a stop is at an ``s`` along the
        road, and which lane the vehicle waits in is not being asserted.
        """
        return EntityLanePositionCondition.anywhere_on_road(
            entity_name,
            road_id,
            rules=_s_between(s_lo, s_hi),
            label=label,
        )

    @staticmethod
    def _get_road_length(road_id: str) -> float:
        """Compute the total arc length of an OpenDRIVE road's reference line."""
        mm = MapManager.get_instance()
        road = mm.road_network.road_ids_to_object[road_id]
        ref_line: np.ndarray = road.reference_line
        if len(ref_line) < 2:
            return 0.0
        deltas = np.diff(ref_line, axis=0)
        return float(np.sum(np.linalg.norm(deltas, axis=1)))

    @staticmethod
    def _find_linked_roads(road_id: str, direction: str) -> list[tuple[str, str]]:
        """Find predecessor or successor roads with their contact points.

        Parses the ``<link>`` XML element of the given road.  A
        ``<predecessor>`` or ``<successor>`` of ``elementType="road"`` is the
        road it names; one of ``elementType="junction"`` stands for the
        junction's connecting roads that touch this end of the road
        (:meth:`_junction_roads`), so a margin past a stop line spills into
        the junction, as a Lanelet2 stop's does into the junction's lanelets
        (#2833).

        Args:
            road_id: The OpenDRIVE road ID to query.
            direction: ``"predecessor"`` or ``"successor"``.

        Returns:
            List of ``(linked_road_id, contact_point)`` tuples, each once.
            ``contact_point`` is ``"start"`` or ``"end"``.
        """
        mm = MapManager.get_instance()
        network = mm.road_network
        road = network.road_ids_to_object[road_id]
        results: list[tuple[str, str]] = []
        try:
            link_xml = road.road_xml.find("link")
            if link_xml is None:
                return results
            default_contact = "end" if direction == "predecessor" else "start"
            # The end of road_id the margin leaves it through.
            leaves_at = "start" if direction == "predecessor" else "end"
            for elem_xml in link_xml.findall(direction):
                elem_type = elem_xml.attrib.get("elementType", "")
                elem_id = elem_xml.attrib.get("elementId", "")
                found: list[tuple[str, str]] = []
                if elem_type == "road":
                    if elem_id in network.road_ids_to_object:
                        contact = elem_xml.attrib.get("contactPoint", default_contact)
                        found.append((elem_id, contact))
                elif elem_type == "junction":
                    found = TemporaryStopCondition._junction_roads(
                        road_id, elem_id, leaves_at
                    )
                for linked in found:
                    if linked not in results:
                        results.append(linked)
        except Exception:
            logger.debug(
                "Failed to find %s roads for road %s",
                direction,
                road_id,
                exc_info=True,
            )
        return results

    @staticmethod
    def _junction_roads(
        road_id: str, junction_id: str, leaves_at: str
    ) -> list[tuple[str, str]]:
        """The connecting roads of junction *junction_id* that touch the
        *leaves_at* end (``"start"`` or ``"end"``) of *road_id*, each with
        the end of it that touches.

        A connecting road whose own ``<link>`` names *road_id* says which of
        its ends touches it, and at which end of *road_id*
        (``contactPoint``): it is taken when that is *leaves_at* -- so a road
        with both ends in one junction spills from each end into the right
        roads only, and a margin walked back from a road leaving the junction
        reaches the connecting roads that lead into it.  One that does not
        name *road_id* is taken when *road_id* is its connection's
        ``incomingRoad`` and the connection's ``contactPoint`` end of it lies
        at the *leaves_at* end of *road_id*
        (:data:`_CONTACT_TOLERANCE_M`): a map converted from Lanelet2 lists
        every piece of a chain of connecting roads under the approach road,
        though only the first touches it, and a piece deep in the junction
        must not take a stop's margin there.
        """
        mm = MapManager.get_instance()
        network = mm.road_network
        roads = network.road_ids_to_object
        results: list[tuple[str, str]] = []
        for junction_xml in network.root.findall("junction"):
            if junction_xml.attrib.get("id", "") != junction_id:
                continue
            for connection in junction_xml.findall("connection"):
                connecting = connection.attrib.get("connectingRoad", "")
                if connecting not in roads:
                    continue
                touches = TemporaryStopCondition._end_touching(
                    connecting, road_id, leaves_at
                )
                if touches == "":
                    if connection.attrib.get("incomingRoad", "") != road_id:
                        continue
                    touches = connection.attrib.get("contactPoint", "start")
                    if not TemporaryStopCondition._ends_meet(
                        connecting, touches, road_id, leaves_at
                    ):
                        continue
                elif touches == "elsewhere":
                    continue
                linked = (connecting, touches)
                if linked not in results:
                    results.append(linked)
        return results

    @staticmethod
    def _end_touching(road_id: str, other_id: str, other_end: str) -> str:
        """Which end of *road_id* its ``<link>`` joins to the *other_end* of
        road *other_id*: ``"start"`` (its predecessor) or ``"end"`` (its
        successor); ``"elsewhere"`` when it names *other_id* only at that
        road's other end; ``""`` when it does not name *other_id*.  A link
        without a ``contactPoint`` joins the ends that lie together
        (:meth:`_ends_meet`).
        """
        mm = MapManager.get_instance()
        road = mm.road_network.road_ids_to_object[road_id]
        link_xml = road.road_xml.find("link")
        if link_xml is None:
            return ""
        answer = ""
        for direction, own_end in (("predecessor", "start"), ("successor", "end")):
            for elem_xml in link_xml.findall(direction):
                if elem_xml.attrib.get("elementType", "") != "road":
                    continue
                if elem_xml.attrib.get("elementId", "") != other_id:
                    continue
                contact = elem_xml.attrib.get("contactPoint", "")
                if contact == "":
                    if TemporaryStopCondition._ends_meet(
                        road_id, own_end, other_id, other_end
                    ):
                        return own_end
                elif contact == other_end:
                    return own_end
                answer = "elsewhere"
        return answer

    @staticmethod
    def _ends_meet(road_id: str, end: str, other_id: str, other_end: str) -> bool:
        """Whether the *end* (``"start"`` or ``"end"``) of road *road_id*'s
        reference line lies within :data:`_CONTACT_TOLERANCE_M` of the
        *other_end* of road *other_id*'s."""
        mm = MapManager.get_instance()
        roads = mm.road_network.road_ids_to_object
        line: np.ndarray = roads[road_id].reference_line
        other_line: np.ndarray = roads[other_id].reference_line
        if len(line) < 1 or len(other_line) < 1:
            return False
        index = 0 if end == "start" else len(line) - 1
        other_index = 0 if other_end == "start" else len(other_line) - 1
        dx = float(line[index, 0]) - float(other_line[other_index, 0])
        dy = float(line[index, 1]) - float(other_line[other_index, 1])
        return math.hypot(dx, dy) <= _CONTACT_TOLERANCE_M

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result once the child condition fires.

        The entity is guaranteed to exist by the
        :class:`EntityExistenceCondition` guard, and the child
        (``OrCondition`` / ``PersistentCondition``) has already passed
        when this method is called.

        Args:
            world: The CARLA world instance.
            elapsed: Elapsed time in seconds since the scenario started.

        Returns:
            :class:`ScenarioResult` with ``passed=True``.
        """
        return ScenarioResult(
            passed=True,
            message=(
                f"Entity '{self._entity_name}' has temporarily stopped"
                f" at a target position at {elapsed:.2f}s"
            ),
            elapsed_seconds=elapsed,
        )
