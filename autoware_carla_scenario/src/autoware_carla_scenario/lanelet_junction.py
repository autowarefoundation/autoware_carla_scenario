"""Whether a Lanelet2 lanelet lies in a junction: one judgment for every reader.

Autoware's Lanelet2 maps tag every lanelet inside an intersection with
``turn_direction`` (``straight``, ``left`` or ``right``) -- but not only
those: a turn pocket or turn-only lane before an intersection carries the tag
too, for the blinker (#3083).  Such an approach lane runs abreast of an
ordinary lane of the road, one without the tag; a lanelet inside the
intersection runs abreast of none.  So a junction lanelet is one with a
``turn_direction`` tag whose left and right neighbours (:func:`neighbour`,
lane-changeable or not) carry the tag too, or are not there.  The rule looks
one lane to either side, no further: a second pocket beside a first, which
is an approach lane, stays a junction lanelet, and readers that walk across
the lanes (the ODD's ``lane_count``) stop at a lane whose junction status
differs from their own.

Where the framework asks whether a lanelet is in a junction -- the ODD's
measure of the junction the ego is in (``odd.probes``), a sweep's
``is_junction`` constraint and its bindings (``sweeper``), a route search
(``route.geometry``) -- it asks :func:`is_junction_lanelet`, so where a
scenario is placed and what a run measures never disagree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet
    from lanelet2.routing import RoutingGraph

__all__ = ["TURN_DIRECTION_TAG", "is_junction_lanelet", "neighbour"]

#: The Lanelet2 tag every junction lanelet carries (and the approach lanes
#: before a junction that are tagged for the blinker).
TURN_DIRECTION_TAG = "turn_direction"


def neighbour(
    routing_graph: RoutingGraph, lanelet: ConstLanelet, left: bool
) -> Optional[ConstLanelet]:
    """The lanelet beside *lanelet*, to its left (or right), in its direction.

    The routing graph's left()/right() are the lane-changeable neighbours,
    adjacentLeft()/adjacentRight() the ones behind a solid line; both run in
    the lanelet's direction (``besides()`` would stop at a solid line).
    """
    there = routing_graph.left(lanelet) if left else routing_graph.right(lanelet)
    if there is None:
        if left:
            there = routing_graph.adjacentLeft(lanelet)
        else:
            there = routing_graph.adjacentRight(lanelet)
    return there


def is_junction_lanelet(lanelet: ConstLanelet, routing_graph: RoutingGraph) -> bool:
    """Whether *lanelet* lies in a junction.

    It has a ``turn_direction`` tag, and neither of its neighbours in
    *routing_graph* (:func:`neighbour`) lacks one: a tagged lanelet abreast
    of an untagged lane is an approach lane -- a turn pocket -- before the
    junction, not a lanelet in it (#3083).  One lane to either side only.
    """
    if TURN_DIRECTION_TAG not in lanelet.attributes:
        return False
    for left in (True, False):
        there = neighbour(routing_graph, lanelet, left)
        if there is not None and TURN_DIRECTION_TAG not in there.attributes:
            return False
    return True
