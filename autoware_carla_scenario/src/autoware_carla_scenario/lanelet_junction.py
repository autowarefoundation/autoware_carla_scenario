"""Whether a Lanelet2 lanelet lies in a junction: one judgment for every reader.

Autoware's Lanelet2 maps tag every lanelet inside an intersection with
``turn_direction`` (``straight``, ``left`` or ``right``) -- but not only
those: a turn pocket or turn-only lane before an intersection carries the tag
too, for the blinker (#3083).  So a tagged lanelet is an **approach lane**,
before the junction, when

* it runs abreast of an untagged lane: one of its left and right neighbours
  (:func:`neighbour`, lane-changeable or not, one lane to either side only)
  has no tag -- a pocket beside the road's ordinary lane; or
* it leads only into approach lanes: every lanelet following it (at least
  one) is one -- the flare a pocket forks off its lane through, tagged and
  beside no lane of its own, upstream of the pocket.

The second is applied along the predecessors to a fixed point, the least one:
a lanelet is an approach lane only when every way on through its following
tagged lanelets reaches one abreast of an untagged lane, so a loop of tagged
lanelets stays in the junction.  It reads at most
:data:`MAX_APPROACH_LANELETS` tagged lanelets past a lanelet, in id order,
and the answer is the same whatever order lanelets are asked in.  Every
other tagged lanelet is a **junction lanelet**.  An approach
lane between two junction lanelets -- one a short junction lanelet leads
into, with a lane of the road beside it -- reads as the road between two
junctions, and so does a tagged one between untagged lanes.

Where the framework asks whether a lanelet is in a junction -- the ODD's
measure of the junction the ego is in (``odd.probes``), a sweep's
``is_junction`` constraint and its bindings (``sweeper``), a route search
(``route.geometry``) -- it asks :func:`is_junction_lanelet`, so where a
scenario is placed and what a run measures never disagree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet
    from lanelet2.routing import RoutingGraph

__all__ = [
    "TURN_DIRECTION_TAG",
    "is_approach_lanelet",
    "is_junction_lanelet",
    "neighbour",
]

#: The Lanelet2 tag every junction lanelet carries (and the approach lanes
#: before a junction that are tagged for the blinker).
TURN_DIRECTION_TAG = "turn_direction"

#: How many tagged lanelets the "leads only into approach lanes" rule reads
#: past a lanelet: where the tagged lanelets reached through their following
#: lanelets are more, those left unread count as in the junction.
MAX_APPROACH_LANELETS = 64

#: The routing graph the approach lanes were last worked out for, and them:
#: one graph at a time, as the map's features are (``route.geometry``).
#: ``exact`` holds answers read off every tagged lanelet they depend on,
#: ``cut`` those of lanelets whose reading hit :data:`MAX_APPROACH_LANELETS`.
#: A walk reads neither (:func:`_settled`), so no answer depends on the order
#: lanelets are asked in.
_Memo = dict[tuple[int, bool], bool]
_APPROACH: list[tuple[Any, _Memo, _Memo]] = []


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


def _loaded_graph() -> RoutingGraph:
    """The loaded map's routing graph (``MapManager.routing_graph``)."""
    from .coordinate.map_manager import MapManager  # noqa: PLC0415

    return MapManager.get_instance().routing_graph


def _memo(routing_graph: RoutingGraph) -> tuple[_Memo, _Memo]:
    if not _APPROACH or _APPROACH[0][0] is not routing_graph:
        _APPROACH[:] = [(routing_graph, {}, {})]
    return _APPROACH[0][1], _APPROACH[0][2]


def _beside_the_road(routing_graph: RoutingGraph, lanelet: ConstLanelet) -> bool:
    """Whether a neighbour of tagged *lanelet* has no ``turn_direction`` tag."""
    for left in (True, False):
        there = neighbour(routing_graph, lanelet, left)
        if there is not None and TURN_DIRECTION_TAG not in there.attributes:
            return True
    return False


def _settled(routing_graph: RoutingGraph, lanelet: ConstLanelet) -> Optional[bool]:
    """*lanelet*'s answer where it needs no walk along the following
    lanelets: untagged (no), or abreast of an untagged lane (yes); ``None``
    otherwise.  Only what the lanelet and its neighbours say, so what a walk
    reads does not depend on the walks before it."""
    if TURN_DIRECTION_TAG not in lanelet.attributes:
        return False
    if _beside_the_road(routing_graph, lanelet):
        return True
    return None


def _key(lanelet: ConstLanelet) -> tuple[int, bool]:
    """A lanelet's id, and whether it is the inverted view of it: a lanelet
    passable both ways leads on either way round."""
    inverted = getattr(lanelet, "inverted", None)
    return int(lanelet.id), bool(inverted()) if callable(inverted) else False


def _approach(routing_graph: RoutingGraph, lanelet: ConstLanelet) -> bool:
    exact, cut = _memo(routing_graph)
    key = _key(lanelet)
    if key in exact:
        return exact[key]
    if key in cut:
        return cut[key]
    settled = _settled(routing_graph, lanelet)
    if settled is not None:
        exact[key] = settled
        return settled
    # The unsettled tagged lanelets the answer depends on, through the
    # following lanelets in id order, and what each leads into.
    reached: dict[tuple[int, bool], Any] = {key: lanelet}
    order: list[tuple[int, bool]] = [key]
    following: dict[tuple[int, bool], list[tuple[int, bool]]] = {}
    settled_keys: dict[tuple[int, bool], bool] = {}
    truncated = False
    for current in order:  # grows as it is walked
        ahead = sorted(routing_graph.following(reached[current]), key=_key)
        following[current] = [_key(ll) for ll in ahead]
        for after in ahead:
            after_key = _key(after)
            if after_key in reached or after_key in settled_keys:
                continue
            answer = _settled(routing_graph, after)
            if answer is not None:
                settled_keys[after_key] = answer
            elif len(order) < MAX_APPROACH_LANELETS:
                reached[after_key] = after
                order.append(after_key)
            else:
                truncated = True
                settled_keys[after_key] = False
    # The least fixed point: an unsettled lanelet is an approach lane once
    # every lanelet it leads into (one at least) is.  Each pass settles one
    # more or stops, so it ends within len(order) passes.
    approach = dict.fromkeys(order, False)
    changed = True
    while changed:
        changed = False
        for current in order:
            if approach[current] or not following[current]:
                continue
            if all(
                approach[after] if after in approach else settled_keys[after]
                for after in following[current]
            ):
                approach[current] = True
                changed = True
    if truncated:
        cut[key] = approach[key]
    else:
        exact.update(approach)
    return approach[key]


def is_approach_lanelet(
    lanelet: ConstLanelet, routing_graph: Optional[RoutingGraph] = None
) -> bool:
    """Whether *lanelet* is a ``turn_direction``-tagged approach lane before a
    junction, by *routing_graph* -- by default the loaded map's
    (``MapManager.routing_graph``): abreast of an untagged lane, or leading
    only into approach lanes (the module's rule, #3083)."""
    graph = _loaded_graph() if routing_graph is None else routing_graph
    return _approach(graph, lanelet)


def is_junction_lanelet(
    lanelet: ConstLanelet, routing_graph: Optional[RoutingGraph] = None
) -> bool:
    """Whether *lanelet* lies in a junction, by *routing_graph* -- by default
    the loaded map's (``MapManager.routing_graph``).

    It has a ``turn_direction`` tag and is no approach lane
    (:func:`is_approach_lanelet`): neither abreast of an untagged lane, nor
    leading only into approach lanes (#3083).
    """
    if TURN_DIRECTION_TAG not in lanelet.attributes:
        return False
    return not is_approach_lanelet(lanelet, routing_graph)
