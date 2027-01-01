"""Whether a Lanelet2 lanelet lies in a junction: one judgment for every reader.

Autoware's Lanelet2 maps tag every lanelet inside an intersection with
``turn_direction`` (``straight``, ``left`` or ``right``) -- but not only
those: a turn pocket or turn-only lane before an intersection carries the tag
too, for the blinker (#3083).  So a tagged lanelet is an **approach lane**,
before the junction, when

* it runs abreast of an untagged lane: one of its left and right neighbours
  (:func:`neighbour`, lane-changeable or not, one lane to either side only)
  has no tag -- a pocket beside the road's ordinary lane; or
* it is a flare: the lanelet a pocket forks off its lane through, tagged and
  beside no lane of its own.  Every lanelet following it (at least one) is
  an approach lane, and every lanelet before it (at least one) is one too,
  or an untagged lane that goes on untagged beside it -- the lane it forks
  off.

The second is worked out over the tagged lanelets beside no untagged lane
that are joined to the lanelet along their following and previous lanelets:
each must reach a pocket through them ahead and a fork behind, both least
fixed points, so a loop of tagged lanelets stays in the junction; and one
leading into, or coming from, a lanelet that is then no flare is none either.
So a junction lanelet a pocket follows (road, junction lanelet, pocket)
stays in the junction: the road before it turns into it alone, or into other
junction lanelets, and goes on untagged nowhere.  It reads at most
:data:`MAX_APPROACH_LANELETS` such lanelets, walked breadth first from the
lanelet asked, each one's following and then previous lanelets sorted by
:func:`lanelet_key` -- those beyond count as in the junction -- and, within
that, the answer is the same whatever order lanelets are asked in.  Every other tagged lanelet is a
**junction lanelet**.  A pocket between two junction lanelets -- one a short
junction lanelet leads into, with a lane of the road beside it -- reads as
the road between two junctions, and so does a pocket between two untagged
lanelets.

The pocket rule reads a lanelet's neighbours, which only a routing graph
has: given none, and with no map loaded (``MapManager``), the tag alone
says, as before #3083 -- every tagged lanelet is a junction lanelet.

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
    "lanelet_key",
    "neighbour",
]

#: The Lanelet2 tag every junction lanelet carries (and the approach lanes
#: before a junction that are tagged for the blinker).
TURN_DIRECTION_TAG = "turn_direction"

#: How many tagged lanelets beside no untagged lane the flare rule reads,
#: joined to a lanelet along the following and previous lanelets: those
#: beyond count as in the junction.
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


def _loaded_graph() -> Optional[RoutingGraph]:
    """The loaded map's routing graph (``MapManager.routing_graph``), or
    ``None`` while no map is loaded."""
    from .coordinate.map_manager import MapManager  # noqa: PLC0415

    manager = MapManager.get_instance()
    try:
        manager.lanelet_map
    except RuntimeError:  # "MapManager is not initialized"
        return None
    return manager.routing_graph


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


def lanelet_key(lanelet: ConstLanelet) -> tuple[int, bool]:
    """A lanelet's id, and whether it is the inverted view of it: a lanelet
    passable both ways leads on either way round, and is judged each way."""
    inverted = getattr(lanelet, "inverted", None)
    return int(lanelet.id), bool(inverted()) if callable(inverted) else False


_key = lanelet_key


def _goes_on_beside(routing_graph: RoutingGraph, lanelet: ConstLanelet) -> bool:
    """Whether untagged *lanelet* goes on into an untagged lanelet: the lane a
    flare forks off."""
    return any(
        TURN_DIRECTION_TAG not in after.attributes
        for after in routing_graph.following(lanelet)
    )


_Key = tuple[int, bool]


def _least(
    order: list[_Key],
    links: dict[_Key, list[_Key]],
    outside: dict[_Key, bool],
) -> dict[_Key, bool]:
    """The least fixed point of "every lanelet it is linked to (one at least)
    holds": from none holding, each pass settles one more or stops, so it
    ends within ``len(order)`` passes, and a loop never holds."""
    holds = dict.fromkeys(order, False)
    changed = True
    while changed:
        changed = False
        for current in order:
            if holds[current] or not links[current]:
                continue
            if all(
                holds[other] if other in holds else outside[other]
                for other in links[current]
            ):
                holds[current] = True
                changed = True
    return holds


def _flares(
    order: list[_Key],
    ahead: dict[_Key, list[_Key]],
    behind: dict[_Key, list[_Key]],
    into: dict[_Key, bool],
    out_of: dict[_Key, bool],
) -> dict[_Key, bool]:
    """Which of the walked lanelets are flares: leading only into approach
    lanes, and coming only from approach lanes or the lane they fork off.

    Each half is a least fixed point on its own -- reaching a pocket ahead,
    and a fork behind, through such lanelets -- and a lanelet is a candidate
    when both hold.  Then a candidate one of whose lanelets, ahead or behind,
    is no longer one is dropped, until none is: so no flare leads into, or
    comes from, a junction lanelet."""
    downstream = _least(order, ahead, into)
    upstream = _least(order, behind, out_of)
    flare = {k: downstream[k] and upstream[k] for k in order}
    changed = True
    while changed:
        changed = False
        for current in order:
            if not flare[current]:
                continue
            if not all(
                flare[other] if other in flare else into[other]
                for other in ahead[current]
            ) or not all(
                flare[other] if other in flare else out_of[other]
                for other in behind[current]
            ):
                flare[current] = False
                changed = True
    return flare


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
    # The unsettled tagged lanelets joined to it, along the following and the
    # previous lanelets, breadth first, each one's sorted by lanelet_key; and
    # what each leads into and comes from.
    reached: dict[tuple[int, bool], Any] = {key: lanelet}
    order: list[tuple[int, bool]] = [key]
    ahead: dict[tuple[int, bool], list[tuple[int, bool]]] = {}
    behind: dict[tuple[int, bool], list[tuple[int, bool]]] = {}
    #: Lanelets outside the walk: as a following lanelet, whether it is an
    #: approach lane; as a previous one, whether a flare may come from it.
    into: dict[tuple[int, bool], bool] = {}
    out_of: dict[tuple[int, bool], bool] = {}
    truncated = False

    def reach(other: Any, outside: dict[tuple[int, bool], bool], forward: bool) -> None:
        nonlocal truncated
        other_key = _key(other)
        if other_key in reached or other_key in outside:
            return
        answer = _settled(routing_graph, other)
        if answer is None and len(order) < MAX_APPROACH_LANELETS:
            reached[other_key] = other
            order.append(other_key)
            return
        if answer is None:
            truncated = True
            outside[other_key] = False
        elif forward or answer:
            outside[other_key] = answer
        else:
            outside[other_key] = _goes_on_beside(routing_graph, other)

    for current in order:  # grows as it is walked
        here = reached[current]
        following = sorted(routing_graph.following(here), key=_key)
        previous = sorted(routing_graph.previous(here), key=_key)
        ahead[current] = [_key(ll) for ll in following]
        behind[current] = [_key(ll) for ll in previous]
        for after in following:
            reach(after, into, True)
        for before in previous:
            reach(before, out_of, False)
    approach = _flares(order, ahead, behind, into, out_of)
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
    (``MapManager.routing_graph``): abreast of an untagged lane, or a flare
    forking off a lane into approach lanes (the module's rule, #3083).  With
    neither a graph given nor a map loaded, none is."""
    graph = _loaded_graph() if routing_graph is None else routing_graph
    if graph is None:
        # No graph to read the neighbours off: the tag alone, as before #3083.
        return False
    return _approach(graph, lanelet)


def is_junction_lanelet(
    lanelet: ConstLanelet, routing_graph: Optional[RoutingGraph] = None
) -> bool:
    """Whether *lanelet* lies in a junction, by *routing_graph* -- by default
    the loaded map's (``MapManager.routing_graph``).  With neither a graph
    given nor a map loaded, the tag alone says: the pocket rule reads a
    lanelet's neighbours, which only a routing graph has.

    It has a ``turn_direction`` tag and is no approach lane
    (:func:`is_approach_lanelet`): neither abreast of an untagged lane, nor
    a flare forking off a lane into approach lanes (#3083).
    """
    if TURN_DIRECTION_TAG not in lanelet.attributes:
        return False
    return not is_approach_lanelet(lanelet, routing_graph)
