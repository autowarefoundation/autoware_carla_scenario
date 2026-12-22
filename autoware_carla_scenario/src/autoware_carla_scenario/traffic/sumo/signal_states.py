"""The signal states the SUMO backend sets, from CARLA's lights and SUMO's programs.

With ``traffic_light_authority=carla``, CARLA's lights switch the SUMO links
they are matched to, and the links no CARLA light switches -- a bicycle ride's,
a pedestrian crossing's -- follow the vehicle links they go with or cross; any
other link of the junction runs on SUMO's own program (:func:`program_state`).
:mod:`.backend` reads the states off TraCI and writes them back; what it
writes is decided here, from strings and indices alone, as are SUMO's step
per CARLA tick and the links a program lets go together, and which links a
crossing, a bicycle ride or SUMO's own program is matched to, from the
junction's controlled links as TraCI lists them.

Pure functions of plain values, so they are tested without either simulator.
"""

from __future__ import annotations

import math
from typing import Optional, TypeVar

_Link = TypeVar("_Link")

__all__ = [
    "CARLA_TO_SUMO_SIGNAL",
    "DARK_SIGNAL_STATES",
    "SECONDARY_SIGNAL_STATES",
    "SUMO_TO_CARLA_SIGNAL",
    "carla_light_state",
    "clear_state",
    "crossing_links",
    "first_lanes",
    "green_together",
    "lane_edge",
    "leading_claims",
    "link_states",
    "movement_links",
    "permissive_links",
    "program_state",
    "restrictive_state",
    "ride_state",
    "sumo_step",
    "unfollowed_links",
    "vehicle_links",
]

#: CARLA's light state names -> the SUMO link state a CARLA light sets.
#:
#: A light switched ``Off`` (a dark junction: the ``off`` phase of a signal
#: controller, ``TrafficSignalAction(state=Off)``) is SUMO's ``o``, "off,
#: blinking": the link is a minor one, whose vehicles give way by the
#: junction's right-of-way rules, as drivers do at a dark signal.  Not ``O``,
#: "off, no signal", which gives the link the right of way: set on every link
#: of a junction, it would let crossing streams drive as if each had priority.
#: ``Unknown`` has no SUMO state -- it says nothing of what the light shows --
#: so the link keeps the state it has (:func:`link_states`).
CARLA_TO_SUMO_SIGNAL: dict[str, str] = {
    "Red": "r",
    "Yellow": "y",
    "Green": "G",
    "Off": "o",
}
#: SUMO's link states -> the CARLA light state name each shows as: red-yellow
#: (``u``, the light about to turn green) and a green right-turn arrow a
#: driver must stop at first (``s``, a right turn on red) stop a driver as
#: red does, and a light switched off (``o`` blinking, ``O`` dark) is
#: CARLA's ``Off``.
SUMO_TO_CARLA_SIGNAL: dict[str, str] = {
    "r": "Red",
    "u": "Red",
    "s": "Red",
    "y": "Yellow",
    "g": "Green",
    "G": "Green",
    "o": "Off",
    "O": "Off",
}


#: SUMO's link states of a signal switched off: ``o`` blinking (give way),
#: ``O`` no signal (right of way).
DARK_SIGNAL_STATES = "oO"

#: The link states :func:`carla_light_state` lets any other state of the same
#: light win over: a light switched off, and a right turn on red, say nothing
#: of the movements the light's other links make.
SECONDARY_SIGNAL_STATES = "soO"


def carla_light_state(states: str) -> Optional[str]:
    """The CARLA light state name of a light switching links in *states*
    (SUMO's states of its links, in the order they are set).

    The last link's with a regular state (``r u y g G``), as a light set once
    per link ends up showing; only a light with none of those shows its last
    :data:`SECONDARY_SIGNAL_STATES` link's.  ``None`` if no link's state
    maps to a CARLA one.
    """
    regular: Optional[str] = None
    secondary: Optional[str] = None
    for state in states:
        name = SUMO_TO_CARLA_SIGNAL.get(state)
        if name is None:
            continue
        if state in SECONDARY_SIGNAL_STATES:
            secondary = name
        else:
            regular = name
    return regular if regular is not None else secondary


#: CARLA's light states from the most restrictive down, as
#: :func:`restrictive_state` ranks those of the lights sharing one SUMO link:
#: a light switched ``Off`` has the link give way, which holds back more than
#: a ``Green`` that gives it the right of way.
_RESTRICTIVE_ORDER = ("Red", "Yellow", "Off", "Green")


def restrictive_state(names: list[str]) -> str:
    """The state of a SUMO link several CARLA lights switch: the most
    restrictive of their state *names* (``Red``, then ``Yellow``, ``Off``
    and ``Green``).

    ``Unknown`` -- or any other name -- says nothing of what a light shows,
    so it decides only when no light shows anything else; a single light's
    state is its own.
    """
    for name in _RESTRICTIVE_ORDER:
        if name in names:
            return name
    return names[-1] if names else "Unknown"


def movement_links(
    links: dict[_Link, list[tuple[str, tuple[float, float]]]],
    exits: list[tuple[float, float]],
    tolerance: float,
) -> list[_Link]:
    """Those of a light's SUMO *links* that make its own movement.

    A light's links are every link leaving the lane it stands at -- roadgen's
    traces answer per lane, as does a match by position -- but a light standing
    on one connecting road of a junction governs only the movement onto the
    road that one leads to.  *exits* are where its movements leave the junction
    (SUMO coordinates); each picks the edge of the outgoing lane starting
    nearest it, within *tolerance* metres, and the links into such an edge are
    kept.

    Args:
        links: Each link -> its connections' outgoing lanes, as ``(edge, the
            lane's first point)``.
        exits: Where the light's movements leave the junction; none for a light
            that governs its whole lane, standing before the junction.
        tolerance: How far an exit may be from the lane it is matched to.

    Returns:
        The links kept, in the order given: all of them when there are no
        *exits*, or none of them lies within *tolerance* of a lane.
    """
    lanes = [lane for outs in links.values() for lane in outs]
    edges: set[str] = set()
    for exit_point in exits:
        if not lanes:
            break
        edge, start = min(lanes, key=lambda lane: math.dist(lane[1], exit_point))
        if math.dist(start, exit_point) <= tolerance:
            edges.add(edge)
    if not edges:
        return list(links)
    return [link for link, outs in links.items() if any(e in edges for e, _ in outs)]


def leading_claims(
    outs: list[tuple[str, tuple[float, float]]],
    exits: list[list[tuple[float, float]]],
    slack: float,
) -> tuple[list[int], int]:
    """The lights claiming one SUMO link, the one whose movement it is first.

    Lights of movements SUMO does not tell apart -- two connecting roads onto
    one road, from a lane SUMO has as one -- can claim one link; they are
    rarely green together, so the link cannot take the state of all of them
    without being held red for good.  It follows the light whose movement
    leaves the junction nearest the link's outgoing lanes instead, and those
    within *slack* metres of it: the other heads of the same movement.  Only
    lights none of whose movements is known all lead.

    Args:
        outs: The link's connections' outgoing lanes, as ``(edge, the lane's
            first point)``.
        exits: Each claiming light's exits from the junction
            (:func:`movement_links`); none for a light standing before it.
        slack: How much further than the nearest a light's movement may leave
            the junction and still switch the link.

    Returns:
        The lights' indices, nearest first (in the order given among equals),
        and how many lead -- switch the link; all of them when no light's
        movement is known.
    """
    distances = [
        min(
            (math.dist(start, point) for _edge, start in outs for point in points),
            default=math.inf,
        )
        for points in exits
    ]
    order = sorted(range(len(exits)), key=lambda i: distances[i])
    if not order or math.isinf(distances[order[0]]):
        return order, len(order)
    best = distances[order[0]]
    return order, sum(1 for d in distances if d <= best + slack)


def sumo_step(tick: float, step_length: Optional[float]) -> tuple[float, int]:
    """SUMO's step length and how many steps it makes per CARLA *tick*.

    Raises:
        ValueError: If *step_length* is longer than the tick, does not divide
            it, or is not a whole number of milliseconds -- SUMO's clock counts
            those, so it would round the step and drift from CARLA's.  With no
            *step_length*, if the tick itself is not a whole number of
            milliseconds (1/30 s), for the same reason.
    """
    if step_length is None:
        tick_millis = tick * 1000.0
        if round(tick_millis) < 1 or abs(tick_millis - round(tick_millis)) > 1e-6:
            raise ValueError(
                f"traffic=sumo needs the world's fixed_delta_seconds ({tick:g} s) "
                "in whole milliseconds: SUMO steps once per CARLA tick, and its "
                "clock counts milliseconds, so it would round the step and drift "
                "from CARLA's"
            )
        return tick, 1
    millis = step_length * 1000.0
    # Reject steps that round to zero on SUMO's clock before dividing by them.
    steps = round(tick / step_length) if round(millis) >= 1 else 0
    if (
        steps < 1
        or abs(steps * step_length - tick) > 1e-6 * max(tick, 1.0)
        or abs(millis - round(millis)) > 1e-6
    ):
        raise ValueError(
            f"traffic.options.step_length_s ({step_length:g} s) must divide the "
            f"world's fixed_delta_seconds ({tick:g} s) in whole milliseconds: "
            "SUMO makes a whole number of steps per CARLA tick, and its clock "
            "counts milliseconds"
        )
    return tick / steps, steps


def green_together(phases: list[str], index: int) -> set[int]:
    """The links green in a phase of *phases* where link *index* is green."""
    together: set[int] = set()
    for state in phases:
        if index < len(state) and state[index] in "Gg":
            for i, c in enumerate(state):
                if c in "Gg":
                    together.add(i)
    return together


def permissive_links(phases: list[str], switched: set[int]) -> set[int]:
    """The links of *switched* that some phase of *phases* shows as a
    permissive green (``g``), also one that is ``G`` in another phase (a
    protected, then permissive turn): a CARLA Green does not say which."""
    permissive: set[int] = set()
    for state in phases:
        for index in switched:
            if index < len(state) and state[index] == "g":
                permissive.add(index)
    return permissive


def clear_state(states: list[str]) -> str:
    """The state of a link that may go only while the vehicle links it
    crosses, in *states*, are held: ``G`` while every one is red; ``o``
    (give way) while every one is red or switched off and some are off, as
    at a dark junction, where nothing holds them; ``r`` otherwise."""
    dark = False
    for state in states:
        if state in DARK_SIGNAL_STATES:
            dark = True
        elif state not in "rR":
            return "r"
    return "o" if dark else "G"


def ride_state(follows: str, states: list[str]) -> str:
    """The state of a bicycle ride's signal link, from the *states* of the
    vehicle links it *follows* (``with``) or must be clear of (``clear``,
    :func:`clear_state`).  Riding with traffic switched off, it gives way as
    that traffic does (``o``)."""
    if follows == "clear":
        return clear_state(states)
    if any(state in "Gg" for state in states):
        return "g"  # with the traffic, giving way as a bicycle does
    if any(state in "yY" for state in states):
        return "y"
    if any(state in DARK_SIGNAL_STATES for state in states):
        return "o"
    return "r"


#: How near a phase boundary of SUMO's own program a time counts as on it,
#: seconds (:func:`program_state`): SUMO's clock counts milliseconds, so this
#: only absorbs the floats' rounding (enough up to about 1e7 s of simulated
#: time, where their spacing grows past it).
_BOUNDARY_S = 1e-9


def program_state(
    phases: list[tuple[str, float]], phase: int, ends_at: float, now: float
) -> str:
    """The state SUMO's own program of a junction shows at *now*, seconds:
    it was in phase *phase* of *phases* (each phase's state and duration),
    which ends at *ends_at*, when it was read.

    Once a junction's state is set (``setRedYellowGreenState``), SUMO runs a
    fixed "online" program there instead, which never switches a link
    nothing sets; this goes on with the program the junction had, a phase
    after another and round again, at each phase's duration (an actuated
    program's phases at their default ones).  The phase it was read in when
    the durations add up to nothing.

    A phase boundary is taken within :data:`_BOUNDARY_S` of where the floats
    put it: ``32.8 - 2.8`` is a hair short of 30 s, and a whole cycle on must
    show the next phase again, not hold the last one a step longer (#3333).
    """
    state = phases[phase][0]
    if now < ends_at - _BOUNDARY_S:
        return state
    cycle = 0.0
    for _state, duration in phases:
        cycle += max(duration, 0.0)
    if cycle <= _BOUNDARY_S:
        return state
    over = max(math.fmod(now - ends_at, cycle), 0.0)
    if over > cycle - _BOUNDARY_S:
        over = 0.0  # a whole number of cycles, a hair short
    index = phase
    for _ in range(len(phases)):
        index = (index + 1) % len(phases)
        state, duration = phases[index]
        if over < duration - _BOUNDARY_S:
            return state
        over -= max(duration, 0.0)
    return state  # a safety net against rounding: the walk finds one


def link_states(
    current: str,
    carla: dict[int, str],
    permissive: set[int],
    rides: list[tuple[int, str, list[int]]],
    crossings: list[tuple[int, list[int]]],
    own: str = "",
) -> str:
    """The state to set a traffic light's links to.

    Args:
        current: The state SUMO shows now, kept where nothing below sets one.
        carla: Link index -> the state name of the CARLA light switching it
            (:data:`CARLA_TO_SUMO_SIGNAL`); ``Unknown``, which has no SUMO
            state, keeps the link's.
        permissive: The links a CARLA Green sets to a permissive green
            (``g``), as some phase of SUMO's own program shows them
            (:func:`permissive_links`); the rest get ``G``.
        rides: Each bicycle ride's link, how it follows (``with`` or
            ``clear``) and the vehicle links it follows (:func:`ride_state`).
        crossings: Each pedestrian crossing's link and the vehicle links over
            the road it crosses: it walks while every one of them is red, and
            gives way while they are red or switched off
            (:func:`clear_state`).
        own: The state SUMO's own program shows now (:func:`program_state`),
            which every link no CARLA light switches takes (a ride's and a
            crossing's are then set from the vehicle links); empty to keep
            *current* there.
    """
    state = list(current)
    for index in range(min(len(own), len(state))):
        if index not in carla:
            state[index] = own[index]
    for index, name in carla.items():
        if name not in CARLA_TO_SUMO_SIGNAL:
            continue
        char = CARLA_TO_SUMO_SIGNAL[name]
        if char == "G" and index in permissive:
            char = "g"  # a permissive green in SUMO's program stays one
        state[index] = char
    # A bicycle ride goes with the traffic beside it, or crosses while the
    # traffic it crosses is held; before the crossings, which wait for it as
    # for any vehicle over their road.
    for index, follows, links in rides:
        state[index] = ride_state(follows, [state[i] for i in links])
    # A crossing walks while nothing drives over the road it crosses: the
    # CARLA lights decide the vehicles, and with them the people.
    for index, foes in crossings:
        state[index] = clear_state([state[foe] for foe in foes])
    return "".join(state)


def lane_edge(lane_id: str) -> str:
    """The edge of SUMO lane *lane_id*: its id up to the last ``_`` (SUMO
    names a lane ``<edge>_<index>``); the whole id if it has none."""
    return lane_id.rsplit("_", 1)[0]


def crossing_links(
    controlled: list[list[tuple[str, str, str]]],
    crossings: dict[str, frozenset[str]],
) -> list[tuple[int, list[int]]]:
    """Each signalled pedestrian crossing's link of a junction, and the
    vehicle links it waits for.

    Args:
        controlled: The junction's controlled links, by link index: each
            index's (incoming lane, outgoing lane, via lane) connections
            (``trafficlight.getControlledLinks()``).
        crossings: Each crossing edge, and the roads it crosses
            (:func:`.network.crossing_edges`).

    Returns:
        Each link into a crossing, in the order found, with the sorted
        indices of the vehicle links into or out of a road it crosses.
    """
    vehicles: list[tuple[int, str, str]] = []
    walks: list[tuple[int, frozenset[str]]] = []
    for index, links in enumerate(controlled):
        for in_lane, out_lane, _via in links:
            to_edge = lane_edge(out_lane)
            if to_edge in crossings:
                walks.append((index, crossings[to_edge]))
            else:
                vehicles.append((index, lane_edge(in_lane), to_edge))
    out: list[tuple[int, list[int]]] = []
    for index, roads in walks:
        waits: set[int] = set()
        for i, src, dst in vehicles:
            if src in roads or dst in roads:
                waits.add(i)
        out.append((index, sorted(waits)))
    return out


def unfollowed_links(
    width: int,
    switched: set[int],
    rides: list[tuple[int, str, list[int]]],
    crossings: list[tuple[int, list[int]]],
) -> list[int]:
    """The links of a junction of *width* links that neither a CARLA light
    switches (*switched*) nor a bicycle ride's (*rides*) or a crossing's
    (*crossings*) state follows: the ones left on SUMO's own program."""
    followed = set(switched)
    for index, _follows, _links in rides:
        followed.add(index)
    for index, _foes in crossings:
        followed.add(index)
    return [index for index in range(width) if index not in followed]


def first_lanes(
    controlled: list[list[tuple[str, str, str]]],
) -> dict[int, tuple[str, str]]:
    """The (incoming, outgoing) lane of the first connection of each link
    index of *controlled* (``trafficlight.getControlledLinks()``) that has
    one, in index order."""
    lanes: dict[int, tuple[str, str]] = {}
    for index, links in enumerate(controlled):
        for in_lane, out_lane, _via in links:
            if index not in lanes:
                lanes[index] = (in_lane, out_lane)
    return lanes


def vehicle_links(kinds: dict[int, tuple[str, str]]) -> list[int]:
    """The link indices of *kinds* (each link's incoming and outgoing lane
    kind: ``road``, ``bicycle`` or ``other``) that go from road to road, in
    the order of *kinds*."""
    return [index for index, kind in kinds.items() if kind == ("road", "road")]
