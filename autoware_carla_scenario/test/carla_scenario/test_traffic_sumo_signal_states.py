"""traffic.sumo.signal_states: the same states as the backend set before the split.

Each ``_before_*`` below is the code as it stood in ``traffic/sumo/backend.py``
before it moved out (#811), verbatim but for reading the CARLA light's state
name and SUMO's state from arguments instead of the light and TraCI.  A CARLA
light switched ``Off`` and the links switched off by one (``o``, ``O``) are
handled since (#2061), so the comparisons leave them out and the tests at the
end cover them.

The junction link matching moved here later (#2364): ``_before_match_*``
are the pure parts of the backend's ``_match_crossings``,
``_match_own_programs`` and ``_match_bicycle_rides`` verbatim, reading the
controlled links, crossings and lane kinds from arguments instead of TraCI and
sumolib.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.traffic.sumo.signal_states import (
    CARLA_TO_SUMO_SIGNAL,
    SUMO_TO_CARLA_SIGNAL,
    carla_light_state,
    green_together,
    clear_state,
    crossing_links,
    first_lanes,
    lane_edge,
    leading_claims,
    link_states,
    movement_links,
    permissive_links,
    program_state,
    restrictive_state,
    ride_state,
    unfollowed_links,
    vehicle_links,
)

_CARLA_TO_SUMO_SIGNAL = {"Red": "r", "Yellow": "y", "Green": "G"}
_SUMO_TO_CARLA_SIGNAL = {
    "r": "Red",
    "u": "Red",
    "s": "Red",
    "y": "Yellow",
    "g": "Green",
    "G": "Green",
    "o": "Off",
    "O": "Off",
}


def _before_ride_state(follows: str, states: list[str]) -> str:
    if follows == "clear":
        return "G" if all(state in "rR" for state in states) else "r"
    if any(state in "Gg" for state in states):
        return "g"  # with the traffic, giving way as a bicycle does
    if any(state in "yY" for state in states):
        return "y"
    return "r"


def _before_green_together(phases: list[str], index: int) -> set[int]:
    together: set[int] = set()
    for state in phases:
        if index < len(state) and state[index] in "Gg":
            together.update(i for i, c in enumerate(state) if c in "Gg")
    return together


def _before_permissive(phases: list[str], switched: set[int]) -> set[int]:
    """``_match_permissive``'s set for one tls."""
    return {
        index
        for state in phases
        for index in switched
        if index < len(state) and state[index] == "g"
    }


def _before_signals_to_sumo(
    current: str,
    lights: dict[int, str],
    permissive: set[int],
    bicycle_rides: list[tuple[int, str, list[int]]],
    crossing_links: list[tuple[int, list[int]]],
) -> str:
    """``_signals_to_sumo``'s loop body for one tls."""
    state = list(current)
    for index, name in lights.items():
        char = _CARLA_TO_SUMO_SIGNAL.get(name)
        if char is None:
            continue
        if char == "G" and index in permissive:
            char = "g"  # a permissive green in SUMO's program stays one
        state[index] = char
    for index, follows, links in bicycle_rides:
        state[index] = _before_ride_state(follows, [state[i] for i in links])
    for index, foes in crossing_links:
        clear = all(state[foe] in "rR" for foe in foes)
        state[index] = "G" if clear else "r"
    return "".join(state)


def test_the_signal_tables_are_unchanged() -> None:
    # Off is SUMO's "off, blinking" since #2061.
    assert CARLA_TO_SUMO_SIGNAL == {**_CARLA_TO_SUMO_SIGNAL, "Off": "o"}
    assert SUMO_TO_CARLA_SIGNAL == _SUMO_TO_CARLA_SIGNAL


def test_every_sumo_signal_state_shows_as_a_carla_light_state() -> None:
    """Red-yellow and a stop sign stop as red does, a light switched off is
    Off: none leaves the CARLA light as it was (#1988)."""
    import typesafe_carla.carla as carla

    for state in "rugGysoO":
        name = SUMO_TO_CARLA_SIGNAL[state]
        assert hasattr(carla.TrafficLightState, name)
    assert SUMO_TO_CARLA_SIGNAL["u"] == "Red"
    assert SUMO_TO_CARLA_SIGNAL["s"] == "Red"
    assert SUMO_TO_CARLA_SIGNAL["o"] == SUMO_TO_CARLA_SIGNAL["O"] == "Off"


@pytest.mark.parametrize(
    ("states", "shown"),
    [
        ("G", "Green"),
        ("GO", "Green"),
        ("Go", "Green"),
        ("Gs", "Green"),
        ("sG", "Green"),
        ("OG", "Green"),
        ("rG", "Green"),  # the last regular link, as before
        ("Gr", "Red"),
        ("Gu", "Red"),
        ("uy", "Yellow"),
        ("O", "Off"),
        ("so", "Off"),  # no regular link: the last of the others
        ("os", "Red"),
        ("", None),
        ("R", None),  # not a SUMO state
    ],
)
def test_a_light_shows_its_regular_links_over_off_and_turn_on_red(
    states: str, shown: str | None
) -> None:
    """A light off, or a right turn on red, on one of a light's links does
    not make it show Off or Red over a green on another (#1988)."""
    assert carla_light_state(states) == shown


def test_a_carla_light_over_several_sumo_links_shows_their_regular_state() -> None:
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    class Light:
        def __init__(self) -> None:
            self.state = carla.TrafficLightState.Red

        def get_state(self) -> Any:
            return self.state

        def set_state(self, state: Any) -> None:
            self.state = state

    for links, shown in (
        ("GO", carla.TrafficLightState.Green),
        ("Gs", carla.TrafficLightState.Green),
        ("sG", carla.TrafficLightState.Green),
        ("oO", carla.TrafficLightState.Off),
    ):
        backend = SumoTrafficBackend()
        light = Light()
        backend._signals = {("j", 0): (light,), ("j", 1): (light,)}
        backend._traci = SimpleNamespace(
            trafficlight=SimpleNamespace(
                getRedYellowGreenState=lambda tls, links=links: links
            )
        )
        backend._signals_to_carla()
        assert int(light.state) == int(shown), links


def _state(rng: random.Random, size: int, alphabet: str = "rRyYgGos") -> str:
    return "".join(rng.choice(alphabet) for _ in range(size))


#: Link states but those of a signal switched off, whose rides and crossings
#: #2061 changed.
_LIT = "rRyYgGs"


@pytest.mark.parametrize("seed", range(20))
def test_link_states_sets_what_the_backend_set(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(50):
        size = rng.randint(1, 12)
        links = list(range(size))
        current = _state(rng, size)
        names = ["Red", "Yellow", "Green", "Unknown"]
        lights = {i: rng.choice(names) for i in rng.sample(links, rng.randint(0, size))}
        permissive = set(rng.sample(links, rng.randint(0, size)))
        # A link SUMO shows switched off keeps it unless a light sets it; no
        # ride or crossing goes by such a link, whose rules #2061 changed.
        lit = [
            i
            for i in links
            if current[i] not in "oO" or lights.get(i, "Unknown") != "Unknown"
        ]
        rides: list[tuple[int, str, list[int]]] = [
            (
                rng.choice(links),
                rng.choice(["with", "clear"]),
                rng.sample(lit, rng.randint(0, len(lit))),
            )
            for _ in range(rng.randint(0, 3))
        ]
        crossings: list[tuple[int, list[int]]] = [
            (rng.choice(links), rng.sample(lit, rng.randint(0, len(lit))))
            for _ in range(rng.randint(0, 3))
        ]
        args: tuple[Any, ...] = (current, lights, permissive, rides, crossings)
        assert link_states(*args) == _before_signals_to_sumo(*args)


def test_link_states_keeps_a_permissive_green_after_a_red() -> None:
    """#807: a permissive link gets ``g`` on every CARLA Green, whatever the
    state SUMO shows."""
    shown = "Gg"
    seen = []
    for name in ("Green", "Yellow", "Red", "Green"):
        shown = link_states(shown, {0: name, 1: name}, {1}, [], [])
        seen.append(shown)
    assert seen == ["Gg", "yy", "rr", "Gg"]


@pytest.mark.parametrize("seed", range(10))
def test_the_program_reads_are_what_the_backend_read(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(50):
        phases = [_state(rng, rng.randint(0, 8)) for _ in range(rng.randint(0, 6))]
        switched = set(rng.sample(range(10), rng.randint(0, 10)))
        assert permissive_links(phases, switched) == _before_permissive(
            phases, switched
        )
        index = rng.randint(0, 9)
        assert green_together(phases, index) == _before_green_together(phases, index)


@pytest.mark.parametrize("follows", ["with", "clear", "other"])
def test_ride_state_is_unchanged(follows: str) -> None:
    rng = random.Random(follows)
    for _ in range(200):
        states = list(_state(rng, rng.randint(0, 5), _LIT))
        assert ride_state(follows, states) == _before_ride_state(follows, states)


def test_a_carla_light_switched_off_is_off_in_sumo() -> None:
    """#2061: a dark junction is SUMO's "off, blinking" (``o``), whose
    vehicles give way, not the colour the link had last; Unknown says
    nothing, so the link keeps its state."""
    assert link_states("GGrr", {0: "Off", 2: "Off"}, set(), [], []) == "oGor"
    # A permissive link is off as any other.
    assert link_states("rrgG", {0: "Off", 2: "Off"}, {2}, [], []) == "oroG"
    assert link_states("Gr", {0: "Unknown", 1: "Unknown"}, set(), [], []) == "Gr"
    # And back on.
    assert link_states("oo", {0: "Green", 1: "Red"}, set(), [], []) == "Gr"


def test_off_round_trips_between_carla_and_sumo() -> None:
    assert SUMO_TO_CARLA_SIGNAL[CARLA_TO_SUMO_SIGNAL["Off"]] == "Off"
    assert carla_light_state(CARLA_TO_SUMO_SIGNAL["Off"]) == "Off"


@pytest.mark.parametrize(
    ("states", "shown"),
    [
        ([], "G"),
        (["r", "R"], "G"),
        (["o"], "o"),
        (["r", "O"], "o"),
        (["o", "G"], "r"),
        (["o", "y"], "r"),
        (["g"], "r"),
    ],
)
def test_a_crossing_gives_way_at_a_dark_junction(states: list[str], shown: str) -> None:
    """A crossing, or a bicycle riding across, walks while the traffic it
    crosses is red, and gives way while that traffic is red or dark."""
    assert clear_state(states) == shown
    assert ride_state("clear", states) == shown
    crossings = [(len(states), list(range(len(states))))]
    assert link_states("".join(states) + "r", {}, set(), [], crossings)[-1] == shown


@pytest.mark.parametrize(
    ("states", "shown"),
    [
        (["o"], "o"),
        (["o", "r"], "o"),
        (["o", "G"], "g"),
        (["O", "y"], "y"),
        (["r"], "r"),
        ([], "r"),
    ],
)
def test_a_bicycle_riding_with_dark_traffic_gives_way(
    states: list[str], shown: str
) -> None:
    assert ride_state("with", states) == shown


# ---------------------------------------------------------------------------
# SUMO's own program, for the links no CARLA light switches (#2245)
# ---------------------------------------------------------------------------

_PROGRAM = [("GGrr", 10.0), ("yyrr", 3.0), ("rrGG", 10.0), ("rryy", 3.0)]


@pytest.mark.parametrize(
    ("now", "shown"),
    [
        (0.0, "GGrr"),  # the phase it was read in, until it ends at 4 s
        (3.999, "GGrr"),
        (4.0, "yyrr"),
        (6.9, "yyrr"),
        (7.0, "rrGG"),
        (16.9, "rrGG"),
        (17.0, "rryy"),
        (20.0, "GGrr"),  # round again, now at its full duration
        (29.9, "GGrr"),
        (30.0, "yyrr"),
        (4.0 + 26.0 * 100 + 3.5, "rrGG"),  # many cycles on
    ],
)
def test_the_program_steps_through_its_phases(now: float, shown: str) -> None:
    assert program_state(_PROGRAM, 0, 4.0, now) == shown


def test_the_program_starts_from_the_phase_it_was_read_in() -> None:
    assert program_state(_PROGRAM, 2, 5.0, 4.0) == "rrGG"
    assert program_state(_PROGRAM, 2, 5.0, 5.0) == "rryy"
    assert program_state(_PROGRAM, 3, 1.0, 1.0) == "GGrr"


def test_a_program_of_no_duration_stays_in_its_phase() -> None:
    assert program_state([("Gr", 0.0), ("rG", 0.0)], 1, 0.0, 50.0) == "rG"
    assert program_state([("Gr", 0.0), ("rG", 5.0)], 0, 0.0, 2.0) == "rG"


def test_a_whole_cycle_on_shows_the_next_phase_again() -> None:
    """``32.8 - 2.8`` is a hair short of 30 s: the boundary is still one, and
    the program shows the phase after the one it was read in, not the last
    phase a step longer (#3333)."""
    program = [("GG", 30.0), ("rr", 30.0)]
    assert program_state(program, 0, 3.0, 33.0) == "GG"
    assert program_state(program, 0, 2.8, 32.8) == "GG"
    assert program_state(program, 0, 2.8, 62.8) == "rr"
    assert program_state(program, 0, 2.8, 2.8) == "rr"


def _program_state_millis(
    phases: list[tuple[str, float]], phase: int, ends_at: float, now: float
) -> str:
    """What :func:`program_state` must show, on SUMO's clock: whole
    milliseconds, so no boundary is a float's rounding off."""
    millis = [round(duration * 1000) for _state, duration in phases]
    end, at = round(ends_at * 1000), round(now * 1000)
    if at < end or sum(millis) <= 0:
        return phases[phase][0]
    over = (at - end) % sum(millis)
    index = phase
    while True:
        index = (index + 1) % len(phases)
        if over < millis[index]:
            return phases[index][0]
        over -= millis[index]


@pytest.mark.parametrize(
    "phases",
    [
        [("GGrr", 12.0), ("yyrr", 3.0), ("rrGG", 12.0), ("rryy", 3.0)],
        [("GGrr", 20.5), ("yyrr", 3.5), ("rrrr", 0.0), ("rrGG", 20.0), ("rryy", 3.5)],
        [("Gr", 30.0), ("rG", 30.0)],
        [("Grr", 40.25), ("rGr", 27.0), ("rrG", 32.75)],
    ],
)
def test_the_program_steps_on_sumos_millisecond_clock(
    phases: list[tuple[str, float]],
) -> None:
    """On a 0.05 s grid of the times a program was read at and is shown at
    -- every phase boundary over a few cycles, and a step either side of it
    -- the program shows what whole milliseconds say (#3333)."""
    cycle_ms = sum(round(duration * 1000) for _state, duration in phases)
    starts_ms = [0]
    for _state, duration in phases:
        starts_ms.append(starts_ms[-1] + round(duration * 1000))
    wrong = []
    for phase in range(len(phases)):
        for end_step in range(0, 200):
            ends_at = round(end_step * 0.05, 2)
            end_ms = end_step * 50
            # The boundaries after the phase read in, relative to its end.
            offsets = sorted(
                {(start - starts_ms[phase + 1]) % cycle_ms for start in starts_ms[:-1]}
            )
            for cycles in range(4):
                for offset in offsets:
                    for delta in (-50, 0, 50):
                        at_ms = end_ms + cycles * cycle_ms + offset + delta
                        now = round(at_ms / 1000, 2)
                        expected = _program_state_millis(phases, phase, ends_at, now)
                        shown = program_state(phases, phase, ends_at, now)
                        if shown != expected:
                            wrong.append((phase, ends_at, now, shown, expected))
    assert not wrong, f"{len(wrong)} wrong, e.g. {wrong[:5]}"


def test_own_states_reach_only_the_links_carla_leaves() -> None:
    """A CARLA light's link takes its state (``Unknown`` keeps the current
    one); a ride and a crossing are set from the vehicle links as before;
    every other link takes the program's."""
    carla = {0: "Red", 1: "Unknown"}
    rides = [(2, "with", [0])]
    crossings = [(5, [0])]
    shown = link_states("GyGGGG", carla, set(), rides, crossings, own="GGGyrr")
    assert shown == "ryryrG"
    # No program: the links keep the state SUMO shows, as before.
    assert link_states("GyGGGG", carla, set(), rides, crossings) == "ryrGGG"


# ---------------------------------------------------------------------------
# Junction link matching (#2364)
# ---------------------------------------------------------------------------


def _before_match_crossings(
    controlled_links: list[list[tuple[str, str, str]]],
    crossings: dict[str, frozenset[str]],
) -> list[tuple[int, list[int]]]:
    """The loop body of ``_match_crossings`` for one tls, before #2364."""
    vehicles: list[tuple[int, str, str]] = []
    walks: list[tuple[int, frozenset[str]]] = []
    for index, controlled in enumerate(controlled_links):
        for in_lane, out_lane, _via in controlled:
            to_edge = out_lane.rsplit("_", 1)[0]
            if to_edge in crossings:
                walks.append((index, crossings[to_edge]))
            else:
                vehicles.append((index, in_lane.rsplit("_", 1)[0], to_edge))
    links = [
        (
            index,
            sorted({i for i, src, dst in vehicles if src in roads or dst in roads}),
        )
        for index, roads in walks
    ]
    return links


def _before_left(
    width: int,
    indices: set[int],
    rides: list[tuple[int, str, list[int]]],
    crossing_links: list[tuple[int, list[int]]],
) -> list[int]:
    """The links ``_match_own_programs`` left on SUMO's program, before #2364."""
    followed = set(indices)
    followed.update(index for index, _f, _l in rides)
    followed.update(index for index, _l in crossing_links)
    left = [index for index in range(width) if index not in followed]
    return left


def _before_lanes_and_vehicles(
    controlled_links: list[list[tuple[str, str, str]]],
    lane_kind: dict[str, str],
) -> tuple[dict[int, tuple[str, str]], dict[int, tuple[str, str]], list[int]]:
    """The lanes, kinds and vehicles of ``_match_bicycle_rides``, before #2364."""
    lanes: dict[int, tuple[str, str]] = {}
    for index, controlled in enumerate(controlled_links):
        for in_lane, out_lane, _via in controlled:
            lanes.setdefault(index, (in_lane, out_lane))
    kinds = {
        index: (lane_kind.get(i, "other"), lane_kind.get(o, "other"))
        for index, (i, o) in lanes.items()
    }
    vehicles = [index for index, kind in kinds.items() if kind == ("road", "road")]
    return lanes, kinds, vehicles


_EDGES = ["e", "a_b", "x_y_z", "-r_1", ":J0", ":J0_c0", "w", ""]


def _lane_id(rng: random.Random) -> str:
    edge = rng.choice(_EDGES)
    if rng.random() < 0.1:
        return edge  # no lane index
    return f"{edge}_{rng.randrange(4)}"


def _controlled(rng: random.Random) -> list[list[tuple[str, str, str]]]:
    return [
        [
            (_lane_id(rng), _lane_id(rng), _lane_id(rng))
            for _ in range(rng.choice([0, 0, 1, 1, 1, 2, 3]))
        ]
        for _ in range(rng.randrange(9))
    ]


@pytest.mark.parametrize("seed", range(300))
def test_lane_edge_is_the_rule_the_backend_split_lanes_by(seed: int) -> None:
    rng = random.Random(seed)
    lane = "".join(rng.choice("ab_:-0") for _ in range(rng.randrange(8)))
    assert lane_edge(lane) == lane.rsplit("_", 1)[0]
    lane = _lane_id(rng)
    assert lane_edge(lane) == lane.rsplit("_", 1)[0]


@pytest.mark.parametrize("seed", range(300))
def test_crossing_links_are_what_the_backend_matched(seed: int) -> None:
    rng = random.Random(seed)
    controlled = _controlled(rng)
    crossings = {
        edge: frozenset(rng.sample(_EDGES, rng.randrange(4)))
        for edge in rng.sample(_EDGES, rng.randrange(4))
    }
    assert crossing_links(controlled, crossings) == _before_match_crossings(
        controlled, crossings
    )


@pytest.mark.parametrize("seed", range(300))
def test_unfollowed_links_are_what_the_backend_left(seed: int) -> None:
    rng = random.Random(seed)
    width = rng.randrange(10)
    switched = set(rng.sample(range(12), rng.randrange(6)))
    rides = [
        (rng.randrange(12), rng.choice(["with", "clear"]), [rng.randrange(12)])
        for _ in range(rng.randrange(4))
    ]
    crossings = [
        (rng.randrange(12), [rng.randrange(12)]) for _ in range(rng.randrange(4))
    ]
    before = set(switched)
    assert unfollowed_links(width, switched, rides, crossings) == _before_left(
        width, switched, rides, crossings
    )
    assert switched == before


@pytest.mark.parametrize("seed", range(300))
def test_bicycle_lanes_and_vehicles_are_what_the_backend_chose(seed: int) -> None:
    rng = random.Random(seed)
    controlled = _controlled(rng)
    lane_kind = {
        lane: rng.choice(["road", "bicycle", "other"])
        for links in controlled
        for link in links
        for lane in link
    }
    lanes = first_lanes(controlled)
    kinds = {
        index: (lane_kind.get(i, "other"), lane_kind.get(o, "other"))
        for index, (i, o) in lanes.items()
    }
    before_lanes, before_kinds, before_vehicles = _before_lanes_and_vehicles(
        controlled, lane_kind
    )
    assert list(lanes.items()) == list(before_lanes.items())
    assert kinds == before_kinds
    assert vehicle_links(kinds) == before_vehicles


def test_crossing_links_wait_for_the_traffic_over_the_road_crossed() -> None:
    controlled = [
        [("a_b_0", "c_0", ":J_0_0")],  # a_b -> c
        [("d_0", "e_1", ":J_1_0")],  # d -> e: crosses neither
        [(":J_w0_0", ":J_c0_0", "")],  # onto the crossing over a_b
        [],
        [("c_0", "a_b_1", ":J_2_0"), ("w_0", ":J_c1_0", "")],
    ]
    crossings = {":J_c0": frozenset({"a_b"}), ":J_c1": frozenset({"c", "zz"})}
    assert crossing_links(controlled, crossings) == [(2, [0, 4]), (4, [0, 4])]


def test_a_link_several_lights_switch_takes_their_most_restrictive_state() -> None:
    assert restrictive_state(["Green"]) == "Green"
    assert restrictive_state(["Green", "Yellow"]) == "Yellow"
    assert restrictive_state(["Yellow", "Red", "Green"]) == "Red"
    # A dark light has the link give way: more than a green, less than a red.
    assert restrictive_state(["Green", "Off"]) == "Off"
    assert restrictive_state(["Off", "Red"]) == "Red"
    # Unknown says nothing: it decides only alone.
    assert restrictive_state(["Unknown", "Green"]) == "Green"
    assert restrictive_state(["Unknown"]) == "Unknown"
    assert restrictive_state([]) == "Unknown"


def test_a_light_keeps_the_links_into_the_edge_its_movement_leaves_onto() -> None:
    links = {
        0: [("66", (10.0, 10.0))],
        1: [("67", (10.0, -10.0))],
        2: [("67", (10.0, -13.0)), ("67", (10.0, -16.0))],
    }
    assert movement_links(links, [(10.0, -9.0)], 5.0) == [1, 2]
    assert movement_links(links, [(10.0, 10.0)], 5.0) == [0]
    assert movement_links(links, [(10.0, 10.0), (10.0, -15.0)], 5.0) == [0, 1, 2]
    # No movement, or none near a lane: the whole lane.
    assert movement_links(links, [], 5.0) == [0, 1, 2]
    assert movement_links(links, [(50.0, 0.0)], 5.0) == [0, 1, 2]
    assert movement_links({}, [(0.0, 0.0)], 5.0) == []


def test_a_shared_link_is_led_by_the_movement_leaving_nearest_its_lanes() -> None:
    outs = [("248", (20.0, 0.0))]
    # Nearest first; the order given among equals.
    assert leading_claims(outs, [[(20.0, 3.0)], [(20.0, 0.5)]], 0.01) == ([1, 0], 1)
    # Two heads of one movement both lead.
    assert leading_claims(outs, [[(20.0, 0.5)], [(20.0, 0.5)]], 0.01) == ([0, 1], 2)
    # A light standing before the junction does not lead one whose movement
    # is known ...
    assert leading_claims(outs, [[], [(30.0, 0.0)]], 0.01) == ([1, 0], 1)
    # ... and when none is known, all of them do.
    assert leading_claims(outs, [[], []], 0.01) == ([0, 1], 2)
    assert leading_claims([], [[(20.0, 0.0)], [(1.0, 1.0)]], 0.01) == ([0, 1], 2)
