"""TeraSim's NADE sampling, on the synthetic crossroads (#395).

The eastbound W approach is W_IN2 (x -60..-10, y = -1.75) with the outer lane
W_OUT_LANE2 at y = -5.25; the ego drives east on it.
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

from autoware_carla_scenario.adversity import (
    AdversarialCommand,
    AdversityKind,
    AdversityLocation,
    AgentFootprint,
    predict_command,
)
from autoware_carla_scenario.adversity.nade import (
    ImportanceSampler,
    NadeAdversity,
    _Futures,
    NadeSettings,
    candidates,
    ego_command,
    is_probability,
    stream_seed,
)
from autoware_carla_scenario.adversity.observation import AgentSnapshot, Scene
from autoware_carla_scenario.adversity.geometry import PredictedState
from autoware_carla_scenario.adversity.triggers import DEFAULT_THRESHOLDS
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.seed import MAX_SEED

from . import _route_maps as rm

CAR = AgentFootprint(5.0, 2.0)
PERSON = AgentFootprint(0.5, 0.5, is_vehicle=False)
INNER = -1.75
OUTER = -5.25
BRAKE = NadeAdversity(AdversityKind.BRAKE_CHECK, AdversityLocation.ANY, 0.01)


@pytest.fixture(scope="module")
def features() -> MapFeatures:
    lanelet_map = rm.crossroads()
    return MapFeatures(lanelet_map, rm.routing_graph(lanelet_map))


def _car(name: str, x: float, y: float = INNER, speed: float = 10.0) -> AgentSnapshot:
    return AgentSnapshot(name, x, y, 0.0, speed, 0.0, CAR)


def _scene(features: MapFeatures, *agents: AgentSnapshot) -> Scene:
    return Scene(features, list(agents), {})


def _leading(features: MapFeatures) -> Scene:
    # npc1 15 m ahead of the ego, both at 10 m/s: npc1 may brake-check it.
    return _scene(features, _car("ego", -55.0), _car("npc1", -40.0))


ALWAYS = NadeSettings(fixed_is_probability=1.0)


def _step(
    sampler: ImportanceSampler,
    scene: Scene,
    elapsed: float = 0.0,
    controllable: tuple[str, ...] = ("npc1",),
    adversities: tuple[NadeAdversity, ...] = (BRAKE,),
) -> Any:
    return sampler.step(scene, "ego", "", set(controllable), list(adversities), elapsed)


# -- candidates and q ---------------------------------------------------------


def test_the_candidates_are_nearest_first_whatever_their_kind(
    features: MapFeatures,
) -> None:
    # #2024: the pedestrian 12 m away comes before the car 20 m away; the
    # cap counts vehicles only.
    scene = _scene(
        features,
        _car("ego", -40.0),
        _car("far", 30.0),  # 70 m away
        _car("b", -30.0),
        _car("a", -35.0),
        _car("c", -20.0),
        _car("unregistered", -38.0),
        AgentSnapshot("p", -40.0, -12.0, 0.0, 0.0, 0.0, PERSON),
    )
    controllable = {"far", "a", "b", "c", "p"}
    assert candidates(scene, "ego", controllable) == ["a", "b", "p", "c"]
    two = NadeSettings(max_controlled=2)
    assert candidates(scene, "ego", controllable, two) == ["a", "b", "p"]
    one = NadeSettings(max_controlled=1)
    assert candidates(scene, "ego", controllable, one) == ["a", "p"]
    none = NadeSettings(max_controlled=0)
    assert candidates(scene, "ego", controllable, none) == ["p"]


def test_a_near_pedestrian_comes_before_a_far_car(features: MapFeatures) -> None:
    # The issue's example: a car 45 m away, a pedestrian 4 m away.
    scene = _scene(
        features,
        _car("ego", -40.0),
        _car("car", 5.0),
        AgentSnapshot("ped", -40.0, -5.75, 0.0, 0.0, 0.0, PERSON),
    )
    assert candidates(scene, "ego", {"car", "ped"}) == ["ped", "car"]


@pytest.mark.parametrize(
    ("p", "settings", "q"),
    [
        (0.001, NadeSettings(), 0.02),  # p x 20
        (0.01, NadeSettings(), 0.05),  # clipped
        (0.01, NadeSettings(magnitude=2.0), 0.02),
        (0.01, NadeSettings(fixed_is_probability=0.3), 0.3),  # fixed, whatever p
    ],
)
def test_the_is_probability(p: float, settings: NadeSettings, q: float) -> None:
    assert is_probability(p, settings) == pytest.approx(q)


# -- bounds (#1458) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_is_probability", 1.5),
        ("max_is_probability", 3.0),
        ("max_is_probability", -0.1),
        ("max_is_probability", math.nan),
        ("fixed_is_probability", 1.5),
        ("fixed_is_probability", -0.5),
        ("fixed_is_probability", math.inf),
        ("fixed_is_probability", math.nan),
        ("cooldown", -2.0),
        ("cooldown", math.inf),
        ("cooldown", math.nan),
        ("control_radius", -5.0),
        ("control_radius", math.inf),
        ("magnitude", -1.0),
        ("magnitude", math.inf),
        ("magnitude", math.nan),
        ("horizon", 0.0),
        ("horizon", -1.0),
        ("horizon", math.inf),
        ("resolution", 0.0),
        ("resolution", -0.5),
        ("resolution", math.nan),
        ("max_controlled", -1),
    ],
)
def test_a_setting_out_of_its_bounds_is_refused(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=f"^{field} must .*, not {value}$"):
        NadeSettings(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_is_probability", 0.0),
        ("max_is_probability", 1.0),
        ("fixed_is_probability", 1.0),
        ("cooldown", 0.0),
        ("control_radius", 0.0),
        ("magnitude", 0.0),
        ("horizon", 0.1),
        ("resolution", 0.1),
        ("max_controlled", 0),
    ],
)
def test_a_setting_on_its_bounds_is_accepted(field: str, value: Any) -> None:
    assert getattr(NadeSettings(**{field: value}), field) == value


@pytest.mark.parametrize("value", [1.5, -0.2, math.inf, -math.inf, math.nan])
def test_an_adversity_probability_out_of_0_1_is_refused(value: float) -> None:
    # #2815: NadeAdversity reaches ImportanceSampler without the action's
    # check, where p = 1.5 gave a weight of -0.5, p = -0.2 one of 1.2 and a
    # NaN p a NaN weight.
    with pytest.raises(
        ValueError,
        match=f"^brake_check: probability must be in \\[0, 1\\], not {value}$",
    ):
        NadeAdversity(AdversityKind.BRAKE_CHECK, AdversityLocation.ANY, value)


@pytest.mark.parametrize("value", [0.0, 1e-9, 1.0])
def test_an_adversity_probability_in_0_1_is_accepted(value: float) -> None:
    adversity = NadeAdversity(AdversityKind.BRAKE_CHECK, AdversityLocation.ANY, value)
    assert adversity.probability == value


@pytest.mark.parametrize("value", [2.5, math.nan, math.inf, True, False, "2", None])
def test_max_controlled_must_be_a_whole_number(value: Any) -> None:
    # #2226: 2.5, NaN and True passed the sign check, then failed as slice
    # indices on the first tick with a vehicle in range.
    with pytest.raises(ValueError, match="max_controlled"):
        NadeSettings(max_controlled=value)


def test_a_whole_float_max_controlled_is_read_as_an_int() -> None:
    two: Any = 2.0
    settings = NadeSettings(max_controlled=two)
    assert settings.max_controlled == 2 and type(settings.max_controlled) is int


@pytest.mark.parametrize(
    "settings",
    [
        NadeSettings(),
        NadeSettings(max_is_probability=1.0, magnitude=1e6),
        NadeSettings(fixed_is_probability=1.0),
    ],
)
@pytest.mark.parametrize("p", [0.0, 1e-5, 0.5, 1.0])
def test_the_is_probability_never_exceeds_1(p: float, settings: NadeSettings) -> None:
    """A draw of random() is below a q above 1 every time, so the adversity
    would be sampled always and still weighted by p / q (#1458)."""
    for avoidable in (True, False):
        assert 0.0 <= is_probability(p, settings, avoidable) <= 1.0


# -- sampling -----------------------------------------------------------------


def test_a_challenging_adversity_sampled_weighs_p_over_q(features: MapFeatures) -> None:
    sampler = ImportanceSampler(settings=ALWAYS)
    choice = _step(sampler, _leading(features))
    assert choice is not None
    assert (choice.name, choice.adversity, choice.is_probability) == (
        "npc1",
        BRAKE,
        1.0,
    )
    assert choice.command == AdversarialCommand.accelerate(-9.0, 2.0)
    assert sampler.weight == pytest.approx(0.01)


def test_one_not_sampled_weighs_one_minus_p_over_one_minus_q(
    features: MapFeatures,
) -> None:
    sampler = ImportanceSampler(settings=NadeSettings(fixed_is_probability=1e-12))
    assert _step(sampler, _leading(features)) is None
    assert sampler.weight == pytest.approx((1 - 0.01) / (1 - 1e-12))


@pytest.mark.parametrize(
    "settings",
    [NadeSettings(magnitude=0.0), NadeSettings(max_is_probability=0.0)],
    ids=["magnitude", "max_is_probability"],
)
def test_one_never_sampled_still_weighs_one_minus_p(
    features: MapFeatures, settings: NadeSettings
) -> None:
    """A q of 0 never samples, yet the challenger was decided on: not drawn,
    with probability 1 - 0, so it weighs (1 - p) / 1 -- each of them, here
    npc1 and npc2 both brake-checking into the ego -- not nothing (#2200)."""
    scene = _scene(
        features, _car("ego", -55.0), _car("npc1", -40.0), _car("npc2", -27.0)
    )
    sampler = ImportanceSampler(settings=settings)
    assert _step(sampler, scene, controllable=("npc1", "npc2")) is None
    assert sampler.weight == pytest.approx((1 - 0.01) * (1 - 0.01))


def test_an_unavoidable_one_never_sampled_weighs_one_minus_its_cut_p(
    features: MapFeatures,
) -> None:
    """The p of a q of 0 is the one the weight takes when drawn: cut by
    unavoidable_factor for an unavoidable adversity (#2200)."""
    scene = _scene(features, _car("ego", -46.0, OUTER, speed=12.0), _car("npc1", -40.0))
    abort = NadeAdversity(AdversityKind.LANE_CHANGE_ABORT, AdversityLocation.ANY, 0.02)
    sampler = ImportanceSampler(settings=NadeSettings(magnitude=0.0))
    assert _step(sampler, scene, adversities=(abort,)) is None
    assert sampler.weight == pytest.approx(1 - 0.02 * 3e-4)


def test_an_adversity_that_challenges_no_one_weighs_nothing(
    features: MapFeatures,
) -> None:
    # npc1 brake-checks npc2 behind it, both behind the ego: the ego is clear.
    scene = _scene(
        features, _car("ego", -20.0), _car("npc1", -45.0), _car("npc2", -58.0)
    )
    sampler = ImportanceSampler(settings=ALWAYS)
    assert _step(sampler, scene, 0.0) is None
    assert sampler.weight == 1.0


def test_a_vehicle_challenges_a_stopped_ego(features: MapFeatures) -> None:
    # Only a pedestrian leaves alone what stands still (TeraSim's 1 m/s):
    # npc1, 12 m behind the stopped ego, may ignore it as its leader.
    scene = _scene(features, _car("ego", -40.0, speed=0.0), _car("npc1", -52.0))
    ign = NadeAdversity(AdversityKind.IGNORE_LEADER, AdversityLocation.ANY, 0.01)
    choice = _step(ImportanceSampler(settings=ALWAYS), scene, adversities=(ign,))
    assert choice is not None and choice.name == "npc1"


def test_the_first_adversity_that_fires_is_the_agent_s(features: MapFeatures) -> None:
    leader = NadeAdversity(AdversityKind.IGNORE_LEADER, AdversityLocation.ANY, 0.5)
    gated = NadeAdversity(AdversityKind.BRAKE_CHECK, AdversityLocation.HIGHWAY, 0.5)
    sampler = ImportanceSampler(settings=ALWAYS)
    choice = _step(sampler, _leading(features), adversities=(leader, gated, BRAKE))
    # No leader to ignore, and no highway here: the third.
    assert choice is not None and choice.adversity is BRAKE


def test_no_adversity_after_one_for_the_cooldown(features: MapFeatures) -> None:
    sampler = ImportanceSampler(settings=ALWAYS)
    scene = _leading(features)
    assert _step(sampler, scene, 1.0) is not None
    assert sampler.cooling(6.0)
    assert _step(sampler, scene, 6.0) is None
    assert sampler.weight == pytest.approx(0.01)
    assert _step(sampler, scene, 6.5) is not None


@pytest.mark.parametrize("cooldown", [5.5, 1.0, 2.0, 0.5])
def test_the_cooldown_ends_on_its_tick_on_a_summed_clock(cooldown: float) -> None:
    """CARLA's clock is a running sum of the 0.05 s tick, so a cooldown of a
    whole number of ticks reads a hair short on the tick it ends; it is over
    on that tick all the same, not one late (#845)."""
    clock, now = [], 0.0
    for _ in range(400):
        clock.append(now)
        now += 0.05
    ticks = round(cooldown / 0.05)
    short = 0
    for sampled in range(0, 400 - ticks):
        sampler = ImportanceSampler(settings=NadeSettings(cooldown=cooldown))
        sampler._sampled_at = clock[sampled]
        short += clock[sampled + ticks] - clock[sampled] < cooldown
        assert sampler.cooling(clock[sampled + ticks - 1])
        assert not sampler.cooling(clock[sampled + ticks])
    assert short > 0  # the clock does fall short


def test_one_adversity_a_tick_the_first_challenger(features: MapFeatures) -> None:
    # npc1 right ahead of the ego, npc2 ahead of npc1: both may brake-check
    # into the ego, and only the first decided is.
    scene = _scene(
        features, _car("ego", -55.0), _car("npc1", -40.0), _car("npc2", -27.0)
    )
    sampler = ImportanceSampler(settings=ALWAYS)
    choice = _step(sampler, scene, controllable=("npc1", "npc2"))
    assert choice is not None and choice.name == "npc1"
    assert sampler.weight == pytest.approx(0.01)


def test_an_agent_s_adversity_is_its_first_that_fires_even_unchallenging(
    features: MapFeatures,
) -> None:
    # npc1 may cut right as well as brake-check; the cut-in, listed first,
    # is its adversity -- and leaves the ego alone -- as in TeraSim, where
    # the first adversity that fires gives the agent's distribution.
    scene = _scene(
        features,
        _car("ego", -55.0),
        _car("npc1", -40.0),
        _car("npc2", -46.0, OUTER, speed=12.0),
    )
    cut = NadeAdversity(AdversityKind.CUT_IN, AdversityLocation.ANY, 0.02)
    sampler = ImportanceSampler(settings=ALWAYS)
    assert _step(sampler, scene, adversities=(cut, BRAKE)) is None
    assert sampler.weight == 1.0


def test_a_lane_change_abort_challenges_the_ego_beside(features: MapFeatures) -> None:
    # The ego closes in on the outer lane, just behind npc1: npc1 starts to
    # cut in front of it, half a lane, and swerves back (#398).
    scene = _scene(features, _car("ego", -46.0, OUTER, speed=12.0), _car("npc1", -40.0))
    abort = NadeAdversity(AdversityKind.LANE_CHANGE_ABORT, AdversityLocation.ANY, 0.02)
    sampler = ImportanceSampler(settings=ALWAYS)
    choice = _step(sampler, scene, adversities=(abort,))
    assert choice is not None and choice.adversity is abort
    assert choice.command.duration == pytest.approx(1.0)
    # 6 m behind and faster, the ego cannot brake out of it: unavoidable.
    assert not choice.avoidable
    assert sampler.weight == pytest.approx(0.02 * 3e-4)


def test_an_unavoidable_one_not_sampled_weighs_its_unavoidable_q(
    features: MapFeatures,
) -> None:
    # The abort above, left to the draws (seed 0's first is 0.84): an
    # unavoidable adversity's q takes its IS magnitude times
    # unavoidable_magnitude, not the plain magnitude, and the weight of not
    # sampling it says so.
    scene = _scene(features, _car("ego", -46.0, OUTER, speed=12.0), _car("npc1", -40.0))
    abort = NadeAdversity(AdversityKind.LANE_CHANGE_ABORT, AdversityLocation.ANY, 0.02)
    sampler = ImportanceSampler()
    assert _step(sampler, scene, adversities=(abort,)) is None
    # p is cut by AvoidanceSettings.unavoidable_factor (3e-4); q is p times
    # NadeSettings.magnitude (20) times AvoidanceSettings.unavoidable_magnitude
    # (40), under max_is_probability (0.05).
    p = 0.02 * 3e-4
    q = p * 20 * 40
    assert sampler.weight == pytest.approx((1 - p) / (1 - q))


def test_the_draws_are_seeded(features: MapFeatures) -> None:
    def run(seed: int) -> list[bool]:
        sampler = ImportanceSampler(
            seed, NadeSettings(fixed_is_probability=0.5, cooldown=0.0)
        )
        scene = _leading(features)
        return [_step(sampler, scene, float(t)) is not None for t in range(20)]

    assert run(3) == run(3) != run(4)


def test_the_streams_of_consecutive_seeds_do_not_coincide() -> None:
    # #2024: seed + stream gave run k's trigger stream to run k + 1's draws.
    seeds = {stream_seed(seed, stream) for seed in range(100) for stream in range(3)}
    assert len(seeds) == 300
    assert stream_seed(0, 0) == 2**31 and stream_seed(7, 2) == 2**31 + 23
    with pytest.raises(ValueError, match="stream"):
        stream_seed(1, 3)
    for k in (0, 1, 41):
        run = ImportanceSampler(k)
        after = ImportanceSampler(k + 1)
        streams = [run._draws, run._triggers, run._responses]
        others = [after._draws, after._triggers, after._responses]
        firsts = [[r.random() for _ in range(4)] for r in streams + others]
        assert len({tuple(f) for f in firsts}) == 6
    # Reproducible: the same seed gives the same streams.
    a, b = ImportanceSampler(5), ImportanceSampler(5)
    assert [a._draws.random(), a._triggers.random(), a._responses.random()] == [
        b._draws.random(),
        b._triggers.random(),
        b._responses.random(),
    ]


def test_no_stream_is_one_a_component_seeded_with_a_runs_seed_draws() -> None:
    # #2607: 3 * seed + stream made seed 0's sampling stream Random(0), what a
    # TrafficSourceAction or the SUMO backend of run 0 draws, and run k's
    # streams those of runs 3k to 3k + 2.
    assert min(stream_seed(0, i) for i in range(3)) > MAX_SEED
    for k in (0, 1, 7):
        run = ImportanceSampler(k)
        raw = {random.Random(s).random() for s in range(3 * k, 3 * k + 3)}
        firsts = {run._draws.random(), run._triggers.random(), run._responses.random()}
        assert not raw & firsts


def test_an_ego_off_the_lanes_is_challenged_by_nothing(features: MapFeatures) -> None:
    scene = _scene(features, _car("ego", -40.0, -30.0), _car("npc1", -25.0))
    sampler = ImportanceSampler(settings=ALWAYS)
    assert _step(sampler, scene, 0.0) is None


# -- prediction -----------------------------------------------------------------


def _seen(features: MapFeatures, x: float = -50.0, speed: float = 10.0) -> Any:
    return _scene(features, _car("npc1", x, speed=speed)).vehicle("npc1")


def test_a_predicted_acceleration_is_held_to_the_horizon(features: MapFeatures) -> None:
    path = predict_command(
        features, _seen(features), AdversarialCommand.accelerate(-4.0, 2.0), 0.5, 5.0
    )
    assert [p.t for p in path] == pytest.approx([i * 0.5 for i in range(11)])
    assert path[-1].speed == 0.0  # braked to a stop, not for 2 s only


def test_a_predicted_lane_change_keeps_to_the_new_lane(features: MapFeatures) -> None:
    path = predict_command(
        features, _seen(features), AdversarialCommand.change_lane("right"), 0.5, 5.0
    )
    assert path[-1].t == pytest.approx(5.0)
    assert all(p.y == pytest.approx(OUTER) for p in path if p.t >= 1.0)
    assert all(abs(p.yaw) < 1e-6 for p in path if p.t > 1.0)


def test_a_predicted_path_is_resampled_and_cut(features: MapFeatures) -> None:
    walk = [PredictedState(0.0, 0.1 * i, math.pi / 2, 1.0, 0.1 * i) for i in range(71)]
    path = predict_command(
        features, _seen(features), AdversarialCommand.follow(walk), 0.5, 5.0
    )
    assert [p.t for p in path] == pytest.approx([i * 0.5 for i in range(11)])
    assert path[-1].y == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("indicator", "expected"),
    [
        ("right", AdversarialCommand.change_lane("right")),
        ("left", AdversarialCommand.accelerate(0.0, 5.0)),  # no lane on the left
        ("", AdversarialCommand.accelerate(0.0, 5.0)),
    ],
)
def test_the_ego_is_predicted_from_its_indicator(
    features: MapFeatures, indicator: str, expected: AdversarialCommand
) -> None:
    scene = _scene(features, _car("ego", -40.0))
    assert ego_command(scene, "ego", indicator) == expected


# -- stacked lanes (#1596) ----------------------------------------------------

#: A car's box: 1.5 m high, its centre 0.75 m above the road it stands on.
_HEIGHT = 1.5


def _at(name: str, x: float, road_z: float, y: float = 0.0) -> AgentSnapshot:
    """A car at *x* standing on a road at *road_z*, east at 10 m/s."""
    return AgentSnapshot(
        name, x, y, 0.0, 10.0, 0.0, CAR, z=road_z + _HEIGHT / 2, height=_HEIGHT
    )


@pytest.fixture(scope="module")
def stacked() -> MapFeatures:
    lanelet_map = rm.stacked(8.0)
    return MapFeatures(lanelet_map, rm.routing_graph(lanelet_map))


def test_the_candidates_are_on_the_ego_s_level(stacked: MapFeatures) -> None:
    scene = _scene(
        stacked,
        _at("ego", 50.0, 8.0),
        _at("below", 60.0, 0.0),
        _at("above", 80.0, 8.0),
        AgentSnapshot("p_below", 55.0, 5.0, 0.0, 1.0, 0.0, PERSON, z=0.9, height=1.8),
        AgentSnapshot("p_above", 55.0, 3.0, 0.0, 1.0, 0.0, PERSON, z=8.9, height=1.8),
    )
    controllable = {"below", "above", "p_below", "p_above"}
    assert candidates(scene, "ego", controllable) == ["p_above", "above"]


def test_a_vehicle_below_does_not_challenge_the_ego_on_the_deck(
    stacked: MapFeatures,
) -> None:
    # npc1 15 m ahead of the ego: a brake check on the deck, nothing from
    # the street below, however near it is in the plane.
    same = ImportanceSampler(settings=ALWAYS)
    on_deck = _scene(stacked, _at("ego", 50.0, 8.0), _at("npc1", 65.0, 8.0))
    choice = _step(same, on_deck)
    assert choice is not None and choice.name == "npc1"
    assert same.weight == pytest.approx(0.01)
    below = ImportanceSampler(settings=ALWAYS)
    on_street = _scene(stacked, _at("ego", 50.0, 8.0), _at("npc1", 65.0, 0.0))
    assert _step(below, on_street) is None
    assert below.weight == 1.0


def test_the_victims_are_on_the_adversary_s_level(features: MapFeatures) -> None:
    # npc1 braking hard 15 m ahead of the ego: the ego is its victim on one
    # level, not when npc1 is on a bridge over its lane (the bridge left out
    # of the map, so both are located on W_IN2 and their paths meet).
    brake = AdversarialCommand.accelerate(-9.0, 2.0)
    ego = _at("ego", -55.0, 0.0, INNER)
    level = _scene(features, ego, _at("npc1", -40.0, 0.0, INNER))
    hit, future = _Futures(level, ALWAYS, DEFAULT_THRESHOLDS).victims(
        "npc1", brake, "ego", ["npc1"]
    )
    assert future and hit == ["ego"]
    bridge = _scene(features, ego, _at("npc1", -40.0, 8.0, INNER))
    hit, future = _Futures(bridge, ALWAYS, DEFAULT_THRESHOLDS).victims(
        "npc1", brake, "ego", ["npc1"]
    )
    assert future and hit == []
