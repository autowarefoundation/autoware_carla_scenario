"""The streams a run's seed is split into (#2798): one per consumer, keyed by
an action's label, disjoint within a run and across runs."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario import (
    AdversarialTrafficAction,
    AdversityKind,
    AdversityLocation,
    NadeAdversity,
    TrafficSourceAction,
)
from autoware_carla_scenario.adversity.nade import (
    ImportanceSampler,
    stream_seed,
    trigger_key,
    trigger_stream_seed,
)
from autoware_carla_scenario.seed import (
    DEFAULT_SEED,
    HYBRID_ROUTES_STREAM,
    MAX_SEED,
    NADE_DRAWS_STREAM,
    SMART_PEDESTRIAN_STREAM,
    SUMO_PARAMETERS_STREAM,
    SUMO_ROUTES_STREAM,
    TRAFFIC_PARAMETERS_STREAM,
    TRAFFIC_SOURCE_STREAM,
    derived_seed,
    fnv1a_32,
    set_run_seed,
)
from autoware_carla_scenario.traffic import TrafficBackendUnavailable, TrafficContext

_REGION = [{"type": "lanelet_length", "rule": "greater_than_or_equal", "value": 20.0}]
_STREAMS = (
    TRAFFIC_PARAMETERS_STREAM,
    SUMO_ROUTES_STREAM,
    SUMO_PARAMETERS_STREAM,
    HYBRID_ROUTES_STREAM,
    TRAFFIC_SOURCE_STREAM,
    SMART_PEDESTRIAN_STREAM,
    NADE_DRAWS_STREAM,
)


@pytest.fixture(autouse=True)
def _restore_run_seed() -> Iterator[None]:
    previous = set_run_seed(DEFAULT_SEED)
    yield
    set_run_seed(previous)


def _draws(rng: Any) -> list[float]:
    return [rng.random() for _ in range(5)]


# ---------------------------------------------------------------------------
# derived_seed
# ---------------------------------------------------------------------------


def test_derived_seeds_are_one_to_one_and_past_every_other_seed() -> None:
    seeds = [0, 1, 2, 3, 7, 8, 1000, MAX_SEED - 1, MAX_SEED]
    labels = [None, "background_initial", "background_source", "a", "b"]
    derived = [
        derived_seed(seed, stream, label)
        for seed in seeds
        for stream in _STREAMS
        for label in labels
    ]
    assert len(set(derived)) == len(derived)
    # Past every seed, NADE's streams and the triggers' streams, and held in
    # a 64-bit signed integer.
    highest_other = max(
        MAX_SEED,
        stream_seed(MAX_SEED, 2),
        trigger_stream_seed(MAX_SEED, (1 << 30) - 1),
    )
    assert all(highest_other < value < 2**63 for value in derived)
    assert derived_seed(MAX_SEED, 15, "x") < 2**63


def test_a_derived_seed_refuses_what_is_out_of_range() -> None:
    with pytest.raises(ValueError, match="seed must be 0 to"):
        derived_seed(MAX_SEED + 1, TRAFFIC_PARAMETERS_STREAM)
    with pytest.raises(ValueError, match="seed must be 0 to"):
        derived_seed(-1, TRAFFIC_PARAMETERS_STREAM)
    with pytest.raises(ValueError, match="stream must be 0 to 15"):
        derived_seed(0, 16)
    # An int too long for str() is described, not str()'s own error (#3279).
    with pytest.raises(ValueError, match=r"seed must be 0 to .* about 10\*\*5000"):
        derived_seed(10**5000, TRAFFIC_PARAMETERS_STREAM)
    with pytest.raises(ValueError, match=r"stream must be 0 to 15, not .* -10\*\*5000"):
        derived_seed(0, -(10**5000))


def test_the_label_hash_is_nades_trigger_key_hash() -> None:
    # One FNV-1a, shared: trigger_key folds the same hash to 30 bits.
    for text in ("", "npc\x1fjaywalking\x1fdefault", "background_source"):
        number = fnv1a_32(text)
        assert trigger_key(text) == (number ^ (number >> 30)) & ((1 << 30) - 1)
    assert fnv1a_32("") == 2166136261
    assert fnv1a_32("a") == 0xE40C292C  # FNV-1a's published value


# ---------------------------------------------------------------------------
# The streams the issue found colliding (its coll.py, inverted)
# ---------------------------------------------------------------------------


def test_a_traffic_source_draws_apart_from_the_backends() -> None:
    set_run_seed(7)
    initial = TrafficSourceAction(_REGION, label="background_initial")
    traffic_manager = random.Random(derived_seed(7, TRAFFIC_PARAMETERS_STREAM))
    sumo_draws = random.Random(derived_seed(7, SUMO_PARAMETERS_STREAM))
    sumo_routes = random.Random(derived_seed(7, SUMO_ROUTES_STREAM))
    states = {
        initial._rng.getstate(),  # noqa: SLF001
        traffic_manager.getstate(),
        sumo_draws.getstate(),
        sumo_routes.getstate(),
        random.Random(7).getstate(),
        random.Random(8).getstate(),
    }
    assert len(states) == 6


def test_no_run_draws_the_next_runs_numbers() -> None:
    set_run_seed(7)
    rate = TrafficSourceAction(_REGION, seed=8, label="background_source")
    set_run_seed(8)
    initial = TrafficSourceAction(_REGION, label="x")
    assert _draws(initial._rng) != _draws(rate._rng)  # noqa: SLF001
    # The backends' streams of consecutive seeds are none of each other's.
    seen = {
        derived_seed(seed, stream)
        for seed in range(50)
        for stream in (
            TRAFFIC_PARAMETERS_STREAM,
            SUMO_ROUTES_STREAM,
            SUMO_PARAMETERS_STREAM,
            HYBRID_ROUTES_STREAM,
        )
    }
    assert len(seen) == 200


def _background(seed: Any) -> tuple[TrafficSourceAction, TrafficSourceAction]:
    """The config's initial and rate sources, as the scenario command builds
    them."""
    from types import SimpleNamespace

    from autoware_carla_scenario.examples import run

    initial: list[Any] = []
    rate: list[Any] = []
    scenario = SimpleNamespace(
        random_seed=11,
        register_init=initial.append,
        register_pre_tick=rate.append,
    )
    background = {
        "enabled": True,
        "seed": seed,
        "source": {
            "constraints": _REGION,
            "initial_vehicles": 2,
            "vehicles_per_minute": 1.0,
        },
    }
    run.add_background_traffic(
        OmegaConf.create({"background_traffic": background}),
        scenario,  # type: ignore[arg-type]
    )
    (first,) = [a for a in initial if isinstance(a, TrafficSourceAction)]
    (second,) = [a for a in rate if isinstance(a, TrafficSourceAction)]
    return first, second


@pytest.mark.parametrize("seed", [None, 4, MAX_SEED])
def test_the_configs_initial_and_rate_sources_draw_apart(seed: Any) -> None:
    initial, rate = _background(seed)
    # Neither is the run's (or the given) seed's own stream, nor its next
    # (seed + 1, wrapped at MAX_SEED, was the rate source's: run s + 1's).
    given = 11 if seed is None else seed
    plain = {
        random.Random(given).getstate(),
        random.Random((given + 1) % (MAX_SEED + 1)).getstate(),
    }
    assert initial._rng.getstate() not in plain  # noqa: SLF001
    assert rate._rng.getstate() not in plain  # noqa: SLF001
    assert _draws(initial._rng) != _draws(rate._rng)  # noqa: SLF001
    # The same seed builds the same sources.
    again, again_rate = _background(seed)
    assert again._rng.getstate() == _background(seed)[0]._rng.getstate()  # noqa: SLF001
    assert again_rate._rng.getstate() == _background(seed)[1]._rng.getstate()  # noqa: SLF001


# ---------------------------------------------------------------------------
# Actions of one kind, told apart by their labels
# ---------------------------------------------------------------------------


def test_two_traffic_sources_following_the_runs_seed_place_apart() -> None:
    set_run_seed(3)
    first = TrafficSourceAction(_REGION, label="north")
    second = TrafficSourceAction(_REGION, label="south")
    assert _draws(first._rng) != _draws(second._rng)  # noqa: SLF001
    # The same seed and label place the same, built again or reset.
    again = TrafficSourceAction(_REGION, label="north")
    fresh = _draws(TrafficSourceAction(_REGION, label="north")._rng)  # noqa: SLF001
    assert _draws(again._rng) == fresh  # noqa: SLF001
    again.reset()
    assert _draws(again._rng) == fresh  # noqa: SLF001


def test_two_traffic_sources_given_one_seed_place_apart() -> None:
    first = TrafficSourceAction(_REGION, seed=5, label="north")
    second = TrafficSourceAction(_REGION, seed=5, label="south")
    assert _draws(first._rng) != _draws(second._rng)  # noqa: SLF001


_ADVERSITIES = [NadeAdversity(AdversityKind.JAYWALKING, AdversityLocation.ANY, 0.5)]


def test_two_adversarial_traffic_actions_following_the_runs_seed_draw_apart() -> None:
    set_run_seed(3)
    first = AdversarialTrafficAction(_ADVERSITIES, label="one")._sampler  # noqa: SLF001
    second = AdversarialTrafficAction(_ADVERSITIES, label="two")._sampler  # noqa: SLF001
    for name in ("_draws", "_triggers", "_responses"):
        assert _draws(getattr(first, name)) != _draws(getattr(second, name))
    same = AdversarialTrafficAction(_ADVERSITIES, label="one")._sampler  # noqa: SLF001
    assert _draws(same._draws) == _draws(  # noqa: SLF001
        AdversarialTrafficAction(_ADVERSITIES, label="one")._sampler._draws  # noqa: SLF001
    )


def test_an_adversarial_traffic_actions_given_seed_keeps_nades_streams() -> None:
    action = AdversarialTrafficAction(_ADVERSITIES, seed=9, label="anything")
    plain = random.Random(stream_seed(9, 0))
    assert _draws(action._sampler._draws) == _draws(plain)  # noqa: SLF001
    other = AdversarialTrafficAction(_ADVERSITIES, seed=9, label="else")
    assert action._sampler._triggers.getstate() == other._sampler._triggers.getstate()  # noqa: SLF001
    action.reset()
    assert _draws(action._sampler._draws) == _draws(random.Random(stream_seed(9, 0)))  # noqa: SLF001


def test_a_labeled_samplers_streams_are_apart_from_each_other() -> None:
    sampler = ImportanceSampler(4, label="x")
    states = {
        sampler._draws.getstate(),  # noqa: SLF001
        sampler._triggers.getstate(),  # noqa: SLF001
        sampler._responses.getstate(),  # noqa: SLF001
        ImportanceSampler(4)._draws.getstate(),  # noqa: SLF001
    }
    assert len(states) == 4


# ---------------------------------------------------------------------------
# The SUMO backend's streams
# ---------------------------------------------------------------------------


def test_the_sumo_backend_draws_routes_and_parameters_from_streams_of_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.traffic.sumo import backend as backend_module
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

    monkeypatch.setattr(backend_module, "_load_traci", lambda use_libsumo: object())
    net = tmp_path / "missing.net.xml"
    net.touch()
    backend = SumoTrafficBackend(SumoBackendConfig(net_path=str(net)))
    # Gone since the config was checked (#3233).
    net.unlink()
    # It seeds its streams, then refuses the missing network.
    with pytest.raises(TrafficBackendUnavailable, match="does not exist"):
        backend.prepare(TrafficContext(fixed_delta_seconds=0.05, random_seed=7))
    routes = backend._rng.getstate()  # noqa: SLF001
    draws = backend._draws.getstate()  # noqa: SLF001
    assert routes == random.Random(derived_seed(7, SUMO_ROUTES_STREAM)).getstate()
    assert draws == random.Random(derived_seed(7, SUMO_PARAMETERS_STREAM)).getstate()
    # Not seed and seed + 1: run 7's parameter draws were run 8's routes.
    assert routes != random.Random(7).getstate()
    assert draws != random.Random(8).getstate()


# ---------------------------------------------------------------------------
# The same in every process
# ---------------------------------------------------------------------------

_PROBE = """
import random
from autoware_carla_scenario import AdversarialTrafficAction, AdversityKind, AdversityLocation, NadeAdversity, TrafficSourceAction
from autoware_carla_scenario.seed import TRAFFIC_PARAMETERS_STREAM, derived_seed, set_run_seed
set_run_seed(12)
region = [{"type": "lanelet_length", "rule": "greater_than_or_equal", "value": 20.0}]
source = TrafficSourceAction(region, label="background_initial")
nade = AdversarialTrafficAction([NadeAdversity(AdversityKind.JAYWALKING, AdversityLocation.ANY, 0.5)], label="n")
print(derived_seed(12, 4, "background_initial"), source._rng.random(), nade._sampler._draws.random(),
      random.Random(derived_seed(12, TRAFFIC_PARAMETERS_STREAM)).random())
"""


def test_the_streams_are_the_same_whatever_pythonhashseed() -> None:
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        done = subprocess.run(
            [sys.executable, "-c", _PROBE],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        outputs.append(done.stdout.strip())
    assert outputs[0] == outputs[1]
    assert outputs[0].split()[0] == str(
        derived_seed(12, TRAFFIC_SOURCE_STREAM, "background_initial")
    )
