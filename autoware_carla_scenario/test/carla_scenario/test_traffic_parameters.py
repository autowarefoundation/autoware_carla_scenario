"""The traffic parameters every backend shares, and the refusal of the ones a
backend cannot honour.

CARLA is faked, as in ``test_traffic_backend``: what is under test is which
TrafficManager calls the parameters become.  What SUMO makes of them is
pinned in ``test_traffic_sumo``.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, List, Optional, Tuple

import pytest

from autoware_carla_scenario.traffic import (
    Spread,
    PEDESTRIAN_PARAMETER_BACKENDS,
    PedestrianParameters,
    VEHICLE_PARAMETER_BACKENDS,
    NullTrafficBackend,
    TrafficConfig,
    TrafficContext,
    TrafficManagerBackend,
    TrafficParameterError,
    VehicleParameters,
    build_backend,
)


class _TrafficManager:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any) -> None:
            self.calls.append((name, args))

        return record

    def called(self, name: str) -> List[Tuple[Any, ...]]:
        return [args for called, args in self.calls if called == name]


class _Client:
    def __init__(self) -> None:
        self.tm = _TrafficManager()

    def get_trafficmanager(self, port: int) -> _TrafficManager:
        return self.tm


class _Actor:
    def __init__(self, actor_id: int) -> None:
        self.id = actor_id
        self.attributes: dict = {}
        self.autopilot: List[bool] = []

    def set_autopilot(self, enabled: bool, port: int) -> None:
        self.autopilot.append(enabled)

    def get_light_state(self) -> int:
        """Unlit: the TrafficManager lights it, the fake shows nothing."""
        return 0


class _World:
    def __init__(self, actors: List[_Actor]) -> None:
        self._actors = actors

    def get_actors(self) -> "_World":
        return self

    def filter(self, pattern: str) -> List[_Actor]:
        return list(self._actors)


# ---------------------------------------------------------------------------
# The type
# ---------------------------------------------------------------------------


def test_every_field_names_the_backends_that_support_it() -> None:
    assert set(VEHICLE_PARAMETER_BACKENDS) == set(
        VehicleParameters.__dataclass_fields__  # type: ignore[attr-defined]
    )


def test_nothing_set_is_every_default() -> None:
    assert VehicleParameters().set_fields() == []
    assert VehicleParameters().describe() == {}


@pytest.mark.parametrize(
    "field, value",
    [
        ("speed_factor", 0.0),
        ("min_gap_m", -1.0),
        ("ignore_lights", 1.5),
        ("random_lane_changes", -0.1),
        ("decel", 0.0),
        ("reaction_time_s", -0.5),
        ("imperfection", 2.0),
        ("max_lateral_speed_mps", 0.0),
        ("max_lateral_accel", -1.0),
        # An INF bound is "no upper limit", not a usable value.
        ("speed_factor", math.inf),
        ("min_gap_m", math.inf),
        ("reaction_time_s", math.nan),
    ],
)
def test_an_impossible_value_is_refused(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        VehicleParameters(**{field: Spread(value)})  # type: ignore[arg-type]


@pytest.mark.parametrize("mean", [math.inf, math.nan])
def test_a_non_finite_mean_is_refused_as_not_finite(mean: float) -> None:
    """Not "must be within [0.05, inf]", which an infinite mean reads as met."""
    with pytest.raises(ValueError, match="speed_factor must be finite"):
        VehicleParameters(speed_factor=Spread(mean))


@pytest.mark.parametrize("std", [math.inf, math.nan])
def test_a_non_finite_std_is_refused(std: float) -> None:
    """An infinite std draws infinite values, which an INF bound lets through."""
    with pytest.raises(ValueError, match="std must be finite and not negative"):
        Spread(1.0, std)


# ---------------------------------------------------------------------------
# An error names the full key, and the value as written (#2245)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "group, mapping, message",
    [
        (
            "vehicles",
            {"min_gap_m": -1},
            "traffic.vehicles.min_gap_m must be within [0, inf] (got -1)",
        ),
        (
            "pedestrians",
            {"min_gap_m": "-1"},
            "traffic.pedestrians.min_gap_m must be within [0, inf] (got '-1')",
        ),
        (
            "bicycles",
            {"min_gap_m": {"mean": "-1", "std": 0.2}},
            "traffic.bicycles.min_gap_m.mean must be within [0, inf] (got '-1')",
        ),
        (
            "bicycles",
            {"min_gap_m": {"mean": 1.0, "std": "-1"}},
            "traffic.bicycles.min_gap_m.std must be finite and not negative "
            "(got '-1')",
        ),
        (
            "vehicles",
            {"speed_factor": {"mean": 1.0, "std": "inf"}},
            "traffic.vehicles.speed_factor.std must be finite and not negative "
            "(got 'inf')",
        ),
        (
            "vehicles",
            {"speed_factor": "inf"},
            "traffic.vehicles.speed_factor must be finite (got 'inf')",
        ),
        (
            "vehicles",
            {"ignore_lights": {"mean": 3}},
            "traffic.vehicles.ignore_lights.mean must be within [0, 1] (got 3)",
        ),
    ],
)
def test_a_config_error_names_the_full_key_and_the_value_as_written(
    group: str, mapping: dict, message: str
) -> None:
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    cls = {
        "vehicles": VehicleParameters,
        "pedestrians": PedestrianParameters,
        "bicycles": BicycleParameters,
    }[group]
    with pytest.raises(ValueError) as caught:
        cls.from_mapping(mapping)  # type: ignore[attr-defined]
    assert str(caught.value) == message


def test_a_constructor_error_names_the_node_of_its_field() -> None:
    """Built in Python, the same field is told apart by its node: a
    ``min_gap_m`` is a vehicle's, a pedestrian's or a bicycle's."""
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    for cls, node in (
        (VehicleParameters, "traffic.vehicles"),
        (PedestrianParameters, "traffic.pedestrians"),
        (BicycleParameters, "traffic.bicycles"),
    ):
        with pytest.raises(ValueError) as caught:
            cls(min_gap_m=Spread(-1.0, 0.5))  # type: ignore[operator]
        assert str(caught.value) == (
            f"{node}.min_gap_m must be within [0, inf] (got a mean of -1.0)"
        )
    with pytest.raises(ValueError) as caught:
        VehicleParameters(speed_factor=math.inf)
    assert str(caught.value) == (
        "traffic.vehicles.speed_factor must be finite (got a mean of inf)"
    )


def test_a_trafficparametersaction_field_names_its_std() -> None:
    from autoware_carla_scenario.traffic.authoring import (
        authored_bicycle_parameters,
        authored_vehicle_parameters,
    )

    with pytest.raises(ValueError) as caught:
        authored_vehicle_parameters(speed_factor_mean=1.0, speed_factor_std=-0.5)
    assert str(caught.value) == (
        "speed_factor_std must be finite and not negative (got -0.5)"
    )
    with pytest.raises(ValueError, match=r"^traffic\.bicycles\.decel must be within"):
        authored_bicycle_parameters(bicycle_decel_mean=-1.0)


def test_a_mapping_with_an_unknown_key_is_refused() -> None:
    with pytest.raises(ValueError, match="reaction_time"):
        VehicleParameters.from_mapping({"reaction_time": 1.0})


def test_the_traffic_config_reads_its_vehicles_and_pedestrians_nodes() -> None:
    config = TrafficConfig.from_mapping(
        {
            "backend": "sumo",
            "options": {},
            "vehicles": {"speed_factor": 0.8, "follow_visibility": None},
            "pedestrians": {"walking_speed_mps": 1.2},
        }
    )
    assert config.vehicles == VehicleParameters(speed_factor=Spread(0.8))
    assert config.pedestrians == PedestrianParameters(walking_speed_mps=Spread(1.2))
    empty = TrafficConfig.from_mapping({})
    assert empty.vehicles == VehicleParameters()
    assert empty.pedestrians == PedestrianParameters()


@pytest.mark.parametrize("key", ["options", "vehicles", "pedestrians", "bicycles"])
@pytest.mark.parametrize(
    ("value", "shown"),
    [(False, "False"), (0, "0"), ("", "''"), ([], "[]"), ("fast", "'fast'")],
)
def test_a_traffic_node_that_is_no_mapping_is_refused(
    key: str, value: Any, shown: str
) -> None:
    """Each read as the defaults (``x or {}``) before #2143; only an absent
    or null node is."""
    with pytest.raises(ValueError) as refused:
        TrafficConfig.from_mapping({key: value})
    assert str(refused.value) == f"traffic.{key} must be a mapping, got {shown}"


@pytest.mark.parametrize(
    ("value", "shown"), [(False, "False"), (0, "0"), ("", "''"), (["sumo"], "['sumo']")]
)
def test_a_traffic_backend_that_is_no_name_is_refused(value: Any, shown: str) -> None:
    """Read as its ``str()`` (``'False'``, ...) before #2156, and refused only
    later as an unknown backend."""
    with pytest.raises(ValueError) as refused:
        TrafficConfig.from_mapping({"backend": value})
    assert (
        str(refused.value) == f"traffic.backend must be a backend's name, got {shown}"
    )


def test_a_null_traffic_backend_is_the_default() -> None:
    """Read as the backend ``'None'`` before #2156."""
    assert TrafficConfig.from_mapping({"backend": None}).backend == "traffic_manager"
    assert TrafficConfig.from_mapping({"backend": "sumo"}).backend == "sumo"


def test_a_null_traffic_node_is_the_defaults() -> None:
    config = TrafficConfig.from_mapping(
        {"options": None, "vehicles": None, "pedestrians": None, "bicycles": None}
    )
    assert config == TrafficConfig.from_mapping({})
    assert config.options == {}


def test_a_traffic_node_from_omegaconf_is_read_as_before() -> None:
    from omegaconf import OmegaConf

    node = OmegaConf.create(
        {"options": {"port": 8100}, "vehicles": {"speed_factor": 0.8}}
    )
    config = TrafficConfig.from_mapping(node)
    assert config.options == {"port": 8100}
    assert config.vehicles == VehicleParameters(speed_factor=Spread(0.8))


def test_the_old_parameters_node_points_to_the_new_ones() -> None:
    with pytest.raises(ValueError, match="traffic.vehicles.*traffic.pedestrians"):
        TrafficConfig.from_mapping({"parameters": {"speed_factor": 0.8}})


def test_restricting_keeps_only_what_is_supported() -> None:
    parameters = VehicleParameters(
        speed_factor=Spread(0.8), reaction_time_s=Spread(1.5)
    )
    assert parameters.restricted_to({"speed_factor"}) == VehicleParameters(
        speed_factor=Spread(0.8)
    )


# ---------------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------------


def test_a_field_another_backend_supports_is_refused_naming_it() -> None:
    parameters = VehicleParameters(
        speed_factor=Spread(0.9), reaction_time_s=Spread(1.5), decel=Spread(4.0)
    )
    with pytest.raises(TrafficParameterError) as raised:
        TrafficManagerBackend(vehicles=parameters)
    message = str(raised.value)
    assert "'traffic_manager' traffic backend does not support" in message
    assert (
        "traffic.vehicles.reaction_time_s can only be used with the 'sumo' backend"
        in message
    )
    assert "traffic.vehicles.decel can only be used with" in message
    # A field it does support is not named.
    assert "speed_factor" not in message


def test_a_backend_that_reads_no_parameters_refuses_every_one() -> None:
    with pytest.raises(
        TrafficParameterError,
        match="speed_factor can only be used with the 'traffic_manager' or "
        "'sumo' backends",
    ):
        NullTrafficBackend().set_vehicle_parameters(
            VehicleParameters(speed_factor=Spread(1.0))
        )
    # Nothing set is nothing refused.
    NullTrafficBackend().set_vehicle_parameters(VehicleParameters())


def test_building_a_backend_checks_its_parameters() -> None:
    with pytest.raises(TrafficParameterError, match="'sumo' backend"):
        build_backend(
            "traffic_manager", {}, VehicleParameters(reaction_time_s=Spread(1.0))
        )
    backend = build_backend(
        "traffic_manager", {}, VehicleParameters(min_gap_m=Spread(3.0))
    )
    assert backend.vehicle_parameters.min_gap_m == Spread(3.0)


def test_each_backend_supports_what_the_table_says() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

    assert TrafficManagerBackend().supported_vehicle_parameters() == {
        "speed_factor",
        "min_gap_m",
        "lane_changes",
        "ignore_lights",
        "ignore_signs",
        "ignore_vehicles",
        "ignore_walkers",
        "random_lane_changes",
        "follow_visibility",
    }
    assert SumoTrafficBackend().supported_vehicle_parameters() == {
        "speed_factor",
        "min_gap_m",
        "lane_changes",
        "accel",
        "decel",
        "reaction_time_s",
        "imperfection",
        "max_lateral_speed_mps",
        "max_lateral_accel",
        "follow_visibility",
    }
    # A lateral acceleration only with SUMO's sublane model, its default.
    lane_based = SumoTrafficBackend(SumoBackendConfig(lateral_resolution_m=None))
    assert lane_based.supported_vehicle_parameters() == (
        SumoTrafficBackend().supported_vehicle_parameters() - {"max_lateral_accel"}
    )
    assert NullTrafficBackend().supported_vehicle_parameters() == set()


def test_every_hand_written_field_list_names_every_field() -> None:
    """The methods spell the fields out: a field added must be added there too."""
    fields = set(VehicleParameters.__dataclass_fields__)  # type: ignore[attr-defined]
    everything = VehicleParameters(
        speed_factor=Spread(1.0),
        min_gap_m=Spread(1.0),
        lane_changes=True,
        ignore_lights=Spread(0.5),
        ignore_signs=Spread(0.5),
        ignore_vehicles=Spread(0.5),
        ignore_walkers=Spread(0.5),
        random_lane_changes=Spread(0.5),
        accel=Spread(1.0),
        decel=Spread(1.0),
        reaction_time_s=Spread(1.0),
        imperfection=Spread(0.5),
        max_lateral_speed_mps=Spread(1.0),
        max_lateral_accel=Spread(1.0),
        follow_visibility=True,
    )
    assert set(everything.set_fields()) == fields
    assert set(everything.describe()) == fields
    assert everything.restricted_to(fields) == everything


# ---------------------------------------------------------------------------
# What the TrafficManager makes of them
# ---------------------------------------------------------------------------


def test_the_traffic_manager_sets_the_speed_and_gap_on_each_vehicle() -> None:
    client = _Client()
    backend = TrafficManagerBackend(
        client=client,
        vehicles=VehicleParameters(speed_factor=Spread(0.8), min_gap_m=Spread(3.5)),
    )
    npc = _Actor(1)
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(_World([npc]))
    (difference,) = client.tm.called("vehicle_percentage_speed_difference")
    assert difference[0] is npc and difference[1] == pytest.approx(20.0)
    assert client.tm.called("distance_to_leading_vehicle") == [(npc, 3.5)]
    assert backend.describe()["vehicles"] == {
        "speed_factor": {"mean": 0.8, "std": 0.0},
        "min_gap_m": {"mean": 3.5, "std": 0.0},
    }


def test_the_traffic_manager_sets_each_vehicles_parameters_on_autopilot() -> None:
    client = _Client()
    backend = TrafficManagerBackend(
        client=client,
        vehicles=VehicleParameters(
            lane_changes=False,
            ignore_lights=Spread(0.25),
            ignore_signs=Spread(0.5),
            ignore_vehicles=Spread(0.0),
            ignore_walkers=Spread(1.0),
            random_lane_changes=Spread(0.1),
        ),
    )
    npc, ego = _Actor(1), _Actor(2)
    world = _World([npc, ego])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world, skip_actor_ids={ego.id})
    tm = client.tm
    assert tm.called("auto_lane_change") == [(npc, False)]
    assert tm.called("ignore_lights_percentage") == [(npc, 25.0)]
    assert tm.called("ignore_signs_percentage") == [(npc, 50.0)]
    assert tm.called("ignore_vehicles_percentage") == [(npc, 0.0)]
    assert tm.called("ignore_walkers_percentage") == [(npc, 100.0)]
    (left,) = tm.called("random_left_lanechange_percentage")
    (right,) = tm.called("random_right_lanechange_percentage")
    assert left[1] == pytest.approx(10.0) and right[1] == pytest.approx(10.0)
    assert ego.autopilot == []


def test_the_traffic_manager_without_parameters_sets_nothing_more() -> None:
    client = _Client()
    backend = TrafficManagerBackend(client=client)
    backend.prepare(TrafficContext(client=client, random_seed=1))
    actor = _Actor(1)
    backend.start(_World([actor]))
    # The global percentage is LibCarla's own default (0), set, not assumed;
    # the lights of the vehicle it drives are its to switch (#4462).
    assert {name for name, _ in client.tm.calls} == {
        "set_synchronous_mode",
        "set_random_device_seed",
        "global_percentage_speed_difference",
        "update_vehicle_lights",
    }
    assert client.tm.called("global_percentage_speed_difference") == [(0.0,)]
    assert client.tm.called("update_vehicle_lights") == [(actor, True)]
    assert "vehicles" not in backend.describe()


class _Entity:
    def __init__(self, actor: _Actor) -> None:
        self.actor = actor
        self.role_name = "npc"


def _released_before_start(
    vehicles: VehicleParameters,
) -> Tuple[_Client, TrafficManagerBackend, _World, _Actor, _Entity]:
    """A vehicle the scenario drives from its init (a trajectory), so not put
    on autopilot at start."""
    client = _Client()
    backend = TrafficManagerBackend(client=client, vehicles=vehicles)
    npc = _Actor(42)
    world = _World([npc])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.release_actor(world, npc)  # type: ignore[arg-type]
    backend.start(world)  # type: ignore[arg-type]
    return client, backend, world, npc, _Entity(npc)


def _speed_differences(client: _Client) -> List[float]:
    return [args[1] for args in client.tm.called("vehicle_percentage_speed_difference")]


def test_an_entity_override_before_its_first_autopilot_is_kept() -> None:
    """#1090: the first draw on autopilot draws the override, not the run's."""
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.8), min_gap_m=Spread(3.5))
    )
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3)),
        entity,  # type: ignore[arg-type]
    )
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_differences(client) == [pytest.approx(-30.0)]
    # The fields it does not override are the run's.
    assert client.tm.called("distance_to_leading_vehicle") == [(npc, 3.5)]
    assert backend._speed_differences[42] == pytest.approx(-30.0)


def test_entity_overrides_layer_in_order() -> None:
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.8), min_gap_m=Spread(3.5))
    )
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3), min_gap_m=Spread(6.0)),
        entity,  # type: ignore[arg-type]
    )
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(0.5)),
        entity,  # type: ignore[arg-type]
    )
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_differences(client) == [pytest.approx(50.0)]
    assert client.tm.called("distance_to_leading_vehicle") == [(npc, 6.0)]


def test_an_entity_override_of_a_vehicle_on_autopilot_draws_at_once() -> None:
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(speed_factor=Spread(0.8))
    )
    npc = _Actor(1)
    world = _World([npc])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world)  # type: ignore[arg-type]
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3)),
        _Entity(npc),  # type: ignore[arg-type]
    )
    assert _speed_differences(client) == [pytest.approx(20.0), pytest.approx(-30.0)]


def test_a_later_override_of_every_vehicle_wins_over_an_entity_override() -> None:
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.8))
    )
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3), min_gap_m=Spread(6.0)),
        entity,  # type: ignore[arg-type]
    )
    backend.override_vehicle_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(0.9)),
    )
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_differences(client) == [pytest.approx(10.0)]
    assert client.tm.called("distance_to_leading_vehicle") == [(npc, 6.0)]


def test_entity_overrides_are_forgotten_when_the_run_closes() -> None:
    """The next run (whose actor may have the same id) draws its own."""
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.8))
    )
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3)),
        entity,  # type: ignore[arg-type]
    )
    backend.close()
    assert backend._entity_overrides == {}
    client.tm.calls.clear()
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(_World([_Actor(42)]))  # type: ignore[arg-type]
    assert _speed_differences(client) == [pytest.approx(20.0)]


# ---------------------------------------------------------------------------
# A vehicle's first draw keeps what it was told before it (#1096)
# ---------------------------------------------------------------------------


def _speed_calls(client: _Client) -> List[Tuple[str, Any]]:
    return [
        (name, args[1])
        for name, args in client.tm.calls
        if name in ("set_desired_speed", "vehicle_percentage_speed_difference")
    ]


class _SpawningWorld(_World):
    """Enough of a world to spawn one background vehicle in."""

    def __init__(self, actor: _Actor) -> None:
        super().__init__([actor])
        self.actor = actor

    def get_blueprint_library(self) -> Any:
        from types import SimpleNamespace  # noqa: PLC0415

        return SimpleNamespace(
            filter=lambda pattern: [SimpleNamespace(has_attribute=lambda n: False)]
        )

    def try_spawn_actor(self, blueprint: Any, transform: Any) -> _Actor:
        return self.actor

    def get_map(self) -> Any:
        from types import SimpleNamespace  # noqa: PLC0415

        import typesafe_carla.carla as carla  # noqa: PLC0415

        return SimpleNamespace(
            get_waypoint=lambda location, **kwargs: SimpleNamespace(
                transform=carla.Transform(location, carla.Rotation())
            )
        )


def test_a_background_vehicle_spawned_before_start_keeps_its_exact_speed() -> None:
    """The background cap of #967 survives the draw at start."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(speed_factor=Spread(1.0))
    )
    backend.prepare(TrafficContext(client=client, random_seed=1))
    client.tm.calls.clear()
    npc = _Actor(7)
    npc.set_target_velocity = lambda velocity: None  # type: ignore[attr-defined]
    world = _SpawningWorld(npc)
    spot = carla.Transform(carla.Location(x=10.0), carla.Rotation())
    backend.spawn_background(world, spot, speed_kmh=20.0)  # type: ignore[arg-type]
    backend.start(world)  # type: ignore[arg-type]
    assert _speed_calls(client) == [("set_desired_speed", 20.0)]
    assert backend._exact_kmh == {7: 20.0}
    assert backend._speed_differences == {}


def test_a_speed_set_before_start_is_kept_over_the_speed_factor() -> None:
    """An init-phase SetSpeed, as a SetSpeed after the draw is."""
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(speed_factor=Spread(0.9))
    )
    npc = _Actor(3)
    world = _World([npc])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    client.tm.calls.clear()
    backend.set_desired_speed(_Entity(npc), world, 0.0)  # type: ignore[arg-type]
    backend.start(world)  # type: ignore[arg-type]
    assert _speed_calls(client) == [("set_desired_speed", 0.0)]
    assert backend._exact_kmh == {3: 0.0}


def test_a_speed_set_while_released_is_kept_on_resume() -> None:
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.9))
    )
    backend.set_desired_speed(entity, world, 15.0)  # type: ignore[arg-type]
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_calls(client) == [("set_desired_speed", 15.0)]
    assert backend._exact_kmh == {42: 15.0}
    # Its speed factor was drawn all the same: a later override still draws.
    backend.override_vehicle_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(0.8)),
    )
    assert _speed_calls(client)[-1] == (
        "vehicle_percentage_speed_difference",
        pytest.approx(20.0),
    )


def test_an_entity_override_after_a_speed_wins_at_the_first_draw() -> None:
    """The one given last wins: an override of ``speed_factor`` given after
    the speed, both before the first draw, is sent by it."""
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.9))
    )
    backend.set_desired_speed(entity, world, 15.0)  # type: ignore[arg-type]
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3)),
        entity,  # type: ignore[arg-type]
    )
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_calls(client) == [
        ("set_desired_speed", 15.0),
        ("vehicle_percentage_speed_difference", pytest.approx(-30.0)),
    ]
    assert backend._exact_kmh == {}


def test_a_run_override_after_a_speed_wins_at_the_first_draw() -> None:
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.9))
    )
    backend.set_desired_speed(entity, world, 15.0)  # type: ignore[arg-type]
    backend.override_vehicle_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(0.8)),
    )
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_calls(client)[-1] == (
        "vehicle_percentage_speed_difference",
        pytest.approx(20.0),
    )
    assert backend._exact_kmh == {}


def test_a_speed_after_an_entity_override_wins_at_the_first_draw() -> None:
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(speed_factor=Spread(0.9))
    )
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(speed_factor=Spread(1.3)),
        entity,  # type: ignore[arg-type]
    )
    backend.set_desired_speed(entity, world, 15.0)  # type: ignore[arg-type]
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _speed_calls(client) == [("set_desired_speed", 15.0)]
    assert backend._exact_kmh == {42: 15.0}


def _stub_route_planning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``follow_route`` plan a route of three points with no map."""
    from types import SimpleNamespace  # noqa: PLC0415

    import autoware_carla_scenario.coordinate.map_manager as map_manager  # noqa: PLC0415
    import autoware_carla_scenario.coordinate.transform as transform  # noqa: PLC0415
    import autoware_carla_scenario.odd.route_plan as route_plan  # noqa: PLC0415
    import autoware_carla_scenario.traffic.traffic_manager as traffic_manager  # noqa: PLC0415

    monkeypatch.setattr(route_plan, "route_poses", lambda *a, **k: [0, 1, 2])
    monkeypatch.setattr(transform, "to_carla_location", lambda pose: pose)
    monkeypatch.setattr(
        map_manager.MapManager,
        "get_instance",
        staticmethod(lambda: SimpleNamespace(lanelet_map=None, routing_graph=None)),
    )
    monkeypatch.setattr(traffic_manager, "run_carla_map", lambda world: None)
    monkeypatch.setattr(
        traffic_manager, "_clear_of_junctions", lambda m, points: list(points)
    )
    monkeypatch.setattr(traffic_manager, "_in_junction", lambda m, p: False)
    monkeypatch.setattr(traffic_manager, "_at_junction_mouth", lambda m, p: False)
    monkeypatch.setattr(traffic_manager, "_lane_change_marks", lambda path: [])


def test_a_route_given_before_start_keeps_lane_changes_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``follow_route`` turns the TrafficManager's lane changes off; the
    first draw of ``lane_changes: true`` does not turn them back on."""
    from types import SimpleNamespace  # noqa: PLC0415

    _stub_route_planning(monkeypatch)
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(lane_changes=True)
    )
    npc, other = _Actor(5), _Actor(6)
    world = _World([npc, other])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    client.tm.calls.clear()
    backend.follow_route(
        _Entity(npc),  # type: ignore[arg-type]
        world,  # type: ignore[arg-type]
        [SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
    )
    backend.start(world)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, False), (other, True)]


@pytest.mark.parametrize(
    ("lane_changes", "after"), [(True, True), (False, False), (None, True)]
)
def test_the_end_of_a_route_gives_lane_changes_back(
    monkeypatch: pytest.MonkeyPatch, lane_changes: Optional[bool], after: bool
) -> None:
    """``end_route`` undoes ``follow_route``'s lane-change lock (#1100): the
    run's ``lane_changes`` again, ``false`` kept off, and unset the
    TrafficManager's own default, which is on."""
    from types import SimpleNamespace  # noqa: PLC0415

    _stub_route_planning(monkeypatch)
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(lane_changes=lane_changes)
    )
    npc = _Actor(5)
    world = _World([npc])
    entity = _Entity(npc)
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world)  # type: ignore[arg-type]
    backend.follow_route(
        entity,  # type: ignore[arg-type]
        world,  # type: ignore[arg-type]
        [SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
    )
    assert backend._route_locked == {5}
    client.tm.calls.clear()

    backend.end_route(entity, world)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, after)]
    assert backend._route_locked == set()
    # Safe to repeat: nothing more to give back.
    backend.end_route(entity, world)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, after)]


class _Point:
    """A CARLA location on the x axis, for the distance to a path's end."""

    def __init__(self, x: float) -> None:
        self.x = float(x)
        self.y = 0.0

    def distance(self, other: "_Point") -> float:
        return abs(self.x - other.x)


class _MovingActor(_Actor):
    def __init__(self, actor_id: int) -> None:
        super().__init__(actor_id)
        self.location = _Point(0.0)
        self.is_alive = True

    def get_location(self) -> _Point:
        return self.location


@pytest.mark.parametrize(("lane_changes", "after"), [(None, True), (False, False)])
def test_a_route_used_up_gives_lane_changes_back(
    monkeypatch: pytest.MonkeyPatch, lane_changes: Optional[bool], after: bool
) -> None:
    """A route nothing watches to its end (an untimed ``RoutingAction``
    hands it over and is done) is ended by the backend where the vehicle uses
    its path up (#1100): its lane changes come back there, not before."""
    from types import SimpleNamespace  # noqa: PLC0415

    import autoware_carla_scenario.coordinate.transform as transform  # noqa: PLC0415

    _stub_route_planning(monkeypatch)
    monkeypatch.setattr(transform, "to_carla_location", lambda pose: _Point(5 * pose))
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(lane_changes=lane_changes)
    )
    npc = _MovingActor(5)
    world = _World([npc])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world)  # type: ignore[arg-type]
    backend.follow_route(
        _Entity(npc),  # type: ignore[arg-type]
        world,  # type: ignore[arg-type]
        [SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
    )
    client.tm.calls.clear()

    backend._keep_scenario_vehicles(world, 0.0)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == []
    assert backend._route_locked == {5}

    npc.location = _Point(8.0)  # within a point's spacing of its last, 10 m
    backend._keep_scenario_vehicles(world, 0.05)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, after)]
    assert backend._route_locked == set()
    backend._keep_scenario_vehicles(world, 0.1)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, after)]


class _PlanePoint:
    """A CARLA location on the ground, for a path that turns."""

    def __init__(self, x: float, y: float) -> None:
        self.x = float(x)
        self.y = float(y)

    def distance(self, other: "_PlanePoint") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __repr__(self) -> str:
        return f"({self.x:g}, {self.y:g})"


def _block_loop() -> List[_PlanePoint]:
    """Round a 40 m block from (0, 0), a point every 5 m, back to 3 m from
    where it started."""
    return (
        [_PlanePoint(x, 0) for x in range(0, 41, 5)]
        + [_PlanePoint(40, y) for y in range(5, 41, 5)]
        + [_PlanePoint(x, 40) for x in range(35, -1, -5)]
        + [_PlanePoint(0, y) for y in range(35, 2, -5)]
        + [_PlanePoint(0, 3)]
    )


def _on_a_route(
    monkeypatch: pytest.MonkeyPatch, poses: List[_PlanePoint]
) -> Tuple[_Client, TrafficManagerBackend, _World, "_MovingActor"]:
    """A vehicle standing on the first of *poses*, given the route through
    them with ``lane_changes: true``; the calls so far cleared."""
    from types import SimpleNamespace  # noqa: PLC0415

    import autoware_carla_scenario.odd.route_plan as route_plan  # noqa: PLC0415

    _stub_route_planning(monkeypatch)
    monkeypatch.setattr(route_plan, "route_poses", lambda *a, **k: list(poses))
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(lane_changes=True)
    )
    npc = _MovingActor(5)
    npc.location = poses[0]  # type: ignore[assignment]
    world = _World([npc])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world)  # type: ignore[arg-type]
    backend.follow_route(
        _Entity(npc),  # type: ignore[arg-type]
        world,  # type: ignore[arg-type]
        [SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
    )
    client.tm.calls.clear()
    return client, backend, world, npc


def _drive(
    backend: TrafficManagerBackend,
    world: _World,
    npc: "_MovingActor",
    points: List[_PlanePoint],
) -> List[bool]:
    """Put *npc* on each of *points* in turn, a tick at each: whether its
    lanes were still locked after each.  All at the run's start, before its
    first look for standing or a dead end is due."""
    locked = []
    for point in points:
        npc.location = point  # type: ignore[assignment]
        backend._keep_scenario_vehicles(world, 0.0)  # type: ignore[arg-type]
        locked.append(5 in backend._route_locked)
    return locked


def test_a_loop_route_is_not_used_up_where_it_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route that ends 3 m from where it starts keeps its lane-change lock
    until the vehicle has driven round it: its end is near from the start,
    but not reached (#1105)."""
    loop = _block_loop()
    client, backend, world, npc = _on_a_route(monkeypatch, loop)

    locked = _drive(backend, world, npc, loop)
    # Unlocked at (0, 5), 2 m from its end: within a point's spacing of it.
    assert locked == [True] * (len(loop) - 2) + [False, False]
    assert client.tm.called("auto_lane_change") == [(npc, True)]


def test_a_straight_route_is_used_up_at_its_end_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Driven off its points by a little, a vehicle on a straight route gets
    its lane changes back at the end and not before."""
    line = [_PlanePoint(x, 0) for x in range(0, 61, 5)]
    client, backend, world, npc = _on_a_route(monkeypatch, line)

    beside = [_PlanePoint(p.x, 2.0) for p in line]
    locked = _drive(backend, world, npc, beside)
    assert locked == [True] * (len(line) - 1) + [False]
    assert client.tm.called("auto_lane_change") == [(npc, True)]


def test_a_loop_vehicle_re_registered_near_its_start_keeps_its_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-registered standing at its start, a vehicle on a loop route is
    given the rest of its path again, not cut after the loop's last point,
    3 m away (#1105)."""
    loop = _block_loop()
    client, backend, world, npc = _on_a_route(monkeypatch, loop)
    _drive(backend, world, npc, [loop[0]])
    kept = backend._kept[5]

    backend._keep_standing(kept, 0.0, 0.0)
    backend._keep_standing(kept, 0.0, 61.0)
    # The point beside it (5 m on) is taken as passed, as on any path.
    assert client.tm.called("set_path") == [(npc, loop[2:])]
    assert 5 in backend._route_locked


def test_a_vehicle_driven_off_its_route_picks_it_up_further_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Driven 20 m off a straight route for 110 m, far past the points about
    its progress, a vehicle back on it further on goes on from there and gets
    its lane changes back at the end: its progress does not stall for good."""
    line = [_PlanePoint(x, 0) for x in range(0, 201, 5)]
    client, backend, world, npc = _on_a_route(monkeypatch, line)

    drive = [_PlanePoint(x, 20 if 10 < x < 120 else 0) for x in range(0, 201, 2)]
    locked = _drive(backend, world, npc, drive)
    assert locked[-1] is False
    assert locked.index(False) == len(drive) - 3  # At (196, 0), 4 m from its end.
    assert client.tm.called("auto_lane_change") == [(npc, True)]


def test_a_u_turn_vehicle_re_registered_is_not_sent_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-registered on the way back of a U-turn, nearer a point of the way
    out it has passed than any of the way back, a vehicle is given the rest
    of its path from where it has come to, not the way out again (#1105)."""
    out = [_PlanePoint(x, 0) for x in range(0, 41, 5)]
    back = [_PlanePoint(x, 6) for x in range(40, -1, -5)]
    poses = out + back
    client, backend, world, npc = _on_a_route(monkeypatch, poses)
    # At (30, 6), come to (25, 6) 5 m on; then swung wide, 2 m from (25, 0)
    # on the way out.
    _drive(backend, world, npc, poses[:12] + [_PlanePoint(27, 2)])
    kept = backend._kept[5]

    backend._keep_standing(kept, 0.0, 0.0)
    backend._keep_standing(kept, 0.0, 61.0)
    assert client.tm.called("set_path") == [(npc, poses[13:])]


def test_a_resumed_vehicle_goes_on_from_where_it_was_driven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Released half way round a loop and driven by the scenario to its end,
    a vehicle resumed there has used its route up: its progress went on
    while it was released."""
    loop = _block_loop()
    client, backend, world, npc = _on_a_route(monkeypatch, loop)
    half = len(loop) // 2
    _drive(backend, world, npc, loop[:half])
    backend.release_actor(world, npc)  # type: ignore[arg-type]

    _drive(backend, world, npc, loop[half:])
    assert 5 in backend._route_locked
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert _drive(backend, world, npc, [loop[-1]]) == [False]


def test_the_end_of_a_route_follows_the_entity_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vehicle whose own override turned its lane changes off keeps them
    off when its route ends, whatever the run's parameters say."""
    from types import SimpleNamespace  # noqa: PLC0415

    _stub_route_planning(monkeypatch)
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(lane_changes=True)
    )
    npc = _Actor(5)
    world = _World([npc])
    entity = _Entity(npc)
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world)  # type: ignore[arg-type]
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(lane_changes=False),
        entity,  # type: ignore[arg-type]
    )
    backend.follow_route(
        entity,  # type: ignore[arg-type]
        world,  # type: ignore[arg-type]
        [SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
    )
    client.tm.calls.clear()
    backend.end_route(entity, world)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, False)]


def test_the_end_of_no_route_sends_nothing() -> None:
    """A vehicle never given a route has no lane-change lock to give back."""
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(lane_changes=True)
    )
    npc = _Actor(5)
    world = _World([npc])
    backend.prepare(TrafficContext(client=client, random_seed=1))
    backend.start(world)  # type: ignore[arg-type]
    client.tm.calls.clear()
    backend.end_route(_Entity(npc), world)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == []


def test_a_lane_changes_override_after_a_route_wins_at_the_first_draw() -> None:
    client, backend, world, npc, entity = _released_before_start(
        VehicleParameters(lane_changes=True)
    )
    backend._route_locked.add(42)  # as follow_route leaves it
    backend.override_entity_parameters(
        world,  # type: ignore[arg-type]
        VehicleParameters(lane_changes=True),
        entity,  # type: ignore[arg-type]
    )
    backend.resume_actor(world, npc)  # type: ignore[arg-type]
    assert client.tm.called("auto_lane_change") == [(npc, True)]


# ---------------------------------------------------------------------------
# Pedestrians
# ---------------------------------------------------------------------------


def test_every_pedestrian_field_names_the_backends_that_support_it() -> None:
    assert set(PEDESTRIAN_PARAMETER_BACKENDS) == set(
        PedestrianParameters.__dataclass_fields__  # type: ignore[attr-defined]
    )
    everything = PedestrianParameters(
        walking_speed_mps=Spread(1.0),
        min_gap_m=Spread(0.5),
        red_light_violation_s=Spread(10.0),
    )
    assert set(everything.set_fields()) == set(PEDESTRIAN_PARAMETER_BACKENDS)
    assert set(everything.describe()) == set(PEDESTRIAN_PARAMETER_BACKENDS)


@pytest.mark.parametrize(
    "field, value",
    [
        ("walking_speed_mps", 0.0),
        ("min_gap_m", -1.0),
        ("red_light_violation_s", -1.0),
    ],
)
def test_an_impossible_pedestrian_value_is_refused(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        PedestrianParameters(**{field: Spread(value)})  # type: ignore[arg-type]


def test_the_traffic_manager_refuses_pedestrian_parameters() -> None:
    """It drives no pedestrians, so it can honour none of them."""
    assert TrafficManagerBackend().supported_pedestrian_parameters() == set()
    with pytest.raises(
        TrafficParameterError,
        match="traffic.pedestrians.walking_speed_mps can only be used with the "
        "'sumo' backend",
    ):
        build_backend(
            "traffic_manager",
            {},
            pedestrians=PedestrianParameters(walking_speed_mps=Spread(1.2)),
        )


def test_the_pedestrian_parameters_are_recorded() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(
        pedestrians=PedestrianParameters(red_light_violation_s=Spread(30.0))
    )
    assert backend.describe()["pedestrians"] == {
        "red_light_violation_s": {"mean": 30.0, "std": 0.0}
    }


def test_every_hand_written_bicycle_field_list_names_every_field() -> None:
    """The methods spell the fields out: a field added must be added there too."""
    from autoware_carla_scenario.traffic.parameters import (
        BICYCLE_BOUNDS,
        BICYCLE_PARAMETER_BACKENDS,
        BicycleParameters,
    )

    fields = set(BicycleParameters.__dataclass_fields__)  # type: ignore[attr-defined]
    assert fields == set(BICYCLE_BOUNDS) == set(BICYCLE_PARAMETER_BACKENDS)
    everything = BicycleParameters(
        **{name: 1.0 if name != "imperfection" else 0.5 for name in fields}
    )
    assert set(everything.set_fields()) == fields
    assert set(everything.describe()) == fields
    assert everything.overridden_by(BicycleParameters()) == everything
    assert BicycleParameters(decel=2.0).overridden_by(
        BicycleParameters(accel=1.0, decel=3.0)
    ) == BicycleParameters(accel=1.0, decel=3.0)


def test_a_bicycle_parameter_out_of_its_bounds_is_refused() -> None:
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    with pytest.raises(ValueError, match="imperfection"):
        BicycleParameters(imperfection=1.5)
    with pytest.raises(ValueError, match="max_speed_mps"):
        BicycleParameters.from_mapping({"max_speed_mps": 0.1})


def test_the_traffic_config_reads_the_bicycle_parameters() -> None:
    from autoware_carla_scenario.traffic.config import TrafficConfig
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    config = TrafficConfig.from_mapping(
        {
            "backend": "sumo",
            "bicycles": {"max_speed_mps": {"mean": 4.0, "std": 0.5}, "decel": None},
        }
    )
    assert config.bicycles == BicycleParameters(max_speed_mps=Spread(4.0, 0.5))
    backend = build_backend("sumo", {}, bicycles=config.bicycles)
    assert backend.describe()["bicycles"] == {
        "max_speed_mps": {"mean": 4.0, "std": 0.5}
    }
    with pytest.raises(TrafficParameterError, match="traffic.bicycles"):
        build_backend("traffic_manager", {}, bicycles=config.bicycles)


# --- The bool fields read strictly, and no bool taken as a number (#1490) ---


@pytest.mark.parametrize(
    "spelling, expected",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("False", False),
        (" yes ", True),
        ("NO", False),
        ("on", True),
        ("off", False),
        ("1", True),
        ("0", False),
    ],
)
@pytest.mark.parametrize("field", ["lane_changes", "follow_visibility"])
def test_a_bool_vehicle_field_is_stored_as_a_real_bool(
    field: str, spelling: Any, expected: bool
) -> None:
    from_mapping = VehicleParameters.from_mapping({field: spelling})
    direct = VehicleParameters(**{field: spelling})
    for parameters in (from_mapping, direct):
        value = getattr(parameters, field)
        assert type(value) is bool
        assert value is expected


@pytest.mark.parametrize("field", ["lane_changes", "follow_visibility"])
def test_a_bool_vehicle_field_left_unset_keeps_the_backends_default(
    field: str,
) -> None:
    assert getattr(VehicleParameters.from_mapping({field: None}), field) is None
    assert field not in VehicleParameters.from_mapping({}).set_fields()


@pytest.mark.parametrize("value", ["ture", "enabled", "", 2, -1, 0.5, 1.0, [True]])
@pytest.mark.parametrize("field", ["lane_changes", "follow_visibility"])
def test_a_bool_vehicle_field_spelling_neither_is_refused(
    field: str, value: Any
) -> None:
    with pytest.raises(ValueError, match=rf"traffic\.vehicles\.{field} must be true"):
        VehicleParameters.from_mapping({field: value})
    with pytest.raises(ValueError, match=rf"traffic\.vehicles\.{field} must be true"):
        VehicleParameters(**{field: value})
    with pytest.raises(ValueError, match=rf"traffic\.vehicles\.{field}"):
        TrafficConfig.from_mapping({"vehicles": {field: value}})


def test_a_hydra_no_or_off_override_turns_the_field_off() -> None:
    """Hydra leaves ``lane_changes=no`` a string: it must read as false, for
    the TrafficManager and SUMO alike, not as a truthy string."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    parser = OverridesParser.create()
    lane_changes = parser.parse_override("traffic.vehicles.lane_changes=no").value()
    follow = parser.parse_override("traffic.vehicles.follow_visibility=off").value()
    assert (lane_changes, follow) == ("no", "off")
    config = TrafficConfig.from_mapping(
        {"vehicles": {"lane_changes": lane_changes, "follow_visibility": follow}}
    )
    assert config.vehicles.lane_changes is False
    assert config.vehicles.follow_visibility is False
    assert config.vehicles.describe() == {
        "lane_changes": False,
        "follow_visibility": False,
    }


@pytest.mark.parametrize(
    "value, key",
    [
        (True, "ignore_lights"),
        ({"mean": True}, r"ignore_lights\.mean"),
        ({"mean": 0.5, "std": False}, r"ignore_lights\.std"),
    ],
)
def test_a_bool_is_no_numeric_vehicle_value(value: Any, key: str) -> None:
    with pytest.raises(
        ValueError, match=rf"traffic\.vehicles\.{key} must be a number, not a bool"
    ):
        VehicleParameters.from_mapping({"ignore_lights": value})


def test_a_word_is_no_numeric_value() -> None:
    with pytest.raises(
        ValueError, match=r"traffic\.vehicles\.speed_factor must be a number"
    ):
        VehicleParameters.from_mapping({"speed_factor": "fast"})


@pytest.mark.parametrize(
    "value, key",
    [
        pytest.param(10**400, "speed_factor", id="huge"),
        pytest.param(
            {"mean": 1.0, "std": 10**400}, r"speed_factor\.std", id="huge-std"
        ),
    ],
)
def test_a_whole_number_too_big_for_a_float_is_refused_naming_its_key(
    value: Any, key: str
) -> None:
    """#1652: ``float()`` raises OverflowError on it."""
    with pytest.raises(ValueError, match=rf"traffic\.vehicles\.{key} must be a number"):
        VehicleParameters.from_mapping({"speed_factor": value})


def test_a_bool_is_no_numeric_value_when_constructed_directly() -> None:
    from autoware_carla_scenario.traffic.parameters import (
        BicycleParameters,
        as_spread,
    )

    with pytest.raises(ValueError, match=r"traffic\.vehicles\.ignore_lights"):
        VehicleParameters(ignore_lights=True)
    with pytest.raises(ValueError, match=r"traffic\.pedestrians\.min_gap_m"):
        PedestrianParameters(min_gap_m=False)
    with pytest.raises(ValueError, match=r"traffic\.bicycles\.accel"):
        BicycleParameters(accel=True)
    with pytest.raises(ValueError, match="not a bool"):
        as_spread(True)
    with pytest.raises(ValueError, match="not bools"):
        Spread(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bools"):
        Spread(1.0, False)  # type: ignore[arg-type]


def test_a_bool_is_no_numeric_pedestrian_or_bicycle_value() -> None:
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    with pytest.raises(
        ValueError, match=r"traffic\.pedestrians\.walking_speed_mps must be a number"
    ):
        PedestrianParameters.from_mapping({"walking_speed_mps": True})
    with pytest.raises(
        ValueError, match=r"traffic\.bicycles\.max_speed_mps\.mean must be a number"
    ):
        BicycleParameters.from_mapping({"max_speed_mps": {"mean": True}})


def test_the_authored_parameters_refuse_a_bool_and_read_a_spelling() -> None:
    from autoware_carla_scenario.traffic.authoring import (
        authored_vehicle_parameters,
    )

    parameters = authored_vehicle_parameters(lane_changes="off")  # type: ignore[arg-type]
    assert parameters is not None
    assert parameters.lane_changes is False
    with pytest.raises(ValueError, match=r"traffic\.vehicles\.lane_changes"):
        authored_vehicle_parameters(lane_changes="maybe")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="^ignore_lights_mean must be a number, not"):
        authored_vehicle_parameters(ignore_lights_mean=True)
    with pytest.raises(ValueError, match="^ignore_lights_std must be a number, not"):
        authored_vehicle_parameters(ignore_lights_mean=0.5, ignore_lights_std=True)


@pytest.mark.parametrize(
    ("builder", "fields", "message"),
    [
        # The bicycle's own field, not the vehicles' `accel` on the same form.
        (
            "bicycle",
            {"bicycle_accel_std": 1.0},
            "bicycle_accel_std needs bicycle_accel_mean: a std needs a mean",
        ),
        (
            "pedestrian",
            {"pedestrian_min_gap_m_std": 0.2},
            "pedestrian_min_gap_m_std needs pedestrian_min_gap_m_mean",
        ),
        (
            "vehicle",
            {"decel_std": 1.0},
            "decel_std needs decel_mean: a std needs a mean",
        ),
        (
            "bicycle",
            {"bicycle_decel_mean": 3.0, "bicycle_decel_std": -1},
            "bicycle_decel_std must be finite and not negative (got -1)",
        ),
        # Text that is no number was a bare "could not convert string to float".
        (
            "vehicle",
            {"speed_factor_mean": "fast"},
            "speed_factor_mean must be a number (got 'fast')",
        ),
        ("vehicle", {"speed_factor_mean": ""}, "speed_factor_mean must be a number"),
        (
            "vehicle",
            {"speed_factor_mean": 1.0, "speed_factor_std": "wide"},
            "speed_factor_std must be a number (got 'wide')",
        ),
        (
            "bicycle",
            {"bicycle_imperfection_mean": [0.5]},
            "bicycle_imperfection_mean must be a number (got [0.5])",
        ),
        (
            "pedestrian",
            {"walking_speed_mps_mean": 10**400},
            "walking_speed_mps_mean must be a number (got ",
        ),
    ],
)
def test_an_authored_parameter_error_names_its_form_field(
    builder: str, fields: dict[str, Any], message: str
) -> None:
    from autoware_carla_scenario.traffic import authoring

    build = getattr(authoring, f"authored_{builder}_parameters")
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        build(**fields)


def test_an_authored_parameter_reads_a_numbers_text_as_the_editor_does() -> None:
    # The editor's compiler reads a number field's text with float(); a
    # caller passing text is read the same way.
    from autoware_carla_scenario.traffic.authoring import authored_bicycle_parameters
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    assert authored_bicycle_parameters(
        bicycle_accel_mean=" 1.5 ",  # type: ignore[arg-type]
        bicycle_accel_std="0.25",  # type: ignore[arg-type]
    ) == BicycleParameters(accel=Spread(1.5, 0.25))
    assert authored_bicycle_parameters(bicycle_accel_mean=2) == BicycleParameters(
        accel=Spread(2.0)
    )


def test_an_authored_parameter_takes_any_number_float_reads() -> None:
    # A numpy scalar, a Decimal or a Fraction float() reads, as before the
    # fields were checked: only bools and what is no number are refused.
    from decimal import Decimal
    from fractions import Fraction

    import numpy as np

    from autoware_carla_scenario.traffic.authoring import authored_bicycle_parameters
    from autoware_carla_scenario.traffic.parameters import BicycleParameters

    for mean, std in [
        (np.int64(2), np.float32(0.5)),
        (Decimal("2"), Fraction(1, 2)),
    ]:
        assert authored_bicycle_parameters(
            bicycle_accel_mean=mean,  # type: ignore[arg-type]
            bicycle_accel_std=std,  # type: ignore[arg-type]
        ) == BicycleParameters(accel=Spread(2.0, 0.5))


@pytest.mark.parametrize("traffic", ["traffic_manager", "sumo"])
def test_the_run_check_reads_the_bool_fields_before_anything_starts(
    traffic: str,
) -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    run.check_run_config(
        _shipped(
            [
                f"traffic={traffic}",
                "traffic.vehicles.lane_changes=no",
                "traffic.vehicles.follow_visibility=OFF",
            ]
        )
    )
    with pytest.raises(
        run.RunConfigError, match=r"traffic\.vehicles\.lane_changes must be true"
    ):
        run.check_run_config(
            _shipped([f"traffic={traffic}", "traffic.vehicles.lane_changes=maybe"])
        )
    with pytest.raises(
        run.RunConfigError, match=r"traffic\.vehicles\.min_gap_m.mean must be a number"
    ):
        run.check_run_config(
            _shipped([f"traffic={traffic}", "traffic.vehicles.min_gap_m.mean=true"])
        )


# ---------------------------------------------------------------------------
# Their stream of the run's seed (#2798)
# ---------------------------------------------------------------------------


def _first_speed_factor(seed: int) -> float:
    """The speed factor the TrafficManager draws for a run's first vehicle,
    from a speed factor of mean 1 and std 0.1."""
    client = _Client()
    backend = TrafficManagerBackend(
        client=client, vehicles=VehicleParameters(speed_factor=Spread(1.0, 0.1))
    )
    backend.prepare(TrafficContext(client=client, random_seed=seed))
    backend.start(_World([_Actor(1)]))
    ((_, difference),) = client.tm.called("vehicle_percentage_speed_difference")
    return 1.0 - float(difference) / 100.0


def test_the_vehicles_parameters_draw_from_a_stream_of_their_own() -> None:
    """Not Random(seed), which a traffic source following the run's seed drew
    where its vehicles spawn from (#2798)."""
    import random

    from autoware_carla_scenario.seed import TRAFFIC_PARAMETERS_STREAM, derived_seed
    from autoware_carla_scenario.traffic.parameters import VEHICLE_BOUNDS

    spread = Spread(1.0, 0.1)
    for seed in (0, 7, 2**31 - 1):
        expected = spread.draw(
            random.Random(derived_seed(seed, TRAFFIC_PARAMETERS_STREAM)),
            VEHICLE_BOUNDS["speed_factor"],
        )
        old = spread.draw(random.Random(seed), VEHICLE_BOUNDS["speed_factor"])
        assert _first_speed_factor(seed) == pytest.approx(expected, abs=1e-9)
        assert _first_speed_factor(seed) != pytest.approx(old, abs=1e-9)
    # Consecutive runs are no shifted copies: run s's draws are not run s+1's.
    assert len({round(_first_speed_factor(s), 9) for s in range(20)}) == 20


def test_where_a_vehicle_spawns_says_nothing_of_how_it_drives() -> None:
    """The issue's correlation (#2798): over many run seeds, the vehicles a
    background source places on the first quarter of a 49-lanelet region
    drew a speed factor above 1 every time, both streams being Random(seed).
    Independent streams draw above 1 about half the time."""
    from autoware_carla_scenario import TrafficSourceAction

    constraints = [
        {"type": "lanelet_length", "rule": "greater_than_or_equal", "value": 20.0}
    ]
    lanelets = list(range(49))
    first_quarter = []
    for seed in range(800):
        source = TrafficSourceAction(constraints, seed=seed, label="background_initial")
        if source._rng.choice(lanelets) < 12:  # noqa: SLF001
            first_quarter.append(_first_speed_factor(seed) > 1.0)
    assert len(first_quarter) > 120
    assert abs(sum(first_quarter) / len(first_quarter) - 0.5) < 0.15


def test_a_huge_finite_std_never_draws_an_infinity() -> None:
    # #3289: a std near the float maximum overflowed gauss() to inf, which
    # an unbounded parameter's bounds let through.
    spread = Spread(mean=2.0, std=1e308)
    rng = random.Random(0)
    draws = [spread.draw(rng, (0.0, math.inf)) for _ in range(200)]
    assert all(math.isfinite(value) for value in draws)


@pytest.mark.parametrize("value", [1e306, 1e308])
def test_a_sumo_warm_up_too_long_to_count_in_ticks_is_refused(value: float) -> None:
    """A finite warmup_s whose tick count overflows a float is refused as the
    config is read, not with an OverflowError from round() when the warm-up
    starts (#3005)."""
    from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

    with pytest.raises(
        ValueError, match=r"^traffic\.options\.warmup_s must be a finite number"
    ):
        SumoBackendConfig.from_mapping({"warmup_s": value})
    assert SumoBackendConfig.from_mapping({"warmup_s": 1e300}).warmup_s == 1e300
