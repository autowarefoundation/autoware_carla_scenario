"""Tests for the SUMO traffic backend (``traffic=sumo``).

The first half needs neither SUMO nor CARLA.  The second runs the backend on a
real SUMO (libsumo, in-process) over a crossroads roadgen generates, with the
CARLA side faked: SUMO is the thing under test, not the simulator.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import importlib.util
import logging
import itertools
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from types import SimpleNamespace

import pytest

from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.traffic import (
    DrivenEntity,
    LaneChangeDirection,
    SimulationFidelity,
    TrafficContext,
    TurnDirection,
    available_backends,
    build_backend,
)
from autoware_carla_scenario.traffic.fidelity import MesoscopicConfig
from autoware_carla_scenario.traffic.sumo.config import (
    DEFAULT_BICYCLE_BLUEPRINTS,
    AmbientTrafficConfig,
    BicycleConfig,
    PedestrianConfig,
    SumoBackendConfig,
)
from autoware_carla_scenario.traffic.sumo.geometry import (
    Pose2D,
    box_centre_to_origin,
    carla_to_sumo,
    carla_xy_to_sumo,
    origin_to_box_centre,
    sumo_to_carla,
    sumo_xy_to_carla,
)
from autoware_carla_scenario.traffic.sumo.network import sanitize_opendrive

_HAS_SUMO = all(
    importlib.util.find_spec(m) is not None for m in ("libsumo", "sumolib", "roadgen")
)
needs_sumo = pytest.mark.skipif(
    not _HAS_SUMO, reason="the `sumo` extra is not installed"
)


# ---------------------------------------------------------------------------
# Without SUMO
# ---------------------------------------------------------------------------


def test_sumo_is_a_built_in_backend_that_builds_without_sumo_loaded() -> None:
    assert "sumo" in available_backends()
    backend = build_backend(
        "sumo", {"ambient": {"enabled": False}, "traffic_light_authority": "none"}
    )
    assert backend.name == "sumo"
    assert backend.describe()["traffic_light_authority"] == "none"
    assert backend.describe()["scenario_vehicles"] == "traffic_manager"
    assert backend.describe()["scenario_pedestrians"] == "traffic_manager"
    assert backend.describe()["vehicle_control"] == "physics"


_SUMO_SWITCHES = (
    (("publish_walkers",), True),
    (("pedestrian_crossings",), True),
    (("cycle_on_sidewalks",), False),
    (("use_libsumo",), True),
    (("fcd_output",), False),
    (("ambient", "enabled"), False),
    (("ambient", "use_safe_weights"), True),
    (("pedestrians", "enabled"), False),
    (("bicycles", "enabled"), False),
)


def _nested(path: tuple[str, ...], value: Any) -> dict[str, Any]:
    """The options mapping that sets *path* to *value*."""
    mapping: dict[str, Any] = {path[-1]: value}
    for key in reversed(path[:-1]):
        mapping = {key: mapping}
    return mapping


def _read(config: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        config = getattr(config, key)
    return config


@pytest.mark.parametrize(("path", "default"), _SUMO_SWITCHES)
def test_a_sumo_switch_is_read_strictly_by_its_key(
    path: tuple[str, ...], default: bool
) -> None:
    # Read by truthiness, "false" (a quoted override, an ${oc.env:...}) was
    # true and a typo true as well (#1757).
    assert _read(SumoBackendConfig(), path) is default
    assert _read(SumoBackendConfig.from_mapping({}), path) is default
    for value, expected in (
        ("false", False),
        (" OFF ", False),
        ("0", False),
        (0, False),
        ("true", True),
        ("yes", True),
        ("1", True),
        (1, True),
        (False, False),
    ):
        config = SumoBackendConfig.from_mapping(_nested(path, value))
        assert _read(config, path) is expected
    key = "traffic.options." + ".".join(path)
    for bad in ("maybe", 2, 0.5, ["true"]):
        with pytest.raises(
            ValueError, match=rf"^{re.escape(key)} must be true or false, got "
        ):
            SumoBackendConfig.from_mapping(_nested(path, bad))
    # Null is the default in a mapping (#2174); the constructor refuses it.
    config = SumoBackendConfig.from_mapping(_nested(path, None))
    assert _read(config, path) is default
    with pytest.raises(
        ValueError, match=rf"^{re.escape(key)} must be true or false, got None"
    ):
        _constructed(path, None)


def _constructed(path: tuple[str, ...], value: Any) -> Any:
    """The config of *path*'s own class, built directly with *value*."""
    if len(path) == 1:
        return SumoBackendConfig(**{path[0]: value})
    return _SECTIONS[path[0]](**{path[1]: value})


def test_a_nested_sumo_config_reads_its_switch_when_built_directly() -> None:
    assert AmbientTrafficConfig(enabled="no").enabled is False  # type: ignore[arg-type]
    assert PedestrianConfig(enabled="1").enabled is True  # type: ignore[arg-type]
    assert BicycleConfig(enabled=0).enabled is False  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match=r"^traffic\.options\.bicycles\.enabled must be true or false"
    ):
        BicycleConfig(enabled="maybe")  # type: ignore[arg-type]


def test_the_config_refuses_unknown_keys_and_light_modes() -> None:
    with pytest.raises(ValueError, match="Unknown SumoBackendConfig"):
        SumoBackendConfig.from_mapping({"warmup": 1})
    with pytest.raises(ValueError, match="Unknown AmbientTrafficConfig"):
        SumoBackendConfig.from_mapping({"ambient": {"vehicles_per_hr": 1}})
    with pytest.raises(ValueError, match="traffic_light_authority"):
        SumoBackendConfig.from_mapping({"traffic_light_authority": "both"})
    with pytest.raises(ValueError, match="scenario_vehicles"):
        SumoBackendConfig.from_mapping({"scenario_vehicles": "autoware"})
    with pytest.raises(ValueError, match="scenario_pedestrians"):
        SumoBackendConfig.from_mapping({"scenario_pedestrians": "carla"})
    config = SumoBackendConfig.from_mapping(
        {"sumo_args": ["--verbose", 1], "tm_port": None, "ambient": {"period_s": 2}}
    )
    assert config.sumo_args == ["--verbose", "1"]
    assert config.tm_port == SumoBackendConfig().tm_port
    assert config.ambient.period() == 2.0
    assert SumoBackendConfig().ambient.period() == pytest.approx(4.0)


def test_sumo_adds_nobody_the_run_did_not_ask_for_by_default() -> None:
    config = SumoBackendConfig()
    assert not config.ambient.enabled
    assert not config.pedestrians.enabled
    assert config.scenario_vehicles == "traffic_manager"
    assert config.scenario_pedestrians == "traffic_manager"


def test_curve_speeds_are_on_by_default_and_must_be_positive() -> None:
    assert SumoBackendConfig().curve_lateral_acceleration == pytest.approx(3.0)
    assert (
        SumoBackendConfig.from_mapping(
            {"curve_lateral_acceleration": None}
        ).curve_lateral_acceleration
        is None
    )
    for bad in (0.0, -2.0):
        with pytest.raises(ValueError, match="curve_lateral_acceleration"):
            SumoBackendConfig.from_mapping({"curve_lateral_acceleration": bad})


def test_the_lane_change_options_are_checked() -> None:
    config = SumoBackendConfig()
    # The sublane model by default: no lane change in one step.
    assert config.lateral_resolution_m == pytest.approx(0.4)
    assert config.lane_change_duration_s is None
    assert config.step_length_s is None
    for name in ("lane_change_duration_s", "lateral_resolution_m", "step_length_s"):
        with pytest.raises(ValueError, match=name):
            SumoBackendConfig.from_mapping({name: 0.0})
    # SUMO takes one or the other.
    with pytest.raises(ValueError, match="lateral_resolution_m: null"):
        SumoBackendConfig.from_mapping({"lane_change_duration_s": 2.0})
    lane_based = SumoBackendConfig.from_mapping(
        {"lane_change_duration_s": 2.0, "lateral_resolution_m": None}
    )
    assert lane_based.lane_change_duration_s == pytest.approx(2.0)


def test_a_sumo_step_divides_the_carla_tick() -> None:
    from autoware_carla_scenario.traffic.sumo.signal_states import sumo_step

    assert sumo_step(0.05, None) == (0.05, 1)
    step, count = sumo_step(0.05, 0.01)
    assert count == 5
    assert step == pytest.approx(0.01)
    assert sumo_step(0.1, 0.1) == (0.1, 1)
    assert sumo_step(0.05, 0.001) == (0.001, 50)
    # 0.0125 divides the tick, but SUMO's clock would round it to 0.013.
    for bad in (0.03, 0.1, 0.0125, 1e-10):
        with pytest.raises(ValueError, match="step_length_s"):
            sumo_step(0.05, bad)


def test_a_tick_sumo_steps_by_must_be_whole_milliseconds() -> None:
    """With no step_length_s the tick is SUMO's step, held to the same rule
    as an explicit one: 1/30 s would be rounded to 0.033 s (#1988)."""
    from autoware_carla_scenario.traffic.sumo.signal_states import sumo_step

    assert sumo_step(0.05, None) == (0.05, 1)
    assert sumo_step(0.02, None) == (0.02, 1)
    for bad in (1 / 30, 1 / 60, 0.0125, 1e-10):
        with pytest.raises(
            ValueError,
            match="fixed_delta_seconds.*traffic=sumo|traffic=sumo.*fixed_delta_seconds",
        ):
            sumo_step(bad, None)


def test_sumo_step_is_checked_against_the_configured_world_tick() -> None:
    from autoware_carla_scenario.traffic.sumo.signal_states import sumo_step

    config = SumoBackendConfig.from_mapping({"step_length_s": 0.02})
    assert sumo_step(0.02, config.step_length_s) == (0.02, 1)
    assert sumo_step(0.04, config.step_length_s) == (0.02, 2)
    with pytest.raises(ValueError, match="step_length_s.*whole milliseconds"):
        sumo_step(0.05, config.step_length_s)


def test_prepare_refuses_a_tick_that_is_not_whole_milliseconds(
    tmp_path: Path,
) -> None:
    """Before SUMO is looked for or anything is built."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    with pytest.raises(ValueError, match="fixed_delta_seconds"):
        backend.prepare(TrafficContext(fixed_delta_seconds=1 / 30, output_dir=tmp_path))
    assert backend._traci is None


# #3366: SUMO reads every file option as a comma-separated list.
_COMMA_REFUSED = "SUMO reads its file options as comma-separated lists"


def _comma_dir(tmp_path: Path) -> Path:
    """An existing directory whose path holds a comma, as a user's might."""
    directory = tmp_path / "Doe, Jane"
    directory.mkdir()
    return directory


@pytest.mark.parametrize("key", ["net_path", "route_path"])
def test_a_sumo_file_with_a_comma_is_refused_by_the_config(
    key: str, tmp_path: Path
) -> None:
    """An existing file SUMO can never open: refused before CARLA starts, not
    by SUMO splitting it at the comma once the world is loaded (#3366)."""
    path = _comma_dir(tmp_path) / "file.xml"
    path.touch()
    with pytest.raises(ValueError) as refused:
        SumoBackendConfig.from_mapping({key: str(path)})
    assert str(refused.value) == (
        f"traffic.options.{key} must not contain a comma (got {str(path)!r}): "
        "SUMO reads its file options as comma-separated lists, so it would "
        "split the path at the comma and open neither part"
    )
    # The comma first: a missing path with one is refused for it, too.
    with pytest.raises(ValueError, match=_COMMA_REFUSED):
        SumoBackendConfig.from_mapping({key: str(path.with_name("missing.xml"))})
    plain = tmp_path / "file.xml"
    plain.touch()
    assert getattr(SumoBackendConfig.from_mapping({key: str(plain)}), key) == str(plain)


def test_a_cache_dir_with_a_comma_is_refused_when_a_network_is_converted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """netconvert writes the converted network into the cache: refused when
    the config is read, the option and its default alike (#3366), but not
    when net_path names the network and the cache is never used."""
    cache = _comma_dir(tmp_path)
    with pytest.raises(ValueError, match=r"traffic\.options\.cache_dir.*comma"):
        SumoBackendConfig.from_mapping({"cache_dir": str(cache)})
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    with pytest.raises(ValueError, match=_COMMA_REFUSED):
        SumoBackendConfig()
    net = tmp_path / "map.net.xml"
    net.touch()
    assert SumoBackendConfig(net_path=str(net)).net_path == str(net)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert SumoBackendConfig().resolved_cache_dir().parent.parent == tmp_path


def test_an_output_dir_with_a_comma_is_refused_before_sumo_starts(
    tmp_path: Path,
) -> None:
    """check_output_dir() is the queue's check before CARLA starts; prepare()
    refuses the run's own directory -- a stem with a comma among them --
    before SUMO is looked for or anything is built (#3366)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    out = _comma_dir(tmp_path)
    with pytest.raises(ValueError, match=r"the run's output directory.*comma"):
        backend.check_output_dir(out)
    backend.check_output_dir(tmp_path)
    for context, named in (
        (TrafficContext(output_dir=out), "the run's output directory"),
        (
            TrafficContext(output_dir=tmp_path, file_stem="Doe, Jane"),
            "the run's file stem must not contain a comma (got 'Doe, Jane')",
        ),
    ):
        with pytest.raises(ValueError, match=re.escape(named) + ".*" + _COMMA_REFUSED):
            backend.prepare(context)
        assert backend._traci is None


def test_sumo_splits_even_a_single_file_option_at_a_comma(tmp_path: Path) -> None:
    """The behaviour the refusals guard against, with the real SUMO: a route
    file and a log under a directory with a comma, quoting or not, are opened
    as two paths (#3366).  If a SUMO ever stops splitting, the refusals can
    go."""
    sumo = pytest.importorskip("sumo")
    binary = Path(sumo.SUMO_HOME) / "bin" / "sumo"
    directory = _comma_dir(tmp_path)
    net = tmp_path / "grid.net.xml"
    made = subprocess.run(
        [
            str(binary.with_name("netgenerate")),
            "--grid",
            "--grid.number=2",
            "-o",
            str(net),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert made.returncode == 0, made.stderr
    route = directory / "demand.rou.xml"
    route.write_text("<routes/>", encoding="utf-8")
    for args in (
        ["-r", str(route)],
        ["-r", f'"{route}"'],
        ["--log", str(directory / "sumo.log")],
    ):
        ran = subprocess.run(
            [str(binary), "-n", str(net), "--end", "1", *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert ran.returncode != 0, args
    plain = tmp_path / "demand.rou.xml"
    plain.write_text("<routes/>", encoding="utf-8")
    ran = subprocess.run(
        [
            str(binary),
            "-n",
            str(net),
            "--end",
            "1",
            "-r",
            str(plain),
            "--log",
            str(tmp_path / "sumo.log"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr


@pytest.mark.parametrize(
    ("net", "prefix"),
    [
        ("network.net.xml", "network.safe"),
        ("town.net.xml", "town.safe"),
        ("plain.xml", "plain.safe"),
    ],
)
def test_a_net_path_finds_the_safe_weights_roadgen_wrote_beside_it(
    net: str, prefix: str
) -> None:
    """roadgen writes `network.safe.src.xml` and friends beside
    `network.net.xml`, not `network.net.safe.*` (#1988)."""
    from autoware_carla_scenario.traffic.sumo.backend import _safe_weights_prefix

    assert _safe_weights_prefix(Path("/cache/abc") / net) == Path("/cache/abc") / prefix


def test_the_safe_weights_prefix_is_the_one_build_network_uses() -> None:
    import inspect

    from autoware_carla_scenario.traffic.sumo import network
    from autoware_carla_scenario.traffic.sumo.backend import _safe_weights_prefix

    source = inspect.getsource(network.build_network)
    assert 'SumoNetwork(target / "network.net.xml", target / "network.safe")' in source
    target = Path("/cache/abc")
    assert _safe_weights_prefix(target / "network.net.xml") == target / "network.safe"


class _HeldVehicles:
    """The vehicle domain of TraCI, as far as the visibility and the queue
    model use it: one vehicle, "v", 20 m/s at most of its own."""

    def __init__(self) -> None:
        self.max_speed = {"v": 20.0}
        self.present = {"v"}

    def getIDList(self) -> list[str]:
        return sorted(self.present)

    def getTeleportingIDList(self) -> list[str]:
        return []

    def getMaxSpeed(self, sumo_id: str) -> float:
        return self.max_speed[sumo_id]

    def setMaxSpeed(self, sumo_id: str, speed: float) -> None:
        self.max_speed[sumo_id] = speed

    def getDecel(self, sumo_id: str) -> float:
        return 4.5

    def getTau(self, sumo_id: str) -> float:
        return 1.0

    def getRoadID(self, sumo_id: str) -> str:
        return "e1"

    def getRoute(self, sumo_id: str) -> list[str]:
        return ["e1", "e2"]

    def getRouteIndex(self, sumo_id: str) -> int:
        return 0

    def getLanePosition(self, sumo_id: str) -> float:
        return 10.0

    def getLength(self, sumo_id: str) -> float:
        return 4.5

    def getWidth(self, sumo_id: str) -> float:
        return 1.8

    def getTypeID(self, sumo_id: str) -> str:
        return "DEFAULT_VEHTYPE"

    def remove(self, sumo_id: str) -> None:
        self.present.discard(sumo_id)

    def add(self, sumo_id: str, route_id: str, **kwargs: Any) -> None:
        self.present.add(sumo_id)

    def setLength(self, sumo_id: str, length: float) -> None:
        pass

    def setWidth(self, sumo_id: str, width: float) -> None:
        pass


class _QueueModel:
    """The queue model, as far as moving a vehicle in and out of it and the
    visibility use it."""

    def __init__(self) -> None:
        self.max_speed: dict[str, float] = {}

    def __contains__(self, sumo_id: str) -> bool:
        return sumo_id in self.max_speed

    def has_link(self, edge: str) -> bool:
        return True

    def add(self, sumo_id: str, route: list[str], **kwargs: Any) -> None:
        self.max_speed[sumo_id] = kwargs["max_speed"]

    def set_max_speed(self, sumo_id: str, speed: float, now: float) -> None:
        self.max_speed[sumo_id] = speed

    def vehicle(self, sumo_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            remaining_route=["e1", "e2"],
            type_id="DEFAULT_VEHTYPE",
            max_speed=self.max_speed[sumo_id],
            length=4.5,
            speed_cap=None,
        )

    def position(self, sumo_id: str, now: float) -> tuple[str, float]:
        return "e1", 10.0

    def speed(self, sumo_id: str, now: float) -> float:
        return 10.0

    def link(self, link_id: str) -> SimpleNamespace:
        return SimpleNamespace(length=100.0)

    def remove(self, sumo_id: str) -> None:
        del self.max_speed[sumo_id]


@pytest.mark.parametrize(
    ("warmup_s", "tick_s", "ticks"),
    [(0.3, 0.05, 6), (2.3, 0.05, 46), (0.7, 0.1, 7), (30.0, 0.05, 600)],
)
def test_the_warm_up_runs_as_many_ticks_as_warmup_s_says(
    warmup_s: float, tick_s: float, ticks: int
) -> None:
    """``warmup_s`` over the tick is a whole number of ticks that floating
    point puts just under it (0.3 / 0.05 is 5.999...): truncated, the warm-up
    ran a tick short of what it was set to."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(
        SumoBackendConfig(warmup_s=warmup_s, traffic_light_authority="none")
    )
    backend._context = TrafficContext(fixed_delta_seconds=tick_s)
    backend._traci = SimpleNamespace()
    steps: list[int] = []
    backend._push_external = lambda: None  # type: ignore[method-assign]
    backend._push_walkers = lambda world: None  # type: ignore[method-assign]
    backend._step_sumo = lambda world: steps.append(1)  # type: ignore[method-assign]
    backend._sync_ambient = lambda world: None  # type: ignore[method-assign]
    backend._sync_persons = lambda world: None  # type: ignore[method-assign]
    backend._warm_up(SimpleNamespace())
    assert len(steps) == ticks


def _fogged_backend() -> tuple[Any, _HeldVehicles, _QueueModel, SimpleNamespace]:
    """A SUMO backend over the fakes, and a world whose visibility is set."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    vehicles = _HeldVehicles()
    backend._traci = SimpleNamespace(
        vehicle=vehicles,
        route=SimpleNamespace(add=lambda route_id, edges: None),
        simulation=SimpleNamespace(
            getArrivedIDList=lambda: [], getDepartedIDList=lambda: []
        ),
    )
    meso = _QueueModel()
    backend._meso = meso  # type: ignore[assignment]
    return backend, vehicles, meso, SimpleNamespace(id=1988)


def test_a_vehicle_held_to_the_fog_keeps_the_cap_in_the_queue_model() -> None:
    """The queue model drives it at the speed the fog holds it to, follows
    the fog as it thickens, and gives it its own speed back when the fog
    clears: the cap neither lapses nor outlasts the fog (#1988)."""
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    backend, vehicles, meso, world = _fogged_backend()
    try:
        set_world_visibility(world.id, 50.0)
        backend._follow_visibility(world)
        capped = vehicles.max_speed["v"]
        assert capped < 20.0
        assert backend._to_mesoscopic("v", 0.0)
        assert meso.max_speed["v"] == pytest.approx(capped)
        assert "v" not in backend._max_speeds
        # Thicker: held lower.
        set_world_visibility(world.id, 20.0)
        backend._follow_visibility(world)
        assert meso.max_speed["v"] < capped
        # Clear: its own, in the queue model already.
        forget_visibility()
        backend._follow_visibility(world)
        assert meso.max_speed["v"] == pytest.approx(20.0)
        assert backend._meso_held == {}
        # And back in SUMO, its own too.
        assert backend._to_microscopic(None, "v", 1.0)
        assert vehicles.max_speed["v"] == pytest.approx(20.0)
    finally:
        forget_visibility()


def test_a_vehicle_back_from_the_queue_model_in_fog_gets_its_own_speed() -> None:
    """Returned while the fog lasts, it is given its own maximum speed, which
    the fog holds anew as it departs -- not the cap, which nothing would lift
    (#1988)."""
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    backend, vehicles, meso, world = _fogged_backend()
    try:
        set_world_visibility(world.id, 50.0)
        backend._follow_visibility(world)
        capped = vehicles.max_speed["v"]
        assert backend._to_mesoscopic("v", 0.0)
        assert meso.max_speed["v"] == pytest.approx(capped)
        assert backend._to_microscopic(None, "v", 1.0)
        assert vehicles.max_speed["v"] == pytest.approx(20.0)
        assert backend._meso_held == {}
        # Departing, the fog holds it again; when it clears, its own is back.
        backend._hold_to_sight("v", 50.0)
        assert vehicles.max_speed["v"] == pytest.approx(capped)
        forget_visibility()
        backend._follow_visibility(world)
        assert vehicles.max_speed["v"] == pytest.approx(20.0)
    finally:
        forget_visibility()


def test_a_vehicle_not_held_takes_its_speed_into_the_queue_model() -> None:
    backend, vehicles, meso, _world = _fogged_backend()
    vehicles.max_speed["v"] = 12.0
    assert backend._to_mesoscopic("v", 0.0)
    assert meso.max_speed["v"] == pytest.approx(12.0)
    assert backend._meso_held == {}


class _DrawnVehicles(_HeldVehicles):
    """:class:`_HeldVehicles` for any vehicle, keeping what each was given."""

    def __init__(self) -> None:
        super().__init__()
        self.present = set()
        self.given: dict[str, dict[str, float]] = {}

    def getMaxSpeed(self, sumo_id: str) -> float:
        return self.max_speed.get(sumo_id, 20.0)

    def _give(self, sumo_id: str, name: str, value: float) -> None:
        self.given.setdefault(sumo_id, {})[name] = value

    def setSpeedFactor(self, sumo_id: str, value: float) -> None:
        self._give(sumo_id, "speed_factor", value)

    def setMinGap(self, sumo_id: str, value: float) -> None:
        self._give(sumo_id, "min_gap_m", value)

    def setAccel(self, sumo_id: str, value: float) -> None:
        self._give(sumo_id, "accel", value)

    def setParameter(self, sumo_id: str, key: str, value: str) -> None:
        pass

    def setLaneChangeMode(self, sumo_id: str, mode: int) -> None:
        self._give(sumo_id, "lane_change_mode", mode)

    def setSpeedMode(self, sumo_id: str, mode: int) -> None:
        pass

    def setColor(self, sumo_id: str, color: Any) -> None:
        pass


class _LeavingQueueModel(_QueueModel):
    """:class:`_QueueModel` that answers what it took out, as SUMO's does."""

    def remove(self, sumo_id: str) -> Any:
        return self.max_speed.pop(sumo_id, None)

    def close(self) -> None:
        pass


def _drawing_backend(
    **fields: Any,
) -> tuple[Any, _DrawnVehicles, _QueueModel, list[str]]:
    """A running SUMO backend over the fakes that draws *fields* from the
    run's parameter stream as :meth:`prepare` seeds it (seed 7); the list is
    what departs in the next step."""
    import random

    from autoware_carla_scenario.seed import SUMO_PARAMETERS_STREAM, derived_seed
    from autoware_carla_scenario.traffic.parameters import VehicleParameters
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    vehicles = _DrawnVehicles()
    departing: list[str] = []
    backend._traci = SimpleNamespace(
        vehicle=vehicles,
        route=SimpleNamespace(add=lambda route_id, edges: None),
        simulation=SimpleNamespace(
            getArrivedIDList=lambda: [], getDepartedIDList=lambda: list(departing)
        ),
    )
    meso = _LeavingQueueModel()
    backend._meso = meso  # type: ignore[assignment]
    backend._running = True
    backend._draws = random.Random(derived_seed(7, SUMO_PARAMETERS_STREAM))
    backend.set_vehicle_parameters(VehicleParameters(**fields))
    return backend, vehicles, meso, departing


def _depart(
    backend: Any, vehicles: _DrawnVehicles, departing: list[str], *ids: str
) -> None:
    """Have *ids* depart in a SUMO step, as :meth:`_step_sumo` handles one."""
    departing[:] = ids
    vehicles.present.update(ids)
    backend._departed = None
    backend._forget_arrived()
    backend._apply_parameters()
    departing.clear()


def _gap_and_factor(vehicles: _DrawnVehicles, sumo_id: str) -> tuple[float, float]:
    given = vehicles.given[sumo_id]
    return round(given["min_gap_m"], 3), round(given["speed_factor"], 3)


@pytest.mark.parametrize("round_trip", [False, True])
def test_a_vehicle_keeps_its_draws_across_a_mesoscopic_round_trip(
    round_trip: bool,
) -> None:
    """Back from the queue model, a vehicle is re-added, so it departs
    again: it is given the draws it had, drawing nothing new, and the vehicle
    after it draws what it would have had it never left (#3444)."""
    from autoware_carla_scenario.traffic.parameters import Spread

    backend, vehicles, _meso, departing = _drawing_backend(
        speed_factor=Spread(1.0, 0.1), min_gap_m=Spread(2.5, 1.0)
    )
    _depart(backend, vehicles, departing, "bg1")
    assert _gap_and_factor(vehicles, "bg1") == (0.649, 1.051)
    if round_trip:
        assert backend._to_mesoscopic("bg1", 0.0)
        vehicles.given.pop("bg1")
        assert backend._to_microscopic(None, "bg1", 1.0)
        _depart(backend, vehicles, departing, "bg1")
        assert _gap_and_factor(vehicles, "bg1") == (0.649, 1.051)
        assert backend._meso_draws == {}
    _depart(backend, vehicles, departing, "bg2")
    assert _gap_and_factor(vehicles, "bg1") == (0.649, 1.051)
    assert _gap_and_factor(vehicles, "bg2") == (0.924, 0.922)


@pytest.mark.parametrize("held", [None, "bg2"])
def test_a_run_wide_override_draws_for_a_vehicle_in_the_queue_model_in_its_turn(
    held: str | None,
) -> None:
    """A run-wide override given while a vehicle is in the queue model draws
    for it too, in its turn among SUMO's: it comes back with the new draw,
    and the vehicles after it draw what they would have had it never left
    (#3444).  ``None`` is the baseline the held case must match."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, vehicles, _meso, departing = _drawing_backend(
        speed_factor=Spread(1.0, 0.1), min_gap_m=Spread(2.5, 1.0)
    )
    _depart(backend, vehicles, departing, "bg1", "bg2", "bg3")
    if held is not None:
        assert backend._to_mesoscopic(held, 0.0)
    backend.override_vehicle_parameters(None, VehicleParameters(accel=Spread(2.6, 0.5)))
    if held is not None:
        assert backend._to_microscopic(None, held, 1.0)
        _depart(backend, vehicles, departing, held)
    given = {
        i: {k: round(v, 3) for k, v in vehicles.given[i].items()}
        for i in vehicles.given
    }
    assert given == {
        "bg1": {"speed_factor": 1.051, "min_gap_m": 0.649, "accel": 1.503},
        "bg2": {"speed_factor": 0.922, "min_gap_m": 0.924, "accel": 2.62},
        "bg3": {"speed_factor": 1.093, "min_gap_m": 2.746, "accel": 2.561},
    }


def _round(vehicles: _DrawnVehicles) -> dict[str, dict[str, float]]:
    return {
        sumo_id: {name: round(value, 3) for name, value in given.items()}
        for sumo_id, given in vehicles.given.items()
    }


@pytest.mark.parametrize("round_trip", [False, True])
def test_an_entitys_own_draws_are_kept_not_redrawn_across_a_round_trip(
    round_trip: bool,
) -> None:
    """Its own overrides' draws come back with it like the run's, drawing
    nothing new: drawn again on every return, they took the next vehicle's
    draw from the run's stream (#3444, #2592).  ``False`` is the baseline."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, vehicles, _meso, departing = _drawing_backend(
        speed_factor=Spread(1.0, 0.1)
    )
    _depart(backend, vehicles, departing, "e1")
    own = VehicleParameters(min_gap_m=Spread(2.5, 1.0))
    backend._keep_own_overrides("e1", own)
    backend._draw_vehicle("e1", own)
    if round_trip:
        assert backend._to_mesoscopic("e1", 0.0)
        vehicles.given.pop("e1")
        assert backend._to_microscopic(None, "e1", 1.0)
        _depart(backend, vehicles, departing, "e1")
    _depart(backend, vehicles, departing, "bg2")
    assert _round(vehicles) == {
        "e1": {"speed_factor": 1.051, "min_gap_m": 0.649},
        "bg2": {"speed_factor": 0.922},
    }


@pytest.mark.parametrize("held", [False, True])
def test_an_entitys_own_override_while_mesoscopic_draws_where_it_would_have(
    held: bool,
) -> None:
    """Given while the queue model holds the entity, its own override is
    drawn at once, as in SUMO, and kept for its return: the vehicles after
    it draw what they would have had it never left (#3444).  ``False`` is
    the baseline."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, vehicles, _meso, departing = _drawing_backend(
        speed_factor=Spread(1.0, 0.1)
    )
    _depart(backend, vehicles, departing, "e1", "bg2")
    entity = SimpleNamespace(actor=None, role_name="npc")
    if held:
        assert backend._to_mesoscopic("e1", 0.0)
        backend._meso_entities["e1"] = entity
    else:
        backend._driven["e1"] = entity
    backend.override_entity_parameters(
        None, VehicleParameters(min_gap_m=Spread(2.5, 1.0)), entity
    )
    _depart(backend, vehicles, departing, "bg3")
    gap = (
        backend._meso_draws["e1"]["min_gap_m"]
        if held
        else vehicles.given["e1"]["min_gap_m"]
    )
    assert round(gap, 3) == 1.723
    assert round(vehicles.given["bg3"]["speed_factor"], 3) == 0.842


def test_a_released_vehicle_back_from_the_queue_model_keeps_its_draws() -> None:
    """Put back and published before it departs (released to CARLA), it
    keeps its draws, sent nothing; a run-wide override meanwhile does not
    draw for it, as for any vehicle CARLA drives (#3444)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, vehicles, _meso, departing = _drawing_backend(
        speed_factor=Spread(1.0, 0.1)
    )
    _depart(backend, vehicles, departing, "bg1")
    first = dict(vehicles.given["bg1"])
    assert backend._to_mesoscopic("bg1", 0.0)
    vehicles.given.pop("bg1")
    assert backend._to_microscopic(None, "bg1", 1.0)
    backend._external["bg1"] = SimpleNamespace(id=1)
    vehicles.present.discard("bg1")  # not departed yet
    backend.override_vehicle_parameters(None, VehicleParameters(accel=Spread(2.6)))
    assert backend._meso_draws["bg1"] == first
    _depart(backend, vehicles, departing, "bg1")
    assert "bg1" not in vehicles.given
    assert backend._vehicle_draws["bg1"] == first


def test_a_published_vehicle_back_from_the_queue_model_is_sent_nothing() -> None:
    """Published before it departs again, CARLA drives it: its kept draws
    are not sent -- ``lane_changes`` would undo the lane-change mode 0
    :meth:`_publish` gave it -- nor is anything new drawn, and it keeps
    them for a later round trip (#3444)."""
    from autoware_carla_scenario.traffic.parameters import Spread

    backend, vehicles, _meso, departing = _drawing_backend(
        lane_changes=False, speed_factor=Spread(1.0, 0.1)
    )
    _depart(backend, vehicles, departing, "e1")
    kept = dict(backend._vehicle_draws["e1"])
    state = backend._draws.getstate()
    assert backend._to_mesoscopic("e1", 0.0)
    assert backend._to_microscopic(None, "e1", 1.0)
    backend._publish("e1", SimpleNamespace(id=1))
    assert vehicles.given["e1"]["lane_change_mode"] == 0
    given = dict(vehicles.given["e1"])
    _depart(backend, vehicles, departing, "e1")
    assert vehicles.given["e1"] == given
    assert backend._draws.getstate() == state
    assert backend._vehicle_draws["e1"] == kept


def test_the_draws_kept_for_a_mesoscopic_vehicle_go_with_it() -> None:
    """One that leaves the run while the queue model holds it, or before it
    departs again, takes the draws kept for it along, as does closing."""
    from autoware_carla_scenario.traffic.parameters import Spread

    backend, vehicles, _meso, departing = _drawing_backend(
        speed_factor=Spread(1.0, 0.1)
    )
    _depart(backend, vehicles, departing, "bg1", "bg2", "bg3")
    backend._background.update({"bg1", "bg2"})
    for sumo_id in ("bg1", "bg2", "bg3"):
        assert backend._to_mesoscopic(sumo_id, 0.0)
    assert set(backend._meso_draws) == {"bg1", "bg2", "bg3"}
    assert backend._vehicle_draws == {}
    backend.remove_background(None, "bg1")  # held in the queue model
    assert backend._to_microscopic(None, "bg2", 1.0)
    backend.remove_background(None, "bg2")  # put back, not departed yet
    assert set(backend._meso_draws) == {"bg3"}
    _depart(backend, vehicles, departing, "bg4")
    assert set(backend._vehicle_draws) == {"bg4"}
    backend._background.add("bg4")
    backend.remove_background(None, "bg4")  # in SUMO
    assert backend._vehicle_draws == {}
    backend.close()
    assert backend._meso_draws == {} and backend._vehicle_draws == {}


class _Roads:
    """MesoRoads, as far as placing a mesoscopic vehicle uses it: every
    place at (110, -5.25), facing east, *z* m up."""

    def __init__(self, z: float, has_elevation: bool) -> None:
        self.z = z
        self.has_elevation = has_elevation

    def pose(self, edge: str, offset: float) -> Pose2D:
        return Pose2D(110.0, -5.25, self.z, 90.0)


class _Map:
    """A CARLA map whose driving lane is everywhere 7.5 m up."""

    def __init__(self) -> None:
        self.asked: list[Any] = []

    def get_waypoint(self, location: Any, **kwargs: Any) -> Any:
        self.asked.append((location, kwargs))
        return SimpleNamespace(
            transform=SimpleNamespace(location=SimpleNamespace(z=7.5))
        )


def _placing_backend(
    monkeypatch: pytest.MonkeyPatch, z: float, has_elevation: bool
) -> tuple[Any, _Map]:
    from autoware_carla_scenario.traffic.sumo import backend as backend_module

    backend, _vehicles, meso, _world = _fogged_backend()
    meso.max_speed["v"] = 20.0
    backend._meso_roads = _Roads(z, has_elevation)  # type: ignore[assignment]
    carla_map = _Map()
    monkeypatch.setattr(backend_module, "run_carla_map", lambda world: carla_map)
    return backend, carla_map


def _as_background(backend: Any) -> None:
    """Make "v", in the queue model, one of *backend*'s background vehicles."""
    backend._background = {"v"}
    backend._running = True
    backend._traci.vehicle.getIDList = lambda: []
    backend._traci.simulation.getPendingVehicles = lambda: []
    backend._traci.simulation.getTime = lambda: 0.0
    backend._background_unstepped = set()
    backend._background_last = {}


def test_a_mesoscopic_vehicle_is_placed_at_its_lanes_height(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scenario vehicle back from the mesoscopic model was spawned at
    z = 0 + lift: up to 13.8 m off the road on the fixture map (#2221)."""
    backend, carla_map = _placing_backend(monkeypatch, -13.8, True)
    pose = backend._meso_carla_pose("v", 0.0, SimpleNamespace(id=1))
    # The box centre, half the length behind the front bumper, on its lane.
    assert (pose.x, pose.y) == pytest.approx((110.0 - 2.25, 5.25))
    assert pose.z == pytest.approx(-13.8)
    assert carla_map.asked == []  # the network's height, not CARLA's
    # Reported with its height too.
    _as_background(backend)
    assert backend.background_vehicles(None)["v"][2] == pytest.approx(-13.8)


def test_on_a_network_without_elevation_the_height_is_carlas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, carla_map = _placing_backend(monkeypatch, 0.0, False)
    pose = backend._meso_carla_pose("v", 0.0, SimpleNamespace(id=1))
    assert pose.z == pytest.approx(7.5)
    ((location, kwargs),) = carla_map.asked
    assert (location.x, location.y) == pytest.approx((110.0 - 2.25, 5.25))
    assert kwargs["project_to_road"] is True
    # Without a world to ask (a report), the network's: no height.
    assert backend._meso_carla_pose("v", 0.0).z == 0.0
    _as_background(backend)
    assert backend.background_vehicles(None)["v"][2] is None


@pytest.mark.parametrize("answer", ["none", "error"])
def test_where_carla_has_no_lane_the_height_stays_the_networks(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """CARLA finding no driving lane, or the map not answering, leaves the
    network's height rather than failing the spawn."""
    backend, carla_map = _placing_backend(monkeypatch, 0.0, False)

    def get_waypoint(location: Any, **kwargs: Any) -> Any:
        if answer == "error":
            raise RuntimeError("the map is gone")
        return None

    monkeypatch.setattr(carla_map, "get_waypoint", get_waypoint)
    assert backend._meso_carla_pose("v", 0.0, SimpleNamespace(id=1)).z == 0.0


@pytest.mark.parametrize(("has_elevation", "z"), [(True, 3.1), (False, 7.5)])
def test_a_scenario_vehicle_back_from_the_mesoscopic_model_spawns_on_its_road(
    monkeypatch: pytest.MonkeyPatch, has_elevation: bool, z: float
) -> None:
    backend, _carla_map = _placing_backend(monkeypatch, 3.1, has_elevation)
    backend._meso_entities["v"] = SimpleNamespace(role_name="npc")
    spawned: list[Pose2D] = []

    def spawn(world: Any, blueprint: str, role_name: str, pose: Pose2D) -> Any:
        spawned.append(pose)
        return None  # no room: it stays mesoscopic

    backend._spawn_actor = spawn
    assert not backend._to_microscopic(SimpleNamespace(id=1), "v", 1.0)
    (pose,) = spawned
    assert pose.z == pytest.approx(z)


def test_a_lateral_acceleration_needs_the_sublane_model() -> None:
    from autoware_carla_scenario.traffic.parameters import (
        TrafficParameterError,
        VehicleParameters,
    )
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    with pytest.raises(
        TrafficParameterError,
        match="max_lateral_accel needs traffic.options.lateral_resolution_m",
    ):
        SumoTrafficBackend(
            SumoBackendConfig(lateral_resolution_m=None),
            vehicles=VehicleParameters(max_lateral_accel=0.5),
        )
    backend = SumoTrafficBackend(vehicles=VehicleParameters(max_lateral_accel=0.5))
    assert backend.vehicle_parameters.max_lateral_accel is not None


@pytest.mark.parametrize(
    ("yaw", "angle"), [(0.0, 90.0), (90.0, 180.0), (-90.0, 0.0), (180.0, 270.0)]
)
def test_carla_yaw_and_sumo_angle_name_the_same_heading(
    yaw: float, angle: float
) -> None:
    sumo = carla_to_sumo(Pose2D(10.0, 20.0, 1.0, yaw), length_m=0.0)
    assert sumo.heading_deg == pytest.approx(angle)
    # CARLA mirrors OpenDRIVE's (and so SUMO's) y axis.
    assert (sumo.x, sumo.y, sumo.z) == pytest.approx((10.0, -20.0, 1.0))


def test_sumo_holds_the_front_bumper_and_carla_the_centre() -> None:
    # Facing +x in both frames: the bumper is half a length ahead.
    sumo = carla_to_sumo(Pose2D(0.0, 0.0, 0.0, 0.0), length_m=4.0)
    assert (sumo.x, sumo.y) == pytest.approx((2.0, 0.0))
    # Facing CARLA +y (SUMO -y, south).
    sumo = carla_to_sumo(Pose2D(0.0, 0.0, 0.0, 90.0), length_m=4.0)
    assert (sumo.x, sumo.y) == pytest.approx((0.0, -2.0), abs=1e-9)


@pytest.mark.parametrize("yaw", [-170.0, -45.0, 0.0, 33.0, 120.0])
def test_the_two_conversions_undo_each_other(yaw: float) -> None:
    pose = Pose2D(-12.5, 40.25, 0.3, yaw)
    back = sumo_to_carla(carla_to_sumo(pose, 4.6, (3.0, -7.0)), 4.6, (3.0, -7.0))
    assert (back.x, back.y, back.z) == pytest.approx((pose.x, pose.y, pose.z))
    assert math.cos(math.radians(back.heading_deg - yaw)) == pytest.approx(1.0)


def test_a_carla_box_centre_is_its_origin_moved_by_the_turned_offset() -> None:
    # Facing CARLA +y: forward is +y, and the right (CARLA's +y of the actor's
    # own frame, left-handed) is -x.
    centre = origin_to_box_centre(Pose2D(10.0, 20.0, 0.5, 90.0), (1.3, 0.2))
    assert (centre.x, centre.y, centre.z) == pytest.approx((9.8, 21.3, 0.5))
    assert centre.heading_deg == 90.0
    # No offset, no move.
    pose = Pose2D(1.0, 2.0, 3.0, 45.0)
    assert origin_to_box_centre(pose, (0.0, 0.0)) == pose


@pytest.mark.parametrize("yaw", [-170.0, -45.0, 0.0, 33.0, 120.0])
def test_a_box_centre_and_its_origin_undo_each_other(yaw: float) -> None:
    pose = Pose2D(-12.5, 40.25, 0.3, yaw)
    back = origin_to_box_centre(box_centre_to_origin(pose, (1.3, -0.4)), (1.3, -0.4))
    assert (back.x, back.y, back.z) == pytest.approx((pose.x, pose.y, pose.z))
    assert math.hypot(
        box_centre_to_origin(pose, (1.3, -0.4)).x - pose.x,
        box_centre_to_origin(pose, (1.3, -0.4)).y - pose.y,
    ) == pytest.approx(math.hypot(1.3, 0.4))


def test_sanitize_fixes_what_roadgen_refuses_in_carla_maps() -> None:
    text = (
        '<road><userData code="x"><vectorRoad/></userData><userData/>'
        '<roadMark sOffset="0" type="curb"/><roadMark color="white" type="solid"/>'
        '<object id="1" type="-1"/><cornerLocal u="0" v="0" z="0"/></road>'
    )
    out = sanitize_opendrive(text)
    assert "userData" not in out
    assert '<roadMark color="standard" sOffset="0"' in out
    assert '<roadMark color="white"' in out
    assert 'type="none"' in out and 'type="-1"' not in out
    assert '<cornerLocal height="0" u="0"' in out


# ---------------------------------------------------------------------------
# With SUMO, and a fake CARLA
# ---------------------------------------------------------------------------


class _Extent:
    def __init__(self, x: float, y: float) -> None:
        self.x, self.y, self.z = x, y, 0.8


class _Box:
    def __init__(self, location: Any = None) -> None:
        self.extent = _Extent(2.3, 1.0)
        if location is not None:
            # Where CARLA centres the box in the actor's own frame; a box
            # without one reads as centred on the origin.
            self.location = SimpleNamespace(x=location[0], y=location[1], z=location[2])


class _FakeActor:
    _next_id = 100

    def __init__(
        self,
        transform: Any,
        role_name: str = "",
        type_id: str = "vehicle.fake",
        box_location: Any = None,
    ) -> None:
        _FakeActor._next_id += 1
        self.id = _FakeActor._next_id
        self.type_id = type_id
        self.attributes = {"role_name": role_name}
        self.bounding_box = _Box(box_location)
        self.transform = transform
        self.constant_velocity: Any = None
        self.autopilot = False
        self.destroyed = False
        self.lights = 0

    def get_light_state(self) -> int:
        return self.lights

    def set_light_state(self, state: int) -> None:
        self.lights = int(state)

    def set_autopilot(self, enabled: bool, port: int) -> None:
        self.autopilot = enabled

    def get_transform(self) -> Any:
        return self.transform

    @property
    def is_alive(self) -> bool:
        return not self.destroyed

    def get_location(self) -> Any:
        return self.transform.location

    def set_transform(self, transform: Any) -> None:
        self.transform = transform

    def get_velocity(self) -> Any:
        import typesafe_carla.carla as carla

        return carla.Vector3D(0.0, 0.0, 0.0)

    def get_angular_velocity(self) -> Any:
        import typesafe_carla.carla as carla

        return carla.Vector3D(0.0, 0.0, 0.0)

    def set_target_velocity(self, velocity: Any) -> None:
        self.target_velocity = velocity

    def get_physics_control(self) -> Any:
        raise RuntimeError("no physics in a fake")  # the backend falls back

    def apply_ackermann_controller_settings(self, settings: Any) -> None:
        self.controller_settings = settings

    def enable_constant_velocity(self, velocity: Any) -> None:
        self.constant_velocity = velocity

    def disable_constant_velocity(self) -> None:
        self.constant_velocity = None

    def apply_control(self, control: Any) -> None:
        self.control = control

    def destroy(self) -> bool:
        self.destroyed = True
        return True


class _Blueprint:
    def __init__(self, blueprint_id: str = "vehicle.fake") -> None:
        self.id = blueprint_id

    def has_attribute(self, name: str) -> bool:
        return name == "role_name"

    def set_attribute(self, name: str, value: str) -> None:
        self.role_name = value


class _Library:
    def __init__(self, missing: Any = ()) -> None:
        self.missing = set(missing)

    def find(self, name: str) -> _Blueprint:
        if name in self.missing:
            raise IndexError(f"blueprint '{name}' not found")
        return _Blueprint(name)


class _Actors(list):  # type: ignore[type-arg]
    def filter(self, pattern: str) -> list[Any]:
        return [a for a in self if fnmatch.fnmatch(a.type_id, pattern)]


class _Stamp:
    def __init__(self, frame: int) -> None:
        self.frame = frame
        self.elapsed_seconds = 100.0 + frame * 0.05


class _Snapshot:
    def __init__(self, frame: int) -> None:
        self.timestamp = _Stamp(frame)


class _FakeWorld:
    def __init__(self, actors: list[_FakeActor]) -> None:
        self.actors = actors
        self.spawned: list[_FakeActor] = []
        self.frame = 0
        self.library_fetches = 0
        self.spawn_attempts = 0
        #: Blueprints the world does not have.
        self.missing: set[str] = set()
        #: The ``bounding_box.location`` every actor spawned here has.
        self.box_location: Any = None
        #: Where each actor was spawned, in spawn order.
        self.spawned_at: list[Any] = []
        #: Blueprint id -> the half length (``extent.x``) its actors' boxes
        #: have, where not a car's 2.3 m.
        self.half_lengths: dict[str, float] = {}

    def get_snapshot(self) -> _Snapshot:
        self.frame += 1
        return _Snapshot(self.frame)

    def get_actors(self) -> _Actors:
        return _Actors(self.actors)

    def get_map(self) -> Any:
        """A map no actor stands on: no road ahead to search for a dead end,
        and no lane to give a height where SUMO's network has none."""
        return SimpleNamespace(get_waypoint=lambda location, **kwargs: None)

    def get_blueprint_library(self) -> _Library:
        self.library_fetches += 1
        return _Library(self.missing)

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> _FakeActor:
        self.spawn_attempts += 1
        actor = _FakeActor(
            transform,
            getattr(blueprint, "role_name", ""),
            blueprint.id,
            box_location=self.box_location,
        )
        if blueprint.id in self.half_lengths:
            actor.bounding_box.extent = _Extent(self.half_lengths[blueprint.id], 1.0)
        self.spawned.append(actor)
        self.spawned_at.append(transform)
        return actor


_CLIENT: dict[str, Any] = {}


class _BatchClient:
    """Keeps every command batch the backend sends."""

    def __init__(self) -> None:
        self.batches: list[list[Any]] = []

    def apply_batch(self, commands: list[Any]) -> None:
        self.batches.append(list(commands))


class _Entity:
    def __init__(self, actor: _FakeActor, role_name: str) -> None:
        self.actor = actor
        self.role_name = role_name


def _crossroads(directory: Path, *, sidewalks: bool, signals: bool = False) -> Path:
    """A four-arm crossroads, two lanes each way, as OpenDRIVE.

    Arm 0 comes from the west, arm 1 from the east, 2 from OpenDRIVE's south
    and 3 from its north; each ends 15 m from the centre.  With *sidewalks*,
    a 2 m footway runs outside each carriageway.  With *signals*, a traffic
    light controls the two lanes of each arm into the junction.
    """
    import roadgen

    road_map = roadgen.Map()

    def lanes() -> list[Any]:
        # Broken lines: SUMO lets a vehicle change across those only.
        driving = [
            roadgen.Lane(
                width=3.5, direction=d, left_marking="broken", right_marking="broken"
            )
            for d in ("backward", "backward", "forward", "forward")
        ]
        if not sidewalks:
            return driving
        return [
            roadgen.Lane(width=2.0, direction="backward", type_="sidewalk"),
            *driving,
            roadgen.Lane(width=2.0, direction="forward", type_="sidewalk"),
        ]

    arms = [
        road_map.add_road(
            start=(x * 120.0, y * 120.0, 0.0),
            end=(x * 15.0, y * 15.0, 0.0),
            lanes=lanes(),
        )
        for x, y in ((-1, 0), (1, 0), (0, -1), (0, 1))
    ]
    junction = road_map.add_junction("x")
    for a, b in itertools.combinations(arms, 2):
        road_map.connect(a, b, junction=junction, ends=("end", "end"))
    if signals:
        first = 3 if sidewalks else 2  # the lanes into the junction
        for arm in arms:
            entering = [arm.lane(first), arm.lane(first + 1)]
            light = road_map.add_traffic_light(entering[0], end="end")
            stop = road_map.add_stop_line(entering[0], end="end")
            road_map.add_traffic_light_rule([light], entering, stop_line=stop)
    path = directory / "crossroads.xodr"
    road_map.export_opendrive(str(path))
    return path


@pytest.fixture(scope="module")
def crossroads(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The crossroads, without footways."""
    if not _HAS_SUMO:
        pytest.skip("the `sumo` extra is not installed")
    return _crossroads(tmp_path_factory.mktemp("sumo"), sidewalks=False)


@pytest.fixture(scope="module")
def left_hand_crossroads(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The crossroads, without footways, driven on the left (``rule="LHT"``):
    roadgen makes it a ``lefthand`` network, whose lanes SUMO numbers from
    the left kerb.  The eastbound lanes of arm 0 are at CARLA y < 0: the
    kerb lane at -5.25, the inner one at -1.75."""
    if not _HAS_SUMO:
        pytest.skip("the `sumo` extra is not installed")
    directory = tmp_path_factory.mktemp("sumo")
    text = _crossroads(directory, sidewalks=False).read_text()
    assert 'rule="RHT"' in text
    path = directory / "left_hand_crossroads.xodr"
    path.write_text(text.replace('rule="RHT"', 'rule="LHT"'))
    return path


@pytest.fixture(scope="module")
def signalled_crossroads(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The crossroads with footways and a traffic light on every arm."""
    if not _HAS_SUMO:
        pytest.skip("the `sumo` extra is not installed")
    return _crossroads(tmp_path_factory.mktemp("sumo"), sidewalks=True, signals=True)


@pytest.fixture(scope="module")
def crossroads_with_sidewalks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The crossroads, with a footway along every carriageway."""
    if not _HAS_SUMO:
        pytest.skip("the `sumo` extra is not installed")
    return _crossroads(tmp_path_factory.mktemp("sumo"), sidewalks=True)


def _carla_transform(x: float, y: float, yaw: float) -> Any:
    import typesafe_carla.carla as carla

    return carla.Transform(carla.Location(x, y, 0.0), carla.Rotation(yaw=yaw))


def _prepared(
    crossroads: Path, tmp_path: Path, **options: Any
) -> tuple[Any, _FakeWorld, _FakeActor, _FakeActor]:
    """A started backend with an NPC it drives and an ego driven elsewhere.

    Both are on arm 0, heading east (CARLA yaw 0) towards the junction: the NPC
    on the outer lane, the ego on the inner one 30 m behind.  CARLA's y is
    OpenDRIVE's mirrored, so the eastbound lanes (OpenDRIVE y < 0) are at
    CARLA y > 0.
    """
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    vehicles = options.pop("vehicles", None)
    box_location = options.pop("box_location", None)
    file_stem = options.pop("file_stem", "")
    npc_at: tuple[float, float] = options.pop("npc_at", (-80.0, 5.25))
    ego_at: tuple[float, float] = options.pop("ego_at", (-110.0, 1.75))
    config = SumoBackendConfig(
        scenario_vehicles=options.pop("scenario_vehicles", "sumo"),
        ambient=AmbientTrafficConfig(
            enabled="period_s" in options, period_s=options.pop("period_s", None)
        ),
        traffic_light_authority="none",
        warmup_s=options.pop("warmup_s", 0.0),
        vehicle_control=options.pop("vehicle_control", "teleport"),
        cache_dir=str(tmp_path / "cache"),
        **options,
    )
    backend = SumoTrafficBackend(config, vehicles=vehicles)
    backend.prepare(
        TrafficContext(
            client=_CLIENT.get("client"),
            xodr_path=crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
            file_stem=file_stem,
        )
    )
    npc = _FakeActor(
        _carla_transform(npc_at[0], npc_at[1], 0.0), "npc", box_location=box_location
    )
    ego = _FakeActor(
        _carla_transform(ego_at[0], ego_at[1], 0.0),
        str(EGO_ROLE_NAME),
        box_location=box_location,
    )
    world = _FakeWorld([npc, ego])
    world.box_location = box_location
    backend.adopt(_Entity(npc, "npc"))
    backend.adopt(_Entity(ego, str(EGO_ROLE_NAME)))
    backend.start(world, skip_actor_ids={ego.id})
    return backend, world, npc, ego


@needs_sumo
def test_sumo_drives_the_npc_and_mirrors_the_ego(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, npc, ego = _prepared(crossroads, tmp_path)
    try:
        assert len(backend._driven) == 1 and len(backend._external) == 1
        for i in range(100):
            backend.tick(world, i * 0.05)
        # Driven east along its lane, with SUMO's speed as its velocity.
        x = npc.transform.location.x
        assert x > -80.0 + 5.0
        assert npc.transform.location.y == pytest.approx(5.25, abs=0.3)
        assert npc.transform.rotation.yaw == pytest.approx(0.0, abs=1.0)
        assert npc.constant_velocity is not None and npc.constant_velocity.x > 1.0
        # The ego, driven elsewhere, is where CARLA has it -- in SUMO too.
        ego_id = next(iter(backend._external))
        sx, sy = backend._traci.vehicle.getPosition(ego_id)
        assert (sx, sy) == pytest.approx((-110.0 + 2.3, -1.75), abs=0.3)
        assert ego.constant_velocity is None
    finally:
        backend.close()
    assert backend.describe()["backend"] == "sumo"


@needs_sumo
def test_a_vehicle_sumo_drives_waits_at_a_dead_end(
    crossroads: Path, tmp_path: Path
) -> None:
    """#2637: SUMO arrived (removed) a vehicle it drove at the end of its road,
    and its CARLA actor kept SUMO's last speed and drove off the map.  It waits
    where its road ends instead, as the mesoscopic model holds one."""
    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id = next(iter(backend._driven))
    vehicle = backend._traci.vehicle
    try:
        # East along arm 0, over the junction, to the end of arm 1 (x = 120):
        # it left SUMO there after some 380 ticks.
        for i in range(700):
            backend.tick(world, i * 0.05)
        assert sumo_id in vehicle.getIDList() and sumo_id in backend._driven
        assert vehicle.getRoadID(sumo_id) == "1.bwd"
        assert vehicle.getSpeed(sumo_id) == pytest.approx(0.0, abs=0.01)
        assert 100.0 < npc.transform.location.x < 120.0
        assert npc.constant_velocity is not None
        assert npc.constant_velocity.x == pytest.approx(0.0, abs=0.01)
    finally:
        backend.close()


@pytest.mark.parametrize(
    ("sumo_args", "expected"),
    [
        ([], ["-a", "own.add.xml", "-r", "own.rou.xml"]),
        (
            ["--additional-files", "a.xml,b.xml", "--verbose"],
            ["-a", "own.add.xml,a.xml,b.xml", "-r", "own.rou.xml", "--verbose"],
        ),
        (
            ["-a", "a.xml", "--additional=b.xml", "--additional", "c.xml"],
            ["-a", "own.add.xml,a.xml,b.xml,c.xml", "-r", "own.rou.xml"],
        ),
        (
            ["--step-length", "0.1", "-r", "x.rou.xml", "--routes=y.rou.xml"],
            [
                "-a",
                "own.add.xml",
                "-r",
                "own.rou.xml,x.rou.xml,y.rou.xml",
                "--step-length",
                "0.1",
            ],
        ),
        (
            ["--route-files", "x.rou.xml", "--additional-files"],
            ["-a", "own.add.xml", "-r", "own.rou.xml,x.rou.xml", "--additional-files"],
        ),
    ],
)
def test_sumo_args_files_join_the_backends_own(
    sumo_args: list[str], expected: list[str]
) -> None:
    """SUMO refuses an option twice: sumo_args' files join the backend's own."""
    from autoware_carla_scenario.traffic.sumo.backend import _merge_file_options

    assert _merge_file_options(sumo_args, ["own.add.xml"], ["own.rou.xml"]) == expected


def test_sumo_args_files_alone_keep_their_option() -> None:
    """Without route files of the backend's own, sumo_args' are passed on alone."""
    from autoware_carla_scenario.traffic.sumo.backend import _merge_file_options

    assert _merge_file_options(["--routes", "x.rou.xml"], ["own.add.xml"], []) == [
        "-a",
        "own.add.xml",
        "-r",
        "x.rou.xml",
    ]


# The command lines traffic.sumo.network built before they moved into the
# checked traffic.sumo.options (#1679), copied verbatim: the argv must not
# change by a byte.


def _old_random_trips_cmd(
    python: str,
    tool: Path,
    net_file: Path,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    prefix: str,
    options: list[str],
) -> list[str]:
    return [
        python,
        str(tool),
        "-n",
        str(net_file),
        "-o",
        str(out.with_suffix(".trips.xml")),
        "-r",
        str(out),
        "-b",
        "0",
        "-e",
        str(end),
        "-p",
        str(period),
        "--seed",
        str(seed),
        "--validate",
        "--prefix",
        prefix,
        *options,
    ]


def _old_trip_options(
    weights_prefix: Path, safe_weights: bool, fringe_factor: float
) -> list[str]:
    if safe_weights:
        weights = ["--weights-prefix", str(weights_prefix)]
    else:
        weights = ["--fringe-factor", f"{fringe_factor:g}"]
    return ["--vehicle-class", "passenger", *weights]


def _old_walk_options(max_distance: float) -> list[str]:
    return ["--pedestrians", "--max-distance", f"{max_distance:g}"]


def _old_ride_options(
    out: Path,
    min_distance: float,
    max_distance: float | None,
    bicycle_type: Path | None,
) -> list[str]:
    options = [
        "--vclass",
        "bicycle",
        "--trip-attributes",
        'type="DEFAULT_BIKETYPE"',
        "--min-distance",
        f"{min_distance:g}",
    ]
    if max_distance is not None:
        options += ["--max-distance", f"{max_distance:g}"]
    if bicycle_type is not None:
        options += [
            "--additional-files",
            str(bicycle_type),
            "--vtype-output",
            str(out.with_suffix(".vtypes.xml")),
        ]
    return options


@pytest.mark.parametrize(
    ("seed", "period", "end", "prefix", "options"),
    [
        (0, 1.0, 3600.0, "sumo", []),
        (42, 0.25, 600, "sumoped", ["--pedestrians", "--max-distance", "300"]),
        (
            7,
            2,
            1e6,
            "sumobike",
            ["--vclass", "bicycle", "--trip-attributes", 'type="x"'],
        ),
        (-1, 1.5e-3, 0.1, "", ["--fringe-factor", "5"]),
    ],
)
def test_random_trips_argv_is_the_command_network_built(
    seed: int, period: float, end: float, prefix: str, options: list[str]
) -> None:
    """randomTrips.py's argv, now built in the checked options, is unchanged."""
    from autoware_carla_scenario.traffic.sumo.options import random_trips_argv

    python = "/usr/bin/python3"
    tool = Path("/opt/sumo/tools/randomTrips.py")
    net_file = Path("/cache/abc/network.net.xml")
    out = Path("/run/out.sumo/ambient.rou.xml")
    given = list(options)
    assert random_trips_argv(
        python, tool, net_file, out, seed, period, end, prefix, given
    ) == _old_random_trips_cmd(
        python,
        tool,
        net_file,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix=prefix,
        options=options,
    )
    assert given == options  # the options are not changed


@pytest.mark.parametrize("safe_weights", [True, False])
@pytest.mark.parametrize("fringe_factor", [5.0, 1, 0.5, 1e-7, 12345678.0])
def test_trip_options_are_the_ones_network_built(
    safe_weights: bool, fringe_factor: float
) -> None:
    from autoware_carla_scenario.traffic.sumo.options import trip_options

    prefix = Path("/cache/abc/network.safe")
    assert trip_options(prefix, safe_weights, fringe_factor) == _old_trip_options(
        prefix, safe_weights, fringe_factor
    )


@pytest.mark.parametrize("max_distance", [300.0, 0, 2.5, 1e9])
def test_walk_options_are_the_ones_network_built(max_distance: float) -> None:
    from autoware_carla_scenario.traffic.sumo.options import walk_options

    assert walk_options(max_distance) == _old_walk_options(max_distance)


@pytest.mark.parametrize("min_distance", [0.0, 50, 12.75])
@pytest.mark.parametrize("max_distance", [None, 0.0, 800.0, 1e6])
@pytest.mark.parametrize("bicycle_type", [None, Path("/run/out.sumo/bicycle.add.xml")])
def test_ride_options_are_the_ones_network_built(
    min_distance: float, max_distance: float | None, bicycle_type: Path | None
) -> None:
    from autoware_carla_scenario.traffic.sumo.options import ride_options

    out = Path("/run/out.sumo/bicycles.rou.xml")
    assert ride_options(
        out, min_distance, max_distance, bicycle_type
    ) == _old_ride_options(out, min_distance, max_distance, bicycle_type)


def test_a_tool_that_cannot_run_is_a_backend_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2321: netconvert missing, or randomTrips.py's interpreter, is a
    TrafficBackendError naming it, not a raw FileNotFoundError."""
    import sys

    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    def no_sumo() -> Path:
        raise network_module.TrafficBackendUnavailable("SUMO is not installed")

    monkeypatch.setattr(network_module, "sumo_home", no_sumo)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(TrafficBackendError, match="netconvert was not found"):
        network_module._binary("netconvert")

    home = tmp_path / "sumo_home"
    monkeypatch.setattr(network_module, "sumo_home", lambda: home)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "no-python"))
    cache = tmp_path / "cache"
    cache.mkdir()
    network = network_module.SumoNetwork(
        cache / "network.net.xml", cache / "network.safe"
    )
    with pytest.raises(
        TrafficBackendError, match=r"^Could not run randomTrips\.py .*no-python"
    ):
        network_module.generate_trips(
            network, tmp_path / "out" / "a.rou.xml", seed=3, period=1.5, end=9.0
        )


@needs_sumo
def test_a_netconvert_that_cannot_run_is_a_backend_error(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2321: a netconvert found but not runnable (here a script whose
    interpreter is gone) is a TrafficBackendError, not a raw OSError."""
    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    netconvert = tmp_path / "netconvert"
    netconvert.write_text(f"#!{tmp_path / 'no-interpreter'}\n")
    netconvert.chmod(0o755)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    with pytest.raises(
        TrafficBackendError, match=r"^Could not run SUMO's netconvert \("
    ):
        network_module.build_network(crossroads.read_text(), tmp_path / "cache")
    assert [p.name for p in (tmp_path / "cache").iterdir()] == []  # cleaned up


def test_a_random_trips_that_does_not_finish_is_a_backend_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2327: a stuck randomTrips.py times out as a TrafficBackendError
    naming it and the timeout, not a hung run."""
    import sys
    import time

    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    # The "interpreter" randomTrips.py runs under never finishes.
    stuck = tmp_path / "stuck-python"
    stuck.write_text("#!/bin/sh\nexec sleep 60\n")
    stuck.chmod(0o755)
    monkeypatch.setattr(network_module, "sumo_home", lambda: tmp_path / "home")
    monkeypatch.setattr(sys, "executable", str(stuck))
    monkeypatch.setattr(network_module, "_RANDOM_TRIPS_TIMEOUT_S", 0.2)
    cache = tmp_path / "cache"
    cache.mkdir()
    network = network_module.SumoNetwork(
        cache / "network.net.xml", cache / "network.safe"
    )
    start = time.monotonic()
    with pytest.raises(
        TrafficBackendError,
        match=r"^randomTrips\.py \(walks\) did not finish within 0\.2 s$",
    ):
        network_module._random_trips(
            network,
            tmp_path / "out" / "a.rou.xml",
            seed=3,
            period=1.5,
            end=9.0,
            prefix="walk",
            options=[],
            what=" (walks)",
        )
    assert time.monotonic() - start < 30


def test_a_random_trips_timeout_kills_the_duarouter_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2327: randomTrips.py runs duarouter as a child of its own; a timeout
    kills that one too, not only randomTrips.py."""
    import os
    import sys
    import time

    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    pid_file = tmp_path / "duarouter.pid"
    # The "interpreter" starts a "duarouter" that never finishes, and waits.
    stuck = tmp_path / "stuck-python"
    stuck.write_text(f"#!/bin/sh\nsleep 60 &\necho $! > '{pid_file}'\nwait\n")
    stuck.chmod(0o755)
    monkeypatch.setattr(network_module, "sumo_home", lambda: tmp_path / "home")
    monkeypatch.setattr(sys, "executable", str(stuck))
    monkeypatch.setattr(network_module, "_RANDOM_TRIPS_TIMEOUT_S", 1.0)
    network = network_module.SumoNetwork(
        tmp_path / "network.net.xml", tmp_path / "network.safe"
    )
    with pytest.raises(TrafficBackendError, match="did not finish within 1 s"):
        network_module._random_trips(
            network,
            tmp_path / "out" / "a.rou.xml",
            seed=3,
            period=1.5,
            end=9.0,
            prefix="sumo",
            options=[],
        )
    grandchild = int(pid_file.read_text())

    def alive() -> bool:
        # Killed, it may linger as a zombie until init reaps it.
        try:
            stat = Path(f"/proc/{grandchild}/stat").read_text()
        except OSError:
            return False
        return stat.rsplit(")", 1)[1].split()[0] != "Z"

    deadline = time.monotonic() + 10.0
    while alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    still_alive = alive()
    if still_alive:
        os.kill(grandchild, 9)
    assert not still_alive


@needs_sumo
def test_a_netconvert_that_does_not_finish_is_a_backend_error(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2327: a stuck netconvert times out as a TrafficBackendError naming
    it and the timeout, and leaves nothing in the cache."""
    import time

    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    netconvert = tmp_path / "netconvert"
    netconvert.write_text("#!/bin/sh\nexec sleep 60\n")
    netconvert.chmod(0o755)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    monkeypatch.setattr(network_module, "_NETCONVERT_TIMEOUT_S", 0.2)
    start = time.monotonic()
    with pytest.raises(
        TrafficBackendError,
        match=r"^SUMO's netconvert \(.*netconvert\) did not finish within 0\.2 s$",
    ):
        network_module.build_network(crossroads.read_text(), tmp_path / "cache")
    assert time.monotonic() - start < 30
    assert [p.name for p in (tmp_path / "cache").iterdir()] == []  # cleaned up


class _RefusingRoadgen:
    """roadgen, refusing every map as it refused Town13's junctions."""

    @staticmethod
    def read_opendrive(path: str) -> Any:
        raise ValueError(
            "the map failed validation (2 issues):\n"
            "  - connection connection/1/a/b joins lanes that are 0.79 m apart\n"
            "  - connection connection/2/c/d joins lanes that are 0.12 m apart"
        )


@needs_sumo
def test_a_map_roadgen_refuses_is_imported_by_netconvert(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Town13's geometry fails roadgen's validation; netconvert's own
    OpenDRIVE import builds its network, without roadgen's traces."""
    import sys

    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.traffic.sumo.network import SignalTable

    monkeypatch.setitem(sys.modules, "roadgen", _RefusingRoadgen)
    with caplog.at_level("WARNING", logger=network_module.__name__):
        network = network_module.build_network(
            crossroads.read_text(), tmp_path / "cache", 2.5
        )
    assert network.net_file.is_file()
    assert "<edge" in network.net_file.read_text()
    # Matched by position, as a net_path network is.
    assert SignalTable.load(network) is None
    [warning] = [r.getMessage() for r in caplog.records]
    assert warning.startswith(
        "roadgen could not convert the map (the map failed validation "
        "(2 issues):); building the SUMO network with netconvert's own "
        "OpenDRIVE import instead, without roadgen's traces or safe weights "
        "(curve_lateral_acceleration: roadgen's, not applied)"
    ), warning
    # Cached like any other.
    assert (
        network_module.build_network(crossroads.read_text(), tmp_path / "cache", 2.5)
        == network
    )


@needs_sumo
def test_a_map_neither_converts_says_both_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    monkeypatch.setitem(sys.modules, "roadgen", _RefusingRoadgen)
    with pytest.raises(
        TrafficBackendError,
        match=r"^roadgen could not convert the map \(the map failed validation "
        r"\(2 issues\):\), and neither could netconvert \(1\)",
    ):
        network_module.build_network("<OpenDRIVE>not a map", tmp_path / "cache")
    assert [p.name for p in (tmp_path / "cache").iterdir()] == []  # cleaned up


def _netconvert_refusing_roadgen(tmp_path: Path, real: str, *, own: bool) -> Path:
    """A netconvert failing on roadgen's network (``-c <prefix>.netccfg``) as
    SUMO 1.27.1 does on the Nishishinjuku map's (#3445), logging each call to
    ``calls``; its own OpenDRIVE import runs the real *real* when *own*, and
    fails as well otherwise."""
    calls = tmp_path / "calls"
    script = tmp_path / "netconvert"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$1" >> "{calls}"\n'
        f'[ "$1" = --version ] && exec "{real}" "$@"\n'
        'if [ "$1" = -c ]; then\n'
        "  echo \"Warning: Ignoring self-looped edge '133.fwd'\" >&2\n"
        '  echo "Error: Additional lane information could not be set - the '
        "edge with id '133.fwds' is not known.\" >&2\n"
        "  echo 'Quitting (on error).' >&2\n"
        "  exit 1\n"
        "fi\n"
        + (f'exec "{real}" "$@"\n' if own else "echo 'Error: no import' >&2\nexit 2\n")
    )
    script.chmod(0o755)
    return script


@needs_sumo
def test_a_roadgen_network_netconvert_fails_on_is_imported_by_netconvert(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#3445: roadgen converts the Nishishinjuku map, but netconvert fails on
    what it wrote; netconvert's own OpenDRIVE import builds the network, and
    nothing of roadgen's is kept beside it."""
    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.traffic.sumo.network import SignalTable

    real = network_module._binary("netconvert")
    netconvert = _netconvert_refusing_roadgen(tmp_path, real, own=True)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    cache = tmp_path / "cache"
    with caplog.at_level("WARNING", logger=network_module.__name__):
        network = network_module.build_network(
            crossroads.read_text(), cache, 2.5, cycle_on_sidewalks=True
        )
    assert network.net_file.is_file()
    assert "<edge" in network.net_file.read_text()
    [warning] = [r.getMessage() for r in caplog.records]
    assert warning == (
        "netconvert could not build roadgen's network (1: Error: Additional "
        "lane information could not be set - the edge with id '133.fwds' is "
        "not known.); building the SUMO network with netconvert's own "
        "OpenDRIVE import instead, without roadgen's traces or safe weights "
        "(curve_lateral_acceleration, cycle_on_sidewalks: roadgen's, not "
        "applied)"
    ), warning
    # roadgen's traces and weights name its edges, not this network's: the
    # lights are matched by position, and demand is not weighted.
    assert SignalTable.load(network) is None
    assert sorted(p.name for p in network.net_file.parent.iterdir()) == [
        "map.xodr",
        "network.net.xml",
    ]
    calls = (tmp_path / "calls").read_text().split()
    assert calls[-2:] == ["-c", "--opendrive-files"]
    # Cached like any other, not built again on the next run.
    caplog.clear()
    assert (
        network_module.build_network(
            crossroads.read_text(), cache, 2.5, cycle_on_sidewalks=True
        )
        == network
    )
    assert (tmp_path / "calls").read_text().split() == calls + ["--version"]
    assert not caplog.records
    assert not any(p.name.startswith(".") and p.is_dir() for p in cache.iterdir())


@needs_sumo
def test_a_map_netconvert_fails_on_both_ways_names_both_failures(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3445: when netconvert's own import fails too, the error names both."""
    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    real = network_module._binary("netconvert")
    netconvert = _netconvert_refusing_roadgen(tmp_path, real, own=False)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    with pytest.raises(TrafficBackendError) as failed:
        network_module.build_network(crossroads.read_text(), tmp_path / "cache")
    assert str(failed.value) == (
        "netconvert could not build roadgen's network (1: Error: Additional "
        "lane information could not be set - the edge with id '133.fwds' is "
        "not known.), and neither could its own OpenDRIVE import (2): "
        "Error: no import"
    )
    assert [p.name for p in (tmp_path / "cache").iterdir()] == []  # cleaned up


@needs_sumo
def test_a_netconvert_killed_on_roadgens_network_does_not_fall_back(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A netconvert killed by a signal (the OOM killer) says nothing of the
    map: no fallback, and nothing cached that a later run would reuse."""
    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    real = network_module._binary("netconvert")
    calls = tmp_path / "calls"
    netconvert = tmp_path / "netconvert"
    netconvert.write_text(
        "#!/bin/sh\n"
        f'echo "$1" >> "{calls}"\n'
        '[ "$1" = -c ] && kill -9 $$\n'
        f'exec "{real}" "$@"\n'
    )
    netconvert.chmod(0o755)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    cache = tmp_path / "cache"
    with pytest.raises(
        TrafficBackendError,
        match=r"^netconvert failed: SUMO's netconvert \(.*\) was killed by SIGKILL$",
    ) as failed:
        network_module.build_network(crossroads.read_text(), cache)
    assert not isinstance(failed.value, network_module._NetconvertFailed)
    assert "--opendrive-files" not in calls.read_text().split()
    assert not [p for p in cache.iterdir() if not p.name.endswith(".lock")]


def test_a_left_hand_map_is_one_with_a_left_hand_driving_road() -> None:
    from autoware_carla_scenario.traffic.sumo.network import _drives_on_the_left

    def road(rule: str, lane: str) -> str:
        return (
            f'<road id="1" junction="-1"{rule}><lanes><laneSection s="0">'
            f'<left><lane id="1" type="{lane}"/></left>'
            '<center><lane id="0" type="none"/></center>'
            "</laneSection></lanes></road>"
        )

    def opendrive(*roads: str) -> str:
        return "<OpenDRIVE>" + "".join(roads) + "</OpenDRIVE>"

    assert _drives_on_the_left(opendrive(road(' rule="LHT"', "driving")))
    assert _drives_on_the_left(
        opendrive(road("", "driving"), road(' rule="lht"', "driving"))
    )
    # OpenDRIVE's default is right-hand traffic.
    assert not _drives_on_the_left(opendrive(road("", "driving")))
    assert not _drives_on_the_left(opendrive(road(' rule="RHT"', "driving")))
    # A footway alone carries no traffic to run backwards.
    assert not _drives_on_the_left(opendrive(road(' rule="LHT"', "sidewalk")))
    assert not _drives_on_the_left("<OpenDRIVE>not a map")
    # OpenDRIVE 1.8 puts its elements in a default namespace.
    assert _drives_on_the_left(
        '<OpenDRIVE xmlns="http://code.asam.net/simulation/standard/'
        'opendrive_schema">' + road(' rule="LHT"', "driving") + "</OpenDRIVE>"
    )


@needs_sumo
def test_a_left_hand_map_netconvert_fails_on_is_not_imported_backwards(
    left_hand_crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3448: netconvert's own OpenDRIVE import ignores rule="LHT" and builds
    every lane of a left-hand map backwards; the build fails, naming why,
    rather than hand out a network whose traffic drives the wrong way."""
    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    real = network_module._binary("netconvert")
    netconvert = _netconvert_refusing_roadgen(tmp_path, real, own=True)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    cache = tmp_path / "cache"
    with pytest.raises(TrafficBackendError) as failed:
        network_module.build_network(left_hand_crossroads.read_text(), cache)
    assert str(failed.value) == (
        "netconvert could not build roadgen's network (1: Error: Additional "
        "lane information could not be set - the edge with id '133.fwds' is "
        "not known.), and netconvert's own OpenDRIVE import cannot stand in: "
        'the map drives on the left (rule="LHT"), which that import ignores, '
        "building every lane backwards"
    )
    assert "--opendrive-files" not in (tmp_path / "calls").read_text().split()
    # Nothing cached that a later run would reuse.
    assert not [p for p in cache.iterdir() if not p.name.endswith(".lock")]


@needs_sumo
def test_a_left_hand_map_roadgen_refuses_is_not_imported_backwards(
    left_hand_crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    monkeypatch.setitem(sys.modules, "roadgen", _RefusingRoadgen)
    with pytest.raises(
        TrafficBackendError,
        match=r"^roadgen could not convert the map \(.*\), and netconvert's own "
        r"OpenDRIVE import cannot stand in: the map drives on the left",
    ):
        network_module.build_network(
            left_hand_crossroads.read_text(), tmp_path / "cache"
        )
    assert [p.name for p in (tmp_path / "cache").iterdir()] == []


_LOOP_WAYS = (
    ("in", "loop", 0, 0),
    ("in", "loop", 1, 1),
    ("loop", "out", 0, 0),
    ("loop", "out", 1, 1),
)


def _self_looped_plain_xml(
    directory: Path,
    loop_shape: str,
    ways: tuple[tuple[str, str, int, int], ...] = _LOOP_WAYS,
) -> str:
    """roadgen's plain XML of a road (``in``) into a junction ``j``, a road
    (``loop``, along *loop_shape*) from ``j`` back into it -- as a road both
    of whose ends meet the same OpenDRIVE junction becomes -- and a road
    (``out``) out of it, two lanes each, joined by *ways* (from edge, to edge,
    from lane, to lane), each under a light at ``j`` (link index: its place in
    *ways*); the prefix."""
    prefix = "loop"

    def write(suffix: str, root: str, body: str) -> None:
        (directory / f"{prefix}.{suffix}.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n' f"<{root}>\n{body}</{root}>\n",
            encoding="utf-8",
        )

    write(
        "nod",
        "nodes",
        '<node id="a" x="0.0" y="0.0" z="0.0"/>\n'
        '<node id="j" x="50.0" y="0.0" z="0.0" type="traffic_light"/>\n'
        '<node id="b" x="100.0" y="0.0" z="0.0"/>\n',
    )

    def edge(edge_id: str, start: str, end: str, points: str) -> str:
        # Both lanes along the road's own points, a lane width apart in y:
        # enough for netconvert, which needs no more than a lane shape.
        lanes = "".join(
            f'<lane index="{i}" width="3.5" shape="'
            + " ".join(
                f"{float(x):.3f},{float(y) + dy:.3f},0.000"
                for x, y, _z in (p.split(",") for p in points.split())
            )
            + '"/>'
            for i, dy in enumerate((-1.75, 1.75))
        )
        return (
            f'<edge id="{edge_id}" from="{start}" to="{end}" numLanes="2" '
            f'speed="13.9" shape="{points}">{lanes}</edge>\n'
        )

    write(
        "edg",
        "edges",
        edge("in", "a", "j", "0,0,0 40,0,0")
        + edge("loop", "j", "j", loop_shape)
        + edge("out", "j", "b", "60,0,0 100,0,0"),
    )
    write(
        "con",
        "connections",
        "".join(
            f'<connection from="{a}" to="{b}" fromLane="{i}" toLane="{o}"/>\n'
            for a, b, i, o in ways
        )
        + '<delete from="in" to="out"/>\n',
    )
    write(
        "tll",
        "tlLogics",
        '<tlLogic id="j" type="static" programID="0" offset="0">'
        '<phase duration="30" state="GGrr"/><phase duration="30" state="rrGG"/>'
        "</tlLogic>\n"
        + "".join(
            f'<connection from="{a}" to="{b}" fromLane="{i}" toLane="{o}" '
            f'tl="j" linkIndex="{index}"/>\n'
            for index, (a, b, i, o) in enumerate(ways)
        ),
    )
    for kind in ("src", "dst", "via"):
        write(
            f"safe.{kind}",
            "edgedata",
            f'<interval id="{kind}" begin="0" end="1">'
            '<edge id="in" value="40.000"/><edge id="loop" value="12.000"/>'
            '<edge id="out" value="40.000"/></interval>\n',
        )
    (directory / f"{prefix}.netccfg").write_text(
        "<configuration><input>"
        + "".join(
            f'<{option}-files value="{prefix}.{suffix}.xml"/>'
            for option, suffix in (
                ("node", "nod"),
                ("edge", "edg"),
                ("connection", "con"),
                ("tllogic", "tll"),
            )
        )
        + f'</input><output><output-file value="{prefix}.net.xml"/></output>'
        '<processing><offset.disable-normalization value="true"/>'
        "</processing></configuration>\n",
        encoding="utf-8",
    )
    return prefix


def _light_links(net: Any) -> dict[tuple[str, str, int], int]:
    """Junction ``j``'s light links: (from edge, to edge, from lane) -> index."""
    return {
        (into.getEdge().getID(), onto.getEdge().getID(), into.getIndex()): index
        for into, onto, index in net.getTLS("j").getConnections()
    }


@needs_sumo
def test_a_self_looped_road_out_of_its_junction_is_split_for_netconvert(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#3448: netconvert ignores an edge from a junction back to itself, then
    fails on its lanes and connections (the Nishishinjuku map has eight); a
    long one, which runs out of its junction, is split at its middle and
    built, its light's links keep their indices -- roadgen's trace's -- and
    its safe weights are shared between its halves."""
    import sumolib

    from autoware_carla_scenario.traffic.sumo import network as network_module

    # Out 100 m from the junction and back.
    prefix = _self_looped_plain_xml(tmp_path, "45,0,0 45,100,0 55,100,0 55,0,0")
    netconvert = network_module._binary("netconvert")
    unsplit = subprocess.run(
        [netconvert, "-c", f"{prefix}.netccfg"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unsplit.returncode != 0
    assert "self-looped edge 'loop'" in unsplit.stderr

    with caplog.at_level("WARNING", logger=network_module.__name__):
        network_module._build_roadgen_network(
            netconvert, ["-c", f"{prefix}.netccfg"], tmp_path, prefix
        )
    assert [r.getMessage() for r in caplog.records] == [
        "roadgen's network has 1 self-looped road(s), both ends at the same "
        "junction, which netconvert cannot build as they are: loop split in two "
        "at the middle (the second half '<edge>#2'), none folded into the "
        "junction that covers it"
    ]
    net = sumolib.net.readNet(str(tmp_path / f"{prefix}.net.xml"))
    first, second = net.getEdge("loop"), net.getEdge("loop#2")
    assert first.getFromNode().getID() == "j"
    assert first.getToNode().getID() == second.getFromNode().getID() == "loop#middle"
    assert second.getToNode().getID() == "j"
    assert [e.getID() for e in net.getEdge("in").getOutgoing()] == ["loop"]
    assert [e.getID() for e in first.getOutgoing()] == ["loop#2"]
    assert [e.getID() for e in second.getOutgoing()] == ["out"]
    # Halved at the middle, both alike: most of the road's 210 m (netconvert
    # takes the junction's shape and the middle node's off it).
    assert first.getLength() == pytest.approx(second.getLength(), abs=1.0)
    assert first.getLength() + second.getLength() > 180.0
    assert _light_links(net) == {
        ("in", "loop", 0): 0,
        ("in", "loop", 1): 1,
        ("loop#2", "out", 0): 2,
        ("loop#2", "out", 1): 3,
    }
    for kind in ("src", "dst", "via"):
        text = (tmp_path / f"{prefix}.safe.{kind}.xml").read_text()
        assert '<edge id="loop" value="6.000"' in text
        assert '<edge id="loop#2" value="6.000"' in text


@needs_sumo
def test_a_self_looped_road_its_junction_covers_is_folded_into_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#3448: a short self-looped road lies inside the shape netconvert gives
    its junction, which would cut the halves of a split down to stubs joined
    backwards; it is folded into the junction instead: each way through it is
    one way across the junction, along the road, under the light of the way
    in, and the light's other links keep their indices."""
    import sumolib

    from autoware_carla_scenario.traffic.sumo import network as network_module

    prefix = _self_looped_plain_xml(tmp_path, "45,0,0 50,10,0 55,0,0")
    netconvert = network_module._binary("netconvert")
    with caplog.at_level("WARNING", logger=network_module.__name__):
        network_module._build_roadgen_network(
            netconvert, ["-c", f"{prefix}.netccfg"], tmp_path, prefix
        )
    assert [r.getMessage() for r in caplog.records] == [
        "roadgen's network has 1 self-looped road(s), both ends at the same "
        "junction, which netconvert cannot build as they are: none split in two "
        "at the middle (the second half '<edge>#2'), loop folded into the "
        "junction that covers it"
    ]
    net = sumolib.net.readNet(str(tmp_path / f"{prefix}.net.xml"), withInternal=True)
    assert not net.hasEdge("loop") and not net.hasEdge("loop#2")
    into = net.getEdge("in")
    assert [e.getID() for e in into.getOutgoing()] == ["out"]
    # Each lane along the road it was: out to y = 10 +- 1.75 and back.
    for lane in (0, 1):
        [way] = [
            c
            for c in into.getConnections(net.getEdge("out"))
            if c.getFromLane().getIndex() == lane
        ]
        assert way.getToLane().getIndex() == lane
        shape = net.getLane(way.getViaLaneID()).getShape()
        assert max(y for _x, y in shape) > 6.0
    # The light of the way in; 2 and 3 (the way out) are unused, not reused.
    assert _light_links(net) == {("in", "out", 0): 0, ("in", "out", 1): 1}
    for kind in ("src", "dst", "via"):
        assert 'id="loop"' not in (tmp_path / f"{prefix}.safe.{kind}.xml").read_text()


@needs_sumo
def test_a_folded_road_a_way_in_needs_a_lane_change_on_still_joins_it(
    tmp_path: Path,
) -> None:
    """A way into a folded road whose lane has no way out of it -- the road's
    ways out leave from its other lane -- is joined to the nearest lane's way
    out, not dropped, which would leave the road into it a dead end."""
    from xml.etree import ElementTree

    import sumolib

    from autoware_carla_scenario.traffic.sumo import network as network_module

    prefix = _self_looped_plain_xml(
        tmp_path,
        "45,0,0 50,10,0 55,0,0",
        (("in", "loop", 0, 0), ("loop", "out", 1, 1)),
    )
    network_module._build_roadgen_network(
        network_module._binary("netconvert"),
        ["-c", f"{prefix}.netccfg"],
        tmp_path,
        prefix,
    )
    net = sumolib.net.readNet(str(tmp_path / f"{prefix}.net.xml"))
    into = net.getEdge("in")
    assert [e.getID() for e in into.getOutgoing()] == ["out"]
    [way] = into.getConnections(net.getEdge("out"))
    assert (way.getFromLane().getIndex(), way.getToLane().getIndex()) == (0, 1)
    assert _light_links(net) == {("in", "out", 0): 0}
    cuts = [
        (c.get("from"), c.get("to"))
        for c in ElementTree.parse(tmp_path / f"{prefix}.con.xml").iter("delete")
    ]
    assert len(cuts) == len(set(cuts))
    assert ("in", "out") not in cuts


@pytest.mark.slow
@needs_sumo
def test_the_nishishinjuku_map_builds_a_network_hybrid_can_read(
    tmp_path: Path,
) -> None:
    """#3445, #3448: the repository's default map builds a SUMO network --
    roadgen's, its self-looped roads split or folded -- in CARLA's frame,
    which sumolib reads as the hybrid backend does, and whose lanes run the
    map's way: the map drives on the left, which netconvert's own import
    builds backwards."""
    import sumolib

    from autoware_carla_scenario.traffic.sumo.options import _net_offset
    from autoware_carla_scenario.traffic.sumo.network import (
        SignalTable,
        build_network,
    )

    xodr = Path(__file__).parents[3] / "data" / "nishishinjuku_carla.xodr"
    network = build_network(xodr.read_text(encoding="utf-8"), tmp_path / "cache")
    assert _net_offset(network.net_file) == (0.0, 0.0)
    net = sumolib.net.readNet(str(network.net_file))
    assert len(net.getEdges()) > 100
    # roadgen's network, with its traces and safe weights.
    assert all(p.is_file() for p in network.trace_files)
    assert SignalTable.load(network) is not None
    assert Path(f"{network.weights_prefix}.src.xml").is_file()
    # Road 8 runs from junction 1014 to road 9 (rule="LHT", its left lanes
    # along its reference line); netconvert's own import ran it backwards.
    road = net.getEdge("8.fwd")
    assert road.getFromNode().getID() == "j_1014"
    assert [e.getID() for e in road.getOutgoing()] == ["9.fwd"]
    # Its roads both of whose ends meet one junction: a long one split in
    # two, a short one the junction's shape covers folded into it.
    assert [e.getID() for e in net.getEdge("221.fwd").getOutgoing()] == ["221.fwd#2"]
    assert net.getEdge("221.fwd#2").getToNode().getID() == "j_1025"
    assert not net.hasEdge("131.fwd")
    assert "228.fwd" in [e.getID() for e in net.getEdge("225.fwd").getOutgoing()]


@pytest.mark.slow
@needs_sumo
def test_each_nishishinjuku_link_follows_the_light_of_its_own_movement(
    tmp_path: Path,
) -> None:
    """#3450: roadgen traces each of the map's lights, which stand on the
    junctions' connecting roads, to every link leaving its lane, and the last
    light in actor order won.  Lights standing where CARLA has them (their
    stop and exit points, read off mini-carla) now each switch their own."""
    import sumolib

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.network import build_network

    xodr = Path(__file__).parents[3] / "data" / "nishishinjuku_carla.xodr"
    network = build_network(xodr.read_text(encoding="utf-8"), tmp_path / "cache")
    net = sumolib.net.readNet(str(network.net_file))

    def controlled(tls: str) -> list[list[tuple[str, str, str]]]:
        links: dict[int, list[tuple[str, str, str]]] = {}
        for in_lane, out_lane, index in net.getTLS(tls).getConnections():
            links.setdefault(index, []).append((in_lane.getID(), out_lane.getID(), ""))
        return [links.get(i, []) for i in range(max(links) + 1)]

    def light(
        opendrive_id: str, stop: tuple[float, float], out: tuple[float, float]
    ) -> SimpleNamespace:
        exit_point = _Waypoint(*out, in_junction=False)
        middle = _Waypoint(*stop, in_junction=True, ahead=[exit_point])
        start = _Waypoint(*stop, in_junction=True, ahead=[middle])
        return SimpleNamespace(
            get_opendrive_id=lambda: opendrive_id,
            get_affected_lane_waypoints=lambda: [start],
        )

    # Junction 1010: from road 85 onto road 66 (light 58) and 67 (210);
    # junction 1029: from road 237 onto 230 (265) and 229 (266, 268 a lane on).
    stop_1010, stop_1029 = (-122.88, -227.76), (252.37, -347.01)
    lights = {
        "58": light("58", stop_1010, (-132.27, -278.88)),
        "210": light("210", stop_1010, (-129.47, -279.30)),
        "265": light("265", stop_1029, (281.79, -325.18)),
        "266": light("266", stop_1029, (281.67, -328.36)),
        "268": light("268", stop_1029, (281.82, -331.31)),
    }
    backend = SumoTrafficBackend()
    backend._network = network
    backend._net = net
    backend._offset = (0.0, 0.0)
    backend._traci = SimpleNamespace(
        trafficlight=SimpleNamespace(getControlledLinks=controlled)
    )
    for order in (list(lights.values()), list(reversed(lights.values()))):
        world = SimpleNamespace(
            get_actors=lambda order=order: SimpleNamespace(filter=lambda _: order)
        )
        matched = backend._match_signals(world)
        leading = {
            link: [
                tl.get_opendrive_id()
                for tl in matched[link][: backend._signal_leads.get(link, 99)]
            ]
            for link in matched
        }
        assert leading[("j_1010", 7)] == ["58"]
        assert leading[("j_1010", 8)] == ["210"]
        assert leading[("j_1029", 2)] == ["265"]
        assert leading[("j_1029", 0)] == ["268"]
        assert leading[("j_1029", 1)] == ["266"]


@needs_sumo
def test_a_cached_network_is_one_of_the_same_sanitized_map_and_netconvert(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2637: the key hashed the raw OpenDRIVE and the package's SUMO, while
    the network is built of the sanitized OpenDRIVE by the netconvert found
    (``$SUMO_HOME``'s first): a change to either reused a stale network."""
    from autoware_carla_scenario.traffic import TrafficBackendError
    from autoware_carla_scenario.traffic.sumo import network as network_module

    cache = tmp_path / "cache"
    opendrive = crossroads.read_text()
    built = network_module.build_network(opendrive, cache)
    assert network_module.build_network(opendrive, cache) == built  # cached

    # The framework's rewriting of the map changes: built anew.
    sanitize = network_module.sanitize_opendrive
    monkeypatch.setattr(
        network_module,
        "sanitize_opendrive",
        lambda text: sanitize(text) + "\n<!-- rewritten -->\n",
    )
    rebuilt = network_module.build_network(opendrive, cache)
    assert rebuilt.net_file != built.net_file and rebuilt.net_file.is_file()
    monkeypatch.setattr(network_module, "sanitize_opendrive", sanitize)

    # Another netconvert (here one that says another version, and fails to
    # build): not the network the first one built.
    other = tmp_path / "netconvert"
    other.write_text(
        '#!/bin/sh\n[ "$1" = --version ] && echo "Eclipse SUMO netconvert 0.0.1"'
        " && exit 0\nexit 3\n"
    )
    other.chmod(0o755)
    real = network_module._binary("netconvert")
    assert network_module._netconvert_version(real) != (
        network_module._netconvert_version(str(other))
    )
    monkeypatch.setattr(network_module, "_binary", lambda name: str(other))
    with pytest.raises(
        TrafficBackendError,
        match=r"^netconvert could not build roadgen's network \(3: no output\), "
        r"and neither could its own OpenDRIVE import \(3\)",
    ):
        network_module.build_network(opendrive, cache)


@needs_sumo
def test_a_cache_entry_without_its_network_is_built_again(
    crossroads: Path, tmp_path: Path
) -> None:
    """#3374: an entry that lost network.net.xml but kept the rest made the
    rename of every later build fail with ENOTEMPTY; it is replaced instead."""
    from autoware_carla_scenario.traffic.sumo import network as network_module

    cache = tmp_path / "cache"
    opendrive = crossroads.read_text()
    built = network_module.build_network(opendrive, cache)
    built.net_file.unlink()  # a partial cleanup: the entry keeps its traces
    assert any(built.net_file.parent.iterdir())
    for _ in range(2):
        assert network_module.build_network(opendrive, cache) == built
        assert built.net_file.is_file()
    # No scratch or stale directory is left behind; only the entry and the
    # lock the replacement was made under.
    key = built.net_file.parent.name
    assert sorted(p.name for p in cache.iterdir()) == [f".{key}.lock", key]


@needs_sumo
def test_a_plain_build_landing_while_the_stale_network_is_aside_is_kept(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3374: a build that never saw the stale entry renames its own in while
    the replacing one has moved the stale entry aside; the replacing one keeps
    it rather than raising ENOTEMPTY."""
    import os
    import tempfile

    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.utils import cache_entry

    cache = tmp_path / "cache"
    opendrive = crossroads.read_text()
    built = network_module.build_network(opendrive, cache)
    built.net_file.unlink()
    entry = built.net_file.parent
    rename = os.rename

    def racing_rename(src: Any, dst: Any) -> None:
        rename(src, dst)
        if Path(src) == entry:  # the stale entry was just moved aside
            other = Path(tempfile.mkdtemp(dir=cache))
            (other / built.net_file.name).write_text("other", encoding="utf-8")
            rename(other, entry)  # the other build, unlocked

    monkeypatch.setattr(cache_entry.os, "rename", racing_rename)
    assert network_module.build_network(opendrive, cache) == built
    assert built.net_file.read_text(encoding="utf-8") == "other"
    assert sorted(p.name for p in cache.iterdir()) == [
        f".{entry.name}.lock",
        entry.name,
    ]


@needs_sumo
def test_a_stale_network_entry_replaced_meanwhile_is_kept(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3374: a build whose rename failed on the stale entry finds, under the
    lock, that another one has already replaced it, and keeps that entry."""
    import os

    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.utils import cache_entry

    cache = tmp_path / "cache"
    opendrive = crossroads.read_text()
    built = network_module.build_network(opendrive, cache)
    built.net_file.unlink()
    rename = os.rename

    def racing_rename(src: Any, dst: Any) -> None:
        try:
            rename(src, dst)
        except OSError:
            if Path(dst) == built.net_file.parent:  # the winner, meanwhile
                built.net_file.write_text("winner", encoding="utf-8")
            raise

    monkeypatch.setattr(cache_entry.os, "rename", racing_rename)
    assert network_module.build_network(opendrive, cache) == built
    assert built.net_file.read_text(encoding="utf-8") == "winner"
    assert not any(p.name.startswith(".") for p in cache.iterdir())


def test_a_netconvert_that_cannot_say_its_version_keys_as_unknown(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.traffic.sumo.network import _netconvert_version

    assert _netconvert_version(str(tmp_path / "missing")) == "?"
    failing = tmp_path / "netconvert"
    failing.write_text("#!/bin/sh\nexit 1\n")
    failing.chmod(0o755)
    assert _netconvert_version(str(failing)) == "?"


def test_generate_demand_runs_the_command_network_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """generate_trips/walks/rides still hand subprocess.Popen the old argv,
    with sys.executable and sumo_home() as network finds them."""
    import subprocess
    import sys

    from autoware_carla_scenario.traffic.sumo import network as network_module

    home = tmp_path / "sumo_home"
    monkeypatch.setattr(network_module, "sumo_home", lambda: home)
    commands: list[list[str]] = []
    popen = subprocess.Popen

    def recording_popen(cmd: list[str], **kwargs: Any) -> Any:
        commands.append(cmd)
        Path(cmd[cmd.index("-r") + 1]).write_text("<routes/>")
        return popen([sys.executable, "-c", ""], **kwargs)

    monkeypatch.setattr(network_module.subprocess, "Popen", recording_popen)
    cache = tmp_path / "cache"
    cache.mkdir()
    network = network_module.SumoNetwork(
        cache / "network.net.xml", cache / "network.safe"
    )
    out = tmp_path / "out"
    tool = home / "tools" / "randomTrips.py"
    bicycle_type = tmp_path / "bicycle.add.xml"

    def old(name: str, prefix: str, options: list[str]) -> list[str]:
        return _old_random_trips_cmd(
            sys.executable,
            tool,
            network.net_file,
            out / name,
            seed=3,
            period=1.5,
            end=900.0,
            prefix=prefix,
            options=options,
        )

    timing: dict[str, Any] = {"seed": 3, "period": 1.5, "end": 900.0}
    network_module.generate_trips(network, out / "a.rou.xml", **timing)
    (cache / "network.safe.src.xml").write_text("<edgedata/>")
    network_module.generate_trips(network, out / "b.rou.xml", **timing)
    network_module.generate_trips(
        network, out / "c.rou.xml", safe_weights=False, fringe_factor=2.0, **timing
    )
    network_module.generate_walks(
        network, out / "d.rou.xml", max_distance=250.0, **timing
    )
    network_module.generate_rides(network, out / "e.rou.xml", **timing)
    network_module.generate_rides(
        network,
        out / "f.rou.xml",
        min_distance=20.0,
        max_distance=900.0,
        bicycle_type=bicycle_type,
        **timing,
    )
    assert commands == [
        old("a.rou.xml", "sumo", _old_trip_options(network.weights_prefix, False, 5.0)),
        old("b.rou.xml", "sumo", _old_trip_options(network.weights_prefix, True, 5.0)),
        old("c.rou.xml", "sumo", _old_trip_options(network.weights_prefix, False, 2.0)),
        old("d.rou.xml", "sumoped", _old_walk_options(250.0)),
        old(
            "e.rou.xml",
            "sumobike",
            _old_ride_options(out / "e.rou.xml", 0.0, None, None),
        ),
        old(
            "f.rou.xml",
            "sumobike",
            _old_ride_options(out / "f.rou.xml", 20.0, 900.0, bicycle_type),
        ),
    ]


@needs_sumo
@pytest.mark.parametrize(
    ("sumo_args", "expected"),
    [
        ([], "-1"),
        (["--time-to-teleport", "300"], "300"),
        (["--time-to-teleport=120"], "120"),
    ],
)
def test_sumo_teleports_no_vehicle_unless_sumo_args_say_so(
    crossroads: Path, tmp_path: Path, sumo_args: list[str], expected: str
) -> None:
    """#2637: SUMO's own 300 s teleported a vehicle held at the front of its
    lane down the road, and its CARLA actor with it."""
    backend, _world, _npc, _ego = _prepared(crossroads, tmp_path, sumo_args=sumo_args)
    try:
        assert backend._traci.simulation.getOption("time-to-teleport") == expected
    finally:
        backend.close()


@needs_sumo
def test_sumo_args_may_name_additional_and_route_files(
    crossroads: Path, tmp_path: Path
) -> None:
    """SUMO starts with sumo_args' additional and route files, theirs loaded
    with the backend's own (it refused the option twice, issue #1532)."""
    from autoware_carla_scenario.traffic.sumo.backend import (
        EMERGENCY_TYPE,
        MOTORCYCLE_TYPE,
    )

    additional = tmp_path / "user.add.xml"
    additional.write_text(
        '<additional>\n    <vType id="user_additional" vClass="passenger"/>\n'
        "</additional>\n"
    )
    routes = tmp_path / "user.rou.xml"
    routes.write_text(
        '<routes>\n    <vType id="user_route" vClass="passenger"/>\n</routes>\n'
    )
    backend, *_ = _prepared(
        crossroads,
        tmp_path,
        period_s=2.0,  # ambient traffic: the backend's own route file
        sumo_args=["--additional-files", str(additional), f"--route-files={routes}"],
    )
    try:
        types = set(backend._traci.vehicletype.getIDList())
        assert {
            "user_additional",
            "user_route",
            MOTORCYCLE_TYPE,
            EMERGENCY_TYPE,
        } <= types
    finally:
        backend.close()


@needs_sumo
def test_a_released_vehicle_is_published_rather_than_driven(
    crossroads: Path, tmp_path: Path
) -> None:
    """Taken back by an action, the NPC stays in SUMO -- as CARLA's, like the ego."""
    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    try:
        backend.tick(world, 0.0)
        backend.release(entity, world)
        assert sumo_id not in backend._driven
        assert backend._external[sumo_id] is npc
        assert npc.constant_velocity is None
        held = npc.transform.location.x
        for i in range(20):
            backend.tick(world, (i + 1) * 0.05)
        # SUMO no longer moves it: the pose it has is CARLA's own.
        assert npc.transform.location.x == pytest.approx(held)
        backend.release(entity, world)  # and saying it twice is harmless
    finally:
        backend.close()


@needs_sumo
def test_a_resumed_vehicle_is_driven_by_sumo_again(
    crossroads: Path, tmp_path: Path
) -> None:
    """Handed back, the NPC is SUMO's again, from where CARLA left it, with
    the modes and the speed it had."""
    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        backend.set_desired_speed(entity, world, 18.0)
        modes = (
            tc.vehicle.getSpeedMode(sumo_id),
            tc.vehicle.getLaneChangeMode(sumo_id),
        )
        backend.release(entity, world)
        for i in range(5):
            backend.tick(world, (i + 1) * 0.05)
        held = npc.transform.location.x
        backend.resume(entity, world)
        assert backend._driven[sumo_id] is entity
        assert sumo_id not in backend._external
        assert (
            tc.vehicle.getSpeedMode(sumo_id),
            tc.vehicle.getLaneChangeMode(sumo_id),
        ) == modes
        for i in range(60):
            backend.tick(world, (i + 6) * 0.05)
        # SUMO moves it on from where it was held, at the speed it was set.
        assert npc.transform.location.x > held + 1.0
        assert tc.vehicle.getSpeed(sumo_id) == pytest.approx(18.0 / 3.6, abs=0.3)
        backend.resume(entity, world)  # and saying it twice is harmless
        assert backend._driven[sumo_id] is entity
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_published_from_the_start_is_not_resumed(
    crossroads: Path, tmp_path: Path
) -> None:
    """The ego, published from the start, stays CARLA's whatever it is told."""
    backend, world, _npc, ego = _prepared(crossroads, tmp_path)
    ego_id = next(iter(backend._external))
    try:
        stand_in = SimpleNamespace(actor=ego, role_name="Ego")
        backend.release(stand_in, world)
        backend.resume(stand_in, world)
        assert backend._external[ego_id] is ego
        assert ego_id not in backend._driven
    finally:
        backend.close()


@needs_sumo
def test_an_entity_override_given_while_released_is_drawn_at_resume(
    crossroads: Path, tmp_path: Path
) -> None:
    """An override given the NPC while CARLA drives it is not lost: drawn for
    it once SUMO drives it again, its lane-change rule over the saved one."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.traffic.sumo.backend import (
        _LANE_CHANGE_MODE_STRATEGIC,
    )

    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        assert tc.vehicle.getLaneChangeMode(sumo_id) != _LANE_CHANGE_MODE_STRATEGIC
        backend.release(entity, world)
        backend.override_entity_parameters(
            world,
            VehicleParameters(lane_changes=False, reaction_time_s=Spread(2.0)),
            entity,
        )
        # The one given last wins.
        backend.override_entity_parameters(
            world, VehicleParameters(reaction_time_s=Spread(0.5)), entity
        )
        backend.tick(world, 0.05)
        backend.resume(entity, world)
        assert tc.vehicle.getLaneChangeMode(sumo_id) == _LANE_CHANGE_MODE_STRATEGIC
        assert tc.vehicle.getTau(sumo_id) == pytest.approx(0.5)
        assert sumo_id not in backend._released_overrides
    finally:
        backend.close()
    assert backend._released_overrides == {}


@needs_sumo
def test_a_run_wide_override_given_while_released_is_drawn_at_resume(
    crossroads: Path, tmp_path: Path
) -> None:
    """A run-wide override reaches a released vehicle when it is resumed,
    layered with the entity override given before it."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.traffic.sumo.backend import (
        _LANE_CHANGE_MODE_STRATEGIC,
    )

    configured = VehicleParameters(decel=Spread(4.0))
    backend, world, npc, _ego = _prepared(crossroads, tmp_path, vehicles=configured)
    sumo_id, entity = next(iter(backend._driven.items()))
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        backend.release(entity, world)
        backend.override_entity_parameters(
            world, VehicleParameters(reaction_time_s=Spread(0.5)), entity
        )
        backend.override_vehicle_parameters(
            world,
            VehicleParameters(lane_changes=False, accel=Spread(1.5)),
        )
        backend.tick(world, 0.05)
        backend.resume(entity, world)
        assert tc.vehicle.getLaneChangeMode(sumo_id) == _LANE_CHANGE_MODE_STRATEGIC
        assert tc.vehicle.getAccel(sumo_id) == pytest.approx(1.5)
        assert tc.vehicle.getTau(sumo_id) == pytest.approx(0.5)
        assert tc.vehicle.getDecel(sumo_id) == pytest.approx(4.0)  # the run's
    finally:
        backend.close()


class _StraightLane:
    """A sumolib lane along SUMO's x axis, from *x0*, *length* metres long."""

    def __init__(self, lane_id: str, x0: float, length: float) -> None:
        self.id = lane_id
        self.x0 = x0
        self.length = length
        self.outgoing: list[Any] = []
        function = "internal" if lane_id.startswith(":") else ""
        self.edge = SimpleNamespace(
            getID=lambda: lane_id.rsplit("_", 1)[0], getFunction=lambda: function
        )

    def getID(self) -> str:
        return self.id

    def getLength(self) -> float:
        return self.length

    def getShape(self) -> list[tuple[float, float]]:
        return [(self.x0, 0.0), (self.x0 + self.length, 0.0)]

    def getEdge(self) -> Any:
        return self.edge

    def getOutgoing(self) -> list[Any]:
        return self.outgoing


class _StraightRoad:
    """sumolib's view of road ``a``, junction ``j1``, road ``b``, junction
    ``j2``, road ``c`` in a line, and SUMO's vehicle ``v0`` routed along it.

    Like SUMO, the route index stays on the edge before a junction while the
    vehicle is on one of its internal lanes (``:...``) (#4372).
    """

    route = ["a", "b", "c"]

    def __init__(self) -> None:
        lanes = [
            _StraightLane("a_0", 0.0, 10.0),
            _StraightLane(":j1_0_0", 10.0, 2.0),
            _StraightLane("b_0", 12.0, 10.0),
            _StraightLane(":j2_0_0", 22.0, 2.0),
            _StraightLane("c_0", 24.0, 10.0),
        ]
        self.lanes = {lane.id: lane for lane in lanes}
        for road, via, to in zip(lanes[0::2], lanes[1::2], lanes[2::2]):
            road.outgoing = [
                SimpleNamespace(
                    getTo=lambda to=to: to.getEdge(),
                    getToLane=lambda to=to: to,
                    getViaLaneID=lambda via=via: via.id,
                )
            ]
            via.outgoing = [SimpleNamespace(getToLane=lambda to=to: to)]
        self.lane = "a_0"
        self.position = 0.0

    def getLane(self, lane_id: str) -> _StraightLane:
        return self.lanes[lane_id]

    # The traci vehicle domain.
    def getLaneID(self, sumo_id: str) -> str:
        return self.lane

    def getLanePosition(self, sumo_id: str) -> float:
        return self.position

    def getLateralLanePosition(self, sumo_id: str) -> float:
        return 0.0

    def getRoute(self, sumo_id: str) -> list[str]:
        return list(self.route)

    def getRouteIndex(self, sumo_id: str) -> int:
        # On a junction's internal lane, still the edge before it.
        edge = self.lane.lstrip(":").split("_")[0]
        return {"a": 0, "j1": 0, "b": 1, "j2": 1, "c": 2}[edge]


def _on_straight_road(lane: str, position: float) -> Any:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    road = _StraightRoad()
    road.lane, road.position = lane, position
    backend._net = road
    backend._traci = SimpleNamespace(vehicle=road)
    return backend


@pytest.mark.skipif(
    importlib.util.find_spec("sumolib") is None, reason="sumolib is not installed"
)
@pytest.mark.parametrize(
    ("lane", "position", "distance", "x"),
    [
        # From inside the first junction, on past road b to road c (#4372):
        # SUMO's route index there is still road a's.
        (":j1_0_0", 1.0, 15.0, 26.0),
        (":j1_0_0", 0.0, 20.0, 30.0),
        # From inside the last junction, along the last road, to its end.
        (":j2_0_0", 1.0, 5.0, 28.0),
        (":j2_0_0", 1.0, 50.0, 33.5),
        # From the roads, as before.
        ("a_0", 2.0, 5.0, 7.0),
        ("a_0", 2.0, 19.0, 21.0),
        ("b_0", 3.0, 13.0, 28.0),
        ("c_0", 1.0, 5.0, 30.0),
    ],
)
def test_the_lookahead_goes_on_along_the_route_from_inside_a_junction(
    lane: str, position: float, distance: float, x: float
) -> None:
    """#4372: inside a junction SUMO's route index is still the edge before
    it, and the look-ahead (the point steered at, the guard's path) stopped
    at the end of the edge after the junction."""
    backend = _on_straight_road(lane, position)
    point = backend._lookahead(lane, distance)
    assert point is not None
    assert point == pytest.approx((x, 0.0))


class _JunctionVehicles:
    """The traci vehicle domain of one vehicle standing in a junction behind
    a published foe standing across its way."""

    def __init__(self, *, ego_yields: bool = True) -> None:
        self.speed_mode = {"v0": 31}
        self.lane_change_mode = {"v0": 1621}
        self.lane = {"v0": ":J1_0_0"}
        self.speed = {"v0": 0.0, "foe": 0.0}
        self.ego_yields = ego_yields

    def getSpeedMode(self, sumo_id: str) -> int:
        return self.speed_mode[sumo_id]

    def getLaneChangeMode(self, sumo_id: str) -> int:
        return self.lane_change_mode[sumo_id]

    def setSpeedMode(self, sumo_id: str, mode: int) -> None:
        self.speed_mode[sumo_id] = mode

    def setLaneChangeMode(self, sumo_id: str, mode: int) -> None:
        self.lane_change_mode[sumo_id] = mode

    def getLaneID(self, sumo_id: str) -> str:
        return self.lane[sumo_id]

    def getSpeed(self, sumo_id: str) -> float:
        return self.speed[sumo_id]

    def getJunctionFoes(self, sumo_id: str, distance: float) -> list[Any]:
        # SUMO's tuple: (foeId, egoDist, foeDist, egoExitDist, foeExitDist,
        # egoLane, foeLane, egoResponse, foeResponse); egoResponse is True
        # when v0 must give way to the foe.
        return [
            (
                "foe",
                2.0,
                3.0,
                12.0,
                13.0,
                self.lane[sumo_id],
                ":J1_4_0",
                self.ego_yields,
                not self.ego_yields,
            )
        ]

    def setColor(self, sumo_id: str, color: Any) -> None:
        pass

    def setSpeed(self, sumo_id: str, speed: float) -> None:
        pass


def test_a_vehicle_released_while_unstuck_resumes_with_its_own_speed_mode() -> None:
    """Released while going on through a junction disregarding the right of
    way, a vehicle resumes with the speed mode it had before, not that one."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    vehicles = _JunctionVehicles()
    backend._traci = SimpleNamespace(vehicle=vehicles)
    backend._running = True
    actor = SimpleNamespace(id=7, attributes={}, disable_constant_velocity=lambda: None)
    entity = SimpleNamespace(actor=actor, role_name="npc")
    backend._driven["v0"] = entity
    backend._external["foe"] = object()
    backend._unstick_junctions(0.0)
    backend._unstick_junctions(3.0)
    assert vehicles.speed_mode["v0"] != 31  # going on through
    assert "v0" in backend._unstuck

    backend.release(entity, None)
    assert "v0" not in backend._unstuck
    published = vehicles.speed_mode["v0"]
    vehicles.lane["v0"] = "E2_0"  # CARLA drives it out of the junction
    backend._unstick_junctions(4.0)
    assert vehicles.speed_mode["v0"] == published  # left as CARLA's

    vehicles.speed["v0"] = 5.0
    backend.resume(entity, None)
    backend._unstick_junctions(5.0)
    assert vehicles.speed_mode["v0"] == 31
    assert backend._unstuck == {}


def test_a_vehicle_released_without_its_actor_while_unstuck_gets_its_mode_back() -> (
    None
):
    """Released before its actor is there, an unstuck vehicle is not handed
    over: _unstick_junctions still gives it its own speed mode back once out
    of the junction, rather than leave it disregarding the right of way."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    vehicles = _JunctionVehicles()
    backend._traci = SimpleNamespace(vehicle=vehicles)
    backend._running = True
    entity = SimpleNamespace(actor=None, role_name="npc")
    backend._driven["v0"] = entity
    backend._external["foe"] = object()
    backend._unstick_junctions(0.0)
    backend._unstick_junctions(3.0)
    assert "v0" in backend._unstuck
    backend._id_of = lambda e: "v0"  # type: ignore[method-assign,assignment]

    backend.release(entity, None)
    vehicles.lane["v0"] = "E2_0"
    backend._unstick_junctions(4.0)
    assert vehicles.speed_mode["v0"] == 31
    assert backend._unstuck == {}


def _junction_backend(vehicles: _JunctionVehicles) -> Any:
    """A backend driving v0, with the scenario's vehicle "foe" published."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    backend._traci = SimpleNamespace(vehicle=vehicles)
    backend._running = True
    backend._driven["v0"] = SimpleNamespace(actor=None, role_name="npc")
    backend._external["foe"] = object()
    return backend


def test_a_vehicle_giving_way_to_a_standing_published_foe_goes_on_through() -> None:
    """Standing 2 s in the junction, giving way to a published vehicle that
    stands across its way (SUMO's egoResponse), a vehicle goes on through it
    disregarding the right of way (#2734)."""
    vehicles = _JunctionVehicles(ego_yields=True)
    backend = _junction_backend(vehicles)
    backend._unstick_junctions(0.0)
    assert "v0" not in backend._unstuck  # not 2 s yet
    backend._unstick_junctions(3.0)
    assert backend._unstuck == {"v0": 31}
    assert vehicles.speed_mode["v0"] == (31 | 32) & ~8  # disregarding it


def test_a_vehicle_with_the_right_of_way_held_by_a_standing_foe_goes_on() -> None:
    """A vehicle whose foe gives way to it (SUMO's foeResponse) has the right
    of way, yet SUMO holds it in the junction behind that foe when it stands
    across its path: published and standing, it goes on through too
    (#2734)."""
    vehicles = _JunctionVehicles(ego_yields=False)
    backend = _junction_backend(vehicles)
    backend._unstick_junctions(0.0)
    backend._unstick_junctions(3.0)
    assert backend._unstuck == {"v0": 31}
    assert vehicles.speed_mode["v0"] == (31 | 32) & ~8


def test_a_vehicle_held_by_a_moving_published_foe_is_not_unstuck() -> None:
    """A published foe that is still moving gets out of the way: the vehicle
    it holds keeps its speed mode."""
    vehicles = _JunctionVehicles(ego_yields=False)
    vehicles.speed["foe"] = 3.0
    backend = _junction_backend(vehicles)
    backend._unstick_junctions(0.0)
    backend._unstick_junctions(3.0)
    assert backend._unstuck == {}
    assert vehicles.speed_mode["v0"] == 31


def test_a_vehicle_standing_off_the_junction_is_not_unstuck() -> None:
    """Standing on a road lane -- at its stop line, not in the junction -- a
    vehicle is left to give way, even to a standing published foe (#2734)."""
    vehicles = _JunctionVehicles(ego_yields=True)
    vehicles.lane["v0"] = "E1_0"
    backend = _junction_backend(vehicles)
    backend._unstick_junctions(0.0)
    backend._unstick_junctions(3.0)
    assert backend._unstuck == {}
    assert vehicles.speed_mode["v0"] == 31


def test_an_arrived_bicycle_drops_its_blueprint() -> None:
    """A bicycle that left SUMO for good forgets the blueprint drawn for its
    mirror; one the mesoscopic model holds keeps it, to come back as the
    same bicycle, and so does a car's background blueprint (#2734)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    backend._traci = SimpleNamespace(
        simulation=SimpleNamespace(getArrivedIDList=lambda: ["b0", "b1", "c0"])
    )
    backend._vclasses = {"b0": "bicycle", "b1": "bicycle", "c0": "passenger"}
    backend._blueprints = {
        "b0": "vehicle.bh.crossbike",
        "b1": "vehicle.bh.crossbike",
        "c0": "vehicle.tesla.model3",
    }
    backend._meso = {"b1"}  # type: ignore[assignment]
    backend._forget_arrived()
    assert backend._blueprints == {
        "b1": "vehicle.bh.crossbike",
        "c0": "vehicle.tesla.model3",
    }
    assert backend._vclasses == {}


@needs_sumo
def test_sumo_junction_foes_on_a_priority_cross(tmp_path: Path) -> None:
    """SUMO's getJunctionFoes gives egoResponse (the second to last item)
    True for the vehicle that must give way, as _unstick_junctions reads it
    (#2734): on a priority cross, the minor road's vehicle, not the major's.
    And a major road vehicle with the right of way stands in the junction
    behind a minor road vehicle stopped across its path (foeResponse True)
    until its speed mode disregards the right of way."""
    import sumolib
    import traci

    (tmp_path / "x.nod.xml").write_text(
        '<nodes><node id="C" x="0" y="0" type="priority"/>'
        '<node id="W" x="-200" y="0"/><node id="E" x="200" y="0"/>'
        '<node id="S" x="0" y="-200"/><node id="N" x="0" y="200"/></nodes>'
    )
    (tmp_path / "x.edg.xml").write_text(
        "<edges>"
        + "".join(
            f'<edge id="{e}" from="{e[0]}" to="{e[1]}" priority="{p}" '
            'numLanes="1" speed="13.9"/>'
            for e, p in (("WC", 2), ("CE", 2), ("SC", 1), ("CN", 1))
        )
        + "</edges>"
    )
    net = tmp_path / "x.net.xml"
    subprocess.run(
        [
            sumolib.checkBinary("netconvert"),
            "-n",
            str(tmp_path / "x.nod.xml"),
            "-e",
            str(tmp_path / "x.edg.xml"),
            "-o",
            str(net),
            "--no-turnarounds",
        ],
        check=True,
        capture_output=True,
    )
    label = f"foes-{tmp_path.name}"
    traci.start(
        [sumolib.checkBinary("sumo"), "-n", str(net), "--no-step-log", "true"],
        label=label,
    )
    conn = traci.getConnection(label)
    try:
        conn.route.add("maj", ["WC", "CE"])
        conn.route.add("min", ["SC", "CN"])
        conn.vehicle.add("major", "maj", departPos="150", departSpeed="10")
        conn.vehicle.add("minor", "min", departPos="150", departSpeed="10")
        minor: Any = ()
        major: Any = ()
        for _ in range(40):
            conn.simulationStep()
            if {"major", "minor"} <= set(conn.vehicle.getIDList()):
                minor = conn.vehicle.getJunctionFoes("minor", 100.0)
                major = conn.vehicle.getJunctionFoes("major", 100.0)
                if minor:
                    break
        conn.vehicle.remove("major")
        conn.vehicle.remove("minor")
        # A minor road vehicle stops across the junction; the major road's
        # comes up behind it.
        conn.vehicle.add("blocker", "min", departPos="185", departSpeed="5")
        conn.vehicle.add("held", "maj", departPos="120", departSpeed="10")
        stopped = False
        for _ in range(30):
            conn.simulationStep()
            ids = set(conn.vehicle.getIDList())
            if (
                not stopped
                and "blocker" in ids
                and conn.vehicle.getLaneID("blocker").startswith(":")
            ):
                conn.vehicle.setSpeedMode("blocker", 0)
                conn.vehicle.setSpeed("blocker", 0.0)
                stopped = True
        held_lane = conn.vehicle.getLaneID("held")
        held_speed = conn.vehicle.getSpeed("held")
        held = conn.vehicle.getJunctionFoes("held", 30.0)
        mode = conn.vehicle.getSpeedMode("held")
        conn.vehicle.setSpeedMode("held", (mode | 32) & ~8)
        for _ in range(10):
            conn.simulationStep()
        released_lane = conn.vehicle.getLaneID("held")
    finally:
        conn.close()
    assert [(f[0], f[-2], f[-1]) for f in minor] == [("major", True, False)]
    assert [(f[0], f[-2], f[-1]) for f in major] == [("minor", False, True)]
    assert stopped
    assert held_lane.startswith(":")  # in the junction
    assert held_speed < 0.1
    assert [(f[0], f[-2], f[-1]) for f in held] == [("blocker", False, True)]
    assert not released_lane.startswith(":")  # through it


@needs_sumo
def test_manoeuvres_become_sumo_commands(crossroads: Path, tmp_path: Path) -> None:
    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    entity = backend._driven[next(iter(backend._driven))]
    sumo_id = next(iter(backend._driven))
    try:
        backend.tick(world, 0.0)
        lane = backend._traci.vehicle.getLaneIndex(sumo_id)
        assert lane == 0  # the kerb lane
        backend.change_lane(entity, world, LaneChangeDirection.LEFT)
        assert not backend.lane_change_finished(entity, world)
        for i in range(100):
            backend.tick(world, i * 0.05)
            if backend.lane_change_finished(entity, world):
                break
        assert backend.lane_change_finished(entity, world)
        assert backend._traci.vehicle.getLaneIndex(sumo_id) == 1
        # SUMO eases the heading back over a second, and the centre follows.
        for i in range(30):
            backend.tick(world, i * 0.05)
        assert npc.transform.location.y == pytest.approx(1.75, abs=0.3)

        backend.set_desired_speed(entity, world, 18.0)
        for i in range(60):
            backend.tick(world, i * 0.05)
        assert backend._traci.vehicle.getSpeed(sumo_id) == pytest.approx(5.0, abs=0.1)

        backend.turn_at_junction(entity, world, TurnDirection.LEFT)
        route = backend._traci.vehicle.getRoute(sumo_id)
        # From the west arm, left is OpenDRIVE's north arm (3), outbound.
        assert list(route[:2]) == ["0.fwd", "3.bwd"]
    finally:
        backend.close()


def test_a_lane_step_counts_from_the_kerb_the_network_drives_by() -> None:
    from autoware_carla_scenario.traffic.sumo.geometry import _lane_step

    # Right-hand traffic: lane 0 is the right kerb's, left is up.
    assert _lane_step(LaneChangeDirection.LEFT) == 1
    assert _lane_step(LaneChangeDirection.RIGHT) == -1
    # Left-hand traffic: lane 0 is the left kerb's, left is down (#2637).
    assert _lane_step(LaneChangeDirection.LEFT, lefthand=True) == -1
    assert _lane_step(LaneChangeDirection.RIGHT, lefthand=True) == 1


@needs_sumo
def test_a_network_says_whether_it_drives_on_the_left(
    crossroads: Path, left_hand_crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.sumo.network import build_network
    from autoware_carla_scenario.traffic.sumo.options import _net_lefthand

    for xodr, lefthand in ((crossroads, False), (left_hand_crossroads, True)):
        network = build_network(xodr.read_text(), tmp_path / "cache")
        # netconvert's header comment names <lefthand> either way.
        assert _net_lefthand(network.net_file) is lefthand


@needs_sumo
def test_a_network_offset_is_read_past_netconverts_header(tmp_path: Path) -> None:
    """#2637: the header comment netconvert writes (``<edge-files .../>``
    among its configuration) ended the search for ``netOffset`` before the
    network's ``<location>``: a ``net_path`` network with an offset was read
    as having none, and every vehicle was put that far off."""
    import subprocess

    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.traffic.sumo.options import _net_offset

    (tmp_path / "net.nod.xml").write_text(
        '<nodes><node id="a" x="1000.0" y="2000.0"/>'
        '<node id="b" x="1100.0" y="2000.0"/></nodes>\n'
    )
    (tmp_path / "net.edg.xml").write_text(
        '<edges><edge id="ab" from="a" to="b" numLanes="1"/></edges>\n'
    )
    subprocess.run(
        [
            network_module._binary("netconvert"),
            "--node-files",
            "net.nod.xml",
            "--edge-files",
            "net.edg.xml",
            "--output-file",
            "net.net.xml",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    text = (tmp_path / "net.net.xml").read_text()
    assert '<edge-files value="net.edg.xml"/>' in text  # in the header comment
    assert 'netOffset="-1000.00,-2000.00"' in text
    assert _net_offset(tmp_path / "net.net.xml") == (-1000.0, -2000.0)


@needs_sumo
@pytest.mark.parametrize(
    ("sublane", "length_m"), [(True, 0.0), (True, 30.0), (False, 0.0)]
)
def test_a_lane_change_on_a_left_hand_map_goes_the_way_asked(
    left_hand_crossroads: Path, tmp_path: Path, sublane: bool, length_m: float
) -> None:
    """#2637: a right-hand network's lane step moved a vehicle asked to go
    right onto the lane left of it -- here, off the road, so it stayed put."""
    options: dict[str, Any] = {} if sublane else {"lateral_resolution_m": None}
    backend, world, npc, _ego = _prepared(
        left_hand_crossroads,
        tmp_path,
        npc_at=(-80.0, -5.25),
        ego_at=(-110.0, -1.75),
        **options,
    )
    sumo_id = next(iter(backend._driven))
    entity = backend._driven[sumo_id]
    try:
        backend.tick(world, 0.0)
        assert backend._traci.vehicle.getLaneIndex(sumo_id) == 0  # the left kerb's
        backend.change_lane(entity, world, LaneChangeDirection.RIGHT, 0.0, length_m)
        ticks = 0
        while ticks < 200 and not backend.lane_change_finished(entity, world):
            ticks += 1
            backend.tick(world, ticks * 0.05)
        assert backend.lane_change_finished(entity, world)
        assert backend._traci.vehicle.getLaneIndex(sumo_id) == 1
        for i in range(30):
            backend.tick(world, i * 0.05)
        # To the driver's right, towards the centre line, in CARLA.
        assert npc.transform.location.y == pytest.approx(-1.75, abs=0.3)
    finally:
        backend.close()


@needs_sumo
def test_a_stretched_lane_change_on_a_left_hand_map_aims_and_looks_its_way(
    left_hand_crossroads: Path, tmp_path: Path
) -> None:
    """#2637: a left-hand network's lateral position is positive to the
    right; read as to the left, the point a car is steered at was off to the
    wrong side, and the car ahead on the lane it goes to was not seen."""
    import math

    backend, world, _npc, _ego = _prepared(
        left_hand_crossroads,
        tmp_path,
        npc_at=(-80.0, -5.25),
        # Standing on the lane the NPC goes to, 25 m ahead of it.
        ego_at=(-55.0, -1.75),
    )
    sumo_id = next(iter(backend._driven))
    entity = backend._driven[sumo_id]
    vehicle = backend._traci.vehicle
    try:
        backend.tick(world, 0.0)
        backend.change_lane(entity, world, LaneChangeDirection.RIGHT, 0.0, 40.0)
        slowed = False
        across = 0.0
        for i in range(60):
            backend.tick(world, i * 0.05)
            request = backend._lane_change_requests.get(sumo_id)
            slowed = slowed or (request is not None and request.slowed)
            lateral = float(vehicle.getLateralLanePosition(sumo_id))
            if abs(lateral) > 0.2:
                aim = backend._lookahead(sumo_id, 0.0)
                assert aim is not None
                assert math.dist(aim, vehicle.getPosition(sumo_id)) < 0.05
                across = max(across, abs(lateral))
        assert across > 0.2  # it did get under way
        assert slowed  # for the ego ahead on the lane it goes to
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize("sublane", [False, True])
def test_a_lane_change_takes_as_long_as_its_lateral_speed_allows(
    crossroads: Path, tmp_path: Path, sublane: bool
) -> None:
    from autoware_carla_scenario.traffic.parameters import VehicleParameters

    options: dict[str, Any] = {} if sublane else {"lateral_resolution_m": None}
    backend, world, _npc, _ego = _prepared(
        crossroads,
        tmp_path,
        vehicles=VehicleParameters(max_lateral_speed_mps=0.5),
        **options,
    )
    entity = backend._driven[next(iter(backend._driven))]
    try:
        backend.tick(world, 0.0)
        backend.change_lane(entity, world, LaneChangeDirection.LEFT)
        ticks = 0
        while ticks < 400 and not backend.lane_change_finished(entity, world):
            ticks += 1
            backend.tick(world, ticks * 0.05)
        assert backend.lane_change_finished(entity, world)
        # 3.5 m across at no more than 0.5 m/s: some 7 s, not the 3 s default.
        assert ticks * 0.05 > 5.0
    finally:
        backend.close()


@needs_sumo
def test_a_construction_zone_closes_and_reopens_the_lane(
    crossroads: Path, tmp_path: Path
) -> None:
    """TeraSim's full-lane construction zone: setDisallowed, then the lane's
    own permissions back (#402)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        lane = backend.close_lane(world, _carla_transform(-60.0, 5.25, 0.0))
        assert lane is not None
        assert "passenger" in tc.lane.getDisallowed(lane)
        # Asked again for the same lane: the one closure.
        assert backend.close_lane(world, _carla_transform(-58.0, 5.25, 0.0)) == lane
        # The lane beside stays open: a closed lane is still matched as itself.
        assert "passenger" not in tc.lane.getDisallowed("0.fwd_1")
        # Two closures, so two reopens (#1294): the first leaves it closed.
        backend.reopen_lane(world, lane)
        assert "passenger" in tc.lane.getDisallowed(lane)
        backend.reopen_lane(world, lane)
        assert "passenger" not in tc.lane.getDisallowed(lane)
        backend.reopen_lane(world, lane)  # and saying it again is harmless
    finally:
        backend.close()


@needs_sumo
def test_a_construction_zone_reopens_a_lane_open_to_every_class(
    crossroads: Path, tmp_path: Path
) -> None:
    """A lane with no allow or disallow attribute (netgenerate's, most user
    nets') lists no allowed class: reopening it must not close it to
    everything for the rest of the run (#1533)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        lane = "0.fwd_0"
        tc.lane.setAllowed(lane, ["all"])
        assert tuple(tc.lane.getAllowed(lane)) == ()
        assert tuple(tc.lane.getDisallowed(lane)) == ()
        assert backend.close_lane(world, _carla_transform(-60.0, 5.25, 0.0)) == lane
        assert "passenger" in tc.lane.getDisallowed(lane)
        backend.reopen_lane(world, lane)
        assert tuple(tc.lane.getAllowed(lane)) == ()
        assert tuple(tc.lane.getDisallowed(lane)) == ()
    finally:
        backend.close()


@needs_sumo
def test_a_construction_zone_reopens_a_lane_to_exactly_its_allow_list(
    crossroads: Path, tmp_path: Path
) -> None:
    """A lane with an allow list gets exactly that list back (#1533)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        lane = "0.fwd_0"
        tc.lane.setAllowed(lane, ["passenger", "bus"])
        before = (tc.lane.getAllowed(lane), tc.lane.getDisallowed(lane))
        assert backend.close_lane(world, _carla_transform(-60.0, 5.25, 0.0)) == lane
        backend.reopen_lane(world, lane)
        assert (tc.lane.getAllowed(lane), tc.lane.getDisallowed(lane)) == before
        assert set(tc.lane.getAllowed(lane)) == {"passenger", "bus"}
    finally:
        backend.close()


class _LaneTraci:
    """The TraCI calls close_lane / reopen_lane make, on one lane, with
    SUMO's permissions: getAllowed() lists nothing on a lane open to every
    class, and setAllowed(lane, []) closes it to everything (#1533)."""

    CLASSES = ("passenger", "truck", "bus", "pedestrian")

    def __init__(self) -> None:
        self.allowed = {"0.fwd_0": ["passenger", "truck"]}
        self.restored: list[list[str]] = []
        self.simulation = SimpleNamespace(
            convertRoad=lambda x, y, geo, vclass: ("0.fwd", 0.0, 0)
        )
        self.lane = self

    def getAllowed(self, lane: str) -> list[str]:
        allowed = self.allowed[lane]
        return [] if sorted(allowed) == sorted(self.CLASSES) else list(allowed)

    def getDisallowed(self, lane: str) -> list[str]:
        return [c for c in self.CLASSES if c not in self.allowed[lane]]

    def setDisallowed(self, lane: str, classes: list[str]) -> None:
        if "all" in classes:
            self.allowed[lane] = []
            return
        self.allowed[lane] = [c for c in self.CLASSES if c not in classes]
        self.restored.append(list(self.allowed[lane]))

    def setAllowed(self, lane: str, classes: list[str]) -> None:
        self.allowed[lane] = list(classes)
        self.restored.append(list(classes))


def _lane_backend() -> tuple[Any, _LaneTraci]:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    traci = _LaneTraci()
    backend._running = True
    backend._traci = traci
    backend._offset = (0.0, 0.0)
    return backend, traci


def _lane_transform(x: float) -> Any:
    return SimpleNamespace(
        location=SimpleNamespace(x=x, y=5.25, z=0.0),
        rotation=SimpleNamespace(yaw=0.0),
    )


def test_a_lane_two_zones_close_stays_closed_until_both_reopen() -> None:
    """Clearing the first of two zones on one lane must not open it under the
    second (#1294)."""
    backend, traci = _lane_backend()
    first = backend.close_lane(None, _lane_transform(-60.0))
    second = backend.close_lane(None, _lane_transform(-20.0))
    assert first == second == "0.fwd_0"
    assert traci.allowed["0.fwd_0"] == []
    backend.reopen_lane(None, first)
    assert traci.allowed["0.fwd_0"] == []
    assert traci.restored == []
    backend.reopen_lane(None, second)
    # The permissions from before the first closure, restored once.
    assert traci.allowed["0.fwd_0"] == ["passenger", "truck"]
    assert traci.restored == [["passenger", "truck"]]
    # A reopen of a lane no longer closed, or never closed, does nothing.
    backend.reopen_lane(None, first)
    backend.reopen_lane(None, "1.fwd_0")
    assert traci.restored == [["passenger", "truck"]]


def test_a_lane_open_to_every_class_reopens_to_every_class() -> None:
    """SUMO lists no allowed class on a lane open to every class: reopening it
    restores what it disallowed (nothing), not an empty allow list (#1533)."""
    backend, traci = _lane_backend()
    traci.allowed["0.fwd_0"] = list(_LaneTraci.CLASSES)
    lane = backend.close_lane(None, _lane_transform(-60.0))
    assert traci.allowed["0.fwd_0"] == []
    backend.reopen_lane(None, lane)
    assert traci.allowed["0.fwd_0"] == list(_LaneTraci.CLASSES)


def test_a_construction_zone_cleared_first_leaves_the_other_closed() -> None:
    """Two ConstructionZoneActions on one SUMO lane: the one cleared first
    does not reopen the lane under the one still standing (#1294)."""
    from autoware_carla_scenario.actions.construction_zone import (
        ConstructionZoneAction,
    )

    backend, traci = _lane_backend()
    zones = [
        ConstructionZoneAction(1, 0.0, 30.0, end_time=10.0, label="A"),
        ConstructionZoneAction(1, 40.0, 80.0, label="B"),
    ]
    for zone, x in zip(zones, (-60.0, -20.0)):
        zone._backend = backend
        zone._closed.append(backend.close_lane(None, _lane_transform(x)))
    zones[0]._reopen(None)
    assert traci.allowed["0.fwd_0"] == []
    zones[1]._reopen(None)
    assert traci.allowed["0.fwd_0"] == ["passenger", "truck"]
    assert traci.restored == [["passenger", "truck"]]


def test_closing_the_backend_forgets_its_lane_closures() -> None:
    backend, traci = _lane_backend()
    backend.close_lane(None, _lane_transform(-60.0))
    backend.close_lane(None, _lane_transform(-20.0))
    backend.close()
    assert backend._closed_lanes == {}
    # The next run closes the lane afresh, and one reopen opens it.
    backend._running = True
    backend._traci = traci
    traci.allowed["0.fwd_0"] = ["passenger"]
    lane = backend.close_lane(None, _lane_transform(-60.0))
    backend.reopen_lane(None, lane)
    assert traci.allowed["0.fwd_0"] == ["passenger"]


class _LaneChangeTraci:
    """The TraCI calls a lane change asked for after some driving makes, and
    the lane-change mode it sets and gives back (#2430)."""

    def __init__(self) -> None:
        self.modes: list[int] = []
        self.vehicle = self

    def getDistance(self, sumo_id: str) -> float:
        return 0.0

    def getLaneChangeMode(self, sumo_id: str) -> int:
        return 1621

    def setLaneChangeMode(self, sumo_id: str, mode: int) -> None:
        self.modes.append(mode)


def _lane_change_backend() -> tuple[Any, _LaneChangeTraci, Any]:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    traci = _LaneChangeTraci()
    backend._running = True
    backend._traci = traci
    entity = SimpleNamespace(actor=None)
    backend._driven["veh0"] = entity
    return backend, traci, entity


def test_a_cancelled_lane_change_is_dropped_and_its_mode_given_back() -> None:
    backend, traci, entity = _lane_change_backend()
    backend.change_lane(entity, None, LaneChangeDirection.LEFT, 20.0, 0.0)
    assert "veh0" in backend._lane_change_requests
    backend.cancel_lane_change(entity, None)
    assert backend._lane_change_requests == {}
    assert traci.modes[-1] == 1621
    # Again, or for a vehicle with none asked for: nothing to do.
    modes = list(traci.modes)
    backend.cancel_lane_change(entity, None)
    backend.cancel_lane_change(SimpleNamespace(actor=None), None)
    assert traci.modes == modes


class _ReleasedLaneChangeTraci:
    """The TraCI calls a lane change, a release mid-way and a resume make, on
    one vehicle on lane 0 of a two-lane edge (#4203)."""

    OWN_LANE_CHANGE_MODE = 1621
    OWN_SPEED_MODE = 31
    OWN_MAX_LATERAL_SPEED = 1.0

    def __init__(self) -> None:
        self.vehicle = self
        self.lane = self
        self.edge = self
        self.speed_mode = self.OWN_SPEED_MODE
        self.lane_change_mode = self.OWN_LANE_CHANGE_MODE
        self.max_lateral_speed = self.OWN_MAX_LATERAL_SPEED
        self.lateral_accel = "1.5"
        self.distance = 0.0
        self.speeds: list[float] = []
        self.sublane_moves: list[float] = []
        self.lane_changes: list[int] = []

    def getIDList(self) -> list[str]:
        # Published, the released vehicle stays in SUMO.
        return ["veh0"]

    def getTeleportingIDList(self) -> list[str]:
        return []

    def getDistance(self, sumo_id: str) -> float:
        return self.distance

    def getSpeedMode(self, sumo_id: str) -> int:
        return self.speed_mode

    def setSpeedMode(self, sumo_id: str, mode: int) -> None:
        self.speed_mode = mode

    def getLaneChangeMode(self, sumo_id: str) -> int:
        return self.lane_change_mode

    def setLaneChangeMode(self, sumo_id: str, mode: int) -> None:
        self.lane_change_mode = mode

    def getMaxSpeedLat(self, sumo_id: str) -> float:
        return self.max_lateral_speed

    def setMaxSpeedLat(self, sumo_id: str, speed: float) -> None:
        self.max_lateral_speed = speed

    def getParameter(self, sumo_id: str, key: str) -> str:
        return self.lateral_accel

    def setParameter(self, sumo_id: str, key: str, value: str) -> None:
        self.lateral_accel = value

    def getLaneIndex(self, sumo_id: str) -> int:
        return 0

    def getRoadID(self, sumo_id: str) -> str:
        return "E0"

    def getLaneID(self, sumo_id: str) -> str:
        return "E0_0"

    def getLaneNumber(self, edge_id: str) -> int:
        return 2

    def getVehicleClass(self, sumo_id: str) -> str:
        return "passenger"

    def getChangePermissions(self, lane_id: str, step: int) -> list[str]:
        return ["passenger"]

    def getWidth(self, lane_id: str) -> float:
        return 3.5

    def getLateralLanePosition(self, sumo_id: str) -> float:
        return 0.0

    def changeSublane(self, sumo_id: str, lateral: float) -> None:
        self.sublane_moves.append(lateral)

    def changeLane(self, sumo_id: str, lane: int, duration: float) -> None:
        self.lane_changes.append(lane)

    def setSpeed(self, sumo_id: str, speed: float) -> None:
        self.speeds.append(speed)

    def setColor(self, sumo_id: str, color: Any) -> None:
        pass


@needs_sumo
@pytest.mark.parametrize(
    ("left_hand", "direction", "start_after_m", "lane_change_length_m"),
    [
        (False, LaneChangeDirection.RIGHT, 0.0, 0.0),
        (False, LaneChangeDirection.RIGHT, 0.0, 30.0),
        (False, LaneChangeDirection.RIGHT, 10.0, 0.0),
        (False, LaneChangeDirection.RIGHT, 10.0, 30.0),
        # The kerb lane is SUMO's lane 0 either way; the left one here.
        (True, LaneChangeDirection.LEFT, 0.0, 0.0),
        (True, LaneChangeDirection.LEFT, 0.0, 30.0),
    ],
    ids=[
        "at-once",
        "stretched",
        "delayed",
        "delayed-stretched",
        "left-hand-at-once",
        "left-hand-stretched",
    ],
)
def test_a_lane_change_to_no_lane_warns_and_aims_nowhere(
    crossroads: Path,
    left_hand_crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    left_hand: bool,
    direction: LaneChangeDirection,
    start_after_m: float,
    lane_change_length_m: float,
) -> None:
    """#4265: asked to change off the road's edge, a vehicle SUMO drives was
    sent ``changeLane`` to lane -1, which SUMO ignores, its target recorded
    as lane -1 and nothing said.  As on the TrafficManager, it now warns,
    asks SUMO for nothing and is aimed nowhere; a stretched request ends,
    its lane-change mode given back.  Like the TrafficManager's, the lane
    change never reads as finished (#2898)."""
    from autoware_carla_scenario.traffic.sumo import backend as backend_module

    network = left_hand_crossroads if left_hand else crossroads
    backend, world, _npc, _ego = _prepared(
        network,
        tmp_path,
        npc_at=(-80.0, -5.25) if left_hand else (-80.0, 5.25),
        ego_at=(-110.0, -1.75) if left_hand else (-110.0, 1.75),
    )
    sumo_id, entity = next(iter(backend._driven.items()))
    vehicle = backend._traci.vehicle
    asked: list[tuple[str, int]] = []
    sideways: list[str] = []
    change_lane = vehicle.changeLane
    change_sublane = vehicle.changeSublane

    def spy_change_lane(vehicle_id: str, lane: int, duration: float) -> None:
        asked.append((vehicle_id, lane))
        change_lane(vehicle_id, lane, duration)

    def spy_change_sublane(vehicle_id: str, lateral: float) -> None:
        sideways.append(vehicle_id)
        change_sublane(vehicle_id, lateral)

    monkeypatch.setattr(vehicle, "changeLane", spy_change_lane)
    monkeypatch.setattr(vehicle, "changeSublane", spy_change_sublane)
    try:
        backend.tick(world, 0.0)
        assert vehicle.getLaneIndex(sumo_id) == 0  # the kerb's
        mode = vehicle.getLaneChangeMode(sumo_id)
        with caplog.at_level("WARNING", logger=backend_module.__name__):
            backend.change_lane(
                entity, world, direction, start_after_m, lane_change_length_m
            )
            for i in range(160):
                backend.tick(world, (i + 1) * 0.05)
        wanted = f"SUMO: {sumo_id}: no lane {direction.value} to change into"
        assert [r.getMessage() for r in caplog.records].count(wanted) == 1
        assert not any("is not known" in r.getMessage() for r in caplog.records)
        assert sumo_id not in asked and sumo_id not in sideways
        assert sumo_id not in backend._lane_targets
        assert sumo_id not in backend._lane_change_requests
        assert vehicle.getLaneChangeMode(sumo_id) == mode
        assert vehicle.getLaneIndex(sumo_id) == 0
        assert not backend.lane_change_finished(entity, world)
    finally:
        backend.close()


@needs_sumo
def test_a_lane_change_to_no_lane_drops_the_last_ones_target(
    crossroads: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#4265: on the inner lane, settled from a change to the left, a vehicle
    asked to go left again has no lane to go to: it is aimed nowhere, as the
    TrafficManager's is, not still at the lane it is on, which would read as
    that change finished at once."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    vehicle = backend._traci.vehicle
    try:
        backend.tick(world, 0.0)
        with caplog.at_level("WARNING"):
            backend.change_lane(entity, world, LaneChangeDirection.LEFT)
            ticks = 0
            while ticks < 200 and not backend.lane_change_finished(entity, world):
                ticks += 1
                backend.tick(world, ticks * 0.05)
        # A lane that is there is still changed into, and nothing is said.
        assert backend.lane_change_finished(entity, world)
        assert vehicle.getLaneIndex(sumo_id) == 1
        assert not any("no lane" in r.getMessage() for r in caplog.records)
        with caplog.at_level("WARNING"):
            backend.change_lane(entity, world, LaneChangeDirection.LEFT)
        assert any(
            r.getMessage() == f"SUMO: {sumo_id}: no lane left to change into"
            for r in caplog.records
        )
        assert sumo_id not in backend._lane_targets
        assert not backend.lane_change_finished(entity, world)
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize(
    "direction", [LaneChangeDirection.LEFT, LaneChangeDirection.RIGHT]
)
def test_a_lane_change_asked_on_a_junction_looks_at_the_lanes_after_it(
    crossroads: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    direction: LaneChangeDirection,
) -> None:
    """#4265: on a junction's internal edge, which has one lane here, SUMO
    makes a lane change asked for at once on the edge the route goes on to.
    The lane the vehicle drives onto there has one to its left, so a change
    to the left is asked of SUMO and made there; it has none to its right,
    so one to the right is refused."""
    from autoware_carla_scenario.traffic.sumo import backend as backend_module

    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, npc_at=(-30.0, 5.25))
    sumo_id, entity = next(iter(backend._driven.items()))
    tc = backend._traci
    vehicle = tc.vehicle
    try:
        ticks = 0
        backend.tick(world, 0.0)
        while ticks < 400 and not vehicle.getRoadID(sumo_id).startswith(":"):
            ticks += 1
            backend.tick(world, ticks * 0.05)
        junction = vehicle.getRoadID(sumo_id)
        assert junction.startswith(":")
        assert tc.edge.getLaneNumber(junction) == 1
        following = vehicle.getRoute(sumo_id)[vehicle.getRouteIndex(sumo_id) + 1]
        assert tc.edge.getLaneNumber(following) == 2
        with caplog.at_level("WARNING", logger=backend_module.__name__):
            backend.change_lane(entity, world, direction)
        refused = any("no lane" in r.getMessage() for r in caplog.records)
        if direction is LaneChangeDirection.RIGHT:
            assert refused
            assert sumo_id not in backend._lane_targets
            return
        assert not refused
        assert backend._lane_targets[sumo_id] == 1
        for _ in range(200):
            ticks += 1
            backend.tick(world, ticks * 0.05)
            if vehicle.getLaneID(sumo_id) == f"{following}_1":
                break
        assert vehicle.getLaneID(sumo_id) == f"{following}_1"
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize(
    ("ab_lanes", "bc_lanes", "links", "from_lane", "direction", "to_lane"),
    [
        # A third lane on the left.
        (2, 3, ((0, 0), (1, 1)), 1, LaneChangeDirection.LEFT, 2),
        # A lane added on the right: a turn pocket, lane -1 here.
        (2, 3, ((0, 1), (1, 2)), 0, LaneChangeDirection.RIGHT, 0),
        # A road that narrows, every lane into its left one.
        (3, 2, ((0, 1), (1, 1), (2, 1)), 0, LaneChangeDirection.RIGHT, 0),
        # As many lanes, shifted to the left.
        (2, 2, ((0, 1),), 0, LaneChangeDirection.RIGHT, 0),
        # Nothing to the right anywhere ahead: refused.
        (2, 2, ((0, 0), (1, 1)), 0, LaneChangeDirection.RIGHT, None),
    ],
    ids=["added-left", "added-right", "narrowing", "shifted", "none-ahead"],
)
def test_a_lane_change_to_a_lane_the_road_ahead_has_is_still_asked_of_sumo(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    ab_lanes: int,
    bc_lanes: int,
    links: tuple[tuple[int, int], ...],
    from_lane: int,
    direction: LaneChangeDirection,
    to_lane: Optional[int],
) -> None:
    """#4265: SUMO compares a ``changeLane``'s lane index with the vehicle's
    at each step of the lane change, so a lane the edge it is on lacks is
    changed into past the junction, wherever the lane the vehicle drives
    onto there has one beside it that way.  Asked near the end of AB, the
    vehicle is still sent there, as before, and gets there; with no lane
    that way on any lane it can reach, it is refused."""
    import subprocess

    import libsumo
    import sumolib

    from autoware_carla_scenario.traffic.sumo import backend as backend_module
    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    (tmp_path / "net.nod.xml").write_text(
        '<nodes><node id="A" x="0.0" y="0.0"/><node id="B" x="100.0" y="0.0"/>'
        '<node id="C" x="300.0" y="0.0"/></nodes>\n'
    )
    (tmp_path / "net.edg.xml").write_text(
        f'<edges><edge id="AB" from="A" to="B" numLanes="{ab_lanes}" '
        'speed="13.89"/>'
        f'<edge id="BC" from="B" to="C" numLanes="{bc_lanes}" speed="13.89"/>'
        "</edges>\n"
    )
    (tmp_path / "net.con.xml").write_text(
        "<connections>"
        + "".join(
            f'<connection from="AB" to="BC" fromLane="{a}" toLane="{b}"/>'
            for a, b in links
        )
        + "</connections>\n"
    )
    subprocess.run(
        [
            network_module._binary("netconvert"),
            "--node-files",
            "net.nod.xml",
            "--edge-files",
            "net.edg.xml",
            "--connection-files",
            "net.con.xml",
            "--output-file",
            "net.net.xml",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "routes.rou.xml").write_text(
        '<routes><route id="r" edges="AB BC"/><vehicle id="veh0" route="r" '
        f'depart="0" departLane="{from_lane}" departPos="70" departSpeed="10"/>'
        "</routes>\n"
    )
    net_file = tmp_path / "net.net.xml"
    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    actor = SimpleNamespace(id=7, attributes={}, disable_constant_velocity=lambda: None)
    entity = SimpleNamespace(actor=actor, role_name="npc")
    libsumo.start(
        [
            "sumo",
            "--net-file",
            str(net_file),
            "--route-files",
            str(tmp_path / "routes.rou.xml"),
            "--step-length",
            "0.1",
            "--no-step-log",
            "--no-warnings",
        ]
    )
    try:
        backend._running = True
        backend._traci = libsumo
        backend._net = sumolib.net.readNet(str(net_file), withInternal=True)
        backend._driven["veh0"] = entity
        vehicle = libsumo.vehicle
        libsumo.simulationStep()
        vehicle.setLaneChangeMode("veh0", 256)  # none of its own
        while vehicle.getLanePosition("veh0") < 81.0:
            libsumo.simulationStep()
        assert vehicle.getLaneID("veh0") == f"AB_{from_lane}"
        # Its own lane, the junction's internal lane and the lane after it.
        reachable = backend._reachable_lanes("veh0")
        assert f"AB_{from_lane}" in reachable
        assert any(lane.startswith(":B_") for lane in reachable)
        assert {lane for lane in reachable if lane.startswith("BC_")} == {
            f"BC_{b}" for a, b in links if a == from_lane
        }
        with caplog.at_level("WARNING", logger=backend_module.__name__):
            backend.change_lane(entity, None, direction)
        refused = [
            r.getMessage() for r in caplog.records if "no lane" in r.getMessage()
        ]
        if to_lane is None:
            assert refused == [f"SUMO: veh0: no lane {direction.value} to change into"]
            assert "veh0" not in backend._lane_targets
            return
        assert refused == []
        # As before: SUMO's lane index, -1 for the right.
        step = 1 if direction is LaneChangeDirection.LEFT else -1
        assert backend._lane_targets["veh0"] == from_lane + step
        for _ in range(100):
            libsumo.simulationStep()
            if vehicle.getLaneID("veh0") == f"BC_{to_lane}":
                break
        assert vehicle.getLaneID("veh0") == f"BC_{to_lane}"
        if step > 0:
            for _ in range(100):
                libsumo.simulationStep()
                if backend.lane_change_finished(entity, None):
                    break
            assert backend.lane_change_finished(entity, None)
    finally:
        libsumo.close()


def _released_lane_change_backend() -> tuple[Any, _ReleasedLaneChangeTraci, Any]:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
    traci = _ReleasedLaneChangeTraci()
    backend._running = True
    backend._traci = traci
    actor = SimpleNamespace(id=7, attributes={}, disable_constant_velocity=lambda: None)
    entity = SimpleNamespace(actor=actor, role_name="npc")
    backend._driven["veh0"] = entity
    return backend, traci, entity


@pytest.mark.parametrize(
    ("start_after_m", "lane_change_length_m"),
    [(0.0, 20.0), (30.0, 0.0), (30.0, 20.0)],
    ids=["stretched", "delayed", "delayed-stretched"],
)
def test_a_vehicle_released_mid_lane_change_resumes_with_its_own_lane_changes(
    start_after_m: float, lane_change_length_m: float
) -> None:
    """Released while a lane change waits for its ``start_after_m`` or is
    stretched over its ``lane_change_length_m``, a vehicle has the lane
    change dropped, as cancel_lane_change drops it: it is not carried out on
    the vehicle CARLA drives, and resume() gives the vehicle its own
    lane-change mode back, not the one the lane change set (#4203)."""
    from autoware_carla_scenario.traffic.sumo.options import (
        _LANE_CHANGE_MODE_EXTERNAL,
    )

    backend, traci, entity = _released_lane_change_backend()
    backend.change_lane(
        entity, None, LaneChangeDirection.LEFT, start_after_m, lane_change_length_m
    )
    assert "veh0" in backend._lane_change_requests
    assert traci.lane_change_mode == _LANE_CHANGE_MODE_EXTERNAL
    if lane_change_length_m > 0.0 and start_after_m <= 0.0:
        assert traci.max_lateral_speed != traci.OWN_MAX_LATERAL_SPEED
        assert backend._lane_targets["veh0"] == 1
    # Held back for one ahead (_slow_for_way_ahead): given its own speed back.
    backend._lane_change_requests["veh0"].slowed = True

    backend.release(entity, None)
    assert traci.speeds == [-1.0]
    assert backend._lane_change_requests == {}
    assert "veh0" not in backend._lane_targets
    assert traci.max_lateral_speed == traci.OWN_MAX_LATERAL_SPEED
    assert traci.lateral_accel == "1.5"
    # Published: CARLA's lane changes, not SUMO's.
    assert traci.lane_change_mode == _LANE_CHANGE_MODE_EXTERNAL
    assert backend._handed[id(entity)] == (
        "veh0",
        traci.OWN_SPEED_MODE,
        traci.OWN_LANE_CHANGE_MODE,
    )
    # Driven far past where the lane change was to start and end: nothing
    # of it is carried out on the vehicle CARLA drives.
    traci.distance = 100.0
    backend._carry_out_lane_changes()
    assert traci.sublane_moves == [] and traci.lane_changes == []
    assert traci.lane_change_mode == _LANE_CHANGE_MODE_EXTERNAL

    backend.resume(entity, None)
    assert traci.lane_change_mode == traci.OWN_LANE_CHANGE_MODE
    assert traci.speed_mode == traci.OWN_SPEED_MODE
    assert backend._lane_change_requests == {}
    assert not backend.lane_change_finished(entity, None)


def test_a_vehicle_released_with_no_lane_change_pending_resumes_as_it_was() -> None:
    """Released with no lane change waiting nor stretched -- one asked for at
    once is SUMO's own -- a vehicle is handed over and back as before, its
    target lane kept."""
    from autoware_carla_scenario.traffic.sumo.options import (
        _LANE_CHANGE_MODE_EXTERNAL,
        _SPEED_MODE_EXTERNAL,
    )

    backend, traci, entity = _released_lane_change_backend()
    backend.change_lane(entity, None, LaneChangeDirection.LEFT, 0.0, 0.0)
    assert traci.lane_changes == [1]
    assert backend._lane_change_requests == {}
    speeds = list(traci.speeds)

    backend.release(entity, None)
    assert backend._lane_targets == {"veh0": 1}
    assert traci.speeds == speeds  # nothing given back
    assert traci.speed_mode == _SPEED_MODE_EXTERNAL
    assert traci.lane_change_mode == _LANE_CHANGE_MODE_EXTERNAL
    assert traci.max_lateral_speed == traci.OWN_MAX_LATERAL_SPEED

    backend.resume(entity, None)
    assert traci.lane_change_mode == traci.OWN_LANE_CHANGE_MODE
    assert traci.speed_mode == traci.OWN_SPEED_MODE
    assert backend._lane_targets == {"veh0": 1}


@needs_sumo
def test_ambient_traffic_is_mirrored_into_carla_and_cleaned_up(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, period_s=1.0, max_vehicles=3
    )
    try:
        for i in range(200):
            backend.tick(world, i * 0.05)
        alive = [a for a in world.spawned if not a.destroyed]
        assert 0 < len(alive) <= 3
        assert all(a.attributes["role_name"].startswith("sumo:") for a in alive)
        # The blueprint library is an RPC for every actor definition: fetched
        # on the ticks that spawn, at most one fetch each, not on every tick.
        assert 0 < world.library_fetches <= world.spawn_attempts
        assert (tmp_path / "out" / "sumo" / "ambient.rou.xml").is_file()
    finally:
        backend.close()
    assert all(a.destroyed for a in world.spawned)
    assert backend._ambient == {} and backend._driven == {}


@needs_sumo
def test_an_ambient_vehicle_can_be_taken_over_and_handed_back(
    crossroads: Path, tmp_path: Path
) -> None:
    """An adversity takes an ambient vehicle's mirror over (#417): SUMO stops
    following it, keeps it published from CARLA, and drives it again once
    handed back."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, period_s=1.0, max_vehicles=3
    )
    try:
        for i in range(200):
            backend.tick(world, i * 0.05)
        offered = backend.background_actors(world)
        assert offered and all(name.startswith("sumo:") for name in offered)
        name, actor = next(iter(offered.items()))
        sumo_id = name[len("sumo:") :]
        backend.release_actor(world, actor)
        assert sumo_id not in backend._ambient and backend._external[sumo_id] is actor
        assert name not in backend.background_actors(world)
        held = actor.transform.location.x
        for i in range(20):
            backend.tick(world, (200 + i) * 0.05)
        # Neither followed nor removed: the pose it has is CARLA's own.
        assert not actor.destroyed
        assert actor.transform.location.x == pytest.approx(held)
        backend.resume_actor(world, actor)
        assert sumo_id not in backend._external
        assert backend._ambient.get(sumo_id) is actor
        backend.resume_actor(world, actor)  # and saying it twice is harmless
    finally:
        backend.close()
    assert actor.destroyed


@needs_sumo
def test_a_taken_over_ambient_vehicle_is_cleaned_up_at_close(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, period_s=1.0, max_vehicles=3
    )
    try:
        for i in range(200):
            backend.tick(world, i * 0.05)
        _name, actor = next(iter(backend.background_actors(world).items()))
        backend.release_actor(world, actor)
    finally:
        backend.close()
    assert actor.destroyed and backend._handed_ambient == {}


@needs_sumo
def test_by_default_the_scenarios_vehicles_stay_with_the_traffic_manager(
    crossroads: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    backend, world, npc, ego = _prepared(
        crossroads, tmp_path, scenario_vehicles="traffic_manager"
    )
    entity = next(e for e in backend._entities if e.actor is npc)
    try:
        # Published into SUMO rather than driven by it; the TrafficManager
        # drives the NPC, and nothing on this side the ego Autoware drives.
        assert backend._driven == {} and len(backend._external) == 2
        assert npc.autopilot and not ego.autopilot
        npc.transform = _carla_transform(-60.0, 5.25, 0.0)
        backend.tick(world, 0.0)
        npc_id = next(i for i, a in backend._external.items() if a is npc)
        sx, _sy = backend._traci.vehicle.getPosition(npc_id)
        assert sx == pytest.approx(-60.0 + 2.3, abs=0.3)
        assert npc.constant_velocity is None
        # Its manoeuvres go to the TrafficManager (which has no client here,
        # and says so instead of raising).
        backend.change_lane(entity, world, LaneChangeDirection.LEFT)
        assert not backend.lane_change_finished(entity, world)
        assert backend.port == SumoBackendConfig().tm_port
    finally:
        backend.close()


class _Velocity:
    def __init__(self, x: float) -> None:
        self.x, self.y, self.z = x, 0.0, 0.0


@needs_sumo
def test_a_published_vehicle_keeps_its_speed_in_sumo_after_the_warm_up(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, npc, ego = _prepared(crossroads, tmp_path, warmup_s=2.0)
    ego_id = next(iter(backend._external))
    driven_id = next(iter(backend._driven))
    ego.get_velocity = lambda: _Velocity(5.0)  # type: ignore[method-assign]
    try:
        for i in range(30):
            loc = ego.transform.location
            ego.transform = _carla_transform(loc.x + 0.25, loc.y, 0.0)
            backend.tick(world, i * 0.05)
        # SUMO sees the published ego moving at its CARLA speed, and the
        # vehicle it drives was let go after the warm-up.
        assert backend._traci.vehicle.getSpeed(ego_id) == pytest.approx(5.0, abs=0.1)
        assert backend._traci.vehicle.getSpeed(driven_id) > 0.5
    finally:
        backend.close()


@needs_sumo
def test_sumo_traffic_stops_for_carlas_pedestrians_on_the_road(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, npc, _ego = _prepared(crossroads_with_sidewalks, tmp_path)
    sumo_id = next(iter(backend._driven))
    tc = backend._traci
    # Two pedestrians across both eastbound lanes, 30 m ahead of the NPC, on
    # the road and nowhere near a crossing.
    walkers = [
        _FakeActor(_carla_transform(-50.0, y, 90.0), type_id="walker.pedestrian.0001")
        for y in (1.75, 5.25)
    ]
    for walker in walkers:
        walker.bounding_box.extent = _Extent(0.2, 0.2)
    world.actors.extend(walkers)
    try:
        for i in range(300):
            backend.tick(world, i * 0.05)
        persons = sorted(tc.person.getIDList())
        assert persons == sorted(f"carla_walker{w.id}" for w in walkers)
        # On the road lanes, not moved onto the footway.
        lanes = {tc.person.getLaneID(p) for p in persons}
        assert len(lanes) == 2
        assert all(backend._net.getLane(lane).allows("passenger") for lane in lanes)
        assert tc.vehicle.getSpeed(sumo_id) == pytest.approx(0.0, abs=0.05)
        stopped_at = tc.vehicle.getPosition(sumo_id)[0]
        assert -60.0 < stopped_at < -50.0

        # Gone from CARLA, gone from SUMO -- and the road is free again.
        world.actors[:] = [a for a in world.actors if a not in walkers]
        for i in range(100):
            backend.tick(world, 15.0 + i * 0.05)
        assert tc.person.getIDList() == ()
        assert tc.vehicle.getPosition(sumo_id)[0] > stopped_at + 5.0
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_inside_a_junction_joins_sumo_on_a_road_lane(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    # Lane 0 of an edge with a footway is the footway: a vehicle placed from
    # inside the junction starts on the lane its junction lane leads to.
    backend, world, _npc, _ego = _prepared(crossroads_with_sidewalks, tmp_path)
    tc = backend._traci
    # Inside the junction, on the junction lane from arm 0's outer lane into
    # arm 1 (SUMO's front bumper at x = -5: CARLA's centre half a car behind).
    car = _FakeActor(_carla_transform(-7.3, 5.25, 0.0), "late")
    junction_edge, _, junction_lane = tc.simulation.convertRoad(
        -5.0, -5.25, False, "passenger"
    )
    assert junction_edge.startswith(":")
    target = tc.lane.getLinks(f"{junction_edge}_{junction_lane}")[0][0]
    try:
        assert backend._add_vehicle("late", car)
        backend.tick(world, 0.0)
        assert tc.vehicle.getLaneID("late") == target
        assert backend._net.getLane(target).allows("passenger")
    finally:
        backend.close()


@needs_sumo
def test_background_vehicles_are_sumo_traffic_mirrored_into_carla(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert handle is not None
        for i in range(5):
            backend.tick(world, i * 0.05)
        assert handle in tc.vehicle.getIDList()
        assert tc.vehicle.getSpeed(handle) > 4.0
        # Mirrored into CARLA like the rest of SUMO's traffic.
        mirror = backend._ambient[handle]
        assert mirror in world.spawned
        (x, y, _z) = backend.background_vehicles(world)[handle]
        assert -60.0 < x < -50.0 and y == pytest.approx(5.25, abs=1.0)

        backend.remove_background(world, handle)
        backend.tick(world, 0.3)
        assert handle not in tc.vehicle.getIDList()
        assert handle not in backend.background_vehicles(world)
        assert mirror.destroyed
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_taken_over_is_removed_with_its_mirror(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sink or a construction zone removing a background vehicle an
    adversity has taken over takes its mirror off the road too, as the
    TrafficManager backend does: no actor left standing with nothing in SUMO,
    nor pushed into SUMO under an id it no longer has (#3417)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    pushed: list[str] = []
    put_at_car = backend._put_at_car

    def spy(sumo_id: str, actor: Any, speed: bool = True) -> bool:
        pushed.append(sumo_id)
        return put_at_car(sumo_id, actor, speed)

    monkeypatch.setattr(backend, "_put_at_car", spy)
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert handle is not None
        for i in range(5):
            backend.tick(world, i * 0.05)
        mirror = backend._ambient[handle]
        backend.release_actor(world, mirror)
        assert backend._external[handle] is mirror
        assert backend.released_background(world) == {handle}

        backend.remove_background(world, handle)
        assert backend.released_background(world) == set()
        pushed.clear()
        for i in range(5):
            backend.tick(world, (5 + i) * 0.05)
        assert handle not in tc.vehicle.getIDList()
        assert handle not in backend.background_vehicles(world)
        assert mirror.destroyed
        assert handle not in pushed
        assert handle not in backend._external
        assert handle not in backend._handed_ambient
        assert handle not in backend._ambient
        assert handle not in backend._released_overrides
        assert mirror.id not in backend._physics
        assert mirror.id not in backend._constant_speed
        assert mirror.id not in backend._box_offsets
        # Handed back afterwards: nothing left to take back, nor to destroy.
        backend.resume_actor(world, mirror)
        assert handle not in backend._ambient
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_has_the_length_its_bumper_was_put_ahead_by(
    crossroads: Path, tmp_path: Path
) -> None:
    """SUMO was never told the 4.6 m a background vehicle's centre is turned
    into its bumper with, and gave it back with its default 5 m: 0.2 m behind
    the spot asked for (#2471)."""
    from autoware_carla_scenario.traffic.sumo.backend import _BACKGROUND_LENGTH_M

    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert handle is not None
        assert tc.vehicle.getLength(handle) == pytest.approx(_BACKGROUND_LENGTH_M)
    finally:
        backend.close()


def _queue_gaps(
    backend: Any, world: _FakeWorld, leader: str, follower: str
) -> tuple[float, float]:
    """The gap from *follower*'s front to *leader*'s rear on their lane, in
    SUMO and between their CARLA mirrors (boxes centred on their origins)."""
    tc = backend._traci
    assert tc.vehicle.getLaneID(leader) == tc.vehicle.getLaneID(follower)
    sumo_gap = (
        tc.vehicle.getLanePosition(leader)
        - tc.vehicle.getLength(leader)
        - tc.vehicle.getLanePosition(follower)
    )
    ahead, behind = backend._ambient[leader], backend._ambient[follower]
    carla_gap = (
        ahead.transform.location.x
        - ahead.bounding_box.extent.x
        - (behind.transform.location.x + behind.bounding_box.extent.x)
    )
    return sumo_gap, carla_gap


@needs_sumo
@pytest.mark.parametrize("truck_first", [True, False])
def test_a_long_background_mirror_keeps_the_gap_sumo_keeps(
    crossroads: Path, tmp_path: Path, truck_first: bool
) -> None:
    """A background vehicle was 4.6 m long in SUMO whatever its mirror: a
    car queued 2.5 m behind a truck with a 10 m box overlapped it in CARLA
    (#4423).  SUMO drives it with its mirror's length, the truck queued
    behind a car as well as ahead of one."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, npc_at=(-115.0, 5.25))
    world.half_lengths["vehicle.truck"] = 5.0
    tc = backend._traci
    try:
        first, second = (
            ("vehicle.truck", None) if truck_first else (None, "vehicle.truck")
        )
        leader = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0, blueprint=first
        )
        follower = backend.spawn_background(
            world, _carla_transform(-75.0, 5.25, 0.0), speed_kmh=20.0, blueprint=second
        )
        assert leader is not None and follower is not None
        tc.vehicle.setSpeed(leader, 0.0)
        tc.vehicle.setLaneChangeMode(follower, 0)
        for i in range(400):
            backend.tick(world, i * 0.05)
        sumo_gap, carla_gap = _queue_gaps(backend, world, leader, follower)
        assert sumo_gap > 1.0
        assert carla_gap == pytest.approx(sumo_gap, abs=0.1)
        truck = leader if truck_first else follower
        assert tc.vehicle.getLength(truck) == pytest.approx(10.0)
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_is_given_its_blueprints_length_as_it_is_added(
    crossroads: Path, tmp_path: Path
) -> None:
    """Once an actor of a blueprint has stood in CARLA, a background vehicle
    of it is added to SUMO with that length, its front bumper half of it
    ahead of the spot asked for (#4423)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, npc_at=(-115.0, 5.25))
    world.half_lengths["vehicle.truck"] = 5.0
    tc = backend._traci
    try:
        first = backend.spawn_background(
            world,
            _carla_transform(-40.0, 1.75, 0.0),
            speed_kmh=20.0,
            blueprint="vehicle.truck",
        )
        assert first is not None
        for i in range(3):
            backend.tick(world, i * 0.05)
        assert first in backend._ambient
        handle = backend.spawn_background(
            world,
            _carla_transform(-60.0, 5.25, 0.0),
            speed_kmh=20.0,
            blueprint="vehicle.truck",
        )
        assert handle is not None
        assert tc.vehicle.getLength(handle) == pytest.approx(10.0)
    finally:
        backend.close()


@needs_sumo
def test_a_long_ambient_mirror_keeps_the_gap_sumo_keeps(
    crossroads: Path, tmp_path: Path
) -> None:
    """SUMO's own vehicles, of its 5 m default type, were mirrored as the
    configured blueprint whatever its length: with a 10 m one the mirrors of
    a queue overlapped by 2.5 m (#4423).  Each is given its mirror's length
    as the mirror spawns, its centre kept where it was."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, npc_at=(-115.0, 5.25), blueprint="vehicle.truck"
    )
    world.half_lengths["vehicle.truck"] = 5.0
    tc = backend._traci
    try:
        edge, _pos, lane = tc.simulation.convertRoad(-50.0, -5.25, False, "passenger")
        tc.route.add("route:ambient", [edge])
        for sumo_id, pos in (("lead", 60.0), ("tail", 40.0)):
            tc.vehicle.add(
                sumo_id,
                "route:ambient",
                departLane=str(lane),
                departPos=f"{pos:.2f}",
                departSpeed="0",
            )
        tc.vehicle.setSpeed("lead", 0.0)
        tc.vehicle.setLaneChangeMode("tail", 0)
        backend.tick(world, 0.0)
        mirror = backend._ambient["lead"]
        spawned = world.spawned_at[world.spawned.index(mirror)]
        # Its centre where it spawned: SUMO's bumper moved on by the 2.5 m
        # its length grew ahead.
        assert tc.vehicle.getLength("lead") == pytest.approx(10.0)
        assert mirror.transform.location.x == pytest.approx(
            spawned.location.x, abs=0.01
        )
        # And after SUMO's next step, standing.
        backend.tick(world, 0.05)
        assert mirror.transform.location.x == pytest.approx(
            spawned.location.x, abs=0.01
        )
        for i in range(2, 400):
            backend.tick(world, i * 0.05)
        sumo_gap, carla_gap = _queue_gaps(backend, world, "lead", "tail")
        assert sumo_gap > 1.0
        assert carla_gap == pytest.approx(sumo_gap, abs=0.1)
    finally:
        backend.close()


def _standing_ambient(backend: Any, sumo_id: str, route: list[str], pos: float) -> None:
    """A SUMO vehicle of its own, standing on the eastbound kerb lane of
    *route*'s first edge with its front bumper at *pos*."""
    tc = backend._traci
    tc.route.add(f"route:{sumo_id}", route)
    tc.vehicle.add(
        sumo_id,
        f"route:{sumo_id}",
        departLane="0",
        departPos=f"{pos:.2f}",
        departSpeed="0",
    )
    tc.vehicle.setSpeed(sumo_id, 0.0)


@needs_sumo
@pytest.mark.parametrize("short_of_the_end", [0.5, 1.5])
def test_a_lengthened_mirror_does_not_jump_at_the_end_of_its_lane(
    crossroads: Path, tmp_path: Path, short_of_the_end: float
) -> None:
    """A vehicle standing first at its lane's end has no room for its bumper
    to move on by half of what its mirror adds: it was lengthened all the
    same, its bumper left where it was, and its mirror jumped back 2.5 m on
    the next tick, into the car behind it (#4423).  It grows by as much as
    the lane has room for, its centre where the mirror spawned, and by the
    rest once it moves on."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, npc_at=(-115.0, 5.25), blueprint="vehicle.truck"
    )
    world.half_lengths["vehicle.truck"] = 5.0
    tc = backend._traci
    try:
        edge, _pos, _lane = tc.simulation.convertRoad(-50.0, -5.25, False, "passenger")
        end = float(tc.lane.getLength(f"{edge}_0"))
        straight = next(
            link for link in tc.lane.getLinks(f"{edge}_0") if link[6] == "s"
        )
        _standing_ambient(
            backend,
            "first",
            [edge, straight[0].rsplit("_", 1)[0]],
            end - short_of_the_end,
        )
        backend.tick(world, 0.0)
        mirror = backend._ambient["first"]
        spawned = mirror.transform.location.x
        for i in range(1, 6):
            backend.tick(world, i * 0.05)
            assert mirror.transform.location.x == pytest.approx(spawned, abs=0.02)
        # As long as the room ahead let it grow, its bumper at the lane's end.
        assert tc.vehicle.getLength("first") == pytest.approx(
            5.0 + 2.0 * short_of_the_end, abs=0.05
        )
        assert tc.vehicle.getLanePosition("first") == pytest.approx(end, abs=0.05)
        # The rest once it has driven on.
        tc.vehicle.setSpeed("first", -1)
        for i in range(6, 40):
            backend.tick(world, i * 0.05)
        assert tc.vehicle.getLength("first") == pytest.approx(10.0)
    finally:
        backend.close()


@needs_sumo
def test_a_lengthened_mirror_does_not_jump_on_a_junction_lane(
    crossroads: Path, tmp_path: Path
) -> None:
    """A vehicle mirrored while it crosses the junction is moved along its
    junction lane like any other (#4423): its centre stays where its mirror
    spawned."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, npc_at=(-115.0, 5.25), blueprint="vehicle.truck"
    )
    world.half_lengths["vehicle.truck"] = 5.0
    tc = backend._traci
    try:
        edge, _pos, _lane = tc.simulation.convertRoad(-50.0, -5.25, False, "passenger")
        straight = next(
            link for link in tc.lane.getLinks(f"{edge}_0") if link[6] == "s"
        )
        _standing_ambient(
            backend, "crossing", [edge, straight[0].rsplit("_", 1)[0]], 95.0
        )
        tc.vehicle.setSpeed("crossing", 8.0)
        # In SUMO alone until it stands on its junction lane: no mirror yet.
        for _ in range(400):
            tc.simulationStep()
            if str(tc.vehicle.getLaneID("crossing")).startswith(":"):
                break
        tc.vehicle.setSpeed("crossing", 0.0)
        for _ in range(100):
            tc.simulationStep()
            if tc.vehicle.getSpeed("crossing") == 0.0:
                break
        assert str(tc.vehicle.getLaneID("crossing")).startswith(":")
        assert tc.vehicle.getSpeed("crossing") == 0.0
        backend.tick(world, 0.0)
        mirror = backend._ambient["crossing"]
        spawned = mirror.transform.location.x
        for i in range(1, 6):
            backend.tick(world, i * 0.05)
            assert mirror.transform.location.x == pytest.approx(spawned, abs=0.02)
        assert tc.vehicle.getLength("crossing") == pytest.approx(10.0)
    finally:
        backend.close()


@needs_sumo
def test_a_background_mirror_as_long_as_its_sumo_vehicle_is_left_where_it_is(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 4.6 m mirror, the length a background vehicle is added with, is not
    moved in SUMO when it spawns, and a car queued behind it keeps the gap
    SUMO keeps (#4423)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, npc_at=(-115.0, 5.25))
    tc = backend._traci
    moved: list[Any] = []
    try:
        leader = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        follower = backend.spawn_background(
            world, _carla_transform(-75.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert leader is not None and follower is not None
        tc.vehicle.setSpeed(leader, 0.0)
        tc.vehicle.setLaneChangeMode(follower, 0)
        move_to = tc.vehicle.moveTo

        def spy(*args: Any, **kwargs: Any) -> Any:
            moved.append(args)
            return move_to(*args, **kwargs)

        monkeypatch.setattr(tc.vehicle, "moveTo", spy)
        for i in range(400):
            backend.tick(world, i * 0.05)
        assert moved == []
        for handle in (leader, follower):
            assert tc.vehicle.getLength(handle) == pytest.approx(4.6)
        sumo_gap, carla_gap = _queue_gaps(backend, world, leader, follower)
        assert carla_gap == pytest.approx(sumo_gap, abs=0.1)
    finally:
        backend.close()


def _block_the_spot(backend: Any, world: _FakeWorld, x: float, y: float) -> str:
    """A SUMO car of its own standing where a background vehicle asked for at
    CARLA ``(x, y)`` would enter: SUMO keeps that one pending."""
    tc = backend._traci
    edge, pos, lane = tc.simulation.convertRoad(x + 2.3, -y, False, "passenger")
    tc.route.add("route:standing", [edge])
    tc.vehicle.add(
        "standing",
        "route:standing",
        departLane=str(lane),
        departPos=f"{pos:.2f}",
        departSpeed="0",
    )
    tc.vehicle.setSpeed("standing", 0.0)
    for i in range(3):
        backend.tick(world, i * 0.05)
    assert "standing" in tc.vehicle.getIDList()
    return "standing"


@needs_sumo
def test_background_vehicles_waiting_to_enter_are_where_they_were_asked_for(
    crossroads: Path, tmp_path: Path
) -> None:
    """SUMO keeps a background vehicle pending while its spot is taken -- here
    by a car CARLA does not mirror (``max_vehicles=0``): it is given at the
    spot asked for meanwhile, so a source counts it (#2082)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, max_vehicles=0)
    tc = backend._traci
    try:
        _block_the_spot(backend, world, -60.0, 5.25)
        handles = []
        for i in range(5):
            handle = backend.spawn_background(
                world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
            )
            assert handle is not None
            handles.append(handle)
            backend.tick(world, (3 + i) * 0.05)
        assert set(tc.simulation.getPendingVehicles()) >= set(handles)
        vehicles = backend.background_vehicles(world)
        assert set(vehicles) == set(handles)
        for x, y, z in vehicles.values():
            assert (x, y, z) == pytest.approx((-60.0, 5.25, 0.0))
        # Removed while it waits, it never enters.
        backend.remove_background(world, handles[0])
        tc.vehicle.remove("standing")
        entered: set[str] = set()
        tick = 8
        while entered != set(handles[1:]) and tick < 400:
            backend.tick(world, tick * 0.05)
            tick += 1
            entered |= set(tc.vehicle.getIDList()) & set(handles)
        assert handles[0] not in backend.background_vehicles(world)
        # The others entered, one after the other, once the spot cleared.
        assert entered == set(handles[1:])
        for i in range(20):
            backend.tick(world, (tick + i) * 0.05)
        # On their way: given where SUMO has them, past the spot.
        vehicles = backend.background_vehicles(world)
        assert set(vehicles) == set(handles[1:])
        for handle in handles[1:]:
            x, _y, _z = vehicles[handle]
            assert x > -60.0
    finally:
        backend.close()


@needs_sumo
def test_background_vehicles_added_this_tick_are_not_taken_for_gone(
    crossroads: Path, tmp_path: Path
) -> None:
    """SUMO lists a vehicle as pending only once it has stepped since it was
    added: one added in this tick, before SUMO steps, is neither on the road
    nor pending.  A second source (or a sink) asking in the same tick still
    sees it at the spot asked for, and can remove it (#2082)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, max_vehicles=0)
    tc = backend._traci
    try:
        first = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert first is not None
        assert first not in tc.simulation.getPendingVehicles()
        vehicles = backend.background_vehicles(world)
        assert vehicles[first] == pytest.approx((-60.0, 5.25, 0.0))
        second = backend.spawn_background(
            world, _carla_transform(-80.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert second is not None
        assert set(backend.background_vehicles(world)) == {first, second}
        backend.remove_background(world, second)
        backend.tick(world, 0.05)
        assert set(backend.background_vehicles(world)) == {first}
        assert second not in tc.vehicle.getIDList()
        assert second not in tc.simulation.getPendingVehicles()
    finally:
        backend.close()


def _a_source_on_one_spot(monkeypatch: pytest.MonkeyPatch, x: float, y: float) -> None:
    """Every place a source draws is CARLA ``(x, y, 0)``."""
    import typesafe_carla.carla as carla

    import autoware_carla_scenario.coordinate as coordinate
    from autoware_carla_scenario.actions import background_traffic

    monkeypatch.setattr(
        background_traffic.LaneletRegion, "lanelet_ids", property(lambda self: [1])
    )
    monkeypatch.setattr(coordinate, "lanelet_length", lambda lanelet_id: 100.0)
    monkeypatch.setattr(
        coordinate,
        "to_carla_world",
        lambda pose: SimpleNamespace(
            x=x,
            y=y,
            z=0.0,
            to_carla_transform=lambda: carla.Transform(carla.Location(x, y, 0.0)),
        ),
    )


@needs_sumo
@pytest.mark.parametrize(
    ("max_vehicles", "min_gap_m", "expected"), [(3, 0.0, 3), (None, 10.0, 1)]
)
def test_a_source_counts_the_vehicles_waiting_to_enter(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_vehicles: Any,
    min_gap_m: float,
    expected: int,
) -> None:
    """A source spawning onto a spot an unmirrored SUMO car stands on adds no
    more than ``max_vehicles``, nor one within ``min_gap_m`` of another,
    though all of them wait to enter; when the spot clears, no more than
    those enter (#2082)."""
    from autoware_carla_scenario import TrafficSourceAction

    _a_source_on_one_spot(monkeypatch, -60.0, 5.25)
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, max_vehicles=0)
    tc = backend._traci
    source = TrafficSourceAction(
        [{"type": "not", "constraint": {"type": "is_junction"}}],
        initial_vehicles=5,
        vehicles_per_minute=600.0,
        max_vehicles=max_vehicles,
        min_gap_m=min_gap_m,
    )
    source.set_traffic_backend(backend)
    try:
        _block_the_spot(backend, world, -60.0, 5.25)
        for i in range(40):
            source.tick(world, i * 0.05)
            backend.tick(world, (3 + i) * 0.05)
            assert len(backend.background_vehicles(world)) <= expected
        assert source.spawned == expected
        tc.vehicle.remove("standing")
        for i in range(100):
            backend.tick(world, (43 + i) * 0.05)
            assert len(backend.background_vehicles(world)) <= expected
        # Every one of them entered, one after the other, and no more.
        entered = set(tc.vehicle.getIDList()) & backend._background
        assert len(entered) == expected
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize("vehicle_control", ["teleport", "physics"])
def test_a_backend_that_gives_up_leaves_no_actor_driving_on(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    vehicle_control: str,
) -> None:
    """After 20 failed steps in a row SUMO drives nothing more: the mirrors of
    its own traffic are destroyed and the NPC it drove brakes to a stop,
    rather than driving on at its last velocity or control (#2082)."""
    backend, world, npc, _ego = _prepared(
        crossroads,
        tmp_path,
        period_s=0.5,
        warmup_s=20.0,
        vehicle_control=vehicle_control,
    )
    tc = backend._traci
    try:
        for i in range(40):
            backend.tick(world, i * 0.05)
        mirrors = list(backend._ambient.values())
        assert mirrors
        assert backend.describe()["gave_up_at_s"] is None

        def broken() -> None:
            raise RuntimeError("SUMO is gone")

        monkeypatch.setattr(tc, "simulationStep", broken)
        with caplog.at_level(logging.ERROR):
            for i in range(20):
                backend.tick(world, (40 + i) * 0.05)
        assert not backend._running
        assert "traffic stops for this run" in caplog.text
        assert all(mirror.destroyed for mirror in mirrors)
        assert backend._ambient == {}
        assert npc.constant_velocity is None
        assert npc.control.brake == 1.0 and npc.control.throttle == 0.0
        assert backend.describe()["gave_up_at_s"] == pytest.approx(59 * 0.05)
        assert backend.background_vehicles(world) == {}
    finally:
        backend.close()
    # close() after it is safe, and forgets it.
    assert backend.describe()["gave_up_at_s"] is None


@needs_sumo
def test_a_vehicle_that_came_up_while_sumo_failed_stops_when_it_gives_up(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parked NPC a spawn brings up while SUMO's steps fail is added but
    never put on SUMO's road: when the backend gives up, it brakes to a stop
    like the vehicles SUMO drove, rather than running on uncontrolled
    (#2082)."""
    import typesafe_carla.carla as carla

    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    hidden = _FakeActor(_carla_transform(-60.0, 5.25, 0.0), "late")
    hidden.transform.location.z = -500.0
    entity = _Entity(hidden, "late")
    tc = backend._traci
    try:
        backend.adopt(entity)
        backend._parked[hidden.id] = (hidden, entity)
        backend.tick(world, 0.0)

        def broken() -> None:
            raise RuntimeError("SUMO is gone")

        monkeypatch.setattr(tc, "simulationStep", broken)
        backend.tick(world, 0.05)
        hidden.transform = _carla_transform(-60.0, 5.25, 0.0)
        hidden.apply_control(carla.VehicleControl(throttle=0.6))
        for i in range(19):
            backend.tick(world, (2 + i) * 0.05)
        assert not backend._running
        assert any(arriving is entity for _a, arriving in backend._arriving.values())
        assert hidden.control.brake == 1.0 and hidden.control.throttle == 0.0
    finally:
        backend.close()


@needs_sumo
def test_a_backend_that_gives_up_halts_the_pedestrians_it_walked(
    crossroads_with_sidewalks: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scenario pedestrian SUMO walks across the road stands still when
    the backend gives up, rather than walking on at its last command
    (#2082)."""
    from autoware_carla_scenario.entity.pedestrian_entity import walker_speed_command

    backend, world, entity = _scenario_pedestrian(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    walker = entity.actor
    try:
        entity.walk_straight(1.5)
        for i in range(10):
            backend.tick(world, 1.0 + i * 0.05)
        assert walker.control.speed == pytest.approx(walker_speed_command(1.5))

        def broken() -> None:
            raise RuntimeError("SUMO is gone")

        monkeypatch.setattr(backend._traci, "simulationStep", broken)
        for i in range(20):
            backend.tick(world, 2.0 + i * 0.05)
        assert not backend._running
        assert walker.control.speed == 0.0
        assert backend._walking == {}
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_handed_back_after_the_backend_gave_up_stops(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An NPC an action drove while SUMO gave up is handed back to nothing:
    it brakes to a stop rather than keeping what the action last gave it
    (#2082)."""
    import typesafe_carla.carla as carla

    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    _sumo_id, entity = next(iter(backend._driven.items()))
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        backend.release(entity, world)
        # The action drives it on.
        npc.apply_control(carla.VehicleControl(throttle=0.6))

        def broken() -> None:
            raise RuntimeError("SUMO is gone")

        monkeypatch.setattr(tc, "simulationStep", broken)
        for i in range(20):
            backend.tick(world, (1 + i) * 0.05)
        assert not backend._running
        # Not SUMO's when it gave up: left to the action.
        assert npc.control.throttle == pytest.approx(0.6)
        backend.resume(entity, world)
        assert npc.constant_velocity is None
        assert npc.control.brake == 1.0 and npc.control.throttle == 0.0
    finally:
        backend.close()


@needs_sumo
def test_sumo_traffic_drives_no_faster_than_its_drivers_see(
    crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.visibility import (
        driver_quantile,
        forget_visibility,
        set_world_visibility,
        sight_speed_at,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    world.id = 11  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        backend.tick(world, 0.0)
        assert tc.vehicle.getMaxSpeed(handle) == pytest.approx(60.0 / 3.6)

        # Fog: 20 m, so held to what its driver keeps in 20 m (the weather
        # rules' sight_speed at the driver's own quantile).
        set_world_visibility(11, 20.0)
        backend.tick(world, 0.05)

        def kept(sumo_id: str) -> float:
            return sight_speed_at(
                20.0,
                driver_quantile(f"{backend._context.random_seed}:sight:{sumo_id}"),
                tc.vehicle.getDecel(sumo_id),
                tc.vehicle.getTau(sumo_id),
            )

        held = kept(handle)
        assert held < 60.0 / 3.6
        assert tc.vehicle.getMaxSpeed(handle) == pytest.approx(held)
        # The scenario's own vehicle is the scenario's.
        (npc_id,) = backend._driven
        assert tc.vehicle.getMaxSpeed(npc_id) > held
        # A vehicle that departs in the fog is held to it too.
        later = backend.spawn_background(
            world, _carla_transform(-75.0, 1.75, 0.0), speed_kmh=60.0
        )
        assert later is not None
        backend.tick(world, 0.1)
        assert tc.vehicle.getMaxSpeed(later) == pytest.approx(kept(later))
        assert backend.describe()["visibility_m"] == 20.0

        # The fog lifts: each gets its own speed back.
        forget_visibility()
        backend.tick(world, 0.15)
        assert tc.vehicle.getMaxSpeed(handle) == pytest.approx(60.0 / 3.6)
        assert tc.vehicle.getMaxSpeed(later) == pytest.approx(60.0 / 3.6)
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
def test_a_background_vehicle_removed_in_the_fog_leaves_nothing_held(
    crossroads: Path, tmp_path: Path
) -> None:
    """A sink or a construction zone removing a background vehicle the fog
    holds lets go of it: a run-wide override afterwards restores and re-holds
    only the vehicles still in SUMO, instead of ending the run on the removed
    one (#4005)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    world.id = 11  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        kept = backend.spawn_background(
            world, _carla_transform(-75.0, 1.75, 0.0), speed_kmh=60.0
        )
        assert handle is not None and kept is not None
        backend.tick(world, 0.0)
        set_world_visibility(11, 20.0)
        backend.tick(world, 0.05)
        assert {handle, kept} <= set(backend._max_speeds)

        backend.remove_background(world, handle)
        assert handle not in backend._max_speeds
        backend.tick(world, 0.10)
        backend.tick(world, 0.15)
        assert handle not in tc.vehicle.getIDList()
        backend.override_vehicle_parameters(world, VehicleParameters(accel=Spread(2.6)))
        assert backend._max_speeds == {}
        assert tc.vehicle.getMaxSpeed(kept) == pytest.approx(60.0 / 3.6)
        backend.tick(world, 0.20)  # held anew
        assert set(backend._max_speeds) == {kept}
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
def test_a_released_background_vehicle_that_leaves_the_world_in_the_fog_is_let_go(
    crossroads: Path, tmp_path: Path
) -> None:
    """A background vehicle the fog held, taken over by an adversity and then
    destroyed in CARLA, leaves SUMO (_leave) holding nothing: a run-wide
    override afterwards does not end the run on it (#4005)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    world.id = 11  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        backend.tick(world, 0.0)
        set_world_visibility(11, 20.0)
        backend.tick(world, 0.05)
        assert handle in backend._max_speeds
        mirror = backend._ambient[handle]
        backend.release_actor(world, mirror)
        mirror.destroyed = True  # destroyed by whatever took it over
        backend.tick(world, 0.10)
        assert handle not in tc.vehicle.getIDList()
        assert handle not in backend._max_speeds
        backend.tick(world, 0.15)
        backend.override_vehicle_parameters(world, VehicleParameters(accel=Spread(2.6)))
        assert backend._max_speeds == {}
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
def test_an_override_skips_a_held_vehicle_gone_from_sumo_unseen(
    crossroads: Path, tmp_path: Path
) -> None:
    """A held vehicle that left SUMO by a way the backend did not see (here
    removed behind its back) is dropped by a run-wide override, not restored,
    as when the fog clears (#4005)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    world.id = 11  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        backend.tick(world, 0.0)
        set_world_visibility(11, 20.0)
        backend.tick(world, 0.05)
        assert handle in backend._max_speeds
        tc.vehicle.remove(handle)
        backend.override_vehicle_parameters(world, VehicleParameters(accel=Spread(2.6)))
        assert backend._max_speeds == {}
    finally:
        backend.close()
        forget_visibility()


def _jam_teleport(
    backend: Any,
    world: Any,
    type_id: str = "DEFAULT_VEHTYPE",
    background: Optional[list[tuple[float, float, Optional[float]]]] = None,
) -> str:
    """Put a vehicle of SUMO's own, of the type *type_id*, in a jam teleport
    and tick until it is in it: stuck behind a stopped car on arm 2 (``--time-to-teleport 3`` in
    ``sumo_args``), it jumps onto arm 3, which stopped cars fill, and travels
    it at the 0.5 m/s it is given until :func:`_land` makes room.  Mid-jump
    SUMO leaves it out of ``getIDList``, though it still knows it (#4008).

    With *background*, it is one of *backend*'s background vehicles once on
    the road, and background_vehicles is read after each tick it is there,
    as a sink reads it: the poses it gives it go into *background* (#4010).
    """
    tc = backend._traci
    tc.route.add("jam", ["2.fwd", "3.bwd"])
    tc.route.add("packed", ["3.bwd"])
    tc.vehicle.add("blocker", "jam", departLane="0", departPos="60")
    tc.vehicle.setStop("blocker", "2.fwd", pos=65, laneIndex=0, duration=10000)
    tc.vehicle.add("jumper", "jam", typeID=type_id, departLane="0", departPos="50")
    tc.vehicle.setLaneChangeMode("jumper", 0)
    # Bumper to bumper: not even a bicycle fits between them.
    tc.vehicletype.copy("DEFAULT_VEHTYPE", "packed")
    tc.vehicletype.setMinGap("packed", 0.2)
    for lane in (0, 1):
        for k in range(20):  # the whole 105 m
            packed = f"packed{lane}_{k}"
            front = 104.9 - 5.25 * k
            tc.vehicle.add(
                packed,
                "packed",
                typeID="packed",
                departLane=str(lane),
                departPos=str(front),
            )
            tc.vehicle.setStop(
                packed, "3.bwd", pos=front, laneIndex=lane, duration=10000
            )
    tc.edge.setMaxSpeed("3.bwd", 0.5)
    while "jumper" not in tc.vehicle.getTeleportingIDList():
        assert tc.simulation.getTime() < 30.0, "the jumper never teleported"
        backend.tick(world, tc.simulation.getTime())
        if background is not None and "jumper" in tc.vehicle.getIDList():
            backend._background.add("jumper")
            background.append(backend.background_vehicles(world)["jumper"])
    assert "jumper" not in tc.vehicle.getIDList()
    assert tc.vehicle.getRoadID("jumper") == ""
    return "jumper"


def _land(backend: Any, world: Any, jumper: str) -> None:
    """Make room on arm 3 for the vehicle :func:`_jam_teleport` put in a jam
    teleport, and tick until it lands there -- which SUMO does not report as
    a departure."""
    tc = backend._traci
    for packed in [i for i in tc.vehicle.getIDList() if i.startswith("packed")]:
        tc.vehicle.remove(packed)
    for _ in range(20):
        backend.tick(world, tc.simulation.getTime())
        if jumper in tc.vehicle.getIDList():
            break
    assert tc.vehicle.getRoadID(jumper) == "3.bwd"
    assert jumper not in tc.simulation.getDepartedIDList()


@needs_sumo
def test_a_vehicle_in_a_jam_teleport_gets_its_speed_back_when_the_fog_clears(
    crossroads: Path, tmp_path: Path
) -> None:
    """A vehicle the fog holds that is mid-jump when the fog clears gets its
    own maximum speed back, as the vehicles on the road do, instead of
    keeping the fog's cap for the rest of the run (#4008)."""
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    world.id = 11  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        set_world_visibility(11, 20.0)
        jumper = _jam_teleport(backend, world)
        own = backend._max_speeds[jumper][0]
        assert tc.vehicle.getMaxSpeed(jumper) < own
        forget_visibility()
        backend.tick(world, tc.simulation.getTime())
        assert jumper in tc.vehicle.getTeleportingIDList()
        assert backend._max_speeds == {}
        assert tc.vehicle.getMaxSpeed(jumper) == pytest.approx(own)
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
def test_a_vehicle_in_a_jam_teleport_when_the_fog_comes_is_held_as_it_lands(
    crossroads: Path, tmp_path: Path
) -> None:
    """A vehicle mid-jump when the fog comes is held to it like the vehicles
    on the road: it lands capped, not at its own speed -- landing is no
    departure, which would hold it then (#4008)."""
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    world.id = 11  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        jumper = _jam_teleport(backend, world)
        own = tc.vehicle.getMaxSpeed(jumper)
        set_world_visibility(11, 20.0)
        backend.tick(world, tc.simulation.getTime())
        assert jumper in tc.vehicle.getTeleportingIDList()
        _land(backend, world, jumper)
        assert tc.vehicle.getMaxSpeed(jumper) < own
        assert jumper in backend._max_speeds
        forget_visibility()
        backend.tick(world, tc.simulation.getTime())
        assert tc.vehicle.getMaxSpeed(jumper) == pytest.approx(own)
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
def test_a_run_wide_override_draws_for_a_vehicle_in_a_jam_teleport(
    crossroads: Path, tmp_path: Path
) -> None:
    """A run-wide override gives a vehicle mid-jump its new draws, in its
    turn among the vehicles on the road (#4008)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        jumper = _jam_teleport(backend, world)
        assert tc.vehicle.getAccel(jumper) != pytest.approx(1.7)
        backend.override_vehicle_parameters(world, VehicleParameters(accel=Spread(1.7)))
        assert tc.vehicle.getAccel(jumper) == pytest.approx(1.7)
        assert backend._vehicle_draws[jumper]["accel"] == pytest.approx(1.7)
        turns = [sumo_id for sumo_id, _held in backend._in_turn()]
        assert jumper in turns and turns == sorted(turns)
    finally:
        backend.close()


@needs_sumo
def test_a_bicycle_override_draws_for_a_bicycle_in_a_jam_teleport(
    crossroads: Path, tmp_path: Path
) -> None:
    """A bicycle override gives a bicycle mid-jump its new draws, as it does
    the bicycles on the road (#4008)."""
    from autoware_carla_scenario.traffic.parameters import BicycleParameters, Spread

    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        jumper = _jam_teleport(backend, world, "DEFAULT_BIKETYPE")
        assert tc.vehicle.getVehicleClass(jumper) == "bicycle"
        assert tc.vehicle.getDecel(jumper) != pytest.approx(1.3)
        backend.override_bicycle_parameters(world, BicycleParameters(decel=Spread(1.3)))
        assert tc.vehicle.getDecel(jumper) == pytest.approx(1.3)
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_in_a_jam_teleport_stays_one(
    crossroads: Path, tmp_path: Path
) -> None:
    """A background vehicle mid-jump is still one: given where it was last
    read, so a source's ``max_vehicles`` and ``min_gap_m`` count it, and
    listed as released while an adversity has it.  It lands a background
    vehicle, at its pose on the road, and remove_background takes it out of
    SUMO -- forgotten mid-jump, it was SUMO's traffic from then on (#4010)."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        read: list[tuple[float, float, Optional[float]]] = []
        jumper = _jam_teleport(backend, world, background=read)
        backend._handed_ambient[jumper] = (-1, -1)
        live = backend.background_vehicles(world)
        assert live == {jumper: read[-1]}
        assert backend.released_background(world) == {jumper}
        del backend._handed_ambient[jumper]
        _land(backend, world, jumper)
        live = backend.background_vehicles(world)
        assert list(live) == [jumper]
        x, y, z = live[jumper]
        # On arm 3, not at SUMO's invalid position nor where it jumped from.
        assert (x, y, z) != read[-1] and abs(x) < 200.0 and abs(y) < 200.0
        backend.remove_background(world, jumper)
        assert jumper not in tc.vehicle.getIDList()
        assert backend.background_vehicles(world) == {}
    finally:
        backend.close()


@needs_sumo
def test_remove_background_takes_a_vehicle_out_mid_jump(
    crossroads: Path, tmp_path: Path
) -> None:
    """remove_background takes a background vehicle out of SUMO in the
    middle of a jam teleport: SUMO removes it there, and it does not land
    (#4010)."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        jumper = _jam_teleport(backend, world, background=[])
        backend.background_vehicles(world)  # read mid-jump, as a sink does
        backend.remove_background(world, jumper)
        assert jumper not in tc.vehicle.getTeleportingIDList()
        assert backend.background_vehicles(world) == {}
        with pytest.raises(Exception, match="not known"):
            tc.vehicle.getRoadID(jumper)
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_that_jumps_mid_lane_change_gets_its_own_lane_changes_back(
    crossroads: Path, tmp_path: Path
) -> None:
    """A vehicle stretched over a lane change that jumps in a jam teleport
    lands off the lane it crossed from: the crossing is dropped, and the
    vehicle gets its own lane changes and lateral limits back, not SUMO's
    lane changes off for the rest of the run (#4010).  Its lane change does
    not read as finished."""
    from autoware_carla_scenario.traffic.base import LaneChangeDirection
    from autoware_carla_scenario.traffic.sumo.lane_change import _LaneChangeRequest
    from autoware_carla_scenario.traffic.sumo.options import (
        _LANE_CHANGE_MODE_EXTERNAL,
    )

    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, sumo_args=["--time-to-teleport", "3"]
    )
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        jumper = _jam_teleport(backend, world)
        own_lateral = tc.vehicle.getMaxSpeedLat(jumper)
        # Mid-crossing, as _start_lane_change_request leaves it.
        request = _LaneChangeRequest(
            jumper, LaneChangeDirection.LEFT, 0.0, 30.0, 0.0, 1621
        )
        request.started = True
        request.max_lateral_speed = own_lateral
        tc.vehicle.setLaneChangeMode(jumper, _LANE_CHANGE_MODE_EXTERNAL)
        tc.vehicle.setMaxSpeedLat(jumper, own_lateral + 2.0)
        backend._lane_change_requests[jumper] = request
        backend._lane_targets[jumper] = 1
        backend.tick(world, tc.simulation.getTime())
        assert jumper in tc.vehicle.getTeleportingIDList()
        assert backend._lane_change_requests == {}
        assert tc.vehicle.getLaneChangeMode(jumper) == 1621
        assert tc.vehicle.getMaxSpeedLat(jumper) == pytest.approx(own_lateral)
        assert jumper not in backend._lane_targets
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_that_comes_up_in_the_fog_is_left_to_the_scenario(
    crossroads: Path, tmp_path: Path
) -> None:
    """A parked NPC that joins SUMO in the fog is the scenario's from the
    step it departs in: not held to the fog speed, so it gets the speed it is
    told once the fog lifts, as the NPC there from the start does (#3416)."""
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )

    forget_visibility()
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    world.id = 31  # type: ignore[attr-defined]
    (npc_id,) = backend._driven
    hidden = _FakeActor(_carla_transform(-60.0, 5.25, 0.0), "late")
    hidden.transform.location.z = -500.0
    entity = _Entity(hidden, "late")
    tc = backend._traci
    try:
        set_world_visibility(31, 20.0)
        backend.adopt(entity)
        backend._parked[hidden.id] = (hidden, entity)
        backend.tick(world, 0.0)
        own_max_speed = tc.vehicle.getMaxSpeed(npc_id)
        hidden.transform = _carla_transform(-60.0, 5.25, 0.0)
        backend.tick(world, 0.05)
        late_id = backend._id_of(entity)
        assert late_id is not None and late_id in tc.vehicle.getIDList()
        assert late_id not in backend._max_speeds
        assert tc.vehicle.getMaxSpeed(late_id) == pytest.approx(own_max_speed)

        backend.set_desired_speed(entity, world, 60.0)
        forget_visibility()
        # Past the fog speed (about 9 m/s) it was held to, short of the
        # junction it brakes for.
        for i in range(80):
            backend.tick(world, (2 + i) * 0.05)
        assert tc.vehicle.getMaxSpeed(late_id) == pytest.approx(own_max_speed)
        assert tc.vehicle.getSpeed(late_id) > 9.5
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
@pytest.mark.parametrize("published", [False, True])
def test_a_vehicle_that_comes_up_draws_the_parameters_only_if_sumo_drives_it(
    crossroads: Path, tmp_path: Path, published: bool
) -> None:
    """A parked NPC that joins SUMO mid-run draws the run's parameters as it
    departs when SUMO is to drive it, as the NPC there from the start does;
    one to be published, CARLA's side drives, keeps its own (#3416)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, vehicles=VehicleParameters(min_gap_m=Spread(4.0))
    )
    hidden = _FakeActor(_carla_transform(-60.0, 5.25, 0.0), "late")
    hidden.transform.location.z = -500.0
    entity = _Entity(hidden, "late")
    tc = backend._traci
    try:
        backend.adopt(entity)
        backend._parked[hidden.id] = (hidden, entity)
        if published:
            backend._published_ids.add(int(hidden.id))
        backend.tick(world, 0.0)
        hidden.transform = _carla_transform(-60.0, 5.25, 0.0)
        backend.tick(world, 0.05)
        if published:
            (late_id,) = (
                i for i, actor in backend._external.items() if actor is hidden
            )
            assert late_id not in backend._driven
        else:
            late_id = backend._id_of(entity)
            assert late_id in backend._driven
        drawn = tc.vehicle.getMinGap(late_id) == pytest.approx(4.0)
        assert drawn is not published
    finally:
        backend.close()


@needs_sumo
def test_sumo_traffic_can_ignore_the_visibility(
    crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.visibility import (
        forget_visibility,
        set_world_visibility,
    )
    from autoware_carla_scenario.traffic.parameters import VehicleParameters

    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, vehicles=VehicleParameters(follow_visibility=False)
    )
    world.id = 12  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        set_world_visibility(12, 20.0)
        backend.tick(world, 0.0)
        backend.tick(world, 0.05)
        assert tc.vehicle.getMaxSpeed(handle) == pytest.approx(60.0 / 3.6)
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
def test_sumo_drives_its_vehicles_with_the_traffic_parameters(
    crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.visibility import (
        driver_quantile,
        forget_visibility,
        set_world_visibility,
        sight_speed_at,
    )

    forget_visibility()
    parameters = VehicleParameters(
        speed_factor=Spread(0.5),
        min_gap_m=Spread(4.0),
        lane_changes=False,
        accel=Spread(1.5),
        decel=Spread(3.0),
        reaction_time_s=Spread(2.0, 0.5),
        imperfection=Spread(0.0),
    )
    backend, world, _npc, ego = _prepared(crossroads, tmp_path, vehicles=parameters)
    world.id = 13  # type: ignore[attr-defined]
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        (npc_id,) = backend._driven
        (ego_id,) = backend._external
        backend.tick(world, 0.0)
        for sumo_id in (handle, npc_id):
            assert tc.vehicle.getMinGap(sumo_id) == pytest.approx(4.0)
            assert tc.vehicle.getAccel(sumo_id) == pytest.approx(1.5)
            assert tc.vehicle.getDecel(sumo_id) == pytest.approx(3.0)
            assert tc.vehicle.getImperfection(sumo_id) == pytest.approx(0.0)
            assert tc.vehicle.getLaneChangeMode(sumo_id) == 1537
            assert tc.vehicle.getSpeedFactor(sumo_id) == pytest.approx(0.5)
        # Each vehicle draws its own reaction time from the spread.
        taus = [tc.vehicle.getTau(i) for i in (handle, npc_id)]
        assert taus[0] != pytest.approx(taus[1])
        assert all(0.5 < t < 3.5 for t in taus)
        # Drawn once, as it departs: not again on the next step.
        backend.tick(world, 0.05)
        assert tc.vehicle.getTau(handle) == pytest.approx(taus[0])
        # What CARLA's side drives is only placed in SUMO.
        assert tc.vehicle.getTau(ego_id) == pytest.approx(1.0)
        assert backend.describe()["vehicles"]["reaction_time_s"] == {
            "mean": 2.0,
            "std": 0.5,
        }

        # The sight speed is worked out from the vehicle's own braking and
        # reaction.
        set_world_visibility(13, 20.0)
        backend.tick(world, 0.1)
        assert tc.vehicle.getMaxSpeed(handle) == pytest.approx(
            max(
                sight_speed_at(
                    20.0,
                    driver_quantile(f"{backend._context.random_seed}:sight:{handle}"),
                    3.0,
                    taus[0],
                ),
                1.0,
            )
        )
    finally:
        backend.close()
        forget_visibility()


@needs_sumo
@pytest.mark.parametrize("sublane", [False, True])
def test_sumo_gives_its_vehicles_their_lateral_speed_and_acceleration(
    crossroads: Path, tmp_path: Path, sublane: bool
) -> None:
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    parameters = VehicleParameters(
        max_lateral_speed_mps=Spread(0.6),
        max_lateral_accel=Spread(0.4) if sublane else None,
    )
    options: dict[str, Any] = (
        {} if sublane else {"lateral_resolution_m": None, "lane_change_duration_s": 2.0}
    )
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, vehicles=parameters, step_length_s=0.01, **options
    )
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        (npc_id,) = backend._driven
        before = tc.simulation.getTime()
        backend.tick(world, 0.0)
        # Five SUMO steps of 0.01 s per 0.05 s tick.
        assert tc.simulation.getTime() - before == pytest.approx(0.05)
        assert tc.simulation.getDeltaT() == pytest.approx(0.01)
        for sumo_id in (handle, npc_id):
            assert tc.vehicle.getMaxSpeedLat(sumo_id) == pytest.approx(0.6)
            if sublane:
                assert float(
                    tc.vehicle.getParameter(sumo_id, "laneChangeModel.lcAccelLat")
                ) == pytest.approx(0.4)
    finally:
        backend.close()


def test_follow_visibility_is_a_traffic_parameter_now() -> None:
    with pytest.raises(ValueError, match="traffic.vehicles.follow_visibility"):
        SumoBackendConfig.from_mapping({"follow_visibility": False})


def test_sumo_refuses_the_traffic_managers_parameters() -> None:
    from autoware_carla_scenario.traffic.parameters import (
        Spread,
        TrafficParameterError,
        VehicleParameters,
    )
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    with pytest.raises(
        TrafficParameterError,
        match="ignore_lights can only be used with the 'traffic_manager' backend",
    ):
        SumoTrafficBackend(vehicles=VehicleParameters(ignore_lights=Spread(0.5)))


def test_sumo_hands_the_shared_parameters_to_its_traffic_manager() -> None:
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(
        vehicles=VehicleParameters(
            speed_factor=Spread(0.9), reaction_time_s=Spread(1.5)
        )
    )
    assert backend.vehicle_parameters.reaction_time_s == Spread(1.5)
    # The TrafficManager driving the scenario's vehicles gets what it can do.
    assert backend._tm.vehicle_parameters == VehicleParameters(speed_factor=Spread(0.9))


@needs_sumo
def test_an_override_redraws_every_vehicle_sumo_drives(
    crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    configured = VehicleParameters(reaction_time_s=Spread(1.0), decel=Spread(4.0))
    backend, world, npc, ego = _prepared(crossroads, tmp_path, vehicles=configured)
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=60.0
        )
        assert handle is not None
        backend.tick(world, 0.0)
        (npc_id,) = backend._driven
        (ego_id,) = backend._external
        assert tc.vehicle.getTau(handle) == pytest.approx(1.0)

        backend.override_vehicle_parameters(
            world, VehicleParameters(reaction_time_s=Spread(2.5))
        )
        for sumo_id in (handle, npc_id):
            assert tc.vehicle.getTau(sumo_id) == pytest.approx(2.5)
            assert tc.vehicle.getDecel(sumo_id) == pytest.approx(4.0)  # kept
        assert tc.vehicle.getTau(ego_id) == pytest.approx(1.0)  # CARLA's
        later = backend.spawn_background(
            world, _carla_transform(-75.0, 1.75, 0.0), speed_kmh=60.0
        )
        assert later is not None
        backend.tick(world, 0.05)
        assert tc.vehicle.getTau(later) == pytest.approx(2.5)

        # One vehicle alone: the others, and the run, keep theirs.
        backend.override_entity_parameters(
            world, VehicleParameters(reaction_time_s=Spread(0.5)), _Entity(npc, "npc")
        )
        assert tc.vehicle.getTau(npc_id) == pytest.approx(0.5)
        assert tc.vehicle.getTau(handle) == pytest.approx(2.5)
    finally:
        backend.close()
    assert backend.vehicle_parameters == configured


@needs_sumo
def test_an_override_redraws_every_pedestrian_sumo_walks(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import (
        PedestrianParameters,
        Spread,
    )

    backend, world, _ego = _walking(crossroads_with_sidewalks, tmp_path)
    tc = backend._traci
    try:
        for i in range(100):
            backend.tick(world, i * 0.05)
        assert tc.person.getIDList()
        backend.override_pedestrian_parameters(
            world,
            PedestrianParameters(walking_speed_mps=Spread(0.7), min_gap_m=Spread(0.9)),
        )
        for person in tc.person.getIDList():
            assert tc.person.getMaxSpeed(person) == pytest.approx(0.7)
            assert tc.person.getMinGap(person) == pytest.approx(0.9)
        before = set(tc.person.getIDList())
        for i in range(100, 200):
            backend.tick(world, i * 0.05)
        joined = set(tc.person.getIDList()) - before
        assert joined
        for person in joined:
            assert tc.person.getMaxSpeed(person) == pytest.approx(0.7)
    finally:
        backend.close()
    assert backend.pedestrian_parameters == PedestrianParameters()


@needs_sumo
def test_a_background_vehicle_off_the_road_is_refused(
    crossroads: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Refused for its distance from the road, whichever way it faces: not
    for its nearest lane running the other way -- facing west 6.75 m beyond
    the outer eastbound lane."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    try:
        for x, y, yaw in ((-60.0, 500.0, 0.0), (-60.0, 12.0, 180.0)):
            caplog.clear()
            with caplog.at_level("INFO"):
                assert (
                    backend.spawn_background(
                        world, _carla_transform(x, y, yaw), speed_kmh=20.0
                    )
                    is None
                )
            [message] = [
                r.getMessage() for r in caplog.records if "refused" in r.getMessage()
            ]
            assert "its nearest lane is" in message
            assert "m away (at most 5.0 m)" in message
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_is_never_put_facing_its_lanes_traffic(
    crossroads: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#3448: SUMO put a background vehicle on its nearest lane whichever way
    that ran; facing west on the outer eastbound lane, with no westbound lane
    within 5 m, it is refused, as the TrafficManager backend refuses it."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        with caplog.at_level("INFO"):
            handle = backend.spawn_background(
                world, _carla_transform(-60.0, 5.25, 180.0), speed_kmh=20.0
            )
        assert handle is None
        assert (
            "Background vehicle bg1 refused: its nearest lane runs the other way"
            in [r.getMessage() for r in caplog.records]
        )
        assert not [v for v in tc.vehicle.getIDList() if v.startswith("bg")]
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_against_its_nearest_lane_takes_the_one_beside_it(
    crossroads: Path, tmp_path: Path
) -> None:
    """#3448: facing west on the inner eastbound lane, 3.5 m from the inner
    westbound one: put on that, driving west, as the TrafficManager backend
    puts it -- not driving east, the other way from the spot's heading."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 1.75, 180.0), speed_kmh=20.0
        )
        assert handle is not None
        for i in range(20):
            backend.tick(world, i * 0.05)
        assert handle in tc.vehicle.getIDList()
        # SUMO's angle: clockwise from north, so 270 is west.
        assert tc.vehicle.getAngle(handle) == pytest.approx(270.0, abs=5.0)
        (x, y, _z) = backend.background_vehicles(world)[handle]
        assert x < -60.0 and y == pytest.approx(-1.75, abs=0.5)
    finally:
        backend.close()


@needs_sumo
def test_a_background_spot_in_a_junction_is_measured_to_its_junction_lane(
    crossroads: Path, tmp_path: Path
) -> None:
    """#3448: a spot on a lane across the junction, more than 5 m from the
    start of the lane it leads to, was refused as that far from its nearest
    lane; it is on its junction lane, and the vehicle starts on the lane that
    one leads to."""
    from sumolib.geomhelper import positionAtShapeOffset, rotationAtShapeOffset

    from autoware_carla_scenario.traffic.base import BACKGROUND_MAX_OFFSET_M
    from autoware_carla_scenario.traffic.sumo.backend import _BACKGROUND_LENGTH_M

    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    tc = backend._traci
    try:
        # A point of a junction lane that SUMO matches to it, farther than
        # BACKGROUND_MAX_OFFSET_M from the start of the lane it leads to.
        spot = None
        for edge in backend._net.getEdges(withInternal=True):
            if not edge.getID().startswith(":") or spot is not None:
                continue
            for lane in edge.getLanes():
                shape = lane.getShape()
                if not lane.allows("passenger") or lane.getLength() < 20.0:
                    continue
                at = lane.getLength() / 2.0
                x, y = positionAtShapeOffset(shape, at)
                matched = tc.simulation.convertRoad(x, y, False, "passenger")
                onto = backend._net.getLane(tc.lane.getLinks(lane.getID())[0][0])
                start = onto.getShape()[0]
                if (matched[0], matched[2]) == (edge.getID(), lane.getIndex()) and (
                    math.dist((x, y), start) > BACKGROUND_MAX_OFFSET_M + 1.0
                ):
                    spot = (x, y, rotationAtShapeOffset(shape, at), onto.getID())
                    break
        assert spot is not None
        x, y, rotation, onto = spot
        # From SUMO's front bumper back to CARLA's centre, yaw along the lane.
        yaw = -math.degrees(rotation)
        centre_x = x - math.cos(rotation) * _BACKGROUND_LENGTH_M / 2.0
        centre_y = y - math.sin(rotation) * _BACKGROUND_LENGTH_M / 2.0
        handle = backend.spawn_background(
            world, _carla_transform(centre_x, -centre_y, yaw), speed_kmh=20.0
        )
        assert handle is not None
        for i in range(5):
            backend.tick(world, i * 0.05)
        assert tc.vehicle.getRoute(handle)[0] == onto.rsplit("_", 1)[0]
    finally:
        backend.close()


@needs_sumo
def test_pedestrians_can_be_left_out_of_sumo(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(
        crossroads_with_sidewalks, tmp_path, publish_walkers=False
    )
    world.actors.append(
        _FakeActor(
            _carla_transform(-50.0, 1.75, 90.0), type_id="walker.pedestrian.0001"
        )
    )
    try:
        backend.tick(world, 0.0)
        assert backend._traci.person.getIDList() == ()
    finally:
        backend.close()


@needs_sumo
def test_a_pedestrian_with_no_footway_near_is_left_out(
    crossroads: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # SUMO stops altogether when a person is moved off an edge with no footway,
    # so on a network without any the pedestrian is not added at all.
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    world.actors.append(
        _FakeActor(
            _carla_transform(-50.0, 1.75, 90.0), type_id="walker.pedestrian.0001"
        )
    )
    try:
        with caplog.at_level("WARNING"):
            for i in range(3):
                backend.tick(world, i * 0.05)
        assert backend._traci.person.getIDList() == ()
        assert caplog.text.count("no footway") == 1
        assert backend._running
    finally:
        backend.close()


@needs_sumo
def test_a_pedestrian_with_no_footway_near_is_looked_up_again_once_it_moves(
    crossroads: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A lookup goes through the network's edges, so not on every step (#4355).
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    walker = _FakeActor(
        _carla_transform(-50.0, 1.75, 90.0), type_id="walker.pedestrian.0001"
    )
    world.actors.append(walker)
    looked: list[float] = []
    look_up = backend._net.getNeighboringEdges

    def counted(x: float, y: float, r: float) -> Any:
        looked.append(x)
        return look_up(x, y, r)

    monkeypatch.setattr(backend._net, "getNeighboringEdges", counted)
    try:
        with caplog.at_level("WARNING"):
            for i in range(5):
                backend.tick(world, i * 0.05)
            assert len(looked) == 1
            # Steps too short to count add up to one that does.
            for i in range(1, 5):
                walker.transform = _carla_transform(-50.0 + 0.3 * i, 1.75, 90.0)
                backend.tick(world, 0.25 + i * 0.05)
        assert len(looked) == 2
        assert looked[1] - looked[0] == pytest.approx(1.2)
        assert caplog.text.count("no footway") == 1
    finally:
        backend.close()


@needs_sumo
def test_a_pedestrian_that_comes_near_a_footway_is_put_into_sumo(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(crossroads_with_sidewalks, tmp_path)
    walker = _FakeActor(
        _carla_transform(-50.0, 500.0, 90.0), type_id="walker.pedestrian.0001"
    )
    world.actors.append(walker)
    try:
        for i in range(2):
            backend.tick(world, i * 0.05)
        assert backend._traci.person.getIDList() == ()
        walker.transform = _carla_transform(-50.0, 8.25, 90.0)
        backend.tick(world, 0.1)
        assert backend._traci.person.getIDList() == (f"carla_walker{walker.id}",)
    finally:
        backend.close()


@needs_sumo
def test_sumolib_has_its_spatial_index(crossroads: Path, tmp_path: Path) -> None:
    # sumolib does not declare rtree, and quietly does without it (#4355).
    import sumolib

    from autoware_carla_scenario.traffic.sumo.network import build_network

    net = sumolib.net.readNet(
        str(build_network(crossroads.read_text(), tmp_path).net_file)
    )
    assert net.getNeighboringEdges(0.0, 0.0, 50.0, allowFallback=False)


@needs_sumo
def test_turns_across_the_junction_are_held_to_their_curve_speed(
    crossroads: Path, tmp_path: Path
) -> None:
    import roadgen
    import sumolib

    from autoware_carla_scenario.traffic.sumo.network import build_network

    if "curve_lateral_acceleration" not in (roadgen.Map.export_sumo.__doc__ or ""):
        pytest.skip("roadgen without curve speeds")
    opendrive = crossroads.read_text()

    def slowest_turn(acceleration: float | None) -> float:
        net = sumolib.net.readNet(
            str(build_network(opendrive, tmp_path, acceleration).net_file),
            withInternal=True,
        )
        return min(
            lane.getSpeed()
            for edge in net.getEdges()
            if edge.getFunction() == "internal"
            for lane in edge.getLanes()
        )

    assert slowest_turn(2.0) < slowest_turn(None)


@needs_sumo
def test_fcd_output_records_how_sumo_time_maps_onto_carla_time(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, warmup_s=1.0, fcd_output=True
    )
    try:
        for i in range(10):
            backend.tick(world, i * 0.05)
    finally:
        backend.close()
    out = tmp_path / "out" / "sumo"
    assert (out / "fcd.xml").is_file()
    rows = (out / "clock.csv").read_text().splitlines()
    assert rows[0] == "sumo_time,carla_elapsed_seconds,carla_frame"
    sumo_t, carla_t, frame = (float(x) for x in rows[1].split(","))
    # The warm-up ran SUMO alone, so its clock leads CARLA's by that much.
    assert sumo_t == pytest.approx(1.05)
    assert (carla_t, frame) == (pytest.approx(100.05), 1)
    assert len(rows) == 11


@needs_sumo
def test_each_run_of_a_batch_keeps_its_own_fcd_and_clock(
    crossroads: Path, tmp_path: Path
) -> None:
    # A batch shares one output directory: each run's SUMO outputs go under its
    # file stem, so the second run does not overwrite the first's (#1544).
    runs = (("CutInScenario", 4), ("CutInScenario-1", 8))
    for stem, ticks in runs:
        backend, world, _npc, _ego = _prepared(
            crossroads, tmp_path, fcd_output=True, file_stem=stem
        )
        try:
            for i in range(ticks):
                backend.tick(world, i * 0.05)
        finally:
            backend.close()
    out = tmp_path / "out"
    assert not (out / "sumo").exists()
    for stem, ticks in runs:
        assert (out / f"{stem}.sumo" / "fcd.xml").is_file()
        assert (out / f"{stem}.sumo" / "sumo.log").is_file()
        rows = (out / f"{stem}.sumo" / "clock.csv").read_text().splitlines()
        assert len(rows) == 1 + ticks


# ---------------------------------------------------------------------------
# The physics follower
# ---------------------------------------------------------------------------


def test_pure_pursuit_asks_to_turn_right_towards_a_point_on_the_right() -> None:
    from autoware_carla_scenario.traffic.sumo.physics_control import pursuit_curvature

    common = dict(x=0.0, y=0.0, yaw_deg=0.0)
    # CARLA is left-handed: +y is to the right of a car facing +x.
    right = pursuit_curvature(lookahead_x=10.0, lookahead_y=2.0, **common)  # type: ignore[arg-type]
    left = pursuit_curvature(lookahead_x=10.0, lookahead_y=-2.0, **common)  # type: ignore[arg-type]
    straight = pursuit_curvature(lookahead_x=10.0, lookahead_y=0.0, **common)  # type: ignore[arg-type]
    assert right > 0 > left
    assert straight == pytest.approx(0.0)
    # The arc through a point 10 m ahead and 2 m right: 2·sin(α)/d.
    assert right == pytest.approx(2 * (2 / 104**0.5) / 104**0.5)


def test_the_steer_command_inverts_carlas_square_law_and_corrects_the_rest() -> None:
    import math

    from autoware_carla_scenario.traffic.sumo.physics_control import steer_command

    # A curvature that needs 5.1° at the road wheel: 51° × steer² gives 0.316.
    curvature = math.tan(math.radians(5.1)) / 2.8
    exact = steer_command(
        curvature=curvature, actual_curvature=curvature, wheel_base=2.8, integral=0.0
    )
    assert exact.steer == pytest.approx(0.316, abs=1e-3) and exact.integral == 0.0
    # Turning less than asked: more steer, and the integral starts to build.
    short = steer_command(
        curvature=curvature, actual_curvature=0.0, wheel_base=2.8, integral=0.0
    )
    assert short.steer > exact.steer and short.integral > 0.0
    # Left is negative, and the command never leaves CARLA's [-1, 1].
    assert (
        steer_command(
            curvature=-curvature,
            actual_curvature=-curvature,
            wheel_base=2.8,
            integral=0.0,
        ).steer
        < 0
    )
    assert (
        steer_command(
            curvature=1.0, actual_curvature=-1.0, wheel_base=2.8, integral=5.0
        ).steer
        == 1.0
    )


def test_the_speed_controller_catches_up_holds_and_stops() -> None:
    from autoware_carla_scenario.traffic.sumo.physics_control import longitudinal

    base = dict(speed=5.0, sumo_speed=5.0, sumo_acceleration=0.0, integral=0.0)
    on_target = longitudinal(longitudinal_error=0.0, **base)  # type: ignore[arg-type]
    behind = longitudinal(longitudinal_error=2.0, **base)  # type: ignore[arg-type]
    ahead = longitudinal(longitudinal_error=-2.0, **base)  # type: ignore[arg-type]
    # 2 m behind its SUMO vehicle it aims 3 m/s faster; 2 m ahead, 3 m/s slower.
    assert behind.target_speed == pytest.approx(8.0) and behind.throttle > 0.0
    assert ahead.target_speed == pytest.approx(2.0) and ahead.brake > 0.0
    assert on_target.throttle == pytest.approx(
        0.0
    ) and on_target.brake == pytest.approx(0.0)
    # SUMO's own acceleration is fed forward.
    feedforward = longitudinal(
        speed=5.0,
        sumo_speed=5.0,
        sumo_acceleration=2.0,
        longitudinal_error=0.0,
        integral=0.0,
    )
    assert feedforward.throttle > 0.0
    # Stopped in SUMO and nearly stopped in CARLA: held on the brake.
    held = longitudinal(
        speed=0.1,
        sumo_speed=0.0,
        sumo_acceleration=0.0,
        longitudinal_error=0.0,
        integral=1.0,
    )
    assert (held.throttle, held.brake, held.integral) == (0.0, 1.0, 0.0)


@needs_sumo
def test_physics_mode_drives_sumos_vehicles_with_throttle_brake_and_steer(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typesafe_carla.carla as carla

    # typesafe_carla's commands are opaque (no actor_id / control to read
    # back), so record what the backend builds them from.
    controls: list[SimpleNamespace] = []

    def apply_vehicle_control(actor_id: int, control: Any) -> SimpleNamespace:
        controls.append(SimpleNamespace(actor_id=actor_id, control=control))
        return controls[-1]

    monkeypatch.setattr(carla.command, "ApplyVehicleControl", apply_vehicle_control)
    client = _BatchClient()
    _CLIENT["client"] = client
    try:
        backend, world, npc, _ego = _prepared(
            crossroads, tmp_path, vehicle_control="physics"
        )
    finally:
        _CLIENT.clear()
    try:
        for i in range(20):
            backend.tick(world, i * 0.05)
        sent = [c for batch in client.batches for c in batch]
        assert controls and all(c in sent for c in controls)
        assert all(c.actor_id == npc.id for c in controls)
        # SUMO pulls away, so the car is given throttle -- and is not teleported.
        assert max(c.control.throttle for c in controls) > 0.0
        assert npc.constant_velocity is None
    finally:
        backend.close()


@needs_sumo
def test_teleport_mode_batches_the_pose_and_sends_a_speed_once(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a client, each tick's pose goes into the batch, and the constant
    velocity -- which has no batch command -- only when SUMO's speed changed."""
    import typesafe_carla.carla as carla

    moves: list[SimpleNamespace] = []

    def apply_transform(actor_id: int, transform: Any) -> SimpleNamespace:
        moves.append(SimpleNamespace(actor_id=actor_id, transform=transform))
        return moves[-1]

    monkeypatch.setattr(carla.command, "ApplyTransform", apply_transform)
    client = _BatchClient()
    _CLIENT["client"] = client
    try:
        backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    finally:
        _CLIENT.clear()
    speeds: list[float] = []
    placed: list[Any] = []
    monkeypatch.setattr(npc, "enable_constant_velocity", lambda v: speeds.append(v.x))
    monkeypatch.setattr(npc, "set_transform", placed.append)
    sumo_id = next(iter(backend._driven))
    try:
        ticks = 100
        for i in range(ticks):
            if i == 20:  # SUMO brings it to a stop, where it then stands
                backend._traci.vehicle.setSpeed(sumo_id, 0.0)
            backend.tick(world, i * 0.05)
        sent = [c for batch in client.batches for c in batch]
        mine = [m for m in moves if m.actor_id == npc.id]
        # Not the first tick: on SUMO's road from that step, it is put where
        # its car is and followed from the next.
        assert len(mine) == ticks - 1 and all(m in sent for m in mine)
        assert placed == []  # never one RPC of its own
        # Sent again only when it differs from the one the actor has: once
        # for the standstill it ends in, however many ticks that lasts.
        assert all(a != b for a, b in zip(speeds, speeds[1:]))
        assert speeds[-1] == 0.0
        assert len(speeds) < ticks - 30
    finally:
        backend.close()


@needs_sumo
def test_feedback_moves_the_sumo_vehicle_to_where_its_car_really_is(
    crossroads: Path, tmp_path: Path
) -> None:
    client = _BatchClient()
    _CLIENT["client"] = client
    try:
        backend, world, npc, _ego = _prepared(
            crossroads, tmp_path, vehicle_control="physics", feedback_distance_m=2.0
        )
    finally:
        _CLIENT.clear()
    sumo_id = next(iter(backend._driven))
    try:
        for i in range(5):
            backend.tick(world, i * 0.05)
        # The car has fallen 4 m behind its SUMO vehicle, on the same lane.
        sx, _sy = backend._traci.vehicle.getPosition(sumo_id)
        npc.transform = _carla_transform(sx - 2.3 - 4.0, 5.25, 0.0)
        backend.tick(world, 0.3)
        # moveTo took effect at once: SUMO now has it where CARLA does.  (Its
        # lane position, which moveTo sets; getPosition is cached until the
        # next step.)  The arm starts at x = -120, so the bumper's x is
        # -120 + lane position.
        lane_pos = backend._traci.vehicle.getLanePosition(sumo_id)
        assert -120.0 + lane_pos == pytest.approx(sx - 4.0, abs=0.5)
        assert backend._feedback_count == 1
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# A CARLA actor's origin is not its box centre (#887)
# ---------------------------------------------------------------------------

#: A car's ``bounding_box.location``: its box sits ahead of its origin,
#: between the axles, and up off the road.
_BOX_LOCATION = (1.3, 0.0, 0.8)


def _box_front(actor: _FakeActor, transform: Any = None) -> tuple[float, float]:
    """The CARLA middle of *actor*'s box front, its origin at *transform*
    (where it stands, by default)."""
    tf = transform if transform is not None else actor.get_transform()
    location = getattr(actor.bounding_box, "location", None)
    forward = float(actor.bounding_box.extent.x) + (location.x if location else 0.0)
    right = location.y if location else 0.0
    yaw = math.radians(tf.rotation.yaw)
    return (
        tf.location.x + forward * math.cos(yaw) - right * math.sin(yaw),
        tf.location.y + forward * math.sin(yaw) + right * math.cos(yaw),
    )


def _sumo_bumper(backend: Any, sumo_id: str) -> tuple[float, float]:
    """Where SUMO has *sumo_id*'s front bumper, in CARLA's frame."""
    x, y = backend._traci.vehicle.getPosition(sumo_id)
    return sumo_xy_to_carla(x, y, backend._offset)


def _carla_yaw(backend: Any, sumo_id: str) -> float:
    return float(backend._traci.vehicle.getAngle(sumo_id)) - 90.0


@needs_sumo
@pytest.mark.parametrize("box_location", [None, _BOX_LOCATION])
def test_teleport_puts_the_box_front_at_sumos_front_bumper(
    crossroads: Path, tmp_path: Path, box_location: Any
) -> None:
    """The car's box -- not its origin -- is where SUMO's vehicle is, and the
    ego is in SUMO where its box front is; an actor whose box is centred on
    its origin is placed as before."""
    backend, world, npc, ego = _prepared(
        crossroads, tmp_path, box_location=box_location
    )
    sumo_id = next(iter(backend._driven))
    ego_id = next(iter(backend._external))
    tc = backend._traci
    try:
        for i in range(40):
            backend.tick(world, i * 0.05)
        speed = float(tc.vehicle.getSpeed(sumo_id))
        assert speed > 1.0
        # Put a tick's travel behind, which its constant velocity covers.
        fx, fy = _box_front(npc)
        yaw = math.radians(npc.transform.rotation.yaw)
        fx, fy = fx + math.cos(yaw) * speed * 0.05, fy + math.sin(yaw) * speed * 0.05
        assert (fx, fy) == pytest.approx(_sumo_bumper(backend, sumo_id), abs=0.02)
        # The ego, published, is in SUMO with its bumper at its box front.
        assert tc.vehicle.getPosition(ego_id) == pytest.approx(
            carla_xy_to_sumo(*_box_front(ego), backend._offset), abs=0.1
        )
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize("box_location", [None, _BOX_LOCATION])
def test_physics_mode_steers_origin_to_origin(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    box_location: Any,
) -> None:
    """A car whose box front is at SUMO's front bumper is where it should be
    (no error to correct), and one put back on its SUMO vehicle is put with
    its box front there."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo import backend as backend_module

    errors: list[float] = []
    longitudinal = backend_module.longitudinal

    def record(**kwargs: Any) -> Any:
        errors.append(kwargs["longitudinal_error"])
        return longitudinal(**kwargs)

    moves: list[SimpleNamespace] = []

    def apply_transform(actor_id: int, transform: Any) -> SimpleNamespace:
        moves.append(SimpleNamespace(actor_id=actor_id, transform=transform))
        return moves[-1]

    monkeypatch.setattr(backend_module, "longitudinal", record)
    monkeypatch.setattr(carla.command, "ApplyTransform", apply_transform)
    client = _BatchClient()
    _CLIENT["client"] = client
    try:
        backend, world, npc, _ego = _prepared(
            crossroads, tmp_path, vehicle_control="physics", box_location=box_location
        )
    finally:
        _CLIENT.clear()
    sumo_id = next(iter(backend._driven))
    try:
        for i in range(10):
            backend.tick(world, i * 0.05)
        bx, by = _sumo_bumper(backend, sumo_id)
        yaw = _carla_yaw(backend, sumo_id)
        # Its origin where its box front lands on the bumper.
        reach = 2.3 + (box_location[0] if box_location else 0.0)
        heading = math.radians(yaw)
        ox, oy = bx - math.cos(heading) * reach, by - math.sin(heading) * reach
        npc.transform = _carla_transform(ox, oy, yaw)
        errors.clear()
        backend._drive(npc, sumo_id, backend._length(npc))
        assert errors and errors[-1] == pytest.approx(0.0, abs=1e-4)

        # Fallen 20 m behind: put back with its box front on the bumper.
        npc.transform = _carla_transform(
            ox - math.cos(heading) * 20.0, oy - math.sin(heading) * 20.0, yaw
        )
        moves.clear()
        backend._drive(npc, sumo_id, backend._length(npc))
        placed = [m.transform for m in moves if m.actor_id == npc.id]
        assert placed
        assert _box_front(npc, placed[-1]) == pytest.approx((bx, by), abs=1e-4)
    finally:
        backend._commands = []
        backend.close()


@needs_sumo
def test_a_mirror_is_spawned_with_its_box_where_sumos_vehicle_is(
    crossroads: Path, tmp_path: Path
) -> None:
    """The first mirror of a blueprint is spawned at a guess and put right at
    once; the next ones are spawned where they belong."""
    backend, world, _npc, _ego = _prepared(
        crossroads,
        tmp_path,
        period_s=1.0,
        max_vehicles=3,
        vehicle_control="physics",
        box_location=_BOX_LOCATION,
    )
    tc = backend._traci
    checked: set[int] = set()
    try:
        for i in range(200):
            backend.tick(world, i * 0.05)
            for sumo_id, mirror in backend._ambient.items():
                if mirror.id in checked:
                    continue
                # The tick it was spawned on: not steered yet.
                checked.add(mirror.id)
                bx, by = _sumo_bumper(backend, sumo_id)
                yaw = math.radians(_carla_yaw(backend, sumo_id))
                # SUMO gives the position the vehicle had at the start of the
                # step until the next: its bumper with its type's length, not
                # with the mirror's it was given as the mirror spawned (#4423).
                type_id = str(tc.vehicle.getTypeID(sumo_id)).split("@", 1)[0]
                half = float(tc.vehicletype.getLength(type_id)) / 2.0
                cx, cy = (
                    mirror.transform.location.x + 1.3 * math.cos(yaw),
                    mirror.transform.location.y + 1.3 * math.sin(yaw),
                )
                assert (cx + half * math.cos(yaw), cy + half * math.sin(yaw)) == (
                    pytest.approx((bx, by), abs=1e-4)
                )
        assert len(checked) >= 2
        # Spawned where it stands but for the first: its box was a guess.
        spawned = [(a.transform, at) for a, at in zip(world.spawned, world.spawned_at)]
        assert spawned[0][0].location.x != pytest.approx(spawned[0][1].location.x)
        for now, at in spawned[1:]:
            assert (now.location.x, now.location.y) == pytest.approx(
                (at.location.x, at.location.y)
            )
    finally:
        backend.close()


def test_a_spawn_puts_the_box_at_the_centre_it_is_given() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    world = _FakeWorld([])
    world.box_location = _BOX_LOCATION
    centre = Pose2D(10.0, 20.0, 0.0, 90.0)
    for _ in range(2):
        actor = backend._spawn_at_centre(world, _Blueprint(), "vehicle.fake", centre)
        tf = actor.get_transform()
        assert (tf.location.x, tf.location.y) == pytest.approx((10.0, 18.7))
        assert tf.location.z == pytest.approx(0.05)  # just above the road (#1003)
    # The first at the centre, as its blueprint has no box to read; the
    # second where it belongs straight away.
    assert world.spawned_at[0].location.y == pytest.approx(20.0)
    assert world.spawned_at[1].location.y == pytest.approx(18.7)
    # No offset: spawned at the centre, as before.
    plain = backend._spawn_at_centre(
        _FakeWorld([]), _Blueprint("vehicle.b"), "vehicle.b", centre
    )
    assert (plain.transform.location.x, plain.transform.location.y) == pytest.approx(
        (10.0, 20.0)
    )


class _KerbWorld(_FakeWorld):
    """Refuses a spawn whose wheels would touch the kerb: one below *floor*."""

    def __init__(self, floor: float) -> None:
        super().__init__([])
        self.floor = floor

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> Any:
        if transform.location.z < self.floor:
            self.spawn_attempts += 1
            return None
        return super().try_spawn_actor(blueprint, transform)


def test_a_spawn_is_as_near_the_road_as_carla_takes_it() -> None:
    # Spawned high, a mirror falls onto the road and loses its speed (#1003):
    # the lowest lift CARLA takes, higher only when it refuses one.
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    centre = Pose2D(10.0, 20.0, 0.0, 90.0)
    world = _KerbWorld(floor=0.1)
    actor = backend._spawn_at_centre(world, _Blueprint(), "vehicle.fake", centre)
    assert actor.get_transform().location.z == pytest.approx(0.2)
    assert world.spawn_attempts == 2
    nowhere = _KerbWorld(floor=1.0)
    assert (
        backend._spawn_at_centre(nowhere, _Blueprint(), "vehicle.fake", centre) is None
    )
    assert nowhere.spawn_attempts == 3


@needs_sumo
@pytest.mark.parametrize("box_location", [None, _BOX_LOCATION])
def test_background_vehicles_are_where_their_mirrors_origins_are(
    crossroads: Path, tmp_path: Path, box_location: Any
) -> None:
    """At their CARLA origin, as the TrafficManager backend's: the box it
    turns into ends at SUMO's front bumper."""
    backend, world, _npc, _ego = _prepared(
        crossroads, tmp_path, box_location=box_location
    )
    tc = backend._traci
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert handle is not None
        for i in range(5):
            backend.tick(world, i * 0.05)
        assert handle in backend._ambient
        x, y, _z = backend.background_vehicles(world)[handle]
        yaw = math.radians(_carla_yaw(backend, handle))
        reach = float(tc.vehicle.getLength(handle)) / 2.0 + (
            box_location[0] if box_location else 0.0
        )
        assert (x + reach * math.cos(yaw), y + reach * math.sin(yaw)) == (
            pytest.approx(_sumo_bumper(backend, handle), abs=1e-4)
        )
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize("box_offset", [(0.0, 0.0), (1.3, 0.0)])
def test_a_background_vehicle_is_spawned_with_its_origin_at_the_transform(
    crossroads: Path, tmp_path: Path, box_offset: tuple[float, float]
) -> None:
    """The transform is the vehicle's origin, as the TrafficManager backend
    spawns it and as background_vehicles gives it back: SUMO is asked for the
    bumper half a length ahead of the box centre its blueprint's offset puts
    ahead of that origin."""
    from autoware_carla_scenario.traffic.sumo import backend as backend_module

    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    asked: list[Pose2D] = []
    background_place = backend._background_place

    def record(pose: Pose2D, *args: Any, **kwargs: Any) -> Any:
        asked.append(pose)
        return background_place(pose, *args, **kwargs)

    backend._background_place = record
    backend._blueprint_offsets[backend._config.blueprint] = box_offset
    try:
        handle = backend.spawn_background(
            world, _carla_transform(-60.0, 5.25, 0.0), speed_kmh=20.0
        )
        assert handle is not None
        half = backend_module._BACKGROUND_LENGTH_M / 2.0
        assert carla_xy_to_sumo(-60.0 + box_offset[0] + half, 5.25) == pytest.approx(
            (asked[0].x, asked[0].y)
        )
    finally:
        backend.close()


@pytest.mark.parametrize("box_location", [None, _BOX_LOCATION])
def test_the_estimated_rear_axle_is_measured_from_the_origin(
    box_location: Any,
) -> None:
    """Without CARLA's wheels, the rear axle is half a wheelbase behind the
    box centre -- from the origin pure pursuit steers by, that is the box's
    offset further forward."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    actor = _FakeActor(_carla_transform(0.0, 0.0, 0.0), box_location=box_location)
    state = backend._geometry(actor)
    forward = box_location[0] if box_location else 0.0
    assert state["rear_offset"] == pytest.approx(forward - 0.29 * 4.6)
    assert state["wheel_base"] == pytest.approx(0.58 * 4.6)


class _WheeledActor(_FakeActor):
    """A :class:`_FakeActor` whose physics control reports its wheels'
    locations: 1.4 m ahead of and behind its origin, 0.8 m to either side and
    0.3 m up, in world coordinates times *scale* (1 for metres, 100 for
    centimetres)."""

    def __init__(self, transform: Any, scale: float) -> None:
        super().__init__(transform)
        location, yaw = transform.location, math.radians(transform.rotation.yaw)

        def wheel(forward: float, right: float) -> SimpleNamespace:
            x = location.x + forward * math.cos(yaw) - right * math.sin(yaw)
            y = location.y + forward * math.sin(yaw) + right * math.cos(yaw)
            return SimpleNamespace(
                location=SimpleNamespace(
                    x=x * scale, y=y * scale, z=(location.z + 0.3) * scale
                ),
                max_steer_angle=60.0,
            )

        self.physics = SimpleNamespace(
            wheels=[
                wheel(1.4, -0.8),
                wheel(1.4, 0.8),
                wheel(-1.4, -0.8),
                wheel(-1.4, 0.8),
            ],
            steering_curve=[],
            torque_curve=[],
        )

    def get_physics_control(self) -> Any:
        return self.physics

    def apply_physics_control(self, physics: Any) -> None:
        pass


@pytest.mark.parametrize(
    ("x", "y", "yaw"),
    [(200.0, 300.0, 0.0), (-50.0, 120.0, 90.0), (1.47, 300.0, 0.0), (1.53, 0.0, 0.0)],
)
@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_the_wheels_give_the_rear_axle_in_metres_or_centimetres(
    scale: float, x: float, y: float, yaw: float
) -> None:
    """CARLA 1.0 and mini_carla report their wheels in world metres, CARLA
    0.9.x in world centimetres: either gives the wheelbase and the rear
    axle, also where centimetres read as metres would put the rear axle a
    plausible distance behind (the car about 1.5 m from the world origin
    along its heading, #3043)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    state = backend._geometry(_WheeledActor(_carla_transform(x, y, yaw), scale))
    assert state["wheel_base"] == pytest.approx(2.8)
    assert state["rear_offset"] == pytest.approx(-1.4)
    assert state["max_steer_rad"] == pytest.approx(math.radians(60.0))


def test_carla_light_states_reach_sumo_as_typesafe_carla_reports_them() -> None:
    """typesafe_carla's ``TrafficLight.get_state()`` gives a plain int."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    class _Lights:
        def __init__(self) -> None:
            self.states = {"tls": "rrrr"}

        def getRedYellowGreenState(self, tls: str) -> str:
            return self.states[tls]

        def setRedYellowGreenState(self, tls: str, state: str) -> None:
            self.states[tls] = state

    def light(state: Any) -> SimpleNamespace:
        return SimpleNamespace(get_state=lambda: int(state))

    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._traci = SimpleNamespace(trafficlight=_Lights())
    backend._crossing_links = {}
    backend._bicycle_rides = {}
    backend._permissive_links = {}
    backend._own_programs = {}
    backend._signals = {
        ("tls", 0): (light(carla.TrafficLightState.Green),),
        ("tls", 1): (light(carla.TrafficLightState.Yellow),),
        ("tls", 2): (light(carla.TrafficLightState.Unknown),),  # no SUMO state: kept
        # A dark light is SUMO's "off, blinking": its vehicles give way (#2061).
        ("tls", 3): (light(carla.TrafficLightState.Off),),
    }
    backend._signals_to_sumo()
    assert backend._traci.trafficlight.states["tls"] == "Gyro"


def test_a_crossing_walks_only_while_the_roads_it_crosses_are_red() -> None:
    """A crossing's link has no CARLA light: it is green while every vehicle
    link over a road it crosses is red, and red otherwise."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    states = {"tls": "rrrrGG"}
    lights = SimpleNamespace(
        getRedYellowGreenState=lambda tls: states[tls],
        setRedYellowGreenState=lambda tls, state: states.__setitem__(tls, state),
    )
    green = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Green))
    red = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Red))
    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._traci = SimpleNamespace(trafficlight=lights)
    # Links 0-1 drive over the road crossing 4 crosses, 2-3 over crossing 5's.
    backend._crossing_links = {"tls": [(4, [0, 1]), (5, [2, 3])]}
    backend._bicycle_rides = {}
    backend._permissive_links = {}
    backend._own_programs = {}
    backend._signals = {
        ("tls", 0): (green,),
        ("tls", 1): (red,),
        ("tls", 2): (red,),
        ("tls", 3): (red,),
    }
    backend._signals_to_sumo()
    assert states["tls"] == "GrrrrG"


class _GhostActor:
    """Another handle to a vehicle destroyed elsewhere: it raises nothing,
    reads the origin, and only ``is_alive`` says it is gone (#2245)."""

    def __init__(self, actor_id: int) -> None:
        self.id = actor_id
        self.is_alive = False
        self.moved = 0

    def get_location(self) -> Any:
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)

    def get_transform(self) -> Any:
        self.moved += 1
        return _carla_transform(0.0, 0.0, 0.0)

    def get_velocity(self) -> Any:
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)


class _GhostVehicles:
    def __init__(self) -> None:
        self.removed: list[str] = []
        self.moved: list[str] = []

    def remove(self, sumo_id: str) -> None:
        self.removed.append(sumo_id)

    def moveToXY(self, sumo_id: str, *args: Any) -> None:
        self.moved.append(sumo_id)


def test_a_published_vehicle_destroyed_elsewhere_leaves_sumo() -> None:
    """Not moved to the map's origin every step: it leaves SUMO, and is not
    parked to come back up (#2245)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    vehicles = _GhostVehicles()
    backend._traci = SimpleNamespace(vehicle=vehicles)
    ghost = _GhostActor(7)
    backend._external = {"vehicle_7": ghost}
    backend._push_external()
    assert vehicles.removed == ["vehicle_7"]
    assert vehicles.moved == [] and ghost.moved == 0
    assert backend._external == {} and backend._parked == {}


def test_a_parked_vehicle_destroyed_elsewhere_does_not_come_up() -> None:
    """Read at the origin, it is above the hiding depth: without is_alive it
    would join SUMO there (#2245)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    vehicles = _GhostVehicles()
    backend._traci = SimpleNamespace(vehicle=vehicles)
    ghost = _GhostActor(8)
    backend._parked = {8: (ghost, None)}
    backend._bring_in()
    assert backend._parked == {} and backend._arriving == {}
    assert vehicles.moved == []


class _CrossingPersons:
    """TraCI's persons for one person moved onto a crossing: SUMO gives it the
    crossing's backward angle (the SUMO 1.28 crash workaround of
    _person_angle()), whichever way it walks."""

    def __init__(self, x: float, y: float, angle: float) -> None:
        self.x, self.y, self.angle = x, y, angle

    def getPosition3D(self, person: str) -> tuple[float, float, float]:
        return (self.x, self.y, 0.0)

    def getAngle(self, person: str) -> float:
        return self.angle


def _walked_on_a_crossing() -> tuple[Any, _CrossingPersons, _FakeActor, _Entity]:
    """A scenario pedestrian SUMO walks, facing north across the road (CARLA
    yaw -90, SUMO angle 0), its person on a crossing SUMO points south."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    persons = _CrossingPersons(-50.0, -6.0, 180.0)
    backend._traci = SimpleNamespace(person=persons)
    walker = _FakeActor(
        _carla_transform(-50.0, 8.25, -90.0), "pedestrian1", "walker.pedestrian.0001"
    )
    entity = _Entity(walker, "pedestrian1")
    backend._walked = {"person0": entity}
    backend._running = True
    return backend, persons, walker, entity


def test_a_walked_pedestrian_on_a_crossing_keeps_its_walk_heading() -> None:
    """Its walker faces, and is driven, the way the walk goes, not along the
    crossing's backward angle SUMO has its person at; only the position is
    SUMO's (#2448)."""
    backend, persons, walker, entity = _walked_on_a_crossing()
    assert backend.walk_straight(entity, 1.5)
    assert backend._walking["person0"][2] == pytest.approx(0.0)
    backend._follow_walked()
    transform = walker.transform
    assert transform.rotation.yaw == pytest.approx(-90.0)
    assert walker.control.direction.x == pytest.approx(0.0, abs=1e-9)
    assert walker.control.direction.y == pytest.approx(-1.0)
    # Where SUMO has it (CARLA's y mirrored), a step behind along the walk.
    assert transform.location.x == pytest.approx(-50.0)
    assert transform.location.y == pytest.approx(6.0 + 1.5 * 0.05)
    # A walk given a yaw (turning back) faces that way.
    assert backend.walk_straight(entity, 1.5, yaw_deg=90.0)
    backend._follow_walked()
    assert walker.transform.rotation.yaw == pytest.approx(90.0)
    assert walker.control.direction.y == pytest.approx(1.0)


def test_a_stopped_walked_pedestrian_on_a_crossing_keeps_its_heading() -> None:
    backend, persons, walker, entity = _walked_on_a_crossing()
    assert backend.walk_straight(entity, 1.5)
    backend._follow_walked()
    assert backend.walk_straight(entity, 0.0)
    assert backend._walking == {}
    assert walker.transform.rotation.yaw == pytest.approx(-90.0)
    assert walker.transform.location.y == pytest.approx(6.0)
    assert walker.control.speed == 0.0
    # Stopped before it was ever sent on a walk: the way its walker faces.
    backend, persons, walker, entity = _walked_on_a_crossing()
    assert backend.walk_straight(entity, 0.0)
    assert walker.transform.rotation.yaw == pytest.approx(-90.0)


def test_a_destroyed_focus_actor_is_no_focus_at_the_origin() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    backend._external = {"vehicle_9": _GhostActor(9)}
    assert backend._focus(True) == ([], [])


def _program_backend(
    program: list[tuple[str, float]],
    phase: int,
    next_switch: float,
    lights: dict[int, Any],
    *,
    rides: Any = None,
    crossings: Any = None,
    readable: bool = True,
) -> tuple[Any, dict[str, str], list[float]]:
    """A backend whose tls ``tls`` runs the fixed-time *program*, in *phase*
    until *next_switch*, with *lights* switching some of its links; and the
    states set, and its clock."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    states = {"tls": program[phase][0]}
    clock = [0.0]
    logic = SimpleNamespace(
        programID="0",
        phases=[SimpleNamespace(state=s, duration=d) for s, d in program],
    )

    def next_switch_of(tls: str) -> float:
        if not readable:
            raise RuntimeError("no next switch")
        return next_switch

    trafficlight = SimpleNamespace(
        getRedYellowGreenState=lambda tls: states[tls],
        setRedYellowGreenState=lambda tls, state: states.__setitem__(tls, state),
        getAllProgramLogics=lambda tls: [
            SimpleNamespace(programID="off", phases=[]),
            logic,
        ],
        getProgram=lambda tls: "0",
        getPhase=lambda tls: phase,
        getNextSwitch=next_switch_of,
    )
    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._traci = SimpleNamespace(
        trafficlight=trafficlight,
        simulation=SimpleNamespace(getTime=lambda: clock[0]),
    )
    backend._crossing_links = crossings or {}
    backend._bicycle_rides = rides or {}
    backend._signals = {("tls", index): (light,) for index, light in lights.items()}
    backend._permissive_links = backend._match_permissive()
    backend._own_programs = backend._match_own_programs()
    return backend, states, clock


def test_unmatched_links_of_a_partly_matched_junction_run_sumos_own_program(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Once a junction's state is set SUMO runs a fixed program there: the
    links no CARLA light switches go on with the program it had, phase by
    phase, instead of holding their first state for the run (#2245)."""
    import typesafe_carla.carla as carla

    red = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Red))
    program = [("GGrr", 10.0), ("yyrr", 3.0), ("rrGG", 10.0), ("rryy", 3.0)]
    with caplog.at_level(logging.INFO):
        backend, states, clock = _program_backend(
            program, phase=0, next_switch=4.0, lights={0: red}
        )
    assert "tls (1, 2, 3)" in caplog.text
    seen = []
    for now in (0.0, 4.5, 7.5, 17.5, 21.0, 30.5):
        clock[0] = now
        backend._signals_to_sumo()
        seen.append(states["tls"])
    # Link 0 is CARLA's red throughout; 1-3 follow SUMO's own program.
    assert seen == ["rGrr", "ryrr", "rrGG", "rryy", "rGrr", "ryrr"]


def test_a_junction_whose_program_cannot_be_read_says_its_links_hold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import typesafe_carla.carla as carla

    red = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Red))
    with caplog.at_level(logging.WARNING):
        backend, states, clock = _program_backend(
            [("GGrr", 10.0), ("rrGG", 10.0)],
            phase=0,
            next_switch=10.0,
            lights={0: red},
            readable=False,
        )
    assert backend._own_programs == {}
    assert "link(s) 1, 2, 3 of junction tls" in caplog.text
    assert "keep the state they have now" in caplog.text
    clock[0] = 15.0
    backend._signals_to_sumo()
    assert states["tls"] == "rGrr"


def test_a_junction_whose_links_are_all_followed_reads_no_program() -> None:
    """Every link set by a CARLA light, a ride or a crossing: nothing runs on
    SUMO's own program."""
    import typesafe_carla.carla as carla

    green = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Green))
    backend, states, _clock = _program_backend(
        [("rrrG", 10.0)],
        phase=0,
        next_switch=10.0,
        lights={0: green, 1: green},
        rides={"tls": [(2, "with", [0])]},
        crossings={"tls": [(3, [0, 1])]},
    )
    assert backend._own_programs == {}
    backend._signals_to_sumo()
    assert states["tls"] == "GGgr"


def _permissive_backend(
    program: list[str], start: str, lights: dict[int, Any]
) -> tuple[Any, dict[str, str]]:
    """A backend whose tls ``tls`` runs *program*, shows *start*, and has
    *lights* switching its links, with its permissive links matched."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    states = {"tls": start}
    logic = SimpleNamespace(phases=[SimpleNamespace(state=s) for s in program])
    trafficlight = SimpleNamespace(
        getRedYellowGreenState=lambda tls: states[tls],
        setRedYellowGreenState=lambda tls, state: states.__setitem__(tls, state),
        getAllProgramLogics=lambda tls: [logic],
    )
    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._traci = SimpleNamespace(trafficlight=trafficlight)
    backend._crossing_links = {}
    backend._bicycle_rides = {}
    backend._signals = {("tls", index): (light,) for index, light in lights.items()}
    backend._permissive_links = backend._match_permissive()
    backend._own_programs = {}
    return backend, states


def test_a_permissive_green_stays_one_after_a_red() -> None:
    """A link SUMO's program gives a permissive green (``g``) gets one on
    every CARLA Green, also after it has shown yellow and red."""
    import typesafe_carla.carla as carla

    shown = [carla.TrafficLightState.Green]
    light = SimpleNamespace(get_state=lambda: int(shown[0]))
    backend, states = _permissive_backend(
        ["Gg", "yy", "rr"], "Gg", {0: light, 1: light}
    )
    assert backend._permissive_links == {"tls": {1}}
    seen = []
    for state in (
        carla.TrafficLightState.Green,
        carla.TrafficLightState.Yellow,
        carla.TrafficLightState.Red,
        carla.TrafficLightState.Green,
    ):
        shown[0] = state
        backend._signals_to_sumo()
        seen.append(states["tls"])
    assert seen == ["Gg", "yy", "rr", "Gg"]


def test_a_permissive_green_comes_from_the_program_not_the_first_phase() -> None:
    """A link whose permissive green is in a later phase than the one SUMO
    starts in still gets ``g``; a link never ``g`` gets ``G``."""
    import typesafe_carla.carla as carla

    green = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Green))
    backend, states = _permissive_backend(
        ["Grr", "yrr", "rGg", "ryy"], "Grr", {0: green, 1: green, 2: green}
    )
    assert backend._permissive_links == {"tls": {2}}
    backend._signals_to_sumo()
    assert states["tls"] == "GGg"


def test_a_protected_then_permissive_turn_gets_the_permissive_green() -> None:
    """A link ``G`` in one phase and ``g`` in another yields on a CARLA
    Green: the Green does not say which phase it is."""
    import typesafe_carla.carla as carla

    green = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Green))
    backend, states = _permissive_backend(
        ["GrG", "yry", "GGg", "yyy", "rrr"], "GrG", {0: green, 2: green}
    )
    assert backend._permissive_links == {"tls": {2}}
    backend._signals_to_sumo()
    assert states["tls"] == "Grg"


def test_only_links_carlas_lights_switch_are_matched_as_permissive() -> None:
    import typesafe_carla.carla as carla

    green = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Green))
    backend, _states = _permissive_backend(["ggg", "rrr"], "ggg", {1: green})
    assert backend._permissive_links == {"tls": {1}}
    backend, _states = _permissive_backend(["GGr", "rrG"], "GGr", {0: green})
    assert backend._permissive_links == {}


def test_sumo_light_states_are_sent_to_carla_only_when_they_change() -> None:
    """``set_state()`` is an RPC: a light is set once per tick at most, and only
    when it shows something else -- also when a scenario switched it."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    class _Light:
        def __init__(self) -> None:
            self.state = int(carla.TrafficLightState.Red)
            self.sets = 0

        def get_state(self) -> int:
            return self.state

        def set_state(self, state: Any) -> None:
            self.sets += 1
            self.state = int(state)

    lights = SimpleNamespace(states={"tls": "GGr"})
    lights.getRedYellowGreenState = lambda tls: lights.states[tls]
    two_links, one_link = _Light(), _Light()
    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._traci = SimpleNamespace(trafficlight=lights)
    backend._signals = {
        ("tls", 0): (two_links,),
        ("tls", 1): (two_links,),
        ("tls", 2): (one_link,),
    }
    backend._light_states = {}
    backend._held_lights = set()
    backend._overridden_lights = set()
    backend._signals_to_carla()
    assert (two_links.sets, one_link.sets) == (1, 0)
    assert two_links.state == int(carla.TrafficLightState.Green)
    backend._signals_to_carla()  # nothing changed
    assert (two_links.sets, one_link.sets) == (1, 0)
    two_links.state = int(carla.TrafficLightState.Red)  # a scenario's action
    lights.states["tls"] = "GGy"
    backend._signals_to_carla()
    assert (two_links.sets, one_link.sets) == (2, 1)
    assert two_links.state == int(carla.TrafficLightState.Green)
    assert one_link.state == int(carla.TrafficLightState.Yellow)


class _SwitchedLight:
    """A CARLA traffic light a scenario may switch: its state, frozen or not."""

    def __init__(self, opendrive_id: str, state: Any, *, frozen: bool = False) -> None:
        self.opendrive_id = opendrive_id
        self.state = int(state)
        self.frozen = frozen

    def get_opendrive_id(self) -> str:
        return self.opendrive_id

    def get_state(self) -> int:
        return self.state

    def set_state(self, state: Any) -> None:
        self.state = int(state)

    def is_frozen(self) -> bool:
        return self.frozen

    def freeze(self, frozen: bool) -> None:
        self.frozen = frozen


def _sumo_driven_lights(
    signals: dict[tuple[str, int], Any], states: dict[str, str]
) -> tuple[Any, SimpleNamespace]:
    """A backend under ``traffic_light_authority=sumo`` setting *signals*
    from SUMO's *states*, by tls id (changed in place)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    lights = SimpleNamespace(getRedYellowGreenState=lambda tls: states[tls])
    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._traci = SimpleNamespace(trafficlight=lights)
    # Each link claimed by one light, as _match_signals keeps them.
    backend._signals = {link: (light,) for link, light in signals.items()}
    backend._light_states = {}
    backend._held_lights = set()
    backend._overridden_lights = set()
    return backend, lights


def test_a_light_switched_behind_sumos_back_is_named_once_when_set_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#3451: under ``sumo`` authority a scenario's light action is undone on
    the next tick -- by design, but with a warning naming the light, once."""
    import typesafe_carla.carla as carla

    ego_light = _SwitchedLight("201", carla.TrafficLightState.Red)
    other = _SwitchedLight("202", carla.TrafficLightState.Red)
    states = {"tls": "Gr"}
    backend, _ = _sumo_driven_lights({("tls", 0): ego_light, ("tls", 1): other}, states)
    with caplog.at_level(logging.WARNING):
        backend._signals_to_carla()  # SUMO takes the lights over
        # SUMO's own program goes on: nothing to warn about.
        states["tls"] = "yr"
        backend._signals_to_carla()
        states["tls"] = "rG"
        backend._signals_to_carla()
        assert caplog.records == []
        assert ego_light.state == int(carla.TrafficLightState.Red)
        # A TrafficSignalAction switches the ego's light green: set back, named.
        ego_light.state = int(carla.TrafficLightState.Green)
        backend._signals_to_carla()
        assert ego_light.state == int(carla.TrafficLightState.Red)
        (record,) = caplog.records
        assert "1 traffic light(s)" in record.getMessage()
        assert "OpenDRIVE signal 201" in record.getMessage()
        assert "202" not in record.getMessage()
        assert "traffic_light_authority=carla" in record.getMessage()
        # Switched again (a signal controller, every tick): named once only.
        ego_light.state = int(carla.TrafficLightState.Green)
        backend._signals_to_carla()
        assert ego_light.state == int(carla.TrafficLightState.Red)
        assert len(caplog.records) == 1


def test_a_light_the_scenario_held_when_sumo_took_over_is_named(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An init action (``set_all_red``) runs before the backend starts: a light
    frozen then is the scenario's, and named when SUMO first sets it back --
    on the first tick, or, where SUMO showed the same state then, when SUMO
    first changes it; one SUMO never changes is never named, nor one CARLA's
    own cycle left showing another state."""
    import typesafe_carla.carla as carla

    held = _SwitchedLight("201", carla.TrafficLightState.Red)
    running = _SwitchedLight("202", carla.TrafficLightState.Red)
    agreeing = _SwitchedLight("203", carla.TrafficLightState.Green)
    backend, _ = _sumo_driven_lights(
        {("tls", 0): held, ("tls", 1): running, ("tls", 2): agreeing}, {"tls": "GGG"}
    )
    backend._held_lights = {id(held), id(agreeing)}
    with caplog.at_level(logging.WARNING):
        backend._signals_to_carla()
        backend._signals_to_carla()
    assert {held.state, running.state} == {int(carla.TrafficLightState.Green)}
    (record,) = caplog.records
    # The held light SUMO showed the same state anyway was not set back.
    assert "1 traffic light(s)" in record.getMessage()
    assert "OpenDRIVE signal 201" in record.getMessage()


def test_a_held_light_sumo_agreed_with_is_named_when_sumo_changes_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``set_all_red`` holds the ego's light red, SUMO shows red too at first
    and turns it green later: the scenario's red is replaced then, and named
    once.  A held light SUMO never changes is never named."""
    import typesafe_carla.carla as carla

    ego_light = _SwitchedLight("201", carla.TrafficLightState.Red, frozen=True)
    steady = _SwitchedLight("202", carla.TrafficLightState.Red, frozen=True)
    states = {"tls": "rr"}
    backend, _ = _sumo_driven_lights(
        {("tls", 0): ego_light, ("tls", 1): steady}, states
    )
    backend._held_lights = {id(ego_light), id(steady)}
    with caplog.at_level(logging.WARNING):
        backend._signals_to_carla()  # SUMO agrees: nothing set back
        assert caplog.records == []
        states["tls"] = "Gr"
        backend._signals_to_carla()
        assert ego_light.state == int(carla.TrafficLightState.Green)
        (record,) = caplog.records
        assert "1 traffic light(s)" in record.getMessage()
        assert "OpenDRIVE signal 201" in record.getMessage()
        # SUMO's own program goes on: named once only.
        states["tls"] = "yr"
        backend._signals_to_carla()
        states["tls"] = "rr"
        backend._signals_to_carla()
    assert len(caplog.records) == 1
    assert steady.state == int(carla.TrafficLightState.Red)


def test_lights_are_named_in_order_of_their_number() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import _name_order

    names = [
        "OpenDRIVE signal 10",
        "actor 7",
        "OpenDRIVE signal 9",
        "OpenDRIVE signal x",
    ]
    assert sorted(names, key=_name_order) == [
        "OpenDRIVE signal 9",
        "OpenDRIVE signal 10",
        "OpenDRIVE signal x",
        "actor 7",
    ]


@needs_sumo
@pytest.mark.parametrize("authority", ["sumo", "carla"])
def test_a_scenario_light_is_set_back_with_a_warning_only_under_sumo_authority(
    signalled_crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    authority: str,
) -> None:
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo import backend as sumo_backend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    # Switched Off and frozen by the scenario's init action: no state SUMO shows.
    light = _SwitchedLight("1", carla.TrafficLightState.Off, frozen=True)
    backend = sumo_backend.SumoTrafficBackend(
        SumoBackendConfig(
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            traffic_light_authority=authority,
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=signalled_crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    tc = backend._traci

    def match(world: Any) -> dict[tuple[str, int], tuple[Any, ...]]:
        tls = tc.trafficlight.getIDList()[0]
        links = len(tc.trafficlight.getRedYellowGreenState(tls))
        return {(tls, index): (light,) for index in range(links)}

    monkeypatch.setattr(backend, "_match_signals", match)
    world = _FakeWorld([])
    try:
        with caplog.at_level(logging.WARNING, logger=sumo_backend.__name__):
            backend.start(world)
            for i in range(5):
                backend.tick(world, i * 0.05)
    finally:
        backend.close()
    warnings = [
        r.getMessage() for r in caplog.records if "set back to SUMO" in r.getMessage()
    ]
    if authority == "sumo":
        assert light.state != int(carla.TrafficLightState.Off)
        assert len(warnings) == 1
        assert "OpenDRIVE signal 1" in warnings[0]
    else:
        assert light.state == int(carla.TrafficLightState.Off)
        assert warnings == []


class _FakeTrace:
    """roadgen.Trace's ``translate``, for a map whose signal 949 switches two links."""

    def translate(self, fmt: str, element: str, *, to: str) -> list[dict[str, Any]]:
        assert (fmt, to) == ("opendrive", "sumo")
        if element != "signal:949":
            return []  # as roadgen answers for a signal the map does not have
        return [
            {"ref": "tls:j_189", "role": "traffic_light"},
            {"ref": "tls:j_189/13", "role": "link"},
            {"ref": "tls:j_189/12", "role": "link"},
            {"ref": "tls:j_189/12", "role": "link"},
        ]


def test_the_signal_table_reads_a_lights_links_off_the_traces() -> None:
    from autoware_carla_scenario.traffic.sumo.network import SignalTable

    table = SignalTable(_FakeTrace())  # type: ignore[arg-type]  # roadgen.Trace's stand-in
    assert table.links("949") == [("j_189", 12), ("j_189", 13)]
    assert table.links("1") == []


def test_a_network_built_without_traces_has_no_signal_table(tmp_path: Path) -> None:
    from autoware_carla_scenario.traffic.sumo.network import SignalTable, SumoNetwork

    network = SumoNetwork(tmp_path / "network.net.xml", tmp_path / "network.safe")
    assert SignalTable.load(network) is None


def test_carla_lights_are_matched_to_sumo_links_by_their_opendrive_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.traffic.sumo import backend as sumo_backend
    from autoware_carla_scenario.traffic.sumo.network import SignalTable, SumoNetwork

    lights = [
        SimpleNamespace(get_opendrive_id=lambda: "949"),
        SimpleNamespace(get_opendrive_id=lambda: "1"),
    ]
    world = SimpleNamespace(
        get_actors=lambda: SimpleNamespace(
            filter=lambda pattern: lights if pattern == "traffic.traffic_light" else []
        )
    )
    monkeypatch.setattr(
        SignalTable, "load", classmethod(lambda cls, network: cls(_FakeTrace()))
    )
    backend = sumo_backend.SumoTrafficBackend.__new__(sumo_backend.SumoTrafficBackend)
    backend._network = SumoNetwork(Path("network.net.xml"), Path("network.safe"))
    with caplog.at_level("WARNING"):
        matched = backend._match_signals(world)
    assert matched == {("j_189", 12): (lights[0],), ("j_189", 13): (lights[0],)}
    assert "light(s) 1" in caplog.text


class _Waypoint:
    """A CARLA waypoint at (*x*, *y*), *in_junction* or not; ``next()`` steps
    to *ahead* (none: the lane forks), ``previous()`` back to *behind*."""

    def __init__(
        self,
        x: float,
        y: float,
        *,
        in_junction: bool,
        ahead: list[_Waypoint] | None = None,
        behind: list[_Waypoint] | None = None,
    ) -> None:
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=y))
        self.is_junction = in_junction
        self._ahead = ahead or []
        self._behind = behind or []

    def next(self, distance: float) -> list[_Waypoint]:
        return self._ahead

    def previous(self, distance: float) -> list[_Waypoint]:
        return self._behind


def _movement_light(
    opendrive_id: str, exit_xy: tuple[float, float] | None
) -> SimpleNamespace:
    """A CARLA light standing at (0, 0) on a junction's connecting road that
    leaves the junction at *exit_xy*; ``None``: one standing before the
    junction, governing its whole lane."""
    approach = _Waypoint(-2.0, 0.0, in_junction=False)
    if exit_xy is None:
        stop = _Waypoint(0.0, 0.0, in_junction=False, behind=[approach])
    else:
        out = _Waypoint(*exit_xy, in_junction=False)
        middle = _Waypoint(
            exit_xy[0] / 2, exit_xy[1] / 2, in_junction=True, ahead=[out]
        )
        stop = _Waypoint(0.0, 0.0, in_junction=True, ahead=[middle], behind=[approach])
    return SimpleNamespace(
        get_opendrive_id=lambda: opendrive_id,
        get_affected_lane_waypoints=lambda: [stop],
        id=int(opendrive_id),
    )


def _movement_backend(
    out_lanes: dict[int, tuple[str, tuple[float, float]]],
) -> Any:
    """A backend whose junction ``j`` has one link per *out_lanes* entry, from
    lane ``in_0`` into the lane given, which starts at the CARLA point given."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    starts = {
        lane: [carla_xy_to_sumo(*xy, (0.0, 0.0))] for lane, xy in out_lanes.values()
    }
    backend = SumoTrafficBackend()
    backend._offset = (0.0, 0.0)
    backend._net = SimpleNamespace(
        getLane=lambda lane: SimpleNamespace(getShape=lambda: starts[lane])
    )
    backend._traci = SimpleNamespace(
        trafficlight=SimpleNamespace(
            getIDList=lambda: ["j"],
            getControlledLinks=lambda tls: [
                [("in_0", out_lanes[i][0], f":j_{i}_0")] for i in sorted(out_lanes)
            ],
        ),
        simulation=SimpleNamespace(convertRoad=lambda x, y, geo, vclass: ("in", 0, 0)),
    )
    return backend


class _LaneTrace:
    """roadgen's per-lane answer: every signal switches every link of ``j``."""

    def __init__(self, links: int) -> None:
        self._links = links

    def translate(self, fmt: str, element: str, *, to: str) -> list[dict[str, Any]]:
        return [{"ref": f"tls:j/{i}", "role": "link"} for i in range(self._links)]


def test_a_light_on_a_connecting_road_switches_only_its_own_movements_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """roadgen's traces give each light every link leaving its lane: on the
    Nishishinjuku map, light 210 (onto road 67) lost j_1010/8 to light 58 (onto
    road 66), which won by actor order (#3450)."""
    from autoware_carla_scenario.traffic.sumo.network import SignalTable, SumoNetwork

    backend = _movement_backend(
        {
            0: ("66_0", (10.0, 10.0)),
            1: ("67_0", (10.0, -10.0)),
            2: ("67_1", (10.0, -13.0)),
        }
    )
    backend._network = SumoNetwork(Path("network.net.xml"), Path("network.safe"))
    monkeypatch.setattr(
        SignalTable, "load", classmethod(lambda cls, network: cls(_LaneTrace(3)))
    )
    to_66 = _movement_light("58", (10.0, 9.5))
    to_67 = _movement_light("210", (10.5, -10.0))
    for lights in ([to_66, to_67], [to_67, to_66]):  # whatever the actor order
        world = SimpleNamespace(
            get_actors=lambda lights=lights: SimpleNamespace(filter=lambda _: lights)
        )
        assert backend._match_signals(world) == {
            ("j", 0): (to_66,),
            ("j", 1): (to_67,),
            ("j", 2): (to_67,),
        }
    # One standing before the junction governs the whole lane, as does one
    # whose movement leads onto none of its links' lanes.
    before = _movement_light("1", None)
    elsewhere = _movement_light("2", (100.0, 100.0))
    for light in (before, elsewhere):
        world = SimpleNamespace(
            get_actors=lambda light=light: SimpleNamespace(filter=lambda _: [light])
        )
        assert backend._match_signals(world) == {("j", i): (light,) for i in range(3)}


def test_a_link_several_movements_claim_follows_the_nearest_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two connecting roads onto one road, from a lane SUMO has as one: each
    light keeps both links into that road, and each link follows the light
    whose movement leaves the junction nearest its lane, by position as by the
    traces -- not the light both claim it in their most restrictive state,
    which would hold it red while the other is green."""
    import typesafe_carla.carla as carla

    backend = _movement_backend({0: ("248_0", (20.0, 0.0)), 1: ("248_1", (20.0, 3.0))})
    lane_0 = _movement_light("266", (20.0, 0.2))
    lane_1 = _movement_light("268", (20.0, 3.2))
    world = SimpleNamespace(
        get_actors=lambda: SimpleNamespace(filter=lambda _: [lane_1, lane_0])
    )
    matched = backend._match_signals_by_position(world)
    assert matched == {("j", 0): (lane_0, lane_1), ("j", 1): (lane_1, lane_0)}
    assert backend._signal_leads == {("j", 0): 1, ("j", 1): 1}

    states = {"j": "rr"}
    backend._traci.trafficlight.getRedYellowGreenState = lambda tls: states[tls]
    backend._traci.trafficlight.setRedYellowGreenState = (
        lambda tls, state: states.__setitem__(tls, state)
    )
    lane_0.get_state = lambda: int(carla.TrafficLightState.Green)
    lane_1.get_state = lambda: int(carla.TrafficLightState.Red)
    backend._signals = matched
    with caplog.at_level("WARNING"):
        backend._signals_to_sumo()
    assert states["j"] == "Gr"
    assert "switched by CARLA lights" not in caplog.text


def test_lights_of_no_known_movement_switch_a_link_in_their_most_restrictive_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Lights standing before the junction say nothing of which link is
    theirs: a link they share takes the most restrictive state they show,
    with one warning while they disagree, and none while they agree."""
    import typesafe_carla.carla as carla

    backend = _movement_backend({0: ("out_0", (20.0, 0.0))})
    first, second = _movement_light("1", None), _movement_light("2", None)
    world = SimpleNamespace(
        get_actors=lambda: SimpleNamespace(filter=lambda _: [first, second])
    )
    backend._signals = backend._match_signals_by_position(world)
    assert backend._signals == {("j", 0): (first, second)}
    assert backend._signal_leads == {}

    states = {"j": "G"}
    backend._traci.trafficlight.getRedYellowGreenState = lambda tls: states[tls]
    backend._traci.trafficlight.setRedYellowGreenState = (
        lambda tls, state: states.__setitem__(tls, state)
    )
    shown = {"first": "Green", "second": "Green"}
    first.get_state = lambda: int(getattr(carla.TrafficLightState, shown["first"]))
    second.get_state = lambda: int(getattr(carla.TrafficLightState, shown["second"]))
    with caplog.at_level("WARNING"):
        backend._signals_to_sumo()
        assert states["j"] == "G"
        assert "switched by CARLA lights" not in caplog.text
        shown["second"] = "Yellow"
        backend._signals_to_sumo()
        assert states["j"] == "y"
        shown["first"] = "Red"
        backend._signals_to_sumo()
        assert states["j"] == "r"
    assert caplog.text.count("switched by CARLA lights 1, 2") == 1


def test_a_light_whose_movement_cannot_be_followed_keeps_its_whole_lane() -> None:
    backend = _movement_backend({0: ("66_0", (10.0, 10.0)), 1: ("67_0", (10.0, -10.0))})
    light = _movement_light("1", (10.0, -10.0))
    stop = light.get_affected_lane_waypoints()[0]

    def broken(distance: float) -> list[_Waypoint]:
        raise RuntimeError("the server went away")

    stop.next = broken
    world = SimpleNamespace(
        get_actors=lambda: SimpleNamespace(filter=lambda _: [light])
    )
    assert backend._match_signals_by_position(world) == {
        ("j", 0): (light,),
        ("j", 1): (light,),
    }


def test_a_light_with_several_links_shows_them_in_link_order() -> None:
    """Under ``traffic_light_authority=sumo``, whatever order the links were
    matched in: the last link's regular state, by (tls, index)."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    class _Light:
        state = int(carla.TrafficLightState.Red)

        def get_state(self) -> int:
            return self.state

        def set_state(self, state: Any) -> None:
            self.state = int(state)

    for keys in ([("j", 0), ("j", 1)], [("j", 1), ("j", 0)]):
        light = _Light()
        backend = SumoTrafficBackend()
        backend._traci = SimpleNamespace(
            trafficlight=SimpleNamespace(getRedYellowGreenState=lambda tls: "rG")
        )
        backend._signals = {key: (light,) for key in keys}
        backend._signals_to_carla()
        assert light.state == int(carla.TrafficLightState.Green), keys


def test_sumo_drives_every_light_claiming_a_link() -> None:
    """Under ``traffic_light_authority=sumo``, a light whose link follows
    another's movement still shows that link's state."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    class _Light:
        state = int(carla.TrafficLightState.Red)

        def get_state(self) -> int:
            return self.state

        def set_state(self, state: Any) -> None:
            self.state = int(state)

    leading, other = _Light(), _Light()
    backend = SumoTrafficBackend()
    backend._traci = SimpleNamespace(
        trafficlight=SimpleNamespace(getRedYellowGreenState=lambda tls: "G")
    )
    backend._signals = {("j", 0): (leading, other)}
    backend._signal_leads = {("j", 0): 1}
    backend._signals_to_carla()
    assert leading.state == other.state == int(carla.TrafficLightState.Green)


@needs_sumo
def test_a_network_keeps_its_traces_whatever_its_map_is_called(
    crossroads: Path, tmp_path: Path
) -> None:
    """roadgen names its files after the map, and `map` is a name a map can have."""
    import re

    from autoware_carla_scenario.traffic.sumo.network import (
        SignalTable,
        build_network,
    )

    text = crossroads.read_text()
    header = re.search(r"<header\b[^>]*>", text)
    assert header is not None
    named = re.sub(r'\sname="[^"]*"', "", header.group(0)).replace(
        "<header", '<header name="map"', 1
    )
    network = build_network(text.replace(header.group(0), named, 1), tmp_path)
    assert all(path.is_file() for path in network.trace_files), sorted(
        path.name for path in network.net_file.parent.iterdir()
    )
    assert SignalTable.load(network) is not None


# ---------------------------------------------------------------------------
# Mesoscopic far traffic
# ---------------------------------------------------------------------------


class _LeavingEntity(DrivenEntity):
    """A scenario vehicle that lets the backend take its actor away."""

    def __init__(self, actor: _FakeActor, role_name: str) -> None:
        self.actor: Any = actor
        self.role_name = role_name

    def _replace_actor(self, actor: Any) -> bool:
        self.actor = actor
        return True


@pytest.fixture(params=["sumo", "queue"])
def meso_engine(request: pytest.FixtureRequest) -> str:
    """Each model far traffic may run in: SUMO's own, and the queue model."""
    return str(request.param)


def _mesoscopic(
    crossroads: Path, tmp_path: Path, engine: str = "sumo", **options: Any
) -> tuple[Any, _FakeWorld, _LeavingEntity, _FakeActor]:
    """A started backend whose NPC (SUMO's, and free to leave CARLA) drives
    away east from an ego standing at the west end of arm 0, its far traffic
    in *engine*."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    meso = {
        "enabled": True,
        "micro_radius_m": 40.0,
        "meso_radius_m": 50.0,
        "update_interval_s": 0.0,
        "scenario_vehicles": True,
        "engine": engine,
        **options.pop("mesoscopic", {}),
    }
    ego_published = options.pop("ego_published", True)
    npc_attributes = options.pop("npc_attributes", {})
    config = SumoBackendConfig(
        scenario_vehicles="sumo",
        ambient=AmbientTrafficConfig(
            enabled="period_s" in options, period_s=options.pop("period_s", None)
        ),
        traffic_light_authority="none",
        warmup_s=options.pop("warmup_s", 0.0),
        vehicle_control="teleport",
        cache_dir=str(tmp_path / "cache"),
        mesoscopic=MesoscopicConfig(**meso),
        **options,
    )
    backend = SumoTrafficBackend(config)
    backend.prepare(
        TrafficContext(
            xodr_path=crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    npc = _FakeActor(_carla_transform(-80.0, 5.25, 0.0), "npc", "vehicle.npc")
    npc.attributes.update(npc_attributes)
    ego = _FakeActor(_carla_transform(-110.0, 1.75, 0.0), str(EGO_ROLE_NAME))
    world = _FakeWorld([npc, ego])
    entity = _LeavingEntity(npc, "npc")
    backend.adopt(entity)
    backend.adopt(_Entity(ego, str(EGO_ROLE_NAME)))
    backend.start(world, skip_actor_ids={ego.id} if ego_published else ())
    return backend, world, entity, ego


@pytest.mark.parametrize(
    ("binary", "headless"),
    [
        ("sumo", "sumo"),
        ("/opt/sumo/bin/sumo", "/opt/sumo/bin/sumo"),
        ("sumo-gui", "sumo"),
        ("/opt/sumo/bin/sumo-gui", "/opt/sumo/bin/sumo"),
        ("C:/sumo/bin/sumo-gui.exe", "C:/sumo/bin/sumo.exe"),
    ],
)
def test_the_mesoscopic_sumo_runs_without_a_window(binary: str, headless: str) -> None:
    from autoware_carla_scenario.traffic.sumo.backend import _headless

    assert _headless(binary) == headless


@needs_sumo
def test_sumo_gui_opens_no_window_for_the_mesoscopic_model(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2637: ``binary: sumo-gui`` started the mesoscopic SUMO in a window
    too (and killed it 5 s after the run's end)."""
    from autoware_carla_scenario.traffic.sumo import backend as backend_module

    started: list[str] = []
    build = backend_module.build_mesoscopic_engine

    def recording(request: Any) -> Any:
        started.append(request.binary)
        return build(request)

    monkeypatch.setattr(backend_module, "build_mesoscopic_engine", recording)
    # A `sumo-gui` and a `sumo` side by side, each the real (headless) sumo:
    # no display here, and libsumo would try sumo-gui's in-process GUI.
    real = backend_module.sumo_home() / "bin" / "sumo"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("sumo-gui", "sumo"):
        wrapper = bin_dir / name
        wrapper.write_text(f'#!/bin/sh\nexec "{real}" "$@"\n')
        wrapper.chmod(0o755)
    backend, _world, _entity, _ego = _mesoscopic(
        crossroads,
        tmp_path,
        "sumo",
        use_libsumo=False,
        binary=str(bin_dir / "sumo-gui"),
    )
    try:
        assert started == [str(bin_dir / "sumo")]
    finally:
        backend.close()


def _tick_until(backend: Any, world: _FakeWorld, done: Any, ticks: int = 600) -> None:
    for i in range(ticks):
        backend.tick(world, i * 0.05)
        if done():
            return
    raise AssertionError("never happened")


@needs_sumo
def test_a_far_vehicle_leaves_sumo_and_carla_and_comes_back_near(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    backend, world, entity, ego = _mesoscopic(crossroads, tmp_path, meso_engine)
    tc = backend._traci
    npc = entity.actor
    (sumo_id,) = backend._driven
    try:
        assert entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC
        # Driving east, away from the ego: more than 50 m off, it goes.
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC,
        )
        assert entity.actor is None and npc.destroyed
        assert sumo_id not in tc.vehicle.getIDList() and sumo_id in backend._meso
        assert backend.fidelity_census() == {"microscopic": 1, "mesoscopic": 1}
        # The queue model drives it on, east.  SUMO's mesoscopic model puts
        # it in at the end of its step (mesoscopic.step_interval_s) and at
        # the start of its segment: it may stand a while first.
        before = backend._meso_carla_pose(sumo_id, backend._now()).x
        for i in range(60):
            backend.tick(world, i * 0.05)
        after = backend._meso_carla_pose(sumo_id, backend._now())
        assert after.x > before + 5.0
        assert after.y == pytest.approx(5.25, abs=2.0)  # an eastbound lane

        # The ego comes near: it is back, in SUMO and as a new actor in CARLA.
        ego.transform = _carla_transform(after.x - 20.0, 1.75, 0.0)
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC,
            ticks=5,
        )
        back = entity.actor
        assert back is not None and back in world.spawned
        assert back.attributes["role_name"] == "npc"
        assert backend._driven[sumo_id] is entity
        assert sumo_id not in backend._meso
        backend.tick(world, 0.0)
        assert sumo_id in tc.vehicle.getIDList()
        assert back.transform.location.x == pytest.approx(after.x, abs=15.0)
    finally:
        backend.close()


@needs_sumo
def test_a_mesoscopic_vehicle_takes_its_manoeuvres_as_far_as_it_can(
    crossroads: Path, tmp_path: Path, meso_engine: str, caplog: pytest.LogCaptureFixture
) -> None:
    backend, world, entity, ego = _mesoscopic(crossroads, tmp_path, meso_engine)
    (sumo_id,) = backend._driven
    try:
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC,
        )
        backend.set_desired_speed(entity, world, 18.0)
        assert backend._meso.vehicle(sumo_id).speed_cap == pytest.approx(5.0)
        backend.change_lane(entity, world, LaneChangeDirection.LEFT)
        assert "no lanes" in caplog.text
        assert not backend.lane_change_finished(entity, world)

        # An action that needs its actor has it at once, wherever it is.
        assert backend.require_microscopic(entity, world)
        assert entity.actor is not None
        assert entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC
        backend.tick(world, 0.0)
        assert backend._traci.vehicle.getSpeed(sumo_id) <= 5.0 + 0.1

        # Released, CARLA drives it: published, and never mesoscopic again.
        backend.release(entity, world)
        assert backend._external[sumo_id] is entity.actor
        for i in range(100):
            backend.tick(world, i * 0.05)
        assert entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC
    finally:
        backend.close()
    assert entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC


@needs_sumo
def test_an_entitys_own_overrides_outlast_a_mesoscopic_round_trip(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    """Overrides given the entity alone -- before it left SUMO, and while it
    was mesoscopic, which was a silent no-op -- are its own again once it is
    back: re-added, it departs with its type's, and the run's draw (#2592)."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, world, entity, _ego = _mesoscopic(crossroads, tmp_path, meso_engine)
    (sumo_id,) = backend._driven
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        backend.override_entity_parameters(
            world, VehicleParameters(reaction_time_s=Spread(1.7)), entity
        )
        assert tc.vehicle.getTau(sumo_id) == pytest.approx(1.7)
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC,
        )
        backend.override_entity_parameters(
            world, VehicleParameters(accel=Spread(1.5)), entity
        )
        assert backend.require_microscopic(entity, world)
        for i in range(3):
            backend.tick(world, i * 0.05)
        assert sumo_id in tc.vehicle.getIDList()
        assert tc.vehicle.getTau(sumo_id) == pytest.approx(1.7)
        assert tc.vehicle.getAccel(sumo_id) == pytest.approx(1.5)
    finally:
        backend.close()
    assert backend._own_overrides == {}


@needs_sumo
def test_a_run_wide_override_given_later_wins_over_an_entitys_own_across_a_round_trip(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    """The one given last wins: a run-wide override of a field an entity's
    own sets spends it, so the round trip does not bring the older one back;
    the fields the run-wide one leaves alone stay the entity's own."""
    from autoware_carla_scenario.traffic.parameters import Spread, VehicleParameters

    backend, world, entity, _ego = _mesoscopic(crossroads, tmp_path, meso_engine)
    (sumo_id,) = backend._driven
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        backend.override_entity_parameters(
            world,
            VehicleParameters(reaction_time_s=Spread(1.7), accel=Spread(1.5)),
            entity,
        )
        backend.override_vehicle_parameters(
            world, VehicleParameters(reaction_time_s=Spread(1.2))
        )
        assert tc.vehicle.getTau(sumo_id) == pytest.approx(1.2)
        assert backend._own_overrides[sumo_id].set_fields() == ["accel"]
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC,
        )
        assert backend.require_microscopic(entity, world)
        for i in range(3):
            backend.tick(world, i * 0.05)
        assert tc.vehicle.getTau(sumo_id) == pytest.approx(1.2)
        assert tc.vehicle.getAccel(sumo_id) == pytest.approx(1.5)
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize("on_call", [True, False])
def test_an_emergency_vehicle_is_as_on_duty_back_from_the_mesoscopic_model(
    crossroads: Path, tmp_path: Path, meso_engine: str, on_call: bool
) -> None:
    """Re-added, its bluelight device and speed mode were its type's: on a
    call, SUMO's vehicles no longer made way for it; off duty, they did, and
    it went through every red light (the device's speed mode 7, #2592)."""
    from autoware_carla_scenario.traffic.sumo.backend import EMERGENCY_REACTION_DIST_M

    backend, world, entity, _ego = _mesoscopic(
        crossroads,
        tmp_path,
        meso_engine,
        npc_attributes={"base_type": "van", "special_type": "emergency"},
    )
    (sumo_id,) = backend._driven
    tc = backend._traci
    reach = "device.bluelight.reactiondist"
    try:
        backend.tick(world, 0.0)
        if on_call:
            backend.set_emergency(entity, True)
            entity.in_emergency = True  # type: ignore[attr-defined]
        mode = int(tc.vehicle.getSpeedMode(sumo_id))
        assert mode == (15 if on_call else 31)
        expected = EMERGENCY_REACTION_DIST_M if on_call else 0.0
        assert float(tc.vehicle.getParameter(sumo_id, reach)) == pytest.approx(expected)
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC,
        )
        assert backend.require_microscopic(entity, world)
        for i in range(3):
            backend.tick(world, i * 0.05)
        assert float(tc.vehicle.getParameter(sumo_id, reach)) == pytest.approx(expected)
        assert int(tc.vehicle.getSpeedMode(sumo_id)) == mode
    finally:
        backend.close()


@needs_sumo
def test_an_ego_sumo_drives_is_a_focus_point_too(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    backend, world, entity, ego = _mesoscopic(
        crossroads, tmp_path, meso_engine, ego_published=False
    )
    try:
        assert backend._external == {} and len(backend._driven) == 2
        ego_entity = next(e for e in backend._driven.values() if e.actor is ego)
        backend.set_desired_speed(ego_entity, world, 0.0)
        # The NPC, 30 m ahead of the ego, leaves once it is 50 m ahead.
        _tick_until(
            backend,
            world,
            lambda: entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC,
        )
        # The ego itself never does: its entity keeps its actor.
        assert not ego.destroyed and len(backend._driven) == 1
    finally:
        backend.close()


@needs_sumo
def test_the_scenarios_vehicles_stay_in_carla_unless_let_go(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    backend, world, entity, _ego = _mesoscopic(
        crossroads, tmp_path, meso_engine, mesoscopic={"scenario_vehicles": False}
    )
    try:
        for i in range(300):
            backend.tick(world, i * 0.05)
        assert entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC
        assert entity.actor is not None and not entity.actor.destroyed
        assert len(backend._meso) == 0
    finally:
        backend.close()


@needs_sumo
def test_a_budget_of_no_microscopic_vehicle_sends_even_a_near_one_away(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    # The NPC starts 30 m from the ego, well within the 40 m radius.
    backend, world, entity, _ego = _mesoscopic(
        crossroads, tmp_path, meso_engine, mesoscopic={"max_microscopic": 0}
    )
    try:
        backend.tick(world, 0.0)
        assert entity.simulation_fidelity is SimulationFidelity.MESOSCOPIC
        assert backend.describe()["mesoscopic"]["engine"] == meso_engine
    finally:
        backend.close()


@needs_sumo
def test_a_background_vehicle_the_queue_model_holds_has_no_height(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    # The queue model places a vehicle on a lane's 2D shape: its height is
    # not known (None), so a sink or a construction zone places it in plan
    # view (#1586).  One SUMO drives has its height.
    backend, world, _entity, _ego = _mesoscopic(crossroads, tmp_path, meso_engine)
    try:
        near = backend.spawn_background(
            world, _carla_transform(-100.0, 5.25, 0.0), speed_kmh=5.0
        )
        far = backend.spawn_background(
            world, _carla_transform(-20.0, 5.25, 0.0), speed_kmh=5.0
        )
        assert near is not None and far is not None
        _tick_until(backend, world, lambda: far in backend._meso)
        vehicles = backend.background_vehicles(world)
        assert vehicles[far][2] is None
        assert near not in backend._meso
        assert isinstance(vehicles[near][2], float)
    finally:
        backend.close()


@needs_sumo
def test_only_the_traffic_near_the_ego_is_in_sumo_and_carla(
    crossroads: Path, tmp_path: Path, meso_engine: str
) -> None:
    backend, world, _entity, ego = _mesoscopic(
        crossroads, tmp_path, meso_engine, period_s=0.5, warmup_s=20.0
    )
    tc = backend._traci
    try:
        for i in range(100):
            backend.tick(world, i * 0.05)
        census = backend.fidelity_census()
        assert census["mesoscopic"] > 0 and census["microscopic"] > 0
        ego_pose = backend._carla_pose_to_sumo(ego)
        ego_x, ego_y = ego_pose.x, ego_pose.y
        own = set(backend._driven) | set(backend._external)
        for sumo_id in tc.vehicle.getIDList():
            if sumo_id not in own:
                x, y = tc.vehicle.getPosition(sumo_id)
                # 50 m, and what one decision's worth of driving adds to it.
                assert math.hypot(x - ego_x, y - ego_y) < 55.0
        alive = [a for a in world.spawned if not a.destroyed]
        assert len(alive) == len([i for i in tc.vehicle.getIDList() if i not in own])
    finally:
        backend.close()
    assert backend._meso is None


# ---------------------------------------------------------------------------
# SUMO's own pedestrians
# ---------------------------------------------------------------------------


def test_the_pedestrian_options_are_checked() -> None:
    config = SumoBackendConfig.from_mapping(
        {"pedestrians": {"enabled": True, "period_s": 2.0, "radius_m": 40.0}}
    )
    assert config.pedestrians.enabled and config.pedestrians.period() == 2.0
    assert PedestrianConfig(persons_per_hour=1800).period() == pytest.approx(2.0)
    assert not SumoBackendConfig().pedestrians.enabled
    with pytest.raises(ValueError):
        PedestrianConfig(radius_m=0.0)


def _walking(
    crossroads: Path,
    tmp_path: Path,
    walkers: Any = None,
    **pedestrians: Any,
) -> tuple[Any, _FakeWorld, _FakeActor]:
    """A started backend generating SUMO pedestrians, with an ego published
    from the west arm; *walkers* are its pedestrian parameters."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    config = SumoBackendConfig(
        traffic_light_authority="none",
        warmup_s=pedestrians.pop("warmup_s", 0.0),
        vehicle_control="teleport",
        cache_dir=str(tmp_path / "cache"),
        ambient=AmbientTrafficConfig(enabled=False),
        pedestrians=PedestrianConfig(enabled=True, period_s=0.5, **pedestrians),
    )
    backend = SumoTrafficBackend(config, pedestrians=walkers)
    backend.prepare(
        TrafficContext(
            xodr_path=crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    ego = _FakeActor(_carla_transform(-100.0, 1.75, 0.0), str(EGO_ROLE_NAME))
    world = _FakeWorld([ego])
    backend.adopt(_Entity(ego, str(EGO_ROLE_NAME)))
    backend.start(world, skip_actor_ids={ego.id})
    return backend, world, ego


def _mirrors(world: _FakeWorld) -> list[_FakeActor]:
    return [
        a
        for a in world.spawned
        if a.attributes["role_name"].startswith("sumo:sumoped") and not a.destroyed
    ]


@needs_sumo
def test_sumos_pedestrians_walk_in_carla_as_walkers(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _ego = _walking(crossroads_with_sidewalks, tmp_path, warmup_s=20.0)
    tc = backend._traci
    try:
        assert (tmp_path / "out" / "sumo" / "pedestrians.rou.xml").is_file()
        for i in range(40):
            backend.tick(world, i * 0.05)
        mirrors = _mirrors(world)
        assert mirrors and len(mirrors) == len(backend._persons)
        for person, walker in backend._persons.items():
            x, y = tc.person.getPosition(person)
            location = walker.transform.location
            # Where SUMO has it (CARLA's y mirrored), a step behind at most.
            assert math.hypot(location.x - x, location.y + y) < 0.5
        walking = [w for w in mirrors if getattr(w, "control", None) is not None]
        assert any(w.control.speed > 0.5 for w in walking)

        # A mirror is CARLA's walker, but not one to publish back into SUMO.
        for walker in mirrors:
            walker.type_id = "walker.pedestrian.0001"
        world.actors.extend(mirrors)
        backend.tick(world, 2.0)
        assert backend._walkers == {}
    finally:
        backend.close()
    assert _mirrors(world) == []
    assert backend._persons == {}


@needs_sumo
def test_only_the_pedestrians_near_the_ego_are_in_carla(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, ego = _walking(
        crossroads_with_sidewalks, tmp_path, warmup_s=60.0, radius_m=40.0
    )
    tc = backend._traci
    try:
        for i in range(100):
            backend.tick(world, i * 0.05)
        assert backend._persons, "no pedestrian came near"
        assert len(backend._persons) < tc.person.getIDCount()
        focus = backend._carla_pose_to_sumo(ego)
        for person in backend._persons:
            x, y = tc.person.getPosition(person)
            assert math.hypot(x - focus.x, y - focus.y) <= 50.0 + 1.0
        limited, world2, _ = _walking(
            crossroads_with_sidewalks,
            tmp_path / "limited",
            warmup_s=60.0,
            max_persons=1,
        )
        try:
            for i in range(10):
                limited.tick(world2, i * 0.05)
            assert len(limited._persons) == 1
        finally:
            limited.close()
    finally:
        backend.close()


def _persons_backend(
    positions: dict[str, tuple[float, float]],
    focus: list[tuple[float, float]],
    **pedestrians: Any,
) -> tuple[Any, list[str]]:
    """A backend whose SUMO persons stand at *positions* (listed in that
    order) and whose focus points are *focus*, with no SUMO or CARLA behind
    it; and the persons whose distance was read."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    read: list[str] = []

    def position(person: str) -> tuple[float, float]:
        read.append(person)
        return positions[person]

    backend = SumoTrafficBackend(
        SumoBackendConfig(pedestrians=PedestrianConfig(enabled=True, **pedestrians))
    )
    backend._traci = SimpleNamespace(
        person=SimpleNamespace(
            getIDList=lambda: list(positions),
            getPosition=position,
            getSpeed=lambda person: 1.0,
        )
    )
    backend._focus_points = lambda: list(focus)  # type: ignore[method-assign]
    backend._person_carla_pose = (  # type: ignore[method-assign]
        lambda person, angle=None: Pose2D(*positions[person], 0.0, 0.0)
    )
    backend._spawn_walker = (  # type: ignore[method-assign]
        lambda world, library, person, pose: SimpleNamespace(id=person)
    )
    backend._walk = lambda walker, pose, speed: None  # type: ignore[method-assign]
    return backend, read


_WORLD = SimpleNamespace(get_blueprint_library=lambda: None)


def test_max_persons_keeps_the_nearest_pedestrians_without_a_radius() -> None:
    """With no radius (the default), ``max_persons`` keeps the nearest
    persons, not the ones whose ids sort first (#3934)."""
    positions = {"a_far": (900.0, 0.0), "m_mid": (0.0, 40.0), "z_near": (3.0, 0.0)}
    backend, _read = _persons_backend(positions, [(0.0, 0.0)], max_persons=2)
    assert backend._person_policy() is None
    backend._sync_persons(_WORLD)
    assert list(backend._persons) == ["z_near", "m_mid"]
    # Measured from the nearest focus point: a vehicle CARLA drives by a_far.
    backend, _read = _persons_backend(
        positions, [(0.0, 0.0), (901.0, 0.0)], max_persons=1
    )
    backend._sync_persons(_WORLD)
    assert list(backend._persons) == ["a_far"]


def test_every_pedestrian_is_mirrored_with_no_limit_and_no_radius() -> None:
    """Neither a limit nor a radius: every person is mirrored, and no
    distance is measured."""
    positions = {"a_far": (900.0, 0.0), "z_near": (3.0, 0.0)}
    backend, read = _persons_backend(positions, [(0.0, 0.0)])
    backend._sync_persons(_WORLD)
    assert sorted(backend._persons) == ["a_far", "z_near"]
    assert read == []


def test_max_persons_keeps_the_first_listed_with_no_focus_point() -> None:
    """No ego yet, nothing to measure from: the first persons SUMO lists, up
    to ``max_persons``, as the cars' limit does."""
    positions = {"z_near": (3.0, 0.0), "a_far": (900.0, 0.0), "m_mid": (0.0, 40.0)}
    backend, read = _persons_backend(positions, [], max_persons=2)
    backend._sync_persons(_WORLD)
    assert list(backend._persons) == ["z_near", "a_far"]
    assert read == []


# ---------------------------------------------------------------------------
# The scenario's pedestrians
# ---------------------------------------------------------------------------


def _scenario_pedestrian(
    network: Path, tmp_path: Path, **options: Any
) -> tuple[Any, _FakeWorld, Any]:
    """A started backend with a scenario pedestrian at the south kerb of the
    west arm, facing across its eastbound lanes (CARLA yaw -90: SUMO north)."""
    from autoware_carla_scenario.entity.pedestrian_entity import (
        PedestrianEntity,
        PedestrianEntityConfig,
    )
    from autoware_carla_scenario.entity._spawn import SpawnTransform
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            traffic_light_authority="none",
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            **options,
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=network,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    walker = _FakeActor(
        _carla_transform(-50.0, 8.25, -90.0), "pedestrian1", "walker.pedestrian.0001"
    )
    walker.bounding_box.extent = _Extent(0.2, 0.2)
    entity = PedestrianEntity(
        PedestrianEntityConfig("pedestrian1", SpawnTransform(walker.transform))
    )
    entity._walker = walker  # type: ignore[assignment]
    entity.set_traffic_backend(backend)
    backend.adopt_pedestrian(entity)
    world = _FakeWorld([walker])
    backend.start(world)
    for i in range(3):
        backend.tick(world, i * 0.05)
    return backend, world, entity


@needs_sumo
def test_by_default_the_scenarios_pedestrians_walk_in_carla(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.entity.pedestrian_entity import walker_speed_command

    backend, world, entity = _scenario_pedestrian(crossroads_with_sidewalks, tmp_path)
    walker = entity.actor
    try:
        entity.walk_straight(1.5)
        # Walked straight ahead in CARLA, and published into SUMO.
        assert walker.control.speed == pytest.approx(walker_speed_command(1.5))
        assert backend._walked == {}
        assert list(backend._walkers) == [walker.id]
    finally:
        backend.close()


@needs_sumo
def test_sumo_walks_the_scenarios_pedestrian_straight_across_the_road(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, entity = _scenario_pedestrian(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    tc = backend._traci
    walker = entity.actor
    try:
        (person,) = backend._walked
        assert backend._walkers == {}  # walked, not published
        # Standing, the person stands where its walker does.
        assert tc.person.getPosition(person) == pytest.approx((-50.0, -8.25), abs=0.1)
        entity.walk_straight(1.5)
        assert list(backend._walking) == [person]
        lanes = set()
        for i in range(80):  # 4 s
            backend.tick(world, 1.0 + i * 0.05)
            lanes.add(tc.person.getLaneID(person))
            x, y = tc.person.getPosition(person)
            location = walker.transform.location
            # Where SUMO has it (CARLA's y mirrored), a step behind at most.
            assert math.hypot(location.x - x, location.y + y) < 0.1
            # The server's command for 1.5 m/s.
            from autoware_carla_scenario.entity.pedestrian_entity import (
                walker_speed_command,
            )

            assert walker.control.speed == pytest.approx(walker_speed_command(1.5))
        # Straight on across the eastbound lanes, at its speed, on the road
        # lanes SUMO's traffic drives (and yields to it on).
        assert tc.person.getPosition(person) == pytest.approx(
            (-50.0, -8.25 + 1.5 * 4.0), abs=0.1
        )
        assert any(backend._net.getLane(lane).allows("passenger") for lane in lanes)
        # Neither published nor mirrored back into CARLA.
        assert backend._walkers == {} and world.spawned == []
    finally:
        backend.close()
    assert backend._walked == {} and backend._pedestrian_entities == []


@needs_sumo
def test_sumo_walks_the_scenarios_pedestrian_the_way_it_is_told(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    """A walk given a yaw goes that way, not the way the walker faces: how a
    pedestrian turning back walks back to the kerb."""
    backend, world, entity = _scenario_pedestrian(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    tc = backend._traci
    walker = entity.actor
    try:
        (person,) = backend._walked
        entity.walk_straight(1.5)
        for i in range(20):  # 1 s out
            backend.tick(world, 1.0 + i * 0.05)
        out = tc.person.getPosition(person)
        assert out == pytest.approx((-50.0, -8.25 + 1.5), abs=0.1)
        # Back the way it came, though the walker still faces out.
        entity.walk_straight(1.5, yaw_deg=walker.transform.rotation.yaw + 180.0)
        for i in range(20):  # 1 s back
            backend.tick(world, 2.0 + i * 0.05)
        assert tc.person.getPosition(person) == pytest.approx((-50.0, -8.25), abs=0.1)
    finally:
        backend.close()


@needs_sumo
def test_sumo_traffic_stops_for_the_scenarios_pedestrian_sumo_walks(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.entity._spawn import SpawnTransform
    from autoware_carla_scenario.entity.pedestrian_entity import (
        PedestrianEntity,
        PedestrianEntityConfig,
    )

    backend, world, _npc, _ego = _prepared(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    sumo_id = next(iter(backend._driven))
    tc = backend._traci
    # A pedestrian 30 m ahead of the NPC SUMO drives, at the kerb, facing
    # across the NPC's lanes.
    walker = _FakeActor(
        _carla_transform(-50.0, 8.25, -90.0), "pedestrian1", "walker.pedestrian.0001"
    )
    walker.bounding_box.extent = _Extent(0.2, 0.2)
    entity = PedestrianEntity(
        PedestrianEntityConfig("pedestrian1", SpawnTransform(walker.transform))
    )
    entity._walker = walker  # type: ignore[assignment]
    entity.set_traffic_backend(backend)
    world.actors.append(walker)
    # Taken on as start() takes on the pedestrians adopted before it.
    backend._take_pedestrian(entity)
    try:
        backend.tick(world, 0.0)
        entity.walk_straight(1.0)
        # 3 s on, it stops in the middle of the NPC's lane (SUMO y -5.25).
        for i in range(1, 61):
            backend.tick(world, i * 0.05)
        entity.walk_straight(0.0)
        assert backend._traci.person.getLaneID(next(iter(backend._walked))) == (
            tc.vehicle.getLaneID(sumo_id)
        )
        for i in range(61, 300):
            backend.tick(world, i * 0.05)
        # The NPC stopped short of it.
        assert tc.vehicle.getSpeed(sumo_id) == pytest.approx(0.0, abs=0.05)
        assert -60.0 < tc.vehicle.getPosition(sumo_id)[0] < -50.0
    finally:
        backend.close()


@needs_sumo
def test_a_scenario_pedestrian_sumo_walks_stops_at_zero_speed(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, entity = _scenario_pedestrian(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    tc = backend._traci
    try:
        (person,) = backend._walked
        entity.walk_straight(1.5)
        for i in range(40):
            backend.tick(world, 1.0 + i * 0.05)
        moved = tc.person.getPosition(person)
        assert moved == pytest.approx((-50.0, -8.25 + 3.0), abs=0.1)
        entity.walk_straight(0.0)
        assert backend._walking == {}
        assert entity.actor.control.speed == 0.0
        for i in range(40):
            backend.tick(world, 3.0 + i * 0.05)
        assert tc.person.getPosition(person) == pytest.approx(moved, abs=0.1)
    finally:
        backend.close()


@needs_sumo
def test_a_released_scenario_pedestrian_is_published_and_walks_in_carla(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.entity.pedestrian_entity import walker_speed_command

    backend, world, entity = _scenario_pedestrian(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    walker = entity.actor
    try:
        (person,) = backend._walked
        entity.release_from_traffic(world)
        assert backend._walked == {} and backend._walkers == {walker.id: person}
        entity.walk_straight(1.5)
        assert walker.control.speed == pytest.approx(walker_speed_command(1.5))
        # Its pose goes into SUMO every tick, as any CARLA pedestrian's.
        walker.transform = _carla_transform(-50.0, 4.0, -90.0)
        backend.tick(world, 1.0)
        backend.tick(world, 1.05)
        x, y = backend._traci.person.getPosition(person)
        assert (x, y) == pytest.approx((-50.0, -4.0), abs=0.1)
    finally:
        backend.close()


@needs_sumo
def test_a_scenario_pedestrian_with_no_footway_near_walks_in_carla(
    crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.entity.pedestrian_entity import walker_speed_command

    backend, world, entity = _scenario_pedestrian(
        crossroads, tmp_path, scenario_pedestrians="sumo"
    )
    try:
        assert backend._walked == {}
        entity.walk_straight(1.5)
        assert entity.actor.control.speed == pytest.approx(walker_speed_command(1.5))
        assert backend._running
    finally:
        backend.close()


@needs_sumo
def test_a_scenario_pedestrian_gone_from_carla_leaves_sumo(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, entity = _scenario_pedestrian(
        crossroads_with_sidewalks, tmp_path, scenario_pedestrians="sumo"
    )
    try:
        entity.walk_straight(1.5)
        world.actors.clear()
        backend.tick(world, 1.0)
        backend.tick(world, 1.05)
        assert backend._walked == {} and backend._walking == {}
        assert backend._traci.person.getIDList() == ()
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Pedestrian crossings
# ---------------------------------------------------------------------------


def _vehicle_links(net_file: Path) -> list[tuple[str, int, str, str]]:
    import sumolib

    net = sumolib.net.readNet(str(net_file), withInternal=True)
    return sorted(
        (tls.getID(), index, in_lane.getID(), out_lane.getID())
        for tls in net.getTrafficLights()
        for in_lane, out_lane, index in tls.getConnections()
        if out_lane.getEdge().getFunction() == ""
    )


@needs_sumo
def test_the_network_has_crossings_and_walking_areas(
    signalled_crossroads: Path, tmp_path: Path
) -> None:
    import sumolib

    from autoware_carla_scenario.traffic.sumo.network import (
        build_network,
        crossing_edges,
    )

    opendrive = signalled_crossroads.read_text()
    plain = build_network(opendrive, tmp_path / "cache")
    walking = build_network(opendrive, tmp_path / "cache", pedestrian_crossings=True)
    assert plain.net_file != walking.net_file  # cached apart
    assert crossing_edges(plain.net_file) == {}
    crossings = crossing_edges(walking.net_file)
    assert crossings and all(crossings.values())
    net = sumolib.net.readNet(str(walking.net_file), withInternal=True)
    assert any(e.getFunction() == "walkingarea" for e in net.getEdges())
    # The vehicle links keep the indices CARLA's lights are matched to.
    assert _vehicle_links(walking.net_file) == _vehicle_links(plain.net_file)


@needs_sumo
def test_each_signalled_crossing_waits_for_the_traffic_over_its_road(
    signalled_crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=signalled_crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    try:
        backend.start(_FakeWorld([]))
        ((tls, links),) = backend._crossing_links.items()
        assert backend._network is not None
        vehicle_count = len(_vehicle_links(backend._network.net_file))
        assert len(links) >= 4
        for index, foes in links:
            # After the vehicle links, and waiting for some of them only.
            assert index >= vehicle_count
            assert foes and all(foe < vehicle_count for foe in foes)
            assert len(foes) < vehicle_count
        assert tls in backend._traci.trafficlight.getIDList()
    finally:
        backend.close()
    assert backend._crossing_links == {}


@needs_sumo
def test_sumos_pedestrians_walk_with_the_pedestrian_parameters(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import PedestrianParameters, Spread

    backend, world, _ego = _walking(
        crossroads_with_sidewalks,
        tmp_path,
        PedestrianParameters(walking_speed_mps=Spread(1.2, 0.3), min_gap_m=Spread(0.6)),
    )
    tc = backend._traci
    try:
        for i in range(200):
            backend.tick(world, i * 0.05)
        people = tc.person.getIDList()
        assert len(people) >= 5
        speeds = [tc.person.getMaxSpeed(p) for p in people]
        # Each person walks at their own draw: a spread, not one speed.
        assert len({round(v, 3) for v in speeds}) > 1
        assert all(0.05 <= v for v in speeds)
        for person in people:
            assert tc.person.getMinGap(person) == pytest.approx(0.6)
        assert backend.describe()["pedestrians"]["walking_speed_mps"] == {
            "mean": 1.2,
            "std": 0.3,
        }
    finally:
        backend.close()


def _steps_on_crossings_at_red(
    signalled_crossroads: Path, tmp_path: Path, walkers: Any
) -> int:
    """Person-steps spent on a crossing while every light is held red."""
    from autoware_carla_scenario.traffic.sumo.network import crossing_edges

    backend, _world, _ego = _walking(signalled_crossroads, tmp_path, walkers)
    tc = backend._traci
    try:
        crossings = set(crossing_edges(backend._network.net_file))
        on = 0
        for _ in range(2400):  # 120 s
            for light in tc.trafficlight.getIDList():
                state = tc.trafficlight.getRedYellowGreenState(light)
                tc.trafficlight.setRedYellowGreenState(light, "r" * len(state))
            tc.simulationStep()
            on += sum(
                1 for p in tc.person.getIDList() if tc.person.getRoadID(p) in crossings
            )
        return on
    finally:
        backend.close()


@needs_sumo
def test_sumos_pedestrians_cross_on_red_only_when_told_to(
    signalled_crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import PedestrianParameters, Spread

    waiting = _steps_on_crossings_at_red(signalled_crossroads, tmp_path / "a", None)
    crossing = _steps_on_crossings_at_red(
        signalled_crossroads,
        tmp_path / "b",
        PedestrianParameters(red_light_violation_s=Spread(1000.0)),
    )
    # A crossing's own green may still come up between the vehicle lights SUMO
    # holds red (pedestrian links can be green), so "never" is too strong:
    # crossing on red is several times as common.
    assert crossing > 3 * max(waiting, 1)


@needs_sumo
def test_sumos_pedestrians_cross_roads_on_crossings(
    signalled_crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.sumo.network import crossing_edges

    backend, world, _ego = _walking(signalled_crossroads, tmp_path, warmup_s=10.0)
    tc = backend._traci
    try:
        crossings = set(crossing_edges(backend._network.net_file))
        seen: set[str] = set()
        for i in range(1200):
            backend.tick(world, i * 0.05)
            seen |= {tc.person.getRoadID(p) for p in tc.person.getIDList()}
            if seen & crossings:
                break
        assert seen & crossings, "no pedestrian walked over a crossing"
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Bicycles
# ---------------------------------------------------------------------------


def test_the_bicycle_options_are_checked() -> None:
    assert not SumoBackendConfig().bicycles.enabled
    assert not SumoBackendConfig().cycle_on_sidewalks
    config = SumoBackendConfig.from_mapping(
        {
            "cycle_on_sidewalks": True,
            "bicycles": {
                "enabled": True,
                "period_s": 4.0,
                "blueprints": ["vehicle.bh.crossbike"],
            },
        }
    )
    bicycles = config.bicycles
    assert config.cycle_on_sidewalks and bicycles.enabled
    assert bicycles.period() == 4.0
    assert bicycles.blueprints == ["vehicle.bh.crossbike"]
    assert BicycleConfig(bicycles_per_hour=1800).period() == pytest.approx(2.0)
    assert BicycleConfig().blueprints == list(DEFAULT_BICYCLE_BLUEPRINTS)
    assert BicycleConfig().vehicle_control == "teleport"
    with pytest.raises(ValueError, match="Unknown BicycleConfig"):
        SumoBackendConfig.from_mapping({"bicycles": {"speed": 3}})
    with pytest.raises(ValueError, match="vehicle_control"):
        BicycleConfig(vehicle_control="pedal")
    # How they ride is traffic.bicycles, which every backend reads.
    with pytest.raises(ValueError, match="traffic.bicycles"):
        BicycleConfig.from_mapping({"max_speed_mps": 4.0})
    for name in ("radius_m", "max_distance_m"):
        with pytest.raises(ValueError, match=name):
            BicycleConfig.from_mapping({name: 0.0})


def test_a_bicycle_is_a_vehicle_whose_base_type_says_so() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import is_bicycle

    bike = _FakeActor(None, type_id="vehicle.bh.crossbike")
    bike.attributes["base_type"] = "Bicycle"
    assert is_bicycle(bike)
    assert not is_bicycle(_FakeActor(None))
    assert not is_bicycle(SimpleNamespace())


def test_a_bicycle_ride_goes_with_its_traffic_or_waits_for_it_to_stop() -> None:
    from autoware_carla_scenario.traffic.sumo.signal_states import ride_state

    assert ride_state("with", ["r", "G"]) == "g"
    assert ride_state("with", ["r", "g"]) == "g"
    assert ride_state("with", ["y", "r"]) == "y"
    assert ride_state("with", ["r", "r"]) == "r"
    assert ride_state("clear", ["r", "r"]) == "G"
    assert ride_state("clear", ["r", "y"]) == "r"


def _riding(
    road: Path,
    tmp_path: Path,
    *,
    vehicles: Any = None,
    riders: Any = None,
    warmup_s: float = 30.0,
    **bicycles: Any,
) -> tuple[Any, _FakeWorld, _FakeActor]:
    """A started backend generating SUMO bicycles on a network whose
    sidewalks they may ride, with an ego published from the west arm;
    *vehicles* are its vehicle parameters, *riders* its bicycle ones."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    config = SumoBackendConfig(
        traffic_light_authority="none",
        warmup_s=warmup_s,
        vehicle_control="physics",
        cache_dir=str(tmp_path / "cache"),
        cycle_on_sidewalks=True,
        ambient=AmbientTrafficConfig(enabled=False),
        bicycles=BicycleConfig(enabled=True, period_s=1.0, **bicycles),
    )
    backend = SumoTrafficBackend(config, vehicles=vehicles, bicycles=riders)
    backend.prepare(
        TrafficContext(
            xodr_path=road,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    ego = _FakeActor(_carla_transform(-100.0, 1.75, 0.0), str(EGO_ROLE_NAME))
    world = _FakeWorld([ego])
    backend.adopt(_Entity(ego, str(EGO_ROLE_NAME)))
    backend.start(world, skip_actor_ids={ego.id})
    return backend, world, ego


def _bikes(backend: Any) -> list[str]:
    """SUMO's own bicycles in SUMO now: not the published ego."""
    return [i for i in backend._traci.vehicle.getIDList() if i.startswith("sumobike")]


def _bicycle_mirrors(world: _FakeWorld) -> list[_FakeActor]:
    return [
        a
        for a in world.spawned
        if a.attributes["role_name"].startswith("sumo:sumobike") and not a.destroyed
    ]


@needs_sumo
def test_sumos_bicycles_ride_the_sidewalks_and_are_mirrored_as_bicycles(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _ego = _riding(crossroads_with_sidewalks, tmp_path)
    tc = backend._traci
    try:
        assert (tmp_path / "out" / "sumo" / "bicycles.rou.xml").is_file()
        on_sidewalks = set()
        for i in range(100):
            backend.tick(world, i * 0.05)
            for bike in _bikes(backend):
                assert tc.vehicle.getVehicleClass(bike) == "bicycle"
                if ".bike" in tc.vehicle.getRoadID(bike):
                    on_sidewalks.add(bike)
        # The network gave them the sidewalks, and they took them.
        assert on_sidewalks
        mirrors = _bicycle_mirrors(world)
        assert mirrors and len(mirrors) == len(backend._ambient)
        assert {a.type_id for a in mirrors} <= set(DEFAULT_BICYCLE_BLUEPRINTS)
        # Placed where SUMO has them each tick, not driven by the car physics
        # vehicle_control asks for, which would trip on the kerb.
        assert all(a.constant_velocity is not None for a in mirrors)
        assert backend.describe()["cycle_on_sidewalks"] is True
        assert backend.describe()["bicycle_control"] == "teleport"
    finally:
        backend.close()
    assert _bicycle_mirrors(world) == []


@needs_sumo
def test_bicycles_count_against_their_own_limit(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _ego = _riding(crossroads_with_sidewalks, tmp_path, max_bicycles=2)
    try:
        for i in range(100):
            backend.tick(world, i * 0.05)
            assert len(_bicycle_mirrors(world)) <= 2
        assert len(_bikes(backend)) > 2
        assert len(_bicycle_mirrors(world)) == 2
    finally:
        backend.close()


@needs_sumo
def test_sumos_bicycles_ride_with_the_bicycle_parameters(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import (
        BicycleParameters,
        Spread,
        VehicleParameters,
    )

    backend, world, _ego = _riding(
        crossroads_with_sidewalks,
        tmp_path,
        # The drivers' parameters are a car's: none of them reaches a rider.
        vehicles=VehicleParameters(accel=Spread(4.0), min_gap_m=Spread(3.0)),
        riders=BicycleParameters(max_speed_mps=Spread(4.0, 0.8), accel=0.8),
    )
    tc = backend._traci
    try:
        assert (tmp_path / "out" / "sumo" / "bicycle_type.add.xml").is_file()
        for i in range(100):
            backend.tick(world, i * 0.05)
        bikes = _bikes(backend)
        assert len(bikes) >= 5
        speeds = [tc.vehicle.getMaxSpeed(b) for b in bikes]
        # Each rider at their own draw: a spread, not one speed.
        assert len({round(v, 3) for v in speeds}) > 1
        assert all(0.5 <= v for v in speeds)
        for bike in bikes:
            assert tc.vehicle.getAccel(bike) == pytest.approx(0.8)
            assert tc.vehicle.getMinGap(bike) != pytest.approx(3.0)
        assert backend.describe()["bicycles"]["max_speed_mps"] == {
            "mean": 4.0,
            "std": 0.8,
        }
    finally:
        backend.close()


@needs_sumo
def test_a_world_without_bicycles_keeps_sumos_in_sumo(
    crossroads_with_sidewalks: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend, world, _ego = _riding(crossroads_with_sidewalks, tmp_path, warmup_s=0.0)
    assert isinstance(backend, SumoTrafficBackend)
    world.missing = set(DEFAULT_BICYCLE_BLUEPRINTS)
    try:
        with caplog.at_level("WARNING"):
            for i in range(100):
                backend.tick(world, i * 0.05)
        assert _bikes(backend)
        assert _bicycle_mirrors(world) == []
        assert caplog.text.count("none of the bicycle blueprints") == 1
    finally:
        backend.close()


@needs_sumo
def test_a_scenario_bicycle_joins_sumo_as_a_bicycle(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            scenario_vehicles="sumo",
            traffic_light_authority="none",
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            cycle_on_sidewalks=True,
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=crossroads_with_sidewalks,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    # On the eastbound sidewalk of the west arm (CARLA y > 0 is OpenDRIVE's
    # right): 7 m out, beyond the two 3.5 m lanes.
    bike = _FakeActor(
        _carla_transform(-80.0, 8.0, 0.0), "rider", "vehicle.bh.crossbike"
    )
    bike.attributes["base_type"] = "bicycle"
    world = _FakeWorld([bike])
    backend.adopt(_Entity(bike, "rider"))
    backend.start(world)
    tc = backend._traci
    try:
        ((sumo_id, _entity),) = backend._driven.items()
        assert tc.vehicle.getVehicleClass(sumo_id) == "bicycle"
        # Not yet inserted, so on no road: where its route starts.
        assert ".bike" in tc.vehicle.getRoute(sumo_id)[0]
        for i in range(200):
            backend.tick(world, i * 0.05)
        # Ridden on, where bicycles may go, and never off the end of its route.
        assert bike.transform.location.x > -70.0
        assert sumo_id in tc.vehicle.getIDList()
        assert all(
            backend._net.getEdge(edge).allows("bicycle")
            for edge in tc.vehicle.getRoute(sumo_id)
        )
    finally:
        backend.close()


def test_a_motorcycle_is_a_vehicle_whose_base_type_says_so() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import is_motorcycle

    bike = _FakeActor(None, type_id="vehicle.yamaha.yzf")
    bike.attributes["base_type"] = "Motorcycle"
    assert is_motorcycle(bike)
    bicycle = _FakeActor(None, type_id="vehicle.bh.crossbike")
    bicycle.attributes["base_type"] = "bicycle"
    assert not is_motorcycle(bicycle)
    assert not is_motorcycle(_FakeActor(None))
    assert not is_motorcycle(SimpleNamespace())


@needs_sumo
@pytest.mark.parametrize("scenario_vehicles", ["sumo", "traffic_manager"])
def test_a_scenario_motorcycle_joins_sumo_as_a_motorcycle(
    crossroads: Path, tmp_path: Path, scenario_vehicles: str
) -> None:
    """Of the run's motorcycle type, on the carriageway, whether SUMO rides
    it or is told where CARLA has it (the TrafficManager riding it)."""
    from autoware_carla_scenario.traffic.sumo.backend import (
        MOTORCYCLE_TYPE,
        SumoTrafficBackend,
    )
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            scenario_vehicles=scenario_vehicles,
            traffic_light_authority="none",
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    # On the eastbound carriageway of the west arm (CARLA y > 0 is
    # OpenDRIVE's right).
    rider = _FakeActor(
        _carla_transform(-80.0, 1.75, 0.0), "rider", "vehicle.yamaha.yzf"
    )
    rider.attributes["base_type"] = "motorcycle"
    rider.bounding_box.extent = _Extent(1.1, 0.4)
    world = _FakeWorld([rider])
    backend.adopt(_Entity(rider, "rider"))
    backend.start(world)
    tc = backend._traci
    try:
        for i in range(40):
            backend.tick(world, i * 0.05)
        (sumo_id,) = [v for v in tc.vehicle.getIDList() if "rider" in v]
        assert tc.vehicle.getVehicleClass(sumo_id) == "motorcycle"
        # Its own copy of it, once its size is set.
        assert tc.vehicle.getTypeID(sumo_id).split("@", 1)[0] == MOTORCYCLE_TYPE
        # Its own box, not a car's.
        assert tc.vehicle.getLength(sumo_id) == pytest.approx(2.2)
        assert tc.vehicle.getWidth(sumo_id) == pytest.approx(0.8)
        assert all(
            backend._net.getEdge(edge).allows("motorcycle")
            for edge in tc.vehicle.getRoute(sumo_id)
        )
        if scenario_vehicles == "sumo":
            # Ridden on by SUMO, and CARLA's motorcycle follows it.
            assert rider.transform.location.x > -80.0
    finally:
        backend.close()


def test_an_emergency_vehicle_is_a_vehicle_whose_special_type_says_so() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import (
        EMERGENCY_TYPE,
        _sumo_class,
        is_emergency,
    )

    ambulance = _FakeActor(None, type_id="vehicle.ford.ambulance")
    ambulance.attributes["base_type"] = "van"
    ambulance.attributes["special_type"] = "Emergency"
    assert is_emergency(ambulance)
    # Whatever its body: an emergency vehicle before a van.
    assert _sumo_class(ambulance) == ("emergency", EMERGENCY_TYPE)
    taxi = _FakeActor(None, type_id="vehicle.mercedes.sprinter")
    taxi.attributes["special_type"] = "taxi"
    assert not is_emergency(taxi)
    # CARLA 0.10's have no special_type: their id says so.
    assert is_emergency(_FakeActor(None, type_id="vehicle.carlamotors.firetruck"))
    assert not is_emergency(_FakeActor(None))
    assert not is_emergency(SimpleNamespace())


def test_a_siren_lets_a_vehicle_sumo_drives_through_red_lights() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import _with_siren

    # SUMO's own speed mode (31) without the bit that brakes for a red light,
    # still giving way at the junction (8).
    assert _with_siren(31, True) == 15
    assert _with_siren(15, False) == 31
    assert _with_siren(31, True) & 8


@needs_sumo
@pytest.mark.parametrize("scenario_vehicles", ["sumo", "traffic_manager"])
def test_a_scenario_emergency_vehicle_joins_sumo_with_a_silent_siren(
    crossroads: Path, tmp_path: Path, scenario_vehicles: str
) -> None:
    """Of the run's emergency type, its bluelight device silent until it is
    on a call: then SUMO's vehicles make way for it, and one SUMO drives no
    longer brakes for red lights; off duty, both as before."""
    from autoware_carla_scenario.traffic.sumo.backend import (
        EMERGENCY_REACTION_DIST_M,
        EMERGENCY_TYPE,
        SumoTrafficBackend,
    )
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            scenario_vehicles=scenario_vehicles,
            traffic_light_authority="none",
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    actor = _FakeActor(
        _carla_transform(-80.0, 1.75, 0.0), "ambulance", "vehicle.ford.ambulance"
    )
    actor.attributes["base_type"] = "van"
    actor.attributes["special_type"] = "emergency"
    world = _FakeWorld([actor])
    entity = _Entity(actor, "ambulance")
    backend.adopt(entity)
    backend.start(world)
    tc = backend._traci
    reach = "device.bluelight.reactiondist"
    try:
        for i in range(10):
            backend.tick(world, i * 0.05)
        (sumo_id,) = [v for v in tc.vehicle.getIDList() if "ambulance" in v]
        assert tc.vehicle.getVehicleClass(sumo_id) == "emergency"
        assert tc.vehicle.getTypeID(sumo_id).split("@", 1)[0] == EMERGENCY_TYPE
        assert float(tc.vehicle.getParameter(sumo_id, reach)) == 0.0
        mode = int(tc.vehicle.getSpeedMode(sumo_id))
        if scenario_vehicles == "sumo":
            # SUMO's own, not the device's 7 (through every red light).
            assert mode == 31
        backend.set_emergency(entity, True)
        assert float(tc.vehicle.getParameter(sumo_id, reach)) == pytest.approx(
            EMERGENCY_REACTION_DIST_M
        )
        if scenario_vehicles == "sumo":
            # Through red lights, still giving way at the junction.
            assert int(tc.vehicle.getSpeedMode(sumo_id)) == 15
        else:
            # Published: CARLA's side drives it, and its speed mode is SUMO's
            # for a vehicle it does not drive.
            assert int(tc.vehicle.getSpeedMode(sumo_id)) == mode
        backend.set_emergency(entity, False)
        assert float(tc.vehicle.getParameter(sumo_id, reach)) == 0.0
        assert int(tc.vehicle.getSpeedMode(sumo_id)) == mode
    finally:
        backend.close()


@needs_sumo
def test_an_emergency_vehicle_on_a_call_before_the_run_joins_on_one(
    crossroads: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.sumo.backend import (
        EMERGENCY_REACTION_DIST_M,
        SumoTrafficBackend,
    )
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            scenario_vehicles="sumo",
            traffic_light_authority="none",
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    actor = _FakeActor(
        _carla_transform(-80.0, 1.75, 0.0), "police", "vehicle.dodge.charger_police"
    )
    actor.attributes["special_type"] = "emergency"
    world = _FakeWorld([actor])
    entity = _Entity(actor, "police")
    # On a call from its spawn, as EmergencyVehicleEntity(emergency=True) is.
    entity.in_emergency = True  # type: ignore[attr-defined]
    backend.adopt(entity)
    backend.start(world)
    tc = backend._traci
    try:
        for i in range(10):
            backend.tick(world, i * 0.05)
        (sumo_id,) = [v for v in tc.vehicle.getIDList() if "police" in v]
        assert float(
            tc.vehicle.getParameter(sumo_id, "device.bluelight.reactiondist")
        ) == pytest.approx(EMERGENCY_REACTION_DIST_M)
        assert int(tc.vehicle.getSpeedMode(sumo_id)) == 15
    finally:
        backend.close()


@needs_sumo
def test_signalled_bicycle_rides_go_with_the_traffic_carlas_lights_let_go(
    signalled_crossroads: Path, tmp_path: Path
) -> None:
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
    from autoware_carla_scenario.traffic.sumo.config import AmbientTrafficConfig

    backend = SumoTrafficBackend(
        SumoBackendConfig(
            warmup_s=0.0,
            vehicle_control="teleport",
            cache_dir=str(tmp_path / "cache"),
            cycle_on_sidewalks=True,
            ambient=AmbientTrafficConfig(enabled=False),
        )
    )
    backend.prepare(
        TrafficContext(
            xodr_path=signalled_crossroads,
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    tc = backend._traci
    try:
        backend.start(_FakeWorld([]))
        ((tls, rides),) = backend._bicycle_rides.items()
        links = {
            index: (controlled[0][0], controlled[0][1])
            for index, controlled in enumerate(tc.trafficlight.getControlledLinks(tls))
        }
        onto = {
            index: companions
            for index, follows, companions in rides
            if follows == "with" and ".bike" in links[index][0]
        }
        assert len(onto) >= 4
        for index, companions in onto.items():
            in_lane, out_lane = links[index]
            road = in_lane.split(".bike", 1)[0]
            # The traffic of the carriageway beside its sidewalk, into the
            # same road.
            assert companions
            for companion in companions:
                assert links[companion][0].split(".")[0] == road.split(".")[0]
                assert (
                    links[companion][1].rsplit("_", 1)[0] == out_lane.rsplit("_", 1)[0]
                )
        # CARLA lets one companion go: its rides follow, giving way; the rest
        # wait with the traffic they go with.
        index, companions = next(iter(onto.items()))
        green = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Green))
        red = SimpleNamespace(get_state=lambda: int(carla.TrafficLightState.Red))
        vehicles = {c for cs in onto.values() for c in cs}
        backend._signals = {
            (tls, i): (green,) if i == companions[0] else (red,) for i in vehicles
        }
        backend._signals_to_sumo()
        now = tc.trafficlight.getRedYellowGreenState(tls)
        assert now[index] == "g"
        assert all(now[i] == "r" for i in onto if companions[0] not in onto[i])
    finally:
        backend.close()
    assert backend._bicycle_rides == {}


def test_sumo_refuses_nothing_of_the_bicycle_parameters() -> None:
    from autoware_carla_scenario.traffic import TrafficManagerBackend
    from autoware_carla_scenario.traffic.parameters import (
        BICYCLE_PARAMETER_BACKENDS,
        BicycleParameters,
        TrafficParameterError,
    )
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    assert SumoTrafficBackend().supported_bicycle_parameters() == set(
        BICYCLE_PARAMETER_BACKENDS
    )
    # The speed and the red light are on the types SUMO starts with.
    assert "max_speed_mps" not in SumoTrafficBackend().supported_bicycle_overrides()
    with pytest.raises(TrafficParameterError, match="traffic.bicycles.decel"):
        TrafficManagerBackend().set_bicycle_parameters(BicycleParameters(decel=4.0))


@needs_sumo
def test_an_override_redraws_every_bicycle_sumo_drives(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.traffic.parameters import BicycleParameters, Spread

    backend, world, _ego = _riding(
        crossroads_with_sidewalks, tmp_path, riders=BicycleParameters(decel=2.0)
    )
    tc = backend._traci
    try:
        backend.tick(world, 0.0)
        before = _bikes(backend)
        assert before
        backend.override_bicycle_parameters(
            world, BicycleParameters(decel=Spread(4.0), min_gap_m=0.3)
        )
        for bike in before:
            assert tc.vehicle.getDecel(bike) == pytest.approx(4.0)
            assert tc.vehicle.getMinGap(bike) == pytest.approx(0.3)
        # One that departs later draws the overrides too.
        for i in range(40):
            backend.tick(world, 0.05 * (i + 1))
        later = [b for b in _bikes(backend) if b not in before]
        assert later
        assert all(tc.vehicle.getDecel(b) == pytest.approx(4.0) for b in later)
        assert backend.bicycle_parameters.decel == Spread(4.0)
    finally:
        backend.close()
    # The next run starts from its config.
    assert backend.bicycle_parameters.decel == Spread(2.0)


@needs_sumo
def test_a_vehicle_parked_under_the_map_joins_sumo_when_it_comes_up(
    crossroads: Path, tmp_path: Path
) -> None:
    """Spawned hidden, an NPC stays out of SUMO -- its speed and route kept
    for later -- until a spawn brings it up; then SUMO drives it from there."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    hidden = _FakeActor(_carla_transform(-60.0, 5.25, 0.0), "late")
    hidden.transform.location.z = -500.0
    entity = _Entity(hidden, "late")
    try:
        backend.adopt(entity)
        backend._parked[hidden.id] = (hidden, entity)
        backend.set_desired_speed(entity, world, 18.0)
        backend.tick(world, 0.0)
        assert backend._id_of(entity) is None
        assert backend._waiting_speeds[id(entity)] == pytest.approx(5.0)
        hidden.transform = _carla_transform(-60.0, 5.25, 0.0)
        for i in range(60):
            backend.tick(world, (i + 1) * 0.05)
        sumo_id = backend._id_of(entity)
        assert sumo_id is not None and sumo_id in backend._traci.vehicle.getIDList()
        assert hidden.transform.location.x > -60.0 + 1.0
        assert backend._traci.vehicle.getSpeed(sumo_id) == pytest.approx(5.0, abs=0.3)
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_declared_but_not_spawned_joins_sumo_when_it_enters(
    crossroads: Path, tmp_path: Path
) -> None:
    """Declared hidden, an NPC has no actor until its spawn brings it in
    (pending); then it joins SUMO where it stands, and SUMO drives it."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    entity = _Entity(None, "late")  # type: ignore[arg-type]
    entity.pending = True  # type: ignore[attr-defined]
    try:
        # Not adopted until it enters (enter_traffic), its orders kept.
        backend.set_desired_speed(entity, world, 18.0)
        backend.tick(world, 0.0)
        assert backend._id_of(entity) is None
        # Kept for when it comes up, as for one parked under the map.
        assert backend._waiting_speeds[id(entity)] == pytest.approx(5.0)
        late = _FakeActor(_carla_transform(-60.0, 5.25, 0.0), "late")
        world.actors.append(late)
        entity.actor = late
        entity.pending = False  # type: ignore[attr-defined]
        backend.adopt(entity)
        backend.entered(entity, world)
        assert late.id in backend._parked
        for i in range(60):
            backend.tick(world, (i + 1) * 0.05)
        sumo_id = backend._id_of(entity)
        assert sumo_id is not None and sumo_id in backend._traci.vehicle.getIDList()
        assert late.transform.location.x > -60.0 + 1.0
        assert backend._traci.vehicle.getSpeed(sumo_id) == pytest.approx(5.0, abs=0.3)
    finally:
        backend.close()


def test_one_entering_before_the_start_is_left_to_the_start() -> None:
    """Before the run starts, start() takes it as it takes any other."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(SumoBackendConfig())
    entity = _Entity(_FakeActor(_carla_transform(0.0, 0.0, 0.0), "late"), "late")
    backend.adopt(entity)
    backend.entered(entity, None)
    assert backend._parked == {}


@needs_sumo
def test_a_published_vehicle_that_leaves_the_world_leaves_sumo(
    crossroads: Path, tmp_path: Path
) -> None:
    """The ego, published, destroyed (a despawn): out of SUMO, and the run
    goes on."""
    backend, world, _npc, ego = _prepared(crossroads, tmp_path)
    ego_id = next(iter(backend._external))
    try:
        backend.tick(world, 0.0)
        ego.transform.location.z = -500.0
        backend.tick(world, 0.05)
        assert ego_id not in backend._external
        assert ego_id not in backend._traci.vehicle.getIDList()
        assert ego.id in backend._parked  # back when it comes up
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_parked_again_comes_back_into_sumo_every_time(
    crossroads: Path, tmp_path: Path
) -> None:
    """Under the map and up again, twice: each time it comes up it is in SUMO
    again -- on a route of its own, SUMO refusing a route id it has seen
    (#1988)."""
    backend, world, _npc, ego = _prepared(crossroads, tmp_path)
    ego_id = next(iter(backend._external))
    z = ego.transform.location.z
    tc = backend._traci
    elapsed = 0.0
    try:
        backend.tick(world, elapsed)
        assert ego_id in tc.vehicle.getIDList()
        for _ in range(2):
            ego.transform.location.z = -500.0
            elapsed += 0.05
            backend.tick(world, elapsed)
            assert ego_id not in tc.vehicle.getIDList()
            assert ego.id in backend._parked
            ego.transform.location.z = z
            for _tick in range(5):
                elapsed += 0.05
                backend.tick(world, elapsed)
            assert ego.id not in backend._parked
            assert ego_id in tc.vehicle.getIDList()
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_stopping_at_its_goal_stands_there(
    crossroads: Path, tmp_path: Path
) -> None:
    """finish_at stops the NPC with its middle at the last point, on the lane
    of its route there, and it stays standing."""
    import typesafe_carla.carla as carla

    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    try:
        backend.tick(world, 0.0)
        points = [carla.Location(x, 5.25, 0.0) for x in (-44.0, -42.0, -40.0)]
        assert backend.finish_at(entity, world, points)
        for i in range(400):
            backend.tick(world, (i + 1) * 0.05)
        assert npc.transform.location.x == pytest.approx(-40.0, abs=1.0)
        assert backend._traci.vehicle.getSpeed(sumo_id) == pytest.approx(0.0, abs=0.05)
    finally:
        backend.close()


@needs_sumo
def test_a_routes_points_are_matched_to_the_lanes_running_their_way(
    crossroads: Path, tmp_path: Path
) -> None:
    """A point between the two carriageways of arm 0 is on the eastbound
    lanes heading east and on the westbound heading west; a route's edges are
    kept once each, in order."""
    backend, _world, _npc, _ego = _prepared(crossroads, tmp_path)
    try:
        offset = backend._offset
        x, y = -60.0 + offset[0], 0.0 + offset[1]
        east = backend._lane_at(x, y, 0.0, "passenger")
        west = backend._lane_at(x, y, 180.0, "passenger")
        assert east is not None and west is not None
        assert east[0].getEdge().getID() != west[0].getEdge().getID()
        into = east[0].getEdge()
        out = next(iter(into.getOutgoing()))
        joined = backend._join_edges(
            [into.getID(), into.getID(), out.getID()], "passenger"
        )
        assert joined == [into.getID(), out.getID()]
    finally:
        backend.close()


@needs_sumo
def test_a_car_sumo_drives_stops_for_what_stands_in_its_way_in_carla(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A car standing 6 m ahead of the NPC in CARLA -- one SUMO does not see
    there -- has it braked, and its SUMO vehicle held back with it; gone, both
    go on."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.utils import clearance

    controls: list[Any] = []

    def apply_vehicle_control(actor_id: int, control: Any) -> SimpleNamespace:
        controls.append(control)
        return SimpleNamespace(actor_id=actor_id, control=control)

    monkeypatch.setattr(carla.command, "ApplyVehicleControl", apply_vehicle_control)
    client = _BatchClient()
    _CLIENT["client"] = client
    try:
        backend, world, npc, _ego = _prepared(
            crossroads, tmp_path, vehicle_control="physics"
        )
    finally:
        _CLIENT.clear()
    npc.get_world = lambda: world  # type: ignore[attr-defined]
    standing: list[Any] = []

    def in_way(
        world_: Any, self_id: int, x: float, y: float, *rest: Any, **kwargs: Any
    ) -> Any:
        if not standing or rest[1] != "vehicle":
            return None
        found = clearance.Obstacle(7, standing[0], 5.25, 2.5, 0.0)
        found.ahead = standing[0] - x
        return found if 0.0 < found.ahead <= rest[2] + 2.5 else None

    monkeypatch.setattr(clearance, "first_box_in_way", in_way)
    sumo_id = next(iter(backend._driven))
    try:
        for i in range(40):
            backend.tick(world, i * 0.05)
        before = backend._traci.vehicle.getSpeed(sumo_id)
        standing.append(npc.transform.location.x + 6.0)
        controls.clear()
        backend.tick(world, 2.0)
        assert controls[-1].brake > 0.0 and controls[-1].throttle == 0.0
        assert sumo_id in backend._held_back
        # SUMO slows it from its next step on.
        backend.tick(world, 2.05)
        assert backend._traci.vehicle.getSpeed(sumo_id) < before
        standing.clear()
        backend.tick(world, 2.1)
        assert sumo_id not in backend._held_back
    finally:
        backend.close()


@needs_sumo
def test_a_vehicle_stopping_at_its_goal_is_driven_there_in_carla(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """finish_at hands the NPC from SUMO to a final approach in CARLA, along
    the points given (off its lane's middle as they may be), published into
    SUMO meanwhile; told no more speeds, it is not SUMO's to drive again."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.traffic import final_approach

    stepped: list[float] = []

    class _Approach:
        def __init__(
            self,
            actor: Any,
            start: Any,
            points: Any,
            stop: bool = True,
            speed: float = 4.0,
        ) -> None:
            self.points = points
            self.length = 4.0

        def step(self, dt: float, elapsed: float) -> None:
            stepped.append(elapsed)

    monkeypatch.setattr(final_approach, "FinalApproach", _Approach)
    backend, world, npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    try:
        backend.tick(world, 0.0)
        points = [carla.Location(-76.0, 6.0, 0.0), carla.Location(-74.0, 6.2, 0.0)]
        assert backend.finish_at(entity, world, points)
        assert sumo_id not in backend._driven
        assert backend._external[sumo_id] is npc
        backend.set_desired_speed(entity, world, 0.0)  # said nothing of it
        backend.tick(world, 0.05)
        backend.tick(world, 0.1)
        assert stepped == [0.05, 0.1]
        assert sumo_id in backend._traci.vehicle.getIDList()
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Limits of 0 and the options' bounds (#959)
# ---------------------------------------------------------------------------


class _PositionsVehicle:
    """TraCI's vehicle domain, as far as ``_nearest`` and ``_ambient_ids``
    read it."""

    def __init__(self, at: dict[str, tuple[float, float]], bikes: set[str]) -> None:
        self._at = at
        self._bikes = bikes

    def getIDList(self) -> list[str]:  # noqa: N802 - TraCI's name
        return list(self._at)

    def getPosition(self, sumo_id: str) -> tuple[float, float]:  # noqa: N802
        return self._at[sumo_id]

    def getVehicleClass(self, sumo_id: str) -> str:  # noqa: N802
        return "bicycle" if sumo_id in self._bikes else "passenger"


def _measuring(config: Any = None, bikes: int = 0) -> Any:
    """A backend, never prepared, whose SUMO holds five cars 10 m apart east
    of the origin (and *bikes* bicycles 5 m further on each)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend(config or SumoBackendConfig())
    at = {f"car{i}": (10.0 * i, 0.0) for i in range(1, 6)}
    at.update({f"bike{i}": (10.0 * i + 5.0, 0.0) for i in range(1, bikes + 1)})
    backend._traci = SimpleNamespace(
        vehicle=_PositionsVehicle(at, {i for i in at if i.startswith("bike")})
    )
    return backend


_CARS = [f"car{i}" for i in range(1, 6)]
_ORIGIN = Pose2D(0.0, 0.0, 0.0, 90.0)


def test_a_limit_of_zero_keeps_no_vehicle() -> None:
    backend = _measuring()
    assert backend._nearest(_CARS, _ORIGIN, None, 0) == []
    assert backend._nearest(_CARS, _ORIGIN, 25.0, 0) == []
    # With no ego to measure from yet, still none: 0 is not "no limit".
    assert backend._nearest(_CARS, None, None, 0) == []
    assert backend._nearest(_CARS, None, 25.0, 0) == []


def test_a_radius_of_zero_keeps_no_vehicle() -> None:
    backend = _measuring()
    assert backend._nearest(_CARS, _ORIGIN, 0.0, None) == []
    assert backend._nearest(_CARS, _ORIGIN, 0.0, 3) == []
    assert backend._nearest(_CARS, None, 0.0, None) == []


def test_none_is_no_limit_and_no_radius() -> None:
    backend = _measuring()
    shuffled = ["car3", "car5", "car1", "car4", "car2"]
    assert backend._nearest(shuffled, _ORIGIN, None, None) == shuffled
    assert backend._nearest(shuffled, _ORIGIN, 25.0, None) == ["car1", "car2"]
    assert backend._nearest(shuffled, _ORIGIN, None, 2) == ["car1", "car2"]
    assert backend._nearest(shuffled, _ORIGIN, 35.0, 2) == ["car1", "car2"]
    # No ego yet: the first ones SUMO lists, up to the limit.
    assert backend._nearest(shuffled, None, None, 2) == ["car3", "car5"]
    assert backend._nearest(shuffled, None, None, None) == shuffled


def _ambient_ids(config: SumoBackendConfig) -> list[str]:
    backend = _measuring(config, bikes=3)
    backend._carla_pose_to_sumo = lambda _actor: _ORIGIN
    backend._ego_actor = object()
    return backend._ambient_ids()


def test_each_mirror_limit_of_zero_mirrors_none_of_its_kind() -> None:
    every = _CARS + ["bike1", "bike2", "bike3"]
    assert sorted(_ambient_ids(SumoBackendConfig())) == sorted(every)
    assert _ambient_ids(SumoBackendConfig(max_vehicles=0)) == [
        "bike1",
        "bike2",
        "bike3",
    ]
    assert (
        _ambient_ids(SumoBackendConfig(bicycles=BicycleConfig(max_bicycles=0))) == _CARS
    )
    assert (
        _ambient_ids(
            SumoBackendConfig(max_vehicles=0, bicycles=BicycleConfig(max_bicycles=0))
        )
        == []
    )
    # The bicycles' radius is the vehicles' when it is null, and its own else.
    assert _ambient_ids(SumoBackendConfig(spawn_radius_m=20.0)) == [
        "car1",
        "car2",
        "bike1",
    ]
    assert _ambient_ids(
        SumoBackendConfig(spawn_radius_m=20.0, bicycles=BicycleConfig(radius_m=30.0))
    ) == ["car1", "car2", "bike1", "bike2"]


def test_the_mirror_limits_take_whole_numbers_from_zero() -> None:
    assert SumoBackendConfig.from_mapping({"max_vehicles": 0}).max_vehicles == 0
    assert BicycleConfig.from_mapping({"max_bicycles": 0}).max_bicycles == 0
    assert PedestrianConfig.from_mapping({"max_persons": 0}).max_persons == 0
    for bad in (-1, -2, 2.5, 3.0, True, "3"):
        with pytest.raises(
            ValueError, match="^traffic.options.max_vehicles must be an integer"
        ):
            SumoBackendConfig.from_mapping({"max_vehicles": bad})
        with pytest.raises(
            ValueError,
            match="^traffic.options.bicycles.max_bicycles must be an integer",
        ):
            SumoBackendConfig.from_mapping({"bicycles": {"max_bicycles": bad}})
        with pytest.raises(
            ValueError,
            match="^traffic.options.pedestrians.max_persons must be an integer",
        ):
            SumoBackendConfig.from_mapping({"pedestrians": {"max_persons": bad}})


def test_the_radii_must_be_positive_and_finite() -> None:
    assert (
        SumoBackendConfig.from_mapping({"spawn_radius_m": None}).spawn_radius_m is None
    )
    assert SumoBackendConfig(spawn_radius_m=50).spawn_radius_m == 50
    for bad in (0.0, -5.0, math.nan, math.inf, -math.inf):
        with pytest.raises(
            ValueError, match="^traffic.options.spawn_radius_m must be positive"
        ):
            SumoBackendConfig.from_mapping({"spawn_radius_m": bad})
        with pytest.raises(
            ValueError, match="^traffic.options.bicycles.radius_m must be positive"
        ):
            BicycleConfig(radius_m=bad)
        with pytest.raises(
            ValueError, match="^traffic.options.pedestrians.radius_m must be positive"
        ):
            PedestrianConfig(radius_m=bad)
    for bad in (0.0, -5.0, math.nan, -math.inf):
        with pytest.raises(
            ValueError,
            match="^traffic.options.bicycles.max_distance_m must be positive",
        ):
            BicycleConfig(max_distance_m=bad)
        with pytest.raises(
            ValueError,
            match="^traffic.options.pedestrians.max_distance_m must be positive",
        ):
            PedestrianConfig(max_distance_m=bad)
    # inf is no limit on how far a walk or a ride goes, as before.
    assert BicycleConfig(max_distance_m=math.inf).max_distance_m == math.inf
    assert PedestrianConfig(max_distance_m=math.inf).max_distance_m == math.inf


def test_the_options_refuse_negative_and_non_finite_numbers() -> None:
    positive = (
        "curve_lateral_acceleration",
        "lateral_resolution_m",
        "step_length_s",
    )
    not_negative = ("feedback_distance_m", "warmup_s")
    for bad in (-1.0, math.nan, math.inf):
        for key in positive:
            with pytest.raises(
                ValueError, match=f"^traffic.options.{key} must be positive and finite"
            ):
                SumoBackendConfig.from_mapping({key: bad})
        with pytest.raises(
            ValueError, match="^traffic.options.lane_change_duration_s must be"
        ):
            SumoBackendConfig.from_mapping(
                {"lane_change_duration_s": bad, "lateral_resolution_m": None}
            )
        for key in not_negative:
            with pytest.raises(
                ValueError, match=f"^traffic.options.{key} must be finite and not"
            ):
                SumoBackendConfig.from_mapping({key: bad})
    for key in positive:
        with pytest.raises(
            ValueError, match=f"^traffic.options.{key} must be positive"
        ):
            SumoBackendConfig.from_mapping({key: 0.0})
    # resync_distance_m: inf never puts a car back, as before; NaN, 0 and
    # below are refused.
    assert SumoBackendConfig(resync_distance_m=math.inf).resync_distance_m == math.inf
    for bad in (0.0, -1.0, math.nan, -math.inf):
        with pytest.raises(
            ValueError, match="^traffic.options.resync_distance_m must be positive"
        ):
            SumoBackendConfig.from_mapping({"resync_distance_m": bad})
    # 0 is meaningful for these: never correct SUMO, and no warm-up.
    zero = SumoBackendConfig(feedback_distance_m=0.0, warmup_s=0.0)
    assert zero.feedback_distance_m == 0.0 and zero.warmup_s == 0.0


def test_the_tm_port_must_be_a_port() -> None:
    assert SumoBackendConfig.from_mapping({"tm_port": 8200}).tm_port == 8200
    for bad in (0, -1, 65536, 8000.0, True, "8000"):
        with pytest.raises(
            ValueError, match="^traffic.options.tm_port must be an integer"
        ):
            SumoBackendConfig.from_mapping({"tm_port": bad})


def test_a_null_tm_port_is_the_default() -> None:
    assert SumoBackendConfig.from_mapping({"tm_port": None}).tm_port == 8100


_SECTIONS = {
    "ambient": AmbientTrafficConfig,
    "pedestrians": PedestrianConfig,
    "bicycles": BicycleConfig,
    "mesoscopic": MesoscopicConfig,
}


@pytest.mark.parametrize("key", sorted(_SECTIONS))
def test_a_null_options_section_is_the_default(key: str) -> None:
    config = SumoBackendConfig.from_mapping({key: None})
    assert getattr(config, key) == _SECTIONS[key]()


@pytest.mark.parametrize("key", sorted(_SECTIONS))
@pytest.mark.parametrize(
    ("value", "shown"),
    [(False, "False"), (0, "0"), ("", "''"), ([], "[]"), ("on", "'on'")],
)
def test_an_options_section_that_is_no_mapping_is_refused(
    key: str, value: Any, shown: str
) -> None:
    """Passed through unchecked before #2174, to fail in describe() or
    prepare() with an AttributeError naming no key."""
    with pytest.raises(ValueError) as refused:
        SumoBackendConfig.from_mapping({key: value})
    assert str(refused.value) == (
        f"traffic.options.{key} must be a mapping, got {shown}"
    )


@pytest.mark.parametrize("key", sorted(_SECTIONS))
@pytest.mark.parametrize("value", [None, {}, False])
def test_an_options_section_of_the_wrong_type_is_refused_by_the_constructor(
    key: str, value: Any
) -> None:
    with pytest.raises(ValueError, match=rf"^traffic\.options\.{key} must be an? "):
        SumoBackendConfig(**{key: value})


@pytest.mark.parametrize(
    ("key", "optional"),
    [
        ("net_path", True),
        ("route_path", True),
        ("cache_dir", True),
        ("blueprint", False),
        ("binary", False),
    ],
)
def test_the_text_options_are_checked(key: str, optional: bool, tmp_path: Path) -> None:
    requirement = "non-empty text or null" if optional else "non-empty text"
    for bad, shown in (("", "''"), (False, "False"), (0, "0"), (["a"], "['a']")):
        with pytest.raises(ValueError) as refused:
            SumoBackendConfig.from_mapping({key: bad})
        assert str(refused.value) == (
            f"traffic.options.{key} must be {requirement} (got {shown})"
        )
    # Null is the default in a mapping, as an absent key is (#2143); the
    # constructor refuses it where the field does not take null.
    default = getattr(SumoBackendConfig(), key)
    assert getattr(SumoBackendConfig.from_mapping({key: None}), key) == default
    if optional:
        assert default is None
    else:
        with pytest.raises(ValueError) as refused:
            SumoBackendConfig(**{key: None})  # type: ignore[arg-type]
        assert str(refused.value) == (
            f"traffic.options.{key} must be non-empty text (got None)"
        )
    # A path option names an existing file (#3233).
    text = str(tmp_path / "x") if key in ("net_path", "route_path") else "x"
    (tmp_path / "x").touch()
    assert getattr(SumoBackendConfig.from_mapping({key: text}), key) == text


@pytest.mark.parametrize("key", ["net_path", "route_path"])
def test_a_path_option_that_is_no_file_is_refused(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused only by prepare(), once per case, after the world was loaded,
    or by SUMO, before #3233.  A relative path is read from the working
    directory, as prepare() reads it, and ``~`` expanded."""
    for missing in (str(tmp_path / "none.xml"), str(tmp_path)):
        with pytest.raises(ValueError) as refused:
            SumoBackendConfig.from_mapping({key: missing})
        assert str(refused.value) == (
            f"traffic.options.{key} must be an existing file (got {missing!r})"
        )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError) as refused:
        SumoBackendConfig.from_mapping({key: "none.xml"})
    assert str(refused.value) == (
        f"traffic.options.{key} must be an existing file "
        f"(got 'none.xml', resolved to {Path.cwd() / 'none.xml'})"
    )
    (tmp_path / "there.xml").touch()
    assert (
        getattr(SumoBackendConfig.from_mapping({key: "there.xml"}), key) == "there.xml"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    assert (
        getattr(SumoBackendConfig.from_mapping({key: "~/there.xml"}), key)
        == "~/there.xml"
    )


def test_the_pedestrians_blueprint_is_checked() -> None:
    for bad in ("", False):
        with pytest.raises(
            ValueError, match=r"^traffic\.options\.pedestrians\.blueprint must be"
        ):
            PedestrianConfig.from_mapping({"blueprint": bad})
    assert PedestrianConfig.from_mapping({"blueprint": None}) == PedestrianConfig()
    with pytest.raises(
        ValueError,
        match=r"^traffic\.options\.pedestrians\.blueprint must be non-empty text "
        r"\(got None\)$",
    ):
        PedestrianConfig(blueprint=None)  # type: ignore[arg-type]


def _takes_null(field: dataclasses.Field) -> bool:
    return field.default is None or "Optional[" in str(field.type)


@pytest.mark.parametrize(
    "config_cls",
    [
        AmbientTrafficConfig,
        PedestrianConfig,
        BicycleConfig,
        MesoscopicConfig,
        SumoBackendConfig,
    ],
)
def test_a_null_setting_that_does_not_take_null_is_its_default(
    config_cls: Any,
) -> None:
    """Each of them, not only the text options: an absent or null setting is
    its default (#2143, #2174)."""
    names = [
        field.name
        for field in dataclasses.fields(config_cls)
        if field.init and not _takes_null(field)
    ]
    assert names
    for name in names:
        assert config_cls.from_mapping({name: None}) == config_cls(), name


def test_a_null_setting_that_takes_null_keeps_it() -> None:
    """Null is a value of its own where the field is Optional: no curve
    limit, SUMO's lane-based model -- not the non-null default."""
    config = SumoBackendConfig.from_mapping(
        {"curve_lateral_acceleration": None, "lateral_resolution_m": None}
    )
    assert config.curve_lateral_acceleration is None
    assert config.lateral_resolution_m is None


def test_the_cache_dir_resolves_to_the_default_only_when_null(tmp_path: Path) -> None:
    from autoware_carla_scenario.traffic.sumo.config import default_cache_dir

    assert SumoBackendConfig().resolved_cache_dir() == default_cache_dir()
    given = SumoBackendConfig(cache_dir=str(tmp_path))
    assert given.resolved_cache_dir() == tmp_path


def test_the_default_cache_dir_follows_xdg_cache_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the user's cache directory, as every other cache is (#2187,
    #2507): ``$XDG_CACHE_HOME``, found without a home directory."""
    from autoware_carla_scenario.traffic.sumo.config import default_cache_dir

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def no_home() -> Path:
        raise RuntimeError("no home directory")

    monkeypatch.setattr(Path, "home", staticmethod(no_home))
    assert default_cache_dir() == tmp_path / "autoware_carla_scenario" / "sumo"


def test_null_bicycle_blueprints_are_the_default_list() -> None:
    """Null was ``[]`` before #2174, which keeps every bicycle out of CARLA."""
    config = BicycleConfig.from_mapping({"blueprints": None})
    assert config.blueprints == list(DEFAULT_BICYCLE_BLUEPRINTS)
    assert BicycleConfig.from_mapping({"blueprints": []}).blueprints == []


def test_the_generated_demand_refuses_negative_and_non_finite_numbers() -> None:
    groups = (
        ("ambient", "vehicles_per_hour", AmbientTrafficConfig),
        ("pedestrians", "persons_per_hour", PedestrianConfig),
        ("bicycles", "bicycles_per_hour", BicycleConfig),
    )
    for group, rate, cls in groups:
        # No demand per hour is allowed: as good as none generated.
        assert cls.from_mapping({rate: 0}).period() > 1e9
        for bad in (-1.0, math.nan, math.inf):
            with pytest.raises(
                ValueError, match=f"^traffic.options.{group}.{rate} must be finite"
            ):
                cls.from_mapping({rate: bad})
        for bad in (0.0, -1.0, math.nan, math.inf):
            for key in ("period_s", "end_s"):
                with pytest.raises(
                    ValueError, match=f"^traffic.options.{group}.{key} must be positive"
                ):
                    SumoBackendConfig.from_mapping({group: {key: bad}})
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(
            ValueError, match="^traffic.options.ambient.fringe_factor must be finite"
        ):
            AmbientTrafficConfig(fringe_factor=bad)
        with pytest.raises(
            ValueError, match="^traffic.options.bicycles.min_distance_m must be finite"
        ):
            BicycleConfig(min_distance_m=bad)


#: A network small enough to write by hand: the backend reads its offset and
#: hand, and (faked here) sumolib reads the rest.
_TOY_NET = """<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20" junctionCornerDetail="5" limitTurnSpeed="5.50">
    <location netOffset="0.00,0.00" convBoundary="0.00,0.00,100.00,0.00" \
origBoundary="0.00,0.00,100.00,0.00" projParameter="!"/>
</net>
"""


class _StartTraci:
    """A libsumo that records the command SUMO is started with."""

    __name__ = "libsumo"

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def start(self, cmd: list[str]) -> None:
        self.commands.append(list(cmd))

    def close(self, *args: Any) -> None:
        pass


#: Each generated demand: its group, rate, config class, route file and the
#: prefix randomTrips.py names its trips with.
_DEMANDS: tuple[tuple[str, str, Any, str, str], ...] = (
    ("ambient", "vehicles_per_hour", AmbientTrafficConfig, "ambient", "sumo"),
    ("pedestrians", "persons_per_hour", PedestrianConfig, "pedestrians", "sumoped"),
    ("bicycles", "bicycles_per_hour", BicycleConfig, "bicycles", "sumobike"),
)


def _prepare_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **demand: Any
) -> tuple[Any, list[list[str]], list[str]]:
    """Prepare a backend on a hand-written network with *demand* (the
    ``ambient``, ``pedestrians`` and ``bicycles`` configs, each off unless
    given), randomTrips.py's process and SUMO faked: the backend, the
    randomTrips.py commands run, and the command SUMO was started with."""
    import sys
    import types

    from autoware_carla_scenario.traffic.sumo import backend as backend_module
    from autoware_carla_scenario.traffic.sumo import network as network_module
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    net = tmp_path / "toy.net.xml"
    net.write_text(_TOY_NET)
    sumolib = types.ModuleType("sumolib")
    sumolib.net = SimpleNamespace(  # type: ignore[attr-defined]
        readNet=lambda path, withInternal=False: SimpleNamespace(path=path)
    )
    monkeypatch.setitem(sys.modules, "sumolib", sumolib)
    traci = _StartTraci()
    monkeypatch.setattr(backend_module, "_load_traci", lambda use_libsumo: traci)
    monkeypatch.setattr(network_module, "sumo_home", lambda: tmp_path / "sumo_home")
    trips: list[list[str]] = []
    popen = subprocess.Popen

    def random_trips(cmd: list[str], **kwargs: Any) -> Any:
        trips.append(list(cmd))
        Path(cmd[cmd.index("-r") + 1]).write_text("<routes/>")
        return popen([sys.executable, "-c", ""], **kwargs)

    monkeypatch.setattr(network_module.subprocess, "Popen", random_trips)
    config = SumoBackendConfig(
        net_path=str(net),
        scenario_vehicles="sumo",
        traffic_light_authority="none",
        warmup_s=0.0,
        ambient=demand.pop("ambient", AmbientTrafficConfig(enabled=False)),
        pedestrians=demand.pop("pedestrians", PedestrianConfig(enabled=False)),
        bicycles=demand.pop("bicycles", BicycleConfig(enabled=False)),
    )
    assert not demand
    backend = SumoTrafficBackend(config)
    backend.prepare(
        TrafficContext(
            xodr_path=tmp_path / "unused.xodr",
            fixed_delta_seconds=0.05,
            random_seed=3,
            output_dir=tmp_path / "out",
        )
    )
    (cmd,) = traci.commands
    return backend, trips, cmd


def _route_files(cmd: list[str]) -> list[str]:
    """The route files SUMO is started with (none without ``-r``)."""
    if "-r" not in cmd:
        return []
    return cmd[cmd.index("-r") + 1].split(",")


@pytest.mark.parametrize(("group", "rate", "cls", "stem", "prefix"), _DEMANDS)
def test_a_demand_at_a_rate_of_0_generates_no_trips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: str,
    rate: str,
    cls: Any,
    stem: str,
    prefix: str,
) -> None:
    """#4111: randomTrips.py departs its first trip at -b 0 whatever the
    period, so a rate of 0 still made one.  It is skipped as enabled: false
    is: no randomTrips.py run, no route file, no period described."""
    config = cls(enabled=True, **{rate: 0})
    backend, trips, cmd = _prepare_demand(tmp_path, monkeypatch, **{group: config})
    try:
        assert trips == []
        # Nothing to route: SUMO starts without -r, as with the demand off.
        assert _route_files(cmd) == []
        assert not (tmp_path / "out" / "sumo" / f"{stem}.rou.xml").exists()
        assert backend.describe().get(f"{group}_period_s") is None
    finally:
        backend.close()
    assert not config.generates()


@pytest.mark.parametrize(("group", "rate", "cls", "stem", "prefix"), _DEMANDS)
def test_a_demand_at_a_rate_above_0_is_generated_as_before(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: str,
    rate: str,
    cls: Any,
    stem: str,
    prefix: str,
) -> None:
    """A rate above 0 runs randomTrips.py at one hour over the rate, and a
    period_s set explicitly is used whatever the rate, 0 included."""
    for per_hour, period_s, period in ((1800, None, 2.0), (0, 5.0, 5.0)):
        out = tmp_path / f"{per_hour}"
        out.mkdir()
        config = cls(enabled=True, period_s=period_s, **{rate: per_hour})
        with monkeypatch.context() as patch:
            backend, trips, cmd = _prepare_demand(out, patch, **{group: config})
            try:
                (trip,) = trips
                assert float(trip[trip.index("-p") + 1]) == pytest.approx(period)
                assert trip[trip.index("--prefix") + 1] == prefix
                route = out / "out" / "sumo" / f"{stem}.rou.xml"
                assert _route_files(cmd) == [str(route)]
                assert route.is_file()
                assert backend.describe()[f"{group}_period_s"] == pytest.approx(period)
            finally:
                backend.close()
        assert config.generates()


def test_every_demand_at_a_rate_of_0_still_starts_sumo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With all three at 0, SUMO starts as with all three off: no
    randomTrips.py run and no (empty) --route-files."""
    configs = {
        group: cls(enabled=True, **{rate: 0}) for group, rate, cls, _, _ in _DEMANDS
    }
    backend, trips, cmd = _prepare_demand(tmp_path, monkeypatch, **configs)
    try:
        assert trips == []
        assert "-r" not in cmd and "--route-files" not in cmd
        assert backend.describe()["ambient_period_s"] is None
    finally:
        backend.close()
    with monkeypatch.context() as patch:
        off = tmp_path / "off"
        off.mkdir()
        backend, _trips, off_cmd = _prepare_demand(off, patch)
        backend.close()
    assert [a.replace(str(off), str(tmp_path)) for a in off_cmd] == cmd


#: Every number option of the SUMO backend, as (group, key, message start,
#: whether null is accepted, a valid value): the top-level options with no
#: group, the generated demand's under theirs.
_SUMO_NUMBER_OPTIONS: tuple[tuple[str, str, str, bool, float], ...] = (
    ("", "feedback_distance_m", "must be finite and not negative", False, 1.0),
    ("", "resync_distance_m", "must be positive", False, 8.0),
    (
        "",
        "curve_lateral_acceleration",
        "must be positive and finite or null",
        True,
        3.0,
    ),
    ("", "lateral_resolution_m", "must be positive and finite or null", True, 0.4),
    ("", "step_length_s", "must be positive and finite or null", True, 0.05),
    ("", "warmup_s", "must be finite and not negative", False, 30.0),
    ("", "spawn_radius_m", "must be positive and finite or null", True, 50.0),
    ("ambient", "vehicles_per_hour", "must be finite and not negative", False, 900.0),
    ("ambient", "period_s", "must be positive and finite or null", True, 2.0),
    ("ambient", "end_s", "must be positive and finite", False, 3600.0),
    ("ambient", "fringe_factor", "must be finite and not negative", False, 5.0),
    (
        "pedestrians",
        "persons_per_hour",
        "must be finite and not negative",
        False,
        600.0,
    ),
    ("pedestrians", "period_s", "must be positive and finite or null", True, 2.0),
    ("pedestrians", "end_s", "must be positive and finite", False, 3600.0),
    ("pedestrians", "max_distance_m", "must be positive", False, 500.0),
    ("pedestrians", "radius_m", "must be positive and finite or null", True, 80.0),
    ("bicycles", "bicycles_per_hour", "must be finite and not negative", False, 300.0),
    ("bicycles", "period_s", "must be positive and finite or null", True, 2.0),
    ("bicycles", "end_s", "must be positive and finite", False, 3600.0),
    ("bicycles", "min_distance_m", "must be finite and not negative", False, 10.0),
    ("bicycles", "max_distance_m", "must be positive or null", True, 2000.0),
    ("bicycles", "radius_m", "must be positive and finite or null", True, 80.0),
)


def _sumo_option(group: str, key: str, value: Any) -> SumoBackendConfig:
    if group:
        return SumoBackendConfig.from_mapping({group: {key: value}})
    return SumoBackendConfig.from_mapping({key: value})


def _sumo_option_value(config: SumoBackendConfig, group: str, key: str) -> Any:
    return getattr(getattr(config, group) if group else config, key)


@pytest.mark.parametrize(
    ("group", "key", "message", "nullable", "valid"),
    _SUMO_NUMBER_OPTIONS,
    ids=[f"{group or 'options'}.{key}" for group, key, *_ in _SUMO_NUMBER_OPTIONS],
)
def test_a_sumo_number_option_refuses_what_is_no_number_by_its_key(
    group: str, key: str, message: str, nullable: bool, valid: float
) -> None:
    # A bool passed as 0 or 1 (period_s: true was a 1 s period), and a string
    # or a null in a required field raised a TypeError naming no key (#1663).
    name = re.escape(
        f"traffic.options.{group}.{key}" if group else f"traffic.options.{key}"
    )
    bad: list[Any] = [True, False, "2", "", [1.0], {"a": 1}, 10**400, -(10**400)]
    for value in bad:
        with pytest.raises(ValueError, match=f"^{name} {message}"):
            _sumo_option(group, key, value)
    if not nullable:
        # Null is the default in a mapping (#2174); the constructor refuses it.
        default = _sumo_option_value(SumoBackendConfig(), group, key)
        assert _sumo_option_value(_sumo_option(group, key, None), group, key) == (
            default
        )
        with pytest.raises(ValueError, match=f"^{name} {message}"):
            _constructed((group, key) if group else (key,), None)
    # A huge int is shown without repr()'s digit limit (#1652).
    with pytest.raises(ValueError, match=r"got an integer of about 10\*\*5000\)$"):
        _sumo_option(group, key, 10**5000)
    # A valid number is kept, an int as its float.
    assert _sumo_option_value(_sumo_option(group, key, valid), group, key) == valid
    whole = _sumo_option_value(_sumo_option(group, key, int(valid) or 1), group, key)
    assert type(whole) is float and whole == float(int(valid) or 1)
    if nullable:
        assert _sumo_option_value(_sumo_option(group, key, None), group, key) is None


def test_the_lane_change_duration_refuses_what_is_no_number_by_its_key() -> None:
    def build(value: Any) -> SumoBackendConfig:
        return SumoBackendConfig.from_mapping(
            {"lane_change_duration_s": value, "lateral_resolution_m": None}
        )

    for value in (True, "3", 10**400):
        with pytest.raises(
            ValueError,
            match="^traffic.options.lane_change_duration_s must be positive and finite",
        ):
            build(value)
    duration = build(3).lane_change_duration_s
    assert type(duration) is float and duration == 3.0
    assert build(None).lane_change_duration_s is None


def test_the_shipped_sumo_options_still_load_and_a_bool_is_refused_up_front() -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    run.check_run_config(_shipped(["traffic=sumo"]))
    for override, key in (
        ("traffic.options.ambient.vehicles_per_hour=true", "ambient.vehicles_per_hour"),
        ("traffic.options.warmup_s='30'", "warmup_s"),
        ("traffic.options.mesoscopic.headway_s=true", "headway_s"),
    ):
        with pytest.raises(run.RunConfigError, match=f"{re.escape(key)} must be"):
            run.check_run_config(_shipped(["traffic=sumo", override]))


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        (
            {"warmup_s": -1},
            "traffic.options.warmup_s must be finite and not negative (got -1)",
        ),
        (
            {"spawn_radius_m": 0},
            "traffic.options.spawn_radius_m must be positive and finite or null "
            "(got 0)",
        ),
        (
            {"resync_distance_m": 0},
            "traffic.options.resync_distance_m must be positive (got 0)",
        ),
        (
            {"max_vehicles": -1},
            "traffic.options.max_vehicles must be an integer >= 0 or null (got -1)",
        ),
        (
            {"tm_port": 0},
            "traffic.options.tm_port must be an integer within 1-65535 (got 0)",
        ),
        (
            {"vehicle_control": "pedal"},
            "traffic.options.vehicle_control must be one of physics, teleport "
            "(got 'pedal')",
        ),
        (
            {"lane_change_duration_s": 2},
            "traffic.options.lane_change_duration_s needs "
            "traffic.options.lateral_resolution_m: null",
        ),
        (
            {"ambient": {"end_s": 0}},
            "traffic.options.ambient.end_s must be positive and finite (got 0)",
        ),
        (
            {"ambient": {"enabled": "maybe"}},
            "traffic.options.ambient.enabled must be true or false, got 'maybe'",
        ),
        (
            {"pedestrians": {"max_distance_m": -5}},
            "traffic.options.pedestrians.max_distance_m must be positive (got -5)",
        ),
        (
            {"pedestrians": {"max_persons": -1}},
            "traffic.options.pedestrians.max_persons must be an integer >= 0 or "
            "null (got -1)",
        ),
        (
            {"bicycles": {"radius_m": 0}},
            "traffic.options.bicycles.radius_m must be positive and finite or "
            "null (got 0)",
        ),
        (
            {"bicycles": {"min_distance_m": 3000, "max_distance_m": 2000}},
            "traffic.options.bicycles.min_distance_m must be less than "
            "traffic.options.bicycles.max_distance_m (got 3000 and 2000)",
        ),
        (
            {"bicycles": {"vehicle_control": "pedal"}},
            "traffic.options.bicycles.vehicle_control must be one of physics, "
            "teleport (got 'pedal')",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_a_sumo_option_error_names_the_full_key_and_the_value_as_written(
    mapping: dict[str, Any], message: str
) -> None:
    # A bare `warmup_s` or `bicycles.radius_m` (easy to take for
    # traffic.bicycles), and the float a value became, misled (#2283).
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        SumoBackendConfig.from_mapping(mapping)


def test_the_bicycle_ride_distances_must_be_an_interval() -> None:
    # randomTrips.py keeps a ride min <= distance < max: an inverted or equal
    # pair kept none, and generated no ride without a word (#1452).
    for low, high in ((3000.0, 2000.0), (2000.0, 2000.0)):
        with pytest.raises(
            ValueError,
            match=(
                r"^traffic\.options\.bicycles\.min_distance_m must be less than "
                r"traffic\.options\.bicycles\.max_distance_m"
            ),
        ):
            BicycleConfig(enabled=True, min_distance_m=low, max_distance_m=high)
        with pytest.raises(
            ValueError, match="^traffic.options.bicycles.min_distance_m must be less"
        ):
            SumoBackendConfig.from_mapping(
                {"bicycles": {"min_distance_m": low, "max_distance_m": high}}
            )
    ride = BicycleConfig(min_distance_m=100.0, max_distance_m=100.5)
    assert (ride.min_distance_m, ride.max_distance_m) == (100.0, 100.5)
    # No limit above leaves any shortest ride allowed.
    assert (
        BicycleConfig(min_distance_m=5000.0, max_distance_m=None).max_distance_m is None
    )
    assert (
        BicycleConfig(min_distance_m=5000.0, max_distance_m=math.inf).min_distance_m
        == 5000.0
    )


def test_a_string_is_refused_where_a_sumo_list_setting_belongs() -> None:
    # A string was iterated into its characters: `sumo_args=--verbose` became
    # ['-', '-', 'v', ...] and failed SUMO only once CARLA was up, and a
    # blueprint became ['v', 'e', ...], so no bicycle was mirrored (#1534).
    for bad in ("--verbose", b"--verbose", 3, True, {"a": "b"}):
        with pytest.raises(
            ValueError, match=r"^traffic\.options\.sumo_args must be a list, not"
        ):
            SumoBackendConfig.from_mapping({"sumo_args": bad})
        with pytest.raises(
            ValueError,
            match=r"^traffic\.options\.bicycles\.blueprints must be a list, not",
        ):
            BicycleConfig.from_mapping({"blueprints": bad})
        with pytest.raises(
            ValueError,
            match=r"^traffic\.options\.bicycles\.blueprints must be a list, not",
        ):
            SumoBackendConfig.from_mapping({"bicycles": {"blueprints": bad}})
    # An item that is not a string or a number has no str() that was meant.
    for item in (None, True, ["--verbose"], {"a": "b"}):
        with pytest.raises(
            ValueError,
            match=r"^traffic\.options\.sumo_args\[1\] must be a string or a number",
        ):
            SumoBackendConfig.from_mapping({"sumo_args": ["--verbose", item]})
        with pytest.raises(
            ValueError,
            match=r"^traffic\.options\.bicycles\.blueprints\[0\] must be a string",
        ):
            BicycleConfig.from_mapping({"blueprints": [item]})
    # A list, a tuple or a ListConfig is read; null is empty for sumo_args,
    # and the default list for bicycles.blueprints (#2174).
    from omegaconf import OmegaConf

    for args in (
        ["--verbose", 1],
        ("--verbose", 1),
        OmegaConf.create(["--verbose", 1]),
    ):
        assert SumoBackendConfig.from_mapping({"sumo_args": args}).sumo_args == [
            "--verbose",
            "1",
        ]
    assert SumoBackendConfig.from_mapping({"sumo_args": None}).sumo_args == []
    assert BicycleConfig.from_mapping(
        {"blueprints": ("vehicle.bh.crossbike",)}
    ).blueprints == ["vehicle.bh.crossbike"]
    assert BicycleConfig.from_mapping({"blueprints": None}).blueprints == list(
        DEFAULT_BICYCLE_BLUEPRINTS
    )


@pytest.mark.parametrize(
    ("override", "key"),
    [
        ("traffic.options.sumo_args=--verbose", "traffic.options.sumo_args"),
        (
            "traffic.options.bicycles.blueprints=vehicle.bh.crossbike",
            "traffic.options.bicycles.blueprints",
        ),
    ],
)
def test_a_run_with_a_string_sumo_list_setting_is_refused_up_front(
    override: str, key: str
) -> None:
    import re

    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    cfg = _shipped(["traffic=sumo", override])
    with pytest.raises(
        run.RunConfigError, match=f"{re.escape(key)} must be a list, not str"
    ):
        run.check_run_config(cfg)


def test_a_run_with_inverted_bicycle_ride_distances_is_refused_up_front() -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    cfg = _shipped(
        [
            "traffic=sumo",
            "traffic.options.bicycles.min_distance_m=3000.0",
            "traffic.options.bicycles.max_distance_m=2000.0",
        ]
    )
    with pytest.raises(
        run.RunConfigError, match="bicycles.min_distance_m must be less"
    ):
        run.check_run_config(cfg)


@needs_sumo
def test_max_vehicles_zero_mirrors_no_ambient_vehicle(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, ego = _prepared(
        crossroads, tmp_path, period_s=1.0, max_vehicles=0
    )
    try:
        for i in range(200):
            backend.tick(world, i * 0.05)
        assert backend._ambient == {}
        # SUMO has its traffic all the same; none of it reaches CARLA.
        assert len(backend._traci.vehicle.getIDList()) > 2
        assert not any(
            a.attributes["role_name"].startswith("sumo:") for a in world.spawned
        )
    finally:
        backend.close()


@needs_sumo
def test_max_bicycles_zero_mirrors_no_bicycle(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _ego = _riding(crossroads_with_sidewalks, tmp_path, max_bicycles=0)
    try:
        for i in range(100):
            backend.tick(world, i * 0.05)
        assert _bikes(backend)
        assert _bicycle_mirrors(world) == []
    finally:
        backend.close()


@needs_sumo
def test_max_persons_zero_mirrors_no_pedestrian(
    crossroads_with_sidewalks: Path, tmp_path: Path
) -> None:
    backend, world, _ego = _walking(
        crossroads_with_sidewalks, tmp_path, warmup_s=60.0, max_persons=0
    )
    try:
        for i in range(20):
            backend.tick(world, i * 0.05)
        assert backend._traci.person.getIDCount() > 0
        assert backend._persons == {}
        assert _mirrors(world) == []
    finally:
        backend.close()


class _WalkerLibrary:
    """A blueprint library with some walkers, as a CARLA build has them."""

    def __init__(self, walkers: list[str]) -> None:
        self.walkers = walkers

    def find(self, name: str) -> _Blueprint:
        if name not in self.walkers:
            raise IndexError(
                f"tsc_blueprint_library_find: no blueprint with id '{name}'"
            )
        return _Blueprint(name)

    def filter(self, pattern: str) -> list[_Blueprint]:
        return [_Blueprint(w) for w in self.walkers if fnmatch.fnmatch(w, pattern)]


def _with_walker_blueprint(name: str) -> Any:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._config = SimpleNamespace(  # type: ignore[assignment]
        pedestrians=SimpleNamespace(blueprint=name)
    )
    backend._walker_type = None
    return backend


def test_a_walker_blueprint_the_build_lacks_falls_back_to_one_it_has(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # CARLA 0.10 has none of 0.9's walker.pedestrian.0001 (#449): SUMO's
    # persons are mirrored as a walker it has, said once.
    library = _WalkerLibrary(["walker.pedestrian.0030", "walker.pedestrian.0015"])
    backend = _with_walker_blueprint("walker.pedestrian.0001")
    with caplog.at_level(logging.WARNING):
        assert backend._walker_blueprint(library) == "walker.pedestrian.0015"
        assert backend._walker_blueprint(library) == "walker.pedestrian.0015"
    assert sum("no walker blueprint" in r.getMessage() for r in caplog.records) == 1
    assert (
        _with_walker_blueprint("walker.pedestrian.0030")._walker_blueprint(library)
        == "walker.pedestrian.0030"
    )
    with pytest.raises(RuntimeError, match="no walker.pedestrian"):
        _with_walker_blueprint("walker.pedestrian.0001")._walker_blueprint(
            _WalkerLibrary([])
        )


def test_the_default_walker_blueprints_are_ones_carla_0_10_has() -> None:
    from autoware_carla_scenario import PedestrianEntityConfig
    from autoware_carla_scenario.traffic.sumo.config import PedestrianConfig

    assert PedestrianConfig().blueprint == "walker.pedestrian.0015"
    (walker_type,) = [
        f for f in dataclasses.fields(PedestrianEntityConfig) if f.name == "walker_type"
    ]
    assert walker_type.default == "walker.pedestrian.0015"


class _DeadTraci:
    """A traci (or libsumo) whose SUMO dies right after it starts.

    It keeps traci's module-level registry of connections: ``start`` (libsumo)
    and ``init`` (traci, on the process the backend started) refuse while
    "default" is open, as traci does, and ``close`` frees it.  Anything else
    fails, as with a SUMO process that is gone.
    """

    active: set[str] = set()

    def __init__(self, name: str) -> None:
        self.__name__ = name
        self.starts = 0
        self.closes: list[tuple[Any, ...]] = []

    def start(self, cmd: list[str]) -> None:
        if "default" in _DeadTraci.active:
            raise RuntimeError("Connection 'default' is already active.")
        _DeadTraci.active.add("default")
        self.starts += 1

    def init(self, port: int, *, numRetries: int, label: str, proc: Any) -> None:  # noqa: N803 - traci's name
        assert numRetries == 0 and proc.poll() is None
        if label in _DeadTraci.active:
            raise RuntimeError(f"Connection {label!r} is already active.")
        _DeadTraci.active.add(label)
        self.starts += 1

    def getConnection(self, label: str) -> Any:  # noqa: N802 - traci's name
        from traci.exceptions import TraCIException

        if label not in _DeadTraci.active:
            raise TraCIException(f"Connection {label!r} is not known.")
        return self

    def close(self, *args: Any) -> None:
        self.closes.append(args)
        if "default" not in _DeadTraci.active:
            raise RuntimeError("Connection 'default' is not connected.")
        _DeadTraci.active.discard("default")

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"connection closed by SUMO ({name})")


class _SumoProcess:
    """A SUMO process that runs until it is waited for (its connection
    closed) or killed."""

    started: list["_SumoProcess"] = []

    def __init__(self, args: list[str]) -> None:
        self.args = args
        self.pid = 4242
        self.returncode: Any = None
        _SumoProcess.started.append(self)

    def poll(self) -> Any:
        return self.returncode

    def kill(self) -> None:
        if self.returncode is None:
            self.returncode = -9

    def wait(self, timeout: Any = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def _dead_sumo_backend(
    crossroads: Path, tmp_path: Path, traci: _DeadTraci, monkeypatch: Any
) -> tuple[Any, TrafficContext]:
    """A backend started on *traci*, with every step of it failing."""
    from autoware_carla_scenario.traffic.sumo import backend as backend_module
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    monkeypatch.setattr(backend_module, "_load_traci", lambda use_libsumo: traci)
    monkeypatch.setattr(_DeadTraci, "active", set())
    # Through traci the backend starts SUMO's process itself: a stand-in that
    # runs until its connection closes (netconvert and the rest run).
    popen = subprocess.Popen

    def sumo_or_popen(args: Any, **kwargs: Any) -> Any:
        if "--remote-port" in args:
            return _SumoProcess(args)
        return popen(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", sumo_or_popen)
    monkeypatch.setattr(_SumoProcess, "started", [])
    backend = SumoTrafficBackend(
        SumoBackendConfig(
            scenario_vehicles="sumo",
            traffic_light_authority="none",
            warmup_s=0.0,
            cache_dir=str(tmp_path / "cache"),
        )
    )
    context = TrafficContext(
        xodr_path=crossroads,
        fixed_delta_seconds=0.05,
        random_seed=3,
        output_dir=tmp_path / "out",
    )
    backend.prepare(context)
    assert traci.starts == 1
    return backend, context


@needs_sumo
@pytest.mark.parametrize("name", ["traci", "libsumo"])
def test_close_closes_sumo_after_the_steps_were_given_up_on(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """After 20 failed steps traffic stops, but close still closes SUMO's
    connection rather than leave it open and SUMO orphaned (#1216)."""
    traci = _DeadTraci(name)
    backend, _context = _dead_sumo_backend(crossroads, tmp_path, traci, monkeypatch)
    world = _FakeWorld([])
    for _ in range(20):
        backend.tick(world, 0.0)
    assert not backend._running  # given up on
    backend.close()
    assert traci.closes == [() if name == "libsumo" else (False,)]
    assert _DeadTraci.active == set()
    # Through traci, SUMO's process is reaped too.
    assert backend._sumo_process is None
    assert all(p.returncode is not None for p in _SumoProcess.started)
    backend.close()  # closed once only
    assert len(traci.closes) == 1


@needs_sumo
def test_close_closes_sumo_even_when_an_earlier_step_fails(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A TrafficManager or clock log that fails to close still leaves the
    parameters restored and SUMO disconnected and stopped: an orphaned SUMO
    would refuse the next start as "already active" (#2426)."""
    traci = _DeadTraci("traci")
    backend, _context = _dead_sumo_backend(crossroads, tmp_path, traci, monkeypatch)

    def refuse() -> None:
        raise RuntimeError("TrafficManager gone")

    monkeypatch.setattr(backend._tm, "close", refuse)
    clock_log = SimpleNamespace(close=refuse)
    backend._clock_log = clock_log
    restored: list[bool] = []
    monkeypatch.setattr(backend, "_restore_parameters", lambda: restored.append(True))

    with caplog.at_level(logging.WARNING):
        backend.close()

    assert restored == [True]
    assert traci.closes == [(False,)]
    assert _DeadTraci.active == set()
    assert backend._sumo_process is None
    assert all(p.returncode is not None for p in _SumoProcess.started)
    assert not backend._connected
    assert backend._clock_log is None
    assert "closing the TrafficManager failed" in caplog.text
    assert "closing the clock log failed" in caplog.text


@needs_sumo
@pytest.mark.parametrize("name", ["traci", "libsumo"])
def test_sumo_starts_again_after_the_steps_were_given_up_on(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The next case starts SUMO cleanly after one whose steps were given up
    on, on the same backend and on a new one (#1216)."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    traci = _DeadTraci(name)
    backend, context = _dead_sumo_backend(crossroads, tmp_path, traci, monkeypatch)
    world = _FakeWorld([])
    for _ in range(20):
        backend.tick(world, 0.0)
    backend.prepare(context)  # closes the given-up run first
    assert traci.starts == 2 and backend._running

    for _ in range(20):
        backend.tick(world, 0.0)
    backend.close()
    other = SumoTrafficBackend(backend._config)
    other.prepare(context)
    assert traci.starts == 3 and other._running
    other.close()
    assert _DeadTraci.active == set()


@needs_sumo
def test_what_a_vehicle_is_told_before_the_run_starts_waits_for_it(
    crossroads: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between prepare and start, SUMO is up but drives none of the run's
    vehicles yet: their speed and route are held for when it does, and SUMO
    is not asked about them (#1216 must not change that)."""
    backend, _context = _dead_sumo_backend(
        crossroads, tmp_path, _DeadTraci("traci"), monkeypatch
    )
    world = _FakeWorld([])
    entity = _Entity(_FakeActor(_carla_transform(-60.0, 5.25, 0.0), "npc"), "npc")
    try:
        backend.adopt(entity)
        backend.set_desired_speed(entity, world, 18.0)
        backend.follow_route(entity, world, ["stop"])
        assert backend._waiting_speeds[id(entity)] == pytest.approx(5.0)
        assert backend._waiting_routes[id(entity)] == ["stop"]
    finally:
        backend.close()


@needs_sumo
def test_a_lane_change_starts_where_it_was_asked_and_takes_the_length_asked(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    vehicle = backend._traci.vehicle
    try:
        backend.tick(world, 0.0)
        mode = vehicle.getLaneChangeMode(sumo_id)
        from_m = vehicle.getDistance(sumo_id)
        backend.change_lane(entity, world, LaneChangeDirection.LEFT, 5.0, 15.0)
        assert vehicle.getLaneChangeMode(sumo_id) == 0
        lane = vehicle.getLaneIndex(sumo_id)
        crossed_at = None
        for i in range(400):
            backend.tick(world, (i + 1) * 0.05)
            driven = vehicle.getDistance(sumo_id) - from_m
            lateral = abs(vehicle.getLateralLanePosition(sumo_id))
            if driven < 5.0:
                assert lateral < 0.05
            if crossed_at is None and vehicle.getLaneIndex(sumo_id) == lane + 1:
                crossed_at = driven
            if sumo_id not in backend._lane_change_requests:
                break
        assert crossed_at == pytest.approx(5.0 + 15.0 / 2.0, abs=2.5)
        assert sumo_id not in backend._lane_change_requests
        assert vehicle.getLaneChangeMode(sumo_id) == mode
        assert vehicle.getMaxSpeedLat(sumo_id) < 10.0
        for i in range(40):
            backend.tick(world, (i + 401) * 0.05)
        assert backend.lane_change_finished(entity, world)
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize(
    ("options", "start_after_m", "lane_change_length_m", "refused"),
    [
        ({}, 30.0, 0.0, False),
        ({}, 30.0, 15.0, False),
        # The stretched change falls back to SUMO's own, still 30 m on.
        ({"lateral_resolution_m": None}, 30.0, 15.0, False),
        # A stretched change the marking refuses never starts.
        ({}, 0.0, 15.0, True),
    ],
)
def test_a_lane_change_waiting_to_start_has_not_finished(
    crossroads: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    start_after_m: float,
    lane_change_length_m: float,
    refused: bool,
) -> None:
    """A cut-in then a return asked for after some driving: the return is not
    finished while it waits, though the vehicle is settled on the lane the
    cut-in went to (#2831)."""
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path, **options)
    sumo_id, entity = next(iter(backend._driven.items()))
    vehicle = backend._traci.vehicle
    try:
        backend.tick(world, 0.0)
        lane = vehicle.getLaneIndex(sumo_id)
        backend.change_lane(entity, world, LaneChangeDirection.LEFT, 0.0, 0.0)
        i = 0
        for i in range(400):
            backend.tick(world, (i + 1) * 0.05)
            if backend.lane_change_finished(entity, world):
                break
        assert backend.lane_change_finished(entity, world)
        assert vehicle.getLaneIndex(sumo_id) == lane + 1

        if refused:
            monkeypatch.setattr(
                backend, "_lane_change_allowed", lambda _id, _step: False
            )
        backend.change_lane(
            entity,
            world,
            LaneChangeDirection.RIGHT,
            start_after_m,
            lane_change_length_m,
        )
        assert (sumo_id in backend._lane_change_requests) is not refused
        assert not backend.lane_change_finished(entity, world)
        backend.tick(world, (i + 2) * 0.05)
        assert vehicle.getLaneIndex(sumo_id) == lane + 1
        assert not backend.lane_change_finished(entity, world)
    finally:
        backend.close()


@needs_sumo
def test_a_stretched_lane_change_slows_for_one_ahead_in_the_lane_it_goes_to(
    crossroads: Path, tmp_path: Path
) -> None:
    backend, world, _npc, _ego = _prepared(crossroads, tmp_path)
    sumo_id, entity = next(iter(backend._driven.items()))
    tc = backend._traci
    vehicle = tc.vehicle
    try:
        backend.tick(world, 0.0)
        edge = vehicle.getRoadID(sumo_id)
        lane = vehicle.getLaneIndex(sumo_id)
        position = vehicle.getLanePosition(sumo_id)
        route = f"{edge}_blocker"
        tc.route.add(route, [edge])
        vehicle.add(
            "blocker",
            route,
            departLane=str(lane + 1),
            departPos=str(position + 22.0),
            departSpeed="0",
        )
        vehicle.setSpeed("blocker", 0.0)
        backend.tick(world, 0.05)
        backend.change_lane(entity, world, LaneChangeDirection.LEFT, 0.0, 30.0)
        for i in range(200):
            backend.tick(world, (i + 2) * 0.05)
            assert tc.simulation.getCollidingVehiclesNumber() == 0
            if sumo_id in backend._lane_change_requests:
                assert backend._lane_change_requests[sumo_id].started
        assert vehicle.getSpeed(sumo_id) < 0.1
        assert vehicle.getLanePosition("blocker") > vehicle.getLanePosition(sumo_id)
    finally:
        backend.close()


def test_the_way_ahead_is_the_band_between_it_and_the_lanes_centre() -> None:
    from autoware_carla_scenario.traffic.base import crossing_safe_speed

    def safe(ahead: float, beside: float) -> float:
        return crossing_safe_speed(ahead, beside, 3.5, 2.0, 1.0, 2.0, 1.0, 0.0)

    # 3.5 m to the right of the lane it goes to, so what is to its left counts.
    assert safe(10.0, 0.0) >= 0.0
    assert safe(10.0, -3.5) >= 0.0
    assert safe(10.0, 3.5) < 0.0
    assert safe(-10.0, 0.0) < 0.0
    assert safe(7.0, 0.0) == 0.0


@pytest.mark.parametrize(
    ("state", "passes"),
    [
        ("G", True),
        ("g", True),
        # A dark junction (#2061): a CARLA light switched off sets `o`, and
        # the queue model has no foe traffic to give way to.
        ("o", True),
        ("O", True),
        ("r", False),
        ("R", False),
        ("u", False),
        ("y", False),
        ("s", False),
    ],
)
def test_the_queue_model_passes_a_signal_switched_off(state: str, passes: bool) -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    backend = SumoTrafficBackend.__new__(SumoTrafficBackend)
    backend._edge_signals = {("a", "b"): [("tls", 0), ("tls", 1)]}
    backend._signal_states = {}
    backend._traci = SimpleNamespace(
        trafficlight=SimpleNamespace(getRedYellowGreenState=lambda tls: "r" + state)
    )
    assert backend._meso_gate("a", "b") is passes
    assert backend._meso_gate("a", "c")  # no signal on the move


@pytest.mark.parametrize(
    "umask, mode", [(0o002, 0o775), (0o022, 0o755)], ids=["002", "022"]
)
def test_a_network_cache_entry_has_the_umasks_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask: int, mode: int
) -> None:
    """#4199: the entry is staged with a plain mkdir, not mkdtemp's 0700, so
    the other users of a shared cache can open it.  Built by a stand-in
    netconvert, through its own OpenDRIVE import (roadgen refusing)."""
    import os
    import sys

    from autoware_carla_scenario.traffic.sumo import network as network_module

    netconvert = tmp_path / "netconvert"
    netconvert.write_text(
        "#!/bin/sh\n"
        'case "$*" in *--output-file*) echo "<net/>" > network.net.xml;; esac\n'
    )
    netconvert.chmod(0o755)
    monkeypatch.setattr(network_module, "_binary", lambda name: str(netconvert))
    monkeypatch.setitem(sys.modules, "roadgen", _RefusingRoadgen)
    previous = os.umask(umask)
    try:
        network = network_module.build_network("<OpenDRIVE/>", tmp_path / "cache")
    finally:
        os.umask(previous)
    assert network.net_file.is_file()
    assert network.net_file.parent.stat().st_mode & 0o777 == mode
