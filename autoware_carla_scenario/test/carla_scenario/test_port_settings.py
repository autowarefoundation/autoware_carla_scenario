"""The ports a run connects on -- ``server.port``, ``traffic_manager.port`` and
``traffic.options.port`` -- are refused before anything starts unless they
are TCP ports (#1423): 0, 70000 or ``true`` used to pass the config check and
fail only at ``client.get_trafficmanager(port)`` with CARLA up."""

from __future__ import annotations

from typing import Any

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario.traffic import build_traffic_manager
from autoware_carla_scenario.traffic.config import TrafficManagerBackendConfig

_NOT_PORTS = [0, -1, 65536, 70000, True, False, 8100.0, "8100"]


def _shipped(overrides: list[str]) -> Any:
    from .test_video_removed import _shipped as compose

    return compose(overrides)


@pytest.mark.parametrize("port", [1, 2000, 8100, 65535])
def test_the_traffic_manager_options_take_a_port(port: int) -> None:
    assert TrafficManagerBackendConfig(port=port).port == port
    assert TrafficManagerBackendConfig.from_mapping({"port": port}).port == port


def test_the_traffic_manager_options_default_to_a_port() -> None:
    assert TrafficManagerBackendConfig().port == 8100
    assert TrafficManagerBackendConfig.from_mapping({}).port == 8100
    assert build_traffic_manager({}).describe()["port"] == 8100


def test_the_traffic_manager_options_read_a_null_port_as_the_default() -> None:
    """As under sumo and hybrid: the YAML groups set
    ``${oc.select:traffic_manager.port,null}`` (#2174)."""
    assert TrafficManagerBackendConfig.from_mapping({"port": None}).port == 8100
    assert build_traffic_manager({"port": None}).describe()["port"] == 8100


@pytest.mark.parametrize("port", _NOT_PORTS)
def test_the_traffic_manager_options_refuse_what_is_not_a_port(port: Any) -> None:
    match = r"^traffic\.options\.port \(traffic_manager\.port\) must be an integer"
    with pytest.raises(ValueError, match=match):
        TrafficManagerBackendConfig(port=port)
    with pytest.raises(ValueError, match=match):
        build_traffic_manager({"port": port})


def test_the_shipped_ports_are_accepted() -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped([])
    assert (cfg.server.port, cfg.traffic_manager.port) == (2000, 8100)
    run.check_run_config(cfg)
    run.check_run_config(_shipped(["traffic=sumo"]))
    run.check_run_config(_shipped(["traffic=none"]))


@pytest.mark.parametrize("key", ["server.port", "traffic_manager.port"])
@pytest.mark.parametrize("value", ["0", "70000", "-1", "true", "8100.0", "'8100'"])
def test_a_run_config_with_a_port_that_is_not_one_is_refused(
    key: str, value: str
) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped([f"{key}={value}"])
    with pytest.raises(run.RunConfigError, match=rf"^{key} must be an integer"):
        run.check_run_config(cfg)


@pytest.mark.parametrize("traffic", ["traffic_manager", "sumo", "none"])
def test_the_traffic_manager_port_is_refused_whichever_backend_runs(
    traffic: str,
) -> None:
    # The queue hands traffic_manager.port to the scenario's entities even
    # when the traffic group's backend reads no port of its own.
    from autoware_carla_scenario.examples import run

    cfg = _shipped([f"traffic={traffic}", "traffic_manager.port=70000"])
    with pytest.raises(run.RunConfigError, match="traffic_manager.port"):
        run.check_run_config(cfg)


@pytest.mark.parametrize("value", ["0", "70000", "true"])
def test_a_run_config_with_a_traffic_options_port_that_is_not_one_is_refused(
    value: str,
) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped([f"traffic.options.port={value}"])
    with pytest.raises(run.RunConfigError, match=r"traffic\.options\.port"):
        run.check_run_config(cfg)


def test_a_legacy_config_without_the_traffic_group_is_refused_too() -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped(["traffic_manager.port=true"])
    OmegaConf.set_struct(cfg, False)
    del cfg["traffic"]
    with pytest.raises(run.RunConfigError, match="traffic_manager.port"):
        run.check_run_config(cfg)


@pytest.mark.parametrize("port", ["true", "8100.0"])
def test_a_legacy_port_reaches_the_backend_as_given(port: str) -> None:
    from autoware_carla_scenario.examples import run

    # Built directly, without the run check: the legacy options must not
    # turn ``true`` into port 1 or ``8100.0`` into 8100 on the way.
    cfg = _shipped([f"traffic_manager.port={port}"])
    OmegaConf.set_struct(cfg, False)
    del cfg["traffic"]
    with pytest.raises(ValueError, match="port"):
        run.build_traffic_backend(cfg)


def test_a_batch_is_refused_for_a_port_before_any_case_runs() -> None:
    from autoware_carla_scenario.examples import run

    good = _shipped([])
    bad = _shipped(["server.port=70000"])
    with pytest.raises(run.RunConfigError, match="server.port"):
        run.check_batch_configs([good, bad], ["good", "bad"])


def test_a_null_server_port_is_refused() -> None:
    # server.port has no default: null used to pass the check and reach the
    # CARLA client (#2089).
    from autoware_carla_scenario.examples import run

    cfg = _shipped(["server.port=null"])
    with pytest.raises(run.RunConfigError, match=r"^server\.port must be an integer"):
        run.check_run_config(cfg)


@pytest.mark.parametrize("traffic", ["traffic_manager", "sumo", "none"])
def test_a_null_traffic_manager_port_is_the_default(traffic: str) -> None:
    # traffic_manager.port: null is the TrafficManager's default port, as the
    # traffic backend reads it (#2089).
    from autoware_carla_scenario.constants import DEFAULT_TM_PORT
    from autoware_carla_scenario.examples import run

    cfg = _shipped([f"traffic={traffic}", "traffic_manager.port=null"])
    run.check_run_config(cfg)
    assert run._traffic_manager_port(cfg) == DEFAULT_TM_PORT
    assert run._traffic_manager_port_text(cfg) in (
        str(DEFAULT_TM_PORT),
        "- (traffic backend none)",
    )
    if traffic == "traffic_manager":
        assert getattr(run.build_traffic_backend(cfg), "port") == DEFAULT_TM_PORT  # noqa: B009
    assert run._traffic_manager_port(_shipped(["traffic_manager.port=8200"])) == 8200


@pytest.fixture
def held_slots(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``server.port=auto``'s slots, locked in a directory of the test's own
    and let go after it."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import ports

    monkeypatch.setattr(ports, "default_lock_dir", lambda: tmp_path)
    yield run._HELD_SLOTS
    for slot in run._HELD_SLOTS.values():
        slot.release()
    run._HELD_SLOTS.clear()


def test_an_auto_server_port_passes_the_check() -> None:
    from autoware_carla_scenario.examples import run

    run.check_run_config(_shipped(["server.port=auto"]))


@pytest.mark.parametrize("traffic", ["traffic_manager", "sumo"])
def test_an_auto_server_port_takes_a_slot_of_the_run_s_own(
    held_slots: Any, traffic: str
) -> None:
    """Two runs at once on the default ports shared one server and one
    TrafficManager port, and both failed: with ``auto`` each takes a slot no
    other run holds, its server, TrafficManager and bridges on it."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.traffic.registry import tm_port_option

    first = _shipped(["server.port=auto", f"traffic={traffic}"])
    second = _shipped(["server.port=auto", f"traffic={traffic}"])
    run.take_local_ports(first)
    run.take_local_ports(second)

    a, b = (held_slots[c.server.port] for c in (first, second))
    assert a.base != b.base
    for cfg, slot in ((first, a), (second, b)):
        assert cfg.server.port == slot.rpc
        assert run._traffic_manager_port(cfg) == slot.traffic_manager
        # And the traffic backend's own TrafficManager port setting.
        option = tm_port_option(traffic)
        assert option is not None
        assert cfg.traffic.options[option] == slot.traffic_manager
        assert run.server_extra_args(cfg) == [
            f"-carla-streaming-port={slot.streaming}",
            f"-carla-secondary-port={slot.secondary}",
        ]
        run.check_run_config(cfg)


def test_a_batch_s_cases_share_its_slot(held_slots: Any) -> None:
    from autoware_carla_scenario.examples import run

    cases = [_shipped(["server.port=auto"]) for _ in range(3)]
    run.take_local_ports(*cases)

    assert len(held_slots) == 1
    assert len({c.server.port for c in cases}) == 1
    run.check_batch_shared(cases, ["a", "b", "c"])


def test_a_fixed_server_port_takes_no_slot(held_slots: Any) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped([])
    run.take_local_ports(cfg)

    assert not held_slots
    assert cfg.server.port == 2000
    assert run.server_extra_args(cfg) == []
