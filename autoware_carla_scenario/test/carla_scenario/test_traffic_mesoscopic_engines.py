"""Selecting the engine far traffic runs in by name, including one from
another package (``traffic.options.mesoscopic.engine``).

SUMO's own mesoscopic simulation is only the engine selected by default: the
queue model is another, and a package may register its own, which every
backend that simulates far traffic mesoscopically then builds.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from autoware_carla_scenario.traffic.base import TrafficBackendError
from autoware_carla_scenario.traffic.fidelity import MesoscopicConfig
from autoware_carla_scenario.traffic.mesoscopic import MesoLink, MesoscopicTraffic
from autoware_carla_scenario.traffic.mesoscopic_engines import (
    DEFAULT_MESOSCOPIC_ENGINE,
    MesoscopicEngineRequest,
    available_mesoscopic_engines,
    build_mesoscopic_engine,
    get_mesoscopic_engine,
    register_mesoscopic_engine,
    unregister_mesoscopic_engine,
)
from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

_LINKS = {"a": MesoLink("a", 100.0, 1, 10.0), "b": MesoLink("b", 100.0, 1, 10.0)}


@pytest.fixture
def plugin() -> Iterator[list[MesoscopicEngineRequest]]:
    """An engine from somewhere else -- the queue model, recording what it
    was asked for -- removed again so it cannot leak."""
    requests: list[MesoscopicEngineRequest] = []

    def build(request: MesoscopicEngineRequest) -> MesoscopicTraffic:
        requests.append(request)
        return MesoscopicTraffic(request.links, gate=request.gate)

    register_mesoscopic_engine("plugin", build)
    yield requests
    unregister_mesoscopic_engine("plugin")


def _request(engine: str, **fields: Any) -> MesoscopicEngineRequest:
    return MesoscopicEngineRequest(
        config=MesoscopicConfig(enabled=True, engine=engine),
        links=_LINKS,
        net_file=Path("unused.net.xml"),
        **fields,
    )


def test_sumo_is_the_default_engine_and_only_one_of_the_built_ins() -> None:
    assert DEFAULT_MESOSCOPIC_ENGINE == "sumo"
    assert MesoscopicConfig().engine == DEFAULT_MESOSCOPIC_ENGINE
    assert MesoscopicConfig.from_mapping({}).engine == DEFAULT_MESOSCOPIC_ENGINE
    assert {"sumo", "queue"} <= set(available_mesoscopic_engines())
    assert get_mesoscopic_engine("sumo").needs_sumo
    assert not get_mesoscopic_engine("queue").needs_sumo


def test_the_queue_engine_builds_the_queue_model_with_the_gate() -> None:
    def gate(a: str, b: str) -> bool:
        return False

    model = build_mesoscopic_engine(_request("queue", gate=gate))
    assert isinstance(model, MesoscopicTraffic)
    assert model._gate is gate
    off = MesoscopicConfig(enabled=True, engine="queue", junction_control=False)
    request = _request("queue", gate=gate)
    request.config = off
    assert build_mesoscopic_engine(request)._gate is None  # type: ignore[attr-defined]


def test_a_registered_engine_is_selected_and_built(
    plugin: list[MesoscopicEngineRequest],
) -> None:
    assert "plugin" in available_mesoscopic_engines()
    config = MesoscopicConfig.from_mapping({"enabled": True, "engine": "plugin"})
    assert config.engine == "plugin"
    sumo = SumoBackendConfig.from_mapping({"mesoscopic": {"engine": "plugin"}})
    assert sumo.mesoscopic.engine == "plugin"
    model = build_mesoscopic_engine(_request("plugin", seed=7, step_length=0.1))
    assert isinstance(model, MesoscopicTraffic) and model.has_link("a")
    assert len(plugin) == 1
    assert plugin[0].seed == 7 and plugin[0].step_length == 0.1
    assert plugin[0].binary == ""


def test_an_unknown_engine_is_refused_listing_the_registered_ones(
    plugin: list[MesoscopicEngineRequest],
) -> None:
    message = (
        "traffic.options.mesoscopic.engine must be one of sumo, plugin, queue "
        "(got 'vissim')"
    )
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        MesoscopicConfig.from_mapping({"enabled": True, "engine": "vissim"})
    # Off, the name is not looked up (no plugin walk), only when built.
    assert MesoscopicConfig.from_mapping({"engine": "vissim"}).engine == "vissim"
    with pytest.raises(ValueError, match="^" + re.escape(message)):
        build_mesoscopic_engine(_request("vissim"))
    with pytest.raises(ValueError, match="mesoscopic_engines"):
        get_mesoscopic_engine("vissim")


def test_a_plugin_may_override_a_built_in_engine() -> None:
    built: list[str] = []

    def build(request: MesoscopicEngineRequest) -> MesoscopicTraffic:
        built.append(request.config.engine)
        return MesoscopicTraffic(request.links)

    original = get_mesoscopic_engine("queue")
    register_mesoscopic_engine("queue", build)
    try:
        build_mesoscopic_engine(_request("queue"))
        assert built == ["queue"]
    finally:
        register_mesoscopic_engine(
            "queue", original.factory, needs_sumo=original.needs_sumo
        )


def test_an_engine_that_does_not_start_is_a_backend_error() -> None:
    def build(request: MesoscopicEngineRequest) -> MesoscopicTraffic:
        raise OSError("no such simulator")

    register_mesoscopic_engine("broken", build)
    try:
        with pytest.raises(TrafficBackendError, match="'broken' did not start"):
            build_mesoscopic_engine(_request("broken"))
    finally:
        unregister_mesoscopic_engine("broken")


@pytest.mark.parametrize("name", ["", None, 3])
def test_an_engine_needs_a_name(name: Any) -> None:
    with pytest.raises(ValueError, match="name"):
        register_mesoscopic_engine(name, lambda request: MesoscopicTraffic({}))
