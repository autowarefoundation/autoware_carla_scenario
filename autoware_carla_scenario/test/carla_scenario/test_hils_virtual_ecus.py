"""Virtual ECUs (hilspy's ``ecu://``) in a run: the bridge's configuration,
the run's own bridge (``hils.config``), and the action and condition."""

from __future__ import annotations

import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest

import autoware_carla_scenario.hils as hils
from autoware_carla_scenario import EcuSendAction, EcuValueCondition
from autoware_carla_scenario.actions import CommunicationLossAction
from autoware_carla_scenario.conditions import ComparisonRule
from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.hils import HilsConfigError, load_config, parse_config
from autoware_carla_scenario.hils.values import ecu_fields, ecu_value

from .test_hils import _carla, _Ego, _mem, _ScriptedBridge, _until, _World, _entity

pytest.importorskip("hilspy")

EXAMPLE = Path(hils.__file__).parent / "virtual_ecus"


@pytest.fixture(autouse=True)
def _ego_unregistered() -> Iterator[None]:
    yield
    unregister_entity("Ego")


@pytest.fixture
def files(tmp_path: Path) -> Path:
    """The example, to edit."""
    return Path(shutil.copytree(EXAMPLE, tmp_path / "ecus"))


def _document(directory: Path, **device: Any) -> Dict[str, Any]:
    ecus: Dict[str, Any] = {"url": f"ecu://{directory / 'system.json'}", **device}
    return {"devices": {"ecus": ecus}}


def _write(directory: Path, document: Dict[str, Any]) -> Path:
    path = directory / "test.yaml"
    path.write_text(json.dumps(document))  # JSON is YAML.
    return path


class _Run:
    """A run whose ego the configuration *path* drives: ticks the world, then
    the entity, as the runner does."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, path: Path, stem: Path, **config: Any
    ) -> None:
        import autoware_carla_scenario.hils.embedded as embedded

        self.world = _World()
        self.ego = _Ego(7)
        self.world.actors.append(self.ego)
        module = _carla(self.world)
        link = embedded.EmbeddedLink
        monkeypatch.setattr(
            embedded, "EmbeddedLink", lambda c, record=None: link(c, record, module)
        )
        self.entity = HilsEgoEntity(HilsEgoConfig(config=str(path), **config), "t")
        self.entity.set_output_stem(stem)
        self.entity._vehicle = self.ego  # type: ignore[assignment]
        register_entity("Ego", self.entity)
        self.entity.on_scenario_start(self.world)  # type: ignore[arg-type]

    @property
    def error(self) -> Any:
        """Why the entity ended the run, if it did."""
        return self.entity.termination_reason

    def tick(self, count: int = 1) -> None:
        for _ in range(count):
            self.world.tick()
            self.entity.on_tick(self.world, 0.0)  # type: ignore[arg-type]

    @property
    def control(self) -> Any:
        return self.ego.controls[-1]

    def end(self) -> None:
        self.entity.on_scenario_end(self.world)  # type: ignore[arg-type]
        self.entity._close()


# -- configuration -----------------------------------------------------------


def test_the_example_loads() -> None:
    config = load_config(EXAMPLE / "hils.yaml")
    (device,) = config.devices
    assert device.is_ecus and device.codec == "json"
    # Relative to the file, wherever the run was started.
    assert device.url == f"ecu://{EXAMPLE / 'system.json'}"


@pytest.mark.parametrize(
    ("device", "error"),
    [
        ({"url": "ecu://"}, "names a system file"),
        ({"url": "ecu://nowhere.json"}, "is not a file"),
        ({"url": "ecu://{0}?trace=false"}, "leave trace out"),
        ({"codec": "dbc:network.dbc"}, "take the json codec"),
        (
            {"messages": [{"name": "VCU", "fields": {"speed": 1}, "period": 0.1}]},
            "leave period out",
        ),
    ],
)
def test_what_virtual_ecus_do_not_take_is_refused(
    device: Dict[str, Any], error: str
) -> None:
    if "url" in device:
        url = device["url"].replace("{0}", str(EXAMPLE / "system.json"))
        device = {**device, "url": url}
    with pytest.raises(HilsConfigError, match=error):
        parse_config(_document(EXAMPLE, **device))


def test_raw_data_to_virtual_ecus_is_refused() -> None:
    document = _document(EXAMPLE)
    document["lifecycle"] = {"scenario_start": [{"send": "ecus", "data": "00"}]}
    with pytest.raises(HilsConfigError, match="take no raw data"):
        parse_config(document)


@pytest.mark.parametrize(
    ("extra", "error"),
    [({"clock": "wall"}, "simulated time"), ({"canvas": "c.yaml"}, "canvas.config")],
)
def test_a_run_refuses_what_needs_the_resident_bridge(
    files: Path, extra: Dict[str, Any], error: str
) -> None:
    from autoware_carla_scenario.hils.embedded import load_embedded_config

    (files / "c.yaml").write_text("")
    path = _write(files, {**_document(files), **extra})
    with pytest.raises(HilsConfigError, match=error):
        load_embedded_config(path)


# -- the run's own bridge ----------------------------------------------------


def test_virtual_ecus_drive_the_ego(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _Run(monkeypatch, EXAMPLE / "hils.yaml", tmp_path / "S")
    assert not run.entity.termination_requested
    run.world.speed = 5.0
    run.tick(3)
    assert run.entity.is_initialized
    # 0.08 / (km/h) below the 30 km/h asked for, over the simulated CAN.
    assert run.control.throttle == pytest.approx(0.08 * (30.0 - 18.0))
    assert run.control.brake == 0.0

    # An output that stays the same is no stale command: 2 simulated seconds.
    run.tick(40)
    assert run.control.throttle == pytest.approx(0.96)

    # The scenario silences the ADAS, and sees the VCU stop the car.
    safe = EcuValueCondition("VCU", "state.On", "SafeStop", label="safe")
    assert safe.check(None, 0.0) is None  # type: ignore[arg-type]
    EcuSendAction("ADAS", "silent=true").tick(None, 0.0)  # type: ignore[arg-type]
    run.tick()
    assert safe.check(None, 0.0) is None  # type: ignore[arg-type]
    assert safe.last == "Drive"
    run.tick(4)
    result = safe.check(None, 0.0)  # type: ignore[arg-type]
    assert result is not None and result.passed
    assert run.control.brake == pytest.approx(0.6)
    brake = EcuValueCondition(
        "VCU", "brake", 0.5, ComparisonRule.GREATER_THAN, "ecus", label="b"
    )
    on = EcuValueCondition("VCU", "ignition", True, label="on")
    run.tick()
    brake.check(None, 0.0)  # type: ignore[arg-type]
    on.check(None, 0.0)  # type: ignore[arg-type]
    run.tick()
    assert brake.check(None, 0.0) is not None  # type: ignore[arg-type]
    assert on.check(None, 0.0) is not None  # type: ignore[arg-type]
    run.end()
    assert not run.entity.termination_requested

    lines = (tmp_path / "S.ecus.jsonl").read_text().splitlines()
    log = [json.loads(line) for line in lines]
    assert any(
        m["name"] == "ecu.log" and "Drive -> SafeStop" in m["fields"]["message"]
        for m in log
    )


def test_a_run_of_virtual_ecus_repeats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for stem in ("A", "B"):
        with monkeypatch.context() as patch:
            run = _Run(patch, EXAMPLE / "hils.yaml", tmp_path / stem)
            run.tick(10)
            run.end()
    a, b = ((tmp_path / f"{stem}.ecus.jsonl").read_bytes() for stem in ("A", "B"))
    assert a and a == b


def test_a_cut_from_a_virtual_ecu_goes_stale_and_comes_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _Run(monkeypatch, EXAMPLE / "hils.yaml", tmp_path / "S", stale_s=0.2)
    run.world.speed = 5.0
    run.tick(3)
    loss = CommunicationLossAction("ecus", messages="VCU", direction="from_ecu")
    loss.tick(None, 0.0)  # type: ignore[arg-type]
    run.tick(3)
    assert run.control.throttle == pytest.approx(0.96)
    run.tick(3)
    assert (run.control.throttle, run.control.brake) == (0.0, 1.0)
    # What changed meanwhile is not lost: hilspy reports each change once.
    run.world.speed = 6.0
    run.tick(2)
    loss.close()
    run.tick(2)
    assert run.control.throttle == pytest.approx(0.08 * (30.0 - 21.6))
    run.end()


def test_warmup_steps_go_by_the_runs_ticks(
    monkeypatch: pytest.MonkeyPatch, files: Path, tmp_path: Path
) -> None:
    import yaml

    document = yaml.safe_load((files / "hils.yaml").read_text())
    document["lifecycle"]["warmup"] = [
        {"wait": "ecus", "name": "VCU", "fields": {"state.On": "Drive"}},
        {"sleep": 0.2},
    ]
    with monkeypatch.context() as patch:
        run = _Run(patch, _write(files, document), tmp_path / "S")
    run.tick(3)
    assert not run.entity.is_initialized
    run.tick(4)
    assert run.entity.is_initialized
    run.end()

    document["lifecycle"]["warmup"][0]["fields"] = {"state.On": "SafeStop"}
    document["lifecycle"]["warmup"][0]["timeout"] = 0.2
    with monkeypatch.context() as patch:
        run = _Run(patch, _write(files, document), tmp_path / "S")
        run.tick(8)
    assert run.entity.termination_requested
    assert "warmup: ecus sent no VCU" in str(run.entity.termination_reason)
    run.end()


@pytest.mark.parametrize(
    ("device", "error"),
    [
        (
            {"inputs": [{"name": "TCU", "command": {"throttle": "t"}}]},
            "no ECU 'TCU'; the ECUs are ADAS, VCU",
        ),
        (
            {"inputs": [{"name": "VCU", "command": {"throttle": "pedal"}}]},
            "'VCU' has no variable pedal",
        ),
    ],
)
def test_an_input_that_is_not_there_fails_the_start(
    monkeypatch: pytest.MonkeyPatch,
    files: Path,
    tmp_path: Path,
    device: Dict[str, Any],
    error: str,
) -> None:
    run = _Run(monkeypatch, _write(files, _document(files, **device)), tmp_path / "S")
    assert error in str(run.error)


def test_a_message_that_cannot_be_set_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, files: Path, tmp_path: Path
) -> None:
    device = {"messages": [{"name": "VCU", "fields": {"velocity": "$speed"}}]}
    run = _Run(monkeypatch, _write(files, _document(files, **device)), tmp_path / "S")
    run.tick()
    assert run.entity.termination_requested
    assert "VCU cannot be set" in str(run.entity.termination_reason)
    run.end()


@pytest.mark.parametrize(
    ("ask", "error"),
    [
        (lambda: EcuSendAction("TCU", "a=1").tick(None, 0.0), "no virtual ECU 'TCU'"),
        (lambda: EcuSendAction("VCU", "nope=1").tick(None, 0.0), "nope"),
        (lambda: EcuSendAction("VCU", "brake=1").tick(None, 0.0), "brake"),
        (
            lambda: EcuSendAction("VCU", "a=1", "can").tick(None, 0.0),
            "can",
        ),
        (
            lambda: EcuValueCondition("TCU", "a", 1, label="x").check(None, 0.0),
            "watch: no virtual ECU 'TCU'",
        ),
    ],
)
def test_a_name_there_is_none_of_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ask: Any, error: str
) -> None:
    run = _Run(monkeypatch, EXAMPLE / "hils.yaml", tmp_path / "S")
    run.tick(2)
    ask()
    run.tick()
    assert run.entity.termination_requested
    assert error in str(run.entity.termination_reason)
    run.end()


def test_an_unknown_variable_is_said_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = _Run(monkeypatch, EXAMPLE / "hils.yaml", tmp_path / "S")
    condition = EcuValueCondition("VCU", "sped", 1, label="typo")
    for _ in range(4):
        run.tick()
        assert condition.check(None, 0.0) is None  # type: ignore[arg-type]
    said = [r for r in caplog.records if "has no field 'sped'" in r.getMessage()]
    assert len(said) == 1
    run.end()


# -- the resident bridge -----------------------------------------------------


def test_a_resident_bridge_serves_virtual_ecus_and_a_real_ecus_message(
    tmp_path: Path,
) -> None:
    """``scenario-hils`` with an ``ecu://`` device beside another: the run
    reaches both over the link."""
    import hilspy

    from autoware_carla_scenario.hils.bridge import HilsBridge

    world = _World()
    ego = _Ego(7)
    world.actors.append(ego)
    url = _mem()
    real = hilspy.open(url, "json")
    document = {
        "runner": {"listen": "127.0.0.1:0"},
        **json.loads(json.dumps(_document(EXAMPLE))),
    }
    document["devices"]["real"] = {"url": url, "codec": "json"}
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        host, port = bridge.link_address  # type: ignore[misc]
        entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port))
        entity._vehicle = ego  # type: ignore[assignment]
        register_entity("Ego", entity)
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        tick = lambda: entity.on_tick(world, 0.0)  # type: ignore[arg-type]  # noqa: E731
        assert _until(lambda: (tick(), entity.is_initialized)[1], world)

        EcuSendAction("VCU", {"ignition": True}).tick(world, 0.0)  # type: ignore[arg-type]
        standby = EcuValueCondition("VCU", "state.On", "Standby", label="s")
        assert _until(
            lambda: (tick(), standby.check(world, 0.0))[1] is not None,  # type: ignore[arg-type]
            world,
        )

        EcuSendAction("Wake", "level=3", "real").tick(world, 0.0)  # type: ignore[arg-type]
        message = real.recv(5.0)
        assert message is not None
        assert (message.name, dict(message.fields)) == ("Wake", {"level": 3})
        ready = EcuValueCondition("Status", "ready", 1, device="real", label="r")
        assert ready.check(world, 0.0) is None  # type: ignore[arg-type]

        def answered() -> bool:
            real.send("Status", {"ready": 1})
            tick()
            return ready.check(world, 0.0) is not None  # type: ignore[arg-type]

        assert _until(answered, world)
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert not entity.termination_requested
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        real.close()


def test_a_bridge_too_old_for_it_ends_the_run() -> None:
    bridge = _ScriptedBridge([{"type": "ready"}])
    entity = _entity(bridge.port)
    assert not entity.send_message("VCU", {"ignition": True})
    assert "too old" in entity.termination_reason


# -- the action and the condition --------------------------------------------


def test_the_action_and_the_condition_check_their_arguments() -> None:
    action = EcuSendAction("ADAS", "cruise=true, set_speed = 40,mode=Eco,gain=0.5", "")
    assert action.fields == {
        "cruise": True,
        "set_speed": 40,
        "mode": "Eco",
        "gain": 0.5,
    }
    assert action.device is None and action.needs_tick_loop
    bad: List[Any] = ["", "a", "a=", "=1", "a=1,a=2", {}, {"a": None}, "a=nan"]
    for fields in bad:
        with pytest.raises(ValueError, match="EcuSendAction: fields"):
            EcuSendAction("VCU", fields)
    with pytest.raises(ValueError, match="names no ECU"):
        EcuSendAction(" ", "a=1")
    with pytest.raises(ValueError, match="only the rule EQUAL_TO"):
        EcuValueCondition("V", "state", "On", ComparisonRule.LESS_THAN, label="x")
    with pytest.raises(ValueError, match="field names nothing"):
        EcuValueCondition("V", "", 1, label="x")
    with pytest.raises(ValueError, match="tolerance"):
        EcuValueCondition("V", "f", 1, tolerance=-1.0, label="x")
    assert ecu_value(" 2 ", "x") == 2 and ecu_value("On", "x") == "On"
    assert ecu_fields({"a": "false"}, "x") == {"a": False}


def test_they_say_another_ego_once(caplog: pytest.LogCaptureFixture) -> None:
    action = EcuSendAction("VCU", "a=1", once=False)
    condition = EcuValueCondition("VCU", "a", 1, label="x")
    with caplog.at_level(logging.WARNING):
        for i in range(3):
            action.tick(None, float(i))  # type: ignore[arg-type]
            assert condition.check(None, 0.0) is None  # type: ignore[arg-type]
    assert sum("not driven through the HILS" in r.message for r in caplog.records) == 2


def test_an_ecu_whose_fmu_failed_runs_no_more(caplog: pytest.LogCaptureFixture) -> None:
    from types import SimpleNamespace

    from autoware_carla_scenario.hils.ecus import EcuTrace

    trace = EcuTrace("ecus")
    values = {"ecu": "VCU", "values": {"brake": 0.5}}
    assert trace.take(SimpleNamespace(name="ecu.values", fields=values)) == "VCU"
    assert trace.running("VCU")
    failure = {"ecu": "VCU", "message": "fmi2DoStep: error"}
    assert trace.take(SimpleNamespace(name="ecu.error", fields=failure)) is None
    # Its last values stay readable, but drive the ego no longer.
    assert not trace.running("VCU")
    assert trace.values("VCU") == {"brake": 0.5}
    assert "VCU stopped: fmi2DoStep: error" in caplog.text


def test_a_real_ecu_beside_virtual_ones_does_not_seem_silent(
    monkeypatch: pytest.MonkeyPatch, files: Path, tmp_path: Path
) -> None:
    """A run faster than real time, and one that ticks several times before it
    serves the bridge: an ECU sending every 20 ms by the wall clock is heard."""
    import hilspy

    import autoware_carla_scenario.hils.embedded as embedded

    # A bus in memory stands for a real one: its ECU keeps to the wall clock.
    monkeypatch.setattr(embedded, "is_simulated", lambda device: False)
    url = _mem()
    system = json.loads((files / "system.json").read_text())
    system["buses"]["can0"]["url"] = url
    del system["ecus"]["ADAS"]
    (files / "system.json").write_text(json.dumps(system))
    document = _document(files)
    document["lifecycle"] = {
        "scenario_start": [
            {"send": "ecus", "name": "VCU", "fields": {"ignition": True}},
            {"wait": "ecus", "name": "VCU", "fields": {"state.On": "Drive"}},
        ]
    }
    adas = hilspy.open(url, f"dbc:{files / 'network.dbc'}")
    stop = threading.Event()

    def send() -> None:
        while not stop.wait(0.02):
            adas.send("DriveRequest", {"Enable": 1, "TargetSpeed": 30})

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    try:
        run = _Run(monkeypatch, _write(files, document), tmp_path / "S")
        run.tick()
        run.world.frame += 4  # Ticks the run did not serve.
        run.tick(20)
        stop.set()
        thread.join()
        assert "Drive -> SafeStop" not in (tmp_path / "S.ecus.jsonl").read_text()
        # Truly silent, it is noticed.
        run.tick(5)
        run.end()
        assert "Drive -> SafeStop" in (tmp_path / "S.ecus.jsonl").read_text()
    finally:
        stop.set()
        adas.close()
