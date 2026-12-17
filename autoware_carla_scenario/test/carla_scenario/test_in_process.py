"""``server.backend=in_process``: mini-carla in this interpreter (#3570).

The simulator comes from the entry point group; these tests register fakes
by replacing ``importlib.metadata.entry_points``.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
from pathlib import Path
from typing import Any, Callable

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario import carla_release, in_process
from autoware_carla_scenario.carla_release import client_ref_for_backend
from autoware_carla_scenario.examples import run
from autoware_carla_scenario.in_process import (
    ENTRY_POINT_GROUP,
    InProcessSimulator,
    InProcessSimulatorError,
    load_in_process_simulator,
)
from autoware_carla_scenario.scenario_queue import ScenarioQueue
from autoware_carla_scenario.server import (
    BACKEND_IN_PROCESS,
    BACKEND_MINI_CARLA,
    BACKENDS,
    CarlaServerManager,
)

_REPO = Path(__file__).resolve().parents[3]
_XODR = _REPO / "data" / "nishishinjuku_carla.xodr"


class FakeSimulator:
    """Records what it is asked."""

    def __init__(self) -> None:
        self.served: list[tuple[str, str]] = []
        self.closed = 0

    def serve_map(self, name: str, xodr_path: str) -> None:
        self.served.append((name, xodr_path))

    def close(self) -> None:
        self.closed += 1


class CallableSimulator(FakeSimulator):
    """A simulator that is callable too: taken as it is, not called."""

    def __call__(self) -> None:
        raise AssertionError("called")


class _Entry:
    """An entry point: its name, value and what it loads."""

    def __init__(self, name: str, loads: Any) -> None:
        self.name = name
        self.value = f"fake_module:{name}"
        self.group = ENTRY_POINT_GROUP
        self._loads = loads

    def load(self) -> Any:
        return self._loads


def _register(monkeypatch: pytest.MonkeyPatch, *entries: _Entry) -> None:
    def entry_points(**kwargs: Any) -> list[_Entry]:
        assert kwargs == {"group": ENTRY_POINT_GROUP}
        return list(entries)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)


def _factory_of(simulator: FakeSimulator) -> Callable[[], FakeSimulator]:
    return lambda: simulator


# -- discovery ----------------------------------------------------------------------


def test_a_registered_class_is_instantiated(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch, _Entry("sim", FakeSimulator))
    simulator = load_in_process_simulator()
    assert isinstance(simulator, FakeSimulator)
    assert isinstance(simulator, InProcessSimulator)


def test_a_registered_factory_is_called(monkeypatch: pytest.MonkeyPatch) -> None:
    made = FakeSimulator()
    _register(monkeypatch, _Entry("sim", _factory_of(made)))
    assert load_in_process_simulator() is made


@pytest.mark.parametrize("make", [FakeSimulator, CallableSimulator])
def test_a_registered_simulator_is_taken_as_it_is(
    monkeypatch: pytest.MonkeyPatch, make: Callable[[], FakeSimulator]
) -> None:
    simulator = make()
    _register(monkeypatch, _Entry("sim", simulator))
    assert load_in_process_simulator() is simulator


def test_none_registered_names_the_group(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch)
    with pytest.raises(InProcessSimulatorError) as info:
        load_in_process_simulator()
    message = str(info.value)
    assert ENTRY_POINT_GROUP in message
    assert "typesafe_carla build with the in-process simulator" in message


def test_more_than_one_registered_lists_them(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch, _Entry("one", FakeSimulator), _Entry("two", FakeSimulator))
    with pytest.raises(InProcessSimulatorError) as info:
        load_in_process_simulator()
    message = str(info.value)
    assert "found 2 in-process simulators" in message
    assert "one = fake_module:one" in message
    assert "two = fake_module:two" in message


def test_the_same_entry_point_listed_twice_is_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A distribution found twice on sys.path lists its entry points twice.
    _register(monkeypatch, _Entry("sim", FakeSimulator), _Entry("sim", FakeSimulator))
    assert isinstance(load_in_process_simulator(), FakeSimulator)


@pytest.mark.parametrize("loads", [object(), lambda: object()])
def test_what_is_no_simulator_is_refused(
    monkeypatch: pytest.MonkeyPatch, loads: Any
) -> None:
    _register(monkeypatch, _Entry("sim", loads))
    with pytest.raises(InProcessSimulatorError, match="no serve_map"):
        load_in_process_simulator()


def test_the_real_lookup_reads_the_group() -> None:
    # typesafe_carla registers its own in every build ...
    assert [(e.name, e.value) for e in in_process._entry_points()] == [
        ("mini_carla", "typesafe_carla.carla.in_process:InProcessSimulator")
    ]
    # ... which only its Pyodide build can make.
    with pytest.raises(InProcessSimulatorError, match="Pyodide build"):
        load_in_process_simulator()


def test_a_simulator_that_cannot_be_made_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuses() -> FakeSimulator:
        raise RuntimeError("no in-process server in this build")

    _register(monkeypatch, _Entry("sim", refuses))
    with pytest.raises(InProcessSimulatorError, match="no in-process server"):
        load_in_process_simulator()


# -- the server manager -------------------------------------------------------------


@pytest.fixture
def simulator(monkeypatch: pytest.MonkeyPatch) -> FakeSimulator:
    made = FakeSimulator()
    _register(monkeypatch, _Entry("sim", _factory_of(made)))

    def no_launch(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("in_process launched a process")

    monkeypatch.setattr(subprocess, "Popen", no_launch)
    carla_release.note_server_version(None)
    return made


def test_it_is_a_backend() -> None:
    assert BACKEND_IN_PROCESS == "in_process"
    assert BACKEND_IN_PROCESS in BACKENDS
    cfg = OmegaConf.create({"server": {"backend": "in_process"}})
    assert run.server_backend(cfg) == BACKEND_IN_PROCESS


def test_it_needs_no_client_switch() -> None:
    assert client_ref_for_backend(BACKEND_IN_PROCESS) is None
    assert carla_release.backend_client_problem(BACKEND_IN_PROCESS) is None


def test_start_serves_the_maps_named_before_it(
    simulator: FakeSimulator, tmp_path: Path
) -> None:
    xodr = tmp_path / "my.xodr"
    xodr.write_text("<OpenDRIVE/>")
    manager = CarlaServerManager(backend=BACKEND_IN_PROCESS)
    manager.serve_map("Carla/Maps/MyMap", str(xodr))
    assert simulator.served == []
    assert not manager.is_alive()

    manager.start()

    assert simulator.served == [("MyMap", str(xodr.resolve()))]
    assert manager.is_alive()
    assert not manager.reused
    assert carla_release.server_is_mini_carla()
    # Started again (a queue handed a started server): not served again.
    manager.start()
    assert simulator.served == [("MyMap", str(xodr.resolve()))]
    manager.stop()


def test_a_map_named_after_start_is_served_at_once(
    simulator: FakeSimulator, tmp_path: Path
) -> None:
    first = tmp_path / "a.xodr"
    first.write_text("<OpenDRIVE/>")
    second = tmp_path / "b.xodr"
    second.write_text("<OpenDRIVE/>")
    with CarlaServerManager(backend=BACKEND_IN_PROCESS) as manager:
        manager.serve_map("A", str(first))
        manager.serve_map("A", str(first))  # the same: not again
        manager.serve_map("A", str(second))  # replaced
    assert simulator.served == [
        ("A", str(first.resolve())),
        ("A", str(second.resolve())),
    ]


def _maps_dir(tmp_path: Path) -> Path:
    """A maps directory with two maps and entries that are none."""
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "Extra.xodr").write_text("<OpenDRIVE/>")
    (maps_dir / "Nishi.xodr").write_text("<OpenDRIVE/>")
    (maps_dir / "Dangling.xodr").symlink_to(tmp_path / "missing.xodr")
    (maps_dir / "Folder.xodr").mkdir()
    (maps_dir / "Broken.xodr").write_text("not OpenDRIVE")
    (maps_dir / "notes.txt").write_text("not a map")
    return maps_dir


def test_a_maps_directory_map_is_served_only_when_loaded(
    simulator: FakeSimulator, tmp_path: Path
) -> None:
    # The in-process simulator builds each map it is served: the directory's
    # are not all served at start, so its broken entries do not matter (#3598).
    maps_dir = _maps_dir(tmp_path)
    manager = CarlaServerManager(
        backend=BACKEND_IN_PROCESS, mini_carla_maps_dir=str(maps_dir)
    )
    manager.serve_map("Nishi", str(_XODR))
    manager.start()
    try:
        assert simulator.served == [("Nishi", str(_XODR.resolve()))]
        manager.serve_from_maps_dir("Carla/Maps/Extra")
        manager.serve_from_maps_dir("Extra")  # served already: not again
        # One serve_map named wins over the directory's.
        manager.serve_from_maps_dir("Nishi")
        # One the directory does not have is left to the simulator.
        manager.serve_from_maps_dir("GridTown")
        assert simulator.served == [
            ("Nishi", str(_XODR.resolve())),
            ("Extra", str((maps_dir / "Extra.xodr").resolve())),
        ]
        # A broken entry the run loads is refused, naming it.
        for name in ("Dangling", "Folder"):
            with pytest.raises(FileNotFoundError, match=f"map '{name}'"):
                manager.serve_from_maps_dir(name)
    finally:
        manager.stop()


def test_a_restart_serves_the_maps_directory_map_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    made: list[FakeSimulator] = []

    def factory() -> FakeSimulator:
        made.append(FakeSimulator())
        return made[-1]

    _register(monkeypatch, _Entry("sim", factory))
    maps_dir = _maps_dir(tmp_path)
    manager = CarlaServerManager(
        backend=BACKEND_IN_PROCESS, mini_carla_maps_dir=str(maps_dir)
    )
    manager.serve_from_maps_dir("Extra")  # before start: served at start
    manager.start()
    manager.stop()
    manager.start()
    extra = ("Extra", str((maps_dir / "Extra.xodr").resolve()))
    assert [s.served for s in made] == [[extra], [extra]]
    manager.stop()


def test_the_queue_serves_its_map_from_the_maps_directory(
    simulator: FakeSimulator, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    maps_dir = _maps_dir(tmp_path)
    queue = ScenarioQueue(
        map_name="Extra",
        server_backend=BACKEND_IN_PROCESS,
        mini_carla_maps_dir="~/maps",  # expanded
    )
    queue._server.start()
    try:
        assert simulator.served == [("Extra", str((maps_dir / "Extra.xodr").resolve()))]
    finally:
        queue._server.stop()


def test_a_mini_carla_is_given_the_whole_maps_directory(tmp_path: Path) -> None:
    maps_dir = _maps_dir(tmp_path)
    manager = CarlaServerManager(
        backend=BACKEND_MINI_CARLA, mini_carla_maps_dir=str(maps_dir)
    )
    manager.serve_from_maps_dir("Extra")  # mini-carla reads it itself
    assert manager._maps == {}
    assert manager._maps_dir_names() == [
        "Broken",
        "Dangling",
        "Extra",
        "Folder",
        "Nishi",
    ]


def test_a_missing_maps_directory_is_refused(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="mini_carla_maps_dir must be a directory"):
        CarlaServerManager(backend=BACKEND_IN_PROCESS, mini_carla_maps_dir=str(missing))
    # Whatever the host: it is read in this interpreter.
    with pytest.raises(ValueError, match="mini_carla_maps_dir must be a directory"):
        CarlaServerManager(
            host="192.0.2.1",
            backend=BACKEND_IN_PROCESS,
            mini_carla_maps_dir=str(missing),
        )
    for host in (None, "192.0.2.1"):
        server: dict[str, object] = {
            "backend": BACKEND_IN_PROCESS,
            "mini_carla_maps_dir": str(missing),
        }
        if host is not None:
            server["host"] = host
        cfg = OmegaConf.create({"server": server})
        with pytest.raises(ValueError, match="server.mini_carla_maps_dir must be"):
            run._check_mini_carla_maps_dir(cfg)
    cfg = OmegaConf.create(
        {
            "server": {
                "backend": BACKEND_IN_PROCESS,
                "mini_carla_maps_dir": str(tmp_path),
            }
        }
    )
    run._check_mini_carla_maps_dir(cfg)


def test_stop_closes_it_once(simulator: FakeSimulator) -> None:
    manager = CarlaServerManager(backend=BACKEND_IN_PROCESS)
    manager.stop()  # never started: nothing to close
    assert simulator.closed == 0
    manager.start()
    manager.stop()
    manager.stop()
    assert simulator.closed == 1
    assert not manager.is_alive()


def test_a_restart_loads_it_again_and_serves_the_maps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    made: list[FakeSimulator] = []

    def factory() -> FakeSimulator:
        made.append(FakeSimulator())
        return made[-1]

    _register(monkeypatch, _Entry("sim", factory))
    xodr = tmp_path / "m.xodr"
    xodr.write_text("<OpenDRIVE/>")
    manager = CarlaServerManager(backend=BACKEND_IN_PROCESS)
    manager.serve_map("M", str(xodr))
    manager.start()
    manager.stop()
    manager.start()
    assert [s.served for s in made] == [[("M", str(xodr.resolve()))]] * 2
    assert [s.closed for s in made] == [1, 0]
    manager.stop()


def test_start_without_a_simulator_is_the_lookups_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register(monkeypatch)
    manager = CarlaServerManager(backend=BACKEND_IN_PROCESS)
    with pytest.raises(InProcessSimulatorError, match=ENTRY_POINT_GROUP):
        manager.start()
    assert not manager.is_alive()


def test_the_queue_serves_the_map_as_on_mini_carla(simulator: FakeSimulator) -> None:
    queue = ScenarioQueue(
        xodr_path=_XODR,
        overwrite_xodr=True,
        map_name="NishishinjukuMap",
        server_backend=BACKEND_IN_PROCESS,
    )
    assert queue._server.backend == BACKEND_IN_PROCESS
    assert queue._overwrite_xodr is False
    queue._server.start()
    try:
        assert simulator.served == [("NishishinjukuMap", str(_XODR.resolve()))]
    finally:
        queue._server.stop()
    assert simulator.closed == 1
