"""The SLURM cleanup finds and stops the server of a slot whatever its backend (#3850).

The worker (:func:`~autoware_carla_scenario.slurm.ports.kill_carla_on_port`),
the SLURM watchdog (:class:`~autoware_carla_scenario.slurm.ports.CarlaWatchdog`)
and the job script find a task's simulator by the slot's
``-carla-rpc-port=<port>``.  mini-carla takes no such argument -- it refuses
one it does not know -- so the watchdog that leads every launched server's
process group (``server._dying_with_this_process``) carries it, and the
cleanup stops that whole group.

The simulators here are fakes: a shell script that, like ``CarlaUnreal.sh``,
runs a ``sleep`` as its child, which carries no marker of its own.  They are
started as :meth:`CarlaServerManager.start` starts a server, from the command
:meth:`CarlaServerManager._launch_command` builds.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from autoware_carla_scenario.server import (
    BACKEND_CARLA,
    BACKEND_MINI_CARLA,
    CarlaServerManager,
    _dying_with_this_process,
)
from autoware_carla_scenario.slurm.manifest import BatchLayout
from autoware_carla_scenario.slurm.ports import (
    CarlaWatchdog,
    PortSlot,
    _server_processes,
    carla_processes_on_port,
    kill_carla_on_port,
)
from autoware_carla_scenario.slurm.settings import SlurmSettings
from autoware_carla_scenario.slurm.submit import job_script

from ._slurm_ports import port_range

#: A fake simulator: runs its "server" (a sleep, which carries none of the
#: arguments) as a child, writes that child's pid beside itself and waits.
_FAKE_SIMULATOR = '#!/bin/sh\nsleep 120 &\necho $! > "$0.pid"\nwait\n'
#: One that, and whose "server", ignore ``SIGTERM``: only a ``SIGKILL`` stops it.
_STUBBORN_SIMULATOR = "#!/bin/sh\ntrap '' TERM\n" + _FAKE_SIMULATOR.split("\n", 1)[1]


def _alive(pid: int) -> bool:
    """Whether *pid* runs and is not a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(errors="replace")
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


class _Servers:
    """Fake servers started as the manager starts them, killed after the test."""

    def __init__(self, tmp_path: Path, port: int) -> None:
        self.tmp_path = tmp_path
        self.port = port
        self.started: list[subprocess.Popen[bytes]] = []
        self.managers: list[CarlaServerManager] = []

    def start(
        self, backend: str, *, stubborn: bool = False
    ) -> tuple[subprocess.Popen[bytes], int]:
        """Launch one; the watchdog leading its group, and the child's pid."""
        fake = self.tmp_path / f"fake-{backend}"
        source = _STUBBORN_SIMULATOR if stubborn else _FAKE_SIMULATOR
        fake.write_text(source, encoding="utf-8")
        fake.chmod(0o755)
        manager = CarlaServerManager(port=self.port, backend=backend)
        self.managers.append(manager)
        command = manager._launch_command(fake)
        process = subprocess.Popen(
            _dying_with_this_process(command, self.port),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.started.append(process)
        pid_file = Path(f"{fake}.pid")
        deadline = time.monotonic() + 30
        while not pid_file.is_file() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "the fake simulator never started"
            time.sleep(0.05)
        return process, int(pid_file.read_text())

    def close(self) -> None:
        for process in self.started:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            process.wait(timeout=30)
        for manager in self.managers:
            manager.stop()  # removes a mini-carla's maps directory


@pytest.fixture
def servers(tmp_path: Path) -> Iterator[_Servers]:
    with port_range() as base:
        started = _Servers(tmp_path, base + 7)
        try:
            yield started
        finally:
            started.close()


def _wait_gone(pid: int, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while _alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


_BACKENDS = pytest.mark.parametrize("backend", [BACKEND_CARLA, BACKEND_MINI_CARLA])


@pytest.mark.parametrize("stubborn", [False, True], ids=["exits", "ignores-term"])
@_BACKENDS
def test_the_port_cleanup_finds_and_stops_the_whole_server(
    servers: _Servers, backend: str, stubborn: bool
) -> None:
    """A mini-carla's command line has no marker: it was not found, and its
    slot was released while it still ran (#3850).  A launcher's child, which
    has none either, is found and stopped with it."""
    watchdog, server = servers.start(backend, stubborn=stubborn)
    found = carla_processes_on_port(servers.port)
    assert watchdog.pid in found
    assert server in found
    assert kill_carla_on_port(servers.port, grace_s=1.0 if stubborn else 5.0) == []
    assert watchdog.wait(timeout=10) is not None
    assert _wait_gone(server), "the server outlived the cleanup"
    assert carla_processes_on_port(servers.port) == []


def test_the_watchdog_carries_the_port_marker(servers: _Servers) -> None:
    """mini-carla refuses an argument it does not know, so the marker is the
    watchdog's, not mini-carla's."""
    manager = CarlaServerManager(port=servers.port, backend=BACKEND_MINI_CARLA)
    try:
        command = manager._launch_command(Path("/bin/mini-carla"))
    finally:
        manager.stop()
    assert not any("carla-rpc-port" in arg for arg in command)
    argv = _dying_with_this_process(command, servers.port)
    assert argv[argv.index(command[0]) - 1] == f"-carla-rpc-port={servers.port}"
    assert argv[-len(command) :] == command


def test_the_group_of_a_process_that_merely_carries_the_marker_is_spared(
    servers: _Servers,
) -> None:
    """Only a group the marked process leads is taken: a marked process that
    runs in this test's group is signalled alone."""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(120)",
            f"-carla-rpc-port={servers.port}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while not carla_processes_on_port(servers.port):
            assert time.monotonic() < deadline, "the process never showed up"
            time.sleep(0.05)
        assert os.getpgid(process.pid) == os.getpgid(0) != process.pid
        assert carla_processes_on_port(servers.port) == [process.pid]
    finally:
        process.kill()
        process.wait(timeout=10)


@_BACKENDS
def test_the_slurm_watchdog_holds_the_slot_until_the_server_is_gone(
    servers: _Servers, tmp_path: Path, backend: str
) -> None:
    """A worker that died leaves its server to the SLURM watchdog, which
    removed the ``.port`` file and let the slot go at once when it found no
    marked process (#3850)."""
    _watchdog, server = servers.start(backend)
    port_file = tmp_path / "0-0.port"
    port_file.write_text(f"{servers.port}\n", encoding="utf-8")
    slot = PortSlot(index=0, base=servers.port)
    guard = CarlaWatchdog(slot, port_file)
    process = guard._process
    assert process is not None and process.stdin is not None
    process.stdin.close()  # the worker died: end of file, no "done"
    process.wait(timeout=60)
    assert _wait_gone(server), "the server outlived the SLURM watchdog"
    assert not port_file.exists()


def _cleanup_lines(script: str) -> str:
    """The job script's fallback that stops the CARLA of a killed worker."""
    match = re.search(
        r'^if \[ -s "\$PORT_FILE" \]; then\n.*?^fi\n', script, re.S | re.M
    )
    assert match is not None, script
    return match.group(0)


@pytest.mark.parametrize("stubborn", [False, True], ids=["exits", "ignores-term"])
@_BACKENDS
def test_the_job_script_stops_the_server_of_a_killed_worker(
    servers: _Servers, tmp_path: Path, backend: str, stubborn: bool
) -> None:
    """The job script's fallback stops the whole server, mini-carla's too
    (#3850), one that ignores ``SIGTERM`` with the ``SIGKILL``; under a
    ``set -e`` too, which a kill of what is already gone must not end before
    the port file is removed."""
    layout = BatchLayout(tmp_path / "batch")
    manifest = {"python": "/venv/bin/python", "cwd": str(tmp_path), "env": {}}
    script = job_script(layout, manifest, SlurmSettings(), 0)
    watchdog, server = servers.start(backend, stubborn=stubborn)
    port_file = tmp_path / "0-0.port"
    port_file.write_text(f"{servers.port}\n", encoding="utf-8")
    result = subprocess.run(
        [
            "bash",
            "-c",
            f"set -eu\nPORT_FILE={port_file}\n{_cleanup_lines(script)}echo finished",
        ],
        check=True,
        timeout=60,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert result.stdout == "finished\n"
    assert watchdog.wait(timeout=10) is not None
    assert _wait_gone(server), "the server outlived the job script"
    assert not port_file.exists()


def test_the_job_script_finds_the_groups_again_before_the_sigkill() -> None:
    """A group found before the ``SIGTERM`` may be gone 5 s later and its id
    another group's: the ``SIGKILL`` goes to the groups found then."""
    block = _cleanup_lines(
        job_script(
            BatchLayout(Path("/b")),
            {"python": "/venv/bin/python", "cwd": "/w", "env": {}},
            SlurmSettings(),
            0,
        )
    )
    lines = [line.strip() for line in block.splitlines()]
    sleep = lines.index("sleep 5")
    kill = next(i for i, line in enumerate(lines) if "kill -KILL -- $groups" in line)
    assert sleep < lines.index("groups=$(marked_groups)", sleep) < kill


def test_a_remembered_group_with_nothing_left_is_dropped(servers: _Servers) -> None:
    """kill_carla_on_port remembers a server's group past its leader, but not
    past its last process: the id may then lead another task's group."""
    process = subprocess.Popen(
        ["sleep", "120"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        pids, groups = _server_processes(servers.port, {process.pid})
        assert (pids, groups) == ([process.pid], {process.pid})
    finally:
        process.kill()
        process.wait(timeout=10)
    assert _server_processes(servers.port, {process.pid}) == ([], set())
