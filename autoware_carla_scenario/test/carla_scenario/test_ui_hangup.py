"""A hang-up stops the viewer's run (#3227).

The run's job is in a session of its own, which the hang-up of the
viewer's terminal does not reach: a SIGHUP used to kill the viewer before
its shutdown stopped the job, and the job ran on, orphaned.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform"
)

_VIEWER = textwrap.dedent(
    """
    import sys
    import threading

    from autoware_carla_scenario import ui
    from autoware_carla_scenario.ui import runner

    def start() -> None:
        runner.start_run([["scenario=x"]])
        print("started", flush=True)

    threading.Timer(1.0, start).start()
    ui.main(["--host", "127.0.0.1", "--port", sys.argv[1],
             "--base-path", sys.argv[2]])
    """
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie is gone too: the job's parent (the viewer) is not this test.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state != "Z"


def _wait(predicate, timeout: float) -> bool:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


def test_a_hang_up_stops_the_run(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "job.pid"
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/sh\necho $$ > "{pid_file}"\nexec sleep 300\n')
    uv.chmod(0o755)
    script = tmp_path / "viewer.py"
    script.write_text(_VIEWER)
    base = tmp_path / "outputs"
    base.mkdir()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    viewer = subprocess.Popen(  # noqa: S603
        [sys.executable, str(script), str(_free_port()), str(base)],
        env=env,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    job = 0
    try:
        assert viewer.stdout is not None
        assert viewer.stdout.readline().strip() == "started"
        assert _wait(lambda: pid_file.is_file() and pid_file.read_text().strip(), 20)
        job = int(pid_file.read_text())
        assert _alive(job)
        viewer.send_signal(signal.SIGHUP)
        viewer.wait(timeout=60)
        assert _wait(lambda: not _alive(job), 20), "the job outlived the viewer"
    finally:
        if viewer.poll() is None:
            viewer.kill()
            viewer.wait()
        if job and _alive(job):
            os.kill(job, signal.SIGKILL)
