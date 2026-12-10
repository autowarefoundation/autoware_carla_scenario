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
from collections.abc import Callable
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform"
)

_VIEWER = textwrap.dedent(
    """
    import socket
    import sys
    import threading
    import time

    from autoware_carla_scenario import ui
    from autoware_carla_scenario.ui import runner

    port = int(sys.argv[1])

    def start() -> None:
        # Once uvicorn serves, its signal handlers are in place.
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.05)
        runner.start_run([["scenario=x"]])

    threading.Thread(target=start, daemon=True).start()
    ui.main(["--host", "127.0.0.1", "--port", str(port),
             "--base-path", sys.argv[2]])
    """
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _alive(pid: int) -> bool:
    """Whether *pid* runs: a zombie counts as gone, as the job's parent is
    the viewer, not this test, and nothing here reaps it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state != "Z"


def _wait(predicate: Callable[[], object], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


def _viewer_with_a_job(
    tmp_path: Path, ignore_hangup: bool = False
) -> tuple[subprocess.Popen[bytes], int]:
    """A viewer running a job (a stub ``uv`` that sleeps), and the job's pid."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "job.pid"
    uv = bin_dir / "uv"
    uv.write_text(
        f'#!/bin/sh\necho $$ > "{pid_file}.tmp"\n'
        f'mv "{pid_file}.tmp" "{pid_file}"\nexec sleep 300\n'
    )
    uv.chmod(0o755)
    script = tmp_path / "viewer.py"
    script.write_text(_VIEWER)
    base = tmp_path / "outputs"
    base.mkdir()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    # As nohup does: an ignored hang-up stays ignored across exec (no
    # preexec_fn, which may deadlock in a process with threads).
    command = ["sh", "-c", 'trap "" HUP; exec "$0" "$@"'] if ignore_hangup else []
    viewer = subprocess.Popen(  # noqa: S603
        [*command, sys.executable, str(script), str(_free_port()), str(base)],
        env=env,
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    started = _wait(lambda: pid_file.is_file() or viewer.poll() is not None, 60)
    if not started or not pid_file.is_file():
        _stop(viewer, 0)
        pytest.fail(f"the viewer started no job (exit {viewer.poll()})")
    return viewer, int(pid_file.read_text())


def _stop(viewer: subprocess.Popen[bytes], job: int) -> None:
    if viewer.poll() is None:
        viewer.kill()
        viewer.wait()
    if job and _alive(job):
        os.kill(job, signal.SIGKILL)


def test_a_hang_up_stops_the_run(tmp_path: Path) -> None:
    viewer, job = _viewer_with_a_job(tmp_path)
    try:
        assert _alive(job)
        viewer.send_signal(signal.SIGHUP)
        viewer.wait(timeout=60)
        assert _wait(lambda: not _alive(job), 20), "the job outlived the viewer"
    finally:
        _stop(viewer, job)


def test_a_hang_up_ignored_by_nohup_stays_ignored(tmp_path: Path) -> None:
    viewer, job = _viewer_with_a_job(tmp_path, ignore_hangup=True)
    try:
        viewer.send_signal(signal.SIGHUP)
        went_down = _wait(lambda: viewer.poll() is not None, 3)
        assert not went_down, "nohup's viewer went down on a hang-up"
        assert _alive(job)
        viewer.send_signal(signal.SIGTERM)
        viewer.wait(timeout=60)
        assert _wait(lambda: not _alive(job), 20)
    finally:
        _stop(viewer, job)
