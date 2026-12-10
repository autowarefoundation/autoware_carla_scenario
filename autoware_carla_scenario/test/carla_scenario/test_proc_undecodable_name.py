"""A process whose name is not UTF-8 does not stop the /proc readers (#3212).

The kernel cuts a command name to 15 bytes, which can split a UTF-8
character; ``/proc/<pid>/stat`` and ``/proc/<pid>/status`` then hold bytes
that do not decode.  One such process anywhere on the host must not crash
the sweeper's wait for a leftover CARLA server, the CARLA watchdog, or the
Slurm worker's memory sampler.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator

import pytest

from autoware_carla_scenario.server import _WATCHDOG
from autoware_carla_scenario.slurm.worker import _process_tree_rss_kb
from autoware_carla_scenario.sweeper import isolation

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="reads /proc"
)

#: A child that names itself with a UTF-8 character cut in half, then waits.
_CUT_NAME = (
    "import sys, time\n"
    "with open('/proc/self/comm', 'wb') as comm:\n"
    "    comm.write(b'\\xc3\\xa9' * 7 + b'\\xc3')\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)


def _start_cut_name() -> subprocess.Popen[str]:
    child = subprocess.Popen(
        [sys.executable, "-I", "-c", _CUT_NAME], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "ready\n"
        with open(f"/proc/{child.pid}/stat", "rb") as stat:
            raw = stat.read()
        with pytest.raises(UnicodeDecodeError):
            raw.decode("utf-8")
    except BaseException:
        child.kill()
        child.wait()
        raise
    return child


@pytest.fixture
def cut_name() -> Iterator[subprocess.Popen[str]]:
    child = _start_cut_name()
    try:
        yield child
    finally:
        child.kill()
        child.wait()


def test_the_sweeper_reads_the_groups_past_an_undecodable_name(
    cut_name: subprocess.Popen[str],
) -> None:
    group = os.getpgid(cut_name.pid)
    assert isolation._proc_stat(str(cut_name.pid)) is not None
    assert group in isolation._live_groups({group})


def test_the_worker_counts_a_child_with_an_undecodable_name(
    cut_name: subprocess.Popen[str],
) -> None:
    _own, children = _process_tree_rss_kb(os.getpid())
    assert children > 0


#: Runs the watchdog's ``rest_of_group`` (from *argv[1]*) in a session of its
#: own, next to a child named with a cut UTF-8 character.
_WATCHDOG_GROUP = (
    "import os, subprocess, sys\n"
    "source = sys.argv[1]\n"
    "start = source.index('def rest_of_group():')\n"
    "end = source.index('def stop_group():')\n"
    "namespace = {'os': os}\n"
    "exec(source[start:end], namespace)\n"
    "child = subprocess.Popen([sys.executable, '-I', '-c', sys.argv[2]],\n"
    "                         stdout=subprocess.PIPE, text=True)\n"
    "assert child.stdout.readline() == 'ready\\n'\n"
    "try:\n"
    "    print(namespace['rest_of_group']())\n"
    "finally:\n"
    "    child.kill()\n"
    "    child.wait()\n"
)


def test_the_watchdog_sees_its_group_past_an_undecodable_name() -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-c", _WATCHDOG_GROUP, _WATCHDOG, _CUT_NAME],
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "True\n"
