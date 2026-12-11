"""Files the framework reads and writes are UTF-8 whatever the locale (#3235).

Run under ``LC_ALL=C`` with UTF-8 mode off, Python's default text encoding is
ASCII: a file opened without ``encoding=`` cannot hold a road named 西新宿 or
an author named Jürgen.  Each check runs in such a child process, its
script ASCII (the command line is decoded with the locale too).

The checks below name the readers one by one, so a read they do not name is
not run in the C locale; and ruff's PLW1514 only sees a call on what it can
tell is a ``Path``, not on ``self._on_host(launch)`` or a parameter -- which
is how the launch XML, ``devcontainer.json`` and Compose reads slipped past
#3236 (#3365).  :func:`test_text_files_name_their_encoding` closes that gap:
it scans the package for every text-mode ``open``/``read_text``/
``write_text`` call, whatever it is called on, and fails on one that names
no ``encoding=``.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the C locale is a POSIX one"
)

_SCRIPT = r"""
import json, sys, types
from pathlib import Path

assert sys.flags.utf8_mode == 0, "UTF-8 mode is on"
here = Path(sys.argv[1])
check = sys.argv[2]

if check == "xodr":
    from autoware_carla_scenario.traffic.sumo.geometry import world_opendrive
    path = here / "map.xodr"
    path.write_bytes('<OpenDRIVE><header name="\u897f\u65b0\u5bbf"/></OpenDRIVE>'.encode())
    text = world_opendrive(types.SimpleNamespace(xodr_path=str(path), world=None), "sumo")
    assert "\u897f\u65b0\u5bbf" in text, text
elif check == "net":
    from autoware_carla_scenario.traffic.sumo.options import _net_lefthand, _net_offset
    path = here / "map.net.xml"
    path.write_bytes(
        '<!-- \u897f\u65b0\u5bbf -->\n<net version="1.20" lefthand="true">\n'
        '    <location netOffset="1.5,-2.0"/>\n    <edge id="\u9752\u6885\u8857\u9053"/>\n</net>\n'.encode()
    )
    assert _net_offset(path) == (1.5, -2.0)
    assert _net_lefthand(path)
elif check == "metadata":
    from autoware_carla_scenario.wosac.__main__ import _mapping
    path = here / "meta.yaml"
    path.write_bytes('authors: ["J\u00fcrgen M\u00fcller", "\u7530\u4e2d \u592a\u90ce"]\n'.encode())
    assert _mapping(path, "--metadata")["authors"][1] == "\u7530\u4e2d \u592a\u90ce"
elif check == "sidecar":
    from autoware_carla_scenario.run_outputs import WOSAC_SUFFIX, wosac_agents_path
    from autoware_carla_scenario.wosac.pack import read_run
    rollouts = here / ("run" + WOSAC_SUFFIX)
    wosac_agents_path(rollouts).write_bytes(
        json.dumps({"seed": 1, "scenario": "\u897f\u65b0\u5bbf"}, ensure_ascii=False).encode()
    )
    assert read_run(rollouts)["scenario"] == "\u897f\u65b0\u5bbf"
elif check == "keyframes":
    from autoware_carla_scenario.actions.smart_pedestrian import _read_keyframes
    path = here / "keyframes.json"
    path.write_bytes(
        json.dumps(
            {"note": "\u6b69\u884c\u8005", "keyframes": [{"time_s": 0.0, "joints": {}}]},
            ensure_ascii=False,
        ).encode()
    )
    assert len(_read_keyframes(path)) == 1
elif check == "launch":
    from autoware_carla_scenario.autoware_stack.docker import (
        DockerAutowareConfig,
        DockerAutowareLauncher,
    )
    workspace = here / "autoware"
    share = workspace / "install/autoware_carla_interface/share/autoware_carla_interface"
    (share / "launch").mkdir(parents=True)
    (share / "launch/autoware_carla_interface.launch.xml").write_bytes(
        '<launch>\n  <!-- \u30b7\u30ca\u30ea\u30aa\u30e2\u30fc\u30c9 -->\n'
        '  <arg name="scenario_mode" default="false"/>\n</launch>\n'.encode()
    )
    launcher = DockerAutowareLauncher(
        DockerAutowareConfig(
            workspace=workspace,
            launch=("autoware_launch", "e2e_simulator.launch.xml"),
            docker="docker",
            mounts={},
            rosdep=False,
        )
    )
    assert launcher.has_scenario_support()
elif check in ("devcontainer", "compose"):
    from autoware_carla_scenario.autoware_stack.devcontainer import read_devcontainer
    config_dir = here / ".devcontainer" / "universe"
    config_dir.mkdir(parents=True)
    if check == "devcontainer":
        config = {
            "image": "ghcr.io/autowarefoundation/autoware:universe",
            "containerEnv": {"AUTHOR": "J\u00fcrgen"},
        }
    else:
        config = {"dockerComposeFile": "compose.yaml", "service": "autoware"}
        (config_dir / "compose.yaml").write_bytes(
            "# \u897f\u65b0\u5bbf\n"
            "services:\n"
            "  autoware:\n"
            "    image: ghcr.io/autowarefoundation/autoware:universe\n"
            "    environment:\n"
            "      AUTHOR: J\u00fcrgen\n".encode()
        )
    (config_dir / "devcontainer.json").write_bytes(
        ("// \u897f\u65b0\u5bbf\n" + json.dumps(config, ensure_ascii=False)).encode()
    )
    container = read_devcontainer(here, "universe", env={})
    assert container.image == "ghcr.io/autowarefoundation/autoware:universe"
    assert container.environment["AUTHOR"] == "J\u00fcrgen", container.environment
else:
    raise SystemExit(f"unknown check {check}")
"""


@pytest.mark.parametrize(
    "check",
    [
        "xodr",
        "net",
        "metadata",
        "sidecar",
        "keyframes",
        "launch",
        "devcontainer",
        "compose",
    ],
)
def test_non_ascii_files_are_read_as_utf8_in_the_c_locale(
    tmp_path: Path, check: str
) -> None:
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(tmp_path), check],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


_PACKAGE = Path(__file__).resolve().parents[2] / "src" / "autoware_carla_scenario"

#: The text-mode calls that may leave ``encoding=`` out, as (module, call)
#: -> why: none reads or writes anything but ASCII, or they open no text.
_UNPINNED = {
    (
        "carla_install.py",
        "(staging / _STAMP).write_text(json.dumps(source, indent=2) + '\\n')",
    ): "json.dumps escapes non-ASCII",
    ("carla_install.py", "(target / _STAMP).read_text()"): "the stamp above",
    ("carla_install_paths.py", "lock.open('a')"): "a lock file, never read",
    ("carla_install_paths.py", "lock.open()"): "a lock file, never read",
    (
        "commonroad/map.py",
        "open(target.parent / f'.{target.name}.lock', 'a')",
    ): "a lock file, never read",
    (
        "crash_report.py",
        "open(directory / 'faulthandler.log', 'w')",
    ): "faulthandler writes ASCII to its descriptor",
    ("entity/ros2_entity.py", "transport.open()"): "a transport, not a file",
    (
        "environment.py",
        "dist.read_text('direct_url.json')",
    ): "importlib.metadata reads it as UTF-8 itself",
    ("prepare/host.py", "Path('/proc/meminfo').read_text()"): "ASCII",
    ("traffic/sumo/backend.py", "(out / 'clock.csv').open('w')"): "numbers",
    ("traffic/sumo/options.py", "path.write_text"): "ASCII vType declarations",
}


def _unpinned_text_calls(source: str) -> list[ast.Call]:
    """The ``open``/``read_text``/``write_text`` calls in *source* that open
    text (no ``b`` in a literal mode) and name no ``encoding``."""
    calls = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id in ("os", "tarfile"):
                continue  # descriptors and archives, not text
            name, mode_index = func.attr, 0
        elif isinstance(func, ast.Name):
            name, mode_index = func.id, 1
        else:
            continue
        if name not in ("open", "read_text", "write_text"):
            continue
        keywords = {keyword.arg for keyword in node.keywords}
        if "encoding" in keywords or None in keywords:
            continue
        mode = next(
            (k.value for k in node.keywords if k.arg == "mode"),
            node.args[mode_index]
            if name == "open" and len(node.args) > mode_index
            else None,
        )
        if isinstance(mode, ast.Constant) and "b" in str(mode.value):
            continue
        calls.append(node)
    return calls


def test_text_files_name_their_encoding() -> None:
    unpinned = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        if "_proto" in path.parts:
            continue
        module = path.relative_to(_PACKAGE).as_posix()
        for call in _unpinned_text_calls(path.read_text(encoding="utf-8")):
            code = ast.unparse(call)
            if not any(
                module == allowed and code.startswith(prefix)
                for allowed, prefix in _UNPINNED
            ):
                unpinned.append(f"{module}:{call.lineno}: {code}")
    assert not unpinned, (
        "Text read or written in the locale's encoding; pass "
        'encoding="utf-8" (or list it in _UNPINNED with why):\n' + "\n".join(unpinned)
    )


def test_the_scan_finds_an_unpinned_read_on_any_receiver() -> None:
    source = (
        "text = self._on_host(launch).read_text()\n"
        "ok = path.read_text(encoding='utf-8')\n"
        "data = path.open('rb')\n"
        "fd = os.open(path, os.O_RDONLY)\n"
    )
    assert [ast.unparse(c) for c in _unpinned_text_calls(source)] == [
        "self._on_host(launch).read_text()"
    ]
