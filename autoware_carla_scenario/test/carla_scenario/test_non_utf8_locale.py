"""Files the framework reads and writes are UTF-8 whatever the locale (#3235).

Run under ``LC_ALL=C`` with UTF-8 mode off, Python's default text encoding is
ASCII: a file opened without ``encoding=`` cannot hold a road named 西新宿 or
an author named Jürgen.  Each check runs in such a child process, its
script ASCII (the command line is decoded with the locale too).

The checks below name the readers one by one, so a read they do not name is
not run in the C locale.  Nor would ruff's PLW1514 (a preview rule, not
enabled here) have caught the rest: it only knows a call on what it can tell
is a ``Path``, not on ``self._on_host(launch)`` or a parameter.  That is how
the launch XML, ``devcontainer.json`` and Compose reads slipped past #3236
(#3365).  :func:`test_text_files_name_their_encoding` closes the gap: it
scans the package for every text-mode ``open``/``read_text``/``write_text``
call, whatever it is called on, and fails on one that names no encoding.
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

#: The text-mode calls that may leave the encoding out, as (module, start,
#: needle) -> why: a call matches when its unparsed text starts with *start*
#: and holds *needle*.  None reads or writes anything but ASCII, or opens no
#: text.  Every entry has to match a call (so a stale one is noticed).
_UNPINNED = {
    (
        "carla_install.py",
        "(staging / _STAMP).write_text(json.dumps(source, indent=2) + ",
        "",
    ): "json.dumps escapes non-ASCII",
    ("carla_install_paths.py", "lock.open('a')", ""): "a lock file, never read",
    ("carla_install_paths.py", "lock.open()", ""): "a lock file, never read",
    (
        "utils/cache_entry.py",
        "open(target.parent / f'.{target.name}.lock', 'a')",
        "",
    ): "a lock file, never read",
    (
        "crash_report.py",
        "open(directory / 'faulthandler.log', 'w')",
        "",
    ): "faulthandler writes ASCII to its descriptor",
    ("entity/ros2_entity.py", "transport.open()", ""): "a transport, not a file",
    ("prepare/host.py", "Path('/proc/meminfo').read_text()", ""): "ASCII",
    ("traffic/sumo/backend.py", "(out / 'clock.csv').open('w')", ""): "numbers",
    (
        "traffic/sumo/options.py",
        "path.write_text(f",
        '<vType id="{MOTORCYCLE_TYPE}" vClass="motorcycle"',
    ): "ASCII vType declarations",
    (
        "traffic/sumo/options.py",
        "path.write_text(f",
        '<vTypeDistribution id="{type_id}">',
    ): "ASCII vType declarations",
}

#: Modules whose ``open`` opens no text file (descriptors, archives,
#: compressed files, a browser, an image: Pillow's ``PIL.Image``).
_NOT_TEXT = {"os", "tarfile", "gzip", "bz2", "lzma", "zipfile", "webbrowser", "Image"}


def _unpinned_text_calls(source: str) -> list[ast.Call]:
    """The text-opening calls in *source* that name no encoding.

    Those are ``open``, ``read_text``, ``write_text`` and ``os.fdopen``
    calls with no ``b`` in a literal mode and no ``encoding``, by keyword or
    by position.  Syntactic only: what a receiver is, is not inferred.
    """
    calls = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        receiver = None  # a receiver that is not a plain name
        if isinstance(func, ast.Attribute):
            name = func.attr
            if isinstance(func.value, ast.Name):
                receiver = func.value.id
        elif isinstance(func, ast.Name):
            name, receiver = func.id, ""  # the builtin
        else:
            continue
        # Where the mode and the encoding are, by position.
        if name == "fdopen" and receiver == "os":
            mode_index, encoding_index = 1, 3
        elif receiver in _NOT_TEXT:
            continue
        elif name == "open" and receiver == "codecs":
            mode_index, encoding_index = 1, 2
        elif name == "open" and receiver in ("", "io", "Path"):
            mode_index, encoding_index = 1, 3  # open(file, mode, buffering, encoding)
        elif name == "open":
            mode_index, encoding_index = 0, 2  # path.open(mode, buffering, encoding)
        elif name == "read_text":
            mode_index, encoding_index = -1, 0
        elif name == "write_text":
            mode_index, encoding_index = -1, 1
        else:
            continue
        keywords = {keyword.arg for keyword in node.keywords}
        if "encoding" in keywords or None in keywords:
            continue
        if len(node.args) > encoding_index or any(
            isinstance(arg, ast.Starred) for arg in node.args
        ):
            continue
        mode = next((k.value for k in node.keywords if k.arg == "mode"), None)
        if mode is None and 0 <= mode_index < len(node.args):
            mode = node.args[mode_index]
        if isinstance(mode, ast.Constant) and "b" in str(mode.value):
            continue
        calls.append(node)
    return calls


def test_text_files_name_their_encoding() -> None:
    unpinned = []
    used = set()
    for path in sorted(_PACKAGE.rglob("*.py")):
        if "_proto" in path.parts:
            continue
        module = path.relative_to(_PACKAGE).as_posix()
        for call in _unpinned_text_calls(path.read_text(encoding="utf-8")):
            code = ast.unparse(call)
            matches = {
                key
                for key in _UNPINNED
                if key[0] == module and code.startswith(key[1]) and key[2] in code
            }
            if not matches:
                unpinned.append(f"{module}:{call.lineno}: {code}")
            used |= matches
    assert not unpinned, (
        "Text read or written in the locale's encoding; pass "
        'encoding="utf-8" (or list it in _UNPINNED with why):\n' + "\n".join(unpinned)
    )
    assert used == set(
        _UNPINNED
    ), f"_UNPINNED entries no call matches: {set(_UNPINNED) - used}"


def test_the_scan_finds_an_unpinned_read_on_any_receiver() -> None:
    source = (
        "a = self._on_host(launch).read_text()\n"
        "b = os.fdopen(fd, 'w')\n"
        "c = io.open(p, 'r')\n"
        "d = Path.open(p)\n"
        "e = codecs.open(p, 'r')\n"
        "f = path.write_text(text)\n"
        "ok = path.read_text(encoding='utf-8')\n"
        "ok = path.read_text('utf-8')\n"
        "ok = path.write_text(text, 'utf-8')\n"
        "ok = open(p, 'r', -1, 'utf-8')\n"
        "ok = codecs.open(p, 'r', 'utf-8')\n"
        "ok = path.open('r', -1, 'utf-8')\n"
        "ok = path.open('rb')\n"
        "ok = Path(p).open('wb', buffering=0)\n"
        "ok = io.open(p, 'rb')\n"
        "ok = Path.open(p, 'wb')\n"
        "ok = os.fdopen(fd, 'wb')\n"
        "ok = os.fdopen(fd, 'w', encoding='utf-8')\n"
        "ok = os.open(path, os.O_RDONLY)\n"
        "ok = gzip.open(p, 'rt')\n"
        "ok = zipfile.open(p)\n"
        "ok = lzma.open(p)\n"
        "ok = bz2.open(p)\n"
        "ok = webbrowser.open(url)\n"
    )
    assert [ast.unparse(c) for c in _unpinned_text_calls(source)] == [
        "self._on_host(launch).read_text()",
        "os.fdopen(fd, 'w')",
        "io.open(p, 'r')",
        "Path.open(p)",
        "codecs.open(p, 'r')",
        "path.write_text(text)",
    ]
