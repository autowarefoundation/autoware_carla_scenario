"""Files the framework reads and writes are UTF-8 whatever the locale (#3235).

Run under ``LC_ALL=C`` with UTF-8 mode off, Python's default text encoding is
ASCII: a file opened without ``encoding=`` cannot hold a road named 西新宿 or
an author named Jürgen.  Each check runs in such a child process, its
script ASCII (the command line is decoded with the locale too).
"""

from __future__ import annotations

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
else:
    raise SystemExit(f"unknown check {check}")
"""


@pytest.mark.parametrize("check", ["xodr", "net", "metadata", "sidecar", "keyframes"])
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
