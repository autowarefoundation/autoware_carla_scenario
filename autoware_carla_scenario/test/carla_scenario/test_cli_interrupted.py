"""Ctrl-C in a console script prints one line and exits 130, not a
KeyboardInterrupt traceback (#2333, #2778)."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


@pytest.mark.parametrize(
    ("module", "prog"),
    [
        ("autoware_carla_scenario.examples.expand", "scenario-expand"),
        ("autoware_carla_scenario.odd.cli", "scenario-odd"),
        ("autoware_carla_scenario.gate.evaluate", "scenario-gate"),
        ("autoware_carla_scenario.coverage.report", "scenario-coverage"),
        ("autoware_carla_scenario.agent.cli", "scenario-agent"),
        ("autoware_carla_scenario.scaffold.generator", "scenario-new"),
        ("autoware_carla_scenario.flyte.cli", "scenario-flyte"),
        ("autoware_carla_scenario.slurm.cli", "scenario-slurm"),
    ],
)
def test_ctrl_c_prints_one_line_and_exits_130(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: str,
    prog: str,
) -> None:
    cli = importlib.import_module(module)

    def interrupted(*_: Any, **__: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_main", interrupted)
    assert cli.main([]) == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"{prog}: interrupted\n"
