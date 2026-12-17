# SPDX-License-Identifier: Apache-2.0
"""The command line refuses out-of-range numbers before it warms anything up.

A bad ``--steps`` used to surface as an ``IndexError`` from the metrics, and
only after the policy had been built and warmed up; these tests pin the
argparse error that replaces it, and that valid values still reach the code
that uses them.
"""

from __future__ import annotations

from typing import Any

import pytest
from carla_driver_interface import server as driver_server

from stl_driver import cli, policy


class _FakePolicy:
    """Stands in for EgoPolicy: records construction and warm-up, plans nothing."""

    instances: list[_FakePolicy] = []

    def __init__(
        self, cruise_speed_mps: float | None = None, config: dict[str, Any] | None = None
    ) -> None:
        self.cruise_speed_mps = cruise_speed_mps
        self.config = config
        self.warmed_up = False
        self.name = "fake"
        self.rules: list[object] = []
        self.map_dir: str | None = None
        _FakePolicy.instances.append(self)

    def warm_up(self) -> None:
        self.warmed_up = True


@pytest.fixture
def fake_policy(monkeypatch: pytest.MonkeyPatch) -> type[_FakePolicy]:
    _FakePolicy.instances = []
    monkeypatch.setattr(policy, "EgoPolicy", _FakePolicy)
    return _FakePolicy


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_run_server(policy: object, **kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(driver_server, "run_server", fake_run_server)
    return calls


def _refused(
    capsys: pytest.CaptureFixture[str], argv: list[str], fake_policy: type[_FakePolicy]
) -> str:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)
    assert excinfo.value.code == 2
    assert fake_policy.instances == [], "the policy was built before the argument was checked"
    return capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "-120", "1.5", "ten", ""])
def test_demo_steps_must_be_positive_int(
    capsys: pytest.CaptureFixture[str], fake_policy: type[_FakePolicy], value: str
) -> None:
    err = _refused(capsys, ["demo", "--steps", value], fake_policy)
    assert "--steps" in err
    assert "positive integer" in err


@pytest.mark.parametrize("value", ["0", "-3", "2.0", "many"])
def test_serve_max_workers_must_be_positive_int(
    capsys: pytest.CaptureFixture[str],
    fake_policy: type[_FakePolicy],
    served: list[dict[str, Any]],
    value: str,
) -> None:
    err = _refused(capsys, ["serve", "--max-workers", value], fake_policy)
    assert "--max-workers" in err
    assert "positive integer" in err
    assert served == []


@pytest.mark.parametrize("value", ["0", "-1", "65536", "http"])
def test_serve_port_must_be_in_range(
    capsys: pytest.CaptureFixture[str],
    fake_policy: type[_FakePolicy],
    served: list[dict[str, Any]],
    value: str,
) -> None:
    err = _refused(capsys, ["serve", "--port", value], fake_policy)
    assert "--port" in err
    assert "port" in err
    assert served == []


@pytest.mark.parametrize("command", ["serve", "demo"])
@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "-inf", "fast"])
def test_cruise_speed_must_be_finite_and_positive(
    capsys: pytest.CaptureFixture[str],
    fake_policy: type[_FakePolicy],
    served: list[dict[str, Any]],
    command: str,
    value: str,
) -> None:
    err = _refused(capsys, [command, f"--cruise-speed={value}"], fake_policy)
    assert "--cruise-speed" in err
    assert served == []


def test_defaults_are_unchanged() -> None:
    parser = cli.build_parser()
    serve = parser.parse_args(["serve"])
    assert (serve.host, serve.port, serve.max_workers, serve.cruise_speed) == (
        "0.0.0.0",
        50051,
        8,
        None,
    )
    demo = parser.parse_args(["demo"])
    assert (demo.steps, demo.cruise_speed, demo.metrics_json) == (120, None, None)


def test_demo_accepts_valid_values() -> None:
    args = cli.build_parser().parse_args(["demo", "--steps", "1", "--cruise-speed", "4.5"])
    assert args.steps == 1
    assert args.cruise_speed == 4.5


def test_serve_passes_valid_values_through(
    fake_policy: type[_FakePolicy], served: list[dict[str, Any]]
) -> None:
    code = cli.main(
        [
            "serve",
            "--port",
            "65535",
            "--max-workers",
            "1",
            "--cruise-speed",
            "12",
            "--host",
            "127.0.0.1",
            "--map-dir",
            "/shared/maps",
        ]
    )
    assert code == 0
    assert served == [{"port": 65535, "host": "127.0.0.1", "max_workers": 1}]
    (built,) = fake_policy.instances
    assert built.warmed_up
    assert built.cruise_speed_mps == 12.0
    assert built.map_dir == "/shared/maps"


def test_serve_builds_the_policy_with_its_settings(
    tmp_path: Any, fake_policy: type[_FakePolicy], served: list[dict[str, Any]]
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text('{"config": {"limits": {"max_accel_mps2": 1.0}}}')
    assert cli.main(["serve", "--settings", str(settings), "--cruise-speed", "5"]) == 0
    (built,) = fake_policy.instances
    assert built.config == {"limits": {"max_accel_mps2": 1.0}}
    assert built.cruise_speed_mps == 5.0
    assert built.warmed_up


def test_serve_refuses_settings_that_are_not_an_object(
    tmp_path: Any, fake_policy: type[_FakePolicy], served: list[dict[str, Any]]
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text("[1, 2]")
    with pytest.raises(SystemExit, match="must hold a JSON object"):
        cli.main(["serve", "--settings", str(settings)])
    assert fake_policy.instances == []


def test_explain_prints_every_rule(capsys: pytest.CaptureFixture[str]) -> None:
    from stl_driver.config import STLDriverConfig
    from stl_driver.rules import build_passing_rules, build_rules, build_signalling_rules

    assert cli.main(["explain"]) == 0
    out = capsys.readouterr().out
    config = STLDriverConfig()
    for build in (build_rules, build_signalling_rules, build_passing_rules):
        for rule in build(config):
            assert rule.name in out
    assert "□(clearance > 0)" in out


@pytest.mark.slow
def test_demo_closes_the_loop(tmp_path: Any) -> None:
    import json

    metrics = tmp_path / "metrics.json"
    assert cli.main(["demo", "--steps", "60", "--metrics-json", str(metrics)]) == 0
    written = json.loads(metrics.read_text())
    assert written["steps"] == 60
    assert written["metrics"]["distance_travelled_m"] > 1.0
