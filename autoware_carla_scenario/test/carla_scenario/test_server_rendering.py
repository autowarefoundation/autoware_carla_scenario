"""``server.ray_tracing`` and ``server.quality_level``: what a CARLA the run
starts renders with.

A packaged CARLA ignores ``-ini:Engine:`` on its command line, so ray tracing
is turned off by writing ``r.RayTracing=0`` into CARLA's user ``Engine.ini``
before the launch; ``-quality-level=Low`` alone leaves it on.  An 8 GB GPU
runs out of memory reloading a map with it on."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

from autoware_carla_scenario import CarlaServerManager
from autoware_carla_scenario import server as server_module
from autoware_carla_scenario.server import (
    BACKEND_MINI_CARLA,
    RAY_TRACING_CVAR,
    carla_user_engine_ini,
    quality_level_args,
    set_system_setting,
    write_engine_settings,
)

_OFF = {RAY_TRACING_CVAR: "0"}


def _shipped(overrides: list[str]) -> Any:
    from .test_video_removed import _shipped as compose

    return compose(overrides)


# ---------------------------------------------------------------------------
# The user Engine.ini
# ---------------------------------------------------------------------------


def test_the_user_engine_ini_is_carlas_saved_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert carla_user_engine_ini() == (
        tmp_path / ".config/Epic/CarlaUnreal/Saved/Config/Linux/Engine.ini"
    )


def test_an_empty_file_gets_the_section() -> None:
    assert set_system_setting("", "r.RayTracing", "0") == (
        "[SystemSettings]\nr.RayTracing=0\n"
    )


def test_the_setting_is_replaced_and_the_rest_kept() -> None:
    text = (
        "[Core.Log]\n"
        "LogTemp=Verbose\n"
        "\n"
        "[SystemSettings]\n"
        "r.Streaming.PoolSize=1000\n"
        "R.RAYTRACING = 1\n"
        "r.RayTracing=1\n"
        "\n"
        "[Other]\n"
        "r.RayTracing=1\n"
    )
    assert set_system_setting(text, "r.RayTracing", "0") == (
        "[Core.Log]\n"
        "LogTemp=Verbose\n"
        "\n"
        "[SystemSettings]\n"
        "r.Streaming.PoolSize=1000\n"
        "r.RayTracing=0\n"
        "\n"
        "[Other]\n"
        "r.RayTracing=1\n"
    )


def test_a_missing_setting_goes_after_the_sections_last_line() -> None:
    text = "[SystemSettings]\nr.Streaming.PoolSize=1000\n\n[Other]\nkey=value"
    assert set_system_setting(text, "r.RayTracing", "0") == (
        "[SystemSettings]\nr.Streaming.PoolSize=1000\nr.RayTracing=0\n"
        "\n[Other]\nkey=value\n"
    )


def test_a_file_without_the_section_gets_it_appended() -> None:
    assert set_system_setting("[Core.Log]\nLogTemp=Verbose\n", "r.RayTracing", "0") == (
        "[Core.Log]\nLogTemp=Verbose\n\n[SystemSettings]\nr.RayTracing=0\n"
    )


def test_writing_the_setting_creates_and_updates_the_file(tmp_path: Path) -> None:
    ini = tmp_path / "Saved" / "Engine.ini"
    assert write_engine_settings(_OFF, ini) == ini
    assert ini.read_text() == "[SystemSettings]\nr.RayTracing=0\n"
    write_engine_settings({RAY_TRACING_CVAR: "1", "r.Streaming.PoolSize": "1000"}, ini)
    assert ini.read_text() == (
        "[SystemSettings]\nr.RayTracing=1\nr.Streaming.PoolSize=1000\n"
    )
    # No temporary file is left beside it.
    assert [p.name for p in ini.parent.iterdir()] == ["Engine.ini"]


# ---------------------------------------------------------------------------
# CarlaServerManager
# ---------------------------------------------------------------------------


class _Process:
    pid = 4242

    def poll(self) -> None:
        return None


def _launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, manager: CarlaServerManager
) -> List[bool]:
    """Start *manager* with a fake launch; return whether the user
    Engine.ini existed when the process was started."""
    monkeypatch.setenv("HOME", str(tmp_path))
    seen: List[bool] = []

    def popen(*_args: object, **_kwargs: object) -> _Process:
        seen.append(carla_user_engine_ini().is_file())
        return _Process()

    monkeypatch.setattr(server_module.subprocess, "Popen", popen)
    monkeypatch.setattr(CarlaServerManager, "_ping", lambda self: False)
    monkeypatch.setattr(CarlaServerManager, "_tcp_connects", lambda self: False)
    monkeypatch.setattr(
        CarlaServerManager, "_launcher_path", lambda self: tmp_path / "CarlaUnreal.sh"
    )
    monkeypatch.setattr(CarlaServerManager, "_wait_until_ready", lambda self: None)
    monkeypatch.setattr(CarlaServerManager, "_check_client_matches", lambda self: None)
    monkeypatch.setattr(server_module.atexit, "register", lambda _fn: None)
    manager.start()
    return seen


def test_ray_tracing_off_is_written_before_carla_is_launched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = CarlaServerManager(reuse_if_running=False, engine_settings=_OFF)
    assert _launch(monkeypatch, tmp_path, manager) == [True]
    assert carla_user_engine_ini().read_text() == ("[SystemSettings]\nr.RayTracing=0\n")


def test_no_ray_tracing_setting_leaves_the_file_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = CarlaServerManager(reuse_if_running=False)
    assert _launch(monkeypatch, tmp_path, manager) == [False]


def test_mini_carla_is_not_given_the_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manager = CarlaServerManager(
        reuse_if_running=False, engine_settings=_OFF, backend=BACKEND_MINI_CARLA
    )
    monkeypatch.setattr(
        CarlaServerManager, "_launch_command", lambda self, exe: [str(exe)]
    )
    _launch(monkeypatch, tmp_path, manager)
    assert not carla_user_engine_ini().exists()


def test_a_reused_server_is_not_given_the_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(CarlaServerManager, "_ping", lambda self: True)
    monkeypatch.setattr(CarlaServerManager, "_check_client_matches", lambda self: None)
    manager = CarlaServerManager(engine_settings=_OFF)
    manager.start()
    assert manager.reused
    assert not carla_user_engine_ini().exists()


# ---------------------------------------------------------------------------
# The quality level
# ---------------------------------------------------------------------------


def test_quality_level_args() -> None:
    assert quality_level_args("Low") == ["-quality-level=Low"]
    assert quality_level_args("Epic") == ["-quality-level=Epic"]
    with pytest.raises(ValueError, match="quality_level"):
        quality_level_args("low")


# ---------------------------------------------------------------------------
# The run's config
# ---------------------------------------------------------------------------


def test_the_shipped_config_leaves_both_to_carla() -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped([])
    run.check_run_config(cfg)
    assert run.server_engine_settings(cfg) == {}
    assert run.server_extra_args(cfg) == []


def test_the_settings_reach_the_server() -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped(
        [
            "server.ray_tracing=false",
            "server.quality_level=Low",
            "server.fog_density_scale=0.01",
        ]
    )
    run.check_run_config(cfg)
    assert run.server_engine_settings(cfg) == {"r.RayTracing": "0"}
    assert run.server_engine_settings(_shipped(["server.ray_tracing=true"])) == {
        "r.RayTracing": "1"
    }
    assert run.server_extra_args(cfg) == [
        "-ExecCmds=carla.Weather.FogDensityScale 0.01",
        "-quality-level=Low",
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ray_tracing", "0"),
        ("ray_tracing", "'false'"),
        ("quality_level", "low"),
        ("quality_level", "Medium"),
        ("quality_level", "1"),
    ],
)
def test_bad_settings_are_refused_before_anything_starts(key: str, value: str) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(ValueError, match=f"server.{key}"):
        run.check_run_config(_shipped([f"server.{key}={value}"]))
