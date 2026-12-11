"""A ``uv`` started on another project does not act on the caller's
environment (#3351).

``run_uv`` (every step of a package export) and the CommonRoad worker's
``uv run --project`` start uv with the caller's environment minus
:data:`~autoware_carla_scenario.uv_env.UV_PROJECT_ENV_VARS`: with
``UV_PROJECT_ENVIRONMENT`` naming the caller's environment, an export's
``uv sync --locked`` synced that environment to the package's lock and
uninstalled everything else in it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.authoring import uv_tool
from autoware_carla_scenario.commonroad import worker as cr_worker
from autoware_carla_scenario.commonroad import worker_start
from autoware_carla_scenario.uv_env import UV_PROJECT_ENV_VARS, uv_child_environment

#: Variables the user relies on for every project, which a child keeps.
_KEPT = {
    "UV_INDEX_URL": "https://index.invalid/simple",
    "UV_EXTRA_INDEX_URL": "https://extra.invalid/simple",
    "UV_CACHE_DIR": "/cache/uv",
    "UV_OFFLINE": "1",
    "UV_PYTHON": "3.10",
    "UV_PYTHON_DOWNLOADS": "never",
    "UV_NATIVE_TLS": "1",
    "HTTPS_PROXY": "http://proxy.invalid:3128",
    "PATH": "/usr/bin",
}


def _set_all(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in UV_PROJECT_ENV_VARS:
        monkeypatch.setenv(name, "/the/caller")
    for name, value in _KEPT.items():
        monkeypatch.setenv(name, value)


def _assert_scrubbed(environment: dict[str, str]) -> None:
    assert not UV_PROJECT_ENV_VARS & environment.keys()
    for name, value in _KEPT.items():
        assert environment[name] == value


def test_the_dropped_variables_are_the_ones_that_redirect_uv() -> None:
    for name in (
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "UV_PROJECT",
        "UV_ACTIVE",
        "UV_NO_PROJECT",
        "UV_FROZEN",
        "UV_LOCKED",
        "UV_NO_SYNC",
    ):
        assert name in UV_PROJECT_ENV_VARS
    assert not UV_PROJECT_ENV_VARS & _KEPT.keys()


def test_uv_child_environment_drops_them_and_keeps_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_all(monkeypatch)
    _assert_scrubbed(uv_child_environment())
    given = {"UV_PROJECT_ENVIRONMENT": "/x", "UV_INDEX_URL": "https://i.invalid"}
    assert uv_child_environment(given) == {"UV_INDEX_URL": "https://i.invalid"}


def test_run_uv_starts_uv_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_all(monkeypatch)
    calls: list[dict[str, Any]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        calls.append(kwargs)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(uv_tool, "uv_executable", lambda: "/usr/bin/uv")
    monkeypatch.setattr(uv_tool.subprocess, "run", fake_run)
    uv_tool.run_uv(tmp_path, "sync", "--locked", timeout=5, env={"EXTRA": "1"})
    (call,) = calls
    _assert_scrubbed(call["env"])
    assert call["env"]["EXTRA"] == "1"


def test_the_commonroad_worker_starts_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_all(monkeypatch)
    _assert_scrubbed(worker_start.worker_environment())
    calls: list[dict[str, Any]] = []

    def fake_popen(command: list[str], **kwargs: Any) -> Any:
        calls.append(kwargs)
        raise OSError("not started")

    monkeypatch.setattr(cr_worker.subprocess, "Popen", fake_popen)
    with pytest.raises(cr_worker.CommonRoadWorkerError, match="not started"):
        cr_worker.CommonRoadWorker(
            ["uv", "run", "--project", str(tmp_path), "commonroad-metrics-worker"],
            tmp_path / "map.xml",
        )
    (call,) = calls
    _assert_scrubbed(call["env"])


def _site_packages(venv: Path) -> Path:
    (found,) = venv.glob("lib/python3*/site-packages")
    return found


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_an_export_sync_leaves_the_callers_environment_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The issue's reproduction, with real uv and offline: a caller's
    environment holding a marker distribution, named by
    ``UV_PROJECT_ENVIRONMENT``, keeps it through ``uv lock`` and
    ``uv sync --locked`` on a package, which syncs its own ``.venv``."""
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("UV_NO_CACHE", raising=False)
    editor = tmp_path / "editor"
    created = uv_tool.run_uv(
        tmp_path, "venv", str(editor), "--python", sys.executable, timeout=120
    )
    assert created.returncode == 0, created.stderr
    site_packages = _site_packages(editor)
    marker = site_packages / "editor_marker-1.0.dist-info"
    marker.mkdir()
    (marker / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: editor-marker\nVersion: 1.0\n"
    )
    (marker / "INSTALLER").write_text("uv\n")
    (marker / "RECORD").write_text(
        "".join(
            f"editor_marker-1.0.dist-info/{name},,\n"
            for name in ("METADATA", "INSTALLER", "RECORD")
        )
    )
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text(
        '[project]\nname = "pkg"\nversion = "0.1"\nrequires-python = ">=3.10"\n'
        "dependencies = []\n\n[tool.uv]\npackage = false\n"
    )
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(editor))
    monkeypatch.setenv("VIRTUAL_ENV", str(editor))

    locked = uv_tool.run_uv(package, "lock", timeout=120)
    assert locked.returncode == 0, locked.stderr
    synced = uv_tool.run_uv(package, "sync", "--locked", timeout=120)
    assert synced.returncode == 0, synced.stderr

    assert marker.is_dir(), synced.stderr
    assert (package / ".venv").is_dir(), synced.stderr
