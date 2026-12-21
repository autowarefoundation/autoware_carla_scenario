"""A ``uv`` started on another project does not act on the caller's
environment (#3351).

``run_uv`` (every step of a package export) and the CommonRoad worker's
``uv run --project`` start uv with the caller's environment minus
:data:`~autoware_carla_scenario.uv_env.UV_PROJECT_ENV_VARS`: with
``UV_PROJECT_ENVIRONMENT`` naming the caller's environment, an export's
``uv sync --locked`` synced that environment to the package's lock and
uninstalled everything else in it.

The worker's environment also leaves out the caller's ``UV_PYTHON``
(:data:`~autoware_carla_scenario.uv_env.UV_PYTHON_REQUEST_VARS`), which an
export keeps: ``commonroad_metrics`` is on Python 3.10 and 3.11 only, and
``uv run --project`` refused it when the framework asked for 3.12 (#3920).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.authoring import uv_tool
from autoware_carla_scenario.commonroad import worker as cr_worker
from autoware_carla_scenario.commonroad import worker_start
from autoware_carla_scenario.uv_env import (
    UV_PROJECT_ENV_VARS,
    UV_PYTHON_REQUEST_VARS,
    uv_child_environment,
)

#: Variables the user relies on for every project, which a child keeps.
_KEPT = {
    "UV_INDEX_URL": "https://index.invalid/simple",
    "UV_EXTRA_INDEX_URL": "https://extra.invalid/simple",
    "UV_CACHE_DIR": "/cache/uv",
    "UV_OFFLINE": "1",
    "UV_PYTHON": "3.10",
    "UV_PYTHON_DOWNLOADS": "never",
    "UV_SYSTEM_CERTS": "1",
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


def _assert_scrubbed_for_the_worker(environment: dict[str, str]) -> None:
    """As :func:`_assert_scrubbed`, but without the caller's Python request,
    which the worker's own project does not take (#3920)."""
    assert not UV_PROJECT_ENV_VARS & environment.keys()
    assert not UV_PYTHON_REQUEST_VARS & environment.keys()
    for name, value in _KEPT.items():
        if name not in UV_PYTHON_REQUEST_VARS:
            assert environment[name] == value


def test_the_dropped_variables_are_the_ones_that_redirect_uv() -> None:
    for name in (
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "UV_PROJECT",
        "UV_NO_PROJECT",
        "UV_FROZEN",
        "UV_LOCKED",
        "UV_NO_SYNC",
        "UV_NO_DEV",
        "UV_NO_DEFAULT_GROUPS",
        "UV_NO_GROUP",
        "UV_ENV_FILE",
    ):
        assert name in UV_PROJECT_ENV_VARS
    # Not a uv variable (uv 0.11 has no environment variable for --active).
    assert "UV_ACTIVE" not in UV_PROJECT_ENV_VARS
    assert not UV_PROJECT_ENV_VARS & _KEPT.keys()


def test_the_python_request_is_only_uv_python() -> None:
    # The interpreter's version, which a project's requires-python may
    # refuse; not how uv finds or fetches one, which picks no version.
    assert UV_PYTHON_REQUEST_VARS == {"UV_PYTHON"}
    assert not UV_PYTHON_REQUEST_VARS & UV_PROJECT_ENV_VARS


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
    _assert_scrubbed_for_the_worker(worker_start.worker_environment())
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
    _assert_scrubbed_for_the_worker(call["env"])


def test_the_commonroad_worker_starts_without_the_callers_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3920: the setup-env action's ``UV_PYTHON=3.12`` reached the
    checkout's ``uv run --project commonroad_metrics``, which uv refused
    (``>=3.10,<3.12``).  The worker's environment has no ``UV_PYTHON``; the
    rest of the user's Python settings stay, and an export keeps it."""
    monkeypatch.setenv("UV_PYTHON", "3.12")
    monkeypatch.setenv("UV_PYTHON_PREFERENCE", "only-system")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    environment = worker_start.worker_environment()
    assert "UV_PYTHON" not in environment
    assert environment["UV_PYTHON_PREFERENCE"] == "only-system"
    assert environment["UV_PYTHON_DOWNLOADS"] == "never"
    assert uv_child_environment()["UV_PYTHON"] == "3.12"
    # Nor is this process's environment changed.
    assert os.environ["UV_PYTHON"] == "3.12"


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_the_worker_project_runs_on_its_own_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The issue's reproduction, with real uv and offline: a stand-in for
    ``commonroad_metrics`` that takes only this interpreter's minor version,
    and a caller's ``UV_PYTHON`` naming another, as the framework's 3.12 does
    for the worker's ``>=3.10,<3.12``.  ``uv run --project`` in the worker's
    environment runs it on a Python its project takes."""
    for name in [n for n in os.environ if n.startswith("UV_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("UV_NO_CONFIG", "1")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    # This interpreter's base first on the PATH, for uv to find (uv passes
    # over one in a virtual environment there).
    base = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    monkeypatch.setenv("PATH", os.pathsep.join([str(base.parent), os.environ["PATH"]]))
    major, minor = sys.version_info[:2]
    project = tmp_path / "worker"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "worker"\nversion = "0.1"\n'
        f'requires-python = "=={major}.{minor}.*"\ndependencies = []\n\n'
        "[tool.uv]\npackage = false\n"
    )
    # The caller's request: another minor version's interpreter on the
    # machine, which uv finds and the project's requires-python refuses (the
    # issue's failure); with none, a version uv cannot find at all.
    found = [
        path
        for path in (
            shutil.which(f"python{major}.{other_minor}")
            for other_minor in range(10, 20)
            if other_minor != minor
        )
        if path is not None
    ]
    if found:
        monkeypatch.setenv("UV_PYTHON", found[0])
        expected_failure = "incompatible with the project's Python requirement"
    else:
        monkeypatch.setenv("UV_PYTHON", f"{major}.{minor + 1}")
        expected_failure = "No interpreter found"
    command = [
        "uv",
        "run",
        "--quiet",
        "--project",
        str(project),
        "python",
        "-c",
        "import sys; print('%d.%d' % sys.version_info[:2])",
    ]
    refused = subprocess.run(  # noqa: S603
        command,
        env=uv_child_environment(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert refused.returncode != 0, refused.stdout
    assert expected_failure in refused.stderr, refused.stderr
    ran = subprocess.run(  # noqa: S603
        command,
        env=worker_start.worker_environment(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == f"{major}.{minor}", ran.stdout


#: A wheel uv installs offline: the exported package's dev group's stand-in
#: for pytest.
_DEV_WHEEL = "devmark-1.0-py3-none-any.whl"


def _write_dev_wheel(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr("devmark/__init__.py", "")
        wheel.writestr(
            "devmark-1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: devmark\nVersion: 1.0\n",
        )
        wheel.writestr(
            "devmark-1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
            "Tag: py3-none-any\n",
        )
        wheel.writestr("devmark-1.0.dist-info/RECORD", "")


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
    ``uv sync --locked`` on a package, which syncs its own ``.venv``; and
    the package's ``uv run --locked`` gets its dev group, and none of the
    caller's ``.env``, whatever groups the caller left out."""
    # Hermetic: no uv setting of the machine's (UV_PYTHON, a config file,
    # an index, ...) reaches uv, only these.
    for name in [n for n in os.environ if n.startswith("UV_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("UV_NO_CONFIG", "1")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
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
    _write_dev_wheel(tmp_path / _DEV_WHEEL)
    (package / "pyproject.toml").write_text(
        '[project]\nname = "pkg"\nversion = "0.1"\nrequires-python = ">=3.10"\n'
        'dependencies = []\n\n[dependency-groups]\ndev = ["devmark"]\n\n'
        "[tool.uv]\npackage = false\n\n[tool.uv.sources]\n"
        f'devmark = {{ path = "{(tmp_path / _DEV_WHEEL).as_posix()}" }}\n'
    )
    caller_dotenv = tmp_path / "caller.env"
    caller_dotenv.write_text("CALLER_DOTENV=leaked\n")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(editor))
    monkeypatch.setenv("VIRTUAL_ENV", str(editor))
    monkeypatch.setenv("UV_NO_DEV", "1")
    monkeypatch.setenv("UV_NO_DEFAULT_GROUPS", "1")
    monkeypatch.setenv("UV_NO_GROUP", "dev")
    monkeypatch.setenv("UV_ENV_FILE", str(caller_dotenv))

    locked = uv_tool.run_uv(package, "lock", timeout=120)
    assert locked.returncode == 0, locked.stderr
    synced = uv_tool.run_uv(package, "sync", "--locked", timeout=120)
    assert synced.returncode == 0, synced.stderr

    assert marker.is_dir(), synced.stderr
    assert (package / ".venv").is_dir(), synced.stderr

    ran = uv_tool.run_uv(
        package,
        "run",
        "--locked",
        "python",
        "-c",
        "import os, devmark; print(os.environ.get('CALLER_DOTENV'))",
        timeout=120,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "None", ran.stdout
    assert marker.is_dir(), ran.stderr
