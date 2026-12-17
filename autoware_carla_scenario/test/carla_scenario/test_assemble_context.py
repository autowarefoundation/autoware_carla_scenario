"""Tests for the build-context assembler shipped with the packing action.

`assemble-context.sh` decides which files reach the Docker build, and a file it
leaves out is not loud: the image either fails to build in CI (a license file
the build backend looks for) or builds without part of the package (a config
group that happens to share a name with a build directory). Both are pinned
here against a package scaffolded the way users create them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from autoware_carla_scenario.scaffold.generator import main as scenario_new

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = (
    _REPO_ROOT / ".github" / "actions" / "pack-scenario-image" / "assemble-context.sh"
)
_FRAMEWORK = "autoware_carla_scenario"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("tar") is None,
    reason="the assembler needs bash and tar",
)


def _has_tomllib_python() -> bool:
    """Whether the assembler can read TOML, as its own lookup decides."""
    for name in ("python3", "python3.14", "python3.13", "python3.12", "python3.11"):
        interpreter = shutil.which(name)
        if interpreter is not None and (
            subprocess.run(
                [interpreter, "-c", "import tomllib"], capture_output=True
            ).returncode
            == 0
        ):
            return True
    return False


@pytest.fixture(scope="module")
def context(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A context assembled from a package whose scenario is named `dist`.

    The package also carries a top-level `dist/`, which is build output and
    must stay out of the context.
    """
    generated = tmp_path_factory.mktemp("generated")
    assert scenario_new(["dist_pkg", "-s", "dist", "-o", str(generated)]) == 0
    package = generated / "dist_pkg"
    assert (package / "src" / "dist_pkg" / "conf" / "scenario" / "dist").is_dir()
    (package / "dist").mkdir()
    (package / "dist" / "dist_pkg-0.1.0-py3-none-any.whl").write_bytes(b"stale")
    # Named on tar's command line now, so pin that the excludes still apply.
    for ignored in (".git", ".venv"):
        (package / ignored).mkdir()
        (package / ignored / "marker").write_text("")
    (package / ".gitignore").write_text("dist/\n")

    out = tmp_path_factory.mktemp("context")
    subprocess.run(
        ["bash", str(_SCRIPT), "--scenario", str(package), "--out", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    return out


def test_nested_dist_directory_is_kept(context: Path) -> None:
    group = context / "scenario" / "src" / "dist_pkg" / "conf" / "scenario" / "dist"
    assert (group / "default.yaml").is_file()


def test_top_level_dist_directory_is_dropped(context: Path) -> None:
    assert not (context / "scenario" / "dist").exists()


def test_top_level_vcs_and_venv_are_dropped_but_dotfiles_kept(context: Path) -> None:
    assert not (context / "scenario" / ".git").exists()
    assert not (context / "scenario" / ".venv").exists()
    assert (context / "scenario" / ".gitignore").is_file()


def test_member_carries_the_files_its_manifest_names(context: Path) -> None:
    member = context / "framework" / _FRAMEWORK
    assert (member / "README.md").is_file()
    assert (member / "LICENSE").read_bytes() == (
        _REPO_ROOT / _FRAMEWORK / "LICENSE"
    ).read_bytes()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv builds the context")
def test_framework_wheel_builds_with_its_license(context: Path, tmp_path: Path) -> None:
    """The Dockerfile's wheelhouse step, run against the assembled context."""
    wheels = tmp_path / "wheels"
    result = subprocess.run(
        [
            "uv",
            "build",
            "--wheel",
            "--all-packages",
            "--out-dir",
            str(wheels),
            "framework",
        ],
        cwd=context,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    (wheel,) = wheels.glob(f"{_FRAMEWORK}-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    assert any(name.endswith(".dist-info/licenses/LICENSE") for name in names), names


def test_members_built_by_maturin_stay_out(context: Path) -> None:
    """stl_driver is built from Rust; the wheelhouse stage has no toolchain."""
    assert (_REPO_ROOT / "stl_driver" / "pyproject.toml").is_file()
    assert not (context / "framework" / "stl_driver").exists()
    assert (context / "framework" / _FRAMEWORK / "pyproject.toml").is_file()


def _wheelhouse_runs() -> list[str]:
    """The shell commands of the Dockerfile's wheelhouse stage, in order.

    Continuation lines are joined and `RUN --mount=...` flags dropped, so each
    entry is what the stage hands `/bin/sh -c`.
    """
    text = (_SCRIPT.parent / "Dockerfile").read_text(encoding="utf-8")
    instructions: list[str] = []
    pending = ""
    for line in text.splitlines():
        if not pending and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        instructions.append(pending + line)
        pending = ""
    runs: list[str] = []
    in_stage = False
    for instruction in instructions:
        keyword = instruction.split(maxsplit=1)[0].upper()
        if keyword == "FROM":
            in_stage = instruction.split()[-1] == "wheelhouse"
        elif in_stage and keyword == "RUN":
            command = instruction.split(maxsplit=1)[1].strip()
            while command.startswith("--"):
                command = command.split(maxsplit=1)[1]
            runs.append(" ".join(command.split()))
    assert runs, "the Dockerfile has no wheelhouse stage"
    return runs


def test_every_wheelhouse_build_names_the_image_interpreter() -> None:
    """`uv build` must not pick its interpreter from a .python-version (#3140).

    The stage has one Python and downloads off, so a pin to any other version
    fails the build; `--python` is what overrides the pin.
    """
    builds = [
        part.strip()
        for run in _wheelhouse_runs()
        for part in run.split("&&")
        if part.strip().startswith("uv build")
    ]
    assert len(builds) == 2, builds
    for build in builds:
        assert '--python "$(command -v python3)"' in build, build


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv builds the context")
@pytest.mark.parametrize("pin", ["3.10.99", "3.99"])
def test_scenario_wheel_builds_whatever_python_the_package_pins(
    context: Path, tmp_path: Path, pin: str
) -> None:
    """The Dockerfile's scenario build step, run against a pinned package.

    A package exported from the Scenario Editor pins the exporting patch
    release in its .python-version, which the image need not have (#3140).
    """
    (scenario_run,) = (run for run in _wheelhouse_runs() if "/wheels/scenario" in run)
    work = tmp_path / "context"
    shutil.copytree(context / "scenario", work / "scenario")
    (work / "scenario" / ".python-version").write_text(f"{pin}\n")
    wheels = tmp_path / "wheels"
    # The image's one interpreter is whatever `python3` is; make it this one.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"UV_PYTHON", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}
    }
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        UV_PYTHON_DOWNLOADS="never",
        UV_LINK_MODE="copy",
    )

    result = subprocess.run(
        ["sh", "-c", scenario_run.replace("/wheels/", f"{wheels}/")],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert [path.name for path in wheels.glob("scenario/*.whl")] == [
        "dist_pkg-0.1.0-py3-none-any.whl"
    ]


@pytest.mark.skipif(
    not _has_tomllib_python(), reason="without tomllib the assembler guesses"
)
@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ('license-files = ["LICENSE*"]', "matches no file"),
        ('license-files = ["../LICENSE"]', "points outside the member"),
        ('readme = "README.md"', "does not exist"),
        ('license = { file = "COPYING" }', "does not exist"),
    ],
)
def test_missing_or_outside_member_file_fails_loudly(
    tmp_path: Path, declaration: str, message: str
) -> None:
    """A file the backend will look for must not be skipped quietly.

    Skipping it would only move the failure into the image build.
    """
    framework = tmp_path / "framework"
    (framework / "member" / "src" / "member").mkdir(parents=True)
    (framework / "member" / "src" / "member" / "__init__.py").write_text("")
    (framework / "LICENSE").write_text("license\n")
    (framework / "uv.lock").write_text("")
    (framework / "pyproject.toml").write_text(
        '[tool.uv.workspace]\nmembers = ["member"]\n'
    )
    (framework / "member" / "pyproject.toml").write_text(
        f'[project]\nname = "member"\n{declaration}\n'
    )
    package = tmp_path / "package"
    package.mkdir()
    (package / "pyproject.toml").write_text('[project]\nname = "package"\n')

    result = subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--scenario",
            str(package),
            "--framework",
            str(framework),
            "--out",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert message in result.stderr


def _minimal_framework(root: Path) -> Path:
    """A one-member uv workspace the assembler accepts, at *root*."""
    (root / "member" / "src" / "member").mkdir(parents=True)
    (root / "member" / "src" / "member" / "__init__.py").write_text("")
    (root / "member" / "pyproject.toml").write_text('[project]\nname = "member"\n')
    (root / "uv.lock").write_text("")
    (root / "pyproject.toml").write_text('[tool.uv.workspace]\nmembers = ["member"]\n')
    return root


def _tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("framework_at", "scenario_at", "out_at"),
    [
        # docs/docker.md's "Building by hand" with the framework checked out
        # as <X>/framework and the context assembled in <X> (#2784).
        ("x/framework", "elsewhere/pkg", "x"),
        # <out>/framework holds the framework rather than being it.
        ("x/framework/repo", "elsewhere/pkg", "x"),
        # <out>/scenario is, or holds, the framework.
        ("x/scenario", "elsewhere/pkg", "x"),
        ("x/scenario/repo", "elsewhere/pkg", "x"),
        # <out>/framework holds the scenario package, the framework elsewhere.
        ("fw", "x/framework/pkg", "x"),
    ],
)
def test_an_out_that_would_remove_an_input_is_refused(
    tmp_path: Path, framework_at: str, scenario_at: str, out_at: str
) -> None:
    """`rm -rf <out>/framework <out>/scenario` must never reach an input."""
    framework = _minimal_framework(tmp_path / framework_at)
    package = tmp_path / scenario_at
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    before = {"framework": _tree(framework), "scenario": _tree(package)}

    result = subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--scenario",
            str(package),
            "--framework",
            str(framework),
            "--out",
            str(tmp_path / out_at),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    # A scenario package under <out> trips the older --out/--scenario check.
    assert "would replace" in result.stderr or "must not contain" in result.stderr
    assert {"framework": _tree(framework), "scenario": _tree(package)} == before


def test_an_out_reached_through_a_symlink_is_refused(tmp_path: Path) -> None:
    """The check compares the directories, not two spellings of their paths."""
    framework = _minimal_framework(tmp_path / "x" / "framework")
    (tmp_path / "link").symlink_to(tmp_path / "x")
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text('[project]\nname = "pkg"\n')

    result = subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--scenario",
            str(package),
            "--framework",
            str(framework),
            "--out",
            str(tmp_path / "link"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert (framework / "pyproject.toml").is_file()


def test_an_out_beside_the_inputs_still_works(tmp_path: Path) -> None:
    """Only the two replaced subdirectories matter; siblings are fine."""
    framework = _minimal_framework(tmp_path / "x" / "fw")
    package = tmp_path / "x" / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    (tmp_path / "x" / "keep.txt").write_text("kept")

    subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--scenario",
            str(package),
            "--framework",
            str(framework),
            "--out",
            str(tmp_path / "x" / "ctx"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "x" / "ctx" / "framework" / "uv.lock").is_file()
    assert (tmp_path / "x" / "ctx" / "scenario" / "pyproject.toml").is_file()
    assert (tmp_path / "x" / "keep.txt").read_text() == "kept"
    assert (framework / "pyproject.toml").is_file()


def test_relative_paths_ignore_an_exported_cdpath(tmp_path: Path) -> None:
    """cd searched CDPATH first, so `--out ctx` named another `ctx` (#3352)."""
    framework = _minimal_framework(tmp_path / "fw")
    work = tmp_path / "work"
    (work / "pkg").mkdir(parents=True)
    (work / "pkg" / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    other = tmp_path / "other"
    (other / "ctx" / "scenario").mkdir(parents=True)
    (other / "ctx" / "scenario" / "KEEP").write_text("kept")
    (other / "pkg").mkdir()
    (other / "pkg" / "pyproject.toml").write_text('[project]\nname = "wrong"\n')

    subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--scenario",
            "pkg",
            "--framework",
            str(framework),
            "--out",
            "ctx",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=work,
        env={**os.environ, "CDPATH": str(other)},
    )
    assert (other / "ctx" / "scenario" / "KEEP").read_text() == "kept"
    packed = work / "ctx" / "scenario" / "pyproject.toml"
    assert packed.read_text() == '[project]\nname = "pkg"\n'


def _shim_bin(root: Path, log: Path) -> Path:
    """`rm`, `cp`, `tar` and `mkdir` that only log, so a run cannot touch `/`.

    `mkdir -p` of a spelling of `/` -- the assembler creating its --out -- is
    a no-op, so the shim lets that one through; every other call is logged
    and fails.
    """
    bin_dir = root / "bin"
    bin_dir.mkdir()
    for name in ("rm", "cp", "tar", "mkdir"):
        allowed = (
            'if [ "$1" = -p ] && [ $# -eq 2 ] && '
            '[ "$(cd "$2" 2>/dev/null && pwd -P)" = / ]; then exit 0; fi\n'
            if name == "mkdir"
            else ""
        )
        shim = bin_dir / name
        shim.write_text(f'#!/bin/sh\n{allowed}echo "{name} $*" >> "{log}"\nexit 99\n')
        shim.chmod(0o755)
    return bin_dir


@pytest.mark.parametrize("out", ["/", "//", "/.", "/tmp/.."])
def test_the_filesystem_root_is_refused_as_out(tmp_path: Path, out: str) -> None:
    """`/` holds every input, and `//framework` matched none of the checks.

    Run with shims in place of the commands that write, so even a regression
    here only logs what it would have done to `/`.
    """
    framework = _minimal_framework(tmp_path / "framework")
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text('[project]\nname = "pkg"\n')
    log = tmp_path / "calls.log"
    bin_dir = _shim_bin(tmp_path, log)

    result = subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--scenario",
            str(package),
            "--framework",
            str(framework),
            "--out",
            out,
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
    )
    assert result.returncode == 1, result.stderr
    assert "filesystem root" in result.stderr
    assert not log.exists(), log.read_text()
