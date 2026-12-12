"""Unit tests for the layer-splitting helper shipped with the packing action.

The helper decides which file ends up in which layer of the scenario image, and
the image is only worth pulling incrementally if it gets that exactly right: a
file dropped from every layer breaks the image, and a file duplicated into a
later one costs the download the split was meant to save.  The Dockerfile
reassembles the layers and imports from the result, but that check only runs
inside a build, so the rules themselves are pinned here.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".github"
    / "actions"
    / "pack-scenario-image"
    / "venv-layer.sh"
)

#: What the helper stamps exported files with when LAYER_MTIME is unset.
_EPOCH = 1577836800


def _run(
    *args: str | Path, epoch: int | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the helper, failing the test with its output if it errors.

    *epoch* goes through the environment because that is how it reaches the
    script in the image: as the `LAYER_MTIME` build argument.
    """
    env = dict(os.environ)
    if epoch is not None:
        env["LAYER_MTIME"] = str(epoch)
    return subprocess.run(
        ["sh", str(_SCRIPT), *(str(arg) for arg in args)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )


def _install(venv: Path, relative: str, content: str = "x") -> Path:
    """Write a file into the virtualenv the way an install step would."""
    path = venv / "lib" / "python3.10" / "site-packages" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _layer_files(layer: Path) -> set[str]:
    """Every file and symlink in a captured layer, relative to its root."""
    return {
        str(path.relative_to(layer))
        for path in layer.rglob("*")
        if path.is_file() or path.is_symlink()
    }


def _contents(root: Path) -> dict[str, bytes | str]:
    """What every file holds, and where every symlink points."""
    found: dict[str, bytes | str] = {}
    for path in root.rglob("*"):
        key = str(path.relative_to(root))
        if path.is_symlink():
            # Read as a link rather than followed: `bin/python` points at the
            # interpreter outside the tree, which is not this tree's content.
            found[key] = f"-> {os.readlink(path)}"
        elif path.is_file():
            found[key] = path.read_bytes()
    return found


@pytest.fixture
def venv(tmp_path: Path) -> Path:
    """A stand-in virtualenv with the one file `uv venv` would leave behind."""
    root = tmp_path / "venv"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "python").symlink_to("/usr/local/bin/python3")
    return root


def test_each_step_lands_in_its_own_layer(venv: Path, tmp_path: Path) -> None:
    """The whole point: a step's files, and only its files, are its layer."""
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py")
    _run("capture", venv, export, "carla")
    _install(venv, "numpy/__init__.py")
    _run("capture", venv, export, "deps")
    _install(venv, "autoware_carla_scenario/__init__.py")
    _run("capture", venv, export, "framework")

    site = "lib/python3.10/site-packages"
    assert _layer_files(export / "carla") == {"bin/python", f"{site}/carla/__init__.py"}
    assert _layer_files(export / "deps") == {f"{site}/numpy/__init__.py"}
    assert _layer_files(export / "framework") == {
        f"{site}/autoware_carla_scenario/__init__.py"
    }


def test_reassembling_the_layers_reproduces_the_virtualenv(
    venv: Path, tmp_path: Path
) -> None:
    """Nothing may be lost between the layers -- the runtime image is their sum."""
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py", "client")
    _run("capture", venv, export, "carla")
    _install(venv, "numpy/__init__.py", "dependency")
    _install(venv, "numpy/core.py", "dependency")
    _run("capture", venv, export, "deps")
    _install(venv, "my_scenario/__init__.py", "scenario")
    _run("capture", venv, export, "scenario")

    stacked = tmp_path / "stacked"
    _run("stack", export, stacked)

    assert _contents(stacked) == _contents(venv)


def test_a_rewritten_file_moves_to_the_later_layer(venv: Path, tmp_path: Path) -> None:
    """Otherwise the stack would keep the stale copy from the earlier layer.

    A path diff alone would never notice this file, since its path did not
    change -- only the `-newer` half of the delta sees it. Note that the export
    is hardlinked, so an in-place rewrite like the one below also reaches the
    earlier layer's copy; what has to hold is that the stack ends up with the
    new content, which is what is asserted here.
    """
    export = tmp_path / "export"

    _install(venv, "shared.pth", "before")
    _run("capture", venv, export, "carla")
    _install(venv, "shared.pth", "after")
    _run("capture", venv, export, "deps")

    site = "lib/python3.10/site-packages"
    assert (export / "deps" / site / "shared.pth").read_text() == "after"

    stacked = tmp_path / "stacked"
    _run("stack", export, stacked)
    assert (stacked / site / "shared.pth").read_text() == "after"


def test_a_new_file_with_an_old_timestamp_is_still_captured(
    venv: Path, tmp_path: Path
) -> None:
    """An installer may copy timestamps out of the wheel it unpacks."""
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py")
    _run("capture", venv, export, "carla")
    vintage = _install(venv, "vintage/__init__.py")
    os.utime(vintage, (100_000, 100_000))
    _run("capture", venv, export, "deps")

    site = "lib/python3.10/site-packages"
    assert _layer_files(export / "deps") == {f"{site}/vintage/__init__.py"}


def test_the_state_directory_is_not_part_of_any_layer(
    venv: Path, tmp_path: Path
) -> None:
    """It lives in the export root, which the runtime stage copies from."""
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py")
    _run("capture", venv, export, "carla")

    assert (export / ".state").is_dir()
    assert not any(".state" in path for path in _layer_files(export / "carla"))


def test_capture_stamps_every_exported_path(venv: Path, tmp_path: Path) -> None:
    """Equal content has to mean an equal layer, whenever it was installed.

    Stamped by `capture` rather than by a pass at the end: on the overlay
    filesystem of a build, touching a file an earlier layer wrote copies it up
    whole, so a late pass would rewrite the virtualenv to change nothing.
    """
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py")
    _run("capture", venv, export, "carla")

    layer = export / "carla"
    stamped = [layer, *layer.rglob("*")]
    assert len(stamped) > 3
    for path in stamped:
        assert path.lstat().st_mtime == _EPOCH, path


def test_normalize_restamps_what_a_later_pass_rewrote(
    venv: Path, tmp_path: Path
) -> None:
    """Slimming rewrites shared objects after capture, so they need stamping."""
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py")
    _run("capture", venv, export, "carla")
    stripped = export / "carla" / "lib" / "python3.10" / "site-packages" / "carla"
    (stripped / "__init__.py").write_text("stripped")

    _run("normalize", export)

    assert (stripped / "__init__.py").lstat().st_mtime == _EPOCH


def test_the_epoch_comes_from_the_environment(venv: Path, tmp_path: Path) -> None:
    """`LAYER_MTIME` is a build argument, so the value has to be settable."""
    export = tmp_path / "export"

    _install(venv, "carla/__init__.py")
    _run("capture", venv, export, "carla", epoch=1_000_000_000)

    site = export / "carla" / "lib" / "python3.10" / "site-packages"
    assert (site / "carla" / "__init__.py").lstat().st_mtime == 1_000_000_000


def test_relative_paths_ignore_an_exported_cdpath(tmp_path: Path) -> None:
    """cd searched CDPATH first, so `exp` named another `exp` (#3352)."""
    work = tmp_path / "work"
    (work / "venv" / "bin").mkdir(parents=True)
    _install(work / "venv", "mine.py")
    other = tmp_path / "other"
    (other / "venv" / "bin").mkdir(parents=True)
    _install(other / "venv", "theirs.py")
    (other / "exp").mkdir()

    subprocess.run(
        ["sh", str(_SCRIPT), "capture", "venv", "exp", "carla"],
        capture_output=True,
        text=True,
        check=True,
        cwd=work,
        env={**os.environ, "CDPATH": str(other)},
    )
    assert list((other / "exp").iterdir()) == []
    assert _layer_files(work / "exp" / "carla") == {
        "lib/python3.10/site-packages/mine.py"
    }


def test_a_step_that_removes_a_captured_file_fails(venv: Path, tmp_path: Path) -> None:
    """The layers only add files, so a removal would survive in the image (#3402).

    An install that swaps a package for another version deletes the old
    version's files; the earlier layer still carries them, and stacking would
    leave both versions mixed together.
    """
    export = tmp_path / "export"

    _install(venv, "pkg-1.0.dist-info/METADATA")
    _install(venv, "pkg/only_in_old.py")
    _run("capture", venv, export, "framework")
    site = venv / "lib" / "python3.10" / "site-packages"
    shutil.rmtree(site / "pkg-1.0.dist-info")
    (site / "pkg" / "only_in_old.py").unlink()
    _install(venv, "pkg-0.9.dist-info/METADATA")

    with pytest.raises(subprocess.CalledProcessError) as failed:
        _run("capture", venv, export, "scenario")

    message = failed.value.stderr
    assert "scenario: the step removed 2 path(s)" in message
    assert "lib/python3.10/site-packages/pkg/only_in_old.py" in message
    assert "lib/python3.10/site-packages/pkg-1.0.dist-info/METADATA" in message
    assert "can only add files" in message


def test_adding_and_replacing_files_still_captures(venv: Path, tmp_path: Path) -> None:
    """The removal check must leave an ordinary install step alone.

    uv replaces a file it rewrites (a new inode under the same name) rather
    than deleting it, and that has to stay a rewrite, not a removal -- also on
    a third capture, which compares against the second's listing.
    """
    export = tmp_path / "export"
    site = "lib/python3.10/site-packages"

    _install(venv, "shared.pth", "before")
    _run("capture", venv, export, "client")
    replacement = _install(venv, "shared.pth.tmp", "after")
    os.replace(replacement, replacement.with_name("shared.pth"))
    _install(venv, "numpy/__init__.py")
    _run("capture", venv, export, "deps")
    _install(venv, "my_scenario/__init__.py")
    _run("capture", venv, export, "scenario")

    assert _layer_files(export / "deps") == {
        f"{site}/shared.pth",
        f"{site}/numpy/__init__.py",
    }
    assert _layer_files(export / "scenario") == {f"{site}/my_scenario/__init__.py"}
    stacked = tmp_path / "stacked"
    _run("stack", export, stacked)
    assert _contents(stacked) == _contents(venv)


# --- the framework pin: the Dockerfile's own commands -------------------------

_DOCKERFILE = _SCRIPT.parent / "Dockerfile"

#: The framework's distribution name, as a pin names it.
_FRAMEWORK = "autoware-carla-scenario"


def _stage_runs(stage: str) -> list[str]:
    """The shell commands of one Dockerfile stage, in order.

    Continuation lines are joined and `RUN --mount=...` flags dropped, so each
    entry is what the stage hands `/bin/sh -c`.
    """
    instructions: list[str] = []
    pending = ""
    for line in _DOCKERFILE.read_text(encoding="utf-8").splitlines():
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
            in_stage = instruction.split()[-1] == stage
        elif in_stage and keyword == "RUN":
            command = instruction.split(maxsplit=1)[1].strip()
            while command.startswith("--"):
                command = command.split(maxsplit=1)[1]
            runs.append(command)
    assert runs, f"the Dockerfile has no {stage} stage"
    return runs


def _one_run(stage: str, marker: str) -> str:
    (run,) = (run for run in _stage_runs(stage) if marker in run)
    return run


def _pins_run() -> str:
    return _one_run("wheelhouse", "> /wheels/framework-pins.txt")


def _fake_wheel(
    directory: Path,
    name: str,
    version: str,
    modules: list[str],
    requires: tuple[str, ...] = (),
) -> Path:
    """A minimal pure-Python wheel that uv installs like a real one."""
    dist = f"{name.replace('-', '_')}-{version}"
    entries = {module: "" for module in modules}
    entries[f"{dist}.dist-info/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    )
    entries[f"{dist}.dist-info/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    record = []
    for path, text in entries.items():
        digest = hashlib.sha256(text.encode()).digest()
        encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        record.append(f"{path},sha256={encoded},{len(text.encode())}")
    record.append(f"{dist}.dist-info/RECORD,,")
    entries[f"{dist}.dist-info/RECORD"] = "\n".join(record) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    wheel = directory / f"{dist}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, text in entries.items():
            archive.writestr(path, text)
    return wheel


@pytest.mark.parametrize(
    ("wheel", "pin"),
    [
        ("autoware_carla_scenario-31.10.8-py3-none-any.whl", f"{_FRAMEWORK}==31.10.8"),
        ("Foo.Bar__baz-1.0+local.1-py3-none-any.whl", "foo-bar-baz==1.0+local.1"),
        ("pkg-2.0rc1-1build-py3-none-any.whl", "pkg==2.0rc1"),
    ],
)
def test_framework_wheels_become_exact_pins(
    tmp_path: Path, wheel: str, pin: str
) -> None:
    """The wheelhouse stage pins each framework wheel by its file name."""
    wheels = tmp_path / "wheels"
    (wheels / "framework").mkdir(parents=True)
    (wheels / "framework" / wheel).write_bytes(b"")
    (wheels / "requirements.txt").write_text("numpy==2.2.6\n")

    subprocess.run(
        ["sh", "-c", _pins_run().replace("/wheels/", f"{wheels}/")],
        check=True,
        capture_output=True,
        text=True,
    )

    assert (wheels / "framework-pins.txt").read_text() == f"{pin}\n"
    assert (wheels / "constraints.txt").read_text() == f"numpy==2.2.6\n{pin}\n"


def test_no_framework_wheel_fails_the_pins(tmp_path: Path) -> None:
    """An empty glob must not turn into a pin on `*`."""
    wheels = tmp_path / "wheels"
    (wheels / "framework").mkdir(parents=True)
    (wheels / "requirements.txt").write_text("")

    result = subprocess.run(
        ["sh", "-c", _pins_run().replace("/wheels/", f"{wheels}/")],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "no framework wheel" in result.stderr


def test_framework_and_scenario_layers_install_against_the_pins() -> None:
    """Layer 2 installs the lock alone; layers 3 and 4 are bound by the pins."""
    deps = _one_run("venv", "/export deps")
    assert "--requirement /wheels/requirements.txt" in deps
    for layer in ("framework", "scenario"):
        run = _one_run("venv", f"/export {layer}")
        assert "--constraint /wheels/constraints.txt" in run, layer
        assert "/wheels/requirements.txt" not in run, layer


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv runs the installs")
@pytest.mark.parametrize(
    "requirement",
    [f"{_FRAMEWORK}==31.10.7", f"{_FRAMEWORK}==31.10.8", f"{_FRAMEWORK}>=31"],
)
def test_a_scenario_pinning_another_framework_fails_the_build(
    tmp_path: Path, requirement: str
) -> None:
    """Layers 3 and 4, run as the Dockerfile runs them, against fake wheels (#3402).

    The ref builds 31.10.8, and the index offers 31.10.7. A scenario package
    that requires 31.10.7 used to have the framework swapped for the index's,
    with both versions' files left in the stacked layers; it must fail the
    install instead, and name the way out. One that agrees with the ref
    installs without touching the framework.
    """
    wheels = tmp_path / "wheels"
    _fake_wheel(
        wheels / "framework",
        _FRAMEWORK,
        "31.10.8",
        [
            "autoware_carla_scenario/__init__.py",
            "autoware_carla_scenario/only_in_new.py",
        ],
    )
    index = tmp_path / "index"
    _fake_wheel(
        index,
        _FRAMEWORK,
        "31.10.7",
        [
            "autoware_carla_scenario/__init__.py",
            "autoware_carla_scenario/only_in_old.py",
        ],
    )
    _fake_wheel(
        wheels / "scenario",
        "my-scenario",
        "0.1.0",
        ["my_scenario/__init__.py"],
        (requirement,),
    )
    (wheels / "requirements.txt").write_text("# the lock, workspace left out\n")
    # The index stands in for PyPI, which the image's installs can reach.
    config = tmp_path / "uv.toml"
    config.write_text(
        f'[[index]]\nname = "local"\nurl = "{index}"\nformat = "flat"\ndefault = true\n'
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("UV_")}
    env.update(
        UV_CONFIG_FILE=str(config),
        UV_OFFLINE="1",
        UV_PYTHON_DOWNLOADS="never",
        UV_LINK_MODE="copy",
        UV_CACHE_DIR=str(tmp_path / "cache"),
    )
    venv = tmp_path / "opt" / "venv"
    export = tmp_path / "export"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(venv)],
        check=True,
        capture_output=True,
        env=env,
    )

    def run(command: str) -> subprocess.CompletedProcess[str]:
        command = (
            command.replace("/usr/local/bin/venv-layer.sh", str(_SCRIPT))
            .replace("/opt/venv", str(venv))
            .replace(" /export ", f" {export} ")
            .replace("/wheels/", f"{wheels}/")
        )
        return subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, env=env
        )

    pins = run(_pins_run())
    assert pins.returncode == 0, pins.stderr
    framework = run(_one_run("venv", "/export framework"))
    assert framework.returncode == 0, framework.stderr
    scenario = run(_one_run("venv", "/export scenario"))

    site = next((venv / "lib").glob("python3*/site-packages"))
    assert sorted(path.name for path in site.glob("autoware_carla_scenario-*")) == [
        "autoware_carla_scenario-31.10.8.dist-info"
    ]
    if requirement.endswith("31.10.7"):
        assert scenario.returncode != 0
        assert f"{_FRAMEWORK}==31.10.8" in scenario.stderr
        assert "make its autoware-carla-scenario requirement match" in scenario.stderr
        assert not (site / "my_scenario").exists()
    else:
        assert scenario.returncode == 0, scenario.stderr
        assert (site / "my_scenario" / "__init__.py").is_file()
        assert not (site / "autoware_carla_scenario" / "only_in_old.py").exists()
