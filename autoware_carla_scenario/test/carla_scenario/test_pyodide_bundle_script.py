"""Unit tests for the output check of the preview's bundle script.

``web_editor/pyodide/bundle.py`` empties its output before it copies
Pyodide's core and packages out of ``--pyodide-dist``, so an output that is,
holds or lies inside one of its inputs deleted that input (#3589 for a
``--wheels`` directory, #3595 for the others).  These tests run the check,
and ``main`` up to it, against fake inputs: nothing is downloaded.

The framework's suite runs on Python 3.10 and imports the script, so
``bundle.py`` must stay importable on 3.10 even though its inline metadata
asks for ``requires-python = ">=3.12"`` (what ``uv run`` gives it).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "web_editor" / "pyodide" / "bundle.py"


@pytest.fixture(scope="module")
def bundle() -> ModuleType:
    """Import the script by path -- it ships with the web editor, not the package."""
    spec = importlib.util.spec_from_file_location("pyodide_bundle_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look their module up in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(
    bundle: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    """Fake inputs, with the cache and the home directory in *tmp_path*."""
    home = tmp_path / "home"
    cache = home / ".cache" / "acs-pyodide-bundle"
    cache.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(bundle, "CACHE", cache)
    work = tmp_path / "work"
    dist = work / "dist" / "pyodide"
    dist.mkdir(parents=True)
    (dist / "pyodide-lock.json").write_text("{}\n")
    (dist / "pyodide.asm.wasm").write_bytes(b"\0asm")
    wheels = work / "wheels"
    wheels.mkdir()
    (wheels / "a-1.0-py3-none-any.whl").write_bytes(b"")
    pins = work / "pins" / "pins.json"
    pins.parent.mkdir()
    pins.write_text("{}\n")
    return {"work": work, "dist": dist, "wheels": wheels, "pins": pins, "cache": cache}


def _check(bundle: ModuleType, inputs: dict[str, Path], out: Path) -> None:
    bundle._check_output(out, [inputs["wheels"]], inputs["dist"], inputs["pins"])


def test_main_refuses_an_output_holding_the_pyodide_dist(
    bundle: ModuleType, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The issue's reproduction: the dist survives, nothing else is reached."""
    monkeypatch.setattr(
        bundle, "_pyodide_dist", lambda given: pytest.fail("reached the dist")
    )
    out = inputs["dist"].parent
    with pytest.raises(SystemExit, match="holds the --pyodide-dist directory"):
        bundle.main(
            [
                "--wheels",
                str(inputs["wheels"]),
                "--pyodide-dist",
                str(inputs["dist"]),
                "--pins",
                str(inputs["pins"]),
                "-o",
                str(out),
            ]
        )
    assert sorted(p.name for p in inputs["dist"].iterdir()) == [
        "pyodide-lock.json",
        "pyodide.asm.wasm",
    ]


@pytest.mark.parametrize(
    ("out", "what"),
    [
        (lambda i: i["wheels"], "holds the --wheels directory"),
        (lambda i: i["work"], "holds the --wheels directory"),
        (lambda i: i["dist"], "holds the --pyodide-dist directory"),
        (lambda i: i["dist"].parent, "holds the --pyodide-dist directory"),
        (lambda i: i["dist"] / "out", "inside the --pyodide-dist directory"),
        (lambda i: i["pins"].parent, "holds the --pins file"),
        (lambda i: i["cache"], "holds the download cache"),
        (lambda i: i["cache"] / "pypi", "inside the download cache"),
        (lambda i: i["cache"].parent, "holds the download cache"),
        (lambda i: Path(__file__).resolve().parents[3], "holds the directory of"),
    ],
    ids=[
        "wheels",
        "wheels-ancestor",
        "dist",
        "dist-ancestor",
        "dist-inside",
        "pins-ancestor",
        "cache",
        "cache-inside",
        "cache-ancestor",
        "repository",
    ],
)
def test_check_output_refuses_an_output_overlapping_an_input(
    bundle: ModuleType, inputs: dict[str, Path], out, what: str
) -> None:
    with pytest.raises(SystemExit, match=what):
        _check(bundle, inputs, out(inputs))


def test_check_output_refuses_the_home_directory(
    bundle: ModuleType, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even with the cache elsewhere (``XDG_CACHE_HOME``)."""
    monkeypatch.setattr(bundle, "CACHE", inputs["work"] / "cache")
    with pytest.raises(SystemExit, match="holds the home directory"):
        _check(bundle, inputs, Path.home())


def test_check_output_refuses_a_symlink(
    bundle: ModuleType, inputs: dict[str, Path], tmp_path: Path
) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(SystemExit, match="is a symbolic link"):
        _check(bundle, inputs, link)
    assert target.is_dir()


def test_check_output_resolves_a_symlink_to_an_input(
    bundle: ModuleType, inputs: dict[str, Path], tmp_path: Path
) -> None:
    """An output reached through a linked parent is checked where it lies."""
    link = tmp_path / "link"
    link.symlink_to(inputs["dist"].parent, target_is_directory=True)
    with pytest.raises(SystemExit, match="holds the --pyodide-dist directory"):
        _check(bundle, inputs, link / "pyodide")


@pytest.mark.parametrize(
    "out",
    [
        lambda i: i["work"] / "out",
        lambda i: i["wheels"] / "out",
        lambda i: i["pins"].parent / "out",
        lambda i: Path.home() / "bundle",
        # The build-preview-bundle action's default output.
        lambda i: _SCRIPT.parent / "out",
    ],
    ids=["beside", "in-wheels", "beside-pins", "in-home", "action-default"],
)
def test_check_output_accepts_an_output_apart_from_the_inputs(
    bundle: ModuleType, inputs: dict[str, Path], out
) -> None:
    _check(bundle, inputs, out(inputs))


def test_check_output_refuses_an_output_that_is_not_a_directory(
    bundle: ModuleType, inputs: dict[str, Path]
) -> None:
    out = inputs["work"] / "bundle"
    out.write_text("not a directory\n")
    with pytest.raises(SystemExit, match="is not a directory"):
        _check(bundle, inputs, out)
    assert out.read_text() == "not a directory\n"


def test_check_output_follows_xdg_cache_home(
    bundle: ModuleType,
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache the check protects is the one the script uses."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(bundle, "CACHE", bundle._cache_dir())
    assert bundle.CACHE == tmp_path / "xdg" / "acs-pyodide-bundle"
    with pytest.raises(SystemExit, match="inside the download cache"):
        _check(bundle, inputs, bundle.CACHE / "pypi")
    with pytest.raises(SystemExit, match="holds the download cache"):
        _check(bundle, inputs, tmp_path / "xdg")
    # ~/.cache is no longer the cache.
    _check(bundle, inputs, inputs["cache"])


def test_main_accepts_an_output_apart_from_the_default_pins(
    bundle: ModuleType,
    inputs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without --pins, pins.json beside the script; the run reaches the dist."""

    class Reached(Exception):
        pass

    def reached(given: Path | None) -> Path:
        raise Reached

    monkeypatch.setattr(bundle, "_pyodide_dist", reached)
    out = tmp_path / "out"
    with pytest.raises(Reached):
        bundle.main(["--wheels", str(inputs["wheels"]), "-o", str(out)])
    assert not out.exists()
