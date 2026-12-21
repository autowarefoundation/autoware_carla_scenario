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

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from packaging.specifiers import SpecifierSet
from packaging.utils import (
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)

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


# -- pins.json: a pinned project is the pinned file (#3616) --------------------

_PURE = "foo-1.0-py3-none-any.whl"
_ABI3 = "foo-1.0-cp310-abi3-pyemscripten_2026_0_wasm32.whl"
_NEWER = "foo-1.1-py3-none-any.whl"


def _index(
    bundle: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    hashes: dict[str, str | None],
    content: dict[str, bytes] | None = None,
) -> None:
    """A fake Simple API listing *hashes*' files, serving *content*'s bytes."""
    files = [
        {
            "filename": fn,
            "url": f"https://files.invalid/{fn}",
            "hashes": {} if sha is None else {"sha256": sha},
        }
        for fn, sha in hashes.items()
    ]

    def get(url: str, accept: str | None = None) -> bytes:
        if url.startswith(bundle.PYPI_SIMPLE):
            return json.dumps({"files": files}).encode()
        name = url.rsplit("/", 1)[1]
        if content is None or name not in content:
            pytest.fail(f"unexpected download of {url}")
        return content[name]

    monkeypatch.setattr(bundle, "_get", get)


def _resolver(
    bundle: ModuleType, tmp_path: Path, pins: dict[str, dict[str, str]], update: bool
) -> Any:
    target = bundle.Target("3.14.2", "2026_0", "5.0.3")
    return bundle.Resolver(
        target, {}, {}, bundle.PyPI(target), pins, update, tmp_path / "work"
    )


def _pin(file: str, data: bytes) -> dict[str, dict[str, str]]:
    return {
        "foo": {
            "version": "1.0",
            "file": file,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    }


@pytest.fixture
def cache(bundle: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setattr(bundle, "CACHE", cache)
    return cache


def test_a_pin_selects_its_file_not_the_first_of_its_version(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The issue's reproduction: the pin names the second wheel of 1.0."""
    data = b"the abi3 wheel"
    _index(
        bundle,
        monkeypatch,
        {_PURE: "aa" * 32, _ABI3: hashlib.sha256(data).hexdigest()},
        {_ABI3: data},
    )
    r = _resolver(bundle, tmp_path, _pin(_ABI3, data), update=False)
    cand = r._pick("foo", SpecifierSet())
    assert cand.filename == _ABI3
    assert r.fetch(cand).read_bytes() == data


def test_a_pin_the_index_hashes_differently_is_refused(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _index(bundle, monkeypatch, {_PURE: "aa" * 32, _ABI3: "bb" * 32})
    r = _resolver(bundle, tmp_path, _pin(_ABI3, b"pinned"), update=False)
    with pytest.raises(SystemExit, match=rf"pins\.json pins foo 1\.0 as {_ABI3}"):
        r._pick("foo", SpecifierSet())


def test_a_pin_the_index_does_not_list_is_refused(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not replaced by another file of the pinned version."""
    _index(bundle, monkeypatch, {_PURE: "aa" * 32})
    r = _resolver(bundle, tmp_path, _pin(_ABI3, b"pinned"), update=False)
    with pytest.raises(SystemExit, match=r"pins foo 1\.0 as .*does not list"):
        r._pick("foo", SpecifierSet())


def test_a_pin_is_checked_against_its_own_sha256_without_an_index_hash(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _index(bundle, monkeypatch, {_ABI3: None}, {_ABI3: b"not the pinned bytes"})
    r = _resolver(bundle, tmp_path, _pin(_ABI3, b"pinned"), update=False)
    cand = r._pick("foo", SpecifierSet())
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        r.fetch(cand)
    assert not (cache / "pypi" / _ABI3).exists()


def test_a_pin_without_file_or_sha256_is_refused(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _index(bundle, monkeypatch, {_ABI3: "bb" * 32})
    r = _resolver(bundle, tmp_path, {"foo": {"version": "1.0"}}, update=False)
    with pytest.raises(SystemExit, match="lacks a version, file or SHA-256"):
        r._pick("foo", SpecifierSet())


def test_an_exact_require_other_than_the_pin_names_the_pin(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not "no wheel of foo==1.1": 1.1 exists, the pin holds 1.0."""
    data = b"pinned"
    _index(bundle, monkeypatch, {_PURE: hashlib.sha256(data).hexdigest(), _NEWER: None})
    r = _resolver(bundle, tmp_path, _pin(_PURE, data), update=False)
    with pytest.raises(
        SystemExit, match=r"pins\.json pins foo 1\.0, .*foo==1\.1.*--update"
    ):
        r._pick("foo", SpecifierSet("==1.1"))


def test_update_pins_the_chosen_file_and_its_sha256(
    bundle: ModuleType, tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--update ignores the pins; a file the index lists no hash of gets its
    own, so the rewritten pin is checked next time."""
    data = b"foo 1.1"
    _index(bundle, monkeypatch, {_PURE: "aa" * 32, _NEWER: None}, {_NEWER: data})
    r = _resolver(bundle, tmp_path, _pin(_PURE, b"old"), update=True)
    cand = r._pick("foo", SpecifierSet("==1.1"))
    r.fetch(cand)
    assert bundle._url_file(cand.url) == _NEWER
    assert cand.sha256 == hashlib.sha256(data).hexdigest()


def test_the_committed_pins_name_a_file_and_its_sha256(bundle: ModuleType) -> None:
    """Every pin carries what the check needs, the file of its version."""
    pins = json.loads((_SCRIPT.parent / "pins.json").read_text())
    assert pins
    for name, pin in pins.items():
        assert set(pin) == {"version", "file", "sha256"}, name
        assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), name
        file = pin["file"]
        if file.endswith(".whl"):
            project, version, _, _ = parse_wheel_filename(file)
        else:
            project, version = parse_sdist_filename(file)
        assert canonicalize_name(project) == name
        assert str(version) == pin["version"], name


# -- --remote: wheels named by the URL they are published at (#3675) -----------


def _candidate(bundle: ModuleType, source: str, **kwargs: Any) -> Any:
    from packaging.version import Version

    return bundle.Candidate(
        "foo", Version("1.0"), "foo-1.0-py3-none-any.whl", source, **kwargs
    )


@pytest.mark.parametrize(
    ("source", "kwargs", "expected"),
    [
        ("pyodide", {}, "cdn"),
        ("pypi", {"url": "https://files.invalid/foo-1.0-py3-none-any.whl"}, "pypi"),
        # A wheel built from an sdist, and a local one, are nowhere else.
        (
            "pypi",
            {"url": "https://files.invalid/foo-1.0.tar.gz", "sdist": True},
            None,
        ),
        ("local", {}, None),
    ],
)
def test_remote_url_names_where_a_wheel_is_published(
    bundle: ModuleType, source: str, kwargs: dict[str, Any], expected: str | None
) -> None:
    url = bundle._remote_url(_candidate(bundle, source, **kwargs))
    if expected == "cdn":
        assert url == bundle.PYODIDE_CDN + "foo-1.0-py3-none-any.whl"
        assert bundle.PYODIDE_VERSION in url
    elif expected == "pypi":
        assert url == kwargs["url"]
    else:
        assert url is None


def test_place_copies_only_what_a_remote_bundle_cannot_name(
    bundle: ModuleType, tmp_path: Path
) -> None:
    wheel = tmp_path / "foo-1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    out = tmp_path / "out"
    out.mkdir()
    pypi = _candidate(bundle, "pypi", url="https://files.invalid/" + wheel.name)
    assert bundle._place(pypi, wheel, out, remote=True) == pypi.url
    assert not (out / wheel.name).exists()
    local = _candidate(bundle, "local", path=wheel)
    assert bundle._place(local, wheel, out, remote=True) == wheel.name
    assert (out / wheel.name).read_bytes() == b"wheel"
    (out / wheel.name).unlink()
    # Without --remote every wheel is copied.
    assert bundle._place(pypi, wheel, out, remote=False) == wheel.name
    assert (out / wheel.name).exists()
