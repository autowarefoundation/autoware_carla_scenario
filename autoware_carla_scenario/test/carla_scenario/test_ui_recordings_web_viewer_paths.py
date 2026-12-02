"""The web viewer's selection and the path rules of ``ui.web_viewer_paths``,
and that ``ui.recordings`` still offers (and routes through) every name moved
there (#1672)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from autoware_carla_scenario.ui import recordings, web_viewer_paths
from autoware_carla_scenario.ui.web_viewer_paths import (
    WebViewer,
    cdn_url,
    configured_viewer,
    local_package,
    recording_path,
    web_viewer_cache_dir,
)

_MOVED = (
    "DEFAULT_WEB_VIEWER_VERSION",
    "LOCAL_ROUTE",
    "_WEB_VIEWER_FILES",
    "_ENV_WEB_VIEWER",
    "_ENV_CACHE",
    "_TRAJECTORY",
    "WebViewer",
    "_cache_root",
    "_complete",
    "recording_path",
)


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("VIEWER_CACHE_DIR", "VIEWER_RERUN_WEB_VIEWER", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    # No converter: the version is DEFAULT_WEB_VIEWER_VERSION.
    monkeypatch.setitem(sys.modules, "autoware_carla_scenario_rerun", None)


def _package(directory: Path, version: str = "0.38.1", omit: str = "") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("index.js", "re_viewer.js", "re_viewer_bg.wasm"):
        if name != omit:
            (directory / name).write_text("x", encoding="utf-8")
    if omit != "package.json":
        (directory / "package.json").write_text(
            json.dumps({"version": version}), encoding="utf-8"
        )
    return directory


@pytest.mark.parametrize("name", _MOVED)
def test_recordings_still_offers_every_moved_name(name: str) -> None:
    assert getattr(recordings, name) is getattr(web_viewer_paths, name)


def test_the_cdn_url_is_unpkgs() -> None:
    assert cdn_url("0.38.1") == "https://unpkg.com/@rerun-io/web-viewer@0.38.1"


def test_a_recording_is_named_after_its_log() -> None:
    assert recording_path(Path("/x/Case-3.trajectory.jsonl")) == Path("/x/Case-3.rrd")
    assert recording_path(Path("/x/odd.jsonl")) == Path("/x/odd.rrd")


# ── The cache directory ────────────────────────────────────────────────────


def test_the_cache_is_viewer_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIEWER_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert web_viewer_paths._cache_root() == tmp_path / "c"
    assert (
        web_viewer_cache_dir("0.38.1") == tmp_path / "c" / "rerun-web-viewer" / "0.38.1"
    )


@pytest.mark.parametrize("cache_setting", [None, ""])
def test_without_viewer_cache_dir_it_is_under_xdg_cache_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_setting: str | None
) -> None:
    if cache_setting is not None:
        monkeypatch.setenv("VIEWER_CACHE_DIR", cache_setting)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert web_viewer_paths._cache_root() == (
        tmp_path / "xdg" / "autoware_carla_scenario" / "viewer"
    )


@pytest.mark.parametrize("xdg_setting", [None, ""])
def test_without_either_it_is_under_the_home_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xdg_setting: str | None
) -> None:
    if xdg_setting is not None:
        monkeypatch.setenv("XDG_CACHE_HOME", xdg_setting)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert web_viewer_paths._cache_root() == (
        tmp_path / ".cache" / "autoware_carla_scenario" / "viewer"
    )


def test_a_given_root_is_used_instead_of_the_cache(tmp_path: Path) -> None:
    assert (
        web_viewer_cache_dir("1.0.0", tmp_path)
        == tmp_path / "rerun-web-viewer" / "1.0.0"
    )


def test_a_patch_of_recordings_cache_root_reaches_the_web_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recordings, "_cache_root", lambda: tmp_path / "patched")
    version = recordings.DEFAULT_WEB_VIEWER_VERSION
    cached = tmp_path / "patched" / "rerun-web-viewer" / version
    assert recordings.web_viewer_cache_dir(version) == cached
    _package(cached, version)
    viewer = recordings.web_viewer()
    assert (viewer.source, viewer.directory) == ("local", cached)


# ── Which web viewer ───────────────────────────────────────────────────────


@pytest.mark.parametrize("setting", ["none", "off", "false", "0", "NONE", "Off"])
def test_a_setting_can_embed_no_viewer(setting: str) -> None:
    assert configured_viewer(setting, "0.38.1") == WebViewer("0.38.1", None, "none")


@pytest.mark.parametrize(
    ("setting", "base_url"),
    [
        ("https://mirror.example/wv/", "https://mirror.example/wv"),
        ("http://mirror.example/wv", "http://mirror.example/wv"),
        ("/no/such/directory/", "/no/such/directory"),
    ],
)
def test_a_url_setting_is_a_mirror(setting: str, base_url: str) -> None:
    assert configured_viewer(setting, "0.38.1") == WebViewer("0.38.1", base_url, "url")


def test_an_absolute_directory_is_no_url(tmp_path: Path) -> None:
    assert configured_viewer(str(tmp_path), "0.38.1") is None


@pytest.mark.parametrize("setting", ["", "relative/dir", "~/viewer"])
def test_other_settings_name_no_viewer_by_themselves(setting: str) -> None:
    assert configured_viewer(setting, "0.38.1") is None


def test_the_named_directory_comes_before_the_cache(tmp_path: Path) -> None:
    named = _package(tmp_path / "named")
    cache = _package(tmp_path / "cache")
    assert local_package(str(named), cache) == named


def test_a_package_directory_inside_is_looked_in(tmp_path: Path) -> None:
    inner = _package(tmp_path / "unpacked" / "package")
    assert local_package(str(tmp_path / "unpacked"), tmp_path / "cache") == inner


def test_an_incomplete_named_directory_falls_back_to_the_cache(tmp_path: Path) -> None:
    _package(tmp_path / "named", omit="re_viewer_bg.wasm")
    cache = _package(tmp_path / "cache" / "package")
    assert local_package(str(tmp_path / "named"), tmp_path / "cache") == cache


def test_without_a_setting_only_the_cache_is_looked_in(tmp_path: Path) -> None:
    cache = _package(tmp_path / "cache")
    assert local_package("", cache) == cache


@pytest.mark.parametrize(
    "omit", ["index.js", "re_viewer.js", "re_viewer_bg.wasm", "package.json"]
)
def test_without_every_file_there_is_no_local_package(
    tmp_path: Path, omit: str
) -> None:
    cache = _package(tmp_path / "cache", omit=omit)
    assert local_package("", cache) is None
    assert local_package("", tmp_path / "missing") is None


# ── A setting that is not a complete viewer (#2721) ─────────────────────────


def test_an_incomplete_directory_names_the_missing_files(tmp_path: Path) -> None:
    named = tmp_path / "named"
    named.mkdir()
    (named / "index.js").write_text("x", encoding="utf-8")
    assert web_viewer_paths.missing_files(named) == [
        "re_viewer.js",
        "re_viewer_bg.wasm",
        "package.json",
    ]
    problem = web_viewer_paths.setting_problem(str(named))
    assert problem is not None
    assert "re_viewer.js, re_viewer_bg.wasm, package.json" in problem
    assert "index.js," not in problem


def test_an_incomplete_package_directory_inside_is_named(tmp_path: Path) -> None:
    inner = _package(tmp_path / "unpacked" / "package", omit="re_viewer.js")
    problem = web_viewer_paths.setting_problem(str(tmp_path / "unpacked"))
    assert problem is not None
    assert f"{inner} lacks re_viewer.js;" in problem


@pytest.mark.parametrize("relative", [False, True])
def test_a_missing_directory_is_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    setting = "typo" if relative else "~/typo-viewer"
    monkeypatch.setenv("HOME", str(tmp_path))
    problem = web_viewer_paths.setting_problem(setting)
    assert problem is not None
    assert "names no directory" in problem
    assert "falls back" in problem


def test_a_missing_absolute_path_is_used_as_a_url(tmp_path: Path) -> None:
    problem = web_viewer_paths.setting_problem(str(tmp_path / "typo"))
    assert problem is not None
    assert f"asks for {tmp_path / 'typo'}/index.js" in problem
    assert "if this is not a mirror path on this host" in problem
    assert web_viewer_paths.is_mirror_path(str(tmp_path / "typo"))


def test_only_an_absolute_path_naming_no_directory_is_a_mirror_path(
    tmp_path: Path,
) -> None:
    assert web_viewer_paths.is_mirror_path("/static/rerun-wv")
    assert not web_viewer_paths.is_mirror_path(str(tmp_path))
    assert not web_viewer_paths.is_mirror_path("typo")
    assert not web_viewer_paths.is_mirror_path("~/typo-viewer")
    assert not web_viewer_paths.is_mirror_path("https://mirror.example/wv")


@pytest.mark.parametrize(
    "setting", ["", "none", "Off", "https://mirror.example/wv", "http://m/wv"]
)
def test_settings_naming_no_path_are_no_problem(setting: str) -> None:
    assert web_viewer_paths.setting_problem(setting) is None


def test_a_complete_directory_is_no_problem(tmp_path: Path) -> None:
    assert web_viewer_paths.setting_problem(str(_package(tmp_path / "v"))) is None


def test_the_viewer_warns_once_per_setting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(recordings, "_warned_settings", set())
    monkeypatch.setenv("VIEWER_CACHE_DIR", str(tmp_path / "cache"))
    named = tmp_path / "named"
    named.mkdir()
    (named / "index.js").write_text("x", encoding="utf-8")
    monkeypatch.setenv("VIEWER_RERUN_WEB_VIEWER", str(named))
    with caplog.at_level("WARNING", logger=recordings.logger.name):
        for _ in range(3):
            assert recordings.web_viewer().source == "cdn"
    warnings = [r.getMessage() for r in caplog.records if "lacks" in r.getMessage()]
    assert len(warnings) == 1
    assert "re_viewer.js, re_viewer_bg.wasm, package.json" in warnings[0]
    assert all(r.levelname == "WARNING" for r in caplog.records)
    caplog.clear()
    monkeypatch.setenv("VIEWER_RERUN_WEB_VIEWER", "~/typo-viewer")
    monkeypatch.setenv("HOME", str(tmp_path))
    with caplog.at_level("INFO", logger=recordings.logger.name):
        assert recordings.web_viewer().source == "cdn"
    noted = [r for r in caplog.records if "names no directory" in r.getMessage()]
    assert [r.levelname for r in noted] == ["WARNING"]
    caplog.clear()
    # An absolute path naming no directory may be a mirror on this host:
    # noted at INFO, once.
    monkeypatch.setenv("VIEWER_RERUN_WEB_VIEWER", str(tmp_path / "typo"))
    with caplog.at_level("INFO", logger=recordings.logger.name):
        assert recordings.web_viewer().source == "url"
        assert recordings.web_viewer().source == "url"
    noted = [r for r in caplog.records if "used as a URL" in r.getMessage()]
    assert [r.levelname for r in noted] == ["INFO"]


def test_the_app_serves_exactly_the_files_a_copy_must_hold() -> None:
    from autoware_carla_scenario.ui import app as app_module

    served = app_module._WEB_VIEWER_FILES
    assert set(served) == set(web_viewer_paths._WEB_VIEWER_FILES) | {"re_viewer"}
    assert {file for file, _ in served.values()} == set(
        web_viewer_paths._WEB_VIEWER_FILES
    )
    assert served["re_viewer"] == ("re_viewer.js", "text/javascript")
    assert served["re_viewer_bg.wasm"] == ("re_viewer_bg.wasm", "application/wasm")
    assert served["package.json"] == ("package.json", "application/json")
    assert served["index.js"] == ("index.js", "text/javascript")
