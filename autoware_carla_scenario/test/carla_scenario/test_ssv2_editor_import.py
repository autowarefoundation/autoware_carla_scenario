"""The Scenario Editor's ssv2 import (:mod:`autoware_carla_scenario.ssv2.editor`):
scenarios converted in one call, on a map kept between calls (#4529).

A kept map must change nothing: each scenario converts to the same documents
and diagnostics, byte for byte, as on a map read for it alone.
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

import autoware_carla_scenario.sweeper.map_loader as map_loader
from autoware_carla_scenario.coordinate.map_cache import LOADED_MAPS_ENV
from autoware_carla_scenario.coordinate.projection import PROJECTOR_INFO_FILENAME
from autoware_carla_scenario.ssv2 import LoadedMap, MapFiles, convert_text
from autoware_carla_scenario.ssv2.editor import (
    EditorMaps,
    ImportJob,
    ImportResult,
    import_scenarios,
    map_digest,
    results_json,
)

_TEST = Path(__file__).resolve().parents[1]
_REPO = _TEST.parents[1]
_DATA = _REPO / "data"
FIXTURES = _TEST / "data" / "ssv2" / "fixtures"
PARITY = _TEST / "data" / "ssv2" / "parity" / "scenarios"

OSM = _DATA / "nishishinjuku.osm"
XODR = _DATA / "nishishinjuku_carla.xodr"
KEY = "builtin:nishishinjuku"
BLOCK = {"group": "nishishinjuku"}

#: Scenarios that read the map every way the converter does (lane, world and
#: relative positions, lane changes, speed limits, signals, routes), some
#: expanded into several documents, some with errors said.
_SCENARIOS = {
    **{f"parity_{p.name}": p for p in sorted(PARITY.glob("*.yaml"))},
    **{
        p.name: p
        for p in (
            FIXTURES / "all-in-one.yaml",
            FIXTURES / "cut_in.xosc",
            FIXTURES / "cut_in.distribution.xosc",
            FIXTURES / "lane_change.xosc",
            FIXTURES / "lane_change.distribution.xosc",
            FIXTURES / "pedestrian_crossing.yaml",
            FIXTURES / "sample.yaml",
            FIXTURES / "RoutingAction.FollowTrajectoryAction-straight.yaml",
        )
    },
}
_OTHERS = {
    "cut_in.distribution.xosc": ("cut_in.xosc",),
    "lane_change.distribution.xosc": ("lane_change.xosc",),
}
JOBS = [ImportJob(name, _OTHERS.get(name, ())) for name in _SCENARIOS]


@pytest.fixture
def files(tmp_path: Path) -> Path:
    directory = tmp_path / "files"
    directory.mkdir()
    for name, source in _SCENARIOS.items():
        shutil.copyfile(source, directory / name)
    return directory


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The Lanelet2 maps read from now on, by file."""
    read: list[Path] = []
    load = map_loader.load_lanelet2_map

    def counted(lanelet2_path: Any, *args: Any, **kwargs: Any) -> Any:
        read.append(Path(lanelet2_path))
        return load(lanelet2_path, *args, **kwargs)

    monkeypatch.setattr(map_loader, "load_lanelet2_map", counted)
    return read


@pytest.fixture
def own_map(tmp_path: Path) -> tuple[Path, Path]:
    """A copy of the map, to change."""
    directory = tmp_path / "map"
    directory.mkdir()
    osm, xodr = directory / "map.osm", directory / "map.xodr"
    shutil.copyfile(OSM, osm)
    shutil.copyfile(XODR, xodr)
    return osm, xodr


def _by_scenario(answer: str) -> dict[str, str]:
    """Each scenario's part of :func:`results_json`, as the text it is."""
    return {r["scenario"]: json.dumps(r) for r in json.loads(answer)}


def _batch(files: Path, jobs: list[ImportJob], maps: EditorMaps) -> dict[str, str]:
    results = import_scenarios(
        files, jobs, lanelet2=OSM, xodr=XODR, map_block=BLOCK, map_key=KEY, maps=maps
    )
    return _by_scenario(results_json(results, BLOCK))


# ---------------------------------------------------------------- parity


def test_a_kept_map_converts_every_scenario_as_a_map_of_its_own_does(
    files: Path, loads: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fresh: each scenario on a map read for it alone, as the converter
    # reads one with no map given (the process keeping none).
    monkeypatch.setenv(LOADED_MAPS_ENV, "0")
    fresh: dict[str, str] = {}
    for job in JOBS:
        conversions = convert_text(
            (files / job.scenario).read_text(encoding="utf-8"),
            job.scenario,
            referenced={n: (files / n).read_text(encoding="utf-8") for n in job.others},
            map_files=MapFiles(
                group="nishishinjuku",
                lanelet2=str(OSM),
                xodr=str(XODR),
                write_paths=False,
            ),
            catalog_files=[str(files / n) for n in job.others],
        )
        fresh.update(
            _by_scenario(results_json([ImportResult(job.scenario, conversions)], BLOCK))
        )
    assert 1 < len(loads) <= len(JOBS)  # each that reads the map, its own
    assert all("error" not in json.loads(r) for r in fresh.values())
    assert sum(len(json.loads(r)["conversions"]) for r in fresh.values()) > len(JOBS)

    # Kept: one batch, then the same again on the map it kept, then in the
    # other order (what one conversion leaves on the map would show there).
    loads.clear()
    maps = EditorMaps()
    first = _batch(files, JOBS, maps)
    assert len(loads) == 1
    again = _batch(files, JOBS, maps)
    backwards = _batch(files, JOBS[::-1], maps)
    assert len(loads) == 1
    assert first == fresh
    assert again == fresh
    assert backwards == fresh


def test_one_scenario_at_a_time_on_the_kept_map_is_the_batch(
    files: Path, loads: list[Path]
) -> None:
    maps = EditorMaps()
    batch = _batch(files, JOBS, maps)
    one_by_one: dict[str, str] = {}
    for job in JOBS:
        one_by_one.update(_batch(files, [job], maps))
    assert one_by_one == batch
    assert len(loads) == 1


# ---------------------------------------------------------------- the cache


def test_the_map_is_kept_by_its_key_and_content(
    own_map: tuple[Path, Path], loads: list[Path]
) -> None:
    osm, xodr = own_map
    maps = EditorMaps()
    held = maps.get("user:a", osm, xodr)
    held.lanelet_map()
    assert maps.get("user:a", osm, xodr) is held
    # The worker writes the files anew for each import: the same content is
    # the same map.
    shutil.copyfile(OSM, osm)
    assert maps.get("user:a", osm, xodr) is held
    assert maps.held == ("user:a", map_digest(osm, xodr))
    assert len(loads) == 1


def test_a_changed_file_under_the_same_key_is_read_anew(
    own_map: tuple[Path, Path], loads: list[Path]
) -> None:
    osm, xodr = own_map
    maps = EditorMaps()
    held = maps.get("user:a", osm, xodr)
    held.lanelet_map()
    with osm.open("a", encoding="utf-8") as f:
        f.write("\n")
    changed = maps.get("user:a", osm, xodr)
    assert changed is not held
    changed.lanelet_map()
    assert len(loads) == 2


@pytest.mark.parametrize("change", ["xodr", "projector"])
def test_the_xodr_and_the_projector_file_are_part_of_the_content(
    own_map: tuple[Path, Path], change: str
) -> None:
    osm, xodr = own_map
    before = map_digest(osm, xodr)
    if change == "xodr":
        with xodr.open("a", encoding="utf-8") as f:
            f.write("\n")
    else:
        (osm.parent / PROJECTOR_INFO_FILENAME).write_text("projector_type: MGRS\n")
    assert map_digest(osm, xodr) != before
    assert map_digest(osm, None) != map_digest(osm, xodr)


def test_another_key_is_another_map_and_only_the_last_is_kept(
    own_map: tuple[Path, Path], loads: list[Path]
) -> None:
    osm, xodr = own_map
    maps = EditorMaps()
    a = maps.get("user:a", osm, xodr)
    a.lanelet_map()
    b = maps.get("user:b", osm, xodr)
    assert b is not a
    b.lanelet_map()
    assert maps.held is not None and maps.held[0] == "user:b"
    # a was let go: asking for it again reads it again.
    again = maps.get("user:a", osm, xodr)
    assert again is not a
    again.lanelet_map()
    assert len(loads) == 3
    maps.clear()
    assert maps.held is None


def test_a_map_no_conversion_read_is_not_kept_for_the_next(
    own_map: tuple[Path, Path], loads: list[Path], tmp_path: Path
) -> None:
    """It would read files the worker has since removed: the next import's
    are read instead."""
    osm, xodr = own_map
    maps = EditorMaps()
    unread = maps.get("user:a", osm, xodr)
    moved = tmp_path / "moved"
    shutil.copytree(osm.parent, moved)
    shutil.rmtree(osm.parent)
    now = maps.get("user:a", moved / osm.name, moved / xodr.name)
    assert now is not unread
    now.lanelet_map()
    assert loads == [moved / osm.name]


def test_a_failed_load_is_not_kept() -> None:
    attempts: list[int] = []

    def load() -> Any:
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("no map")
        return "map"

    loaded = LoadedMap(load)
    with pytest.raises(ValueError, match="no map"):
        loaded.lanelet_map()
    assert not loaded.loaded
    assert loaded.lanelet_map() == "map"
    assert loaded.lanelet_map() == "map"
    assert len(attempts) == 2


def test_a_kept_failure_is_raised_again_without_a_load() -> None:
    attempts: list[int] = []

    def load() -> Any:
        attempts.append(1)
        raise ValueError("no map")

    loaded = LoadedMap(load, keep_failure=True)
    for _ in range(3):
        with pytest.raises(ValueError, match="no map"):
            loaded.lanelet_map()
    assert len(attempts) == 1
    assert not loaded.loaded


# ---------------------------------------------------------------- the batch


def test_a_batch_of_n_gives_n_results_each_scenario_s_error_its_own(
    files: Path, loads: list[Path]
) -> None:
    (files / "broken.yaml").write_text("OpenSCENARIO: [unclosed\n")
    jobs = [
        ImportJob("parity_stop_behind.yaml"),
        ImportJob("broken.yaml"),
        ImportJob("missing.xosc"),
        ImportJob("../parity_cut_in.yaml"),
        ImportJob("cut_in.distribution.xosc", ("cut_in.xosc",)),
    ]
    results = import_scenarios(
        files, jobs, lanelet2=OSM, xodr=XODR, map_block=BLOCK, map_key=KEY
    )
    assert [r.scenario for r in results] == [j.scenario for j in jobs]
    ok = [r for r in results if r.error is None]
    assert [r.scenario for r in ok] == [
        "parity_stop_behind.yaml",
        "cut_in.distribution.xosc",
    ]
    assert len(ok[1].conversions) > 1
    errors = {r.scenario: r.error or "" for r in results if r.error is not None}
    assert "missing.xosc" in errors["missing.xosc"]
    assert "not a file name" in errors["../parity_cut_in.yaml"]
    assert all(errors.values())
    assert len(loads) == 1

    answer = json.loads(results_json(results, BLOCK))
    assert [set(r) for r in answer] == [
        {"scenario", "error"} if r.error is not None else {"scenario", "conversions"}
        for r in results
    ]


def test_a_user_map_is_named_by_its_file_names(files: Path) -> None:
    block = {"lanelet2_path": "town.osm", "xodr_path": "town.xodr"}
    results = import_scenarios(
        files,
        [ImportJob("parity_stop_behind.yaml")],
        lanelet2=OSM,
        xodr=XODR,
        map_block=block,
        map_key="user:town",
    )
    import yaml

    (answer,) = json.loads(results_json(results, block))
    document = yaml.safe_load(answer["conversions"][0]["document"])
    assert document["map"]["lanelet2_path"] == "town.osm"
    assert document["map"]["xodr_path"] == "town.xodr"


def test_the_worker_s_boot_keeps_the_map_between_imports(
    files: Path, loads: list[Path]
) -> None:
    """``web_editor``'s worker calls ``boot.import_ssv2`` once per drop or
    folder, with every scenario in it."""
    boot_dir = _REPO / "web_editor" / "app" / "src" / "preview" / "python"
    sys.path.insert(0, str(boot_dir))
    try:
        boot: Any = importlib.import_module("boot")
    finally:
        sys.path.remove(str(boot_dir))
    boot._SSV2_MAPS = None
    jobs = json.dumps(
        [
            {"scenario": "parity_stop_behind.yaml", "others": []},
            {"scenario": "missing.yaml"},
            {
                "scenario": "lane_change.distribution.xosc",
                "others": ["lane_change.xosc"],
            },
        ]
    )

    def call() -> list[dict[str, Any]]:
        answer: list[dict[str, Any]] = json.loads(
            boot.import_ssv2(
                str(files), jobs, str(OSM), str(XODR), json.dumps(BLOCK), KEY
            )
        )
        return answer

    try:
        first, second = call(), call()
    finally:
        boot._SSV2_MAPS = None
    assert first == second
    assert [r["scenario"] for r in first] == [
        "parity_stop_behind.yaml",
        "missing.yaml",
        "lane_change.distribution.xosc",
    ]
    assert "error" in first[1]
    assert len(first[2]["conversions"]) > 1
    assert all(
        {"severity", "path", "message"} <= set(d)
        for c in first[0]["conversions"]
        for d in c["diagnostics"]
    )
    assert len(loads) == 1


def test_a_broken_map_fails_each_scenario_once_read(
    files: Path, own_map: tuple[Path, Path], loads: list[Path]
) -> None:
    osm, xodr = own_map
    osm.write_text("not xml <<<")
    jobs = [ImportJob("parity_stop_behind.yaml"), ImportJob("parity_cut_in.yaml")]
    maps = EditorMaps()

    def call() -> list[ImportResult]:
        return import_scenarios(
            files,
            jobs,
            lanelet2=osm,
            xodr=xodr,
            map_block=BLOCK,
            map_key="user:x",
            maps=maps,
        )

    first = call()
    assert [r.scenario for r in first] == [j.scenario for j in jobs]
    assert all(r.error for r in first)
    last = {(r.error or "").strip().splitlines()[-1] for r in first}
    assert len(last) == 1
    assert len(loads) == 1
    # Not kept for the next call, which reads it again.
    call()
    assert len(loads) == 2


def test_map_files_that_cannot_be_read_fail_every_scenario(
    files: Path, tmp_path: Path
) -> None:
    jobs = [ImportJob("parity_stop_behind.yaml"), ImportJob("parity_cut_in.yaml")]
    results = import_scenarios(
        files,
        jobs,
        lanelet2=tmp_path / "gone.osm",
        xodr=None,
        map_block=BLOCK,
        map_key="user:gone",
    )
    assert [r.scenario for r in results] == [j.scenario for j in jobs]
    assert all("gone.osm" in (r.error or "") for r in results)
