"""The Scenario Editor's preview keeps the map's derived data in IndexedDB
(#3692), within a budget.

``web_editor/app/src/preview/python/boot.py`` names the directory the worker
mounts on IndexedDB (``derived_dir``) and prunes it to a budget before the
worker saves it (``prune_derived``), the least recently used files first.
These tests load boot.py under another name and run both on a temporary map
root.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV, DERIVED_SUBDIR

_BOOT = (
    Path(__file__).resolve().parents[3]
    / "web_editor"
    / "app"
    / "src"
    / "preview"
    / "python"
    / "boot.py"
)
_NAME = "acs_preview_boot_under_test"


@pytest.fixture
def boot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    spec = importlib.util.spec_from_file_location(_NAME, _BOOT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[_NAME]


def _write(path: Path, size: int, mtime: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    os.utime(path, (mtime, mtime))
    return path


def test_the_derived_dir_is_the_map_caches(boot: ModuleType, tmp_path: Path) -> None:
    assert Path(boot.derived_dir()) == tmp_path.resolve() / "maps" / DERIVED_SUBDIR


def test_pruning_drops_the_least_recently_used_files(boot: ModuleType) -> None:
    root = Path(boot.derived_dir())
    old = _write(root / "road_network" / "old.pickle", 60, 1_000)
    used = _write(root / "road_network" / "used.pickle", 60, 3_000)
    offset = _write(root / "z_offset" / "a.json", 10, 2_000)

    report = json.loads(boot.prune_derived(100))

    assert report == {"kept_bytes": 70, "removed": ["road_network/old.pickle"]}
    assert not old.exists()
    assert used.exists() and offset.exists()


def test_pruning_keeps_no_file_older_than_one_removed(boot: ModuleType) -> None:
    # #3792: the newest (a) and the next (b) do not fit together, so b goes,
    # and c, older than b, goes too although it would still fit beside a.
    root = Path(boot.derived_dir())
    a = _write(root / "road_network" / "a.pickle", 30, 3_000)
    b = _write(root / "road_network" / "b.pickle", 40, 2_000)
    c = _write(root / "road_network" / "c.pickle", 20, 1_000)

    report = json.loads(boot.prune_derived(64))

    assert report == {
        "kept_bytes": 30,
        "removed": ["road_network/b.pickle", "road_network/c.pickle"],
    }
    assert a.exists()
    assert not b.exists() and not c.exists()


def test_pruning_within_the_budget_removes_nothing(boot: ModuleType) -> None:
    root = Path(boot.derived_dir())
    _write(root / "road_network" / "a.pickle", 60, 1_000)
    report = json.loads(boot.prune_derived(1_000))
    assert report == {"kept_bytes": 60, "removed": []}


def test_pruning_an_empty_cache(boot: ModuleType) -> None:
    assert json.loads(boot.prune_derived(10)) == {"kept_bytes": 0, "removed": []}


def test_a_call_leaves_its_answer_in_a_file(
    boot: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A long string returned to JavaScript is garbage past 2 GiB of wasm heap.
    answer = tmp_path / "answer.txt"
    monkeypatch.setattr(boot, "ANSWER_FILE", answer)
    assert boot.call("prune_derived", 0) is True
    assert json.loads(answer.read_text(encoding="utf-8")) == {
        "kept_bytes": 0,
        "removed": [],
    }


def test_a_call_that_raises_leaves_its_traceback(
    boot: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = tmp_path / "answer.txt"
    monkeypatch.setattr(boot, "ANSWER_FILE", answer)

    def fail() -> str:
        raise ValueError("no such map: 地図")

    monkeypatch.setattr(boot, "compare", fail)
    assert boot.call("compare") is False
    assert "ValueError: no such map: 地図" in answer.read_text(encoding="utf-8")
