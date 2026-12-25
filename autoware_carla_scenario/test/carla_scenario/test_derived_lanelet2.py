"""The Lanelet2 map of a map that has only an OpenDRIVE one (maps/derived_lanelet2.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV

if TYPE_CHECKING:
    from omegaconf import DictConfig

roadgen = pytest.importorskip("roadgen")

import lanelet2  # noqa: E402

from autoware_carla_scenario.coordinate.projection import (  # noqa: E402
    load_lanelet2,
    map_origin,
)
from autoware_carla_scenario.maps.derived_lanelet2 import (  # noqa: E402
    DERIVED_LANELET2_PROJECTION,
    derived_lanelet2_dir,
    lanelet2_from_opendrive,
)


@pytest.fixture
def xodr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A two-lane road from (100, 50) to (200, 50), in a map cache of its own."""
    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    m = roadgen.Map()
    m.add_road(
        start=(100.0, 50.0, 0.0),
        end=(200.0, 50.0, 0.0),
        lanes=[
            roadgen.Lane(width=3.5, direction="forward"),
            roadgen.Lane(width=3.5, direction="backward"),
        ],
    )
    path = tmp_path / "road.xodr"
    m.export_opendrive(str(path))
    return path


def test_the_lanelet2_map_is_in_the_opendrive_frame(xodr: Path) -> None:
    path = lanelet2_from_opendrive(xodr)
    assert path.is_file()
    assert derived_lanelet2_dir() in path.parents
    lanelet_map, _, projection = load_lanelet2(
        path, lanelet2.io.Origin(0.0, 0.0), DERIVED_LANELET2_PROJECTION
    )
    assert projection == DERIVED_LANELET2_PROJECTION
    lanelets = list(lanelet_map.laneletLayer)
    assert len(lanelets) == 2
    # Read with no offset, the lanes sit where the OpenDRIVE puts them.
    for ll in lanelets:
        xs = [p.x for p in ll.centerline]
        ys = [p.y for p in ll.centerline]
        assert min(xs) == pytest.approx(100.0, abs=0.1)
        assert max(xs) == pytest.approx(200.0, abs=0.1)
        assert all(abs(abs(y - 50.0) - 1.75) < 0.1 for y in ys)


def test_a_map_is_converted_once(xodr: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = lanelet2_from_opendrive(xodr)
    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails
    assert lanelet2_from_opendrive(xodr) == first


def test_without_roadgen_the_error_names_the_map(
    xodr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "roadgen", None)
    with pytest.raises(
        ImportError, match=r"no Lanelet2 map.*road\.xodr.*map\.lanelet2_path"
    ):
        lanelet2_from_opendrive(xodr)


# -- The sweep reads the map a run reads (#3531) -----------------------------


def test_lanelet2_side_keeps_a_named_lanelet2_map(tmp_path: Path) -> None:
    from autoware_carla_scenario.maps.derived_lanelet2 import lanelet2_side

    osm = tmp_path / "lanelet2_map.osm"
    assert lanelet2_side(osm, tmp_path / "road.xodr", "mgrs") == (osm, "mgrs")
    # No OpenDRIVE file to convert: nothing to read.
    assert lanelet2_side(None, None, None) == (None, None)
    assert lanelet2_side(None, tmp_path / "missing.xodr", None) == (None, None)


def test_lanelet2_side_converts_an_opendrive_only_map(xodr: Path) -> None:
    from autoware_carla_scenario.maps.derived_lanelet2 import lanelet2_side

    assert lanelet2_side(None, xodr, None) == (
        lanelet2_from_opendrive(xodr),
        DERIVED_LANELET2_PROJECTION,
    )


def _run_map(xodr: Path) -> "lanelet2.core.LaneletMap":
    """The converted map as a run's MapManager reads it: anchored where
    map_origin says, with the derived map's projection."""
    path = lanelet2_from_opendrive(xodr)
    (lat, lon, alt), _ = map_origin(path, xodr)
    return load_lanelet2(
        path, lanelet2.io.Origin(lat, lon, alt), DERIVED_LANELET2_PROJECTION
    )[0]


def _sweep_map(xodr: Path) -> object:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.expand import load_sweep_map

    return load_sweep_map(
        OmegaConf.create({"xodr_path": str(xodr), "lanelet2_path": None})
    ).lanelet_map


def test_a_sweep_loads_the_converted_map_of_an_opendrive_only_map(
    xodr: Path,
) -> None:
    lanelet_map = _sweep_map(xodr)
    lanelets = list(lanelet_map.laneletLayer)  # type: ignore[attr-defined]
    assert len(lanelets) == 2
    # The ids and the frame a run reads: the same cached conversion.
    run_map = _run_map(xodr)
    assert sorted(ll.id for ll in lanelets) == sorted(
        ll.id for ll in run_map.laneletLayer
    )
    for ll in lanelets:
        run_ll = run_map.laneletLayer[ll.id]
        assert [(p.x, p.y) for p in ll.centerline] == pytest.approx(
            [(p.x, p.y) for p in run_ll.centerline]
        )
    for ll in lanelets:
        xs = [p.x for p in ll.centerline]
        assert min(xs) == pytest.approx(100.0, abs=0.1)
        assert max(xs) == pytest.approx(200.0, abs=0.1)


def test_a_sweep_reuses_the_cached_conversion(
    xodr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lanelet2_from_opendrive(xodr)
    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails
    assert len(list(_sweep_map(xodr).laneletLayer)) == 2  # type: ignore[attr-defined]


def test_without_roadgen_a_sweep_refuses_an_opendrive_only_map(
    xodr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "roadgen", None)
    with pytest.raises(ValueError, match=r"names no Lanelet2 map.*needs roadgen"):
        _sweep_map(xodr)


def _sweep_config(xodr: Path) -> "DictConfig":
    from omegaconf import DictConfig, OmegaConf

    cfg = OmegaConf.create(
        {
            "map": {
                "name": "Town10HD_Opt",
                "xodr_path": str(xodr),
                "lanelet2_path": None,
            },
            "sweep": {
                "constraints": {
                    "ego.spawn_lanelet_id": [{"type": "lanelet_length", "value": 90.0}]
                }
            },
        }
    )
    assert isinstance(cfg, DictConfig)
    return cfg


def test_scenario_expand_sweeps_the_lanelets_of_an_opendrive_only_map(
    xodr: Path,
) -> None:
    from autoware_carla_scenario.sweeper.expand import expand_config

    ids = {ll.id for ll in _run_map(xodr).laneletLayer}
    cases = expand_config(_sweep_config(xodr))
    assert sorted(cases) == sorted([f"ego.spawn_lanelet_id={i}"] for i in ids)


def test_lanelet_constraint_sweeper_reads_an_opendrive_only_map(
    xodr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as mod

    seen: list[object] = []

    def _expand(_sweep: object, lanelet_map: object, *_a: object, **_k: object):
        seen.append(lanelet_map)
        return [["ego.spawn_lanelet_id=1"]]

    monkeypatch.setattr(mod, "expand_sweep", _expand)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    sweeper = mod.LaneletConstraintSweeper()
    sweeper.config = _sweep_config(xodr)
    sweeper.launcher = MagicMock()
    # Expanded on the converted map and run: the mocked launcher's job reports
    # no pass, rather than the sweep being refused for its map.
    with pytest.raises(mod.SweepFailedError, match=r"1 of 1 case\(s\) failed"):
        sweeper.sweep([])
    assert len(seen) == 1
    assert len(list(seen[0].laneletLayer)) == 2  # type: ignore[attr-defined]


def test_a_failed_conversion_names_the_opendrive(
    xodr: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(_xodr: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(
        "autoware_carla_scenario.maps.derived_lanelet2.lanelet2_from_opendrive", _fail
    )
    with pytest.raises(ValueError, match=r"converted from the OpenDRIVE .*road\.xodr"):
        _sweep_map(xodr)
