"""The Lanelet2 map of a map that has only an OpenDRIVE one (maps/derived_lanelet2.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV

roadgen = pytest.importorskip("roadgen")

import lanelet2  # noqa: E402

from autoware_carla_scenario.coordinate.projection import load_lanelet2  # noqa: E402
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
