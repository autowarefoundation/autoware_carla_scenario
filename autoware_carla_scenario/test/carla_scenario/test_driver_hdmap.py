"""The map as files: written once at scenario start, resolved by the policy.

The map is a roadgen-built road with one traffic light, written out as OpenDRIVE:
the same path a CARLA world's ``to_opendrive()`` takes, without a CARLA server.
What is pinned is the chain a light travels -- the OpenDRIVE signal id and lane
CARLA reports, to the Lanelet2 lanelet and regulatory element a policy reads.
"""

from __future__ import annotations

import errno
import hashlib
import json
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Set, Tuple
from unittest.mock import MagicMock

import pytest

from carla_driver_interface.hdmap import MapFiles
from carla_driver_interface.protocol import (
    StopPoint,
    TrafficLight,
    TrafficLightState,
    Vec3,
    carla_driver_pb2,
)
from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.driver.renderer import RendererDataBuilder
from autoware_carla_scenario.utils.opendrive import sanitize_opendrive

from .test_driver_renderer import _ego, _light, _world

roadgen = pytest.importorskip("roadgen")

from autoware_carla_scenario.driver.hdmap_export import (  # noqa: E402
    MANIFEST_FILE,
    READ_FILE,
    export_map,
    map_id_for,
)


@pytest.fixture(scope="module")
def opendrive(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Two roads through a junction; a light where the first one ends."""
    m = roadgen.Map()

    def lanes():  # noqa: ANN202
        return [
            roadgen.Lane(width=3.5, direction="forward"),
            roadgen.Lane(width=3.5, direction="backward"),
        ]

    a = m.add_road(start=(0.0, 0.0, 0.0), end=(100.0, 0.0, 0.0), lanes=lanes())
    b = m.add_road(start=(120.0, 0.0, 0.0), end=(220.0, 0.0, 0.0), lanes=lanes())
    m.connect(a, b, junction=m.add_junction())
    light = m.add_traffic_light(a.lane(0), end="end")
    stop = m.add_stop_line(a.lane(0), end="end")
    m.add_traffic_light_rule([light], [a.lane(0)], stop_line=stop)
    path = tmp_path_factory.mktemp("xodr") / "town.xodr"
    m.export_opendrive(str(path))
    return path.read_text(encoding="utf-8")


def _signal_id(opendrive: str) -> str:
    return str(next(ElementTree.fromstring(opendrive).iter("signal")).get("id"))


def _light_on_road_0(opendrive: str) -> TrafficLight:
    """The light as CARLA reports it: its id, and a stop point at the first road's
    end on its right-hand lane (OpenDRIVE lane -1)."""
    return TrafficLight(
        opendrive_id=_signal_id(opendrive),
        state=TrafficLightState.TRAFFIC_LIGHT_STATE_RED,
        stop_points=[
            StopPoint(
                road_id=0,
                section_id=0,
                lane_id=-1,
                position_local=Vec3(x=99.0, y=-1.75, z=0.0),
            )
        ],
    )


def _relations(osm: Path) -> Dict[str, ElementTree.Element]:
    return {
        str(rel.get("id")): rel
        for rel in ElementTree.parse(osm).getroot().iter("relation")
    }


def _ways(osm: Path) -> Dict[str, Set[str]]:
    """Each way's nodes."""
    return {
        str(way.get("id")): {str(nd.get("ref")) for nd in way.iter("nd")}
        for way in ElementTree.parse(osm).getroot().iter("way")
    }


def _held(lanelet: ElementTree.Element) -> Set[str]:
    """The regulatory elements a lanelet holds."""
    return {
        str(m.get("ref"))
        for m in lanelet.iter("member")
        if m.get("role") == "regulatory_element"
    }


def _bound_nodes(lanelet: ElementTree.Element, ways: Dict[str, Set[str]]) -> Set[str]:
    """The nodes of a lanelet's two bounds."""
    return {
        node
        for m in lanelet.iter("member")
        if m.get("role") in ("left", "right")
        for node in ways[str(m.get("ref"))]
    }


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def test_the_map_is_written_once_under_its_content_id(
    opendrive: str, tmp_path: Path
) -> None:
    map_id = export_map(opendrive, "Carla/Maps/Town", tmp_path)
    assert map_id == map_id_for("Carla/Maps/Town", opendrive)
    assert map_id.startswith("Town-")
    directory = tmp_path / map_id
    manifest = json.loads((directory / MANIFEST_FILE).read_text())
    assert set(manifest["formats"]) == {"lanelet2"}
    assert (directory / manifest["formats"]["lanelet2"]["path"]).is_file()
    assert (directory / manifest["source"]).read_text() == opendrive

    written = (directory / MANIFEST_FILE).stat().st_mtime_ns
    assert export_map(opendrive, "Carla/Maps/Town", tmp_path) == map_id
    assert (directory / MANIFEST_FILE).stat().st_mtime_ns == written, "rewrote a set"
    assert [p.name for p in tmp_path.iterdir()] == [map_id], "left scratch behind"


def _manifest(directory: Path) -> Dict[str, Any]:
    return json.loads((directory / MANIFEST_FILE).read_text())


def test_asking_for_other_formats_grows_the_set(opendrive: str, tmp_path: Path) -> None:
    first = export_map(opendrive, "Town", tmp_path, formats=("lanelet2", "osm"))
    osm = (tmp_path / first / "openstreetmap.osm").read_bytes()
    second = export_map(opendrive, "Town", tmp_path, formats=("commonroad",))

    assert first == second == map_id_for("Town", opendrive), "the id is unchanged"
    directory = tmp_path / first
    formats = _manifest(directory)["formats"]
    assert set(formats) == {"lanelet2", "osm", "commonroad"}
    for entry in formats.values():
        assert (directory / entry["path"]).exists()
        assert (directory / entry["trace"]).is_file()
    assert (directory / "openstreetmap.osm").read_bytes() == osm
    assert [p.name for p in tmp_path.iterdir()] == [first], "left scratch behind"


def test_formats_already_in_the_set_write_nothing(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_id = export_map(opendrive, "Town", tmp_path, formats=("lanelet2", "osm"))
    written = (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns
    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails
    assert export_map(opendrive, "Town", tmp_path, formats=("osm",)) == map_id
    assert export_map(opendrive, "Town", tmp_path, formats=()) == map_id
    assert (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns == written
    assert [p.name for p in tmp_path.iterdir()] == [map_id], "left scratch behind"


def test_a_grown_set_is_moved_into_place_whole(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_id = export_map(opendrive, "Town", tmp_path, formats=("osm",))
    target = tmp_path / map_id
    moved_in = []
    rename = Path.rename

    def checked_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target:
            # What takes the set's name is complete: every format it lists is
            # there, and it lists the formats the set had too.
            formats = _manifest(self)["formats"]
            assert set(formats) == {"osm", "commonroad"}
            for entry in formats.values():
                assert (self / entry["path"]).exists()
            assert not target.exists(), "renamed onto a set"
            moved_in.append(self)
        return rename(self, destination)

    monkeypatch.setattr(Path, "rename", checked_rename)
    export_map(opendrive, "Town", tmp_path, formats=("commonroad",))
    assert moved_in, "the set was not moved into place"
    assert set(_manifest(target)["formats"]) == {"osm", "commonroad"}
    assert [p.name for p in tmp_path.iterdir()] == [map_id], "left scratch behind"


@pytest.mark.parametrize(
    ("theirs", "expected"),
    [
        (("commonroad",), {"lanelet2", "osm", "commonroad"}),  # rebuilt with both
        (("lanelet2", "osm", "commonroad"), {"lanelet2", "osm", "commonroad"}),
    ],
)
def test_a_set_written_meanwhile_keeps_its_formats(
    opendrive: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theirs: Tuple[str, ...],
    expected: Set[str],
) -> None:
    """Another process writes the set while this one builds it."""
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    build = hdmap_export._build  # noqa: SLF001
    calls = []

    def racing_build(*args: Any) -> Tuple[str, ...]:
        calls.append(args)
        if len(calls) == 1:
            export_map(opendrive, "Town", tmp_path, formats=theirs)
        return build(*args)

    monkeypatch.setattr(hdmap_export, "_build", racing_build)
    map_id = export_map(opendrive, "Town", tmp_path, formats=("lanelet2", "osm"))
    directory = tmp_path / map_id
    formats = _manifest(directory)["formats"]
    assert set(formats) == expected
    for entry in formats.values():
        assert (directory / entry["path"]).exists()
    assert [p.name for p in tmp_path.iterdir()] == [map_id], "left scratch behind"


def test_a_format_this_version_cannot_write_is_dropped_with_a_warning(
    opendrive: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A newer version shares the map directory and wrote a format this one lacks."""
    map_id = export_map(opendrive, "Town", tmp_path, formats=("osm",))
    manifest_path = tmp_path / map_id / MANIFEST_FILE
    manifest = _manifest(tmp_path / map_id)
    manifest["formats"]["future"] = {"path": "future.bin", "trace": "f.json"}
    manifest_path.write_text(json.dumps(manifest))

    with caplog.at_level("WARNING"):
        assert export_map(opendrive, "Town", tmp_path, formats=("lanelet2",)) == map_id
    assert "'future'" in caplog.text
    assert set(_manifest(tmp_path / map_id)["formats"]) == {"osm", "lanelet2"}
    # And the set is not stuck: later runs grow it as usual.
    export_map(opendrive, "Town", tmp_path, formats=("commonroad",))
    assert set(_manifest(tmp_path / map_id)["formats"]) == {
        "osm",
        "lanelet2",
        "commonroad",
    }


def test_a_held_format_roadgen_cannot_write_is_dropped_with_a_warning(
    opendrive: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    map_id = export_map(opendrive, "Town", tmp_path, formats=("osm",))
    monkeypatch.setattr(hdmap_export, "_can_export", lambda _, name: name != "osm")
    with caplog.at_level("WARNING"):
        export_map(opendrive, "Town", tmp_path, formats=("lanelet2",))
    assert "'osm'" in caplog.text
    assert set(_manifest(tmp_path / map_id)["formats"]) == {"lanelet2"}


def test_a_set_left_aside_by_a_killed_run_is_kept(
    opendrive: str, tmp_path: Path
) -> None:
    """A run killed between its two renames left the old set in its scratch."""
    map_id = export_map(opendrive, "Town", tmp_path, formats=("osm",))
    scratch = tmp_path / f".{map_id}.killed"
    scratch.mkdir()
    (tmp_path / map_id).rename(scratch / "old")

    export_map(opendrive, "Town", tmp_path, formats=("lanelet2",))
    assert set(_manifest(tmp_path / map_id)["formats"]) == {"osm", "lanelet2"}
    assert (scratch / "old" / MANIFEST_FILE).is_file(), "only read, never moved"


def test_a_set_replaced_meanwhile_is_kept_on_disk_until_a_set_holds_it(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between this run's two renames another run puts a smaller set in place,
    and this run dies rebuilding: the old set's formats survive on disk."""
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    theirs = tmp_path / "theirs"
    map_id = export_map(opendrive, "Town", theirs, formats=("commonroad",))
    maps = tmp_path / "maps"
    export_map(opendrive, "Town", maps, formats=("osm",))
    target = maps / map_id
    rename = Path.rename
    injected: List[bool] = []

    def racing_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target and self.name == "set" and not injected:
            injected.append(True)
            rename(theirs / map_id, target)  # the other run's set goes in first
        return rename(self, destination)

    build = hdmap_export._build  # noqa: SLF001
    builds: List[Any] = []

    def dying_build(*args: Any) -> Tuple[str, ...]:
        builds.append(args)
        if len(builds) == 2:
            raise KeyboardInterrupt("killed while rebuilding")
        return build(*args)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", racing_rename)
        patch.setattr(hdmap_export, "_build", dying_build)
        with pytest.raises(KeyboardInterrupt):
            export_map(opendrive, "Town", maps, formats=("lanelet2",))

    assert set(_manifest(target)["formats"]) == {"commonroad"}
    [kept] = maps.glob(f".{map_id}.*/old")
    assert set(_manifest(kept)["formats"]) == {"osm"}, "the old set was lost"
    assert (kept / "openstreetmap.osm").is_file()

    # A later run picks it up; the leftover is only read, as a live run's may be.
    export_map(opendrive, "Town", maps, formats=("lanelet2",))
    assert set(_manifest(target)["formats"]) == {"osm", "commonroad", "lanelet2"}
    assert kept.is_dir()


@pytest.mark.parametrize(
    "failure",
    [
        OSError(errno.EACCES, "Permission denied"),
        KeyboardInterrupt("killed while putting the old set back"),
    ],
)
def test_an_old_set_that_cannot_be_put_back_stays_on_disk(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Any
) -> None:
    """Another run's smaller set goes in between this run's renames, and putting
    the old set back fails too (or the run is killed doing it)."""
    theirs = tmp_path / "theirs"
    map_id = export_map(opendrive, "Town", theirs, formats=("commonroad",))
    maps = tmp_path / "maps"
    export_map(opendrive, "Town", maps, formats=("osm",))
    target = maps / map_id
    rename = Path.rename
    injected: List[bool] = []

    def failing_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target and self.name == "set" and not injected:
            injected.append(True)
            rename(theirs / map_id, target)
        elif Path(destination) == target and self.name == "old":
            raise failure
        return rename(self, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", failing_rename)
        try:
            export_map(opendrive, "Town", maps, formats=("lanelet2",))
        except KeyboardInterrupt:
            assert isinstance(failure, KeyboardInterrupt)
    assert injected

    # Killed, the run left the old set kept aside; otherwise it kept it aside,
    # built again with its formats and put that in place. Either way osm is on
    # disk with its manifest.
    holding = [
        directory
        for directory in (target, *maps.glob(f".{map_id}.*/old"))
        if "osm" in _manifest(directory)["formats"]
    ]
    assert holding, "the old set was lost"
    assert (holding[0] / "openstreetmap.osm").is_file()
    export_map(opendrive, "Town", maps, formats=("lanelet2",))
    assert {"osm", "commonroad", "lanelet2"} <= set(_manifest(target)["formats"])


def test_an_old_set_survives_a_full_disk_after_the_race(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's shape: no directory can be made once the race happened."""
    import tempfile  # noqa: PLC0415

    theirs = tmp_path / "theirs"
    map_id = export_map(opendrive, "Town", theirs, formats=("commonroad",))
    maps = tmp_path / "maps"
    export_map(opendrive, "Town", maps, formats=("osm",))
    target = maps / map_id
    rename = Path.rename
    mkdtemp = tempfile.mkdtemp
    injected: List[bool] = []

    def racing_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target and self.name == "set" and not injected:
            injected.append(True)
            rename(theirs / map_id, target)
        return rename(self, destination)

    def full_mkdtemp(*args: Any, **kwargs: Any) -> str:
        if injected:
            raise OSError(errno.ENOSPC, "No space left on device")
        return mkdtemp(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", racing_rename)
        patch.setattr(tempfile, "mkdtemp", full_mkdtemp)
        with pytest.raises(OSError, match="No space"):
            export_map(opendrive, "Town", maps, formats=("lanelet2",))

    [kept] = maps.glob(f".{map_id}.*/old")
    assert set(_manifest(kept)["formats"]) == {"osm"}, "the old set was lost"
    export_map(opendrive, "Town", maps, formats=("lanelet2",))
    assert set(_manifest(target)["formats"]) == {"osm", "commonroad", "lanelet2"}


def test_a_set_this_run_kept_aside_is_removed_once_in_place(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another run's smaller set goes in between this run's renames; this run
    keeps the old set aside, builds again with every format, and then removes
    what it kept."""
    theirs = tmp_path / "theirs"
    map_id = export_map(opendrive, "Town", theirs, formats=("commonroad",))
    maps = tmp_path / "maps"
    export_map(opendrive, "Town", maps, formats=("osm",))
    target = maps / map_id
    rename = Path.rename
    injected: List[bool] = []

    def racing_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target and self.name == "set" and not injected:
            injected.append(True)
            rename(theirs / map_id, target)
        return rename(self, destination)

    monkeypatch.setattr(Path, "rename", racing_rename)
    export_map(opendrive, "Town", maps, formats=("lanelet2",))
    assert set(_manifest(target)["formats"]) == {"osm", "commonroad", "lanelet2"}
    assert [p.name for p in maps.iterdir()] == [map_id], "left scratch behind"


def test_a_failing_replace_is_raised_at_once_keeping_the_old_set(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    map_id = export_map(opendrive, "Town", tmp_path, formats=("osm",))
    target = tmp_path / map_id
    builds: List[Any] = []
    build = hdmap_export._build  # noqa: SLF001

    def counted_build(*args: Any) -> Tuple[str, ...]:
        builds.append(args)
        return build(*args)

    monkeypatch.setattr(hdmap_export, "_build", counted_build)
    rename = Path.rename

    def denied_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target and self.name == "set":
            raise PermissionError(13, "Permission denied", str(destination))
        return rename(self, destination)

    monkeypatch.setattr(Path, "rename", denied_rename)
    with pytest.raises(PermissionError):
        export_map(opendrive, "Town", tmp_path, formats=("lanelet2",))
    assert len(builds) == 1, "retried an error no other run caused"
    assert set(_manifest(target)["formats"]) == {"osm"}, "lost the old set"
    assert [p.name for p in tmp_path.iterdir()] == [map_id], "left scratch behind"


def test_a_replace_that_keeps_racing_gives_up_with_the_cause(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno  # noqa: PLC0415

    map_id = export_map(opendrive, "Town", tmp_path, formats=("osm",))
    target = tmp_path / map_id
    rename = Path.rename

    def raced_rename(self: Path, destination: Path) -> Path:  # type: ignore[override]
        if Path(destination) == target and self.name == "set":
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(destination))
        return rename(self, destination)

    monkeypatch.setattr(Path, "rename", raced_rename)
    with pytest.raises(RuntimeError, match="kept changing") as raised:
        export_map(opendrive, "Town", tmp_path, formats=("lanelet2",))
    assert isinstance(raised.value.__cause__, OSError)
    assert set(_manifest(target)["formats"]) == {"osm"}, "lost the old set"


def test_a_changed_map_gets_a_new_id() -> None:
    assert map_id_for("Town", "<OpenDRIVE/>") != map_id_for("Town", "<OpenDRIVE />")


def test_an_unknown_format_is_refused_before_anything_is_written(
    opendrive: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="unknown map format"):
        export_map(opendrive, "Town", tmp_path, formats=("lanelet3",))
    assert not any(tmp_path.iterdir())


def test_carla_departures_from_the_standard_are_rewritten() -> None:
    carla = (
        '<header><userData><vectorScene program="RoadRunner"/></userData></header>'
        '<roadMark sOffset="0" type="curb" weight="standard"/>'
        '<object id="1" type="-1" name="x"/>'
        '<cornerLocal u="0" v="0" z="0"/>'
        '<cornerRoad s="0" t="0" dz="0"/>'
    )
    fixed = sanitize_opendrive(carla)
    assert "userData" not in fixed
    assert 'color="standard"' in fixed
    assert 'type="none"' in fixed
    assert fixed.count('height="0"') == 2


# ---------------------------------------------------------------------------
# Reading what was written
# ---------------------------------------------------------------------------


def test_a_light_resolves_to_its_lanelet_and_regulatory_element(
    opendrive: str, tmp_path: Path
) -> None:
    map_files = MapFiles.open(tmp_path, export_map(opendrive, "Town", tmp_path))
    [stop] = map_files.stop_lines([_light_on_road_0(opendrive)])

    assert stop.traffic_light_id == _signal_id(opendrive)
    assert stop.position_local.tolist() == [99.0, -1.75, 0.0]
    assert len(stop.lane_ids) == 1 and stop.rule_ids and stop.light_ids

    # Cross-check against the Lanelet2 file itself. The lanelet is the approach
    # the light stops; the regulatory element hangs, as in Autoware's maps, on the
    # lanelet through the junction that the approach feeds (roadgen 0.35) -- one
    # starting where the approach ends, with a turn_direction -- and refers to
    # the light.
    relations = _relations(map_files.path)
    ways = _ways(map_files.path)
    approach = relations[stop.lane_ids[0]]
    assert not set(stop.rule_ids) & _held(approach)
    carriers = [rel for rel in relations.values() if set(stop.rule_ids) <= _held(rel)]
    assert carriers
    for carrier in carriers:
        assert _bound_nodes(carrier, ways) & _bound_nodes(approach, ways)
        assert carrier.find("tag[@k='turn_direction']") is not None
    refers = {
        m.get("ref")
        for m in relations[stop.rule_ids[0]].iter("member")
        if m.get("role") == "refers"
    }
    assert refers & set(stop.light_ids)


# ---------------------------------------------------------------------------
# A Lanelet2 map given instead of converted
# ---------------------------------------------------------------------------

_LOCAL_OSM = (
    "<?xml version='1.0'?>\n<osm version='0.6'><node id='1' lat='0' lon='0'/></osm>\n"
)


@pytest.fixture
def local_osm(tmp_path: Path) -> Path:
    path = tmp_path / "local" / "lanelet2_map.osm"
    path.parent.mkdir()
    path.write_text(_LOCAL_OSM, encoding="utf-8")
    return path


def test_a_given_lanelet2_map_is_copied_without_roadgen(
    opendrive: str,
    local_osm: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails
    maps = tmp_path / "maps"
    map_id = export_map(opendrive, "Town", maps, formats=(), lanelet2_path=local_osm)

    assert map_id != map_id_for("Town", opendrive), "the file is not in the id"
    manifest = json.loads((maps / map_id / MANIFEST_FILE).read_text())
    entry = manifest["formats"]["lanelet2"]
    assert entry["provided"] is True and "projector" not in entry
    assert manifest["roadgen_version"] == ""
    assert (maps / map_id / entry["path"]).read_text() == _LOCAL_OSM

    # The policy still gets the stop point and OpenDRIVE lane; this file has no
    # lanelet to find the light on. Any reader opens the set: its IR and traces
    # are there, empty.
    map_files = MapFiles.open(maps, map_id)
    [stop] = map_files.stop_lines([_light_on_road_0(opendrive)])
    assert stop.position_local.tolist() == [99.0, -1.75, 0.0]
    assert (stop.road_id, stop.lane_id) == (0, -1)
    assert stop.lane_ids == stop.rule_ids == stop.light_ids == ()


def test_a_given_lanelet2_map_finds_its_lights_on_the_map(
    opendrive: str, tmp_path: Path
) -> None:
    # roadgen's own conversion, given back as a file: no trace relates it to the
    # OpenDRIVE, yet the light lands on the same lanelet, element and light.
    converted = MapFiles.open(
        tmp_path / "converted", export_map(opendrive, "Town", tmp_path / "converted")
    )
    [expected] = converted.stop_lines([_light_on_road_0(opendrive)])
    given_id = export_map(
        opendrive, "Town", tmp_path / "given", formats=(), lanelet2_path=converted.path
    )
    [stop] = MapFiles.open(tmp_path / "given", given_id).stop_lines(
        [_light_on_road_0(opendrive)]
    )
    assert stop.rule_ids and stop.light_ids
    assert (stop.lane_ids, stop.rule_ids, stop.light_ids) == (
        expected.lane_ids,
        expected.rule_ids,
        expected.light_ids,
    )


def test_a_given_lanelet2_map_sits_beside_converted_formats(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    map_id = export_map(
        opendrive, "Town", tmp_path, formats=("opendrive",), lanelet2_path=local_osm
    )
    manifest = json.loads((tmp_path / map_id / MANIFEST_FILE).read_text())
    assert set(manifest["formats"]) == {"opendrive", "lanelet2"}
    assert manifest["formats"]["opendrive"]["trace"]
    assert manifest["roadgen_version"]
    [stop] = MapFiles.open(tmp_path, map_id, "opendrive").stop_lines(
        [_light_on_road_0(opendrive)]
    )
    assert stop.lane_ids, "the converted format still resolves lanes"


def test_the_projector_beside_a_given_map_is_copied(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    (local_osm.parent / "map_projector_info.yaml").write_text("projector_type: MGRS\n")
    maps = tmp_path / "maps"
    map_id = export_map(opendrive, "Town", maps, lanelet2_path=local_osm)
    manifest = json.loads((maps / map_id / MANIFEST_FILE).read_text())
    projector = maps / map_id / manifest["formats"]["lanelet2"]["projector"]
    assert projector.read_text() == "projector_type: MGRS\n"


def test_a_projector_linked_from_outside_the_map_is_not_copied(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    """The run ignores it (maps.resolver.projector_info_path), so the map set
    does not ship it as the map's projection either (#1974)."""
    outside = tmp_path / "outside.yaml"
    outside.write_text("projector_type: LocalCartesianUTM\n")
    (local_osm.parent / "map_projector_info.yaml").symlink_to(outside)
    maps = tmp_path / "maps"
    map_id = export_map(opendrive, "Town", maps, lanelet2_path=local_osm)
    manifest = json.loads((maps / map_id / MANIFEST_FILE).read_text())
    assert "projector" not in manifest["formats"]["lanelet2"]
    assert not (maps / map_id / "map_projector_info.yaml").exists()


def test_a_projector_that_is_a_git_lfs_pointer_is_refused(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    """Neither hashed nor copied as the map's projection: the error names the
    file and `git lfs pull`, and nothing is written (#2792)."""
    from autoware_carla_scenario.maps.resolver import MapResolutionError

    descriptor = local_osm.parent / "map_projector_info.yaml"
    descriptor.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:"
        + "0" * 64
        + "\nsize 12\n"
    )
    maps = tmp_path / "maps"
    with pytest.raises(MapResolutionError) as refused:
        export_map(opendrive, "Town", maps, lanelet2_path=local_osm)
    assert str(refused.value) == (
        f"{descriptor} is a git-lfs pointer, not the file's content. Run "
        "`git lfs pull` in the repository it was copied from."
    )
    assert not maps.exists()


def test_a_given_lanelet2_map_needs_a_map() -> None:
    with pytest.raises(ValueError, match="map_dir, which is false"):
        DriverClientConfig(lanelet2_path="/maps/lanelet2_map.osm", map_dir=False)
    # The default directory serves (#3621).
    assert DriverClientConfig(lanelet2_path="/maps/lanelet2_map.osm").map_dir is None


def test_another_lanelet2_file_gets_another_set(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    maps = tmp_path / "maps"
    first = export_map(opendrive, "Town", maps, lanelet2_path=local_osm)
    local_osm.write_text(_LOCAL_OSM.replace("lat='0'", "lat='1'"), encoding="utf-8")
    second = export_map(opendrive, "Town", maps, lanelet2_path=local_osm)
    assert first != second
    assert {p.name for p in maps.iterdir()} == {first, second}


def test_a_missing_lanelet2_file_is_refused(opendrive: str, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not a file"):
        export_map(opendrive, "Town", tmp_path, lanelet2_path=tmp_path / "no.osm")
    assert not any(tmp_path.iterdir())


# ---------------------------------------------------------------------------
# What the runtime sends
# ---------------------------------------------------------------------------


def _carla_light(opendrive_id: str) -> MagicMock:
    light = _light("Red")
    light.get_opendrive_id.return_value = opendrive_id
    waypoint = light.get_stop_waypoints.return_value[0]
    waypoint.section_id = 0
    return light


def test_every_light_is_sent_with_its_stop_points_when_a_map_is_written() -> None:
    world = _world(actors=[_carla_light("943")])
    builder = RendererDataBuilder(
        world, _ego(), DriverClientConfig(), map_id="Town-abc"
    )
    message = carla_driver_pb2.CarlaRendererData()
    message.ParseFromString(builder.build(1_000, Pose.identity()))

    assert message.map_id == "Town-abc"
    [light] = message.traffic_lights
    assert light.opendrive_id == "943"
    assert light.state == carla_driver_pb2.TRAFFIC_LIGHT_STATE_RED
    [stop] = light.stop_points
    assert (stop.road_id, stop.section_id, stop.lane_id) == (1, 0, -1)
    # The stop waypoint as CARLA has it, mirrored into the local frame.
    assert (stop.position_local.x, stop.position_local.y) == (30.0, -0.0)


def test_without_a_map_no_lights_are_sent() -> None:
    builder = RendererDataBuilder(
        _world(actors=[_carla_light("943")]), _ego(), DriverClientConfig()
    )
    message = carla_driver_pb2.CarlaRendererData()
    message.ParseFromString(builder.build(1_000, Pose.identity()))
    assert message.map_id == "" and len(message.traffic_lights) == 0


def test_the_entity_writes_the_worlds_map(opendrive: str, tmp_path: Path) -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    entity = CarlaDriverEntity(
        DriverClientConfig(map_dir=str(tmp_path)), client=MagicMock()
    )
    entity._map = SimpleNamespace(  # noqa: SLF001
        name="Carla/Maps/Town", to_opendrive=lambda: opendrive
    )
    map_id = entity._write_map()  # noqa: SLF001
    assert map_id == map_id_for("Carla/Maps/Town", opendrive)
    assert (tmp_path / map_id / MANIFEST_FILE).is_file()


def test_the_entity_writes_the_worlds_map_by_default(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """driver.map_dir unset: the map goes to the default directory, and its id
    and the lights reach the policy (#3621)."""
    from autoware_carla_scenario.driver import hdmap_files
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    monkeypatch.setattr(hdmap_files, "default_map_dir", lambda: tmp_path / "cache")
    entity = CarlaDriverEntity(DriverClientConfig(), client=MagicMock())
    entity._map = SimpleNamespace(  # noqa: SLF001
        name="Carla/Maps/Town", to_opendrive=lambda: opendrive
    )
    map_id = entity._write_map()  # noqa: SLF001
    assert map_id == map_id_for("Carla/Maps/Town", opendrive)
    assert (tmp_path / "cache" / map_id / MANIFEST_FILE).is_file()
    # A later run reuses the set as it is.
    assert entity._write_map() == map_id  # noqa: SLF001

    builder = RendererDataBuilder(
        _world(actors=[_carla_light("943")]), _ego(), DriverClientConfig(), map_id
    )
    message = carla_driver_pb2.CarlaRendererData()
    message.ParseFromString(builder.build(1_000, Pose.identity()))
    assert message.map_id == map_id and len(message.traffic_lights) == 1


def test_a_false_map_dir_writes_no_map(tmp_path: Path) -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    entity = CarlaDriverEntity(DriverClientConfig(map_dir=False), client=MagicMock())
    entity._map = SimpleNamespace(  # noqa: SLF001
        name="Carla/Maps/Town", to_opendrive=lambda: "not read"
    )
    assert entity._write_map() == ""  # noqa: SLF001


def test_without_roadgen_the_default_map_is_skipped_once_said(
    opendrive: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Where roadgen is no dependency (Pyodide, the editor's preview), an unset
    driver.map_dir writes no map, as before, and says so once."""
    from autoware_carla_scenario.driver import hdmap_files
    from autoware_carla_scenario.entity import carla_driver_entity
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails
    monkeypatch.setattr(carla_driver_entity, "_WARNED_NO_ROADGEN", False)
    monkeypatch.setattr(hdmap_files, "default_map_dir", lambda: tmp_path / "cache")
    for _ in range(2):
        entity = CarlaDriverEntity(DriverClientConfig(), client=MagicMock())
        entity._map = SimpleNamespace(  # noqa: SLF001
            name="Carla/Maps/Town", to_opendrive=lambda: opendrive
        )
        with caplog.at_level("INFO"):
            assert entity._write_map() == ""  # noqa: SLF001
    said = [r for r in caplog.records if "roadgen is not installed" in r.message]
    assert len(said) == 1
    assert not (tmp_path / "cache").exists()

    # A directory the run names still needs roadgen.
    named = CarlaDriverEntity(
        DriverClientConfig(map_dir=str(tmp_path / "named")), client=MagicMock()
    )
    named._map = entity._map  # noqa: SLF001
    with pytest.raises(ImportError, match="needs roadgen"):
        named._write_map()  # noqa: SLF001


def test_a_map_the_default_directory_cannot_take_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused, naming how to run without a map, rather than the policy
    silently getting none."""
    from autoware_carla_scenario.driver import hdmap_files
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    monkeypatch.setattr(hdmap_files, "default_map_dir", lambda: tmp_path / "cache")
    entity = CarlaDriverEntity(DriverClientConfig(), client=MagicMock())
    entity._map = SimpleNamespace(  # noqa: SLF001
        name="Carla/Maps/Town", to_opendrive=lambda: "<not-opendrive/>"
    )
    with pytest.raises(RuntimeError, match=r"driver\.map_dir=false") as caught:
        entity._write_map()  # noqa: SLF001
    assert str(tmp_path / "cache") in str(caught.value)
    assert caught.value.__cause__ is not None


def test_a_map_a_named_directory_cannot_take_raises_as_it_is(tmp_path: Path) -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    entity = CarlaDriverEntity(
        DriverClientConfig(map_dir=str(tmp_path)), client=MagicMock()
    )
    entity._map = SimpleNamespace(  # noqa: SLF001
        name="Carla/Maps/Town", to_opendrive=lambda: "<not-opendrive/>"
    )
    with pytest.raises(ValueError, match="not OpenDRIVE") as caught:
        entity._write_map()  # noqa: SLF001
    assert "driver.map_dir" not in str(caught.value)


def test_the_entity_writes_a_given_lanelet2_map(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity

    config = DriverClientConfig.from_mapping(
        {"map_dir": str(tmp_path / "maps"), "lanelet2_path": str(local_osm)}
    )
    entity = CarlaDriverEntity(config, client=MagicMock())
    entity._map = SimpleNamespace(  # noqa: SLF001
        name="Carla/Maps/Town", to_opendrive=lambda: opendrive
    )
    map_id = entity._write_map()  # noqa: SLF001
    written = tmp_path / "maps" / map_id / "lanelet2_map.osm"
    assert written.read_text() == _LOCAL_OSM


def test_a_t4_map_is_written_as_given_into_the_set(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails
    maps = tmp_path / "maps"
    resource = b"\x0a\x04abcd"
    map_id = export_map(opendrive, "Town", maps, formats=(), t4_map=resource)

    assert map_id != map_id_for("Town", opendrive), "the resource is in the id"
    manifest = json.loads((maps / map_id / MANIFEST_FILE).read_text())
    entry = manifest["formats"]["t4"]
    assert entry["provided"] is True
    assert (maps / map_id / entry["path"]).read_bytes() == resource
    # Any reader opens it, as the policy's T4SceneDriver does (format t4).
    assert MapFiles.open(maps, map_id, "t4").path == maps / map_id / "t4_map.pb"


def test_a_t4_map_is_not_converted(opendrive: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="driver.t4_scene"):
        export_map(opendrive, "Town", tmp_path, formats=("t4",))


def _age_set(directory: Path, version: str) -> None:
    """Make the set in ``directory`` read as converted by roadgen ``version``."""
    manifest = _manifest(directory)
    manifest["roadgen_version"] = version
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1))


def test_a_set_an_older_roadgen_converted_is_converted_again(
    opendrive: str, local_osm: Path, tmp_path: Path
) -> None:
    """#2446: the id digests the inputs only, so a set converted by another
    roadgen keeps its id; its converted formats count as missing and are
    converted again, the given file copied as it is."""
    maps = tmp_path / "maps"
    map_id = export_map(
        opendrive, "Town", maps, formats=("opendrive",), lanelet2_path=local_osm
    )
    directory = maps / map_id
    _age_set(directory, "0.0.1")
    (directory / "roadgen.xodr").write_text("converted by roadgen 0.0.1")

    assert (
        export_map(
            opendrive, "Town", maps, formats=("opendrive",), lanelet2_path=local_osm
        )
        == map_id
    ), "the id is unchanged"

    manifest = _manifest(directory)
    assert manifest["roadgen_version"] == roadgen.__version__
    assert set(manifest["formats"]) == {"opendrive", "lanelet2"}
    assert (directory / "roadgen.xodr").read_text() != "converted by roadgen 0.0.1"
    assert manifest["formats"]["lanelet2"]["provided"] is True
    assert (directory / "lanelet2_map.osm").read_text() == _LOCAL_OSM
    assert [p.name for p in maps.iterdir()] == [map_id], "left scratch behind"


def test_a_converted_format_not_asked_for_is_converted_again_too(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A set only grows: a stale format this run does not ask for is converted
    again rather than dropped. Faked here as a new roadgen installed."""
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    map_id = export_map(opendrive, "Town", tmp_path, formats=("lanelet2", "osm"))
    written = (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns
    monkeypatch.setattr(hdmap_export, "_installed_roadgen_version", lambda: "99.0")

    assert export_map(opendrive, "Town", tmp_path, formats=("osm",)) == map_id

    assert (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns != written
    assert set(_manifest(tmp_path / map_id)["formats"]) == {"lanelet2", "osm"}


def test_a_set_of_given_formats_only_is_never_converted_again(
    opendrive: str, local_osm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    map_id = export_map(
        opendrive, "Town", tmp_path, formats=(), lanelet2_path=local_osm
    )
    written = (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns
    monkeypatch.setattr(hdmap_export, "_installed_roadgen_version", lambda: "99.0")

    export_map(opendrive, "Town", tmp_path, formats=(), lanelet2_path=local_osm)

    assert (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns == written


def test_without_roadgen_a_set_another_roadgen_converted_is_reused(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing could convert it again: the set is read as it is."""
    map_id = export_map(opendrive, "Town", tmp_path, formats=("lanelet2",))
    _age_set(tmp_path / map_id, "0.0.1")
    written = (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns
    monkeypatch.setitem(sys.modules, "roadgen", None)  # importing it now fails

    assert export_map(opendrive, "Town", tmp_path) == map_id
    assert (tmp_path / map_id / MANIFEST_FILE).stat().st_mtime_ns == written


def test_a_set_another_sanitizer_read_is_converted_again(
    opendrive: str, local_osm: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3375: the id digests the raw OpenDRIVE, but roadgen reads what the
    framework's sanitizer makes of it. A changed sanitizer converts the set's
    converted formats again, under the same id; the given file is kept."""
    from autoware_carla_scenario.driver import hdmap_export  # noqa: PLC0415

    maps = tmp_path / "maps"
    map_id = export_map(
        opendrive, "Town", maps, formats=("opendrive",), lanelet2_path=local_osm
    )
    directory = maps / map_id
    assert _manifest(directory)["sanitized_sha256"] == (
        hashlib.sha256(sanitize_opendrive(opendrive).encode()).hexdigest()
    )

    def changed(text: str) -> str:  # a new release's sanitizer
        return sanitize_opendrive(text) + "\n<!-- sanitizer v2 -->\n"

    monkeypatch.setattr(hdmap_export, "sanitize_opendrive", changed)

    assert (
        export_map(
            opendrive, "Town", maps, formats=("opendrive",), lanelet2_path=local_osm
        )
        == map_id
    ), "the id is unchanged"

    manifest = _manifest(directory)
    assert "sanitizer v2" in (directory / READ_FILE).read_text()
    assert manifest["sanitized_sha256"] == (
        hashlib.sha256(changed(opendrive).encode()).hexdigest()
    )
    assert set(manifest["formats"]) == {"opendrive", "lanelet2"}
    assert manifest["formats"]["lanelet2"]["provided"] is True
    assert (directory / "lanelet2_map.osm").read_text() == _LOCAL_OSM
    assert [p.name for p in maps.iterdir()] == [map_id], "left scratch behind"


def test_a_set_recording_no_sanitized_digest_is_converted_again_once(
    opendrive: str, tmp_path: Path
) -> None:
    """A set an older version wrote records no ``sanitized_sha256``: converted
    again once, as one recording no ``roadgen_version``, then reused."""
    map_id = export_map(opendrive, "Town", tmp_path)
    directory = tmp_path / map_id
    manifest = _manifest(directory)
    digest = manifest.pop("sanitized_sha256")
    assert digest
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1))
    aged = (directory / MANIFEST_FILE).read_bytes()

    assert export_map(opendrive, "Town", tmp_path) == map_id
    converted = (directory / MANIFEST_FILE).read_bytes()
    assert converted != aged
    assert json.loads(converted)["sanitized_sha256"] == digest
    inode = (directory / MANIFEST_FILE).stat().st_ino

    assert export_map(opendrive, "Town", tmp_path) == map_id
    assert (directory / MANIFEST_FILE).read_bytes() == converted
    assert (directory / MANIFEST_FILE).stat().st_ino == inode, "reused, not rewritten"
