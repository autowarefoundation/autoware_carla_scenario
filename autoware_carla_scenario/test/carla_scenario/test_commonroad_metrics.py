"""The CommonRoad metrics: CriMe's and CommonRoad-Reach's, by the workers,
on the frames a run recorded, once it is over.

A stand-in world on a map roadgen generates -- one straight road heading
36.87 degrees off +x in the OpenDRIVE frame, two lanes forward and one back --
with the ego following a slower car.  The worker is a stand-in too (a script
speaking the worker's protocol), except in the last test, which runs the real
one when the ``commonroad_metrics`` environment is there.
"""

from __future__ import annotations

import contextlib
import json
from decimal import Decimal
import logging
import math
import os
import platform
import re
import signal
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import numpy as np
import pytest

from autoware_carla_scenario import heavy_metrics, metrics
from autoware_carla_scenario.commonroad import frame as cr_frame
from autoware_carla_scenario.commonroad import map as cr_map
from autoware_carla_scenario.commonroad import session as cr_session
from autoware_carla_scenario.commonroad import worker as cr_worker
from autoware_carla_scenario.commonroad.map import MAP_FILE, commonroad_map
from autoware_carla_scenario.utils import cache_entry
from autoware_carla_scenario.conditions import ComparisonRule, MetricCondition
from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.failure import FailureCategory
from autoware_carla_scenario.metric_batch import Frame, FrameRecorder, evaluate_metrics
from autoware_carla_scenario.metrics import (
    BUILT_IN_METRICS,
    COMMONROAD_METRICS,
    CRIME_BTN,
    CRIME_HW_M,
    CRIME_TTC_S,
    CRIME_TTR_S,
    CRIME_WTTR_S,
    REACH_DRIVABLE_AREA_M2,
    read_metric,
)

from ._fake_world import ActorsById

REPOSITORY = Path(__file__).resolve().parents[3]
#: The road's heading in the OpenDRIVE frame: (240, 180) / 300.
COS, SIN = 0.8, 0.6


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    """Each test starts its own workers, with its own settings."""
    cr_session.close_commonroad_workers()
    settings = cr_session.commonroad_settings()
    yield
    cr_session.close_commonroad_workers()
    cr_session._POOL.settings = settings
    cr_session._POOL.converted = None


# ---------------------------------------------------------------------------
# The metrics and the condition on them
# ---------------------------------------------------------------------------


def test_the_commonroad_metrics_are_built_in() -> None:
    assert set(COMMONROAD_METRICS) <= set(BUILT_IN_METRICS)
    for key in COMMONROAD_METRICS:
        metric = BUILT_IN_METRICS[key]
        assert metric.title and metric.text and metric.unit
        assert key.startswith(("crime_", "reach_"))
        # The most critical frame of a run: the least time, gap or area, the
        # hardest braking; the most lateral acceleration needed, the greatest
        # threat number.
        most = ("crime_a_lat_req_mps2", "crime_btn", "crime_stn")
        expected = "max" if key in most else "min"
        assert metric.aggregation == expected
        assert metrics._FAILURE_CATEGORIES[key] is FailureCategory.SAFETY_MARGIN


def test_a_commonroad_metric_reads_nothing_off_a_live_world() -> None:
    for key in COMMONROAD_METRICS:
        assert read_metric(key, SimpleNamespace()) is None  # type: ignore[arg-type]


def test_a_metric_condition_judges_a_commonroad_series() -> None:
    ttc = MetricCondition(
        CRIME_TTC_S, ComparisonRule.LESS_THAN, 2.0, max_ng_seconds=0.15, label="ttc"
    )
    assert ttc.failure_category() is FailureCategory.SAFETY_MARGIN
    assert ttc.get_details()["unit"] == "s"
    times = [0.0, 0.1, 0.2, 0.3, 0.4]
    # No conflict (inf), then closing in: under 2 s from 0.2 s on.
    values: list[Optional[float]] = [math.inf, None, 1.9, 1.5, 1.2]
    result = ttc.judge(times, values)
    assert result is not None and result.passed
    assert result.elapsed_seconds == pytest.approx(0.35)
    assert result.message.startswith("crime_ttc_s less than 2.000 s for 0.20s in total")
    assert ttc.get_details()["worst"] == 1.2

    blocked = MetricCondition(
        REACH_DRIVABLE_AREA_M2,
        ComparisonRule.LESS_THAN_OR_EQUAL,
        0.0,
        label="no way out",
    )
    assert blocked.judge([0.0, 0.1], [120.0, 0.0]) is not None
    assert blocked.judge([0.0, 0.1], [120.0, 40.0]) is None


# ---------------------------------------------------------------------------
# A stand-in world on a roadgen map
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def opendrive(tmp_path_factory: pytest.TempPathFactory) -> str:
    roadgen = pytest.importorskip("roadgen")
    road_map = roadgen.Map()
    road_map.add_road(
        start=(0.0, 0.0, 0.0),
        end=(240.0, 180.0, 0.0),
        lanes=[
            roadgen.Lane(width=3.5, direction="forward"),
            roadgen.Lane(width=3.5, direction="forward"),
            roadgen.Lane(width=3.5, direction="backward"),
        ],
    )
    path = tmp_path_factory.mktemp("road") / "road.xodr"
    road_map.export_opendrive(str(path))
    return path.read_text()


def _v(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


class _Actor:
    """A car *distance* m along the road, *right* m right of its reference
    line, going *speed* m/s along it -- placed in CARLA's frame."""

    def __init__(
        self,
        actor_id: int,
        distance: float,
        right: float,
        speed: float,
        *,
        role: str = "",
        type_id: str = "vehicle.npc",
        base_type: str = "car",
    ) -> None:
        # The OpenDRIVE frame, then CARLA's: y and the yaw change sign.
        x = distance * COS + right * SIN
        y = distance * SIN - right * COS
        self.id = actor_id
        self.is_alive = True
        self.type_id = type_id
        self.attributes = {"role_name": role, "base_type": base_type}
        self.bounding_box = SimpleNamespace(
            extent=_v(2.25, 0.9, 0.8),
            location=_v(0.0, 0.0, 0.8),
            rotation=SimpleNamespace(yaw=0.0),
        )
        self._location = _v(x, -y, 0.5)
        self._yaw = -math.degrees(math.atan2(SIN, COS))
        self._velocity = _v(speed * COS, -speed * SIN)

    def get_transform(self) -> Any:
        return SimpleNamespace(
            location=self._location,
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=self._yaw),
        )

    def get_velocity(self) -> Any:
        return self._velocity

    def get_acceleration(self) -> Any:
        return _v()

    def get_angular_velocity(self) -> Any:
        return _v(0.0, 0.0, 10.0)  # deg/s, left-handed: turning right


class _World(ActorsById):
    def __init__(self, actors: list[_Actor], opendrive: str) -> None:
        self._actors = actors
        self._map = SimpleNamespace(
            name="Carla/Maps/Road", to_opendrive=lambda: opendrive
        )

    def get_actors(self) -> list[_Actor]:
        return self._actors

    def get_map(self) -> Any:
        return self._map


def _following(opendrive: str) -> _World:
    """The ego at 15 m/s, 30 m behind a car at 5 m/s in its lane: a 25.5 m
    gap closing at 10 m/s.  A car in the next lane, and one far off."""
    return _World(
        [
            _Actor(1, 50.0, 1.75, 15.0, role=str(EGO_ROLE_NAME)),
            _Actor(2, 80.0, 1.75, 5.0),
            _Actor(3, 80.0, 5.25, 5.0, type_id="vehicle.truck", base_type="truck"),
            _Actor(4, 280.0, 1.75, 5.0),
            _Actor(5, 60.0, 9.0, 1.0, type_id="walker.pedestrian.0001", base_type=""),
        ],
        opendrive,
    )


def test_the_frame_is_read_in_the_commonroad_frame(opendrive: str) -> None:
    frame = cr_frame.read_frame(_following(opendrive), radius_m=100.0)  # type: ignore[arg-type]
    assert frame is not None
    ego = frame.ego
    assert ego["id"] == 1 and ego["kind"] == "car"
    assert ego["x"] == pytest.approx(50 * COS + 1.75 * SIN)
    assert ego["y"] == pytest.approx(50 * SIN - 1.75 * COS)
    assert ego["yaw"] == pytest.approx(math.atan2(SIN, COS))
    assert (ego["vx"], ego["vy"]) == pytest.approx((15 * COS, 15 * SIN))
    # 10 deg/s to the right in CARLA's frame is clockwise in CommonRoad's.
    assert ego["yaw_rate"] == pytest.approx(-math.radians(10.0))
    assert (ego["length"], ego["width"]) == pytest.approx((4.5, 1.8))
    kinds = {o["id"]: o["kind"] for o in frame.others}
    # The car 230 m off is beyond the radius.
    assert kinds == {2: "car", 3: "truck", 5: "pedestrian"}


def test_no_ego_no_frame(opendrive: str) -> None:
    world = _World([_Actor(2, 80.0, 1.75, 5.0)], opendrive)
    assert cr_frame.read_frame(world, 100.0) is None  # type: ignore[arg-type]


def test_the_map_is_converted_once(opendrive: str, tmp_path: Path) -> None:
    path = commonroad_map(opendrive, tmp_path)
    assert path.name == MAP_FILE
    text = path.read_text()
    # Three lanelets, and the planning problem's goal refers to one.
    assert text.count("<lanelet id=") == 3
    # The OpenDRIVE frame: the forward lanes' bounds run from the origin
    # towards (240, 180) and to their right.
    xs = [float(x) for x in re.findall(r"<x>([^<]+)</x>", text)]
    ys = [float(y) for y in re.findall(r"<y>([^<]+)</y>", text)]
    assert min(xs) == pytest.approx(0.0, abs=10.0) and max(xs) == pytest.approx(
        240.0, abs=10.0
    )
    assert min(ys) == pytest.approx(0.0, abs=10.0) and max(ys) == pytest.approx(
        180.0, abs=10.0
    )
    assert commonroad_map(opendrive, tmp_path) == path
    assert len([p for p in tmp_path.iterdir() if not p.name.startswith(".")]) == 1


def test_the_map_cache_is_keyed_on_the_sanitized_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2403: the key hashes what roadgen converts, so a sanitizer change
    converts the map again rather than serving the old conversion."""
    read: list[str] = []

    class _Map:
        def read_warnings(self) -> list[str]:
            return []

        def export_commonroad(self, path: str, **_: Any) -> None:
            Path(path).write_text("<commonRoad/>", encoding="utf-8")

        def commonroad_warnings(self) -> list[str]:
            return []

    def read_opendrive(path: str) -> _Map:
        read.append(Path(path).read_text(encoding="utf-8"))
        return _Map()

    roadgen = SimpleNamespace(
        __version__="0.42.0", Map=_Map, read_opendrive=read_opendrive
    )
    monkeypatch.setitem(sys.modules, "roadgen", roadgen)
    opendrive = "<OpenDRIVE/>"
    before = cr_map.commonroad_map(opendrive, tmp_path)
    assert cr_map.commonroad_map(opendrive, tmp_path) == before
    monkeypatch.setattr(
        cr_map, "sanitize_opendrive", lambda text: text + "<!-- fixed -->"
    )
    after = cr_map.commonroad_map(opendrive, tmp_path)
    assert after != before
    assert read == [opendrive, opendrive + "<!-- fixed -->"]


class _StubMap:
    """A roadgen map writing a fixed CommonRoad scenario."""

    def read_warnings(self) -> list[str]:
        return []

    def export_commonroad(self, path: str, **_: Any) -> None:
        Path(path).write_text("<commonRoad/>", encoding="utf-8")

    def commonroad_warnings(self) -> list[str]:
        return []


def _stub_roadgen(monkeypatch: pytest.MonkeyPatch) -> None:
    roadgen = SimpleNamespace(
        __version__="0.42.0", Map=_StubMap, read_opendrive=lambda path: _StubMap()
    )
    monkeypatch.setitem(sys.modules, "roadgen", roadgen)


def test_a_cache_entry_without_its_scenario_is_converted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3252: an entry that lost map.commonroad.xml but kept map.xodr made
    every later conversion fail with ENOTEMPTY; it is replaced instead."""

    _stub_roadgen(monkeypatch)
    path = cr_map.commonroad_map("<OpenDRIVE/>", tmp_path)
    path.unlink()
    assert cr_map.commonroad_map("<OpenDRIVE/>", tmp_path) == path
    assert path.read_text(encoding="utf-8") == "<commonRoad/>"
    # No scratch or stale directory is left behind; only the entry and the
    # lock the replacement was made under.
    key = path.parent.name
    assert sorted(p.name for p in tmp_path.iterdir()) == [f".{key}.lock", key]


def test_a_stale_cache_entry_moved_aside_meanwhile_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3252: a conversion whose rename failed on the stale entry while
    another one was replacing it (the entry moved aside, its own not yet in
    place) puts its conversion there rather than raising ENOTEMPTY."""

    _stub_roadgen(monkeypatch)
    path = cr_map.commonroad_map("<OpenDRIVE/>", tmp_path)
    path.unlink()
    rename = os.rename
    aside = Path(tempfile.mkdtemp(dir=tmp_path))

    def racing_rename(src: Any, dst: Any) -> None:
        try:
            rename(src, dst)
        except OSError:
            if Path(dst) == path.parent and path.parent.is_dir():
                rename(path.parent, aside / "stale")  # the other conversion
            raise

    monkeypatch.setattr(cache_entry.os, "rename", racing_rename)
    assert cr_map.commonroad_map("<OpenDRIVE/>", tmp_path) == path
    assert path.read_text(encoding="utf-8") == "<commonRoad/>"


def test_a_plain_conversion_landing_while_the_stale_entry_is_aside_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3252: a conversion that never saw the stale entry renames its own in
    while the stale one is moved aside; the replacing one keeps it rather
    than raising ENOTEMPTY."""
    _stub_roadgen(monkeypatch)
    path = cr_map.commonroad_map("<OpenDRIVE/>", tmp_path)
    path.unlink()
    rename = os.rename

    def racing_rename(src: Any, dst: Any) -> None:
        rename(src, dst)
        if Path(src) == path.parent:  # the stale entry was just moved aside
            other = Path(tempfile.mkdtemp(dir=tmp_path))
            (other / cr_map.MAP_FILE).write_text("other", encoding="utf-8")
            rename(other, path.parent)  # the other conversion, unlocked

    monkeypatch.setattr(cache_entry.os, "rename", racing_rename)
    assert cr_map.commonroad_map("<OpenDRIVE/>", tmp_path) == path
    assert path.read_text(encoding="utf-8") == "other"
    key = path.parent.name
    assert sorted(p.name for p in tmp_path.iterdir()) == [f".{key}.lock", key]


def test_the_fixture_map_is_converted(tmp_path: Path) -> None:
    """roadgen validates the nishishinjuku fixture map and converts it (#2065).

    It refused it until the chained connecting roads were rewritten before
    it reads a map and the converter (v2.63.3) closed the gaps where its
    roads meet.
    """
    pytest.importorskip("roadgen")
    xodr = REPOSITORY / "data" / "nishishinjuku_carla.xodr"
    path = commonroad_map(xodr.read_text(encoding="utf-8"), tmp_path)
    assert path.read_text().count("<lanelet id=") > 0


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------

#: A worker speaking the protocol: TTC from the gap to the first road user in
#: front in the ego's lane, HW failing on its first frame and reading nothing
#: on the others, and every request logged.
_STAND_IN = textwrap.dedent(
    """
    import json, math, os, sys

    log = open(sys.argv[1], "a")
    evaluated = 0
    for line in sys.stdin:
        request = json.loads(line)
        log.write(json.dumps({**request, "pid": os.getpid()}) + "\\n")
        log.flush()
        op = request["op"]
        if op == "init":
            answer = {"ok": True, "measures": ["crime_ttc_s", "crime_hw_m"]}
        elif op == "evaluate":
            ego = request["ego"]
            heading = math.atan2(ego["vy"], ego["vx"])
            best = math.inf
            for other in request["others"]:
                dx, dy = other["x"] - ego["x"], other["y"] - ego["y"]
                along = dx * math.cos(heading) + dy * math.sin(heading)
                across = -dx * math.sin(heading) + dy * math.cos(heading)
                if along <= 0 or abs(across) > 1.0:
                    continue
                closing = math.hypot(ego["vx"], ego["vy"]) - math.hypot(other["vx"], other["vy"])
                gap = along - (ego["length"] + other["length"]) / 2
                if closing > 0:
                    best = min(best, gap / closing)
            values = {"crime_ttc_s": best, "crime_hw_m": None}
            errors = {"crime_hw_m": "undefined here"} if evaluated == 0 else {}
            evaluated += 1
            answer = {"ok": True, "values": values, "errors": errors}
        elif op == "close":
            answer = {"ok": True}
        else:
            answer = {"ok": False, "error": "unknown"}
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
        if op == "close":
            break
    """
)


@pytest.fixture
def stand_in(tmp_path: Path) -> Path:
    script = tmp_path / "worker.py"
    script.write_text(_STAND_IN)
    log = tmp_path / "requests.jsonl"
    cr_session.configure_commonroad_metrics(
        command=(sys.executable, str(script), str(log)),
        cache_dir=tmp_path / "maps",
        period_s=0.5,
        workers=2,
    )
    return log


def _requests(log: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def _recorded(world: _World, times: list[float]) -> list[Frame]:
    recorder = FrameRecorder()
    for t in times:
        recorder.record(world, t, None)  # type: ignore[arg-type]
    return recorder.frames


TIMES = [round(0.1 * i, 1) for i in range(11)]


def test_the_workers_evaluate_the_recorded_frames(
    opendrive: str, stand_in: Path
) -> None:
    world = _following(opendrive)
    series = evaluate_metrics(
        _recorded(world, TIMES), world.get_map(), [CRIME_TTC_S, CRIME_HW_M]
    )

    # Every 0.5 s of the run: 0.0, 0.5 and 1.0.
    ttc = series[CRIME_TTC_S]
    assert ttc.times == [0.0, 0.5, 1.0]
    assert ttc.values == [pytest.approx(2.55)] * 3
    # What the worker could not read reads nothing.
    assert series[CRIME_HW_M].values == [None, None, None]

    requests = _requests(stand_in)
    inits = [r for r in requests if r["op"] == "init"]
    evaluated = [r for r in requests if r["op"] == "evaluate"]
    # Two workers, the frames shared between them.
    assert len(inits) == 2 and len({r["pid"] for r in evaluated}) == 2
    assert Path(inits[0]["map"]).name == MAP_FILE
    assert inits[0]["settings"]["horizon_steps"] == 30
    assert evaluated[0]["measures"] == [CRIME_TTC_S, CRIME_HW_M]
    assert {o["id"] for o in evaluated[0]["others"]} == {2, 3, 5}


def test_a_slow_metric_is_evaluated_at_its_own_period(
    opendrive: str, stand_in: Path
) -> None:
    cr_session.configure_commonroad_metrics(metric_periods_s={CRIME_HW_M: 1.0})
    world = _following(opendrive)
    series = evaluate_metrics(
        _recorded(world, TIMES), world.get_map(), [CRIME_TTC_S, CRIME_HW_M]
    )

    assert series[CRIME_TTC_S].times == [0.0, 0.5, 1.0]
    assert series[CRIME_HW_M].times == [0.0, 1.0]
    asked = [r["measures"] for r in _requests(stand_in) if r["op"] == "evaluate"]
    # Each frame is asked only what is due on it.
    assert sorted(map(tuple, asked)) == sorted(
        [(CRIME_TTC_S,)] * 3 + [(CRIME_HW_M,)] * 2
    )


def test_ttr_is_evaluated_every_half_second_by_default() -> None:
    settings = cr_session.CommonRoadSettings()
    assert settings.period_for(CRIME_TTR_S) == 0.5
    assert settings.period_for(CRIME_TTC_S) == settings.period_s == 0.1


def test_the_periods_are_replaced_and_checked() -> None:
    settings = cr_session.configure_commonroad_metrics(
        metric_periods_s={CRIME_WTTR_S: 0.3}
    )
    assert settings.period_for(CRIME_WTTR_S) == 0.3
    assert settings.period_for(CRIME_TTR_S) == settings.period_s
    with pytest.raises(ValueError, match="not a CommonRoad metric"):
        cr_session.configure_commonroad_metrics(metric_periods_s={"offroad": 1.0})
    with pytest.raises(ValueError, match="positive and finite"):
        cr_session.configure_commonroad_metrics(metric_periods_s={CRIME_TTR_S: 0.0})
    with pytest.raises(ValueError, match="positive and finite"):
        cr_session.configure_commonroad_metrics(period_s=math.inf)


def test_a_metric_condition_judges_the_workers_ttc(
    opendrive: str, stand_in: Path
) -> None:
    world = _following(opendrive)
    ttc = MetricCondition(CRIME_TTC_S, ComparisonRule.LESS_THAN, 3.0, label="ttc")
    series = evaluate_metrics(_recorded(world, TIMES), world.get_map(), [CRIME_TTC_S])[
        CRIME_TTC_S
    ]

    result = ttc.judge(series.times, series.values)
    assert result is not None and result.elapsed_seconds == 0.0
    # The workers stay up for the next run on the map.
    evaluate_metrics(_recorded(world, TIMES), world.get_map(), [CRIME_TTC_S])
    assert [r["op"] for r in _requests(stand_in)].count("init") == 2


def test_a_run_judging_one_needs_the_workers(opendrive: str, tmp_path: Path) -> None:
    cr_session.configure_commonroad_metrics(
        command=(str(tmp_path / "no-such-worker"),),
        cache_dir=tmp_path / "maps",
        workers=1,
    )
    world = _following(opendrive)
    with pytest.raises(cr_worker.CommonRoadWorkerError, match="could not start"):
        evaluate_metrics(_recorded(world, [0.0]), world.get_map(), [CRIME_TTC_S])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("workers", 0, "workers must be an integer of at least 1, got 0"),
        ("workers", -1, "workers must be an integer of at least 1, got -1"),
        ("workers", True, "workers must be an integer of at least 1, got True"),
        ("workers", 2.0, "workers must be an integer of at least 1, got 2.0"),
        ("dt", 0.0, "dt must be positive and finite, got 0.0"),
        ("dt", -0.1, "dt must be positive and finite, got -0.1"),
        ("dt", math.nan, "dt must be positive and finite, got nan"),
        ("horizon_s", math.inf, "horizon_s must be positive and finite, got inf"),
        ("horizon_s", 0.0, "horizon_s must be positive and finite, got 0.0"),
        ("radius_m", -1.0, "radius_m must be positive and finite, got -1.0"),
        ("radius_m", math.nan, "radius_m must be positive and finite, got nan"),
        ("radius_m", math.inf, "radius_m must be positive and finite, got inf"),
        (
            "request_timeout_s",
            0.0,
            "request_timeout_s must be positive and finite, got 0.0",
        ),
        (
            "request_timeout_s",
            math.nan,
            "request_timeout_s must be positive and finite, got nan",
        ),
        ("start_timeout_s", -1, "start_timeout_s must be positive and finite, got -1"),
        (
            "request_timeout_s",
            True,
            "request_timeout_s must be positive and finite, or None, got True",
        ),
        (
            "start_timeout_s",
            False,
            "start_timeout_s must be positive and finite, or None, got False",
        ),
        # A bool is no period, nor is a string (#2171).
        ("period_s", True, "period_s must be positive and finite, got True"),
        ("dt", False, "dt must be positive and finite, got False"),
        pytest.param(
            "radius_m",
            np.bool_(True),
            "radius_m must be positive and finite, got",
            id="radius_m-numpy-bool",
        ),
        ("period_s", "0.1", "period_s must be positive and finite, got '0.1'"),
        ("horizon_s", None, "horizon_s must be positive and finite, got None"),
        (
            "metric_periods_s",
            {CRIME_TTR_S: True},
            "metric_periods_s['crime_ttr_s'] must be positive and finite, got True",
        ),
        # A path or None (#2171).
        ("cache_dir", "", "cache_dir must be a path or None, got ''"),
        ("cache_dir", False, "cache_dir must be a path or None, got False"),
        ("cache_dir", 5, "cache_dir must be a path or None, got 5"),
        # A str would be split into its characters, an empty command meant
        # "find it", and a mapping that is none failed later in a run (#2211).
        (
            "command",
            "commonroad-metrics-worker",
            "command must be a non-empty tuple or list of non-empty strings, "
            "or None, got 'commonroad-metrics-worker'",
        ),
        (
            "command",
            (),
            "command must be a non-empty tuple or list of non-empty strings, "
            "or None, got ()",
        ),
        (
            "command",
            [],
            "command must be a non-empty tuple or list of non-empty strings, "
            "or None, got []",
        ),
        (
            "command",
            ("uv", ""),
            "command must be a non-empty tuple or list of non-empty strings, "
            "or None, got ('uv', '')",
        ),
        (
            "command",
            ("uv", 3),
            "command must be a non-empty tuple or list of non-empty strings, "
            "or None, got ('uv', 3)",
        ),
        (
            "reach_settings",
            [("planning", {})],
            "reach_settings must be a mapping or None, got [('planning', {})]",
        ),
        (
            "reach_settings",
            {"planning": 1},
            "reach_settings['planning'] must be a mapping or None, got 1",
        ),
        # #2290: what JSON cannot carry raised a bare TypeError as a worker
        # started, and a name not a string is no section or key of Reach's.
        (
            "reach_settings",
            {"reachable_set": {"size_grid": np.float32(0.3)}},
            "reach_settings['reachable_set']['size_grid'] must be a JSON value "
            f"(no NaN or infinity), got {np.float32(0.3)!r}",
        ),
        (
            "reach_settings",
            {"reachable_set": {"size_grid": math.nan}},
            "reach_settings['reachable_set']['size_grid'] must be a JSON value "
            "(no NaN or infinity), got nan",
        ),
        (
            "reach_settings",
            {"reachable_set": {"size_grid": [object]}},
            "reach_settings['reachable_set']['size_grid'] must be a JSON value "
            "(no NaN or infinity), got [<class 'object'>]",
        ),
        (
            "reach_settings",
            {1: {"size_grid": 0.3}},
            "reach_settings section names must be strings, got 1",
        ),
        (
            "reach_settings",
            {"reachable_set": {("size_grid",): 0.3}},
            "reach_settings['reachable_set'] key names must be strings, got ('size_grid',)",
        ),
        (
            "metric_periods_s",
            0.5,
            "metric_periods_s must be a mapping or None, got 0.5",
        ),
        # Too big for a float (#1652).
        pytest.param(
            "dt",
            10**400,
            f"dt must be positive and finite, got {10**400}",
            id="dt-huge",
        ),
    ],
)
def test_the_settings_refuse_a_bad_value(field: str, value: Any, message: str) -> None:
    """Issue #1341: refused when the settings are built, not later in a run."""
    with pytest.raises(ValueError, match=re.escape(message)):
        cr_session.CommonRoadSettings(**{field: value})
    before = cr_session.commonroad_settings()
    with pytest.raises(ValueError, match=re.escape(message)):
        cr_session.configure_commonroad_metrics(**{field: value})
    assert cr_session.commonroad_settings() is before


@pytest.mark.parametrize(
    ("horizon_s", "dt"),
    [
        pytest.param(1e300, 1e-10, id="float"),
        pytest.param(10**300, 1e-10, id="huge-int"),
    ],
)
def test_the_settings_refuse_a_horizon_of_too_many_steps(
    horizon_s: Any, dt: float
) -> None:
    """Issue #3005: horizon_s / dt overflowing a float is refused when the
    settings are built, not as an OverflowError when the workers start."""
    message = "horizon_s / dt must be finite"
    with pytest.raises(ValueError, match=re.escape(message)):
        cr_session.CommonRoadSettings(horizon_s=horizon_s, dt=dt)
    before = cr_session.commonroad_settings()
    with pytest.raises(ValueError, match=re.escape(message)):
        cr_session.configure_commonroad_metrics(horizon_s=horizon_s, dt=dt)
    assert cr_session.commonroad_settings() is before


@pytest.mark.parametrize(
    ("horizon_s", "dt"),
    [
        pytest.param(1e200, 1e-10, id="issue-3011"),
        pytest.param(1000.1, 0.1, id="one-step-past-the-cap"),
    ],
)
def test_the_settings_refuse_a_horizon_no_worker_gets_through(
    horizon_s: float, dt: float
) -> None:
    """Issue #3011: a horizon whose steps fit a float but are past
    MAX_HORIZON_STEPS is refused when the settings are built, not sent to a
    worker that would loop over every step of it."""
    message = f"horizon_s / dt must be at most {cr_session.MAX_HORIZON_STEPS} steps"
    with pytest.raises(ValueError, match=re.escape(message)):
        cr_session.CommonRoadSettings(horizon_s=horizon_s, dt=dt)
    before = cr_session.commonroad_settings()
    with pytest.raises(ValueError, match=re.escape(message)):
        cr_session.configure_commonroad_metrics(horizon_s=horizon_s, dt=dt)
    assert cr_session.commonroad_settings() is before


def test_the_settings_keep_a_horizon_of_the_most_steps() -> None:
    """Issue #3011: a horizon of MAX_HORIZON_STEPS steps is still taken."""
    settings = cr_session.CommonRoadSettings(horizon_s=1000.0, dt=0.1)
    assert settings.worker_settings()["horizon_steps"] == cr_session.MAX_HORIZON_STEPS


def test_numpy_settings_reach_the_worker_as_json() -> None:
    """A numpy scalar (a sweep's draw) is kept as a Python float, so the
    worker's ``init`` request, which is JSON, can be sent."""
    settings = cr_session.CommonRoadSettings(
        dt=np.float32(0.1),  # type: ignore[arg-type]
        radius_m=np.float32(50.0),  # type: ignore[arg-type]
        horizon_s=np.float64(3.0),  # type: ignore[arg-type]
        period_s=np.float32(0.5),  # type: ignore[arg-type]
        metric_periods_s={"crime_ttc_s": Decimal("0.5")},  # type: ignore[dict-item]
    )
    sent = json.loads(json.dumps(settings.worker_settings()))
    assert sent["dt"] == pytest.approx(0.1)
    assert sent["radius_m"] == 50.0
    assert sent["horizon_steps"] == 30
    for value in (
        settings.dt,
        settings.radius_m,
        settings.horizon_s,
        settings.period_s,
        settings.period_for("crime_ttc_s"),
    ):
        assert type(value) is float


def test_none_settings_are_their_defaults() -> None:
    """#2211: ``None`` for a mapping is its default, and a command is a
    tuple, a list taken as one."""
    settings = cr_session.CommonRoadSettings(
        metric_periods_s=None,  # type: ignore[arg-type]
        reach_settings=None,  # type: ignore[arg-type]
        command=None,
    )
    assert settings.metric_periods_s == dict(cr_session.DEFAULT_METRIC_PERIODS_S)
    assert settings.reach_settings == {}
    assert settings.worker_settings()["reach_settings"] == {}
    assert settings.command is None
    listed = cr_session.CommonRoadSettings(command=["uv", "run", "worker"])  # type: ignore[arg-type]
    assert listed.command == ("uv", "run", "worker")
    assert listed == cr_session.CommonRoadSettings(command=("uv", "run", "worker"))
    reach = cr_session.CommonRoadSettings(
        reach_settings={"planning": {"steps_computation": 5}, "reachable_set": None}  # type: ignore[dict-item]
    )
    assert reach.reach_settings == {
        "planning": {"steps_computation": 5},
        "reachable_set": {},
    }


def test_json_reach_settings_are_kept() -> None:
    """#2290: JSON values -- a NumPy float64 is a float -- pass."""
    reach = {"reachable_set": {"size_grid": np.float64(0.3), "mode_inflation": 2}}
    settings = cr_session.CommonRoadSettings(reach_settings=reach)
    assert settings.worker_settings()["reach_settings"] == {
        "reachable_set": {"size_grid": 0.3, "mode_inflation": 2}
    }


def test_omegaconf_reach_settings_are_plain() -> None:
    """#2316: a Hydra DictConfig was turned into a dict at its top only, so
    a ListConfig or DictConfig inside it failed the JSON check."""
    from omegaconf import OmegaConf

    reach = OmegaConf.create(
        {
            "planning": {"some_list": [1, 2], "nested": {"a": [{"b": 3}]}},
            "reachable_set": {"size_grid": "${planning.some_list}"},
        }
    )
    settings = cr_session.CommonRoadSettings(reach_settings=reach)  # type: ignore[arg-type]
    expected = {
        "planning": {"some_list": [1, 2], "nested": {"a": [{"b": 3}]}},
        "reachable_set": {"size_grid": [1, 2]},
    }
    assert settings.reach_settings == expected
    assert settings.worker_settings()["reach_settings"] == expected
    assert type(settings.reach_settings["planning"]["some_list"]) is list
    # A plain mapping that holds OmegaConf containers is made plain as well.
    held = {"planning": OmegaConf.create({"some_list": [1, 2]})}
    settings = cr_session.CommonRoadSettings(reach_settings=held)  # type: ignore[arg-type]
    assert settings.reach_settings == {"planning": {"some_list": [1, 2]}}
    periods = OmegaConf.create({"crime_ttc_s": 0.5})
    settings = cr_session.CommonRoadSettings(metric_periods_s=periods)  # type: ignore[arg-type]
    assert settings.metric_periods_s["crime_ttc_s"] == 0.5


def test_a_missing_omegaconf_reach_setting_is_refused() -> None:
    """A mandatory value left out (``???``) raises, as reading the config
    does, rather than reach the worker as the string ``"???"``."""
    from omegaconf import MissingMandatoryValue, OmegaConf

    reach = OmegaConf.create({"planning": {"dt": "???"}})
    with pytest.raises(MissingMandatoryValue):
        cr_session.CommonRoadSettings(reach_settings=reach)  # type: ignore[arg-type]


def test_plain_reach_settings_are_unchanged() -> None:
    """Plain containers come out equal, OmegaConf or not."""
    reach = {"planning": {"some_list": [1, (2, 3)], "dt": 0.1}}
    settings = cr_session.CommonRoadSettings(reach_settings=reach)
    assert settings.reach_settings == reach


def test_a_request_json_cannot_carry_is_a_worker_error(tmp_path: Path) -> None:
    """#2290: json.dumps' TypeError escaped request() bare; nothing is sent,
    and the worker still answers the next request."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script), "evaluate", '{"ok": true, "values": {}}'],
        tmp_path / "map.xml",
    )
    try:
        with pytest.raises(
            cr_worker.CommonRoadWorkerError,
            match=re.escape("cannot send 'evaluate' to the CommonRoad worker: "),
        ):
            worker.request({"op": "evaluate", "x": np.float32(1.0)})
        assert worker.request({"op": "evaluate"}) == {"ok": True, "values": {}}
    finally:
        worker.close()


def test_a_str_cache_dir_is_a_path(tmp_path: Path) -> None:
    """#2171: a ``str`` cache_dir was kept as it was, and the map conversion
    failed on ``root / key`` as if roadgen had."""
    settings = cr_session.CommonRoadSettings(cache_dir=str(tmp_path))  # type: ignore[arg-type]
    assert settings.cache_dir == tmp_path
    assert isinstance(settings.cache_dir, Path)
    assert cr_session.CommonRoadSettings().cache_dir is None


def test_a_numpy_period_is_taken() -> None:
    settings = cr_session.CommonRoadSettings(period_s=np.float32(0.25))  # type: ignore[arg-type]
    assert settings.period_s == pytest.approx(0.25)


def test_the_settings_take_good_values() -> None:
    settings = cr_session.CommonRoadSettings(
        workers=1, dt=0.05, horizon_s=0.01, radius_m=1e-3
    )
    assert settings.worker_settings()["horizon_steps"] == 1


def test_the_timeouts_may_be_none_and_are_floats() -> None:
    """#1954: a worker is given wall-clock time, by default generous enough
    for TTR's 2 s a frame; ``None`` waits as long as it takes."""
    default = cr_session.CommonRoadSettings()
    assert default.request_timeout_s is not None
    assert default.request_timeout_s >= 60
    assert default.start_timeout_s is not None
    assert default.start_timeout_s >= default.request_timeout_s
    settings = cr_session.CommonRoadSettings(request_timeout_s=None, start_timeout_s=2)
    assert settings.request_timeout_s is None
    assert settings.start_timeout_s == 2.0 and type(settings.start_timeout_s) is float


def test_the_workers_may_be_any_integer() -> None:
    np = pytest.importorskip("numpy")
    settings = cr_session.CommonRoadSettings(workers=np.int64(2))
    assert settings.workers == 2 and type(settings.workers) is int


#: A worker that, the first time any is started (no marker file yet), exits
#: (3) on its first ``evaluate``; afterwards the stand-in.
_DIES_ONCE = textwrap.dedent(
    """
    import json, os, runpy, sys

    marker = sys.argv.pop(1)
    if os.path.exists(marker):
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
        sys.exit(0)
    for line in sys.stdin:
        op = json.loads(line)["op"]
        if op == "evaluate":
            open(marker, "w").close()
            sys.exit(3)
        sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s", "crime_hw_m"]}) + "\\n")
        sys.stdout.flush()
        if op == "close":
            break
    """
)


def test_a_dead_worker_is_not_reused(opendrive: str, tmp_path: Path) -> None:
    """Issue #1340: the next run on the map starts fresh workers."""
    script = tmp_path / "worker.py"
    script.write_text(_STAND_IN)
    dies = tmp_path / "dies_once.py"
    dies.write_text(_DIES_ONCE)
    log = tmp_path / "requests.jsonl"
    cr_session.configure_commonroad_metrics(
        command=(
            sys.executable,
            str(dies),
            str(tmp_path / "died"),
            str(script),
            str(log),
        ),
        cache_dir=tmp_path / "maps",
        workers=1,
    )
    world = _following(opendrive)
    frames = _recorded(world, [0.0])
    with pytest.raises(cr_worker.CommonRoadWorkerError, match=r"exited \(3\)"):
        evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
    # The failed pool is gone, not kept for the next run.
    assert cr_session._POOL.workers == []

    series = evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
    assert series[CRIME_TTC_S].values == [pytest.approx(2.55)]


def test_an_exited_pooled_worker_restarts_the_pool(
    opendrive: str, stand_in: Path
) -> None:
    world = _following(opendrive)
    frames = _recorded(world, [0.0])
    evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
    first = list(cr_session._POOL.workers)
    first[0]._process.kill()
    first[0]._process.wait()

    series = evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
    assert series[CRIME_TTC_S].values == [pytest.approx(2.55)]
    assert not any(worker in cr_session._POOL.workers for worker in first)
    # Every worker of the old pool was closed, the one alive too.
    assert not any(worker.running() for worker in first)
    assert [r["op"] for r in _requests(stand_in)].count("init") == 4


def test_a_worker_that_cannot_be_closed_does_not_mask_the_failure(
    opendrive: str, stand_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = _following(opendrive)
    frames = _recorded(world, [0.0])
    evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
    stuck, other = cr_session._POOL.workers
    close = stuck.close

    def cannot_close() -> None:
        raise BrokenPipeError("cannot close")

    def fails(*_: Any, **__: Any) -> Any:
        raise cr_worker.CommonRoadWorkerError("the worker failed: boom")

    monkeypatch.setattr(stuck, "close", cannot_close)
    monkeypatch.setattr(other, "evaluate", fails)
    monkeypatch.setattr(stuck, "evaluate", fails)
    try:
        with pytest.raises(cr_worker.CommonRoadWorkerError, match="boom"):
            evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
        # The other worker was still closed, and the pool reset.
        assert not other.running()
        assert cr_session._POOL.workers == []
    finally:
        close()


#: A worker that, the first time any is started, exits before its ``init``;
#: the others are the stand-in.
_ONE_FAILS_TO_START = textwrap.dedent(
    """
    import os, runpy, sys

    marker = sys.argv.pop(1)
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
        sys.exit(0)
    sys.exit(4)
    """
)


def test_the_workers_started_are_closed_when_one_cannot_start(
    opendrive: str, tmp_path: Path
) -> None:
    script = tmp_path / "worker.py"
    script.write_text(_STAND_IN)
    fails = tmp_path / "one_fails.py"
    fails.write_text(_ONE_FAILS_TO_START)
    log = tmp_path / "requests.jsonl"
    cr_session.configure_commonroad_metrics(
        command=(
            sys.executable,
            str(fails),
            str(tmp_path / "failed"),
            str(script),
            str(log),
        ),
        cache_dir=tmp_path / "maps",
        workers=3,
    )
    world = _following(opendrive)
    with pytest.raises(cr_worker.CommonRoadWorkerError, match=r"exited \(4\)"):
        evaluate_metrics(_recorded(world, [0.0]), world.get_map(), [CRIME_TTC_S])
    assert cr_session._POOL.workers == []
    ops = [r["op"] for r in _requests(log)]
    # The two that started were asked to exit.
    assert ops.count("init") == 2 and ops.count("close") == 2


def test_the_worker_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(
        cr_worker.WORKER_ENV, "my-python -m commonroad_metrics --x 'a b'"
    )
    assert cr_worker.worker_command() == [
        "my-python",
        "-m",
        "commonroad_metrics",
        "--x",
        "a b",
    ]
    monkeypatch.delenv(cr_worker.WORKER_ENV)
    script = tmp_path / cr_worker.WORKER_SCRIPT
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert cr_worker.worker_command() == [str(script)]
    # Neither: the checkout's project, run with uv -- or nothing.
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(
        cr_worker.CommonRoadWorkerError, match="commonroad-metrics-worker"
    ):
        cr_worker.worker_command()


def test_the_checkout_s_project_is_found() -> None:
    assert cr_worker._checkout_project() == REPOSITORY / "commonroad_metrics"


# ---------------------------------------------------------------------------
# The real worker, when its environment is there
# ---------------------------------------------------------------------------


def _real_worker() -> Optional[list[str]]:
    configured = os.environ.get(cr_worker.WORKER_ENV)
    if configured:
        return cr_worker.worker_command()
    script = (
        REPOSITORY / "commonroad_metrics" / ".venv" / "bin" / cr_worker.WORKER_SCRIPT
    )
    return [str(script)] if script.is_file() else None


@pytest.mark.slow
def test_crime_and_reach_through_the_real_worker(
    opendrive: str, tmp_path: Path
) -> None:
    command = _real_worker()
    if command is None:
        reason = (
            "the commonroad_metrics environment is not there "
            "(`uv sync` in commonroad_metrics/, or $" + cr_worker.WORKER_ENV + ")"
        )
        # CI's slow-tests job installs the worker: this is the only end-to-end
        # test of its protocol, which a workflow change must not drop by
        # skipping it unnoticed. CommonRoad's wheels are for x86_64 only, so
        # an aarch64 runner (test-arm64's slow tests) still skips.
        if os.environ.get("CI") and platform.machine() == "x86_64":
            pytest.fail(reason + " on CI, where the slow-tests job installs it")
        pytest.skip(reason)
    cr_session.configure_commonroad_metrics(
        command=tuple(command), cache_dir=tmp_path / "maps", workers=2
    )
    world = _following(opendrive)
    keys = [
        CRIME_TTC_S,
        CRIME_HW_M,
        CRIME_BTN,
        CRIME_TTR_S,
        CRIME_WTTR_S,
        REACH_DRIVABLE_AREA_M2,
    ]
    series = evaluate_metrics(_recorded(world, [0.0, 0.1, 0.2]), world.get_map(), keys)

    assert series[CRIME_TTC_S].values == [pytest.approx(2.55, abs=0.05)] * 3
    assert series[CRIME_HW_M].values == [pytest.approx(25.5, abs=0.1)] * 3
    assert all(v is not None and v > 0.0 for v in series[REACH_DRIVABLE_AREA_M2].values)
    # 1.96 m/s^2 to brake of CriMe's 11.5.
    assert series[CRIME_BTN].values == [pytest.approx(0.17, abs=0.01)] * 3
    # Time to react, but less than until they would meet.
    assert all(v is not None and 0.0 < v < 2.55 for v in series[CRIME_WTTR_S].values)
    # TTR, every 0.5 s: once in these 0.2 s; no later than WTTR.
    assert series[CRIME_TTR_S].times == [0.0]
    ttr = series[CRIME_TTR_S].values[0]
    assert ttr is not None and 0.0 < ttr <= series[CRIME_WTTR_S].values[0]  # type: ignore[operator]
    for condition in (
        MetricCondition(CRIME_TTC_S, ComparisonRule.LESS_THAN, 3.0, label="ttc"),
        MetricCondition(CRIME_HW_M, ComparisonRule.LESS_THAN, 30.0, label="hw"),
    ):
        metric = series[condition.metric]
        assert condition.judge(metric.times, metric.values) is not None


# ---------------------------------------------------------------------------
# Turning the heavy metrics off
# ---------------------------------------------------------------------------


def test_the_heavy_metrics_are_on_unless_the_environment_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cr_session.HEAVY_METRICS == {CRIME_TTR_S}
    monkeypatch.delenv(cr_session.HEAVY_METRICS_ENV, raising=False)
    assert cr_session.CommonRoadSettings().heavy_metrics
    for off in ("0", "false", "OFF", "no"):
        monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, off)
        settings = cr_session.CommonRoadSettings()
        assert not settings.heavy_metrics
        assert not settings.evaluates(CRIME_TTR_S)
        assert settings.evaluates(CRIME_WTTR_S)
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "1")
    assert cr_session.CommonRoadSettings().evaluates(CRIME_TTR_S)


@pytest.mark.parametrize("value", ["false", "", 0, 1, 0.0, np.array([True])])
def test_heavy_metrics_must_be_a_bool(value: Any) -> None:
    """#2266: ``"false"`` is truthy, so TTR still ran."""
    with pytest.raises(ValueError) as error:
        cr_session.CommonRoadSettings(heavy_metrics=value)
    assert str(error.value) == f"heavy_metrics must be a bool, got {value!r}"


def test_heavy_metrics_takes_a_bool_and_null_is_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0")
    cases: list[tuple[Any, bool]] = [
        (True, True),
        (False, False),
        (None, False),
        (np.bool_(True), True),
        (np.bool_(False), False),
    ]
    for value, expected in cases:
        settings = cr_session.CommonRoadSettings(heavy_metrics=value)
        assert settings.heavy_metrics is expected


def test_the_heavy_metrics_settings_are_heavy_metrics_reexported() -> None:
    # Moved to the checked heavy_metrics (#1689); session keeps the names.
    for name in (
        "DEFAULT_METRIC_PERIODS_S",
        "HEAVY_METRICS",
        "HEAVY_METRICS_DECIDED_ENV",
        "HEAVY_METRICS_ENV",
        "_check_period",
        "_heavy_metrics_default",
        "_heavy_metrics_from_user",
        "_heavy_metrics_on",
        "evaluates",
    ):
        assert getattr(cr_session, name) is getattr(heavy_metrics, name), name
    assert heavy_metrics.HEAVY_METRICS_ENV == "AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS"
    assert heavy_metrics.HEAVY_METRICS_DECIDED_ENV == (
        "AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS_DECIDED"
    )


def test_heavy_metrics_holds_the_key_metrics_defines() -> None:
    # heavy_metrics imports the key from metrics, which the library check
    # reads through the module (#1693; #1689 wrote it out).
    assert heavy_metrics.CRIME_TTR_S is metrics.CRIME_TTR_S
    assert heavy_metrics.HEAVY_METRICS == frozenset({metrics.CRIME_TTR_S})
    assert isinstance(heavy_metrics.HEAVY_METRICS, frozenset)
    assert heavy_metrics.HEAVY_METRICS <= set(metrics.COMMONROAD_METRICS)
    assert heavy_metrics.DEFAULT_METRIC_PERIODS_S == {metrics.CRIME_TTR_S: 0.5}


@pytest.mark.parametrize(
    ("value", "on"),
    [
        (None, True),
        ("", True),
        ("   ", True),
        ("1", True),
        ("true", True),
        ("on", True),
        ("anything", True),
        ("0", False),
        (" 0 ", False),
        ("false", False),
        ("False", False),
        ("OFF", False),
        ("no", False),
        ("No\n", False),
    ],
)
def test_heavy_metrics_on_reads_an_environment_value(
    value: Optional[str], on: bool
) -> None:
    assert heavy_metrics._heavy_metrics_on(value) is on


@pytest.mark.parametrize(
    ("user", "decided", "on"),
    [
        (None, None, True),
        ("0", None, False),
        ("1", None, True),
        # The scenario command's decision wins over the user's variable.
        ("0", "1", True),
        ("1", "0", False),
        (None, "off", False),
        # A blank decision is no decision: the user's variable says.
        ("0", "", False),
        ("0", "  ", False),
        ("1", " ", True),
    ],
)
def test_heavy_metrics_default_reads_the_decision_then_the_user(
    monkeypatch: pytest.MonkeyPatch,
    user: Optional[str],
    decided: Optional[str],
    on: bool,
) -> None:
    for name, value in (
        (heavy_metrics.HEAVY_METRICS_ENV, user),
        (heavy_metrics.HEAVY_METRICS_DECIDED_ENV, decided),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert heavy_metrics._heavy_metrics_from_user() is (user not in ("0",))
    assert heavy_metrics._heavy_metrics_default() is on
    assert cr_session.CommonRoadSettings().heavy_metrics is on


@pytest.mark.parametrize("heavy", [True, False])
def test_evaluates_leaves_out_only_a_heavy_metric_when_they_are_off(
    heavy: bool,
) -> None:
    settings = cr_session.CommonRoadSettings(heavy_metrics=heavy)
    for key in metrics.COMMONROAD_METRICS:
        expected = heavy or key != CRIME_TTR_S
        assert heavy_metrics.evaluates(heavy, key) is expected, key
        assert settings.evaluates(key) is expected, key


@pytest.mark.parametrize(
    ("period", "message"),
    [
        (0.0, "p must be positive and finite, got 0.0"),
        (-1.0, "p must be positive and finite, got -1.0"),
        (math.inf, "p must be positive and finite, got inf"),
        (math.nan, "p must be positive and finite, got nan"),
        (10**400, "p must be positive and finite, got 1"),
        (True, "p must be positive and finite, got True"),
        (np.bool_(True), "p must be positive and finite, got "),
        ("0.5", "p must be positive and finite, got '0.5'"),
        (None, "p must be positive and finite, got None"),
    ],
)
def test_check_period_refuses_a_period_not_positive_and_finite(
    period: float, message: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        heavy_metrics._check_period("p", period)
    heavy_metrics._check_period("p", 0.5)
    heavy_metrics._check_period("p", 1)


def test_a_condition_on_a_heavy_metric_turned_off_is_not_judged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.conditions import ScenarioResult

    from .test_metrics import _hit_at_two, _judged_run

    # Workers that cannot start: the run fails if they are asked for.
    cr_session.configure_commonroad_metrics(
        command=(str(tmp_path / "no-such-worker"),),
        cache_dir=tmp_path / "maps",
        heavy_metrics=False,
    )
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    with caplog.at_level(logging.WARNING):
        result = _judged_run(
            MetricCondition(CRIME_TTR_S, ComparisonRule.LESS_THAN, 1.0, label="ttr"),
            result=passed,
            worlds=_hit_at_two(),
            ended_by_condition=True,
        )
    assert result.passed
    assert "crime_ttr_s is a heavy metric, and the heavy metrics are off" in caplog.text


def test_metrics_heavy_turns_them_off_for_the_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    monkeypatch.delenv(cr_session.HEAVY_METRICS_ENV, raising=False)
    assert not apply_metrics(OmegaConf.create({"metrics": {"heavy": False}}))
    assert not cr_session.commonroad_settings().heavy_metrics
    # Carried to the runs' own processes, the user's variable left unset.
    assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == "0"
    assert cr_session.HEAVY_METRICS_ENV not in os.environ
    assert not cr_session.CommonRoadSettings().heavy_metrics
    # On when no config sets it and neither did the user: the "0" above is
    # the last run's, not the environment's.
    assert apply_metrics(OmegaConf.create({}))
    assert cr_session.commonroad_settings().heavy_metrics
    assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == "1"
    assert cr_session.HEAVY_METRICS_ENV not in os.environ


@pytest.mark.parametrize("env", [None, "0", "1"])
def test_one_runs_metrics_heavy_does_not_carry_over_to_the_next(
    monkeypatch: pytest.MonkeyPatch, env: Optional[str]
) -> None:
    """Hydra's --multirun runs its cases in one process, one apply_metrics each."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    if env is None:
        monkeypatch.delenv(cr_session.HEAVY_METRICS_ENV, raising=False)
    else:
        monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, env)
    from_env = env != "0"
    for heavy in (True, False, True):
        assert apply_metrics(OmegaConf.create({"metrics": {"heavy": heavy}})) is heavy
        assert apply_metrics(OmegaConf.create({"metrics": {"heavy": None}})) is from_env
        assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == (
            "1" if from_env else "0"
        )
        assert os.environ.get(cr_session.HEAVY_METRICS_ENV) == env


@pytest.mark.parametrize(
    "cfg", [{}, {"metrics": {}}, {"metrics": {"heavy": None}}, {"metrics": None}]
)
def test_the_environment_decides_when_no_config_sets_metrics_heavy(
    monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any]
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0")
    assert not apply_metrics(OmegaConf.create(cfg))
    assert not cr_session.commonroad_settings().heavy_metrics
    assert not cr_session.commonroad_settings().evaluates(CRIME_TTR_S)
    assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == "0"

    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "1")
    assert apply_metrics(OmegaConf.create(cfg))
    assert cr_session.commonroad_settings().heavy_metrics


@pytest.mark.parametrize(("env", "heavy"), [("0", True), ("1", False), ("", False)])
def test_metrics_heavy_set_in_a_config_overrides_the_environment(
    monkeypatch: pytest.MonkeyPatch, env: str, heavy: bool
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, env)
    # The first config that sets it, past one that leaves it to the environment.
    cfgs = [
        OmegaConf.create({"metrics": {"heavy": None}}),
        OmegaConf.create({"metrics": {"heavy": heavy}}),
        OmegaConf.create({"metrics": {"heavy": not heavy}}),
    ]
    assert apply_metrics(*cfgs) is heavy
    assert cr_session.commonroad_settings().heavy_metrics is heavy
    assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == ("1" if heavy else "0")
    assert os.environ[cr_session.HEAVY_METRICS_ENV] == env


@pytest.mark.parametrize("value", ["1", "0"])
def test_a_value_the_user_sets_equal_to_the_last_decision_is_honoured(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """The user's variable is the user's, even when it reads what an earlier
    run decided (#1164)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    heavy = value == "1"
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "1" if not heavy else "0")
    # An earlier run decides `value`, overriding the user's opposite one.
    assert apply_metrics(OmegaConf.create({"metrics": {"heavy": heavy}})) is heavy
    # The user (a test's monkeypatch, an embedding runner) now sets `value`.
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, value)
    assert apply_metrics(OmegaConf.create({"metrics": {"heavy": None}})) is heavy
    assert cr_session.commonroad_settings().heavy_metrics is heavy
    assert os.environ[cr_session.HEAVY_METRICS_ENV] == value


def test_the_runs_one_after_another_of_issue_1164(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    def cfg(heavy: Optional[bool]) -> Any:
        return OmegaConf.create({"metrics": {"heavy": heavy}})

    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0")
    assert apply_metrics(cfg(True))
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "1")
    assert apply_metrics(cfg(None))
    monkeypatch.delenv(cr_session.HEAVY_METRICS_ENV)
    assert not apply_metrics(cfg(False))
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0")
    assert not apply_metrics(cfg(None))


def test_the_runs_own_processes_follow_the_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process the run starts reads what it decided, not the user's variable."""
    import subprocess

    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "1")
    probe = (
        "from autoware_carla_scenario.commonroad.session import CommonRoadSettings;"
        "print(CommonRoadSettings().heavy_metrics)"
    )
    for heavy in (False, True):
        apply_metrics(OmegaConf.create({"metrics": {"heavy": heavy}}))
        out = subprocess.run(  # noqa: S603
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == str(heavy)


def test_the_decision_is_carried_to_the_slurm_jobs() -> None:
    from autoware_carla_scenario.slurm.settings import (
        DEFAULT_ENV_PASSTHROUGH,
        snapshot_environment,
    )

    env = {cr_session.HEAVY_METRICS_DECIDED_ENV: "0", cr_session.HEAVY_METRICS_ENV: "1"}
    assert snapshot_environment(DEFAULT_ENV_PASSTHROUGH, env) == env


def test_a_slurm_task_follows_the_batchs_decision_not_its_own_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task runs only some of the batch's cases: the one that sets
    ``metrics.heavy`` may be another task's, and the task still runs with the
    decision the submitter made for the whole batch."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm.worker import _apply_metrics

    monkeypatch.delenv(cr_session.HEAVY_METRICS_ENV, raising=False)
    unset = OmegaConf.create({"metrics": {"heavy": None}})
    off = OmegaConf.create({"metrics": {"heavy": False}})
    # The submitter: the batch's second case turns them off.
    assert not run.apply_metrics(unset, off)
    snapshot = os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV]
    assert snapshot == "0"
    # A task with only the first case, on a node whose process starts with
    # them on, and the snapshot in its environment.
    cr_session.configure_commonroad_metrics(heavy_metrics=True)
    assert not _apply_metrics(run, [unset])
    assert not cr_session.commonroad_settings().heavy_metrics
    assert cr_session.HEAVY_METRICS_ENV not in os.environ
    # A snapshot without the decision: the task decides from its cases.
    monkeypatch.delenv(cr_session.HEAVY_METRICS_DECIDED_ENV)
    assert _apply_metrics(run, [unset])
    assert cr_session.commonroad_settings().heavy_metrics


def _shipped_config(overrides: list[str]) -> Any:
    from hydra import compose, initialize_config_dir

    from autoware_carla_scenario.examples import conf as conf_package

    conf_dir = str(Path(conf_package.__file__).parent.resolve())
    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        return compose(config_name="config", overrides=overrides)


def test_the_shipped_config_leaves_the_heavy_metrics_to_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.examples.run import apply_metrics

    cfg = _shipped_config([])
    assert cfg.metrics.heavy is None
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0")
    assert not apply_metrics(cfg)
    assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == "0"
    monkeypatch.delenv(cr_session.HEAVY_METRICS_ENV)
    assert apply_metrics(cfg)

    # The command line still overrides it, either way (no `+`: the key exists).
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0")
    assert apply_metrics(_shipped_config(["metrics.heavy=true"]))
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "1")
    assert not apply_metrics(_shipped_config(["metrics.heavy=false"]))


def test_a_version_reads_ascii_digits_only() -> None:
    """#1612: ``"²".isdigit()`` is true but ``int("²")`` raises."""
    from autoware_carla_scenario.commonroad.map import _version

    assert _version("2.1rc3") == (2, 13)
    assert _version("2².1") == (2, 1)


#: A worker that answers its ``init`` ok unless told otherwise, and then each
#: request with the line it was given (``sys.argv[2]``).  With ``init`` as
#: ``sys.argv[1]``, it answers its ``init`` with that line too.
_ANSWERS_OUT_OF_PROTOCOL = textwrap.dedent(
    """
    import json, sys

    when, answer = sys.argv[1], sys.argv[2]
    for line in sys.stdin:
        op = json.loads(line)["op"]
        if op == "close":
            break
        if op == "init" and when != "init":
            sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s", "crime_hw_m"]}) + "\\n")
        else:
            sys.stdout.write(answer + "\\n")
        sys.stdout.flush()
    """
)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ("Loading CommonRoad...", "not with JSON: 'Loading CommonRoad...'"),
        ("{not json", "not with JSON: '{not json'"),
        ('["ok", true]', """not with a JSON object: '["ok", true]'"""),
        ('"ok"', """not with a JSON object: '"ok"'"""),
        ("1", "not with a JSON object: '1'"),
        ("null", "not with a JSON object: 'null'"),
    ],
)
def test_an_answer_out_of_protocol_is_a_worker_error(
    tmp_path: Path, answer: str, message: str
) -> None:
    """#1636: a line that is not a JSON object raises CommonRoadWorkerError,
    not JSONDecodeError or AttributeError."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script), "evaluate", answer], tmp_path / "map.xml"
    )
    try:
        with pytest.raises(cr_worker.CommonRoadWorkerError) as raised:
            worker.evaluate([CRIME_TTC_S], {}, [])
        assert "'evaluate' out of protocol" in str(raised.value)
        assert message in str(raised.value)
    finally:
        worker.close()
    assert not worker.running()


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (
            {"ok": True, "values": {CRIME_TTC_S: "n/a"}},
            """values['crime_ttc_s'] must be a number or null, got '"n/a"'""",
        ),
        (
            {"ok": True, "values": {CRIME_TTC_S: True}},
            "values['crime_ttc_s'] must be a number or null, got 'true'",
        ),
        (
            {"ok": True, "values": {CRIME_TTC_S: [1.0]}},
            "values['crime_ttc_s'] must be a number or null, got '[1.0]'",
        ),
        (
            {"ok": True, "values": [1.0]},
            "values must be an object of measure -> number, got '[1.0]'",
        ),
        (
            {"ok": True, "values": {}, "errors": "boom"},
            """errors must be an object of measure -> error, got '"boom"'""",
        ),
    ],
)
def test_a_malformed_answer_is_a_worker_error(
    tmp_path: Path, answer: dict[str, Any], message: str
) -> None:
    """#2171: a value that is not a number, or values or errors that are not
    objects, raised a bare ValueError or TypeError from float() or dict()."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script), "evaluate", json.dumps(answer)],
        tmp_path / "map.xml",
    )
    try:
        with pytest.raises(cr_worker.CommonRoadWorkerError) as raised:
            worker.evaluate([CRIME_TTC_S], {}, [])
    finally:
        worker.close()
    assert "answered 'evaluate' out of protocol: " in str(raised.value)
    assert message in str(raised.value)


@pytest.mark.parametrize("measures", ['"crime_ttc_s"', "[1]", "{}"])
def test_a_malformed_init_answer_is_a_worker_error(
    tmp_path: Path, measures: str
) -> None:
    """#2171: ``list("crime_ttc_s")`` made one measure of each letter."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    answer = '{"ok": true, "measures": %s}' % measures
    with pytest.raises(
        cr_worker.CommonRoadWorkerError,
        match=re.escape("answered 'init' out of protocol: measures must be"),
    ):
        cr_worker.CommonRoadWorker(
            [sys.executable, str(script), "init", answer], tmp_path / "map.xml"
        )


def test_an_answer_out_of_protocol_is_quoted_cut_short(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script), "evaluate", "x" * 5000], tmp_path / "map.xml"
    )
    try:
        with pytest.raises(cr_worker.CommonRoadWorkerError) as raised:
            worker.evaluate([CRIME_TTC_S], {}, [])
    finally:
        worker.close()
    assert "'" + "x" * cr_worker._EXCERPT_CHARS + "...'" in str(raised.value)
    assert "x" * (cr_worker._EXCERPT_CHARS + 1) not in str(raised.value)


def test_a_worker_answering_its_init_out_of_protocol_is_not_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    started: list[Any] = []
    popen = cr_worker.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> Any:
        process = popen(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(cr_worker.subprocess, "Popen", recording_popen)
    with pytest.raises(cr_worker.CommonRoadWorkerError, match="'init' out of"):
        cr_worker.CommonRoadWorker(
            [sys.executable, str(script), "init", "a banner"], tmp_path / "map.xml"
        )
    (process,) = started
    assert process.poll() is not None


#: A worker that answers each request after a moment, naming the request's
#: ``n``: what tells one thread's answer from another's.
_ECHOES_SLOWLY = textwrap.dedent(
    """
    import json, sys, time

    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "close":
            break
        if request["op"] == "init":
            answer = {"ok": True, "measures": ["crime_ttc_s"]}
        else:
            time.sleep(0.01)
            answer = {"ok": True, "n": request["n"]}
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
    """
)


def test_requests_from_two_threads_each_get_their_own_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2323: the write and the read were under separate locks, so a thread
    could write its request between another's write and read, and the two
    read each other's answers."""
    import threading

    worker, process = _started_worker(tmp_path, monkeypatch, _ECHOES_SLOWLY)
    wrong: list[tuple[int, Any]] = []
    errors: list[BaseException] = []

    def ask(first: int) -> None:
        try:
            for n in range(first, first + 10):
                answer = worker.request({"op": "echo", "n": n}, timeout=10.0)
                if answer.get("n") != n:
                    wrong.append((n, answer.get("n")))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=ask, args=(k * 100,)) for k in range(3)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30.0)
        assert not any(thread.is_alive() for thread in threads)
        assert not errors, errors
        assert wrong == []
    finally:
        worker.close()
        _kill(process)


#: A worker that answers its ``init`` and then neither reads nor answers
#: anything more, as one deep in a long (or deadlocked) evaluation would.
_STUCK = textwrap.dedent(
    """
    import json, sys, time

    json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s", "crime_hw_m"]}) + "\\n")
    sys.stdout.flush()
    while True:
        time.sleep(60)
    """
)

#: A worker that answers its ``init`` and exits at the end of its input,
#: answering nothing else (not even ``close``).
_EXITS_AT_EOF = textwrap.dedent(
    """
    import json, sys

    json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s", "crime_hw_m"]}) + "\\n")
    sys.stdout.flush()
    for line in sys.stdin:
        pass
    """
)


def _closed_within(worker: cr_worker.CommonRoadWorker, seconds: float) -> float:
    """How long ``worker.close()`` took; fails if it took over *seconds*,
    without waiting for it longer than that."""
    import threading
    import time

    errors: list[BaseException] = []

    def close() -> None:
        try:
            worker.close()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    start = time.monotonic()
    closing = threading.Thread(target=close, daemon=True)
    closing.start()
    closing.join(seconds)
    took = time.monotonic() - start
    assert not closing.is_alive(), f"close() still blocked after {seconds} s"
    assert not errors, errors
    return took


def _started_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> tuple[cr_worker.CommonRoadWorker, Any]:
    """A worker running *source*, and its process."""
    script = tmp_path / "worker.py"
    script.write_text(source)
    started: list[Any] = []
    popen = cr_worker.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> Any:
        process = popen(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(cr_worker.subprocess, "Popen", recording_popen)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml"
    )
    (process,) = started
    return worker, process


def _kill(process: Any) -> None:
    """Make sure the test leaves *process* (one it started) not running."""
    if process.poll() is None:
        process.kill()
        process.wait()


def test_a_stuck_worker_is_killed_by_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1775: close() does not wait for an answer a busy worker never gives;
    the worker is killed once the close timeout is up."""
    worker, process = _started_worker(tmp_path, monkeypatch, _STUCK)
    try:
        took = _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10)
        assert took >= cr_worker._CLOSE_TIMEOUT_S - 0.5
        assert process.poll() is not None
        assert not worker.running()
        # Closing it again does nothing more.
        assert _closed_within(worker, 5) < 1
    finally:
        _kill(process)


def test_a_worker_exiting_at_the_end_of_its_input_closes_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, process = _started_worker(tmp_path, monkeypatch, _EXITS_AT_EOF)
    try:
        assert _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10) < (
            cr_worker._CLOSE_TIMEOUT_S
        )
        assert process.returncode == 0
    finally:
        _kill(process)


def test_a_worker_exiting_on_close_closes_at_once_and_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, process = _started_worker(
        tmp_path,
        monkeypatch,
        _ANSWERS_OUT_OF_PROTOCOL.replace(
            "when, answer = sys.argv[1], sys.argv[2]", "when, answer = 'never', ''"
        ),
    )
    try:
        assert _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10) < (
            cr_worker._CLOSE_TIMEOUT_S
        )
        assert process.returncode == 0
        assert _closed_within(worker, 5) < 1
    finally:
        _kill(process)


def test_closing_a_worker_that_has_exited_is_fine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, process = _started_worker(tmp_path, monkeypatch, _STUCK)
    try:
        process.kill()
        process.wait()
        assert _closed_within(worker, 5) < 1
        assert not worker.running()
        with pytest.raises(cr_worker.CommonRoadWorkerError, match="has exited"):
            worker.evaluate([CRIME_TTC_S], {}, [])
    finally:
        _kill(process)


# ---------------------------------------------------------------------------
# Interrupts, and workers under a wrapper (#1780)
# ---------------------------------------------------------------------------

#: A worker run by :data:`_WRAPPER`: it answers its ``init``, having written
#: its pid to ``sys.argv[1]``, and then ignores the end of its input and
#: sleeps, as a worker deep in an evaluation would.
_IGNORES_EOF = textwrap.dedent(
    """
    import json, os, sys, time

    json.loads(sys.stdin.readline())
    with open(sys.argv[1] + ".tmp", "w") as f:
        f.write(str(os.getpid()))
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s", "crime_hw_m"]}) + "\\n")
    sys.stdout.flush()
    for line in sys.stdin:
        pass
    while True:
        time.sleep(60)
    """
)

#: A wrapper that, as ``uv run`` does, runs the worker as its child and waits
#: for it: killing the wrapper alone leaves the worker running.
_WRAPPER = textwrap.dedent(
    """
    import subprocess, sys

    sys.exit(subprocess.call([sys.executable] + sys.argv[1:]))
    """
)

#: A worker that reads its requests and answers none, ``init`` included,
#: exiting at the end of its input.
_NEVER_ANSWERS = textwrap.dedent(
    """
    import sys

    for line in sys.stdin:
        pass
    """
)


def _gone(pid: int) -> bool:
    """Whether *pid* no longer runs (a zombie waiting for its reaper does
    not)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


def _eventually(check: Any, seconds: float) -> bool:
    """Whether *check()* holds within *seconds*."""
    import time

    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _kill_pid_running(pid: int, script: Path) -> None:
    """Kill *pid* if it still runs *script* (a process the test started)."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return
    if str(script).encode() in cmdline:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _bounded(call: Any, seconds: float) -> tuple[Optional[BaseException], float]:
    """Run *call()* in a thread: what it raised, if anything, and how long it
    took; fails if it is still running after *seconds*, without waiting
    longer."""
    import threading
    import time

    raised: list[BaseException] = []

    def run() -> None:
        try:
            call()
        except BaseException as exc:  # noqa: BLE001
            raised.append(exc)

    start = time.monotonic()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    took = time.monotonic() - start
    assert not thread.is_alive(), f"still running after {seconds} s"
    return (raised[0] if raised else None), took


def _recording_popen(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The processes the workers start from now on."""
    started: list[Any] = []
    popen = cr_worker.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> Any:
        process = popen(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(cr_worker.subprocess, "Popen", recording_popen)
    return started


def _wrapped_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[cr_worker.CommonRoadWorker, Any, int, Path]:
    """A worker run by :data:`_WRAPPER`, the wrapper's process, the worker's
    pid, and the worker's script."""
    child = tmp_path / "ignores_eof.py"
    child.write_text(_IGNORES_EOF)
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(_WRAPPER)
    pid_file = tmp_path / "worker.pid"
    started = _recording_popen(monkeypatch)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(wrapper), str(child), str(pid_file)],
        tmp_path / "map.xml",
    )
    (process,) = started
    return worker, process, int(pid_file.read_text()), child


def test_a_worker_runs_in_a_session_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, process = _started_worker(tmp_path, monkeypatch, _EXITS_AT_EOF)
    try:
        assert os.getsid(process.pid) == process.pid
        assert os.getpgid(process.pid) == process.pid
    finally:
        worker.close()
        _kill(process)


def test_close_kills_the_worker_under_a_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1780: the kill reaches the worker a ``uv run`` started, not
    only ``uv``."""
    worker, process, pid, child = _wrapped_worker(tmp_path, monkeypatch)
    try:
        _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10)
        assert process.poll() is not None
        assert _eventually(lambda: _gone(pid), 10), f"worker {pid} still runs"
    finally:
        _kill_pid_running(pid, child)
        _kill(process)


@pytest.mark.parametrize("crashed", [False, True])
def test_close_leaves_nothing_in_the_workers_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crashed: bool
) -> None:
    """Issue #4018: a worker that exits when closed, or that crashed before
    (as a pooled worker ``_workers_for`` closes may have), takes the rest of
    its process group with it -- a helper its command left running, which
    the guard, gone with the worker, no longer would."""
    script = tmp_path / "worker.py"
    script.write_text(_EXITS_AT_EOF)
    helper = tmp_path / "helper.py"
    helper.write_text("import time\ntime.sleep(300)\n")
    pid_file = tmp_path / "helper.pid"
    started = _recording_popen(monkeypatch)
    command = '"$1" "$2" </dev/null >/dev/null 2>&1 & echo $! > "$3"; exec "$1" "$4"'
    worker = cr_worker.CommonRoadWorker(
        [
            "sh",
            "-c",
            command,
            "sh",
            sys.executable,
            str(helper),
            str(pid_file),
            str(script),
        ],
        tmp_path / "map.xml",
    )
    (process,) = started
    pid = int(pid_file.read_text())
    try:
        assert os.getpgid(pid) == process.pid
        if crashed:
            # The guard's child: the worker the shell became.
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children")
            (child,) = children.read_text().split()
            os.kill(int(child), signal.SIGKILL)
            assert _eventually(lambda: not worker.running(), 10)
            assert not _gone(pid)
        assert _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10) < (
            cr_worker._CLOSE_TIMEOUT_S
        )
        # Exited at the end of its input, or killed.
        assert process.returncode == (-signal.SIGKILL if crashed else 0)
        assert _eventually(lambda: _gone(pid), 10), f"helper {pid} still runs"
    finally:
        _kill_pid_running(pid, helper)
        _kill(process)


#: A worker that writes its pid to *argv[1]*, answers its ``init``, and then
#: answers an ``evaluate`` of the ego with id 1 never (it touches
#: *argv[1]*``.evaluating`` and sleeps), and any other at once.
_STUCK_ON_EGO_1 = textwrap.dedent(
    """
    import json, os, sys, time

    with open(sys.argv[1], "w") as pid_file:
        pid_file.write(str(os.getpid()))
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "init":
            answer = {"ok": True, "measures": ["crime_ttc_s"]}
        elif request["op"] == "evaluate" and request["ego"].get("id") == 1:
            open(sys.argv[1] + ".evaluating", "w").close()
            while True:
                time.sleep(0.2)
        elif request["op"] == "evaluate":
            answer = {"ok": True, "values": {"crime_ttc_s": 1.0}, "errors": {}}
        else:
            break
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
    """
)

#: A sweep's case: starts a worker (*argv[1:]*, its command), prints its
#: process's pid, and, after what *argv[0]*'s mode asks for, evaluates a
#: frame the worker never answers.  ``fork`` forks a child that sleeps first
#: (printing its pid); ``fork-exit`` forks one that exits at once -- with
#: status 0 if it no longer holds the worker's lifeline -- and evaluates a
#: frame that is answered, printing the answer, before the stuck one.
_CASE = textwrap.dedent(
    """
    import os, sys, time
    from pathlib import Path

    from autoware_carla_scenario.commonroad.worker import CommonRoadWorker

    mode, command = sys.argv[1], sys.argv[2:]
    worker = CommonRoadWorker(command, Path("/nonexistent.xml"), {}, timeout=30)
    print(worker._process.pid, flush=True)
    if mode == "fork":
        child = os.fork()
        if child == 0:
            time.sleep(120)
            os._exit(0)
        print(child, flush=True)
    elif mode == "fork-exit":
        lifeline = worker._lifeline.fd
        child = os.fork()
        if child == 0:
            try:
                os.fstat(lifeline)
            except OSError:
                os._exit(0 if worker._lifeline.fd is None else 2)
            os._exit(1)
        _, status = os.waitpid(child, 0)
        print(os.waitstatus_to_exitcode(status), flush=True)
        values, _ = worker.evaluate(["crime_ttc_s"], {"id": 2}, [], timeout=30)
        print(values["crime_ttc_s"], flush=True)
    worker.evaluate(["crime_ttc_s"], {"id": 1}, [], timeout=120)
    """
)


def _case(
    tmp_path: Path, mode: str, wrapped: bool = False
) -> tuple[Any, int, int, Path]:
    """A case (:data:`_CASE`) in a session of its own, its worker stuck in an
    evaluation: the case's process, its worker's guard's pid, the worker's
    pid, and the worker's script."""
    import subprocess
    import time

    script = tmp_path / "worker.py"
    script.write_text(_STUCK_ON_EGO_1)
    case_script = tmp_path / "case.py"
    case_script.write_text(_CASE)
    pid_file = tmp_path / "worker.pid"
    command = [sys.executable, str(script), str(pid_file)]
    if wrapped:  # as under ``uv run``: the worker a grandchild
        wrapper = tmp_path / "wrapper.py"
        wrapper.write_text(_WRAPPER)
        command = [sys.executable, str(wrapper)] + command[1:]
    case = subprocess.Popen(
        [sys.executable, str(case_script), mode] + command,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert case.stdout is not None
    guard = int(case.stdout.readline())
    deadline = time.monotonic() + 30
    while not (tmp_path / "worker.pid.evaluating").exists() and mode != "fork-exit":
        assert time.monotonic() < deadline and case.poll() is None
        time.sleep(0.05)
    return case, guard, int(pid_file.read_text()), script


def _kill_case(case: Any) -> None:
    """Make sure the test leaves the case's process group not running."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(case.pid, signal.SIGKILL)
    case.wait()
    if case.stdout is not None:
        case.stdout.close()


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "under-uv"])
def test_a_stuck_worker_dies_with_a_case_killed_outright(
    tmp_path: Path, wrapped: bool
) -> None:
    """Issue #3861: a case killed with SIGKILL past its hard timeout (its
    process group, as ``sweeper/isolation.py`` does) takes its worker, stuck
    in an evaluation, with it -- the one a ``uv run`` started too."""
    case, guard, pid, script = _case(tmp_path, "stuck", wrapped)
    try:
        os.killpg(case.pid, signal.SIGKILL)
        case.wait()
        assert _eventually(lambda: _gone(pid), 5), f"worker {pid} still runs"
        assert _eventually(lambda: _gone(guard), 5), f"guard {guard} still runs"
    finally:
        _kill_case(case)
        _kill_pid_running(pid, script)
        _kill_pid_running(guard, script)


def test_a_forked_child_does_not_keep_a_dead_cases_worker(tmp_path: Path) -> None:
    """Issue #3861: a child the case forked with a worker running (a sweep
    forking its cases with a pool of workers) does not hold the worker's
    lifeline: the worker dies with the case, though the child lives on."""
    case, guard, pid, script = _case(tmp_path, "fork")
    assert case.stdout is not None
    child = int(case.stdout.readline())
    try:
        os.kill(case.pid, signal.SIGKILL)  # the case alone, not its child
        case.wait()
        assert not _gone(child)
        assert _eventually(lambda: _gone(pid), 5), f"worker {pid} still runs"
        assert _eventually(lambda: _gone(guard), 5), f"guard {guard} still runs"
    finally:
        _kill_case(case)  # its forked child too
        _kill_pid_running(pid, script)
        _kill_pid_running(guard, script)


def test_a_forked_child_leaves_a_live_cases_worker_running(tmp_path: Path) -> None:
    """Issue #3861: a forked child closes its copy of the worker's lifeline
    (and forgets it), and its exit does not stop the worker of the case,
    which lives on."""
    case, guard, pid, script = _case(tmp_path, "fork-exit")
    assert case.stdout is not None
    try:
        assert case.stdout.readline().strip() == "0"  # the child's status
        assert float(case.stdout.readline()) == 1.0  # answered after the fork
        assert not _gone(pid)
    finally:
        _kill_case(case)
        assert _eventually(lambda: _gone(pid), 5), f"worker {pid} still runs"
        _kill_pid_running(pid, script)
        _kill_pid_running(guard, script)


#: A worker that answers every request at once, and exits on ``close`` or at
#: the end of its input.
_ANSWERS_EVERYTHING = textwrap.dedent(
    """
    import json, sys

    for line in sys.stdin:
        op = json.loads(line)["op"]
        if op == "init":
            answer = {"ok": True, "measures": ["crime_ttc_s"]}
        elif op == "evaluate":
            answer = {"ok": True, "values": {"crime_ttc_s": 1.0}, "errors": {}}
        else:
            break
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
    """
)

#: A process that starts a worker (*argv[2:]*, its command) -- alone, or as
#: the pool of ``_workers_for`` -- and forks a child that, as *argv[1]*
#: says, closes it or asks ``_workers_for`` for the pool; once the child has
#: exited, it prints the child's status and the worker's answer to a frame.
_FORKS_A_CLOSING_CHILD = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path

    from autoware_carla_scenario.commonroad import session
    from autoware_carla_scenario.commonroad.worker import CommonRoadWorker

    mode, command = sys.argv[1], sys.argv[2:]
    if mode == "close":
        worker = CommonRoadWorker(command, Path("/nonexistent.xml"), {}, timeout=30)
    else:
        session.configure_commonroad_metrics(command=command, workers=1)
        session._converted = lambda carla_map: Path("/nonexistent.xml")
        (worker,) = session._workers_for(None)
    child = os.fork()
    if child == 0:
        if mode == "close":
            worker.close()
        else:
            session._workers_for(None)
        os._exit(0)
    _, status = os.waitpid(child, 0)
    print(os.waitstatus_to_exitcode(status), flush=True)
    values, _ = worker.evaluate(["crime_ttc_s"], {"id": 2}, [], timeout=30)
    print(values["crime_ttc_s"], flush=True)
    worker.close()
    """
)


@pytest.mark.parametrize("mode", ["close", "workers-for"])
def test_a_forked_child_closing_its_copy_leaves_the_worker_running(
    tmp_path: Path, mode: str
) -> None:
    """Issue #4018: a forked child (a sweep's case) that closes its copy of
    a worker -- itself, or through ``_workers_for``, which takes the worker
    for exited, as the child cannot wait for it -- kills nothing of the
    parent's worker, which answers on."""
    import subprocess

    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_EVERYTHING)
    forks = tmp_path / "forks.py"
    forks.write_text(_FORKS_A_CLOSING_CHILD)
    case = subprocess.Popen(
        [sys.executable, str(forks), mode, sys.executable, str(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = case.communicate(timeout=60)
        assert case.returncode == 0, err
        assert out.split() == ["0", "1.0"]
    finally:
        # The case's workers die with it (their lifeline).
        _kill_case(case)


def test_close_lets_go_of_the_lifeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #3861: the worker's lifeline is held until it is closed, and is
    no descriptor of the process from then on."""
    worker, process = _started_worker(tmp_path, monkeypatch, _EXITS_AT_EOF)
    try:
        fd = worker._lifeline.fd
        assert fd is not None
        os.fstat(fd)
        assert worker._lifeline in cr_worker._PARENT_ONLY
        worker.close()
        assert worker._lifeline.fd is None
        assert worker._lifeline not in cr_worker._PARENT_ONLY
        assert process.returncode == 0  # exited at the end of its input
        worker.close()  # twice does nothing more
    finally:
        _kill(process)


@pytest.mark.parametrize(
    ("exit_with", "status"),
    [("sys.exit(3)", "3"), ("os.kill(os.getpid(), signal.SIGTERM)", "-15")],
)
def test_the_guard_exits_with_the_workers_status(
    tmp_path: Path, exit_with: str, status: str
) -> None:
    """Issue #3861: the guard the worker runs under exits as the worker did,
    killed by its signal included, so an error names the worker's status."""
    script = tmp_path / "worker.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json, os, signal, sys

            json.loads(sys.stdin.readline())
            sys.stdout.write(json.dumps({{"ok": True, "measures": []}}) + "\\n")
            sys.stdout.flush()
            sys.stdin.readline()
            {exit_with}
            """
        )
    )
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml"
    )
    try:
        with pytest.raises(
            cr_worker.CommonRoadWorkerError,
            match=rf"exited \({re.escape(status)}\) without answering",
        ):
            worker.evaluate([CRIME_TTC_S], {}, [], timeout=30)
    finally:
        worker.close()


def test_the_guard_keeps_its_code_to_itself(tmp_path: Path) -> None:
    """Issue #3861: the guard's code reaches it through its environment, not
    its command line, and is taken out of the environment the worker
    inherits."""
    script = tmp_path / "worker.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json, os, sys

            json.loads(sys.stdin.readline())
            leaked = {cr_worker._GUARD_ENV!r} in os.environ
            sys.stdout.write(json.dumps({{"ok": True, "measures": [str(leaked)]}}) + "\\n")
            sys.stdout.flush()
            sys.stdin.readline()
            """
        )
    )
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml"
    )
    try:
        assert worker.measures == ["False"]
        cmdline = Path(f"/proc/{worker._process.pid}/cmdline").read_bytes()
        assert b"killpg" not in cmdline
        assert cr_worker._GUARD_STUB.encode() in cmdline
    finally:
        worker.close()


def test_a_worker_that_cannot_be_started_leaves_nothing_open(tmp_path: Path) -> None:
    """Issue #3861: a command the guard cannot start is reported as one that
    could not be started, and neither its pipes nor its lifeline are left
    open."""
    before = set(os.listdir("/proc/self/fd"))
    missing = str(tmp_path / "no-such-worker")
    with pytest.raises(
        cr_worker.CommonRoadWorkerError, match="could not start"
    ) as raised:
        cr_worker.CommonRoadWorker([missing], tmp_path / "map.xml")
    # The guard's error, rebuilt: its errno and file are not lost.
    cause = raised.value.__cause__
    assert isinstance(cause, FileNotFoundError)
    assert cause.filename == missing
    assert str(cause) in str(raised.value)
    import gc

    gc.collect()
    assert set(os.listdir("/proc/self/fd")) <= before


def test_close_returns_while_a_request_is_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1780: close() does not wait for the output a thread blocked in
    request() holds; that request raises once the worker is gone."""
    import threading

    worker, process, pid, child = _wrapped_worker(tmp_path, monkeypatch)
    raised: list[BaseException] = []

    def evaluate() -> None:
        try:
            worker.evaluate([CRIME_TTC_S], {}, [])
        except BaseException as exc:  # noqa: BLE001
            raised.append(exc)

    requesting = threading.Thread(target=evaluate, daemon=True)
    try:
        requesting.start()
        requesting.join(0.5)  # in request(), waiting for an answer
        _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10)
        requesting.join(10)
        assert not requesting.is_alive()
        assert len(raised) == 1
        assert isinstance(raised[0], cr_worker.CommonRoadWorkerError)
        assert _eventually(lambda: _gone(pid), 10), f"worker {pid} still runs"
        # Neither pipe is left open for the garbage collector.
        assert process.stdout.closed and process.stdin.closed
    finally:
        _kill_pid_running(pid, child)
        _kill(process)


def test_close_returns_while_a_request_is_blocked_writing(
    tmp_path: Path,
) -> None:
    """Issue #1780: a request blocked writing to a worker that reads nothing
    does not hold close() up; it raises once the worker is killed, its pipes
    closed (no ResourceWarning when the worker is collected)."""
    import gc
    import threading
    import warnings
    import weakref

    script = tmp_path / "worker.py"
    script.write_text(_STUCK)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml"
    )
    pid = worker._process.pid
    raised: list[BaseException] = []

    def evaluate(worker: cr_worker.CommonRoadWorker) -> None:
        try:
            # Far more than a pipe holds: the write blocks.
            worker.evaluate([CRIME_TTC_S], {}, [{"pad": "x" * 1_000_000}])
        except BaseException as exc:  # noqa: BLE001
            raised.append(exc)

    # The worker as an argument, not a closure's: the thread lets go of it.
    requesting = threading.Thread(target=evaluate, args=(worker,), daemon=True)
    try:
        requesting.start()
        requesting.join(0.5)  # blocked writing the request
        _closed_within(worker, cr_worker._CLOSE_TIMEOUT_S + 10)
        requesting.join(10)
        assert not requesting.is_alive()
        assert len(raised) == 1
        assert isinstance(raised[0], cr_worker.CommonRoadWorkerError)
        process = worker._process
        assert process.poll() is not None
        assert process.stdin is not None and process.stdin.closed
        assert process.stdout is not None and process.stdout.closed
        collected = weakref.ref(process)
        del process
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            del worker
            raised.clear()  # the error's traceback holds the worker
            gc.collect()
        assert collected() is None  # so its pipes would have warned
        assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    finally:
        _kill_pid_running(pid, script)


def test_an_interrupted_evaluation_closes_its_workers_at_once(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1780: an interrupt does not wait for the remaining frames; the
    stuck workers are closed together, within about one close timeout."""
    from concurrent.futures import FIRST_EXCEPTION

    script = tmp_path / "worker.py"
    script.write_text(_STUCK)
    cr_session.configure_commonroad_metrics(
        command=(sys.executable, str(script)),
        cache_dir=tmp_path / "maps",
        workers=3,
    )
    world = _following(opendrive)
    frames = _recorded(world, TIMES)
    carla_map = world.get_map()
    # Started before the interrupt is armed.
    started = _recording_popen(monkeypatch)
    cr_session._workers_for(carla_map)
    real_wait = cr_session.wait

    def interrupted(fs: Any, timeout: Any = None, return_when: Any = None) -> Any:
        if return_when == FIRST_EXCEPTION:
            # Each share is blocked in its first request by now.
            real_wait(fs, timeout=1.0, return_when=FIRST_EXCEPTION)
            raise KeyboardInterrupt
        return real_wait(fs, timeout=timeout)

    monkeypatch.setattr(cr_session, "wait", interrupted)
    try:
        raised, took = _bounded(
            lambda: cr_session.evaluate_commonroad(frames, carla_map, [CRIME_TTC_S]),
            cr_worker._CLOSE_TIMEOUT_S * 3 + 10,
        )
        assert isinstance(raised, KeyboardInterrupt)
        assert len(started) == 3
        assert all(process.poll() is not None for process in started)
        assert cr_session._POOL.workers == []
        # One close timeout for all three, not one each.
        assert took < cr_worker._CLOSE_TIMEOUT_S * 2
    finally:
        for process in started:
            _kill(process)


def test_an_interrupt_while_starting_closes_the_workers_started(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1780: workers that are still waiting for their ``init`` answer
    when an interrupt comes are closed, not left to the end of the run."""
    script = tmp_path / "worker.py"
    script.write_text(_NEVER_ANSWERS)
    cr_session.configure_commonroad_metrics(
        command=(sys.executable, str(script)),
        cache_dir=tmp_path / "maps",
        workers=2,
    )
    world = _following(opendrive)
    started = _recording_popen(monkeypatch)
    real_wait = cr_session.wait

    def interrupted(fs: Any, timeout: Any = None, return_when: Any = None) -> Any:
        if timeout is None and return_when is None:
            _eventually(lambda: len(started) == 2, 30)
            real_wait(fs, timeout=0.5)  # each is waiting for its answer
            raise KeyboardInterrupt
        return real_wait(fs, timeout=timeout)

    monkeypatch.setattr(cr_session, "wait", interrupted)
    try:
        raised, _ = _bounded(
            lambda: cr_session.evaluate_commonroad(
                _recorded(world, [0.0]), world.get_map(), [CRIME_TTC_S]
            ),
            cr_worker._CLOSE_TIMEOUT_S * 2 + 30,
        )
        assert isinstance(raised, KeyboardInterrupt)
        assert len(started) == 2
        assert _eventually(
            lambda: all(process.poll() is not None for process in started), 10
        )
        assert cr_session._POOL.workers == []
    finally:
        for process in started:
            _kill(process)


def test_a_worker_answering_out_of_protocol_is_not_reused(
    opendrive: str, tmp_path: Path
) -> None:
    """The run fails with the worker's error, and the pool is reset: the
    worker's answers are out of step, so the next run starts afresh."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_OUT_OF_PROTOCOL)
    cr_session.configure_commonroad_metrics(
        command=(sys.executable, str(script), "evaluate", "[]"),
        cache_dir=tmp_path / "maps",
        workers=1,
    )
    world = _following(opendrive)
    (worker,) = cr_session._workers_for(world.get_map())
    with pytest.raises(cr_worker.CommonRoadWorkerError, match="not with a JSON"):
        evaluate_metrics(_recorded(world, [0.0]), world.get_map(), [CRIME_TTC_S])
    assert cr_session._POOL.workers == []
    assert not worker.running()


@pytest.mark.parametrize(
    ("value", "heavy"),
    [
        ("false", False),
        (" Off ", False),
        ("no", False),
        (0, False),
        ("0", False),
        ("true", True),
        ("YES", True),
        (1, True),
        ("1", True),
    ],
)
def test_metrics_heavy_is_read_strictly(
    monkeypatch: pytest.MonkeyPatch, value: Any, heavy: bool
) -> None:
    """#1761: ``bool("false")`` turned them on; the spelling is read."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    # The environment says the opposite: the config decides.
    monkeypatch.setenv(cr_session.HEAVY_METRICS_ENV, "0" if heavy else "1")
    assert apply_metrics(OmegaConf.create({"metrics": {"heavy": value}})) is heavy
    assert cr_session.commonroad_settings().heavy_metrics is heavy
    # What the SLURM tasks and the runs' processes read.
    assert os.environ[cr_session.HEAVY_METRICS_DECIDED_ENV] == ("1" if heavy else "0")
    assert heavy_metrics._heavy_metrics_default() is heavy


@pytest.mark.parametrize("value", ["ture", "", 2, -1, 0.0, 1.5, [True]])
def test_a_metrics_heavy_that_is_no_switch_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import apply_metrics

    monkeypatch.delenv(cr_session.HEAVY_METRICS_DECIDED_ENV, raising=False)
    with pytest.raises(ValueError, match=r"^metrics\.heavy must be true or false"):
        apply_metrics(OmegaConf.create({"metrics": {"heavy": value}}))
    # Nothing was decided.
    assert cr_session.HEAVY_METRICS_DECIDED_ENV not in os.environ


@pytest.mark.parametrize("value", ["ture", "2"])
def test_the_batch_check_refuses_a_bad_metrics_heavy_in_any_case(
    value: str,
) -> None:
    """#1761: refused before the first case runs, though apply_metrics reads
    only the first case that sets it."""
    from autoware_carla_scenario.examples import run

    good = run._compose_config("intersection_passing/straight", [])
    run.check_batch_configs([good])
    falsy = run._compose_config(
        "intersection_passing/straight", ["metrics.heavy=false"]
    )
    run.check_batch_configs([falsy])
    bad = run._compose_config(
        "intersection_passing/straight", [f"metrics.heavy={value}"]
    )
    with pytest.raises(
        run.RunConfigError, match=r"^b: metrics\.heavy must be true or false"
    ):
        run.check_batch_configs([falsy, bad], ["a", "b"])


# ---------------------------------------------------------------------------
# A metric the worker cannot read (#1953), a worker out of time (#1954)
# ---------------------------------------------------------------------------

#: A worker that knows the measures ``sys.argv[1]`` (a JSON list), answers
#: each ``evaluate`` with ``sys.argv[2]`` (a JSON object, ``ok`` added) after
#: sleeping ``sys.argv[3]`` seconds, and logs every request to ``sys.argv[4]``;
#: the first ``evaluate`` with ``sys.argv[5]`` instead, when given.
_ANSWERS_WITH = textwrap.dedent(
    """
    import json, sys, time

    measures, answer = json.loads(sys.argv[1]), json.loads(sys.argv[2])
    delay, log = float(sys.argv[3]), open(sys.argv[4], "a")
    first = json.loads(sys.argv[5]) if len(sys.argv) > 5 else answer
    for line in sys.stdin:
        request = json.loads(line)
        log.write(line)
        log.flush()
        op = request["op"]
        if op == "init":
            reply = {"ok": True, "measures": measures}
        elif op == "evaluate":
            time.sleep(delay)
            reply = {"ok": True, **first}
            first = answer
        else:
            reply = {"ok": True}
        sys.stdout.write(json.dumps(reply) + "\\n")
        sys.stdout.flush()
        if op == "close":
            break
    """
)


def _answering(
    tmp_path: Path,
    measures: list[str],
    answer: dict[str, Any],
    delay: float = 0.0,
    first: Optional[dict[str, Any]] = None,
    **settings: Any,
) -> Path:
    """Configure the workers to run :data:`_ANSWERS_WITH`, each answering its
    first frame *first* when given; its request log."""
    script = tmp_path / "answers_with.py"
    script.write_text(_ANSWERS_WITH)
    log = tmp_path / "requests.jsonl"
    cr_session.configure_commonroad_metrics(
        command=(
            sys.executable,
            str(script),
            json.dumps(measures),
            json.dumps(answer),
            str(delay),
            str(log),
            *([] if first is None else [json.dumps(first)]),
        ),
        cache_dir=tmp_path / "maps",
        **{"workers": 1, **settings},
    )
    return log


def test_a_worker_that_does_not_know_a_metric_fails_the_run(
    opendrive: str, tmp_path: Path
) -> None:
    """#1953: an older worker (on the PATH) that does not know a metric fails
    the run, rather than read nothing in every frame and pass it."""
    log = _answering(
        tmp_path,
        [CRIME_TTC_S],
        {"values": {CRIME_TTC_S: 1.0}, "errors": {CRIME_HW_M: "unknown measure"}},
    )
    world = _following(opendrive)
    with pytest.raises(
        cr_worker.CommonRoadWorkerError,
        match="does not know the metrics crime_hw_m",
    ):
        evaluate_metrics(
            _recorded(world, TIMES), world.get_map(), [CRIME_TTC_S, CRIME_HW_M]
        )
    # Refused before a frame is sent.
    assert [r["op"] for r in _requests(log)] == ["init"]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (
            {"values": {CRIME_TTC_S: 1.0}, "errors": {CRIME_HW_M: "unknown measure"}},
            "crime_hw_m unknown",
        ),
        (
            {"values": {CRIME_TTC_S: 1.0}, "errors": {}},
            "no value nor error for crime_hw_m",
        ),
    ],
)
def test_an_answer_leaving_a_metric_out_is_out_of_protocol(
    opendrive: str, tmp_path: Path, answer: dict[str, Any], message: str
) -> None:
    """#1953: an answer that calls a metric unknown, or has neither a value
    nor an error for it, is out of protocol, and the pool is reset."""
    _answering(tmp_path, [CRIME_TTC_S, CRIME_HW_M], answer)
    world = _following(opendrive)
    (worker,) = cr_session._workers_for(world.get_map())
    with pytest.raises(cr_worker.CommonRoadWorkerError) as raised:
        evaluate_metrics(
            _recorded(world, [0.0]), world.get_map(), [CRIME_TTC_S, CRIME_HW_M]
        )
    assert "'evaluate' out of protocol" in str(raised.value)
    assert message in str(raised.value)
    assert cr_session._POOL.workers == []
    assert not worker.running()


def test_a_metric_failing_in_every_frame_fails_the_run(
    opendrive: str, tmp_path: Path
) -> None:
    """#1953: a metric that failed in every frame read nothing at all, and a
    fail condition on it would pass the run unjudged: the run fails."""
    _answering(
        tmp_path,
        [CRIME_TTC_S, CRIME_HW_M],
        {
            "values": {CRIME_TTC_S: 1.0, CRIME_HW_M: None},
            "errors": {CRIME_HW_M: "RuntimeError: boom"},
        },
        workers=2,
        period_s=0.5,
    )
    world = _following(opendrive)
    frames = _recorded(world, TIMES)
    with pytest.raises(
        cr_worker.CommonRoadWorkerError,
        match=re.escape(
            "crime_hw_m (failed: RuntimeError: boom) failed in every frame "
            "evaluated (3)"
        ),
    ):
        evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S, CRIME_HW_M])
    # The workers are fine, and kept: the metric is the failure, not they.
    workers = cr_session._POOL.workers
    assert len(workers) == 2 and all(worker.running() for worker in workers)
    # The metric that reads is read.
    series = evaluate_metrics(frames, world.get_map(), [CRIME_TTC_S])
    assert series[CRIME_TTC_S].values == [1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    ("measures", "answer", "why"),
    [
        (
            [CRIME_TTC_S, CRIME_HW_M],
            {
                "values": {CRIME_TTC_S: 2.5, CRIME_HW_M: None},
                "errors": {CRIME_HW_M: "RuntimeError: boom"},
            },
            "failed in every frame evaluated (3)",
        ),
        (
            [CRIME_TTC_S],
            {"values": {CRIME_TTC_S: 2.5}, "errors": {}},
            "does not know the metrics crime_hw_m",
        ),
    ],
    ids=["failing-in-every-frame", "unknown-to-the-worker"],
)
def test_a_recorded_metric_the_workers_cannot_read_leaves_out_only_itself(
    opendrive: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    measures: list[str],
    answer: dict[str, Any],
    why: str,
) -> None:
    """#4427: of the CommonRoad metrics a run records best effort at one
    period, the one that fails in every frame, or that the worker does not
    know, is left out alone: the others keep their series, read by the same
    requests (the worker is not asked again)."""
    log = _answering(tmp_path, measures, answer, period_s=0.5)
    world = _following(opendrive)
    keys = [CRIME_TTC_S, CRIME_HW_M]
    with caplog.at_level(logging.WARNING):
        series = evaluate_metrics(
            _recorded(world, TIMES), world.get_map(), keys, best_effort=keys
        )

    assert list(series) == [CRIME_TTC_S]
    assert series[CRIME_TTC_S].times == [0.0, 0.5, 1.0]
    assert series[CRIME_TTC_S].values == [2.5, 2.5, 2.5]
    left_out = [r.getMessage() for r in caplog.records if "left out" in r.getMessage()]
    assert len(left_out) == 1
    assert left_out[0].startswith("The metrics ['crime_hw_m'] left out: ")
    assert why in left_out[0]
    # One request a frame, and the unknown metric is never asked for.
    evaluated = [r for r in _requests(log) if r["op"] == "evaluate"]
    assert len(evaluated) == 3
    if CRIME_HW_M not in measures:
        assert all(r["measures"] == [CRIME_TTC_S] for r in evaluated)
    # The workers are fine, and kept.
    assert all(worker.running() for worker in cr_session._POOL.workers)


def test_recorded_metrics_the_workers_know_none_of_read_nothing(
    opendrive: str, tmp_path: Path
) -> None:
    """#4427: when the worker knows none of the recorded metrics, they are all
    left out, and it is sent no frame."""
    log = _answering(tmp_path, [CRIME_TTC_S], {"values": {}, "errors": {}})
    world = _following(opendrive)
    series = evaluate_metrics(
        _recorded(world, TIMES), world.get_map(), [CRIME_HW_M], best_effort=[CRIME_HW_M]
    )
    assert series == {}
    assert [r["op"] for r in _requests(log)] == ["init"]


@pytest.mark.parametrize(
    ("measures", "answer", "message"),
    [
        (
            [CRIME_TTC_S, CRIME_HW_M],
            {
                "values": {CRIME_TTC_S: 2.5, CRIME_HW_M: None},
                "errors": {CRIME_HW_M: "RuntimeError: boom"},
            },
            "the CommonRoad metrics crime_hw_m (failed: RuntimeError: boom) failed "
            "in every frame evaluated (3), so read nothing",
        ),
        (
            [CRIME_TTC_S],
            {"values": {CRIME_TTC_S: 2.5}, "errors": {}},
            "does not know the metrics crime_hw_m (it knows crime_ttc_s)",
        ),
    ],
    ids=["failing-in-every-frame", "unknown-to-the-worker"],
)
def test_a_judged_metric_the_workers_cannot_read_still_fails_the_run(
    opendrive: str,
    tmp_path: Path,
    measures: list[str],
    answer: dict[str, Any],
    message: str,
) -> None:
    """#4427: a metric a condition judges is not best effort: the one the
    workers cannot read raises as before, though the run also records
    another at its period best effort."""
    _answering(tmp_path, measures, answer, period_s=0.5)
    world = _following(opendrive)
    frames = _recorded(world, TIMES)
    for record in ([], [CRIME_TTC_S]):
        with pytest.raises(cr_worker.CommonRoadWorkerError, match=re.escape(message)):
            evaluate_metrics(
                frames, world.get_map(), [CRIME_TTC_S, CRIME_HW_M], best_effort=record
            )
        with pytest.raises(cr_worker.CommonRoadWorkerError, match=re.escape(message)):
            cr_session.evaluate_commonroad(
                _recorded(world, [0.0, 0.5, 1.0]),
                world.get_map(),
                [CRIME_TTC_S, CRIME_HW_M],
            )


def test_a_worker_failing_leaves_out_every_recorded_metric_it_was_to_read(
    opendrive: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#4427: a worker answering out of protocol is a failure of the worker,
    not of one metric: every recorded metric of its period is left out, and
    the pool is reset."""
    _answering(
        tmp_path,
        [CRIME_TTC_S, CRIME_HW_M],
        {"values": {CRIME_TTC_S: 2.5}, "errors": {}},
    )
    world = _following(opendrive)
    (worker,) = cr_session._workers_for(world.get_map())
    keys = [CRIME_TTC_S, CRIME_HW_M]
    with caplog.at_level(logging.WARNING):
        series = evaluate_metrics(
            _recorded(world, TIMES), world.get_map(), keys, best_effort=keys
        )
    assert series == {}
    assert "The metrics ['crime_ttc_s', 'crime_hw_m'] left out: " in caplog.text
    assert "no value nor error for crime_hw_m" in caplog.text
    assert cr_session._POOL.workers == []
    assert not worker.running()


def test_a_frame_failing_every_metric_reads_nothing_and_the_run_reads_on(
    opendrive: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#2342: the worker answers a frame with a NaN reading with every metric
    failed; those read nothing in that frame alone, with a warning, and the
    other frames are read."""
    nan = "vx must be finite, got nan"
    _answering(
        tmp_path,
        [CRIME_TTC_S, CRIME_HW_M],
        {"values": {CRIME_TTC_S: 1.0, CRIME_HW_M: 2.0}, "errors": {}},
        first={
            "values": {CRIME_TTC_S: None, CRIME_HW_M: None},
            "errors": {CRIME_TTC_S: nan, CRIME_HW_M: nan},
        },
        period_s=0.5,
    )
    world = _following(opendrive)
    with caplog.at_level(logging.WARNING):
        series = evaluate_metrics(
            _recorded(world, TIMES), world.get_map(), [CRIME_TTC_S, CRIME_HW_M]
        )
    assert series[CRIME_TTC_S].values == [None, 1.0, 1.0]
    assert series[CRIME_HW_M].values == [None, 2.0, 2.0]
    assert f"CommonRoad metric crime_ttc_s reads nothing: {nan}" in caplog.text
    assert f"CommonRoad metric crime_hw_m reads nothing: {nan}" in caplog.text
    # The workers are fine, and kept.
    (worker,) = cr_session._POOL.workers
    assert worker.running()


def test_a_metric_reading_nothing_with_no_one_to_measure_from_passes(
    opendrive: str, tmp_path: Path
) -> None:
    """A metric reading ``null`` without an error (no one ahead) in every
    frame is no failure: it reads nothing, and is not NG."""
    _answering(
        tmp_path,
        [CRIME_TTC_S],
        {"values": {CRIME_TTC_S: None}, "errors": {}},
    )
    world = _following(opendrive)
    series = evaluate_metrics(_recorded(world, TIMES), world.get_map(), [CRIME_TTC_S])
    assert set(series[CRIME_TTC_S].values) == {None}


def test_a_worker_out_of_time_is_killed_and_fails_the_run(
    opendrive: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1954: a worker stuck on a frame does not hold up the run (and the
    batch after it) forever: it is killed, and the run fails."""
    _answering(
        tmp_path,
        [CRIME_TTC_S],
        {"values": {CRIME_TTC_S: 1.0}, "errors": {}},
        delay=60.0,
        request_timeout_s=0.5,
    )
    world = _following(opendrive)
    started = _recording_popen(monkeypatch)
    carla_map = world.get_map()
    cr_session._workers_for(carla_map)
    frames = _recorded(world, TIMES)
    try:
        raised, took = _bounded(
            lambda: cr_session.evaluate_commonroad(frames, carla_map, [CRIME_TTC_S]),
            30,
        )
        assert isinstance(raised, cr_worker.CommonRoadWorkerError)
        assert "did not answer 'evaluate' within 0.5 s" in str(raised)
        # Killed at once, not asked to exit and given the close timeout.
        assert took < cr_worker._CLOSE_TIMEOUT_S
        (process,) = started
        assert process.poll() is not None
        assert cr_session._POOL.workers == []
    finally:
        for process in started:
            _kill(process)


def test_a_worker_that_does_not_start_in_time_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "worker.py"
    script.write_text(_NEVER_ANSWERS)
    started = _recording_popen(monkeypatch)
    try:
        raised, took = _bounded(
            lambda: cr_worker.CommonRoadWorker(
                [sys.executable, str(script)], tmp_path / "map.xml", timeout=0.3
            ),
            30,
        )
        assert isinstance(raised, cr_worker.CommonRoadWorkerError)
        assert "did not answer 'init' within 0.3 s" in str(raised)
        assert took < cr_worker._CLOSE_TIMEOUT_S
        (process,) = started
        assert process.poll() is not None
    finally:
        for process in started:
            _kill(process)


#: A worker that answers each request in two writes a while apart, and its
#: ``init`` together with a line of the next answer's.
_ANSWERS_IN_PIECES = textwrap.dedent(
    """
    import json, sys, time

    for line in sys.stdin:
        op = json.loads(line)["op"]
        if op == "close":
            break
        if op == "init":
            init = json.dumps({"ok": True, "measures": ["crime_ttc_s"]})
            sys.stdout.write(init + "\\n" + '{"ok": true, ')
            sys.stdout.flush()
            continue
        time.sleep(0.3)
        sys.stdout.write('"values": {"crime_ttc_s": 2.5}, "errors": {}}\\n')
        sys.stdout.flush()
    """
)


def test_an_answer_written_in_pieces_is_read_whole(tmp_path: Path) -> None:
    """The output is read a chunk at a time, to wait with a deadline: a line
    that comes in pieces is read whole, and what comes past a line is kept
    for the next."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_IN_PIECES)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
    )
    try:
        assert worker.measures == [CRIME_TTC_S]
        values, errors = worker.evaluate([CRIME_TTC_S], {}, [], timeout=30)
        assert values == {CRIME_TTC_S: 2.5} and errors == {}
    finally:
        worker.close()


#: A worker that answers each request at once.
_ANSWERS_AT_ONCE = textwrap.dedent(
    """
    import json, sys

    for line in sys.stdin:
        op = json.loads(line)["op"]
        if op == "close":
            break
        if op == "init":
            answer = {"ok": True, "measures": ["crime_ttc_s"]}
        else:
            answer = {"ok": True, "values": {"crime_ttc_s": 2.5}, "errors": {}}
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
    """
)


def test_waiting_for_another_request_spends_none_of_the_timeout(
    tmp_path: Path,
) -> None:
    """#2403: the deadline is counted once the request holds the worker, so a
    request that waited behind a slow one longer than its timeout is still
    answered, and the worker is not killed."""
    import threading

    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_AT_ONCE)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
    )
    outcome: list[Any] = []

    def evaluate() -> None:
        try:
            outcome.append(worker.evaluate([CRIME_TTC_S], {}, [], timeout=1.0))
        except BaseException as exc:  # noqa: BLE001
            outcome.append(exc)

    requesting = threading.Thread(target=evaluate, daemon=True)
    try:
        # Held longer than the request's timeout, which is long enough for an
        # idle worker to answer on a loaded CI runner.
        with worker._request_lock:  # a slow request in another thread
            requesting.start()
            requesting.join(1.5)
            assert requesting.is_alive()
        requesting.join(10)
        assert not requesting.is_alive()
        assert outcome == [({CRIME_TTC_S: 2.5}, {})]
        assert worker._process.poll() is None
    finally:
        worker.close()


#: A worker that answers each ``evaluate`` with the ego's x, so that an answer
#: read for the wrong request shows.
_ANSWERS_ITS_EGO = textwrap.dedent(
    """
    import json, sys

    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "close":
            break
        if request["op"] == "init":
            answer = {"ok": True, "measures": ["crime_ttc_s"]}
        else:
            x = float(request["ego"]["x"])
            answer = {"ok": True, "values": {"crime_ttc_s": x}, "errors": {}}
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
    """
)


def test_a_huge_timeout_is_waited_for_and_a_nan_refused_unsent(
    tmp_path: Path,
) -> None:
    """An infinite timeout, or one too long for an int of milliseconds, waits
    as None does; a NaN or a boolean is refused before the request is sent, so
    no answer is left for the next request to read (#3205)."""
    script = tmp_path / "worker.py"
    script.write_text(_ANSWERS_ITS_EGO)
    worker = cr_worker.CommonRoadWorker(
        [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
    )
    try:
        for x, timeout in enumerate((math.inf, 1e306, 10**400), start=1):
            # Too far for an int of milliseconds: waited for, in pieces.
            assert worker.evaluate(
                [CRIME_TTC_S], {"x": float(x)}, [], timeout=timeout
            ) == ({CRIME_TTC_S: float(x)}, {})
        for bad in (math.nan, True):
            with pytest.raises(cr_worker.CommonRoadWorkerError, match="timeout"):
                worker.evaluate([CRIME_TTC_S], {"x": 2.0}, [], timeout=bad)
        import numpy as np

        assert worker.evaluate(
            [CRIME_TTC_S],
            {"x": 8.0},
            [],
            timeout=np.float32(10.0),  # type: ignore[arg-type]
        ) == ({CRIME_TTC_S: 8.0}, {})
        assert worker.evaluate([CRIME_TTC_S], {"x": 9.0}, [], timeout=10.0) == (
            {CRIME_TTC_S: 9.0},
            {},
        )
    finally:
        worker.close()


def test_a_timeout_longer_than_poll_waits_at_once_is_fine(
    opendrive: str, tmp_path: Path
) -> None:
    """A timeout meant as "forever" (past poll()'s C int of milliseconds)
    passes the settings' check, and a normal answer is read under it."""
    _answering(
        tmp_path,
        [CRIME_TTC_S],
        {"values": {CRIME_TTC_S: 1.0}, "errors": {}},
        delay=0.2,
        request_timeout_s=1e9,
        start_timeout_s=1e12,
    )
    world = _following(opendrive)
    series = evaluate_metrics(_recorded(world, [0.0]), world.get_map(), [CRIME_TTC_S])
    assert series[CRIME_TTC_S].values == [1.0]


#: A worker that answers each ``evaluate`` with the size of the map it was
#: given, so that which map it reads shows in its answers.
_TELLS_ITS_MAP = textwrap.dedent(
    """
    import json, sys

    map_path = None
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "close":
            break
        if request["op"] == "init":
            map_path = request["map"]
            answer = {"ok": True, "measures": ["crime_ttc_s"]}
        else:
            with open(map_path) as f:
                size = float(len(f.read()))
            answer = {"ok": True, "values": {"crime_ttc_s": size}, "errors": {}}
        sys.stdout.write(json.dumps(answer) + "\\n")
        sys.stdout.flush()
    """
)


def test_a_map_overwritten_under_the_same_name_gets_workers_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2774: the pool is known by the converted map, not the map's name: an
    OpenDRIVE overwritten under the same name is not measured on the lanelets
    of the first; the same map object is not read again."""
    import hashlib

    script = tmp_path / "worker.py"
    script.write_text(_TELLS_ITS_MAP)
    maps = tmp_path / "maps"
    maps.mkdir()

    def converted(opendrive: str, cache_dir: Optional[Path] = None) -> Path:
        path = maps / f"{hashlib.sha256(opendrive.encode()).hexdigest()[:16]}.xml"
        path.write_text(opendrive)
        return path

    monkeypatch.setattr(cr_session, "commonroad_map", converted)
    cr_session.configure_commonroad_metrics(
        command=(sys.executable, str(script)), workers=1
    )
    read: list[str] = []

    def carla_map(opendrive: str) -> Any:
        def to_opendrive() -> str:
            read.append(opendrive)
            return opendrive

        return SimpleNamespace(name="Carla/Maps/Town01", to_opendrive=to_opendrive)

    first, second = carla_map("A" * 10), carla_map("B" * 99)
    (on_first,) = cr_session._workers_for(first)
    assert on_first.evaluate([CRIME_TTC_S], {}, [], timeout=30)[0] == {
        CRIME_TTC_S: 10.0
    }
    assert cr_session._workers_for(first) == [on_first]
    (on_second,) = cr_session._workers_for(second)
    assert on_second is not on_first and not on_first.running()
    assert on_second.evaluate([CRIME_TTC_S], {}, [], timeout=30)[0] == {
        CRIME_TTC_S: 99.0
    }
    # The same OpenDRIVE in another map object keeps the workers.
    assert cr_session._workers_for(carla_map("B" * 99)) == [on_second]
    assert read == ["A" * 10, "B" * 99, "B" * 99]
    # The map object is not held once the workers are closed.
    cr_session.close_commonroad_workers()
    assert cr_session._POOL.converted is None


def test_a_converted_map_removed_from_the_cache_is_converted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2774: the map object's converted path is reused only while the file
    is there; one removed from the cache is converted again."""
    calls: list[str] = []

    def converted(opendrive: str, cache_dir: Optional[Path] = None) -> Path:
        calls.append(opendrive)
        path = tmp_path / "map.xml"
        path.write_text(opendrive)
        return path

    monkeypatch.setattr(cr_session, "commonroad_map", converted)
    carla_map = SimpleNamespace(name="Carla/Maps/Town01", to_opendrive=lambda: "A")
    path = cr_session._converted(carla_map)
    assert cr_session._converted(carla_map) == path and calls == ["A"]
    path.unlink()
    assert cr_session._converted(carla_map) == path and calls == ["A", "A"]


def test_a_worker_that_stops_reading_is_killed_in_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2774: the timeout covers the write too: a request larger than the
    pipe's buffer, to a worker that reads nothing, does not block forever."""
    script = tmp_path / "worker.py"
    script.write_text(_STUCK)
    started = _recording_popen(monkeypatch)
    try:
        worker = cr_worker.CommonRoadWorker(
            [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
        )
        others = [{"id": i, "x": float(i), "kind": "car"} for i in range(50_000)]
        raised, took = _bounded(
            lambda: worker.evaluate([CRIME_TTC_S], {}, others, timeout=0.5), 10
        )
        assert isinstance(raised, cr_worker.CommonRoadWorkerError)
        assert (
            "did not take the whole request 'evaluate' within 0.5 s; killed it"
            in str(raised)
        )
        assert took < cr_worker._CLOSE_TIMEOUT_S
        (process,) = started
        assert process.poll() is not None
        assert not worker.running()
        worker.close()  # nothing more to do
    finally:
        for process in started:
            _kill(process)


#: A worker that answers its ``init``, then closes its output on the next
#: request and lingers.
_CLOSES_ITS_OUTPUT = textwrap.dedent(
    """
    import json, os, sys, time

    json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s"]}) + "\\n")
    sys.stdout.flush()
    sys.stdin.readline()
    os.close(1)
    while True:
        time.sleep(60)
    """
)


def test_a_worker_that_closes_its_output_and_lingers_is_killed_in_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2774: the end of the output is not waited past the timeout for the
    worker to exit: it is killed, and the request raises."""
    script = tmp_path / "worker.py"
    script.write_text(_CLOSES_ITS_OUTPUT)
    started = _recording_popen(monkeypatch)
    try:
        worker = cr_worker.CommonRoadWorker(
            [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
        )
        raised, took = _bounded(
            lambda: worker.evaluate([CRIME_TTC_S], {}, [], timeout=0.5), 10
        )
        assert isinstance(raised, cr_worker.CommonRoadWorkerError)
        assert "closed its output without answering 'evaluate'" in str(raised)
        assert "killed it" in str(raised)
        assert took < cr_worker._CLOSE_TIMEOUT_S
        (process,) = started
        assert process.poll() is not None
        worker.close()
    finally:
        for process in started:
            _kill(process)


#: A worker that answers its ``init``, and exits (3) on the next request.
_EXITS_ON_A_REQUEST = textwrap.dedent(
    """
    import json, sys

    json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s"]}) + "\\n")
    sys.stdout.flush()
    sys.stdin.readline()
    sys.exit(3)
    """
)


def test_a_worker_that_exits_without_answering_reports_its_status(
    tmp_path: Path,
) -> None:
    """The end of the output of a worker that exits is still reported with
    its exit status, with or without a timeout."""
    script = tmp_path / "worker.py"
    script.write_text(_EXITS_ON_A_REQUEST)
    for timeout in (None, 5.0):
        worker = cr_worker.CommonRoadWorker(
            [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
        )
        try:
            with pytest.raises(
                cr_worker.CommonRoadWorkerError,
                match=r"exited \(3\) without answering",
            ):
                worker.evaluate([CRIME_TTC_S], {}, [], timeout=timeout)
        finally:
            worker.close()


_EXITS_AFTER_INIT = textwrap.dedent(
    """
    import json, sys

    json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"ok": True, "measures": ["crime_ttc_s"]}) + "\\n")
    sys.stdout.flush()
    sys.exit(6)
    """
)


def test_a_worker_gone_before_a_request_is_written_reports_its_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that exits between the check that it runs and the write of
    the request breaks the pipe; that is still reported with its exit
    status, not as a broken pipe (#2938)."""
    script = tmp_path / "worker.py"
    script.write_text(_EXITS_AFTER_INIT)
    for timeout in (None, 5.0):
        worker = cr_worker.CommonRoadWorker(
            [sys.executable, str(script)], tmp_path / "map.xml", timeout=30
        )
        try:
            process = worker._process
            assert process.wait(timeout=30) == 6
            # As seen by the check made before it exited.
            monkeypatch.setattr(process, "poll", lambda: None)
            with pytest.raises(
                cr_worker.CommonRoadWorkerError,
                match=r"exited \(6\) without answering",
            ):
                worker.evaluate([CRIME_TTC_S], {}, [], timeout=timeout)
        finally:
            monkeypatch.undo()
            worker.close()


@pytest.mark.parametrize("block", [None, {}])
def test_an_absent_or_null_metrics_block_is_the_default(block: Any) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import metrics_heavy

    assert metrics_heavy(OmegaConf.create({})) is None
    assert metrics_heavy(OmegaConf.create({"metrics": block})) is None


@pytest.mark.parametrize(
    ("block", "shown"),
    [(False, "False"), (0, "0"), ("", "''"), (3, "3"), ([1], "[1]")],
)
def test_a_metrics_block_that_is_not_a_mapping_is_refused(
    block: Any, shown: str
) -> None:
    """``metrics: false`` is not read as unset, nor ``metrics: 3`` raise an
    AttributeError that names neither ``metrics`` nor the value (#2224)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import metrics_heavy

    with pytest.raises(ValueError, match=r"^metrics must be a mapping, got ") as info:
        metrics_heavy(OmegaConf.create({"metrics": block}))
    assert str(info.value).endswith(shown)


@pytest.mark.parametrize(
    "umask, mode", [(0o002, 0o775), (0o022, 0o755)], ids=["002", "022"]
)
def test_a_cache_entry_has_the_umasks_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask: int, mode: int
) -> None:
    """#4199: the entry is staged with a plain mkdir, not mkdtemp's 0700, so
    the other users of a shared cache can open it."""
    _stub_roadgen(monkeypatch)
    previous = os.umask(umask)
    try:
        path = cr_map.commonroad_map("<OpenDRIVE/>", tmp_path)
    finally:
        os.umask(previous)
    assert path.parent.stat().st_mode & 0o777 == mode
