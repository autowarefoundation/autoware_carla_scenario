"""``scenario-video``: what is read from the log and the map, and the MP4."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from autoware_carla_scenario import trajectory_video as tv

OFFSET = (1000.0, 2000.0)


def _node(i, x, y):
    return f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x}"/><tag k="local_y" v="{y}"/></node>'


# A lane 40 m long and 4 m wide around the world's x axis; its right bound is drawn backwards.
MAP = f"""<?xml version="1.0"?>
<osm>
{_node(1, 990, 2002)}{_node(2, 1030, 2002)}{_node(3, 1030, 1998)}{_node(4, 990, 1998)}
<way id="10"><nd ref="1"/><nd ref="2"/><tag k="type" v="line_thin"/></way>
<way id="11"><nd ref="3"/><nd ref="4"/><tag k="type" v="line_thin"/></way>
<way id="12"><nd ref="2"/><nd ref="3"/><tag k="type" v="stop_line"/></way>
<relation id="20"><member type="way" ref="10" role="left"/>
<member type="way" ref="11" role="right"/>
<tag k="type" v="lanelet"/><tag k="subtype" v="road"/></relation>
</osm>
"""


def _tick(i, dt=0.05):
    row = [1, i * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0]
    unknown = [2, None, None, 0.0, 0.0, 0.0, None, 0.0, 0.0, 0.0]
    # Not spawned yet: under the map, where the ego is.
    parked = [3, i * 0.5, 0.0, -500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return {
        "type": "tick",
        "frame": i,
        "t": i * dt,
        "actors": [row, unknown, parked],
        "lights": {"9": "Red"},
    }


def _records(lanelet2, ticks):
    return [
        {"type": "world", "schema_version": 2},
        {"type": "map", "lanelet2": {"path": str(lanelet2)}, "mgrs_offset": OFFSET},
        {"type": "traffic_light", "id": 9, "stops": [[20.0, 0.0, 0.0, 0.0]]},
        {
            "type": "actor",
            "id": 1,
            "type_id": "vehicle.a",
            "role": "Ego",
            "extent": [2.4, 0.9, 0.7],
        },
        *ticks[:1],
        {
            "type": "plan",
            "points": [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 10.0, 0.0, 0.0, 0.0]],
        },
        {"type": "a_record_of_a_later_version"},
        *ticks[1:],
    ]


RESULT = {"type": "result", "passed": True, "message": "stopped"}


@pytest.fixture
def write_log(tmp_path):
    lanelet2 = tmp_path / "map.osm"
    lanelet2.write_text(MAP)

    def write(ticks, *end, tail=""):
        log = tmp_path / "Stop.trajectory.jsonl"
        records = [*_records(lanelet2, ticks), *end]
        log.write_text("".join(json.dumps(r) + "\n" for r in records) + tail)
        return log

    return write


def test_the_map_is_in_the_world_frame(tmp_path):
    path = tmp_path / "map.osm"
    path.write_text(MAP)
    area, left, right, stop_line = tv.read_lanelet2(str(path), OFFSET)
    # y is mirrored; the outline goes round the lane, not across it.
    assert area.fill and area.points == [(-10, -2), (30, -2), (30, 2), (-10, 2)]
    assert left.points == [(-10, -2), (30, -2)] and right.points == [(30, 2), (-10, 2)]
    assert stop_line.color == tv.STOP_LINE and stop_line.box == (30, -2, 30, 2)


@pytest.mark.parametrize("dt, counts", [(0.05, [1, 1, 1, 41]), (0.1, [1, 2, 2, 42])])
def test_the_video_keeps_the_scenarios_time(write_log, dt, counts):
    log = write_log([_tick(i, dt) for i in range(4)], RESULT)
    assert [count for _, count in tv.scenes(log, 20.0)] == counts


def test_fewer_frames_than_ticks(write_log):
    log = write_log([_tick(i) for i in range(5)], RESULT)
    assert [count for _, count in tv.scenes(log, 10.0)] == [1, 1, 21]


def test_a_killed_run_is_drawn_up_to_there(write_log):
    log = write_log([_tick(0), _tick(1)], tail='{"type": "tick", "fra')
    *_, (scene, _) = tv.scenes(log, 20.0)
    assert scene.ended and scene.result is None and scene.t == 0.05


def test_a_corrupt_log_and_one_without_ticks_are_refused(write_log):
    with pytest.raises(ValueError, match="not a JSON line"):
        list(tv.scenes(write_log([_tick(0)], tail="{\n{}\n"), 20.0))
    with pytest.raises(ValueError, match="no tick"):
        list(tv.scenes(write_log([], RESULT), 20.0))


def test_the_picture(write_log):
    (scene, _), *_ = tv.scenes(write_log([_tick(0), _tick(1)], RESULT), 20.0)
    picture = tv.Renderer((400, 200), 100.0).draw(
        scene
    )  # 4 pixels per metre, the ego centred
    assert picture.size == (400, 200)
    assert picture.getpixel((230, 100)) == tv.PLAN
    assert picture.getpixel((280, 100)) == tv.LIGHTS["Red"]
    assert picture.getpixel((300, 104)) == tv.ROAD
    assert picture.getpixel((300, 130)) == tv.BACKGROUND


def _markers(i, polylines=()):
    return {
        "type": "markers",
        "frame": i,
        "t": i * 0.05,
        "actor": 1,
        "polylines": list(polylines),
    }


def _plan(i, x):
    return {
        "type": "plan",
        "frame": i,
        "t": i * 0.05,
        "actor": 1,
        "points": [[0.0, x, 0.0, 0.0, 0.0], [1.0, x + 10.0, 0.0, 0.0, 0.0]],
    }


def test_empty_markers_that_no_plan_follows_clear_the_plan(write_log):
    line = {"points": [[0.0, 0.0, 0.3], [5.0, 0.0, 0.3]], "color": [0, 255, 0]}
    # The fixture's plan comes after tick 0 without markers; tick 1's markers
    # are empty; tick 3's draw a line but carry no plan, which keeps tick 2's.
    ticks = [_tick(0), _tick(1), _markers(1), _tick(2), _markers(2), _plan(2, 5.0)]
    ticks += [_tick(3), _markers(3, [line]), _tick(4)]
    log = write_log(ticks, RESULT)
    drawn = [(round(scene.t, 2), list(scene.plan)) for scene, _ in tv.scenes(log, 20.0)]
    assert drawn == [
        (0.0, [(0.0, 0.0), (10.0, 0.0)]),
        (0.05, []),
        (0.1, [(5.0, 0.0), (15.0, 0.0)]),
        (0.15, [(5.0, 0.0), (15.0, 0.0)]),
        (0.2, [(5.0, 0.0), (15.0, 0.0)]),
    ]


def _status(role, satisfied):
    return {
        "label": f"{role}[0](c)",
        "role": role,
        "condition_type": "C",
        "satisfied": satisfied,
        "message": "m",
    }


def _drawn(write_log, monkeypatch, result):
    """The texts the last picture of a run ending with *result* draws, with
    their colours."""
    drawn = []
    text = tv.ImageDraw.ImageDraw.text

    def spy(self, xy, value, fill=None, *args, **kwargs):
        drawn.append((value, fill))
        return text(self, xy, value, fill, *args, **kwargs)

    monkeypatch.setattr(tv.ImageDraw.ImageDraw, "text", spy)
    *_, (scene, _) = tv.scenes(write_log([_tick(0), _tick(1)], result), 20.0)
    tv.Renderer((400, 200), 100.0).draw(scene)
    return dict(drawn)


# As TrajectoryRecorder.record_result writes them (#4222).
INVALID = {
    **RESULT,
    "passed": False,
    "message": "seen",
    "elapsed_seconds": 0.05,
    "conditions": [
        _status("pass", False),
        _status("fail", True),
        _status("invalid", True),
    ],
}


@pytest.mark.parametrize(
    "result, verdict, color",
    [
        (INVALID, "INVALID", tv.BOUNDARY),
        (
            {**RESULT, "elapsed_seconds": 0.05, "conditions": [_status("pass", True)]},
            "PASSED",
            tv.LIGHTS["Green"],
        ),
        (
            {
                **INVALID,
                "conditions": [_status("fail", True), _status("invalid", False)],
            },
            "FAILED",
            tv.LIGHTS["Red"],
        ),
        # The record's verdict decides, where it has one (#4391).
        ({**INVALID, "verdict": "invalid", "conditions": []}, "INVALID", tv.BOUNDARY),
        ({**INVALID, "verdict": "failed"}, "FAILED", tv.LIGHTS["Red"]),
        # Of a version before invalid conditions: no conditions, or no role.
        (RESULT, "PASSED", tv.LIGHTS["Green"]),
        ({**RESULT, "passed": False}, "FAILED", tv.LIGHTS["Red"]),
        (
            {**INVALID, "conditions": [{"label": "c", "satisfied": True}]},
            "FAILED",
            tv.LIGHTS["Red"],
        ),
    ],
)
def test_the_verdict(write_log, monkeypatch, result, verdict, color):
    drawn = _drawn(write_log, monkeypatch, result)
    assert drawn[verdict] == color
    assert not ({"PASSED", "FAILED", "INVALID"} - {verdict}) & drawn.keys()


def test_a_missing_map_leaves_the_traffic(tmp_path, write_log, caplog):
    log = write_log([_tick(0)], RESULT)
    (tmp_path / "map.osm").rename(tmp_path / "gone.osm")
    tv.read_lanelet2.cache_clear()
    *_, (scene, _) = tv.scenes(log, 20.0)
    assert scene.shapes == [] and [row[0] for row in scene.actors] == [1]
    assert "without the map" in caplog.text


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_the_video(tmp_path, write_log, capsys):
    write_log([_tick(i) for i in range(20)], RESULT)
    broken = tmp_path / "Broken.trajectory.jsonl"
    broken.write_text("{}\n{\n{}\n")
    # The log that cannot be drawn is reported, and the other one is drawn.
    assert tv.main([str(tmp_path), "--size=320x180"]) == 1
    out, err = capsys.readouterr()
    video = tmp_path / "Stop.mp4"
    assert out.split() == [str(video)] and "Broken" in err
    assert sorted(p.name for p in tmp_path.glob("*.mp4*")) == ["Stop.mp4"]
    assert video.read_bytes()[4:8] == b"ftyp"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", video, "-f", "null", "-"], check=True
    )


def test_ffmpeg_missing(write_log, monkeypatch, capsys):
    log = write_log([_tick(0)], RESULT)
    monkeypatch.setenv("PATH", "")
    assert tv.main([str(log)]) == 1
    assert "needs ffmpeg" in capsys.readouterr().err


@pytest.mark.parametrize("size", ["321x180", "0x0", "wide"])
def test_a_size_h264_cannot_have_is_refused(size):
    with pytest.raises(SystemExit):
        tv.main(["x", f"--size={size}"])


def test_the_output_directory(tmp_path, write_log, monkeypatch):
    log = write_log([_tick(0)], RESULT)
    written = []
    monkeypatch.setattr(
        tv, "write_video", lambda log, output, *_: written.append(output)
    )
    assert tv.main([str(log), "-o", str(tmp_path / "videos")]) == 0
    assert written == [tmp_path / "videos" / "Stop.mp4"]


@pytest.mark.parametrize("output", ["videos", "videos/sub"])
def test_an_output_directory_that_cannot_be_made_is_a_usage_error(
    tmp_path, write_log, monkeypatch, capsys, output
):
    """An -o that is a file, or under one, is refused in one line before any
    log is drawn (#4468)."""
    log = write_log([_tick(0)], RESULT)
    (tmp_path / "videos").write_text("")
    written = []
    monkeypatch.setattr(
        tv, "write_video", lambda log, output, *_: written.append(output)
    )
    with pytest.raises(SystemExit) as refused:
        tv.main([str(log), "-o", str(tmp_path / output), "--jobs", "1"])
    assert refused.value.code == 2
    assert written == []
    error = capsys.readouterr().err.strip().splitlines()[-1]
    assert error.startswith(f"scenario-video: error: -o {tmp_path / output}: ")


@pytest.mark.parametrize("path", [".", "missing"])
def test_nothing_to_draw_is_a_usage_error(tmp_path, path):
    with pytest.raises(SystemExit) as refused:
        tv.main([str(tmp_path / path)])
    assert refused.value.code == 2
