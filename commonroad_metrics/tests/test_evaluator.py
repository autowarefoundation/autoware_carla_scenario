"""The measures on a frame of known answer.

``data/straight.xml`` is roadgen's CommonRoad export of one straight road from
``(0, 0)`` to ``(240, 180)``: two lanes forward, to the right of the reference
line, and one backward.  It heads 36.87 degrees off +x, so a measure that read
the speeds against the lane's own heading (as CriMe does unless the frame is
turned) would be off by its cosine, 0.8.
"""

from __future__ import annotations

import copy
import io
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from commonroad_metrics import CRIME_MEASURES, MEASURES, Actor, Evaluator, EvaluatorSettings
from commonroad_metrics.evaluator import BadReadingError, ImplausibleReadingError, NonFiniteError
from commonroad_metrics.worker import serve

MAP = Path(__file__).parent / "data" / "straight.xml"
COS, SIN = 0.8, 0.6
HEADING = math.atan2(SIN, COS)


def on_road(distance: float, right: float, speed: float, actor_id: int) -> Actor:
    """A car *distance* metres along the road, *right* metres to the right of
    its reference line, going *speed* m/s forward."""
    return Actor(
        actor_id,
        "car",
        distance * COS + right * SIN,
        distance * SIN - right * COS,
        HEADING,
        vx=speed * COS,
        vy=speed * SIN,
        length=4.5,
        width=1.8,
    )


@pytest.fixture(scope="module")
def evaluator() -> Evaluator:
    return Evaluator(str(MAP))


def test_following_a_slower_car(evaluator: Evaluator) -> None:
    # 30 m apart centre to centre, a 25.5 m gap; closing at 10 m/s.
    ego = on_road(50, 1.75, 15.0, 1)
    lead = on_road(80, 1.75, 5.0, 2)
    values, errors = evaluator.evaluate(
        ego, [lead], ["crime_ttc_s", "crime_hw_m", "crime_a_long_req_mps2", "crime_thw_s"]
    )
    assert errors == {}
    assert values["crime_hw_m"] == pytest.approx(25.5, abs=0.1)
    assert values["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
    # Relative speed to zero over the gap: 10^2 / (2 * 25.5).
    assert values["crime_a_long_req_mps2"] == pytest.approx(-1.96, abs=0.05)
    assert values["crime_thw_s"] == pytest.approx(1.8, abs=0.15)


def test_a_car_in_another_lane_is_no_conflict(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    beside = on_road(80, 5.25, 5.0, 2)
    values, _ = evaluator.evaluate(ego, [beside], ["crime_ttc_s"])
    assert values["crime_ttc_s"] == math.inf


def test_the_reachable_set_shrinks_behind_a_stopped_car(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    free, _ = evaluator.evaluate(ego, [], ["reach_drivable_area_m2"])
    blocked, _ = evaluator.evaluate(
        ego,
        [on_road(70, 1.75, 0.0, 2), on_road(70, 5.25, 0.0, 3)],
        ["reach_drivable_area_m2"],
    )
    assert free["reach_drivable_area_m2"] > 0.0
    assert blocked["reach_drivable_area_m2"] < free["reach_drivable_area_m2"]


def test_off_the_map_reads_nothing(evaluator: Evaluator) -> None:
    ego = Actor(1, "car", -500.0, -500.0, 0.0, vx=10.0)
    values, errors = evaluator.evaluate(ego, [], MEASURES)
    assert errors == {}
    assert values == {key: None for key in MEASURES}


def test_an_unknown_measure_is_an_error(evaluator: Evaluator) -> None:
    values, errors = evaluator.evaluate(on_road(50, 1.75, 10.0, 1), [], ["nope"])
    assert values == {}
    assert errors == {"nope": "unknown measure"}


def test_the_worker_answers_line_by_line() -> None:
    requests = [
        {"op": "evaluate", "measures": ["crime_ttc_s"], "ego": {}},
        {"op": "init", "map": str(MAP), "settings": {"horizon_steps": 20}},
        {
            "op": "evaluate",
            "measures": ["crime_ttc_s"],
            "ego": on_road(50, 1.75, 15.0, 1).__dict__,
            "others": [on_road(80, 1.75, 5.0, 2).__dict__],
        },
        {"op": "close"},
        {"op": "init", "map": str(MAP)},  # after close: not read
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(answers) == 4
    assert answers[0] == {"ok": False, "error": "evaluate before init"}
    assert answers[1]["ok"] and set(answers[1]["measures"]) == set(MEASURES)
    assert answers[2]["ok"]
    assert answers[2]["values"]["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
    assert answers[3] == {"ok": True}


def test_infinity_crosses_the_wire() -> None:
    ego = on_road(50, 1.75, 15.0, 1).__dict__
    requests = [
        {"op": "init", "map": str(MAP)},
        # A car in the next lane: no conflict, TTC never comes.
        {
            "op": "evaluate",
            "measures": ["crime_ttc_s"],
            "ego": ego,
            "others": [on_road(80, 5.25, 5.0, 2).__dict__],
        },
        # Alone on the road: no one to measure from.
        {"op": "evaluate", "measures": ["crime_ttc_s"], "ego": ego},
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    _, beside, alone = stdout.getvalue().splitlines()
    assert '"crime_ttc_s": Infinity' in beside
    assert json.loads(beside)["values"]["crime_ttc_s"] == math.inf
    assert '"crime_ttc_s": null' in alone
    assert json.loads(alone)["values"]["crime_ttc_s"] is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "name", ["x", "y", "yaw", "vx", "vy", "ax", "ay", "yaw_rate", "length", "width"]
)
def test_a_road_user_with_a_non_finite_number_is_refused(name: str, bad: float) -> None:
    """#2342: a NaN speed read as TTC inf, a NaN position as every measure
    null; refused instead, naming the field."""
    fields = {**on_road(50, 1.75, 15.0, 1).__dict__, name: bad}
    with pytest.raises(ValueError, match=rf"^{name} must be finite"):
        Actor.from_mapping(fields)


@pytest.mark.parametrize("bad", ["15", None, True, 10**400])
def test_a_road_user_with_a_number_that_is_no_float_is_refused(bad: Any) -> None:
    fields = {**on_road(50, 1.75, 15.0, 1).__dict__, "vx": bad}
    with pytest.raises(ValueError, match=r"^vx must be "):
        Actor.from_mapping(fields)


def test_a_non_finite_number_is_told_apart_from_one_that_is_no_number() -> None:
    """The worker fails a frame's measures on the first, refuses the request
    on the second."""
    fields = on_road(50, 1.75, 15.0, 1).__dict__
    for bad in (math.nan, math.inf, 10**400):
        with pytest.raises(NonFiniteError):
            Actor.from_mapping({**fields, "vx": bad})
    for bad in ("15", None, True):
        with pytest.raises(ValueError) as refused:
            Actor.from_mapping({**fields, "vx": bad})
        assert not isinstance(refused.value, NonFiniteError)


def test_the_worker_fails_the_measures_of_a_non_finite_frame_and_reads_on() -> None:
    """#2342: a NaN in one road user of one frame fails that frame's measures
    -- ``ok: true``, each ``null`` with the message -- rather than the
    request, which made the framework give up every CommonRoad metric of the
    run; the next frame is evaluated as ever."""
    ego: dict[str, Any] = on_road(50, 1.75, 15.0, 1).__dict__
    lead: dict[str, Any] = on_road(80, 1.75, 5.0, 2).__dict__
    measures = ["crime_ttc_s", "reach_drivable_area_m2", "crime_ttc_s"]
    evaluate: dict[str, Any] = {"op": "evaluate", "measures": measures, "ego": ego}
    requests = [
        {"op": "init", "map": str(MAP)},
        {**evaluate, "others": [{**lead, "vx": math.nan}]},  # json writes NaN
        {**evaluate, "ego": {**ego, "x": math.inf}, "others": [lead]},
        {**evaluate, "measures": ["crime_ttc_s", "nope"], "others": [{**lead, "y": -math.inf}]},
        {**evaluate, "measures": ["crime_ttc_s"], "others": [lead]},
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(answers) == 5
    nan = "vx must be finite, got nan"
    assert answers[1] == {
        "ok": True,
        "values": {"crime_ttc_s": None, "reach_drivable_area_m2": None},
        "errors": {"crime_ttc_s": nan, "reach_drivable_area_m2": nan},
    }
    inf = "x must be finite, got inf"
    assert answers[2] == {
        "ok": True,
        "values": {"crime_ttc_s": None, "reach_drivable_area_m2": None},
        "errors": {"crime_ttc_s": inf, "reach_drivable_area_m2": inf},
    }
    # An unknown measure is unknown still.
    assert answers[3] == {
        "ok": True,
        "values": {"crime_ttc_s": None},
        "errors": {"crime_ttc_s": "y must be finite, got -inf", "nope": "unknown measure"},
    }
    assert answers[4]["ok"] and answers[4]["errors"] == {}
    assert answers[4]["values"]["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)


@pytest.mark.parametrize(
    ("ego", "error"),
    [
        ({"id": 1, "kind": "car", "x": 50.0, "y": 1.75}, "TypeError: "),  # no yaw
        ({**on_road(50, 1.75, 15.0, 1).__dict__, "vx": "15"}, "ValueError: vx must be a number"),
        ({**on_road(50, 1.75, 15.0, 1).__dict__, "vx": None}, "ValueError: vx must be a number"),
    ],
)
def test_the_worker_refuses_a_malformed_road_user(ego: dict[str, Any], error: str) -> None:
    """A field missing or of the wrong type is out of protocol: ``ok: false``."""
    requests = [
        {"op": "init", "map": str(MAP)},
        {"op": "evaluate", "measures": ["crime_ttc_s"], "ego": ego},
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert answers[1]["ok"] is False
    assert answers[1]["error"].startswith(error)


@pytest.mark.parametrize("bad", [2.0, 0, -1, True, "2", None])
def test_a_road_user_whose_id_is_no_positive_int_is_refused(bad: Any) -> None:
    """#2625: a float id raised out of the evaluation, and an id of 0 left
    CriMe's previous ego in place."""
    fields = {**on_road(50, 1.75, 15.0, 1).__dict__, "id": bad}
    with pytest.raises(
        ValueError, match=rf"^id must be a positive int, got {re.escape(repr(bad))}$"
    ):
        Actor.from_mapping(fields)


def test_road_users_sharing_an_id_are_refused(evaluator: Evaluator) -> None:
    """#2625: refused with the id named; the ego among the others is still
    the ego, left out."""
    ego = on_road(50, 1.75, 15.0, 1)
    lead = on_road(80, 1.75, 5.0, 2)
    with pytest.raises(ValueError, match=r"^road users share the id 2: ids must be unique$"):
        evaluator.evaluate(ego, [lead, on_road(100, 5.25, 5.0, 2)], ["crime_ttc_s"])
    values, errors = evaluator.evaluate(ego, [ego, lead, ego], ["crime_ttc_s"])
    assert errors == {}
    assert values["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
    requests = [
        {"op": "init", "map": str(MAP)},
        {
            "op": "evaluate",
            "measures": ["crime_ttc_s"],
            "ego": ego.__dict__,
            "others": [lead.__dict__, lead.__dict__],
        },
        {"op": "evaluate", "measures": ["crime_ttc_s"], "ego": {**ego.__dict__, "id": 1.0}},
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert answers[1] == {
        "ok": False,
        "error": "ValueError: road users share the id 2: ids must be unique",
    }
    assert answers[2] == {"ok": False, "error": "ValueError: id must be a positive int, got 1.0"}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dt": 0.0}, "dt must be positive"),
        ({"dt": -0.1}, "dt must be positive"),
        ({"dt": math.nan}, "dt must be finite"),
        ({"dt": math.inf}, "dt must be finite"),
        ({"radius_m": 0.0}, "radius_m must be positive"),
        ({"radius_m": -5.0}, "radius_m must be positive"),
        ({"radius_m": math.nan}, "radius_m must be finite"),
        ({"radius_m": math.inf}, "radius_m must be finite"),
        ({"radius_m": "100"}, "radius_m must be a number"),
        ({"horizon_steps": 0}, "horizon_steps must be an int of at least 1"),
        ({"horizon_steps": -3}, "horizon_steps must be an int of at least 1"),
        ({"horizon_steps": 30.0}, "horizon_steps must be an int of at least 1"),
        ({"horizon_steps": True}, "horizon_steps must be an int of at least 1"),
    ],
)
def test_settings_that_would_break_every_frame_are_refused(
    changes: dict[str, Any], message: str
) -> None:
    """#2342: refused when made, not by every frame after init."""
    with pytest.raises(ValueError, match=f"^{message}"):
        EvaluatorSettings.from_mapping(changes)


def test_the_smallest_settings_are_accepted() -> None:
    settings = EvaluatorSettings.from_mapping({"dt": 1e-3, "horizon_steps": 1, "radius_m": 1})
    assert (settings.dt, settings.horizon_steps, settings.radius_m) == (1e-3, 1, 1)


def test_the_worker_refuses_bad_settings_at_init() -> None:
    requests = [
        {"op": "init", "map": str(MAP), "settings": {"horizon_steps": 0}},
        {"op": "evaluate", "measures": ["crime_ttc_s"], "ego": {}},
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert answers == [
        {"ok": False, "error": "ValueError: horizon_steps must be an int of at least 1, got 0"},
        {"ok": False, "error": "evaluate before init"},
    ]


def test_a_line_that_is_not_utf8_is_answered_and_the_worker_reads_on() -> None:
    """#2342: the line was decoded as it was read, outside the request's try,
    and its UnicodeDecodeError ended the worker."""
    lines = [
        json.dumps({"op": "evaluate", "measures": [], "ego": {}}).encode(),
        b'{"op": "\xff\xfe"}',
        b"",  # a blank line: no request, no answer
        b"   ",
        json.dumps({"op": "close"}).encode(),
    ]
    stdin = io.BytesIO(b"".join(line + b"\n" for line in lines))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(answers) == 3
    assert answers[0] == {"ok": False, "error": "evaluate before init"}
    assert answers[1]["ok"] is False
    assert answers[1]["error"].startswith("UnicodeDecodeError: 'utf-8' codec can't decode")
    assert answers[2] == {"ok": True}


def test_the_worker_process_survives_a_line_that_is_not_utf8() -> None:
    """The same through main(): its standard input is read as bytes."""
    answered = subprocess.run(
        [sys.executable, "-m", "commonroad_metrics"],
        input=b'\xff\n{"op": "nope"}\n{"op": "close"}\n',
        capture_output=True,
        timeout=120,
        check=True,
    )
    answers = [json.loads(line) for line in answered.stdout.decode().splitlines()]
    assert [a["ok"] for a in answers] == [False, False, True]
    assert answers[0]["error"].startswith("UnicodeDecodeError: ")
    assert answers[1] == {"ok": False, "error": "unknown op 'nope'"}


@pytest.mark.parametrize(
    ("fields", "bad", "message"),
    [
        ({"x": 1e200}, 1e200, "x must be at most 1e+08 m"),
        ({"y": -1e9}, -1e9, "y must be at most 1e+08 m"),
        ({"vx": 1e16}, 1e16, "vx, vy must be at most 1e+04 m/s"),
        ({"vx": 8000.0, "vy": -8000.0}, math.hypot(8e3, 8e3), "vx, vy must be at most 1e+04 m/s"),
        ({"ax": 1e18}, 1e18, "ax, ay must be at most 1e+06 m/s^2"),
        ({"ay": -2e6}, 2e6, "ax, ay must be at most 1e+06 m/s^2"),
        ({"x": -1e300}, -1e300, "x must be at most 1e+08 m"),
        ({"length": 1e20}, 1e20, "length must be at most 1e+04 m"),
        ({"width": -1e30}, -1e30, "width must be at most 1e+04 m"),
    ],
)
def test_a_road_user_beyond_any_physical_reading_is_refused(
    fields: dict[str, float], bad: float, message: str
) -> None:
    """#4075: finite, but where CommonRoad-Reach's collision checker throws a
    C++ exception that aborts the worker; refused as a reading gone bad, as a
    NaN is.  Speed and acceleration by their magnitude."""
    reading = {**on_road(50, 1.75, 15.0, 1).__dict__, **fields}
    with pytest.raises(ImplausibleReadingError) as refused:
        Actor.from_mapping(reading)
    assert str(refused.value) == f"{message} in magnitude, got {bad!r}"
    assert issubclass(ImplausibleReadingError, BadReadingError)
    assert issubclass(NonFiniteError, BadReadingError)


def test_a_road_user_within_the_bounds_is_taken() -> None:
    fields = {**on_road(50, 1.75, 15.0, 1).__dict__, "vx": 0.0, "vy": 0.0}
    edges = (
        ("x", 1e8),
        ("y", -1e8),
        ("vx", 1e4),
        ("vy", -1e4),
        ("ax", 1e6),
        ("ay", -1e6),
        ("length", 1e4),
        ("width", 1e4),
        # No size or less is floored, as ever, not refused.
        ("length", 0.0),
        ("width", -1.0),
    )
    for name, edge in edges:
        assert getattr(Actor.from_mapping({**fields, name: edge}), name) == edge
    # The evaluator's own actors are not read against the bounds: one turned
    # to the ego's lane may have a component past one its reading had not.
    assert replace(Actor.from_mapping(fields), vx=2e4, ax=2e6).vx == 2e4


#: Near 9000 per axis (m/s, m/s^2): a speed of 9,849 m/s, within the bound by
#: magnitude, and an acceleration of 12,728 m/s^2.  Per axis, a reading of
#: (-9000, 9000) passed and was refused once the frame was turned to the
#: ego's lane, 36.87 degrees off +x, at 12,598 across it: ``ok: false``, the
#: request refused (#4075).
FAST = {"vx": -9000.0, "vy": 4000.0}
SPIKE = {"ax": 9000.0, "ay": -9000.0}


def test_a_fast_road_user_turned_to_the_ego_lane_is_evaluated(evaluator: Evaluator) -> None:
    """A reading within the bounds stays a reading once turned: the frame is
    evaluated, rather than refused part way through building it."""
    ego = on_road(50, 1.75, 15.0, 1)
    measures = ["crime_ttc_s", "reach_drivable_area_m2"]
    for fields in (FAST, SPIKE):
        lead = Actor.from_mapping({**on_road(80, 1.75, 5.0, 2).__dict__, **fields})
        values, errors = evaluator.evaluate(ego, [lead], measures)
        assert errors == {}, fields
        assert values["reach_drivable_area_m2"] is not None


def test_a_bad_reading_made_building_the_frame_fails_the_frame(evaluator: Evaluator) -> None:
    """The second line of defence: a road user the frame's turn makes no
    number of fails the frame's measures, never the request."""
    huge = replace(on_road(80, 1.75, 5.0, 2), vx=1.5e308, vy=1.5e308)
    values, errors = evaluator.evaluate(
        on_road(50, 1.75, 15.0, 1), [huge], ["crime_ttc_s", "reach_drivable_area_m2", "nope"]
    )
    assert values == {"crime_ttc_s": None, "reach_drivable_area_m2": None}
    assert errors["nope"] == "unknown measure"
    assert errors["crime_ttc_s"] == errors["reach_drivable_area_m2"]
    assert re.match(r"^v[xy] must be finite", errors["crime_ttc_s"])


def test_a_heading_of_many_turns_is_wrapped() -> None:
    """CommonRoad takes 2 pi off an orientation once a turn until it is
    within [-2 pi, 2 pi]: for a yaw of 1e16, forever.  Wrapped at once into
    [-pi, pi]; one within it is kept bit for bit."""
    from commonroad_metrics.evaluator import _moved

    actor = on_road(50, 1.75, 15.0, 1)
    for yaw in (0.3, -3.0, 3.0, math.pi, -math.pi):
        assert _moved(replace(actor, yaw=yaw), 0.0, 0.0, 0.0).yaw == yaw
    for yaw in (1e16, -1e16, 7.0, -7.0, 3.5, -6.28, 2 * math.pi):
        assert -math.pi <= _moved(replace(actor, yaw=yaw), 0.0, 0.0, 0.0).yaw <= math.pi
    assert _moved(replace(actor, yaw=7.0), 0.0, 0.0, 0.0).yaw == pytest.approx(7.0 - 2 * math.pi)
    assert _moved(replace(actor, yaw=3.5), 0.0, 0.0, 0.0).yaw == pytest.approx(3.5 - 2 * math.pi)


def test_a_heading_reads_the_same_whichever_turn_it_is_written_in(
    evaluator: Evaluator,
) -> None:
    """A heading a whole number of turns off is wrapped into [-pi, pi]
    (#4075).  The wrapped heading may differ from the one within [-pi, pi]
    in its last bits (the additions and ``_TWO_PI`` round); here the
    measures still match to 1e-9."""
    measures = ["reach_drivable_area_m2", "reach_drivable_area_sum_m2", "crime_ttc_s"]
    ego = turned(on_road(50, 1.75, 15.0, 1), 3.0)
    lead = on_road(80, 1.75, 5.0, 2)
    once, errors = evaluator.evaluate(ego, [lead], measures)
    assert errors == {}
    for turns in (1, -1, 3):
        again, _ = evaluator.evaluate(
            replace(ego, yaw=ego.yaw + turns * 2 * math.pi), [lead], measures
        )
        assert again == pytest.approx(once, rel=1e-9), turns


def test_the_worker_process_survives_a_road_user_beyond_any_physical_reading() -> None:
    """#4075: another road user's ``vx`` of ``1e16`` made Reach's collision
    checker throw ``std::logic_error`` ("Buffering polygon failed"), which
    aborted the worker (SIGABRT) with no answer; now that frame's measures
    fail, and the next frame is evaluated as ever.  A fast road user within
    the bounds is evaluated, never answered ``ok: false``, and a heading or a
    yaw rate of ``1e16`` -- the ego's or another's -- is evaluated too, where
    CommonRoad's orientation loop hung."""
    ego: dict[str, Any] = on_road(50, 1.75, 15.0, 1).__dict__
    lead: dict[str, Any] = on_road(80, 1.75, 5.0, 2).__dict__
    measures = ["reach_drivable_area_m2", "crime_ttc_s"]
    evaluate: dict[str, Any] = {"op": "evaluate", "measures": measures, "ego": ego}
    requests = [
        {"op": "init", "map": str(MAP)},
        {**evaluate, "others": [{**lead, "vx": 1e16}]},
        {**evaluate, "others": [{**lead, "x": 1e200}]},
        {**evaluate, "others": [lead]},
        {**evaluate, "others": [{**lead, **FAST}]},
        {**evaluate, "others": [{**lead, **SPIKE}]},
        {**evaluate, "others": [{**lead, "yaw": 1e16, "yaw_rate": 1e16}]},
        {**evaluate, "ego": {**ego, "yaw": -1e16, "yaw_rate": 1e16}, "others": [lead]},
        {**evaluate, "others": [{**lead, "vx": -9000.0, "vy": 9000.0}]},
        {"op": "close"},
    ]
    done = subprocess.run(
        [sys.executable, "-m", "commonroad_metrics"],
        input="".join(json.dumps(r) + "\n" for r in requests).encode(),
        capture_output=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr.decode()[-2000:]
    answers = [json.loads(line) for line in done.stdout.decode().splitlines()]
    assert len(answers) == len(requests)
    speed = "vx, vy must be at most 1e+04 m/s in magnitude, got 1e+16"
    assert answers[1] == {
        "ok": True,
        "values": {"reach_drivable_area_m2": None, "crime_ttc_s": None},
        "errors": {"reach_drivable_area_m2": speed, "crime_ttc_s": speed},
    }
    place = "x must be at most 1e+08 m in magnitude, got 1e+200"
    assert answers[2]["values"] == {"reach_drivable_area_m2": None, "crime_ttc_s": None}
    assert answers[2]["errors"] == {"reach_drivable_area_m2": place, "crime_ttc_s": place}
    assert answers[3]["ok"] and answers[3]["errors"] == {}
    assert answers[3]["values"]["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
    assert answers[3]["values"]["reach_drivable_area_m2"] > 0.0
    for answer in answers[4:8]:
        assert answer["ok"] and answer["errors"] == {}, answer
        assert answer["values"]["reach_drivable_area_m2"] is not None
    # Past the bound by magnitude: the frame fails, the request does not.
    diagonal = f"vx, vy must be at most 1e+04 m/s in magnitude, got {math.hypot(9e3, 9e3)!r}"
    assert answers[8]["ok"]
    assert answers[8]["errors"] == {"reach_drivable_area_m2": diagonal, "crime_ttc_s": diagonal}
    assert answers[-1] == {"ok": True}


def test_the_worker_process_survives_a_box_beyond_any_physical_reading() -> None:
    """#4075: another road user's ``length`` or ``width`` of ``1e20`` made
    Reach's collision checker throw ``std::logic_error``, which aborted the
    worker, and an ego ``1e30`` m wide kept CriMe's TTR going forever.  Each
    frame is answered within its own time, or the test fails rather than
    waits; the next frame is evaluated as ever."""
    import selectors

    ego: dict[str, Any] = on_road(50, 1.75, 15.0, 1).__dict__
    lead: dict[str, Any] = on_road(80, 1.75, 5.0, 2).__dict__
    measures = ["reach_drivable_area_m2", "crime_ttc_s", "crime_ttr_s"]
    frames: list[tuple[dict[str, Any], str]] = []
    for name in ("length", "width"):
        for bad in (1e20, 1e30, math.nan):
            error = (
                f"{name} must be finite, got nan"
                if math.isnan(bad)
                else f"{name} must be at most 1e+04 m in magnitude, got {bad!r}"
            )
            frames.append(({"ego": {**ego, name: bad}, "others": [lead]}, error))
            frames.append(({"ego": ego, "others": [{**lead, name: bad}]}, error))
    worker = subprocess.Popen(
        [sys.executable, "-m", "commonroad_metrics"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert worker.stdin is not None and worker.stdout is not None
    waiting = selectors.DefaultSelector()
    waiting.register(worker.stdout, selectors.EVENT_READ)

    def ask(request: dict[str, Any], seconds: float) -> dict[str, Any]:
        assert worker.stdin is not None and worker.stdout is not None
        worker.stdin.write(json.dumps(request) + "\n")
        worker.stdin.flush()
        if not waiting.select(timeout=seconds):
            pytest.fail(f"no answer within {seconds} s to {request}")
        line = worker.stdout.readline()
        assert line, f"the worker ended ({worker.poll()}) on {request}"
        answer: dict[str, Any] = json.loads(line)
        return answer

    try:
        assert ask({"op": "init", "map": str(MAP)}, 600)["ok"]
        for frame, error in frames:
            answer = ask({"op": "evaluate", "measures": measures, **frame}, 60)
            assert answer == {
                "ok": True,
                "values": dict.fromkeys(measures),
                "errors": dict.fromkeys(measures, error),
            }, frame
        normal = ask({"op": "evaluate", "measures": measures, "ego": ego, "others": [lead]}, 60)
        assert normal["ok"] and normal["errors"] == {}
        assert normal["values"]["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
        assert ask({"op": "close"}, 60) == {"ok": True}
    finally:
        worker.kill()
        worker.wait()


@pytest.mark.parametrize("failure", ["none", "raises"])
def test_the_ego_lane_heading_missing_reads_nothing(
    evaluator: Evaluator, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """#2342: CriMe reads no lane heading at the ego -- (None, None) out of the
    projection's domain, ValueError for a lanelet it cannot project on.  TTC
    read NaN, ALatReq failed on math.sin(None) and ALongReq read the least
    critical 0; every one reads NaN (null, no error) now."""
    import commonroad_crime.utility.solver as utils_sol

    def no_heading(lanelet: Any, position: Any) -> Any:
        if failure == "raises":
            raise ValueError("Reference path must have at least 3 points")
        return None, None

    monkeypatch.setattr(utils_sol, "compute_lanelet_width_orientation", no_heading)
    measures = [
        "crime_ttc_s",
        "crime_a_long_req_mps2",
        "crime_btn",
        "crime_a_lat_req_mps2",
        "crime_stn",
    ]
    ego = on_road(50, 1.75, 15.0, 1)
    values, errors = evaluator.evaluate(ego, [on_road(80, 1.75, 5.0, 2)], measures)
    assert errors == {}
    assert values == {key: None for key in measures}


def test_a_degenerate_ego_box_is_floored_as_an_obstacle_is(
    evaluator: Evaluator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2342: the obstacles' boxes were floored at 0.1 m, Reach's ego's not."""
    import commonroad_metrics.evaluator as module

    footprints: list[tuple[float, float]] = []
    original = module._set_ego_footprint

    def recorded(config: Any, length: float, width: float) -> None:
        footprints.append((length, width))
        original(config, length, width)

    monkeypatch.setattr(module, "_set_ego_footprint", recorded)
    ego = replace(on_road(50, 1.75, 15.0, 1), length=0.0, width=0.05)
    values, errors = evaluator.evaluate(ego, [], ["reach_drivable_area_m2"])
    assert errors == {}
    assert footprints and set(footprints) == {(0.1, 0.1)}
    assert values["reach_drivable_area_m2"] is not None
    assert values["reach_drivable_area_m2"] > 0.0


def test_sharing_the_frame_changes_no_value() -> None:
    """CriMe's measures read the same values sharing a frame's scenario as
    copying it for each, on frames of road users ahead, beside, behind,
    braking and slower."""
    shared = Evaluator(str(MAP))
    copied = Evaluator(str(MAP), EvaluatorSettings(share_frame=False))
    crime = list(CRIME_MEASURES)
    frames = [
        (on_road(50, 1.75, 15.0, 1), [on_road(80, 1.75, 5.0, 2)]),
        (on_road(40, 5.25, 12.0, 1), [on_road(55, 5.25, 12.0, 2), on_road(60, 1.75, 2.0, 3)]),
        (
            on_road(100, 1.75, 20.0, 1),
            [on_road(130, 1.75, 10.0, 2), on_road(90, 1.75, 25.0, 3), on_road(120, 5.25, 0.0, 4)],
        ),
    ]
    frames.append((on_road(50, 1.75, 14.0, 1), [braking(on_road(70, 1.75, 10.0, 5), 3.0)]))
    oncoming = replace(on_road(90, 1.75, -10.0, 6), yaw=HEADING + math.pi)
    frames.append((on_road(50, 1.75, 10.0, 1), [oncoming]))
    for ego, others in frames:
        assert shared.evaluate(ego, others, crime) == copied.evaluate(ego, others, crime)


def braking(actor: Actor, deceleration: float) -> Actor:
    """*actor* braking at *deceleration* m/s^2 along the road."""
    return replace(actor, ax=-deceleration * COS, ay=-deceleration * SIN)


def test_a_braking_lead_closes_the_gap() -> None:
    """CriMe 0.4 reads the lead's deceleration without its sign, as speeding
    up (TTC ``inf``, ALongReq ``0``); read with it, both copying and sharing
    the frame."""
    ego = on_road(50, 1.75, 15.0, 1)
    # A 20 m gap centre to centre less the two half lengths, the same speed.
    lead = braking(on_road(74.5, 1.75, 15.0, 2), 5.0)
    keys = ["crime_hw_m", "crime_ttc_s", "crime_a_long_req_mps2", "crime_btn"]
    for share_frame in (True, False):
        values, errors = Evaluator(str(MAP), EvaluatorSettings(share_frame=share_frame)).evaluate(
            ego, [lead], keys
        )
        assert errors == {}
        assert values["crime_hw_m"] == pytest.approx(20.0, abs=0.1)
        # 20 = 0.5 * 5 * t^2, before the lead stops (at 3 s).
        assert values["crime_ttc_s"] == pytest.approx(math.sqrt(8.0), abs=0.02)
        # The lead stops 22.5 m on: the ego stops behind it braking at
        # 15^2 / (2 * 42.5), less than the lead's own 5 m/s^2 (which CriMe's
        # constant acceleration, the lead never stopping, would ask for).
        assert values["crime_a_long_req_mps2"] == pytest.approx(-225.0 / 85.0, abs=0.01)
        assert values["crime_btn"] == pytest.approx(2.65 / 11.5, abs=1e-3)


def test_a_lead_stopping_before_the_ego_reaches_it(evaluator: Evaluator) -> None:
    """A lead braking to a stop stays where it stops rather than reversing,
    as the worker predicts every road user."""
    ego = on_road(50, 1.75, 5.0, 1)
    # A 10 m gap; the lead stops after 0.5 s and 0.5 m.
    lead = braking(on_road(64.5, 1.75, 2.0, 2), 4.0)
    values, errors = evaluator.evaluate(
        ego, [lead], ["crime_hw_m", "crime_ttc_s", "crime_a_long_req_mps2"]
    )
    assert errors == {}
    assert values["crime_hw_m"] == pytest.approx(10.0, abs=0.1)
    # The ego reaches where the lead stopped, 10.5 m on: not the 1.61 s of a
    # lead reversing.
    assert values["crime_ttc_s"] == pytest.approx(2.1, abs=0.02)
    assert values["crime_a_long_req_mps2"] == pytest.approx(-25.0 / 21.0, abs=0.01)


def test_a_queue_creeping_to_a_halt_is_no_conflict(evaluator: Evaluator) -> None:
    """A stopped ego 2 m behind a car creeping to a halt (4 cm on): CriMe's
    constant acceleration would bring the car back into the ego."""
    ego = on_road(50, 1.75, 0.0, 1)
    lead = braking(on_road(56.5, 1.75, 0.5, 2), 3.0)
    keys = ["crime_ttc_s", "crime_a_long_req_mps2", "crime_btn", "crime_a_lat_req_mps2"]
    values, errors = evaluator.evaluate(ego, [lead], keys)
    assert errors == {}
    assert values == {
        "crime_ttc_s": math.inf,
        "crime_a_long_req_mps2": 0.0,
        "crime_btn": 0.0,
        "crime_a_lat_req_mps2": 0.0,
    }


def test_a_braking_car_behind_needs_no_braking(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 10.0, 1)
    follower = braking(on_road(30, 1.75, 10.0, 2), 4.0)
    values, errors = evaluator.evaluate(
        ego, [follower], ["crime_ttc_s", "crime_a_long_req_mps2", "crime_btn"]
    )
    assert errors == {}
    assert values == {"crime_ttc_s": math.inf, "crime_a_long_req_mps2": 0.0, "crime_btn": 0.0}


def test_the_contact_time_stops_both_rather_than_reversing() -> None:
    from commonroad_metrics.evaluator import _contact_time

    # Constant speeds: the gap over the closing speed.
    assert _contact_time(20.0, 15.0, 0.0, 5.0, 0.0) == pytest.approx(2.0)
    # The ego stops 10 m on, short of a stopped car 12 m ahead.
    assert _contact_time(12.0, 10.0, -5.0, 0.0, 0.0) == math.inf
    # The lead stops 5 m on (at 1 s); the ego, braking too, reaches 20 m when
    # 10 t - t^2 = 20.
    assert _contact_time(15.0, 10.0, -2.0, 10.0, -10.0) == pytest.approx(5.0 - math.sqrt(5.0))
    # A car standing with its acceleration backwards stays (never reverses).
    assert _contact_time(10.0, 5.0, 0.0, 0.0, -3.0) == pytest.approx(2.0)
    # Already touching and closing.
    assert _contact_time(0.0, 5.0, 0.0, 0.0, 0.0) == 0.0
    # Opening.
    assert _contact_time(5.0, 5.0, 0.0, 10.0, 0.0) == math.inf


def test_an_oncoming_car_in_the_ego_lane_closes_the_gap() -> None:
    """A car coming the other way in the ego's lane reads as coming, not as
    going the ego's way."""
    ego = on_road(50, 1.75, 10.0, 1)
    oncoming = replace(on_road(94.5, 1.75, -10.0, 2), yaw=HEADING + math.pi)
    keys = ["crime_hw_m", "crime_ttc_s", "crime_a_long_req_mps2", "crime_btn"]
    for share_frame in (True, False):
        values, errors = Evaluator(str(MAP), EvaluatorSettings(share_frame=share_frame)).evaluate(
            ego, [oncoming], keys
        )
        assert errors == {}
        assert values["crime_hw_m"] == pytest.approx(40.0, abs=0.1)
        # Closing at 20 m/s.
        assert values["crime_ttc_s"] == pytest.approx(2.0, abs=0.02)
        # It keeps coming: the ego, braking at A, stops 10 / A s and 50 / A m
        # on, and must not be reached for the 3 s horizon after: the car,
        # 40 - 50 / A m off then, takes (40 - 50 / A) / 10 > 3 s, so A > 15.
        assert values["crime_a_long_req_mps2"] == pytest.approx(-15.0, abs=0.02)
        assert values["crime_btn"] == pytest.approx(15.0 / 11.5, abs=1e-3)
    # Braking at 2 m/s^2 itself, it stops 25 m on, at 5 s: within the horizon
    # after the ego stops, so the ego must stop short of that point, 15 m on.
    # (Not CriMe's speed matching -3, which leaves the ego moving as they meet.)
    braking_oncoming = replace(oncoming, ax=2.0 * COS, ay=2.0 * SIN)
    values, errors = Evaluator(str(MAP)).evaluate(ego, [braking_oncoming], keys)
    assert errors == {}
    assert values["crime_a_long_req_mps2"] == pytest.approx(-100.0 / 30.0, abs=0.01)
    # 5 m apart, 20 m/s closing: it reaches the ego within the horizon
    # however hard it brakes.
    close = replace(oncoming, x=ego.x + 9.5 * COS, y=ego.y + 9.5 * SIN)
    values, errors = Evaluator(str(MAP)).evaluate(ego, [close], keys)
    assert errors == {}
    assert values["crime_a_long_req_mps2"] == -math.inf
    assert values["crime_btn"] == math.inf


def test_an_ego_against_its_lane_reads_a_car_coming_at_it_head_on(evaluator: Evaluator) -> None:
    """#2625: an ego on a lanelet running the other way (overtaking through
    the oncoming lane) read the car coming at it head-on as behind it -- TTC,
    HW and THW inf, ALongReq and BTN 0 -- and Reach failed on it as reversing
    faster than it can.  The network is reversed then, and the frame reads as
    its mirror on a lane running the ego's way."""
    # CriMe's (the reachable set reads the road around the ego, which has two
    # lanes forward and one backward).
    keys = list(CRIME_MEASURES)
    # The ego in the backward lane going forward at 15 m/s, a car 60 m ahead
    # coming at 10 m/s: closing at 25 m/s over a 55.5 m gap.
    ego = on_road(40, -1.75, 15.0, 1)
    oncoming = replace(on_road(100, -1.75, -10.0, 2), yaw=HEADING + math.pi)
    against, errors = evaluator.evaluate(ego, [oncoming], MEASURES)
    assert errors == {}
    assert against["crime_hw_m"] == pytest.approx(55.5, abs=0.1)
    assert against["crime_ttc_s"] == pytest.approx(55.5 / 25.0, abs=0.02)
    assert against["crime_a_long_req_mps2"] < -10.0
    assert against["crime_btn"] > 0.85
    for key in ("reach_drivable_area_m2", "reach_drivable_area_sum_m2", "crime_wttr_s"):
        assert against[key] is not None and against[key] > 0.0
    # The same frame in a lane running the ego's way.
    mirror = replace(on_road(100, 1.75, -10.0, 2), yaw=HEADING + math.pi)
    along, errors = evaluator.evaluate(on_road(40, 1.75, 15.0, 1), [mirror], keys)
    assert errors == {}
    assert {k: against[k] for k in keys} == along
    # 30 m apart: a condition crime_ttc_s < 1.5 holds.
    close = replace(on_road(70, -1.75, -10.0, 2), yaw=HEADING + math.pi)
    values, errors = evaluator.evaluate(ego, [close], ["crime_ttc_s", "crime_btn"])
    assert errors == {}
    assert values["crime_ttc_s"] == pytest.approx(25.5 / 25.0, abs=0.02)
    assert values["crime_btn"] == math.inf


def test_an_ego_against_its_lane_follows_a_car_going_its_way(evaluator: Evaluator) -> None:
    """#2625: following a slower car through the oncoming lane reads as
    following it in a lane running the ego's way (test_following_a_slower_car),
    and an ego going the backward lane's own way is not reversed."""
    keys = ["crime_ttc_s", "crime_hw_m", "crime_a_long_req_mps2", "crime_thw_s", "crime_btn"]
    along, errors = evaluator.evaluate(
        on_road(50, 1.75, 15.0, 1), [on_road(80, 1.75, 5.0, 2)], keys
    )
    assert errors == {}
    against, errors = evaluator.evaluate(
        on_road(50, -1.75, 15.0, 1), [on_road(80, -1.75, 5.0, 2)], keys
    )
    assert errors == {}
    assert against == along
    backward = [
        replace(on_road(d, -1.75, -v, i), yaw=HEADING + math.pi)
        for d, v, i in ((80, 15.0, 1), (50, 5.0, 2))
    ]
    with_lane, errors = evaluator.evaluate(backward[0], backward[1:], keys)
    assert errors == {}
    assert with_lane == along
    assert evaluator._alignment(backward[0])[1] is False  # type: ignore[index]
    assert evaluator._alignment(on_road(50, -1.75, 15.0, 1))[1] is True  # type: ignore[index]


def test_a_reversed_network_keeps_its_links_consistent(evaluator: Evaluator) -> None:
    """#2625: every lanelet reversed -- bounds, sides, links -- so that the
    lanelets keep their driving directions to one another."""
    network = evaluator._local_network(0.0, 0.0, 0.0, reverse=True)
    one, two, three = (network.find_lanelet_by_id(i) for i in (1, 2, 3))
    # The backward lane now runs forward, its old right bound its left.
    assert three.center_vertices[0] == pytest.approx([-1.05, 1.4])
    assert three.center_vertices[-1] == pytest.approx([238.95, 181.4])
    original = evaluator._network.find_lanelet_by_id(3)
    assert three.left_vertices == pytest.approx(original.right_vertices[::-1])
    assert three.right_vertices == pytest.approx(original.left_vertices[::-1])
    # Left and right swap: lanelets 1 and 3, sharing their left bounds the
    # other way, share their right bounds now, still the other way.
    assert (one.adj_left, one.adj_right, one.adj_right_same_direction) == (2, 3, False)
    assert one.adj_left_same_direction is True
    assert (two.adj_left, two.adj_right, two.adj_right_same_direction) == (None, 1, True)
    assert (three.adj_left, three.adj_right, three.adj_right_same_direction) == (None, 1, False)


def test_a_slow_approach_beyond_the_horizon_needs_no_more_than_a_stop() -> None:
    """A road user that would reach a standing ego only long after the
    horizon is not one braking must avoid: a pedestrian crossing the lane a
    little towards the ego, a car rolling back."""
    evaluator = Evaluator(str(MAP))
    keys = ["crime_a_long_req_mps2", "crime_btn"]
    ego = on_road(50, 1.75, 10.0, 1)
    values = {}
    for degrees in (90.0, 95.0):
        yaw = HEADING + math.radians(degrees)
        pedestrian = replace(
            on_road(110, 1.75, 0.0, 2),
            kind="pedestrian",
            yaw=yaw,
            vx=1.4 * math.cos(yaw),
            vy=1.4 * math.sin(yaw),
            length=0.5,
            width=0.5,
        )
        values[degrees], errors = evaluator.evaluate(ego, [pedestrian], keys)
        assert errors == {}
    # Stopping short of it, 57.5 m ahead: 10^2 / (2 * 57.5); and about the
    # same with it coming 0.12 m/s towards the ego.
    assert values[90.0]["crime_a_long_req_mps2"] == pytest.approx(-0.87, abs=0.01)
    assert values[95.0]["crime_a_long_req_mps2"] == pytest.approx(-0.90, abs=0.005)
    assert values[95.0]["crime_btn"] < 0.1
    # A stopped ego, a car 40 m ahead rolling back at 0.2 m/s (TTC 200 s).
    rolling = replace(on_road(94.5, 1.75, 0.0, 2), vx=-0.2 * COS, vy=-0.2 * SIN)
    values_rolling, errors = evaluator.evaluate(on_road(50, 1.75, 0.0, 1), [rolling], keys)
    assert errors == {}
    assert values_rolling == {"crime_a_long_req_mps2": 0.0, "crime_btn": 0.0}


def test_the_required_deceleration_is_the_least_that_avoids_contact() -> None:
    """ALongReq in the model TTC reads: each holding its acceleration until it
    stops.  Continuous across a lead's acceleration of 0 on an opening gap,
    where CriMe's formula reads -v_rel^2 / (2 gap) for a lead that never comes
    back."""
    from commonroad_metrics.evaluator import _contact_time, _required_deceleration

    # A stopped ego, a lead pulling away at 10 m/s 2 m ahead.
    for a_other in (0.0, 0.01, -0.01):
        assert _required_deceleration(2.0, 0.0, 10.0, a_other, 1) == 0.0
    # The ego at 10 m/s, a lead pulling away at 15 m/s 20 m ahead.
    for a_other in (0.0, 0.01):
        assert _required_deceleration(20.0, 10.0, 15.0, a_other, 1) == 0.0
    # ... braking slightly: it stops 15^2 / 0.02 = 11250 m on, and the ego
    # must stop behind that; next to nothing.
    assert _required_deceleration(20.0, 10.0, 15.0, -0.01, 1) == pytest.approx(
        -100.0 / (2 * 11270.0), rel=1e-6
    )
    # A closing gap, a lead at constant speed: CriMe's v_rel^2 / (2 gap).
    assert _required_deceleration(25.5, 15.0, 5.0, 0.0, 1) == pytest.approx(-100.0 / 51.0)
    # Cars coming the other way, braking to a stop where the ego must stop
    # short of: 40 - 25 m, 2 - 0.9 m, 20 - 10 m ahead.
    cases = [
        (40.0, 10.0, -10.0, 2.0, -100.0 / 30.0),
        (2.0, 20.0, -3.0, 5.0, -400.0 / 2.2),
        (20.0, 20.0, -10.0, 5.0, -20.0),
    ]
    for gap, v_ego, v_other, a_other, expected in cases:
        a_req = _required_deceleration(gap, v_ego, v_other, a_other, 1)
        assert a_req == pytest.approx(expected, rel=1e-6)
        assert _contact_time(gap, v_ego, a_req, v_other, a_other) == math.inf
        assert _contact_time(gap, v_ego, a_req * 0.99, v_other, a_other) < math.inf
    # One that reaches the ego even stopped.
    assert _required_deceleration(5.0, 10.0, -10.0, 1.0, 1) == -math.inf
    # Within a horizon: the cars above stop within 3 s of the ego stopping.
    for gap, v_ego, v_other, a_other, expected in cases:
        assert _required_deceleration(gap, v_ego, v_other, a_other, 1, 3.0) == pytest.approx(
            expected, rel=1e-6
        )
    assert _required_deceleration(25.5, 15.0, 5.0, 0.0, 1, 3.0) == pytest.approx(-100.0 / 51.0)
    # A car coming at a standing ego, reaching it only after the horizon.
    assert _required_deceleration(40.0, 0.0, -0.2, 0.0, 1, 3.0) == 0.0
    assert _required_deceleration(5.0, 10.0, -10.0, 0.0, 1, 3.0) == -math.inf
    # Cars coming at constant speed: the ego, braking at A from v, stops
    # v / A s and v^2 / (2 A) m on, and must not be reached for 3 s after,
    # gap - v^2 / (2 A) > u (v / A + 3).
    for gap, v_ego, u in [(200.0, 20.0, 10.0), (120.0, 20.0, 10.0), (100.0, 25.0, 5.0)]:
        expected = -(v_ego**2 / 2 + u * v_ego) / (gap - 3.0 * u)
        a_req = _required_deceleration(gap, v_ego, -u, 0.0, 1, 3.0)
        assert a_req == pytest.approx(expected, rel=1e-6)
    assert _required_deceleration(200.0, 20.0, -10.0, 0.0, 1, 3.0) == pytest.approx(
        -2.353, abs=1e-3
    )
    # One behind.
    assert _required_deceleration(math.inf, 10.0, 10.0, -4.0, 1) == 0.0


_LONG_STRAIGHT = """<?xml version="1.0" encoding="UTF-8"?>
<commonRoad timeStepSize="0.1" commonRoadVersion="2020a" author="test" affiliation=""
  source="test" benchmarkID="ZAM_Long-1_1_T-1" date="2026-01-01">
  <scenarioTags><simulated/></scenarioTags>
  <lanelet id="1">
    <leftBound>
      <point><x>0.0</x><y>3.5</y></point>
      <point><x>400.0</x><y>3.5</y></point>
    </leftBound>
    <rightBound>
      <point><x>0.0</x><y>0.0</y></point>
      <point><x>400.0</x><y>0.0</y></point>
    </rightBound>
    <laneletType>urban</laneletType>
  </lanelet>
</commonRoad>
"""


def test_a_long_straight_lanelet_is_kept_from_its_middle(tmp_path: Path) -> None:
    """A straight lanelet is just its two end points: 200 m from both, the
    ego is still on it."""
    path = tmp_path / "long.xml"
    path.write_text(_LONG_STRAIGHT)
    evaluator = Evaluator(str(path), EvaluatorSettings(radius_m=100.0))
    ego = Actor(1, "car", 200.0, 1.75, 0.0, vx=15.0)
    lead = Actor(2, "car", 230.0, 1.75, 0.0, vx=5.0)
    keys = ["crime_ttc_s", "crime_hw_m", "reach_drivable_area_m2"]
    values, errors = evaluator.evaluate(ego, [lead], keys)
    assert errors == {}
    assert values["crime_hw_m"] == pytest.approx(25.5, abs=0.1)
    assert values["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
    assert values["reach_drivable_area_m2"] > 0.0


def test_the_reachable_set_reads_the_ego_footprint(evaluator: Evaluator) -> None:
    """Reach inflates the other road users by the ego's half width (its
    inscribed circle) and approximates the ego by discs of its own box, not
    its default vehicle's."""
    from commonroad_metrics.evaluator import _set_ego_footprint

    config = copy.deepcopy(evaluator._reach_base_config())
    _set_ego_footprint(config, 5.0, 2.1)
    assert config.vehicle.ego.radius_inflation == pytest.approx(1.05)
    assert config.vehicle.ego.radius_disc == pytest.approx(math.hypot(5.0 / 6, 1.05))
    assert config.vehicle.ego.circle_distance == pytest.approx(5.0 * 2 / 3)

    def area(width: float) -> float:
        ego = replace(on_road(50, 1.75, 15.0, 1), width=width)
        values, errors = evaluator.evaluate(
            ego,
            [on_road(70, 1.75, 0.0, 2), on_road(70, 5.25, 0.0, 3)],
            ["reach_drivable_area_m2"],
        )
        assert errors == {}
        return values["reach_drivable_area_m2"]

    assert area(2.1) < area(1.6)


def test_a_reversing_ego_reaches_backwards(evaluator: Evaluator) -> None:
    forward, _ = evaluator.evaluate(on_road(50, 1.75, 3.0, 1), [], ["reach_drivable_area_m2"])
    backward, errors = evaluator.evaluate(
        on_road(50, 1.75, -3.0, 1), [], ["reach_drivable_area_m2"]
    )
    assert errors == {}
    assert backward["reach_drivable_area_m2"] > 0.0
    assert backward["reach_drivable_area_m2"] != forward["reach_drivable_area_m2"]
    # Faster backwards than Reach's default vehicle reverses (13.9 m/s).
    fast, errors = evaluator.evaluate(on_road(50, 1.75, -20.0, 1), [], ["reach_drivable_area_m2"])
    assert errors == {}
    assert fast["reach_drivable_area_m2"] > 0.0


def turned(actor: Actor, degrees: float) -> Actor:
    """*actor* heading *degrees* off its lane (left of it when positive), at
    its speed."""
    speed = math.hypot(actor.vx, actor.vy)
    yaw = actor.yaw + math.radians(degrees)
    return replace(actor, yaw=yaw, vx=speed * math.cos(yaw), vy=speed * math.sin(yaw))


def test_a_lane_change_at_speed_has_a_drivable_area(evaluator: Evaluator) -> None:
    """#4075: 10 degrees off its lane at 25 m/s the ego crosses it at
    4.34 m/s, past Reach's default lateral bounds of +-4 m/s, which Reach
    refused the ego's initial state with ("Initial lateral velocity ...
    exceeds valid velocity interval"): every Reach measure ``None`` in exactly
    the frames of lane changes and evasive steering."""
    reach = ["reach_drivable_area_m2", "reach_drivable_area_sum_m2", "crime_wttr_s"]
    for degrees in (10.0, -10.0):
        # From the lane it heads away from, with the other forward lane (or
        # the oncoming one) to go into.
        right = 5.25 if degrees > 0 else 1.75
        ego = turned(on_road(50, right, 25.0, 1), degrees)
        values, errors = evaluator.evaluate(ego, [on_road(90, right, 5.0, 2)], reach)
        assert errors == {}, degrees
        assert values["reach_drivable_area_sum_m2"] > 0.0
        assert values["reach_drivable_area_m2"] is not None
    ego = turned(on_road(50, 5.25, 25.0, 1), 10.0)
    values, errors = evaluator.evaluate(ego, [on_road(90, 5.25, 5.0, 2)], reach)
    assert values["reach_drivable_area_m2"] > 0.0
    # WTTR's reachable sets start from the ego's predicted states, as fast
    # across the lane: a stopped car in its way ahead.
    values, errors = evaluator.evaluate(ego, [on_road(75, 1.75, 0.0, 2)], ["crime_wttr_s"])
    assert errors == {}
    assert 0.0 <= values["crime_wttr_s"] < math.inf


def test_a_lateral_speed_within_reach_bounds_leaves_them_as_they_are(
    evaluator: Evaluator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lateral bounds are widened only for an ego beyond them, so a frame
    Reach took before #4075 reads as it did: at 20 m/s, 10 degrees off its
    lane (3.47 m/s across it), the bounds Reach is given are its defaults."""
    import commonroad_reach.data_structure.reach.reach_interface as reach_interface

    seen: list[tuple[float, float]] = []
    made = reach_interface.ReachableSetInterface

    def recording(config: Any) -> Any:
        seen.append((config.vehicle.ego.v_lat_min, config.vehicle.ego.v_lat_max))
        return made(config)

    monkeypatch.setattr(reach_interface, "ReachableSetInterface", recording)
    base = evaluator._reach_base_config().vehicle.ego
    ego = turned(on_road(50, 1.75, 20.0, 1), 10.0)
    _, errors = evaluator.evaluate(ego, [on_road(90, 1.75, 5.0, 2)], ["reach_drivable_area_m2"])
    assert errors == {}
    assert seen == [(base.v_lat_min, base.v_lat_max)]
    seen.clear()
    ego = turned(on_road(50, 5.25, 25.0, 1), 10.0)
    _, errors = evaluator.evaluate(ego, [], ["reach_drivable_area_m2"])
    assert errors == {}
    ((low, high),) = seen
    assert high == pytest.approx(25.0 * math.sin(math.radians(10.0)) + 1.0, abs=1e-3)
    assert low == -high


def test_the_threat_numbers_are_the_required_accelerations_over_the_most(
    evaluator: Evaluator,
) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    lead = on_road(80, 1.75, 5.0, 2)
    values, errors = evaluator.evaluate(
        ego,
        [lead],
        ["crime_a_long_req_mps2", "crime_a_lat_req_mps2", "crime_btn", "crime_stn"],
    )
    assert errors == {}
    # CriMe's most a car can brake and steer: 11.5 and 8 m/s^2.
    assert values["crime_btn"] == pytest.approx(-values["crime_a_long_req_mps2"] / 11.5, abs=1e-3)
    assert values["crime_stn"] == pytest.approx(abs(values["crime_a_lat_req_mps2"]) / 8.0, abs=1e-3)


def _stopped_lead(right: float, drift_right: float = 0.0) -> Actor:
    """A car stopped 30 m ahead of the ego of :func:`_a_lat_req`, *right*
    metres right of the ego's line, moving *drift_right* m/s to the right."""
    lead = on_road(80, 1.75 + right, 0.0, 2)
    return replace(lead, vx=drift_right * SIN, vy=-drift_right * COS)


def _a_lat_req(evaluator: Evaluator, lead: Actor) -> dict[str, float]:
    ego = on_road(50, 1.75, 10.0, 1)
    values, errors = evaluator.evaluate(
        ego, [lead], ["crime_ttc_s", "crime_a_lat_req_mps2", "crime_stn"]
    )
    assert errors == {}
    assert values["crime_ttc_s"] == pytest.approx(2.55, abs=0.01)
    assert values["crime_stn"] == pytest.approx(values["crime_a_lat_req_mps2"] / 8.0, abs=1e-3)
    return values


# Jansson's required lateral acceleration (2005, Sec. 5.3.8): the ego at
# 10 m/s, a car stopped 30 m ahead (TTC 2.55 s), the two half widths 1.8 m.
_TTC_SQ = 2.55**2


def test_a_lat_req_of_a_centred_lead_clears_it_by_the_two_half_widths(
    evaluator: Evaluator,
) -> None:
    values = _a_lat_req(evaluator, _stopped_lead(0.0))
    assert values["crime_a_lat_req_mps2"] == pytest.approx(2 * 1.8 / _TTC_SQ, abs=0.01)  # 0.55


@pytest.mark.parametrize("right", [1.2, -1.2], ids=["right", "left"])
def test_a_lat_req_of_an_offset_lead_clears_it_on_the_near_side(
    evaluator: Evaluator, right: float
) -> None:
    """The lateral distance is the ego's to the other road user, not the
    ego's to itself (#3404): a lead 1.2 m off the ego's line is cleared by
    steering the 0.6 m left to its near side, whichever side it is on."""
    values = _a_lat_req(evaluator, _stopped_lead(right))
    assert values["crime_a_lat_req_mps2"] == pytest.approx(2 * (1.8 - 1.2) / _TTC_SQ, abs=0.01)


@pytest.mark.parametrize(
    ("right", "drift_right", "expected"),
    [
        # Centred, drifting right 0.3 m/s: 0.77 m right at TTC, so the ego
        # clears its left edge by steering 1.8 - 0.77 m left.
        (0.0, 0.3, 2 * (1.8 - 0.3 * 2.55) / _TTC_SQ),
        # 1.2 m right, drifting left 0.3 m/s: 0.43 m right at TTC.
        (1.2, -0.3, 2 * (1.8 - 1.2 + 0.3 * 2.55) / _TTC_SQ),
        # Drifting out of the ego's path, 5.1 m (2 m/s) or 1.97 m (1.2 m
        # off, 0.3 m/s) right at TTC, beyond the 1.8 m: the ego needs
        # none, where Jansson's formula would steer it 3.3 m right, onto
        # the lead's left edge (1.02 m/s^2), or 0.17 m right.
        (0.0, 2.0, 0.0),
        (1.2, 0.3, 0.0),
    ],
    ids=["centred-drifting-right", "right-drifting-in", "drifting-away", "right-drifting-away"],
)
def test_a_lat_req_reads_the_lead_moving_across_the_lane(
    evaluator: Evaluator, right: float, drift_right: float, expected: float
) -> None:
    """The lateral relative velocity is taken across the lane in the turned
    frame, not scaled by the sine of the lane's heading, about 0 there
    (#3404)."""
    values = _a_lat_req(evaluator, _stopped_lead(right, drift_right))
    assert values["crime_a_lat_req_mps2"] == pytest.approx(expected, abs=0.01)


OVERLAP_MEASURES = [
    "crime_hw_m",
    "crime_thw_s",
    "crime_ttc_s",
    "crime_a_long_req_mps2",
    "crime_btn",
    "crime_a_lat_req_mps2",
    "crime_stn",
]


@pytest.mark.parametrize("centre_gap", [4.0, 2.0, 0.0], ids=["4m", "2m", "level"])
def test_a_car_overlapping_the_ego_from_ahead_is_a_collision(
    evaluator: Evaluator, centre_gap: float
) -> None:
    """#2290: CriMe read the negative headway of a car whose box overlaps the
    ego's as one behind (TTC inf, ALongReq 0): the most critical frames as
    the least.  Overlapping from ahead, it is touching: the gap is closed."""
    ego = on_road(50, 1.75, 15.0, 1)
    lead = on_road(50 + centre_gap, 1.75, 5.0, 2)
    values, errors = evaluator.evaluate(ego, [lead], OVERLAP_MEASURES)
    assert errors == {}
    assert values == {
        "crime_hw_m": 0.0,
        "crime_thw_s": 0.0,
        "crime_ttc_s": 0.0,
        "crime_a_long_req_mps2": -math.inf,
        "crime_btn": math.inf,
        "crime_a_lat_req_mps2": math.inf,
        "crime_stn": math.inf,
    }


def test_a_car_touching_the_ego_from_ahead_is_a_collision(evaluator: Evaluator) -> None:
    """#2290: bumper to bumper (4.5 m long, 4.5 m apart) read as one behind."""
    ego = on_road(50, 1.75, 15.0, 1)
    values, errors = evaluator.evaluate(ego, [on_road(54.5, 1.75, 5.0, 2)], OVERLAP_MEASURES)
    assert errors == {}
    assert values["crime_hw_m"] == pytest.approx(0.0, abs=0.01)
    assert values["crime_ttc_s"] == 0.0
    assert values["crime_a_long_req_mps2"] == -math.inf
    assert values["crime_btn"] == math.inf
    # Just short of touching, closing at 10 m/s: about to.
    near, errors = evaluator.evaluate(ego, [on_road(54.6, 1.75, 5.0, 2)], ["crime_ttc_s"])
    assert errors == {}
    assert 0.0 < near["crime_ttc_s"] <= 0.02


def test_a_car_overlapping_the_ego_and_pulling_away(evaluator: Evaluator) -> None:
    """#2290: an overlapping lead faster than the ego is touching, but the gap
    opens: no contact to come, no braking needed."""
    ego = on_road(50, 1.75, 5.0, 1)
    values, errors = evaluator.evaluate(
        ego,
        [on_road(54, 1.75, 15.0, 2)],
        ["crime_hw_m", "crime_ttc_s", "crime_a_long_req_mps2", "crime_btn"],
    )
    assert errors == {}
    assert values == {
        "crime_hw_m": 0.0,
        "crime_ttc_s": math.inf,
        "crime_a_long_req_mps2": 0.0,
        "crime_btn": 0.0,
    }


def test_a_car_overlapping_the_ego_from_ahead_and_aside_is_a_collision(
    evaluator: Evaluator,
) -> None:
    """#2290: boxes overlapping by a corner, 1 m apart sideways."""
    ego = on_road(50, 1.75, 15.0, 1)
    values, errors = evaluator.evaluate(ego, [on_road(52, 2.75, 5.0, 2)], OVERLAP_MEASURES)
    assert errors == {}
    assert values["crime_hw_m"] == 0.0
    assert values["crime_ttc_s"] == 0.0
    assert values["crime_btn"] == math.inf


@pytest.mark.parametrize(
    ("ego_right", "other_distance", "other_right"),
    [(1.75, 52.0, 3.7), (3.0, 51.0, 5.25), (3.3, 50.0, 5.25)],
    ids=["straddling-the-line", "ego-changing-lanes", "level"],
)
def test_a_car_beside_the_ego_in_a_shared_lanelet_is_no_collision(
    evaluator: Evaluator, ego_right: float, other_distance: float, other_right: float
) -> None:
    """#2290 review: CriMe takes a road user in the ego's lane by any lanelet
    their boxes share, so a car beside the ego, its centre ahead and the
    boxes apart sideways, has a negative headway too: no contact."""
    ego = on_road(50, ego_right, 15.0, 1)
    other = on_road(other_distance, other_right, 5.0, 2)
    values, errors = evaluator.evaluate(ego, [other], OVERLAP_MEASURES)
    assert errors == {}
    assert values == {
        "crime_hw_m": math.inf,
        "crime_thw_s": math.inf,
        "crime_ttc_s": math.inf,
        "crime_a_long_req_mps2": 0.0,
        "crime_btn": 0.0,
        "crime_a_lat_req_mps2": 0.0,
        "crime_stn": 0.0,
    }


@pytest.mark.parametrize("centre_gap", [-2.0, -4.0, -20.0], ids=["overlap", "deep", "far"])
def test_a_car_behind_the_ego_is_still_no_conflict(evaluator: Evaluator, centre_gap: float) -> None:
    """#2290: only a road user whose centre is behind the ego's -- one hitting
    it from behind too -- reads HW inf: no braking of the ego's avoids it."""
    ego = on_road(50, 1.75, 5.0, 1)
    follower = on_road(50 + centre_gap, 1.75, 15.0, 2)
    values, errors = evaluator.evaluate(ego, [follower], OVERLAP_MEASURES)
    assert errors == {}
    assert values == {
        "crime_hw_m": math.inf,
        "crime_thw_s": math.inf,
        "crime_ttc_s": math.inf,
        "crime_a_long_req_mps2": 0.0,
        "crime_btn": 0.0,
        "crime_a_lat_req_mps2": 0.0,
        "crime_stn": 0.0,
    }


@pytest.mark.parametrize(
    ("reach_settings", "message"),
    [
        # The example the README and the docstring gave (#2290).
        (
            {"planning": {"size_grid": 0.3}},
            "reach_settings['planning']['size_grid']: CommonRoad-Reach's 'planning' "
            "section has no key 'size_grid'",
        ),
        (
            {"reachable_set": {"size_gird": 0.3}},
            "reach_settings['reachable_set']['size_gird']:",
        ),
        (
            {"planing": {"steps_computation": 5}},
            "reach_settings['planing']: CommonRoad-Reach's configuration has no section",
        ),
        (
            {"config_omega": {}},
            "reach_settings['config_omega']: CommonRoad-Reach's configuration has no section",
        ),
        (
            {"vehicle": {"ego": 1.0}},
            "reach_settings['vehicle']['ego']: vehicle.ego is a section",
        ),
        (
            {"reachable_set": 0.3},
            "reach_settings['reachable_set'] must be a mapping",
        ),
    ],
)
def test_reach_settings_refuse_what_reach_does_not_have(
    reach_settings: dict[str, Any], message: str
) -> None:
    """#2290: a misspelled or misplaced key was set where nothing read it."""
    with pytest.raises(ValueError, match=re.escape(message)):
        Evaluator(str(MAP), EvaluatorSettings(reach_settings=reach_settings))


@pytest.mark.parametrize(
    ("key", "hint"),
    [
        ("dt", " (use the settings' dt)"),
        ("step_start", ""),
        ("steps_computation", " (use the settings' horizon_steps)"),
        ("CLCS", ""),
        ("lanelet_network", ""),
    ],
)
def test_reach_settings_refuse_what_the_worker_sets(key: str, hint: str) -> None:
    """#2625: planning.dt was applied over the worker's, so Reach stepped past
    the end of the road users' trajectories; the steps were overwritten for
    every reachable set."""
    message = (
        f"reach_settings['planning'][{key!r}]: planning.{key} is set by the worker for "
        f"every reachable set and cannot be overridden{hint}"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        Evaluator(str(MAP), EvaluatorSettings(reach_settings={"planning": {key: 1}}))


def test_reach_settings_set_reach_configuration() -> None:
    evaluator = Evaluator(
        str(MAP), EvaluatorSettings(reach_settings={"reachable_set": {"size_grid": 0.5}})
    )
    assert evaluator._reach_base_config().reachable_set.size_grid == 0.5


def test_the_worker_refuses_unknown_reach_settings_at_init() -> None:
    """#2290: refused by init, not by every frame's Reach measures after it."""
    requests = [
        {
            "op": "init",
            "map": str(MAP),
            "settings": {"reach_settings": {"planning": {"size_grid": 0.3}}},
        },
        {"op": "evaluate", "measures": ["reach_drivable_area_m2"], "ego": {}},
    ]
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    stdout = io.StringIO()
    serve(stdin, stdout)
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert answers[0]["ok"] is False
    assert answers[0]["error"].startswith("ValueError: reach_settings['planning']['size_grid']: ")
    assert answers[1] == {"ok": False, "error": "evaluate before init"}


def test_the_worst_case_time_to_react(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    # Closing at 10 m/s on a 25.5 m gap, the next lane free: time to react,
    # but less than until they would meet.
    values, errors = evaluator.evaluate(
        ego, [on_road(80, 1.75, 5.0, 2)], ["crime_wttr_s", "crime_ttc_s"]
    )
    assert errors == {}
    assert 0.0 < values["crime_wttr_s"] < values["crime_ttc_s"]
    # Both lanes blocked 40 m ahead: less time than with a lane to swerve into
    # and a car going away.
    blocked, _ = evaluator.evaluate(
        ego, [on_road(90, 1.75, 0.0, 2), on_road(90, 5.25, 0.0, 3)], ["crime_wttr_s"]
    )
    assert 0.0 < blocked["crime_wttr_s"] < values["crime_wttr_s"]
    # Both lanes blocked 12 m ahead at 15 m/s: no way is left.
    trapped, _ = evaluator.evaluate(
        ego, [on_road(62, 1.75, 0.0, 2), on_road(62, 5.25, 0.0, 3)], ["crime_wttr_s"]
    )
    assert trapped["crime_wttr_s"] == 0.0


def test_no_collision_ahead_leaves_all_the_time_to_react(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    alone, _ = evaluator.evaluate(ego, [], ["crime_wttr_s"])
    beside, _ = evaluator.evaluate(ego, [on_road(80, 5.25, 5.0, 2)], ["crime_wttr_s"])
    assert alone["crime_wttr_s"] == math.inf
    assert beside["crime_wttr_s"] == math.inf


def test_the_time_to_react(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    keys = ["crime_ttr_s", "crime_wttr_s", "crime_ttc_s"]
    values, errors = evaluator.evaluate(ego, [on_road(80, 1.75, 5.0, 2)], keys)
    assert errors == {}
    # Simulated manoeuvres under-approximate what the reachable set leaves.
    assert 0.0 < values["crime_ttr_s"] <= values["crime_wttr_s"] < values["crime_ttc_s"]
    # No manoeuvre is left: 0, not CriMe's -inf.
    trapped, _ = evaluator.evaluate(
        ego, [on_road(62, 1.75, 0.0, 2), on_road(62, 5.25, 0.0, 3)], ["crime_ttr_s"]
    )
    assert trapped["crime_ttr_s"] == 0.0


def test_the_time_to_brake(evaluator: Evaluator) -> None:
    ego = on_road(50, 1.75, 15.0, 1)
    keys = ["crime_ttb_s", "crime_ttc_s"]
    values, errors = evaluator.evaluate(ego, [on_road(80, 1.75, 5.0, 2)], keys)
    assert errors == {}
    assert 0.0 < values["crime_ttb_s"] < values["crime_ttc_s"]
    # Braking at full no longer avoids a car standing 12 m ahead at 15 m/s:
    # 0, not CriMe's -inf.
    trapped, errors = evaluator.evaluate(ego, [on_road(62, 1.75, 0.0, 2)], ["crime_ttb_s"])
    assert errors == {}
    assert trapped["crime_ttb_s"] == 0.0
    # In contact already (CriMe's TTC* 0): 0 too.
    touching, errors = evaluator.evaluate(ego, [on_road(53, 1.75, 0.0, 2)], ["crime_ttb_s"])
    assert errors == {}
    assert touching["crime_ttb_s"] == 0.0


def test_no_one_ahead_in_the_lane_reads_none_is(evaluator: Evaluator) -> None:
    """With a road user beside the ego but none ahead in its lane, the lane
    measures read that none is (inf, or 0); with no road user at all, the
    road-user measures read nothing."""
    ego = on_road(50, 1.75, 15.0, 1)
    keys = [
        "crime_ttc_s",
        "crime_thw_s",
        "crime_hw_m",
        "crime_a_long_req_mps2",
        "crime_a_lat_req_mps2",
        "crime_btn",
        "crime_stn",
    ]
    beside, errors = evaluator.evaluate(ego, [on_road(80, 5.25, 15.0, 2)], keys)
    assert errors == {}
    assert beside == {
        "crime_ttc_s": math.inf,
        "crime_thw_s": math.inf,
        "crime_hw_m": math.inf,
        "crime_a_long_req_mps2": 0.0,
        "crime_a_lat_req_mps2": 0.0,
        "crime_btn": 0.0,
        "crime_stn": 0.0,
    }
    alone, _ = evaluator.evaluate(ego, [], keys)
    assert alone == dict.fromkeys(keys)


def test_workers_started_together_import_reach_one_at_a_time(tmp_path: Path) -> None:
    """CommonRoad-Reach compiles a Cython module into ~/.pyxbld on its first
    import: workers that start together must not load each other's
    half-built module (unlocked, about 2 in 5 of 8 such processes failed)."""
    code = (
        "from commonroad_metrics.evaluator import _import_reach\n"
        "_import_reach()\n"
        "import commonroad_crime.measure\n"
    )
    env = {**os.environ, "HOME": str(tmp_path)}
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for _ in range(6)
    ]
    outputs = [worker.communicate(timeout=600)[0] for worker in workers]
    assert [worker.returncode for worker in workers] == [0] * len(workers), outputs


#: Runs the worker's main() with a handler that, before answering, writes to
#: descriptor 1 as C or C++ code would, and to sys.stdout as print() does.
_NOISY_MAIN = """
import os, sys
from commonroad_metrics import worker

def handle(self, request):
    os.write(1, b"from C++ on descriptor 1\\n")
    print("from print()")
    return {"ok": True, "op": request.get("op")}

worker.Worker.handle = handle
raise SystemExit(worker.main([]))
"""


def test_writes_to_descriptor_1_do_not_break_into_the_answers() -> None:
    """#1954: the answers go to a duplicate of the output, and descriptor 1
    to the standard error, so a C++ write to it cannot corrupt an answer."""
    requests = [{"op": "evaluate"}, {"op": "close"}]
    done = subprocess.run(
        [sys.executable, "-c", _NOISY_MAIN],
        input="".join(json.dumps(r) + "\n" for r in requests),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    answers = [json.loads(line) for line in done.stdout.splitlines()]
    assert answers == [{"ok": True, "op": "evaluate"}, {"ok": True, "op": "close"}]
    assert done.stderr.count("from C++ on descriptor 1") == 2
    assert done.stderr.count("from print()") == 2


# ----------------------------------------------------------------------
# Curved lanes
# ----------------------------------------------------------------------


Line = list[tuple[float, float]]
Bends = dict[tuple[float, int], tuple[Evaluator, Line]]


def _bend(radius: float, sign: int, heading: float = 0.3, n: int = 301) -> Line:
    """The centre line of a lane bending left (*sign* +1) or right (-1) at
    *radius* metres, a vertex every metre, from the origin heading *heading*."""
    cx, cy = -sign * radius * math.sin(heading), sign * radius * math.cos(heading)
    start = heading - sign * math.pi / 2
    angles = [start + sign * s / radius for s in range(n)]
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]


def _write_lane(path: Path, centre: Line) -> None:
    """One 3.5 m lanelet around *centre*, as a CommonRoad scenario."""
    import numpy as np
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.planning.planning_problem import PlanningProblemSet
    from commonroad.scenario.lanelet import Lanelet, LaneletNetwork, LaneletType
    from commonroad.scenario.scenario import Scenario, ScenarioID

    c = np.asarray(centre)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    normal = np.stack([-d[:, 1], d[:, 0]], axis=1)
    lanelet = Lanelet(c + 1.75 * normal, c, c - 1.75 * normal, 1, lanelet_type={LaneletType.URBAN})
    network = LaneletNetwork()
    network.add_lanelet(lanelet)
    scenario = Scenario(0.1, ScenarioID(country_id="ZAM", map_name="Bend", map_id=1))
    scenario.add_objects(network)
    writer = CommonRoadFileWriter(scenario, PlanningProblemSet(), "test", "test", "test", set())
    writer.write_to_file(str(path), OverwriteExistingFile.ALWAYS)


def _on_line(centre: Line, at: float, speed: float, actor_id: int) -> Actor:
    """A car on the centre line *at* vertices along it (a fraction is that far
    into the segment), heading along that segment at *speed* m/s."""
    i = int(at)
    (ax, ay), (bx, by) = centre[i], centre[i + 1]
    yaw = math.atan2(by - ay, bx - ax)
    f = at - i
    return Actor(
        actor_id,
        "car",
        ax + f * (bx - ax),
        ay + f * (by - ay),
        yaw,
        vx=speed * math.cos(yaw),
        vy=speed * math.sin(yaw),
        length=4.5,
        width=1.8,
    )


@pytest.fixture(scope="module")
def bends(tmp_path_factory: pytest.TempPathFactory) -> Bends:
    made: Bends = {}
    for radius in (100.0, 300.0):
        for sign in (1, -1):
            centre = _bend(radius, sign)
            path = tmp_path_factory.mktemp("bend") / "bend.xml"
            _write_lane(path, centre)
            made[radius, sign] = Evaluator(str(path)), centre
    return made


@pytest.mark.parametrize(
    ("radius", "sign", "into"),
    [
        # On a vertex, and inside a segment where CriMe's headings either
        # side of the ego straddle 0 and its interpolation read ~2pi off:
        # TTC 66.65 or inf, ALongReq and BTN 0, on the right bend at R=300;
        # TTC inf or 4.22 on the left bend at R=100.
        (300.0, -1, 0.0),
        (300.0, -1, 0.5),
        (300.0, -1, 0.75),
        (300.0, 1, 0.0),
        (300.0, 1, 0.5),
        (100.0, -1, 0.75),
        (100.0, 1, 0.0),
        (100.0, 1, 0.6),
        (100.0, 1, 0.75),
    ],
)
def test_following_a_slower_car_round_a_bend(
    bends: Bends,
    radius: float,
    sign: int,
    into: float,
) -> None:
    """The lead 30 m ahead along the lane less how far the ego is into its
    segment: on a gentle bend, nearly what the same gap reads on a straight."""
    evaluator, centre = bends[radius, sign]
    ego = _on_line(centre, 100 + into, 15.0, 1)
    lead = _on_line(centre, 130, 5.0, 2)
    keys = ["crime_ttc_s", "crime_a_long_req_mps2", "crime_btn"]
    values, errors = evaluator.evaluate(ego, [lead], keys)
    assert errors == {}
    gap = 25.5 - into  # bumper to bumper, along the lane
    assert values["crime_ttc_s"] == pytest.approx(gap / 10.0, abs=0.1)
    assert values["crime_a_long_req_mps2"] == pytest.approx(-(10.0**2) / (2 * gap), abs=0.15)
    assert values["crime_btn"] == pytest.approx(-values["crime_a_long_req_mps2"] / 11.5, abs=1e-3)
    assert values["crime_btn"] > 0.1


def _tight_bend(tmp_path: Path, radius: float) -> tuple[Evaluator, Line]:
    """An evaluator on a lane bending left at *radius* metres, a little under
    half a turn long."""
    centre = _bend(radius, 1, n=int(radius * math.pi * 0.9))
    path = tmp_path / f"bend{int(radius)}.xml"
    _write_lane(path, centre)
    return Evaluator(str(path)), centre


@pytest.mark.parametrize(("radius", "gap"), [(30.0, 40), (40.0, 40), (60.0, 45)])
def test_thw_follows_a_tight_bend(tmp_path: Path, radius: float, gap: int) -> None:
    """#3132: THW advances the ego along the lane, not each of its straight
    predicted positions projected onto it -- which falls out of the frame's
    domain (an error at R=30) or ever further behind the distance driven
    (inf at R=40 and R=60) -- so it reads what HW and TTC read.

    THW is the first step at which the ego's front, at 15 m/s, is past where
    the lead's rear is now: the bumper-to-bumper gap along the arc (the
    centres *gap* m apart less a 4.5 m car) over 15 m/s, rounded up to the
    next 0.1 s step (or that step itself: the frame's smoothed reference path
    reads the arc a few centimetres short, 2.7 s for 40.5 m at R=60).  HW
    reads the gap a little short on a bend (34.48 m for the 35.5 m arc at
    R=40), so THW is within a step and a half of HW / 15 m/s: 0.1 s of
    rounding up, and HW's shortfall over 15 m/s (0.07 s)."""
    evaluator, centre = _tight_bend(tmp_path, radius)
    ego = _on_line(centre, 10, 15.0, 1)
    lead = _on_line(centre, 10 + gap, 5.0, 2)
    values, errors = evaluator.evaluate(ego, [lead], ["crime_hw_m", "crime_thw_s", "crime_ttc_s"])
    assert errors == {}
    assert math.isfinite(values["crime_hw_m"])
    assert math.isfinite(values["crime_ttc_s"])
    arc = (gap - 4.5) / 15.0
    assert arc - 0.01 < values["crime_thw_s"] <= arc + 0.1 + 1e-9
    assert values["crime_thw_s"] == pytest.approx(values["crime_hw_m"] / 15.0, abs=0.15)


def test_thw_beyond_the_horizon_on_a_bend_is_inf(tmp_path: Path) -> None:
    """A lead the ego reaches within the 3 s horizon reads its THW; one it
    would reach only after the horizon reads inf, as CriMe's."""
    evaluator, centre = _tight_bend(tmp_path, 40.0)
    ego = _on_line(centre, 10, 15.0, 1)
    within = _on_line(centre, 10 + 47, 5.0, 2)  # 42.5 m: 2.83 s
    beyond = _on_line(centre, 10 + 52, 5.0, 2)  # 47.5 m: 3.17 s
    values, errors = evaluator.evaluate(ego, [within], ["crime_thw_s"])
    assert errors == {}
    assert values["crime_thw_s"] == pytest.approx(2.9)
    values, errors = evaluator.evaluate(ego, [beyond], ["crime_thw_s"])
    assert errors == {}
    assert values["crime_thw_s"] == math.inf


def _angled(actor: Actor, turn: float, ax: float = 0.0) -> Actor:
    """*actor* turned *turn* rad off its heading, going and accelerating at
    *ax* m/s^2 that way."""
    yaw = actor.yaw + turn
    speed = math.hypot(actor.vx, actor.vy)
    return replace(
        actor,
        yaw=yaw,
        vx=speed * math.cos(yaw),
        vy=speed * math.sin(yaw),
        ax=ax * math.cos(yaw),
        ay=ax * math.sin(yaw),
    )


def test_thw_on_a_straight_road_is_crimes(
    evaluator: Evaluator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a straight lane advancing the ego along the lane is projecting its
    predicted positions: THW reads what CriMe's own does, for an ego along
    the lane, turned off it (changing lanes), braking or speeding up, and for
    a lead beyond the horizon (inf), and a gap of a whole number of steps'
    travel (25.5 m at 15 m/s: 1.8 s, the ego's front level with the lead's
    rear at 1.7 s and not yet past it)."""
    from commonroad_crime.measure import THW

    from commonroad_metrics.evaluator import _signed_crime_measures

    cases = [
        (on_road(50, 1.75, 15.0, 1), on_road(80, 1.75, 5.0, 2)),
        (on_road(50, -1.75, 15.0, 1), on_road(80, -1.75, 5.0, 2)),
        (on_road(50, 1.75, 15.0, 1), on_road(80.4, 1.75, 5.0, 2)),
        (on_road(50, 1.75, 12.0, 1), on_road(70.3, 1.75, 0.0, 2)),
        (_angled(on_road(50, 1.75, 15.0, 1), 0.15), on_road(76, 1.75, 5.0, 2)),
        (_angled(on_road(50, 1.75, 15.0, 1), -0.1, ax=-3.0), on_road(72, 1.75, 5.0, 2)),
        (_angled(on_road(50, 1.75, 10.0, 1), 0.0, ax=2.0), on_road(78, 1.75, 5.0, 2)),
        (on_road(50, 1.75, 15.0, 1), on_road(105, 1.75, 5.0, 2)),
    ]
    ours = [evaluator.evaluate(ego, [lead], ["crime_thw_s"]) for ego, lead in cases]
    signed_thw = _signed_crime_measures()["THW"]
    monkeypatch.setattr(
        signed_thw,
        "_along_lane_headway",
        lambda self, verbose: THW.cal_headway(self, verbose=verbose),
    )
    crimes = [evaluator.evaluate(ego, [lead], ["crime_thw_s"]) for ego, lead in cases]
    assert ours == crimes
    assert all(errors == {} for _, errors in ours)
    thws = [values["crime_thw_s"] for values, _ in ours]
    assert all(math.isfinite(thw) for thw in thws[:-1])
    assert thws[0] == thws[1] == 1.8
    assert thws[-1] == math.inf


_TIME_LEFT = ["crime_ttb_s", "crime_ttr_s"]


@pytest.mark.parametrize(("radius", "sign"), [(100.0, 1), (100.0, -1), (300.0, 1), (300.0, -1)])
def test_no_one_ahead_round_a_bend_leaves_all_the_time(
    bends: Bends, radius: float, sign: int
) -> None:
    """TTB and TTR read ``inf`` round a bend with nobody ahead, as on a
    straight road: the ego's straight prediction leaving the lane is no
    collision (#3131; CriMe's TTC* counts the road's boundary, and both read
    ``0``)."""
    evaluator, centre = bends[radius, sign]
    ego = _on_line(centre, 100, 15.0, 1)
    behind = _on_line(centre, 80, 15.0, 2)
    values, errors = evaluator.evaluate(ego, [behind], _TIME_LEFT)
    assert errors == {}
    assert values == {"crime_ttb_s": math.inf, "crime_ttr_s": math.inf}


@pytest.mark.parametrize(("radius", "sign"), [(100.0, 1), (100.0, -1), (300.0, 1), (300.0, -1)])
def test_a_slow_car_ahead_round_a_bend_leaves_the_time_of_a_straight(
    evaluator: Evaluator, bends: Bends, radius: float, sign: int
) -> None:
    """A car at 2 m/s 15 m ahead of the ego at 10 m/s: TTB and TTR are
    finite and read what the same frame reads on a straight road, not the
    time the ego's straight prediction takes to reach the road's boundary."""
    straight, errors = evaluator.evaluate(
        on_road(60, 5.25, 10.0, 1), [on_road(75, 5.25, 2.0, 2)], _TIME_LEFT
    )
    assert errors == {}
    bend, centre = bends[radius, sign]
    values, errors = bend.evaluate(
        _on_line(centre, 100, 10.0, 1), [_on_line(centre, 115, 2.0, 2)], _TIME_LEFT
    )
    assert errors == {}
    assert 0.0 < values["crime_ttb_s"] <= values["crime_ttr_s"] < math.inf
    assert values["crime_ttb_s"] == pytest.approx(straight["crime_ttb_s"], abs=0.1)
    assert values["crime_ttr_s"] == pytest.approx(straight["crime_ttr_s"], abs=0.1)


def test_the_time_left_on_a_straight_road(evaluator: Evaluator) -> None:
    """On a straight road TTB and TTR read as CriMe reads them, the road's
    boundary still counting for steering: ``inf`` with nobody ahead, and
    braking the latest evasion left behind a slow car (steering off the
    one-lane road is none)."""
    nobody, errors = evaluator.evaluate(
        on_road(60, 5.25, 15.0, 1), [on_road(40, 5.25, 15.0, 2)], _TIME_LEFT
    )
    assert errors == {}
    assert nobody == {"crime_ttb_s": math.inf, "crime_ttr_s": math.inf}
    slow, errors = evaluator.evaluate(
        on_road(60, 5.25, 10.0, 1), [on_road(75, 5.25, 2.0, 2)], _TIME_LEFT
    )
    assert errors == {}
    assert slow == {"crime_ttb_s": pytest.approx(0.7), "crime_ttr_s": pytest.approx(0.7)}


def test_the_road_boundary_is_restored_after_the_time_left() -> None:
    """CriMe's TTC* and TTM are themselves again once TTB and TTR are read,
    and when reading them fails."""
    import commonroad_crime.measure.time.ttc_star as ttc_star
    import commonroad_crime.measure.time.ttm as ttm

    from commonroad_metrics.evaluator import _road_users_only_ttc_star

    star = ttc_star.TTCStar

    def patched() -> tuple[Any, ...]:
        return star.__init__, star.detect_collision, star.compute, ttm.TTM.__init__

    made = patched()
    with pytest.raises(RuntimeError), _road_users_only_ttc_star():
        assert star.__init__ is not made[0]
        assert star.compute is not made[2]
        raise RuntimeError
    assert patched() == made


def test_a_lane_heading_is_read_across_zero() -> None:
    """Two segments either side of heading 0, as CriMe stores them in
    [0, 2pi): halfway between them is 0, not pi."""
    from commonroad_metrics.evaluator import _lane_heading

    path_length = [0.0, 1.0, 2.0]
    orientation = [2 * math.pi - 0.002, 0.002, 0.006]
    heading = _lane_heading(0.5, path_length, orientation)
    assert math.cos(heading) == pytest.approx(1.0, abs=1e-9)
    assert math.sin(heading) == pytest.approx(0.0, abs=1e-9)
    assert _lane_heading(1.5, path_length, orientation) == pytest.approx(0.004)
    # Off the ends the end headings hold.
    assert _lane_heading(-1.0, path_length, orientation) == pytest.approx(2 * math.pi - 0.002)
    assert _lane_heading(3.0, path_length, orientation) == pytest.approx(0.006)


def test_a_lane_heading_of_exactly_zero_is_a_heading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the ego's lane turned exactly onto +x, CriMe reads its heading as
    0.0: ALongReq still reads the closing lead rather than none."""
    import commonroad_metrics.evaluator as evaluator_module

    monkeypatch.setattr(evaluator_module, "_TILT", 0.0)
    path = tmp_path / "long.xml"
    path.write_text(_LONG_STRAIGHT)
    evaluator = Evaluator(str(path), EvaluatorSettings(radius_m=100.0))
    ego = Actor(1, "car", 200.0, 1.75, 0.0, vx=15.0)
    lead = Actor(2, "car", 230.0, 1.75, 0.0, vx=5.0)
    keys = ["crime_ttc_s", "crime_a_long_req_mps2", "crime_btn"]
    values, errors = evaluator.evaluate(ego, [lead], keys)
    assert errors == {}
    assert values["crime_ttc_s"] == pytest.approx(2.55, abs=0.05)
    assert values["crime_a_long_req_mps2"] == pytest.approx(-1.96, abs=0.05)
    assert values["crime_btn"] > 0.1


def test_crime_reads_the_lanelet_the_frame_was_turned_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where a turning lanelet overlaps the straight one the ego drives along
    (a junction), CriMe's shared curvilinear frame is built on the straight
    one, as the frame's turn is, whichever the lanelet assignment lists
    first."""
    from types import SimpleNamespace

    import commonroad_clcs.pycrccosy as pycrccosy
    import commonroad_crime.data_structure.base as base
    import numpy as np

    import commonroad_metrics.evaluator as evaluator_module
    from commonroad_metrics.evaluator import _best_lanelet, _shared_frame

    centres = {
        1: np.array([[0.0, 0.0], [5.0, 5.0], [5.0, 20.0]]),  # turning left
        2: np.array([[0.0, 0.0], [20.0, 0.0]]),  # straight on, along +x
    }
    network = SimpleNamespace(
        find_lanelet_by_id=lambda i: SimpleNamespace(center_vertices=centres[i])
    )
    assert next(iter({1, 2})) == 1  # the turning one comes first
    assert _best_lanelet(network, {1, 2}, 0.0) == 2
    assert _best_lanelet(network, [2, 1], math.pi / 2) == 1

    monkeypatch.setattr(evaluator_module, "_reference_path", lambda i, _network: i)
    monkeypatch.setattr(pycrccosy, "CurvilinearCoordinateSystem", lambda path: path)
    ego = SimpleNamespace(
        initial_state=SimpleNamespace(time_step=0, orientation=0.0),
        prediction=SimpleNamespace(center_lanelet_assignment={0: {1, 2}}),
    )
    updates: dict[str, object] = {}
    measure = SimpleNamespace(
        ego_vehicle=ego,
        sce=SimpleNamespace(lanelet_network=network),
        configuration=SimpleNamespace(update=lambda **kwargs: updates.update(kwargs)),
    )
    with _shared_frame():
        base.CriMeBase._update_clcs(measure)
    assert updates == {"CLCS": 2}


def test_on_a_loop_ramp_the_ego_is_against_its_lane_only_where_it_is(tmp_path: Path) -> None:
    """#2625: whether the ego runs against its lane is read where it is, not
    from the lanelet's first to its last centre point.  On a lanelet bending
    three quarters of a turn (a loop ramp) that heading is more than a quarter
    turn off the lane early on it: an ego following the lane there read as
    against it, the network reversed and a lead 30 m ahead read as behind (TTC
    inf); and one going the wrong way read as going the lane's way."""
    import warnings

    import numpy as np
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.planning.planning_problem import PlanningProblemSet
    from commonroad.scenario.lanelet import Lanelet, LaneletNetwork
    from commonroad.scenario.scenario import Scenario, ScenarioID

    radius, width = 40.0, 3.5
    # Counterclockwise around the origin from (0, -40) to (-40, 0).
    angles = np.radians(np.linspace(-90.0, 180.0, 200))

    def arc(r: float) -> Any:
        return np.stack([r * np.cos(angles), r * np.sin(angles)], 1)

    network = LaneletNetwork()
    network.add_lanelet(Lanelet(arc(radius - width / 2), arc(radius), arc(radius + width / 2), 1))
    scenario = Scenario(0.1, ScenarioID(map_name="Loop"))
    scenario.add_objects(network)
    path = tmp_path / "loop.xml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CommonRoadFileWriter(scenario, PlanningProblemSet(), "", "", "", set()).write_to_file(
            str(path), OverwriteExistingFile.ALWAYS
        )
    evaluator = Evaluator(str(path))

    def car(degrees: float, speed: float, actor_id: int, wrong_way: bool = False) -> Actor:
        a = math.radians(degrees)
        yaw = a - math.pi / 2 if wrong_way else a + math.pi / 2
        x, y = radius * math.cos(a), radius * math.sin(a)
        return Actor(actor_id, "car", x, y, yaw, speed * math.cos(yaw), speed * math.sin(yaw))

    keys = ["crime_ttc_s", "crime_a_long_req_mps2"]
    # From first to last centre point the lane heads 135 degrees off +x: at
    # -60 degrees round it heads 30 degrees, at 150 degrees 240 (a car going
    # the wrong way there heads 60), each more than a quarter turn off 135.
    for degrees, wrong_way in ((-60.0, False), (60.0, False), (150.0, True), (60.0, True)):
        ego = car(degrees, 15.0, 1, wrong_way)
        assert evaluator._alignment(ego)[1] is wrong_way  # type: ignore[index]
        lead = car(degrees - 30.0 if wrong_way else degrees + 30.0, 5.0, 2, wrong_way)
        values, errors = evaluator.evaluate(ego, [lead], keys)
        assert errors == {}
        # Going the wrong way the ego bends right, and CriMe reads a gap round
        # a right-hand bend about 2.3 m longer than round a left-hand one (as
        # on a loop running clockwise, reversed or not): 18.0 m, not 15.6 m.
        ttc, a_long_req = (1.8, -2.78) if wrong_way else (1.56, -3.21)
        assert values["crime_ttc_s"] == pytest.approx(ttc, abs=0.05)
        assert values["crime_a_long_req_mps2"] == pytest.approx(a_long_req, abs=0.05)


def test_against_its_lane_the_frame_is_turned_for_the_lanelet_read_once_reversed() -> None:
    """#2625: where an ego drives against every lanelet under it (a junction
    gone the wrong way), the one heading most its way once the network is
    reversed is the one heading most against it now: the frame is turned for
    that one, which the measures read (_best_lanelet on the reversed
    network)."""
    from types import SimpleNamespace

    import numpy as np

    from commonroad_metrics.evaluator import _TILT, _best_lanelet

    centres = {
        1: np.array([[20.0, 0.0], [0.0, 0.0]]),  # straight on, along -x
        2: np.array([[20.0, 0.0], [15.0, 5.0], [15.0, 20.0]]),  # turning right
    }
    evaluator = object.__new__(Evaluator)
    evaluator._network = SimpleNamespace(
        find_lanelet_by_position=lambda points: [[2, 1]],
        find_lanelet_by_id=lambda i: SimpleNamespace(center_vertices=centres[i]),
    )
    evaluator._centres = centres
    assert _best_lanelet(evaluator._network, [2, 1], 0.0) == 2
    # Near where both begin, so that the turning one runs against the ego
    # where it is too.
    angle, against = evaluator._alignment(Actor(1, "car", 18.0, 0.0, 0.0))  # type: ignore[misc]
    assert against is True
    assert angle == pytest.approx(_TILT)  # lanelet 1 reversed runs along +x
    reversed_centres = {i: c[::-1] for i, c in centres.items()}
    reversed_network = SimpleNamespace(
        find_lanelet_by_id=lambda i: SimpleNamespace(center_vertices=reversed_centres[i])
    )
    assert _best_lanelet(reversed_network, [2, 1], 0.0) == 1


def test_a_lat_req_reads_the_lanelet_the_frame_was_turned_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ALatReq reads the lane headings on the lanelet _best_lanelet picks,
    not the first one found under the ego (#2211): with the turning lanelet
    listed first, the straight one's headings are the ones read."""
    from types import SimpleNamespace

    import commonroad_crime.utility.solver as utils_sol
    import numpy as np

    from commonroad_metrics.evaluator import _signed_crime_measures

    centres = {
        1: np.array([[0.0, 0.0], [5.0, 5.0], [5.0, 20.0]]),  # turning left
        2: np.array([[0.0, 0.0], [20.0, 0.0]]),  # straight on, along +x
    }
    lanelets = {i: SimpleNamespace(id=i, center_vertices=c) for i, c in centres.items()}
    network = SimpleNamespace(
        find_lanelet_by_id=lambda i: lanelets[i],
        find_lanelet_by_position=lambda _positions: [[1, 2]],
    )
    read: list[int] = []

    def orientation(lanelet: Any, _position: Any) -> tuple[float, float]:
        read.append(lanelet.id)
        return 3.5, 0.0

    monkeypatch.setattr(utils_sol, "compute_lanelet_width_orientation", orientation)
    measure_cls = _signed_crime_measures()["ALatReq"]
    measure = measure_cls.__new__(measure_cls)
    state = SimpleNamespace(position=np.zeros(2), orientation=0.0)
    measure.validate_update_states_log = lambda *_args, **_kwargs: True
    measure._except_obstacle_in_same_lanelet = lambda **_kwargs: False
    measure._ttc_object = SimpleNamespace(compute=lambda *_args, **_kwargs: math.inf)
    measure.ego_vehicle = measure.other_vehicle = SimpleNamespace(state_at_time=lambda _step: state)
    measure.sce = SimpleNamespace(lanelet_network=network)
    assert measure.compute(7, 0, verbose=False) == 0.0
    assert read == [2, 2]


def test_a_lanelet_whose_neighbours_are_dropped_keeps_no_link_to_them() -> None:
    """A local network drops the neighbours it does not keep, and their
    direction flags with them: commonroad-io's setters accept only a bool
    there, so the flags go back to the ``None`` a lanelet without a
    neighbour has (the nishishinjuku map's ``evaluate`` failed on this)."""
    import numpy as np
    from commonroad.scenario.lanelet import Lanelet

    from commonroad_metrics.evaluator import _without_dangling

    def strip(y: float) -> np.ndarray:
        return np.array([[0.0, y], [10.0, y]])

    lanelet = Lanelet(
        strip(1.75),
        strip(0.0),
        strip(-1.75),
        2,
        adjacent_left=1,
        adjacent_left_same_direction=True,
        adjacent_right=3,
        adjacent_right_same_direction=False,
    )

    kept = _without_dangling(lanelet, {2})

    assert (kept.adj_left, kept.adj_left_same_direction) == (None, None)
    assert (kept.adj_right, kept.adj_right_same_direction) == (None, None)
    assert (lanelet.adj_left, lanelet.adj_right) == (1, 3)


def _write_merge(path: Path) -> Line:
    """A straight lane (lanelet 1, along +x from the origin) entered from a
    straight lane behind it (2) and from a lane turning in (3, from 4) whose
    last metre hooks back on itself, as lanes of a converted map can where a
    road's reference line bends sharply at its end. 3 is listed first among
    1's predecessors. Returns lanelet 1's centre line."""
    import numpy as np
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.planning.planning_problem import PlanningProblemSet
    from commonroad.scenario.lanelet import Lanelet, LaneletNetwork, LaneletType
    from commonroad.scenario.scenario import Scenario, ScenarioID

    def line(a: tuple[float, float], b: tuple[float, float]) -> Line:
        n = max(2, int(math.dist(a, b)) + 1)
        return [
            (a[0] + (b[0] - a[0]) * i / (n - 1), a[1] + (b[1] - a[1]) * i / (n - 1))
            for i in range(n)
        ]

    def lane(centre: Line, lanelet_id: int, predecessor: list[int], successor: list[int]) -> Any:
        c = np.asarray(centre)
        d = np.gradient(c, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        normal = np.stack([-d[:, 1], d[:, 0]], axis=1)
        return Lanelet(
            c + 1.75 * normal,
            c,
            c - 1.75 * normal,
            lanelet_id,
            predecessor=predecessor,
            successor=successor,
            lanelet_type={LaneletType.URBAN},
        )

    ahead = line((0.0, 0.0), (100.0, 0.0))
    hooked = line((-12.0, -20.0), (1.0, 0.6))[:-1] + [(1.0, 0.6), (0.6, 0.1), (0.0, 0.0)]
    network = LaneletNetwork()
    network.add_lanelet(lane(ahead, 1, [3, 2], []))
    network.add_lanelet(lane(line((-30.0, 0.0), (0.0, 0.0)), 2, [], [1]))
    network.add_lanelet(lane(hooked, 3, [4], [1]))
    network.add_lanelet(lane(line((-12.0, -45.0), (-12.0, -20.0)), 4, [], [3]))
    scenario = Scenario(0.1, ScenarioID(country_id="ZAM", map_name="Merge", map_id=1))
    scenario.add_objects(network)
    writer = CommonRoadFileWriter(scenario, PlanningProblemSet(), "test", "test", "test", set())
    writer.write_to_file(str(path), OverwriteExistingFile.ALWAYS)
    return ahead


@pytest.mark.parametrize("share_frame", [True, False])
def test_the_ego_lane_runs_on_through_its_straightest_neighbours(
    tmp_path: Path, share_frame: bool
) -> None:
    """CriMe's frame along the ego's lane extends it through the first of its
    predecessors and successors, whichever way that one turns. Through a lane
    turning in, and one hooking at its end, the frame's projection domain
    shrank to a metre or two either side of it, too narrow for CriMe's own
    bumper points: every measure failed (the nishishinjuku map's lanelet 20,
    first entered from a turn). The lane runs on through the predecessor and
    successor that continue it straightest."""
    ahead = _write_merge(tmp_path / "merge.xml")
    evaluator = Evaluator(str(tmp_path / "merge.xml"), EvaluatorSettings(share_frame=share_frame))

    values, errors = evaluator.evaluate(
        _on_line(ahead, 10, 10.0, 1), [_on_line(ahead, 30, 5.0, 2)], ["crime_hw_m", "crime_ttc_s"]
    )

    assert errors == {}
    assert values["crime_hw_m"] == pytest.approx(15.5, abs=0.1)
    assert values["crime_ttc_s"] == pytest.approx(3.1, abs=0.02)


def test_a_projection_out_of_its_domain_is_the_value_error_crime_expects() -> None:
    """CriMe reads a road user its frame cannot project as one far away (inf)
    by catching ``ValueError``, as older curvilinear frames raised; this one
    raises its own ``CartesianProjectionDomainError``, a bare ``Exception``,
    so the measure failed instead. While CriMe measures it is a ``ValueError``."""
    import numpy as np
    from commonroad_clcs.pycrccosy import (
        CartesianProjectionDomainError,
        CurvilinearCoordinateSystem,
    )

    from commonroad_metrics.evaluator import _projection_errors_as_value_errors

    clcs = CurvilinearCoordinateSystem([np.array([float(x), 0.0]) for x in range(20)], 5.0, 0.1)
    with _projection_errors_as_value_errors():
        with pytest.raises(ValueError):
            clcs.convert_to_curvilinear_coords(10.0, 50.0)
    assert not issubclass(CartesianProjectionDomainError, ValueError)


def _write_wide_lane(path: Path) -> None:
    """One straight lanelet 60 m wide along +x from the origin: wider than
    the curvilinear frame along its centre line reaches either side of it
    (some 20 m), so a road user can be on the ego's lanelet and outside the
    frame's projection domain."""
    import numpy as np
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
    from commonroad.planning.planning_problem import PlanningProblemSet
    from commonroad.scenario.lanelet import Lanelet, LaneletNetwork, LaneletType
    from commonroad.scenario.scenario import Scenario, ScenarioID

    centre = np.array([[float(x), 0.0] for x in range(0, 101, 5)])
    side = np.array([0.0, 30.0])
    network = LaneletNetwork()
    network.add_lanelet(
        Lanelet(centre + side, centre, centre - side, 1, lanelet_type={LaneletType.URBAN})
    )
    scenario = Scenario(0.1, ScenarioID(country_id="ZAM", map_name="Wide", map_id=1))
    scenario.add_objects(network)
    writer = CommonRoadFileWriter(scenario, PlanningProblemSet(), "test", "test", "test", set())
    writer.write_to_file(str(path), OverwriteExistingFile.ALWAYS)


def _along_x(actor_id: int, x: float, y: float, speed: float) -> Actor:
    return Actor(actor_id, "car", x, y, 0.0, vx=speed, vy=0.0, length=4.5, width=1.8)


@pytest.fixture(scope="module")
def wide_lane(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("wide") / "wide.xml"
    _write_wide_lane(path)
    return path


@pytest.mark.parametrize("share_frame", [True, False])
def test_a_road_user_outside_the_ego_frame_is_far_away(wide_lane: Path, share_frame: bool) -> None:
    """A road user on the ego's lanelet but outside its frame's projection
    domain (25 m to the side of its centre line) is no conflict: CriMe reads
    it as far away, HW, THW and TTC inf, and no measure fails."""
    evaluator = Evaluator(str(wide_lane), EvaluatorSettings(share_frame=share_frame))

    values, errors = evaluator.evaluate(
        _along_x(1, 20.0, 0.0, 10.0),
        [_along_x(2, 40.0, 25.0, 5.0)],
        ["crime_hw_m", "crime_ttc_s", "crime_thw_s"],
    )

    assert errors == {}
    assert values == {"crime_hw_m": math.inf, "crime_ttc_s": math.inf, "crime_thw_s": math.inf}


@pytest.mark.parametrize("share_frame", [True, False])
def test_the_ego_outside_its_own_frame_is_an_error(wide_lane: Path, share_frame: bool) -> None:
    """The ego's own point outside its frame's projection domain is a broken
    frame, not a road user far away: HW and the measures built on it fail
    rather than read the least critical inf (TTC) or 0 (ALongReq, BTN,
    ALatReq, STN). CriMe's HW moves the ego's centre half its length along x
    and y both, so an ego 18.5 m to the side of the centre line puts its point
    20.75 m to the side, outside the domain (some 20 m), while the lead's
    point and the ego's centre, which THW projects, stay inside it."""
    evaluator = Evaluator(str(wide_lane), EvaluatorSettings(share_frame=share_frame))
    ego = _along_x(1, 20.0, 18.5, 10.0)
    lead = _along_x(2, 40.0, 18.5, 5.0)

    failing = [
        "crime_hw_m",
        "crime_ttc_s",
        "crime_a_long_req_mps2",
        "crime_btn",
        "crime_a_lat_req_mps2",
        "crime_stn",
    ]

    values, errors = evaluator.evaluate(ego, [lead], [*failing, "crime_thw_s"])

    for key in failing:
        assert values[key] is None, key
        assert errors[key].startswith("EgoProjectionError: "), errors[key]
        assert "projection domain" in errors[key]
    assert "crime_thw_s" not in errors
    assert values["crime_thw_s"] == pytest.approx(1.6, abs=0.15)

    # The same frame with the ego a metre nearer the centre line measures.
    values, errors = evaluator.evaluate(_along_x(1, 20.0, 17.5, 10.0), [lead], failing)
    assert errors == {}
    assert values["crime_hw_m"] == pytest.approx(15.5, abs=0.1)
    assert values["crime_ttc_s"] == pytest.approx(3.1, abs=0.02)


@pytest.mark.parametrize(
    ("gap", "speed"),
    [
        (28.5, 0.0),  # stopped, met at step 29
        (29.5, 0.0),  # stopped, met at step 30, the horizon's last
        (14.7, 5.0),  # a slower lead, met at step 30
        (57.5, -10.0),  # oncoming, met at step 29
        (59.5, -10.0),  # oncoming, met at step 30
    ],
)
def test_the_time_left_looks_as_far_ahead_as_wttr(
    evaluator: Evaluator, gap: float, speed: float
) -> None:
    """TTB, TTR and WTTR look over the same horizon, the last step included
    (#3634): a road user met at step 29 or at step 30, the horizon's last,
    is a conflict to all three, and TTR stays at or under WTTR.  CriMe's TTC*
    stops a step short of the end of the ego's trajectory, and TTB and TTR
    read ``inf`` at step 30."""
    ego = on_road(50, 5.25, 10.0, 1)
    other = on_road(50 + 4.5 + gap, 5.25, speed, 2)
    values, errors = evaluator.evaluate(ego, [other], [*_TIME_LEFT, "crime_wttr_s"])
    assert errors == {}
    assert math.isfinite(values["crime_wttr_s"])
    assert 0.0 < values["crime_ttb_s"] <= values["crime_ttr_s"] <= values["crime_wttr_s"]


@pytest.mark.parametrize(("gap", "speed"), [(29.0, 5.0), (30.5, 0.0)])
def test_no_contact_within_the_horizon_leaves_all_the_time(
    evaluator: Evaluator, gap: float, speed: float
) -> None:
    """Checking the horizon's last step compares the ego and the road users
    at that same step (#3634): a slower lead the ego only reaches after the
    horizon, and a stopped car just beyond it, leave TTB, TTR and WTTR
    ``inf``."""
    ego = on_road(50, 5.25, 10.0, 1)
    other = on_road(50 + 4.5 + gap, 5.25, speed, 2)
    values, errors = evaluator.evaluate(ego, [other], [*_TIME_LEFT, "crime_wttr_s"])
    assert errors == {}
    assert values == dict.fromkeys([*_TIME_LEFT, "crime_wttr_s"], math.inf)
