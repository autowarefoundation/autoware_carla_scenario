"""TeraSim's construction zone: its layout, and the action that places it (#402).

The action runs on the synthetic crossroads of :mod:`._route_maps`, standing
in the MapManager with no offset (CARLA's frame is the map's with y flipped):
the eastbound inner lane is W_IN1 (x -110..-60) then W_IN2 (x -60..-10), at
y = -1.75, 3.5 m wide.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Optional

from collections.abc import Iterator

import pytest
import yaml

from autoware_carla_scenario import (
    URBAN_CONSTRUCTION,
    ConstructionSettings,
    ConstructionZoneAction,
    ElapsedTimeCondition,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions import spawn as prop_module
from autoware_carla_scenario.actions.base import check_required_blueprints
from autoware_carla_scenario.actions.construction_zone import DEFAULT_PROP_BLUEPRINTS
from autoware_carla_scenario.adversity import construction as construction_module
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.route import (
    clear_scenario_route,
    parse_route_search,
    set_scenario_route,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.trajectory.model import RouteLanePose, RouteRoadsidePose
from autoware_carla_scenario.adversity.construction import (
    BARRIER,
    CONE,
    MAX_ZONE_OBJECTS,
    SIGN,
    construction_layout,
    construction_zones,
)

from . import _route_maps as rm
from .test_adversity_feasible_condition import crossroads as crossroads  # noqa: F401

SHORT = ConstructionSettings(
    spacing=10.0,
    taper_length_in=10.0,
    taper_length_out=10.0,
    warning_zone_length=20.0,
    warning_zone_spacing=10.0,
    buffer_zone_length=10.0,
    termination_zone_length=10.0,
)
#: The kinds of object SHORT's layout of 20 to 70 m places: signs and cones,
#: no barrier (test_short_places_signs_and_cones).
SHORT_KINDS = {CONE, SIGN}


# -- the layout -------------------------------------------------------------------


def test_the_zones_are_terasims() -> None:
    zones = construction_zones(200.0, 400.0)
    assert zones == [
        ("warning", 100.0, 200.0),
        ("taper_in", 200.0, 260.0),
        ("buffer", 260.0, 270.0),
        ("work", 270.0, 370.0),
        ("taper_out", 370.0, 400.0),
        ("termination", 400.0, 430.0),
    ]
    # No room for a work zone: none, and the tapers and buffer shortened to
    # fit (#2263); a warning zone stops at the lane's start.
    short = construction_zones(20.0, 60.0)
    assert short == [
        ("warning", 0.0, 20.0),
        ("taper_in", 20.0, pytest.approx(44.0)),
        ("buffer", pytest.approx(44.0), pytest.approx(48.0)),
        ("taper_out", pytest.approx(48.0), 60.0),
        ("termination", 60.0, 90.0),
    ]


@pytest.mark.parametrize(("start", "end"), [(100.0, 150.0), (20.0, 60.0), (0.0, 1.0)])
def test_a_zone_shorter_than_its_tapers_and_buffer_does_not_overlap_itself(
    start: float, end: float
) -> None:
    """Left at full length, a short zone's tapers overlapped, its cones on top
    of each other and past its end, and the lane closed past it (#2263)."""
    zones = construction_zones(start, end)
    inner = [z for z in zones if z[0] in ("taper_in", "buffer", "taper_out")]
    assert [z for z, _, _ in inner] == ["taper_in", "buffer", "taper_out"]
    assert "work" not in [z for z, _, _ in zones]
    assert inner[0][1] == start and inner[-1][2] == end
    for (_, _, before), (_, after, _) in zip(inner, inner[1:]):
        assert after == pytest.approx(before)
    # The 60 : 10 : 30 of the defaults, kept.
    lengths = [b - a for _, a, b in inner]
    assert lengths == pytest.approx(
        [0.6 * (end - start), 0.1 * (end - start), 0.3 * (end - start)]
    )
    placed = [o.s for o in construction_layout(start, end, 3.5) if o.kind != SIGN]
    assert placed == sorted(placed) and len(set(placed)) == len(placed)
    assert start <= min(placed) and max(placed) < end


@pytest.mark.parametrize("length", range(1, 100))
def test_no_length_of_a_short_zone_leaves_a_sliver_of_work_zone(length: int) -> None:
    """The rounding of the shortened buffer's end and exit taper's start put
    a work zone of 1e-14 m between them, and a cone on the exit taper's
    first (#3177)."""
    end = 100.0 + length
    zones = construction_zones(100.0, end)
    assert "work" not in [z for z, _, _ in zones]
    placed = [
        (o.s, o.t) for o in construction_layout(100.0, end, 3.5) if o.kind != SIGN
    ]
    for i, (s, t) in enumerate(placed):
        for other_s, other_t in placed[i + 1 :]:
            assert abs(s - other_s) > 1e-6 or abs(t - other_t) > 1e-6


@pytest.mark.parametrize(
    ("start", "end", "settings"),
    [
        # Exactly as long as its tapers and buffer, but for rounding.
        (28.3, 128.3, ConstructionSettings()),
        (-1093.9, -993.9, ConstructionSettings()),
        (
            -372.7,
            -243.0,
            ConstructionSettings(
                taper_length_in=95.6, buffer_zone_length=28.4, taper_length_out=5.7
            ),
        ),
        # Shortened, with no buffer: the tapers meet, not overlap.
        (
            -0.1,
            35.05542054408201,
            ConstructionSettings(
                taper_length_in=37.02531911379256,
                buffer_zone_length=0.0,
                taper_length_out=30.0,
            ),
        ),
        (
            -1687.8,
            -1653.6,
            ConstructionSettings(
                taper_length_in=13.1, buffer_zone_length=0.0, taper_length_out=21.1
            ),
        ),
        # The exit taper alone, as long as the zone but for rounding.
        (
            23.2,
            23.2 + 89.0,
            ConstructionSettings(
                taper_length_in=0.0, buffer_zone_length=0.0, taper_length_out=89.0
            ),
        ),
        (
            134.9,
            239.10000000000002,
            ConstructionSettings(
                taper_length_in=0.0, buffer_zone_length=0.0, taper_length_out=104.2
            ),
        ),
        # Shortened to the exit taper alone: it starts at start, not before.
        (0.0, 7.9, ConstructionSettings(taper_length_in=0.0, buffer_zone_length=0.0)),
        # Far along the lane, where rounding goes with |end|.
        (
            44.8,
            9251319.589261074,
            ConstructionSettings(
                taper_length_in=24.0,
                buffer_zone_length=62.4,
                taper_length_out=9251188.389261073,
            ),
        ),
    ],
)
def test_a_zone_as_long_as_its_tapers_and_buffer_but_for_rounding_has_no_work_zone(
    start: float, end: float, settings: ConstructionSettings
) -> None:
    """The zones from the entry taper to the exit taper meet, none of no
    length, and no sliver of a work zone is left between (#3177)."""
    zones = construction_zones(start, end, settings)
    inner = [z for z in zones if z[0] in ("taper_in", "buffer", "work", "taper_out")]
    assert "work" not in [z for z, _, _ in inner]
    assert all(to > since for _, since, to in inner)
    for (_, _, before), (_, after, _) in zip(inner, inner[1:]):
        assert after == before
    assert inner[0][1] == start and inner[-1][2] == end


@pytest.mark.parametrize(
    ("start", "end"),
    [(100.0, 200.0000000005), (0.0, 100.0000000005), (100.0, 200.0000000001)],
)
def test_a_work_zone_longer_than_rounding_is_kept(start: float, end: float) -> None:
    """A work zone the settings ask for, if far longer than rounding, is
    kept however short (#3177)."""
    assert [z for z, _, _ in construction_zones(start, end)].count("work") == 1


@pytest.mark.parametrize(
    ("start", "end"),
    [(0.0, 5e-10), (-317.8, -317.79999999999995), (1e6, 1e6 + 5e-10)],
)
def test_a_zone_with_no_tapers_or_buffer_is_all_work(start: float, end: float) -> None:
    settings = ConstructionSettings(
        taper_length_in=0.0, buffer_zone_length=0.0, taper_length_out=0.0
    )
    zones = construction_zones(start, end, settings)
    assert [z for z in zones if z[0] not in ("warning", "termination")] == [
        ("work", start, end)
    ]


def test_a_short_work_zone_far_along_the_lane_is_kept() -> None:
    """Only rounding, a few ulps of the zone's s, closes a work zone: one of
    0.1 mm at s = 1e9 is longer than that (#3177)."""
    zones = construction_zones(1e9, 1e9 + 100.0001)
    assert [z for z, _, _ in zones].count("work") == 1


def test_a_zone_exactly_as_long_as_its_tapers_and_buffer_keeps_them() -> None:
    assert construction_zones(100.0, 200.0)[1:4] == [
        ("taper_in", 100.0, 160.0),
        ("buffer", 160.0, 170.0),
        ("taper_out", 170.0, 200.0),
    ]


@pytest.mark.parametrize("start", [0.0, -50.0, -200.0])
def test_a_zone_from_the_lane_s_start_or_before_has_no_warning_zone(
    start: float,
) -> None:
    """A negative start_s gave a warning zone from 0 back to it (#2263)."""
    zones = construction_zones(start, start + 300.0)
    assert zones[0][0] == "taper_in"
    assert all(b > a for _, a, b in zones)
    assert not [
        o for o in construction_layout(start, start + 300.0, 3.5) if o.zone == "warning"
    ]


def test_the_layout_steps_through_each_zone() -> None:
    objects = construction_layout(20.0, 70.0, 3.5, SHORT)
    by_zone = [(o.zone, o.kind, o.s) for o in objects]
    assert by_zone == [
        ("warning", SIGN, 0.0),
        ("warning", SIGN, 10.0),
        ("taper_in", CONE, 20.0),
        ("taper_in", CONE, 27.0),  # 0.7 of the spacing in a taper
        ("buffer", CONE, 30.0),
        ("buffer", CONE, 38.0),  # 0.8 in the buffer
        ("work", CONE, 40.0),
        ("work", CONE, 50.0),
        ("taper_out", CONE, 60.0),
        ("taper_out", CONE, 67.0),
        ("termination", SIGN, 70.0),
    ]


def test_the_offsets_taper_from_the_edge_to_the_work_zone() -> None:
    objects = construction_layout(20.0, 70.0, 3.5, SHORT)
    t = {(o.zone, o.s): o.t for o in objects}
    edge = -(3.5 / 2 - 0.3)  # 0.3 m inside the right edge
    assert t[("taper_in", 20.0)] == pytest.approx(edge)
    assert t[("taper_in", 27.0)] == pytest.approx(edge * 0.3)
    assert t[("work", 40.0)] == 0.0 and t[("buffer", 30.0)] == 0.0
    assert t[("taper_out", 67.0)] == pytest.approx(edge * 0.7)
    # Signs on the shoulder of the closed side, 2.5 m past the edge.
    assert t[("warning", 0.0)] == pytest.approx(-(1.75 + 2.5))


def test_the_left_side_a_curved_taper_and_a_clamped_offset() -> None:
    left = ConstructionSettings(
        **{**SHORT.__dict__, "side": "left", "taper_type": "curved"}
    )
    objects = construction_layout(20.0, 70.0, 3.5, left)
    t = {(o.zone, o.s): o.t for o in objects}
    edge = 3.5 / 2 - 0.3
    p = 0.7
    assert t[("taper_in", 27.0)] == pytest.approx(edge * (1 - (3 * p * p - 2 * p**3)))
    assert t[("warning", 0.0)] == pytest.approx(1.75 + 2.5)
    wide = ConstructionSettings(**{**SHORT.__dict__, "work_zone_offset": 9.0})
    work = [o.t for o in construction_layout(20.0, 70.0, 3.5, wide) if o.zone == "work"]
    assert work == [pytest.approx(edge)] * 2


def test_mixed_work_zones_and_dynamic_spacing() -> None:
    mixed = ConstructionSettings(**{**SHORT.__dict__, "construction_type": "mixed"})
    kinds = [
        o.kind for o in construction_layout(0.0, 100.0, 3.5, mixed) if o.zone == "work"
    ]
    assert kinds[:4] == [CONE, CONE, BARRIER, CONE]
    mutcd = ConstructionSettings(use_dynamic_spacing=True, speed_limit_mph=40.0)
    taper = [
        o.s
        for o in construction_layout(100.0, 300.0, 3.5, mutcd)
        if o.zone == "taper_in"
    ]
    assert taper[1] - taper[0] == pytest.approx(40 * 0.3048)


def _stacked(objects: list[Any]) -> list[tuple[Any, Any]]:
    """Pairs of in-lane objects of adjacent zones within 1e-6 m of each other."""
    placed = [o for o in objects if o.kind != SIGN]
    return [
        (a, b)
        for a, b in zip(placed, placed[1:])
        if a.zone != b.zone and abs(a.s - b.s) <= 1e-6
    ]


def test_a_work_zone_a_whole_number_of_steps_long_stops_short_of_its_end() -> None:
    """An 80 m work zone 20 m apart has 4 objects; the running sum of the
    steps stopped a few ulps short of its end and placed a fifth there, on
    the exit taper's first cone (#3314)."""
    objects = construction_layout(343.2, 523.2, 3.5)
    work = [o.s for o in objects if o.zone == "work"]
    assert len(work) == 4
    assert work == pytest.approx([413.2, 433.2, 453.2, 473.2])
    assert _stacked(objects) == []


_MUTCD_45 = ConstructionSettings(use_dynamic_spacing=True, speed_limit_mph=45.0)


@pytest.mark.parametrize(
    ("settings", "work"),
    [(ConstructionSettings(), w) for w in (20.0, 40.0, 60.0, 80.0, 100.0)]
    # MUTCD's work zone spacing at 45 mph: twice 45 ft.
    + [(_MUTCD_45, k * 2 * 45 * 0.3048) for k in (1, 2)],
)
def test_no_highway_layout_stacks_objects_at_a_zone_boundary(
    settings: ConstructionSettings, work: float
) -> None:
    """A sweep of decimal starts, with a work zone a whole number of steps
    long after the default 100 m of tapers and buffer (#3314)."""
    stacked = [
        (start, pair)
        for start in (round(i * 0.1, 1) for i in range(1001))
        for pair in _stacked(
            construction_layout(start, start + 100.0 + work, 3.5, settings)
        )
    ]
    assert stacked == []


def test_offside_closes_the_opposite_side() -> None:
    """``offside`` names the side towards opposite traffic, as it does for
    every other placement (route.model.parse_placement_side)."""
    assert ConstructionSettings(side="offside").side == "opposite"


def test_what_the_layout_refuses() -> None:
    with pytest.raises(ValueError):
        construction_layout(50.0, 50.0, 3.5)
    # A kerb side is the map's to resolve before the zone is laid out.
    with pytest.raises(ValueError, match="resolved on the map"):
        construction_layout(0.0, 100.0, 3.5, ConstructionSettings(side="kerb"))
    with pytest.raises(ValueError):
        construction_layout(0.0, 100.0, 3.5, ConstructionSettings(spacing=0.0))


_INF = float("inf")
_NAN = float("nan")


@pytest.fixture
def bounded_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail, not hang, should a layout step on past MAX_ZONE_OBJECTS objects
    in all: a refusal that regresses would otherwise loop for ever."""
    made = [0]
    real = construction_module.ConstructionObject

    def counted(*args: Any) -> Any:
        made[0] += 1
        if made[0] > MAX_ZONE_OBJECTS:
            raise AssertionError("the layout stepped on without end")
        return real(*args)

    monkeypatch.setattr(construction_module, "ConstructionObject", counted)


@pytest.mark.parametrize(
    ("start", "end"),
    [(0.0, _INF), (-_INF, 100.0), (-_INF, _INF), (_NAN, 100.0), (0.0, _NAN)],
)
@pytest.mark.parametrize("settings", [ConstructionSettings(), URBAN_CONSTRUCTION])
@pytest.mark.usefixtures("bounded_layout")
def test_the_layout_refuses_a_zone_that_does_not_end(
    start: float, end: float, settings: ConstructionSettings
) -> None:
    """An infinite zone was stepped through for ever (#1479): refused."""
    with pytest.raises(ValueError, match="finite s"):
        construction_layout(start, end, 3.5, settings)
    with pytest.raises(ValueError, match="finite s"):
        construction_zones(start, end, settings)


_SPACINGS = ("spacing", "warning_zone_spacing")
_LENGTHS = (
    "speed_limit_mph",
    "taper_length_in",
    "taper_length_out",
    "warning_zone_length",
    "buffer_zone_length",
    "termination_zone_length",
    "merge_distance",
)
_OFFSETS = ("work_zone_offset", "warning_sign_offset")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        *[(n, v) for n in _SPACINGS for v in (0.0, -1.0, _INF, -_INF, _NAN)],
        *[(n, v) for n in _LENGTHS for v in (-1.0, _INF, -_INF, _NAN)],
        *[(n, v) for n in _OFFSETS for v in (_INF, -_INF, _NAN)],
        ("merge_signs", -1),
    ],
)
def test_the_settings_refuse_what_would_not_lay_out(name: str, value: float) -> None:
    """A NaN length placed nothing, an infinite one never ended (#1479)."""
    with pytest.raises(ValueError, match=name):
        ConstructionSettings(**{name: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [2.5, True, False, _NAN, "2"])
def test_merge_signs_is_a_whole_number(value: Any) -> None:
    # #2607: 2.5 raised a TypeError from range() mid-run, True read as 1.
    with pytest.raises(ValueError, match="merge_signs"):
        ConstructionSettings(merge_signs=value)


def test_a_whole_merge_signs_is_kept_as_an_int() -> None:
    settings = ConstructionSettings(merge_signs=3.0)  # type: ignore[arg-type]
    assert settings.merge_signs == 3 and type(settings.merge_signs) is int


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("construction_type", "cones"),
        ("construction_type", "Cone"),
        ("construction_type", ""),
        ("construction_type", "sign"),
        ("side", "Left"),
        ("side", "RIGHT"),
        ("side", " left"),
        ("side", "center"),
        ("taper_type", "Curved"),
        ("taper_type", "s-curve"),
        ("taper_type", ""),
        ("layout", "urbn"),
        ("layout", "Urban"),
        ("layout", "rural"),
    ],
)
def test_the_settings_refuse_a_text_field_out_of_its_choices(
    name: str, value: str
) -> None:
    """A typo was read as another choice or as none, in silence: "Left"
    closed the lane from the right, "Curved" was linear and "cones" placed
    nothing (#2263)."""
    with pytest.raises(ValueError, match=rf"^{name} must be one of .*, not {value!r}$"):
        ConstructionSettings(**{name: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("construction_type", "cone"),
        ("construction_type", "barrier"),
        ("construction_type", "mixed"),
        ("side", "right"),
        ("side", "left"),
        ("side", "kerb"),
        ("side", "opposite"),
        ("taper_type", "linear"),
        ("taper_type", "curved"),
        ("layout", "highway"),
        ("layout", "urban"),
    ],
)
def test_the_settings_take_each_text_choice(name: str, value: str) -> None:
    assert getattr(ConstructionSettings(**{name: value}), name) == value  # type: ignore[arg-type]


def test_the_settings_take_their_bounds() -> None:
    """No length, no merge sign, an offset of either sign: all taken."""
    lengths: dict[str, Any] = {name: 0.0 for name in _LENGTHS}
    settings = ConstructionSettings(
        **lengths,
        work_zone_offset=-1.0,
        warning_sign_offset=-2.0,
        merge_signs=0,
    )
    assert construction_layout(0.0, 100.0, 3.5, settings)
    urban = _urban(merge_distance=0.0, merge_signs=0)
    assert construction_layout(0.0, 100.0, 3.5, urban)


@pytest.mark.parametrize("layout", ["highway", "urban"])
@pytest.mark.usefixtures("bounded_layout")
def test_the_layout_refuses_more_objects_than_it_can_place(layout: str) -> None:
    """A spacing so fine it would place more than MAX_ZONE_OBJECTS in a zone
    is refused up front, not stepped through."""
    fine = ConstructionSettings(spacing=1e-9, layout=layout)
    with pytest.raises(ValueError, match=str(MAX_ZONE_OBJECTS)):
        construction_layout(0.0, 1000.0, 3.5, fine)
    # A coarser spacing is laid out.
    exact = ConstructionSettings(spacing=1.0, layout=layout)
    assert construction_layout(0.0, 1000.0, 3.5, exact)


@pytest.mark.usefixtures("bounded_layout")
def test_the_layout_refuses_a_step_below_the_floats_resolution() -> None:
    """Far along a lane, a step too small to move ``s`` was taken for ever."""
    far = 1e20  # 16384 m between floats here
    with pytest.raises(ValueError, match="too fine"):
        construction_layout(far, far + 1e6, 3.5)


@pytest.mark.usefixtures("bounded_layout")
def test_the_urban_merge_signs_stop_at_the_start() -> None:
    """Many merge signs on a short approach: those clamped to the start are
    one sign, and the rest are not stepped through.  With a warning zone,
    whose first sign stands at the start, none of them is (#3984)."""

    def signs(**changes: Any) -> list[float]:
        many = _urban(merge_signs=10**6, **changes)
        layout = construction_layout(0.0, 300.0, 3.5, many)
        return [o.s for o in layout if o.zone == "merge_signs"]

    assert signs(warning_zone_length=0.0) == [100.0, 50.0, 0.0]
    assert signs() == [100.0, 50.0]


# -- the urban layout (#445) -------------------------------------------------------


def _urban(**changes: Any) -> ConstructionSettings:
    return ConstructionSettings(**{**URBAN_CONSTRUCTION.__dict__, **changes})


def test_the_urban_preset_is_terasims() -> None:
    assert URBAN_CONSTRUCTION.layout == "urban"
    assert URBAN_CONSTRUCTION.spacing == 10.0
    assert URBAN_CONSTRUCTION.warning_zone_length == 200.0
    assert URBAN_CONSTRUCTION.warning_sign_offset == 2.0
    assert URBAN_CONSTRUCTION.merge_distance == 150.0
    assert URBAN_CONSTRUCTION.merge_signs == 2


def test_the_urban_zones_end_in_a_merge_taper_at_the_intersection() -> None:
    # A 300 m approach: a warning zone of 0.3 of it (not 200 m), the work zone
    # to the merge taper, the merge signs 100 m before it, no taper in,
    # buffer or termination zone.
    assert construction_zones(100.0, 400.0, URBAN_CONSTRUCTION) == [
        ("warning", 100.0, 190.0),
        ("work", 190.0, 250.0),
        ("merge_signs", 150.0, 250.0),
        ("merge_taper", 250.0, 400.0),
    ]
    # A long approach: the warning zone is capped at its length.
    long = construction_zones(0.0, 1000.0, URBAN_CONSTRUCTION)
    assert long[0] == ("warning", 0.0, 200.0)
    # No merge taper: the work zone runs to 0.9 of the approach.
    assert construction_zones(0.0, 100.0, _urban(merge_distance=0.0)) == [
        ("warning", 0.0, 30.0),
        ("work", 30.0, 90.0),
    ]
    # A merge taper longer than the approach starts at its start, and the
    # merge signs do not stand before it.
    short = construction_zones(0.0, 100.0, URBAN_CONSTRUCTION)
    assert [z for z, _, _ in short] == ["warning", "merge_signs", "merge_taper"]
    assert short[-1] == ("merge_taper", 0.0, 100.0)


def test_the_urban_layout_steps_through_each_zone() -> None:
    objects = construction_layout(0.0, 300.0, 3.5, URBAN_CONSTRUCTION)
    signs = [(o.zone, o.s) for o in objects if o.kind == SIGN]
    # At most three warning signs, 30 m apart; the merge signs 50 m apart
    # before the taper, the nearest first.
    assert signs == [
        ("warning", 0.0),
        ("warning", 30.0),
        ("warning", 60.0),
        ("merge_signs", 100.0),
        ("merge_signs", 50.0),
    ]
    work = [(o.kind, o.s) for o in objects if o.zone == "work"]
    # Every 10 m from the warning zone's end, short of the taper's start; a
    # barrier every fifth, from the first.
    assert work == [
        (BARRIER, 90.0),
        (CONE, 100.0),
        (CONE, 110.0),
        (CONE, 120.0),
        (CONE, 130.0),
        (BARRIER, 140.0),
    ]
    taper = [o.s for o in objects if o.zone == "merge_taper"]
    # Every 5 m, both ends included: the last cone at the intersection.
    assert taper == pytest.approx([150.0 + 5.0 * i for i in range(31)])
    assert {o.kind for o in objects if o.zone == "merge_taper"} == {CONE}


def test_the_urban_offsets_follow_the_curb_then_cross_the_lane() -> None:
    objects = construction_layout(0.0, 300.0, 3.5, URBAN_CONSTRUCTION)
    edge = 3.5 / 2 - 0.3
    work = [o.t for o in objects if o.zone == "work"]
    # 0.5 m inside the right edge.
    assert work == [pytest.approx(-(3.5 / 2 - 0.5))] * len(work) and work
    taper = [o.t for o in objects if o.zone == "merge_taper"]
    # From 0.3 m inside the right edge to 0.3 m inside the left: shut.
    assert taper[0] == pytest.approx(-edge)
    assert taper[15] == pytest.approx(0.0)
    assert taper[-1] == pytest.approx(edge)
    assert all(b > a for a, b in zip(taper, taper[1:]))
    # Signs 2 m out on the shoulder of the closed side.
    signs = [o.t for o in objects if o.kind == SIGN]
    assert signs == [pytest.approx(-(1.75 + 2.0))] * len(signs) and signs
    # From the left, mirrored, and a curved taper an s-curve.
    left = construction_layout(
        0.0, 300.0, 3.5, _urban(side="left", taper_type="curved")
    )
    curved = [o.t for o in left if o.zone == "merge_taper"]
    p = 3 / 30
    assert curved[0] == pytest.approx(edge) and curved[-1] == pytest.approx(-edge)
    assert curved[3] == pytest.approx(edge - 2 * edge * (3 * p * p - 2 * p**3))
    assert {o.t for o in left if o.zone == "work"} == {1.25}


def test_the_urban_work_zone_kinds_and_spacing() -> None:
    def kinds(settings: ConstructionSettings) -> list[str]:
        layout = construction_layout(0.0, 1000.0, 3.5, settings)
        return [o.kind for o in layout if o.zone == "work"][:6]

    assert kinds(_urban(construction_type="barrier")) == [BARRIER] * 6
    assert kinds(_urban(construction_type="mixed")) == [CONE, CONE, BARRIER] * 2
    taper = [
        o.s
        for o in construction_layout(0.0, 300.0, 3.5, _urban(spacing=8.0))
        if o.zone == "merge_taper"
    ]
    # Half the spacing; as TeraSim's, the last cone a whole step on, short of
    # the intersection when the taper is no whole number of steps (150 / 4).
    assert taper[1] - taper[0] == pytest.approx(4.0)
    assert taper[-1] == pytest.approx(298.0) and len(taper) == 38
    # Merge signs clamped to the approach's start stand there once, and not
    # at all where the warning zone's first sign stands (#3984).
    clamped = construction_layout(
        0.0, 200.0, 3.5, _urban(merge_signs=3, warning_zone_length=0.0)
    )
    assert [o.s for o in clamped if o.zone == "merge_signs"] == [0.0]
    warned = construction_layout(0.0, 200.0, 3.5, _urban(merge_signs=3))
    assert [o.s for o in warned if o.zone == "merge_signs"] == []


@pytest.mark.parametrize(
    ("start", "end", "changes"),
    [
        *[
            (0.0, end, {"merge_signs": n})
            for end in (100.0, 200.0, 250.0, 260.0, 300.0, 1000.0)
            for n in (1, 2, 3)
        ],
        # A merge sign on the warning zone's third sign, at 60 m.
        (0.0, 260.0, {}),
        # The two worked out a few ulps apart.
        (423.7, 733.7, {}),
        (85.8, 310.8, {"merge_signs": 3, "warning_zone_spacing": 25.0}),
    ],
)
def test_no_two_urban_props_share_a_spot(
    start: float, end: float, changes: dict[str, Any]
) -> None:
    objects = construction_layout(start, end, 3.5, _urban(**changes))
    for i, a in enumerate(objects):
        for b in objects[i + 1 :]:
            assert not (abs(a.s - b.s) < 1e-6 and abs(a.t - b.t) < 1e-6), (a, b)


def test_an_urban_work_zone_with_no_merge_taper_includes_its_end() -> None:
    # As TeraSim's: with nothing standing at 0.9 of the approach, the work
    # zone's last object does.
    objects = construction_layout(0.0, 100.0, 3.5, _urban(merge_distance=0.0))
    assert [o.s for o in objects if o.zone == "work"] == pytest.approx(
        [30.0 + 10.0 * i for i in range(7)]
    )
    assert {o.zone for o in objects} == {"warning", "work"}


def test_an_urban_zone_with_no_warning_zone_has_no_warning_signs() -> None:
    settings = _urban(warning_zone_length=0.0)
    zones = construction_zones(0.0, 300.0, settings)
    assert zones[0] == ("work", 0.0, 150.0)
    objects = construction_layout(0.0, 300.0, 3.5, settings)
    assert not [o for o in objects if o.zone == "warning"]


def test_the_urban_editor_action_starts_from_the_preset() -> None:
    # The editor's urban_construction_zone, at its defaults, is the preset.
    from autoware_carla_scenario.actions.base import TickTiming
    from autoware_carla_scenario.authoring import registry
    from autoware_carla_scenario.authoring._builders_generated import (
        build_urban_construction_zone_action,
    )

    spec = registry.get_action_spec("urban_construction_zone")
    assert spec is not None
    compiled = SimpleNamespace(
        params=registry.default_params(spec.fields), label="urban"
    )
    action = build_urban_construction_zone_action(
        compiled,  # type: ignore[arg-type]
        None,
        TickTiming.PRE_TICK,
        None,  # type: ignore[arg-type]
    )
    assert isinstance(action, ConstructionZoneAction)
    assert action._settings == URBAN_CONSTRUCTION


def test_what_the_urban_layout_refuses() -> None:
    with pytest.raises(ValueError):
        construction_layout(0.0, 100.0, 3.5, _urban(spacing=0.0))
    with pytest.raises(ValueError):
        construction_layout(0.0, 300.0, 3.5, _urban(warning_zone_spacing=0.0))
    with pytest.raises(ValueError):
        construction_layout(0.0, 100.0, 3.5, _urban(layout="rural"))
    with pytest.raises(ValueError):
        construction_zones(0.0, 100.0, _urban(layout="rural"))


# -- the action -------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_props_standing() -> Iterator[None]:
    prop_module.clear_props()
    yield
    prop_module.clear_props()


class _Prop:
    def __init__(self, blueprint: str, transform: Any) -> None:
        self.blueprint, self.transform = blueprint, transform
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


class _World:
    def __init__(
        self,
        props: tuple[str, ...] = (
            "constructioncone",
            "streetbarrier",
            "warningconstruction",
        ),
    ) -> None:
        self.props = props
        self.spawned: list[_Prop] = []

    def get_blueprint_library(self) -> Any:
        def find(name: str) -> list[str]:
            return [name] if any(name.endswith(p) for p in self.props) else []

        return SimpleNamespace(filter=find)

    def get_map(self) -> Any:
        ground = SimpleNamespace(
            transform=SimpleNamespace(location=SimpleNamespace(z=0.0))
        )
        return SimpleNamespace(get_waypoint=lambda *a, **k: ground)

    def try_spawn_actor(self, blueprint: str, transform: Any) -> Optional[_Prop]:
        prop = _Prop(blueprint, transform)
        self.spawned.append(prop)
        return prop


class _Backend:
    def __init__(self) -> None:
        self.vehicles: dict[str, tuple[float, float, Optional[float]]] = {
            "in_zone": (-80.0, 1.75, 0.0),
            "elsewhere": (-80.0, -1.75, 0.0),
        }
        self.removed: list[str] = []
        self.closed: list[Any] = []
        self.reopened: list[str] = []
        self.held: set[str] = set()

    def background_vehicles(
        self, world: Any
    ) -> dict[str, tuple[float, float, Optional[float]]]:
        return dict(self.vehicles)

    def released_background(self, world: Any) -> set[str]:
        return set(self.held)

    def remove_background(self, world: Any, handle: str) -> None:
        self.removed.append(handle)

    def close_lane(self, world: Any, transform: Any) -> Optional[str]:
        self.closed.append(transform)
        return "lane"

    def reopen_lane(self, world: Any, handle: str) -> None:
        self.reopened.append(handle)


def _run(action: ConstructionZoneAction, world: _World, times: list[float]) -> None:
    for t in times:
        action.tick(world, t)  # type: ignore[arg-type]


def test_the_zone_appears_at_its_start_and_is_cleared_away_at_its_end() -> None:
    world, backend = _World(), _Backend()
    action = ConstructionZoneAction(
        rm.W_IN1, 20.0, 70.0, SHORT, start_time=1.0, end_time=3.0
    )
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, world, [0.0, 0.5])
    assert world.spawned == []
    _run(action, world, [1.0])
    assert len(world.spawned) == 11 and action.prop_count == 11
    # The first cone of the entry taper: 20 m along W_IN1, at the right edge.
    cone = world.spawned[2]
    assert cone.blueprint == "static.prop.constructioncone"
    location = cone.transform.location
    assert (location.x, location.y) == pytest.approx((-90.0, 1.75 + 1.45), abs=0.05)
    # Past W_IN1's end (50 m), on along W_IN2.
    assert world.spawned[7].transform.location.x == pytest.approx(-60.0, abs=0.05)
    # The background vehicle in the zone is gone; the lane closed once per
    # lanelet the cones stand on (W_IN1, W_IN2), on its centreline.
    assert backend.removed == ["in_zone"]
    assert [t.location.y for t in backend.closed] == pytest.approx([1.75, 1.75])
    assert backend.reopened == []
    _run(action, world, [2.0, 3.0, 3.1])
    assert all(p.destroyed for p in world.spawned) and action.prop_count == 0
    # Each closure reopened once, though both are of one lane (#1294).
    assert backend.reopened == ["lane", "lane"]
    assert action.cleared
    _run(action, world, [3.2, 3.3])
    assert action.state is ActionState.COMPLETE


@pytest.mark.parametrize("traffic", ["right_hand", "left_hand"])
@pytest.mark.parametrize("side", ["kerb", "opposite"])
def test_a_zone_closes_from_the_side_the_traffic_names(traffic: str, side: str) -> None:
    """``kerb`` closes the lane from the side away from its opposite traffic,
    ``opposite`` from the side towards it: on the crossroads (right-hand
    traffic) the right and the left, on its mirror image (left-hand traffic)
    the left and the right -- the same document on either map."""
    if traffic == "left_hand":
        manager = MapManager.get_instance()
        manager._lanelet_map = rm.mirrored(manager._lanelet_map)
        manager._routing_graph = rm.routing_graph(manager._lanelet_map)
    kerb = "right" if traffic == "right_hand" else "left"
    named = kerb if side == "kerb" else {"left": "right", "right": "left"}[kerb]
    placed = []
    for each in (side, named):
        settings = ConstructionSettings(**{**SHORT.__dict__, "side": each})
        world = _World()
        action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, settings)
        action.set_traffic_backend(_Backend())  # type: ignore[arg-type]
        _run(action, world, [0.0])
        placed.append(
            [(p.transform.location.x, p.transform.location.y) for p in world.spawned]
        )
        assert action.prop_count == 11
        # Which side it closes from does not change the props it needs.
        assert action.required_blueprints() == {
            "construction_zone": frozenset(
                DEFAULT_PROP_BLUEPRINTS[kind] for kind in SHORT_KINDS
            )
        }
    assert placed[0] == pytest.approx(placed[1])
    # The first cone of the entry taper stands at the closed side's edge.
    # CARLA's y is the map's flipped; W_IN1 is at y -1.75 in right-hand
    # traffic, +1.75 in left-hand.
    lane_y = -1.75 if traffic == "right_hand" else 1.75
    edge = 1.45 if named == "left" else -1.45
    assert placed[0][2] == pytest.approx((-90.0, -(lane_y + edge)), abs=0.05)


def _narrowing_lane() -> Any:
    """A lane east along y = 0: lanelet 1 (x 0..10), 3.5 m wide, then lanelet
    2 (x 10..300), narrowing to 2.8 m by x = 20 and that wide on."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    ids = iter(range(100, 1000))

    def bound(y_wide: float, y_narrow: float) -> tuple[Any, Any]:
        """Lanelet 1's bound at *y_wide* and lanelet 2's, from its end point
        (shared, so the graph links them) to *y_narrow*."""
        points = [Point3d(next(ids), x, y_wide, 0.0) for x in (0.0, 10.0)]
        points += [Point3d(next(ids), 20.0 * k, y_narrow, 0.0) for k in range(1, 16)]
        attributes = {"type": "line_thin", "subtype": "dashed"}
        return (
            LineString3d(next(ids), points[:2], AttributeMap(attributes)),
            LineString3d(next(ids), points[1:], AttributeMap(attributes)),
        )

    road = {"type": "lanelet", "subtype": "road", "location": "urban"}
    (left_a, left_b), (right_a, right_b) = bound(1.75, 1.4), bound(-1.75, -1.4)
    lanelet_map = LaneletMap()
    lanelet_map.add(Lanelet(1, left_a, right_a, AttributeMap(road)))
    lanelet_map.add(Lanelet(2, left_b, right_b, AttributeMap(road)))
    return lanelet_map


@pytest.mark.parametrize("narrowing", [True, False])
def test_a_zone_is_laid_out_for_the_lane_where_it_stands(narrowing: bool) -> None:
    """The lane's width is read where the zone starts, on the lanelet its
    start lands on, not at the end of the lanelet it is measured from (#4512):
    on a lane that narrows from 3.5 to 2.8 m past that lanelet, the edge
    cones stand 0.3 m inside the narrow lane's edge, all within its bounds.
    On a lane of one width (the crossroads' W_IN1, W_IN2), a zone starting
    past its first lanelet is laid out as one starting on it."""
    manager = MapManager.get_instance()
    if narrowing:
        manager._lanelet_map = _narrowing_lane()
        manager._routing_graph = rm.routing_graph(manager._lanelet_map)
        lanelet, start, half, centre = 1, 150.0, 1.4, 0.0
    else:
        lanelet, start, half, centre = rm.W_IN1, 60.0, 1.75, 1.75
    world = _World()
    action = ConstructionZoneAction(lanelet, start, start + 30.0, SHORT)
    _run(action, world, [0.0])
    cones = [
        abs(p.transform.location.y - centre)
        for p in world.spawned
        if p.blueprint == DEFAULT_PROP_BLUEPRINTS[CONE]
    ]
    assert cones and action.prop_count == len(world.spawned)
    # The entry taper's first cone at the closed side's edge, 0.3 m inside.
    assert max(cones) == pytest.approx(half - 0.3, abs=0.01)
    assert all(t < half for t in cones)


def test_the_zone_leaves_a_vehicle_an_adversity_drives_alone() -> None:
    """A background vehicle NADE drives is the adversity's: taking it off the
    road would leave it driving a destroyed actor (#3419)."""
    world, backend = _World(), _Backend()
    backend.held = {"in_zone"}
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT, start_time=0.0)
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, world, [0.0])
    assert action.prop_count == 11 and backend.removed == []


def test_whole_tick_times_are_met_on_their_tick_on_a_summed_clock() -> None:
    """CARLA's clock is a running sum of the 0.05 s tick, so tick 10 reads a
    hair below 0.5 and tick 60 a hair below 3.0; the zone still appears and
    is cleared away on those ticks, not one late (#819)."""
    clock, now = [], 0.0
    for _ in range(70):
        clock.append(now)
        now += 0.05
    assert clock[10] < 0.5 and clock[60] < 3.0
    world = _World()
    action = ConstructionZoneAction(
        rm.W_IN1,
        20.0,
        70.0,
        SHORT,
        start_time=0.5,
        end_time=3.0,
        close_lane=False,
        clear_traffic=False,
    )
    placed: Optional[int] = None
    cleared: Optional[int] = None
    for tick, t in enumerate(clock):
        action.tick(world, t)  # type: ignore[arg-type]
        if placed is None and action.prop_count > 0:
            placed = tick
        if cleared is None and action.cleared:
            cleared = tick
    assert (placed, cleared) == (10, 60)


def test_a_zone_for_good_is_cleared_away_when_the_run_ends() -> None:
    world = _World()
    action = ConstructionZoneAction(
        rm.W_IN1, 20.0, 70.0, SHORT, close_lane=False, clear_traffic=False
    )
    _run(action, world, [0.0, 10.0, 100.0])
    assert action.prop_count == 11 and not action.cleared
    # Its props are SpawnAction's, named by the zone; the runner takes them
    # away when the run ends, after closing the action.
    assert len(prop_module.standing_props()) == 11
    assert f"{action._prefix}/taper_in/2" in prop_module.standing_props()
    assert action._prefix.startswith("construction_zone#")
    action.close()
    assert action.prop_count == 0
    prop_module.clear_props()
    assert all(p.destroyed for p in world.spawned)


def test_two_zones_of_one_label_each_own_their_props() -> None:
    """Two zones on the default label name their props apart: placing the
    second leaves the first's standing, and clearing the first away removes
    only its own (#2013)."""
    world = _World()
    first = ConstructionZoneAction(
        rm.W_IN1, 20.0, 70.0, SHORT, end_time=2.0, close_lane=False, clear_traffic=False
    )
    second = ConstructionZoneAction(
        rm.W_IN1, 20.0, 70.0, SHORT, close_lane=False, clear_traffic=False
    )
    assert first.label == second.label == "construction_zone"
    _run(first, world, [0.0])
    _run(second, world, [0.0])
    assert first.prop_count == second.prop_count == 11
    assert len(world.spawned) == 22
    assert not any(p.destroyed for p in world.spawned)
    assert len(prop_module.standing_props()) == 22
    _run(first, world, [2.0])
    assert first.cleared and first.prop_count == 0
    assert all(p.destroyed for p in world.spawned[:11])
    assert not any(p.destroyed for p in world.spawned[11:])
    assert second.prop_count == 11
    standing = prop_module.standing_props()
    assert len(standing) == 11
    assert all(name.startswith(second._prefix + "/") for name in standing)


def test_short_places_signs_and_cones() -> None:
    placed = construction_layout(20.0, 70.0, 3.5, SHORT)
    assert {item.kind for item in placed} == SHORT_KINDS


def test_a_missing_prop_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    world = _World(props=("constructioncone",))
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT)
    with caplog.at_level(logging.WARNING):
        _run(action, world, [0.0])
    assert {p.blueprint for p in world.spawned} == {"static.prop.constructioncone"}
    # Said once, naming only the props of the kinds the layout places.
    (said,) = [r.getMessage() for r in caplog.records if "no prop" in r.getMessage()]
    assert "'static.prop.warningconstruction'" in said
    assert "streetbarrier" not in said


def test_a_zone_needs_the_props_its_layout_places() -> None:
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT)
    assert action.required_blueprints() == {
        action.label: frozenset(DEFAULT_PROP_BLUEPRINTS[kind] for kind in SHORT_KINDS)
    }
    # On the route it may land where it has a warning zone: every kind counts.
    on_route = ConstructionZoneAction(
        0, 20.0, 70.0, SHORT, route_pose=RouteLanePose(ds=10.0, anchor="start")
    )
    assert on_route.required_blueprints() == {
        on_route.label: frozenset(DEFAULT_PROP_BLUEPRINTS.values())
    }


def test_a_zone_with_none_of_its_props_is_refused_at_setup() -> None:
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT)
    with pytest.raises(ValueError, match="cannot be run on this server") as raised:
        check_required_blueprints([action], _World(props=()))  # type: ignore[arg-type]
    message = str(raised.value)
    assert action.label in message
    for kind in SHORT_KINDS:
        assert repr(DEFAULT_PROP_BLUEPRINTS[kind]) in message
    # One of its kinds' props is enough: the rest are skipped when placed.
    check_required_blueprints([action], _World(props=("constructioncone",)))  # type: ignore[arg-type]


def test_an_urban_zone_is_placed_by_the_same_action() -> None:
    world, backend = _World(), _Backend()
    urban = _urban(merge_distance=40.0, warning_zone_length=20.0)
    action = ConstructionZoneAction(rm.W_IN1, 0.0, 100.0, urban)
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, world, [0.0])
    expected = construction_layout(0.0, 100.0, 3.5, urban)
    assert len(world.spawned) == len(expected) == action.prop_count
    # The last cone of the merge taper, at W_IN2's end, 0.3 m inside the
    # left edge: the lane is shut before the intersection.
    last = world.spawned[-1].transform.location
    assert (last.x, last.y) == pytest.approx((-10.0, 1.75 - 1.45), abs=0.05)
    assert f"{action._prefix}/merge_taper/" + str(len(expected) - 1) in (
        prop_module.standing_props()
    )
    assert backend.removed == ["in_zone"] and len(backend.closed) == 2


class _BoxedWorld(_World):
    """A world whose props have CARLA's box: the street barrier's, 1.215 m
    long and 0.37 m wide (mini-carla's, as CARLA's)."""

    def try_spawn_actor(self, blueprint: str, transform: Any) -> Optional[_Prop]:
        prop = super().try_spawn_actor(blueprint, transform)
        assert prop is not None
        prop.bounding_box = SimpleNamespace(  # type: ignore[attr-defined]
            extent=SimpleNamespace(x=0.6075, y=0.1858, z=0.5346)
        )
        return prop


def _barricades(world: _World) -> list[tuple[float, float, float]]:
    """``(x, y, yaw)`` (CARLA's) of each barrier standing broadside on."""
    return [
        (
            p.transform.location.x,
            p.transform.location.y,
            p.transform.rotation.yaw % 180.0,
        )
        for p in world.spawned
        if p.blueprint == DEFAULT_PROP_BLUEPRINTS[BARRIER]
    ]


def test_a_zone_that_closes_the_road_barricades_every_lane_of_it() -> None:
    """With ``close_road``, a barricade stands across the W road where the
    work starts (x = -90) and where it ends (x = -40): its two eastbound
    lanes (W_IN, W_OUT_LANE) and its westbound one (W_BACK), from y = -7 to
    +3.5 in the map (CARLA's y flipped), barriers abutting broadside on,
    each lane's outermost against its bound."""
    world, backend = _BoxedWorld(), _Backend()
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT, close_road=True)
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, world, [0.0])
    placed = _barricades(world)
    # SHORT's layout has no barrier: these are the barricades', three a lane.
    assert len(placed) == 18 and action.prop_count == 11 + 18
    assert {round(yaw) for _x, _y, yaw in placed} == {90}
    for x in (-90.0, -40.0):
        ys = sorted(-y for px, y, _yaw in placed if px == pytest.approx(x))
        assert len(ys) == 9
        # Every lane covered from bound to bound, with no gap between pieces.
        covered = sorted((y - 0.6075, y + 0.6075) for y in ys)
        assert covered[0][0] == pytest.approx(-7.0)
        assert covered[-1][1] == pytest.approx(3.5)
        for (_lo, hi), (lo, _hi) in zip(covered, covered[1:]):
            assert lo <= hi + 1e-6
    names = prop_module.standing_props()
    assert (
        sum(name.startswith(f"{action._prefix}/barricade_in/") for name in names) == 9
    )
    assert (
        sum(name.startswith(f"{action._prefix}/barricade_out/") for name in names) == 9
    )
    # The backend's vehicles on any lane of it between the two are gone,
    # and every lane is closed there: each eastbound one from x = -90 on,
    # the westbound one from x = -40 on, over the zone's 50 m.
    assert sorted(backend.removed) == ["elsewhere", "in_zone"]
    closed = sorted((t.location.x, -t.location.y) for t in backend.closed)
    assert closed == pytest.approx(
        sorted(
            [(-75.0, -1.75), (-50.0, -1.75), (-75.0, -5.25), (-50.0, -5.25)]
            + [(-75.0, 1.75), (-50.0, 1.75)]
        )
    )
    # Cleared away with the rest of the zone.
    action.close()
    prop_module.clear_props()
    assert all(p.destroyed for p in world.spawned)


def test_a_one_way_road_across_is_its_own_lanes() -> None:
    from autoware_carla_scenario.route.active import map_features
    from autoware_carla_scenario.route.geometry import _centreline, _point_at

    features = map_features()
    lanelet = features.map.laneletLayer[rm.ONE_WAY1]
    x, y = _point_at(_centreline(lanelet), 10.0)
    across = features.lanes_across(lanelet, x, y)
    assert [(int(each.id), same) for each, same in across] == [(rm.ONE_WAY1, True)]


def test_a_zone_that_closes_the_road_needs_its_barrier() -> None:
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT, close_road=True)
    assert action.required_blueprints() == {
        action.label: frozenset(
            DEFAULT_PROP_BLUEPRINTS[kind] for kind in {*SHORT_KINDS, BARRIER}
        )
    }


def test_without_a_barrier_the_road_is_not_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A server without the barrier's prop places the rest of the zone, said
    once, as any missing prop is."""
    world = _BoxedWorld(props=("constructioncone", "warningconstruction"))
    action = ConstructionZoneAction(
        rm.W_IN1,
        20.0,
        70.0,
        SHORT,
        close_lane=False,
        clear_traffic=False,
        close_road=True,
    )
    with caplog.at_level(logging.WARNING):
        _run(action, world, [0.0])
    assert _barricades(world) == [] and action.prop_count == 11
    (said,) = [r.getMessage() for r in caplog.records if "no prop" in r.getMessage()]
    assert "streetbarrier" in said


def test_a_barrier_with_no_box_closes_no_road(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Its breadth is read off the first barrier's box: with none to read,
    the barricade stops at that one, said."""
    world = _World()
    for prop in ("constructioncone", "warningconstruction", "streetbarrier"):
        assert prop in world.props
    action = ConstructionZoneAction(
        rm.W_IN1,
        20.0,
        70.0,
        SHORT,
        close_lane=False,
        clear_traffic=False,
        close_road=True,
    )
    original = world.try_spawn_actor

    def no_box(blueprint: str, transform: Any) -> Optional[_Prop]:
        prop = original(blueprint, transform)
        assert prop is not None
        prop.bounding_box = SimpleNamespace(  # type: ignore[attr-defined]
            extent=SimpleNamespace(x=0.0, y=0.0, z=0.0)
        )
        return prop

    world.try_spawn_actor = no_box  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        _run(action, world, [0.0])
    assert len(_barricades(world)) == 2  # the first of each barricade
    said = [r.getMessage() for r in caplog.records if "not closed" in r.getMessage()]
    assert len(said) == 2 and "breadth" in said[0]


@pytest.mark.parametrize(
    ("right", "left", "breadth", "offsets"),
    [
        # A 3.5 m lane, 1.215 m pieces: the centre one, one against each bound.
        (1.75, 1.75, 1.215, [0.0, 1.1425, -1.1425]),
        # Pieces that fit a whole number of times abut, with none extra.
        (1.5, 1.5, 1.0, [0.0, 1.0, -1.0]),
        # A lane off its centreline: more pieces on its wider side.
        (1.0, 2.5, 1.0, [0.0, 1.0, 2.0, -0.5]),
        # A lane narrower than one piece: that one.
        (0.4, 0.4, 1.0, [0.0]),
    ],
)
def test_the_barricade_closes_a_lane_from_bound_to_bound(
    right: float, left: float, breadth: float, offsets: list[float]
) -> None:
    from autoware_carla_scenario.actions.construction_zone import _barricade_offsets

    found = _barricade_offsets(right, left, breadth)
    assert found == pytest.approx(offsets)
    covered = sorted((t - breadth / 2.0, t + breadth / 2.0) for t in found)
    assert covered[0][0] <= -right + 1e-9 and covered[-1][1] >= left - 1e-9
    for (_lo, hi), (lo, _hi) in zip(covered, covered[1:]):
        assert lo <= hi + 1e-9


def test_the_zone_is_cleared_by_each_vehicle_s_height_where_it_is_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A vehicle's height reaches on_lanelet, which tells an overpass from the
    # road beneath it by it; one whose height is not known (None, SUMO's
    # queue model) is placed in plan view (#1586).
    from autoware_carla_scenario.actions import construction_zone

    asked: dict[float, bool] = {}
    real = construction_zone.on_lanelet

    def recording(pose: Any, lanelet_id: int, *, by_height: bool = True) -> bool:
        asked[pose.x] = by_height
        if by_height:
            assert pose.z == pytest.approx(2.5)
        return real(pose, lanelet_id, by_height=by_height)

    monkeypatch.setattr(construction_zone, "on_lanelet", recording)
    world, backend = _World(), _Backend()
    backend.vehicles = {"high": (-80.0, 1.75, 2.5), "unknown": (-70.0, 1.75, None)}
    action = ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, SHORT)
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, world, [0.0])
    assert asked == {-80.0: True, -70.0: False}
    assert backend.removed == ["high", "unknown"]


@pytest.mark.parametrize("fired_at", [3.0, 5.0])
def test_a_zone_triggered_once_its_window_has_closed_is_never_placed(
    fired_at: float, caplog: pytest.LogCaptureFixture
) -> None:
    """A trigger at or after end_time (both absolute) would place the zone and
    clear it away on one tick: every prop spawned and destroyed, the lane
    closed and reopened, real background vehicles removed, for a zone that
    never stands (#2719).  It is not placed, says so once, and completes."""
    world, backend = _World(), _Backend()
    action = ConstructionZoneAction(
        rm.W_IN1,
        20.0,
        70.0,
        SHORT,
        start_time=1.0,
        end_time=3.0,
        condition=ElapsedTimeCondition(fired_at, label="late"),
    )
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        _run(action, world, [0.0, 2.0, fired_at, fired_at + 0.1, fired_at + 0.2])
    assert world.spawned == [] and action.prop_count == 0
    assert backend.removed == [] and backend.closed == []
    assert backend.reopened == []
    assert action.cleared and action.state is ActionState.COMPLETE
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "not placed" in warnings[0]
    assert action.label in warnings[0]


def test_what_the_action_refuses() -> None:
    with pytest.raises(ValueError):
        ConstructionZoneAction(rm.W_IN1, 70.0, 20.0)
    with pytest.raises(ValueError):
        ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, start_time=-1.0)
    with pytest.raises(ValueError):
        ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, start_time=5.0, end_time=5.0)


@pytest.mark.parametrize(
    ("start_s", "end_s"),
    [(0.0, _INF), (-_INF, 70.0), (-_INF, _INF), (_NAN, 70.0), (20.0, _NAN)],
)
def test_refuses_a_zone_that_is_not_finite(start_s: float, end_s: float) -> None:
    """An infinite zone would be laid out for ever when placed (#1479)."""
    with pytest.raises(ValueError, match="start_s and end_s must be finite"):
        ConstructionZoneAction(rm.W_IN1, start_s, end_s)


@pytest.mark.parametrize("start_time", [float("nan"), float("inf"), float("-inf")])
def test_refuses_a_start_time_that_is_not_finite(start_time: float) -> None:
    """A NaN start time fails every comparison, so the zone would never appear."""
    with pytest.raises(ValueError, match="start_time must be finite"):
        ConstructionZoneAction(rm.W_IN1, 20.0, 70.0, start_time=start_time)


@pytest.mark.parametrize(
    "arguments",
    [
        {"lanelet_id": True},
        {"lanelet_id": 7.9},
        {"lanelet_id": "7"},
        {"start_s": False},
        {"end_s": True},
        {"start_time": False},
        {"end_time": True},
    ],
)
def test_a_zone_refuses_a_boolean_for_a_number(arguments: dict[str, Any]) -> None:
    """A boolean is no lanelet, distance or time, though Python counts it as
    0 or 1: refused, as every other action does (#2899)."""
    given: dict[str, Any] = {
        "lanelet_id": 7,
        "start_s": 0.0,
        "end_s": 30.0,
        "start_time": 0.0,
        "end_time": None,
        **arguments,
    }
    with pytest.raises(ValueError, match=r"must be (an integer|a number)"):
        ConstructionZoneAction(**given)


@pytest.mark.parametrize("blueprint", ["static.prop.*", "vehicle.tesla.model3"])
def test_a_zone_refuses_a_blueprint_that_is_no_prop_when_built(blueprint: str) -> None:
    # It raised only once the props were placed, mid-run (#3298).
    with pytest.raises(ValueError, match="blueprints"):
        ConstructionZoneAction(
            rm.W_IN1, 20.0, 70.0, SHORT, blueprints={"cone": blueprint}
        )


# -- on the scenario's route -------------------------------------------------------

#: The route straight through the crossroads, from the W road onto the E road.
_STRAIGHT = {
    "segments": [
        {"kind": "lane", "length": {"max": 60}},
        {"kind": "junction", "turn": "straight", "traffic_light": "yes"},
        {"kind": "lane", "length": {"max": 50}},
    ]
}


@pytest.fixture
def on_route(crossroads: None) -> Iterator[None]:  # noqa: F811
    """The crossroads loaded, its straight route the scenario's."""
    manager = MapManager.get_instance()
    road = (manager.lanelet_map, manager.routing_graph)
    (match,) = find_route_matches(parse_route_search(_STRAIGHT), *road)
    set_scenario_route(match, *road)
    yield
    clear_scenario_route()


@pytest.mark.usefixtures("on_route")
def test_a_zone_on_a_route_pose_counts_from_where_the_pose_lands() -> None:
    """80 m before the junction's entry (W_IN2's end, x = -10) is 20 m along
    W_IN1: the zone from there, 0 to 50 m, is the one from 20 to 70 m along
    W_IN1, whatever its lanelet_id (0)."""
    by_lanelet, by_route = _World(), _World()
    _run(
        ConstructionZoneAction(
            rm.W_IN1, 20.0, 70.0, SHORT, close_lane=False, clear_traffic=False
        ),
        by_lanelet,
        [0.0],
    )
    action = ConstructionZoneAction(
        0,
        0.0,
        50.0,
        SHORT,
        close_lane=False,
        clear_traffic=False,
        route_pose=RouteLanePose(ds=-80.0, anchor="junction:0:entry"),
    )
    _run(action, by_route, [0.0])
    assert action.prop_count == len(by_lanelet.spawned) == 11
    for mine, theirs in zip(by_route.spawned, by_lanelet.spawned):
        assert (mine.transform.location.x, mine.transform.location.y) == (
            pytest.approx(
                (theirs.transform.location.x, theirs.transform.location.y), abs=1e-6
            )
        )


@pytest.mark.usefixtures("crossroads")
def test_a_route_pose_with_no_route_is_not_placed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A route pose the run cannot place (no route here) is said once; the
    zone is not placed, and the run goes on."""
    clear_scenario_route()
    world = _World()
    action = ConstructionZoneAction(
        0,
        0.0,
        50.0,
        SHORT,
        route_pose=RouteLanePose(ds=10.0, anchor="start"),
    )
    with caplog.at_level(logging.WARNING):
        _run(action, world, [0.0, 0.1, 0.2])
    assert world.spawned == [] and action.prop_count == 0
    assert action.cleared and action.state is ActionState.COMPLETE
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "route pose" in warnings[0]


def test_a_zone_refuses_a_route_pose_that_is_not_on_a_lane() -> None:
    with pytest.raises(ValueError, match="lane route pose"):
        ConstructionZoneAction(
            0,
            0.0,
            50.0,
            route_pose=RouteRoadsidePose(ds=10.0),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="takes ds, d_lane and anchor"):
        ConstructionZoneAction(
            0, 0.0, 50.0, route_pose=RouteLanePose(ds=10.0, offset=1.0)
        )
    with pytest.raises(ValueError, match="takes ds, d_lane and anchor"):
        ConstructionZoneAction(0, 0.0, 50.0, route_pose=RouteLanePose(yaw=0.5))


# -- the card ----------------------------------------------------------------------

_ZONE_DOCUMENT = """
id: logical_work_zone
title: A work zone on the route
timeout_seconds: 60
route:
  segments:
    - kind: lane
      length: {min: 30, max: 60}
    - kind: junction
      turn: straight
    - kind: lane
      length: {max: 40}
  ego_spawn_s: 5.0
  ego_goal: true
entities:
  - {id: ego, kind: ego, driven_by: autopilot}
actions:
  - id: zone
    type: construction_zone
    params:
      lanelet_id: 0
      route_pose: "lane anchor=start ds=20"
      start_s: 0
      end_s: 40
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


def _zone_card(**params: Any) -> tuple[Any, list[str]]:
    """The document with the zone card's *params* changed (``None`` drops
    one), and its validation errors."""
    raw = yaml.safe_load(_ZONE_DOCUMENT)
    card = raw["actions"][0]
    for name, value in params.items():
        if name == "type":
            card["type"] = value
        elif value is None:
            card["params"].pop(name, None)
        else:
            card["params"][name] = value
    document = ScenarioDocument.model_validate(raw)
    errors = [
        f"{i.path}: {i.message}"
        for i in validate_document(document).issues
        if i.severity == "error"
    ]
    return document, errors


@pytest.mark.parametrize("card", ["construction_zone", "urban_construction_zone"])
def test_a_zone_card_on_a_route_pose_needs_no_lanelet(card: str) -> None:
    document, errors = _zone_card(type=card)
    assert errors == []
    built = compile_document(document)
    action = instantiate_action(built.actions[0], BuildContext(scenario=None))
    assert isinstance(action, ConstructionZoneAction)
    assert action._route_pose == RouteLanePose(ds=20.0, anchor="start")


@pytest.mark.parametrize("card", ["construction_zone", "urban_construction_zone"])
@pytest.mark.parametrize("side", ["kerb", "opposite"])
def test_a_zone_card_takes_a_side_the_traffic_names(card: str, side: str) -> None:
    document, errors = _zone_card(type=card, side=side)
    assert errors == []
    built = compile_document(document)
    action = instantiate_action(built.actions[0], BuildContext(scenario=None))
    assert isinstance(action, ConstructionZoneAction)
    assert action._settings.side == side


@pytest.mark.parametrize("card", ["construction_zone", "urban_construction_zone"])
def test_a_zone_card_takes_offside_for_opposite(card: str) -> None:
    """``offside`` is an alias of ``opposite`` on a zone card, as it is for
    every placement (#3783): validated, compiled and read as ``opposite``."""
    document, errors = _zone_card(type=card, side="offside")
    assert errors == []
    built = compile_document(document)
    action = instantiate_action(built.actions[0], BuildContext(scenario=None))
    assert isinstance(action, ConstructionZoneAction)
    assert action._settings.side == "opposite"


def test_a_zone_card_refusal_lists_the_canonical_sides() -> None:
    """The refusal names the words the select offers, not the alias: the
    message is what it was before ``offside`` was taken."""
    _document, errors = _zone_card(side="verge")
    assert (
        "actions[0].side: Closed from must be one of "
        "['kerb', 'left', 'opposite', 'right'], got 'verge'." in errors
    ), errors


def test_a_zone_card_closes_the_road_when_asked() -> None:
    for given, closes in ((None, False), (True, True)):
        document, errors = _zone_card(close_road=given)
        assert errors == []
        built = compile_document(document)
        action = instantiate_action(built.actions[0], BuildContext(scenario=None))
        assert isinstance(action, ConstructionZoneAction)
        assert action._close_road is closes


def test_a_zone_card_refuses_a_side_it_does_not_know() -> None:
    _document, errors = _zone_card(side="verge")
    assert any("side" in e for e in errors), errors


def test_a_zone_card_without_a_route_pose_keeps_its_lanelet() -> None:
    document, errors = _zone_card(route_pose=None, lanelet_id=rm.W_IN1)
    assert errors == []
    built = compile_document(document)
    action = instantiate_action(built.actions[0], BuildContext(scenario=None))
    assert isinstance(action, ConstructionZoneAction)
    assert action._route_pose is None and action._lanelet_id == rm.W_IN1


@pytest.mark.parametrize(
    ("params", "says"),
    [
        ({"route_pose": None}, "Lanelet is required"),
        ({"route_pose": "roadside ds=10 anchor=start"}, "one lane route vertex"),
        ({"route_pose": "lane ds=1\nlane ds=2"}, "one lane route vertex"),
        ({"route_pose": "lane ds=10 offset=1 anchor=start"}, "takes ds, d_lane"),
        ({"route_pose": "lane ds=10 anchor=junction:3:entry"}, "Route vertex 1"),
    ],
)
def test_what_a_zone_card_s_place_refuses(params: dict[str, Any], says: str) -> None:
    _document, errors = _zone_card(**params)
    assert any(says in e for e in errors), errors


def test_a_zone_card_s_route_pose_needs_a_route_search() -> None:
    raw = yaml.safe_load(_ZONE_DOCUMENT)
    del raw["route"]
    raw["assertions"]["pass"] = []
    errors = [
        i.message
        for i in validate_document(ScenarioDocument.model_validate(raw)).issues
        if i.severity == "error"
    ]
    assert any("has no route search" in m for m in errors), errors
