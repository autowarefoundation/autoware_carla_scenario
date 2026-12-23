"""The raised and grooved parts of a road's surface as an area: OpenCRG grids
read off the OpenDRIVE map (maps.opencrg), and EntityAreaDistanceCondition
measuring to them."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import AreaGround, EntityAreaDistanceCondition, MapArea
from autoware_carla_scenario.conditions import map_area_from_fields
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import OpenDrivePose
from autoware_carla_scenario.coordinate.transform import to_carla_world
from autoware_carla_scenario.maps.opencrg import (
    CrgGrid,
    _components,
    _outline,
    crg_references,
    read_crg,
    relief_regions,
)

_DATA = Path(__file__).resolve().parents[3] / "data"

#: A road of the fixture map, 83.7 m long.
_ROAD = "83"


def _crg_text(
    s_start: float,
    s_end: float,
    v_right: float,
    v_left: float,
    value: Callable[[float, float], float],
    step: float = 0.05,
    data_format: str = "LRFI",
) -> str:
    """An OpenCRG ASCII file as roadgen writes it: a value per grid point,
    ten characters wide, eight to a record."""
    rows = round((s_end - s_start) / step) + 1
    columns = round((v_left - v_right) / step) + 1
    lines = [
        "$CT",
        "test surface",
        "$",
        "$ROAD_CRG",
        f"REFERENCE_LINE_START_U   = {s_start:.6f}",
        f"REFERENCE_LINE_END_U     = {s_end:.6f}",
        f"REFERENCE_LINE_INCREMENT = {step:.6f}",
        f"LONG_SECTION_V_RIGHT     = {v_right:.6f}",
        f"LONG_SECTION_V_LEFT      = {v_left:.6f}",
        f"LONG_SECTION_V_INCREMENT = {step:.6f}",
        "$",
        "$KD_Definition",
        f"#:{data_format}",
        f"U:reference line u,m,{s_start:.6f},{step:.6f}",
        *[f"D:long section {k + 1},m" for k in range(columns)],
        "$",
        "$$$$$$$$10$$$$$$$$20$$$$$$$$30$$$$$$$$40$$$$$$$$50$$$$$$$$60$$$$$$$$70$$$$$$$$80",
    ]
    for row in range(rows):
        u = s_start + row * step
        record = ""
        for column in range(columns):
            record += f"{value(u, v_right + column * step):10.5f}"
            if (column + 1) % 8 == 0 or column + 1 == columns:
                lines.append(record)
                record = ""
    return "\n".join(lines) + "\n"


def _hump_and_groove(u: float, v: float) -> float:
    """A 6 cm hump across s 20..24, t -1..1, and a 3 cm groove at s 40..42,
    t 1..2."""
    if 20.0 <= u <= 24.0 and -1.0 <= v <= 1.0:
        return 0.06
    if 40.0 <= u <= 42.0 and 1.0 <= v <= 2.0:
        return -0.03
    return 0.0


def _xodr(folder: Path, crg: str, **attributes: str) -> Path:
    """A minimal OpenDRIVE file whose road refers to *crg*."""
    attrs = {
        "file": crg,
        "sStart": "15",
        "sEnd": "45",
        "orientation": "same",
        "mode": "attached",
        "purpose": "elevation",
        **attributes,
    }
    text = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    path = folder / "map.xodr"
    path.write_text(
        f'<OpenDRIVE><road id="{_ROAD}" length="83.7"><surface><CRG {text}/>'
        "</surface></road></OpenDRIVE>"
    )
    return path


@pytest.fixture
def surface(tmp_path: Path) -> Path:
    (tmp_path / "road.crg").write_text(
        _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
    )
    return _xodr(tmp_path, "road.crg")


def _bounds(outline: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    s = [p[0] for p in outline]
    t = [p[1] for p in outline]
    return (min(s), max(s), min(t), max(t))


class TestReading:
    def test_the_grid_is_read_as_written(self, tmp_path: Path) -> None:
        path = tmp_path / "g.crg"
        path.write_text(_crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove))
        grid = read_crg(path)
        assert len(grid.u) == 601 and len(grid.v) == 91
        assert grid.u[0] == pytest.approx(15.0)
        assert grid.v[0] == pytest.approx(-2.0)
        assert grid.values[round(22.0 / 0.05) - 300][40] == pytest.approx(0.06)

    def test_a_header_line_may_end_in_a_comment(self, tmp_path: Path) -> None:
        """``!`` starts a comment on a block line and the format line (#2541)."""
        plain = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        commented: list[str] = []
        for line in plain.splitlines():
            if line.startswith("#:") or (
                line.startswith("$") and not line.startswith("$$$$")
            ):
                line = f"{line}      ! a comment"
            commented.append(line)
        path = tmp_path / "g.crg"
        path.write_text("\n".join(commented) + "\n")
        expected = tmp_path / "plain.crg"
        expected.write_text(plain)
        grid = read_crg(path)
        assert grid == read_crg(expected)
        assert len(grid.u) == 601 and len(grid.v) == 91

    def test_a_raised_part_and_a_grooved_part_are_two_regions(
        self, surface: Path
    ) -> None:
        raised, problems = relief_regions(surface, grooved=False)
        assert problems == []
        (hump,) = raised
        assert hump.road_id == _ROAD and hump.kind == "raised"
        assert hump.extreme_m == pytest.approx(0.06)
        s0, s1, t0, t1 = _bounds(hump.outline)
        assert (s0, s1) == (pytest.approx(19.975), pytest.approx(24.025))
        assert (t0, t1) == (pytest.approx(-1.025), pytest.approx(1.025))
        (groove,) = relief_regions(surface, raised=False)[0]
        assert groove.kind == "grooved" and groove.extreme_m == pytest.approx(-0.03)
        assert len(relief_regions(surface)[0]) == 2

    def test_a_block_region_is_outlined_by_its_four_corners(
        self, surface: Path
    ) -> None:
        """Not a bounding box that hides cut corners: the outline itself."""
        hump, _groove = relief_regions(surface)[0]
        assert hump.outline == [
            (pytest.approx(19.975), pytest.approx(-1.025)),
            (pytest.approx(24.025), pytest.approx(-1.025)),
            (pytest.approx(24.025), pytest.approx(1.025)),
            (pytest.approx(19.975), pytest.approx(1.025)),
        ]

    def test_a_region_whose_edge_steps_is_outlined_around_every_cell(self) -> None:
        """Row ``r`` raised from the first column to column ``r``: the
        outline steps with it, never crossing itself."""
        axis = [0.0, 1.0, 2.0, 3.0]
        values = [[0.05 if c <= r else 0.0 for c in range(4)] for r in range(4)]
        grid = CrgGrid(u=axis, v=axis, values=values)
        (component,) = _components(grid, 1.0, 0.01)
        outline = [(u, v) for u, v, _ in _outline(grid, component)]
        assert outline == [
            (0.0, 0.0),
            (3.0, 0.0),
            (3.0, 3.0),
            (2.5, 3.0),
            (2.5, 2.5),
            (1.5, 2.5),
            (1.5, 1.5),
            (0.5, 1.5),
            (0.5, 0.5),
            (0.0, 0.5),
        ]

    def test_every_point_of_an_outline_has_the_grid_s_value_there(
        self, surface: Path
    ) -> None:
        """What lifts the region off the road's own height (#2314)."""
        hump, groove = relief_regions(surface)[0]
        assert len(hump.relief) == len(hump.outline)
        assert hump.relief == pytest.approx([0.06] * len(hump.outline))
        assert groove.relief == pytest.approx([-0.03] * len(groove.outline))

    def test_what_stands_off_less_than_the_threshold_does_not_count(
        self, surface: Path
    ) -> None:
        assert [r.kind for r in relief_regions(surface, threshold_m=0.05)[0]] == [
            "raised"
        ]
        assert relief_regions(surface, threshold_m=0.1)[0] == []

    def test_an_opposite_grid_runs_back_from_the_end_mirrored(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        xodr = _xodr(tmp_path, "road.crg", orientation="opposite")
        (hump,) = relief_regions(xodr, grooved=False)[0]
        s0, s1, t0, t1 = _bounds(hump.outline)
        # u 20..24 from the grid's start is s 45 - (5..9) on the road.
        assert (s0, s1) == (pytest.approx(35.975), pytest.approx(40.025))
        assert (t0, t1) == (pytest.approx(-1.025), pytest.approx(1.025))

    def test_a_grid_applies_only_between_its_s_start_and_s_end(
        self, tmp_path: Path
    ) -> None:
        """ASAM OpenDRIVE applies the CRG data only from sStart to sEnd: a hump
        past sEnd is not there, and one across it is clipped at it."""
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        # The hump is at s 20..24: wholly past an sEnd of 18.
        outside = _xodr(tmp_path, "road.crg", sEnd="18")
        assert relief_regions(outside) == ([], [])
        # An sEnd of 22 cuts it in half.
        across = _xodr(tmp_path, "road.crg", sEnd="22")
        (hump,) = relief_regions(across)[0]
        s0, s1, t0, t1 = _bounds(hump.outline)
        assert (s0, s1) == (pytest.approx(19.975), pytest.approx(22.0))
        assert (t0, t1) == (pytest.approx(-1.025), pytest.approx(1.025))
        # The groove at s 40..42 is past the end of a 41 m road, whose length
        # stands for an sEnd not given.
        text = across.read_text().replace(' sEnd="22"', "")
        across.write_text(text.replace('length="83.7"', 'length="41"'))
        hump, groove = relief_regions(across)[0]
        assert _bounds(hump.outline)[:2] == (
            pytest.approx(19.975),
            pytest.approx(24.025),
        )
        assert _bounds(groove.outline)[:2] == (
            pytest.approx(39.975),
            pytest.approx(41.0),
        )

    def test_a_grid_s_values_are_scaled_by_its_z_scale(self, tmp_path: Path) -> None:
        """zScale scales the surface: at 0.1 the 6 cm hump is 6 mm and the
        3 cm groove 3 mm, below the 1 cm threshold; at 2 they are doubled."""
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        tenth = _xodr(tmp_path, "road.crg", zScale="0.1")
        assert relief_regions(tenth) == ([], [])
        (hump,) = relief_regions(tenth, grooved=False, threshold_m=0.005)[0]
        assert hump.extreme_m == pytest.approx(0.006)
        assert hump.relief == pytest.approx([0.006] * len(hump.outline))

        doubled = _xodr(tmp_path, "road.crg", zScale="2.0")
        hump, groove = relief_regions(doubled)[0]
        assert hump.extreme_m == pytest.approx(0.12)
        assert hump.relief == pytest.approx([0.12] * len(hump.outline))
        assert hump.describe() == f"raised 0.120 m on road {_ROAD}"
        assert groove.extreme_m == pytest.approx(-0.06)
        assert groove.relief == pytest.approx([-0.06] * len(groove.outline))
        # A 5 cm threshold now finds the groove too.
        assert len(relief_regions(doubled, threshold_m=0.05)[0]) == 2

    def test_a_region_crossed_twice_is_outlined_across_its_gap(
        self, tmp_path: Path
    ) -> None:
        def u_shape(u: float, v: float) -> float:
            sides = 20.0 <= u <= 24.0 and (-1.0 <= v <= -0.5 or 0.5 <= v <= 1.0)
            bottom = 20.0 <= u <= 20.5 and -1.0 <= v <= 1.0
            return 0.05 if sides or bottom else 0.0

        (tmp_path / "road.crg").write_text(_crg_text(15.0, 45.0, -2.0, 2.5, u_shape))
        (region,) = relief_regions(_xodr(tmp_path, "road.crg"))[0]
        _s0, _s1, t0, t1 = _bounds(region.outline)
        assert (t0, t1) == (pytest.approx(-1.025), pytest.approx(1.025))

    def test_a_friction_grid_says_nothing_about_height(self, tmp_path: Path) -> None:
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        xodr = _xodr(tmp_path, "road.crg", purpose="friction")
        assert relief_regions(xodr) == ([], [])

    @pytest.mark.parametrize(
        ("attributes", "said"),
        [
            ({"mode": "genuine"}, "genuine mode"),
            ({"file": "missing.crg"}, "missing.crg"),
            # Not a crash out of setup() (#2598).
            ({"sEnd": "10m"}, 'road.crg: sEnd="10m" is not a number'),
            ({"sStart": "x"}, 'sStart="x" is not a number'),
            ({"sOffset": "1,5"}, 'sOffset="1,5" is not a number'),
            ({"tOffset": "-"}, 'tOffset="-" is not a number'),
        ],
    )
    def test_what_cannot_be_read_is_said_and_passed_over(
        self, tmp_path: Path, attributes: dict[str, str], said: str
    ) -> None:
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        regions, problems = relief_regions(_xodr(tmp_path, "road.crg", **attributes))
        assert regions == []
        assert len(problems) == 1 and said in problems[0]

    def test_a_malformed_crg_is_passed_over_and_the_others_still_read(
        self, tmp_path: Path
    ) -> None:
        """Only the <CRG> with the bad attribute is skipped (#2598)."""
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        xodr = _xodr(tmp_path, "road.crg")
        text = xodr.read_text()
        xodr.write_text(
            text.replace("</surface>", '<CRG file="road.crg" sEnd="10m"/></surface>')
        )
        regions, problems = relief_regions(xodr)
        assert {region.kind for region in regions} == {"raised", "grooved"}
        assert problems == [f'road {_ROAD}: road.crg: sEnd="10m" is not a number']
        with pytest.raises(ValueError, match='sEnd="10m" is not a number'):
            crg_references(xodr)

    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400"])
    @pytest.mark.parametrize(
        "key", ["sStart", "sEnd", "sOffset", "tOffset", "zScale", "length"]
    )
    def test_an_attribute_that_is_not_finite_is_said_and_passed_over(
        self, tmp_path: Path, key: str, value: str
    ) -> None:
        """Not every region silently gone, nor ``raised inf m`` (#4096)."""
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        if key == "length":
            xodr = _xodr(tmp_path, "road.crg")
            xodr.write_text(
                xodr.read_text().replace('length="83.7"', f'length="{value}"')
            )
        else:
            xodr = _xodr(tmp_path, "road.crg", **{key: value})
        said = f'road {_ROAD}: road.crg: {key}="{value}" is not a finite number'
        assert relief_regions(xodr) == ([], [said])
        with pytest.raises(ValueError, match=re.escape(said[len("road 83: ") :])):
            crg_references(xodr)

    def test_a_road_with_no_length_and_a_crg_with_no_end_is_read(
        self, tmp_path: Path
    ) -> None:
        """A missing ``length`` is still infinite, not refused (#4096)."""
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        xodr = _xodr(tmp_path, "road.crg")
        xodr.write_text(
            xodr.read_text().replace(' length="83.7"', "").replace(' sEnd="45"', "")
        )
        (reference,) = crg_references(xodr)
        assert reference.road_length == math.inf and reference.s_end == math.inf
        regions, problems = relief_regions(xodr)
        assert problems == []
        assert sorted(region.describe() for region in regions) == [
            f"grooved 0.030 m on road {_ROAD}",
            f"raised 0.060 m on road {_ROAD}",
        ]

    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400"])
    @pytest.mark.parametrize(
        "key",
        [
            "REFERENCE_LINE_START_U",
            "REFERENCE_LINE_INCREMENT",
            "LONG_SECTION_V_RIGHT",
            "LONG_SECTION_V_INCREMENT",
        ],
    )
    def test_a_header_value_that_is_not_finite_is_said_and_passed_over(
        self, tmp_path: Path, key: str, value: str
    ) -> None:
        text = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        text, count = re.subn(rf"^{key} *=.*$", f"{key} = {value}", text, flags=re.M)
        assert count == 1
        if key.startswith("REFERENCE_LINE"):
            # Read only where no U: channel gives the cross sections.
            text = re.sub(r"^U:.*\n", "", text, flags=re.M)
        (tmp_path / "road.crg").write_text(text)
        said = f'road {_ROAD}: road.crg: {key}="{value}" is not a finite number'
        assert relief_regions(_xodr(tmp_path, "road.crg")) == ([], [said])
        with pytest.raises(ValueError, match=re.escape(said[len("road 83: ") :])):
            read_crg(tmp_path / "road.crg")

    @pytest.mark.parametrize("value", ["nan", "inf", "1e400"])
    @pytest.mark.parametrize(
        "key", ["REFERENCE_LINE_START_U", "REFERENCE_LINE_INCREMENT"]
    )
    def test_a_header_value_the_u_channel_overrides_need_not_be_finite(
        self, tmp_path: Path, key: str, value: str
    ) -> None:
        """The U: channel gives the cross sections, so the header's are not
        read, as before #4096."""
        text = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        (tmp_path / "good.crg").write_text(text)
        text, count = re.subn(rf"^{key} *=.*$", f"{key} = {value}", text, flags=re.M)
        assert count == 1
        (tmp_path / "road.crg").write_text(text)
        good = read_crg(tmp_path / "good.crg")
        assert read_crg(tmp_path / "road.crg") == good
        regions, problems = relief_regions(_xodr(tmp_path, "road.crg"))
        assert problems == []
        assert sorted(region.describe() for region in regions) == [
            f"grooved 0.030 m on road {_ROAD}",
            f"raised 0.060 m on road {_ROAD}",
        ]

    def test_header_text_the_u_channel_overrides_is_still_refused(
        self, tmp_path: Path
    ) -> None:
        text = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        text = re.sub(
            r"^REFERENCE_LINE_START_U *=.*$",
            "REFERENCE_LINE_START_U = x",
            text,
            flags=re.M,
        )
        (tmp_path / "road.crg").write_text(text)
        regions, (problem,) = relief_regions(_xodr(tmp_path, "road.crg"))
        assert regions == []
        assert 'REFERENCE_LINE_START_U="x" is not a number' in problem

    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400", "x"])
    @pytest.mark.parametrize("field", ["start", "increment"])
    def test_a_u_channel_value_that_is_not_finite_is_said_and_passed_over(
        self, tmp_path: Path, field: str, value: str
    ) -> None:
        text = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        line = "U:reference line u,m,15.000000,0.050000"
        assert line in text
        start, step = ("15.000000", "0.050000")
        if field == "start":
            start = value
        else:
            step = value
        text = text.replace(line, f"U:reference line u,m,{start},{step}")
        (tmp_path / "road.crg").write_text(text)
        kind = "a finite number" if value != "x" else "a number"
        said = (
            f"road {_ROAD}: road.crg: the U: channel's {field}"
            f'="{value}" is not {kind}'
        )
        assert relief_regions(_xodr(tmp_path, "road.crg")) == ([], [said])

    @pytest.mark.parametrize("cell", ["       NaN", "       nan", "       inf"])
    def test_a_grid_value_that_is_not_finite_is_no_data(
        self, tmp_path: Path, cell: str
    ) -> None:
        """OpenCRG marks a point with no data as NaN: the design there, not a
        refused grid (#4096 leaves the data alone)."""
        text = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        # The first value of the data: a point of design (0) off the hump.
        lines = text.split("\n")
        first = lines.index(next(ln for ln in lines if ln.startswith("$$$$"))) + 1
        assert lines[first][:10] == "   0.00000"
        lines[first] = cell + lines[first][10:]
        (tmp_path / "road.crg").write_text("\n".join(lines))
        grid = read_crg(tmp_path / "road.crg")
        assert grid.values[0][0] == 0.0
        regions, problems = relief_regions(_xodr(tmp_path, "road.crg"))
        assert problems == []
        assert sorted(region.describe() for region in regions) == [
            f"grooved 0.030 m on road {_ROAD}",
            f"raised 0.060 m on road {_ROAD}",
        ]

    def test_heights_that_overflow_are_said_and_passed_over(
        self, tmp_path: Path
    ) -> None:
        """A finite ``zScale`` whose heights are not (#4096)."""
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, lambda u, v: 9999.0 * (u > 30.0))
        )
        xodr = _xodr(tmp_path, "road.crg", zScale="1e305")
        assert relief_regions(xodr) == (
            [],
            [
                f"road {_ROAD}: road.crg: its regions are not finite (the "
                "zScale, sStart, sOffset or tOffset, or the grid's u or v "
                "values, are too large)"
            ],
        )

    def test_a_huge_but_finite_z_scale_is_read(self, tmp_path: Path) -> None:
        (tmp_path / "road.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        regions, problems = relief_regions(
            _xodr(tmp_path, "road.crg", zScale="1e300"), grooved=False
        )
        assert problems == []
        assert [region.extreme_m for region in regions] == [pytest.approx(6e298)]

    def test_an_extent_that_overflows_is_said_and_passed_over(
        self, tmp_path: Path
    ) -> None:
        text = _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        text = text.replace(
            "U:reference line u,m,15.000000,0.050000",
            "U:reference line u,m,15.000000,1e308",
        )
        (tmp_path / "road.crg").write_text(text)
        assert relief_regions(_xodr(tmp_path, "road.crg")) == (
            [],
            [f"road {_ROAD}: road.crg: the grid's extent is too large to be finite"],
        )

    def test_a_binary_grid_is_said(self, tmp_path: Path) -> None:
        text = _crg_text(15.0, 16.0, -1.0, 1.0, _hump_and_groove)
        (tmp_path / "road.crg").write_text(text.replace("#:LRFI", "#:KRBI"))
        _regions, (problem,) = relief_regions(_xodr(tmp_path, "road.crg"))
        assert "'KRBI' is not an OpenCRG ASCII format" in problem


class TestMapArea:
    def test_a_surface_ground_takes_a_threshold(self) -> None:
        area = map_area_from_fields("SURFACE_RAISED", relief_m=0.02)
        assert area == MapArea(AreaGround.SURFACE_RAISED, relief_m=0.02)
        assert area.describe() == "raised road surface (0.02 m and more)"

    @pytest.mark.parametrize(
        ("area", "said"),
        [
            (MapArea(AreaGround.SURFACE_RELIEF, lanelet_ids=(12,)), "pick no lanelets"),
            (
                MapArea(AreaGround.SURFACE_GROOVED, attributes=(("a", "b"),)),
                "no tags",
            ),
            (MapArea(AreaGround.SURFACE_RAISED, relief_m=0.0), "must be positive"),
        ],
    )
    def test_what_no_map_could_hold_is_refused(self, area: MapArea, said: str) -> None:
        with pytest.raises(ValueError, match=said):
            area.validate()


# ---------------------------------------------------------------------------
# On the fixture map, with a surface written onto one of its roads
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def surfaced_map(tmp_path_factory: pytest.TempPathFactory) -> Iterator[MapManager]:
    """The fixture map, its road 83 given a CRG grid with a hump and a groove."""
    folder = tmp_path_factory.mktemp("surfaced")
    (folder / "road_83.crg").write_text(
        _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
    )
    text = (_DATA / "nishishinjuku_carla.xodr").read_text()
    start = re.search(r'<road [^>]*id="83"[^>]*>', text)
    assert start is not None
    end = text.index("</road>", start.end())
    surface = (
        '<surface><CRG file="road_83.crg" sStart="15" sEnd="45" '
        'orientation="same" mode="attached" purpose="elevation"/></surface>'
    )
    (folder / "map.xodr").write_text(text[:end] + surface + text[end:])
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(folder / "map.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


@pytest.fixture
def run_map(surfaced_map: MapManager) -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager._instance = surfaced_map
    yield surfaced_map
    MapManager._instance = saved


def _ego_on_road(s: float, lift: float = 0.0) -> MagicMock:
    """A 4 m by 2 m vehicle on road 83's reference line at *s*, along it, or
    *lift* m above it -- on a road over it."""
    pose = to_carla_world(OpenDrivePose(_ROAD, 0, s, 0.0))
    actor = MagicMock()
    actor.attributes = {"role_name": "Ego"}
    transform = carla.Transform(
        carla.Location(pose.x, pose.y, pose.z + lift), carla.Rotation(yaw=pose.yaw)
    )
    actor.get_transform.return_value = transform
    actor.get_location.return_value = transform.location
    actor.bounding_box = carla.BoundingBox(
        carla.Location(0.0, 0.0, 0.0), carla.Vector3D(2.0, 1.0, 0.8)
    )
    return actor


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    return world


class TestOnTheMap:
    def test_it_measures_to_the_hump_along_the_road(self, run_map: MapManager) -> None:
        condition = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.SURFACE_RAISED),
            value=1000.0,
            label="near the hump",
        )
        assert condition.problem == ""
        result = condition.check(_world(_ego_on_road(10.0)), 1.0)
        assert result is not None
        # The body's front is at s 12, the hump's cells begin at s 19.975; the
        # road bends a little, so the plan distance is within a few cm of it.
        assert condition.closest_m == pytest.approx(7.975, abs=0.1)
        details = condition.get_details()
        assert details["closest"] == "raised 0.060 m on road 83"
        assert "closest_surface" not in details
        assert details["area"] == "raised road surface (0.01 m and more)"

    def test_over_the_hump_is_zero_and_the_groove_is_another_ground(
        self, run_map: MapManager
    ) -> None:
        raised = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.SURFACE_RAISED),
            value=0.1,
            label="on the hump",
        )
        grooved = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.SURFACE_GROOVED),
            value=0.1,
            label="in the groove",
        )
        world = _world(_ego_on_road(22.0))
        assert raised.check(world, 1.0) is not None
        assert raised.closest_m == 0.0
        assert grooved.check(world, 1.0) is None
        assert grooved.closest_m is not None and grooved.closest_m > 15.0
        assert math.isfinite(grooved.closest_m)

    def test_a_hump_on_the_road_below_is_not_under_the_ego_on_the_bridge(
        self, run_map: MapManager
    ) -> None:
        """6 m over the hump, its box 0.8 m below its origin: the hump, 6 cm
        up on road 83, is some 5.1 m below the box (#2314)."""
        over = _world(_ego_on_road(22.0, lift=6.0))
        found: dict[str, Optional[float]] = {}
        for levels in ("measure", "ignore", "plan"):
            condition = EntityAreaDistanceCondition(
                entity_name="Ego",
                area=MapArea(AreaGround.SURFACE_RAISED),
                value=0.1,
                label="on the hump",
                levels=levels,
            )
            fired = condition.check(over, 1.0) is not None
            assert fired == (levels == "plan")
            found[levels] = condition.closest_m
        assert found["measure"] == pytest.approx(6.0 - 0.8 - 0.06, abs=0.1)
        assert found["ignore"] is None
        assert found["plan"] == 0.0

    def test_a_malformed_crg_attribute_is_said_and_never_holds(
        self, tmp_path: Path
    ) -> None:
        """Said as the condition's problem, not raised out of setup() (#2598)."""
        (tmp_path / "road_83.crg").write_text(
            _crg_text(15.0, 45.0, -2.0, 2.5, _hump_and_groove)
        )
        text = (_DATA / "nishishinjuku_carla.xodr").read_text()
        start = re.search(r'<road [^>]*id="83"[^>]*>', text)
        assert start is not None
        end = text.index("</road>", start.end())
        surface = (
            '<surface><CRG file="road_83.crg" sStart="15" sEnd="10m" '
            'orientation="same" mode="attached" purpose="elevation"/></surface>'
        )
        (tmp_path / "map.xodr").write_text(text[:end] + surface + text[end:])
        saved = MapManager._instance
        MapManager.reset()
        manager = MapManager.get_instance()
        manager.initialize(tmp_path / "map.xodr", _DATA / "nishishinjuku.osm")
        try:
            condition = EntityAreaDistanceCondition(
                entity_name="Ego",
                area=MapArea(AreaGround.SURFACE_RAISED),
                value=1.0,
                label="hump",
            )
            assert condition.problem == (
                "no raised road surface (0.01 m and more) on the map "
                '(road 83: road_83.crg: sEnd="10m" is not a number)'
            )
        finally:
            MapManager._instance = saved

    def test_a_map_with_no_surface_is_said_and_never_holds(self) -> None:
        saved = MapManager._instance
        MapManager.reset()
        manager = MapManager.get_instance()
        manager.initialize(
            _DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm"
        )
        try:
            condition = EntityAreaDistanceCondition(
                entity_name="Ego",
                area=MapArea(AreaGround.SURFACE_RELIEF),
                value=1.0,
                label="relief",
            )
            assert condition.problem == (
                "no raised or grooved road surface (0.01 m and more) on the map"
            )
        finally:
            MapManager._instance = saved


def test_a_grid_with_a_non_finite_outline_is_passed_over(
    run_map: MapManager, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A point the transform refuses (#2835) passes the grid over, as a grid
    on a road not on the map is, rather than raising out of setup()."""
    from types import SimpleNamespace

    from autoware_carla_scenario.conditions.composition import entity_area_distance

    broken = SimpleNamespace(
        road_id=_ROAD,
        outline=[(20.0, 0.0), (math.nan, 1.0)],
        relief=[0.06, 0.06],
        describe=lambda: "raised 0.060 m on road 80",
    )
    monkeypatch.setattr(
        entity_area_distance, "surface_regions", lambda path, area: ([broken], [])
    )
    with caplog.at_level("WARNING"):
        condition = EntityAreaDistanceCondition(
            entity_name="Ego",
            area=MapArea(AreaGround.SURFACE_RAISED),
            value=1.0,
            label="near the hump",
        )
    assert "an OpenCRG grid on road 83 is passed over" in caplog.text
    assert "a coordinate has to be finite" in caplog.text
    assert condition.problem.startswith("no ")
