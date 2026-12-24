"""A road's reference line and elevation, read from its OpenDRIVE XML
(maps.opendrive_reader, #3876)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from lxml import etree

from autoware_carla_scenario.maps.opendrive_reader import (
    _MAX_SAMPLES,
    RESOLUTION,
    ROAD_LENGTH_LIMIT_M,
    _elevation_at,
    _plan_view_at,
    check_road,
    cubic_records,
    evaluate_cubics,
    sample_road,
)
from autoware_carla_scenario.maps.road_network import ReferenceLine, open_road_network

_FIXTURE = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku_carla.xodr"
_TWO_WAY_STREET = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "two_way_street"
    / "two_way_street.xodr"
)


def _road(geometries: str, elevations: str = "", road_id: str = "1") -> etree._Element:
    return etree.fromstring(
        f'<road id="{road_id}"><planView>{geometries}</planView>'
        f"<elevationProfile>{elevations}</elevationProfile></road>"
    )


def _geometry(
    shape: str,
    length: float,
    s: float = 0.0,
    x: float = 0.0,
    y: float = 0.0,
    hdg: float = 0.0,
) -> str:
    return (
        f'<geometry s="{s}" x="{x}" y="{y}" hdg="{hdg}" length="{length}">'
        f"{shape}</geometry>"
    )


def _steps(xy: np.ndarray) -> np.ndarray:
    return np.hypot(*np.diff(xy, axis=0).T)


def _spiral_reference(k0: float, k1: float, length: float, s: np.ndarray) -> np.ndarray:
    """An Euler spiral integrated by the trapezoidal rule on a fine grid."""
    fine = np.linspace(0.0, length, 200_001)
    heading = k0 * fine + 0.5 * (k1 - k0) / length * fine**2
    step = fine[1] - fine[0]
    xs = np.concatenate(
        [[0.0], np.cumsum(0.5 * step * (np.cos(heading[1:]) + np.cos(heading[:-1])))]
    )
    ys = np.concatenate(
        [[0.0], np.cumsum(0.5 * step * (np.sin(heading[1:]) + np.sin(heading[:-1])))]
    )
    return np.column_stack([np.interp(s, fine, xs), np.interp(s, fine, ys)])


class TestSampling:
    def test_a_road_is_sampled_every_resolution_or_less_end_to_end(self) -> None:
        xy, z = sample_road(_road(_geometry("<line/>", 10.05, x=1.0, y=2.0)))
        assert len(xy) == 102 and z.shape == (102,)
        assert xy[0].tolist() == pytest.approx([1.0, 2.0])
        assert xy[-1].tolist() == pytest.approx([11.05, 2.0])
        assert _steps(xy).max() <= RESOLUTION + 1e-12

    def test_a_very_short_road_has_two_samples(self) -> None:
        xy, _ = sample_road(_road(_geometry("<line/>", 0.01, hdg=math.pi / 2)))
        assert xy.ravel().tolist() == pytest.approx([0.0, 0.0, 0.0, 0.01])

    def test_a_road_of_zero_length_is_two_samples_at_one_point(self) -> None:
        xy, z = sample_road(
            _road(
                _geometry("<line/>", 0.0, x=3.0),
                '<elevation s="0" a="1" b="0" c="0" d="0"/>',
            )
        )
        assert xy.tolist() == [[3.0, 0.0], [3.0, 0.0]]
        assert z.tolist() == [1.0, 1.0]

    def test_geometries_are_read_by_where_they_start(self) -> None:
        road = _road(
            _geometry("<line/>", 5.0, s=5.0, x=5.0, hdg=math.pi / 2)
            + _geometry("<line/>", 5.0)
        )
        xy, _ = sample_road(road)
        assert len(xy) == 101
        assert xy[50].tolist() == pytest.approx([5.0, 0.0])
        assert xy[-1].tolist() == pytest.approx([5.0, 5.0])

    def test_s_is_held_to_the_plan_view(self) -> None:
        road = _road(_geometry("<line/>", 2.0))
        assert _plan_view_at(road, [-1.0, 3.0]).tolist() == [[0.0, 0.0], [2.0, 0.0]]

    def test_a_road_without_geometry_names_itself(self) -> None:
        with pytest.raises(ValueError, match="road '7' has no <planView>/<geometry>"):
            sample_road(_road("", road_id="7"))

    def test_an_unknown_shape_names_its_road(self) -> None:
        with pytest.raises(ValueError, match=r"road '1'.*<clothoid>"):
            sample_road(_road(_geometry("<clothoid/>", 1.0)))


class TestBounds:
    """Every number a road is sampled from is finite, and its plan view within
    ROAD_LENGTH_LIMIT_M, or the road is refused as it is read (#4093)."""

    @pytest.mark.parametrize("length", ["inf", "nan", "1e400", "1e8"])
    def test_a_length_not_finite_or_huge_is_refused(self, length: str) -> None:
        road = _road(
            f'<geometry s="0" x="0" y="0" hdg="0" length="{length}"><line/></geometry>'
        )
        with pytest.raises(ValueError, match=r"^OpenDRIVE road '1': <geometry> length"):
            check_road(road)
        with pytest.raises(ValueError, match=r"^OpenDRIVE road '1': <geometry> length"):
            sample_road(road)

    @pytest.mark.parametrize("name", ["s", "x", "y", "hdg"])
    @pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
    def test_a_start_not_finite_is_refused(self, name: str, value: str) -> None:
        attributes = {"s": "0", "x": "0", "y": "0", "hdg": "0", name: value}
        written = " ".join(f'{key}="{v}"' for key, v in attributes.items())
        road = _road(f'<geometry {written} length="1"><line/></geometry>')
        with pytest.raises(
            ValueError, match=rf"road '1': <geometry> {name}='{value}' is not a finite"
        ):
            check_road(road)

    def test_an_s_beyond_the_bound_is_refused(self) -> None:
        with pytest.raises(
            ValueError, match=r"road '1': <geometry> s='-2000000.0' is beyond"
        ):
            check_road(_road(_geometry("<line/>", 1.0, s=-2e6)))

    def test_a_length_at_the_bound_is_read(self) -> None:
        check_road(_road(_geometry("<line/>", ROAD_LENGTH_LIMIT_M)))
        check_road(_road(_geometry("<line/>", 1.0, s=-ROAD_LENGTH_LIMIT_M)))
        past = float(np.nextafter(ROAD_LENGTH_LIMIT_M, math.inf))
        with pytest.raises(ValueError, match="is beyond"):
            check_road(_road(_geometry("<line/>", past)))

    def test_a_plan_view_spanning_beyond_the_bound_is_refused(self) -> None:
        half = 0.6 * ROAD_LENGTH_LIMIT_M
        road = _road(
            _geometry("<line/>", half) + _geometry("<line/>", half, s=half, x=half)
        )
        with pytest.raises(
            ValueError, match=r"road '1': its <planView> spans 1.2e\+06"
        ):
            check_road(road)

    @pytest.mark.parametrize(
        "shape",
        [
            '<arc curvature="inf"/>',
            '<spiral curvStart="0" curvEnd="nan"/>',
            '<paramPoly3 bU="1" bV="inf"/>',
            '<poly3 a="0" b="0" c="nan" d="0"/>',
        ],
    )
    def test_a_shape_parameter_not_finite_is_refused(self, shape: str) -> None:
        with pytest.raises(ValueError, match=r"road '1': <\w+> \w+='\w+' is not a"):
            check_road(_road(_geometry(shape, 1.0)))

    @pytest.mark.parametrize(
        "elevation",
        ['<elevation s="0" a="nan"/>', '<elevation sOffset="inf" a="0"/>'],
    )
    def test_an_elevation_not_finite_is_refused(self, elevation: str) -> None:
        road = _road(_geometry("<line/>", 1.0), elevation)
        with pytest.raises(ValueError, match="road '1': an <elevation> record is not"):
            check_road(road)
        with pytest.raises(ValueError, match="road '1': an <elevation> record is not"):
            sample_road(road)

    def test_an_elevation_that_is_not_a_number_names_its_road(self) -> None:
        road = _road(_geometry("<line/>", 1.0), '<elevation s="0" a="high"/>')
        with pytest.raises(ValueError, match="road '1': <elevation> could not convert"):
            check_road(road)

    def test_a_road_without_geometry_is_left_to_sampling(self) -> None:
        check_road(_road("", road_id="7"))

    def test_the_sample_cap_takes_a_road_at_the_bound_whole(self) -> None:
        assert _MAX_SAMPLES == math.ceil(ROAD_LENGTH_LIMIT_M / RESOLUTION) + 1

    def test_no_more_samples_are_taken_than_of_a_road_at_the_bound(self) -> None:
        with pytest.raises(ValueError, match=r"road '1': 100000001 samples at 1e-07 m"):
            sample_road(_road(_geometry("<line/>", 10.0)), resolution=1e-7)

    @pytest.mark.parametrize("path", [_FIXTURE, _TWO_WAY_STREET], ids=lambda p: p.name)
    def test_every_road_of_the_fixture_maps_is_within_bounds(self, path: Path) -> None:
        roads = etree.parse(str(path)).getroot().findall("road")
        assert roads
        for road in roads:
            check_road(road)


class TestArc:
    @pytest.mark.parametrize("curvature", [0.1, -0.1])
    def test_it_lies_on_its_circle(self, curvature: float) -> None:
        road = _road(_geometry(f'<arc curvature="{curvature}"/>', 10.0, hdg=0.3))
        xy = _plan_view_at(road, np.linspace(0.0, 10.0, 11))
        radius = 1.0 / curvature
        centre = np.array([-math.sin(0.3), math.cos(0.3)]) * radius
        assert np.hypot(*(xy - centre).T) == pytest.approx(np.full(11, abs(radius)))
        end = centre + abs(radius) * np.array(
            [
                math.cos(0.3 + 10 * curvature - math.copysign(math.pi / 2, curvature)),
                math.sin(0.3 + 10 * curvature - math.copysign(math.pi / 2, curvature)),
            ]
        )
        assert xy[-1] == pytest.approx(end)

    def test_zero_curvature_is_a_line(self) -> None:
        xy = _plan_view_at(_road(_geometry('<arc curvature="0"/>', 4.0)), [4.0])
        assert xy.tolist() == [[4.0, 0.0]]


class TestSpiral:
    @pytest.mark.parametrize(
        ("k0", "k1"),
        [(0.0, 0.2), (0.2, 0.0), (0.0, -0.2), (-0.1, 0.15), (0.3, 0.05)],
        ids=["tightening-left", "easing-left", "right", "s-curve", "easing"],
    )
    def test_it_matches_a_fine_integration(self, k0: float, k1: float) -> None:
        length = 25.0
        road = _road(
            _geometry(
                f'<spiral curvStart="{k0}" curvEnd="{k1}"/>', length, x=1.0, y=2.0
            )
        )
        s = np.linspace(0.0, length, 251)
        xy = _plan_view_at(road, s)
        expected = _spiral_reference(k0, k1, length, s) + [1.0, 2.0]
        assert np.abs(xy - expected).max() < 1e-6

    def test_its_heading_turns_by_the_mean_curvature(self) -> None:
        k0, k1, length = 0.02, 0.1, 30.0
        road = _road(_geometry(f'<spiral curvStart="{k0}" curvEnd="{k1}"/>', length))
        a, b = _plan_view_at(road, [length - 1e-4, length])
        turned = math.atan2(b[1] - a[1], b[0] - a[0])
        assert turned == pytest.approx(0.5 * (k0 + k1) * length, abs=1e-5)

    def test_both_ways_trace_one_curve(self) -> None:
        """From k0 to k1 forwards is k1 to k0 driven backwards."""
        length = 20.0
        forward = _plan_view_at(
            _road(_geometry('<spiral curvStart="0.0" curvEnd="0.1"/>', length)),
            np.linspace(0.0, length, 21),
        )
        end = forward[-1]
        end_heading = 0.5 * 0.1 * length
        backward = _plan_view_at(
            _road(
                _geometry(
                    '<spiral curvStart="-0.1" curvEnd="0.0"/>',
                    length,
                    x=end[0],
                    y=end[1],
                    hdg=end_heading + math.pi,
                )
            ),
            np.linspace(0.0, length, 21),
        )
        assert np.abs(backward[::-1] - forward).max() < 1e-9

    def test_zero_curvature_is_a_line(self) -> None:
        road = _road(_geometry('<spiral curvStart="0" curvEnd="0"/>', 7.0, hdg=math.pi))
        assert _plan_view_at(road, [7.0]) == pytest.approx(np.array([[-7.0, 0.0]]))

    def test_constant_curvature_is_an_arc(self) -> None:
        spiral = _road(_geometry('<spiral curvStart="0.05" curvEnd="0.05"/>', 9.0))
        arc = _road(_geometry('<arc curvature="0.05"/>', 9.0))
        s = np.linspace(0.0, 9.0, 10)
        assert _plan_view_at(spiral, s) == pytest.approx(_plan_view_at(arc, s))

    def test_zero_length_is_its_start(self) -> None:
        road = _road(_geometry('<spiral curvStart="0" curvEnd="0.1"/>', 0.0, x=2.0))
        assert _plan_view_at(road, [0.0]).tolist() == [[2.0, 0.0]]


class TestParamPoly3:
    # A quarter of a circle of radius 10, as a cubic in p on [0, 1]
    # (normalized) and the same cubic in p on [0, length] (arcLength).
    _LENGTH = 10.0 * math.pi / 2
    _NORMALIZED = dict(aU=0, bU=15.7, cU=-1.2, dU=-4.5, aV=0, bV=0, cV=13.4, dV=-3.4)

    def _shape(self, p_range: str) -> str:
        coefficients = dict(self._NORMALIZED)
        if p_range == "arcLength":
            for name in ("bU", "bV"):
                coefficients[name] /= self._LENGTH
            for name in ("cU", "cV"):
                coefficients[name] /= self._LENGTH**2
            for name in ("dU", "dV"):
                coefficients[name] /= self._LENGTH**3
        attrs = " ".join(f'{k}="{v!r}"' for k, v in coefficients.items())
        return f'<paramPoly3 {attrs} pRange="{p_range}"/>'

    @pytest.mark.parametrize("p_range", ["normalized", "arcLength"])
    def test_it_ends_where_its_parameter_ends(self, p_range: str) -> None:
        c = self._NORMALIZED
        road = _road(
            _geometry(self._shape(p_range), self._LENGTH, x=1.0, hdg=math.pi / 2)
        )
        end = _plan_view_at(road, [self._LENGTH])[0]
        u_end = c["aU"] + c["bU"] + c["cU"] + c["dU"]
        v_end = c["aV"] + c["bV"] + c["cV"] + c["dV"]
        assert end.tolist() == pytest.approx([1.0 - v_end, u_end])

    def test_both_p_ranges_trace_one_curve(self) -> None:
        s = np.linspace(0.0, self._LENGTH, 50)
        normalized = _plan_view_at(
            _road(_geometry(self._shape("normalized"), self._LENGTH)), s
        )
        arc_length = _plan_view_at(
            _road(_geometry(self._shape("arcLength"), self._LENGTH)), s
        )
        assert np.abs(normalized - arc_length).max() < 1e-9

    def test_it_is_sampled_evenly_by_arc_length(self) -> None:
        xy, _ = sample_road(_road(_geometry(self._shape("normalized"), self._LENGTH)))
        steps = _steps(xy)
        assert steps.max() - steps.min() < 1e-4

    def test_p_range_defaults_to_normalized(self) -> None:
        shape = '<paramPoly3 aU="0" bU="2" cU="0" dU="0" aV="0" bV="0" cV="0" dV="0"/>'
        end = _plan_view_at(_road(_geometry(shape, 2.0)), [2.0])
        assert end[0].tolist() == pytest.approx([2.0, 0.0])


class TestPoly3:
    def test_it_follows_its_cubic_by_arc_length(self) -> None:
        a, b, c, d = 0.5, 0.1, 0.02, -0.001
        length = 12.0
        shape = f'<poly3 a="{a}" b="{b}" c="{c}" d="{d}"/>'
        xy, _ = sample_road(_road(_geometry(shape, length, hdg=0.2)))
        # Back into the geometry's frame.
        back = xy @ np.array(
            [[math.cos(0.2), -math.sin(0.2)], [math.sin(0.2), math.cos(0.2)]]
        )
        u, v = back.T
        assert v == pytest.approx(a + b * u + c * u**2 + d * u**3, abs=1e-9)
        assert u[0] == pytest.approx(0.0, abs=1e-12)
        assert _steps(xy).sum() == pytest.approx(length, abs=1e-4)


class TestElevation:
    def test_its_records_are_cubics_in_force_from_where_they_start(self) -> None:
        road = _road(
            _geometry("<line/>", 20.0),
            '<elevation s="10" a="3" b="0" c="0.01" d="0.001"/>'
            '<elevation s="0" a="1" b="0.2" c="0" d="0"/>',
        )
        z = _elevation_at(road, [0.0, 5.0, 10.0, 12.0])
        assert z.tolist() == pytest.approx([1.0, 2.0, 3.0, 3.0 + 0.04 + 0.008])

    def test_before_the_first_record_the_first_holds(self) -> None:
        road = _road(
            _geometry("<line/>", 5.0), '<elevation s="2" a="1" b="1" c="0" d="0"/>'
        )
        assert _elevation_at(road, [0.0]).tolist() == [-1.0]

    def test_an_s_offset_stands_in_for_s(self) -> None:
        road = _road(
            _geometry("<line/>", 5.0),
            '<elevation s="0" a="0" b="0" c="0" d="0"/>'
            '<elevation sOffset="2" a="4" b="0" c="0" d="0"/>',
        )
        assert _elevation_at(road, [1.0, 3.0]).tolist() == [0.0, 4.0]

    def test_no_profile_is_flat_at_zero(self) -> None:
        _, z = sample_road(_road(_geometry("<line/>", 1.0)))
        assert not z.any()

    def test_a_sample_has_the_elevation_at_its_s(self) -> None:
        road = _road(
            _geometry('<arc curvature="0.2"/>', 6.0),
            '<elevation s="0" a="0" b="0.5" c="0" d="0"/>',
        )
        xy, z = sample_road(road)
        line = ReferenceLine(xy, z)
        assert z == pytest.approx(0.5 * line.s, abs=1e-4)


#: Reference-line samples pyxodr 0.1.3 built from the fixture map before the
#: framework read it itself: a road's length, then ``(x, y, z)`` at five
#: evenly spaced samples.  Road 286 turns through 275 degrees in 16 m, road
#: 103 climbs 8 m, road 144 is the longest; all are ``paramPoly3``s.
_PYXODR_SAMPLES = {
    "286": (
        16.5623,
        (
            (-153.4930, 234.5122, -8.4980),
            (-157.2097, 235.4829, -7.2887),
            (-157.4169, 239.4880, -7.3012),
            (-155.3757, 243.1045, -7.5058),
            (-153.1195, 240.7565, -7.4384),
        ),
    ),
    "103": (
        253.6699,
        (
            (-285.0949, 51.6491, -5.5850),
            (-300.7055, 112.9136, -6.8655),
            (-332.3942, 167.7303, -9.3063),
            (-366.7069, 221.0634, -11.8586),
            (-400.6000, 274.6552, -13.7840),
        ),
    ),
    "144": (
        333.8470,
        (
            (560.7517, 329.1698, -10.0810),
            (479.4621, 334.7144, -10.3052),
            (396.1619, 329.9573, -10.1269),
            (313.2020, 320.2791, -9.9256),
            (230.5685, 308.8080, -9.9269),
        ),
    ),
}


@pytest.mark.parametrize("road_id", sorted(_PYXODR_SAMPLES))
def test_the_fixture_map_reads_as_pyxodr_built_it(road_id: str) -> None:
    """Within 5 mm of pyxodr's samples, in plan and in height."""
    length, samples = _PYXODR_SAMPLES[road_id]
    line = open_road_network(_FIXTURE).roads[road_id].reference_line
    assert line.length == pytest.approx(length, abs=0.005)
    for x, y, z in samples:
        s, _t, _heading = line.project(x, y)
        on_x, on_y, on_z, _ = line.position(s)
        assert math.hypot(on_x - x, on_y - y) < 0.005
        assert on_z == pytest.approx(z, abs=0.005)


def test_every_road_of_the_fixture_map_reads() -> None:
    roads = open_road_network(_FIXTURE).roads
    assert len(roads) == 801
    for road in roads.values():
        line = road.reference_line
        assert len(line.xy) >= 2 and np.isfinite(line.xy).all()
        assert np.isfinite(line.z).all()
        assert _steps(line.xy).max() <= RESOLUTION + 1e-6
        assert line.length == pytest.approx(float(road.xml.get("length")), abs=0.01)


class TestCubicRecords:
    def _records(self, xml: str, starts: tuple[str, ...], default=None) -> np.ndarray:
        return cubic_records(etree.fromstring(f"<r>{xml}</r>"), starts, default)

    def test_the_first_start_attribute_present_else_zero(self) -> None:
        records = self._records(
            '<e sOffset="2" a="1" b="0" c="0" d="0"/><e a="3" b="0" c="0" d="0"/>',
            ("s", "sOffset"),
        )
        assert records[:, 0].tolist() == [2.0, 0.0]

    def test_a_missing_coefficient_raises_unless_defaulted(self) -> None:
        with pytest.raises(KeyError):
            self._records('<e s="0" a="1" b="0" c="0"/>', ("s",))
        records = self._records('<e s="0" a="1"/>', ("s",), "0")
        assert records.tolist() == [[0.0, 1.0, 0.0, 0.0, 0.0]]

    def test_before_the_first_record_holds_it_or_is_zero(self) -> None:
        records = self._records('<e s="2" a="1" b="1" c="0" d="0"/>', ("s",))
        assert evaluate_cubics(records, [0.0], hold_first=True).tolist() == [-1.0]
        assert evaluate_cubics(records, [0.0], hold_first=False).tolist() == [0.0]

    def test_no_records_is_zero(self) -> None:
        records = self._records("", ("s",))
        assert evaluate_cubics(records, [1.0, 2.0], hold_first=True).tolist() == [0, 0]

    def test_records_out_of_order_are_read_as_written(self) -> None:
        """The last record before the first that starts past s, as a reader
        walking the document stops."""
        records = self._records(
            '<e s="0" a="1" b="0" c="0" d="0"/>'
            '<e s="5" a="2" b="0" c="0" d="0"/>'
            '<e s="3" a="3" b="0" c="0" d="0"/>',
            ("s",),
        )
        values = evaluate_cubics(records, [1.0, 4.0, 6.0], hold_first=True)
        assert values.tolist() == [1.0, 1.0, 3.0]
