"""Integration tests for coordinate transformation using real nishishinjuku map data.

Tests use real .xodr and .osm files from the test data directory.
No CARLA connection is required.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from autoware_carla_scenario.coordinate import (
    CarlaWorldPose,
    Lanelet2Pose,
    MapManager,
    OpenDrivePose,
    to_carla_world,
    to_lanelet2,
    to_map_frame,
    to_opendrive,
)
from autoware_carla_scenario.coordinate.transform import (
    lanelet_length,
    on_lanelet,
    project_onto_lanelet,
)
from autoware_carla_scenario.coordinate.map_manager import _parse_geo_reference
from autoware_carla_scenario.coordinate.projection import (
    LOCAL_XY,
    PROJECTOR_BY_AUTOWARE_TYPE,
    load_lanelet2,
    map_origin,
)
from autoware_carla_scenario.coordinate.projection import (
    read_map_origin as _read_map_origin,
)
from autoware_carla_scenario.coordinate.projection import (
    read_projector_type as _read_projector_type,
)
from autoware_carla_scenario.coordinate import transform
from autoware_carla_scenario.coordinate.transform import (
    _carla_to_lanelet2,
    _carla_to_opendrive,
    _lanelet2_to_carla,
    _opendrive_to_carla,
    _project_to_centerline,
)

# Generous bound on the nishishinjuku map's half-extent, in metres. Used to
# assert that a coordinate is XODR-relative rather than MGRS-absolute (MGRS
# easting/northing around Tokyo are ~81 km / ~33 km).
_MAP_EXTENT_M = 5_000.0

_CONVERTER_TEST_DATA = Path(__file__).resolve().parents[3] / "data"
XODR_PATH = _CONVERTER_TEST_DATA / "nishishinjuku_carla.xodr"
OSM_PATH = _CONVERTER_TEST_DATA / "nishishinjuku.osm"
TWO_WAY = Path(__file__).resolve().parents[1] / "data" / "two_way_street"


# ---------------------------------------------------------------------------
# Module-level fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def map_manager():
    """Load nishishinjuku map once for the entire test module."""
    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(XODR_PATH, OSM_PATH)
    yield mm
    # Release lanelet2/pyxodr objects explicitly during teardown so they are
    # destroyed while the C++ runtime is still in a valid state, not during
    # Python interpreter shutdown (which can trigger std::terminate).
    mm._lanelet_map = None
    mm._road_network = None
    mm._geo_origin = None
    mm._mgrs_offset = None
    MapManager.reset()


# ---------------------------------------------------------------------------
# TestParseGeoReference – pure string parsing, no map files needed
# ---------------------------------------------------------------------------


class TestParseGeoReference:
    _PROJ = "+proj=tmerc +lat_0=35.123 +lon_0=139.456 +k=1 +x_0=0 +y_0=0"
    _XODR = (
        "<OpenDRIVE><header>"
        f"<geoReference><![CDATA[{_PROJ}]]></geoReference>"
        "</header></OpenDRIVE>"
    )

    def test_lat_lon_parsed_correctly(self):
        lat, lon, alt = _parse_geo_reference(self._XODR)
        assert lat == pytest.approx(35.123)
        assert lon == pytest.approx(139.456)
        assert alt == pytest.approx(0.0)

    def test_missing_lat_raises(self):
        bad = "<geoReference><![CDATA[+proj=tmerc +lon_0=139.0]]></geoReference>"
        with pytest.raises(ValueError, match="lat_0"):
            _parse_geo_reference(bad)

    def test_missing_geo_reference_raises(self):
        with pytest.raises(ValueError, match="geoReference"):
            _parse_geo_reference("<OpenDRIVE></OpenDRIVE>")

    def test_without_cdata_wrapper(self):
        xodr = "<geoReference>+proj=tmerc +lat_0=10.0 +lon_0=20.0</geoReference>"
        lat, lon, alt = _parse_geo_reference(xodr)
        assert lat == pytest.approx(10.0)
        assert lon == pytest.approx(20.0)

    def test_exponent_is_read(self):
        """Python writes a float below 1e-4 with an exponent (#2296)."""
        xodr = f"<geoReference>+proj=tmerc +lat_0={5e-05} +lon_0=139 +h_0=1.5E1</geoReference>"
        lat, lon, alt = _parse_geo_reference(xodr)
        assert lat == pytest.approx(5e-05, abs=1e-12)
        assert lon == pytest.approx(139.0)
        assert alt == pytest.approx(15.0)

    def test_leading_plus_is_read(self):
        """PROJ accepts a signed `+lon_0=+141` (#2296)."""
        xodr = "<geoReference>+proj=tmerc +lat_0=+35 +lon_0=+141</geoReference>"
        assert _parse_geo_reference(xodr) == pytest.approx((35.0, 141.0, 0.0))

    def test_false_easting_with_exponent(self):
        """`+x_0=1e3` is the same false easting as `+x_0=1000` (#2296)."""
        proj = "+proj=tmerc +lat_0=35 +lon_0=139 +k=0.9999 +x_0={} +y_0=-2.5e2"
        exponent = _parse_geo_reference(
            f"<geoReference>{proj.format('1e3')}</geoReference>"
        )
        plain = _parse_geo_reference(
            f"<geoReference>{proj.format('1000').replace('-2.5e2', '-250')}</geoReference>"
        )
        assert exponent == pytest.approx(plain, abs=1e-12)
        # And it moves the origin: x_0=1 would put it about a kilometre closer.
        assert exponent[1] != pytest.approx(139.0, abs=1e-3)

    @pytest.mark.parametrize(
        ("proj", "expected_lat", "expected_lon"),
        [
            # Odaiba: MGRS 54SUE with an offset of (92008.5, 45335.1).
            (
                "+proj=tmerc +lat_0=0 +lon_0=141 +k_0=0.9996 +x_0=107991.5 "
                "+y_0=-3945335.1 +datum=WGS84 +units=m +no_defs",
                35.64594654618858,
                139.80713066320524,
            ),
            # A nonzero lat_0, and a false origin away from the central meridian.
            (
                "+proj=tmerc +lat_0=30 +lon_0=135 +k=1 +x_0=-20000 +y_0=-40000 +datum=WGS84",
                30.36066457173659,
                135.20803952321458,
            ),
        ],
    )
    def test_false_origin_gives_the_frames_origin(
        self, proj, expected_lat, expected_lon
    ):
        xodr = f"<geoReference><![CDATA[{proj}]]></geoReference>"
        lat, lon, _ = _parse_geo_reference(xodr)
        # 1e-8 degrees is about a millimetre.
        assert lat == pytest.approx(expected_lat, abs=1e-8)
        assert lon == pytest.approx(expected_lon, abs=1e-8)


# ---------------------------------------------------------------------------
# TestReadProjectorType – the projection comes from the map, not from a guess
# ---------------------------------------------------------------------------


class TestReadProjectorType:
    """Autoware writes the projection beside the map; this reads that file."""

    @staticmethod
    def _map_with_info(tmp_path, body: str):
        """Write a map and its projector descriptor; return the map path."""
        (tmp_path / "map_projector_info.yaml").write_text(body, encoding="utf-8")
        map_path = tmp_path / "lanelet2_map.osm"
        map_path.write_text("<osm/>", encoding="utf-8")
        return map_path

    def test_local_maps_are_read_from_their_local_tags(self, tmp_path):
        # local_xy, whose lat/lon fallback is UTM at the map origin; MGRS would
        # tear it apart at a zone boundary, which is exactly where the CARLA
        # towns sit.
        map_path = self._map_with_info(tmp_path, "projector_type: Local\n")
        assert _read_projector_type(map_path) == LOCAL_XY

    def test_every_autoware_projection_is_read_as_autoware_reads_it(self):
        # autoware_core's get_lanelet2_projector() (autoware_geography_utils):
        # LocalCartesianUTM is UtmProjector, LocalCartesian LocalCartesianProjector
        # (#859).  Local is Autoware's local_x/local_y reading.
        assert PROJECTOR_BY_AUTOWARE_TYPE == {
            "Local": LOCAL_XY,
            "LocalCartesian": "local_cartesian",
            "LocalCartesianUTM": "utm",
            "MGRS": "mgrs",
            "TransverseMercator": "transverse_mercator",
        }

    def test_local_cartesian_utm_maps_are_read_with_utm(self, tmp_path):
        map_path = self._map_with_info(tmp_path, "projector_type: LocalCartesianUTM\n")
        assert _read_projector_type(map_path) == "utm"

    def test_mgrs_maps_are_read_with_mgrs(self, tmp_path):
        map_path = self._map_with_info(tmp_path, "projector_type: MGRS\n")
        assert _read_projector_type(map_path) == "mgrs"

    def test_no_descriptor_leaves_the_choice_to_the_caller(self, tmp_path):
        map_path = tmp_path / "lanelet2_map.osm"
        map_path.write_text("<osm/>", encoding="utf-8")
        assert _read_projector_type(map_path) is None

    def test_unreadable_projection_leaves_the_choice_to_the_caller(self, tmp_path):
        map_path = self._map_with_info(tmp_path, "projector_type: Galactic\n")
        assert _read_projector_type(map_path) is None

    def test_malformed_descriptor_leaves_the_choice_to_the_caller(self, tmp_path):
        map_path = self._map_with_info(tmp_path, "projector_type: [unclosed\n")
        assert _read_projector_type(map_path) is None

    def test_a_descriptor_that_is_not_utf8_is_ignored(self, tmp_path):
        # A Shift-JIS comment: UnicodeDecodeError is a ValueError, which must
        # still end in the documented fallback rather than escape (#1687).
        map_path = self._map_with_info(tmp_path, "")
        (tmp_path / "map_projector_info.yaml").write_bytes(
            b"# \x8e\xa9\x93\xae\nprojector_type: MGRS\n"
            b"map_origin: {latitude: 35.0, longitude: 139.0}\n"
        )
        assert _read_projector_type(map_path) is None
        assert _read_map_origin(map_path) is None

    def test_a_descriptor_that_is_not_a_mapping_is_ignored(self, tmp_path):
        # Valid YAML, wrong shape: .get() on a list would be an AttributeError
        # rather than the documented fallback.
        map_path = self._map_with_info(tmp_path, "- projector_type: Local\n")
        assert _read_projector_type(map_path) is None

    _OUTSIDE_INFO = (
        "projector_type: LocalCartesianUTM\n"
        "map_origin:\n  latitude: 10.0\n  longitude: 20.0\n"
    )

    def test_a_descriptor_linked_from_outside_the_map_is_ignored(
        self, tmp_path, caplog
    ):
        # The resolver ignores a map_projector_info.yaml that is a link out of
        # the map directory (docs/maps.md); the projection and origin read the
        # file themselves, and used to follow the link anywhere on the host
        # (#1974).  Both have to agree that there is no descriptor.
        from autoware_carla_scenario.maps import GitMapCache, resolve_directory

        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "map_projector_info.yaml").write_text(self._OUTSIDE_INFO)
        directory = tmp_path / "map"
        directory.mkdir()
        map_path = directory / "lanelet2_map.osm"
        map_path.write_text("<osm/>", encoding="utf-8")
        (directory / "map_projector_info.yaml").symlink_to(
            Path("..") / "outside" / "map_projector_info.yaml"
        )

        resolved = resolve_directory(directory, cache=GitMapCache(tmp_path / "root"))
        assert resolved.projector_info_path is None
        assert _read_projector_type(map_path) is None
        assert _read_map_origin(map_path) is None
        assert map_origin(map_path)[1] != "map_projector_info.yaml"
        # Every coordinate on the map moves with it, so it is not silent: a
        # warning naming the file, once however often the map is read.
        warnings = [
            r
            for r in caplog.records
            if r.levelname == "WARNING" and "Ignoring" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert str(directory / "map_projector_info.yaml") in warnings[0].getMessage()

    def test_a_descriptor_linked_from_inside_the_map_is_read(self, tmp_path):
        """A link that stays in the map directory is followed, as the resolver does."""
        (tmp_path / "shared.yaml").write_text(self._OUTSIDE_INFO)
        (tmp_path / "map_projector_info.yaml").symlink_to("shared.yaml")
        map_path = tmp_path / "lanelet2_map.osm"
        map_path.write_text("<osm/>", encoding="utf-8")
        assert _read_projector_type(map_path) == "utm"
        assert _read_map_origin(map_path) == (10.0, 20.0, 0.0)

    @pytest.mark.parametrize(
        "origin, field",
        [
            # true used to be read as latitude 1 (#3311).
            ("{latitude: true, longitude: 139.7}", "map_origin.latitude"),
            ("{latitude: .nan, longitude: 139.7}", "map_origin.latitude"),
            ("{latitude: 35.6, longitude: .inf}", "map_origin.longitude"),
            ("{latitude: 35.6, longitude: east}", "map_origin.longitude"),
            (
                "{latitude: 35.6, longitude: 139.7, altitude: .inf}",
                "map_origin.altitude",
            ),
            ("{latitude: 90.5, longitude: 139.7}", "map_origin.latitude"),
            ("{latitude: 35.6, longitude: -180.5}", "map_origin.longitude"),
            ("{longitude: 139.7}", "map_origin.latitude"),
            ("[35.6, 139.7]", "map_origin"),
            # Quoted text is read as a number, but a NaN is no finite one.
            ('{latitude: "nan", longitude: 139.7}', "map_origin.latitude"),
            # An empty mapping names an origin without its coordinates.
            ("{}", "map_origin.latitude"),
        ],
    )
    def test_a_bad_map_origin_is_refused_naming_the_file_and_field(
        self, tmp_path, origin, field
    ):
        # Every point moves with the origin, so a bad one is refused rather
        # than read as a number or replaced by the geoReference (#3311).
        map_path = self._map_with_info(
            tmp_path, f"projector_type: LocalCartesianUTM\nmap_origin: {origin}\n"
        )
        with pytest.raises(ValueError) as raised:
            _read_map_origin(map_path)
        assert "map_projector_info.yaml" in str(raised.value)
        assert field in str(raised.value)
        with pytest.raises(ValueError):
            map_origin(map_path, XODR_PATH)

    def test_a_quoted_map_origin_number_is_read_as_that_number(self, tmp_path):
        # yaml-cpp, which Autoware reads the descriptor with, reads "35.6" as
        # 35.6 too.
        map_path = self._map_with_info(
            tmp_path,
            "projector_type: LocalCartesianUTM\n"
            'map_origin: {latitude: "35.6", longitude: "139.7", altitude: "4"}\n',
        )
        assert _read_map_origin(map_path) == (35.6, 139.7, 4.0)

    @pytest.mark.parametrize("altitude", ["", "  altitude: null\n", "  altitude: ~\n"])
    def test_a_missing_or_null_altitude_is_zero(self, tmp_path, altitude):
        # altitude: null used to be a TypeError, which dropped the whole
        # origin for the geoReference with only a warning (#3311).
        map_path = self._map_with_info(
            tmp_path,
            "projector_type: LocalCartesianUTM\n"
            f"map_origin:\n  latitude: -90\n  longitude: 180\n{altitude}",
        )
        assert _read_map_origin(map_path) == (-90.0, 180.0, 0.0)
        assert map_origin(map_path, XODR_PATH)[1] == "map_projector_info.yaml"


class TestLocalCartesianUtmMap:
    """A ``LocalCartesianUTM`` map lands where Autoware puts it (#859)."""

    ORIGIN = (35.68, 139.69, 0.0)

    def test_the_fixture_map_is_read_as_autoware_reads_it(self, tmp_path):
        import shutil

        import lanelet2.io
        import lanelet2.projection

        map_path = tmp_path / "lanelet2_map.osm"
        shutil.copyfile(OSM_PATH, map_path)
        lat, lon, alt = self.ORIGIN
        (tmp_path / "map_projector_info.yaml").write_text(
            "projector_type: LocalCartesianUTM\n"
            "vertical_datum: WGS84\n"
            "map_origin:\n"
            f"  latitude: {lat}\n"
            f"  longitude: {lon}\n"
            f"  altitude: {alt}\n",
            encoding="utf-8",
        )
        stated, source = map_origin(map_path)
        assert (stated, source) == (self.ORIGIN, "map_projector_info.yaml")
        origin = lanelet2.io.Origin(*stated)

        lanelet_map, projector, name = load_lanelet2(map_path, origin)
        assert name == "utm"
        assert isinstance(projector, lanelet2.projection.UtmProjector)

        # Autoware: lanelet2.io.load() through UtmProjector at map_origin.
        autoware = lanelet2.io.load(
            str(map_path), lanelet2.projection.UtmProjector(origin)
        )
        expected = {p.id: (p.x, p.y, p.z) for p in autoware.pointLayer}
        assert len(expected) == len(lanelet_map.pointLayer) > 0
        worst = max(
            math.dist((p.x, p.y, p.z), expected[p.id]) for p in lanelet_map.pointLayer
        )
        assert worst < 1e-6

        # What the map used to be read with lands metres away, so the check
        # above tells the two apart by geometry, not by name alone.
        tangent = lanelet2.io.load(
            str(map_path), lanelet2.projection.LocalCartesianProjector(origin)
        )
        nearest = min(
            math.dist((p.x, p.y), expected[p.id][:2]) for p in tangent.pointLayer
        )
        assert nearest > 1.0


class TestLocalCartesianOriginAltitude:
    """A ``LocalCartesian`` map's z is measured from the origin's altitude (#863).

    Autoware's ``get_lanelet2_projector()`` anchors the projector at
    ``GPSPoint{latitude, longitude, altitude}``; ``LocalCartesianProjector``
    subtracts that altitude from every z, so an origin read without it puts
    the whole map ``altitude`` metres off.
    """

    ALTITUDE = 40.0

    @classmethod
    def _map(cls, tmp_path, altitude=None):
        """The fixture map beside a LocalCartesian descriptor; (osm, origin)."""
        import shutil

        import lanelet2.io

        if altitude is None:
            altitude = cls.ALTITUDE
        map_path = tmp_path / "lanelet2_map.osm"
        shutil.copyfile(OSM_PATH, map_path)
        lat, lon, _ = _parse_geo_reference(XODR_PATH.read_text(encoding="utf-8"))
        (tmp_path / "map_projector_info.yaml").write_text(
            "projector_type: LocalCartesian\n"
            "vertical_datum: WGS84\n"
            "map_origin:\n"
            f"  latitude: {lat}\n"
            f"  longitude: {lon}\n"
            f"  altitude: {altitude}\n",
            encoding="utf-8",
        )
        return map_path, lanelet2.io.Origin(lat, lon, altitude)

    @staticmethod
    def _autoware(map_path, origin):
        """The map as Autoware reads it: LocalCartesianProjector at map_origin."""
        import lanelet2.io
        import lanelet2.projection

        return lanelet2.io.load(
            str(map_path), lanelet2.projection.LocalCartesianProjector(origin)
        )

    @staticmethod
    def _worst(lanelet_map, expected_map) -> float:
        expected = {p.id: (p.x, p.y, p.z) for p in expected_map.pointLayer}
        assert len(expected) == len(lanelet_map.pointLayer) > 0
        return max(
            math.dist((p.x, p.y, p.z), expected[p.id]) for p in lanelet_map.pointLayer
        )

    def test_the_origin_carries_the_altitude(self, tmp_path):
        map_path, _ = self._map(tmp_path)
        stated, source = map_origin(map_path, XODR_PATH)
        assert source == "map_projector_info.yaml"
        assert stated[2] == self.ALTITUDE

    def test_the_sweeper_reads_it_as_autoware_does(self, tmp_path):
        from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

        map_path, origin = self._map(tmp_path)
        swept = load_lanelet2_map(map_path, XODR_PATH)
        assert self._worst(swept, self._autoware(map_path, origin)) < 1e-6

    def test_the_run_reads_it_as_autoware_does(self, tmp_path):
        map_path, origin = self._map(tmp_path)
        autoware = self._autoware(map_path, origin)

        MapManager.reset()
        mm = MapManager.get_instance()
        try:
            mm.initialize(XODR_PATH, map_path)
            assert mm.geo_origin[2] == self.ALTITUDE
            assert self._worst(mm.lanelet_map, autoware) < 1e-6

            # What the run hands Autoware as a pose lands on Autoware's own
            # map: the map-frame z of a lanelet's first centerline point is
            # that point's z in the map Autoware loaded.
            lanelet = next(iter(autoware.laneletLayer))
            sent = to_map_frame(Lanelet2Pose(lanelet_id=lanelet.id, s=0.0))
            assert sent.position.z == pytest.approx(lanelet.centerline[0].z, abs=1e-3)
        finally:
            mm._lanelet_map = None
            mm._road_network = None
            mm._geo_origin = None
            mm._mgrs_offset = None
            MapManager.reset()

    def test_the_carla_side_does_not_move(self, tmp_path):
        """The altitude moves the map frame's z, never CARLA's: the z offset
        takes it up, so a lanelet pose lands at the same CARLA height, and
        back on the same lanelet, whatever the altitude."""
        pose = Lanelet2Pose(lanelet_id=0, s=1.0)
        seen = {}
        for altitude in (0.0, self.ALTITUDE):
            directory = tmp_path / f"alt{altitude:g}"
            directory.mkdir()
            map_path, _ = self._map(directory, altitude)
            MapManager.reset()
            mm = MapManager.get_instance()
            try:
                mm.initialize(XODR_PATH, map_path)
                if pose.lanelet_id == 0:
                    lanelet = next(iter(mm.lanelet_map.laneletLayer))
                    pose = Lanelet2Pose(lanelet_id=lanelet.id, s=1.0)
                carla = to_carla_world(pose)
                seen[altitude] = (
                    mm.z_offset,
                    to_map_frame(pose).position.z,
                    carla,
                    to_lanelet2(carla).lanelet_id,
                )
            finally:
                mm._lanelet_map = None
                mm._road_network = None
                mm._geo_origin = None
                mm._mgrs_offset = None
                MapManager.reset()

        low, high = seen[0.0], seen[self.ALTITUDE]
        assert low[0] - high[0] == pytest.approx(self.ALTITUDE, abs=1e-6)
        assert low[1] - high[1] == pytest.approx(self.ALTITUDE, abs=1e-6)
        for a, b in ((low[2].x, high[2].x), (low[2].y, high[2].y)):
            assert a == pytest.approx(b, abs=1e-6)
        assert low[2].z == pytest.approx(high[2].z, abs=1e-6)
        assert low[3] == high[3] == pose.lanelet_id


# ---------------------------------------------------------------------------
# TestLocalProjection – how a projector_type: Local map is read
# ---------------------------------------------------------------------------


class TestLocalProjection:
    """A ``projector_type: Local`` map is read from its local_x/local_y (#285)."""

    ORIGIN = (35.68, 139.69)
    #: (id, local_x, local_y) of a 200 m lanelet, 3.5 m wide: long enough for
    #: UTM and a tangent plane to part by more than a centimetre at its end.
    NODES = [
        (1, 0.0, 0.0),
        (2, 200.0, 0.0),
        (3, 0.0, 3.5),
        (4, 200.0, 3.5),
    ]

    @classmethod
    def _origin(cls):
        import lanelet2.io

        return lanelet2.io.Origin(*cls.ORIGIN)

    @classmethod
    def _write_map(
        cls,
        tmp_path: Path,
        latlon_projector,
        *,
        untagged: frozenset[int] = frozenset(),
        descriptor: str = "projector_type: Local\n",
    ) -> Path:
        """Write a Local map whose lat/lon *latlon_projector* derived.

        Nodes in *untagged* carry no local_x/local_y.
        """
        import lanelet2.core

        lines = ['<?xml version="1.0"?>', '<osm version="0.6" generator="test">']
        for node_id, x, y in cls.NODES:
            gps = latlon_projector.reverse(lanelet2.core.BasicPoint3d(x, y, 0.0))
            lines.append(
                f'  <node id="{node_id}" version="1" '
                f'lat="{gps.lat:.12f}" lon="{gps.lon:.12f}">'
            )
            if node_id not in untagged:
                lines.append(f'    <tag k="local_x" v="{x:.4f}"/>')
                lines.append(f'    <tag k="local_y" v="{y:.4f}"/>')
            lines.append("  </node>")
        for way_id, (first, last) in ((10, (1, 2)), (11, (3, 4))):
            lines += [
                f'  <way id="{way_id}" version="1">',
                f'    <nd ref="{first}"/>',
                f'    <nd ref="{last}"/>',
                '    <tag k="type" v="line_thin"/>',
                '    <tag k="subtype" v="solid"/>',
                "  </way>",
            ]
        lines += [
            '  <relation id="100" version="1">',
            '    <member type="way" role="left" ref="11"/>',
            '    <member type="way" role="right" ref="10"/>',
            '    <tag k="type" v="lanelet"/>',
            '    <tag k="subtype" v="road"/>',
            "  </relation>",
            "</osm>",
        ]
        map_path = tmp_path / "lanelet2_map.osm"
        map_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (tmp_path / "map_projector_info.yaml").write_text(descriptor, encoding="utf-8")
        return map_path

    @classmethod
    def _tangent_plane_map(
        cls, tmp_path: Path, projector: str = "LocalCartesianProjector", **kwargs
    ) -> Path:
        """A Local map whose lat/lon *projector* derived: not UTM, by default."""
        import lanelet2.projection

        latlon = getattr(lanelet2.projection, projector)(cls._origin())
        return cls._write_map(tmp_path, latlon, **kwargs)

    @classmethod
    def _offsets(cls, lanelet_map) -> dict[int, float]:
        """How far each point of the map lies from its local_x/local_y."""
        nodes = {node_id: (x, y) for node_id, x, y in cls.NODES}
        return {
            point.id: math.hypot(
                point.x - nodes[point.id][0], point.y - nodes[point.id][1]
            )
            for point in lanelet_map.pointLayer
        }

    def test_a_map_is_read_from_its_local_tags_by_default(self, tmp_path, caplog):
        map_path = self._tangent_plane_map(tmp_path)
        with caplog.at_level("INFO"):
            lanelet_map, _projector, name = load_lanelet2(map_path, self._origin())
        assert name == LOCAL_XY
        assert max(self._offsets(lanelet_map).values()) < 1e-6
        assert "from local_x/local_y" in caplog.text
        # Its lat/lon did not come from UTM: the two readings disagree.
        assert "disagree" in caplog.text

    def test_lat_lon_through_utm_misplaces_a_map_projected_otherwise(self, tmp_path):
        # What the issue found: lat/lon that did not come from UTM, read back
        # through it, land measurably off.
        map_path = self._tangent_plane_map(tmp_path)
        lanelet_map, _projector, name = load_lanelet2(
            map_path, self._origin(), projector_type="utm"
        )
        assert name == "utm"
        assert max(self._offsets(lanelet_map).values()) > 0.01

    @pytest.mark.parametrize("projector_type", [None, "utm"])
    def test_a_carla_town_reads_the_same_either_way(
        self, tmp_path, caplog, projector_type
    ):
        # The official CARLA towns derive their lat/lon from local_x/local_y
        # with UTM at the origin: both readings agree, and nothing is warned.
        map_path = self._tangent_plane_map(tmp_path, projector="UtmProjector")
        with caplog.at_level("WARNING"):
            lanelet_map, _projector, _name = load_lanelet2(
                map_path, self._origin(), projector_type=projector_type
            )
        assert max(self._offsets(lanelet_map).values()) < 0.01
        assert "disagree" not in caplog.text

    def test_a_node_without_local_tags_falls_back_to_its_lat_lon(self, tmp_path):
        map_path = self._tangent_plane_map(tmp_path, untagged=frozenset({4}))
        lanelet_map, _projector, _name = load_lanelet2(map_path, self._origin())
        offsets = self._offsets(lanelet_map)
        assert max(offsets[1], offsets[2], offsets[3]) < 1e-6
        # Node 4 is where utm puts it.
        through_utm, _projector, _name = load_lanelet2(
            map_path, self._origin(), projector_type="utm"
        )
        assert offsets[4] == pytest.approx(self._offsets(through_utm)[4], abs=1e-9)
        assert offsets[4] > 0.01

    def test_the_moved_map_is_searched_where_its_points_now_are(self, tmp_path):
        import lanelet2.core

        map_path = self._tangent_plane_map(tmp_path)
        lanelet_map, _projector, _name = load_lanelet2(map_path, self._origin())
        assert len(lanelet_map.laneletLayer) == 1
        assert len(lanelet_map.lineStringLayer) == 2
        assert len(lanelet_map.pointLayer) == 4
        box = lanelet2.core.BoundingBox2d(
            lanelet2.core.BasicPoint2d(199.999, 3.499),
            lanelet2.core.BasicPoint2d(200.001, 3.501),
        )
        assert [point.id for point in lanelet_map.pointLayer.search(box)] == [4]

    @classmethod
    def _placeholder_latlon_map(cls, tmp_path: Path) -> Path:
        """A Local map whose lat/lon say nothing: every node at (0, 0).

        Autoware's format allows it -- a Local map has to state lat and lon so
        the parser does not crash, and their values may be anything -- and it
        is what a map converted from a simulator's roads carries.
        """
        import lanelet2.core

        class _Null:
            @staticmethod
            def reverse(_point: "lanelet2.core.BasicPoint3d"):
                return lanelet2.core.GPSPoint(0.0, 0.0, 0.0)

        return cls._write_map(tmp_path, _Null())

    def test_a_map_whose_lat_lon_say_nothing_keeps_its_lanes_pointing_forward(
        self, tmp_path, caplog
    ):
        """What #285 left: the tags decide where a node is, not which way a lane runs.

        A stock load settles that on the lat/lon, while the map is built, and
        moving the nodes afterwards cannot undo it. With every node at the same
        place, the left bound came back as the right one and the lane ran
        backwards.
        """
        map_path = self._placeholder_latlon_map(tmp_path)
        with caplog.at_level("WARNING"):
            lanelet_map, _projector, name = load_lanelet2(map_path, self._origin())
        assert name == LOCAL_XY
        # The frame is still the tags': that much worked before this too.
        assert max(self._offsets(lanelet_map).values()) < 1e-6
        # And the map still says its readings disagree, which is how it knew.
        assert "disagree" in caplog.text

        lanelet = lanelet_map.laneletLayer[100]
        left = [(point.x, point.y) for point in lanelet.leftBound]
        right = [(point.x, point.y) for point in lanelet.rightBound]
        assert left == [(0.0, 3.5), (200.0, 3.5)], "the left bound, left and forward"
        assert right == [(0.0, 0.0), (200.0, 0.0)]
        centre = [(point.x, point.y) for point in lanelet.centerline]
        assert centre[0][0] < centre[-1][0], "the centreline runs with the lane"

    def test_a_map_whose_readings_agree_is_read_once(self, tmp_path, monkeypatch):
        """The second read is for the maps that need it, not for every map."""
        import lanelet2.io

        from autoware_carla_scenario.coordinate import projection

        reads: list[object] = []
        original = lanelet2.io.load

        def counted(path, projector, *args, **kwargs):
            reads.append(kwargs.get("parser"))
            return original(path, projector, *args, **kwargs)

        monkeypatch.setattr(projection.lanelet2.io, "load", counted)

        # An official CARLA town: its lat/lon came from the tags through UTM.
        load_lanelet2(
            self._tangent_plane_map(tmp_path, projector="UtmProjector"),
            self._origin(),
        )
        assert reads == [None]

    def test_a_map_whose_readings_disagree_is_read_through_the_autoware_parser(
        self, tmp_path, monkeypatch
    ):
        import lanelet2.io

        from autoware_carla_scenario.coordinate import projection

        reads: list[object] = []
        original = lanelet2.io.load

        def counted(path, projector, *args, **kwargs):
            reads.append(kwargs.get("parser"))
            return original(path, projector, *args, **kwargs)

        monkeypatch.setattr(projection.lanelet2.io, "load", counted)

        load_lanelet2(self._tangent_plane_map(tmp_path), self._origin())
        assert reads == [None, projection.AUTOWARE_PARSER]

    def test_a_map_that_is_not_local_ignores_its_local_tags(self, tmp_path):
        map_path = self._tangent_plane_map(
            tmp_path, descriptor="projector_type: TransverseMercator\n"
        )
        lanelet_map, _projector, name = load_lanelet2(map_path, self._origin())
        assert name == "transverse_mercator"
        assert max(self._offsets(lanelet_map).values()) > 1e-6

    def test_local_xy_can_be_asked_for(self, tmp_path):
        map_path = self._tangent_plane_map(
            tmp_path, descriptor="projector_type: MGRS\n"
        )
        lanelet_map, _projector, name = load_lanelet2(
            map_path, self._origin(), projector_type=LOCAL_XY
        )
        assert name == LOCAL_XY
        assert max(self._offsets(lanelet_map).values()) < 1e-6

    def test_both_loaders_read_the_two_way_street_from_its_local_tags(self):
        # roadgen derived the fixture's lat/lon on a tangent plane, 1.3 m from
        # where UTM reads its far end.  The sweeper and the run read it alike,
        # so the lanelet a sweep picks is the one the run poses a vehicle on.
        from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

        osm = TWO_WAY / "lanelet2_map.osm"
        xodr = TWO_WAY / "two_way_street.xodr"
        swept = load_lanelet2_map(osm, xodr).pointLayer[1001]
        assert (swept.x, swept.y) == pytest.approx((100.0, 3.5), abs=1e-6)

        MapManager.reset()
        mm = MapManager.get_instance()
        try:
            mm.initialize(xodr, osm)
            run = mm.lanelet_map.pointLayer[1001]
            assert (run.x, run.y) == pytest.approx((swept.x, swept.y), abs=1e-9)
            assert mm.mgrs_offset == pytest.approx((0.0, 0.0), abs=1e-6)
        finally:
            mm._lanelet_map = None
            mm._road_network = None
            MapManager.reset()


# ---------------------------------------------------------------------------
# TestMapManagerInit – verify map loaded successfully
# ---------------------------------------------------------------------------


class TestMapManagerInit:
    def test_map_loads_successfully(self, map_manager):
        assert map_manager.lanelet_map is not None
        assert map_manager.road_network is not None

    def test_geo_origin_is_nishishinjuku(self, map_manager):
        """Origin should be in the Tokyo / Nishishinjuku area."""
        lat, lon, _alt = map_manager.geo_origin
        assert lat == pytest.approx(35.688, abs=0.01)
        assert lon == pytest.approx(139.692, abs=0.01)

    def test_mgrs_offset_is_nonzero(self, map_manager):
        ox, oy = map_manager.mgrs_offset
        assert ox > 0
        assert oy > 0

    def test_lanelet_map_has_lanelets(self, map_manager):
        lanelets = list(map_manager.lanelet_map.laneletLayer)
        assert len(lanelets) > 0

    def test_road_network_has_roads(self, map_manager):
        roads = map_manager.road_network.road_ids_to_object
        assert len(roads) > 0

    def test_singleton_same_instance(self, map_manager):
        assert MapManager.get_instance() is map_manager

    def test_map_files_are_the_ones_loaded(self, map_manager):
        # A driver policy in the scenario's process (Autoware's map loader) reads them.
        assert map_manager.lanelet2_path == OSM_PATH
        assert map_manager.xodr_path == XODR_PATH

    def test_lanelet2_path_before_initialize_raises(self):
        raw_mm = object.__new__(MapManager)
        raw_mm._lanelet2_path = None
        with pytest.raises(RuntimeError, match="not initialized"):
            _ = raw_mm.lanelet2_path

    def test_double_init_raises(self, map_manager):
        with pytest.raises(RuntimeError, match="already initialized"):
            map_manager.initialize(XODR_PATH, OSM_PATH)

    def test_file_not_found_raises(self, map_manager):
        # Use object.__new__ to bypass the singleton and get a raw uninitialized
        # instance without touching the shared singleton's state.
        raw_mm = object.__new__(MapManager)
        raw_mm._lanelet_map = None
        raw_mm._road_network = None
        raw_mm._geo_origin = None
        raw_mm._mgrs_offset = None
        with pytest.raises(FileNotFoundError):
            raw_mm.initialize(Path("nonexistent.xodr"), Path("nonexistent.osm"))


class TestMissingMapFile:
    """A missing map file's error says how to point at the file (#2340)."""

    def test_default_map_names_its_variables(self, tmp_path, monkeypatch):
        from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

        # Outside the repository root, as a wheel install runs.
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError) as caught:
            load_lanelet2_map("data/nishishinjuku.osm")
        message = str(caught.value)
        assert message.startswith("Lanelet2 file not found: data/nishishinjuku.osm")
        assert f"resolved against the current directory {tmp_path}" in message
        assert "NISHISHINJUKU_LANELET2_PATH" in message
        assert "map.lanelet2_path=" in message

    def test_default_xodr_names_its_variable(self, tmp_path, monkeypatch):
        from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

        osm = tmp_path / "map.osm"
        osm.write_text("<osm/>", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError) as caught:
            load_lanelet2_map(osm, "data/nishishinjuku_carla.xodr")
        message = str(caught.value)
        assert message.startswith("OpenDRIVE file not found:")
        assert "NISHISHINJUKU_XODR_PATH" in message
        assert "map.xodr_path=" in message

    def test_other_relative_path_says_only_where_it_was_looked_for(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        raw_mm = object.__new__(MapManager)
        raw_mm._lanelet_map = None
        raw_mm._road_network = None
        with pytest.raises(FileNotFoundError) as caught:
            raw_mm.initialize(Path("nonexistent.xodr"), Path("nonexistent.osm"))
        message = str(caught.value)
        assert f"resolved against the current directory {tmp_path}" in message
        assert "NISHISHINJUKU" not in message

    def test_absolute_path_is_unchanged(self, tmp_path):
        from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

        missing = tmp_path / "missing.osm"
        with pytest.raises(FileNotFoundError) as caught:
            load_lanelet2_map(missing)
        assert str(caught.value) == f"Lanelet2 file not found: {missing}"


# ---------------------------------------------------------------------------
# TestLanelet2ToCarla
# ---------------------------------------------------------------------------


class TestLanelet2ToCarla:
    def test_result_is_carla_world_pose(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        result = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        assert isinstance(result, CarlaWorldPose)

    def test_carla_coords_are_finite(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        result = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        assert math.isfinite(result.x)
        assert math.isfinite(result.y)
        assert math.isfinite(result.z)
        assert math.isfinite(result.yaw)

    def test_carla_coords_are_xodr_relative(self, map_manager):
        """The MGRS offset must be subtracted, leaving XODR-relative metres.

        MGRS easting/northing for Tokyo are ~81 km / ~33 km; the map itself is
        about a kilometre across. Anything near the MGRS magnitude means the
        offset was not applied, and a value far outside the map extent means it
        was applied twice or with the wrong sign.
        """
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        result = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        assert abs(result.x) < _MAP_EXTENT_M
        assert abs(result.y) < _MAP_EXTENT_M

    def test_lateral_offset_displaces_by_correct_distance(self, map_manager):
        """t=1 m should shift position by exactly 1 m."""
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        r0 = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0, t=0.0))
        r1 = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0, t=1.0))
        dist = math.sqrt((r0.x - r1.x) ** 2 + (r0.y - r1.y) ** 2)
        assert dist == pytest.approx(1.0, abs=0.01)

    @pytest.fixture
    def fresh_warnings(self):
        """No off-lanelet s warned about yet, as at the start of a run."""
        transform._clear_clamped_s_warnings()
        yield
        transform._clear_clamped_s_warnings()

    @pytest.mark.parametrize("past", [1e-3, 50.0])
    def test_an_s_past_the_lanelet_s_end_is_clamped_with_a_warning(
        self, map_manager, fresh_warnings, caplog, past
    ):
        # #2469: it used to be clamped without a word, so a point placed 50 m
        # past the end of a 15.66 m lanelet landed on the end unnoticed.
        length = lanelet_length(1)
        end = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=length))
        with caplog.at_level("WARNING"):
            past_end = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=length + past))
        assert past_end == pytest.approx(end)
        assert "is not on lanelet 1, which is 15.66" in caplog.text
        assert "clamped onto its end" in caplog.text

    @pytest.mark.parametrize("s", [-1e-3, -20.0])
    def test_an_s_before_the_lanelet_s_start_is_clamped_with_a_warning(
        self, map_manager, fresh_warnings, caplog, s
    ):
        start = to_carla_world(Lanelet2Pose(lanelet_id=1, s=0.0))
        with caplog.at_level("WARNING"):
            before = to_carla_world(Lanelet2Pose(lanelet_id=1, s=s))
        assert before == pytest.approx(start)
        assert "clamped onto its start (s=0)" in caplog.text

    def test_an_off_lanelet_s_is_warned_about_once_a_run(
        self, map_manager, fresh_warnings, caplog
    ):
        # A pose converted on every tick says so once, not on every frame;
        # the next run (the runner clears what was said) says so again.
        pose = Lanelet2Pose(lanelet_id=1, s=lanelet_length(1) + 10.0)

        def warned() -> int:
            return sum("is not on lanelet 1" in r.getMessage() for r in caplog.records)

        with caplog.at_level("WARNING"):
            for _ in range(5):
                _lanelet2_to_carla(pose)
            assert warned() == 1
            _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=lanelet_length(1) + 11.0))
            assert warned() == 2
            transform._clear_clamped_s_warnings()
            _lanelet2_to_carla(pose)
            assert warned() == 3

    def test_what_is_remembered_is_bounded(self, map_manager, fresh_warnings):
        for k in range(transform._CLAMPED_S_WARNINGS_MAX + 10):
            _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=100.0 + k))
        assert len(transform._clamped_s_warned) <= transform._CLAMPED_S_WARNINGS_MAX

    def test_a_nan_s_is_refused(self, map_manager):
        with pytest.raises(ValueError, match="s is NaN on lanelet 1"):
            to_carla_world(Lanelet2Pose(lanelet_id=1, s=math.nan))

    def test_both_ends_are_on_the_lanelet_within_float_error(self, map_manager):
        # An s of exactly the length lanelet2 measures, or summed some other
        # way, is the end -- not a point past it.
        length = lanelet_length(1)
        end = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=length))
        assert _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=length + 5e-7)) == (
            pytest.approx(end)
        )
        start = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=0.0))
        assert _lanelet2_to_carla(Lanelet2Pose(lanelet_id=1, s=-5e-7)) == (
            pytest.approx(start)
        )


# ---------------------------------------------------------------------------
# TestOpenDriveToCarla
# ---------------------------------------------------------------------------


class TestOpenDriveToCarla:
    def test_result_is_carla_world_pose(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        result = _opendrive_to_carla(OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0))
        assert isinstance(result, CarlaWorldPose)

    def test_carla_coords_are_finite(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        result = _opendrive_to_carla(OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0))
        assert math.isfinite(result.x)
        assert math.isfinite(result.y)
        assert math.isfinite(result.z)

    def test_carla_coords_are_xodr_relative(self, map_manager):
        """OpenDRIVE coordinates are already XODR-relative; no offset is added.

        Roads sit on either side of the geoReference origin, so the sign of x
        carries no information — the invariant is the magnitude.
        """
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        result = _opendrive_to_carla(OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0))
        assert abs(result.x) < _MAP_EXTENT_M
        assert abs(result.y) < _MAP_EXTENT_M

    def test_lateral_offset_displaces_by_correct_distance(self, map_manager):
        """t=1 m should shift position by exactly 1 m."""
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        r0 = _opendrive_to_carla(
            OpenDrivePose(road_id=road_id, lane_id=0, s=0.0, t=0.0)
        )
        r1 = _opendrive_to_carla(
            OpenDrivePose(road_id=road_id, lane_id=1, s=0.0, t=1.0)
        )
        dist = math.sqrt((r0.x - r1.x) ** 2 + (r0.y - r1.y) ** 2)
        assert dist == pytest.approx(1.0, abs=0.01)

    def test_lanelet2_and_opendrive_origins_are_close(self, map_manager):
        """Lanelet2 and OpenDRIVE share the same map area; positions should overlap."""
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        road_id = next(iter(map_manager.road_network.road_ids_to_object))

        ll2_carla = _lanelet2_to_carla(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        od_carla = _opendrive_to_carla(
            OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0)
        )

        # Both should be in the Nishishinjuku area (x roughly 81000–83000 in MGRS)
        assert abs(ll2_carla.x - od_carla.x) < 3000
        assert abs(ll2_carla.y - od_carla.y) < 3000


# ---------------------------------------------------------------------------
# TestRoundTripLanelet2 – Lanelet2Pose → CarlaWorldPose → Lanelet2Pose
# ---------------------------------------------------------------------------


class TestRoundTripLanelet2:
    def _ll2_carla_ll2_position_error(
        self, map_manager, lanelet_id: int, s: float, t: float
    ) -> float:
        """Return the Euclidean error (in CARLA space) for a round-trip."""
        original = Lanelet2Pose(lanelet_id=lanelet_id, s=s, t=t)
        carla = _lanelet2_to_carla(original)
        recovered = _carla_to_lanelet2(carla)
        recovered_carla = _lanelet2_to_carla(recovered)
        return math.sqrt(
            (carla.x - recovered_carla.x) ** 2 + (carla.y - recovered_carla.y) ** 2
        )

    def test_round_trip_on_centerline(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        error = self._ll2_carla_ll2_position_error(
            map_manager, lanelet_id, s=0.0, t=0.0
        )
        assert error < 1.0  # within 1 m

    def test_round_trip_with_lateral_offset(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        error = self._ll2_carla_ll2_position_error(
            map_manager, lanelet_id, s=0.0, t=0.5
        )
        assert error < 1.0


# ---------------------------------------------------------------------------
# TestOnLaneletStacked -- an overpass and the road beneath it (#1586)
# ---------------------------------------------------------------------------

#: A lanelet of the fixture map that runs over another, about 6.8 m above it.
_OVERPASS = 132
#: The lanelet beneath it.
_UNDERPASS = 552
#: How far below the overpass the road beneath it is, where they cross.
_CLEARANCE_M = 6.8


class TestOnLaneletStacked:
    def _over(self, dz: float) -> CarlaWorldPose:
        """The point halfway along the overpass, *dz* above it."""
        pose = to_carla_world(
            Lanelet2Pose(lanelet_id=_OVERPASS, s=lanelet_length(_OVERPASS) / 2)
        )
        return CarlaWorldPose(x=pose.x, y=pose.y, z=pose.z + dz, yaw=pose.yaw)

    def test_the_lanelets_are_stacked_there(self, map_manager):
        flat = self._over(0.0)
        assert on_lanelet(flat, _OVERPASS, by_height=False)
        assert on_lanelet(flat, _UNDERPASS, by_height=False)

    def test_a_point_on_the_overpass_is_not_on_the_road_beneath(self, map_manager):
        pose = self._over(0.0)
        assert to_lanelet2(pose).lanelet_id == _OVERPASS
        assert on_lanelet(pose, _OVERPASS)
        assert not on_lanelet(pose, _UNDERPASS)

    def test_a_point_on_the_road_beneath_is_not_on_the_overpass(self, map_manager):
        pose = self._over(-_CLEARANCE_M)
        assert to_lanelet2(pose).lanelet_id == _UNDERPASS
        assert not on_lanelet(pose, _OVERPASS)
        assert on_lanelet(pose, _UNDERPASS)

    def test_a_vehicle_off_its_road_by_a_little_is_still_on_it(self, map_manager):
        assert on_lanelet(self._over(1.0), _OVERPASS)
        assert on_lanelet(self._over(-_CLEARANCE_M + 1.0), _UNDERPASS)
        assert not on_lanelet(self._over(-_CLEARANCE_M + 1.0), _OVERPASS)

    def test_without_height_a_point_is_on_both(self, map_manager):
        pose = self._over(-_CLEARANCE_M)
        assert on_lanelet(pose, _OVERPASS, by_height=False)
        assert on_lanelet(pose, _UNDERPASS, by_height=False)

    def test_lanelets_crossing_on_one_level_both_hold_a_point(self, map_manager):
        # Two of a junction's lanelets, crossing: the height rules out only a
        # lanelet at another level.
        pose = to_carla_world(Lanelet2Pose(lanelet_id=294, s=lanelet_length(294) / 2))
        assert on_lanelet(pose, 294)
        assert on_lanelet(pose, 299)

    def test_every_lanelet_holds_its_own_midpoint(self, map_manager):
        for lanelet in map_manager.lanelet_map.laneletLayer:
            pose = to_carla_world(
                Lanelet2Pose(lanelet_id=lanelet.id, s=lanelet_length(lanelet.id) / 2)
            )
            assert on_lanelet(pose, lanelet.id), lanelet.id

    @pytest.mark.parametrize("t", [1.7, 1.75, 1.8])
    def test_a_point_on_the_deck_just_past_its_bound_is_on_the_deck(
        self, map_manager, t
    ):
        """Height decides before plan distance (#2678).

        Just past the overpass lanelet's bound the point is inside the outline
        of the road beneath -- nearer in plan -- but at the deck's height.
        """
        pose = to_carla_world(
            Lanelet2Pose(lanelet_id=_OVERPASS, s=lanelet_length(_OVERPASS) / 2, t=t)
        )
        assert on_lanelet(pose, _UNDERPASS, by_height=False)
        assert not on_lanelet(pose, _OVERPASS, by_height=False)
        assert to_lanelet2(pose).lanelet_id == _OVERPASS
        assert not on_lanelet(pose, _UNDERPASS)
        # The OpenDRIVE road read there is the deck's, not the one beneath.
        od = transform._carla_to_opendrive_bruteforce(pose, map_manager)
        assert abs(to_carla_world(od).z - pose.z) < 1.0

    def test_the_same_point_on_the_road_beneath_is_on_it(self, map_manager):
        deck = to_carla_world(
            Lanelet2Pose(lanelet_id=_OVERPASS, s=lanelet_length(_OVERPASS) / 2, t=1.7)
        )
        pose = CarlaWorldPose(x=deck.x, y=deck.y, z=deck.z - _CLEARANCE_M, yaw=deck.yaw)
        assert to_lanelet2(pose).lanelet_id == _UNDERPASS
        assert on_lanelet(pose, _UNDERPASS)


class TestBruteForceOpenDriveStacked:
    """The brute-force CARLA -> OpenDRIVE search weighs height first (#2678)."""

    @pytest.mark.parametrize(
        ("lanelet_id", "fraction"),
        [(3002002, f) for f in (0.1, 0.3, 0.5, 0.7, 0.9)] + [(552, 0.4)],
    )
    def test_a_point_reads_the_road_at_its_level(
        self, map_manager, lanelet_id, fraction
    ):
        pose = to_carla_world(
            Lanelet2Pose(lanelet_id=lanelet_id, s=fraction * lanelet_length(lanelet_id))
        )
        od = transform._carla_to_opendrive_bruteforce(pose, map_manager)
        assert abs(to_carla_world(od).z - pose.z) < 1.0, od.road_id

    def test_two_cars_on_the_road_beneath_are_measured(self, map_manager):
        from autoware_carla_scenario.coordinate.lane_distance import lane_separation

        length = lanelet_length(_UNDERPASS)
        follower = to_carla_world(Lanelet2Pose(lanelet_id=_UNDERPASS, s=0.3 * length))
        leader = to_carla_world(Lanelet2Pose(lanelet_id=_UNDERPASS, s=0.4 * length))
        separation = lane_separation(follower, leader)
        assert separation is not None
        assert separation == pytest.approx(0.1 * length, abs=0.5)


# ---------------------------------------------------------------------------
# TestProjectToCenterline – the foot of the perpendicular, not a vertex
# ---------------------------------------------------------------------------


class TestProjectToCenterline:
    """``_project_to_centerline`` projects onto the polyline's segments."""

    # An L: 100 m East, then 50 m North.
    _L = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 50.0, 0.0)]

    def test_a_point_between_far_apart_vertices(self):
        s, t, heading = _project_to_centerline(self._L, 37.5, 2.0)
        assert s == pytest.approx(37.5, abs=1e-12)
        assert t == pytest.approx(2.0, abs=1e-12)
        assert heading == pytest.approx(0.0, abs=1e-12)

    def test_right_of_the_line_is_negative(self):
        s, t, _heading = _project_to_centerline(self._L, 62.0, -1.5)
        assert s == pytest.approx(62.0, abs=1e-12)
        assert t == pytest.approx(-1.5, abs=1e-12)

    def test_near_a_corner_reads_the_segment_it_is_beside(self):
        # 1 m before the corner, inside it: the first segment, not the vertex.
        s, t, heading = _project_to_centerline(self._L, 99.0, 0.5)
        assert s == pytest.approx(99.0, abs=1e-12)
        assert t == pytest.approx(0.5, abs=1e-12)
        assert heading == pytest.approx(0.0, abs=1e-12)
        # 1 m after it: the second segment, its heading and its own t.
        s, t, heading = _project_to_centerline(self._L, 99.5, 1.0)
        assert s == pytest.approx(101.0, abs=1e-12)
        assert t == pytest.approx(0.5, abs=1e-12)
        assert heading == pytest.approx(math.pi / 2, abs=1e-12)

    def test_a_foot_on_a_vertex_belongs_to_the_segment_starting_there(self):
        # Outside the corner both segments' feet are the corner itself.
        s, t, heading = _project_to_centerline(self._L, 102.0, -2.0)
        assert s == pytest.approx(100.0, abs=1e-12)
        assert heading == pytest.approx(math.pi / 2, abs=1e-12)
        assert t == pytest.approx(-2.0, abs=1e-12)
        # A point on the vertex reads the same.
        s, t, heading = _project_to_centerline(self._L, 100.0, 0.0)
        assert (s, t) == (pytest.approx(100.0), pytest.approx(0.0))
        assert heading == pytest.approx(math.pi / 2, abs=1e-12)

    def test_past_the_ends_is_clamped(self):
        s, t, heading = _project_to_centerline(self._L, -3.0, 1.0)
        assert (s, t, heading) == (0.0, pytest.approx(1.0), pytest.approx(0.0))
        s, t, heading = _project_to_centerline(self._L, 101.0, 60.0)
        assert s == pytest.approx(150.0, abs=1e-12)
        assert t == pytest.approx(-1.0, abs=1e-12)
        assert heading == pytest.approx(math.pi / 2, abs=1e-12)

    def test_repeated_points_are_skipped(self):
        line = [
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
        ]
        s, t, heading = _project_to_centerline(line, 10.5, 4.0)
        assert s == pytest.approx(14.0, abs=1e-12)
        assert t == pytest.approx(-0.5, abs=1e-12)
        assert heading == pytest.approx(math.pi / 2, abs=1e-12)
        # The corner, through a zero-length segment, still starts the next one.
        s, _t, heading = _project_to_centerline(line, 11.0, -1.0)
        assert s == pytest.approx(10.0, abs=1e-12)
        assert heading == pytest.approx(math.pi / 2, abs=1e-12)

    def test_a_single_point(self):
        assert _project_to_centerline([(1.0, 2.0, 0.0)], 4.0, 5.0) == (
            0.0,
            3.0,
            0.0,
        )
        assert _project_to_centerline([(1.0, 2.0, 0.0)] * 3, 4.0, 1.0) == (
            0.0,
            -1.0,
            0.0,
        )


class TestToLanelet2ProjectsOntoThePolyline:
    """``to_lanelet2`` reads ``s`` and ``t`` off the polyline, not a vertex."""

    def test_a_point_mid_segment_on_the_map(self, map_manager):
        # The lanelet with the longest centreline segment, and its midpoint.
        def longest(lanelet) -> tuple[float, int]:
            pts = [(p.x, p.y) for p in lanelet.centerline]
            return max(
                (math.dist(a, b), i) for i, (a, b) in enumerate(zip(pts, pts[1:]))
            )

        lanelet = max(map_manager.lanelet_map.laneletLayer, key=longest)
        length, index = longest(lanelet)
        assert length > 20.0  # far enough apart for a vertex snap to show
        pts = [(p.x, p.y) for p in lanelet.centerline]
        s = sum(math.dist(a, b) for a, b in zip(pts[:index], pts[1 : index + 1]))
        s += length / 2

        pose = to_carla_world(Lanelet2Pose(lanelet_id=lanelet.id, s=s, t=0.4))
        recovered = to_lanelet2(pose)

        assert recovered.lanelet_id == lanelet.id
        assert recovered.s == pytest.approx(s, abs=1e-6)
        assert recovered.t == pytest.approx(0.4, abs=1e-6)
        assert recovered.heading == pytest.approx(0.0, abs=1e-9)

    def test_round_trip_on_every_centreline(self, map_manager):
        """to_carla_world(to_lanelet2(p)) is p for a point on a centreline."""
        for lanelet in map_manager.lanelet_map.laneletLayer:
            pts = [(p.x, p.y) for p in lanelet.centerline]
            total = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
            for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
                point = to_carla_world(
                    Lanelet2Pose(lanelet_id=lanelet.id, s=fraction * total)
                )
                back = to_carla_world(to_lanelet2(point))
                assert math.hypot(back.x - point.x, back.y - point.y) < 1e-6, (
                    lanelet.id,
                    fraction,
                )


class TestProjectOntoLaneletPastTheEnds:
    """``project_onto_lanelet`` reads ``t`` as ``to_lanelet2`` does (#1974).

    lanelet2's ``toArcCoordinates`` gives the distance to the end point past
    either end of the line, which is not a lateral offset at all.
    """

    def test_past_the_end_t_is_the_offset_from_the_end_segment(self, monkeypatch):
        import types

        import lanelet2.core

        from autoware_carla_scenario.coordinate import transform

        def line(id_: int, y: float) -> lanelet2.core.LineString3d:
            return lanelet2.core.LineString3d(
                id_,
                [
                    lanelet2.core.Point3d(10 * id_, 0.0, y, 0.0),
                    lanelet2.core.Point3d(10 * id_ + 1, 10.0, y, 0.0),
                ],
            )

        # Centreline (0, 0) -> (10, 0).
        lanelet = lanelet2.core.Lanelet(1, line(2, 1.0), line(3, -1.0))
        lanelet_map = lanelet2.core.LaneletMap()
        lanelet_map.add(lanelet)
        manager = types.SimpleNamespace(lanelet_map=lanelet_map, mgrs_offset=(0, 0))
        monkeypatch.setattr(
            transform.MapManager, "get_instance", staticmethod(lambda: manager)
        )

        # (10.5, -0.1) in the Lanelet2 frame; CARLA's y points the other way.
        pose = project_onto_lanelet(CarlaWorldPose(x=10.5, y=0.1, z=0.0), 1)
        assert pose.t == pytest.approx(-0.1, abs=1e-9)  # not -0.51
        assert pose.s == pytest.approx(10.0, abs=1e-9)  # clamped, as documented
        before = project_onto_lanelet(CarlaWorldPose(x=-2.0, y=-0.3, z=0.0), 1)
        assert (before.s, before.t) == (0.0, pytest.approx(0.3, abs=1e-9))

    def test_t_agrees_with_to_lanelet2_near_the_ends_of_the_map(self, map_manager):
        """Points inside lanelets near their corners, where the two parted."""
        ox, oy = map_manager.mgrs_offset
        checked = 0
        for lanelet in map_manager.lanelet_map.laneletLayer:
            centerline = lanelet.centerline
            middle = centerline[len(centerline) // 2]
            points = [(p.x, p.y, p.z) for p in centerline]
            for bound in (lanelet.leftBound, lanelet.rightBound):
                for corner in (bound[0], bound[len(bound) - 1]):
                    # 2 % of the way from the corner toward the middle: inside.
                    x = corner.x + (middle.x - corner.x) * 0.02
                    y = corner.y + (middle.y - corner.y) * 0.02
                    pose = CarlaWorldPose(x=x - ox, y=-(y - oy), z=0.0)
                    if not on_lanelet(pose, lanelet.id, by_height=False):
                        continue
                    projected = project_onto_lanelet(pose, lanelet.id)
                    s, t, _heading = _project_to_centerline(points, x, y)
                    assert projected.t == pytest.approx(t, abs=1e-6), lanelet.id
                    assert projected.s == pytest.approx(s, abs=1e-6), lanelet.id
                    checked += 1
        assert checked > 1000

    def test_lanelet_146(self, map_manager):
        """The worst case on the fixture map: -10.60 m, against -1.49 m."""
        lanelet = map_manager.lanelet_map.laneletLayer[146]
        ox, oy = map_manager.mgrs_offset
        middle = lanelet.centerline[len(lanelet.centerline) // 2]
        points = [(p.x, p.y, p.z) for p in lanelet.centerline]
        worst = 0.0
        for bound in (lanelet.leftBound, lanelet.rightBound):
            for corner in (bound[0], bound[len(bound) - 1]):
                x = corner.x + (middle.x - corner.x) * 0.02
                y = corner.y + (middle.y - corner.y) * 0.02
                pose = CarlaWorldPose(x=x - ox, y=-(y - oy), z=0.0)
                if not on_lanelet(pose, 146, by_height=False):
                    continue
                t = project_onto_lanelet(pose, 146).t
                assert t == pytest.approx(_project_to_centerline(points, x, y)[1])
                worst = max(worst, abs(t))
        assert 0.0 < worst < 3.0


# ---------------------------------------------------------------------------
# TestRoundTripOpenDrive – OpenDrivePose → CarlaWorldPose → OpenDrivePose
# ---------------------------------------------------------------------------


class TestRoundTripOpenDrive:
    def _od_carla_od_position_error(
        self, map_manager, road_id: str, s: float, t: float
    ) -> float:
        """Return the Euclidean error (in CARLA space) for a round-trip."""
        original = OpenDrivePose(road_id=road_id, lane_id=0, s=s, t=t)
        carla = _opendrive_to_carla(original)
        recovered = _carla_to_opendrive(carla)
        recovered_carla = _opendrive_to_carla(recovered)
        return math.sqrt(
            (carla.x - recovered_carla.x) ** 2 + (carla.y - recovered_carla.y) ** 2
        )

    def test_round_trip_on_reference_line(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        error = self._od_carla_od_position_error(map_manager, road_id, s=0.0, t=0.0)
        assert error < 1.0

    def test_round_trip_with_lateral_offset(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        error = self._od_carla_od_position_error(map_manager, road_id, s=0.0, t=-1.0)
        assert error < 1.0


# ---------------------------------------------------------------------------
# TestCrossSystem – Lanelet2 ↔ OpenDRIVE via CARLA intermediate
# ---------------------------------------------------------------------------


class TestCrossSystem:
    def test_a_road_is_not_a_lane(self, map_manager):
        """Neighbouring lanelets share one OpenDRIVE road.

        On this map lanelets 183 and 184 are two lanes of the same road, so a
        caller that resolved a lanelet to a road alone would make "NPC1 is on
        lanelet 183" true while NPC1 is still in the neighbouring lane -- the
        cut-in example would pass without the cut-in ever happening.  This is
        the coordinate-level fact behind that; that the conditions carry the
        lane through is pinned in ``test_composition_conditions.py``.
        """
        # s = 1 rather than 0: both lanelets start on the seam where roads 81
        # and 82 end and road 83 begins.
        address = to_opendrive(Lanelet2Pose(lanelet_id=183, s=1.0))
        neighbour = to_opendrive(Lanelet2Pose(lanelet_id=184, s=1.0))

        assert address.road_id == neighbour.road_id
        assert address.lane_id != neighbour.lane_id

    def test_lanelet2_to_opendrive_and_back(self, map_manager):
        """Lanelet2 → CARLA → OpenDRIVE → CARLA: position should be close."""
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        ll2_pose = Lanelet2Pose(lanelet_id=lanelet_id, s=0.0, t=0.0)

        carla_orig = _lanelet2_to_carla(ll2_pose)
        od_pose = _carla_to_opendrive(carla_orig)
        carla_recovered = _opendrive_to_carla(od_pose)

        dist = math.sqrt(
            (carla_orig.x - carla_recovered.x) ** 2
            + (carla_orig.y - carla_recovered.y) ** 2
        )
        # Allow up to 5 m – lanelet centerlines may not coincide with road ref lines
        assert dist < 5.0

    def test_opendrive_to_lanelet2_and_back(self, map_manager):
        """OpenDRIVE → CARLA → Lanelet2 → CARLA: position should be close."""
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        od_pose = OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0, t=0.0)

        carla_orig = _opendrive_to_carla(od_pose)
        ll2_pose = _carla_to_lanelet2(carla_orig)
        carla_recovered = _lanelet2_to_carla(ll2_pose)

        dist = math.sqrt(
            (carla_orig.x - carla_recovered.x) ** 2
            + (carla_orig.y - carla_recovered.y) ** 2
        )
        assert dist < 5.0


# ---------------------------------------------------------------------------
# TestPublicAPI – overloaded dispatch
# ---------------------------------------------------------------------------


class TestPublicAPI:
    def test_to_carla_world_from_lanelet2(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        result = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        assert isinstance(result, CarlaWorldPose)

    def test_to_carla_world_from_opendrive(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        result = to_carla_world(OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0))
        assert isinstance(result, CarlaWorldPose)

    def test_to_opendrive_from_carla(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        carla = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        result = to_opendrive(carla)
        assert isinstance(result, OpenDrivePose)

    def test_to_lanelet2_from_carla(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        carla = to_carla_world(OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0))
        result = to_lanelet2(carla)
        assert isinstance(result, Lanelet2Pose)

    def test_to_opendrive_from_lanelet2(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        result = to_opendrive(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))
        assert isinstance(result, OpenDrivePose)

    def test_to_lanelet2_from_opendrive(self, map_manager):
        road_id = next(iter(map_manager.road_network.road_ids_to_object))
        result = to_lanelet2(OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0))
        assert isinstance(result, Lanelet2Pose)

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            to_carla_world("invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TestToMapFrame – the frame Autoware's own map_loader produces
# ---------------------------------------------------------------------------


class TestToMapFrame:
    """A map-frame pose is the Lanelet2 frame, not the CARLA/XODR one.

    Autoware reads the same Lanelet2 file with the same projector, so the pose
    it is handed has to be expressed the way that file is -- offset and all.
    On nishishinjuku (MGRS) the offset is tens of kilometres, so a pose left in
    CARLA coordinates would land in a different part of Tokyo.
    """

    def test_a_lanelet_centerline_point_maps_back_onto_itself(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        centerline = map_manager.lanelet_map.laneletLayer[lanelet_id].centerline
        start = centerline[0]

        pose = to_map_frame(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))

        assert pose.position.x == pytest.approx(start.x, abs=1e-6)
        assert pose.position.y == pytest.approx(start.y, abs=1e-6)
        assert pose.position.z == pytest.approx(start.z, abs=1e-6)

    def test_the_offset_is_added_back(self, map_manager):
        lanelet_id = next(iter(map_manager.lanelet_map.laneletLayer)).id
        carla_pose = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=0.0))

        pose = to_map_frame(carla_pose)

        offset_x, offset_y = map_manager.mgrs_offset
        assert pose.position.x == pytest.approx(carla_pose.x + offset_x)
        assert pose.position.y == pytest.approx(-carla_pose.y + offset_y)
        assert pose.position.z == pytest.approx(carla_pose.z + map_manager.z_offset)
        # An MGRS map's own coordinates are far outside the town's extent.
        assert abs(pose.position.x) > _MAP_EXTENT_M

    def test_the_heading_flips_with_the_handedness(self, map_manager):
        pose = to_map_frame(CarlaWorldPose(x=0.0, y=0.0, z=0.0, yaw=90.0))

        # CARLA yaw +90 deg (clockwise from East) is -90 deg in the map frame.
        yaw = 2.0 * math.atan2(pose.rotation.z, pose.rotation.w)
        assert yaw == pytest.approx(-math.pi / 2)

    def test_pitch_and_roll_survive_the_conversion(self, map_manager):
        # A pose snapped onto a ramp carries pitch; dropping it would have
        # Autoware initialize localization in an attitude the vehicle is not in.
        flat = to_map_frame(CarlaWorldPose(x=0.0, y=0.0, z=0.0))
        tilted = to_map_frame(CarlaWorldPose(x=0.0, y=0.0, z=0.0, pitch=10.0, roll=5.0))
        assert tilted.rotation != flat.rotation


# ---------------------------------------------------------------------------
# TestZOffsetFromSpawnPoints
# ---------------------------------------------------------------------------


class TestZOffsetFromSpawnPoints:
    """The offset compares the Lanelet2 centerline with the road, not the spawn."""

    @staticmethod
    def _world(map_manager, road_below_lanelet2: float, spawn_above_road: float):
        from types import SimpleNamespace

        ox, oy = map_manager.mgrs_offset
        points = [
            ll.centerline[0]
            for _, ll in zip(range(20), map_manager.lanelet_map.laneletLayer)
        ]
        spawns = [
            SimpleNamespace(
                location=SimpleNamespace(
                    x=pt.x - ox,
                    y=-(pt.y - oy),
                    z=pt.z - road_below_lanelet2 + spawn_above_road,
                )
            )
            for pt in points
        ]

        class _Map:
            def get_spawn_points(self):
                return spawns

            def get_waypoint(self, location, project_to_road=True):
                road = SimpleNamespace(z=location.z - spawn_above_road)
                return SimpleNamespace(transform=SimpleNamespace(location=road))

        return SimpleNamespace(get_map=_Map)

    def test_a_spawn_point_held_above_the_road_does_not_shift_the_offset(
        self, map_manager
    ):
        # roadgen's cooked maps hold spawn points 4 m up: read as the road, they
        # put every pose handed to Autoware 4 m under it, and NDT, starting
        # there, settled where the ground it sees matches nothing in the map.
        world = self._world(map_manager, road_below_lanelet2=0.5, spawn_above_road=4.0)
        assert map_manager._z_offset_from_spawn_points(world) == pytest.approx(
            0.5, abs=0.05
        )

    def test_spawn_points_under_a_deck_do_not_shift_the_offset(self, map_manager):
        # #1874: a spawn point is matched to the lanelet nearest it in plan,
        # which where roads are stacked is the deck over it. With one in ten
        # spawn points on a road 7 m under the lanelet it is matched to, the
        # mean of them all moved the offset 0.7 m.
        world = self._world(map_manager, road_below_lanelet2=0.5, spawn_above_road=0.5)
        spawns = world.get_map().get_spawn_points()
        assert len(spawns) == 20
        for sp in spawns[::10]:
            sp.location.z -= 7.0
        assert map_manager._z_offset_from_spawn_points(world) == pytest.approx(
            0.5, abs=0.1
        )

    def test_spawn_points_split_evenly_between_levels_give_a_finite_offset(
        self, map_manager
    ):
        # Half the spawn points 7 m under their lanelet: the median of an even
        # count must not fall between the levels and leave nothing to average.
        world = self._world(map_manager, road_below_lanelet2=0.5, spawn_above_road=0.5)
        spawns = world.get_map().get_spawn_points()
        for sp in spawns[::2]:
            sp.location.z -= 7.0
        offset = map_manager._z_offset_from_spawn_points(world)
        assert offset is not None
        assert math.isfinite(offset)
        assert offset in (pytest.approx(0.5, abs=0.1), pytest.approx(7.5, abs=0.1))

    def test_without_a_road_the_spawn_point_is_used(self, map_manager):
        world = self._world(map_manager, road_below_lanelet2=0.0, spawn_above_road=0.0)
        world.get_map().__class__.get_waypoint = lambda self, *a, **k: None
        assert map_manager._z_offset_from_spawn_points(world) == pytest.approx(
            0.0, abs=0.05
        )


def test_the_reference_lines_kept_are_the_loaded_networks() -> None:
    """Kept per network, not per map name: a queue loads the next run's map
    into a new network, whose roads must not be measured against the last."""
    from types import SimpleNamespace

    import numpy as np

    from autoware_carla_scenario.coordinate import transform

    def network(length: float) -> SimpleNamespace:
        line = np.array([[0.0, 0.0], [length, 0.0]])
        short = np.array([[0.0, 0.0]])  # fewer than two vertices: left out
        return SimpleNamespace(
            road_ids_to_object={
                "1": SimpleNamespace(reference_line=line),
                "2": SimpleNamespace(reference_line=short),
            }
        )

    first, second = network(10.0), network(20.0)
    assert transform._road_arc_lengths(first, "1").tolist() == [0.0, 10.0]
    assert transform._ref_lines(first) is transform._ref_lines(first)
    assert transform._road_arc_lengths(second, "1").tolist() == [0.0, 20.0]
    assert transform._road_arc_lengths(second, "2").tolist() == [0.0]
    _network, roads, stacked, starts, _arcs = transform._ref_lines(second)
    assert [road[0] for road in roads] == ["1"] and starts == [0]
    assert stacked.shape == (2, 2)


# ---------------------------------------------------------------------------
# #2545: end-of-line headings, roads too short to sample
# ---------------------------------------------------------------------------


class TestTheHeadingAtTheEndOfALine:
    """A line ending on a repeated point reads its last real segment's
    heading there, not ``atan2(0, 0)`` (#2545, as relative_lane since #2367)."""

    def test_interpolate_at_the_end(self) -> None:
        points = [(0.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 10.0, 0.0)]
        x, y, _z, heading = transform._interpolate_at_s(points, 10.0)
        assert (x, y) == (0.0, 10.0)
        assert heading == pytest.approx(math.pi / 2)

    def test_a_reference_line_at_the_end(self) -> None:
        import numpy as np

        line = np.array([[0.0, 0.0], [0.0, 10.0], [0.0, 10.0]])
        arcs = transform._compute_arc_lengths_2d(line)
        assert transform._heading_at_s(line, arcs, 10.0) == pytest.approx(math.pi / 2)
        assert transform._heading_at_s(line, arcs, 99.0) == pytest.approx(math.pi / 2)

    def test_a_repeated_point_inside_is_read_as_before(self) -> None:
        points = [
            (0.0, 0.0, 0.0),
            (0.0, 10.0, 0.0),
            (0.0, 10.0, 0.0),
            (10.0, 10.0, 0.0),
        ]
        assert transform._interpolate_at_s(points, 10.0)[3] == pytest.approx(0.0)
        assert transform._interpolate_at_s(points, 5.0)[3] == pytest.approx(math.pi / 2)

    def test_a_line_starting_on_a_repeated_point(self) -> None:
        points = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-3.0, 0.0, 0.0)]
        assert transform._interpolate_at_s(points, 0.0)[3] == pytest.approx(math.pi)

    def test_one_distinct_point_reads_east(self) -> None:
        points = [(1.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
        assert transform._interpolate_at_s(points, 0.0)[3] == 0.0

    def test_a_lanelet_pose_at_its_end_lies_beside_it(self) -> None:
        """``t`` laid off the last real segment: (x=-0.5, y=-10) facing
        North (CARLA yaw -90), not (x=0, y=-10.5) facing East."""

        import autoware_lanelet2_extension_python.projection  # noqa: F401
        from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, getId

        def line(points):
            return LineString3d(getId(), [Point3d(getId(), *p) for p in points])

        lanelet = Lanelet(
            getId(),
            line([(-1, 0, 0), (-1, 10, 0), (-1, 10, 0)]),
            line([(1, 0, 0), (1, 10, 0), (1, 10, 0)]),
        )
        lanelet.centerline = line([(0, 0, 0), (0, 10, 0), (0, 10, 0)])
        lanelet_map = LaneletMap()
        lanelet_map.add(lanelet)
        saved = MapManager._instance
        MapManager.reset()
        mm = MapManager.get_instance()
        mm._lanelet_map = lanelet_map
        mm._mgrs_offset = (0.0, 0.0)
        mm._z_offset = 0.0
        try:
            placed = to_carla_world(Lanelet2Pose(lanelet.id, s=10.0, t=0.5))
        finally:
            mm._lanelet_map = None
            MapManager._instance = saved
        assert (placed.x, placed.y) == pytest.approx((-0.5, -10.0))
        assert placed.yaw == pytest.approx(-90.0)


#: A junction connecting road of the fixture too short for pyxodr to sample
#: (no reference-line points; 0.01 m), and where its <geometry> starts.
_UNSAMPLED_ROAD = "377"
_UNSAMPLED_START = (166.69169794612205, 207.489898838708, -1.385084921451405)


class TestRoadsTooShortToSample:
    """Read off the road's ``<geometry>`` rather than crashing (#2545)."""

    def test_to_carla_world_places_it_at_its_geometry(self, map_manager) -> None:
        x0, y0, hdg = _UNSAMPLED_START
        placed = to_carla_world(OpenDrivePose(_UNSAMPLED_ROAD, 1, s=0.0, t=1.0))
        assert placed.x == pytest.approx(x0 - math.sin(hdg))
        assert placed.y == pytest.approx(-(y0 + math.cos(hdg)))
        assert placed.yaw == pytest.approx(-math.degrees(hdg))
        assert math.isfinite(placed.z)

    def test_a_road_sampled_at_one_point_too(self, map_manager) -> None:
        placed = to_carla_world(OpenDrivePose("375", 1, s=0.05))
        assert math.isfinite(placed.x) and math.isfinite(placed.y)

    def test_project_onto_road_inverts_it(self, map_manager) -> None:
        from autoware_carla_scenario.coordinate.transform import project_onto_road

        pose = OpenDrivePose(_UNSAMPLED_ROAD, 1, s=0.005, t=1.5, heading=0.2)
        read = project_onto_road(to_carla_world(pose), _UNSAMPLED_ROAD)
        assert read.road_id == _UNSAMPLED_ROAD
        assert (read.s, read.t, read.heading) == pytest.approx((0.005, 1.5, 0.2))

    def test_a_road_with_no_geometry_names_itself(self) -> None:
        from types import SimpleNamespace

        import lxml.etree
        import numpy as np

        road = SimpleNamespace(
            reference_line=np.zeros((0, 2)),
            z_coordinates=np.zeros(0),
            road_xml=lxml.etree.fromstring('<road id="9" length="0.01"/>'),
        )
        with pytest.raises(ValueError, match="'9'"):
            transform._unsampled_road_start(road, "9")


# ---------------------------------------------------------------------------
# #2835: the Lanelet2 <-> CARLA offset follows the OpenDRIVE geoReference,
# non-finite poses are refused, and an off-road OpenDRIVE s is warned about
# ---------------------------------------------------------------------------


class TestDescriptorOriginAgainstGeoReference:
    """A descriptor origin off the geoReference no longer moves the Lanelet2 map.

    The offset was the descriptor origin forwarded through a projector
    anchored at it -- (0, 0) whatever the geoReference said -- so a
    ``LocalCartesianUTM`` origin 100 m north of the ``.xodr``'s placed every
    lanelet 100 m off in CARLA (#2835).
    """

    #: About 100 m north of the fixture's geoReference.
    NORTH = 0.0009

    @staticmethod
    def _map(
        directory: Path, dlat: float, projector_type: str = "LocalCartesianUTM"
    ) -> Path:
        import shutil

        directory.mkdir()
        map_path = directory / "lanelet2_map.osm"
        shutil.copyfile(OSM_PATH, map_path)
        lat, lon, _ = _parse_geo_reference(XODR_PATH.read_text(encoding="utf-8"))
        (directory / "map_projector_info.yaml").write_text(
            f"projector_type: {projector_type}\n"
            "vertical_datum: WGS84\n"
            "map_origin:\n"
            f"  latitude: {lat + dlat}\n"
            f"  longitude: {lon}\n"
            "  altitude: 0.0\n",
            encoding="utf-8",
        )
        return map_path

    @staticmethod
    def _read(map_path: Path):
        """``(offset, world pose of lanelet 187 at s=1, its road)`` on the map."""
        saved = MapManager._instance
        MapManager.reset()
        mm = MapManager.get_instance()
        try:
            mm.initialize(XODR_PATH, map_path)
            placed = to_carla_world(Lanelet2Pose(lanelet_id=187, s=1.0))
            return mm.mgrs_offset, placed, to_opendrive(placed).road_id
        finally:
            mm._lanelet_map = None
            mm._road_network = None
            mm._geo_origin = None
            mm._mgrs_offset = None
            MapManager._instance = saved

    @staticmethod
    def _warnings(caplog) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "WARNING" and "geoReference of" in r.getMessage()
        ]

    def test_an_agreeing_origin_gives_the_offset_it_always_did(self, tmp_path, caplog):
        with caplog.at_level("WARNING"):
            offset, _placed, road = self._read(self._map(tmp_path / "same", 0.0))
        assert offset == (0.0, 0.0)
        assert road == "85"
        assert self._warnings(caplog) == []

    def test_a_mismatched_origin_is_placed_by_the_geo_reference(self, tmp_path, caplog):
        _offset, agreeing, _road = self._read(self._map(tmp_path / "same", 0.0))
        caplog.clear()
        with caplog.at_level("WARNING"):
            offset, placed, road = self._read(self._map(tmp_path / "north", self.NORTH))
        # The geoReference, 99.8 m south of the anchor (and 1.3 m west: UTM
        # grid north is not true north there).
        assert offset == pytest.approx((-1.33, -99.83), abs=0.01)
        assert (placed.x, placed.y, placed.yaw) == pytest.approx(
            (agreeing.x, agreeing.y, agreeing.yaw), abs=1e-6
        )
        assert road == "85"
        # UTM at any origin is one grid, translated: the offset is exact, so
        # nothing is left to warn about.
        assert self._warnings(caplog) == []

    @pytest.mark.parametrize("projector_type", ["LocalCartesian", "TransverseMercator"])
    def test_a_tangent_plane_s_mismatch_is_warned_about_once(
        self, tmp_path, caplog, projector_type
    ):
        # Anchored at the descriptor's origin, the plane is turned against the
        # one at the geoReference, which the offset cannot take up.
        with caplog.at_level("WARNING"):
            offset, _placed, _road = self._read(
                self._map(tmp_path / "north", self.NORTH, projector_type)
            )
        assert math.hypot(*offset) == pytest.approx(99.8, abs=0.1)
        warned = self._warnings(caplog)
        assert len(warned) == 1
        assert "m apart" in warned[0]
        assert "nishishinjuku_carla.xodr" in warned[0]
        assert "cannot take that up" in warned[0]

    def test_an_mgrs_map_origin_is_not_warned_about(self, tmp_path, caplog):
        # MGRS ignores the origin: whatever the descriptor says, the map is
        # where the geoReference says.
        with caplog.at_level("WARNING"):
            offset, _placed, road = self._read(
                self._map(tmp_path / "north", self.NORTH, "MGRS")
            )
        # The converter's MGRS offset, (81655.73, 50137.43) in grid 54SUE.
        assert offset == pytest.approx((81655.73, 50137.43), abs=1e-3)
        assert road == "85"
        assert self._warnings(caplog) == []

    def test_the_z_offset_cache_key(self):
        """Unchanged for a map whose origins agree; different where the
        offset now follows a geoReference the old one ignored."""
        from autoware_carla_scenario.coordinate.map_manager import (
            _z_offset_projection,
        )

        anchor = (35.0, 139.0, 40.0)
        old = f"utm {35.0!r} {139.0!r} {40.0!r}"
        assert _z_offset_projection("utm", anchor, (0.0, 0.0), (0.0, 0.0)) == old
        mismatched = _z_offset_projection("utm", anchor, (-1.33, -99.83), (0.0, 0.0))
        assert mismatched != old
        assert mismatched.startswith(old)


class TestNonFinitePosesAreRefused:
    """A NaN or infinite coordinate names no point (#2835)."""

    @pytest.mark.parametrize(
        "pose",
        [
            OpenDrivePose("82", -1, s=math.nan),
            OpenDrivePose("82", -1, s=math.inf),
            OpenDrivePose("82", -1, s=1.0, t=math.nan),
            OpenDrivePose("82", -1, s=1.0, heading=-math.inf),
            Lanelet2Pose(187, 1.0, t=math.nan),
            Lanelet2Pose(187, math.inf),
            Lanelet2Pose(187, 1.0, heading=math.nan),
        ],
    )
    def test_a_non_finite_frenet_pose(self, map_manager, pose):
        with pytest.raises(ValueError, match="a coordinate has to be finite"):
            to_carla_world(pose)

    @pytest.mark.parametrize(
        "pose",
        [
            CarlaWorldPose(math.nan, 0.0, 0.0),
            CarlaWorldPose(0.0, math.inf, 0.0),
            # A NaN yaw came back as a NaN heading, which to_carla_world
            # refused (#2909).
            CarlaWorldPose(0.0, 0.0, 0.0, yaw=math.nan),
            CarlaWorldPose(0.0, 0.0, 0.0, yaw=-math.inf),
        ],
    )
    def test_a_non_finite_world_pose(self, map_manager, pose):
        for convert in (
            to_lanelet2,
            to_opendrive,
            lambda p: transform._carla_to_opendrive_bruteforce(p, map_manager),
            lambda p: project_onto_lanelet(p, 187),
            lambda p: transform.project_onto_road(p, "82"),
        ):
            with pytest.raises(ValueError, match="a coordinate has to be finite"):
                convert(pose)

    def test_a_nan_lanelet_s_says_so_as_before(self, map_manager):
        with pytest.raises(ValueError, match="s is NaN on lanelet 187"):
            to_carla_world(Lanelet2Pose(187, math.nan))


class TestAnOffRoadOpenDriveS:
    """An ``s`` off its road is clamped with a warning, as a lanelet's is (#2835)."""

    @pytest.fixture
    def fresh_warnings(self):
        transform._clear_clamped_s_warnings()
        yield
        transform._clear_clamped_s_warnings()

    @staticmethod
    def _length(map_manager) -> float:
        road = map_manager.road_network.road_ids_to_object["82"]
        return max(
            transform._xml_length(road),
            float(transform._road_arc_lengths(map_manager.road_network, "82")[-1]),
        )

    @staticmethod
    def _warned(caplog) -> int:
        return sum(
            "is not on OpenDRIVE road 82" in r.getMessage() for r in caplog.records
        )

    @pytest.mark.parametrize("s, end", [(1e9, "end"), (-5.0, "start")])
    def test_it_is_clamped_with_a_warning(
        self, map_manager, fresh_warnings, caplog, s, end
    ):
        at_end = to_carla_world(
            OpenDrivePose(
                "82", -1, s=self._length(map_manager) if end == "end" else 0.0
            )
        )
        with caplog.at_level("WARNING"):
            clamped = to_carla_world(OpenDrivePose("82", -1, s=s))
        assert (clamped.x, clamped.y) == pytest.approx((at_end.x, at_end.y))
        assert self._warned(caplog) == 1
        assert f"clamped onto its {end}" in caplog.text

    def test_once_a_run_and_never_on_the_road(
        self, map_manager, fresh_warnings, caplog
    ):
        length = self._length(map_manager)
        with caplog.at_level("WARNING"):
            for s in (0.0, length / 2, length):
                to_carla_world(OpenDrivePose("82", -1, s=s))
            assert self._warned(caplog) == 0
            for _ in range(3):
                to_carla_world(OpenDrivePose("82", -1, s=length + 10.0))
            assert self._warned(caplog) == 1
            transform._clear_clamped_s_warnings()
            to_carla_world(OpenDrivePose("82", -1, s=length + 10.0))
            assert self._warned(caplog) == 2


class TestOpenDriveProjectsOntoTheReferenceLine:
    """CARLA -> OpenDRIVE reads ``s`` at the foot of the perpendicular (#2835).

    It snapped ``s`` to the nearest reference-line vertex and measured ``t``
    against the segment leaving it: an outer lane centre came back 2.5 cm off
    at the median.
    """

    def test_a_point_between_two_vertices(self, map_manager):
        arcs = transform._road_arc_lengths(map_manager.road_network, "85")
        middle = len(arcs) // 2
        s = float(arcs[middle] + arcs[middle + 1]) / 2.0
        # Inside road 85 (lane 1): its right side, t < 0, is road 77's lane.
        placed = to_carla_world(OpenDrivePose("85", 1, s=s, t=1.5))
        for read in (
            transform.project_onto_road(placed, "85"),
            transform._carla_to_opendrive_bruteforce(placed, map_manager),
        ):
            assert read.road_id == "85"
            assert (read.s, read.t) == pytest.approx((s, 1.5), abs=1e-9)

    def test_every_road_s_outer_lane_centre_round_trips(self, map_manager):
        import numpy as np

        errors = []
        for road_id, road in map_manager.road_network.road_ids_to_object.items():
            if len(road.reference_line) < 2:
                continue
            s = (
                float(
                    transform._road_arc_lengths(map_manager.road_network, road_id)[-1]
                )
                / 2
            )
            for left in (True, False):
                edges = transform._lane_edges(road, s, left)
                if not edges:
                    continue
                inner = edges[-2][1] if len(edges) > 1 else 0.0
                lane_id, outer = edges[-1]
                t = (
                    transform._lane_offset_at_s(road, s)
                    + (1.0 if left else -1.0) * (inner + outer) / 2.0
                )
                placed = to_carla_world(OpenDrivePose(road_id, lane_id, s=s, t=t))
                back = to_carla_world(transform.project_onto_road(placed, road_id))
                errors.append(math.hypot(back.x - placed.x, back.y - placed.y))
        assert len(errors) > 500
        # Exact but where |t| exceeds the line's radius of curvature, which a
        # point can then be nearer another stretch of.
        assert float(np.median(errors)) < 1e-6
        assert float(np.percentile(errors, 99)) < 1e-3


class TestMoreLaneletsThanCandidatesAtAPoint:
    """Where more lanelets than _STACKED_CANDIDATES hold a point -- a large
    junction's, all at distance 0 -- the one the pose's heading picks is read,
    not one of whichever came back nearest (#2909)."""

    def test_every_heading_reads_its_own_lanelet(self) -> None:
        from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d, getId

        count = transform._STACKED_CANDIDATES + 4

        def side(heading: float, off: float) -> LineString3d:
            return LineString3d(
                getId(),
                [
                    Point3d(
                        getId(),
                        s * math.cos(heading) - off * math.sin(heading),
                        s * math.sin(heading) + off * math.cos(heading),
                        0.0,
                    )
                    for s in (-20.0, 0.0, 20.0)
                ],
            )

        lanelet_map = LaneletMap()
        ids = []
        for k in range(count):
            heading = 2.0 * math.pi * k / count
            lanelet = Lanelet(getId(), side(heading, 1.75), side(heading, -1.75))
            lanelet_map.add(lanelet)
            ids.append(lanelet.id)
        saved = MapManager._instance
        MapManager.reset()
        mm = MapManager.get_instance()
        mm._lanelet_map = lanelet_map
        mm._mgrs_offset = (0.0, 0.0)
        mm._z_offset = 0.0
        try:
            read = [
                to_lanelet2(
                    CarlaWorldPose(
                        0.0, 0.0, 0.0, yaw=-math.degrees(2.0 * math.pi * k / count)
                    )
                ).lanelet_id
                for k in range(count)
            ]
        finally:
            mm._lanelet_map = None
            MapManager._instance = saved
        assert read == ids
