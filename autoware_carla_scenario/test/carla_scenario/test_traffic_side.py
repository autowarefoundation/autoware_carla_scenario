"""The one model of a side named by the traffic (#3783)."""

from __future__ import annotations

from typing import Optional, get_args

import pytest

from autoware_carla_scenario.authoring.registry import FieldSpec
from autoware_carla_scenario.route.model import (
    KERB_SIDE,
    OPPOSITE_SIDE,
    PLACEMENT_SIDE_ALIASES,
    PLACEMENT_SIDES,
    SIDES,
    TRAFFIC_NAMES,
    TRAFFIC_SIDES,
    by_traffic,
    parse_placement_side,
    side_by_traffic,
)
from autoware_carla_scenario.traffic_side import (
    PLACEMENT_NAMES,
    PLACEMENT_WORDS,
    ROUTE_WORDS,
    PlacementSide,
    Side,
    SideByTraffic,
    TrafficSide,
)
from autoware_carla_scenario.utils.turn_indicator import (
    RequestedIndicator,
    TurnIndicatorState,
    on_map,
)


class TestTrafficSide:
    def test_opendrive_rules(self) -> None:
        assert TrafficSide.from_opendrive_rule("RHT") is TrafficSide.LEFT
        assert TrafficSide.from_opendrive_rule("LHT") is TrafficSide.RIGHT

    @pytest.mark.parametrize("rule", ["rht", "lht", "", " RHT", "XHT"])
    def test_other_rules_are_refused(self, rule: str) -> None:
        with pytest.raises(ValueError, match="traffic_rule must be 'RHT' or 'LHT'"):
            TrafficSide.from_opendrive_rule(rule)

    def test_of_reads_the_map_words(self) -> None:
        assert TrafficSide.of("left") is TrafficSide.LEFT
        assert TrafficSide.of("right") is TrafficSide.RIGHT
        assert TrafficSide.of(TrafficSide.RIGHT) is TrafficSide.RIGHT
        with pytest.raises(ValueError, match="traffic side must be"):
            TrafficSide.of("kerb")

    def test_side_and_other(self) -> None:
        assert (TrafficSide.LEFT.side, TrafficSide.LEFT.other) == ("left", "right")
        assert (TrafficSide.RIGHT.side, TrafficSide.RIGHT.other) == ("right", "left")


class TestResolve:
    @pytest.mark.parametrize(
        ("side", "traffic", "expected"),
        [
            # Right-hand traffic: opposite traffic keeps to the left.
            (SideByTraffic.KERB, TrafficSide.LEFT, "right"),
            (SideByTraffic.OFFSIDE, TrafficSide.LEFT, "left"),
            # Left-hand traffic.
            (SideByTraffic.KERB, TrafficSide.RIGHT, "left"),
            (SideByTraffic.OFFSIDE, TrafficSide.RIGHT, "right"),
        ],
    )
    def test_resolve(
        self, side: SideByTraffic, traffic: TrafficSide, expected: str
    ) -> None:
        assert side.resolve(traffic) == expected
        assert side.resolve(traffic.value) == expected

    def test_the_issue_example(self) -> None:
        side = SideByTraffic.parse("offside", where="ego_stops[0].side")
        assert side is SideByTraffic.OFFSIDE
        assert side.resolve(TrafficSide.from_opendrive_rule("LHT")) == "right"

    def test_resolve_refuses_no_traffic_side(self) -> None:
        with pytest.raises(ValueError, match="traffic side must be"):
            SideByTraffic.KERB.resolve("up")

    def test_on_map_asks_and_names_where(self) -> None:
        asked: list[bool] = []

        def traffic() -> Optional[str]:
            asked.append(True)
            return "right"

        assert SideByTraffic.KERB.on_map(traffic, "here") == "left"
        assert asked == [True]
        with pytest.raises(
            ValueError,
            match="^here names a side by the traffic, and the map does not tell",
        ):
            SideByTraffic.OFFSIDE.on_map(lambda: None, "here")

    def test_sides_are_the_literal(self) -> None:
        assert get_args(Side) == SIDES


class TestParse:
    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ("kerb", SideByTraffic.KERB),
            ("opposite", SideByTraffic.OFFSIDE),
            ("offside", SideByTraffic.OFFSIDE),
            (" offside ", SideByTraffic.OFFSIDE),
        ],
    )
    def test_placement_words(self, word: str, expected: SideByTraffic) -> None:
        assert SideByTraffic.parse(word, "side", PLACEMENT_WORDS) is expected

    @pytest.mark.parametrize(
        ("word", "expected"),
        [("kerb", SideByTraffic.KERB), ("offside", SideByTraffic.OFFSIDE)],
    )
    def test_route_words(self, word: str, expected: SideByTraffic) -> None:
        assert SideByTraffic.parse(word, "turn") is expected
        assert SideByTraffic.parse(word, "turn", ROUTE_WORDS) is expected

    def test_opposite_is_no_route_word(self) -> None:
        # In a route search ``opposite`` is a junction approach.
        with pytest.raises(
            ValueError, match=r"^turn must be one of \['kerb', 'offside'\]"
        ):
            SideByTraffic.parse("opposite", "turn")

    @pytest.mark.parametrize("value", ["KERB", "left", "", None, 1])
    def test_other_values_are_refused(self, value: object) -> None:
        with pytest.raises(ValueError, match="^side must be one of"):
            SideByTraffic.parse(value, "side", PLACEMENT_WORDS)


class TestDocumentSpellings:
    """The document spellings are unchanged, and derived from the model."""

    def test_placement_spellings(self) -> None:
        assert (KERB_SIDE, OPPOSITE_SIDE) == ("kerb", "opposite")
        assert TRAFFIC_SIDES == ("kerb", "opposite")
        assert PLACEMENT_SIDES == ("left", "right", "kerb", "opposite")
        assert get_args(PlacementSide) == PLACEMENT_SIDES
        assert dict(PLACEMENT_SIDE_ALIASES) == {"offside": "opposite"}
        assert set(PLACEMENT_NAMES.values()) == set(TRAFFIC_SIDES)

    def test_route_spellings(self) -> None:
        assert dict(TRAFFIC_NAMES) == {"kerb": "kerb", "offside": "opposite"}

    @pytest.mark.parametrize("word", ["kerb", "opposite", "offside"])
    def test_a_parsed_placement_is_its_canonical_word(self, word: str) -> None:
        parsed = parse_placement_side("side", word)
        assert parsed == PLACEMENT_NAMES[PLACEMENT_WORDS[word]]

    def test_indicator_members(self) -> None:
        for member in SideByTraffic:
            assert RequestedIndicator[member.name].name == member.name


class TestAdapters:
    """The older helpers answer as the model does."""

    @pytest.mark.parametrize("traffic", ["left", "right"])
    def test_side_by_traffic(self, traffic: str) -> None:
        assert side_by_traffic("kerb", traffic) == SideByTraffic.KERB.resolve(traffic)
        assert side_by_traffic("opposite", traffic) == SideByTraffic.OFFSIDE.resolve(
            traffic
        )

    @pytest.mark.parametrize("traffic", ["left", "right"])
    @pytest.mark.parametrize("word", ["kerb", "offside"])
    def test_by_traffic(self, word: str, traffic: str) -> None:
        assert by_traffic(word, lambda: traffic) == ROUTE_WORDS[word].resolve(traffic)

    def test_by_traffic_leaves_other_names(self) -> None:
        def unasked() -> Optional[str]:
            raise AssertionError("asked")

        for name in ("left", "right", "opposite", "straight", "any"):
            assert by_traffic(name, unasked) == name

    @pytest.mark.parametrize(
        ("requested", "traffic", "expected"),
        [
            (RequestedIndicator.KERB, "left", TurnIndicatorState.RIGHT),
            (RequestedIndicator.KERB, "right", TurnIndicatorState.LEFT),
            (RequestedIndicator.OFFSIDE, "left", TurnIndicatorState.LEFT),
            (RequestedIndicator.OFFSIDE, "right", TurnIndicatorState.RIGHT),
        ],
    )
    def test_turn_indicators(
        self,
        requested: RequestedIndicator,
        traffic: str,
        expected: TurnIndicatorState,
    ) -> None:
        assert on_map(requested, lambda: traffic) is expected


class TestParsePlacementSide:
    """``route.model.parse_placement_side`` wraps ``SideByTraffic.parse``
    and answers as it did before: the same values, the same refusals."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("left", "left"),
            ("right", "right"),
            (" left ", "left"),
            ("kerb", "kerb"),
            ("opposite", "opposite"),
            ("offside", "opposite"),
            (" offside", "opposite"),
            ("kerb\n", "kerb"),
        ],
    )
    def test_values(self, value: str, expected: str) -> None:
        assert parse_placement_side("side", value) == expected

    @pytest.mark.parametrize(
        "value", ["Left", "KERB", "OFFSIDE", "", "verge", None, 1, True, ["kerb"]]
    )
    def test_refusals_list_the_placement_sides(self, value: object) -> None:
        with pytest.raises(ValueError) as refused:
            parse_placement_side("ego_stops[0].side", value)
        assert str(refused.value) == (
            "ego_stops[0].side must be one of "
            f"['left', 'right', 'kerb', 'opposite'], got {value!r}"
        )
        assert refused.value.__cause__ is None


class TestLenientRule:
    """The readers that survey a map read any rule but ``LHT`` as
    right-hand traffic, as they did before they used ``TrafficSide``."""

    @pytest.mark.parametrize(
        ("rule", "expected"),
        [
            ("LHT", TrafficSide.RIGHT),
            ("RHT", TrafficSide.LEFT),
            (None, TrafficSide.LEFT),
            ("", TrafficSide.LEFT),
            ("lht", TrafficSide.LEFT),
            (" LHT", TrafficSide.LEFT),
            ("XHT", TrafficSide.LEFT),
        ],
    )
    def test_from_opendrive_rule_lenient(
        self, rule: Optional[str], expected: TrafficSide
    ) -> None:
        assert TrafficSide.from_opendrive_rule_lenient(rule) is expected

    @pytest.mark.parametrize(
        ("attributes", "forward_lanes"),
        [
            ({}, (-1,)),
            ({"rule": "RHT"}, (-1,)),
            ({"rule": "LHT"}, (1,)),
            # Neither stripped nor upper-cased, as before: right-hand.
            ({"rule": "lht"}, (-1,)),
            ({"rule": " LHT "}, (-1,)),
            ({"rule": "XHT"}, (-1,)),
        ],
    )
    def test_light_lanes_forward(
        self, attributes: dict[str, str], forward_lanes: tuple[int, ...]
    ) -> None:
        from types import SimpleNamespace
        from typing import cast

        from autoware_carla_scenario.maps.road_network import OpenDriveRoad
        from autoware_carla_scenario.utils.light_lanes import _forward

        # A stand-in road: _forward reads only its XML element's attributes.
        road = cast(OpenDriveRoad, SimpleNamespace(xml=attributes))
        forward = tuple(lane for lane in (-1, 1) if _forward(road, lane))
        assert forward == forward_lanes

    @pytest.mark.parametrize(
        ("rule", "left"),
        [
            ("", False),
            (' rule="RHT"', False),
            (' rule="LHT"', True),
            # Stripped and upper-cased, as before.
            (' rule="lht"', True),
            (' rule=" lht "', True),
            (' rule="XHT"', False),
            (' rule=""', False),
        ],
    )
    def test_sumo_network_rule(self, rule: str, left: bool) -> None:
        from autoware_carla_scenario.traffic.sumo.network import _drives_on_the_left

        opendrive = (
            f'<OpenDRIVE><road id="1" junction="-1"{rule}><lanes>'
            '<laneSection s="0"><left><lane id="1" type="driving"/></left>'
            '<center><lane id="0" type="none"/></center>'
            "</laneSection></lanes></road></OpenDRIVE>"
        )
        assert _drives_on_the_left(opendrive) is left


class TestPlacementSideSelects:
    """Every select of a placement's side takes ``offside`` for
    ``opposite`` (#3783), and the editor schema says so."""

    @staticmethod
    def _side_fields() -> list[tuple[str, FieldSpec]]:
        from autoware_carla_scenario.authoring import registry

        fields: list[tuple[str, FieldSpec]] = []
        for type_id in ("construction_zone", "urban_construction_zone"):
            spec = registry.get_action_spec(type_id)
            assert spec is not None
            fields += [(type_id, f) for f in spec.fields if f.name == "side"]
        adjacent = registry.get_binding_spec("adjacent")
        assert adjacent is not None
        fields += [("adjacent", f) for f in adjacent.fields if f.name == "side"]
        return fields

    def test_the_opposite_option_has_offside(self) -> None:
        fields = self._side_fields()
        assert len(fields) == 3
        for where, field in fields:
            options = {o.value: o.aliases for o in field.options}
            assert options["opposite"] == ("offside",), where
            assert all(
                not aliases for value, aliases in options.items() if value != "opposite"
            ), where

    def test_the_editor_schema_carries_the_alias(self) -> None:
        from autoware_carla_scenario.authoring.editor_schema import editor_schema

        schema = editor_schema()
        spec = next(a for a in schema["actions"] if a["type_id"] == "construction_zone")
        side = next(f for f in spec["fields"] if f["name"] == "side")
        assert {o["value"]: o.get("aliases") for o in side["options"]} == {
            "right": None,
            "left": None,
            "kerb": None,
            "opposite": ["offside"],
        }
