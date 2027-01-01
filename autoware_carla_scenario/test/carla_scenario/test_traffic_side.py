"""The one model of a side named by the traffic (#3783)."""

from __future__ import annotations

from typing import Optional, get_args

import pytest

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
