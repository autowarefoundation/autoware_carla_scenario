# SPDX-License-Identifier: Apache-2.0
"""The turn indicators: when the signalling rules light one, and when not."""

from __future__ import annotations

import math

import numpy as np
import pytest
from carla_driver_interface.driver import TurnIndicator

from stl_driver.config import STLDriverConfig
from stl_driver.policy import EgoPolicy
from stl_driver.rules import Rule, build_signalling_rules
from stl_driver.ruleset import RuleSet
from stl_driver.signalling import (
    SCol,
    Signalling,
    choose_indicator,
    indicator_command,
    swing_ahead_deg,
)
from stl_driver.signals import column
from tests.test_policy import context

CONFIG = STLDriverConfig()
RULES = RuleSet(build_signalling_rules(CONFIG))
SIGNALLING = CONFIG.signalling


def turn_route(
    straight_m: float, angle_deg: float, radius_m: float = 10.0, *, behind_m: float = 5.0
) -> np.ndarray:
    """A route along the rig's x axis that turns ``angle_deg`` (left positive)
    after ``straight_m``, on an arc of ``radius_m``, then runs on 60 m."""
    points = [[x, 0.0, 0.0] for x in np.arange(-behind_m, straight_m, 1.0)]
    sign = 1.0 if angle_deg >= 0.0 else -1.0
    sweep = math.radians(abs(angle_deg))
    centre = np.array([straight_m, sign * radius_m])
    for a in np.linspace(0.0, sweep, 30):
        points.append(
            [centre[0] + radius_m * math.sin(a), centre[1] - sign * radius_m * math.cos(a), 0.0]
        )
    end = np.array(points[-1][:2])
    heading = sign * sweep
    for d in np.arange(1.0, 60.0, 1.0):
        points.append([end[0] + d * math.cos(heading), end[1] + d * math.sin(heading), 0.0])
    return np.asarray(points)


def choose(route: np.ndarray, lit: TurnIndicator = TurnIndicator.DISABLE) -> TurnIndicator:
    return choose_indicator(RULES, route, lit, SIGNALLING)[0]


def test_a_straight_route_is_not_signalled():
    assert choose(turn_route(200.0, 0.0)) == TurnIndicator.DISABLE


@pytest.mark.parametrize(
    ("angle", "expected"),
    [(90.0, TurnIndicator.ENABLE_LEFT), (-90.0, TurnIndicator.ENABLE_RIGHT)],
)
def test_a_turn_30_m_ahead_is_signalled_towards_its_side(angle, expected):
    assert choose(turn_route(30.0, angle)) == expected


def test_a_turn_far_ahead_is_not_signalled_yet():
    assert choose(turn_route(80.0, -90.0)) == TurnIndicator.DISABLE


def test_a_gentle_bend_is_not_signalled():
    assert choose(turn_route(10.0, -25.0, radius_m=60.0)) == TurnIndicator.DISABLE


def test_a_lit_indicator_stays_lit_round_the_corner_and_goes_out_after():
    # Part way round: 25 deg of a right turn left ahead, under `on_deg`.
    partway = turn_route(0.0, -25.0, behind_m=0.0)
    assert choose(partway, TurnIndicator.ENABLE_RIGHT) == TurnIndicator.ENABLE_RIGHT
    # The same swing does not light an indicator that is out.
    assert choose(partway, TurnIndicator.DISABLE) == TurnIndicator.DISABLE
    # Round the corner: nothing left ahead, so it goes out.
    assert choose(turn_route(200.0, 0.0), TurnIndicator.ENABLE_RIGHT) == TurnIndicator.DISABLE


def test_the_swing_is_measured_from_the_ego_and_held_past_the_route_end():
    swing = swing_ahead_deg(turn_route(5.0, 90.0)[:40], SIGNALLING)
    assert swing.shape == (SIGNALLING.n_samples,)
    assert swing[0] == pytest.approx(0.0, abs=1e-6)
    assert swing[-1] == pytest.approx(swing.max())
    assert swing.max() > 45.0


def test_only_a_change_is_commanded():
    on = TurnIndicator.ENABLE_LEFT
    assert indicator_command(on, TurnIndicator.DISABLE) == on
    assert indicator_command(on, on) == TurnIndicator.NO_COMMAND
    assert indicator_command(TurnIndicator.DISABLE, on) == TurnIndicator.DISABLE


def test_the_policy_signals_a_turn_once_and_reports_why():
    policy = EgoPolicy()
    ctx = context(route=turn_route(25.0, -90.0), uuid="turn")
    first = policy.drive(ctx)
    assert first.turn_indicator == TurnIndicator.ENABLE_RIGHT
    assert first.debug_scalars["turn_indicator"] == float(TurnIndicator.ENABLE_RIGHT)
    assert first.debug_scalars["stl_signal_enable_right"] > 0.0
    assert first.debug_scalars["stl_signal_disable"] < 0.0
    # Held by the runtime, so not sent again.
    assert policy.drive(ctx).turn_indicator == TurnIndicator.NO_COMMAND


def test_the_policy_says_nothing_on_a_straight_road():
    policy = EgoPolicy()
    result = policy.drive(context(route=turn_route(200.0, 0.0), uuid="straight"))
    assert result.turn_indicator == TurnIndicator.NO_COMMAND


def test_the_signalling_rules_can_be_replaced():
    # A specification that always signals left, whatever the route.
    always_left = RuleSet(
        (
            Rule(
                "always_left",
                column("indicate_left", SCol.INDICATE_LEFT) > 0.0,
                weight=1.0,
                margin=1.0,
            ),
        )
    )
    policy = EgoPolicy(signalling_rules=always_left)
    result = policy.drive(context(route=turn_route(200.0, 0.0), uuid="left"))
    assert result.turn_indicator == TurnIndicator.ENABLE_LEFT


@pytest.mark.parametrize(
    "kwargs",
    [{"lookahead_m": 0.0}, {"sample_m": -1.0}, {"on_deg": 10.0, "off_deg": 20.0}],
)
def test_inconsistent_signalling_constants_are_refused(kwargs):
    with pytest.raises(ValueError):
        Signalling(**kwargs)
