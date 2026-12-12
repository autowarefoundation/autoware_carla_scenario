"""The scenario-writing skill's condition patterns do what they say (#3384).

``scenario-patterns.md`` is installed into coding agents by ``scenario-agent``
and copied into the scenarios they write. The patterns here are executed as
the skill file has them -- the code block is read from the markdown, not
copied into the test -- so the reference and this test cannot drift apart.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import pytest

import autoware_carla_scenario
from autoware_carla_scenario import BaseCondition, ScenarioResult

_PATTERNS = (
    Path(autoware_carla_scenario.__file__).resolve().parent
    / "agent"
    / "skills"
    / "scenario-writing"
    / "references"
    / "scenario-patterns.md"
)


def _pattern_code(heading: str) -> str:
    """The first Python block under the ``###`` *heading* of the skill file."""
    text = _PATTERNS.read_text(encoding="utf-8")
    match = re.search(
        rf"^### {re.escape(heading)}\n.*?^```python\n(.*?)^```",
        text,
        re.S | re.M,
    )
    assert match is not None, f"no Python block under '### {heading}'"
    return match.group(1)


class _Scenario:
    """Stands in for ``self`` in a pattern: collects its pass conditions."""

    def __init__(self) -> None:
        self.pass_conditions: list[BaseCondition] = []

    def register_pass_condition(self, condition: BaseCondition) -> None:
        self.pass_conditions.append(condition)


def _pass_condition(heading: str, **parameters: float) -> BaseCondition:
    """Execute the pattern under *heading* and return the one pass condition
    it registers. Its free names are the package's public ones, ``self`` and
    *parameters*."""
    code = _pattern_code(heading)
    used = {node.id for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Name)}
    scenario = _Scenario()
    namespace: dict[str, object] = {
        name: getattr(autoware_carla_scenario, name)
        for name in sorted(used & set(autoware_carla_scenario.__all__))
    }
    namespace.update(parameters, self=scenario)
    exec(compile(code, str(_PATTERNS), "exec"), namespace)
    assert len(scenario.pass_conditions) == 1
    return scenario.pass_conditions[0]


def _world(speed_mps: float) -> MagicMock:
    """A world holding the ego alone, driving straight at *speed_mps*."""
    actor = MagicMock()
    actor.id = 1
    actor.type_id = "vehicle.test"
    actor.attributes = {"role_name": "ego"}
    velocity = MagicMock()
    velocity.x, velocity.y, velocity.z = speed_mps, 0.0, 0.0
    actor.get_velocity.return_value = velocity
    location = MagicMock()
    location.x, location.y, location.z = 0.0, 0.0, 0.0
    transform = MagicMock()
    transform.location = location
    actor.get_transform.return_value = transform
    actor.get_location.return_value = location
    world = MagicMock()
    world.get_actors.return_value = [actor]
    return world


def _first_result(
    condition: BaseCondition, speeds: list[tuple[float, float]]
) -> Optional[tuple[float, ScenarioResult]]:
    """Tick *condition* through ``(elapsed, speed)``; the first result."""
    for elapsed, speed in speeds:
        result = condition.check(_world(speed), elapsed)
        if result is not None:
            return elapsed, result
    return None


_TICKS = [round(0.5 * i, 2) for i in range(1, 41)]  # 0.5 .. 20.0 s


class TestTemporaryStopVerification:
    """Drive at 10 m/s, stop at t=8 s; ``stop_duration`` is 2 s."""

    @staticmethod
    def _condition() -> BaseCondition:
        # check_after is what the pattern took before #3384; passing it keeps
        # the master version runnable, so the test shows that one failing.
        return _pass_condition(
            "Temporary Stop Verification",
            stop_duration=2.0,
            restart_speed_kmh=3.0,
            check_after=5.0,
        )

    def test_a_stop_without_a_restart_never_passes(self) -> None:
        speeds = [(t, 10.0 if t < 8.0 else 0.0) for t in _TICKS]

        assert _first_result(self._condition(), speeds) is None

    def test_a_restart_after_the_stop_passes_on_the_restart_tick(self) -> None:
        speeds = [(t, 0.0 if 8.0 <= t < 12.0 else 10.0) for t in _TICKS]

        fired = _first_result(self._condition(), speeds)

        assert fired is not None
        elapsed, result = fired
        assert elapsed == pytest.approx(12.0)
        assert result.passed is True
