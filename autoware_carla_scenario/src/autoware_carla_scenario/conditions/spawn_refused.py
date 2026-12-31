"""Invalid condition that holds once a scenario's spawn could not bring its
road user or prop into the scene."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol, Sequence

from .base import BaseCondition, ScenarioResult

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


class _Spawn(Protocol):
    """What the condition reads of a spawn
    (:class:`~autoware_carla_scenario.actions.spawn.SpawnAction`)."""

    @property
    def refused(self) -> Optional[str]: ...


class SpawnRefusedCondition(BaseCondition):
    """Holds once one of *spawns* fired and left what it brings in out of the
    scene (:attr:`SpawnAction.refused
    <autoware_carla_scenario.actions.spawn.SpawnAction.refused>`): CARLA
    refused the road user where it was placed -- on another's box, say -- or
    it had no place.  The scenario is then not the one written: a hazard that
    never appears cannot be passed.  Registered as an invalid condition
    (:meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_invalid_condition`),
    so such a run ends ``invalid``, neither passed nor failed, rather than
    passing what it never tested.

    Args:
        spawns: The scenario's spawns.
    """

    #: It only ever reports a failure (``passed=False``).
    REPORTS_ONLY_FAILURE: ClassVar[bool] = True

    _spawns: tuple[_Spawn, ...]

    def __init__(self, spawns: Sequence[_Spawn], *, label: str) -> None:
        super().__init__(label=label)
        self._spawns = tuple(spawns)

    def get_details(self) -> dict[str, Any]:
        return {"refused": [s.refused for s in self._spawns if s.refused]}

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """A result naming what was not brought in, else ``None``."""
        refused = [s.refused for s in self._spawns if s.refused]
        if not refused:
            return None
        return ScenarioResult(
            passed=False,
            message="; ".join(str(r) for r in refused),
            elapsed_seconds=elapsed,
        )
