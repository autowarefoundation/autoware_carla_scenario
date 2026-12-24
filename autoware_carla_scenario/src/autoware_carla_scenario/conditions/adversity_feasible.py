"""Whether an entity may carry out an adversity now (#392).

:class:`AdversityFeasibleCondition` is TeraSim's trigger as a condition: it
holds on the tick an adversity of its kind may fire for the entity -- the
entity at the location (:mod:`~..adversity.location`) and the kind's trigger
met (:mod:`~..adversity.triggers`).  It is the default trigger of every
adversarial action, which reads the command it found (:attr:`command`); a
scenario can also compose it with others (``AndCondition``) or use it on its
own, to assert that a situation came about.

Each check asks the trigger of the tick's scene: the world's vehicles,
walkers and traffic lights in the Lanelet2 map frame, read once a frame for
every condition and action that asks (:func:`~..adversity.snapshot.scene_at`).
Needs the :class:`~..coordinate.map_manager.MapManager` to hold the Lanelet2
map.  Not re-exported from :mod:`autoware_carla_scenario.conditions`, which
every scenario imports, because it pulls in the Lanelet2 map layer: import it
from here or from the package's top level.
"""

from __future__ import annotations

import dataclasses
import random
from typing import TYPE_CHECKING, Any, Optional, Union

from ..adversity.command import AdversarialCommand
from ..adversity.location import AdversityLocation
from ..adversity.nade import trigger_key, trigger_stream_seed
from ..adversity.observation import Scene
from ..adversity.snapshot import scene_at
from ..adversity.triggers import (
    DEFAULT_THRESHOLDS,
    AdversityKind,
    TriggerThresholds,
    adversity_command,
)
from ..entity_role import EntityRole
from ..enum_settings import enum_setting
from ..seed import check_seed, resolve_seed
from .base import BaseCondition, ScenarioResult

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["AdversityFeasibleCondition"]


class AdversityFeasibleCondition(BaseCondition):
    """Holds when *entity_name* may carry out a *kind* adversity at *location*.

    Args:
        entity_name: ``role_name`` of the vehicle (or, for a kind of
            ``PEDESTRIAN_KINDS``, the pedestrian).
        kind: The adversity.
        location: Where it may fire; :attr:`AdversityLocation.ANY` anywhere.
        label: Human-readable identifier.
        seed: Seeds the random draws a trigger makes (a jaywalker's speed,
            a stopped crosser's wait); ``None`` (default) takes the run's
            seed (:mod:`~autoware_carla_scenario.seed`).  The draws come
            from a stream of their own, keyed by *entity_name*, *kind* and
            *label* (:func:`~..adversity.nade.trigger_stream_seed`), so two
            conditions given the same seed -- two jaywalkers following the
            run's -- do not draw the same numbers, nor NADE's (#2226).
        thresholds: The triggers' numbers; TeraSim's by default.

    Raises:
        ValueError: If *seed* (when given) is not a whole number (``2`` or
            ``2.0``, read as 2; not ``2.5``, NaN, infinity or a boolean) or is
            negative.  The error names the parameter.  Or if *kind* or
            *location* names no member.
    """

    _entity_name: str
    _kind: AdversityKind
    _location: AdversityLocation
    _seed: int  # the stream's seed (trigger_stream_seed), not the one given
    _rng: random.Random
    _thresholds: TriggerThresholds
    _command: Optional[AdversarialCommand]
    _scene: Optional[Scene]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        kind: AdversityKind,
        location: AdversityLocation,
        *,
        label: str,
        seed: Optional[int] = None,
        thresholds: TriggerThresholds = DEFAULT_THRESHOLDS,
    ) -> None:
        # A name as text ("CUT_IN") has no .value and matched no kind (#3296).
        kind = enum_setting("kind", AdversityKind, kind)
        location = enum_setting("location", AdversityLocation, location)
        # Checked at construction, as TrafficSourceAction's seed is: int()
        # alone would read 2.5 or True as a seed, and take a negative one
        # (#1495).
        if seed is not None:
            seed = check_seed("seed", seed)
        super().__init__(label=label)
        self._entity_name = str(entity_name)
        self._kind = kind
        self._location = location
        self._seed = trigger_stream_seed(
            resolve_seed(seed),
            trigger_key(f"{self._entity_name}\x1f{kind.value}\x1f{label}"),
        )
        self._rng = random.Random(self._seed)
        self._thresholds = thresholds
        self._command = None
        self._scene = None

    def reset(self) -> None:
        """Forget the command found, and draw the run's numbers afresh from
        the seed (:meth:`BaseCondition.reset`), as the first run did."""
        super().reset()
        self._command = None
        self._scene = None
        self._rng = random.Random(self._seed)

    @property
    def kind(self) -> AdversityKind:
        """The adversity it asks about."""
        return self._kind

    @property
    def location(self) -> AdversityLocation:
        """Where the adversity may fire."""
        return self._location

    @property
    def command(self) -> Optional[AdversarialCommand]:
        """The command the last check that held found, else None."""
        return self._command

    @property
    def scene(self) -> Optional[Scene]:
        """The scene the last check that held saw, else None."""
        return self._scene

    def get_details(self) -> dict[str, Any]:
        return {
            "entity_name": self._entity_name,
            "kind": self._kind.value,
            "location": self._location.value,
        }

    def waits_on_speed(self, world: carla.World) -> bool:
        """Whether the trigger, not holding this tick, may hold once the
        entity's speed is known: the entity is in this tick's scene (the one
        :meth:`check` read) with a speed not known yet
        (:attr:`~..adversity.observation.AgentSnapshot.speed_known`: a
        walker read first, after ticks with no scene, or teleported), and the
        trigger would hold were it standing still -- the most a speed lets a
        pedestrian's trigger fire (RUNNING_RED_LIGHT waits standing,
        JAYWALKING fires at any speed).  So a trigger that fails whatever the
        speed (no red light, no crosswalk near, a vehicle's kind) never
        waits (#4128).  Draws nothing from the seed."""
        scene = scene_at(world)
        name = self._entity_name
        agent = scene.agents.get(name)
        if agent is None or agent.speed_known:
            return False
        standing = dataclasses.replace(agent, speed=0.0, speed_known=True)
        trial = Scene(
            scene.features,
            [
                standing if other == name else seen
                for other, seen in scene.agents.items()
            ],
            scene.signals,
            scene.search,
        )
        command = adversity_command(
            self._kind,
            trial,
            name,
            self._location,
            random.Random(0),  # a trial: the trigger's own draws are kept
            self._thresholds,
        )
        return command is not None

    def check(self, world: carla.World, elapsed: float) -> Optional[ScenarioResult]:
        """Hold, with the command kept, when the adversity may fire now."""
        scene = scene_at(world)
        if self._entity_name not in scene.agents:
            return None
        command = adversity_command(
            self._kind,
            scene,
            self._entity_name,
            self._location,
            self._rng,
            self._thresholds,
        )
        if command is None:
            return None
        self._command = command
        self._scene = scene
        return ScenarioResult(
            passed=True,
            message=(
                f"'{self._entity_name}' may {self._kind.value.replace('_', ' ')} "
                f"({self._location.value})"
            ),
            elapsed_seconds=elapsed,
        )
