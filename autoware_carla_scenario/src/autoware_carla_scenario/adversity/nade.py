"""TeraSim's NADE: which adversity to sample, with an unbiased weight (#395).

Naturalistic and Adversarial Driving Environment.  Each tick, every agent
around the ego that may carry out an adversity is a choice between its
normal behaviour (probability ``1 - p``) and the adversity (``p``).
Naturalistically ``p`` is tiny, so NADE samples the adversity more often
-- with the importance-sampling probability ``q`` -- whenever it would
challenge the ego, and keeps the weight that undoes the bias: ``p / q``
when the adversity is sampled, ``(1 - p) / (1 - q)`` when it is not.  The
weight's product over a run is the run's likelihood ratio, so a statistic
weighted by it is the naturalistic one.

As TeraSim's ``NADE`` (``envs/nade.py``, ``envs/nade_with_av.py``):

* **Candidates** are the agents within ``control_radius`` of the ego: the
  ``max_controlled`` nearest vehicles, and every pedestrian -- on the ego's
  level of road, not on a bridge over it or under it (#1596) -- nearest
  first, whatever their kind (#2024).
* **Adversity**: each candidate's is the first of the list whose trigger
  fires (:func:`~.triggers.adversity_command`, the location gate
  included), giving ``{normal: 1 - p, adversarial: p}``.
* **Prediction**: ``horizon`` seconds every ``resolution``
  (:func:`~.command.predict_command`).  The ego is predicted
  normal -- its acceleration held along its lane, or a lane change when
  its turn indicator says so.
* **Challenge**: the candidate's adversarial future conflicts with the
  ego's normal future -- and with ``challenge_npcs`` the other candidates'
  -- (:func:`~.avoidance.victims`); a pedestrian's only with what moves.
* **Avoidability** (:func:`~.avoidance.avoidable`): when a victim cannot
  brake out of it (any one of them), ``p`` is cut by ``unavoidable_factor``
  and the magnitude multiplied by ``unavoidable_magnitude``.
* **Importance sampling**: ``q = clip(p * magnitude, 0,
  max_is_probability)``, or ``fixed_is_probability`` when set.  At most one
  adversity is sampled a tick, the nearest challenger first, and none for
  ``cooldown`` seconds after one.
* **Response** (:func:`~.avoidance.respond`): the sampled adversity's NPC
  victims avoid or accept it, its own weight on the run's.

NADE discards the command TeraSim's ``AdversityManager`` samples and uses
only the distribution; so does this.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from ..seed import (
    MAX_SEED,
    NADE_DRAWS_STREAM,
    NADE_RESPONSES_STREAM,
    NADE_TRIGGERS_STREAM,
    check_whole_number,
    derived_seed,
    fnv1a_32,
)
from .avoidance import (
    AVOID,
    DEFAULT_AVOIDANCE,
    AvoidanceSettings,
    _check_probability,
    accept_command,
    avoid_command,
    avoidable,
    respond,
    victims,
)
from .checks import check_bool, check_non_negative, check_positive
from .collision import DEFAULT_DISTANCE_THRESHOLD
from .command import AdversarialCommand, predict_command
from .geometry import AgentFootprint, PredictedState
from .location import AdversityLocation
from .observation import Scene, on_another_level
from .triggers import (
    DEFAULT_THRESHOLDS,
    AdversityKind,
    TriggerThresholds,
    adversity_command,
)

__all__ = [
    "DEFAULT_NADE",
    "ImportanceSampler",
    "NadeAdversity",
    "NadeChoice",
    "NadeSettings",
    "candidates",
    "ego_command",
    "is_probability",
    "stream_seed",
    "trigger_key",
    "trigger_stream_seed",
]


@dataclass(frozen=True)
class NadeAdversity:
    """One entry of NADE's list: an adversity, where, and how likely.

    Attributes:
        kind: The adversity.
        location: Where it may fire.
        probability: Its naturalistic probability ``p`` a tick, when its
            trigger holds (in [0, 1]: refused when built outside it, as a
            ``p`` outside it would give the run a negative, above-1 or NaN
            weight, #2815).
    """

    kind: AdversityKind
    location: AdversityLocation
    probability: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.probability <= 1.0):  # NaN fails it too
            raise ValueError(
                f"{self.kind.value}: probability must be in [0, 1], "
                f"not {self.probability}"
            )


@dataclass(frozen=True)
class NadeSettings:
    """NADE's numbers; TeraSim's by default.

    Each is refused when built outside its bounds (#1458), as a ``q`` above
    1 would sample the adversity every time and still weight it by ``p / q``.  A
    number that is a bool or text, and a ``challenge_npcs`` that is not
    ``True`` or ``False`` (``"false"``), are refused too (#3286).

    Attributes:
        max_controlled: How many of the nearest vehicles are candidates (a
            whole number, >= 0: ``2.0`` is read as 2; ``2.5``, NaN or a
            boolean is refused).
        control_radius: How near the ego (m) a candidate is (finite, >= 0).
        horizon: How far ahead futures are predicted (s; finite, > 0).
        resolution: How far apart their states are (s; finite, > 0).
        magnitude: ``M`` of ``q = clip(p * M, 0, max_is_probability)``
            (finite, >= 0).
        max_is_probability: The most ``q`` is (in [0, 1]).
        fixed_is_probability: ``q`` for every adversity when above 0, in
            place of the clip (TeraSim's ``adversity_sampling_probability``;
            in [0, 1]).
        cooldown: How long after a sampled adversity none is (s; finite,
            >= 0).
        challenge_npcs: Whether an adversity challenges the other candidates
            too, not the ego only (TeraSim's AV-centred check): their victims
            avoid or accept it (:mod:`.avoidance`).
        avoidance: The avoidance numbers.
    """

    max_controlled: int = 5
    control_radius: float = 50.0
    horizon: float = 5.0
    resolution: float = 0.5
    magnitude: float = 20.0
    max_is_probability: float = 0.05
    fixed_is_probability: float = 0.0
    cooldown: float = 5.5
    challenge_npcs: bool = False
    avoidance: AvoidanceSettings = DEFAULT_AVOIDANCE

    def __post_init__(self) -> None:
        # A whole number, kept as an int: 2.5, NaN or True would pass the
        # sign check and fail as a slice index on the first tick with a
        # vehicle in range (#2226).
        count = check_whole_number("max_controlled", self.max_controlled)
        if count < 0:
            raise ValueError(
                f"max_controlled must not be negative, not {self.max_controlled}"
            )
        object.__setattr__(self, "max_controlled", count)
        check_non_negative("control_radius", self.control_radius)
        check_positive("horizon", self.horizon)
        check_positive("resolution", self.resolution)
        check_non_negative("magnitude", self.magnitude)
        _check_probability("max_is_probability", self.max_is_probability)
        _check_probability("fixed_is_probability", self.fixed_is_probability)
        check_non_negative("cooldown", self.cooldown)
        check_bool("challenge_npcs", self.challenge_npcs)


DEFAULT_NADE = NadeSettings()


@dataclass(frozen=True)
class NadeChoice:
    """The adversity NADE sampled this tick.

    Attributes:
        name: Who carries it out.
        adversity: The list's entry it is.
        command: The command its trigger gave.
        is_probability: ``q`` it was sampled with.
        probability: Its naturalistic ``p``, cut for an unavoidable one.
        responses: What its NPC victims do in response, victim by victim
            (:mod:`.avoidance`); none when the ego is a victim.
        response: Which response that is: :data:`~.avoidance.AVOID`,
            :data:`~.avoidance.ACCEPT`, or ``""``.
        avoidable: Whether every one of its victims could brake out of it.
    """

    name: str
    adversity: NadeAdversity
    command: AdversarialCommand
    is_probability: float
    probability: float
    responses: list[tuple[str, AdversarialCommand]]
    response: str
    avoidable: bool


def is_probability(
    probability: float, settings: NadeSettings, avoidable: bool = True
) -> float:
    """``q`` for an adversity of naturalistic *probability* ``p``; an
    unavoidable one's magnitude is multiplied (TeraSim's x40).

    In [0, 1]: :class:`NadeSettings` refuses a ``max_is_probability`` or
    ``fixed_is_probability`` outside it (#1458).
    """
    if settings.fixed_is_probability > 0.0:
        return settings.fixed_is_probability
    magnitude = settings.magnitude
    if not avoidable:
        magnitude *= settings.avoidance.unavoidable_magnitude
    return min(max(probability * magnitude, 0.0), settings.max_is_probability)


#: The sub-streams of a run's seed: :class:`ImportanceSampler`'s draws, its
#: triggers' draws and its victims' responses.
_DRAWS = 0
_TRIGGERS = 1
_RESPONSES = 2
_STREAMS = 3


#: Where NADE's streams start: past every seed a component seeded with the
#: run's seed itself takes (``MAX_SEED`` at most), so that none of them draws
#: what NADE does (#2607).
_STREAM_BASE = MAX_SEED + 1


def stream_seed(seed: int, stream: int) -> int:
    """The seed of sub-stream *stream* (0 to 2) of a run seeded *seed*.

    ``2**31 + seed * 3 + stream``: one-to-one over the non-negative seeds a
    run takes, so the three streams of a run never coincide with any stream
    of another run -- not even of the next seed's, as ``seed + stream`` did
    (#2024) -- and a run repeats from its seed.  Past
    :data:`~..seed.MAX_SEED`, so no stream is ``Random(s)`` for a seed *s* a
    component seeded with a run's seed itself takes (a traffic source, the
    SUMO backend) -- ``seed * 3 + stream`` was, for run ``s // 3`` (#2607).
    An explicit integer formula, not ``hash()``.
    """
    if not 0 <= stream < _STREAMS:
        raise ValueError(f"stream must be 0 to {_STREAMS - 1}, not {stream}")
    return _STREAM_BASE + seed * _STREAMS + stream


#: Where the triggers' own streams start: past every seed :func:`stream_seed`
#: gives (``2**31 + 3 * MAX_SEED + 2`` at most), and every seed a component
#: seeded with the run's seed itself takes (``MAX_SEED`` at most).
_TRIGGER_BASE = _STREAM_BASE + _STREAMS * (MAX_SEED + 1)

#: How many triggers a run's seed tells apart: a trigger key is below it.
_TRIGGER_KEYS = 1 << 30


def trigger_key(text: str) -> int:
    """A whole number from 0 to ``2**30 - 1`` that *text* names, the same in
    every process.

    FNV-1a over the characters' code points, folded to 30 bits: not
    ``hash()``, which CPython salts per process (so a run would not repeat
    from its seed).
    """
    number = fnv1a_32(text)
    return (number ^ (number >> 30)) & (_TRIGGER_KEYS - 1)


def trigger_stream_seed(seed: int, key: int) -> int:
    """The seed of the stream a trigger keyed *key* draws from in a run
    seeded *seed*: an
    :class:`~..conditions.adversity_feasible.AdversityFeasibleCondition`'s
    (a jaywalker's speed, a stopped crosser's wait).

    ``4 * 2**31 + seed * 2**30 + key``: one-to-one over the seeds (0 to
    :data:`~..seed.MAX_SEED`) and keys (0 to ``2**30 - 1``,
    :func:`trigger_key`), so two triggers of a run draw apart, no trigger of
    one run draws another run's numbers, and none draws what
    :func:`stream_seed` gives NADE or what a component seeded with the run's
    seed itself draws (#2226).  Below ``2**62``, so a 64-bit integer holds it.

    Raises:
        ValueError: If *seed* or *key* is out of its range.
    """
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be 0 to {MAX_SEED}, not {seed}")
    if not 0 <= key < _TRIGGER_KEYS:
        raise ValueError(f"key must be 0 to {_TRIGGER_KEYS - 1}, not {key}")
    return _TRIGGER_BASE + seed * _TRIGGER_KEYS + key


def candidates(
    scene: Scene,
    ego: str,
    controllable: set[str],
    settings: NadeSettings = DEFAULT_NADE,
) -> list[str]:
    """The agents NADE considers, nearest first.

    The ``max_controlled`` nearest vehicles within ``control_radius`` of
    *ego*, and every pedestrian there, in one list by distance whatever
    their kind (#2024); only those named in *controllable* (what an action
    can drive), never *ego*, and none on another level of road than it
    (:func:`~.observation.on_another_level`).
    """
    me = scene.agents[ego]
    vehicles: list[tuple[float, str]] = []
    pedestrians: list[tuple[float, str]] = []
    for name, agent in scene.agents.items():
        if name == ego or name not in controllable:
            continue
        distance = math.hypot(agent.x - me.x, agent.y - me.y)
        if distance > settings.control_radius or on_another_level(me, agent):
            continue
        if agent.footprint.is_vehicle:
            vehicles.append((distance, name))
        else:
            pedestrians.append((distance, name))
    vehicles.sort()
    near = vehicles[: max(settings.max_controlled, 0)] + pedestrians
    near.sort()
    return [name for _, name in near]


def ego_command(
    scene: Scene, ego: str, indicator: str, settings: NadeSettings = DEFAULT_NADE
) -> AdversarialCommand:
    """The ego's predicted normal behaviour.

    A lane change its turn *indicator* (``"left"``, ``"right"`` or ``""``)
    announces, where there is a lane to change into; else its acceleration
    held -- as TeraSim predicts its AV.
    """
    seen = scene.vehicle(ego)
    if indicator == "left" and seen.left is not None:
        return AdversarialCommand.change_lane("left")
    if indicator == "right" and seen.right is not None:
        return AdversarialCommand.change_lane("right")
    return AdversarialCommand.accelerate(seen.agent.acceleration, settings.horizon)


class ImportanceSampler:
    """NADE's sampling over a run: the weight, the cooldown, the draws.

    Args:
        seed: Seeds the draws (and a jaywalker's speed, a stopped
            crosser's wait).
        settings: NADE's numbers.
        thresholds: The triggers' numbers.
        label: ``None`` (default) draws from *seed*'s own NADE streams
            (:func:`stream_seed`); a label draws from streams keyed by it
            too (:func:`~..seed.derived_seed`), so two samplers following
            the run's seed -- two actions of one kind -- draw apart (#2798).
    """

    settings: NadeSettings
    thresholds: TriggerThresholds
    weight: float
    _draws: random.Random
    _triggers: random.Random
    _responses: random.Random
    _sampled_at: float

    def __init__(
        self,
        seed: int = 0,
        settings: NadeSettings = DEFAULT_NADE,
        thresholds: TriggerThresholds = DEFAULT_THRESHOLDS,
        *,
        label: Optional[str] = None,
    ) -> None:
        self.settings = settings
        self.thresholds = thresholds
        self.weight = 1.0
        # Apart, so a trigger's draw (a jaywalker's speed, say) or a victim's
        # response does not shift the sampling's sequence; and apart across
        # seeds, so no stream of one run is another run's (#2024).
        if label is None:
            self._draws = random.Random(stream_seed(seed, _DRAWS))
            self._triggers = random.Random(stream_seed(seed, _TRIGGERS))
            self._responses = random.Random(stream_seed(seed, _RESPONSES))
        else:
            self._draws = random.Random(derived_seed(seed, NADE_DRAWS_STREAM, label))
            self._triggers = random.Random(
                derived_seed(seed, NADE_TRIGGERS_STREAM, label)
            )
            self._responses = random.Random(
                derived_seed(seed, NADE_RESPONSES_STREAM, label)
            )
        self._sampled_at = -math.inf

    def cooling(self, elapsed: float) -> bool:
        """Whether *elapsed* is within the cooldown of the last sample."""
        # The scenario clock is a running sum of the tick, so a cooldown of a
        # whole number of ticks comes out a hair short of it on the tick it
        # ends; without the tolerance the next sample would be a tick late.
        return elapsed - self._sampled_at < self.settings.cooldown - 1e-9

    def step(
        self,
        scene: Scene,
        ego: str,
        indicator: str,
        controllable: set[str],
        adversities: list[NadeAdversity],
        elapsed: float,
    ) -> Optional[NadeChoice]:
        """Sample this tick: the adversity to carry out, or None.

        The candidates are those of :func:`candidates` among *controllable*,
        and the ego is predicted from its turn *indicator*
        (:func:`ego_command`).  Updates :attr:`weight` for every challenger
        the tick decides on, and for the victims' response to the one
        sampled.
        """
        if self.cooling(elapsed) or ego not in scene.agents:
            return None
        settings = self.settings
        names = candidates(scene, ego, controllable, settings)
        if not names:
            return None
        futures = _Futures(scene, settings, self.thresholds)
        ego_normal = ego_command(scene, ego, indicator, settings)
        for name in names:
            found = self._adversity(scene, name, adversities)
            if found is None:
                continue
            adversity, command = found
            if not futures.normal(ego, ego_normal):
                return None  # the ego off the lanes: no future to challenge
            hit, future = futures.victims(name, command, ego, names)
            if not hit:
                continue
            can_avoid = futures.avoidable(name, future, hit)
            p = adversity.probability
            if not can_avoid:
                p *= settings.avoidance.unavoidable_factor
            q = is_probability(p, settings, can_avoid)
            if q <= 0.0:
                # Never sampled, yet still decided: not drawn with
                # probability 1 - q = 1, so its ratio is (1 - p) / 1 (#2200).
                self.weight *= 1.0 - p
                continue
            if self._draws.random() >= q:
                self.weight *= (1.0 - p) / (1.0 - q)
                continue
            self.weight *= p / q
            self._sampled_at = elapsed
            response = respond(
                self._responses, ego in hit, can_avoid, settings.avoidance
            )
            self.weight *= response.weight
            responses: list[tuple[str, AdversarialCommand]] = []
            if response.mode:
                reaction = accept_command(settings.avoidance)
                if response.mode == AVOID:
                    reaction = futures.brake
                responses = [(victim, reaction) for victim in hit if victim != ego]
            return NadeChoice(
                name,
                adversity,
                command,
                q,
                p,
                responses,
                response.mode,
                can_avoid,
            )
        return None

    def _adversity(
        self, scene: Scene, name: str, adversities: list[NadeAdversity]
    ) -> Optional[tuple[NadeAdversity, AdversarialCommand]]:
        """The first of *adversities* agent *name* may carry out now."""
        for adversity in adversities:
            command = adversity_command(
                adversity.kind,
                scene,
                name,
                adversity.location,
                self._triggers,
                self.thresholds,
            )
            if command is not None:
                fires: AdversarialCommand = command
                return adversity, fires
        return None


class _Futures:
    """One tick's predicted futures, each worked out once when first asked."""

    scene: Scene
    settings: NadeSettings
    brake: AdversarialCommand
    _normal: dict[str, list[PredictedState]]
    _avoid: dict[str, list[PredictedState]]

    def __init__(
        self, scene: Scene, settings: NadeSettings, thresholds: TriggerThresholds
    ) -> None:
        self.scene = scene
        self.settings = settings
        self.brake = avoid_command(
            thresholds.idm.emergency_deceleration, settings.avoidance
        )
        self._normal = {}
        self._avoid = {}

    def _predict(self, name: str, command: AdversarialCommand) -> list[PredictedState]:
        """*name*'s future under *command*; empty when it cannot be predicted."""
        try:
            return predict_command(
                self.scene.features,
                self.scene.vehicle(name),
                command,
                self.settings.resolution,
                self.settings.horizon,
            )
        except ValueError:
            return []

    def normal(self, name: str, command: AdversarialCommand) -> list[PredictedState]:
        """*name*'s normal future under *command*, the first one asked."""
        if name not in self._normal:
            self._normal[name] = self._predict(name, command)
        return self._normal[name]

    def avoid(self, name: str) -> list[PredictedState]:
        """*name*'s future braking as hard as it can."""
        if name not in self._avoid:
            self._avoid[name] = self._predict(name, self.brake)
        return self._avoid[name]

    def victims(
        self, name: str, command: AdversarialCommand, ego: str, names: list[str]
    ) -> tuple[list[str], list[PredictedState]]:
        """Whom *name* carrying out *command* challenges -- the ego, and with
        ``challenge_npcs`` the other candidates' vehicles -- and its future.

        One on another level of road than *name* is never challenged: their
        paths may cross in the plane, on a bridge and under it, but they
        cannot meet (#1596)."""
        agents = self.scene.agents
        agent = agents[name]
        future = self._predict(name, command)
        none: list[str] = []
        if not future:
            return none, future
        others = [ego]
        if self.settings.challenge_npcs:
            others += [
                other
                for other in names
                if other != name and agents[other].footprint.is_vehicle
            ]
        normal_futures: dict[str, list[PredictedState]] = {}
        footprints: dict[str, AgentFootprint] = {}
        for other in others:
            near = agents[other]
            # A pedestrian challenges only what moves (TeraSim's 1 m/s), and
            # nothing starting further than the check looks.
            if not agent.footprint.is_vehicle and near.speed < 1.0:
                continue
            if (
                math.hypot(near.x - agent.x, near.y - agent.y)
                > DEFAULT_DISTANCE_THRESHOLD
            ):
                continue
            if on_another_level(agent, near):
                continue
            # The ego's was predicted first, from its indicator; the others'
            # as ego_command predicts with none.
            normal = self.normal(
                other, ego_command(self.scene, other, "", self.settings)
            )
            if normal:
                normal_futures[other] = normal
                footprints[other] = near.footprint
        return victims(future, agent.footprint, normal_futures, footprints), future

    def avoidable(
        self, name: str, future: list[PredictedState], hit: list[str]
    ) -> bool:
        """Whether every one of *hit* can brake out of *name*'s *future*."""
        agents = self.scene.agents
        for victim in hit:
            avoid = self.avoid(victim)
            if avoid and not avoidable(
                future,
                agents[name].footprint,
                {victim: avoid},
                {victim: agents[victim].footprint},
                self.settings.avoidance,
            ):
                return False
        return True
