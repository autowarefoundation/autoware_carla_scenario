"""The run's seed: the one number every random draw of a run follows.

A run is given one seed (``seed`` in the run's config, or
:attr:`~autoware_carla_scenario.BaseScenario.random_seed`), and everything that
draws at random takes it unless it is given a seed of its own:

* the cases a sweep draws from the ODD (``sweep.odd_sample.seed``), and the
  tire friction and visibility it draws for each;
* the traffic backend -- CARLA's TrafficManager random device and each
  vehicle's parameter draws, SUMO's ``--seed`` and its own draws -- through
  :attr:`~autoware_carla_scenario.traffic.context.TrafficContext.random_seed`;
* CARLA's pedestrian navigation (``World.set_pedestrians_seed``);
* the scenario's actions and conditions that draw: the adversarial actions,
  :class:`~autoware_carla_scenario.actions.adversarial_traffic.AdversarialTrafficAction`,
  :class:`~autoware_carla_scenario.actions.background_traffic.TrafficSourceAction`
  (and the config's ``background_traffic``), and
  :class:`~autoware_carla_scenario.actions.smart_pedestrian.SmartPedestrianControllerAction`'s
  motion generator;
* the driver policy's ``start_session`` seed and its LiDARs' weather noise.

Every seed is a whole number from 0 to :data:`MAX_SEED` (``2**31 - 1``):
CARLA's pedestrian seed is a 32-bit unsigned integer and SUMO's ``--seed`` a
32-bit signed one, so a larger seed would be refused by the simulator on every
case, after CARLA had started.  :func:`check_seed` refuses it up front.

A component given ``seed=None`` (the default) takes the run's seed when it is
built (:func:`resolve_seed`); one given a number keeps it.  The run's seed is
set (:func:`set_run_seed`) before the scenario is built, by the
``scenario`` command (``examples/run.py``'s ``build_scenario``), and
again before ``setup()``, by
:meth:`~autoware_carla_scenario.ScenarioRunner.run_scenario` (to the
scenario's ``random_seed``), so an action built in either place follows it.

A component that draws from the run's seed does not seed its generator with
the seed itself but with :func:`derived_seed` of it: a seed of its own stream,
one for each kind of draw (each vehicle's traffic parameters, SUMO's routes,
a traffic source's placements, ...), and, for an action, keyed by its label
too.  So no two of them draw the same numbers within a run -- where a
background vehicle spawns says nothing of how it drives -- nor across runs:
run *s*'s streams are none of run *s + 1*'s (#2798).

This module imports nothing but the standard library and
:mod:`.value_text`, which imports nothing else.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from .value_text import shown

__all__ = [
    "DEFAULT_SEED",
    "MAX_SEED",
    "check_seed",
    "check_whole_number",
    "check_whole_numbers",
    "derived_seed",
    "fnv1a_32",
    "resolve_seed",
    "run_seed",
    "set_run_seed",
]

#: The seed of a run that names none.
DEFAULT_SEED: int = 0

#: The largest seed a run takes: ``2**31 - 1``, the largest SUMO's ``--seed``
#: (a 32-bit signed integer) reads, and within CARLA's 32-bit unsigned
#: ``World.set_pedestrians_seed``.
MAX_SEED: int = 2147483647

#: The run's seed, in a list so that setting it needs no ``global``.
_RUN_SEED: list[int] = [DEFAULT_SEED]


def run_seed() -> int:
    """The seed of the run being built or run (:data:`DEFAULT_SEED` before any)."""
    return _RUN_SEED[0]


def set_run_seed(seed: int) -> int:
    """Make *seed* the run's seed, and return the one it replaces.

    Raises:
        ValueError: If *seed* is negative or above :data:`MAX_SEED`
            (:func:`check_seed`).
    """
    number = check_seed("seed", seed)
    previous = _RUN_SEED[0]
    _RUN_SEED[0] = number
    return previous


def check_whole_number(key: str, value: Any) -> int:
    """*value*, a config's integer field as it holds it, checked and returned
    as an ``int``: a whole number (``2``, ``2.0`` or ``2e6`` read as an int,
    or a numpy integer).

    A config dataclass is not coerced, so a field typed ``int`` may hold
    whatever its mapping did, and YAML reads ``1.2e6`` as a float.  ``int()``
    alone would take ``1.9`` and ``True`` as 1, so a boolean, a string, a
    fraction, NaN or infinity is refused.  A config normalises its field to
    what this returns, so a protobuf integer field or a CARLA attribute
    (``str(value)``) is given ``2``, never ``2.0``.

    Raises:
        ValueError: naming *key*, and showing *value* through
            :func:`~autoware_carla_scenario.value_text.shown`, which never
            raises (#2620).
    """
    if isinstance(value, bool) or isinstance(value, str):
        raise ValueError(f"{key} must be a whole number, got {shown(value)}")
    if isinstance(value, int):
        return int(value)
    if getattr(getattr(value, "dtype", None), "kind", None) == "b" or (
        # numpy's ndim is an int; a stand-in's (a mock's) is not (#1906).
        isinstance(getattr(value, "ndim", 0), int) and getattr(value, "ndim", 0) != 0
    ):
        # numpy's bool_ (or a 0-d bool array), which float() takes as 0 or
        # 1 (#1900); and an array of one element, which the numpy on Python
        # 3.10 (2.2) still converts (#1904).
        raise ValueError(f"{key} must be a whole number, got {shown(value)}")
    # A float, or a number that is no int (numpy's integers): float() takes
    # anything with __float__ or __index__, and refuses the rest (None, a
    # list) with a TypeError, and a signaling NaN (Decimal("sNaN")) with a
    # ValueError of its own, naming no key (#2620).
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a whole number, got {shown(value)}")
    except OverflowError:
        # A number too big for a float, but no int (Fraction(10**400)), as
        # route.model's whole numbers refuse it (#1902).
        # Its repr may hold more digits than str() writes, so it is not shown.
        raise ValueError(
            f"{key} must be a whole number, got one too big for a float"
        ) from None
    if not math.isfinite(number):
        raise ValueError(f"{key} must be finite, got {shown(value)}")
    if math.floor(number) != number:
        raise ValueError(f"{key} must be a whole number, got {shown(value)}")
    whole = int(value)
    # float() rounds a fraction below its precision away
    # (Decimal("1.00000000000000001"), Fraction(2**54 + 1, 2), a
    # longdouble), so the number's own exact ratio says whether it is
    # whole.  Looked up on the type: a stand-in (a mock) has none, and
    # compares equal to nothing, so it is not compared.
    ratio = getattr(type(value), "as_integer_ratio", None)
    if ratio is not None and ratio(value)[1] != 1:
        raise ValueError(f"{key} must be a whole number, got {shown(value)}")
    return whole


def check_whole_numbers(key: str, value: Any) -> tuple[int, ...]:
    """*value*, a config's field of whole numbers (ids, say), as a tuple of
    ``int``: each one checked by :func:`check_whole_number`, so ``587.5`` or
    ``True`` is refused rather than read as 587 or 1.  A bare number (or a
    0-d numpy array) is the one number, and a string is one value, refused,
    not its characters.

    Raises:
        ValueError: naming *key*, for any item that is no whole number.
    """
    if (
        isinstance(value, (str, bytes))
        or not hasattr(value, "__iter__")
        or getattr(value, "ndim", None) == 0  # a 0-d numpy array
    ):
        value = (value,)
    return tuple(check_whole_number(key, item) for item in value)


def check_seed(key: str, seed: int) -> int:
    """*seed*, a component's own seed as its config holds it, checked: a
    whole number (:func:`check_whole_number`: ``2``, or ``2.0`` read as 2),
    from 0 to :data:`MAX_SEED` (``2**31 - 1``), as the run's ``seed`` is.

    Raises:
        ValueError: naming *key*, an integer too long for ``repr()``
            (YAML reads ``0xfff...`` unbounded) included (#2620).
    """
    number = check_whole_number(key, seed)
    if number < 0:
        raise ValueError(f"{key} must not be negative, got {shown(seed)}")
    if number > MAX_SEED:
        raise ValueError(
            f"{key} must be at most {MAX_SEED} (2**31 - 1: seeds range over "
            f"0..{MAX_SEED}, what CARLA and SUMO take), got {shown(seed)}"
        )
    return number


def resolve_seed(seed: Optional[int]) -> int:
    """*seed*, or the run's seed when it is ``None``."""
    if seed is None:
        return run_seed()
    return int(seed)


#: The streams :func:`derived_seed` derives from a run's seed, one for each
#: consumer that draws from it (#2798).  A stream id is a whole number below
#: :data:`_STREAM_IDS`; a new consumer takes the next one.
#: The TrafficManager backend's (and the hybrid's) vehicles' traffic
#: parameters (``traffic.traffic_manager``).
TRAFFIC_PARAMETERS_STREAM: int = 0
#: The SUMO backend's routes and spawn choices (``traffic.sumo.backend``).
SUMO_ROUTES_STREAM: int = 1
#: The SUMO backend's road users' parameter draws.
SUMO_PARAMETERS_STREAM: int = 2
#: The hybrid backend's mesoscopic routes (``traffic.sumo.hybrid``).
HYBRID_ROUTES_STREAM: int = 3
#: A traffic source's choice of lanelet and position (keyed by its label).
TRAFFIC_SOURCE_STREAM: int = 4
#: A smart pedestrian's motion generator (keyed by its label).
SMART_PEDESTRIAN_STREAM: int = 5
#: NADE's sampling draws, its triggers' draws and its victims' responses, of
#: an :class:`~autoware_carla_scenario.actions.adversarial_traffic.AdversarialTrafficAction`
#: that takes the run's seed (keyed by its label).
NADE_DRAWS_STREAM: int = 6
NADE_TRIGGERS_STREAM: int = 7
NADE_RESPONSES_STREAM: int = 8

#: How many stream ids :func:`derived_seed` tells apart.
_STREAM_IDS: int = 16

#: Where the derived streams start: ``2**62``, past every seed a component
#: seeded with a seed itself takes (``MAX_SEED`` at most), NADE's
#: ``stream_seed`` (below ``2**33``) and its triggers' ``trigger_stream_seed``
#: (below ``2**61 + 2**33``), so that none of them draws what a derived
#: stream does.
_DERIVED_BASE: int = 4611686018427387904

#: Where the label-keyed streams start, ``2**62 + 2**61``: past the unlabeled
#: ones (``_STREAM_IDS * 2**31`` of them).
_LABELED_BASE: int = _DERIVED_BASE + 2305843009213693952

#: How many labels a labeled stream tells apart: a label's key is below it.
_LABEL_KEYS: int = 1 << 26

_FNV32_OFFSET: int = 2166136261
_FNV32_PRIME: int = 16777619


def fnv1a_32(text: str) -> int:
    """32-bit FNV-1a of *text*'s code points: the same in every process.

    Not ``hash()``, which CPython salts per process (``PYTHONHASHSEED``), so
    a run would not repeat from its seed.
    """
    number = _FNV32_OFFSET
    for char in text:
        number = ((number ^ ord(char)) * _FNV32_PRIME) & 0xFFFFFFFF
    return number


def derived_seed(seed: int, stream: int, label: Optional[str] = None) -> int:
    """The seed of stream *stream* of a run (or component) seeded *seed*:
    what a consumer of the seed seeds its ``random.Random`` with, in place of
    *seed* itself, so that its draws are its own (#2798).

    Without *label*, ``2**62 + stream * 2**31 + seed``: one-to-one over the
    seeds (0 to :data:`MAX_SEED`) and stream ids, so no two consumers of a
    run draw the same numbers, nor one run another's (``seed + 1`` was the
    next run's ``seed``).  With *label* (an action's, so two actions of one
    kind draw apart), ``2**62 + 2**61 + (stream * 2**31 + seed) * 2**26 +
    key``, *key* the 26-bit fold of :func:`fnv1a_32` of *label*: one-to-one
    over the seeds and stream ids, and over labels but for a hash collision
    (one pair in 2**26).  Every value is past ``2**62`` -- past every seed,
    and every stream NADE derives (``adversity.nade``) -- and below
    ``2**63``, so a 64-bit integer holds it.

    Raises:
        ValueError: If *seed* or *stream* is out of its range.
    """
    # shown(): str() refuses an int of more than 4300 digits (#3279).
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be 0 to {MAX_SEED}, not {shown(seed)}")
    if not 0 <= stream < _STREAM_IDS:
        raise ValueError(f"stream must be 0 to {_STREAM_IDS - 1}, not {shown(stream)}")
    index = stream * (MAX_SEED + 1) + seed
    if label is None:
        return _DERIVED_BASE + index
    number = fnv1a_32(label)
    key = (number ^ (number >> 26)) & (_LABEL_KEYS - 1)
    return _LABELED_BASE + index * _LABEL_KEYS + key
