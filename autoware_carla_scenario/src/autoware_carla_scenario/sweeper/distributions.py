"""Distributions a sweep draws a scalar parameter from.

``sweep.constraints`` maps the parameter it enumerates (a lanelet, such as
``ego.spawn_lanelet_id``) to the constraints its lanelets must meet.  Any other
key there names a scalar parameter of the scenario and holds the one
distribution its value is drawn from, for each case of the sweep::

    sweep:
      constraints:
        ego.spawn_lanelet_id:
          - type: has_traffic_light_stop_line
        scenario.stop_line_distance_m:
          - type: uniform
            low: 0.5
            high: 3.0
        ego.initial_speed_kmh:
          - type: normal
            mean: 40.0
            std: 5.0
            low: 30.0      # optional: truncate the normal to [low, high]
            high: 50.0
      samples: 6           # draws per case (1 when not given)
      seed: 7              # optional; the run's seed when not given

A key may instead list the values it takes, ``type: values``: those are not
drawn but **enumerated** -- every value is a case of its own, and several such
keys make the product of their values (:func:`enumerate_values`)::

    sweep:
      constraints:
        scenario.params.vut_speed_kmh:
          - {type: values, values: [10, 20, 30, 40, 50, 60, 70, 80]}
        scenario.params.impact_location_pct:
          - {type: values, values: [-25, 0, 25, 50, 75, 100, 125]}

That is 56 cases before anything else multiplies them (a lanelet constraint's
cases, a route search's matches, each a product with them).

Each case of the sweep (a lanelet the constraints match, a route match, a case
drawn from the ODD, an enumerated combination, or the one case of a sweep
with none of them) runs
``samples`` times, each time with a value drawn for every distribution.  Each
value is drawn from a seed of its own, a hash of ``sweep.seed`` (else the
run's), the scenario's name, the case's overrides (sorted: the order of a
mapping's keys does not count, #3356), the sample's number and the key
(:func:`fnv1a`).  So the same config and seed draw the same values; a case
keeps its values when the sweep gains or loses other cases (a map update, a
constraint changed); adding a distribution does not move the others.
The name is ``scenario.name``. Variants of one registered class share draws
when the other inputs match. Give each variant a distinct ``sweep.seed`` to
vary those draws without moving the run's other randomness (the traffic,
the pedestrians).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Mapping, Optional, Sequence

from ..number_settings import finite_number_setting

__all__ = [
    "NormalDistribution",
    "UniformDistribution",
    "ValuesDistribution",
    "draw_case",
    "enumerate_values",
    "fnv1a",
    "is_distribution",
    "parse_distribution",
]

#: The standard normal distribution.
_STANDARD = NormalDist()

#: The largest finite float (``sys.float_info.max``).
_FLOAT_MAX = 1.7976931348623157e308

#: A power of two that keeps ``std * deviations`` finite for any finite std:
#: the quantile a draw takes stays within about 37 standard deviations below
#: the mean and 8.2 above (``p`` is kept in ``[1e-300, 1 - 1e-16]``).
_SCALE = 2.0**-10


def _deviations(bound: float, mean: float, std: float) -> float:
    """``(bound - mean) / std``: *bound* in standard deviations from *mean*.

    Where ``bound - mean`` overflows a float though both are finite (``low:
    -1e308`` under ``mean: 1e308``), that would be an infinity, a finite bound
    taken for no bound; divided first, it stays finite.  The same value as the
    plain expression wherever that difference is finite, or *bound* infinite
    (no bound)."""
    difference = bound - mean
    if math.isfinite(difference) or math.isinf(bound):
        return difference / std
    return bound / std - mean / std


@dataclass(frozen=True)
class UniformDistribution:
    """Every value in ``[low, high]`` equally likely."""

    low: float
    high: float

    def draw(self, rng: random.Random) -> float:
        """A value of the distribution, from *rng*: ``random.uniform()``'s,
        unless ``high - low`` overflows a float (``low: -1e308, high: 1e308``),
        where that would be ``inf`` or ``nan``, outside the bounds."""
        r = rng.random()
        width = self.high - self.low
        if math.isfinite(width):
            return self.low + width * r
        return self.low * (1.0 - r) + self.high * r

    def truncated(self, low: float, high: float) -> UniformDistribution:
        """The distribution inside ``[low, high]`` (``low < high``, both within
        its own bounds)."""
        return UniformDistribution(low=low, high=high)


@dataclass(frozen=True)
class NormalDistribution:
    """A normal distribution of ``mean`` and standard deviation ``std``.

    With ``low`` and/or ``high`` it is truncated to ``[low, high]``: drawn from
    the normal's own shape inside the bounds, never clipped to them.  An
    infinite bound is no bound.  Only a draw too large for a float (a ``std``
    near the float maximum) is clamped, to the largest finite float.
    """

    mean: float
    std: float
    low: float = -math.inf
    high: float = math.inf

    def _bounds(self) -> tuple[float, float, float]:
        """``(sign, low, high)``: the bounds in standard deviations from the
        mean, mirrored (*sign* ``-1.0``) when both lie above it.

        The normal's CDF is 1 less a tail there, and near 1 a float holds
        few values: ``[8, 9]`` standard deviations up would draw a handful
        of distinct values (#2813).  Mirrored, the same tail is the CDF
        itself, near 0, where a float keeps its precision."""
        low = _deviations(self.low, self.mean, self.std)
        high = _deviations(self.high, self.mean, self.std)
        if low > 0.0:
            return -1.0, -high, -low
        return 1.0, low, high

    def mass(self) -> float:
        """The normal's probability inside ``[low, high]``."""
        _sign, low, high = self._bounds()
        return _STANDARD.cdf(high) - _STANDARD.cdf(low)

    def truncated(self, low: float, high: float) -> NormalDistribution:
        """The distribution inside ``[low, high]`` (``low < high``, both within
        its own bounds): this normal truncated there.  Where its :meth:`mass`
        is 0 it draws at a bound."""
        return NormalDistribution(mean=self.mean, std=self.std, low=low, high=high)

    def draw(self, rng: random.Random) -> float:
        """A value of the distribution, from *rng*: drawn uniformly between the
        bounds' quantiles and taken through the normal's quantile function, so
        a truncated normal is one draw, not a rejection loop.  Bounds both
        above the mean are drawn between on the mirrored side and mirrored
        back (:meth:`_bounds`), keeping the upper tail's precision."""
        sign, low, high = self._bounds()
        lo = _STANDARD.cdf(low)
        hi = _STANDARD.cdf(high)
        # Kept inside (0, 1), which the quantile function needs: random() can
        # return 0.0, and a far bound can put lo or hi at 0 or 1.
        p = min(max(rng.uniform(lo, hi), 1e-300), 1.0 - 1e-16)
        deviations = _STANDARD.inv_cdf(p)
        value = self.mean + sign * self.std * deviations
        if not math.isfinite(value):
            # std * deviations overflowed though the value it lands on may
            # not (a bound 2 std under a mean of 1e308): scaled down by a
            # power of two, exactly, and back up.
            value = (
                self.mean * _SCALE + sign * (self.std * _SCALE) * deviations
            ) / _SCALE
        # Rounding at a bound may step a hair outside it; and a draw whose true
        # value is beyond the float range is still an infinity, which no
        # parameter takes: a clamp of last resort, which piles those draws at
        # the largest finite float.
        return min(max(value, self.low, -_FLOAT_MAX), self.high, _FLOAT_MAX)


@dataclass(frozen=True)
class ValuesDistribution:
    """A list of values, each a case of its own: enumerated, never drawn.

    Not a distribution a draw takes a value of; a sweep turns every value
    into its own case (:func:`enumerate_values`).
    """

    values: list[float]

    @property
    def low(self) -> float:
        """The least of the values."""
        return min(self.values)

    @property
    def high(self) -> float:
        """The greatest of the values."""
        return max(self.values)


def enumerate_values(
    enumerated: Mapping[str, ValuesDistribution],
) -> list[dict[str, float]]:
    """Every combination of the *enumerated* keys' values: their product.

    The keys in the order *enumerated* has them, the first varying slowest,
    each key's values in the order written: ``{a: [1, 2], b: [10, 20]}`` is
    ``a=1 b=10``, ``a=1 b=20``, ``a=2 b=10``, ``a=2 b=20``.  No key: one
    empty combination.
    """
    combos: list[dict[str, float]] = [{}]
    for key, distribution in enumerated.items():
        grown: list[dict[str, float]] = []
        for combo in combos:
            for value in distribution.values:
                extended = dict(combo)
                extended[key] = value
                grown.append(extended)
        combos = grown
    return combos


#: FNV-1a's 64-bit offset basis: the hash of no text.
FNV_OFFSET = 0xCBF29CE484222325


def fnv1a(text: str, h: int = FNV_OFFSET) -> int:
    """64-bit FNV-1a of *text*'s code points, continuing from the hash *h* of
    the text before it: so a prefix shared by many draws is hashed once.
    Stable across runs and Python versions (``hash()`` of a string is not)."""
    for char in text:
        h ^= ord(char)
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def draw_case(distributions: Mapping[str, Any], h: int) -> dict[str, float]:
    """A value of every distribution of *distributions* (key -> distribution)
    for one draw, *h* being the hash of its identity (:func:`fnv1a`): each
    from a generator seeded with that hash continued by its key."""
    return {
        key: distributions[key].draw(
            random.Random(fnv1a(f"\x1f{key}", h) & 0x7FFFFFFFFFFFFFFF)
        )
        for key in sorted(distributions)
    }


#: The fields each distribution takes.
_FIELDS: dict[str, list[str]] = {
    "uniform": ["type", "low", "high"],
    "normal": ["type", "mean", "std", "low", "high"],
    "values": ["type", "values"],
}


def is_distribution(constraint_list: Sequence[Any]) -> bool:
    """Whether a ``sweep.constraints`` entry (*constraint_list*, its list of
    items) names a distribution: an item whose ``type`` is one of them."""
    return any(
        isinstance(item, Mapping) and _kind(item) in _FIELDS for item in constraint_list
    )


def _kind(spec: Mapping[str, Any]) -> Optional[str]:
    """*spec*'s ``type`` when it is a name; ``None`` for anything else -- a
    list or a mapping, which no ``in _FIELDS`` can hash (#4067), a number,
    a boolean or nothing."""
    kind = spec.get("type")
    return kind if isinstance(kind, str) else None


def _number(key: str, spec: Mapping[str, Any], name: str, default: float) -> float:
    """The distribution field *name* of *key* (*spec*'s), a finite number;
    *default* when it is missing (``math.nan``: required).

    Raises:
        ValueError: If it is required and missing, or not a finite number.
    """
    value = spec.get(name)
    if value is None:
        if math.isnan(default):
            raise ValueError(f"sweep.constraints.{key}.{name} is required")
        return default
    return finite_number_setting(f"sweep.constraints.{key}.{name}", value)


def parse_distribution(key: str, constraint_list: Sequence[Any]) -> Any:
    """The distribution ``sweep.constraints.<key>`` (*constraint_list*) holds.

    Raises:
        ValueError: Naming the key, if the list holds anything but one
            distribution, a field is unknown, missing or not a finite number,
            ``low`` is not below ``high``, ``std`` is not positive, a
            truncated normal's bounds leave it no probability to draw from,
            or ``values`` is not a non-empty list of distinct finite numbers;
            naming the field, if ``type`` is given but is no name (a list, a
            mapping, a number or a boolean).
    """
    spec = constraint_list[0] if len(constraint_list) == 1 else None
    written = spec.get("type") if isinstance(spec, Mapping) else None
    if written is not None and not isinstance(written, str):
        # A list or a mapping would not even hash for ``in _FIELDS`` (#4067).
        raise ValueError(
            f"sweep.constraints.{key}.type must name a distribution (uniform, "
            f"normal or values), got {written!r} ({type(written).__name__})"
        )
    kind: Any = written
    if spec is None or kind not in _FIELDS:
        raise ValueError(
            f"sweep.constraints.{key} draws its value from a distribution, so it "
            "holds that one distribution (- type: uniform, - type: normal or "
            f"- type: values) and nothing else; got {len(constraint_list)} item(s)"
        )
    for name in spec:
        if str(name) not in _FIELDS[kind]:
            raise ValueError(
                f"sweep.constraints.{key}: a {kind} distribution takes "
                f"{', '.join(_FIELDS[kind][1:])}, not {name!r}"
            )
    if kind == "values":
        return _values(key, spec.get("values"))
    if kind == "uniform":
        low = _number(key, spec, "low", math.nan)
        high = _number(key, spec, "high", math.nan)
    else:
        low = _number(key, spec, "low", -math.inf)
        high = _number(key, spec, "high", math.inf)
    if not low < high:
        raise ValueError(
            f"sweep.constraints.{key}: low ({low}) must be below high ({high})"
            + (
                "; for one value, set it as an override instead"
                if kind == "uniform"
                else ""
            )
        )
    if kind == "uniform":
        return UniformDistribution(low=low, high=high)
    std = _number(key, spec, "std", math.nan)
    if not std > 0.0:
        raise ValueError(f"sweep.constraints.{key}: std must be above 0, got {std}")
    normal = NormalDistribution(
        mean=_number(key, spec, "mean", math.nan), std=std, low=low, high=high
    )
    if not normal.mass() > 1e-12:
        raise ValueError(
            f"sweep.constraints.{key}: [{low}, {high}] is too far into the tail of "
            f"a normal of mean {normal.mean} and std {std} to draw from"
        )
    return normal


def _values(key: str, raw: Any) -> ValuesDistribution:
    """``sweep.constraints.<key>``'s ``values`` (*raw*), checked.

    Raises:
        ValueError: Naming the key, if *raw* is not a list, is empty, holds
            something that is no finite number (a boolean, a blank, a word),
            or holds a value twice -- or two values that its overrides would
            write alike, rounded to 1e-9, or a value with more than 9
            decimals, which its override would write as another.
    """
    where = f"sweep.constraints.{key}.values"
    if (
        raw is None
        or isinstance(raw, (str, bytes, Mapping))
        or not hasattr(raw, "__iter__")
    ):
        raise ValueError(f"{where} must be a list of numbers, got {raw!r}")
    values = [
        finite_number_setting(f"{where}[{index}]", value)
        for index, value in enumerate(raw)
    ]
    if not values:
        raise ValueError(f"{where} is empty: list at least one value (each is a case)")
    # A case's override writes its value rounded to 1e-9
    # (:func:`.grid.number_text`): two values that round alike would be one
    # case run twice (#2813), and a value rounding changes would run a value
    # the list does not hold (#3658).  Rounded values are distinct exactly
    # when their override texts are.
    seen: dict[float, int] = {}
    for index, value in enumerate(values):
        rounded = round(value, 9)
        if rounded in seen:
            first = seen[rounded]
            if values[first] == value:
                raise ValueError(f"{where}[{index}] repeats the value {value:g}")
            raise ValueError(
                f"{where}[{index}] ({value!r}) and {where}[{first}] "
                f"({values[first]!r}) are the same value once rounded to 9 "
                "decimals, as a case's override writes it; list values that "
                "differ once rounded to 9 decimals"
            )
        if rounded != value:
            raise ValueError(
                f"{where}[{index}] ({value!r}) has more than 9 decimals: a "
                f"case's override writes it rounded to 9 decimals, {rounded!r}, "
                "which the list does not hold; list values of 9 decimals or "
                "fewer (rescale the parameter for a finer step)"
            )
        seen[rounded] = index
    return ValuesDistribution(values=values)
