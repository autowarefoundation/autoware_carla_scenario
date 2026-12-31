"""Sample concrete scenarios from an ODD (openodd's sampler, with this framework's knobs).

What the sampler can draw are the attributes a run *sets*, and three things
say which, none of them knowing the others:

* the ODD maps an attribute onto a scenario measure
  (:func:`~.scenario_measure.scenario_measure`, ``measure:`` in a binding
  file) -- its taxonomy onto the framework's fixed measure keys;
* the scenario says which of its parameters sets a measure, and what it can
  stage, under ``controls`` in its config -- keyed by measure, not by the
  ODD's taxonomy::

      controls:
        vehicle_ahead_gap_m: {key: scenario.npc_gap_m, target: measure, range: [2, 30]}

  A control is a raw setting by default (``target: setting``): the drawn
  value is written as ``value * scale + offset``, a mapping the scenario's
  author vouches for.  ``target: measure`` says the key takes the measure
  itself, as it should read at the start, and the scenario solves for the
  placement that makes it so (:mod:`autoware_carla_scenario.placement`):
  the value is written unchanged, so ``scale``, ``offset``, ``integer`` and
  ``values`` are refused (:func:`controls_from_mapping`);

* the conditions -- the rainfall rate, the visibility through the fog, the
  time of day -- are set for every scenario through the ``environment``
  config, which the built-in probes :func:`~.probes.rainfall_rate_mm_h`,
  :func:`~.probes.fog_visibility_range_m` and :func:`~.probes.time_of_day`
  have knobs on (:data:`DEFAULT_KNOBS`); CARLA's weather fields follow from
  them by the weather rules, drawn with each case as effects at a quantile of
  their own (:func:`~.backend.weather_effects`).

A sweep's ``knobs``, keyed by the ODD's attributes, replace them attribute by
attribute. Attributes nothing sets are left open. See openodd's
:mod:`openodd.sampler` for how cases are drawn.

The road's grip is no attribute of an ODD but follows one: the water the
conditions drawn leave on the road bounds it
(:func:`~autoware_carla_scenario.actions.environment.tire_friction_range`).
Each case is given where in that range its grip is,
``environment.tire_friction_quantile``, a parameter of the case
(``quantile(tire_friction_quantile)``, :data:`QUANTILE_DRAWS`): a root node
of the rules, uniform on [0, 1], written by an effect as the weather fields
are, so the same sweep draws the same grip and the flaky search moves it
(#1995); ``tire_friction: false`` in the sweep leaves it at the middle,
and so does a sweep whose sampler sets nothing of the ODD, or a case whose
overrides set the quantile or the grip (``environment.tire_friction``)
itself.

How far drivers see follows the conditions the same way (the weather rules'
``visibility``): night, rain and fog shorten it.  Each case is given where in that range its visibility
is, ``environment.visibility_quantile`` (``quantile(visibility_quantile)``),
drawn the same way -- but only where the case, the sweep or the config sets a cause
the rules' ``visibility`` reads, directly or through the quantities it reads
(:func:`_visibility_cause_keys`): without one
the run derives no visibility, and the quantile would place nothing (#3391);
``visibility: false`` in the sweep leaves it at the middle.  A
traffic backend that models drivers' sight (``sumo``) holds its traffic to
it.  An ODD that names the visibility itself (the ``visibility`` probe) sets
it through its knob, ``environment.visibility_m``, whatever the weather.

With ``weights`` in the sweep (module -> share, or a YAML file of them),
openodd's weighted strategy puts that share of the cases in each module
named: ``{heavy_rain: 0.3}`` draws 30% of them in heavy rain
(:func:`weights_from_config`).

With ``flaky`` in the sweep, openodd's :class:`~openodd.FlakySearch` draws
part of each batch where a small change flips the outcome, learning from the
runs in ``coverage_from`` that recorded their case and outcome. Every drawn
case travels to its run encoded (:func:`encode_case`), and the run records it,
with its outcome, in its coverage file.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from openodd.flaky import FlakyMetrics, FlakySearch, ParameterSpace
from openodd.sampler import OddDraws, OddKnob, OddSample, knobs_from_mapping
from openodd.sampler import OddSampler as _OddSampler

from ..config_flags import check_flag
from ..route.model import _whole_number
from ..seed import DEFAULT_SEED, check_seed
from ..value_text import shown
from ..weather_inputs import CAUSE_SETTINGS
from ..weather_rules import _ancestors
from openodd import Rules, RulesError

from .backend import (
    CARLA_BACKEND,
    DEFAULT_KNOBS,
    CarlaBackend,
    _attribute_knobs,
    _effect_control,
    weather_effects,
)
from .control_fields import (
    CONTROL_TARGETS,
    FLAKY_FIELDS,
    ODD_CASE_KEY,
    SAMPLE_FIELDS,
    TIRE_FRICTION_KEY,
    VISIBILITY_KEY,
)
from .model import OddDefinition
from .traffic_ranges import PARAMETER_RANGES, knob_key, probe_name

__all__ = [
    "DEFAULT_KNOBS",
    "FLAKY_LIMITS",
    "MAX_SAMPLE_COUNT",
    "ODD_CASE_KEY",
    "OddDraws",
    "OddCase",
    "OddKnob",
    "OddSample",
    "OddSampler",
    "decode_case",
    "encode_case",
    "CONTROL_TARGETS",
    "controls_from_mapping",
    "knobs_from_mapping",
    "check_sample_settings",
    "case_settings",
    "key_name",
    "QUANTILE_DRAWS",
    "sample_count",
    "sample_coverage_paths",
    "sample_draws",
    "sample_flaky",
    "sample_knobs",
    "sample_odd",
    "sample_strategy",
    "sample_seed",
    "sampler_from_config",
    "scenario_backend",
    "seed_setting",
    "search_from_config",
    "TIRE_FRICTION_KEY",
    "weights_from_config",
    "VISIBILITY_KEY",
    "whole_number_setting",
]

#: A case drawn from the ODD and the space it was drawn in: what a run records.
OddCase = tuple[OddSample, ParameterSpace]


class OddSampler(_OddSampler):
    """openodd's sampler, with the CARLA backend's knobs by default, and the
    CARLA weather fields that follow from the conditions the ODD names as
    effects drawn with each case (:func:`~.backend.weather_effects`).

    The ``coverage`` it aims past is read as the scenario measures' current
    definitions read it: the items of a measure past its first version only
    as that version wrote them
    (:func:`~autoware_carla_scenario.coverage.collector.current_measure_coverage`,
    docs/odd.md, "Measure versions")."""

    def __init__(
        self,
        odd: OddDefinition,
        knobs: Optional[Mapping[str, OddKnob]] = None,
        **kw: Any,
    ) -> None:
        from ..coverage.collector import current_measure_coverage  # noqa: PLC0415

        kw.setdefault("backend", CARLA_BACKEND)
        if kw.get("controls"):
            kw["controls"] = _unreplaced_controls(
                odd, knobs or {}, kw["controls"], kw["backend"]
            )
        if "effects" not in kw:
            kw["effects"] = weather_effects(
                odd,
                kw["backend"].active_rules,
                knobs=knobs,
                controls=kw.get("controls"),
                backend=kw["backend"],
            )
        if kw.get("coverage") is not None:
            kw["coverage"] = current_measure_coverage(kw["coverage"], odd)
        super().__init__(odd, knobs, **kw)


def _unreplaced_controls(
    odd: OddDefinition,
    knobs: Mapping[str, OddKnob],
    controls: Mapping[str, OddKnob],
    backend: Any,
) -> dict[str, OddKnob]:
    """*controls* (the scenario's) less those a sweep's knob (*knobs*, by
    attribute) replaces: a control writing a node of the rules that an
    attribute with a knob of *knobs* measures.  Such a control is no knob of
    the attribute (:meth:`CarlaBackend.knob`), so openodd would draw it as an
    effect too, writing its setting over the knob's value; an explicit knob
    replaces it, as it replaces any control an attribute reads (#2072).
    The sampler and :func:`case_settings` both draw with what is left."""
    if not knobs or not isinstance(backend, CarlaBackend):
        return dict(controls)
    replaced = {
        id(control)
        for attribute in odd.attributes
        if attribute.name in knobs
        for control in [_effect_control(attribute, controls)]
        if control is not None
    }
    return {
        name: control
        for name, control in controls.items()
        if id(control) not in replaced
    }


def scenario_backend(
    rules: Optional[Mapping[str, Any]], environment_rules: Any = None
) -> CarlaBackend:
    """The CARLA backend a scenario's cases are drawn with: the shared
    network (:mod:`~autoware_carla_scenario.weather_rules`) -- the default
    rules, with *environment_rules*, the config's ``environment.rules`` (a
    file, or ``{default, vehicles}``), followed over them as a run follows
    them (:func:`~autoware_carla_scenario.weather_rules.use_weather_rules`:
    its ``default``; the ``vehicles`` entries give a vehicle's grip alone,
    which no case draws) -- and, with *rules* -- the scenario's
    ``scenario_rules``, a rule document -- the nodes the scenario adds to it
    (openodd's ``Backend.add_rules``): what it sets up, such as the gap to a
    vehicle about to cut in, which its ``controls`` write by ``quantity``.
    A backend of its own, never the process's
    :data:`~.backend.CARLA_BACKEND`, so the CARLA weather a case is given
    follows the rules its run follows, not those an earlier run left, and
    one scenario's nodes never reach another's draws.

    Raises:
        openodd.RulesError: When *rules* is not a rule document, or defines a
            node the shared network defines, or *environment_rules* is not of
            the form a run reads or its file cannot be read
            (:func:`~autoware_carla_scenario.weather_rules.check_weather_rules`).
    """
    from ..weather_rules import check_weather_rules  # noqa: PLC0415

    default, _vehicles = check_weather_rules(environment_rules)
    backend = CarlaBackend()
    if default is not None:
        backend.use_rules(str(default))
    if rules:
        backend.add_rules(Rules.from_text(yaml.safe_dump(dict(rules), sort_keys=False)))
    return backend


def controls_from_mapping(
    raw: Optional[Mapping[str, Any]], key: str = "controls"
) -> dict[str, OddKnob]:
    """Knobs from config, by name: :func:`knobs_from_mapping`, plus ``target``.

    *raw* is ``None`` (no knobs) or a mapping, the config's *key*
    (``controls``, ``sweep.odd_sample.knobs``), which an error names.

    ``target: setting`` (the default, as is ``target: null``) is a raw
    setting, as without it.
    ``target: measure`` declares that the key takes the measure's value at the
    start itself -- the scenario solves for the placement that makes the
    measure read it (:mod:`autoware_carla_scenario.placement`) -- so it is
    written unchanged: such a control may not have ``scale``, ``offset``,
    ``integer`` or ``values``.  ``range`` and ``limits`` it keeps.

    A field given ``null`` is one not given: its default.

    Raises:
        ValueError: On a *raw* that is no mapping (``false``, a list); a
            :class:`~.controls.ControlsError` (a ``ValueError``) naming each
            field's full path (``<key>.<name>.<field>``) on what
            :func:`~.controls.control_errors` finds: an unknown field or
            ``target``, a missing or empty ``key``, a ``target: measure``
            control that maps the value, an ``integer`` that is no boolean, an
            empty ``quantity``, ``values`` that are no mapping, a ``scale`` or
            ``offset`` that is no number, a ``range`` or ``limits`` that is no
            pair or has an end a float cannot hold; or what
            :func:`knobs_from_mapping` refuses.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{key}: expected a mapping of name -> knob, got {shown(raw)}")
    # Checked here, with each field's path, before openodd reads them: it
    # takes `integer: "false"` as true and `values: false` as none, and
    # raises a bare TypeError on `scale: null` (#2226).  An unknown target,
    # and a `target: measure` control that maps the value, are refused here
    # too, so what is left below is a valid target (#2269).
    from .controls import ControlsError, control_errors  # noqa: PLC0415

    errors = control_errors(raw, key)
    if errors:
        raise ControlsError(errors)
    plain: dict[str, Any] = {}
    for name, spec in raw.items():
        # A field given null is one not given: its default (#2226).  The
        # target is the knob's own business no further: a setting (also when
        # not given or null, #2171) and a measure are both written as given.
        # openodd names a knob str(name): a bare ValueError for an integer
        # too long for it (#2974).
        label = key_name(name)
        if label in plain:
            raise ValueError(f"{key}: duplicate knob name after conversion: {label!r}")
        plain[label] = (
            {k: v for k, v in spec.items() if v is not None and k != "target"}
            if isinstance(spec, Mapping)
            else spec
        )
    return knobs_from_mapping(plain)


def weights_from_config(
    raw: Union[str, Path, Mapping[str, Any], None], base_dir: Optional[Path] = None
) -> Optional[dict[str, float]]:
    """The shares of ``sweep.odd_sample.weights``: module -> the fraction of
    the cases in it, given inline or as the path of a YAML file holding that
    mapping (relative to *base_dir*). ``None`` when not given.

    The modules are the ODD's own, named in its OpenODD files: the shares do
    not name its taxonomy (docs/odd.md, "Sampling by shares of the ODD").

    Raises:
        ValueError: When the file cannot be read, is not UTF-8 or not YAML,
            holds an integer too long to read, or when it or the mapping is
            not module -> number.
    """
    if raw is None:
        return None
    if isinstance(raw, (str, Path)):
        path = Path(raw)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        # A file that is not there, not UTF-8 (UnicodeDecodeError), not YAML,
        # or with an integer of more digits than Python turns from text
        # (PyYAML's int constructor raises a bare ValueError,
        # sys.get_int_max_str_digits()) is refused with the key, on one line
        # (a YAML error's text spans several, with a caret diagram), as the
        # docstring promises (#1703).
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        # RecursionError: a file nested too deep (#2972).
        except (OSError, ValueError, yaml.YAMLError, RecursionError) as e:
            reason = " ".join(str(e).split()) or type(e).__name__
            raise ValueError(
                f"sweep.odd_sample.weights: cannot read {path}: {reason}"
            ) from e
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"sweep.odd_sample.weights: {path} must hold module -> share"
            )
    if not isinstance(raw, Mapping):
        raise ValueError(
            "sweep.odd_sample.weights: expected module -> share, or a YAML file of them"
        )
    weights: dict[str, float] = {}
    for module, share in raw.items():
        # shown(): neither a module nor a share is written with str() or
        # repr() alone, which raise for an integer too long to write, or a
        # value nested too deep (#2972).
        try:
            name = str(module)
        except (ValueError, RecursionError):
            name = shown(module)
        if isinstance(share, bool) or not isinstance(share, (int, float)):
            raise ValueError(
                f"sweep.odd_sample.weights: the share of {name} must be a number, "
                f"got {shown(share)}"
            )
        try:
            number = float(share)
        except OverflowError:
            # An integer too large for a float (#2972).
            raise ValueError(
                f"sweep.odd_sample.weights: the share of {name} is an integer "
                "too large for a number"
            ) from None
        weights[name] = number
    return weights


def sampler_from_config(
    raw: Mapping[str, Any],
    *,
    odd: Union[str, OddDefinition, None] = None,
    controls: Optional[Mapping[str, Any]] = None,
    base_dir: Optional[Path] = None,
    drawn: Optional[OddDraws] = None,
    rules: Optional[Mapping[str, Any]] = None,
    environment_rules: Any = None,
    config_value: Optional[Callable[[str], Any]] = None,
) -> tuple[OddSampler, Optional[int]]:
    """An :class:`OddSampler` and the case count, from a ``sweep.odd_sample``
    mapping without ``flaky`` (see :func:`search_from_config`).

    Raises:
        ValueError: On an unknown field, a ``flaky`` :func:`sample_flaky`
            refuses, or one that asks for a flaky search (``true``, any
            mapping, ``{}`` included), which needs :func:`search_from_config`.
    """
    if sample_flaky(raw) is not None:
        raise ValueError("sweep.odd_sample.flaky needs search_from_config()")
    sampler, _, count = search_from_config(
        raw,
        odd=odd,
        controls=controls,
        base_dir=base_dir,
        drawn=drawn,
        rules=rules,
        environment_rules=environment_rules,
        config_value=config_value,
    )
    return sampler, count


def seed_setting(key: str, value: Any) -> Optional[int]:
    """The seed a config sets under *key* (the run's ``seed``,
    ``sweep.odd_sample.seed``), checked; ``None`` when it is null.

    A seed is a non-negative whole number, as a route search's counts are
    (docs/logical_scenarios.md): ``2`` or ``2.0``, not ``2.5``, a boolean or
    a string that is no integer -- ``int()`` alone would run ``1.9`` and
    ``true`` as seed 1 -- and from 0 to
    :data:`~autoware_carla_scenario.seed.MAX_SEED` (``2**31 - 1``), the range
    CARLA's pedestrian seed and SUMO's ``--seed`` both take
    (:func:`~autoware_carla_scenario.seed.check_seed`).

    Raises:
        ValueError: naming *key*, when *value* is not such a number.
    """
    number = whole_number_setting(key, value)
    if number is None:
        return None
    # check_seed() refuses a negative one, naming the key.
    return check_seed(key, number)


def whole_number_setting(
    key: str, value: Any, *, minimum: Optional[int] = None
) -> Optional[int]:
    """The whole number a config sets under *key*, checked; ``None`` when it
    is null.

    ``2`` or ``2.0`` (or the string ``"2"``), not ``2.5``, a boolean, a blank
    or any other string -- ``int()`` alone would read ``1.9`` and ``true`` as
    1 -- and, with *minimum*, not below it.  What every whole-number setting a
    run reads goes through: its seeds (:func:`seed_setting`), and the
    ``background_traffic`` and ``server`` counts.

    Raises:
        ValueError: naming *key*: ``<key> must be a whole number, got ...``,
            or ``<key> must be >= <minimum>, got ...``.
    """
    if value is None:
        return None
    number = _whole_number(key, value)
    if number is None:  # A blank string, which no whole number is.
        raise ValueError(f"{key} must be a whole number, got {shown(value)}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {shown(value)}")
    return number


def sample_seed(raw: Mapping[str, Any]) -> int:
    """The seed of a ``sweep.odd_sample`` mapping: its ``seed``, or
    :data:`~autoware_carla_scenario.seed.DEFAULT_SEED` when it is not given or
    null (:func:`~autoware_carla_scenario.sweeper.expand.expand_sweep` fills a
    null one in with the run's first).

    Raises:
        ValueError: When it is not a non-negative whole number
            (:func:`seed_setting`).
    """
    seed = seed_setting("sweep.odd_sample.seed", raw.get("seed"))
    return DEFAULT_SEED if seed is None else seed


#: The most cases ``sweep.odd_sample.count`` may draw.  openodd's sampler
#: reserves room for every case up front, so a count of about 2**32 aborts the
#: process (a failed allocation) and one near ``sys.maxsize`` raises a
#: ``PanicException``, which no ``except Exception`` catches (#2975).  Each
#: case drawn holds some 10 kB and takes a fraction of a millisecond to draw
#: (about 1 GB and half a minute for this many), and is a run of its own: a
#: million cases of a minute each would take two years.
MAX_SAMPLE_COUNT = 100_000

#: The largest value each whole-number option of ``sweep.odd_sample.flaky``
#: may take (openodd's defaults in brackets).  openodd's ``FlakinessModel``
#: assesses a case with a Gaussian process over the case and its
#: ``perturbations`` neighbours, and allocates their joint covariance up front:
#: (perturbations + 1)**2 doubles, so 100000 asked for 80 GB and aborted the
#: process with a failed allocation, which no ``except`` catches (#4541).  At
#: 4096 (32) an assessment peaks at about 0.4 GB and takes some ten seconds
#: (the factorization is cubic), and a search makes ``pool`` of them per case
#: it explores.  ``directions`` (16) holds about 56 bytes and takes some 10 us
#: per direction and assessment: 100000 is 6 MB and a second.  ``draws``
#: (256) takes no memory of its own but time in proportion to it (and to
#: ``perturbations``): 10**6 is some two seconds an assessment at the default
#: ``perturbations``.  ``pool`` and ``coverage_depth`` cost time, not memory
#: held at once: up to ``sys.maxsize``, the machine integer openodd takes.
FLAKY_LIMITS: dict[str, int] = {
    "pool": sys.maxsize,
    "coverage_depth": sys.maxsize,
    "draws": 1_000_000,
    "directions": 100_000,
    "perturbations": 4096,
}


def sample_count(raw: Mapping[str, Any]) -> Optional[int]:
    """How many cases a ``sweep.odd_sample`` mapping draws: its ``count``, or
    ``None`` (one per base case) when it is not given or null.

    A whole number, at least 1: ``int()`` alone would draw two cases for
    ``2.7``, and a count of 0 draws no case, a sweep refused anyway
    (:data:`~autoware_carla_scenario.sweeper.expand.EMPTY_SWEEP_MESSAGE`) but
    for a reason it would not name.

    Raises:
        ValueError: naming ``sweep.odd_sample.count``, when it is not a whole
            number of at least 1, or is above :data:`MAX_SAMPLE_COUNT`.
    """
    value = raw.get("count")
    if value is None:
        return None
    try:
        count = _whole_number("sweep.odd_sample.count", value)
    except ValueError:
        count = None  # Refused below, with the bound.
    if count is None or count < 1:
        raise ValueError(
            f"sweep.odd_sample.count must be a whole number of at least 1, got {shown(value)}"
        )
    if count > MAX_SAMPLE_COUNT:
        # openodd's sampler takes the count as a machine integer (a bare
        # OverflowError above sys.maxsize, #2974) and reserves room for that
        # many cases: a panic or an aborted process below it (#2975).
        raise ValueError(
            f"sweep.odd_sample.count must be at most {MAX_SAMPLE_COUNT}, "
            f"got {shown(value)}"
        )
    return count


#: The switches of ``sweep.odd_sample`` that say whether each case draws its
#: grip and its visibility: the quantiles of :data:`QUANTILE_DRAWS`, which
#: :func:`search_from_config` adds to the rules as root nodes.
SAMPLE_DRAWS = ("tire_friction", "visibility")


def sample_draws(raw: Mapping[str, Any], name: str) -> bool:
    """Whether a ``sweep.odd_sample`` mapping draws *name* for each case, one
    of :data:`SAMPLE_DRAWS`: true when not given or null, else its value read
    strictly (:func:`~autoware_carla_scenario.config_flags.check_flag`), so
    ``"false"``, ``"off"`` and ``0`` turn the draw off.

    Raises:
        ValueError: naming ``sweep.odd_sample.<name>``, when it is not true
            or false (``"ture"``, ``2``).
    """
    value = raw.get(name)
    if value is None:
        return True
    return check_flag(f"sweep.odd_sample.{name}", value)


def sample_coverage_paths(raw: Mapping[str, Any]) -> list[Union[str, Path]]:
    """A ``sweep.odd_sample`` mapping's ``coverage_from``: the paths it
    names, one path or a list of them; none when not given or null.

    Raises:
        ValueError: naming ``sweep.odd_sample.coverage_from``, when it is
            neither a path nor a list of paths (``false``, ``5``, ``[5]``).
    """
    # Only a missing key or null names no coverage: false, 0 or "" is not a
    # path (#2134).
    value = raw.get("coverage_from")
    if value is None:
        return []
    items = (
        [value]
        if isinstance(value, (str, Path))
        else list(value)
        if isinstance(value, Sequence)
        else None
    )
    if items is None or not all(
        isinstance(item, (str, Path)) and str(item) for item in items
    ):
        raise ValueError(
            "sweep.odd_sample.coverage_from: expected a path or a list of "
            f"paths, got {shown(value)}"
        )
    return items


def sample_odd(
    raw: Mapping[str, Any], odd: Union[str, Path, OddDefinition, None] = None
) -> Union[str, Path, OddDefinition, None]:
    """The ODD a ``sweep.odd_sample`` mapping draws from: its ``odd``, or
    *odd* (the run's) when it is not given or null.

    Raises:
        ValueError: naming ``sweep.odd_sample.odd``, when it is neither an
            ODD nor a name or path of one (``false``, ``0``, ``""``) (#2171).
    """
    value = raw.get("odd")
    if value is None:
        return odd
    if isinstance(value, OddDefinition):
        return value
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(
            f"sweep.odd_sample.odd: expected the name or path of an ODD, got {shown(value)}"
        )
    return value


def sample_knobs(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """A ``sweep.odd_sample`` mapping's ``knobs`` as given, by attribute;
    none when not given or null.

    Raises:
        ValueError: naming ``sweep.odd_sample.knobs``, when it is not a
            mapping (``false``, a list) (#2171).
    """
    value = raw.get("knobs")
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            f"sweep.odd_sample.knobs: expected a mapping of name -> knob, got {shown(value)}"
        )
    return value


def sample_strategy(raw: Mapping[str, Any]) -> Optional[str]:
    """A ``sweep.odd_sample`` mapping's ``strategy``; ``None`` (openodd's
    default) when not given or null.

    Raises:
        ValueError: naming ``sweep.odd_sample.strategy``, when it is not a
            name (``false``, ``0``, ``""``) (#2171).  openodd refuses an
            unknown name.
    """
    value = raw.get("strategy")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"sweep.odd_sample.strategy: expected the name of a strategy, got {shown(value)}"
        )
    return value


def _field_list(fields: set[Any]) -> str:
    """The unknown fields of a ``sweep.odd_sample`` mapping as an error
    message lists them: ``['a', 'b']``, as ``sorted()`` of the names would
    show it -- or, when ``sorted()`` cannot compare them, the strings in its
    order and the others after them, ordered by how each is shown -- so that a YAML key that is no
    string (``5:``, a date) neither makes ``sorted()`` raise a bare
    ``TypeError`` nor, an integer too long for ``repr()``, a bare
    ``ValueError`` (#2974)."""
    try:
        ordered = sorted(fields)
    except TypeError:
        ordered = sorted(
            fields,
            key=lambda field: (
                (0, field) if isinstance(field, str) else (1, shown(field))
            ),
        )
    return "[" + ", ".join(shown(field) for field in ordered) + "]"


def key_name(key: Any) -> str:
    """The name a config's mapping key goes by: ``str(key)`` (``5`` for
    YAML's ``5:``, ``2020-01-01`` for a date), or, for an integer too long for
    ``str()``, how :func:`~autoware_carla_scenario.value_text.shown` describes
    it, not a bare ``ValueError`` (#2974)."""
    try:
        return str(key)
    except ValueError:
        return shown(key)


def sample_flaky(raw: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """A ``sweep.odd_sample`` mapping's ``flaky``: the options of the flaky
    search it asks for (:data:`FLAKY_FIELDS`), ``{}`` for the defaults, or
    ``None`` for no flaky search.

    ``flaky`` is a mapping of options or a switch.  Not given or null is no
    search; a mapping is a search with those options (``{}``, though falsy,
    the defaults).  Anything else is read as the sibling switches
    ``tire_friction`` and ``visibility`` are
    (:func:`~autoware_carla_scenario.config_flags.check_flag`), so a Hydra
    override or an ``${oc.env:...}`` that hands it as text means what it
    says: true (``true``, ``"true"``, ``"on"``, ``1``) is the defaults, false
    (``false``, ``"false"``, ``"off"``, ``0``) no search (#2269).

    Raises:
        ValueError: naming ``sweep.odd_sample.flaky`` and the value, when it
            is neither a mapping nor true or false (``""``, ``"ture"``,
            ``2``, ``[]``), or a mapping with a field not in
            :data:`FLAKY_FIELDS`; naming the option, when one is not what
            it takes (a whole-number option above its
            :data:`FLAKY_LIMITS`, #4541).
    """
    value = raw.get("flaky")
    if value is None:
        return None
    if isinstance(value, Mapping):
        unknown = set(value) - FLAKY_FIELDS
        if unknown:
            raise ValueError(
                f"sweep.odd_sample.flaky: unknown fields {_field_list(unknown)}"
            )
        options = dict(value)
        for field, raw_option in value.items():
            path = f"sweep.odd_sample.flaky.{field}"
            if field == "scenario":
                continue
            if field in FLAKY_LIMITS:
                limit = FLAKY_LIMITS[field]
                count = whole_number_setting(path, raw_option, minimum=0)
                if count is None or count > limit:
                    # Above its limit, openodd aborts the process trying to
                    # allocate it, or spends days on it (#4541).
                    raise ValueError(
                        f"{path} must be a whole number between 0 and {limit}, "
                        f"got {shown(raw_option)}"
                    )
                options[field] = count
                continue
            try:
                number = float(raw_option)
            except (TypeError, ValueError, OverflowError):
                number = math.nan
            if isinstance(raw_option, bool) or not math.isfinite(number):
                raise ValueError(
                    f"{path} must be a finite number, got {shown(raw_option)}"
                )
            if field == "explore_fraction" and not 0 <= number <= 1:
                raise ValueError(f"{path} must be in [0, 1]")
            options[field] = number
        return options
    try:
        on = check_flag("sweep.odd_sample.flaky", value)
    except ValueError:
        raise ValueError(
            "sweep.odd_sample.flaky: expected a mapping, or true or false, "
            f"got {shown(value)}"
        ) from None
    return {} if on else None


def check_sample_settings(raw: Mapping[str, Any]) -> None:
    """Refuse a ``sweep.odd_sample`` mapping's ``seed``, ``count``,
    ``tire_friction``, ``visibility``, ``coverage_from``, ``odd``, ``knobs``,
    ``strategy``, ``weights`` and ``flaky`` when drawing from it would
    (:func:`sample_seed`, :func:`sample_count`, :func:`sample_draws`,
    :func:`sample_coverage_paths`, :func:`sample_odd`, :func:`sample_knobs`
    and :func:`controls_from_mapping`, :func:`sample_strategy`,
    :func:`weights_from_config`, :func:`sample_flaky`): read before anything is drawn, built or
    resolved.  ``weights`` given as the path of a file is read when the
    sampler is built, against its base directory; here only a path that is
    empty is refused.

    Raises:
        ValueError: naming the key of the value refused.
    """
    sample_seed(raw)
    sample_count(raw)
    for name in SAMPLE_DRAWS:
        sample_draws(raw, name)
    sample_coverage_paths(raw)
    sample_odd(raw)
    controls_from_mapping(sample_knobs(raw), "sweep.odd_sample.knobs")
    sample_strategy(raw)
    sample_flaky(raw)
    weights = raw.get("weights")
    if isinstance(weights, (str, Path)):
        if not str(weights).strip():
            raise ValueError(
                "sweep.odd_sample.weights: expected module -> share, or a YAML "
                f"file of them, got {shown(weights)}"
            )
    else:
        # Inline (or of no type it takes): checked now, as it will be read
        # (#2226), not once the ODD is resolved and the coverage loaded.
        weights_from_config(weights)


def search_from_config(
    raw: Mapping[str, Any],
    *,
    odd: Union[str, OddDefinition, None] = None,
    controls: Optional[Mapping[str, Any]] = None,
    base_dir: Optional[Path] = None,
    drawn: Optional[OddDraws] = None,
    rules: Optional[Mapping[str, Any]] = None,
    environment_rules: Any = None,
    config_value: Optional[Callable[[str], Any]] = None,
    sweep_keys: Collection[str] = (),
) -> tuple[OddSampler, Optional[FlakySearch], Optional[int]]:
    """An :class:`OddSampler`, the flaky search over it (``None`` without
    ``flaky``), and the case count (``None`` when not given), from a
    ``sweep.odd_sample`` mapping.

    Fields: ``count``, ``seed`` (:data:`~autoware_carla_scenario.seed.DEFAULT_SEED`
    when not given or null), ``strategy`` (``weighted`` with ``weights``,
    else ``uniform``, when not given), ``odd`` (else *odd*, the
    run's), ``coverage_from`` (paths to earlier runs' coverage files or
    directories: the coverage ``strategy: coverage`` aims past, and the runs
    the flaky search learns from), ``knobs``, ``weights``
    (:func:`weights_from_config`), and ``flaky``
    (:data:`FLAKY_FIELDS`; ``{}`` or ``true`` for the defaults).

    *controls* are the scenario's own (its config's ``controls``), keyed by
    the scenario measures its parameters set. *drawn*, in a batch, holds the
    cases the earlier scenarios drew; the sampler goes on from those drawn
    from its ODD. The caller records its own cases in it once drawn.
    *rules* (the config's ``scenario_rules``) and *environment_rules* (its
    ``environment.rules``) are the rules the cases are drawn by
    (:func:`scenario_backend`): the CARLA weather a case is given follows
    the rules its run follows.  *config_value* reads a key of the scenario's
    config (``None`` for one it does not set): where a case draws a traffic
    parameter's std but not its mean, the config must give the mean
    (:func:`_refuse_lone_stds`); without it, none is given.  *sweep_keys*
    are the keys the sweep itself sets in a case besides the ODD's draw (its
    grid, its distributions, a lanelet case's bindings): a cause of the
    visibility among them, or one *config_value* gives, has the visibility's
    quantile drawn (:func:`_derives_visibility`, #3391).

    Raises:
        ValueError: On a case that would draw a traffic parameter's std
            while neither the case nor *config_value* gives its mean
            (:func:`_refuse_lone_stds`), an unknown field, a ``seed`` or
            ``count`` that is not a whole number, a ``tire_friction`` or ``visibility`` that
            is not true or false, or a ``coverage_from`` that is not a path
            or a list of paths, an ``odd`` that names no ODD, ``knobs`` or
            *controls* that are no mapping, a ``strategy`` that is no name,
            or a ``flaky`` that is neither a mapping of :data:`FLAKY_FIELDS`
            nor true or false (:func:`sample_flaky`,
            :func:`check_sample_settings`).
    """
    from ..coverage.collector import current_measure_coverage  # noqa: PLC0415
    from ..coverage.report import load_and_merge  # noqa: PLC0415
    from .registry import resolve_odd  # noqa: PLC0415

    unknown = set(raw) - SAMPLE_FIELDS
    if unknown:
        raise ValueError(f"sweep.odd_sample: unknown fields {_field_list(unknown)}")
    # Before the ODD is resolved or any coverage read.
    check_sample_settings(raw)
    seed = sample_seed(raw)
    count = sample_count(raw)
    flaky = sample_flaky(raw)
    definition = resolve_odd(sample_odd(raw, odd))
    coverage = None
    paths = sample_coverage_paths(raw)
    resolved = [
        Path(p) if Path(p).is_absolute() or base_dir is None else base_dir / Path(p)
        for p in paths
    ]
    if resolved:
        coverage = load_and_merge(resolved)
    strategy = sample_strategy(raw)
    knobs = controls_from_mapping(sample_knobs(raw), "sweep.odd_sample.knobs")
    scenario_controls = controls_from_mapping(controls)
    backend = scenario_backend(rules, environment_rules)
    # The grip's and the visibility's quantiles, drawn with each case as
    # parameters of it (effects of root nodes, uniform on [0, 1]), so the
    # flaky search sees and moves them as it moves the weather effects'
    # (#1995) -- unless a knob already sets them, or what they place.  Not
    # for a sampler that sets nothing else: openodd refuses one that draws
    # nothing of the ODD, and the quantiles alone would hide that.  Nor
    # the visibility's for a case whose run derives none: one that neither
    # it nor the config names a cause of (#3391).
    written = case_settings(definition, knobs, scenario_controls, backend)
    _refuse_lone_stds(written, config_value)
    nodes = [
        quantity
        for name, key, quantity, fixed in QUANTILE_DRAWS
        if written
        and sample_draws(raw, name)
        and not set(written) & {key, *fixed}
        and (
            name != "visibility"
            or _derives_visibility(backend, written, config_value, sweep_keys)
        )
    ]
    if nodes:
        backend.add_rules(
            Rules.from_text(
                yaml.safe_dump(_rules_with_quantiles(rules, nodes), sort_keys=False)
            )
        )
        scenario_controls = {
            **scenario_controls,
            **{
                f"sweep.odd_sample.{name}": OddKnob(key, quantity=quantity)
                for name, key, quantity, _fixed in QUANTILE_DRAWS
                if quantity in nodes
            },
        }
    sampler = OddSampler(
        definition,
        knobs,
        controls=scenario_controls,
        seed=seed,
        strategy=strategy,
        coverage=coverage,
        weights=weights_from_config(raw.get("weights"), base_dir),
        drawn=drawn.of(definition) if drawn is not None else (),
        backend=backend,
    )
    search = None
    if flaky is not None:
        options = {str(k): v for k, v in flaky.items()}
        scenario = options.pop("scenario", None)
        search = FlakySearch(sampler, seed=seed, **options)
        if coverage is not None:
            # Only the cases of a measure's current version, under the
            # attribute's own name as the search draws them; those of any
            # other version are left out (current_measure_coverage).
            search.observe_report(
                current_measure_coverage(coverage, definition),
                None if scenario is None else str(scenario),
            )
    return sampler, search, count


#: The draws of each case's place in a range its weather leaves: the
#: ``sweep.odd_sample`` switch (:data:`SAMPLE_DRAWS`), the setting it is drawn
#: into, the node of the rules that draws it (a root, uniform on [0, 1], so
#: the value written is the case's quantile, ``quantile(<node>)`` among its
#: values), and the settings that fix what it places, which a case that sets
#: draws no quantile for.
QUANTILE_DRAWS = (
    (
        "tire_friction",
        TIRE_FRICTION_KEY,
        "tire_friction_quantile",
        ("environment.tire_friction",),
    ),
    (
        "visibility",
        VISIBILITY_KEY,
        "visibility_quantile",
        ("environment.visibility_m",),
    ),
)


def _visibility_cause_keys(backend: CarlaBackend) -> list[str]:
    """The ``environment`` keys of the causes (:data:`CAUSE_SETTINGS`)
    *backend*'s active rules give the visibility from: those its
    ``visibility`` reads, directly or through the quantities it reads in
    turn (a custom file's visibility bounded by CARLA's fog density follows
    the fog, #4465), which a run's
    :func:`~autoware_carla_scenario.weather_rules.resolve_environment`
    derives it from (no visibility follows from any other).  None where the
    rules give no visibility."""
    rules = backend.active_rules
    if rules is None or "visibility" not in rules.order:
        return []
    reads = _ancestors(rules, "visibility")
    return [
        f"environment.{setting}"
        for setting, cause in CAUSE_SETTINGS.items()
        if cause in reads
    ]


def _derives_visibility(
    backend: CarlaBackend,
    written: Mapping[str, Any],
    config_value: Optional[Callable[[str], Any]],
    sweep_keys: Collection[str] = (),
) -> bool:
    """Whether a case's run derives a visibility, so that the quantile drawn
    for it places one: the case (*written*, :func:`case_settings`), the
    sweep (*sweep_keys*: its grid, distributions or lanelet bindings) or the
    config (*config_value*) sets a cause the rules give it from
    (:func:`_visibility_cause_keys`).  Decided once for the sweep: where any
    of its cases sets one, every case draws the quantile.  Without one the run applies no
    visibility, and the quantile would be recorded and searched over for
    nothing (#3391)."""
    keys = _visibility_cause_keys(backend)
    return any(key in written or key in sweep_keys for key in keys) or (
        config_value is not None and any(config_value(key) is not None for key in keys)
    )


def case_settings(
    definition: OddDefinition,
    knobs: Mapping[str, OddKnob],
    controls: Mapping[str, OddKnob],
    backend: CarlaBackend,
) -> dict[str, tuple[str, str]]:
    """The settings a case drawn from *definition* is given by a knob or an
    effect, each with what draws it, ``(kind, name)``: ``("attribute",
    <attribute>)`` for an attribute's knob (one of *knobs*, a sweep's, else
    the backend's for it, which *controls*, the scenario's, may give),
    ``("control", <name>)`` for a control that writes a node of the rules
    and no knob of *knobs* replaces (:func:`_unreplaced_controls`),
    and ``("weather", <quantity>)`` for a CARLA weather field that follows
    from the conditions the ODD names (:func:`~.backend.weather_effects`)."""
    settings: dict[str, tuple[str, str]] = {}
    controls = _unreplaced_controls(definition, knobs, controls, backend)
    for attribute, knob in _attribute_knobs(definition, knobs, controls, backend):
        settings.setdefault(knob.key, ("attribute", attribute.name))
    for name, control in controls.items():
        if control.quantity is not None:
            settings.setdefault(control.key, ("control", name))
    for effect in weather_effects(
        definition,
        backend.active_rules,
        knobs=knobs,
        controls=controls,
        backend=backend,
    ):
        settings.setdefault(effect.key, ("weather", str(effect.quantity)))
    return settings


def _refuse_lone_stds(
    written: Mapping[str, tuple[str, str]],
    config_value: Optional[Callable[[str], Any]],
) -> None:
    """Refuse a case that would set a traffic parameter's std
    (``traffic.<space>.<field>.std``, one of *written*, :func:`case_settings`)
    without its mean: neither the case sets ``.mean`` nor the config gives one
    (*config_value*).  Every bundled traffic group declares
    ``{mean: null, std: null}``, so each such case would fail at run time
    (``a std needs a mean``, #2750); refused here, once, before any is drawn.

    Raises:
        ValueError: Naming each such std, what draws it, and how to give the
            mean.
    """
    reasons: list[str] = []
    for space, field in PARAMETER_RANGES:
        std = knob_key(space, field, "std")
        mean = knob_key(space, field, "mean")
        if std not in written or mean in written:
            continue
        if config_value is not None and config_value(mean) is not None:
            continue
        kind, name = written[std]
        what = f"the ODD's {name}" if kind == "attribute" else f"{kind} {name}"
        reasons.append(
            f"{std} is drawn by {what}, but nothing gives {mean} and a std "
            f"needs a mean; bind {probe_name(space, field, 'mean')} in the "
            f"ODD too, or set {mean} in the scenario's config"
        )
    if reasons:
        raise ValueError("sweep.odd_sample: " + "; ".join(reasons))


def _rules_with_quantiles(
    rules: Optional[Mapping[str, Any]], nodes: Sequence[str]
) -> dict[str, Any]:
    """The scenario's rule document (*rules*, its ``scenario_rules``; a bare
    one without), with *nodes* added: roots, uniform on [0, 1].

    Raises:
        openodd.RulesError: When *rules* defines one of *nodes* already.
    """
    doc: dict[str, Any] = (
        {str(k): v for k, v in rules.items()}
        if rules
        else {"version": 3, "taxonomy": {"bundled": "default"}}
    )
    quantities = dict(doc.get("quantities") or {})
    for node in nodes:
        if node in quantities:
            raise RulesError(
                f"scenario_rules: {node} is the node sweep.odd_sample draws "
                "each case's quantile of it from; name the scenario's own "
                "node otherwise"
            )
        quantities[node] = {
            "basis": {
                "kind": "expert",
                "by": "autoware_carla_scenario",
                "text": "Where in the range its weather leaves a case is: "
                "any quantile alike.",
            },
            "parts": {"case": {"uniform": {"low": 0.0, "high": 1.0}}},
        }
    doc["quantities"] = quantities
    return doc


def encode_case(case: OddSample, space: ParameterSpace) -> str:
    """*case* and the space it was drawn in, as one override value: JSON in
    URL-safe base64, unpadded, which a Hydra override takes as it is."""
    raw = {
        "index": case.index,
        "overrides": list(case.overrides),
        "buckets": dict(case.buckets),
        "values": dict(case.values),
        "situation": case.situation,
        "flaky": None if case.flaky is None else dataclasses.asdict(case.flaky),
        # The values the case drew from the rules: the run measures and
        # records each of them (``case.quantities``, ``effects.samples``).
        "quantities": {str(k): float(v) for k, v in case.quantities.items()},
        "space": space.to_list(),
    }
    text = json.dumps(raw, separators=(",", ":"), default=str)
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def decode_case(text: str) -> OddCase:
    """The case and space :func:`encode_case` wrote."""
    padded = text + "=" * (-len(text) % 4)
    raw = json.loads(base64.urlsafe_b64decode(padded.encode()))
    flaky = raw.get("flaky")
    case = OddSample(
        index=int(raw["index"]),
        overrides=list(raw["overrides"]),
        buckets=dict(raw["buckets"]),
        values=dict(raw["values"]),
        situation=raw.get("situation"),
        flaky=None if flaky is None else FlakyMetrics(**flaky),
        # A case encoded before the quantities travelled with it has none.
        quantities={str(k): float(v) for k, v in (raw.get("quantities") or {}).items()},
    )
    return case, ParameterSpace.from_list(raw["space"])
