"""A sweep's grid: enumerated values, derived keys, defaults and case tags.

Beside the lanelet constraints and the distributions drawn
(:mod:`.distributions`), a sweep can lay out a **grid** of cases -- every
cell of a test protocol's matrix, as Euro NCAP writes its CCRs tests::

    sweep:
      constraints:
        scenario.params.vut_speed_kmh:
          - {type: values, values: [10, 20, 30, 40, 50, 60, 70, 80]}
        scenario.params.impact_location_pct:
          - {type: values, values: [-25, 0, 25, 50, 75, 100, 125]}
      derived:                      # worked out per case, in this order
        scenario.params.gvt_speed_kmh: "scenario.params.vut_speed_kmh / 2"
      defaults:                     # what a key no case or config sets holds
        scenario.params.gvt_speed_kmh: 20
      relations:                    # a combination they do not hold for is dropped
        - "scenario.params.vut_speed_kmh >= 20 or scenario.params.impact_location_pct == 50"
      tags:                         # each case carries every tag that holds
        standard: "scenario.params.impact_location_pct >= 0 and scenario.params.impact_location_pct <= 100"
        extended: "scenario.params.impact_location_pct < 0 or scenario.params.impact_location_pct > 100"
      case_tags_filter: [standard]  # keep the cases carrying one of these

* ``type: values`` keys are **enumerated**: the product of their values, the
  first key varying slowest (:func:`~.distributions.enumerate_values`).
* ``derived`` sets a key per combination, from an expression in the
  relations' grammar (:func:`~.relations.parse_term`) over the enumerated
  keys, earlier derived keys, ``defaults`` and the config's own values --
  never over a key a distribution draws, which is drawn after the grid is
  laid out (refused).  A derived key is a constant to the relations, so a
  relation can test it; to tie one parameter to another (a target speed to
  the VUT's) derive it rather than relate it with ``==``, which a drawn
  value meets with probability 0.
* ``defaults`` hold the value of a key that neither the case nor the config
  sets -- a document parameter's default, whose config key is ``null``
  ("the document's"), or which a run's override sets to null (``key=null``,
  ``~key``) -- for ``derived``, ``tags``, ``relations`` and a route
  search's expressions to read.  A run does not see them.
* ``tags`` name conditions (the relations' grammar); every case carries the
  tags that hold for it as ``scenario.case_tags=[...]`` -- a config with
  ``sweep.tags`` declares ``scenario.case_tags: []``, as an exported one
  does -- and ``case_tags_filter`` keeps only the cases carrying at least
  one of the tags it lists (``++sweep.case_tags_filter=[standard]``).

This module reads only the sweep's mapping and the cases' overrides; it
needs no map.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..value_text import shown
from .case_choice import override_key
from .distributions import ValuesDistribution, enumerate_values
from .grid_text import CASE_TAGS_KEY as CASE_TAGS_KEY
from .grid_text import TAG_PATTERN as TAG_PATTERN
from .grid_text import number_text as number_text
from .relations import (
    Relation,
    Term,
    constant_value,
    element_value,
    indexed_key,
    parse_relation,
    parse_term,
    type_of,
)

__all__ = [
    "CASE_TAGS_KEY",
    "Grid",
    "TAG_PATTERN",
    "case_values",
    "config_held",
    "config_interpolated",
    "config_sources",
    "config_under",
    "overridden_values",
    "parse_grid",
]


def config_under(
    config_value: Callable[[str], Any] | None, overrides: Sequence[str]
) -> Callable[[str], Any] | None:
    """*config_value* as a case with *overrides* reads the config: a key the
    config interpolates (``B: ${A}``) resolved with the case's overrides
    applied, as its run resolves it (#4481), when *config_value* can
    (:class:`~.expand.ConfigLookup`, its ``under``); else *config_value*
    itself."""
    under = getattr(config_value, "under", None)
    return config_value if under is None else under(overrides)


def config_interpolated(config_value: Callable[[str], Any] | None, key: str) -> bool:
    """Whether *config_value* reads *key* through an interpolation (the key
    or a mapping it lies under is one), which a case's overrides may move
    (:func:`config_under`); ``False`` when it cannot tell."""
    interpolated = getattr(config_value, "interpolated", None)
    return False if interpolated is None else bool(interpolated(key))


def config_sources(
    config_value: Callable[[str], Any] | None, key: str, candidates: Sequence[str]
) -> list[str]:
    """The keys of *candidates* the config (*config_value*) interpolates
    *key* from, directly or through other keys, as its interpolations name
    them (:meth:`.interpolation.Interpolations.sources`); none when it
    does not interpolate *key*, or cannot tell."""
    sources = getattr(config_value, "sources", None)
    return [] if sources is None else list(sources(key, candidates))


@dataclass(frozen=True)
class Grid:
    """A sweep's grid sections, parsed (:func:`parse_grid`).

    Attributes:
        enumerated: The ``type: values`` keys, in the order written.
        derived: ``sweep.derived``, key -> term, in the order written.
        defaults: ``sweep.defaults``, key -> value.
        tags: ``sweep.tags``, name -> condition, in the order written.
        tag_filter: ``sweep.case_tags_filter``: the tags a case must carry
            one of; empty keeps every case.
    """

    enumerated: dict[str, ValuesDistribution] = field(default_factory=dict)
    derived: dict[str, Term] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, Relation] = field(default_factory=dict)
    tag_filter: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        """Whether the grid adds nothing to the expansion."""
        return not (self.enumerated or self.derived or self.tags)

    def combinations(
        self,
        value_of: Callable[[str], Any],
        value_in: Callable[[Sequence[tuple[str, float]]], Callable[[str], Any]]
        | None = None,
    ) -> list[list[tuple[str, float]]]:
        """Every enumerated combination with its derived keys, as the
        ``(key, value)`` pairs a case sets, in order.

        *value_of* reads a key neither the combination nor an earlier
        derived key sets (the run's overrides, then the config), ``None``
        when it holds none; :attr:`defaults` stand in then.  With
        *value_in*, a derived term reads such a key with
        ``value_in(pairs)`` instead, *pairs* being what the combination has
        set before it: a key the config interpolates from one of them reads
        as the case's run resolves it (#4481).

        Raises:
            ValueError: If a derived term names a key nothing holds, or does
                not evaluate (a division by zero, a non-number).
        """
        out: list[list[tuple[str, float]]] = []
        for combo in enumerate_values(self.enumerated):
            values: dict[str, Any] = dict(combo)
            pairs = list(combo.items())
            for key, term in self.derived.items():
                reader = value_of if value_in is None else value_in(tuple(pairs))
                held = {
                    name: self._held(name, values, reader, term.label)
                    for name in term.keys
                }
                number = term.value(held)
                values[key] = number
                pairs.append((key, number))
            out.append(pairs)
        return out

    def _held(
        self,
        key: str,
        values: Mapping[str, Any],
        value_of: Callable[[str], Any],
        label: str,
    ) -> Any:
        if key in values:
            return values[key]
        held = constant_value(value_of(key))
        if held is None:
            held = constant_value(self.defaults.get(key))
        if held is None:
            raise ValueError(
                f"{label} reads {key}, which no case, override, config value or "
                "sweep.defaults holds"
            )
        return held

    def case_tags(self, value_of: Callable[[str], Any]) -> list[str]:
        """The tags whose condition holds for a case, in the order written:
        *value_of* reads the case's value of a key (its overrides, then the
        config's), :attr:`defaults` standing in for one it does not hold.

        Raises:
            ValueError: If a tag's condition names a key nothing holds, or
                compares values of different types (a string with a
                number: ``==`` would be False, never an error, and the tag
                would silently never apply), as ``sweep.relations`` refuses
                (:meth:`.relations.Relation.check_types`).
        """
        tags: list[str] = []
        for name, relation in self.tags.items():
            held = {
                key: self._held(key, {}, value_of, relation.label)
                for key in relation.keys
            }
            relation.check_types({key: type_of(value) for key, value in held.items()})
            try:
                holds = relation.holds(held)
            except TypeError:
                raise ValueError(
                    f"{relation.label}: {relation.text!r} compares values of "
                    f"different types ({held})"
                ) from None
            if holds:
                tags.append(name)
        return tags

    def keeps(self, tags: Sequence[str]) -> bool:
        """Whether a case carrying *tags* passes :attr:`tag_filter`."""
        return not self.tag_filter or bool(set(self.tag_filter) & set(tags))


def _mapping(sweep: Mapping[Any, Any], key: str) -> Mapping[Any, Any]:
    value = sweep.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"sweep.{key} must be a mapping, got {shown(value)}")
    return value


def parse_grid(sweep: Mapping[Any, Any], distributions: Mapping[str, Any]) -> Grid:
    """The grid of *sweep* (a sweep's mapping), its ``type: values`` keys
    taken from *distributions* (``sweep.constraints``' distributions,
    parsed).

    Raises:
        ValueError: Naming the key, if ``derived``, ``defaults`` or ``tags``
            is not a mapping, a derived term or tag condition does not parse,
            a derived key is also a constraint's or reads a key a
            distribution draws (or a later derived key), a tag's name is not
            ``^[a-z0-9_]+$`` or is one Hydra reads as something other than a
            string (``null``, ``true``, ``1e3``, ...), a default is no number,
            string or bool, or ``case_tags_filter`` is not a list of tags the sweep defines.
    """
    enumerated = {
        key: value
        for key, value in distributions.items()
        if isinstance(value, ValuesDistribution)
    }
    drawn = {key for key in distributions if key not in enumerated}
    derived: dict[str, Term] = {}
    for key, text in _mapping(sweep, "derived").items():
        name = str(key)
        label = f"sweep.derived.{name}"
        if name in distributions:
            raise ValueError(
                f"{label}: {name} is in sweep.constraints too; a key is either "
                "derived or drawn"
            )
        term = parse_term(text, label)
        late = sorted(
            k for k in term.keys if k in drawn or k == name or k in _later(sweep, name)
        )
        if late:
            raise ValueError(
                f"{label} reads {', '.join(late)}, which is drawn or derived "
                "after it; a derived key reads the enumerated values, earlier "
                "derived keys, sweep.defaults and the config"
            )
        derived[name] = term
    defaults: dict[str, Any] = {}
    for key, value in _mapping(sweep, "defaults").items():
        if value is not None and constant_value(value) is None:
            raise ValueError(
                f"sweep.defaults.{key} must be a number, a string or a bool, got "
                f"{shown(value)}"
            )
        defaults[str(key)] = value
    tags: dict[str, Relation] = {}
    for name, text in _mapping(sweep, "tags").items():
        tag = str(name)
        if not TAG_PATTERN.fullmatch(tag):
            raise ValueError(
                f"sweep.tags.{tag}: a tag's name is lowercase letters, digits " "and _"
            )
        if not _reads_as_itself(tag):
            raise ValueError(
                f"sweep.tags.{tag}: Hydra reads this name as a null, a bool or "
                "a number, not as the tag; name the tag otherwise"
            )
        tags[tag] = parse_relation(text, f"sweep.tags.{tag}")
    tag_filter = _tag_filter(sweep.get("case_tags_filter"), tags)
    return Grid(
        enumerated=enumerated,
        derived=derived,
        defaults=defaults,
        tags=tags,
        tag_filter=tag_filter,
    )


def _reads_as_itself(tag: str) -> bool:
    """Whether Hydra reads *tag*, written unquoted in a list as the case's
    ``scenario.case_tags=[...]`` and ``++sweep.case_tags_filter=[...]`` write
    it, back as the string *tag*.  ``null``, ``true``, ``false``, ``inf``,
    ``nan`` and numbers such as ``1``, ``1e3`` or ``1_000`` it does not (#3410).
    """
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )

    read = OverridesParser.create().parse_override(f"tag=[{tag}]").value()
    return read == [tag]


def _later(sweep: Mapping[Any, Any], key: str) -> set[str]:
    """The derived keys written after *key*."""
    names = [str(k) for k in _mapping(sweep, "derived")]
    return set(names[names.index(key) + 1 :]) if key in names else set()


def _tag_filter(value: Any, tags: Mapping[str, Relation]) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if isinstance(value, Mapping) or not hasattr(value, "__iter__"):
        raise ValueError(
            f"sweep.case_tags_filter must be a list of tags, got {shown(value)}"
        )
    wanted = tuple(str(tag) for tag in value)
    unknown = [tag for tag in wanted if tag not in tags]
    if unknown:
        known = ", ".join(tags) or "none"
        raise ValueError(
            f"sweep.case_tags_filter names {', '.join(unknown)}, which "
            f"sweep.tags does not define (its tags: {known})"
        )
    return wanted


def overridden_values(
    keys: Collection[str],
    overrides: Sequence[str],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """What *overrides* (the case's, then the run's; the last setting it
    wins) set each of *keys* to, as Hydra reads them, as a relation's
    constant (:func:`.relations.constant_value`); a key none sets is left
    out.  An element key (``scenario.route.segment_ends[0]``,
    :func:`.relations.indexed_key`) reads its list's override: its element
    (:func:`.relations.element_value`), ``None`` past the list's end.  An
    override setting a key to null (or deleting it) leaves it to *defaults*
    (``sweep.defaults``), as a null config value does; an element of such a
    list holds ``None``.  What ``sweep.relations``, ``sweep.tags`` and
    ``sweep.derived`` read a case's overrides with (#4552, #4607)."""
    from .interpolation import parsed_override  # noqa: PLC0415

    wanted = set(keys)
    # An element key (``scenario.route.segment_ends[0]``) reads its list's key.
    elements: dict[str, list[tuple[str, int]]] = {}
    for key in wanted:
        at = indexed_key(key)
        if at is not None:
            elements.setdefault(at[0], []).append((key, at[1]))
    values: dict[str, Any] = {}
    for override in overrides:
        name = override_key(override)
        if name not in wanted and name not in elements:
            continue
        parsed = parsed_override(override)
        if not parsed.sweep:
            raw = None if parsed.delete else parsed.value
            if name in wanted:
                values[name] = constant_value(
                    defaults.get(name) if raw is None else raw
                )
            for key, index in elements.get(name, ()):
                values[key] = None if raw is None else element_value(raw, index)
    return values


def config_held(
    config_value: Callable[[str], Any] | None,
    config: Callable[[str], Any] | None,
    key: str,
) -> Any:
    """What the config holds at *key*, as a relation's constant
    (:func:`.relations.constant_value`), ``None`` when it holds none:
    *config* is *config_value* under the case's overrides
    (:func:`config_under`).  An element key reads its list's element
    (``None`` past its end) -- or, when *config_value* interpolates it (or
    its list), the element as the case's run resolves it, as a scalar key
    is (#4567)."""
    if config is None:
        return None
    at = indexed_key(key)
    if at is not None and not config_interpolated(config_value, key):
        return element_value(config(at[0]), at[1])
    return constant_value(config(key))


def case_values(
    keys: Sequence[str],
    overrides: Sequence[str],
    config_value: Callable[[str], Any] | None,
    defaults: Mapping[str, Any],
) -> Callable[[str], Any]:
    """A reader of a case's value at a key, as a relation's constant
    (:func:`.relations.constant_value`): what *overrides* (the case's,
    then the run's; the last setting it wins) set it to, as Hydra reads
    them, else *config_value*'s, else ``None``.  Only *keys* are read out of
    the overrides; a key the config interpolates is resolved with all of
    them applied, as the case's run resolves it (:func:`config_under`,
    #4481).  An override setting a key to null (or deleting it)
    leaves it to the document's default, as a null config value does:
    *defaults*' value (``sweep.defaults``), else ``None``.  An element key
    (``key[i]``) reads the case's list as ``sweep.relations`` do
    (:func:`overridden_values`, :func:`config_held`; #4607): ``None`` past
    its end, which the reader's caller refuses naming what reads it."""
    found = overridden_values(keys, overrides, defaults)
    config = config_under(config_value, overrides)

    def value(key: str) -> Any:
        if key in found:
            return found[key]
        return config_held(config_value, config, key)

    return value
