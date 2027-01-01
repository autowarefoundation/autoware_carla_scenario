"""Expand a logical scenario into its concrete scenarios.

A scenario config with a ``sweep:`` section is *logical*: its constraints pick
lanelets for one parameter (``sweep.constraints``) and its bindings derive
others from each pick (``sweep.bindings``). Expanding it enumerates every
lanelet of the map that satisfies the constraints -- sorted, so the result is
the same every time for the same map -- and turns each into the Hydra
overrides that run that one concrete scenario::

    [["ego.spawn_lanelet_id=242", "ego.spawn_s=18.6"], ...]

A *logical* scenario names its ego's route as a pattern of road instead
(``sweep.route``, :mod:`autoware_carla_scenario.route`): it expands to one
scenario per route of the map that matches, each with the ego's spawn and goal
and the match itself (``scenario.route.*``) as overrides
(:func:`expand_route`).

``sweep.odd_sample`` draws the settings a run can be given -- the weather, the
sun, scenario parameters -- from the ODD, aimed at what earlier runs left
uncovered when asked to (:mod:`autoware_carla_scenario.odd.sampler`); with
constraints or a route search too, each drawn case takes one of their cases
-- in turn, in a canonical order (each case's overrides sorted by key and
value), so a case gets the same draw whatever order the sweep writes its
keys in (#4623), unless the map decides some of the ODD's attributes
(below).
The run's own overrides may not set what a drawn case sets
(:func:`expand_sweep`).
A batch expanding several scenarios hands each the cases the earlier ones
drew (``drawn``, an :class:`~autoware_carla_scenario.odd.sampler.OddDraws`),
so scenarios on one ODD go on from each other rather than draw alike: only
the draws whose cases the sweep keeps (past ``sweep.relations`` and
``sweep.case_tags_filter``, not ``sweep.case_index``) are added to it. Each
drawn case also carries itself, encoded (``++odd_case=...``), for its run to
record with its outcome; with ``odd_sample.flaky``, part of the cases are
chosen where the earlier runs left the outcome unsure.

Where the sweep has cases of its own (constraints or a route search), the
ODD's attributes the Lanelet2 map decides -- in a junction or not, how many
lanes, the speed limit: the road the case is on -- are drawn too, among the
buckets the cases' lanelets reach, and each drawn case takes a case on a
lanelet in the buckets drawn (:func:`.case_choice.choose_cases`).  So the sampler's
strategy -- uniform, or what coverage left uncovered first -- picks the road
as it picks the settings.

``sweep.case_index`` keeps one case of the expansion, the N-th (0-based):
``++sweep.case_index=0`` runs every scenario of a batch on its first case, as
``scenario-expand`` lists them.

A config without a sweep is already concrete and expands to itself (one empty
override list): a ``sweep.case_index`` of 0 keeps that case, and one past it
is refused, as a logical sweep's is. Its ``controls`` are still checked, as a
sweep's are (:func:`scenario_controls`). The Hydra sweeper
(``hydra/sweeper=lanelet_constraint``) runs these in one process;
``scenario-expand`` hands them to a caller that runs them elsewhere -- e.g. a
test suite fanning them out over a cluster.
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
import math
import numbers
import random
import re
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Iterable,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    cast,
)

from omegaconf import DictConfig, ListConfig, OmegaConf

from ..seed import DEFAULT_SEED
from ..value_text import shown
from .bindings import Binding, parse_binding, walk_back_sibling

# The lanelet key a walk-back moves is bindings's (#1697); the
# name it had here stays importable from here.
from .bindings import _walk_back_lanelet_key as _walk_back_lanelet_key
from .case_choice import case_lanelet as _case_lanelet
from .case_choice import choose_cases as _choose_cases
from .case_choice import fits as _fits
from .case_choice import override_key as _override_key
from .case_choice import write_override as _write_override
from ..route.geometry import map_features
from .constraints import (
    Constraint,
    find_matching_lanelets,
    parse_constraint,
)
from .distributions import (
    ValuesDistribution,
    draw_case,
    fnv1a,
    is_distribution,
    parse_distribution,
)
from .grid import (
    CASE_TAGS_KEY,
    Grid,
    case_values,
    config_held,
    config_interpolated,
    config_sources,
    config_under,
    number_text,
    overridden_values,
    parse_grid,
)
from .interpolation import (
    DynamicInterpolation,
    Interpolations,
    dotted_key,
    reads_interpolation,
)
from .overridden import overridden_message as _overridden_message
from .relations import (
    Relation,
    RelationSolver,
    RelationsUnsatisfiable,
    constant_value,
    indexed_key,
    parse_relations,
    type_of,
)

# A route sweep's case count and the parameters drawn for each case are
# route_counts's (#2813); DRAWN_PARAMS_KEY stays importable from here.
from .route_counts import DRAWN_PARAMS_KEY as DRAWN_PARAMS_KEY
from .route_counts import with_route_counts as _route_counts
from .route_counts import without_case_count as _without_case_count

if TYPE_CHECKING:
    from ..odd.sampler import OddDraws
    from ..route.frame import RouteFrame
    from ..route.model import RouteMatch, RouteSearchSpec

logger = logging.getLogger(__name__)


def _rounded_within(value: float, distribution: Any) -> float:
    """*value* rounded to 1e-9, as a drawn value's override writes it, or
    *value* itself when rounding moves it out of *distribution*'s
    ``[low, high]`` (#3658)."""
    rounded = round(value, 9)
    low = getattr(distribution, "low", -math.inf)
    high = getattr(distribution, "high", math.inf)
    return rounded if low <= rounded <= high else value


def _relations_hold(solver: RelationSolver, values: Mapping[str, Any]) -> bool:
    """Whether every relation of *solver* holds for *values*."""
    return all(r.holds(values) for r in solver.relations)


def _override_value(value: Any) -> str:
    """Render a binding's value the way a Hydra override reads it back.

    A list becomes ``[a,b]`` with no spaces, which Hydra parses as a list and a
    shell never has to be asked about. An int stays an int: ``goal_lanelet_id``
    does not take ``1234.0``.
    """
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_override_value(v) for v in value) + "]"
    return str(value)


def hydra_sweep_overrides(overrides: Sequence[str]) -> list[str]:
    """Those of *overrides* Hydra reads as a sweep of values (``seed=1,2``,
    ``seed=range(0,8)``, ...), in their order.  One that does not parse is
    not: composing reports it.

    No case of a scenario's sweep takes one: added to a case, it is the
    value of one run, which Hydra refuses to compose ("Ambiguous value"),
    and a sweep's cases are not the product of its values (#3493, #3740).
    """
    if not overrides:
        return []
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )

    parser = OverridesParser.create()
    swept: list[str] = []
    for override in overrides:
        try:
            parsed = parser.parse_override(override)
        except Exception:  # noqa: BLE001 -- reported when it is composed
            continue
        if parsed.is_sweep_override():
            swept.append(override)
    return swept


def _refuse_hydra_sweep_overrides(overrides: Sequence[str]) -> None:
    """Refuse *overrides* holding a Hydra sweep (:func:`hydra_sweep_overrides`),
    which every case would be given, and none would compose with.

    Raises:
        ValueError: Naming them.
    """
    swept = hydra_sweep_overrides(overrides)
    if swept:
        raise ValueError(
            f"a sweep's cases take no Hydra sweep override ({', '.join(swept)}): "
            "enumerate the values in the scenario's sweep "
            "(sweep.constraints: {<key>: [{type: values, values: [...]}]}) "
            "or run each value with its own command"
        )


def _case_index(value: Any) -> int | None:
    """``sweep.case_index``, checked before anything is drawn or searched:
    a whole number >= 0, or ``None`` when unset.  Not ``int()``, which reads
    ``1.9`` and ``true`` as 1 and does not name the key on ``"abc"`` (#1819).

    Raises:
        ValueError: Naming ``sweep.case_index``
            (:func:`~autoware_carla_scenario.odd.sampler.whole_number_setting`).
    """
    if value is None:
        return None
    from ..odd.sampler import whole_number_setting  # noqa: PLC0415

    return whole_number_setting("sweep.case_index", value, minimum=0)


def expand_sweep(
    sweep: Mapping[Any, Any],
    lanelet_map: Any,
    arguments: Sequence[str] = (),
    *,
    odd: Any = None,
    controls: Mapping[str, Any] | None = None,
    drawn: OddDraws | None = None,
    seed: int | None = None,
    rules: Mapping[str, Any] | None = None,
    environment_rules: Any = None,
    composed: Sequence[str] = (),
    scenario: str = "",
    config_value: Callable[[str], Any] | None = None,
    lanelet2_path: Optional[Path] = None,
) -> list[list[str]]:
    """The override list of every concrete scenario ``sweep`` describes on ``lanelet_map``.

    *lanelet2_path* is the file the map was read from: what a route search's
    sight distances read the map's point cloud map by
    (:func:`~autoware_carla_scenario.route.search.find_route_matches`).

    ``arguments`` are appended to every list, so they win -- which is why
    one (or one of *composed*) may not set a key the cases set: the grid's,
    a distribution's, the ODD draw's, a lanelet case's (the constraints'
    target key, a binding's key or a key its walk-back moves) or a route
    match's (#4107).  A lanelet whose binding cannot be resolved is skipped
    (and logged).

    With ``sweep.odd_sample``, ``count`` cases are drawn from the ODD
    (``odd_sample.odd``, else *odd*, the run's) and each is given a lanelet
    case or route match -- in turn, in the canonical order of
    :func:`_canonical_order` (the order the keys are written in does not
    matter, #4623), unless the map decides some of the ODD's
    attributes (docs/odd.md, "The road a case is on"): then each is put on a
    case in the buckets it drew, so a case may run more than once or not at
    all -- or none, when the sweep has neither. Without a ``count``, one case
    is drawn per lanelet case or match.  A drawn case's settings may not be
    overridden: an argument (or one of *composed*, the run's overrides
    already composed into its config, which its caller adds to the cases
    itself) that sets a key a knob or an effect of the ODD draws is refused,
    as the run would follow it while the case records the value drawn
    (#1995) -- as is one of a key under a drawn one, and one of a key a
    drawn one lies under that wipes it or whose mapping writes it, as Hydra
    applies it (a config group's selection, ``traffic=sumo``, sets none;
    :func:`.control_fields.sets_key`, #2750); one that sets the grip or the visibility (or
    the quantile of either) turns that draw off, as a case that names it
    draws none, and so does the scenario's config holding one
    (*config_value*, #2750).  *controls* are
    the scenario's (its config's ``controls``): what its parameters set; *rules*
    are the nodes it adds to the rules (its ``scenario_rules``), which a
    control with a ``quantity`` writes; *environment_rules* are the run's
    weather rules (its ``environment.rules``), which the CARLA weather a
    case is given follows, as its run's does.
    *drawn*, in a batch, holds the cases earlier scenarios drew from the ODD:
    the sampler goes on from them, and the cases drawn here are added to it
    -- those whose cases survive ``sweep.relations`` and
    ``sweep.case_tags_filter``, in the order they were drawn, since a case
    dropped never runs and must not count as covered (#4183).  Not
    ``sweep.case_index``: runs that each expand the batch and keep one case
    with ``sweep.case_index`` must leave the same record.
    *seed* is the run's (the config's ``seed``): the
    draws' when ``odd_sample.seed`` is not given or null, and
    :data:`~autoware_carla_scenario.seed.DEFAULT_SEED` when both are.

    The distributions in ``sweep.constraints`` draw a value for every key of
    theirs, conditioned on ``sweep.relations`` (solved with Z3,
    :mod:`.relations`), ``sweep.samples`` times for each case, from ``sweep.seed`` (else
    *seed*, else :data:`~autoware_carla_scenario.seed.DEFAULT_SEED`), the
    *scenario*'s name and the case (:mod:`.distributions`).  Before that,
    a case the relations cannot hold for is dropped.  *config_value* reads a
    key of the scenario's config (:func:`config_lookup`): what a case holds
    for a key a relation names and the case does not set, whether the config
    names the grip or the visibility, and whether it gives the mean of a
    traffic parameter whose std the ODD draws (:func:`.sampler.search_from_config`).

    ``sweep.distinct`` keeps the first lanelet case of each tuple of its
    keys' values that the relations hold for (:func:`_distinct_cases`):
    after ``sweep.relations`` drop cases, or, with ``sweep.odd_sample``,
    before the ODD draws (#2691).

    With ``sweep.case_index``, only the case at that (0-based) index is kept.

    A route sweep without ``sweep.odd_sample`` searches only the grid
    combinations its relations of grid-level keys keep
    (:func:`_grid_relations_keep`, #4482): the others' cases would be
    dropped anyway.

    A route sweep's ``scenario.route.case_count`` is the number of its route
    cases (combinations times matches) the relations keep, once each however
    many samples run, before ``sweep.case_tags_filter`` and
    ``sweep.case_index`` pick the ones to run; each case names the document
    parameters drawn for it, ``++scenario.route.drawn_params=[...]``, which
    its gate case does not key by (:func:`_with_route_counts`, #2813).

    Raises:
        ValueError: If ``sweep`` has none of constraints, a route search and
            ``odd_sample``, or both constraints and a route search, or a
            route search and bindings, or constraints for more than one
            target key, or a ``case_index``
            that is not a non-negative whole number or is past the cases it
            expands to, or a ``sweep.distinct`` key no lanelet case sets
            (#3871), or a ``sweep.exclude`` key no lanelet case or route
            match can set (#4126), or an argument sets a key a case sets (a grid's, a
            distribution's, a drawn case's, a lanelet case's or a route
            match's), or one
            of *arguments* or *composed* is a Hydra sweep (``seed=1,2``,
            :func:`hydra_sweep_overrides`), which every case would be given
            and none composes with (#3740).
    """
    # Before anything is searched or drawn: a case holding one would not
    # compose.
    _refuse_hydra_sweep_overrides([*arguments, *composed])
    lanelet_constraints, distributions = check_constraint_keys(sweep)
    grid = parse_grid(sweep, distributions)
    # The keys enumerated (type: values) are the grid's; the others are drawn.
    distributions = _drawn(distributions)
    # A key neither a case nor the config holds reads as sweep.defaults has
    # it: a document parameter's default, its config key being null.
    config_value = _with_defaults(config_value, grid.defaults)
    index = _case_index(sweep.get("case_index"))
    # A run without a seed draws as one with DEFAULT_SEED does.
    run_seed = DEFAULT_SEED if seed is None else seed
    # Only a missing odd_sample or null draws nothing: {} draws with every
    # setting at its default, as {count: null} does (#3827).
    odd_sample: Mapping[Any, Any] | None = sweep.get("odd_sample")
    if odd_sample is not None and odd_sample.get("seed") is None:
        odd_sample = {**odd_sample, "seed": run_seed}
    relations = parse_relations(sweep.get("relations"))
    solver = RelationSolver(relations, distributions) if relations else None
    distinct = _distinct_keys(sweep.get("distinct"))
    run_overrides = [*arguments, *composed]
    # The grid's combinations, each the overrides it sets (one empty
    # combination without a grid).
    combos = _grid_combinations(grid, run_overrides, config_value, distributions)
    if distinct and not grid.empty:
        # Cases of one lanelet in two combinations are two cases.
        distinct = [*distinct, *grid.enumerated, *grid.derived]
    # A route sweep's cases before anything drops, repeats or draws for
    # them: what scenario.route.case_count counts (_with_route_counts).
    route_cases: list[list[str]] | None = None
    # The cases the relations judged, and those they kept.
    judged: list[list[str]] = []
    held: list[list[str]] = []
    # The ODD's draws, recorded in *drawn* once the cases dropped are known.
    odd_draws: list[_OddDraw] = []
    # The combinations a route sweep searched the routes of.
    searched = combos

    def route_search(chosen: list[list[str]]) -> list[list[str]]:
        cases = _route_cases(
            sweep,
            grid,
            chosen,
            lanelet_map,
            run_overrides,
            config_value,
            distributions,
            lanelet2_path,
        )
        _refuse_overridden_route_keys(cases, grid, run_overrides)
        return cases

    if sweep.get("route"):
        if lanelet_constraints:
            raise ValueError(
                "sweep has both a route search and constraints; a scenario is "
                "expanded by one of them"
            )
        # Search only the combinations the relations that read grid-level
        # keys alone keep: those they drop never run, and a route expression
        # need have no value there, as the validator judges it (#4482).  Not
        # with ODD draws, which go on from one case to the next: a
        # combination skipped would move the others'.
        if solver is not None and odd_sample is None:
            searched = _grid_relations_keep(
                combos, relations, distributions, grid, run_overrides, config_value
            )
        base_cases = route_search(searched)
        if not base_cases and len(searched) < len(combos):
            # The relations would judge the others' matches, and refuse the
            # sweep if they kept none: as without the early filter.
            searched = combos
            base_cases = route_search(searched)
        route_cases = base_cases
        # A route case is on its spawn.
        lanelets = [_case_lanelet(case) for case in base_cases]
    elif lanelet_constraints:
        base_cases, picks = _lanelet_cases(sweep, lanelet_map)
        _refuse_overridden_lanelet_keys(
            lanelet_constraints, sweep, base_cases, run_overrides
        )
        _refuse_case_set_grid_keys(
            grid,
            base_cases,
            "the lanelet cases (their target key or bindings)",
            config_value,
            run_overrides,
        )
        # Every lanelet case in every combination of the grid.
        base_cases = [[*case, *combo] for combo in combos for case in base_cases]
        picks = [pick for _ in combos for pick in picks]
        lanelet_cases = base_cases
        # Before any case is dropped: a key no case sets would read the same
        # for every case and keep only the first (#3871).
        _refuse_distinct_keys_unset(base_cases, _distinct_keys(sweep.get("distinct")))
        # sweep.distinct keeps the first case of a start that the relations
        # hold for (#2691): after them, unless the ODD draws come between,
        # which put cases of one start apart (a lanelet case may run under
        # several ODD cases) and draw for each lanelet case.
        if solver is None or odd_sample is not None:
            base_cases, picks = _distinct_cases(base_cases, picks, distinct)
            distinct = []
        # A lanelet case is on its pick, wherever a walk-back moved its
        # spawn (docs/odd.md, "The road a case is on").
        lanelets = list(picks)
    elif odd_sample is not None or distributions or grid.enumerated:
        base_cases = [list(combo) for combo in combos]
        lanelets = [None] * len(base_cases)
    else:
        raise ValueError("sweep.constraints is empty; nothing to expand.")
    if odd_sample is not None and base_cases:
        base_cases = _with_odd_samples(
            base_cases,
            odd_sample,
            odd,
            controls,
            drawn,
            lanelet_map=(
                lanelet_map if any(lid is not None for lid in lanelets) else None
            ),
            lanelets=lanelets,
            rules=rules,
            environment_rules=environment_rules,
            arguments=run_overrides,
            config_value=config_value,
            grid=grid,
            sweep_keys=_sweep_set_keys(grid, distributions, base_cases),
            recorded=odd_draws,
        )
    if solver is not None and base_cases:
        judged = base_cases
        early = route_cases is not None and len(searched) < len(combos)
        base_cases = _with_relations_holding(
            base_cases,
            solver,
            run_overrides,
            config_value,
            grid.defaults,
            refuse_none=not early,
        )
        if not base_cases:
            # None held after combinations were skipped early: the sweep is
            # refused as it was, with every combination searched and judged.
            base_cases = route_cases = judged = route_search(combos)
            base_cases = _with_relations_holding(
                base_cases, solver, run_overrides, config_value, grid.defaults
            )
        held = base_cases
        if distinct:
            # Without ODD draws, the cases kept are lanelet cases, each one
            # of its own (_lanelet_cases), still for its pick.
            pick_of = {tuple(c): p for c, p in zip(lanelet_cases, picks)}
            base_cases = _distinct_cases(
                base_cases, [pick_of[tuple(c)] for c in base_cases], distinct
            )[0]
    if distributions and base_cases:
        draw_seed = _draw_seed(sweep.get("seed"))
        base_cases = _with_distribution_draws(
            base_cases,
            distributions,
            _samples(sweep.get("samples")),
            run_seed if draw_seed is None else draw_seed,
            scenario,
            run_overrides,
            solver,
            config_value,
            grid.defaults,
        )
    if route_cases is not None:
        # Before the tag filter: a filtered run still counts the whole
        # logical scenario (docs/gate.md, "Case coverage").
        base_cases = _with_route_counts(
            base_cases, route_cases, judged, held, {*grid.enumerated, *grid.derived}
        )
    if grid.tags and base_cases:
        base_cases = _with_case_tags(base_cases, grid, run_overrides, config_value)
    kept = _keep_case(base_cases, index)
    if drawn is not None:
        # From the cases before case_index keeps one: runs that each keep a
        # different case record alike (#4183).
        _record_kept_draws(drawn, odd_draws, base_cases)
    return [[*case, *arguments] for case in kept]


@dataclasses.dataclass(frozen=True)
class _OddDraw:
    """What ``sweep.odd_sample`` drew (:func:`_with_odd_samples`): the ODD
    drawn from, the samples in the order drawn, and each one's
    ``++odd_case`` override, which every case made of it carries."""

    odd: Any
    samples: list[Any]
    overrides: list[str]


def _record_kept_draws(
    drawn: OddDraws, odd_draws: Sequence[_OddDraw], cases: Sequence[Sequence[str]]
) -> None:
    """Add to *drawn* the samples of *odd_draws* one of *cases* was made of
    (one sample may make several cases, with distributions; it is kept if
    any of them is), in the order they were drawn (#4183)."""
    carried = {override for case in cases for override in case}
    for draw in odd_draws:
        drawn.add(
            draw.odd,
            [s for s, o in zip(draw.samples, draw.overrides) if o in carried],
        )


def _keep_case(cases: list[list[str]], index: int | None) -> list[list[str]]:
    """*cases*, or only the one at ``sweep.case_index`` *index* when it is set.

    Raises:
        ValueError: If *index* is past *cases*.
    """
    if index is None:
        return cases
    if not 0 <= index < len(cases):
        raise ValueError(
            f"sweep.case_index {index} is out of range: the sweep expands "
            f"to {len(cases)} case(s)"
        )
    return [cases[index]]


class _Defaulted:
    """A config reader reading *defaults*' value of a key it holds none of
    (:func:`_with_defaults`), a case's too (:meth:`under`)."""

    def __init__(
        self, config_value: Callable[[str], Any] | None, defaults: Mapping[str, Any]
    ) -> None:
        self._config_value = config_value
        self._defaults = defaults

    def __call__(self, key: str) -> Any:
        return self._read(self._config_value, key)

    def _read(self, config: Callable[[str], Any] | None, key: str) -> Any:
        held = config(key) if config is not None else None
        return self._defaults.get(key) if held is None else held

    def interpolated(self, key: str) -> bool:
        return config_interpolated(self._config_value, key)

    def sources(self, key: str, candidates: Sequence[str]) -> list[str]:
        return config_sources(self._config_value, key, candidates)

    def under(self, overrides: Sequence[str]) -> Callable[[str], Any]:
        config = config_under(self._config_value, overrides)
        return lambda key: self._read(config, key)


def _with_defaults(
    config_value: Callable[[str], Any] | None, defaults: Mapping[str, Any]
) -> Callable[[str], Any] | None:
    """*config_value*, reading *defaults*' value of a key it holds none of."""
    if not defaults:
        return config_value
    return _Defaulted(config_value, defaults)


def _drawn(distributions: Mapping[str, Any]) -> dict[str, Any]:
    """The distributions a value is drawn from: *distributions* but the
    ``type: values`` keys, which the grid enumerates (:mod:`.grid`)."""
    return {
        key: value
        for key, value in distributions.items()
        if not isinstance(value, ValuesDistribution)
    }


def _grid_combinations(
    grid: Grid,
    arguments: Sequence[str],
    config_value: Callable[[str], Any] | None,
    drawn: Collection[str] = (),
) -> list[list[str]]:
    """The overrides each combination of *grid* sets (:meth:`.grid.Grid.combinations`):
    its enumerated values, then its derived keys.  One empty combination
    when the grid enumerates and derives nothing.

    A derived term reads a key the config interpolates from an enumerated
    or earlier derived key as its combination's run resolves it (#4481).

    Raises:
        ValueError: If one of *arguments* sets a key the grid sets (the run
            would follow it while the case said otherwise), or a derived
            key does not evaluate, or a derived term reads, from the config,
            a key it interpolates from one set only after the term is
            worked out: a key of *drawn* (those a distribution draws), the
            term's own or a later derived key.
    """
    keys = {*grid.enumerated, *grid.derived}
    clash = _clashes(keys, arguments)
    if clash:
        raise ValueError(
            f"the sweep's grid sets {clash} (sweep.constraints type: values, or "
            "sweep.derived); an override may not set it too (filter the grid "
            "with sweep.case_tags_filter, or drop the override)"
        )
    names = sorted({key for term in grid.derived.values() for key in term.keys})
    # A key an argument sets, the combination or an earlier derived key
    # reads as the case's own value -- an element of a list an argument sets
    # too (case_values, #4607).
    argued = {_override_key(o) for o in arguments}
    argued |= set(overridden_values(names, arguments, grid.defaults))
    derived = list(grid.derived)
    for at, term in enumerate(grid.derived.values()):
        set_before = {*grid.enumerated, *derived[:at], *argued}
        _refuse_interpolated_from(
            [k for k in term.keys if k not in set_before],
            [*sorted(drawn), *derived[at:]],
            config_value,
            term.label,
            "which is drawn or derived after it",
        )
    value_of = case_values(names, arguments, config_value, grid.defaults)
    value_in: Callable[[Sequence[tuple[str, float]]], Callable[[str], Any]] | None
    value_in = None
    if any(config_interpolated(config_value, key) for key in names):
        # A key the config interpolates from one the combination sets reads
        # as the case's run resolves it (#4481).
        # The combination's own keys are read from it (Grid.combinations),
        # before the reader: its overrides move the config's.  The config
        # itself is passed, which knows what it interpolates (an element
        # the config interpolates reads as the case's run resolves it,
        # config_held, #4607).
        def value_in(pairs: Sequence[tuple[str, float]]) -> Callable[[str], Any]:
            combo = [f"{key}={number_text(value)}" for key, value in pairs]
            return case_values(names, [*combo, *arguments], config_value, grid.defaults)

    return [
        [f"{key}={number_text(value)}" for key, value in pairs]
        for pairs in grid.combinations(value_of, value_in)
    ]


def _route_cases(
    sweep: Mapping[Any, Any],
    grid: Grid,
    combos: list[list[str]],
    lanelet_map: Any,
    arguments: Sequence[str],
    config_value: Callable[[str], Any] | None,
    drawn: Mapping[str, Any],
    lanelet2_path: Optional[Path] = None,
) -> list[list[str]]:
    """Every combination of the grid on every route match of the map:
    combinations outer, each followed by its matches.  Every case says how
    many there are in all (``scenario.route.case_count``): the cases of the
    logical scenario on this map, which a gate's case coverage counts
    against -- rewritten once the relations have dropped theirs
    (:func:`_with_route_counts`).

    A route search written with expressions over a document's parameters
    (``length: {min: "${vut_speed_kmh / 3.6 * 6}"}``,
    :mod:`autoware_carla_scenario.authoring.parameters`) is evaluated for
    each combination, each name read as the key ``scenario.params.<name>``
    -- the combination's value, else the run's override, the config's or
    ``sweep.defaults``' -- and searched once per distinct search it gives.

    Raises:
        ValueError: If an expression names a parameter a distribution draws
            (drawn after the grid is laid out) or one nothing holds a number
            for, or has no value for a combination (naming it).
    """
    from ..authoring.parameters import (  # noqa: PLC0415 -- pure, no pydantic
        PARAMS_KEY,
        ExpressionError,
        expression_names,
        has_expression,
        resolve_route_dict,
    )

    route = sweep["route"]
    exclude = sweep.get("exclude")
    if not has_expression(route):
        matches = expand_route(
            route, lanelet_map, exclude=exclude, lanelet2_path=lanelet2_path
        )
        searches = [matches for _ in combos]
    else:
        names = sorted(expression_names(route))
        keys = {name: f"{PARAMS_KEY}.{name}" for name in names}
        late = sorted(key for key in keys.values() if key in drawn)
        if late:
            raise ValueError(
                f"sweep.route reads {', '.join(late)}, which a distribution "
                "draws after the route is searched; enumerate it (type: values) "
                "or derive it instead"
            )
        found: dict[str, list[list[str]]] = {}
        searches = []
        for combo in combos:
            # A key the combination or an argument sets reads its own value.
            given = {_override_key(o) for o in [*combo, *arguments]}
            _refuse_interpolated_from(
                [key for key in keys.values() if key not in given],
                sorted(drawn),
                config_value,
                "sweep.route",
                "which a distribution draws after the route is searched",
            )
            value_of = case_values(
                list(keys.values()),
                [*combo, *arguments],
                config_value,
                grid.defaults,
            )
            values: dict[str, float] = {}
            for name, key in keys.items():
                held = constant_value(value_of(key))
                if isinstance(held, bool) or not isinstance(held, float):
                    raise ValueError(
                        f"sweep.route reads {name} ({key}), which no case, "
                        "override, config value or sweep.defaults holds a "
                        "number for"
                    )
                values[name] = held
            try:
                resolved = resolve_route_dict(route, values)
            except ExpressionError as exc:
                where = " ".join(combo) or "the defaults"
                raise ValueError(f"sweep.route at {where}: {exc}") from None
            identity = repr(sorted(resolved.items(), key=lambda item: item[0]))
            if identity not in found:
                found[identity] = expand_route(
                    resolved, lanelet_map, exclude=exclude, lanelet2_path=lanelet2_path
                )
            searches.append(found[identity])
        logger.info(
            "sweep.route: %d combination(s) searched as %d distinct route search(es).",
            len(combos),
            len(found),
        )
    for matches in searches:
        _refuse_case_set_grid_keys(
            grid, matches, "the route's matches", config_value, arguments
        )
    cases = [
        [*combo, *_without_case_count(match)]
        for combo, matches in zip(combos, searches)
        for match in matches
    ]
    count = f"scenario.route.case_count={len(cases)}"
    return [[*case, count] for case in cases]


def _with_route_counts(
    cases: list[list[str]],
    route_cases: Sequence[Sequence[str]],
    judged: Sequence[Sequence[str]],
    held: Sequence[Sequence[str]],
    grid_keys: set[str],
) -> list[list[str]]:
    """*cases*, each with ``scenario.route.case_count`` rewritten to the
    number of *route_cases* that ``sweep.relations`` keep, and the document
    parameters drawn for it named (:data:`DRAWN_PARAMS_KEY`):
    :func:`.route_counts.with_route_counts`, with the key document
    parameters are under (#2813)."""
    from ..authoring.parameters import PARAMS_KEY  # noqa: PLC0415 -- pure

    return _route_counts(cases, route_cases, judged, held, grid_keys, PARAMS_KEY)


def _with_case_tags(
    base_cases: list[list[str]],
    grid: Grid,
    arguments: Sequence[str],
    config_value: Callable[[str], Any] | None,
) -> list[list[str]]:
    """*base_cases*, each with the tags that hold for it
    (``scenario.case_tags=[...]``, :meth:`.grid.Grid.case_tags`), but those
    ``sweep.case_tags_filter`` does not keep.

    Raises:
        ValueError: If a tag's condition names a key nothing holds, or the
            filter keeps no case.
    """
    names = sorted({key for relation in grid.tags.values() for key in relation.keys})
    kept: list[list[str]] = []
    for case in base_cases:
        tags = grid.case_tags(
            case_values(names, [*case, *arguments], config_value, grid.defaults)
        )
        if grid.keeps(tags):
            kept.append([*case, f"{CASE_TAGS_KEY}={_override_value(tags)}"])
    if not kept:
        raise ValueError(
            f"sweep.case_tags_filter keeps none of the sweep's {len(base_cases)} "
            f"case(s): none carries {', '.join(grid.tag_filter)}"
        )
    if len(kept) < len(base_cases):
        logger.info(
            "sweep.case_tags_filter kept %d of %d case(s) (tags %s).",
            len(kept),
            len(base_cases),
            ", ".join(grid.tag_filter),
        )
    return kept


def _split_constraints(
    sweep: Mapping[Any, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``sweep.constraints`` split in two: the keys of lanelet constraints
    (with their lists) and the keys drawn from a distribution (with it
    parsed, :mod:`.distributions`)."""
    lanelet: dict[str, Any] = {}
    distributions: dict[str, Any] = {}
    for key, constraint_list in _section(sweep, "constraints").items():
        if is_distribution(constraint_list):
            distributions[str(key)] = parse_distribution(str(key), constraint_list)
        else:
            lanelet[str(key)] = constraint_list
    return lanelet, distributions


def _samples(value: Any) -> int:
    """``sweep.samples``: how many times each case runs; 1 when unset.

    Raises:
        ValueError: Naming ``sweep.samples``, if it is not a whole number of
            at least 1.
    """
    from ..odd.sampler import whole_number_setting  # noqa: PLC0415

    samples = whole_number_setting("sweep.samples", value, minimum=1)
    return 1 if samples is None else samples


def _draw_seed(value: Any) -> int | None:
    """``sweep.seed``, the distributions' seed; ``None`` when unset.

    Raises:
        ValueError: Naming ``sweep.seed``, if it is no seed
            (:func:`~autoware_carla_scenario.odd.sampler.seed_setting`).
    """
    from ..odd.sampler import seed_setting  # noqa: PLC0415

    return seed_setting("sweep.seed", value)


def _written_paths(value: Mapping[Any, Any], prefix: str = "") -> list[str]:
    """The dotted paths a mapping override writes, each down to a value that
    is no mapping, or an empty one."""
    paths: list[str] = []
    for k, v in value.items():
        path = f"{prefix}{k}"
        if isinstance(v, Mapping) and v:
            paths.extend(_written_paths(v, f"{path}."))
        else:
            paths.append(path)
    return paths


def _parsed_overrides(
    overrides: Sequence[str],
) -> list[tuple[str, list[str] | None]]:
    """Each of *overrides* as :func:`.control_fields.sets_key` takes it: its
    key, and the paths under it its value writes -- ``None`` when it wipes
    them (a delete or a null), none for a value that is no mapping (at a
    parent key, a config group's selection).  Read as Hydra reads them; one
    that does not parse, or a sweep of values, writes no path."""
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )

    parser = OverridesParser.create()
    parsed_overrides: list[tuple[str, list[str] | None]] = []
    for override in overrides:
        key = _override_key(override)
        written: list[str] | None = []
        try:
            parsed = parser.parse_override(override)
        except Exception:  # noqa: BLE001 -- read by its key alone
            parsed = None
        if parsed is not None and not parsed.is_sweep_override():
            value = None if parsed.is_delete() else parsed.value()
            if value is None:
                written = None
            elif isinstance(value, Mapping):
                written = _written_paths(value)
        parsed_overrides.append((key, written))
    return parsed_overrides


def _refuse_overridden_lanelet_keys(
    lanelet_constraints: Mapping[str, Any],
    sweep: Mapping[Any, Any],
    cases: Sequence[Sequence[str]],
    arguments: Sequence[str],
) -> None:
    """Refuse *arguments* that set a key the lanelet cases set (#4107): the
    constraints' target key (``ego.spawn_lanelet_id``), a ``sweep.bindings``
    key, or a key a binding's walk-back moves (one *cases* set besides).

    The arguments come after each case, so the run would follow the
    override in every case, while the case listing, ``sweep_plan.json`` and
    the gate record the case's own value -- as a grid key or a drawn one
    overridden is refused (:func:`_grid_combinations`,
    :func:`_with_distribution_draws`).

    Raises:
        ValueError: Naming the keys and what sets them.
    """
    targets = {str(key) for key in lanelet_constraints}
    bound = {str(key) for key in (sweep.get("bindings") or {})} - targets
    walked = {_override_key(o) for case in cases for o in case} - targets - bound
    clash = _clashes(targets, arguments)
    if clash:
        raise ValueError(
            f"sweep.constraints sets {clash} for each lanelet case (its target "
            "key); an override may not set it too (pick the case with "
            "sweep.case_index, or drop the override)"
        )
    clash = _clashes(bound | walked, arguments)
    if clash:
        raise ValueError(
            f"sweep.bindings sets {clash} for each lanelet case; an override "
            "may not set it too (drop the binding, or the override)"
        )


def _refuse_overridden_route_keys(
    cases: Sequence[Sequence[str]], grid: Grid, arguments: Sequence[str]
) -> None:
    """Refuse *arguments* that set a key a route match sets in *cases* (the
    ego's spawn and goal, the ``scenario.route.*`` keys, #4107): the run
    would follow the override in every case, while each case records its own
    match.  The grid's keys in *cases* are left to :func:`_grid_combinations`.

    Raises:
        ValueError: Naming the keys.
    """
    keys = {_override_key(o) for case in cases for o in case}
    clash = _clashes(keys - {*grid.enumerated, *grid.derived}, arguments)
    if clash:
        raise ValueError(
            f"the route's matches (sweep.route) set {clash} for each case; an "
            "override may not set it too (narrow the route search with "
            "sweep.exclude or sweep.case_index, or drop the override)"
        )


def _refuse_case_set_grid_keys(
    grid: Grid,
    cases: Sequence[Sequence[str]],
    setter: str,
    config_value: Callable[[str], Any] | None = None,
    arguments: Sequence[str] = (),
) -> None:
    """Refuse a grid over a key *cases* (lanelet cases with their bindings,
    route matches, or the settings drawn from the ODD) set, or a derived term
    that reads one (#2919).

    The grid is laid out before those cases exist, so a derived term reads
    the config's value of such a key, not the case's; and of a grid key and
    a case's value of it, the run would follow whichever comes last, while
    the case recorded both -- as a drawn key over one is refused
    (:func:`_with_distribution_draws`).  So is a derived term reading, from
    the config (*config_value*), a key it interpolates from one *cases* set
    (#4481); not one the grid or one of *arguments* sets, which the term
    reads as the case's own value.

    Raises:
        ValueError: Naming the keys.
    """
    keys = {*grid.enumerated, *grid.derived}
    read = {key for term in grid.derived.values() for key in term.keys}
    for case in cases:
        clash = _clashes(keys, case)
        if clash:
            raise ValueError(
                f"the sweep's grid sets {clash} (sweep.constraints type: values, "
                f"or sweep.derived), but {setter} set it too"
            )
        clash = _clashes(read, case)
        if clash:
            raise ValueError(
                f"sweep.derived reads {clash}, which {setter} set for each case "
                "after the grid is laid out; the term would read the config's "
                "value, not the case's (use sweep.relations or sweep.tags, "
                "which read the case's own values)"
            )
    # A key an argument sets reads as the case's own value -- an element of
    # a list an argument sets too, as _grid_combinations reads it (#4610).
    argued = {_override_key(o) for o in arguments}
    argued |= set(overridden_values(read, arguments, grid.defaults))
    from_config = read - keys - argued
    if any(config_interpolated(config_value, key) for key in from_config):
        set_keys = sorted({_override_key(o) for case in cases for o in case} - keys)
        _refuse_interpolated_from(
            from_config,
            set_keys,
            config_value,
            "sweep.derived",
            f"which {setter} set for each case after the grid is laid out",
        )


def _clashes(keys: set[str], overrides: Sequence[str]) -> str:
    """The keys of *keys* that *overrides* set, sorted and joined; empty when
    none do.  An override sets a key it names or one under it, and, at a key
    it lies under, one it wipes or writes (``a={b: 1}`` sets ``a.b``,
    ``a=group`` does not; :func:`.control_fields.sets_key`, #2750).  An
    element key (``scenario.route.segment_ends[0]``,
    :func:`.relations.indexed_key`) is set by what sets its list (#4610)."""
    from ..odd.control_fields import sets_key  # noqa: PLC0415

    parsed = _parsed_overrides(overrides)

    def sets(key: str) -> bool:
        at = indexed_key(key)
        while at is not None:
            key = at[0]
            at = indexed_key(key)
        return any(sets_key(n, w, key) for n, w in parsed)

    return ", ".join(sorted(k for k in keys if sets(k)))


def _argument_reader(
    arguments: Sequence[str], config_value: Callable[[str], Any] | None
) -> Callable[[str], Any]:
    """A reader of a dotted key: the value the last of *arguments* naming it
    gives (``None`` for a delete), else *config_value*'s (``None`` without
    it)."""

    def value(key: str) -> Any:
        from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
            OverridesParser,
        )

        parser = OverridesParser.create()
        for argument in reversed(arguments):
            if _override_key(argument) != key:
                continue
            try:
                parsed = parser.parse_override(argument)
            except Exception:  # noqa: BLE001 -- not read
                continue
            return None if parsed.is_delete() else parsed.value()
        return config_value(key) if config_value is not None else None

    return value


def _select(cfg: Any, key: str) -> Any:
    """*cfg*'s value at the dotted *key*: ``None`` for a key it does not
    have, a missing value or an interpolation that does not resolve."""
    try:
        return OmegaConf.select(cfg, key, default=None, throw_on_missing=False)
    except Exception:  # noqa: BLE001 -- an interpolation that does not resolve
        return None


class ConfigLookup:
    """A reader of a scenario config's value at a dotted key
    (:func:`config_lookup`), and of the value a case's run would read there.

    Called with a key, the config's own value, as composed: ``None`` for a
    key it does not have, a missing value or an interpolation that does not
    resolve.  :meth:`under` reads a key the config interpolates
    (``lead_speed_kmh: ${ego_speed_kmh}``) as the run of a case with
    given overrides resolves it (#4481): from the nodes the interpolation
    reads, with the case's overrides that set one applied
    (:meth:`.interpolation.Interpolations.resolve`), never copying the
    config.  Every other key reads as the config holds it.
    """

    def __init__(self, cfg: Any) -> None:
        self._cfg = cfg
        self._interpolations = Interpolations(cfg)
        self._interpolated: dict[str, bool] = {}

    def __call__(self, key: str) -> Any:
        return _select(self._cfg, dotted_key(key))

    def interpolated(self, key: str) -> bool:
        """Whether the config reads *key* through an interpolation (an
        element key, ``a.b[0]``, through its list's or the element's own)."""
        held = self._interpolated.get(key)
        if held is None:
            held = self._interpolated[key] = reads_interpolation(self._cfg, key)
        return held

    def sources(self, key: str, candidates: Sequence[str]) -> list[str]:
        """The keys of *candidates* the config interpolates *key* from,
        directly or through other keys; none when it does not interpolate it.

        Raises:
            ValueError: If an interpolation on the way names its key by
                another (:class:`.interpolation.DynamicInterpolation`).
        """
        if not candidates or not self.interpolated(key):
            return []
        return self._interpolations.sources(dotted_key(key), candidates)

    def under(self, overrides: Sequence[str]) -> Callable[[str], Any]:
        """A reader of a case's value at a key the case's *overrides* do not
        set themselves: an interpolated one's resolved with *overrides*
        applied, any other the config's.

        The reader raises :class:`.interpolation.DynamicInterpolation` (a
        ``ValueError``) for a key whose interpolation names its key by
        another, which it cannot tell the case's value of."""
        if not overrides:
            return self

        def value(key: str) -> Any:
            if not self.interpolated(key):
                return self(key)
            try:
                return self._interpolations.resolve(dotted_key(key), overrides)
            except DynamicInterpolation as exc:
                raise DynamicInterpolation(
                    f"the sweep reads {key}, which the config interpolates "
                    f"through {exc}, naming its key by another interpolation; "
                    "which key it reads, and so its value in a case, is not "
                    "known before the case runs (name the key directly)"
                ) from None

        return value


def config_lookup(cfg: Any) -> ConfigLookup:
    """A reader of *cfg*'s value at a dotted key: ``None`` for a key it does
    not have, a missing value or an interpolation that does not resolve
    (:class:`ConfigLookup`, which also reads a key *cfg* interpolates as a
    case's run resolves it)."""
    return ConfigLookup(cfg)


def _refuse_interpolated_from(
    keys: Iterable[str],
    sources: Sequence[str],
    config_value: Callable[[str], Any] | None,
    reader: str,
    later: str,
) -> None:
    """Refuse a key of *keys* the config interpolates from one of *sources*
    (:func:`.grid.config_sources`, through other keys too), which are set
    only after *reader* reads it (*later* says by what): it would read the
    config's value, not the case's (#4481).  *keys* are those *reader* reads
    from the config: a key the case sets itself reads the case's value.

    Raises:
        ValueError: Naming the key and the sources.
    """
    for key in sorted(set(keys)):
        found = config_sources(config_value, key, sources)
        if found:
            raise ValueError(
                f"{reader} reads {key}, which the config interpolates from "
                f"{', '.join(found)}, {later}; it would read the config's "
                "value, not the case's (read the key it is interpolated from "
                "instead, or use sweep.tags, which read the case's own values)"
            )


def _relation_values(
    solver: RelationSolver,
    overrides: Sequence[str],
    config_value: Callable[[str], Any] | None,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """What a case holds for each key the relations name and no distribution
    draws (:func:`_held_values`)."""
    return _held_values(
        solver.constant_keys, solver.distributions, overrides, config_value, defaults
    )


def _held_values(
    keys: Collection[str],
    drawn: Collection[str],
    overrides: Sequence[str],
    config_value: Callable[[str], Any] | None,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """What a case holds for each of *keys*, as relations' constants
    (:func:`.relations.constant_value`): what *overrides* (the case's, then
    the run's) set, read as Hydra reads them, else *config_value*'s (a key
    it interpolates resolved with *overrides* applied,
    :func:`.grid.config_under`, #4481; refused if from one of *drawn*, the
    keys a distribution draws); ``None`` when neither holds a value.  An
    override setting a key to null (or deleting it) leaves it to *defaults*
    (``sweep.defaults``), as a null config value does."""
    wanted = set(keys)
    # An element key (``scenario.route.segment_ends[0]``) reads its list's
    # key, as sweep.tags and sweep.derived read it (case_values, #4607).
    values = overridden_values(wanted, overrides, defaults)
    # The others, from the config: one it interpolates reads as the case's
    # run resolves it -- unless from a key drawn after the relations judge
    # the case, which no case holds yet (#4481).
    unset = sorted(wanted - set(values))
    _refuse_interpolated_from(
        unset,
        sorted(drawn),
        config_value,
        "sweep.relations",
        "which a distribution draws after the relations are judged",
    )
    config = config_under(config_value, overrides)
    for key in unset:
        # An element the config interpolates (or its list) reads as the
        # case's run resolves it, as a scalar key is (#4567).
        values[key] = config_held(config_value, config, key)
    # In the order the keys were always given in.
    return {key: values[key] for key in wanted}


def _grid_relations_keep(
    combos: list[list[str]],
    relations: Sequence[Relation],
    drawn: Collection[str],
    grid: Grid,
    arguments: Sequence[str],
    config_value: Callable[[str], Any] | None,
) -> list[list[str]]:
    """*combos* (the grid's combinations, :func:`_grid_combinations`) but
    those a relation reading grid-level keys alone does not hold for: what
    a route sweep searches the routes of (#4482).

    Such a relation names no drawn key -- one that does is solved with the
    others, and its draws with them -- and reads each key as every case of
    the combination reads it, whatever route match it is on: one the grid
    enumerates or derives (which no match may set), one an argument sets
    (applied after the match), or a document parameter (``scenario.params``,
    which no match sets) the config does not interpolate.  So a combination
    it fails at drops every case of it when the relations judge them
    (:func:`_with_relations_holding` decides it as :meth:`.relations.Relation.holds`
    does here), and searching it would change nothing but the time spent,
    or a route expression's error at a combination that never runs, as the
    validator judges only those the relations keep.  A value missing or of
    the wrong type decides nothing here: the relations refuse it when they
    judge the cases.  All of *combos* when the relations keep none: the
    relations refuse the sweep then, as they did.
    """
    from ..authoring.parameters import PARAMS_KEY  # noqa: PLC0415 -- pure

    grid_keys = {*grid.enumerated, *grid.derived}
    argued = {_override_key(o) for o in arguments}

    def settled(key: str) -> bool:
        if key in grid_keys or key in argued:
            return True
        return key.startswith(f"{PARAMS_KEY}.") and not config_interpolated(
            config_value, key
        )

    early = [
        r
        for r in relations
        if not r.keys & set(drawn) and all(settled(key) for key in r.keys)
    ]
    if not early:
        return combos
    keys = sorted({key for r in early for key in r.keys})

    def keeps(relation: Relation, values: Mapping[str, Any]) -> bool:
        if any(values.get(key) is None for key in relation.keys):
            return True
        try:
            relation.check_types({key: type_of(values[key]) for key in relation.keys})
        except ValueError:
            return True
        return relation.holds(values)

    kept = []
    for combo in combos:
        values = _held_values(
            keys, drawn, [*combo, *arguments], config_value, grid.defaults
        )
        if all(keeps(relation, values) for relation in early):
            kept.append(combo)
    if not kept:
        return combos
    if len(kept) < len(combos):
        logger.info(
            "sweep.relations dropped %d of %d grid combination(s) before the "
            "route search.",
            len(combos) - len(kept),
            len(combos),
        )
    return kept


def _with_relations_holding(
    base_cases: list[list[str]],
    solver: RelationSolver,
    arguments: Sequence[str],
    config_value: Callable[[str], Any] | None,
    defaults: Mapping[str, Any],
    *,
    refuse_none: bool = True,
) -> list[list[str]]:
    """*base_cases* but those the relations cannot hold for (Z3,
    :class:`.relations.RelationSolver`), with the values each holds
    (:func:`_relation_values`).  How many were dropped is logged.

    Raises:
        ValueError: If the relations hold for none (unless not
            *refuse_none*: then none are returned), or name a key that is
            neither drawn nor held by a case, or a value of the wrong type.
    """
    kept: list[list[str]] = []
    dropped: list[str] = []
    for case in base_cases:
        try:
            solver.check(
                _relation_values(solver, [*case, *arguments], config_value, defaults)
            )
        except RelationsUnsatisfiable as exc:
            dropped.append(str(exc))
            continue
        kept.append(case)
    if dropped and not kept and refuse_none:
        raise ValueError(
            f"sweep.relations hold for none of the sweep's {len(base_cases)} "
            f"case(s); for the first: {dropped[0]}"
        )
    if dropped:
        logger.info(
            "sweep.relations dropped %d of %d case(s); the first: %s",
            len(dropped),
            len(base_cases),
            dropped[0],
        )
    return kept


#: The overrides of a route case that say where it stands among the others
#: (:func:`expand_route`), left out of its draws' seed so that a case keeps
#: its values when the map gains or loses another match (#2607).
#: ``scenario.route.kerb_offset_m`` and ``scenario.route.speed_limit_kmh``
#: are the match's own, measured on the map: left out so that a sweep that
#: starts measuring one draws as before.
_UNSEEDED_KEYS = frozenset(
    {
        "scenario.route.index",
        "scenario.route.case_count",
        "scenario.route.kerb_offset_m",
        "scenario.route.speed_limit_kmh",
    }
)


def _with_distribution_draws(
    base_cases: list[list[str]],
    distributions: Mapping[str, Any],
    samples: int,
    seed: int,
    scenario: str,
    arguments: Sequence[str],
    solver: RelationSolver | None,
    config_value: Callable[[str], Any] | None,
    defaults: Mapping[str, Any],
) -> list[list[str]]:
    """Each of *base_cases* *samples* times, each time with a value drawn for
    every key of *distributions*, in the order of the base cases.  A draw's
    seed is a hash of *seed*, *scenario*, the base case's overrides (but its
    encoded ODD case, which a change to the ODD's definition alone would move,
    and a route case's ``scenario.route.index`` and
    ``scenario.route.case_count``, which another match appearing or being
    excluded would: :data:`_UNSEEDED_KEYS`, #2607), sorted, so that the order
    of the config's keys does not count (#3356), and the sample's number
    (:mod:`.distributions`).

    The keys *solver*'s relations name are drawn together, conditioned on
    them (:meth:`.relations.RelationSolver.draw`, with the values the case
    holds: :func:`_relation_values`), from a seed of their own; the others
    each on their own as before.

    Raises:
        ValueError: If a base case (a binding, a route match or a case drawn
            from the ODD) or one of *arguments* already sets a key a
            distribution draws: the run would follow that value while the
            sweep said it was drawn.
    """
    from ..odd.control_fields import ODD_CASE_KEY  # noqa: PLC0415

    keys = set(distributions)
    for case in base_cases:
        clash = _clashes(keys, case)
        if clash:
            raise ValueError(
                f"sweep.constraints draws {clash} from a distribution, but the "
                "sweep's bindings, route or ODD sample set it too"
            )
    clash = _clashes(keys, arguments)
    if clash:
        raise ValueError(
            f"sweep.constraints draws {clash} from a distribution; an override "
            "may not set it too (drop the override, or the distribution)"
        )
    # The solver, when its relations relate a drawn key: those it draws.
    joint = solver if solver is not None and solver.related else None
    related = set(joint.related) if joint is not None else set()
    alone = {k: d for k, d in distributions.items() if k not in related}
    unseeded = _UNSEEDED_KEYS | {ODD_CASE_KEY}
    cases: list[list[str]] = []
    for case in base_cases:
        # Sorted: the case's overrides follow the order of the YAML's keys
        # (the grid's, sweep.bindings', sweep.derived's), which means nothing,
        # so a config with its keys reordered draws the same values (#3356).
        named = sorted(o for o in case if _override_key(o) not in unseeded)
        held = (
            _relation_values(joint, [*case, *arguments], config_value, defaults)
            if joint is not None
            else {}
        )
        # The case's part of each draw's identity, hashed once.
        h = fnv1a("\x1f".join([str(seed), scenario, *named]))
        for sample in range(samples):
            h_sample = fnv1a(f"\x1fsample={sample}", h)
            values = draw_case(alone, h_sample)
            if joint is not None:
                rng = random.Random(
                    fnv1a("\x1frelations", h_sample) & 0x7FFFFFFFFFFFFFFF
                )
                values.update(joint.draw(held, rng))
            # Rounded to 1e-9, which no scenario parameter resolves finer, so
            # the override reads back as the value drawn -- unless rounding
            # moves it out of its distribution's [low, high] (a bound finer
            # than 1e-9, #3658), or the rounded values break a relation the
            # drawn ones meet (a bound closer than 1e-9): those are written
            # as drawn, which reads back exactly too (#3245).  An equality
            # between drawn keys holds in Z3's exact arithmetic, not always
            # in floats either way; it keeps the rounded values.
            written = {
                k: _rounded_within(v, distributions.get(k)) for k, v in values.items()
            }
            if (
                joint is not None
                and not _relations_hold(joint, {**held, **written})
                and _relations_hold(joint, {**held, **values})
            ):
                written.update({k: values[k] for k in joint.related})
            cases.append(
                [
                    *case,
                    *(f"{k}={_override_value(v)}" for k, v in sorted(written.items())),
                ]
            )
    return cases


#: The setting a knob of a map-decided attribute writes: none a run reads.
#: It is taken off each drawn case once the case's road is chosen.
_MAP_KNOB_PREFIX = "_odd_map."


def _case_readings(
    lanelets: Sequence[int | None], definition: Any, lanelet_map: Any
) -> list[dict[str, tuple[str, Any]]]:
    """Each base case's ``(bucket, value)`` of every attribute the map decides
    on its lanelet (:func:`~autoware_carla_scenario.odd.route.lanelet_readings`),
    given by id (*lanelets*: a lanelet case's pick, a route case's spawn)."""
    from ..odd.route import lanelet_readings  # noqa: PLC0415

    graph = map_features(lanelet_map).graph
    found: list[dict[str, tuple[str, Any]]] = []
    for lanelet_id in lanelets:
        if lanelet_id is None:
            found.append({})
            continue
        try:
            lanelet = lanelet_map.laneletLayer[lanelet_id]
        except Exception:  # noqa: BLE001 - a lanelet the map lacks decides nothing
            found.append({})
            continue
        found.append(lanelet_readings(definition, lanelet, lanelet_map, graph))
    return found


def _map_knobs(
    definition: Any, buckets: list[dict[str, str]], given: Mapping[str, Any]
) -> dict[str, Any]:
    """Knobs for the attributes the map decides, keyed by attribute: each
    reaches the buckets the base cases' lanelets are in, and writes
    :data:`_MAP_KNOB_PREFIX` ``+ name``.  Not for an attribute the sweep
    already has a knob for (*given*)."""
    knobs: dict[str, Any] = {}
    for attribute in definition.attributes:
        name = attribute.name
        # A derived attribute is worked out from those it derives from.
        if name in given or attribute.derived:
            continue
        reached = sorted({b[name] for b in buckets if name in b})
        item = attribute.item
        if not reached or item is None:
            continue
        key = _MAP_KNOB_PREFIX + name
        if not item.numeric:
            knobs[name] = {"key": key, "values": {label: label for label in reached}}
            continue
        # A numeric bucket is drawn inside its own interval: the knob reaches
        # those of the reached buckets, and only them.
        edges = item.edges
        ranges: dict[str, list[float]] = {}
        for index, label in enumerate(item.labels):
            if label in reached and index + 1 < len(edges):
                ranges[label] = [edges[index], edges[index + 1]]
        if not ranges:
            continue
        low = min(r[0] for r in ranges.values())
        high = max(r[1] for r in ranges.values())
        knobs[name] = {"key": key, "values": ranges, "range": [low, high]}
    return knobs


def _undecided_shares(
    buckets: list[dict[str, str]], knobs: Mapping[str, Any]
) -> tuple[dict[str, float], list[int]]:
    """The attributes of *knobs* (:func:`_map_knobs`) a case may be drawn
    undecided in, each with the share of the draws it is undecided in, and
    the base cases the drawn cases may then go on, by index.

    A lanelet may leave an attribute undecided -- ``junction_type`` off a
    junction, ``lane_count`` in one -- or untagged (no ``speed_limit``).  A
    knob draws only the buckets of the attribute's cover item, and undecided
    is none of them, so a sweep with both junction lanelets and lanelets off
    one had every case drawn in a junction with a lane count, which no
    lanelet is (#4435).  Each base case decides a set of the attributes; a
    *maximal* one decides a set no other base case's holds more than (none
    is a strict superset of it).  An attribute a maximal base case leaves out
    is drawn undecided as often as one more bucket of its knob,
    ``1 / (buckets + 1)`` of the draws (:func:`_road_drawn`), and the drawn
    cases go on the maximal base cases only.  So a lanelet that decides less
    than another for want of a tag, or reads nothing (``{}``: not on the
    map), neither makes an attribute undecided nor takes the cases drawn
    undecided.

    Where some base case decides every attribute with a knob, it is the one
    maximal set: nothing is undecided, and every base case is returned, so
    the cases are drawn and placed as they always were."""
    names = set(knobs)
    decided = [frozenset(n for n in b if n in names) for b in buckets]
    maximal = [
        i
        for i, d in enumerate(decided)
        if d and not any(d < other for other in decided)
    ]
    left_out = sorted({n for i in maximal for n in names - decided[i]})
    if not left_out:
        return {}, list(range(len(buckets)))
    shares = {n: 1.0 / (len(knobs[n]["values"]) + 1) for n in left_out}
    return shares, maximal


def _road_drawn(
    sample: Any,
    attributes: Sequence[str],
    undecided: Mapping[str, float],
    seed: Any,
) -> dict[str, str | None]:
    """The buckets of the map's *attributes* a drawn case is put on a base
    case by (:func:`.case_choice.choose_cases`): those *sample* drew, but
    ``None`` -- undecided, which fits only a lanelet that leaves the
    attribute undecided too -- for each attribute of *undecided* that the
    case draws undecided, by that attribute's share
    (:func:`_undecided_shares`), from the sweep's *seed*, the case's index
    and the attribute's name."""
    road: dict[str, str | None] = {}
    for a in attributes:
        if a not in sample.buckets:
            continue
        share = undecided.get(a)
        if share is not None:
            h = fnv1a(f"{seed}\x1fundecided\x1f{sample.index}\x1f{a}")
            if h / 2.0**64 < share:
                road[a] = None
                continue
        road[a] = sample.buckets[a]
    return road


#: How many cases :func:`_on_some_case` draws for each it keeps, at most.
_DRAWS_PER_CASE = 20


def _on_some_case(
    sampler: Any,
    wanted: int,
    buckets: list[dict[str, str]],
    attributes: Sequence[str],
    road: Callable[[Any], Mapping[str, str | None]] | None = None,
) -> list[Any]:
    """*wanted* cases from *sampler* whose buckets for the map's *attributes*
    some base case is in, all of them.

    Each attribute's knob reaches only buckets some case is in, but not every
    combination of them is on one lanelet -- no junction where the limit is
    30, say -- and the knobs draw each attribute on its own.  So more are
    drawn (:data:`_DRAWS_PER_CASE` for each kept, in the sampler's order) and
    those on no case are passed over; if too few are left, the rest are the
    first passed over, put on the case nearest them
    (:func:`.case_choice.choose_cases`).  *road* gives a drawn case's
    buckets as it is put on a case (:func:`_road_drawn`), its ``buckets``
    without it.
    """
    drawn = sampler.sample(wanted * _DRAWS_PER_CASE)
    roads = [s.buckets if road is None else road(s) for s in drawn]
    fit = [any(_fits(r, b, attributes) for b in buckets) for r in roads]
    kept = [s for s, f in zip(drawn, fit) if f]
    if len(kept) >= wanted:
        return kept[:wanted]
    passed = [s for s, f in zip(drawn, fit) if not f]
    logger.warning(
        "Only %d of %d drawn case(s) fit a lanelet of the sweep in every "
        "bucket the map decides; %d go on the nearest one",
        len(kept),
        len(drawn),
        wanted - len(kept),
    )
    return kept + passed[: wanted - len(kept)]


def _as_run(
    sample: Any, readings: dict[str, tuple[str, Any]], attributes: Sequence[str]
) -> Any:
    """*sample* as the case it is put on runs it: the map's attributes are
    its lanelet's buckets and values, not the ones drawn (a nearest case may
    be in other buckets, and a numeric value is drawn anywhere in its
    bucket), and the knobs' own settings are gone."""
    import dataclasses  # noqa: PLC0415

    buckets = dict(sample.buckets)
    values = dict(sample.values)
    for name in attributes:
        if name in readings:
            buckets[name], values[name] = readings[name]
        else:
            buckets.pop(name, None)
            values.pop(name, None)
    overrides = [o for o in sample.overrides if not o.startswith(_MAP_KNOB_PREFIX)]
    return dataclasses.replace(
        sample, overrides=overrides, buckets=buckets, values=values
    )


def _sweep_set_keys(
    grid: Grid, distributions: Mapping[str, Any], base_cases: Sequence[Sequence[str]]
) -> set[str]:
    """The keys a sweep sets in some case besides the ODD's draw: its grid's
    (enumerated and derived), its distributions' (drawn after the ODD's
    cases, so in none of *base_cases* yet), and those *base_cases* set (a
    lanelet case's bindings, a route match's).  A cause of the visibility
    among them has the visibility derived at run time, so the ODD draw gives
    its quantile (#3391)."""
    keys = {*grid.enumerated, *grid.derived, *distributions}
    for case in base_cases:
        for override in case:
            if override.startswith("~"):
                continue
            key, _, value = override.partition("=")
            if value.strip().lower() not in ("null", ""):
                keys.add(_override_key(key))
    return keys


def _override_order(override: str) -> tuple[str, int, float, str]:
    """Where *override* sorts among a case's overrides: by its key, then its
    value -- a finite number by its value (``9`` before ``10``), before any
    other value, by its text."""
    key, _, value = override.partition("=")
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if math.isfinite(number):
        return key, 0, number, value
    return key, 1, 0.0, value


def _canonical_order(base_cases: Sequence[Sequence[str]]) -> list[int]:
    """The indices of *base_cases* sorted by their overrides, each case's
    sorted (:func:`_override_order`): an order that does not depend on the
    order a sweep writes its keys in, nor its overrides within a case
    (#4623).  Equal cases keep their order."""
    keys = [sorted(_override_order(o) for o in case) for case in base_cases]
    return sorted(range(len(base_cases)), key=keys.__getitem__)


def _with_odd_samples(
    base_cases: list[list[str]],
    odd_sample: Mapping[Any, Any],
    odd: Any,
    controls: Mapping[str, Any] | None = None,
    drawn: OddDraws | None = None,
    *,
    lanelet_map: Any = None,
    lanelets: Sequence[int | None] | None = None,
    rules: Mapping[str, Any] | None = None,
    environment_rules: Any = None,
    arguments: Sequence[str] = (),
    config_value: Callable[[str], Any] | None = None,
    grid: Grid | None = None,
    sweep_keys: Collection[str] = (),
    recorded: list[_OddDraw] | None = None,
) -> list[list[str]]:
    """``odd_sample.count`` cases (as many as base cases by default), each a
    base case -- a lanelet or a route match -- and settings drawn from the ODD.

    With *lanelet_map*, the attributes the map decides are drawn as well and
    each case is put on a base case in the buckets drawn (the module
    docstring), so a base case may run more than once, or not at all; without
    it, the base cases are taken in turn.  Either way the samples go with the
    base cases in their canonical order (:func:`_canonical_order`), so a base
    case gets the same sample whatever order the sweep writes its keys in
    (#4623); taken in turn, the cases run as *base_cases* orders them, round
    by round.  The map reads each base case's
    lanelet, one of *lanelets* (the constraints' pick, not the lanelet a
    walk-back moved its spawn to), or, without them, its
    ``ego.spawn_lanelet_id``, else its first ``*lanelet_id`` override
    (:func:`.case_choice.case_lanelet`).

    *arguments* are the run's own overrides: one that sets a key a drawn
    case sets is refused (:func:`_refuse_overridden`); one that sets the grip
    or the visibility, or its quantile, turns that draw off, as the
    scenario's config holding a value there does (*config_value*,
    :func:`config_lookup`, #2750).  A key a drawn case sets that *grid* sets
    or a derived term of it reads is refused
    (:func:`_refuse_case_set_grid_keys`).  *sweep_keys* are the keys the
    sweep sets in a case besides the ODD's draw (:func:`_sweep_set_keys`): a
    cause of the visibility among them has its quantile drawn (#3391).

    The samples drawn are added to *drawn* -- or, with *recorded*, appended
    to *recorded* instead, for the caller to add those whose cases it keeps
    (:func:`_record_kept_draws`, #4183)."""
    from openodd import ParameterSpace  # noqa: PLC0415

    from ..odd.control_fields import sets_any  # noqa: PLC0415
    from ..odd.registry import resolve_odd  # noqa: PLC0415
    from ..odd.sampler import (  # noqa: PLC0415
        ODD_CASE_KEY,
        QUANTILE_DRAWS,
        encode_case,
        key_name,
        sample_draws,
        sample_knobs,
        sample_odd,
        sample_seed,
        search_from_config,
    )

    raw = {key_name(k): v for k, v in odd_sample.items()}
    parsed_arguments = _parsed_overrides(arguments)
    for name, key, _quantity, fixed in QUANTILE_DRAWS:
        # Read strictly first (check_sample_settings()): "ture" is refused
        # whatever the arguments say (#1756).  The run names the grip or the
        # visibility, or where it is: the case draws none, as a case that
        # names one keeps it -- and so does the scenario's own config (#2750):
        # the run follows its value, so a quantile drawn would be recorded
        # and searched over for nothing.
        named = (key, *fixed)
        if sample_draws(raw, name) and (
            sets_any(parsed_arguments, named)
            or (
                config_value is not None
                and any(config_value(k) is not None for k in named)
            )
        ):
            raw[name] = False
    # The base cases in a canonical order, whatever order the sweep writes
    # its keys or their overrides in: the samples are paired with them in
    # this order, so a combination keeps its ODD sample when the grid's keys
    # are swapped (#4623).  *written* is each one's position as the sweep
    # wrote it, which the runs keep.
    written = _canonical_order(base_cases)
    base_cases = [base_cases[j] for j in written]
    if lanelets is not None:
        lanelets = [lanelets[j] for j in written]
    readings: list[dict[str, tuple[str, Any]]] = []
    buckets: list[dict[str, str]] = []
    map_attributes: list[str] = []
    undecided: dict[str, float] = {}
    # The base cases the drawn cases may go on, by index (_undecided_shares).
    placeable: list[int] = list(range(len(base_cases)))
    if lanelet_map is not None:
        definition = resolve_odd(sample_odd(raw, odd))
        if lanelets is None:
            lanelets = [_case_lanelet(case) for case in base_cases]
        readings = _case_readings(lanelets, definition, lanelet_map)
        buckets = [{a: b for a, (b, _v) in r.items()} for r in readings]
        given = dict(sample_knobs(raw))
        map_knobs = _map_knobs(definition, buckets, given)
        if map_knobs:
            raw["knobs"] = {**map_knobs, **given}
            map_attributes = list(map_knobs)
            undecided, placeable = _undecided_shares(buckets, map_knobs)
    sampler, search, count = search_from_config(
        raw,
        odd=odd,
        controls=controls,
        drawn=drawn,
        rules=rules,
        environment_rules=environment_rules,
        # A traffic mean the run's own overrides give counts too.
        config_value=_argument_reader(arguments, config_value),
        sweep_keys=sweep_keys,
    )
    wanted = len(base_cases) if count is None else count
    seed = sample_seed(raw)

    def road(sample: Any) -> Mapping[str, str | None]:
        if not undecided:
            return sample.buckets
        return _road_drawn(sample, map_attributes, undecided, seed)

    targets = [buckets[i] for i in placeable] if map_attributes else []
    if search is not None:
        samples = search.sample(wanted)
    elif map_attributes:
        samples = _on_some_case(sampler, wanted, targets, map_attributes, road)
    else:
        samples = sampler.sample(wanted)
    space = search.space if search is not None else ParameterSpace.of(sampler)
    if map_attributes:
        chosen, full = _choose_cases(
            [road(s) for s in samples], targets, map_attributes
        )
        indices = [placeable[i] for i in chosen]
        # Every attribute the map decides is the lanelet's, a derived one too
        # (it has no knob, but it was derived from the buckets drawn).
        decided = sorted({*map_attributes, *(n for r in readings for n in r)})
        samples = [
            _as_run(sample, readings[i], decided) for sample, i in zip(samples, indices)
        ]
        cases = [base_cases[i] for i in indices]
    else:
        cases = [base_cases[i % len(base_cases)] for i in range(len(samples))]
    # Before the draws are recorded: a refused sweep draws nothing.
    _refuse_overridden(samples, arguments, raw, odd, controls, rules, environment_rules)
    if grid is not None:
        _refuse_case_set_grid_keys(
            grid,
            [s.overrides for s in samples],
            "the ODD sample",
            config_value,
            arguments,
        )
    odd_cases = [f"++{ODD_CASE_KEY}={encode_case(sample, space)}" for sample in samples]
    if recorded is not None:
        recorded.append(_OddDraw(sampler.odd, list(samples), odd_cases))
    elif drawn is not None:
        drawn.add(sampler.odd, samples)
    logger.info(
        "Drew %d case(s) from ODD %s over %s (%s)%s",
        len(samples),
        sampler.odd.name,
        ", ".join(sampler.attributes),
        sampler.strategy,
        f"; aiming at situations {sampler.situation_holes}"
        if sampler.situation_holes
        else "",
    )
    if search is not None:
        explored = sum(sample.flaky is not None for sample in samples)
        logger.info(
            "%d of them chosen for instability, learnt from %d earlier run(s)",
            explored,
            len(search.model),
        )
    if map_attributes:
        logger.info(
            "Put them on the road drawn (%s): %d of %d on a lanelet in every "
            "bucket drawn; %d of %d base case(s) run",
            ", ".join(map_attributes),
            full,
            len(samples),
            len(set(indices)),
            len(base_cases),
        )
    # Each run gets its case, to record with its outcome in its coverage file:
    # as it runs it, on the lanelet it is put on.
    runs = [
        [*case, *sample.overrides, odd_case]
        for case, sample, odd_case in zip(cases, samples, odd_cases)
    ]
    if map_attributes:
        return runs
    # Taken in turn, the base cases run in the order the sweep wrote them,
    # each round of them as the one before: only which sample each gets
    # follows the canonical order.  A last round short of a sample for every
    # base case runs those first in the canonical order.
    n = len(base_cases)
    return [
        runs[i]
        for i in sorted(range(len(runs)), key=lambda i: (i // n, written[i % n]))
    ]


def _refuse_overridden(
    samples: Sequence[Any],
    arguments: Sequence[str],
    raw: Mapping[str, Any],
    odd: Any,
    controls: Mapping[str, Any] | None,
    rules: Mapping[str, Any] | None,
    environment_rules: Any,
) -> None:
    """Refuse *arguments* that set a key one of the drawn *samples* sets.

    The run's overrides come after a case's, so Hydra runs the argument's
    value -- while the case records the value drawn (``++odd_case``), its
    weather effects follow that value, coverage counts its bucket and the
    flaky search learns from it (#1995).  Pinning the value instead would
    need it read back into a bucket, which a value outside the ODD's has
    not; the sweep's own knobs pin it exactly, so the message says how.
    An argument clashes with a drawn key it names or one it lies under, and
    with one under it only where it wipes it or its mapping writes it
    (``traffic.vehicles.speed_factor={mean: 1.2}`` sets the drawn
    ``traffic.vehicles.speed_factor.mean``; ``={std: 0.1}`` does not, nor
    does a config group's selection, ``traffic=sumo``;
    :func:`.control_fields.sets_key`, #2750).

    Raises:
        ValueError: Naming each argument, the keys drawn it sets, what draws
            them, and how to hold them instead.
    """
    from ..odd.control_fields import sets_key  # noqa: PLC0415

    drawn = sorted({_override_key(o) for sample in samples for o in sample.overrides})
    # Each argument key clashing, in order, with the drawn keys it sets.
    clashes: dict[str, list[str]] = {}
    for set_key, written in _parsed_overrides(arguments):
        hit = [d for d in drawn if sets_key(set_key, written, d)]
        if hit:
            clashes.setdefault(set_key, [])
            clashes[set_key] = sorted({*clashes[set_key], *hit})
    if not clashes:
        return
    from ..odd.registry import resolve_odd  # noqa: PLC0415
    from ..odd.sampler import (  # noqa: PLC0415
        case_settings,
        controls_from_mapping,
        sample_knobs,
        sample_odd,
        scenario_backend,
    )

    settings = case_settings(
        resolve_odd(sample_odd(raw, odd)),
        controls_from_mapping(sample_knobs(raw), "sweep.odd_sample.knobs"),
        controls_from_mapping(controls),
        scenario_backend(rules, environment_rules),
    )
    raise ValueError(_overridden_message(clashes, settings))


#: Every key a ``sweep`` section takes, each read by the sweeper or a batch:
#: ``constraints``, ``bindings``, ``exclude``, ``route``, ``odd_sample``,
#: ``samples``, ``seed``, ``relations`` and ``distinct`` by
#: :func:`expand_sweep`; ``derived``, ``defaults``, ``tags`` and
#: ``case_tags_filter`` by its grid (:func:`.grid.parse_grid`);
#: ``case_index`` by :func:`expand_sweep` too; ``job_timeout_seconds`` and
#: ``resume_from`` by the lanelet sweeper
#: (:mod:`.lanelet_constraint_sweeper`) alone: a ``--multirun`` batch
#: refuses the first and warns of the second (``examples.run``, #3386).  Any
#: other key is refused
#: (:func:`check_sweep_keys`, #3342).
SWEEP_KEYS: tuple[str, ...] = (
    "constraints",
    "bindings",
    "exclude",
    "route",
    "odd_sample",
    "samples",
    "seed",
    "relations",
    "distinct",
    "derived",
    "defaults",
    "tags",
    "case_tags_filter",
    "case_index",
    "job_timeout_seconds",
    "resume_from",
)


def check_sweep_keys(sweep: Mapping[Any, Any]) -> None:
    """Refuse a ``sweep`` holding a key that nothing reads, rather than
    ignore it (#3342): a misspelled ``constraint:`` ran the scenario once, as
    if it were concrete, a ``relation:`` ran every case and a ``sample: 5``
    one case, not five.  The error names each unknown key, the closest
    known one where there is one, and the keys a sweep takes
    (:data:`SWEEP_KEYS`).

    Raises:
        ValueError: If *sweep* has a key not in :data:`SWEEP_KEYS`.
    """
    from ..odd.sampler import key_name  # noqa: PLC0415

    unknown = [key_name(key) for key in sweep if key not in SWEEP_KEYS]
    if not unknown:
        return
    named = []
    for key in unknown:
        close = difflib.get_close_matches(key, SWEEP_KEYS, n=1, cutoff=0.6)
        named.append(f"{key} (did you mean {close[0]}?)" if close else key)
    raise ValueError(
        f"sweep has unknown key{'s' if len(unknown) > 1 else ''} "
        f"{', '.join(named)}; a sweep takes {', '.join(SWEEP_KEYS)}"
    )


def check_sweep_shape(sweep_cfg: Any) -> None:
    """Refuse a config's ``sweep`` value (``OmegaConf.select(cfg, "sweep")``)
    that is neither null nor a mapping, resolving nothing in it.

    What a run that does not expand the sweep checks of it (``examples/run.py``,
    the lanelet sweeper before its step 0): an interpolation inside a sweep
    that only expanding it reads is not resolved, as before (#2279).

    Raises:
        ValueError: If *sweep_cfg* is neither null nor a mapping.
    """
    if sweep_cfg is None or isinstance(sweep_cfg, (DictConfig, Mapping)):
        return
    raise ValueError(
        "sweep must be a mapping (constraints, route, odd_sample, ...), "
        f"got {_shape(sweep_cfg)}"
    )


def sweep_section(sweep_cfg: Any) -> dict[str, Any] | None:
    """A config's ``sweep`` value (``OmegaConf.select(cfg, "sweep")``) as a
    plain dict, resolved; ``None`` when the config has no sweep.

    Only a missing ``sweep`` or null is no sweep: ``[]``, ``false``, ``0`` or
    ``""`` is the wrong shape, an easy slip in YAML that must not run the
    scenario once, as if it were concrete (#2279).  ``scenario-expand``, a
    ``--multirun`` batch (:func:`expand_config`), a batch run without one
    (``examples/run.py``) and the lanelet sweeper all read it this way.

    Raises:
        ValueError: If *sweep_cfg* is neither null nor a mapping
            (:func:`check_sweep_shape`).
    """
    check_sweep_shape(sweep_cfg)
    if sweep_cfg is None:
        return None
    if isinstance(sweep_cfg, DictConfig):
        container = OmegaConf.to_container(sweep_cfg, resolve=True)
    else:
        container = dict(sweep_cfg)
    assert isinstance(container, dict)  # a DictConfig's container is a dict
    from ..odd.sampler import key_name  # noqa: PLC0415

    return {key_name(key): value for key, value in container.items()}


def check_constraint_keys(
    sweep: Mapping[Any, Any],
    *,
    expands: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refuse a ``sweep.constraints`` with more than one target key, a
    ``sweep.constraints``, ``sweep.bindings``, ``sweep.exclude``,
    ``sweep.route`` or ``sweep.odd_sample`` of the wrong shape, and a key
    a sweep does not take (:func:`check_sweep_keys`, #3342).

    A sweep enumerates one parameter; the others a case needs are derived from
    its lanelet by ``sweep.bindings``.  A second key used to be ANDed into the
    first one's search and dropped, so it is refused rather than half honoured.
    ``sweep.constraints`` maps that key to a list of constraints,
    ``sweep.bindings`` maps each key it sets to a binding (a mapping), and
    ``sweep.exclude`` maps each key to a list of values (or null), and
    ``sweep.route`` and ``sweep.odd_sample`` are mappings (or null).
    A route search derives nothing from a pick, so ``sweep.bindings`` beside
    ``sweep.route`` is refused rather than silently dropped (#2454); so are,
    in a sweep that expands, bindings without a lanelet constraint,
    ``sweep.exclude`` without one or a route search, and a ``sweep.samples``
    above 1 without a distribution (#2607), and a ``sweep.seed`` without one
    (#3125, in a sweep that expands nothing too); ``sweep.distinct`` is a list of
    keys, refused without a lanelet constraint; and, in a sweep that expands
    nothing, ``sweep.derived``, ``sweep.tags`` and ``sweep.case_tags_filter``
    (#2813).
    Its other keys may each hold a distribution (:mod:`.distributions`),
    checked here with ``sweep.samples``, ``sweep.seed`` and
    ``sweep.relations`` (:mod:`.relations`).
    Callers run this before loading the map, so a bad config fails at once
    rather than after a clone.

    *expands* says the sweep will have cases to expand that *sweep* does
    not hold yet: a document's own sweep, checked before its export adds
    the route search or the lanelet constraint its placement sweeps
    (``authoring.validator``).  The sections that need cases to apply to
    (``relations``, ``derived``, ``tags``, ``case_tags_filter``, and those
    :func:`_check_used` checks) are then judged as in a sweep that expands.

    Returns:
        ``sweep.constraints`` split: the lanelet key with its constraints (at
        most one), and the keys drawn from a distribution, each parsed.

    Raises:
        ValueError: If *sweep* has a key a sweep does not take (#3342), or
            ``sweep.constraints`` has more than one key, or one of
            those sections is not shaped as above (#1951), or a route search
            has bindings, or bindings, ``exclude``, ``samples`` or
            ``distinct`` would be ignored (#2607), or ``seed`` would
            (#3125), or ``derived``, ``tags``
            or ``case_tags_filter`` would (#2813), or ``distinct`` is not a
            list of keys.
    """
    # Before anything is read from it: a misspelled key would read as a
    # missing section (#3342).
    check_sweep_keys(sweep)
    # Only a missing section or null is empty: [], 0, false or "" is not a
    # mapping (#2134).
    for key, what in (("route", "a route search"), ("odd_sample", "its settings")):
        value = sweep.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(
                f"sweep.{key} must be {what} (a mapping), got {_shape(value)}"
            )
    constraints_cfg = _section(sweep, "constraints")
    if not isinstance(constraints_cfg, Mapping):
        raise ValueError(
            "sweep.constraints must map the one parameter it sweeps (such as "
            "ego.spawn_lanelet_id) to a list of constraints, got "
            f"{_shape(constraints_cfg)}"
        )
    for key, constraint_list in constraints_cfg.items():
        if not _is_list(constraint_list):
            raise ValueError(
                f"sweep.constraints.{key} must be a list of constraints "
                f"(- type: ...), got {_shape(constraint_list)}"
            )
    # A key drawn from a distribution is a scalar parameter of its own; the
    # lanelet constraints still sweep one key.
    lanelet, distributions = _split_constraints(sweep)
    if len(lanelet) > 1:
        raise ValueError(
            "sweep.constraints sweeps one parameter; got keys "
            f"{list(lanelet)}. Keep the constraints of one key and derive the "
            "others from its lanelet with sweep.bindings."
        )
    _samples(sweep.get("samples"))
    _draw_seed(sweep.get("seed"))
    # The grid's sections (derived, defaults, tags, case_tags_filter).
    parse_grid(sweep, distributions)
    # An odd_sample of {} draws (its settings at their defaults, #3827).
    expands = bool(
        expands
        or constraints_cfg
        or sweep.get("route")
        or sweep.get("odd_sample") is not None
    )
    _check_relations(sweep, _drawn(distributions), expands=expands)
    bindings_cfg = _section(sweep, "bindings")
    if not isinstance(bindings_cfg, Mapping):
        raise ValueError(
            "sweep.bindings must map each parameter it sets to a binding "
            f"({{type: ...}}), got {_shape(bindings_cfg)}"
        )
    for key, binding_cfg in bindings_cfg.items():
        if not isinstance(binding_cfg, Mapping):
            raise ValueError(
                f"sweep.bindings.{key} must be a binding ({{type: ...}}), got "
                f"{_shape(binding_cfg)}"
            )
    if sweep.get("route") and bindings_cfg:
        raise ValueError(
            "sweep has both a route search and bindings; a route search "
            "places the ego itself (ego.spawn_*, ego.goal_*, scenario.route.*) "
            "and derives nothing from a pick, so drop sweep.bindings "
            f"({', '.join(str(key) for key in bindings_cfg)})"
        )
    exclude_cfg = _section(sweep, "exclude")
    if not isinstance(exclude_cfg, Mapping):
        raise ValueError(
            "sweep.exclude must map each parameter to the list of values a case "
            f"may not hold there, got {_shape(exclude_cfg)}"
        )
    for key, values in exclude_cfg.items():
        if values is not None and not _is_list(values):
            raise ValueError(
                f"sweep.exclude.{key} must be a list of values, got {_shape(values)}"
            )
    distinct = _distinct_keys(sweep.get("distinct"))
    if distinct and not lanelet:
        raise ValueError(
            "sweep.distinct keeps one lanelet case per value of its keys, and "
            "the sweep has no lanelet constraint; drop sweep.distinct "
            f"({', '.join(distinct)})"
        )
    if expands:
        _check_used(sweep, lanelet, _drawn(distributions), bindings_cfg, exclude_cfg)
    else:
        _check_grid_unused(sweep)
        # A seed draws nothing in a sweep that runs as concrete either.
        _check_seed_used(sweep, _drawn(distributions))
    return lanelet, distributions


def _distinct_keys(value: Any) -> list[str]:
    """``sweep.distinct``: the keys whose values, together, a lanelet case
    must not share with an earlier one.  Missing or null, none.

    Raises:
        ValueError: If it is not a list of keys (strings).
    """
    if value is None:
        return []
    if not _is_list(value) or not all(isinstance(key, str) for key in value):
        raise ValueError(
            "sweep.distinct must be a list of keys (such as "
            f"[ego.spawn_lanelet_id, ego.spawn_s]), got {_shape(value)}"
        )
    return [str(key) for key in value]


def _check_used(
    sweep: Mapping[Any, Any],
    lanelet: Mapping[str, Any],
    distributions: Mapping[str, Any],
    bindings: Mapping[Any, Any],
    exclude: Mapping[Any, Any],
) -> None:
    """Refuse a ``sweep.bindings``, ``sweep.exclude``, ``sweep.samples``
    (above 1) or ``sweep.seed`` that nothing in the sweep would read, rather
    than ignore it (#2607, #3125): bindings derive from a lanelet
    constraint's pick, ``exclude`` drops lanelet cases and route matches,
    ``samples`` repeats the distributions' draws and ``seed`` seeds them
    (:func:`_check_seed_used`)."""
    if bindings and not lanelet:
        raise ValueError(
            "sweep.bindings derive values from the lanelet a constraint picks, "
            "and the sweep has no lanelet constraint; drop sweep.bindings "
            f"({', '.join(str(key) for key in bindings)})"
        )
    if exclude and not (lanelet or sweep.get("route")):
        raise ValueError(
            "sweep.exclude drops lanelet cases and route matches, and the sweep "
            "has neither a lanelet constraint nor a route search; drop "
            f"sweep.exclude ({', '.join(str(key) for key in exclude)})"
        )
    if _samples(sweep.get("samples")) > 1 and not distributions:
        raise ValueError(
            "sweep.samples repeats each case with values drawn from the "
            "distributions in sweep.constraints, and the sweep has none; drop "
            "sweep.samples"
        )
    _check_seed_used(sweep, distributions)


def _check_seed_used(
    sweep: Mapping[Any, Any], distributions: Mapping[str, Any]
) -> None:
    """Refuse a ``sweep.seed`` in a sweep with no distribution, whose draws
    are all it seeds (#3125): the ODD sample's draws follow
    ``sweep.odd_sample.seed`` (else the run's ``seed``), and a grid
    enumerates its values, so the seed would change nothing."""
    if _draw_seed(sweep.get("seed")) is not None and not distributions:
        raise ValueError(
            "sweep.seed seeds the values drawn from the distributions in "
            "sweep.constraints, and the sweep has none; drop sweep.seed (the "
            "ODD sample's draws follow sweep.odd_sample.seed, else the run's "
            "seed)"
        )


def _check_grid_unused(sweep: Mapping[Any, Any]) -> None:
    """Refuse a ``sweep.derived``, ``sweep.tags`` or ``sweep.case_tags_filter``
    in a sweep that expands nothing (no constraints, route search or ODD
    sample), rather than run the scenario once as if it were concrete with
    no derived key set and no tag written (#2813), as :func:`_check_used`
    refuses sections nothing reads (#2607) and ``sweep.relations`` are
    refused (:func:`_check_relations`).  ``sweep.defaults``, which an export
    writes for every document with a sweep, sets nothing and is let be."""
    unused = [
        f"sweep.{key}"
        for key in ("derived", "tags", "case_tags_filter")
        if sweep.get(key)
    ]
    if unused:
        raise ValueError(
            f"{', '.join(unused)} apply to the cases a sweep expands to, and "
            "the sweep has no constraints, route or odd_sample to expand; drop "
            f"{', '.join(unused)}, or give the sweep cases to expand"
        )


def _check_relations(
    sweep: Mapping[Any, Any], distributions: Mapping[str, Any], *, expands: bool
) -> None:
    """Refuse a ``sweep.relations`` that does not parse, compares a drawn
    parameter with a string or a bool, has nothing to apply to (not
    *expands*: no constraints, route or ODD sample), or -- naming only drawn parameters --
    cannot hold within their distributions' bounds (Z3, :mod:`.relations`):
    before the map is loaded.  Relations naming a value of the case are
    solved for each case instead."""
    relations = parse_relations(sweep.get("relations"))
    if not relations:
        return
    if not expands:
        raise ValueError(
            "sweep.relations apply to the cases a sweep expands to, and the "
            "sweep has no constraints, route or odd_sample to expand"
        )
    solver = RelationSolver(relations, distributions)
    if not solver.constant_keys:
        solver.check()


def _section(sweep: Mapping[Any, Any], key: str) -> Any:
    """``sweep[key]``, or ``{}`` when it is missing or null: a falsy value of
    another type (``[]``, ``0``, ``false``, ``""``) is kept, for the caller to
    refuse as the wrong shape."""
    value = sweep.get(key)
    return {} if value is None else value


def _is_list(value: Any) -> bool:
    """Whether *value* is a list as YAML writes one (a list or a tuple)."""
    return isinstance(value, (list, tuple, ListConfig))


def _shape(value: Any) -> str:
    """*value* as an error about its shape shows it: a mapping or a list
    named as one, then the value itself."""
    if isinstance(value, Mapping):
        return f"a mapping, {shown(value)}"
    if _is_list(value):
        return f"a list, {shown(value)}"
    return shown(value)


def _lanelet_cases(
    sweep: Mapping[Any, Any], lanelet_map: Any
) -> tuple[list[list[str]], list[int]]:
    """One override list per lanelet the constraints match, bindings applied,
    and the pick each one is for.

    Picks whose cases end the same -- a walk-back moving the target key to
    the same predecessor -- give that case once, the first pick's (#1950),
    which is the pick it is returned with.  The pick is the lanelet the ODD
    reads the case's road on (docs/odd.md, "The road a case is on"): a
    walk-back moves the target key off it, so the case's overrides do not
    name it (#2454).  ``sweep.distinct`` is not applied here
    (:func:`_distinct_cases`): ``sweep.relations`` may drop the first case of
    a start, and another of its cases must then be kept (#2691).

    *sweep* has passed :func:`check_constraint_keys`.

    A ``sweep.exclude`` key that no case can set -- none of the keys the
    sweep declares, :func:`_declared_lanelet_keys` -- is refused before the
    map is matched (:func:`_refuse_exclude_keys_undeclared`, #4126).

    Raises:
        ValueError: If the constraints, bindings or exclusions do not parse,
            or the constraints are empty, or a ``sweep.exclude`` key is none
            a case can set.
    """
    constraints_cfg = _split_constraints(sweep)[0]
    # Constraints are keyed by the target parameter (e.g. ego.spawn_lanelet_id);
    # each value is a list of constraint dicts.  That there is one such key,
    # and each section's shape, expand_sweep (the only caller) has checked
    # already (check_constraint_keys).
    constraints: list[Constraint] = []
    target_key: str | None = None
    for target_key, constraint_list in constraints_cfg.items():
        constraints.extend(parse_constraint(c) for c in constraint_list)
    if not constraints or target_key is None:
        raise ValueError("sweep.constraints is empty; nothing to expand.")
    # Before the map is matched: what a case can set does not depend on it,
    # so a key no case can set is refused on any map (#4126).
    _refuse_exclude_keys_undeclared(
        _declared_lanelet_keys(target_key, sweep.get("bindings") or {}),
        sweep.get("exclude") or {},
    )

    # The map's shared features' graph: the constraints and the bindings
    # read the same features (its stop lines, its traffic side) through it.
    routing_graph = map_features(lanelet_map).graph
    matched_ids = find_matching_lanelets(constraints, lanelet_map, routing_graph)
    if not matched_ids:
        logger.warning("No lanelets match the given constraints.")
        return [], []

    bindings: list[Binding] = [
        parse_binding(key, b_cfg)
        for key, b_cfg in (sweep.get("bindings") or {}).items()
    ]
    excluded = _excluded_overrides(sweep)
    cases: list[list[str]] = []
    case_picks: list[int] = []
    # Each distinct case, by its overrides, and the picks that end as it.
    picks_of: dict[tuple[str, ...], list[int]] = {}
    # Why picks were skipped, for the warning when every one was.
    binding_failures = 0
    excluded_picks = 0
    for lid in matched_ids:
        bound = _bind_case(bindings, target_key, lid, lid, lanelet_map, routing_graph)
        if bound is not None and bound[2] is not None:
            # The target's own spawn walked forward off the pick (#2730): the
            # case starts on that lanelet, so every binding -- a route_through
            # that would otherwise begin behind the ego, or take another branch
            # at a fork than the one the spawn is on -- reads it, not the pick.
            bound = _bind_case(
                bindings, target_key, bound[2], lid, lanelet_map, routing_graph
            )
        if bound is None:
            binding_failures += 1
            continue
        values, raw, _ = bound
        hit = _excluded_key(raw, excluded)
        if hit is not None:
            logger.info(
                "Lanelet %d's case ends with %s=%s, which sweep.exclude "
                "names; skipping this lanelet.",
                lid,
                hit,
                values[hit][0],
            )
            excluded_picks += 1
            continue
        case = [f"{key}={value}" for key, (value, _) in values.items()]
        # A walk-back can move the target key off the pick, so picks that
        # walk back to the same lanelet can end as the same case: it runs
        # once, as the first pick's (#1950).
        picks = picks_of.setdefault(tuple(case), [])
        if not picks:
            cases.append(case)
            case_picks.append(lid)
        picks.append(lid)
    if not cases:
        logger.warning(
            "All %d matched lanelets were skipped: a binding failed for %d, "
            "and sweep.exclude names the case of %d.",
            len(matched_ids),
            binding_failures,
            excluded_picks,
        )
    for case_key, picks in picks_of.items():
        if len(picks) > 1:
            logger.info(
                "Lanelets %s give the same case %s once their bindings are "
                "applied; it runs once, as lanelet %d's.",
                ", ".join(str(pick) for pick in picks),
                list(case_key),
                picks[0],
            )
    return cases, case_picks


def _bind_case(
    bindings: list[Binding],
    target_key: str,
    origin: int,
    lid: int,
    lanelet_map: Any,
    routing_graph: Any,
) -> tuple[dict[str, tuple[str, str | None]], dict[str, Any], int | None] | None:
    """The overrides *bindings* give pick *lid*, resolved from lanelet *origin*.

    Returns ``(values, raw, forward)``: each key's (value, who wrote it) and
    its value as written, and the lanelet the target key's own spawn walked
    forward to (#2730), if it did while *origin* is the pick -- the caller then
    resolves the case again from that lanelet.  ``None`` if a binding fails,
    so the pick is dropped.
    """
    # Key -> (value, who wrote it).  The origin is only the target key's
    # default: a walk-back of the target's own spawn moves it.  Every other
    # write -- a binding's value, or a walk-back moving its spawn's
    # lanelet -- must agree with any other write to the same key.
    values: dict[str, tuple[str, str | None]] = {target_key: (str(origin), None)}
    # Each key's value as written, for sweep.exclude to read a list's
    # elements (written in the same order as *values*, so the last wins).
    raw: dict[str, Any] = {target_key: origin}
    for binding in bindings:
        try:
            result = binding.resolve(origin, lanelet_map, routing_graph)
        except Exception:
            logger.warning(
                "Binding %s failed for lanelet %d; skipping this lanelet.",
                binding.target_key,
                lid,
                exc_info=True,
            )
            return None
        _write_override(
            values,
            binding.target_key,
            _override_value(result.value),
            f"binding {binding.target_key}",
            lid,
        )
        raw[binding.target_key] = result.value
        if result.lanelet_id_override is not None:
            moved = _walk_back_lanelet_key(
                binding.target_key, result.lanelet_id_override
            )
            # getattr: a binding's result need not be a BindingResult.
            forward = bool(getattr(result, "walked_forward", False))
            if forward and moved == target_key and origin == lid:
                return values, raw, result.lanelet_id_override
            _write_override(
                values,
                moved,
                str(result.lanelet_id_override),
                f"the walk of binding {binding.target_key}",
                lid,
            )
            raw[moved] = result.lanelet_id_override
    return values, raw, None


def _declared_lanelet_keys(target_key: str, bindings: Mapping[Any, Any]) -> list[str]:
    """Every key a lanelet case of the sweep can set, in the order it
    declares them, whatever the map (#4126): the constraints' *target_key*,
    each ``sweep.bindings`` key, and the lanelet key beside each binding key
    that is a spawn's ``s`` (:func:`.bindings.walk_back_sibling`:
    ``<prefix>.s`` -> ``<prefix>.lanelet_id``, ``spawn_s`` ->
    ``spawn_lanelet_id``, ``goal_s`` -> ``goal_lanelet_id``), which a
    walk-back or walk-forward moves when it moves the spawn.

    :func:`_bind_case` writes no other key: the target key, a binding's own
    key and, for a result with a ``lanelet_id_override``, that key's sibling
    (:func:`_walk_back_lanelet_key`, which refuses a key without one).  A
    sibling is declared whether or not a pick walks on a given map or
    offset, as a case may set it.
    """
    keys: list[str] = [target_key]
    for key in (str(k) for k in bindings):
        for declared in (key, walk_back_sibling(key)):
            if declared is not None and declared not in keys:
                keys.append(declared)
    return keys


def _refuse_exclude_keys_undeclared(
    declared: Sequence[str], exclude: Mapping[Any, Any]
) -> None:
    """Refuse a ``sweep.exclude`` key that no lanelet case can set, one not
    *declared* (:func:`_declared_lanelet_keys`), #4126: it would drop no
    case, and the cases would run as if nothing were excluded.  Such a key
    is a misspelling, or one only the grid, the config, an argument, the
    distributions or the ODD draws set, none of which ``sweep.exclude``
    reads.  A declared key is kept whether or not its values match any
    case's, or any case on this map sets it.

    Raises:
        ValueError: If a key of *exclude* is not *declared*, naming it and
            the declared keys.
    """
    unset = [str(key) for key in exclude if str(key) not in declared]
    if unset:
        raise ValueError(
            f"sweep.exclude names {', '.join(unset)}, which no lanelet case "
            "sets (its target key, sweep.bindings or the lanelet key a "
            "binding's walk moves), so it would drop no case; the cases set "
            f"{', '.join(declared)}. Drop or correct the key."
        )


#: The keys a route match sets in its case (:func:`placed_route_matches`),
#: which ``sweep.exclude`` can name in a route sweep: the ego's spawn, its
#: goal (only with ``ego_goal``, but an export excludes the map's lanelets
#: from it whatever the search, ``ROUTE_EXCLUDED_KEYS``) and the match's
#: ``scenario.route.*`` keys (:meth:`~autoware_carla_scenario.route.model.RouteMatch.to_config`).
_ROUTE_MATCH_KEYS: tuple[str, ...] = (
    "ego.spawn_lanelet_id",
    "ego.spawn_s",
    "ego.goal_lanelet_id",
    "ego.goal_s",
    "scenario.route.index",
    "scenario.route.lanelet_ids",
    "scenario.route.start_s",
    "scenario.route.end_s",
    "scenario.route.segment_kinds",
    "scenario.route.segment_ends",
    "scenario.route.segment_lanelet_counts",
    "scenario.route.junction_turns",
)


def _refuse_route_exclude_keys(
    exclude: Mapping[Any, Any] | None, label: str = "sweep.exclude"
) -> None:
    """Refuse an *exclude* key that no route match sets (#4126): one not
    in :data:`_ROUTE_MATCH_KEYS`, which would drop no match.  Such a key is
    a misspelling, or one only the grid, the config, an argument, the
    distributions or the ODD draws set.  The keys are the same for every
    search, so it is refused whether or not the search matches anything.

    Raises:
        ValueError: Naming *label*, the keys and the keys a match sets.
    """
    unset = [str(key) for key in (exclude or {}) if str(key) not in _ROUTE_MATCH_KEYS]
    if unset:
        raise ValueError(
            f"{label} names {', '.join(unset)}, which no route match sets, so it "
            f"would drop no case; a match sets {', '.join(_ROUTE_MATCH_KEYS)}. "
            "Drop or correct the key."
        )


def _refuse_distinct_keys_unset(
    cases: Sequence[Sequence[str]], distinct: Sequence[str]
) -> None:
    """Refuse a ``sweep.distinct`` key that none of the lanelet *cases* sets
    (#3871): it reads as unset, the same for every case, so it distinguishes
    nothing -- and alone it keeps only the first case.  Such a key is a
    misspelling, or one only the config, an argument, the distributions or
    the ODD draws set, none of which ``sweep.distinct`` reads.  No cases,
    nothing to refuse.

    Raises:
        ValueError: If a key of *distinct* is set by none of *cases*.
    """
    if not cases or not distinct:
        return
    set_keys = {_override_key(o) for case in cases for o in case}
    unset = [key for key in distinct if key not in set_keys]
    if unset:
        raise ValueError(
            f"sweep.distinct names {', '.join(unset)}, which no lanelet case "
            "sets (its target key, sweep.bindings or the grid), so it would read "
            "the same for every case and keep only the first; the cases set "
            f"{', '.join(sorted(set_keys))}. Drop or correct the key."
        )


def _distinct_cases(
    cases: list[list[str]], picks: list[int], distinct: Sequence[str]
) -> tuple[list[list[str]], list[int]]:
    """``sweep.distinct``: *cases* (lanelet cases, each for its one of
    *picks*) but one holding the values of the *distinct* keys an earlier
    case holds -- picks that walk back to the same spawn and differ only in
    where they lead -- with the picks of those kept.  A key a case does not
    set reads as unset, the same for every case."""
    if not distinct:
        return cases, picks
    kept: list[list[str]] = []
    kept_picks: list[int] = []
    # The values of the distinct keys each kept case holds, and its pick.
    kept_by: dict[tuple[str, ...], int] = {}
    for case, pick in zip(cases, picks):
        values = {_override_key(o): o.split("=", 1)[1] for o in case}
        held = tuple(values.get(key, "") for key in distinct)
        first = kept_by.get(held)
        if first is not None:
            logger.info(
                "Lanelet %d's case holds the %s lanelet %d's does "
                "(sweep.distinct); skipping this lanelet.",
                pick,
                ", ".join(f"{k}={v}" for k, v in zip(distinct, held)),
                first,
            )
            continue
        kept_by[held] = pick
        kept.append(case)
        kept_picks.append(pick)
    return kept, kept_picks


#: A plain decimal number literal (``10``, ``-2.5``, ``1e3``), which a quoted
#: ``sweep.exclude`` value or a case's string may hold; no ``nan``, ``inf``,
#: ``_`` or surrounding spaces.
_DECIMAL_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _exclusion_value(value: Any) -> str:
    """*value* rendered for ``sweep.exclude`` to compare (#3795): as
    :func:`_override_value` renders it, but with numbers compared by value.
    A real number that holds an integer (``10.0``, ``numpy.float32(10)``)
    reads as that integer, so ``10`` and ``10.0`` match (a route match's
    ``ego.spawn_s`` is always a float), and a string holding a plain decimal
    number (a quoted ``"10.0"``) reads as that number. A bool stays
    ``true``/``false``, apart from ``1``/``0``.
    """
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_exclusion_value(v) for v in value) + "]"
    if isinstance(value, str) and _DECIMAL_NUMBER.fullmatch(value):
        is_int = not any(c in value for c in ".eE")
        value = int(value) if is_int else float(value)
    if isinstance(value, bool):
        return _override_value(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    return _override_value(value)


def _excluded_overrides(sweep: Mapping[Any, Any]) -> dict[str, frozenset[str]]:
    """``sweep.exclude``, each key's values rendered as the case's overrides
    hold them (:func:`_exclusion_value`), so a case is checked on what it runs.

    Its shape -- a mapping of lists -- is checked by :func:`check_constraint_keys`,
    which :func:`expand_sweep` runs first.
    """
    return {
        str(key): frozenset(_exclusion_value(v) for v in (values or ()))
        for key, values in (sweep.get("exclude") or {}).items()
    }


def _excluded_key(
    values: Mapping[str, Any], excluded: Mapping[str, frozenset[str]]
) -> str | None:
    """The first key of a case's *values* (each as written, before it is
    rendered) that holds a value ``sweep.exclude`` names (*excluded*, from
    :func:`_excluded_overrides`), or ``None``.

    A list value is excluded when the whole list is named, or any one of its
    elements: ``scenario.route.lanelet_ids: ${map.no_3d_model_lanelet_ids}``
    drops a route through a lanelet CARLA does not draw (#2454).
    """
    for key, value in values.items():
        names = excluded.get(key)
        if not names:
            continue
        if _exclusion_value(value) in names:
            return key
        if isinstance(value, (list, tuple)) and any(
            _exclusion_value(element) in names for element in value
        ):
            return key
    return None


#: The key a route search's ``timeout`` sets in each case
#: (:meth:`~autoware_carla_scenario.route.model.RouteSearchSpec.timeout_seconds`).
TIMEOUT_KEY = "scenario.timeout_seconds"


class PlacedRoute(NamedTuple):
    """A route match a case can be made of (:func:`placed_route_matches`).

    Attributes:
        match: The match.
        frame: The match laid on the map.
        spawn: ``(lanelet, s)`` of the ego's spawn on it.
        goal: ``(lanelet, s)`` of its goal, or ``None`` without ``ego_goal``.
        values: The case's overrides, ``{key: value}`` as written: the ego's
            spawn and goal, the ``scenario.route.*`` keys and, with the
            search's ``timeout``, ``scenario.timeout_seconds``.
    """

    match: "RouteMatch"
    frame: "RouteFrame"
    spawn: tuple[int, float]
    goal: Optional[tuple[int, float]]
    values: dict[str, Any]


def placed_route_matches(
    spec: "RouteSearchSpec",
    matches: Sequence["RouteMatch"],
    lanelet_map: Any,
    routing_graph: Any,
    *,
    exclude: Mapping[Any, Any] | None = None,
    features: Any = None,
    exclude_label: str = "sweep.exclude",
    quiet: bool = False,
) -> list[PlacedRoute]:
    """The *matches* a case is made of, in their order: each one the ego can
    be placed on that holds no value *exclude* (``sweep.exclude``) names.

    A match the ego cannot be placed on is skipped (and logged); so is one
    that holds an excluded value on one of the keys a case writes -- a spawn
    or goal lanelet, or a lanelet of ``scenario.route.lanelet_ids`` (any
    element of a list) -- #2454.

    *matches* already found: to search for the matches a case is made of,
    ``max_matches`` of them, use :func:`find_placed_route_matches`, which
    skips these before the cap rather than after it.

    *exclude_label* names where *exclude* came from in the log
    (``scenario.route_exclude`` for a run).  *quiet* logs each skip at debug
    level, without the placement error's traceback: a run that searches its
    route on every start says once how many it skipped instead.
    """
    place = _route_placer(
        spec,
        lanelet_map,
        routing_graph,
        exclude=exclude,
        features=features,
        exclude_label=exclude_label,
        quiet=quiet,
    )
    placed: list[PlacedRoute] = []
    for match in matches:
        one = place(match)
        if one is not None:
            placed.append(one)
    return placed


class PlacedSearch(NamedTuple):
    """What :func:`find_placed_route_matches` found.

    Attributes:
        placed: The matches a case is made of, ``max_matches`` at most.
        skipped: How many matches the search found and skipped on the way:
            the ego cannot be placed on them, or they hold an excluded value.
    """

    placed: list[PlacedRoute]
    skipped: int


def find_placed_route_matches(
    spec: "RouteSearchSpec",
    lanelet_map: Any,
    routing_graph: Any = None,
    *,
    features: Any = None,
    lanelet2_path: Optional[Path] = None,
    exclude: Mapping[Any, Any] | None = None,
    exclude_label: str = "sweep.exclude",
    quiet: bool = False,
) -> PlacedSearch:
    """The route matches a case is made of: up to ``spec.max_matches`` of
    those the ego can be placed on that hold no value *exclude*
    (``sweep.exclude``) names (:func:`placed_route_matches`).

    The skip runs inside the search
    (:func:`~autoware_carla_scenario.route.search.find_route_matches`'
    ``accept``), so a match the ego cannot be placed on does not count
    against ``max_matches``: the search goes on, in its order (shuffled by
    ``spec.seed``), until it has that many or the map has no more (#4227).
    Each match's index is its position among those placed.  What
    :func:`expand_route` makes its cases of, and what a run that was not
    expanded takes ``match_index`` of (#3835), so that the two count the same
    list.

    It searches with *features*, else the map's shared ones
    (:func:`~autoware_carla_scenario.route.search.search_features`, reading
    *lanelet2_path* for a sight distance), and lays every match on them.
    *exclude_label* and *quiet* are :func:`placed_route_matches`'.

    Raises:
        ValueError: As
            :func:`~autoware_carla_scenario.route.search.find_route_matches`
            does.
    """
    from ..route.search import find_route_matches, search_features  # noqa: PLC0415

    if features is None:
        features = search_features(spec, lanelet_map, routing_graph, lanelet2_path)
    if routing_graph is None:
        routing_graph = features.graph
    place = _route_placer(
        spec,
        lanelet_map,
        routing_graph,
        exclude=exclude,
        features=features,
        exclude_label=exclude_label,
        quiet=quiet,
    )
    placed: list[PlacedRoute] = []
    skipped = 0

    def accept(match: "RouteMatch") -> bool:
        nonlocal skipped
        one = place(match)
        if one is None:
            skipped += 1
            return False
        placed.append(one)
        return True

    find_route_matches(
        spec, lanelet_map, routing_graph, features=features, accept=accept
    )
    return PlacedSearch(placed, skipped)


def _route_placer(
    spec: "RouteSearchSpec",
    lanelet_map: Any,
    routing_graph: Any,
    *,
    exclude: Mapping[Any, Any] | None,
    features: Any,
    exclude_label: str,
    quiet: bool,
) -> Callable[["RouteMatch"], Optional[PlacedRoute]]:
    """What places a route match for :func:`placed_route_matches`: the match
    as a case, or ``None`` when it is skipped (and logged)."""
    from ..route.frame import (  # noqa: PLC0415
        RouteFrame,
        ego_placement,
        kerb_pass_fits,
        road_users_fit,
    )
    from ..route.model import KERB_OFFSET_KEY, SPEED_LIMIT_KEY  # noqa: PLC0415
    from ..route.positions import (  # noqa: PLC0415
        kerb_offset_m,
        route_anchor_s,
        start_speed_limit_kmh,
    )

    excluded = _excluded_overrides({"exclude": exclude})

    def place(match: "RouteMatch") -> Optional[PlacedRoute]:
        frame = RouteFrame(
            match,
            lanelet_map,
            routing_graph,
            features=features,
            kerb_pass=spec.kerb_pass,
            ego_length_m=spec.ego_length_m,
        )
        try:
            spawn, goal = ego_placement(
                frame,
                spec.ego_spawn_s,
                spec.ego_goal,
                spec.ego_goal_margin,
                d_lane=spec.ego_spawn_d_lane,
                side=spec.ego_spawn_side,
                ego_width_m=spec.ego_width_m,
                ego_length_m=spec.ego_length_m,
                ego_path_radius_m=spec.ego_path_radius_m,
            )
        except ValueError as exc:
            if quiet:
                logger.debug(
                    "Route match %s cannot place the ego (%s); skipping it.",
                    list(match.lanelet_ids),
                    exc,
                )
            else:
                logger.warning(
                    "Route match %s cannot place the ego; skipping it.",
                    list(match.lanelet_ids),
                    exc_info=True,
                )
            return None
        try:
            goal_s = frame.length if goal is None else frame.route_s_of(*goal)
            road_users_fit(
                frame,
                spec.segments,
                spec.ego_spawn_s,
                goal_s,
                spec.ego_width_m,
                spec.road_user_width_m,
            )
            if spec.kerb_pass is not None:
                kerb_pass_fits(frame, spec.kerb_pass, spec.ego_spawn_s, goal_s)
        except ValueError as exc:
            logger.log(
                logging.DEBUG if quiet else logging.INFO,
                "Route match %s has no room for its road users (%s); skipping it.",
                list(match.lanelet_ids),
                exc,
            )
            return None
        try:
            # Every anchor the scenario reads on the map resolves on this
            # match, as the run will resolve it: else no case of it runs.
            for anchor in spec.anchors:
                route_anchor_s(frame, anchor)
        except ValueError as exc:
            logger.log(
                logging.DEBUG if quiet else logging.INFO,
                "Route match %s cannot place an anchor the scenario reads (%s); "
                "skipping it.",
                list(match.lanelet_ids),
                exc,
            )
            return None
        values: dict[str, Any] = {
            "ego.spawn_lanelet_id": spawn[0],
            "ego.spawn_s": round(spawn[1], 4),
        }
        if goal is not None:
            values["ego.goal_lanelet_id"] = goal[0]
            values["ego.goal_s"] = round(goal[1], 4)
        for key, value in match.to_config().items():
            values[f"scenario.route.{key}"] = value
        if spec.kerb_offset:
            try:
                offset = kerb_offset_m(
                    frame, spec.ego_spawn_s, route_anchor_s(frame, "segment:0:end")
                )
            except ValueError as exc:
                logger.log(
                    logging.DEBUG if quiet else logging.INFO,
                    "Route match %s shows no kerb to measure (%s); skipping it.",
                    list(match.lanelet_ids),
                    exc,
                )
                return None
            if offset is None:
                logger.log(
                    logging.DEBUG if quiet else logging.INFO,
                    "Route match %s has no lane between the ego's spawn and the "
                    "end of its first segment to measure the kerb on; skipping it.",
                    list(match.lanelet_ids),
                )
                return None
            # Written with ``++``: a package exported before the key existed
            # declares no such key (as DRAWN_PARAMS_KEY).
            values[f"++{KERB_OFFSET_KEY}"] = round(offset, 4)
        if spec.speed_limit:
            # The road the ego starts on: from its spawn to the first
            # junction or the first segment's end.  A lower limit further on
            # it reaches with room to slow down.
            limit = start_speed_limit_kmh(
                frame,
                spec.ego_spawn_s,
                route_anchor_s(frame, "segment:0:end"),
                spawn[0],
            )
            if limit is None:
                # A lanelet without a limit holds any segment speed_limit
                # range, but a relation can read no unbounded value, and a
                # run falls back to the simulator's limit there: skipped, as
                # a match with no kerb to measure is.
                logger.log(
                    logging.DEBUG if quiet else logging.INFO,
                    "Route match %s has no posted speed limit between the "
                    "ego's spawn and the first junction or the end of its "
                    "first segment; skipping it.",
                    list(match.lanelet_ids),
                )
                return None
            values[f"++{SPEED_LIMIT_KEY}"] = round(limit, 4)
        timeout = spec.timeout_seconds(match)
        if timeout is not None:
            # The route's own timeout (sweep.route.timeout): its time at the
            # speeds the search gives, rounded up to a tenth of a second.
            # seconds() refuses an infinite one; its tenths must be finite
            # too, or math.ceil raises a bare OverflowError (#4608).
            tenths = timeout * 10.0
            if not math.isfinite(tenths):
                raise ValueError(
                    "sweep.route.timeout gives a match a timeout of "
                    f"{shown(timeout)} s, too long to round to a tenth of a second"
                )
            values[TIMEOUT_KEY] = math.ceil(tenths) / 10.0
        hit = _excluded_key(values, excluded)
        if hit is not None:
            logger.log(
                logging.DEBUG if quiet else logging.INFO,
                "Route match %s holds %s=%s, which %s names; skipping it.",
                list(match.lanelet_ids),
                hit,
                _override_value(values[hit]),
                exclude_label,
            )
            return None
        return PlacedRoute(match, frame, spawn, goal, values)

    return place


def expand_route(
    route: Mapping[str, Any],
    lanelet_map: Any,
    arguments: Sequence[str] = (),
    *,
    exclude: Mapping[Any, Any] | None = None,
    lanelet2_path: Optional[Path] = None,
) -> list[list[str]]:
    """The override list of every route of ``lanelet_map`` a route search matches.

    Per match, in the order :func:`~autoware_carla_scenario.route.search.find_route_matches`
    returns them: the ego's spawn (``ego.spawn_lanelet_id`` / ``ego.spawn_s``,
    ``ego_spawn_s`` along the route), its goal (``ego.goal_lanelet_id`` /
    ``ego.goal_s``, the route's end less ``ego_goal_margin``) when
    ``ego_goal`` is set, the match as the ``scenario.route.*`` keys, and how
    many cases the search expanded to (``scenario.route.case_count``).  A
    match the ego cannot be placed on is skipped (and logged), and not
    counted; so is one that holds a value *exclude* (``sweep.exclude``)
    names on one of those keys -- a spawn or goal lanelet, or a lanelet of
    ``scenario.route.lanelet_ids`` (any element of a list) -- #2454
    (:func:`placed_route_matches`).  A key of *exclude* no match sets (one
    not in :data:`_ROUTE_MATCH_KEYS`) is refused, as it would drop nothing
    (#4126).

    Raises:
        ValueError: If ``route`` is not a well-formed route search, or
            *exclude* names a key no route match sets.
    """
    from ..route.model import parse_route_search  # noqa: PLC0415

    # Before the search: no match sets such a key, on any map (#4126).
    _refuse_route_exclude_keys(exclude)
    spec = parse_route_search(route)
    found = find_placed_route_matches(
        spec, lanelet_map, exclude=exclude, lanelet2_path=lanelet2_path
    )
    if not found.placed and not found.skipped:
        logger.warning("No route of the map matches the route search.")
        return []
    cases = [
        [f"{key}={_override_value(v)}" for key, v in placed.values.items()]
        for placed in found.placed
    ]
    # Every case says how many there are on this map: what a logical
    # scenario's gate counts its case coverage against (docs/gate.md).
    count = f"scenario.route.case_count={len(cases)}"
    return [[*overrides, count, *arguments] for overrides in cases]


#: Why a sweep that expands to no case is refused -- by the lanelet sweeper,
#: a ``--multirun`` batch and ``scenario-expand`` alike (#1407).
#: Exit 0 means every case passed: a sweep that tests nothing (a misspelt
#: constraint, the wrong map) must not look like one. A config without a
#: sweep is not refused: it expands to itself, one case.
EMPTY_SWEEP_MESSAGE = (
    "the sweep expands to no case (its constraints, route or ODD sample match "
    "nothing on this map)"
)


def expand_config(
    cfg: DictConfig,
    arguments: Sequence[str] = (),
    *,
    drawn: OddDraws | None = None,
    composed: Sequence[str] = (),
) -> list[list[str]]:
    """The concrete scenarios of a composed scenario config (see module docstring).

    *drawn* is a batch's record of the cases drawn from the ODD so far
    (see :func:`expand_sweep`).  *composed* are the overrides *cfg* was
    composed with when they are not *arguments* (the caller adds them to
    each case itself): a drawn case may not set what they set either
    (:func:`expand_sweep`).

    Raises:
        ControlsError: When the config's ``controls`` are invalid, whether or
            not it has a sweep -- as ``scenario-check`` refuses them
            (:func:`scenario_controls`).
        ValueError: When the sweep itself is invalid -- not a mapping
            (:func:`sweep_section`), a ``case_index`` that is not a whole
            number >= 0 or is out of range (a concrete config has one
            case), a route search beside constraints, more than one
            constraint key, an empty constraints section, or a constraint or
            binding the parsers refuse (:func:`expand_sweep`) -- or when the
            run's ``seed``, or ``sweep.odd_sample``'s ``seed`` or ``count``,
            is not a whole number, or an override sets what a case drawn
            from the ODD sets (a negative seed, a count below 1), checked
            before any map is read -- or when the Lanelet2 map a constraint or
            route sweep needs is not named, is missing, or cannot be read,
            whether ``map.lanelet2_path``, ``map.directory`` or ``map.source``
            names it (a map that cannot be resolved or fetched;
            :func:`load_sweep_map`) -- or, first, when one of *arguments* or
            *composed* is a Hydra sweep (``seed=1,2``), which every case would
            be given (:func:`expand_sweep`).
    """
    # A Hydra sweep among the overrides, which every case would be given and
    # none composes with, a concrete config's one case too (#3740).
    _refuse_hydra_sweep_overrides([*arguments, *composed])
    # Checked before anything else, a concrete config's too: the check needs
    # only the config, no map, ODD or CARLA.
    controls = scenario_controls(cfg)
    rules = scenario_rules(cfg)
    weather = environment_rules(cfg)
    # And the run's seed, which every case runs with (a run refuses it too).
    seed = _config_seed(cfg)
    # A ``sweep`` that is not a mapping is refused, not run as concrete.
    sweep = sweep_section(OmegaConf.select(cfg, "sweep")) or {}
    # Before the sweep is judged empty: a ``constraints: []`` is the wrong
    # shape, not an empty sweep (#2134).
    lanelet_constraints = check_constraint_keys(sweep)[0]
    if not (
        sweep.get("constraints")
        or sweep.get("route")
        # {} draws, its settings at their defaults (#3827).
        or sweep.get("odd_sample") is not None
    ):
        # Already concrete: its one case.  A ``case_index`` is still checked
        # and applied, as a logical sweep's is, rather than ignored (#3438):
        # 0 keeps that case, 1 or more is past it.
        return _keep_case([list(arguments)], _case_index(sweep.get("case_index")))

    odd = OmegaConf.select(cfg, "odd")
    # Before any map is read, as the constraint keys are.
    odd_sample = sweep.get("odd_sample")
    if isinstance(odd_sample, Mapping):
        from ..odd.sampler import check_sample_settings  # noqa: PLC0415

        check_sample_settings(odd_sample)
    scenario = scenario_name(cfg)
    if not (lanelet_constraints or sweep.get("route")):
        # Drawing from the ODD or from distributions alone needs no map.
        return expand_sweep(
            sweep,
            None,
            arguments,
            odd=odd,
            controls=controls,
            drawn=drawn,
            seed=seed,
            rules=rules,
            environment_rules=weather,
            composed=composed,
            scenario=scenario,
            config_value=config_lookup(cfg),
        )

    loaded = load_sweep_map(OmegaConf.select(cfg, "map"))
    return expand_sweep(
        sweep,
        loaded.lanelet_map,
        arguments,
        odd=odd,
        controls=controls,
        drawn=drawn,
        seed=seed,
        rules=rules,
        environment_rules=weather,
        composed=composed,
        scenario=scenario,
        config_value=config_lookup(cfg),
        lanelet2_path=loaded.lanelet2_path,
    )


class SweepMap(NamedTuple):
    """A sweep's map (:func:`load_sweep_map`)."""

    lanelet_map: Any
    """The Lanelet2 map read."""
    lanelet2_path: Optional[Path]
    """The file it was read from; ``None`` for one converted from an
    OpenDRIVE file."""


def load_sweep_map(map_cfg: Any, *, prefix: str = "") -> SweepMap:
    """Resolve and load the Lanelet2 map a sweep's ``map`` config names.

    ``scenario-expand``, a ``--multirun`` batch (:func:`expand_config`) and
    the Hydra sweeper (``LaneletConstraintSweeper``) all load a sweep's map
    this way, so each refuses a map that is missing or unreadable alike: as
    an invalid sweep, an authoring error of this scenario that its caller
    reports by name, not a crash (#1444, #1447).

    Args:
        map_cfg: The config's ``map`` node (``None`` when it has none).
        prefix: Put before the message, to say who refuses the map.

    Raises:
        ValueError: Naming the map, its cause the original error, when it is
            not named, is missing or cannot be read, whether
            ``map.lanelet2_path``, ``map.directory`` or ``map.source`` names
            it -- a map that cannot be resolved or fetched (MapSourceError,
            MapResolutionError, MapCacheError), an ``OSError`` resolving it
            (the map cache's root not a directory, say), a Lanelet2 file that
            is missing (``FileNotFoundError``) or that Lanelet2 cannot read
            (any ``OSError``, or its parser's ``RuntimeError``), an
            OpenDRIVE-only map that roadgen cannot convert to a Lanelet2 map
            (naming the OpenDRIVE file, or saying roadgen is not installed,
            #3531), or a
            content pack (``map.pack``) that cannot be fetched or does not
            carry the map (MapPackError, PackAccessError: no GitHub token,
            say, #2198); naming the map's ``map_projector_info.yaml`` and
            the field, when it names an invalid ``map_origin`` (#3311); or
            naming ``map.<key>`` and the value, when a setting is refused
            (:func:`~autoware_carla_scenario.maps.config.map_setting`, a
            boolean or a list for a path, #2165).
    """
    from ..maps import (  # noqa: PLC0415 -- clones a map on demand
        MapCacheError,
        MapResolutionError,
        MapSourceError,
        resolve_map_paths,
    )
    from ..maps.pack import MapPackError  # noqa: PLC0415 -- PackAccessError's base
    from .map_loader import load_map  # noqa: PLC0415

    try:
        paths = resolve_map_paths(map_cfg)
    except MapSourceError as exc:  # only map.source is parsed as a URI (#2279)
        raise ValueError(f"{prefix}map.source: {exc}") from exc
    except (MapResolutionError, MapCacheError) as exc:
        raise ValueError(f"{prefix}{exc}") from exc  # each names the map
    except MapPackError as exc:  # a RuntimeError, PackAccessError too (#2198)
        raise ValueError(
            f"{prefix}Could not load the map{_map_label(map_cfg)}: {exc}"
        ) from exc
    except ValueError as exc:  # a map.* setting refused, naming it (#2165)
        raise ValueError(f"{prefix}{exc}") from exc
    except OSError as exc:  # the map cache's own directory, say
        raise ValueError(
            f"{prefix}Could not resolve the map{_map_label(map_cfg)}: {exc}"
        ) from exc
    try:
        return SweepMap(load_map(paths), paths.lanelet2_path)
    except FileNotFoundError as exc:  # names the file, or says none is named
        raise ValueError(f"{prefix}{exc}") from exc
    except ValueError as exc:  # a bad map_origin (#3311) or geoReference
        raise ValueError(f"{prefix}{exc}") from exc
    except (OSError, RuntimeError) as exc:  # RuntimeError: Lanelet2's parser
        if paths.lanelet2_path is None:  # converting the OpenDRIVE (#3531)
            raise ValueError(
                f"{prefix}Could not read the Lanelet2 map converted from the "
                f"OpenDRIVE {paths.xodr_path}: {exc}"
            ) from exc
        raise ValueError(
            f"{prefix}Could not read the Lanelet2 map {paths.lanelet2_path}: {exc}"
        ) from exc


def _map_label(map_cfg: Any) -> str:
    """`` map.<key>=<value>`` for the setting *map_cfg*'s map is resolved
    from -- ``map.directory`` wins over ``map.pack``, and that over
    ``map.source``, as in
    :func:`~autoware_carla_scenario.maps.resolve_map_paths` -- or its
    ``map.name``; ``""`` when none is set."""
    if not isinstance(map_cfg, DictConfig):
        return ""
    for key in ("directory", "pack", "source", "name"):
        value = OmegaConf.select(map_cfg, key)
        if value is not None and str(value).strip():
            return f" map.{key}={value}"
    return ""


def scenario_name(cfg: DictConfig) -> str:
    """The scenario's name (``scenario.name``), which the draws of its
    distributions are named by (:func:`expand_sweep`); empty when it has none."""
    name = OmegaConf.select(cfg, "scenario.name", default=None)
    return "" if name is None else str(name)


def _config_seed(cfg: DictConfig) -> int | None:
    """The run's seed, the config's top-level ``seed``; ``None`` when it has none
    (:mod:`autoware_carla_scenario.seed`).

    Raises:
        ValueError: When it is not a non-negative whole number
            (:func:`~autoware_carla_scenario.odd.sampler.seed_setting`).
    """
    from ..odd.sampler import seed_setting  # noqa: PLC0415 -- imports openodd

    return seed_setting("seed", OmegaConf.select(cfg, "seed"))


def scenario_controls(cfg: DictConfig) -> dict[str, Any]:
    """The config's ``controls``, resolved: what the scenario's parameters set.

    Raises:
        ControlsError: When they are invalid; its ``diagnostics`` give each
            problem with its config path (:func:`~..odd.controls.validate_controls`).
    """
    from ..odd.controls import ControlsError, validate_controls  # noqa: PLC0415

    node = OmegaConf.select(cfg, "controls")
    if node is None:
        return {}
    controls = OmegaConf.to_container(node, resolve=True)
    errors = [d for d in validate_controls(controls, cfg) if d.severity == "error"]
    if errors:
        raise ControlsError(errors)
    # A mapping: validate_controls refuses anything else.
    return {str(k): v for k, v in cast("dict[Any, Any]", controls).items()}


def scenario_rules(cfg: DictConfig) -> dict[str, Any] | None:
    """The config's ``scenario_rules``, resolved: the nodes the scenario adds
    to the rules (a rule document, openodd's docs/rules.md, "A scenario's
    nodes"), or ``None`` when it adds none.

    Raises:
        ValueError: When it is not a mapping.
    """
    node = OmegaConf.select(cfg, "scenario_rules")
    if node is None:
        return None
    rules = OmegaConf.to_container(node, resolve=True)
    if not isinstance(rules, dict):
        raise ValueError(f"scenario_rules must be a rule document, got {rules!r}")
    return {str(k): v for k, v in rules.items()}


def environment_rules(cfg: DictConfig) -> Any:
    """The config's ``environment.rules``, resolved: the weather rules its
    runs follow (a file, or ``{default, vehicles}``), or ``None`` for the
    default ones.  A sweep draws its cases' CARLA weather by them
    (:func:`~autoware_carla_scenario.odd.sampler.scenario_backend`), as
    each run does."""
    node = OmegaConf.select(cfg, "environment.rules")
    if isinstance(node, (DictConfig, ListConfig)):
        return OmegaConf.to_container(node, resolve=True)
    return node


__all__ = [
    "EMPTY_SWEEP_MESSAGE",
    "SWEEP_KEYS",
    "SweepMap",
    "check_constraint_keys",
    "check_sweep_keys",
    "environment_rules",
    "expand_config",
    "expand_route",
    "expand_sweep",
    "hydra_sweep_overrides",
    "PlacedRoute",
    "find_placed_route_matches",
    "placed_route_matches",
    "scenario_controls",
    "scenario_name",
    "check_sweep_shape",
    "scenario_rules",
    "sweep_section",
]
