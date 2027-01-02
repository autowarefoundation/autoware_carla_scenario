"""Validation of a :class:`ScenarioDocument` against the primitive metadata.

Validation is metadata-driven for the same reason the GUI is: every rule below
is expressed in terms of :mod:`autoware_carla_scenario.authoring.registry`
specs, so a newly registered primitive is validated without touching this file.

Like the rest of :mod:`autoware_carla_scenario.authoring`, this module imports
neither CARLA nor lanelet2 -- the editor validates on every keystroke.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
import keyword
import math
import re
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    Optional,
    get_args,
    get_origin,
)

from .models import (
    AUTO_MODEL,
    BLUEPRINT_FAMILIES,
    PEDESTRIAN_AUTO_MODELS,
    PROP_KINDS,
    COLOR_KINDS,
    SIZED_KINDS,
    SPEED_KINDS,
    SIGNAL_STATE_NAMES,
    ActionNode,
    BindingRef,
    ConditionNode,
    ConstraintNode,
    KIND_MODEL_FIELDS,
    Entity,
    KindChoice,
    LaneletSlot,
    RouteSearch,
    SELECTOR_CANDIDATE,
    ScenarioDocument,
    action_entity,
    actor_kind,
    can_be_disabled,
    color_attribute,
    condition_refs,
)
from ..route.model import (
    KERB_PASS,
    anchor_problem,
    ego_stop_depart_id,
    parse_anchor,
    parse_cross,
    parse_route_search,
    same_name,
)
from ..trajectory.vertex_text import route_tokens
from ..trajectory.authoring import (
    parse_relative_vertices,
    parse_route_vertices,
    parse_vertices,
    relative_to_form,
    relative_vertex_problems,
    vertex_problems,
)
from ..action_state import ActionState
from ..metrics import ROUTE_METRICS, TIMED_ROUTE_METRICS
from ..hils.values import ecu_fields, ecu_value
from ..constants import FIXED_DELTA_SECONDS, MIN_BACKGROUND_SPEED_KMH
from ..pedestrian.posture import STANDING, posture_names
from ..scaffold.names import SCENARIO_NAME_PATTERN
from .field_bounds import bounds_text, within_bounds
from .field_bounds import traffic_mean_bounds as _traffic_mean_bounds
from .hydra_config import MAP_EXCLUSION_REF, swept_slot, unused_map_paths
from .package_names import framework_name_problem, scenario_id_problem
from .road_user_bounds import BOUND_PARAMETERS
from .route_progress_checks import route_bound, route_progress_warning
from ._builders_generated import (
    FAILURE_ONLY_CONDITIONS,
    ONCE_ACTIONS,
    OVERRIDING_ACTIONS,
    POST_RUN_CONDITIONS,
)
from .span_checks import check_spans, check_vertex_times
from .trigger_order import step_order_warnings, trigger_cycle_findings
from .parameters import (
    EXPRESSION_CONSTANTS,
    EXPRESSION_FUNCTIONS,
    PARAMETER_NAME_PATTERN,
    ExpressionError,
    choice_index,
    document_expression_sites,
    expression_texts,
    has_expression,
    kind_choice_indices,
    mask_placeholders,
    parameter_values,
    parse_expression,
    resolve_document,
    substitute,
)
from .signal_checks import (
    SignalController,
    SignalGroup,
    SignalPhase,
    SignalState,
    check_signal_table,
)
from .registry import (
    EQUAL_TO_DEFAULT_TOLERANCE,
    INT_KINDS,
    INT_LIST_KINDS,
    ActionSpec,
    ConditionSpec,
    ConstraintSpec,
    FieldSpec,
    field_holders,
    get_action_spec,
    get_binding_spec,
    get_condition_spec,
    get_constraint_spec,
    read_bool,
    searchable_lanelet_fields,
)

if TYPE_CHECKING:
    from pydantic import ValidationError

__all__ = [
    "Issue",
    "Severity",
    "ValidationReport",
    "signal_controller_nodes",
    "validate_document",
]

Severity = Literal["error", "warning"]

#: The rule an action or condition node id follows (#1889): the one entity ids
#: and the document id follow (``models._ID_PATTERN``), since a node id is a
#: Hydra key (``scenario.param_overrides.<node id>.<field>``) as they are.
_NODE_ID_PATTERN = re.compile(SCENARIO_NAME_PATTERN)

#: Appended to a :func:`scenario_id_problem` reported as a validation warning.
EXPORT_REFUSAL_NOTE = (
    "The scenario still runs, but Export Wheelhouse refuses it until the id "
    "is changed."
)


@dataclass(frozen=True)
class Issue:
    """One validation finding.

    Attributes:
        severity: ``error`` blocks compilation and export; ``warning`` does not.
        path: Dotted location inside the document (e.g. ``actions[0].trigger``).
        message: What is wrong, phrased for the person editing the scenario.
        object_id: Id of the offending object, so the canvas can highlight it.
    """

    severity: Severity
    path: str
    message: str
    object_id: Optional[str] = None


@dataclass(frozen=True)
class ValidationReport:
    """The result of validating one document."""

    issues: tuple[Issue, ...] = ()

    @property
    def errors(self) -> tuple[Issue, ...]:
        """Only the blocking issues."""
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[Issue, ...]:
        """Only the non-blocking issues."""
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def ok(self) -> bool:
        """Whether the document can be compiled and exported."""
        return not self.errors

    def summary(self) -> str:
        """Return a one-line human summary."""
        if self.ok and not self.warnings:
            return "Valid."
        parts = []
        if self.errors:
            parts.append(f"{len(self.errors)} error(s)")
        if self.warnings:
            parts.append(f"{len(self.warnings)} warning(s)")
        return ", ".join(parts)


class _Collector:
    """Accumulates issues while walking a document."""

    def __init__(self) -> None:
        self.issues: list[Issue] = []

    def error(self, path: str, message: str, object_id: str | None = None) -> None:
        self.issues.append(Issue("error", path, message, object_id))

    def warn(self, path: str, message: str, object_id: str | None = None) -> None:
        self.issues.append(Issue("warning", path, message, object_id))


# ---------------------------------------------------------------------------
# Field checking
# ---------------------------------------------------------------------------


def _is_blank(value: Any) -> bool:
    """Return ``True`` for values a form submits when nothing was entered."""
    return value is None or (isinstance(value, str) and not value.strip())


def _with_default(spec: FieldSpec, value: Any) -> Any:
    """*value*, or *spec*'s default for a blank one, as the compiler's
    ``_coerce_one`` reads it: an absent, empty or ``None`` field stands for
    its default unless that is empty too (#2281)."""
    if _is_blank(value) and spec.default is not None and spec.default != "":
        return spec.default
    return value


def _node_fields(
    node: "ActionNode | ConditionNode | ConstraintNode",
) -> "tuple[FieldSpec, ...]":
    """The field specs of *node*'s type; none for an unknown type."""
    spec: "ActionSpec | ConditionSpec | ConstraintSpec | None"
    if isinstance(node, ActionNode):
        spec = get_action_spec(node.type)
    elif isinstance(node, ConditionNode):
        spec = get_condition_spec(node.type)
    else:
        spec = get_constraint_spec(node.type)
    return spec.fields if spec is not None else ()


def _value(node: "ActionNode | ConditionNode | ConstraintNode", key: str) -> Any:
    """What *node*'s field *key* compiles to before it is typed: its value,
    or its spec default when blank (:func:`_with_default`).

    The checks that read one field against another read through this, so
    they judge what the compiler builds -- an explicit ``null`` the default
    it stands for, not a fallback of their own (#2281).
    """
    value = node.params.get(key)
    for spec in _node_fields(node):
        if spec.name == key:
            return _with_default(spec, value)
    return value


def _node_number(
    node: "ActionNode | ConditionNode | ConstraintNode", key: str
) -> Optional[float]:
    """The finite number *node*'s field *key* compiles to (:func:`_value`);
    ``None`` when it is blank with no default, or not a number (the field
    check's to report)."""
    value = _value(node, key)
    if _is_blank(value) or not _coercible_float(value):
        return None
    return float(str(value).strip())


@dataclass(frozen=True)
class _Refs:
    """Ids a node is allowed to point at.

    Both sets are complete before any node is checked, so a trigger may name an
    action declared later in the document -- an ego reaction to an NPC's
    manoeuvre is written exactly that way.
    """

    entities: set[str]
    actions: set[str]
    #: Entity id -> its kind, so an action can be held to the kinds its spec
    #: names.  Kept beside the id set rather than replacing it: every existing
    #: check asks only whether an id exists, and a dict would have made each
    #: of them read as though it cared which kind it was.
    entity_kinds: dict[str, str] = field(default_factory=dict)
    #: The ids of the entities whose kind the document as written chooses for
    #: each case (:class:`KindChoice`): an action of one that a case leaves
    #: out is not held to its kind in that case.
    chosen_kinds: frozenset[str] = frozenset()
    #: The ids of the document's entity selectors (:class:`EntitySelector`),
    #: which an entity field may name as it may an entity.
    selectors: set[str] = field(default_factory=set)
    #: Inside a selector's ``where`` tree: an entity field may hold
    #: ``$candidate`` (:data:`SELECTOR_CANDIDATE`).
    candidate: bool = False


#: Spawn constraints and offset bindings describe lanelets, never entities or
#: actions, so nothing in them may point at either.
_NO_REFS = _Refs(entities=set(), actions=set(), entity_kinds={})


def _check_field(
    out: _Collector,
    path: str,
    spec: FieldSpec,
    params: dict[str, Any],
    refs: _Refs,
    object_id: str | None,
) -> None:
    """Validate one parameter against its :class:`FieldSpec`.

    An absent, empty or ``None`` value is checked as its default, which is
    what the compiler builds from it (#2281): a required field with a
    default is not missing when left blank.
    """
    value = _with_default(spec, params.get(spec.name))

    # A record list with no records is blank too: an empty list is what an
    # unset one holds, so a required one needs a record.
    if _is_blank(value) or (
        spec.kind in ("record_list", "entity_list") and value in ([], ())
    ):
        if spec.required:
            out.error(f"{path}.{spec.name}", f"{spec.label} is required.", object_id)
        return

    if spec.kind in INT_KINDS:
        if not _coercible_int(value):
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be a whole number.",
                object_id,
            )
        else:
            # Compared as an int: a whole number too large for a float is
            # still one, and float() of it would raise.
            _check_bounds(out, path, spec, int(str(value).strip()), object_id)
    elif spec.kind == "number":
        if not _coercible_float(value):
            out.error(
                f"{path}.{spec.name}", f"{spec.label} must be a number.", object_id
            )
        else:
            _check_bounds(out, path, spec, float(str(value).strip()), object_id)
    elif spec.kind == "bool":
        # The compiler reads it with the same read_bool, so a spelling it
        # would not take as true or false is refused here, not compiled to
        # a quiet False (#1459).
        if read_bool(value) is None:
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be true or false, got {value!r}.",
                object_id,
            )
    elif spec.kind == "select":
        # An option's aliases are read as it (``offside`` for a placement's
        # ``opposite``), and not listed: the refusal names the canonical words.
        allowed = {o.value for o in spec.options}
        if str(value) not in allowed | {a for o in spec.options for a in o.aliases}:
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be one of {sorted(allowed)}, got {value!r}.",
                object_id,
            )
    elif spec.kind == "entity":
        if str(value) == SELECTOR_CANDIDATE and not refs.candidate:
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label}: {SELECTOR_CANDIDATE} stands for a selector's "
                "candidate, only in a selector's where.",
                object_id,
            )
        elif (
            str(value) not in refs.entities
            and str(value) not in refs.selectors
            and not (refs.candidate and str(value) == SELECTOR_CANDIDATE)
        ):
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} references unknown entity {value!r}.",
                object_id,
            )
    elif spec.kind == "entity_list":
        # Entities by their ids; a selector picks one entity a tick and is
        # not one of a set of them.
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(item, str) for item in value
        ):
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be a list of entity ids.",
                object_id,
            )
        else:
            for item in value:
                if item not in refs.entities:
                    out.error(
                        f"{path}.{spec.name}",
                        f"{spec.label} references unknown entity {item!r}.",
                        object_id,
                    )
    elif spec.kind == "action":
        if str(value) not in refs.actions:
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} references unknown action {value!r}.",
                object_id,
            )
    elif spec.kind in INT_LIST_KINDS:
        if not _is_int_list(value):
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be a list of whole numbers.",
                object_id,
            )
        elif spec.kind == "lanelet_list":
            # A lanelet id is positive, as a single lanelet field's is: an id
            # of 0 or below names no lanelet, so the build fails on it or a
            # filter silently matches nothing (#2630).  Said as the area card's
            # check says it (MapArea.validate).
            for item in value:
                lanelet_id = int(str(item).strip())
                if lanelet_id <= 0:
                    out.error(
                        f"{path}.{spec.name}",
                        f"{spec.label}: lanelet ids are positive, not {lanelet_id}.",
                        object_id,
                    )
                    break
        elif (spec.exclusive_minimum, spec.minimum, spec.maximum) != (None,) * 3:
            # Each item held to the field's bounds: a list of Lanelet2
            # regulatory element ids is positive, as a single id is, and one of
            # 0 or below names no signal (#2805).
            for item in value:
                number = int(str(item).strip())
                if not within_bounds(
                    number, spec.exclusive_minimum, spec.minimum, spec.maximum
                ):
                    text = bounds_text(
                        True, spec.exclusive_minimum, spec.minimum, spec.maximum
                    )
                    out.error(
                        f"{path}.{spec.name}",
                        f"{spec.label}: every item {text}, not {number}.",
                        object_id,
                    )
                    break
    elif spec.kind == "text":
        # The compiler leaves text as the document wrote it and the builders
        # read it through str(): a number reads as the text it was written
        # as, but a list, a mapping or a YAML bool (``True`` for ``true``)
        # does not, and a helper that parses the text would raise on one at
        # setup (#2630).
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be text, got {value!r}.",
                object_id,
            )
    elif spec.kind == "trajectory":
        try:
            parse_vertices(value)
        except ValueError as exc:
            out.error(f"{path}.{spec.name}", f"{spec.label}: {exc}.", object_id)
    elif spec.kind == "relative_lane_trajectory":
        try:
            parse_relative_vertices(value)
        except ValueError as exc:
            out.error(f"{path}.{spec.name}", f"{spec.label}: {exc}.", object_id)
    elif spec.kind == "route_trajectory":
        try:
            parse_route_vertices(value)
        except ValueError as exc:
            out.error(f"{path}.{spec.name}", f"{spec.label}: {exc}.", object_id)
    elif spec.kind == "record_list":
        _check_records(out, f"{path}.{spec.name}", spec, value, refs, object_id)
    elif spec.kind == "record":
        _check_record(out, f"{path}.{spec.name}", spec, value, refs, object_id)
    elif spec.kind == "int_list_or_ref":
        if value != MAP_EXCLUSION_REF and not _is_int_list(value):
            out.error(
                f"{path}.{spec.name}",
                f"{spec.label} must be a list of whole numbers or {MAP_EXCLUSION_REF}.",
                object_id,
            )


#: The Turn at Junction card's fields only a U-turn reads
#: (``direction: u_turn``): a left, right or straight turn ignores them.
_U_TURN_ONLY_FIELDS = frozenset({"speed_ms", "radius_m", "distance_after_m"})


def _check_bounds(
    out: _Collector,
    path: str,
    spec: FieldSpec,
    number: float,
    object_id: str | None,
) -> None:
    """Refuse a number outside the bounds its :class:`FieldSpec` declares.

    The bounds are the runtime constructor's, so a value it would raise for
    at scenario setup is a document error here instead (#1111).  The message
    says it as the constructor does: "must be positive" for a bound above 0,
    "must not be negative" for one at 0.
    """
    if within_bounds(number, spec.exclusive_minimum, spec.minimum, spec.maximum):
        return
    text = bounds_text(
        spec.kind == "int", spec.exclusive_minimum, spec.minimum, spec.maximum
    )
    out.error(f"{path}.{spec.name}", f"{spec.label} {text}.", object_id)


def _check_records(
    out: _Collector,
    path: str,
    spec: FieldSpec,
    value: Any,
    refs: _Refs,
    object_id: str | None,
) -> None:
    """Validate a ``record_list``: a list of mappings, each checked against
    the field's :attr:`~FieldSpec.item_fields` as a node's params are."""
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(row, dict) for row in value
    ):
        out.error(path, f"{spec.label} must be a list of records.", object_id)
        return
    for index, row in enumerate(value):
        row_path = f"{path}[{index}]"
        for item in spec.item_fields:
            _check_field(out, row_path, item, row, refs, object_id)
        _check_unknown_params(out, row_path, spec.item_fields, row, object_id)


def _check_record(
    out: _Collector,
    path: str,
    spec: FieldSpec,
    value: Any,
    refs: _Refs,
    object_id: str | None,
) -> None:
    """Validate a ``record``: one mapping, checked against the field's
    :attr:`~FieldSpec.item_fields` as a node's params are."""
    if not isinstance(value, dict):
        out.error(path, f"{spec.label} must be a record (a mapping).", object_id)
        return
    for item in spec.item_fields:
        _check_field(out, path, item, value, refs, object_id)
    _check_unknown_params(out, path, spec.item_fields, value, object_id)


def _coercible_int(value: Any) -> bool:
    try:
        int(str(value).strip())
    except (TypeError, ValueError):
        return False
    return True


def _coercible_float(value: Any) -> bool:
    """Whether *value* reads as a finite float.

    ``nan`` and ``inf`` parse, but no parameter means them: a speed, distance,
    duration or probability that is not finite fails every comparison the
    checks below make, and the run then never reaches what it waits for.
    """
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def _is_int_list(value: Any) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    return all(_coercible_int(v) for v in value)


def _check_unknown_params(
    out: _Collector,
    path: str,
    fields: "tuple[FieldSpec, ...]",
    params: dict[str, Any],
    object_id: str | None,
) -> None:
    """Warn about parameters no field spec claims (usually a stale rename)."""
    known = {f.name for f in fields}
    for key in params:
        if key not in known:
            out.warn(
                f"{path}.{key}",
                f"Parameter {key!r} is not used by this type and will be dropped.",
                object_id,
            )


def _check_searches(
    out: _Collector,
    path: str,
    spec: "ActionSpec | ConditionSpec",
    node: "ActionNode | ConditionNode",
) -> None:
    """Report a ``searches`` entry for a field the sweep cannot search (#2771).

    Only the fields :func:`searchable_lanelet_fields` names become lanelet
    slots, so an entry on any other key -- a misspelt ``lanelet`` for
    ``lanelet_id``, a field that is no lanelet -- is read by nothing.  An
    error when it searches or derives: the document asks for a sweep the run
    never makes, and runs with the pinned value instead, as the builder drops
    an ``overrides`` or ``once`` it cannot honour.  A warning when it pins,
    as for an unknown parameter: it changes nothing either way.
    """
    searchable = [f.name for f in searchable_lanelet_fields(spec)]
    labels = {f.name: f.label for f in spec.fields}
    for key, choice in node.searches.items():
        if key in searchable:
            continue
        if key in labels:
            what = (
                f"{labels[key]} ({key}) is not a lanelet the sweep can search "
                f"for on {spec.title}"
            )
        else:
            what = f"{spec.title} has no lanelet parameter {key!r}"
        fields = ", ".join(searchable) if searchable else "none"
        where = f"{path}.searches.{key}"
        if choice.searching or choice.deriving:
            kind = "search" if choice.searching else "derived lanelet"
            out.error(
                where,
                f"{what}, so this {kind} is ignored and the run keeps the "
                f"pinned value. Searchable lanelet parameters: {fields}.",
                node.id,
            )
        else:
            out.warn(
                where,
                f"{what}; this entry is not used. Searchable lanelet "
                f"parameters: {fields}.",
                node.id,
            )


def _check_choices(
    out: _Collector,
    path: str,
    spec: "ActionSpec | ConditionSpec",
    params: dict[str, Any],
    object_id: str | None,
) -> None:
    """Require the field a select hands to the constructor.

    An :class:`~autoware_carla_scenario.authoring.registry.ArgumentChoice`
    says which field feeds a constructor argument for each option of a
    select.  That field is optional on the card -- the other options do not
    read it -- but once its option is the one picked, it is the argument: a
    Set Traffic Signal card that targets "Selected Lanelet2 IDs" with none
    listed would set no light and only say so in the run's log.
    """
    fields = {f.name: f for f in spec.fields}
    for choice in spec.choices:
        selector_spec = fields.get(choice.discriminator)
        picked = params.get(choice.discriminator)
        if selector_spec is not None:
            picked = _with_default(selector_spec, picked)
        for case in choice.cases:
            if not case.field or case.when != picked:
                continue
            value = params.get(case.field)
            if not (_is_blank(value) or value == [] or value == ()):
                continue
            selector = fields.get(choice.discriminator)
            target = fields.get(case.field)
            option = case.when
            if selector is not None:
                option = next(
                    (o.label for o in selector.options if o.value == case.when),
                    case.when,
                )
            out.error(
                f"{path}.{case.field}",
                f"{spec.title} with "
                f"{selector.label if selector is not None else choice.discriminator}"
                f" {option!r} needs "
                f"{target.label if target is not None else case.field} "
                f"({case.field}): leave it empty only with another "
                f"{choice.discriminator}.",
                object_id,
            )


# ---------------------------------------------------------------------------
# Node checking
# ---------------------------------------------------------------------------


def _check_condition(
    out: _Collector,
    path: str,
    node: ConditionNode,
    refs: _Refs,
    owner: str | None = None,
    *,
    departure: bool = False,
    verdict: str | None = None,
) -> None:
    """Validate one condition subtree.

    *owner* is the id of the action this subtree triggers, when it is a trigger
    at all.  An action whose trigger waits on its own completion can never fire,
    so that is an error rather than a scenario that quietly does nothing.

    *departure* says the subtree is a vertex's whole waypoint condition, the
    one place a ``trajectory_time`` means the trajectory's clock: anywhere
    else -- inside a composition, a trigger, an assertion -- it would quietly
    read the scenario clock instead, so it is refused there.

    *verdict* is ``"pass"``, ``"fail"`` or ``"invalid"`` when the subtree is a
    whole pass, fail or invalid condition.  A whole fail condition is the one place a condition
    judged once the run is over (a Metric) means something: a trigger, a
    waypoint condition or a composition reads its conditions every tick,
    where such a one reads nothing, and ``register_pass_condition`` refuses
    one as well -- the runtime refuses all of these
    (:func:`~..conditions.base.refuse_post_run`, ``TrajectoryVertex``), but
    only once the scenario is built (#2316).
    """
    spec: ConditionSpec | None = get_condition_spec(node.type)
    if spec is None:
        out.error(path, f"Unknown condition type {node.type!r}.", node.id)
        return
    if node.type == "trajectory_time" and not departure:
        out.error(
            path,
            "Trajectory time is a vertex's departure time: it only goes on a "
            "Set Goal card's waypoint condition, as the whole of it.",
            node.id,
        )
    if node.type in POST_RUN_CONDITIONS and verdict != "fail":
        if verdict == "pass":
            message = (
                f"{spec.title} is judged once the run is over: it can fail a "
                "run, never pass one. Use it as a fail condition."
            )
        elif verdict == "invalid":
            message = (
                f"{spec.title} is judged once the run is over, and an invalid "
                "condition stops the run on the tick it holds: it can fail a "
                "run, never make it invalid. Use it as a fail condition."
            )
        else:
            message = (
                f"{spec.title} is judged once the run is over, not every tick: "
                "it reads nothing while the run goes on, so it is no trigger, "
                "waypoint condition or child of a composition (all, any, not, "
                "sticky, persistent), which are read every tick. Use it on its "
                "own as a fail condition."
            )
        out.error(path, message, node.id)

    for field_spec in spec.fields:
        _check_field(out, path, field_spec, node.params, refs, node.id)
    _check_unknown_params(out, path, spec.fields, node.params, node.id)
    _check_searches(out, path, spec, node)
    _check_choices(out, path, spec, node.params, node.id)

    if owner is not None and owner in condition_refs(node, "action"):
        out.error(
            f"{path}.action",
            f"{spec.title} waits on the action it triggers, which can never fire.",
            node.id,
        )

    count = len(node.children)
    if count < spec.min_children:
        out.error(
            path,
            f"{spec.title} needs at least {spec.min_children} child condition(s), "
            f"has {count}.",
            node.id,
        )
    if spec.max_children is not None and count > spec.max_children:
        out.error(
            path,
            f"{spec.title} accepts at most {spec.max_children} child condition(s), "
            f"has {count}.",
            node.id,
        )

    _check_collision_names_one_target(out, path, node)
    _check_route_arrival_partner(out, path, node)
    _check_persistent_child(out, path, node)
    _check_persistent_nots(out, path, node)
    _check_filter_ranges(out, path, node)
    _check_map_area(out, path, node)
    _check_condition_frame(out, path, node)
    _check_equal_tolerance(out, path, spec, node)
    if node.type == "ecu_value":
        _check_ecu_value(out, path, node)

    for index, child in enumerate(node.children):
        _check_condition(out, f"{path}.children[{index}]", child, refs, owner)


def _check_collision_names_one_target(
    out: _Collector, path: str, node: ConditionNode
) -> None:
    """Reject a collision condition that names an entity *and* a type.

    The runtime refuses the pair too, but it refuses at construction -- which
    happens inside ``DeclarativeScenario.setup``, against a live CARLA world.
    Everything before that point succeeds: the document saves, compiles and
    exports, and the exported package's own tests pass.  The scenario then
    fails on the simulator for a mistake that was visible while it was being
    written.
    """
    if node.type != "collision":
        return
    named_entity = not _is_blank(node.params.get("target"))
    named_type = str(_value(node, "target_type") or "ANY") != "ANY"
    if named_entity and named_type:
        out.error(
            f"{path}.target",
            "A collision condition names an entity or a class of object, not "
            "both: they are two ways of saying what was hit, so one of them "
            "would have to be ignored.",
            node.id,
        )


def _check_route_arrival_partner(
    out: _Collector, path: str, node: ConditionNode
) -> None:
    """Reject a ``route_arrival_time`` partner combination its constructor
    refuses (#4217): a partner without a speed, a speed without a partner,
    a partner with an anchor, or an acceleration without a top speed or a
    top speed without an acceleration.

    The constructor raises on each at ``DeclarativeScenario`` setup, after the
    world and every entity are up.  A field is given as the compiler builds
    it: a blank one is ``None`` (:func:`_with_default`, none of them has a
    default), and the constructor reads a blank partner or anchor as none
    too.  A speed that is given but not positive and finite is the field
    check's (the field's ``exclusive_minimum``), and an unknown partner too.
    """
    if node.type != "route_arrival_time":
        return
    partner = not _is_blank(_value(node, "partner"))
    speed = not _is_blank(_value(node, "partner_speed_ms"))
    anchor = not _is_blank(_value(node, "anchor"))
    if partner and not speed:
        out.error(
            f"{path}.partner_speed_ms",
            "Route arrival time against a partner needs the partner's speed "
            "(partner_speed_ms): the time compared takes off the partner's "
            "distance from the route over it.",
            node.id,
        )
    if speed and not partner:
        out.error(
            f"{path}.partner_speed_ms",
            "Route arrival time: a partner speed needs a partner. Name the "
            "crossing road user, or drop the speed.",
            node.id,
        )
    if partner and anchor:
        out.error(
            f"{path}.anchor",
            "Route arrival time: a partner gives the point (where it is abreast "
            "of on the route), so there is no anchor with it. Drop the anchor, "
            "or the partner.",
            node.id,
        )
    acceleration = not _is_blank(_value(node, "acceleration_mps2"))
    top = not _is_blank(_value(node, "max_speed_ms"))
    if acceleration != top:
        given, missing = (
            ("acceleration_mps2", "max_speed_ms")
            if acceleration
            else ("max_speed_ms", "acceleration_mps2")
        )
        out.error(
            f"{path}.{missing}",
            f"Route arrival time: {given} needs {missing} too -- the earliest "
            "arrival speeds up at the acceleration to the top speed. Give "
            "both, or neither.",
            node.id,
        )


def _check_persistent_child(out: _Collector, path: str, node: ConditionNode) -> None:
    """Warn about a persistent block around a condition that only ever reports
    a failure (#1374).

    A persistent block counts only the ticks its child passes, and a
    collision, off-road, existence or timeout condition never passes: it
    fails or says nothing.  The block then never fires, and a fail condition
    built that way never fails the run.  A warning, not an error: such a
    document built and ran before this check, and still does.
    """
    if node.type != "persistent":
        return
    for child in node.children:
        if child.type not in FAILURE_ONLY_CONDITIONS:
            continue
        spec = get_condition_spec(child.type)
        title = spec.title if spec is not None else child.type
        out.warn(
            path,
            f"Persistent never fires around {title}: that condition only ever "
            "reports a failure, and Persistent counts only the ticks its child "
            "passes. A Collision or Timeout keeps its failure once it has "
            "fired, so there is nothing to wait out: use it on its own (under "
            "a NOT it would only fail the run later). Off the road and Exists "
            "re-check every tick: under a NOT, which turns their failure into "
            "a pass, Persistent fires once the failure has held for its "
            "duration. To say a state has not held for a while, put the "
            "condition for that state under a NOT with *Holds while the child "
            "does not* (holds_when_pending), as the cut-in example does.",
            node.id,
        )


#: Where a condition tree is read for whether it has fired at all -- any
#: result, a pass or a failure -- rather than for a pass, keyed by what the
#: warning calls it.
_FIRING_ROOTS = {
    "trigger": "an action's trigger, which fires on any result",
    "pass": "a pass condition, which is met by any result",
    "fail": "a fail condition, which fails the run on any result",
    "invalid": "an invalid condition, which makes the run invalid on any result",
    "waypoint": "a waypoint condition, which opens on any result",
}

_HOLDS_WHEN_PENDING_REMEDY = (
    "For a logical NOT -- one that holds while the child has not fired -- "
    "tick *Holds while the child does not* (holds_when_pending)."
)


def _holds_when_pending(node: ConditionNode) -> bool:
    return read_bool(_value(node, "holds_when_pending")) is not False


def _never_passes(node: ConditionNode) -> bool:
    """Whether *node* only ever fails or says nothing: a condition of
    :data:`FAILURE_ONLY_CONDITIONS`, an ALL with such a child (it passes only
    when every child does), an ANY or a Sticky whose children all are (both
    hand on what they get), a default NOT around a child that never fails, or
    a Persistent around one that never passes."""
    if node.type in FAILURE_ONLY_CONDITIONS:
        return True
    if not node.children:
        return False
    if node.type == "all":
        return any(_never_passes(child) for child in node.children)
    if node.type in ("any", "sticky", "persistent"):
        return all(_never_passes(child) for child in node.children)
    if node.type == "not":
        return not _holds_when_pending(node) and _never_fails(node.children[0])
    return False


def _never_fails(node: ConditionNode) -> bool:
    """Whether *node* only ever passes or says nothing: every condition but
    those of :data:`FAILURE_ONLY_CONDITIONS` (the runtime's conditions report
    only a pass), a Persistent, a NOT that holds while its child does not, a
    default NOT around a child that never passes, and an ALL, ANY or Sticky
    whose children all never fail."""
    if node.type in FAILURE_ONLY_CONDITIONS:
        return False
    if node.type == "persistent":
        return True
    if node.type == "not":
        if _holds_when_pending(node):
            return True
        return not node.children or _never_passes(node.children[0])
    if node.type in ("all", "any", "sticky"):
        return all(_never_fails(child) for child in node.children)
    return True


def _flips_a_pass(node: ConditionNode) -> bool:
    """Whether *node* is a NOT with its default setting around a child that
    can pass: one that turns that pass into a failure and says nothing
    otherwise (#2430)."""
    if node.type != "not" or not node.children or _holds_when_pending(node):
        return False
    return not _never_passes(node.children[0])


def _child_title(node: ConditionNode) -> str:
    spec = get_condition_spec(node.children[0].type)
    return spec.title if spec is not None else node.children[0].type


def _check_firing_nots(
    out: _Collector, path: str, node: ConditionNode, root: str
) -> None:
    """Warn about a NOT that, where it stands, fires when its child does
    (#2430).

    By default a NOT flips the verdict of a child that has fired and says
    nothing while the child says nothing.  A trigger, a pass condition, a
    fail condition and a waypoint condition count any result, so
    ``NOT(distance < 10 m)`` there fires once the ego *is* within 10 m.  ANY
    and ALL pass that on (they fire on their children's firing), and so does
    Sticky, which latches only a pass and hands a failure on as it gets it.
    Persistent counts only passes: what stands under it is
    :func:`_check_persistent_nots`'.  A child that only ever reports a
    failure (:func:`_never_passes`) is what such a NOT is for: it
    turns that failure into a pass.  A warning, not an error: the semantics
    stay, and documents built this way still run.
    """
    if node.type == "persistent":
        return
    if node.type != "not":
        for index, child in enumerate(node.children):
            _check_firing_nots(out, f"{path}.children[{index}]", child, root)
        return
    if not _flips_a_pass(node):
        return
    title = _child_title(node)
    out.warn(
        path,
        f"This NOT fires when {title} does, not when it does not: by default a "
        "NOT only flips the verdict of a child that has fired and says nothing "
        f"while the child says nothing, and it stands in {_FIRING_ROOTS[root]}. "
        + _HOLDS_WHEN_PENDING_REMEDY,
        node.id,
    )


def _check_persistent_nots(out: _Collector, path: str, node: ConditionNode) -> None:
    """Warn about a NOT under a Persistent that never passes (#2430).

    A NOT with its default setting turns its child's pass into a failure and
    says nothing otherwise, and a child that can pass -- most conditions --
    often never fails (:func:`_never_fails`).  The NOT then never passes, and a Persistent counts only the
    ticks its child passes: it adds nothing to it, and a Persistent around it
    alone never fires.  Looked for through ALL, ANY and Sticky, which do not
    turn a failure into a pass; a nested Persistent has its own check.  A
    warning, not an error, as :func:`_check_persistent_child`.
    """
    if node.type != "persistent":
        return

    def walk(where: str, child: ConditionNode) -> None:
        if child.type in ("all", "any", "sticky"):
            for index, grandchild in enumerate(child.children):
                walk(f"{where}.children[{index}]", grandchild)
            return
        if not _flips_a_pass(child) or not _never_fails(child.children[0]):
            return
        title = _child_title(child)
        out.warn(
            where,
            f"This NOT never passes around {title}: by default a NOT turns its "
            "child's pass into a failure and says nothing while the child says "
            f"nothing, and {title} never fails. It stands under a Persistent, "
            "which counts only the ticks its child passes, so it never helps "
            "that fire. " + _HOLDS_WHEN_PENDING_REMEDY,
            child.id,
        )

    for index, child in enumerate(node.children):
        walk(f"{path}.children[{index}]", child)


#: An entity filter's bounds, in pairs: the runtime's EntityFilter refuses a
#: lower bound above its upper one.
_FILTER_RANGES = ("distance", "ahead", "left")

#: The Position conditions' stretch, in pairs (``s_min``/``s_max``,
#: ``t_min``/``t_max``): each bound is a one-sided rule (``s >= s_min AND
#: s <= s_max``), so an inverted pair can never hold (#4067).  Equal bounds
#: can.
_POSITION_RANGES = ("s", "t")
_POSITION_CONDITIONS = frozenset({"entity_lane_position", "entity_road_position"})


def _check_map_area(out: _Collector, path: str, node: ConditionNode) -> None:
    """An area card names an area some map could hold, as
    :func:`~..conditions.map_area_from_fields` asks (#1111): its rules, read
    from the one place they are written (:meth:`~..conditions.MapArea.validate`).
    Whether the map holds it -- a picked lanelet of another ground, a ground
    the map has none of -- is the map's to say: the places panel outlines
    the area, and the run says so once and does not hold.

    The fields are read as the compiler reads them (its ``coerce_params``,
    #2579): a blank one stands for its spec default, so a blank
    ``relief_m`` is the 1 cm the run uses, not a ``float('')``.  A field that
    failed its own check has been reported already, so the area is not
    judged again from it.
    """
    if node.type != "area_distance":
        return
    spec = get_condition_spec(node.type)
    if spec is None:
        return
    from ..conditions.map_area import map_area_from_fields  # noqa: PLC0415
    from .compiler import coerce_params  # noqa: PLC0415 -- compiler imports this

    names = ("ground", "lanelet_ids", "attributes", "relief_m")
    failed = {f"{path}.{name}" for name in names}
    if any(i.severity == "error" and i.path in failed for i in out.issues):
        return
    fields = tuple(f for f in spec.fields if f.name in names)
    try:
        params = coerce_params(fields, node.params)
    except (TypeError, ValueError):
        return
    lanelet_ids = params.get("lanelet_ids")
    if isinstance(lanelet_ids, str):
        # A ``${...}`` reference, which Hydra resolves: no ids to judge here.
        return
    try:
        map_area_from_fields(
            str(params.get("ground")),
            lanelet_ids or None,
            str(params.get("attributes") or ""),
            params.get("relief_m"),
        )
    except (TypeError, ValueError) as exc:
        out.error(path, f"Area: {exc}.", node.id)


def _check_filter_ranges(out: _Collector, path: str, node: ConditionNode) -> None:
    """An entity filter's lower bound is not above its upper one, as
    :class:`~..conditions.EntityFilter` asks (#1111), and neither is a
    Position condition's ``s_min``/``t_min`` above its ``s_max``/``t_max``,
    which no position satisfies (#4067)."""
    for what in _FILTER_RANGES:
        low = _node_number(node, f"min_{what}_m")
        high = _node_number(node, f"max_{what}_m")
        if low is not None and high is not None and low > high:
            out.error(
                f"{path}.min_{what}_m",
                f"min_{what}_m ({low:g}) is above max_{what}_m ({high:g}).",
                node.id,
            )
    if node.type not in _POSITION_CONDITIONS:
        return
    for what in _POSITION_RANGES:
        low = _node_number(node, f"{what}_min")
        high = _node_number(node, f"{what}_max")
        if low is not None and high is not None and low > high:
            out.error(
                f"{path}.{what}_min",
                f"{what}_min ({low:g}) is above {what}_max ({high:g}): the "
                "position can never be inside the stretch.",
                node.id,
            )


def _check_constraint(out: _Collector, path: str, node: ConstraintNode) -> None:
    """Validate one spawn-constraint subtree."""
    spec = get_constraint_spec(node.type)
    if spec is None:
        out.error(path, f"Unknown constraint type {node.type!r}.", node.id)
        return

    for field_spec in spec.fields:
        _check_field(out, path, field_spec, node.params, _NO_REFS, node.id)
    _check_unknown_params(out, path, spec.fields, node.params, node.id)

    count = len(node.constraints)
    limit = spec.max_children
    if limit == 0:
        if count:
            out.error(path, f"{spec.title} does not take child constraints.", node.id)
    elif not count:
        out.error(path, f"{spec.title} needs at least one child constraint.", node.id)
    elif limit is not None and count > limit:
        out.error(
            path, f"{spec.title} takes at most {limit} child constraint(s).", node.id
        )

    if node.type == "lanelet_length" and str(_value(node, "rule")) == "equal_to":
        # The sweeper's LaneletLengthConstraint has no tolerance to give it, and
        # a measured centerline length is never a round number: the "=" rule
        # matches no lanelet.  A warning, so a document that used it still loads.
        out.warn(
            f"{path}.rule",
            'A lanelet length "=" a value matches within 1e-6 m, so it matches '
            "practically no lanelet: bound the length with ≥ and ≤ "
            "(an And of two Lanelet length constraints) instead.",
            node.id,
        )

    if node.type == "equals":
        _check_equals_value(out, path, node)

    for index, child in enumerate(node.constraints):
        _check_constraint(out, f"{path}.constraints[{index}]", child)


def _check_equals_value(out: _Collector, path: str, node: ConstraintNode) -> None:
    """An ``equals`` constraint's value is one the sweeper's
    :class:`~..sweeper.constraints.EqualsConstraint` takes (#2630): a lanelet
    id, ``any`` or a ``${...}`` reference.  Read as the sweep config writes it
    (:meth:`ConstraintNode.to_sweep_dict`), and judged by the constraint
    itself, so the two cannot drift.  A value its field check refused has
    been reported already.
    """
    where = f"{path}.value"
    if any(i.severity == "error" and i.path == where for i in out.issues):
        return
    from ..sweeper.constraints import EqualsConstraint  # noqa: PLC0415

    value = node.to_sweep_dict().get("value", "any")
    try:
        EqualsConstraint(value=value)
    except ValueError as exc:
        reason = str(exc).removeprefix("equals.value: ")
        out.error(
            where,
            f"Lanelet ID must be a lanelet ID or 'any': {reason}.",
            node.id,
        )


def _check_replay(out: _Collector, path: str, node: ActionNode) -> None:
    """A replay ends after it starts, and goes by the ego's place only on a
    recording that has the ego's drive, as the action asks (#4643)."""
    start = _node_number(node, "start_time_s")
    end = _node_number(node, "end_time_s")
    if start is not None and end is not None and end <= start:
        out.error(
            f"{path}.end_time_s",
            f"end_time_s ({end:g}) is not after start_time_s ({start:g}).",
            node.id,
        )
    recording = _value(node, "path")
    if (
        _value(node, "follow") == "ego"
        and isinstance(recording, str)
        and recording.strip()
        and Path(recording).expanduser().is_dir()
    ):
        out.error(
            f"{path}.follow",
            "The ego's place needs a T4Scene file, which has the recorded ego's "
            f"drive; {recording} is a T4 dataset.",
            node.id,
        )


def _check_action(out: _Collector, path: str, node: ActionNode, refs: _Refs) -> None:
    """Validate one action and its trigger."""
    spec = get_action_spec(node.type)
    if spec is None and node.type == "follow_trajectory":
        out.error(
            path,
            "Follow Trajectory (follow_trajectory, FollowTrajectoryAction) was "
            "removed: a Set Goal card (routing, RoutingAction) does what it did. "
            "Change the type to routing and rename following_mode to mode "
            "(follow or position as before, or driver to let the entity's own "
            "driver keep the waypoints' times); see docs/trajectory.md.",
            node.id,
        )
        return
    if spec is None:
        out.error(path, f"Unknown action type {node.type!r}.", node.id)
        return

    if spec.actor_required and _is_blank(node.actor):
        out.error(f"{path}.actor", f"{spec.title} needs an actor.", node.id)
    elif node.actor is not None and node.actor not in refs.entities:
        if spec.actor_required:
            message = f"{spec.title} references unknown entity {node.actor!r}."
        else:
            message = f"Action references unknown entity {node.actor!r}."
        out.error(f"{path}.actor", message, node.id)
    elif node.actor is not None and spec.scope == "actor":
        # Whenever an actor is named, not only where one is required: a Spawn
        # or Despawn card may leave it out, but the one it names still has to
        # be a kind the card is for -- the ego is in the scene from the start
        # and cannot be despawned, which the actions refuse only at setup.
        # Not, for an entity whose kind each case chooses (KindChoice), an
        # action this case leaves out (``enabled`` false): it is never built,
        # so a card only the cases of one kind have may be written for it.
        kind = refs.entity_kinds.get(str(node.actor), "")
        left_out = node.enabled is False and str(node.actor) in refs.chosen_kinds
        if kind and not left_out and actor_kind(kind) not in spec.actor_kinds:
            out.error(
                f"{path}.actor",
                f"{spec.title} cannot be performed by a {kind}; it is for "
                f"{' or '.join(spec.actor_kinds)}.",
                node.id,
            )
        elif (
            kind
            and actor_kind(kind) == "ego"
            and not left_out
            and node.type == "turn"
            and _value(node, "direction") == "u_turn"
        ):
            # The action refuses it too, when it is made (#3608).
            out.error(
                f"{path}.direction",
                f"{spec.title} with direction u_turn is for another vehicle: "
                "the ego does not make a U-turn.",
                node.id,
            )
    elif node.actor is not None and spec.scope == "environment":
        # Hand-written or exported YAML: the editor clears it on save.  Said
        # because the field reads as if the card were the entity's own, to be
        # left out with it, which it is not (#3473).
        out.warn(
            f"{path}.actor",
            f"{spec.title} acts on the world, not on an entity: its actor "
            f"{node.actor!r} is ignored (the action does not follow that "
            "entity's `enabled`).",
            node.id,
        )
    if node.overrides and node.type not in OVERRIDING_ACTIONS:
        # A document written by hand: the editor offers it only where it means
        # something, and the builder would drop it without a word.
        out.error(
            f"{path}.overrides",
            f"{spec.title} commands no entity's speed, steering or lights, so "
            "there is no running action for it to override.",
            node.id,
        )
    if not node.once and node.type not in ONCE_ACTIONS:
        # Likewise: its constructor takes no ``once``, so it fires once
        # whatever the card says, and the builder would drop the request.
        out.error(
            f"{path}.once",
            f"{spec.title} ({node.type}) fires only once; it cannot be set to "
            "fire again (once: false).",
            node.id,
        )

    if node.type == "replay_traffic":
        _check_replay(out, path, node)

    loose = (
        _U_TURN_ONLY_FIELDS
        if node.type == "turn" and _value(node, "direction") != "u_turn"
        else frozenset()
    )
    for field_spec in spec.fields:
        if field_spec.name in loose:
            # Read by a U-turn alone: on a left, right or straight card it is
            # ignored, so only its type is checked, not its bounds (#3608).
            field_spec = replace(
                field_spec, minimum=None, exclusive_minimum=None, maximum=None
            )
        _check_field(out, path, field_spec, node.params, refs, node.id)
    _check_unknown_params(out, path, spec.fields, node.params, node.id)
    _check_searches(out, path, spec, node)
    _check_choices(out, path, spec, node.params, node.id)
    if node.type == "ecu_send":
        _check_ecu_send(out, path, node)
    if node.type == "routing":
        _check_routing(out, path, node)
    if node.type == "reverse":
        _check_reverse(out, path, node)
    if node.type == "spawn":
        _check_spawn(out, path, node)
    if node.type in ("spawn", "teleport"):
        _check_relative_to(out, path, node)
    if node.type in ("spawn", "despawn"):
        _check_spawn_target(out, path, node)
    if node.type in ("construction_zone", "urban_construction_zone", "stalled_object"):
        _check_spans(out, path, node)
    if node.type in _ZONE_TYPES:
        _check_zone_place(out, path, node)
    if node.type in ("traffic_parameters", "vehicle_parameters"):
        _check_traffic_parameters(out, path, node)
    if node.type in ("traffic_source", "traffic_sink"):
        _check_traffic_constraints(out, path, node)
    if node.type == "traffic_source":
        _check_traffic_source(out, path, node)

    if node.trigger is not None:
        _check_condition(out, f"{path}.trigger", node.trigger, refs, node.id)
        _check_firing_nots(out, f"{path}.trigger", node.trigger, "trigger")
    _check_advance_conditions(out, path, node, spec.vertex_conditions, refs)


def _check_advance_conditions(
    out: _Collector, path: str, node: ActionNode, accepted: bool, refs: _Refs
) -> None:
    """Check an action's waypoint conditions: where they sit, and what they say.

    Each condition tree is checked as a trigger is, and one that waits for
    its own action to leave the running state is refused: the action is
    running for as long as the entity waits, so it would wait for ever.
    Where it sits is checked against the vertices the card lists: a vertex
    it does not have, or one named twice -- a vertex departs on one
    condition, its time included -- and the times the card's
    ``trajectory_time`` conditions state follow the trajectory rules.  A lanelet
    path's vertices are made by the map, every two metres, so they are
    nothing an author could count; it takes none.
    """
    gates = node.advance_conditions
    if not gates:
        return
    if not accepted:
        out.error(
            f"{path}.advance_conditions",
            f"{node.type!r} follows no vertices, so it takes no waypoint conditions.",
            node.id,
        )
        return
    count = _vertex_count(node)
    seen: set[int] = set()
    for index, gate in enumerate(gates):
        where = f"{path}.advance_conditions[{index}]"
        if gate.vertex in seen:
            out.error(
                f"{where}.vertex",
                f"Vertex {gate.vertex} has two waypoint conditions; combine them "
                "into one (All or Any).",
                node.id,
            )
        seen.add(gate.vertex)
        if count is None:
            out.error(
                f"{where}.vertex",
                "Waypoint conditions need vertices written in the card (map "
                "frame or relative); a lanelet path's vertices are generated.",
                node.id,
            )
        elif count >= 2 and gate.vertex > count:
            out.error(
                f"{where}.vertex",
                f"There is no vertex {gate.vertex}: the trajectory has {count}.",
                node.id,
            )
        _check_condition(
            out, f"{where}.condition", gate.condition, refs, departure=True
        )
        _check_firing_nots(out, f"{where}.condition", gate.condition, "waypoint")
        # Deliberately conservative: any reference to the card's own action
        # but "is running" is refused, wherever it sits in the tree -- under
        # a Not as well, where it could not deadlock.  Telling the two apart
        # means reasoning about the composition, and a waypoint condition
        # that waits on its own card is never needed: the card is running
        # for as long as the entity waits.
        for child in gate.condition.walk():
            if node.id not in condition_refs(child, "action"):
                continue
            state = str(child.params.get("state", ""))
            if child.type == "action_state" and state == "runningState":
                continue
            out.error(
                f"{where}.condition",
                f"Vertex {gate.vertex}'s condition waits for its own action to "
                f"reach {state or 'another state'}, which it cannot while the "
                "entity waits at the vertex: the action is running all that "
                "time. Wait on another action, or on the world (a time, a "
                "distance, a speed) instead.",
                child.id,
            )

    _check_vertex_times(out, path, node, count or 0)


def _vertex_times(node: ActionNode) -> dict[int, Any]:
    """Vertex (from 1) -> the time its ``trajectory_time`` condition states:
    a blank one its spec default, 0 s, which the compiler builds from it
    (:func:`_value`, #2281)."""
    return {
        gate.vertex: _value(gate.condition, "time")
        for gate in node.advance_conditions
        if gate.condition.type == "trajectory_time"
    }


def _check_vertex_times(
    out: _Collector, path: str, node: ActionNode, count: int
) -> None:
    """The timing rules of a trajectory, on the card's time conditions.

    Once any vertex departs at a time, every vertex departs on a condition
    (a time or another), and the times do not decrease along the path: the
    checked :func:`~.span_checks.check_vertex_times`' (#2386), over the
    vertices with a condition and each time (``None`` for one that is not a
    finite number).
    """
    times: dict[int, Optional[float]] = {
        vertex: float(time) if _coercible_float(time) else None
        for vertex, time in _vertex_times(node).items()
    }
    gated = {gate.vertex for gate in node.advance_conditions}
    _report(out, check_vertex_times(path, count, gated, times), node.id)


def _vertex_count(node: ActionNode) -> Optional[int]:
    """How many vertices a vertex-listing card has; ``None`` if it lists none.

    A count that cannot be read -- a malformed line -- is reported against
    its own field, and comes back as ``0`` here so nothing is said twice.
    """
    params = node.params
    source = _value(node, "path_source")
    try:
        if source == "vertices":
            return len(parse_vertices(params.get("vertices")))
        if source == "relative_lane":
            return len(parse_relative_vertices(params.get("relative_vertices")))
        if source == "route":
            return len(parse_route_vertices(params.get("route_vertices")))
    except ValueError:
        return 0
    return None


def _check_reverse(out: _Collector, path: str, node: ActionNode) -> None:
    """Check a *Reverse* card's path: backing through vertices needs one
    (the path starts where the vehicle stands, and goes on through them),
    and backing along the lane reads none, so vertices written then are
    ignored (a warning)."""
    vertices = node.params.get("vertices")
    if _value(node, "path_source") != "vertices":
        if not _is_blank(vertices) and vertices != []:
            out.warn(
                f"{path}.vertices",
                "Backing along the lane reads no vertices: these are "
                "ignored. Choose Through vertices to back through them.",
                node.id,
            )
        return
    if _vertex_count(node) != 0:
        return
    try:
        parse_vertices(vertices)
    except ValueError:
        return  # said against the field itself
    out.error(
        f"{path}.vertices",
        "Backing through vertices needs at least one vertex to back to.",
        node.id,
    )


def _check_routing(out: _Collector, path: str, node: ActionNode) -> None:
    """Check what the *Set Goal* card's fields only mean together.

    Each field is checked on its own by its kind; this is the part no single
    field can say: which source needs what.  Stated here, a card that would
    raise at scenario setup is a document error the editor shows instead.
    """
    params = node.params
    source = _value(node, "path_source")
    domain = _value(node, "time_domain")
    timed = not _is_blank(domain) and domain != "none"
    if source == "goal":
        goal = params.get("goal_lanelet_id")
        if _is_blank(goal):
            out.error(
                f"{path}.goal_lanelet_id",
                "A route to a goal needs its goal lanelet.",
                node.id,
            )
        elif _coercible_int(goal) and int(str(goal).strip()) <= 0:
            # 0 (or less) is the empty field, as everywhere else a lanelet is
            # read (_has_place): unless the sweep searches for the goal or
            # derives it, the run would be sent to lanelet 0 (#2579).
            choice = node.searches.get("goal_lanelet_id")
            if choice is None or not (choice.searching or choice.deriving):
                out.error(
                    f"{path}.goal_lanelet_id",
                    "A route to a goal needs its goal lanelet: a lanelet ID "
                    "above 0.",
                    node.id,
                )
        if timed:
            out.error(
                f"{path}.time_domain",
                "A route to a goal has no waypoint times for a time reference "
                "to apply to: write the waypoints out, or choose None.",
                node.id,
            )
        if _value(node, "mode") not in (None, "", "driver"):
            # The trajectory a goal stands for is only stops for a driver to
            # route between: no legs to follow or to place the entity on.
            out.error(
                f"{path}.mode",
                "A route to a goal is driven by the entity's own driver: "
                "write the waypoints out to have it followed or placed, or "
                "choose Driver.",
                node.id,
            )
        offset = _node_number(node, "initial_distance_offset")
        if offset is not None and offset > 0.0:
            out.error(
                f"{path}.initial_distance_offset",
                "A route to a goal has no trajectory to start along: write "
                "the waypoints out, or set Start this far along to 0.",
                node.id,
            )
    elif params.get("waypoint_lanelet_ids"):
        out.error(
            f"{path}.waypoint_lanelet_ids",
            "Via lanelets go with a goal lanelet; written-out waypoints are "
            "the route's whole way.",
            node.id,
        )
    if source == "vertices":
        try:
            rows = parse_vertices(params.get("vertices"))
        except ValueError:
            return  # already reported against the field
        for problem in vertex_problems(rows):
            out.error(f"{path}.vertices", f"Vertices: {problem}.", node.id)
        _check_times_for_reference(out, path, node, timed and bool(rows))
    elif source == "relative_lane":
        # Types and counts only: whether the lanes the vertices name exist
        # depends on where the reference entity is when the action starts.
        try:
            relative_rows = parse_relative_vertices(params.get("relative_vertices"))
        except ValueError:
            return  # already reported against the field
        for problem in relative_vertex_problems(relative_rows):
            out.error(
                f"{path}.relative_vertices", f"Relative vertices: {problem}.", node.id
            )
        _check_times_for_reference(out, path, node, timed and bool(relative_rows))
    elif source == "route":
        # Whether the route has what the vertices name -- an opposite lane, a
        # crosswalk -- depends on the map, so only the shape and the anchors
        # (checked against the route search) are known here.
        try:
            route_rows = parse_route_vertices(params.get("route_vertices"))
        except ValueError:
            return  # already reported against the field
        for problem in vertex_problems(route_rows):
            out.error(f"{path}.route_vertices", f"Route vertices: {problem}.", node.id)
        _check_times_for_reference(out, path, node, timed and bool(route_rows))
        _check_lane_shifts(out, path, node, route_rows, timed)
    elif source == "lanelets":
        if not params.get("lanelet_ids"):
            out.error(
                f"{path}.lanelet_ids",
                "A lanelet path needs at least one lanelet.",
                node.id,
            )
        # An empty speed is the default, 30 km/h; only 0 leaves it untimed.
        if timed and not _positive(_value(node, "speed_kmh")):
            out.error(
                f"{path}.speed_kmh",
                "A time reference needs a speed to time the lanelet path by.",
                node.id,
            )
    speed = _node_number(node, "speed_ms")
    if speed is not None and speed < 0.0:
        out.error(f"{path}.speed_ms", "Speed must not be negative.", node.id)
    cross = _node_number(node, "cross_factor")
    if cross is not None and not 0.0 <= cross <= 1.0:
        out.error(
            f"{path}.cross_factor",
            "Crossing away from crossings is a probability, 0 to 1.",
            node.id,
        )
    if not _positive(_value(node, "time_scale")):
        out.error(f"{path}.time_scale", "Time scale must be positive.", node.id)
    _check_speed_profile(out, path, node, timed)
    if not _is_blank(node.params.get("lane_offset_m")) and _value(node, "mode") not in (
        None,
        "",
        "driver",
    ):
        out.error(
            f"{path}.lane_offset_m",
            "A lane offset is kept by the entity's driver (Driver mode); in "
            "Follow or Position mode the trajectory says where in the lane "
            "it goes.",
            node.id,
        )


def _check_lane_shifts(
    out: _Collector,
    path: str,
    node: ActionNode,
    rows: list[dict[str, Any]],
    timed: bool,
) -> None:
    """A *Set Goal* card's lane shifts (a ``lane`` route vertex's
    ``lateral_speed`` / ``lateral_acceleration``) are drawn for the one speed
    a Follow or Position run goes at, on the stretch arriving at a vertex:
    not on the first vertex, not in Driver mode, not with a time reference
    or waypoint conditions -- what ``Trajectory`` and ``RoutingAction``
    refuse otherwise."""
    shifting = [
        number
        for number, row in enumerate(rows, start=1)
        if row.get("lateral_speed") is not None
        or row.get("lateral_acceleration") is not None
    ]
    if not shifting:
        return
    where = f"{path}.route_vertices"
    if shifting[0] == 1:
        out.error(
            where,
            "Route vertex 1: lateral_speed and lateral_acceleration shape the "
            "stretch arriving at a vertex, and the first vertex has none.",
            node.id,
        )
    if _value(node, "mode") in (None, "", "driver"):
        out.error(
            where,
            "A lane shift (lateral_speed, lateral_acceleration) is drawn for "
            "an entity that follows the route or is placed along it: choose "
            "Follow or Position mode; in Driver mode its driver changes lanes "
            "its own way.",
            node.id,
        )
    if timed or node.advance_conditions:
        out.error(
            where,
            "A lane shift (lateral_speed, lateral_acceleration) is drawn for "
            "the one speed the run goes at: it takes no time reference and no "
            "waypoint conditions.",
            node.id,
        )


def _check_speed_profile(
    out: _Collector, path: str, node: ActionNode, timed: bool
) -> None:
    """A *Set Goal* card's speed profile (*Acceleration*, *Start speed*) is
    followed only where its speed paces the whole route: Follow or Position
    mode, no time reference, no waypoint conditions -- what ``RoutingAction``
    refuses otherwise.  A start speed is where an acceleration ramps from,
    so it needs one.  Their signs are the fields' own bounds."""
    accelerating = not _is_blank(node.params.get("acceleration_mps2"))
    starting = not _is_blank(node.params.get("initial_speed_ms"))
    if not accelerating and not starting:
        return
    if starting and not accelerating:
        out.error(
            f"{path}.initial_speed_ms",
            "A start speed is where an acceleration ramps from: give the "
            "acceleration too, or leave the start speed empty.",
            node.id,
        )
    field = "acceleration_mps2" if accelerating else "initial_speed_ms"
    if _value(node, "mode") in (None, "", "driver"):
        out.error(
            f"{path}.{field}",
            "A speed profile (acceleration, start speed) is followed in "
            "Follow or Position mode; in Driver mode the entity's driver "
            "keeps its own acceleration.",
            node.id,
        )
    if not accelerating:
        return
    if timed:
        out.error(
            f"{path}.acceleration_mps2",
            "An acceleration ramps the speed of a route no time paces: set "
            "the time reference to None.",
            node.id,
        )
    if any(
        gate.condition.type != "trajectory_time" for gate in node.advance_conditions
    ):
        out.error(
            f"{path}.acceleration_mps2",
            "An acceleration ramps the speed of a route whose waypoints wait "
            "for nothing: remove the waypoint conditions, or the acceleration.",
            node.id,
        )


def _check_spawn(out: _Collector, path: str, node: ActionNode) -> None:
    """A Spawn card's shift and speed are distances and speeds: not negative."""
    for key, what in (("shift_max", "How far on"), ("speed_ms", "The speed")):
        value = _node_number(node, key)
        if value is not None and value < 0.0:
            out.error(f"{path}.{key}", f"{what} must not be negative.", node.id)


def _relative_to(holder: object) -> Optional[dict[str, Any]]:
    """The ``relative_to`` record of a Spawn or Teleport card, when it has
    one (a mapping; another value is the field check's to report)."""
    if not isinstance(holder, ActionNode) or holder.type not in ("spawn", "teleport"):
        return None
    record = holder.params.get("relative_to")
    return record if isinstance(record, dict) else None


def _check_relative_to(out: _Collector, path: str, node: ActionNode) -> None:
    """A Spawn or Teleport card's ``relative_to`` (#4525) is written in one
    form -- the entity's frame or its lane -- against an entity other than
    the one the card places, and takes the place of the card's lanelet (and
    route pose, and its s, t and heading): it is placed there as the card
    fires, not on a lanelet.
    That the entity exists is the record's field check."""
    record = _relative_to(node)
    if record is None:
        return
    where = f"{path}.relative_to"
    try:
        relative_to_form(record)
    except ValueError as exc:
        out.error(where, f"Relative to an entity: {exc}.", node.id)
    entity = record.get("entity")
    if (
        not _is_blank(entity)
        and node.actor is not None
        and str(entity) == str(node.actor)
    ):
        out.error(
            f"{where}.entity",
            "A card cannot place its entity relative to itself: name another "
            "entity.",
            node.id,
        )
    given = []
    if _has_lanelet(node):
        given.append("a lanelet")
    # Left at 0 (or empty), as a card's unused place fields are: any other
    # value would be read nowhere.
    # A ``${...}`` expression (a parameter, a swept value) counts as given.
    # (``searches`` holds lanelet parameters only: a swept s, t or heading
    # reaches the card as such an expression.)
    for key in ("s", "t", "heading"):
        raw = node.params.get(key)
        value = _number(node.params, key)
        if (value is not None and value != 0.0) or (
            isinstance(raw, str) and "${" in raw
        ):
            given.append(key)
    route = node.params.get("route_pose")
    if node.type == "spawn" and route and not _is_blank(route):
        given.append("a route pose")
    if given:
        out.error(
            where,
            "A place relative to an entity takes the place of the card's "
            f"other place, but the card also gives {', '.join(given)}: clear "
            "those, or the relative place.",
            node.id,
        )


def _has_lanelet(node: ActionNode) -> bool:
    """Whether *node*'s ``lanelet_id`` names a lanelet: above 0, or one the
    sweep searches for or derives."""
    choice = node.searches.get("lanelet_id")
    if choice is not None and (choice.searching or choice.deriving):
        return True
    lanelet = node.params.get("lanelet_id")
    if _is_blank(lanelet) or not _coercible_float(lanelet):
        return False
    return int(float(str(lanelet))) > 0


def _check_spawn_target(out: _Collector, path: str, node: ActionNode) -> None:
    """A Spawn or Despawn card acts on a declared entity (its actor) or on a
    prop (its name), exactly one of the two, as SpawnAction and DespawnAction
    ask (#1021).  A prop Spawn card also needs a place of its own: a route
    pose, or a lanelet -- lanelet 0 means an entity's declared spawn, which a
    prop does not have.
    """
    params = node.params
    named = not _is_blank(params.get("name"))
    verb = "Spawn" if node.type == "spawn" else "Despawn"
    if node.actor is not None and named:
        out.error(
            f"{path}.name",
            f"A {verb} card acts on an entity (its actor) or on a prop (its "
            "name), not both: clear the prop name to act on the entity, or "
            "the actor to act on the prop.",
            node.id,
        )
    elif node.actor is None and not named:
        out.error(
            f"{path}.actor",
            f"A {verb} card needs an entity (an actor) or a prop (a prop "
            "name), exactly one of the two.",
            node.id,
        )
    if node.type != "spawn" or node.actor is not None or not named:
        return
    if not _has_place(node):
        out.error(
            f"{path}.lanelet_id",
            "A prop needs a place: give it a lanelet (and s) or a route pose. "
            "No lanelet means an entity's declared spawn, which a prop does "
            "not have.",
            node.id,
        )
    # The prop it names, as SpawnAction asks: one static.prop.* id, not a
    # glob or a vehicle (#3298).  A ``${...}`` reference is Hydra's to resolve.
    blueprint = _value(node, "blueprint")
    if isinstance(blueprint, str) and "${" not in blueprint:
        _check_prop_blueprint(out, f"{path}.blueprint", blueprint, node.id)


def _check_prop_blueprint(
    out: _Collector, path: str, blueprint: str, object_id: str
) -> None:
    """A prop's *blueprint* -- a Spawn card's, a prop entity's -- is one
    ``static.prop.*`` id, as :class:`~..actions.spawn.SpawnAction` asks."""
    from ..actions.spawn import check_prop_blueprint  # noqa: PLC0415

    try:
        check_prop_blueprint("prop", blueprint)
    except ValueError:
        out.error(
            path,
            "A prop is one CARLA prop blueprint (static.prop.*, no "
            f"wildcards), not {blueprint!r}.",
            object_id,
        )


def _has_place(node: ActionNode | ConditionNode) -> bool:
    """Whether a card's place fields (``route_pose``, ``lanelet_id``) name a
    place: a route pose, a lanelet above 0 (0 is the empty field), or a
    lanelet the sweep searches for or derives (a missing default is
    :func:`_check_lanelet_slots`'s warning)."""
    params = node.params
    if _relative_to(node) is not None:
        return True
    route = params.get("route_pose")
    if route and not _is_blank(route):
        return True
    choice = node.searches.get("lanelet_id")
    if choice is not None and (choice.searching or choice.deriving):
        return True
    lanelet = params.get("lanelet_id")
    if _is_blank(lanelet) or not _coercible_float(lanelet):
        return False
    return int(float(str(lanelet))) > 0


#: The cards that lay out a construction zone, on a lanelet or a route pose.
_ZONE_TYPES = ("construction_zone", "urban_construction_zone")


def _zone_on_route(holder: object) -> bool:
    """Whether *holder* is a construction zone card placed by a route pose,
    which takes the place of its lanelet (then 0)."""
    if not isinstance(holder, ActionNode) or holder.type not in _ZONE_TYPES:
        return False
    route = holder.params.get("route_pose")
    return bool(route) and not _is_blank(route)


def _check_zone_place(out: _Collector, path: str, node: ActionNode) -> None:
    """A construction zone's route pose is one ``lane`` vertex without an
    offset or a yaw, as
    :class:`~..actions.construction_zone.ConstructionZoneAction` takes it
    (whether the route search has its anchor is checked with the route; a
    zone with neither a route pose nor a lanelet, by its lanelet slot)."""
    if not _zone_on_route(node):
        return
    try:
        rows = parse_route_vertices(node.params.get("route_pose"))
    except ValueError:
        return  # already reported against the field
    if len(rows) != 1 or rows[0].get("kind") != "lane":
        out.error(
            f"{path}.route_pose",
            "A construction zone's route pose is one lane route vertex "
            "('lane ds=... d_lane=... anchor=...').",
            node.id,
        )
        return
    row = rows[0]
    if row.get("offset") or row.get("yaw") is not None:
        out.error(
            f"{path}.route_pose",
            "A construction zone's route pose takes ds, d_lane and anchor: its "
            "side and work zone offset place it across the lane.",
            node.id,
        )


def _number(params: dict[str, Any], key: str) -> Optional[float]:
    """The finite number a field holds; ``None`` when blank or not a number
    (the field check's to report)."""
    value = params.get(key)
    if _is_blank(value) or not _coercible_float(value):
        return None
    return float(str(value).strip())


def _check_spans(out: _Collector, path: str, node: ActionNode) -> None:
    """A construction zone ends after it starts, along its lane and in time;
    a stalled object is taken away after it is put down, as the actions ask
    (an end of ``1e9`` s or more is "never", which the empty field says),
    and one with no end time is put down before then.

    The checked :func:`~.span_checks.check_spans`' (#2386), with a highway
    zone's length against its tapers and buffer, over the numbers read with
    their defaults, as the compiler builds them (#2281): an end_s of 50
    before the default start_s of 100 is no zone either.

    ``FOREVER_S`` is compared only for a stalled object that ends after it
    starts or has no end time (its start must then be before ``FOREVER_S``,
    #4067).  It is read from :mod:`..constants`, which loads neither the
    actions nor CARLA.
    """
    start_time = _node_number(node, "start_time")
    end_time = _node_number(node, "end_time")
    compared = (
        node.type == "stalled_object"
        and start_time is not None
        and (end_time is None or end_time > start_time)
    )
    found = check_spans(
        path,
        node.type,
        _node_number(node, "start_s"),
        _node_number(node, "end_s"),
        start_time,
        end_time,
        _node_number(node, "taper_length_in"),
        _node_number(node, "buffer_zone_length"),
        _node_number(node, "taper_length_out"),
        _stalled_forever_s() if compared else math.inf,
    )
    _report(out, found, node.id)


def _report(
    out: _Collector, found: "list[tuple[str, str, str]]", object_id: str
) -> None:
    """Turn a split-out check's ``(severity, path, message)`` triples into
    issues of *object_id*, in the order they were found."""
    for severity, where, message in found:
        if severity == "error":
            out.error(where, message, object_id)
        else:
            out.warn(where, message, object_id)


def _stalled_forever_s() -> float:
    """:data:`~..actions.stalled_object.FOREVER_S`, without importing the
    actions (and CARLA) for it."""
    from ..constants import STALLED_OBJECT_FOREVER_S  # noqa: PLC0415

    return STALLED_OBJECT_FOREVER_S


def _check_traffic_parameters(out: _Collector, path: str, node: ActionNode) -> None:
    """A Traffic/Vehicle Parameters card sets at least one parameter (a mean,
    or a yes/no field), and gives a std only with its mean, as
    TrafficParametersAction and its spreads ask."""
    params = node.params
    spec = get_action_spec(node.type)
    names = [f.name for f in spec.fields] if spec is not None else []
    sets_one = False
    for name in names:
        if _is_blank(params.get(name)) or name.endswith("_std"):
            continue
        sets_one = True
    for name in names:
        if not name.endswith("_std") or _is_blank(params.get(name)):
            continue
        mean = name[: -len("_std")] + "_mean"
        if _is_blank(params.get(mean)):
            out.error(
                f"{path}.{name}",
                f"A std is the spread around a mean: give {mean} too.",
                node.id,
            )
    if not sets_one:
        out.error(
            path,
            "The card sets no parameter: give at least one mean or yes/no "
            "value, or remove the card.",
            node.id,
        )
    bounds = _traffic_mean_bounds()
    labels = {f.name: f.label for f in spec.fields} if spec is not None else {}
    for name in names:
        given = _number(params, name)
        if given is None or name not in bounds:
            continue
        low, high = bounds[name]
        if low <= given <= high:
            continue
        wanted = (
            f"at least {low:g}" if math.isinf(high) else f"within [{low:g}, {high:g}]"
        )
        out.error(f"{path}.{name}", f"{labels[name]} must be {wanted}.", node.id)


def _check_traffic_constraints(out: _Collector, path: str, node: ActionNode) -> None:
    """A Traffic Source's or Sink's constraints parse as the action parses
    them: a YAML list (or one mapping) of sweep constraints it knows.  A
    blank one is the field check's."""
    value = node.params.get("constraints")
    if _is_blank(value):
        return
    from ..actions.background_traffic import constraints_from_text  # noqa: PLC0415

    try:
        constraints_from_text(str(value))
    except Exception as exc:  # noqa: BLE001 -- yaml's and the parser's errors alike
        out.error(
            f"{path}.constraints",
            f"The constraints do not parse: {exc}",
            node.id,
        )


def _check_ecu_send(out: _Collector, path: str, node: ActionNode) -> None:
    """The fields sent to an ECU are ``name=value``, as the action reads them."""
    fields = node.params.get("fields")
    if isinstance(fields, str) and fields.strip():
        try:
            ecu_fields(fields, "Fields")
        except ValueError as exc:
            out.error(f"{path}.fields", f"{exc}.", node.id)


def _check_ecu_value(out: _Collector, path: str, node: ConditionNode) -> None:
    """Text, such as an ECU's state, is only equal or not."""
    value = _value(node, "value")
    if _is_blank(value) or not isinstance(value, (str, int, float)):
        return
    try:
        text = isinstance(ecu_value(value, "Value"), str)
    except ValueError as exc:
        out.error(f"{path}.value", f"{exc}.", node.id)
        return
    if text and str(_value(node, "rule")) != "equal_to":
        out.error(
            f"{path}.rule",
            f'{value!r} is text, which only the "=" predicate compares.',
            node.id,
        )


def _check_equal_tolerance(
    out: _Collector, path: str, spec: ConditionSpec, node: ConditionNode
) -> None:
    """An ``=`` rule needs a tolerance it can be met within (#1091).

    A negative tolerance is refused when the condition is built, so it is an
    error here.  An ``=`` left at the runtime's 1e-6 on a card measuring a
    physical quantity (its tolerance field has a unit) is only a warning: a
    document written before the field existed must still load and run as it
    did, but a measured speed or distance practically never lands that close
    to the threshold, so the rule would never fire.
    """
    field_spec = next((f for f in spec.fields if f.name == "tolerance"), None)
    if field_spec is None:
        return
    tolerance = _node_number(node, "tolerance")
    if tolerance is not None and tolerance < 0:
        out.error(
            f"{path}.tolerance",
            f"{field_spec.label} must not be negative.",
            node.id,
        )
        return
    if str(_value(node, "rule")) != "equal_to" or not field_spec.unit:
        return
    if node.type == "elapsed_time":
        _check_elapsed_equal(out, path, node, tolerance)
        return
    if tolerance is None or tolerance <= EQUAL_TO_DEFAULT_TOLERANCE:
        out.warn(
            f"{path}.tolerance",
            f'{spec.title} "=" compares within {EQUAL_TO_DEFAULT_TOLERANCE:g} '
            f"{field_spec.unit}, which a measured value practically never "
            f"lands in, so the rule would never fire: give a tolerance "
            f"(say 0.1 {field_spec.unit}), or use ≤ or ≥.",
            node.id,
        )


def _check_elapsed_equal(
    out: _Collector, path: str, node: ConditionNode, tolerance: Optional[float]
) -> None:
    """An Elapsed time ``=`` fires on a tick within its tolerance of the
    duration (#2717).

    The clock is not measured but stepped, a whole :data:`FIXED_DELTA_SECONDS`
    at a time, and :class:`~..conditions.ElapsedTimeCondition` compares with
    ``1e-9`` s of slack, so a duration that is a whole number of ticks fires
    on that tick with the default tolerance; one between two ticks fires on
    none unless the tolerance reaches the nearer.
    """
    duration = _node_number(node, "duration_seconds")
    if duration is None or duration <= 0:
        return
    tick = FIXED_DELTA_SECONDS
    # A finite duration above about 9e306 (the float maximum times the tick)
    # overflows to infinity when divided by the tick, and round() of that
    # raises OverflowError.  Such a duration is accepted at run time (the
    # condition just never fires before the timeout), so there is nothing to
    # report, as for any other duration longer than the run.
    quotient = duration / tick
    if not math.isfinite(quotient):
        return
    nearest = max(1, round(quotient)) * tick
    gap = abs(nearest - duration)
    allowed = (0.0 if tolerance is None else tolerance) + 1e-9
    if gap <= allowed:
        return
    # Rounded up, to the millisecond, so the tolerance it names does fire.
    needed = math.ceil(gap * 1000.0 - 1e-6) / 1000.0
    other = nearest - tick if duration < nearest else nearest + tick
    # The clock is first checked a tick in: no tick below it is "beside".
    beside = (
        f" -- one of {math.ceil((tick - gap) * 1000.0 - 1e-6) / 1000.0:g} s "
        f"or more fires on the other tick beside it ({other:g} s) too --"
        if other >= tick - 1e-9
        else ""
    )
    out.warn(
        f"{path}.tolerance",
        f'Elapsed time "=" {duration:g} s falls between two ticks of the '
        f"scenario clock ({tick:g} s steps), so the rule would never fire: "
        f"give a tolerance of at least {needed:g} s to fire on the nearest "
        f"tick ({nearest:g} s) alone{beside} or use ≥.",
        node.id,
    )


def _check_metric_route(out: _Collector, path: str, node: ConditionNode) -> None:
    """A Metric card gives a route to a route metric, and to no other; a timed
    one (lanelets with a speed) to ``progress_rel`` and
    ``dist_to_gt_location``.  All are refused when the condition is built, at
    setup (``MetricCondition``, ``MapRoute``)."""
    metric = str(_value(node, "metric"))
    source = str(_value(node, "route_source"))
    if metric not in ROUTE_METRICS:
        if source != "none":
            out.error(
                f"{path}.route_source",
                f"{metric} reads no route: set Route to None, or pick a route "
                "metric.",
                node.id,
            )
        return
    if source == "none":
        out.error(
            f"{path}.route_source",
            f"{metric} reads the ego against a route: give one (Vertices or "
            "Lanelets).",
            node.id,
        )
        return
    if source == "vertices":
        try:
            rows = parse_vertices(_value(node, "route_vertices"))
        except ValueError:
            return  # The field's own check reports the row.
        if len(rows) < 2:
            out.error(
                f"{path}.route_vertices",
                "A route of vertices needs at least two points.",
                node.id,
            )
        elif all(a[:2] == b[:2] for a, b in zip(rows, rows[1:])):
            # MapRoute refuses it at setup (#3285).
            out.error(
                f"{path}.route_vertices",
                "A route of vertices needs two points apart: these are all one.",
                node.id,
            )
    if source == "lanelets" and _value(node, "route_lanelet_ids") in (None, [], ()):
        out.error(
            f"{path}.route_lanelet_ids",
            "A route of lanelets needs at least one lanelet.",
            node.id,
        )
    if metric in TIMED_ROUTE_METRICS:
        speed = _node_number(node, "route_speed_kmh")
        if source != "lanelets":
            out.error(
                f"{path}.route_source",
                f"{metric} compares the ego with where the route has it at "
                "each time, so it needs a timed route: lanelets with a speed.",
                node.id,
            )
        elif speed is not None and speed <= 0:
            out.error(
                f"{path}.route_speed_kmh",
                f"{metric} needs a timed route: give the route a speed above "
                "0 km/h.",
                node.id,
            )


def _metric_route_key(node: ConditionNode) -> tuple[Any, ...]:
    """What a Metric card's route is, to compare with another card's: the
    fields its source reads, as they compile."""
    source = str(_value(node, "route_source"))
    if source == "vertices":
        return (source, repr(_value(node, "route_vertices")))
    return (
        source,
        repr(_value(node, "route_lanelet_ids")),
        _value(node, "route_speed_kmh"),
        _value(node, "route_start_s"),
        _value(node, "route_lateral_offset_m"),
    )


def _check_metric_routes(out: _Collector, document: ScenarioDocument) -> None:
    """The Metric cards of a scenario read the ego against one route:
    ``register_fail_condition`` refuses a second one, at setup."""
    first: Optional[tuple[Any, ...]] = None
    for index, node in enumerate(document.assertions.fail_conditions):
        if node.type != "metric" or str(_value(node, "route_source")) == "none":
            continue
        if str(_value(node, "metric")) not in ROUTE_METRICS:
            continue
        key = _metric_route_key(node)
        if first is None:
            first = key
        elif key != first:
            out.error(
                f"assertions.fail[{index}].route_source",
                "The route metrics of a scenario read the ego against one "
                "route: give this card the same route as the first one.",
                node.id,
            )


#: The condition cards that must name a place, and what for.
_NEEDS_PLACE = {
    "distance": "A distance needs a place to measure to",
    "place_sight": "A place in sight needs a place to look at",
}


def _check_condition_frame(out: _Collector, path: str, node: ConditionNode) -> None:
    """A Distance condition measures to a place it names, and a Place in sight
    one looks at one (a route pose or a lanelet: lanelet 0 is the empty field); an Entity Distance's signed
    distance is ahead or behind along the road, so it is measured in the lane
    frame, and so is one only in the subject's lane (along the road, or
    across the subject's lane, #4524).  It, and a TTC, can be taken between the bounding boxes along
    the road (#4661, #4665).  All are refused when the condition is built,
    at setup."""
    if node.type == "temporary_stop" and _value(node, "stop_lanelets") in (
        None,
        [],
        (),
    ):
        out.error(
            f"{path}.stop_lanelets",
            "Temporary Stop needs at least one lanelet to stop on.",
            node.id,
        )
    if node.type == "metric":
        _check_metric_route(out, path, node)
    if node.type in _NEEDS_PLACE and not _has_place(node):
        out.error(
            f"{path}.lanelet_id",
            f"{_NEEDS_PLACE[node.type]}: give a lanelet (and s) or a route pose.",
            node.id,
        )
    # A bool is read as the compiler reads it, so "yes" or "on" is checked as
    # True is (#1462).
    if (
        node.type == "entity_distance"
        and read_bool(_value(node, "signed")) is True
        and str(_value(node, "measure")) != "lane"
        and str(_value(node, "distance_type")) not in ("LONGITUDINAL", "LATERAL")
    ):
        out.error(
            f"{path}.signed",
            "A signed distance says which side of the subject the target is "
            "on: measure it in the lane frame (measure: lane), or along or "
            "across the subject or the route (distance_type: LONGITUDINAL or "
            "LATERAL), or clear signed.",
            node.id,
        )
    if (
        node.type == "entity_distance"
        and read_bool(_value(node, "in_its_lane")) is True
        and str(_value(node, "measure")) != "lane"
    ):
        out.error(
            f"{path}.in_its_lane",
            "Only in the subject's lane asks whether the target is in the "
            "subject's lane along the road: measure it in the lane frame "
            "(measure: lane), or clear it.",
            node.id,
        )
    if (
        node.type == "entity_distance"
        and str(_value(node, "measure")) == "route"
        and str(_value(node, "distance_type")) not in ("LONGITUDINAL", "LATERAL")
    ):
        out.error(
            f"{path}.distance_type",
            "Along the route a distance is measured along it or across it: "
            "choose a longitudinal or lateral component.",
            node.id,
        )


def _check_traffic_source(out: _Collector, path: str, node: ActionNode) -> None:
    """A Traffic Source's speed is the most its vehicles drive at: at least
    :data:`~..constants.MIN_BACKGROUND_SPEED_KMH`, as TrafficSourceAction
    asks (#967).  0 would be traffic that never moves.  A blank or non-finite
    one is the field check's."""
    value = _node_number(node, "speed_kmh")
    if value is None:
        return
    if value < MIN_BACKGROUND_SPEED_KMH:
        out.error(
            f"{path}.speed_kmh",
            f"Speed must be at least {MIN_BACKGROUND_SPEED_KMH:g} km/h: it is the "
            "most the vehicles drive at, and traffic that never moves is no "
            "traffic.",
            node.id,
        )


def _check_times_for_reference(
    out: _Collector, path: str, node: ActionNode, timed: bool
) -> None:
    """A time reference applies to vertex times, so the card needs some."""
    if timed and not _vertex_times(node):
        out.error(
            f"{path}.time_domain",
            "A time reference needs a time on every vertex: give them "
            "Trajectory time waypoint conditions, or choose None.",
            node.id,
        )


def _positive(value: Any) -> bool:
    return _coercible_float(value) and float(str(value).strip()) > 0.0


def _check_entity(
    out: _Collector,
    path: str,
    entity: Entity,
    *,
    routed: bool = False,
    routed_goal: bool = False,
) -> None:
    """Validate one entity, its spawn definition and its goal.

    *routed* says the document's route search places the ego, so the ego's own
    spawn lanelet is only a placeholder; *routed_goal* that it gives the ego
    its goal as well.
    """
    _check_entity_numbers(out, path, entity)
    _check_goal(out, path, entity, routed=routed_goal)
    if entity.specified_vehicle is not None and entity.kind != "ego":
        out.error(
            f"{path}.specified_vehicle",
            "Only the ego has a specified vehicle: the specification's ego, "
            "which nothing reads on another entity.",
            entity.id,
        )
    _check_model(out, path, entity)
    _check_color(out, path, entity)
    _check_posture(out, path, entity)
    _check_unread_fields(out, path, entity)
    spawn = entity.spawn
    if routed and (entity.kind == "ego" or spawn.hidden):
        # Placed by the route search, or parked out of the world until an
        # action brings it in: no lanelet of one particular map is needed.
        return
    if routed and spawn.mode == "fixed":
        out.warn(
            f"{path}.spawn",
            f"{entity.display_name} spawns on lanelet {spawn.lanelet_id}, which "
            "names a lanelet of one map, in a scenario whose route is found on "
            "any map. Spawn it hidden and bring it in with a route trajectory.",
            entity.id,
        )
    # The search itself -- its constraints, and the default it falls back to --
    # is checked with every other searched lanelet in `_check_lanelet_slots`,
    # so a spawn, a goal and a condition's lanelet are held to one rule.
    if spawn.mode == "fixed" and spawn.lanelet_id <= 0:
        out.error(
            f"{path}.spawn.lanelet_id",
            "A fixed spawn needs a positive lanelet ID.",
            entity.id,
        )

    if spawn.s.mode == "derived":
        _check_binding(out, f"{path}.spawn.s.binding", spawn.s.binding, "s", entity.id)


def _check_binding(
    out: _Collector,
    path: str,
    binding: Optional[BindingRef],
    produces: str,
    owner_id: str,
) -> None:
    """Check a binding exists, is known, works out a *produces*, and is filled
    in, and warn of a parameter its spec does not know."""
    noun = "offset" if produces == "s" else produces
    if binding is None:
        out.error(path, f"A derived {noun} needs a binding.", owner_id)
        return
    binding_spec = get_binding_spec(binding.type)
    if binding_spec is None:
        out.error(path, f"Unknown binding type {binding.type!r}.", owner_id)
        return
    if binding_spec.produces != produces:
        out.error(
            path,
            f"{binding_spec.title} works out a {binding_spec.produces}, not a {noun}.",
            owner_id,
        )
        return
    for field_spec in binding_spec.fields:
        _check_field(out, path, field_spec, binding.params, _NO_REFS, owner_id)
    # The export leaves them out of ``sweep.bindings`` (BindingRef.to_sweep_dict),
    # whose parse_binding refuses a key it does not know (#2579).
    _check_unknown_params(out, path, binding_spec.fields, binding.params, owner_id)


def _check_entity_numbers(out: _Collector, path: str, entity: Entity) -> None:
    """Reject a NaN or infinite speed, offset, heading or size, and a
    negative initial speed.

    The model accepts them (a Pydantic float does), and the runtime would
    place the actor at no position, or drive it at no speed.  A negative
    speed is refused by the entity's config at run time
    (``VehicleEntityConfig``, ``ego.initial_speed_kmh``, #1809), once CARLA
    is already running: refused here, it is refused on its path.
    """
    speed = _plain_number(entity.initial_speed_kmh)
    numbers: list[tuple[str, float]] = [
        ("initial_speed_kmh", speed),
        ("spawn.s.value", _plain_number(entity.spawn.s.value)),
        ("spawn.t", entity.spawn.t),
        ("spawn.heading", entity.spawn.heading),
    ]
    if entity.goal is not None:
        numbers.append(("goal.s", entity.goal.s))
    if entity.size is not None:
        for key in ("length", "width", "height"):
            value = getattr(entity.size, key)
            if value is None:
                continue
            if hasattr(value, "min"):
                for bound in ("min", "max"):
                    if getattr(value, bound) is not None:
                        numbers.append(
                            (
                                f"size.{key}.{bound}",
                                _plain_number(getattr(value, bound)),
                            )
                        )
            else:
                numbers.append((f"size.{key}", _plain_number(value)))
    for key, number in numbers:
        if not math.isfinite(number):
            out.error(f"{path}.{key}", "This must be a finite number.", entity.id)
    if math.isfinite(speed) and speed < 0.0:
        out.error(
            f"{path}.initial_speed_kmh",
            "This must be 0 or more: a speed is never below zero.",
            entity.id,
        )


def _check_timeout_cards(
    out: _Collector, document: ScenarioDocument, timeout: float
) -> None:
    """Warn about a top-level ``timeout`` FAIL card shorter than the document's.

    Every top-level FAIL condition fails the run on its own, and the
    document's ``timeout_seconds`` is registered next to them, so a shorter
    ``timeout`` card ends the run first: raising the document's timeout, in
    the editor or with ``scenario.timeout_seconds=...``, would then change
    nothing (#3834).  A parameterised document is checked case by case,
    with its expressions resolved, so a ``${t/2}`` card against a ``${t}``
    timeout warns too.  A card nested in a composite is left alone, as it
    need not end the run by itself.
    """
    for index, condition in enumerate(document.assertions.fail_conditions):
        if condition.type != "timeout":
            continue
        limit = condition.params.get("timeout_seconds")
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            continue
        # A whole number is compared as it is: math.isfinite() of one too
        # large for a float raises (#4067), as _check_bounds avoids.  The
        # field check reports it as no number.
        if isinstance(limit, float) and not math.isfinite(limit):
            continue
        if 0 < limit < timeout:
            out.warn(
                f"assertions.fail[{index}].timeout_seconds",
                f"This Timeout card ends the run after {limit:g} s, before "
                f"the scenario's own timeout of {timeout:g} s: raising "
                "timeout_seconds (or scenario.timeout_seconds=...) has no "
                "effect while it is here. Remove the card to let the "
                "scenario's timeout decide.",
                condition.id,
            )


def _plain_number(value: "float | str") -> float:
    """A number field that may hold an expression, as the concrete checks
    read it: an expression left unresolved (its own error is reported) is
    ``nan``."""
    return value if isinstance(value, float) else math.nan


def _check_unread_fields(out: _Collector, path: str, entity: Entity) -> None:
    """Refuse a value the runtime has no way to honour for this entity.

    The model holds every field for every kind, but not every kind reads every
    field; a value set where nothing reads it would be dropped in silence, as
    a goal on a vehicle other than the ego would (:func:`_check_goal`).

    * Only a kind of :data:`SPEED_KINDS` has an initial speed.  A pedestrian
      stands until a walk tells it how fast to go, and a walker told to move
      at spawn would walk on, in a straight line, for the whole run -- a
      behaviour nothing asked for; a prop is a static obstacle.
    * Only the ego is driven by what the document chooses; every other
      vehicle is the TrafficManager's.
    """
    kind = entity.concrete_kind
    if kind not in SPEED_KINDS and entity.initial_speed_kmh != 0.0:
        out.error(
            f"{path}.initial_speed_kmh",
            _NO_SPEED[kind],
            entity.id,
        )
    if entity.kind != "ego" and entity.driven_by != "autopilot":
        out.error(
            f"{path}.driven_by",
            f"Only the ego is driven by the stack the document names; this "
            f"{entity.kind} would ignore driven_by: {entity.driven_by}.",
            entity.id,
        )


#: Why an entity of a kind outside :data:`SPEED_KINDS` has no initial speed.
_NO_SPEED: dict[str, str] = {
    "pedestrian": (
        "A pedestrian has no initial speed: it stands until a walk card "
        "tells it how fast to go. Set it to 0 and give the walk a speed."
    ),
    "prop": (
        "A prop has no initial speed: it is a static obstacle, which "
        "nothing drives. Set it to 0."
    ),
}


def _checked_walker_age(out: _Collector, path: str, entity: Entity) -> bool:
    """Check a ``vehicle_type`` that chooses a pedestrian's walker by its
    age; return whether *entity* has one (and nothing more is to be checked).

    A pedestrian's ``auto``, ``auto:child`` and ``auto:adult``
    (:data:`PEDESTRIAN_AUTO_MODELS`) are a walker of the running CARLA of
    that age, chosen when it is spawned: none takes a size.  No other kind
    takes ``auto:child`` or ``auto:adult``.
    """
    if entity.kind == "pedestrian" and entity.blueprint in PEDESTRIAN_AUTO_MODELS:
        if entity.size is not None:
            out.error(
                f"{path}.size",
                f"A pedestrian of vehicle_type: {entity.blueprint} is a "
                "walker of the server chosen by its age, not by a size, so the "
                "size would be ignored. Remove it.",
                entity.id,
            )
        return True
    if entity.blueprint in PEDESTRIAN_AUTO_MODELS[1:]:
        out.error(
            f"{path}.vehicle_type",
            f"vehicle_type: {entity.blueprint} chooses a pedestrian's walker "
            f"by its age; a {entity.kind} takes a blueprint or {AUTO_MODEL}.",
            entity.id,
        )
        return True
    return False


def _check_color(out: _Collector, path: str, entity: Entity) -> None:
    """Check an entity's colour: ``R,G,B`` or a known name, on a kind spawned
    from a vehicle blueprint (whose ``color`` attribute it sets).

    A walker blueprint has no colour to set, so one on a pedestrian would be
    dropped in silence; it is refused instead.  Whether the blueprint the run
    spawns has the attribute only the server can say: the run warns when it
    has not (``entity._spawn.spawn_vehicle_actor``).
    """
    if entity.color is None:
        return
    if entity.kind not in COLOR_KINDS:
        out.error(
            f"{path}.color",
            f"A {entity.kind} has no colour to set: a colour is a vehicle "
            "blueprint's color attribute. Remove it.",
            entity.id,
        )
        return
    try:
        color_attribute(entity.color)
    except ValueError as exc:
        out.error(f"{path}.color", str(exc), entity.id)


def _check_posture(out: _Collector, path: str, entity: Entity) -> None:
    """Check an entity's posture: ``standing``, or a posture of the bundled
    table (:func:`~..pedestrian.posture.posture_names`), on a pedestrian.

    Only a walker has a skeleton to hold one, so a posture other than
    ``standing`` on any other kind would be dropped in silence; it is
    refused instead.
    """
    posture = entity.concrete_posture
    if posture == STANDING:
        return
    kind = entity.concrete_kind
    if kind != "pedestrian":
        out.error(
            f"{path}.posture",
            f"Only a pedestrian holds a posture; {_article(kind)} {kind} has no "
            f"skeleton to pose. Remove it, or set it to {STANDING}.",
            entity.id,
        )
        return
    names = posture_names()
    if posture not in names:
        out.error(
            f"{path}.posture",
            f"No posture {posture!r}: a pedestrian's posture is one of "
            f"{', '.join(names)}.",
            entity.id,
        )


def _article(word: str) -> str:
    """``an`` before a vowel, else ``a``."""
    return "an" if word[:1] in "aeiou" else "a"


def _check_model(out: _Collector, path: str, entity: Entity) -> None:
    """Check the blueprint belongs to the family this kind spawns from.

    A pedestrian is not a vehicle with a different model: the two come from
    different CARLA blueprint families, and a document that names the wrong one
    is one the editor accepted and the runtime cannot spawn.  Caught here so
    the answer arrives while the scenario is being written rather than as a
    failed spawn against a live server.

    A motorcycle's ``auto`` is whichever motorcycle the running CARLA has, or
    with a size the motorcycle nearest it (a range: one whose box lies in
    it), as a vehicle's is chosen; it needs no size.  Whether a named
    blueprint is a motorcycle's only the server can say; it is refused when
    it is spawned.  A bicycle's alike.

    A prop (:data:`PROP_KINDS`) is one ``static.prop.*`` blueprint, as a
    Spawn card's prop is held to (``SpawnAction``, #3298); a kind outside
    :data:`SIZED_KINDS` is the blueprint it names, and takes no size.
    """
    kind = entity.concrete_kind
    if entity.size is not None and kind not in SIZED_KINDS:
        out.error(
            f"{path}.size",
            f"A {kind} is the blueprint it names, so the size would be "
            "ignored. Remove it.",
            entity.id,
        )
    if kind in PROP_KINDS:
        _check_prop_blueprint(out, f"{path}.vehicle_type", entity.blueprint, entity.id)
        return
    if _checked_walker_age(out, path, entity):
        return
    wanted = BLUEPRINT_FAMILIES[kind]
    if entity.blueprint == AUTO_MODEL:
        if kind in ("motorcycle", "bicycle"):
            # With a size, the server's one of its kind nearest it; with
            # none, whichever it has.
            pass
        elif kind != "vehicle":
            out.error(
                f"{path}.vehicle_type",
                f"Only a vehicle other than the ego is chosen by its size "
                f"(vehicle_type: {AUTO_MODEL}); a {kind} names its blueprint.",
                entity.id,
            )
        elif entity.size is None:
            out.error(
                f"{path}.size",
                f"vehicle_type: {AUTO_MODEL} is the vehicle nearest the entity's "
                "size, and this one has none.",
                entity.id,
            )
        return
    if entity.size is not None:
        # The size is read only to choose an ``auto`` vehicle.
        out.error(
            f"{path}.size",
            f"A size chooses the vehicle of vehicle_type: {AUTO_MODEL}; this "
            f"{kind} names its blueprint, so the size would be ignored. "
            f"Remove it, or set vehicle_type: {AUTO_MODEL}.",
            entity.id,
        )
    if not entity.blueprint.startswith(wanted):
        out.error(
            f"{path}.vehicle_type",
            f"A {kind} spawns from a {wanted}* blueprint, "
            f"but this one names {entity.blueprint!r}.",
            entity.id,
        )


def _check_goal(
    out: _Collector, path: str, entity: Entity, *, routed: bool = False
) -> None:
    """Check the entity's goal: the ego may have one, and an Autoware ego must.

    A goal is read by a vehicle that plans its own route, and the ego is the
    only one that can have such a stack behind it -- the export renders the
    ego's goal and nothing else.  A goal stored on another vehicle would
    therefore be dropped in silence, so it is reported instead.

    Whether the ego needs one follows what drives it.  Autoware localizes at the
    spawn, plans a route to the goal and only then engages, so an ``autoware``
    ego without a goal never moves and the document is wrong.  An ego the
    TrafficManager drives reads no goal at all, and a scenario about what
    happens on the way -- a cut-in, a red light -- may legitimately name no
    destination.
    """
    if entity.kind != "ego":
        if entity.goal is not None:
            out.error(
                f"{path}.goal",
                "Only the ego is routed to a goal; this vehicle would ignore "
                "it. Use a Set Goal card if something should act on it during "
                "the run.",
                entity.id,
            )
        return
    if entity.goal is None:
        if entity.driven_by == "autoware" and not routed:
            out.error(
                f"{path}.goal",
                "An Autoware ego has no goal. Pick one in the Goal section of "
                "its inspector: Autoware plans its route to it and will not "
                "move without one.",
                entity.id,
            )
    elif entity.goal.lanelet_id <= 0 and entity.goal.mode == "fixed":
        out.error(
            f"{path}.goal.lanelet_id",
            "A goal needs a positive lanelet ID.",
            entity.id,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _ego_stop_departures(document: ScenarioDocument) -> list[str]:
    """The action ids of the ego's departures from its stops, in order.

    Each of ``route.ego_stops`` gets a Routing action on the ego that sends it
    on once it has stood there its dwell (:func:`~..route.model.ego_stop_depart_id`):
    a trigger or an assertion may name it as it names a document action.
    """
    route = document.route
    if route is None:
        return []
    return [ego_stop_depart_id(index) for index in range(len(route.ego_stops))]


def _check_ego_stop_departures(
    out: _Collector, document: ScenarioDocument, departures: list[str]
) -> None:
    """Refuse a document action whose id is an ego stop's departure's.

    The run publishes each departure under its id beside the document's
    actions (#4138): one of the document's own by the same id would make
    every reference to it ambiguous, and one of the two unreachable.
    """
    taken = set(departures)
    for index, action in enumerate(document.actions):
        if action.id in taken:
            out.error(
                f"actions[{index}].id",
                f"Action id {action.id!r} is the id of the ego's departure from "
                "one of route.ego_stops, which an action_state condition names. "
                "Give the action another id.",
                action.id,
            )


def _check_untriggered_actions(out: _Collector, document: ScenarioDocument) -> None:
    """Warn about an action drawn late that in fact fires on the first tick.

    An action with no trigger gets ``AlwaysTrueCondition``, and every action is
    armed from the first tick -- so a card in step 5 with an empty trigger runs
    immediately, while its position says otherwise.  The canvas writes "fires
    immediately" under the card, but the step number is louder.

    Only actions drawn past the first step are worth saying this about: one in
    step 1 with no trigger is doing exactly what it looks like.  An init action
    is not drawn in a step at all -- its phase runs once, before the loop -- so
    firing without a trigger is what it is for, not a discrepancy.
    """
    for index, action in enumerate(document.actions):
        if action.trigger is not None or action.phase == "init":
            continue
        column = document.ui.column_of(action.id)
        if column <= 0:
            continue
        out.warn(
            f"actions[{index}].trigger",
            f"{action.title or action.type!r} has no trigger, so it fires on the "
            f"first tick even though it is drawn in step {column + 1}. Give it a "
            f"trigger, or move it to step 1.",
            action.id,
        )


def _check_init_triggers(out: _Collector, document: ScenarioDocument) -> None:
    """An init action must not be gated by a trigger.

    An error and not a warning: `run_init` evaluates a trigger once, at elapsed
    0.0, so an action whose trigger is not already true at that instant never
    runs at all.  A document that says "do this during initialization, but only
    once X" describes something the phase cannot do, and exporting it would
    ship a scenario with a step that quietly does not happen.
    """
    for index, action in enumerate(document.actions):
        if action.trigger is None or action.takes_trigger:
            continue
        out.error(
            f"actions[{index}].trigger",
            f"{action.title or action.type!r} is in the initialization phase, "
            "which runs once and begins immediately, so it cannot wait for a "
            "condition. Remove the trigger, or move the action onto the tick "
            "loop.",
            action.id,
        )


def _check_duplicate_ego_routing(out: _Collector, document: ScenarioDocument) -> None:
    """Warn when an init Set Goal card repeats the goal the ego already carries.

    The ego is routed to :attr:`~...models.Entity.goal` during initialization
    whether or not a card says so, so an init ``routing`` card owned by the ego
    sends it a second destination in the same phase.  The ego's own goal is
    registered first (as the ego is spawned) and the document's cards after it,
    and ``run_init`` performs them in that order, each giving the ego back
    before the next fires: both are delivered and the card's goal is the one
    the ego keeps.  A warning rather than an error: the run is well defined,
    it just says one thing twice.
    """
    ego = document.ego
    if ego is None or ego.goal is None:
        return
    for index, action in enumerate(document.actions):
        if action.type != "routing" or action.actor != ego.id or action.phase != "init":
            continue
        out.warn(
            f"actions[{index}].phase",
            f"{action.title or 'Set Goal'} routes the ego during initialization, "
            "where its own goal is already delivered; this card's goal replaces "
            "it before the run starts. Move this card onto the tick loop to "
            "change the destination mid-run.",
            action.id,
        )


def _check_step_order(out: _Collector, document: ScenarioDocument) -> None:
    """Warn when a stored layout draws an order the runtime cannot honour.

    A step is a set of actions that nothing orders -- they are all armed from
    the first tick -- so an action level with, or ahead of, its own dependency
    is a picture of a sequence that does not exist.  The editor repairs this on
    every save; this catches a hand-edited ``ui`` block that says otherwise.

    A **warning**, never an error, and only for actions whose column the
    document actually states.  ``ui`` is presentation: deleting the block must
    not change what the scenario does, and :func:`compile_document` and
    :func:`export_package` both validate without normalising the layout first,
    so an error here would stop a perfectly good scenario from being exported
    for saying nothing about where to draw it.

    The checked :func:`~.trigger_order.step_order_warnings`', over the columns,
    titles and dependencies read off the document.
    """
    # An init action has no step, whatever node a file stores for it: its
    # phase runs before step 1, so nothing waiting on it is drawn too early
    # (#3477).
    stated = {
        action.id: document.ui.nodes[action.id].column_hint
        for action in document.actions
        if action.id in document.ui.nodes and action.phase != "init"
    }
    titles = {a.id: a.title or a.type for a in document.actions}
    dependencies = document.action_dependencies()
    for where, message, action_id in step_order_warnings(stated, titles, dependencies):
        out.warn(where, message, action_id)


def _blocked(node: ConditionNode, stuck: set[str]) -> bool:
    """Whether the condition tree *node* cannot hold before an action in
    *stuck* has fired.

    An Action State waits on its action unless the state is Standby, which
    holds before the action fires.  ALL, STICKY, PERSISTENT (and any other
    composition) are blocked by a blocked child; ANY only when every child
    is; NOT only when it does not hold while its child is pending
    (``holds_when_pending``, off by default): the default one stays pending
    while its child is.
    """
    refs = condition_refs(node, "action")
    if refs:
        standby = node.type == "action_state" and (
            str(node.params.get("state") or "") == ActionState.STANDBY.value
        )
        if not standby and any(ref in stuck for ref in refs):
            return True
    if node.type == "any":
        return bool(node.children) and all(
            _blocked(child, stuck) for child in node.children
        )
    if node.type == "not" and _holds_when_pending(node):
        return False
    return any(_blocked(child, stuck) for child in node.children)


def _check_trigger_cycles(out: _Collector, document: ScenarioDocument) -> None:
    """Report actions whose triggers wait on each other in a cycle (#2771).

    An action waiting on its own completion is :func:`_check_condition`'s;
    this is the same deadlock through other actions: ``a_one`` waits on
    ``a_two`` completing and ``a_two`` on ``a_one``, so neither fires first.

    The actions that never fire are the largest set each of whose triggers is
    :func:`_blocked` by the set itself: start from every triggered action and
    drop the ones that could fire, until none can.  Each cycle among what is
    left is an error.  A cycle of references that is not among them -- one
    link under an ANY with another way to hold, a NOT that holds while its
    child is pending, or a wait for Standby -- is a warning: the actions can
    fire, but none of them can be drawn after everything it waits on, and the
    canvas leaves their layout as it is
    (:meth:`~.models.ScenarioDocument.enforce_dependency_order`).  An action
    that only waits on a cycle is not reported again.

    Only triggers are walked, as :meth:`~.models.ScenarioDocument.action_dependencies`
    walks them: a waypoint condition holds its entity at a vertex once its
    action has fired, so it never keeps an action from firing.

    The cycles, and their messages, are
    :func:`~.trigger_order.trigger_cycle_findings`', over the references and
    the stuck actions read off the document here.
    """
    order: dict[str, int] = {}
    for index, action in enumerate(document.actions):
        order.setdefault(action.id, index)
    triggers: dict[str, ConditionNode] = {}
    for action in document.actions:
        if action.trigger is not None:
            triggers.setdefault(action.id, action.trigger)
    edges = {
        action_id: {
            ref
            for node in trigger.walk()
            for ref in condition_refs(node, "action")
            # A self-reference is _check_condition's error; an unknown id is
            # _check_field's.
            if ref in order and ref != action_id
        }
        for action_id, trigger in triggers.items()
    }

    stuck = set(triggers)
    while True:
        firing = {a for a in stuck if not _blocked(triggers[a], stuck)}
        if not firing:
            break
        stuck -= firing
    for severity, where, message, action_id in trigger_cycle_findings(
        edges, stuck, order
    ):
        if severity == "error":
            out.error(where, message, action_id)
        else:
            out.warn(where, message, action_id)


def _check_hidden_spawns(out: _Collector, document: ScenarioDocument) -> None:
    """An entity spawned out of the world needs something to bring it in.

    Only a *Spawn* card brings it in; without one the entity stays under the
    map for the whole run -- allowed, but surely not what was meant.  The ego
    is never hidden: the run is measured on it from the first tick.
    """
    brought_in = {
        str(action.actor) for action in document.actions if action.type == "spawn"
    }
    appearing = brought_in
    for index, entity in enumerate(document.entities):
        if entity.id in appearing and not entity.spawn.hidden and entity.kind != "ego":
            out.warn(
                f"entities[{index}].spawn.hidden",
                f"{entity.display_name} is brought in by a Spawn card, but is "
                "not spawned out of the world, so it stands at its spawn until "
                "then. Spawn it hidden.",
                entity.id,
            )
        if not entity.spawn.hidden:
            continue
        path = f"entities[{index}].spawn.hidden"
        if entity.kind == "ego":
            out.error(path, "The ego cannot spawn out of the world.", entity.id)
        elif entity.id not in brought_in:
            out.warn(
                path,
                f"{entity.display_name} spawns out of the world and no Spawn "
                "card brings it in, so it stays there for the run.",
                entity.id,
            )


def _check_declared_spawns(out: _Collector, document: ScenarioDocument) -> None:
    """A Spawn card with no place brings its entity in where it was declared
    to spawn, which a hidden entity on lanelet 0 or less does not have
    (#2014): an error, as the run would refuse to bring it in.  In a scenario
    whose route is found on any map, a hidden entity's lanelet names a
    lanelet of one map only: a warning, as on another map the run refuses it
    too.  Only such a scenario is checked here: in one without a route
    search, a fixed spawn on lanelet 0 or less is :func:`_check_entity`'s
    error already, hidden or not, and is said once (#2281).
    """
    for index, action in enumerate(document.actions):
        if action.type != "spawn" or action.actor is None:
            continue
        if not _is_blank(action.params.get("name")) or _has_place(action):
            continue
        entity = document.entity(str(action.actor))
        if entity is None or not entity.spawn.hidden or document.route is None:
            # Without a route search, a hidden entity's fixed spawn on lanelet
            # 0 or less is already _check_entity's error, said once (#2281).
            continue
        spawn = entity.spawn
        path = f"actions[{index}].lanelet_id"
        if spawn.mode == "fixed" and spawn.lanelet_id <= 0:
            out.error(
                path,
                f"This Spawn card brings {entity.display_name} in where it was "
                "declared to spawn, but it spawns on no lanelet of its own "
                f"({spawn.lanelet_id}). Give the card a place: a lanelet (and "
                "s) or a route pose.",
                action.id,
            )
        else:
            out.warn(
                path,
                f"This Spawn card brings {entity.display_name} in where it was "
                f"declared to spawn, lanelet {spawn.lanelet_id}, which names a "
                "lanelet of one map, in a scenario whose route is found on any "
                "map: on another it is not brought in. Give the card a route "
                "pose.",
                action.id,
            )


def _paces_by_speed(action: ActionNode) -> bool:
    """Whether a *Set Goal* card drives its entity along a path paced by a
    speed, which a *Change Path Speed* card can retime: Follow or Position
    mode, no time reference, no waypoint conditions other than times (which
    no time reference reads)."""
    if _value(action, "mode") not in ("follow", "position"):
        return False
    domain = _value(action, "time_domain")
    if not _is_blank(domain) and domain != "none":
        return False
    return all(
        gate.condition.type == "trajectory_time" for gate in action.advance_conditions
    )


def _speed_paced_actors(document: ScenarioDocument) -> set[str]:
    """The actors a card moves along a path paced by a speed: a *Set Goal*
    card in Follow or Position mode, untimed and ungated, or a *Reverse* or
    a *U-Turn* card or a *Turn at Junction* card's U-turn (a Position run
    at its speed), which a *Change Path Speed* or an *Arrive Together* card
    can retime."""
    return {
        str(action.actor)
        for action in document.actions
        if action.actor is not None
        and (
            action.type in ("reverse", "u_turn")
            or (action.type == "turn" and _value(action, "direction") == "u_turn")
            or (action.type == "routing" and _paces_by_speed(action))
        )
    }


def _check_path_speed_cards(out: _Collector, document: ScenarioDocument) -> None:
    """A *Change Path Speed* card retimes the path run of a *Set Goal* card
    on the same entity (``FollowSpeedAction``): one on an entity no such card
    drives along a speed-paced path -- Follow or Position mode, untimed and
    ungated -- only warns at run time and changes nothing.  A warning here:
    which card holds the entity when it fires is the run's to say."""
    pacing = _speed_paced_actors(document)
    for index, action in enumerate(document.actions):
        if action.type != "follow_speed" or action.actor is None:
            continue
        if str(action.actor) in pacing:
            continue
        entity = document.entity(str(action.actor))
        name = entity.display_name if entity is not None else str(action.actor)
        out.warn(
            f"actions[{index}].actor",
            f"No Set Goal card drives {name} along a path paced by a speed "
            "(Follow or Position mode, time reference None, no waypoint "
            "conditions), so this Change Path Speed card has no path speed to "
            "change: it would only warn when it fires.",
            action.id,
        )


def _names_arrival_place(action: ActionNode, prefix: str) -> bool:
    """Whether an Arrive Together card names one of its points (*prefix*
    ``""`` or ``partner_``): a route pose, or a lanelet above 0."""
    route = action.params.get(f"{prefix}position")
    if route and not _is_blank(route):
        return True
    lanelet = _node_number(action, f"{prefix}lanelet_id")
    return lanelet is not None and lanelet > 0


#: The fields of an Arrive Together card read only where the paths cross.
_CROSSING_OFFSETS = (
    "partner_reference_ahead_m",
    "across_partner_m",
    "actor_reference_ahead_m",
)


#: The fields of an Arrive Together card read only where reference points meet.
_REFERENCE_POINTS = ("partner_reference", "actor_reference")


def _check_arrive_together_cards(out: _Collector, document: ScenarioDocument) -> None:
    """An *Arrive Together* card (``ArriveTogetherAction``) is consistent:
    both points given (or found where the paths cross, with no point given),
    one final speed at most, one steady state at most and only with a final
    speed, a final speed within the max speed, a partner that is not the
    actor itself; its actor driven along a speed-paced path by a *Set Goal*
    card (a warning: the run waits for one), and offsets only where they are
    read (a warning).  Route poses are checked against the route search with
    the other route rows (:func:`validate_document`)."""
    pacing = _speed_paced_actors(document)
    for index, action in enumerate(document.actions):
        if action.type != "arrive_together":
            continue
        path = f"actions[{index}]"
        meet = _value(action, "meet")
        crossing = meet in ("paths_cross", "reference_points")
        if meet != "reference_points":
            for name in _REFERENCE_POINTS:
                if not _is_blank(action.params.get(name)):
                    out.warn(
                        f"{path}.{name}",
                        "A reference point is read only where reference points "
                        "meet (Points: Where reference points meet).",
                        action.id,
                    )
        if crossing:
            for prefix in ("", "partner_"):
                if _names_arrival_place(action, prefix):
                    out.warn(
                        f"{path}.{prefix}position",
                        "Points found where the paths cross or the reference "
                        "points meet take no position: this one is not read.",
                        action.id,
                    )
            if meet == "reference_points":
                for name in _CROSSING_OFFSETS:
                    offset = _node_number(action, name)
                    if offset is not None and offset != 0.0:
                        out.warn(
                            f"{path}.{name}",
                            "This offset is read only where the paths cross; "
                            "where reference points meet, give the points "
                            "(Partner's reference point, Its reference point).",
                            action.id,
                        )
        else:
            for prefix, whose in (("", "its"), ("partner_", "the partner's")):
                if not _names_arrival_place(action, prefix):
                    out.error(
                        f"{path}.{prefix}position",
                        f"Arrive Together needs {whose} point: a route pose or "
                        "a lanelet (or Points: Where the paths cross).",
                        action.id,
                    )
            for name in _CROSSING_OFFSETS:
                offset = _node_number(action, name)
                if offset is not None and offset != 0.0:
                    out.warn(
                        f"{path}.{name}",
                        "This offset is read only where the paths cross "
                        "(Points: Where the paths cross); at given positions "
                        "it is not.",
                        action.id,
                    )
        finals = [
            name
            for name in (
                "final_speed_ms",
                "final_speed_delta_ms",
                "final_speed_factor",
            )
            if _node_number(action, name) is not None
        ]
        if len(finals) > 1:
            out.error(
                f"{path}.{finals[1]}",
                f"Give one final speed, not {' and '.join(finals)}.",
                action.id,
            )
        steady = [
            name
            for name in ("steady_state_time_s", "steady_state_distance_m")
            if _node_number(action, name) is not None
        ]
        if len(steady) > 1:
            out.error(
                f"{path}.steady_state_distance_m",
                "A steady state is a time or a distance, not both.",
                action.id,
            )
        if steady and not finals:
            out.error(
                f"{path}.{steady[0]}",
                "A steady state holds the final speed: give a final speed "
                "(absolute, or relative to the partner).",
                action.id,
            )
        final = _node_number(action, "final_speed_ms")
        top = _node_number(action, "max_speed_ms")
        if final is not None and top is not None and final > top:
            out.error(
                f"{path}.final_speed_ms",
                f"The final speed {final:g} m/s is above the max speed {top:g} m/s.",
                action.id,
            )
        least = _node_number(action, "min_speed_ms")
        if least is not None and top is not None and least > top:
            out.error(
                f"{path}.min_speed_ms",
                f"The min speed {least:g} m/s is above the max speed {top:g} m/s.",
                action.id,
            )
        if least is not None and final is not None and least > final:
            out.error(
                f"{path}.min_speed_ms",
                f"The min speed {least:g} m/s is above the final speed "
                f"{final:g} m/s.",
                action.id,
            )
        partner = action.params.get("partner")
        partner_id = (
            str(partner)
            if not _is_blank(partner)
            else (document.ego.id if document.ego is not None else None)
        )
        if action.actor is not None and partner_id == str(action.actor):
            out.error(
                f"{path}.partner",
                "An entity cannot arrive together with itself: pick another partner.",
                action.id,
            )
        if action.actor is not None and str(action.actor) not in pacing:
            entity = document.entity(str(action.actor))
            name = entity.display_name if entity is not None else str(action.actor)
            out.warn(
                f"{path}.actor",
                f"No Set Goal card drives {name} along a path paced by a speed "
                "(Follow or Position mode, time reference None, no waypoint "
                "conditions), so this Arrive Together card has no pace to "
                "retime: it would wait for one.",
                action.id,
            )
        if (
            crossing
            and partner_id is not None
            and document.ego is not None
            and partner_id == document.ego.id
            and document.route is None
        ):
            out.warn(
                f"{path}.meet",
                "Where the paths cross (or reference points meet), the ego's "
                "path is the scenario route; without a route search it is "
                "taken as straight ahead of the ego.",
                action.id,
            )


def _check_id(out: _Collector, scenario_id: str) -> None:
    """Check the package the id *scenario_id* exports as (#1695).

    An error when that package would be the framework's own
    (``autoware_carla``), so the editor shows it before an export starts
    rather than ``uv lock`` failing on a package that depends on itself; and
    when the id names a built-in scenario (``cut_in``, ``lane_change``, ...,
    #1808), which the installed package would replace.  A warning when the
    package would be another id's (``__``, a trailing ``_``, #1358), which
    the export refuses.
    """
    problem = framework_name_problem(scenario_id)
    if problem is not None:
        out.error("id", problem)
        return
    # A warning, not an error: an id the export refuses still runs, compiles
    # and passes the tests of a package exported before #1358.
    shared = scenario_id_problem(scenario_id)
    if shared is not None:
        out.warn("id", f"{shared} {EXPORT_REFUSAL_NOTE}")


def validate_document(
    document: ScenarioDocument, *, chosen_kinds: frozenset[str] = frozenset()
) -> ValidationReport:
    """Return every problem found in *document*.

    Errors block compilation and package export; warnings are advisory (an
    incomplete draft is still saveable).

    A document with parameters, a sweep or expressions (``${...}``,
    :mod:`.parameters`) is checked as written -- its parameters, its sweep,
    each expression -- and then as the concrete scenario it is at the
    parameters' defaults, at each point of its grid and at the draw points
    of each drawn parameter (:func:`_validate_parameterised`).

    Args:
        document: The scenario IR to check.
        chosen_kinds: When *document* is one case of a written document
            (:func:`~.parameters.resolve_document`), the ids of the entities
            whose kind that document chooses for each case
            (:class:`KindChoice`): a card the case leaves out on one is not
            held to the kind it has in the case, as the written document's
            cases are not (:attr:`_Refs.chosen_kinds`).  Read only for a
            document with no parameter, sweep or expression.
    """
    if (
        document.parameters
        or document.sweep is not None
        or _holds_expressions(document)
    ):
        report = _validate_parameterised(document)
    else:
        report = _validate_concrete(document, chosen_kinds)
    # On the document as written: which ``enabled`` may be false, and which
    # entity's model a parameter chooses, are statements about every case,
    # which no one case's scenario holds.
    written = _Collector()
    _check_enabled(written, document)
    _check_model_choices(written, document)
    _check_kind_choices(written, document)
    # The map group a run composes is the document's, not one case's.
    _check_map_named(written, document)
    _check_map_paths(written, document)
    if not written.issues:
        return report
    # An ego's posture choice is refused as written; each case's posture on
    # it is then the same mistake, not another (said once).
    refused = {i.path for i in written.issues if i.path.endswith(".posture")}
    issues = tuple(i for i in report.issues if i.path not in refused)
    return ValidationReport(issues=issues + tuple(written.issues))


def _validate_concrete(
    document: ScenarioDocument, chosen_kinds: frozenset[str] = frozenset()
) -> ValidationReport:
    """Every problem of a *document* that holds no expression: one case of a
    document whose *chosen_kinds* entities' kinds are chosen for each case
    (:attr:`_Refs.chosen_kinds`)."""
    out = _Collector()
    _check_id(out, document.id)

    entity_ids: set[str] = set()
    for index, entity in enumerate(document.entities):
        path = f"entities[{index}]"
        if entity.id in entity_ids:
            out.error(path, f"Duplicate entity id {entity.id!r}.", entity.id)
        entity_ids.add(entity.id)
        _check_entity(
            out,
            path,
            entity,
            routed=document.route is not None,
            routed_goal=_route_sets_goal(document),
        )

    egos = [e for e in document.entities if e.kind == "ego"]
    if not egos:
        out.error("entities", "The scenario needs exactly one ego entity.")
    elif len(egos) > 1:
        out.error(
            "entities",
            f"Only one ego entity is allowed, found {len(egos)}: "
            f"{[e.id for e in egos]}.",
        )

    # Every id is gathered before anything is checked, so a forward reference
    # to an action declared further down is not a validation error.  The ego
    # stops' departures are actions too, which a trigger may wait on (#4138).
    departures = _ego_stop_departures(document)
    _check_ego_stop_departures(out, document, departures)
    refs = _Refs(
        entities=entity_ids,
        actions={a.id for a in document.actions} | set(departures),
        entity_kinds={
            e.id: e.kind for e in document.entities if isinstance(e.kind, str)
        },
        chosen_kinds=chosen_kinds,
        selectors={s.id for s in document.selectors},
    )
    _check_selectors(out, document, refs)

    _check_node_ids(out, document)
    for index, action in enumerate(document.actions):
        _check_action(out, f"actions[{index}]", action, refs)

    _check_step_order(out, document)
    _check_trigger_cycles(out, document)
    _check_untriggered_actions(out, document)
    _check_init_triggers(out, document)
    _check_duplicate_ego_routing(out, document)
    _check_hidden_spawns(out, document)
    _check_declared_spawns(out, document)
    _check_path_speed_cards(out, document)
    _check_arrive_together_cards(out, document)

    for verdict, conditions in document.assertions.by_verdict():
        for index, condition in enumerate(conditions):
            path = f"assertions.{verdict}[{index}]"
            _check_condition(out, path, condition, refs, verdict=verdict)
            _check_firing_nots(out, path, condition, verdict)

    if not document.assertions.pass_conditions:
        out.error(
            "assertions.pass",
            "The scenario needs at least one PASS condition, or it can never succeed.",
        )
    # No warning for a document without FAIL conditions: the document's own
    # ``timeout_seconds`` is always registered as a fail condition
    # (``DeclarativeScenario``'s ``document_timeout``), so such a run still
    # ends (#3834).

    timeout = _plain_number(document.timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0:
        # NaN fails every comparison: a NaN timeout never fires.
        out.error(
            "timeout_seconds", "The scenario timeout must be positive and finite."
        )
    else:
        _check_timeout_cards(out, document, timeout)

    _check_lanelet_slots(out, document)
    _check_required_lanelets(out, document)
    _check_sweep_shape(out, document)
    _check_signal_controllers(out, document)
    _check_route(out, document)
    _check_metric_routes(out, document)
    _check_gate(out, document)

    return ValidationReport(issues=tuple(out.issues))


# ---------------------------------------------------------------------------
# Parameters, cases and expressions
# ---------------------------------------------------------------------------


def _holds_expressions(document: ScenarioDocument) -> bool:
    """Whether any place of *document* an expression may be in holds one."""
    return any(
        has_expression(value) for _, value in document_expression_sites(document)
    )


def _check_parameters(out: _Collector, document: ScenarioDocument) -> None:
    """Check the declared parameters: names, ranges, defaults."""
    seen: dict[str, int] = {}
    for index, parameter in enumerate(document.parameters):
        path = f"parameters[{index}]"
        name = parameter.name
        if not PARAMETER_NAME_PATTERN.fullmatch(name):
            out.error(
                f"{path}.name",
                f"Parameter name {name!r} must be lower_snake_case starting with "
                "a letter: expressions read it, and a run sets it with "
                "scenario.params.<name>=<value>.",
            )
        elif name in EXPRESSION_FUNCTIONS:
            out.error(
                f"{path}.name",
                f"Parameter name {name!r} is the name of an expression function.",
            )
        elif name in EXPRESSION_CONSTANTS:
            out.error(
                f"{path}.name",
                f"Parameter name {name!r} is the name of an expression constant.",
            )
        elif keyword.iskeyword(name):
            out.error(
                f"{path}.name",
                f"Parameter name {name!r} is a Python keyword, which no "
                "expression can read.",
            )
        if name in seen:
            out.error(
                f"{path}.name",
                f"Duplicate parameter name {name!r}: parameters[{seen[name]}] "
                "has it too.",
            )
        else:
            seen[name] = index
        numbers = [("default", parameter.default)]
        numbers += [
            (key, value)
            for key, value in (("min", parameter.min), ("max", parameter.max))
            if value is not None
        ]
        finite = True
        for key, value in numbers:
            if not math.isfinite(value):
                out.error(f"{path}.{key}", "This must be a finite number.")
                finite = False
        if not finite:
            continue
        if (
            parameter.min is not None
            and parameter.max is not None
            and parameter.min > parameter.max
        ):
            out.error(
                f"{path}.min",
                f"min ({parameter.min:g}) is above max ({parameter.max:g}).",
            )
        elif not _in_range(parameter, parameter.default):
            out.error(
                f"{path}.default",
                f"The default {parameter.default:g} is outside the parameter's "
                f"range {_range_shown(parameter)}.",
            )


def _in_range(parameter: Any, value: float) -> bool:
    return not (
        (parameter.min is not None and value < parameter.min)
        or (parameter.max is not None and value > parameter.max)
    )


def _range_shown(parameter: Any) -> str:
    low = "-inf" if parameter.min is None else f"{parameter.min:g}"
    high = "inf" if parameter.max is None else f"{parameter.max:g}"
    return f"[{low}, {high}]"


#: How many of a document's grid points the validator checks the concrete
#: scenario at; the expressions are evaluated at every one of them.
_CONCRETE_POINTS = 200
#: How many grid points the validator enumerates at most.
_GRID_POINTS = 5000


@dataclass(frozen=True)
class _GridPoint:
    """One set of parameter values the validator checks the document at."""

    label: str
    values: dict[str, float]
    #: Whether this is a draw point of a ``uniform`` or ``normal``
    #: (:func:`_draw_points`) rather than a combination of the grid.
    drawn: bool = False


def _draw_points(
    distribution: Any, parameter: Any, keeps: Callable[[float], bool]
) -> list[float]:
    """The values the validator checks a drawn parameter at (#3549): the
    ends of the range its ``uniform`` or ``normal`` draws from -- a normal's
    bound, or on a side it leaves unbounded the parameter's ``min``/``max``,
    or else three standard deviations past the mean or the other bound --
    and a point between them that is no whole number (the midpoint where it
    is not), so an expression that needs a whole number (a model choice's
    ``by``) is caught unrounded.  Only values *keeps* keeps (the relations
    hold at) are returned, an interior point tried in turn until one is
    kept; values outside the parameter's range, already an error at the
    constraint, are left out."""
    low, high = distribution.low, distribution.high
    mean = getattr(distribution, "mean", None)
    if mean is not None:
        spread = 3.0 * distribution.std
        if not math.isfinite(low):
            low = (
                parameter.min if parameter.min is not None else min(high, mean) - spread
            )
        if not math.isfinite(high):
            high = (
                parameter.max if parameter.max is not None else max(low, mean) + spread
            )

    def kept(value: float) -> bool:
        return math.isfinite(value) and _in_range(parameter, value) and keeps(value)

    values = [v for v in dict.fromkeys((low, high)) if kept(v)]
    if low < high and math.isfinite(high - low):
        inside = [
            low + (high - low) * f
            for f in (0.5, 0.25, 0.75, 0.381966, 0.618034, 0.1, 0.9)
        ]
        inside = [v for v in inside if kept(v)]
        whole = [v for v in inside if v == math.floor(v)]
        interior = next((v for v in inside if v not in whole), None)
        if interior is None and inside:
            interior = inside[0]
        if interior is not None:
            values.insert(min(1, len(values)), interior)
    return values


def _check_document_sweep(
    out: _Collector, document: ScenarioDocument
) -> tuple[list[_GridPoint], set[str]]:
    """Check the document's sweep, and return the grid points it lays out
    (every enumerated combination the relations keep, its derived values
    worked out, the defaults standing in for the rest) and the draw points
    of each drawn parameter (:func:`_draw_points`), with the parameters
    the sweep reads: those a derived key reads, and the unswept ones a
    relation or a tag reads (#3157).  A relation or a tag reads an unswept
    parameter at its default, so that parameter decides which cases expand
    or carry the tag, and it is read though no expression names it.  A swept
    one -- a key of ``sweep.constraints`` or of ``sweep.derived``, whose
    value each case sets -- that a relation or a tag alone reads is not
    counted: the value a case gives it changes nothing in the scenario (a
    constrained one makes the grid repeat the same scenario), and the "not
    read by any expression" warning is what says so.

    The sweep's sections are read by the sweeper's own parsers
    (:mod:`~autoware_carla_scenario.sweeper.grid`), with the document's
    parameter names as their keys, so a section the export would refuse is
    refused here, naming it.
    """
    from ..sweeper.expand import check_constraint_keys  # noqa: PLC0415
    from ..sweeper.distributions import (  # noqa: PLC0415
        NormalDistribution,
        ValuesDistribution,
        parse_distribution,
    )
    from ..sweeper.grid import parse_grid  # noqa: PLC0415
    from ..sweeper.grid_text import number_text  # noqa: PLC0415
    from ..sweeper.relations import (  # noqa: PLC0415
        Relation,
        parse_relation,
        parse_term,
    )
    from ..route.model import (  # noqa: PLC0415
        KERB_OFFSET_KEY,
        SEGMENT_ENDS_KEY,
        SPEED_LIMIT_KEY,
    )
    from ..sweeper.expand import TIMEOUT_KEY  # noqa: PLC0415

    sweep = document.sweep
    defaults = parameter_values(document)
    if sweep is None:
        return [], set()
    declared = set(defaults)
    shown = ", ".join(sorted(declared)) or "none"
    ok = True

    def undeclared(path: str, keys: Any, what: str) -> bool:
        unknown = sorted(str(k) for k in keys if str(k) not in declared)
        if unknown:
            out.error(
                path,
                f"{what} names {', '.join(map(repr, unknown))}, which is no "
                f"declared parameter (declared: {shown}).",
            )
        return bool(unknown)

    distributions: dict[str, Any] = {}
    for name, items in sweep.constraints.items():
        path = f"sweep.constraints.{name}"
        if undeclared(path, [name], "The sweep"):
            ok = False
            continue
        try:
            parsed = parse_distribution(name, items)
        except ValueError as exc:
            out.error(path, str(exc))
            ok = False
            continue
        distributions[name] = parsed
        parameter = document.parameter(name)
        assert parameter is not None  # noqa: S101 -- declared, checked above
        values = (
            parsed.values
            if isinstance(parsed, ValuesDistribution)
            else [v for v in (parsed.low, parsed.high) if math.isfinite(v)]
        )
        outside = [v for v in values if not _in_range(parameter, v)]
        if outside:
            out.error(
                path,
                f"{', '.join(f'{v:g}' for v in outside)} is outside {name}'s "
                f"range {_range_shown(parameter)}.",
            )
        # A normal without a bound draws past it, so on a parameter with a
        # range it is truncated to that range: a finite low under a min, a
        # finite high under a max (#3124).  A uniform's bounds are required
        # and a values list is finite, so only a normal can be unbounded.
        unbounded = (
            [
                side
                for side, bound, limit in (
                    ("low", parsed.low, parameter.min),
                    ("high", parsed.high, parameter.max),
                )
                if limit is not None and not math.isfinite(bound)
            ]
            if isinstance(parsed, NormalDistribution)
            else []
        )
        if unbounded:
            out.error(
                path,
                f"A normal has no {' or '.join(unbounded)}, so it draws values "
                f"outside {name}'s range {_range_shown(parameter)}; truncate it "
                f"to that range with {' and '.join(unbounded)}.",
            )
    sweep_reads: set[str] = set()
    swept = set(sweep.constraints) | set(sweep.derived)
    for name, text in sweep.derived.items():
        path = f"sweep.derived.{name}"
        if undeclared(path, [name], "The sweep"):
            ok = False
            continue
        try:
            term = parse_term(text, path)
        except ValueError as exc:
            out.error(path, str(exc))
            ok = False
            continue
        sweep_reads |= set(term.keys)
        if undeclared(path, term.keys, f"Derived {name}"):
            ok = False
    # The values a route match gives each of its cases, which a relation or
    # a tag may read beside the parameters: measured on the map, so the
    # points below, laid out without one, leave the relations that read
    # them unjudged (the expansion judges them on each match's cases).
    matched: set[str] = set()
    if document.route is not None and document.route.kerb_offset:
        matched.add(KERB_OFFSET_KEY)
    if document.route is not None and document.route.speed_limit:
        matched.add(SPEED_LIMIT_KEY)
    # Where each of the match's segments ends (scenario.route.segment_ends,
    # an element per segment, #4551): a relation keeps a drawn distance
    # within the road the case's route found.
    if document.route is not None:
        matched |= {
            f"{SEGMENT_ENDS_KEY}[{i}]" for i in range(len(document.route.segments))
        }
    # The case's timeout (scenario.timeout_seconds): the route search's for
    # the match, else the document's own (sweep.defaults), so a relation
    # keeps a slow road user's case within the time the run may last.
    matched |= {TIMEOUT_KEY}
    relations: list[Relation] = []
    for index, text in enumerate(sweep.relations):
        path = f"sweep.relations[{index}]"
        try:
            relation = parse_relation(text, path)
        except ValueError as exc:
            out.error(path, str(exc))
            ok = False
            continue
        if not set(relation.keys) & matched:
            relations.append(relation)
        sweep_reads |= set(relation.keys) - swept - matched
        if undeclared(path, set(relation.keys) - matched, "The relation"):
            ok = False
    for tag, text in sweep.tags.items():
        path = f"sweep.tags.{tag}"
        try:
            relation = parse_relation(text, path)
        except ValueError as exc:
            out.error(path, str(exc))
            ok = False
            continue
        sweep_reads |= set(relation.keys) - swept - matched
        if undeclared(path, set(relation.keys) - matched, f"Tag {tag!r}"):
            ok = False
    if not ok:
        return [], sweep_reads
    raw = sweep.to_dict()
    try:
        # The export adds the cases the grid applies to -- the route search,
        # or the lanelet constraint the placement sweeps -- beside the
        # document's own sweep (build_scenario_config): judged as expanding
        # with them (#2813).
        check_constraint_keys(
            raw,
            expands=document.route is not None or swept_slot(document) is not None,
        )
        grid = parse_grid(raw, distributions)
    except ValueError as exc:
        out.error("sweep", str(exc))
        return [], sweep_reads
    if math.prod(len(d.values) for d in grid.enumerated.values()) > _GRID_POINTS:
        out.warn(
            "sweep.constraints",
            f"The grid has more than {_GRID_POINTS} combinations; only the "
            "defaults are checked.",
        )
        return [], sweep_reads
    drawn = {
        k for k, d in distributions.items() if not isinstance(d, ValuesDistribution)
    }
    points: list[_GridPoint] = []
    try:
        combos = grid.combinations(lambda key: defaults.get(key))
    except ValueError as exc:
        out.error("sweep.derived", str(exc))
        return [], sweep_reads
    # A derived key reads only enumerated values, earlier derived keys and
    # the defaults -- never a drawn one, which parse_grid refuses -- so the
    # combinations hold every value it takes: each, as the case writes it,
    # is checked against its parameter's range, as a constraint's values
    # are, once per key.
    outside_derived: set[str] = set()
    for pairs in combos:
        point = dict(defaults)
        point.update(pairs)
        if not all(
            relation.holds(point) for relation in relations if not relation.keys & drawn
        ):
            continue
        label = ", ".join(f"{k}={v:g}" for k, v in pairs) or "the defaults"
        points.append(_GridPoint(f"At {label}", point))
        inputs = ", ".join(f"{k}={v:g}" for k, v in pairs if k not in grid.derived)
        for key, value in pairs:
            if key not in grid.derived or key in outside_derived:
                continue
            parameter = document.parameter(key)
            # The value the case's override writes, rounded to 1e-9: 3.3,
            # not 3.3000000000000003 (sweeper.expand).
            written = number_text(value)
            if parameter is None or _in_range(parameter, float(written)):
                continue
            outside_derived.add(key)
            out.error(
                f"sweep.derived.{key}",
                f"At {inputs or 'the defaults'}: {written} is outside {key}'s "
                f"range {_range_shown(parameter)}.",
            )
    if grid.enumerated and not points:
        out.error(
            "sweep.relations",
            "The relations hold for none of the grid's combinations: the sweep "
            "expands to no case.",
        )
    # A drawn parameter takes no grid value: each case draws it.  It is
    # checked at its draw points, the others at their defaults, where the
    # relations hold there (the sweeper draws only values they keep).
    for name, distribution in distributions.items():
        if name not in drawn:
            continue
        parameter = document.parameter(name)
        assert parameter is not None  # noqa: S101 -- declared, checked above

        def keeps(value: float, name: str = name) -> bool:
            point = {**defaults, name: value}
            return all(relation.holds(point) for relation in relations)

        for value in _draw_points(distribution, parameter, keeps):
            points.append(
                _GridPoint(
                    f"At {name}={value:g} (drawn)",
                    {**defaults, name: value},
                    drawn=True,
                )
            )
    return points, sweep_reads


def _check_expressions(
    out: _Collector,
    document: ScenarioDocument,
    points: list[_GridPoint],
    sweep_reads: set[str],
) -> set[str]:
    """Check every expression: its syntax, its names, and its value at the
    defaults and at each grid and draw point.  Returns the paths an expression error
    was reported at, whose follow-on problems the concrete checks then leave
    unsaid."""
    declared = {p.name for p in document.parameters}
    shown = ", ".join(sorted(declared)) or "none"
    bad: set[str] = set()
    used: set[str] = set(sweep_reads)
    sound: list[tuple[str, Any]] = []
    for path, value in document_expression_sites(document):
        if not has_expression(value):
            continue
        ok = True
        for text in expression_texts(value):
            try:
                parsed = parse_expression(text)
            except ExpressionError as exc:
                out.error(path, f"Expression ${{{text}}}: {exc}")
                ok = False
                continue
            used |= parsed.names
            unknown = sorted(parsed.names - declared)
            if unknown:
                out.error(
                    path,
                    f"Expression ${{{text}}} names {', '.join(map(repr, unknown))}, "
                    f"which is no declared parameter (declared: {shown}).",
                )
                ok = False
        if ok:
            sound.append((path, value))
        else:
            bad.add(path)
    # The driver reads its road users' bounds by name (:mod:`.road_user_bounds`).
    used |= BOUND_PARAMETERS
    for index, parameter in enumerate(document.parameters):
        if parameter.name not in used:
            out.warn(
                f"parameters[{index}]",
                f"Parameter {parameter.name!r} is not read by any expression.",
            )
    grids = [_GridPoint("At the defaults", parameter_values(document)), *points]
    # A model or a kind choice's ``by`` is evaluated as the choice it makes:
    # its value must also be an index of the choices (their count, by path).
    choices: dict[str, int] = {}
    for index, entity in enumerate(document.entities):
        if not isinstance(entity.vehicle_type, str):
            path = f"entities[{index}].vehicle_type.by"
            choices[path] = len(entity.vehicle_type.choices)
        if not isinstance(entity.posture, str):
            choices[f"entities[{index}].posture.by"] = len(entity.posture.choices)
        if isinstance(entity.kind, KindChoice):
            choices[f"entities[{index}].kind.by"] = len(entity.kind.choices)
    for path, value in sound:
        for point in grids:
            try:
                if path in choices:
                    choice_index(value, choices[path], point.values)
                else:
                    substitute(value, point.values)
            except ExpressionError as exc:
                out.error(path, f"{point.label}: {exc}")
                bad.add(path)
                break
    return bad


def _resolved(
    out: _Collector, document: ScenarioDocument, values: dict[str, float], label: str
) -> tuple[Optional[ScenarioDocument], dict[int, int]]:
    """*document* at *values* (:func:`~.parameters.resolve_document`, not
    strict), or ``None`` when a value an expression gives is one its field
    refuses -- a negative route length -- which is reported at the field,
    with *label*, at the path it has as written (:func:`_written_paths`);
    and the choice each entity whose kind is chosen takes in the case
    (:func:`~.parameters.kind_choice_indices`), for :func:`_case_report`."""
    from pydantic import ValidationError  # noqa: PLC0415

    kind_choices = kind_choice_indices(document, values, strict=False)
    try:
        resolved = resolve_document(document, values=values, strict=False)
    except ValidationError as exc:
        out.issues.extend(resolution_issues(exc, kind_choices, label))
        return None, kind_choices
    return resolved, kind_choices


def resolution_issues(
    exc: ValidationError, kind_choices: Mapping[int, int], label: str = ""
) -> tuple[Issue, ...]:
    """The errors of *exc*, raised by :func:`~.parameters.resolve_document`
    when a value an expression gives is one its field refuses (a negative
    size), as issues at the paths their fields have as written
    (:func:`_written_paths`, *kind_choices* the choice each entity whose kind
    is chosen takes), each message after *label* when one is given."""
    written = _written_paths(kind_choices)
    prefix = f"{label}: " if label else ""
    return tuple(
        written(Issue("error", _loc_path(error["loc"]), f"{prefix}{error['msg']}."))
        for error in exc.errors()
        # The expression branch of a number-or-expression field.
        if error["type"] != "string_type"
    )


def _case_report(
    document: ScenarioDocument, concrete: ScenarioDocument, kind_choices: dict[int, int]
) -> ValidationReport:
    """Every problem of *concrete*, the case of *document* in which each
    entity whose kind is chosen takes the choice *kind_choices* gives
    (:func:`_resolved`), at the path it has in *document* as written."""
    chosen_kinds = frozenset(document.entities[index].id for index in kind_choices)
    written = _written_paths(kind_choices)
    issues = _validate_concrete(concrete, chosen_kinds).issues
    return ValidationReport(issues=tuple(map(written, issues)))


def _written_paths(kind_choices: Mapping[int, int]) -> Callable[[Issue], Issue]:
    """A function giving an issue of a case the path it has in the document
    as written, *kind_choices* the choice each entity whose kind is chosen
    (:class:`KindChoice`) takes in the case, by the entity's index
    (:func:`~.parameters.resolve_document`): such an entity's model -- its
    ``vehicle_type``, ``size`` and ``color`` -- is that choice's, so an issue
    at it is put at ``entities[i].kind.choices[k]``.  Any other issue is left
    as it is."""
    moved = {
        f"entities[{index}].{key}": f"entities[{index}].kind.choices[{taken}].{key}"
        for index, taken in kind_choices.items()
        for key in KIND_MODEL_FIELDS
    }

    def written(issue: Issue) -> Issue:
        for path, to in moved.items():
            if issue.path == path or issue.path.startswith(f"{path}."):
                return replace(issue, path=to + issue.path[len(path) :])
        return issue

    return written


@functools.cache
def _union_tags() -> dict[str, frozenset[str]]:
    """The tags pydantic puts in an error's ``loc`` for a discriminated
    union, by the field holding it: each member's discriminator value --
    ``segments`` to ``lane`` and ``junction``.  Read off the models
    reachable from :class:`ScenarioDocument`, so a new union or member
    needs no change here."""
    from pydantic import BaseModel, Discriminator, Tag  # noqa: PLC0415
    from pydantic.fields import FieldInfo  # noqa: PLC0415

    unions: dict[str, frozenset[str]] = {}
    seen: set[type[BaseModel]] = set()
    pending: list[type[BaseModel]] = [ScenarioDocument]

    def tags(annotation: Any) -> frozenset[str]:
        # The members' discriminator values of a discriminated union in
        # *annotation*, at any depth (``list[Annotated[Union[...], ...]]``).
        found: set[str] = set()
        args = get_args(annotation)
        if get_origin(annotation) is Annotated:
            infos = [a for a in args[1:] if isinstance(a, FieldInfo)]
            key = next((i.discriminator for i in infos if i.discriminator), None)
            if isinstance(key, str):
                for member in get_args(args[0]):
                    if isinstance(member, type) and issubclass(member, BaseModel):
                        literal = member.model_fields[key].annotation
                        found.update(str(v) for v in get_args(literal))
            if isinstance(key, Discriminator) or any(
                isinstance(a, Discriminator)
                or (
                    isinstance(a, FieldInfo)
                    and any(isinstance(m, Discriminator) for m in a.metadata)
                )
                for a in args[1:]
            ):
                # A callable discriminator's: each member's Tag.
                for member in get_args(args[0]):
                    if get_origin(member) is Annotated:
                        found.update(
                            a.tag for a in get_args(member)[1:] if isinstance(a, Tag)
                        )
        for arg in args:
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                pending.append(arg)
            elif get_args(arg):
                found.update(tags(arg))
        return frozenset(found)

    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        for name, info in model.model_fields.items():
            annotation: Any = info.annotation
            if info.discriminator is not None or any(
                isinstance(m, Discriminator) for m in info.metadata
            ):
                annotation = Annotated[annotation, info]
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                pending.append(annotation)
                continue
            found = tags(annotation)
            if found:
                unions[info.alias or name] = found
    return unions


def _loc_path(loc: tuple[int | str, ...]) -> str:
    """The issue path of a pydantic error at *loc*: without the tags pydantic
    adds for a union's member -- a discriminated union's (``lane`` in
    ``route.segments[0].lane.length``) and a number-or-expression field's
    (``constrained-float``, ``str``) -- as every other check names the
    field."""
    unions = _union_tags()
    parts: list[int | str] = []
    holder: Optional[str] = None  # the field the last indices are under
    for part in loc:
        if isinstance(part, int):
            parts.append(part)
            continue
        if part in ("constrained-float", "str"):
            continue
        if holder is not None and part in unions.get(holder, ()):
            holder = None
            continue
        parts.append(part)
        holder = part
    return ".".join(
        f"[{part}]" if isinstance(part, int) else part for part in parts
    ).replace(".[", "[")


def _validate_parameterised(document: ScenarioDocument) -> ValidationReport:
    """Every problem of a *document* with parameters, a sweep or expressions.

    Its parameters, its sweep and its expressions are checked as written;
    then the concrete scenario it is at the parameters' defaults is checked
    as any document is (:func:`_validate_concrete`), and so is the one each
    point of its grid makes (the first :data:`_CONCRETE_POINTS`) and each
    draw point (:func:`_draw_points`), an error that one has and the
    defaults' has not said with the point's values.
    An issue at a path an expression error was reported at is left out: it
    is that error's consequence.
    """
    out = _Collector()
    _check_parameters(out, document)
    points, sweep_reads = _check_document_sweep(out, document)
    bad = _check_expressions(out, document, points, sweep_reads)

    def follows(issue: Issue) -> bool:
        return any(
            issue.path == path or issue.path.startswith(f"{path}.") for path in bad
        )

    resolved, kind_choices = _resolved(
        out, document, parameter_values(document), "At the defaults"
    )
    if resolved is None:
        return ValidationReport(issues=tuple(out.issues))
    base = _case_report(document, resolved, kind_choices).issues
    out.issues.extend(issue for issue in base if not follows(issue))
    seen = {(issue.path, issue.message) for issue in base}
    if not bad:
        # Every draw point is checked, beside the first grid points; a draw
        # point adds no error at a path one is already reported at, as its
        # value differs at each (#3549).
        checked = [p for p in points if not p.drawn][:_CONCRETE_POINTS]
        checked += [p for p in points if p.drawn]
        # Only errors: a warning at a path hides no error there.
        errored = {i.path for i in out.issues if i.severity == "error"}
        for point in checked:
            if point.drawn:
                sink = _Collector()
                concrete, kind_choices = _resolved(
                    sink, document, point.values, point.label
                )
                for issue in sink.issues:
                    if issue.path not in errored:
                        errored.add(issue.path)
                        out.issues.append(issue)
            else:
                concrete, kind_choices = _resolved(
                    out, document, point.values, point.label
                )
                errored.update(i.path for i in out.issues if i.severity == "error")
            if concrete is None:
                continue
            for issue in _case_report(document, concrete, kind_choices).errors:
                if (issue.path, issue.message) in seen:
                    continue
                if point.drawn and issue.path in errored:
                    continue
                seen.add((issue.path, issue.message))
                errored.add(issue.path)
                out.error(
                    issue.path, f"{point.label}: {issue.message}", issue.object_id
                )
    return ValidationReport(issues=tuple(out.issues))


# ---------------------------------------------------------------------------
# Actions and entities only some cases have (``enabled``)
# ---------------------------------------------------------------------------


def _enabled_text(value: "bool | str") -> str:
    """An ``enabled`` as a message quotes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


#: What a ``${...}`` in a route vertex's text is read as by
#: :func:`_route_vertex_refs`: no blank or comma in it, so the expression
#: splits no pair, and no entity id, so a ``ref`` that held one is known.
_MASKED_EXPRESSION = "${}"


def _text_row_pairs(number: int, line: str) -> Optional[dict[str, str]]:
    """A route vertex's ``kind key=value ...`` text *line* as its pairs, each
    ``${...}`` in it masked (:data:`_MASKED_EXPRESSION`); ``None`` for a line
    that is no such pairs (reported against its field)."""
    try:
        _, pairs = route_tokens(number, mask_placeholders(line, _MASKED_EXPRESSION))
    except ValueError:
        return None
    return dict(pairs)


def _route_vertex_refs(value: Any) -> list[str]:
    """The entities route vertices *value* name by ``ref=``, in order, each
    once.

    The document is checked as written, before its expressions are resolved
    (#4411), so only each row's ``ref`` is read, never its numbers: an
    expression in any other cell (``gap=${g}``, ``ds=${x * 2}``, which a
    logical scenario sweeps) neither hides the row's ref nor those of the
    other rows.  A row is text (``kind key=value ...``, one per line of a
    text value, or an item of a list) or a mapping.  A ``ref`` that is
    itself an expression names no one entity and is skipped, as are a row
    or a value that is no route vertex (reported against its field)."""
    rows: list[Any] = []
    if isinstance(value, str):
        for number, line in enumerate(value.splitlines(), start=1):
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(_text_row_pairs(number, line))
    elif isinstance(value, (list, tuple)):
        for number, item in enumerate(value, start=1):
            if isinstance(item, str):
                rows.append(_text_row_pairs(number, item.strip()))
            else:
                rows.append(item)
    found: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        ref = row.get("ref")
        if ref is None or isinstance(ref, (bool, Mapping, list, tuple)):
            continue
        text = str(ref).strip()
        if (
            text.lower() in ("", "none", "null")
            or _MASKED_EXPRESSION in text
            or has_expression(text)
        ):
            continue
        if text not in found:
            found.append(text)
    return found


#: The pick types that measure from an entity (:attr:`SelectorPick.of`).
_PICKS_FROM_AN_ENTITY = ("nearest_ahead", "nearest")


def _check_selectors(out: _Collector, document: ScenarioDocument, refs: _Refs) -> None:
    """The entity selectors (:class:`EntitySelector`): ids of their own, a
    pick that can be measured, a ``where`` tree over ``$candidate``; and no
    initialization-phase action reading one, which no tick has picked for."""
    seen: set[str] = set()
    inside = replace(refs, candidate=True)
    for index, selector in enumerate(document.selectors):
        path = f"selectors[{index}]"
        if selector.id in refs.entities:
            out.error(
                f"{path}.id",
                f"Selector id {selector.id!r} is an entity's: an entity field "
                "could not tell which it names.",
                selector.id,
            )
        elif selector.id in seen:
            out.error(
                f"{path}.id", f"Duplicate selector id {selector.id!r}.", selector.id
            )
        seen.add(selector.id)
        if not selector.kinds:
            out.error(
                f"{path}.kinds",
                "A selector needs at least one kind of entity to choose from.",
                selector.id,
            )
        pick = selector.pick
        if pick.type in _PICKS_FROM_AN_ENTITY:
            if pick.of is None:
                out.error(
                    f"{path}.pick.of",
                    f"Pick {pick.type!r} is measured from an entity: name it (of).",
                    selector.id,
                )
            elif pick.of not in refs.entities:
                out.error(
                    f"{path}.pick.of",
                    f"Pick references unknown entity {pick.of!r}"
                    + (
                        " (a selector picks from entities, not from another "
                        "selector's pick)"
                        if pick.of in refs.selectors
                        else ""
                    )
                    + ".",
                    selector.id,
                )
        elif pick.of is not None:
            out.error(
                f"{path}.pick.of",
                f"Pick {pick.type!r} is measured from nothing: of is not read.",
                selector.id,
            )
        if pick.within_m is not None and (
            isinstance(pick.within_m, bool)
            or not (math.isfinite(pick.within_m) and pick.within_m > 0)
        ):
            out.error(
                f"{path}.pick.within_m",
                f"within_m must be positive and finite, not {pick.within_m!r}.",
                selector.id,
            )
        elif pick.type == "first" and pick.within_m is not None:
            out.error(
                f"{path}.pick.within_m",
                "within_m is nearest_ahead's and nearest's: first is measured "
                "from nothing.",
                selector.id,
            )
        if pick.type != "nearest_ahead" and not pick.same_lane:
            out.error(
                f"{path}.pick.same_lane",
                "same_lane is nearest_ahead's: the others are measured off any lane.",
                selector.id,
            )
        if selector.where is not None:
            _check_condition(out, f"{path}.where", selector.where, inside)
    if not document.selectors:
        return
    for path, owner, kind, ref in _reference_sites(document):
        if kind == "entity" and ref in refs.selectors and owner is not None:
            if owner.phase == "init":
                out.error(
                    path,
                    f"Selector {ref!r} picks an entity each tick of the run: an "
                    "initialization-phase action is done before the first, with "
                    "nothing picked.",
                    owner.id,
                )


def _reference_sites(
    document: ScenarioDocument,
) -> "list[tuple[str, Optional[ActionNode], str, str]]":
    """Every place that names an action or an entity, as ``(path, owner,
    kind, id)``: *kind* ``"action"`` or ``"entity"``, *owner* the action
    whose trigger, waypoint condition or parameter it is (``None`` in an
    assertion or a selector's ``where``).  A condition is reported at its
    own node's path.  A route vertex's ``ref=`` (the entity a ``gap`` is
    measured from, #4411) names an entity too, in a card's
    ``route_trajectory`` field or a condition's."""
    found: list[tuple[str, Optional[ActionNode], str, str]] = []

    def walk(path: str, owner: Optional[ActionNode], node: ConditionNode) -> None:
        for kind in ("action", "entity"):
            for ref in condition_refs(node, kind):
                found.append((path, owner, kind, ref))
        condition_spec = get_condition_spec(node.type)
        if condition_spec is not None:
            for field_spec, holder in field_holders(condition_spec.fields, node.params):
                if field_spec.kind == "route_trajectory":
                    for ref in _route_vertex_refs(holder.get(field_spec.name)):
                        found.append((path, owner, "entity", ref))
        for index, child in enumerate(node.children):
            walk(f"{path}.children[{index}]", owner, child)

    for index, action in enumerate(document.actions):
        path = f"actions[{index}]"
        spec = get_action_spec(action.type)
        if spec is not None:
            for field_spec, holder in field_holders(spec.fields, action.params):
                value = holder.get(field_spec.name)
                if field_spec.kind == "entity" and value:
                    found.append(
                        (
                            f"{path}.{field_spec.name}",
                            action,
                            "entity",
                            str(value),
                        )
                    )
                elif field_spec.kind == "route_trajectory":
                    for ref in _route_vertex_refs(value):
                        found.append(
                            (f"{path}.{field_spec.name}", action, "entity", ref)
                        )
        if action.trigger is not None:
            walk(f"{path}.trigger", action, action.trigger)
        for gate_index, gate in enumerate(action.advance_conditions):
            walk(
                f"{path}.advance_conditions[{gate_index}].condition",
                action,
                gate.condition,
            )
    for verdict, nodes in document.assertions.by_verdict():
        for index, node in enumerate(nodes):
            walk(f"assertions.{verdict}[{index}]", None, node)
    # A selector's where is checked every tick, whatever reads the pick: it
    # belongs to no action (#4664).
    for index, selector in enumerate(document.selectors):
        if selector.where is not None:
            walk(f"selectors[{index}].where", None, selector.where)
    # A condition naming an entity in a field and in its place's ref= is one
    # site, warned of once.
    seen: set[tuple[str, str, str]] = set()
    unique: list[tuple[str, Optional[ActionNode], str, str]] = []
    for site in found:
        key = (site[0], site[2], site[3])
        if key not in seen:
            seen.add(key)
            unique.append(site)
    return unique


def _switches(
    document: ScenarioDocument, action: ActionNode
) -> "frozenset[bool | str]":
    """The ``enabled`` values that leave *action* out of a case: its own and
    its entity's (:func:`action_entity`: an environment action has none),
    those that can be false."""
    values: set[bool | str] = set()
    if can_be_disabled(action.enabled):
        values.add(action.enabled)
    owner = action_entity(action)
    entity = document.entity(owner) if owner is not None else None
    if entity is not None and can_be_disabled(entity.enabled):
        values.add(entity.enabled)
    return frozenset(values)


def _check_model_choices(out: _Collector, document: ScenarioDocument) -> None:
    """Refuse a ``vehicle_type`` a parameter chooses (:class:`ModelChoice`)
    on the ego: its model is the run's ``ego.vehicle_type``, which the export
    reads off the document as written, and which a sweep sets as any config
    key.  The choices themselves are checked in each case, as the
    ``vehicle_type`` the case resolves to.  Nor is the ego's ``posture``
    (:class:`~.models.PostureChoice`): only a pedestrian holds one."""
    for index, entity in enumerate(document.entities):
        if entity.kind == "ego" and not isinstance(entity.vehicle_type, str):
            out.error(
                f"entities[{index}].vehicle_type",
                "The ego's model is not chosen by a parameter: name its "
                "blueprint, and set ego.vehicle_type to vary it.",
                entity.id,
            )
        if entity.kind == "ego" and not isinstance(entity.posture, str):
            out.error(
                f"entities[{index}].posture",
                "The ego holds no posture, in any case: only a pedestrian "
                "does. Remove the choice.",
                entity.id,
            )


def _check_map_named(out: _Collector, document: ScenarioDocument) -> None:
    """Refuse a map named by no group, source or directory.

    A map named by its source or directory runs through a group of its own
    and may leave ``map.group`` empty; one named by neither is its group's,
    and with no group a run would select ``map=`` and fail in Hydra.
    """
    map_ref = document.map
    if map_ref.group.strip() or map_ref.source or map_ref.directory:
        return
    out.error(
        "map.group",
        "The map is not named: give its group (a built-in map such as "
        "'nishishinjuku'), or the directory or source of its files.",
    )


def _check_map_paths(out: _Collector, document: ScenarioDocument) -> None:
    """Refuse a ``map.lanelet2_path`` or ``map.xodr_path`` a run would not use.

    A document on a built-in map group (no ``map.source``, no
    ``map.directory``) runs on that group's files: the group is composed
    after the scenario, so a path of the document's that is not the group's
    is dropped without a word and the run loads the group's map, where the
    document's lanelet ids name other lanelets (#4335,
    :func:`~.hydra_config.unused_map_paths`).  A path the group sets the same,
    an empty one, and a group that cannot be found here are not refused.
    """
    for key, value, group_value in unused_map_paths(document):
        out.error(
            f"map.{key}",
            f"The path {value!r} would not be used: the map group "
            f"{document.map.group!r} sets its own ({group_value!r}), which a run "
            "loads instead.  To ship these files, set map.directory (or "
            "map.source) to the map they belong to; otherwise pick the map "
            "group whose files they are, or clear the path.",
        )


def _check_kind_choices(out: _Collector, document: ScenarioDocument) -> None:
    """Refuse a model written on an entity whose kind a parameter chooses
    (:class:`KindChoice`): its ``vehicle_type``, ``size`` and ``color`` are
    each choice's, which replace the entity's in every case, so one written
    on the entity would be read in none.  The choices themselves are checked
    in each case, as the kind and the model the case resolves to."""
    for index, entity in enumerate(document.entities):
        if not isinstance(entity.kind, KindChoice):
            continue
        for key in KIND_MODEL_FIELDS:
            # A blueprint is never None: given is what says it was written.
            if key in entity.model_fields_set and getattr(entity, key) is not None:
                out.error(
                    f"entities[{index}].{key}",
                    f"{entity.display_name}'s kind is chosen for each case, "
                    f"so its {key} goes in each of kind.choices: one on the "
                    "entity is read in no case. Move it into the choices.",
                    entity.id,
                )


def _check_enabled(out: _Collector, document: ScenarioDocument) -> None:
    """Check the ``enabled`` switches of the entities and the actions.

    The ego is never disabled: every run has it.  A disabled action is not
    built, and a disabled entity is not spawned, so whatever else names one
    that can be disabled -- an ``action_state`` condition waiting on the
    action, a collision or a distance condition watching the entity -- is
    warned of: in the cases that leave it out, the condition sees an action
    that never started (``standbyState``) or no such actor.  A reference left
    out with it -- in the entity's own actions, or in an action switched by
    the same ``enabled`` -- is not.
    """
    for index, entity in enumerate(document.entities):
        if entity.kind == "ego" and can_be_disabled(entity.enabled):
            out.error(
                f"entities[{index}].enabled",
                "The ego cannot be disabled: every run has it.",
                entity.id,
            )
    disabled_actions = {
        a.id: switches for a in document.actions if (switches := _switches(document, a))
    }
    disabled_entities = {
        e.id: e.enabled
        for e in document.entities
        if e.kind != "ego" and can_be_disabled(e.enabled)
    }
    if not disabled_actions and not disabled_entities:
        return
    for path, owner, kind, ref in _reference_sites(document):
        owner_switches = _switches(document, owner) if owner else frozenset()
        if kind == "action" and ref in disabled_actions:
            if owner is not None and (
                owner.id == ref or disabled_actions[ref] <= owner_switches
            ):
                continue
            target = document.action(ref)
            name = (target.title or ref) if target is not None else ref
            when = ", ".join(sorted(map(_enabled_text, disabled_actions[ref])))
            out.warn(
                path,
                f"This waits on {name!r}, which is disabled in some cases "
                f"(enabled: {when}). Where it is, the action is never built and "
                "this condition sees it never started (standbyState).",
                owner.id if owner is not None else None,
            )
        elif kind == "entity" and ref in disabled_entities:
            switch = disabled_entities[ref]
            if owner is not None and (
                action_entity(owner) == ref or switch in owner_switches
            ):
                continue
            named = document.entity(ref)
            name = named.display_name if named is not None else ref
            out.warn(
                path,
                f"This names {name!r}, which is disabled in some cases (enabled: "
                f"{_enabled_text(switch)}). Where it is, it is not spawned and "
                "this condition sees no such actor.",
                owner.id if owner is not None else None,
            )


def _condition_ids(path: str, node: ConditionNode) -> list[tuple[str, str, str]]:
    """Return ``(path, "condition", id)`` for *node* and every descendant."""
    found = [(path, "condition", node.id)]
    for index, child in enumerate(node.children):
        found.extend(_condition_ids(f"{path}.children[{index}]", child))
    return found


def _node_ids(document: ScenarioDocument) -> list[tuple[str, str, str]]:
    """Return ``(path, kind, id)`` for every action and condition node (#1889).

    Actions first, then each action's trigger and waypoint conditions, then the
    assertions -- every tree :meth:`ScenarioDocument.condition_roots` returns,
    each with the path the rest of the validator reports it under.
    """
    found: list[tuple[str, str, str]] = []
    for index, action in enumerate(document.actions):
        found.append((f"actions[{index}]", "action", action.id))
    for index, action in enumerate(document.actions):
        path = f"actions[{index}]"
        if action.trigger is not None:
            found.extend(_condition_ids(f"{path}.trigger", action.trigger))
        for gate_index, gate in enumerate(action.advance_conditions):
            found.extend(
                _condition_ids(
                    f"{path}.advance_conditions[{gate_index}].condition",
                    gate.condition,
                )
            )
    for verdict, conditions in document.assertions.by_verdict():
        for index, condition in enumerate(conditions):
            found.extend(_condition_ids(f"assertions.{verdict}[{index}]", condition))
    return found


def _check_node_ids(out: _Collector, document: ScenarioDocument) -> None:
    """Check every action and condition node id (#1889).

    A node id is a key in more than one place: a sweep writes
    ``scenario.param_overrides.<node id>.<field>``, a lanelet slot is
    ``<node id>.<field>``, and a run looks the node a ``param_overrides``
    entry names up among the actions first, then the conditions
    (``declarative``), so a condition sharing an action's id would never get
    its override.  So each must be
    an identifier -- the rule entity ids follow, which the editor's own
    ``a_xxxxxxxx`` / ``p_xxxxxxxx`` ids do -- and no two nodes, an action and
    a condition included, may share one.
    """
    first: dict[str, tuple[str, str]] = {}
    for path, kind, node_id in _node_ids(document):
        if not _NODE_ID_PATTERN.fullmatch(node_id):
            out.error(
                path,
                f"{kind.capitalize()} id {node_id!r} must be lower_snake_case "
                "starting with a letter: it names the node's Hydra overrides "
                "(scenario.param_overrides.<id>.<field>).",
                node_id,
            )
        earlier = first.get(node_id)
        if earlier is None:
            first[node_id] = (path, kind)
            continue
        earlier_path, earlier_kind = earlier
        out.error(
            path,
            f"Duplicate {kind} id {node_id!r}: the {earlier_kind} at "
            f"{earlier_path} has it too.",
            node_id,
        )


def _check_gate(out: _Collector, document: ScenarioDocument) -> None:
    """Check a logical scenario's gate (``docs/gate.md``).

    The thresholds' ranges are the model's own; what is checked here is what
    the gate is judged on.  A gate belongs to a logical scenario: its cases
    are the route search's matches and its trajectories are measured along the
    route, so a document with no route search has nothing for it to judge.
    """
    gate = document.gate
    if gate is None:
        return
    if document.route is None:
        out.error(
            "gate",
            "A gate judges a logical scenario over its runs: its cases are the "
            "route search's matches and the ego's trajectory is measured along "
            "the route. Add a route search, or drop the gate.",
        )
    if gate.judged() == ["min_runs"]:
        out.warn(
            "gate",
            "The gate judges nothing but the number of runs: set a success "
            "rate, a coverage or a trajectory spread.",
        )
    seen: set[str] = set()
    for index, entry in enumerate(gate.coverage_items):
        if entry.item in seen:
            out.error(
                f"gate.coverage_items[{index}]",
                f"Cover item {entry.item!r} is named twice.",
            )
        seen.add(entry.item)
    if gate.judges_consistency and gate.min_runs < gate.consistency_min_runs:
        out.warn(
            "gate.min_runs",
            f"The trajectory spread needs {gate.consistency_min_runs} runs at a "
            f"station, and the gate asks for {gate.min_runs} run(s) in all: "
            "with fewer, the spread is not measured and the gate fails.",
        )


def _route_sets_goal(document: ScenarioDocument) -> bool:
    """Whether the document's route search places the ego and gives it its goal."""
    return document.route is not None and document.route.ego_goal


def _crossing_unasked(
    route: RouteSearch,
    junction: int,
    approach: str,
    turn: Optional[str],
    path: Optional[int],
) -> Optional[str]:
    """Why a place where the path from *approach* (turning *turn*, the
    *path*-th) through junction *junction* crosses the ego's route may not
    exist on every match -- the route search does not ask for it with
    ``crosses: yes`` -- or ``None`` when it does, or may on some maps (an
    entry naming the approach or turn by the traffic, the anchor by
    direction, or the other way round: :func:`~..route.model.same_name`), or
    there is no such junction (reported elsewhere)."""
    segments = [s for s in route.segments if s.kind == "junction"]
    if junction < 0 or junction >= len(segments):
        return None
    for entry in segments[junction].paths:
        # A side named by the traffic (kerb) and one by direction (left) may
        # be the same on the map: such an entry may ask for it.
        if same_name(entry.approach, approach) is False or (
            turn is not None and same_name(entry.turn, turn) is False
        ):
            continue
        if entry.path != path:
            continue
        if entry.crosses == "yes":
            return None
    # A paths entry needs its turn (_parse_paths); with none named here, ask
    # for one, and for the same turn in the anchor or crossing vertex.
    turning = ", turn: <left|right|straight>" if turn is None else f", turn: {turn}"
    naming = (
        ""
        if turn is not None
        else ", and name the same turn in the anchor or crossing vertex"
    )
    which = "" if path is None else f", path: {path}"
    return (
        f"where the path from the {approach} through junction {junction} "
        "crosses the route is found on the map, and the route search does not "
        f"ask for one: a match whose path does not cross is refused when the "
        f"case runs. Add {{approach: {approach}{turning}{which}, crosses: "
        f'"yes"}} to junction {junction}\'s paths{naming}'
    )


def _anchor_crossing_unasked(route: RouteSearch, anchor: Any) -> Optional[str]:
    """:func:`_crossing_unasked` for a ``cross:`` route anchor."""
    if anchor is None or not str(anchor).strip():
        return None
    try:
        kind, index, end = parse_anchor(str(anchor))
        if kind != "cross":
            return None
        approach, turn, path = parse_cross(end)
    except ValueError:
        return None
    return _crossing_unasked(route, index, approach, turn, path)


def _gap_problem(
    row: dict[str, Any],
    gap_for: Optional[str],
    kinds: dict[str, Any],
    built: bool = True,
    candidate: Optional[str] = None,
) -> Optional[str]:
    """What is wrong with route vertex *row*'s ``gap`` and ``ref``
    (:mod:`~..trajectory.gap`), or ``None``.  *gap_for* is the entity whose
    box the gap is measured to (``""``: a condition's place, a point or its
    rectangle; ``None``: the card takes no gap); *kinds* each entity's kind,
    by its id.  *built* is false for a card this case leaves out
    (``enabled`` false): for an entity whose kind each case chooses, a card
    only the cases of another kind have is written for that kind, so this
    case's kind (a prop, say) does not refuse its gap.

    *candidate* says how the row is written in a selector's ``where``
    (``None``: it is not in one): ``"mapping"``, whose ``ref`` may be
    ``$candidate``, which the compiler replaces with each candidate
    (``compiler._with_candidate``), or ``"text"``, a ``kind key=value``
    line, which it does not replace (#4664)."""
    if row.get("gap") is None:
        return None
    if gap_for is None:
        return (
            "gap is measured to the box of what is placed there: a Spawn card's "
            "route pose (not a prop's), a Set Goal card's route vertices or a "
            "condition's place take one, this card does not"
        )
    if built and kinds.get(gap_for) == "prop":
        return (
            f"gap is measured to the box of what is placed there, and prop "
            f"{gap_for!r}'s box is not known before it is put; give its ds"
        )
    ref = row.get("ref")
    if ref is None:
        return None
    if ref == SELECTOR_CANDIDATE:
        if candidate == "mapping":
            return None
        if candidate == "text":
            return (
                f"ref={SELECTOR_CANDIDATE} is replaced with each candidate only "
                "in a vertex written as a mapping ({kind: lane, ..., ref: "
                f"{SELECTOR_CANDIDATE}}}): write this one as a mapping"
            )
        return (
            f"ref {SELECTOR_CANDIDATE} stands for a selector's candidate, only "
            "in a selector's where"
        )
    if ref not in kinds:
        return f"ref {ref!r} names no entity of this scenario"
    if gap_for and ref == gap_for:
        return f"ref {ref!r} is the entity placed here: a gap is to another's box"
    return None


def _check_route(out: _Collector, document: ScenarioDocument) -> None:
    """Check a logical scenario's route search, and everything measured on it.

    The search is checked as the route search will read it; what the map has
    is only known when it runs.  Every route vertex and ``route_progress``
    condition needs a route search to be measured on, and every anchor and
    junction index they name has to exist in its pattern -- which, unlike the
    map, is known here.  So does an ``entity_distance`` along the route
    (``measure: route``).
    """
    route = document.route
    segments = len(route.segments) if route is not None else 0
    junctions = route.junction_count if route is not None else 0
    # Each segment's kind: a segment:K:crosswalk anchor needs a lane one.
    kinds = [segment.kind for segment in route.segments] if route is not None else []
    if route is not None:
        if not route.segments:
            out.error("route.segments", "A route search needs at least one segment.")
        else:
            try:
                parse_route_search(route.to_sweep_dict())
            except ValueError as exc:
                out.error("route", f"Route search: {exc}.")
        if route.match_index >= route.max_matches:
            out.error(
                "route.match_index",
                f"match_index {route.match_index} can never be taken: the "
                f"search returns at most max_matches={route.max_matches} "
                "matches, counted from 0.",
            )
        for slot in document.searched_lanelet_slots():
            out.error(
                slot.key,
                f"{slot.label} is searched for, but the scenario's route search "
                "already decides what it is expanded over. Pin the lanelet, or "
                "drop the route search.",
                slot.owner_id,
            )
        ego = document.ego
        if ego is not None and ego.goal is not None and route.ego_goal:
            out.error(
                f"entities[{document.entities.index(ego)}].goal",
                "The route search sends the ego to the route's end, and the ego "
                "names a goal of its own. Drop the ego's goal, or set "
                "route.ego_goal to false to keep it.",
                ego.id,
            )
        # An ego stop's anchor is measured on the route as a route_progress
        # anchor is (#3543); a null one is the route's start.
        for number, stop in enumerate(route.ego_stops):
            where = f"route.ego_stops[{number}].anchor"
            problem = anchor_problem(stop.anchor, segments, junctions, kinds)
            if problem is not None:
                out.error(where, f"Ego stop: {problem}.")
                continue
            unasked = _anchor_crossing_unasked(route, stop.anchor)
            if unasked is not None:
                out.warn(where, f"Ego stop: {unasked}.")
        # The kerb pass's stretch is measured on the route as an ego stop is.
        if route.kerb_pass is not None:
            for key in ("from_anchor", "to_anchor"):
                anchor = getattr(route.kerb_pass, key)
                if anchor is None:
                    continue
                where = f"route.kerb_pass.{key}"
                problem = anchor_problem(anchor, segments, junctions, kinds)
                if problem is not None:
                    out.error(where, f"Kerb pass: {problem}.")
                    continue
                unasked = _anchor_crossing_unasked(route, anchor)
                if unasked is not None:
                    out.warn(where, f"Kerb pass: {unasked}.")

    entity_kinds = {entity.id: entity.kind for entity in document.entities}

    def route_rows(
        where: str,
        owner: str,
        value: Any,
        what: str,
        gap_for: Optional[str] = "",
        built: bool = True,
        in_where: bool = False,
    ) -> None:
        """Check route vertices *value* against the route search: there is
        one, and it has the anchors and junctions they name.  A vertex's
        ``gap`` is measured to the box of what is put there (*gap_for*: the
        entity a spawn or a routing card places, ``""`` a condition's
        place); ``None``: the card takes no gap.  *in_where*: the rows are
        a condition's in a selector's ``where``, whose mapping rows may take
        ``ref: $candidate``."""
        if route is None:
            out.error(
                where,
                f"{what} placed on the scenario's route, and this scenario has "
                "no route search.",
                owner,
            )
            return
        try:
            rows = parse_route_vertices(value)
        except ValueError:
            return  # already reported against the field
        # How each row is written, for a ref=$candidate in a where: text
        # rows, one per line, or a list whose items are mappings or lines.
        forms: "list[Optional[str]]" = [None] * len(rows)
        if in_where:
            forms = (
                ["text"] * len(rows)
                if isinstance(value, str)
                else [
                    "mapping" if isinstance(item, Mapping) else "text" for item in value
                ]
            )
        for number, row in enumerate(rows, start=1):
            problem = anchor_problem(row.get("anchor"), segments, junctions, kinds)
            lane_segment = row.get("segment")
            if problem is None and lane_segment is not None:
                # A crosswalk across a lane segment: its junction is not read.
                if not 0 <= lane_segment < len(kinds) or kinds[lane_segment] != "lane":
                    problem = (
                        f"segment {lane_segment}: the route search's segment "
                        f"{lane_segment} is no lane segment"
                    )
            elif problem is None and "junction" in row and row["junction"] >= junctions:
                problem = (
                    f"junction {row['junction']}: the route search has "
                    f"{junctions} junction segment(s)"
                )
            if problem is None and row.get("offset") == KERB_PASS:
                if route.kerb_pass is None:
                    problem = (
                        "offset=kerb_pass rides in the room the route search's "
                        "kerb_pass asks for, and the route search has no "
                        "kerb_pass (route.kerb_pass: {width_m, clearance_m})"
                    )
                elif route.ego_width_m is None:
                    problem = (
                        "offset=kerb_pass is measured from the ego's side, and "
                        "the route search has no ego_width_m"
                    )
                elif row.get("side") != route.kerb_pass.side:
                    problem = (
                        f"offset=kerb_pass side={row.get('side')}: the route "
                        f"search's kerb_pass passes on the {route.kerb_pass.side} "
                        "side"
                    )
            if problem is None:
                problem = _gap_problem(
                    row, gap_for, entity_kinds, built, forms[number - 1]
                )
            if (
                problem is None
                and what != "Route vertices are"
                and (
                    row.get("lateral_speed") is not None
                    or row.get("lateral_acceleration") is not None
                )
            ):
                problem = (
                    "a place takes no lateral_speed or lateral_acceleration: "
                    "a lane shift's bounds shape the stretch of a trajectory "
                    "arriving at a vertex"
                )
            if problem is not None:
                out.error(where, f"Route vertex {number}: {problem}.", owner)
                continue
            unasked = _anchor_crossing_unasked(route, row.get("anchor"))
            if (
                unasked is None
                and row.get("kind") == "crossing"
                and row.get("origin") == "cross"
            ):
                unasked = _crossing_unasked(
                    route,
                    int(row["junction"]),
                    str(row["approach"]),
                    row.get("turn"),
                    row.get("path"),
                )
            if unasked is not None:
                out.warn(where, f"Route vertex {number}: {unasked}.", owner)

    for index, action in enumerate(document.actions):
        params = action.params
        if action.type == "routing" and _value(action, "path_source") == "route":
            route_rows(
                f"actions[{index}].route_vertices",
                action.id,
                params.get("route_vertices"),
                "Route vertices are",
                action_entity(action) or "",
                action.enabled is not False,
            )
        raw_junction = params.get("route_junction")
        if (
            action.type == "traffic_signal"
            and _value(action, "target") == "route"
            # One that is no whole number is already reported against the
            # field; skipping it here, not the rest of the loop body, keeps
            # every later check on this action running.
            and (_is_blank(raw_junction) or _coercible_int(raw_junction))
        ):
            where = f"actions[{index}].route_junction"
            junction = 0 if _is_blank(raw_junction) else int(str(raw_junction).strip())
            if route is None:
                out.error(
                    where,
                    "A route junction's traffic lights are found on the scenario's "
                    "route, and this scenario has no route search.",
                    action.id,
                )
            elif junction >= junctions:
                out.error(
                    where,
                    f"Route junction {junction}: the route search has {junctions} "
                    "junction segment(s).",
                    action.id,
                )
        if action.type == "arrive_together":
            for key in ("position", "partner_position"):
                if params.get(key):
                    route_rows(
                        f"actions[{index}].{key}",
                        action.id,
                        params.get(key),
                        "A route pose is",
                        None,
                    )
        if action.type in ("spawn", *_ZONE_TYPES) and params.get("route_pose"):
            route_rows(
                f"actions[{index}].route_pose",
                action.id,
                params.get("route_pose"),
                "A route pose is",
                (action_entity(action) or None) if action.type == "spawn" else None,
                action.enabled is not False,
            )

    conditions = _condition_nodes(document)
    for path, node in conditions:
        if node.params.get("route_pose"):
            route_rows(
                f"{path}.route_pose",
                node.id,
                node.params.get("route_pose"),
                "A route pose is",
                in_where=path.startswith("selectors["),
            )
        # Along the route, an entity distance projects both onto the route's
        # reference line, which a run without a route search has none of: it
        # would raise on its first check (#4662).
        if (
            route is None
            and node.type == "entity_distance"
            and str(_value(node, "measure")) == "route"
        ):
            out.error(
                f"{path}.measure",
                "An entity distance along the route is measured on the "
                "scenario's route, and this scenario has no route search: "
                "measure in a straight line or along the road, or add a route "
                "search.",
                node.id,
            )

    # A route arrival time measures its point the way route progress does.
    measured_on_route = {
        "route_progress": "Route progress",
        "route_arrival_time": "Route arrival time",
    }
    for path, node in conditions:
        title = measured_on_route.get(node.type)
        if title is None:
            continue
        if route is None:
            out.error(
                path,
                f"{title} is measured on the scenario's route, and "
                "this scenario has no route search.",
                node.id,
            )
            continue
        problem = anchor_problem(node.params.get("anchor"), segments, junctions, kinds)
        if problem is not None:
            out.error(f"{path}.anchor", f"{title}: {problem}.", node.id)
            continue
        unasked = _anchor_crossing_unasked(route, node.params.get("anchor"))
        if unasked is not None:
            out.warn(f"{path}.anchor", f"{title}: {unasked}.", node.id)
        if node.type == "route_progress":  # its rule compares the progress
            _check_route_progress_bounds(out, path, node, route)


def _condition_nodes(
    document: ScenarioDocument,
) -> "list[tuple[str, ConditionNode]]":
    """Every condition node in *document* with its dotted path (#3156).

    The trees :meth:`ScenarioDocument.condition_roots` returns -- each
    action's trigger and waypoint conditions, then the assertions -- walked
    as :func:`_node_ids` walks them, so an issue about a condition is
    reported at the path the rest of the validator uses for it
    (``assertions.fail[2]``), its id going in ``object_id``; then the
    selectors' ``where`` trees (``selectors[0].where``), which a run checks
    every tick as it checks a trigger (#4664).
    """
    found: "list[tuple[str, ConditionNode]]" = []

    def walk(path: str, node: ConditionNode) -> None:
        found.append((path, node))
        for index, child in enumerate(node.children):
            walk(f"{path}.children[{index}]", child)

    for index, action in enumerate(document.actions):
        path = f"actions[{index}]"
        if action.trigger is not None:
            walk(f"{path}.trigger", action.trigger)
        for gate_index, gate in enumerate(action.advance_conditions):
            walk(f"{path}.advance_conditions[{gate_index}].condition", gate.condition)
    for verdict, conditions in document.assertions.by_verdict():
        for index, condition in enumerate(conditions):
            walk(f"assertions.{verdict}[{index}]", condition)
    for index, selector in enumerate(document.selectors):
        if selector.where is not None:
            walk(f"selectors[{index}].where", selector.where)
    return found


def _route_bound(anchor: Any, route: RouteSearch) -> Optional[str]:
    """``"start"`` when *anchor* is route s 0 on every match of *route*,
    ``"end"`` when it is the route's length on every match, else ``None``:
    :func:`~.route_progress_checks.route_bound`' (#2386), over
    the anchor's text and the route's segment kinds."""
    return route_bound(
        "" if anchor is None else str(anchor),
        [str(segment.kind) for segment in route.segments],
    )


def _check_route_progress_bounds(
    out: _Collector, path: str, node: ConditionNode, route: RouteSearch
) -> None:
    """Warn about a ``route_progress`` whose target lies off the route (#1385).

    The warning is
    :func:`~.route_progress_checks.route_progress_warning`' (#2386): a
    target before the route's start or past its end, or on a bound with a
    strict rule pointing off the route, is one the rule always or never
    meets.  Only an anchor pinned to a bound (:func:`_route_bound`) is judged,
    the length being the map's.  A warning, not an error, as for the other
    conditions that never fire (:func:`_check_persistent_child`,
    :func:`_check_equal_tolerance`): the document builds and runs as it did.
    """
    value = _node_number(node, "value")
    if value is None:
        return
    rule = str(_value(node, "rule") or "greater_than_or_equal")
    message = route_progress_warning(
        value,
        _route_bound(node.params.get("anchor"), route),
        rule,
        _node_number(node, "tolerance") if rule == "equal_to" else None,
        EQUAL_TO_DEFAULT_TOLERANCE,
    )
    if message is not None:
        out.warn(f"{path}.value", message, node.id)


def _check_lanelet_slots(out: _Collector, document: ScenarioDocument) -> None:
    """Check every searched lanelet in the document, wherever it is named.

    A spawn, a goal and a condition's lanelet ask the same two questions of a
    search -- does it constrain anything, and does it leave a default behind for
    a run that does not sweep -- so they are asked once here rather than at each
    of the three sites, which is how the goal came to have no answer at all.
    """
    slots = document.lanelet_slots()
    searched = any(slot.searching for slot in slots)
    for slot in slots:
        choice = slot.choice
        if choice.deriving:
            _check_derived_slot(out, slot, searched=searched)
            continue
        if not choice.searching:
            continue
        if not choice.constraints:
            out.error(
                f"{slot.key}.constraints",
                f"The search for {slot.label} has no constraints: every lanelet "
                "matches. Add one, or pin the lanelet instead.",
                slot.owner_id,
            )
        if slot.lanelet_id <= 0:
            out.warn(
                f"{slot.key}.lanelet_id",
                f"No default lanelet for {slot.label}: a run that does not "
                "sweep has nothing to fall back to.",
                slot.owner_id,
            )
        for index, constraint in enumerate(choice.constraints):
            _check_constraint(out, f"{slot.key}.constraints[{index}]", constraint)


def _check_required_lanelets(out: _Collector, document: ScenarioDocument) -> None:
    """A required lanelet parameter of a card holds a lanelet: 0 (or less) is
    the empty field, which the action or condition cannot be built on
    (#1021).  A blank one is read as its default (:func:`_with_default`), as
    the compiler builds it (#2281): a ``null`` stands for the empty 0 the
    field check accepts, not for a field this check may skip.  A searched or
    derived one is :func:`_check_lanelet_slots`'s, and a non-numeric one the
    field check's."""
    for slot in document.lanelet_slots():
        holder = slot.holder
        spec: ActionSpec | ConditionSpec | None = None
        if isinstance(holder, ActionNode):
            spec = get_action_spec(holder.type)
        elif isinstance(holder, ConditionNode):
            spec = get_condition_spec(holder.type)
        if spec is None or slot.searching or slot.deriving:
            continue
        field_spec = next((f for f in spec.fields if f.name == slot.field), None)
        if (
            field_spec is None
            or not field_spec.required
            or field_spec.kind != "lanelet"
        ):
            continue
        raw = _with_default(field_spec, holder.params.get(slot.field))
        if _is_blank(raw) or not _coercible_int(raw) or int(str(raw).strip()) > 0:
            continue
        if _zone_on_route(holder):
            continue  # its lane is where its route pose lands
        if _relative_to(holder) is not None:
            continue  # placed against an entity as it fires
        out.error(
            slot.key,
            f"{field_spec.label} is required: pick a lanelet ({spec.title}).",
            slot.owner_id,
        )


def _check_derived_slot(out: _Collector, slot: LaneletSlot, *, searched: bool) -> None:
    """Check a lanelet worked out from the sweep's pick.

    It follows the search, so it needs one to follow; and like a searched slot
    it keeps a default for a run that does not sweep.
    """
    _check_binding(
        out,
        f"{slot.key}.binding",
        slot.choice.binding,
        "lanelet",
        slot.owner_id,
    )
    if not searched:
        out.error(
            f"{slot.key}.binding",
            f"{slot.label} is derived from the searched lanelet, but nothing is "
            "searched for. Search for a lanelet, or pin this one.",
            slot.owner_id,
        )
    if slot.lanelet_id <= 0:
        out.warn(
            f"{slot.key}.lanelet_id",
            f"No default lanelet for {slot.label}: a run that does not sweep "
            "has nothing to fall back to.",
            slot.owner_id,
        )


def _check_sweep_shape(out: _Collector, document: ScenarioDocument) -> None:
    """Check the document against the lanelet-constraint sweeper's limits.

    The sweeper enumerates one target key per run, so a scenario can search for
    one lanelet -- whichever slot names it -- and only the searched entity's
    spawn offset can be derived from a binding.  Both are warnings rather than
    errors: the scenario still runs, it just runs with everything else pinned to
    its default.
    """
    searched = document.searched_lanelet_slots()
    for slot in searched[1:]:
        out.warn(
            slot.key,
            "The sweeper searches one lanelet per run; "
            f"{searched[0].label} is used and {slot.label} keeps its default.",
            slot.owner_id,
        )

    swept = searched[0] if searched else None
    swept_spawn = (
        swept.owner_id if swept is not None and swept.field == "spawn" else None
    )
    for entity in document.entities:
        if entity.spawn.s.mode != "derived":
            continue
        if entity.id != swept_spawn:
            out.warn(
                f"entities[{document.entities.index(entity)}].spawn.s",
                f"A derived offset only resolves for the searched spawn; "
                f"{entity.id!r} keeps its fixed value of {entity.spawn.s.value}.",
                entity.id,
            )


def _check_signal_controllers(out: _Collector, document: ScenarioDocument) -> None:
    """Check the map's signal groups, the cycles run on them, and every use.

    A phase table is the one part of a scenario whose mistakes are invisible at
    runtime: a misspelt phase name leaves the junction cycling normally, and a
    scenario that waits for that phase simply never fires.  So the names are
    checked against each other here, while the document is being written,
    rather than discovered as a run that timed out for no stated reason.

    The groups and the controllers are checked by
    :func:`~.signal_checks.check_signal_table` (#2364), over plain copies of
    the document's models, and its findings reported in the order it found
    them; the actions and conditions naming a controller and a phase are
    checked here, against the controllers it resolved the names to.
    """
    declared = document.map.traffic_signal_controllers
    checked = check_signal_table(
        [
            SignalGroup(
                name=group.name,
                regulatory_element_ids=list(group.lanelet2_regulatory_element_ids),
                conflicts_with=[str(other) for other in group.conflicts_with],
            )
            for group in document.map.signal_groups
        ],
        [
            SignalController(
                name=controller.name,
                phases=[
                    SignalPhase(
                        name=phase.name,
                        duration_seconds=phase.duration_seconds,
                        states=[
                            SignalState(
                                group=entry.group,
                                regulatory_element_id=entry.lanelet2_regulatory_element_id,
                                state=str(entry.state),
                            )
                            for entry in phase.states
                        ],
                    )
                    for phase in controller.phases
                ],
                delay_seconds=controller.delay_seconds,
                reference=controller.reference,
            )
            for controller in declared
        ],
        list(SIGNAL_STATE_NAMES),
    )
    for severity, path, message in checked.issues:
        if severity == "error":
            out.error(path, message)
        else:
            out.warn(path, message)
    by_name: dict[str, Any] = {
        name: declared[index] for name, index in checked.controller_index.items()
    }
    _check_signal_uses(out, document, by_name)
    _check_signal_cards_on_controlled_lights(out, document)


def _check_signal_cards_on_controlled_lights(
    out: _Collector, document: ScenarioDocument
) -> None:
    """Warn about an init or untriggered light card a controller overrides.

    A signal controller shows its first phase from the init phase -- phase 0,
    or the phase an init-phase *Set Junction Phase* card jumped it to -- and
    sets every light a phase names at each phase change.  A
    ``traffic_signal`` card that runs before the run's first phase change --
    in the init phase, or with no trigger -- on one of those lights therefore
    shows over that first phase only until it ends (or, for a controller with
    a delay, until the controller starts: its delay, or the run's first tick
    when an init-phase card jumped it), which an author who wrote it rarely
    means.  A warning, not an error: a scenario may
    want exactly that, a light out of step until the cycle catches it up.

    Cards with ``target: ids`` are judged by their ids, and ``target: all``
    whenever a controller drives a light at all; ``target: route`` finds its
    lights on the run's map when it fires, so it is not judged here.
    """
    members: dict[str, list[int]] = {}
    for declared in document.map.signal_groups:
        members[declared.name] = [
            int(i) for i in declared.lanelet2_regulatory_element_ids
        ]
    drivers: dict[int, list[str]] = {}
    for controller in document.map.traffic_signal_controllers:
        for phase in controller.phases:
            for entry in phase.states:
                group = (entry.group or "").strip()
                if group:
                    ids = members.get(group, [])
                elif entry.lanelet2_regulatory_element_id is not None:
                    ids = [int(entry.lanelet2_regulatory_element_id)]
                else:
                    ids = []
                for signal in ids:
                    names = drivers.setdefault(signal, [])
                    if controller.name not in names:
                        names.append(controller.name)
    if not drivers:
        return

    for index, action in enumerate(document.actions):
        if action.type != "traffic_signal":
            continue
        if action.phase != "init" and action.trigger is not None:
            continue
        target = _value(action, "target")
        if target == "all":
            hit = sorted(drivers)
        elif target == "ids":
            raw = action.params.get("lanelet2_traffic_light_ids")
            if not isinstance(raw, (list, tuple)) or not _is_int_list(raw):
                continue  # reported against the field
            hit = sorted({int(str(v).strip()) for v in raw} & drivers.keys())
        else:
            continue
        if not hit:
            continue
        controllers: list[str] = []
        for signal in hit:
            for name in drivers[signal]:
                if name not in controllers:
                    controllers.append(name)
        when = (
            "in the initialization phase"
            if action.phase == "init"
            else "with no trigger, on the first tick"
        )
        out.warn(
            f"actions[{index}].lanelet2_traffic_light_ids"
            if target == "ids"
            else f"actions[{index}].target",
            f"{action.title or action.type!r} sets {when} "
            f"regulatory element(s) {', '.join(str(i) for i in hit)}, which "
            f"signal controller(s) {', '.join(repr(n) for n in controllers)} "
            "drive: the state lasts only until that controller's next phase "
            "change (or, for one with a start delay, until it starts -- on "
            "the run's first tick if an init-phase card jumped it), when "
            "its phase sets every light it names. Leave those "
            "lights to the controller (jump it to a phase with a Set Junction "
            "Phase card), or trigger the card later.",
            action.id,
        )


def _check_signal_uses(
    out: _Collector, document: ScenarioDocument, by_name: "dict[str, Any]"
) -> None:
    """Every action and condition naming a controller and phase must resolve."""
    for path, node in signal_controller_nodes(document):
        controller_name = str(node.params.get("controller") or "").strip()
        phase_name = str(node.params.get("signal_phase") or "").strip()
        controller = by_name.get(controller_name)
        if controller is None:
            out.error(
                f"{path}.controller",
                f"No signal controller named {controller_name!r} is declared "
                "under map.traffic_signal_controllers."
                if controller_name
                else "This card needs the name of a signal controller.",
                node.id,
            )
            continue
        if not phase_name:
            out.error(
                f"{path}.signal_phase",
                "This card needs the name of a signal phase.",
                node.id,
            )
            continue
        if phase_name not in {p.name for p in controller.phases}:
            out.error(
                f"{path}.signal_phase",
                f"Signal controller {controller_name!r} has no phase named "
                f"{phase_name!r}; it has "
                + (
                    ", ".join(repr(p.name) for p in controller.phases)
                    or "no phases at all"
                ),
                node.id,
            )
    for index, action in enumerate(document.actions):
        if action.type != "replay_traffic":
            continue
        name = str(action.params.get("signal_controller") or "").strip()
        if name and name not in by_name:
            out.error(
                f"actions[{index}].signal_controller",
                f"No signal controller named {name!r} is declared "
                "under map.traffic_signal_controllers.",
                action.id,
            )


def signal_controller_nodes(
    document: ScenarioDocument,
) -> "list[tuple[str, Any]]":
    """Every action and condition in *document* of the controller type.

    Conditions are reached wherever they are written -- a trigger, a nested
    composition, an assertion, a selector's ``where`` -- because a phase
    name is just as wrong in each.
    """
    found: "list[tuple[str, Any]]" = []

    def walk_condition(path: str, node: ConditionNode) -> None:
        if node.type == "traffic_signal_controller":
            found.append((path, node))
        for index, child in enumerate(node.children):
            walk_condition(f"{path}.children[{index}]", child)

    for index, action in enumerate(document.actions):
        path = f"actions[{index}]"
        if action.type == "traffic_signal_controller":
            found.append((path, action))
        if action.trigger is not None:
            walk_condition(f"{path}.trigger", action.trigger)
        for gate_index, gate in enumerate(action.advance_conditions):
            walk_condition(
                f"{path}.advance_conditions[{gate_index}].condition", gate.condition
            )

    for verdict, conditions in document.assertions.by_verdict():
        for index, condition in enumerate(conditions):
            walk_condition(f"assertions.{verdict}[{index}]", condition)
    for index, selector in enumerate(document.selectors):
        if selector.where is not None:
            walk_condition(f"selectors[{index}].where", selector.where)

    return found
