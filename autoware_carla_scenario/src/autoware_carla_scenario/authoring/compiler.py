"""Compile a :class:`ScenarioDocument` down to the existing runtime primitives.

The pipeline is::

    ScenarioDocument -> compile_document -> BaseAction / BaseCondition -> BaseScenario

and it is deliberately split in two halves:

* **Compilation** (this module) resolves entity ids to CARLA role names, checks
  every node against its metadata spec, and coerces form strings into typed
  parameters.  It imports neither CARLA nor lanelet2, so a document can be
  compiled -- and a scenario package's tests can prove it compiles -- on a
  machine with no simulator.
* **Instantiation** (:mod:`autoware_carla_scenario.authoring.builders`) turns
  the compiled plan into live ``BaseAction`` / ``BaseCondition`` objects.  That
  half needs CARLA and only runs inside
  :meth:`~autoware_carla_scenario.declarative.DeclarativeScenario.setup`.

There is no editor-only runtime: every builder returns a class that already
existed in the framework.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import ValidationError

from ..constants import EGO_ROLE_NAME
from ..entity_role import EntityRole
from .models import (
    PROP_KINDS,
    ActionNode,
    ConditionNode,
    Entity,
    KindChoice,
    SELECTOR_CANDIDATE,
    EntitySelector,
    ScenarioDocument,
    SelectorPick,
    action_entity,
)
from ..entity_role import SELECTOR_ROLE_PREFIX
from .registry import (
    INT_KINDS,
    INT_LIST_KINDS,
    ActionSpec,
    ConditionSpec,
    FieldSpec,
    field_holders,
    get_action_spec,
    get_condition_spec,
    read_bool,
)
from ..trajectory.authoring import (
    parse_relative_vertices,
    parse_route_vertices,
    parse_vertices,
)
from .parameters import (
    document_expression_sites,
    has_expression,
    kind_choice_indices,
    parameter_values,
    resolve_document,
)
from .validator import Issue, resolution_issues, validate_document

__all__ = [
    "BuildContext",
    "CompilationError",
    "CompiledAction",
    "CompiledCondition",
    "CompiledScenario",
    "coerce_params",
    "compile_document",
]

#: Role name the framework reserves for the ego vehicle.  ``constants`` pulls in
#: only ``entity_role``, so taking it from there costs the editor nothing and
#: leaves one definition of the name.
EGO_ROLE = str(EGO_ROLE_NAME)

#: Field kinds that name a signal controller or one of its phases.
_SIGNAL_NAME_KINDS: tuple[str, ...] = ("signal_controller", "signal_phase")


class CompilationError(Exception):
    """Raised when a document cannot be compiled.

    Attributes:
        issues: The blocking :class:`~autoware_carla_scenario.authoring.validator.Issue`
            list, so callers can render the same detail the editor shows.
    """

    def __init__(self, issues: "tuple[Issue, ...]") -> None:
        detail = "; ".join(f"{i.path}: {i.message}" for i in issues)
        super().__init__(f"Scenario document is not valid: {detail}")
        self.issues = issues


# ---------------------------------------------------------------------------
# Parameter coercion
# ---------------------------------------------------------------------------


def _coerce_one(spec: FieldSpec, value: Any) -> Any:
    """Return *value* converted to the type *spec* describes."""
    if value is None or (isinstance(value, str) and not value.strip()):
        # The default stands in for the value and is coerced as one would be,
        # so a record list's default tuple reaches the builder as a list.
        if spec.default is None or spec.default == "":
            return spec.default
        value = spec.default

    if spec.kind in INT_KINDS:
        return int(str(value).strip())
    if spec.kind == "number":
        return float(str(value).strip())
    if spec.kind == "bool":
        # The validator refuses what read_bool cannot read, so a validated
        # document never raises here; an unvalidated one does, rather than
        # turning a misspelling into False (#1459).
        flag = read_bool(value)
        if flag is None:
            raise ValueError(f"{spec.label} must be true or false, got {value!r}")
        return flag
    if spec.kind == "entity_list":
        return [str(v) for v in value]
    if spec.kind in (*INT_LIST_KINDS, "int_list_or_ref"):
        if isinstance(value, str):
            # A reference such as ${map.no_3d_model_lanelet_ids} passes through
            # untouched; the sweep YAML resolves it.
            return value
        return [int(str(v).strip()) for v in value]
    if spec.kind == "trajectory":
        # Text or rows, as a hand-edited document may hold either: rows here.
        return [list(row) for row in parse_vertices(value)]
    if spec.kind == "relative_lane_trajectory":
        return [list(row) for row in parse_relative_vertices(value)]
    if spec.kind == "route_trajectory":
        return parse_route_vertices(value)
    if spec.kind == "record_list":
        return [coerce_params(spec.item_fields, row) for row in value]
    if spec.kind == "record":
        return coerce_params(spec.item_fields, dict(value))
    if spec.kind in _SIGNAL_NAME_KINDS:
        # Matched exactly at runtime, and compared stripped by the validator
        # and by the signal models' own names, so a stray space must not
        # survive to the lookup (issue #1457).
        return str(value).strip()
    return value


def coerce_params(
    fields: "tuple[FieldSpec, ...]", params: dict[str, Any]
) -> dict[str, Any]:
    """Return *params* with every known field converted to its declared type.

    Unknown keys are dropped: form posts and hand-edited YAML both go through
    here, and a stale key must not reach a constructor as a surprise keyword.
    """
    return {spec.name: _coerce_one(spec, params.get(spec.name)) for spec in fields}


# ---------------------------------------------------------------------------
# Compiled plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledCondition:
    """A validated condition node with its spec, typed params and children."""

    spec: ConditionSpec
    node: ConditionNode
    params: dict[str, Any]
    children: "tuple[CompiledCondition, ...]" = ()

    @property
    def label(self) -> str:
        """Stable, human-readable label handed to the runtime condition."""
        return f"{self.spec.type_id}:{self.node.id}"


@dataclass(frozen=True)
class CompiledAction:
    """A validated action node with its spec, typed params and trigger."""

    spec: ActionSpec
    node: ActionNode
    params: dict[str, Any]
    actor_role: Optional[str]
    trigger: Optional[CompiledCondition] = None
    #: The ``static.prop.*`` blueprint of the actor when it is a prop entity
    #: (:data:`~.models.PROP_KINDS`), which a Spawn or a Despawn card puts in
    #: or takes away as a prop; ``None`` for a road user or no actor.
    actor_prop: Optional[str] = None
    #: Waypoint conditions as ``(vertex index from 0, condition)``, in vertex
    #: order.  The document counts vertices from 1; this is where that ends.
    advance_conditions: "tuple[tuple[int, CompiledCondition], ...]" = ()

    @property
    def label(self) -> str:
        """Stable, human-readable label handed to the runtime action."""
        return self.node.title or f"{self.spec.type_id}:{self.node.id}"


@dataclass(frozen=True)
class CompiledCandidate:
    """One entity an :class:`~.models.EntitySelector` may pick, with its
    ``where`` tree compiled for it (``$candidate`` read as its id); ``None``
    with no tree."""

    entity_id: str
    role: str
    where: Optional[CompiledCondition] = None


@dataclass(frozen=True)
class CompiledSelector:
    """An entity selector, resolved: the role name the fields that name it
    hold (:func:`selector_role`), its candidates and its pick, whose ``of``
    is a role name."""

    id: str
    role: str
    candidates: "tuple[CompiledCandidate, ...]"
    pick: SelectorPick
    of_role: Optional[str] = None


def selector_role(selector_id: str) -> str:
    """The role name the fields naming selector *selector_id* hold."""
    return f"{SELECTOR_ROLE_PREFIX}{selector_id}"


@dataclass(frozen=True)
class CompiledScenario:
    """The document, resolved and type-checked, ready to be instantiated.

    Attributes:
        document: The source document (kept for spawn data and map paths).
        roles: Entity id -> CARLA ``role_name``.
        actions: Compiled actions in document order.
        pass_conditions: Compiled PASS assertions.
        fail_conditions: Compiled FAIL assertions.
        invalid_conditions: Compiled INVALID assertions: a run one of them
            holds in did not test the scenario.
        warnings: The validator's warnings about the document (advisory; an
            error would have stopped compilation).
        disabled_entities: The ids of the entities this case leaves out
            (``enabled`` false): not spawned, their actions not built.  Each
            keeps its role in :attr:`roles`, so the other entities' roles are
            the same in every case, and a condition naming it watches a role
            no actor has.
        disabled_actions: The ids of the actions this case leaves out: those
            ``enabled`` false and those of a disabled entity.  None is in
            :attr:`actions`.
    """

    document: ScenarioDocument
    roles: dict[str, str]
    actions: "tuple[CompiledAction, ...]" = ()
    pass_conditions: "tuple[CompiledCondition, ...]" = ()
    fail_conditions: "tuple[CompiledCondition, ...]" = ()
    invalid_conditions: "tuple[CompiledCondition, ...]" = ()
    warnings: "tuple[Issue, ...]" = field(default=())
    disabled_entities: "tuple[str, ...]" = ()
    disabled_actions: "tuple[str, ...]" = ()
    #: The document's entity selectors, in document order.
    selectors: "tuple[CompiledSelector, ...]" = ()

    # -- entity helpers -------------------------------------------------

    @property
    def ego(self) -> Entity:
        """The ego entity (guaranteed present by validation)."""
        ego = self.document.ego
        assert ego is not None  # noqa: S101 -- validate_document enforces this
        return ego

    @property
    def npcs(self) -> list[Entity]:
        """Every non-ego entity this case spawns, in document order: a
        disabled one (:attr:`disabled_entities`) left out."""
        return [
            e
            for e in self.document.entities
            if e.kind != "ego" and e.id not in self.disabled_entities
        ]

    def role_of(self, entity_id: str) -> str:
        """Return the CARLA ``role_name`` assigned to *entity_id*."""
        return self.roles[entity_id]


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------


def _assign_roles(document: ScenarioDocument) -> dict[str, str]:
    """Map entity ids onto CARLA role names (``Ego`` plus ``npc1``, ``npc2``...)."""
    roles: dict[str, str] = {}
    npc_index = 0
    for entity in document.entities:
        if entity.kind == "ego":
            roles[entity.id] = EGO_ROLE
        else:
            npc_index += 1
            # Through EntityRole, so the one place that validates a role name
            # sees it -- the spawner reads these back rather than re-deriving.
            roles[entity.id] = str(EntityRole.npc(npc_index))
    return roles


def _resolve_entity_refs(
    fields: "tuple[FieldSpec, ...]", params: dict[str, Any], roles: dict[str, str]
) -> dict[str, Any]:
    """*params* with every ``entity`` field's id replaced by its role name.

    Entity references are resolved here so that no builder -- and no runtime
    object -- has to know about document ids.
    """
    for field_spec, holder in field_holders(fields, params):
        if field_spec.kind == "entity":
            entity_id = holder.get(field_spec.name)
            if entity_id is not None:
                holder[field_spec.name] = roles[str(entity_id)]
        elif field_spec.kind == "entity_list":
            holder[field_spec.name] = [
                roles[str(entity_id)] for entity_id in holder.get(field_spec.name) or ()
            ]
        elif field_spec.kind == "route_trajectory":
            # A route vertex's ``ref``: whose box its gap is measured from.
            for row in holder.get(field_spec.name) or ():
                if isinstance(row, dict) and row.get("ref") is not None:
                    row["ref"] = roles[str(row["ref"])]
    return params


def _compile_condition(node: ConditionNode, roles: dict[str, str]) -> CompiledCondition:
    """Compile one condition subtree (already validated)."""
    spec = get_condition_spec(node.type)
    assert spec is not None  # noqa: S101 -- validate_document enforces this
    params = _resolve_entity_refs(
        spec.fields, coerce_params(spec.fields, node.params), roles
    )
    children = tuple(_compile_condition(c, roles) for c in node.children)
    return CompiledCondition(spec=spec, node=node, params=params, children=children)


def _compile_action(
    node: ActionNode, roles: dict[str, str], props: Mapping[str, str]
) -> CompiledAction:
    """Compile one action (already validated); *props* is each prop entity's
    blueprint, by its id."""
    spec = get_action_spec(node.type)
    assert spec is not None  # noqa: S101 -- validate_document enforces this
    params = _resolve_entity_refs(
        spec.fields, coerce_params(spec.fields, node.params), roles
    )
    # An environment action's actor is never read (#3473): it is the world's,
    # so it is logged on the world rather than on the entity it names.
    owner = action_entity(node)
    actor_role = roles.get(owner) if owner is not None else None
    trigger = _compile_condition(node.trigger, roles) if node.trigger else None
    advance = tuple(
        (gate.vertex - 1, _compile_condition(gate.condition, roles))
        for gate in sorted(node.advance_conditions, key=lambda g: g.vertex)
    )
    return CompiledAction(
        spec=spec,
        node=node,
        params=params,
        actor_role=actor_role,
        trigger=trigger,
        advance_conditions=advance,
        actor_prop=props.get(owner) if owner is not None else None,
    )


def compile_document(
    document: ScenarioDocument,
    *,
    params: Optional[Mapping[str, Any]] = None,
) -> CompiledScenario:
    """Validate and compile *document*.

    A document with parameters, a sweep or expressions (``${...}``) is
    validated as written -- at every point of its grid --, then compiled as
    the concrete scenario it is with *params* (``scenario.params``: name ->
    value, ``None`` leaving the default; what a case of its sweep sets)
    (:func:`~.parameters.resolve_document`): every expression is replaced by
    its number before any builder sees it.  The compiled scenario's
    :attr:`CompiledScenario.document` is that concrete one.

    An action or a non-ego entity whose ``enabled`` is false for the case is
    left out: the action is not compiled (nor is any action of a disabled
    entity), and the entity is not among :attr:`CompiledScenario.npcs`.
    Both stay in the document, and are listed in
    :attr:`CompiledScenario.disabled_actions` and
    :attr:`CompiledScenario.disabled_entities`.

    Args:
        document: The scenario IR to compile.
        params: Parameter name -> value, in place of its default.

    Returns:
        A :class:`CompiledScenario` whose nodes are guaranteed well-formed.

    Raises:
        CompilationError: If validation reported any error, or a value of
            *params* is one a field refuses (a negative size).
        ValueError: If *params* names no parameter or holds no finite number
            (:func:`~.parameters.parameter_values`).
    """
    report = validate_document(document)
    if not report.ok:
        raise CompilationError(report.errors)
    if document.parameters or document.sweep is not None or params:
        try:
            resolved = resolve_document(document, params)
        except ValidationError as exc:
            # An override's value its field refuses (a negative size).
            taken = kind_choice_indices(
                document, parameter_values(document, params), strict=False
            )
            raise CompilationError(resolution_issues(exc, taken)) from exc
        # Validated at the defaults, at each grid point and at each drawn
        # parameter's draw points; an override's value may still make
        # another scenario, which is checked as one -- as the validator
        # checks each case, a card the case leaves out on an entity whose
        # kind it chooses not held to that kind (#3854).
        chosen_kinds = frozenset(
            entity.id
            for entity in document.entities
            if isinstance(entity.kind, KindChoice)
        )
        document = resolved
        concrete = validate_document(document, chosen_kinds=chosen_kinds)
        if not concrete.ok:
            raise CompilationError(concrete.errors)
    elif any(has_expression(value) for _, value in document_expression_sites(document)):
        document = resolve_document(document)

    roles = _assign_roles(document)
    disabled_entities = document.disabled_entity_ids()
    # What an entity field may name: an entity, or a selector.  The entities'
    # map stays what CompiledScenario.roles says it is.
    named = dict(roles)
    named.update({s.id: selector_role(s.id) for s in document.selectors})
    selectors = tuple(
        _compile_selector(s, document, roles, named, disabled_entities)
        for s in document.selectors
    )
    roles_for_entities = roles
    roles = named
    props = {
        e.id: e.blueprint for e in document.entities if e.concrete_kind in PROP_KINDS
    }
    disabled_actions = document.disabled_action_ids()
    return CompiledScenario(
        document=document,
        roles=roles_for_entities,
        selectors=selectors,
        actions=tuple(
            _compile_action(a, roles, props)
            for a in document.actions
            if a.id not in disabled_actions
        ),
        pass_conditions=tuple(
            _compile_condition(c, roles) for c in document.assertions.pass_conditions
        ),
        fail_conditions=tuple(
            _compile_condition(c, roles) for c in document.assertions.fail_conditions
        ),
        invalid_conditions=tuple(
            _compile_condition(c, roles) for c in document.assertions.invalid_conditions
        ),
        warnings=report.warnings,
        disabled_entities=disabled_entities,
        disabled_actions=disabled_actions,
    )


def _with_candidate(node: ConditionNode, entity_id: str) -> ConditionNode:
    """*node* with every parameter holding ``$candidate`` holding
    *entity_id*, its children too: the ``where`` tree for one candidate."""

    def swap(value: Any) -> Any:
        if value == SELECTOR_CANDIDATE:
            return entity_id
        if isinstance(value, dict):
            return {k: swap(v) for k, v in value.items()}
        if isinstance(value, list):
            return [swap(v) for v in value]
        return value

    return node.model_copy(
        update={
            "id": f"{node.id}_{entity_id}",
            "params": swap(dict(node.params)),
            "children": [_with_candidate(c, entity_id) for c in node.children],
        }
    )


def _compile_selector(
    selector: EntitySelector,
    document: ScenarioDocument,
    roles: dict[str, str],
    named: dict[str, str],
    disabled: "tuple[str, ...]",
) -> CompiledSelector:
    """*selector* resolved: a candidate for each entity of its kinds this
    case spawns, the one its pick measures from aside."""
    of = selector.pick.of
    candidates = []
    for entity in document.entities:
        if entity.id in disabled or entity.id == of:
            continue
        if entity.concrete_kind not in selector.kinds:
            continue
        where = (
            _compile_condition(_with_candidate(selector.where, entity.id), named)
            if selector.where is not None
            else None
        )
        candidates.append(CompiledCandidate(entity.id, roles[entity.id], where))
    return CompiledSelector(
        id=selector.id,
        role=selector_role(selector.id),
        candidates=tuple(candidates),
        pick=selector.pick,
        of_role=roles[of] if of is not None else None,
    )


# ---------------------------------------------------------------------------
# Instantiation context
# ---------------------------------------------------------------------------


@dataclass
class BuildContext:
    """Everything a builder needs from the live scenario."""

    scenario: Any
    #: Action id -> live action, filled in as each one is instantiated.  An
    #: ``action_completed`` condition keeps this mapping rather than an action,
    #: so a trigger may name an action that is built after it.
    #:
    #: Keyword-only, because two fields were removed from between it and
    #: ``scenario``: a stale positional ``BuildContext(scenario, client)`` would
    #: otherwise bind that client here and fail much later, when a builder
    #: looked up an action in it.  This way it is a ``TypeError`` at the call.
    actions: dict[str, Any] = field(default_factory=dict, kw_only=True)
