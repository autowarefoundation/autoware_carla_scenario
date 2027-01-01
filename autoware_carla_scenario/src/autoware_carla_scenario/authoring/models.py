"""Scenario IR -- the canonical representation edited by the Scenario Editor.

The editor never edits Python.  It edits a :class:`ScenarioDocument`, a
declarative, serialisable description of a scenario that
:mod:`autoware_carla_scenario.authoring.compiler` turns into the *existing*
runtime primitives (``BaseAction`` / ``BaseCondition`` / ``BaseScenario``).

Two rules shape the model:

* **Semantics and layout are separate.**  Everything under :attr:`ScenarioDocument.ui`
  is presentation only -- ``column_hint`` and ``actor_order`` never reach the
  runtime.  Deleting the whole ``ui`` block must not change what the scenario does.
* **Primitives are named, not modelled.**  Actions, conditions, spawn constraints
  and bindings are stored as a ``type`` string plus a free-form ``params`` mapping,
  and are given meaning by the metadata in
  :mod:`autoware_carla_scenario.authoring.registry`.  Adding a primitive is a
  Python-side change; neither this module nor the HTML templates need to know
  about it.

This module deliberately has **no** CARLA or lanelet2 import, so a document can
be loaded, validated and compiled anywhere.
"""

from __future__ import annotations

import contextvars
import functools
import math
import re
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    Literal,
    NamedTuple,
    Optional,
    Union,
    cast,
    get_args,
)

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    ModelWrapValidatorHandler,
    Strict,
    Tag,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..scaffold.names import SCENARIO_NAME_PATTERN

# A placement's side: ``route.model.PLACEMENT_SIDES``, a ``Literal`` read by
# the static check, kept with the sides named by the traffic
# (``traffic_side``; test_route_traffic_names holds the two together).
from ..traffic_side import PlacementSide as PlacementSide
from .document_migrations import document_format, migrate_document, readable_format
from .parameters import is_expression

# An entity's default blueprints, the kind it acts as and its colours are
# authoring.entity_kinds', re-exported here.
from .entity_kinds import AUTO_MODEL as AUTO_MODEL
from .entity_kinds import BLUEPRINT_FAMILIES as BLUEPRINT_FAMILIES
from .entity_kinds import COLOR_KINDS as COLOR_KINDS
from .entity_kinds import DEFAULT_MODELS as DEFAULT_MODELS
from .entity_kinds import NAMED_COLORS as NAMED_COLORS
from .entity_kinds import PEDESTRIAN_AUTO_MODELS as PEDESTRIAN_AUTO_MODELS
from .entity_kinds import PROP_KINDS as PROP_KINDS
from .entity_kinds import SIZED_KINDS as SIZED_KINDS
from .entity_kinds import SPEED_KINDS as SPEED_KINDS
from .entity_kinds import actor_kind as actor_kind
from .entity_kinds import color_attribute as color_attribute
from .registry import FieldSpec, LaneletPlace, get_action_spec, read_bool

__all__ = [
    "ActionNode",
    "Assertions",
    "BindingRef",
    "ConditionNode",
    "ConstraintNode",
    "CountRange",
    "EgoDriver",
    "AUTO_MODEL",
    "GapRange",
    "KIND_MODEL_FIELDS",
    "PEDESTRIAN_AUTO_MODELS",
    "ChoosableKind",
    "Entity",
    "EntitySize",
    "SizeBounds",
    "SizeRange",
    "SpecifiedVehicle",
    "KindChoice",
    "KindOption",
    "ModelChoice",
    "PostureChoice",
    "DEFAULT_MODELS",
    "GATE_CRITERIA",
    "GateCoverageItem",
    "GateSpec",
    "EntityKind",
    "actor_kind",
    "GoalSpec",
    "JunctionPath",
    "KerbPass",
    "JunctionSegment",
    "LaneSegment",
    "LaneletChoice",
    "LaneletMode",
    "LaneletSlot",
    "MapRef",
    "LengthRange",
    "MAX_COLUMN_HINT",
    "RouteSearch",
    "RouteSegment",
    "RouteTimeout",
    "ScenarioDocument",
    "read_document",
    "SIGNAL_STATE_NAMES",
    "SignalControllerRef",
    "SignalGroupRef",
    "SignalPhaseRef",
    "SignalStateRef",
    "SpawnMode",
    "SpawnSpec",
    "SpeedRange",
    "SValue",
    "ActionPhaseName",
    "TICK_PHASES",
    "ACTION_PHASE_VALUES",
    "as_action_phase",
    "UiLayout",
    "UiNode",
    "VertexCondition",
    "DOCUMENT_FORMAT_VERSION",
    "DocumentParameter",
    "DocumentSweep",
    "NumberOrExpression",
    "FlagOrExpression",
    "NAMED_COLORS",
    "COLOR_KINDS",
    "BLUEPRINT_FAMILIES",
    "PROP_KINDS",
    "SIZED_KINDS",
    "SPEED_KINDS",
    "can_be_disabled",
    "color_attribute",
    "derived_object_id",
    "new_object_id",
]

#: Bumped whenever the on-disk shape of a document changes incompatibly, with
#: a migration from the previous format (:mod:`.document_migrations`).
DOCUMENT_FORMAT_VERSION = 1

EntityKind = Literal["ego", "vehicle", "motorcycle", "bicycle", "pedestrian", "prop"]
#: The kinds a :class:`KindChoice` chooses among: every kind but the ego's,
#: which every run has as itself.
ChoosableKind = Literal["vehicle", "motorcycle", "bicycle", "pedestrian", "prop"]
#: Which stack drives the ego, rendered as the framework's ``ego.entity`` key.
#:
#: ``autopilot`` is CARLA's TrafficManager, which is driven for the ego and
#: reads no goal.  ``autoware`` is the closed loop: Autoware localizes at the
#: spawn, plans a route to the goal and only then engages, so a goal is required
#: of it and of nothing else.  (The framework's other values, ``carla_driver``
#: and ``ros2``, need a ``driver`` or ``ros2`` config group the editor does not
#: author; a run can still select them from the command line.)
EgoDriver = Literal["autopilot", "autoware"]
#: How a lanelet-valued slot gets its lanelet.
#:
#: ``fixed`` pins the id the document carries.  ``constraint_search`` states a
#: property of the lanelet instead and leaves finding it to the existing
#: lanelet-constraint sweeper, which runs the scenario once per match.
#: ``derived`` follows that search: a binding works the lanelet out from the
#: one the sweep picked -- the lane beside it, the lanelet after it, the pick
#: itself.  The choice is the same wherever a lanelet is named -- a spawn, a
#: goal, the lanelet a condition watches -- so it is one type rather than one
#: per site.
LaneletMode = Literal["fixed", "constraint_search", "derived"]
#: The spawn's own name for :data:`LaneletMode`, kept because documents,
#: forms and tests spell the spawn's mode with it.
SpawnMode = LaneletMode
#: When in a run an action is performed.  ``init`` is the scenario's
#: initialization phase -- from the ego spawning until it reports ready -- which
#: is a phase and not a tick: the clock has not started and no condition has been
#: evaluated.  The other two are positions within a tick of the running loop.
#:
#: The distinction is not cosmetic.  The runner waits for the ego to be ready
#: *before* the loop starts, so anything the ego needs in order to become ready
#: -- a goal, above all -- has to happen in ``init``; delivered from inside the
#: loop it would never arrive.
ActionPhaseName = Literal["init", "pre_tick", "post_tick"]

#: Phases that are a position within a tick, as opposed to the phase before the
#: loop.  The runtime ``TickTiming`` enum has members for exactly these.
TICK_PHASES: frozenset[str] = frozenset({"pre_tick", "post_tick"})

#: Read off the Literal, so the values and the type cannot drift apart.
ACTION_PHASE_VALUES: tuple[ActionPhaseName, ...] = get_args(ActionPhaseName)


def as_action_phase(value: object) -> Optional[ActionPhaseName]:
    """Return *value* as a phase name, or ``None`` if it does not name one.

    The one place a phase arriving from outside -- a form field, a hand-edited
    document -- is checked, so a caller cannot accept a phase the IR does not
    have by forgetting to compare against the same list.
    """
    return cast(ActionPhaseName, value) if value in ACTION_PHASE_VALUES else None


#: The rule ``scenario-new`` holds a scenario name to (#1858), so an id is
#: one Hydra's override grammar can select (``scenario=<id>``).
_ID_PATTERN = re.compile(SCENARIO_NAME_PATTERN)


def new_object_id(prefix: str) -> str:
    """Return a short, unique, identifier-safe object id with *prefix*.

    Random: what a node built in code gets when it is given no id (the editor
    and the builders make a new node so).  A node *read* without one gets
    :func:`derived_object_id` instead, by its place in the document
    (:class:`ScenarioDocument`), so one file reads the same every time.
    """
    import uuid  # noqa: PLC0415

    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def derived_object_id(prefix: str, path: str, attempt: int = 0) -> str:
    """Return the id a node read without one at *path* gets: shaped as
    :func:`new_object_id`'s, the hash of its place in the document.

    *attempt* draws another one, for an id another node of the document has.
    """
    import hashlib  # noqa: PLC0415

    key = path if attempt == 0 else f"{path}#{attempt}"
    return f"{prefix}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8]}"


class _Node(BaseModel):
    """Base for every IR node.

    ``extra="forbid"`` makes a typo in a hand-edited YAML fail loudly rather
    than being silently dropped, and ``validate_assignment=True`` extends the
    same guarantee to the editor: a rejected value has to raise where it is
    assigned, not corrupt the draft and surface as a parse error the next time
    it is opened.

    ``ser_json_inf_nan="constants"`` keeps a non-finite number a float in
    ``model_dump(mode="json")`` -- which :meth:`ScenarioDocument.to_yaml_dict`
    writes -- where pydantic would write ``None``: the YAML holds ``.inf`` /
    ``.nan``, the validator still refuses the field once the document is read
    back, and a save cannot turn it into "not set", which the compiler fills
    with the spec's default (#2733).  Subclasses that set their own
    ``model_config`` inherit it: pydantic merges a subclass's config into its
    parent's.
    """

    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, ser_json_inf_nan="constants"
    )


def _refuse_bool(value: Any) -> Any:
    """Refuse ``true`` / ``false`` for a number, which pydantic reads as 1 / 0.

    The route search refuses them too (``route.model.parse_route_search``).
    """
    if isinstance(value, bool):
        raise ValueError("must be a number, not a boolean")
    return value


def _refuse_ego_u_turn(value: Any) -> Any:
    """Refuse ``u_turn`` for the ego's own way through a junction (#3608):
    another vehicle's path takes it (:class:`JunctionPath`), as the route
    search refuses it (``route.model.parse_route_search``)."""
    if value == "u_turn":
        raise ValueError(
            "the ego does not make a U-turn; u_turn is for another vehicle's "
            "path through the junction (paths: [{approach: ..., turn: u_turn}])"
        )
    return value


def _refuse_bool_items(value: Any) -> Any:
    """Refuse ``true`` / ``false`` among a list of numbers (ids), as
    :func:`_refuse_bool` does one (#2914)."""
    if isinstance(value, (list, tuple)):
        for item in value:
            _refuse_bool(item)
    return value


def _number_or_expression(value: Any) -> Any:
    """Keep a ``${expr}`` text as written; read any other text as a number.

    What a number field that may hold an expression takes
    (:data:`NumberOrExpression`): a document stores the expression as its
    author wrote it, and :func:`~.parameters.resolve_document` replaces it
    with its number when the scenario is compiled.  ``"30"`` is still the
    number 30, as it was when the field was a plain float; a word that is
    neither is refused as a float field refuses it, and so is a boolean,
    which pydantic would read as 1 / 0 (#2914).
    """
    _refuse_bool(value)
    if isinstance(value, str):
        if is_expression(value):
            return value.strip()
        try:
            return float(value.strip())
        except ValueError:
            # Not float()'s message, which echoes the whole text: pydantic
            # shows the input itself, cut short.
            raise ValueError(
                "Input should be a number, or an expression written ${...}"
            ) from None
    return value


#: A number, or an expression over the document's parameters written
#: ``${...}`` (``docs/logical_scenarios.md``, "Parameters and the grid").
NumberOrExpression = Annotated[
    Union[float, str], BeforeValidator(_number_or_expression)
]


def _flag_or_expression(value: Any) -> Any:
    """Keep a ``${expr}`` text as written; read any other value as a bool.

    What :data:`FlagOrExpression` takes: ``true`` / ``false`` (and the words
    :func:`~.registry.read_bool` reads, ``yes``, ``off``, ``1``...), or an
    expression over the document's parameters, which
    :func:`~.parameters.resolve_document` replaces with ``True`` where its
    value is not 0 and ``False`` where it is.
    """
    if isinstance(value, str) and is_expression(value):
        return value.strip()
    flag = read_bool(value)
    if flag is None:
        raise ValueError(
            "Input should be true or false, or an expression written ${...}"
        )
    return flag


#: A bool, or an expression over the document's parameters written
#: ``${...}`` that is true where its value is not 0: an action's or an
#: entity's ``enabled`` (``docs/logical_scenarios.md``, "Actions and entities
#: only some cases have").
FlagOrExpression = Annotated[Union[bool, str], BeforeValidator(_flag_or_expression)]


def can_be_disabled(value: "bool | str") -> bool:
    """Whether an ``enabled`` value may be false in some case: ``false``, or
    an expression (which some point of the grid may make 0)."""
    return value is not True


# ---------------------------------------------------------------------------
# Spawn
# ---------------------------------------------------------------------------


def _sweep_params(
    fields: Optional[tuple[FieldSpec, ...]], params: dict[str, Any]
) -> dict[str, Any]:
    """*params* as the sweeper takes them: filled and typed as the compiler
    would (#2281).

    A constraint's and a binding's parameters go to the sweep config -- the
    compiler's :func:`~autoware_carla_scenario.authoring.compiler.coerce_params`
    never sees them -- and the sweeper's own classes have defaults of their
    own (a turn direction of ``straight`` where the spec says ``left``) and
    take no number written as text.  So each field the spec knows is read
    here as the compiler reads an action's: an absent, blank or ``None`` one
    stands for its spec default (the one the validator and the inspector
    show), and a number, a whole number, a lanelet id or a list of them is
    converted to its type.  A bool is read as the validator reads it
    (:func:`~autoware_carla_scenario.authoring.registry.read_bool`): a ``no``
    or an ``off`` kept as text (a document reads them as text, #1946) would
    turn the flag on, as the sweeper reads a flag by its truth.

    A value that does not convert -- a misspelt flag, a word in a number
    field -- is left as written: the validator names it, and the sweeper
    refuses it.  So is a ``${...}`` reference, which Hydra resolves.

    Keys the spec does not know are dropped, as the validator warns they
    will be (#2579): the sweeper's ``parse_constraint`` and
    ``parse_binding`` refuse an unknown key, so a stale or misspelt one
    would break the sweep a validated document exports.  With no spec
    (*fields* ``None``, an unknown type the validator refuses) there is
    nothing to tell them by, and *params* are kept as written.
    """
    from .compiler import _coerce_one  # noqa: PLC0415 -- compiler imports models

    if fields is None:
        return dict(params)
    known = {spec.name for spec in fields}
    out = {key: value for key, value in params.items() if key in known}
    for spec in fields:
        value = out.get(spec.name)
        if value is None or (isinstance(value, str) and not value.strip()):
            if spec.default is None or spec.default == "":
                out.pop(spec.name, None)
                continue
            value = spec.default
        if isinstance(value, str) and "${" in value:
            out[spec.name] = value
            continue
        if spec.kind == "bool":
            flag = read_bool(value)
            out[spec.name] = value if flag is None else flag
            continue
        try:
            out[spec.name] = _coerce_one(spec, value)
        except (TypeError, ValueError):
            out[spec.name] = value
    return out


class ConstraintNode(_Node):
    """One node of a lanelet spawn-constraint tree.

    The shape mirrors the ``sweep.constraints`` YAML syntax consumed by
    :mod:`autoware_carla_scenario.sweeper.constraints` one-for-one, so
    :meth:`to_sweep_dict` is a pure re-shaping step -- the editor never gets
    its own constraint engine.

    Children always live in :attr:`constraints`, however many a type takes.
    The sweeper spells a unary ``not`` child as a singular ``constraint`` key,
    so that difference lives in :meth:`to_sweep_dict` alone rather than in a
    second field every walk, edit and validation would have to branch on.

    Attributes:
        type: Constraint ``type`` string (``has_adjacent``, ``and``, ``not``, ...).
        params: Leaf parameters (e.g. ``{"value": "left"}``).
        constraints: Child constraints, bounded by the type's
            :attr:`~autoware_carla_scenario.authoring.registry.ConstraintSpec.max_children`.
    """

    id: str = Field(default_factory=lambda: _default_id("c"))
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    constraints: list[ConstraintNode] = Field(default_factory=list)

    def to_sweep_dict(self) -> dict[str, Any]:
        """Return this subtree in ``sweep.constraints`` YAML form."""
        from .registry import get_constraint_spec

        spec = get_constraint_spec(self.type)
        out: dict[str, Any] = {"type": self.type}
        out.update(_sweep_params(spec.fields if spec else None, self.params))
        if not self.constraints:
            return out
        if spec is not None and spec.kind == "wrapper":
            out["constraint"] = self.constraints[0].to_sweep_dict()
        else:
            out["constraints"] = [c.to_sweep_dict() for c in self.constraints]
        return out

    def walk(self) -> "list[ConstraintNode]":
        """Return this node followed by every descendant, depth first."""
        found = [self]
        for child in self.constraints:
            found.extend(child.walk())
        return found

    def remove(self, node_id: str) -> bool:
        """Remove the descendant identified by *node_id*.  Returns success."""
        for index, child in enumerate(self.constraints):
            if child.id == node_id:
                del self.constraints[index]
                return True
            if child.remove(node_id):
                return True
        return False


class BindingRef(_Node):
    """Reference to a ``sweep.bindings`` entry that derives a value.

    Attributes:
        type: Binding ``type`` string (e.g. ``stop_line_offset``).
        params: Binding parameters (e.g. ``{"offset": 15.0}``).
    """

    type: str
    params: dict[str, Any] = Field(default_factory=dict)

    def to_sweep_dict(self) -> dict[str, Any]:
        """Return this binding in ``sweep.bindings`` YAML form.

        With the parameters its spec fixes, which the editor does not offer.
        """
        from .registry import get_binding_spec  # noqa: PLC0415

        spec = get_binding_spec(self.type)
        fixed = dict(spec.fixed) if spec else {}
        params = _sweep_params(spec.fields if spec else None, self.params)
        return {"type": self.type, **params, **fixed}


class SValue(_Node):
    """Longitudinal spawn offset, either given outright or derived from the map.

    ``mode="fixed"`` uses :attr:`value` verbatim -- a number, or an expression
    over the document's parameters, so a sweep can move a spawn along its
    lanelet.  ``mode="derived"`` hands the
    value to a :class:`BindingRef` (``sweep.bindings``), which resolves it
    per matched lanelet -- "15 m before the stop line" rather than "s = 12.5".
    :attr:`value` is still carried in derived mode: it is the concrete number
    written into the Hydra config as the starting point the sweeper overrides.
    """

    mode: Literal["fixed", "derived"] = "fixed"
    #: May be an expression over the document's parameters (``${spawn_s}``),
    #: replaced by its number per case as the initial speed's is.
    value: NumberOrExpression = 0.0
    binding: Optional[BindingRef] = None

    _not_a_bool = field_validator("value", mode="before")(_refuse_bool)


class LaneletChoice(_Node):
    """How one lanelet-valued slot gets its lanelet.

    ``mode="fixed"`` means the id stored beside this choice is the answer.
    ``mode="constraint_search"`` states what the lanelet has to *be* instead --
    a left-adjacent lane, one with a stop line, one at least 30 m long -- and
    leaves finding it to the existing lanelet-constraint sweeper, which runs
    the scenario once per matching lanelet with the id stored beside it as the
    default a non-swept run keeps.

    The pair is carried by everything that names a lanelet: an entity's spawn,
    the ego's goal, and every ``lanelet`` parameter of an action or a condition.
    They differ only in *where* the id lives -- which is what
    :class:`LaneletSlot` exists to paper over -- so anything reading a document
    for "what is searched here" reads this one class.
    """

    mode: LaneletMode = "fixed"
    constraints: list[ConstraintNode] = Field(default_factory=list)
    #: How a ``derived`` lanelet follows the pick -- a ``sweep.bindings`` entry
    #: that produces a lanelet.  Kept when the mode flips away, as the
    #: constraints are.
    binding: Optional[BindingRef] = None

    @property
    def searching(self) -> bool:
        """Whether the lanelet is left to the sweeper rather than pinned."""
        return self.mode == "constraint_search"

    @property
    def deriving(self) -> bool:
        """Whether the lanelet is worked out from the sweep's pick."""
        return self.mode == "derived"

    def sweep_constraint_dicts(self) -> list[dict[str, Any]]:
        """Return the constraint tree in ``sweep.constraints`` YAML form.

        Empty unless the slot is actually searched: a tree left behind by
        flipping back to Fixed is kept (so flipping forward again does not lose
        it) and must not reach the sweeper.
        """
        if not self.searching:
            return []
        return [c.to_sweep_dict() for c in self.constraints]


def _ensure_search(node: Any, field: str) -> LaneletChoice:
    """Return *node*'s stored choice for *field*, attaching a pinned one if absent.

    Attaching is deliberately not done on read: a document should carry a
    ``searches`` entry for a parameter someone has actually opened the question
    on, not one for every lanelet field every primitive happens to declare.
    """
    existing = node.searches.get(field)
    if existing is None:
        existing = LaneletChoice()
        node.searches[field] = existing
    return existing


class SpawnSpec(LaneletChoice):
    """Where an entity starts.

    ``mode="fixed"`` pins :attr:`lanelet_id`.  ``mode="constraint_search"``
    leaves the lanelet to the existing lanelet-constraint sweeper: the
    :attr:`constraints` tree is emitted as ``sweep.constraints`` and
    :attr:`lanelet_id` becomes the concrete default the sweep overrides.
    """

    lanelet_id: int = 0
    s: SValue = Field(default_factory=SValue)
    #: Lateral offset from the lanelet's centreline, positive to its left.
    #: Vehicles and pedestrians alike stand that far off it (a pedestrian at
    #: the kerb, say, or a vehicle parked to one side): a vehicle's snap to
    #: the road takes only its height from the ground, and a pedestrian is not
    #: snapped.
    t: float = 0.0
    #: Yaw relative to the lanelet's direction of travel, in radians, positive
    #: anticlockwise.  ``pi / 2`` faces across the lane from its right-hand edge.
    heading: float = 0.0
    #: Declare the entity without spawning it -- in the scenario, with no
    #: place and no actor in CARLA -- and let a *Spawn* card spawn it on its
    #: place, kept from its traffic backend's autopilot.  Only a
    #: Spawn card does: a *Set Goal* card routes an entity already in the
    #: scene, so trigger it on the Spawn card's action state (the validator
    #: warns about a hidden entity no Spawn card names).  What a road user a
    #: recording picks up late needs: placed where it first appears, it could
    #: collide at spawn with whatever stood there when the run began.  Never
    #: the ego, which the run is measured on from the first tick.
    hidden: bool = False

    _not_bools = field_validator("lanelet_id", "t", "heading", mode="before")(
        _refuse_bool
    )

    @property
    def heading_deg(self) -> float:
        """:attr:`heading` in degrees."""
        return math.degrees(self.heading)


class GoalSpec(LaneletChoice):
    """Where the ego is being sent.

    A goal is not something that happens during a run: Autoware localizes at
    the spawn pose, plans a route to the goal, and only then engages, so the
    goal is part of what it takes to *initialize* the ego.  That is why it sits
    on the entity next to its spawn -- both ends of the ego's run in one place
    -- rather than being an action performed at some point in the loop.

    It is rendered as the framework's own ``ego.goal_lanelet_id`` / ``ego.goal_s``
    keys and reaches the runtime on the ego's
    :class:`~autoware_carla_scenario.EgoConfig`.  An ``autoware`` ego is refused
    without one; an ego the TrafficManager drives may be given no destination at
    all, and then this is simply absent.

    A goal is a lanelet like any other, so it inherits the same choice a spawn
    has: it may be searched for, and then :attr:`lanelet_id` is the default the
    sweep overrides through ``ego.goal_lanelet_id``.
    """

    lanelet_id: int = 0
    s: float = 0.0

    _not_bools = field_validator("lanelet_id", "s", mode="before")(_refuse_bool)


def _require_expression(value: str) -> str:
    """Keep a text that is a ``${expr}``; refuse any other."""
    if not is_expression(value):
        raise ValueError("must be a number, or an expression written ${...}")
    return value.strip()


#: A text that is an expression over the document's parameters, ``${...}``.
ExpressionText = Annotated[str, Strict(), AfterValidator(_require_expression)]

#: A distance or a length that may be an expression: the number keeps its
#: bounds (checked as a float field checks them), an expression is checked
#: once it is evaluated, at each point of the document's grid (the validator).
NonNegativeNumberOrExpression = Annotated[
    Union[Annotated[float, Field(ge=0.0, allow_inf_nan=False)], ExpressionText],
    Field(union_mode="left_to_right"),
]
#: A signed distance (a ``ds``) that may be an expression.
FiniteNumberOrExpression = Annotated[
    Union[Annotated[float, Field(allow_inf_nan=False)], ExpressionText],
    Field(union_mode="left_to_right"),
]
PositiveNumberOrExpression = Annotated[
    Union[Annotated[float, Field(gt=0.0, allow_inf_nan=False)], ExpressionText],
    Field(union_mode="left_to_right"),
]


class SizeRange(_Node):
    """An inclusive range of metres a dimension of an entity's box is to lie
    in; an unset bound is open, and one of them is set.

    Either bound may be an expression over the document's parameters.  The
    upper bound is what the route search holds a road user to
    (``route.road_user_width_m``, a junction path's ``width_m``).
    """

    min: Optional[PositiveNumberOrExpression] = None
    max: Optional[PositiveNumberOrExpression] = None

    _not_bools = field_validator("min", "max", mode="before")(_refuse_bool)

    @model_validator(mode="after")
    def _one_bound(self) -> "SizeRange":
        if self.min is None and self.max is None:
            raise ValueError("a size range sets min, max or both")
        if (
            isinstance(self.min, float)
            and isinstance(self.max, float)
            and self.min > self.max
        ):
            raise ValueError(f"min {self.min:g} m is above max {self.max:g} m")
        return self

    @property
    def metres(self) -> tuple[Optional[float], Optional[float]]:
        """``(min, max)`` of a concrete document's range (``None`` open).

        Raises:
            ValueError: When either is still an expression.
        """
        if isinstance(self.min, str) or isinstance(self.max, str):
            raise ValueError(
                f"size range {self.min} to {self.max} holds an expression: "
                "resolve the document for a case first"
            )
        return self.min, self.max


#: A dimension of an entity's box: the size it is to be nearest, or the
#: range it is to lie in.
SizeDimension = Annotated[
    Union[
        Annotated[PositiveNumberOrExpression, Tag("size")],
        Annotated[SizeRange, Tag("range")],
    ],
    Discriminator(
        lambda value: "range" if isinstance(value, (Mapping, SizeRange)) else "size"
    ),
]


class SizeBounds(NamedTuple):
    """A concrete entity size, read for choosing a vehicle: for each of
    length, width and height, ``(target, low, high)`` -- the metres the box
    is to be nearest (``None``: none), and the range it must lie in (each
    ``None`` open)."""

    length: tuple[Optional[float], Optional[float], Optional[float]]
    width: tuple[Optional[float], Optional[float], Optional[float]]
    height: tuple[Optional[float], Optional[float], Optional[float]]

    @property
    def ranged(self) -> bool:
        """Whether any dimension is a range (a box must lie in it)."""
        return any(d[1] is not None or d[2] is not None for d in self)


class EntitySize(_Node):
    """The size of the box an entity is to fill, in metres.

    Each of length, width and height is a size (the box is to be nearest
    it) or a :class:`SizeRange` (the box must lie in it; it is to be nearest
    the range's middle, or its one bound).  Height is optional.  With a
    range, a ``vehicle_type: auto`` vehicle is one of the server's vehicles
    whose box lies in every range, and a server with none refuses the case
    (#4339).

    Any may be an expression over the document's parameters
    (``docs/logical_scenarios.md``, "A road user's model in each case"), so
    the cases of a sweep can give a ``vehicle_type: auto`` vehicle the size
    of a car in one case and of a bus in another.
    """

    length: SizeDimension
    width: SizeDimension
    height: Optional[SizeDimension] = None

    _not_bools = field_validator("length", "width", "height", mode="before")(
        _refuse_bool
    )

    @property
    def metres(self) -> tuple[float, float]:
        """``(length, width)`` of a concrete document's entity (one
        :func:`~.parameters.resolve_document` has given its numbers): a
        range's middle, or its one bound.

        Raises:
            ValueError: When either is still an expression.
        """
        bounds = self.bounds
        length, width = bounds.length[0], bounds.width[0]
        assert length is not None and width is not None
        return length, width

    @property
    def bounds(self) -> SizeBounds:
        """The concrete size as :class:`SizeBounds`.

        Raises:
            ValueError: When any is still an expression.
        """

        def read(
            value: Any,
        ) -> tuple[Optional[float], Optional[float], Optional[float]]:
            if value is None:
                return None, None, None
            if isinstance(value, SizeRange):
                low, high = value.metres
                if low is not None and high is not None:
                    return 0.5 * (low + high), low, high
                return (low if high is None else high), low, high
            if isinstance(value, str):
                raise ValueError(
                    f"size {self.length} x {self.width} holds an expression: "
                    "resolve the document for a case first"
                )
            return float(value), None, None

        return SizeBounds(read(self.length), read(self.width), read(self.height))

    @property
    def widest_m(self) -> Optional[float]:
        """The most a concrete entity's width may be: its range's ``max``, or
        its width; ``None`` for a range open above or an expression."""
        width: Any = self.width
        if isinstance(width, SizeRange):
            width = width.max
        return width if isinstance(width, float) else None


class SpecifiedVehicle(_Node):
    """The vehicle a scenario's specification says the ego is, in metres.

    A specification may give its ego's real size and how tight it turns (an
    L4 bus's ``vehicle_info``); the runtime drives whichever vehicle
    ``ego.vehicle_type`` names, which need not match it.  The document keeps
    the specified one, so whoever runs it can choose the nearest vehicle,
    hold the route to its width (:attr:`RouteSearch.ego_width_m`) and give
    the driver its turning limit, and can say how far the run's vehicle is
    from it (#4311).  Nothing at run time reads it.

    Attributes:
        category: The vehicle's category (``bus``, ``passenger_car``, ...),
            as the specification names it; ``None`` names none.
        length_m: Overall length.
        width_m: Overall width.
        height_m: Overall height; ``None`` gives none.
        wheelbase_m: Front axle to rear axle; ``None`` gives none.
        wheel_tread_m: Front wheels' track, centre to centre; ``None`` gives
            none.
        minimum_turning_radius_m: The radius the outer front wheel's centre
            draws at full lock; ``None`` gives none.
    """

    category: Optional[str] = None
    length_m: float = Field(gt=0.0, allow_inf_nan=False)
    width_m: float = Field(gt=0.0, allow_inf_nan=False)
    height_m: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    wheelbase_m: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    wheel_tread_m: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    minimum_turning_radius_m: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False
    )

    _not_bools = field_validator(
        "length_m",
        "width_m",
        "height_m",
        "wheelbase_m",
        "wheel_tread_m",
        "minimum_turning_radius_m",
        mode="before",
    )(_refuse_bool)


class ModelChoice(_Node):
    """A ``vehicle_type`` chosen for each case: ``choices[by]``.

    :attr:`by` is an expression over the document's parameters whose value,
    in every case, is a whole number from 0 to ``len(choices) - 1``; the
    blueprint (or ``auto``, ``auto:child``, ``auto:adult``) at that index is
    the entity's ``vehicle_type`` in that case.  It is resolved with the
    other expressions when the document is compiled
    (:func:`~.parameters.resolve_document`), so a run sees a plain
    ``vehicle_type``.  An ego takes none: its model is the run's
    ``ego.vehicle_type``, which a sweep sets as any config key.
    """

    by: ExpressionText
    choices: list[str] = Field(min_length=1)

    @field_validator("choices")
    @classmethod
    def _check_choices(cls, value: list[str]) -> list[str]:
        stripped = [choice.strip() for choice in value]
        if any(not choice for choice in stripped):
            raise ValueError("A choice must name a blueprint, not be blank")
        return stripped


class PostureChoice(_Node):
    """A pedestrian's ``posture`` chosen for each case: ``choices[by]``.

    As a :class:`ModelChoice` chooses a ``vehicle_type``: :attr:`by` is an
    expression over the document's parameters whose value, in every case, is
    a whole number from 0 to ``len(choices) - 1``, and the posture at that
    index (``standing`` or one of the bundled table's,
    :func:`~autoware_carla_scenario.pedestrian.posture.posture_names`) is
    the pedestrian's in that case.  It is resolved with the other expressions
    when the document is compiled (:func:`~.parameters.resolve_document`), so
    a run sees a plain ``posture``.
    """

    by: ExpressionText
    choices: list[str] = Field(min_length=1)

    @field_validator("choices")
    @classmethod
    def _check_choices(cls, value: list[str]) -> list[str]:
        stripped = [choice.strip() for choice in value]
        if any(not choice for choice in stripped):
            raise ValueError("A choice must name a posture, not be blank")
        return stripped


class KindOption(_Node):
    """One choice of a :class:`KindChoice`: a kind and the model it is
    spawned as in the cases that choose it.

    :attr:`vehicle_type`, :attr:`size` and :attr:`color` are the entity's
    in those cases, as they would be written on an entity of that kind:
    ``None`` leaves the kind's default blueprint (:data:`DEFAULT_MODELS`),
    no size and the blueprint's own colour.  Each is checked, in each case
    that chooses it, as that kind's (``docs/logical_scenarios.md``, "A road
    user's kind in each case").
    """

    kind: ChoosableKind
    #: The blueprint (or ``auto``, ``auto:child``, ``auto:adult``); for a
    #: ``prop``, one ``static.prop.*`` id.
    vehicle_type: Optional[str] = None
    size: Optional[EntitySize] = None
    color: Optional[str] = None


#: The fields of an entity a :class:`KindOption` sets: its model.
KIND_MODEL_FIELDS: tuple[str, ...] = ("vehicle_type", "size", "color")


class KindChoice(_Node):
    """An entity's ``kind`` chosen for each case: ``choices[by]``.

    As a :class:`ModelChoice` chooses a ``vehicle_type``: :attr:`by` is an
    expression over the document's parameters whose value, in every case, is
    a whole number from 0 to ``len(choices) - 1``, and the
    :class:`KindOption` at that index -- its kind and its model -- is the
    entity's in that case.  It is resolved with the other expressions when
    the document is compiled (:func:`~.parameters.resolve_document`), so a
    run sees a plain ``kind`` and ``vehicle_type``.  The ego's kind is never
    chosen: no choice may be ``ego``.
    """

    by: ExpressionText
    choices: list[KindOption] = Field(min_length=1)


class Entity(_Node):
    """A vehicle taking part in the scenario.

    Exactly one entity must have ``kind="ego"``; its
    :attr:`role_name` is fixed to the framework's ego role by the compiler.
    Other entities map onto ``npc<N>`` roles in registration order.

    :attr:`goal` and :attr:`driven_by` are the ego's alone; nothing reads
    either on any other entity, so one stored there is a validation error
    rather than something quietly dropped at export.

    A ``pedestrian`` is not a vehicle with a different model.  It spawns from
    the ``walker`` blueprint family, no traffic model drives it, and it walks
    or stands -- so :attr:`vehicle_type` follows the kind's default (see
    :data:`DEFAULT_MODELS`) and the actions it may perform are the ones whose
    spec names its kind.  Or, with a :attr:`posture` other than
    ``standing``, it lies, sits or crouches where it spawns, for the whole
    run (``docs/pedestrian_motion.md``, "Postures").

    A pedestrian's :attr:`vehicle_type` may be ``auto``, ``auto:child`` or
    ``auto:adult`` (:data:`PEDESTRIAN_AUTO_MODELS`): a walker of the running
    CARLA of that age, chosen when it is spawned.

    A ``motorcycle`` is an NPC vehicle on a motorcycle's blueprint
    (:class:`~autoware_carla_scenario.entity.MotorcycleEntity`): it does
    whatever a ``vehicle`` may, and its :attr:`vehicle_type` is by default
    ``auto``, whichever motorcycle the running CARLA has -- or, with a
    :attr:`size`, its motorcycle nearest that size (a range: one whose box
    lies in it), chosen as a vehicle's is among the server's motorcycles.  A
    ``bicycle`` is the same on a bicycle's blueprint
    (:class:`~autoware_carla_scenario.entity.BicycleEntity`).

    A vehicle other than the ego may have ``vehicle_type: auto`` and a
    :attr:`size`: it is then the vehicle of the running CARLA whose bounding
    box is nearest that size, chosen when it is spawned -- whatever the
    server's version and assets -- and the kind's default where there is none.

    A ``prop`` is a static obstacle -- one ``static.prop.*`` blueprint, its
    :attr:`vehicle_type` -- that a condition names by its id as it names a
    road user (a collision's ``target``, an ``entity_distance``).  It is put
    in the scene as a Spawn card's prop is
    (:class:`~autoware_carla_scenario.actions.spawn.SpawnAction`), under the
    entity's role: at its spawn when the run starts, or, spawned hidden, by
    its Spawn card; a Despawn card takes it away.  Nothing drives it.

    :attr:`kind` may be chosen for each case by a parameter
    (:class:`KindChoice`); the model then goes in each choice, not on the
    entity.
    """

    id: str
    #: The kind, or one chosen for each case by a parameter
    #: (:class:`KindChoice`).
    kind: Union[EntityKind, KindChoice] = "vehicle"
    title: str = ""
    #: The blueprint, or one chosen for each case by a parameter
    #: (:class:`ModelChoice`).
    vehicle_type: Union[str, ModelChoice] = "vehicle.mini.cooper"
    #: The box a ``vehicle_type: auto`` vehicle is to fill (a recorded one).
    size: Optional[EntitySize] = None
    #: The ego's alone: the vehicle the specification says it is
    #: (:class:`SpecifiedVehicle`); ``None`` says none.
    specified_vehicle: Optional[SpecifiedVehicle] = None
    #: km/h; may be an expression over the document's parameters.
    initial_speed_kmh: NumberOrExpression = 0.0
    spawn: SpawnSpec = Field(default_factory=SpawnSpec)
    #: Which stack drives the ego.  Only the ego is driven by anything the
    #: document chooses; every other vehicle is the TrafficManager's.
    driven_by: EgoDriver = "autopilot"
    #: Where the ego is routed to.  ``None`` is a destination left unsaid, which
    #: only an ``autoware`` ego is a validation error for: it plans its own
    #: route and will not move without one.
    goal: Optional[GoalSpec] = None
    #: The vehicle's colour: ``"R,G,B"`` (0-255) or a name of
    #: :data:`NAMED_COLORS`, set as its blueprint's ``color`` attribute when
    #: it spawns (:func:`color_attribute`).  ``None`` leaves the blueprint's
    #: own.  Only for a kind of :data:`COLOR_KINDS`.
    color: Optional[str] = None
    #: A pedestrian's alone: ``standing`` (its walking animation), or a
    #: posture of the bundled table it holds for the whole run
    #: (``lying_supine``, ``sitting``, ...,
    #: :func:`~autoware_carla_scenario.pedestrian.posture.posture_names`), or
    #: one chosen for each case by a parameter (:class:`PostureChoice`).
    posture: Union[str, PostureChoice] = "standing"
    #: Whether the entity takes part in the run: ``false`` (or an expression
    #: that is 0 for the case) and it is not spawned, and its actions are not
    #: built.  Never false for the ego, which every run has.
    enabled: FlagOrExpression = True

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID_PATTERN.fullmatch(value):
            raise ValueError(
                f"Entity id {value!r} must be lower_snake_case starting with a letter."
            )
        return value

    @field_validator("posture")
    @classmethod
    def _strip_posture(
        cls, value: Union[str, PostureChoice]
    ) -> Union[str, PostureChoice]:
        # As a PostureChoice's choices are: `" sitting"` is `sitting`.
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _default_model_to_the_kind(self) -> "Entity":
        """Give an unset blueprint this kind's default.

        Without it, switching a card to Pedestrian would leave it carrying a
        car's blueprint, and the document would be one the editor accepted and
        the runtime could not spawn.

        It fires only when the field was never supplied.  Comparing the value
        against the other kinds' defaults is not enough to tell "omitted" from
        "chosen": a document that says ``kind: pedestrian`` with
        ``vehicle_type: vehicle.mini.cooper`` has made a choice -- a wrong one,
        which `validate_document` reports -- and rewriting it would both hide
        the mistake and change an authored value on a load-and-save round trip.
        ``model_fields_set`` is what distinguishes the two.
        """
        if "vehicle_type" in self.model_fields_set or isinstance(self.kind, KindChoice):
            # A chosen kind's model is each choice's (resolve_document).
            return self
        wanted = DEFAULT_MODELS[self.kind]
        if self.vehicle_type != wanted:
            # `object.__setattr__` because assignment re-runs this validator,
            # and would also mark the field as set.
            object.__setattr__(self, "vehicle_type", wanted)
        return self

    @property
    def blueprint(self) -> str:
        """The ``vehicle_type`` of a concrete document's entity (one
        :func:`~.parameters.resolve_document` has made its choice for).

        Raises:
            ValueError: When a parameter still chooses it
                (:class:`ModelChoice`).
        """
        if not isinstance(self.vehicle_type, str):
            raise ValueError(
                f"Entity {self.id!r}'s vehicle_type is chosen by "
                f"{self.vehicle_type.by}: resolve the document for a case first"
            )
        return self.vehicle_type

    @property
    def concrete_posture(self) -> str:
        """The ``posture`` of a concrete document's entity (one
        :func:`~.parameters.resolve_document` has made its choice for).

        Raises:
            ValueError: When a parameter still chooses it
                (:class:`PostureChoice`).
        """
        if not isinstance(self.posture, str):
            raise ValueError(
                f"Entity {self.id!r}'s posture is chosen by "
                f"{self.posture.by}: resolve the document for a case first"
            )
        return self.posture

    @property
    def concrete_kind(self) -> EntityKind:
        """The ``kind`` of a concrete document's entity (one
        :func:`~.parameters.resolve_document` has made its choice for): what
        the compiler and the run read an entity's kind as, other than whether
        it is the ego, which no case chooses.

        Raises:
            ValueError: When a parameter still chooses it (:class:`KindChoice`).
        """
        if isinstance(self.kind, KindChoice):
            raise ValueError(
                f"Entity {self.id!r}'s kind is chosen by {self.kind.by}: "
                "resolve the document for a case first"
            )
        return self.kind

    @property
    def display_name(self) -> str:
        """Human-facing name: the explicit title, else the id."""
        return self.title or self.id


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


class ConditionNode(_Node):
    """One node of a condition tree: a leaf check, or a composition of them.

    A single recursive node type covers leaves (``entity_distance``, ``ttc``,
    ``speed``, ...) and compositions (``all`` / ``any`` / ``not`` / ``sticky`` /
    ``persistent``).  Which of :attr:`params` and :attr:`children` matter is
    decided by the node's :class:`~autoware_carla_scenario.authoring.registry.ConditionSpec`,
    which is also what the templates render from -- that is what keeps the GUI
    free of per-type branching.
    """

    id: str = Field(default_factory=lambda: _default_id("p"))
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    children: list[ConditionNode] = Field(default_factory=list)
    #: Field name -> how that lanelet parameter is chosen.  Absent for a
    #: parameter nobody has opened the question on, which reads as pinned.
    searches: dict[str, LaneletChoice] = Field(default_factory=dict)

    def search(self, field: str) -> Optional[LaneletChoice]:
        """Return the stored choice for the lanelet parameter *field*."""
        return self.searches.get(field)

    def walk(self) -> "list[ConditionNode]":
        """Return this node followed by every descendant, depth first."""
        found = [self]
        for child in self.children:
            found.extend(child.walk())
        return found

    def find(self, node_id: str) -> Optional["ConditionNode"]:
        """Return the descendant (or self) whose id is *node_id*."""
        for node in self.walk():
            if node.id == node_id:
                return node
        return None

    def remove(self, node_id: str) -> bool:
        """Remove the descendant identified by *node_id*.  Returns success."""
        for index, child in enumerate(self.children):
            if child.id == node_id:
                del self.children[index]
                return True
            if child.remove(node_id):
                return True
        return False


def is_environment_action(action: "ActionNode") -> bool:
    """Whether *action* acts on the world rather than on a vehicle.

    The action *type* decides, never the stored ``actor``: the field is not read
    when such an action is built, so honouring it would put the card in a
    vehicle's track and claim a relationship the run does not have.
    """
    spec = get_action_spec(action.type)
    return spec is not None and spec.scope == "environment"


def action_entity(action: "ActionNode") -> Optional[str]:
    """Return the entity *action* is performed by, or ``None`` for none.

    Its ``actor``, except for an environment action
    (:func:`is_environment_action`), whose ``actor`` is never read: such an
    action is no entity's own, so it is not switched off with the entity it
    happens to name, nor drawn in that entity's lane (#3473).  The one place
    the compiler, the validator and the editor ask whose an action is.
    """
    if is_environment_action(action):
        return None
    return action.actor or None


def condition_refs(node: "ConditionNode", kind: str) -> list[str]:
    """Return the ids *node* itself names through fields of *kind*, in order.

    The one place that knows how a condition points at something else.  Which
    parameters are references is the spec's business, so a newly registered
    condition is picked up without changing any caller, and the canvas, the step
    ordering and the delete path cannot come to disagree about what a reference
    is -- a disagreement that shows up as a causal arrow drawn for a dependency
    the layout rules never saw.

    Only this node is read, never its children, so a caller gets the leaf that
    actually names the id rather than the composition wrapped around it.
    """
    from .registry import field_holders, get_condition_spec  # noqa: PLC0415

    spec = get_condition_spec(node.type)
    if spec is None:
        return []
    found: list[str] = []
    for field, holder in field_holders(spec.fields, node.params):
        if kind == "entity" and field.kind == "entity_list":
            values = holder.get(field.name) or []
            names = [str(v) for v in values] if isinstance(values, list) else []
        elif field.kind == kind:
            names = [str(holder.get(field.name) or "")]
        else:
            continue
        for value in names:
            if value and value not in found:
                found.append(value)
    return found


#: What stands for each candidate in an entity selector's ``where`` tree
#: (:class:`EntitySelector`): an entity field of a condition there that holds
#: it is read with the candidate's id.
SELECTOR_CANDIDATE = "$candidate"

#: How an entity selector picks one of the candidates its ``where`` leaves
#: (:class:`SelectorPick`).
SelectorPickType = Literal["nearest_ahead", "nearest", "first"]


class SelectorPick(_Node):
    """How an :class:`EntitySelector` picks one candidate.

    * ``nearest_ahead``: the one ahead of :attr:`of` nearest it, bumper to
      bumper along its lane (along its heading without a lane): the
      vehicle-ahead measure's reading (:mod:`autoware_carla_scenario.measures`),
      measured from :attr:`of` rather than the ego.  With :attr:`same_lane`
      only one in its lane counts; else one in a lane beside it as well.
    * ``nearest``: the one nearest :attr:`of`, centre to centre.
    * ``first``: the first in the document's order.

    :attr:`within_m` leaves out a candidate farther than that (the gap, or
    the centre distance): ``nearest_ahead``'s and ``nearest``'s, which
    measure from :attr:`of`; ``first`` measures nothing.
    """

    type: SelectorPickType = "nearest_ahead"
    #: The entity measured from: needed by ``nearest_ahead`` and ``nearest``.
    of: Optional[str] = None
    within_m: Optional[float] = None
    same_lane: bool = True


def _default_selector_kinds() -> list[EntityKind]:
    """What a selector chooses from unless told: the road's vehicles."""
    return ["ego", "vehicle"]


class EntitySelector(_Node):
    """An entity chosen while the scenario runs: a field of an action or a
    condition that names an entity may name a selector instead, and reads
    the entity it has picked at that tick.

    Every tick, before any action, each of :attr:`kinds`' entities in the
    scene (other than :attr:`pick`'s ``of``) is a candidate; those for which
    :attr:`where` holds -- a condition tree in which ``$candidate``
    (:data:`SELECTOR_CANDIDATE`) stands for the candidate, checked for each of
    them every tick -- are kept, and :attr:`pick` chooses one.  With none
    kept the selector names no entity that tick: what a field reading it does
    then is the action's or the condition's, as for an entity not in the
    scene.
    """

    id: str
    title: str = ""
    kinds: list[EntityKind] = Field(default_factory=_default_selector_kinds)
    where: Optional[ConditionNode] = None
    pick: SelectorPick = Field(default_factory=SelectorPick)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID_PATTERN.fullmatch(value):
            raise ValueError(
                f"Selector id {value!r} must be lower_snake_case starting with a "
                "letter."
            )
        return value


class Assertions(_Node):
    """The scenario's verdict: what makes it pass, what makes it fail, and
    what makes the run *invalid* -- one that did not test the scenario.

    An ``invalid`` condition says a precondition of the scenario did not
    hold (a road user meant to dart out unseen was in sight): the run stops
    on the tick it holds, with the verdict ``invalid``, which a batch and a
    gate leave out of what they count.  It is checked every tick and fires
    on any result, as a fail condition does, and decides a tick a pass or
    fail condition holds on too (docs/usage.md, "Why a run was invalid").
    """

    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    pass_conditions: list[ConditionNode] = Field(default_factory=list, alias="pass")
    fail_conditions: list[ConditionNode] = Field(default_factory=list, alias="fail")
    invalid_conditions: list[ConditionNode] = Field(
        default_factory=list, alias="invalid"
    )

    def by_verdict(self) -> "list[tuple[str, list[ConditionNode]]]":
        """Each list of conditions with the verdict it decides, as a path
        names it (``assertions.fail[2]``): ``pass``, ``fail`` and
        ``invalid``, in that order."""
        return [
            ("pass", self.pass_conditions),
            ("fail", self.fail_conditions),
            ("invalid", self.invalid_conditions),
        ]


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


class VertexCondition(_Node):
    """A waypoint condition: what an action's entity departs one vertex on.

    Attached to an action whose spec takes them
    (:attr:`~autoware_carla_scenario.authoring.registry.ActionSpec.vertex_conditions`,
    the *Set Goal* card): the entity departs vertex :attr:`vertex` of
    its trajectory when :attr:`condition` holds -- the runtime's
    :attr:`~autoware_carla_scenario.TrajectoryVertex.advance`.  A vertex
    has one: its time (a ``trajectory_time`` condition) or any other
    condition.  The condition is an ordinary condition tree, written, checked
    and compiled exactly as a trigger is.

    Attributes:
        vertex: Which vertex, counted **from 1**: the Nth vertex of the card's
            list (blank and comment lines are not counted) -- the number the
            editor's messages give ("vertex 3").
        condition: The condition the entity departs on.
    """

    vertex: int = Field(ge=1)
    condition: ConditionNode

    _not_a_bool = field_validator("vertex", mode="before")(_refuse_bool)


class ActionNode(_Node):
    """Something an actor does, gated by an optional trigger condition.

    There is no separate "events" concept: a trigger is simply the condition
    tree attached to the action it fires, which is what the swimlane draws
    underneath the action card.
    """

    # `extra="forbid"` would reject a draft written before the field was named
    # `phase`, so the old name is still read.  Only the new one is written.
    model_config = ConfigDict(
        extra="forbid", validate_assignment=True, populate_by_name=True
    )

    id: str = Field(default_factory=lambda: _default_id("a"))
    type: str
    title: str = ""
    actor: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)
    trigger: Optional[ConditionNode] = None
    phase: ActionPhaseName = Field(
        default="pre_tick", validation_alias=AliasChoices("phase", "timing")
    )
    #: Whether the action fires only once (``BaseAction.once``).  ``False``
    #: only for an action that can fire again: ``ONCE_ACTIONS``.
    once: bool = True
    #: Whether the action takes over a control domain of its entity another
    #: action holds, stopping that action, rather than end the run in error
    #: (``BaseAction.overrides``).  Only for an action that commands one:
    #: ``OVERRIDING_ACTIONS``.
    overrides: bool = False
    #: Field name -> how that lanelet parameter is chosen; see
    #: :attr:`ConditionNode.searches`.
    searches: dict[str, LaneletChoice] = Field(default_factory=dict)
    #: Waypoint conditions, in vertex order: see :class:`VertexCondition`.
    #: Only for an action whose spec takes them; the validator says so.
    advance_conditions: list[VertexCondition] = Field(default_factory=list)
    #: Whether the action is part of the run: ``false`` (or an expression
    #: that is 0 for the case) and it is not built at all -- no trigger
    #: evaluated, no state; an ``action_state`` condition naming it sees it
    #: in ``standbyState``, never started.
    enabled: FlagOrExpression = True

    def search(self, field: str) -> Optional[LaneletChoice]:
        """Return the stored choice for the lanelet parameter *field*."""
        return self.searches.get(field)

    @property
    def takes_trigger(self) -> bool:
        """Whether this action can be gated by a trigger condition.

        The init phase cannot.  It is one step that begins at once and happens
        exactly once, so there is no later moment for a condition to be waiting
        for: `run_init` would evaluate the trigger a single time, at elapsed
        0.0, and an action whose trigger was not already true would silently
        never run.  A phase with nothing to wait for should not offer a place
        to write the waiting.
        """
        return self.phase != "init"


# ---------------------------------------------------------------------------
# Presentation (never read by the runtime)
# ---------------------------------------------------------------------------


#: The last column a card may be drawn in (counted from 0).  Far more steps
#: than any scenario has, and few enough that drawing them is cheap: the canvas
#: builds a list per column of every lane (:meth:`ScenarioDocument.action_slots`).
MAX_COLUMN_HINT = 999


class UiNode(_Node):
    """Layout hints for one object on the canvas.

    A ``column_hint`` out of ``0`` .. :data:`MAX_COLUMN_HINT` is clamped
    into it when it is read, and one that is no whole number at all reads as
    0 (#2771).  Refusing it instead would make a draft holding it fail to
    open -- for a hint the runtime never reads -- and keeping it made the
    canvas fail: a negative column has no slot, and a column of a billion
    allocated a billion of them.
    """

    column_hint: int = 0

    @field_validator("column_hint", mode="before")
    @classmethod
    def _clamp_column(cls, value: Any) -> int:
        try:
            column = int(value)
        except (TypeError, ValueError, OverflowError):
            return 0
        return min(max(column, 0), MAX_COLUMN_HINT)


class UiLayout(_Node):
    """Everything the canvas needs and the runtime must ignore."""

    actor_order: list[str] = Field(default_factory=list)
    nodes: dict[str, UiNode] = Field(default_factory=dict)

    def column_of(self, object_id: str) -> int:
        """Return the stored column hint for *object_id* (0 when unset)."""
        node = self.nodes.get(object_id)
        return node.column_hint if node is not None else 0

    def set_column(self, object_id: str, column: int) -> None:
        """Store a column hint for *object_id*, clamped as :class:`UiNode` reads one."""
        node = self.nodes.setdefault(object_id, UiNode())
        node.column_hint = column


# ---------------------------------------------------------------------------
# Map reference
# ---------------------------------------------------------------------------


#: The signal states a phase may name.
#:
#: Mirrors :data:`autoware_carla_scenario.signals.STATE_NAMES`, which holds the
#: same words with their CARLA members attached; the pair is pinned by a test,
#: because this package must not import CARLA and the runtime must not import
#: this one.  Lower case because a scenario document should not be spelling a
#: simulator's enum members.
SIGNAL_STATE_NAMES: tuple[str, ...] = ("green", "yellow", "red", "off", "unknown")


def _lower_signal_state(value: Any) -> Any:
    """Return a phase's signal state in the lower case :data:`SIGNAL_STATE_NAMES` uses.

    A CARLA spelling (``"Red"``) is a valid state: the validator compares it
    lower-cased and the runtime lower-cases it before driving a light.  Kept as
    written, though, it was the one place the two spellings meant different
    things -- the editor's colour select matched it against the lower-case names,
    showed no colour chosen, and the next edit of the phase posted the first one
    (#1519).  Lower-casing here, as the document is read, makes the spelling the
    document holds the one everything else already means; a saved document
    then writes the canonical word.  Only the case changes: an unknown word stays
    unknown (and the validator still names it), and whitespace is left alone,
    because the validator and runtime have never accepted a padded state.
    """
    return value.lower() if isinstance(value, str) else value


def _strip_signal_name(value: Any) -> Any:
    """Return a signal name without surrounding whitespace.

    Signal groups, phases and controllers are found by name at runtime, and
    there the lookup is exact.  The validator compared names stripped, so a
    hand-written ``"ns "`` passed it and then matched nothing: a phase naming
    ``ns`` drove no light, and an action naming ``"go "`` found no phase.
    Stripping here, as the document is read, is what makes the name the
    validator accepted the one every consumer sees -- the same normalisation the
    editor already applies to what it is typed.  Anything that is not a string
    is left for pydantic to refuse.
    """
    return value.strip() if isinstance(value, str) else value


def _strip_signal_names(value: Any) -> Any:
    """:func:`_strip_signal_name` over a list of names."""
    if isinstance(value, (list, tuple)):
        return [_strip_signal_name(item) for item in value]
    return value


class SignalGroupRef(_Node):
    """Signals that move together, named once for every phase that drives them.

    This is the part of a junction that really does belong to the map.  Which
    signals change as one, and which movements may not both be let through, are
    facts about the road: every scenario on it inherits the same ones.  A
    junction's *timings* are not -- two scenarios on the same crossing may
    legitimately want different ones, which is why the phases themselves stay
    per-scenario.

    Naming the group rather than its members is also what keeps a phase table
    writable.  One approach of three lanes is three regulatory elements, and
    nishishinjuku declares 164 of them; a phase that had to list each one would
    be copied wrong long before it was copied twice.

    Attributes:
        name: What a phase calls this group.  Unique within the map.
        lanelet2_regulatory_element_ids: The signals it drives, by the same
            Lanelet2 regulatory element id every other signal primitive takes.
        conflicts_with: Groups whose movements cross this one's, so no phase may
            let both through at once.  Read symmetrically -- declaring it on
            either side is enough -- because a crossing is not directional.
    """

    name: str
    lanelet2_regulatory_element_ids: list[int] = Field(default_factory=list)
    conflicts_with: list[str] = Field(default_factory=list)

    _strip_name = field_validator("name", mode="before")(
        classmethod(lambda cls, v: _strip_signal_name(v))
    )
    _strip_conflicts = field_validator("conflicts_with", mode="before")(
        classmethod(lambda cls, v: _strip_signal_names(v))
    )
    _ids_not_bools = field_validator("lanelet2_regulatory_element_ids", mode="before")(
        _refuse_bool_items
    )


class SignalStateRef(_Node):
    """What one signal, or one group of them, shows for the duration of a phase.

    Exactly one of *group* and *lanelet2_regulatory_element_id* names the
    subject.  A group is the normal way to write this: it is the movement the
    phase is actually about, and the map already says which lights carry it.  A
    bare id stays available for the case a group cannot express -- among them a
    junction the scenario deliberately puts into a state the map calls
    conflicting, which is a legitimate thing to test and which naming groups
    would refuse.

    Attributes:
        group: A :class:`SignalGroupRef` declared on the map, by name.
        lanelet2_regulatory_element_id: One signal, named by the Lanelet2
            regulatory element it belongs to -- the same id every other signal
            primitive here takes.
        state: ``green``, ``yellow``, ``red``, ``off`` or ``unknown``.  A
            CARLA spelling (``"Red"``) is read as the lower-case word.
    """

    group: Optional[str] = None
    lanelet2_regulatory_element_id: Optional[int] = None
    state: str = "red"

    _strip_group = field_validator("group", mode="before")(
        classmethod(lambda cls, v: _strip_signal_name(v))
    )
    _lower_state = field_validator("state", mode="before")(
        classmethod(lambda cls, v: _lower_signal_state(v))
    )
    _id_not_a_bool = field_validator("lanelet2_regulatory_element_id", mode="before")(
        _refuse_bool
    )


class SignalPhaseRef(_Node):
    """One step of a junction's cycle.

    Applying a phase sets the signals it states and only those: a group or
    signal it leaves out keeps the colour it showed, from the last phase that
    stated it (or, before any has, whatever CARLA left it at).  A phase that
    states every signal its controller drives puts the junction into a known
    whole, however it was reached -- the cycle or a jump; one that states only
    what changes shows what came before it, and the validator refuses one that
    lets two crossing groups through together on the colours the cycle
    carries into it (#4257).

    Attributes:
        name: What the scenario calls this phase; unique within its controller.
        duration_seconds: How long it holds before the cycle moves on.
        states: The signals and their states.
    """

    name: str
    duration_seconds: float = 10.0
    states: list[SignalStateRef] = Field(default_factory=list)

    _not_a_bool = field_validator("duration_seconds", mode="before")(_refuse_bool)

    _strip_name = field_validator("name", mode="before")(
        classmethod(lambda cls, v: _strip_signal_name(v))
    )


class SignalControllerRef(_Node):
    """A junction's cycle: its phases, their durations, and their order.

    Declared per scenario, not per map.  What a junction *is* -- which signals
    move together, which movements conflict -- is map data, and lives in
    :class:`SignalGroupRef`.  What it *does* is a choice the scenario makes: a
    test of an ego creeping into a long amber and a test of the same crossing
    running a short cycle are two scenarios on one road, and forcing them to
    share a timing would make the second a change to the first.

    OpenSCENARIO reads the same way: ``RoadNetwork/TrafficSignals`` holds the
    controllers, and ``RoadNetwork`` is a section of the *scenario* file, beside
    the ``LogicFile`` that names the map rather than inside it.
    ``scenario_simulator_v2`` builds its ``TrafficSignalController`` from that
    scenario XML too.

    A phase named in an action or a condition refers to this.

    Attributes:
        name: What the scenario calls this controller.
        phases: The cycle, in order.  Walked in a loop, each phase for its own
            duration.
        delay_seconds: How long after *reference* starts its first phase this
            one starts.  Requires *reference*.
        reference: Another controller this one is offset from, which is how a
            green wave along a corridor is written.
    """

    name: str
    phases: list[SignalPhaseRef] = Field(default_factory=list)
    delay_seconds: float = 0.0
    reference: Optional[str] = None

    _not_a_bool = field_validator("delay_seconds", mode="before")(_refuse_bool)

    _strip_names = field_validator("name", "reference", mode="before")(
        classmethod(lambda cls, v: _strip_signal_name(v))
    )


class MapRef(_Node):
    """The map the scenario runs on.

    Mirrors the framework's ``map`` Hydra config group.  ``group`` names an
    existing built-in group (e.g. ``nishishinjuku``) so an exported package can
    just select it; the paths are carried too so the editor can load the
    Lanelet2 map for spawn previews without composing Hydra.

    ``source`` names a git repository instead of a path, and is the same string
    the framework's ``map.source`` takes -- so a scenario authored against a
    published HD map exports to a package that finds the same map on any
    machine, rather than to one that names a file only this machine has.

    ``directory`` names a map directory on this machine instead, read in place
    -- the framework's ``map.directory``.

    A map named by ``source`` or ``directory`` is run through a group of its
    own that the export ships (:func:`~.hydra_config.own_map_group`), so
    ``group`` says nothing there and may be left empty (``""``): a group
    left on the default would read as the map being that group's.
    """

    group: str = "nishishinjuku"
    name: str = "NishishinjukuMap"
    source: Optional[str] = None
    directory: Optional[str] = None
    xodr_path: Optional[str] = None
    lanelet2_path: Optional[str] = None
    #: Have the OpenDRIVE generated from the Lanelet2 map when the map has none:
    #: the framework's ``map.generate_xodr``.
    generate_xodr: bool = False
    no_3d_model_lanelet_ids: list[int] = Field(default_factory=list)
    #: Which signals move together on this road, and which movements conflict.
    #: Map data: the same on every scenario that runs here.
    signal_groups: list[SignalGroupRef] = Field(default_factory=list)
    #: The junction timings *this* scenario runs.  Kept beside the groups rather
    #: than in the storyboard because a controller is not something the
    #: storyboard does -- it runs underneath it -- but it is this scenario's to
    #: choose; see :class:`SignalControllerRef`.
    traffic_signal_controllers: list[SignalControllerRef] = Field(default_factory=list)

    _ids_not_bools = field_validator("no_3d_model_lanelet_ids", mode="before")(
        _refuse_bool_items
    )


# ---------------------------------------------------------------------------
# Lanelet slots
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LaneletSlot:
    """One place in a document that names a lanelet, and how it is chosen.

    A lanelet id is stored in three different shapes -- on a
    :class:`SpawnSpec`, on a :class:`GoalSpec`, and in the ``params`` of an
    action or a condition -- and *how* it is chosen is a
    :class:`LaneletChoice` that either is the holder itself or hangs off its
    ``searches`` mapping.  Every consumer of "where does this document name a
    lanelet" -- the picker, the validator, the Hydra config -- would otherwise
    branch on all three, and they did not stay in step: the goal could not be
    searched for years after the spawn could.

    This is a *view*, rebuilt on demand rather than stored: nothing in the
    serialised document knows about it.

    Attributes:
        key: Stable address, ``"<owner id>.<field>"``, safe to put in a form.
        owner_id: What the inspector selects when this slot is edited.
        holder: The object the id and the choice live on.
        field: ``"spawn"``, ``"goal"``, or the name of a lanelet parameter.
        title: Who names the place -- an actor, an action, a condition.
        role: What the place is to them -- ``"spawn"``, ``"goal"``, or the
            parameter's own label.
        place: What kind of place it is, from the field's spec.
        of_entity: Whether :attr:`title` names an actor, which is what decides
            how :attr:`label` reads.
    """

    key: str
    owner_id: str
    holder: Any
    field: str
    title: str
    role: str
    place: LaneletPlace = "watched"
    of_entity: bool = False

    @property
    def label(self) -> str:
        """How the slot is named to a person, for warnings and headings.

        Derived from the two halves rather than stored beside them: a consumer
        that wants "NPC1" and "spawn" separately -- the editor's map draws them
        as a pin -- would otherwise re-split this string, and the split and the
        join drifted the moment both existed.
        """
        if self.of_entity:
            return f"{self.title}'s {self.role} lanelet"
        return f"{self.role} on {self.title}"

    @property
    def choice(self) -> LaneletChoice:
        """How this slot's lanelet is chosen.

        A parameter nobody has opened the question on has no stored choice, and
        reads as a detached pinned one -- writing to it would be lost, so an
        edit goes through :meth:`attach` instead.
        """
        if isinstance(self.holder, LaneletChoice):
            return self.holder
        return self.holder.searches.get(self.field) or LaneletChoice()

    def attach(self) -> LaneletChoice:
        """Return this slot's choice, storing one on the document if needed."""
        if isinstance(self.holder, LaneletChoice):
            return self.holder
        return _ensure_search(self.holder, self.field)

    @property
    def searching(self) -> bool:
        """Whether the lanelet is left to the sweeper rather than pinned."""
        return self.choice.searching

    @property
    def deriving(self) -> bool:
        """Whether the lanelet is worked out from the sweep's pick."""
        return self.choice.deriving

    @property
    def lanelet_id(self) -> int:
        """The pinned id, or the default a searched slot falls back to."""
        if isinstance(self.holder, (SpawnSpec, GoalSpec)):
            return self.holder.lanelet_id
        raw = self.holder.params.get(self.field)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0


# ---------------------------------------------------------------------------
# Route search (a logical scenario)
# ---------------------------------------------------------------------------

#: A yes / no / don't-care property of a route segment.
Tristate = Literal["any", "yes", "no"]


#: The words YAML 1.1 reads as a boolean, by the tristate each one stands for.
#: A document is read with YAML 1.2's booleans (#1946), so ``Yes`` or ``on``
#: now arrives as text; it still means what it meant when it arrived as a bool.
_YAML11_TRISTATES: dict[str, str] = {
    **dict.fromkeys(("yes", "on", "true"), "yes"),
    **dict.fromkeys(("no", "off", "false"), "no"),
}


def _tristate_from_yaml(value: Any) -> Any:
    """A route segment's ``yes`` / ``no`` from what YAML made of it.

    A bool (YAML 1.1's reading of a bare ``yes``, or a ``true``) and the words
    YAML 1.1 read as one, in any case, are taken back to ``"yes"`` / ``"no"``;
    anything else is left for the field to judge.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str) and value != "any":
        return _YAML11_TRISTATES.get(value.lower(), value)
    return value


class LengthRange(_Node):
    """An inclusive range of metres; an unset bound is open.

    Either bound may be an expression over the document's parameters
    (``${vut_speed_kmh / 3.6 * 6}``): a route search's lengths then follow
    the case, evaluated per case when it is expanded and when a run
    searches its map.
    """

    min: Optional[NonNegativeNumberOrExpression] = None
    max: Optional[PositiveNumberOrExpression] = None

    _not_a_bool = field_validator("min", "max", mode="before")(_refuse_bool)

    @property
    def is_set(self) -> bool:
        """Whether either bound is set: the range selects anything."""
        return self.min is not None or self.max is not None


class CountRange(_Node):
    """An inclusive range of lane counts; an unset bound is open."""

    min: Optional[int] = Field(default=None, ge=0)
    max: Optional[int] = Field(default=None, ge=0)

    _not_a_bool = field_validator("min", "max", mode="before")(_refuse_bool)


class SpeedRange(_Node):
    """An inclusive range of speeds (km/h); an unset bound is open."""

    min: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    max: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)

    _not_a_bool = field_validator("min", "max", mode="before")(_refuse_bool)


class GapRange(_Node):
    """An inclusive range of metres, either bound 0 or more; an unset bound
    is open."""

    min: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    max: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)

    _not_a_bool = field_validator("min", "max", mode="before")(_refuse_bool)


class LaneSegment(_Node):
    """A stretch of road between junctions, by its properties.

    See :class:`autoware_carla_scenario.route.model.LaneSegmentSpec`, which is
    what this reaches the search as, for what each property means.
    """

    kind: Literal["lane"] = "lane"
    length: LengthRange = Field(default_factory=LengthRange)
    lanes_left: CountRange = Field(default_factory=CountRange)
    lanes_right: CountRange = Field(default_factory=CountRange)
    # The same sides named by the traffic (route.model.TRAFFIC_NAMES).
    lanes_kerb: CountRange = Field(default_factory=CountRange)
    lanes_offside: CountRange = Field(default_factory=CountRange)
    opposite_lane: Tristate = "any"
    opposite_lane_gap: GapRange = Field(default_factory=GapRange)
    shape: Literal["any", "straight", "curved_left", "curved_right"] = "any"
    stop_line: Tristate = "any"
    traffic_light_stop_line: Tristate = "any"
    private: Tristate = "any"
    speed_limit: SpeedRange = Field(default_factory=SpeedRange)
    crosswalk: Tristate = "any"

    _yes_no = field_validator(
        "opposite_lane",
        "stop_line",
        "traffic_light_stop_line",
        "private",
        "crosswalk",
        mode="before",
    )(classmethod(lambda cls, v: _tristate_from_yaml(v)))

    @model_validator(mode="after")
    def _gap_needs_an_opposite_lane(self) -> "LaneSegment":
        gap = self.opposite_lane_gap
        if (gap.min is not None or gap.max is not None) and self.opposite_lane == "no":
            raise ValueError(
                "opposite_lane_gap measures the way to an opposite lane, so it"
                ' cannot go with opposite_lane: "no"'
            )
        return self

    def summary(self) -> str:
        """One line for the editor: what this segment asks for."""
        parts = [f"lane {_range_text(self.length, 'm')}"]
        for name, label in (
            ("lanes_left", "lanes left"),
            ("lanes_right", "lanes right"),
            ("lanes_kerb", "lanes kerb side"),
            ("lanes_offside", "lanes offside"),
        ):
            text = _range_text(getattr(self, name), "")
            if text != "any":
                parts.append(f"{label} {text}")
        gap = _range_text(self.opposite_lane_gap, "m")
        if gap != "any":
            parts.append(f"opposite lane gap {gap}")
        speed = _range_text(self.speed_limit, "km/h")
        if speed != "any":
            parts.append(f"speed limit {speed}")
        if self.shape != "any":
            parts.append(self.shape.replace("_", " "))
        for name, label in (
            ("opposite_lane", "opposite lane"),
            ("stop_line", "stop line"),
            ("traffic_light_stop_line", "signal stop line"),
            ("private", "private area"),
            ("crosswalk", "crosswalk"),
        ):
            value = getattr(self, name)
            if value != "any":
                parts.append(f"{label}: {value}")
        return ", ".join(parts)


class JunctionPath(_Node):
    """Another path through the ego's junction a match must have.

    See :class:`autoware_carla_scenario.route.model.JunctionPathSpec`.
    """

    approach: Literal["same", "left", "right", "opposite", "kerb", "offside"]
    #: ``u_turn``: a path the map has that turns round (#3608): its heading
    #: turns by at least 165 degrees along it, summed and net (a loop does
    #: not), whichever road it leads onto.
    turn: Literal["left", "right", "straight", "kerb", "offside", "u_turn"]
    before: LengthRange = Field(default_factory=LengthRange)
    after: LengthRange = Field(default_factory=LengthRange)
    path: Optional[int] = Field(default=None, ge=1)
    crosses: Tristate = "any"
    private: Tristate = "any"
    #: The widest road user driven along the path (#4339); may be an
    #: expression over the document's parameters.
    width_m: Optional[PositiveNumberOrExpression] = None

    _yes_no = field_validator("crosses", "private", mode="before")(
        classmethod(lambda cls, v: _tristate_from_yaml(v))
    )
    _path_not_a_bool = field_validator("path", "width_m", mode="before")(_refuse_bool)


class JunctionSegment(_Node):
    """The ego's way through a junction, by its properties.

    See :class:`autoware_carla_scenario.route.model.JunctionSegmentSpec`.
    """

    kind: Literal["junction"] = "junction"
    #: Never ``u_turn``: the ego does not turn round (#3608).
    turn: Literal["any", "left", "right", "straight", "kerb", "offside"] = "any"
    traffic_light: Tristate = "any"
    traffic_light_arrow: Tristate = "any"
    crossing_from_left: Tristate = "any"
    crossing_from_right: Tristate = "any"
    crossing_from_opposite: Tristate = "any"
    approach_from_left: Tristate = "any"
    approach_from_right: Tristate = "any"
    approach_from_opposite: Tristate = "any"
    # The same sides named by the traffic (route.model.TRAFFIC_NAMES).
    crossing_from_kerb: Tristate = "any"
    crossing_from_offside: Tristate = "any"
    approach_from_kerb: Tristate = "any"
    approach_from_offside: Tristate = "any"
    form: Literal["any", "crossroad", "t_junction", "y_junction"] = "any"
    crosswalk_entry: Tristate = "any"
    crosswalk_exit: Tristate = "any"
    paths: list[JunctionPath] = Field(default_factory=list)
    length: LengthRange = Field(default_factory=LengthRange)
    private: Tristate = "any"
    # One per route.model.SIGHT_KEYS (test_route_sight checks they agree).
    sight_left: LengthRange = Field(default_factory=LengthRange)
    sight_right: LengthRange = Field(default_factory=LengthRange)
    sight_opposite: LengthRange = Field(default_factory=LengthRange)
    sight_kerb: LengthRange = Field(default_factory=LengthRange)
    sight_offside: LengthRange = Field(default_factory=LengthRange)

    _yes_no = field_validator(
        "traffic_light",
        "traffic_light_arrow",
        "crossing_from_left",
        "crossing_from_right",
        "crossing_from_opposite",
        "approach_from_left",
        "approach_from_right",
        "approach_from_opposite",
        "crossing_from_kerb",
        "crossing_from_offside",
        "approach_from_kerb",
        "approach_from_offside",
        "crosswalk_entry",
        "crosswalk_exit",
        "private",
        mode="before",
    )(classmethod(lambda cls, v: _tristate_from_yaml(v)))
    _no_u_turn = field_validator("turn", mode="before")(
        classmethod(lambda cls, v: _refuse_ego_u_turn(v))
    )

    def summary(self) -> str:
        """One line for the editor: what this segment asks for."""
        parts = [f"junction, turn {self.turn}"]
        if self.form != "any":
            parts.append(f"form {self.form}")
        from ..route.model import SIGHT_KEYS, sight_bounds  # noqa: PLC0415

        if self.length.is_set:
            parts.append(f"length {_range_text(self.length, 'm')}")
        for key in SIGHT_KEYS:
            # As the search reads it: a range holding every sight distance
            # asks for nothing.
            wanted: LengthRange = getattr(self, key)
            low, high = sight_bounds(wanted.min, wanted.max)
            if low is not None or high is not None:
                shown = _range_text(LengthRange(min=low, max=high), "m")
                parts.append(f"sight {key.removeprefix('sight_')} {shown}")
        for name, label in (
            ("traffic_light", "traffic light"),
            ("traffic_light_arrow", "arrow for the turn"),
            ("crossing_from_left", "crossing from left"),
            ("crossing_from_right", "crossing from right"),
            ("crossing_from_opposite", "crossing from opposite"),
            ("approach_from_left", "way in from left"),
            ("approach_from_right", "way in from right"),
            ("approach_from_opposite", "way in from opposite"),
            ("crossing_from_kerb", "crossing from kerb side"),
            ("crossing_from_offside", "crossing from offside"),
            ("approach_from_kerb", "way in from kerb side"),
            ("approach_from_offside", "way in from offside"),
            ("crosswalk_entry", "crosswalk on entry"),
            ("crosswalk_exit", "crosswalk on exit"),
            ("private", "private area"),
        ):
            value = getattr(self, name)
            if value != "any":
                parts.append(f"{label}: {value}")
        for path in self.paths:
            text = f"path from {path.approach} turning {path.turn}"
            if path.path is not None:
                text += f" (path {path.path} from the left)"
            if path.crosses != "any":
                text += f" (crosses the ego's way: {path.crosses})"
            if path.private != "any":
                text += f" (private area: {path.private})"
            for name in ("before", "after"):
                reach = _range_text(getattr(path, name), "m")
                if reach != "any":
                    text += f" ({name} {reach})"
            parts.append(text)
        return ", ".join(parts)


def _bound_text(value: "float | int | str") -> str:
    """A range's bound as the editor shows it: a number, or its expression."""
    return value if isinstance(value, str) else f"{value:g}"


def _range_text(
    value: "LengthRange | CountRange | SpeedRange | GapRange", unit: str
) -> str:
    low, high = value.min, value.max
    suffix = f" {unit}" if unit else ""
    if low is None and high is None:
        return "any"
    if high is None:
        assert low is not None  # noqa: S101 -- both None returned above
        return f">= {_bound_text(low)}{suffix}"
    if low is None:
        return f"<= {_bound_text(high)}{suffix}"
    if low == high:
        return f"= {_bound_text(low)}{suffix}"
    if isinstance(low, str) or isinstance(high, str):
        return f"{_bound_text(low)} to {_bound_text(high)}{suffix}"
    return f"{low:g}-{high:g}{suffix}"


#: One segment of a route search, told apart by its ``kind``.
RouteSegment = Annotated[
    Union[LaneSegment, JunctionSegment], Field(discriminator="kind")
]


def _validate_placement_side(value: Any) -> str:
    """A placement's side as the route search reads it
    (``route.model.parse_placement_side``: ``offside`` is ``opposite``)."""
    from ..route.model import parse_placement_side  # noqa: PLC0415

    return parse_placement_side("side", value)


class EgoStop(_Node):
    """A place along the route where the ego stops on its way, and for how
    long: a route bus at a bus stop (``route.model.EgoStopSpec``).

    Attributes:
        anchor: The named point ``ds`` counts from; ``None`` the route's start.
        ds: Metres along the route from the anchor.
        offset: Metres off the lane's centreline, positive towards *side*.
        side: The side a positive offset is towards: ``left``, ``right``,
            ``kerb`` or ``opposite`` (``route.model.PLACEMENT_SIDES``;
            ``offside`` is read as ``opposite``).
        dwell_s: Seconds the ego stands there before it drives on.
    """

    anchor: Optional[str] = None
    ds: float = Field(default=0.0, allow_inf_nan=False)
    offset: float = Field(default=0.0, allow_inf_nan=False)
    side: PlacementSide = "left"
    dwell_s: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)

    _numbers_not_bools = field_validator("ds", "offset", "dwell_s", mode="before")(
        _refuse_bool
    )
    _read_side = field_validator("side", mode="before")(_validate_placement_side)

    @field_validator("anchor")
    @classmethod
    def _check_anchor(cls, value: Optional[str]) -> Optional[str]:
        from ..route.model import parse_anchor  # noqa: PLC0415

        if value is None or not value.strip():
            return None
        parse_anchor(value)
        return value.strip()


class KerbPass(_Node):
    """A road user that passes the ego on its kerb side, and the room a
    route match must have for it (``route.model.KerbPassSpec``): a cyclist
    overtaking the ego from behind, keeping *clearance_m* from it, box to
    box.

    A match whose drivable room on the kerb side of the ego's lane (the
    lane, and the road shoulder or bicycle lane beside it) is less than
    ``ego_offset_m + ego_width_m / 2 + clearance_m + width_m``, on the ego's lanes from
    *from_anchor* to *to_anchor* outside junctions, is skipped.  A ``lane``
    or ``crossing`` route vertex with ``offset=kerb_pass side=kerb`` rides
    the road user in the middle of the room that leaves it.

    Attributes:
        width_m: The road user's width (m): the most its ``size.width``
            range lets it be.  May be an expression.
        clearance_m: The gap (m) it keeps from the ego, box to box.  May be
            an expression.
        ego_offset_m: How far (m) the ego is from its lane's centreline
            towards the kerb while it is passed (a bus pulled in at its
            stop); 0, on the centreline, by default.  May be an expression.
        from_anchor: Where along the route the pass may start; ``None`` the
            ego's spawn.
        to_anchor: Where it ends; ``None`` the ego's goal.
        from_ds: Metres along the route from *from_anchor* the stretch
            starts at, as an ego stop's ``ds`` counts from its anchor; needs
            *from_anchor*.  May be an expression.
        to_ds: Likewise from *to_anchor*.
        side: The side of the ego it passes on: ``kerb`` (default) or
            ``opposite`` (``offside``), named by the traffic.
    """

    width_m: PositiveNumberOrExpression
    clearance_m: NonNegativeNumberOrExpression
    ego_offset_m: NonNegativeNumberOrExpression = 0.0
    from_anchor: Optional[str] = None
    to_anchor: Optional[str] = None
    from_ds: FiniteNumberOrExpression = 0.0
    to_ds: FiniteNumberOrExpression = 0.0
    side: Literal["kerb", "opposite"] = "kerb"

    _numbers_not_bools = field_validator(
        "width_m", "clearance_m", "ego_offset_m", "from_ds", "to_ds", mode="before"
    )(_refuse_bool)

    @field_validator("from_anchor", "to_anchor")
    @classmethod
    def _check_anchor(cls, value: Optional[str]) -> Optional[str]:
        from ..route.model import parse_anchor  # noqa: PLC0415

        if value is None or not value.strip():
            return None
        parse_anchor(value)
        return value.strip()

    @field_validator("side", mode="before")
    @classmethod
    def _read_side(cls, value: Any) -> Any:
        """``offside`` is ``opposite``, as a placement's side reads it."""
        if isinstance(value, str) and value.strip() == "offside":
            return "opposite"
        return value


class RouteTimeout(_Node):
    """How long each case of a route search may run, worked out from its
    match (``route.model.RouteTimeoutSpec``): *margin_s*, plus the match
    from the ego's spawn to its goal driven at *lane_speed_mps* along its
    lanes and *junction_speed_mps* through its junctions, plus the ego
    stops' ``dwell_s``.  The expansion writes it as each case's
    ``scenario.timeout_seconds``, in place of the document's
    ``timeout_seconds``, which a run that was not expanded keeps.

    Attributes:
        lane_speed_mps: The speed a lane segment is driven at, at least (m/s).
        junction_speed_mps: The speed a junction is crossed at, at least (m/s).
        margin_s: Seconds added for what the speeds leave out.
    """

    lane_speed_mps: float = Field(gt=0.0, allow_inf_nan=False)
    junction_speed_mps: float = Field(gt=0.0, allow_inf_nan=False)
    margin_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    _numbers_not_bools = field_validator(
        "lane_speed_mps", "junction_speed_mps", "margin_s", mode="before"
    )(_refuse_bool)


class RouteSearch(_Node):
    """A logical scenario's route: the ego's drive as a pattern of road.

    Instead of lanelet ids, the ego's route is an ordered list of segments --
    lanes and junctions with the properties the drive had -- that a route
    search finds on whatever map the scenario runs on
    (:mod:`autoware_carla_scenario.route`).  Each match is one concrete
    scenario: ``scenario-expand`` lists them, and a run that was not expanded
    takes match :attr:`match_index`.  The ego spawns on the match and is
    routed along it; route poses and ``route_progress`` conditions are measured
    on it.  See ``docs/logical_scenarios.md``.

    Attributes:
        segments: The pattern, in driving order.
        ego_spawn_s: Where the ego spawns, metres along the route from its
            start.
        ego_spawn_d_lane: How many same-direction lanes across from the route
            the ego spawns (``+1`` one towards *ego_spawn_side*, ``-1`` one
            away): an ego that must change lanes to follow the route.
        ego_spawn_side: The side a positive *ego_spawn_d_lane* is towards,
            as an ego stop's ``side``.
        ego_goal: Whether the ego's goal is the route's end.
        ego_goal_margin: How far before the route's end the goal is (m).
        match_index: Which match a run that was not expanded takes.
        max_matches: How many matches the search returns at most.
        seed: Shuffle the matches with this seed before ``max_matches`` cuts
            the list; ``None`` keeps them sorted by lanelet ids.
        ego_stops: Where along the route the ego stops on its way to its
            goal, in order, ahead of its spawn.
        timeout: How long each case may run, from its match
            (:class:`RouteTimeout`); ``None`` keeps the document's
            ``timeout_seconds``.
        ego_width_m: The width (m) of the ego the route has to hold: a
            specified ego's (which the vehicle a server has nearest it need
            not match), or the box of the vehicle the ego is driven as.  A
            match a lane of which the ego drives in, outside junctions, is
            narrower than this is skipped, by an expansion and by a run that
            was not expanded alike (#4295, #4306).  ``None`` checks no
            width.
        road_user_width_m: The width (m) of the widest road user driven
            along the ego's own lanes, ahead of it or behind (the most its
            ``size.width`` range lets it be): a match a lane of which,
            between the ego's spawn and its goal, outside junctions, is
            narrower than this is skipped, as one too narrow for the ego is
            (#4339).  May be an expression over the document's parameters.
            ``None`` checks no width.
        ego_length_m: The length (m) of the ego the route has to stop, set
            the same way: the route's end and the goal are kept half of it,
            plus the gap the driver may settle short of its stop, short of
            where the ego stops for a traffic light, so the ego (its origin,
            which the route's checks measure) still reaches them stopped for
            a red light.  ``None`` takes the driver's nominal 4.7 m car.
        kerb_pass: A road user passing the ego on its kerb side, and the
            room a match must have for it (:class:`KerbPass`); needs
            *ego_width_m*.  ``None`` checks no room.
        ego_minimum_turning_radius_m: How tight the ego turns (m): the
            circle its outer front wheel's centre draws at full lock, a
            specified ego's ``minimum_turning_radius_m``.  A match whose
            route bends tighter, between the ego's spawn and its goal,
            junctions included, than the ego's rear axle's centre can follow
            is skipped, as one too narrow for it is.  ``None`` checks no
            bend.
        ego_wheelbase_m: The ego's wheelbase (m), a specified ego's
            ``wheelbase_m``: with *ego_wheel_tread_m*, what turns
            *ego_minimum_turning_radius_m* into the rear axle's circle
            (``sqrt(R^2 - L^2) - T / 2``); without them the search holds
            the route to *ego_minimum_turning_radius_m* itself.
        ego_wheel_tread_m: The ego's front track (m), a specified ego's
            ``wheel_tread_m``; given with *ego_wheelbase_m* or not at all.
        kerb_offset: Whether each case is given the kerb's largest distance
            from the route's centreline over the route's first segment, from
            the ego's spawn to the segment's end, as
            ``scenario.route.kerb_offset_m``, for ``sweep.relations`` to read.
            Each case is also given where each of its route's segments ends,
            ``scenario.route.segment_ends``, whose elements
            (``scenario.route.segment_ends[0]``) a relation may read to keep
            a drawn distance within the road the case's route found.
        speed_limit: Whether each case is given the lowest posted speed
            limit (km/h) of the road the ego starts on, from its spawn along
            the route's first segment to the first junction or the
            segment's end, as ``scenario.route.speed_limit_kmh``, for
            ``sweep.relations`` to bound the ego's initial speed by
            (``ve_ms * 3.6 <= scenario.route.speed_limit_kmh``).  A match
            with no posted limit there is skipped.
    """

    segments: list[RouteSegment] = Field(default_factory=list)
    #: May be an expression over the document's parameters, as a length is.
    ego_spawn_s: NonNegativeNumberOrExpression = 0.0
    ego_spawn_d_lane: int = 0
    ego_spawn_side: PlacementSide = "left"
    ego_goal: bool = True
    ego_goal_margin: NonNegativeNumberOrExpression = 0.0
    match_index: int = Field(default=0, ge=0)
    max_matches: int = Field(default=64, ge=1, le=1000)
    seed: Optional[int] = None
    ego_stops: list[EgoStop] = Field(default_factory=list)
    timeout: Optional[RouteTimeout] = None
    ego_width_m: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    road_user_width_m: Optional[PositiveNumberOrExpression] = None
    ego_length_m: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    kerb_pass: Optional[KerbPass] = None
    ego_minimum_turning_radius_m: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False
    )
    ego_wheelbase_m: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    ego_wheel_tread_m: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False
    )
    kerb_offset: bool = False
    speed_limit: bool = False

    @field_validator(
        "match_index", "max_matches", "seed", "ego_spawn_d_lane", mode="before"
    )
    @classmethod
    def _not_a_bool(cls, value: Any) -> Any:
        """Refuse ``true`` / ``false`` for a count, which pydantic reads as 1 / 0.

        The route search refuses them too (``route.model.parse_route_search``).
        """
        if isinstance(value, bool):
            raise ValueError("must be a whole number, not a boolean")
        return value

    _distance_not_a_bool = field_validator(
        "ego_spawn_s",
        "ego_goal_margin",
        "ego_width_m",
        "road_user_width_m",
        "ego_length_m",
        "ego_minimum_turning_radius_m",
        "ego_wheelbase_m",
        "ego_wheel_tread_m",
        mode="before",
    )(_refuse_bool)
    _read_side = field_validator("ego_spawn_side", mode="before")(
        _validate_placement_side
    )

    @property
    def junction_count(self) -> int:
        """How many junction segments the pattern has."""
        return sum(1 for s in self.segments if s.kind == "junction")

    def to_sweep_dict(self) -> dict[str, Any]:
        """This search as the ``sweep.route`` mapping the route search reads.

        A junction segment that asks for no other path says nothing about
        ``paths``, as it did before they existed.
        """
        out = _without_defaults(
            self,
            cast(dict[str, Any], self.model_dump(mode="json", exclude_none=True)),
        )
        if "ego_stops" in out:
            out["ego_stops"] = [
                _without_defaults(stop, dumped)
                for stop, dumped in zip(self.ego_stops, out["ego_stops"])
            ]
        for model, segment in zip(self.segments, out.get("segments", [])):
            if segment.get("paths") == []:
                del segment["paths"]
            if segment.get("kind") == "junction" and segment.get("length") == {}:
                del segment["length"]
            for key in ("speed_limit", "opposite_lane_gap"):
                if segment.get("kind") == "lane" and segment.get(key) == {}:
                    # As before there was one: a search asking for none
                    # says nothing of it.
                    del segment[key]
            if isinstance(model, JunctionSegment) and "paths" in segment:
                segment["paths"] = [
                    _without_defaults(path, dumped)
                    for path, dumped in zip(model.paths, segment["paths"])
                ]
        return out


#: What :meth:`RouteSearch.to_sweep_dict` writes of a route search, an ego
#: stop and a junction path even when it holds its default: the keys it
#: always wrote, which a Hydra override (``sweep.route.max_matches=...``)
#: may set without a ``+``.  Any other key is left out at its default.
_SWEEP_ALWAYS_WRITTEN: dict[type[_Node], frozenset[str]] = {
    RouteSearch: frozenset(
        {
            "segments",
            "ego_spawn_s",
            "ego_goal",
            "ego_goal_margin",
            "match_index",
            "max_matches",
        }
    ),
    EgoStop: frozenset({"ds", "offset", "dwell_s"}),
    JunctionPath: frozenset({"approach", "turn", "path"}),
}


def _without_defaults(model: _Node, dumped: dict[str, Any]) -> dict[str, Any]:
    """*dumped* (*model* as JSON) without the keys that hold their default,
    but those :data:`_SWEEP_ALWAYS_WRITTEN` keeps."""
    keep = _SWEEP_ALWAYS_WRITTEN[type(model)]
    fields = type(model).model_fields
    return {
        key: value
        for key, value in dumped.items()
        if key in keep
        or getattr(model, key) != fields[key].get_default(call_default_factory=True)
    }


# ---------------------------------------------------------------------------
# Gate: when a logical scenario as a whole passes
# ---------------------------------------------------------------------------

#: The criteria a gate can judge, in the order a report lists them.  Each is a
#: field of :class:`GateSpec` that judges nothing while it is ``None`` (the
#: coverage items: while the list is empty).
GATE_CRITERIA: tuple[str, ...] = (
    "min_runs",
    "min_success_rate",
    "min_case_coverage",
    "min_scenario_coverage",
    "min_odd_coverage",
    "coverage_items",
    "max_lateral_spread_m",
    "max_speed_spread_mps",
)


class GateCoverageItem(_Node):
    """One cover item a gate asks a grade of.

    Attributes:
        item: The cover item's (or cross's) name, as the coverage report
            names it (``speed_at_cut_in``, ``odd.scenery.speed_limit``).
        min: The grade it needs, 0..1: its covered buckets over its buckets.
    """

    item: str = Field(min_length=1)
    min: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    _not_a_bool = field_validator("min", mode="before")(_refuse_bool)


class GateSpec(_Node):
    """When a logical scenario passes as a whole: its gate.

    A concrete scenario -- one match of the route search, one run -- passes or
    fails on its own pass and fail conditions.  The gate judges the *logical*
    scenario over all its runs: whether there were enough of them, how many
    passed, how much of the scenario's space they covered, and whether the ego
    drove the same way through the pattern each time.  Each run records what
    the gate needs (``{stem}_gate.json``); ``scenario-gate`` judges the records
    after the runs, so the gate can be re-judged -- with other thresholds
    too -- without running anything again.  See ``docs/gate.md``.

    Every threshold is optional: one left ``None`` (an empty
    :attr:`coverage_items`) is not judged.

    Attributes:
        min_runs: How many runs the gate needs at least, whatever they found.
        min_success_rate: The share of runs that must pass, 0..1.
        min_case_coverage: The share of the route search's matches (the
            logical scenario's concrete cases, per map) that must have run at
            least once, 0..1.
        min_scenario_coverage: The grade the runs' scenario coverage group
            (``register_cover``) must reach, 0..1.
        min_odd_coverage: The grade the runs' ODD coverage group must reach.
        coverage_items: Grades single cover items must reach.
        max_lateral_spread_m: Trajectory consistency: how far apart (standard
            deviation across runs, m) the ego's lateral offset from the route
            may be at any station of the pattern.
        max_speed_spread_mps: Trajectory consistency: the same for its speed
            (m/s).
        consistency_stations: How many stations each segment of the pattern is
            measured at.  A station sits at the same fraction of its segment
            on every match, so routes of different lengths compare.
        consistency_min_runs: How many runs must have passed a station for its
            spread to count.
    """

    min_runs: int = Field(default=1, ge=1)
    min_success_rate: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    min_case_coverage: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    min_scenario_coverage: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    min_odd_coverage: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    coverage_items: list[GateCoverageItem] = Field(default_factory=list)
    max_lateral_spread_m: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False
    )
    max_speed_spread_mps: Optional[float] = Field(
        default=None, gt=0.0, allow_inf_nan=False
    )
    consistency_stations: int = Field(default=20, ge=1, le=200)
    consistency_min_runs: int = Field(default=2, ge=2)

    @field_validator(
        "min_runs", "consistency_stations", "consistency_min_runs", mode="before"
    )
    @classmethod
    def _count_not_a_bool(cls, value: Any) -> Any:
        """Refuse ``true`` / ``false`` for a count, which pydantic reads as 1 / 0."""
        if isinstance(value, bool):
            raise ValueError("must be a whole number, not a boolean")
        return value

    # ``min_success_rate: true`` read as 1.0 asked every run to pass (#2914).
    _shares_not_bools = field_validator(
        "min_success_rate",
        "min_case_coverage",
        "min_scenario_coverage",
        "min_odd_coverage",
        "max_lateral_spread_m",
        "max_speed_spread_mps",
        mode="before",
    )(_refuse_bool)

    @property
    def judges_consistency(self) -> bool:
        """Whether the gate judges the ego's trajectory at all."""
        return (
            self.max_lateral_spread_m is not None
            or self.max_speed_spread_mps is not None
        )

    def judged(self) -> list[str]:
        """The criteria this gate judges, in :data:`GATE_CRITERIA` order.

        ``min_runs`` is always judged: a gate with no run behind it passes
        nothing.
        """
        # An unset threshold is None, unset cover items an empty list.
        return [n for n in GATE_CRITERIA if getattr(self, n) not in (None, [])]

    def to_dict(self) -> dict[str, Any]:
        """The gate as the document stores it: unset thresholds left out."""
        return cast(dict[str, Any], self.model_dump(mode="json", exclude_none=True))


# ---------------------------------------------------------------------------
# Parameters and their sweep
# ---------------------------------------------------------------------------


class DocumentParameter(_Node):
    """One number a document is written in, which a sweep may vary.

    Expressions (``${...}``) anywhere in the document read it by
    :attr:`name` (:mod:`.parameters`).  A run takes :attr:`default` unless
    ``scenario.params.<name>`` sets another value -- as each case of the
    document's :class:`DocumentSweep` does.

    Attributes:
        name: A lower_snake identifier (``vut_speed``); the validator refuses
            any other, and a name two parameters share.
        default: Its value when no case sets it.
        unit: Free text shown beside it (``km/h``, ``%``); nothing reads it.
        description: What it is, for the person editing the scenario.
        min: The least value it may take, or ``None``: the validator refuses
            a default, a sweep value, a distribution's bound or a derived
            value (as the case writes it, rounded to 1e-9) below it.
        max: The greatest value it may take, or ``None``.
    """

    name: str
    default: float = 0.0
    unit: str = ""
    description: str = ""
    min: Optional[float] = None
    max: Optional[float] = None

    _not_a_bool = field_validator("default", "min", "max", mode="before")(_refuse_bool)


class DocumentSweep(_Node):
    """The values a sweep runs a document's parameters at: its grid.

    The sweeper's own ``sweep:`` sections (``docs/logical_scenarios.md``,
    "Parameters and the grid"), written over the document's
    :class:`DocumentParameter` names; an export renders it into the config's
    ``sweep`` with each name as its key, ``scenario.params.<name>``
    (:meth:`to_sweep_dict`), and ``scenario-expand`` and the
    ``lanelet_constraint`` sweeper expand it as any sweep -- every case one
    run with ``scenario.params.<name>=<value>`` overrides.  Its contents are
    checked by the validator, with the sweeper's own parsers.

    Attributes:
        constraints: Parameter name -> its one distribution, as a list of
            one: ``{type: values, values: [...]}`` (enumerated: every value
            is a case, and several such parameters their product),
            ``{type: uniform, low, high}`` or ``{type: normal, mean, std,
            low?, high?}`` (drawn ``samples`` times per case).
        derived: Parameter name -> an expression (the relations' grammar)
            over other parameters: its value in each case, worked out from
            the enumerated values and the defaults.  A Euro NCAP CCRm target
            speed tied to the VUT's.
        relations: Conditions every case must meet (``sweep.relations``):
            a combination they do not hold for is dropped.
        tags: Tag name -> a condition (the relations' grammar): each case
            carries every tag whose condition holds for it
            (``scenario.case_tags``), and ``sweep.case_tags_filter`` keeps the
            cases carrying one of the tags it lists.
        samples: How many times each case is drawn (``None``: once).
        seed: The draws' seed (``None``: the run's).
    """

    constraints: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    derived: dict[str, str] = Field(default_factory=dict)
    relations: list[str] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    samples: Optional[int] = None
    seed: Optional[int] = None

    _counts_not_bools = field_validator("samples", "seed", mode="before")(_refuse_bool)

    @property
    def empty(self) -> bool:
        """Whether it says nothing a sweep would read."""
        return not (self.constraints or self.derived or self.relations or self.tags)

    def to_dict(self) -> dict[str, Any]:
        """As the document stores it: the sections it has, the others left out."""
        out = cast(dict[str, Any], self.model_dump(mode="json", exclude_none=True))
        return {key: value for key, value in out.items() if value not in ({}, [])}


# ---------------------------------------------------------------------------
# Ids derived from where a node stands
# ---------------------------------------------------------------------------


#: The nodes whose id is optional in a document.
_ID_NODES: tuple[type[BaseModel], ...] = (ConstraintNode, ConditionNode, ActionNode)


def _model_types(annotation: Any) -> list[type[BaseModel]]:
    """The models *annotation* names: directly, as a member of an
    ``Optional`` / ``Union`` / ``Annotated``, or as a ``list`` item or a
    ``dict`` value."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    args = get_args(annotation)
    if typing.get_origin(annotation) is dict:
        args = args[-1:]
    elif typing.get_origin(annotation) is Annotated:
        args = args[:1]
    return [model for arg in args for model in _model_types(arg)]


@functools.cache
def _id_fields(model: type[BaseModel]) -> tuple[str, ...]:
    """The fields of *model* that can hold, at any depth, a node whose id
    is optional: the only ones :func:`_walk_nodes` reads."""
    return tuple(
        name
        for name, info in model.model_fields.items()
        if any(_holds_id_nodes(m, set()) for m in _model_types(info.annotation))
    )


def _holds_id_nodes(model: type[BaseModel], seen: set[type[BaseModel]]) -> bool:
    if issubclass(model, _ID_NODES):
        return True
    if model in seen:
        return False
    seen.add(model)
    return any(
        _holds_id_nodes(m, seen)
        for info in model.model_fields.values()
        for m in _model_types(info.annotation)
    )


#: Each node the document being read is given no id, through its random
#: default (:func:`_default_id`); ``None`` outside a read.
_READING: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar(
    "_READING", default=None
)


def _default_id(prefix: str) -> str:
    """A node's id when it is given none: :func:`new_object_id`'s, noted
    when a document is being read so that the read derives it instead."""
    node_id = new_object_id(prefix)
    pending = _READING.get()
    if pending is not None:
        pending.add(node_id)
    return node_id


def _walk_nodes(value: Any, path: str, visit: Callable[[BaseModel, str], None]) -> None:
    """Call *visit* for each node whose id is optional in *value*, with its
    place by field name (``actions[0].trigger``), in document order."""
    if isinstance(value, BaseModel):
        if isinstance(value, _ID_NODES):
            visit(value, path)
        for name in _id_fields(type(value)):
            child = getattr(value, name)
            if child is not None:
                _walk_nodes(child, f"{path}.{name}" if path else name, visit)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _walk_nodes(item, f"{path}[{index}]", visit)
    elif isinstance(value, dict):
        for key, item in value.items():
            _walk_nodes(item, f"{path}.{key}", visit)


def _derive_ids(document: BaseModel, pending: set[str]) -> None:
    """Give each node of *document* read without an id (its id one of
    *pending*) :func:`derived_object_id` of its place, never an id another
    node has: a clash draws again from the same path."""
    missing: list[tuple[BaseModel, str, str]] = []
    taken: set[str] = set()

    def note(node: BaseModel, path: str) -> None:
        node_id = cast(str, getattr(node, "id"))
        if node_id in pending and "id" not in node.model_fields_set:
            missing.append((node, path, node_id[: node_id.index("_")]))
        else:
            taken.add(node_id)

    _walk_nodes(document, "", note)
    for node, path, prefix in missing:
        attempt = 0
        while (derived := derived_object_id(prefix, path, attempt)) in taken:
            attempt += 1
        taken.add(derived)
        # Not an assignment, which would validate the whole node again; the
        # id is then the node's own, as one written in the file is.
        object.__setattr__(node, "id", derived)
        node.model_fields_set.add("id")


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


class ScenarioDocument(_Node):
    """The complete, canonical description of one authored scenario."""

    version: int = DOCUMENT_FORMAT_VERSION
    id: str = "new_scenario"
    title: str = "New scenario"
    description: str = ""
    #: Seconds; may be an expression over :attr:`parameters`.
    timeout_seconds: NumberOrExpression = 30.0
    map: MapRef = Field(default_factory=MapRef)
    entities: list[Entity] = Field(default_factory=list)
    #: Entities chosen while the scenario runs, which entity fields may name
    #: (:class:`EntitySelector`); empty for a document with none.
    selectors: list[EntitySelector] = Field(default_factory=list)
    actions: list[ActionNode] = Field(default_factory=list)
    assertions: Assertions = Field(default_factory=Assertions)
    #: A logical scenario's route search; ``None`` for a scenario whose ego
    #: spawns where :attr:`entities` say.
    route: Optional[RouteSearch] = None
    #: A logical scenario's gate: when it passes over all its runs; ``None``
    #: judges none (``docs/gate.md``).
    gate: Optional[GateSpec] = None
    #: The numbers the document is written in, which expressions read
    #: (:mod:`.parameters`); empty for a document with none.
    parameters: list[DocumentParameter] = Field(default_factory=list)
    #: The values a sweep runs the parameters at; ``None`` runs the
    #: defaults only.
    sweep: Optional[DocumentSweep] = None
    ui: UiLayout = Field(default_factory=UiLayout)

    _version_not_a_bool = field_validator("version", mode="before")(_refuse_bool)

    @model_validator(mode="before")
    @classmethod
    def _migrate(cls, data: Any) -> Any:
        """A document in an older format, brought to the current one
        (:mod:`.document_migrations`); one in a newer format is refused.

        """
        if not isinstance(data, Mapping):
            return data
        if document_format(data) == DOCUMENT_FORMAT_VERSION:
            return data
        return migrate_document(data, DOCUMENT_FORMAT_VERSION)

    @model_validator(mode="wrap")
    @classmethod
    def _derive_missing_ids(
        cls, data: Any, handler: ModelWrapValidatorHandler[Any], info: ValidationInfo
    ) -> Any:
        """Give each action, condition and constraint the data read gives no
        id the one its place derives (:func:`derived_object_id`), so one
        file reads the same -- the same ids, digest and condition labels --
        every time.

        Only a node read from the data: one built in code before it keeps
        the random id it was given, and so does one an assignment to a
        field of the document gives (``info.field_name`` names the field),
        which leaves the document's other fields as they are.  A document
        whose nodes all have ids costs no walk at all.
        """
        if info.field_name is not None:
            return handler(data)
        pending: set[str] = set()
        token = _READING.set(pending)
        try:
            document = handler(data)
        finally:
            _READING.reset(token)
        if pending and isinstance(document, BaseModel):
            _derive_ids(document, pending)
        return document

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID_PATTERN.fullmatch(value):
            raise ValueError(
                f"Scenario id {value!r} must be lower_snake_case starting with a letter."
            )
        return value

    # -- lookups --------------------------------------------------------

    def entity(self, entity_id: str) -> Optional[Entity]:
        """Return the entity with *entity_id*, or ``None``."""
        return next((e for e in self.entities if e.id == entity_id), None)

    def action(self, action_id: str) -> Optional[ActionNode]:
        """Return the action with *action_id*, or ``None``."""
        return next((a for a in self.actions if a.id == action_id), None)

    def parameter(self, name: str) -> Optional[DocumentParameter]:
        """Return the parameter named *name*, or ``None``."""
        return next((p for p in self.parameters if p.name == name), None)

    def is_enabled(
        self,
        node: "Entity | ActionNode",
        params: "Optional[dict[str, Any]]" = None,
    ) -> bool:
        """Whether *node* takes part in the case *params* sets (the
        parameters' defaults where it sets none).

        An entity or an action is out of the case when its ``enabled`` is
        false or an expression 0 there; an action is out with its entity
        too (:func:`action_entity`: an environment action has none).  An
        expression with no value there (the validator reports it) reads as
        enabled.  What the editor greys a card by.
        """
        from .parameters import (  # noqa: PLC0415 -- parameters imports models lazily
            ExpressionError,
            parameter_values,
            substitute,
        )

        def flag(value: "bool | str", values: dict[str, float]) -> bool:
            if isinstance(value, bool):
                return value
            try:
                return bool(substitute(value, values) != 0)
            except (ExpressionError, TypeError, ValueError):
                return True

        try:
            values = parameter_values(self, params)
        except ValueError:
            values = parameter_values(self)
        if not flag(node.enabled, values):
            return False
        owner = action_entity(node) if isinstance(node, ActionNode) else None
        if owner is not None:
            entity = self.entity(owner)
            if entity is not None and not flag(entity.enabled, values):
                return False
        return True

    def disabled_entity_ids(self) -> "tuple[str, ...]":
        """The ids of the non-ego entities whose ``enabled`` is ``false``, in
        document order: those :func:`~.compiler.compile_document` leaves out
        (the ego cannot be disabled).  An expression is not ``false``: on a
        concrete document (:func:`~.parameters.resolve_document`) it is a
        flag."""
        return tuple(
            e.id for e in self.entities if e.kind != "ego" and e.enabled is False
        )

    def disabled_action_ids(self) -> "tuple[str, ...]":
        """The ids of the actions :func:`~.compiler.compile_document` leaves
        out, in document order: those whose ``enabled`` is ``false``, and
        every action of a disabled entity (:meth:`disabled_entity_ids`)."""
        entities = self.disabled_entity_ids()
        return tuple(
            a.id
            for a in self.actions
            if a.enabled is False or action_entity(a) in entities
        )

    @property
    def ego(self) -> Optional[Entity]:
        """Return the ego entity, or ``None`` when the document has none."""
        return next((e for e in self.entities if e.kind == "ego"), None)

    def condition(self, node_id: str) -> Optional[ConditionNode]:
        """Return any condition node in the document by id."""
        for root in self.condition_roots():
            found = root.find(node_id)
            if found is not None:
                return found
        return None

    def condition_roots(self) -> list[ConditionNode]:
        """Return every condition tree root.

        Action triggers, the actions' waypoint conditions, then the
        assertions.
        """
        roots = [a.trigger for a in self.actions if a.trigger is not None]
        roots.extend(
            gate.condition for a in self.actions for gate in a.advance_conditions
        )
        for _verdict, conditions in self.assertions.by_verdict():
            roots.extend(conditions)
        return roots

    def vertex_condition_of(
        self, node_id: str
    ) -> Optional[tuple[ActionNode, VertexCondition]]:
        """Return the action and the waypoint condition *node_id* belongs to.

        ``None`` for a condition anywhere else -- a trigger, an assertion -- or
        for an id that names no condition at all.
        """
        for action in self.actions:
            for gate in action.advance_conditions:
                if gate.condition.find(node_id) is not None:
                    return action, gate
        return None

    # -- lanelet slots --------------------------------------------------

    def lanelet_slots(self) -> "list[LaneletSlot]":
        """Return every place this document names a lanelet, in a stable order.

        Entity spawns come first, then goals, then the lanelet parameters of
        actions and of conditions.  The order is what decides which slot a
        sweep drives when several are searched -- the sweeper enumerates one
        target key per run -- so it is document order, not the order a template
        happens to render in.
        """
        from .registry import (  # noqa: PLC0415 -- see the module docstring
            get_condition_spec,
            searchable_lanelet_fields,
        )

        slots: list[LaneletSlot] = []
        for entity in self.entities:
            name = entity.display_name
            slots.append(
                LaneletSlot(
                    key=f"{entity.id}.spawn",
                    owner_id=entity.id,
                    holder=entity.spawn,
                    field="spawn",
                    title=name,
                    role="spawn",
                    place="spawn",
                    of_entity=True,
                )
            )
            if entity.goal is not None:
                slots.append(
                    LaneletSlot(
                        key=f"{entity.id}.goal",
                        owner_id=entity.id,
                        holder=entity.goal,
                        field="goal",
                        title=name,
                        role="goal",
                        place="goal",
                        of_entity=True,
                    )
                )
        for action in self.actions:
            for spec_field in searchable_lanelet_fields(get_action_spec(action.type)):
                slots.append(
                    LaneletSlot(
                        key=f"{action.id}.{spec_field.name}",
                        owner_id=action.id,
                        holder=action,
                        field=spec_field.name,
                        title=action.title or action.type,
                        role=spec_field.label,
                        place=spec_field.place,
                    )
                )
        for root in self.condition_roots():
            for node in root.walk():
                spec = get_condition_spec(node.type)
                for spec_field in searchable_lanelet_fields(spec):
                    slots.append(
                        LaneletSlot(
                            key=f"{node.id}.{spec_field.name}",
                            owner_id=node.id,
                            holder=node,
                            field=spec_field.name,
                            title=spec.title if spec is not None else node.type,
                            role=spec_field.label,
                            place=spec_field.place,
                        )
                    )
        return slots

    def lanelet_slot(
        self, key: str, *, create: bool = False
    ) -> "Optional[LaneletSlot]":
        """Return the lanelet slot addressed by *key*, or ``None``.

        An ego that has no goal yet has no goal slot in the document.  *create*
        gives it one, which is what letting someone search for a goal before
        pinning one takes: the search is how the goal is chosen, so it cannot
        require the goal to already be chosen.  Without *create* the same key
        answers with a **detached** slot -- a default nothing on the document
        holds -- so a template can render the controls for a goal that does not
        exist yet.  Anything that writes has to pass ``create=True``, or the
        write lands on an object the document has already forgotten.
        """
        for slot in self.lanelet_slots():
            if slot.key == key:
                return slot
        owner_id, _, field = key.rpartition(".")
        entity = self.entity(owner_id)
        if field == "goal" and entity is not None:
            if create:
                entity.goal = GoalSpec()
                return self.lanelet_slot(key)
            return LaneletSlot(
                key=key,
                owner_id=entity.id,
                holder=GoalSpec(),
                field="goal",
                title=entity.display_name,
                role="goal",
                place="goal",
                of_entity=True,
            )
        return None

    # -- route search ---------------------------------------------------

    def route_anchors(self) -> list[str]:
        """The anchors whose route s needs the map
        (:func:`~autoware_carla_scenario.route.model.anchor_needs_map`) that
        this scenario reads on its route, each once, in order: its ego stops'
        and kerb pass's, its route vertices' and route poses' (a routing
        card's along the route, an arrive-together card's, a spawn or zone
        card's, a condition's place), and its route conditions' (route
        progress, route arrival time), a selector's ``where`` too.  A card
        left out (``enabled`` false, or an action of an entity so;
        :meth:`disabled_action_ids`) is not read, nor are its trigger and
        waypoint conditions; the assertions and the selectors are always
        read.  Read on the document as written, an
        ``enabled`` expression (``${on}``) is not false: its card is read in
        every case, as the expansion's ``sweep.route`` and a run that is not
        expanded read it alike (:meth:`route_search_dict`).  A route row
        that does not parse as written -- an expression in one of its fields
        (``ds: ${gap}``) -- gives the ``anchor`` it states; an anchor that is
        not one is left out: a typo, which the validator reports, or an
        expression (``junction:${k}:stop``), which no case is searched on.
        """
        from ..route.model import anchor_needs_map  # noqa: PLC0415
        from ..trajectory.authoring import parse_route_vertices  # noqa: PLC0415

        found: list[str] = []

        def take(anchor: Any) -> None:
            if not isinstance(anchor, str):
                return
            text = anchor.strip()
            try:
                needs = anchor_needs_map(text)
            except ValueError:
                return
            if needs and text not in found:
                found.append(text)

        def stated_anchor(row: Any) -> Any:
            # A row that does not parse as written: most often one with an
            # expression in another field (``ds: ${gap}``), which parses
            # only once a case resolves it.  Its anchor is read as stated,
            # so the document as written gives the anchors a case's
            # concrete one does (an ``anchor`` that is itself an
            # expression is no anchor, and take() leaves it out).
            if isinstance(row, Mapping):
                return row.get("anchor")
            if isinstance(row, str):
                stated = [
                    token.partition("=")[2]
                    for token in row.replace(",", " ").split()
                    if token.startswith("anchor=")
                ]
                return stated[-1] if stated else None
            return None

        def take_rows(value: Any) -> None:
            if not value:
                return
            if isinstance(value, str):
                raw_rows: list[Any] = [
                    line.strip()
                    for line in value.splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
            elif isinstance(value, (list, tuple)):
                raw_rows = list(value)
            else:
                return
            # Row by row: one that does not parse leaves the others' anchors.
            for raw_row in raw_rows:
                try:
                    (row,) = parse_route_vertices([raw_row])
                except ValueError:
                    take(stated_anchor(raw_row))
                    continue
                take(row.get("anchor"))

        route = self.route
        if route is None:
            return found
        for stop in route.ego_stops:
            take(stop.anchor)
        if route.kerb_pass is not None:
            take(route.kerb_pass.from_anchor)
            take(route.kerb_pass.to_anchor)
        left_out = self.disabled_action_ids()
        kept = [a for a in self.actions if a.id not in left_out]
        for action in kept:
            params = action.params
            if action.type == "routing":
                take_rows(params.get("route_vertices"))
            for key in ("position", "partner_position", "route_pose"):
                take_rows(params.get(key))
        # condition_roots()'s order, without the left-out actions' trees.
        roots = [a.trigger for a in kept if a.trigger is not None]
        roots.extend(gate.condition for a in kept for gate in a.advance_conditions)
        for _verdict, conditions in self.assertions.by_verdict():
            roots.extend(conditions)
        # The selectors' where trees are checked every tick of every run.
        roots.extend(s.where for s in self.selectors if s.where is not None)
        for root in roots:
            for node in root.walk():
                take_rows(node.params.get("route_pose"))
                if node.type in ("route_progress", "route_arrival_time"):
                    take(node.params.get("anchor"))
        return found

    def route_search_dict(
        self, anchors: "Optional[Sequence[str]]" = None
    ) -> Optional[dict[str, Any]]:
        """The ``sweep.route`` mapping of this scenario's route search
        (:meth:`RouteSearch.to_sweep_dict`) with the map anchors the
        scenario reads on it (:meth:`route_anchors`) as its ``anchors``:
        a match on which one does not resolve is skipped, by an expansion
        and by a run alike.  ``None`` without a route search.

        *anchors*, when given, replaces :meth:`route_anchors`: a run, whose
        document is a case's concrete one, passes the anchors of the
        document as written -- those the expansion's ``sweep.route`` has --
        so that a card whose ``enabled`` expression is false in the case
        still counts, and the matches skipped agree."""
        if self.route is None:
            return None
        out = self.route.to_sweep_dict()
        anchors = list(self.route_anchors() if anchors is None else anchors)
        if anchors:
            out["anchors"] = anchors
        return out

    def searched_lanelet_slots(self) -> "list[LaneletSlot]":
        """Return the slots whose lanelet is left to the constraint sweeper."""
        return [slot for slot in self.lanelet_slots() if slot.searching]

    def derived_lanelet_slots(self) -> "list[LaneletSlot]":
        """Return the slots whose lanelet a binding derives from the sweep's pick."""
        return [slot for slot in self.lanelet_slots() if slot.deriving]

    # -- layout ---------------------------------------------------------

    def ordered_entities(self) -> list[Entity]:
        """Return entities in the canvas' actor order, ego first by default."""
        order = {eid: i for i, eid in enumerate(self.ui.actor_order)}
        fallback = len(order)
        return sorted(
            self.entities,
            key=lambda e: (order.get(e.id, fallback), 0 if e.kind == "ego" else 1),
        )

    def lane_members(self, entity_id: Optional[str]) -> list[ActionNode]:
        """Return the actions drawn in a lane, in document order.

        The lane is an actor's when *entity_id* names one, and the
        environment's when it is ``None``.  Document order is insertion order,
        which is what the init cell wants: its phase has no columns to sort by.
        """
        if entity_id is None:
            return [a for a in self.actions if action_entity(a) is None]
        return [a for a in self.actions if action_entity(a) == entity_id]

    def actions_for(self, entity_id: str) -> list[ActionNode]:
        """Return the actions *entity_id* performs, in column order."""
        owned = self.lane_members(entity_id)
        return sorted(owned, key=lambda a: (self.ui.column_of(a.id), a.id))

    def environment_actions(self) -> list[ActionNode]:
        """Return the actions that belong to the environment, in column order.

        Two kinds end up here.  An action whose *type* acts on the world rather
        than on a vehicle -- setting traffic lights, for instance -- belongs
        here whatever its ``actor`` says, because the runtime ignores that field
        for it.  An action that merely has no actor yet belongs here too: it is
        invalid and has to stay reachable, and a card nothing draws cannot be
        fixed.
        """
        loose = self.lane_members(None)
        return sorted(loose, key=lambda a: (self.ui.column_of(a.id), a.id))

    def action_dependencies(self) -> dict[str, set[str]]:
        """Action id -> the ids of the actions its trigger waits on.

        Only triggers are walked: an assertion that waits on an action says
        nothing about when the action runs.
        """
        found: dict[str, set[str]] = {}
        for action in self.actions:
            if action.trigger is None:
                continue
            needs = {
                ref
                for node in action.trigger.walk()
                for ref in condition_refs(node, "action")
            }
            if needs:
                found[action.id] = needs
        return found

    def init_actions(self, entity_id: Optional[str]) -> list[ActionNode]:
        """Return the lane's initialization actions, in a stable order.

        The init phase has no steps: it runs once, from the ego spawning until
        it reports ready, and nothing inside it is ordered by a column.  So the
        cards are a set, drawn in one cell, and they are kept out of
        :meth:`action_slots` -- a card cannot be in the phase before the loop
        and at a step of it at the same time.
        """
        return [a for a in self.lane_members(entity_id) if a.phase == "init"]

    def action_slots(self, entity_id: Optional[str]) -> "list[list[ActionNode]]":
        """Return the lane as one list of actions per step, empty steps included.

        A step is a *set* of actions, not one action: every action is armed from
        the first tick and fires when its own trigger says so, so actions that
        nothing sequences really do run alongside each other.  Drawing them
        stacked in one column says that; spreading them across columns would
        draw an order the runtime does not have.

        The gaps matter too.  A reaction belongs in a later step than the action
        that provokes it even when its own actor does nothing in between -- an
        ego that swerves *after* NPC1 cuts in reads as a reaction only if its
        card is further right.
        """
        lane = self.actions_for(entity_id) if entity_id else self.environment_actions()
        slots: list[list[ActionNode]] = []
        for action in lane:
            if action.phase == "init":
                # Drawn in the init cell instead; it is not a step of the run.
                continue
            column = self.ui.column_of(action.id)
            while len(slots) <= column:
                slots.append([])
            slots[column].append(action)
        return slots

    def step_count(self) -> int:
        """Return how many steps the ruler has to number.

        As long as the busiest track, or the lane that runs past the last
        numbered step would have unlabelled slots.  Every lane carries one
        column that is not a step of its own -- the "add" control at its end --
        and no lane carries any other, so a step number means the same column
        on all of them.
        """
        trailing_add = 1
        widths = [
            len(self.action_slots(entity.id)) for entity in self.ordered_entities()
        ]
        widths += [
            len(self.action_slots(None)),
            len(self.assertions.pass_conditions),
            len(self.assertions.fail_conditions),
            len(self.assertions.invalid_conditions),
        ]
        return max(widths, default=0) + trailing_add

    def enforce_dependency_order(self) -> None:
        """Push actions right until every trigger's dependencies are behind it.

        The step axis only means something if a dependency is visibly earlier
        than what waits on it: an action triggered by "the cut-in has completed"
        cannot share a step with the cut-in, because within one step nothing is
        ordered.  Actions are only ever moved *later*, so a layout is repaired
        rather than rearranged.

        A cycle -- two actions each waiting on the other, which can never fire
        at runtime either -- leaves the layout untouched for
        :mod:`.validator` to report.

        Only the run's steps have columns.  An init action has none -- its
        phase runs once, before the first step -- so waiting on one sets no
        floor: what waits on it is already after it in step 1 (#3477).  Read
        as column 0, it pushed its dependent to step 2 and kept it there.
        """
        dependencies = self.action_dependencies()
        if not dependencies:
            return

        columns = {
            a.id: self.ui.column_of(a.id) for a in self.actions if a.phase != "init"
        }
        for _ in range(len(self.actions) + 1):
            moved = False
            for action_id, needs in dependencies.items():
                if action_id not in columns:
                    continue
                floor = max(
                    (columns[need] for need in needs if need in columns), default=-1
                )
                if columns[action_id] <= floor:
                    columns[action_id] = floor + 1
                    moved = True
            if not moved:
                break
        else:
            return

        for action_id, column in columns.items():
            if column != self.ui.column_of(action_id):
                self.ui.set_column(action_id, column)

    def sync_layout(self) -> None:
        """Make :attr:`ui` consistent with the semantic content.

        Adds newly created entities to the actor order, drops stale entries,
        and gives every action a column hint.  Purely cosmetic -- it is safe
        to call at any time and never changes scenario semantics.
        """
        known = [e.id for e in self.entities]
        self.ui.actor_order = [e for e in self.ui.actor_order if e in known]
        self.ui.actor_order.extend(e for e in known if e not in self.ui.actor_order)

        # An environment action's actor is meaningless -- nothing builds with
        # it -- so it is dropped rather than left in the file to imply that some
        # vehicle performs it.
        for action in self.actions:
            if is_environment_action(action):
                action.actor = None

        # An init action has no column: its phase runs once, before the loop and
        # before any step exists.  Leaving it in the numbering gave it step 1
        # and pushed the run's own first card to step 2, so the grid disagreed
        # with the phase about what happens first.
        stepped = [a for a in self.actions if a.phase != "init"]
        object_ids = {a.id for a in stepped}
        self.ui.nodes = {k: v for k, v in self.ui.nodes.items() if k in object_ids}
        for owner in [*known, None]:
            for column, action in enumerate(
                [a for a in stepped if (a.actor or None) == owner]
            ):
                if action.id not in self.ui.nodes:
                    self.ui.set_column(action.id, column)
        self.enforce_dependency_order()

    # -- serialisation --------------------------------------------------

    def to_yaml_dict(self) -> dict[str, Any]:
        """Return a plain, YAML-friendly dict (aliases applied, defaults kept).

        A document with no route search says nothing about one, as it did
        before routes existed; a route search leaves its unset bounds out.
        Likewise a document with no gate, and a gate its unset thresholds,
        and a document with no parameters or no sweep or no invalid
        conditions, an entity with no colour, no specified vehicle or a
        ``standing`` posture, a
        map whose OpenDRIVE is not generated, and an
        entity or an action that is ``enabled`` (the default):
        a document written before
        they existed dumps (and digests) as it did.
        """
        out = self.model_dump(mode="json", by_alias=True)
        # Written only where it says something: a document from before the
        # switch existed dumps (and digests) as it did.
        for entity, model in zip(out["entities"], self.entities):
            if entity.get("enabled") is True:
                entity.pop("enabled")
            if entity.get("color") is None:
                entity.pop("color", None)
            if entity.get("specified_vehicle") is None:
                entity.pop("specified_vehicle", None)
            if entity.get("posture") == "standing":
                entity.pop("posture", None)
            if isinstance(model.kind, KindChoice):
                # The model is each choice's: what the entity holds is no
                # one's, and a choice says only what it sets.
                if "vehicle_type" not in model.model_fields_set:
                    entity.pop("vehicle_type", None)
                if entity.get("size") is None:
                    entity.pop("size", None)
                for option in entity["kind"]["choices"]:
                    for key in KIND_MODEL_FIELDS:
                        if option.get(key) is None:
                            option.pop(key, None)
        if out["map"].get("generate_xodr") is False:
            out["map"].pop("generate_xodr")
        for action in out["actions"]:
            if action.get("enabled") is True:
                action.pop("enabled")
        if not self.assertions.invalid_conditions:
            # Written only when there is one: a document from before invalid
            # conditions existed dumps (and digests) as it did.
            out["assertions"].pop("invalid", None)
        if not self.parameters:
            out.pop("parameters", None)
        if not self.selectors:
            # Written only when there is one, as the parameters: a document
            # from before selectors existed dumps (and digests) as it did.
            out.pop("selectors", None)
        if self.sweep is None:
            out.pop("sweep", None)
        else:
            out["sweep"] = self.sweep.to_dict()
        if self.route is None:
            out.pop("route", None)
        else:
            out["route"] = self.route.to_sweep_dict()
        if self.gate is None:
            out.pop("gate", None)
        else:
            out["gate"] = self.gate.to_dict()
        return out


def read_document(data: Any) -> ScenarioDocument:
    """*data* as a :class:`ScenarioDocument`, as ``model_validate`` reads it,
    except that a document in a format newer than
    :data:`DOCUMENT_FORMAT_VERSION`, or whose ``version`` is no format, raises
    :class:`~.document_migrations.DocumentFormatError` itself: from the model
    (``_migrate``) pydantic would wrap it into a :class:`ValidationError`,
    which reads as a document with a typo, not one a newer release wrote
    (#4589).

    Raises:
        DocumentFormatError: The document's format cannot be read.
        ValidationError: The document is not a scenario document.
    """
    if isinstance(data, Mapping):
        readable_format(data, DOCUMENT_FORMAT_VERSION)
    return ScenarioDocument.model_validate(data)
