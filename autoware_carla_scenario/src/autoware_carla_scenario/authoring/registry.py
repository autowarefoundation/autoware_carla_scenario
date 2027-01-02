"""Metadata that gives the Scenario IR its meaning -- and drives the whole GUI.

Actions, conditions, spawn constraints and bindings all grow over time.  If the
editor's templates branched on ``type`` the HTML would have to grow with them,
so instead every primitive is described *here*, in Python, by a small spec
object.  The templates render specs, not types: adding a primitive means adding
one entry below (and regenerating the builders with
:mod:`autoware_carla_scenario.authoring.codegen`), with no template change at all.

Each spec carries three things:

* how to **present** it -- title, category and, for conditions, a
  :class:`ConditionVisual` saying which parameters read as *subject*, *target*,
  *metric* and *value* so the swimlane can render ``NPC1 -> Ego | Distance | < 20 m``;
* how to **edit** it -- an ordered tuple of :class:`FieldSpec` the inspector
  turns into form controls;
* how to **build** it -- the *existing* runtime class it builds (``target``)
  and the name of the builder :mod:`autoware_carla_scenario.authoring.codegen`
  generates for it from that class's constructor.

Importing this module must stay free of CARLA and lanelet2: it is imported by
the editor process, which never talks to a simulator.
"""

from __future__ import annotations

import copy
import re

# Free to import: `action_state` holds nothing but the enum, which is why it
# is a top-level module. Spelling these values out again -- as the comparison
# and traffic-light mirrors below have to, because their sources drag in CARLA
# -- would let a renamed state leave a dead option in the editor that only
# fails when the scenario is built.
from ..action_state import ActionState

# Free to import for the same reason: metrics reads CARLA only when a metric
# is read, so the Metric card's options are the metrics themselves.
from ..metrics import BUILT_IN_METRICS

# Free to import: `seed` imports nothing but the standard library (and
# value_text, which imports nothing else).  Every
# seed field is bounded by MAX_SEED, as its constructor's check_seed is.
from ..seed import MAX_SEED

# Free to import: `route.model` is the route search as data, which the editor
# reads with no map (route/__init__.py).  A placement's sides are its own.
from ..route.model import PLACEMENT_SIDE_ALIASES, PLACEMENT_SIDES, TRAFFIC_SIDES
from dataclasses import dataclass, replace
from collections.abc import Iterator
from typing import Any, Literal, Optional

__all__ = [
    "ActionSpec",
    "ArgumentCase",
    "BuiltArgument",
    "BuiltPart",
    "ArgumentChoice",
    "BindingSpec",
    "ConditionSpec",
    "ConstraintSpec",
    "FieldKind",
    "INT_KINDS",
    "LaneletPlace",
    "INT_LIST_KINDS",
    "SEARCHABLE_LANELET_KINDS",
    "searchable_lanelet_fields",
    "FieldSpec",
    "field_holders",
    "ConditionVisual",
    "REFERENCE_PATTERN",
    "SelectOption",
    "ACTION_PHASES",
    "COMPARISON_RULES",
    "PHASE_HELP",
    "rule_symbol",
    "TRAFFIC_LIGHT_STATES",
    "TRUTHY_VALUES",
    "FALSY_VALUES",
    "read_bool",
    "action_specs",
    "binding_specs",
    "condition_specs",
    "constraint_specs",
    "get_action_spec",
    "get_binding_spec",
    "get_condition_spec",
    "get_constraint_spec",
    "register_action_spec",
    "register_binding_spec",
    "register_condition_spec",
    "register_constraint_spec",
]

#: Form control the inspector renders for a field.  The template switches on
#: this closed set -- never on the primitive's ``type`` -- so the set only grows
#: when a genuinely new *kind of input* is needed.
FieldKind = Literal[
    "text",
    "int",
    "number",
    "bool",
    "select",
    "entity",
    # Entities of the document, several of them: a list of ids, each checked,
    # resolved and renamed as an ``entity`` field's is.  Picked in the
    # inspector from the document's entities, as an ``entity`` field is.
    "entity_list",
    # Ids of Lanelet2 primitives, singly or as a set.  They behave as an ``int``
    # and an ``int_list`` everywhere except the inspector, which replaces the
    # text box with the map: an id is not something anyone knows by heart, and
    # picking one off the drawing is the only way to choose it that does not
    # involve a second window.
    "lanelet",
    "lanelet_list",
    # Names another action in the document by id.  The only field kind that
    # makes an edge *between* two nodes of the AST rather than describing one,
    # which is what lets "after NPC1 finished cutting in" be a fact the document
    # states rather than something the canvas infers from card positions.
    "action",
    # Names a controller, or one of its phases, that the document declares under
    # `map.traffic_signal_controllers`.  Both behave as plain text everywhere
    # except the inspector, which offers the declared names instead of a box to
    # retype them into: they are the document's own vocabulary, so a typo is a
    # mistake the editor can decline to let anyone make.
    "signal_controller",
    "signal_phase",
    "int_list",
    "int_list_or_ref",
    # A polyline of map-frame vertices, ``[x, y, yaw]`` per row (see
    # :mod:`autoware_carla_scenario.trajectory.authoring`).  Kept in the
    # document as data and edited as text, one vertex per line: a recording
    # transcribes to hundreds of them, which no row of form controls could hold.
    "trajectory",
    # Vertices relative to an entity's lane, ``[ds, offset, d_lane, yaw]``
    # per row (OpenSCENARIO's RelativeLanePosition; see
    # :func:`autoware_carla_scenario.trajectory.authoring.parse_relative_vertices`).
    # Edited as text like ``trajectory``, with its own columns.
    "relative_lane_trajectory",
    # Vertices placed against the scenario's route (a logical scenario), one
    # mapping per vertex with a ``kind`` (see
    # :func:`autoware_carla_scenario.trajectory.authoring.parse_route_vertices`).
    # Edited as text, ``kind key=value ...`` per line.
    "route_trajectory",
    # An ordered list of records, each a mapping of its own typed fields
    # (:attr:`FieldSpec.item_fields`), edited as rows that can be added,
    # removed and reordered.  For a list whose order means something and whose
    # entries repeat -- NADE's adversities, the first to fire winning -- which
    # one field per entry cannot say.
    "record_list",
    # One record: a mapping of its own typed fields (:attr:`FieldSpec.item_fields`),
    # edited as one group of controls -- a point ``{x, y}`` in a body's frame,
    # which two loose number fields would split apart.  ``None`` when unset.
    "record",
]

#: Field kinds that hold one whole number, and those that hold a list of them.
#:
#: Named here because the compiler, the form parser and the validator each have
#: to branch on the same grouping: adding a kind meant editing three inline
#: tuples in lockstep, and missing one let an un-coerced string reach a builder,
#: or left the field unchecked entirely, with nothing to say which difference
#: was deliberate.
INT_KINDS: tuple[FieldKind, ...] = ("int", "lanelet")
INT_LIST_KINDS: tuple[FieldKind, ...] = ("int_list", "lanelet_list")

#: Field kinds whose lanelet may be handed to the lanelet-constraint sweeper
#: instead of being pinned.
#:
#: A search names *one* lanelet per run -- the sweeper enumerates matches and
#: runs the scenario once for each -- so it answers the question a ``lanelet``
#: field asks and not the one ``lanelet_list`` asks.  A set of lanelets ("stop
#: at any of these") is a different statement, and giving it the same control
#: would promise that a search fills the whole set.
SEARCHABLE_LANELET_KINDS: frozenset[str] = frozenset({"lanelet"})

#: The strings a hand-edited document may spell a true ``bool`` field with.
TRUTHY_VALUES = frozenset({"1", "true", "on", "yes"})

#: The strings that spell false, the counterpart of :data:`TRUTHY_VALUES`.
#: A ``bool`` field holds a real bool or one of these two sets' spellings and
#: nothing else: anything outside both (``"ture"``, ``"enabled"``, ``"2"``) is
#: a validation error, never a quiet ``False`` (#1459).
FALSY_VALUES = frozenset({"0", "false", "off", "no"})


def read_bool(value: Any) -> Optional[bool]:
    """Return the bool *value* spells, or ``None`` when it spells neither.

    A real bool is itself; a string or an int is read by its stripped,
    lower-cased text against :data:`TRUTHY_VALUES` and :data:`FALSY_VALUES`.
    Anything else -- a float, a list, a mapping, an unknown word -- spells
    neither.  Blank values are the caller's to handle first: for a nullable
    bool they mean "unset", which this cannot say.

    The validator, the compiler and the editor's form parser all read a
    ``bool`` field through this, so what one accepts the others do too.
    """
    if isinstance(value, bool):
        return value
    if not isinstance(value, (str, int)):
        return None
    text = str(value).strip().lower()
    if text in TRUTHY_VALUES:
        return True
    if text in FALSY_VALUES:
        return False
    return None


#: An OmegaConf interpolation such as ``${map.no_3d_model_lanelet_ids}``.  A
#: field whose kind ends in ``_or_ref`` keeps one of these verbatim so the
#: composed YAML resolves it at run time.  Match it with ``fullmatch``: its
#: ``$`` also matches before a final newline (#2414).
REFERENCE_PATTERN = re.compile(r"^\$\{[^}]+\}$")


#: Condition node shapes.  ``leaf`` takes no children, ``composite`` takes many,
#: ``wrapper`` takes exactly one.
ConditionKind = Literal["leaf", "composite", "wrapper"]

#: Constraint node shapes, mirroring the sweeper's parser.
ConstraintKind = Literal["leaf", "composite", "wrapper"]


@dataclass(frozen=True)
class SelectOption:
    """One choice of a ``select`` field.

    Attributes:
        value: What the document holds for it.
        label: How the editor shows it.
        aliases: Other words a document may write for it, read as *value*
            where the document is read (``offside`` for a placement's
            ``opposite``, ``route.model.PLACEMENT_SIDE_ALIASES``); the
            editor offers *value* only.
    """

    value: str
    label: str
    aliases: tuple[str, ...] = ()


#: What a lanelet-valued field names: where something starts, where something is
#: sent, or a place the scenario only watches.
#:
#: Declared by the spec rather than guessed from whatever holds the field: a
#: "Set Goal" action names a destination exactly as an ego's own goal does, and
#: a map that inferred the answer from the holder drew the two with different
#: glyphs.
LaneletPlace = Literal["spawn", "goal", "watched"]


@dataclass(frozen=True)
class FieldSpec:
    """One editable parameter of a primitive.

    Attributes:
        name: Key inside the node's ``params`` mapping.
        label: Human-facing label shown in the inspector.
        kind: Which control to render (see :data:`FieldKind`).
        default: Value used when the parameter is absent.
        options: Choices for ``select`` fields.
        unit: Unit suffix shown after the control (e.g. ``m``, ``s``).
        help: One-line hint rendered under the control.
        required: Whether the compiler rejects a missing/empty value.
        place: For a lanelet field, what kind of place it names -- see
            :data:`LaneletPlace`.  Read by the editor's map, which draws a
            destination differently from a place merely watched.
        item_fields: For a ``record_list`` field, the fields of each record;
            for a ``record`` field, of its one record -- checked and coerced
            as a primitive's own are.
        minimum: For a ``number`` or whole-number field, the least value it
            may hold, inclusive (``0.0``: not negative).  For an ``int_list``,
            the least each item may hold.
        exclusive_minimum: For a ``number`` or whole-number field, a value it
            must stay above (``0.0``: positive).  For an ``int_list``, a value
            each item must stay above.
        maximum: For a ``number`` or whole-number field, the most it may
            hold, inclusive.  For an ``int_list``, the most each item may hold.

    The bounds are the runtime's: a constructor that raises for a value is
    stated here, so the validator refuses the document that would carry it
    instead of the scenario failing as it starts (#1111).
    """

    name: str
    label: str
    kind: FieldKind = "text"
    default: Any = None
    options: tuple[SelectOption, ...] = ()
    unit: str = ""
    help: str = ""
    required: bool = True
    place: LaneletPlace = "watched"
    item_fields: tuple["FieldSpec", ...] = ()
    minimum: Optional[float] = None
    exclusive_minimum: Optional[float] = None
    maximum: Optional[float] = None


@dataclass(frozen=True)
class ConditionVisual:
    """How a condition reads as ``subject -> target | metric | rule value``.

    ``subject`` / ``target`` / ``value`` name *fields*; the canvas substitutes
    the node's current parameter values.  ``value_label`` supplies constant
    text for conditions whose right-hand side is not a number (``inside``,
    ``occurred``).  ``rule`` names the field holding the comparison operator.

    ``target_prefix`` says what a target that is not an entity *is*.  A bare
    number on a card is unreadable in a framework that speaks two coordinate
    systems: ``NPC1 -> 183`` could be a Lanelet2 lanelet or an OpenDRIVE road,
    and those are different things that happen to be written the same way.

    ``details`` names further fields to show beside the metric, each labelled by
    its own :class:`FieldSpec`.  They are for the parts of a condition that
    would otherwise be invisible on the canvas -- two conditions differing only
    in an unshown parameter must not render identically.
    """

    metric: str
    subject: Optional[str] = None
    target: Optional[str] = None
    target_prefix: str = ""
    rule: Optional[str] = None
    value: Optional[str] = None
    value_label: str = ""
    unit: str = ""
    details: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuiltPart:
    """One call to a built argument's constructor.

    ``args`` maps that constructor's keywords to the spec fields feeding them;
    ``constants`` supplies the keywords no field does, as source text.  A part
    with ``when_present`` set is left out at runtime when that field has no
    value, which is how an unset bound says "no rule" rather than "a rule
    comparing against nothing".
    """

    args: tuple[tuple[str, str], ...] = ()
    constants: tuple[tuple[str, str], ...] = ()
    when_present: str = ""
    #: Keywords filled from the compiled node rather than from a field, by
    #: name: ``("advance", "advance_conditions")`` passes the action's
    #: waypoint conditions, built into runtime conditions.  The names the
    #: generator knows are listed in its ``COMPILED_SOURCES``.
    sources: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class BuiltArgument:
    """A constructor argument the generator assembles instead of passing through.

    Most arguments are a field handed over as it stands, which the signature
    alone describes.  These are the ones it cannot: a pose built out of two
    fields and a literal, a list of comparison rules built out of four bounds,
    a lanelet id per item of a list field.  Saying it here rather than in a
    hand-written builder keeps the generator's checks -- fields that reach no
    argument, arguments nothing fills -- applying to these specs too.

    Three shapes, by which of the last three attributes is set:

    * one ``parts`` entry, no ``over`` -- a single value;
    * several ``parts`` -- a list, each part one item, absent ones dropped;
    * ``over`` -- a list, one item per element of that list field, which feeds
      ``item_kwarg``.
    """

    #: The constructor keyword this fills.
    kwarg: str
    #: What to call, as ``<relative module>:<name>``.
    target: str
    parts: tuple[BuiltPart, ...] = ()
    #: A list field to map over, one call per element.
    over: str = ""
    #: The keyword each element of ``over`` is passed as.
    item_kwarg: str = ""


@dataclass(frozen=True)
class ArgumentCase:
    """One branch of a discriminated constructor argument.

    Exactly one of ``constant`` and ``field`` says where the value comes from:
    a dotted path such as ``..actions:TrafficLightTarget.ALL``, or the name of
    a :class:`FieldSpec` whose value is passed through.
    """

    when: str
    constant: str = ""
    field: str = ""


@dataclass(frozen=True)
class ArgumentChoice:
    """A constructor argument whose source a ``select`` field chooses.

    Some runtime arguments are a union: ``TrafficSignalAction`` takes either a
    list of ids or ``TrafficLightTarget.ALL``.  An author picks between them
    with a select, so the mapping from that select to the argument is what the
    spec has to say -- and saying it here rather than in a hand-written builder
    is what lets the generator check that *every* option has a branch.  A new
    option with no case is the failure this exists to prevent: it used to fall
    into a builder's ``else`` and quietly produce the wrong kind of value.

    Attributes:
        kwarg: Constructor parameter being fed.
        discriminator: Name of the ``select`` field that chooses the branch.
        cases: One per option of *discriminator*, exhaustively.
    """

    kwarg: str
    discriminator: str
    cases: tuple[ArgumentCase, ...]


@dataclass(frozen=True)
class ActionSpec:
    """Everything the editor and compiler need to know about one action type."""

    type_id: str
    title: str
    category: str
    builder: str
    #: Runtime class this builds, as ``<relative module>:<name>``.  Every spec
    #: names one, and the builder named above is *generated* from the
    #: constructor's signature by :mod:`autoware_carla_scenario.authoring.codegen`
    #: (``test_authoring_registry`` enforces both).
    target: str = ""
    #: Field name -> constructor keyword, for the pairs that differ.  Fields
    #: whose name already matches the constructor need no entry.  A field
    #: named in more than one entry feeds every keyword it is mapped to: the
    #: Speed card's subject is both the entity measured and the one whose
    #: heading the components are measured along.
    argmap: tuple[tuple[str, str], ...] = ()
    #: Constructor arguments a select field chooses the source of.
    choices: tuple[ArgumentChoice, ...] = ()
    #: Constructor arguments the generator assembles rather than passes through.
    builds: tuple[BuiltArgument, ...] = ()
    #: Constructor keyword -> a value the spec fixes and the editor does not
    #: offer, as source text: a literal (``0.0``) or a dotted constant
    #: (``..conditions:SpeedCoordinateSystem.ENTITY``), resolved at generation.
    constants: tuple[tuple[str, str], ...] = ()
    fields: tuple[FieldSpec, ...] = ()
    #: What the action acts on. ``actor`` actions are performed *by* a vehicle
    #: and belong to its track; ``environment`` actions change the world around
    #: every vehicle -- traffic lights, for instance -- and belong to the
    #: environment track. The distinction is the action type's, not the
    #: author's: giving a traffic light an actor used to move its card into that
    #: vehicle's lane while the runtime, which never reads the field, went on
    #: setting the same lights.
    scope: Literal["actor", "environment"] = "actor"
    #: Entity kinds that may perform this action.  Read by the validator, so a
    #: pedestrian asked to change lane is a document error rather than a
    #: warning in a run's log -- and so the rule lives with the action rather
    #: than as a list of type ids the validator would have to be kept in step
    #: with.  Ignored for an ``environment`` action, which has no actor.
    actor_kinds: tuple[str, ...] = ("ego", "vehicle")
    #: ``instant`` renders as a diamond on the swimlane, ``continuous`` as a bar.
    visual_kind: Literal["instant", "continuous"] = "instant"
    #: An ``actor`` action whose actor may be left out: it then acts on the
    #: world (a Spawn or Despawn card for a prop, by name) and belongs to the
    #: environment track.
    actor_optional: bool = False
    #: The phase a freshly added card lands in.  ``init`` for anything the run
    #: has to be set up with rather than driven by -- a goal, the starting state
    #: of the lights.
    default_phase: Literal["init", "pre_tick", "post_tick"] = "pre_tick"
    #: Whether the action follows a list of vertices that can carry waypoint
    #: conditions (:attr:`~autoware_carla_scenario.authoring.models.ActionNode.advance_conditions`).
    #: The editor offers them, and the validator accepts them, only then.
    vertex_conditions: bool = False
    description: str = ""

    @property
    def actor_required(self) -> bool:
        """Whether this action needs a vehicle to perform it."""
        return self.scope == "actor" and not self.actor_optional


def field_holders(
    fields: "tuple[FieldSpec, ...]", params: "dict[str, Any]"
) -> "Iterator[tuple[FieldSpec, dict[str, Any]]]":
    """Yield every field of *fields* with the mapping that holds its value.

    A ``record_list`` field is not yielded itself: each of its records yields
    its own fields, with the record as the holder (a ``record`` field's one
    record likewise).  For whatever looks for a kind of field -- entity
    references, action references -- so a reference written in a record is
    found as one written at the top level is.
    """
    for spec in fields:
        if spec.kind == "record_list":
            for row in params.get(spec.name) or ():
                if isinstance(row, dict):
                    yield from field_holders(spec.item_fields, row)
        elif spec.kind == "record":
            record = params.get(spec.name)
            if isinstance(record, dict):
                yield from field_holders(spec.item_fields, record)
        else:
            yield spec, params


@dataclass(frozen=True)
class ConditionSpec:
    """Everything the editor and compiler need to know about one condition type."""

    type_id: str
    title: str
    category: str
    builder: str
    visual: ConditionVisual
    #: See :attr:`ActionSpec.target`.
    target: str = ""
    #: See :attr:`ActionSpec.argmap`.
    argmap: tuple[tuple[str, str], ...] = ()
    #: See :attr:`ActionSpec.choices`.
    choices: tuple[ArgumentChoice, ...] = ()
    #: See :attr:`ActionSpec.builds`.
    builds: tuple[BuiltArgument, ...] = ()
    #: See :attr:`ActionSpec.constants`.
    constants: tuple[tuple[str, str], ...] = ()
    fields: tuple[FieldSpec, ...] = ()
    kind: ConditionKind = "leaf"
    min_children: int = 0
    max_children: Optional[int] = 0
    description: str = ""

    @property
    def accepts_children(self) -> bool:
        """Whether the editor should offer an *Add condition* control."""
        return self.max_children is None or self.max_children > 0


@dataclass(frozen=True)
class ConstraintSpec:
    """One lanelet spawn-constraint type, mirroring the sweeper's parser."""

    type_id: str
    title: str
    category: str
    fields: tuple[FieldSpec, ...] = ()
    kind: ConstraintKind = "leaf"
    description: str = ""

    @property
    def max_children(self) -> Optional[int]:
        """How many child constraints this type takes (``None`` for any)."""
        if self.kind == "composite":
            return None
        return 1 if self.kind == "wrapper" else 0

    @property
    def accepts_children(self) -> bool:
        """Whether this constraint nests other constraints."""
        return self.kind in ("composite", "wrapper")


@dataclass(frozen=True)
class BindingSpec:
    """One ``sweep.bindings`` type that derives a value from the matched lanelet."""

    type_id: str
    title: str
    fields: tuple[FieldSpec, ...] = ()
    description: str = ""
    #: What the binding works out: a spawn's ``s``, or a lanelet id for a
    #: ``derived`` lanelet slot.  The editor offers each only where it fits.
    produces: Literal["s", "lanelet"] = "s"
    #: Parameters the binding is always given and the editor does not offer.
    fixed: tuple[tuple[str, Any], ...] = ()


# ---------------------------------------------------------------------------
# Shared option sets
# ---------------------------------------------------------------------------

#: Mirrors ``ComparisonRule``.  Spelled out rather than imported because
#: importing ``autoware_carla_scenario.conditions`` pulls in CARLA, and the
#: editor process has no simulator.  ``test_authoring_registry`` asserts the two
#: stay in step.
#: The phases an action can be placed in, in the order a run performs them.
#: One table, so the inspector's select, the form parser and the canvas cannot
#: disagree about which phases exist.
ACTION_PHASES: tuple[SelectOption, ...] = (
    SelectOption("init", "Initialization"),
    SelectOption("pre_tick", "Pre-tick"),
    SelectOption("post_tick", "Post-tick"),
)

#: What each phase means, for the one place that has room to say it.
PHASE_HELP: dict[str, str] = {
    "init": (
        "Before the run: from the ego spawning until it reports ready. The "
        "world ticks and sensors publish, but the clock has not started and no "
        "condition has been evaluated. An action that keeps acting (a "
        "trajectory, a rate-limited speed change, a lane change) starts with "
        "the run instead, from its first tick."
    ),
    "pre_tick": "Each tick of the running scenario, before the world advances.",
    "post_tick": "Each tick of the running scenario, after the world advances.",
}

COMPARISON_RULES: tuple[SelectOption, ...] = (
    SelectOption("less_than", "<"),
    SelectOption("less_than_or_equal", "≤"),
    SelectOption("greater_than", ">"),
    SelectOption("greater_than_or_equal", "≥"),
    SelectOption("equal_to", "="),
)


def rule_symbol(rule: object) -> str:
    """Return the operator glyph for a comparison rule value.

    The canvas and the inspector select read the same table, so a rule added
    to :data:`COMPARISON_RULES` cannot render as its raw name on one of them.
    """
    wanted = str(rule)
    for option in COMPARISON_RULES:
        if option.value == wanted:
            return option.label
    return wanted


#: What each of a vehicle's lights is set to: ``VehicleLightsAction``'s
#: (``utils.vehicles.LIGHT_SETTINGS``, which a test holds this to).
_VEHICLE_LIGHT_SETTINGS: tuple[SelectOption, ...] = (
    SelectOption("unchanged", "Unchanged"),
    SelectOption("on", "On"),
    SelectOption("off", "Off"),
)

#: A vehicle's turn indicators, by ``RequestedIndicator`` member.
_TURN_INDICATOR_STATES: tuple[SelectOption, ...] = (
    SelectOption("OFF", "Off"),
    SelectOption("LEFT", "Left"),
    SelectOption("RIGHT", "Right"),
    SelectOption("HAZARD", "Hazard (both)"),
    # Named by the traffic: the map's traffic side reads them as LEFT or
    # RIGHT (docs/logical_scenarios.md, "Sides named by the traffic").
    SelectOption("KERB", "Towards the kerb"),
    SelectOption("OFFSIDE", "Towards opposite traffic"),
)

#: A light the run may switch: ``EnvironmentAction``'s *street_lights* and
#: *building_lights* (``actions.environment.LIGHT_SWITCHES``, which a test
#: holds this to).
_LIGHT_SWITCHES: tuple[SelectOption, ...] = (
    SelectOption("unchanged", "Unchanged"),
    SelectOption("on", "On"),
    SelectOption("off", "Off"),
)

#: Mirrors ``perception_fault.PerceivedCategory``.
_PERCEIVED_CATEGORIES: tuple[SelectOption, ...] = (
    SelectOption("ACTUAL", "Actual"),
    SelectOption("UNKNOWN", "Unknown"),
    SelectOption("VEHICLE", "Vehicle"),
    SelectOption("CAR", "Car"),
    SelectOption("TRUCK", "Truck"),
    SelectOption("BUS", "Bus"),
    SelectOption("MOTORCYCLE", "Motorcycle"),
    SelectOption("BICYCLE", "Bicycle"),
    SelectOption("PEDESTRIAN", "Pedestrian"),
    SelectOption("TRAILER", "Trailer"),
    SelectOption("ANIMAL", "Animal"),
    SelectOption("HAZARD", "Hazard"),
    SelectOption("OVER_DRIVABLE", "Over drivable"),
    SelectOption("UNDER_DRIVABLE", "Under drivable"),
)

#: Mirrors ``carla.TrafficLightState`` (same reason as above).
TRAFFIC_LIGHT_STATES: tuple[SelectOption, ...] = (
    SelectOption("Green", "Green"),
    SelectOption("Yellow", "Yellow"),
    SelectOption("Red", "Red"),
    SelectOption("Off", "Off"),
    SelectOption("Unknown", "Unknown"),
)

_DIRECTIONS: tuple[SelectOption, ...] = (
    SelectOption("left", "Left"),
    SelectOption("right", "Right"),
)
#: A lane change's choices: a side, or the lane the vehicle is on.
_LANE_CHOICES: tuple[SelectOption, ...] = (
    *_DIRECTIONS,
    SelectOption("keep", "Keep lane"),
)

#: How the editor labels each of ``route.model.PLACEMENT_SIDES``.
_SIDE_LABELS: dict[str, str] = {
    "left": "Left",
    "right": "Right",
    "kerb": "The kerb side",
    "opposite": "The opposite-traffic side",
}


def _side_option(side: str) -> SelectOption:
    """The option for *side*, one of ``route.model.PLACEMENT_SIDES``, with
    the other words a placement takes for it
    (``route.model.PLACEMENT_SIDE_ALIASES``: ``offside`` for ``opposite``)."""
    aliases = tuple(
        alias for alias, named in PLACEMENT_SIDE_ALIASES.items() if named == side
    )
    return SelectOption(side, _SIDE_LABELS[side], aliases)


#: ``route.model.TRAFFIC_SIDES``: sides a placement names by the traffic,
#: which the map resolves to the left or the right lane by lane.
_TRAFFIC_SIDE_OPTIONS: tuple[SelectOption, ...] = tuple(
    _side_option(side) for side in TRAFFIC_SIDES
)
_TRAFFIC_SIDE_HELP = (
    "kerb: the side away from the lane's opposite traffic (the left in "
    "left-hand traffic, the right in right-hand); opposite (or offside): the "
    "side towards it.  Read off the map where it is placed, so the document runs on either."
)
#: A placement's side (``route.model.PLACEMENT_SIDES``): the left, the
#: right, or by the traffic.
_PLACEMENT_SIDES: tuple[SelectOption, ...] = tuple(
    _side_option(side) for side in PLACEMENT_SIDES
)

#: Mirrors ``hils.protocol.LINK_DIRECTIONS`` (same reason as above).
_LINK_DIRECTIONS: tuple[SelectOption, ...] = (
    SelectOption("both", "Both ways"),
    SelectOption("to_ecu", "To the ECU"),
    SelectOption("from_ecu", "From the ECU"),
)

#: A junction is also driven straight through, which a lane is not changed.
_TURN_DIRECTIONS: tuple[SelectOption, ...] = (
    *_DIRECTIONS,
    SelectOption("straight", "Straight"),
)

#: The Turn at Junction card also turns round in it (``TurnDirection.U_TURN``,
#: #3608) -- another vehicle, not the ego.
_JUNCTION_TURNS: tuple[SelectOption, ...] = (
    *_TURN_DIRECTIONS,
    SelectOption("u_turn", "U-turn (not the ego)"),
)


def _coordinate_system_field(route: bool = False) -> FieldSpec:
    """Return the frame select the three distance conditions share.

    Defaulting to ``entity`` keeps every document written before this existed
    meaning what it meant.  ``lane`` is the measurement OpenSCENARIO calls
    ``coordinateSystem: lane``, and the one the transpiler needs in order to
    carry that attribute across rather than dropping it.

    Named ``measure`` in the document and mapped to the constructor's
    ``coordinate_system`` by each spec's ``argmap``, the way ``seconds`` maps
    to ``value``: the short name is what an author reads, and it is also what
    keeps the generated call inside the width the formatter wraps at.

    *route* offers ``route`` as well, along or across the scenario's route:
    an entity distance's only (a headway and a time to collision refuse it).
    """
    help_text = (
        "In a straight line between the two, or along the road they "
        "share.  They agree on a straight road and differ on a curve, "
        "where the straight line reads short.  Along the road needs a "
        "loaded map, and has no answer while the two are on different "
        "roads."
    )
    options: tuple[SelectOption, ...] = (
        SelectOption("entity", "Straight line"),
        SelectOption("lane", "Along the road"),
    )
    if route:
        options += (SelectOption("route", "Along the route"),)
        help_text += (
            "  Along the route measures along the scenario's route or across "
            "it (Component: longitudinal or lateral), following it through a "
            "turn: whether a road user crossing the road the route turns into "
            "is in the ego's way, and ahead of it.  It needs the scenario's "
            "route search."
        )
    return FieldSpec(
        name="measure",
        label="Measured",
        kind="select",
        default="entity",
        options=options,
        help=help_text,
    )


def _rule_field(default: str = "less_than") -> FieldSpec:
    """Return the comparison-operator select, defaulting to *default*.

    Taking the default as an argument rather than fixing it: a condition whose
    natural reading is "at least" had to write the whole field out again to say
    so, which is three more copies of the one place `COMPARISON_RULES` is used.
    """
    return FieldSpec(
        name="rule",
        label="Predicate",
        kind="select",
        default=default,
        options=COMPARISON_RULES,
    )


#: The runtime conditions' own ``tolerance`` default, which a card left without
#: one keeps: a document written before the field existed means what it meant.
EQUAL_TO_DEFAULT_TOLERANCE = 1e-6


def _ecu_device_field() -> FieldSpec:
    """The HILS configuration's device a card talks to an ECU on."""
    return FieldSpec(
        name="device",
        label="Device",
        kind="text",
        default=None,
        required=False,
        help=(
            "The HILS configuration's device. Leave empty for the one that has "
            "the virtual ECU."
        ),
    )


def _tolerance_field(unit: str, example: str) -> FieldSpec:
    """Return the tolerance an ``=`` rule compares within, in *unit*.

    A card measuring a continuous quantity -- a speed, a distance, a time to
    collision -- offers ``=`` through :func:`_rule_field`, and without this the
    runtime's 1e-6 applied: a measured speed lands within a micrometre per
    second of 10 m/s on practically no tick, so "Speed = 10" never fired
    (#1091).  The other rules do not read it.  *example* is a tolerance that
    makes sense in *unit*, for the help text.

    Not required, and blank means the old 1e-6, so documents that used ``=``
    before the field existed still load and behave as they did; the validator
    warns about them instead (``_check_equal_tolerance``).
    """
    return FieldSpec(
        name="tolerance",
        label="Tolerance (=)",
        kind="number",
        default=EQUAL_TO_DEFAULT_TOLERANCE,
        unit=unit,
        required=False,
        help=(
            'Only read by the "=" predicate, which holds while the measured '
            "value is within this much of the threshold, either side.  A "
            "measured value almost never lands exactly on a threshold, so "
            f"give a margin such as {example}; the other predicates ignore it."
        ),
    )


def _edge_to_edge_field(along_road: bool = False) -> FieldSpec:
    """Return the bounding-box-versus-centres switch.

    Shared because the choice means the same thing wherever a distance is
    measured, and a second copy would be a second place for its help text to
    drift from what the measurement does.

    OpenSCENARIO spells this ``freespace``, and this library does not.  The
    standard's name says what is being measured *through* rather than what the
    measurement runs *between*, so as a bare boolean it tells a reader nothing
    about bounding boxes; the mapping belongs in the transpiler, next to the
    other names it translates, rather than in the vocabulary an author reads.

    *along_road* says the condition can be measured along the road too, and
    between the boxes there (an entity distance's, #4661; a time to
    collision's, #4665): the help says how.
    """
    road = (
        "  Along the road, each box's reach along the way the subject faces "
        "comes off (across the subject's lane, its reach across it)."
        if along_road
        else ""
    )
    return FieldSpec(
        name="edge_to_edge",
        label="Between bounding boxes",
        kind="bool",
        default=False,
        required=False,
        help=(
            "Measure between the vehicles' bounding boxes rather than between "
            "their centres.  The difference is about a vehicle length, which "
            "matters most where the answer is a handful of seconds.  This is "
            "OpenSCENARIO's freespace." + road
        ),
    )


def _entity_field(name: str, label: str, *, required: bool = True) -> FieldSpec:
    """Return an entity-reference field; options come from the document.

    *required* is taken as an argument for the same reason ``_rule_field``
    takes its default: a condition where naming a vehicle is genuinely
    optional -- a collision with anything -- would otherwise have to write the
    whole field out again to say so.
    """
    return FieldSpec(
        name=name, label=label, kind="entity", default=None, required=required
    )


def _place_fields(
    replaces: str, lanelet_help: str, *, lateral: bool = True
) -> tuple[FieldSpec, ...]:
    """Where a card's place is: a route pose, which takes the place of
    *replaces*, or a lanelet, s and (*lateral*) t."""
    along = (
        FieldSpec(
            name="route_pose",
            label="Route pose",
            kind="route_trajectory",
            default=None,
            required=False,
            help=(
                "The place as one route vertex ('kind key=value ...', as Route "
                "vertices take them), placed on the scenario's route (one "
                "without an anchor follows the ego, placed afresh every "
                f"tick); it takes the place of {replaces}."
            ),
        ),
        FieldSpec(
            name="lanelet_id",
            label="Lanelet",
            kind="lanelet",
            default=0,
            required=False,
            help=lanelet_help,
        ),
        FieldSpec(
            name="s",
            label="s",
            kind="number",
            default=0.0,
            required=False,
            unit="m",
            help="Along the lanelet from its start.",
        ),
    )
    if not lateral:
        return along
    return (
        *along,
        FieldSpec(
            name="t",
            label="t",
            kind="number",
            default=0.0,
            required=False,
            unit="m",
            help="Off the centreline, positive to the left.",
        ),
    )


def _temporary_stop_fields(place: str) -> tuple[FieldSpec, ...]:
    """Return what makes a temporary stop: how near *place*, how still, how long."""
    return (
        FieldSpec(
            name="s_margin",
            label="Margin",
            kind="number",
            exclusive_minimum=0.0,
            default=5.0,
            unit="m",
            help=f"How far either side of {place} still counts.",
        ),
        FieldSpec(
            name="stop_duration",
            label="Held for",
            kind="number",
            exclusive_minimum=0.0,
            default=1.0,
            unit="s",
        ),
        FieldSpec(
            name="speed_threshold",
            label="Counts as stopped below",
            kind="number",
            minimum=0.0,
            default=0.1,
            unit="m/s",
        ),
        FieldSpec(
            name="reference_point",
            label="Measured at",
            kind="select",
            default="origin",
            options=(
                SelectOption("origin", "Its origin"),
                SelectOption("front_bumper", "Its front bumper"),
            ),
            required=False,
            help=(
                f"Which point of the entity has to be within the margin of {place}: "
                "a vehicle stops with its front bumper short of a line, its "
                "origin half a car behind."
            ),
        ),
    )


def _extent_fields(noun: str) -> tuple[FieldSpec, ...]:
    """Return the s/t range fields that bound a position along *noun*.

    Both position conditions accept the same stretch, so they share one
    definition -- separate copies could disagree on a unit or on whether a
    bound is required while ``build_*_condition`` reads them through one path.

    What they differ in is the frame, and the help says which: a lanelet's
    ``s`` runs along its direction of travel, a road's along its reference
    line, and on a lane against that line the two run opposite ways.
    """
    direction = (
        "its direction of travel"
        if noun == "lanelet"
        else "its reference line, whichever way its lanes run"
    )
    return (
        FieldSpec(
            name="s_min",
            label="s from",
            kind="number",
            default=None,
            required=False,
            unit="m",
            help=(
                f"Along the {noun} from its start, following {direction}.  "
                "Leave both empty to accept the whole length."
            ),
        ),
        FieldSpec(
            name="s_max",
            label="s to",
            kind="number",
            default=None,
            required=False,
            unit="m",
        ),
        FieldSpec(
            name="t_min",
            label="t from",
            kind="number",
            default=None,
            required=False,
            unit="m",
            help=f"Across the {noun}. Positive is left of {direction}.",
        ),
        FieldSpec(
            name="t_max",
            label="t to",
            kind="number",
            default=None,
            required=False,
            unit="m",
        ),
    )


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

_ACTION_SPECS: dict[str, ActionSpec] = {}
_CONDITION_SPECS: dict[str, ConditionSpec] = {}
_CONSTRAINT_SPECS: dict[str, ConstraintSpec] = {}
_BINDING_SPECS: dict[str, BindingSpec] = {}


def register_action_spec(spec: ActionSpec) -> None:
    """Make an action type available to the editor and the compiler."""
    _ACTION_SPECS[spec.type_id] = spec


def register_condition_spec(spec: ConditionSpec) -> None:
    """Make a condition type available to the editor and the compiler."""
    _CONDITION_SPECS[spec.type_id] = spec


def register_constraint_spec(spec: ConstraintSpec) -> None:
    """Make a spawn-constraint type available to the constraint builder."""
    _CONSTRAINT_SPECS[spec.type_id] = spec


def register_binding_spec(spec: BindingSpec) -> None:
    """Make a spawn binding available to the spawn editor."""
    _BINDING_SPECS[spec.type_id] = spec


def action_specs() -> list[ActionSpec]:
    """Return every registered action spec, ordered by category then title."""
    return sorted(_ACTION_SPECS.values(), key=lambda s: (s.category, s.title))


def condition_specs() -> list[ConditionSpec]:
    """Return every registered condition spec, ordered by category then title."""
    return sorted(_CONDITION_SPECS.values(), key=lambda s: (s.category, s.title))


def constraint_specs() -> list[ConstraintSpec]:
    """Return every registered constraint spec, ordered by category then title."""
    return sorted(_CONSTRAINT_SPECS.values(), key=lambda s: (s.category, s.title))


def binding_specs(produces: Optional[str] = None) -> list[BindingSpec]:
    """Return the registered binding specs, ordered by title.

    *produces* narrows them to the ones that work out an ``s`` or a lanelet,
    which is what decides where each one may be offered.
    """
    return sorted(
        (s for s in _BINDING_SPECS.values() if produces in (None, s.produces)),
        key=lambda s: s.title,
    )


def get_action_spec(type_id: str) -> Optional[ActionSpec]:
    """Return the action spec for *type_id*, or ``None``."""
    return _ACTION_SPECS.get(type_id)


def get_condition_spec(type_id: str) -> Optional[ConditionSpec]:
    """Return the condition spec for *type_id*, or ``None``."""
    return _CONDITION_SPECS.get(type_id)


def get_constraint_spec(type_id: str) -> Optional[ConstraintSpec]:
    """Return the constraint spec for *type_id*, or ``None``."""
    return _CONSTRAINT_SPECS.get(type_id)


def get_binding_spec(type_id: str) -> Optional[BindingSpec]:
    """Return the binding spec for *type_id*, or ``None``."""
    return _BINDING_SPECS.get(type_id)


def default_params(fields: "tuple[FieldSpec, ...]") -> dict[str, Any]:
    """Return a fresh params mapping seeded with each field's default.

    Copied, so no two nodes share a default list -- or a record list's
    records -- that one of them then edits in place.
    """
    return {f.name: copy.deepcopy(f.default) for f in fields}


def searchable_lanelet_fields(
    spec: "ActionSpec | ConditionSpec | None",
) -> "tuple[FieldSpec, ...]":
    """Return the fields of *spec* whose lanelet may be searched for.

    The one place that answers "can this field be handed to the sweeper", so
    the inspector, the validator and the Hydra config cannot come to disagree
    about which parameters a document may attach a constraint tree to.
    """
    if spec is None:
        return ()
    return tuple(f for f in spec.fields if f.kind in SEARCHABLE_LANELET_KINDS)


# ---------------------------------------------------------------------------
# Built-in actions
# ---------------------------------------------------------------------------

register_action_spec(
    ActionSpec(
        type_id="environment",
        title="Set Weather",
        category="Environment",
        builder="build_environment_action",
        target="..actions:EnvironmentAction",
        scope="environment",
        visual_kind="instant",
        # Most scenarios set the weather once, before anything moves.  A card
        # on the tick loop is what makes it change during a run.
        default_phase="init",
        fields=(
            FieldSpec(
                name="cloudiness",
                label="Cloudiness",
                kind="number",
                default=None,
                required=False,
                unit="%",
                minimum=0.0,
                maximum=100.0,
                help="Leave empty to keep what the world already has.",
            ),
            FieldSpec(
                name="precipitation",
                label="Rain",
                kind="number",
                default=None,
                required=False,
                unit="%",
                minimum=0.0,
                maximum=100.0,
                help=(
                    "Rain intensity.  Rain wets the road: with Wetness and "
                    "Standing water empty, they follow the rain by the "
                    "weather rules, and the vehicles' grip with them."
                ),
            ),
            FieldSpec(
                name="precipitation_deposits",
                label="Standing water",
                kind="number",
                default=None,
                required=False,
                unit="%",
                minimum=0.0,
                maximum=100.0,
                help="Water left on the road surface.",
            ),
            FieldSpec(
                name="wetness",
                label="Wetness",
                kind="number",
                default=None,
                required=False,
                unit="%",
                minimum=0.0,
                maximum=100.0,
                help="How wet surfaces look.",
            ),
            FieldSpec(
                name="wind_intensity",
                label="Wind",
                kind="number",
                default=None,
                required=False,
                unit="%",
                minimum=0.0,
                maximum=100.0,
                help="Wind strength.",
            ),
            FieldSpec(
                name="fog_density",
                label="Fog density",
                kind="number",
                default=None,
                required=False,
                unit="%",
                minimum=0.0,
                maximum=100.0,
                help="Thickness of the fog.",
            ),
            FieldSpec(
                name="fog_distance",
                label="Fog distance",
                kind="number",
                default=None,
                required=False,
                unit="m",
                minimum=0.0,
                help="How far away the fog starts.",
            ),
            FieldSpec(
                name="sun_altitude_angle",
                label="Sun altitude",
                kind="number",
                default=None,
                required=False,
                unit="deg",
                minimum=-90.0,
                maximum=90.0,
                help="Degrees above the horizon; negative is night.",
            ),
            FieldSpec(
                name="sun_azimuth_angle",
                label="Sun azimuth",
                kind="number",
                default=None,
                required=False,
                unit="deg",
                minimum=0.0,
                maximum=360.0,
                help="Compass direction of the sun.",
            ),
            FieldSpec(
                name="street_lights",
                label="Street lights",
                kind="select",
                default="unchanged",
                required=False,
                options=_LIGHT_SWITCHES,
                help=(
                    "Unchanged: CARLA lights them when the sun sets.  On or "
                    "Off: every street light so, for the rest of the run.  "
                    "Night without street lights: Sun altitude -30, Off."
                ),
            ),
            FieldSpec(
                name="building_lights",
                label="Building lights",
                kind="select",
                default="unchanged",
                required=False,
                options=_LIGHT_SWITCHES,
                help="The buildings' lights, as Street lights.",
            ),
        ),
        description=(
            "Set the weather and the position of the sun, and switch the "
            "street and building lights.  Every field left empty keeps what "
            "the world already has, so a scenario that wants rain does not "
            "have to restate the time of day and reset it by accident.  Time "
            "of day is the sun's angle: CARLA has no clock; night is a "
            "negative sun altitude (-30 in Euro NCAP's night tests), and a "
            "night without street lights also switches them off."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="lane_change",
        title="Lane Change",
        category="Vehicle / Motion",
        builder="build_lane_change_action",
        target="..actions:LaneChangeAction",
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="direction",
                label="Direction",
                kind="select",
                default="left",
                options=_LANE_CHOICES,
                help=(
                    "Keep lane: no lane change; overriding, one under way is "
                    "dropped."
                ),
            ),
            FieldSpec(
                name="lanelets_ahead",
                label="Lanelets ahead",
                kind="int",
                minimum=0,
                default=0,
                required=False,
                help=(
                    "Cross beside the lanelet this many on from the one it is "
                    "on, straight on at forks; Start after counts from there. "
                    "0: beside the one it is on."
                ),
            ),
            FieldSpec(
                name="start_after_m",
                label="Start after",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m",
                required=False,
                help="How far to drive before starting to cross; 0: at once.",
            ),
            FieldSpec(
                name="lane_change_length_m",
                label="Lane change length",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m",
                required=False,
                help="How far to drive while crossing; 0: as far as the backend takes.",
            ),
            FieldSpec(
                name="target_lane_offset_m",
                label="Target lane offset",
                kind="number",
                default=None,
                required=False,
                unit="m",
                help=(
                    "Metres left of the new lane's centre kept once across "
                    "(negative is right), as OpenSCENARIO's targetLaneOffset. "
                    "Empty: the lane offset it keeps already."
                ),
            ),
        ),
        description=(
            "Ask a vehicle to change one lane, through the traffic backend "
            "driving it (the TrafficManager by default, or SUMO); an ego "
            "driven by its own stack refuses."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="lane_offset",
        title="Lane Offset",
        category="Vehicle / Motion",
        builder="build_lane_offset_action",
        target="..actions:LaneOffsetAction",
        actor_kinds=("vehicle",),
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="offset_m",
                label="Offset",
                kind="number",
                default=0.0,
                unit="m",
                help=(
                    "Metres left of its lane's centre kept from now on "
                    "(negative is right); 0: on the centre."
                ),
            ),
        ),
        description=(
            "Have a vehicle keep off its lane's centre from now on, whatever "
            "it drives, through its traffic backend: OpenSCENARIO's "
            "LaneOffsetAction, at once."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="turn_indicator",
        title="Turn Indicator",
        category="Vehicle / Lights",
        builder="build_turn_indicator_action",
        target="..actions:TurnIndicatorAction",
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="state",
                label="Indicators",
                kind="select",
                default="LEFT",
                options=_TURN_INDICATOR_STATES,
            ),
        ),
        description=(
            "Light the vehicle's turn indicators (or hazard lights, or neither); "
            "they stay so until set again."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="vehicle_lights",
        title="Vehicle Lights",
        category="Vehicle / Lights",
        builder="build_vehicle_lights_action",
        target="..actions:VehicleLightsAction",
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="low_beam",
                label="Low beams",
                kind="select",
                default="unchanged",
                required=False,
                options=_VEHICLE_LIGHT_SETTINGS,
            ),
            FieldSpec(
                name="high_beam",
                label="High beams",
                kind="select",
                default="unchanged",
                required=False,
                options=_VEHICLE_LIGHT_SETTINGS,
            ),
            FieldSpec(
                name="position",
                label="Position lights",
                kind="select",
                default="unchanged",
                required=False,
                options=_VEHICLE_LIGHT_SETTINGS,
            ),
            FieldSpec(
                name="fog",
                label="Fog lights",
                kind="select",
                default="unchanged",
                required=False,
                options=_VEHICLE_LIGHT_SETTINGS,
                help="Front and rear: CARLA has one fog light switch.",
            ),
        ),
        description=(
            "Switch a vehicle's (the ego's too) low beams, high beams, "
            "position and fog lights; Unchanged leaves a light as it is.  The "
            "turn indicators are left as they are, and keep the beams as they "
            "are; the lights stay so until set again."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="perception_fault_injection",
        title="Perception Fault Injection",
        category="Perception",
        builder="build_perception_fault_injection_action",
        target="..actions:PerceptionFaultInjectionAction",
        actor_kinds=("vehicle", "pedestrian"),
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="category",
                label="Reported as",
                kind="select",
                default="ACTUAL",
                options=_PERCEIVED_CATEGORIES,
                help="The category the ego's driver is told; Actual keeps its own.",
            ),
            FieldSpec(
                name="length_m",
                label="Length",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m",
                required=False,
                help="The box length the ego's driver is told; 0 keeps its own.",
            ),
            FieldSpec(
                name="width_m",
                label="Width",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m",
                required=False,
                help="The box width the ego's driver is told; 0 keeps its own.",
            ),
            FieldSpec(
                name="height_m",
                label="Height",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m",
                required=False,
                help="The box height the ego's driver is told; 0 keeps its own.",
            ),
            FieldSpec(
                name="visible",
                label="Seen",
                kind="bool",
                default=True,
                required=False,
                help="Unchecked: the ego's driver is not told of it at all.",
            ),
        ),
        description=(
            "Report this road user to the ego's driver policy as another "
            "category, another size, or not at all, from now on; every other "
            "road user, and what the run records, stay as they are.  Not yet "
            "for an ego driven by Autoware, which perceives for itself."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="emergency",
        title="Emergency",
        category="Vehicle / Lights",
        builder="build_emergency_action",
        target="..actions:EmergencyAction",
        actor_kinds=("vehicle",),
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="active",
                label="On a call",
                kind="bool",
                default=True,
                help=(
                    "Checked: the emergency vehicle goes on a call -- siren "
                    "lights on, through red lights, other traffic making way "
                    "under SUMO.  Unchecked: it goes off duty again."
                ),
            ),
        ),
        description=(
            "Put an emergency vehicle (police car, ambulance, fire engine) on "
            "a call or off duty; it stays so until set again."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="communication_loss",
        title="Communication Loss",
        category="Vehicle / HILS",
        builder="build_communication_loss_action",
        target="..actions:CommunicationLossAction",
        actor_kinds=("ego",),
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="device",
                label="Device",
                kind="text",
                default=None,
                required=False,
                help=(
                    "The HILS bridge configuration's device whose data stops. "
                    "Leave empty for every device."
                ),
            ),
            FieldSpec(
                name="messages",
                label="Messages",
                kind="text",
                default=None,
                required=False,
                help=(
                    "The messages that stop, comma-separated, by the names the "
                    "device's codec gives them (VehicleSpeed, scan). Leave empty "
                    "to stop everything the device carries."
                ),
            ),
            FieldSpec(
                name="direction",
                label="Direction",
                kind="select",
                default="both",
                options=_LINK_DIRECTIONS,
            ),
            FieldSpec(
                name="duration",
                label="Duration",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="s",
                help="Leave empty to keep the data stopped until the scenario ends.",
            ),
        ),
        description=(
            "Stop data between the HILS bridge and an ECU under test "
            "(ego.entity=hils) while the card runs, as a break in the "
            "communication path would: a CAN frame, a LiDAR's or a camera's "
            "packets.  No effect on any other ego."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="ecu_send",
        title="Send to ECU",
        category="Vehicle / HILS",
        builder="build_ecu_send_action",
        target="..actions:EcuSendAction",
        actor_kinds=("ego",),
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="message",
                label="ECU / message",
                kind="text",
                default="",
                help=(
                    "The virtual ECU whose inputs are set, or, with a device, "
                    "the message sent to it, by the name its codec gives it."
                ),
            ),
            FieldSpec(
                name="fields",
                label="Fields",
                kind="text",
                default="",
                help=(
                    "Comma-separated name=value: ignition=true, set_speed=40. "
                    "A virtual ECU keeps them until they are set again."
                ),
            ),
            _ecu_device_field(),
        ),
        description=(
            "Set the inputs of a virtual ECU of the ego (ego.entity=hils), or "
            "send an ECU under test one message.  No effect on any other ego."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="turn",
        title="Turn at Junction",
        category="Vehicle / Motion",
        builder="build_turn_action",
        target="..actions:TurnAction",
        argmap=(
            ("speed_ms", "speed"),
            ("radius_m", "radius"),
            ("distance_after_m", "distance_after"),
        ),
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="direction",
                label="Direction",
                kind="select",
                default="left",
                options=_JUNCTION_TURNS,
                help=(
                    "U-turn: turn round in the junction -- through a path "
                    "of the map's there that turns round (165 degrees or "
                    "more, whichever road it leads onto), else along a turn "
                    "laid from the end of the approach lane to the lane "
                    "beside it running the other way.  Another vehicle only, "
                    "not the ego."
                ),
            ),
            FieldSpec(
                name="search_distance",
                label="Search distance",
                kind="number",
                exclusive_minimum=0.0,
                default=200.0,
                unit="m",
                required=False,
                help="How far ahead to look for the next junction.",
            ),
            FieldSpec(
                name="speed_ms",
                label="U-turn speed",
                kind="number",
                exclusive_minimum=0.0,
                # actions.turn.DEFAULT_U_TURN_SPEED_MS: the registry imports
                # no action.
                default=3.0,
                unit="m/s",
                required=False,
                help=(
                    "A U-turn only (ignored by a left, right or straight "
                    "turn): how fast it goes, from when the card fires, along "
                    "its lane to the junction, round and on after -- so "
                    "trigger it near the junction."
                ),
            ),
            FieldSpec(
                name="radius_m",
                label="U-turn radius",
                kind="number",
                # actions.u_turn.MIN_RADIUS_M.
                minimum=1.0,
                default=None,
                required=False,
                unit="m",
                help=(
                    "A U-turn where the map has no U-turn lanelet (ignored "
                    "otherwise): the tightest radius the vehicle turns at, "
                    "1 m at least and at most half the distance across "
                    "between the two lanes' centrelines.  Turning round takes "
                    "twice it across, so a junction with less room is refused "
                    "(no three-point turn).  Leave empty for the largest that "
                    "fits."
                ),
            ),
            FieldSpec(
                name="distance_after_m",
                label="Distance after U-turn",
                kind="number",
                minimum=0.0,
                # actions.turn.DEFAULT_U_TURN_DISTANCE_AFTER_M.
                default=10.0,
                required=False,
                unit="m",
                help=(
                    "A U-turn only (ignored by a left, right or straight "
                    "turn): how far it goes on along the lane it turned "
                    "round onto before it stops."
                ),
            ),
        ),
        description=(
            "Route the actor through the next junction in a direction, or "
            "turn it round there (U-turn: another vehicle only, placed along "
            "the path at a speed, its indicator on, and stopped after it)."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="reverse",
        title="Reverse",
        category="Vehicle / Motion",
        builder="build_reverse_action",
        target="..actions:ReverseAction",
        argmap=(("distance_m", "distance"), ("speed_ms", "speed")),
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="path",
                target="..actions.reverse:reverse_path",
                parts=(
                    BuiltPart(
                        args=(
                            ("path_source", "path_source"),
                            ("vertices", "vertices"),
                        ),
                    ),
                ),
            ),
        ),
        fields=(
            FieldSpec(
                name="distance_m",
                label="Distance",
                kind="number",
                exclusive_minimum=0.0,
                default=5.0,
                unit="m",
                help=(
                    "How far to back up, along the path it takes (at its "
                    "offset from the lane's centre); the card ends once it "
                    "is covered."
                ),
            ),
            FieldSpec(
                name="speed_ms",
                label="Speed",
                kind="number",
                exclusive_minimum=0.0,
                default=1.5,
                unit="m/s",
                help="How fast to back up.",
            ),
            FieldSpec(
                name="path_source",
                label="Path",
                kind="select",
                default="lane",
                required=False,
                options=(
                    SelectOption("lane", "Back along its lane"),
                    SelectOption("vertices", "Through vertices (map frame)"),
                ),
                help=(
                    "Its lane: back along the lane it is on, keeping its "
                    "offset from the centre and its heading to the lane (the "
                    "way the lane goes, if it faces against it). "
                    "Vertices: from where it stands through the points below "
                    "-- out of a parking space or a driveway onto the road."
                ),
            ),
            FieldSpec(
                name="vertices",
                label="Vertices",
                kind="trajectory",
                default=None,
                required=False,
                help=(
                    "One point per line, x, y[, yaw] in the map frame (m, "
                    "rad), backed through in order from where the vehicle "
                    "stands; they lie behind it (one ahead turns it round).  A "
                    "yaw is the way it faces there (the lane's, at the last "
                    "point); empty faces away from the way it goes.  Ignored "
                    "backing along the lane."
                ),
            ),
        ),
        description=(
            "Back a vehicle up for a distance at a speed, in reverse gear "
            "with its reverse lights on, from where it stands when the card "
            "starts: along its lane, or through points written out.  It keeps "
            "facing the way it faced, and is placed along the path (as a "
            "Position route is) rather than driven on its own pedals.  The "
            "card ends once the distance is covered, the vehicle stopped on "
            "the brake there."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="u_turn",
        title="U-Turn",
        category="Vehicle / Motion",
        builder="build_u_turn_action",
        target="..actions:UTurnAction",
        argmap=(
            ("speed_ms", "speed"),
            ("radius_m", "radius"),
            ("distance_after_m", "distance_after"),
        ),
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="speed_ms",
                label="Speed",
                kind="number",
                exclusive_minimum=0.0,
                default=3.0,
                unit="m/s",
                help="How fast it turns round, and goes on after.",
            ),
            FieldSpec(
                name="radius_m",
                label="Turn radius",
                kind="number",
                # actions.u_turn.MIN_RADIUS_M: the registry imports no action.
                minimum=1.0,
                default=None,
                required=False,
                unit="m",
                help=(
                    "The radius it turns at, 1 m at least: turning round "
                    "takes twice it across, so one wider than half the "
                    "distance to the opposite lane's centre is refused (no "
                    "three-point turn).  Leave empty for the largest that "
                    "fits: a half circle from where it stands to the "
                    "opposite lane's centre (kinematic: tighter than a real "
                    "car turns)."
                ),
            ),
            FieldSpec(
                name="distance_after_m",
                label="Distance after",
                kind="number",
                minimum=0.0,
                default=10.0,
                required=False,
                unit="m",
                help=(
                    "How far it goes on along the opposite lane after the "
                    "turn before it stops; 0 stops it as the turn ends."
                ),
            ),
        ),
        description=(
            "Turn a vehicle round mid-block, from where it stands when the "
            "card starts: across the centre line into the lane running the "
            "other way beside its road (on the left in right-hand traffic), "
            "at a speed, its indicator on, then on along that lane for a "
            "distance, where it stops.  Placed along the path (as a "
            "Position route is).  Refused on a one-way road, in a junction, "
            "where a barrier or a median parts the two directions, where "
            "there is no room to turn round, and where the turn would leave "
            "the road."
        ),
    )
)

_BACKGROUND_CONSTRAINTS_HELP = (
    "Lanelet constraints, as a sweep writes them, in one line of YAML: "
    "a list, every item of which has to hold."
)
_NOT_IN_A_JUNCTION = "[{type: not, constraint: {type: is_junction}}]"
_ROAD_ENDS = (
    "[{type: not, constraint: {type: previous_of, constraints: "
    "[{type: lanelet_length, rule: greater_than_or_equal, value: 0.0}]}}]"
)

register_action_spec(
    ActionSpec(
        type_id="traffic_source",
        title="Traffic Source",
        category="Environment",
        builder="build_traffic_source_action",
        target="..actions:TrafficSourceAction",
        scope="environment",
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="constraints",
                target="..actions.background_traffic:constraints_from_text",
                parts=(BuiltPart(args=(("text", "constraints"),)),),
            ),
        ),
        fields=(
            FieldSpec(
                name="constraints",
                label="Where vehicles appear",
                kind="text",
                default=_NOT_IN_A_JUNCTION,
                help=_BACKGROUND_CONSTRAINTS_HELP,
            ),
            FieldSpec(
                name="initial_vehicles",
                label="Vehicles at start",
                kind="int",
                minimum=0,
                default=10,
                help="Placed at once, on the first tick it runs.",
            ),
            FieldSpec(
                name="vehicles_per_minute",
                label="Then, per minute",
                kind="number",
                minimum=0.0,
                default=0.0,
                help="Added while it runs; 0 places only the ones at start.",
            ),
            FieldSpec(
                name="max_vehicles",
                label="At most on the road",
                kind="int",
                minimum=0,
                default=None,
                required=False,
                help="Every background vehicle counts, whichever source made it.",
            ),
            FieldSpec(
                name="speed_kmh",
                label="Speed",
                kind="number",
                default=30.0,
                unit="km/h",
                help="The most each vehicle drives at; at least 1 km/h.",
            ),
            FieldSpec(
                name="min_gap_m",
                label="Least gap",
                kind="number",
                default=15.0,
                unit="m",
                minimum=0.0,
            ),
            FieldSpec(
                name="seed",
                label="Seed",
                kind="int",
                minimum=0,
                maximum=MAX_SEED,
                default=None,
                required=False,
                help="Leave empty to follow the run's seed.",
            ),
        ),
        description=(
            "Background traffic, as OpenSCENARIO's TrafficSourceAction, placed "
            "on the lanelets the constraints match.  The traffic backend drives "
            "it.  Runs until the scenario ends."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="traffic_sink",
        title="Traffic Sink",
        category="Environment",
        builder="build_traffic_sink_action",
        target="..actions:TrafficSinkAction",
        scope="environment",
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="constraints",
                target="..actions.background_traffic:constraints_from_text",
                parts=(BuiltPart(args=(("text", "constraints"),)),),
            ),
        ),
        fields=(
            FieldSpec(
                name="constraints",
                label="Where vehicles disappear",
                kind="text",
                default=_ROAD_ENDS,
                help=_BACKGROUND_CONSTRAINTS_HELP,
            ),
        ),
        description=(
            "Removes background traffic on the lanelets the constraints match, "
            "as OpenSCENARIO's TrafficSinkAction.  Runs until the scenario ends."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="replay_traffic",
        title="Replay Traffic",
        category="Environment",
        builder="build_replay_traffic_action",
        target="..actions:ReplayTrafficAction",
        scope="environment",
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="path",
                label="Recording",
                kind="text",
                help=(
                    "A T4Scene (.t4scene.pb) file or a T4 dataset directory.  "
                    "Relative to the working directory."
                ),
            ),
            FieldSpec(
                name="start_time_s",
                label="Start at",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="s",
                help=(
                    "How far into the recording the replay starts when it "
                    "fires: at most the recording's duration."
                ),
            ),
            FieldSpec(
                name="include_pedestrians",
                label="Pedestrians too",
                kind="bool",
                default=False,
                help="Replay the recording's pedestrians as well as its vehicles.",
            ),
            FieldSpec(
                name="max_gap_s",
                label="Longest unseen gap",
                kind="number",
                exclusive_minimum=0.0,
                default=1.0,
                unit="s",
                help=(
                    "A road user is hidden between two of its samples farther "
                    "apart than this.  Not below the recording's frame "
                    "interval; about 1.5 times it leaves a margin for jitter."
                ),
            ),
            FieldSpec(
                name="end_time_s",
                label="End at",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="s",
                help=(
                    "How far into the recording the replay ends.  Empty: at "
                    "the recording's end."
                ),
            ),
            FieldSpec(
                name="follow",
                label="Goes with",
                kind="select",
                default="clock",
                options=(
                    SelectOption("clock", "The clock"),
                    SelectOption("ego", "The ego's place along the recorded drive"),
                ),
                help=(
                    "The clock plays the recording at the simulation's pace, "
                    "whatever the ego does.  The ego's place shows what the "
                    "recorded ego met where the ego now is: it waits for a "
                    "slower ego and skips ahead with a faster one.  That needs "
                    "a T4Scene with the recorded ego."
                ),
            ),
            FieldSpec(
                name="standstill_s",
                label="Runs on after standing",
                kind="number",
                minimum=0.0,
                default=5.0,
                unit="s",
                help=(
                    "Going with the ego's place: once the ego has stood still "
                    "this long the recording runs on by the clock until it "
                    "moves, so the ego and a road user do not wait for each "
                    "other for ever."
                ),
            ),
            FieldSpec(
                name="signal_controller",
                label="Recorded lights",
                kind="signal_controller",
                default=None,
                required=False,
                help=(
                    "The signal controller that plays the recording's traffic "
                    "lights, kept in step with the replay when it goes with "
                    "the ego's place.  A phase the recording skips sets no "
                    "light, so each should state every light.  Empty: none."
                ),
            ),
        ),
        description=(
            "Replays every road user of a recorded scene but its ego -- a "
            "T4Scene or a T4 dataset -- placing each where the recording has "
            "it, every tick, from when the card fires.  Run on the map the "
            "scene was recorded on.  Runs until the recording ends, or *End at*."
        ),
    )
)

#: The turn-back thresholds of WalkStraight, and of a routed pedestrian
#: stepped over a road stretch: one test (actions._road_threat).
_TURN_BACK_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        name="turn_back_ttc_s",
        label="Turn back at TTC",
        kind="number",
        minimum=0.0,
        default=None,
        required=False,
        unit="s",
        help=(
            "Turn back when a vehicle's time to collision, along the "
            "road, is at most this.  Empty: not by TTC."
        ),
    ),
    FieldSpec(
        name="turn_back_distance_m",
        label="Turn back at distance",
        kind="number",
        minimum=0.0,
        default=None,
        required=False,
        unit="m",
        help=(
            "Turn back when a vehicle is at most this far away along "
            "the road.  Empty: not by distance."
        ),
    ),
    FieldSpec(
        name="turn_back_within_m",
        label="Turn back within",
        kind="number",
        minimum=0.0,
        default=1.0,
        unit="m",
        help=(
            "How far onto the road, from the kerb, the pedestrian may "
            "be and still turn back; further out it keeps going."
        ),
    ),
)

register_action_spec(
    ActionSpec(
        type_id="walk_straight",
        title="Walk Straight",
        category="Pedestrian",
        builder="build_walk_straight_action",
        target="..actions:WalkStraightAction",
        actor_kinds=("pedestrian",),
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="speed_ms",
                label="Walking speed",
                kind="number",
                minimum=0.0,
                default=1.4,
                unit="m/s",
                help=(
                    "Zero stops the pedestrian where it stands, so one card "
                    "can start a crossing and a second can end it."
                ),
            ),
            *_TURN_BACK_FIELDS,
        ),
        description=(
            "Send a pedestrian forward the way it is facing, with no "
            "destination.  It keeps going rather than routing around the "
            "vehicle the scenario is about, which is what makes it usable "
            "for a crossing."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="play_motion",
        title="Play Motion",
        category="Pedestrian",
        builder="build_play_motion_action",
        target="..actions:PlayMotionAction",
        actor_kinds=("pedestrian",),
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="motion_path",
                label="Motion file",
                kind="text",
                help=(
                    "A SOMA motion (.npz, as SOMA-X's save_soma_npz writes "
                    "it), such as a wave.  Relative to the working directory."
                ),
            ),
            FieldSpec(
                name="fps",
                label="Frame rate",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="fps",
                help="Empty: the file's own, else 30.",
            ),
            FieldSpec(
                name="loop",
                label="Loop",
                kind="bool",
                default=False,
                help="Play the motion over again when it ends.",
            ),
            FieldSpec(
                name="duration_s",
                label="Duration",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="s",
                help=(
                    "Stop after this long.  Empty: when the motion ends, or, "
                    "looping, at the scenario's end."
                ),
            ),
            FieldSpec(
                name="upper_body_only",
                label="Upper body only",
                kind="bool",
                default=True,
                help=(
                    "Drive the spine, neck and arms only; the legs keep the "
                    "walking animation's pose.  Unchecked, the motion takes "
                    "the pedestrian's movement too: nothing may walk it while "
                    "it plays."
                ),
            ),
        ),
        description=(
            "Pose a pedestrian after a SOMA motion file -- a wave, a beckon -- "
            "retargeted onto its skeleton.  It fires only once the pedestrian "
            "stands (and its trigger holds): stop it first."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="smart_pedestrian",
        title="Smart Pedestrian",
        category="Pedestrian",
        builder="build_smart_pedestrian_action",
        target="..actions:SmartPedestrianControllerAction",
        argmap=(("poses", "keyframes"),),
        actor_kinds=("pedestrian",),
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="prompt",
                label="What it does",
                kind="text",
                default="",
                required=False,
                help=(
                    "In words, for the whole motion: 'a man walks to the "
                    "kerb, looks left and right, then crosses'.  Empty: no "
                    "text."
                ),
            ),
            FieldSpec(
                name="prompts",
                label="Then",
                kind="record_list",
                default=(),
                help="Texts that take over at a time into the motion.",
                item_fields=(
                    FieldSpec("time_s", "From", "number", 0.0, unit="s", minimum=0.0),
                    FieldSpec("text", "What it does", "text", ""),
                ),
            ),
            FieldSpec(
                name="waypoints",
                label="Waypoints",
                kind="record_list",
                default=(),
                help="CARLA world points it passes, in order.",
                item_fields=(
                    FieldSpec("x", "x", "number", 0.0, unit="m"),
                    FieldSpec("y", "y", "number", 0.0, unit="m"),
                ),
            ),
            FieldSpec(
                name="speed_ms",
                label="Speed",
                kind="number",
                exclusive_minimum=0.0,
                default=1.3,
                unit="m/s",
                help="How fast it walks along the waypoints.",
            ),
            FieldSpec(
                name="poses",
                label="Keyframes file",
                kind="text",
                default=None,
                required=False,
                help=(
                    "A JSON file of full-body poses the motion passes "
                    "through.  Relative to the working directory."
                ),
            ),
            FieldSpec(
                name="duration_s",
                label="Duration",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="s",
                help=(
                    "Stop after this long.  Empty: at the last waypoint or "
                    "keyframe, whichever is later, or, with neither, at the "
                    "scenario's end."
                ),
            ),
            FieldSpec(
                name="seed",
                label="Seed",
                kind="int",
                minimum=0,
                maximum=MAX_SEED,
                default=None,
                required=False,
                help="The motion generator's draws. Leave empty to follow the "
                "run's seed.",
            ),
        ),
        description=(
            "Move a pedestrian -- its whole body and where it goes -- as the "
            "ARDY motion model generates it from words, waypoints and "
            "keyframes.  The model runs in a container the run starts first "
            "(backends.ardy), on this host's GPU."
        ),
    )
)

#: Mirrors ``TrajectoryFollowingMode``; ``test_authoring_registry`` keeps the
#: two in step (the codegen refuses an option that names no member).
_FOLLOWING_MODES: tuple[SelectOption, ...] = (
    SelectOption("position", "Position -- placed on it every tick (replay)"),
    SelectOption("follow", "Follow -- a controller drives along it"),
)

register_action_spec(
    ActionSpec(
        type_id="despawn",
        title="Despawn",
        category="Vehicle / Motion",
        builder="build_despawn_action",
        target="..actions:DespawnAction",
        actor_kinds=("vehicle", "pedestrian", "prop"),
        actor_optional=True,
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="name",
                label="Prop name",
                kind="text",
                default=None,
                required=False,
                help="With no actor: the name of the prop a Spawn card added.",
            ),
        ),
        description=(
            "Take a vehicle or pedestrian out of the world for good: its "
            "traffic backend lets go of it, its actor is destroyed and it is "
            "forgotten (a prop entity is taken away). Trigger it on its Set "
            "Goal card's Action state "
            "(Complete) to have a road user leave where its route ends, "
            "rather than drive on wherever its traffic takes it."
        ),
    )
)


def _relative_to_field(takes: str) -> FieldSpec:
    """A Spawn or Teleport card's ``relative_to``: a place against where
    another entity is when the card fires (#4525), in its frame or along its
    lane; it takes the place of *takes*."""
    return FieldSpec(
        name="relative_to",
        label="Relative to an entity",
        kind="record",
        default=None,
        required=False,
        help=(
            "A place against where another entity is as the card fires, "
            f"taking the place of {takes}: dx, dy in its frame (m ahead, m "
            "to its left), or d_lane, ds, offset along its lane (lanes "
            "across, +1 left; m on along it; m left of that lane's centre) "
            "-- one form, not both. dyaw turns it from the entity's heading "
            "or the lane (rad, counter-clockwise). Not the entity placed."
        ),
        item_fields=(
            FieldSpec("entity", "Entity", "entity", None),
            FieldSpec("dx", "Ahead", "number", None, unit="m", required=False),
            FieldSpec("dy", "Left", "number", None, unit="m", required=False),
            FieldSpec("d_lane", "Lanes across", "int", None, required=False),
            FieldSpec("ds", "Along its lane", "number", None, unit="m", required=False),
            FieldSpec("offset", "Offset", "number", None, unit="m", required=False),
            FieldSpec("dyaw", "Turned", "number", None, unit="rad", required=False),
        ),
    )


register_action_spec(
    ActionSpec(
        type_id="teleport",
        title="Teleport",
        category="Vehicle / Motion",
        builder="build_teleport_action",
        target="..actions:TeleportAction",
        actor_kinds=("vehicle", "pedestrian", "prop"),
        visual_kind="instant",
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..trajectory.authoring:authored_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("t", "t"),
                            ("heading", "heading"),
                            ("relative_to", "relative_to"),
                        ),
                    ),
                ),
            ),
        ),
        fields=(
            _relative_to_field("lanelet, s, t and heading"),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help=(
                    "The lanelet the entity is put on; 0 with a place "
                    "relative to an entity."
                ),
            ),
            FieldSpec(name="s", label="s", kind="number", default=0.0, unit="m"),
            FieldSpec(
                name="t",
                label="t",
                kind="number",
                default=0.0,
                unit="m",
                required=False,
            ),
            FieldSpec(
                name="heading",
                label="Heading",
                kind="number",
                default=0.0,
                unit="rad",
                required=False,
                help="Turned from the lane's direction.",
            ),
            FieldSpec(
                name="keep_speed",
                label="Keep speed",
                kind="bool",
                default=True,
                required=False,
                help="A road user keeps its speed along its new heading.",
            ),
            FieldSpec(
                name="lane_offset_m",
                label="Lane offset",
                kind="number",
                default=None,
                required=False,
                unit="m",
                help=(
                    "Metres left of its lane's centre a vehicle keeps as it "
                    "drives on from there (negative is right). Empty: the one "
                    "it keeps already."
                ),
            ),
        ),
        description=(
            "Move a vehicle, pedestrian or prop in the scene to another place "
            "at once: OpenSCENARIO's TeleportAction during a run.  Whatever "
            "drives it drives it on from there."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="spawn",
        title="Spawn",
        category="Vehicle / Motion",
        builder="build_spawn_action",
        target="..actions:SpawnAction",
        argmap=(("speed_ms", "speed"),),
        actor_kinds=("vehicle", "pedestrian", "prop"),
        actor_optional=True,
        visual_kind="instant",
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..trajectory.authoring:authored_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("t", "t"),
                            ("heading", "heading"),
                            ("route_vertex", "route_pose"),
                            ("relative_to", "relative_to"),
                        ),
                    ),
                ),
            ),
        ),
        fields=(
            _relative_to_field("lanelet, s, t, heading and route pose"),
            FieldSpec(
                name="route_pose",
                label="Route pose",
                kind="route_trajectory",
                default=None,
                required=False,
                help=(
                    "Its place as one route vertex ('kind key=value ...', as Route "
                    "vertices take them), placed on the scenario's route; it "
                    "takes the place of lanelet, s, t and heading.  With gap= "
                    "the gap between its box as spawned and the reference's "
                    "(ref=, default the ego) along the route: 'lane anchor=start "
                    "ds=<ego s> gap=10' puts its rear 10 m ahead of the ego's "
                    "front, gap=-10 its front 10 m behind the ego's rear."
                ),
            ),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                required=False,
                help=(
                    "The lanelet of the place it enters at. None (0): where "
                    "it was declared to spawn -- which an entity spawned on no "
                    "lanelet of its own does not have."
                ),
            ),
            FieldSpec(
                name="s",
                label="s",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="Along the lanelet from its start.",
            ),
            FieldSpec(
                name="t",
                label="t",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="Off the centreline, positive to the left.",
            ),
            FieldSpec(
                name="heading",
                label="Heading",
                kind="number",
                default=0.0,
                required=False,
                unit="rad",
                help="Turned from the lane's direction, counter-clockwise.",
            ),
            FieldSpec(
                name="name",
                label="Prop name",
                kind="text",
                default=None,
                required=False,
                help=(
                    "With no actor: the prop's name, which a Despawn card "
                    "removes it by (one standing of that name is replaced)."
                ),
            ),
            FieldSpec(
                name="blueprint",
                label="Prop",
                kind="text",
                default="static.prop.constructioncone",
                required=False,
                help=(
                    "With no actor: the CARLA prop (static.prop.*) it is. A "
                    "prop entity is its own blueprint (vehicle_type)."
                ),
            ),
            FieldSpec(
                name="on_ground",
                label="On the road surface",
                kind="bool",
                default=True,
                required=False,
                help=(
                    "A prop stands on the road surface under its place rather "
                    "than at the place's own height."
                ),
            ),
            FieldSpec(
                name="shift_max",
                label="Or up to this far on",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "If a road user stands on the place as the card fires, "
                    "the nearest clear place up to this far on along the lane "
                    "(0: there all the same). To wait for the place first, "
                    "put a Place clear condition in the trigger."
                ),
            ),
            FieldSpec(
                name="length",
                label="Footprint length",
                kind="number",
                minimum=0.0,
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "The length of the place it needs where its actor's outline "
                    "does not say it (a bicycle on a walker mesh); 0: its "
                    "actor's bounding box."
                ),
            ),
            FieldSpec(
                name="width",
                label="Footprint width",
                kind="number",
                minimum=0.0,
                default=0.0,
                required=False,
                unit="m",
                help="Its width, likewise; 0: its actor's bounding box.",
            ),
            FieldSpec(
                name="lanes",
                label="Shift along lanelets",
                kind="lanelet_list",
                default=[],
                required=False,
                help=(
                    "The lanelets, in order, a shift runs along -- the way its "
                    "route goes on -- and no further than their last. Empty: on "
                    "along the lane, the straightest way where it branches."
                ),
            ),
            FieldSpec(
                name="speed_ms",
                label="Speed",
                kind="number",
                default=0.0,
                required=False,
                unit="m/s",
                help="The speed it enters at, along its heading.",
            ),
        ),
        description=(
            "Bring a vehicle or pedestrian spawned out of the world (Spawn "
            "hidden) into the scene at a place, facing along its lane, at a "
            "speed -- or, with no actor, add a prop (a cone, a barrier...) by "
            "name; a prop entity (kind: prop) is put at the place. The "
            "counterpart of Despawn. Trigger an entity's Set Goal "
            "card on this card's Action state (Complete) to drive it on."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="stalled_object",
        title="Stalled Object",
        category="Adversity",
        builder="build_stalled_object_action",
        target="..actions.stalled_object:StalledObjectAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="pose",
                target="..coordinate:Lanelet2Pose",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("t", "t"),
                            ("heading", "heading"),
                        )
                    ),
                ),
            ),
        ),
        fields=(
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help="The lanelet the vehicle stands on.",
            ),
            FieldSpec(
                name="s",
                label="s",
                kind="number",
                default=0.0,
                unit="m",
                help="Along the lanelet from its start.",
            ),
            FieldSpec(
                name="t",
                label="t",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="Off the centreline, positive to the left.",
            ),
            FieldSpec(
                name="heading",
                label="Heading",
                kind="number",
                default=0.0,
                required=False,
                unit="rad",
                help="Turned from the lane's direction, counter-clockwise.",
            ),
            FieldSpec(
                name="start_time",
                label="Appears at",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="s",
                help="From the scenario's start.",
            ),
            FieldSpec(
                name="end_time",
                label="Removed at",
                kind="number",
                default=None,
                required=False,
                unit="s",
                help="From the scenario's start; empty: never.",
            ),
        ),
        description=(
            "TeraSim's stalled object: the vehicle stands still at a pose "
            "from one time to another, out of the world before and after.  "
            "Spawn it out of the world; two of them make a collision's "
            "aftermath."
        ),
    )
)

#: Mirrors ``AdversityLocation``; the codegen refuses an option that names no
#: member.  No default: an adversity fires anywhere only when told so.
_ADVERSITY_LOCATIONS: tuple[SelectOption, ...] = (
    SelectOption("any", "Anywhere"),
    SelectOption("intersection", "In or 25 m before a junction"),
    SelectOption("highway", "On a highway"),
    SelectOption("roundabout", "In or 25 m before a roundabout"),
)


#: Every adversarial action's fields: where it may fire, how it drives.
_ADVERSITY_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        name="location",
        label="Where",
        kind="select",
        options=_ADVERSITY_LOCATIONS,
        help="Where the adversity may fire; 'Anywhere' has to be chosen.",
    ),
    FieldSpec(
        name="following_mode",
        label="Following mode",
        kind="select",
        default="follow",
        options=_FOLLOWING_MODES,
    ),
)

#: The adversities that draw at random (a jaywalker's speed, a stopped
#: crosser's wait) take a seed, as the NADE card does (#2465).
_RANDOM_ADVERSITY_FIELDS: tuple[FieldSpec, ...] = (
    *_ADVERSITY_FIELDS,
    FieldSpec(
        name="seed",
        label="Seed",
        kind="int",
        minimum=0,
        maximum=MAX_SEED,
        default=None,
        required=False,
        help="The trigger's random draws. Leave empty to follow the run's seed.",
    ),
)


_ADVERSITY_NOTE = (
    "  Fires when its trigger holds at the chosen location (TeraSim's "
    "numbers), drives the planned path, then hands the entity back to traffic."
)

register_action_spec(
    ActionSpec(
        type_id="adversarial_brake",
        title="Adversarial Brake",
        category="Adversity",
        builder="build_adversarial_brake_action",
        target="..actions.adversarial:AdversarialBrakeAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Brake hard in front of a follower that keeps coming."
        + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="ignore_leader",
        title="Ignore Leader",
        category="Adversity",
        builder="build_ignore_leader_action",
        target="..actions.adversarial:IgnoreLeaderAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Drive on as if the close, slower leader were not there."
        + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="adversarial_cut_in",
        title="Adversarial Cut-in",
        category="Adversity",
        builder="build_adversarial_cut_in_action",
        target="..actions.adversarial:AdversarialCutInAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Change lane in front of a vehicle too close behind in the next lane."
        + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="adversarial_merge",
        title="Adversarial Merge",
        category="Adversity",
        builder="build_adversarial_merge_action",
        target="..actions.adversarial:AdversarialMergeAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Beside a merging lane, speed up or change in to cut a "
        "merging vehicle off." + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="lane_change_abort",
        title="Lane-change Abort",
        category="Adversity",
        builder="build_lane_change_abort_action",
        target="..actions.adversarial:LaneChangeAbortAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Start into the next lane in front of a vehicle too close "
        "behind there, then swerve back." + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="head_on",
        title="Head-on",
        category="Adversity",
        builder="build_head_on_action",
        target="..actions.adversarial:HeadOnAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Drive on at a leader coming the other way." + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="run_traffic_rule",
        title="Run Traffic Rule",
        category="Adversity",
        builder="build_run_traffic_rule_action",
        target="..actions.adversarial:RunTrafficRuleAction",
        actor_kinds=("vehicle",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Run the red or yellow light the vehicle is stopping for."
        + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="jaywalk",
        title="Jaywalk",
        category="Adversity",
        builder="build_jaywalk_action",
        target="..actions.adversarial:JaywalkAction",
        actor_kinds=("pedestrian",),
        visual_kind="continuous",
        fields=_RANDOM_ADVERSITY_FIELDS,
        description="Walk straight across the nearest road, off any crosswalk."
        + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="pedestrian_run_red_light",
        title="Pedestrian Runs a Red Light",
        category="Adversity",
        builder="build_pedestrian_run_red_light_action",
        target="..actions.adversarial:PedestrianRunRedLightAction",
        actor_kinds=("pedestrian",),
        visual_kind="continuous",
        fields=_ADVERSITY_FIELDS,
        description="Cross on red at the crosswalk the pedestrian waits at."
        + _ADVERSITY_NOTE,
    )
)

register_action_spec(
    ActionSpec(
        type_id="stop_crossing",
        title="Stop Crossing",
        category="Adversity",
        builder="build_stop_crossing_action",
        target="..actions.adversarial:StopCrossingAction",
        actor_kinds=("pedestrian",),
        visual_kind="continuous",
        fields=_RANDOM_ADVERSITY_FIELDS,
        description="Stop on the crosswalk a moment, then hurry across."
        + _ADVERSITY_NOTE,
    )
)

#: Mirrors ``AdversityKind``; the codegen refuses an option that names no
#: member.
_ADVERSITY_KINDS: tuple[SelectOption, ...] = (
    SelectOption("brake_check", "Brake check"),
    SelectOption("ignore_leader", "Ignore leader"),
    SelectOption("cut_in", "Cut in"),
    SelectOption("traffic_rule", "Run a red light"),
    SelectOption("jaywalking", "Jaywalk"),
    SelectOption("lane_change_abort", "Abort a lane change"),
    SelectOption("head_on", "Head-on"),
    SelectOption("running_red_light", "Cross on red"),
    SelectOption("stop_crossing", "Stop while crossing"),
    SelectOption("merge", "Cut off a merge"),
)

#: The route pose a construction zone's lane is measured from, in place of
#: its lanelet: a logical scenario places the zone on its route, on any map.
_ZONE_ROUTE_POSE = BuiltArgument(
    kwarg="route_pose",
    target="..trajectory.authoring:authored_route_pose",
    parts=(BuiltPart(args=(("route_vertex", "route_pose"),)),),
)


def _zone_route_pose_field(what: str) -> FieldSpec:
    """A construction zone card's ``route_pose`` field; *what* names what its
    start and end are (the work, the approach)."""
    return FieldSpec(
        name="route_pose",
        label="Route pose",
        kind="route_trajectory",
        default=None,
        required=False,
        help=(
            "Where the lane is measured from, as one lane route vertex "
            "('lane ds=... d_lane=... anchor=...', as Route vertices take "
            "them), placed on the scenario's route when the zone appears; it "
            f"takes the place of the lanelet, and {what} count from it."
        ),
    )


_CONSTRUCTION_SETTINGS = (
    "construction_type",
    "spacing",
    "work_zone_offset",
    "taper_length_in",
    "taper_length_out",
    "taper_type",
    "warning_zone_length",
    "buffer_zone_length",
    "termination_zone_length",
    "side",
)

register_action_spec(
    ActionSpec(
        type_id="construction_zone",
        title="Construction Zone",
        category="Adversity",
        builder="build_construction_zone_action",
        target="..actions.construction_zone:ConstructionZoneAction",
        scope="environment",
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="settings",
                target="..adversity.construction:ConstructionSettings",
                parts=(
                    BuiltPart(
                        args=tuple((name, name) for name in _CONSTRUCTION_SETTINGS)
                    ),
                ),
            ),
            _ZONE_ROUTE_POSE,
        ),
        fields=(
            _zone_route_pose_field("the work's start and end"),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help=(
                    "The lane the zone is on is measured from this lanelet's "
                    "start. Not needed with a route pose."
                ),
            ),
            FieldSpec(
                name="start_s",
                label="Work starts at",
                kind="number",
                default=100.0,
                unit="m",
                help="Along the lane; the warning signs stand before it.",
            ),
            FieldSpec(
                name="end_s",
                label="Work ends at",
                kind="number",
                default=250.0,
                unit="m",
                help="Along the lane, on past the lanelet's end if need be.",
            ),
            FieldSpec(
                name="start_time",
                label="Appears at",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="s",
                help="From the scenario's start.",
            ),
            FieldSpec(
                name="end_time",
                label="Cleared away at",
                kind="number",
                default=None,
                required=False,
                unit="s",
                help="From the scenario's start; empty: never.",
            ),
            FieldSpec(
                name="construction_type",
                label="Work zone of",
                kind="select",
                default="cone",
                options=(
                    SelectOption("cone", "Cones"),
                    SelectOption("barrier", "Barriers"),
                    SelectOption("mixed", "Cones and barriers"),
                ),
            ),
            FieldSpec(
                name="side",
                label="Closed from",
                kind="select",
                default="right",
                options=(
                    SelectOption("right", "The right"),
                    SelectOption("left", "The left"),
                    *_TRAFFIC_SIDE_OPTIONS,
                ),
                help=_TRAFFIC_SIDE_HELP,
            ),
            FieldSpec(
                name="spacing",
                label="Spacing",
                kind="number",
                exclusive_minimum=0.0,
                default=20.0,
                unit="m",
                help="Between the objects; 0.7 of it in a taper, 0.8 in the buffer.",
            ),
            FieldSpec(
                name="work_zone_offset",
                label="Work zone offset",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="Off the lane's centreline, positive to the left.",
            ),
            FieldSpec(
                name="taper_length_in",
                label="Entry taper",
                kind="number",
                minimum=0.0,
                default=60.0,
                required=False,
                unit="m",
            ),
            FieldSpec(
                name="taper_length_out",
                label="Exit taper",
                kind="number",
                minimum=0.0,
                default=30.0,
                required=False,
                unit="m",
            ),
            FieldSpec(
                name="taper_type",
                label="Taper",
                kind="select",
                default="linear",
                required=False,
                options=(
                    SelectOption("linear", "Linear"),
                    SelectOption("curved", "Curved"),
                ),
            ),
            FieldSpec(
                name="warning_zone_length",
                label="Warning zone",
                kind="number",
                minimum=0.0,
                default=100.0,
                required=False,
                unit="m",
            ),
            FieldSpec(
                name="buffer_zone_length",
                label="Buffer zone",
                kind="number",
                minimum=0.0,
                default=10.0,
                required=False,
                unit="m",
            ),
            FieldSpec(
                name="termination_zone_length",
                label="Termination zone",
                kind="number",
                minimum=0.0,
                default=30.0,
                required=False,
                unit="m",
            ),
            FieldSpec(
                name="close_lane",
                label="Close the lane to the traffic backend",
                kind="bool",
                default=True,
                help="SUMO routes no traffic onto it; the TrafficManager cannot.",
            ),
            FieldSpec(
                name="clear_traffic",
                label="Take background traffic in the zone off the road",
                kind="bool",
                default=True,
            ),
            FieldSpec(
                name="close_road",
                label="Close the whole road",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Where the work starts and where it ends, a barricade of "
                    "barriers across every lane of the road, both ways, read "
                    "off the map; the backend's closure and clearing take in "
                    "every one of those lanes."
                ),
            ),
        ),
        description=(
            "TeraSim's construction zone: warning signs, an entry taper of "
            "cones, a buffer, the work zone, an exit taper and termination "
            "signs along a lane, from one time to another."
        ),
    )
)

_URBAN_CONSTRUCTION_SETTINGS = (
    "construction_type",
    "spacing",
    "warning_zone_length",
    "merge_distance",
    "merge_signs",
    "side",
)

register_action_spec(
    ActionSpec(
        type_id="urban_construction_zone",
        title="Urban Construction Zone",
        category="Adversity",
        builder="build_urban_construction_zone_action",
        target="..actions.construction_zone:ConstructionZoneAction",
        scope="environment",
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="settings",
                target="..adversity.construction:ConstructionSettings",
                parts=(
                    BuiltPart(
                        args=tuple(
                            (name, name) for name in _URBAN_CONSTRUCTION_SETTINGS
                        ),
                        constants=(
                            ("layout", '"urban"'),
                            ("warning_sign_offset", "2.0"),
                        ),
                    ),
                ),
            ),
            _ZONE_ROUTE_POSE,
        ),
        fields=(
            _zone_route_pose_field("the approach's start and the intersection"),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help=(
                    "The approach is measured from this lanelet's start. Not "
                    "needed with a route pose."
                ),
            ),
            FieldSpec(
                name="start_s",
                label="Approach starts at",
                kind="number",
                default=0.0,
                unit="m",
                help="Along the lane; the warning signs stand from here.",
            ),
            FieldSpec(
                name="end_s",
                label="Intersection at",
                kind="number",
                default=300.0,
                unit="m",
                help="Along the lane: where the approach meets the intersection.",
            ),
            FieldSpec(
                name="start_time",
                label="Appears at",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="s",
                help="From the scenario's start.",
            ),
            FieldSpec(
                name="end_time",
                label="Cleared away at",
                kind="number",
                default=None,
                required=False,
                unit="s",
                help="From the scenario's start; empty: never.",
            ),
            FieldSpec(
                name="construction_type",
                label="Work zone of",
                kind="select",
                default="cone",
                options=(
                    SelectOption("cone", "Cones, every fifth a barrier"),
                    SelectOption("barrier", "Barriers"),
                    SelectOption("mixed", "Cones and barriers"),
                ),
            ),
            FieldSpec(
                name="side",
                label="Closed from",
                kind="select",
                default="right",
                options=(
                    SelectOption("right", "The right"),
                    SelectOption("left", "The left"),
                    *_TRAFFIC_SIDE_OPTIONS,
                ),
                help=_TRAFFIC_SIDE_HELP,
            ),
            FieldSpec(
                name="spacing",
                label="Spacing",
                kind="number",
                exclusive_minimum=0.0,
                default=10.0,
                unit="m",
                help="Between the work zone's objects; half of it in the merge taper.",
            ),
            FieldSpec(
                name="warning_zone_length",
                label="Warning zone",
                kind="number",
                minimum=0.0,
                default=200.0,
                required=False,
                unit="m",
                help="At most 0.3 of the approach, and three signs.",
            ),
            FieldSpec(
                name="merge_distance",
                label="Merge taper",
                kind="number",
                minimum=0.0,
                default=150.0,
                required=False,
                unit="m",
                help="Before the intersection, cones across the lane; 0: none.",
            ),
            FieldSpec(
                name="merge_signs",
                label="Merge signs",
                kind="int",
                minimum=0,
                default=2,
                required=False,
                help="Before the merge taper, 50 m apart.",
            ),
            FieldSpec(
                name="close_lane",
                label="Close the lane to the traffic backend",
                kind="bool",
                default=True,
                help="SUMO routes no traffic onto it; the TrafficManager cannot.",
            ),
            FieldSpec(
                name="clear_traffic",
                label="Take background traffic in the zone off the road",
                kind="bool",
                default=True,
            ),
        ),
        description=(
            "TeraSim's urban construction zone on an intersection approach: "
            "a short warning zone, cones along the curb, merge signs and a "
            "merge taper that shuts the lane before the intersection."
        ),
    )
)

_NADE_SETTINGS = (
    "max_controlled",
    "control_radius",
    "magnitude",
    "max_is_probability",
    "fixed_is_probability",
    "cooldown",
    "challenge_npcs",
)

register_action_spec(
    ActionSpec(
        type_id="adversarial_traffic",
        title="Adversarial Traffic (NADE)",
        category="Adversity",
        builder="build_adversarial_traffic_action",
        target="..actions.adversarial_traffic:AdversarialTrafficAction",
        scope="environment",
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="settings",
                target="..adversity.nade:NadeSettings",
                parts=(BuiltPart(args=tuple((name, name) for name in _NADE_SETTINGS)),),
            ),
        ),
        fields=(
            FieldSpec(
                name="adversities",
                label="Adversities",
                kind="record_list",
                default=(),
                help=(
                    "In order: an agent carries out the first whose trigger "
                    "fires where it is."
                ),
                item_fields=(
                    FieldSpec(
                        "kind", "Kind", "select", "brake_check", _ADVERSITY_KINDS
                    ),
                    FieldSpec(
                        "location", "Where", "select", "any", _ADVERSITY_LOCATIONS
                    ),
                    FieldSpec(
                        "probability",
                        "Probability",
                        "number",
                        0.001,
                        help="Naturalistic, a tick, when its trigger holds.",
                        minimum=0.0,
                        maximum=1.0,
                    ),
                ),
            ),
            FieldSpec(
                name="seed",
                label="Seed",
                kind="int",
                minimum=0,
                maximum=MAX_SEED,
                default=None,
                required=False,
                help="Leave empty to follow the run's seed.",
            ),
            FieldSpec(
                name="max_controlled",
                label="Vehicles considered",
                kind="int",
                default=5,
                help="The nearest this many vehicles around the ego.",
                minimum=0,
            ),
            FieldSpec(
                name="control_radius",
                label="Around the ego",
                kind="number",
                default=50.0,
                unit="m",
                minimum=0.0,
            ),
            FieldSpec(
                name="magnitude",
                label="IS magnitude",
                kind="number",
                default=20.0,
                help="q = clip(p x magnitude, 0, the most q).",
                minimum=0.0,
            ),
            FieldSpec(
                name="max_is_probability",
                label="Most q",
                kind="number",
                default=0.05,
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                name="fixed_is_probability",
                label="Fixed q",
                kind="number",
                default=0.0,
                help="Above 0, every adversity's q, in place of the clip.",
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                name="cooldown",
                label="Cooldown",
                kind="number",
                default=5.5,
                unit="s",
                help="After an adversity, how long before the next.",
                minimum=0.0,
            ),
            FieldSpec(
                name="challenge_npcs",
                label="Challenge NPCs too",
                kind="bool",
                default=False,
                help=(
                    "Not the ego only: an NPC victim avoids or accepts the "
                    "adversity, its own weight on the run's."
                ),
            ),
            FieldSpec(
                name="following_mode",
                label="Following mode",
                kind="select",
                default="follow",
                options=_FOLLOWING_MODES,
            ),
        ),
        description=(
            "TeraSim's NADE: every tick, the NPC or pedestrian near the ego "
            "whose adversity would challenge it carries it out, sampled with "
            "an importance-sampling probability, and the run keeps the weight "
            "that unbiases its statistics. One adversity at a time."
        ),
    )
)

#: The Set Speed cards' rate (SetSpeedAction's ``rate_kmh_s``).
_SPEED_RATE_FIELD = FieldSpec(
    name="rate_kmh_s",
    label="Rate",
    kind="number",
    exclusive_minimum=0.0,
    default=None,
    required=False,
    unit="km/h/s",
    help=(
        "Most the speed may change per second.  Leave empty to command the "
        "new speed at once."
    ),
)

register_action_spec(
    ActionSpec(
        type_id="set_speed",
        title="Set Speed",
        category="Vehicle / Motion",
        builder="build_set_speed_action",
        target="..actions:SetSpeedAction",
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="target_speed_kmh",
                label="Target speed",
                kind="number",
                minimum=0.0,
                default=30.0,
                unit="km/h",
                help=(
                    "A target, not a jump: whatever drives the vehicle gets "
                    "it there under its own acceleration limits."
                ),
            ),
            _SPEED_RATE_FIELD,
        ),
        description=(
            "Command a vehicle to drive at a new speed.  Given a rate, the "
            "card stays running until the vehicle has actually reached the "
            "speed, so another action can wait for the manoeuvre rather than "
            "for the command."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="follow_speed",
        title="Change Path Speed",
        category="Vehicle / Motion",
        builder="build_follow_speed_action",
        target="..actions:FollowSpeedAction",
        actor_kinds=("ego", "vehicle", "pedestrian"),
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="target_speed_ms",
                label="Target speed",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m/s",
                help=(
                    "The speed its path is driven at from here on; 0 stops "
                    "it on its path, where it stays."
                ),
            ),
            FieldSpec(
                name="rate_mps2",
                label="Rate",
                kind="number",
                exclusive_minimum=0.0,
                default=4.0,
                unit="m/s²",
                help=(
                    "How fast the speed changes, up or down: exactly this "
                    "much every second, from the speed its path has now."
                ),
            ),
        ),
        description=(
            "Retime the path a Set Goal card in Follow or Position mode "
            "drives this entity along (a route with no waypoint times or "
            "conditions), from when this card fires: its speed ramps at the "
            "rate to the target and holds it -- a lead car braking at "
            "-4 m/s² to a standstill on its path, say. The Set Goal card "
            "keeps the entity: nothing is handed back to traffic. On an "
            "entity no such card drives it warns and changes nothing."
        ),
    )
)

#: Mirrors ``MeetingPoint``; ``test_authoring_registry`` keeps the two in
#: step (the codegen refuses an option that names no member).
_MEETING_POINTS: tuple[SelectOption, ...] = (
    SelectOption("positions", "At the positions given"),
    SelectOption("paths_cross", "Where the paths cross"),
    SelectOption("reference_points", "Where reference points meet"),
)

#: Mirrors ``ArrivalStart``; ``test_authoring_registry`` keeps the two in
#: step.
_ARRIVAL_STARTS: tuple[SelectOption, ...] = (
    SelectOption("gentle", "Gently, from now"),
    SelectOption("hold", "Hold, then at full rate"),
)


def _arrival_place_fields(prefix: str, whose: str) -> tuple[FieldSpec, ...]:
    """The place fields of one of an Arrive Together card's points: a route
    pose, or a lanelet and s; *prefix* names them (``""`` or ``partner_``)."""
    return (
        FieldSpec(
            name=f"{prefix}position",
            label=f"{whose} point",
            kind="route_trajectory",
            default=None,
            required=False,
            help=(
                f"{whose} point as one route vertex ('kind key=value ...', as "
                "Route vertices take them), placed on the scenario's route as "
                "the card fires; it takes the place of lanelet and s. Not "
                "with Where the paths cross."
            ),
        ),
        FieldSpec(
            name=f"{prefix}lanelet_id",
            label=f"{whose} lanelet",
            kind="lanelet",
            default=0,
            required=False,
            help=f"Or the lanelet holding {whose.lower()} point (None: 0).",
        ),
        FieldSpec(
            name=f"{prefix}s",
            label=f"{whose} s",
            kind="number",
            default=0.0,
            required=False,
            unit="m",
            help="Along that lanelet from its start.",
        ),
    )


def _body_point_field(name: str, label: str, help_text: str) -> FieldSpec:
    """An Arrive Together card's reference point: one record ``{x, y}`` in a
    body's frame (x forward from its origin, y to its left)."""
    return FieldSpec(
        name=name,
        label=label,
        kind="record",
        default=None,
        required=False,
        unit="m",
        help=help_text,
        item_fields=(
            FieldSpec("x", "Forward", "number", 0.0, unit="m", required=False),
            FieldSpec("y", "Left", "number", 0.0, unit="m", required=False),
        ),
    )


register_action_spec(
    ActionSpec(
        type_id="arrive_together",
        title="Arrive Together",
        category="Vehicle / Motion",
        builder="build_arrive_together_action",
        target="..actions:ArriveTogetherAction",
        actor_kinds=("vehicle", "pedestrian"),
        visual_kind="continuous",
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..trajectory.authoring:authored_optional_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("route_vertex", "position"),
                        )
                    ),
                ),
            ),
            BuiltArgument(
                kwarg="partner_position",
                target="..trajectory.authoring:authored_optional_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "partner_lanelet_id"),
                            ("s", "partner_s"),
                            ("route_vertex", "partner_position"),
                        )
                    ),
                ),
            ),
            BuiltArgument(
                kwarg="partner_reference",
                target="..trajectory.authoring:authored_body_point",
                parts=(BuiltPart(args=(("record", "partner_reference"),)),),
            ),
            BuiltArgument(
                kwarg="actor_reference",
                target="..trajectory.authoring:authored_body_point",
                parts=(BuiltPart(args=(("record", "actor_reference"),)),),
            ),
        ),
        fields=(
            _entity_field("partner", "Partner", required=False),
            FieldSpec(
                name="meet",
                label="Points",
                kind="select",
                options=_MEETING_POINTS,
                default="positions",
                required=False,
                help=(
                    "Where the two points are: given below; where the "
                    "partner's path (the ego's: the scenario route) first "
                    "crosses this entity's; or where a point on the partner's "
                    "body meets a point on this entity's, each on its path "
                    "-- both found as the card starts."
                ),
            ),
            *_arrival_place_fields("", "Its"),
            *_arrival_place_fields("partner_", "Partner's"),
            FieldSpec(
                name="final_speed_ms",
                label="Final speed",
                kind="number",
                minimum=0.0,
                default=None,
                required=False,
                unit="m/s",
                help="The speed it arrives at. Empty: any.",
            ),
            FieldSpec(
                name="final_speed_delta_ms",
                label="Or partner's speed plus",
                kind="number",
                default=None,
                required=False,
                unit="m/s",
                help="A final speed relative to the partner's: its speed plus this.",
            ),
            FieldSpec(
                name="final_speed_factor",
                label="Or partner's speed times",
                kind="number",
                minimum=0.0,
                default=None,
                required=False,
                help="A final speed relative to the partner's: its speed times this.",
            ),
            FieldSpec(
                name="steady_state_time_s",
                label="Steady for the last",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="s",
                help=(
                    "Hold the final speed for this long before arriving, "
                    "whatever the partner does then (needs a final speed)."
                ),
            ),
            FieldSpec(
                name="steady_state_distance_m",
                label="Or steady for the last",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="m",
                help="Or for this far before arriving (needs a final speed).",
            ),
            FieldSpec(
                name="lead_time_s",
                label="Ahead of the partner by",
                kind="number",
                default=0.0,
                required=False,
                unit="s",
                help=(
                    "Arrive this long before the partner reaches its point "
                    "(negative: after it), timed from the partner's progress "
                    "every tick. 0: together."
                ),
            ),
            FieldSpec(
                name="tolerance_m",
                label="Arrived within",
                kind="number",
                minimum=0.0,
                default=0.0,
                required=False,
                unit="m",
                help="How near its point counts as arrived (0: on reaching it).",
            ),
            FieldSpec(
                name="partner_tolerance_m",
                label="Partner arrived within",
                kind="number",
                minimum=0.0,
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "How near its point counts as the partner having arrived "
                    "(0: on reaching it)."
                ),
            ),
            FieldSpec(
                name="max_acceleration_mps2",
                label="Max acceleration",
                kind="number",
                exclusive_minimum=0.0,
                default=3.0,
                required=False,
                unit="m/s²",
            ),
            FieldSpec(
                name="max_deceleration_mps2",
                label="Max deceleration",
                kind="number",
                exclusive_minimum=0.0,
                default=6.0,
                required=False,
                unit="m/s²",
            ),
            FieldSpec(
                name="max_speed_ms",
                label="Max speed",
                kind="number",
                exclusive_minimum=0.0,
                default=30.0,
                required=False,
                unit="m/s",
                help="Set a pedestrian's to what it can walk or run.",
            ),
            FieldSpec(
                name="min_speed_ms",
                label="Min speed",
                kind="number",
                minimum=0.0,
                default=None,
                required=False,
                unit="m/s",
                help=(
                    "The least pace it is planned at: early, it holds this and "
                    "arrives early rather than slow down to wait for the "
                    "partner (late, it still speeds up). At most the final "
                    "speed. Empty: down to a standstill."
                ),
            ),
            FieldSpec(
                name="start",
                label="Start",
                kind="select",
                options=_ARRIVAL_STARTS,
                default="gentle",
                required=False,
                help=(
                    "How it changes to the final speed: at the gentlest rate "
                    "that arrives on time, from now; or keep its speed (stand, "
                    "from rest) and change at Max acceleration / deceleration "
                    "at the latest moment -- a Euro NCAP target launched at "
                    "its run-up acceleration."
                ),
            ),
            FieldSpec(
                name="partner_reference_ahead_m",
                label="Partner's reference ahead",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "Where the paths cross: the partner arrives with this "
                    "point ahead of its origin at the crossing (its front: "
                    "half its length)."
                ),
            ),
            FieldSpec(
                name="across_partner_m",
                label="Across the partner",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "Where the paths cross: its point lies this far to the "
                    "partner's left of the crossing, square to the partner's "
                    "heading (negative: right) -- an impact location."
                ),
            ),
            FieldSpec(
                name="actor_reference_ahead_m",
                label="Its reference ahead",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "Where the paths cross: it arrives with this point ahead "
                    "of its origin at its point (a bicycle's front wheel)."
                ),
            ),
            _body_point_field(
                "partner_reference",
                "Partner's reference point",
                "Where reference points meet: the point on the partner's body "
                "that meets this entity's -- x forward from its origin, y to "
                "its left (the ego's front at an impact location: x half its "
                "length, y (p / 100 - 0.5) times its width). Empty: its origin.",
            ),
            _body_point_field(
                "actor_reference",
                "Its reference point",
                "Where reference points meet: the point on this entity's body "
                "that meets the partner's -- x forward, y to its left (a car's "
                "front corner, a bicycle's front wheel). Empty: its origin.",
            ),
        ),
        description=(
            "Time this entity to reach its point exactly when its partner "
            "(the ego, by default) reaches its own, however the partner "
            "drives up: every tick the path a Set Goal card in Follow or "
            "Position mode drives it along is retimed from the partner's "
            "progress. Optionally it arrives at a final speed held constant "
            "for a last stretch, during which the partner is no longer "
            "watched. Only its speed changes; the Set Goal card keeps it."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="speed_cap",
        title="Speed Cap",
        category="Vehicle / Motion",
        builder="build_speed_cap_action",
        target="..actions:SpeedCapAction",
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="relative_to",
                label="Relative to",
                kind="entity",
                default=None,
                help=(
                    "The entity whose speed caps the vehicle's: a selector "
                    "follows whichever it picks each tick."
                ),
            ),
            FieldSpec(
                name="delta_kmh",
                label="Delta",
                kind="number",
                default=0.0,
                required=False,
                unit="km/h",
                help="Added to its speed (times the factor); the cap.",
            ),
            FieldSpec(
                name="factor",
                label="Factor",
                kind="number",
                minimum=0.0,
                default=1.0,
                required=False,
                help="Its speed is multiplied by this before the delta is added.",
            ),
        ),
        description=(
            "Keep a vehicle no faster than another entity's speed, times a "
            "factor, plus a delta, from when the card fires until the end: "
            "it caps whatever speed the speed cards command, and takes no "
            "control of its own.  With a selector of the vehicle ahead, the "
            "vehicle closes on it at the delta more and keeps its own speed "
            "with none ahead."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="set_relative_speed",
        title="Set Relative Speed",
        category="Vehicle / Motion",
        builder="build_set_relative_speed_action",
        target="..actions:SetSpeedAction",
        visual_kind="continuous",
        fields=(
            FieldSpec(
                name="relative_to",
                label="Relative to",
                kind="entity",
                default=None,
                help="The entity whose speed the target is relative to.",
            ),
            FieldSpec(
                name="delta_kmh",
                label="Delta",
                kind="number",
                default=0.0,
                required=False,
                unit="km/h",
                help="Added to its speed (times the factor); negative for slower.",
            ),
            FieldSpec(
                name="factor",
                label="Factor",
                kind="number",
                minimum=0.0,
                default=1.0,
                required=False,
                help="Its speed is multiplied by this before the delta is added.",
            ),
            FieldSpec(
                name="continuous",
                label="Follow continuously",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Read its speed every tick and keep following it (the card "
                    "never completes); off reads it once, when the card starts."
                ),
            ),
            FieldSpec(
                name="max_kmh",
                label="At most",
                kind="number",
                minimum=0.0,
                default=None,
                required=False,
                unit="km/h",
                help="The target is never faster than this; empty for no cap.",
            ),
            FieldSpec(
                name="otherwise_kmh",
                label="Without it",
                kind="number",
                minimum=0.0,
                default=None,
                required=False,
                unit="km/h",
                help=(
                    "The target while the entity is not in the scene (or a "
                    "selector picks none); empty commands nothing meanwhile."
                ),
            ),
            _SPEED_RATE_FIELD,
        ),
        description=(
            "Command a vehicle to drive at another entity's speed, times a "
            "factor, plus a delta (OpenSCENARIO's RelativeTargetSpeed).  Read "
            "once when the card starts -- given a rate, it stays running until "
            "the vehicle has reached that speed -- or followed every tick.  "
            "The entity may be a selector: followed continuously, whichever "
            "entity it picks each tick."
        ),
    )
)

# The traffic's parameters (TrafficParametersAction): one field per number, a
# mean and a std per parameter, assembled into the parameter objects the action
# takes by traffic.authoring.
_VEHICLE_SPREADS: tuple[tuple[str, str, str, str], ...] = (
    ("speed_factor", "Speed factor", "", "Desired speed as a multiple of the limit."),
    ("min_gap_m", "Gap when standing", "m", "Gap kept to the vehicle ahead."),
    ("ignore_lights", "Run red lights", "", "Probability (0-1); traffic_manager."),
    ("ignore_signs", "Ignore stop signs", "", "Probability (0-1); traffic_manager."),
    ("ignore_vehicles", "Ignore vehicles", "", "Probability (0-1); traffic_manager."),
    ("ignore_walkers", "Ignore pedestrians", "", "Probability (0-1); traffic_manager."),
    (
        "random_lane_changes",
        "Random lane changes",
        "",
        "Probability (0-1); traffic_manager.",
    ),
    ("accel", "Acceleration", "m/s^2", "sumo."),
    ("decel", "Braking", "m/s^2", "sumo; also the visibility's."),
    ("reaction_time_s", "Reaction time", "s", "sumo; also the visibility's."),
    ("imperfection", "Imperfection", "", "Driver imperfection (0-1); sumo."),
    ("max_lateral_speed_mps", "Max lateral speed", "m/s", "sumo."),
    (
        "max_lateral_accel",
        "Max lateral acceleration",
        "m/s^2",
        "sumo, with its sublane model (lateral_resolution_m).",
    ),
)
_PEDESTRIAN_SPREADS: tuple[tuple[str, str, str, str], ...] = (
    ("walking_speed_mps", "Walking speed", "m/s", "sumo."),
    ("pedestrian_min_gap_m", "Pedestrian gap", "m", "Gap to the person ahead; sumo."),
    (
        "red_light_violation_s",
        "Cross on red within",
        "s",
        "Set before the run only (traffic.pedestrians); sumo.",
    ),
)
# The bicycles' fields are all ``bicycle_*``, apart from the vehicles' and the
# pedestrians' of the same name on the same form.
_BICYCLE_SPREADS: tuple[tuple[str, str, str, str], ...] = (
    (
        "bicycle_max_speed_mps",
        "Bicycle speed",
        "m/s",
        "Set before the run only (traffic.bicycles); sumo.",
    ),
    ("bicycle_accel", "Bicycle acceleration", "m/s^2", "sumo."),
    ("bicycle_decel", "Bicycle braking", "m/s^2", "sumo."),
    ("bicycle_min_gap_m", "Bicycle gap", "m", "Gap to the one ahead; sumo."),
    ("bicycle_reaction_time_s", "Rider reaction time", "s", "sumo."),
    ("bicycle_imperfection", "Rider imperfection", "", "0-1; sumo."),
    ("bicycle_max_lateral_speed_mps", "Bicycle lateral speed", "m/s", "sumo."),
    (
        "bicycle_red_light_violation_s",
        "Ride on red within",
        "s",
        "Set before the run only (traffic.bicycles); sumo.",
    ),
)


def _spread_fields(
    spreads: "tuple[tuple[str, str, str, str], ...]",
) -> "tuple[FieldSpec, ...]":
    """A mean and a std field per parameter, both optional."""
    fields: list[FieldSpec] = []
    for name, label, unit, note in spreads:
        fields.append(
            FieldSpec(
                name=f"{name}_mean",
                label=f"{label} (mean)",
                kind="number",
                default=None,
                required=False,
                unit=unit,
                help=f"{note}  Leave empty to keep the run's.",
            )
        )
        fields.append(
            FieldSpec(
                name=f"{name}_std",
                label=f"{label} (std)",
                kind="number",
                default=None,
                required=False,
                unit=unit,
                help="Spread between road users; empty or 0: all the same.",
                minimum=0.0,
            )
        )
    return tuple(fields)


def _spread_args(
    spreads: "tuple[tuple[str, str, str, str], ...]",
) -> "tuple[tuple[str, str], ...]":
    return tuple(
        (f"{name}_{stat}", f"{name}_{stat}")
        for name, _, _, _ in spreads
        for stat in ("mean", "std")
    )


_TRAFFIC_BOOLEANS = (
    FieldSpec(
        name="lane_changes",
        label="Lane changes of their own accord",
        kind="bool",
        default=None,
        required=False,
        help="Empty: keep the run's.",
    ),
    FieldSpec(
        name="follow_visibility",
        label="Slow to what drivers see",
        kind="bool",
        default=None,
        required=False,
        help="traffic_manager, sumo.  Empty: keep the run's.",
    ),
)
_VEHICLES_ARGUMENT = BuiltArgument(
    kwarg="vehicles",
    target="..traffic.authoring:authored_vehicle_parameters",
    parts=(
        BuiltPart(
            args=_spread_args(_VEHICLE_SPREADS)
            + (
                ("lane_changes", "lane_changes"),
                ("follow_visibility", "follow_visibility"),
            ),
        ),
    ),
)
_TRAFFIC_PARAMETERS_HELP = (
    "Each road user draws its own value of a parameter from a normal "
    "distribution of the mean and std given; the fields left empty keep their "
    "values. A field the run's traffic backend cannot change during a run is "
    "refused before the run starts."
)

register_action_spec(
    ActionSpec(
        type_id="traffic_parameters",
        title="Traffic Parameters",
        category="Traffic",
        builder="build_traffic_parameters_action",
        target="..actions:TrafficParametersAction",
        scope="environment",
        visual_kind="instant",
        builds=(
            _VEHICLES_ARGUMENT,
            BuiltArgument(
                kwarg="pedestrians",
                target="..traffic.authoring:authored_pedestrian_parameters",
                parts=(BuiltPart(args=_spread_args(_PEDESTRIAN_SPREADS)),),
            ),
            BuiltArgument(
                kwarg="bicycles",
                target="..traffic.authoring:authored_bicycle_parameters",
                parts=(BuiltPart(args=_spread_args(_BICYCLE_SPREADS)),),
            ),
        ),
        fields=_spread_fields(_VEHICLE_SPREADS)
        + _TRAFFIC_BOOLEANS
        + _spread_fields(_PEDESTRIAN_SPREADS)
        + _spread_fields(_BICYCLE_SPREADS),
        description=(
            "Change the run's traffic -- every vehicle, pedestrian and bicycle -- from "
            "this point on: they draw the changed parameters again. "
            + _TRAFFIC_PARAMETERS_HELP
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="vehicle_parameters",
        title="Vehicle Parameters",
        category="Vehicle / Motion",
        builder="build_vehicle_parameters_action",
        target="..actions:TrafficParametersAction",
        # An NPC: the ego is driven by what it is (Autoware, a policy), not by
        # the traffic backend's driver model.
        actor_kinds=("vehicle",),
        visual_kind="instant",
        builds=(_VEHICLES_ARGUMENT,),
        fields=_spread_fields(_VEHICLE_SPREADS) + _TRAFFIC_BOOLEANS,
        description=(
            "Change one vehicle's driving from this point on: it draws the "
            "changed parameters again, and the rest of the traffic keeps its. "
            + _TRAFFIC_PARAMETERS_HELP
        ),
    )
)

#: Mirrors ``RoutingMode``; ``test_authoring_registry`` keeps the two in step.
_ROUTING_MODES: tuple[SelectOption, ...] = (
    SelectOption("driver", "Driver -- its own driver, Lanelet2 routes between"),
    SelectOption("follow", "Follow -- a controller, straight legs between"),
    SelectOption("position", "Position -- placed on the legs every tick"),
)

register_action_spec(
    ActionSpec(
        type_id="routing",
        title="Set Goal",
        category="Vehicle / Motion",
        builder="build_routing_action",
        target="..actions:RoutingAction",
        argmap=(
            ("speed_ms", "speed"),
            ("initial_speed_ms", "initial_speed"),
            ("acceleration_mps2", "acceleration"),
        ),
        actor_kinds=("ego", "vehicle", "pedestrian"),
        visual_kind="continuous",
        vertex_conditions=True,
        # The route is a goal and via lanelets, or written-out waypoints, and
        # the time reference is several fields: what the constructor's
        # signature alone cannot say.
        builds=(
            BuiltArgument(
                kwarg="goal",
                target="..trajectory.authoring:authored_goal",
                parts=(
                    BuiltPart(
                        args=(
                            ("path_source", "path_source"),
                            ("lanelet_id", "goal_lanelet_id"),
                            ("s", "goal_s"),
                        ),
                    ),
                ),
            ),
            BuiltArgument(
                kwarg="waypoints",
                target="..trajectory.authoring:authored_waypoints",
                parts=(
                    BuiltPart(
                        args=(
                            ("path_source", "path_source"),
                            ("lanelet_ids", "waypoint_lanelet_ids"),
                        ),
                    ),
                ),
            ),
            BuiltArgument(
                kwarg="trajectory",
                target="..trajectory.authoring:authored_route",
                parts=(
                    BuiltPart(
                        args=(
                            ("path_source", "path_source"),
                            ("vertices", "vertices"),
                            ("lanelet_ids", "lanelet_ids"),
                            ("speed_kmh", "speed_kmh"),
                            ("lateral_offset_m", "lateral_offset_m"),
                            ("relative_vertices", "relative_vertices"),
                            ("reference_entity", "reference_entity"),
                            ("route_vertices", "route_vertices"),
                        ),
                        sources=(("advance", "advance_conditions"),),
                    ),
                ),
            ),
            BuiltArgument(
                kwarg="time_reference",
                target="..trajectory.authoring:authored_timing",
                parts=(
                    BuiltPart(
                        args=(
                            ("time_domain", "time_domain"),
                            ("scale", "time_scale"),
                            ("offset", "time_offset"),
                        ),
                    ),
                ),
            ),
        ),
        # A goal is what an ego needs in order to become ready, and the runner
        # waits for ready before the loop starts.  Landing this card on the tick
        # loop would deliver the goal to a stack nobody is listening to any more.
        default_phase="init",
        fields=(
            FieldSpec(
                name="path_source",
                label="Path",
                kind="select",
                default="goal",
                options=(
                    SelectOption("goal", "Goal lanelet, via lanelets"),
                    SelectOption("vertices", "Vertices (map frame)"),
                    SelectOption("lanelets", "Along lanelets"),
                    SelectOption("relative_lane", "Relative to an entity's lane"),
                    SelectOption("route", "Along the scenario's route (logical)"),
                ),
                help=(
                    "A goal is a lanelet to go to, through the via lanelets. "
                    "Vertices are written out below -- a recording transcribes "
                    "to them; a lanelet path follows the centrelines of the "
                    "lanelets picked on the map; relative vertices are lanes "
                    "and metres from where an entity is when the action starts; "
                    "route vertices are placed against the route the "
                    "scenario's route search found, on any map."
                ),
            ),
            FieldSpec(
                name="goal_lanelet_id",
                place="goal",
                label="Goal lanelet",
                kind="lanelet",
                default=None,
                required=False,
                help=(
                    "Where this vehicle is being sent. An Autoware ego plans "
                    "its route there, and will not move without a goal; a "
                    "vehicle the traffic backend drives, ego or NPC, is handed "
                    "the route there; a driver-policy ego ignores it. The "
                    "ego's own goal is set on the ego itself, beside its spawn."
                ),
            ),
            FieldSpec(
                name="goal_s",
                label="s",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="Along the goal lanelet from its start.",
            ),
            FieldSpec(
                name="waypoint_lanelet_ids",
                label="Via lanelets",
                kind="lanelet_list",
                default=[],
                required=False,
                help=(
                    "Lanelets the route passes through on the way, in order. "
                    "Empty: the shortest way to the goal."
                ),
            ),
            FieldSpec(
                name="mode",
                label="Driven by",
                kind="select",
                default="driver",
                options=_ROUTING_MODES,
                help=(
                    "Driver: the entity's own driver (the traffic backend, the "
                    "pedestrian route walker, Autoware) drives Lanelet2 routes "
                    "between the waypoints, its speed set to meet their times. "
                    "Follow: a controller drives straight legs between them. "
                    "Position: placed on the legs every tick (a replay). "
                    "A goal lanelet is a destination for its driver: Driver only."
                ),
            ),
            FieldSpec(
                name="vertices",
                label="Vertices",
                kind="trajectory",
                default=None,
                required=False,
                help=(
                    "One vertex per line: x, y[, yaw] in the map frame (m, "
                    "rad).  Leave yaw empty to face along the path.  A vertex's "
                    "time is its Trajectory time waypoint condition, below."
                ),
            ),
            FieldSpec(
                name="lanelet_ids",
                label="Lanelets",
                kind="lanelet_list",
                default=None,
                required=False,
                help=(
                    "The route, in the order it is driven: each lanelet "
                    "starts within 8 m of where the one before it ends."
                ),
            ),
            FieldSpec(
                name="speed_kmh",
                label="Path speed",
                kind="number",
                default=30.0,
                required=False,
                # The builder refuses a negative speed (#2608); say so here.
                minimum=0.0,
                unit="km/h",
                help="Times the lanelet path; 0 leaves it untimed; empty uses 30 km/h.",
            ),
            FieldSpec(
                name="lateral_offset_m",
                label="Lateral offset",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="From the lanelets' centreline, positive to the left.",
            ),
            FieldSpec(
                name="reference_entity",
                label="Relative to",
                kind="entity",
                default=None,
                required=False,
                help=(
                    "The entity relative vertices are measured from; leave "
                    "empty for the entity that follows the trajectory."
                ),
            ),
            FieldSpec(
                name="relative_vertices",
                label="Relative vertices",
                kind="relative_lane_trajectory",
                default=None,
                required=False,
                help=(
                    "One vertex per line: ds[, offset][, d_lane][, yaw] -- "
                    "metres along the reference's lane (negative behind), "
                    "metres from the lane centre (positive left), lanes across "
                    "(+1 left, -1 right), heading from the lane (rad, positive "
                    "left; empty faces along the path).  Times are waypoint "
                    "conditions, below.  Placed when the action starts; whether "
                    "the lanes exist is only known then."
                ),
            ),
            FieldSpec(
                name="route_vertices",
                label="Route vertices",
                kind="route_trajectory",
                default=None,
                required=False,
                help=(
                    "One vertex per line, 'kind key=value ...': "
                    "lane ds= offset= d_lane= side= yaw= anchor= gap= ref= "
                    "lateral_speed= lateral_acceleration= | "
                    "opposite ds= lane= offset= side= yaw= anchor= gap= ref= | "
                    "crossing junction= "
                    "approach=same|left|right|opposite|kerb|offside distance= "
                    "turn= offset= yaw= d_lane= side= path= "
                    "origin=entry|cross|centre | "
                    "crosswalk junction= leg=entry|exit segment= side=left|right|kerb|opposite "
                    "along= yaw= | roadside ds= side=left|right|kerb|opposite "
                    "kerb_distance= kerb_to=centre|near_side yaw= anchor= gap= "
                    "ref=.  "
                    "ds counts from the anchor (start, end, segment:K:start|end|crosswalk, "
                    "junction:K:entry|exit|centre|stop, cross:K:<approach>:<turn>) or, "
                    "without one, from the ego.  A crossing's distance counts "
                    "from its junction entry, or with origin=cross from where it "
                    "crosses the route, origin=centre from its point nearest the "
                    "junction's centre.  A lane, opposite or crossing vertex's "
                    "side (left|right|kerb|opposite, default left) is the side "
                    "a positive offset and d_lane go towards.  With gap= (a "
                    "lane, opposite or roadside vertex), ds is where the "
                    "reference's origin is (ref=, an entity; default the ego, "
                    "and without an anchor where it is now) and the vertex is "
                    "put so that the gap between its box and the reference's "
                    "box along the route is gap metres: ahead for gap >= 0 "
                    "(front to rear), behind for gap < 0 (rear to front), "
                    "from the boxes as spawned.  A lane or crossing "
                    "vertex's offset=kerb_pass side=kerb (or side=opposite, as "
                    "route.kerb_pass.side) rides in the middle of the room "
                    "route.kerb_pass leaves on that side.  A lane vertex "
                    "after the first with lateral_speed= (m/s) and/or "
                    "lateral_acceleration= (m/s2) is a lane shift: the "
                    "stretch arriving at it is the quickest sideways move "
                    "from the vertex before that keeps within them at the "
                    "run's speed (Speed, else the entity's own), the vertex "
                    "moved on along the route as far as the move takes "
                    "(Follow or Position mode, no time reference or "
                    "waypoint conditions).  "
                    "Placed when the action starts."
                ),
            ),
            FieldSpec(
                name="speed_ms",
                label="Speed where no time paces",
                kind="number",
                default=None,
                required=False,
                unit="m/s",
                help=(
                    "Where no waypoint time paces the entity: without a time "
                    "reference, and after a waypoint condition once the next "
                    "time has passed. Empty: its driver's own speed (Driver), "
                    "the speed it has when the action starts (Follow, Position)."
                ),
            ),
            FieldSpec(
                name="acceleration_mps2",
                label="Acceleration",
                kind="number",
                exclusive_minimum=0.0,
                default=None,
                required=False,
                unit="m/s²",
                help=(
                    "Follow and Position, no time reference and no waypoint "
                    "conditions: ramp from the start speed to the speed above "
                    "at this rate, up or down, rather than go at it from the "
                    "start. Empty: no ramp."
                ),
            ),
            FieldSpec(
                name="initial_speed_ms",
                label="Start speed",
                kind="number",
                minimum=0.0,
                default=None,
                required=False,
                unit="m/s",
                help=(
                    "Where the acceleration ramps from (0: pull away from a "
                    "standstill). Empty: the speed it has when the action "
                    "starts. Needs an acceleration."
                ),
            ),
            FieldSpec(
                name="stop_at_goal",
                label="Stop at the goal",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Driver mode, a vehicle: stop where the route ends and stay "
                    "there, rather than drive on at its driver's own speed."
                ),
            ),
            FieldSpec(
                name="lane_offset_m",
                label="Lane offset",
                kind="number",
                default=None,
                required=False,
                unit="m",
                help=(
                    "Metres left of the lane centre kept while the driver "
                    "drives the route (driver mode): negative is right. Kept "
                    "after the route ends. Empty: the driver's own place in "
                    "the lane."
                ),
            ),
            FieldSpec(
                name="stop_for_walkers",
                label="Stop for walkers",
                kind="bool",
                default=True,
                required=False,
                help=(
                    "Follow mode, a vehicle: brake for a walker in its way, as "
                    "the TrafficManager would. Off, it is driven on along its "
                    "route whatever is in its way -- a test's driving robot, "
                    "run into its target on purpose."
                ),
            ),
            FieldSpec(
                name="time_domain",
                label="Time reference",
                kind="select",
                default="none",
                options=(
                    SelectOption("relative", "From when the action starts"),
                    SelectOption("absolute", "From when the scenario starts"),
                    SelectOption("none", "None -- keep the entity's own speed"),
                ),
                help=(
                    "A vertex at time t is reached at t * scale + offset, "
                    "counted from the start this names."
                ),
            ),
            FieldSpec(
                name="time_scale",
                label="Time scale",
                kind="number",
                default=1.0,
                help="2 plays the trajectory at half speed.",
            ),
            FieldSpec(
                name="time_offset",
                label="Time offset",
                kind="number",
                default=0.0,
                unit="s",
            ),
            FieldSpec(
                name="initial_distance_offset",
                label="Start this far along",
                kind="number",
                minimum=0.0,
                default=0.0,
                unit="m",
                help=(
                    "Along written-out waypoints; a goal lanelet has none to "
                    "start along, so leave it 0."
                ),
            ),
            *_TURN_BACK_FIELDS,
            FieldSpec(
                name="cross_factor",
                label="Crosses away from crossings",
                kind="number",
                default=None,
                required=False,
                help=(
                    "For a pedestrian walked by CARLA's walker controller: the "
                    "probability (0 to 1) that its route may cross a road away "
                    "from a crossing -- 1 for a recorded walk that did, 0 keeps "
                    "it to crossings. Empty is CARLA's default (0)."
                ),
            ),
            FieldSpec(
                name="walking_speed",
                label="Walking speed",
                kind="number",
                exclusive_minimum=0.0,
                default=1.4,
                required=False,
                unit="m/s",
                help="How fast a pedestrian walks the route. A vehicle ignores it.",
            ),
        ),
        description=(
            "Send a vehicle or pedestrian to a goal, through waypoints, on "
            "time. The route is a goal lanelet with via lanelets, or "
            "waypoints written out -- map poses, lanelets, poses relative to "
            "an entity's lane or to the scenario's route -- each departed on "
            "its time, on a waypoint condition, or on arrival. Driver mode "
            "hands the route to the entity's own driver and sets its speed to "
            "meet the times (an Autoware ego takes the route only); Follow and "
            "Position move the entity along straight legs themselves. The "
            "ego's own destination is set on the ego, beside its spawn: a "
            "card is for changing it mid-run, or for another road user."
        ),
    )
)

register_action_spec(
    ActionSpec(
        type_id="traffic_signal",
        title="Set Traffic Signal",
        category="Environment",
        builder="build_traffic_signal_action",
        target="..actions:TrafficSignalAction",
        choices=(
            ArgumentChoice(
                kwarg="lanelet2_traffic_light_ids",
                discriminator="target",
                cases=(
                    ArgumentCase("all", constant="..actions:TrafficLightTarget.ALL"),
                    ArgumentCase("ids", field="lanelet2_traffic_light_ids"),
                    ArgumentCase(
                        "route", constant="..actions:TrafficLightTarget.ROUTE"
                    ),
                ),
            ),
        ),
        scope="environment",
        visual_kind="instant",
        fields=(
            FieldSpec(
                name="state",
                label="State",
                kind="select",
                default="Green",
                options=TRAFFIC_LIGHT_STATES,
            ),
            FieldSpec(
                name="target",
                label="Target",
                kind="select",
                default="all",
                options=(
                    SelectOption("all", "All traffic lights"),
                    SelectOption("ids", "Selected Lanelet2 IDs"),
                    SelectOption("route", "A route junction's path"),
                ),
            ),
            FieldSpec(
                name="lanelet2_traffic_light_ids",
                label="Lanelet2 regulatory element IDs",
                kind="int_list",
                default=[],
                required=False,
                # Each id: one of 0 or below names no signal (#2805).
                minimum=1,
                help="Required, and only used, when Target is 'Selected Lanelet2 IDs'.",
            ),
            FieldSpec(
                name="freeze",
                label="Freeze lights",
                kind="bool",
                default=True,
                required=False,
                help="Stop the TrafficManager from overriding the state.",
            ),
            FieldSpec(
                name="route_junction",
                label="Route junction",
                kind="int",
                default=0,
                required=False,
                minimum=0,
                help=(
                    "With Target 'A route junction's path': which junction of the "
                    "route, from 0."
                ),
            ),
            FieldSpec(
                name="route_approach",
                label="Approach",
                kind="select",
                default="same",
                required=False,
                options=(
                    SelectOption("same", "The ego's own"),
                    SelectOption("left", "From the left"),
                    SelectOption("right", "From the right"),
                    SelectOption("opposite", "Opposite"),
                    SelectOption("kerb", "From the kerb side"),
                    SelectOption("offside", "From the offside"),
                ),
                help=(
                    "Where the path enters the junction, seen from the ego; "
                    "kerb and offside name the left and the right by the "
                    "map's traffic."
                ),
            ),
            FieldSpec(
                name="route_turn",
                label="Turn",
                kind="select",
                default="any",
                required=False,
                options=(
                    SelectOption("any", "Any"),
                    SelectOption("left", "Left"),
                    SelectOption("right", "Right"),
                    SelectOption("straight", "Straight"),
                    SelectOption("kerb", "Towards the kerb"),
                    SelectOption("offside", "Across opposite traffic"),
                    SelectOption("u_turn", "U-turn"),
                ),
                help="Which way the path turns.",
            ),
            FieldSpec(
                name="green_arrows",
                label="Green arrows",
                kind="select",
                default="none",
                required=False,
                options=(
                    SelectOption("none", "None"),
                    SelectOption("left", "Left"),
                    SelectOption("right", "Right"),
                    SelectOption("straight", "Straight"),
                    SelectOption("left+straight", "Left and straight"),
                    SelectOption("right+straight", "Right and straight"),
                    SelectOption("left+right", "Left and right"),
                    SelectOption("left+right+straight", "All three"),
                ),
                help=(
                    "The arrow lamps lit green beside the state: a red with a "
                    "green arrow lets that turn go. They go out when the light "
                    "shows another state."
                ),
            ),
        ),
        description=(
            "Set traffic lights by Lanelet2 regulatory element ID, or those of "
            "a path through a junction of the scenario's route."
        ),
    )
)


# ---------------------------------------------------------------------------
# Built-in conditions -- compositions
# ---------------------------------------------------------------------------

register_action_spec(
    ActionSpec(
        type_id="traffic_signal_controller",
        title="Set Junction Phase",
        category="Environment",
        builder="build_traffic_signal_controller_action",
        target="..actions:TrafficSignalControllerAction",
        scope="environment",
        visual_kind="instant",
        default_phase="init",
        # Named `signal_phase` in the document, `phase` on the class.  The
        # action inspector posts its own `phase` field -- the tick phase every
        # action has -- into the same flat form namespace, so a card param
        # called `phase` is a second input of that name: the tick phase would
        # land in the params and the signal phase would be offered to
        # `as_action_phase`, which rejects it silently.  The constructor has no
        # such clash, so only the document-side name moves.
        argmap=(("signal_phase", "phase"),),
        fields=(
            FieldSpec(
                name="controller",
                label="Controller",
                kind="signal_controller",
                default="",
                help=(
                    "A controller this scenario declares under "
                    "map.traffic_signal_controllers.  Its phases, and how long "
                    "each holds, are declared there too -- the timing is this "
                    "scenario's, while map.signal_groups says which signals "
                    "move together."
                ),
            ),
            FieldSpec(
                name="signal_phase",
                label="Signal phase",
                kind="signal_phase",
                default="",
                help=(
                    "Which of that controller's phases to show.  The cycle "
                    "carries on from it, so this starts the junction at a "
                    "point rather than holding it there.  Not the tick phase "
                    "below, which is when this card runs."
                ),
            ),
        ),
        description=(
            "Jump a junction's controller to one of the phases this scenario "
            "declares.  The jump sets every signal that phase states at once, "
            "rather than one light at a time; a signal it leaves out keeps its "
            "colour, so a phase meant as a jump target is best written whole."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="all",
        title="ALL",
        category="Composition",
        builder="build_and_condition",
        target="..conditions:AndCondition",
        kind="composite",
        visual=ConditionVisual(metric="ALL"),
        min_children=2,
        max_children=None,
        description="Every child condition must hold (AndCondition).",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="any",
        title="ANY",
        category="Composition",
        builder="build_or_condition",
        target="..conditions:OrCondition",
        kind="composite",
        visual=ConditionVisual(metric="ANY"),
        min_children=2,
        max_children=None,
        description="At least one child condition must hold (OrCondition).",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="not",
        title="NOT",
        category="Composition",
        builder="build_not_condition",
        target="..conditions:NotCondition",
        kind="wrapper",
        visual=ConditionVisual(metric="NOT"),
        fields=(
            FieldSpec(
                name="holds_when_pending",
                label="Holds while the child does not",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "A logical NOT: hold on every tick the child has not "
                    "fired, rather than flip the verdict of a child that has. "
                    "Under ANY of lanelet positions, it says the entity is on "
                    "none of them -- off its lanes, or off the road."
                ),
            ),
        ),
        min_children=1,
        max_children=1,
        description="Invert the child condition (NotCondition).",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="sticky",
        title="Sticky",
        category="Composition",
        builder="build_sticky_condition",
        target="..conditions:StickyCondition",
        kind="wrapper",
        visual=ConditionVisual(metric="Sticky"),
        min_children=1,
        max_children=1,
        description="Latch the child once it has held (StickyCondition).",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="persistent",
        title="Persistent",
        category="Composition",
        builder="build_persistent_condition",
        target="..conditions:PersistentCondition",
        kind="wrapper",
        visual=ConditionVisual(metric="Held for", value="duration", unit="s"),
        fields=(
            FieldSpec(
                name="duration",
                label="Duration",
                kind="number",
                exclusive_minimum=0.0,
                default=1.0,
                unit="s",
            ),
        ),
        min_children=1,
        max_children=1,
        description="The child must hold continuously (PersistentCondition).",
    )
)


# ---------------------------------------------------------------------------
# Built-in conditions -- relational
# ---------------------------------------------------------------------------

register_condition_spec(
    ConditionSpec(
        type_id="entity_distance",
        title="Distance",
        category="Relative",
        builder="build_entity_distance_condition",
        target="..conditions:EntityDistanceCondition",
        argmap=(("distance", "value"), ("measure", "coordinate_system")),
        visual=ConditionVisual(
            metric="Distance",
            subject="source",
            target="target",
            rule="rule",
            value="distance",
            unit="m",
            # Both of these change what the threshold means, so a card that
            # left them out drew a longitudinal edge-to-edge gap and a
            # Euclidean centre distance identically.
            details=("measure", "distance_type", "edge_to_edge", "in_its_lane"),
        ),
        fields=(
            _entity_field("source", "Subject"),
            _entity_field("target", "Target"),
            _rule_field(),
            FieldSpec(
                name="distance", label="Distance", kind="number", default=20.0, unit="m"
            ),
            _coordinate_system_field(route=True),
            FieldSpec(
                name="distance_type",
                label="Component",
                kind="select",
                default="EUCLIDEAN",
                options=(
                    SelectOption("EUCLIDEAN", "Straight line"),
                    SelectOption("LONGITUDINAL", "Along the subject"),
                    SelectOption("LATERAL", "Across the subject"),
                ),
                required=False,
                help=(
                    "Which part of the straight-line separation is meant.  A "
                    "car in the next lane is 20 m away in a straight line and "
                    "2 m away longitudinally, and following-distance and "
                    "cut-in scenarios mean the second.  Along the road, "
                    "Straight line and Along the subject both read the "
                    "distance along the road, and Across the subject how far "
                    "the target is across the subject's lane: beside it, "
                    "within half a lane, is 1.75 m or less."
                ),
            ),
            _edge_to_edge_field(along_road=True),
            FieldSpec(
                name="signed",
                label="Ahead (+) or behind (-)",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Which side of the subject the target is on.  Along the "
                    "road: how far the target is ahead of the subject, the way "
                    "the subject faces, negative behind it -- so -30 with at "
                    "most reads at least 30 m behind; across the subject's "
                    "lane, to the lane's left positive.  Along or across the "
                    "subject, or along or across the route: ahead (or to its "
                    "left) positive, behind (or to its right) negative; with "
                    "the extents counted, a target wholly ahead of the "
                    "subject's front is above 0."
                ),
            ),
            FieldSpec(
                name="in_its_lane",
                label="Only in the subject's lane",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "In the lane frame only: measure only while the target is "
                    "in the subject's lane, ahead or behind it (a lane the one "
                    "behind reaches without changing lanes; across the lane, "
                    "the subject's lane straight on), and hold nothing while "
                    "it is in a lane beside -- as scenario_simulator_v2 "
                    "measures along or across the lane by its default "
                    "routing.  Off: along the road whichever lane each is in, "
                    "across it in the subject's lane or a lane beside."
                ),
            ),
            _tolerance_field("m", "0.5 m"),
        ),
        description=(
            "Distance from the subject to the target.  Say which frame and "
            "component are meant and whether the vehicles' extents count; "
            "the defaults are a straight line between centres."
        ),
    )
)


register_condition_spec(
    ConditionSpec(
        type_id="relative_clearance",
        title="Clear ahead and behind",
        category="Relative",
        builder="build_relative_clearance_condition",
        target="..conditions:RelativeClearanceCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Clear of",
            subject="entity",
            target="targets",
            details=("forward", "backward", "free_space"),
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="targets",
                label="Entities",
                kind="entity_list",
                default=[],
                help="The entities that must keep clear.  One not in the scene is clear.",
            ),
            FieldSpec(
                name="forward",
                label="Ahead",
                kind="number",
                minimum=0.0,
                default=None,
                unit="m",
                required=False,
                help="How far ahead of the subject must be clear; empty: all the way.",
            ),
            FieldSpec(
                name="backward",
                label="Behind",
                kind="number",
                minimum=0.0,
                default=None,
                unit="m",
                required=False,
                help="How far behind the subject must be clear; empty: all the way.",
            ),
            FieldSpec(
                name="free_space",
                label="Between the boxes",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Measure between the vehicles' boxes along the road, not "
                    "between their centres."
                ),
            ),
        ),
        description=(
            "Holds while none of the entities is within the distance ahead of "
            "the subject or behind it, along the road, in any of its lanes. "
            "A target no road joins to the subject's is clear."
        ),
    )
)


def _entity_filter_fields() -> tuple[FieldSpec, ...]:
    """The fields of an :class:`~..conditions.EntityFilter`: which road users
    a condition looks at, by name, kind, place and relative to a reference."""

    def bound(name: str, label: str, help_text: str) -> FieldSpec:
        # A distance is not negative (EntityFilter.validate); an offset
        # ahead or to the left is signed.
        return FieldSpec(
            name=name,
            label=label,
            kind="number",
            default=None,
            unit="m",
            required=False,
            help=help_text,
            minimum=0.0 if name.endswith("_distance_m") else None,
        )

    return (
        FieldSpec(
            name="names",
            label="Names",
            kind="text",
            default="",
            required=False,
            help=(
                "Role-name patterns, apart by commas: * any run of characters, "
                "? any one -- npc*, background* (the TrafficManager's "
                "background vehicles), sumo:* (SUMO's). Empty: every name."
            ),
        ),
        FieldSpec(
            name="kind",
            label="Kind",
            kind="select",
            default="ANY",
            options=(
                SelectOption("ANY", "Vehicles and pedestrians"),
                SelectOption("VEHICLE", "Vehicles"),
                SelectOption("PEDESTRIAN", "Pedestrians"),
            ),
            required=False,
        ),
        _entity_field("reference", "Relative to", required=False),
        bound(
            "min_distance_m", "Distance from", "Between the centres; empty: no bound."
        ),
        bound("max_distance_m", "Distance to", "Between the centres; empty: no bound."),
        bound(
            "min_ahead_m",
            "Ahead from",
            "Along the reference's heading, negative behind it; empty: no bound.",
        ),
        bound(
            "max_ahead_m",
            "Ahead to",
            "Along the reference's heading, negative behind it; empty: no bound.",
        ),
        bound(
            "min_left_m",
            "Left from",
            "To the reference's left, negative to its right; empty: no bound.",
        ),
        bound(
            "max_left_m",
            "Left to",
            "To the reference's left, negative to its right; empty: no bound.",
        ),
        FieldSpec(
            name="lanelet_ids",
            label="On lanelets",
            kind="lanelet_list",
            default=[],
            required=False,
            help="One of which it must be on. Empty: anywhere.",
        ),
        FieldSpec(
            name="include_reference",
            label="Count the reference too",
            kind="bool",
            default=False,
            required=False,
        ),
    )


#: The filter built from :func:`_entity_filter_fields` for a condition's
#: ``entities`` keyword.
_ENTITY_FILTER = BuiltArgument(
    kwarg="entities",
    target="..conditions:entity_filter_from_fields",
    parts=(
        BuiltPart(
            args=(
                ("names", "names"),
                ("kind", "kind"),
                ("reference", "reference"),
                ("min_distance_m", "min_distance_m"),
                ("max_distance_m", "max_distance_m"),
                ("min_ahead_m", "min_ahead_m"),
                ("max_ahead_m", "max_ahead_m"),
                ("min_left_m", "min_left_m"),
                ("max_left_m", "max_left_m"),
                ("lanelet_ids", "lanelet_ids"),
                ("include_reference", "include_reference"),
            )
        ),
    ),
)

register_condition_spec(
    ConditionSpec(
        type_id="entity_count",
        title="Road users matching",
        category="Relative",
        builder="build_entity_count_condition",
        target="..conditions:EntityCountCondition",
        builds=(_ENTITY_FILTER,),
        visual=ConditionVisual(
            metric="Road users",
            subject="reference",
            rule="rule",
            value="count",
            details=("names", "kind", "max_distance_m"),
        ),
        fields=(
            *_entity_filter_fields(),
            _rule_field("greater_than_or_equal"),
            FieldSpec(name="count", label="Count", kind="int", default=1, minimum=0),
        ),
        description=(
            "How many road users pass a filter: by name pattern, kind, place, "
            "and distance and offset from a reference entity (the ego when "
            "none is named).  At least one, by default."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="adversity_active",
        title="Adversity under way",
        category="Relative",
        builder="build_adversity_active_condition",
        target="..conditions.adversity_active:AdversityActiveCondition",
        builds=(
            _ENTITY_FILTER,
            BuiltArgument(
                kwarg="kinds",
                target="..conditions.adversity_active:adversity_kinds_from_field",
                parts=(BuiltPart(args=(("kind", "adversity"),)),),
            ),
        ),
        visual=ConditionVisual(
            metric="Adversity",
            subject="reference",
            value="adversity",
            details=("names", "max_distance_m", "include_responses"),
        ),
        fields=(
            FieldSpec(
                name="adversity",
                label="Adversity",
                kind="select",
                default="ANY",
                options=(
                    SelectOption("ANY", "Any"),
                    SelectOption("BRAKE_CHECK", "Brake check"),
                    SelectOption("IGNORE_LEADER", "Ignore leader"),
                    SelectOption("CUT_IN", "Cut-in"),
                    SelectOption("TRAFFIC_RULE", "Traffic rule (runs a light)"),
                    SelectOption("JAYWALKING", "Jaywalking"),
                    SelectOption("LANE_CHANGE_ABORT", "Lane-change abort"),
                    SelectOption("HEAD_ON", "Head-on"),
                    SelectOption("RUNNING_RED_LIGHT", "Pedestrian runs a red light"),
                    SelectOption("STOP_CROSSING", "Pedestrian stops crossing"),
                    SelectOption("MERGE", "Merge"),
                ),
                required=False,
                help=(
                    "The adversity that counts: carried out by its own "
                    "adversarial action, or sampled by NADE."
                ),
            ),
            *_entity_filter_fields(),
            FieldSpec(
                name="include_responses",
                label="Count victims' responses",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "A victim's response to another's adversity (NADE's avoid "
                    "or accept) counts too, as the adversity it responds to."
                ),
            ),
        ),
        description=(
            "Holds while a road user the filter takes is carrying out an "
            "adversity -- a named NPC's adversarial action, or a background "
            "vehicle NADE sampled -- until it is handed back to traffic."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="distance",
        title="Distance to a place",
        category="Relative",
        builder="build_distance_condition",
        target="..conditions:EntityPositionDistanceCondition",
        argmap=(("entity", "entity_name"), ("distance", "value")),
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..trajectory.authoring:authored_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("t", "t"),
                            ("route_vertex", "route_pose"),
                        )
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Distance",
            subject="entity",
            target="lanelet_id",
            target_prefix="Lanelet",
            rule="rule",
            value="distance",
            unit="m",
            details=("s", "t", "edge_to_edge"),
        ),
        fields=(
            _entity_field("entity", "Subject"),
            *_place_fields(
                "lanelet and s",
                (
                    "The lanelet holding the place to measure to (with no route "
                    "pose).  Unlike "
                    "Position (Lanelet2), which asks whether the entity is on "
                    "a lane, this measures to a point: say where along the "
                    "lanelet with s, and how far off its centreline with t."
                ),
            ),
            _rule_field(),
            FieldSpec(
                name="distance",
                label="Distance",
                kind="number",
                default=20.0,
                unit="m",
            ),
            FieldSpec(
                name="distance_type",
                label="Component",
                kind="select",
                default="EUCLIDEAN",
                options=(
                    SelectOption("EUCLIDEAN", "Straight line"),
                    SelectOption("LONGITUDINAL", "Along the place's lane"),
                    SelectOption("LATERAL", "Across the place's lane"),
                ),
                required=False,
                help=(
                    "Which part of the separation is meant.  Across the "
                    "place's lane is how far the subject is from that lane's "
                    "centreline at the place (from the line t off it, with a "
                    "t): whether it has left a lane, "
                    "measured to a route pose on it, whatever how far ahead "
                    "or behind the pose falls where the lane and the route "
                    "do not run alike."
                ),
            ),
            FieldSpec(
                name="signed",
                label="Ahead (+) or past (-)",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Along the place's lane only: how far the place is ahead "
                    "of the subject, negative once the subject is past it -- "
                    "so more than 0 reads not yet there."
                ),
            ),
            FieldSpec(
                name="edge_to_edge",
                label="From its bounding box",
                kind="bool",
                default=False,
                required=False,
                help=(
                    "Measure from the subject's bounding box rather than its "
                    "centre: 0 with the place inside it; along or across the "
                    "lane, beyond the box's reach that way.  OpenSCENARIO's "
                    "freespace."
                ),
            ),
            _tolerance_field("m", "0.5 m"),
        ),
        description=(
            "Distance from an entity to a place on the map -- a stop line, a "
            "conflict point.  Use Distance for the gap between two vehicles."
        ),
    )
)


def _sight_state_field() -> FieldSpec:
    return FieldSpec(
        name="state",
        label="Is",
        kind="select",
        default="HIDDEN",
        options=(
            SelectOption("HIDDEN", "Hidden (in a blind spot)"),
            SelectOption("VISIBLE", "Visible"),
        ),
        help=(
            "Hidden: every line of sight to it is cut by another road user's "
            "or prop's bounding box, or by the static background.  Visible: "
            "some of it is seen."
        ),
    )


def _sight_eye_fields() -> tuple[FieldSpec, ...]:
    """Where a sight card's observer looks from, and what else hides."""
    return (
        FieldSpec(
            name="eye_height",
            label="Eye height",
            kind="number",
            minimum=0.0,
            default=1.2,
            required=False,
            unit="m",
            help="Above the bottom of the observer's bounding box, at its middle.",
        ),
        FieldSpec(
            name="layer",
            label="Hidden by",
            kind="select",
            default="ALL",
            options=(
                SelectOption("ALL", "Road users, props and static background"),
                SelectOption("DYNAMIC", "Road users and props only"),
                SelectOption("STATIC", "Static background only"),
            ),
            required=False,
            help=(
                "Which layer hides.  Road users and props: their bounding "
                "boxes, moving or not.  Static background: the buildings, walls "
                "and hedges of the point cloud map of a content pack's Autoware "
                "map; alone, it is refused at run time on a map without one."
            ),
        ),
    )


register_condition_spec(
    ConditionSpec(
        type_id="entity_sight",
        title="Entity in sight",
        category="Relative",
        builder="build_entity_sight_condition",
        target="..conditions:EntitySightCondition",
        visual=ConditionVisual(
            metric="Sight",
            subject="observer",
            target="target",
            details=("state", "layer", "eye_height"),
        ),
        fields=(
            _entity_field("observer", "Observer"),
            _entity_field("target", "Target"),
            _sight_state_field(),
            *_sight_eye_fields(),
        ),
        description=(
            "Whether one entity sees another, or has it in a blind spot: "
            "behind the bounding box of another road user or prop, moving or "
            "not, or behind the map's static background."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="place_sight",
        title="Place in sight",
        category="Relative",
        builder="build_place_sight_condition",
        target="..conditions:PlaceSightCondition",
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..trajectory.authoring:authored_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("t", "t"),
                            ("route_vertex", "route_pose"),
                        )
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Sight",
            subject="observer",
            target="lanelet_id",
            target_prefix="Lanelet",
            details=("s", "state", "layer", "eye_height"),
        ),
        fields=(
            _entity_field("observer", "Observer"),
            *_place_fields(
                "lanelet, s and t",
                "The lanelet holding the place (with no route pose).",
            ),
            _sight_state_field(),
            FieldSpec(
                name="length",
                label="Length",
                kind="number",
                exclusive_minimum=0.0,
                default=0.6,
                required=False,
                unit="m",
                help="Of what is to stand there, along its heading: a walker's.",
            ),
            FieldSpec(
                name="width",
                label="Width",
                kind="number",
                exclusive_minimum=0.0,
                default=0.6,
                required=False,
                unit="m",
            ),
            FieldSpec(
                name="height",
                label="Height",
                kind="number",
                exclusive_minimum=0.0,
                default=1.7,
                required=False,
                unit="m",
            ),
            *_sight_eye_fields(),
        ),
        description=(
            "Whether an entity would see something standing at a place, or has "
            "the place in a blind spot -- where an entity is to appear, so it "
            "is brought in unseen, behind a truck passing by, say."
        ),
    )
)

#: The grounds of a Distance to an area card, as :class:`~..conditions.AreaGround`
#: names them: lanelets by subtype first, then the polygon layer's types, then
#: the linestring layer.
_AREA_GROUNDS = (
    SelectOption("CROSSWALK", "Crosswalks"),
    SelectOption("WALKWAY", "Walkways"),
    SelectOption("ROAD_SHOULDER", "Road shoulders"),
    SelectOption("ROAD", "Roads"),
    SelectOption("JUNCTION", "Lanes through a junction"),
    SelectOption("LANELET", "Any lanelet (pick or filter)"),
    SelectOption("INTERSECTION_AREA", "Intersection areas (polygon)"),
    SelectOption("DETECTION_AREA", "Detection areas (polygon)"),
    SelectOption("NO_STOPPING_AREA", "No-stopping areas (polygon)"),
    SelectOption("NO_PARKING_AREA", "No-parking areas (polygon)"),
    SelectOption("PARKING_LOT", "Parking lots (polygon)"),
    SelectOption("POLYGON", "Any polygon (filter)"),
    SelectOption("LINESTRING", "Linestrings (filter by type=road_border, ...)"),
    SelectOption("SURFACE_RAISED", "Raised road surface (OpenCRG)"),
    SelectOption("SURFACE_GROOVED", "Grooved road surface (OpenCRG)"),
    SelectOption("SURFACE_RELIEF", "Raised or grooved road surface (OpenCRG)"),
)

register_condition_spec(
    ConditionSpec(
        type_id="area_distance",
        title="Distance to an area",
        category="Relative",
        builder="build_area_distance_condition",
        target="..conditions:EntityAreaDistanceCondition",
        argmap=(("entity", "entity_name"), ("distance", "value")),
        builds=(
            BuiltArgument(
                kwarg="area",
                target="..conditions:map_area_from_fields",
                parts=(
                    BuiltPart(
                        args=(
                            ("ground", "ground"),
                            ("lanelet_ids", "lanelet_ids"),
                            ("attributes", "attributes"),
                            ("relief_m", "relief_m"),
                        )
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Distance to area",
            subject="entity",
            target="ground",
            target_prefix="Area",
            rule="rule",
            value="distance",
            unit="m",
            details=("lanelet_ids", "attributes", "relief_m", "side"),
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="ground",
                label="Ground",
                kind="select",
                default="CROSSWALK",
                options=_AREA_GROUNDS,
                help=(
                    "What the area is: lanelets by their subtype, the lanes "
                    "through a junction (tagged turn_direction, but no turn "
                    "pocket before it tagged for the blinker), polygons "
                    "of the map's polygon layer by their type, linestrings "
                    "(open lines: road borders, curbstones -- narrow them by "
                    "type in Attributes), or the parts of "
                    "the roads' surface raised or grooved past a threshold, "
                    "from the OpenDRIVE map's OpenCRG grids."
                ),
            ),
            FieldSpec(
                name="lanelet_ids",
                label="Only these lanelets",
                kind="lanelet_list",
                default=[],
                required=False,
                help=(
                    "Narrows lanelet ground to the lanelets picked, each of "
                    "which must be of the ground.  Empty: every one on the "
                    "map.  Not for polygons or linestrings."
                ),
            ),
            FieldSpec(
                name="attributes",
                label="Attributes",
                kind="text",
                default="",
                required=False,
                help=(
                    "key=value tags every element must have, apart by commas "
                    "-- turn_direction=left, location=urban; a bare key asks "
                    "only that it is there.  Empty: no further filter.  Not "
                    "for the road surface."
                ),
            ),
            FieldSpec(
                name="relief_m",
                label="Surface counts from",
                kind="number",
                default=None,
                unit="m",
                required=False,
                exclusive_minimum=0.0,
                help=(
                    "For the road surface: how far above (raised) or below "
                    "(grooved) its design the surface has to stand to count.  "
                    "Empty: 0.01 m."
                ),
            ),
            _rule_field(),
            FieldSpec(
                name="distance",
                label="Distance",
                kind="number",
                default=0.5,
                unit="m",
                minimum=0.0,
                help=(
                    "From the subject's body (its bounding box) to the nearest "
                    "outline of the area: 0 once it is over it.  To a "
                    "linestring, 0 only once the body touches or crosses it."
                ),
            ),
            _tolerance_field("m", "0.05 m"),
            FieldSpec(
                name="levels",
                label="Other road levels",
                kind="select",
                default="measure",
                required=False,
                options=(
                    SelectOption("measure", "Measured through the height"),
                    SelectOption("ignore", "Left out"),
                    SelectOption("plan", "As near as in plan"),
                ),
                help=(
                    "Where roads are stacked, how an area on the road above "
                    "or below the subject counts: as far as the plan distance "
                    "and the height between them make it (a crosswalk 6 m "
                    "below a bridge is about 6 m away), not at all, or as "
                    "near as a plan of the map draws it.  Within a metre of "
                    "height, or within a road's grade, is the same level, so "
                    "on a map without stacked roads all three agree."
                ),
            ),
            FieldSpec(
                name="side",
                label="Side",
                kind="select",
                default=None,
                required=False,
                options=(
                    SelectOption("left", "Left of the subject"),
                    SelectOption("right", "Right of the subject"),
                ),
                help=(
                    "From one long side of the subject's body, as it heads, "
                    "to the part of the area on that side: a segment touching "
                    "a side is 0 from it, one touching neither counts for the "
                    "nearer side only.  Meant for "
                    "linestrings -- the road border left or right of the ego, "
                    "as Autoware's left/right_uncrossable_boundary_distance "
                    "reads it.  Empty: all of the area."
                ),
            ),
        ),
        description=(
            "How near an entity's body comes to an area of the map chosen by "
            "its ground -- a crosswalk, the lanes through a junction, an "
            "intersection area -- measured to the nearest outline, and the "
            "closest it came, which the run's result keeps whether or not "
            "the card fires."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="ttc",
        title="TTC",
        category="Relative",
        builder="build_ttc_condition",
        target="..conditions:TimeToCollisionCondition",
        argmap=(("seconds", "value"), ("measure", "coordinate_system")),
        visual=ConditionVisual(
            metric="TTC",
            subject="source",
            target="target",
            rule="rule",
            value="seconds",
            unit="s",
        ),
        fields=(
            _entity_field("source", "Subject"),
            _entity_field("target", "Target"),
            _rule_field(),
            FieldSpec(
                name="seconds", label="TTC", kind="number", default=4.0, unit="s"
            ),
            _coordinate_system_field(),
            _edge_to_edge_field(along_road=True),
            _tolerance_field("s", "0.1 s"),
        ),
        description=(
            "Time to collision from the subject to the target.  Measured "
            "along the road, both the gap and the speed closing it are "
            "resolved onto the road, so a vehicle's cornering is not counted "
            "as approach."
        ),
    )
)


# A separate condition rather than a target that may be either, for the reason
# the two position conditions are separate: a field accepting an entity name or
# a lanelet id is how a bare id comes to mean two things.
register_condition_spec(
    ConditionSpec(
        type_id="ttc_to_position",
        title="TTC to a place",
        category="Relative",
        builder="build_ttc_to_position_condition",
        target="..conditions:TimeToCollisionCondition",
        argmap=(("entity", "source"), ("seconds", "value")),
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..coordinate:Lanelet2Pose",
                parts=(BuiltPart(args=(("lanelet_id", "lanelet_id"), ("s", "s"))),),
            ),
        ),
        visual=ConditionVisual(
            metric="TTC",
            subject="entity",
            target="lanelet_id",
            target_prefix="Lanelet",
            rule="rule",
            value="seconds",
            unit="s",
            details=("s",),
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help="The lanelet holding the place the subject is closing on.",
            ),
            FieldSpec(
                name="s",
                label="s",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help="Along the lanelet from its start.",
            ),
            _rule_field(),
            FieldSpec(
                name="seconds", label="TTC", kind="number", default=4.0, unit="s"
            ),
            _edge_to_edge_field(),
            _tolerance_field("s", "0.1 s"),
        ),
        description=(
            "Time until the subject reaches a place on the map -- a stop "
            "line, a conflict point.  A place does not move, so this is the "
            "subject's own speed along the line of sight."
        ),
    )
)


# ---------------------------------------------------------------------------
# Built-in conditions -- single entity
# ---------------------------------------------------------------------------

register_condition_spec(
    ConditionSpec(
        type_id="time_headway",
        title="Time headway",
        category="Relative",
        builder="build_time_headway_condition",
        target="..conditions:TimeHeadwayCondition",
        argmap=(
            ("entity", "source"),
            ("seconds", "value"),
            ("measure", "coordinate_system"),
        ),
        visual=ConditionVisual(
            metric="Headway",
            subject="entity",
            target="target",
            rule="rule",
            value="seconds",
            unit="s",
        ),
        fields=(
            _entity_field("entity", "Follower"),
            _entity_field("target", "Vehicle ahead"),
            _rule_field(),
            FieldSpec(
                name="seconds", label="Headway", kind="number", default=2.0, unit="s"
            ),
            _coordinate_system_field(),
            _tolerance_field("s", "0.1 s"),
        ),
        description=(
            "How long the follower would take to reach where the vehicle "
            "ahead is now, at its own current speed.  Unlike TTC this is "
            "defined even when the gap is steady, which is what makes it the "
            "following-distance measure; it is undefined, and never fires, "
            "while the follower is stopped.  Measured in a straight line by "
            "default, which on a curve under-reads and past a half turn "
            "stops firing entirely; measure along the road to avoid that."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="speed",
        title="Speed",
        category="Entity",
        builder="build_speed_condition",
        target="..conditions:SpeedCondition",
        # Longitudinal and lateral are measured along the subject's own
        # heading, as on the Acceleration card: in the constructor's default
        # WORLD frame "longitudinal" is world +x, so a "longitudinal speed
        # above 5" rule fired only while driving east (#1089).
        argmap=(
            ("entity", "entity_name"),
            ("entity", "reference_entity_name"),
        ),
        constants=(("coordinate_system", "..conditions:SpeedCoordinateSystem.ENTITY"),),
        visual=ConditionVisual(
            metric="Speed",
            subject="entity",
            rule="rule",
            value="value",
            unit="m/s",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            _rule_field("greater_than"),
            FieldSpec(
                name="value", label="Speed", kind="number", default=10.0, unit="m/s"
            ),
            FieldSpec(
                name="direction",
                label="Component",
                kind="select",
                default="MAGNITUDE",
                options=(
                    SelectOption("MAGNITUDE", "Magnitude"),
                    SelectOption("LONGITUDINAL", "Longitudinal"),
                    SelectOption("LATERAL", "Lateral"),
                ),
                required=False,
                help=(
                    "Longitudinal and lateral are signed in the entity's own "
                    "frame: longitudinal is negative while reversing, lateral "
                    "positive to its left.  Magnitude is never negative, so a "
                    '"less than 0" rule on it can never fire.'
                ),
            ),
            _tolerance_field("m/s", "0.1 m/s"),
        ),
        description="Speed of a single entity.",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="ecu_value",
        title="ECU value",
        category="Entity",
        builder="build_ecu_value_condition",
        target="..conditions:EcuValueCondition",
        visual=ConditionVisual(
            metric="ECU value",
            target="message",
            target_prefix="ECU",
            rule="rule",
            value="value",
            details=("field",),
        ),
        fields=(
            FieldSpec(
                name="message",
                label="ECU / message",
                kind="text",
                default="",
                help=(
                    "The virtual ECU read, or, with a device, the message the "
                    "ECU under test sends, by the name its codec gives it."
                ),
            ),
            FieldSpec(
                name="field",
                label="Variable",
                kind="text",
                default="state",
                help=(
                    "A variable of the virtual ECU (state is its active state), "
                    "or a field of the message."
                ),
            ),
            _rule_field("equal_to"),
            FieldSpec(
                name="value",
                label="Value",
                kind="text",
                default="",
                help='A number, true, false, or text (a state), which only "=" compares.',
            ),
            _ecu_device_field(),
            FieldSpec(
                name="tolerance",
                label="Tolerance (=)",
                kind="number",
                default=EQUAL_TO_DEFAULT_TOLERANCE,
                required=False,
                help='Only read by the "=" predicate, comparing numbers.',
            ),
        ),
        description=(
            "Holds while a variable of a virtual ECU of the ego "
            "(ego.entity=hils), or a field an ECU under test sends, meets the "
            "rule.  Never holds on any other ego."
        ),
    )
)


register_condition_spec(
    ConditionSpec(
        type_id="relative_heading",
        title="Relative Heading",
        category="Entity",
        builder="build_relative_heading_condition",
        target="..conditions:RelativeHeadingCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Heading off lane",
            subject="entity",
            rule="rule",
            value="value",
            unit="rad",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            _rule_field("less_than"),
            FieldSpec(
                name="value", label="Angle", kind="number", default=0.1, unit="rad"
            ),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=None,
                required=False,
                help=(
                    "The lanelet whose direction the entity's heading is "
                    "compared with.  Blank: the lane the entity is on."
                ),
            ),
            FieldSpec(
                name="s",
                label="s",
                kind="number",
                default=0.0,
                unit="m",
                required=False,
                help="Where along the lanelet its direction is read.",
            ),
            _tolerance_field("rad", "0.01 rad"),
        ),
        description=(
            "How far the entity points away from a lane's direction, from 0 "
            "(along it) to pi (against it), either side alike: "
            "scenario_simulator_v2's RelativeHeadingCondition."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="route_progress",
        title="Route progress",
        category="Entity",
        builder="build_route_progress_condition",
        target="..conditions:RouteProgressCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Route progress",
            subject="entity",
            rule="rule",
            value="value",
            unit="m",
            details=("anchor",),
        ),
        fields=(
            _entity_field("entity", "Subject", required=False),
            _rule_field("greater_than_or_equal"),
            FieldSpec(
                name="value",
                label="Distance",
                kind="number",
                default=0.0,
                unit="m",
                help=(
                    "Past the anchor along the route; negative is before it. "
                    "Progress is clamped to the route, so keep the target "
                    "between its start and its end."
                ),
            ),
            FieldSpec(
                name="anchor",
                label="From",
                kind="text",
                default="start",
                required=False,
                help=(
                    "start, end, segment:K:start, segment:K:end, "
                    "junction:K:entry, junction:K:exit, junction:K:centre or "
                    "cross:K:<approach>[:<turn>[:<path>]] -- where that path "
                    "through junction K crosses the route (K from 0; a path "
                    "only after a turn: left, right, straight, kerb, offside "
                    "or u_turn)."
                ),
            ),
            _tolerance_field("m", "0.5 m"),
        ),
        description=(
            "How far an entity (the ego when none is named) has come along the "
            "scenario's route, measured on the route whichever lane it is in. "
            "Needs the scenario's route search.  Usable as a trigger and as a "
            "waypoint condition."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="route_arrival_time",
        title="Route arrival time",
        category="Entity",
        builder="build_route_arrival_time_condition",
        target="..conditions:RouteArrivalTimeCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Time to route point",
            subject="entity",
            rule="rule",
            value="seconds",
            unit="s",
            details=("anchor", "value"),
        ),
        fields=(
            _entity_field("entity", "Subject", required=False),
            _rule_field("less_than_or_equal"),
            FieldSpec(
                name="seconds",
                label="Time",
                kind="number",
                default=5.0,
                unit="s",
                minimum=0.0,
                help=(
                    "The distance still to go to the point over the entity's "
                    "present speed: 0 at or past it, infinite while it stands "
                    "short of it (so a 'less than' rule waits for it to move); "
                    "with an acceleration, its earliest arrival speeding up."
                ),
            ),
            FieldSpec(
                name="anchor",
                label="From",
                kind="text",
                default=None,
                required=False,
                help=(
                    "The route point counted from, as Route progress names it: "
                    "start (when none is given), end, segment:K:start, "
                    "segment:K:end, junction:K:entry, junction:K:exit, "
                    "junction:K:centre or cross:K:<approach>[:<turn>[:<path>]]. "
                    "None with a partner: the partner's place gives the point."
                ),
            ),
            FieldSpec(
                name="value",
                label="Distance",
                kind="number",
                default=0.0,
                unit="m",
                required=False,
                help="The point this far past the anchor; negative is before it.",
            ),
            _tolerance_field("s", "0.1 s"),
            _entity_field("partner", "Crossing road user", required=False),
            FieldSpec(
                name="partner_speed_ms",
                label="Its speed",
                kind="number",
                default=None,
                unit="m/s",
                required=False,
                exclusive_minimum=0.0,
                help=(
                    "With a partner: its speed to the route.  The point is "
                    "where the partner is abreast of on the route, and the "
                    "time compared is the entity's time to it less the "
                    "partner's distance from the route over this speed."
                ),
            ),
            FieldSpec(
                name="acceleration_mps2",
                label="Speeding up at",
                kind="number",
                default=None,
                unit="m/s²",
                required=False,
                exclusive_minimum=0.0,
                help=(
                    "With a top speed: the time is the entity's earliest "
                    "arrival were it to speed up from its present speed at "
                    "this acceleration to the top speed (one already faster "
                    "keeps its speed; one standing gets its time from rest, "
                    "so a waiting entity no longer keeps the event waiting).  "
                    "Blank: its present speed."
                ),
            ),
            FieldSpec(
                name="max_speed_ms",
                label="Up to",
                kind="number",
                default=None,
                unit="m/s",
                required=False,
                exclusive_minimum=0.0,
                help=(
                    "The top speed the entity speeds up to; given exactly "
                    "when the acceleration is."
                ),
            ),
        ),
        description=(
            "How soon an entity (the ego when none is named) reaches a point of "
            "the scenario's route at its present speed: the distance still to "
            "go along the route over its speed (or, with an acceleration and a "
            "top speed, its earliest arrival speeding up).  Times an event by when the "
            "entity will get somewhere rather than by where it is.  Needs the "
            "scenario's route search."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="acceleration",
        title="Acceleration",
        category="Entity",
        builder="build_acceleration_condition",
        target="..conditions:AccelerationCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Acceleration",
            subject="entity",
            rule="rule",
            value="value",
            unit="m/s²",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            _rule_field(),
            FieldSpec(
                name="value",
                label="Acceleration",
                kind="number",
                default=-3.0,
                unit="m/s²",
            ),
            FieldSpec(
                name="direction",
                label="Component",
                kind="select",
                default="LONGITUDINAL",
                options=(
                    SelectOption("MAGNITUDE", "Magnitude"),
                    SelectOption("LONGITUDINAL", "Longitudinal"),
                    SelectOption("LATERAL", "Lateral"),
                ),
                required=False,
                help=(
                    "Longitudinal is signed in the entity's own frame: "
                    "negative is braking, which is what a harsh-braking "
                    "threshold is about.  Magnitude is never negative, so a "
                    '"less than -3" rule on it can never fire.'
                ),
            ),
            _tolerance_field("m/s²", "0.2 m/s²"),
        ),
        description=(
            "Acceleration of a single entity.  Read from CARLA directly, not "
            "differentiated from speed -- except a walker's, which CARLA "
            "reads as 0: it is the change of its measured velocity."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="relative_speed",
        title="Relative speed",
        category="Relative",
        builder="build_relative_speed_condition",
        target="..conditions:RelativeSpeedCondition",
        argmap=(
            ("entity", "entity_name"),
            ("reference", "reference_entity_name"),
        ),
        visual=ConditionVisual(
            metric="Relative speed",
            subject="entity",
            target="reference",
            rule="rule",
            value="value",
            unit="m/s",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            _entity_field("reference", "Relative to"),
            _rule_field(),
            FieldSpec(
                name="value",
                label="Relative speed",
                kind="number",
                default=-5.0,
                unit="m/s",
            ),
            FieldSpec(
                name="direction",
                label="Component",
                kind="select",
                default="LONGITUDINAL",
                options=(
                    SelectOption("MAGNITUDE", "Magnitude"),
                    SelectOption("LONGITUDINAL", "Longitudinal"),
                    SelectOption("LATERAL", "Lateral"),
                ),
                required=False,
                help=(
                    "All three are signed, and negative means the subject is "
                    "the slower of the two.  Magnitude is the difference of "
                    "the two speeds; longitudinal and lateral are components "
                    "of the velocity difference in the reference entity's "
                    "frame."
                ),
            ),
            _tolerance_field("m/s", "0.1 m/s"),
        ),
        description=(
            "Speed of one entity relative to another: the subject's velocity "
            "minus the reference's."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="standstill",
        title="Standstill",
        category="Entity",
        builder="build_standstill_condition",
        target="..conditions:StandstillCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Standstill", subject="entity", value="duration", unit="s"
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="duration",
                label="Duration",
                kind="number",
                exclusive_minimum=0.0,
                default=1.0,
                unit="s",
            ),
            FieldSpec(
                name="speed_threshold",
                label="Speed threshold",
                kind="number",
                minimum=0.0,
                default=0.1,
                unit="m/s",
                required=False,
            ),
        ),
        description="The entity stays (almost) stopped for a duration.",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="turn_indicator",
        title="Turn Indicator",
        category="Entity",
        builder="build_turn_indicator_condition",
        target="..conditions:TurnIndicatorCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Turn indicator", subject="entity", value="state"
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="state",
                label="Indicators",
                kind="select",
                default="LEFT",
                options=_TURN_INDICATOR_STATES,
            ),
        ),
        description=(
            "The vehicle shows these turn indicators -- however they were lit, "
            "a driver policy's command included."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="lane_change_settled",
        title="Lane Change Settled",
        category="Entity",
        builder="build_lane_change_settled_condition",
        target="..conditions:LaneChangeSettledCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(metric="Lane change settled", subject="entity"),
        fields=(_entity_field("entity", "Subject"),),
        description=(
            "The entity has settled onto the lane it was sent to.  This is how "
            "a Lane Change card knows it is over, and an author can wait on "
            "the same thing."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="entity_lane_position",
        title="Position (Lanelet2)",
        category="Entity",
        builder="build_entity_lane_position_condition",
        target="..conditions:EntityLanePositionCondition",
        argmap=(("entity", "entity_name"),),
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..coordinate:Lanelet2Pose",
                parts=(
                    BuiltPart(
                        args=(("lanelet_id", "lanelet_id"),), constants=(("s", "0.0"),)
                    ),
                ),
            ),
            # The editor offers a *range* because that is what an author means
            # by "over this stretch"; the runtime takes one-sided rules, so each
            # bound that is set becomes one and an unset bound becomes nothing.
            BuiltArgument(
                kwarg="rules",
                target="..conditions.comparison:ScalarComparisonRule",
                parts=(
                    BuiltPart(
                        constants=(
                            ("field", '"s"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.GREATER_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "s_min"),),
                        when_present="s_min",
                    ),
                    BuiltPart(
                        constants=(
                            ("field", '"s"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.LESS_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "s_max"),),
                        when_present="s_max",
                    ),
                    BuiltPart(
                        constants=(
                            ("field", '"t"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.GREATER_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "t_min"),),
                        when_present="t_min",
                    ),
                    BuiltPart(
                        constants=(
                            ("field", '"t"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.LESS_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "t_max"),),
                        when_present="t_max",
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Position",
            subject="entity",
            target="lanelet_id",
            target_prefix="Lanelet",
            details=("s_min", "s_max", "t_min", "t_max"),
            value_label="inside",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help=(
                    "The lanelet the entity has to be on, and the frame its "
                    "s and t are read in. A lanelet already names one lane, so "
                    "there is nothing further to pin -- use Position (OpenDRIVE) "
                    "to address a road directly."
                ),
            ),
            *_extent_fields("lanelet"),
        ),
        description=(
            "The entity is on the lane a Lanelet2 lanelet describes, optionally "
            "only over a stretch of it.  Pick this when you are thinking in "
            "lanelets; everything else on the canvas already is."
        ),
    )
)

#: The lanes :class:`EntityLaneOfCondition` can mean.  Spelled out rather than
#: imported -- the conditions package pulls in CARLA -- and checked against the
#: runtime's own ``LANE_RELATIONS`` by ``test_authoring_registry``.
_LANE_RELATIONS: tuple[SelectOption, ...] = (
    SelectOption("same", "Same lane"),
    SelectOption("left", "Lane to its left"),
    SelectOption("right", "Lane to its right"),
    SelectOption("any", "Any lane of its road"),
)

register_condition_spec(
    ConditionSpec(
        type_id="entity_lane_of",
        title="Lane of a position",
        category="Entity",
        builder="build_entity_lane_of_condition",
        target="..conditions:EntityLaneOfCondition",
        argmap=(("entity", "entity_name"),),
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..coordinate:Lanelet2Pose",
                parts=(BuiltPart(args=(("lanelet_id", "lanelet_id"), ("s", "s"))),),
            ),
        ),
        visual=ConditionVisual(
            metric="Lane of",
            subject="entity",
            target="lanelet_id",
            target_prefix="Lanelet",
            details=("s", "lane"),
            value_label="on",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="lanelet_id",
                label="Lanelet",
                kind="lanelet",
                default=0,
                help="Where the reference position is -- a spawn, a junction's start.",
            ),
            FieldSpec(
                name="s",
                label="At s",
                kind="number",
                default=0.0,
                unit="m",
                help="Along the lanelet, from its start.",
            ),
            FieldSpec(
                name="lane",
                label="Lane",
                kind="select",
                default="same",
                options=_LANE_RELATIONS,
                help=(
                    "Left or right: the lanelet beside it and the lanelets "
                    "ahead of that one up to the next junction.  No lane on "
                    "that side never holds."
                ),
            ),
        ),
        description=(
            "The entity is on the OpenDRIVE lane under a Lanelet2 position or "
            "any lane of its road -- anywhere along the road, not only within "
            "the lanelet -- or in the lane beside it: the lanelet beside it "
            "and those ahead of that one before the next junction.  Beside a "
            "spawn is where a lane change from it ends."
        ),
    )
)

# A separate condition rather than a coordinate-system switch on the one above:
# the two frames need different fields, and offering both at once is what let a
# Lanelet2 lanelet and an OpenDRIVE lane be set to contradict each other.
register_condition_spec(
    ConditionSpec(
        type_id="entity_road_position",
        title="Position (OpenDRIVE)",
        category="Entity",
        builder="build_entity_road_position_condition",
        target="..conditions:EntityLanePositionCondition",
        argmap=(("entity", "entity_name"),),
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..coordinate:OpenDrivePose",
                parts=(
                    BuiltPart(
                        args=(("road_id", "road_id"), ("lane_id", "lane_id")),
                        constants=(("s", "0.0"),),
                    ),
                ),
            ),
            # The editor offers a *range* because that is what an author means
            # by "over this stretch"; the runtime takes one-sided rules, so each
            # bound that is set becomes one and an unset bound becomes nothing.
            BuiltArgument(
                kwarg="rules",
                target="..conditions.comparison:ScalarComparisonRule",
                parts=(
                    BuiltPart(
                        constants=(
                            ("field", '"s"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.GREATER_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "s_min"),),
                        when_present="s_min",
                    ),
                    BuiltPart(
                        constants=(
                            ("field", '"s"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.LESS_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "s_max"),),
                        when_present="s_max",
                    ),
                    BuiltPart(
                        constants=(
                            ("field", '"t"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.GREATER_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "t_min"),),
                        when_present="t_min",
                    ),
                    BuiltPart(
                        constants=(
                            ("field", '"t"'),
                            (
                                "rule",
                                "..conditions.comparison:"
                                "ComparisonRule.LESS_THAN_OR_EQUAL",
                            ),
                        ),
                        args=(("value", "t_max"),),
                        when_present="t_max",
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Position",
            subject="entity",
            target="road_id",
            target_prefix="Road",
            details=("lane_id", "s_min", "s_max", "t_min", "t_max"),
            value_label="inside",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="road_id",
                label="Road",
                kind="text",
                default="",
                help="OpenDRIVE road ID, as written in the .xodr.",
            ),
            FieldSpec(
                name="lane_id",
                label="Lane",
                kind="int",
                default=0,
                help=(
                    "Required: in OpenDRIVE a road and a lane together are what "
                    "name a place, so a road on its own does not determine one. "
                    "The runtime keeps a road-only condition for the case where "
                    "the lane genuinely does not matter, but it is a different "
                    "constructor on purpose -- so that 'I could not work out "
                    "the lane' cannot be written the same way."
                ),
            ),
            *_extent_fields("road"),
        ),
        description=(
            "The entity is on an OpenDRIVE road, optionally on one of its lanes "
            "and only over a stretch of it.  Road and lane together are what "
            "address a lane uniquely."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="entity_existence",
        title="Exists",
        category="Entity",
        builder="build_entity_existence_condition",
        target="..conditions:EntityExistenceCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Existence", subject="entity", value_label="missing"
        ),
        fields=(_entity_field("entity", "Subject"),),
        description="Fires while the entity is absent from the world.",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="off_road_fraction",
        title="Off the road",
        category="Entity",
        builder="build_off_road_fraction_condition",
        target="..conditions:OffRoadFractionCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Off the road",
            subject="entity",
            value="fraction",
            value_label="of the box",
        ),
        fields=(
            _entity_field("entity", "Subject", required=False),
            FieldSpec(
                name="fraction",
                label="Fraction",
                kind="number",
                exclusive_minimum=0.0,
                maximum=1.0,
                default=0.3,
                help=(
                    "Of the 15 points of a 5 x 3 grid over the bounding box, "
                    "edges and corners included (not of its area), in (0, 1]: "
                    "1/15 fails on any one point, 1 only when the whole box is "
                    "off."
                ),
            ),
        ),
        description=(
            "Enough of an entity's box (the ego's when none is named) is on no "
            "driving lane.  The pass/fail counterpart of the offroad metric, "
            "which fires on a single corner -- a corner over a lane gap at a "
            "junction entry included.  Usually a fail condition."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="lane_ends",
        title="Lane ends ahead",
        category="Entity",
        builder="build_waypoint_condition",
        target="..conditions:WaypointCondition",
        argmap=(("entity", "entity_name"),),
        visual=ConditionVisual(
            metric="Lane ahead", subject="entity", value_label="none"
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="distance",
                label="Look-ahead",
                kind="number",
                exclusive_minimum=0.0,
                default=10.0,
                unit="m",
            ),
        ),
        description=(
            "No lane continues the given distance ahead -- a dead end, the edge "
            "of the map, or a lane that merges away. It follows the entity's own "
            "lane and never considers a lane change, so the *road* may well go "
            "on without it."
        ),
    )
)


# ---------------------------------------------------------------------------
# Built-in conditions -- world
# ---------------------------------------------------------------------------

register_condition_spec(
    ConditionSpec(
        type_id="elapsed_time",
        title="Elapsed time",
        category="World",
        builder="build_elapsed_time_condition",
        target="..conditions:ElapsedTimeCondition",
        visual=ConditionVisual(
            metric="Elapsed time", rule="rule", value="duration_seconds", unit="s"
        ),
        fields=(
            _rule_field("greater_than_or_equal"),
            FieldSpec(
                name="duration_seconds",
                label="Duration",
                kind="number",
                exclusive_minimum=0.0,
                default=5.0,
                unit="s",
            ),
            # The clock moves a tick at a time, so "=" on a duration between
            # ticks never fired without one (#2717).
            replace(_tolerance_field("s", "half the tick, 0.025 s"), minimum=0.0),
        ),
        description="Scenario clock reaches a threshold (passes).",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="place_clear",
        title="Place clear",
        category="World",
        builder="build_place_clear_condition",
        target="..conditions:PlaceClearCondition",
        builds=(
            BuiltArgument(
                kwarg="position",
                target="..trajectory.authoring:authored_place",
                parts=(
                    BuiltPart(
                        args=(
                            ("lanelet_id", "lanelet_id"),
                            ("s", "s"),
                            ("t", "t"),
                            ("heading", "heading"),
                            ("route_vertex", "route_pose"),
                        )
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Place clear",
            target="lanelet_id",
            target_prefix="Lanelet",
            details=("s",),
        ),
        fields=(
            *_place_fields(
                "lanelet, s, t and heading",
                "The lanelet holding the place's centre (with no route pose).",
            ),
            FieldSpec(
                name="heading",
                label="Heading",
                kind="number",
                default=0.0,
                required=False,
                unit="rad",
                help="Turned from the lane's direction, counter-clockwise.",
            ),
            FieldSpec(
                name="length",
                label="Length",
                kind="number",
                exclusive_minimum=0.0,
                default=4.6,
                unit="m",
                help="Along its heading: a car's, a walker's, whatever is to stand there.",
            ),
            FieldSpec(
                name="width",
                label="Width",
                kind="number",
                exclusive_minimum=0.0,
                default=2.0,
                unit="m",
            ),
            FieldSpec(
                name="margin",
                label="Margin",
                kind="number",
                minimum=0.0,
                default=0.3,
                required=False,
                unit="m",
                help="How near another road user's outline may come.",
            ),
        ),
        description=(
            "No vehicle's or walker's bounding box overlaps a rectangle at a "
            "place on the map (a margin added) -- where an entity is to "
            "appear, so it is not brought in on top of another road user."
        ),
    )
)

#: The metrics a Metric card can watch.
METRIC_OPTIONS: tuple[SelectOption, ...] = tuple(
    SelectOption(metric.key, metric.title) for metric in BUILT_IN_METRICS.values()
)

#: Where a Metric card's route comes from (``reference_route.ROUTE_SOURCES``).
_METRIC_ROUTE_SOURCES: tuple[SelectOption, ...] = (
    SelectOption("none", "None -- the metric reads no route"),
    SelectOption("vertices", "Vertices -- points in the map frame, untimed"),
    SelectOption("lanelets", "Lanelets -- along their centrelines, timed by a speed"),
)

register_condition_spec(
    ConditionSpec(
        type_id="metric",
        title="Metric",
        category="World",
        builder="build_metric_condition",
        target="..conditions:MetricCondition",
        visual=ConditionVisual(
            metric="Metric",
            rule="rule",
            value="value",
            details=("metric", "route_source"),
        ),
        builds=(
            BuiltArgument(
                kwarg="reference",
                target="..reference_route:authored_reference_route",
                parts=(
                    BuiltPart(
                        args=(
                            ("route_source", "route_source"),
                            ("vertices", "route_vertices"),
                            ("lanelet_ids", "route_lanelet_ids"),
                            ("speed_kmh", "route_speed_kmh"),
                            ("start_s", "route_start_s"),
                            ("lateral_offset_m", "route_lateral_offset_m"),
                        ),
                    ),
                ),
            ),
        ),
        fields=(
            FieldSpec(
                name="metric",
                label="Metric",
                kind="select",
                default="collision_at_fault",
                options=METRIC_OPTIONS,
            ),
            _rule_field("greater_than_or_equal"),
            FieldSpec(
                name="value",
                label="Value",
                kind="number",
                default=1.0,
                help=(
                    "In the metric's unit: metres for a distance, 1 (it "
                    "happens) or 0 for an event."
                ),
            ),
            FieldSpec(
                name="max_ng_seconds",
                label="Max NG seconds",
                kind="number",
                default=0.0,
                minimum=0.0,
                help=(
                    "How long, in total, the metric may meet the rule before "
                    "the run fails; 0 fails it at the first frame that does."
                ),
            ),
            _tolerance_field("", "0.1 in the metric's unit"),
            FieldSpec(
                name="route_source",
                label="Route",
                kind="select",
                default="none",
                options=_METRIC_ROUTE_SOURCES,
                help=(
                    "The route a route metric (progress, progress_rel, "
                    "dist_to_gt_trajectory, dist_to_gt_location, "
                    "gt_dist_traveled_m) reads the ego against; None for "
                    "every other metric.  progress_rel and "
                    "dist_to_gt_location need a timed route: lanelets with a "
                    "speed.  A scenario's cards read one route."
                ),
            ),
            FieldSpec(
                name="route_vertices",
                label="Route vertices",
                kind="trajectory",
                default=None,
                required=False,
                help=(
                    "For Vertices: one point per line, x, y in the map frame "
                    "(m); a yaw, if given, is not read."
                ),
            ),
            FieldSpec(
                name="route_lanelet_ids",
                label="Route lanelets",
                kind="lanelet_list",
                default=None,
                required=False,
                help=(
                    "For Lanelets: the route, in the order it is driven: "
                    "each lanelet starts within 8 m of where the one before "
                    "it ends."
                ),
            ),
            FieldSpec(
                name="route_speed_kmh",
                label="Route speed",
                kind="number",
                default=0.0,
                required=False,
                minimum=0.0,
                unit="km/h",
                help=(
                    "For Lanelets: times the route, the ego expected at the "
                    "first lanelet's start at the route start; 0 leaves it "
                    "untimed."
                ),
            ),
            FieldSpec(
                name="route_start_s",
                label="Route start",
                kind="number",
                default=0.0,
                required=False,
                unit="s",
                help=(
                    "For Lanelets with a speed: when, in the run's seconds, "
                    "the ego is expected at the route's start."
                ),
            ),
            FieldSpec(
                name="route_lateral_offset_m",
                label="Route lateral offset",
                kind="number",
                default=0.0,
                required=False,
                unit="m",
                help=(
                    "For Lanelets: from the lanelets' centreline, positive "
                    "to the left."
                ),
            ),
        ),
        description=(
            "How the ego drove, computed once the run is over: a collision, "
            "leaving the road, driving against the lane, how close it came to "
            "other road users or the lane edge, how well it kept to a route "
            "(AlpaSim's metrics), and how critical CriMe and CommonRoad-Reach "
            "found it.  A fail condition: the run fails when the metric met "
            "the rule for longer than the max NG seconds."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="trajectory_time",
        title="Trajectory time",
        category="World",
        builder="build_trajectory_time_condition",
        target="..conditions:TrajectoryTimeCondition",
        visual=ConditionVisual(metric="Trajectory clock", value="time", unit="s"),
        fields=(
            FieldSpec(
                name="time",
                label="Time",
                kind="number",
                default=0.0,
                unit="s",
                help=(
                    "On the trajectory's clock: the card's time reference "
                    "(scale, offset, from the action or the scenario start) "
                    "maps it onto the scenario's."
                ),
            ),
        ),
        description=(
            "A vertex's time: the entity departs the vertex when the "
            "trajectory's clock reaches it.  Only as a Set Goal "
            "card's whole waypoint condition."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="timeout",
        title="Timeout",
        category="World",
        builder="build_timeout_condition",
        target="..conditions:TimeoutCondition",
        visual=ConditionVisual(metric="Timeout", value="timeout_seconds", unit="s"),
        fields=(
            FieldSpec(
                name="timeout_seconds",
                label="Timeout",
                kind="number",
                exclusive_minimum=0.0,
                default=30.0,
                unit="s",
            ),
        ),
        description="Scenario clock exceeds a limit (fails).",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="collision",
        title="Collision",
        category="World",
        builder="build_collision_condition",
        target="..conditions:CollisionCondition",
        visual=ConditionVisual(
            metric="Collision",
            target="target",
            value_label="occurred",
            details=("target_type",),
        ),
        fields=(
            FieldSpec(
                name="min_impulse",
                label="Minimum impulse",
                kind="number",
                default=0.0,
                minimum=0.0,
                unit="N s",
                required=False,
            ),
            _entity_field("target", "With entity", required=False),
            FieldSpec(
                name="target_type",
                label="With any",
                kind="select",
                default="ANY",
                options=(
                    SelectOption("ANY", "Anything"),
                    SelectOption("VEHICLE", "Vehicle"),
                    SelectOption("PEDESTRIAN", "Pedestrian"),
                    SelectOption("BICYCLE", "Bicycle"),
                    SelectOption("STATIC", "Static object"),
                ),
                required=False,
                help=(
                    "A class of object instead of one named entity.  Set the "
                    "entity or this, never both: they are two ways of saying "
                    "what was hit, and a condition that said both would be "
                    "asserting one thing twice."
                ),
            ),
            FieldSpec(
                name="min_relative_speed_kmh",
                label="Minimum relative speed",
                kind="number",
                default=0.0,
                minimum=0.0,
                unit="km/h",
                required=False,
                help=(
                    "Ignore an impact slower than this: the magnitude of the "
                    "ego's velocity less the other's, never less than Euro "
                    "NCAP's relative impact speed along the ego's axis, so a "
                    "side impact counts at its full speed (a stopped ego hit "
                    "on its side at 50 km/h counts).  0 counts every "
                    "collision."
                ),
            ),
        ),
        description=(
            "The ego vehicle collided.  Unrestricted it fires on hitting "
            "anything, which in a scenario with several actors cannot tell "
            "the collision under test from clipping a kerb -- name the entity "
            "or the class of object the scenario is about."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="traffic_signal",
        title="Traffic signal state",
        category="World",
        builder="build_traffic_signal_condition",
        target="..conditions:TrafficSignalCondition",
        argmap=(("state", "expected_state"),),
        visual=ConditionVisual(
            metric="Signal",
            target="lanelet2_regulatory_element_id",
            target_prefix="Regulatory element",
            value="state",
        ),
        fields=(
            FieldSpec(
                name="lanelet2_regulatory_element_id",
                label="Lanelet2 regulatory element ID",
                kind="int",
                # Blank until typed: an id of 0 or below names no signal, so a
                # condition on one never holds (#2805).
                default=None,
                minimum=1,
                help=(
                    "Typed, not picked: a map's regulatory layer draws the "
                    "linestring of a sign, not the id of the regulatory "
                    "element itself."
                ),
            ),
            FieldSpec(
                name="state",
                label="Expected state",
                kind="select",
                default="Green",
                options=TRAFFIC_LIGHT_STATES,
            ),
        ),
        description="A traffic light is in the expected state.",
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="traffic_signal_controller",
        title="Junction phase",
        category="World",
        builder="build_traffic_signal_controller_condition",
        target="..conditions:TrafficSignalControllerCondition",
        visual=ConditionVisual(
            metric="Junction phase",
            target="controller",
            target_prefix="Controller",
            value="signal_phase",
            value_label="shows",
        ),
        # Spelled the same way as the action's, so one word means one thing
        # across the pair; see the note there for why it is not just `phase`.
        argmap=(("signal_phase", "phase"),),
        fields=(
            FieldSpec(
                name="controller",
                label="Controller",
                kind="signal_controller",
                default="",
                help=(
                    "A controller this scenario declares under "
                    "map.traffic_signal_controllers."
                ),
            ),
            FieldSpec(
                name="signal_phase",
                label="Signal phase",
                kind="signal_phase",
                default="",
                help=(
                    "Passes while that phase is the one showing.  Read off the "
                    'controller rather than off the lights, so it means "this '
                    'phase is running" and not "something set these colours".'
                ),
            ),
        ),
        description=("The junction's controller is showing a named phase."),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="action_state",
        title="Action state",
        category="World",
        builder="build_action_state_condition",
        target="..conditions:ActionStateCondition",
        argmap=(("action", "action_id"),),
        visual=ConditionVisual(metric="Action", subject="action", value="state"),
        fields=(
            FieldSpec(
                name="action",
                label="Action",
                kind="action",
            ),
            FieldSpec(
                name="state",
                label="State",
                kind="select",
                default=ActionState.COMPLETE.value,
                options=(
                    SelectOption(
                        ActionState.STANDBY.value, "Standby -- waiting to be triggered"
                    ),
                    SelectOption(
                        ActionState.START_TRANSITION.value,
                        "Start -- the tick it fired on",
                    ),
                    SelectOption(ActionState.RUNNING.value, "Running -- under way"),
                    SelectOption(
                        ActionState.END_TRANSITION.value,
                        "End -- the tick it finished on (only an action that "
                        "runs on)",
                    ),
                    SelectOption(ActionState.COMPLETE.value, "Complete -- finished"),
                ),
                help=(
                    "OpenSCENARIO storyboard element states.  Complete means the "
                    "action met its own completion criteria -- a forced lane "
                    "change is only complete once the vehicle has settled onto "
                    "the next lane, not when the command was issued.  Running "
                    "and End are only reached by an action that runs on -- one "
                    "whose completion criteria the world takes time to meet (a "
                    "lane change settling, a trajectory being followed), or one "
                    "that re-sends its command every tick.  An action that is "
                    "over the moment it is commanded (a traffic light set, say) "
                    "goes from Start straight to Complete (or back to Standby "
                    "when it repeats), so waiting on Running or End for it never holds: wait on "
                    "Complete."
                ),
            ),
        ),
        description=(
            "Another action has reached a lifecycle state.  Use this to make "
            "one actor react to another finishing a manoeuvre, rather than to "
            "a world state that merely coincides with it."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="temporary_stop",
        title="Temporary stop",
        category="Entity",
        builder="build_temporary_stop_condition",
        target="..conditions:TemporaryStopCondition",
        argmap=(("entity", "entity_name"),),
        # The editor offers the *start* of each lanelet, which the condition's
        # own `s_margin` widens; the runtime takes poses, so each id becomes
        # one.
        builds=(
            BuiltArgument(
                kwarg="stop_positions",
                target="..coordinate:Lanelet2Pose",
                over="stop_lanelets",
                item_kwarg="lanelet_id",
                parts=(BuiltPart(constants=(("s", "0.0"),)),),
            ),
        ),
        visual=ConditionVisual(
            metric="Stops at",
            subject="entity",
            target="stop_lanelets",
            target_prefix="Lanelet",
            value="stop_duration",
            unit="s",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="stop_lanelets",
                label="Stop lanelets",
                kind="lanelet_list",
                default=[],
                help="Stopping at any one of them is enough.",
            ),
            *_temporary_stop_fields("a lanelet's start"),
        ),
        description=(
            "The entity came to a stop at one of these lanelets.  The editor "
            "offers the start of a lanelet, widened by the margin; the runtime "
            "condition itself accepts any pose."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="temporary_stop_at_stop_lines",
        title="Temporary stop at stop lines",
        category="Entity",
        builder="build_temporary_stop_at_stop_lines_condition",
        target="..conditions:TemporaryStopCondition",
        argmap=(("entity", "entity_name"),),
        builds=(
            BuiltArgument(
                kwarg="stop_positions",
                target="..coordinate:get_stop_line_poses_with_following",
                parts=(
                    BuiltPart(
                        args=(("lanelet_id", "from_lanelet"), ("depth", "depth"))
                    ),
                ),
            ),
        ),
        visual=ConditionVisual(
            metric="Stops at",
            subject="entity",
            target="from_lanelet",
            target_prefix="Stop lines from",
            value="stop_duration",
            unit="s",
        ),
        fields=(
            _entity_field("entity", "Subject"),
            FieldSpec(
                name="from_lanelet",
                label="Search from",
                kind="lanelet",
                default=0,
                help="The stop lines on this lanelet and the ones after it.",
            ),
            FieldSpec(
                name="depth",
                label="Steps on",
                kind="int",
                minimum=0,
                default=1,
                help="How many steps of following lanelets to search; 0: the lanelet alone.",
            ),
            *_temporary_stop_fields("a stop line"),
        ),
        description=(
            "The entity came to a stop at one of the map's stop lines, found "
            "from a lanelet onwards.  Temporary stop, with the positions read "
            "off the map rather than given."
        ),
    )
)

register_condition_spec(
    ConditionSpec(
        type_id="always_true",
        title="Always",
        category="World",
        builder="build_always_true_condition",
        target="..conditions:AlwaysTrueCondition",
        visual=ConditionVisual(metric="Always", value_label="true"),
        description="Fires unconditionally -- the default action trigger.",
    )
)


# ---------------------------------------------------------------------------
# Built-in spawn constraints (the sweeper's own vocabulary)
# ---------------------------------------------------------------------------

register_constraint_spec(
    ConstraintSpec(
        type_id="and",
        title="ALL",
        category="Composition",
        kind="composite",
        description="Every child constraint must match.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="or",
        title="ANY",
        category="Composition",
        kind="composite",
        description="At least one child constraint must match.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="not",
        title="NOT",
        category="Composition",
        kind="wrapper",
        description="Invert the child constraint.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="previous_of",
        title="Previous of",
        category="Topology",
        kind="composite",
        description="Lanelets immediately before the inner matches.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="following_of",
        title="Following of",
        category="Topology",
        kind="composite",
        description="Lanelets immediately after the inner matches.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="has_adjacent",
        title="Has adjacent lane",
        category="Topology",
        fields=(
            FieldSpec(
                name="value",
                label="Side",
                kind="select",
                default="left",
                options=_DIRECTIONS,
            ),
            FieldSpec(
                name="include_forks",
                label="Include forks",
                kind="bool",
                default=False,
                help=(
                    "Count a lane that forks off or joins beside it too, such "
                    "as a turn pocket, which the routing graph does not."
                ),
            ),
        ),
        description="A same-direction neighbour lane exists on that side.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="is_junction",
        title="Is junction",
        category="Topology",
        description=(
            "The lanelet is in a junction: it carries a turn_direction tag "
            "and is no turn pocket before the junction, tagged for the "
            "blinker beside an ordinary lane (nor the flare into one)."
        ),
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="turn_direction",
        title="Turn direction",
        category="Topology",
        fields=(
            FieldSpec(
                name="value",
                label="Direction",
                kind="select",
                default="left",
                options=_TURN_DIRECTIONS,
            ),
        ),
        description=(
            "A junction lanelet whose turn_direction tag is this: the "
            "movements of a junction, on any map (a turn pocket before it, "
            "tagged for the blinker, is none)."
        ),
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="lanelet_length",
        title="Lanelet length",
        category="Geometry",
        fields=(
            _rule_field("greater_than_or_equal"),
            FieldSpec(
                name="value", label="Length", kind="number", default=10.0, unit="m"
            ),
        ),
        description="2-D centerline length of the lanelet.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="has_stop_line",
        title="Has stop line",
        category="Regulatory",
        description="A stop line a vehicle stops at (a traffic light's, a stop sign's or a road marking's) lies across the lanelet, as the map's stop-line index places it.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="has_traffic_light_stop_line",
        title="Has traffic-light stop line",
        category="Regulatory",
        description="A traffic light's stop line lies across the lanelet, as the map's stop-line index places it.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="equals",
        title="Lanelet ID equals",
        category="Identity",
        fields=(
            FieldSpec(
                name="value",
                label="Lanelet ID",
                kind="text",
                default="any",
                help="A lanelet ID, or 'any' to match every lanelet.",
            ),
        ),
        description="Match one specific lanelet by ID.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="in_set",
        title="In set",
        category="Identity",
        fields=(
            FieldSpec(
                name="values",
                label="Lanelet IDs",
                kind="int_list_or_ref",
                default=[],
                help=(
                    "A list of IDs, or ${map.no_3d_model_lanelet_ids} to reuse "
                    "the map's exclusion list."
                ),
            ),
        ),
        description="Match lanelets whose ID is in a given set.",
    )
)
register_constraint_spec(
    ConstraintSpec(
        type_id="on_route",
        title="On route",
        category="Identity",
        fields=(
            FieldSpec(
                name="lanelet_ids",
                label="Route lanelets",
                kind="lanelet_list",
                default=[],
                help="The lanelets of the route. Empty: no route, every lanelet matches.",
            ),
        ),
        description="Match the lanelets of a route; with none given, every lanelet.",
    )
)


# ---------------------------------------------------------------------------
# Built-in spawn bindings
# ---------------------------------------------------------------------------

register_binding_spec(
    BindingSpec(
        type_id="stop_line_offset",
        title="Before stop line",
        fields=(
            FieldSpec(
                name="offset",
                label="Distance before the stop line",
                kind="number",
                default=15.0,
                minimum=0.0,
                unit="m",
            ),
        ),
        description=(
            "Place the entity a fixed distance upstream of the nearest stop "
            "line, walking back through predecessor lanelets when needed."
        ),
    )
)

register_binding_spec(
    BindingSpec(
        type_id="matched",
        title="The matched lanelet",
        produces="lanelet",
        description=(
            "The lanelet the search picked -- before a spawn's offset walks "
            "back off it."
        ),
    )
)
register_binding_spec(
    BindingSpec(
        type_id="adjacent",
        title="Beside the matched lanelet",
        produces="lanelet",
        fields=(
            FieldSpec(
                name="side",
                label="Side",
                kind="select",
                default="left",
                options=_PLACEMENT_SIDES,
                help=_TRAFFIC_SIDE_HELP,
            ),
        ),
        description=(
            "The lane beside the pick a vehicle may change into from it.  Pair "
            "it with Has adjacent lane on the search, or picks without one are "
            "dropped."
        ),
    )
)
register_binding_spec(
    BindingSpec(
        type_id="route_through",
        title="Along the route from the matched lanelet",
        produces="lanelet",
        fields=(
            FieldSpec(
                name="depth",
                label="Steps on",
                kind="int",
                default=1,
                minimum=1,
                help="1 is the lanelet after the pick; where the road forks, "
                "the lowest id.",
            ),
            FieldSpec(
                name="through_junction",
                label="Out of the junction",
                kind="bool",
                default=False,
                help="Go on past the steps while still in a junction, to the "
                "first lanelet out of it.",
            ),
        ),
        # A lanelet slot takes one id: the route's last lanelet.
        fixed=(("last_only", True),),
        description="The lanelet that many steps on from the pick.",
    )
)
register_binding_spec(
    BindingSpec(
        type_id="stop_line_approach",
        title="Lanelet before the stop line",
        produces="lanelet",
        fields=(
            FieldSpec(
                name="offset",
                label="Distance before the stop line",
                kind="number",
                default=15.0,
                minimum=0.0,
                unit="m",
            ),
        ),
        description=(
            "The lanelet a spawn that far before the pick's stop line is on: "
            "the pick, or the predecessor Before stop line walks back to."
        ),
    )
)
