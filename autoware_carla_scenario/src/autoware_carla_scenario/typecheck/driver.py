"""The program the check type-checks with a scenario: build it from its config.

ty checks every function of the scenario's modules whether anything calls it
or not, so what it cannot see is only what the runner does with them: build
the config from the scenario's YAML values and the scenario from the config.
The driver does that, as the runner does with a scenario registered by
:func:`~autoware_carla_scenario.register_scenario`::

    config = config_cls()
    config.timeout_seconds = 10.0        # one line per YAML value
    scenario: BaseScenario = scenario_cls(ego, config=config, spawn_pose=...,
                                          ground_projection=...)

so a value of the wrong type (``timeout_seconds: fast``) or a key the config
class does not have is reported at the line of that value, which
:attr:`Driver.config_lines` maps back to the ``scenario.<key>`` it came from.
When a field of the config class has no default, the values are passed to
the constructor, as the runner does, one to a line.

A nested mapping is rendered as the dataclass its field is annotated with only
where the config the runner builds holds one there (its ``__post_init__``
converts it): ``config_cls(**scenario_dict)`` leaves a mapping it does not
convert a ``dict``, and so does the driver, so ty refuses the value at its
``scenario.<key>`` line instead of passing code that reads the field's
attributes.  Each field of a nested dataclass is on a line of its own,
marked with its config path (``scenario.legs[1].speed``).
"""

from __future__ import annotations

import builtins
import collections.abc
import copy
import dataclasses
import enum
import inspect
import math
import sys
import types
import typing
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DRIVER_MODULE",
    "Driver",
    "render_driver",
    "render_odd_driver",
]

#: File name of the generated program in the check's scratch directory.
DRIVER_MODULE = "_acs_check_main.py"


@dataclass
class Driver:
    """A generated driver program."""

    source: str
    #: Driver line number -> the ``scenario.<key>`` whose value is on it.
    config_lines: dict[int, str] = field(default_factory=dict)
    #: What the driver builds, as a diagnostic in it names it.
    reaches: str = "the program that builds the scenario from its config"
    #: The config values the program builds, each key's ``repr()``: what
    #: tells one case of a sweep from another in a log.
    case: dict[str, str] = field(default_factory=dict)
    #: What building ``config_cls(**scenario_dict)`` in Python raised, as
    #: ``"TypeError: ..."``: the runner builds the config the same way, so the
    #: scenario cannot run.
    build_error: str = ""


#: The names the driver's own text uses at module level (its fixed imports,
#: the locals of its functions, the builtins it calls and annotates with).
#: A rendered class of one of these names would shadow it, so it is
#: imported under an alias (:meth:`_Imports.name`).
_DRIVER_NAMES = frozenset(
    {
        "carla",
        "BaseScenario",
        "EgoConfig",
        "GroundProjectionConfig",
        "Lanelet2Pose",
        "SpawnTransform",
        "config",
        "scenario",
        "value",
        *dir(builtins),
    }
)


class _Imports:
    def __init__(self) -> None:
        #: The import lines.
        self.lines: list[str] = []
        #: ``(module, top-level name)`` -> the name it is imported as.
        self.aliases: dict[tuple[str, str], str] = {}

    def name(self, cls: type) -> str:
        """The name *cls* is imported as in the driver.

        Its own name, unless that is taken: by the driver's own text
        (:data:`_DRIVER_NAMES`, ``_acs_*``) or by a class of another module
        (a package's own ``EgoConfig``, two enums named ``Mode``).  Then
        it is imported under an alias of its own, ``_acs_cls<n>_<name>``,
        so that each name in the driver means the class it was rendered for.
        """
        top, dot, rest = cls.__qualname__.partition(".")
        key = (cls.__module__, top)
        alias = self.aliases.get(key)
        if alias is None:
            alias = top
            taken = set(self.aliases.values())
            if alias in _DRIVER_NAMES or alias.startswith("_acs_") or alias in taken:
                alias = f"_acs_cls{len(self.aliases) + 1}_{top}"
            self.aliases[key] = alias
            as_ = "" if alias == top else f" as {alias}"
            self.lines.append(f"from {cls.__module__} import {top}{as_}")
        return f"{alias}{dot}{rest}"


#: The runtime value is not known (the config did not build in Python).
_UNKNOWN: Any = object()


def _at(actual: Any, key: Any) -> Any:
    """The part of the runtime value *actual* that holds *key*."""
    if actual is _UNKNOWN:
        return _UNKNOWN
    try:
        if dataclasses.is_dataclass(actual) and not isinstance(actual, type):
            return getattr(actual, key)
        return actual[key]
    except (AttributeError, IndexError, KeyError, TypeError):
        return _UNKNOWN


#: Marks a line of a rendered value with the config path it holds (#531).
_PATH_MARK = "  #@acs-path:"


def _render(
    value: Any,
    hint: Any,
    imports: _Imports,
    actual: Any = _UNKNOWN,
    path: str = "",
) -> str:
    """*value* as a Python expression of the type *hint* names (Any: its own).

    *actual* is what the config built in Python holds for *value*: a mapping
    becomes the dataclass *hint* names only if that holds one, and a string
    or list the config's ``__post_init__`` turned into an Enum member or a
    tuple is rendered as that (#531).  *path* is the config path of *value*
    (``scenario.legs[1]``): a nested dataclass is rendered one field to a
    line, each marked with its path (:data:`_PATH_MARK`).
    """
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Union or isinstance(hint, types.UnionType):
        rest = [a for a in args if a is not type(None)]
        return _render(value, rest[0] if len(rest) == 1 else Any, imports, actual, path)
    if isinstance(actual, enum.Enum) and not isinstance(value, enum.Enum):
        value = actual
    elif isinstance(actual, tuple) and isinstance(value, list):
        # A tuple of the config's own items, each rendered against the item
        # the runner holds: an item the config converted (a mapping it made
        # a dataclass) is rendered from its mapping, not as its repr().
        value = tuple(value) if len(value) == len(actual) else actual
    if isinstance(value, enum.Enum):
        cls = imports.name(type(value))
        return f"{cls}.{value.name}"
    if value is None:
        return "None"
    if isinstance(value, bool):
        return repr(value)
    if hint is float and isinstance(value, int):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value):
            return 'float("nan")'
        if math.isinf(value):
            inf = 'float("inf")' if value > 0 else 'float("-inf")'
            return inf
        return repr(value)
    if isinstance(value, (int, str)):
        return repr(value)
    if isinstance(value, dict):
        if (
            isinstance(hint, type)
            and dataclasses.is_dataclass(hint)
            and (actual is _UNKNOWN or isinstance(actual, hint))
        ):
            return _render_dataclass(hint, value, imports, actual, path)
        if dataclasses.is_dataclass(actual) and not isinstance(actual, type):
            # The config converted the mapping to a dataclass its field's
            # annotation does not name (or names in a way that does not
            # resolve): render what the runner holds there.
            return _render_dataclass(type(actual), value, imports, actual, path)
        key_hint, value_hint = (args + (Any, Any))[:2] if origin is dict else (Any, Any)

        def item(k: Any, v: Any) -> str:
            key = _render(k, key_hint, imports)
            rendered = _render(v, value_hint, imports, _at(actual, k), f"{path}[{k!r}]")
            return f"{key}: {rendered}"

        return "{" + ", ".join(item(k, v) for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        # A list stays a list and a tuple a tuple: the type the runner holds
        # there (a config's __post_init__ may have made the YAML list a
        # tuple), which ty checks against the field's annotation.
        homogeneous = origin in _LISTED or (
            origin is tuple and len(args) == 2 and args[1] is Ellipsis
        )
        if homogeneous:
            item_hints: list[Any] = [args[0] if args else Any] * len(value)
        elif origin is tuple:
            fixed = [a for a in args if a != ()]
            item_hints = [
                fixed[i] if i < len(fixed) else Any for i in range(len(value))
            ]
        else:
            item_hints = [Any] * len(value)
        items = ", ".join(
            _render(v, h, imports, _at(actual, i), f"{path}[{i}]")
            for i, (v, h) in enumerate(zip(value, item_hints))
        )
        if isinstance(value, tuple):
            return f"({items},)" if len(value) == 1 else f"({items})"
        return f"[{items}]"
    return repr(value)


#: The origins of the annotations whose items share one type.
_LISTED = (
    list,
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Iterable,
    collections.abc.Collection,
)


def _field_hints(cls: type) -> dict[str, Any]:
    """The type of each field of *cls*, as far as it resolves.

    ``typing.get_type_hints()`` fails as a whole on one name it cannot
    resolve (a ``TYPE_CHECKING``-only import under ``from __future__ import
    annotations``): each field of a dataclass is then resolved on its own,
    and only one that does not resolve renders as ``Any``.
    """
    try:
        return typing.get_type_hints(cls)
    except Exception:  # noqa: BLE001 - resolved field by field below
        pass
    if not dataclasses.is_dataclass(cls):
        return {}
    hints: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        hint = _field_hint(cls, f.name, f.type)
        if hint is not _UNKNOWN:
            hints[f.name] = hint
    return hints


def _field_hint(cls: type, name: str, annotation: Any) -> Any:
    """The type field *name* of *cls* is annotated *annotation*, or _UNKNOWN.

    Resolved in the namespace of the class of *cls*'s MRO that declares the
    field first (a field a base declares names what that base's module
    imports, even where *cls*'s module has a class of the same name), then
    in each other class's in turn.
    """
    holder = type("_AcsField", (), {"__annotations__": {name: annotation}})
    declaring = [b for b in cls.__mro__ if name in _own_annotations(b)][:1]
    for base in [*declaring, *(b for b in cls.__mro__ if b not in declaring)]:
        module = sys.modules.get(base.__module__)
        try:
            return typing.get_type_hints(
                holder,
                globalns=dict(vars(module)) if module is not None else {},
                localns=dict(vars(base)),
            )[name]
        except Exception:  # noqa: BLE001, S112 - unresolvable here: the next base
            continue
    return _UNKNOWN


def _own_annotations(cls: type) -> dict[str, Any]:
    """The annotations *cls* itself declares (not a base's), or ``{}``."""
    try:
        return inspect.get_annotations(cls)
    except Exception:  # noqa: BLE001 - one that does not evaluate: none known
        return {}


def _render_dataclass(
    cls: type,
    values: dict[str, Any],
    imports: _Imports,
    actual: Any = _UNKNOWN,
    path: str = "",
) -> str:
    hints = _field_hints(cls)
    if not path:
        args = ", ".join(
            f"{key}={_render(value, hints.get(key, Any), imports, _at(actual, key))}"
            for key, value in values.items()
        )
        return f"{imports.name(cls)}({args})"
    # One field to a line, so that a diagnostic names the field (#531).
    pieces = []
    for key, value in values.items():
        hint = hints.get(key, Any)
        rendered = _render(value, hint, imports, _at(actual, key), f"{path}.{key}")
        pieces.append(f"\n{key}={rendered},{_PATH_MARK}{path}.{key}")
    fields = "".join(pieces)
    return f"{imports.name(cls)}({_PATH_MARK}{path}{fields}\n)"


def _split_marks(text: str, path: str) -> list[tuple[str, str]]:
    """The lines of rendered *text*, each with the config path it holds."""
    out: list[tuple[str, str]] = []
    for line in text.split("\n"):
        code, mark, where = line.partition(_PATH_MARK)
        out.append((code, where if mark else path))
    return out


def _all_fields_have_defaults(cls: type) -> bool:
    if not dataclasses.is_dataclass(cls):
        return False
    return all(
        f.default is not dataclasses.MISSING
        or f.default_factory is not dataclasses.MISSING
        for f in dataclasses.fields(cls)
        if f.init
    )


def render_driver(
    scenario_cls: type,
    config_cls: type,
    scenario_dict: dict[str, Any],
) -> Driver:
    """The driver program for *scenario_cls* built with *scenario_dict*."""
    imports = _Imports()
    scenario_name = imports.name(scenario_cls)
    config_name = imports.name(config_cls)
    hints = _field_hints(config_cls)
    build_error = ""
    try:
        # What the runner builds, to render each value as the config holds it.
        built: Any = config_cls(**copy.deepcopy(scenario_dict))
    except Exception as exc:  # noqa: BLE001 - reported with the verdict (#531)
        built = _UNKNOWN
        build_error = f"{type(exc).__name__}: {exc}"

    by_assignment = _all_fields_have_defaults(config_cls)
    config_args: list[tuple[str, str]] = []  # (key, rendered line)
    for key, value in scenario_dict.items():
        hint = hints.get(key, Any)
        rendered = _render(value, hint, imports, _at(built, key), f"scenario.{key}")
        config_args.append(
            (
                key,
                f"    config.{key} = {rendered}"
                if by_assignment
                else f"        {key}={rendered},",
            )
        )
    head = [
        "import typesafe_carla.carla as carla",
        "from autoware_carla_scenario import (",
        "    BaseScenario,",
        "    EgoConfig,",
        "    GroundProjectionConfig,",
        "    Lanelet2Pose,",
        "    SpawnTransform,",
        ")",
        *imports.lines,
        "",
        "",
        "def _acs_check_scenario() -> None:",
        f"    config = {config_name}()"
        if by_assignment
        else f"    config = {config_name}(",
    ]
    lines = list(head)
    config_lines: dict[int, str] = {}
    for key, line in config_args:
        for code, where in _split_marks(line, f"scenario.{key}"):
            lines.append(code)
            config_lines[len(lines)] = where
    lines += [
        *([] if by_assignment else ["    )"]),
        f"    scenario: BaseScenario = {scenario_name}(",
        "        EgoConfig(SpawnTransform(carla.Transform())),",
        "        config=config,",
        "        spawn_pose=Lanelet2Pose(0, 0.0),",
        "        ground_projection=GroundProjectionConfig(),",
        "    )",
        "    scenario.setup()",
    ]
    return Driver(
        "\n".join(lines) + "\n",
        config_lines,
        case={key: _abbreviated(repr(value)) for key, value in scenario_dict.items()},
        build_error=build_error,
    )


def _abbreviated(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render_odd_driver(module: str, function: str) -> Driver:
    """The program that checks an ODD: call its builder, keep an ODD."""
    lines = [
        "from autoware_carla_scenario import OddDefinition",
        f"from {module} import {function}",
        "",
        "",
        "def _acs_check_odd() -> None:",
        f"    odd: OddDefinition = {function}()",
    ]
    return Driver("\n".join(lines) + "\n", reaches="the ODD's builder")
