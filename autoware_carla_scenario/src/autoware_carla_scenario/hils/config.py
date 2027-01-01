"""The HILS bridge's configuration: which CARLA, which ego, which devices.

One YAML file says everything (``scenario-hils --example`` prints a commented
one)::

    carla: {host: localhost, port: 2000, timeout: 10.0}
    ego: {role_name: Ego, wait: 120.0}
    canvas: canvas.yaml          # optional: carla_canvas renders the sensors
    clock: simulation            # or wall
    devices:
      vehicle_can:               # periodic messages filled from the ego's signals
        url: can://vcan0
        codec: dbc:vehicle.dbc
        messages:
          - name: VehicleSpeed
            period: 0.01         # omitted: the DBC's GenMsgCycleTime
            fields: {Speed: $speed_kmh, Gear: D}
      lidar_top:                 # a sensor on the ego, each measurement forwarded
        url: udp://192.168.1.201:2368
        codec: lidar:pandar_xt32
        sensor:
          blueprint: sensor.lidar.ray_cast
          transform: {z: 2.0}
          attributes: {channels: 32, rotation_frequency: 10}

A device is a hilspy channel (``url`` + ``codec`` + ``options``, as
``hilspy.open`` takes them) with ``messages`` (periodic, while a scenario runs)
and ``inputs`` (ECU messages that carry the command driving the ego), or a
``sensor``.  A field is a constant, ``$signal`` (one of
:data:`~.signals.SIGNALS`) or ``{signal: name, scale: k, offset: c}``; ``$$``
starts a constant beginning with ``$``.  ``runner.listen`` is where runs with
``ego.entity=hils`` reach the bridge, ``commands.mode`` how the ECUs' command
drives the ego, and ``lifecycle`` the steps run at :data:`PHASES`.  Relative files (the configuration's ``canvas``, a codec's file,
a ``profiles`` or ``angle_table`` option) are relative to the configuration file.  Unknown keys
are refused, so a typo fails loudly instead of being ignored.

Names, addresses and raw bytes are text, and a value YAML reads as something
else is refused rather than turned back into text: unquoted, ``0102`` is the
octal number 66, ``0x10`` is 16 and ``On`` is ``True``, and what was written is
lost.  Quote them (``data: "02 10 01"``, ``fields: {"On": 1}``).  Message,
input and step names also take a whole number (RTCM's ``1005``).
:func:`load_config` further refuses, anywhere in the file, the unquoted YAML
1.1 forms that do not mean what they look like (octal ``0102``, sexagesimal
``1:30``, ``yes``/``no``/``on``/``off``), so ``Gear: Off`` in a field value is
refused too instead of becoming ``False``, and a key a mapping gives twice,
which YAML would read as the last of the two (#3343).

What needs no YAML and no value of any shape -- :class:`SensorSpec`, the
checks of a LiDAR's attributes and of a field's signal name, :data:`CLOCKS`,
:data:`PHASES` and :class:`HilsConfigError` -- lives in :mod:`.sensor_spec`,
and is re-exported here, as is :mod:`~autoware_carla_scenario.value_text`'s
:func:`~autoware_carla_scenario.value_text.huge_integer`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union, cast

from ..constants import EGO_ROLE_NAME
from ..entity_role import canonical_role_name
from ..number_settings import is_finite, is_port
from ..value_text import huge_integer
from .host_devices import v4l2_device_path
from .measurements import CAMERA_ENCODINGS
from .protocol import (
    COMMAND_FIELDS,
    COMMAND_MODES,
    DEFAULT_PORT,
    command_value,
    parse_address,
)
from .sensor_spec import (
    CAMERA_BLUEPRINTS,
    CAMERA_PREFIX,
    CLOCKS,
    LIDAR_BLUEPRINT,
    PHASES,
    HilsConfigError,
    SensorSpec,
    _lidar_attributes,
    _relative_file,
    checked_signal,
    lidar_rpm,
)
from .sensor_spec import _attribute_number as _attribute_number  # noqa: F401 - re-exported
from .sensor_spec import _decimal as _decimal
from .signals import SIGNALS as SIGNALS  # noqa: F401 - re-exported
from .yaml11 import YAML_BOOL as _YAML_BOOL  # noqa: F401 - re-exported
from .yaml11 import YAML_FLOAT as _YAML_FLOAT  # noqa: F401 - re-exported
from .yaml11 import YAML_INT as _YAML_INT  # noqa: F401 - re-exported
from .yaml11 import YAML_STR as _YAML_STR
from .yaml11 import yaml11_reading as _yaml11_reading

logger = logging.getLogger(__name__)

#: A command field an ECU keeps sending non-finite is logged the first time and
#: then once in this many.
_NON_FINITE_LOG_EVERY = 100

#: The hilspy codecs that decode a signal with a value table (a DBC's ``VAL_``,
#: a FIBEX coding's text table) to its label by default -- their
#: ``decode_choices`` option (#4020).
VALUE_TABLE_CODECS: Tuple[str, ...] = ("dbc", "fibex", "someip")

#: The transport of virtual ECUs: hilspy's ``ecu://SYSTEM.json`` (:mod:`.ecus`).
_ECU_SCHEME = "ecu://"


def is_ecu_url(url: str) -> bool:
    """Whether *url* runs virtual ECUs."""
    return url.lower().startswith(_ECU_SCHEME)


def ecu_system_path(url: str) -> str:
    """The system file an ``ecu://`` *url* names."""
    return url[len(_ECU_SCHEME) :].partition("?")[0]


def channel_options(codec: str, options: Mapping[str, Any]) -> Dict[str, Any]:
    """The options the bridge opens a device's channel with: *options*, and,
    for a codec of :data:`VALUE_TABLE_CODECS`, ``decode_choices=False``
    unless *options* set it.

    The bridge reads what an ECU sends as numbers: an input's command field
    and a ``wait``'s field values are numbers, and a signal decoded to its
    value table's label (``"Applied"`` rather than ``1``) gave no command
    field and matched no ``wait`` (#4020).  Encoding is not affected: hilspy
    encodes a label (``Gear: D``) or a number with either setting."""
    opened = dict(options)
    if codec.partition(":")[0].lower() in VALUE_TABLE_CODECS:
        opened.setdefault("decode_choices", False)
    return opened


__all__ = [
    "CLOCKS",
    "PHASES",
    "VALUE_TABLE_CODECS",
    "DeviceSpec",
    "FieldSource",
    "HilsConfig",
    "HilsConfigError",
    "InputSource",
    "InputSpec",
    "channel_options",
    "MessageSpec",
    "SensorSpec",
    "StepSpec",
    "load_config",
    "parse_config",
]

#: A constant field value.
Constant = Union[str, int, float, bool]

_TRANSFORM_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")

#: The phases with no ego, whose steps cannot use a signal.
_EGOLESS_PHASES = ("startup", "shutdown")


@dataclass(frozen=True)
class FieldSource:
    """Where one field's value comes from: a constant, or a scaled signal."""

    signal: Optional[str] = None
    constant: Optional[Constant] = None
    scale: float = 1.0
    offset: float = 0.0

    def resolve(self, signals: Mapping[str, float]) -> Constant:
        """The field's value, given the ego's *signals*."""
        if self.signal is None:
            assert self.constant is not None
            return self.constant
        return signals[self.signal] * self.scale + self.offset


@dataclass(frozen=True)
class MessageSpec:
    """A message a device sends periodically.

    Attributes:
        name: The codec's message name (a DBC message, ``PVTGeodetic``, ``GGA``).
        fields: Each field's source.
        period: Seconds between sends; ``None`` takes the message's cycle time
            from the network description (``dbc:`` / ``fibex:``).
    """

    name: str
    fields: Mapping[str, FieldSource]
    period: Optional[float] = None

    def values(self, signals: Mapping[str, float]) -> Dict[str, Constant]:
        """The fields' values, given the ego's *signals*."""
        return {name: source.resolve(signals) for name, source in self.fields.items()}


@dataclass(frozen=True)
class InputSource:
    """Where one command field comes from: an ECU message's field (scaled), or
    a constant."""

    field: Optional[str] = None
    constant: Optional[float] = None
    scale: float = 1.0
    offset: float = 0.0

    def scaled(self, fields: Mapping[str, Any]) -> Optional[float]:
        """The command field's value from a decoded message's *fields*, scaled;
        ``None`` when the message lacks the field or it is not a number.  It
        may not be finite (NaN, an infinity: a decoded IEEE-float signal, an
        overflowing scale; a number too large for a float is ``inf``) or may
        be too large for CARLA's 32-bit floats: :meth:`InputSpec.values`
        drops and reports those (:func:`~.wire.command_value`)."""
        if self.field is None:
            return self.constant
        value = fields.get(self.field)
        if isinstance(value, bool):
            value = float(value)
        if not isinstance(value, (int, float)):
            return None
        try:
            number = float(value)
        except OverflowError:
            number = math.inf if value > 0 else -math.inf
        return number * self.scale + self.offset


@dataclass(frozen=True)
class InputSpec:
    """An ECU message that carries (part of) the command driving the ego.

    Attributes:
        name: The message's name, as the device's codec decodes it.
        command: Each command field (:data:`~.protocol.COMMAND_FIELDS` of the
            configuration's mode) and where it comes from.
    """

    name: str
    command: Mapping[str, InputSource]
    #: How many non-finite values each command field has dropped (the log's
    #: rate limit).
    _dropped: Dict[str, int] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: How many messages refreshed nothing (:meth:`values`), in its one
    #: element (the log's rate limit).
    _ignored: List[int] = field(
        default_factory=lambda: [0], init=False, repr=False, compare=False
    )
    #: The command fields whose message field was present but not a number
    #: (a value table's label, text), logged once each (#4020).
    _not_numbers: Dict[str, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def values(self, fields: Mapping[str, Any]) -> Dict[str, float]:
        """The command fields a decoded message's *fields* give.

        A field whose value is not finite, or too large for CARLA's 32-bit
        floats, is left out, as a missing one is:
        the ego keeps the field's previous value.  It is logged the first time
        and then once in a hundred.  A message field that is present but not
        a number (a value table's label, with the codec's ``decode_choices``
        option on) is left out too, and logged once per command field
        (#4020).

        A message none of whose message fields gives a value gives nothing,
        its constants included (#2444): constants alone would refresh the
        command -- keep the run's command fresh -- while every field the ECU
        sends is NaN.  A message whose command is all constants (none comes
        from a field) gives them, as its arrival is all it says.  That is
        logged the first time and then once in a hundred too."""
        values: Dict[str, float] = {}
        from_fields = False
        refreshed = False
        for key, source in self.command.items():
            if source.field is not None:
                from_fields = True
            value = source.scaled(fields)
            if value is None:
                self._not_a_number(key, source, fields)
                continue
            number = command_value(value)
            if number is None:
                count = self._dropped.get(key, 0)
                if count % _NON_FINITE_LOG_EVERY == 0:
                    logger.warning(
                        "%s: dropped a non-finite or out-of-range %s "
                        "(%r from %s; %d so far)",
                        self.name,
                        key,
                        value,
                        source.field,
                        count + 1,
                    )
                self._dropped[key] = count + 1
                continue
            values[key] = number
            if source.field is not None:
                refreshed = True
        if from_fields and not refreshed:
            count = self._ignored[0]
            if count % _NON_FINITE_LOG_EVERY == 0:
                logger.warning(
                    "%s: no field gave a value; the message refreshes nothing, "
                    "its constants included (%d so far)",
                    self.name,
                    count + 1,
                )
            self._ignored[0] = count + 1
            return {}
        return values

    def _not_a_number(
        self, key: str, source: InputSource, fields: Mapping[str, Any]
    ) -> None:
        """Log, once per command field *key*, that its message field is
        present in *fields* but not a number."""
        if source.field is None or fields.get(source.field) is None:
            return
        if key in self._not_numbers:
            return
        self._not_numbers[key] = True
        logger.warning(
            "%s: %s is %r, not a number: %s is left out (a value table's "
            "label? the bridge reads numbers unless the device's options set "
            "decode_choices)",
            self.name,
            source.field,
            fields[source.field],
            key,
        )


@dataclass(frozen=True)
class StepSpec:
    """One step of a lifecycle phase.

    Attributes:
        kind: ``"send"`` (a message, once), ``"wait"`` (for an ECU's message
            whose fields match, up to :attr:`timeout`) or ``"sleep"``.
        device: The device sent to or waited on.
        name: The message's name; ``None`` for a raw frame (:attr:`data`).
        fields: What a ``send`` fills the message with.
        match: The field values a ``wait`` waits for.
        data: A raw frame's bytes, sent as is.
        frame_id: A raw frame's identifier (CAN).
        seconds: A ``sleep``'s length, or a ``wait``'s timeout.
    """

    kind: str
    device: str = ""
    name: Optional[str] = None
    fields: Mapping[str, FieldSource] = field(default_factory=dict)
    match: Mapping[str, Constant] = field(default_factory=dict)
    data: Optional[bytes] = None
    frame_id: Optional[int] = None
    seconds: float = 0.0

    def describe(self) -> str:
        if self.kind == "sleep":
            return f"sleep {self.seconds} s"
        if self.name is not None:
            what = self.name
        elif self.frame_id is not None:
            what = f"frame {self.frame_id}"
        else:
            what = "a raw frame"
        if self.kind == "wait":
            return f"wait for {what} from {self.device} (up to {self.seconds} s)"
        return f"send {what} to {self.device}"


@dataclass(frozen=True)
class DeviceSpec:
    """One hilspy channel toward a device under test.

    Attributes:
        name: The device's name (logs; a sensor's ``role_name``, which
            carla_canvas's ``sensors`` rules can match).
        url: hilspy's transport URL.
        codec: hilspy's codec (``raw`` when omitted).
        options: hilspy's codec options.
        messages: Periodic messages, sent while a scenario runs.
        sensor: The sensor whose measurements the device is sent.
        inputs: The ECU messages received on it that drive the ego.
    """

    name: str
    url: str
    codec: str = "raw"
    options: Mapping[str, Any] = field(default_factory=dict)
    messages: Tuple[MessageSpec, ...] = ()
    sensor: Optional[SensorSpec] = None
    inputs: Tuple[InputSpec, ...] = ()

    @property
    def is_ecus(self) -> bool:
        """Whether the device is virtual ECUs (``ecu://``, :mod:`.ecus`)."""
        return is_ecu_url(self.url)


@dataclass(frozen=True)
class HilsConfig:
    """The whole configuration (see the module's documentation)."""

    devices: Tuple[DeviceSpec, ...]
    host: str = "localhost"
    port: int = 2000
    timeout: float = 10.0
    role_name: str = str(EGO_ROLE_NAME)
    ego_wait: float = 120.0
    canvas: Optional[Path] = None
    clock: str = "simulation"
    #: Where runs reach the bridge (``host:port``); ``""`` takes no run.
    runner_listen: str = f"0.0.0.0:{DEFAULT_PORT}"
    #: How the ECUs' command drives the ego (:data:`~.protocol.COMMAND_MODES`).
    command_mode: str = "control"
    #: Each phase's steps (:data:`PHASES`).
    lifecycle: Mapping[str, Tuple[StepSpec, ...]] = field(default_factory=dict)

    def steps(self, phase: str) -> Tuple[StepSpec, ...]:
        """The steps of *phase*."""
        return tuple(self.lifecycle.get(phase, ()))


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise HilsConfigError(f"{where}: expected a mapping, got {_shown(value)}")
    return value


def _get(section: Mapping[str, Any], key: str, default: Any) -> Any:
    """*section*'s *key*, or *default* when it is missing or null: a null
    setting is its default, as for ``lifecycle`` or ``messages`` (#2170)."""
    value = section.get(key)
    return default if value is None else value


def _only(section: Mapping[str, Any], allowed: Tuple[str, ...], where: str) -> None:
    unknown = sorted(_label(key) for key in set(section) - set(allowed))
    if unknown:
        raise HilsConfigError(
            f"{where}: unknown key(s) {', '.join(unknown)}; "
            f"expected {', '.join(allowed)}"
        )


def _text(value: Any, where: str, *, number: bool = False) -> str:
    """*value*, which must be a string: YAML reads an unquoted ``0102``,
    ``0x10``, ``1.10`` or ``On`` as a number or a bool, whose text is lost.

    With *number*, an integer is also taken, as its decimal text: a message
    name can be a number (RTCM's ``1005``), and :func:`load_config` has
    already refused the YAML 1.1 forms (octal ``0102``) whose number is not
    the one written.
    """
    if isinstance(value, str):
        return value
    if number and isinstance(value, int) and not isinstance(value, bool):
        return _decimal(value, where)
    raise HilsConfigError(
        f"{where}: expected text, got {_described(value)}; "
        "YAML reads an unquoted number or yes/no/on/off as that type, so quote it "
        '(e.g. "0102")'
    )


#: How an error shows an integer too long for ``repr()``:
#: value_text's (#1704).
_huge = huge_integer


#: The longest ``repr()`` of a value an error message shows: a list YAML
#: aliases nest (``[&a0 [1], &a1 [*a0], ...]``) is a few hundred kilobytes of
#: document whose ``repr()`` grows as the square of its depth, or, doubling
#: (``&b1 [*b0, *b0]``), exponentially, which took ``repr()`` a minute or
#: more (#2973).
_SHOWN_LIMIT = 10_000


def _repr_fits(value: Any, limit: int = _SHOWN_LIMIT) -> bool:
    """Whether ``repr(value)`` of a parsed YAML value is about *limit*
    characters or fewer, found walking it no further than that: each list,
    tuple, set or mapping counts its brackets and separators, each other value
    its ``repr()``.  A loop, not a recursion, so a value nested too deep for
    ``repr()`` is walked too.

    Raises:
        ValueError: From ``repr()`` of an integer too long for it.
    """
    left = limit
    stack: List[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple, set, frozenset)):
            left -= 2 + 2 * len(item)
            if left < 0:
                return False
            stack.extend(item)
        elif isinstance(item, dict):
            left -= 2 + 4 * len(item)
            if left < 0:
                return False
            for key, member in item.items():
                stack.append(key)
                stack.append(member)
        else:
            left -= len(repr(item))
            if left < 0:
                return False
    return True


def _shown(value: Any, limit: int = _SHOWN_LIMIT) -> str:
    """``repr(value)`` for an error message, or, for an integer too long for
    ``repr()`` (:func:`_huge`) or a value holding one, a description of it;
    or for a value nested too deep for ``repr()`` (YAML aliases nest a list
    without nesting the document, #2970), or whose ``repr()`` would be longer
    than an error message shows (*limit*, :data:`_SHOWN_LIMIT`, #2973)."""
    try:
        if not _repr_fits(value, limit):
            return f"a {type(value).__name__} too large to show"
        return repr(value)
    except ValueError:
        if isinstance(value, int):
            return _huge(value)
        return f"a {type(value).__name__} holding an integer too long to show"
    except RecursionError:
        return f"a {type(value).__name__} nested too deep to show"


def _described(value: Any) -> str:
    """*value* with its type, for an error message: ``the int 66``; or, a
    value :func:`_shown` describes instead, its description."""
    try:
        if _repr_fits(value):
            return f"the {type(value).__name__} {value!r}"
    except (ValueError, RecursionError):
        pass
    return _shown(value)


def _label(key: Any) -> str:
    """A mapping's *key* as an error message names it: its text."""
    if isinstance(key, str):
        return key
    try:
        return str(key)
    except ValueError:
        return _shown(key)


def _key_text(key: Any, where: str) -> str:
    """A mapping's *key* as the text a name takes: an integer is its decimal
    text (:func:`_decimal`), anything else ``str()``."""
    if isinstance(key, int) and not isinstance(key, bool):
        return _decimal(key, f"{where}: key")
    return str(key)


#: The longest a key or its text is shown in :func:`_named`'s message, which
#: shows them four times and stays within :data:`_SHOWN_LIMIT`.
_KEY_SHOWN_LIMIT = _SHOWN_LIMIT // 8


def _yaml_key(key: Any) -> str:
    """*key* as YAML writes it, for an error message: ``null``, ``true``,
    ``.inf``, ``1`` or ``'1'``; one too long to show, a description of it
    (:data:`_KEY_SHOWN_LIMIT`)."""
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, float) and not math.isfinite(key):
        if math.isnan(key):
            return ".nan"
        return ".inf" if key > 0 else "-.inf"
    return _shown(key, _KEY_SHOWN_LIMIT)


def _named(section: Mapping[Any, Any], where: str) -> List[Tuple[Any, str, Any]]:
    """*section*'s pairs as ``(key, name, value)``, each *name* its key's text
    (:func:`_key_text`), refusing two keys that become one text (#3347).

    YAML reads ``1`` and ``"1"`` as two keys, so the repeated-key check does
    not see them; turned into text they are one, and the second value
    replaced the first without a word.
    """
    pairs: List[Tuple[Any, str, Any]] = []
    firsts: Dict[str, Any] = {}
    for key, value in section.items():
        name = _key_text(key, where)
        if name in firsts:
            text = _shown(name, _KEY_SHOWN_LIMIT)
            place = f"{where}.{name}" if len(name) <= _KEY_SHOWN_LIMIT else where
            raise HilsConfigError(
                f"{place}: the keys {_yaml_key(firsts[name])} and {_yaml_key(key)} "
                f"are both the text {text}; give it once"
            )
        firsts[name] = key
        pairs.append((key, name, value))
    return pairs


def _keys(section: Mapping[Any, Any], where: str) -> Dict[str, Any]:
    """*section* with its keys checked to be strings (:func:`_text`)."""
    for key in section:
        if not isinstance(key, str):
            _text(key, f"{where}: key {_shown(key)}")
    return dict(section)


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HilsConfigError(f"{where}: expected a number, got {_shown(value)}")
    try:
        return float(value)
    except OverflowError:
        # Only an integer overflows a float; one too long for repr() as well.
        raise HilsConfigError(
            f"{where}: expected a number a float can hold, got {_shown(value)}"
        ) from None


def _finite(value: Any, where: str) -> float:
    number = _number(value, where)
    if not math.isfinite(number):
        raise HilsConfigError(f"{where}: expected a finite number, got {_shown(value)}")
    return number


def _seconds(value: Any, where: str, *, zero: bool = False) -> float:
    """A duration: a finite number, positive (or, with *zero*, not negative)."""
    seconds = _finite(value, where)
    if seconds < 0.0 or (seconds == 0.0 and not zero):
        raise HilsConfigError(
            f"{where}: must {'not be negative' if zero else 'be positive'}, "
            f"got {_shown(value)}"
        )
    return seconds


#: The longest timeout a CARLA client takes (typesafe_carla's
#: ``Client.set_timeout`` raises a RuntimeError past it, which the bridge
#: read as "no CARLA yet" and retried forever, #3264).
_CLIENT_TIMEOUT_MAX_S = 1e9


def _client_timeout(value: Any, where: str) -> float:
    """``carla.timeout``: a duration of at most :data:`_CLIENT_TIMEOUT_MAX_S`."""
    seconds = _seconds(value, where)
    if seconds > _CLIENT_TIMEOUT_MAX_S:
        raise HilsConfigError(
            f"{where}: must be at most 1e9 seconds (the CARLA client's limit), "
            f"got {_shown(value)}"
        )
    return seconds


def _port(value: Any, where: str) -> int:
    """A TCP port: an integer (not a bool) in 1..65535, the rule of every
    port setting (:func:`~autoware_carla_scenario.number_settings.is_port`,
    #2398), worded as the rest of the configuration's errors are."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise HilsConfigError(f"{where}: expected an integer port, got {_shown(value)}")
    if not is_port(value):
        raise HilsConfigError(f"{where}: must be within 1-65535, got {_shown(value)}")
    return value


#: That a field's signal is one of SIGNALS: hils.sensor_spec's
#: (#1704).
_signal = checked_signal


def _field(value: Any, where: str) -> FieldSource:
    if isinstance(value, Mapping):
        _only(value, ("signal", "scale", "offset"), where)
        if "signal" not in value:
            raise HilsConfigError(f"{where}: a mapping names a signal")
        return FieldSource(
            signal=_signal(_text(value["signal"], f"{where}.signal"), where),
            scale=_finite(_get(value, "scale", 1.0), f"{where}.scale"),
            offset=_finite(_get(value, "offset", 0.0), f"{where}.offset"),
        )
    if isinstance(value, str):
        if value.startswith("$$"):
            return FieldSource(constant=value[1:])
        if value.startswith("$"):
            return FieldSource(signal=_signal(value[1:], where))
        return FieldSource(constant=value)
    if isinstance(value, (bool, int, float)):
        return FieldSource(constant=value)
    raise HilsConfigError(
        f"{where}: expected a constant, $signal or {{signal: ...}}, "
        f"got {_shown(value)}"
    )


def _message(value: Any, where: str) -> MessageSpec:
    section = _mapping(value, where)
    _only(section, ("name", "period", "fields"), where)
    if not section.get("name"):
        raise HilsConfigError(f"{where}: a message has a name")
    period = section.get("period")
    if period is not None:
        period = _seconds(period, f"{where}.period")
    fields = _keys(
        _mapping(section.get("fields"), f"{where}.fields"), f"{where}.fields"
    )
    return MessageSpec(
        name=_text(section["name"], f"{where}.name", number=True),
        period=period,
        fields={k: _field(v, f"{where}.fields.{k}") for k, v in fields.items()},
    )


def _sensor(value: Any, codec: str, where: str) -> SensorSpec:
    section = _mapping(value, where)
    _only(
        section,
        ("blueprint", "transform", "attributes", "encoding", "intensity_scale"),
        where,
    )
    blueprint = _text(_get(section, "blueprint", ""), f"{where}.blueprint")
    transform = _mapping(section.get("transform"), f"{where}.transform")
    _only(transform, _TRANSFORM_KEYS, f"{where}.transform")
    spec = SensorSpec(
        blueprint=blueprint,
        # One value per key of _TRANSFORM_KEYS, six of them.
        transform=cast(
            Tuple[float, float, float, float, float, float],
            tuple(
                _finite(_get(transform, k, 0.0), f"{where}.transform.{k}")
                for k in _TRANSFORM_KEYS
            ),
        ),
        attributes=_attributes(section.get("attributes"), f"{where}.attributes"),
        encoding=_text(_get(section, "encoding", "bgra"), f"{where}.encoding"),
        intensity_scale=_finite(
            _get(section, "intensity_scale", 255.0), f"{where}.intensity_scale"
        ),
    )
    # Compared in any letter case, as hilspy reads a codec name (#3912).
    codec_name = codec.split(":", 1)[0].lower()
    if spec.is_lidar:
        if codec_name != "lidar":
            raise HilsConfigError(
                f"{where}: a {LIDAR_BLUEPRINT} is sent through a lidar:MODEL codec, "
                f"not {codec!r}"
            )
        _lidar_attributes(spec.attributes, f"{where}.attributes")
    elif blueprint in CAMERA_BLUEPRINTS:
        if codec_name != "raw":
            raise HilsConfigError(
                f"{where}: camera frames are sent raw (codec raw), not {codec!r}"
            )
        if spec.encoding not in CAMERA_ENCODINGS:
            raise HilsConfigError(
                f"{where}.encoding: {spec.encoding!r} is not one of "
                f"{', '.join(CAMERA_ENCODINGS)}"
            )
    elif blueprint.startswith(CAMERA_PREFIX):
        # Its raw data is not a BGRA image: every frame would fail (#4159).
        raise HilsConfigError(
            f"{where}.blueprint: {blueprint!r} is not a camera whose raw data is "
            f"a BGRA image; one of {', '.join(CAMERA_BLUEPRINTS)}"
        )
    else:
        raise HilsConfigError(
            f"{where}.blueprint: {blueprint!r} is neither {LIDAR_BLUEPRINT} nor a "
            f"camera ({', '.join(CAMERA_BLUEPRINTS)})"
        )
    return spec


def _attributes(value: Any, where: str) -> Dict[str, str]:
    """A sensor's blueprint attributes, as the strings CARLA takes.

    A value is text, a number or a bool (``true``/``false``, as CARLA writes
    them); anything else (an empty value, which YAML reads as null, a list, a
    mapping) is refused rather than turned into its Python text (``"None"``).
    """
    attributes: Dict[str, str] = {}
    for _, name, item in _named(_mapping(value, where), where):
        if isinstance(item, bool):
            attributes[name] = str(item).lower()
        elif isinstance(item, int):
            attributes[name] = _decimal(item, f"{where}.{name}")
        elif isinstance(item, (str, float)):
            attributes[name] = str(item)
        else:
            raise HilsConfigError(
                f"{where}.{name}: expected text, a number or a bool, "
                f"got {_described(item)}"
            )
    return attributes


def _codec(value: Any, base: Path, where: str) -> str:
    """The codec *value* names, as hilspy.open() takes it: ``NAME`` or
    ``NAME:ARGUMENT`` (``dbc:vehicle.dbc``, ``lidar:vlp16``), a relative
    file argument made relative to *base*.

    An empty codec, an empty name and ``NAME:`` without its argument are
    refused here, naming *where*, rather than reaching hilspy.open() (#2241).
    """
    codec = _text(value, where)
    name, sep, argument = codec.partition(":")
    if not name.strip():
        raise HilsConfigError(
            f"{where}: expected a codec name (raw, nmea, dbc:FILE, ...), "
            f"got {_shown(codec)}"
        )
    if sep and not argument.strip():
        raise HilsConfigError(
            f"{where}: expected an argument after the colon "
            f"(dbc:vehicle.dbc, lidar:vlp16), got {_shown(codec)}"
        )
    if sep:
        return f"{name}:{_relative_file(argument, base)}"
    return codec


def _ecu_url(url: str, base: Path, where: str) -> str:
    """An ``ecu://`` *url* with its system file relative to *base*."""
    name = ecu_system_path(url)
    if not name.strip():
        raise HilsConfigError(
            f"{where}: ecu:// names a system file (ecu://system.json)"
        )
    path = (base / _expanded(name, where)).resolve()
    if not path.is_file():
        raise HilsConfigError(f"{where}: the system file {path} is not a file")
    query = url.partition("?")[2]
    if any(p.partition("=")[0] == "trace" for p in query.split("&")):
        raise HilsConfigError(
            f"{where}: leave trace out: the bridge reads the ECUs through it"
        )
    return f"{_ECU_SCHEME}{path}" + (f"?{query}" if query else "")


def _is_raw(codec: str) -> bool:
    """Whether *codec* is hilspy's ``raw`` (whose names it reads in any
    case): its messages are bytes with no name, which a ``wait`` or an input
    cannot match (#3900)."""
    return codec.partition(":")[0].lower() == "raw"


def _input_source(value: Any, where: str) -> InputSource:
    if isinstance(value, Mapping):
        _only(value, ("field", "scale", "offset"), where)
        if "field" not in value:
            raise HilsConfigError(f"{where}: a mapping names a field")
        return InputSource(
            field=_text(value["field"], f"{where}.field"),
            scale=_finite(_get(value, "scale", 1.0), f"{where}.scale"),
            offset=_finite(_get(value, "offset", 0.0), f"{where}.offset"),
        )
    if isinstance(value, str):
        return InputSource(field=value)
    if isinstance(value, bool):
        return InputSource(constant=_finite(float(value), where))
    if isinstance(value, (int, float)):
        return InputSource(constant=_finite(value, where))
    raise HilsConfigError(
        f"{where}: expected a field name, a number or {{field: ...}}, "
        f"got {_shown(value)}"
    )


def _input(value: Any, mode: str, where: str) -> InputSpec:
    section = _mapping(value, where)
    _only(section, ("name", "command"), where)
    if not section.get("name"):
        raise HilsConfigError(f"{where}: an input has a name")
    command = _mapping(section.get("command"), f"{where}.command")
    if not command:
        raise HilsConfigError(f"{where}.command: names no command field")
    allowed = COMMAND_FIELDS[mode]
    for key in command:
        if key not in allowed:
            raise HilsConfigError(
                f"{where}.command: {_shown(key)} is not a field of a {mode} command; "
                f"expected {', '.join(allowed)}"
            )
    return InputSpec(
        name=_text(section["name"], f"{where}.name", number=True),
        command={
            str(k): _input_source(v, f"{where}.command.{k}") for k, v in command.items()
        },
    )


_STEP_KINDS = ("send", "wait", "sleep")


def _step(
    value: Any, phase: str, devices: Mapping[str, DeviceSpec], where: str
) -> StepSpec:
    section = _mapping(value, where)
    kinds = [k for k in _STEP_KINDS if k in section]
    if len(kinds) != 1:
        raise HilsConfigError(
            f"{where}: a step is one of {', '.join(_STEP_KINDS)}, "
            f"got {sorted(_label(key) for key in section)}"
        )
    kind = kinds[0]
    if kind == "sleep":
        _only(section, ("sleep",), where)
        seconds = _seconds(section["sleep"], f"{where}.sleep", zero=True)
        return StepSpec(kind="sleep", seconds=seconds)
    device = _text(section[kind], f"{where}.{kind}")
    if device not in devices:
        raise HilsConfigError(
            f"{where}: no device {device!r}; devices: {', '.join(devices)}"
        )
    if devices[device].sensor is not None:
        raise HilsConfigError(f"{where}: {device} is a sensor device")
    name = section.get("name")
    if kind == "wait":
        _only(section, ("wait", "name", "fields", "timeout"), where)
        if not name:
            raise HilsConfigError(f"{where}: a wait names the message")
        name = _text(name, f"{where}.name", number=True)
        match = _keys(
            _mapping(section.get("fields"), f"{where}.fields"), f"{where}.fields"
        )
        for key, expected in match.items():
            if not isinstance(expected, (str, int, float, bool)):
                raise HilsConfigError(
                    f"{where}.fields.{key}: expected a constant, "
                    f"got {_shown(expected)}"
                )
            # The bridge compares a number as a float (bridge._matches): an
            # int too big for one raised an OverflowError in its receiver,
            # and a NaN or an infinity matched any number (#4601).
            if not isinstance(expected, (str, bool)) and not is_finite(expected):
                raise HilsConfigError(
                    f"{where}.fields.{key}: expected a finite number, "
                    f"got {_shown(expected)}"
                )
        timeout = _seconds(_get(section, "timeout", 10.0), f"{where}.timeout")
        # A raw channel's messages have no name (hilspy gives None), which
        # the bridge's receiver skips: the wait could only time out (#3900).
        if _is_raw(devices[device].codec):
            raise HilsConfigError(
                f"{where}: device {device}'s codec is raw: its messages have no "
                "name to wait for"
            )
        return StepSpec(
            kind="wait",
            device=device,
            name=name,
            match=match,
            seconds=timeout,
        )
    _only(section, ("send", "name", "fields", "data", "id"), where)
    # Raw data has no fields: any `fields` but null alongside it (even an
    # empty mapping) contradicts it rather than being dropped (#2126). Only a
    # missing or null `name` is no name, so a falsy one ("", 0) beside raw
    # data is refused too, and an `id` (raw data's) beside a name is not
    # dropped (#2128). Without data, a falsy name names no message, as for a
    # wait or a periodic message. A null `data` is no data either, so beside
    # a name it is a named send.
    raw = section.get("data") is not None
    if (raw and (name is not None or section.get("fields") is not None)) or (
        not raw and (not name or section.get("id") is not None)
    ):
        raise HilsConfigError(
            f"{where}: a send has either a name (and fields) or raw data"
        )
    if raw:
        if devices[device].is_ecus:
            raise HilsConfigError(
                f"{where}: {device} is virtual ECUs, which take no raw data; send "
                "an ECU (its name) and fields (its variables)"
            )
        data = _data(section["data"], f"{where}.data")
        frame_id = section.get("id")
        if frame_id is not None and (
            isinstance(frame_id, bool) or not isinstance(frame_id, int)
        ):
            raise HilsConfigError(f"{where}.id: expected an integer")
        # What hilspy.Message takes (a u32): another fails at run time (#3206).
        if frame_id is not None and not 0 <= frame_id <= 0xFFFFFFFF:
            raise HilsConfigError(
                f"{where}.id: expected a frame id from 0 to 0xFFFFFFFF, "
                f"got {_shown(frame_id)}"
            )
        return StepSpec(kind="send", device=device, data=data, frame_id=frame_id)
    name = _text(name, f"{where}.name", number=True)
    fields = {
        k: _field(v, f"{where}.fields.{k}")
        for k, v in _keys(
            _mapping(section.get("fields"), f"{where}.fields"), f"{where}.fields"
        ).items()
    }
    if phase in _EGOLESS_PHASES:
        signals = [k for k, source in fields.items() if source.signal is not None]
        if signals:
            raise HilsConfigError(
                f"{where}.fields: {', '.join(signals)} use(s) a signal, but there "
                f"is no ego at {phase}"
            )
    # hilspy's raw codec encodes no named message: the send could only fail
    # at run time, stopping the bridge at startup (#4248). Its data is sent.
    if _is_raw(devices[device].codec):
        raise HilsConfigError(
            f"{where}: device {device}'s codec is raw: its messages have no "
            "name to send; send data instead"
        )
    return StepSpec(kind="send", device=device, name=name, fields=fields)


def _data(raw: Any, where: str) -> bytes:
    """A raw frame's bytes: a quoted hex string or a list of byte values."""
    if isinstance(raw, list):
        if not all(
            isinstance(b, int) and not isinstance(b, bool) and 0 <= b <= 0xFF
            for b in raw
        ):
            raise HilsConfigError(
                f"{where}: a list holds byte values (0-255), got {_shown(raw)}"
            )
        return bytes(raw)
    if not isinstance(raw, str):
        raise HilsConfigError(
            f"{where}: expected the bytes as a quoted hex string "
            f'(data: "02 10 01") or a list (data: [0x02, 0x10, 0x01]), got '
            f"{_described(raw)}; YAML reads unquoted digits as a "
            "number (0102 is octal 66, 0x10 is 16), so quote it"
        )
    try:
        return bytes.fromhex(raw)
    except ValueError as exc:
        raise HilsConfigError(f"{where}: not hexadecimal bytes") from exc


def _lifecycle(
    value: Any, devices: Mapping[str, DeviceSpec]
) -> Dict[str, Tuple[StepSpec, ...]]:
    section = _mapping(value, "lifecycle")
    _only(section, PHASES, "lifecycle")
    phases: Dict[str, Tuple[StepSpec, ...]] = {}
    for phase in PHASES:
        # Only a missing phase or null has no steps: false, 0 or "" is not a
        # list (#2126).
        steps = section.get(phase)
        if steps is None:
            steps = []
        if not isinstance(steps, list):
            raise HilsConfigError(f"lifecycle.{phase}: expected a list of steps")
        phases[phase] = tuple(
            _step(step, phase, devices, f"lifecycle.{phase}[{i}]")
            for i, step in enumerate(steps)
        )
    return phases


def _device(name: str, value: Any, base: Path, mode: str) -> DeviceSpec:
    where = f"devices.{name}"
    section = _mapping(value, where)
    _only(section, ("url", "codec", "options", "messages", "sensor", "inputs"), where)
    # Text, not blank: a number or false gave a message naming neither the
    # key nor the value, and a blank url reached hilspy.open() (#2241).
    if section.get("url") is None:
        raise HilsConfigError(f"{where}.url: a device has a url")
    url = _text(section["url"], f"{where}.url")
    if not url.strip():
        raise HilsConfigError(f"{where}.url: a device has a url, got {_shown(url)}")
    ecus = is_ecu_url(url)
    if ecus:
        url = _ecu_url(url, base, f"{where}.url")
    codec = _codec(
        _get(section, "codec", "json" if ecus else "raw"), base, f"{where}.codec"
    )
    if ecus and codec.lower() != "json":
        raise HilsConfigError(
            f"{where}.codec: virtual ECUs (ecu://) take the json codec, their "
            f"default, not {codec!r}"
        )
    options = {
        name: _relative_file(v, base)
        if k in _FILE_OPTIONS and isinstance(v, str)
        else v
        for k, name, v in _named(
            _mapping(section.get("options"), f"{where}.options"), f"{where}.options"
        )
    }
    # Only a missing key or null has no messages: false, 0 or "" is not a
    # list (#2134).
    messages_value = section.get("messages")
    if messages_value is None:
        messages_value = []
    if not isinstance(messages_value, list):
        raise HilsConfigError(f"{where}.messages: expected a list")
    messages = tuple(
        _message(m, f"{where}.messages[{i}]") for i, m in enumerate(messages_value)
    )
    if ecus:
        for i, message in enumerate(messages):
            if message.period is not None:
                raise HilsConfigError(
                    f"{where}.messages[{i}].period: a virtual ECU's variables are "
                    "set on every tick; leave period out"
                )
    sensor = (
        _sensor(section["sensor"], codec, f"{where}.sensor")
        if section.get("sensor") is not None
        else None
    )
    inputs_value = section.get("inputs")
    if inputs_value is None:
        inputs_value = []
    if not isinstance(inputs_value, list):
        raise HilsConfigError(f"{where}.inputs: expected a list")
    inputs = tuple(
        _input(m, mode, f"{where}.inputs[{i}]") for i, m in enumerate(inputs_value)
    )
    if sensor is not None and (messages or inputs):
        raise HilsConfigError(
            f"{where}: a device with a sensor has no messages or inputs"
        )
    # A raw channel's messages have no name (hilspy gives None), which the
    # bridge's receiver skips: an input could never drive the ego (#3900).
    if inputs and _is_raw(codec):
        raise HilsConfigError(
            f"{where}.inputs: the device's codec is raw: its messages have no "
            "name to drive the ego by"
        )
    # hilspy's raw codec encodes no named message either: every() failed at
    # every scenario start (#4248).
    if messages and _is_raw(codec):
        raise HilsConfigError(
            f"{where}.messages: the device's codec is raw: its messages have no "
            "name to send periodically"
        )
    if sensor is not None and sensor.is_lidar:
        _codec_rpm(options, sensor, where)
    if sensor is not None and not sensor.is_lidar:
        _v4l2_camera(url, sensor, where)
    if sensor is not None and canonical_role_name(name) == str(EGO_ROLE_NAME):
        # The sensor is spawned under the device's name, and the framework
        # reads 'Ego', 'ego' and 'hero' (any case) as the ego (#2046).
        raise HilsConfigError(
            f"{where}: a device with a sensor names its sensor's role_name, "
            "which cannot be one the framework reads as the ego ('Ego', "
            "'ego' or 'hero', in any case)"
        )
    return DeviceSpec(
        name=name,
        url=url,
        codec=codec,
        options=options,
        messages=messages,
        sensor=sensor,
        inputs=inputs,
    )


#: The ``v4l2://`` formats that take the frames each camera encoding sends
#: (:func:`~.measurements.camera_frame`), as hilspy names them: the first
#: the encoding's own, then those of the same bytes (hilspy reads a
#: ``BGRx`` pixel as a ``BGRA`` one, its fourth byte unused).
_V4L2_FORMATS: Dict[str, Tuple[str, ...]] = {
    "bgra": ("BGRA", "BGRx"),
    "bgr": ("BGR",),
    "rgb": ("RGB",),
    "jpeg": ("jpeg",),
    "png": ("png",),
}
#: CARLA's size of a camera image whose ``image_size_x`` / ``image_size_y``
#: are left out (every camera blueprint's default).
_CARLA_IMAGE_SIZE: Tuple[str, str] = ("800", "600")
_DIGITS = re.compile(r"[0-9]+")


def _v4l2_format(name: str) -> str:
    """A ``v4l2://`` format as hilspy reads it: in any letter case, ``jpg``
    for ``jpeg`` and ``YUYV`` for ``YUY2``."""
    lower = name.lower()
    if lower in ("jpeg", "jpg"):
        return "jpeg"
    if lower == "png":
        return "png"
    upper = name.upper()
    return "YUY2" if upper == "YUYV" else upper


def _v4l2_options(url: str) -> Dict[str, str]:
    """A ``v4l2://`` URL's query, as hilspy reads it: ``key=value`` pairs
    split on ``&``, nothing unescaped, a later key replacing an earlier."""
    query = url.split("://", 1)[-1].partition("?")[2]
    options: Dict[str, str] = {}
    for pair in query.split("&"):
        if pair:
            key, _, value = pair.partition("=")
            options[key] = value
    return options


def _same_size(given: str, size: str) -> bool:
    """Whether the URL's *given* size is the image's *size*, both decimal
    (hilspy also reads a leading ``+``)."""
    digits = given[1:] if given.startswith("+") else given
    return _DIGITS.fullmatch(digits) is not None and (
        digits.lstrip("0") == size.lstrip("0")
    )


def _v4l2_camera(url: str, sensor: SensorSpec, where: str) -> None:
    """That a camera on a ``v4l2://`` device sends the frames the URL says:
    hilspy refuses every frame of another format or size (#4196).

    The URL's ``format`` (hilspy's default ``RGB`` when left out) is the one
    the sensor's ``encoding`` sends, and for a raw format its ``width`` and
    ``height`` are the sensor's ``image_size_x`` and ``image_size_y``
    (CARLA's 800x600 when left out). A ``jpeg`` or ``png`` frame carries its
    own size, which hilspy scales to any ``width`` and ``height`` given.
    """
    try:
        if v4l2_device_path(url) is None:
            return
    except ValueError:
        return  # Not a URL: hilspy.open() refuses it.
    options = _v4l2_options(url)
    accepted = _V4L2_FORMATS[sensor.encoding]
    expected = accepted[0]
    given = options.get("format")
    if _v4l2_format("RGB" if given is None else given) not in {
        _v4l2_format(name) for name in accepted
    }:
        shown = (
            "no format (hilspy's default, RGB)" if given is None else f"format={given}"
        )
        raise HilsConfigError(
            f"{where}.url: {shown} does not match the sensor's encoding "
            f"{sensor.encoding!r}, which sends {expected} frames; write "
            f"format={expected} (accepted: {', '.join(accepted)})"
        )
    if expected in ("jpeg", "png"):
        return
    width = sensor.attributes.get("image_size_x", _CARLA_IMAGE_SIZE[0])
    height = sensor.attributes.get("image_size_y", _CARLA_IMAGE_SIZE[1])
    if not (_DIGITS.fullmatch(width) and _DIGITS.fullmatch(height)):
        return  # Not a size CARLA reads: left to CARLA.
    size = f"{width}x{height}"
    if not {"image_size_x", "image_size_y"} <= sensor.attributes.keys():
        size += " (CARLA's default 800x600 for what is left out)"
    given_width, given_height = options.get("width"), options.get("height")
    if given_width is None or given_height is None:
        raise HilsConfigError(
            f"{where}.url: format {given or expected} needs width and height, the "
            f"sensor's image_size_x and image_size_y {size}; write "
            f"width={width}&height={height}"
        )
    if not (_same_size(given_width, width) and _same_size(given_height, height)):
        raise HilsConfigError(
            f"{where}.url: width={given_width}&height={given_height} does not "
            f"match the sensor's image_size_x and image_size_y {size}; write "
            f"width={width}&height={height}"
        )


#: The codec options that name a file: a ``lidar:MODEL`` codec's profiles
#: and a Seyond sensor's own angle table.
_FILE_OPTIONS: Tuple[str, ...] = ("profiles", "angle_table")


def _close_to(value: float, target: float) -> bool:
    """Whether the number *value* is *target*, to a relative 1e-9; not when
    it is an integer too large for a float, which ``float()`` raises an
    OverflowError for."""
    try:
        return math.isclose(float(value), target, rel_tol=1e-9)
    except OverflowError:
        return False


def _codec_rpm(options: Dict[str, Any], sensor: SensorSpec, where: str) -> None:
    """Give a LiDAR device's codec the sensor's scan rate, or refuse one
    given that is not it: the codec dates the rays and paces each scan by
    its ``rpm`` (600 unless given) or, for a sensor that scans frames
    without rotating (Seyond, Cepton), its ``frame_rate``, while the bridge
    gathers scans by the sensor's ``rotation_frequency``; two rates would
    drop or overlap scans and stamp each ray at another time than it was
    measured at (#2872).  ``rpm`` is the sensor's
    (:func:`~.sensor_spec.lidar_rpm`) unless ``frame_rate`` is given, which
    must then be its ``rotation_frequency``: hilspy takes one of the two."""
    rpm = lidar_rpm(sensor.attributes, f"{where}.sensor.attributes")
    if "rpm" in options and "frame_rate" in options:
        raise HilsConfigError(
            f"{where}.options: rpm and frame_rate set the same scan rate; "
            "give at most one (frame_rate for a sensor that scans frames)"
        )
    key, want, unit = (
        ("frame_rate", rpm / 60.0, "frames a second")
        if "frame_rate" in options
        else ("rpm", rpm, "revolutions a minute")
    )
    given = options.get(key)
    if given is None and key == "rpm":
        options["rpm"] = rpm
        return
    if (
        isinstance(given, bool)
        or not isinstance(given, (int, float))
        # An integer too large for a float is no rate either (#2970).
        or not _close_to(given, want)
    ):
        raise HilsConfigError(
            f"{where}.options.{key}: the codec scans at the sensor's "
            f"rotation_frequency ({rpm / 60.0:g} Hz), {want:g} {unit}, "
            f"got {_shown(given)}; leave {key} out to take it from "
            "rotation_frequency"
        )


def parse_config(document: Any, base: Union[str, Path] = ".") -> HilsConfig:
    """The configuration *document* (a parsed YAML mapping) describes.

    Args:
        document: The parsed file.
        base: The directory relative files are resolved against.

    Raises:
        HilsConfigError: The document is not a configuration the bridge can run.
    """
    base = Path(base)
    root = _mapping(document, "configuration")
    _only(
        root,
        (
            "carla",
            "ego",
            "canvas",
            "clock",
            "runner",
            "commands",
            "devices",
            "lifecycle",
        ),
        "configuration",
    )
    carla = _mapping(root.get("carla"), "carla")
    _only(carla, ("host", "port", "timeout"), "carla")
    ego = _mapping(root.get("ego"), "ego")
    _only(ego, ("role_name", "wait"), "ego")
    clock = _text(_get(root, "clock", "simulation"), "clock")
    if clock not in CLOCKS:
        raise HilsConfigError(f"clock: {clock!r} is not one of {', '.join(CLOCKS)}")
    canvas: Optional[Path] = None
    # Only a missing key or null renders nothing: false or 0 is not text, and
    # "" is text that names no file (it would resolve to the directory) (#2134).
    if root.get("canvas") is not None:
        canvas_text = _text(root["canvas"], "canvas")
        if not canvas_text:
            raise HilsConfigError(
                'canvas: "" names no file; leave canvas out, or null, for none'
            )
        canvas = (base / _expanded(canvas_text, "canvas")).resolve()
    runner = _mapping(root.get("runner"), "runner")
    _only(runner, ("listen",), "runner")
    listen = runner.get("listen", f"0.0.0.0:{DEFAULT_PORT}")
    if listen is not None and not isinstance(listen, str):
        raise HilsConfigError(
            f"runner.listen: expected host:port text, got {_shown(listen)}; quote it "
            f'(listen: "0.0.0.0:{DEFAULT_PORT}"), or null for no run link'
        )
    # Only null turns the run link off (docs/hils.md): "" is text that names
    # no address, not a second way to say none (#2170).
    if listen is not None and not listen.strip():
        raise HilsConfigError(
            f"runner.listen: {listen!r} names no address; write host:port, or "
            "null for no run link"
        )
    listen = "" if listen is None else listen
    if listen:
        try:
            parse_address(listen)
        except ValueError as exc:
            raise HilsConfigError(
                f"runner.listen: {exc}; write host:port, or [host]:port for "
                f'an IPv6 address (listen: "[::]:{DEFAULT_PORT}")'
            ) from exc
    commands = _mapping(root.get("commands"), "commands")
    _only(commands, ("mode",), "commands")
    mode = _text(_get(commands, "mode", "control"), "commands.mode")
    if mode not in COMMAND_MODES:
        raise HilsConfigError(
            f"commands.mode: {mode!r} is not one of {', '.join(COMMAND_MODES)}"
        )
    devices_section = _mapping(root.get("devices"), "devices")
    if not devices_section:
        raise HilsConfigError("devices: the configuration names no device")
    devices = {
        k: _device(k, v, base, mode)
        for k, v in _keys(devices_section, "devices").items()
    }
    _one_device_a_camera(devices.values())
    host = _text(_get(carla, "host", "localhost"), "carla.host")
    if not host.strip():
        raise HilsConfigError(
            f"carla.host: {host!r} names no host; leave it out, or null, for "
            "localhost"
        )
    role_name = _text(_get(ego, "role_name", str(EGO_ROLE_NAME)), "ego.role_name")
    if not role_name.strip():
        raise HilsConfigError(
            f"ego.role_name: {role_name!r} names no actor; leave it out, or null, "
            f"for {str(EGO_ROLE_NAME)!r}"
        )
    return HilsConfig(
        devices=tuple(devices.values()),
        runner_listen=listen,
        command_mode=mode,
        lifecycle=_lifecycle(root.get("lifecycle"), devices),
        host=host,
        port=_port(_get(carla, "port", 2000), "carla.port"),
        timeout=_client_timeout(_get(carla, "timeout", 10.0), "carla.timeout"),
        role_name=role_name,
        ego_wait=_seconds(_get(ego, "wait", 120.0), "ego.wait", zero=True),
        canvas=canvas,
        clock=clock,
    )


def _one_device_a_camera(devices: Iterable[DeviceSpec]) -> None:
    """That no two ``v4l2://`` devices write to one device, which
    ``--setup`` refuses too (:func:`~.host_devices.host_devices`)."""
    owners: Dict[str, str] = {}
    for device in devices:
        try:
            path = v4l2_device_path(device.url)
        except ValueError:
            continue  # Not a URL: hilspy.open() refuses it.
        if path is None:
            continue
        if path in owners:
            raise HilsConfigError(
                f"devices.{device.name}.url: {path} is already "
                f"{owners[path]!r}'s; give each camera its own device"
            )
        owners[path] = device.name


def _loader() -> Any:
    """PyYAML's safe loader, marking each scalar node with whether the file
    gave it a tag (``tagged``): the node alone does not say (#3263).

    It also records where each mapping key was written (``key_marks``, by the
    mapping node's id, in the order of its pairs): a key given as an alias
    (``*k``) is its anchor's node, whose mark is the anchor's (#3343).
    """
    import yaml  # noqa: PLC0415

    class _Loader(yaml.SafeLoader):  # type: ignore[misc]
        key_marks: Dict[int, List[Any]]

        def compose_node(self, parent: Any, index: Any) -> Any:
            mark = self.peek_event().start_mark
            node = super().compose_node(parent, index)
            if index is None and isinstance(parent, yaml.MappingNode):
                self.__dict__.setdefault("key_marks", {}).setdefault(
                    id(parent), []
                ).append(mark)
            return node

        def compose_scalar_node(self, anchor: Any) -> Any:
            tag = self.peek_event().tag
            node = super().compose_scalar_node(anchor)
            setattr(node, "tagged", tag is not None)  # noqa: B010 - not a declared field
            return node

    return _Loader


def _expanded(text: Union[str, Path], where: str) -> Path:
    """*text* as a path with ``~`` expanded, or a :class:`HilsConfigError`
    naming *where* when it names a user there is none of (#3908)."""
    try:
        return Path(text).expanduser()
    except RuntimeError as exc:  # no such user, or no home directory
        raise HilsConfigError(f"{where}: cannot expand {str(text)!r} ({exc})") from exc


def load_config(path: Union[str, Path]) -> HilsConfig:
    """The configuration in the YAML file *path*.

    Raises:
        HilsConfigError: The file is missing, unreadable, not UTF-8 text, or
            not a configuration.
    """
    import yaml  # noqa: PLC0415

    path = _expanded(path, "configuration")
    try:
        # is_file() too: before Python 3.14 it lets a PermissionError through.
        if not path.is_file():
            raise HilsConfigError(f"{path} is not a file")
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise HilsConfigError(f"{path}: not UTF-8 text ({exc})") from exc
    except OSError as exc:
        raise HilsConfigError(f"{path}: cannot be read ({exc})") from exc
    loader = _loader()(text)
    try:
        node = loader.get_single_node()
        if node is not None:
            _refuse_repeated_keys(node, path, loader)
            _refuse_yaml11_scalars(node, path)
        document = None if node is None else loader.construct_document(node)
    except HilsConfigError:
        raise
    except yaml.YAMLError as exc:
        raise HilsConfigError(f"{path}: {exc}") from exc
    except ValueError as exc:
        # PyYAML's int constructor: an integer of more digits than Python
        # turns from text (sys.get_int_max_str_digits()).
        raise HilsConfigError(f"{path}: {exc}") from exc
    except RecursionError as exc:
        # PyYAML's composer, _refuse_repeated_keys() and
        # _refuse_yaml11_scalars() recurse once a level (#2970).
        raise HilsConfigError(f"{path}: nested too deep to read") from exc
    finally:
        loader.dispose()
    return parse_config(document, path.resolve().parent)


#: The tag of a ``<<`` merge key: no key of the mapping it sits in, so not one
#: a repeat is looked for among (as in :mod:`..authoring.persistence`).
_YAML_MERGE = "tag:yaml.org,2002:merge"


def _refuse_repeated_keys(node: Any, file: Path, loader: Any) -> None:
    """Refuse a mapping under *node* that gives a key twice, naming the key,
    its place in the configuration, the file and both lines (#3343).

    PyYAML keeps the last of two repeated keys without a word: a second
    ``port:`` replaced the first, and a device block copied under the same
    name dropped the first device and its streams.  Each mapping's own keys
    are compared before its ``<<`` merges are applied, after which a merged
    key and the one overriding it legitimately sit side by side -- as
    :class:`~..authoring.persistence.DocumentLoader` does (#2771).  Keys are
    compared as YAML reads them (*loader* constructs them), so ``1`` and
    ``0x1`` are one key, and so are an anchored key and its alias (``*k``),
    which is the very same node: where each was written is *loader*'s
    ``key_marks``.
    """
    import yaml  # noqa: PLC0415

    seen: set[int] = set()
    key_marks: Dict[int, List[Any]] = getattr(loader, "key_marks", {})

    def at(mark: Any) -> str:
        return f"{mark.line + 1}:{mark.column + 1}"

    def check(mapping: Any, where: str) -> None:
        marks = key_marks.get(id(mapping), [])
        keys: Dict[Any, Tuple[Any, Any]] = {}
        for index, (key_node, _) in enumerate(mapping.value):
            if not isinstance(key_node, yaml.ScalarNode) or key_node.tag == _YAML_MERGE:
                continue
            mark = marks[index] if index < len(marks) else key_node.start_mark
            key = loader.construct_object(key_node)
            try:
                repeated = key in keys
            except TypeError:  # unhashable; the constructor says so
                continue
            if not repeated:
                keys[key] = (key_node, mark)
                continue
            first, first_mark = keys[key]
            text = key_node.value
            place = f"{where}.{text}" if where else text
            same = "" if first.value == text else f" (the same as {first.value!r})"
            raise HilsConfigError(
                f"{file}:{at(mark)}: {place}: the key {text!r}{same} is given "
                f"twice, at {at(first_mark)} and at {at(mark)}; give it once"
            )

    def walk(item: Any, where: str) -> None:
        if id(item) in seen:  # an alias
            return
        seen.add(id(item))
        if isinstance(item, yaml.SequenceNode):
            for index, child in enumerate(item.value):
                walk(child, f"{where}[{index}]")
        elif isinstance(item, yaml.MappingNode):
            check(item, where)
            for key, child in item.value:
                if isinstance(key, yaml.ScalarNode):
                    walk(child, f"{where}.{key.value}" if where else key.value)
                else:
                    walk(key, where)
                    walk(child, where)

    walk(node, "")


def _refuse_yaml11_scalars(node: Any, file: Path) -> None:
    """Refuse the plain scalars under *node* that YAML 1.1 reads as something
    other than what they look like (:func:`.yaml11.yaml11_reading`), naming each one's
    place in the configuration and the file.

    ``yaml.safe_load`` is YAML 1.1: unquoted, ``Gear: Off`` is ``False`` and
    ``data: 0102`` is 66, in a field value or a codec option as much as in a
    name, and nothing after loading can tell ``66`` from ``0102``.
    """
    import yaml  # noqa: PLC0415

    seen: set[int] = set()

    def check(scalar: Any, where: str) -> None:
        if scalar.style is not None:  # quoted, a block scalar, or flow text
            return
        if scalar.tag == _YAML_STR and _tagged(scalar):
            return  # `!!str 1e-3`: text, as written (#3263)
        reading = _yaml11_reading(scalar.tag, scalar.value)
        if reading is not None:
            mark = scalar.start_mark
            raise HilsConfigError(
                f"{file}:{mark.line + 1}:{mark.column + 1}: {where or 'configuration'}: "
                f"unquoted, YAML reads {scalar.value} as {reading}, or quote it "
                f'("{scalar.value}") if it is text'
            )

    def walk(item: Any, where: str) -> None:
        if id(item) in seen:  # an alias
            return
        seen.add(id(item))
        if isinstance(item, yaml.ScalarNode):
            check(item, where)
        elif isinstance(item, yaml.SequenceNode):
            for index, child in enumerate(item.value):
                walk(child, f"{where}[{index}]")
        elif isinstance(item, yaml.MappingNode):
            for key, child in item.value:
                if isinstance(key, yaml.ScalarNode):
                    check(key, f"{where}: key" if where else "key")
                    walk(child, f"{where}.{key.value}" if where else key.value)
                else:
                    walk(key, where)
                    walk(child, where)

    walk(node, "")


def _tagged(scalar: Any) -> bool:
    """Whether the plain *scalar* was given its tag in the file (``!!str``,
    ``!``), rather than resolved from its text: what :func:`_loader`'s
    loader saw."""
    return bool(getattr(scalar, "tagged", False))
