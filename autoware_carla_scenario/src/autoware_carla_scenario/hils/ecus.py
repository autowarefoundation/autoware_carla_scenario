"""Virtual ECUs: what an ``ecu://`` device of the HILS bridge reports.

hilspy's ``ecu://SYSTEM.json`` runs the logic of several ECUs -- FMUs (FMI
2.0 / 3.0), or state charts drawn in its studio -- on the buses of a system
file.  On such a device the bridge takes an **ECU for a message**: named after
the ECU, its fields are the variables of the ECU's FMU.  A ``send`` sets its
inputs and parameters, and an input, a ``wait`` or a run's watch reads any of
its variables, its active state (``state``) included.

hilspy reports only the variables that changed (``ecu.values``), so
:class:`EcuTrace` keeps every ECU's newest values.  It also logs what the
FMUs log -- a state chart's transitions -- and can record the whole trace
(:attr:`EcuTrace.record`), which hilspy's studio opens.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional

from .config import DeviceSpec, ecu_system_path

logger = logging.getLogger(__name__)

__all__ = ["EcuTrace", "is_simulated"]

#: The transports that carry simulated traffic only, on the bridge's clock.
_SIMULATED_SCHEMES = ("mem", "ecu")


class EcuTrace:
    """The newest state of the ECUs of one ``ecu://`` device.

    Args:
        device: The device's name, for the log.
        record: Called with each message hilspy reports, if any.
    """

    def __init__(
        self, device: str, record: Optional[Callable[[Any], None]] = None
    ) -> None:
        self._device = device
        self._record = record
        self._lock = threading.Lock()
        self._values: Dict[str, Dict[str, Any]] = {}
        self._variables: Dict[str, FrozenSet[str]] = {}
        #: The ECUs whose FMU failed: they no longer run.
        self._failed: Dict[str, str] = {}

    def take(self, message: Any) -> Optional[str]:
        """Take a *message* of the device; the ECU whose values it changed."""
        if self._record is not None:
            self._record(message)
        name, fields = message.name, message.fields
        ecu = str(fields.get("ecu", ""))
        if name == "ecu.values":
            with self._lock:
                self._values.setdefault(ecu, {}).update(fields["values"])
            return ecu
        if name == "ecu.info":
            with self._lock:
                self._variables[ecu] = frozenset(
                    str(v["name"]) for v in fields["variables"]
                )
        elif name == "ecu.log":
            level = logging.INFO if fields.get("status") == "OK" else logging.WARNING
            logger.log(level, "%s: %s: %s", self._device, ecu, fields.get("message"))
        elif name == "ecu.error":
            text = str(fields.get("message"))
            with self._lock:
                self._failed[ecu] = text
            logger.error("%s: %s stopped: %s", self._device, ecu, text)
        elif name == "ecu.overrun":
            logger.warning(
                "%s: the ECUs lag the wall clock by %s s",
                self._device,
                fields.get("late"),
            )
        return None

    @property
    def names(self) -> List[str]:
        """The ECUs, sorted."""
        with self._lock:
            return sorted(self._variables)

    def running(self, ecu: str) -> bool:
        """Whether *ecu* is there and its FMU has not failed."""
        with self._lock:
            return ecu in self._values and ecu not in self._failed

    def values(self, ecu: str) -> Optional[Dict[str, Any]]:
        """Every variable of *ecu* now; ``None`` for an ECU there is none of."""
        with self._lock:
            values = self._values.get(ecu)
            return None if values is None else dict(values)

    def refusal(self, ecu: str, variables: Iterable[str] = ()) -> Optional[str]:
        """Why *variables* of *ecu* cannot be read -- no such ECU, or no such
        variable -- or ``None``."""
        with self._lock:
            known = self._variables.get(ecu)
            if known is None:
                return (
                    f"no ECU {ecu!r}; the ECUs are {', '.join(sorted(self._variables))}"
                )
        missing = sorted(set(variables) - known)
        if missing:
            return (
                f"ECU {ecu!r} has no variable {', '.join(missing)}; "
                f"its variables are {', '.join(sorted(known))}"
            )
        return None


def _scheme(url: str) -> str:
    return url.partition("://")[0].lower()


def is_simulated(device: DeviceSpec) -> bool:
    """Whether nothing on *device* runs in real time: a ``mem://`` channel, or
    virtual ECUs whose buses all are.  A device in doubt is not."""
    if _scheme(device.url) not in _SIMULATED_SCHEMES:
        return False
    if not device.is_ecus:
        return True
    try:
        system = json.loads(Path(ecu_system_path(device.url)).read_text("utf-8"))
        buses: Mapping[str, Mapping[str, Any]] = system.get("buses") or {}
        return all(_scheme(str(bus["url"])) == "mem" for bus in buses.values())
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return False  # hilspy.open() says what is wrong with it.
