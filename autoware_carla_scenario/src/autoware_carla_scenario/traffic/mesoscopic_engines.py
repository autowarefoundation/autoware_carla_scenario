"""Mesoscopic engines, addressable by name.

The model a backend's far traffic runs in (:mod:`.fidelity`) is chosen by
``traffic.options.mesoscopic.engine``.  SUMO's own mesoscopic simulation
(``sumo``) is only the engine selected by default; the in-process queue model
(``queue``) is another, and a package may add its own -- registering it at
import time and advertising the entry point::

    [project.entry-points."autoware_carla_scenario.mesoscopic_engines"]
    my_engine = "my_package:register_mesoscopic_engine"

after which ``traffic.options.mesoscopic.engine=my_engine`` selects it exactly
as a built-in name does, under every backend that simulates far traffic
mesoscopically (``sumo`` and ``hybrid``).

An engine is a factory taking a :class:`MesoscopicEngineRequest` -- the roads,
the options, and what the backend has to offer (SUMO's network, its signals, a
junction gate) -- and returning a :class:`MesoscopicModel`: the interface of
the queue model (:class:`~.mesoscopic.MesoscopicTraffic`), which the backends
move a vehicle in and out of the same way whichever engine holds it.

Like :mod:`.registry`, the module is free of heavy imports: the built-in
engines import their own module when one is built.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterator,
    Mapping,
    Optional,
    Protocol,
    Sequence,
)

from .base import TrafficBackendError

if TYPE_CHECKING:
    from .fidelity import MesoscopicConfig
    from .mesoscopic import MesoLink, MesoVehicle

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MESOSCOPIC_ENGINE",
    "MESOSCOPIC_ENGINE_ENTRY_POINT_GROUP",
    "MesoscopicEngine",
    "MesoscopicEngineFactory",
    "MesoscopicEngineRequest",
    "MesoscopicModel",
    "available_mesoscopic_engines",
    "build_mesoscopic_engine",
    "get_mesoscopic_engine",
    "load_mesoscopic_engine_plugins",
    "mesoscopic_engine_needs_sumo",
    "register_mesoscopic_engine",
    "unregister_mesoscopic_engine",
]

#: Entry-point group third-party packages advertise an engine through.
MESOSCOPIC_ENGINE_ENTRY_POINT_GROUP = "autoware_carla_scenario.mesoscopic_engines"

#: The engine a run's far traffic runs in unless it names another: SUMO's own
#: mesoscopic simulation.
DEFAULT_MESOSCOPIC_ENGINE = "sumo"


class MesoscopicModel(Protocol):
    """What a backend asks of the model its far traffic runs in.

    The queue model's interface (:class:`~.mesoscopic.MesoscopicTraffic`, whose
    methods document each): a vehicle is added on a road at an offset with a
    route, is stepped along it, is told a speed or a route, is asked where it
    is, and is removed when it becomes microscopic again.  Times are the
    backend's simulated seconds; places are on the roads of
    :attr:`MesoscopicEngineRequest.links`.
    """

    def __contains__(self, vehicle_id: str) -> bool: ...

    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[str]: ...

    def has_link(self, link_id: str) -> bool: ...

    def link(self, link_id: str) -> "MesoLink": ...

    def vehicle(self, vehicle_id: str) -> "MesoVehicle": ...

    def add(
        self,
        vehicle_id: str,
        route: Sequence[str],
        *,
        now: float,
        offset_m: float = 0.0,
        max_speed: float = math.inf,
        length: float = 5.0,
        type_id: str = "",
        speed_cap: Optional[float] = None,
    ) -> "MesoVehicle": ...

    def remove(self, vehicle_id: str) -> "Optional[MesoVehicle]": ...

    def clear(self) -> None: ...

    def close(self) -> None: ...

    def set_speed_cap(
        self, vehicle_id: str, speed: Optional[float], now: float
    ) -> None: ...

    def set_max_speed(self, vehicle_id: str, speed: float, now: float) -> None: ...

    def set_route(self, vehicle_id: str, route: Sequence[str]) -> None: ...

    def position(self, vehicle_id: str, now: float) -> tuple[str, float]: ...

    def speed(self, vehicle_id: str, now: float) -> float: ...

    def step(self, now: float) -> "list[MesoVehicle]": ...


@dataclass
class MesoscopicEngineRequest:
    """What a backend hands an engine to build its model from.

    Attributes:
        config: The run's ``traffic.options.mesoscopic``: its radii, and the
            options an engine may read (``headway_s``, ``jam_spacing_m``,
            ``junction_control``, ``segment_length_m``).
        links: The roads a car may drive, by id: where the model's vehicles
            are.
        net_file: The SUMO network the roads are read from.
        binary: The SUMO executable, for an engine registered with
            ``needs_sumo=True``; empty for one that is not.
        step_length: Simulated seconds a backend tick advances.
        seed: The run's seed.
        log_file: Where an engine that logs writes its log; its directory
            may not exist yet.
        signal_states: The run's signal states, ``{tls id: state}``, when the
            backend has them (the ``sumo`` backend's); ``None`` otherwise.
        gate: Whether a vehicle may move from one road to the next now,
            ``gate(from_link, to_link)``, when the backend can tell (the
            ``sumo`` backend's red lights); ``None`` otherwise.
        additional_files: SUMO additional files the backend loads (its vehicle
            types), so a vehicle keeps its type.
    """

    config: "MesoscopicConfig"
    links: "Mapping[str, MesoLink]"
    net_file: Path
    binary: str = ""
    step_length: float = 0.05
    seed: int = 0
    log_file: Optional[Path] = None
    signal_states: Optional[Callable[[], Mapping[str, str]]] = None
    gate: Optional[Callable[[str, str], bool]] = None
    additional_files: Sequence[str] = field(default_factory=tuple)


#: Builds an engine's model for a request.
MesoscopicEngineFactory = Callable[[MesoscopicEngineRequest], MesoscopicModel]


@dataclass(frozen=True)
class MesoscopicEngine:
    """A registered engine: how to build it, and what it needs.

    Attributes:
        name: The name ``traffic.options.mesoscopic.engine`` selects it by.
        factory: Builds its model.
        needs_sumo: Whether it runs a SUMO executable (the request's
            ``binary``): a backend looks SUMO's installation up only then.
    """

    name: str
    factory: MesoscopicEngineFactory
    needs_sumo: bool = False


_ENGINES: dict[str, MesoscopicEngine] = {}

#: Whether the entry-point walk has already run in this process.
_plugins_loaded = False
#: Whether the walk is running right now, on the thread holding the lock.
_plugins_loading = False


def register_mesoscopic_engine(
    name: str, factory: MesoscopicEngineFactory, *, needs_sumo: bool = False
) -> None:
    """Make *factory* selectable as ``traffic.options.mesoscopic.engine=<name>``.

    Re-registering a name replaces it -- a package may override a built-in
    engine, ``sumo`` included; :func:`load_mesoscopic_engine_plugins` still
    logs a warning naming the plugin that did.

    Args:
        name: The name the config selects this engine by.
        factory: Callable taking a :class:`MesoscopicEngineRequest` and
            returning a :class:`MesoscopicModel`.
        needs_sumo: Whether the engine runs a SUMO executable, which the
            backend then looks up and passes as the request's ``binary``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"a mesoscopic engine's name must be a text (got {name!r})")
    _ENGINES[name] = MesoscopicEngine(name, factory, needs_sumo)


def unregister_mesoscopic_engine(name: str) -> None:
    """Forget the engine registered under *name*, if any (for tests)."""
    _ENGINES.pop(name, None)


def available_mesoscopic_engines() -> list[str]:
    """Every registered engine's name, sorted; installed packages' included."""
    load_mesoscopic_engine_plugins()
    return sorted(_ENGINES)


def get_mesoscopic_engine(name: str, key: str = "") -> MesoscopicEngine:
    """The engine registered under *name*.

    Args:
        name: The engine's name.
        key: The option it was read from, which the error names
            (``traffic.options.mesoscopic.engine``); empty for none.

    Raises:
        ValueError: If no engine answers to *name*.  The message lists what is
            registered.
    """
    load_mesoscopic_engine_plugins()
    try:
        return _ENGINES[name]
    except (KeyError, TypeError):
        what = f"{key} must be one of" if key else "Unknown mesoscopic engine; one of"
        raise ValueError(
            f"{what} {', '.join(_registered_order())} (got {name!r}). "
            "An engine from another package has to be installed and advertised "
            f"through the {MESOSCOPIC_ENGINE_ENTRY_POINT_GROUP!r} entry-point group."
        ) from None


def mesoscopic_engine_needs_sumo(name: str) -> bool:
    """Whether the engine *name* runs a SUMO executable (``False`` for an
    unknown one: building it says why)."""
    load_mesoscopic_engine_plugins()
    engine = _ENGINES.get(name)
    return engine is not None and engine.needs_sumo


def build_mesoscopic_engine(request: MesoscopicEngineRequest) -> MesoscopicModel:
    """The model of the engine *request*'s config names, built for *request*.

    Raises:
        ValueError: The engine is not registered.
        TrafficBackendError: The engine did not start (a SUMO that would not
            start, say).
    """
    from .fidelity import MESOSCOPIC_KEY  # noqa: PLC0415

    name = request.config.engine
    engine = get_mesoscopic_engine(name, f"{MESOSCOPIC_KEY}.engine")
    try:
        return engine.factory(request)
    except TrafficBackendError:
        raise
    except (OSError, RuntimeError) as exc:
        raise TrafficBackendError(
            f"the mesoscopic engine {name!r} did not start: {exc}"
        ) from exc


def _registered_order() -> list[str]:
    """The registered names, the default first, then the rest sorted."""
    names = sorted(_ENGINES)
    if DEFAULT_MESOSCOPIC_ENGINE in _ENGINES:
        names.remove(DEFAULT_MESOSCOPIC_ENGINE)
        names.insert(0, DEFAULT_MESOSCOPIC_ENGINE)
    return names


def load_mesoscopic_engine_plugins() -> None:
    """Import every package advertising a mesoscopic engine entry point.

    Idempotent and thread-safe, under the lock the scenario and traffic
    backend plugins load under, as
    :func:`~autoware_carla_scenario.traffic.registry.load_traffic_backend_plugins`
    is.  A plugin that replaces an engine registered before it (a built-in) is
    logged as a warning.
    """
    global _plugins_loaded, _plugins_loading
    if _plugins_loaded:
        return

    from ..registry import _PLUGIN_LOAD_LOCK, load_entry_point_plugins  # noqa: PLC0415

    with _PLUGIN_LOAD_LOCK:
        if _plugins_loaded or _plugins_loading:
            return
        _plugins_loading = True
        try:
            load_entry_point_plugins(
                MESOSCOPIC_ENGINE_ENTRY_POINT_GROUP,
                "mesoscopic engine",
                snapshot=lambda: dict(_ENGINES),
                override_intended=True,
            )
        finally:
            _plugins_loaded = True
            _plugins_loading = False


# ---------------------------------------------------------------------------
# The built-in engines
# ---------------------------------------------------------------------------


def _build_sumo(request: MesoscopicEngineRequest) -> MesoscopicModel:
    """SUMO's own mesoscopic simulation: a second SUMO with ``--mesosim``,
    its signals copied from *request*'s under ``junction_control``."""
    from .sumo.mesosim import SumoMesoscopicTraffic  # noqa: PLC0415

    config = request.config
    try:
        return SumoMesoscopicTraffic(
            request.links,
            net_file=request.net_file,
            binary=request.binary,
            step_length=request.step_length,
            seed=request.seed,
            segment_length_m=config.segment_length_m,
            junction_control=config.junction_control,
            signal_states=request.signal_states,
            additional_files=request.additional_files,
            log_file=request.log_file,
        )
    except (OSError, RuntimeError) as exc:
        raise TrafficBackendError(
            f"SUMO's mesoscopic simulation did not start: {exc}"
        ) from exc


def _build_queue(request: MesoscopicEngineRequest) -> MesoscopicModel:
    """The in-process queue model of :mod:`.mesoscopic`, *request*'s gate
    holding it at junctions under ``junction_control``."""
    from .mesoscopic import MesoscopicTraffic  # noqa: PLC0415

    config = request.config
    return MesoscopicTraffic(
        request.links,
        headway_s=config.headway_s,
        jam_spacing_m=config.jam_spacing_m,
        gate=request.gate if config.junction_control else None,
    )


register_mesoscopic_engine("sumo", _build_sumo, needs_sumo=True)
register_mesoscopic_engine("queue", _build_queue)
