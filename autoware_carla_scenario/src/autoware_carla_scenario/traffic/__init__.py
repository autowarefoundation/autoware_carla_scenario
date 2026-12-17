"""traffic -- what drives the vehicles a scenario did not author.

The seam that lets a run's traffic come from somewhere other than CARLA's
TrafficManager: a microscopic traffic simulator, a replay, or nothing at all.

Selecting one is a name, the ``traffic`` config group's::

    uv run scenario traffic=none

-- the group sets ``traffic.backend`` and the backend's own
``traffic.options`` together.  ``traffic.backend=none`` alone keeps the
default group's ``traffic.options.port``, which a backend that takes no
``port`` (``none``, ``sumo``) refuses: give it the options it takes as well
(``traffic.backend=none '~traffic.options.port'``).

How its road users behave is
:class:`~autoware_carla_scenario.traffic.parameters.VehicleParameters`,
:class:`~autoware_carla_scenario.traffic.parameters.PedestrianParameters` and
:class:`~autoware_carla_scenario.traffic.parameters.BicycleParameters`,
types every backend reads, which refuse a field the selected backend cannot
honour::

    uv run scenario traffic=sumo traffic.vehicles.reaction_time_s=1.5
    uv run scenario traffic=sumo traffic.pedestrians.walking_speed_mps=1.2
    uv run scenario traffic=sumo traffic.bicycles.max_speed_mps=4.5

The seam has two halves: :class:`~autoware_carla_scenario.traffic.base.TrafficBackend`
is what a traffic model must provide, and
:class:`~autoware_carla_scenario.traffic.driven.BackendDriven` is what a vehicle
must offer for one to drive it -- the entities mix the latter in.

Implementing a backend is a subclass of
:class:`~autoware_carla_scenario.traffic.base.TrafficBackend` registered under a
name of its own -- from this package, or from any package that advertises the
``autoware_carla_scenario.traffic_backends`` entry point.

Built-in backends:

``traffic_manager``
    CARLA's TrafficManager.  The default, and what every scenario written before
    this seam existed gets.
``none``
    No traffic model at all: only the ego and whatever the scenario drives
    itself move.
``sumo``
    SUMO, co-simulated on the world's own road network (the ``sumo`` extra);
    see :mod:`autoware_carla_scenario.traffic.sumo`.
"""

from __future__ import annotations

from typing import Any, Mapping

from .base import (
    DrivenEntity,
    LaneChangeDirection,
    LaneChanging,
    SettingSpeed,
    NullTrafficBackend,
    SimulationFidelity,
    TrafficBackend,
    TrafficBackendError,
    TrafficBackendUnavailable,
    TrafficContext,
    TurnDirection,
    TurningAtJunctions,
    WalkedEntity,
)
from .config import TrafficConfig, TrafficManagerBackendConfig, TrafficParameters
from .parameters import (
    BICYCLE_PARAMETER_BACKENDS,
    PEDESTRIAN_PARAMETER_BACKENDS,
    VEHICLE_PARAMETER_BACKENDS,
    BicycleParameters,
    PedestrianParameters,
    Spread,
    TrafficParameterError,
    VehicleParameters,
)
from .driven import BackendDriven
from .traffic_manager import TrafficManagerBackend
from .registry import (
    TRAFFIC_BACKEND_ENTRY_POINT_GROUP,
    TrafficBackendFactory,
    available_backends,
    build_backend,
    get_backend_factory,
    load_traffic_backend_plugins,
    register_backend,
    unregister_backend,
)

__all__ = [
    "BackendDriven",
    "DrivenEntity",
    "LaneChangeDirection",
    "LaneChanging",
    "SettingSpeed",
    "NullTrafficBackend",
    "SimulationFidelity",
    "TrafficBackend",
    "TrafficBackendError",
    "TrafficBackendFactory",
    "TrafficBackendUnavailable",
    "TrafficConfig",
    "TrafficContext",
    "TrafficManagerBackend",
    "TrafficManagerBackendConfig",
    "TrafficParameterError",
    "TrafficParameters",
    "VehicleParameters",
    "PedestrianParameters",
    "BicycleParameters",
    "Spread",
    "VEHICLE_PARAMETER_BACKENDS",
    "PEDESTRIAN_PARAMETER_BACKENDS",
    "BICYCLE_PARAMETER_BACKENDS",
    "TurnDirection",
    "build_traffic_manager",
    "build_none",
    "build_sumo",
    "build_hybrid",
    "register_builtin_backends",
    "TurningAtJunctions",
    "WalkedEntity",
    "TRAFFIC_BACKEND_ENTRY_POINT_GROUP",
    "available_backends",
    "build_backend",
    "get_backend_factory",
    "load_traffic_backend_plugins",
    "register_backend",
    "unregister_backend",
]


def build_traffic_manager(options: Mapping[str, Any]) -> TrafficBackend:
    """Build the TrafficManager backend from its options mapping."""
    return TrafficManagerBackend(TrafficManagerBackendConfig.from_mapping(options))


def build_none(options: Mapping[str, Any]) -> TrafficBackend:
    """Build the no-traffic backend, which takes no options."""
    if options:
        raise ValueError(
            f"The 'none' traffic backend takes no options; got {sorted(options)}."
        )
    return NullTrafficBackend()


def build_sumo(options: Mapping[str, Any]) -> TrafficBackend:
    """Build the SUMO backend from its options mapping.

    SUMO itself is loaded when the backend prepares a run, so naming it costs
    nothing without the ``sumo`` extra installed.
    """
    from .sumo.backend import SumoTrafficBackend  # noqa: PLC0415
    from .sumo.config import SumoBackendConfig  # noqa: PLC0415

    return SumoTrafficBackend(SumoBackendConfig.from_mapping(options))


def build_hybrid(options: Mapping[str, Any]) -> TrafficBackend:
    """Build the hybrid backend -- the TrafficManager near the ego, a
    mesoscopic model far from it -- from its options mapping.

    Like :func:`build_sumo`, it imports SUMO's tools only when a run is
    prepared.
    """
    from .sumo.hybrid import HybridBackendConfig, HybridTrafficBackend  # noqa: PLC0415

    return HybridTrafficBackend(HybridBackendConfig.from_mapping(options))


def register_builtin_backends() -> None:
    """Register the backends this package ships.

    Called at import.  Public because a test that overrides a built-in needs a
    way to put it back, and reaching into the module for a private factory is a
    worse way to say that.
    """
    # Their configs read a null option themselves (utils.config.
    # null_as_default): the default for one that does not take null, a value
    # of its own for one that does (#2178).  `none` takes no options, so a
    # null placeholder is dropped before it can be refused.
    register_backend(
        "traffic_manager",
        build_traffic_manager,
        tm_port_option="port",
        takes_null_options=True,
    )
    register_backend("none", build_none)
    register_backend(
        "sumo", build_sumo, tm_port_option="tm_port", takes_null_options=True
    )
    register_backend(
        "hybrid", build_hybrid, tm_port_option="port", takes_null_options=True
    )


register_builtin_backends()
