"""Static check of a scenario with ty, before it runs (docs/typecheck.md).

A scenario is Python, and the runner executes it as Python; the check runs
`ty <https://github.com/astral-sh/ty>`_ on the scenario's own modules and on
a program that builds the scenario from its config the way the runner does,
and refuses a scenario with a type error::

    from autoware_carla_scenario.typecheck import typecheck_scenario

    result = typecheck_scenario(MyScenario, MyScenarioConfig, {"timeout_seconds": 10.0})
    assert result.ok, result.format()

The runner does this for every scenario registered with
:func:`~autoware_carla_scenario.register_scenario` (the ``typecheck`` config
key), and ``scenario-check`` does it without running anything.  The CARLA
API is checked against the annotations of `typesafe_carla
<https://github.com/hakuturu583/typesafe_carla>`_, the statically typed CARLA
client the framework runs on (``import typesafe_carla.carla as carla``).

:func:`typecheck_library` (``scenario-check --library``) checks the
framework's own source the same way.
"""

from .check import (
    Diagnostic,
    ScenarioTypeError,
    TypeCheckResult,
    ty_binary,
    typecheck_library,
    typecheck_odd,
    typecheck_scenario,
)
from .mode import TYPECHECK_MODES, TypecheckMode, check_odd, check_registered_scenario

__all__ = [
    "Diagnostic",
    "ScenarioTypeError",
    "TYPECHECK_MODES",
    "TypeCheckResult",
    "TypecheckMode",
    "check_odd",
    "check_registered_scenario",
    "ty_binary",
    "typecheck_library",
    "typecheck_odd",
    "typecheck_scenario",
]
