"""scenario_simulator_v2 scenarios, read and converted into scenario documents.

:func:`convert` reads a scenario `scenario_simulator_v2
<https://github.com/tier4/scenario_simulator_v2>`_'s ``scenario_test_runner``
runs -- TIER IV scenario format 2.0 (OpenSCENARIO as YAML, with
``ScenarioModifiers``) or OpenSCENARIO XML, a ``ParameterValueDistribution``
among them -- into :class:`~autoware_carla_scenario.authoring.models.ScenarioDocument`
documents, which ``scenario-document`` validates and exports as scenario
packages and the Scenario Editor edits (``scenario-document import-ssv2``;
``docs/ssv2.md``).  Pure Python over the framework's own Lanelet2 binding, so
the editor runs the same code in the browser (:mod:`.editor`: its import,
on a map it keeps between imports).
"""

from .convert import (
    DEFAULT_TIMEOUT_S,
    Conversion,
    Diagnostic,
    LoadedMap,
    MapFiles,
    convert,
    convert_source,
    convert_text,
    map_from_logic_file,
)
from .tree import Packages, SourceScenario, Ssv2Error, read_file, read_text

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "Conversion",
    "Diagnostic",
    "LoadedMap",
    "MapFiles",
    "Packages",
    "SourceScenario",
    "Ssv2Error",
    "convert",
    "convert_source",
    "convert_text",
    "map_from_logic_file",
    "read_file",
    "read_text",
]
