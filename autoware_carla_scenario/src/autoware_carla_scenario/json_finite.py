"""A value as strict JSON can hold it: every float that is not finite, null.

``json.dumps`` writes NaN and infinity as ``NaN`` and ``Infinity``, which are
not JSON: strict parsers (jq, ``JSON.parse``) refuse the whole document.  A
run's result holds them where a condition's details do (a TTC or a headway of
inf), and :meth:`~autoware_carla_scenario.conditions.ScenarioResult.to_json`
writes them as ``null`` instead; so does a batch's summary
(:func:`~autoware_carla_scenario.batch_report.write_batch_result_json`),
from the same :func:`finite_json` (#2762).

Free of imports of the package, so that any module can use it.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["finite_json"]


def finite_json(value: Any) -> Any:
    """*value* with every float that is not finite, at any depth (in a dict's
    values, a list's or a tuple's items), as ``None``; a tuple as a list, as
    JSON writes it.  Anything else is as it was."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value
