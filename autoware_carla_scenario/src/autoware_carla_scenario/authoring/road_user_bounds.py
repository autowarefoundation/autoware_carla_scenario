"""The bounds of what other road users may do, as a scenario document gives
them: the STL driver's ``road_users`` settings (``stl_driver.config.RoadUsers``),
or what is missing.

The driver keeps a fallback safe from every planned state against the worst
other road users may do within the scenario's ranges (RSS; ``docs/RULES.md``,
``collision_free`` and ``safe_headway`` in ``stl_driver/docs/RULES.md``). Those are the scenario's -- its
specification's ODD, overridden where the document gives a value -- not the
driver's, and none is invented here: for every kind of road user a document
places, it gives a lateral bound and a braking bound, or that kind is
``missing``. The document's parameters are named as the settings are:

    <kind>_lateral_speed_max_mps    (its max is the bound)  } one of these
    <kind>_lateral_accel_max_mps2   (its max is the bound)  }
    <kind>_lateral_decel_mps2       (its min is the bound; may be left out)
    <kind>_accel_max_mps2           (its max is the bound; may be left out)
    <kind>_decel_max_mps2           (its max is the bound)

with ``<kind>`` one of ``vehicle``, ``bicycle``, ``motorcycle``,
``pedestrian`` (the kinds the driver tells apart). Beside that, the
longitudinal values a document gives for one actor -- an action's
``max_deceleration_mps2`` and a parameter ending ``_acceleration_ms2`` -- are
listed: what overrides the ODD's for that actor.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BOUNDS",
    "BOUND_PARAMETERS",
    "EGO_DECEL_PARAMETER",
    "EGO_PACE_DECEL_PARAMETER",
    "EGO_ACCEL_PARAMETER",
    "EGO_PACE_ACCEL_PARAMETER",
    "KINDS",
    "LATERAL",
    "bounds_of_document",
    "road_user_kind",
]

#: The kinds of road user the driver tells apart (``core/src/road_users.rs``).
KINDS = ("vehicle", "bicycle", "motorcycle", "pedestrian")
#: Document entity kinds that are not road users the bounds are asked for.
NOT_ROAD_USERS = {"ego", "prop", "static", "misc", "obstacle"}
#: Each setting of a kind, and the end of a parameter's range that bounds it.
BOUNDS = (
    ("lateral_speed_max_mps", "max"),
    ("lateral_accel_max_mps2", "max"),
    ("lateral_decel_mps2", "min"),
    ("accel_max_mps2", "max"),
    ("decel_max_mps2", "max"),
)
#: The settings one of which bounds a kind's sideways motion.
LATERAL = ("lateral_speed_max_mps", "lateral_accel_max_mps2")
#: Every parameter name the driver reads a bound from: a parameter so named
#: is read, though no expression reads it.
#: The parameter whose max is the hardest the ego plans to brake: the
#: driver's ``limits.max_decel_mps2`` (its comfort bound), where a document
#: gives one -- an ego standing in for a stack that brakes no harder.
EGO_DECEL_PARAMETER = "ego_decel_max_mps2"
#: The parameter whose value is how hard the ego brakes for an ordinary
#: slow-down (to a stop, a lower limit ahead): the driver's
#: ``limits.pace_decel_mps2``, where a document gives one.
EGO_PACE_DECEL_PARAMETER = "ego_pace_decel_mps2"
#: The parameter whose max is the hardest the ego plans to accelerate: the
#: driver's ``limits.max_accel_mps2``, where a document gives one.
EGO_ACCEL_PARAMETER = "ego_accel_max_mps2"
#: The parameter whose value is how hard the ego accelerates to its pace
#: (pulling away, back up to a limit): the driver's
#: ``limits.pace_accel_mps2``, where a document gives one.
EGO_PACE_ACCEL_PARAMETER = "ego_pace_accel_mps2"
BOUND_PARAMETERS = frozenset(
    {f"{kind}_{field}" for kind in KINDS for field, _ in BOUNDS}
    | {
        EGO_DECEL_PARAMETER,
        EGO_PACE_DECEL_PARAMETER,
        EGO_ACCEL_PARAMETER,
        EGO_PACE_ACCEL_PARAMETER,
    }
)


def entity_kinds(entity: dict[str, Any]) -> set[str]:
    kind = entity.get("kind")
    if isinstance(kind, dict):
        choices = kind.get("choices", [])
        return {
            c["kind"]
            for c in choices
            if isinstance(c, dict) and isinstance(c.get("kind"), str)
        }
    return {kind} if isinstance(kind, str) else set()


def road_user_kind(kind: str, entity: dict[str, Any]) -> str | None:
    """The driver's kind for a document entity kind; ``None`` for one that is
    not a road user (a prop) and for one the driver cannot tell apart."""
    if kind in NOT_ROAD_USERS:
        return None
    if kind in ("pedestrian", "walker"):
        return "pedestrian"
    if kind in ("bicycle", "cyclist"):
        return "bicycle"
    if kind == "motorcycle":
        return "motorcycle"
    return "vehicle"


def bounds_of_document(doc: dict[str, Any]) -> dict[str, Any]:
    """The ``road_users`` settings a scenario document (as YAML loads it)
    gives, and what it lacks: ``kinds`` (the driver's kind -> the entities of
    it), ``road_users`` (setting -> value), ``missing`` (the kinds with no
    lateral or no braking bound; a session refuses a road user of one) and
    ``longitudinal`` (the values given for one actor).

    An entity whose ``enabled`` is ``false`` is not counted: it never spawns
    (:func:`~.compiler.compile_document` leaves it out); nor is an action so,
    or an action of such an entity, among ``longitudinal``.  An ``enabled``
    expression counts.  A ``replay_traffic`` action brings vehicles, and those
    other kinds the document gives a bound of: which ones its recording has is
    not read.  A bound whose end
    is missing or ``None`` (``max: null``) is absent."""
    parameters = {p["name"]: p for p in doc.get("parameters", []) or []}
    kinds: dict[str, list[str]] = {}
    disabled: set[Any] = set()
    for entity in doc.get("entities", []) or []:
        if entity.get("enabled") is False:
            # Left out of the run (compile_document): it never spawns.
            if entity.get("kind") != "ego":
                disabled.add(entity.get("id"))
            continue
        for kind in entity_kinds(entity):
            road_user = road_user_kind(kind, entity)
            if road_user is not None:
                kinds.setdefault(road_user, []).append(entity.get("id", "?"))
    for action in doc.get("actions", []) or []:
        if action.get("type") != "replay_traffic" or action.get("enabled") is False:
            continue
        # The recording's road users, which the document does not list: vehicles,
        # and whichever other kinds it gives a bound of.
        given = {k for k in KINDS if any(f"{k}_{f}" in parameters for f, _ in BOUNDS)}
        for kind in sorted(given | {"vehicle"}):
            kinds.setdefault(kind, []).append(action.get("id", "?"))
    settings: dict[str, float] = {}
    missing: list[str] = []
    for kind in sorted(kinds):
        for field, end in BOUNDS:
            p = parameters.get(f"{kind}_{field}")
            if p is not None and p.get(end) is not None:
                settings[f"{kind}_{field}"] = float(p[end])
        lateral = any(f"{kind}_{f}" in settings for f in LATERAL)
        if not lateral or f"{kind}_decel_max_mps2" not in settings:
            missing.append(kind)
    longitudinal = []
    for action in doc.get("actions", []) or []:
        if action.get("enabled") is False or action.get("actor") in disabled:
            # Not compiled; a braking action is an entity's, never the
            # environment's, so its actor is whose it is.
            continue
        decel = (action.get("params") or {}).get("max_deceleration_mps2")
        if decel is not None:
            longitudinal.append(
                {
                    "action": action.get("id"),
                    "actor": action.get("actor"),
                    "decel_mps2": decel,
                }
            )
    for name, p in parameters.items():
        if name.endswith("_acceleration_ms2"):
            longitudinal.append(
                {"parameter": name, "min": p.get("min"), "max": p.get("max")}
            )
    return {
        "kinds": kinds,
        "road_users": settings,
        "missing": missing,
        "longitudinal": longitudinal,
    }
