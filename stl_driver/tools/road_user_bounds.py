"""Read the bounds of what other road users may do from ACS scenario documents,
as stl_driver's ``road_users`` settings, or refuse.

The driver keeps a fallback safe from every planned state against the worst
other road users may do within the scenario's ranges (RSS; ``docs/RULES.md``,
``collision_free`` and ``safe_headway``). Those are the scenario's -- its
specification's ODD, overridden where the document gives a value -- not the
driver's, and none is invented here: a document is refused unless, for every
kind of road user it places, it gives a lateral bound and a braking bound.
The parameters are named as the settings are:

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

    python tools/road_user_bounds.py DOC.scenario.yaml ...

prints, per document, the ``road_users`` settings or what is missing, and
exits 1 if any document lacks a bound; ``--json`` writes the whole table.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any

import yaml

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


def _entity_kinds(entity: dict[str, Any]) -> set[str]:
    kind = entity.get("kind")
    if isinstance(kind, dict):
        return {c.get("kind") for c in kind.get("choices", []) if isinstance(c, dict)}
    return {kind} if isinstance(kind, str) else set()


def _road_user_kind(kind: str, entity: dict[str, Any]) -> str | None:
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


def bounds_of(path: str) -> dict[str, Any]:
    with open(path) as f:
        doc = yaml.safe_load(f)
    parameters = {p["name"]: p for p in doc.get("parameters", []) or []}
    kinds: dict[str, list[str]] = {}
    for entity in doc.get("entities", []) or []:
        for kind in _entity_kinds(entity):
            road_user = _road_user_kind(kind, entity)
            if road_user is not None:
                kinds.setdefault(road_user, []).append(entity.get("id", "?"))
    settings: dict[str, float] = {}
    missing: list[str] = []
    for kind in sorted(kinds):
        for field, end in BOUNDS:
            p = parameters.get(f"{kind}_{field}")
            if p is not None and end in p:
                settings[f"{kind}_{field}"] = float(p[end])
        lateral = any(f"{kind}_{f}" in settings for f in LATERAL)
        if not lateral or f"{kind}_decel_max_mps2" not in settings:
            missing.append(kind)
    longitudinal = []
    for action in doc.get("actions", []) or []:
        decel = (action.get("params") or {}).get("max_deceleration_mps2")
        if decel is not None:
            longitudinal.append(
                {"action": action.get("id"), "actor": action.get("actor"), "decel_mps2": decel}
            )
    for name, p in parameters.items():
        if name.endswith("_acceleration_ms2"):
            longitudinal.append({"parameter": name, "min": p.get("min"), "max": p.get("max")})
    return {
        "document": path,
        "kinds": kinds,
        "road_users": settings,
        "missing": missing,
        "longitudinal": longitudinal,
    }


def _documents(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.scenario.yaml"), recursive=True))
        else:
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("documents", nargs="+", help="scenario documents, or directories")
    parser.add_argument("--json", help="write every document's bounds here")
    args = parser.parse_args(argv)
    rows = [bounds_of(p) for p in _documents(args.documents)]
    refused = [r for r in rows if r["missing"]]
    for r in rows:
        name = os.path.basename(r["document"])
        if r["missing"]:
            print(f"{name}: refused, no lateral or braking bound for {', '.join(r['missing'])}")
        else:
            print(f"{name}: road_users {json.dumps(r['road_users'])}")
    by_kind: dict[str, int] = {}
    for r in refused:
        for kind in r["missing"]:
            by_kind[kind] = by_kind.get(kind, 0) + 1
    print(
        f"{len(refused)} of {len(rows)} documents refused; documents lacking each kind: "
        + json.dumps(dict(sorted(by_kind.items())))
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"documents": rows, "lacking": by_kind}, f, indent=1)
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
