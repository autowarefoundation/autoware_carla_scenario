"""Read the bounds of what other road users may do from ACS scenario documents,
as stl_driver's ``road_users`` settings, or refuse
(`autoware_carla_scenario.authoring.road_user_bounds`).

A document is refused unless, for every kind of road user it places, its
parameters give a lateral bound and a braking bound, named as the settings
are (``<kind>_lateral_speed_max_mps`` ...: `autoware_carla_scenario.authoring.road_user_bounds`).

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
from autoware_carla_scenario.authoring.road_user_bounds import bounds_of_document


def bounds_of(path: str) -> dict[str, Any]:
    with open(path) as f:
        doc = yaml.safe_load(f)
    return {"document": path, **bounds_of_document(doc)}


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
