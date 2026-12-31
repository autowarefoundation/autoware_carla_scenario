"""``scenario-document import-ssv2``: a scenario_simulator_v2 scenario as
scenario documents, and optionally as exported scenario packages.

    scenario-document import-ssv2 scenario.yaml -o document.yaml \\
        --map-group nishishinjuku --lanelet2 data/nishishinjuku.osm
    scenario-document import-ssv2 scenario.yaml -o out/ --export packages/

What the conversion says about the scenario -- what it carried over
differently, what it left out -- is printed on standard error, one line each
(``docs/ssv2.md``).  It exits 1 when a document it wrote is one the
framework's validator refuses (nothing is exported then), or, with
``--strict``, when anything was left out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from .convert import Conversion, MapFiles, convert
from .tree import Packages, Ssv2Error


def add_parser(commands: Any) -> None:
    """Add ``import-ssv2`` to ``scenario-document``'s subcommands."""
    parser = commands.add_parser(
        "import-ssv2",
        help="convert a scenario_simulator_v2 scenario (TIER IV YAML or .xosc) "
        "into documents, and optionally export them as packages",
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "scenario",
        help="the scenario (.yaml / .xosc, or a ParameterValueDistribution .xosc)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="the document to write (.yaml), or a directory to write one <id>.yaml "
        "per document into (default: standard output, for one document)",
    )
    where = parser.add_argument_group("the map the documents run on")
    where.add_argument(
        "--map-group",
        default=None,
        help="a built-in map group (nishishinjuku, town10hd_opt, ...)",
    )
    where.add_argument(
        "--map-name", default=None, help="the map's CARLA name (with --map-group)"
    )
    where.add_argument(
        "--lanelet2",
        default=None,
        help="the Lanelet2 .osm the scenario's lane ids are on",
    )
    where.add_argument("--xodr", default=None, help="its OpenDRIVE counterpart")
    where.add_argument(
        "--map-directory", default=None, help="the framework's map.directory"
    )
    where.add_argument("--map-source", default=None, help="the framework's map.source")
    where.add_argument(
        "--package",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="where a ROS package the scenario names with $(find-pkg-share NAME) is "
        "(its share directory); others are looked up on AMENT_PREFIX_PATH",
    )
    where.add_argument(
        "--catalog",
        action="append",
        default=[],
        metavar="FILE",
        help="a catalog file the scenario's references may name",
    )
    how = parser.add_argument_group("the conversion")
    expand = how.add_mutually_exclusive_group()
    expand.add_argument(
        "--expand",
        dest="expand",
        action="store_const",
        const=True,
        default=None,
        help="one document per case of the scenario's variations, rather than a swept document",
    )
    expand.add_argument(
        "--no-expand",
        dest="expand",
        action="store_const",
        const=False,
        help="one document, even where its sweep cannot vary everything the variations do",
    )
    how.add_argument("--id", dest="scenario_id", default=None, help="the document's id")
    how.add_argument("--title", default=None, help="the document's title")
    how.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="the run's timeout, s (default: ssv2's 180)",
    )
    how.add_argument(
        "--ego-driver",
        choices=("autoware", "autopilot"),
        default=None,
        help="who drives the ego (default: Autoware where the scenario's ego is Autoware's)",
    )
    how.add_argument(
        "--vehicle-info",
        default=None,
        help="an Autoware vehicle_info.param.yaml: how an Autoware-driven ego turns "
        "(default: the scenario's axles)",
    )
    how.add_argument(
        "--vehicle-type",
        default=None,
        help="every other vehicle's blueprint (default: the one nearest its size)",
    )
    how.add_argument(
        "--pedestrian-type", default=None, help="every pedestrian's blueprint"
    )
    how.add_argument(
        "--strict", action="store_true", help="exit 1 when anything was left out"
    )
    how.add_argument(
        "-q", "--quiet", action="store_true", help="print warnings and errors only"
    )
    export = parser.add_argument_group("exporting")
    export.add_argument(
        "--export",
        default=None,
        metavar="DIR",
        help="export each document as a scenario package into DIR/<id>",
    )
    export.add_argument(
        "--dev-mode", action="store_true", help="as export's --dev-mode"
    )
    export.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="as export's --no-verify",
    )
    export.add_argument(
        "--no-tests",
        dest="run_tests",
        action="store_false",
        help="as export's --no-tests",
    )
    export.add_argument(
        "--force", action="store_true", help="replace what an earlier export left"
    )
    parser.set_defaults(handler=run)


def _packages(pairs: list[str]) -> Packages:
    explicit = {}
    for pair in pairs:
        name, sep, directory = pair.partition("=")
        if not sep or not name or not directory:
            raise SystemExit(f"Error: --package takes NAME=DIR, not {pair!r}")
        explicit[name] = Path(directory).expanduser().resolve()
    return Packages(explicit)


def run(args: argparse.Namespace) -> int:
    from ..authoring.persistence import dump_document_yaml  # noqa: PLC0415

    packages = _packages(args.package)
    map_files: Optional[MapFiles] = None
    if any(
        (args.map_group, args.lanelet2, args.xodr, args.map_directory, args.map_source)
    ):
        map_files = MapFiles(
            group=args.map_group,
            name=args.map_name,
            lanelet2=args.lanelet2,
            xodr=args.xodr,
            directory=args.map_directory,
            source=args.map_source,
        )
    options = {
        key: value
        for key, value in (
            ("scenario_id", args.scenario_id),
            ("title", args.title),
            ("timeout", args.timeout),
            ("ego_driver", args.ego_driver),
            ("vehicle_info", args.vehicle_info),
            ("vehicle_type", args.vehicle_type),
            ("pedestrian_type", args.pedestrian_type),
        )
        if value is not None
    }
    try:
        conversions = convert(
            args.scenario,
            map_files=map_files,
            packages=packages,
            catalog_files=args.catalog,
            expand=args.expand,
            **options,
        )
    except Ssv2Error as exc:
        print(f"Error: {args.scenario}: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    status = 0
    for conversion in conversions:
        for d in conversion.diagnostics:
            if args.quiet and d.severity == "info":
                continue
            print(f"{conversion.document.id}: {d}", file=sys.stderr)  # noqa: T201
        if _invalid(conversion):
            status = 1
        elif args.strict and conversion.errors:
            status = 1
    texts = [(c.document.id, dump_document_yaml(c.document)) for c in conversions]
    if args.output in (None, "-"):
        if len(texts) > 1:
            print(  # noqa: T201
                f"Error: the scenario converts to {len(texts)} documents: give -o a directory",
                file=sys.stderr,
            )
            return 1
        sys.stdout.write(texts[0][1])
    else:
        output = Path(args.output).expanduser()
        if output.suffix in (".yaml", ".yml") and len(texts) == 1:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(texts[0][1], encoding="utf-8")
            print(f"Wrote {output}", file=sys.stderr)  # noqa: T201
        else:
            output.mkdir(parents=True, exist_ok=True)
            for document_id, text in texts:
                path = output / f"{document_id}.yaml"
                path.write_text(text, encoding="utf-8")
                print(f"Wrote {path}", file=sys.stderr)  # noqa: T201
    if args.export:
        if status:
            print("Error: not exported: a document is not valid", file=sys.stderr)  # noqa: T201
            return status
        status = _export(conversions, Path(args.export).expanduser(), args)
    return status


def _invalid(conversion: Conversion) -> bool:
    return any(
        d.severity == "error" and d.path.startswith("document/")
        for d in conversion.diagnostics
    )


def _export(conversions: list[Conversion], root: Path, args: argparse.Namespace) -> int:
    from ..authoring.package_export import PackageExportError, export_package  # noqa: PLC0415

    for conversion in conversions:
        target = root / conversion.document.id
        try:
            result = export_package(
                conversion.document,
                target,
                force=args.force,
                dev_mode=args.dev_mode,
                verify=args.verify,
                run_tests=args.run_tests,
            )
        except PackageExportError as exc:
            print(
                f"Error: {conversion.document.id}: the export failed: {exc}",
                file=sys.stderr,
            )  # noqa: T201
            return 1
        for warning in result.warnings:
            print(f"warning: {conversion.document.id}: {warning}", file=sys.stderr)  # noqa: T201
        print(f"Exported {target}", file=sys.stderr)  # noqa: T201
    return 0
