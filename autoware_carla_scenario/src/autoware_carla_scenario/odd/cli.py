"""``scenario-odd``: check an ODD, and show what it covers and rules out.

    uv run scenario-odd check my_package.odds:urban_odd   # type-check with ty
    uv run scenario-odd check path/to/odd.yaml            # read the OpenODD YAML
    uv run scenario-odd show path/to/odd.yaml             # buckets, in and out
    uv run scenario-odd list                              # ODDs known by name
    uv run scenario-odd route path/to/odd.yaml 'intersection_passing/*'

An ODD is named the way the ``odd`` config key names it: ``default``, a
registered name, an OpenODD ``.yaml`` file, or ``package.module:function``.
``check`` builds it, and type-checks a Python one as the runner would.
The exit status is 0 when every ODD passed, 1 when one failed (or the checker
itself raised on it: ``[FAILED] <odd>: checker error: ...``, with the
traceback on stderr, and the other ODDs are still checked and reported), and 2
when a Python ODD could not be checked: for want of ty, or because the check
cannot take it (``[SKIPPED] ...`` says why).

``route`` plans each scenario config's ego route on its Lanelet2 map (no
CARLA server) and checks it against the ODD (:mod:`.route`).  Scenario
configs are named as ``scenario=`` names them (globs too); arguments with an
``=`` are Hydra overrides for every one of them.  The exit status is 0 when no
route leaves the ODD, 1 when one does, and 2 when a route could not be
planned (no goal, no path, no map; or an exported scenario composed on another
map than its document names, refused before any map is read: run it with
``map=<id>_map``) or the ODD could not be read.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import sysconfig
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, Sequence

from .registry import odd_builder, odd_names, resolve_odd

# The split of the arguments into scenario configs and overrides, and the
# metres per bucket printed, are odd.route_text's (#2135).
from .route_text import _format_buckets as _format_buckets
from .route_text import _split_items
from .route_text import format_route_lines, own_package

__all__ = ["main"]

#: The parameters of the ODD builders that take a list, and what the list holds.
_LIST_PARAMETERS = {
    "include_and": "conditions",
    "include_or": "conditions",
    "exclude_and": "conditions",
    "exclude_or": "conditions",
    "conditions": "conditions",
    "attributes": "attributes",
    "modules": "modules",
    "labels": "strings",
    "roots": "module names",
    "buckets": "numbers",
    "values": "values",
}


def _library_dirs() -> tuple[str, ...]:
    import openodd  # noqa: PLC0415

    here = Path(__file__).resolve().parent.parent
    return tuple(
        str(Path(p).resolve()) + os.sep for p in (here, Path(openodd.__file__).parent)
    )


#: The directories of installed packages, which are not the standard library
#: even when they sit under it (a venv's ``platstdlib`` holds ``site-packages``).
_SITE_DIRECTORIES = frozenset({"site-packages", "dist-packages"})


def _stdlib_dirs() -> tuple[Path, ...]:
    paths = sysconfig.get_paths()
    out: list[Path] = []
    for key in ("stdlib", "platstdlib"):
        value = paths.get(key)
        if value:
            resolved = Path(value).resolve()
            if resolved not in out:
                out.append(resolved)
    return tuple(out)


def _is_stdlib(path: str) -> bool:
    """Whether ``path`` is a module of CPython's standard library (``importlib``)."""
    resolved = Path(path).resolve()
    for root in _stdlib_dirs():
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            continue
        if not _SITE_DIRECTORIES.intersection(relative.parts):
            return True
    return False


def _frames(tb: Optional[TracebackType]) -> list[TracebackType]:
    out = []
    while tb is not None:
        out.append(tb)
        tb = tb.tb_next
    return out


def _is_library(tb: TracebackType, library: tuple[str, ...]) -> bool:
    path = tb.tb_frame.f_code.co_filename
    if path.startswith("<"):
        return True
    return str(Path(path).resolve()).startswith(library) or _is_stdlib(path)


def _own_package(spec: Optional[str]) -> Optional[str]:
    """The top-level package of the module a ``package.module:function`` spec names."""
    if not isinstance(spec, str):
        return None
    return own_package(spec)


def _user_location(
    exc: BaseException, spec: Optional[str] = None
) -> Optional[tuple[str, int]]:
    """The file and line of the innermost frame in the author's own code.

    A frame is the author's when it is in the package of the ODD module
    (also when that package is installed, i.e. under site-packages), or in a
    file that is neither the library's, the standard library's, a frozen
    module nor in site-packages or dist-packages.  A :class:`SyntaxError`
    names the line it is on itself: the frames that raised it are only the
    import machinery's.
    """
    if (
        isinstance(exc, SyntaxError)
        and exc.filename
        and not exc.filename.startswith("<")
    ):
        return exc.filename, exc.lineno or 0
    library = _library_dirs()
    own = _own_package(spec)
    found = None
    for tb in _frames(exc.__traceback__):
        if _is_library(tb, library):
            continue
        path = tb.tb_frame.f_code.co_filename
        module = str(tb.tb_frame.f_globals.get("__name__", ""))
        if not (own is not None and module.split(".", 1)[0] == own):
            if _SITE_DIRECTORIES.intersection(Path(path).parts):
                continue
        found = (path, tb.tb_lineno)
    return found


def _type_names(value: object) -> set[str]:
    cls = type(value)
    names = {cls.__qualname__, f"{cls.__module__}.{cls.__qualname__}"}
    return names


def _list_hint(exc: BaseException) -> Optional[str]:
    """A hint when a single value was passed where a list is expected.

    The parameter named is the one holding a non-iterable of the type the error
    names, in the innermost library frame that has one; none is named when that
    frame holds several such parameters.
    """
    message = str(exc)
    if not isinstance(exc, TypeError) or "not iterable" not in message:
        return None
    library = _library_dirs()
    for tb in reversed(_frames(exc.__traceback__)):
        if not _is_library(tb, library):
            continue
        found = []
        for name, value in tb.tb_frame.f_locals.items():
            if name not in _LIST_PARAMETERS or value is None:
                continue
            try:
                iter(value)
            except TypeError:
                if any(
                    f"'{n}' object is not iterable" in message
                    for n in _type_names(value)
                ):
                    found.append(name)
        if len(found) == 1:
            return f"{found[0]} takes a list of {_LIST_PARAMETERS[found[0]]}: {found[0]}=[...]"
        if found:
            return None
    return None


def describe_error(exc: BaseException, spec: Optional[str] = None) -> str:
    """``file:line: message`` (and a hint) for an error raised while an ODD builds."""
    message = str(exc) or type(exc).__name__
    location = _user_location(exc, spec)
    if location is not None:
        path, line = location
        try:
            path = os.path.relpath(path)
        except ValueError:
            pass
        message = f"{path}:{line}: {message}"
    hint = _list_hint(exc)
    return f"{message} (hint: {hint})" if hint else message


def _check(spec: str) -> int:
    from ..typecheck import typecheck_odd  # noqa: PLC0415
    from ..typecheck.cli import _checker_error  # noqa: PLC0415

    try:
        odd = resolve_odd(spec)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        print(f"[FAILED] {spec}: {describe_error(exc, spec)}")  # noqa: T201
        return 1
    builder = odd_builder(spec)
    if builder is None:
        print(f"[ok] {spec}: {odd.name} reads ({len(odd.attributes)} attributes)")  # noqa: T201
        return 0
    try:
        result = typecheck_odd(builder)
    except Exception as exc:  # noqa: BLE001 - reported as a failed check (#2249)
        print(_checker_error(spec, exc))  # noqa: T201
        return 1
    if result.skipped is not None:
        # No verdict either way, whatever the reason (no ty, or a builder
        # the check cannot take): never a pass (#2249).
        print(f"[SKIPPED] {spec}: {result.format()}")  # noqa: T201
        return 2
    print(f"[{'ok' if result.ok else 'FAILED'}] {spec}: {result.format()}")  # noqa: T201
    return 0 if result.ok else 1


def _show(spec: str) -> int:
    try:
        odd = resolve_odd(spec)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        print(f"scenario-odd: {spec}: {describe_error(exc, spec)}", file=sys.stderr)  # noqa: T201
        return 1
    out = odd.describe()
    out["attributes"] = [
        {**a.item.describe(), "outside_odd": odd.outside_buckets(a)}
        for a in odd.attributes
        if a.item is not None
    ]
    print(json.dumps(out, indent=2))  # noqa: T201
    return 0


def _scenario_configs(items: Sequence[str]) -> tuple[list[str], list[str]]:
    """Scenario config names (globs expanded) and the Hydra overrides in *items*."""
    from ..examples import run  # noqa: PLC0415 - registers the built-in scenarios
    from ..registry import get_conf_dirs  # noqa: PLC0415
    from ..scenario_glob import resolve_scenario_glob  # noqa: PLC0415

    patterns, overrides = _split_items(items)
    names: list[str] = []
    for pattern in patterns:
        if run._is_glob_pattern(pattern):
            # An invalid pattern raises ValueError, which the caller reports.
            matched = resolve_scenario_glob(pattern, get_conf_dirs())
            if not matched:
                raise ValueError(f"no scenario configs match {pattern!r}")
            names += matched
        else:
            names.append(pattern)
    # Patterns may overlap: a config they both name is planned once, where
    # it is first named, or its metres would be summed twice.
    return list(dict.fromkeys(names)), overrides


def _format_route(coverage: Any) -> list[str]:
    # openodd's coverage, read into the plain values odd.route_text formats
    # (#2386).
    return format_route_lines(
        coverage.name,
        [str(i) for i in coverage.lanelet_ids],
        coverage.length_m,
        coverage.inside_m,
        coverage.undecided_m,
        coverage.outside_m,
        [
            (f"{ll.lanelet_id}", ll.length_m, list(ll.failing_modules))
            for ll in coverage.outside()
        ],
        [str(ll.lanelet_id) for ll in coverage.undecided()],
    )


def _route(spec: str, items: Sequence[str], as_json: bool) -> int:
    from .route import (  # noqa: PLC0415
        _route_map_attributes,
        combine_route_coverage,
        plan_route_coverage,
    )

    try:
        odd = resolve_odd(spec)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        print(f"scenario-odd: {spec}: {describe_error(exc, spec)}", file=sys.stderr)  # noqa: T201
        return 2
    from ..examples import run  # noqa: PLC0415 - composes configs as a run does
    from ..maps import resolve_map_paths  # noqa: PLC0415
    from ..registry import load_scenario_plugins  # noqa: PLC0415
    from ..sweeper.constraints import create_routing_graph  # noqa: PLC0415
    from ..sweeper.map_loader import load_map  # noqa: PLC0415

    load_scenario_plugins()
    try:
        names, overrides = _scenario_configs(items)
    except ValueError as exc:
        print(f"scenario-odd: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    if not names:
        print("scenario-odd: route: name a scenario config", file=sys.stderr)  # noqa: T201
        return 2

    maps: dict[Any, tuple[Any, Any]] = {}
    routes = []
    failed: list[tuple[str, str]] = []
    for name in names:
        try:
            cfg = run._compose_config(name, overrides)
            # Before the route is planned on any map: a scenario composed on
            # another map than its document names would plan its lanelet ids
            # on that one (#1428).  Not planned, naming map=<id>_map.
            run.check_scenario_maps([cfg])
            # The scenario settings a run refuses before it starts, refused
            # here by the same check (its config class's __post_init__): the
            # route reads scenario.expected_route_lanelet_ids, which an
            # empty, null or scalar value would otherwise plan without a
            # goal or fail with a bare error (#3885).
            run._check_scenario_config(cfg)
            route = run.build_planned_route(cfg, name)
            paths = resolve_map_paths(cfg.map)
            key = (paths.lanelet2_path, paths.xodr_path, paths.projector_type)
            if key not in maps:
                lanelet_map = load_map(paths)
                maps[key] = (lanelet_map, create_routing_graph(lanelet_map))
            lanelet_map, graph = maps[key]
            routes.append(
                plan_route_coverage(
                    odd, route, lanelet_map=lanelet_map, routing_graph=graph
                )
            )
        except Exception as exc:  # noqa: BLE001 - reported per scenario
            failed.append((name, str(exc) or type(exc).__name__))
    summary = combine_route_coverage(odd, routes)

    if as_json:
        out = summary.describe()
        if not routes:
            # No route planned says nothing about which buckets the routes
            # reach, as the text output says nothing either.
            out["unreached"] = {}
        out["routes"] = [r.describe() for r in routes]
        out["not_planned"] = dict(failed)
        print(json.dumps(out, indent=2))  # noqa: T201
    else:
        print(f"ODD {odd.name}")  # noqa: T201
        for coverage in routes:
            print("\n".join(_format_route(coverage)))  # noqa: T201
        for name, reason in failed:
            print(f"{name}: NOT PLANNED: {reason}")  # noqa: T201
        if routes:
            print("expected coverage, all routes:")  # noqa: T201
            for attribute in _route_map_attributes(odd, routes):
                buckets = summary.expected_m.get(attribute)
                if buckets is not None:
                    print(f"  {attribute}: {_format_buckets(buckets) or '-'}")  # noqa: T201
            for attribute, labels in summary.unreached.items():
                print(f"  unreached {attribute}: {', '.join(labels)}")  # noqa: T201
            for attribute in summary.undetermined:
                print(f"  undetermined {attribute}: undecided on some lanelets")  # noqa: T201
    if summary.leaving:
        return 1
    return 2 if failed else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``scenario-odd`` with *argv* (``sys.argv[1:]`` by default).

    Ctrl-C prints one line, not a traceback, and exits 130 (#2778)."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("scenario-odd: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: Optional[Sequence[str]]) -> int:
    parser = argparse.ArgumentParser(
        prog="scenario-odd",
        description="Check an ODD, and show what it covers and rules out.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser(
        "check", help="build the ODDs; type-check Python ones with ty"
    )
    check.add_argument(
        "odds", nargs="+", help="ODD names, .yaml files or module:function"
    )
    show = sub.add_parser("show", help="print an ODD's attributes, buckets and modules")
    show.add_argument("odd", help="an ODD name, .yaml file or module:function")
    sub.add_parser("list", help="list the ODDs known by name")
    route = sub.add_parser(
        "route",
        help="plan scenarios' ego routes on the Lanelet2 map and check them "
        "against an ODD",
    )
    route.add_argument("odd", help="an ODD name, .yaml file or module:function")
    route.add_argument(
        "scenarios",
        nargs="+",
        help="scenario config names or globs (as scenario= takes them), and "
        "Hydra overrides (key=value) for all of them",
    )
    route.add_argument("--json", action="store_true", help="print JSON")
    # Scenario configs and overrides may come either side of --json.
    args, extra = parser.parse_known_args(argv)
    unknown = [a for a in extra if args.command != "route" or a.startswith("-")]
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    if args.command == "list":
        for name in odd_names():
            print(name)  # noqa: T201
        return 0
    if args.command == "show":
        return _show(args.odd)
    if args.command == "route":
        return _route(args.odd, [*args.scenarios, *extra], args.json)
    statuses = [_check(spec) for spec in args.odds]
    if 1 in statuses:
        return 1  # a failure outranks a check that could not be made
    return max(statuses)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
