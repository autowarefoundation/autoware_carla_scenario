"""``scenario-check``: type-check scenarios with ty without running them.

    uv run scenario-check                                   # every scenario config
    uv run scenario-check scenario=intersection_passing/straight
    uv run scenario-check scenario='lane_change/*' scenario.timeout_seconds=20
    uv run scenario-check --library                         # the framework itself
    uv run scenario-check --library autoware_carla_scenario.kinematics.vector

Each ``scenario=`` config (a name or a glob, as ``scenario`` takes) is composed
with the remaining overrides, exactly as the runner composes it, and checked
the way the runner checks it before a run (docs/typecheck.md).  The exit
status is 0 when every scenario passed, 1 when one failed (or its
``controls:`` are invalid or do not resolve: ``[FAILED] <config>: controls:
...``; or its ``scenario.name`` is not set or does not resolve:
``[FAILED] <config>: scenario.name: ...``; or another ``scenario.*`` key
does not resolve: ``[FAILED] <config>: scenario: ...``; or the checker itself raised on
it: ``[FAILED] <config>: checker error: ...``, with the traceback on stderr;
the other configs are still checked and reported), and 2 when ty is not
installed, a config could not be checked (``[SKIPPED]`` says why) and none
failed, or the command line does not compose: no config matches
``scenario=``, or an override names a key the config does not have (the
message suggests the closest key; ``+key=value`` adds a new one; each config
of a glob that does not compose is reported, named).  ``HYDRA_FULL_ERROR=1``
shows the traceback of such an error.
``scenario='*'`` is every config, like ``scenario='*/*'`` or no ``scenario=``.
A package author checks only theirs: ``scenario='<scenario_name>/*'``
(a config group is named after the scenario, not the package).

``--library`` checks the framework's own modules instead: every module of the
package, or the modules named after it (docs/typecheck.md, "Checking the
framework itself").  A name that is not a module of the package is refused
(``[FAILED]``, exit status 1).

The flags are ``-h``/``--help`` and ``--library``.  Any other argument that
starts with ``-`` is refused with ``Error: scenario-check does not take
<flag>`` and exit 2, rather than read as an override (or, after
``--library``, as a module name).  Overrides (``key=value``, ``+key=value``,
``++key=value``, ``~key``) are passed on as the runner passes them.  Ctrl-C
prints ``scenario-check: interrupted`` and exits 130.
"""

from __future__ import annotations

import logging
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .check import ty_binary, typecheck_library
from .mode import typecheck_registered

__all__ = ["main"]


def _checker_error(what: str, exc: BaseException) -> str:
    """The ``[FAILED]`` line of a check that raised; its traceback goes to stderr.

    A checker error fails that check only, exit status 1 as for any failed
    check (#2091): the other configs are still checked and reported.
    """
    print(  # noqa: T201
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        end="",
        file=sys.stderr,
    )
    return f"[FAILED] {what}: checker error: {type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    """Check the scenario configs *argv* selects (``sys.argv[1:]`` by default).

    Ctrl-C prints one line, not a traceback, and exits 130 (#2333).
    """
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("scenario-check: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: list[str] | None) -> int:
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)  # noqa: T201
        return 0
    # Hydra would read a flag it does not know as an override, and report it
    # once for every config (#2333); after --library, it is no module name.
    for arg in args:
        if arg.startswith("-") and arg != "--library":
            # --library takes no value: `--library=x` is named whole.
            flag = arg if arg.startswith("--library=") else arg.split("=", 1)[0]
            print(f"Error: scenario-check does not take {flag}", file=sys.stderr)  # noqa: T201
            return 2
    library = "--library" in args
    modules = [a for a in args if a != "--library"]
    if library:
        try:
            result = typecheck_library(modules or None)
        except ValueError as exc:  # a name that is no module of the package
            print(f"[FAILED] {exc}")  # noqa: T201
            return 1
        except Exception as exc:  # noqa: BLE001 - reported as a failed check
            print(_checker_error("library check", exc))  # noqa: T201
            return 1
        if result.skipped is not None:
            # No verdict either way, as for a skipped config (#2249).
            print(f"[SKIPPED] {result.format()}")  # noqa: T201
            return 2
        print(f"[{'ok' if result.ok else 'FAILED'}] {result.format()}")  # noqa: T201
        return 0 if result.ok else 1

    from ..examples import run  # noqa: PLC0415 - registers the built-in scenarios
    from ..examples.compose_errors import (  # noqa: PLC0415
        compose_or_report,
        resolve_scenarios,
        suggest,
    )
    from ..registry import (  # noqa: PLC0415
        get_scenario_builder,
        get_scenario_classes,
        get_scenario_registry,
        load_scenario_plugins,
    )
    from ..scenario_glob import is_scenario_glob  # noqa: PLC0415

    load_scenario_plugins()
    pattern, overrides = run._extract_scenario_override(["scenario-check", *args])
    if pattern in (None, "*"):
        pattern = "**/*"  # `*` alone matches no `group/name`
    names = resolve_scenarios(pattern)
    if names is None:
        return 2
    # Each config of a glob is composed and may fail on its own: every
    # failure is reported, each headed by its config's name, as
    # scenario-expand reports them (#2249), before the command gives up.
    globbed = is_scenario_glob(pattern)
    cfgs = []
    composed = True
    for name in names:
        cfg = compose_or_report(name, overrides, named=globbed)
        if cfg is None:
            composed = False
        cfgs.append(cfg)
    if not composed:
        return 2

    # The sweep reads `controls:` only when it expands; a wrong one is an
    # authoring error, reported here with its config path (#546).
    from omegaconf import OmegaConf  # noqa: PLC0415
    from omegaconf.errors import OmegaConfBaseException  # noqa: PLC0415

    from ..odd.controls import validate_controls  # noqa: PLC0415

    # A config whose controls, scenario name or scenario do not resolve (an
    # interpolation to a key it does not have, a name removed with `~`) fails
    # on its own; the others are still checked (#3458).  For `controls:`, the
    # message is the one scenario-expand prints as `Error: <config>: ...`.
    config_errors = (OmegaConfBaseException, ValueError)
    control_errors: set[str] = set()
    for config_name, cfg in zip(names, cfgs):
        try:
            node = OmegaConf.select(cfg, "controls")
            resolved = (
                None if node is None else OmegaConf.to_container(node, resolve=True)
            )
            diagnostics = validate_controls(resolved, cfg)
        except config_errors as exc:
            print(f"[FAILED] {config_name}: controls: {exc}")  # noqa: T201
            control_errors.add(config_name)
            continue
        for d in diagnostics:
            tag = "FAILED" if d.severity == "error" else "warning"
            print(f"[{tag}] {config_name}: {d.path}: {d.message}")  # noqa: T201
        if any(d.severity == "error" for d in diagnostics):
            control_errors.add(config_name)

    unknown: set[str] = set()
    custom: set[str] = set()
    scenario_names: dict[str, str] = {}
    scenario_errors: set[str] = set()
    for config_name, cfg in zip(names, cfgs):
        if config_name in control_errors:
            continue
        try:
            selected = OmegaConf.select(cfg, "scenario.name", throw_on_missing=True)
        except config_errors as exc:
            print(f"[FAILED] {config_name}: scenario.name: {exc}")  # noqa: T201
            scenario_errors.add(config_name)
            continue
        if selected is None:
            print(f"[FAILED] {config_name}: scenario.name: is not set")  # noqa: T201
            scenario_errors.add(config_name)
            continue
        scenario_name = scenario_names[config_name] = str(selected)
        if get_scenario_builder(scenario_name) is None:
            unknown.add(config_name)
        elif get_scenario_classes(scenario_name) is None:
            custom.add(config_name)
    # What the check is given, resolved here: a `scenario.*` key that does
    # not resolve is this config's failure, not an error of the checker.
    to_check: list[tuple[str, dict[str, Any]]] = []
    for config_name, cfg in zip(names, cfgs):
        if config_name not in scenario_names:
            continue
        if config_name in unknown or config_name in custom:
            continue
        try:
            scenario = run._to_dict(cfg.scenario)
        except config_errors as exc:
            print(f"[FAILED] {config_name}: scenario: {exc}")  # noqa: T201
            scenario_errors.add(config_name)
            del scenario_names[config_name]
            continue
        to_check.append((config_name, scenario))
    no_ty = False
    if to_check and ty_binary() is None:
        print("scenario-check: ty is not installed", file=sys.stderr)  # noqa: T201
        no_ty = True
        to_check = []

    def check(item: tuple[str, dict[str, Any]]) -> Any:
        # An exception is this config's failure, not the command's: it is
        # returned, so the pool does not re-raise it and drop every other
        # config's result (#2091).
        config_name, scenario = item
        try:
            return typecheck_registered(scenario_names[config_name], scenario)
        except Exception as exc:  # noqa: BLE001 - reported as a failed check
            return exc

    # Each check is a separate ty (and mypy) process: run a few side by side.
    # A config whose controls, name or scenario are wrong is reported above,
    # not checked.
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        checked = list(pool.map(check, to_check))
    results: dict[str, Any] = {n: r for (n, _), r in zip(to_check, checked)}

    failed = len(control_errors) + len(scenario_errors)
    skipped = 0
    for config_name in names:
        if config_name not in scenario_names:
            continue  # its controls, name or scenario failed, said above
        scenario_name = scenario_names[config_name]
        if config_name in unknown:
            known = sorted(get_scenario_registry())
            hint = suggest(scenario_name, known)
            print(  # noqa: T201
                f"[FAILED] {config_name}: unknown scenario name {scenario_name!r} "
                f"({hint}known names: {', '.join(known)})"
            )
            failed += 1
            continue
        if config_name in custom:
            print(f"{config_name}: {scenario_name!r} has a custom builder: not checked")  # noqa: T201
            continue
        if config_name not in results:
            continue  # no ty to check it with, said above
        result = results[config_name]
        if isinstance(result, Exception):
            print(_checker_error(config_name, result))  # noqa: T201
            failed += 1
            continue
        if result is None:
            # Registered with a custom builder since it was classified.
            print(f"{config_name}: {scenario_name!r} has a custom builder: not checked")  # noqa: T201
            continue
        if result.skipped is not None:
            # No verdict either way: never a pass (#2249).
            print(f"[SKIPPED] {config_name}: {result.format()}")  # noqa: T201
            skipped += 1
            continue
        status = "ok" if result.ok else "FAILED"
        print(f"[{status}] {config_name}: {result.format()}")  # noqa: T201
        failed += not result.ok
    if failed:
        print(f"{failed} of {len(names)} scenario config(s) failed the static check")  # noqa: T201
    if skipped:
        print(f"{skipped} of {len(names)} scenario config(s) could not be checked")  # noqa: T201
    return 1 if failed else 2 if skipped or no_ty else 0


if __name__ == "__main__":
    sys.exit(main())
