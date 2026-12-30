"""``scenario-difftest BASE CANDIDATE [OVERRIDE ...]``.

Runs the cases the overrides select (a ``scenario=`` and whatever sweeps or
fixes the cases: ``map=...``, ``'seed=range(0,8)'``, ``++sweep....``) with
both sides on mini-carla, compares their runs case by case
(:mod:`.compare`), prints the cases that differ and how, and writes the
report as JSON (``--json``) and Markdown (``--markdown``) when asked.

Exit codes: 0 when the sides ran every case alike, 1 when a case differs
(with ``--fail-on outcome``, only when a verdict differs or a case ran on one
side only), 2 when an option is invalid (a tolerance that is NaN or negative, a
``--timeout`` not > 0, a ``--workdir`` that cannot be made or whose path holds
a ``${``, a ``--cwd`` that is not a directory), a side cannot be prepared or run, holds no runs, or an
output cannot be written.  Ctrl-C prints one line and exits 130.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from ..hydra_override import OutputDirRefused, refuse_interpolation
from ..value_text import printable_text
from .compare import OUTCOME_KINDS, DiffReport, Tolerances, compare_runs
from .runs import RunCase, RunsError, load_runs
from .sides import Side, SideError, parse_side, run_side

__all__ = ["main", "markdown_report", "text_report"]

PROG = "scenario-difftest"


def _parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Run the same cases with two versions of a scenario package on "
            "mini-carla and compare them case by case: verdicts, conditions, "
            "trajectories, collisions and metrics."
        ),
        epilog=(
            "BASE and CANDIDATE: a package directory (its working tree), "
            "DIR@REV (the package in DIR at git revision REV), or a directory "
            "of runs already made. Example: "
            f"{prog} .@origin/main . 'scenario=[n]cap_ccrs' map=euro_ncap_track"
        ),
    )
    parser.add_argument("base", help="the side compared against")
    parser.add_argument("candidate", help="the side under test")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="the scenario command's overrides, the same for both sides "
        "(scenario=..., sweeps; server.backend=mini_carla is added)",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="where the sides are installed and run, kept for a look at the "
        "runs (default: a new temporary directory)",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=Path.cwd(),
        help="the directory the runs start in, where relative paths in the "
        "configs resolve (default: the current directory)",
    )
    parser.add_argument(
        "--fail-on",
        choices=("any", "outcome"),
        default="any",
        help="what fails the exit code: any difference (default), or only "
        "a verdict's (the case's, a condition's) and a case run by one side",
    )
    defaults = Tolerances()
    parser.add_argument(
        "--position-tolerance-m",
        type=float,
        default=defaults.position_m,
        help="metres an actor may move and be the same "
        "(default: %(default)s, half the log's 1 mm resolution)",
    )
    parser.add_argument(
        "--speed-tolerance-mps",
        type=float,
        default=defaults.speed_mps,
        help="m/s an actor's speed may change and be the same "
        "(default: %(default)s, half the log's 1 mm/s resolution)",
    )
    parser.add_argument(
        "--time-tolerance-s",
        type=float,
        default=None,
        help="seconds a time may move and be the same "
        "(default: half the logs' tick, 0.025 at the default 0.05 s)",
    )
    parser.add_argument(
        "--metric-tolerance",
        type=float,
        default=defaults.metric,
        help="how far a metric may change and be the same (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="seconds a side's run may take (default: no limit)",
    )
    parser.add_argument(
        "--json", type=Path, default=None, help="write the report as JSON"
    )
    parser.add_argument(
        "--markdown", type=Path, default=None, help="write the report as Markdown"
    )
    parser.add_argument(
        "--show-same",
        action="store_true",
        help="list the cases that ran alike too",
    )
    return parser


def _passed(cases: list[RunCase | None]) -> str:
    """``passed/ran`` of one side's *cases* (``None``: a case it did not
    run; outcome ``none``: one with no verdict, such as an interrupted
    batch's pending case, which it did not run either), with how many were
    invalid after it when any was: an invalid case (an invalid condition
    held) ran, but is neither a pass nor a failure."""
    ran = [case for case in cases if case is not None and case.outcome != "none"]
    passed = sum(1 for case in ran if case.outcome == "pass")
    invalid = sum(1 for case in ran if case.outcome == "invalid")
    return f"{passed}/{len(ran)}" + (f" ({invalid} invalid)" if invalid else "")


def _outcomes(report: DiffReport) -> str:
    base = _passed([c.base for c in report.cases])
    candidate = _passed([c.candidate for c in report.cases])
    return f"passed: base {base}, candidate {candidate}"


def text_report(report: DiffReport, show_same: bool = False) -> str:
    """The report as plain text."""
    counts = report.counts()
    lines = [
        f"{counts['cases']} case(s): {counts['same']} alike, "
        f"{counts['changed']} differ "
        f"({counts['only_base']} only in base, "
        f"{counts['only_candidate']} only in candidate); {_outcomes(report)}",
    ]
    for case in report.cases:
        if case.same and not show_same:
            continue
        before = case.base.outcome if case.base else "-"
        after = case.candidate.outcome if case.candidate else "-"
        mark = "=" if case.same else "!"
        lines.append(f"{mark} {case.label} [{before} -> {after}]  ({case.key})")
        lines.extend(f"    {d.kind}: {d.detail}" for d in case.differences)
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def markdown_report(report: DiffReport, base: str, candidate: str) -> str:
    """The report as Markdown."""
    counts = report.counts()
    lines = [
        "# Scenario difftest",
        "",
        f"Base `{base}`, candidate `{candidate}`, on mini-carla.",
        "",
        f"- cases: {counts['cases']}",
        f"- alike: {counts['same']}",
        f"- differ: {counts['changed']} "
        f"({counts['only_base']} only in base, "
        f"{counts['only_candidate']} only in candidate)",
        f"- {_outcomes(report)}",
        "",
    ]
    if report.changed:
        lines += ["| Case | Base | Candidate | Differences |", "|---|---|---|---|"]
        for case in report.changed:
            details = "<br>".join(
                _cell(f"{d.kind}: {d.detail}") for d in case.differences
            )
            lines.append(
                f"| {_cell(case.key)} | "
                f"{case.base.outcome if case.base else '-'} | "
                f"{case.candidate.outcome if case.candidate else '-'} | {details} |"
            )
    else:
        lines.append("Every case ran alike.")
    return "\n".join(lines) + "\n"


def _finite(value: float) -> float | None:
    """A tolerance for JSON: ``inf`` (ignore that change) is ``null``.

    ``json.dumps`` writes ``Infinity``, which is not JSON (#3222).
    """
    return value if math.isfinite(value) else None


def _json_report(
    report: DiffReport, base: Side, candidate: Side, code: int, workdir: Path | None
) -> str:
    tol = report.tolerances
    time_s = report.time_s
    return json.dumps(
        {
            "base": base.spec,
            "candidate": candidate.spec,
            "exit_code": code,
            "workdir": str(workdir) if workdir else None,
            "tolerances": {
                "position_m": _finite(tol.position_m),
                "speed_mps": _finite(tol.speed_mps),
                "time_s": None if time_s is None else _finite(time_s),
                "metric": _finite(tol.metric),
            },
            "counts": report.counts(),
            "cases": [case.to_dict() for case in report.cases],
        },
        indent=2,
        ensure_ascii=False,
    )


def _write(path: Path, text: str, err: TextIO) -> bool:
    """Write a report.  A file name that is not UTF-8 (a case's file) holds a
    lone surrogate no UTF-8 file can: it is written as a backslash escape, as
    ``scenario-gate`` writes it (#2956, #3789)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", errors="backslashreplace")
    except OSError as exc:
        print(f"{PROG}: cannot write {path}: {exc}", file=err)  # noqa: T201
        return False
    return True


_TOLERANCES = (
    "position_tolerance_m",
    "speed_tolerance_mps",
    "time_tolerance_s",
    "metric_tolerance",
)


def _check_numbers(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a tolerance or a timeout no run can be judged by (#3222).

    Every comparison with NaN is false, so a NaN tolerance passed a real
    regression; a negative one failed identical runs. ``inf`` is kept: a
    tolerance that ignores that kind of change, a timeout that is no limit.
    """
    for name in _TOLERANCES:
        value = getattr(args, name)
        if value is not None and not value >= 0:
            flag = "--" + name.replace("_", "-")
            parser.error(f"{flag} must be a number >= 0, not {value:g}")
    if args.timeout is not None and not args.timeout > 0:
        parser.error(f"--timeout must be a number > 0, not {args.timeout:g}")


def _replaced_side(workdir: Path, sides: tuple[Side, ...]) -> str | None:
    """Why a side cannot be run with *workdir*, if it cannot: a package side
    replaces ``{workdir}/{side}`` before it runs, so a side whose directory
    is in there (an earlier difftest's runs, a package's own directory) would be
    deleted before it is read (#3272)."""
    for package in sides:
        if not package.is_package:
            continue
        root = (workdir / package.name).resolve()
        for side in sides:
            path = side.path.resolve()
            if path == root or root in path.parents:
                return (
                    f"{side.name}: {side.spec} is in {root}, which running "
                    f"{package.name} replaces: choose another --workdir"
                )
    return None


def _main(argv: Sequence[str] | None, out: TextIO, err: TextIO) -> int:
    parser = _parser(PROG)
    args = parser.parse_args(argv)
    # Bash leaves ~ in --flag=~/x as it is (#3553).
    for name in ("workdir", "cwd", "json", "markdown"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    _check_numbers(parser, args)
    if (
        args.json is not None
        and args.markdown is not None
        and os.path.realpath(args.json) == os.path.realpath(args.markdown)
    ):
        # The JSON was written over the Markdown report, silently (#3340), as
        # scenario-gate's was (#3251). realpath, not Path.resolve: that raises
        # on a symlink loop on Python 3.10-3.12.
        parser.error(f"--json and --markdown name the same file ({args.json})")
    try:
        base = parse_side("base", args.base)
        candidate = parse_side("candidate", args.candidate)
    except SideError as exc:
        print(f"{PROG}: {exc}", file=err)  # noqa: T201
        return 2
    packages = base.is_package or candidate.is_package
    if packages and not any(
        o.lstrip("+").startswith("scenario=") for o in args.overrides
    ):
        print(  # noqa: T201
            f"{PROG}: name the cases to run: a scenario=... override",
            file=err,
        )
        return 2
    workdir: Path | None = None
    if packages:
        # Hydra would read a `${` as an interpolation in the runs' output
        # directory, whatever the quoting (#3665): refused before the
        # directory is made. mkdtemp's name adds none to the temporary one.
        try:
            if args.workdir is not None:
                refuse_interpolation(args.workdir.resolve(), "--workdir")
            else:
                refuse_interpolation(
                    Path(tempfile.gettempdir()).resolve(), "the temporary directory"
                )
        except OutputDirRefused as exc:
            print(f"{PROG}: {exc}", file=err)  # noqa: T201
            return 2
        workdir = (
            args.workdir.resolve()
            if args.workdir is not None
            else Path(tempfile.mkdtemp(prefix="scenario-difftest-"))
        )
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"{PROG}: --workdir {workdir}: {exc}", file=err)  # noqa: T201
            return 2
        replaced = _replaced_side(workdir, (base, candidate))
        if replaced is not None:
            print(f"{PROG}: {replaced}", file=err)  # noqa: T201
            return 2
        if not args.cwd.is_dir():
            # Checked before a side is installed, not when the run starts.
            print(f"{PROG}: --cwd {args.cwd}: not a directory", file=err)  # noqa: T201
            return 2
    tolerances = Tolerances(
        position_m=args.position_tolerance_m,
        speed_mps=args.speed_tolerance_mps,
        time_s=args.time_tolerance_s,
        metric=args.metric_tolerance,
    )
    try:
        sets = []
        for side in (base, candidate):
            if side.is_package:
                assert workdir is not None
                print(f"{PROG}: running {side.name} ({side.spec})", file=err)  # noqa: T201
            runs = run_side(
                side, list(args.overrides), workdir or Path("."), args.cwd, args.timeout
            )
            sets.append(load_runs(runs))
    except (SideError, RunsError) as exc:
        print(f"{PROG}: {exc}", file=err)  # noqa: T201
        return 2
    for side, cases in zip((base, candidate), sets):
        # Only a pass or a failure is a verdict: an invalid case did not test
        # its scenario.
        if not any(case.outcome in ("pass", "fail") for case in cases):
            # Alike, perhaps, but nothing ran: a side whose package does not
            # import errs on every case, and two such sides compare alike.
            print(  # noqa: T201
                f"{PROG}: warning: no case of {side.name} reached a verdict "
                f"(each raised, left no result, or was invalid)"
                + (
                    f": see {workdir / (side.name + '.log')}"
                    if side.is_package and workdir
                    else ""
                ),
                file=err,
            )
    report = compare_runs(sets[0], sets[1], tolerances)
    kinds = None if args.fail_on == "any" else OUTCOME_KINDS
    code = 1 if report.failing(kinds) else 0
    out.write(printable_text(text_report(report, show_same=args.show_same), out))
    if workdir is not None:
        print(f"{PROG}: runs and logs in {workdir}", file=err)  # noqa: T201
    written = True
    if args.markdown is not None:
        written &= _write(
            args.markdown, markdown_report(report, base.spec, candidate.spec), err
        )
    if args.json is not None:
        written &= _write(
            args.json,
            _json_report(report, base, candidate, code if written else 2, workdir),
            err,
        )
    return code if written else 2


def main(argv: Sequence[str] | None = None) -> int:
    """The ``scenario-difftest`` command."""
    try:
        return _main(argv, sys.stdout, sys.stderr)
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)  # noqa: T201
        return 130


if __name__ == "__main__":
    sys.exit(main())
