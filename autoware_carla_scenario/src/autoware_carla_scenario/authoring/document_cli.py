"""``scenario-document``: what the framework does with a Scenario IR document.

The web Scenario Editor (``docs/scenario_editor.md``) saves a scenario as the
Scenario IR's YAML (:class:`~.models.ScenarioDocument`) and checks it only
as far as its schema says.  The framework stays the authority on what a
document means:

``scenario-document validate DOC.yaml``
    Runs the validator every run and every export runs
    (:func:`~.validator.validate_document`) and prints what it found.  Exit
    status 1 when the document cannot be read or has an error, 0 otherwise
    (warnings included).

``scenario-document export DOC.yaml [-o DIR | -o ARCHIVE.zip]``
    Exports the document as a reproducible Scenario Package and the
    wheelhouse built from its lockfile
    (:func:`~.package_export.export_package`), as the server-rendered editor's
    *Export* did.  Into a directory, both are written side by side
    (``<package>/`` and ``<package>_wheelhouse/``); into a ``.zip``, only the
    wheelhouse is kept, zipped under its own directory -- what the old editor
    handed back for download.  A map named by a source or a directory is
    written into the package as a map group of its own, as every export does.

``scenario-document migrate DOC.yaml [-o PATH | -i]``
    Rewrites a document written in an older format in the current one
    (:mod:`~.document_migrations`), to standard output, *PATH*, or the file
    itself (``-i``: a document already current is left as it is).  Exit
    status 1 when the document cannot be read, is in a format newer than this
    framework's, or is no document.

``scenario-document upgrade PACKAGE [-n]``
    Upgrades an exported Scenario Package to this framework
    (:mod:`~.package_upgrade`): migrates its document, exports it again, and
    replaces the files the export generates, leaving the author's own files
    alone.  ``-n`` lists what would change.  Exit status 1 when the package
    cannot be read or exported again; the package is then unchanged.

``scenario-document lock-template -o FILE.json``
    Locks a package of this release with uv and writes it as the template
    the Scenario Editor locks the packages it upgrades from, in the browser,
    without uv (:mod:`~.package_lock`); ``upgrade --lock-template FILE``
    does the same natively.

``scenario-document compare-runs BEFORE AFTER``
    Compares two runs of a scenario -- its preview before and after an
    upgrade -- (:mod:`~.run_comparison`): exit status 0 when they are the
    same scenario (verdict, conditions, when they held, the actors' paths
    within tolerance), 1 when they differ, 2 when a run cannot be read or
    a tolerance is not a number >= 0.

``scenario-document compile DOC.yaml``
    Prints the Hydra scenario config the document runs as, and its own map
    group when it has one.

``scenario-document import-t4scene SCENE.pb -o DIR``
    Writes a recorded T4Scene as a scenario (:mod:`.t4scene_import`): the
    stack under test in the recorded ego's place, everyone else replayed.

``scenario-document export-t4scene-runs --recorded INDEX --run SCENARIO RUN -o DIR``
    Writes the runs of such scenarios back as executed Scenes
    (:mod:`.t4scene_runs`), for a devkit's evaluators to judge.

``scenario-document schema [-o PATH]``
    Writes the schema the web editor generates its forms from
    (:func:`~.editor_schema.editor_schema`), as JSON.

An output that ``export``, ``migrate``, ``lock-template`` or ``schema``
cannot write (a directory, a path under a file, no permission) is reported
as ``Error: PATH: REASON`` with exit status 1 -- where it is cheap, before
the slow work -- and an empty ``-o`` is refused as a usage error (exit
status 2).  Ctrl-C prints one line, not a traceback, and exits 130.
"""

from __future__ import annotations

import argparse
import contextlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterator, Optional, Sequence

from pydantic import ValidationError

from ..atomic_file import write_text_atomically
from .models import ScenarioDocument

__all__ = ["main"]


class _DocumentError(Exception):
    """A document that cannot be read as a :class:`ScenarioDocument`."""


class _OutputError(Exception):
    """An output that cannot be written; :func:`main` reports it."""


@contextlib.contextmanager
def _writing(path: Path) -> Iterator[None]:
    """Turn an :class:`OSError` writing *path* into an :class:`_OutputError`
    naming it -- a directory, a path under a file, no permission (#3736)."""
    try:
        yield
    except OSError as exc:
        raise _OutputError(f"{path}: {exc.strerror or exc}") from None


def _check_directory(directory: Path, output: Path) -> None:
    """Refuse *output* when *directory*, which it is written into, cannot be
    one: an existing component of it is no directory, or a dangling link.
    ``mkdir`` would say "File exists" of either, and an export only after
    all its work (#3736).  A component that cannot be looked at (no search
    permission) is reported as the output's too."""
    with _writing(output):
        for part in (*reversed(directory.parents), directory):
            if not part.exists():
                if part.is_symlink():
                    raise _OutputError(f"{output}: {part} is a dangling link")
                return
            if not part.is_dir():
                raise _OutputError(f"{output}: Not a directory")


def _check_file(path: Path) -> None:
    """Refuse *path* up front when it cannot be written as a file."""
    _check_directory(path.parent, path)
    with _writing(path):
        if path.is_dir():
            raise _OutputError(f"{path}: Is a directory")


def _write(path: Path, text: str) -> None:
    """Write *text* to *path* in one rename, making its directory."""
    _check_file(path)
    with _writing(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomically(path, text)


def _output(text: str) -> str:
    """An ``-o`` value: refused when empty, which would name ``.`` (#3736)."""
    if not text:
        raise argparse.ArgumentTypeError("must not be empty")
    return text


def _load(path: str) -> ScenarioDocument:
    """The document at *path*, a draft wrapper (``{document: ...}``) too.

    Raises:
        _DocumentError: It cannot be read, is not YAML, or is no document.
    """
    import yaml  # type: ignore[import-untyped]  # noqa: PLC0415

    from .persistence import load_document  # noqa: PLC0415

    try:
        return load_document(path)
    except FileNotFoundError:
        raise _DocumentError(f"{path}: no such file") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise _DocumentError(f"{path}: cannot be read: {exc}") from None
    except yaml.YAMLError as exc:
        raise _DocumentError(f"{path}: not a YAML document: {exc}") from None
    except ValidationError as exc:
        raise _DocumentError(f"{path}: not a scenario document:\n{exc}") from None
    except (ValueError, RecursionError) as exc:
        raise _DocumentError(f"{path}: {exc}") from None


def _validate(args: argparse.Namespace) -> int:
    from .validator import validate_document  # noqa: PLC0415

    try:
        document = _load(args.document)
    except _DocumentError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    report = validate_document(document)
    for issue in report.issues:
        where = issue.path or "(document)"
        print(f"{issue.severity}: {where}: {issue.message}")  # noqa: T201
    print(f"{args.document}: {report.summary()}")  # noqa: T201
    return 0 if report.ok else 1


def _zip_directory(source: Path, archive: Path) -> None:
    """Zip *source* to *archive*, the directory itself as its one root.

    Stored, not deflated: the payload is wheels, which are deflated zips
    already.  Written under a name of its own and renamed in, so that a
    reader never sees half an archive.
    """
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(f".{archive.name}.partial")
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED) as bundle:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    bundle.write(path, source.name / path.relative_to(source))
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)


def _export(args: argparse.Namespace) -> int:
    from .package_export import PackageExportError, export_package  # noqa: PLC0415

    try:
        document = _load(args.document)
    except _DocumentError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    output = Path(args.output).expanduser()
    to_archive = output.suffix == ".zip"
    if to_archive:
        _check_file(output)
        # A dangling symlink occupies the path too (#3664): exists() follows it.
        with _writing(output):
            occupied = output.exists() or output.is_symlink()
        if occupied and not args.force:
            print(  # noqa: T201
                f"Error: {output} already exists; pass --force to replace it.",
                file=sys.stderr,
            )
            return 1
    else:
        _check_directory(output, output)
    options = {
        "dev_mode": args.dev_mode,
        "verify": args.verify,
        "run_tests": args.run_tests,
        "upgrade_workflow": args.upgrade_workflow,
        "repository": args.repository,
    }
    build_dir = (
        Path(tempfile.mkdtemp(prefix="scenario-export-")) if to_archive else None
    )
    try:
        try:
            # The document is read already: an OSError here is the output's
            # (its directory, or the staging directories made beside it).
            with _writing(output):
                result = export_package(
                    document,
                    build_dir if build_dir is not None else output,
                    force=args.force,
                    **options,
                )
        except PackageExportError as exc:
            print(f"Error: the export failed: {exc}", file=sys.stderr)  # noqa: T201
            if exc.log:
                print(exc.log, file=sys.stderr)  # noqa: T201
            return 1
        if args.verbose and result.log:
            print(result.log, file=sys.stderr)  # noqa: T201
        for warning in result.warnings:
            print(f"warning: {warning}", file=sys.stderr)  # noqa: T201
        if result.tests_run and not result.tested:
            print(  # noqa: T201
                "warning: the package's own tests failed (the dependency graph "
                "is what an export guarantees; see --verbose for the log)",
                file=sys.stderr,
            )
        if result.wheelhouse is None:
            print(  # noqa: T201
                "Error: the export produced no wheelhouse, so there is nothing "
                "that can be installed without uv and a network.",
                file=sys.stderr,
            )
            return 1
        if to_archive:
            with _writing(output):
                _zip_directory(result.wheelhouse.root, output)
            print(f"Wrote {output}")  # noqa: T201
        else:
            print(f"Wrote {result.root}")  # noqa: T201
            print(f"Wrote {result.wheelhouse.root}")  # noqa: T201
        wheelhouse = result.wheelhouse
        print(  # noqa: T201
            f"Install with: pip install --no-index --find-links <wheelhouse> "
            f"{wheelhouse.distribution}=={wheelhouse.version} "
            f"(Python {', '.join(wheelhouse.python_tags)})"
        )
        return 0
    finally:
        if build_dir is not None:
            shutil.rmtree(build_dir, ignore_errors=True)


def _compile(args: argparse.Namespace) -> int:
    from .hydra_config import (  # noqa: PLC0415
        dump_map_group_config,
        dump_scenario_config,
        run_map_group,
    )
    from .validator import validate_document  # noqa: PLC0415

    try:
        document = _load(args.document)
    except _DocumentError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    report = validate_document(document)
    if not report.ok:
        for issue in report.errors:
            print(f"error: {issue.path}: {issue.message}", file=sys.stderr)  # noqa: T201
        return 1
    print(f"# conf/scenario/{document.id}.yaml")  # noqa: T201
    print(dump_scenario_config(document), end="")  # noqa: T201
    map_config = dump_map_group_config(document)
    if map_config is not None:
        print(f"\n# conf/map/{run_map_group(document)}.yaml")  # noqa: T201
        print(map_config, end="")  # noqa: T201
    return 0


def _migrate(args: argparse.Namespace) -> int:
    import yaml  # type: ignore[import-untyped]  # noqa: PLC0415

    from .document_migrations import (  # noqa: PLC0415
        DocumentFormatError,
        document_format,
    )
    from .models import DOCUMENT_FORMAT_VERSION, read_document  # noqa: PLC0415
    from .persistence import dump_document_yaml, dump_yaml, load_yaml  # noqa: PLC0415

    path = Path(args.document)
    try:
        raw = load_yaml(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"Error: {path}: no such file", file=sys.stderr)  # noqa: T201
        return 1
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        print(f"Error: {path}: cannot be read: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    if not isinstance(raw, dict):
        print(f"Error: {path}: not a scenario document mapping", file=sys.stderr)  # noqa: T201
        return 1
    # A draft wrapper keeps its other keys; its document is migrated.
    wrapped = isinstance(raw.get("document"), dict)
    data = raw["document"] if wrapped else raw
    try:
        found = document_format(data)
        document = read_document(data)
    except DocumentFormatError as exc:
        print(f"Error: {path}: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    except ValidationError as exc:
        print(f"Error: {path}: not a scenario document:\n{exc}", file=sys.stderr)  # noqa: T201
        return 1
    print(  # noqa: T201
        f"{path}: document format {found}"
        + (
            " (current)"
            if found == DOCUMENT_FORMAT_VERSION
            else f" -> {DOCUMENT_FORMAT_VERSION}"
        ),
        file=sys.stderr,
    )
    if args.in_place and found == DOCUMENT_FORMAT_VERSION:
        return 0
    if wrapped:
        raw["document"] = document.to_yaml_dict()
        text = dump_yaml(raw)
    else:
        text = dump_document_yaml(document)
    if args.in_place:
        with _writing(path):
            write_text_atomically(path, text)
    elif args.output in (None, "-"):
        sys.stdout.write(text)
    else:
        _write(Path(args.output).expanduser(), text)
    return 0


def _upgrade(args: argparse.Namespace) -> int:
    from .package_lock import LockTemplate, LockTemplateError  # noqa: PLC0415
    from .package_upgrade import PackageUpgradeError, upgrade_package  # noqa: PLC0415

    template = None
    if args.lock_template is not None:
        try:
            template = LockTemplate.from_json(
                Path(args.lock_template).expanduser().read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, LockTemplateError) as exc:
            print(f"Error: {args.lock_template}: {exc}", file=sys.stderr)  # noqa: T201
            return 1
    try:
        result = upgrade_package(
            args.package,
            dev_mode=args.dev_mode,
            verify=args.verify,
            run_tests=args.run_tests,
            dry_run=args.dry_run,
            lock_template=template,
            upgrade_workflow=args.upgrade_workflow,
            repository=args.repository,
        )
    except PackageUpgradeError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        if args.verbose and exc.log:
            print(exc.log, file=sys.stderr)  # noqa: T201
        return 1
    if args.verbose and result.log:
        print(result.log, file=sys.stderr)  # noqa: T201
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)  # noqa: T201
    before, after = result.document_format
    old, new = result.framework
    print(  # noqa: T201
        f"{result.root}: document format {before}"
        + (" (current)" if before == after else f" -> {after}")
        + f"; framework {old or 'unknown'} -> {new or 'unknown'}"
    )
    verb = "would be " if args.dry_run else ""
    for label, paths in (
        ("added", result.added),
        ("updated", result.updated),
        ("removed", result.removed),
    ):
        for path in paths:
            print(f"  {verb}{label}: {path}")  # noqa: T201
    if not result.changed:
        print("  nothing to change")  # noqa: T201
    elif not args.dry_run:
        print(  # noqa: T201
            "Review the diff, then run `scenario-document export` to build a "
            "new wheelhouse."
        )
    return 0


def _lock_template(args: argparse.Namespace) -> int:
    from .package_export import PackageExportError  # noqa: PLC0415
    from .package_lock import make_lock_template  # noqa: PLC0415

    out = Path(args.output).expanduser()
    _check_file(out)
    scratch = Path(tempfile.mkdtemp(prefix="scenario-lock-template-"))
    try:
        template = make_lock_template(str(scratch))
    except PackageExportError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        if exc.log:
            print(exc.log, file=sys.stderr)  # noqa: T201
        return 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    _write(out, template.to_json())
    print(  # noqa: T201
        f"Wrote {out} ({template.distribution}, framework "
        f"{template.framework_version}, pinned by {template.pin['source']})"
    )
    return 0


def _tolerance(text: str) -> float:
    """A ``compare-runs`` tolerance: a number >= 0, ``inf`` included.

    NaN passed every drift and a negative tolerance broke identical runs
    (#3728); refused as a usage error, as ``scenario-difftest`` does.
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {text!r}") from None
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"must be a number >= 0, not {value:g}")
    return value


def _compare_runs(args: argparse.Namespace) -> int:
    from .run_comparison import RunReadError, compare_runs  # noqa: PLC0415

    tolerances = {
        name: value
        for name, value in (
            ("position_tolerance", args.position_tolerance),
            ("time_tolerance", args.time_tolerance),
        )
        if value is not None
    }
    try:
        comparison = compare_runs(args.before, args.after, **tolerances)
    except RunReadError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 2
    if args.json:
        print(comparison.to_json())  # noqa: T201
    else:
        for line in comparison.breaking:
            print(f"breaking: {line}")  # noqa: T201
        for line in comparison.notes:
            print(f"note: {line}")  # noqa: T201
        print(  # noqa: T201
            "compatible: the runs are the same scenario"
            if comparison.compatible
            else "incompatible: the runs differ as scenarios"
        )
    return 0 if comparison.compatible else 1


def _schema(args: argparse.Namespace) -> int:
    from .editor_schema import dump_editor_schema  # noqa: PLC0415

    text = dump_editor_schema()
    if args.output in (None, "-"):
        sys.stdout.write(text)
        return 0
    path = Path(args.output).expanduser()
    _write(path, text)
    print(f"Wrote {path}", file=sys.stderr)  # noqa: T201
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The ``scenario-document`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="scenario-document",
        description="Validate, export, migrate or compile a Scenario IR document "
        "(the web Scenario Editor's YAML), upgrade an exported package, "
        "import a scenario_simulator_v2 scenario, or write the editor's schema "
        "(docs/scenario_editor.md).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    document_help = "the scenario document (YAML)"

    validate = commands.add_parser(
        "validate", help="run the framework's validator on a document"
    )
    validate.add_argument("document", help=document_help)
    validate.set_defaults(handler=_validate)

    export = commands.add_parser(
        "export",
        help="export a document as a Scenario Package and its wheelhouse",
    )
    export.add_argument("document", help=document_help)
    export.add_argument(
        "-o",
        "--output",
        type=_output,
        default=".",
        help="a directory to write the package and its wheelhouse into "
        "(default: the current directory), or a .zip to write the wheelhouse "
        "to as an archive",
    )
    export.add_argument(
        "--dev-mode",
        action="store_true",
        help="allow a local-path dependency on the framework (not portable; "
        "the manifest says so)",
    )
    export.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="do not run `uv sync --locked` against the generated lockfile",
    )
    export.add_argument(
        "--no-tests",
        dest="run_tests",
        action="store_false",
        help="do not run the generated package's own tests",
    )
    export.add_argument(
        "--no-upgrade-workflow",
        dest="upgrade_workflow",
        action="store_false",
        help="leave out .github/workflows/upgrade-scenario-package.yml, the "
        "workflow that opens a pull request upgrading the package to each new "
        "release",
    )
    export.add_argument(
        "--repository",
        metavar="URL",
        default=None,
        help="where the package will be on GitHub (owner/name, or the URL of "
        "its folder): its README then links the scenario to the published "
        "Scenario Editor",
    )
    export.add_argument(
        "--force",
        action="store_true",
        help="replace what an earlier export left at the output",
    )
    export.add_argument(
        "-v", "--verbose", action="store_true", help="print the tools' log"
    )
    export.set_defaults(handler=_export)

    migrate = commands.add_parser(
        "migrate",
        help="rewrite a document written in an older format in the current one",
    )
    migrate.add_argument("document", help=document_help)
    where = migrate.add_mutually_exclusive_group()
    where.add_argument(
        "-o",
        "--output",
        type=_output,
        default=None,
        help="the file to write (default: standard output)",
    )
    where.add_argument(
        "-i",
        "--in-place",
        action="store_true",
        help="rewrite the document itself; one already in the current format "
        "is left as it is",
    )
    migrate.set_defaults(handler=_migrate)

    upgrade = commands.add_parser(
        "upgrade",
        help="re-export an exported Scenario Package with this framework, "
        "replacing only the files the export generates",
    )
    upgrade.add_argument(
        "package", help="the package's directory (holding scenario/manifest.yaml)"
    )
    upgrade.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="list what would change, and change nothing",
    )
    upgrade.add_argument(
        "--dev-mode",
        action="store_true",
        help="allow a local-path dependency on the framework (not portable; "
        "the manifest says so)",
    )
    upgrade.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="do not run `uv sync --locked` against the new lockfile",
    )
    upgrade.add_argument(
        "--no-tests",
        dest="run_tests",
        action="store_false",
        help="do not run the package's own tests",
    )
    upgrade.add_argument(
        "--upgrade-workflow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="add (or, with --no-upgrade-workflow, remove) the workflow that "
        "upgrades the package on a schedule (default: as the package has it)",
    )
    upgrade.add_argument(
        "--repository",
        metavar="URL",
        default=None,
        help="where the package is on GitHub (owner/name, or the URL of its "
        "folder), for the table of scenarios in its README (default: as its "
        "manifest says, or the origin of the Git checkout it is committed in)",
    )
    upgrade.add_argument(
        "--lock-template",
        metavar="FILE",
        default=None,
        help="lock without uv, from this release's lock template (what the "
        "Scenario Editor does in the browser; see lock-template)",
    )
    upgrade.add_argument(
        "-v", "--verbose", action="store_true", help="print the tools' log"
    )
    upgrade.set_defaults(handler=_upgrade)

    template = commands.add_parser(
        "lock-template",
        help="lock a package of this release, as the template the Scenario "
        "Editor locks upgraded packages from",
    )
    template.add_argument(
        "-o",
        "--output",
        type=_output,
        required=True,
        help="the template file to write (JSON)",
    )
    template.set_defaults(handler=_lock_template)

    compare = commands.add_parser(
        "compare-runs",
        help="compare two runs of a scenario (before and after an upgrade): "
        "exit status 1 when they differ as scenarios",
    )
    compare.add_argument("before", help="the first run's output directory")
    compare.add_argument("after", help="the second run's output directory")
    compare.add_argument(
        "--position-tolerance",
        type=_tolerance,
        default=None,
        metavar="M",
        help="how far an actor may drift at the same simulated time, metres "
        "(default: 0.5)",
    )
    compare.add_argument(
        "--time-tolerance",
        type=_tolerance,
        default=None,
        metavar="S",
        help="how far apart a condition may first hold, and the runs end, "
        "seconds (default: 0.5)",
    )
    compare.add_argument(
        "--json", action="store_true", help="print the comparison as JSON"
    )
    compare.set_defaults(handler=_compare_runs)

    compile_ = commands.add_parser(
        "compile", help="print the Hydra config a document runs as"
    )
    compile_.add_argument("document", help=document_help)
    compile_.set_defaults(handler=_compile)

    schema = commands.add_parser(
        "schema", help="write the web Scenario Editor's schema as JSON"
    )
    schema.add_argument(
        "-o",
        "--output",
        type=_output,
        default=None,
        help="the file to write (default: standard output)",
    )
    schema.set_defaults(handler=_schema)

    from ..ssv2.cli import add_parser as add_import_ssv2  # noqa: PLC0415

    add_import_ssv2(commands)

    from .t4scene_import import add_parser as add_import_t4scene  # noqa: PLC0415

    add_import_t4scene(commands)

    from .t4scene_runs import add_parser as add_export_runs  # noqa: PLC0415

    add_export_runs(commands)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of ``scenario-document``.

    Ctrl-C prints one line, not a traceback, and exits 130 (#2778)."""
    try:
        args = build_parser().parse_args(argv)
        handler = args.handler
        status: int = handler(args)
    except _OutputError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    except KeyboardInterrupt:
        print("scenario-document: interrupted", file=sys.stderr)  # noqa: T201
        return 130
    return status


if __name__ == "__main__":
    sys.exit(main())
