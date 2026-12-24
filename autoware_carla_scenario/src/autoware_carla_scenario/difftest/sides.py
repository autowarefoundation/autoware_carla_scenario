"""The two sides of a difftest, and how each is run on mini-carla.

A side is given as

* ``DIR`` holding a ``pyproject.toml`` -- a scenario package's working tree,
  as it is;
* ``DIR@REV`` -- the package in *DIR* as git revision *REV* of the
  repository holding it (``git archive``, so the repository is not touched:
  no worktree, no checkout); *DIR* may be a subdirectory of the repository;
* any other ``DIR`` -- runs already made (a batch, a multirun or a single
  run's directory), compared as they are.

A package side is installed without its dependencies into a directory of its
own (``uv pip install --no-deps --target``, else pip), which the run puts
first on ``PYTHONPATH``: the side's package shadows any other copy of it, and
every other module -- the framework above all -- is the one of the
environment the command runs in.  So the two sides differ only by the
package.  A dependency a side has that the environment lacks fails its run.

The run is the ``scenario`` command (``autoware_carla_scenario.examples.run``
run as ``__main__`` by ``module_command``, which keeps ``--cwd`` off
``sys.path``) with ``--multirun``, the overrides
given and ``server.backend=mini_carla``, writing its sweep (or batch) into the
side's directory.  ``scenario`` starts itself again with the client
mini-carla needs.  The sides run one after the other: each starts its own
mini-carla on ``server.port`` and stops it when it ends.
"""

from __future__ import annotations

import errno
import io
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..git_env import git_environment
from ..hydra_override import OutputDirRefused, quote_output_dir, refuse_interpolation

__all__ = [
    "MINI_CARLA_OVERRIDE",
    "RUN_MODULE",
    "Side",
    "SideError",
    "install_package",
    "parse_side",
    "run_command",
    "run_side",
]

#: The module of the ``scenario`` command.
RUN_MODULE = "autoware_carla_scenario.examples.run"

#: What selects mini-carla, on the command line of both sides.
MINI_CARLA_OVERRIDE = "server.backend=mini_carla"


class SideError(RuntimeError):
    """A side that cannot be prepared or run."""


@dataclass(frozen=True)
class Side:
    """One side as given on the command line."""

    #: ``base`` or ``candidate``.
    name: str
    #: What was given (``.``, ``.@main``, ``runs/v1``).
    spec: str
    #: The directory (the package's, or the runs').
    path: Path
    #: The git revision, for ``DIR@REV``.
    revision: str | None = None

    @property
    def is_package(self) -> bool:
        return self.revision is not None or (self.path / "pyproject.toml").is_file()


def parse_side(name: str, spec: str) -> Side:
    """*spec* (``DIR``, ``DIR@REV``) as side *name*."""
    path = Path(spec).expanduser()
    if not path.is_dir() and "@" in spec:
        # The last ``@`` that leaves a directory before it: a revision may
        # hold one of its own (``HEAD@{1}``, ``@{upstream}``, #3200), and a
        # directory may too (``u@x/pkg@HEAD``).
        at = spec.rfind("@")
        while at != -1:
            directory, revision = spec[:at], spec[at + 1 :]
            if revision and Path(directory or ".").expanduser().is_dir():
                return Side(name, spec, Path(directory or ".").expanduser(), revision)
            at = spec.rfind("@", 0, at)
    if not path.is_dir():
        raise SideError(f"{name}: {spec}: no such directory")
    return Side(name, spec, path)


def _git(directory: Path, *args: str) -> bytes:
    """Run git in *directory*'s own repository: without the ``GIT_DIR``,
    ``GIT_WORK_TREE``, ... a git hook exports, which would point it at
    another (:func:`~..git_env.git_environment`, #4065)."""
    try:
        done = subprocess.run(  # noqa: S603 -- git with the user's revision
            ["git", "-C", str(directory), *args],  # noqa: S607
            check=True,
            capture_output=True,
            env=git_environment(),
        )
    except FileNotFoundError as exc:
        raise SideError("git is not installed") from exc
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode(errors="replace").strip()
        raise SideError(f"git {' '.join(args)}: {message}") from exc
    return done.stdout


#: ``tarfile``'s ``data`` filter, or None on a Python without one (3.10
#: before 3.10.12), where :func:`export_revision` checks the members itself.
_DATA_FILTER = getattr(tarfile, "data_filter", None)


def _outside(root: str, path: str) -> bool:
    """Whether *path*, relative to the real directory *root*, resolves out of
    it (through the links already written there too).

    A path through a loop of links (``s -> s``), or through a regular file
    (``a -> f/x``, ``f`` a file), is not out: the kernel cannot open it, so
    it reaches nothing (an archive cannot later turn the file into a
    directory), and the ``data`` filter keeps such a link too.

    Raises:
        OSError: a component cannot be read (a name too long):
            ``realpath`` would take it for no link (CVE-2025-4517), so it
            is refused rather than guessed (#3939).  Only where
            ``os.path.ALLOW_MISSING`` exists; elsewhere ``realpath`` is not
            strict, and this is not checked.
    """
    try:
        real = os.path.realpath(
            os.path.join(root, path), strict=getattr(os.path, "ALLOW_MISSING", False)
        )
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            return False
        raise
    return os.path.commonpath([root, real]) != root


def _export_filter(
    skipped: list[str],
) -> Callable[[tarfile.TarInfo, str], tarfile.TarInfo | None]:
    """The extraction filter of :func:`export_revision`.

    ``tarfile``'s ``data`` filter, except that a symbolic link to an absolute
    path or out of the export directory (which stands for the repository's
    root) is skipped -- named in *skipped* -- instead of refusing the whole
    archive (#3939): the working tree of a package may hold one (a link to a
    file of the host), and it installs.  Skipped, not kept, nor replaced by
    what it points at (which a ``DIR`` side's install would read): no link
    out of the export directory is left in it, and a link the package needs
    fails its install, as named in the side's log.  A link to a part of the
    repository that is not exported (``pkg/shared -> ../common``) stays
    inside, and is kept, dangling.  A hard link is skipped too: ``git
    archive`` writes none, and ``tarfile`` would extract one to a skipped
    member from the archive again, unfiltered.  A member whose own path
    leaves the export is refused, as by the ``data`` filter, which may also
    refuse a link that leaves only through other links: that side then
    exits 2 rather than skipping it.  On a Python without the ``data`` filter
    (3.10 before 3.10.12) these checks are all there is, as
    :func:`export_revision` runs them one member at a time, after the links
    before it are written.
    """

    def keep(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo | None:
        root = os.path.realpath(destination)
        if os.path.isabs(member.name) or _outside(root, member.name):
            raise tarfile.TarError(f"{member.name!r} would be written out of {root}")
        if member.islnk():
            skipped.append(f"a hard link: {member.name} -> {member.linkname}")
            return None
        if member.issym() and (
            os.path.isabs(member.linkname)
            or _outside(
                root, os.path.join(os.path.dirname(member.name), member.linkname)
            )
        ):
            skipped.append(
                f"a link out of the export: {member.name} -> {member.linkname}"
            )
            return None
        if _DATA_FILTER is not None:
            return _DATA_FILTER(member, destination)  # type: ignore[no-any-return]
        if not (member.isfile() or member.isdir() or member.issym()):
            raise tarfile.TarError(
                f"{member.name!r} is not a file, a directory or a link"
            )
        return member

    return keep


def _remove_links_out(destination: Path, skipped: list[str]) -> None:
    """Remove from *destination* every symbolic link that resolves out of it,
    naming each in *skipped*.

    A link checked inside when it was written may leave once a later one is
    (``x -> d/../..``, then ``d -> .``): the ``data`` filter does not look
    back, nor do the checks of a Python without it (#3939).  Removing one
    may make another leave that went through it, so the walk is repeated
    until it removes nothing.  It walks the real *destination*: a relative
    one would not be found again from it.
    """
    root = os.path.realpath(destination)
    removed = True
    while removed:
        removed = False
        for directory, directories, files in os.walk(root):
            for name in directories + files:
                path = os.path.join(directory, name)
                if os.path.islink(path) and _outside(root, path):
                    skipped.append(
                        "a link out of the export: "
                        f"{os.path.relpath(path, root)} -> {os.readlink(path)}"
                    )
                    os.unlink(path)
                    removed = True


def export_revision(side: Side, destination: Path, log: Path | None = None) -> Path:
    """The package of *side* (``DIR@REV``) as of its revision, written under
    *destination*; returns the package's directory there.

    A link to an absolute path or out of *destination*, and a hard link, are
    skipped (#3939), and named in *log* when one is given
    (:func:`_export_filter`, :func:`_remove_links_out`).

    Raises:
        SideError: git failed, *DIR* is not in its repository's work tree
            (#4068), the archive could not be unpacked (#3939), or the
            revision has no ``pyproject.toml`` in *DIR*.
    """
    assert side.revision is not None
    top = Path(_git(side.path, "rev-parse", "--show-toplevel").decode().strip())
    try:
        relative = side.path.resolve().relative_to(top.resolve())
    except ValueError as exc:
        # A repository whose ``core.worktree`` is elsewhere (#4068): not a
        # traceback and exit 1, "a case differs".
        raise SideError(
            f"{side.name}: {side.spec}: not in its repository's work tree ({top})"
        ) from exc
    commit = _git(side.path, "rev-parse", "--verify", f"{side.revision}^{{commit}}")
    archive = _git(
        top, "archive", "--format=tar", commit.decode().strip(), "--", str(relative)
    )
    skipped: list[str] = []
    keep = _export_filter(skipped)
    # A RecursionError too: ``realpath`` recurses on a chain of links on
    # Python 3.10-3.12.
    failure: BaseException | None = None
    try:
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if _DATA_FILTER is not None:
                tar.extractall(destination, filter=keep)
            else:
                # Python 3.10 before 3.10.12: no ``filter``.  A generator,
                # so that each member is checked after the ones before it
                # are written.  ``fully_trusted`` where a test takes this
                # branch on a Python that has filters: 3.14 would apply its
                # default, ``data``, instead of these checks alone.
                members = (
                    member
                    for member in tar.getmembers()
                    if keep(member, str(destination)) is not None
                )
                if hasattr(tarfile, "fully_trusted_filter"):
                    tar.extractall(destination, members, filter="fully_trusted")  # noqa: S202
                else:
                    tar.extractall(destination, members)  # noqa: S202
    except (tarfile.TarError, OSError, RecursionError) as exc:
        failure = exc
    # Also when the extraction failed partway: no link out of the export is
    # left in it either way.  An error here does not hide the first one.
    try:
        _remove_links_out(destination, skipped)
    except (OSError, RecursionError) as exc:
        failure = failure or exc
    if failure is not None:
        raise SideError(
            f"{side.name}: {side.spec}: cannot unpack: {failure}"
        ) from failure
    if log is not None and skipped:
        # An OSError here is :func:`run_side`'s "cannot prepare".
        with log.open("a", encoding="utf-8") as out:
            for entry in skipped:
                out.write(f"skipped {entry}\n")
    package = destination / relative
    if not (package / "pyproject.toml").is_file():
        raise SideError(
            f"{side.name}: {side.spec}: no pyproject.toml at {relative} "
            f"in {side.revision}"
        )
    return package


def install_package(package: Path, target: Path, log: Path) -> None:
    """Install *package* without its dependencies into *target*.

    The installer runs without the ``GIT_DIR``, ``GIT_WORK_TREE``, ... a git
    hook exports (:func:`~..git_env.git_environment`): a build backend that
    asks git for the version (setuptools-scm, hatch-vcs) would otherwise read
    the hook's repository (#4068).
    """
    if target.exists():
        shutil.rmtree(target)
    uv = shutil.which("uv")
    if uv is not None:
        command = [
            uv,
            "pip",
            "install",
            "--no-deps",
            "--python",
            sys.executable,
            "--target",
            str(target),
            str(package),
        ]
    else:
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(target),
            str(package),
        ]
    with log.open("a", encoding="utf-8") as out:
        out.write(f"$ {shlex.join(command)}\n")
        out.flush()
        done = subprocess.run(  # noqa: S603 -- the installer, on a path given
            command,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=False,
            env=git_environment(),
        )
    if done.returncode != 0:
        raise SideError(f"installing {package} failed: see {log}")


def module_command(module: str, args: list[str]) -> list[str]:
    """``python -m module args``, but with the working directory off
    ``sys.path``.

    ``-m`` puts the working directory (``--cwd``) first on ``sys.path``,
    ahead of the side's install on ``PYTHONPATH``, so a package run from its
    own root imported its working tree on both sides, which then compared
    alike (#3271).  This command drops it before running the module as
    ``-m`` does, on every Python (``-P`` is 3.11's); a run that starts
    itself again (``sys.orig_argv``) starts the same way.
    """
    code = (
        "import runpy, sys\n"
        "if sys.path[:1] == ['']:\n"
        "    del sys.path[0]\n"
        f"runpy.run_module({module!r}, run_name='__main__', alter_sys=True)\n"
    )
    return [sys.executable, "-c", code, *args]


def run_command(overrides: list[str], runs: Path) -> list[str]:
    """The ``scenario`` command line of a side writing its runs to *runs*.

    Raises:
        OutputDirRefused: *runs* holds a ``${``
            (:func:`~..hydra_override.refuse_interpolation`).
    """
    return module_command(
        RUN_MODULE,
        [
            "--multirun",
            *overrides,
            MINI_CARLA_OVERRIDE,
            # Quoted when it is not a plain path: a `--workdir` holding
            # `(`, `,`, `'` or `=` would otherwise be misread by Hydra (#3237);
            # one holding `${` is refused (#3665).
            f"hydra.sweep.dir={quote_output_dir(runs, 'the runs directory')}",
            f"hydra.run.dir={quote_output_dir(runs, 'the runs directory')}",
        ],
    )


def run_side(
    side: Side,
    overrides: list[str],
    workdir: Path,
    cwd: Path,
    timeout_s: float | None = None,
) -> Path:
    """Prepare and run *side* under *workdir*; return its runs' directory.

    A side of runs already made is returned as it is.  A package side's
    install and run are logged to ``{workdir}/{side}.log``.

    Raises:
        SideError: *workdir* holds a ``${`` (refused before anything is
            written, #3665), or the side could not be prepared (an
            ``OSError`` too, #3939) or run.
    """
    if not side.is_package:
        return side.path
    try:
        refuse_interpolation(
            (workdir / side.name / "runs").resolve(), "the runs directory"
        )
    except OutputDirRefused as exc:
        raise SideError(f"{side.name}: {exc}") from exc
    root = workdir / side.name
    log = workdir / f"{side.name}.log"
    try:
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        log.write_text("", encoding="utf-8")
        package = (
            export_revision(side, root / "source", log)
            if side.revision is not None
            else side.path
        )
        site = root / "site"
        install_package(package.resolve(), site, log)
    except OSError as exc:
        # Not a traceback and exit 1, "a case differs" (#3939).
        raise SideError(f"{side.name}: {side.spec}: cannot prepare: {exc}") from exc
    runs = root / "runs"
    # Without a git hook's repository either (#4068): the run's own git
    # commands are the side's code, which may predate git_environment.
    env = git_environment()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(site)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    command = run_command(overrides, runs.resolve())
    with log.open("a", encoding="utf-8") as out:
        out.write(f"$ {shlex.join(command)}\n")
        out.flush()
        try:
            subprocess.run(  # noqa: S603 -- this interpreter, the scenario CLI
                command,
                cwd=cwd,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise SideError(
                f"{side.name}: the run took more than {timeout_s:g}s: see {log}"
            ) from exc
        except OSError as exc:
            raise SideError(f"{side.name}: the run did not start: {exc}") from exc
    # A case that failed or raised exits non-zero too: the runs decide.
    if not runs.is_dir():
        raise SideError(f"{side.name}: the run wrote nothing: see {log}")
    return runs
