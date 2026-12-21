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

import io
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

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
    try:
        done = subprocess.run(  # noqa: S603 -- git with the user's revision
            ["git", "-C", str(directory), *args],  # noqa: S607
            check=True,
            capture_output=True,
        )
    except FileNotFoundError as exc:
        raise SideError("git is not installed") from exc
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode(errors="replace").strip()
        raise SideError(f"git {' '.join(args)}: {message}") from exc
    return done.stdout


def export_revision(side: Side, destination: Path) -> Path:
    """The package of *side* (``DIR@REV``) as of its revision, written under
    *destination*; returns the package's directory there."""
    assert side.revision is not None
    top = Path(_git(side.path, "rev-parse", "--show-toplevel").decode().strip())
    relative = side.path.resolve().relative_to(top.resolve())
    commit = _git(side.path, "rev-parse", "--verify", f"{side.revision}^{{commit}}")
    archive = _git(
        top, "archive", "--format=tar", commit.decode().strip(), "--", str(relative)
    )
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(destination, filter="data")
        else:  # Python 3.10 before 3.10.12: a git archive of the user's own repository
            tar.extractall(destination)  # noqa: S202
    package = destination / relative
    if not (package / "pyproject.toml").is_file():
        raise SideError(
            f"{side.name}: {side.spec}: no pyproject.toml at {relative} "
            f"in {side.revision}"
        )
    return package


def install_package(package: Path, target: Path, log: Path) -> None:
    """Install *package* without its dependencies into *target*."""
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
            command, stdout=out, stderr=subprocess.STDOUT, check=False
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
            written, #3665), or the side could not be prepared or run.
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
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    log = workdir / f"{side.name}.log"
    log.write_text("", encoding="utf-8")
    package = (
        export_revision(side, root / "source")
        if side.revision is not None
        else side.path
    )
    site = root / "site"
    install_package(package.resolve(), site, log)
    runs = root / "runs"
    env = dict(os.environ)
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
