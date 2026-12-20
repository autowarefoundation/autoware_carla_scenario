"""The text a SLURM batch hands to SLURM, and reads back from it (docs/slurm.md).

The job script every task of a submission runs (:func:`job_script`), the
``sbatch`` command line submitting it (:func:`sbatch_command`), and the
script and command line of the job collecting the batch after its array
(:func:`collect_script`, :func:`_collect_command`), which sets its
environment up as the tasks' does; and the state of each
task ``squeue`` lists (:func:`squeue_task_states`).  Plain text from the
launcher's settings and what they read of the batch's manifest
(:class:`ScriptInputs`), with nothing of SLURM or of the manifest's JSON:
:mod:`.submit` writes them with :func:`_write_script` and runs them.

Also where the launcher's files of a batch are (:class:`BatchPaths`, with the
indices of the submissions it holds) and the SHA-256 of a file
(:func:`file_sha256`), which :mod:`.manifest` builds on (#1648).
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

from .settings import SlurmSettings, _is_env_name

__all__ = [
    "CLI_MODULE",
    "REMOTE_EARLY_OUTPUT_DIR",
    "WORKER_MODULE",
    "BatchPaths",
    "ScriptInputs",
    "collect_script",
    "file_sha256",
    "job_script",
    "relative_batch_dir",
    "sbatch_command",
    "squeue_task_states",
]

#: How the worker is started in the job.
WORKER_MODULE = "autoware_carla_scenario.slurm.worker"
#: The light command line the collect job runs.
CLI_MODULE = "autoware_carla_scenario.slurm.cli"

#: Where sbatch puts a ``remote_cwd`` job's output until the job script sends
#: it to the batch's ``slurm/logs/``: the batch's path on the node is not known
#: on the submit host, and ``/tmp`` is a directory every node has.  Only what
#: comes before the job reaches its working directory, and what SLURM itself
#: writes (a time limit, a cancel), is left there.
REMOTE_EARLY_OUTPUT_DIR = "/tmp"


def file_sha256(path: Path) -> str:
    """The SHA-256 of the file *path*, hex."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        block = stream.read(1 << 20)
        while block:
            digest.update(block)
            block = stream.read(1 << 20)
    return digest.hexdigest()


def _write_script(path: Path, text: str) -> None:
    """Write *text* to the job script *path*, making its directory if missing.

    Only the user's, as it exports the recorded environment: once written,
    the script (or the file a symlink there points to) is made mode 0o700,
    whatever the umask.  A script this creates is created with that mode
    (less the umask), so no other user (root aside) can open it at any time.
    One already there is truncated and written with the mode it had, which
    may let others read it until the chmod: ``os.open``'s mode applies only
    when it creates the file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)
    path.chmod(0o700)


@dataclass(frozen=True)
class BatchPaths:
    """Where the launcher's files of the batch in *batch_dir* are.

    The paths, and which submissions the batch holds:
    :class:`~autoware_carla_scenario.slurm.manifest.BatchLayout` derives from
    it, and reads the files.

    With *own_files* (#2549), the batch's records are read only when they
    are their own: neither the file nor a directory between it and
    *batch_dir* (``slurm``, ``slurm/results``, ...) is a symbolic link,
    which may name a file outside the directory a tool serves
    (:meth:`own`).  One that is not is taken as missing.  The
    ``scenario-slurm`` commands follow links, as they always have, unless
    given ``--own-files``.
    """

    batch_dir: Path
    own_files: bool = False

    @property
    def root(self) -> Path:
        return self.batch_dir / "slurm"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    def submission(self, index: int) -> Path:
        return self.root / "submissions" / f"{index}.json"

    def job_script(self, index: int) -> Path:
        return self.root / "jobs" / f"{index}.sh"

    def task(self, submission: int, task: int) -> Path:
        return self.root / "tasks" / f"{submission}-{task}.json"

    def task_port(self, submission: int, task: int) -> Path:
        """The CARLA RPC port task *task* holds (the job's leak guard reads it)."""
        return self.root / "tasks" / f"{submission}-{task}.port"

    @property
    def start_lock(self) -> Path:
        """When the batch's last task started (``launcher.start_stagger_seconds``)."""
        return self.root / "start.lock"

    def result(self, case: int) -> Path:
        return self.root / "results" / f"{case}.json"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def own(self, path: Path) -> bool:
        """Whether the batch's file *path* may be read: always, unless
        *own_files*; then only when neither *path* nor a directory between
        it and *batch_dir* is a symbolic link."""
        if not self.own_files:
            return True
        probe = path
        while probe != self.batch_dir and probe != probe.parent:
            if probe.is_symlink():
                return False
            probe = probe.parent
        return True

    def submissions(self) -> list[int]:
        """The indices of the batch's submissions, in order (none under a
        ``slurm/submissions`` that is not the batch's own: :meth:`own`)."""
        directory = self.root / "submissions"
        if not directory.is_dir() or not self.own(directory):
            return []
        return sorted(
            int(p.stem)
            for p in directory.glob("*.json")
            if p.stem.isascii() and p.stem.isdigit()
        )

    def next_submission(self) -> int:
        """The index after the batch's last submission.  Not reserved: two
        submitters may both be told it
        (:meth:`~autoware_carla_scenario.slurm.manifest.BatchLayout.reserve_submission`)."""
        existing = self.submissions()
        return existing[-1] + 1 if existing else 0


class ScriptInputs(NamedTuple):
    """What the scripts read of the batch's manifest (``slurm/manifest.json``).

    :mod:`.submit` reads it off the manifest.
    """

    #: The submitting interpreter (``launcher.python`` overrides it).
    python: str
    #: The directory the batch was submitted from.
    cwd: str
    #: The submitting shell's variables the jobs set again
    #: (``launcher.env_passthrough``).
    env: dict[str, str]
    #: The batch's directory under ``launcher.remote_cwd``; ``None`` for a
    #: batch submitted without it.
    batch_dir_relative: Optional[str]


def relative_batch_dir(batch_dir: Path, cwd: str) -> str:
    """*batch_dir* relative to *cwd*, as the jobs of a ``remote_cwd`` batch
    find it under their working directory.

    Raises:
        ValueError: *batch_dir* is not under *cwd*.
    """
    base = Path(cwd).resolve()
    target = (base / batch_dir).resolve()
    try:
        relative = target.relative_to(base)
    except ValueError:
        raise ValueError(
            f"launcher.remote_cwd: the batch's output directory {target} is not "
            f"under the directory scenario runs in ({base}), which the nodes see "
            "at launcher.remote_cwd; run scenario from that directory (the "
            "submit host's mount of it) with the outputs under it "
            "(docs/slurm.md)"
        ) from None
    if relative == Path("."):
        raise ValueError(
            "launcher.remote_cwd: the batch's output directory is the directory "
            f"scenario runs in ({base}); it must be a directory under it"
        )
    return relative.as_posix()


def _shell_path(path: str) -> str:
    """*path* as one shell word, its leading ``~`` the job user's ``$HOME``."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        rest = path[2:].lstrip("/")
        return '"$HOME"/' + shlex.quote(rest) if rest else '"$HOME"'
    return shlex.quote(path)


def _comment_text(text: str) -> str:
    """*text* as part of one ``#`` comment line of a script: each line break
    written ``\\n`` or ``\\r``, so no path can end the comment and put a
    command on a line of its own (#2740)."""
    return text.replace("\r", "\\r").replace("\n", "\\n")


def _remote_dir(remote_cwd: str) -> str:
    """``launcher.remote_cwd`` as one shell word: relative to ``$HOME``."""
    if remote_cwd.startswith("/") or remote_cwd.startswith("~"):
        return _shell_path(remote_cwd)
    return '"$HOME"/' + shlex.quote(remote_cwd)


def _remote_prologue(
    manifest: ScriptInputs, settings: SlurmSettings, log: str
) -> list[str]:
    """The lines a ``remote_cwd`` job starts with: to its working directory
    (``$WORKDIR``) on the node, the batch's (``$BATCH_DIR``) under it, and its
    output to *log* in the batch's ``slurm/logs/``."""
    relative = manifest.batch_dir_relative
    if not relative or settings.remote_cwd is None:
        raise ValueError(
            "launcher.remote_cwd is set, but the batch's manifest has no "
            "batch_dir_relative: the batch was submitted without remote_cwd"
        )
    workdir = _remote_dir(settings.remote_cwd)
    return [
        "# launcher.remote_cwd: the submit host sees this file system at other",
        "# paths, so every path here is the node's.  The job user's home on",
        "# this node, from its passwd database: --export may have handed over",
        "# the submit host's $HOME.",
        'node_home=$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)',
        'if [ -n "$node_home" ]; then export HOME="$node_home"; fi',
        f"cd {workdir} || "
        f'{{ echo "launcher.remote_cwd: no directory "{workdir} >&2; exit 1; }}',
        "WORKDIR=$PWD",
        f'BATCH_DIR="$WORKDIR"/{shlex.quote(str(relative))}',
        "# The job's output from here on: the batch's logs.",
        f'exec >>"$BATCH_DIR"/slurm/logs/{log} 2>&1',
    ]


def _setup_lines(settings: SlurmSettings) -> list[str]:
    """``launcher.setup``, free to read unset variables: an environment
    script (``source /opt/ros/humble/setup.bash``, colcon's, Lmod's) often
    does, and under the job's ``set -u`` it would end the job before the
    worker starts, with no task status written (#2483)."""
    return ["set +u", *settings.setup, "set -u"]


def _exports(values: Mapping[str, str]) -> list[str]:
    """``export`` lines setting *values*, by name.

    A name is written as it is, so one no shell takes as a variable name is
    refused: it would be an error in the script, or a command (#1891).
    """
    lines: list[str] = []
    for name, value in sorted(values.items()):
        if not _is_env_name(name):
            raise ValueError(f"{name!r} is not an environment variable name")
        lines.append(f"export {name}={shlex.quote(value)}")
    return lines


def _passthrough_lines(manifest: ScriptInputs) -> list[str]:
    """The submitting shell's variables a job without ``remote_cwd`` sets
    again (``launcher.env_passthrough``)."""
    return [
        "",
        "# The submitting shell's environment, as it was (launcher.env_passthrough).",
        *_exports(manifest.env),
    ]


def _setup_and_env_lines(settings: SlurmSettings) -> list[str]:
    """``launcher.setup``, then ``launcher.env``: the lines every job (each
    task and the collect job) runs before it starts Python."""
    lines: list[str] = []
    if settings.setup:
        lines += ["", "# launcher.setup", *_setup_lines(settings)]
    if len(settings.env) > 0:
        lines += ["", "# launcher.env", *_exports(settings.env)]
    return lines


def job_script(
    layout: BatchPaths,
    manifest: ScriptInputs,
    settings: SlurmSettings,
    submission: int,
) -> str:
    """The shell script every task of submission *submission* runs."""
    python = _shell_path(settings.python or manifest.python)
    remote = settings.remote_cwd is not None
    batch = (
        f"{manifest.batch_dir_relative} under launcher.remote_cwd "
        f"{settings.remote_cwd}"
        if remote
        else str(layout.batch_dir)
    )
    lines = [
        "#!/bin/bash",
        "# autoware_carla_scenario: one task of a batch submitted with "
        "launcher=slurm (docs/slurm.md).",
        f"# Batch: {_comment_text(batch)}  submission: {submission}",
        "set -u",
        'TASK="${SLURM_ARRAY_TASK_ID:?this script runs as a SLURM array task}"',
    ]
    if remote:
        lines += [
            "",
            *_remote_prologue(
                manifest, settings, '"${SLURM_ARRAY_JOB_ID}_${TASK}.out"'
            ),
        ]
    else:
        # sbatch starts the job where it was run, which for a resubmit (from
        # the batch's directory) is not where the batch was
        # submitted from: launcher.setup (source .venv/bin/activate) runs in
        # the batch's working directory, as the worker does (#2483).
        lines += [
            "",
            "# The directory the batch was submitted from.",
            f"cd {shlex.quote(manifest.cwd)} || exit 1",
        ]
    lines += _passthrough_lines(manifest)
    if settings.headless:
        lines += [
            "",
            "# CARLA renders off-screen (launcher.headless).",
            "unset DISPLAY WAYLAND_DISPLAY",
        ]
    lines += _setup_and_env_lines(settings)
    if remote:
        port_file = f'"$BATCH_DIR"/slurm/tasks/{submission}-${{TASK}}.port'
        manifest_path = '"$BATCH_DIR"/slurm/manifest.json'
        workdir = '"$WORKDIR"'
    else:
        tasks_dir = layout.root / "tasks"
        port_file = f"{shlex.quote(str(tasks_dir))}/{submission}-${{TASK}}.port"
        manifest_path = shlex.quote(str(layout.manifest))
        workdir = shlex.quote(manifest.cwd)
    lines += [
        "",
        f"cd {workdir} || exit 1",
        f"PORT_FILE={port_file}",
        "",
        "# The worker runs in the background so that the signal SLURM sends",
        "# before the time limit (--signal=B:TERM) reaches it through this trap.",
        f"{python} -u -m {WORKER_MODULE} " f'{manifest_path} {submission} "$TASK" &',
        "child=$!",
        "trap 'kill -TERM \"$child\" 2>/dev/null' TERM INT USR1 USR2",
        "rc=0",
        "while :; do",
        '  wait "$child"; rc=$?',
        '  kill -0 "$child" 2>/dev/null || break',
        "done",
        "",
        "# The worker stops its CARLA however it ends, and removes the port file",
        "# once it has; if it was killed outright, its CARLA is stopped here:",
        "# what carries the port's marker, and the process group one of them",
        "# leads -- the server's, led by its watchdog, mini-carla's too.",
        'if [ -s "$PORT_FILE" ]; then',
        '  port=$(cat "$PORT_FILE")',
        '  marker="-carla-rpc-port=${port}( |$)"',
        "  # The groups whose leader carries the marker now: found again before",
        "  # the SIGKILL, as a group gone meanwhile may have left its id to",
        "  # another one.  Nothing here may stop the script under a set -e.",
        "  marked_groups() {",
        '    for pid in $(pgrep -f -- "$marker"); do',
        '      if [ "$(ps -o pgid= -p "$pid" | tr -d " ")" = "$pid" ]; then',
        '        printf " -%s" "$pid"',
        "      fi",
        "    done",
        "    true",
        "  }",
        "  groups=$(marked_groups)",
        '  if pkill -TERM -f -- "$marker"; then',
        '    [ -z "$groups" ] || kill -TERM -- $groups 2>/dev/null || true',
        "    sleep 5",
        "    groups=$(marked_groups)",
        '    [ -z "$groups" ] || kill -KILL -- $groups 2>/dev/null || true',
        '    pkill -KILL -f -- "$marker" || true',
        "  fi",
        '  rm -f "$PORT_FILE"',
        "fi",
        'exit "$rc"',
        "",
    ]
    return "\n".join(lines)


def _job_name(layout: BatchPaths, settings: SlurmSettings) -> str:
    if settings.job_name:
        return settings.job_name
    batch = layout.batch_dir
    return f"acs-{batch.parent.name}-{batch.name}"


def _sbatch_output_dir(directory: Path) -> str:
    """*directory* as the directory part of an ``sbatch --output`` pattern.

    sbatch expands ``%`` patterns over the whole filename, so each ``%`` of
    the directory is written ``%%``; and any ``\\`` in it turns expansion off
    for the whole filename (every task would write one literal
    ``%A_%a.out``), so a directory holding one is refused.

    Raises:
        ValueError: *directory* holds a ``\\``.
    """
    text = str(directory)
    if "\\" in text:
        raise ValueError(
            f"launcher=slurm: the batch's output directory {text} holds a "
            "backslash, which turns off sbatch's --output patterns (every task "
            "would write the same log); choose a directory without one"
        )
    return text.replace("%", "%%")


def _output_options(
    layout: BatchPaths, settings: SlurmSettings, name: str
) -> list[str]:
    """``sbatch --output`` (and ``--chdir``) of a job whose log is *name*.

    With ``remote_cwd`` neither the batch's path nor the job's working
    directory on the node is known here: the job starts in ``/tmp`` with its
    output there, and its script sends the output on to the batch's logs.
    """
    if settings.remote_cwd is None:
        return [f"--output={_sbatch_output_dir(layout.logs)}/{name}"]
    early = REMOTE_EARLY_OUTPUT_DIR
    return [f"--chdir={early}", f"--output={early}/acs-slurm-%u-{name}"]


def sbatch_command(
    layout: BatchPaths,
    settings: SlurmSettings,
    script: Path,
    tasks: int,
) -> list[str]:
    """The ``sbatch`` command line submitting *tasks* tasks of *script*."""
    array = f"0-{tasks - 1}"
    if settings.array_parallelism is not None:
        array += f"%{settings.array_parallelism}"
    command = [
        "sbatch",
        "--parsable",
        f"--job-name={_job_name(layout, settings)}",
        f"--array={array}",
        *_output_options(layout, settings, "%A_%a.out"),
        f"--export={settings.export}",
        f"--signal=B:TERM@{settings.signal_grace_seconds}",
    ]
    for flag, value in (
        ("partition", settings.partition),
        ("account", settings.account),
        ("qos", settings.qos),
        ("time", settings.time),
        ("mem", settings.mem),
        ("cpus-per-task", settings.cpus_per_task),
        ("gres", settings.gres),
    ):
        if value is not None:
            command.append(f"--{flag}={value}")
    command += list(settings.extra_sbatch_args)
    command.append(str(script))
    return command


def collect_script(
    manifest: ScriptInputs,
    settings: SlurmSettings,
    layout: Optional[BatchPaths] = None,
) -> str:
    """The script of the job collecting the batch once its array has ended.

    It sets the environment up as the tasks' :func:`job_script` does -- the
    submitting shell's variables, ``launcher.setup``, ``launcher.env`` -- so
    that ``launcher.python`` is the interpreter the tasks ran.  With
    ``remote_cwd`` every path is the node's; without it the script names the
    batch's directory, *layout*'s.
    """
    python = _shell_path(settings.python or manifest.python)
    lines = [
        "#!/bin/bash",
        "# autoware_carla_scenario: collects a batch submitted with "
        "launcher=slurm once its array has ended (docs/slurm.md).",
    ]
    if settings.remote_cwd is None:
        if layout is None:
            raise ValueError(
                "the collect script of a batch submitted without "
                "launcher.remote_cwd names the batch's directory: pass its layout"
            )
        lines += [
            f"# Batch: {_comment_text(str(layout.batch_dir))}",
            "set -u",
            *_passthrough_lines(manifest),
            *_setup_and_env_lines(settings),
            "",
            f"cd {shlex.quote(manifest.cwd)} || exit 1",
            f"exec {python} -m {CLI_MODULE} collect "
            f"{shlex.quote(str(layout.batch_dir))}",
            "",
        ]
        return "\n".join(lines)
    lines += [
        "# Batch: "
        + _comment_text(
            f"{manifest.batch_dir_relative} under launcher.remote_cwd "
            f"{settings.remote_cwd}"
        ),
        "set -u",
        "",
        *_remote_prologue(manifest, settings, '"collect-${SLURM_JOB_ID}.out"'),
    ]
    if len(manifest.env) > 0:
        lines += ["", "# launcher.env_passthrough", *_exports(manifest.env)]
    lines += _setup_and_env_lines(settings)
    lines += [
        "",
        'cd "$WORKDIR" || exit 1',
        f'exec {python} -m {CLI_MODULE} collect "$BATCH_DIR"',
        "",
    ]
    return "\n".join(lines)


def _collect_command(
    layout: BatchPaths,
    manifest: ScriptInputs,
    settings: SlurmSettings,
    job: str,
    script: Optional[Path] = None,
) -> list[str]:
    """The ``sbatch`` command of the job collecting the batch after *job*: it
    runs *script* (:func:`collect_script`)."""
    if script is None:
        raise ValueError("the collect job runs a script (collect_script)")
    command = [
        "sbatch",
        "--parsable",
        f"--job-name={_job_name(layout, settings)}-collect",
        f"--dependency=afterany:{job}",
        *_output_options(layout, settings, "collect-%j.out"),
        f"--export={settings.export}",
        "--cpus-per-task=1",
    ]
    if settings.remote_cwd is None:
        command.append(f"--chdir={manifest.cwd}")
    for flag, value in (
        ("partition", settings.partition),
        ("account", settings.account),
        ("qos", settings.qos),
        ("mem", settings.collect_mem),
    ):
        if value is not None:
            command.append(f"--{flag}={value}")
    command.append(str(script))
    return command


_TASK_RANGE = re.compile(r"^(\d+)_\[([^\]]*)\]$")


def _expand_ranges(spec: str) -> list[int]:
    """``0-3,5`` (``%K`` dropped) as its task ids."""
    spec = spec.split("%", 1)[0]
    tasks: list[int] = []
    for part in spec.split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        tasks.extend(range(int(first), int(last or first) + 1))
    return tasks


def squeue_task_states(job: str, output: str) -> dict[int, str]:
    """The state of each task of array *job* in *output*, what
    ``squeue -h -r -j <job> -o "%i %T"`` printed: ``<job>_<task> <state>``
    a line, or ``<job>_[<ranges>] <state>`` for pending tasks squeue did not
    split."""
    states: dict[int, str] = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        job_task, state = parts[0], parts[1]
        ranged = _TASK_RANGE.match(job_task)
        if ranged:
            # Another job's line is not this job's, as below (#2183).
            if ranged.group(1) != str(job):
                continue
            for task in _expand_ranges(ranged.group(2)):
                states[task] = state
            continue
        head, _, task_id = job_task.partition("_")
        if head == str(job) and task_id.isascii() and task_id.isdigit():
            states[int(task_id)] = state
    return states
