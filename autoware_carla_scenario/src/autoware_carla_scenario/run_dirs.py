"""What a run's Hydra command line asks for, and the run directory it gets.

Whether an argv asks Hydra for a multirun (:func:`multirun_requested_in_argv`),
selects the lanelet sweeper (:func:`lanelet_sweeper_requested_in_argv`), asks
for no job at all (:func:`asks_for_no_job`) or names a directory itself
(:func:`sets_hydra_key`), and the Hydra-style timestamped directory reserved
for a run, a run's alone (:func:`reserve_timestamped_dir`, #1223, #1359).

Used by ``examples.run``, which reserves the directory of a ``scenario``
run, sweep or batch before Hydra starts.  Split out of
``examples.run``, which needs Hydra and omegaconf.  The
callers read the clock (``datetime.now()``) and pass it in.  So are why a
directory a batch is told to write to cannot be its own
(:func:`_batch_output_dir_refusal`, #2294) and the removal of a reserved
directory nothing was written in (:func:`_remove_if_empty`), ``examples.run``'s
(#2306).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

__all__ = [
    "HYDRA_NO_JOB_FLAGS",
    "asks_for_no_job",
    "hydra_flags",
    "is_multirun_mode_override",
    "lanelet_sweeper_requested_in_argv",
    "multirun_requested_in_argv",
    "reserve_timestamped_dir",
    "sets_hydra_key",
    "timestamped_dir",
]


#: Hydra's command-line flags that print something and run no job: a run
#: directory reserved for them would be left empty.
HYDRA_NO_JOB_FLAGS = (
    "--help",
    "-h",
    "--hydra-help",
    "--version",
    "--cfg",
    "-c",
    "--info",
    "-i",
    "--shell-completion",
    "-sc",
)


#: Hydra's own flags by their long names, and whether each takes a value
#: (``hydra._internal.utils.get_args_parser``).
_HYDRA_LONG_FLAGS: dict[str, bool] = {
    "--help": False,
    "--hydra-help": False,
    "--version": False,
    "--cfg": True,
    "--resolve": False,
    "--package": True,
    "--run": False,
    "--multirun": False,
    "--shell-completion": False,
    "--config-path": True,
    "--config-name": True,
    "--config-dir": True,
    "--experimental-rerun": True,
    "--info": True,
}

#: Hydra's short flags and the long flag each is.
_HYDRA_SHORT_FLAGS: dict[str, str] = {
    "-h": "--help",
    "-c": "--cfg",
    "-p": "--package",
    "-r": "--run",
    "-m": "--multirun",
    "-sc": "--shell-completion",
    "-cp": "--config-path",
    "-cn": "--config-name",
    "-cd": "--config-dir",
    "-i": "--info",
}


def hydra_flags(arg: str) -> tuple[str, ...]:
    """The Hydra flags, by their long names, that the one argument *arg* gives.

    Read as Hydra's argparse parser reads it (#3278).  That parser keeps
    argparse's ``allow_abbrev``, so:

    - a unique prefix of a long flag is that flag (``--multi`` is
      ``--multirun``, ``--cf`` is ``--cfg``);
    - a short flag may have its value attached (``-cjob`` is ``--cfg job``);
    - a short flag that takes no value may have more short flags attached
      (``-rm`` is ``--run --multirun``).

    ``()`` for an override, a value, or an argument Hydra would refuse
    (``--c``, which is the prefix of four flags).
    """
    if len(arg) < 2 or not arg.startswith("-") or arg == "--":
        return ()
    name = arg.split("=", 1)[0]
    if arg.startswith("--"):
        if name in _HYDRA_LONG_FLAGS:
            return (name,)
        longs = [flag for flag in _HYDRA_LONG_FLAGS if flag.startswith(name)]
        return (longs[0],) if len(longs) == 1 else ()
    if name in _HYDRA_SHORT_FLAGS:
        return (_HYDRA_SHORT_FLAGS[name],)
    # argparse takes the first two characters as a short flag with the rest
    # attached, or *arg* as the prefix of a short flag (`-s` is `-sc`).
    shorts = [
        flag for flag in _HYDRA_SHORT_FLAGS if flag == arg[:2] or flag.startswith(arg)
    ]
    if len(shorts) != 1:
        return ()
    if shorts[0] != arg[:2]:
        return (_HYDRA_SHORT_FLAGS[shorts[0]],)
    flags = [_HYDRA_SHORT_FLAGS[shorts[0]]]
    rest = arg[2:]
    # What a flag that takes no value has attached are more one-letter flags.
    while rest and not _HYDRA_LONG_FLAGS[flags[-1]]:
        short = "-" + rest[0]
        if short not in _HYDRA_SHORT_FLAGS:
            return ()  # Hydra refuses it
        flags.append(_HYDRA_SHORT_FLAGS[short])
        rest = rest[1:]
    return tuple(flags)


#: ``MULTIRUN`` as Hydra's override parser reads it: bare or in one pair of
#: matching quotes.  An unbalanced or doubled quote is an error to Hydra.
_MULTIRUN_VALUES = ("MULTIRUN", "'MULTIRUN'", '"MULTIRUN"')


def is_multirun_mode_override(arg: str) -> bool:
    """Return ``True`` for a ``hydra.mode=MULTIRUN`` override.

    Hydra's documented alternative to ``--multirun``.  The value is matched as
    Hydra matches it, by the enum member's name: Hydra refuses
    ``hydra.mode=multirun``.  Quoted (``hydra.mode='MULTIRUN'``) it is the
    same value to Hydra's override parser, so it counts too.
    """
    name, sep, value = arg.lstrip("+").partition("=")
    # Hydra trims the value (`hydra.mode= MULTIRUN` is MULTIRUN, #2936).
    return bool(sep) and name == "hydra.mode" and value.strip() in _MULTIRUN_VALUES


def multirun_requested_in_argv(argv: list[str]) -> bool:
    """Return ``True`` when *argv* asks Hydra for a multirun.

    For use before Hydra composes, so a ``hydra.mode: MULTIRUN`` set only in
    a config file is not seen here.
    """
    return any(
        "--multirun" in hydra_flags(arg) or is_multirun_mode_override(arg)
        for arg in argv
    )


def lanelet_sweeper_requested_in_argv(argv: list[str]) -> bool:
    """Whether *argv* selects the lanelet sweeper
    (``hydra/sweeper=lanelet_constraint``, with or without ``+``).  Read
    before Hydra composes, so a sweeper a config file selects is not seen."""
    for arg in argv:
        name, sep, value = arg.lstrip("+").partition("=")
        if sep and name == "hydra/sweeper":
            if value.strip().strip("'\"") == "lanelet_constraint":
                return True
    return False


def asks_for_no_job(argv: list[str]) -> bool:
    """Return ``True`` when *argv* (a full ``sys.argv``: its first item, the
    program, is skipped) asks Hydra for something other than a job
    (``--help``, ``--cfg``, ... :data:`HYDRA_NO_JOB_FLAGS`, alone, as
    ``--flag=value`` or spelled as Hydra also takes them, :func:`hydra_flags`)."""
    return any(
        flag in HYDRA_NO_JOB_FLAGS for arg in argv[1:] for flag in hydra_flags(arg)
    )


def sets_hydra_key(argv: list[str], key: str) -> bool:
    """Return ``True`` when an override in *argv* sets *key* (``key=``,
    ``+key=``, ``++key=`` or ``~key``)."""
    for arg in argv:
        name = arg.lstrip("+~").split("=", 1)[0]
        if name == key:
            return True
    return False


def timestamped_dir(root: str, now: datetime) -> str:
    """``{root}/{date}/{time}`` of *now*: ``f"{root}/{now:%Y-%m-%d}/{now:%H-%M-%S}"``.

    Spelled out from the fields: the same string for every year from 1000 on
    (strftime's ``%Y`` pads years before 1000 only on some Pythons).
    """
    date = f"{now.year:04d}-{now.month:02d}-{now.day:02d}"
    time = f"{now.hour:02d}-{now.minute:02d}-{now.second:02d}"
    return f"{root}/{date}/{time}"


def reserve_timestamped_dir(
    base: Path, root: str, now: datetime, dangling_links_taken: bool = True
) -> str:
    """Create a ``{root}/{date}/{time}`` of *now* under *base* that is this
    run's alone, and return it relative to *base*.

    Created with ``mkdir``, which fails when it exists, so a run started in
    the same second as another (a CLI run or sweep, a batch, another viewer's
    run) never shares it (#1223, #1359): the first gets
    :func:`timestamped_dir`'s ``{time}``, the next ``{time}-1``, then
    ``{time}-2``, and so on.

    Relative, as Hydra's own ``outputs/...`` and ``multirun/...`` defaults
    are, so it can be handed to Hydra as an override whatever characters the
    working directory's path holds.

    A name is taken when ``mkdir`` fails and the path exists; with
    *dangling_links_taken* (the default), a symbolic link that resolves to
    nothing takes it too, as a ``FileExistsError`` says; with ``False``, it raises there.  A ``{root}/{date}`` that another
    run's clean-up (:func:`_remove_if_empty`) removed between the two
    ``mkdir`` calls is made again (#2778).  Any other failure (permissions, a
    full disk) is raised.
    """
    name = timestamped_dir(root, now)
    (base / name).parent.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        candidate = name if suffix == 0 else f"{name}-{suffix}"
        path = base / candidate
        try:
            path.mkdir()
        except OSError:
            if not path.parent.is_dir():
                # Another run's clean-up removed the empty {root}/{date}
                # (_remove_if_empty) since it was made (#2778): make it again.
                path.parent.mkdir(parents=True, exist_ok=True)
                continue
            if not (path.exists() or (dangling_links_taken and path.is_symlink())):
                raise
            suffix += 1
            continue
        return candidate


def _remove_if_empty(directory: Path, parents: int = 0) -> None:
    """Remove *directory* when nothing was written in it (Hydra refused the
    overrides before its job started); keep it otherwise.

    Then its first *parents* parents, each while it is left empty: 2 for a
    reserved ``{root}/{date}/{time}``, so a refused run leaves no empty
    ``{root}/{date}`` (nor ``{root}``) behind (#2778) -- one that was there,
    empty, before the run included.  A run reserving its directory in the
    meantime makes them again (:func:`reserve_timestamped_dir`).
    """
    for _ in range(parents + 1):
        try:
            directory.rmdir()
        except OSError:
            return
        directory = directory.parent


def _batch_output_dir_refusal(output_dir: Path, resume_into: Path | None) -> str | None:
    """Why *output_dir*, the directory a batch was told to write to
    (``hydra.run.dir=``), cannot be the batch's; ``None`` when it can.

    A batch's directory is its alone, as the one it reserves is
    (``examples.run._make_batch_output_dir``): an existing directory must be empty,
    or the batch would mix its summary and stems with another run's.  A
    batch resumed into its own directory (``--resume-into``) names no other,
    and is not suggested for the directory of a batch whose cases ran as
    a launcher's tasks (``slurm/manifest.json``: SLURM, Flyte, or
    ``launcher.jobs``), which it does not resume.
    """
    if resume_into is not None:
        return (
            f"--resume-into {resume_into} resumes the batch in its own "
            f"directory; it takes no output directory ({output_dir})"
        )
    if output_dir.exists() and (
        not output_dir.is_dir() or any(True for _ in output_dir.iterdir())
    ):
        if (output_dir / "slurm" / "manifest.json").is_file():
            return (
                f"{output_dir}: a batch writes to a directory of its own, and "
                "this one holds another batch's (its slurm/manifest.json); "
                "name a new directory"
            )
        return (
            f"{output_dir}: a batch writes to a directory of its own, and this "
            "one is not empty; name a new directory, or resume the batch "
            f"there with --resume-into {output_dir}"
        )
    return None
