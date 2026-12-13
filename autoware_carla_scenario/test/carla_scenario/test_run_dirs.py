"""run_dirs: the Hydra argv helpers and the run directory reservation that
examples.run and ui.runner share (#1653)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import pytest

from autoware_carla_scenario import run_dirs
from autoware_carla_scenario.examples import run
from autoware_carla_scenario.ui import runner

_NOW = datetime(2026, 3, 13, 12, 0, 0)


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        ("hydra.mode=MULTIRUN", True),
        ("+hydra.mode=MULTIRUN", True),
        ("++hydra.mode=MULTIRUN", True),
        ("hydra.mode='MULTIRUN'", True),
        ('hydra.mode="MULTIRUN"', True),
        # Hydra trims the value (#2936).
        ("hydra.mode= MULTIRUN", True),
        ("hydra.mode=MULTIRUN ", True),
        ("hydra.mode='multirun'", False),
        ("hydra.mode='MULTIRUN", False),
        ("hydra.mode=MULTIRUN'", False),
        ("hydra.mode='MULTIRUN\"", False),
        ("hydra.mode=''MULTIRUN''", False),
        ("hydra.mode=\"'MULTIRUN'\"", False),
        ("hydra.mode", False),
        ("hydra.mode=multirun", False),
        ("hydra.mode=RUN", False),
        ("--multirun", False),
    ],
)
def test_the_multirun_mode_override(arg: str, expected: bool) -> None:
    assert run_dirs.is_multirun_mode_override(arg) is expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["scenario", "--help"], True),
        (["scenario", "-h"], True),
        (["scenario", "--cfg", "job"], True),
        (["scenario", "--cfg=job"], True),
        (["scenario", "-sc", "install=bash"], True),
        # As Hydra's argparse also takes them (#3278).
        (["scenario", "--hel"], True),
        (["scenario", "--cf", "job"], True),
        (["scenario", "--cfg", "job"], True),
        (["scenario", "-cjob"], True),
        (["scenario", "-rh"], True),
        (["scenario", "-s", "install=bash"], True),
        (["scenario", "--inf"], True),
        (["scenario", "--multi"], False),
        (["scenario", "--run"], False),
        (["scenario", "scenario=cut_in/left"], False),
        # The program name is not an argument.
        (["--help"], False),
        (["scenario", "help=1"], False),
    ],
)
def test_asks_for_no_job(argv: list[str], expected: bool) -> None:
    assert run_dirs.asks_for_no_job(argv) is expected


@pytest.mark.parametrize(
    ("arg", "flags"),
    [
        ("--multirun", ("--multirun",)),
        ("--multi", ("--multirun",)),
        ("--m", ("--multirun",)),
        ("-m", ("--multirun",)),
        ("--cf", ("--cfg",)),
        ("--cfg=job", ("--cfg",)),
        ("-cjob", ("--cfg",)),
        ("-c=job", ("--cfg",)),
        ("-cn", ("--config-name",)),
        ("--config-n", ("--config-name",)),
        ("-s", ("--shell-completion",)),
        ("-rm", ("--run", "--multirun")),
        ("-rmh", ("--run", "--multirun", "--help")),
        ("-rcjob", ("--run", "--cfg")),
        # Prefixes of more than one flag, and what Hydra refuses: none.
        ("--c", ()),
        ("--h", ()),
        ("-mz", ()),
        ("--", ()),
        ("-", ()),
        ("multirun=1", ()),
        ("hydra.mode=MULTIRUN", ()),
    ],
)
def test_hydra_flags(arg: str, flags: tuple[str, ...]) -> None:
    assert run_dirs.hydra_flags(arg) == flags


def _hydra_reads(arg: str) -> set[str] | None:
    """The flags Hydra's own parser reads off ``[arg, "all"]`` by their long
    names, or ``None`` where it refuses them."""
    import contextlib
    import io

    import autoware_carla_scenario.hydra_compat  # noqa: F401 -- Python 3.14
    from hydra._internal.utils import get_args_parser

    class _Refused(Exception):
        pass

    def refuse(message: str) -> NoReturn:
        raise _Refused(message)

    parser = get_args_parser()
    defaults = vars(parser.parse_args([]))
    parser.error = refuse  # type: ignore[method-assign]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            read = parser.parse_args([arg, "all"])
    except _Refused:
        return None
    except SystemExit:  # --version prints and exits
        return {"--version"}
    long_name = {
        action.dest: next(s for s in action.option_strings if s.startswith("--"))
        for action in parser._actions
        if action.option_strings
    }
    return {
        long_name[dest]
        for dest, value in vars(read).items()
        if dest != "overrides" and value != defaults[dest]
    }


def test_the_hydra_flags_are_hydras_own() -> None:
    # The flags hydra_flags knows are those of the Hydra installed: a flag a
    # Hydra release adds fails here, not silently.
    import autoware_carla_scenario.hydra_compat  # noqa: F401 -- Python 3.14
    from hydra._internal.utils import get_args_parser

    actions = [a for a in get_args_parser()._actions if a.option_strings]
    longs = {
        s: a.nargs != 0 for a in actions for s in a.option_strings if s[:2] == "--"
    }
    shorts = {
        s: next(o for o in a.option_strings if o[:2] == "--")
        for a in actions
        for s in a.option_strings
        if s[:2] != "--"
    }
    assert longs == run_dirs._HYDRA_LONG_FLAGS
    assert shorts == run_dirs._HYDRA_SHORT_FLAGS


def test_hydra_flags_reads_what_hydras_parser_reads() -> None:
    # Every prefix of every flag, alone, with a value attached or after `=`,
    # and one-letter flags run together: wherever Hydra takes the argument,
    # hydra_flags names the flags it sets (#3278).
    flags = [*run_dirs._HYDRA_LONG_FLAGS, *run_dirs._HYDRA_SHORT_FLAGS]
    args = {
        flag[:end] + suffix
        for flag in flags
        for end in range(2, len(flag) + 1)
        for suffix in ("", "=all", "all", "x", "=x")
    }
    letters = "hcprmixsd"
    args |= {f"-{a}{b}{c}" for a in letters for b in letters for c in ("", "all")}
    args |= {f"-{a}{b}{c}" for a in "hrmc" for b in "hrmc" for c in "hrmc"}
    checked = 0
    for arg in sorted(args):
        read = _hydra_reads(arg)
        if read is None:
            continue
        checked += 1
        assert set(run_dirs.hydra_flags(arg)) == read, arg
    assert checked > 200


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["hydra.run.dir=mine"], True),
        (["+hydra.run.dir=mine"], True),
        (["++hydra.run.dir=mine"], True),
        (["~hydra.run.dir"], True),
        (["hydra.run.dir.x=mine"], False),
        (["hydra.sweep.dir=mine"], False),
        ([], False),
    ],
)
def test_sets_hydra_key(argv: list[str], expected: bool) -> None:
    assert run_dirs.sets_hydra_key(argv, "hydra.run.dir") is expected


@pytest.mark.parametrize(
    "now",
    [
        datetime(2026, 10, 12, 9, 5, 3),
        datetime(1000, 1, 1),
        datetime(9999, 12, 31, 23, 59, 59, 999999),
    ],
)
@pytest.mark.parametrize("root", ["outputs", "multirun"])
def test_the_timestamped_dir_is_what_strftime_makes(root: str, now: datetime) -> None:
    # What examples.run made with strftime.
    expected = f"{root}/{now.strftime('%Y-%m-%d')}/{now.strftime('%H-%M-%S')}"
    assert run_dirs.timestamped_dir(root, now) == expected


def test_a_timestamped_dir_is_never_shared(tmp_path: Path) -> None:
    made = [
        run_dirs.reserve_timestamped_dir(tmp_path, "outputs", _NOW) for _ in range(3)
    ]
    assert made == [
        "outputs/2026-03-13/12-00-00",
        "outputs/2026-03-13/12-00-00-1",
        "outputs/2026-03-13/12-00-00-2",
    ]
    assert all((tmp_path / name).is_dir() for name in made)
    # A file in the way takes the name too.
    (tmp_path / "outputs/2026-03-13/12-00-00-3").write_text("")
    assert run_dirs.reserve_timestamped_dir(tmp_path, "outputs", _NOW) == (
        "outputs/2026-03-13/12-00-00-4"
    )


def test_a_dangling_link_takes_the_name_unless_told_otherwise(tmp_path: Path) -> None:
    day = tmp_path / "multirun/2026-03-13"
    day.mkdir(parents=True)
    os.symlink(tmp_path / "nowhere", day / "12-00-00")
    # examples.run's FileExistsError: the next name.
    assert run_dirs.reserve_timestamped_dir(tmp_path, "multirun", _NOW) == (
        "multirun/2026-03-13/12-00-00-1"
    )
    # ui.runner's copy raised there, and still does.
    with pytest.raises(FileExistsError):
        runner._reserve_multirun_dir(tmp_path, _NOW)


def test_any_other_failure_is_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_mkdir = Path.mkdir

    def mkdir(self: Path, *args: object, **kwargs: object) -> None:
        if self.name.startswith("12-00-00"):
            raise PermissionError(self)
        real_mkdir(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "mkdir", mkdir)
    with pytest.raises(PermissionError):
        run_dirs.reserve_timestamped_dir(tmp_path, "outputs", _NOW)


@pytest.mark.parametrize("root", ["outputs", "multirun"])
def test_a_date_dir_another_run_removed_is_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    # Another run's clean-up removes the empty {root}/{date} and {root}
    # between this run's two mkdir calls (#2778): the leaf is still made.
    real_mkdir = Path.mkdir
    cleaned: list[Path] = []

    def mkdir(self: Path, *args: object, **kwargs: object) -> None:
        if self.name.startswith("12-00-00") and not cleaned:
            other = tmp_path / root / "2026-03-13" / "other"
            real_mkdir(other)
            run_dirs._remove_if_empty(other, parents=2)
            cleaned.append(other)
            assert not (tmp_path / root).exists()
        real_mkdir(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "mkdir", mkdir)
    made = run_dirs.reserve_timestamped_dir(tmp_path, root, _NOW)
    assert cleaned
    assert made == f"{root}/2026-03-13/12-00-00"
    assert (tmp_path / made).is_dir()


def test_the_old_names_are_the_shared_ones() -> None:
    assert run._is_multirun_mode_override is run_dirs.is_multirun_mode_override
    assert run._multirun_requested_in_argv is run_dirs.multirun_requested_in_argv
    assert run._sets_hydra_key is run_dirs.sets_hydra_key
