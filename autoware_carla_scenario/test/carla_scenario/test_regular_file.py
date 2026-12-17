"""regular_file: a file an output tree holds is read only when it is a regular
file, so that a FIFO there (no writer, ever) is refused rather than blocking
its reader -- ``scenario-gate``, ``scenario-slurm``, the viewer (#3603),
``scenario-t4scene`` and ``scenario-wosac`` (#3604).

Each call that could block on a FIFO goes through the ``promptly`` fixture,
so a regression fails the test rather than hanging it."""

from __future__ import annotations

import errno
import json
import logging
import os
import pathlib
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.gate.evaluate import (
    EXIT_ERROR,
    find_gate_records,
    load_gate_records,
    main,
    unrecorded_cases,
)
from autoware_carla_scenario.gate.record import read_gate_record
from autoware_carla_scenario.flyte.prepare import is_flyte_batch
from autoware_carla_scenario.gate.sweep_plan import (
    SWEEP_PLAN,
    read_sweep_plan,
    write_sweep_plan,
)
from autoware_carla_scenario.regular_file import (
    NOT_A_REGULAR_FILE,
    NotARegularFile,
    open_regular,
    read_regular_bytes,
    read_regular_text,
)
from autoware_carla_scenario.run_results.cases import batch_entries
from autoware_carla_scenario.slurm.manifest import (
    MANIFEST_VERSION,
    BatchLayout,
    read_json,
    read_submission_record,
    write_json,
)
from autoware_carla_scenario.slurm.status import active_jobs
from autoware_carla_scenario.t4_scene import __main__ as t4scene_cli
from autoware_carla_scenario.t4_scene.grid import files_under, trajectory_logs
from autoware_carla_scenario.wosac import __main__ as wosac_cli
from autoware_carla_scenario.wosac.pack import (
    read_rollouts,
    read_run,
    read_submission,
    rollout_files,
)

from .test_gate import _record, _write
from .test_wosac import _write_log

pytestmark = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")


# ---------------------------------------------------------------------------
# read_regular_text
# ---------------------------------------------------------------------------


def test_a_regular_file_is_read_as_read_text_reads_it(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_bytes('{"a": "\u00e9"}\r\n'.encode())
    assert read_regular_text(path) == path.read_text(encoding="utf-8")
    assert read_regular_text(path, follow_symlinks=False) == path.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("follow_symlinks", [True, False])
def test_a_fifo_is_refused_without_blocking(
    tmp_path: Path, promptly: Callable[..., Any], follow_symlinks: bool
) -> None:
    fifo = tmp_path / "a.json"
    os.mkfifo(fifo)
    with pytest.raises(OSError, match=NOT_A_REGULAR_FILE):
        promptly(lambda: read_regular_text(fifo, follow_symlinks=follow_symlinks))
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)


def test_a_symlink_is_followed_only_when_asked(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    assert read_regular_text(link) == "{}"
    with pytest.raises(OSError, match=NOT_A_REGULAR_FILE):
        read_regular_text(link, follow_symlinks=False)
    # A link to a FIFO is followed to the FIFO, which is not opened.
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    link.unlink()
    link.symlink_to(fifo)
    with pytest.raises(OSError, match=NOT_A_REGULAR_FILE):
        promptly(read_regular_text, link)


def test_what_read_text_raises_is_raised(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_regular_text(tmp_path / "missing.json")
    with pytest.raises(IsADirectoryError):
        read_regular_text(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        read_regular_text(bad)


def test_bytes_are_read_only_from_a_regular_file(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    path = tmp_path / "a.pb"
    path.write_bytes(b"\x00\xff\r\n")
    assert read_regular_bytes(path) == path.read_bytes()
    with open_regular(path) as file:
        assert list(file) == [b"\x00\xff\r\n"]
    link = tmp_path / "link.pb"
    link.symlink_to(path)
    assert read_regular_bytes(link) == path.read_bytes()
    with pytest.raises(NotARegularFile):
        read_regular_bytes(link, follow_symlinks=False)
    fifo = tmp_path / "fifo.pb"
    os.mkfifo(fifo)
    with pytest.raises(NotARegularFile):
        promptly(read_regular_bytes, fifo)
    with pytest.raises(NotARegularFile):
        promptly(open_regular, fifo)
    with pytest.raises(FileNotFoundError):
        read_regular_bytes(tmp_path / "missing.pb")
    with pytest.raises(IsADirectoryError):
        open_regular(tmp_path)


def _stat_says_regular(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *fifos: Path
) -> None:
    """Make each of *fifos* a FIFO that ``os.stat()`` (and so
    ``Path.is_file()``) is told is a regular file: one put there after it
    was looked at."""
    regular = tmp_path / "regular.json"
    regular.write_text("{}", encoding="utf-8")
    for fifo in fifos:
        fifo.parent.mkdir(parents=True, exist_ok=True)
        if fifo.exists():
            fifo.unlink()
        os.mkfifo(fifo)
    swapped = {os.fspath(fifo) for fifo in fifos}
    real_stat = os.stat

    def stat_(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) in swapped:
            path = regular
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat_)
    # Python 3.10's pathlib calls the os.stat it bound at import
    # (_NormalAccessor.stat), not os.stat: tell Path.is_file() too.
    accessor = getattr(pathlib, "_NormalAccessor", None)
    if accessor is not None and "stat" in vars(accessor):
        monkeypatch.setattr(accessor, "stat", staticmethod(stat_))


def test_a_fifo_put_there_after_it_was_looked_at_is_not_read(
    tmp_path: Path, promptly: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # stat() is told of a regular file; the FIFO opened is looked at again.
    fifo = tmp_path / "a.json"
    _stat_says_regular(monkeypatch, tmp_path, fifo)
    assert fifo.is_file()
    with pytest.raises(NotARegularFile) as raised:
        promptly(read_regular_text, fifo)
    # An OSError carrying the path, whose text is the reason alone: each
    # reader's message names the path already.
    assert isinstance(raised.value, OSError)
    assert raised.value.errno == errno.EINVAL
    assert raised.value.filename == os.fspath(fifo)
    assert str(raised.value) == NOT_A_REGULAR_FILE


# ---------------------------------------------------------------------------
# Gate records (scenario-gate)
# ---------------------------------------------------------------------------


def test_a_gate_record_that_is_a_fifo_cannot_be_read(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    fifo = tmp_path / "b_gate.json"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="cannot be read \\(not a regular file\\)"):
        promptly(read_gate_record, fifo)


def test_scenario_gate_reports_a_fifo_record_as_unreadable(
    tmp_path: Path, promptly: Callable[..., Any], capsys: Any
) -> None:
    _write(tmp_path, "a", _record())
    fifo = tmp_path / "b_gate.json"
    os.mkfifo(fifo)
    records, errors = promptly(load_gate_records, find_gate_records([tmp_path]))
    assert [r.path for r in records] == [tmp_path / "a_gate.json"]
    assert len(errors) == 1 and "b_gate.json" in errors[0]
    assert promptly(main, [str(tmp_path)]) == EXIT_ERROR
    assert "b_gate.json" in capsys.readouterr().err


def test_a_symlinked_gate_record_is_still_read(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = _write(elsewhere, "a", _record())
    out = tmp_path / "out"
    out.mkdir()
    (out / "a_gate.json").symlink_to(target)
    records, errors = load_gate_records(find_gate_records([out]))
    assert not errors
    assert [r.path for r in records] == [out / "a_gate.json"]


# ---------------------------------------------------------------------------
# SLURM submission records
# ---------------------------------------------------------------------------


def _batch(tmp_path: Path, *, own_files: bool = False) -> BatchLayout:
    """A batch of one case, which passed, submitted once (submission 0), and
    a FIFO at submission 1's record."""
    layout = BatchLayout(tmp_path / "batch", own_files=own_files)
    write_json(
        layout.manifest,
        {"version": MANIFEST_VERSION, "cases": [{"index": 0, "scenario": "x"}]},
    )
    layout.submission(0).parent.mkdir(parents=True)
    write_json(layout.submission(0), {"index": 0, "chunks": [[0]]})
    os.mkfifo(layout.submission(1))
    layout.result(0).parent.mkdir(parents=True)
    layout.result(0).write_text(
        json.dumps({"submission": 0, "result": {"passed": True}}), encoding="utf-8"
    )
    return layout


@pytest.mark.parametrize("own_files", [False, True])
def test_a_submission_record_that_is_a_fifo_is_not_read(
    tmp_path: Path,
    promptly: Callable[..., Any],
    caplog: pytest.LogCaptureFixture,
    own_files: bool,
) -> None:
    layout = _batch(tmp_path, own_files=own_files)
    fifo = layout.submission(1)
    assert layout.submissions() == [0, 1]
    with caplog.at_level(logging.WARNING):
        assert promptly(read_submission_record, fifo) is None
        assert promptly(layout.submission_record, 1) is None
    assert f"Ignoring {fifo}: it cannot be read as a submission record " in (
        caplog.text
    )
    assert NOT_A_REGULAR_FILE in caplog.text
    # An OSError, not a FileNotFoundError: it is there, and cannot be read.
    with pytest.raises(OSError, match=NOT_A_REGULAR_FILE) as raised:
        promptly(layout.read_submission, 1)
    assert not isinstance(raised.value, FileNotFoundError)
    with pytest.raises(OSError, match=NOT_A_REGULAR_FILE):
        promptly(read_json, fifo)
    # The record that is a regular file is read as before.
    record = layout.submission_record(0)
    assert record is not None and record.document["index"] == 0


def test_a_fifo_submission_is_one_that_cannot_be_read_for_a_resubmit(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    # status.active_jobs: as a record that cannot be read, a young one
    # refuses a resubmit (it may be one being written).
    layout = _batch(tmp_path)
    _, _, _, unreadable, _ = promptly(active_jobs, layout)
    assert unreadable == [1]


def test_the_readers_of_a_batch_with_a_fifo_submission_do_not_block(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    layout = _batch(tmp_path)
    assert promptly(is_flyte_batch, layout) is False
    # Its first submission a FIFO: not a Flyte batch, and not opened.
    os.unlink(layout.submission(0))
    os.mkfifo(layout.submission(0))
    assert promptly(is_flyte_batch, layout) is False
    promptly(unrecorded_cases, tmp_path)
    assert promptly(batch_entries, layout.batch_dir) is not None


def test_a_symlinked_submission_record_is_read_when_the_batch_allows_links(
    tmp_path: Path,
) -> None:
    layout = _batch(tmp_path)
    target = tmp_path / "elsewhere.json"
    write_json(target, {"index": 2, "chunks": [[0]]})
    layout.submission(2).symlink_to(target)
    record = layout.submission_record(2)
    assert record is not None and record.document["index"] == 2
    assert layout.read_submission(2) is not None


def test_the_batch_files_checked_with_is_file_are_not_read_when_a_fifo(
    tmp_path: Path, promptly: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # read_manifest, read_result and read_task look at the file first
    # (is_file()); a FIFO put there after that is not opened either.
    layout = _batch(tmp_path)
    _stat_says_regular(
        monkeypatch, tmp_path, layout.manifest, layout.result(0), layout.task(0, 0)
    )
    with pytest.raises(NotARegularFile):
        promptly(layout.read_manifest)
    assert promptly(layout.read_result, 0) is None
    assert promptly(layout.read_task, 0, 0) is None


def test_a_sweep_plan_that_is_a_fifo_is_not_read(
    tmp_path: Path, promptly: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep = tmp_path / "sweep"
    write_sweep_plan(sweep, [(sweep / "0", ["a=1"])])
    assert read_sweep_plan(sweep / SWEEP_PLAN)
    _stat_says_regular(monkeypatch, tmp_path, sweep / SWEEP_PLAN)
    with pytest.raises(NotARegularFile):
        promptly(read_sweep_plan, sweep / SWEEP_PLAN)


def test_the_refusal_pickles_and_copies_with_its_path(tmp_path: Path) -> None:
    import copy
    import pickle

    from autoware_carla_scenario.regular_file import NotARegularFile

    error = NotARegularFile(tmp_path / "f")
    for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
        assert isinstance(clone, NotARegularFile)
        assert clone.filename == str(tmp_path / "f")
        assert clone.errno == error.errno
        assert str(clone) == str(error)


def test_a_fifo_opened_as_bytes_after_it_was_looked_at_is_not_read(
    tmp_path: Path, promptly: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo = tmp_path / "a.pb"
    _stat_says_regular(monkeypatch, tmp_path, fifo)
    with pytest.raises(NotARegularFile):
        promptly(read_regular_bytes, fifo)


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
def test_a_refused_open_closes_what_it_opened(
    tmp_path: Path, promptly: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # stat() says regular, fstat() of what was opened says FIFO: the
    # descriptor opened is closed before the refusal.
    fifo = tmp_path / "a.pb"
    _stat_says_regular(monkeypatch, tmp_path, fifo)
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        with pytest.raises(NotARegularFile):
            promptly(open_regular, fifo)
    assert len(os.listdir("/proc/self/fd")) == before


def test_text_is_read_as_read_text_reads_it(tmp_path: Path) -> None:
    # Universal newlines and strict UTF-8, as Path.read_text().
    path = tmp_path / "a.txt"
    path.write_bytes(b"a\r\nb")
    assert read_regular_text(path) == "a\nb" == path.read_text(encoding="utf-8")
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        read_regular_text(path)


# ---------------------------------------------------------------------------
# Trajectory logs and rollouts (scenario-t4scene, scenario-wosac, #3604)
# ---------------------------------------------------------------------------

LOG = ".trajectory.jsonl"


def test_files_under_a_directory_are_its_regular_files_only(
    tmp_path: Path, promptly: Callable[..., Any], caplog: pytest.LogCaptureFixture
) -> None:
    runs = tmp_path / "runs"
    (runs / "a").mkdir(parents=True)
    log = runs / "a" / f"Run{LOG}"
    log.write_text("", encoding="utf-8")
    # A link to a regular log is followed, as before.
    linked = runs / f"Linked{LOG}"
    linked.symlink_to(tmp_path / f"Target{LOG}")
    (tmp_path / f"Target{LOG}").write_text("", encoding="utf-8")
    fifo = runs / f"Fifo{LOG}"
    os.mkfifo(fifo)
    dangling = runs / f"Dangling{LOG}"
    dangling.symlink_to(tmp_path / "missing")
    to_fifo = runs / f"ToFifo{LOG}"
    to_fifo.symlink_to(fifo)
    (runs / f"Dir{LOG}").mkdir()
    with caplog.at_level(logging.WARNING):
        assert promptly(trajectory_logs, [runs]) == [linked, log]
    for skipped in (fifo, dangling, to_fifo, runs / f"Dir{LOG}"):
        assert f"{skipped}: skipped, not a regular file" in caplog.text
    # A path named itself is kept, for its reader to refuse naming it.
    assert files_under([fifo], LOG) == [fifo]


def test_read_rollouts_refuses_a_fifo_naming_it(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    fifo = tmp_path / "Run.wosac.pb"
    os.mkfifo(fifo)
    assert promptly(rollout_files, [tmp_path]) == []
    with pytest.raises(ValueError, match=f"{fifo}: cannot be read \\(not a regular"):
        promptly(read_rollouts, fifo)
    with pytest.raises(ValueError, match=f"{fifo}: cannot be read"):
        promptly(read_submission, [fifo])


def test_a_rollouts_sidecar_put_there_as_a_fifo_is_not_read(
    tmp_path: Path, promptly: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = tmp_path / "Run.wosac.json"
    _stat_says_regular(monkeypatch, tmp_path, sidecar)
    with pytest.raises(ValueError, match=f"{sidecar}: cannot be read"):
        promptly(read_run, tmp_path / "Run.wosac.pb")


def test_scenario_t4scene_skips_a_fifo_among_the_logs(
    tmp_path: Path, promptly: Callable[..., Any], capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_log(runs / f"Good{LOG}")
    fifo = runs / f"Fifo{LOG}"
    os.mkfifo(fifo)
    assert promptly(t4scene_cli.main, [str(runs), "--no-map"]) == 0
    assert "Good" in capsys.readouterr().out
    # Named itself, it is refused, naming it, and the command fails.
    assert promptly(t4scene_cli.main, [str(fifo), "--no-map"]) == 1
    assert f"{fifo}: not a regular file" in capsys.readouterr().err
    # A directory holding nothing else holds no log.
    (runs / f"Good{LOG}").unlink()
    with pytest.raises(SystemExit) as raised:
        promptly(t4scene_cli.main, [str(runs), "--no-map"])
    assert raised.value.code == 2
    assert "no trajectory log found" in capsys.readouterr().err


def test_scenario_wosac_skips_a_fifo_among_the_logs_and_rollouts(
    tmp_path: Path, promptly: Callable[..., Any], capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_log(runs / f"Run{LOG}")
    fifo_log = runs / f"Fifo{LOG}"
    os.mkfifo(fifo_log)
    assert promptly(wosac_cli.main, ["export", str(runs)]) == 0
    assert "Run.wosac.pb" in capsys.readouterr().out
    assert promptly(wosac_cli.main, ["export", str(fifo_log)]) == 1
    assert f"{fifo_log}: not a regular file" in capsys.readouterr().err

    fifo_rollouts = runs / "Fifo.wosac.pb"
    os.mkfifo(fifo_rollouts)
    out = tmp_path / "submission"
    assert promptly(wosac_cli.main, ["pack", str(runs), "-o", str(out)]) == 0
    capsys.readouterr()
    assert promptly(wosac_cli.main, ["pack", str(fifo_rollouts), "-o", str(out)]) == 1
    assert f"{fifo_rollouts}: cannot be read (not a regular file)" in (
        capsys.readouterr().err
    )
