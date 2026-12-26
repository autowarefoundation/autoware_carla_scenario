"""The automatic lock directory of the port slots is private (#2325).

``/dev/shm/acs-slurm-ports-<uid>`` (and the ``/tmp`` one it falls back to) is
used only if it is a real directory of this user's that no one else can write
to; ``launcher.port_lock_dir`` is taken as configured.
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

import pytest

from autoware_carla_scenario.slurm import ports

from ._slurm_ports import RANGE_SLOTS, port_range


@pytest.fixture(autouse=True)
def _shared_proc(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The node's mount namespace for every default directory a test does not
    give a ``proc`` of its own: the tests pass wherever they run, in a
    ``job_container/tmpfs`` allocation too (#4179)."""
    proc = tmp_path_factory.mktemp("shared-proc")
    for pid in ("self", "1"):
        (proc / pid / "ns").mkdir(parents=True)
        (proc / pid / "ns" / "mnt").symlink_to("mnt:[4026531840]")
    monkeypatch.setattr(ports, "PROC", proc)


def _name() -> str:
    return f"acs-slurm-ports-{os.getuid()}"


@pytest.fixture
def parents(tmp_path: Path) -> tuple[Path, Path]:
    shm, tmp = tmp_path / "shm", tmp_path / "tmp"
    shm.mkdir()
    tmp.mkdir()
    return shm, tmp


def test_a_private_directory_is_made_and_taken(parents: tuple[Path, Path]) -> None:
    shm, tmp = parents
    path = ports.default_lock_dir(shm, tmp)
    assert path == shm / _name()
    info = os.lstat(path)
    assert stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
    # ... and taken again as it is.
    assert ports.default_lock_dir(shm, tmp) == path
    assert not (tmp / _name()).exists()


def test_a_group_readable_one_of_the_users_is_taken(
    parents: tuple[Path, Path],
) -> None:
    shm, tmp = parents
    (shm / _name()).mkdir(mode=0o755)
    (shm / _name()).chmod(0o755)
    assert ports.default_lock_dir(shm, tmp) == shm / _name()


def _squat(path: Path, how: str, elsewhere: Path) -> None:
    if how == "symlink":
        elsewhere.mkdir(mode=0o700)
        path.symlink_to(elsewhere)
    elif how == "file":
        path.write_text("", encoding="utf-8")
    else:
        path.mkdir()
        path.chmod(0o777 if how == "world-writable" else 0o770)


@pytest.mark.parametrize("how", ["symlink", "file", "world-writable", "group-writable"])
def test_a_squatted_directory_is_passed_over_for_tmp(
    parents: tuple[Path, Path],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    how: str,
) -> None:
    shm, tmp = parents
    _squat(shm / _name(), how, tmp_path / "theirs")
    with caplog.at_level(logging.WARNING, logger=ports.__name__):
        path = ports.default_lock_dir(shm, tmp)
    assert path == tmp / _name()
    assert stat.S_IMODE(os.lstat(path).st_mode) == 0o700
    assert f"Not taking the port slots' locks in {shm / _name()}" in caplog.text
    if how != "file":
        # Left as it is: nothing is changed in another user's directory.
        assert os.lstat(shm / _name()).st_mode != os.lstat(path).st_mode


def test_a_directory_another_user_owns_is_passed_over(
    parents: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shm, tmp = parents
    theirs = shm / _name()
    theirs.mkdir(mode=0o700)
    real_lstat = os.lstat

    def lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        info = real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]
        if Path(str(path)) == theirs:
            fields = list(info)
            fields[stat.ST_UID] = os.getuid() + 1
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(os, "lstat", lstat)
    with caplog.at_level(logging.WARNING, logger=ports.__name__):
        assert ports.default_lock_dir(shm, tmp) == tmp / _name()
    assert f"is owned by uid {os.getuid() + 1}, not {os.getuid()}" in caplog.text


def test_the_fallback_is_checked_too(
    parents: tuple[Path, Path], tmp_path: Path
) -> None:
    shm, tmp = parents
    _squat(shm / _name(), "world-writable", tmp_path / "unused")
    _squat(tmp / _name(), "symlink", tmp_path / "theirs")
    with pytest.raises(RuntimeError) as raised:
        ports.default_lock_dir(shm, tmp)
    message = str(raised.value)
    assert str(shm / _name()) in message and "writable by others" in message
    assert str(tmp / _name()) in message and "not a directory" in message
    assert "launcher.port_lock_dir" in message


def test_without_shm_the_tmp_one_is_taken_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=ports.__name__):
        path = ports.default_lock_dir(tmp_path / "missing", tmp_path)
    assert path == tmp_path / _name()
    assert "Not taking" not in caplog.text  # no /dev/shm: nothing to warn of


def test_a_configured_shared_directory_is_taken_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A group's own (2770, docs/slurm.md "Ports"): not checked.
    shared = tmp_path / "group-locks"
    shared.mkdir()
    shared.chmod(0o2770)

    def unexpected(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("a configured directory is not the default")

    monkeypatch.setattr(ports, "default_lock_dir", unexpected)
    domains = ports.RosDomains(shared)
    try:
        domain = domains.take(7)
    finally:
        domains.release()
    assert (shared / f"autoware_carla_scenario-ros-domain-{domain}.lock").exists()


def test_a_symlinked_lock_file_is_not_followed(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "autoware_carla_scenario-ros-domain-7.lock"
    link.symlink_to(target)
    assert ports._try_lock(link) is None
    # A regular one is taken.
    stream = ports._try_lock(tmp_path / "plain.lock")
    assert stream is not None
    stream.close()


# A job's own /dev/shm and /tmp (#4179): job_container/tmpfs and
# namespace/linux give each job both by default, so the default directories
# are refused there.  The mount tables are faked: <proc>/self and <proc>/1.

_ROOT = "28 1 254:0 / / rw,relatime - ext4 /dev/vda rw"


def _mount(mount_id: int, device: str, root: str, point: Path | str) -> str:
    point = os.path.realpath(point)
    return f"{mount_id} 28 {device} {root} {point} rw,relatime - tmpfs tmpfs rw"


def _proc(
    tmp_path: Path,
    mine: list[str],
    init: list[str] | None,
    namespaces: tuple[str, str] | None = None,
) -> Path:
    """A fake ``/proc``: this process's mount table and PID 1's (``None``:
    PID 1 cannot be seen), and their mount namespaces if given (else they
    cannot be read, as for a PID 1 not this user's)."""
    proc = tmp_path / "proc"
    for pid, table in (("self", mine), ("1", init)):
        if table is None:
            continue
        (proc / pid / "ns").mkdir(parents=True)
        (proc / pid / "mountinfo").write_text(
            "\n".join([_ROOT, *table]) + "\n", encoding="utf-8"
        )
    if namespaces is not None:
        (proc / "self" / "ns" / "mnt").symlink_to(namespaces[0])
        (proc / "1" / "ns" / "mnt").symlink_to(namespaces[1])
    return proc


def test_the_nodes_own_shm_is_taken(parents: tuple[Path, Path], tmp_path: Path) -> None:
    shm, tmp = parents
    table = [_mount(40, "0:24", "/", shm)]
    proc = _proc(tmp_path, table, table)
    assert ports.default_lock_dir(shm, tmp, proc=proc) == shm / _name()


def test_a_containers_bound_shm_is_taken(
    parents: tuple[Path, Path], tmp_path: Path
) -> None:
    # A namespace of its own, but the host's /dev/shm bound in: a mount id of
    # its own too, the same file system and directory.
    shm, tmp = parents
    proc = _proc(
        tmp_path,
        [_mount(912, "0:24", "/", shm)],
        [_mount(40, "0:24", "/", shm)],
        ("mnt:[4026532001]", "mnt:[4026531840]"),
    )
    assert ports.default_lock_dir(shm, tmp, proc=proc) == shm / _name()


def test_the_same_namespace_needs_no_mount_table(
    parents: tuple[Path, Path], tmp_path: Path
) -> None:
    shm, tmp = parents
    proc = _proc(
        tmp_path,
        [_mount(40, "0:99", "/", shm)],
        [],  # would say private: never read
        ("mnt:[4026531840]", "mnt:[4026531840]"),
    )
    assert ports.default_lock_dir(shm, tmp, proc=proc) == shm / _name()


def _job_container(shm: Path, tmp: Path) -> list[str]:
    # job_container/tmpfs: a fresh tmpfs on /dev/shm, and the job's directory
    # under BasePath (on the root file system) bound on /tmp.
    return [
        _mount(901, "0:88", "/", shm),
        _mount(902, "254:0", "/var/spool/slurm/tmpfs/1234/.1234", tmp),
    ]


def test_a_jobs_own_shm_and_tmp_are_refused(
    parents: tuple[Path, Path], tmp_path: Path
) -> None:
    shm, tmp = parents
    proc = _proc(tmp_path, _job_container(shm, tmp), [_mount(40, "0:24", "/", shm)])
    with pytest.raises(RuntimeError) as raised:
        ports.default_lock_dir(shm, tmp, proc=proc)
    message = str(raised.value)
    for path in (shm / _name(), tmp / _name()):
        assert f"{path} (is on a mount PID 1 does not share" in message
    assert "launcher.port_lock_dir" in message
    assert "job_container/tmpfs" in message
    assert f"/var/tmp/{_name()}" in message


def test_a_jobs_own_shm_falls_back_to_the_nodes_tmp(
    parents: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A site whose Dirs lists /dev/shm only.
    shm, tmp = parents
    proc = _proc(tmp_path, _job_container(shm, tmp)[:1], [_mount(40, "0:24", "/", shm)])
    with caplog.at_level(logging.WARNING, logger=ports.__name__):
        assert ports.default_lock_dir(shm, tmp, proc=proc) == tmp / _name()
    assert "is on a mount PID 1 does not share" in caplog.text


def test_without_shm_a_jobs_own_tmp_is_refused(tmp_path: Path) -> None:
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    proc = _proc(tmp_path, _job_container(tmp_path / "missing", tmp)[1:], [])
    with pytest.raises(RuntimeError, match="launcher.port_lock_dir"):
        ports.default_lock_dir(tmp_path / "missing", tmp, proc=proc)


@pytest.mark.parametrize("unseen", ["no PID 1", "no proc"])
def test_a_default_that_cannot_be_checked_is_taken(
    parents: tuple[Path, Path],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    unseen: str,
) -> None:
    # hidepid, or a PID 1 not this user's: taken as before.
    shm, tmp = parents
    proc = (
        _proc(tmp_path, _job_container(shm, tmp), None)
        if unseen == "no PID 1"
        else tmp_path / "no-proc"
    )
    with caplog.at_level(logging.DEBUG, logger=ports.__name__):
        assert ports.default_lock_dir(shm, tmp, proc=proc) == shm / _name()
    assert "Cannot tell whether" in caplog.text


def test_a_refusal_fails_the_slot_and_the_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Where the worker takes them without launcher.port_lock_dir.
    shm, tmp = tmp_path / "shm", tmp_path / "tmp"
    shm.mkdir()
    tmp.mkdir()
    proc = _proc(tmp_path, _job_container(shm, tmp), [])
    real = ports.default_lock_dir
    monkeypatch.setattr(ports, "default_lock_dir", lambda: real(shm, tmp, proc=proc))
    with pytest.raises(RuntimeError, match="launcher.port_lock_dir"):
        ports.acquire_slot(30000, 1, start=0)
    with pytest.raises(RuntimeError, match="launcher.port_lock_dir"):
        ports.RosDomains().take(0)


def test_a_configured_directory_is_never_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("a configured directory is not checked")

    configured = tmp_path / "locks"
    with port_range() as port_base:  # in the default directory: before the patch
        monkeypatch.setattr(ports, "_job_private", unexpected)
        slot = ports.acquire_slot(port_base, RANGE_SLOTS, start=0, lock_dir=configured)
        domains = ports.RosDomains(configured)
        try:
            domains.take(3)
        finally:
            domains.release()
            slot.release()
    assert (configured / f"autoware_carla_scenario-port-{slot.base}.lock").exists()


def test_the_mount_backing_a_path_is_the_top_one() -> None:
    table = "\n".join(
        [
            _ROOT,
            "24 28 0:6 / /dev rw - devtmpfs devtmpfs rw",
            "26 24 0:24 / /dev/shm rw - tmpfs tmpfs rw",
            "40 26 0:28 / /dev/shm rw - tmpfs tmpfs rw",  # stacked on 26
            "41 28 254:0 /srv/a\\040b /mnt/x\\040y rw - ext4 /dev/vda rw",
        ]
    )
    assert ports._backing(table, "/dev/shm/d") == ("0:28", "/d")
    assert ports._backing(table, "/dev/shmx") == ("0:6", "/shmx")
    assert ports._backing(table, "/mnt/x y/z") == ("254:0", "/srv/a b/z")
    assert ports._backing(table, "/var/tmp") == ("254:0", "/var/tmp")
    assert ports._backing("", "/var/tmp") is None
