"""The file helpers of the SLURM worker's start lock (``slurm.worker``).

The ``_old_*`` oracles below are ``slurm/worker.py``'s ``_NO_FLOCK_ERRNOS``,
``_LockId``, ``_lock_sibling()``, ``_server_now()``, ``_ServerClock``,
``_lock_identity()``, ``_create_lock()``, ``_release_lock()`` and
``_remove_stale()`` as they were before they moved into their own module
(#2116), copied verbatim but for their names (``_old_`` in front, and in the
calls between them).  What the worker has now must do the same: return the
same, raise the same, leave the same files with the same bytes and modes, and
make the same system calls (``os.open`` with its flags and mode,
``os.write``, ``os.fstat``, ``os.close``, ``os.unlink``) in the same order,
closing every descriptor it opens, whether a call succeeds or fails part-way
(an ``OSError`` or a ``KeyboardInterrupt`` from any of them).

Lock files hold any bytes: empty, ASCII tokens, invalid UTF-8, a BOM, CR, LF
and CRLF, sequences cut at the end, and random bytes longer than a read
buffer.  The server clock runs on a fake ``time.monotonic()`` and a fake probe
(``_server_now``), over random sequences of reads, NaN and infinities among
them, comparing every answer, every probe and every clock read.
"""

from __future__ import annotations

import contextlib
import errno
import math
import os
import random
import re
import time
import uuid
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.slurm import worker

# -- the oracles: slurm/worker.py as it was ------------------------------------

#: The errors of a ``flock`` the file system does not support (some NFS and
#: Lustre mounts): the start lock is then taken with an ``O_EXCL`` file.
_OLD_NO_FLOCK_ERRNOS = frozenset(
    {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOLCK, errno.EINVAL}
)


#: A lock file's identity: its device, inode, mtime (ns) and token.  The
#: mtime tells a lock apart from a later one that reuses its inode: a lock
#: is only taken over once it is old, and a new one is not.
_OldLockId = tuple[int, int, int, str]


def _old_lock_sibling(path: Path, kind: str) -> Path:
    """A name beside *path* that no other process uses."""
    return path.with_name(f"{path.name}.{kind}.{uuid.uuid4().hex}")


def _old_server_now(path: Path) -> float:
    """The time by the clock of the file system holding *path*: the mtime of
    a file created beside it.

    A lock's mtime is set by that clock too (the NFS server's), so the age of
    a lock is measured with one clock, whatever the skew between this node's
    and the server's.
    """
    probe = _old_lock_sibling(path, "probe")
    fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        return os.fstat(fd).st_mtime
    finally:
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(probe)


class _OldServerClock:
    """The file server's clock, as seen from beside *path*.

    Its offset from this node's ``time.monotonic()`` (which no clock
    adjustment moves) is measured with a probe file (:func:`_server_now`)
    the first time it is read, and again whenever a file looks stale by it,
    so polling costs no probe file and nothing is judged stale by an
    estimate alone.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset: float | None = None

    def now(self) -> float:
        """The server's time, measured now."""
        server = _old_server_now(self._path)
        self._offset = server - time.monotonic()
        return server

    def stale(self, mtime: float, after: float) -> bool:
        """Whether a file of *mtime* is more than *after* seconds old."""
        if self._offset is not None and (
            time.monotonic() + self._offset - mtime <= after
        ):
            return False
        return self.now() - mtime > after


def _old_lock_identity(path: Path) -> tuple[_OldLockId, float] | None:
    """The identity of the lock file at *path* and its mtime; ``None`` when
    there is none."""
    try:
        with open(path, "rb") as stream:
            token = stream.read().decode("utf-8", "replace")
            st = os.fstat(stream.fileno())
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns, token), st.st_mtime


def _old_create_lock(path: Path, token: str) -> bool:
    """Create *path* holding *token* with ``O_EXCL``; whether it was not
    there yet."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, token.encode("utf-8"))
    except BaseException:
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(path)  # just made, and no one takes over a fresh lock
        raise
    os.close(fd)
    return True


def _old_release_lock(path: Path, token: str) -> None:
    """Remove *path* if it still holds *token*.

    Between the read and the unlink the lock can only change hands if it is
    taken over as stale in that moment, i.e. if it was held for longer than
    it may be.
    """
    held = _old_lock_identity(path)
    if held is not None and held[0][3] == token:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


def _old_remove_stale(path: Path, stale: _OldLockId) -> bool:
    """Unlink *path* if it is still the lock judged stale as *stale*; whether
    it was.

    Nothing is renamed or put back: a lock other than *stale* is left where
    it is.  Between the check and the unlink *path* can only change if the
    holder of *stale* is alive after all, or another waiter removes *stale*
    meanwhile, which :func:`_take_over` rules out but for a waiter that
    stalled past :data:`_TAKEOVER_STALE_AFTER`.
    """
    seen = _old_lock_identity(path)
    if seen is None or seen[0] != stale:
        return False
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    return True


# -- harness -------------------------------------------------------------------


def _open_fds() -> list[str]:
    return sorted(os.listdir("/proc/self/fd"))


@pytest.fixture
def no_fd_leak() -> Iterator[None]:
    """Fail the test if it leaves a descriptor open."""
    before = _open_fds()
    yield
    assert _open_fds() == before


class _Calls:
    """``os.open``, ``os.write``, ``os.fstat``, ``os.close`` and ``os.unlink``
    recorded in order, with paths relative to *root* and descriptors
    numbered in the order they were opened; any of them can be made to
    raise at its n-th call."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.log: list[tuple[Any, ...]] = []
        self.fds: dict[int, int] = {}
        self.fail: dict[tuple[str, int], BaseException] = {}
        self.count: dict[str, int] = {}

    def _path(self, path: Any) -> str:
        return os.path.relpath(os.fspath(path), self.root)

    def _fd(self, fd: int) -> Any:
        return ("fd", self.fds.get(fd, f"other{fd}"))

    def _maybe_fail(self, name: str) -> None:
        n = self.count[name] = self.count.get(name, 0) + 1
        exc = self.fail.get((name, n))
        if exc is not None:
            self.log.append((name, "raised", type(exc).__name__))
            raise exc

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_open, real_write = os.open, os.write
        real_fstat, real_close, real_unlink = os.fstat, os.close, os.unlink

        def fake_open(path: Any, flags: int, mode: int = 0o777, **kw: Any) -> int:
            self.log.append(("open", self._path(path), flags, mode, kw))
            self._maybe_fail("open")
            fd = real_open(path, flags, mode, **kw)
            self.fds[fd] = len(self.fds)
            return fd

        def fake_write(fd: int, data: bytes) -> int:
            self.log.append(("write", self._fd(fd), bytes(data)))
            self._maybe_fail("write")
            return real_write(fd, data)

        def fake_fstat(fd: int) -> os.stat_result:
            self.log.append(("fstat", self._fd(fd)))
            self._maybe_fail("fstat")
            return real_fstat(fd)

        def fake_close(fd: int) -> None:
            self.log.append(("close", self._fd(fd)))
            self._maybe_fail("close")
            real_close(fd)

        def fake_unlink(path: Any, **kw: Any) -> None:
            self.log.append(("unlink", self._path(path), kw))
            self._maybe_fail("unlink")
            real_unlink(path, **kw)

        monkeypatch.setattr(os, "open", fake_open)
        monkeypatch.setattr(os, "write", fake_write)
        monkeypatch.setattr(os, "fstat", fake_fstat)
        monkeypatch.setattr(os, "close", fake_close)
        monkeypatch.setattr(os, "unlink", fake_unlink)


def _outcome(call: Callable[[], Any]) -> tuple[str, Any]:
    try:
        return "returned", call()
    except BaseException as exc:  # noqa: BLE001 -- KeyboardInterrupt too
        return "raised", (type(exc), exc.args)


def _files(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mode)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _compare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setup: Callable[[Path], Any],
    old: Callable[[Path, Any], Any],
    new: Callable[[Path, Any], Any],
    fail: dict[tuple[str, int], BaseException] | None = None,
) -> tuple[str, Any]:
    """Run *old* and *new* each in a directory *setup* prepared the same way,
    and compare what they return or raise, the calls they make and the files
    they leave."""
    results = []
    for name, fn in (("old", old), ("new", new)):
        root = tmp_path / name
        root.mkdir()
        arg = setup(root)
        calls = _Calls(root)
        calls.fail = dict(fail or {})
        before = _open_fds()
        with monkeypatch.context() as m:
            calls.install(m)
            outcome = _outcome(partial(fn, root, arg))
        assert _open_fds() == before, f"{name} left a descriptor open"
        results.append((outcome, calls.log, _files(root)))
    assert results[0] == results[1]
    return results[0][0]


_ERRORS: list[BaseException] = [
    OSError(errno.EIO, "I/O error"),
    OSError(errno.ENOSPC, "No space left on device"),
    FileNotFoundError(errno.ENOENT, "gone"),
    PermissionError(errno.EACCES, "denied"),
    KeyboardInterrupt("signal SIGTERM"),
]


# -- constants -----------------------------------------------------------------


def test_the_flock_errnos_and_the_lock_id_are_as_they_were() -> None:
    assert isinstance(worker._NO_FLOCK_ERRNOS, frozenset)
    assert worker._NO_FLOCK_ERRNOS == _OLD_NO_FLOCK_ERRNOS
    # Linux's values, which the errno shim of the check declares.
    assert sorted(worker._NO_FLOCK_ERRNOS) == [22, 37, 38, 95]
    assert worker._LockId == _OldLockId


# -- _lock_identity ------------------------------------------------------------


def _contents() -> list[bytes]:
    rng = random.Random(2116)
    fixed = [
        b"",
        b"host:123:0123456789abcdef0123456789abcdef",
        b"\xff",
        b"\xff\xfe\x00t",
        b"\xef\xbb\xbftoken",
        b"a\r\nb\rc\nd",
        b"\r",
        b"abc\r",
        b"\r\n",
        b"\xe2\x82",
        b"\xe2\x82\xac",
        b"\xe2\x82\xactail\xe2",
        b"\x00\x00",
        b"\xed\xa0\x80",  # an encoded surrogate: invalid UTF-8
        b"\xf4\x90\x80\x80",  # past U+10FFFF
        "日本語のトークン".encode(),
        b"x" * 8191 + "€".encode(),  # straddling a read buffer
        b"x" * 8190 + b"\r\n" + b"y",
        b"x" * 8192 + b"\r",
    ]
    drawn = [
        bytes(rng.randrange(256) for _ in range(rng.choice([1, 7, 100, 9000, 20000])))
        for _ in range(40)
    ]
    mixed = [
        b"".join(
            rng.choice([b"\r", b"\n", b"\r\n", "é".encode(), b"\xc3", b"a", b"\x80"])
            for _ in range(rng.randrange(1, 3000))
        )
        for _ in range(40)
    ]
    return fixed + drawn + mixed


def test_a_lock_files_identity_is_read_as_it_was(
    tmp_path: Path, no_fd_leak: None
) -> None:
    for i, data in enumerate(_contents()):
        path = tmp_path / f"lock{i}"
        path.write_bytes(data)
        old = _old_lock_identity(path)
        new = worker._lock_identity(path)
        assert new == old, data[:40]
        assert new is not None
        assert new[0][3] == data.decode("utf-8", "replace")
        assert type(new[0][3]) is str and type(new[1]) is float


def test_a_missing_lock_has_no_identity_and_a_directory_raises(
    tmp_path: Path, no_fd_leak: None
) -> None:
    assert worker._lock_identity(tmp_path / "missing") is None
    assert _old_lock_identity(tmp_path / "missing") is None
    assert _outcome(lambda: worker._lock_identity(tmp_path)) == _outcome(
        lambda: _old_lock_identity(tmp_path)
    )
    assert _outcome(lambda: worker._lock_identity(tmp_path))[1][0] is (
        IsADirectoryError
    )
    # A parent that is a file: NotADirectoryError, not swallowed.
    (tmp_path / "file").write_text("x")
    assert _outcome(lambda: worker._lock_identity(tmp_path / "file" / "x")) == (
        _outcome(lambda: _old_lock_identity(tmp_path / "file" / "x"))
    )


@pytest.mark.parametrize("exc", _ERRORS, ids=repr)
def test_a_failing_fstat_of_the_identity_closes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException
) -> None:
    def setup(root: Path) -> Path:
        (root / "lock").write_bytes(b"tok")
        return root / "lock"

    _compare(
        tmp_path,
        monkeypatch,
        setup,
        lambda _r, p: _old_lock_identity(p),
        lambda _r, p: worker._lock_identity(p),
        fail={("fstat", 1): exc},
    )


# -- _create_lock --------------------------------------------------------------


@pytest.mark.parametrize(
    "token",
    ["host:1:abc", "", "日本:42:é", "a\r\nb", "\x00", "\ud800", "x" * 70000],
    ids=repr,
)
@pytest.mark.parametrize("existing", [None, b"other"])
def test_creating_a_lock_is_as_it_was(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
    existing: bytes | None,
) -> None:
    def setup(root: Path) -> Path:
        if existing is not None:
            (root / "lock").write_bytes(existing)
        return root / "lock"

    outcome = _compare(
        tmp_path,
        monkeypatch,
        setup,
        lambda _r, p: _old_create_lock(p, token),
        lambda _r, p: worker._create_lock(p, token),
    )
    if token == "\ud800" and existing is None:  # encoded only once created
        assert outcome[0] == "raised" and outcome[1][0] is UnicodeEncodeError
    else:
        assert outcome == ("returned", existing is None)


@pytest.mark.parametrize("umask", [0o022, 0o077, 0o000])
def test_a_created_lock_has_the_mode_it_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, umask: int
) -> None:
    previous = os.umask(umask)
    try:
        _compare(
            tmp_path,
            monkeypatch,
            lambda root: root / "lock",
            lambda _r, p: _old_create_lock(p, "t"),
            lambda _r, p: worker._create_lock(p, "t"),
        )
    finally:
        os.umask(previous)
    assert (tmp_path / "new" / "lock").stat().st_mode & 0o777 == 0o644 & ~umask


@pytest.mark.parametrize("exc", _ERRORS, ids=repr)
@pytest.mark.parametrize("where", ["open", "write", "unlink"])
def test_a_failing_creation_cleans_up_as_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException, where: str
) -> None:
    fail = {(where, 1): exc}
    if where == "unlink":  # only reached when the write failed
        fail[("write", 1)] = OSError(errno.EIO, "I/O error")
    _compare(
        tmp_path,
        monkeypatch,
        lambda root: root / "lock",
        lambda _r, p: _old_create_lock(p, "tok"),
        lambda _r, p: worker._create_lock(p, "tok"),
        fail=fail,
    )


def test_a_failing_close_of_a_created_lock_is_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The close made to fail leaves its descriptor open in both (the fake
    raises before closing): what each returns, raises and calls is compared,
    and the descriptor is then closed here."""
    for write_fails in (True, False):
        results = []
        for name, fn in (("old", _old_create_lock), ("new", worker._create_lock)):
            root = tmp_path / f"{name}-{write_fails}"
            root.mkdir()
            calls = _Calls(root)
            calls.fail = {("close", 1): OSError(errno.EIO, "I/O error")}
            if write_fails:
                calls.fail[("write", 1)] = KeyboardInterrupt("signal SIGTERM")
            before = set(_open_fds())
            with monkeypatch.context() as m:
                calls.install(m)
                outcome = _outcome(partial(fn, root / "lock", "tok"))
            for fd in set(_open_fds()) - before:
                with contextlib.suppress(OSError):
                    os.close(int(fd))
            results.append((outcome, calls.log, _files(root)))
        assert results[0] == results[1]


# -- _release_lock and _remove_stale -------------------------------------------


@pytest.mark.parametrize("held", [None, b"mine", b"theirs", b"\xffmine"])
@pytest.mark.parametrize(
    "unlink_fails", [None, FileNotFoundError(errno.ENOENT, "x"), *_ERRORS[:2]]
)
def test_releasing_a_lock_is_as_it_was(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    held: bytes | None,
    unlink_fails: BaseException | None,
) -> None:
    def setup(root: Path) -> Path:
        if held is not None:
            (root / "lock").write_bytes(held)
        return root / "lock"

    fail = {} if unlink_fails is None else {("unlink", 1): unlink_fails}
    _compare(
        tmp_path,
        monkeypatch,
        setup,
        lambda _r, p: _old_release_lock(p, "mine"),
        lambda _r, p: worker._release_lock(p, "mine"),
        fail=fail,
    )


@pytest.mark.parametrize(
    "judged", ["same", "token", "inode", "mtime", "device", "missing"]
)
@pytest.mark.parametrize(
    "unlink_fails", [None, FileNotFoundError(errno.ENOENT, "x"), *_ERRORS[:2]]
)
def test_removing_a_stale_lock_is_as_it_was(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judged: str,
    unlink_fails: BaseException | None,
) -> None:
    def setup(root: Path) -> tuple[Path, Any]:
        path = root / "lock"
        path.write_bytes(b"dead-task")
        old = time.time() - 3600
        os.utime(path, (old, old))
        st = path.stat()
        stale: Any = (st.st_dev, st.st_ino, st.st_mtime_ns, "dead-task")
        if judged == "token":
            stale = (*stale[:3], "other")
        elif judged == "inode":
            stale = (stale[0], stale[1] + 1, *stale[2:])
        elif judged == "mtime":
            stale = (*stale[:2], stale[2] + 1, stale[3])
        elif judged == "device":
            stale = (stale[0] + 1, *stale[1:])
        elif judged == "missing":
            path.unlink()
        return path, stale

    fail = {} if unlink_fails is None else {("unlink", 1): unlink_fails}
    outcome = _compare(
        tmp_path,
        monkeypatch,
        setup,
        lambda _r, a: _old_remove_stale(*a),
        lambda _r, a: worker._remove_stale(*a),
        fail=fail,
    )
    if judged != "same":
        assert outcome == ("returned", False)


# -- _lock_sibling and _server_now ---------------------------------------------


class _FixedUuids:
    """``uuid.uuid4`` handing out 1, 2, 3, ... and counting its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> uuid.UUID:
        self.calls += 1
        return uuid.UUID(int=self.calls, version=4)


def test_a_siblings_name_is_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, kind in [("start.lock.excl", "probe"), ("x", "takeover"), ("é", "")]:
        path = Path("/batch") / name
        olds, news = _FixedUuids(), _FixedUuids()
        monkeypatch.setattr(uuid, "uuid4", olds)
        old = [_old_lock_sibling(path, kind) for _ in range(3)]
        monkeypatch.setattr(uuid, "uuid4", news)
        new = [worker._lock_sibling(path, kind) for _ in range(3)]
        assert new == old and olds.calls == news.calls == 3
    monkeypatch.undo()
    sibling = worker._lock_sibling(Path("/b/start.lock.excl"), "probe")
    assert re.fullmatch(r"start\.lock\.excl\.probe\.[0-9a-f]{32}", sibling.name)
    assert sibling.parent == Path("/b")


@pytest.mark.parametrize(
    "fail",
    [
        {},
        {("open", 1): FileExistsError(errno.EEXIST, "exists")},
        *[{("open", 1): exc} for exc in _ERRORS],
        *[{("fstat", 1): exc} for exc in _ERRORS],
        *[{("unlink", 1): exc} for exc in _ERRORS],
        {("fstat", 1): OSError(errno.EIO, "x"), ("unlink", 1): KeyboardInterrupt()},
    ],
    ids=repr,
)
def test_the_server_clocks_probe_is_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: dict[Any, BaseException]
) -> None:
    def setup(root: Path) -> Path:
        monkeypatch.setattr(uuid, "uuid4", _FixedUuids())
        return root / "start.lock.excl"

    outcome = _compare(
        tmp_path,
        monkeypatch,
        setup,
        lambda _r, p: _old_server_now(p) > 0,
        lambda _r, p: worker._server_now(p) > 0,
        fail=fail,
    )
    if (
        not fail
        or list(fail) == [("unlink", 1)]
        and not isinstance(fail[("unlink", 1)], KeyboardInterrupt)
    ):
        assert outcome == ("returned", True)


def test_the_probe_returns_the_probes_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_fd_leak: None
) -> None:
    real_fstat = os.fstat
    seen: list[float] = []

    def fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        seen.append(st.st_mtime)
        return st

    monkeypatch.setattr(os, "fstat", fstat)
    old = _old_server_now(tmp_path / "lock")
    new = worker._server_now(tmp_path / "lock")
    assert [old, new] == seen
    assert list(tmp_path.iterdir()) == []


# -- _ServerClock --------------------------------------------------------------


class _Script:
    """A fake ``time.monotonic()`` and a fake probe, each answering from its
    own list of values and recording its reads."""

    def __init__(self, monotonic: list[float], server: list[float]) -> None:
        self._monotonic = iter(monotonic)
        self._server = iter(server)
        self.log: list[tuple[str, Any]] = []

    def monotonic(self) -> float:
        value = next(self._monotonic)
        self.log.append(("monotonic", value))
        return value

    def server_now(self, path: Path) -> float:
        value = next(self._server)
        self.log.append(("probe", path))
        if isinstance(value, BaseException):
            raise value
        return value


def _special(rng: random.Random) -> float:
    return rng.choice([math.nan, math.inf, -math.inf, 0.0, -0.0, 1e308, -1e308])


def _clock_run(
    clock_cls: type, set_probe: Callable[[Any], None], script: _Script, ops: list[Any]
) -> list[Any]:
    set_probe(script.server_now)
    clock = clock_cls(Path("/batch/start.lock.excl"))
    answers = []
    for op in ops:
        if op[0] == "now":
            answers.append(_outcome(clock.now))
        else:
            answers.append(_outcome(partial(clock.stale, op[1], op[2])))
    return [answers, script.log]


def test_the_server_clock_answers_as_it_did(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(1360)
    new_globals = worker._ServerClock.now.__globals__
    for _ in range(400):
        n = rng.randrange(1, 12)
        ops: list[Any] = []
        for _ in range(n):
            if rng.random() < 0.2:
                ops.append(("now",))
            else:
                mtime = _special(rng) if rng.random() < 0.1 else rng.uniform(0, 2e3)
                after = _special(rng) if rng.random() < 0.1 else rng.uniform(0, 120)
                ops.append(("stale", mtime, after))
        monotonic = [
            _special(rng) if rng.random() < 0.05 else rng.uniform(0, 2e3)
            for _ in range(3 * n)
        ]
        server: list[Any] = [
            _special(rng) if rng.random() < 0.05 else rng.uniform(0, 4e3)
            for _ in range(3 * n)
        ]
        if rng.random() < 0.2:
            server[rng.randrange(len(server))] = rng.choice(_ERRORS)
        results = []
        for clock_cls, set_probe in (
            (
                _OldServerClock,
                lambda f: monkeypatch.setitem(globals(), "_old_server_now", f),
            ),
            (
                worker._ServerClock,
                lambda f: monkeypatch.setitem(new_globals, "_server_now", f),
            ),
        ):
            script = _Script(monotonic, server)
            with monkeypatch.context() as m:
                m.setattr(time, "monotonic", script.monotonic)
                results.append(_clock_run(clock_cls, set_probe, script, ops))
        assert repr(results[0]) == repr(results[1]), ops


def test_the_server_clock_probes_once_while_polling_a_fresh_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Polling a fresh lock reads the probe once, then the offset only; a
    lock that looks stale by the offset is probed again before it is judged
    stale."""
    script = _Script([10.0, 11.0, 12.0, 100.0], [1000.0, 1100.0])
    monkeypatch.setattr(time, "monotonic", script.monotonic)
    monkeypatch.setitem(
        worker._ServerClock.now.__globals__, "_server_now", script.server_now
    )
    clock = worker._ServerClock(Path("/b/lock"))
    assert clock.stale(995.0, 60.0) is False  # probe: offset 990
    assert clock.stale(995.0, 60.0) is False  # 11 + 990 - 995 <= 60
    # 12 + 990 - 940 = 62 by the offset: probed again (1100) before judged.
    assert clock.stale(940.0, 60.0) is True
    assert [kind for kind, _ in script.log] == [
        "probe",
        "monotonic",
        "monotonic",
        "monotonic",
        "probe",
        "monotonic",
    ]


def test_the_worker_re_exports_the_start_locks_own_objects() -> None:
    """slurm.worker's names are slurm.start_lock's objects.  _take_over()
    and _TAKEOVER_STALE_AFTER moved there too (#2144): a test that replaces
    what _take_over() reads (_create_lock, _remove_stale,
    _TAKEOVER_STALE_AFTER) replaces start_lock's; the worker's
    _exclusive_file() and _start_lock() stay there, and read the worker's
    _create_lock and _take_over."""
    from autoware_carla_scenario.slurm import start_lock

    for name in (
        "_NO_FLOCK_ERRNOS",
        "_LockId",
        "_ServerClock",
        "_create_lock",
        "_lock_identity",
        "_lock_sibling",
        "_release_lock",
        "_remove_stale",
        "_server_now",
        "_take_over",
        "_TAKEOVER_STALE_AFTER",
    ):
        assert getattr(worker, name) is getattr(start_lock, name), name
    assert worker._take_over.__module__ == start_lock.__name__
    for name in ("_exclusive_file", "_start_lock"):
        assert getattr(worker, name).__module__ == worker.__name__
    assert start_lock._TAKEOVER_STALE_AFTER == 10.0


# -- _take_over (#2144) --------------------------------------------------------
#
# slurm/worker.py's _TAKEOVER_STALE_AFTER and _take_over() as they were before
# they moved into slurm.start_lock (#2144), copied verbatim but for their
# names (_old_ / _OLD_ in front, and in the calls of the oracles above).


#: How old (by the file server's clock) the takeover mutex of a lock file is
#: when the waiter holding it was killed: it is held for a few file
#: operations only.
_OLD_TAKEOVER_STALE_AFTER = 10.0


def _old_take_over(
    path: Path,
    stale: _OldLockId,
    clock: _OldServerClock,
    stale_after: float,
    token: str,
) -> bool:
    """Remove the lock at *path* judged stale as *stale*, if it still is it,
    one waiter at a time; whether this waiter removed it (and need not wait
    before trying the lock again).

    The waiters taking over one stale lock share a mutex keyed to its
    identity and made of generations: ``<path>.takeover.<ino>-<mtime>.<g>``,
    created with ``O_EXCL``.  A waiter creates generation 1, or generation
    g+1 once it has seen generation g and found it stale (its creator was
    killed: :data:`_TAKEOVER_STALE_AFTER` seconds by the server's clock).
    Creating never removes anything, so each generation has one winner, and
    a waiter that finds the newest generation live leaves the takeover to
    its creator.  The winner of generation g backs off, leaving its
    generation in place, if generation g+1 exists; otherwise it checks
    again that *path* is still *stale* and stale, unlinks it
    (:func:`_remove_stale`), and removes generations 1 to g.  Except in the
    cases below:

    - Of the waiters that judged lock L1 stale together, one removes it;
      the others find generation g live, or, once it is removed, win a
      generation of their own, find *path* free or holding a fresh lock L2
      (another identity), and leave it alone.  No waiter renames, puts back
      or removes a live lock.
    - A waiter killed while holding generation g leaves it and L1: after
      :data:`_TAKEOVER_STALE_AFTER` seconds one waiter wins g+1 and removes
      both; the waiters that arrive together find generation g stale at once
      and still only one of them wins g+1.  A missing generation below a
      dead one (its winner stalled, found itself superseded by a winner that
      was then killed) is won again, left in place, and climbed past once
      it is stale.  A mutex of a lock already removed only leads its winner
      to find the lock gone.

    The cases: a holder alive past its staleness.  The holder of L1 if it
    held it past *stale_after* (which the stagger's spacing + 60 s rules out
    but for a stalled node); or the winner of generation g if it stalled for
    :data:`_TAKEOVER_STALE_AFTER` seconds, so that g+1 was won as well (two
    winners of the mutex) -- right between its last check of *path* and its
    unlink while the winner of g+1 removed L1 and a task made L2, it removes
    L2.  Only then may two tasks hold the lock.
    """
    prefix = f"{path.name}.takeover.{stale[1]}-{stale[2]}."
    generation = 1
    while True:
        mutex = path.with_name(f"{prefix}{generation}")
        if _old_create_lock(mutex, token):
            break
        seen = _old_lock_identity(mutex)
        if seen is None:
            continue  # removed by a winner that found L1 gone: try it again
        if not clock.stale(seen[1], _OLD_TAKEOVER_STALE_AFTER):
            return False  # its winner is taking the lock over
        generation += 1
    if path.with_name(f"{prefix}{generation + 1}").exists():
        # Superseded (this generation was missing, or this waiter stalled):
        # generation g+1's winner removes 1 to g+1, or, if it was killed,
        # this generation goes stale and the next waiter climbs past both.
        # Removing it here would leave a gap below a dead g+1 that every
        # waiter would fill and back off from, for ever.
        return False
    seen = _old_lock_identity(path)
    removed = (
        seen is not None
        and seen[0] == stale
        and clock.stale(seen[1], stale_after)
        and _old_remove_stale(path, stale)
    )
    # The lock judged stale is gone: its mutex goes too.
    for old in range(generation, 0, -1):
        with contextlib.suppress(OSError):
            os.unlink(path.with_name(f"{prefix}{old}"))
    return removed


class _FakeClock:
    """A server clock that answers ``stale()`` from *answers* (then ``True``),
    recording each age it is asked about and the mtime's file, by mtime."""

    def __init__(self, answers: list[bool], mtimes: dict[float, str]) -> None:
        self.answers = list(answers)
        self.mtimes = mtimes
        self.asked: list[tuple[str, float]] = []

    def stale(self, mtime: float, after: float) -> bool:
        self.asked.append((self.mtimes.get(mtime, "?"), after))
        return self.answers.pop(0) if self.answers else True


_MUTEXES: dict[str, list[tuple[int, bool]]] = {
    # generation -> whether its mtime is an hour old
    "none": [],
    "gen1": [(1, False)],
    "gen1-old": [(1, True)],
    "gen1-gen2": [(1, True), (2, False)],
    "gen2-only": [(2, True)],
    "gen1-gen3": [(1, True), (3, True)],
}


def _takeover_setup(lock: str, mutexes: str) -> Callable[[Path], Any]:
    def setup(root: Path) -> Any:
        path = root / "start.lock.excl"
        path.write_bytes(b"dead-host:1:task")
        old = time.time() - 3600
        os.utime(path, (old, old))
        st = path.stat()
        stale = (st.st_dev, st.st_ino, st.st_mtime_ns, "dead-host:1:task")
        if lock == "missing":
            path.unlink()
        elif lock == "replaced":
            path.unlink()
            path.write_bytes(b"live-host:2:task")
        elif lock == "rewritten":  # the same inode, a later mtime
            path.write_bytes(b"dead-host:1:task")
        # Every file is given an mtime of its own: two written within the
        # clock's tick (a few ms) would share one, and the fake clock, which
        # names a file by its mtime, would name the one written last for both.
        now = time.time()
        if lock in ("replaced", "rewritten"):
            os.utime(path, (now, now))
        prefix = f"{path.name}.takeover.{stale[1]}-{stale[2]}."
        mtimes = {st.st_mtime: "lock"}
        for generation, aged in _MUTEXES[mutexes]:
            mutex = root / f"{prefix}{generation}"
            mutex.write_bytes(b"waiter:%d" % generation)
            then = old - generation if aged else now + generation
            os.utime(mutex, (then, then))
            mtimes[mutex.stat().st_mtime] = f"mutex{generation}"
        if path.exists():
            mtimes[path.stat().st_mtime] = "lock"
        return path, stale, mtimes

    return setup


def _takeover_run(
    take_over: Callable[..., bool], answers: list[bool]
) -> Callable[[Path, Any], Any]:
    def run(root: Path, arg: Any) -> Any:
        path, stale, mtimes = arg
        clock = _FakeClock(answers, mtimes)
        return take_over(path, stale, clock, 60.0, "me:1:token"), clock.asked

    return run


def _compare_takeover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setup: Callable[[Path], Any],
    answers: list[bool],
    fail: dict[tuple[str, int], BaseException] | None = None,
) -> None:
    """:func:`_compare` for a takeover: the lock judged stale has an inode and
    mtime of its own in each directory, which its mutexes are named after,
    and the stream a lock's identity is read through a descriptor of its own:
    both are written alike before the runs are compared."""
    results = []
    for name, fn in (("old", _old_take_over), ("new", worker._take_over)):
        root = tmp_path / name
        root.mkdir()
        arg = setup(root)
        stale = arg[1]
        calls = _Calls(root)
        calls.fail = dict(fail or {})
        before = _open_fds()
        with monkeypatch.context() as m:
            calls.install(m)
            outcome = _outcome(partial(_takeover_run(fn, answers), root, arg))
        # A close made to fail leaves its descriptor open in both (the fake
        # raises before closing): it is closed here, once its run is over.
        opened = {number: fd for fd, number in calls.fds.items()}
        for entry, then in zip(calls.log, calls.log[1:]):
            if entry[0] == "close" and then[:2] == ("close", "raised"):
                with contextlib.suppress(OSError):
                    os.close(opened[entry[1][1]])
        assert _open_fds() == before, f"{name} left a descriptor open"
        text = repr((outcome, calls.log, _files(root)))
        text = text.replace(f".{stale[1]}-{stale[2]}.", ".<id>.")
        results.append(re.sub(r"'other\d+'", "'other'", text))
    assert results[0] == results[1]


_ANSWERS = [[], [False], [True, False], [False, True], [True, True, False]]


@pytest.mark.parametrize("answers", range(len(_ANSWERS)))
@pytest.mark.parametrize("mutexes", sorted(_MUTEXES))
@pytest.mark.parametrize("lock", ["stale", "missing", "replaced", "rewritten"])
def test_a_takeover_is_as_it_was(
    lock: str,
    mutexes: str,
    answers: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_fd_leak: None,
) -> None:
    _compare_takeover(
        tmp_path, monkeypatch, _takeover_setup(lock, mutexes), _ANSWERS[answers]
    )


@pytest.mark.parametrize("error", range(len(_ERRORS)))
@pytest.mark.parametrize(
    "call",
    [
        ("open", 1),
        ("open", 2),
        ("write", 1),
        ("write", 2),
        ("close", 1),
        ("fstat", 1),
        ("fstat", 2),
        ("unlink", 1),
        ("unlink", 2),
        ("unlink", 3),
    ],
)
@pytest.mark.parametrize("mutexes", ["none", "gen1-old", "gen1-gen3"])
@pytest.mark.parametrize("lock", ["stale", "replaced"])
def test_a_failing_takeover_is_as_it_was(
    lock: str,
    mutexes: str,
    call: tuple[str, int],
    error: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_fd_leak: None,
) -> None:
    _compare_takeover(
        tmp_path,
        monkeypatch,
        _takeover_setup(lock, mutexes),
        [],
        fail={call: _ERRORS[error]},
    )


def test_an_existing_mutex_reported_taken_is_retried_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_fd_leak: None
) -> None:
    """``_create_lock`` refused by ``O_EXCL`` for a mutex that is then gone
    (its winner removed it): the same generation is tried again."""
    _compare_takeover(
        tmp_path,
        monkeypatch,
        _takeover_setup("stale", "none"),
        [],
        fail={("open", 1): FileExistsError(errno.EEXIST, "File exists")},
    )


def test_the_takeover_staleness_is_as_it_was() -> None:
    assert worker._TAKEOVER_STALE_AFTER == _OLD_TAKEOVER_STALE_AFTER == 10.0
    assert type(worker._TAKEOVER_STALE_AFTER) is float
