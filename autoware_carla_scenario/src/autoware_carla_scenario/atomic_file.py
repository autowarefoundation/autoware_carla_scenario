"""Writing a file that others read while it is rewritten: in one rename.

``Path.write_text`` truncates before it writes, so a reader (the viewer, a
process sharing a cache) could find the file empty or half written, and a run
killed mid-write leaves it so for good: a truncated Protobuf message often
still parses, as a shorter one.  The data goes to a scratch file in the same
directory instead, closed (so flushed) and then renamed over the file: a
reader sees the old file or the new one, whole.

The file keeps what ``write_text`` would have kept: a symlink is written
through (the scratch file sits beside the file it names, which the rename
replaces), and an existing file keeps its permission bits.  A new file gets
the mode ``write_text`` would make, ``0o666`` less the umask: the scratch file
is created with ``0o666`` and the system takes the umask off, so the umask is
never read (and never set, as reading it takes in Python).

A directory built beside its place and renamed into it -- a package export,
a git map cache entry, a CommonRoad or SUMO cache entry -- is staged in
:func:`make_staging_dir`, a plain ``mkdir`` for the same reason: its mode is
``0o777`` less the umask, what any directory its owner makes gets, not
``tempfile.mkdtemp``'s 0700 (#2582, #4199).

Free of imports of the package, so that any module can use it
(:mod:`~autoware_carla_scenario.maps.cache`,
:mod:`~autoware_carla_scenario.authoring.package_export`,
:mod:`~autoware_carla_scenario.commonroad.map`,
:mod:`~autoware_carla_scenario.traffic.sumo.network`,
:mod:`~autoware_carla_scenario.batch_report`,
:mod:`~autoware_carla_scenario.t4_scene.convert`,
:mod:`~autoware_carla_scenario.wosac.convert`,
:mod:`~autoware_carla_scenario.wosac.pack`).
"""

from __future__ import annotations

import os
import secrets
import shutil
import stat
import uuid
from collections.abc import Iterable
from pathlib import Path

__all__ = [
    "make_staging_dir",
    "write_bytes_atomically",
    "write_chunks_atomically",
    "write_text_atomically",
]


#: How many characters of a file's name its scratch file's name takes: at
#: most 4 bytes each in UTF-8 (and 1 for a byte surrogateescape decoded), so
#: the scratch name stays within the 255 bytes a file name may have.
_SCRATCH_NAME_CHARS = 50


def _scratch(path: str) -> str:
    """A new, empty scratch file beside *path* (resolved), unique whichever
    thread, process or host writes (``O_EXCL``, and a random name); its name
    starts with a dot and ends in ``.tmp``, so a glob for the file's own
    pattern does not find it.  It is created with the mode ``0o666``, less
    the umask, what ``write_text`` gives a new file, not ``mkstemp``'s
    ``0o600``.  Of the file's own name it takes the first
    :data:`_SCRATCH_NAME_CHARS` characters: the rest of the scratch name is
    38 bytes, so a name ``write_text`` takes (up to 255 bytes) does not make
    one the system refuses as too long (#2953)."""
    name = os.path.join(
        os.path.dirname(path),
        f".{os.path.basename(path)[:_SCRATCH_NAME_CHARS]}.{uuid.uuid4().hex}.tmp",
    )
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o666)
    os.close(fd)
    return name


def make_staging_dir(parent: Path, prefix: str) -> Path:
    """Create a new, empty directory in *parent* named *prefix* and a random
    suffix, as ``tempfile.mkdtemp`` does, but with a plain ``mkdir``: its
    mode is the umask's (``0o777 & ~umask``), not mkdtemp's 0700.  For a
    directory that is moved into place once complete, which must then be as
    readable as any directory its owner creates -- by the other users of a
    shared cache or package (#2582, #4199).  The system takes the umask off,
    so the umask is never read (nor set, which reading it takes in Python,
    racing other threads)."""
    while True:
        path = parent / f"{prefix}{secrets.token_hex(4)}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def _replace(name: str, path: str, follow_symlinks: bool = True) -> None:
    """Give the scratch file *name* the permission bits of *path* (resolved),
    if it exists, and rename it over *path*.  Without *follow_symlinks*,
    only those of a regular file at *path* itself: the scratch file keeps
    the mode _scratch() made in place of a link, a FIFO or a device."""
    if follow_symlinks:
        try:
            shutil.copymode(path, name)
        except FileNotFoundError:
            pass  # A new file: it keeps the mode _scratch() made.
    else:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISREG(st.st_mode):
                os.chmod(name, stat.S_IMODE(st.st_mode))
    os.replace(name, path)


def write_text_atomically(
    path: Path,
    text: str,
    *,
    errors: str = "strict",
    follow_symlinks: bool = True,
) -> None:
    """Replace *path* with a file holding *text* (UTF-8), in one rename.

    *errors* is how what UTF-8 cannot encode (a lone surrogate) is written,
    as :meth:`str.encode` takes it: ``"backslashreplace"`` writes it as the
    escape (``\\udce9``) a JSON document reads back as the same string.

    The scratch file is removed when the write fails (an exception, or
    Ctrl-C, before the rename), so nothing that looks for the file finds one
    half written.  A symlink is written through, and the file keeps its mode
    (a new one gets ``write_text``'s, ``0o666`` less the umask).  Without
    *follow_symlinks*, whatever is at *path* itself is replaced instead -- a
    symbolic link, a FIFO -- by a regular file (``gate.errored``'s marker,
    whose readers do not follow a link, #3591).
    """
    target = os.path.realpath(path) if follow_symlinks else os.path.abspath(path)
    name = _scratch(target)
    try:
        Path(name).write_text(text, encoding="utf-8", errors=errors)
        _replace(name, target, follow_symlinks)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def write_bytes_atomically(path: Path, data: bytes) -> None:
    """Replace *path* with a file holding *data*, in one rename, as
    :func:`write_text_atomically` does text."""
    write_chunks_atomically(path, [data])


def write_chunks_atomically(path: Path, chunks: Iterable[bytes]) -> None:
    """Replace *path* with a file holding *chunks* one after the other, in one
    rename, as :func:`write_bytes_atomically` does one: for data too large to
    join first (a WOSAC submission's shard, written a scenario at a time)."""
    target = os.path.realpath(path)
    name = _scratch(target)
    try:
        with Path(name).open("wb") as stream:
            for chunk in chunks:
                stream.write(chunk)
        _replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
