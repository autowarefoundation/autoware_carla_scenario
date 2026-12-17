"""Reading a file found in an output tree only when it is a regular file.

A reader that globs a directory of runs (``*_gate.json``, a SLURM batch's
``slurm/submissions/*.json``) and opens what it finds with
``Path.read_text()`` hangs on a FIFO there: ``open()`` of a FIFO with no
writer blocks until one comes, which may be never (#3591, #3593, #3603,
#3604).  :func:`read_regular_text` -- and, for a file read as bytes,
:func:`read_regular_bytes` and :func:`open_regular` -- looks at the path
before it opens it, opens it without waiting for a writer, and looks at what
it opened again, so neither a FIFO there nor one put there in between is
read; a device or a socket is not read either.

Free of imports of the package, so that any module can use it.
"""

from __future__ import annotations

import errno
import io
import os
import stat
from pathlib import Path
from typing import BinaryIO

__all__ = [
    "NOT_A_REGULAR_FILE",
    "NotARegularFile",
    "open_regular",
    "read_regular_bytes",
    "read_regular_text",
]

#: What the ``OSError`` :func:`read_regular_text` raises for a path that is
#: neither a regular file nor a directory says.
NOT_A_REGULAR_FILE = "not a regular file"


class NotARegularFile(OSError):
    """The path is neither a regular file nor a directory (a FIFO, a socket,
    a device, or a link not followed): ``EINVAL``, the path its
    ``filename``.

    Its text is :data:`NOT_A_REGULAR_FILE` alone, not ``OSError``'s
    ``[Errno 22] ...: 'path'``: each reader's message names the path
    already (``{path}: ... cannot be read (not a regular file)``)."""

    def __init__(self, path: Path | str) -> None:
        super().__init__(errno.EINVAL, NOT_A_REGULAR_FILE, os.fspath(path))

    def __str__(self) -> str:
        return NOT_A_REGULAR_FILE

    def __reduce__(self) -> tuple[type[NotARegularFile], tuple[str]]:
        # OSError rebuilds itself from (errno, strerror, filename), which
        # this __init__ does not take: pickle and copy it by its path.
        return (type(self), (str(self.filename),))


def open_regular(path: Path, *, follow_symlinks: bool = True) -> BinaryIO:
    """The file at *path* opened to read bytes, only when it is a regular
    file, as ``path.open("rb")`` opens it otherwise.

    A symbolic link to a regular file is followed, as ``open()`` follows it,
    unless *follow_symlinks* is false: then a link at *path* (its last
    component) is not a regular file, and is never opened.

    The file is opened from its descriptor, so its ``.name`` is that
    descriptor's number, not *path*: a caller's message names *path* itself.

    Raises:
        FileNotFoundError: Nothing is at *path* (or a link there dangles).
        IsADirectoryError: *path* is a directory, as ``open()`` raises.
        NotARegularFile: *path* is anything else that is no regular file -- a
            FIFO, a socket, a device, or a link when *follow_symlinks* is
            false (an ``OSError``).
        OSError: *path* cannot be opened.
        ValueError: *path* holds a NUL.
    """
    mode = os.stat(path, follow_symlinks=follow_symlinks).st_mode
    if stat.S_ISDIR(mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
    if not stat.S_ISREG(mode):
        raise NotARegularFile(path)
    # Opened without waiting for a writer (nor following a link, unless
    # asked), should the file have been replaced since stat(); the check is
    # of the file opened.
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | (0 if follow_symlinks else getattr(os, "O_NOFOLLOW", 0))
    )
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NotARegularFile(path)
        # O_NONBLOCK changes nothing for a regular file; cleared anyway.
        os.set_blocking(fd, True)
        return open(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def read_regular_bytes(path: Path, *, follow_symlinks: bool = True) -> bytes:
    """The bytes of the file at *path*, read only when it is a regular file,
    as ``path.read_bytes()`` reads them otherwise (:func:`open_regular`, which
    says what it raises)."""
    with open_regular(path, follow_symlinks=follow_symlinks) as file:
        return file.read()


def read_regular_text(path: Path, *, follow_symlinks: bool = True) -> str:
    """The text (UTF-8) of the file at *path*, read only when it is a regular
    file, as ``path.read_text(encoding="utf-8")`` reads it otherwise.

    A symbolic link to a regular file is followed, as ``read_text()``
    follows it, unless *follow_symlinks* is false: then a link at *path*
    (its last component) is not a regular file, and is never opened.

    Raises:
        FileNotFoundError: Nothing is at *path* (or a link there dangles).
        IsADirectoryError: *path* is a directory, as ``read_text()`` raises.
        NotARegularFile: *path* is anything else that is no regular file -- a
            FIFO, a socket, a device, or a link when *follow_symlinks* is
            false (an ``OSError``).
        OSError: *path* cannot be read.
        ValueError: The text is not UTF-8 (``UnicodeDecodeError``), or *path*
            holds a NUL.
    """
    with open_regular(path, follow_symlinks=follow_symlinks) as file:
        with io.TextIOWrapper(file, encoding="utf-8") as text:
            return text.read()
