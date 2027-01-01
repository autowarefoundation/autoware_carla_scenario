"""Whether a file is still the one read before, without reading it again."""

from __future__ import annotations

from pathlib import Path

__all__ = ["FileIdentity", "file_identity"]

#: ``(real path, device, inode, size, modification time)``.
FileIdentity = tuple[str, int, int, int, int]


def file_identity(path: Path) -> FileIdentity:
    """What *path* is now: an edited or replaced file has another.

    Raises:
        OSError: If there is no such file.
    """
    stat = path.stat()
    return (
        str(path.resolve()),
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
    )
