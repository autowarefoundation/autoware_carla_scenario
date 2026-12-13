"""Publishing a built entry into a cache keyed by directory name.

The CommonRoad maps' cache (:mod:`..commonroad.map`) and the SUMO networks'
(:mod:`..traffic.sumo.network`) build an entry in a scratch directory beside
it and rename that onto ``<root>/<key>``; the entry counts as cached when its
marker file (the scenario, the network) is in it.  An entry that lost its
marker but kept other files -- a partial cleanup, a pruner removing large
files -- made that rename fail with ENOTEMPTY on every build after it (#3252,
#3374); :func:`publish_entry` replaces it instead.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import tempfile
from pathlib import Path

__all__ = ["publish_entry"]


def publish_entry(tmp: Path, target: Path, marker: str) -> None:
    """Put the entry built in *tmp* at *target*, unless another process put a
    complete one (*marker* in it) there first.

    A plain rename, which is atomic; when it fails on an entry without its
    *marker*, the stale entry is replaced (:func:`_replace_stale_entry`).
    *tmp* is left for the caller to remove when it was not moved.
    """
    try:
        os.rename(tmp, target)  # atomic; another process may have won
    except OSError:
        if not (target / marker).is_file():
            _replace_stale_entry(tmp, target, marker)


def _replace_stale_entry(tmp: Path, target: Path, marker: str) -> None:
    """Put the entry in *tmp* at *target*, an entry without its *marker* that
    made the plain rename fail with ENOTEMPTY.

    Under a lock (``<root>/.<key>.lock``), as several processes may find the
    same stale entry: one moves it aside and puts its own there; the others
    then find the marker in place and keep that entry.  A complete entry is
    never moved aside: it is published only by a plain rename onto no entry
    (which may land while the stale one is moved aside: then it is kept), or
    under this lock.
    """
    with open(target.parent / f".{target.name}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file is closed
        if (target / marker).is_file():
            return
        stale = Path(
            tempfile.mkdtemp(prefix=f".{target.name}.stale.", dir=target.parent)
        )
        try:
            with contextlib.suppress(FileNotFoundError):
                os.rename(target, stale / target.name)
            try:
                os.rename(tmp, target)
            except OSError:
                # A build that never found the stale entry put its own there,
                # by a plain rename, while it was moved aside.
                if not (target / marker).is_file():
                    raise
        finally:
            shutil.rmtree(stale, ignore_errors=True)
