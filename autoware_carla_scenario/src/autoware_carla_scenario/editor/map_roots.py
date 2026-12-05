"""The directories the scenario editor may read a map from, and the checks
each map file it reads goes through: inside one of them (the sandbox), a
file, and its modification time and size.

Split out of :mod:`~autoware_carla_scenario.editor.map_preview`, which
re-exports every name here: that module imports the authoring models
(pydantic), which the static check does not compile, and these never touch a
document.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from ..maps import map_root

# The map preview's logger: the messages these log were its own.
logger = logging.getLogger("autoware_carla_scenario.editor.map_preview")


#: Environment variable listing the directories a map may be read from,
#: separated by :data:`os.pathsep`.  Defaults to the working directory the
#: editor was started in, which is what document paths are written relative to.
MAP_ROOTS_ENV = "SCENARIO_EDITOR_MAP_ROOTS"


def map_roots() -> tuple[Path, ...]:
    """Return the directories a Lanelet2 map may be loaded from.

    The map cache is always one of them.  A map named by ``map.source`` is
    resolved to a file inside it, and the sandbox below is what decides whether
    that file may be served -- so leaving the cache out would make every remote
    map unservable, while the check still bounds a *typed* path to where the
    editor was started.
    """
    configured = os.environ.get(MAP_ROOTS_ENV, "")
    roots = [
        Path(part).expanduser().resolve()
        for part in configured.split(os.pathsep)
        if part.strip()
    ]
    # The working directory when none is set (a list, not a tuple display in
    # an ``or``, so the check reads one type).
    found = roots if roots else [Path.cwd().resolve()]
    found.append(map_root())
    return tuple(found)


def _is_file(path: Path) -> bool:
    """``path.is_file()``, ``False`` for a path no file can have.

    On Python 3.10-3.13 ``is_file()`` raises ``OSError`` for a path too long
    for the OS, and every version raises ``ValueError`` for a NUL byte; a
    hand-written draft can hold either, and its page must still render
    (#2759).
    """
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _exists(path: Path) -> bool:
    """``path.exists()``, ``False`` for a path too long for the OS (#2759)."""
    try:
        return path.exists()
    except (OSError, ValueError):
        return False


def _inside_map_roots(path: Path) -> Optional[Path]:
    """Return *path* resolved when it lies inside one of :func:`map_roots`,
    else ``None`` (logged).

    The containment check every map file the editor reads goes through: the
    drawn map (:func:`~.map_preview.lanelet2_source`) and every parse (:func:`~.map_preview._load`, and
    the OpenDRIVE an area reads its road surface from), so a map refused for
    drawing is not parsed for a preview either (#2412).  A relative path is
    the working directory's, as the document's paths are written.
    """
    try:
        path = path.expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        resolved = path.resolve()
    except (OSError, ValueError, RuntimeError):
        # ValueError: a NUL byte in a typed path, which is no map either
        # (fetch_opendrive answered it with a 500, #2414).  RuntimeError: a
        # ``~user`` naming no user, which expanduser() cannot expand (#2759).
        return None

    # ``resolve()`` first, so `..` cannot walk out of a root it started in.
    roots = map_roots()
    if not any(resolved == root or root in resolved.parents for root in roots):
        logger.warning(
            "Refusing map outside %s: %s",
            os.pathsep.join(str(r) for r in roots),
            resolved,
        )
        return None
    return resolved


def _outside_map_roots_reason(path: Path) -> str:
    """Say that the map file *path* is outside the editor's map roots."""
    return (
        f"The map file {path} is outside the editor's map roots: add its "
        f"directory to {MAP_ROOTS_ENV} (the working directory unless set) to "
        "preview it."
    )


def _file_stamp(path: Path) -> tuple[int, int]:
    """*path*'s modification time (ns) and size, ``(0, -1)`` when missing.

    The viewer's ``ui.case_paths._stat``, which the editor may not import
    (``test_editor_viewer_isolation.py``).
    """
    try:
        info = path.stat()
    except (OSError, ValueError):
        # ValueError: a NUL byte, in a hand-written draft (#2759).
        return (0, -1)
    return (info.st_mtime_ns, info.st_size)
