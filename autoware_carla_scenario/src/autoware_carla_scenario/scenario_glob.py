"""Expand a scenario pattern to the config names it matches.

The one resolver behind the ``scenario`` CLI's glob
(``examples.run._resolve_scenario_glob``) and the viewer's launcher
(``ui.app._resolve_scenario_names``), so a pattern runs the same scenarios
from either.  The pattern is matched as :meth:`pathlib.Path.glob` reads it,
``scenario/{pattern}.yaml`` under each config directory, against the files
:func:`config_files` finds there: ``*`` stays within
one path component, and a ``**`` component crosses them (zero or more
directories).  A trailing ``**`` means everything below it: it is read as
``**/*``, so ``lane_change/**`` and ``**`` match every config below
``lane_change/`` and ``scenario/``.  A ``**`` inside a component
(``lane_change/**left``) is refused with a :class:`ValueError` naming the
pattern, the same on every Python (3.10-3.12 would raise their own error,
3.13+ would read it as ``*``).  So is a pattern that could reach outside
``scenario/``: one that starts with ``/`` (which :meth:`pathlib.Path.glob`
would refuse with :class:`NotImplementedError`) or has a ``..``
component.  A name without glob characters
(:func:`is_scenario_glob`) matches its one file.  The names are
Hydra config paths relative to ``scenario/`` without the ``.yaml`` suffix
(``"lane_change/left"``), each once, in plain string order.  The viewer's
scenario list (``ui.scanner.list_scenario_configs``) is every name under
the config directories (:func:`scenario_names`), ordered by path component.

Both take only what Hydra can compose (:func:`_config_name`): a file, as
the config registry's own scan does (``registry._config_paths``), so not a
dangling symlink, and nothing hidden -- no path component below
``scenario/`` that starts with ``.``.  An editor's lock link
(``.#default.yaml``), a macOS ``._default.yaml`` or a ``.git/`` directory
is no scenario, and composing it would fail the whole batch (#2481).

A symlinked directory below ``scenario/`` is walked like any other, by
``**`` and by the viewer's list as by a ``*`` component, so a scenario set
shared into a config directory by a link is found whichever way it is named;
a link back to a directory above it is not walked again (#2952).

Free of heavy imports (only :mod:`os`, :mod:`fnmatch` and :mod:`pathlib`),
so the viewer can resolve a
pattern without importing CARLA through ``examples.run``.
"""

from __future__ import annotations

import os
from fnmatch import fnmatchcase
from pathlib import Path

__all__ = [
    "config_files",
    "is_scenario_glob",
    "resolve_scenario_glob",
    "scenario_dirs",
    "scenario_names",
]


def is_scenario_glob(value: str) -> bool:
    """Whether *value* is a pattern (has ``*``, ``?`` or ``[``) rather than
    one scenario's name: the one test the CLI and the viewer both apply."""
    return any(ch in value for ch in ("*", "?", "["))


def scenario_dirs(conf_dirs: list[Path]) -> list[Path]:
    """The ``scenario/`` directory of each config directory that has one,
    in the order given."""
    return [
        conf_dir / "scenario"
        for conf_dir in conf_dirs
        if (conf_dir / "scenario").is_dir()
    ]


def _glob_pattern(pattern: str) -> str:
    """*pattern* as :meth:`pathlib.Path.glob` reads it alike on every Python.

    A trailing ``**`` component becomes ``**/*`` (everything below).  A
    pattern that starts or ends with ``/`` or has a ``..`` component, or a
    ``**`` that is not a whole component, raises :class:`ValueError`: a
    trailing ``/`` (``lane_change/**/``) would leave a last component no
    config file name matches.
    """
    if pattern.startswith("/"):
        raise ValueError(
            f"invalid scenario pattern {pattern!r}: it must be relative to "
            "'scenario/' (e.g. 'lane_change/*'), not start with '/'"
        )
    if pattern.endswith("/"):
        raise ValueError(
            f"invalid scenario pattern {pattern!r}: it names config files, not "
            f"a directory; drop the trailing '/' (e.g. {pattern.rstrip('/')!r})"
        )
    parts = pattern.split("/")
    for part in parts:
        if part == "..":
            raise ValueError(
                f"invalid scenario pattern {pattern!r}: '..' cannot be a path "
                "component (patterns stay within 'scenario/')"
            )
        if part != "**" and "**" in part:
            raise ValueError(
                f"invalid scenario pattern {pattern!r}: '**' can only be an "
                "entire path component (e.g. 'lane_change/**' or "
                "'lane_change/**/left')"
            )
    if parts[-1] == "**":
        parts.append("*")
    return "/".join(parts)


def config_files(directory: Path) -> list[Path]:
    """Every ``*.yaml`` file below *directory*, at any depth, as paths under
    it, in walk order.

    Symlinked directories are walked like any other (:meth:`pathlib.Path.rglob`
    and a ``**`` component skip them on every Python); one whose real path is
    that of a directory above it -- a link loop -- is not walked again (#2952).
    Only files: not a directory named ``*.yaml``, not a dangling symlink.
    """
    found: list[Path] = []
    real_of: dict[str, str] = {}
    top = str(directory)
    for dirpath, dirnames, filenames in os.walk(top, followlinks=True):
        real = os.path.realpath(dirpath)
        real_of[dirpath] = real
        parent = os.path.dirname(dirpath)
        looped = False
        while dirpath != top and parent in real_of:
            if real_of[parent] == real:
                looped = True
                break
            if parent == top:
                break
            parent = os.path.dirname(parent)
        if looped:
            dirnames.clear()
            continue
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            if filename.endswith(".yaml") and os.path.isfile(path):
                found.append(Path(path))
    return found


def _matches(parts: list[str], pattern: list[str]) -> bool:
    """Whether the path components *parts* match the glob components
    *pattern* as :meth:`pathlib.Path.glob` matches them: each component with
    :func:`fnmatch.fnmatchcase`, and a ``**`` component zero or more whole
    components."""
    if not pattern:
        return not parts
    if pattern[0] == "**":
        for skip in range(len(parts) + 1):
            if _matches(parts[skip:], pattern[1:]):
                return True
        return False
    return (
        len(parts) > 0
        and fnmatchcase(parts[0], pattern[0])
        and _matches(parts[1:], pattern[1:])
    )


def _config_name(match: Path, scenario_dir: Path) -> str | None:
    """The config name of *match* under *scenario_dir*, or ``None`` for what
    is no scenario config: not a file (a directory named ``*.yaml``, a
    dangling symlink) or hidden (a component of its path below
    *scenario_dir* starts with ``.``)."""
    relative = match.relative_to(scenario_dir)
    if any(part.startswith(".") for part in relative.parts):
        return None
    if not match.is_file():
        return None
    # Hydra config names always use forward slashes, so normalise away any
    # OS-specific separator.
    return relative.with_suffix("").as_posix()


def resolve_scenario_glob(pattern: str, conf_dirs: list[Path]) -> list[str]:
    """The config names ``scenario/{pattern}.yaml`` matches under *conf_dirs*.

    Each name once, sorted as strings; empty when nothing matches.  A
    trailing ``**`` component matches everything below it (``**/*``).
    Only files, and nothing hidden (:func:`_config_name`), even where the
    pattern names it (``.*``).

    Raises:
        ValueError: *pattern* has a ``**`` that is not a whole path
            component (``lane_change/**left``), starts with ``/``
            (``/lane_change/*``), ends with ``/`` (``lane_change/**/``) or
            has a ``..`` component (``../*``).
    """
    glob = f"{_glob_pattern(pattern)}.yaml".split("/")
    # As pathlib reads it: an empty or a "." component is none, and a run
    # of "**" is one (each would try every split of the path again).
    components: list[str] = []
    for part in glob:
        if part in ("", ".") or (part == "**" and components[-1:] == ["**"]):
            continue
        components.append(part)
    names: set[str] = set()
    for scenario_dir in scenario_dirs(conf_dirs):
        for match in config_files(scenario_dir):
            parts = list(match.relative_to(scenario_dir).parts)
            if not _matches(parts, components):
                continue
            name = _config_name(match, scenario_dir)
            if name is not None:
                names.add(name)
    return sorted(names)


def scenario_names(conf_dirs: list[Path]) -> list[str]:
    """Every config name under ``scenario/`` of *conf_dirs*.

    The relative path of each YAML file without the ``.yaml`` suffix (e.g.
    ``"intersection_passing/left_turn"``), each name once, ordered by path
    component.  Only files, and nothing hidden (:func:`_config_name`).
    """
    names: set[str] = set()
    for conf_dir in conf_dirs:
        scenario_dir = conf_dir / "scenario"
        if not scenario_dir.is_dir():
            continue
        for p in config_files(scenario_dir):
            name = _config_name(p, scenario_dir)
            if name is not None:
                names.add(name)
    # Ordered by path component, as the directory walk always listed them.
    return sorted(names, key=lambda name: name.split("/"))
