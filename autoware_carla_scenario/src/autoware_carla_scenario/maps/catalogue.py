"""What maps a repository offers.

An HD map repository is a directory tree, and the person choosing a map knows
the repository rather than the path inside it.  A map is any directory holding a
Lanelet2 ``.osm`` -- the same rule
:mod:`~autoware_carla_scenario.maps.resolver` resolves one by.

Listing costs a clone of the repository's commit and tree objects and nothing
else, and that clone is the entry the map is later resolved out of.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .cache import CachedRepo, GitMapCache
from .resolver import (
    PREFERRED_LANELET2_NAME,
    PROJECTOR_INFO_FILENAME,
    _is_map_file,
    _map_name,
)
from .source import MapSource, MapSourceError

logger = logging.getLogger(__name__)

__all__ = ["KNOWN_REPOSITORIES", "MapEntry", "MapRepository", "list_maps"]


@dataclass(frozen=True)
class MapRepository:
    """A map repository worth offering by name.

    Attributes:
        label: How it reads in a list.
        uri: The source URI for the repository, with no map path.
        description: One line on what is in it.
    """

    label: str
    uri: str
    description: str = ""


#: Repositories the editor offers before anyone has typed a URL.  A short list
#: on purpose: it is a starting point for browsing, not a registry, and any
#: repository can be pasted in beside it.
KNOWN_REPOSITORIES: tuple[MapRepository, ...] = (
    MapRepository(
        label="AutowareFoundation / carla-ue5-maps",
        uri=(
            "git+https://huggingface.co/datasets/AutowareFoundation/"
            "carla-ue5-maps@main"
        ),
        description=(
            "Autoware maps for the CARLA 0.10 towns, one directory per world. "
            "The same dataset Autoware's own setup downloads."
        ),
    ),
)


@dataclass(frozen=True)
class MapEntry:
    """One map a repository offers.

    Attributes:
        source: A source naming this map, ready to store on a scenario.
        name: The directory's name, e.g. ``Town10HD_Opt``, or the
            repository's for a map at its root -- what the resolver calls it
            (:func:`~.resolver._map_name`).
        path: Where it sits in the repository.
        lanelet2_name: The ``.osm`` found there.
        has_xodr: Whether the repository ships OpenDRIVE for it.  Most do not:
            see :mod:`~autoware_carla_scenario.maps.opendrive`.
        has_projector_info: Whether ``map_projector_info.yaml`` sits beside it.
        problem: Why the resolver refuses this map, for the editor to show in
            place of a way to use it, or ``""`` when it resolves.  Set for a
            directory holding several ``.xodr`` and none named after the map
            (the resolver's rule, :func:`~.resolver._find_xodr`), which no
            source can pick one out of (#2792).
    """

    source: MapSource
    name: str
    path: str
    lanelet2_name: str
    has_xodr: bool = False
    has_projector_info: bool = False
    problem: str = ""

    @property
    def uri(self) -> str:
        """The source URI for this map, for a form field or an override."""
        return self.source.uri


def list_maps(
    source: str | MapSource,
    *,
    cache: Optional[GitMapCache] = None,
    refresh: bool = False,
) -> list[MapEntry]:
    """Return every map in *source*'s repository, in path order.

    The source's own ``path`` narrows the search rather than selecting a single
    map, so browsing ``...#autoware_maps`` lists the maps under it.

    Args:
        source: A map source URI, or an already-parsed :class:`MapSource`.
        cache: The cache to read and fill.  Defaults to the shared one.
        refresh: Fetch the repository again even when it is already cached.

    Returns:
        One :class:`MapEntry` per directory holding a Lanelet2 map; one the
        resolver would refuse says why in :attr:`MapEntry.problem`.

    Raises:
        MapSourceError: If *source* is not a usable URI.
        MapCacheError: If the repository could not be cloned or updated.
    """
    parsed = source if isinstance(source, MapSource) else MapSource.parse(source)
    store = cache or GitMapCache()
    # Listed at the commit the ref names now, as `resolve_map` resolves it: a
    # branch listed under its own name would be cloned once and never moved,
    # and kept in a second entry beside the one resolving fills.  Offline,
    # `listing_tip` falls back to the commit last listed or resolved, or to
    # the ref itself.
    repository = parsed.with_path("")
    at_commit = store.listing_tip(repository)
    files = store.list_files(at_commit, refresh=refresh)
    if at_commit.pinned and not repository.pinned:
        # Noted apart from the commit a resolve notes, and only once that
        # commit is listed: a listing checks no map out, so it must not move
        # where a resolve or cached_map looks for one (#2792).
        try:
            store.remember_listed(repository, at_commit.ref)
        except OSError as exc:
            logger.warning(
                "Could not record which commit %s was listed at (%s).",
                repository.redacted_uri,
                str(exc),
            )

    # The directory, not the path: a source naming the `.osm` itself (a file
    # URL copied out of a repository browser) lists the maps beside it.
    prefix = f"{parsed.directory}/" if parsed.directory else ""
    by_directory: dict[str, list[str]] = {}
    for path in files:
        if not path.startswith(prefix):
            continue
        # The plain dirname of every file, which is *not*
        # `MapSource.directory` -- that one answers "which directory does this
        # source name": only a `.osm` path is taken for its parent, so for
        # `.../TownB.xodr` the answer is the whole path. Here every file is
        # being bucketed by where it sits.
        head, separator, name = path.rpartition("/")
        by_directory.setdefault(head if separator else "", []).append(name)

    # The entry listed, whose map directories a resolve may have checked out.
    listed = store.peek(at_commit)

    entries: list[MapEntry] = []
    for directory, names in sorted(by_directory.items()):
        osm = sorted(name for name in names if name.endswith(".osm"))
        if not osm:
            continue
        chosen = PREFERRED_LANELET2_NAME if PREFERRED_LANELET2_NAME in osm else osm[0]
        try:
            at_directory = parsed.with_path(directory)
        except MapSourceError as exc:
            # A directory no source can name (a control character in its
            # name) cannot be resolved: left out, not the whole listing
            # refused (#4049).
            logger.warning("Not listing %r: %s", directory, exc)
            continue
        # A directory holding several `.osm` and none named the way Autoware
        # names one is ambiguous to the resolver, which refuses to guess.  The
        # entry has already had to choose which file it advertises, so it says
        # so in the source too -- otherwise the library offers a map that
        # cannot be opened, and says why only once someone has picked it.
        ambiguous = len(osm) > 1 and chosen != PREFERRED_LANELET2_NAME
        map_name = _map_name(at_directory)
        # Several `.xodr` and none named after the map is ambiguous too, and
        # no source picks one out: the resolver refuses the map whatever it is
        # pointed at, so the entry says why rather than offer it (#2792).
        xodr = sorted(found for found in names if found.endswith(".xodr"))
        if listed is not None and _checked_out(listed, directory):
            xodr = _map_files(listed.worktree, directory, xodr)
        preferred_xodr = f"{map_name}.xodr"
        problem = ""
        if len(xodr) > 1 and preferred_xodr not in xodr:
            problem = (
                f"Holds several OpenDRIVE files ({', '.join(xodr)}) and none "
                f"is named {preferred_xodr}. Keep the map's own and name it "
                f"{preferred_xodr}."
            )
        entries.append(
            MapEntry(
                source=(
                    parsed.with_path(f"{directory}/{chosen}" if directory else chosen)
                    if ambiguous
                    else at_directory
                ),
                name=map_name,
                path=directory,
                lanelet2_name=chosen,
                has_xodr=bool(xodr),
                has_projector_info=PROJECTOR_INFO_FILENAME in names,
                problem=problem,
            )
        )
    return entries


def _checked_out(repo: CachedRepo, directory: str) -> bool:
    """Whether *directory* is on disk in *repo*: one of the directories it
    checked out, or under one (``""`` is the whole repository)."""
    return any(
        done == "" or directory == done or directory.startswith(done + "/")
        for done in repo.materialised
    )


def _map_files(worktree: Path, directory: str, names: list[str]) -> list[str]:
    """*names* in *directory* that the resolver takes for the map's files.

    The resolver counts only a file that is one (:func:`~.resolver._is_map_file`:
    not a link out of the directory, a dangling link or a directory), and the
    listing follows it where the directory is checked out.  One that is not --
    the listing itself checks no file out -- is judged by its names.
    """
    folder = worktree / directory if directory else worktree
    return [name for name in names if _is_map_file(folder, folder / name)]
