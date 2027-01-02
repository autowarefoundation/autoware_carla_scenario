"""A content pack's reference, where packs are installed, and why one is refused.

What of :mod:`~autoware_carla_scenario.maps.pack` needs neither
carla-pack-registry nor the CARLA client: the check of a ``map.pack`` reference and its
``map.pack_sha256`` (:func:`check_reference`), where packs are installed for
the server (:func:`packs_dir`), the map files a pack carries
(:class:`PackFiles`), the errors (:class:`MapPackError`,
:class:`PackAccessError`) and what an access refusal says to do
(:func:`access_refusal`), and the CARLA map a pack's Autoware map folder is
of (:func:`pack_map_name`).  :mod:`~autoware_carla_scenario.maps.pack`
re-exports every name, where they have always been imported from, and hands
carla-pack's errors to :func:`access_refusal`.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..carla_install_paths import home_dir

__all__ = [
    "LANELET2_FORMATS",
    "PACKS_DIR_ENV",
    "STORAGE_REFUSALS",
    "MapPackError",
    "PackAccessError",
    "PackFiles",
    "access_refusal",
    "check_reference",
    "denies_access",
    "pack_map_name",
    "packs_dir",
]

PACKS_DIR_ENV = "AUTOWARE_CARLA_SCENARIO_PACKS_DIR"
"""Overrides where packs are installed for the server (:func:`packs_dir`)."""

_NAME = r"[A-Za-z0-9_.-]+"
#: What a reference to a pack repository on the Hugging Face Hub starts with
#: (``hf:OWNER/NAME``); without it, the repository is on GitHub.
_HUGGING_FACE = "hf:"
# An f-string: the literal text holds no backslash.
_REFERENCE = re.compile(
    f"(?:{_HUGGING_FACE})?{_NAME}/{_NAME}(?:/{_NAME}(?:@[A-Za-z0-9_.+-]+)?)?"
)
_SHA256 = re.compile(r"[0-9a-f]{64}")

#: The formats a pack's Lanelet2 map is read from, in order of preference: the
#: Autoware map folder (Lanelet2, projector info, point cloud) over a bare
#: Lanelet2 file.
LANELET2_FORMATS = ("autoware", "lanelet2")


class MapPackError(RuntimeError):
    """A pack could not be found, fetched, read or mounted."""

    # A constructor of its own that hands on what it is given, so Python
    # builds it as RuntimeError's would: the same args,
    # message and repr for any arguments, and the same TypeError for a
    # keyword.
    def __init__(self, *args: str, **kwargs: str) -> None:
        super().__init__(*args, **kwargs)


class PackAccessError(MapPackError):
    """GitHub, Hugging Face or the pack's storage refused access to a pack: no
    token, a token GitHub rejects (expired, revoked), a user without Read
    access to the pack repository, a Hugging Face repository that is not
    public, or storage credentials that expired.

    The message says which, where the token was taken from, and how to fix
    it; :attr:`code` is carla-pack's error code (``unauthenticated``,
    ``no_access``, ``credentials_unavailable``, ``storage_error``, and for a
    pack repository on Google Drive, read through rclone with the user's own
    Google account: ``rclone_unavailable``, ``storage_unauthenticated``,
    ``storage_no_access``).  A pack repository on Hugging Face that cannot be
    read is ``storage_no_access`` too, or ``not_found`` from a search.
    """

    code: str

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


#: carla-pack's codes for a refusal by a pack repository's Google Drive
#: storage (read through rclone with the user's own Google account): no
#: rclone, no valid Google credentials, a drive not shared with the account.
STORAGE_REFUSALS = (
    "rclone_unavailable",
    "storage_unauthenticated",
    "storage_no_access",
)

#: Where carla-pack looks for a GitHub token, in order.
_TOKEN_SOURCES = (
    "CARLA_PACK_TOKEN, GH_TOKEN, GITHUB_TOKEN, the token `carla-pack login` "
    "saved, then `gh auth token` (the GitHub CLI)"
)

#: How to replace a token GitHub rejects, by where carla-pack took it from
#: (carla_pack_registry.Client.token_source).
_REFRESH = {
    "gh auth token": "run `gh auth login` again (or `gh auth refresh`)",
    "carla-pack login": "run `carla-pack login` again",
    "CARLA_PACK_TOKEN": "set CARLA_PACK_TOKEN to a valid token",
    "GH_TOKEN": "set GH_TOKEN to a valid token (or unset it to use `gh auth login`)",
    "GITHUB_TOKEN": (
        "set GITHUB_TOKEN to a valid token (or unset it to use `gh auth login`); "
        "a GitHub Actions workflow's own GITHUB_TOKEN cannot read another "
        "repository: pass a token that can in CARLA_PACK_TOKEN"
    ),
}


def packs_dir(configured: Optional[str] = None) -> Path:
    """Where packs are installed for the CARLA server to mount.

    *configured* (``server.packs_dir``) first, then the
    ``AUTOWARE_CARLA_SCENARIO_PACKS_DIR`` environment variable, else
    ``<home>/packs`` (``~/.autoware_carla_scenario/packs``,
    :func:`~autoware_carla_scenario.carla_install_paths.home_dir`).  The server
    reads the pack at the path it is installed at, so a server on another
    machine needs a directory both see at the same path; a relative one is
    taken from this process's working directory and made absolute here, as
    the server, with a working directory of its own, could not read it
    (#2198).  Symlinks are kept, not resolved (``Path.absolute()``, not
    ``resolve()``): the server, or a container it runs in, may see the path
    as written -- a bind mount of ``~/.autoware_carla_scenario`` -- but not
    the directory a symlink on this machine points at.

    Raises:
        ValueError: *configured* is blank: ``server.packs_dir`` is a path, or
            null for the default (#2143, #2198).
    """
    if configured is not None:
        if not configured.strip():
            raise ValueError(f"server.packs_dir must be a path, got {configured!r}")
        return Path(configured.strip()).expanduser().absolute()
    from_env = os.environ.get(PACKS_DIR_ENV, "").strip()
    if from_env:
        return Path(from_env).expanduser().absolute()
    return (home_dir() / "packs").absolute()


def check_reference(reference: str, sha256: Optional[str]) -> None:
    """Refuse a ``map.pack`` reference or a ``map.pack_sha256`` that is not one.

    *reference* is ``OWNER/REPO/PACK[@VERSION]`` or ``OWNER/REPO``, with
    ``hf:`` before it for a pack repository on Hugging Face, none of its names
    ``.`` or ``..``; *sha256*, when given, a SHA-256 in lowercase hex.

    Raises:
        ValueError: naming the setting refused.
    """
    # GitHub allows neither "." nor ".." as an owner, repository or
    # pack name, and a path built of one leaves the packs directory
    # (#2233).
    parts = reference.removeprefix(_HUGGING_FACE).replace("@", "/").split("/")
    if not _REFERENCE.fullmatch(reference) or any(
        part in (".", "..") for part in parts
    ):
        raise ValueError(
            "map.pack must be OWNER/REPO/PACK[@VERSION] or OWNER/REPO, with "
            f"{_HUGGING_FACE} before it for a pack repository on Hugging Face, "
            f"got {reference!r}"
        )
    if sha256 is not None and not _SHA256.fullmatch(sha256):
        raise ValueError(
            "map.pack_sha256 must be a SHA-256 in lowercase hex (64 "
            f"characters), got {sha256!r}"
        )


def _short(name: str) -> str:
    return name.rsplit("/", 1)[-1]


#: The file at a content pack's root that says it is one and lists its maps.
PACK_MANIFEST = "carla-pack.json"


def pack_map_name(directory: str | os.PathLike[str]) -> Optional[str]:
    """The CARLA map (world) a map folder inside a content pack is of, by the
    pack's ``carla-pack.json``; ``None`` when *directory* is in no pack or
    the pack does not say.

    The manifest is looked for in *directory* and each folder above it.  A
    pack's Autoware map is ``Content/HDMaps/<map>/autoware``: the map of its
    ``maps`` whose name is that ``<map>``.  A folder elsewhere in the pack
    is of the pack's only map; a ``<map>`` the pack does not list is of none.
    """
    start = Path(directory).absolute()
    for pack in (start, *start.parents):
        manifest = pack / PACK_MANIFEST
        if manifest.is_file():
            break
    else:
        return None
    try:
        read = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    maps = read.get("maps") if isinstance(read, dict) else None
    if not isinstance(maps, list):
        maps = []
    names = [
        _short(n)
        for m in maps
        if isinstance(m, dict)
        for n in [m.get("name") or m.get("package")]
        if isinstance(n, str)
    ]
    names = [n for n in names if n]
    parts = start.relative_to(pack).parts
    for index in range(len(parts) - 2):
        if parts[index : index + 2] == ("Content", "HDMaps"):
            folder = parts[index + 2]
            return folder if folder in names else None
    return names[0] if len(names) == 1 else None


def _repository(reference: str) -> str:
    return "/".join(reference.split("/")[:2])


def _on_hugging_face(repository: str) -> bool:
    return repository.startswith(_HUGGING_FACE)


def denies_access(code: str, message: str) -> bool:
    """Whether carla-pack's error *code* and *message* say the pack
    repository may not be read (or does not exist)."""
    # GitHub answers a private repository the token may not read with 404,
    # which carla-pack reports as no_access; not_found is a pack, version or
    # map missing from a manifest it read -- or, from a search, one missing
    # from the repositories it could read, which it names as not readable.
    return code == "no_access" or (code == "not_found" and "not readable" in message)


def access_refusal(
    action: str,
    code: str,
    message: str,
    repository: str,
    source: Optional[str],
    login: Optional[str],
) -> Optional[PackAccessError]:
    """A :class:`PackAccessError` saying what to do when carla-pack's error
    *code* and *message* say access was refused, or ``None`` for any other
    error, which :mod:`~autoware_carla_scenario.maps.pack` reports as a
    :class:`MapPackError` of *action* and *message*.

    *source* is where carla-pack took its GitHub token from (``None`` for
    none), and *login* the GitHub user it belongs to, when GitHub said so
    (read only when :func:`denies_access`).
    """
    # carla-pack reads Hugging Face anonymously, so neither the GitHub token
    # nor anything the user could sign in with is what was refused.
    if _on_hugging_face(repository):
        if code in STORAGE_REFUSALS or denies_access(code, message):
            return PackAccessError(
                f"{action}: access denied. {repository} does not exist on "
                "Hugging Face, is private or gated, or has no carla-packs.toml. "
                "carla-pack reads Hugging Face without a token, so the "
                "repository must be a public dataset. "
                f"`carla-pack ls {repository}` shows what can be read. ({message})",
                code,
            )
        return None
    if code == "unauthenticated":
        if "rate limit" in message:
            fix = (
                "GitHub's limit on requests without a token was reached. Give "
                f"carla-pack a GitHub token (it looks in {_TOKEN_SOURCES}): run "
                "`gh auth login`, or set CARLA_PACK_TOKEN."
            )
        elif source is None:
            fix = (
                f"No GitHub token was found, and {repository} is not public. "
                f"carla-pack looks in {_TOKEN_SOURCES}: run `gh auth login`, "
                "or set CARLA_PACK_TOKEN to a token that can read "
                f"{repository}."
            )
        else:
            refresh = _REFRESH.get(source, "replace it with a valid token")
            fix = (
                f"GitHub rejected the token from {source}: it has expired or "
                f"been revoked. To fix it, {refresh}; `carla-pack whoami` "
                "checks it."
            )
        return PackAccessError(
            f"{action}: GitHub authentication failed. {fix} ({message})", code
        )
    if denies_access(code, message):
        who = (
            f"the GitHub user {login} (token from {source})"
            if login
            else f"the token from {source}"
            if source
            else "an anonymous request (no GitHub token found)"
        )
        fix = (
            f"{repository} does not exist, or {who} cannot read it (GitHub "
            "answers a private repository it may not read with 'not found'). "
            f"Ask the owner of {repository} for Read access"
            + (
                ", or use a token of a user who has it (CARLA_PACK_TOKEN)"
                if source
                else f"; carla-pack looks for a token in {_TOKEN_SOURCES}: "
                "run `gh auth login`"
            )
            + f". `carla-pack ls {repository}` shows what can be read."
        )
        return PackAccessError(f"{action}: access denied. {fix} ({message})", code)
    if code == "credentials_unavailable":
        return PackAccessError(
            f"{action}: the storage credentials of {repository} could not be "
            "read. Your GitHub access is fine; the pack repository's credential "
            f"workflow has to run (ask the owner of {repository}). ({message})",
            code,
        )
    # The pack's storage refused the user after GitHub let them in: a pack
    # repository on Google Drive, read through rclone with their own Google
    # account. carla-pack's message names the cause and the fix.
    if code in STORAGE_REFUSALS:
        return PackAccessError(
            f"{action}: the pack's storage refused access. Your GitHub access "
            f"to {repository} is fine. {message}",
            code,
        )
    if code == "storage_error" and "refused" in message:
        return PackAccessError(
            f"{action}: the pack's storage refused the download: its "
            f"credentials were rotated or revoked. Retry, or ask the owner of "
            f"{repository}. ({message})",
            code,
        )
    return None


@dataclass(frozen=True)
class PackFiles:
    """The map files a pack carries, unpacked in carla-pack's cache.

    Attributes:
        map_name: The CARLA map the files are of (its short name).
        directory: The Lanelet2 map: the Autoware map folder, or the ``.osm``
            itself -- what ``map.directory`` takes.  ``None`` when the pack has
            none for the map.
        xodr_path: The OpenDRIVE CARLA cooks the map from, or ``None``.
        reference: The pack, ``[hf:]OWNER/REPO/PACK@VERSION``.
        sha256: The pack's artifact, to deploy exactly the pack these came from.
    """

    map_name: str
    directory: Optional[Path]
    xodr_path: Optional[Path]
    reference: str
    sha256: str
