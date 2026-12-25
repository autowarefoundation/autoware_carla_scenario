"""CARLA maps from content packs shared through carla-pack-registry.

A CARLA map that the server does not ship -- a town cooked as a content pack
-- can be named by the pack that carries it (``map.pack``)::

    map.name=NishishinjukuMap
    map.pack=tier4/carla-packs/NishishinjukuPack@1.2.0
    # or: search a pack repository for the pack providing map.name
    map.pack=tier4/carla-packs
    # or: a public pack repository on Hugging Face, either way
    map.pack=hf:AutowareFoundation/carla-ue5-maps/KashiwanohaPack@1.0.0

Two things then follow, both through `carla-pack-registry
<https://github.com/autowarefoundation/carla_content_pack_registry>`_ (the
``pack`` extra), whose GitHub token is the access check (a repository on
Hugging Face is public, and read without one):

* **Loading the map's files** (:meth:`MapPack.files`, before CARLA starts):
  the pack is downloaded into carla-pack's cache, verified, and its map data
  read by format -- the Autoware map folder (``autoware``) or a bare Lanelet2
  map (``lanelet2``) becomes the scenario's Lanelet2 map, read the way
  ``map.directory`` reads one, and the OpenDRIVE CARLA cooks the map from
  (``opendrive``) the road network the run reads.
* **Running on it** (:meth:`MapPack.deploy`, once the server is up): the pack
  is installed into :func:`packs_dir` and mounted on the server, so
  ``load_world(map.name)`` finds it.  The same version already mounted is
  left as it is, another version of it or another pack providing the map is
  refused, and nothing is downloaded twice: the install is made from the same
  cached, verified tarball.

Nothing here is imported unless a config names a pack, and carla-pack-registry
and the CARLA client are only imported when they are used.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# What needs neither carla-pack-registry nor the CARLA client, from its own
# module; every name of it is re-exported here, where it has always been
# imported from.
from .pack_reference import _NAME as _NAME
from .pack_reference import _REFERENCE as _REFERENCE
from .pack_reference import _REFRESH as _REFRESH
from .pack_reference import _SHA256 as _SHA256
from .pack_reference import _TOKEN_SOURCES as _TOKEN_SOURCES
from .pack_reference import STORAGE_REFUSALS as STORAGE_REFUSALS
from .pack_reference import (
    LANELET2_FORMATS,
    PACKS_DIR_ENV,
    MapPackError,
    PackAccessError,
    PackFiles,
    _on_hugging_face,
    _repository,
    _short,
    access_refusal,
    check_reference,
    denies_access,
    packs_dir,
)

logger = logging.getLogger(__name__)

__all__ = [
    "PACKS_DIR_ENV",
    "MapPack",
    "MapPackError",
    "PackAccessError",
    "PackFiles",
    "packs_dir",
]

_INSTALL_HINT = (
    "Install carla-pack-registry to use map.pack: "
    "`pip install 'autoware-carla-scenario[pack]'` "
    "(or `uv add carla-pack-registry`)."
)


def _registry() -> Any:
    """The carla_pack_registry module, or a :class:`MapPackError` saying how
    to install it."""
    try:
        import carla_pack_registry  # noqa: PLC0415 -- optional (the `pack` extra)
    except ImportError as exc:
        raise MapPackError(_INSTALL_HINT) from exc
    return carla_pack_registry


def _token_source(client: Any) -> Optional[str]:
    """Where *client* took its GitHub token from, or ``None`` for none."""
    source = getattr(client, "token_source", None)
    return source if isinstance(source, str) and source else None


def _login(client: Any) -> Optional[str]:
    """The GitHub user *client*'s token belongs to, when GitHub says so."""
    try:
        user = client.whoami()
    except Exception:  # noqa: BLE001 -- only to name the user in a message
        return None
    login = user.get("login") if isinstance(user, dict) else None
    return str(login) if login else None


def _failure(
    action: str, exc: BaseException, client: Any, reference: str
) -> MapPackError:
    """A :class:`MapPackError` for carla-pack's *exc* -- a
    :class:`PackAccessError` saying what to do when access was refused
    (:func:`~autoware_carla_scenario.maps.pack_reference.access_refusal`)."""
    code = str(exc.args[1]) if len(exc.args) > 1 else ""
    message = str(exc.args[0]) if exc.args else str(exc)
    repository = _repository(reference)
    source = _token_source(client)
    login = (
        _login(client)
        if source is not None
        and denies_access(code, message)
        and not _on_hugging_face(repository)
        else None
    )
    refusal = access_refusal(action, code, message, repository, source, login)
    if refusal is not None:
        return refusal
    return MapPackError(f"{action}: {message}")


def _new_client(registry: Any, action: str, reference: str) -> Any:
    """A new carla-pack ``Client``, or the :class:`MapPackError` for the
    :class:`CarlaPackError` building one raises -- carla-pack reads its own
    configuration then (``CARLA_PACK_REPOS``, say), which may be malformed."""
    try:
        return registry.Client()
    except registry.CarlaPackError as exc:
        raise _failure(action, exc, None, reference) from exc


@dataclass(frozen=True)
class MapPack:
    """A CARLA map's content pack (``map.pack``).

    Attributes:
        reference: ``OWNER/REPO/PACK[@VERSION]`` -- one pack, its newest
            version without one -- or ``OWNER/REPO``, a pack repository
            searched for the pack providing the map.  Either starts with
            ``hf:`` for a pack repository on Hugging Face.
        sha256: Pins the pack to one artifact (``map.pack_sha256``), as a lock
            file would.
        packs_dir: Where the pack is installed for the server; ``None`` is
            :func:`packs_dir`'s default.
        resolved: For a pack repository, the pack the search resolved
            (``OWNER/REPO/PACK@VERSION``, :attr:`~...maps.config.MapPaths.pack`),
            whose map files the run reads: :meth:`deploy` refuses a server
            that has the map from another pack, or another version of it.
    """

    reference: str
    sha256: Optional[str] = None
    packs_dir: Optional[Path] = None
    resolved: Optional[str] = None

    def __post_init__(self) -> None:
        check_reference(self.reference, self.sha256)
        if self.resolved is not None:
            check_reference(self.resolved, None)

    @property
    def is_repository(self) -> bool:
        """Whether :attr:`reference` names a pack repository to search
        rather than one pack."""
        return self.reference.count("/") == 1

    def release(self, map_name: str, client: Any = None) -> dict[str, Any]:
        """The release :attr:`reference` names, for *map_name*.

        Raises:
            MapPackError: carla-pack is not installed, the repository cannot
                be read, or nothing in it provides the map.
            PackAccessError: (a MapPackError) GitHub or the pack's storage
                refused access: no token, an expired or revoked one, no Read
                access to the pack repository, expired storage credentials.
        """
        registry = _registry()
        action = f"Could not find the pack {self.reference}"
        if client is None:
            client = _new_client(registry, action, self.reference)
        try:
            if self.is_repository:
                if not map_name:
                    raise MapPackError(
                        f"map.pack={self.reference} names a pack repository, "
                        "which is searched by map.name: set map.name too"
                    )
                release: dict[str, Any] = client.find_map(
                    map_name, [self.reference], sha256=self.sha256
                )
            else:
                release = client.resolve(self.reference, sha256=self.sha256)
        except registry.CarlaPackError as exc:
            raise _failure(action, exc, client, self.reference) from exc
        return release

    def files(self, map_name: str = "", client: Any = None) -> PackFiles:
        """Fetch the pack and return the map files it carries for *map_name*.

        The pack is downloaded once into carla-pack's cache (named by its
        SHA-256, verified against the repository manifest and the pack's own
        ``carla-pack.json``) and unpacked there; :meth:`deploy` installs it
        from the same cached tarball.  With *map_name* empty the pack must
        carry a single map, which is the one read.

        Raises:
            MapPackError: The pack cannot be found or fetched, or does not
                carry *map_name*.
            PackAccessError: (a MapPackError) GitHub or the pack's storage
                refused access: no token, an expired or revoked one, no Read
                access to the pack repository, expired storage credentials.
        """
        registry = _registry()
        if client is None:
            client = _new_client(
                registry, f"Could not find the pack {self.reference}", self.reference
            )
        release = self.release(map_name, client)
        reference = str(release.get("ref") or self.reference)
        try:
            formats: dict[str, dict[str, Any]] = client.formats(release)
        except registry.CarlaPackError as exc:
            raise _failure(
                f"Could not fetch the pack {reference}", exc, client, reference
            ) from exc
        cooked = [str(m) for m in release.get("maps") or []]
        name = self._map_of(map_name, reference, cooked, formats)
        of_map = formats.get(name, {})

        def data(fmt: str) -> Path:
            try:
                return Path(client.map_data(release, name, fmt))
            except registry.CarlaPackError as exc:
                raise _failure(
                    f"Could not read {fmt} data of {name} from {reference}",
                    exc,
                    client,
                    reference,
                ) from exc

        directory: Optional[Path] = None
        for fmt in LANELET2_FORMATS:
            if fmt in of_map:
                directory = data(fmt)
                break
        if directory is None:
            logger.warning(
                "The pack %s carries no Lanelet2 map for %s (formats: %s); set "
                "map.directory, map.source or map.lanelet2_path for one",
                reference,
                name,
                ", ".join(sorted(of_map)) or "none",
            )
        xodr = data("opendrive") if "opendrive" in of_map else None
        return PackFiles(
            map_name=name,
            directory=directory,
            xodr_path=xodr,
            reference=reference,
            sha256=str(release.get("sha256") or self.sha256 or ""),
        )

    def _map_of(
        self,
        map_name: str,
        reference: str,
        cooked: list[str],
        formats: dict[str, dict[str, Any]],
    ) -> str:
        """The key of *map_name* among the pack's maps (by short name), or its
        only map when *map_name* is empty."""
        known = sorted({_short(m) for m in cooked} | set(formats))
        if map_name:
            wanted = _short(map_name)
            for candidate in known:
                if _short(candidate) == wanted:
                    return candidate
            raise MapPackError(
                f"The pack {reference} does not carry the map {wanted} "
                f"(maps: {', '.join(known) or 'none'})"
            )
        if len(cooked) == 1:
            return _short(cooked[0])
        raise MapPackError(
            f"The pack {reference} carries {len(cooked)} maps "
            f"({', '.join(known) or 'none'}): set map.name to the one to run"
        )

    def deploy(
        self, host: str, port: int, map_name: str, timeout: float = 60.0
    ) -> None:
        """Install the pack and mount it on the server at *host*:*port*, so
        that it can load *map_name*.

        For a pack repository (:attr:`is_repository`) nothing is done when
        the server already lists *map_name*; otherwise the newest readable
        pack providing it is installed and mounted.  A named pack is
        resolved once, then installed and mounted unless it is already.
        Either way, with :attr:`sha256` set the pack is pinned to that
        artifact.

        A repository whose map the server already has is checked against
        :attr:`resolved`: when a mounted pack provides *map_name* and is
        another pack, or another version of it, the run would read one
        pack's map files on another's world, so it is refused (#3149).  A
        map the server ships, or one mounted from the resolved pack, is used
        as it is.

        A named pack is checked the same way, against the release it resolved
        to, before anything is installed: another version of it mounted (from
        any directory: the server's own ``Packs``, ``-carla-packs``, an
        earlier run's ``server.packs_dir``), or another mounted pack
        providing *map_name*, is refused (unmount it, or restart the server)
        (#4173).  The same version mounted is left as it is.

        Raises:
            MapPackError: carla-pack or the CARLA client is not installed,
                the pack cannot be fetched or installed, or the server does
                not mount it.
            PackAccessError: (a MapPackError) GitHub or the pack's storage
                refused access: no token, an expired or revoked one, no Read
                access to the pack repository, expired storage credentials.
        """
        registry = _registry()
        try:
            import typesafe_carla.carla as carla  # noqa: PLC0415 -- heavy
        except ImportError as exc:  # pragma: no cover -- depends on the platform
            raise MapPackError(
                "The CARLA Python client (typesafe-carla) is not installed, so "
                f"the pack {self.reference} cannot be mounted"
            ) from exc
        target = self.packs_dir if self.packs_dir is not None else packs_dir()
        target.mkdir(parents=True, exist_ok=True)
        carla_client = carla.Client(host, port)
        carla_client.set_timeout(timeout)
        action = f"Could not deploy the pack {self.reference} to {host}:{port}"
        client = _new_client(registry, action, self.reference)
        try:
            if self.is_repository:
                pack = registry.ensure_map(
                    carla_client,
                    map_name,
                    os.fspath(target),
                    repos=[self.reference],
                    sha256=self.sha256,
                    client=client,
                )
                if pack is None:
                    self._check_mounted(carla_client, host, port, map_name)
                    logger.info(
                        "The CARLA server at %s:%d already has %s: no pack "
                        "mounted from %s",
                        host,
                        port,
                        map_name,
                        self.reference,
                    )
                    return
            else:
                # Resolved here rather than by deploy_pack, once, so that what
                # the server has mounted is checked against the version the
                # reference resolves to before anything is installed: carla-pack
                # compares a mounted pack's name only, and refuses another
                # version only when it is installed in the same packs_dir
                # (#4173).  The same version mounted is deploy_pack's no-op.
                release: dict[str, Any] = client.resolve(
                    self.reference, sha256=self.sha256
                )
                self._check_mounted(
                    carla_client,
                    host,
                    port,
                    map_name,
                    resolved=str(release.get("ref") or self.reference),
                )
                pack = registry.deploy_pack(
                    release,
                    os.fspath(target),
                    carla_client=carla_client,
                    sha256=self.sha256,
                    client=client,
                )
        except registry.CarlaPackError as exc:
            raise _failure(action, exc, client, self.reference) from exc
        if not pack.get("mounted"):
            raise MapPackError(
                f"The CARLA server at {host}:{port} did not mount the pack "
                f"{pack.get('name')} at {pack.get('path')}: it must read that "
                "path as this machine does (server.packs_dir)"
            )
        logger.info(
            "Mounted the pack %s %s (%s) on %s:%d from %s",
            pack.get("name"),
            pack.get("version"),
            ", ".join(str(m) for m in pack.get("maps") or []),
            host,
            port,
            pack.get("path"),
        )

    def _check_mounted(
        self,
        carla_client: Any,
        host: str,
        port: int,
        map_name: str,
        resolved: Optional[str] = None,
    ) -> None:
        """Refuse a server whose *map_name* comes from a mounted pack that is
        not *resolved* (:attr:`resolved` by default; :meth:`deploy`), or
        that has another version of *resolved* mounted.  Every mounted pack
        providing the map must be the resolved one: the map is loaded by its
        short name, so with several mounted nothing says whose world CARLA
        loads.  Nothing to check without a resolved pack, or on a server that
        cannot list its content packs (one that predates them)."""
        if resolved is None:
            resolved = self.resolved
        if resolved is None or resolved.count("/") != 2:
            return
        try:
            packs = list(carla_client.get_content_packs())
        except Exception:  # noqa: BLE001 -- a server without content packs
            logger.info(
                "Cannot list the content packs of %s:%d: not checking that its "
                "%s comes from %s",
                host,
                port,
                map_name,
                resolved,
            )
            return
        name, _, version = resolved.split("/", 2)[2].partition("@")
        wanted = _short(map_name)
        providers: list[tuple[str, str]] = []
        for info in packs:
            if not getattr(info, "mounted", False):
                continue
            info_name = str(getattr(info, "name", ""))
            info_version = str(getattr(info, "version", ""))
            maps = [str(m) for m in getattr(info, "maps", None) or []]
            if any(m == map_name or _short(m) == wanted for m in maps):
                providers.append((info_name, info_version))
            elif info_name == name and version and info_version != version:
                # Another version of the pack, though not providing the map:
                # carla-pack would take it for the pack mounted already.
                raise MapPackError(
                    f"The CARLA server at {host}:{port} has the pack "
                    f"{info_name}@{info_version} mounted, but "
                    f"{self._resolved_as(resolved)}, whose map files the run "
                    f"reads: restart the server (or unmount {info_name})"
                )
        others = [
            (n, v) for n, v in providers if n != name or (version and v != version)
        ]
        if not others:
            return
        mounted = ", ".join(f"{n}@{v}" for n, v in providers)
        repository = _repository(self.reference)
        if len(providers) > 1:
            raise MapPackError(
                f"The CARLA server at {host}:{port} has {wanted} from "
                f"{len(providers)} mounted packs ({mounted}), so which world "
                f"loads is ambiguous, and {self._resolved_as(resolved)}, whose "
                "map files the run reads: restart the server, or unmount every "
                f"pack providing it but {name}@{version or 'any version'}"
            )
        other_name, other_version = others[0]
        raise MapPackError(
            f"The CARLA server at {host}:{port} has {wanted} from the "
            f"mounted pack {other_name}@{other_version}, but "
            f"{self._resolved_as(resolved)}, whose "
            "map files the run reads: restart the server (or unmount "
            f"{other_name}), or set map.pack to the mounted pack "
            f"({repository}/{other_name}@{other_version})"
        )

    def _resolved_as(self, resolved: str) -> str:
        """``map.pack=<reference> resolved to <resolved>``, or
        ``map.pack names <resolved>`` when the reference names that version."""
        if resolved == self.reference:
            return f"map.pack names {resolved}"
        return f"map.pack={self.reference} resolved to {resolved}"
