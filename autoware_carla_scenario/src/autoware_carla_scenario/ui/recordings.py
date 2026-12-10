"""Rerun recordings of a case's trajectory log, and the web viewer they open in.

A case's trajectory log (``X.trajectory.jsonl``) is made into a Rerun
recording (``X.rrd`` beside it) by the ``autoware_carla_scenario_rerun``
package, which this module imports only when it converts: the viewer runs
without it and says how to install it.  A recording already beside the log
(made by the run, ``rerun.enabled``, or by hand) is served as it is, and one
made here is kept there for the next time (or, where the session's directory
cannot be written, in the user's cache directory).  A recording beside the log
that is older than it is never replaced -- the run may have merged its sensors
into it -- and the one made again is kept in the cache directory instead.  The conversion runs in Rust
with the GIL released, so the viewer converts in a worker thread
(``asyncio.to_thread``) and goes on serving.

The page shows the recording in Rerun's web viewer, the ``@rerun-io/web-viewer``
package of the same version as the Rerun SDK the converter writes with
(:func:`web_viewer_version`; a recording opens only in a viewer of its minor
version).  The viewer's files (a 51 MB wasm module) are served by this app when
there is a copy of them on this machine -- ``VIEWER_RERUN_WEB_VIEWER`` naming
an unpacked package, or the copy ``viewer --fetch-rerun-web-viewer`` keeps in
the cache directory -- and otherwise loaded from the unpkg CDN (as the page's htmx is), pinned to
that version.  ``VIEWER_RERUN_WEB_VIEWER`` may also be a URL (a mirror of the
package), or ``none`` to embed no viewer at all.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import shutil
import tarfile
import tempfile
import threading
import urllib.request
import zlib
from pathlib import Path
from typing import Any

# The viewer's file helpers (ui.recording_files, #2124); the names they had
# here stay importable from here.
from .recording_files import _fresh as _fresh
from .recording_files import _newest_source as _newest_source
from .recording_files import _publish as _publish
from .recording_files import _swap_into_place as _swap_into_place
from .recording_files import cached_recording_name

# The web viewer's selection and the path rules (ui.web_viewer_paths); the
# names they had here stay importable from here.
from .web_viewer_paths import _ENV_CACHE as _ENV_CACHE
from .web_viewer_paths import _ENV_WEB_VIEWER as _ENV_WEB_VIEWER
from .web_viewer_paths import _TRAJECTORY as _TRAJECTORY
from .web_viewer_paths import _WEB_VIEWER_FILES as _WEB_VIEWER_FILES
from .web_viewer_paths import DEFAULT_WEB_VIEWER_VERSION as DEFAULT_WEB_VIEWER_VERSION
from .web_viewer_paths import LOCAL_ROUTE as LOCAL_ROUTE
from .web_viewer_paths import WebViewer as WebViewer
from .web_viewer_paths import _cache_root as _cache_root
from .web_viewer_paths import _complete as _complete
from .web_viewer_paths import cdn_url as cdn_url
from .web_viewer_paths import configured_viewer as configured_viewer
from .web_viewer_paths import is_mirror_path as is_mirror_path
from .web_viewer_paths import local_package as local_package
from .web_viewer_paths import missing_files as missing_files
from .web_viewer_paths import recording_path as recording_path
from .web_viewer_paths import setting_problem as setting_problem
from .web_viewer_paths import web_viewer_cache_dir as _web_viewer_cache_dir

__all__ = [
    "DEFAULT_WEB_VIEWER_VERSION",
    "INSTALL_HINT",
    "ConverterMissingError",
    "RecordingError",
    "WebViewer",
    "converter_available",
    "ensure_recording",
    "existing_recording",
    "fetch_web_viewer",
    "recording_path",
    "web_viewer",
    "web_viewer_cache_dir",
    "web_viewer_version",
]

logger = logging.getLogger(__name__)

#: The npm registry's record of a version of the package (its tarball, and the
#: tarball's integrity hash).
_REGISTRY_URL = "https://registry.npmjs.org/@rerun-io/web-viewer/{version}"

#: What to install to convert trajectory logs.
INSTALL_HINT = (
    "pip install 'autoware-carla-scenario[rerun]' "
    "(or pip install autoware-carla-scenario-rerun)"
)

_ENV_MAP_DIR = "VIEWER_RERUN_MAP_DIR"


class RecordingError(RuntimeError):
    """A trajectory log could not be made into a recording."""


class ConverterMissingError(RecordingError):
    """The converter is not installed."""

    def __init__(self) -> None:
        super().__init__(
            "Making a Rerun recording of a trajectory log needs the "
            f"autoware_carla_scenario_rerun package: {INSTALL_HINT}"
        )


def _converter() -> Any:
    try:
        import autoware_carla_scenario_rerun  # noqa: PLC0415
    except ImportError:
        return None
    return autoware_carla_scenario_rerun


def converter_available() -> bool:
    """Whether ``autoware_carla_scenario_rerun`` can be imported."""
    return _converter() is not None


def web_viewer_version() -> str:
    """The Rerun version the recordings are written with: the converter's
    ``RERUN_VERSION``, or :data:`DEFAULT_WEB_VIEWER_VERSION` without it."""
    module = _converter()
    version = getattr(module, "RERUN_VERSION", None) if module is not None else None
    return str(version) if version else DEFAULT_WEB_VIEWER_VERSION


def _cached_recording(trajectory: Path) -> Path:
    """Where a recording is kept when the log's directory cannot be written.

    ui.recording_files' name, under this module's ``_cache_root()``: looked
    up here at each call, so that a patch of ``recordings._cache_root``
    reaches it."""
    name = cached_recording_name(trajectory)
    return _cache_root() / "recordings" / name


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(str(path), threading.Lock())


def _map_dir() -> str | None:
    """Where the converter looks a map up by name when the log's own path is
    not on this machine: ``VIEWER_RERUN_MAP_DIR``, else the framework's map
    cache (``~/autoware_data/maps``) when there is one."""
    env = os.environ.get(_ENV_MAP_DIR)
    if env:
        return env
    default = Path.home() / "autoware_data" / "maps"
    return str(default) if default.is_dir() else None


def _convert(trajectory: Path, out: Path, replace: bool = True) -> None:
    module = _converter()
    if module is None:
        raise ConverterMissingError
    out.parent.mkdir(parents=True, exist_ok=True)
    # Written beside and renamed over: a request served meanwhile never reads
    # half a recording.
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.{threading.get_ident()}.tmp.rrd")
    # The run's X_result.json beside the log is found by the converter itself.
    kwargs: dict[str, Any] = {}
    map_dir = _map_dir()
    if map_dir:
        kwargs["map_dir"] = map_dir
    try:
        # The log as it was before the converter read it: the recording is
        # given its time, so it is fresh only while the log has not changed
        # since.  Its own time is when the conversion ended, which a run
        # still appending to the log -- its last ticks, its result -- may
        # beat, and the recording without them then looked newer than the
        # finished log, and was served for good (#3224).
        # Its result JSON too, which the run writes after the log (#3226).
        source = _newest_source(trajectory)
        stats = module.convert(str(trajectory), str(tmp), **kwargs)
        # Stamped before it is put in place (a rename or a link keeps the
        # times): a file the run puts there afterwards keeps its own.
        os.utime(tmp, ns=(source.st_atime_ns, source.st_mtime_ns))
        _publish(tmp, out, replace)
    except FileExistsError:
        raise
    except Exception as exc:  # ConversionError and its kinds, or an OSError
        raise RecordingError(f"Converting {trajectory.name} failed: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    for warning in (stats or {}).get("warnings") or []:
        logger.info("%s: %s", trajectory.name, warning)


def existing_recording(trajectory: Path) -> Path | None:
    """The recording of *trajectory* :func:`ensure_recording` would return
    without making one: beside the log, else in the cache, and no older than
    the log and its result JSON; ``None`` when one would have to be made."""
    for made in (recording_path(trajectory), _cached_recording(trajectory)):
        if _fresh(made, trajectory):
            return made
    return None


def ensure_recording(trajectory: Path) -> Path:
    """The recording of *trajectory*, made now if there is none (or an older
    one than the log).

    A recording made here goes beside the log when there is none there and
    the directory can be written, and in the cache directory otherwise: one
    already beside the log (older than the log, or not) is left as it is.

    Blocking: call it in a worker thread.

    Raises:
        FileNotFoundError: There is no such trajectory log.
        ConverterMissingError: A recording has to be made, and the converter
            is not installed.
        RecordingError: The conversion failed.
    """
    if not trajectory.is_file():
        raise FileNotFoundError(f"No trajectory log {trajectory}")
    made_already = existing_recording(trajectory)
    if made_already is not None:
        return made_already
    beside = recording_path(trajectory)
    cached = _cached_recording(trajectory)
    with _lock_for(trajectory):
        # Another request may have made it while this one waited.
        for made in (beside, cached):
            if _fresh(made, trajectory):
                return made
        # A recording already beside the log is never replaced: the run may
        # have merged its sensors (``rerun.lidar``, ``rerun.cameras``) into it,
        # which converting the log again would lose, and it only looks older
        # than the log after a copy that does not keep the times (``cp -r``,
        # ``scp``, ``rsync -r``).  The fresh one goes in the cache instead
        # (one file a log, replaced when the log changes).
        # The check is made again as the recording is put in place, so one
        # the run writes there during the conversion is kept too.
        if os.access(trajectory.parent, os.W_OK) and not os.path.lexists(beside):
            try:
                _convert(trajectory, beside, replace=False)
                return beside
            except FileExistsError:
                if _fresh(beside, trajectory):
                    return beside
        _convert(trajectory, cached)
        return cached


# ── The web viewer ──────────────────────────────────────────────────────────


def web_viewer_cache_dir(version: str) -> Path:
    """Where ``viewer --fetch-rerun-web-viewer`` keeps a copy of *version*.

    ui.web_viewer_paths's, under this module's ``_cache_root()``: looked up
    here at each call, so that a patch of ``recordings._cache_root`` reaches
    it (and :func:`web_viewer` and :func:`fetch_web_viewer` through it)."""
    return _web_viewer_cache_dir(version, _cache_root())


def _package_version(directory: Path) -> str | None:
    try:
        data = json.loads((directory / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    version = data.get("version") if isinstance(data, dict) else None
    return str(version) if version else None


#: The ``VIEWER_RERUN_WEB_VIEWER`` values already warned about: once each
#: per process, not at every request.
_warned_settings: set[str] = set()


def _warn_about_setting(env: str) -> None:
    """Warn, once per value, when the setting names a path on this machine
    that is not a complete web viewer (``setting_problem()``); an absolute
    path naming no directory may be a mirror on this host, so it is only
    noted (INFO)."""
    with _locks_guard:
        if env in _warned_settings:
            return
        _warned_settings.add(env)
    problem = setting_problem(env)
    if problem is None:
        return
    if is_mirror_path(env):
        logger.info("%s", problem)
    else:
        logger.warning("%s", problem)


def web_viewer() -> WebViewer:
    """Where the web viewer is loaded from (see the module's docstring)."""
    version = web_viewer_version()
    env = os.environ.get(_ENV_WEB_VIEWER, "").strip()
    _warn_about_setting(env)
    configured = configured_viewer(env, version)
    if configured is not None:
        return configured
    package = local_package(env, web_viewer_cache_dir(version))
    if package is not None:
        found = _package_version(package) or version
        if found.split(".")[:2] != version.split(".")[:2]:
            logger.warning(
                "%s holds web viewer %s; the recordings are Rerun %s, which "
                "needs a viewer of the same minor version",
                package,
                found,
                version,
            )
        return WebViewer(found, f"{LOCAL_ROUTE}/{found}", "local", package)
    return WebViewer(version, cdn_url(version), "cdn")


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        return bytes(response.read())


def _check_integrity(data: bytes, integrity: str) -> None:
    algorithm, _, expected = integrity.partition("-")
    if algorithm not in ("sha512", "sha384", "sha256"):
        raise RecordingError(f"Unknown integrity algorithm {algorithm!r}")
    digest = base64.b64encode(hashlib.new(algorithm, data).digest()).decode()
    if digest != expected:
        raise RecordingError("The web viewer's tarball does not match its integrity")


def fetch_web_viewer(version: str | None = None, tarball: Path | None = None) -> Path:
    """Keep a copy of the web viewer in the cache directory, for the viewer
    to serve itself: downloaded from the npm registry (checked against the
    integrity hash it states), or unpacked from *tarball* (the package's
    ``.tgz``, for a machine without the network).  Returns the directory.

    Raises:
        RecordingError: The tarball does not match, or is not the package.
    """
    version = version or web_viewer_version()
    if tarball is not None:
        data = tarball.read_bytes()
    else:
        meta = json.loads(_download(_REGISTRY_URL.format(version=version)))
        dist = meta.get("dist") or {}
        data = _download(str(dist["tarball"]))
        if dist.get("integrity"):
            _check_integrity(data, str(dist["integrity"]))
    target = web_viewer_cache_dir(version)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Unpack beside the target (the same file system, for the renames) and
    # check it there: a tarball that is refused leaves the copy already in the
    # cache as it was.
    staging = Path(tempfile.mkdtemp(prefix=f".{version}.", dir=target.parent))
    try:
        staging.chmod(0o755)  # mkdtemp makes it 0700, unlike a plain mkdir
        _unpack_web_viewer(data, staging)
        found = _package_version(staging)
        if found != version:
            raise RecordingError(f"The tarball is web viewer {found}, not {version}")
        _swap_into_place(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def _unpack_web_viewer(data: bytes, directory: Path) -> None:
    """Write the web viewer's files from the package tarball *data* into
    *directory*, reading only the regular files it names."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            members = {m.name: m for m in archive.getmembers() if m.isfile()}
            for name in _WEB_VIEWER_FILES:
                member = members.get(f"package/{name}")
                if member is None:
                    raise RecordingError(f"The tarball has no package/{name}")
                source = archive.extractfile(member)
                assert source is not None  # noqa: S101 -- a regular file
                (directory / name).write_bytes(source.read())
    except (tarfile.TarError, EOFError, zlib.error) as error:
        raise RecordingError(f"The tarball cannot be read: {error}") from error
