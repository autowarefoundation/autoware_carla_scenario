"""Read an Autoware workspace's dev container: which image, mounted where.

The workspace is a clone of ``autowarefoundation/autoware`` -- the repository
that carries ``.devcontainer/<variant>/devcontainer.json`` -- with Autoware's
sources under ``src/``.  Each variant (``universe-devel-cuda``,
``universe-devel``, ``core-devel``) names a Compose file and a service in it,
and that service names the image and where the workspace is mounted.  The
stack is built and run in that same image at that same path, so a workspace
built from VS Code and one built here are the same build: colcon writes
absolute paths into ``install/``, and they hold on both sides only when the
workspace is mounted where it was built.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from ..utils.yaml12 import Yaml12Loader

# The text parsers live in devcontainer_text.
from .devcontainer_text import (
    _interpolate,
    _interpolate_devcontainer,
    _mount_target,
    _strip_jsonc,
)

__all__ = ["DevContainer", "DevContainerError", "read_devcontainer"]

logger = logging.getLogger(__name__)

#: Where Autoware's dev containers mount the workspace.
DEFAULT_WORKSPACE_MOUNT: str = "/home/aw/autoware"


class DevContainerError(ValueError):
    """The workspace's dev container configuration could not be read."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class DevContainer:
    """The parts of a dev container the stack is run with.

    Attributes:
        image: The image the dev container runs.
        workspace_mount: Where the workspace is mounted in it.
        environment: The service's environment, as Compose resolves it.
    """

    image: str
    workspace_mount: str = DEFAULT_WORKSPACE_MOUNT
    environment: Mapping[str, str] = field(default_factory=dict)


class _ResolvedEnvironment(dict):  # type: ignore[type-arg]
    """A service's ``environment`` :func:`_environment` has already resolved.

    Kept apart from a Compose document's own mapping so that it is not
    resolved again: Compose interpolates a value once, so a ``${X}`` in a
    host value passed through (``- KEY``) stays (#2187).
    """


class _ComposeLoader(Yaml12Loader):  # type: ignore[misc]
    """:class:`Yaml12Loader` without YAML 1.1's base-60 numbers, as Compose
    (go-yaml v3) has none: ``1:30`` is the text ``1:30``, not 90 (#3254)."""


#: PyYAML's int and float resolvers, kept for everything but a scalar with a
#: colon, which is only ever a number in base 60.
_ComposeLoader.yaml_implicit_resolvers = {
    first: [
        (tag, re.compile(r"(?!.*:)" + regexp.pattern, regexp.flags))
        if tag in ("tag:yaml.org,2002:int", "tag:yaml.org,2002:float")
        else (tag, regexp)
        for tag, regexp in resolvers
    ]
    for first, resolvers in Yaml12Loader.yaml_implicit_resolvers.items()
}


def _value_text(value: Any) -> str:
    """A Compose ``environment`` mapping's value as the text Compose passes:
    a YAML boolean is ``true`` / ``false``, not Python's ``True`` (#2736).
    The file is read with YAML 1.2's booleans (:class:`Yaml12Loader`), as
    Compose reads it, so ``yes`` / ``off`` are text and stay as written."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _environment(raw: Any, env: Mapping[str, str]) -> dict[str, str]:
    """A Compose ``environment`` (mapping or ``KEY=value`` list), resolved.

    A key with no value -- ``- KEY``, or ``KEY:`` with nothing after it -- takes
    this process's value, as Compose passes the host's through, and is left
    out when there is none rather than set empty.  One already resolved
    (:class:`_ResolvedEnvironment`) is taken as it is.

    Raises:
        ValueError: For a required variable that is missing (``${X:?error}``).
    """
    if isinstance(raw, _ResolvedEnvironment):
        return dict(raw)
    pairs: dict[str, str] = {}
    items: list[tuple[str, Optional[str]]] = []
    if isinstance(raw, Mapping):
        items = [
            (str(k), None if v is None else _value_text(v)) for k, v in raw.items()
        ]
    else:
        for item in raw or ():
            name, sep, text = str(item).partition("=")
            items.append((name, text if sep else None))
    for key, value in items:
        if value is None:
            if key in env:
                pairs[key] = env[key]
        else:
            pairs[key] = _interpolate(value, env)
    return pairs


def _volume_target(volume: Any, env: Mapping[str, str]) -> Optional[str]:
    if isinstance(volume, Mapping):
        target = volume.get("target")
        return None if target is None else _interpolate(str(target), env)
    parts = _interpolate(str(volume), env).split(":")
    return parts[1] if len(parts) >= 2 else None


def _merge_service(
    base: dict[str, Any], override: Mapping[str, Any], env: Mapping[str, str]
) -> None:
    """Merge *override* into *base* the way ``docker compose -f a -f b`` does.

    ``environment`` merges by key and ``volumes`` by target; anything else is
    replaced.
    """
    for key, value in override.items():
        if key == "environment":
            merged = _ResolvedEnvironment(_environment(base.get("environment"), env))
            merged.update(_environment(value, env))
            base[key] = merged
        elif key == "volumes":
            by_target: dict[Any, Any] = {}
            for volume in [*(base.get("volumes") or ()), *(value or ())]:
                by_target[_volume_target(volume, env) or id(volume)] = volume
            base[key] = list(by_target.values())
        else:
            base[key] = value


def _workspace_mount(
    service: Mapping[str, Any],
    compose_dir: Path,
    workspace: Path,
    env: Mapping[str, str],
) -> Optional[str]:
    """Where *service* mounts *workspace*, if one of its volumes does."""
    for volume in service.get("volumes") or ():
        if isinstance(volume, Mapping):
            source, target = volume.get("source"), volume.get("target")
            if not source or not target:
                continue
            source = _interpolate(str(source), env)
            target = _interpolate(str(target), env)
        else:
            # Interpolated once, as a whole: the `$` a `$$` gives is not
            # resolved again (#2664).
            parts = _interpolate(str(volume), env).split(":")
            if len(parts) < 2:
                continue
            source, target = parts[0], parts[1]
            if not source or not target:
                continue
        source_path = Path(str(source)).expanduser()
        if not source_path.is_absolute():
            source_path = compose_dir / source_path
        if source_path.resolve() == workspace.resolve():
            return str(target)
    return None


def _container_env(
    raw: Any, config_path: Path, env: Mapping[str, str]
) -> dict[str, str]:
    """A ``devcontainer.json``'s ``containerEnv``, resolved.

    ``${localEnv:VAR}`` takes the host's value (:func:`_interpolate_devcontainer`).
    An entry naming a variable only a dev container tool resolves
    (``${containerEnv:VAR}``, ``${localWorkspaceFolder}``) is left out, with a
    warning, rather than passed to the stack as that text (#2664).
    """
    pairs: dict[str, str] = {}
    for key, value in (raw or {}).items():
        resolved = _interpolate_devcontainer(str(value), env)
        if resolved is None:
            logger.warning(
                "Not passing %s=%s from the containerEnv of %s: it names an "
                "unresolvable or malformed dev container variable",
                key,
                value,
                config_path,
            )
            continue
        pairs[str(key)] = resolved
    return pairs


def read_devcontainer(
    workspace: Path,
    variant: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    image: Optional[str] = None,
) -> DevContainer:
    """Read ``<workspace>/.devcontainer/<variant>/devcontainer.json``.

    Its ``image`` is taken as is; otherwise its ``dockerComposeFile`` and
    ``service`` are followed to the service's ``image``.  Compose variables
    resolve against *env* (this process's environment by default), as
    ``docker compose`` would resolve them; in ``devcontainer.json``'s own
    ``image`` and ``containerEnv``, ``${localEnv:VAR}`` and
    ``${localEnv:VAR:default}`` do too, as the dev container CLI resolves
    them.  *image*, when given, is the image instead of the dev container's,
    which is then not needed: one that names an unresolvable variable, or a
    Compose service that is built rather than pulled, is no error.

    Raises:
        DevContainerError: If the variant does not exist, cannot be read or
            is not a JSON object, or names no image -- one built by Compose
            from a Dockerfile, say, which has to be named as ``image`` in the
            configuration instead --, or when no *image* is given, if its
            ``image`` names an unresolvable or malformed dev container
            variable, or if the Compose service names a required variable
            that is missing (``${VAR:?error}``, ``${VAR?error}``), which
            ``docker compose`` refuses too.
    """
    env = dict(os.environ if env is None else env)
    config_dir = workspace / ".devcontainer" / variant
    config_path = config_dir / "devcontainer.json"
    if not config_path.is_file():
        available = sorted(
            p.parent.name
            for p in (workspace / ".devcontainer").glob("*/devcontainer.json")
        )
        raise DevContainerError(
            f"{config_path} does not exist. The workspace must be a clone of "
            f"autowarefoundation/autoware; dev containers it has: {available or 'none'}."
        )
    try:
        text = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DevContainerError(f"Could not read {config_path}: {exc}") from exc
    try:
        config = json.loads(_strip_jsonc(text))
    except json.JSONDecodeError as exc:
        raise DevContainerError(f"Could not parse {config_path}: {exc}") from exc
    if not isinstance(config, Mapping):
        raise DevContainerError(
            f"{config_path} is not a JSON object (it is a {type(config).__name__})."
        )

    # workspaceFolder may be a directory below the mount, or name variables
    # only VS Code resolves; it is the fallback, not the answer.
    folder = config.get("workspaceFolder")
    if folder is not None and "${" in str(folder):
        folder = None
    if config.get("image"):
        mount_spec = config.get("workspaceMount")
        resolved = image
        if resolved is None:
            resolved = _interpolate_devcontainer(str(config["image"]), env)
        if resolved is None:
            raise DevContainerError(
                f"The image of {config_path}, {config['image']!r}, names an "
                "unresolvable or malformed dev container variable; set the "
                "image explicitly."
            )
        return DevContainer(
            image=resolved,
            workspace_mount=str(
                (_mount_target(str(mount_spec)) if mount_spec else None)
                or folder
                or DEFAULT_WORKSPACE_MOUNT
            ),
            environment=_container_env(config.get("containerEnv"), config_path, env),
        )

    compose_files = config.get("dockerComposeFile")
    service_name = config.get("service")
    if not compose_files or not service_name:
        raise DevContainerError(
            f"{config_path} names neither an image nor a Compose service; "
            "set the image explicitly."
        )
    if isinstance(compose_files, str):
        compose_files = [compose_files]

    # Later files override earlier ones, as `docker compose -f a -f b` does,
    # and relative paths are relative to the first file's directory.
    service: dict[str, Any] = {}
    compose_dir = (config_dir / compose_files[0]).resolve().parent
    for name in compose_files:
        compose_path = (config_dir / name).resolve()
        try:
            # YAML 1.2's booleans, as Compose reads the file: `A: yes` is the
            # text "yes", not True (#2736); and no base 60: `A: 1:30` is the
            # text "1:30", not 90 (#3254).
            document = (
                yaml.load(  # noqa: S506 - a SafeLoader
                    compose_path.read_text(encoding="utf-8"), Loader=_ComposeLoader
                )
                or {}
            )
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise DevContainerError(f"Could not read {compose_path}: {exc}") from exc
        services = document.get("services") if isinstance(document, Mapping) else None
        if not isinstance(services, Mapping):
            services = {}
        found = services.get(service_name)
        if found and isinstance(found, Mapping):
            try:
                _merge_service(service, found, env)
            except ValueError as exc:  # A required variable is missing.
                raise DevContainerError(
                    f"Could not resolve {compose_path}: {exc}"
                ) from exc
    if not service:
        raise DevContainerError(
            f"No service {service_name!r} in {compose_files} (from {config_path})."
        )
    service_image = service.get("image")
    if not service_image and image is None:
        raise DevContainerError(
            f"Service {service_name!r} is built rather than pulled; build it and "
            "set the image explicitly."
        )
    try:
        if image is None:
            image = _interpolate(str(service_image), env)
        mount = _workspace_mount(service, compose_dir, workspace, env)
        environment = _environment(service.get("environment"), env)
    except ValueError as exc:  # A required variable is missing (#2736).
        raise DevContainerError(
            f"Could not resolve service {service_name!r} of {compose_files} "
            f"(from {config_path}): {exc}"
        ) from exc
    return DevContainer(
        image=image,
        workspace_mount=str(mount or folder or DEFAULT_WORKSPACE_MOUNT),
        environment=environment,
    )
