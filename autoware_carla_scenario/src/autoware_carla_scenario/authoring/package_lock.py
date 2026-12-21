"""A release's lock template: an exported package's ``uv.lock`` without uv.

Locking needs uv and a network, which the Scenario Editor's browser
interpreter (Pyodide) has neither of.  It does not need them to lock an
*exported* package, though: every one depends on the framework alone, with a
``pyproject.toml`` that differs from another's only in the package's name, so
two packages exported by one release lock to the same ``uv.lock`` but for the
package's own entry -- its name, and so its place, as uv sorts the entries by
name.  So a release locks one package (:func:`make_lock_template`), and any
other package of that release is locked by renaming that package's entry
(:func:`relock`); ``test_package_lock`` checks the result against what uv
writes.

The template also carries what the export records of the machine that
exported it -- the interpreter's exact version, uv's -- so that a package
exported from the template is the one the release's own export would write.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Optional

__all__ = [
    "LOCK_TEMPLATE_FORMAT",
    "LockTemplate",
    "LockTemplateError",
    "TEMPLATE_SCENARIO_ID",
    "make_lock_template",
    "relock",
]

#: Bumped when the template's own shape changes.
LOCK_TEMPLATE_FORMAT = 1

#: The id of the scenario a template is exported from.
TEMPLATE_SCENARIO_ID = "lock_template"

_SEPARATOR = "\n[[package]]\n"
_NAME = re.compile(r'^name = "([^"]+)"$', re.MULTILINE)


class LockTemplateError(ValueError):
    """A lock template that cannot be used."""


@dataclass(frozen=True)
class LockTemplate:
    """What an export needs to lock a package of this release without uv."""

    #: The framework release the template was exported with.
    framework_version: str
    #: The distribution the template's lock locks (its own entry's name).
    distribution: str
    #: The framework's pin (``Pin.manifest()``).
    pin: dict[str, Any]
    #: The exporting interpreter's exact version (``.python-version``).
    python: str
    #: The uv version that wrote the lock (``required-version``).
    uv: Optional[str]
    #: The template package's ``uv.lock``.
    lock: str
    format_version: int = LOCK_TEMPLATE_FORMAT

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> LockTemplate:
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as exc:
            # A RecursionError: JSON nested too deep for the parser (#3855).
            raise LockTemplateError(f"not a lock template: {exc}") from exc
        if not isinstance(data, dict):
            raise LockTemplateError("not a lock template: not a JSON object")
        if data.get("format_version") != LOCK_TEMPLATE_FORMAT:
            raise LockTemplateError(
                f"lock template format {data.get('format_version')!r}; this "
                f"framework reads format {LOCK_TEMPLATE_FORMAT}"
            )
        try:
            template = cls(**data)
        except TypeError as exc:
            raise LockTemplateError(f"not a lock template: {exc}") from exc
        for name in ("framework_version", "distribution", "python", "lock"):
            if not isinstance(getattr(template, name), str):
                raise LockTemplateError(f"the lock template's {name} is not a string")
        if not isinstance(template.pin, dict) or "source" not in template.pin:
            raise LockTemplateError("the lock template's pin is not a pin")
        return template


def _blocks(lock: str) -> tuple[str, list[str]]:
    """The lock's header and its ``[[package]]`` entries, without separators."""
    header, *blocks = lock.split(_SEPARATOR)
    return header, blocks


def _name(block: str) -> str:
    match = _NAME.search(block)
    if match is None:
        raise LockTemplateError("a [[package]] entry of the lock has no name")
    return match.group(1)


def relock(template: LockTemplate, distribution: str) -> str:
    """The ``uv.lock`` of the package *distribution* (``my-cut-in-scenario``)
    exported by *template*'s release: the template's lock with its own
    package's entry renamed, and moved to where uv sorts that name.

    Raises:
        LockTemplateError: The lock holds no entry for the template's
            distribution, or one for *distribution* already.
    """
    header, blocks = _blocks(template.lock)
    names = [_name(block) for block in blocks]
    if template.distribution not in names:
        raise LockTemplateError(
            f"the lock template has no entry for {template.distribution}"
        )
    if distribution != template.distribution and distribution in names:
        raise LockTemplateError(
            f"{distribution} is one of the release's dependencies, so it "
            "cannot name a scenario package"
        )
    own = names.index(template.distribution)
    renamed = _NAME.sub(f'name = "{distribution}"', blocks[own], count=1)
    entries = [
        (name, block) for i, (name, block) in enumerate(zip(names, blocks)) if i != own
    ]
    entries.append((distribution, renamed))
    entries.sort(key=lambda entry: entry[0])
    return _SEPARATOR.join([header, *(block for _, block in entries)])


def make_lock_template(scratch: str) -> LockTemplate:
    """Lock a package of this release with uv, as its template.

    The package is the starter scenario under the id
    :data:`TEMPLATE_SCENARIO_ID`, exported into *scratch* (which must not
    hold one already) with the framework pinned as every export pins it
    (:func:`~.framework_pin.resolve_framework_pin`: set
    ``AUTOWARE_CARLA_SCENARIO_VERSION`` to pin a release on PyPI).

    Raises:
        PackageExportError: The export or its lock failed.
    """
    from .package_export import _python_version, export_package  # noqa: PLC0415
    from .starter import new_document  # noqa: PLC0415

    document = new_document()
    document.id = TEMPLATE_SCENARIO_ID
    result = export_package(document, scratch, verify=False, run_tests=False)
    runtime = result.manifest["runtime"]
    return LockTemplate(
        framework_version=str(result.pin.version or ""),
        distribution=result.manifest["scenario"]["package"],
        pin=result.pin.manifest(),
        python=str(runtime.get("python") or _python_version()),
        uv=runtime.get("uv"),
        lock=(result.root / "uv.lock").read_text(encoding="utf-8"),
    )
