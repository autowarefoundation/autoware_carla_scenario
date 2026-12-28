"""What of a crash report leaves the machine, with a DSN set.

A report is not filtered to be sent: an event of its own is built for it from
a fixed list of fields (:func:`event_for_sending`), and nothing else is sent.
None of them is free text -- not the log, a local variable, the config, the
traceback's text, an exception's message, an argument or an override's value
-- since no filter finds every secret in one.  The report on disk keeps them
all (:mod:`.crash_report`).

What is built is then searched for the tokens and keys detect-secrets knows
the format of (:func:`found_secret`).  A report one is found in is not sent
at all, nor is one that cannot be searched.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator, Mapping
from typing import Any, cast

from sentry_sdk.envelope import Envelope

__all__ = ["SecretFoundError", "envelope_for_sending"]

#: The fields of the event sent as they are.
_EVENT_FIELDS = ("event_id", "timestamp", "platform", "level", "release", "environment")
#: Those of an exception: its type, not its ``value`` (the message).
_EXCEPTION_FIELDS = ("type", "module")
#: Those of an exception's ``mechanism``: how a chained one hangs together.
_MECHANISM_FIELDS = (
    "type",
    "handled",
    "source",
    "exception_id",
    "parent_id",
    "is_exception_group",
)
#: Those of a frame: not its ``vars``, nor the source lines around it.
_FRAME_FIELDS = ("filename", "function", "module", "lineno", "in_app")
#: The versions of ``context.json``.
_VERSION_FIELDS = ("autoware_carla_scenario", "python", "platform")
#: Those of a package of its ``environment_pin``.
_PACKAGE_FIELDS = ("name", "version", "kind", "commit", "dirty")
#: Detectors left out: an IP address is no credential, and a version
#: (``1.2.3.4``) reads as one.
_IGNORED_DETECTORS = frozenset({"IPPublicDetector"})
#: What is sent in place of the key of an override Hydra cannot parse.
_UNPARSED = "[unparsed]"


class SecretFoundError(Exception):
    """A report is not sent: a secret was found in what would be."""


def _picked(source: Any, names: tuple[str, ...]) -> dict[str, Any]:
    """The fields *names* of the mapping *source* that hold a plain value: a
    list or a dict where one is expected is left out, whatever is in it."""
    if not isinstance(source, Mapping):
        return {}
    return {
        name: source[name]
        for name in names
        if isinstance(source.get(name), (str, int, float))
    }


def override_keys(overrides: Any) -> list[str]:
    """The key of each of *overrides*, without its value, as Hydra's own
    parser reads it; :data:`_UNPARSED` for one it cannot parse."""
    from hydra.core.override_parser.overrides_parser import (  # noqa: PLC0415
        OverridesParser,
    )
    from hydra.errors import HydraException  # noqa: PLC0415

    parser = OverridesParser.create()
    keys: list[str] = []
    for override in overrides if isinstance(overrides, list) else []:
        try:
            keys.append(parser.parse_override(str(override)).key_or_group)
        except HydraException:
            keys.append(_UNPARSED)
    return keys


def _exception(value: Mapping[str, Any]) -> dict[str, Any]:
    sent = _picked(value, _EXCEPTION_FIELDS)
    mechanism = _picked(value.get("mechanism"), _MECHANISM_FIELDS)
    if mechanism:
        sent["mechanism"] = mechanism
    frames = (value.get("stacktrace") or {}).get("frames") or []
    sent["stacktrace"] = {"frames": [_picked(f, _FRAME_FIELDS) for f in frames]}
    return sent


def event_for_sending(
    event: Mapping[str, Any], context: Mapping[str, Any], *, packages: bool
) -> dict[str, Any]:
    """The event sent for a report: its *event* (``event.json``) and
    *context* (``context.json``) reduced to the fields listed above, the keys
    of the run's overrides, and, with *packages*, the installed packages."""
    sent = _picked(event, _EVENT_FIELDS)
    sent["sdk"] = _picked(event.get("sdk"), ("name", "version"))
    values = (event.get("exception") or {}).get("values") or []
    sent["exception"] = {"values": [_exception(v) for v in values]}
    run = _picked(context, _VERSION_FIELDS)
    run["override_keys"] = override_keys(context.get("overrides"))
    pin = context.get("environment_pin")
    if isinstance(pin, Mapping):
        run["environment_pin"] = {
            **_picked(pin, ("id",)),
            "framework": _picked(pin.get("framework"), _PACKAGE_FIELDS),
            "scenario": _picked(pin.get("scenario"), _PACKAGE_FIELDS),
        }
    sent["contexts"] = {"run": run}
    modules = event.get("modules")
    if packages and isinstance(modules, Mapping):
        sent["modules"] = _picked(modules, tuple(modules))
    return sent


@functools.cache
def _detectors() -> tuple[Any, ...]:
    """detect-secrets' detectors of a secret of a known format (a GitHub
    token, an AWS key, a private key, ...).  Not its keyword and entropy ones,
    which guess: they are no ``RegexBasedDetector``.

    Used one by one, not through ``detect_secrets.core.scan``: its default
    settings ask the service a secret is of whether it is valid, and skip a
    line holding ``pragma: allowlist secret``."""
    from detect_secrets.core.plugins.util import (  # noqa: PLC0415
        get_mapping_from_secret_type_to_class,
    )
    from detect_secrets.plugins.base import RegexBasedDetector  # noqa: PLC0415

    detectors: list[Any] = []
    classes: list[type[Any]] = list(get_mapping_from_secret_type_to_class().values())
    for cls in classes:
        if issubclass(cls, RegexBasedDetector):
            if cls.__name__ not in _IGNORED_DETECTORS:
                detectors.append(cls())
    if not detectors:
        raise RuntimeError("detect-secrets has no detector")
    return tuple(detectors)


def _strings(node: Any) -> Iterator[str]:
    """Every string of *node*, the keys of its dicts included."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for key, value in node.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _strings(value)


def found_secret(event: Mapping[str, Any]) -> str | None:
    """What secret *event* holds, and in which of its fields, without the
    secret itself; ``None`` when none is found."""
    for name, node in event.items():
        for text in _strings(node):
            for detector in _detectors():
                if any(detector.analyze_string(text)):
                    return f"{detector.secret_type} in {name}"
    return None


def envelope_for_sending(envelope: Envelope, *, packages: bool) -> Envelope | None:
    """What is sent for the report *envelope* holds: an envelope of
    :func:`event_for_sending`'s event alone, with no attachment.  ``None``
    when *envelope* holds no event.

    Raises:
        SecretFoundError: A secret was found in it.
    """
    event = envelope.get_event()
    if event is None:
        return None
    context: dict[str, Any] = {}
    for item in envelope.items:
        if item.headers.get("filename") == "context.json":
            context = json.loads(item.get_bytes())
    sent = event_for_sending(event, context, packages=packages)
    found = found_secret(sent)
    if found is not None:
        raise SecretFoundError(found)
    # Headers of its own: the SDK's hold its tracing context.
    result = Envelope(headers=_picked(envelope.headers, ("event_id", "sent_at")))
    # The SDK's Event is a TypedDict: this one is built of its fields.
    result.add_event(cast(Any, sent))
    return result
