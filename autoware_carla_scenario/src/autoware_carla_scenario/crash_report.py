"""Crash reports: what a run that raised or crashed leaves to reproduce it.

The ``scenario`` CLI installs this as it starts (:func:`reporting`).  It is
built on the Sentry SDK (``sentry-sdk``): an error is captured as a Sentry
event -- the exception with every frame and its local variables, the recent
log records as breadcrumbs, the installed packages -- and written, with what
it takes to run the same thing again, as a **crash report**: a directory of
its own under ``crash_reports/`` in the run's output directory::

    crash_reports/20261122T101500Z-RuntimeError-1a2b3c4d/
        event.json       # the Sentry event, as it would be sent
        traceback.txt    # the traceback, chained exceptions included
        log.txt          # the last log records of the process
        context.json     # command line, overrides, versions, environment
        config.yaml      # the case's composed config (none outside a case)
        repro.sh         # the command that runs the same case again

What is captured:

* a run that raised (a single run, or a case of a ``--multirun`` that Hydra's
  basic sweeper goes on from);
* every failed attempt the scenario queue retries
  (:data:`CAPTURED_LOGGERS`): a batch goes on from a case that raised and
  keeps only a line of it in its result;
* a SLURM task that raised, and its cases' failed attempts
  (:mod:`~autoware_carla_scenario.slurm.worker`), in the batch's directory;
* anything else ``scenario`` raises before it exits.

A refusal of the configuration (a bad value, a scenario the static check
refuses) is the user's to fix, not a crash, and is not reported.

A **native crash** (a ``SIGSEGV`` in the CARLA client, an abort) ends the
process before Python can write anything.  So, once the run's output
directory is known, the report is prepared ahead: ``crash_reports/
native-<time>-<host>-<pid>/`` holds ``context.json``, ``config.yaml`` and
``repro.sh`` from the start, and :mod:`faulthandler` writes the Python stack
of every thread to its ``faulthandler.log`` if the process dies of a fatal
signal.  The directory is removed when the run ends normally; one left with
an empty ``faulthandler.log`` is the trace of a process killed without a
chance to write (``SIGKILL``, the OOM killer).

Sending: only with ``SCENARIO_CRASH_REPORT_DSN`` set (:data:`DSN_ENV`) is
every report also sent to that project, its files as attachments.  The Sentry
SDK's own ``SENTRY_DSN`` and ``SENTRY_SPOTLIGHT`` are ignored: a shell that
sets them for another project sends nothing of this one.  Any server that speaks Sentry's protocol takes it; the one
docs/crash_reports.md recommends is GlitchTip, an open-source (MIT) server
hosted by the user.  Without a DSN nothing leaves the machine.  The event
holds local variables and the config, so set it only for a project you trust
with them.

Environment variables:

* ``SCENARIO_CRASH_REPORT=0`` (or ``false``, ``no``, ``off``) turns all of
  this off;
* ``SCENARIO_CRASH_REPORT_DIR`` names the directory reports go to before a
  run's output directory is known (``outputs/crash_reports`` otherwise), and
  prepares native-crash reports there from the start;
* ``SCENARIO_CRASH_REPORT_ITEMS`` and ``SCENARIO_CRASH_REPORT_SEND_ITEMS``
  choose what a report holds and what of it is sent (:data:`ITEMS`), and
  ``SCENARIO_CRASH_REPORT_MAX_FILE_SIZE``, ``SCENARIO_CRASH_REPORT_MAX_REPORTS``
  and ``SCENARIO_CRASH_REPORT_LOG_LINES`` bound its size
  (:class:`Settings`, :func:`read_settings`).

Credentials: a URL's userinfo (``https://oauth2:TOKEN@host/...``, a map
source's) is redacted (:func:`~.maps.source.redacted_url`) in everything a
report writes or sends -- ``context.json``, ``config.yaml``, ``repro.sh``,
``log.txt``, ``traceback.txt`` and every string of the event -- so
``repro.sh`` says when it holds a redacted URL, whose credentials are to be
put back before it runs (#2460).  A value whose key is named like a secret
(a lowercased name holding ``token``, ``password``, ``passwd``, ``secret`` or
``credential`` -- ``tokens``, ``max_tokens``, ``secretary`` too -- or one of
the exact names of ``_DENYLIST``) is ``[Filtered]``: a local, a field of a
breadcrumb's data, of the contexts or of a dict nested in any of them, such
a pair in the ``repr()`` text the SDK writes for what it does not walk, and
such a key of ``config.yaml`` -- written and sent alike -- and, in the sent
``context.json`` and ``repro.sh`` only, such an argument or override
(``db.password=``, ``+api_token=``; :func:`_scrubbed_context`), and in the
breadcrumbs' messages, the exceptions' messages and the sent ``log.txt``
and ``traceback.txt``, such a ``name=value`` or
``name: value`` (:func:`_scrub_log_text`): the files written keep them, to run the case again (:func:`_scrub_dict`,
:func:`_scrub_text`, :func:`_scrubbed_config_yaml`, :func:`_locals_option`,
#2725).
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import faulthandler
import functools
import inspect
import json
import logging
import os
import platform
import re
import shlex
import shutil
import socket
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import sentry_sdk
import yaml
from sentry_sdk.consts import ClientConstructor
from sentry_sdk.envelope import Envelope, Item
from sentry_sdk.integrations.argv import ArgvIntegration
from sentry_sdk.integrations.dedupe import DedupeIntegration
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.integrations.modules import ModulesIntegration
from sentry_sdk.transport import HttpTransport, Transport

from .atomic_file import write_bytes_atomically
from .config_flags import FALSE_TEXT

# The settings, their environment variables and parsers, the size cut and a
# file's safe name are the checked crash_report_settings's (#2354), which
# this module re-exports.
from .crash_report_settings import _ENV_PATTERNS as _ENV_PATTERNS
from .crash_report_settings import _SIZE_UNITS as _SIZE_UNITS
from .crash_report_settings import CRASH_REPORT_DIR_ENV as CRASH_REPORT_DIR_ENV
from .crash_report_settings import CRASH_REPORT_ENV as CRASH_REPORT_ENV
from .crash_report_settings import DSN_ENV as DSN_ENV
from .crash_report_settings import ITEMS as ITEMS
from .crash_report_settings import ITEMS_ENV as ITEMS_ENV
from .crash_report_settings import LOG_LINES_ENV as LOG_LINES_ENV
from .crash_report_settings import MAX_FILE_SIZE_ENV as MAX_FILE_SIZE_ENV
from .crash_report_settings import MAX_REPORTS_ENV as MAX_REPORTS_ENV
from .crash_report_settings import SEND_ITEMS_ENV as SEND_ITEMS_ENV
from .crash_report_settings import Settings as Settings
from .crash_report_settings import _parse_count as _parse_count
from .crash_report_settings import _parse_items as _parse_items
from .crash_report_settings import _parse_size as _parse_size
from .crash_report_settings import _safe_name as _safe_name
from .crash_report_settings import _shown as _shown
from .crash_report_settings import _truncate as _truncate
from .crash_report_settings import (
    pin_map_source,
    repro_command,
    repro_environment,
    repro_script,
)
from .crash_report_scrub import _ARGUMENT as _ARGUMENT
from .crash_report_scrub import _DENYLIST as _DENYLIST
from .crash_report_scrub import _DENYLIST_PARTS as _DENYLIST_PARTS
from .crash_report_scrub import _FILTERED as _FILTERED
from .crash_report_scrub import _glued_filtered as _glued_filtered
from .crash_report_scrub import _is_word as _is_word
from .crash_report_scrub import _key_named_like_a_secret as _key_named_like_a_secret
from .crash_report_scrub import _log_assignments as _log_assignments
from .crash_report_scrub import _LOG_NAME as _LOG_NAME
from .crash_report_scrub import _LOG_NAME_FIRST as _LOG_NAME_FIRST
from .crash_report_scrub import _log_name_is_secret as _log_name_is_secret
from .crash_report_scrub import _LOG_NAME_NOT_AFTER as _LOG_NAME_NOT_AFTER
from .crash_report_scrub import _LOG_NAME_PUNCTUATION as _LOG_NAME_PUNCTUATION
from .crash_report_scrub import _LONGEST_DENYLISTED as _LONGEST_DENYLISTED
from .crash_report_scrub import _name_is_secret as _name_is_secret
from .crash_report_scrub import _NEXT_ASSIGN as _NEXT_ASSIGN
from .crash_report_scrub import _OPENING as _OPENING
from .crash_report_scrub import _removed_after_filtered as _removed_after_filtered
from .crash_report_scrub import _REPR_NAME as _REPR_NAME
from .crash_report_scrub import _scrub_argument as _scrub_argument
from .crash_report_scrub import _scrub_log_text as _scrub_log_text
from .crash_report_scrub import _scrub_text as _scrub_text
from .crash_report_scrub import _STRING_PREFIXES as _STRING_PREFIXES
from .crash_report_scrub import _string_prefix_length as _string_prefix_length
from .crash_report_scrub import _value_end as _value_end
from .maps.source import redacted_url
from .slurm.settings import snapshot_environment

__all__ = [
    "CAPTURED_LOGGERS",
    "CRASH_REPORTS_DIRNAME",
    "CRASH_REPORT_DIR_ENV",
    "CRASH_REPORT_ENV",
    "DSN_ENV",
    "ITEMS",
    "Settings",
    "capture",
    "enabled",
    "install",
    "installed",
    "note_run",
    "read_settings",
    "reporting",
    "run_context",
    "set_output_dir",
    "uninstall",
    "wants",
]

logger = logging.getLogger(__name__)

#: The directory, in a run's output directory, its reports go to.
CRASH_REPORTS_DIRNAME = "crash_reports"
#: Loggers whose records with an exception attached at ``WARNING`` or above
#: are captured: the queue's failed attempts, which it retries or (in a
#: batch) turns into a failed result.
CAPTURED_LOGGERS: tuple[str, ...] = ("autoware_carla_scenario.scenario_queue",)

#: The attribute marking an exception reported (:func:`capture`).
_REPORTED = "_autoware_carla_scenario_crash_reported"
#: Where reports go when nothing else says.
_DEFAULT_REPORT_DIR = Path("outputs") / CRASH_REPORTS_DIRNAME
#: Each item's file of a report.
_ITEM_FILES = {"config.yaml": "config", "log.txt": "log", "repro.sh": "repro"}
#: The files a report attaches whole and cuts keeping their end, where the
#: error is: as written (:meth:`_Reporter.write_envelope`) and, scrubbed
#: first, as sent (:func:`_sent_log_text`, #3945).
_END_KEPT_FILES = ("log.txt", "traceback.txt")


def read_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """The crash reports' :class:`Settings` from the environment (*environ*,
    ``os.environ`` when ``None``).

    A variable that cannot be read is warned about and its default kept: a
    crash report never stops a run.
    """
    env = os.environ if environ is None else environ
    values: dict[str, Any] = {}

    def read(name: str, field_name: str, parse: Any) -> None:
        text = env.get(name)
        if text is None or not text.strip():
            return
        try:
            values[field_name] = parse(name, text)
        except ValueError as exc:
            logger.warning("%s; using the default", exc)
        except ArithmeticError as exc:
            # A parser's arithmetic on an out-of-range value (an overflow)
            # is a value that cannot be read too, whatever the setting
            # (#3766).
            logger.warning(
                "%s: %s cannot be read (%s); using the default",
                name,
                _shown(text),
                exc,
            )

    read(ITEMS_ENV, "items", _parse_items)
    read(SEND_ITEMS_ENV, "send_items", _parse_items)
    read(MAX_FILE_SIZE_ENV, "max_file_size", _parse_size)
    read(
        MAX_REPORTS_ENV,
        "max_reports",
        lambda n, t: _parse_count(n, t, zero_is_none=True),
    )
    read(
        LOG_LINES_ENV,
        "log_lines",
        lambda n, t: _parse_count(n, t, zero_is_none=False),
    )
    settings = dataclasses.replace(Settings(), **values)
    # What is sent is what reports hold unless said, and never more.
    send = values.get("send_items", settings.items)
    return dataclasses.replace(settings, send_items=send & settings.items)


def enabled() -> bool:
    """Whether crash reports are on (:data:`CRASH_REPORT_ENV`)."""
    return os.environ.get(CRASH_REPORT_ENV, "").strip().lower() not in FALSE_TEXT


@functools.cache
def _package_version() -> str:
    try:
        from importlib.metadata import version  # noqa: PLC0415

        return version("autoware-carla-scenario")
    except Exception:  # noqa: BLE001 - a source checkout without metadata
        return "unknown"


@functools.cache
def _platform() -> str:
    return platform.platform()


def _kept_environment() -> dict[str, str]:
    """The variables of the environment a report keeps (:data:`_ENV_PATTERNS`),
    read as the reporter is installed (:func:`install`), before the framework
    sets any of its own (#2460)."""
    return snapshot_environment(_ENV_PATTERNS)


def _redacted(value: Any) -> Any:
    """*value* -- a string, or a list, tuple or dict of them, nested -- with
    the credentials of every URL in it redacted (:func:`redacted_url`): what
    a report writes or sends (#2460)."""
    if isinstance(value, str):
        return redacted_url(value)
    if isinstance(value, (list, tuple)):
        return [_redacted(v) for v in value]
    if isinstance(value, dict):
        return {_redacted(k): _redacted(v) for k, v in value.items()}
    return value


#: How deep :func:`_scrub_dict` goes into nested dicts and lists: deeper than
#: the SDK serializes a local (``MAX_DATABAG_DEPTH``, 5), below which it
#: writes a value's ``repr()`` -- what :func:`_scrub_text` filters.
_SCRUB_DEPTH = 10


def _named_like_a_secret(key: object) -> bool:
    """Whether a dict key *key* is named like a secret: a string whose
    lowercased name is one of :data:`_DENYLIST`, or holds one of
    :data:`_DENYLIST_PARTS` (:func:`_name_is_secret`)."""
    return isinstance(key, str) and _name_is_secret(key)


def _scrubbed_arguments(values: Any) -> Any:
    """*values*, a list of arguments or overrides, each through
    :func:`_scrub_argument`, for the event, whose scrub reads them after
    (``last=False``); anything else as it is."""
    if isinstance(values, list):
        return [
            _scrub_argument(v, last=False) if isinstance(v, str) else v for v in values
        ]
    return values


def _scrubbed_context(context: Mapping[str, Any]) -> dict[str, Any]:
    """``context.json`` *context*, as it is sent: the command line, the
    command of ``repro.sh`` and the overrides with every secret-named value
    ``[Filtered]`` (:func:`_scrub_argument`), and ``repro_filtered`` set when
    one was.  The file written keeps them, to run the case again (#2725)."""
    sent = dict(context)
    changed = False
    for name in ("argv", "repro", "overrides"):
        values = context.get(name)
        if isinstance(values, list):
            scrubbed = [_scrub_argument(v) if isinstance(v, str) else v for v in values]
            changed = changed or scrubbed != values
            sent[name] = scrubbed
    if changed:
        sent["repro_filtered"] = True
    return sent


#: How a string value sentry-sdk wrote as a ``repr()`` starts: every frame
#: local is one (its serializer's ``should_repr_strings``), a ``str``'s
#: ``'...'``, a ``bytes``' ``b'...'`` or a ``bytearray``'s
#: ``bytearray(b'...')``.
_LITERAL_START = re.compile(r"""(?:bytearray\()?[bBuU]?(['"])""")

#: What sentry-sdk ends a string it cut short with.
_CUT = "..."

#: The longest escape a cut can split (``\U0001f600``), plus one.
_LONGEST_ESCAPE = 10

#: What a cut leaves of an escape it split: a strict prefix of the
#: ``\xhh``, ``\uhhhh`` or ``\Uhhhhhhhh`` a ``repr()`` writes, or a lone
#: ``\``.  Only that is dropped to close a cut ``repr()`` again.
_SPLIT_ESCAPE = re.compile(r"\\(?:x[0-9a-fA-F]?|u[0-9a-fA-F]{0,3}|U[0-9a-fA-F]{0,7})?")

#: The longest text read back as a ``repr()`` (:func:`_literal_value`):
#: parsing costs memory, and a longer one is scrubbed as it is.
_LITERAL_LIMIT = 100_000


def _literal_value(text: str) -> str | bytes | bytearray | None:
    """The ``str``, ``bytes`` or ``bytearray`` whose ``repr()`` *text* is
    exactly; ``None`` for any other text -- a literal with more after it
    (``'x' # password=...``, which the parser takes) among them, and one
    longer than :data:`_LITERAL_LIMIT`.  Nothing is run: only a string
    literal, or ``bytearray(...)`` of a bytes literal, is read.

    Quietly: the parser's warning for an invalid escape (``'C:\\data'``, a
    ``SyntaxWarning``, a ``DeprecationWarning`` before Python 3.12) is not
    shown (#3105).  Such a text is never a ``repr()``, so the result is the
    same either way."""
    if len(text) > _LITERAL_LIMIT or not text.endswith(("'", '"', ")")):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            node = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    value: str | bytes | bytearray | None = None
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        value = node.value
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "bytearray"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, bytes)
    ):
        value = bytearray(node.args[0].value)
    # All of the text, and nothing but the literal (no comment after it).
    return value if value is not None and repr(value) == text else None


def _decoded_literal(text: str) -> tuple[str | bytes | bytearray | None, bool]:
    """The value *text*, a ``repr()`` sentry-sdk wrote (:data:`_LITERAL_START`),
    is of, and whether sentry-sdk cut it short (:data:`_CUT`, closed again
    here, the escape it split dropped); ``(None, False)`` if it is none."""
    value = _literal_value(text)
    if value is not None or not text.endswith(_CUT):
        return value, False
    match = _LITERAL_START.match(text)
    if match is None:
        return None, False
    closing = match.group(1) + (")" if text.startswith("bytearray(") else "")
    body = text[: -len(_CUT)]
    # Closed already: what this scrub writes for a cut value.
    value = _literal_value(body)
    if value is not None:
        return value, True
    for cut in range(_LONGEST_ESCAPE):
        if cut > len(body) - match.end():
            break
        if cut and _SPLIT_ESCAPE.fullmatch(body, len(body) - cut) is None:
            continue
        value = _literal_value(body[: len(body) - cut] + closing)
        if value is not None:
            return value, True
    return None, False


def _scrub_string(text: str, last: bool = True) -> str:
    """*text*, a string value of an event, scrubbed as the log is
    (:func:`_scrub_log_text`): its ``repr()`` pairs and its lines'
    ``name=value`` and ``name: value`` named like a secret filtered, an
    unquoted override, ``db.password=correct horse battery``, which Hydra
    takes, whole (#2937).

    A frame local arrives as its ``repr()`` (:data:`_LITERAL_START`): that is
    read back to the ``str``, ``bytes`` or ``bytearray`` it is of, scrubbed
    -- its lines are real lines, its quotes no override's -- and written as
    its ``repr()`` again, cut short if it was.  One left unclosed, as an
    argument's filter leaves one it cut short (#3102), is read as if closed,
    then scrubbed as one that cannot be read back is
    (:func:`_scrub_unread_literal`).

    *last* is false for a text scrubbed again after
    (:func:`~autoware_carla_scenario.crash_report_scrub._scrub_log_text`)."""
    match = _LITERAL_START.match(text)
    if match is None:
        return _scrub_log_text(text, last=last)
    value, cut = _decoded_literal(text)
    if value is None and not text.endswith(_CUT):
        # One an argument's filter cut short (#3102): read as if closed,
        # then as it is, so that it loses no less than it did whole.
        closer = match.group(1) + (")" if text.startswith("bytearray(") else "")
        closed = _scrub_literal(text + closer, closer)
        return _scrub_unread_literal(closed[: len(closed) - len(closer)], last)
    return _scrub_decoded_literal(text, "", value, cut, last)


def _scrub_literal(text: str, closer: str, last: bool = True) -> str:
    """*text*, a literal's ``repr()`` (ending in *closer* when that was
    added to close it), scrubbed as what it stands for where it reads back
    whole; *last* as :func:`_scrub_string` takes it."""
    value, cut = _decoded_literal(text)
    return _scrub_decoded_literal(text, closer, value, cut, last)


def _scrub_decoded_literal(
    text: str,
    closer: str,
    value: str | bytes | bytearray | None,
    cut: bool,
    last: bool,
) -> str:
    """:func:`_scrub_literal` of *text* read back already
    (:func:`_decoded_literal`) to *value*, cut short if *cut*: so that it is
    read once (#3105)."""
    if value is None:
        return text if closer else _scrub_unread_literal(text, last)
    plain = (
        value
        if isinstance(value, str)
        else bytes(value).decode("ascii", "surrogateescape")
    )
    if not _accounts_for(text, _written(value, plain), cut):
        # Not all of the text was read back: scrubbed as it is.
        return text if closer else _scrub_log_text(text, last=last)
    # Not continued, nor more than before #3088, when scrubbed again after
    # (#3105): that scrub is then never short of what it was.
    scrubbed = _scrub_log_text(plain, continued=not closer, last=last and not closer)
    if scrubbed == plain:
        return text
    return _written(value, scrubbed) + (_CUT if cut else "")


def _scrub_unread_literal(text: str, last: bool = True) -> str:
    """*text*, a literal's ``repr()`` that cannot be read back, scrubbed as
    it is, then with its escaped line breaks and tabs as what they stand
    for (when it holds none itself), one pass on the other's output; *last*
    as :func:`_scrub_string` takes it."""
    # Read again after unless it holds a line break (#3088).
    scrubbed = _scrub_log_text(text, last=last and "\n" in text)
    if "\n" in text:
        return scrubbed
    plain = scrubbed.replace("\\n", "\n")
    tabs = "\t" not in plain
    if tabs:
        plain = plain.replace("\\t", "\t")
    scrubbed = _scrub_log_text(plain, last=last)
    if tabs:
        scrubbed = scrubbed.replace("\t", "\\t")
    return scrubbed.replace("\n", "\\n")


def _accounts_for(text: str, written: str, cut: bool) -> bool:
    """Whether *written*, the ``repr()`` of what *text* was read back to, is
    all of *text*: the same text, or, cut short, *text* up to its
    :data:`_CUT` but for the escape the cut split (:func:`_decoded_literal`)."""
    if not cut:
        return written == text
    if text == written + _CUT:
        return True
    closing = 2 if written.startswith("bytearray(") else 1
    kept = written[:-closing]
    body = text[: -len(_CUT)]
    if not body.startswith(kept):
        return False
    return len(body) == len(kept) or (
        _SPLIT_ESCAPE.fullmatch(body, len(kept)) is not None
    )


def _written(value: str | bytes | bytearray, text: str) -> str:
    """The ``repr()`` of *text* as the type of *value*: a ``str``, or a
    ``bytes`` or ``bytearray`` of *text* in ASCII, its other bytes as the
    surrogates they were read back to: no word character, so a name after
    one keeps its boundary (``b'\\xe9password=...'``)."""
    if isinstance(value, str):
        return repr(text)
    if isinstance(value, bytearray):
        return repr(bytearray(text.encode("ascii", "surrogateescape")))
    return repr(text.encode("ascii", "surrogateescape"))


def _scrub_dict(
    d: object,
    depth: int | None = _SCRUB_DEPTH,
    again: tuple[str, ...] = (),
    last: bool = True,
) -> None:
    """Filter, in place, *d*'s values whose key is named like a secret
    (:func:`_named_like_a_secret`), and those of the dicts nested in it -- as
    values, or in lists and tuples -- down to *depth* levels (``None``: at
    any depth, each container once); and the pairs named like a secret in
    its string values (:func:`_scrub_string`).  On an event already
    serialized, so a filtered value is the text ``[Filtered]``, as the SDK's
    own scrubber writes it (#2725).  Walked without recursion, so a config
    nested however deep is filtered throughout (#3214).

    *again* names keys of *d* whose value the caller scrubs again after: a
    string, or every string nested in it however deep (lists, tuples and
    dicts alike), is scrubbed with ``last=False`` (:func:`_scrub_string`),
    so that the caller's last scrub reads what it read before #3088.
    With *last* false, every string of *d* is: the scrub before #3088.

    A container reached twice is scrubbed twice (once per key with *depth*,
    once with ``None``): a serialized event shares none, so the strings
    under a key of *again* are never also reached from another key."""
    seen: set[int] = set()
    # (node, levels left, whether its strings are scrubbed again after)
    stack: list[tuple[object, int | None, bool]] = [(d, depth, not last)]
    while stack:
        node, left, read_again = stack.pop()
        if left is not None and left <= 0:
            continue
        if not isinstance(node, (list, tuple, dict)):
            continue
        if left is None:
            if id(node) in seen:
                continue
            seen.add(id(node))
        below = None if left is None else left - 1
        if isinstance(node, list):
            for i, v in enumerate(node):
                if isinstance(v, str):
                    node[i] = _scrub_string(v, last=not read_again)
                else:
                    stack.append((v, below, read_again))
        elif isinstance(node, tuple):
            stack.extend((v, below, read_again) for v in node)
        else:
            for k in list(node):
                v = node[k]
                value_read_again = read_again or (node is d and k in again)
                if _named_like_a_secret(k):
                    node[k] = _FILTERED
                elif isinstance(v, str):
                    node[k] = _scrub_string(v, last=not value_read_again)
                else:
                    stack.append((v, below, value_read_again))


def _scrubbed_config_yaml(text: str) -> str:
    """The composed config *text* (YAML) with every value whose key is named
    like a secret ``[Filtered]`` (:func:`_scrub_dict`), at any depth
    (#3214); *text* itself when it holds none.  A config that is no
    YAML mapping has its ``name: value`` lines filtered instead (#2725)."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        data = None
    if not isinstance(data, dict):
        return _YAML_PAIR.sub(
            lambda m: m.group(0)
            if not _named_like_a_secret(m.group(2))
            else m.group(1) + repr(_FILTERED),
            text,
        )
    scrubbed = copy.deepcopy(data)
    _scrub_dict(scrubbed, depth=None, last=False)
    if scrubbed == data:
        return text
    return yaml.safe_dump(scrubbed, sort_keys=False, allow_unicode=True)


def _sent_config_yaml(text: str, limit: int | None) -> bytes:
    """``config.yaml`` as a report sends it: the composed config *text*
    scrubbed (:func:`_scrubbed_config_yaml`), the credentials of its URLs
    redacted, cut to *limit* -- all as before #3088 -- and then, as text,
    what the new pass filters on each of its lines ``[Filtered]``
    (:func:`~.crash_report_scrub._glued_filtered`), cut again should that
    make it longer.  So it is what was sent before #3088 with spans of it
    replaced, however the YAML is written: never read or written anew
    (#3088)."""
    before = _truncate(redacted_url(_scrubbed_config_yaml(text)).encode(), limit)
    after = _glued_filtered(before.decode("utf-8", "surrogateescape"))
    return _truncate(after.encode("utf-8", "surrogateescape"), limit)


#: A ``name: value`` line of YAML, the value on the line.
_YAML_PAIR = re.compile(
    r"""^([ \t]*(?:-[ \t]+)?['"]?([^\s:'"#][^:'"]*?)['"]?[ \t]*:[ \t]+)\S.*$""",
    re.MULTILINE,
)


def _sent_log_text(data: bytes, limit: int | None) -> bytes:
    """``log.txt`` or ``traceback.txt`` as a report sends it: *data*, the
    whole file, with every secret-named pair filtered
    (:func:`_scrub_log_text`, #2725, #2939), then cut to *limit* keeping its
    end.  Cut first, the file could start in the
    middle of a secret value whose name, or a quoted key's opening line, was
    cut off, which the scrub could then no longer find (#3945)."""
    text = _scrub_log_text(data.decode("utf-8", "replace"))
    return _truncate(text.encode(), limit, keep_end=True)


def _scrub_frames(stacktrace: object) -> None:
    if isinstance(stacktrace, dict):
        for frame in stacktrace.get("frames") or ():
            if isinstance(frame, dict):
                _scrub_dict(frame.get("vars"))


def _keys_of(d: object, kinds: dict[str, type | tuple[type, ...]]) -> tuple[str, ...]:
    """The keys of *kinds* whose value in *d*, a dict, is of their kind."""
    if not isinstance(d, dict):
        return ()
    return tuple(key for key, kind in kinds.items() if isinstance(d.get(key), kind))


def _scrub_event(event: Any) -> None:
    """What sentry-sdk's default ``EventScrubber.scrub_event`` filters: the
    request (and its headers, cookies, data), the extra data, the user, the
    breadcrumbs' data, the frames' local variables and the spans' data --
    and the contexts (the run's), which it does not (#2725)."""
    if not isinstance(event, dict):
        return
    # The values scrubbed again below are scrubbed first as before #3088
    # only, so that the last scrub reads what it read before (_scrub_dict).
    request = event.get("request")
    parts = ("headers", "cookies", "data")
    container = (dict, list, tuple)
    _scrub_dict(request, again=_keys_of(request, {part: container for part in parts}))
    if isinstance(request, dict):
        for part in parts:
            _scrub_dict(request.get(part))
    extra = event.get("extra")
    record_message = extra.get("message") if isinstance(extra, dict) else None
    _scrub_dict(extra, again=_keys_of(extra, {"sys.argv": list, "message": str}))
    if isinstance(extra, dict) and isinstance(extra.get("sys.argv"), list):
        # Each argument whole, as context.json sends it: the dict scrub
        # filtered only the first word of `db.password=correct horse` (#2937),
        # and a secret in a dict-valued override only to its line's end; then
        # as the log is again, for what that filter cut short (#3102).
        extra["sys.argv"] = [
            _scrub_string(_scrub_argument(a, last=False)) if isinstance(a, str) else a
            for a in extra["sys.argv"]
        ]
    if isinstance(extra, dict) and isinstance(extra.get("message"), str):
        # The message of a captured log record, scrubbed as the log is; and
        # what the log's scrub of it takes out after a [Filtered] that this
        # one, reading the extra data's, keeps, taken out too: only
        # characters next to a [Filtered], so that it sends nothing more
        # (#4033).
        scrubbed = _scrub_log_text(extra["message"])
        if isinstance(record_message, str) and _FILTERED in scrubbed:
            scrubbed = _removed_after_filtered(
                scrubbed, _scrub_log_text(record_message)
            )
        extra["message"] = scrubbed
    _scrub_dict(event.get("user"))
    _scrub_dict(event.get("contexts"))
    crumbs = event.get("breadcrumbs")
    if isinstance(crumbs, dict):
        crumbs = crumbs.get("values")
    for crumb in crumbs or ():
        if isinstance(crumb, dict):
            _scrub_dict(crumb.get("data"))
            message = crumb.get("message")
            if isinstance(message, str):
                crumb["message"] = _scrub_log_text(message)
    for section in ("exception", "threads"):
        found: Any = event.get(section)
        values: Any = found.get("values") if isinstance(found, dict) else None
        for value in values or ():
            if isinstance(value, dict):
                _scrub_frames(value.get("stacktrace"))
                # The exception's message, as traceback.txt's (#2939).
                if isinstance(value.get("value"), str):
                    value["value"] = _scrub_log_text(value["value"])
    _scrub_frames(event.get("stacktrace"))
    for span in event.get("spans") or ():
        if isinstance(span, dict):
            _scrub_dict(span.get("data"))


def _redact_event(event: Any, _hint: Any) -> Any:
    """``before_send``: the event, as written and sent, with every URL's
    credentials redacted -- the frames' local variables, the command line
    (``ArgvIntegration``), the run's context, the breadcrumbs -- and what is
    named like a secret filtered (:func:`_scrub_event`): the frames' local
    variables, the breadcrumbs' data, the extra data, the user, the
    contexts, the dicts nested in them and the secret-named pairs of their
    ``repr()`` texts (:func:`_scrub_text`).  It runs once, before the event is written (event.json)
    and before what of it is sent is chosen (:func:`_for_sending`), so both
    are scrubbed.  The SDK
    scrubs those itself only when not given ``data_collection``
    (:func:`_locals_option`), and refuses a scrubber of its own with it."""
    _scrub_event(event)
    return _redacted(event)


def _without_output_dirs(argv: list[str]) -> list[str]:
    """*argv* without its ``hydra.run.dir=`` / ``hydra.sweep.dir=``
    overrides, as a batch splits them off (``examples.argv.
    _split_batch_output_dir()``): the batch's directory, which a batch run
    again would refuse, being no longer empty (#2460).  *argv* as it is
    when that cannot be imported."""
    try:
        from .examples.argv import _split_batch_output_dir  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - a report must never end the run
        logger.debug("Cannot import examples.argv", exc_info=True)
        return list(argv)
    return _split_batch_output_dir(list(argv), multirun=False)[1]


def _environment_pin(scenario: Any) -> dict[str, Any] | None:
    """What :func:`~.environment.capture` says of the environment, in
    brief: the id of its lock, and the framework's and the scenario's
    package -- version, how it was installed, and the commit and
    uncommitted changes of a checkout (#2460).  A run that raised writes no
    lock; a report says this much of it.  ``None`` when it cannot be read:
    the report is written all the same."""
    try:
        from . import environment  # noqa: PLC0415

        env = environment.capture()

        def brief(package: dict[str, Any] | None) -> dict[str, Any] | None:
            if package is None:
                return None
            record: dict[str, Any] = {
                "name": package.get("name"),
                "version": package.get("version"),
            }
            source = package.get("source")
            if isinstance(source, dict):
                for key in ("kind", "commit", "dirty", "requested"):
                    if key in source:
                        record[key] = source[key]
            return record

        return {
            "id": env.id,
            "framework": brief(env.by_name.get(environment.FRAMEWORK)),
            "scenario": brief(env.scenario_package(scenario)),
        }
    except Exception:  # noqa: BLE001 - a report must never end the run
        logger.debug("Cannot capture the environment", exc_info=True)
        return None


def _timestamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


@dataclass
class _RunContext:
    """What a report says about the run it comes from."""

    #: Where its reports go.
    report_dir: Path
    #: The run's output directory, when it has one.
    output_dir: Path | None = None
    #: Its Hydra overrides (a ``--multirun`` case's own), when it has them.
    overrides: list[str] | None = None
    #: Its composed config, as YAML.
    config_yaml: str | None = None
    #: The ``map.source`` the run read its map from (:func:`note_run`).
    map_source: str | None = None
    #: The commit :attr:`map_source` resolved to.
    map_commit: str | None = None
    #: :attr:`map_source` pinned to :attr:`map_commit`, when its ref is not
    #: that commit (a branch, a tag): what ``repro.sh`` of a case reads.
    map_pinned: str | None = None
    #: A stand-in for the scenario the run built (:func:`note_run`), for the
    #: environment pin of its package: an instance of a class of the same
    #: module, not the scenario, which the context would keep alive.
    scenario: Any = None

    def carried(self, report_dir: Path, **fields: Any) -> _RunContext:
        """A context in *report_dir* with *fields*, keeping what
        :func:`note_run` noted in this one: the map and the scenario of the
        process's runs, until another run notes its own."""
        return _RunContext(
            report_dir=report_dir,
            map_source=self.map_source,
            map_commit=self.map_commit,
            map_pinned=self.map_pinned,
            scenario=self.scenario,
            **fields,
        )


class _LogBuffer(logging.Handler):
    """Keeps the last *lines* log records, formatted."""

    def __init__(self, lines: int) -> None:
        super().__init__(level=logging.NOTSET)
        self.lines: collections.deque[str] = collections.deque(maxlen=lines)
        self.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:  # noqa: BLE001 - logging must not raise
            self.handleError(record)

    def text(self) -> bytes:
        return ("\n".join(self.lines) + "\n").encode("utf-8", "replace")


class _CaptureHandler(logging.Handler):
    """Captures the exception of a record of :data:`CAPTURED_LOGGERS`."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        exc = record.exc_info[1] if record.exc_info else None
        if isinstance(exc, Exception):
            capture(exc, message=record.getMessage())


class _LocalTransport(Transport):
    """Writes each event, with its attachments, as a report directory, and
    hands it on to Sentry when a DSN is set."""

    def __init__(self, reporter: _Reporter) -> None:
        super().__init__(None)
        self._reporter = reporter
        #: Sends to Sentry: set once the client's options are known.
        self.upstream: Transport | None = None

    def capture_envelope(self, envelope: Envelope) -> None:
        try:
            self._reporter.write_envelope(envelope)
        except Exception:  # noqa: BLE001 - a report must never end the run
            logger.warning("Cannot write the crash report", exc_info=True)
        if self.upstream is None:
            return
        # Never lets the report written above go unnamed: what raises here
        # would be swallowed by the SDK, and capture() return None.
        try:
            self.upstream.capture_envelope(
                _for_sending(envelope, self._reporter.settings)
            )
        except Exception:  # noqa: BLE001 - a report must never end the run
            logger.warning("Cannot send the crash report", exc_info=True)

    def flush(self, timeout: float, callback: Any | None = None) -> None:
        if self.upstream is not None:
            self.upstream.flush(timeout, callback)

    def kill(self) -> None:
        if self.upstream is not None:
            self.upstream.kill()


def _for_sending(envelope: Envelope, settings: Settings) -> Envelope:
    """*envelope* with only what :attr:`Settings.send_items` sends, and
    ``context.json`` and ``repro.sh`` with every secret-named argument's value
    ``[Filtered]`` (:func:`_scrubbed_context`), and ``log.txt`` and
    ``traceback.txt`` with every secret-named pair's and then cut
    (:func:`_sent_log_text`, #2725, #2939, #3945)."""
    left_out = settings.items - settings.send_items
    sent = Envelope(headers=dict(envelope.headers))
    context: dict[str, Any] | None = None
    for item in envelope.items:
        if item.headers.get("filename") == "context.json":
            # Never cut (context_files()): whole JSON.
            context = _scrubbed_context(json.loads(item.get_bytes()))
            if "environment" in left_out:
                context.pop("environment", None)
    for item in envelope.items:
        event = item.get_event()
        if event is not None:
            sent.add_event(_event_for_sending(event, left_out))
            continue
        name = str(item.headers.get("filename") or "")
        if item.type != "attachment" or not name:
            sent.add_item(item)
            continue
        if _ITEM_FILES.get(name) in left_out:
            continue
        data = item.get_bytes()
        if name == "context.json" and context is not None:
            data = json.dumps(context, indent=2).encode()
        elif name in _END_KEPT_FILES:
            # The file written keeps every line whole (#2725); an exception's
            # message can quote a secret-named override too (#2939).
            data = _sent_log_text(data, settings.max_file_size)
        elif name == "repro.sh":
            if context is None:
                continue  # nothing to write it again from: not sent
            # Written again from the filtered context, not filtered line by
            # line: a value of several lines spans several.
            data = _repro_script_of(
                context, repro_environment(context.get("environment") or {})
            )
        sent.add_item(Item(payload=data, headers=dict(item.headers)))
    return sent


def _repro_notes(context: Mapping[str, Any]) -> list[str]:
    """The comment lines of ``repro.sh`` of the report *context*
    (``context.json``) holds: that it holds redacted credentials or filtered
    values, and the
    commit the map was read at."""
    notes: list[str] = []
    if context.get("repro_redacted"):
        notes.append(
            "Credentials in its URLs are redacted (***): put them back before "
            "running it (docs/crash_reports.md)."
        )
    if context.get("repro_filtered"):
        notes.append(
            "Arguments named like a secret are [Filtered]: put their values "
            "back before running it (docs/crash_reports.md)."
        )
    map_info = context.get("map")
    if isinstance(map_info, dict) and map_info.get("commit"):
        source = map_info.get("source")
        commit = map_info.get("commit")
        if map_info.get("pinned"):
            notes.append(
                f"The map's source is pinned to commit {commit}, the one "
                f"{source} resolved to: leave out that map.source= to read "
                "its ref's tip."
            )
        else:
            notes.append(f"The map was read from {source} at commit {commit}.")
    return notes


def _repro_script_of(context: Mapping[str, Any], env: dict[str, str]) -> bytes:
    """``repro.sh`` of the report *context* (``context.json``) holds,
    exporting *env*."""
    return repro_script(
        [str(a) for a in context["argv"]],
        str(context["cwd"]),
        env,
        [str(a) for a in context["repro"]],
        _repro_notes(context),
    )


def _event_for_sending(event: Any, left_out: frozenset[str]) -> Any:
    """*event* without the items *left_out* hold in it (a copy)."""
    event = copy.deepcopy(event)
    if "locals" in left_out:
        for key in ("exception", "threads"):
            for value in (event.get(key) or {}).get("values") or []:
                for frame in (value.get("stacktrace") or {}).get("frames") or []:
                    frame.pop("vars", None)
    if "log" in left_out:
        event.pop("breadcrumbs", None)
    if "packages" in left_out:
        event.pop("modules", None)
    return event


@dataclass
class _NativeReport:
    """The report a native crash would leave (:meth:`_Reporter.arm_native`)."""

    directory: Path
    log: IO[str]
    #: Whether arming it made the directory that holds it: only then is that
    #: removed with it -- a :data:`CRASH_REPORT_DIR_ENV` that did not exist
    #: included -- never one that was there already, whether the user's or
    #: one another process made (#2616).
    made_parent: bool = False
    pid: int = field(default_factory=os.getpid)


class _Reporter:
    """The installed crash reporter (one per process)."""

    def __init__(self, argv: Sequence[str], settings: Settings) -> None:
        self.argv = list(argv)
        self.settings = settings
        self.cwd = Path.cwd()
        self.started = time.time()
        env_dir = os.environ.get(CRASH_REPORT_DIR_ENV)
        self.context = _RunContext(
            report_dir=Path(env_dir) if env_dir else _DEFAULT_REPORT_DIR
        )
        self.log_buffer = _LogBuffer(settings.log_lines)
        self.capture_handler = _CaptureHandler()
        self.lock = threading.Lock()
        #: The report directory of each event written, by event id.
        self.written: dict[str, Path] = {}
        #: How many reports were captured (:attr:`Settings.max_reports`).
        self.count = 0
        self.native: _NativeReport | None = None
        #: The environment a report keeps, as it was when installed: not
        #: what the framework sets later (#2460).
        self.environment = _kept_environment()

    # -- what a report holds -------------------------------------------------

    def repro_command(self) -> list[str]:
        """The command that runs the same case again, as it is (credentials
        and all; :meth:`context_dict` redacts them): a case's overrides with
        its map's source pinned to the commit it resolved to, else the
        process's argv without the batch's directory."""
        overrides = self.context.overrides
        if overrides is None:
            return repro_command(_without_output_dirs(self.argv), None)
        command = repro_command(self.argv, overrides)
        if self.context.map_pinned:
            command = pin_map_source(command, self.context.map_pinned)
        return command

    def context_dict(self) -> dict[str, Any]:
        """``context.json``: every URL's credentials redacted (#2460)."""
        ctx = self.context
        command = self.repro_command()
        repro = [redacted_url(a) for a in command]
        env = self.environment if "environment" in self.settings.items else {}
        exported = repro_environment(env)
        redacted = repro != command or any(
            redacted_url(v) != v for v in exported.values()
        )
        map_info: dict[str, Any] | None = None
        if ctx.map_source and ctx.map_commit:
            map_info = {
                "source": redacted_url(ctx.map_source),
                "commit": ctx.map_commit,
                "pinned": bool(ctx.map_pinned) and ctx.overrides is not None,
            }
        return {
            "argv": [redacted_url(a) for a in self.argv],
            "cwd": str(self.cwd),
            "repro": repro,
            "repro_redacted": redacted,
            "overrides": _redacted(ctx.overrides),
            "map": map_info,
            "output_dir": str(ctx.output_dir) if ctx.output_dir else None,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started)),
            "pid": os.getpid(),
            "autoware_carla_scenario": _package_version(),
            "python": sys.version,
            "executable": sys.executable,
            "platform": _platform(),
            "machine": platform.machine(),
            "environment_pin": _environment_pin(ctx.scenario),
            **(
                {"environment": _redacted(env)}
                if "environment" in self.settings.items
                else {}
            ),
        }

    def context_files(self) -> dict[str, bytes]:
        """The files of a report that say how to run it again.

        Only ``config.yaml`` is cut to :attr:`Settings.max_file_size`:
        ``context.json`` and ``repro.sh`` are small, and cut they would be
        neither JSON nor a script.
        """
        items = self.settings.items
        context = self.context_dict()
        files = {"context.json": json.dumps(context, indent=2).encode()}
        if "repro" in items:
            files["repro.sh"] = _repro_script_of(
                context, repro_environment(context.get("environment") or {})
            )
        if self.context.config_yaml is not None and "config" in items:
            files["config.yaml"] = _sent_config_yaml(
                self.context.config_yaml, self.settings.max_file_size
            )
        return files

    def log_text(self) -> bytes:
        """``log.txt``, whole: cut to :attr:`Settings.max_file_size`, keeping
        its end, as written and as sent (:data:`_END_KEPT_FILES`)."""
        text = redacted_url(self.log_buffer.text().decode("utf-8", "replace"))
        return text.encode("utf-8", "replace")

    def attach_log_buffer(self) -> None:
        """Put :attr:`log_buffer` on the root logger, unless it is there or
        reports hold no log: a ``logging.config.dictConfig()`` (Hydra's, at
        the start of each job) takes the root logger's handlers off."""
        if "log" not in self.settings.items:
            return
        root = logging.getLogger()
        if self.log_buffer not in root.handlers:
            root.addHandler(self.log_buffer)

    # -- writing -------------------------------------------------------------

    def write_envelope(self, envelope: Envelope) -> None:
        event = envelope.get_event()
        if event is None:
            return
        event_id = str(event.get("event_id") or "")
        exc_type = "error"
        values = (event.get("exception") or {}).get("values") or []
        if values:
            exc_type = str(values[-1].get("type") or exc_type)
        directory = self._new_report_dir(
            f"{_timestamp()}-{_safe_name(exc_type)}-{event_id[:8]}"
        )
        _write(directory / "event.json", json.dumps(event, indent=2, default=str))
        for item in envelope.items:
            name = item.headers.get("filename")
            if item.type == "attachment" and name:
                data = item.get_bytes()
                if name in _END_KEPT_FILES:
                    data = _truncate(data, self.settings.max_file_size, keep_end=True)
                _write(directory / _safe_name(str(name)), data)
        self.written[event_id] = directory
        logger.error("Crash report written to %s", directory)

    def _new_report_dir(self, name: str) -> Path:
        base = self.context.report_dir
        directory = base / name
        suffix = 1
        while directory.exists():
            suffix += 1
            directory = base / f"{name}-{suffix}"
        directory.mkdir(parents=True)
        return directory

    # -- native crashes ------------------------------------------------------

    def arm_native(self) -> None:
        """Prepare the report a native crash would leave, in the report
        directory, and point :mod:`faulthandler` at it.  One prepared there
        already has its files rewritten for the context, not made again:
        each case of a batch is one, on a filesystem its tasks share."""
        native = self.native
        if (
            native is not None
            and native.pid == os.getpid()
            and native.directory.parent == self.context.report_dir
        ):
            # Like refresh_native: a write error here (a full disk, the
            # report directory removed during the run), or a ValueError of
            # what cannot be written (#3364), must not replace the case's own
            # exception nor stop a batch (#3361).
            try:
                self._write_native_files(native.directory)
            except (OSError, ValueError):
                logger.warning("Cannot update the native crash report", exc_info=True)
            return
        self.disarm_native()
        # The host too: the tasks of a SLURM batch on several nodes share the
        # batch's directory, and their process ids can collide.
        host = _safe_name(socket.gethostname())
        directory = (
            self.context.report_dir / f"native-{_timestamp()}-{host}-{os.getpid()}"
        )
        made_parent = not directory.parent.exists()
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self._write_native_files(directory)
            log = open(directory / "faulthandler.log", "w")  # noqa: SIM115
        except (OSError, ValueError):
            logger.warning("Cannot prepare the native crash report", exc_info=True)
            faulthandler.enable(all_threads=True)
            # Nothing will disarm it: remove what was made of it, as a
            # normal end would (#3361).
            _remove_native_directory(directory, made_parent)
            return
        faulthandler.enable(file=log, all_threads=True)
        self.native = _NativeReport(directory, log, made_parent)

    def refresh_native(self) -> None:
        """Write the files of the native-crash report prepared for this
        context again, if one is: what it says of the run changed."""
        native = self.native
        if (
            native is not None
            and native.pid == os.getpid()
            and native.directory.parent == self.context.report_dir
        ):
            try:
                self._write_native_files(native.directory)
            except (OSError, ValueError):
                logger.warning("Cannot update the native crash report", exc_info=True)

    def _write_native_files(self, directory: Path) -> None:
        files = self.context_files()
        for name in ("config.yaml", "repro.sh"):
            if name not in files:
                (directory / name).unlink(missing_ok=True)
        # In one rename each: a fatal signal while one is rewritten (each
        # case of a batch) leaves the old file or the new one, whole (#2616).
        for name, data in files.items():
            _write(directory / name, data, atomic=True)

    def disarm_native(self) -> None:
        """Remove the report :meth:`arm_native` prepared, unless a fatal
        signal wrote to it; :mod:`faulthandler` writes to stderr again."""
        native, self.native = self.native, None
        if native is None:
            return
        faulthandler.enable(all_threads=True)
        try:
            native.log.close()
        except OSError:
            pass
        if native.pid != os.getpid():
            # A forked child's copy: the directory is its parent's.
            return
        log_path = native.directory / "faulthandler.log"
        try:
            if log_path.exists() and log_path.stat().st_size > 0:
                return
        except OSError:
            return
        _remove_native_directory(native.directory, native.made_parent)


def _remove_native_directory(directory: Path, made_parent: bool) -> None:
    """Remove a native-crash report's *directory*, and the directory that
    holds it (``crash_reports/``) when arming made it and it is empty."""
    shutil.rmtree(directory, ignore_errors=True)
    if made_parent:
        try:
            directory.parent.rmdir()  # crash_reports/, when empty
        except OSError:
            pass


#: The installed reporter, if any.
_REPORTER: list[_Reporter | None] = [None]


def installed() -> bool:
    """Whether a crash reporter is installed in this process."""
    return _REPORTER[0] is not None


def _locals_option(include: bool) -> dict[str, Any]:
    """The ``sentry_sdk.init()`` option that turns a frame's local variables
    on or off, for the installed SDK (#2429).

    sentry-sdk 2.x takes ``include_local_variables``; 3.x refuses it and
    takes ``data_collection={"stack_frame_variables": ...}`` instead.  3.x
    also collects user identity by default, which 2.x leaves off
    (``send_default_pii``): it is turned off here, as before.

    A local whose name looks like a secret is ``[Filtered]`` either way
    (#2616), and so is such a key of a dict nested in a local, or such a
    pair in the ``repr()`` text the SDK writes for a value it does not walk
    (#2725): a lowercased name holding ``token``, ``password``, ``passwd``,
    ``secret`` or ``credential`` (so ``tokens``, ``max_tokens``,
    ``secretary`` and ``password_file`` too), or one of the exact names of
    ``_DENYLIST`` (``api_key``, ``access_key``, ``private_key``, ``auth``,
    ``session``, ...).  ``before_send`` filters it (:func:`_redact_event`), on either
    path, and the breadcrumbs' data and the extra data too: with
    ``include_local_variables`` the SDK's default ``EventScrubber`` runs
    first, but matches exact top-level names only; given ``data_collection``
    (2.70 and later take it), the SDK installs no scrubber, and ignores one
    given.  Not ``stack_frame_variables``' ``denylist`` mode,
    which filters the locals alone, and every one whose name holds ``key``,
    ``sid`` or ``auth`` (``inside``, ``lane_key``, ``author``).
    """
    if "data_collection" in inspect.signature(ClientConstructor.__init__).parameters:
        return {
            "data_collection": {"stack_frame_variables": include, "user_info": False}
        }
    return {"include_local_variables": include}


def _breadcrumbs_integration() -> LoggingIntegration:
    """The logging integration that makes INFO records and up breadcrumbs,
    and nothing else, for the installed SDK (#2429).

    In sentry-sdk 2.x ``level`` is the breadcrumbs' level.  In 3.x it is
    the level of Sentry Logs, which 3.x sends without being asked, and
    ``breadcrumb_level`` is the breadcrumbs'.
    """
    options: dict[str, Any] = {"level": logging.INFO, "event_level": None}
    if "breadcrumb_level" in inspect.signature(LoggingIntegration.__init__).parameters:
        options = {"level": None, "event_level": None, "breadcrumb_level": logging.INFO}
    return LoggingIntegration(**options)


def install(argv: Sequence[str] | None = None) -> bool:
    """Install the crash reporter for this process.

    Args:
        argv: The command line the process was started with
            (``sys.argv`` when ``None``), before anything takes arguments
            off it: what ``repro.sh`` runs outside a Hydra run.

    Returns:
        Whether it is installed: ``False`` when :func:`enabled` says it is
        off, or when it already is (the reporter installed first stays).
    """
    if not enabled() or installed():
        return False
    settings = read_settings()
    reporter = _Reporter(sys.argv if argv is None else argv, settings)
    dsn = os.environ.get(DSN_ENV) or None
    transport = _LocalTransport(reporter)
    integrations: list[Any] = [DedupeIntegration(), ArgvIntegration()]
    if "log" in settings.items:
        # Log records become breadcrumbs, never events of their own: the
        # framework logs errors it handles.
        integrations.append(_breadcrumbs_integration())
    if "packages" in settings.items:
        integrations.append(ModulesIntegration())
    sentry_sdk.init(
        # Never None: the SDK would read SENTRY_DSN then.
        dsn=dsn or "",
        spotlight=False,
        transport=transport,
        release=os.environ.get("SENTRY_RELEASE")
        or f"autoware-carla-scenario@{_package_version()}",
        default_integrations=False,
        auto_enabling_integrations=False,
        integrations=integrations,
        max_breadcrumbs=200 if "log" in settings.items else 0,
        before_send=_redact_event,
        **_locals_option("locals" in settings.items),
    )
    # Not the breadcrumbs of an earlier reporter in this process.
    for scope in (sentry_sdk.get_global_scope(), sentry_sdk.get_isolation_scope()):
        scope.clear_breadcrumbs()
    if dsn:
        transport.upstream = HttpTransport(sentry_sdk.get_client().options)
    # It sees what reaches the root logger: INFO and up once the CLI's
    # logging.basicConfig() has run, which it does before this (a handler on
    # the root logger first would make basicConfig() do nothing).
    reporter.attach_log_buffer()
    for name in CAPTURED_LOGGERS:
        logging.getLogger(name).addHandler(reporter.capture_handler)
    _REPORTER[0] = reporter
    if os.environ.get(CRASH_REPORT_DIR_ENV):
        reporter.arm_native()
    else:
        faulthandler.enable(all_threads=True)
    return True


def uninstall() -> None:
    """Uninstall the crash reporter: flush what is being sent, remove the
    native-crash report a normal end leaves unused.  Nothing when none is
    installed."""
    reporter = _REPORTER[0]
    if reporter is None:
        return
    _REPORTER[0] = None
    reporter.disarm_native()
    faulthandler.disable()
    logging.getLogger().removeHandler(reporter.log_buffer)
    for name in CAPTURED_LOGGERS:
        logging.getLogger(name).removeHandler(reporter.capture_handler)
    client = sentry_sdk.get_client()
    try:
        client.flush(timeout=5.0)
    finally:
        client.close()


@contextmanager
def reporting(
    argv: Sequence[str] | None = None,
    *,
    ignore: tuple[type[BaseException], ...] = (),
) -> Iterator[None]:
    """Install the crash reporter for the ``with`` block (:func:`install`),
    capture what the block raises (an :class:`Exception`, not ``SystemExit``
    or ``KeyboardInterrupt``, nor one of *ignore*: a refusal the user is to
    fix) and uninstall it when the block ends."""
    if not install(argv):
        yield
        return
    try:
        yield
    except Exception as exc:
        if not isinstance(exc, ignore):
            capture(exc)
        raise
    finally:
        uninstall()


def wants(item: str) -> bool:
    """Whether a reporter is installed and its reports hold *item*
    (:data:`ITEMS`): what a caller need not compute otherwise (the config's
    YAML, for ``config``)."""
    reporter = _REPORTER[0]
    return reporter is not None and item in reporter.settings.items


def set_output_dir(output_dir: Path) -> None:
    """Send the process's reports to ``<output_dir>/crash_reports/`` from now
    on (a batch's), and prepare a native-crash report there.  Nothing when no
    reporter is installed."""
    reporter = _REPORTER[0]
    if reporter is None:
        return
    reporter.context = reporter.context.carried(
        Path(output_dir) / CRASH_REPORTS_DIRNAME
    )
    reporter.attach_log_buffer()
    reporter.arm_native()


@contextmanager
def run_context(
    output_dir: Path,
    *,
    overrides: Sequence[str] | None = None,
    config_yaml: str | None = None,
) -> Iterator[None]:
    """Reports captured in the ``with`` block (:func:`capture`) are a run's:
    in ``<output_dir>/crash_reports/``, with its *overrides* (what
    ``repro.sh`` runs ``scenario`` with) and its composed config
    (*config_yaml*).  A native-crash report is prepared there for the block.
    Nothing when no reporter is installed; the block's caller captures what
    it raises."""
    reporter = _REPORTER[0]
    if reporter is None:
        yield
        return
    previous = reporter.context
    # A native-crash report prepared before (a batch's) is again afterwards.
    rearm = reporter.native is not None
    reporter.context = previous.carried(
        Path(output_dir) / CRASH_REPORTS_DIRNAME,
        output_dir=Path(output_dir),
        overrides=None if overrides is None else [str(o) for o in overrides],
        config_yaml=config_yaml,
    )
    # Again, if a dictConfig() (a Hydra job's) took it off.
    reporter.attach_log_buffer()
    reporter.arm_native()
    try:
        yield
    finally:
        reporter.context = previous
        if rearm and _REPORTER[0] is reporter:
            reporter.attach_log_buffer()
            reporter.arm_native()
        else:
            reporter.disarm_native()


def _scenario_stand_in(scenario: Any) -> Any:
    """An instance of a class of *scenario*'s class's module: all
    :meth:`~.environment.RunEnvironment.scenario_package` reads of it, kept in
    the run's context in its place so that the context does not keep the
    scenario (its world, its actors, its records) alive after its run."""
    cls = type(scenario)
    return type(cls.__name__, (), {"__module__": cls.__module__})()


def note_run(*, map_paths: Any = None, scenario: Any = None) -> None:
    """Note in the run's context what reports of it say of its map and its
    scenario, once they are known: the commit ``map.source`` resolved to
    (*map_paths*, :func:`~.maps.config.resolve_map_paths`'s), and the
    scenario built (*scenario*), whose package's commit the environment pin
    names (#2460).  What is not given is kept.  A batch's reports, and its
    cases', keep them.  Nothing when no reporter is installed; never
    raises."""
    reporter = _REPORTER[0]
    if reporter is None:
        return
    ctx = reporter.context
    if scenario is not None:
        ctx.scenario = _scenario_stand_in(scenario)
    try:
        if map_paths is not None:
            resolved = getattr(map_paths, "resolved", None)
            source = getattr(resolved, "source", None)
            commit = getattr(resolved, "commit", "")
            if source is not None and isinstance(commit, str) and commit:
                uri = str(source.uri)
                pinned = None
                if str(getattr(source, "ref", "")).lower() != commit.lower():
                    pinned = str(source.at(commit).uri)
                ctx.map_source, ctx.map_commit, ctx.map_pinned = uri, commit, pinned
            else:
                ctx.map_source = ctx.map_commit = ctx.map_pinned = None
        reporter.refresh_native()
    except Exception:  # noqa: BLE001 - a report must never end the run
        logger.warning("Cannot note the run in its crash reports", exc_info=True)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def capture(exc: BaseException, *, message: str | None = None) -> Path | None:
    """Write a crash report of *exc* (and send it, with a DSN).

    Once per exception: *exc* is not reported again, nor is an exception
    raised from a reported one (``raise ... from``, or while handling it).

    Args:
        exc: What was raised.
        message: What was logged with it, if anything.

    Returns:
        The report's directory, or ``None`` when no reporter is installed,
        *exc* was reported already or the report could not be written.
        Never raises.
    """
    reporter = _REPORTER[0]
    if reporter is None:
        return None
    with reporter.lock:
        # Marked on the exception itself, not kept by id: an id is reused
        # once the exception is gone, and keeping it would keep its frames.
        if any(getattr(e, _REPORTED, False) for e in _exception_chain(exc)):
            return None
        try:
            setattr(exc, _REPORTED, True)
        except (AttributeError, TypeError):
            pass  # an exception without attributes: reported each time
        limit = reporter.settings.max_reports
        if limit is not None and reporter.count >= limit:
            if reporter.count == limit:
                logger.warning(
                    "%d crash reports written: no more from this process (%s)",
                    limit,
                    MAX_REPORTS_ENV,
                )
            reporter.count += 1
            return None
        reporter.count += 1
    try:
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        files = reporter.context_files()
        # Whole: cut as written and as sent (_END_KEPT_FILES).
        files["traceback.txt"] = redacted_url(trace).encode("utf-8", "replace")
        with sentry_sdk.new_scope() as scope:
            for name, data in files.items():
                scope.add_attachment(bytes=data, filename=name)
            if "log" in reporter.settings.items:
                scope.add_attachment(bytes=reporter.log_text, filename="log.txt")
            ctx = reporter.context
            scope.set_context(
                "run",
                {
                    "output_dir": str(ctx.output_dir) if ctx.output_dir else None,
                    # Each argument whole, as context.json sends them (#2937).
                    "overrides": _scrubbed_arguments(_redacted(ctx.overrides)),
                    "repro": shlex.join(
                        _scrub_argument(redacted_url(a), last=False)
                        for a in reporter.repro_command()
                    ),
                },
            )
            if message:
                scope.set_extra("message", message)
            event_id = sentry_sdk.capture_exception(exc)
    except Exception:  # noqa: BLE001 - a report must never end the run
        logger.warning("Cannot capture the crash report", exc_info=True)
        return None
    if event_id is None:
        return None
    return reporter.written.get(event_id)


def _write(path: Path, data: str | bytes, *, atomic: bool = False) -> None:
    if isinstance(data, str):
        data = data.encode("utf-8", "replace")
    if atomic:
        write_bytes_atomically(path, data)
    else:
        path.write_bytes(data)
    if path.name.endswith(".sh"):
        path.chmod(0o755)
