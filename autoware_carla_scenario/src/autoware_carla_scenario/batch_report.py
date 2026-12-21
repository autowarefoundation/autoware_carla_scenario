"""A batch's summary: the table it prints, and ``batch_results.json``.

Free of heavy imports (CARLA, Hydra), so that ``scenario-slurm collect``
(docs/slurm.md) reports a batch that SLURM ran exactly as a batch run in one
process reports itself (``examples/run.py``).  A result is anything with a
:class:`~autoware_carla_scenario.conditions.ScenarioResult`'s attributes
(``rerun_recording`` and ``failure`` optionally: a result without them has no
recording, and says nothing of why it failed).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from .atomic_file import write_text_atomically
from .failure import Failure
from .json_finite import finite_json
from .rerun_report import summary_lines
from .value_text import printable_text

__all__ = [
    "BATCH_RESULTS",
    "is_plain_stem",
    "json_member",
    "print_summary",
    "write_batch_result_json",
]

#: The summary a local batch writes beside its runs' outputs
#: (:func:`write_batch_result_json`), and the one name of it:
#: ``batch_resume`` reads and rewrites it, and ``gate.unrecorded`` reads it.
BATCH_RESULTS = "batch_results.json"


def is_plain_stem(stem: str) -> bool:
    """Whether the string *stem*, a summary entry's ``stem``, is a file stem
    in the batch's directory: non-empty, and naming no other directory (no
    separator, not ``.`` or ``..``).  ``batch_resume`` refuses a summary
    naming any other, and ``gate.unrecorded`` looks for no gate record at
    one."""
    return (
        stem not in ("", ".", "..")
        and "/" not in stem
        and "\\" not in stem
        and "\0" not in stem
    )


def json_member(single: str, depth: int = 0) -> str:
    """The one member of *single*, ``json.dumps({key: value}, indent=2,
    ensure_ascii=False)``, as ``json.dumps(..., indent=2,
    ensure_ascii=False)`` lays it out in an object *depth* levels into the
    document (``0``: the document is the object): the text between its
    braces (``"{\\n"`` and ``"\\n}"``), each line indented two spaces per
    level.

    A document is laid out a member at a time where its values are of mixed
    types: a batch's summary here, a job's ``case_errored.json`` in
    :mod:`~autoware_carla_scenario.gate.errored`.  *single* is made by the
    caller.
    """
    inner = single[2:-2]
    if depth <= 0:
        return inner
    indent = "  " * depth
    return "\n".join(indent + line for line in inner.split("\n"))


# The Protocols' bodies are typed stubs.  Nothing instantiates or calls them.
class _Status(Protocol):
    @property
    def label(self) -> str:
        return ""

    @property
    def satisfied(self) -> bool:
        return False

    @property
    def message(self) -> str:
        return ""


class _Result(Protocol):
    @property
    def passed(self) -> bool:
        return False

    @property
    def message(self) -> str:
        return ""

    @property
    def elapsed_seconds(self) -> float:
        return 0.0

    @property
    def condition_statuses(self) -> Sequence[_Status]:
        return list[_Status]()

    @property
    def rerun_recording(self) -> str | None:
        """Optional: a result without it has no recording (see _recording)."""
        return None

    @property
    def failure(self) -> Failure | None:
        """Optional: a result without it says nothing of why (see _category)."""
        return None

    def to_dict(self) -> dict[str, Any]:
        return dict[str, Any]()


def _recording(result: _Result) -> str | None:
    """The Rerun recording of *result*'s run, if one was made."""
    try:
        recording = result.rerun_recording
    except AttributeError:
        return None
    return None if recording is None else str(recording)


def _failed_recordings(
    results: Sequence[_Result], rerun_errors: Mapping[int, str] | None
) -> dict[int, str]:
    """The *rerun_errors* (index -> why) to report.

    A rerun error is kept only for a result that names a recording; one for
    no recording is dropped.  Otherwise the summary would list a failed
    recording that its count of recordings leaves out (#2819)."""
    failed: dict[int, str] = {}
    if rerun_errors is None:
        return failed
    for i, why in rerun_errors.items():
        if 0 <= i < len(results) and _recording(results[i]) is not None:
            failed[i] = why
    return failed


def _category(result: _Result) -> str | None:
    """Why *result*'s run failed, as ``category`` or ``category: detail``
    (:mod:`autoware_carla_scenario.failure`), if it says."""
    try:
        failure = result.failure
    except (AttributeError, TypeError, ValueError):
        # A result without one, or with one this version cannot read.
        return None
    if failure is None:
        return None
    name = failure.category.name.lower()
    return name if failure.detail is None else f"{name}: {failure.detail}"


def _member(member_json: str) -> str:
    """A member of an entry, laid out at an entry's depth (one level into
    the summary's array): :func:`json_member` of *member_json*."""
    return json_member(member_json, 1)


#: The message of a pending entry (:func:`write_batch_result_json`).
PENDING_MESSAGE = "No result yet (the batch has not run this case)"


def _pending_entry(
    name: str,
    overrides: list[list[str]] | None,
    index: int,
    stems: list[str] | None = None,
) -> str:
    """The entry of case *index*, *name*, which the batch has not run: as
    ``json.dumps`` lays out ``{"scenario": name, "overrides": ...,
    "stem": ..., "passed": None, "message": PENDING_MESSAGE,
    "elapsed_seconds": None, "pending": True}`` at an entry's depth."""
    members = [_member(json.dumps({"scenario": name}, indent=2, ensure_ascii=False))]
    if overrides is not None:
        members.append(
            _member(
                json.dumps(
                    {"overrides": overrides[index]}, indent=2, ensure_ascii=False
                )
            )
        )
    if stems is not None:
        members.append(
            _member(json.dumps({"stem": stems[index]}, indent=2, ensure_ascii=False))
        )
    members.append('    "passed": null')
    members.append(
        _member(json.dumps({"message": PENDING_MESSAGE}, indent=2, ensure_ascii=False))
    )
    members.append('    "elapsed_seconds": null')
    members.append('    "pending": true')
    return "  {\n" + ",\n".join(members) + "\n  }"


def write_batch_result_json(
    names: list[str],
    results: Sequence[_Result],
    output_dir: Path,
    overrides: list[list[str]] | None = None,
    errored: Collection[int] = (),
    rerun_errors: Mapping[int, str] | None = None,
    pending: bool = False,
    stems: list[str] | None = None,
) -> Path:
    """Write a machine-readable JSON summary to *output_dir* and return the path.

    *overrides*, one list per result, are what each case ran with beyond the
    command line's (its sweep case).  A case in *errored* (indices into
    *results*) raised rather than ran, and its entry says so with
    ``"error": true``.  A case in *rerun_errors* (index -> why) has a Rerun
    recording (``rerun_recording``) that failed to convert, and its entry
    says why in ``rerun_error``; one whose result names no recording has
    none to say it of, and its entry no ``rerun_error`` (#2819).

    With *pending*, each name past *results* (a case the batch has not run,
    or never will: it was cut short) is written too, as SLURM's cases without
    an outcome are (``run_results.cases``): ``"passed": null``, ``"pending": true``,
    its *overrides* when they are given.  Without it those names are left
    out.

    *stems*, one per name, are the file stems each case's outputs are named
    by (its result, gate record, coverage file, ...), written as each
    entry's ``stem``, after its *overrides*: a batch resumed into its own
    directory (``--resume-into``) removes the outputs of the cases it runs
    again by them, and those of no other case.

    The file is what ``json.dumps(entries, indent=2, ensure_ascii=False)``
    gives, laid out as text a member at a time, since an entry's values (a
    condition's details) are of any type.  It is strict JSON, as a result's
    own (:meth:`~autoware_carla_scenario.conditions.ScenarioResult.to_json`):
    a float that is not finite anywhere in a result is written as ``null``
    (:func:`~autoware_carla_scenario.json_finite.finite_json`), never as
    ``NaN`` or ``Infinity``, which strict parsers refuse (#2762).  Text is
    written as it reads (``ensure_ascii=False``), but for a lone surrogate (an
    error that names a file whose name is not UTF-8), which no UTF-8 file
    can hold: it is written as its JSON escape (``"\\udce9"``), as a
    result's own file writes it, rather than cost the batch its summary
    (#3482).

    It is replaced in one rename
    (:func:`~autoware_carla_scenario.atomic_file.write_text_atomically`): a
    batch rewrites it as each case ends (``examples/run.py``), and the viewer,
    reading it meanwhile, finds the cases run so far, whole, never half a
    file (#1566).
    """
    failed_recordings = _failed_recordings(results, rerun_errors)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / BATCH_RESULTS
    entries: list[str] = []
    for i, (name, result) in enumerate(zip(names, results)):
        # The entry was the dict merge {"scenario": name, "overrides": ...,
        # **result.to_dict(), "error": True, "rerun_error": ...}.  A key of
        # the result's dict that the entry also sets is written once, as the
        # merge kept it: in its first place, with its last value.
        own: dict[str, str] = {
            "scenario": _member(
                json.dumps({"scenario": name}, indent=2, ensure_ascii=False)
            )
        }
        if overrides is not None:
            own["overrides"] = _member(
                json.dumps({"overrides": overrides[i]}, indent=2, ensure_ascii=False)
            )
        if stems is not None:
            own["stem"] = _member(
                json.dumps({"stem": stems[i]}, indent=2, ensure_ascii=False)
            )
        if i in errored:
            own["error"] = _member(
                json.dumps({"error": True}, indent=2, ensure_ascii=False)
            )
        if i in failed_recordings:
            own["rerun_error"] = _member(
                json.dumps(
                    {"rerun_error": failed_recordings[i]}, indent=2, ensure_ascii=False
                )
            )
        # The result's mapping as its own JSON (ScenarioResult.to_json()) is
        # written: a float that is not finite as null, which strict parsers
        # (JSON.parse, jq) accept, where NaN and Infinity they refuse (#2762).
        data = finite_json(result.to_dict())
        members: list[str] = []
        for key in ("scenario", "overrides"):
            if key in own and key in data:
                members.append(
                    _member(
                        json.dumps(
                            {key: data[key]},
                            indent=2,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    )
                )
            elif key in own:
                members.append(own[key])
        # The stem the batch gave the case, whatever the result says.
        if "stem" in own:
            members.append(own["stem"])
        for key, value in data.items():
            if key in ("scenario", "overrides", "stem") and key in own:
                continue
            if key in ("error", "rerun_error") and key in own:
                members.append(own[key])
            else:
                members.append(
                    _member(
                        json.dumps(
                            {key: value}, indent=2, ensure_ascii=False, allow_nan=False
                        )
                    )
                )
        for key in ("error", "rerun_error"):
            if key in own and key not in data:
                members.append(own[key])
        entries.append("  {\n" + ",\n".join(members) + "\n  }")
    if pending:
        for i in range(len(results), len(names)):
            entries.append(_pending_entry(names[i], overrides, i, stems))
    text = "[\n" + ",\n".join(entries) + "\n]" if entries else "[]"
    # Only a lone surrogate, which sits in a JSON string, is not UTF-8: as a
    # backslash escape it is the JSON escape json.loads reads back (#3482).
    write_text_atomically(json_path, text, errors="backslashreplace")
    return json_path


def _print(text: str) -> None:
    """Print *text* as stdout can write it (:func:`printable_text`): a case's
    name, message or recording path can hold a lone surrogate (a file name
    that is not UTF-8), which a strict stdout would refuse part way through
    the table, its verdict lost (#3913)."""
    print(printable_text(text, sys.stdout))  # noqa: T201


def print_summary(
    names: list[str],
    results: Sequence[_Result],
    output_dir: Path = Path("scenario_outputs"),
    overrides: list[list[str]] | None = None,
    errored: Collection[int] = (),
    rerun_errors: Mapping[int, str] | None = None,
    stems: list[str] | None = None,
) -> bool:
    """Print a formatted result table and return ``True`` if all passed.

    A case in *errored* (indices into *results*) raised on every attempt
    rather than ran: it is tagged ``ERROR``, not ``FAIL``, and counts as not
    passed.  A machine-readable JSON file is also written to *output_dir*,
    each entry with its file stem when *stems* are given
    (:func:`write_batch_result_json`).
    A case's Rerun recording (``rerun.enabled``) is listed under it, and when
    any case has one, how many were written and each that failed
    (*rerun_errors*, index -> why: only those of a result that names its
    recording, so that the count of those written and the failures listed
    agree, #2819).  They do not change whether the batch passed.

    Raises:
        OSError: The JSON file cannot be written; raised once the rest of
            the summary is printed.
    """
    failed_recordings = _failed_recordings(results, rerun_errors)
    sep = "=" * 60
    thin = "-" * 60
    _print(f"\n{sep}")
    _print("Batch Scenario Results")
    _print(sep)
    for index, (name, result) in enumerate(zip(names, results)):
        tag = "ERROR" if index in errored else "PASS" if result.passed else "FAIL"
        _print(f"  [{tag}] {name} ({result.elapsed_seconds:.1f}s)")
        if not result.passed:
            category = _category(result)
            if category is not None:
                _print(f"         [{category}]")
            for line in result.message.splitlines():
                _print(f"         {line}")
        if result.condition_statuses:
            max_label_len = max(len(cs.label) for cs in result.condition_statuses)
            for cs in result.condition_statuses:
                mark = "OK" if cs.satisfied else "NG"
                padded = cs.label.ljust(max_label_len)
                _print(f"    [{mark}] {padded} : {cs.message}")
        if _recording(result) is not None:
            _print(f"    Rerun: {_recording(result)}")

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    # A JSON file that cannot be written (an unwritable or read-only output
    # directory) raises once the rest of the summary is printed, so the
    # verdict is not lost (#1740).
    try:
        json_path = write_batch_result_json(
            names,
            results,
            output_dir,
            overrides,
            errored=errored,
            rerun_errors=failed_recordings,
            stems=stems,
        )
        _print(thin)
        _print(f"Result JSON: {json_path}")
    finally:
        recorded = [
            i for i, result in enumerate(results) if _recording(result) is not None
        ]
        if recorded:
            written = sum(1 for i in recorded if i not in failed_recordings)
            failures = [
                ("FAILED", names[i], failed_recordings[i])
                for i in sorted(failed_recordings)
            ]
            for line in summary_lines(written, len(recorded), failures):
                _print(line)

        _print(thin)
        errors = f", {len(errored)} errored" if errored else ""
        _print(f"{passed}/{total} scenarios passed{errors}")
        _print(sep)
    return passed == total
