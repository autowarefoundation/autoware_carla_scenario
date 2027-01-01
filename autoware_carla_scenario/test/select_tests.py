"""Which tests can a pull request break?  CI runs those and leaves out the rest.

The nightly run on master *records*, and a pull request *selects* from the
record (``.github/workflows/ci.yml``):

- pytest-testmon records the functions each test executes.  A test that runs a
  function the pull request changed is selected, however far down the call is.
- :class:`Recorder` records what testmon cannot see: the tests that start a
  process, which always run, and the repository files a test reads as data,
  such as the documents and the sources some tests scan.
- testmon records only what is executed *during* a test, so it misses a changed
  constant, class attribute or dataclass default: those are evaluated when the
  module is imported.  :func:`_trace` follows the changed names through the
  code that uses them instead.  Following whole modules would select nearly
  every test, as the package's ``__init__`` imports most of it.

A test the record does not know runs.  A change whose reach is not known (a
configuration or data file, the lock, a ``conftest.py``) runs every test, and
so does a missing record.  What the selection still misses, the nightly run,
which runs everything, catches.

Only the files the pull request touches are compared with the record.
``pytest --testmon`` compares every file, and so would also run the tests of
whatever else was merged since the night before.
"""

from __future__ import annotations

import ast
import json
import os
import sqlite3
import subprocess
import sys
from array import array
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

#: The directory to record into (the nightly run).  testmon's own file goes
#: there too, through its ``TESTMON_DATAFILE``.  Environment variables rather
#: than options for the reason ``conftest.TEST_SHARD_ENV`` gives.
RECORD_ENV = "AUTOWARE_CARLA_SCENARIO_TEST_RECORD"
#: The file ``python select_tests.py`` wrote, naming the tests to leave out.
SELECTION_ENV = "AUTOWARE_CARLA_SCENARIO_TEST_SELECTION"

TESTMON_FILE = "testmondata"

_PACKAGE = "autoware_carla_scenario/src/"
_TESTS = "autoware_carla_scenario/test/"
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_PROCESS_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.system",
    }
)
#: Who opens a source file to run it or to show it, not to read it as data.
_SOURCE_READERS = ("importlib", "linecache", "tokenize", "_pytest", "testmon")


def _file_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


# -- Recording ---------------------------------------------------------------


def _in_testmon() -> bool:
    """Whether testmon is the caller: it asks git for the files' hashes."""
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_globals.get("__name__", "").startswith("testmon."):
            return True
        frame = frame.f_back
    return False


class Recorder:
    """Records which tests start a process and which files of *root* each reads."""

    def __init__(self, root: Path, directory: Path) -> None:
        self._prefix = f"{root}{os.sep}"
        self._output = (
            directory / f"{os.environ.get('PYTEST_XDIST_WORKER', 'main')}.json"
        )
        self._pid = os.getpid()
        self._test: str | None = None
        self._processes: set[str] = set()
        self._reads: defaultdict[str, set[str]] = defaultdict(set)
        sys.addaudithook(self._audit)

    def _audit(self, event: str, args: tuple[Any, ...]) -> None:
        if self._test is None:
            return
        if event in _PROCESS_EVENTS:
            if not _in_testmon():
                self._processes.add(self._test)
        elif event in ("open", "os.listdir", "os.scandir"):
            path = args[0]
            if isinstance(path, os.PathLike):
                path = os.fspath(path)
            if not isinstance(path, str):
                return
            if not os.path.isabs(path):
                try:
                    path = os.path.join(os.getcwd(), path)
                except FileNotFoundError:  # The test removed its directory.
                    return
            if not path.startswith(self._prefix):
                return
            if path.endswith(".py") or event != "open":
                caller = sys._getframe(1).f_code.co_filename
                if any(reader in caller for reader in _SOURCE_READERS):
                    return
            name = os.path.normpath(path)[len(self._prefix) :]
            self._reads[_file_of(self._test)].add(name)

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Iterator[None]:
        self._test = item.nodeid
        yield
        self._test = None

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_make_collect_report(self, collector: pytest.Collector) -> Iterator[None]:
        before = self._test
        if isinstance(collector, pytest.Module):
            self._test = collector.nodeid
        yield
        self._test = before

    def pytest_sessionfinish(self) -> None:
        if os.getpid() != self._pid:  # A child a test forked.
            return
        record = {
            "processes": sorted(self._processes),
            "reads": {test: sorted(names) for test, names in self._reads.items()},
        }
        self._output.parent.mkdir(parents=True, exist_ok=True)
        self._output.write_text(json.dumps(record))


class Record:
    """What the nightly run recorded, read back from its directory."""

    def __init__(self, directory: Path) -> None:
        self.processes: set[str] = set()
        #: The files and directories each test file reads.
        self.reads: defaultdict[str, set[str]] = defaultdict(set)
        parts = sorted(directory.glob("*.json"))
        if not parts:
            raise FileNotFoundError(f"no record in {directory}")
        for part in parts:
            content = json.loads(part.read_text())
            self.processes.update(content["processes"])
            for test, names in content["reads"].items():
                self.reads[test].update(names)

        #: Each test's duration in seconds.
        self.durations: dict[str, float] = {}
        self.failed: set[str] = set()
        #: For each file, the functions' checksums each test executed of it.
        self.executed: defaultdict[str, dict[str, frozenset[int]]] = defaultdict(dict)
        database = directory / TESTMON_FILE
        if not database.is_file():
            raise FileNotFoundError(f"no {database}")
        connection = sqlite3.connect(database)
        try:
            tests: dict[int, str] = {}
            for key, name, duration, failed in connection.execute(
                "SELECT id, test_name, duration, failed FROM test_execution"
            ):
                tests[key] = name
                self.durations[name] = duration or 0.0
                if failed or duration is None:
                    self.failed.add(name)
            prints: dict[int, tuple[str, frozenset[int]]] = {}
            for key, filename, blob in connection.execute(
                "SELECT id, filename, method_checksums FROM file_fp"
            ):
                checksums = array("i")
                checksums.frombytes(blob)
                prints[key] = (filename, frozenset(checksums))
            for test, key in connection.execute(
                "SELECT test_execution_id, fingerprint_id FROM test_execution_file_fp"
            ):
                filename, executed = prints[key]
                self.executed[filename][tests[test]] = executed
        finally:
            connection.close()
        if not self.durations:
            raise ValueError(f"{database} records no test")


# -- Names -------------------------------------------------------------------


def _bound_names(statement: ast.stmt) -> set[str]:
    """The names a module-level *statement* defines."""
    if isinstance(statement, (ast.ClassDef, *_FUNCTIONS)):
        return {statement.name}
    names = set()
    for node in ast.walk(statement):
        if isinstance(node, (ast.ClassDef, *_FUNCTIONS)):  # Under an `if` or a `try`.
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _is_docstring(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)


def _import_time_shape(statement: ast.stmt) -> str:
    """*statement* without its functions' contents: what importing it evaluates.

    A test that depends on a function executes it, which testmon records.  Only
    that a class has a method is kept: one added may override another.
    """
    tree = ast.parse(ast.unparse(statement))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            node.body = [
                ast.Expr(ast.Constant(f"def {child.name}"))
                if isinstance(child, _FUNCTIONS)
                else child
                for child in node.body
                if not _is_docstring(child)
            ]
            methods = [child for child in node.body if _is_docstring(child)]
            others = [child for child in node.body if not _is_docstring(child)]
            node.body = others + sorted(methods, key=ast.dump)
    return ast.dump(tree)


def _definitions(source: str) -> dict[str, list[str]]:
    """What the module-level names of *source* are defined as, functions aside."""
    found: defaultdict[str, list[str]] = defaultdict(list)
    for statement in ast.parse(source).body:
        if isinstance(
            statement, (ast.Import, ast.ImportFrom, *_FUNCTIONS)
        ) or _is_docstring(statement):
            continue
        for name in _bound_names(statement):
            found[name].append(_import_time_shape(statement))
    found.pop("__all__", None)
    return dict(found)


def _changed_names(before: str, after: str) -> set[str]:
    """The constants and classes defined otherwise in *after*, or no longer."""
    old, new = _definitions(before), _definitions(after)
    return {name for name in old if old[name] != new.get(name)}


def _names_in(nodes: Iterable[ast.AST]) -> Iterator[tuple[str, int]]:
    """The names *nodes* mention, each with its line.

    One read from an object (``module.NAME``) starts with a dot: it may be any
    module's.  So may one in a string, as a configuration names its class.
    """
    for root in nodes:
        for node in ast.walk(root):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Name):
                yield node.id, line
            elif isinstance(node, ast.Attribute):
                yield f".{node.attr}", line
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield f".{node.value.rpartition('.')[2]}", line


class _Module:
    """Where one source file mentions which names."""

    def __init__(self, source: str) -> None:
        #: Names mentioned in function bodies: the lines, by name.
        self.in_functions: defaultdict[str, set[int]] = defaultdict(set)
        #: Names a module-level definition is evaluated from, by defined name;
        #: under "" those of a statement that defines none.
        self.at_import: defaultdict[str, set[str]] = defaultdict(set)
        self.imported: set[str] = set()
        #: Renamed on import: the local name, by the imported one.
        self.renamed: defaultdict[str, set[str]] = defaultdict(set)
        tree = ast.parse(source)
        for node in ast.walk(tree):  # Those inside functions too.
            if isinstance(node, ast.alias):
                name = node.name.rpartition(".")[2]
                self.imported.add(name)
                if node.asname and node.asname != name:
                    self.renamed[name].add(node.asname)
        for statement in tree.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                continue
            bound = _bound_names(statement)
            if "__all__" in bound:
                continue
            mentioned = self._split(statement)
            if isinstance(statement, _FUNCTIONS):
                # Its decorators and defaults: whoever depends on them calls it.
                for name in mentioned:
                    self.in_functions[name].add(statement.lineno)
                continue
            for name in bound or {""}:
                self.at_import[name] |= mentioned - bound

    def _split(self, statement: ast.stmt) -> set[str]:
        """Note the names in *statement*'s function bodies; return the others."""
        mentioned: set[str] = set()
        pending: list[ast.AST] = [statement]
        while pending:
            node = pending.pop()
            if isinstance(node, _FUNCTIONS):
                for name, line in _names_in(node.body):
                    self.in_functions[name].add(line)
                pending += node.decorator_list
                pending += node.args.defaults
                pending += [value for value in node.args.kw_defaults if value]
                continue
            # One node's own name; its children are looked at in their turn.
            shallow = type(node)(
                **{
                    field: value
                    for field, value in ast.iter_fields(node)
                    if not isinstance(value, (ast.AST, list))
                }
            )
            mentioned.update(name for name, _ in _names_in([shallow]))
            pending += ast.iter_child_nodes(node)
        return mentioned


def _trace(
    changed: dict[str, set[str]], modules: dict[str, _Module]
) -> dict[str, set[int]]:
    """The lines, by file, that use the *changed* names (by defining file).

    A definition evaluated from one is changed as well: a dataclass that holds
    a changed one, a table of them, a subclass.  Line 0 is the module itself.
    """
    lines: defaultdict[str, set[int]] = defaultdict(set)
    seen = {(file, name) for file, names in changed.items() for name in names}
    pending = list(seen)

    def add(file: str, name: str) -> None:
        if (file, name) not in seen:
            seen.add((file, name))
            pending.append((file, name))

    while pending:
        origin, name = pending.pop()
        for file, module in modules.items():
            spellings = {f".{name}"}
            # Bare, it is this module's only where it is defined or imported:
            # elsewhere it is another of the same name.
            if file == origin or name in module.imported:
                spellings.add(name)
            for local in module.renamed.get(name, ()):
                add(file, local)
            for spelling in spellings:
                lines[file] |= module.in_functions.get(spelling, set())
            for defined, mentioned in module.at_import.items():
                if spellings & mentioned:
                    if defined:
                        add(file, defined)
                    else:
                        lines[file].add(0)
    return {file: found for file, found in lines.items() if found}


# -- Selecting ---------------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def _runs_everything(file: str) -> str | None:
    """Why a change of *file* runs every test, or None."""
    name = file.rpartition("/")[2]
    if name in ("conftest.py", "select_tests.py"):
        return f"{file} is part of every test"
    if name in ("uv.lock", "pyproject.toml", "Cargo.toml", "Cargo.lock"):
        return f"{file} may change what the tests run on"
    if file.endswith((".py", ".md")):
        return None
    if file.startswith((_PACKAGE, _TESTS, "data/", "stl_driver/")):
        return f"which tests {file} reaches is not recorded"
    return None


def _checksums(source: str) -> tuple[set[int], dict[int, tuple[int, int]]]:
    """testmon's checksum of each block of *source*, and the lines it covers."""
    from testmon.process_code import Module  # noqa: PLC0415

    module = Module(source)
    blocks = {
        checksum: (block.start, block.end)
        for block, checksum in zip(module.blocks, module.method_checksums)
    }
    return set(blocks), blocks


def _innermost(blocks: dict[int, tuple[int, int]], line: int) -> int | None:
    inside = [
        (end - start, key)
        for key, (start, end) in blocks.items()
        if start <= line <= end
    ]
    return min(inside)[1] if inside else None


def affected_tests(root: Path, record: Record, base: str) -> set[str] | str:
    """The recorded tests the changes since *base* can break, or why all may be.

    The changes are those of the working tree of *root*.
    """
    status: dict[str, str] = {}
    fields = _git(root, "diff", "--name-status", "--no-renames", "-z", base).split("\0")
    for letter, file in zip(fields[::2], fields[1::2]):
        status[file] = letter
    for file in status:
        if reason := _runs_everything(file):
            return reason

    tests_of: defaultdict[str, set[str]] = defaultdict(set)
    for test in record.durations:
        tests_of[_file_of(test)].add(test)

    selected = record.processes | record.failed
    changed_names: dict[str, set[str]] = {}
    for file, letter in status.items():
        for test_file, names in record.reads.items():
            listed = letter in "AD" and os.path.dirname(file) in names
            if file in names or listed:
                selected |= tests_of[test_file]
        if not file.endswith(".py"):
            continue
        after = (root / file).read_text() if letter != "D" else ""
        current, _ = _checksums(after)
        for test, executed in record.executed[file].items():
            if executed - current:
                selected.add(test)
        selected |= tests_of[file]
        if letter != "A" and (
            names := _changed_names(_git(root, "show", f"{base}:{file}"), after)
        ):
            changed_names[file] = names

    if changed_names:
        modules: dict[str, _Module] = {}
        sources: dict[str, str] = {}
        for file in _git(root, "ls-files", "-z", "*.py").split("\0"):
            if file.startswith((_PACKAGE, _TESTS)) and (root / file).is_file():
                sources[file] = (root / file).read_text()
                modules[file] = _Module(sources[file])
        for file, lines in _trace(changed_names, modules).items():
            known, blocks = _checksums(sources[file])
            using = {_innermost(blocks, line) for line in lines if line}
            for test, executed in record.executed[file].items():
                # A block the record does not know was changed since: its tests
                # cannot be told apart.
                if 0 in lines or executed & using or executed - known:
                    selected.add(test)
    return selected


def write_selection(root: Path, directory: Path, base: str, output: Path) -> str:
    """Write the tests to leave out to *output*; return a summary of the choice."""
    left_out: list[str] = []
    try:
        record = Record(directory)
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        summary = f"Running every test: no usable record ({error})."
    else:
        affected = affected_tests(root, record, base)
        if isinstance(affected, str):
            summary = f"Running every test: {affected}."
        else:
            left_out = sorted(record.durations.keys() - affected)
            total = sum(record.durations.values()) or 1.0
            kept = 1 - sum(record.durations[test] for test in left_out) / total
            summary = (
                f"Running {len(record.durations) - len(left_out)} of the "
                f"{len(record.durations)} recorded tests, {kept:.0%} of their "
                "time, and those the record does not know."
            )
    output.write_text(json.dumps(left_out))
    return summary


def leave_out(config: pytest.Config, items: list[pytest.Item], selection: Path) -> None:
    """Deselect the tests *selection* names."""
    names = set(json.loads(selection.read_text()))
    dropped = [item for item in items if item.nodeid in names]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = [item for item in items if item.nodeid not in names]


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: select_tests.py RECORD_DIRECTORY BASE_COMMIT OUTPUT")
    _root = Path(__file__).resolve().parents[2]
    print(write_selection(_root, Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
