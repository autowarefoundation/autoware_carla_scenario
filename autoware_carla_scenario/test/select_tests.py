"""Which tests can a pull request break?  CI runs those and leaves out the rest.

The nightly run on master *records*, and a pull request *selects* from the
record (``.github/workflows/ci.yml``):

- pytest-testmon records the functions each test executes.  A test that runs a
  function the pull request changed is selected, however far down the call is.
- :class:`Recorder` records what testmon cannot see: what the Python processes
  a test starts execute (``record_process.py``), and the repository files a
  test reads as data, such as the documents and the sources some tests scan.
  A test whose processes could not be recorded always runs.
- testmon records only what is executed *during* a test, so it misses a changed
  constant, class attribute or dataclass default: those are evaluated when the
  module is imported.  :func:`_trace` follows the changed names through the
  code that uses them instead.  Following whole modules would select nearly
  every test, as the package's ``__init__`` imports most of it.

- What is not Python is followed by who uses it: the run's configuration by the
  tests that read it, stl_driver's Rust core by those that run stl_driver.

A test the record does not know runs.  A test file with nothing to run is not even
collected, as collecting the whole suite takes longer than most selections take to
run: see :func:`_files_to_ignore`.  A change whose reach is not known (a
map or another data file, the lock, a ``conftest.py``) runs every test, and
so does a missing record.  What the selection still misses, the nightly run,
which runs everything, catches.

The record also holds the compiled files of the sources, which a pull request
starts with: see :func:`restore_bytecode`.

Only the files the pull request touches are compared with the record.
``pytest --testmon`` compares every file, and so would also run the tests of
whatever else was merged since the night before.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
from array import array
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

import record_process

#: The directory to record into (the nightly run).  testmon's own file goes
#: there too, through its ``TESTMON_DATAFILE``.  Environment variables rather
#: than options for the reason ``conftest.TEST_SHARD_ENV`` gives.
RECORD_ENV = "AUTOWARE_CARLA_SCENARIO_TEST_RECORD"
#: The file ``python select_tests.py`` wrote, naming the tests to leave out.
SELECTION_ENV = "AUTOWARE_CARLA_SCENARIO_TEST_SELECTION"

TESTMON_FILE = "testmondata"
#: The sources' compiled files, for the pull requests to start with.
_BYTECODE = "bytecode"
#: Where the processes of the tests write, until the run ends.
_PROCESSES = "processes"

_HERE = Path(__file__).resolve().parent

_PACKAGE = "autoware_carla_scenario/src/"
_TESTS = "autoware_carla_scenario/test/"
#: The run's configuration.  The package's other YAML files may be read by a
#: library that is not Python, unseen, or once for all tests, at import.
_CONFIGURATION = f"{_PACKAGE}autoware_carla_scenario/examples/conf/"
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: The modules whose values are the same on every run of a test file's import.
_INERT = {"__future__", "numpy", "pytest"} | (
    sys.stdlib_module_names
    - {"glob", "importlib", "inspect", "io", "os", "pathlib", "pkgutil", "subprocess"}
)
#: The ``.pth`` file that records the processes; it does nothing on its own.
#: One a run: the tests of this module start a run within the run.
_START_FILE = f"autoware_carla_scenario_record_process_{os.getpid()}.pth"


def _file_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


# -- Compiled files ----------------------------------------------------------


def _date_sources_by_content(root: Path) -> None:
    """Give the sources under *root* modification times that follow from what is in
    them, in place of when they were checked out.

    Python and pytest take a compiled file for a source of the same time and size:
    of the same content, then, in whichever checkout.
    """
    for directory in (_PACKAGE, _TESTS):
        for source in (root / directory).rglob("*.py"):
            digest = hashlib.sha256(source.read_bytes()).digest()
            # Between 2000 and 2019: what packs a file expects neither a date
            # before 1980 nor one in the future.
            time = 946_684_800 + int.from_bytes(digest[:8], "big") % 600_000_000
            os.utime(source, (time, time))


def _copy_bytecode(source: Path, target: Path) -> None:
    for directory in (_PACKAGE, _TESTS):
        for compiled in (source / directory).rglob("__pycache__"):
            shutil.copytree(
                compiled, target / compiled.relative_to(source), dirs_exist_ok=True
            )


def restore_bytecode(root: Path, directory: Path) -> None:
    """Put the compiled files of the record in *directory* next to the sources.

    Compiling the test files, with pytest's rewritten asserts, is most of what
    collecting them takes, and every xdist worker collects them all.
    """
    if (directory / _BYTECODE).is_dir():
        _date_sources_by_content(root)
        _copy_bytecode(directory / _BYTECODE, root)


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
    """Records the files of *root* each test reads, and what its processes do."""

    def __init__(self, root: Path, directory: Path) -> None:
        self._root = root
        self._prefix = f"{root}{os.sep}"
        self._directory = directory
        self._worker = os.environ.get("PYTEST_XDIST_WORKER", "")
        self._pid = os.getpid()
        #: The test that runs, or the file whose shared fixture is set up.
        self._test: str | None = None
        self._unrecorded: defaultdict[str, set[str]] = defaultdict(set)
        self._reads: defaultdict[str, set[str]] = defaultdict(set)
        if not self._worker:
            _date_sources_by_content(root)
            start = f"import sys; sys.path.insert(0, {str(_HERE)!r}); "
            start += "import record_process; sys.path.pop(0); "
            start += "record_process.start()"
            _start_file().write_text(start)
            processes = directory / _PROCESSES
            processes.mkdir(parents=True, exist_ok=True)
            (processes / record_process.ROOT_FILE).write_text(str(root))
        sys.addaudithook(self._audit)

    def _audit(self, event: str, args: tuple[Any, ...]) -> None:
        if self._test is None or os.getpid() != self._pid:
            return
        if event in record_process.PROCESS_EVENTS:
            reason = record_process.unrecorded(event, args)
            if reason and not _in_testmon():
                self._unrecorded[self._test].add(reason)
        elif name := record_process.read_file(event, args, self._prefix):
            self._reads[_file_of(self._test)].add(name)

    def _enter(self, test: str | None) -> str | None:
        """Make *test* the one that runs; return the one before it."""
        before, self._test = self._test, None
        if test is None:
            os.environ.pop(record_process.PROCESS_ENV, None)
        else:
            name = hashlib.sha256(test.encode()).hexdigest()[:32]
            directory = self._directory.absolute() / _PROCESSES / name
            if not directory.is_dir():
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "test").write_text(test)
            os.environ[record_process.PROCESS_ENV] = str(directory)
        self._test = test
        return before

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item) -> Iterator[None]:
        self._enter(item.nodeid)
        yield
        self._enter(None)

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_fixture_setup(
        self, fixturedef: pytest.FixtureDef[Any], request: pytest.FixtureRequest
    ) -> Iterator[None]:
        if fixturedef.scope == "function" or self._test is None:
            yield
            return
        # What it starts is every test's that uses it, not the first one's.
        before = self._enter(_file_of(self._test))
        yield
        self._enter(before)

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_make_collect_report(self, collector: pytest.Collector) -> Iterator[None]:
        before = self._test
        if isinstance(collector, pytest.Module):
            self._test = collector.nodeid
        yield
        self._test = before

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self) -> None:
        if os.getpid() != self._pid:  # A child a test forked.
            return
        executed: dict[str, dict[str, list[int]]] = {}
        if not self._worker:  # The workers are done: theirs are read here.
            _start_file().unlink(missing_ok=True)
            executed = self._read_processes()
            _copy_bytecode(self._root, self._directory / _BYTECODE)
        record = {
            "unrecorded": {test: sorted(why) for test, why in self._unrecorded.items()},
            "reads": {test: sorted(names) for test, names in self._reads.items()},
            "executed": executed,
        }
        self._directory.mkdir(parents=True, exist_ok=True)
        output = self._directory / f"{self._worker or 'main'}.json"
        output.write_text(json.dumps(record))

    def _read_processes(self) -> dict[str, dict[str, list[int]]]:
        """The checksums of the functions each test's processes executed, by file."""
        blocks: dict[str, dict[int, tuple[int, int]]] = {}
        known: dict[tuple[str, tuple[int, ...]], list[int]] = {}
        found: dict[str, dict[str, list[int]]] = {}
        processes = self._directory / _PROCESSES
        for directory in processes.iterdir():
            if not directory.is_dir():
                continue
            test = (directory / "test").read_text()
            executed: defaultdict[str, set[int]] = defaultdict(set)
            for started in directory.glob("*.started"):
                try:
                    process = json.loads(started.with_suffix(".json").read_text())
                except FileNotFoundError:
                    self._unrecorded[test].add("a process that was killed")
                    continue
                self._unrecorded[test].update(process["unrecorded"])
                self._reads[_file_of(test)].update(process["reads"])
                for file, lines in process["lines"].items():
                    if not (self._root / file).is_file():
                        continue
                    key = (file, tuple(lines))
                    if key not in known:
                        if file not in blocks:
                            source = (self._root / file).read_text()
                            blocks[file] = _checksums(source)[1]
                        known[key] = _functions_at(blocks[file], lines)
                    if known[key]:
                        executed[file].update(known[key])
            if executed:
                found[test] = {file: sorted(those) for file, those in executed.items()}
        shutil.rmtree(processes, ignore_errors=True)
        self._unrecorded = defaultdict(
            set, {test: why for test, why in self._unrecorded.items() if why}
        )
        return found


def _start_file() -> Path:
    return Path(sysconfig.get_path("purelib")) / _START_FILE


def _functions_at(blocks: dict[int, tuple[int, int]], lines: list[int]) -> list[int]:
    """The checksums of the functions of *blocks* that *lines* are in.

    Not the module's own block: every process imports nearly every module, and
    what a changed module-level definition reaches is :func:`_trace`'s to say.
    """
    module = max(blocks, key=lambda key: blocks[key][1] - blocks[key][0], default=None)
    found = {_innermost(blocks, line) for line in lines}
    return sorted(key for key in found if key is not None and key != module)


class Record:
    """What the nightly run recorded, read back from its directory."""

    def __init__(self, directory: Path) -> None:
        #: The tests whose processes are not recorded, or not all.
        self.unrecorded: set[str] = set()
        #: The files and directories each test file reads.
        self.reads: defaultdict[str, set[str]] = defaultdict(set)
        #: For each file, the functions' checksums each test executed of it.
        self.executed: defaultdict[str, dict[str, frozenset[int]]] = defaultdict(dict)
        in_processes: dict[str, dict[str, list[int]]] = {}
        parts = sorted(directory.glob("*.json"))
        if not parts:
            raise FileNotFoundError(f"no record in {directory}")
        for part in parts:
            content = json.loads(part.read_text())
            self.unrecorded.update(content["unrecorded"])
            in_processes.update(content["executed"])
            for test, names in content["reads"].items():
                self.reads[test].update(names)

        #: Each test's duration in seconds.
        self.durations: dict[str, float] = {}
        self.failed: set[str] = set()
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
            #: The Git blob each file was.
            self.blobs: dict[str, str] = {}
            prints: dict[int, tuple[str, frozenset[int]]] = {}
            for key, filename, blob, name in connection.execute(
                "SELECT id, filename, method_checksums, fsha FROM file_fp"
            ):
                self.blobs[filename] = name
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

        # What a shared fixture started is recorded for its file.
        tests_of: defaultdict[str, list[str]] = defaultdict(list)
        for test in self.durations:
            tests_of[_file_of(test)].append(test)
        self.unrecorded = {
            test for name in self.unrecorded for test in tests_of.get(name, [name])
        }
        for name, files in in_processes.items():
            for test in tests_of.get(name, [name]):
                for file, checksums_there in files.items():
                    here = self.executed[file].get(test, frozenset())
                    self.executed[file][test] = here.union(checksums_there)


# -- Names -------------------------------------------------------------------


def _bound_names(statement: ast.stmt) -> set[str]:
    """The names a module-level *statement* defines."""
    if isinstance(statement, (ast.ClassDef, *_FUNCTIONS)):
        return {statement.name}
    names = set()
    # A comprehension's variables are its own: no other code sees them.
    own = {
        id(node)
        for comprehension in ast.walk(statement)
        if isinstance(comprehension, ast.comprehension)
        for node in ast.walk(comprehension.target)
    }
    for node in ast.walk(statement):
        if isinstance(node, (ast.ClassDef, *_FUNCTIONS)):  # Under an `if` or a `try`.
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if id(node) not in own:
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


#: Decorators that leave a method one which only its callers are changed by.
_PLAIN_DECORATORS = {"property", "staticmethod", "classmethod", "override"}


def _added_methods(before: str, after: str) -> dict[str, tuple[set[str], set[int]]]:
    """The classes that differ in their methods alone: the names of those added,
    and the lines of the class's method bodies, by class.

    Not one with an added method that changes the class itself or may be called
    unnamed: a special one, or one under another decorator.
    """

    def classes(source: str) -> dict[str, list[ast.ClassDef]]:
        found: defaultdict[str, list[ast.ClassDef]] = defaultdict(list)
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.ClassDef):
                found[statement.name].append(statement)
        return found

    def rest(statement: ast.ClassDef) -> list[str]:
        return [
            ast.dump(part)
            for part in (*statement.bases, *statement.keywords)
            + (*statement.decorator_list, *statement.body)
            if not isinstance(part, _FUNCTIONS)
            and not (isinstance(part, ast.stmt) and _is_docstring(part))
        ]

    old = classes(before)
    found: dict[str, tuple[set[str], set[int]]] = {}
    for name, statements in classes(after).items():
        if len(statements) != 1 or len(old.get(name, ())) != 1:
            continue
        [new], [former] = statements, old[name]
        if rest(new) != rest(former):
            continue
        had = {part.name for part in former.body if isinstance(part, _FUNCTIONS)}
        methods = [
            part
            for part in new.body
            if isinstance(part, _FUNCTIONS) and part.name not in had
        ]
        if all(
            not method.name.startswith("__")
            and {ast.unparse(decorator) for decorator in method.decorator_list}
            <= _PLAIN_DECORATORS
            for method in methods
        ):
            lines = {
                line
                for part in new.body
                if isinstance(part, _FUNCTIONS)
                for line in range(part.body[0].lineno, (part.end_lineno or 0) + 1)
            }
            found[name] = ({method.name for method in methods}, lines)
    return found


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
    changed: dict[str, set[str]], sources: dict[str, str]
) -> dict[str, set[int]]:
    """The lines of *sources* that use the *changed* names (by defining file).

    A definition evaluated from one is changed as well: a dataclass that holds
    a changed one, a table of them, a subclass.  Line 0 is the module itself.
    """
    lines: defaultdict[str, set[int]] = defaultdict(set)
    seen = {(file, name) for file, names in changed.items() for name in names}
    pending = list(seen)
    # Parsing them all takes half a minute in CI: only those with the name are.
    files_with: defaultdict[str, list[str]] = defaultdict(list)
    for file, source in sources.items():
        for word in set(re.findall(r"\w+", source)):
            files_with[word].append(file)
    modules: dict[str, _Module] = {}

    def add(file: str, name: str) -> None:
        if (file, name) not in seen:
            seen.add((file, name))
            pending.append((file, name))

    while pending:
        origin, name = pending.pop()
        for file in files_with.get(name, ()):
            if file not in modules:
                modules[file] = _Module(sources[file])
            module = modules[file]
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


def _is_driver_core(file: str) -> bool:
    """Whether *file* is of stl_driver's Rust code, its tests' data included."""
    return file.startswith(("stl_driver/core/", "stl_driver/python/"))


def _runs_everything(file: str) -> str | None:
    """Why a change of *file* runs every test, or None."""
    name = file.rpartition("/")[2]
    if name in ("conftest.py", "record_process.py", "select_tests.py"):
        return f"{file} is part of every test"
    if name in ("uv.lock", "pyproject.toml", "Cargo.toml", "Cargo.lock"):
        return f"{file} may change what the tests run on"
    if file.endswith((".py", ".md")):
        return None
    if _is_driver_core(file):
        return None  # Whoever runs it runs the Python around it.
    if file.startswith(_CONFIGURATION) and file.endswith(".yaml"):
        return None  # Hydra reads it, again for each test that composes it.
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


def _narrow_to_methods(
    changed: dict[str, set[str]], befores: dict[str, str], sources: dict[str, str]
) -> defaultdict[str, set[int]]:
    """Put the added methods in place of the classes that only differ in those.

    Such a method may override another: it changes what calls one of its name
    does.  One nothing calls by name may be called all the same (``getattr``, a
    library), and its class stays.  Return the lines of the classes replaced:
    the tests that run a method of one may run the added one.
    """
    lines: defaultdict[str, set[int]] = defaultdict(set)
    for file, names in changed.items():
        if file not in sources:
            continue
        for name, (methods, body) in _added_methods(
            befores[file], sources[file]
        ).items():
            if name in names and all(
                any(re.search(rf"\.{method}\b", text) for text in sources.values())
                for method in methods
            ):
                names.remove(name)
                names |= methods
                if methods:
                    lines[file] |= body
    return lines


def _around_every_test(source: str) -> set[int]:
    """The lines of a ``conftest.py``'s autouse fixtures.

    They set up and put back what the tests share, which ties every test to the
    tables they copy.  One that fails on a changed value fails whichever tests
    run, so it selects none.
    """
    return {
        line
        for statement in ast.parse(source).body
        if isinstance(statement, _FUNCTIONS)
        and any(
            isinstance(decorator, ast.Call)
            and any(
                keyword.arg == "autouse"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in decorator.keywords
            )
            for decorator in statement.decorator_list
        )
        for line in range(statement.lineno, (statement.end_lineno or 0) + 1)
    }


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

    selected = (record.unrecorded & record.durations.keys()) | record.failed
    changed_names: dict[str, set[str]] = {}
    befores: dict[str, str] = {}
    for file, letter in status.items():
        for test_file, names in record.reads.items():
            listed = letter in "AD" and os.path.dirname(file) in names
            if file in names or listed:
                selected |= tests_of[test_file]
        if _is_driver_core(file):
            for module, tests in record.executed.items():
                if module.startswith("stl_driver/"):
                    selected |= tests.keys()
        if not file.endswith(".py"):
            continue
        after = (root / file).read_text() if letter != "D" else ""
        current, _ = _checksums(after)
        for test, executed in record.executed[file].items():
            if executed - current:
                selected.add(test)
        selected |= tests_of[file]
        if letter != "A":
            before = _git(root, "show", f"{base}:{file}")
            if names := _changed_names(before, after):
                changed_names[file] = names
                befores[file] = before

    if changed_names:
        sources: dict[str, str] = {}
        for file in _git(root, "ls-files", "-z", "*.py").split("\0"):
            if file.startswith((_PACKAGE, _TESTS)) and (root / file).is_file():
                sources[file] = (root / file).read_text()
        reached = _narrow_to_methods(changed_names, befores, sources)
        for file, lines in _trace(changed_names, sources).items():
            reached[file] |= lines
        for file, lines in reached.items():
            if file.endswith("/conftest.py"):
                lines -= _around_every_test(sources[file])
            if not lines:
                continue
            known, blocks = _checksums(sources[file])
            using = {_innermost(blocks, line) for line in lines if line}
            for test, executed in record.executed[file].items():
                # A block the record does not know was changed since: its tests
                # cannot be told apart.
                if 0 in lines or executed & using or executed - known:
                    selected.add(test)
    return selected


def _has_fixed_tests(source: str) -> bool:
    """Whether the tests of a test file follow from its own *source*.

    Those parametrized over what the framework or a file holds do not: a change
    elsewhere adds to them.  What the parameters are made of is followed
    through the file, by name.
    """
    tree = ast.parse(source)
    outside = {"open", "__file__", "globals", "vars"}
    made_of: defaultdict[str, set[str]] = defaultdict(set)
    pending: list[str] = []

    def names(node: ast.AST) -> set[str]:
        return {found.id for found in ast.walk(node) if isinstance(found, ast.Name)}

    for statement in tree.body:
        for name in _bound_names(statement):
            made_of[name] |= names(statement)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.partition(".")[0] not in _INERT:
                    outside.add(alias.asname or alias.name.partition(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").partition(".")[0] not in _INERT:
                outside.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, (ast.ClassDef, *_FUNCTIONS)):
            if node.name == "pytest_generate_tests":
                return False
            made_of[node.name] |= names(node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "parametrize":
                pending += names(node)
            elif node.func.attr == "fixture":
                pending += names(node)
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending += made_of.get(name, ())
    return not seen & outside


def _files_to_ignore(root: Path, record: Record, left_out: set[str]) -> list[str]:
    """The test files with nothing to run: every recorded test is left out, and
    there can be no other.

    That is a file as it was when recorded, whose tests its source fixes.
    """
    blobs = {}
    for entry in _git(root, "ls-files", "-s", "-z", _TESTS).split("\0")[:-1]:
        details, file = entry.split("\t", 1)
        blobs[file] = details.split()[1]
    kept = {_file_of(test) for test in record.durations.keys() - left_out}
    return sorted(
        file
        for file in {_file_of(test) for test in left_out} - kept
        if blobs.get(file) == record.blobs.get(file, "")
        and _has_fixed_tests((root / file).read_text())
    )


def write_selection(root: Path, directory: Path, base: str, output: Path) -> str:
    """Write the tests to leave out to *output*; return a summary of the choice."""
    left_out: set[str] = set()
    ignored: list[str] = []
    try:
        record = Record(directory)
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        summary = f"Running every test: no usable record ({error})."
    else:
        affected = affected_tests(root, record, base)
        if isinstance(affected, str):
            summary = f"Running every test: {affected}."
        else:
            left_out = record.durations.keys() - affected
            ignored = _files_to_ignore(root, record, left_out)
            total = sum(record.durations.values()) or 1.0
            kept = 1 - sum(record.durations[test] for test in left_out) / total
            summary = (
                f"Running {len(record.durations) - len(left_out)} of the "
                f"{len(record.durations)} recorded tests, {kept:.0%} of their "
                "time, and those the record does not know; not collecting "
                f"{len(ignored)} test files."
            )
    output.write_text(json.dumps({"tests": sorted(left_out), "files": ignored}))
    return summary


class Selection:
    """The pytest plugin that leaves out what the file at *path* names."""

    def __init__(self, root: Path, path: Path) -> None:
        content = json.loads(path.read_text())
        self._tests = set(content["tests"])
        self._files = {root / file for file in content["files"]}

    def pytest_ignore_collect(self, collection_path: Path) -> bool | None:
        return True if collection_path in self._files else None

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        dropped = [item for item in items if item.nodeid in self._tests]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = [item for item in items if item.nodeid not in self._tests]


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: select_tests.py RECORD_DIRECTORY BASE_COMMIT OUTPUT")
    _root = Path(__file__).resolve().parents[2]
    print(write_selection(_root, Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
    restore_bytecode(_root, Path(sys.argv[1]))
