"""The choice of the tests a pull request runs (``test/select_tests.py``)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import select_tests
import pytest

SRC = "autoware_carla_scenario/src/pkg"
TESTS = "autoware_carla_scenario/test"
CONF = select_tests._CONFIGURATION + "driver"

FILES = {
    f"{SRC}/__init__.py": "from pkg.settings import LIMIT, Settings\n",
    f"{SRC}/settings.py": (
        "from dataclasses import dataclass\n\n"
        "LIMIT = 1\n_SCALE = 2\n\n\n"
        "@dataclass\nclass Settings:\n    speed: int = 3\n"
    ),
    f"{SRC}/derived.py": (
        "from pkg.settings import LIMIT as BOUND\n\n_SCALE = 5\nDOUBLE = BOUND * 2\n"
    ),
    f"{SRC}/code.py": (
        "import pkg.derived\n\n\n"
        "def double():\n    return pkg.derived.DOUBLE\n\n\n"
        "def inner():\n    return 1\n\n\n"
        "def outer():\n    return inner()\n"
    ),
    f"{SRC}/shapes.py": (
        "class Shape:\n"
        "    def area(self):\n        return 0\n\n\n"
        "class Square(Shape):\n"
        "    def side(self):\n        return 1\n\n\n"
        "class Point(Shape):\n    pass\n\n\n"
        "def measure(shape):\n    return shape.area()\n"
    ),
    "stl_driver/src/driver_double.py": "def drive():\n    return 1\n",
    "stl_driver/core/src/lib.rs": "// The core.\n",
    f"{CONF}/settings.yaml": "speed: 3\n",
    f"{SRC}/table.py": "TABLE = [speed for speed in [1]]\n",
    f"{SRC}/worker.py": (
        "def unused():\n    return 1\n\n\n"
        "def work():\n    return 1\n\n\n"
        "def skipped():\n    return 1\n\n\n"
        "@str\ndef decorated():\n    pass\n\n\n"
        "if __name__ == '__main__':\n"
        "    work()\n    print(open('docs/worker.md').read())\n"
    ),
    f"{TESTS}/conftest.py": (
        "import pytest\nfrom pkg import registry\n\n\n"
        "@pytest.fixture(autouse=True)\ndef _kept():\n"
        "    before = dict(registry.KINDS)\n    yield\n"
        "    registry.KINDS = before\n\n\n"
        "@pytest.fixture\ndef kinds():\n    return registry.KINDS\n"
    ),
    f"{SRC}/registry.py": "KINDS = {'car': 1}\n",
    f"{TESTS}/test_registry.py": ("def test_kinds(kinds):\n    assert kinds['car']\n"),
    f"{TESTS}/test_limit.py": (
        "from pkg import LIMIT\n\n\ndef test_limit():\n    assert LIMIT\n\n\n"
        "def test_nothing():\n    pass\n"
    ),
    f"{TESTS}/test_settings.py": (
        "import pkg\n\n\ndef test_settings():\n    assert pkg.Settings().speed\n"
    ),
    f"{TESTS}/test_scale.py": (
        "from pkg import settings\n\n_SCALE = 2\n\n\n"
        "def test_scale():\n    assert settings._SCALE\n"
    ),
    f"{TESTS}/test_code.py": (
        "from pkg import code\n\n\n"
        "def test_double():\n    assert code.double()\n\n\n"
        "def test_outer():\n    assert code.outer()\n"
    ),
    f"{TESTS}/test_shapes.py": (
        "from pkg import shapes\n\n\n"
        "def test_area():\n    assert shapes.measure(shapes.Point()) == 0\n\n\n"
        "def test_side():\n    assert shapes.Square().side()\n\n\n"
        "def test_class():\n    assert shapes.Square\n"
    ),
    f"{TESTS}/test_table.py": (
        "from pkg import table\n\n\ndef test_table():\n    assert table.TABLE\n"
    ),
    f"{TESTS}/test_driver.py": (
        "import sys\n\nsys.path.append('stl_driver/src')\n\n\n"
        "def test_drive():\n"
        "    import driver_double\n\n    assert driver_double.drive()\n"
    ),
    f"{TESTS}/test_yaml.py": (
        "def test_yaml():\n" f"    assert open('{CONF}/settings.yaml').read()\n"
    ),
    f"{TESTS}/test_process.py": (
        "import subprocess\nimport sys\n\n\n"
        "def test_worker():\n"
        "    command = [sys.executable, '-m', 'pkg.worker']\n"
        "    subprocess.run(['sh', '-c', '\"$@\"', 'sh', *command], check=True)\n\n\n"
        "def test_process():\n"
        "    kill = 'import os, pkg.worker; os.kill(os.getpid(), 9)'\n"
        "    subprocess.run([sys.executable, '-c', kill])\n\n\n"
        "def test_stand_in():\n"
        "    kill = 'import os; os.kill(os.getpid(), 9)'\n"
        "    subprocess.run([sys.executable, '-c', kill])\n\n\n"
        "def test_bare():\n"
        "    subprocess.run([sys.executable, '-c', ''], env={})\n"
    ),
    f"{TESTS}/test_docs.py": (
        "from pathlib import Path\n\n\n"
        "def test_docs():\n    assert Path('docs/page.md').read_text()\n"
    ),
    "docs/page.md": "A page.\n",
    "docs/other.md": "Another.\n",
    "docs/worker.md": "The worker's.\n",
    "data/map.osm": "<osm/>\n",
    "uv.lock": "\n",
    ".gitignore": "__pycache__/\n",
}
#: One whose process was killed, one whose process had no environment.
UNRECORDED = {"test_process", "test_bare"}


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A repository of ``FILES`` and the record of a run of its tests."""
    root = tmp_path_factory.mktemp("repository")
    for name, content in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    (root / "conftest.py").write_text(
        "import os\nfrom pathlib import Path\n\nimport select_tests\n\n\n"
        "def pytest_configure(config):\n"
        "    record = Path(os.environ[select_tests.RECORD_ENV])\n"
        "    config.pluginmanager.register(\n"
        "        select_tests.Recorder(Path(__file__).parent, record)\n"
        "    )\n"
    )
    (root / "pytest.ini").write_text("[pytest]\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    record = tmp_path_factory.mktemp("record")
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("PYTEST_", "TESTMON_", "AUTOWARE_CARLA_SCENARIO_TEST_"))
    }
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--testmon-noselect", TESTS],
        cwd=root,
        env={
            **environment,
            "PYTHONPATH": os.pathsep.join(
                [
                    str(root / SRC).rpartition("/")[0],
                    str(Path(select_tests.__file__).parent),
                ]
            ),
            "TESTMON_DATAFILE": str(record / select_tests.TESTMON_FILE),
            select_tests.RECORD_ENV: str(record),
        },
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return root, record


@pytest.fixture
def repository(recorded: tuple[Path, Path]) -> tuple[Path, Path]:
    """The recorded repository, without what another test changed in it."""
    _git(recorded[0], "reset", "-q", "--hard")
    return recorded


def _affected(repository: tuple[Path, Path]) -> set[str] | str:
    root, record = repository
    found = select_tests.affected_tests(root, select_tests.Record(record), "HEAD")
    return found if isinstance(found, str) else {t.split("::")[1] for t in found}


@pytest.mark.parametrize(
    ("file", "old", "new", "tests"),
    [
        # A function, through its caller; what testmon records.
        (f"{SRC}/code.py", "return 1", "return 2", {"test_outer"}),
        # Nothing a test depends on.
        (f"{SRC}/code.py", "return 1", "return 1  # one", set()),
        # A constant: re-exported, and renamed on import into another's value.
        (f"{SRC}/settings.py", "LIMIT = 1", "LIMIT = 4", {"test_limit", "test_double"}),
        # A comprehension's variable is no other module's (``module.field``).
        (f"{SRC}/table.py", "[1]", "[2]", {"test_table"}),
        # A table every test has around it, kept by an autouse fixture.
        (f"{SRC}/registry.py", "1", "2", {"test_kinds"}),
        # A dataclass's default.
        (f"{SRC}/settings.py", "int = 3", "int = 4", {"test_settings"}),
        # A private one, which two modules and a test each have their own of.
        (f"{SRC}/settings.py", "_SCALE = 2", "_SCALE = 3", {"test_scale"}),
        (f"{SRC}/derived.py", "_SCALE = 5", "_SCALE = 6", {"test_scale"}),
        # A method added that overrides one: its callers, and the class's users.
        (
            f"{SRC}/shapes.py",
            "class Square(Shape):\n",
            "class Square(Shape):\n    def area(self):\n        return 1\n\n",
            {"test_area", "test_side"},
        ),
        # One nothing calls by name may be called all the same.
        (
            f"{SRC}/shapes.py",
            "class Square(Shape):\n",
            "class Square(Shape):\n    def visit_x(self):\n        return 1\n\n",
            {"test_area", "test_side", "test_class"},
        ),
        # A base does more than a method.
        (
            f"{SRC}/shapes.py",
            "class Square(Shape)",
            "class Square(Shape, object)",
            {"test_area", "test_side", "test_class"},
        ),
        # The driver's Rust core, and a configuration file.
        ("stl_driver/core/src/lib.rs", "The", "A", {"test_drive"}),
        (f"{CONF}/settings.yaml", "3", "4", {"test_yaml"}),
        # In a process the test starts, through a shell.
        (
            f"{SRC}/worker.py",
            "work():\n    return 1",
            "work():\n    return 2",
            {"test_worker"},
        ),
        (
            f"{SRC}/worker.py",
            "unused():\n    return 1",
            "unused():\n    return 2",
            set(),
        ),
        # The line after it, its neighbour's decorator, does run.
        (
            f"{SRC}/worker.py",
            "skipped():\n    return 1",
            "skipped():\n    return 2",
            set(),
        ),
        ("docs/worker.md", "The", "A", {"test_worker", "test_stand_in"}),
        ("docs/page.md", "A page", "The page", {"test_docs"}),
        ("docs/other.md", "Another", "The other", set()),
        (
            f"{TESTS}/test_limit.py",
            "    pass",
            "    assert True",
            {"test_limit", "test_nothing"},
        ),
    ],
)
def test_a_change_selects_the_tests_it_reaches(
    repository: tuple[Path, Path], file: str, old: str, new: str, tests: set[str]
) -> None:
    path = repository[0] / file
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))
    # Those whose process is not recorded always run.
    assert _affected(repository) == tests | UNRECORDED


@pytest.mark.parametrize(
    "file", ["uv.lock", "data/map.osm", "conftest.py", f"{SRC}/new.yaml"]
)
def test_a_change_of_unknown_reach_runs_everything(
    repository: tuple[Path, Path], file: str
) -> None:
    (repository[0] / file).write_text("# changed\n")
    _git(repository[0], "add", "-A")
    reason = _affected(repository)
    assert isinstance(reason, str) and file in reason


def test_the_selection_names_the_tests_to_leave_out(
    repository: tuple[Path, Path], tmp_path: Path
) -> None:
    root, record = repository
    output = tmp_path / "left_out.json"
    summary = select_tests.write_selection(root, record, "HEAD", output)
    assert summary.startswith("Running 2 of the 18 recorded tests")
    selection = json.loads(output.read_text())
    assert len(selection["tests"]) == 16
    assert not any(test.split("::")[1] in UNRECORDED for test in selection["tests"])
    # The file of the two that run is collected.
    names = (
        "code",
        "docs",
        "driver",
        "limit",
        "registry",
        "scale",
        "settings",
        "shapes",
        "table",
        "yaml",
    )
    assert selection["files"] == [f"{TESTS}/test_{name}.py" for name in names]


def test_the_records_compiled_files_serve_another_checkout(
    repository: tuple[Path, Path], tmp_path: Path
) -> None:
    root, record = repository
    checkout = tmp_path / "checkout"
    _git(root, "clone", "-q", str(root), str(checkout))
    changed = checkout / TESTS / "test_limit.py"
    changed.write_text(changed.read_text().replace("test_nothing", "test_nothins"))
    select_tests.restore_bytecode(checkout, record)

    def compiled(source: Path) -> bool:
        """Whether a compiled file is there that Python takes for *source*'s."""
        stat = source.stat()
        expected = struct.pack("<II", int(stat.st_mtime), stat.st_size)
        return any(
            file.read_bytes()[8:16] == expected
            for file in (source.parent / "__pycache__").glob(f"{source.stem}.*.pyc")
        )

    assert compiled(checkout / TESTS / "test_code.py")
    assert compiled(checkout / SRC / "code.py")
    assert not compiled(changed)


def test_a_file_changed_since_the_record_is_collected(
    repository: tuple[Path, Path], tmp_path: Path
) -> None:
    """It may have tests the record does not know, merged by another pull request."""
    root, record = repository
    with (root / TESTS / "test_docs.py").open("a") as file:
        file.write("\n\ndef test_new():\n    pass\n")
    _git(root, "add", "-A")
    output = tmp_path / "left_out.json"
    _git(root, "commit", "-q", "-m", "merged since")
    try:
        select_tests.write_selection(root, record, "HEAD", output)
    finally:
        _git(root, "reset", "-q", "--hard", "HEAD~1")
    selection = json.loads(output.read_text())
    assert f"{TESTS}/test_docs.py" not in selection["files"]
    assert f"{TESTS}/test_limit.py" in selection["files"]


@pytest.mark.parametrize(
    ("source", "fixed"),
    [
        ("def test_a():\n    pkg.code()\n", True),
        (
            "import math\n_X = [math.pi]\n@mark.parametrize('x', _X)\ndef t(x): ...\n",
            True,
        ),
        ("from pkg import X\n@mark.parametrize('x', X)\ndef t(x): ...\n", False),
        ("import pkg.a\n@mark.parametrize('x', [pkg.a.X])\ndef t(x): ...\n", False),
        # Through the file's own names.
        (
            "from pathlib import Path\ndef f():\n    return [*Path().glob('*')]\n"
            "_X = f()\n@mark.parametrize('x', _X)\ndef t(x): ...\n",
            False,
        ),
        ("from . import X\n@pytest.fixture(params=X)\ndef f(x): ...\n", False),
        ("def pytest_generate_tests(metafunc): ...\n", False),
    ],
)
def test_a_file_has_fixed_tests_if_nothing_outside_it_adds_to_them(
    source: str, fixed: bool
) -> None:
    assert select_tests._has_fixed_tests(source) is fixed


def test_a_run_leaves_out_the_selections_tests_and_files(tmp_path: Path) -> None:
    for name in ("one", "two"):
        (tmp_path / f"test_{name}.py").write_text(
            "def test_a():\n    pass\n\n\ndef test_b():\n    pass\n"
        )
    # Collecting it would be an error.
    (tmp_path / "test_ignored.py").write_text("raise RuntimeError\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps({"tests": ["test_one.py::test_a"], "files": ["test_ignored.py"]})
    )
    (tmp_path / "conftest.py").write_text(
        "from pathlib import Path\n\nimport select_tests\n\n\n"
        "def pytest_configure(config):\n"
        "    root = Path(__file__).parent\n"
        "    config.pluginmanager.register(\n"
        "        select_tests.Selection(root, root / 'selection.json')\n"
        "    )\n"
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:testmon", "-n", "2"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(select_tests.__file__).parent),
        },
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "3 passed" in run.stdout


def test_without_a_record_every_test_runs(tmp_path: Path) -> None:
    output = tmp_path / "left_out.json"
    summary = select_tests.write_selection(tmp_path, tmp_path / "none", "HEAD", output)
    assert summary.startswith("Running every test: no usable record")
    assert json.loads(output.read_text()) == {"tests": [], "files": []}
