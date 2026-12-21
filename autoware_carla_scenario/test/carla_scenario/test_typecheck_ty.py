"""What the ty-based static check reports (docs/typecheck.md).

Each case puts one mistake into a copy of a built-in scenario, or into the
values of its config, and checks that ``typecheck_scenario`` fails on it --
and that the copy without the mistake passes. The mistakes are the kinds the
check exists for: a misspelled framework or CARLA method, a value of the
wrong type for a framework or CARLA parameter, a YAML value of the wrong type
or an unknown YAML key, a comparison that is always false and a ``%`` format
Python fails on.  The mypy pass behind the last two is checked on its own
too: a scenario package without ``__init__.py`` is checked, and a mypy that
stops on a blocking error is reported, not read as "nothing found" (#3136).
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.examples import configs
from autoware_carla_scenario.typecheck import (
    ty_binary,
    typecheck_library,
    typecheck_scenario,
)
from autoware_carla_scenario.typecheck import check, mypy_pass
from autoware_carla_scenario.typecheck.driver import Driver
from autoware_carla_scenario.typecheck.mypy_pass import (
    COPY_DIR,
    MypyFailed,
    mypy_findings,
)

pytestmark = pytest.mark.skipif(ty_binary() is None, reason="ty is not installed")

_EXAMPLES = Path(configs.__file__).resolve().parent
_SOURCE = (_EXAMPLES / "intersection_passing.py").read_text()
_HOOK = "    def is_done(self) -> bool:"


def _absolute(source: str) -> str:
    """*source* with its relative imports made absolute, to live elsewhere."""
    source = re.sub(r"^from \.\.", "from autoware_carla_scenario.", source, flags=re.M)
    return re.sub(
        r"^from \.", "from autoware_carla_scenario.examples.", source, flags=re.M
    )


def _helper(body: str) -> tuple[str, str]:
    """A method added before ``is_done``."""
    return (_HOOK, body + "\n" + _HOOK)


#: (name, (text of the scenario, what replaces it))
_MUTANTS = {
    "framework_method_typo": (
        "self.register_pass_condition(AndCondition(sticky_conditions))",
        "self.register_pass_conditon(AndCondition(sticky_conditions))",
    ),
    "framework_argument_type": (
        "value=cfg.min_speed_kmh / 3.6,",
        'value="fast",',
    ),
    "framework_unknown_keyword": (
        "rule=ComparisonRule.LESS_THAN,",
        "rule=ComparisonRule.LESS_THAN, treshold=1.0,",
    ),
    "optional_config_value_unguarded": (
        "        if cfg.min_speed_kmh is not None:\n",
        "        _x = cfg.min_speed_kmh / 3.6\n        if cfg.min_speed_kmh is not None:\n",
    ),
    "hook_return_type": (
        '    def is_done(self) -> bool:\n        """Always ``False``',
        '    def is_done(self) -> str:\n        return "no"\n\n'
        '    def _was_done(self) -> bool:\n        """Always ``False``',
    ),
    "carla_method_typo": _helper(
        "    def _probe(self, world: carla.World) -> None:\n"
        "        world.get_mapp()\n"
    ),
    "carla_argument_type": _helper(
        "    def _probe(self) -> carla.Location:\n"
        '        return carla.Location(x="a", y=0.0, z=0.0)\n'
    ),
    "carla_optional_unguarded": _helper(
        "    def _probe(self, world: carla.World, at: carla.Location) -> carla.Transform:\n"
        "        return world.get_map().get_waypoint(at, project_to_road=False).transform\n"
    ),
    "carla_compat_shortcut": _helper(
        "    def _probe(self, actor: carla.Actor) -> None:\n"
        "        actor.apply_control(carla.VehicleControl())\n"
    ),
    "always_false_comparison": _helper(
        "    def _probe(self, speed: float) -> bool:\n" '        return speed == "3"\n'
    ),
    "percent_format_arity": _helper(
        "    def _probe(self, x: int) -> str:\n" '        return "%d %d" % (x,)\n'
    ),
}


@pytest.fixture
def scenario_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[Any]:
    """Import a copy of the intersection-passing scenario, edited by the test."""
    package = f"acs_ty_{re.sub(r'[^0-9a-zA-Z]', '_', request.node.name)}"
    root = tmp_path / package
    root.mkdir()
    (root / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))

    def load(old: str | None = None, new: str = "", *, namespace: bool = False) -> type:
        """The scenario class, from a namespace package if *namespace*."""
        if namespace:
            (root / "__init__.py").unlink(missing_ok=True)
        source = _absolute(_SOURCE)
        if old is not None:
            assert source.count(old) == 1, old
            source = source.replace(old, new)
        (root / "scenario.py").write_text(source)
        sys.modules.pop(f"{package}.scenario", None)
        module = importlib.import_module(f"{package}.scenario")
        return module.IntersectionPassingScenario

    yield load
    for name in [n for n in sys.modules if n.split(".")[0] == package]:
        del sys.modules[name]


def _errors(result: Any) -> str:
    return result.format()


def test_the_unchanged_copy_passes(scenario_copy: Any) -> None:
    result = typecheck_scenario(scenario_copy(), configs.IntersectionPassingConfig)
    assert result.ok, _errors(result)


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_a_mistake_in_the_scenario_fails_the_check(
    name: str, scenario_copy: Any
) -> None:
    old, new = _MUTANTS[name]
    result = typecheck_scenario(
        scenario_copy(old, new), configs.IntersectionPassingConfig
    )
    assert not result.ok, name
    assert any(
        d.path is not None and d.path.endswith("scenario.py")
        for d in result.diagnostics
    ), _errors(result)


@pytest.mark.parametrize(
    ("values", "key"),
    [
        ({"timeout_seconds": "fast"}, "scenario.timeout_seconds"),
        ({"pass_on_last_lanelet": "no"}, "scenario.pass_on_last_lanelet"),
        ({"expected_route_lanelet_ids": ["a"]}, "scenario.expected_route_lanelet_ids"),
    ],
)
def test_a_yaml_value_of_the_wrong_type_is_named_by_its_key(
    values: dict[str, Any], key: str, scenario_copy: Any
) -> None:
    result = typecheck_scenario(
        scenario_copy(), configs.IntersectionPassingConfig, values
    )
    assert not result.ok
    assert key in _errors(result)


def test_an_unknown_yaml_key_fails_the_check(scenario_copy: Any) -> None:
    result = typecheck_scenario(
        scenario_copy(), configs.IntersectionPassingConfig, {"timeout_secondz": 3.0}
    )
    assert not result.ok
    assert "timeout_secondz" in _errors(result)


def test_good_yaml_values_pass(scenario_copy: Any) -> None:
    result = typecheck_scenario(
        scenario_copy(),
        configs.IntersectionPassingConfig,
        {"timeout_seconds": 3, "turn_direction": "left", "min_speed_kmh": 5.0},
    )
    assert result.ok, _errors(result)


# ---------------------------------------------------------------------------
# The mypy pass (#3136)
# ---------------------------------------------------------------------------

_MYPY_CODES = {
    "always_false_comparison": "comparison-overlap",
    "percent_format_arity": "str-format",
}


@pytest.mark.parametrize("namespace", [False, True], ids=["package", "namespace"])
@pytest.mark.parametrize("name", sorted(_MYPY_CODES))
def test_mypy_reports_its_codes_in_a_package_and_a_namespace_package(
    name: str, namespace: bool, scenario_copy: Any
) -> None:
    # Without --explicit-package-bases, mypy finds a namespace package's
    # module twice (as "scenario" and as "<package>.scenario") and stops.
    old, new = _MUTANTS[name]
    result = typecheck_scenario(
        scenario_copy(old, new, namespace=namespace),
        configs.IntersectionPassingConfig,
    )
    assert not result.ok, _errors(result)
    assert any(
        f"[{_MYPY_CODES[name]}]" in d.message
        and d.path is not None
        and d.path.endswith("scenario.py")
        for d in result.diagnostics
    ), _errors(result)
    assert not result.warnings, _errors(result)


def test_an_unchanged_namespace_package_passes(scenario_copy: Any) -> None:
    result = typecheck_scenario(
        scenario_copy(namespace=True), configs.IntersectionPassingConfig
    )
    assert result.ok, _errors(result)
    assert not result.warnings, _errors(result)


def test_a_directory_holding_the_package_does_not_name_its_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #3954: `python -m` at a repository's root puts the root first on
    # sys.path. The framework's repository holds the package under
    # autoware_carla_scenario/src/, and ty named a checked file after the
    # first search path it lies under: the root, under which the file's name
    # is autoware_carla_scenario.src.autoware_carla_scenario...; its relative
    # imports went unresolved. The same layout, for a scenario package:
    package = "acs_ty_workspace_member"
    repository = tmp_path / "repository"
    source = repository / package / "src"
    (source / package).mkdir(parents=True)
    (source / package / "__init__.py").write_text("")
    (source / package / "helper.py").write_text("SPEED_KMH = 30.0\n")
    (source / package / "scenario.py").write_text(
        _absolute(_SOURCE) + "\nfrom .helper import SPEED_KMH as SPEED_KMH\n"
    )
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.syspath_prepend(str(repository))
    try:
        module = importlib.import_module(f"{package}.scenario")
        found = check.search_paths(
            check.module_roots({Path(module.__file__ or ""): module.__name__})
        )
        assert found.index(source.resolve()) < found.index(repository.resolve())
        result = typecheck_scenario(
            module.IntersectionPassingScenario, configs.IntersectionPassingConfig
        )
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == package]:
            del sys.modules[name]
    assert result.ok, _errors(result)
    assert not result.warnings, _errors(result)


@pytest.mark.parametrize(
    ("layout", "stray"),
    [
        *(
            ("package", stray)
            for stray in ("site", "html", "test", "docs", "yaml", "packaging")
        ),
        ("namespace", "packaging"),
        ("symlink", "packaging"),
    ],
)
def test_a_stray_directory_keeps_the_scenarios_search_path(
    layout: str, stray: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A repository's root holding a scenario package -- a regular one, a
    # namespace package or a symlink to one -- also holds directories that
    # are namespace portions of other names: mkdocs' site/, html/, test/,
    # docs/, a yaml/ of configs, a packaging/ of deb files. The root is the
    # scenario's search path all the same, as it is Python's.
    package = f"acs_ty_stray_{layout}_{stray}"
    repository = tmp_path / "repository"
    repository.mkdir()
    real = tmp_path / "real" if layout == "symlink" else repository
    (real / package).mkdir(parents=True)
    if layout != "namespace":
        (real / package / "__init__.py").write_text("")
    (real / package / "helper.py").write_text("SPEED_KMH = 30.0\n")
    (real / package / "scenario.py").write_text(
        _absolute(_SOURCE) + "\nfrom .helper import SPEED_KMH as SPEED_KMH\n"
    )
    if layout == "symlink":
        (repository / package).symlink_to(real / package, target_is_directory=True)
    (repository / stray).mkdir()
    (repository / stray / "README").write_text("")
    monkeypatch.syspath_prepend(str(repository))
    try:
        module = importlib.import_module(f"{package}.scenario")
        assert repository.resolve() in check.search_paths()
        result = typecheck_scenario(
            module.IntersectionPassingScenario, configs.IntersectionPassingConfig
        )
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == package]:
            del sys.modules[name]
    assert result.ok, _errors(result)
    assert not result.warnings, _errors(result)


def test_a_mypy_that_stops_is_reported_not_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario_copy: Any
) -> None:
    # A directory on sys.path holding typing_extensions.py (pip install
    # --target does that) makes mypy stop with exit status 2 before it
    # checks anything; ty is not affected.
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "typing_extensions.py").write_text("")
    monkeypatch.syspath_prepend(str(shadow))
    old, new = _MUTANTS["always_false_comparison"]
    result = typecheck_scenario(
        scenario_copy(old, new), configs.IntersectionPassingConfig
    )
    assert not any("[comparison-overlap]" in d.message for d in result.diagnostics)
    assert any(
        "mypy failed (exit status 2)" in w.message
        and 'shadows library module "typing_extensions"' in w.message
        and "always-False comparison" in w.message
        for w in result.warnings
    ), _errors(result)
    # A warning, as for a mypy timeout: it does not fail the check by itself.
    clean = typecheck_scenario(scenario_copy(), configs.IntersectionPassingConfig)
    assert clean.ok, _errors(clean)
    assert any("mypy failed" in w.message for w in clean.warnings), _errors(clean)
    assert "mypy failed (exit status 2)" in clean.format()


@pytest.mark.parametrize("namespace", [False, True], ids=["package", "namespace"])
def test_mypy_checks_a_scenario_installed_in_site_packages(
    namespace: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario_copy: Any,
) -> None:
    # An installed scenario package (a wheel in the packed image's venv) lies
    # in site-packages, next to typing_extensions.py and mypy_extensions.py,
    # and site-packages is no search path of the check's own (search_paths()
    # leaves out the interpreter's layout). Given a file there, mypy took
    # site-packages for user code, stopped on "shadows library module", and
    # the comparison went unreported. tmp_path stands for site-packages here:
    # on the interpreter's own path (PYTHONPATH, which ty and mypy read from
    # sys.executable), but not a search path the check adds.
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    # Real copies: mypy itself imports them, from PYTHONPATH too.
    for name in ("typing_extensions", "mypy_extensions"):
        source = importlib.util.find_spec(name)
        if source is None or source.origin is None:
            pytest.skip(f"{name} is not installed")
        shutil.copyfile(source.origin, tmp_path / f"{name}.py")
    every = check.search_paths
    monkeypatch.setattr(
        check,
        "search_paths",
        lambda first=(): [p for p in every(first) if p != tmp_path.resolve()],
    )
    old, new = _MUTANTS["always_false_comparison"]
    scenario_cls = scenario_copy(old, new, namespace=namespace)
    original = Path(sys.modules[scenario_cls.__module__].__file__ or "")
    result = typecheck_scenario(scenario_cls, configs.IntersectionPassingConfig)
    assert not result.warnings, _errors(result)
    assert len(result.diagnostics) == 1, _errors(result)
    # The finding names the installed file, not the copy mypy checked.
    assert any(
        "[comparison-overlap]" in d.message
        and d.path is not None
        and Path(d.path).resolve() == original.resolve()
        for d in result.diagnostics
    ), _errors(result)


def test_copies_are_laid_out_by_module_name(tmp_path: Path) -> None:
    site = tmp_path / "site"
    (site / "pkg" / "sub").mkdir(parents=True)
    (site / "pkg" / "__init__.py").write_text("# pkg")
    (site / "pkg" / "sub" / "mod.py").write_text("# mod")  # sub: a namespace
    (site / "ns").mkdir()
    (site / "ns" / "__init__.py").write_text("# ns")
    copies = mypy_pass._copy_modules(
        {
            site / "pkg" / "sub" / "mod.py": "pkg.sub.mod",
            site / "ns" / "__init__.py": "ns",
        },
        tmp_path / COPY_DIR,
    )
    out = tmp_path / COPY_DIR
    assert {c.relative_to(out).as_posix(): o for c, o in copies.items()} == {
        "pkg/sub/mod.py": site / "pkg" / "sub" / "mod.py",
        "pkg/__init__.py": site / "pkg" / "__init__.py",
        "ns/__init__.py": site / "ns" / "__init__.py",
    }
    assert not (out / "pkg" / "sub" / "__init__.py").exists()
    assert (out / "pkg" / "__init__.py").read_text() == "# pkg"


def test_a_copy_path_maps_back_to_its_original(tmp_path: Path) -> None:
    original = tmp_path / "site" / "pkg" / "mod.py"
    originals = {Path("pkg/mod.py"): original}
    # This run's copy, relative to cwd or absolute, and a copy of an earlier
    # run that mypy's cache replays: all name the original.
    for path in (
        f"{COPY_DIR}/pkg/mod.py",
        str(tmp_path / "acs-typecheck-now" / COPY_DIR / "pkg" / "mod.py"),
        f"/gone/acs-typecheck-old/{COPY_DIR}/pkg/mod.py",
    ):
        assert mypy_pass._original(path, originals) == str(original)
    assert mypy_pass._original("/elsewhere/driver.py", originals) == (
        "/elsewhere/driver.py"
    )


def test_a_replayed_driver_finding_names_this_checks_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The driver is no copy: it lies in mypy's cwd, the check's scratch
    # directory, so mypy prints, caches and replays its path relative to it,
    # the same in every check, and check.py resolves it against this check's
    # scratch directory (#3137).
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def run(scratch: Path) -> list[tuple[str, str, int]]:
        scratch.mkdir()
        driver = scratch / check.DRIVER_MODULE
        driver.write_text('x: int = 1\nok = x == "s"\n')
        return [
            (f.code, f.path, f.line)
            for f in mypy_findings([driver], cwd=scratch, timeout=300)
        ]

    expected = [("comparison-overlap", check.DRIVER_MODULE, 2)]
    assert run(tmp_path / "a") == expected
    assert any((tmp_path / "cache" / "autoware_carla_scenario" / "mypy").iterdir())
    shutil.rmtree(tmp_path / "a")
    b = tmp_path / "b"
    replayed = run(b)
    assert replayed == expected
    entry = {
        "check_name": "comparison-overlap",
        "description": "Non-overlapping equality check",
        "location": {
            "path": replayed[0][1],
            "positions": {"begin": {"line": 2, "column": 6}},
        },
    }
    # A driver line is named by the config key whose value is on it.
    driver = Driver('x: int = 1\nok = x == "s"\n', {2: "scenario.ok"})
    located = check._located(entry, b / check.DRIVER_MODULE, driver, b)
    assert (located.path, located.line) == ("scenario.ok", None)


def test_a_scenario_checked_from_a_second_place_names_its_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #3137 through the check: the same scenario package in A and B (a second
    # checkout, a copied template), A checked and deleted before B is.
    old, new = _MUTANTS["always_false_comparison"]
    source = _absolute(_SOURCE).replace(old, new)
    package = "acs_ty_cache_twice"
    for side in ("A", "B"):
        (tmp_path / side / package).mkdir(parents=True)
        (tmp_path / side / package / "__init__.py").write_text("")
        (tmp_path / side / package / "scenario.py").write_text(source)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def check_from(side: str) -> list[tuple[str | None, int | None]]:
        monkeypatch.syspath_prepend(str(tmp_path / side))
        for name in [n for n in sys.modules if n.split(".")[0] == package]:
            del sys.modules[name]
        module = importlib.import_module(f"{package}.scenario")
        result = typecheck_scenario(
            module.IntersectionPassingScenario, configs.IntersectionPassingConfig
        )
        sys.path.remove(str(tmp_path / side))
        return [
            (d.path, d.line)
            for d in result.diagnostics
            if "[comparison-overlap]" in d.message
        ]

    try:
        line = source.splitlines().index('        return speed == "3"') + 1
        assert check_from("A") == [
            (str(tmp_path / "A" / package / "scenario.py"), line)
        ]
        shutil.rmtree(tmp_path / "A")
        assert check_from("B") == [
            (str(tmp_path / "B" / package / "scenario.py"), line)
        ]
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == package]:
            del sys.modules[name]


def _fake_mypy(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str, stderr: str = ""
) -> None:
    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    monkeypatch.setattr(mypy_pass.subprocess, "run", run)


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr"),
    [
        (2, "x.py: error: Source file found twice under different module names", ""),
        (2, "", "mypy: error: unrecognized arguments"),
        (1, "x.py: error: something without a line\n", ""),
        (1, "", ""),
        (-11, "", ""),
    ],
)
def test_mypy_findings_raises_when_mypy_did_not_check(
    returncode: int,
    stdout: str,
    stderr: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_mypy(monkeypatch, returncode, stdout, stderr)
    with pytest.raises(MypyFailed, match=rf"exit status {returncode}\b"):
        mypy_findings([tmp_path / "x.py"], cwd=tmp_path, timeout=5)


def test_mypy_findings_trims_mypy_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_mypy(monkeypatch, 2, "".join(f"x.py: error: line {i}\n" for i in range(50)))
    with pytest.raises(MypyFailed) as info:
        mypy_findings([tmp_path / "x.py"], cwd=tmp_path, timeout=5)
    assert "line 0" in str(info.value)
    assert "line 49" not in str(info.value)
    assert "more lines" in str(info.value)


@pytest.mark.parametrize(
    ("returncode", "stdout", "kept"),
    [
        (0, "", 0),
        # A located error of a code ty reports: mypy checked, nothing kept.
        (1, "x.py:3:5: error: Incompatible return value  [return-value]\n", 0),
        # Located by line only (no --show-column-numbers in a user config).
        (1, "x.py:3: error: Incompatible return value  [return-value]\n", 0),
        (
            1,
            "x.py:3:5: error: Non-overlapping equality check  [comparison-overlap]\n",
            1,
        ),
    ],
)
def test_mypy_findings_reads_a_mypy_that_checked(
    returncode: int,
    stdout: str,
    kept: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_mypy(monkeypatch, returncode, stdout)
    found = mypy_findings([tmp_path / "x.py"], cwd=tmp_path, timeout=5)
    assert len(found) == kept


# ---------------------------------------------------------------------------
# The CARLA API: typesafe_carla's own annotations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        ("carla_method_typo", "missing-attribute"),
        ("carla_argument_type", "invalid-argument-type"),
        ("carla_optional_unguarded", "missing-union-attribute"),
        # A compatibility shortcut is an error, not ty's warning.
        ("carla_compat_shortcut", "deprecated"),
    ],
)
def test_a_carla_mistake_is_reported_by_its_rule(
    name: str, rule: str, scenario_copy: Any
) -> None:
    old, new = _MUTANTS[name]
    result = typecheck_scenario(
        scenario_copy(old, new), configs.IntersectionPassingConfig
    )
    assert any(f"[{rule}]" in d.message for d in result.diagnostics), _errors(result)


def test_the_narrowed_actor_passes(scenario_copy: Any) -> None:
    result = typecheck_scenario(
        scenario_copy(
            *_helper(
                "    def _probe(self, actor: carla.Actor) -> None:\n"
                "        actor.as_vehicle().apply_control(carla.VehicleControl())\n"
            )
        ),
        configs.IntersectionPassingConfig,
    )
    assert result.ok, _errors(result)


# ---------------------------------------------------------------------------
# The framework itself
# ---------------------------------------------------------------------------


def test_the_framework_passes_the_library_check() -> None:
    result = typecheck_library()
    assert result.ok, _errors(result)
