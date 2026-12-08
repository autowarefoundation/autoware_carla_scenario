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
import re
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
from autoware_carla_scenario.typecheck import mypy_pass
from autoware_carla_scenario.typecheck.carla_stubs import carla_stub_root
from autoware_carla_scenario.typecheck.mypy_pass import MypyFailed, mypy_findings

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
        mypy_findings([tmp_path / "x.py"], stub_root=None, cwd=tmp_path, timeout=5)


def test_mypy_findings_trims_mypy_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_mypy(monkeypatch, 2, "".join(f"x.py: error: line {i}\n" for i in range(50)))
    with pytest.raises(MypyFailed) as info:
        mypy_findings([tmp_path / "x.py"], stub_root=None, cwd=tmp_path, timeout=5)
    assert "line 0" in str(info.value)
    assert "line 49" not in str(info.value)
    assert "more lines" in str(info.value)


@pytest.mark.parametrize(
    ("returncode", "stdout", "kept"),
    [
        (0, "", 0),
        # A located error of a code ty reports: mypy checked, nothing kept.
        (1, "x.py:3:5: error: Incompatible return value  [return-value]\n", 0),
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
    found = mypy_findings([tmp_path / "x.py"], stub_root=None, cwd=tmp_path, timeout=5)
    assert len(found) == kept


# ---------------------------------------------------------------------------
# The CARLA stubs
# ---------------------------------------------------------------------------


def _carla_stub(tmp_path: Path) -> str:
    root = carla_stub_root(tmp_path)
    assert root is not None
    return (root / "typesafe_carla-stubs" / "carla" / "__init__.pyi").read_text()


def test_the_carla_stubs_are_strict(tmp_path: Path) -> None:
    stub = _carla_stub(tmp_path)
    # No catch-all: a misspelled CARLA name is an error, not Any.
    assert "def __getattr__" not in stub
    assert "class World" in stub
    assert "def get_map(self" in stub


def test_the_actor_stub_has_the_compat_shortcuts(tmp_path: Path) -> None:
    # typesafe_carla's Actor holds its subclasses' common methods; code calls
    # them on an Actor the world returns, so the stub has them too.
    stub = _carla_stub(tmp_path)
    actor = stub[stub.index("\nclass Actor:") :]
    actor = actor[: actor.index("\nclass ", 1)]
    assert "def apply_control(self" in actor


# ---------------------------------------------------------------------------
# The framework itself
# ---------------------------------------------------------------------------


def test_the_framework_passes_the_library_check() -> None:
    result = typecheck_library()
    assert result.ok, _errors(result)
