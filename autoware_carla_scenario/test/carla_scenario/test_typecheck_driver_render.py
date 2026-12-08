"""The rendering of the check's driver, without checking it (#2511).

The generated driver (``typecheck/driver.py``) and what ``scenario-check``
reports without ty (``typecheck/cli.py``).
"""

from __future__ import annotations

import dataclasses
import enum
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import pytest

from autoware_carla_scenario.typecheck import cli
from autoware_carla_scenario.typecheck.driver import _field_hints, render_driver

if TYPE_CHECKING:
    from not_installed_anywhere import Actor  # resolved by no get_type_hints()


class _Scenario:
    pass


def _by_key(driver: Any) -> dict[str, str]:
    lines = driver.source.splitlines()
    return {key: lines[line - 1].strip() for line, key in driver.config_lines.items()}


# ---------------------------------------------------------------------------
# 1. A rendered class is imported under a name of its own
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class EgoConfig:  # the framework's driver text builds its own `EgoConfig`
    speed: float = 1.0


class Mode(enum.Enum):
    A = "a"


#: Another `Mode`, of another module.
OtherMode = enum.Enum("Mode", {"B": "b"}, module="other_package.modes")  # type: ignore[misc]


@dataclasses.dataclass
class _Shadowing:
    ego: EgoConfig = dataclasses.field(default_factory=EgoConfig)
    mode: Mode = Mode.A
    other: Any = OtherMode.B  # type: ignore[attr-defined]

    def __post_init__(self) -> None:
        if isinstance(self.ego, dict):
            self.ego = EgoConfig(**self.ego)


def test_a_class_named_as_another_is_imported_under_an_alias() -> None:
    driver = render_driver(
        _Scenario,
        _Shadowing,
        {"ego": {"speed": 2.0}, "mode": Mode.A, "other": OtherMode.B},  # type: ignore[attr-defined]
    )
    lines = driver.source.splitlines()
    # The framework's EgoConfig still builds the ego; the package's is aliased.
    assert "        EgoConfig(SpawnTransform(carla.Transform()))," in lines
    assert f"from {__name__} import EgoConfig as _acs_cls3_EgoConfig" in lines
    assert f"from {__name__} import Mode" in lines
    assert "from other_package.modes import Mode as _acs_cls5_Mode" in lines
    assert "    config.ego = _acs_cls3_EgoConfig(" in lines
    by_key = _by_key(driver)
    assert by_key["scenario.mode"] == "config.mode = Mode.A"
    assert by_key["scenario.other"] == "config.other = _acs_cls5_Mode.B"


def test_an_unshadowed_class_keeps_its_own_name() -> None:
    @dataclasses.dataclass
    class Plain:
        mode: Mode = Mode.A

    driver = render_driver(_Scenario, Plain, {"mode": Mode.A})
    assert f"from {__name__} import Mode" in driver.source.splitlines()
    assert "_acs_cls" not in driver.source


# ---------------------------------------------------------------------------
# 2. A value is rendered as the type the config holds
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Tuples:
    pos: tuple[float, int] = (0.0, 0)
    pts: tuple[float, ...] = ()
    empty: tuple[()] = ()

    def __post_init__(self) -> None:
        self.pos = tuple(self.pos)  # type: ignore[assignment]
        self.pts = tuple(self.pts)
        self.empty = tuple(self.empty)  # type: ignore[assignment]


def test_a_tuple_stays_a_tuple_typed_per_item() -> None:
    driver = render_driver(
        _Scenario, _Tuples, {"pos": [1.0, 2], "pts": [1, 2], "empty": []}
    )
    assert _by_key(driver) == {
        # tuple[float, int]: each item of its own type, not args[0].
        "scenario.pos": "config.pos = (1.0, 2)",
        # tuple[float, ...]: an int for a float item is a float.
        "scenario.pts": "config.pts = (1.0, 2.0)",
        # An empty tuple is a tuple.
        "scenario.empty": "config.empty = ()",
    }


@dataclasses.dataclass
class _Point:
    x: float = 0.0


@dataclasses.dataclass
class _PointTuple:
    points: tuple[_Point, ...] = ()

    def __post_init__(self) -> None:
        self.points = tuple(
            _Point(**p) if isinstance(p, dict) else p for p in self.points
        )


def test_a_tuple_of_dataclasses_is_rendered_from_its_mappings() -> None:
    # The config made each mapping a `_Point`: each is built field by field,
    # an int for its float field a float.
    driver = render_driver(_Scenario, _PointTuple, {"points": [{"x": 1}]})
    lines = driver.source.splitlines()
    assert "    config.points = (_Point(" in lines
    assert "x=1.0," in lines


# ---------------------------------------------------------------------------
# 3. One annotation that does not resolve drops that field's hint only
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Leg:
    speed: float = 1.0


@dataclasses.dataclass
class _TypeCheckingOnly:
    leg: _Leg = dataclasses.field(default_factory=_Leg)
    timeout_seconds: float = 30.0
    actor: Optional[Actor] = None

    def __post_init__(self) -> None:
        if isinstance(self.leg, dict):
            self.leg = _Leg(**self.leg)


def test_an_unresolvable_annotation_leaves_the_other_fields_typed() -> None:
    driver = render_driver(
        _Scenario, _TypeCheckingOnly, {"leg": {"speed": 2}, "timeout_seconds": 3}
    )
    lines = driver.source.splitlines()
    # The nested dataclass is built, not passed as a dict, and an int for a
    # float field is still a float.
    assert "    config.leg = _Leg(" in lines
    assert "speed=2.0," in lines
    assert "    config.timeout_seconds = 3.0" in lines


def test_a_dataclass_the_config_holds_is_rendered_as_its_type() -> None:
    @dataclasses.dataclass
    class Untyped:
        leg: Any = None

        def __post_init__(self) -> None:
            if isinstance(self.leg, dict):
                self.leg = _Leg(**self.leg)

    driver = render_driver(_Scenario, Untyped, {"leg": {"speed": 2.0}})
    assert "    config.leg = _Leg(" in driver.source.splitlines()


def test_a_base_field_resolves_in_its_own_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The subclass's module has a `Pose` of its own and a TYPE_CHECKING-only
    # name, so the field `pose` its base declares is resolved on its own: in
    # the base's module, where `Pose` is the base's.
    package = tmp_path / "acs_mro_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "base.py").write_text(
        "from __future__ import annotations\n"
        "import dataclasses\n"
        "@dataclasses.dataclass\n"
        "class Pose:\n"
        "    x: float = 0.0\n"
        "@dataclasses.dataclass\n"
        "class Base:\n"
        "    pose: Pose = dataclasses.field(default_factory=Pose)\n"
    )
    (package / "config.py").write_text(
        "from __future__ import annotations\n"
        "import dataclasses\n"
        "from typing import TYPE_CHECKING, Optional\n"
        "from acs_mro_pkg.base import Base\n"
        "if TYPE_CHECKING:\n"
        "    from not_installed_anywhere import Actor\n"
        "@dataclasses.dataclass\n"
        "class Pose:\n"
        "    y: int = 0\n"
        "@dataclasses.dataclass\n"
        "class Config(Base):\n"
        "    actor: Optional[Actor] = None\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("acs_mro_pkg", "acs_mro_pkg.base", "acs_mro_pkg.config"):
        # Unimported again after the test.
        monkeypatch.delitem(sys.modules, name, raising=False)
    from acs_mro_pkg import base, config  # type: ignore[import-not-found]

    assert _field_hints(config.Config)["pose"] is base.Pose


# ---------------------------------------------------------------------------
# 4. A wrong control is reported without ty
# ---------------------------------------------------------------------------


def _no_ty() -> None:
    return None


def test_a_bad_control_fails_the_check_without_ty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "ty_binary", _no_ty)
    code = cli.main(
        ["scenario=cut_in/left", "controls.vehicle_ahead_gap_m.target=bogus"]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert (
        "[FAILED] cut_in/left: controls.vehicle_ahead_gap_m.target: expected one of"
        in captured.out
    )
    assert "Traceback" not in captured.out + captured.err


def test_without_ty_good_controls_still_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "ty_binary", _no_ty)
    code = cli.main(["scenario=cut_in/left"])
    assert code == 2
    assert "ty" in capsys.readouterr().err
