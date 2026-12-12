"""``scenario-check``: what a command line that does not compose prints (#532)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from autoware_carla_scenario.typecheck.cli import main


def test_a_misspelled_override_key_is_named_with_a_suggestion(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["scenario=intersection_passing/straight", "scenario.timout_seconds=3"])
    err = capsys.readouterr().err
    assert code == 2
    assert "could not override 'scenario.timout_seconds'" in err
    assert "did you mean 'scenario.timeout_seconds'?" in err
    assert "+scenario.timout_seconds=3" in err
    assert "Traceback" not in err


# Two `scenario=`: it used to check the last alone and exit 0, as if both
# had passed (#3144).  Refused before anything is composed or checked.
def test_a_repeated_scenario_argument_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["scenario=cut_in/left", "scenario=lane_change/left"])
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        "Error: scenario= is given more than once "
        "(scenario=cut_in/left, scenario=lane_change/left)" in captured.err
    )
    assert "scenario='**/left'" in captured.err


def test_an_unknown_scenario_config_lists_the_existing_ones(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["scenario=intersection_passing/straigth"])
    captured = capsys.readouterr()
    assert code == 2
    assert "did you mean: intersection_passing/straight" in captured.err
    assert "intersection_passing/straight" in captured.err


def test_an_unknown_scenario_name_lists_the_known_names(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["scenario=intersection_passing/straight", "scenario.name=other"])
    out = capsys.readouterr().out
    assert code == 1
    assert "unknown scenario name 'other'" in out
    assert "known names:" in out


def test_hydra_full_error_shows_the_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hydra.errors import HydraException  # noqa: PLC0415

    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    with pytest.raises(HydraException):
        main(["scenario=intersection_passing/straight", "scenario.timout_seconds=3"])


# `controls:` (#546): each is reported with its config path, by the check and
# by the expansion, never as a traceback.
_BAD_CONTROLS = [
    (
        "+controls.vehicle_ahead_gap_m.range=abc",
        "controls.vehicle_ahead_gap_m.range: expected [low, high]",
    ),
    (
        "+controls.vehicle_ahead_gap_m.range=[30,2]",
        "controls.vehicle_ahead_gap_m.range: expected [low, high] with low <= high",
    ),
    (
        "controls.vehicle_ahead_gap_m.target=bogus",
        "controls.vehicle_ahead_gap_m.target: expected one of",
    ),
    (
        "controls.vehicle_ahead_gap_m.key=scenario.nonexistent",
        "controls.vehicle_ahead_gap_m.key: 'scenario.nonexistent' is not a key",
    ),
    (
        "controls.vehicle_ahead_gap_m.quantity=5",
        "controls.vehicle_ahead_gap_m.quantity: expected the name of a quantity",
    ),
    (
        "controls.vehicle_ahead_gap_m=5",
        "controls.vehicle_ahead_gap_m: expected a key or a mapping, got 5",
    ),
    (
        "+controls.vehicle_ahead_gap_m.rnge=[2,3]",
        "controls.vehicle_ahead_gap_m.rnge: unknown field (did you mean 'range'?)",
    ),
]


@pytest.mark.parametrize(("override", "expected"), _BAD_CONTROLS)
def test_a_bad_control_fails_the_check_with_its_path(
    override: str, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["scenario=cut_in/left", override])
    captured = capsys.readouterr()
    assert code == 1
    assert f"[FAILED] cut_in/left: {expected}" in captured.out
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize(("override", "expected"), _BAD_CONTROLS)
def test_a_bad_control_fails_the_expansion_with_its_path(
    override: str, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples.expand import main as expand  # noqa: PLC0415

    code = expand(["scenario=cut_in/left", "+sweep.odd_sample.count=2", override])
    captured = capsys.readouterr()
    assert code == 1
    assert f"cut_in/left: {expected}" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_an_unknown_measure_is_a_warning_with_a_suggestion() -> None:
    from autoware_carla_scenario.odd.controls import validate_controls  # noqa: PLC0415

    found = validate_controls({"vehicle_ahead_gap": {"key": "scenario.npc_gap_m"}})
    assert [(d.path, d.severity) for d in found] == [
        ("controls.vehicle_ahead_gap", "warning")
    ]
    assert "did you mean 'vehicle_ahead_gap_m'?" in found[0].message


@pytest.mark.parametrize(
    ("field", "pair", "shown"),
    [
        ("range", [math.nan, 1.0], "[nan, 1.0]"),
        ("range", [0.0, math.nan], "[0.0, nan]"),
        ("limits", [math.nan, None], "[nan, None]"),
        ("limits", [None, math.nan], "[None, nan]"),
    ],
)
def test_a_nan_end_of_a_control_pair_is_refused(
    field: str, pair: list[Any], shown: str
) -> None:
    """A NaN end compares false with the other, so ``low > high`` let it
    through to fail when the knob is built (#2134)."""
    from omegaconf import OmegaConf  # noqa: PLC0415

    from autoware_carla_scenario.odd.controls import validate_controls  # noqa: PLC0415

    cfg = OmegaConf.create({"scenario": {"npc_gap_m": 1.0}})
    spec = {"key": "scenario.npc_gap_m", field: pair}
    found = validate_controls({"vehicle_ahead_gap_m": spec}, cfg)
    assert [(d.path, d.message, d.severity) for d in found] == [
        (
            f"controls.vehicle_ahead_gap_m.{field}",
            f"expected [low, high] with low <= high, got {shown}",
            "error",
        )
    ]


@pytest.mark.parametrize(
    ("field", "pair"),
    [
        ("range", [0.0, 1.0]),
        ("range", [1.0, 1.0]),
        ("range", [0.0, math.inf]),
        ("limits", [0.0, None]),
        ("limits", [None, None]),
        ("limits", [-math.inf, 3.0]),
    ],
)
def test_a_control_pair_with_low_up_to_high_is_taken(
    field: str, pair: list[Any]
) -> None:
    from omegaconf import OmegaConf  # noqa: PLC0415

    from autoware_carla_scenario.odd.controls import validate_controls  # noqa: PLC0415

    cfg = OmegaConf.create({"scenario": {"npc_gap_m": 1.0}})
    spec = {"key": "scenario.npc_gap_m", field: pair}
    assert validate_controls({"vehicle_ahead_gap_m": spec}, cfg) == []


def test_the_shipped_controls_are_valid() -> None:
    from omegaconf import OmegaConf  # noqa: PLC0415

    from autoware_carla_scenario.examples import run  # noqa: PLC0415
    from autoware_carla_scenario.odd.controls import validate_controls  # noqa: PLC0415

    for name in run._resolve_scenario_glob("**/*"):
        cfg = run._compose_config(name, [])
        node = OmegaConf.select(cfg, "controls")
        controls = None if node is None else OmegaConf.to_container(node, resolve=True)
        assert validate_controls(controls, cfg) == [], name


def test_a_key_with_a_null_or_mandatory_value_is_a_key_of_the_config() -> None:
    from omegaconf import OmegaConf  # noqa: PLC0415

    from autoware_carla_scenario.odd.controls import validate_controls  # noqa: PLC0415

    cfg = OmegaConf.create({"scenario": {"empty": None, "must": "???", "x": 1}})
    for key in ("scenario.empty", "scenario.must", "scenario.x"):
        assert validate_controls({"vehicle_ahead_gap_m": key}, cfg) == [], key
    found = validate_controls({"vehicle_ahead_gap_m": "scenario.nope"}, cfg)
    assert [d.path for d in found] == ["controls.vehicle_ahead_gap_m.key"]


def test_a_weak_resemblance_is_not_suggested() -> None:
    from omegaconf import OmegaConf  # noqa: PLC0415

    from autoware_carla_scenario.odd.controls import validate_controls  # noqa: PLC0415

    cfg = OmegaConf.create({"scenario": {"side": "left", "npc_gap_m": 1.0}})
    far = validate_controls({"vehicle_ahead_gap_m": "scenario.nonexistent"}, cfg)
    assert "did you mean" not in far[0].message
    near = validate_controls({"vehicle_ahead_gap_m": "scenario.npc_gap"}, cfg)
    assert "did you mean 'scenario.npc_gap_m'?" in near[0].message


# A check that raises (#2091) fails its config only: the others are still
# checked and reported, and the exit status is that of a failed check.
def _fake_ty() -> str:
    return "/nonexistent/ty"


def test_a_checker_error_fails_its_config_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415
    from autoware_carla_scenario.typecheck.check import (  # noqa: PLC0415
        TypeCheckResult,
    )

    def check(name: str, scenario: object) -> TypeCheckResult:
        if dict(scenario)["side"] == "left":  # type: ignore[call-overload]
            raise RuntimeError("boom")
        return TypeCheckResult(name, ok=True)

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_registered", check)
    code = main(["scenario=cut_in/*"])
    captured = capsys.readouterr()
    assert code == 1
    assert "[FAILED] cut_in/left: checker error: RuntimeError: boom" in captured.out
    assert "[ok] cut_in/right" in captured.out
    assert "1 of 2 scenario config(s) failed the static check" in captured.out
    assert "Traceback" not in captured.out
    assert "Traceback" in captured.err


def test_a_library_checker_error_is_a_failed_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    def library(modules: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_library", library)
    code = main(["--library"])
    captured = capsys.readouterr()
    assert code == 1
    assert "[FAILED] library check: checker error: RuntimeError: boom" in captured.out
    assert "Traceback" in captured.err


def test_every_config_of_a_glob_that_does_not_compose_is_named(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # As scenario-expand reports them (#2249): each failure, headed by its
    # config, not only the first.
    code = main(["scenario=cut_in/*", "scenario.timout_seconds=3"])
    err = capsys.readouterr().err
    assert code == 2
    assert "Error: cut_in/left: " in err
    assert "Error: cut_in/right: " in err


def test_a_skipped_config_is_not_a_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415
    from autoware_carla_scenario.typecheck.check import (  # noqa: PLC0415
        TypeCheckResult,
    )

    def check(name: str, scenario: object) -> TypeCheckResult:
        if dict(scenario)["side"] == "left":  # type: ignore[call-overload]
            return TypeCheckResult(name, ok=True, skipped="no source file")
        return TypeCheckResult(name, ok=True)

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_registered", check)
    code = main(["scenario=cut_in/*"])
    out = capsys.readouterr().out
    assert code == 2
    assert "[SKIPPED] cut_in/left" in out
    assert "[ok] cut_in/right" in out
    assert "1 of 2 scenario config(s) could not be checked" in out


def test_a_skipped_library_check_is_not_a_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # As a skipped config (#2249): no verdict, so not exit 0.
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415
    from autoware_carla_scenario.typecheck.check import (  # noqa: PLC0415
        TypeCheckResult,
    )

    def library(modules: object) -> TypeCheckResult:
        return TypeCheckResult("library", ok=True, skipped="no CARLA API to check: x")

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_library", library)
    code = main(["--library"])
    out = capsys.readouterr().out
    assert code == 2
    assert "[SKIPPED] library: static check skipped" in out


# The command line (#2333): its flags, the overrides it passes on, the
# modules --library refuses before any ty, and Ctrl-C.
def _no_ty_lookup() -> object:
    raise AssertionError("ty is not looked for")


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        (["--libary"], "--libary"),
        (["scenario=cut_in/left", "--cfg", "job"], "--cfg"),
        (["--resume-from=3"], "--resume-from"),
        (["--library", "--verbose"], "--verbose"),
        (["--library", "autoware_carla_scenario.kinematics.vector", "-x"], "-x"),
        (
            ["--library=autoware_carla_scenario.nope"],
            "--library=autoware_carla_scenario.nope",
        ),
    ],
)
def test_a_flag_it_does_not_take_is_refused(
    argv: list[str],
    flag: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    monkeypatch.setattr(cli, "ty_binary", _no_ty_lookup)
    code = main(argv)
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err == f"Error: scenario-check does not take {flag}\n"
    assert captured.out == ""


def test_an_unknown_scenario_name_fails_without_looking_for_ty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Exit 1, never 2 for a missing ty (#2605): nothing is to be checked, so
    # ty is not even looked for.
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    monkeypatch.setattr(cli, "ty_binary", _no_ty_lookup)
    code = main(["scenario=cut_in/left", "scenario.name=acs_no_such_scenario"])
    out = capsys.readouterr().out
    assert code == 1
    assert "[FAILED] cut_in/left: unknown scenario name 'acs_no_such_scenario'" in out
    assert "1 of 1 scenario config(s) failed the static check" in out


def test_a_run_of_custom_builders_only_needs_no_ty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.registry import (  # noqa: PLC0415
        register_scenario_builder,
        unregister_scenario,
    )
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    monkeypatch.setattr(cli, "ty_binary", _no_ty_lookup)
    register_scenario_builder("acs_custom_builder_case", lambda *a, **k: None)  # type: ignore[arg-type]
    try:
        code = main(["scenario=cut_in/left", "scenario.name=acs_custom_builder_case"])
    finally:
        unregister_scenario("acs_custom_builder_case")
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert (
        "cut_in/left: 'acs_custom_builder_case' has a custom builder: not checked"
        in captured.out
    )


def test_hydra_overrides_are_passed_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415
    from autoware_carla_scenario.typecheck.check import (  # noqa: PLC0415
        TypeCheckResult,
    )

    checked: list[dict[str, Any]] = []

    def check(name: str, scenario: object) -> TypeCheckResult:
        checked.append(dict(scenario))  # type: ignore[call-overload]
        return TypeCheckResult(name, ok=True)

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_registered", check)
    code = main(
        [
            "scenario=cut_in/left",
            "+scenario.extra_key=1",
            "++scenario.timeout_seconds=5",
            "~scenario.hold_seconds",
        ]
    )
    captured = capsys.readouterr()
    out = captured.out
    assert code == 0, captured.err
    assert "[ok] cut_in/left" in out
    [scenario] = checked
    assert scenario["extra_key"] == 1
    assert scenario["timeout_seconds"] == 5
    assert "hold_seconds" not in scenario


def test_a_library_module_it_refuses_fails_before_any_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Exit 1, never 2 for a missing ty (#2288).
    from autoware_carla_scenario.typecheck import check  # noqa: PLC0415

    def checked(*_: object, **__: object) -> object:
        raise AssertionError("nothing is checked")

    monkeypatch.setattr(check, "_check", checked)
    code = main(["--library", "autoware_carla_scenario.nope"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out.startswith("[FAILED] ")
    assert (
        "autoware_carla_scenario.nope is not a module of autoware_carla_scenario"
        in captured.out
    )


def test_ctrl_c_prints_one_line_and_exits_130(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    def library(modules: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_library", library)
    code = main(["--library"])
    captured = capsys.readouterr()
    assert code == 130
    assert captured.err == "scenario-check: interrupted\n"
    assert captured.out == ""


# An interpolation in `controls:` that does not resolve used to raise out of
# scenario-check, and no config was checked (#3458): it fails its config only,
# as scenario-expand reports it, and the others are still checked.
def test_controls_that_do_not_resolve_fail_their_config_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415
    from autoware_carla_scenario.typecheck.check import (  # noqa: PLC0415
        TypeCheckResult,
    )

    checked: list[str] = []

    def check(name: str, scenario: object) -> TypeCheckResult:
        checked.append(name)
        return TypeCheckResult(name, ok=True)

    monkeypatch.setattr(cli, "ty_binary", _fake_ty)
    monkeypatch.setattr(cli, "typecheck_registered", check)
    # cut_in/left has an NPC lanelet, lane_change/left has none.
    code = main(
        [
            "scenario=**/left",
            "++controls.vehicle_ahead_relative_speed_kph.offset="
            "${scenario.npc_lanelet_id}",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    for config in ("lane_change/left", "lane_change_fail/left"):
        assert (
            f"[FAILED] {config}: controls: "
            "Interpolation key 'scenario.npc_lanelet_id' not found"
        ) in captured.out
    assert "[ok] cut_in/left" in captured.out
    assert checked == ["cut_in"]
    assert "2 of 3 scenario config(s) failed the static check" in captured.out
    assert "Traceback" not in captured.out + captured.err


def test_the_unresolved_offset_of_the_issue_fails_every_cut_in(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    monkeypatch.setattr(cli, "ty_binary", _no_ty_lookup)
    code = main(
        [
            "scenario=cut_in/*",
            "controls.vehicle_ahead_relative_speed_kph.offset=${ego.initial_speed_kph}",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    for config in ("cut_in/left", "cut_in/right"):
        assert (
            f"[FAILED] {config}: controls: "
            "Interpolation key 'ego.initial_speed_kph' not found"
        ) in captured.out
    assert "2 of 2 scenario config(s) failed the static check" in captured.out
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("~scenario.name", "scenario.name: is not set"),
        ("scenario.name=${nope}", "scenario.name: Interpolation key 'nope' not found"),
    ],
)
def test_a_scenario_name_that_does_not_resolve_fails_its_config(
    override: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    monkeypatch.setattr(cli, "ty_binary", _no_ty_lookup)
    code = main(["scenario=lane_change/left", override])
    captured = capsys.readouterr()
    assert code == 1
    assert f"[FAILED] lane_change/left: {expected}" in captured.out
    assert "1 of 1 scenario config(s) failed the static check" in captured.out
    assert "Traceback" not in captured.out + captured.err


# Any other `scenario.*` key that does not resolve is the config's failure,
# found before ty is looked for, not an error of the checker (#3458).
def test_a_scenario_key_that_does_not_resolve_fails_its_config_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.typecheck import cli  # noqa: PLC0415

    monkeypatch.setattr(cli, "ty_binary", _no_ty_lookup)
    code = main(["scenario=cut_in/*", "scenario.timeout_seconds=${nope}"])
    captured = capsys.readouterr()
    assert code == 1
    for config in ("cut_in/left", "cut_in/right"):
        assert (
            f"[FAILED] {config}: scenario: Interpolation key 'nope' not found"
        ) in captured.out
    assert "checker error" not in captured.out
    assert "2 of 2 scenario config(s) failed the static check" in captured.out
    assert "Traceback" not in captured.out + captured.err
