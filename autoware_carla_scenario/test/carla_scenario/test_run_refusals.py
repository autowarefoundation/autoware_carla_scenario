"""What the ``scenario`` command refuses before anything runs (#2089).

- ``launcher=slurm`` without ``scenario=``: a SLURM batch needs scenarios to
  run; @hydra.main used to run the default scenario here instead.
- ``--resume-from`` where nothing reads it: a single run or Hydra's basic
  sweeper used to run every case.
- ``ego.entity``, ``typecheck`` and the ego's lanelet ids: the pre-run check
  (:func:`check_run_config`, :func:`check_batch_configs`) refuses them, so a
  lanelet sweep and a glob batch refuse them before any case runs, and a
  fractional lanelet id is refused rather than truncated.
- A missing Rerun SDK is a :class:`RerunUnavailableError`, so the CLI exits 2.
- #2612: a batch naming two canvas files, a missing canvas, the flags a run
  reads under ``--help``, a failed ``~`` deletion, a glob matching nothing,
  ``--no-wait`` without SLURM and a launcher selected in a single run's config.
- #3144: ``scenario=`` given more than once with different values, of which
  only one would run.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

_CONCRETE = "intersection_passing/straight_3npc"


def _shipped(overrides: list[str]) -> Any:
    from .test_video_removed import _shipped as compose

    return compose(overrides)


def _main(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], **stubs: Any
) -> tuple[int | str | None, list[Any]]:
    """Run ``scenario`` with *argv*, with Hydra's entry point and the batch
    stubbed out: returns the exit code (``None`` when it returned) and what
    the stubs were called with."""
    from autoware_carla_scenario.examples import run

    calls: list[Any] = []

    def hydra_main() -> None:
        calls.append(("hydra", list(sys.argv)))

    def run_batch(names: list[str], overrides: list[str], **kwargs: Any) -> None:
        calls.append(("batch", names, kwargs))

    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "_hydra_main", hydra_main)
    monkeypatch.setattr(run, "run_batch", run_batch)
    monkeypatch.setattr(run, "_reserve_hydra_output_dir", lambda argv: (argv, None))
    for name, value in stubs.items():
        monkeypatch.setattr(run, name, value)
    monkeypatch.delenv("SWEEP_RESUME_FROM", raising=False)
    monkeypatch.setattr(sys, "argv", ["scenario", *argv])
    try:
        run.main()
    except SystemExit as exc:
        return exc.code, calls
    return None, calls


# ---------------------------------------------------------------------------
# scenario= given more than once (#3144)
# ---------------------------------------------------------------------------


# A Hydra list is suggested only where one runs: a SLURM or Flyte batch reads
# `scenario=a,b` as one name and refuses it.
@pytest.mark.parametrize(
    ("argv", "lists"),
    [
        (["scenario=cut_in/left", "scenario=lane_change/left"], True),
        (["scenario=intersection_passing/*", "scenario=lane_change/*"], True),
        (["--multirun", "scenario=cut_in/left", "scenario=lane_change/left"], True),
        (
            ["scenario=cut_in/left", "launcher=slurm", "scenario=lane_change/left"],
            False,
        ),
        (
            ["--multirun", "scenario=a", "+launcher.type=flyte", "scenario=b"],
            False,
        ),
    ],
)
def test_a_repeated_scenario_argument_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, argv: list[str], lists: bool
) -> None:
    code, calls = _main(monkeypatch, argv)
    assert code == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "Error: scenario= is given more than once (" in err
    assert "scenario='**/left'" in err
    assert ("--multirun scenario=a,b" in err) is lists


def test_a_hydra_list_of_scenarios_still_reaches_hydra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = ["--multirun", "scenario=cut_in/left,lane_change/left"]
    code, calls = _main(
        monkeypatch, argv, _select_backend_client=lambda first, remaining: None
    )
    assert code is None
    assert calls == [("hydra", ["scenario", *argv])]


# ---------------------------------------------------------------------------
# launcher=slurm without scenario=
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["launcher=slurm"],
        ["launcher=slurm", "--no-wait"],
        ["launcher.type=slurm"],
        ["--multirun", "launcher=slurm"],
    ],
)
def test_launcher_slurm_without_a_scenario_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, argv: list[str]
) -> None:
    code, calls = _main(monkeypatch, argv)
    assert code == 2
    assert calls == []
    assert "launcher=slurm runs a batch" in capsys.readouterr().err


def test_launcher_slurm_with_a_scenario_runs_a_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, calls = _main(monkeypatch, [f"scenario={_CONCRETE}", "launcher=slurm"])
    assert code is None
    assert [call[:2] for call in calls] == [("batch", [_CONCRETE])]


def test_launcher_slurm_help_still_reaches_hydra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, calls = _main(monkeypatch, ["launcher=slurm", "--help"])
    assert code is None
    assert [call[0] for call in calls] == ["hydra"]


# ---------------------------------------------------------------------------
# --resume-from where nothing reads it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        # A single run.
        [f"scenario={_CONCRETE}"],
        [],
        # Hydra's basic sweeper.
        ["--multirun", f"scenario={_CONCRETE}", "seed=1,2"],
        # The lanelet sweeper without --multirun: a single run.
        [f"scenario={_CONCRETE}", "hydra/sweeper=lanelet_constraint"],
    ],
)
def test_resume_from_is_refused_where_nothing_reads_it(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, argv: list[str]
) -> None:
    code, calls = _main(monkeypatch, [*argv, "--resume-from", "3"])
    assert code == 2
    assert calls == []
    assert capsys.readouterr().err.startswith("Error: --resume-from resumes a batch")


@pytest.mark.parametrize(
    "argv",
    [
        ["--multirun", f"scenario={_CONCRETE}", "hydra/sweeper=lanelet_constraint"],
        ["-m", f"scenario={_CONCRETE}", "+hydra/sweeper=lanelet_constraint"],
        [
            "hydra.mode=MULTIRUN",
            f"scenario={_CONCRETE}",
            "hydra/sweeper=lanelet_constraint",
        ],
    ],
)
def test_resume_from_reaches_the_lanelet_sweeper(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    import os

    seen: list[str | None] = []

    def hydra_main() -> None:
        seen.append(os.environ.get("SWEEP_RESUME_FROM"))

    code, _ = _main(monkeypatch, [*argv, "--resume-from", "3"], _hydra_main=hydra_main)
    assert code is None
    assert seen == ["3"]


@pytest.mark.parametrize(
    "argv",
    [
        ["scenario=intersection_passing/*"],
        ["--multirun", "scenario=intersection_passing/*"],
        [f"scenario={_CONCRETE}", "launcher=slurm"],
    ],
)
def test_resume_from_reaches_a_batch(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    code, calls = _main(monkeypatch, [*argv, "--resume-from", "3"])
    assert code is None
    assert len(calls) == 1 and calls[0][0] == "batch"
    assert calls[0][2]["resume_from"] == 3


def test_a_single_run_without_resume_from_reaches_hydra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, calls = _main(monkeypatch, [f"scenario={_CONCRETE}"])
    assert code is None
    assert [call[0] for call in calls] == ["hydra"]


# ---------------------------------------------------------------------------
# ego.entity, typecheck and the ego's lanelet ids in the pre-run check
# ---------------------------------------------------------------------------


def test_the_shipped_config_passes_the_new_checks() -> None:
    from autoware_carla_scenario.examples import run

    run.check_run_config(_shipped([]))
    run.check_run_config(
        _shipped(
            [
                "ego.spawn_lanelet_id=242.0",
                "ego.goal_lanelet_id='243'",
                "++ego.waypoint_lanelet_ids=[1,2.0]",
                "typecheck=off",
                "ego.entity=carla_driver",
            ]
        )
    )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("ego.entity=bogus", r"Unknown ego\.entity: 'bogus'"),
        ("typecheck=bogus", r"typecheck must be one of auto, required, off"),
        ("ego.spawn_lanelet_id=242.7", r"ego\.spawn_lanelet_id must be a whole number"),
        ("ego.spawn_lanelet_id=abc", r"ego\.spawn_lanelet_id must be a whole number"),
        ("ego.spawn_lanelet_id=true", r"ego\.spawn_lanelet_id must be a whole number"),
        ("ego.goal_lanelet_id=abc", r"ego\.goal_lanelet_id must be a whole number"),
        ("ego.goal_lanelet_id=243.5", r"ego\.goal_lanelet_id must be a whole number"),
        (
            "ego.waypoint_lanelet_ids=[1,abc]",
            r"ego\.waypoint_lanelet_ids\[1\] must be a whole number",
        ),
        (
            "ego.waypoint_lanelet_ids=[1.5]",
            r"ego\.waypoint_lanelet_ids\[0\] must be a whole number",
        ),
        (
            "ego.waypoint_lanelet_ids=[null]",
            r"ego\.waypoint_lanelet_ids\[0\] must be a lanelet id",
        ),
        ("ego.waypoint_lanelet_ids=abc", r"ego\.waypoint_lanelet_ids must be a list"),
    ],
)
def test_the_run_check_refuses(
    override: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.examples import run

    monkeypatch.delenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", raising=False)
    cfg = _shipped([f"++{override}"])
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(cfg)
    # And a batch, naming the case refused, before any case runs.
    with pytest.raises(run.RunConfigError, match=rf"^bad: {message}"):
        run.check_batch_configs([_shipped([]), cfg], ["good", "bad"])


def test_a_lanelet_sweep_refuses_them_before_any_case(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as sweeper

    cfg = _shipped(["ego.entity=bogus"])
    with pytest.raises(SystemExit) as exited:
        sweeper._refuse_before_forking(cfg)
    assert exited.value.code == 2
    assert "Unknown ego.entity: 'bogus'" in capsys.readouterr().err


def test_a_lanelet_sweep_refuses_a_hydra_sweep_override_with_one_line(
    capsys: Any,
) -> None:
    """#3740: given to every case as it is, it would fail each to compose."""
    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as sweeper

    with pytest.raises(SystemExit) as exited:
        sweeper._refuse_hydra_sweep_overrides(
            ["scenario=lane_change/left", "seed=1,2", "a=range(0,2)"]
        )
    assert exited.value.code == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(
        "Error: the lanelet_constraint sweeper does not expand Hydra sweep "
        "overrides (seed=1,2, a=range(0,2)): "
    )
    assert "sweep.constraints" in lines[0]
    # Overrides that sweep nothing pass.
    sweeper._refuse_hydra_sweep_overrides(["scenario=lane_change/left", "seed=1"])
    sweeper._refuse_hydra_sweep_overrides([])


def test_a_glob_batch_refuses_them_before_anything_is_built(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from autoware_carla_scenario.examples import run

    def build(*_: Any, **__: Any) -> Any:
        raise AssertionError("nothing is built")

    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "build_scenario", build)
    monkeypatch.setattr(run, "_batch_queue", build)
    monkeypatch.delenv("SWEEP_RESUME_FROM", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["scenario", "scenario=intersection_passing/*", "ego.goal_lanelet_id=abc"],
    )
    with pytest.raises(SystemExit) as exited:
        run.main()
    assert exited.value.code == 1
    assert "ego.goal_lanelet_id must be a whole number" in capsys.readouterr().err


def test_the_build_refuses_a_fractional_lanelet_id_rather_than_truncate() -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(ValueError, match=r"ego\.spawn_lanelet_id"):
        run.build_spawn_pose(_shipped(["ego.spawn_lanelet_id=242.7"]))
    with pytest.raises(ValueError, match=r"ego\.goal_lanelet_id"):
        run.build_goal_pose(_shipped(["ego.goal_lanelet_id=243.5"]))
    with pytest.raises(ValueError, match=r"ego\.waypoint_lanelet_ids\[0\]"):
        run.build_waypoint_poses(_shipped(["++ego.waypoint_lanelet_ids=[7.5]"]))
    with pytest.raises(ValueError, match=r"ego\.spawn_lanelet_id"):
        run.build_planned_route(_shipped(["ego.spawn_lanelet_id=242.7"]))
    # A whole number in any spelling is read as itself.
    assert (
        run.build_spawn_pose(_shipped(["ego.spawn_lanelet_id=242.0"])).lanelet_id == 242
    )
    goal = run.build_goal_pose(_shipped(["ego.goal_lanelet_id='243'"]))
    assert goal is not None and goal.lanelet_id == 243
    assert [
        pose.lanelet_id
        for pose in run.build_waypoint_poses(
            _shipped(["++ego.waypoint_lanelet_ids=[1,2.0]"])
        )
    ] == [1, 2]


def test_build_ego_entity_reads_the_same_names() -> None:
    from autoware_carla_scenario.examples import run

    assert run.build_ego_entity(_shipped([])) is None
    with pytest.raises(ValueError, match=r"Unknown ego\.entity: 'bogus'"):
        run.build_ego_entity(_shipped(["ego.entity=bogus"]))


# ---------------------------------------------------------------------------
# A missing Rerun SDK
# ---------------------------------------------------------------------------


def test_a_missing_rerun_sdk_is_a_rerun_unavailable_error() -> None:
    from autoware_carla_scenario.rerun import RerunUnavailableError
    from autoware_carla_scenario.rerun_lidar import LidarRerunUnavailableError

    assert issubclass(LidarRerunUnavailableError, RerunUnavailableError)
    assert issubclass(LidarRerunUnavailableError, RuntimeError)


def test_a_missing_rerun_sdk_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from autoware_carla_scenario.rerun_lidar import LidarRerunUnavailableError

    def run_batch(*_: Any, **__: Any) -> None:
        raise LidarRerunUnavailableError("no Rerun SDK")

    code, _ = _main(
        monkeypatch, ["scenario=intersection_passing/*"], run_batch=run_batch
    )
    assert code == 2
    assert "no Rerun SDK" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["spawn_t", "spawn_heading"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("null", 0.0),
        ("0", 0.0),
        ("1.5", 1.5),
        ("'1.5'", 1.5),
        ("-2", -2.0),
        ("false", None),
        ("true", None),
        ("''", None),
        ("abc", None),
        ("nan", None),
        ("[]", None),
    ],
)
def test_the_preflight_and_the_build_read_the_spawn_offset_alike(
    key: str, value: str, expected: float | None
) -> None:
    """``ego.spawn_t`` and ``ego.spawn_heading``: what the batch preflight
    refuses, building the ego and planning its route refuse, naming the key;
    what it lets through they read as the same number.  ``''`` was refused by
    the one and read as 0.0 by the others (#2143); a boolean was read as 1.0
    or 0.0 by all three (#2398)."""
    from autoware_carla_scenario.examples import run

    cfg = _shipped([f"ego.{key}={value}"])
    field = "t" if key == "spawn_t" else "heading"
    if expected is None:
        for read in (
            run._check_ego_numbers,
            run.build_spawn_pose,
            run.build_planned_route,
        ):
            with pytest.raises(ValueError, match=rf"^ego\.{key} must be"):
                read(cfg)
        return
    run._check_ego_numbers(cfg)
    assert getattr(run.build_spawn_pose(cfg), field) == expected
    assert getattr(run.build_planned_route(cfg).start, field) == expected


@pytest.mark.parametrize("key", ["spawn_t", "spawn_heading"])
def test_an_absent_spawn_offset_is_zero(key: str) -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped([f"~ego.{key}"])
    field = "t" if key == "spawn_t" else "heading"
    run._check_ego_numbers(cfg)
    assert getattr(run.build_spawn_pose(cfg), field) == 0.0
    assert getattr(run.build_planned_route(cfg).start, field) == 0.0


# ---------------------------------------------------------------------------
# #2294: --help / --cfg with a glob, a sweep the basic sweeper ignores, and a
# batch command line that does not compose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["scenario=lane_change/*", "--help"],
        ["scenario=lane_change/*", "--cfg", "job"],
        ["scenario=lane_change/*", "launcher=slurm", "--cfg=job"],
        ["scenario=lane_change/left", "launcher=slurm", "--info"],
    ],
)
def test_a_batch_asking_for_no_job_is_answered_by_hydra(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, argv: list[str]
) -> None:
    code, calls = _main(monkeypatch, argv)
    assert code is None
    [(kind, hydra_argv)] = calls
    assert kind == "hydra"
    # For the first scenario the glob matches, which Hydra can compose.
    assert "scenario=lane_change/left" in hydra_argv
    if "*" in argv[0]:
        assert "lane_change/left" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "warned"),
    [
        # The command line's own sweep: the scenario as configured, once per
        # seed (docs/wosac.md), as asked.
        (["--multirun", "scenario=lane_change/left", "seed=1,2"], False),
        (["--multirun", "scenario=lane_change/left", "seed=range(0,3)"], False),
        (["--multirun", "scenario=lane_change/left"], True),
        (["--multirun", "scenario=lane_change/left", "seed=3"], True),
        (
            [
                "--multirun",
                "scenario=lane_change/left",
                "hydra/sweeper=lanelet_constraint",
            ],
            False,
        ),
        (["--multirun", f"scenario={_CONCRETE}", "seed=1,2"], False),
        (["scenario=lane_change/left"], False),
    ],
)
def test_a_basic_sweep_of_a_scenario_with_a_sweep_warns(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    argv: list[str],
    warned: bool,
) -> None:
    import logging

    with caplog.at_level(logging.WARNING):
        code, calls = _main(monkeypatch, argv)
    assert code is None
    assert [c[0] for c in calls] == ["hydra"]
    warnings = [
        r.getMessage() for r in caplog.records if "basic sweeper" in r.getMessage()
    ]
    if warned:
        [message] = warnings
        assert message.startswith("lane_change/left has a sweep")
        assert "hydra/sweeper=lanelet_constraint" in message
        assert "glob" in message
    else:
        assert warnings == []


def test_a_batch_with_a_misspelled_key_is_one_error_line(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from autoware_carla_scenario.examples import run

    monkeypatch.delenv("HYDRA_FULL_ERROR", raising=False)
    for argv in (
        ["scenario=lane_change/*", "ego.spawn_lanelt_id=10"],
        ["--multirun", "scenario=lane_change/*", "ego.spawn_lanelt_id=10"],
    ):
        code, _ = _main(monkeypatch, argv, run_batch=run.run_batch)
        assert code == 2
        err = capsys.readouterr().err
        assert "Traceback" not in err, err
        [first, *_] = [line for line in err.splitlines() if line.startswith("Error")]
        assert first == (
            "Error: lane_change/left: could not override 'ego.spawn_lanelt_id': "
            "the config has no such key"
        ), err
        assert "did you mean 'ego.spawn_lanelet_id'?" in err, err


# ---------------------------------------------------------------------------
# #2612: what the scan of the CLI found
# ---------------------------------------------------------------------------


def test_a_batch_naming_two_canvas_files_is_a_run_config_error() -> None:
    """The batch check refused one case at a time, so two files were only
    found by apply_canvas, a ValueError the CLI did not catch: a crash."""
    from autoware_carla_scenario.examples import run

    configs = [
        _shipped(["canvas.config=/a.yaml"]),
        _shipped(["canvas.config=/b.yaml"]),
    ]
    with pytest.raises(run.RunConfigError, match="2 canvas.config files"):
        run.check_batch_configs(configs, ["one", "two"])
    run.check_batch_configs([configs[0], configs[0]], ["one", "two"])


def test_a_missing_canvas_is_a_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """Exit 2 and no crash report, as a missing Rerun or T4 extra."""
    from autoware_carla_scenario.canvas import CanvasUnavailableError
    from autoware_carla_scenario.examples import run

    assert CanvasUnavailableError in run._REFUSALS

    def refuse(*_: Any, **__: Any) -> Any:
        raise CanvasUnavailableError("canvas.config /x.yaml is not a file")

    code, _ = _main(monkeypatch, ["scenario=intersection_passing/*"], run_batch=refuse)
    assert code == 2
    assert "is not a file" in capsys.readouterr().err

    monkeypatch.setattr(run, "run_scenario", refuse)
    with pytest.raises(SystemExit) as exited:
        run._hydra_case(_shipped([]), None)
    assert exited.value.code == 2
    assert "is not a file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [["--no-wait"], ["--resume-from", "3"], ["--resume-into", "/nowhere"]],
)
@pytest.mark.parametrize("ask", ["--cfg=job", "--help"])
def test_no_job_is_not_refused_for_the_flags_a_run_reads(
    monkeypatch: pytest.MonkeyPatch, extra: list[str], ask: str
) -> None:
    code, calls = _main(
        monkeypatch, [f"scenario={_CONCRETE}", "launcher=slurm", ask, *extra]
    )
    assert code is None
    assert [call[0] for call in calls] == ["hydra"]


def test_a_failed_deletion_is_not_read_as_an_override(capsys: Any) -> None:
    from autoware_carla_scenario.examples.compose_errors import compose_or_report

    assert compose_or_report(_CONCRETE, ["~launcher=slurm"]) is None
    err = capsys.readouterr().err
    assert err.startswith("Error: Could not delete 'launcher=slurm'"), err
    assert "+launcher" not in err


@pytest.mark.parametrize(
    "argv",
    [
        ["scenario=lane_chang/*"],
        ["--multirun", "scenario=lane_chang/*", "launcher=slurm"],
        ["scenario=lane_change/**left"],
    ],
)
def test_a_glob_that_matches_nothing_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, argv: list[str]
) -> None:
    code, calls = _main(monkeypatch, argv)
    assert code == 2
    assert calls == []
    err = capsys.readouterr().err
    assert err.startswith("Error: "), err
    if "scenario=lane_chang/*" in argv:
        assert "did you mean: lane_change/" in err, err


def test_no_wait_without_slurm_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    code, calls = _main(monkeypatch, [f"scenario={_CONCRETE}", "--no-wait"])
    assert code == 2
    assert calls == []
    assert "--no-wait is for launcher=slurm only" in capsys.readouterr().err


def test_no_wait_without_slurm_is_refused_before_the_sweeps_expand(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from autoware_carla_scenario.examples import run

    def expand(*_: Any, **__: Any) -> Any:
        raise AssertionError("refused before the sweeps are expanded")

    for argv in (
        ["--multirun", "scenario=lane_change/*", "--no-wait"],
        ["--multirun", "scenario=lane_change/*", "launcher=local", "--no-wait"],
    ):
        code, _ = _main(
            monkeypatch,
            argv,
            run_batch=run.run_batch,
            _expand_batch=expand,
            skip_off_map_scenarios=expand,
        )
        assert code == 2
        assert "--no-wait is for launcher=slurm only" in capsys.readouterr().err


def test_a_single_run_refuses_a_launcher_its_config_selects() -> None:
    """A single run reads launcher= off the command line alone, so a config
    selecting SLURM used to run here, while a glob batch honoured it."""
    from autoware_carla_scenario.examples import run

    cfg = _shipped(["launcher=slurm"])
    with pytest.raises(run.RunConfigError) as raised:
        run.check_run_config(cfg)
    message = str(raised.value)
    assert message.startswith("launcher.type is 'slurm' in the scenario's config")
    assert "launcher=slurm on the command line" in message
    assert "glob" in message
    assert message.endswith("launcher=local, to run it here")
    run.check_run_config(_shipped(["launcher=local"]))
    # A batch reads it.
    run.check_batch_configs([cfg])


# ---------------------------------------------------------------------------
# #2791: what building the ego and the queue refuse, checked up front
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            ["ego.entity=hils", "hils.port=0"],
            r"hils\.port must be an integer within 1-65535",
        ),
        (["ego.entity=hils", "hils.stale_s=nan"], r"hils\.stale_s must be a positive"),
        (["ego.entity=hils", "++hils.prot=1"], r"unknown hils setting\(s\) prot"),
        # The bridge settings without a launcher (autoware.launcher.type=none).
        (
            ["ego.entity=autoware", "autoware.ready_timeout_ticks=-1"],
            r"autoware\.ready_timeout_ticks must be a positive whole number",
        ),
        (
            ["ego.entity=autoware", "autoware.liveness_timeout_s=nan"],
            r"autoware\.liveness_timeout_s must be finite",
        ),
        (
            ["ego.entity=carla_driver", "++driver.bridge.address=1"],
            r"driver\.bridge\.address must be a host:port",
        ),
        (
            ["ego.spawn_lanelet_id=null"],
            r"ego\.spawn_lanelet_id must be a lanelet id \(a whole number\), got None",
        ),
        # The build's lateral chain and entity groups, read by the check too.
        (
            ["ego.entity=carla_driver", "driver.lateral=1"],
            r"driver\.lateral must be a mapping",
        ),
        (
            ["ego.entity=carla_driver", "driver.lateral.controller=nosuch"],
            r"driver\.lateral\.controller must be one of",
        ),
        (
            ["ego.entity=carla_driver", "++driver.lateral.nosuch=1"],
            r"driver\.lateral\.nosuch: Unknown LateralChainConfig key",
        ),
        (
            ["ego.entity=carla_driver", "~driver"],
            r"ego\.entity=carla_driver requires the 'driver' config group",
        ),
        (
            ["ego.entity=ros2", "~ros2"],
            r"ego\.entity=ros2 requires the 'ros2' config group",
        ),
        (["odd=/no/such.yaml"], r"odd: cannot read /no/such\.yaml"),
        # A builder's own exception, whatever it is.
        (["odd=json:loads"], r"odd: TypeError: loads\(\) missing"),
        (["odd=no_such_odd"], r"odd: no ODD named 'no_such_odd'"),
        (
            ["entity.ground_projection_ray_distance_upper=true"],
            r"entity\.ground_projection_ray_distance_upper must be a number, got True",
        ),
    ],
)
def test_the_batch_check_refuses_what_the_build_refuses(
    overrides: list[str], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each used to pass check_batch_configs and be refused once the scenario
    or the queue was built, as a plain ValueError: a crash (a crash report and
    a traceback) rather than a config refusal, after the batch was submitted
    under SLURM."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    cfg = _shipped(overrides)
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(cfg)
    with pytest.raises(run.RunConfigError, match=rf"^bad: {message}"):
        run.check_batch_configs([_shipped([]), cfg], ["good", "bad"])


@pytest.mark.parametrize(
    "overrides",
    [
        ["ego.entity=hils"],
        ["ego.entity=autoware"],
        ["ego.entity=carla_driver", "++driver.bridge.address=localhost:50060"],
        # Another entity's settings, which build_ego_entity does not read.
        ["autoware.liveness_timeout_s=nan", "hils.port=0"],
        ["~driver", "~ros2"],
    ],
)
def test_the_checks_read_only_the_selected_entity(
    overrides: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    run.check_run_config(_shipped(overrides))


def test_the_checks_build_the_ego_as_the_run_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One reader each, so the check and the build cannot disagree."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    for overrides, message in (
        (["ego.entity=hils", "hils.port=0"], r"hils\.port"),
        (["ego.entity=carla_driver", "++driver.bridge.address=1"], r"driver\.bridge"),
        (["ego.entity=autoware", "autoware.ready_timeout_ticks=-1"], r"autoware\."),
        (["ego.entity=carla_driver", "driver.lateral=1"], r"driver\.lateral"),
        (["ego.entity=carla_driver", "~driver"], r"'driver' config group"),
        (["ego.entity=ros2", "~ros2"], r"'ros2' config group"),
    ):
        with pytest.raises(ValueError, match=message):
            run.build_ego_entity(_shipped(overrides))


def test_a_null_spawn_is_left_to_a_build_that_brings_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A build_scenario_fn brings its own spawn, and a sweep's base config
    leaves it to the cases the sweep expands (the shipped default scenario's
    sweep constrains ego.spawn_lanelet_id)."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as sweeper

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    cfg = _shipped(["ego.spawn_lanelet_id=null"])
    assert run._sweeps_spawn(cfg)
    run.check_run_config(cfg, build_scenario_fn=lambda _cfg: pytest.fail("built"))
    run.check_batch_configs([cfg], sweeping=True)
    sweeper._refuse_before_forking(cfg)
    # Without a sweep that sets it, the sweep's base is refused too.
    plain = _shipped(["ego.spawn_lanelet_id=null", "sweep=null"])
    with pytest.raises(run.RunConfigError, match=r"ego\.spawn_lanelet_id"):
        run.check_batch_configs([plain], sweeping=True)


def test_the_odd_is_resolved_once_a_distinct_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.odd import registry

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    resolved: list[Any] = []
    resolve = registry.resolve_odd

    def counted(spec: Any = None) -> Any:
        resolved.append(spec)
        return resolve(spec)

    monkeypatch.setattr(registry, "resolve_odd", counted)
    cfg = _shipped([])
    run.check_batch_configs([cfg, cfg, cfg])
    assert resolved == ["default"]


def test_a_lanelet_sweep_refuses_an_entity_setting_before_any_case(
    capsys: Any,
) -> None:
    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as sweeper

    with pytest.raises(SystemExit) as exited:
        sweeper._refuse_before_forking(
            _shipped(["ego.entity=hils", "hils.port=0", "typecheck=off"])
        )
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("Error: hils.port must be an integer")
    assert len(err.strip().splitlines()) == 1


def test_a_glob_batch_refuses_an_odd_in_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from autoware_carla_scenario.examples import run

    def build(*_: Any, **__: Any) -> Any:
        raise AssertionError("nothing is built")

    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "build_scenario", build)
    monkeypatch.setattr(run, "_batch_queue", build)
    monkeypatch.delenv("SWEEP_RESUME_FROM", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["scenario", f"scenario={_CONCRETE}*", "odd=/no/such.yaml", "typecheck=off"],
    )
    with pytest.raises(SystemExit) as exited:
        run.main()
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert f"Error: {_CONCRETE}: odd: cannot read /no/such.yaml" in err
    assert "Traceback" not in err


def test_a_single_run_refusing_an_entity_setting_leaves_no_crash_report(
    tmp_path: Any,
) -> None:
    """``scenario ego.entity=hils hils.port=0`` used to raise a ValueError once
    the scenario was built: a crash report (and its repro.sh) for a config
    value.  It is a RunConfigError now, which exits 1 as a single run's other
    config refusals do and is not reported."""
    import os
    import subprocess

    from autoware_carla_scenario import crash_report

    env = {k: v for k, v in os.environ.items() if k != "SWEEP_RESUME_FROM"}
    env.pop(crash_report.DSN_ENV, None)
    env[crash_report.CRASH_REPORT_ENV] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from autoware_carla_scenario.examples import run; "
            "sys.argv = ['scenario', *sys.argv[1:]]; run.main()",
            "ego.entity=hils",
            "hils.port=0",
            "typecheck=off",
            "hydra.run.dir=run",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "RunConfigError: hils.port must be an integer" in proc.stderr
    assert list(tmp_path.rglob(crash_report.CRASH_REPORTS_DIRNAME)) == []


def test_a_later_case_s_writer_is_warned_of_not_checked(
    monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    """A batch's queue writes with its first case's t4 and t4scene settings
    (_batch_queue): a later case enabling one is not checked -- nor asks for
    the `t4` extra -- and is warned of as ignored."""
    import logging

    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    first = _shipped([])
    later = _shipped(["t4.enabled=true", "t4scene.enabled=true", "t4scene.step_s=0.07"])
    later.driver = None  # what t4.enabled takes its sensors from
    run.check_batch_configs([first, later], ["first", "later"])
    with caplog.at_level(logging.WARNING, logger=run.__name__):
        ignored = run.warn_if_later_writers([first, later], ["first", "later"])
    assert ignored == ["t4.enabled", "t4scene.enabled"]
    assert "t4.enabled is set by later but not by the batch's first case" in (
        caplog.text
    )
    assert run.warn_if_later_writers([later, first]) == []
    with pytest.raises(run.RunConfigError, match=r"t4scene\.step_s|t4\.enabled"):
        run.check_batch_configs([later, first])


# ---------------------------------------------------------------------------
# #3233: map files, traffic files, the Autoware command and packs_dir
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        # Autoware's capitalisation, which make_projector does not read.
        (
            ["map.projector_type=UTM"],
            r"^map\.projector_type must be null or one of \['local_cartesian', "
            r"'local_xy', 'mgrs', 'transverse_mercator', 'utm'\], got 'UTM'$",
        ),
        (
            ["map.lanelet2_path=/no/such/map.osm"],
            r"^map\.lanelet2_path: Lanelet2 file not found: /no/such/map\.osm$",
        ),
        (
            ["map.xodr_path=/no/such/map.xodr"],
            r"^map\.xodr_path: OpenDRIVE file not found: /no/such/map\.xodr$",
        ),
        (
            ["map.lanelet2_path=no/such/map.osm"],
            r"^map\.lanelet2_path: Lanelet2 file not found: no/such/map\.osm "
            r"\(a relative path, resolved against the current directory ",
        ),
    ],
)
def test_a_map_file_or_projector_the_world_would_refuse_is_refused_up_front(
    overrides: list[str], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each was refused only by MapManager.initialize, once CARLA was up and
    the world loaded, as a traceback (#3233)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(_shipped(overrides))


def test_map_files_named_otherwise_are_left_to_the_resolution(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing file, a known projector and a map the run has yet to fetch
    (map.source, map.pack: no file named) pass.  So does a missing file in a
    batch, whose cases may run where the paths are another machine's
    (launcher.remote_cwd), and in a sweep's base, whose map the sweeper reads
    and refuses itself; but not an unknown projector."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    osm = tmp_path / "map.osm"
    osm.write_text("<osm/>", encoding="utf-8")
    for overrides in (
        [f"map.lanelet2_path={osm}", "map.projector_type=utm"],
        ["map.projector_type=null"],
        [
            "map.lanelet2_path=null",
            "map.xodr_path=null",
            "map.source=https://example.com/no/such/map.git",
        ],
        ["map.lanelet2_path=null", "map.xodr_path=null", "map.pack=owner/repo"],
    ):
        run.check_run_config(_shipped(overrides))
    missing = _shipped(["map.lanelet2_path=/no/such/map.osm"])
    run.check_batch_configs([missing])
    run.check_run_config(missing, sweeping=True)
    with pytest.raises(run.RunConfigError, match=r"^map\.projector_type must be"):
        run.check_batch_configs([_shipped(["map.projector_type=MGRS"])])


@pytest.mark.parametrize("name", ["''", "' '", "null"])
@pytest.mark.parametrize("overwrite_xodr", ["true", "false"])
def test_a_blank_map_name_is_refused_up_front(
    name: str, overwrite_xodr: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blank map.name, with nothing else to name the map, passed every
    check: CARLA was started, then asked for a map named '' or for the
    ``_PATH`` variable of its asset, with map.overwrite_xodr (#4163).  A
    batch's case, a sweep's base and a SLURM batch, checked by
    check_batch_configs too, are refused alike."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    cfg = _shipped([f"map.name={name}", f"map.overwrite_xodr={overwrite_xodr}"])
    got = {"''": "''", "' '": "' '", "null": "None"}[name]
    message = (
        rf"map\.name must name the CARLA map to load, got {got}: set it, or "
        r"set map\.directory, map\.source or map\.pack"
    )
    with pytest.raises(run.RunConfigError, match="^" + message):
        run.check_run_config(cfg)
    with pytest.raises(run.RunConfigError, match="^" + message):
        run.check_run_config(cfg, sweeping=True)
    with pytest.raises(run.RunConfigError, match="^cut_in/left: " + message):
        run.check_batch_configs([cfg, cfg], ["cut_in/left", "cut_in/right"])


@pytest.mark.parametrize("name", ["''", "' '"])
def test_a_blank_map_name_another_setting_names_is_accepted(
    name: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resolve_map_paths names the map after the one map.directory,
    map.source or map.pack resolves to when map.name is blank (#4163): left
    to it, as the map may yet be fetched."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    files = ["map.lanelet2_path=null", "map.xodr_path=null"]
    for naming in (
        f"map.directory={tmp_path}",
        "map.source=https://example.com/no/such/map.git",
        "map.pack=owner/repo",
    ):
        cfg = _shipped([f"map.name={name}", "map.overwrite_xodr=false", *files, naming])
        run.check_run_config(cfg)
        run.check_batch_configs([cfg])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            ["traffic=sumo", "traffic.options.net_path=/no/such/map.net.xml"],
            r"traffic\.options\.net_path must be an existing file "
            r"\(got '/no/such/map\.net\.xml'\)",
        ),
        (
            ["traffic=sumo", "traffic.options.route_path=/no/such/demand.rou.xml"],
            r"traffic\.options\.route_path must be an existing file",
        ),
        (
            ["traffic=hybrid", "traffic.options.net_path=/no/such/map.net.xml"],
            r"traffic\.options\.net_path must be an existing file",
        ),
        # The shipped default is command: [], refused only by the queue's
        # prepare(), once the scenarios were built and the map resolved.
        (
            [
                "ego.entity=autoware",
                "ego.goal_lanelet_id=242",
                "autoware.launcher.type=command",
            ],
            r"^autoware\.launcher\.command is required with "
            r"autoware\.launcher\.type=command",
        ),
        # Refused only by build_map_pack, once the pack was fetched.
        (["server.packs_dir=''"], r"^server\.packs_dir must be a path, got ''$"),
        (["server.packs_dir=5"], r"^server\.packs_dir must be a path, got 5$"),
        (
            ["map.pack=owner/repo/pack@1.0", "server.packs_dir=' '"],
            r"^server\.packs_dir must be a path, got ' '$",
        ),
    ],
)
def test_a_queue_setting_a_case_would_refuse_is_refused_up_front(
    overrides: list[str], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each passed the check and was refused once the run was under way: once
    per case, after the world was loaded, or after the pack was fetched
    (#3233)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(_shipped(overrides))


@pytest.mark.parametrize(
    ("traffic", "key"),
    [
        ("sumo", "net_path"),
        ("sumo", "route_path"),
        ("sumo", "cache_dir"),
        ("hybrid", "net_path"),  # with mesoscopic.engine=sumo
        ("hybrid", "cache_dir"),
    ],
)
def test_a_sumo_path_with_a_comma_is_refused_up_front(
    traffic: str, key: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SUMO reads every file option as a comma-separated list, so it splits
    such a path and fails to start once CARLA is up (#3366)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    comma = tmp_path / "Doe, Jane"
    comma.mkdir()
    path = comma
    if key != "cache_dir":
        path = comma / "file.xml"
        path.touch()
    overrides = [f"traffic={traffic}", f"++traffic.options.{key}='{path}'"]
    if traffic == "hybrid":
        # Only SUMO's mesoscopic engine hands the network to a SUMO.
        overrides.append("++traffic.options.mesoscopic.engine=sumo")
    with pytest.raises(
        run.RunConfigError,
        match=rf"traffic\.options\.{key} .*must not contain a comma .*SUMO "
        r"reads its file options as comma-separated lists",
    ):
        run.check_run_config(_shipped(overrides))


def test_an_unused_command_launcher_is_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an ego.entity=autoware case has a launcher to start."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    run.check_run_config(_shipped(["autoware.launcher.type=command"]))


# ---------------------------------------------------------------------------
# #3556: server.mini_carla_maps_dir, read where mini-carla runs
# ---------------------------------------------------------------------------

_MISSING_MAPS = [
    "server.backend=mini_carla",
    "server.mini_carla_maps_dir=/no/such/maps",
]


def test_a_missing_maps_dir_is_refused_for_a_run_here(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's own mini-carla started without its maps, and a map.name from
    the directory failed at load_world with an unexplained "not found"; a
    sweep's base too, which the sweeper runs here (#3556)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    message = (
        r"^server\.mini_carla_maps_dir must be a directory: "
        r"/no/such/maps does not exist$"
    )
    for sweeping in (False, True):
        with pytest.raises(run.RunConfigError, match=message):
            run.check_run_config(_shipped(_MISSING_MAPS), sweeping=sweeping)
    # CARLA reads no maps directory.
    run.check_run_config(_shipped(["server.mini_carla_maps_dir=/no/such/maps"]))


@pytest.mark.parametrize("launcher", ["local", "slurm", "flyte"])
def test_a_batch_checks_the_maps_dir_only_when_it_runs_here(
    launcher: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SLURM or Flyte batch's cases read the directory on their node, which
    the submit host or the preparing pod need not have (#3556)."""
    from autoware_carla_scenario.examples import run

    class Checked(Exception):
        """The batch went on past its checks."""

    def past_the_checks(*_: Any, **__: Any) -> None:
        raise Checked

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    monkeypatch.setattr(run, "_batch_launcher", lambda _configs: launcher)
    monkeypatch.setattr(run, "build_rerun_converter", past_the_checks)
    if launcher == "flyte":
        monkeypatch.setattr(
            "autoware_carla_scenario.flyte.settings.FlyteSettings.from_mapping",
            lambda _mapping: None,
        )
    name = "intersection_passing/straight_3npc"
    if launcher == "local":
        with pytest.raises(
            run.RunConfigError,
            match=rf"^{name}: server\.mini_carla_maps_dir must be a directory: ",
        ):
            run.run_batch([name], list(_MISSING_MAPS))
    else:
        with pytest.raises(Checked):
            run.run_batch([name], list(_MISSING_MAPS))


# ---------------------------------------------------------------------------
# A misspelled metrics.record (#4401)
# ---------------------------------------------------------------------------

_BAD_RECORD = "metrics.record=[colision_any]"
_BAD_RECORD_MESSAGE = r"metrics\.record: 'colision_any' is not a metric; known: "


def test_a_misspelled_metrics_record_is_refused_before_the_run() -> None:
    """It used to pass every pre-run check and be refused only once the case
    was built, as a plain ValueError: a crash, not a config refusal."""
    from autoware_carla_scenario.examples import run

    cfg = _shipped([_BAD_RECORD])
    with pytest.raises(run.RunConfigError, match=rf"^{_BAD_RECORD_MESSAGE}"):
        run.check_run_config(cfg)
    with pytest.raises(run.RunConfigError, match=rf"^bad: {_BAD_RECORD_MESSAGE}"):
        run.check_batch_configs([_shipped([]), cfg], ["good", "bad"])
    # And the build, should anything reach it unchecked.
    with pytest.raises(run.RunConfigError, match=rf"^{_BAD_RECORD_MESSAGE}"):
        run.metrics_record(cfg)


def test_a_lanelet_sweep_refuses_a_misspelled_metrics_record_before_any_case(
    capsys: Any,
) -> None:
    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as sweeper

    with pytest.raises(SystemExit) as exited:
        sweeper._refuse_before_forking(_shipped([_BAD_RECORD]))
    assert exited.value.code == 2
    assert "Error: metrics.record: 'colision_any' is not a metric" in (
        capsys.readouterr().err
    )


def test_a_valid_metrics_record_is_accepted() -> None:
    from autoware_carla_scenario.examples import run

    cfg = _shipped(["metrics.record=[collision_any,offroad]"])
    run.check_run_config(cfg)
    assert run.metrics_record(cfg) == ["collision_any", "offroad"]
