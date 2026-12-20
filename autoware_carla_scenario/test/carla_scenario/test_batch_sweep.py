"""A glob batch run with ``--multirun`` runs every case of each scenario's sweep."""

from __future__ import annotations

import logging
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import DictConfig

from autoware_carla_scenario.scenario_runner import _run_file_stem

#: A scenario without a sweep of its own: drawing from the ODD needs no map.
_CONCRETE = "intersection_passing/straight_3npc"


class _Batch:
    """What a faked batch built and summarised."""

    def __init__(self) -> None:
        self.configs: list[DictConfig] = []
        self.labels: list[str] = []
        self.overrides: list[list[str]] | None = None


@pytest.fixture
def batch(monkeypatch: pytest.MonkeyPatch) -> _Batch:
    """Fake out everything ``run_batch`` touches past composing and building."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    seen = _Batch()

    def fake_build(cfg: DictConfig, **_: object) -> tuple[None, object]:
        seen.configs.append(cfg)
        return None, object()

    class FakeQueue:
        def __init__(self, **_: object) -> None:
            pass

        def add(self, *_: object, **__: object) -> None:
            pass

        def __enter__(self) -> "FakeQueue":
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def run_all(self, **_: object) -> list[object]:
            return []

        def errored_indices(self) -> list[int]:
            return []

    def fake_summary(
        names: list[str],
        _results: object,
        output_dir: object = None,
        overrides: list[list[str]] | None = None,
        errored: object = (),
        rerun_errors: object = None,
        stems: list[str] | None = None,
    ) -> bool:
        seen.labels = names
        seen.overrides = overrides
        return True

    monkeypatch.setattr(run, "build_scenario", fake_build)
    monkeypatch.setattr(run, "ScenarioQueue", FakeQueue)
    monkeypatch.setattr(
        run,
        "resolve_map_paths",
        lambda _m: SimpleNamespace(
            install_xodr=None,
            overwrite_xodr=False,
            opendrive_path=None,
            lanelet2_path=None,
            name="M",
            projector_type=None,
        ),
    )
    monkeypatch.setattr(run, "build_traffic_backend", lambda _cfg: None)
    monkeypatch.setattr(run, "_make_batch_output_dir", lambda: None)
    monkeypatch.setattr(run, "_print_summary", fake_summary)
    return seen


def _weather(cfg: DictConfig) -> tuple[Any, Any]:
    env = cfg.get("environment") or {}
    return env.get("precipitation"), env.get("sun_altitude_angle")


def test_an_expanded_batch_runs_each_case_the_odd_sampler_draws(batch: _Batch) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit):
        run.run_batch([_CONCRETE], ["+sweep.odd_sample.count=3"], expand=True)

    assert batch.labels == [f"{_CONCRETE}#{k}" for k in (1, 2, 3)]
    # Each case is built with the settings drawn for it, not the defaults.
    weathers = [_weather(cfg) for cfg in batch.configs]
    assert all(w != (None, None) for w in weathers)
    assert len(set(weathers)) == 3
    assert batch.overrides is not None
    assert all(
        any(o.startswith("environment.") for o in case) for case in batch.overrides
    )
    # The command line's own overrides are not repeated as the case's.
    assert all("+sweep.odd_sample.count=3" not in case for case in batch.overrides)


@pytest.fixture
def twin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """A second scenario without a sweep, in a copy of the config directory."""
    from autoware_carla_scenario.examples import run

    conf = tmp_path / "conf"
    shutil.copytree(run._CONF_DIR, conf)
    shutil.copy(
        conf / "scenario" / f"{_CONCRETE}.yaml",
        conf / "scenario" / f"{_CONCRETE}_twin.yaml",
    )
    monkeypatch.setattr(run, "_CONF_DIR", conf)
    return f"{_CONCRETE}_twin"


def _expanded_weathers(names: list[str], overrides: list[str]) -> list[Any]:
    from autoware_carla_scenario.examples import run

    return [
        _weather(run._compose_config(n, o))
        for n, o in run._expand_batch(names, overrides)
    ]


@pytest.mark.parametrize("strategy", ["coverage", "uniform"])
def test_scenarios_on_one_odd_go_on_from_each_others_draws(
    batch: _Batch, twin: str, strategy: str
) -> None:
    from autoware_carla_scenario.examples import run

    overrides = [
        "+sweep.odd_sample.count=3",
        f"+sweep.odd_sample.strategy={strategy}",
    ]
    with pytest.raises(SystemExit):
        run.run_batch([_CONCRETE, twin], overrides, expand=True)

    weathers = [_weather(cfg) for cfg in batch.configs]
    assert len(weathers) == 6
    # The second scenario is not given the first one's settings again ...
    assert not set(weathers[:3]) & set(weathers[3:])
    # ... and the same batch draws the same cases.
    assert _expanded_weathers([_CONCRETE, twin], overrides) == weathers


def test_a_batch_without_multirun_runs_each_scenario_once_and_says_so(
    batch: _Batch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.examples import run

    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit):
        run.run_batch([_CONCRETE], ["+sweep.odd_sample.count=3"])

    assert batch.labels == [_CONCRETE]
    assert _weather(batch.configs[0]) == (None, None)
    assert batch.overrides is None
    assert "add --multirun" in caplog.text


@pytest.mark.parametrize(
    ("override", "shown"),
    [
        ("[]", "a list, []"),
        ("[{}]", "a list, [{}]"),
        ("false", "False"),
        ("0", "0"),
        ("''", "''"),
    ],
)
def test_a_batch_without_multirun_refuses_a_sweep_that_is_not_a_mapping(
    batch: _Batch, override: str, shown: str
) -> None:
    """Not a crash in the sweep warning: refused before anything runs, naming
    the case, as every other config value is (#2279)."""
    from autoware_carla_scenario.examples import run

    with pytest.raises(run.RunConfigError) as caught:
        run.run_batch([_CONCRETE], [f"++sweep={override}"])

    assert str(caught.value) == (
        f"{_CONCRETE}: sweep must be a mapping (constraints, route, odd_sample, "
        f"...), got {shown}"
    )
    assert batch.configs == []


def test_checking_a_sweep_resolves_nothing_in_it() -> None:
    """A run that does not expand the sweep checks its shape only: an
    interpolation that only expanding it reads (``${hydra:...}`` in a batch
    composed without Hydra's runtime, say) is not resolved, as before (#2279)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run

    cfg = OmegaConf.create(
        {
            "sweep": {
                "odd_sample": {"count": 2},
                "extra": "${hydra:runtime.output_dir}",
                "missing": "${no.such.key}",
            }
        }
    )

    assert run._has_sweep(cfg)
    run._check_seeds(cfg)


@pytest.mark.parametrize(("odd_sample", "swept"), [({}, True), (None, False)])
def test_an_empty_odd_sample_is_a_sweep(odd_sample: Any, swept: bool) -> None:
    """``sweep.odd_sample: {}`` draws with its settings at their defaults,
    as expanding the config reads it; only null is no sample (#3827)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run

    cfg = OmegaConf.create({"sweep": {"odd_sample": odd_sample}})

    assert run._has_sweep(cfg) is swept


def test_resuming_an_expanded_batch_keeps_each_case_its_number(batch: _Batch) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit):
        run.run_batch(
            [_CONCRETE], ["+sweep.odd_sample.count=3"], expand=True, resume_from=2
        )

    assert batch.labels == [f"{_CONCRETE}#2", f"{_CONCRETE}#3"]
    assert len(batch.configs) == 2


def test_a_concrete_scenario_resumed_past_its_end_is_refused(batch: _Batch) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exc:
        run.run_batch([_CONCRETE], [], expand=True, resume_from=2)

    assert exc.value.code == 1
    assert batch.configs == []


@pytest.mark.parametrize(
    "multirun",
    # --multi and -rm are --multirun to Hydra's argparse too (#3278).
    ["--multirun", "hydra.mode=MULTIRUN", "++hydra.mode=MULTIRUN", "--multi", "-rm"],
)
def test_multirun_on_a_glob_expands_the_batch_instead_of_reaching_hydra(
    monkeypatch: pytest.MonkeyPatch, multirun: str
) -> None:
    from autoware_carla_scenario.examples import run

    # main() exports --resume-from for the sweeper: undone after the test, so
    # it does not reach the sweeps later tests in this worker run.
    monkeypatch.setenv("SWEEP_RESUME_FROM", "0")
    calls: list[tuple[list[str], list[str], dict[str, object]]] = []
    monkeypatch.setattr(
        run,
        "run_batch",
        lambda names, overrides, **kw: calls.append((names, overrides, kw)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scenario",
            multirun,
            "hydra/sweeper=lanelet_constraint",
            "scenario=intersection_passing/straight*",
            "map=town10hd_opt",
            "--resume-from",
            "3",
        ],
    )
    run.main()

    (names, overrides, kw) = calls[0]
    assert _CONCRETE in names
    assert overrides == ["map=town10hd_opt"]
    # The glob: its scenarios that do not fit the map are skipped (#2253).
    assert kw == {
        "expand": True,
        "resume_from": 3,
        "pattern": "intersection_passing/straight*",
    }


def test_each_run_of_one_scenario_class_keeps_files_of_its_own(tmp_path: Path) -> None:
    assert _run_file_stem(tmp_path, "CutInScenario") == "CutInScenario"
    (tmp_path / "CutInScenario.trajectory.jsonl").touch()
    assert _run_file_stem(tmp_path, "CutInScenario") == "CutInScenario-1"
    (tmp_path / "CutInScenario-1_result.json").touch()
    assert _run_file_stem(tmp_path, "CutInScenario") == "CutInScenario-2"
    assert _run_file_stem(tmp_path, "LaneChangeScenario") == "LaneChangeScenario"


# A batch refuses a scenario without a sweep whose `controls:` are invalid,
# as `scenario-check` and `scenario-expand` do (#1191), before running a case.
def test_a_batch_refuses_a_concrete_scenario_with_invalid_controls(
    batch: _Batch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exited:
        run.run_batch([_CONCRETE], ["+controls.x=5"], expand=True)
    assert exited.value.code == 1
    assert f"{_CONCRETE}: controls.x: expected a key or a mapping" in (
        capsys.readouterr().err
    )
    assert batch.configs == []


# A scenario without a sweep is one case: a batch refuses a
# `sweep.case_index` past it before anything runs, as it refuses a logical
# scenario's, rather than run the case anyway (#3438).
def test_a_batch_refuses_a_case_index_past_a_concrete_scenario(
    batch: _Batch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exited:
        run.run_batch([_CONCRETE], ["++sweep.case_index=1"], expand=True)
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert (
        f"Error: {_CONCRETE}: sweep.case_index 1 is out of range: the sweep "
        "expands to 1 case(s)"
    ) in err
    assert "Traceback" not in err
    assert batch.configs == []


# A scenario whose sweep expands to no case is refused before anything runs,
# naming it, as the lanelet sweeper refuses it (#1407): the batch used to log
# "0 case(s)" and run the other scenarios' cases alone.
@pytest.mark.parametrize("glob", [False, True])
def test_a_batch_refuses_a_scenario_whose_sweep_expands_to_no_case(
    batch: _Batch,
    twin: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    glob: bool,
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.sweeper import expand

    real = expand.expand_config

    def expand_config(cfg: DictConfig, *args: Any, **kwargs: Any) -> list[list[str]]:
        # The twin's sweep matches nothing; the other scenario has its cases.
        if cfg.scenario.get("timeout_seconds") == 1234:
            return []
        return real(cfg, *args, **kwargs)

    monkeypatch.setattr(expand, "expand_config", expand_config)
    names = [_CONCRETE, twin] if glob else [twin]
    with pytest.raises(SystemExit) as exited:
        run.run_batch(names, ["scenario.timeout_seconds=1234"], expand=True)
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert f"Error: {twin}: the sweep expands to no case (its constraints" in err
    assert batch.configs == []


@pytest.mark.parametrize("count", ["0", "2.7", "-1"])
def test_a_batch_refuses_an_odd_sample_count_that_is_no_count(
    batch: _Batch, capsys: pytest.CaptureFixture[str], count: str
) -> None:
    # 0 drew no case, a sweep refused for matching nothing on the map; 2.7
    # drew 2 (#1437).
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exited:
        run.run_batch([_CONCRETE], [f"+sweep.odd_sample.count={count}"], expand=True)
    assert exited.value.code == 1
    assert (
        f"Error: {_CONCRETE}: sweep.odd_sample.count must be a whole number of "
        f"at least 1, got {count}"
    ) in capsys.readouterr().err
    assert batch.configs == []


def test_a_slurm_batch_whose_sweep_expands_to_no_case_submits_nothing(
    batch: _Batch, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``launcher=slurm`` expands the batch in run_batch too: refused before
    anything is submitted."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import settings
    from autoware_carla_scenario.sweeper import expand

    monkeypatch.setattr(settings, "require_sbatch", lambda: None)
    # A sweep matching nothing on the map: odd_sample.count=0 is refused for
    # its count now (#1437), as the next test checks.
    monkeypatch.setattr(expand, "expand_config", lambda *_, **__: [])
    with pytest.raises(SystemExit) as exited:
        run.run_batch(
            [_CONCRETE],
            ["+sweep.odd_sample.count=1", "launcher=slurm"],
            expand=True,
        )
    assert exited.value.code == 1
    assert f"Error: {_CONCRETE}: the sweep expands to no case" in (
        capsys.readouterr().err
    )
    assert batch.configs == []


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("+sweep.odd_sample.count=0", "sweep.odd_sample.count must be a whole"),
        ("seed=1.9", "seed must be a whole number, got 1.9"),
    ],
)
def test_a_slurm_batch_with_a_bad_seed_or_count_submits_nothing(
    batch: _Batch,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    override: str,
    message: str,
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import settings

    monkeypatch.setattr(settings, "require_sbatch", lambda: None)
    with pytest.raises(SystemExit) as exited:
        run.run_batch([_CONCRETE], [override, "launcher=slurm"], expand=True)
    assert exited.value.code == 1
    assert f"Error: {_CONCRETE}: {message}" in capsys.readouterr().err
    assert batch.configs == []


# An invalid sweep is refused, named, for every scenario before anything runs
# (#1412): its ValueError used to escape as a traceback at the first one.
@pytest.mark.usefixtures("at_repo_root")
def test_a_batch_reports_the_invalid_sweep_of_each_scenario(
    batch: _Batch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exited:
        run.run_batch(
            ["cut_in/left", "cut_in/right"],
            ["+sweep.odd_sample.count=2", "++sweep.case_index=99"],
            expand=True,
        )
    assert exited.value.code == 1
    err = capsys.readouterr().err
    for name in ("cut_in/left", "cut_in/right"):
        assert (
            f"Error: {name}: sweep.case_index 99 is out of range: the sweep "
            "expands to 2 case(s)"
        ) in err
    assert "Traceback" not in err
    assert batch.configs == []


# A case index that is no whole number is refused, naming the key, for every
# scenario before anything runs (#1819): int() read true as case 1.
@pytest.mark.usefixtures("at_repo_root")
def test_a_batch_reports_a_case_index_that_is_no_whole_number(
    batch: _Batch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exited:
        run.run_batch(
            ["cut_in/left", "cut_in/right"],
            ["+sweep.odd_sample.count=2", "++sweep.case_index=true"],
            expand=True,
        )
    assert exited.value.code == 1
    err = capsys.readouterr().err
    for name in ("cut_in/left", "cut_in/right"):
        assert (
            f"Error: {name}: sweep.case_index must be a whole number, got True"
        ) in err
    assert "Traceback" not in err
    assert batch.configs == []


# A missing Lanelet2 map is refused, named, for every scenario before anything
# runs (#1444): load_map's FileNotFoundError used to escape as a traceback at
# the first one.
@pytest.mark.usefixtures("at_repo_root")
def test_a_batch_reports_the_missing_map_of_each_scenario(
    batch: _Batch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from autoware_carla_scenario.examples import run

    missing = tmp_path / "missing.osm"
    with pytest.raises(SystemExit) as exited:
        run.run_batch(
            ["lane_change/left", "lane_change/right"],
            [f"map.lanelet2_path={missing}"],
            expand=True,
        )
    assert exited.value.code == 1
    err = capsys.readouterr().err
    for name in ("lane_change/left", "lane_change/right"):
        assert f"Error: {name}: Lanelet2 file not found: {missing}" in err
    assert "Traceback" not in err
    assert batch.configs == []


# A map that cannot be resolved or fetched is refused the same way (#1444).
@pytest.mark.usefixtures("at_repo_root")
@pytest.mark.parametrize("fetched", [False, True])
def test_a_batch_reports_the_unresolvable_map_of_each_scenario(
    batch: _Batch,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fetched: bool,
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.maps import MapCacheError

    missing = tmp_path / "no_map"
    if fetched:

        def _unreachable(_map_cfg: object) -> None:
            raise MapCacheError("could not clone the map repository")

        monkeypatch.setattr(
            "autoware_carla_scenario.maps.resolve_map_paths", _unreachable
        )
        overrides: list[str] = []
        message = "could not clone the map repository"
    else:
        overrides = [f"+map.directory={missing}"]
        message = f"Map directory {missing} does not exist"
    with pytest.raises(SystemExit) as exited:
        run.run_batch(["lane_change/left", "lane_change/right"], overrides, expand=True)
    assert exited.value.code == 1
    err = capsys.readouterr().err
    for name in ("lane_change/left", "lane_change/right"):
        assert f"Error: {name}: {message}" in err
    assert "Traceback" not in err
    assert batch.configs == []


def test_a_batch_reports_the_invalid_controls_of_each_scenario(
    batch: _Batch, twin: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit) as exited:
        run.run_batch([_CONCRETE, twin], ["+controls.x=5"], expand=True)
    assert exited.value.code == 1
    err = capsys.readouterr().err
    for name in (_CONCRETE, twin):
        assert f"{name}: controls.x: expected a key or a mapping" in err
    assert batch.configs == []


# A config value a case would refuse is refused before any scenario is built or
# the map is resolved, locally as under SLURM, and the CLI prints the key's
# ``Error:`` line rather than a traceback (#1430).
@pytest.mark.parametrize(
    ("override", "key"),
    [
        ("server.world_reset=fast", "server.world_reset"),
        ("scenario.timeout_seconds=-1", "scenario.timeout_seconds"),
        ("server.port=70000", "server.port"),
        ("server.cooldown_max_retries=-1", "server.cooldown_max_retries"),
        # Taken as seed 1, or refused only once the scenario was built (#1437).
        ("seed=1.9", "seed"),
        ("seed=true", "seed"),
        ("seed=-1", "seed"),
        ("seed=abc", "seed"),
        ("++sweep.odd_sample.seed=0.5", "sweep.odd_sample.seed"),
        ("++sweep.odd_sample.count=2.7", "sweep.odd_sample.count"),
    ],
)
@pytest.mark.parametrize("multirun", [False, True])
def test_a_batch_refuses_a_bad_config_value_with_an_error_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    override: str,
    key: str,
    multirun: bool,
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.sweeper import expand

    def not_reached(what: str) -> Any:
        def fail(*_: object, **__: object) -> Any:
            raise AssertionError(f"{what} before refusing {key}")

        return fail

    monkeypatch.setattr(run, "build_scenario", not_reached("built a scenario"))
    monkeypatch.setattr(run, "resolve_map_paths", not_reached("resolved the map"))
    monkeypatch.setattr(run, "_make_batch_output_dir", not_reached("made the output"))
    # --multirun: refused before a sweep reads the map, as the sweeper does.
    monkeypatch.setattr(expand, "expand_config", not_reached("expanded a sweep"))
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    monkeypatch.delenv("HYDRA_FULL_ERROR", raising=False)
    # main() exports --resume-from for the sweeper: undone after the test.
    monkeypatch.setenv("SWEEP_RESUME_FROM", "0")
    argv = ["scenario", "scenario=intersection_passing/straight*", override]
    if multirun:
        argv.insert(1, "--multirun")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exited:
        run.main()
    # A configuration error, as a single run's is (docs/usage.md, Exit Codes).
    assert exited.value.code == 1
    out, err = capsys.readouterr()
    # The case named (the glob's first), as the batch's map checks name theirs.
    assert re.search(
        rf"^Error: intersection_passing/straight\S*: {re.escape(key)}", err
    )
    assert "Traceback" not in out + err


def test_a_batch_names_the_case_a_bad_config_value_is_refused_for(
    monkeypatch: pytest.MonkeyPatch, twin: str
) -> None:
    """Every case is checked, so the one refused is named: here the second."""
    from autoware_carla_scenario.examples import run

    compose = run._compose_config

    def composed(name: str, overrides: list[str]) -> Any:
        cfg = compose(name, overrides)
        if name == twin:
            cfg.server.world_reset = "fast"
        return cfg

    monkeypatch.setattr(run, "_compose_config", composed)
    monkeypatch.setattr(
        run, "build_scenario", lambda *_, **__: pytest.fail("built a scenario")
    )
    with pytest.raises(
        run.RunConfigError,
        match=rf"^{re.escape(twin)}: server\.world_reset must be one of",
    ):
        run.run_batch([_CONCRETE, twin], [])


@pytest.mark.parametrize("multirun", [False, True])
def test_a_batch_raises_a_bad_config_value_with_hydra_full_error(
    monkeypatch: pytest.MonkeyPatch, multirun: bool
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.sweeper import expand

    monkeypatch.setattr(
        expand, "expand_config", lambda *_, **__: pytest.fail("expanded a sweep")
    )

    monkeypatch.setattr(
        run, "build_scenario", lambda *_, **__: pytest.fail("built a scenario")
    )
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setenv("SWEEP_RESUME_FROM", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scenario",
            *(["--multirun"] if multirun else []),
            f"scenario={_CONCRETE}*",
            "server.world_reset=fast",
        ],
    )
    with pytest.raises(run.RunConfigError, match="server.world_reset"):
        run.main()


# -- #3386: the sweep keys only the lanelet sweeper reads ----------------------

_RESUME_REFUSED = (
    "which a --multirun batch does not read; a batch resumes with "
    "--resume-from N, which counts cases across the whole batch"
)


@pytest.mark.parametrize(
    ("override", "shown"),
    [
        ("++sweep.resume_from=3", "3"),
        # A value the sweeper refuses is refused too, not ignored.
        ("++sweep.resume_from=abc", "'abc'"),
        ("++sweep.resume_from=0.0", "0.0"),
        ("++sweep.resume_from=false", "False"),
    ],
)
@pytest.mark.parametrize("slurm", [False, True])
def test_a_batch_refuses_a_sweep_resume_from(
    batch: _Batch,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    override: str,
    shown: str,
    slurm: bool,
) -> None:
    """A batch ran every case from the first and said nothing (#3386):
    refused as an invalid sweep is, naming the scenario and the key, before
    anything is built or submitted."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import settings, submit

    monkeypatch.delenv("HYDRA_FULL_ERROR", raising=False)
    overrides = ["+sweep.odd_sample.count=3", override]
    if slurm:
        monkeypatch.setattr(settings, "require_sbatch", lambda: None)
        monkeypatch.setattr(
            submit, "submit_batch", lambda *_, **__: pytest.fail("submitted")
        )
        overrides.append("launcher=slurm")
    with pytest.raises(SystemExit) as exited:
        run.run_batch([_CONCRETE], overrides, expand=True)
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert f"Error: {_CONCRETE}: sweep.resume_from is {shown}, {_RESUME_REFUSED}" in (
        err
    ), err
    assert "Traceback" not in err
    assert batch.configs == []


@pytest.mark.parametrize(
    "override", ["++sweep.resume_from=null", "++sweep.resume_from=0"]
)
def test_a_batch_takes_a_sweep_resume_from_left_unset(
    batch: _Batch, capsys: pytest.CaptureFixture[str], override: str
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit):
        run.run_batch([_CONCRETE], ["+sweep.odd_sample.count=3", override], expand=True)
    assert batch.labels == [f"{_CONCRETE}#{k}" for k in (1, 2, 3)]
    assert "sweep.resume_from" not in capsys.readouterr().err


@pytest.mark.parametrize("value", ["900", "120"])
@pytest.mark.parametrize("slurm", [False, True])
def test_a_batch_warns_once_that_it_does_not_apply_a_job_timeout(
    batch: _Batch,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    slurm: bool,
) -> None:
    """The lanelet sweeper's hard timeout, which a scenario for Autoware sets
    (docs/autoware.md): harmless in a batch, which runs every case, saying
    once that it does not apply it (#3386)."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import settings, submit

    overrides = ["+sweep.odd_sample.count=3", f"++sweep.job_timeout_seconds={value}"]
    if slurm:
        submitted: list[object] = []

        def submit_batch(*args: object, **_: object) -> int:
            submitted.append(args)
            return 0

        monkeypatch.setattr(settings, "require_sbatch", lambda: None)
        monkeypatch.setattr(submit, "submit_batch", submit_batch)
        overrides.append("launcher=slurm")
    with pytest.raises(SystemExit):
        run.run_batch([_CONCRETE], overrides, expand=True)
    err = capsys.readouterr().err
    warning = (
        f"Warning: {_CONCRETE}: sweep.job_timeout_seconds is {value}, which a "
        "--multirun batch does not apply"
    )
    assert err.count(warning) == 1, err
    assert "Error:" not in err, err
    if slurm:
        assert submitted
    else:
        assert batch.labels == [f"{_CONCRETE}#{k}" for k in (1, 2, 3)]


@pytest.mark.parametrize(
    "override", ["++sweep.job_timeout_seconds=null", "++sweep.job_timeout_seconds=0"]
)
def test_a_batch_says_nothing_of_a_job_timeout_left_unset(
    batch: _Batch, capsys: pytest.CaptureFixture[str], override: str
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(SystemExit):
        run.run_batch([_CONCRETE], ["+sweep.odd_sample.count=3", override], expand=True)
    assert batch.labels == [f"{_CONCRETE}#{k}" for k in (1, 2, 3)]
    assert "job_timeout_seconds" not in capsys.readouterr().err
