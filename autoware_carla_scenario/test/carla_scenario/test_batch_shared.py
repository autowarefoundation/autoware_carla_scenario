"""A batch's cases share one CARLA server, its backends and one ODD (#3572,
#3573, #3575).

The queue is built from the batch's first case (``_batch_queue``): the
server it starts, paces, resets and cools down (``server.*``), the backends
it starts (``backends``) and the ODD it measures every case against
(``odd``).  A batch whose cases differ in any of them is refused up front,
naming the key and the cases, rather than running a later case with the
first case's settings -- ``server.host`` and ``server.port`` too: the queue
dials the first case's server, and a SLURM or Flyte task moves every case of
it to its own port alike.
"""

from __future__ import annotations

import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import DictConfig, OmegaConf

_SCENARIO = "cut_in/left"


def _compose(*overrides: str) -> DictConfig:
    from autoware_carla_scenario.examples import run

    return run._compose_config(_SCENARIO, list(overrides))


def test_identical_cases_are_accepted() -> None:
    from autoware_carla_scenario.examples import run

    same = ["server.max_tick_rate_hz=20", "server.world_reset=soft"]
    run.check_batch_configs([_compose(*same), _compose(*same)], ["A", "B"])


@pytest.mark.parametrize(
    ("override", "key", "found"),
    [
        (
            "server.max_tick_rate_hz=20",
            "server.max_tick_rate_hz",
            "None in A; 20 in B",
        ),
        (
            "server.fog_density_scale=0.01",
            "server.fog_density_scale",
            "None in A; 0.01 in B",
        ),
        ("server.quality_level=Low", "server.quality_level", "None in A; 'Low' in B"),
        ("server.world_reset=soft", "server.world_reset", "'reload' in A; 'soft' in B"),
        ("server.reload_every=3", "server.reload_every", "0 in A; 3 in B"),
        (
            "server.cooldown_seconds=10",
            "server.cooldown_seconds",
            "2.0 in A; 10 in B",
        ),
        (
            "server.cooldown_max_retries=2",
            "server.cooldown_max_retries",
            "0 in A; 2 in B",
        ),
        ("server.ray_tracing=false", "server.ray_tracing", "None in A; False in B"),
    ],
)
def test_cases_differing_in_a_server_setting_are_refused(
    override: str, key: str, found: str
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(run.RunConfigError) as refused:
        run.check_batch_configs([_compose(), _compose(override)], ["A", "B"])
    assert f"must share one CARLA server, but {key} differs: {found}." in str(
        refused.value
    )


def test_the_server_backend_and_its_maps_dir_are_compared() -> None:
    from autoware_carla_scenario.examples import run

    def server(**settings: object) -> DictConfig:
        return OmegaConf.create({"server": {"host": "localhost", **settings}})

    with pytest.raises(run.RunConfigError, match=r"server\.backend differs"):
        run.check_batch_server(
            [server(backend="carla"), server(backend="mini_carla")], ["A", "B"]
        )
    with pytest.raises(run.RunConfigError, match=r"server\.mini_carla_maps_dir"):
        run.check_batch_server(
            [server(mini_carla_maps_dir=None), server(mini_carla_maps_dir="/m")]
        )


@pytest.mark.parametrize(
    ("override", "key"),
    [
        (["server.port=31500"], "server.port"),
        (["server.host=127.0.0.1"], "server.host"),
    ],
)
def test_cases_differing_in_server_host_or_port_are_refused(
    override: list[str], key: str
) -> None:
    """The batch dials its first case's server: a case naming another would
    silently run on it."""
    from autoware_carla_scenario.examples import run

    with pytest.raises(run.RunConfigError) as refused:
        run.check_batch_configs([_compose(), _compose(*override)], ["A", "B"])
    message = str(refused.value)
    assert f"must share one CARLA server, but {key} differs:" in message
    assert "or run the cases as separate batches" in message


def test_a_slurm_task_s_port_rewrite_keeps_its_cases_on_one_server() -> None:
    """worker_overrides moves every case of a task to the task's port alike,
    so the worker's comparison after it accepts cases submitted alike."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm.worker import worker_overrides

    slot = SimpleNamespace(
        rpc=31500, traffic_manager=31501, autoware_bridge=31502, driver_bridge=31503
    )
    configs = [_compose(), _compose("traffic.vehicles.speed_factor.mean=1.3")]
    for cfg in configs:
        worker_overrides(cfg, slot)  # type: ignore[arg-type]
    assert {int(cfg.server.port) for cfg in configs} == {31500}
    run.check_batch_shared(configs, ["A", "B"])


def test_an_empty_or_absent_server_block_sets_nothing() -> None:
    from autoware_carla_scenario.examples import run

    run.check_batch_server(
        [
            OmegaConf.create({"server": {}}),
            OmegaConf.create({}),
            OmegaConf.create({"server": None}),
        ]
    )
    with pytest.raises(run.RunConfigError, match=r"server\.port differs"):
        run.check_batch_server(
            [
                OmegaConf.create({"server": {}}),
                OmegaConf.create({"server": {"port": 1}}),
            ]
        )


def test_a_number_given_as_an_int_or_a_float_is_one_setting() -> None:
    from autoware_carla_scenario.examples import run

    run.check_batch_configs(
        [_compose("server.cooldown_seconds=2"), _compose("server.cooldown_seconds=2.0")]
    )


def test_cases_differing_in_a_backends_setting_are_refused() -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(run.RunConfigError) as refused:
        run.check_batch_configs(
            [_compose(), _compose("backends.ardy.startup_timeout_s=600")],
            ["A", "B"],
        )
    assert (
        "must share the same backends settings, but backends.ardy.startup_timeout_s "
        "differs: 1800 in A; 600 in B." in str(refused.value)
    )
    with pytest.raises(run.RunConfigError, match=r"backends\.ardy\.image differs"):
        run.check_batch_configs(
            [_compose(), _compose("++backends.ardy.image=my/ardy:gpu")], ["A", "B"]
        )


def _odd_file(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "urban.yaml"
    path.write_text("TAXONOMY:\n  a: [x]\n  b: [y]\n", encoding="utf-8")
    return path


def test_cases_naming_different_odds_are_refused(tmp_path: Path) -> None:
    from autoware_carla_scenario.examples import run

    urban = _odd_file(tmp_path)
    with pytest.raises(run.RunConfigError) as refused:
        run.check_batch_configs(
            [_compose(), _compose(f"odd={urban}"), _compose()], ["A", "B", "C"]
        )
    message = str(refused.value)
    assert "must be measured against one ODD, but odd differs:" in message
    assert "'default' in A, C" in message
    assert f"{str(urban)!r} in B" in message


def test_cases_naming_one_odd_differently_are_accepted(tmp_path: Path) -> None:
    """``odd=null`` is the default ODD; two copies of a file define one ODD."""
    from autoware_carla_scenario.examples import run

    run.check_batch_configs([_compose("odd=default"), _compose("odd=null")])
    run.check_batch_configs(
        [
            _compose(f"odd={_odd_file(tmp_path / 'one')}"),
            _compose(f"odd={_odd_file(tmp_path / 'two')}"),
        ]
    )


def test_cases_differing_in_odd_case_are_accepted() -> None:
    from autoware_carla_scenario.examples import run

    run.check_batch_configs([_compose(), _compose("++odd_case=null")])


def test_the_worker_refuses_cases_differing_in_server_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SLURM task's cases, for a manifest the submitting process did not
    check, are refused before its queue is built (#3572)."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import worker
    from autoware_carla_scenario.slurm.manifest import (
        MANIFEST_VERSION,
        BatchLayout,
        write_json,
    )

    layout = BatchLayout(tmp_path / "batch")
    overrides = [[], ["server.max_tick_rate_hz=20"]]
    write_json(
        layout.manifest,
        {
            "version": MANIFEST_VERSION,
            "cases": [
                {
                    "index": i,
                    "label": f"s#{i + 1}",
                    "scenario": _SCENARIO,
                    "overrides": overrides[i],
                    "stem": f"S{i}",
                    "scenario_class": "object",
                }
                for i in range(2)
            ],
            "launcher": {},
        },
    )
    write_json(layout.submission(0), {"index": 0, "job_id": "77", "chunks": [[0, 1]]})
    released: list[bool] = []
    slot = SimpleNamespace(
        rpc=31500,
        to_dict=dict,
        release=lambda keep_lock=False: released.append(keep_lock),
    )

    def no_watchdog(*_args: object) -> None:
        raise OSError("no watchdog here")

    def no_queue(*_args: object, **_kw: object) -> None:
        raise AssertionError("built the queue")

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    monkeypatch.setattr(worker, "acquire_slot", lambda *_a, **_k: slot)
    monkeypatch.setattr(worker, "CarlaWatchdog", no_watchdog)
    monkeypatch.setattr(
        worker, "worker_overrides", lambda _cfg, _slot, _domains=None: {}
    )
    monkeypatch.setattr(worker, "kill_carla_on_port", lambda _port: [])
    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "_cap_malloc_arenas", lambda: None)
    monkeypatch.setattr(run, "build_scenario", lambda *_a, **_k: (None, object()))
    monkeypatch.setattr(run, "_batch_queue", no_queue)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        assert worker.run_task(layout.manifest, 0, 0) == 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    status = layout.read_task(0, 0)
    assert status is not None and status.get("state") == "failed"
    error = status.get("error")
    assert "must share one CARLA server" in error
    assert "server.max_tick_rate_hz differs" in error
    assert "s#2" in error
    assert released == [False]
