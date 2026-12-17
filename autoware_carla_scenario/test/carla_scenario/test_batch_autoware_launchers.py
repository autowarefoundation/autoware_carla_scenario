"""A batch's queue prepares, and closes, every case's Autoware launcher (#3574).

Each case's ego starts its stacks with the launcher its own config builds
(:func:`build_autoware_launcher`, cached by its settings).  The queue is built
from the first case's config, whose launcher is not every case's: a first case
that is not an Autoware one has none, and a case whose ``autoware.launcher``
differs (an extra ``env`` entry is enough) has another.  Each must be prepared
-- its logs in the batch's directory, a docker workspace checked before CARLA
starts -- and closed with the queue.
"""

from __future__ import annotations

import signal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import DictConfig

from autoware_carla_scenario.entity.bridged_ego import BridgedEgoEntity
from autoware_carla_scenario.server import CarlaServerManager

_SCENARIO = "lane_change/left"
_COMMAND = [
    "ego.entity=autoware",
    "autoware.launcher.type=command",
    "autoware.launcher.command=[sleep,1]",
]


def _map_paths() -> SimpleNamespace:
    return SimpleNamespace(
        install_xodr=None,
        overwrite_xodr=False,
        opendrive_path=None,
        lanelet2_path=None,
        name="M",
        projector_type=None,
    )


def _run_batch_queue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configs: list[DictConfig]
) -> list[Any]:
    """Build the batch's queue for *configs*, start and stop it (no CARLA),
    and return the launcher each Autoware case's ego starts its stacks with,
    each recording its close() in ``closed``."""
    from autoware_carla_scenario.examples import run

    # Launchers of this test's own: another's would come prepared.
    monkeypatch.setattr(run, "_AUTOWARE_LAUNCHERS", {})
    run.check_batch_configs(configs, [f"c{i}" for i in range(len(configs))])
    launchers: list[Any] = []
    for cfg in configs:
        ego = run.build_ego_entity(cfg)
        if isinstance(ego, BridgedEgoEntity) and ego.launcher is not None:
            launchers.append(ego.launcher)
    distinct = [
        x for i, x in enumerate(launchers) if all(x is not y for y in launchers[:i])
    ]
    closed: list[Any] = []
    for launcher in distinct:
        monkeypatch.setattr(
            launcher,
            "close",
            lambda launcher=launcher: closed.append(launcher),
        )
    monkeypatch.setattr(CarlaServerManager, "start", lambda self: None)
    monkeypatch.setattr(CarlaServerManager, "stop", lambda self: None)

    queue = run._batch_queue(configs[0], _map_paths(), tmp_path, case_configs=configs)
    monkeypatch.setattr(queue, "_start_world", lambda: None)
    for launcher in launchers:
        assert launcher.log_dir is None
    queue.start()
    for launcher in launchers:
        assert launcher.log_dir == tmp_path
    assert closed == []
    queue.stop()
    # Each once, however many cases share it.
    assert closed == distinct
    return launchers


def test_a_later_autoware_case_after_an_autopilot_one_is_prepared_and_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autoware_carla_scenario.examples import run

    c1 = run._compose_config(_SCENARIO, ["ego.entity=autopilot"])
    c2 = run._compose_config(_SCENARIO, _COMMAND)
    assert run.build_autoware_launcher(c1) is None

    (launcher,) = _run_batch_queue(monkeypatch, tmp_path, [c1, c2])
    assert launcher is run.build_autoware_launcher(c2)


def test_cases_whose_launchers_differ_in_env_are_each_prepared_and_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autoware_carla_scenario.examples import run

    c1 = run._compose_config(_SCENARIO, _COMMAND)
    c2 = run._compose_config(_SCENARIO, [*_COMMAND, "+autoware.launcher.env.X=1"])

    first, second = _run_batch_queue(monkeypatch, tmp_path, [c1, c2])
    assert first is not second
    assert second.env == {"X": "1"}


def test_cases_sharing_a_launcher_prepare_and_close_it_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A batch of one launcher, as before: the first case's, once."""
    from autoware_carla_scenario.examples import run

    c1 = run._compose_config(_SCENARIO, _COMMAND)
    c2 = run._compose_config("lane_change_fail/right", _COMMAND)

    first, second = _run_batch_queue(monkeypatch, tmp_path, [c1, c2])
    assert first is second


def test_a_local_batch_hands_its_queue_every_case_s_launcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_batch builds its queue with the launchers of all its cases, not
    only the first one's (an autopilot case's: none)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    monkeypatch.setattr(run, "_AUTOWARE_LAUNCHERS", {})
    compose = run._compose_config
    extra = {"lane_change/left": ["ego.entity=autopilot"]}
    extra["lane_change_fail/right"] = _COMMAND

    def composed(name: str, overrides: list[str]) -> DictConfig:
        # The launcher on every case, as a batch must share it.
        return compose(name, [*overrides, *_COMMAND[1:], *extra[name]])

    queues: list[dict[str, Any]] = []

    class FakeQueue:
        def __init__(self, **kwargs: Any) -> None:
            queues.append(kwargs)

        def add(self, scenario: object, **_: object) -> None:
            pass

        def __enter__(self) -> FakeQueue:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def run_all(self, **_: object) -> list[object]:
            return []

        def errored_indices(self) -> list[int]:
            return []

    monkeypatch.setattr(run, "_compose_config", composed)
    monkeypatch.setattr(run, "build_scenario", lambda cfg, **_: (None, object()))
    monkeypatch.setattr(run, "ScenarioQueue", FakeQueue)
    monkeypatch.setattr(run, "resolve_map_paths", lambda _m: _map_paths())
    monkeypatch.setattr(run, "build_traffic_backend", lambda _cfg: None)
    monkeypatch.setattr(run, "_make_batch_output_dir", lambda: None)
    monkeypatch.setattr(run, "_print_summary", lambda *a, **k: True)

    with pytest.raises(SystemExit):
        run.run_batch(list(extra), [])

    (kwargs,) = queues
    assert kwargs["autoware_launcher"] is None
    (launcher,) = kwargs["autoware_launchers"]
    assert launcher is run.build_autoware_launcher(
        composed("lane_change_fail/right", [])
    )


def test_a_slurm_task_hands_its_queue_every_case_s_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker builds its queue with its cases' configs (case_configs), so
    the queue prepares each Autoware case's launcher, not only the first's."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import worker
    from autoware_carla_scenario.slurm.manifest import (
        MANIFEST_VERSION,
        BatchLayout,
        write_json,
    )

    layout = BatchLayout(tmp_path / "batch")
    overrides = [["ego.entity=autopilot"], _COMMAND]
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
    slot = SimpleNamespace(
        rpc=31500,
        streaming=31501,
        secondary=31502,
        to_dict=dict,
        release=lambda keep_lock=False: None,
    )

    def no_watchdog(*_args: object) -> None:
        raise OSError("no watchdog here")

    class _Built(Exception):
        pass

    seen: list[Any] = []

    def batch_queue(*_args: object, case_configs: Any = (), **_kw: object) -> None:
        seen.append(list(case_configs))
        raise _Built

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
    monkeypatch.setattr(run, "resolve_map_paths", lambda _m: _map_paths())
    monkeypatch.setattr(run, "_batch_queue", batch_queue)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        worker.run_task(layout.manifest, 0, 0)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

    (configs,) = seen
    assert [cfg.ego.entity for cfg in configs] == ["autopilot", "autoware"]
    assert run.build_autoware_launcher(configs[0]) is None
    assert run.build_autoware_launcher(configs[1]) is not None
