"""A batch's world faked for the SLURM launcher's tests: no CARLA, no scenario.

:func:`install` replaces what ``examples.run`` builds and runs a batch with
(``build_scenario``, ``ScenarioQueue``, ``resolve_map_paths``,
``build_traffic_backend``, ``use_canvas``), in the test's process for a local batch and, through
the ``sitecustomize`` the tests put on ``PYTHONPATH``, in every SLURM task.

A case's outcome depends only on its config, as a real one's should: the same
case passes or fails the same way whichever task runs it.  The fake queue
writes the files a run writes under the stem the runner would choose, and on
start runs a stand-in for CARLA -- a process with ``-carla-rpc-port=<port>`` on
its command line, in a session of its own, as ``CarlaServerManager`` starts
CARLA -- which it stops on exit.

Environment knobs: ``FAKE_CASE_SECONDS`` (each case takes this long),
``FAKE_SCENARIO_OVERRIDES`` (a JSON object: the overrides a scenario, by name,
is composed with besides its own, as if its YAML set them -- one case of a
batch set differently from another),
``FAKE_MEET_DIR`` and ``FAKE_MEET_COUNT`` (each queue waits, before its
first case, until that many processes have reached theirs: the jobs of a
local batch all run at once, holding what they took to run their cases --
:func:`_meet`),
``FAKE_CRASH_DIGESTS`` (comma-separated prefixes of case digests: the process
dies, ``os._exit``, on such a case once -- a file in ``FAKE_RECORD_DIR``
remembers it did), ``FAKE_RECORD_DIR`` (where each process writes the ports
and stems it ran with, and the batch-level settings each queue was built
with, ``queues.jsonl``).

A case whose digest is a multiple of 5 raises on every attempt (``ERROR``)
after its trajectory log was opened, as a real run that raises once it has
started does: its stem is taken, the next case's is the one after it.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autoware_carla_scenario.conditions import ConditionStatus, ScenarioResult
from autoware_carla_scenario.prepare.docker import backend_log_name
from autoware_carla_scenario.rerun import recording_path
from autoware_carla_scenario.scenario_runner import _run_file_stem


def _digest(cfg: Any) -> str:
    from omegaconf import OmegaConf

    data = OmegaConf.to_container(cfg.scenario, resolve=True)
    env = OmegaConf.to_container(cfg.environment, resolve=True)
    return hashlib.sha256(
        json.dumps([data, env], sort_keys=True, default=str).encode()
    ).hexdigest()


class FakeScenario:
    """What a case built: its config's digest, which decides its outcome."""

    def __init__(self, digest: str, port: int) -> None:
        self.digest = digest
        self.port = port


def _scenario_class(name: str) -> type:
    title = "".join(part.title() for part in name.split("_")) + "Scenario"
    return type(title, (FakeScenario,), {})


_CLASSES: dict[str, type] = {}


def fake_build(cfg: Any, **_: object) -> tuple[None, FakeScenario]:
    name = str(cfg.scenario.name)
    cls = _CLASSES.setdefault(name, _scenario_class(name))
    return None, cls(_digest(cfg), int(cfg.server.port))


class FakeQueue:
    """Runs fake scenarios, writing a run's files, on a fake CARLA."""

    def __init__(self, **kwargs: Any) -> None:
        self.output_dir = Path(kwargs["output_dir"])
        self.port = int(kwargs["port"])
        self.tm_port = int(kwargs["tm_port"])
        self.extra = list(kwargs.get("server_extra_args") or [])
        # Hands each trajectory log on as the runner does (rerun.enabled).
        self.rerun = kwargs.get("rerun")
        self._pending: list[tuple[FakeScenario, Any, str | None]] = []
        self._errored: list[int] = []
        self._carla: subprocess.Popen[bytes] | None = None
        _record_queue(kwargs)

    def add(
        self,
        scenario: FakeScenario,
        *,
        timeout_seconds: float | None = None,
        case: Any = None,
        file_stem: str | None = None,
        traffic: Any = None,
    ) -> None:
        self._pending.append((scenario, case, file_stem))

    def __enter__(self) -> "FakeQueue":
        self._carla = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time\nwhile True: time.sleep(1)",
                f"-carla-rpc-port={self.port}",
                *self.extra,
                # What the tests' clean-up looks for: never a real CARLA.
                "--fake-carla",
            ],
            start_new_session=True,
        )
        record = os.environ.get("FAKE_RECORD_DIR")
        if record:
            path = Path(record) / f"carla-{os.getpid()}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic: a reader that sees the name sees the whole record.
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "pid": self._carla.pid,
                        "port": self.port,
                        "tm_port": self.tm_port,
                        "extra": self.extra,
                    }
                )
            )
            os.replace(tmp, path)
        return self

    def __exit__(self, *_: object) -> None:
        if self._carla is not None:
            try:
                os.killpg(self._carla.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self._carla.wait()
            self._carla = None

    def errored_indices(self) -> list[int]:
        return list(self._errored)

    def run_all(self, **_: object) -> list[ScenarioResult]:
        results: list[ScenarioResult] = []
        self._errored = []
        pending, self._pending = self._pending, []
        _meet()
        for i, (scenario, _case, file_stem) in enumerate(pending):
            name = type(scenario).__name__
            stem = file_stem or _run_file_stem(self.output_dir, name)
            seconds = float(os.environ.get("FAKE_CASE_SECONDS", "0"))
            if seconds:
                time.sleep(seconds)
            _maybe_crash(scenario)
            value = int(scenario.digest[:8], 16)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if value % 5 == 0:
                # Raised on every attempt, once its trajectory log was opened.
                (self.output_dir / f"{stem}.trajectory.jsonl").write_text("")
                if self.rerun is not None:
                    self.rerun.submit(
                        self.output_dir / f"{stem}.trajectory.jsonl", stem
                    )
                self._errored.append(i)
                results.append(
                    ScenarioResult(
                        passed=False,
                        message="Errored after 1 attempt(s): RuntimeError: no ground",
                        elapsed_seconds=0.0,
                    )
                )
                continue
            passed = value % 3 != 0
            result = ScenarioResult(
                passed=passed,
                message="ok" if passed else f"failed at {value % 97}",
                elapsed_seconds=(value % 1000) / 10.0,
                condition_statuses=[
                    ConditionStatus(
                        label="pass[0](goal)",
                        satisfied=passed,
                        message=f"digest {scenario.digest[:12]}",
                        condition_type="FakeCondition",
                        role="pass",
                        details={"value": value % 1000},
                    )
                ],
            )
            (self.output_dir / f"{stem}.trajectory.jsonl").write_text(
                json.dumps(
                    {
                        "type": "world",
                        "schema_version": 2,
                        "map": "Carla/Maps/M",
                        # The Rerun converter requires the world's episode
                        # (a CARLA episode id: small); without it no case's
                        # log converts, and only the cases that raise (an
                        # empty log) make a recording.
                        "episode": 1,
                        # What tells the cases' logs apart (and an unknown
                        # field to the Rerun converter: skipped, with a warning).
                        "digest": scenario.digest,
                    }
                )
                + "\n"
            )
            trajectory = self.output_dir / f"{stem}.trajectory.jsonl"
            if self.rerun is not None:
                result.rerun_recording = str(recording_path(trajectory))
            # Written before the log is handed to the converter, which reads
            # the result beside it: handed first, it can read the file while
            # it is written (an empty document) and fail.
            (self.output_dir / f"{stem}_result.json").write_text(
                result.to_json(indent=2)
            )
            if self.rerun is not None:
                self.rerun.submit(trajectory, stem)
            _record_stem(stem, scenario)
            results.append(result)
        return results


#: The ``canvas.config`` the process last applied (:func:`fake_use_canvas`).
_CANVAS: str | None = None


def fake_use_canvas(config: Any) -> Path | None:
    """``canvas.use_canvas`` without carla_canvas: remembers *config*."""
    global _CANVAS
    _CANVAS = None if config is None or str(config) == "" else str(config)
    return None if _CANVAS is None else Path(_CANVAS)


def queue_settings(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The batch-level settings a queue was built with (*kwargs*), and the
    process's canvas and heavy metrics as it was built: what must not depend
    on which task, or how many, ran the batch's cases."""
    from autoware_carla_scenario.commonroad.session import commonroad_settings

    rerun = kwargs.get("rerun")
    t4scene = kwargs.get("t4scene")
    return {
        "rerun": None
        if rerun is None
        else {
            "strict": rerun._strict,
            "lidar_max_points": rerun._lidar_max_points,
            "cameras": rerun._cameras,
        },
        "t4": kwargs.get("t4") is not None,
        "t4scene": None
        if t4scene is None
        else {"step_s": t4scene.step_s, "max_distance_m": t4scene.max_distance_m},
        "cooldown_seconds": kwargs.get("cooldown_seconds"),
        "max_tick_rate_hz": kwargs.get("max_tick_rate_hz"),
        "world_reset": kwargs.get("world_reset"),
        "reload_every": kwargs.get("reload_every"),
        "canvas": _CANVAS,
        "heavy_metrics": commonroad_settings().heavy_metrics,
    }


def _record_queue(kwargs: dict[str, Any]) -> None:
    record = os.environ.get("FAKE_RECORD_DIR")
    if not record:
        return
    with open(Path(record) / "queues.jsonl", "a") as stream:
        stream.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "task": os.environ.get("SLURM_ARRAY_TASK_ID"),
                    "settings": queue_settings(kwargs),
                    # What a containerised backend's log is named in this
                    # process (#4502).
                    "backend_log": backend_log_name("fake"),
                }
            )
            + "\n"
        )


def compose_with_scenario_overrides(compose: Any) -> Any:
    """*compose* (``examples.run._compose_config``), adding to a scenario's
    overrides those ``FAKE_SCENARIO_OVERRIDES`` names for it."""

    def composed(name: str, overrides: list[str]) -> Any:
        extra = json.loads(os.environ.get("FAKE_SCENARIO_OVERRIDES") or "{}")
        return compose(name, [*overrides, *extra.get(name, [])])

    composed.__wrapped__ = compose  # type: ignore[attr-defined]
    return composed


def _record_stem(stem: str, scenario: FakeScenario) -> None:
    record = os.environ.get("FAKE_RECORD_DIR")
    if not record:
        return
    with open(Path(record) / "stems.jsonl", "a") as stream:
        stream.write(
            json.dumps(
                {
                    "stem": stem,
                    "digest": scenario.digest,
                    "port": scenario.port,
                    "pid": os.getpid(),
                    "task": os.environ.get("SLURM_ARRAY_TASK_ID"),
                }
            )
            + "\n"
        )


def _meet() -> None:
    """Wait until ``FAKE_MEET_COUNT`` processes have come here
    (``FAKE_MEET_DIR``), each leaving ``<pid>.here``; one that saw them all
    leaves ``<pid>.met``, one that gave up waiting (60 s) does not."""
    meet = os.environ.get("FAKE_MEET_DIR")
    if not meet:
        return
    count = int(os.environ["FAKE_MEET_COUNT"])
    directory = Path(meet)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{os.getpid()}.here").write_text("")
    deadline = time.monotonic() + 60.0
    while len(list(directory.glob("*.here"))) < count:
        if time.monotonic() > deadline:
            return
        time.sleep(0.05)
    (directory / f"{os.getpid()}.met").write_text("")


def _maybe_crash(scenario: FakeScenario) -> None:
    """Die (``os._exit``) once on a case whose digest starts with a marker."""
    markers = [m for m in os.environ.get("FAKE_CRASH_DIGESTS", "").split(",") if m]
    record = os.environ.get("FAKE_RECORD_DIR")
    for marker in markers:
        if scenario.digest.startswith(marker) and record:
            flag = Path(record) / f"crashed-{marker}"
            if not flag.exists():
                flag.write_text("1")
                os._exit(9)


def fake_map_paths(_map: Any) -> SimpleNamespace:
    return SimpleNamespace(
        install_xodr=None,
        overwrite_xodr=False,
        opendrive_path=None,
        lanelet2_path=None,
        name="M",
        projector_type=None,
    )


def _strict_coverage_unchecked(converter: Any) -> None:
    """``rerun.check_strict_coverage`` in a task: nothing refused."""


def install(run: Any = None) -> None:
    """Fake the world of ``examples.run`` (*run*, imported if not given)."""
    if run is None:
        from autoware_carla_scenario.examples import run as imported

        run = imported
    run.build_scenario = fake_build
    run.ScenarioQueue = FakeQueue
    run.resolve_map_paths = fake_map_paths
    run.build_traffic_backend = lambda _cfg: None
    run.use_canvas = fake_use_canvas
    # A strict converter is built whatever the installed converter knows: the
    # settings a batch decides are under test, not whether that converter
    # knows every record type the framework writes (#2298).
    from autoware_carla_scenario import rerun

    rerun.check_strict_coverage = _strict_coverage_unchecked
    if not hasattr(run._compose_config, "__wrapped__"):
        run._compose_config = compose_with_scenario_overrides(run._compose_config)
