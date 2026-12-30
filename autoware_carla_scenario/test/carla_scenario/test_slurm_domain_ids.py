"""How the SLURM worker reads and takes a task's ROS domain ids
(``slurm.worker._env_domain_id`` and ``_take_domain``).

The ``_old_*`` oracles below are ``slurm/worker.py``'s ``_env_domain_id()``
and ``_take_domain()`` as they were before they moved into their own module
(#2124), copied verbatim but for their names and docstrings.  What the worker
has now must return the same, raise the same (type and message), and ask the
domains for the same ids in the same order.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from autoware_carla_scenario.constants import MAX_ROS_DOMAIN_ID
from autoware_carla_scenario.slurm import ports, worker
from autoware_carla_scenario.slurm.ports import RosDomains

# -- the oracles: slurm/worker.py as it was ------------------------------------


def _old_env_domain_id(value: str, key: str) -> int:
    text = value.strip()
    if not (text.isascii() and text.isdigit()):
        raise ValueError(
            f"{key} must be a ROS domain id, a whole number from 0 to "
            f"{MAX_ROS_DOMAIN_ID}, got {value!r}"
        )
    return int(text)


def _old_take_domain(domains: RosDomains, wanted: int, key: str) -> int:
    if not 0 <= wanted <= MAX_ROS_DOMAIN_ID:
        raise ValueError(
            f"{key} must be a ROS domain id, a whole number from 0 to "
            f"{MAX_ROS_DOMAIN_ID}, got {wanted}"
        )
    return domains.take(wanted)


# -- helpers --------------------------------------------------------------------


def _outcome(call: Any, *args: Any) -> tuple[Any, ...]:
    try:
        return ("returned", call(*args))
    except BaseException as exc:  # noqa: BLE001 -- compared, old and new
        return ("raised", type(exc), exc.args)


class _Domains:
    """What _take_domain() asks of a RosDomains: take(), recorded."""

    def __init__(self, answer: Any) -> None:
        self.asked: list[int] = []
        self._answer = answer

    def take(self, wanted: int) -> int:
        self.asked.append(wanted)
        if isinstance(self._answer, BaseException):
            raise self._answer
        return int(self._answer(wanted))


_VALUES = [
    "",
    " ",
    "0",
    "7",
    " 7 ",
    "\t42\n",
    " 7　",  # Unicode spaces, which str.strip() removes
    "007",
    str(MAX_ROS_DOMAIN_ID),
    str(MAX_ROS_DOMAIN_ID + 1),
    "999999999999999999999999",
    "-1",
    "+1",
    "1_000",
    "1.0",
    "1e3",
    "0x10",
    "٣",  # ARABIC-INDIC DIGIT THREE: isdigit(), not ASCII
    "²",  # SUPERSCRIPT TWO: isdigit(), int() refuses it
    "⅕",  # VULGAR FRACTION ONE FIFTH
    "1 2",
    "abc",
    "7\x00",
    "'quoted'",
    "a\ud800",
]


@pytest.mark.parametrize("value", _VALUES)
@pytest.mark.parametrize("key", ["ROS_DOMAIN_ID", "env.ROS_DOMAIN_ID", ""])
def test_an_environments_domain_id_is_read_as_it_was(value: str, key: str) -> None:
    assert _outcome(worker._env_domain_id, value, key) == _outcome(
        _old_env_domain_id, value, key
    )


def test_random_domain_ids_are_read_as_they_were() -> None:
    rng = random.Random(2124)
    alphabet = "0123456789 \t\n+-_.xe٣²　a"
    for _ in range(3000):
        value = "".join(rng.choice(alphabet) for _ in range(rng.randrange(6)))
        assert _outcome(worker._env_domain_id, value, "k") == _outcome(
            _old_env_domain_id, value, "k"
        ), value


_WANTED = [
    -(10**30),
    -2,
    -1,
    0,
    1,
    100,
    MAX_ROS_DOMAIN_ID - 1,
    MAX_ROS_DOMAIN_ID,
    MAX_ROS_DOMAIN_ID + 1,
    10**30,
    True,  # a bool is an int: RosDomains.take() refuses it, not this
    False,
]


@pytest.mark.parametrize("wanted", _WANTED)
@pytest.mark.parametrize(
    "answer",
    [
        lambda w: w,
        lambda w: w + 3,
        RuntimeError("no free ROS domain"),
        OSError(28, "no space"),
        KeyboardInterrupt(),
    ],
)
def test_a_domain_is_taken_as_it_was(wanted: int, answer: Any) -> None:
    new, old = _Domains(answer), _Domains(answer)
    assert _outcome(worker._take_domain, new, wanted, "ros.domain") == _outcome(
        _old_take_domain, old, wanted, "ros.domain"
    )
    assert new.asked == old.asked


def test_a_real_domain_is_taken_as_it_was(tmp_path: Any) -> None:
    new = RosDomains(tmp_path / "new")
    old = RosDomains(tmp_path / "old")
    try:
        for wanted in (5, 5, 0, MAX_ROS_DOMAIN_ID, MAX_ROS_DOMAIN_ID + 1, -1, True):
            assert _outcome(worker._take_domain, new, wanted, "k") == _outcome(
                _old_take_domain, old, wanted, "k"
            )
        assert new.mapping == old.mapping
    finally:
        new.release()
        old.release()


def test_the_worker_re_exports_the_checked_functions() -> None:
    # They live in slurm.ports (#2124).
    assert worker._env_domain_id is ports._env_domain_id
    assert worker._take_domain is ports._take_domain


def test_only_the_first_case_outside_the_chunk_takes_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2601: the Rerun and canvas cases another task runs were moved to this
    task's ROS domains, which it then held (and recorded) for its whole life;
    the first case's still are, as the queue's Autoware launcher is its."""
    asked: dict[str, Any] = {}

    def overrides(cfg: Any, slot: Any, domains: Any = None) -> dict[str, Any]:
        asked[cfg] = domains
        return {}

    class _Run:
        @staticmethod
        def _compose_config(scenario: str, overrides: list[str]) -> str:
            return scenario

    monkeypatch.setattr(worker, "worker_overrides", overrides)
    monkeypatch.setattr(worker, "_check_same_config", lambda *a: None)
    manifest: Any = {
        "cases": [{"scenario": f"case-{i}", "overrides": []} for i in range(5)]
    }
    domains = object()
    found = worker._batch_configs(
        _Run(),
        manifest,
        {"first_case": 0, "rerun_cases": [1, 3], "canvas_case": 4},
        [3],
        ["own-3"],
        object(),  # type: ignore[arg-type]
        domains,  # type: ignore[arg-type]
    )
    assert found == {0: "case-0", 1: "case-1", 3: "own-3", 4: "case-4"}
    assert asked == {"case-0": domains, "case-1": None, "case-4": None}


def test_the_first_case_is_composed_with_the_batchs_domain(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4470: two local jobs sharing a lock directory, as ``run_task`` runs
    them: each moves its own cases to its domains, exports one of its own,
    then composes the batch's first case again.  Composed with the batch's
    ``ROS_DOMAIN_ID`` (unset here), job 1's Autoware stack is in its cases'
    domain, it holds no other, and a config reading the variable is the one
    submitted; this process's own is the job's again afterwards."""
    import os

    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm.ports import PortSlot

    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    overrides = [
        "ego.entity=autoware",
        "autoware.launcher.type=command",
        "ros2.domain_id='${oc.decode:${oc.env:ROS_DOMAIN_ID,0}}'",
    ]
    scenario = "intersection_passing/straight_3npc"

    def submitted(index: int) -> dict[str, Any]:
        cfg = run._compose_config(scenario, list(overrides))
        return {
            "label": f"case{index}",
            "scenario": scenario,
            "overrides": list(overrides),
            "config": OmegaConf.to_container(cfg, resolve=True),
        }

    manifest: Any = {
        "cases": [submitted(0), submitted(1)],
        "launcher": {"type": "local", "jobs": 2},
    }
    record = {"first_case": 0}
    jobs = [RosDomains(tmp_path), RosDomains(tmp_path)]
    try:
        for job, (chunk, domains) in enumerate(zip([[0], [1]], jobs)):
            monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
            slot = PortSlot(index=job, base=20000 + 10 * job)
            batch_environ = dict(os.environ)
            configs = []
            for index in chunk:
                case = manifest["cases"][index]
                cfg = run._compose_config(case["scenario"], list(case["overrides"]))
                worker._check_same_config(case, cfg)
                worker.worker_overrides(cfg, slot, domains)
                configs.append(cfg)
            own = domains.mapping[0]
            os.environ["ROS_DOMAIN_ID"] = str(worker._take_domain(domains, 0, "k"))
            chosen = worker._batch_configs(
                run, manifest, record, chunk, configs, slot, domains, batch_environ
            )
            env = chosen[0].autoware.launcher.env
            assert env["ROS_DOMAIN_ID"] == str(own)
            assert domains.mapping == {0: own}
            assert os.environ["ROS_DOMAIN_ID"] == str(own)
        assert jobs[0].mapping != jobs[1].mapping
    finally:
        for domains in jobs:
            domains.release()


def test_the_batchs_environment_leaves_a_slurm_tasks_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A SLURM task changes no ROS_DOMAIN_ID: composed in the environment it
    has, unset or set, and with none given (``None``), as it always was."""
    import os

    seen: list[str | None] = []

    class _Run:
        @staticmethod
        def _compose_config(scenario: str, overrides: list[str]) -> str:
            seen.append(os.environ.get("ROS_DOMAIN_ID"))
            return scenario

    monkeypatch.setattr(worker, "worker_overrides", lambda *a: {})
    monkeypatch.setattr(worker, "_check_same_config", lambda *a: None)
    manifest: Any = {"cases": [{"scenario": "case-0", "overrides": []}]}
    slot: Any = object()
    for value in (None, "4"):
        if value is None:
            monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
        else:
            monkeypatch.setenv("ROS_DOMAIN_ID", value)
        for environ in (None, dict(os.environ)):
            worker._batch_configs(
                _Run(), manifest, {"first_case": 0}, [], [], slot, None, environ
            )
            assert seen.pop() == value
            assert os.environ.get("ROS_DOMAIN_ID") == value
