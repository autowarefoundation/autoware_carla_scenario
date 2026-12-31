"""Backends a run needs started before it (autoware_carla_scenario.prepare).

No docker runs here: the backends are fakes, and docker's command line is
recorded rather than run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Mapping, Optional

import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario import SmartPedestrianControllerAction
from autoware_carla_scenario.pedestrian.ardy import DEFAULT_IMAGE, ArdyBackend
from autoware_carla_scenario.prepare import (
    Backend,
    BackendPreparer,
    InsufficientResourcesError,
    Resources,
)
from autoware_carla_scenario.prepare import docker as docker_module
from autoware_carla_scenario.prepare import host as host_module
from autoware_carla_scenario.prepare import pool as pool_module
from autoware_carla_scenario.prepare.declare import (
    action_backends,
    need_prepare,
    required_backends,
    scenario_backends,
)
from autoware_carla_scenario.prepare.host import Gpu, HostResources, assign_gpus
from autoware_carla_scenario.prepare.pool import BackendPool, running_backend


class _Fake:
    """A backend that records what was done to it."""

    backend_name: ClassVar[str] = "fake"
    built: ClassVar[list["_Fake"]] = []

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.settings = dict(settings)
        self.started: Optional[tuple[Optional[Path], Optional[int]]] = None
        self.closed = 0
        _Fake.built.append(self)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any]) -> "_Fake":
        return cls(settings)

    @property
    def name(self) -> str:
        return self.backend_name

    def resources(self) -> Resources:
        return Resources(
            gpu_memory_mb=int(self.settings.get("gpu", 0)),
            memory_mb=int(self.settings.get("ram", 0)),
        )

    def start(self, log_dir: Optional[Path] = None, gpu: Optional[int] = None) -> None:
        if self.settings.get("fail"):
            raise RuntimeError("would not start")
        self.started = (log_dir, gpu)

    def address(self) -> str:
        return "127.0.0.1:1"

    def close(self) -> None:
        self.closed += 1


class _Other(_Fake):
    backend_name: ClassVar[str] = "other"


@pytest.fixture(autouse=True)
def _clean() -> Any:
    _Fake.built.clear()
    yield
    pool_module._ACTIVE = None


def test_the_contract_is_what_the_pool_and_the_backends_are() -> None:
    assert isinstance(BackendPool(), BackendPreparer)
    assert isinstance(_Fake({}), Backend)
    assert isinstance(ArdyBackend.from_settings({}), Backend)


class TestNeedPrepare:
    def test_a_class_declares_the_backends_it_needs(self) -> None:
        @need_prepare(_Fake)
        class Action:
            pass

        assert required_backends(Action) == (_Fake,)
        assert required_backends(Action()) == (_Fake,)

    def test_a_subclass_needs_its_bases_backends_and_its_own(self) -> None:
        @need_prepare(_Fake)
        class Base:
            pass

        @need_prepare(_Other, _Fake)
        class Derived(Base):
            pass

        assert required_backends(Derived) == (_Fake, _Other)
        assert required_backends(Base) == (_Fake,)

    def test_an_undecorated_class_needs_nothing(self) -> None:
        assert required_backends(object()) == ()

    def test_only_a_backend_class_is_taken(self) -> None:
        with pytest.raises(TypeError, match="backend_name"):
            need_prepare(object)

    def test_the_smart_pedestrian_needs_ardy(self) -> None:
        assert required_backends(SmartPedestrianControllerAction) == (ArdyBackend,)

    def test_actions_are_scanned_each_backend_once(self) -> None:
        @need_prepare(_Fake)
        class A:
            pass

        @need_prepare(_Other, _Fake)
        class B:
            pass

        assert action_backends([A(), B(), A()]) == (_Fake, _Other)

    def test_a_declarative_scenarios_actions_are_read_before_setup(self) -> None:
        scenario = SimpleNamespace(
            compiled=SimpleNamespace(
                actions=[
                    SimpleNamespace(
                        spec=SimpleNamespace(target="..actions:WalkStraightAction")
                    ),
                    SimpleNamespace(
                        spec=SimpleNamespace(
                            target="..actions:SmartPedestrianControllerAction"
                        )
                    ),
                ]
            )
        )
        assert scenario_backends(scenario) == (ArdyBackend,)


class TestBackendPool:
    def test_each_backend_starts_once_with_its_settings(self, tmp_path: Path) -> None:
        @need_prepare(_Fake)
        class Scenario:
            pass

        pool = BackendPool({"fake": {"x": 1}}, check_resources=False)
        pool.prepare_scenarios([Scenario(), Scenario()], log_dir=tmp_path)
        pool.prepare_actions([Scenario()], log_dir=tmp_path)
        assert len(_Fake.built) == 1
        assert _Fake.built[0].settings == {"x": 1}
        assert _Fake.built[0].started == (tmp_path, None)
        assert pool.backend("fake") is _Fake.built[0]

    def test_null_settings_are_the_defaults(self) -> None:
        @need_prepare(_Fake)
        class Scenario:
            pass

        pool = BackendPool({"fake": None}, check_resources=False)  # type: ignore[dict-item]
        pool.prepare_scenarios([Scenario()])
        assert _Fake.built[0].settings == {}
        pool.close()

    @pytest.mark.parametrize("value", [False, 0, "", "abc", 5, [("x", 1)]])
    def test_settings_that_are_not_a_mapping_are_refused(self, value: object) -> None:
        # Not read as "all defaults" (false, 0, '') nor refused by dict()
        # without naming the key ('abc', 5) (#2182).
        with pytest.raises(ValueError) as error:
            BackendPool({"fake": value}, check_resources=False)  # type: ignore[dict-item]
        assert str(error.value) == f"backends.fake must be a mapping, got {value!r}"

    def test_close_stops_every_backend(self) -> None:
        @need_prepare(_Fake, _Other)
        class Scenario:
            pass

        pool = BackendPool(check_resources=False)
        pool.prepare_scenarios([Scenario()])
        pool.close()
        pool.close()
        assert [b.closed for b in _Fake.built] == [1, 1]
        assert pool.backend("fake") is None

    def test_a_host_without_room_refuses_before_anything_starts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @need_prepare(_Fake)
        class Scenario:
            pass

        monkeypatch.setattr(
            pool_module,
            "probe_host",
            lambda: HostResources(gpus=(Gpu(0, "GPU-a", 8000),), memory_mb=64000),
        )
        pool = BackendPool({"fake": {"gpu": 24000, "ram": 1000}})
        with pytest.raises(InsufficientResourcesError, match="24000 MiB of GPU memory"):
            pool.prepare_scenarios([Scenario()])
        assert _Fake.built[0].started is None

    def test_a_backend_is_started_on_the_gpu_chosen_for_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        @need_prepare(_Fake)
        class Scenario:
            pass

        monkeypatch.setattr(
            pool_module,
            "probe_host",
            lambda: HostResources(
                gpus=(Gpu(0, "GPU-a", 8000), Gpu(1, "GPU-b", 40000)), memory_mb=64000
            ),
        )
        BackendPool({"fake": {"gpu": 24000}}).prepare_scenarios([Scenario()])
        assert _Fake.built[0].started == (None, 1)

    def test_a_backend_that_fails_to_start_is_closed(self) -> None:
        @need_prepare(_Fake)
        class Scenario:
            pass

        pool = BackendPool({"fake": {"fail": True}}, check_resources=False)
        with pytest.raises(RuntimeError, match="would not start"):
            pool.prepare_scenarios([Scenario()])
        assert _Fake.built[0].closed == 1
        assert pool.backend("fake") is None

    def test_an_action_finds_the_backend_its_queue_started(self) -> None:
        @need_prepare(_Fake)
        class Scenario:
            pass

        pool = BackendPool(check_resources=False)
        pool.prepare_scenarios([Scenario()])
        assert running_backend(_Fake) is _Fake.built[0]
        pool.close()
        assert pool_module._ACTIVE is None

    def test_an_action_starts_a_backend_no_queue_prepared(self) -> None:
        pool = BackendPool(check_resources=False)
        pool_module._ACTIVE = pool
        backend = running_backend(_Fake)
        assert backend is _Fake.built[0]
        assert pool.backend("fake") is backend


class TestAssignGpus:
    def test_host_memory_is_added_up(self) -> None:
        host = HostResources(gpus=(), memory_mb=10000)
        with pytest.raises(InsufficientResourcesError, match="12000 MiB needed"):
            assign_gpus(
                [("a", Resources(memory_mb=6000)), ("b", Resources(memory_mb=6000))],
                host,
            )

    def test_a_gpu_is_needed_when_none_is_visible(self) -> None:
        with pytest.raises(InsufficientResourcesError, match="none is visible"):
            assign_gpus([("a", Resources(gpu_memory_mb=1))], HostResources((), 1000))

    def test_two_backends_share_a_gpu_with_room_for_both(self) -> None:
        host = HostResources(gpus=(Gpu(0, "GPU-a", 50000),), memory_mb=1000)
        placed = assign_gpus(
            [
                ("a", Resources(gpu_memory_mb=24000)),
                ("b", Resources(gpu_memory_mb=24000)),
            ],
            host,
        )
        assert placed == {"a": host.gpus[0], "b": host.gpus[0]}

    def test_two_backends_that_do_not_fit_one_gpu_are_refused(self) -> None:
        host = HostResources(gpus=(Gpu(0, "GPU-a", 40000),), memory_mb=1000)
        with pytest.raises(InsufficientResourcesError, match="b: 24000"):
            assign_gpus(
                [
                    ("a", Resources(gpu_memory_mb=24000)),
                    ("b", Resources(gpu_memory_mb=24000)),
                ],
                host,
            )

    def test_a_backend_set_to_a_gpu_is_checked_on_it(self) -> None:
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 50000), Gpu(1, "GPU-b", 1000)), memory_mb=1000
        )
        with pytest.raises(InsufficientResourcesError, match="set to .1."):
            assign_gpus([("a", Resources(gpu_memory_mb=24000, gpu=1))], host)
        with pytest.raises(InsufficientResourcesError, match="GPU 2, which is not"):
            assign_gpus([("a", Resources(gpu_memory_mb=1, gpu=2))], host)
        placed = assign_gpus([("a", Resources(gpu_memory_mb=24000, gpu=0))], host)
        assert placed == {"a": host.gpus[0]}

    def test_a_backend_set_to_a_gpu_is_placed_before_the_others(self) -> None:
        # The larger unpinned backend would take GPU 0's room first (#1121).
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 10000), Gpu(1, "GPU-b", 9000)), memory_mb=1000
        )
        placed = assign_gpus(
            [
                ("policy", Resources(gpu_memory_mb=8000)),
                ("perception", Resources(gpu_memory_mb=5000, gpu=0)),
            ],
            host,
        )
        assert placed == {"policy": host.gpus[1], "perception": host.gpus[0]}

    def test_a_backend_set_to_a_gpu_too_small_is_still_refused(self) -> None:
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 4000), Gpu(1, "GPU-b", 9000)), memory_mb=1000
        )
        with pytest.raises(
            InsufficientResourcesError,
            match="perception: 5000 MiB of GPU memory needed, 4000 MiB free "
            r"on the GPU it is set to \(0\)",
        ):
            assign_gpus(
                [
                    ("policy", Resources(gpu_memory_mb=8000)),
                    ("perception", Resources(gpu_memory_mb=5000, gpu=0)),
                ],
                host,
            )

    def test_the_backend_that_fits_nowhere_is_the_one_named(self) -> None:
        # The pinned backend fits its GPU; the unpinned one fits no GPU.
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 10000), Gpu(1, "GPU-b", 3000)), memory_mb=1000
        )
        with pytest.raises(InsufficientResourcesError) as raised:
            assign_gpus(
                [
                    ("policy", Resources(gpu_memory_mb=8000)),
                    ("perception", Resources(gpu_memory_mb=5000, gpu=0)),
                ],
                host,
            )
        message = str(raised.value)
        assert (
            "policy: 8000 MiB of GPU memory needed, 5000 MiB free on the "
            "roomiest GPU (0)" in message
        )
        assert "perception: 5000 MiB of GPU memory needed" not in message

    def test_a_placement_the_greedy_one_misses_is_found(self) -> None:
        # Pinned first, the roomiest GPU each time leaves "small" out:
        # perception and policy on GPU 0, "large" on GPU 1, no room for
        # "small". Placing policy beside perception instead fits them all.
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 11000), Gpu(1, "GPU-b", 11000)), memory_mb=1000
        )
        placed = assign_gpus(
            [
                ("policy", Resources(gpu_memory_mb=9000)),
                ("large", Resources(gpu_memory_mb=6000)),
                ("small", Resources(gpu_memory_mb=5000)),
                ("perception", Resources(gpu_memory_mb=1000, gpu=0)),
            ],
            host,
        )
        assert placed == {
            "perception": host.gpus[0],
            "policy": host.gpus[0],
            "large": host.gpus[1],
            "small": host.gpus[1],
        }

    def test_the_greedy_placement_is_kept_when_it_fits(self) -> None:
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 8000), Gpu(1, "GPU-b", 8000)), memory_mb=1000
        )
        placed = assign_gpus(
            [
                ("a", Resources(gpu_memory_mb=3000)),
                ("b", Resources(gpu_memory_mb=2000)),
                ("c", Resources(gpu_memory_mb=1000)),
            ],
            host,
        )
        assert placed == {"a": host.gpus[0], "b": host.gpus[1], "c": host.gpus[1]}

    def test_a_backend_on_several_gpus_is_checked_on_each(self) -> None:
        """The GPUs docker gives the container are the ones checked (#2233):
        room on another GPU does not stand in for GPU 0."""
        host = HostResources(
            gpus=(Gpu(0, "GPU-a", 1000), Gpu(1, "GPU-b", 50000)), memory_mb=1000
        )
        for need in (
            Resources(gpu_memory_mb=24000, gpus=(0, 1)),
            Resources(gpu_memory_mb=24000, every_gpu=True),
        ):
            with pytest.raises(
                InsufficientResourcesError,
                match=r"a: 24000 MiB of GPU memory needed, 1000 MiB free on the "
                r"GPU it is set to \(0\)",
            ):
                assign_gpus([("a", need)], host)
        with pytest.raises(InsufficientResourcesError, match="GPU 2, which is not"):
            assign_gpus([("a", Resources(gpu_memory_mb=1, gpus=(1, 2)))], host)
        roomy = HostResources(
            gpus=(Gpu(0, "GPU-a", 30000), Gpu(1, "GPU-b", 30000)), memory_mb=1000
        )
        placed = assign_gpus(
            [("a", Resources(gpu_memory_mb=20000, every_gpu=True))], roomy
        )
        assert placed == {"a": roomy.gpus[0]}
        # Its memory is taken on each GPU: none is left for another.
        with pytest.raises(InsufficientResourcesError, match="b: 20000 MiB"):
            assign_gpus(
                [
                    ("a", Resources(gpu_memory_mb=20000, gpus=(0, 1))),
                    ("b", Resources(gpu_memory_mb=20000)),
                ],
                roomy,
            )
        with pytest.raises(InsufficientResourcesError, match="none is visible"):
            assign_gpus(
                [("a", Resources(gpu_memory_mb=1, every_gpu=True))],
                HostResources((), 1000),
            )

    def test_a_gpu_named_twice_is_booked_once(self) -> None:
        """``device=0,0`` is GPU 0 once (#2263): its memory was booked twice,
        refusing with a negative free memory."""
        host = HostResources(gpus=(Gpu(0, "GPU-a", 10000),), memory_mb=10**6)
        placed = assign_gpus(
            [
                ("a", Resources(gpu_memory_mb=6000, gpus=(0, 0))),
                ("b", Resources(gpu_memory_mb=3000)),
            ],
            host,
        )
        assert placed == {"a": host.gpus[0], "b": host.gpus[0]}
        settings = docker_module.read_docker_settings(
            "soma",
            {"gpus": '"device=0,0"', "gpu_memory_mb": 6000},
            image="img:1",
            container_port=1,
        )
        need = docker_module.DockerBackend(settings).resources()
        assert need == Resources(gpu_memory_mb=6000, gpu=0)
        with pytest.raises(
            InsufficientResourcesError,
            match=r"b: 5000 MiB of GPU memory needed, 4000 MiB free",
        ):
            assign_gpus([("a", need), ("b", Resources(gpu_memory_mb=5000))], host)

    def test_the_visible_gpus_are_named_as_docker_counts_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#2584: by nvidia-smi's index, which docker --gpus counts by, read
        from CUDA_VISIBLE_DEVICES's indices or UUIDs as the check reads it."""
        gpus = (Gpu(0, "GPU-aaaa", 1), Gpu(1, "GPU-bbbb", 2), Gpu(2, "GPU-cccc", 3))
        monkeypatch.setattr(host_module, "_gpus", lambda: gpus)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert host_module.visible_gpu_devices() is None
        # By UUID: the docker daemon, outside a SLURM job's cgroup, would
        # read a renumbered index as another GPU of the host.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        assert host_module.visible_gpu_devices() == ["GPU-cccc"]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-cc,0,2")
        assert host_module.visible_gpu_devices() == ["GPU-cccc", "GPU-aaaa"]
        # A MIG instance nvidia-smi --query-gpu does not list, as given;
        # what names no GPU, left out.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-1234, 7")
        assert host_module.visible_gpu_devices() == ["MIG-1234"]
        for none in ("", "-1", "NoDevFiles"):
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", none)
            assert host_module.visible_gpu_devices() == []
        # Without nvidia-smi, as given: docker reads an index or a UUID.
        monkeypatch.setattr(host_module, "_gpus", lambda: ())
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1, GPU-bbbb,1,MIG-x,-1")
        assert host_module.visible_gpu_devices() == ["1", "GPU-bbbb", "MIG-x"]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "NoDevFiles")
        assert host_module.visible_gpu_devices() == []

    def test_only_the_visible_gpus_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        gpus = (Gpu(0, "GPU-aaaa", 1), Gpu(1, "GPU-bbbb", 2))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        assert host_module._visible(gpus) == (gpus[1],)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aa")
        assert host_module._visible(gpus) == (gpus[0],)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
        assert host_module._visible(gpus) == gpus


class _Docker:
    """``subprocess.run`` of docker, recorded."""

    def __init__(self, listing: str = "", image_present: bool = True) -> None:
        self.calls: list[list[str]] = []
        self.listing = listing
        self.image_present = image_present

    def __call__(self, argv: list[str], **_: Any) -> Any:
        self.calls.append(list(argv))
        out, code = "", 0
        if argv[1] == "info":
            out = '{"nvidia":{},"runc":{}}'
        elif argv[1] == "ps":
            out = self.listing
        elif argv[1:3] == ["image", "inspect"]:
            code = 0 if self.image_present else 1
        elif argv[1] == "run":
            out = "c0ffee\n"
        elif argv[1] == "inspect":
            out = "true\n"
        return subprocess.CompletedProcess(argv, code, out, "")


class _Answering(ArdyBackend):
    def ready(self, timeout_s: float) -> bool:
        return True


class TestDockerBackend:
    def test_the_container_runs_on_its_gpu_with_its_port_cache_and_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        monkeypatch.setenv("HF_TOKEN", "secret")
        backend = _Answering.from_settings({"hf_home": "~/hf", "model": "core"})
        backend.start(None, gpu=1)
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert run[run.index("--gpus") + 1] == "device=1"
        published = run[run.index("--publish") + 1]
        assert published == f"127.0.0.1:{backend.address().split(':')[1]}:50061"
        assert f"{os.path.expanduser('~/hf')}:/hf" in run
        assert "ARDY_MODEL=core" in run
        # Passed on by name: the token never shows in the command line.
        assert "HF_TOKEN" in run and "secret" not in " ".join(run)
        assert run[-1] == DEFAULT_IMAGE
        assert "--rm" not in run
        backend.close()
        assert ["docker", "stop", "--time", "10", "c0ffee"] in recorded.calls
        assert ["docker", "rm", "--force", "c0ffee"] in recorded.calls

    @pytest.mark.parametrize(
        "gpus, expected",
        [
            ("none", Resources(memory_mb=16000)),
            ("device=1", Resources(gpu_memory_mb=24000, memory_mb=16000, gpu=1)),
            ("auto", Resources(gpu_memory_mb=24000, memory_mb=16000)),
            # What docker run --gpus gives the container (#2233).
            ("all", Resources(gpu_memory_mb=24000, memory_mb=16000, every_gpu=True)),
            (
                "count=all",
                Resources(gpu_memory_mb=24000, memory_mb=16000, every_gpu=True),
            ),
            ("1", Resources(gpu_memory_mb=24000, memory_mb=16000, gpu=0)),
            ("2", Resources(gpu_memory_mb=24000, memory_mb=16000, gpus=(0, 1))),
            (
                "count=3",
                Resources(gpu_memory_mb=24000, memory_mb=16000, gpus=(0, 1, 2)),
            ),
            (
                '"device=0,2"',
                Resources(gpu_memory_mb=24000, memory_mb=16000, gpus=(0, 2)),
            ),
            (
                '"device=1,3"',
                Resources(gpu_memory_mb=24000, memory_mb=16000, gpus=(1, 3)),
            ),
            # An index named twice is one GPU (#2263).
            (
                '"device=0,0"',
                Resources(gpu_memory_mb=24000, memory_mb=16000, gpu=0),
            ),
            (
                '"device=1,2,1"',
                Resources(gpu_memory_mb=24000, memory_mb=16000, gpus=(1, 2)),
            ),
            # Read around surrounding spaces (#2263).
            (" none", Resources(memory_mb=16000)),
            (" device=1 ", Resources(gpu_memory_mb=24000, memory_mb=16000, gpu=1)),
        ],
    )
    def test_what_a_container_takes_follows_its_gpus(
        self, gpus: str, expected: Resources
    ) -> None:
        assert ArdyBackend.from_settings({"gpus": gpus}).resources() == expected

    @pytest.mark.parametrize("gpus", [0, -1, "0", "-2", "count=0", '"0"'])
    def test_a_gpu_count_below_one_is_refused(self, gpus: object) -> None:
        with pytest.raises(
            ValueError, match=r"^backends\.ardy\.gpus must be a count of 1 or more"
        ):
            ArdyBackend.from_settings({"gpus": gpus})
        with pytest.raises(ValueError, match=r"backends\.ardy\.gpus must be a count"):
            ArdyBackend.from_settings({"gpus": gpus, "gpu_memory_mb": 0})

    @pytest.mark.parametrize(
        "gpus",
        [
            1025,
            "1025",
            "count=10000000000",
            '"0010000000000"',
            pytest.param(10**5000, id="huge-int"),
            pytest.param("9" * 5000, id="huge-text"),
        ],
    )
    def test_a_gpu_count_past_any_host_is_refused_at_once(self, gpus: object) -> None:
        """A count is listed GPU by GPU: 10**10 of them ran out of memory, and
        one of thousands of digits failed str() and int() (#3262)."""
        with pytest.raises(
            ValueError, match=r"^backends\.ardy\.gpus must be a count of at most 1024"
        ):
            ArdyBackend.from_settings({"gpus": gpus})

    def test_a_gpu_count_up_to_the_most_is_taken(self) -> None:
        resources = ArdyBackend.from_settings({"gpus": 1024}).resources()
        assert resources.gpus == tuple(range(1024))
        assert ArdyBackend.from_settings({"gpus": "0002"}).resources().gpus == (0, 1)

    @pytest.mark.parametrize(
        "gpus",
        [
            pytest.param(-(10**5000), id="huge-int"),
            pytest.param("-" + "9" * 5000, id="huge-text"),
            "000",
        ],
    )
    def test_a_long_count_below_one_is_refused(self, gpus: object) -> None:
        with pytest.raises(
            ValueError, match=r"^backends\.ardy\.gpus must be a count of 1 or more"
        ):
            ArdyBackend.from_settings({"gpus": gpus})

    @pytest.mark.parametrize("gpus", ["device=0,1", " device=1,2,1 ", "device=0,"])
    def test_a_device_list_outside_quotes_is_refused(self, gpus: str) -> None:
        """Docker reads ``device=0,1`` as ``device=0`` and a count ``1``, and
        refuses them together at ``docker run`` (#2539): it is refused with
        the settings, GPU memory or not, and the quoted form is named."""
        for settings in ({"gpus": gpus}, {"gpus": gpus, "gpu_memory_mb": 0}):
            with pytest.raises(ValueError) as raised:
                ArdyBackend.from_settings(settings)
            message = str(raised.value)
            assert message.startswith(
                f"backends.ardy.gpus {gpus.strip()!r} lists its devices outside quotes"
            )
            assert f"""gpus: '"{gpus.strip()}"'""" in message
        assert docker_module._gpu_request(f'"{gpus.strip()}"')[0] != (
            docker_module._UNQUOTED_LIST
        )

    @pytest.mark.parametrize("gpus", ["device=GPU-1234", "driver=nvidia,count=2"])
    def test_gpus_that_cannot_be_checked_are_refused_with_gpu_memory(
        self, gpus: str
    ) -> None:
        with pytest.raises(ValueError) as raised:
            ArdyBackend.from_settings({"gpus": gpus})
        message = str(raised.value)
        assert message.startswith(f"backends.ardy.gpus {gpus!r} does not say")
        assert "backends.ardy.gpu_memory_mb" in message
        # Without GPU memory nothing is checked, and docker gets it as given.
        backend = ArdyBackend.from_settings({"gpus": gpus, "gpu_memory_mb": 0})
        assert backend.resources().gpu_memory_mb == 0
        assert docker_module._gpu_args(gpus, None) == ["--gpus", gpus]

    @pytest.mark.parametrize(
        ("gpus", "placed", "visible", "args"),
        [
            # CUDA_VISIBLE_DEVICES unset: every GPU, as before.
            ("all", 2, None, ["--gpus", "all"]),
            ("auto", None, None, ["--gpus", "all"]),
            # Set: every GPU is the visible ones alone (#2584).
            ("all", 2, ["2"], ["--gpus", "device=2"]),
            (" all ", 1, ["1", "3"], ["--gpus", '"device=1,3"']),
            ("count=all", 1, ["1", "3"], ["--gpus", '"device=1,3"']),
            ('"count=all"', 1, ["1"], ["--gpus", "device=1"]),
            ("auto", None, ["2"], ["--gpus", "device=2"]),
            ("auto", None, ["0", "GPU-b"], ["--gpus", '"device=0,GPU-b"']),
            ("all", None, [], []),
            # What names its GPUs keeps them; none is none.
            ("auto", 3, ["2", "3"], ["--gpus", "device=3"]),
            ("device=1", 1, ["1"], ["--gpus", "device=1"]),
            ("2", 0, ["0", "1"], ["--gpus", "2"]),
            ("none", None, ["1"], []),
        ],
    )
    def test_every_gpu_is_every_visible_gpu(
        self,
        gpus: str,
        placed: Optional[int],
        visible: Optional[list[str]],
        args: list[str],
    ) -> None:
        assert docker_module._gpu_args(gpus, placed, visible) == args

    @pytest.mark.parametrize(("gpus", "gpu"), [("all", 2), ("auto", None)])
    def test_a_container_on_every_gpu_stays_within_cuda_visible_devices(
        self, monkeypatch: pytest.MonkeyPatch, gpus: str, gpu: Optional[int]
    ) -> None:
        """#2584: with CUDA_VISIBLE_DEVICES=2, ``all`` was checked and booked
        on GPU 2 alone, and handed docker ``--gpus all``: the container got
        GPUs outside the SLURM job's allocation."""
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        monkeypatch.setattr(
            host_module, "_gpus", lambda: (Gpu(0, "GPU-a", 1), Gpu(2, "GPU-c", 1))
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        _Answering.from_settings({"gpus": gpus, "gpu_memory_mb": 0}).start(
            None, gpu=gpu
        )
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert run[run.index("--gpus") + 1] == "device=GPU-c"
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
        recorded.calls.clear()
        _Answering.from_settings({"gpus": gpus, "gpu_memory_mb": 0}).start(
            None, gpu=gpu
        )
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert run[run.index("--gpus") + 1] == "all"

    @pytest.mark.parametrize(
        ("settings", "visible", "args"),
        [
            # ARDY's defaults: auto, placed on the job's GPU 0 -- host GPU 3.
            ({}, "0", "device=GPU-host3"),
            ({"gpus": "device=0"}, "0", "device=GPU-host3"),
            ({"gpus": 1}, "0", "device=GPU-host3"),
            ({"gpus": "count=1"}, "0", "device=GPU-host3"),
            ({"gpus": '"device=0,1"'}, "0,1", '"device=GPU-host3,GPU-host5"'),
            ({"gpus": 2}, "0,1", '"device=GPU-host3,GPU-host5"'),
            ({"gpus": '"device=1"'}, "GPU-host5", "device=GPU-host5"),
        ],
    )
    def test_a_placed_gpu_reaches_docker_by_uuid_under_cuda_visible_devices(
        self,
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, Any],
        visible: str,
        args: str,
    ) -> None:
        """#2669: in a SLURM job whose cgroup renumbers host GPUs 3 and 5 as
        0 and 1, the GPU checked and placed on (the job's 0) was handed docker
        as ``device=0`` -- which the daemon, outside the job, reads as host
        GPU 0, another job's."""
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        monkeypatch.setattr(
            host_module,
            "_gpus",
            lambda: (Gpu(0, "GPU-host3", 40000), Gpu(1, "GPU-host5", 40000)),
        )
        monkeypatch.setattr(host_module, "_available_memory_mb", lambda: 10**6)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        pool = BackendPool({"ardy": settings})
        try:
            pool._prepare((_Answering,), None)
        finally:
            pool.close()
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert run[run.index("--gpus") + 1] == args
        assert run.count("--gpus") == 1

    @pytest.mark.parametrize(
        ("settings", "args"),
        [
            ({}, "device=1"),
            ({"gpus": "device=1"}, "device=1"),
            ({"gpus": 2, "gpu_memory_mb": 500}, "2"),
            ({"gpus": '"device=0,1"', "gpu_memory_mb": 500}, '"device=0,1"'),
        ],
    )
    def test_without_cuda_visible_devices_a_gpu_keeps_its_host_index(
        self, monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], args: str
    ) -> None:
        """Unset, nvidia-smi's index is the host's: docker gets it as before."""
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        monkeypatch.setattr(
            host_module,
            "_gpus",
            lambda: (Gpu(0, "GPU-a", 1000), Gpu(1, "GPU-b", 40000)),
        )
        monkeypatch.setattr(host_module, "_available_memory_mb", lambda: 10**6)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        pool = BackendPool({"ardy": settings})
        try:
            pool._prepare((_Answering,), None)
        finally:
            pool.close()
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert run[run.index("--gpus") + 1] == args

    @pytest.mark.parametrize(
        ("gpus", "placed", "uuids", "args"),
        [
            ("auto", 0, {0: "GPU-x"}, ["--gpus", "device=GPU-x"]),
            ("device=1", 1, {0: "GPU-x", 1: "GPU-y"}, ["--gpus", "device=GPU-y"]),
            ("2", 0, {0: "GPU-x", 1: "GPU-y"}, ["--gpus", '"device=GPU-x,GPU-y"']),
            # An index nvidia-smi does not list (or no nvidia-smi): as given.
            ("auto", 0, {}, ["--gpus", "device=0"]),
            ('"device=0,1"', 0, {0: "GPU-x"}, ["--gpus", '"device=0,1"']),
            # What names no index is untouched; none is none.
            ("device=GPU-z", None, {0: "GPU-x"}, ["--gpus", "device=GPU-z"]),
            ("none", None, {0: "GPU-x"}, []),
        ],
    )
    def test_an_index_is_named_by_uuid_when_one_is_known(
        self,
        gpus: str,
        placed: Optional[int],
        uuids: dict[int, str],
        args: list[str],
    ) -> None:
        assert docker_module._gpu_args(gpus, placed, None, uuids) == args

    def test_a_gpu_uuid_map_is_read_only_under_cuda_visible_devices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            host_module, "_gpus", lambda: (Gpu(0, "GPU-a", 1), Gpu(2, "GPU-c", 1))
        )
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert host_module.gpu_uuids() is None
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        assert host_module.gpu_uuids() == {0: "GPU-a", 2: "GPU-c"}

    @pytest.mark.parametrize("hf_home", ["hf_cache", "./hf_cache", "sub/../hf_cache"])
    def test_a_relative_mount_is_mounted_from_the_working_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hf_home: str
    ) -> None:
        """#2669: ``hf_home: hf_cache`` was handed docker as ``hf_cache:/hf``,
        a named volume, and ``./hf_cache`` as a relative path docker refuses."""
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        monkeypatch.chdir(tmp_path)
        _Answering.from_settings({"hf_home": hf_home, "gpus": "none"}).start()
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        mount = run[run.index("--volume") + 1]
        assert mount == f"{os.path.realpath(tmp_path / 'hf_cache')}:/hf"
        # --volume makes a missing directory itself (on the daemon's host).
        assert not (tmp_path / "hf_cache").exists()

    def test_a_mount_whose_path_holds_a_colon_is_a_bind_mount(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """#3260: ``hf_home: /data/run:2024/hf`` was cut at its first colon,
        ``--volume /data/run:2024/hf:/hf``, which docker refuses."""
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        hf_home = tmp_path / "run:2024" / "hf"
        _Answering.from_settings({"hf_home": str(hf_home), "gpus": "none"}).start()
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert "--volume" not in run
        mount = run[run.index("--mount") + 1]
        assert mount == f"type=bind,source={os.path.realpath(hf_home)},target=/hf"
        # --mount, unlike --volume, does not make a missing host directory.
        assert hf_home.is_dir()

    def test_a_colon_mount_that_cannot_be_made_names_the_backend(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        (tmp_path / "run:2024").write_text("")  # A file where a directory goes.
        hf_home = tmp_path / "run:2024" / "hf"
        backend = _Answering.from_settings({"hf_home": str(hf_home), "gpus": "none"})
        with pytest.raises(
            docker_module.BackendError, match=r"cannot make .* to mount in the"
        ):
            backend.start()
        assert not [c for c in recorded.calls if c[1] == "run"]

    def test_a_missing_image_is_pulled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded = _Docker(image_present=False)
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        _Answering.from_settings({}).start()
        assert ["docker", "pull", DEFAULT_IMAGE] in recorded.calls

    def test_only_a_stopped_runs_leftover_is_removed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        host = docker_module.socket.gethostname()
        recorded = _Docker(
            listing=(
                f"dead {host}:999999999\n"
                f"alive {host}:{os.getpid()}\n"
                f"elsewhere other-host:999999999\n"
            )
        )
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        _Answering.from_settings({}).start()
        removed = [c[-1] for c in recorded.calls if c[1] == "rm"]
        assert removed == ["dead"]


class TestDockerBackendLeavesNoContainer:
    """A container docker created is removed whatever went wrong (#1960)."""

    @staticmethod
    def _failing(recorded: _Docker, command: str, failure: Any) -> Any:
        def run(argv: list[str], **kwargs: Any) -> Any:
            if argv[1] == command:
                recorded.calls.append(list(argv))
                if isinstance(failure, BaseException):
                    raise failure
                return subprocess.CompletedProcess(argv, 125, "", failure)
            return recorded(argv, **kwargs)

        return run

    @pytest.mark.parametrize(
        "failure",
        [
            "docker: Error response from daemon: Bind for 127.0.0.1:5 failed: "
            "port is already allocated.",
            subprocess.TimeoutExpired(["docker", "run"], 120.0),
            KeyboardInterrupt(),
        ],
        ids=["port-allocated", "timeout", "ctrl-c"],
    )
    def test_a_run_that_fails_removes_the_container_by_name(
        self, monkeypatch: pytest.MonkeyPatch, failure: Any
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(
            docker_module.subprocess,
            "run",
            self._failing(recorded, "run", failure),
        )
        backend = _Answering.from_settings({})
        expected: type[BaseException] = (
            KeyboardInterrupt
            if isinstance(failure, KeyboardInterrupt)
            else docker_module.BackendError
        )
        with pytest.raises(expected):
            backend.start()
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        name = run[run.index("--name") + 1]
        assert ["docker", "rm", "--force", name] in recorded.calls
        assert backend._container is None
        backend.close()

    def test_a_failed_removal_does_not_hide_why_the_run_failed(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        recorded = _Docker()
        failing = self._failing(recorded, "run", "port is already allocated")

        def run(argv: list[str], **kwargs: Any) -> Any:
            if argv[1] == "rm":
                raise subprocess.TimeoutExpired(argv, 60.0)
            return failing(argv, **kwargs)

        monkeypatch.setattr(docker_module.subprocess, "run", run)
        with pytest.raises(docker_module.BackendError, match="already allocated"):
            _Answering.from_settings({}).start()
        assert "Could not remove backend container acs-ardy-" in caplog.text

    def test_a_stop_that_times_out_still_removes_the_container(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(
            docker_module.subprocess,
            "run",
            self._failing(
                recorded, "stop", subprocess.TimeoutExpired(["docker", "stop"], 60)
            ),
        )
        backend = _Answering.from_settings({})
        backend.start()
        backend.close()
        assert ["docker", "stop", "--time", "10", "c0ffee"] in recorded.calls
        assert ["docker", "rm", "--force", "c0ffee"] in recorded.calls

    @pytest.mark.parametrize("pull", ["never", "missing", "always"])
    def test_docker_run_never_pulls_itself(
        self, monkeypatch: pytest.MonkeyPatch, pull: str
    ) -> None:
        recorded = _Docker(image_present=False)
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        _Answering.from_settings({"pull": pull}).start()
        (run,) = [c for c in recorded.calls if c[1] == "run"]
        assert run[run.index("--pull") + 1] == "never"
        assert run.index("--pull") < run.index(DEFAULT_IMAGE)
        pulled = ["docker", "pull", DEFAULT_IMAGE] in recorded.calls
        assert pulled == (pull != "never")


class TestDockerSettingsAreChecked:
    """A backend's settings are refused, naming their key, before any image
    is pulled or container started (#1486)."""

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("pull", "sometimes", "must be one of missing, always, never"),
            ("pull", True, "must be one of"),
            ("docker_args", "--shm-size=8g", "must be a list"),
            ("docker_args", {"a": 1}, "must be a list"),
            ("docker_args", [["--shm-size", "8g"]], "must be a list of strings"),
            # Each reached docker as the word None or True before #3261.
            ("docker_args", ["--shm-size=8g", None], "must be a list of strings"),
            ("docker_args", [True], "must be a list of strings"),
            ("docker_args", [b"--shm-size=8g"], "must be a list of strings"),
            ("startup_timeout_s", -1, "must be finite and above 0"),
            ("startup_timeout_s", 0, "must be finite and above 0"),
            ("startup_timeout_s", float("nan"), "must be finite and above 0"),
            ("startup_timeout_s", float("inf"), "must be finite and above 0"),
            ("startup_timeout_s", "600", "must be a number of seconds"),
            ("startup_timeout_s", True, "must be a number of seconds"),
            pytest.param(  # too big for a float (#1652)
                "startup_timeout_s",
                10**400,
                "must be finite and above 0",
                id="startup_timeout_s-huge",
            ),
            ("timeout_s", float("nan"), "must be finite and above 0"),
            ("timeout_s", -5.0, "must be finite and above 0"),
            ("timeout_s", False, "must be a number of seconds"),
            ("gpu_memory_mb", -1, "must not be negative"),
            ("gpu_memory_mb", 1.5, "must be a whole number"),
            ("memory_mb", "16000", "must be a whole number"),
            ("memory_mb", float("inf"), "must be finite"),
            # Each handed to the container as its str() before #2158.
            ("model", False, "must be non-empty text, got False"),
            ("model", "", "must be non-empty text, got ''"),
            ("model", " ", "must be non-empty text, got ' '"),
            ("model", 3, "must be non-empty text, got 3"),
            ("hf_home", False, "must be non-empty text, got False"),
            ("hf_home", "", "must be non-empty text, got ''"),
            ("hf_home", ["~/hf"], "must be non-empty text, got \\['~/hf'\\]"),
            ("acceleration", False, "must be one of none, compile, trt, got False"),
            ("acceleration", "", "must be one of none, compile, trt, got ''"),
            ("acceleration", "fast", "must be one of none, compile, trt, got 'fast'"),
            ("acceleration", "TRT", "must be one of none, compile, trt"),
        ],
    )
    def test_a_bad_ardy_setting_is_refused_naming_its_key(
        self, key: str, value: object, message: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"^backends\.ardy\.{key} {message}"):
            ArdyBackend.from_settings({key: value})

    def test_a_nested_list_from_the_config_is_refused(self) -> None:
        # Hydra hands lists over as ListConfig, not list (#3261).
        settings = OmegaConf.create({"docker_args": [["--shm-size", "8g"]]})
        with pytest.raises(
            ValueError, match=r"^backends\.ardy\.docker_args must be a list of strings"
        ):
            docker_module.string_list("backends.ardy.docker_args", settings.docker_args)

    def test_the_shipped_and_documented_settings_are_taken(self) -> None:
        backend = ArdyBackend.from_settings(
            {
                "image": DEFAULT_IMAGE,
                "gpu_memory_mb": 24000.0,
                "memory_mb": 16000,
                "startup_timeout_s": 1800,
                "timeout_s": 120,
                "pull": "never",
                "docker_args": ["--shm-size=8g", 1],
            }
        )
        settings = backend._settings
        assert settings.pull == "never"
        assert settings.docker_args == ("--shm-size=8g", "1")
        assert settings.startup_timeout_s == 1800.0
        assert backend.timeout_s == 120.0
        assert backend.resources() == Resources(gpu_memory_mb=24000, memory_mb=16000)
        assert ArdyBackend.from_settings({"docker_args": None})._settings == (
            ArdyBackend.from_settings({})._settings
        )

    def test_an_absent_or_null_ardy_setting_is_the_default(self) -> None:
        """Null is the default for every key (#2158), as for image and gpus
        (#2143): not ``ARDY_MODEL='None'``, not a mount of ``None:/hf``, and
        not refused as "must be a number of seconds, got None"."""
        keys = (
            "image",
            "model",
            "acceleration",
            "gpus",
            "hf_home",
            "gpu_memory_mb",
            "memory_mb",
            "startup_timeout_s",
            "timeout_s",
            "pull",
            "docker_args",
        )
        default = ArdyBackend.from_settings({})
        null = ArdyBackend.from_settings(dict.fromkeys(keys))
        assert null._settings == default._settings
        assert null.timeout_s == default.timeout_s == 120.0
        settings = default._settings
        assert settings.env == {
            "ARDY_MODEL": "soma",
            "ARDY_ACCELERATION": "none",
            "HF_HOME": "/hf",
        }
        assert settings.mounts == ("~/.cache/huggingface:/hf",)
        assert settings.pull == "missing"
        assert settings.startup_timeout_s == 1800.0
        assert settings.resources == Resources(gpu_memory_mb=24000, memory_mb=16000)

    @pytest.mark.parametrize("acceleration", ["none", "compile", "trt"])
    def test_the_ardy_text_settings_are_passed_on(self, acceleration: str) -> None:
        settings = ArdyBackend.from_settings(
            {"model": "other", "acceleration": acceleration, "hf_home": "/data/hf"}
        )._settings
        assert settings.env["ARDY_MODEL"] == "other"
        assert settings.env["ARDY_ACCELERATION"] == acceleration
        assert settings.mounts == ("/data/hf:/hf",)

    def test_the_shared_reader_takes_null_as_the_default(self) -> None:
        read = docker_module.read_docker_settings(
            "soma",
            dict.fromkeys(("pull", "startup_timeout_s", "gpu_memory_mb", "memory_mb")),
            image="img:1",
            container_port=1,
            startup_timeout_s=30.0,
            gpu_memory_mb=10,
            memory_mb=20,
        )
        assert read.pull == "missing"
        assert read.startup_timeout_s == 30.0
        assert read.resources == Resources(gpu_memory_mb=10, memory_mb=20)

    def test_the_shared_reader_names_any_backend(self) -> None:
        with pytest.raises(ValueError, match=r"^backends\.soma\.pull must"):
            docker_module.read_docker_settings(
                "soma", {"pull": "always!"}, image="img:1", container_port=1
            )
        settings = docker_module.read_docker_settings(
            "soma", {"pull": "always"}, image="img:1", container_port=1
        )
        assert settings.pull == "always" and settings.image == "img:1"

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            # Each handed to docker as its str() before #2143.
            ("image", False, "must be an image name, got False"),
            ("image", 12, "must be an image name, got 12"),
            ("image", "", "must be an image name, got ''"),
            ("image", " ", "must be an image name, got ' '"),
            ("image", ["img:1"], "must be an image name, got \\['img:1'\\]"),
            ("gpus", False, "must be auto, all, none or what docker run --gpus"),
            ("gpus", True, "must be auto, all, none or what docker run --gpus"),
            ("gpus", 1.5, "must be auto, all, none or what docker run --gpus"),
            ("gpus", "", "must be auto, all, none or what docker run --gpus"),
            ("gpus", ["all"], "must be auto, all, none or what docker run --gpus"),
        ],
    )
    def test_an_image_or_gpus_of_the_wrong_kind_is_refused(
        self, key: str, value: object, message: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"^backends\.soma\.{key} {message}"):
            docker_module.read_docker_settings(
                "soma", {key: value}, image="img:1", container_port=1
            )

    def test_an_absent_or_null_image_or_gpus_is_the_default(self) -> None:
        for settings in ({}, {"image": None, "gpus": None}):
            read = docker_module.read_docker_settings(
                "soma", settings, image="img:1", container_port=1
            )
            assert (read.image, read.gpus) == ("img:1", "auto")
        read = docker_module.read_docker_settings(
            "soma",
            {"image": "other:2", "gpus": "device=1"},
            image="img:1",
            container_port=1,
        )
        assert (read.image, read.gpus) == ("other:2", "device=1")
        # A count, as docker run --gpus takes one (gpus=2 on the command line).
        read = docker_module.read_docker_settings(
            "soma", {"gpus": 2}, image="img:1", container_port=1
        )
        assert read.gpus == "2"

    @pytest.mark.parametrize(
        ("gpus", "stored", "args"),
        [
            (" none", "none", []),
            ("none\n", "none", []),
            ("auto ", "auto", ["--gpus", "device=3"]),
            (" all ", "all", ["--gpus", "all"]),
            (" device=1", "device=1", ["--gpus", "device=1"]),
        ],
    )
    def test_gpus_are_stored_stripped_for_the_check_and_docker_alike(
        self, gpus: str, stored: str, args: list[str]
    ) -> None:
        """The GPU check read ``gpus`` stripped and docker raw (#2263): ``' none'``
        took no GPU yet gave docker ``--gpus ' none'``."""
        read = docker_module.read_docker_settings(
            "soma", {"gpus": gpus}, image="img:1", container_port=1
        )
        assert read.gpus == stored
        assert docker_module._gpu_args(read.gpus, 3) == args
        # Settings built directly are read the same way.
        assert docker_module._gpu_args(gpus, 3) == args

    def test_nothing_is_pulled_or_started_for_a_bad_gpus(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker(image_present=False)
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)

        @need_prepare(_Answering)
        class Scenario:
            pass

        pool = BackendPool({"ardy": {"gpus": False}}, check_resources=False)
        with pytest.raises(ValueError, match=r"backends\.ardy\.gpus"):
            pool.prepare_scenarios([Scenario()])
        assert recorded.calls == []

    def test_nothing_is_pulled_or_started_for_a_bad_setting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker(image_present=False)
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)

        @need_prepare(_Answering)
        class Scenario:
            pass

        pool = BackendPool({"ardy": {"startup_timeout_s": -1}}, check_resources=False)
        with pytest.raises(ValueError, match=r"backends\.ardy\.startup_timeout_s"):
            pool.prepare_scenarios([Scenario()])
        assert recorded.calls == []
        assert pool.backend("ardy") is None


class TestBackendSettingsInTheBatchCheck:
    """``check_batch_configs`` refuses a bad ``backends.ardy`` setting before
    anything starts (#1486)."""

    @pytest.mark.parametrize(
        ("override", "key"),
        [
            ("backends.ardy.pull=sometimes", "pull"),
            ("backends.ardy.startup_timeout_s=-1", "startup_timeout_s"),
            ("backends.ardy.timeout_s=nan", "timeout_s"),
            ("backends.ardy.docker_args='--shm-size=8g'", "docker_args"),
            ("backends.ardy.memory_mb=1.5", "memory_mb"),
            # Refused only inside the container, after the pull, before #2158.
            ("backends.ardy.model=false", "model"),
            ("backends.ardy.model=''", "model"),
            ("backends.ardy.hf_home=false", "hf_home"),
            ("backends.ardy.acceleration=fast", "acceleration"),
            ("backends.ardy.acceleration=false", "acceleration"),
        ],
    )
    def test_a_bad_setting_is_refused(self, override: str, key: str) -> None:
        from autoware_carla_scenario.examples import run

        cfg = run._compose_config("adversity/nade", ["map=town10hd_opt", override])
        with pytest.raises(run.RunConfigError, match=rf"backends\.ardy\.{key} must"):
            run.check_batch_configs([cfg])

    def test_a_backend_block_that_is_no_mapping_is_refused(self) -> None:
        from autoware_carla_scenario.examples import run

        cfg = run._compose_config(
            "adversity/nade", ["map=town10hd_opt", "backends.ardy=5"]
        )
        with pytest.raises(run.RunConfigError, match=r"backends\.ardy must be"):
            run.check_batch_configs([cfg])

    @pytest.mark.parametrize("value", ["false", "0", "''", "abc"])
    def test_another_backends_block_that_is_no_mapping_is_refused(
        self, value: str
    ) -> None:
        # Not only ARDY's: the preparer's BackendPool refuses any, but only
        # once the queue is built (#2182).
        from autoware_carla_scenario.examples import run

        cfg = run._compose_config(
            "adversity/nade", ["map=town10hd_opt", f"+backends.other={value}"]
        )
        with pytest.raises(run.RunConfigError, match=r"backends\.other must be"):
            run.check_batch_configs([cfg])

    def test_null_settings_pass(self) -> None:
        from autoware_carla_scenario.examples import run

        cfg = run._compose_config(
            "adversity/nade",
            [
                "map=town10hd_opt",
                "backends.ardy.model=null",
                "backends.ardy.hf_home=null",
                "backends.ardy.acceleration=null",
                "backends.ardy.timeout_s=null",
                "backends.ardy.pull=null",
            ],
        )
        run.check_batch_configs([cfg])

    def test_the_shipped_config_passes(self) -> None:
        from autoware_carla_scenario.examples import run

        cfg = run._compose_config(
            "adversity/nade",
            ["map=town10hd_opt", "backends.ardy.docker_args=['--shm-size=8g']"],
        )
        run.check_batch_configs([cfg])


#: A docker whose ``logs`` (and every other command) print bytes that are not
#: UTF-8, as a backend's own output may (#1346).
_UNDECODABLE_DOCKER = """\
import sys
sys.stdout.buffer.write(b"out \\xff\\n")
sys.stderr.buffer.write(b"err \\xfe\\n")
"""


class _Silent(docker_module.DockerBackend):
    backend_name = "silent"

    def ready(self, timeout_s: float) -> bool:
        return False


def _undecodable_docker(tmp_path: Path) -> str:
    script = tmp_path / "docker"
    script.write_text(f"#!{sys.executable}\n{_UNDECODABLE_DOCKER}")
    script.chmod(0o755)
    return str(script)


def _silent_backend(docker: str, startup_timeout_s: float) -> _Silent:
    backend = _Silent(
        docker_module.DockerSettings(
            image="img:1",
            container_port=1,
            startup_timeout_s=startup_timeout_s,
            docker=docker,
        )
    )
    backend._container = "c0ffee"
    return backend


@pytest.mark.parametrize(
    ("job", "task", "local", "expected"),
    [
        (None, None, None, "backend_silent.log"),
        ("4242", None, None, "backend_silent.log"),
        ("4242", "7", None, "backend_silent-4242_7.log"),
        ("4242", "7", "", "backend_silent-4242_7.log"),
        # #4502: a job of a batch run here in several, inside a SLURM task or not.
        (None, None, "0_1", "backend_silent-local-0_1.log"),
        ("4242", "7", "2_0", "backend_silent-local-2_0.log"),
    ],
)
def test_a_backend_log_is_named_after_its_slurm_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    job: Optional[str],
    task: Optional[str],
    local: Optional[str],
    expected: str,
) -> None:
    """#2247: every task of a SLURM batch starts its own container and
    follows its log into the batch's directory: an array task's is its own,
    named as its ``<array job id>_<task id>.out`` is.  #4502: so is a local
    job's, named as its ``local-<submission>_<job>.log`` is."""
    for name, value in (
        ("SLURM_ARRAY_JOB_ID", job),
        ("SLURM_ARRAY_TASK_ID", task),
        (docker_module.LOCAL_JOB_ENV, local),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert docker_module.backend_log_name("silent") == expected
    followed: list[list[str]] = []

    def popen(argv: list[str], **kwargs: Any) -> Any:
        followed.append(argv)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(docker_module.subprocess, "Popen", popen)
    backend = _silent_backend("docker", 0.0)
    backend._follow(tmp_path)
    try:
        assert followed == [["docker", "logs", "--follow", "c0ffee"]]
        assert [p.name for p in tmp_path.iterdir()] == [expected]
    finally:
        assert backend._log is not None
        backend._log.close()


class TestDockerBackendOutput:
    """The backend's output is any bytes: it is read, not refused (#1346)."""

    def test_a_log_that_is_not_utf8_is_read_with_replacements(
        self, tmp_path: Path
    ) -> None:
        backend = _silent_backend(_undecodable_docker(tmp_path), 600.0)
        tail = backend._tail()
        assert "out \ufffd" in tail
        assert "err \ufffd" in tail

    def test_a_backend_that_exits_reports_a_log_that_is_not_utf8(
        self, tmp_path: Path
    ) -> None:
        # ``inspect`` does not print "true": the container is not running.
        backend = _silent_backend(_undecodable_docker(tmp_path), 600.0)
        with pytest.raises(docker_module.BackendError, match="exited while starting"):
            backend._wait_ready()

    def test_a_timeout_reports_a_log_that_is_not_utf8_and_closes(
        self, tmp_path: Path
    ) -> None:
        backend = _silent_backend(_undecodable_docker(tmp_path), 0.0)
        with pytest.raises(docker_module.BackendError, match="did not answer") as err:
            backend._wait_ready()
        assert "out \ufffd" in str(err.value)
        assert backend._container is None

    def test_a_timeout_closes_even_when_the_log_cannot_be_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)
        backend = _silent_backend("docker", 0.0)

        def unreadable() -> str:
            raise OSError("no log")

        monkeypatch.setattr(backend, "_tail", unreadable)
        with pytest.raises(OSError, match="no log"):
            backend._wait_ready()
        assert ["docker", "stop", "--time", "10", "c0ffee"] in recorded.calls
        assert ["docker", "rm", "--force", "c0ffee"] in recorded.calls
        assert backend._container is None

    def test_docker_output_that_is_not_utf8_is_read_with_replacements(
        self, tmp_path: Path
    ) -> None:
        out = docker_module._docker([_undecodable_docker(tmp_path), "ps"], "list")
        assert out == "out \ufffd\n"


#: A docker that records each command line in ``RECORD`` and stops answering
#: (sleeps, for a bounded time) for the commands that start with one of
#: ``HANGS``, as a daemon on an overloaded host does (#1785).
_HANGING_DOCKER = """\
import sys, time
args = sys.argv[1:]
line = " ".join(args)
with open(RECORD, "a") as record:
    record.write(line + "\\n")
if any(line.startswith(hang) for hang in HANGS):
    time.sleep(30)
if args[0] == "info":
    print('{"runc":{}}')
elif args[0] == "ps":
    print(LISTING)
elif args[0] == "run":
    print("c0ffee")
elif args[0] == "inspect":
    print("true")
"""


def _hanging_docker(
    tmp_path: Path, hangs: tuple[str, ...], listing: str = ""
) -> tuple[str, Path]:
    """The fake docker's path, and the file it records its commands in."""
    record = tmp_path / "calls.txt"
    script = tmp_path / "docker"
    script.write_text(
        f"#!{sys.executable}\n"
        f"RECORD = {str(record)!r}\nHANGS = {hangs!r}\nLISTING = {listing!r}\n"
        f"{_HANGING_DOCKER}"
    )
    script.chmod(0o755)
    return str(script), record


def _calls(record: Path) -> list[str]:
    return record.read_text().splitlines() if record.exists() else []


class _Ready(_Silent):
    def ready(self, timeout_s: float) -> bool:
        return True


def _settings(docker: str, startup_timeout_s: float) -> docker_module.DockerSettings:
    return docker_module.DockerSettings(
        image="img:1",
        container_port=1,
        gpus="none",
        startup_timeout_s=startup_timeout_s,
        docker=docker,
    )


class TestDockerThatStopsAnswering:
    """``startup_timeout_s`` bounds startup even when docker hangs (#1785).

    The fake docker sleeps 30 s at most, so a test that failed to bound a
    call still ends; each call it makes is a child of ``subprocess.run``,
    which kills it on its timeout.
    """

    def test_a_hanging_inspect_ends_in_the_deadline_and_removes_the_container(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(docker_module, "_TAIL_TIMEOUT_S", 1.0)
        docker, record = _hanging_docker(tmp_path, ("inspect", "logs --tail"))
        backend = _Silent(_settings(docker, 2.0))
        began = time.monotonic()
        with pytest.raises(docker_module.BackendError, match="did not answer") as err:
            backend.start()
        assert time.monotonic() - began < 2.0 + 15.0
        assert "no log" in str(err.value)
        calls = _calls(record)
        assert any(c.startswith("inspect") for c in calls)
        assert "rm --force c0ffee" in calls
        assert backend._container is None

    def test_a_hanging_image_inspect_fails_the_start_in_bounded_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(docker_module, "_CALL_TIMEOUT_S", 1.0)
        docker, record = _hanging_docker(tmp_path, ("image inspect",))
        backend = _Ready(_settings(docker, 600.0))
        began = time.monotonic()
        with pytest.raises(docker_module.BackendError, match="timed out"):
            backend.start()
        assert time.monotonic() - began < 15.0
        # Nothing was started, and nothing pulled.
        assert not any(c.split()[0] in ("run", "pull") for c in _calls(record))

    def test_a_leftover_whose_rm_hangs_is_given_up_on_in_bounded_time(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # Every docker call gets this timeout, the answering ones too: each
        # starts a Python interpreter, which took over 1 s on a loaded CI
        # runner (#2863), so `image inspect` timed out before the rm hung.
        monkeypatch.setattr(docker_module, "_CALL_TIMEOUT_S", 4.0)
        host = docker_module.socket.gethostname()
        docker, record = _hanging_docker(
            tmp_path, ("rm --force dead",), listing=f"dead {host}:999999999"
        )
        backend = _Ready(_settings(docker, 600.0))
        began = time.monotonic()
        try:
            backend.start()
        finally:
            backend.close()
        assert time.monotonic() - began < 15.0
        assert "rm --force dead" in _calls(record)
        assert "remove container dead" in caplog.text

    def test_a_docker_that_cannot_be_run_for_a_leftover_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        host = docker_module.socket.gethostname()
        recorded = _Docker(listing=f"dead {host}:999999999\n")

        def run(argv: list[str], **kwargs: Any) -> Any:
            assert kwargs.get("timeout") is not None, argv
            if argv[1] == "rm":
                raise PermissionError("docker is not executable")
            return recorded(argv, **kwargs)

        monkeypatch.setattr(docker_module.subprocess, "run", run)
        backend = _Answering.from_settings({})
        backend.start()
        assert "docker is not executable" in caplog.text
        assert backend._container == "c0ffee"


class TestDockerThatCannotBeRun:
    """An OSError from docker (a removed binary, a fork that fails with
    EMFILE or ENOMEM) is a :class:`BackendError`, and the container started
    is removed (#1790)."""

    @staticmethod
    def _failing_run(recorded: _Docker, command: str) -> Any:
        def run(argv: list[str], **kwargs: Any) -> Any:
            if argv[1] == command:
                raise OSError(24, "Too many open files")
            return recorded(argv, **kwargs)

        return run

    def test_an_inspect_that_cannot_run_fails_the_start_and_closes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(
            docker_module.subprocess, "run", self._failing_run(recorded, "inspect")
        )
        closed: list[str] = []
        close = _Answering.close

        def counted(backend: _Answering) -> None:
            closed.append(backend.name)
            close(backend)

        monkeypatch.setattr(_Answering, "close", counted)

        @need_prepare(_Answering)
        class Scenario:
            pass

        pool = BackendPool({}, check_resources=False)
        with pytest.raises(docker_module.BackendError, match="Too many open files"):
            pool.prepare_scenarios([Scenario()])
        assert closed == ["ardy"]
        assert ["docker", "rm", "--force", "c0ffee"] in recorded.calls
        assert pool.backend("ardy") is None

    def test_a_log_that_cannot_be_read_is_a_note(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(
            docker_module.subprocess, "run", self._failing_run(recorded, "logs")
        )
        backend = _silent_backend("docker", 0.0)
        assert backend._tail() == (
            "(no log: could not run docker: [Errno 24] Too many open files)"
        )
        with pytest.raises(docker_module.BackendError, match="did not answer") as err:
            backend._wait_ready()
        assert "(no log: could not run docker" in str(err.value)
        assert backend._container is None

    def test_a_log_follower_that_cannot_start_fails_the_start_and_closes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = _Docker()
        monkeypatch.setattr(docker_module.subprocess, "run", recorded)

        def popen(*args: Any, **kwargs: Any) -> Any:
            raise OSError(12, "Cannot allocate memory")

        monkeypatch.setattr(docker_module.subprocess, "Popen", popen)
        started: list[_Answering] = []
        start = _Answering.start

        def recorded_start(backend: _Answering, *args: Any) -> None:
            started.append(backend)
            start(backend, *args)

        monkeypatch.setattr(_Answering, "start", recorded_start)

        @need_prepare(_Answering)
        class Scenario:
            pass

        pool = BackendPool({}, check_resources=False)
        with pytest.raises(docker_module.BackendError, match="follow the log"):
            pool.prepare_scenarios([Scenario()], log_dir=tmp_path)
        assert ["docker", "rm", "--force", "c0ffee"] in recorded.calls
        (backend,) = started
        assert backend._container is None
        assert backend._log is None
        assert pool.backend("ardy") is None


class TestQueue:
    def test_a_scenario_added_after_the_start_is_prepared_then(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import MagicMock

        from autoware_carla_scenario.scenario_queue import ScenarioQueue

        prepared: list[list[object]] = []
        preparer = SimpleNamespace(
            prepare_scenarios=lambda scenarios, log_dir=None: prepared.append(
                list(scenarios)
            )
        )
        queue = ScenarioQueue(
            server=MagicMock(),
            output_dir=tmp_path,
            backends=preparer,  # type: ignore[arg-type]
        )
        before, after = MagicMock(), MagicMock()
        queue.add(before)
        assert prepared == []  # the start prepares it, with the others
        queue._runner = MagicMock()
        queue.add(after)
        assert prepared == [[after]]
