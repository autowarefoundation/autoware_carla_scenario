"""A pedestrian moved by a motion generator (SmartPedestrianControllerAction).

The generator is a fake served in-process over the real contract: a body
standing upright that walks along +x of the contract frame at 1 m/s, from
where its session opened.  CARLA is faked as in test_play_motion.
"""

from __future__ import annotations

import json
import math
import random
import sys
from concurrent import futures
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import MagicMock

import grpc
import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    ElapsedTimeCondition,
    PedestrianEntity,
    PedestrianEntityConfig,
    SmartPedestrianControllerAction,
    SpawnTransform,
    TimedPrompt,
    WalkStraightAction,
    WalkWaypoint,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import control_holder
from autoware_carla_scenario.control_domain import ControlDomain
from autoware_carla_scenario.entity.pedestrian_entity import walker_control_speed
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.kinematics.walker_motion import WalkerVelocities
from autoware_carla_scenario.pedestrian._proto import pedestrian_motion_pb2 as pb
from autoware_carla_scenario.pedestrian._proto import (
    pedestrian_motion_pb2_grpc as pb_grpc,
)
from autoware_carla_scenario.pedestrian.motion_client import (
    CONTRACT_VERSION,
    PedestrianMotionClient,
    to_carla,
    to_contract,
)
from autoware_carla_scenario.pedestrian.poser import WalkerPoser
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.pedestrian.skeleton import directions_from_joints
from autoware_carla_scenario.prepare import Resources
from autoware_carla_scenario.prepare import pool as pool_module
from autoware_carla_scenario.prepare.pool import BackendPool
from autoware_carla_scenario.seed import (
    DEFAULT_SEED,
    MAX_SEED,
    SMART_PEDESTRIAN_STREAM,
    derived_seed,
    set_run_seed,
)

from .test_play_motion import _bones

FPS = 30.0
HORIZON = 30
DT = 0.05

#: An upright body, relative to its root: x forward, y left, z up.
_BODY: dict[str, tuple[float, float, float]] = {
    "Hips": (0.0, 0.0, 1.0),
    "Spine1": (0.0, 0.0, 1.1),
    "Spine2": (0.0, 0.0, 1.2),
    "Chest": (0.0, 0.0, 1.3),
    "Neck1": (0.0, 0.0, 1.5),
    "Neck2": (0.0, 0.0, 1.55),
    "Head": (0.0, 0.0, 1.6),
    "LeftShoulder": (0.0, 0.05, 1.45),
    "LeftArm": (0.0, 0.2, 1.45),
    "LeftForeArm": (0.0, 0.2, 1.15),
    "LeftHand": (0.0, 0.2, 0.9),
    "LeftHandMiddleEnd": (0.0, 0.2, 0.8),
    "RightShoulder": (0.0, -0.05, 1.45),
    "RightArm": (0.0, -0.2, 1.45),
    "RightForeArm": (0.0, -0.2, 1.15),
    "RightHand": (0.0, -0.2, 0.9),
    "RightHandMiddleEnd": (0.0, -0.2, 0.8),
    "LeftLeg": (0.0, 0.1, 0.95),
    "LeftShin": (0.0, 0.1, 0.5),
    "LeftFoot": (0.0, 0.1, 0.1),
    "LeftToeBase": (0.15, 0.1, 0.0),
    "RightLeg": (0.0, -0.1, 0.95),
    "RightShin": (0.0, -0.1, 0.5),
    "RightFoot": (0.0, -0.1, 0.1),
    "RightToeBase": (0.15, -0.1, 0.0),
}
_NAMES = tuple(_BODY)


class _Generator(pb_grpc.PedestrianMotionServicer):
    """Walks straight on along the way the session opened facing."""

    def __init__(self) -> None:
        self.sessions: dict[str, pb.OpenSessionRequest] = {}
        self.steps: list[int] = []
        self.closed: list[str] = []

    def Negotiate(self, request: Any, context: Any) -> Any:
        return pb.NegotiateResponse(
            contract_version=CONTRACT_VERSION,
            backend="fake",
            backend_version="0.0.0",
            model="straight",
            fps=FPS,
            horizon_frames=HORIZON,
            joint_names=_NAMES,
        )

    def OpenSession(self, request: Any, context: Any) -> Any:
        self.sessions[request.session_id] = request
        return pb.OpenSessionResponse()

    def Step(self, request: Any, context: Any) -> Any:
        session = self.sessions.get(request.session_id)
        if session is None:
            context.abort(grpc.StatusCode.NOT_FOUND, "no such session")
        assert session is not None
        self.steps.append(request.keep_until_frame)
        reply = pb.StepResponse()
        heading = session.heading
        cos, sin = math.cos(heading), math.sin(heading)
        for frame in range(
            request.keep_until_frame + 1, request.keep_until_frame + 1 + HORIZON
        ):
            along = frame / FPS
            x = session.root.x + along * cos
            y = session.root.y + along * sin
            out = reply.frames.add(frame=frame, heading=heading)
            out.root.x, out.root.y = x, y
            for name in _NAMES:
                f, left, up = _BODY[name]
                out.joints.add(
                    x=x + f * cos - left * sin, y=y + f * sin + left * cos, z=up
                )
        return reply

    def CloseSession(self, request: Any, context: Any) -> Any:
        self.closed.append(request.session_id)
        return pb.CloseSessionResponse()


class _Backend:
    backend_name = "ardy"

    def __init__(self, address: str) -> None:
        self._address = address
        self.timeout_s = 5.0

    @property
    def name(self) -> str:
        return "ardy"

    def resources(self) -> Resources:
        return Resources()

    def start(self, log_dir: Any = None, gpu: Any = None) -> None:
        return

    def address(self) -> str:
        return self._address

    def close(self) -> None:
        return


class _Walker:
    """A walker that keeps its custom pose and goes where it is put."""

    def __init__(self) -> None:
        self.id = 4242
        self.type_id = "walker.pedestrian.0001"
        self.transform = carla.Transform(
            carla.Location(x=10.0, y=5.0, z=1.0), carla.Rotation(yaw=90.0)
        )
        self.blend = 0.0
        self.poses: list[dict[str, carla.Transform]] = []
        self.controls: list[Any] = []
        self.bounding_box = SimpleNamespace(extent=SimpleNamespace(z=0.9))

    def get_bones(self) -> Any:
        return SimpleNamespace(bone_transforms=_bones())

    def get_transform(self) -> carla.Transform:
        return self.transform

    def get_location(self) -> carla.Location:
        return self.transform.location

    def get_velocity(self) -> carla.Vector3D:
        return carla.Vector3D(0.0, 0.0, 0.0)

    def set_transform(self, transform: carla.Transform) -> None:
        self.transform = transform

    def set_location(self, location: carla.Location) -> None:
        self.transform = carla.Transform(location, self.transform.rotation)

    def apply_control(self, control: Any) -> None:
        self.controls.append(control)

    def get_pose_from_animation(self) -> None:
        return

    def set_bones(self, control: Any) -> None:
        self.poses.append({b.name: b.transform for b in control.bone_transforms})

    def blend_pose(self, blend: float) -> None:
        self.blend = blend


class _Scene:
    def __init__(self) -> None:
        self.walker = _Walker()
        self.entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1", spawn_location=SpawnTransform(carla.Transform())
            )
        )
        self.entity._walker = self.walker  # type: ignore[assignment]
        self.world = MagicMock()
        self.elapsed = 0.0
        self.world.get_snapshot.side_effect = lambda: SimpleNamespace(
            timestamp=SimpleNamespace(elapsed_seconds=self.elapsed)
        )

    def run(self, action: SmartPedestrianControllerAction, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            action.tick(self.world, self.elapsed)
            self.elapsed += DT


class _SeededGenerator(_Generator):
    """Walks straight on, turned by an angle drawn from the session's seed:
    a generator whose motion follows its seed, as a real one's does."""

    def OpenSession(self, request: Any, context: Any) -> Any:
        session = pb.OpenSessionRequest()
        session.CopyFrom(request)
        session.heading += random.Random(request.seed).uniform(-0.5, 0.5)
        self.sessions[request.session_id] = session
        return pb.OpenSessionResponse()


@contextmanager
def _serving(servicer: _Generator) -> Iterator[_Generator]:
    """*servicer* as the run's ``ardy`` backend, for as long as the block runs."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb_grpc.add_PedestrianMotionServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    pool = BackendPool(check_resources=False)
    pool._running["ardy"] = _Backend(f"127.0.0.1:{port}")  # type: ignore[assignment]
    pool_module._ACTIVE = pool
    try:
        yield servicer
    finally:
        pool_module._ACTIVE = None
        server.stop(None)


@pytest.fixture
def generator() -> Iterator[_Generator]:
    with _serving(_Generator()) as servicer:
        yield servicer


@pytest.fixture
def scene() -> Iterator[_Scene]:
    built = _Scene()
    register_entity("walker1", built.entity)
    yield built
    unregister_entity("walker1")


class TestFrames:
    def test_the_contract_frame_is_carlas_mirrored(self) -> None:
        x, y, heading = to_contract(3.0, 4.0, 90.0)
        assert (x, y) == (3.0, -4.0)
        assert heading == pytest.approx(-math.pi / 2)
        assert to_carla(x, y, heading) == pytest.approx((3.0, 4.0, 90.0))

    def test_bone_directions_are_in_the_body_frame(self) -> None:
        joints = {"LeftShoulder": (0.0, 0.0, 0.0), "LeftArm": (0.0, 1.0, 0.0)}
        # A bone along +y: ahead of a body facing +y ...
        frame = directions_from_joints(joints, math.pi / 2)
        assert frame["LeftShoulder"] == pytest.approx((1.0, 0.0, 0.0))
        # ... and to the left (-right) of one facing +x.
        frame = directions_from_joints(joints, 0.0)
        assert frame["LeftShoulder"] == pytest.approx((0.0, -1.0, 0.0))

    def test_an_upright_spine_points_up(self) -> None:
        frame = directions_from_joints(dict(_BODY), 1.0)
        assert frame["Spine1"] == pytest.approx((0.0, 0.0, 1.0))
        assert frame["LeftShin"] == pytest.approx((0.0, 0.0, -1.0))


class TestSmartPedestrianControllerAction:
    def test_the_walker_goes_where_the_generator_takes_it(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        action = SmartPedestrianControllerAction("walker1", "walks on", duration_s=2.0)
        scene.run(action, 1.0)
        assert action.moving
        assert scene.walker.blend == 1.0
        # Facing +y in CARLA (yaw 90): it walks along +y, about 1 m in 1 s.
        where = scene.walker.transform.location
        assert where.x == pytest.approx(10.0, abs=1e-6)
        assert where.y == pytest.approx(5.0 + 0.95, abs=0.05)
        assert where.z == pytest.approx(1.0)
        assert scene.walker.transform.rotation.yaw == pytest.approx(90.0)
        # Commanded as every walk is, in CARLA's walker speed units.
        assert scene.walker.controls[-1].speed == pytest.approx(
            walker_control_speed(1.0), rel=1e-3
        )
        assert scene.walker.poses

    def test_the_session_carries_the_conditions(
        self, scene: _Scene, generator: _Generator, tmp_path: Path
    ) -> None:
        keyframes = tmp_path / "poses.json"
        keyframes.write_text(
            json.dumps(
                {
                    "keyframes": [
                        {
                            "time_s": 1.0,
                            "joints": {n: list(p) for n, p in _BODY.items()},
                        }
                    ]
                }
            )
        )
        action = SmartPedestrianControllerAction(
            "walker1",
            "walks",
            prompts=[TimedPrompt(2.0, "waves")],
            waypoints=[WalkWaypoint(10.0, 8.0)],
            speed_ms=1.5,
            keyframes=str(keyframes),
            seed=7,
        )
        scene.run(action, 0.05)
        (session,) = generator.sessions.values()
        assert session.seed == 7
        assert [(t.start_frame, t.text) for t in session.texts] == [
            (0, "walks"),
            (60, "waves"),
        ]
        (waypoint,) = session.waypoints
        # 3 m at 1.5 m/s: 2 s.
        assert (waypoint.frame, waypoint.x, waypoint.y) == (60, 10.0, -8.0)
        (key,) = session.keyframes
        assert key.frame == 30
        assert len(key.joints) == len(_NAMES)
        hips = key.joints[_NAMES.index("Hips")]
        assert (hips.x, hips.y, hips.z) == pytest.approx((10.0, -5.0, 1.0))

    def test_a_duration_ends_on_its_tick_whatever_tick_it_starts_on(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        # Started on tick 24, the summed clock reads 20 ticks later as
        # 0.9999999999999998 s after the start: still 1.0 s, 20 frames.
        action = SmartPedestrianControllerAction(
            "walker1",
            "walks on",
            condition=ElapsedTimeCondition(24 * DT, label="later"),
            duration_s=1.0,
        )
        scene.run(action, 64 * DT)
        assert not action.moving
        assert len(scene.walker.poses) == 20

    def test_more_motion_is_asked_for_as_it_runs_out(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        action = SmartPedestrianControllerAction("walker1", duration_s=3.0)
        scene.run(action, 2.0)
        assert generator.steps[0] == -1
        assert len(generator.steps) > 2
        # Each asks after the frame the run is at, keeping what was shown.
        assert all(b > a for a, b in zip(generator.steps, generator.steps[1:]))

    def test_it_ends_at_its_last_waypoint_and_hands_the_walker_back(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        action = SmartPedestrianControllerAction(
            "walker1", waypoints=[WalkWaypoint(10.0, 6.0)], speed_ms=1.0
        )
        scene.run(action, 1.5)
        assert not action.moving
        assert scene.walker.blend == 0.0
        assert len(generator.closed) == 1

    def test_a_walker_it_handed_back_is_stopped_not_left_walking(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        # CARLA keeps applying a walker's last control: handed back still told
        # to walk at 1 m/s, the walker would carry on past its last waypoint
        # (#2847).
        action = SmartPedestrianControllerAction(
            "walker1", waypoints=[WalkWaypoint(10.0, 8.0)], speed_ms=1.0
        )
        scene.run(action, 4.0)
        assert not action.moving
        assert scene.walker.blend == 0.0
        assert any(c.speed > 0.0 for c in scene.walker.controls)
        assert scene.walker.controls[-1].speed == 0.0

    def test_a_walk_overriding_it_follows_the_stop_it_hands_back_with(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        action = SmartPedestrianControllerAction("walker1", "walks on")
        scene.run(action, 0.5)
        assert action.moving
        walk = WalkStraightAction("walker1", speed_ms=1.5, overrides=True)
        walk.tick(scene.world, scene.elapsed)
        assert not action.moving
        stop, walking = scene.walker.controls[-2:]
        # Stopped as the motion hands it back, then walked on by the walk:
        # the stop does not undo the walk that overrode it.
        assert stop.speed == 0.0
        assert walking.speed == pytest.approx(walker_control_speed(1.5), rel=1e-3)
        action.tick(scene.world, scene.elapsed + DT)
        assert scene.walker.controls[-1] is walking

    def test_a_walker_only_posed_is_sent_no_control_on_its_end(
        self, scene: _Scene
    ) -> None:
        # PlayMotionAction shows frames and never drives the walker: its end
        # leaves the walker's own control alone.
        poser = WalkerPoser("walker1", "test")
        assert poser.begin(upper_body_only=False)
        assert poser.show(directions_from_joints(_BODY, 0.0))
        assert poser.end()
        assert scene.walker.controls == []
        assert scene.walker.blend == 0.0

    def test_a_walker_destroyed_under_a_placed_motion_ends_quietly(
        self, scene: _Scene, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        poser = WalkerPoser("walker1", "test")
        assert poser.begin(upper_body_only=False)
        assert poser.place(
            directions_from_joints(_BODY, 0.0),
            carla.Location(x=10.0, y=5.0, z=1.0),
            90.0,
            carla.Vector3D(0.0, 1.0, 0.0),
        )

        def destroyed(*_: Any) -> None:
            raise RuntimeError("trying to operate on a destroyed actor")

        monkeypatch.setattr(scene.walker, "apply_control", destroyed)
        monkeypatch.setattr(scene.walker, "blend_pose", destroyed)
        assert not poser.end()
        assert poser.actor is None
        # Already handed back: a second end has nothing to do.
        assert not poser.end()

    def test_it_runs_on_to_a_keyframe_after_its_last_waypoint(
        self, scene: _Scene, generator: _Generator, tmp_path: Path
    ) -> None:
        keyframes = tmp_path / "poses.json"
        keyframes.write_text(
            json.dumps(
                {
                    "keyframes": [
                        {
                            "time_s": 2.0,
                            "joints": {n: list(p) for n, p in _BODY.items()},
                        }
                    ]
                }
            )
        )
        action = SmartPedestrianControllerAction(
            "walker1",
            waypoints=[WalkWaypoint(10.0, 6.0)],
            speed_ms=1.0,
            keyframes=str(keyframes),
        )
        scene.run(action, 1.5)
        assert action.moving
        scene.run(action, 0.6)
        assert not action.moving

    def test_only_the_plan_ahead_is_kept(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        action = SmartPedestrianControllerAction("walker1", duration_s=30.0)
        scene.run(action, 10.0)
        assert len(action._frames) <= 2 * HORIZON

    def test_a_generator_that_fails_to_open_hands_the_walker_back(
        self, scene: _Scene, generator: _Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*_: Any, **__: Any) -> None:
            raise RuntimeError("out of memory")

        monkeypatch.setattr(PedestrianMotionClient, "open_session", refuse)
        action = SmartPedestrianControllerAction("walker1", duration_s=2.0)
        with pytest.raises(RuntimeError, match="out of memory"):
            scene.run(action, 0.05)
        assert not action.moving
        assert action._client is None
        assert scene.walker.blend == 0.0

    def test_a_still_walker_stands_facing_where_it_faces(self, scene: _Scene) -> None:
        poser = WalkerPoser("walker1", "test")
        assert poser.begin(upper_body_only=False)
        # A root drifting by a millimetre is not a way to turn to.
        poser.place(
            directions_from_joints(_BODY, 0.0),
            carla.Location(x=10.0, y=5.0, z=1.0),
            90.0,
            carla.Vector3D(-0.001, -0.002, 0.0),
        )
        control = scene.walker.controls[-1]
        assert control.speed == 0.0
        assert (control.direction.x, control.direction.y) == pytest.approx(
            (0.0, 1.0), abs=1e-6
        )

    def test_a_step_aside_is_measured_where_it_is_not_reported(
        self, scene: _Scene
    ) -> None:
        # Facing +y, the motion steps along +x: told only the way it faces,
        # the walker reports standing (CARLA, #957), and what reads a
        # walker's velocity measures the step from where it stands.
        poser = WalkerPoser("walker1", "test")
        assert poser.begin(upper_body_only=False)
        velocities = WalkerVelocities()
        for tick in range(3):
            poser.place(
                directions_from_joints(_BODY, 0.0),
                carla.Location(x=10.0 + 0.8 * DT * tick, y=5.0, z=1.0),
                90.0,
                carla.Vector3D(0.8, 0.0, 0.0),
            )
            assert scene.walker.controls[-1].speed == 0.0
            measured = velocities.walker(scene.walker, DT * tick)  # type: ignore[arg-type]
        assert (measured.x, measured.y) == pytest.approx((0.8, 0.0))

    def test_a_missing_pedestrian_moves_nothing(self, generator: _Generator) -> None:
        action = SmartPedestrianControllerAction("nobody", duration_s=1.0)
        scene = _Scene()
        scene.run(action, 0.1)
        assert not action.moving
        assert generator.sessions == {}

    @pytest.mark.parametrize("case", ["missing", "over_at_once"])
    def test_a_motion_over_on_its_trigger_tick_holds_that_tick_alone(
        self, scene: _Scene, generator: _Generator, tmp_path: Path, case: str
    ) -> None:
        """No walker, or a motion over the moment it opens (a lone keyframe
        at 0 s): the action holds the pedestrian for the tick it fired on
        alone, not into the next one, where another action commanding it
        conflicted (#2752)."""
        if case == "missing":
            name = "nobody"
            action = SmartPedestrianControllerAction(name, "walks on")
        else:
            name = "walker1"
            keyframes = tmp_path / "poses.json"
            keyframes.write_text(
                json.dumps(
                    {
                        "keyframes": [
                            {
                                "time_s": 0.0,
                                "joints": {n: list(p) for n, p in _BODY.items()},
                            }
                        ]
                    }
                )
            )
            action = SmartPedestrianControllerAction(name, keyframes=str(keyframes))
        action.tick(scene.world, 0.0)
        assert action.state is not ActionState.STANDBY
        assert not action.moving
        for domain in (
            ControlDomain.LONGITUDINAL,
            ControlDomain.LATERAL,
            ControlDomain.ANIMATION,
        ):
            assert control_holder(name, domain, 0.0) is not None
            assert control_holder(name, domain, DT) is None
        # The next tick, a walk commands the pedestrian.
        WalkStraightAction(name, speed_ms=1.0).tick(scene.world, DT)
        # Its run ends as it did.
        action.tick(scene.world, DT)
        assert action.state is ActionState.END_TRANSITION

    def test_a_generator_of_another_contract_is_refused(
        self, generator: _Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "autoware_carla_scenario.pedestrian.motion_client.CONTRACT_VERSION", "9.9.9"
        )
        backend = pool_module._ACTIVE.backend("ardy")  # type: ignore[union-attr]
        client = PedestrianMotionClient(backend.address())  # type: ignore[union-attr]
        with pytest.raises(RuntimeError, match="speaks contract"):
            client.negotiate()
        client.close()

    @pytest.mark.parametrize("fps", [0.0, -30.0, math.nan, math.inf])
    def test_a_generator_without_a_finite_positive_rate_is_refused(
        self,
        generator: _Generator,
        monkeypatch: pytest.MonkeyPatch,
        fps: float,
    ) -> None:
        # #1473: every frame number is a time times the rate.
        monkeypatch.setattr(sys.modules[__name__], "FPS", fps)
        backend = pool_module._ACTIVE.backend("ardy")  # type: ignore[union-attr]
        client = PedestrianMotionClient(backend.address())  # type: ignore[union-attr]
        with pytest.raises(RuntimeError, match="frame rate"):
            client.negotiate()
        client.close()

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"speed_ms": 10**400}, "speed_ms"),
            ({"duration_s": 10**400}, "duration_s"),
            ({"waypoints": [WalkWaypoint(10**400, 0)]}, "waypoint"),
            ({"prompts": [TimedPrompt(10**400, "x")]}, "time_s"),
            ({"speed_ms": 0.0}, "speed_ms"),
            ({"duration_s": -1.0}, "duration_s"),
            ({"prompts": [TimedPrompt(-1.0, "x")]}, "negative"),
        ],
    )
    def test_bad_arguments_are_refused(
        self, kwargs: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            SmartPedestrianControllerAction("walker1", **kwargs)

    @pytest.mark.parametrize("value", [2.5, math.nan, math.inf, True, -1, "2"])
    def test_a_seed_must_be_a_whole_number_not_negative(self, value: Any) -> None:
        # #1495: int() read 2.5 as 2 and True as 1, and a negative seed passed.
        with pytest.raises(ValueError, match="seed"):
            SmartPedestrianControllerAction("walker1", seed=value)

    def test_a_whole_float_seed_is_read_as_an_int(self) -> None:
        two: Any = 2.0
        action = SmartPedestrianControllerAction("walker1", seed=two)
        assert action._seed == 2 and type(action._seed) is int  # noqa: SLF001

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("name", ["speed_ms", "duration_s", "prompt time_s"])
    def test_non_finite_arguments_are_refused(self, name: str, value: float) -> None:
        # #1328: NaN passed the sign checks and failed int() at start, or
        # never reached the end of the run.
        kwargs: dict[str, Any] = (
            {"prompts": [TimedPrompt(value, "x")]}
            if name == "prompt time_s"
            else {name: value}
        )
        with pytest.raises(ValueError, match=f"{name.split()[-1]} must be finite"):
            SmartPedestrianControllerAction("walker1", **kwargs)

    @pytest.mark.parametrize("value", [True, False, "1", None])
    def test_a_prompt_time_must_be_a_real_number(self, value: Any) -> None:
        # #2752: True read as 1 s; a string raised a TypeError.
        with pytest.raises(ValueError, match="prompt's time_s must be a finite"):
            SmartPedestrianControllerAction(
                "walker1", prompts=[TimedPrompt(value, "x")]
            )

    @pytest.mark.parametrize("value", [True, False, "1", None])
    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_a_waypoint_must_be_real_numbers(self, axis: str, value: Any) -> None:
        # #2752: True read as 1 m, and float() took "1".
        point = {"x": 1.0, "y": 2.0, axis: value}
        with pytest.raises(ValueError, match=f"waypoint 1's {axis} must be a finite"):
            SmartPedestrianControllerAction(
                "walker1",
                waypoints=[WalkWaypoint(0.0, 0.0), WalkWaypoint(**point)],
            )

    def test_whole_numbers_are_taken_as_times_and_points(self) -> None:
        action = SmartPedestrianControllerAction(
            "walker1", prompts=[TimedPrompt(2, "x")], waypoints=[WalkWaypoint(1, -2)]
        )
        assert action._texts == ((2.0, "x"),)  # noqa: SLF001
        assert action._waypoints == ((1.0, -2.0),)  # noqa: SLF001

    @pytest.mark.parametrize("value", ["true", "false", '"1"', "null"])
    @pytest.mark.parametrize(
        "field, entry",
        [
            ("time_s", '"time_s": %s, "joints": {"pelvis": [0, 0, 1]}'),
            ("joint pelvis", '"time_s": 1, "joints": {"pelvis": [0, %s, 1]}'),
            ("x", '"time_s": 1, "x": %s, "y": 0, "joints": {"pelvis": [0, 0, 1]}'),
            ("y", '"time_s": 1, "x": 0, "y": %s, "joints": {"pelvis": [0, 0, 1]}'),
            ("yaw_deg", '"time_s": 1, "yaw_deg": %s, "joints": {"pelvis": [0, 0, 1]}'),
        ],
        ids=["time_s", "joint", "x", "y", "yaw_deg"],
    )
    def test_a_keyframe_value_must_be_a_real_number(
        self, tmp_path: Path, field: str, entry: str, value: str
    ) -> None:
        # #2752: a boolean loaded as 0 or 1, float() took a string.
        bad = tmp_path / "bad.json"
        bad.write_text('{"keyframes": [{%s}]}' % (entry % value))
        with pytest.raises(
            ValueError, match=f"not a keyframes file \\({field} must be a finite"
        ):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))

    @pytest.mark.parametrize("time_s", ["NaN", "Infinity", "-Infinity"])
    def test_a_non_finite_keyframe_time_is_refused(
        self, tmp_path: Path, time_s: str
    ) -> None:
        # json.loads reads NaN and Infinity; they passed `time_s < 0`.
        bad = tmp_path / "bad.json"
        bad.write_text(
            '{"keyframes": [{"time_s": %s, "joints": {"pelvis": [0, 0, 1]}}]}' % time_s
        )
        with pytest.raises(ValueError, match="time_s must be finite"):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_a_non_finite_waypoint_is_refused(self, axis: str, value: float) -> None:
        # #1473: it failed int() only when the action started, after the
        # generator was up and the walker taken over.
        point = {"x": 1.0, "y": 2.0, axis: value}
        with pytest.raises(ValueError, match="waypoint 1 must be finite"):
            SmartPedestrianControllerAction(
                "walker1",
                waypoints=[WalkWaypoint(0.0, 0.0), WalkWaypoint(**point)],
            )

    @pytest.mark.parametrize(
        "waypoints, speed_ms",
        [
            ([WalkWaypoint(10.0, 8.0)], 1e-307),
            ([WalkWaypoint(1000.0, 0.0)], 1e-306),
            ([WalkWaypoint(0.0, 0.0), WalkWaypoint(1e7, 0.0)], 1e-300),
            ([WalkWaypoint(1.5e308, 1.5e308)], 1.3),
            ([WalkWaypoint(10**308, 0)], 1.3),
            ([WalkWaypoint(10.0, 15.0)], 1e-20),
        ],
        ids=[
            "tiny-speed",
            "far-at-tiny-speed",
            "long-path",
            "far-point",
            "huge-int-point",
            "past-int64",
        ],
    )
    def test_a_walk_of_too_many_frames_fails_its_start_cleanly(
        self,
        scene: _Scene,
        generator: _Generator,
        waypoints: list[WalkWaypoint],
        speed_ms: float,
    ) -> None:
        # #3005: int() raised an OverflowError when the action started (and
        # protobuf refused a frame past int64); the constructor cannot know
        # the walker's leg or the generator's rate.
        action = SmartPedestrianControllerAction(
            "walker1", waypoints=waypoints, speed_ms=speed_ms
        )
        with pytest.raises(ValueError, match="the walk to waypoint .* too many frames"):
            scene.run(action, 0.05)
        assert not generator.sessions
        assert not action.moving
        assert action._client is None  # noqa: SLF001
        assert scene.walker.blend == 0.0

    @pytest.mark.parametrize(
        "time_s", [1e308, 1e18, 10**308], ids=["1e308", "1e18", "int_10e308"]
    )
    def test_a_prompt_of_too_many_frames_fails_its_start_cleanly(
        self, scene: _Scene, generator: _Generator, time_s: float
    ) -> None:
        # #3005: a prompt's time was only checked finite.
        action = SmartPedestrianControllerAction(
            "walker1", prompts=[TimedPrompt(time_s, "x")], duration_s=2.0
        )
        with pytest.raises(ValueError, match="the prompt at .* too many frames"):
            scene.run(action, 0.05)
        assert not generator.sessions
        assert action._client is None  # noqa: SLF001
        assert scene.walker.blend == 0.0

    def test_a_keyframe_of_too_many_frames_fails_its_start_cleanly(
        self, scene: _Scene, generator: _Generator, tmp_path: Path
    ) -> None:
        keyframes = tmp_path / "poses.json"
        keyframes.write_text(
            json.dumps(
                {
                    "keyframes": [
                        {
                            "time_s": 1e308,
                            "joints": {n: list(p) for n, p in _BODY.items()},
                        }
                    ]
                }
            )
        )
        action = SmartPedestrianControllerAction("walker1", keyframes=str(keyframes))
        with pytest.raises(ValueError, match="the keyframe at .* too many frames"):
            scene.run(action, 0.05)
        assert not generator.sessions
        assert action._client is None  # noqa: SLF001

    def test_a_long_slow_walk_is_timed(
        self, scene: _Scene, generator: _Generator
    ) -> None:
        action = SmartPedestrianControllerAction(
            "walker1", waypoints=[WalkWaypoint(10.0, 8.0)], speed_ms=1e-9
        )
        scene.run(action, 0.05)
        (session,) = generator.sessions.values()
        (waypoint,) = session.waypoints
        assert waypoint.frame > 10**10

    @pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
    @pytest.mark.parametrize(
        "field, entry",
        [
            ("joint pelvis", '"joints": {"pelvis": [0, %s, 1]}'),
            ("x", '"x": %s, "y": 0, "joints": {"pelvis": [0, 0, 1]}'),
            ("y", '"x": 0, "y": %s, "joints": {"pelvis": [0, 0, 1]}'),
            ("yaw_deg", '"yaw_deg": %s, "joints": {"pelvis": [0, 0, 1]}'),
        ],
    )
    def test_a_non_finite_keyframe_value_is_refused(
        self, tmp_path: Path, field: str, entry: str, value: str
    ) -> None:
        # #1473: json.loads reads NaN and Infinity; only time_s was checked.
        bad = tmp_path / "bad.json"
        bad.write_text('{"keyframes": [{"time_s": 1.0, %s}]}' % (entry % value))
        with pytest.raises(
            ValueError, match=f"not a keyframes file \\({field} must be finite"
        ):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))

    def test_huge_keyframe_time_names_the_field(self, tmp_path: Path) -> None:
        bad = tmp_path / "huge.json"
        bad.write_text(
            '{"keyframes": [{"time_s": %d, "joints": {"pelvis": [0,0,1]}}]}' % (10**400)
        )
        with pytest.raises(ValueError, match="time_s"):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))

    def test_a_finite_keyframes_file_loads(self, tmp_path: Path) -> None:
        good = tmp_path / "good.json"
        good.write_text(
            '{"keyframes": [{"time_s": 1.0, "x": 1, "y": -2.5, "yaw_deg": 90,'
            ' "joints": {"pelvis": [0, 0, 1]}}]}'
        )
        action = SmartPedestrianControllerAction("walker1", keyframes=str(good))
        assert action.label == "smart_pedestrian"

    @pytest.mark.parametrize(
        "given, absent, entry", [("x", "y", '"x": 1'), ("y", "x", '"y": -2.5')]
    )
    def test_a_keyframe_with_one_of_x_and_y_is_refused(
        self, tmp_path: Path, given: str, absent: str, entry: str
    ) -> None:
        # #2553: its root was dropped, the pose left where the motion began.
        bad = tmp_path / "bad.json"
        bad.write_text(
            '{"keyframes": [{"time_s": 1.0, %s, "joints": {"pelvis": [0, 0, 1]}}]}'
            % entry
        )
        with pytest.raises(
            ValueError,
            match=(
                f"not a keyframes file \\(the keyframe at 1.0 s gives {given} "
                f"without {absent}: give both or neither\\)"
            ),
        ):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))

    def test_a_malformed_keyframes_file_is_refused(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('{"keyframes": [{"joints": {}}]}')
        with pytest.raises(ValueError, match="not a keyframes file"):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))
        bad.write_text('{"keyframes": [{"time_s": 1.0, "joints": [[0, 0, 1]]}]}')
        with pytest.raises(ValueError, match="not a keyframes file"):
            SmartPedestrianControllerAction("walker1", keyframes=str(bad))
        with pytest.raises(FileNotFoundError):
            SmartPedestrianControllerAction(
                "walker1", keyframes=str(tmp_path / "x.json")
            )


@pytest.fixture
def _restore_run_seed() -> Iterator[None]:
    previous = set_run_seed(DEFAULT_SEED)
    yield
    set_run_seed(previous)


def _walk(**kwargs: Any) -> tuple[int, tuple[float, float]]:
    """The seed a fresh walker's session opened with, and where its generated
    motion took it in one second."""
    built = _Scene()
    action = SmartPedestrianControllerAction("walker1", "walks", **kwargs)
    register_entity("walker1", built.entity)
    try:
        with _serving(_SeededGenerator()) as servicer:
            built.run(action, 1.0)
            (session,) = servicer.sessions.values()
    finally:
        # As a run's end does: gives back the walker for the next walk.
        action.close()
        unregister_entity("walker1")
    where = built.walker.transform.location
    return session.seed, (where.x, where.y)


@pytest.mark.usefixtures("_restore_run_seed")
class TestTheRunSeed:
    """#1835: the generator's seed follows the run's unless it is given one."""

    def test_without_a_seed_the_action_takes_the_runs(self) -> None:
        set_run_seed(42)
        assert SmartPedestrianControllerAction("walker1")._seed == 42  # noqa: SLF001
        set_run_seed(43)
        assert SmartPedestrianControllerAction("walker1")._seed == 43  # noqa: SLF001

    def test_an_explicit_seed_is_kept(self) -> None:
        set_run_seed(42)
        action = SmartPedestrianControllerAction("walker1", seed=7)
        assert action._seed == 7  # noqa: SLF001

    def test_the_authoring_default_follows_the_run(self) -> None:
        (spec,) = [
            s for s in registry.action_specs() if s.type_id == "smart_pedestrian"
        ]
        (field,) = [f for f in spec.fields if f.name == "seed"]
        assert field.default is None
        assert not field.required

    def test_the_runs_seed_reaches_the_generator(self) -> None:
        # Through a stream of it keyed by the label (#2798), no longer the
        # run's seed itself (42); within the proto's uint64.
        set_run_seed(42)
        seed, _ = _walk()
        assert seed == derived_seed(42, SMART_PEDESTRIAN_STREAM, "smart_pedestrian")
        assert MAX_SEED < seed < 2**63

    def test_an_explicit_seed_reaches_the_generator_as_given(self) -> None:
        set_run_seed(42)
        seed, _ = _walk(seed=7)
        assert seed == 7

    def test_two_labels_following_the_runs_seed_draw_apart(self) -> None:
        set_run_seed(42)
        assert _walk(label="a")[0] != _walk(label="b")[0]
        assert _walk(label="a")[0] == _walk(label="a")[0]

    def test_different_run_seeds_give_different_motion(self) -> None:
        set_run_seed(1)
        first = _walk()
        set_run_seed(2)
        second = _walk()
        assert first[0] != second[0]
        assert first[1] != pytest.approx(second[1], abs=1e-3)

    def test_the_same_run_seed_gives_the_same_motion(self) -> None:
        set_run_seed(5)
        first = _walk()
        second = _walk()
        assert first == second

    def test_an_explicit_seed_does_not_follow_the_run(self) -> None:
        set_run_seed(1)
        first = _walk(seed=9)
        set_run_seed(2)
        second = _walk(seed=9)
        assert first == second
