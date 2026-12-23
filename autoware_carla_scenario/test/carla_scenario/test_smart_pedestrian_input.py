"""What a pedestrian motion generator sends is checked as it arrives (#4092).

A frame whose heading, root or a joint is not finite ends the motion with a
warning, and the run goes on; a heading wound past a turn is taken modulo
one; a frame rate past ``MAX_MOTION_FPS`` is refused at Negotiate.  The
generator and CARLA are test_smart_pedestrian's fakes.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Iterator

import pytest

from autoware_carla_scenario import SmartPedestrianControllerAction
from autoware_carla_scenario.actions.base import control_holder, reset_control_slots
from autoware_carla_scenario.control_domain import ControlDomain
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.pedestrian._proto import pedestrian_motion_pb2 as pb
from autoware_carla_scenario.pedestrian.motion_client import (
    MAX_MOTION_FPS,
    PedestrianMotionClient,
)
from autoware_carla_scenario.prepare import pool as pool_module

from .test_smart_pedestrian import DT, _Generator, _Scene, _serving

#: Frames from this one on are spoilt by a :class:`_Spoiling` generator.
_SPOILT_FROM = 45

_Spoil = Callable[[Any], None]


class _Spoiling(_Generator):
    """Walks straight on, as :class:`_Generator`, but *spoil* changes every
    frame from *spoilt_from* on, and Negotiate answers *fps*."""

    def __init__(
        self, spoil: _Spoil, fps: float = 30.0, spoilt_from: int = _SPOILT_FROM
    ) -> None:
        super().__init__()
        self._spoil = spoil
        self._fps = fps
        self._spoilt_from = spoilt_from

    def Negotiate(self, request: Any, context: Any) -> Any:
        reply = super().Negotiate(request, context)
        reply.fps = self._fps
        return reply

    def Step(self, request: Any, context: Any) -> Any:
        reply = super().Step(request, context)
        for frame in reply.frames:
            if frame.frame >= self._spoilt_from:
                self._spoil(frame)
        return reply


def _heading(value: float) -> _Spoil:
    def spoil(frame: Any) -> None:
        frame.heading = value

    return spoil


def _root_x(value: float) -> _Spoil:
    def spoil(frame: Any) -> None:
        frame.root.x = value

    return spoil


def _joint_z(value: float) -> _Spoil:
    def spoil(frame: Any) -> None:
        frame.joints[3].z = value

    return spoil


@pytest.fixture(autouse=True)
def _isolated() -> Iterator[None]:
    """No control claim of another test's action reaches this one's, nor
    this one's the next (an action that raised mid-run keeps its own)."""
    reset_control_slots()
    yield
    reset_control_slots()


@pytest.fixture
def scene() -> Iterator[_Scene]:
    built = _Scene()
    register_entity("walker1", built.entity)
    yield built
    unregister_entity("walker1")


def _held(name: str = "walker1") -> bool:
    return any(
        control_holder(name, domain, 1e9) is not None
        for domain in (
            ControlDomain.LONGITUDINAL,
            ControlDomain.LATERAL,
            ControlDomain.ANIMATION,
        )
    )


class TestRefusedFrames:
    @pytest.mark.parametrize(
        "spoil",
        [
            _heading(math.inf),
            _heading(-math.inf),
            _heading(math.nan),
            _root_x(math.nan),
            _root_x(math.inf),
            _joint_z(math.nan),
            _joint_z(-math.inf),
        ],
        ids=[
            "heading-inf",
            "heading-minus-inf",
            "heading-nan",
            "root-nan",
            "root-inf",
            "joint-nan",
            "joint-minus-inf",
        ],
    )
    def test_a_frame_not_finite_ends_the_motion_and_the_run_goes_on(
        self, scene: _Scene, caplog: pytest.LogCaptureFixture, spoil: _Spoil
    ) -> None:
        caplog.set_level(logging.WARNING)
        action = SmartPedestrianControllerAction("walker1", "walks on", duration_s=5.0)
        try:
            with _serving(_Spoiling(spoil)) as generator:
                # The first Step (frames 0-29) is good; one asked for about
                # 0.75 s in carries the spoilt frames.
                scene.run(action, 3.0)
                assert not action.moving
                assert action._client is None
                # Handed back to its animation, stopped, and its session closed.
                assert scene.walker.blend == 0.0
                assert scene.walker.controls[-1].speed == 0.0
                assert len(generator.closed) == 1
                # Every pose and place it was given is finite.
                for pose in scene.walker.poses:
                    for t in pose.values():
                        assert math.isfinite(t.location.x + t.rotation.yaw)
                where = scene.walker.transform
                assert math.isfinite(where.location.x + where.location.y)
                assert math.isfinite(where.rotation.yaw)
                scene.run(action, 1.0)
        finally:
            action.close()
        warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "not finite" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert "walker1" in warnings[0].getMessage()
        assert f"frame {_SPOILT_FROM}" in warnings[0].getMessage()
        assert not _held()

    def test_a_first_step_refused_holds_the_trigger_tick_alone(
        self, scene: _Scene
    ) -> None:
        action = SmartPedestrianControllerAction("walker1", "walks on", duration_s=5.0)
        try:
            with _serving(_Spoiling(_heading(math.inf), spoilt_from=0)) as generator:
                action.tick(scene.world, 0.0)
                assert not action.moving
                assert scene.walker.blend == 0.0
                assert len(generator.closed) == 1
                assert control_holder("walker1", ControlDomain.ANIMATION, DT) is None
        finally:
            action.close()


class TestHeadings:
    @pytest.mark.parametrize("value", [3e306, 1e308, -1.7e308])
    def test_a_huge_finite_heading_is_taken_modulo_a_turn(
        self, scene: _Scene, value: float
    ) -> None:
        action = SmartPedestrianControllerAction("walker1", "walks on", duration_s=5.0)
        try:
            with _serving(_Spoiling(_heading(value))):
                scene.run(action, 3.0)
                assert action.moving
                # Faces the way the heading does, as CARLA's yaw.
                expected = -math.degrees(math.remainder(value, math.tau))
                assert scene.walker.transform.rotation.yaw == pytest.approx(expected)
        finally:
            action.close()

    def test_a_heading_wound_on_faces_the_same_way(self, scene: _Scene) -> None:
        # Facing +y in CARLA (yaw 90) is -pi/2 in the contract: five turns
        # on, it still faces +y.
        action = SmartPedestrianControllerAction("walker1", "walks on", duration_s=5.0)
        try:
            with _serving(_Spoiling(_heading(-math.pi / 2 + 10 * math.pi))):
                scene.run(action, 2.0)
                assert action.moving
                assert scene.walker.transform.rotation.yaw == pytest.approx(90.0)
        finally:
            action.close()

    def test_frames_in_range_are_read_as_sent(self) -> None:
        sent = [0.0, 1.0, -1.0, math.pi, -math.pi, 3.0, -0.5]

        class _Turning(_Generator):
            def Step(self, request: Any, context: Any) -> Any:
                reply = super().Step(request, context)
                for frame, heading in zip(reply.frames, sent):
                    frame.heading = heading
                    frame.root.z = 0.25
                return reply

        generator = _Turning()
        with _serving(generator):
            backend = pool_module._ACTIVE.backend("ardy")  # type: ignore[union-attr]
            client = PedestrianMotionClient(backend.address())  # type: ignore[union-attr]
            try:
                client.negotiate()
                generator.sessions["s"] = pb.OpenSessionRequest(session_id="s")
                frames = client.step("s", -1)
                reply = generator.Step(
                    pb.StepRequest(session_id="s", keep_until_frame=-1), None
                )
            finally:
                client.close()
        assert [f.heading for f in frames[: len(sent)]] == sent
        for got, raw in zip(frames, reply.frames):
            assert got.frame == raw.frame
            assert got.root == (raw.root.x, raw.root.y, raw.root.z)
            assert list(got.joints.values()) == [(j.x, j.y, j.z) for j in raw.joints]


class TestFrameRate:
    @pytest.mark.parametrize(
        "fps", [1e308, 1e6, math.nextafter(MAX_MOTION_FPS, math.inf)]
    )
    def test_a_rate_past_the_bound_is_refused_at_negotiate(self, fps: float) -> None:
        with _serving(_Spoiling(_heading(0.0), fps=fps)):
            backend = pool_module._ACTIVE.backend("ardy")  # type: ignore[union-attr]
            client = PedestrianMotionClient(backend.address())  # type: ignore[union-attr]
            try:
                with pytest.raises(RuntimeError, match="frame rate"):
                    client.negotiate()
            finally:
                client.close()

    def test_a_rate_at_the_bound_is_taken(self) -> None:
        with _serving(_Spoiling(_heading(0.0), fps=MAX_MOTION_FPS)):
            backend = pool_module._ACTIVE.backend("ardy")  # type: ignore[union-attr]
            client = PedestrianMotionClient(backend.address())  # type: ignore[union-attr]
            try:
                assert client.negotiate().fps == MAX_MOTION_FPS
            finally:
                client.close()

    def test_a_huge_rate_fails_the_start_not_a_tick_mid_run(
        self, scene: _Scene
    ) -> None:
        # #4092: 1e308 fps overflowed the frame number about 1.8 s in.
        action = SmartPedestrianControllerAction("walker1", "walks on", duration_s=5.0)
        try:
            with _serving(_Spoiling(_heading(0.0), fps=1e308)):
                with pytest.raises(RuntimeError, match="frame rate"):
                    scene.run(action, 3.0)
                assert not action.moving
                assert action._client is None
                assert scene.walker.blend == 0.0
        finally:
            action.close()
