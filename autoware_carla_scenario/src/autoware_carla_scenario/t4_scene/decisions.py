"""Retain decisions and the current observation, without copying overlapping histories."""

from __future__ import annotations

import logging
from base64 import b64decode, b64encode
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from t4scene import ControlOutput, ControlOutputs, PlanningOutputs
from t4scene.protobuf import control_outputs_pb2 as cc
from t4scene.protobuf import planning_output_pb2 as pp
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.protobuf.arrays import array_from_proto, array_to_proto

_CONTROL_FIELDS = frozenset(f.name for f in fields(ControlOutput))


def scene_anchor_ns(scene: pb.T4Scene) -> int:
    """Timestamp of the live row sent to the policy."""
    return int(array_from_proto(scene.timestamps_ns)[scene.current_index])


@dataclass(frozen=True)
class DriverSample:
    """Last live input and the original plan before ACS selects a candidate."""

    scene: pb.T4Scene
    plan: bytes
    local_map: Path | None = None

    def record(self) -> dict[str, Any]:
        scene = self.scene
        row = scene.current_index
        ids: list[int] = []
        if scene.HasField("routes"):
            index = int(array_from_proto(scene.routes.indices)[row])
            if index >= 0:
                # LiveT4Scene walks one lanelet per segment.
                ids = [s.lane_ids[0] for s in scene.routes.rows[index].segments]
        data: dict[str, Any] = {
            "type": "driver_scene",
            "frame": int(array_from_proto(scene.frame_indices)[row]),
            "timestamp_ns": scene_anchor_ns(scene),
            "scene_id": scene.scene_metadata.scene_id,
            "lanelet_ids": ids,
        }
        if self.plan:
            data["planning_output"] = b64encode(self.plan).decode("ascii")
        if scene.HasField("map"):
            data["map_sha256"] = scene.map.sha256
            if self.local_map is not None:
                data["local_map"] = str(self.local_map)
        if scene.HasField("goal_poses_3d"):
            data["goal"] = array_from_proto(scene.goal_poses_3d)[row].tolist()
        if scene.ego.shape.HasField("wheel_base"):
            data["wheel_base"] = scene.ego.shape.wheel_base
        for name, column in (
            ("steering", scene.ego.tire_steering_angles),
            ("acceleration", scene.ego.accelerations_3d),
        ):
            if column.data:
                value = array_from_proto(column)[row]
                if not np.ma.is_masked(value):
                    data[name] = value.tolist()
        return data


@dataclass
class Decisions:
    """Live observations are on the simulator clock, including the pre-roll."""

    observations: dict[int, Mapping[str, Any]] = field(default_factory=dict)
    plans: pp.PlanningOutputs = field(default_factory=pp.PlanningOutputs)
    controls: cc.ControlOutputs = field(default_factory=cc.ControlOutputs)
    _control_frames: list[int] = field(default_factory=list, init=False)

    def add_control(self, record: Mapping[str, Any]) -> None:
        """Keep the frame until its driver_scene record has been read."""
        self.controls.outputs.add(
            **{k: v for k, v in record.items() if k in _CONTROL_FIELDS}
        )
        self._control_frames.append(record["frame"])

    def apply(
        self, scene: pb.T4Scene, frames: Sequence[int], tick_ns: int
    ) -> list[tuple[int, list[int]]]:
        """Join the selected rows to the live clock. Never shift a plan or a held command."""
        first = next(iter(self.observations.values()))
        identity = first["scene_id"]
        offset = first["timestamp_ns"] - (first["frame"] - frames[0]) * tick_ns
        scene.scene_metadata.scene_id = identity
        self.plans.meta.scene_id = self.controls.meta.scene_id = identity
        stamps = np.asarray(array_from_proto(scene.timestamps_ns)) + offset
        scene.timestamps_ns.CopyFrom(array_to_proto(stamps))
        routes: list[tuple[int, list[int]]] = []
        # Re-encoding the same source OSM can round coordinates differently.
        if scene.HasField("map") and any(
            obs.get("map_sha256", scene.map.sha256) != scene.map.sha256
            for obs in self.observations.values()
        ):
            logging.getLogger(__name__).warning(
                "Live and exported T4Scene map encodings differ; verify the source Lanelet2 map"
            )
        for frame, obs in self.observations.items():
            stamp = offset + (frame - frames[0]) * tick_ns
            if obs["scene_id"] != identity or obs["timestamp_ns"] != stamp:
                raise ValueError(
                    "driver Scene identity or clock changed during the run"
                )
            ids = obs["lanelet_ids"]
            if not routes or ids != routes[-1][1]:
                routes.append((frame, ids))
            if "planning_output" in obs:
                plan = self.plans.outputs.add()
                plan.ParseFromString(b64decode(obs["planning_output"], validate=True))
                if not plan.HasField("timestamp_ns") or plan.timestamp_ns != stamp:
                    raise ValueError(
                        "recorded plan does not match the live Scene anchor"
                    )
        PlanningOutputs.from_proto(self.plans)
        for frame, control in zip(
            self._control_frames, self.controls.outputs, strict=True
        ):
            # The first tick may hold a command issued before recording began.
            if frame == frames[0] and control.timestamp_ns < offset:
                continue
            # Check the live clock even between exported Scene rows.
            sample = self.observations.get(frame)
            if sample is None or control.timestamp_ns != sample["timestamp_ns"]:
                raise ValueError(
                    "recorded control timestamp does not match the live Scene anchor"
                )
        ControlOutputs.from_proto(self.controls)
        ego = scene.ego
        if "wheel_base" in first:
            ego.shape.wheel_base = first["wheel_base"]
        steering = np.ma.masked_all(len(frames), dtype=np.float64)
        acceleration = np.ma.masked_all((len(frames), 3), dtype=np.float64)
        goals = np.ma.masked_all((len(frames), 4, 4), dtype=np.float64)
        changes = iter(self.observations.items())
        current = next(changes, None)
        goal = None
        for i, frame in enumerate(frames):
            while current is not None and current[0] <= frame:
                goal = current[1].get("goal")
                current = next(changes, None)
            if goal is not None:
                goals[i] = goal
            sample = self.observations.get(frame)
            if sample is not None:
                if "acceleration" in sample:
                    acceleration[i] = sample["acceleration"]
                if "steering" in sample:
                    steering[i] = sample["steering"]
        if goals.count():
            scene.goal_poses_3d.CopyFrom(array_to_proto(goals))
        if acceleration.count():
            ego.accelerations_3d.CopyFrom(array_to_proto(acceleration))
            ego.acceleration_timestamps_ns.CopyFrom(
                array_to_proto(
                    np.ma.array(stamps, mask=np.ma.getmaskarray(acceleration)[:, 0])
                )
            )
        if steering.count():
            ego.tire_steering_angles.CopyFrom(array_to_proto(steering))
            ego.tire_steering_timestamps_ns.CopyFrom(
                array_to_proto(np.ma.array(stamps, mask=steering.mask))
            )
        ego.odometry_timestamps_ns.CopyFrom(
            array_to_proto(
                np.ma.array(stamps, mask=~np.asarray(array_from_proto(ego.available)))
            )
        )
        return routes
