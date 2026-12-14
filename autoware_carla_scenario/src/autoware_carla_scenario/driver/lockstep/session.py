"""Expose a controller to hosts exchanging serialized T4Scene messages."""

from __future__ import annotations

from pathlib import Path

import yaml
from t4scene import PlanningOutput
from t4scene.protobuf import from_proto, planning_output_pb2, t4_scene_pb2

from .controller import T4SceneController
from .reference import Reference


class _Session:
    """Keep the source pose of each plan until the next planning decision."""

    def __init__(self, controller: T4SceneController):
        self._controller = controller
        self.period_ns = controller.period_ns
        self._reference: Reference | None = None

    def step(self, scene: bytes, plan: bytes | None, *, control: bool) -> bytes | None:
        """Ingest a plan, compute a command, or do both in that order."""
        if plan is None and (not control or self._reference is None):
            return None
        message = t4_scene_pb2.T4Scene.FromString(scene)
        # Only the current ego row and its world registration are needed.
        index = message.current_index
        ego_scene = t4_scene_pb2.T4Scene(
            scene_metadata=message.scene_metadata,
            timestamps_ns=message.timestamps_ns,
            current_index=index,
            global_origin_3d=message.global_origin_3d,
            ego=message.ego,
        )
        current = from_proto(ego_scene, rows=(index, index + 1)).reanchor()
        if plan is not None:
            output = PlanningOutput.from_proto(
                planning_output_pb2.PlanningOutput.FromString(plan)
            )
            self._reference = Reference.from_scene(current, output)
        if not control or self._reference is None:
            return None
        command = self._controller.control(current, self._reference)
        return command.to_proto().SerializeToString()

    def close(self) -> None:
        self._reference = None
        self._controller.close()


def trajectory_controller(config_path: str) -> _Session:
    """Build one controller per scenario from a trusted YAML configuration."""
    path = Path(config_path)
    options = yaml.safe_load(path.read_text())
    if not isinstance(options, dict) or not isinstance(options.get("params_dir"), str):
        raise ValueError("controller config must be a mapping with params_dir")
    if not options["params_dir"].strip():
        raise ValueError("params_dir must be a nonempty path")
    options["params_dir"] = path.parent / options["params_dir"]
    return _Session(T4SceneController(**options))
