"""Each run's trajectory log as a T4Scene, as the run ends (``t4scene.enabled``).

The runner hands every closed trajectory log to a :class:`T4SceneExporter`,
which writes ``{stem}.t4scene.pb`` and ``{stem}.t4scene.map.pb`` beside it
(docs/t4_scene.md).  The conversion reads only the log and the map files, so
it runs on the runner's thread once CARLA is done with the case; the map is
read and encoded once however many cases ran on it.

Like the trajectory log and the T4 dataset, it is best effort: a log that
cannot be converted is logged and left as it is, it never fails the run.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from ..constants import FIXED_DELTA_SECONDS
from .convert import write_t4_scene
from .grid import checked_max_distance, checked_step, sensor_rows

__all__ = ["T4SceneExporter"]

logger = logging.getLogger(__name__)


class T4SceneExporter:
    """Writes each run's trajectory log as a T4Scene.

    Args:
        tick_s: The configured world tick, for validation before launch.
        step_s: The scenes' time step (``t4scene.step_s``).
        max_distance_m: The road users within this distance of the ego are a
            scene's objects; ``None`` takes all of them
            (``t4scene.max_distance_m``).
        lidar: Write the LiDARs' sweeps, from the run's T4 dataset
            (``t4scene.lidar``).
        cameras: Write the cameras' images, from there too
            (``t4scene.cameras``).
        sensor_step_s: The time between two rows with sensor data; ``None``
            is every row (``t4scene.sensor_step_s``).

    Raises:
        ValueError: If *step_s* is a bool, not a number or not a positive
            multiple of the tick, *sensor_step_s* is not a multiple of
            *step_s*, or *max_distance_m* is a bool, not a number or not
            positive and finite: refused here, naming the
            ``t4scene`` key, rather than failing each run's export.
    """

    step_s: float
    max_distance_m: Optional[float]
    lidar: bool
    cameras: bool
    sensor_step_s: Optional[float]

    def __init__(
        self,
        *,
        step_s: float = 0.1,
        max_distance_m: Optional[float] = 100.0,
        tick_s: float = FIXED_DELTA_SECONDS,
        lidar: bool = False,
        cameras: bool = False,
        sensor_step_s: Optional[float] = None,
    ) -> None:
        self.step_s = checked_step(step_s, "t4scene.step_s", tick_s)
        self.max_distance_m = checked_max_distance(
            max_distance_m, "t4scene.max_distance_m", "null"
        )
        sensor_rows(sensor_step_s, self.step_s, "t4scene.sensor_step_s")
        self.lidar = lidar
        self.cameras = cameras
        self.sensor_step_s = sensor_step_s

    def export(self, trajectory: Path) -> Optional[Path]:
        """Write *trajectory* as a T4Scene beside it; return the scene's path,
        or ``None`` when it could not be written (the reason is logged).

        Sensor data that cannot be written -- too much for one scene, or a run
        whose T4 dataset was not -- is left out, logged: the rest of the scene
        needs only the log."""
        try:
            scene = self._write(trajectory)
        except Exception:  # noqa: BLE001 - best effort: the run's verdict stands
            logger.warning("Writing %s as a T4Scene failed", trajectory, exc_info=True)
            return None
        logger.info("T4Scene written to %s", scene)
        return scene

    def _write(self, trajectory: Path) -> Path:
        if self.lidar or self.cameras:
            try:
                return write_t4_scene(
                    trajectory,
                    step_s=self.step_s,
                    max_distance_m=self.max_distance_m,
                    lidar=self.lidar,
                    cameras=self.cameras,
                    sensor_step_s=self.sensor_step_s,
                )[0]
            except (OSError, ValueError) as error:
                logger.warning(
                    "Writing %s as a T4Scene without its sensor data: %s",
                    trajectory,
                    error,
                )
        return write_t4_scene(
            trajectory, step_s=self.step_s, max_distance_m=self.max_distance_m
        )[0]
