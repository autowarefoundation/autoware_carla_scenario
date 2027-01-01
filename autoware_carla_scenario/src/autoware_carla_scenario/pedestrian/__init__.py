"""Posing a pedestrian's skeleton: the core the pedestrian-motion actions share.

- :mod:`~autoware_carla_scenario.pedestrian.skeleton`: the CARLA walker's
  bones a motion drives, how a frame of bone directions poses them
  (:class:`~autoware_carla_scenario.pedestrian.skeleton.WalkerRetarget`), and
  the directions of joints a generator places
  (:func:`~autoware_carla_scenario.pedestrian.skeleton.directions_from_joints`).
- :mod:`~autoware_carla_scenario.pedestrian.bones`: the bones themselves,
  as data (no CARLA, no numpy).
- :mod:`~autoware_carla_scenario.pedestrian.soma`: a SOMA ``.npz`` motion read
  as those directions.
- :mod:`~autoware_carla_scenario.pedestrian.posture`: the static postures
  (lying, sitting, crouching) of the bundled joint-angle table
  (``postures.yaml``), each as one frame of those directions.
- :mod:`~autoware_carla_scenario.pedestrian.poser`: a walker taken over by a
  motion (:class:`~autoware_carla_scenario.pedestrian.poser.WalkerPoser`):
  found by role, posed frame by frame, placed, and handed back to its
  animation.
- :mod:`~autoware_carla_scenario.pedestrian.contract`: the motion
  generator contract's frame and values, without grpc;
  :mod:`~autoware_carla_scenario.pedestrian.motion_client` speaks the
  contract over grpc and re-exports them.

``PlayMotionAction`` plays a file through them; ``HoldPostureAction`` holds
a posture; ``SmartPedestrianControllerAction`` a motion generated as the run
goes.

The package imports nothing itself.
"""
