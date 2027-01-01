"""The CARLA walker bones a motion or a posture drives, as data.

Apart from :mod:`~autoware_carla_scenario.pedestrian.skeleton`, which poses
them, so that what only names them (a posture table's reader, and through it
the scenario document's validator) imports neither CARLA nor numpy.
:mod:`~autoware_carla_scenario.pedestrian.skeleton` re-exports both names.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CARLA_BONES", "CarlaBone", "Vector"]

#: A direction or a point: ``(x, y, z)``.
Vector = tuple[float, float, float]


@dataclass(frozen=True)
class CarlaBone:
    """One bone of a CARLA walker that a motion drives.

    Attributes:
        name: The bone (``crl_*``).
        parent: Its parent bone.
        children: Bones it points at, the first the walker has wins: the
            bone's direction is the one from it to that child.
        joint: The SOMA joint whose bone gives its direction.
        upper_body: Whether it is above the hips (driven by default).
        radius: How far the body's surface is from the bone, in metres:
            what lies on the ground is the skin, not the bone.
    """

    name: str
    parent: str
    children: tuple[str, ...]
    joint: str
    upper_body: bool = True
    radius: float = 0.05


#: The CARLA walker bones a motion drives, parents first, and the SOMA joint
#: each follows.  The hips are not turned: the walker stands and faces where
#: CARLA puts it (they are only lowered with the body, WalkerRetarget.lift).
CARLA_BONES: tuple[CarlaBone, ...] = (
    CarlaBone(
        "crl_spine__C", "crl_hips__C", ("crl_spine01__C",), "Spine1", radius=0.12
    ),
    CarlaBone("crl_spine01__C", "crl_spine__C", ("crl_neck__C",), "Chest", radius=0.12),
    CarlaBone("crl_neck__C", "crl_spine01__C", ("crl_Head__C",), "Neck1", radius=0.09),
    CarlaBone("crl_shoulder__L", "crl_spine01__C", ("crl_arm__L",), "LeftShoulder"),
    CarlaBone("crl_arm__L", "crl_shoulder__L", ("crl_foreArm__L",), "LeftArm"),
    CarlaBone(
        "crl_foreArm__L", "crl_arm__L", ("crl_hand__L",), "LeftForeArm", radius=0.04
    ),
    CarlaBone(
        "crl_hand__L",
        "crl_foreArm__L",
        ("crl_handMiddle__L", "crl_handMiddle01__L", "crl_handIndex__L"),
        "LeftHand",
        radius=0.03,
    ),
    CarlaBone("crl_shoulder__R", "crl_spine01__C", ("crl_arm__R",), "RightShoulder"),
    CarlaBone("crl_arm__R", "crl_shoulder__R", ("crl_foreArm__R",), "RightArm"),
    CarlaBone(
        "crl_foreArm__R", "crl_arm__R", ("crl_hand__R",), "RightForeArm", radius=0.04
    ),
    CarlaBone(
        "crl_hand__R",
        "crl_foreArm__R",
        ("crl_handMiddle__R", "crl_handMiddle01__R", "crl_handIndex__R"),
        "RightHand",
        radius=0.03,
    ),
    CarlaBone("crl_thigh__L", "crl_hips__C", ("crl_leg__L",), "LeftLeg", False, 0.08),
    CarlaBone("crl_leg__L", "crl_thigh__L", ("crl_foot__L",), "LeftShin", False),
    CarlaBone("crl_foot__L", "crl_leg__L", ("crl_toe__L",), "LeftFoot", False, 0.03),
    CarlaBone("crl_thigh__R", "crl_hips__C", ("crl_leg__R",), "RightLeg", False, 0.08),
    CarlaBone("crl_leg__R", "crl_thigh__R", ("crl_foot__R",), "RightShin", False),
    CarlaBone("crl_foot__R", "crl_leg__R", ("crl_toe__R",), "RightFoot", False, 0.03),
)
