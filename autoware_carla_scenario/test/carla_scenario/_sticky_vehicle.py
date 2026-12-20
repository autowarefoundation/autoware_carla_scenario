"""A fake vehicle that treats its controls as CARLA's client and server do.

A ``MagicMock`` actor records every ``apply_control`` call, so a test on it
cannot tell a control CARLA would never receive from one it would.  This fake
models the two behaviours that decide it (#3868):

- the client's cached control: a ``VehicleControl`` equal to the last one sent
  through the same actor handle is not sent (a fresh handle holds the default
  control), and ``apply_ackermann_control`` leaves that cache as it is;
- the server's Ackermann flag: an Ackermann control turns CARLA's Ackermann
  controller on, and only a vehicle control that arrives turns it off.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple
from unittest.mock import MagicMock

ControlKey = Tuple[float, float, float, bool, bool, bool, int]


def control_key(control: Any) -> ControlKey:
    """What the client compares two vehicle controls by."""
    return (
        float(control.throttle),
        float(control.steer),
        float(control.brake),
        bool(control.hand_brake),
        bool(control.reverse),
        bool(control.manual_gear_shift),
        int(control.gear),
    )


#: The control a handle that has sent nothing holds.
DEFAULT_CONTROL: ControlKey = (0.0, 0.0, 0.0, False, False, False, 0)


class StickyControlVehicle:
    """One actor handle and the server-side vehicle behind it."""

    def __init__(self) -> None:
        #: The client's cached control: the last one sent through this handle.
        self.client_control: ControlKey = DEFAULT_CONTROL
        #: Whether the server's Ackermann controller drives the vehicle.
        self.ackermann_active = False
        #: The last vehicle control the server received, if any.
        self.server_control: Optional[ControlKey] = None
        #: The vehicle controls the client dropped as unchanged.
        self.dropped: List[ControlKey] = []

    def apply_control(self, control: Any) -> None:
        key = control_key(control)
        if key == self.client_control:
            self.dropped.append(key)
            return
        self.client_control = key
        self.server_control = key
        self.ackermann_active = False

    def apply_ackermann_control(self, control: Any) -> None:
        self.ackermann_active = True

    def braking(self) -> bool:
        """Whether the server holds the vehicle on a full brake."""
        return (
            not self.ackermann_active
            and self.server_control is not None
            and self.server_control[2] == 1.0
        )

    def attach(self, actor: MagicMock) -> "StickyControlVehicle":
        """Route *actor*'s controls through this fake; returns the fake."""
        actor.apply_control.side_effect = self.apply_control
        actor.apply_ackermann_control.side_effect = self.apply_ackermann_control
        return self
