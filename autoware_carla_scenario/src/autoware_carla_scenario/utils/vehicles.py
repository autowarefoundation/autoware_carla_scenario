"""Vehicle-wide helpers that read nothing but the world they are handed."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Collection, List, Optional, Tuple, cast

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "EMERGENCY_BLUEPRINT_WORDS",
    "EMERGENCY_SPECIAL_TYPE",
    "LIGHT_SETTINGS",
    "apply_control_after_ackermann",
    "apply_physics_control",
    "as_vehicle",
    "hold_vehicles_still",
    "is_emergency_vehicle_type",
    "release_latched_vehicles",
    "release_vehicle",
    "set_siren_lights",
    "set_vehicle_lights",
    "traffic_manager_light_bits",
    "traffic_manager_transient_bits",
    "vehicle_light_bits",
    "wheel_unit_scale",
    "with_light",
    "with_siren_lights",
    "with_vehicle_lights",
]

#: The ``special_type`` CARLA 0.9 gives an emergency vehicle's blueprint (a
#: police car's, an ambulance's, a fire engine's), whatever its ``base_type``.
EMERGENCY_SPECIAL_TYPE: str = "emergency"
#: What an emergency vehicle's blueprint id holds, for CARLA 0.10, which gives
#: none a ``special_type`` (``entity.fit.FIT_EXCLUDED`` leaves the same out).
EMERGENCY_BLUEPRINT_WORDS: tuple[str, ...] = ("firetruck", "ambulance", "cop", "police")


#: The keys CARLA 0.10's server puts in front of every steering curve it
#: stores, as ``(speed, factor)``, and of every torque curve, as ``(rpm,
#: torque)``: ``get_physics_control()`` hands them back with the curve, and
#: ``apply_physics_control()`` puts them in front of whatever curve it is given,
#: so a physics control read and applied unchanged has them twice.  Measured on
#: every vehicle blueprint of a CARLA 0.10 (UE5) server, with typesafe_carla's
#: client and with CARLA's own: a read-and-apply drops the MKZ's steering to
#: two thirds (steer 0.4 at 4 m/s: an 8.8 degree wheel angle becomes 5.9),
#: and the same read-and-apply with these keys taken off first changes nothing.
CARLA_STEERING_CURVE_LEAD: Tuple[Tuple[float, float], ...] = ((0.0, 1.0), (10.0, 0.5))
CARLA_TORQUE_CURVE_LEAD: Tuple[Tuple[float, float], ...] = (
    (0.0, 500.0),
    (5000.0, 500.0),
)

#: The scales a wheel's reported position is tried at, in turn, to bring it
#: into metres: the world metres of CARLA 1.0 and mini_carla, then CARLA
#: 0.9.x's world centimetres.
WHEEL_UNIT_SCALES: Tuple[float, float] = (1.0, 0.01)
#: How far (m) ahead of or behind its actor's origin a wheel may sit, and how
#: far above or below it: a wheel read in the wrong unit lands tens of metres
#: (or kilometres) off the car on at least one axis.
MAX_WHEEL_FORWARD_M: float = 5.0
MAX_WHEEL_HEIGHT_M: float = 3.0
#: The half width (m) a wheel's lateral bound is taken from (twice it) when
#: the actor's box gives none.
DEFAULT_HALF_WIDTH_M: float = 1.25


def wheel_unit_scale(
    points: List[Tuple[float, float, float]],
    origin: Tuple[float, float, float],
    yaw_deg: float,
    half_width_m: float,
) -> Optional[float]:
    """The scale that brings the wheel *points* CARLA reports (world
    coordinates, in an unknown unit) into metres, or ``None`` when none does.

    Each of :data:`WHEEL_UNIT_SCALES` is tried in turn (metres, then
    centimetres), and the first is taken under which every point lies where a
    wheel can, in the frame of the actor at *origin* (world metres) heading
    *yaw_deg*: within :data:`MAX_WHEEL_FORWARD_M` ahead or behind, within
    twice *half_width_m* (the box's ``extent.y``; :data:`DEFAULT_HALF_WIDTH_M`
    when it is not a positive number) to either side, and within
    :data:`MAX_WHEEL_HEIGHT_M` above or below.  Checking the whole position of
    every wheel, not only their mean forward offset, keeps a centimetre
    reading from passing as metres where the car's position along its heading
    is about 1.5 m from the world origin (#3043): there its wheels, read as
    metres, still land a plausible distance ahead or behind, but not beside it
    or at its height.
    """
    half_width = DEFAULT_HALF_WIDTH_M
    if math.isfinite(half_width_m) and half_width_m > 0.0:
        half_width = half_width_m
    yaw = math.radians(yaw_deg)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    for scale in WHEEL_UNIT_SCALES:
        plausible = len(points) > 0
        for point in points:
            dx = point[0] * scale - origin[0]
            dy = point[1] * scale - origin[1]
            dz = point[2] * scale - origin[2]
            # CARLA's frame is left-handed: forward is (cos, sin), right is
            # (-sin, cos).  NaN compares false and so is never plausible.
            forward = dx * cos_yaw + dy * sin_yaw
            lateral = dy * cos_yaw - dx * sin_yaw
            if not (
                abs(forward) <= MAX_WHEEL_FORWARD_M
                and abs(lateral) <= 2.0 * half_width
                and abs(dz) <= MAX_WHEEL_HEIGHT_M
            ):
                plausible = False
        if plausible:
            return scale
    return None


def is_emergency_vehicle_type(type_id: str, special_type: str) -> bool:
    """Whether the vehicle blueprint *type_id*, of ``special_type``
    *special_type* (empty when it has none), is an emergency vehicle's: its
    special type says so, or, with none, its id does."""
    if special_type:
        return special_type.lower() == EMERGENCY_SPECIAL_TYPE
    lowered = type_id.lower()
    for word in EMERGENCY_BLUEPRINT_WORDS:
        if word in lowered:
            return True
    return False


def as_vehicle(actor: "carla.Actor") -> "carla.Vehicle":
    """*actor* as the vehicle a control, a light state or a physics control is
    read from and applied to.

    That is *actor* itself, which typesafe_carla's Python API takes as it is;
    the cast only tells the type checker so.
    """
    return cast("carla.Vehicle", actor)


def _siren_bit() -> int:
    """CARLA's ``VehicleLightState.Special1``: the light bar (the beacons) of
    an emergency vehicle's blueprint -- a police car's, an ambulance's, a fire
    engine's.  A vehicle without one shows nothing for it."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return int(carla.VehicleLightState.Special1)


def with_siren_lights(light_state: int, on: bool) -> int:
    """*light_state* with its siren lights (:func:`_siren_bit`) *on* or off,
    every other bit kept."""
    bit = _siren_bit()
    if on:
        return light_state | bit
    return light_state & ~bit


def set_siren_lights(actor: "carla.Actor", on: bool) -> None:
    """Switch vehicle *actor*'s siren lights *on* or off, its other lights
    (the turn indicators, the brake lights, ...) as they are."""
    vehicle = as_vehicle(actor)
    state = int(vehicle.get_light_state())
    lit = with_siren_lights(state, on)
    if lit != state:
        vehicle.set_light_state(lit)


#: What each of a vehicle's lights is set to by
#: :func:`with_vehicle_lights`: left as it is, switched on, or switched off.
LIGHT_SETTINGS: tuple[str, ...] = ("unchanged", "on", "off")


def vehicle_light_bits() -> tuple[int, int, int, int]:
    """CARLA's ``(LowBeam, HighBeam, Position, Fog)`` light bits.

    CARLA has one fog light bit, for the front and the rear fog lights
    together; a blueprint lights whichever it has.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return (
        int(carla.VehicleLightState.LowBeam),
        int(carla.VehicleLightState.HighBeam),
        int(carla.VehicleLightState.Position),
        int(carla.VehicleLightState.Fog),
    )


def traffic_manager_light_bits() -> int:
    """The bits of CARLA's light state a TrafficManager that manages a
    vehicle's lights (``TrafficManager.update_vehicle_lights``) writes every
    tick: the lights it switches with the weather and the time of day, the
    brake lights and the turn indicators (LibCarla's ``VehicleLightStage``).
    It leaves the rest -- the siren lights, the interior, ``Reverse`` -- as
    they are."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    bits = 0
    for light in (
        carla.VehicleLightState.Position,
        carla.VehicleLightState.LowBeam,
        # Not known for certain to be written by the TrafficManager: kept, so
        # an action switching the high beams still takes the lights rather
        # than risk having them put back.
        carla.VehicleLightState.HighBeam,
        carla.VehicleLightState.Fog,
        carla.VehicleLightState.Brake,
        carla.VehicleLightState.LeftBlinker,
        carla.VehicleLightState.RightBlinker,
    ):
        bits |= int(light)
    return bits


def traffic_manager_transient_bits() -> int:
    """The bits of :func:`traffic_manager_light_bits` that only show what a
    vehicle does that moment -- the brake lights and the turn indicators: a
    TrafficManager that stops switching a vehicle's lights leaves them as they
    were, so they are switched off then, where the lights it switches with
    the weather and the time of day are kept."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return (
        int(carla.VehicleLightState.Brake)
        | int(carla.VehicleLightState.LeftBlinker)
        | int(carla.VehicleLightState.RightBlinker)
    )


def with_light(light_state: int, bit: int, setting: str) -> int:
    """*light_state* with the light *bit* as *setting* says
    (:data:`LIGHT_SETTINGS`): set for ``on``, cleared for ``off``, kept for
    ``unchanged``; every other bit kept.

    Raises:
        ValueError: *setting* is none of :data:`LIGHT_SETTINGS`.
    """
    if setting == "on":
        return light_state | bit
    if setting == "off":
        return light_state & ~bit
    if setting == "unchanged":
        return light_state
    raise ValueError(f"a light is one of {list(LIGHT_SETTINGS)}, got {setting!r}")


def with_vehicle_lights(
    light_state: int,
    low_beam: str = "unchanged",
    high_beam: str = "unchanged",
    position: str = "unchanged",
    fog: str = "unchanged",
) -> int:
    """*light_state* with its low beams, high beams, position lights and fog
    lights as each says (:func:`with_light`), every other bit -- the turn
    indicators, the brake lights, the siren lights -- kept."""
    low_bit, high_bit, position_bit, fog_bit = vehicle_light_bits()
    lit = with_light(light_state, low_bit, low_beam)
    lit = with_light(lit, high_bit, high_beam)
    lit = with_light(lit, position_bit, position)
    return with_light(lit, fog_bit, fog)


def set_vehicle_lights(
    actor: "carla.Actor",
    low_beam: str = "unchanged",
    high_beam: str = "unchanged",
    position: str = "unchanged",
    fog: str = "unchanged",
) -> bool:
    """Switch vehicle *actor*'s beams, position and fog lights as
    :func:`with_vehicle_lights` does, its other lights as they are; return
    whether its light state changed.

    The bits stay set: nothing the framework runs rewrites a vehicle's whole
    light state -- the turn indicators (``utils.turn_indicator``, which an
    Autoware, ROS 2 or driver-policy ego sets every command) and the siren
    lights each change their own bits only.
    """
    vehicle = as_vehicle(actor)
    state = int(vehicle.get_light_state())
    lit = with_vehicle_lights(state, low_beam, high_beam, position, fog)
    if lit == state:
        return False
    vehicle.set_light_state(lit)
    return True


def hold_vehicles_still(world: "carla.World", spare: Collection[int] = ()) -> None:
    """Keep every vehicle stopped while the run is still being set up.

    The init phase has to advance simulation time -- an autonomy stack only
    localizes, routes and engages while the clock ticks, and its sensors only
    publish then -- but nothing should have moved before the run starts.  Two
    things would move otherwise: a car parked on a slope rolls, and an ego
    engages partway through the wait and drives off before the scenario has
    begun measuring anything.

    The hold is the brakes, not frozen physics: a stopped car with its handbrake
    on is a state the simulation and the stack both understand, while a vehicle
    with physics disabled reports poses no suspension has settled.  It is
    re-applied every tick because whatever drives the ego applies its own
    control every tick too.

    The vehicles ``spare`` names by actor id are left alone: ones the ego's
    entity is already moving (see
    :attr:`~autoware_carla_scenario.entity.ego.EgoVehicle.carried_actor_ids`).
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415 -- this helper is CARLA-side by definition

    stopped = carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True)
    for actor in world.get_actors().filter("vehicle.*"):
        if actor.id in spare:
            continue
        actor.apply_control(stopped)


def release_vehicle(actor: "carla.Actor", throttle: float = 0.0, gear: int = 1) -> None:
    """Take the init phase's brakes off one vehicle, at *throttle*.

    CARLA's client sends a vehicle control only when it differs from the last
    one sent through the same actor handle, and a handle that has sent nothing
    holds the default control -- which is exactly the released one.  The hold
    goes out through other handles (a fresh :meth:`World.get_actors` each tick),
    so a plain release from any handle is dropped and the brakes stay on.  This
    release names a gear (first by default), which an automatic gearbox
    ignores, so it differs from the default and is sent.  A release sent again
    through a handle that may have sent one already names another *gear*
    (:func:`release_latched_vehicles`), so it is not dropped as a repeat.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415 -- this helper is CARLA-side by definition

    actor.apply_control(
        carla.VehicleControl(
            throttle=float(throttle),
            brake=0.0,
            hand_brake=False,
            manual_gear_shift=False,
            gear=int(gear),
        )
    )


def release_latched_vehicles(world: "carla.World", attempt: int) -> List[int]:
    """Release again every vehicle whose handbrake is still on after a release.

    The init phase's release (:func:`release_vehicle`) is one vehicle control,
    applied before the next tick.  A vehicle that something else drives by
    Ackermann control -- an Autoware vehicle interface applying the stack's
    command at its own rate -- can come out of that tick with the handbrake
    still on, and CARLA's Ackermann controller never touches the handbrake, so
    nothing would ever take it off: the vehicle crawls at full throttle
    (autowarefoundation/autoware_carla_interface_v2#6).  Called once per tick while the brakes come
    off, this reads each vehicle's control as of the last tick and releases the
    ones still latched again.  *attempt* (1, 2, ...) picks the release's gear,
    second and first in turn, so a release sent through a handle that sent one
    the tick before is not dropped as a repeat.

    Returns the ids of the vehicles released again.
    """
    released: List[int] = []
    gear = 2 if attempt % 2 else 1
    for actor in world.get_actors().filter("vehicle.*"):
        try:
            latched = bool(as_vehicle(actor).get_control().hand_brake)
        except RuntimeError:  # destroyed since the list was read
            continue
        if latched:
            release_vehicle(actor, gear=gear)
            released.append(int(actor.id))
    return released


def apply_control_after_ackermann(
    actor: "carla.Actor", control: "carla.VehicleControl"
) -> None:
    """Apply *control* to a vehicle whose last command was an Ackermann one.

    CARLA's client sends a vehicle control only when it differs from the last
    one sent through the same actor handle (see :func:`release_vehicle`), and
    ``apply_ackermann_control`` does not update that cached control.  The
    server leaves its Ackermann controller only when a vehicle control
    arrives, so a control equal to the one sent before the Ackermann commands
    -- the same full brake, say -- would be dropped and the vehicle would keep
    tracking the last target speed.  *control* is therefore sent after one
    differing from it only in gear: whichever of the two the client drops, the
    second differs from what it sent last and is sent, and the server keeps
    the last one applied before its next tick.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415 -- this helper is CARLA-side by definition

    vehicle = as_vehicle(actor)
    gear = int(control.gear)
    vehicle.apply_control(
        carla.VehicleControl(
            throttle=control.throttle,
            steer=control.steer,
            brake=control.brake,
            hand_brake=control.hand_brake,
            reverse=control.reverse,
            manual_gear_shift=control.manual_gear_shift,
            gear=gear - 1 if gear > 0 else gear + 1,
        )
    )
    vehicle.apply_control(control)


def _without_lead(
    curve: List["carla.Vector2D"], lead: Tuple[Tuple[float, float], ...]
) -> List["carla.Vector2D"]:
    """*curve* without *lead*'s keys in front, when it starts with exactly
    those and holds more; otherwise *curve* as it is (a curve written fresh,
    or one from a server that does not add them)."""
    if len(curve) <= len(lead):
        return curve
    for point, (x, y) in zip(curve, lead):
        if abs(float(point.x) - x) > 1e-3 or abs(float(point.y) - y) > 1e-3:
            return curve
    return curve[len(lead) :]


def apply_physics_control(
    actor: "carla.Actor", physics: "carla.VehiclePhysicsControl"
) -> None:
    """Apply *physics* to *actor* as ``apply_physics_control()`` does, without
    the keys CARLA 0.10 adds in front of its steering and torque curves
    (:data:`CARLA_STEERING_CURVE_LEAD`, :data:`CARLA_TORQUE_CURVE_LEAD`), so a
    physics control read off a vehicle, changed and applied back leaves both
    curves as they were.  A curve that does not start with those keys -- one
    the caller set itself -- is applied as it is.
    """
    physics.steering_curve = _without_lead(
        list(physics.steering_curve), CARLA_STEERING_CURVE_LEAD
    )
    physics.torque_curve = _without_lead(
        list(physics.torque_curve), CARLA_TORQUE_CURVE_LEAD
    )
    as_vehicle(actor).apply_physics_control(physics)
