"""Spike stub: `import typesafe_carla.carla as carla` succeeds; value types hold
their fields, everything else (Client, World, ...) raises when constructed."""


class _Meta(type):
    # A stub class also stands in for an enum member: an int, flags combine.
    def __index__(cls):
        return sum(map(ord, cls.__name__)) & 0x7FFF

    __int__ = __index__

    def __or__(cls, other):
        return int(cls) | int(other)

    __ror__ = __or__

    def __and__(cls, other):
        return int(cls) & int(other)

    __rand__ = __and__

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        sub = _Meta(name, (_Stub,), {})
        setattr(cls, name, sub)
        return sub


class _Stub(metaclass=_Meta):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(f"typesafe_carla stub: {type(self).__name__}")


class _Value(metaclass=_Meta):
    _fields: tuple = ()

    def __init__(self, *args, **kwargs):
        for f, a in zip(self._fields, args):
            setattr(self, f, a)
        for f in self._fields[len(args) :]:
            setattr(self, f, kwargs.pop(f, self._default(f)))
        for k, v in kwargs.items():
            setattr(self, k, v)

    def _default(self, f):
        return 0.0

    def __repr__(self):
        return (
            f"{type(self).__name__}("
            + ", ".join(f"{f}={getattr(self, f)!r}" for f in self._fields)
            + ")"
        )


class Vector3D(_Value):
    _fields = ("x", "y", "z")


class Location(Vector3D):
    def distance(self, other):
        return (
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        ) ** 0.5


class Rotation(_Value):
    _fields = ("pitch", "yaw", "roll")


class Transform(_Value):
    _fields = ("location", "rotation")

    def _default(self, f):
        return Location() if f == "location" else Rotation()


class Vector2D(_Value):
    _fields = ("x", "y")


class Color(_Value):
    _fields = ("r", "g", "b", "a")


class VehicleControl(_Value):
    _fields = (
        "throttle",
        "steer",
        "brake",
        "hand_brake",
        "reverse",
        "manual_gear_shift",
        "gear",
    )


class WalkerControl(_Value):
    _fields = ("direction", "speed", "jump")


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    cls = _Meta(name, (_Stub,), {"__module__": __name__})
    globals()[name] = cls
    return cls
