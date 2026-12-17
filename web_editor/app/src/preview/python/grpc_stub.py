"""TEMPORARY: the part of grpcio's Python API the in-process driver channel uses.

grpcio has no Pyodide build.  The preview reaches the STL driver directly
(``driver.transport=direct``: carla_driver_interface's ``InProcessChannel``),
through no socket and no gRPC runtime, but the modules on that path import
``grpc`` all the same, for the base classes, ``StatusCode``, ``RpcError`` and
the generated stubs' helpers: carla-driver-interface 2.9.0's ``service``,
``inprocess`` and ``contract`` modules (only its ``protocol`` module imports
without grpcio), and the framework's own ``driver/egodriver_client.py``.
The worker installs this module as ``grpc`` only when no ``grpc`` is
importable (boot.py).  Remove it once those modules import without grpcio.

Nothing here talks to a network: ``insecure_channel`` and ``server`` raise.
"""

from __future__ import annotations

import collections
import enum
from typing import Any, Callable, Optional

__version__ = "0.0.0+acs-preview-stub"


class StatusCode(enum.Enum):
    OK = (0, "ok")
    CANCELLED = (1, "cancelled")
    UNKNOWN = (2, "unknown")
    INVALID_ARGUMENT = (3, "invalid argument")
    DEADLINE_EXCEEDED = (4, "deadline exceeded")
    NOT_FOUND = (5, "not found")
    ALREADY_EXISTS = (6, "already exists")
    PERMISSION_DENIED = (7, "permission denied")
    RESOURCE_EXHAUSTED = (8, "resource exhausted")
    FAILED_PRECONDITION = (9, "failed precondition")
    ABORTED = (10, "aborted")
    OUT_OF_RANGE = (11, "out of range")
    UNIMPLEMENTED = (12, "unimplemented")
    INTERNAL = (13, "internal")
    UNAVAILABLE = (14, "unavailable")
    DATA_LOSS = (15, "data loss")
    UNAUTHENTICATED = (16, "unauthenticated")


class ChannelConnectivity(enum.Enum):
    IDLE = (0, "idle")
    CONNECTING = (1, "connecting")
    READY = (2, "ready")
    TRANSIENT_FAILURE = (3, "transient failure")
    SHUTDOWN = (4, "shutdown")


class Compression(enum.IntEnum):
    NoCompression = 0
    Deflate = 1
    Gzip = 2


class RpcError(Exception):
    pass


class RpcContext:
    pass


class Call(RpcContext):
    pass


class Future:
    pass


class Channel:
    pass


class Server:
    pass


class ServicerContext(RpcContext):
    pass


class UnaryUnaryMultiCallable:
    pass


class CallCredentials:
    pass


class ChannelCredentials:
    pass


class Status:
    pass


class HandlerCallDetails:
    pass


class GenericRpcHandler:
    pass


class ServiceRpcHandler(GenericRpcHandler):
    pass


class RpcMethodHandler:
    pass


class _RpcMethodHandler(
    collections.namedtuple(
        "_RpcMethodHandler",
        (
            "request_streaming",
            "response_streaming",
            "request_deserializer",
            "response_serializer",
            "unary_unary",
            "unary_stream",
            "stream_unary",
            "stream_stream",
        ),
    ),
    RpcMethodHandler,
):
    pass


def unary_unary_rpc_method_handler(
    behavior: Callable[..., Any],
    request_deserializer: Optional[Callable[[bytes], Any]] = None,
    response_serializer: Optional[Callable[[Any], bytes]] = None,
) -> RpcMethodHandler:
    return _RpcMethodHandler(
        False,
        False,
        request_deserializer,
        response_serializer,
        behavior,
        None,
        None,
        None,
    )


class _GenericHandler(ServiceRpcHandler):
    def __init__(self, service: str, handlers: dict[str, RpcMethodHandler]) -> None:
        self._name = service
        self._methods = {f"/{service}/{name}": h for name, h in handlers.items()}

    def service_name(self) -> str:
        return self._name

    def service(self, details: Any) -> Optional[RpcMethodHandler]:
        return self._methods.get(details.method)


def method_handlers_generic_handler(
    service: str, method_handlers: dict[str, RpcMethodHandler]
) -> GenericRpcHandler:
    return _GenericHandler(service, method_handlers)


def _no_network(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError(
        "grpc is a stub here (the Scenario Editor's preview): only the "
        "in-process driver channel works"
    )


insecure_channel = _no_network
secure_channel = _no_network
server = _no_network


class _Experimental:
    def __getattr__(self, name: str) -> Any:
        return _no_network


experimental = _Experimental()
