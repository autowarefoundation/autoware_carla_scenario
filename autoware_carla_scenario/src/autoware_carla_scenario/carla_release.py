"""The CARLA release the framework targets, and the client build that speaks to it.

The framework targets CARLA 1.0 (Unreal Engine 5.8): ``scenario-setup``
installs it (:data:`~autoware_carla_scenario.carla_install.RELEASE_URL`) and
the client speaks its RPC.

typesafe_carla's wheel carries one LibCarla per CARLA branch it supports
(``ue5-dev``, ``ue58-dev``, ``1.0``), picked when ``typesafe_carla.carla`` is
first imported, by ``TYPESAFE_CARLA_CARLA_REF``; unset, it is ``ue5-dev``, a
client for CARLA 0.10. The RPC messages differ between the branches (CARLA 1.0's
``EpisodeSettings`` has fields 0.10's has not), so a client of the wrong branch
fails on the first such call -- ``World.apply_settings``, which every run makes
-- with a msgpack error that names neither. :func:`select_default_client`
makes the 1.0 client the default before anything imports typesafe_carla (the
package's ``__init__`` calls it), and :func:`client_server_mismatch` turns a
client of another branch than the server's into an error that says what to
set, checked as soon as a server is reached
(:meth:`~autoware_carla_scenario.server.CarlaServerManager.start`).

Another server wants its own client, chosen in the environment of the process
that imports the framework (a ``.env`` file is read too late: the client is
loaded by then)::

    TYPESAFE_CARLA_CARLA_REF=ue58-dev scenario ...  # CARLA's nightly (scenario-setup --nightly)
    TYPESAFE_CARLA_CARLA_REF=ue5-dev scenario ...   # a CARLA 0.10 / ue5-dev server

mini-carla (``server.backend: mini_carla``, docs/mini_carla.md) speaks
ue58-dev's RPC and lays out its world snapshots as its ``--carla-ref``
(default ``TYPESAFE_CARLA_CARLA_REF``) says; the one a run starts inherits the
run's variable (ue58-dev), whose snapshots the 1.0 client cannot read, so a
run on it needs :data:`MINI_CARLA_CLIENT_REF`, which ``scenario`` selects
itself (:func:`client_ref_for_backend`), and so does a SLURM or Flyte batch's
task (:func:`batch_client_ref`).
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "CARLA_REF_ENV",
    "CARLA_RELEASE",
    "DEFAULT_CARLA_REF",
    "MINI_CARLA_CLIENT_REF",
    "MINI_CARLA_VERSION_TAG",
    "backend_client_problem",
    "batch_client_ref",
    "body_linear_damping_per_s",
    "client_ref_for_backend",
    "client_server_mismatch",
    "default_max_steer_angle_deg",
    "default_steer_exponent",
    "installed_library",
    "note_server_version",
    "select_client",
    "select_default_client",
    "server_family",
    "server_is_mini_carla",
    "version_family",
    "walker_max_speed_mps",
    "walker_speed_scale",
]

CARLA_RELEASE = "1.0"
"""The CARLA release the framework targets."""

CARLA_REF_ENV = "TYPESAFE_CARLA_CARLA_REF"
"""The variable typesafe_carla picks its LibCarla (CARLA branch) by."""

CARLA_LIB_ENV = "TYPESAFE_CARLA_LIB"
"""The variable naming the LibCarla shim typesafe_carla loads.  Importing
``typesafe_carla.carla`` sets it to the library of its installation it
loaded, so a process started from this one with another :data:`CARLA_REF_ENV`
would load the same library again unless it is taken out
(:func:`select_client`)."""

DEFAULT_CARLA_REF = "1.0"
"""The LibCarla the framework's client uses unless :data:`CARLA_REF_ENV` says
otherwise: the CARLA 1.0 release's."""

MINI_CARLA_CLIENT_REF = "ue58-dev"
"""The LibCarla a run on mini-carla needs: the simulator speaks ue58-dev's
RPC and lays out its world snapshot as its ``--carla-ref`` says, which for the
mini-carla a run starts is this one (it inherits the run's
``TYPESAFE_CARLA_CARLA_REF``).  ue58-dev's snapshot leaves the static actors
out (typesafe_carla 0.9's ``World.get_static_actors``); the 1.0 client, cut
before that change, waits for a world it cannot read and times out."""

#: The client to name for each server family, in :func:`client_server_mismatch`.
_REF_FOR_FAMILY = {
    "1": "1.0 (or ue58-dev for CARLA's nightly)",
    "0.10": "ue5-dev",
}


def select_default_client() -> None:
    """Make the CARLA 1.0 client typesafe_carla's default, unless one is chosen.

    Takes effect only before ``typesafe_carla.carla`` is first imported in the
    process; it is set in the environment, so every child process (a SLURM
    worker, a build of typesafe_carla's CPython package) inherits it.  An
    empty or blank value counts as unset (#2778): typesafe_carla would read it
    as its own default, ``ue5-dev``.
    """
    if not os.environ.get(CARLA_REF_ENV, "").strip():
        os.environ[CARLA_REF_ENV] = DEFAULT_CARLA_REF


def client_ref_for_backend(backend: str) -> Optional[str]:
    """The client (:data:`CARLA_REF_ENV`) the simulator *backend* needs, or
    ``None`` for the one the environment selects (CARLA's).

    ``in_process`` needs none: its simulator is part of the typesafe_carla
    build loaded in this interpreter, which speaks to it whatever its ref,
    and a process there (Pyodide) cannot be started again with another.
    """
    if backend == "mini_carla":
        return MINI_CARLA_CLIENT_REF
    return None


def installed_library(path: str) -> bool:
    """Whether *path* is one of the LibCarla libraries the installed
    typesafe_carla ships (``typesafe_carla/_native``), rather than a build of
    the user's own."""
    spec = importlib.util.find_spec("typesafe_carla")
    if spec is None or spec.origin is None:
        return False
    native = (Path(spec.origin).parent / "_native").resolve()
    return Path(path).resolve().is_relative_to(native)


def select_client(ref: str, environ: Optional[MutableMapping[str, str]] = None) -> None:
    """Select the client *ref* (:data:`CARLA_REF_ENV`) in *environ*
    (``os.environ``), for typesafe_carla's first import in this process and
    for every process started from it.

    :data:`CARLA_LIB_ENV` is taken out when it names a library of the
    installed typesafe_carla: importing ``typesafe_carla.carla`` sets it to
    the one it loaded, which would win over *ref*.  One of the user's own
    builds is kept.
    """
    env = os.environ if environ is None else environ
    env[CARLA_REF_ENV] = ref
    library = env.get(CARLA_LIB_ENV)
    if library is not None and installed_library(library):
        del env[CARLA_LIB_ENV]


def batch_client_ref(
    cases: Iterable[Any], launcher_env: Optional[Mapping[str, Any]] = None
) -> Optional[str]:
    """The client a task of a batch (a SLURM or Flyte task, ``slurm.worker``)
    selects for its *cases* (the manifest's, each with its resolved
    ``config``), or ``None`` to keep the one its environment selects.

    The one their ``server.backend`` needs (:func:`client_ref_for_backend`),
    when they all need the same one: ``scenario`` selects it itself for the
    process it runs in (#3864), but a task starts in the environment its
    scheduler gives it, which with ``launcher.remote_cwd`` or Flyte holds
    none of the submitting shell's.  ``None`` when the cases need none
    (CARLA), different ones, none is known (a case without a resolved
    config says nothing), or *launcher_env* (``launcher.env``, which the
    job script exports) sets :data:`CARLA_REF_ENV` itself: what the user
    chose wins, and the server manager says if it cannot work.
    """
    if launcher_env is not None and CARLA_REF_ENV in launcher_env:
        return None
    refs: set[Optional[str]] = set()
    for case in cases:
        config = case.get("config") if isinstance(case, Mapping) else None
        if not isinstance(config, Mapping):
            continue  # No resolved config: its backend is not known.
        server = config.get("server")
        backend = server.get("backend") if isinstance(server, Mapping) else None
        refs.add(client_ref_for_backend(backend) if isinstance(backend, str) else None)
    if len(refs) != 1:
        return None
    return refs.pop()


def backend_client_problem(backend: str) -> Optional[str]:
    """Say what is wrong when the client selected cannot speak to *backend*.

    ``None`` when it can: any client for CARLA (the version check on the
    server reached says more), :data:`MINI_CARLA_CLIENT_REF` for mini-carla.
    """
    wanted = client_ref_for_backend(backend)
    selected = os.environ.get(CARLA_REF_ENV, "").strip()
    if wanted is None or selected == wanted:
        return None
    return (
        f"server.backend={backend} speaks LibCarla {wanted}'s RPC, but the client "
        f"selected is {CARLA_REF_ENV}={selected or 'ue5-dev'}: it would time out "
        "waiting for the simulator's world. `scenario` and a SLURM or Flyte "
        "batch's tasks select it themselves; "
        f"elsewhere set {CARLA_REF_ENV}={wanted} in the environment before "
        "anything imports typesafe_carla."
    )


def version_family(version: str) -> str:
    """The CARLA branch family a ``carla::version()`` string belongs to.

    ``"1"`` for CARLA 1.x (``1.0``; a nightly or source build reports its
    commit too, ``1.0-82c52a7c2``), ``"0.10"`` for 0.10 and its ``ue5-dev``
    builds (``0.10.0``, ``0.10.0-185-g0a5ce0d5b``). Clients and servers of one
    family speak the same RPC.
    """
    head = version.strip().split("-", 1)[0]
    parts = head.split(".")
    if parts[0] == "0" and len(parts) > 1:
        return f"0.{parts[1]}"
    return parts[0]


def server_family() -> str:
    """The family (:func:`version_family`) of the server the runs speak to.

    Read off the client selected (:data:`CARLA_REF_ENV`, unset meaning
    typesafe_carla's ``ue5-dev``): :func:`client_server_mismatch` refuses a
    server of another family once one is reached, so the client's family is
    the server's. ``"0.10"`` for ``ue5-dev`` and ``0.*`` refs, ``"1"`` for
    any other (``1.0``, ``ue58-dev``, a newer branch or a commit).
    """
    ref = os.environ.get(CARLA_REF_ENV, "") or "ue5-dev"
    if ref == "ue5-dev" or ref.startswith("0."):
        return "0.10"
    return "1"


MINI_CARLA_VERSION_TAG = "mini-carla"
"""What mini-carla's ``Client.get_server_version()`` carries
(``1.0.0-mini-carla``): it speaks a CARLA branch's RPC, so its family
(:func:`server_family`) cannot tell it from that CARLA."""

#: The ``carla::version()`` of the server last reached (:func:`note_server_version`).
_server_version: Optional[str] = None


def note_server_version(version: Optional[str]) -> None:
    """Record the ``Client.get_server_version()`` of the server the runs speak
    to (the server manager's version check), for :func:`server_is_mini_carla`;
    ``None`` forgets it."""
    global _server_version  # noqa: PLW0603 - one server per process at a time
    _server_version = version


def server_is_mini_carla(*, default: bool = False) -> bool:
    """Whether the server last reached (:func:`note_server_version`) is
    mini-carla, whose vehicles steer by their own wheels' ``max_steer_angle``
    and ``steering_curve`` rather than by :func:`default_max_steer_angle_deg`
    (``TrajectoryFollower.follow_steering``).  Use *default* until a server is identified."""
    version = _server_version
    return default if version is None else MINI_CARLA_VERSION_TAG in version


# What the vehicles and walkers of each family do with the controls they are
# given, measured on the Lincoln MKZ and walker.pedestrian.0001 in
# Town10HD_Opt (blackwell2, 2026-11-24; CARLA 0.10's first on 2026-10-04):
#
#   steer 0.1 / 0.2 / 0.3 / 0.5 at 4.8 m/s turns the front wheels
#     CARLA 0.10:  0.54 / 2.13 / 4.79 / 13.0 deg (bicycle-equivalent;
#                  56 * steer**2, whatever max_steer_angle the wheels report)
#     CARLA 1.0:   5.45 / 10.8 / 16.2 / 26.9 deg (53-54 * steer, linear;
#                  51.8-52.2 at 8.6 m/s)
#   WalkerControl speed 2 / 20 / 40 walks the walker at
#     CARLA 0.10:  0.098 / 0.977 / 1.95 m/s (speed / 20.5, at most 2 m/s)
#     CARLA 1.0:   2.0 / 20.0 / 0 m/s (the speed given)
#
# The throttle that pulls a standing MKZ away is the same on both (0.245).
_STEER_EXPONENT = {"0.10": 2.0, "1": 1.0}
_MAX_STEER_ANGLE_DEG = {"0.10": 56.0, "1": 53.0}
_WALKER_SPEED_SCALE = {"0.10": 20.5, "1": 1.0}
_WALKER_MAX_SPEED_MPS = {"0.10": 2.0, "1": 10.0}
# The linear damping of a vehicle's body, per second, besides its wheels and the air
# (utils/powertrain.py).  CARLA 0.10: none.  An MKZ coasting in first slows
# 8.33 -> 7.83 m/s over a second, which engine braking and drag alone account for.
# CARLA 1.0: UE's default for a rigid body (FBodyInstance::LinearDamping), 0.01.
# mini-carla models that term, fitted to CARLA 1.0's step responses of the
# mini.cooper, niro, ninja and omafiets.  Braked there by a model without it, a
# mini.cooper slowed 2.55 m/s² for 2.45 asked at 9.8 m/s; with it, 2.449.
_BODY_LINEAR_DAMPING_PER_S = {"0.10": 0.0, "1": 0.01}


def default_steer_exponent() -> float:
    """How the server's vehicles turn the wheels for a ``[-1, 1]`` steer:
    ``angle = max_steer_angle * |steer| ** exponent`` (``ControlConfig``'s
    default): 2 on CARLA 0.10, 1 (linear) on CARLA 1.0."""
    return _STEER_EXPONENT[server_family()]


def default_max_steer_angle_deg() -> float:
    """The wheel angle at full steer in the server's steering response
    (``ControlConfig``'s default): 56 degrees on CARLA 0.10, 53 on 1.0."""
    return _MAX_STEER_ANGLE_DEG[server_family()]


def body_linear_damping_per_s() -> float:
    """The linear damping of the server's vehicle bodies, per second: their
    deceleration per m/s of speed besides wheels and air.  None on CARLA 0.10,
    UE's default of 0.01 on CARLA 1.0 (and mini-carla)."""
    return _BODY_LINEAR_DAMPING_PER_S[server_family()]


def walker_speed_scale() -> float:
    """The ``WalkerControl`` speed per m/s a walker walks on the server:
    20.5 on CARLA 0.10, 1 on CARLA 1.0."""
    return _WALKER_SPEED_SCALE[server_family()]


def walker_max_speed_mps() -> float:
    """The fastest a walker is walked on the server, in m/s: 2 on CARLA 0.10,
    which walks none faster; 10 on CARLA 1.0, a running person."""
    return _WALKER_MAX_SPEED_MPS[server_family()]


def client_server_mismatch(client: str, server: str) -> Optional[str]:
    """Say what is wrong when *client* and *server* speak different RPC.

    Both are ``carla::version()`` strings (``Client.get_client_version()``,
    ``Client.get_server_version()``). Returns ``None`` when they are of one
    family (:func:`version_family`), else a message naming the client to
    select with :data:`CARLA_REF_ENV`.
    """
    client_family = version_family(client)
    server_family = version_family(server)
    if client_family == server_family:
        return None
    selected = os.environ.get(CARLA_REF_ENV) or "ue5-dev (typesafe_carla's default)"
    wanted = _REF_FOR_FAMILY.get(server_family)
    advice = (
        f"set {CARLA_REF_ENV}={wanted} in the environment that runs the scenarios"
        if wanted is not None
        else f"set {CARLA_REF_ENV} to the CARLA branch the server was built from"
    )
    return (
        f"The CARLA server is version {server}, but the client "
        f"({CARLA_REF_ENV}={selected}) is built from CARLA {client}: their RPC "
        f"messages differ, so the run would fail on its first world settings. "
        f"The framework targets CARLA {CARLA_RELEASE} (scenario-setup installs it); "
        f"for this server, {advice}."
    )
