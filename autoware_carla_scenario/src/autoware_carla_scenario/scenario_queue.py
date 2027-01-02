"""Scenario queue bound to a CarlaServerManager."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Callable,
    Generator,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

from .scenario_runner import ScenarioRunner, _run_file_stem, check_max_tick_rate
from .conditions import ScenarioResult
from .failure import Failure, FailureCategory
from .constants import DEFAULT_TM_PORT, FIXED_DELTA_SECONDS
from .coordinate.map_manager import MapManager
from .coordinate.projection import missing_map_file
from .maps import capture_opendrive
from .maps.pack import MapPack
from .odd import OddCase, OddDefinition, resolve_odd
from .rerun import RerunConverter
from .run_outputs import RECORDING_SUFFIX, remove_run_outputs
from .number_settings import finite_number_setting
from .run_timeout import check_run_timeout
from .seed import check_whole_number
from .t4 import T4Recorder
from .t4_scene import T4SceneExporter
from .scenario_base import BaseScenario
from .server import (
    BACKEND_CARLA,
    BACKEND_IN_PROCESS,
    SERVED_MAP_BACKENDS,
    CarlaServerManager,
    _host_port,
    _unbracketed_host,
    check_backend,
)
from .traffic.base import TrafficBackend
from .traffic.config import TrafficParameters
from .world_reset import RESET_RELOAD, check_world_reset

from tqdm import tqdm

if TYPE_CHECKING:
    from .autoware_stack.launcher import AutowareLauncher
    from .prepare import BackendPreparer


logger = logging.getLogger(__name__)

#: How many steps a second of cooldown is waited in (:func:`_wait_with_progress`).
_COOLDOWN_STEPS_PER_SECOND = 10
#: The most steps a cooldown can be waited in: tqdm takes the ``len()`` of
#: their range, a C ``ssize_t``: ``sys.maxsize``, ``2**63 - 1`` on a 64-bit
#: host and ``2**31 - 1`` on a 32-bit one (Pyodide's wasm32, #3570).
_MAX_COOLDOWN_STEPS = sys.maxsize


def check_cooldown_seconds(key: str, seconds: float) -> None:
    """Refuse a cooldown of *seconds*, finite and not negative, that is too
    long to wait out in :func:`_wait_with_progress`'s 0.1 s steps.

    Above about 9.2e17 s (2.1e8 s, about 6.8 years, on a 32-bit host), the
    steps do not fit in a ``ssize_t``, and from
    about 1.8e307 s their count is not even finite: the wait raised a bare
    ``OverflowError`` before every case but the first, after CARLA started,
    rather than this ``ValueError`` before it.

    Raises:
        ValueError: naming *key*.
    """
    if seconds * _COOLDOWN_STEPS_PER_SECOND >= _MAX_COOLDOWN_STEPS:
        raise ValueError(
            f"{key} is too long to wait out, got {seconds}: it is waited in "
            f"0.1 s steps, fewer than {_MAX_COOLDOWN_STEPS} of them."
        )


def _mini_carla_xodr(
    backend: str,
    map_name: Optional[str],
    xodr_path: Optional[Path],
    map_pack: Optional[MapPack],
) -> Optional[Path]:
    """The OpenDRIVE mini-carla is to serve as *map_name*, or ``None``.

    mini-carla finds most maps by name itself: its ``GridTown``, CARLA's
    towns (it downloads their OpenDRIVE) and the maps of the content packs
    mounted on it (*map_pack* is deployed as on CARLA).  A map given only as
    an ``.xodr`` -- ``map.xodr_path``, or the one a ``map.directory`` or
    ``map.source`` ships -- is served under *map_name* instead, as CARLA has
    it installed (``map.overwrite_xodr``).

    Raises:
        FileNotFoundError: If *xodr_path* is to be served but is not an
            existing file, naming the key and the resolved path (#3163).
            mini-carla would otherwise list a dangling link as the map and
            then fail to load it with a "not found" that names neither.
    """
    if backend not in SERVED_MAP_BACKENDS or map_pack is not None:
        return None
    if map_name is None or xodr_path is None:
        return None
    # Expanded as serve_map and the served maps directory expand it.
    xodr_path = xodr_path.expanduser()
    if not xodr_path.is_file():
        # The framework's missing-map message (as MapManager's on CARLA),
        # behind the key; a relative path also gets where it resolves to.
        if xodr_path.is_absolute():
            message = "xodr_path: " + missing_map_file(
                "OpenDRIVE", xodr_path.resolve(), "xodr_path"
            )
        else:
            message = "xodr_path: " + missing_map_file(
                "OpenDRIVE", xodr_path, "xodr_path"
            )
            message += f"; it resolves to {xodr_path.resolve()}"
        raise FileNotFoundError(message)
    return xodr_path


class ScenarioQueue:
    """Owns a :class:`CarlaServerManager` and runs scenarios sequentially.

    The queue acts as a context manager that starts the CARLA server on
    entry and stops it on exit.  All scenarios must be :meth:`add`-ed
    *before* calling :meth:`run_all`.

    When used together with :class:`~autoware_carla_scenario.CarlaScenarioFixture`,
    scenarios are registered at module import time so the full list is known
    before the session fixture starts the server.


    Example – minimal usage::

        queue = ScenarioQueue(map_name="Town10HD_Opt")
        queue.add(MyScenario(ego_config))
        queue.add(AnotherScenario(ego_config))

        with queue:
            results = queue.run_all()

    Example – with an externally-managed server::

        with CarlaServerManager() as server:
            queue = ScenarioQueue(server=server, map_name="Town10HD_Opt")
            queue.add(MyScenario(ego_config))
            results = queue.run_all()

    A borrowed mini-carla serves a map given as an ``.xodr``, started or not::

        with CarlaServerManager(backend="mini_carla") as server:
            queue = ScenarioQueue(
                server=server, xodr_path=Path("my_map.xodr"), map_name="MyMap"
            )
    """

    _server: CarlaServerManager
    _owns_server: bool
    _xodr_path: Optional[Path]
    _overwrite_xodr: bool
    _opendrive_path: Optional[Path]
    _lanelet2_path: Optional[Path]
    _map_name: Optional[str]
    _host: str
    _port: int
    _tm_port: int
    _timeout_seconds: float
    _output_dir: Path
    _cooldown_seconds: float
    _cooldown_max_retries: int
    _max_tick_rate_hz: Optional[float]
    _fixed_delta_seconds: float
    _projector_type: Optional[str]
    _traffic_backend: Optional[TrafficBackend]
    _odd: OddDefinition
    _autoware_launcher: Optional["AutowareLauncher"]
    #: Every launcher the queue prepares, log-stems and closes: *autoware_launcher*
    #: and *autoware_launchers*, each once (by identity), in that order.
    _autoware_launchers: List["AutowareLauncher"]
    #: Whether each Autoware stack's log is named after its case's file stem.
    _stack_logs_by_stem: bool
    _backends: Optional["BackendPreparer"]
    _map_source: Optional[str]
    _map_pack: Optional[MapPack]
    _rerun: Optional[RerunConverter]
    _t4: Optional[T4Recorder]
    _t4scene: Optional[T4SceneExporter]
    _world_reset: str
    _reload_every: int
    _scenarios: List[BaseScenario]
    #: id(scenario) -> its own timeout, in place of ``timeout_seconds``.
    _timeouts: dict[int, float]
    #: id(scenario) -> the ODD case it runs, to record.
    _cases: dict[int, OddCase]
    #: id(scenario) -> the parameters its road users are driven with, in
    #: place of the traffic backend's own (#3568).
    _traffic: dict[int, TrafficParameters]
    #: The traffic backend's own parameters, kept before a scenario's
    #: replaced them: what a scenario queued without its own runs with.
    #: ``None`` until one did.
    _backend_traffic: Optional[TrafficParameters]
    #: id(scenario) -> the stem its files are named by, in place of the next
    #: free one.
    _stems: dict[int, str]
    _results: List[ScenarioResult]
    _scenario_results: dict[int, ScenarioResult]
    #: Indices into the last run_all()'s results of the cases that raised on
    #: every attempt (``continue_on_error``).
    _errored: List[int]
    _runner: Optional[ScenarioRunner]
    #: Whether the world holds what a run left (its actors, weather, traffic
    #: light and light states), unreset: the next attempt -- the next case's,
    #: a retry's, or the first of a later run_all() -- resets it first, and
    #: stop() restores it on a server the queue does not stop.
    _world_dirty: bool
    #: Whether a restart of the owned server began and did not finish: the
    #: server may be up, but the runner and the map are not yet the new ones.
    _restart_pending: bool

    def __init__(
        self,
        server: Optional[CarlaServerManager] = None,
        *,
        xodr_path: Optional[Path] = None,
        overwrite_xodr: bool = False,
        opendrive_path: Optional[Path] = None,
        lanelet2_path: Optional[Path] = None,
        map_name: Optional[str] = None,
        host: str = "localhost",
        port: int = 2000,
        tm_port: int = DEFAULT_TM_PORT,
        timeout_seconds: float = 60.0,
        output_dir: Path = Path("scenario_outputs"),
        server_extra_args: Optional[List[str]] = None,
        cooldown_seconds: float = 0.0,
        cooldown_max_retries: int = 0,
        max_tick_rate_hz: Optional[float] = None,
        fixed_delta_seconds: float = FIXED_DELTA_SECONDS,
        projector_type: Optional[str] = None,
        traffic_backend: Optional[TrafficBackend] = None,
        odd: Union[str, OddDefinition, None] = None,
        autoware_launcher: Optional["AutowareLauncher"] = None,
        autoware_launchers: Sequence["AutowareLauncher"] = (),
        map_source: Optional[str] = None,
        rerun: Optional[RerunConverter] = None,
        t4: Optional[T4Recorder] = None,
        world_reset: str = RESET_RELOAD,
        reload_every: int = 0,
        t4scene: Optional[T4SceneExporter] = None,
        backends: Optional["BackendPreparer"] = None,
        map_pack: Optional[MapPack] = None,
        stack_logs_by_stem: bool = False,
        server_backend: Optional[str] = None,
        mini_carla_maps_dir: Optional[str] = None,
        server_engine_settings: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Create a scenario queue.

        Args:
            server: An externally-managed :class:`CarlaServerManager`.  When
                provided the queue borrows it: it never stops it, nor restarts
                it when it dies, and its :meth:`~CarlaServerManager.start` is
                called only to start one not started yet (on a started one it
                does nothing, so its owner still stops it).  The queue
                connects to the server's ``host`` and ``port``, not to its own
                *host* and *port*.  When *None* a new manager is created and
                owned by this queue.
            xodr_path: OpenDRIVE map file path (optional).  Read for the
                coordinate transforms; it is written into the CARLA
                installation only when *overwrite_xodr* is set.
            overwrite_xodr: Whether to replace the simulator's own road network
                with *xodr_path* before the world is loaded.  Off by default:
                a map cooked for CARLA already carries the OpenDRIVE its assets
                were built from, and overwriting that silently puts the geometry
                and the meshes out of step.  Turn it on only for a map whose
                roads CARLA does not ship, and then *map_name* is required too:
                the install target is derived from it via the
                ``<MAP_NAME_PATH>`` env var.
            opendrive_path: Where to read OpenDRIVE from *without* installing
                it into CARLA -- for a map whose roads the simulator already
                ships, such as an Autoware map published for a CARLA town.  The
                file is written from the loaded world when it is not there yet,
                so the first run of such a scenario fills it and later ones read
                it.  Ignored when *xodr_path* is given.
            lanelet2_path: Lanelet2 map file path (optional).  When provided
                together with an OpenDRIVE file, :class:`MapManager` is
                initialised so that coordinate transforms (Lanelet2 ↔
                OpenDRIVE) work.
            map_name: Built-in CARLA map name to load on start (optional).
                Used alone or together with *xodr_path*.
            host: CARLA RPC host (an IPv6 address bracketed or not).  With a
                *server*, its ``host`` is used instead; one other than the
                default and the server's raises.
            port: CARLA RPC port.  With a *server*, its ``port`` is used
                instead; one other than the default and the server's raises.
            tm_port: CARLA TrafficManager port.
            timeout_seconds: Default per-scenario timeout, for a scenario
                that registers no timeout of its own.
            output_dir: Where each run writes its outputs, all named after
                the run's file stem (``run_outputs``): its result
                (``_result.json``), trajectory log, CARLA recorder log
                (``.log``), coverage file and so on, as the runner's
                ``output_dir``; and the logs of the traffic backends and the
                Autoware stack the queue prepares.  A relative path is
                taken from this process's working directory.
            server_extra_args: Extra CLI arguments for CarlaUnreal.sh (only used
                when the queue creates its own server).
            cooldown_seconds: Wait time (seconds) between consecutive scenario
                runs.  Gives the CARLA server time to finish cleanup before the
                next scenario connects.  0 disables the cooldown.
            projector_type: Overrides the projection the Lanelet2 map is read
                with; the map's ``map_projector_info.yaml`` decides when unset.
            max_tick_rate_hz: Upper bound on how fast the runner steps the
                world, or *None* to step as fast as the server allows.  Cap it
                to the rate of the slowest client reading the simulation.  A
                rate is a finite number, and a positive one is at least
                1e-9 Hz (``check_max_tick_rate()``).
            cooldown_max_retries: Maximum number of retries when a scenario run
                fails (e.g. due to CARLA communication errors).  After each
                failed attempt a cooldown wait is inserted before the next
                retry.  0 means no retries.  Before every attempt (each case's
                first and every retry) a server the queue owns that has died
                is restarted, with its runner and map; a restart that fails is
                that attempt's failure (:meth:`run_all`).
            traffic_backend: What drives the vehicles the scenarios did not
                author.  *None* selects CARLA's TrafficManager on *tm_port*.
                One backend serves every scenario in the queue, the same way
                one CARLA server does: its name and options are the queue's,
                while the parameters its road users are driven with can be
                each scenario's own (:meth:`add`'s *traffic*).  Its
                :meth:`~.traffic.TrafficBackend.check_output_dir` refuses
                *output_dir* here, before CARLA starts.
            odd: The ODD every run is measured against: an
                :class:`OddDefinition`, or what :func:`resolve_odd` reads (a
                registered name, an OpenODD YAML path, ``module:function``).
                *None* selects the built-in ``default`` ODD.
            autoware_launcher: The launcher the queue's Autoware egos start a
                fresh Autoware with, scenario after scenario.  The queue
                prepares it when it starts -- building the workspace if it has
                to, and refusing one that cannot run a scenario -- before the
                CARLA server is started, and its stacks' logs go to
                *output_dir*.  The egos are handed the same launcher; *None*
                when Autoware is not the framework's to start.
            autoware_launchers: The other launchers the queue's Autoware egos
                start their stacks with, when they do not all share
                *autoware_launcher* -- a batch whose first case is not an
                Autoware one, or whose cases' ``autoware.launcher`` settings
                differ (#3574).  Each is prepared, told each case's stem and
                closed as *autoware_launcher* is, once however often it is
                listed.
            map_source: Where the map came from (the run's ``map.source`` or
                ``map.directory``), which each run's trajectory log names
                beside the files it read.
            rerun: What converts each run's trajectory log into a Rerun
                recording as soon as the log is closed, in the background
                (``rerun.enabled``); *None* makes no recording.  The queue
                does not wait for it: whoever made it waits
                (:meth:`RerunConverter.wait`) once the runs are done.
            t4: What writes each run as a T4 dataset, with sensors of its own
                on the ego (``t4.enabled``); *None* writes none.
            world_reset: How the world is reset between the scenarios:
                ``"reload"`` (the default) loads the map again, ``"soft"``
                puts the loaded map back as it was without a load, and loads
                it when that cannot be done (:class:`ScenarioRunner`,
                docs/usage.md "Resetting the world between cases").
            reload_every: With ``world_reset="soft"``, load the map instead on
                every *reload_every*-th reset; 0 (the default) only when a
                soft reset cannot be done.
            t4scene: What writes each run's trajectory log as a T4Scene as the
                run ends (``t4scene.enabled``); *None* writes none.
            backends: What starts the backends the scenarios need
                (``@need_prepare``, :mod:`~autoware_carla_scenario.prepare`):
                what they declare before the CARLA server starts, refusing a
                host without room for them; what a scenario's ``setup()``
                registers, before its run ticks.  They run until the queue
                stops.  *None*: none is started here (an action that needs
                one starts it itself, with its defaults).
            map_pack: The CARLA content pack *map_name* is mounted from
                (``map.pack``, :class:`~autoware_carla_scenario.maps.pack.MapPack`):
                installed and mounted on the server each time it is started
                (a restarted one included), before the map is loaded.  *None*:
                the server is to have the map already.
            stack_logs_by_stem: Name each Autoware stack's log after the file
                stem its case was added with (``autoware-<stem>.log``, through
                the launcher's ``use_log_stem()``, which the built-in launchers
                have) rather than after the launcher's count and the
                scenario's name.  A batch's queue and a SLURM task's, whose
                processes write into one output directory, set it (#2247).
            server_backend: The simulator the queue's own server launches
                (``server.backend``): ``"carla"`` (the default),
                ``"mini_carla"`` or ``"in_process"`` (docs/mini_carla.md;
                served maps as mini-carla's).  With *server*, the
                server's own :attr:`~CarlaServerManager.backend` is the one
                used, so this may be left out (#3555).  mini-carla loads a
                CARLA town, its ``GridTown`` or a *map_pack*'s map (deployed
                as on CARLA) by name; a map given as *xodr_path* alone is
                served as *map_name* rather than installed into CARLA, so
                *overwrite_xodr* changes nothing.  A *server* already started
                is given it at once (:meth:`CarlaServerManager.serve_map`).
            mini_carla_maps_dir: With mini-carla (``"mini_carla"`` or
                ``"in_process"``), a directory of more ``<Name>.xodr`` maps it
                offers; the in-process simulator is given only *map_name*'s,
                when it is one of them
                (:meth:`CarlaServerManager.serve_from_maps_dir`).
            server_engine_settings: ``[SystemSettings]`` console variables
                the queue's own CARLA starts with (:class:`CarlaServerManager`'s
                *engine_settings*).

        Raises:
            ValueError: *cooldown_max_retries* or *reload_every* is negative,
                or no whole number (a bool included), *cooldown_seconds* is
                negative or not a finite number, or too long to wait out in
                0.1 s steps (:func:`check_cooldown_seconds`),
                or *world_reset* is neither ``"reload"`` nor ``"soft"``, or
                *timeout_seconds* is not positive and finite, or
                *map_name* is blank, or
                *overwrite_xodr* is set without both *xodr_path* and
                *map_name*, or *server_backend* is unknown, or is given with a
                *server* whose backend is another one, or
                *max_tick_rate_hz* is not a finite number, or is positive but
                below 1e-9 Hz,
                or *server* is given with a *host* or *port* that is neither
                the default nor the server's, or *traffic_backend* cannot
                write under *output_dir*
                (:meth:`~.traffic.TrafficBackend.check_output_dir`: the
                ``sumo`` backend refuses one with a comma).
        """
        # Refused before the server is made, not once each case has spawned
        # its ego -- and on every retry -- where it is registered (#2287).
        check_run_timeout(timeout_seconds, key="timeout_seconds")
        # And a tick rate whose interval time.sleep() cannot wait out, which
        # raised an OverflowError at each case's second tick.
        max_tick_rate_hz = check_max_tick_rate(max_tick_rate_hz)
        # And the cooldown: an infinite one made every retry an OverflowError,
        # and 1.5 retries a TypeError, inside run_all() (#2936).
        cooldown_seconds = finite_number_setting("cooldown_seconds", cooldown_seconds)
        if cooldown_seconds < 0:
            raise ValueError(
                f"ScenarioQueue: cooldown_seconds must be >= 0, got {cooldown_seconds}."
            )
        check_cooldown_seconds("ScenarioQueue: cooldown_seconds", cooldown_seconds)
        cooldown_max_retries = check_whole_number(
            "cooldown_max_retries", cooldown_max_retries
        )
        if cooldown_max_retries < 0:
            # A zero-attempt loop would record every scenario as errored
            # (or raise) without ever running it.
            raise ValueError(
                "ScenarioQueue: cooldown_max_retries must be >= 0, "
                f"got {cooldown_max_retries}."
            )
        if traffic_backend is not None:
            # An output directory the traffic backend cannot write under (one
            # with a comma, for SUMO): refused before CARLA starts (#3366).
            traffic_backend.check_output_dir(output_dir)
        # A blank map name is no map to load: refused before the server is
        # made, not by load_map_by_name('') once CARLA is up (#4163).  None
        # is the one that loads none.
        if map_name is not None and not map_name.strip():
            raise ValueError(
                f"ScenarioQueue: map_name must name a CARLA map, got "
                f"{map_name!r}. Pass None to keep the world the server has "
                "loaded."
            )
        # Refused before the server is made too, not once start() has
        # launched CARLA and connected a runner to it (#2584): a CARLA town,
        # whose OpenDRIVE is derived, has no xodr_path to install.
        if overwrite_xodr and (xodr_path is None or map_name is None):
            raise ValueError(
                "overwrite_xodr requires both xodr_path and map_name: the "
                "source is xodr_path and the install target is derived from "
                "map_name. Leave overwrite_xodr off to load the map by name "
                "and keep the OpenDRIVE CARLA ships."
            )
        if server_backend is not None:
            check_backend(server_backend)
        if server is not None:
            # A borrowed server's map is served as its own backend has it,
            # not as the queue's default backend would (#3555).
            if server_backend is not None and server_backend != server.backend:
                raise ValueError(
                    f"ScenarioQueue: server_backend={server_backend!r}, but the "
                    f"server given runs {server.backend!r}. The queue uses the "
                    "backend of the server it is given: leave server_backend "
                    "out, or set backend on the CarlaServerManager."
                )
            backend = server.backend
        else:
            backend = BACKEND_CARLA if server_backend is None else server_backend
        mini_carla_xodr = _mini_carla_xodr(backend, map_name, xodr_path, map_pack)
        if server is not None:
            # The server's address is the one to connect to (#56): the queue's
            # own host and port, defaults unless given, name no server.  Only
            # one given, other than the default, can be told apart from them.
            bad_host = host != "localhost" and _unbracketed_host(host) != server.host
            if bad_host or (port != 2000 and port != server.port):
                raise ValueError(
                    f"ScenarioQueue: host={host!r}, port={port} name another "
                    f"server than the one given, at "
                    f"{_host_port(server.host, server.port)}. The queue "
                    "connects to the server it is given: leave host and port "
                    "out, or set them on the CarlaServerManager."
                )
            host = server.host
            port = server.port
            self._server = server
            self._owns_server = False
        else:
            self._server = CarlaServerManager(
                host=host,
                port=port,
                extra_args=server_extra_args,
                backend=backend,
                mini_carla_maps_dir=mini_carla_maps_dir,
                engine_settings=server_engine_settings,
            )
            self._owns_server = True
        if mini_carla_xodr is not None and map_name is not None:
            self._server.serve_map(map_name, str(mini_carla_xodr))
        elif (
            backend == BACKEND_IN_PROCESS and map_name is not None and map_pack is None
        ):
            # The in-process simulator is given a map of its maps directory
            # only when it is to load it (#3598).
            self._server.serve_from_maps_dir(map_name)
        if backend in SERVED_MAP_BACKENDS:
            # Served as the map rather than installed into a CARLA (above).
            overwrite_xodr = False

        self._xodr_path = xodr_path
        self._overwrite_xodr = overwrite_xodr
        self._opendrive_path = opendrive_path
        self._lanelet2_path = lanelet2_path
        self._map_name = map_name
        # Unbracketed, as the runner and a map pack connect to it ("[::1]").
        self._host = _unbracketed_host(host)
        self._port = port
        self._tm_port = tm_port
        self._timeout_seconds = timeout_seconds
        self._output_dir = output_dir
        self._cooldown_seconds = cooldown_seconds
        self._cooldown_max_retries = cooldown_max_retries
        # Refused now, before CARLA starts, rather than when the runner is made.
        check_world_reset(world_reset, reload_every)
        self._world_reset = world_reset
        self._reload_every = reload_every
        self._max_tick_rate_hz = max_tick_rate_hz
        self._fixed_delta_seconds = fixed_delta_seconds
        self._projector_type = projector_type
        self._traffic_backend = traffic_backend
        # Resolved now, so a misspelt ODD fails before CARLA starts.
        self._odd = resolve_odd(odd)
        self._autoware_launcher = autoware_launcher
        self._autoware_launchers = []
        for each in (autoware_launcher, *autoware_launchers):
            # By identity: a launcher is not hashable, nor equal to another
            # built from the same settings in any useful way.
            if each is not None and not any(
                each is known for known in self._autoware_launchers
            ):
                self._autoware_launchers.append(each)
        self._stack_logs_by_stem = stack_logs_by_stem
        self._map_source = map_source
        self._map_pack = map_pack
        self._rerun = rerun
        self._t4 = t4
        self._t4scene = t4scene
        self._backends = backends

        self._scenarios = []
        self._timeouts = {}
        self._cases = {}
        self._traffic = {}
        self._backend_traffic = None
        self._stems = {}
        self._results = []
        self._scenario_results = {}
        self._errored = []
        self._runner = None
        self._world_dirty = False
        self._restart_pending = False

    # ------------------------------------------------------------------
    # Scenario registration
    # ------------------------------------------------------------------

    def add(
        self,
        scenario: BaseScenario,
        *,
        timeout_seconds: Optional[float] = None,
        case: Optional[OddCase] = None,
        file_stem: Optional[str] = None,
        traffic: Optional[TrafficParameters] = None,
    ) -> None:
        """Append a scenario to the queue.

        Args:
            scenario: A :class:`BaseScenario` instance to enqueue.
            timeout_seconds: This scenario's default timeout; the queue's
                ``timeout_seconds`` when ``None``.  Like every default
                timeout, it does not apply to a scenario that registers a
                timeout of its own (a ``DeclarativeScenario`` always does).
            case: The case drawn from the ODD it runs, and the space it was
                drawn in, to record in its coverage file
                (:meth:`ScenarioRunner.run_scenario`).
            file_stem: The stem its output files are named by; ``None``
                names them by its class, numbered past the runs already in the
                output directory (:meth:`ScenarioRunner.run_scenario`).
            traffic: The parameters its vehicles, pedestrians and bicycles
                are driven with (a batch case's ``traffic.vehicles``,
                ``.pedestrians`` and ``.bicycles``), handed to the queue's
                traffic backend before it runs, and recorded as the run's
                (``odd.traffic_probes``); ``None``: the backend's own, as it
                was built.  The backend itself, and its options, are the
                queue's: a scenario cannot change them (#3568).

        Raises:
            ValueError: *timeout_seconds* is not positive and finite, or
                *scenario* is queued already -- its timeout, case and stem
                are kept by the object, so a second add merged them into the
                first's, and both runs wrote under one stem (#2936); the
                scenario is not added.
            Exception: Whatever preparing its backends raised, after the queue
                started (``InsufficientResourcesError``, ``BackendError``);
                the scenario is not added, and the queue is as it was (#2584).
        """
        if timeout_seconds is not None:
            check_run_timeout(timeout_seconds, key="timeout_seconds")
        if any(queued is scenario for queued in self._scenarios):
            raise ValueError(
                f"ScenarioQueue: {type(scenario).__name__} object is queued "
                "already; queue a new instance for another run."
            )
        if self._backends is not None and self._runner is not None:
            # Added after the queue started (a SLURM task's cases join one at
            # a time): what it needs starts now, before it runs -- and before
            # it is queued, so that a preparation that raises leaves no
            # scenario queued without its timeout, case and stem (#2584).
            preparer: BackendPreparer = self._backends
            preparer.prepare_scenarios([scenario], log_dir=self._output_dir)
        # Nothing below raises: the scenario and what it was added with are
        # queued together.
        self._scenarios.append(scenario)
        if timeout_seconds is not None:
            self._timeouts[id(scenario)] = timeout_seconds
        if case is not None:
            self._cases[id(scenario)] = case
        if traffic is not None:
            self._traffic[id(scenario)] = traffic
        if file_stem is not None:
            self._stems[id(scenario)] = file_stem

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _forget(self, key: int) -> None:
        """Forget what :meth:`add` kept for the scenario of ``id()`` *key*:
        its timeout, its case, its traffic parameters and its file stem."""
        if key in self._timeouts:
            del self._timeouts[key]
        if key in self._cases:
            del self._cases[key]
        if key in self._traffic:
            del self._traffic[key]
        if key in self._stems:
            del self._stems[key]

    def run_all(
        self,
        *,
        release: bool = False,
        continue_on_error: bool = False,
        on_result: Optional[Callable[[int, ScenarioResult], None]] = None,
    ) -> List[ScenarioResult]:
        """Execute every registered scenario in order.

        Must be called while the queue is started (inside the context manager
        or after :meth:`start`).

        A CARLA server the queue owns (it was given none) that has died -- a
        crash mid-batch -- is restarted before the next attempt, whether that
        is a retry or the next case's first: the server is stopped and started
        again, a new runner connects to it and the map is loaded again, as in
        :meth:`start`.  The backends and the Autoware launcher are not prepared
        again; they do not depend on the server.  A restart that fails is the
        failure of the attempt it came before, which is retried (or errors)
        like any other, and the next attempt tries the restart again.  A server
        the queue was given, or one its manager reused (already running when
        the queue started), is never restarted: whoever started it owns it.

        The queue resets the world between runs itself (the runner's own
        reset at the end of a run is never used): right before an attempt
        that follows a run -- the next case's first, a retry, or the first of
        a later call -- inside that attempt.  A reset that raises is the
        failure of the attempt it comes before, retried like any other (or
        erroring that case, with *continue_on_error*); the case that ran
        before it keeps its verdict.  The last case's world is left as it is,
        and reset by the next call, unless the server was restarted since.

        Args:
            release: Let go of each scenario once it has run, keeping only its
                result.  A finished scenario still holds everything its run
                built -- its entities, conditions, the ego's driver session and
                the trajectory it was following -- so a long batch that keeps
                them all grows with every case.  The queue is empty afterwards:
                :meth:`result_for` does not know the released scenarios, and a
                later :meth:`run_all` runs only what was added since.  Leave it
                off when the caller asks :meth:`result_for` or runs the same
                scenarios again.
            continue_on_error: Go on with the next scenario when one raises on
                every attempt (a spawn point without ground, CARLA going away),
                rather than end the run.  Its result is a failed
                :class:`ScenarioResult` whose message names the error, and
                :meth:`errored_indices` tells it from a scenario that ran and
                failed.  The world is reloaded before the next scenario, as
                after one that ran.  Off by default: a run that raises ends
                there.  A :class:`KeyboardInterrupt` ends the run either way.
            on_result: Called with each scenario's index and result as soon as
                it has its result (after its last attempt; an errored one is
                in :meth:`errored_indices` by then), before the next scenario
                starts.  A batch writes its summary from it, so that a run
                cut short (Ctrl-C, a SIGTERM) still reports the cases it ran
                (#1566).

        Returns:
            A list of :class:`ScenarioResult` objects in registration order.

        Raises:
            RuntimeError: If called before :meth:`start` / outside the context
                manager, or, without *continue_on_error*, when a scenario
                raises on every attempt.
        """
        if self._runner is None:
            raise RuntimeError(
                "ScenarioQueue must be started before run_all(). "
                "Use the context manager ('with queue:') or call start() first."
            )
        results: List[ScenarioResult] = []
        self._errored = []
        max_attempts = 1 + self._cooldown_max_retries
        total = len(self._scenarios)
        # Taken from the end of a reversed copy, so that once the loop has
        # moved on nothing here refers to a scenario that has run.
        pending = list(reversed(self._scenarios))
        if release:
            self._scenarios = []
        try:
            for i in range(total):
                scenario = pending.pop()
                key = id(scenario)
                timeout_seconds = self._timeouts.get(key)
                case = self._cases.get(key)
                traffic = self._traffic.get(key)
                file_stem = self._stems.get(key)
                if release:
                    # Keyed by id(): a released scenario's id may be the next
                    # scenario's, so nothing is left keyed by it.
                    self._forget(key)
                # The stem every attempt writes under: the one given, or the one
                # the runner names the first attempt to run by (the first free in
                # the output directory), settled right before that attempt runs,
                # after its cooldown and any server restart.  An attempt that
                # failed before it got there (its restart raised) wrote nothing,
                # so the next one settles it (#2481).  Before a retry its outputs
                # are removed, so the retry writes over the attempt it replaces --
                # a runner naming its own then takes the same stem again -- rather
                # than taking the next stem and leaving that attempt's partial
                # outputs under this one.  Only a queue that retries needs it.
                run_stem = ""
                if file_stem is not None:
                    run_stem = file_stem
                if self._stack_logs_by_stem:
                    # Each launcher: whichever the case's ego starts its stack
                    # with names the log after the case (#3574).
                    for launcher in self._autoware_launchers:
                        _use_log_stem(launcher, file_stem)
                last_error: Optional[Exception] = None
                last_message = ""
                # The Rerun recording of the last attempt that raised, which
                # the runner handed over to the converter all the same: the
                # errored result names it, so that its conversion (written or
                # failed) is the case's in the batch's results (#2843).
                errored_recording: Optional[str] = None
                for attempt in range(max_attempts):
                    # Whether this attempt reset the world a run left.
                    reset = False
                    # Whether it restarted the server, on a freshly loaded
                    # world that needs no cooldown (#4161).
                    restarted = False
                    # Whether it got as far as the runner's run, whose
                    # last_rerun_recording is then this attempt's.
                    ran = False
                    try:
                        # Recovery wait before a retry, ahead of its restart and
                        # reset.  (Between consecutive scenarios the cooldown
                        # comes after the reset instead, below.)  Inside the try:
                        # a crash during a cooldown (e.g. a CARLA communication
                        # error) is this attempt's failure, and is retried.
                        if attempt > 0 and self._cooldown_seconds > 0:
                            _wait_with_progress(
                                self._cooldown_seconds,
                                desc="CARLA cooldown (retry)",
                            )
                        # A dead server the queue owns cannot recover by waiting:
                        # it is restarted, on a freshly loaded world.  Inside the
                        # try: a restart that raises is this attempt's failure.
                        if self._server_down():
                            self._restart_server(i + 1, total)
                            self._world_dirty = False
                            restarted = True
                        if not run_stem and max_attempts > 1:
                            run_stem = _run_file_stem(
                                self._output_dir, type(scenario).__name__
                            )
                        if attempt > 0 and run_stem:
                            # The failed attempt handed its trajectory log to the
                            # Rerun converter, which converts it in the
                            # background: done before its outputs go, so that it
                            # neither reads this attempt's log nor writes its
                            # recording (or takes the sensors) over this one's.
                            if self._rerun is not None:
                                self._rerun.wait()
                                # Its recording goes with the outputs: the
                                # converter no longer reports it (#2485), so a
                                # retry that records none is not counted as
                                # written.
                                self._rerun.forget(
                                    self._output_dir / (run_stem + RECORDING_SUFFIX)
                                )
                            # Forgotten, and about to go with the outputs: set
                            # before the removal, so that a removal that raises
                            # leaves no errored result naming it.
                            errored_recording = None
                            # What the failed attempt wrote under the stem (its
                            # trajectory log, a partial T4 dataset the writer
                            # would refuse to write over ...) makes way for this
                            # one's.
                            remove_run_outputs(self._output_dir, run_stem)
                        if self._world_dirty:
                            # The queue owns every reset between runs (#1941):
                            # the world a run left -- the case before's, a failed
                            # attempt's, or the last run_all()'s last case's -- is
                            # reset (reloaded, or soft-reset) right before the
                            # next attempt runs on it.  Inside the try: a reset
                            # that raises is this attempt's failure, retried (or
                            # erroring this case), and the next attempt resets
                            # again; the case that ran before keeps its verdict.
                            # After the last case there is no next attempt: a
                            # later run_all() resets it, a new queue loads it, or
                            # stop() restores it on a server the queue does not
                            # stop (#2067).
                            self._runner.reset_world(
                                type(scenario).__name__, strict=True
                            )
                            self._world_dirty = False
                            reset = True
                        # Cooldown between consecutive scenarios, after the reset
                        # of the world the one before left: the server finishes
                        # its cleanup (and settles after the reload) before the
                        # next scenario connects.  The one before may have run in
                        # an earlier run_all(): a SLURM task runs its cases one
                        # run_all() each, so a first case that resets the world
                        # the last call left cools down after it too (#2584).
                        # None before the first case on a fresh world (a started
                        # or restarted server's).
                        if (
                            attempt == 0
                            and not restarted
                            and (i > 0 or reset)
                            and self._cooldown_seconds > 0
                        ):
                            _wait_with_progress(
                                self._cooldown_seconds, desc="CARLA cooldown"
                            )
                        # The scenario's own traffic parameters, which the
                        # backend reads when the run prepares it (#3568).
                        self._apply_traffic(traffic)
                        # Set before the run, not after it: a run that raises
                        # (here, or out of run_all() on Ctrl-C) leaves what it
                        # spawned and set in the world too.
                        self._world_dirty = True
                        ran = True
                        # The runner never resets at the end of its run: a reset
                        # that raised there would turn a verdict into an error.
                        if file_stem is None:
                            result = self._runner.run_scenario(
                                scenario,
                                timeout_seconds=timeout_seconds,
                                case=case,
                                reset_world=False,
                            )
                        else:
                            # Only when given: a runner predating file_stem still
                            # runs the scenarios that do not name their files.
                            result = self._runner.run_scenario(
                                scenario,
                                timeout_seconds=timeout_seconds,
                                case=case,
                                reset_world=False,
                                file_stem=file_stem,
                            )
                        if not release:
                            self._scenario_results[key] = result
                        results.append(result)
                        break
                    except Exception as exc:
                        last_error = exc
                        last_message = f"{type(exc).__name__}: {exc}"
                        if ran:
                            errored_recording = _last_rerun_recording(self._runner)
                        # With its traceback: a batch that goes on keeps only a
                        # line of it in the result.
                        logger.warning(
                            "[%d/%d] Scenario attempt %d/%d failed: %s",
                            i + 1,
                            total,
                            attempt + 1,
                            max_attempts,
                            exc,
                            exc_info=True,
                        )
                else:
                    if not continue_on_error:
                        # All attempts exhausted — re-raise the last error.
                        raise RuntimeError(
                            f"Scenario {type(scenario).__name__} failed after "
                            f"{max_attempts} attempt(s)"
                        ) from last_error
                    # All attempts exhausted: the case is recorded as errored and
                    # the run goes on.
                    message = f"Errored after {max_attempts} attempt(s): {last_message}"
                    result = ScenarioResult(
                        passed=False,
                        message=message,
                        elapsed_seconds=0.0,
                        failure=Failure(
                            condition="",
                            category=FailureCategory.INFRASTRUCTURE,
                            at=0.0,
                            message=message,
                        ),
                        rerun_recording=errored_recording,
                    )
                    logger.error(
                        "[%d/%d] Scenario %s errored after %d attempt(s), "
                        "going on with the next: %s",
                        i + 1,
                        total,
                        type(scenario).__name__,
                        max_attempts,
                        last_message,
                    )
                    if not release:
                        self._scenario_results[key] = result
                    results.append(result)
                    self._errored.append(i)
                    # What its attempts left in the world (a dirty world) is reset
                    # by the next case's first attempt, inside its try.
                if on_result is not None:
                    # Outside the attempts' try: what it raises is not a failed
                    # attempt to retry.
                    on_result(i, results[-1])
        finally:
            # A run cut short (Ctrl-C, on_result or a scenario raising) leaves
            # the cases not run yet out of the queue already: leave nothing
            # keyed by their ids either (#2747).
            if release:
                for rest in pending:
                    self._forget(id(rest))

        self._results = results
        return results

    def _apply_traffic(self, traffic: Optional[TrafficParameters]) -> None:
        """Hand the runner's traffic backend the parameters the next run's road
        users are driven with: *traffic*, a scenario's own, or, for one queued
        without (``None``), the backend's own as it was before a scenario's
        replaced them.  A queue none of whose scenarios brings its own leaves
        the backend as it was built.

        Raises:
            TrafficParameterError: If *traffic* sets a field the backend does
                not support.
        """
        if traffic is None:
            if self._backend_traffic is None:
                return
            traffic = self._backend_traffic
        runner = self._runner
        if runner is None:
            return
        backend = runner.traffic_backend
        if self._backend_traffic is None:
            self._backend_traffic = TrafficParameters.of(backend)
        traffic.apply_to(backend)

    def errored_indices(self) -> List[int]:
        """Return where, in the last :meth:`run_all`'s results, the scenarios
        are that raised on every attempt (``continue_on_error``), rather than
        ran and failed."""
        return list(self._errored)

    def result_for(self, scenario: BaseScenario) -> ScenarioResult:
        """Return the :class:`ScenarioResult` for a specific scenario instance.

        Args:
            scenario: The exact scenario object that was passed to :meth:`add`.

        Returns:
            The scenario's execution result.

        Raises:
            KeyError: If no result exists for *scenario* (run_all not called yet).
        """
        key = id(scenario)
        if key not in self._scenario_results:
            raise KeyError(
                f"No result found for {type(scenario).__name__}. "
                "Has run_all() been called?"
            )
        return self._scenario_results[key]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Ensure the CARLA server is running, then initialise the runner.

        :meth:`CarlaServerManager.start` is called unconditionally so that
        the server is always reachable by the time the map is loaded.
        On a manager whose own launched server is still running (a borrowed
        server its owner started) the call does nothing, so the server stays
        its owner's to stop; a server found running that the manager did not
        launch is reused (``reuse_if_running=True``, the default).  Only the
        queue that *owns* its server will stop it in :meth:`stop`.

        If it fails (the runner cannot connect, the map name is unknown, the
        Lanelet2 map does not load, Ctrl-C), it calls :meth:`stop` before the
        error propagates: the server it owns is stopped and the Autoware
        launcher closed, since a failed ``__enter__`` skips ``__exit__``.  An
        error in that clean-up is logged; the one from the start propagates.
        """
        try:
            self._start()
        except BaseException:
            try:
                self.stop()
            except Exception:
                logger.exception("Stopping the queue after its failed start failed")
            raise

    def _start(self) -> None:
        """:meth:`start`, without the clean-up when it fails."""
        if self._backends is not None:
            # First of all: a backend the host has no room for refuses the
            # batch before anything starts, and one that has to download a
            # model takes longer than CARLA to come up.
            preparer: BackendPreparer = self._backends
            preparer.prepare_scenarios(self._scenarios, log_dir=self._output_dir)
        # First: a workspace that has to be built takes far longer than CARLA
        # to start, and one that cannot run a scenario at all is better
        # refused before anything else starts -- every case's launcher, not
        # only the first case's (#3574).
        for launcher in self._autoware_launchers:
            launcher.prepare(log_dir=self._output_dir)
        self._start_world()
        # Here, not in _start_world(): a restart mid-run_all() clears it in
        # the attempt it comes before.
        self._world_dirty = False

    def _start_world(self) -> None:
        """Start the server, connect a new runner to it and load the map.

        The part of :meth:`start` that a restart of a dead server redoes
        (:meth:`_restart_server`).  The backends and the Autoware launcher are
        not in it: neither talks to the CARLA server (the launcher's stacks
        reach the ego's bridge, and a traffic backend is handed the world run
        by run).  The server keeps its port and arguments (a SLURM task's port
        slot), and the runner's default TrafficManager is a new one, on the
        same port, on the new server.
        """
        self._server.start()
        self._runner = ScenarioRunner(
            self._server,
            host=self._host,
            port=self._port,
            tm_port=self._tm_port,
            timeout_seconds=self._timeout_seconds,
            output_dir=self._output_dir,
            max_tick_rate_hz=self._max_tick_rate_hz,
            fixed_delta_seconds=self._fixed_delta_seconds,
            traffic_backend=self._traffic_backend,
            odd=self._odd,
            world_reset=self._world_reset,
            reload_every=self._reload_every,
        )
        if self._map_pack is not None:
            # Before the map is loaded: a map that comes in a content pack is
            # on the server only once the pack is mounted there.
            pack: MapPack = self._map_pack
            pack.deploy(
                self._host,
                self._port,
                self._map_name or "",
                timeout=self._server.timeout,
            )
        install_xodr = self._xodr_path
        install_name = self._map_name
        if (
            self._overwrite_xodr
            and install_xodr is not None
            and install_name is not None
        ):
            # Both are there: __init__ refused the flag without them.
            self._runner.load_map_by_overwriting_xodr(install_xodr, install_name)
        elif self._map_name is not None:
            self._runner.load_map_by_name(self._map_name)
        self._use_server_boxes()

        # Initialise MapManager when both map files are available.
        # Pass the CARLA world so that spawn-point-based z_offset averaging
        # is used instead of single-point sampling.
        # A Path is always true, so this is `self._xodr_path or ...`.
        xodr_path = self._xodr_path
        if xodr_path is None:
            xodr_path = self._capture_opendrive()
        # The runner passes it on to the traffic backend, which is how a backend
        # with a road-network format of its own derives one from the map in play.
        self._runner.xodr_path = xodr_path
        # What each run's trajectory log names as its map.
        self._runner.map_source = self._map_source
        self._runner.rerun = self._rerun
        self._runner.t4 = self._t4
        self._runner.t4scene = self._t4scene
        self._runner.preparer = self._backends
        lanelet2_path, projector_type = self._lanelet2_path, self._projector_type
        # A map with only an OpenDRIVE file: its Lanelet2 side is the one
        # roadgen converts it to, in the OpenDRIVE's own frame -- the map a
        # sweep picks its lanelets on (sweeper.map_loader.load_map).
        from .maps.derived_lanelet2 import lanelet2_side  # noqa: PLC0415

        try:
            lanelet2_path, projector_type = lanelet2_side(
                lanelet2_path, xodr_path, projector_type
            )
        except ImportError as error:
            # As before roadgen could: no MapManager, so a scenario placed
            # on lanelets fails, and one that is not still runs.
            logger.warning("%s; running without a Lanelet2 map", error)
        self._runner.lanelet2_path = lanelet2_path
        self._runner.projector_type = projector_type
        # Always: the runs read the map the MapManager holds (run_carla_map),
        # so one an earlier queue of this process left there would stand in
        # for this queue's world.
        MapManager.reset()
        if xodr_path is not None and lanelet2_path is not None:
            MapManager.get_instance().initialize(
                xodr_path=xodr_path,
                lanelet2_path=lanelet2_path,
                carla_world=self._runner._world,
                projector_type=projector_type,
            )

    def _use_server_boxes(self) -> None:
        """Keep the vehicle boxes the runs read for every world of this
        server (:func:`~.entity.fit.use_server`): the map is loaded again
        before each case, and a blueprint's box is the same in each world of
        a server with the same version and packs.  Its packs are mounted by
        now (the map pack's above).  A server that cannot be asked what
        decides them has each world's read again, as before."""
        from .entity import fit  # noqa: PLC0415

        runner = self._runner
        try:
            key = None if runner is None else fit.server_key(runner._client)
        except Exception:  # noqa: BLE001 -- only what is read again is at stake
            logger.warning(
                "Cannot tell what decides the vehicle boxes on the server: "
                "reading them again in each world",
                exc_info=True,
            )
            key = None
        fit.use_server(key)

    def _server_down(self) -> bool:
        """Whether the server is the queue's own and needs restarting.

        A server the queue was given is never asked: it is not the queue's to
        restart, and nor is one its own manager found already running and
        reused (:attr:`CarlaServerManager.reused`) -- which every server on a
        remote ``host`` is, so a remote server is never restarted: the
        manager launches CARLA only for a local host, and a run a remote
        server drops fails as on any reused one.  One whose restart began
        and did not finish (:attr:`_restart_pending`) is restarted again.
        """
        if not self._owns_server:
            return False
        if self._restart_pending:
            return True
        if self._server.reused:
            return False
        return not self._server.is_alive()

    def _restart_server(self, position: int, total: int) -> None:
        """Stop the dead server the queue owns and start the world again.

        Raises what the restart raised, with :attr:`_restart_pending` left
        set, so that the next attempt restarts again.
        """
        logger.warning(
            "[%d/%d] The CARLA server at %s:%d is not alive: restarting it",
            position,
            total,
            self._server.host,
            self._server.port,
        )
        self._restart_pending = True
        # Its process group may still hold the ports the new one needs.
        self._server.stop()
        self._start_world()
        self._restart_pending = False
        logger.info("[%d/%d] The CARLA server was restarted", position, total)

    def _capture_opendrive(self) -> Optional[Path]:
        """Return the OpenDRIVE for the loaded world, writing it out once.

        A map published for Autoware carries no OpenDRIVE, because the roads
        belong to the CARLA town it was recorded on.  The town is loaded by the
        time this runs, so the road network is right there in the world -- and
        writing it to *opendrive_path* means the sweeper and the editor, which
        run before any world exists, find it on disk from then on.

        It is the CARLA town's: the saved original (``.orig``) when a run
        overwrote the town's installed file (``capture_opendrive``, #3485), and
        never a world this queue installed its own map into
        (``overwrite_xodr``).
        """
        destination = self._opendrive_path
        if destination is None or self._runner is None or self._overwrite_xodr:
            return None
        if destination.is_file():
            return destination
        runner: ScenarioRunner = self._runner
        world = runner._world
        if world is None:
            return None
        written = capture_opendrive(world, destination, self._map_name)
        logger.info("Wrote the town's OpenDRIVE to %s", written)
        return written

    def stop(self) -> None:
        """Hand the world back, then stop any Autoware stack left running, the
        backends, and the server if owned.

        A server the queue does not stop -- one it was given, or one its own
        manager found already running and reused -- outlives the runs, and
        the last run left its world synchronous, with its actors in it: when
        the world is dirty, it is restored (:meth:`_restore_world`), best
        effort, before anything else stops.  A server the queue stops needs
        none.
        """
        try:
            self._restore_world()
        finally:
            self._stop()

    def _restore_world(self) -> None:
        """Restore the world the last run left on a server the queue does not
        stop (:meth:`ScenarioRunner.restore_world`): logs a failure, never
        raises one."""
        if not self._world_dirty or self._runner is None:
            return
        if self._owns_server and not self._server.reused:
            # Stopped below: nothing is left to restore.
            return
        runner: ScenarioRunner = self._runner
        self._world_dirty = False
        # Asked first, in a few seconds (CarlaServerManager._ping): a server
        # that died or hangs would hold each of the restore's calls for the
        # client's timeout (60 s), and on arm64 a call on a refused
        # connection can abort the process -- before the Autoware launcher
        # and the backends below are stopped, on the way out of a Ctrl-C or
        # a SIGTERM too.
        try:
            alive = self._server.is_alive()
        except Exception:
            alive = False
        if not alive:
            logger.warning(
                "The CARLA server at %s:%d does not answer: the world the runs "
                "left on it is not restored",
                self._server.host,
                self._server.port,
            )
            return
        logger.info("Restoring the world the runs left on the CARLA server")
        try:
            runner.restore_world("ScenarioQueue")
        except Exception:
            logger.warning(
                "Restoring the world the runs left on the CARLA server failed",
                exc_info=True,
            )

    def _stop(self) -> None:
        """:meth:`stop`, after the world is restored."""
        self._runner = None
        self._restart_pending = False
        # The map loaded for this queue's runs is not the next queue's: one
        # that loads no lanelet map would read this one's (run_carla_map).
        MapManager.reset()
        # Nor is its server: the boxes read from now on are one world's,
        # until a queue names its server again (those read are kept).
        from .entity import fit  # noqa: PLC0415

        fit.use_server(None)
        try:
            self._close_launchers()
        finally:
            # Even when the launcher's close() raises, against its contract.
            try:
                if self._backends is not None:
                    self._backends.close()
            finally:
                if self._owns_server:
                    self._server.stop()

    def _close_launchers(self) -> None:
        """Close every Autoware launcher, the others too when one's
        ``close()`` raises against its contract; the first error is raised
        once they all are."""
        error: Optional[Exception] = None
        for launcher in self._autoware_launchers:
            try:
                launcher.close()
            except Exception as exc:
                if error is None:
                    error = exc
                else:
                    logger.exception("Closing an Autoware launcher failed")
        if error is not None:
            raise error

    # ------------------------------------------------------------------
    # pytest fixture factory
    # ------------------------------------------------------------------

    def as_fixture(
        self, fixture_name: str = "carla_queue"
    ) -> Callable[[], Generator["ScenarioQueue", None, None]]:
        """Return a session-scoped pytest fixture that manages this queue.

        The generated fixture automatically skips when the CARLA session
        cannot be started (:meth:`start` raises): among other reasons, when
        no server answers at *host* and there is none to launch
        (``CARLA_EXECUTABLE`` unset and nothing installed, or a remote
        *host*), so callers do not need to add a manual ``pytest.skip``
        guard.  Whether a CARLA is installed here is not asked first: a
        remote server, or one already running here, needs none.

        Once started, it runs every scenario with
        ``run_all(continue_on_error=True)``: a scenario that raises on every
        attempt gets a failed :class:`ScenarioResult` naming the error, which
        :meth:`result_for` returns like any other (and a
        :class:`CarlaScenarioFixture` fails the tests that use it), so its own
        tests fail while the others still run, rather than the whole session
        being skipped.
        The queue is stopped when the session ends, however the run went.

        Args:
            fixture_name: Name under which the fixture is registered.
                Defaults to ``"carla_queue"``.

        Returns:
            A ``@pytest.fixture(scope="session")``-decorated function.
            Assign it to a module-level name in ``conftest.py`` or a test
            file so that pytest discovers it.

        Example::

            # conftest.py
            from autoware_carla_scenario import (
                CarlaScenarioFixture, EgoConfig, ScenarioQueue, SpawnTransform,
            )
            import typesafe_carla.carla as carla

            ego = EgoConfig(
                spawn_location=SpawnTransform(carla.Transform(carla.Location(x=0.0, y=0.0, z=0.5))),
                vehicle_type="vehicle.mini.cooper",
            )
            _queue = ScenarioQueue(map_name="Town10HD_Opt")
            carla_queue  = _queue.as_fixture()              # auto-skip baked in
            my_result    = CarlaScenarioFixture(MyScenario, ego, queue=_queue).as_fixture()

            # test_my.py
            def test_passes(my_result):
                assert my_result.passed
        """
        import pytest

        queue = self

        @pytest.fixture(scope="session", name=fixture_name)
        def _queue_fixture() -> Generator["ScenarioQueue", None, None]:
            # No pre-check for a CARLA to launch: a remote host, or a server
            # already running here, needs none, and start() raises -- and the
            # fixture skips -- when there is no server and none to launch.
            try:
                queue.start()
            except Exception as exc:
                # No CARLA session (start() has already stopped what it began).
                pytest.skip(f"CARLA session failed to start: {exc}")
            try:
                # A scenario that raises on every attempt becomes a failed
                # result, so its own test fails and the others still run.
                queue.run_all(continue_on_error=True)
                yield queue
            finally:
                queue.stop()

        return _queue_fixture

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "ScenarioQueue":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    def __len__(self) -> int:
        return len(self._scenarios)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _use_log_stem(launcher: "AutowareLauncher", stem: Optional[str]) -> None:
    """Have *launcher* name the next stack's log after *stem*, when it can.

    ``use_log_stem()`` is not part of the
    :class:`~autoware_carla_scenario.autoware_stack.AutowareLauncher` protocol:
    a launcher of one's own without it names its logs as it does.
    """
    use = getattr(launcher, "use_log_stem", None)
    if use is not None:
        use(stem)


def _last_rerun_recording(runner: Optional[ScenarioRunner]) -> Optional[str]:
    """The Rerun recording *runner*'s last run handed its log over to
    (:attr:`.ScenarioRunner.last_rerun_recording`), or None: also for a
    runner of one's own that does not say."""
    if runner is None:
        return None
    recording = getattr(runner, "last_rerun_recording", None)
    return recording if isinstance(recording, str) else None


def _wait_with_progress(seconds: float, *, desc: str = "Waiting") -> None:
    """Sleep for *seconds* with a tqdm progress bar (0.1 s resolution)."""
    steps = max(1, int(seconds * _COOLDOWN_STEPS_PER_SECOND))
    interval = seconds / steps
    for _ in tqdm(
        range(steps), desc=desc, bar_format="{desc}: {bar}| {elapsed}<{remaining}"
    ):
        time.sleep(interval)
