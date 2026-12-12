"""The SUMO network of the road network a CARLA world runs.

The OpenDRIVE comes from the world itself (``world.get_map().to_opendrive()``),
or from the file the run installed, and is converted by roadgen
(https://github.com/hakuturu583/hdmap_generator) into netconvert's plain-XML
input, which netconvert then builds into a ``.net.xml``.  roadgen writes the
network without offset normalisation, so its x/y are OpenDRIVE's.

Ambient demand comes from SUMO's own ``randomTrips.py``, weighted by the
``network.safe.*`` files roadgen writes beside the network (sources and sinks
away from dead ends); pedestrian and bicycle demand from the same tool,
unweighted.  With ``cycle_on_sidewalks`` roadgen lays bicycle edges along
every sidewalk, so bicycles ride them as well as the carriageway.

Beside the network go roadgen's traces -- the IR dump, what each element of the
OpenDRIVE became (``map.xodr.trace.json``) and what each became in SUMO -- which
join a CARLA traffic light, by its OpenDRIVE signal id, to the SUMO signal links
it switches (:class:`SignalTable`).

A map roadgen refuses, or whose roadgen network netconvert fails to build, is
imported by netconvert's own OpenDRIVE reader instead (:func:`build_network`):
that network has neither the safe weights (demand is then weighted by the
fringe factor) nor the traces (CARLA's lights are then matched by position).

The network and what goes with it are cached under a directory named after a
hash of the OpenDRIVE text as roadgen is given it
(:func:`sanitize_opendrive`'s), of the roadgen and SUMO package versions and of
what the netconvert that builds it says it is (``--version``), so a map is
converted once per machine.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ...utils.cache_entry import publish_entry
from ...utils.opendrive import sanitize_opendrive
from ...utils.process_group import kill_group
from ..base import TrafficBackendError, TrafficBackendUnavailable
from .options import random_trips_argv, ride_options, trip_options, walk_options

if TYPE_CHECKING:
    import roadgen

logger = logging.getLogger(__name__)

__all__ = [
    "SignalTable",
    "SumoNetwork",
    "build_network",
    "crossing_edges",
    "generate_rides",
    "generate_trips",
    "generate_walks",
    "sanitize_opendrive",
    "sumo_home",
]

_INSTALL = "install the `sumo` extra (autoware-carla-scenario[sumo])"

#: How long netconvert, and randomTrips.py, may run before the run gives up
#: on them, seconds: generous (netconvert builds a 6400-junction grid with
#: crossings in about 12 s), but a stuck tool no longer hangs the run
#: (#2327).  Read when they run, not bound once.
_NETCONVERT_TIMEOUT_S = 600.0
_RANDOM_TRIPS_TIMEOUT_S = 600.0


@dataclass(frozen=True)
class SumoNetwork:
    """A built network and the files that go with it."""

    net_file: Path
    #: ``randomTrips --weights-prefix``: ``<prefix>.src.xml`` and friends.
    weights_prefix: Path

    @property
    def trace_files(self) -> tuple[Path, Path, Path]:
        """The IR dump, the OpenDRIVE's read trace and the SUMO trace."""
        directory = self.net_file.parent
        return (
            directory / "network.ir.json",
            directory / "map.xodr.trace.json",
            directory / "network.sumo.trace.json",
        )


class SignalTable:
    """Which SUMO signal links each OpenDRIVE signal switches, from roadgen's traces.

    The OpenDRIVE is CARLA's own, so a signal's id there is
    ``TrafficLight.get_opendrive_id()``: the table is the CARLA light to the
    ``(tls id, link index)`` of every movement it governs in SUMO.
    """

    _trace: roadgen.Trace

    def __init__(self, trace: roadgen.Trace) -> None:
        self._trace = trace

    @classmethod
    def load(cls, network: SumoNetwork) -> SignalTable | None:
        """The table of *network*, or ``None`` when it was built without traces."""
        if not all(path.is_file() for path in network.trace_files):
            return None
        import roadgen  # noqa: PLC0415

        # The files are this cache's own and never change, but they were renamed
        # from roadgen's prefix to `network.*` after the traces recorded them.
        ir, read, sumo = network.trace_files
        return cls(roadgen.Trace.load(str(ir), str(read), str(sumo), check_files=False))

    def links(self, signal_id: str) -> list[tuple[str, int]]:
        """The ``(tls id, link index)`` pairs the signal *signal_id* switches."""
        try:
            answers = self._trace.translate(
                "opendrive", f"signal:{signal_id}", to="sumo"
            )
        except ValueError:  # an id roadgen cannot read; one it lacks gives []
            return []
        links = set()
        for answer in answers:
            ref = answer["ref"]
            if answer.get("role") != "link" or not ref.startswith("tls:"):
                continue
            tls, _, index = ref[len("tls:") :].rpartition("/")
            links.add((tls, int(index)))
        return sorted(links)


def _sumo_package_homes() -> list[Path]:
    """Where the ``eclipse-sumo`` package says SUMO is, and where it lies; none
    when it is not installed."""
    try:
        import sumo  # noqa: PLC0415 - the eclipse-sumo package
    except ImportError:
        return []
    return [Path(sumo.SUMO_HOME), Path(sumo.__file__).parent]


def sumo_home() -> Path:
    """The SUMO installation: the first of ``$SUMO_HOME`` and the ``eclipse-sumo``
    package that holds SUMO's binaries and tools.

    ``$SUMO_HOME`` alone is not trusted: importing libsumo points it at the
    ``sumo-data`` package, which holds neither.
    """
    candidates: list[Path] = []
    if os.environ.get("SUMO_HOME"):
        candidates.append(Path(os.environ["SUMO_HOME"]))
    candidates += _sumo_package_homes()
    for home in candidates:
        if (home / "tools" / "randomTrips.py").is_file() and (home / "bin").is_dir():
            return home
    raise TrafficBackendUnavailable(f"SUMO is not installed: {_INSTALL}")


def _binary(name: str) -> str:
    """SUMO's binary *name*: in :func:`sumo_home`'s ``bin``, else on ``PATH``
    (a SUMO installed without its tools, or without ``$SUMO_HOME``)."""
    try:
        path = sumo_home() / "bin" / name
        if path.is_file():
            return str(path)
    except TrafficBackendUnavailable:
        pass
    found = shutil.which(name)
    if found is None:
        raise TrafficBackendUnavailable(f"SUMO's {name} was not found: {_INSTALL}")
    return found


def _versions() -> str:
    out = []
    for dist in ("roadgen", "eclipse-sumo"):
        try:
            out.append(f"{dist}={importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            out.append(f"{dist}=?")
    return ",".join(out)


def _netconvert_version(netconvert: str) -> str:
    """What *netconvert* says it is (``--version``): the build that builds a
    network, which ``$SUMO_HOME`` may make another SUMO's than the package's
    (#2637).  ``?`` when it cannot say; building with it reports why."""
    try:
        proc = subprocess.run(  # noqa: S603 - a fixed tool invocation
            [netconvert, "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_NETCONVERT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "?"
    except OSError:
        return "?"
    if proc.returncode != 0:
        return "?"
    return proc.stdout.strip()


def build_network(
    opendrive: str,
    cache_dir: Path,
    curve_lateral_acceleration: float | None = None,
    *,
    pedestrian_crossings: bool = False,
    cycle_on_sidewalks: bool = False,
) -> SumoNetwork:
    """The SUMO network of *opendrive* (OpenDRIVE text), built or cached.

    Args:
        curve_lateral_acceleration: Hold traffic in bends to this lateral
            acceleration, m/s² (roadgen's option of the same name); ``None``
            converts the map as it is.
        pedestrian_crossings: Have netconvert guess a pedestrian crossing
            across each road at a junction where footways meet it
            (``--crossings.guess``), and with them the walking areas joining
            footways and crossings.  At a signalised junction netconvert
            appends the crossings' links after the vehicle links, so those keep
            the indices roadgen's trace gives them.
        cycle_on_sidewalks: Let bicycles ride the sidewalks both ways as well
            as the carriageway (roadgen's option of the same name): each
            sidewalk gets a bicycle edge each way along it, with rides onto
            and off the carriageway at every junction and every 50 m between,
            across the road where a crossing is, and back at a dead end.
            roadgen traces every ride a light controls to that light.

    A map roadgen refuses -- one whose geometry fails its validation, as
    CARLA's Town13 does -- or whose roadgen network netconvert fails to build
    -- as the Nishishinjuku map's, with roadgen 0.45.0 (#3445) -- is converted
    by netconvert's own OpenDRIVE import instead, with a warning: the network
    a ``net_path`` would give, without roadgen's traces (the ``sumo`` backend
    then matches CARLA's lights to SUMO's by position) or safe weights, and
    without *curve_lateral_acceleration* and *cycle_on_sidewalks*.  It is
    cached under the same key: which path builds a map depends on nothing
    the key does not hold.  A netconvert that does not finish, or cannot be
    run, or is killed by a signal, is no reason to fall back, and fails the
    build without caching anything.

    Raises:
        TrafficBackendUnavailable: roadgen or SUMO is not installed.
        TrafficBackendError: Neither roadgen's network nor netconvert's own
            import could be built (the message names both failures), or
            netconvert did not finish, could not be run, or was killed.
    """
    try:
        import roadgen  # noqa: PLC0415
    except ImportError as exc:
        raise TrafficBackendUnavailable(
            f"roadgen is not installed: {_INSTALL}"
        ) from exc
    options = f"curve_lateral_acceleration={curve_lateral_acceleration}"
    if pedestrian_crossings:
        # Only when on: a network built without keeps the key it had.
        options += ";crossings.guess"
    if cycle_on_sidewalks:
        options += ";cycle_on_sidewalks"
    # What roadgen converts, and the netconvert that builds it (#2637).
    sanitized = sanitize_opendrive(opendrive)
    try:
        netconvert_version = _netconvert_version(_binary("netconvert"))
    except TrafficBackendUnavailable:
        netconvert_version = "?"  # building says so
    key = hashlib.sha256(
        "\0".join(
            (_versions(), f"netconvert={netconvert_version}", options, sanitized)
        ).encode()
    ).hexdigest()[:16]
    target = cache_dir / key
    network = SumoNetwork(target / "network.net.xml", target / "network.safe")
    if network.net_file.is_file():
        return network

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=cache_dir))
    try:
        xodr = tmp / "map.xodr"
        xodr.write_text(sanitized, encoding="utf-8")
        netconvert = _binary("netconvert")
        prefix = ""
        refused = ""
        neither = ""
        try:
            road_map = roadgen.read_opendrive(str(xodr))
            prefix = road_map.export_sumo(
                str(tmp),
                curve_lateral_acceleration=curve_lateral_acceleration,
                cycle_on_sidewalks=cycle_on_sidewalks,
            )
            road_map.export_ir(str(tmp / "network.ir.json"))
            road_map.write_read_trace(str(tmp / f"{xodr.name}.trace.json"))
            for warning in road_map.sumo_warnings():
                logger.debug("roadgen: %s", warning)
        except Exception as exc:  # roadgen raises ValueError, among others
            refused = f"roadgen could not convert the map ({_first_line(exc)})"
            neither = "neither could netconvert"
        if not refused:
            try:
                _run_netconvert(
                    netconvert,
                    [
                        "-c",
                        f"{prefix}.netccfg",
                        *(["--crossings.guess"] if pedestrian_crossings else []),
                    ],
                    tmp,
                    f"{prefix}.net.xml",
                    "netconvert failed",
                )
            except _NetconvertFailed as exc:
                # roadgen converted the map, but netconvert cannot build what
                # it wrote -- on the Nishishinjuku map, roadgen 0.45.0's
                # sidewalk edges of self-looped roads (#3445).
                refused = (
                    "netconvert could not build roadgen's network "
                    f"({exc.returncode}: {_first_error(exc.stderr)})"
                )
                neither = "neither could its own OpenDRIVE import"
        if refused:
            # roadgen refuses a map it cannot vouch for -- Town13's junctions
            # join lanes up to 0.8 m apart -- where netconvert's own OpenDRIVE
            # import builds one: the network a `net_path` gives, without
            # roadgen's traces (CARLA's lights are then matched by position),
            # its safe weights or its options.  Nothing roadgen wrote is kept:
            # its traces and weights name edges this network does not have.
            for path in list(tmp.iterdir()):
                if path != xodr:
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
            logger.warning(
                "%s; building the SUMO network with netconvert's own OpenDRIVE "
                "import instead, without roadgen's traces or safe weights%s",
                refused,
                _unapplied(curve_lateral_acceleration, cycle_on_sidewalks),
            )
            _run_netconvert(
                netconvert,
                [
                    "--opendrive-files",
                    xodr.name,
                    "--output-file",
                    network.net_file.name,
                    *_NETCONVERT_OPENDRIVE_OPTIONS,
                    *(["--crossings.guess"] if pedestrian_crossings else []),
                ],
                tmp,
                network.net_file.name,
                f"{refused}, and {neither}",
            )
        elif prefix != "network":
            # roadgen names what it writes after the map, which may itself
            # be `map`; the OpenDRIVE and its read trace are this
            # function's own.
            own = {xodr.name, f"{xodr.name}.trace.json"}
            for path in tmp.glob(f"{prefix}.*"):
                if path.name not in own:
                    path.rename(tmp / path.name.replace(prefix, "network", 1))
        # Replaces an entry that lost its network (#3374).
        publish_entry(tmp, target, network.net_file.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info("Built the SUMO network %s", network.net_file)
    return network


#: netconvert's options for a network it imports from OpenDRIVE itself
#: (:func:`build_network`'s fallback): CARLA's frame kept (no offset), bends
#: too tight for a vehicle eased, and junctions as the map draws them.
_NETCONVERT_OPENDRIVE_OPTIONS = (
    "--offset.disable-normalization",
    "true",
    "--geometry.min-radius.fix",
    "true",
    "--junctions.join",
    "false",
    "--no-warnings",
    "true",
)


def _first_line(exc: Exception) -> str:
    """*exc*'s message up to its first line break: roadgen lists every issue
    it found, hundreds of lines for a large map."""
    return str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)


def _first_error(stderr: str) -> str:
    """netconvert's first ``Error:`` line of *stderr* (its last line when it
    has none): it repeats one error per edge, and warns before it."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("Error:"):
            return line
    return lines[-1] if lines else "no output"


def _unapplied(
    curve_lateral_acceleration: float | None, cycle_on_sidewalks: bool
) -> str:
    """What a network netconvert imports does not have of the options asked
    for, as a clause of the fallback's warning (empty when nothing)."""
    lost = []
    if curve_lateral_acceleration is not None:
        lost.append("curve_lateral_acceleration")
    if cycle_on_sidewalks:
        lost.append("cycle_on_sidewalks")
    return f" ({', '.join(lost)}: roadgen's, not applied)" if lost else ""


def _signal_name(number: int) -> str:
    """The name of signal *number* (``SIGKILL``), or its number when unknown."""
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


class _NetconvertFailed(TrafficBackendError):
    """netconvert ran and failed on the map: it exited with an error, or
    exited 0 without writing its output -- not when a signal killed it."""

    def __init__(self, message: str, returncode: int, stderr: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


def _run_netconvert(
    netconvert: str, args: list[str], cwd: Path, output: str, failure: str
) -> None:
    """Run *netconvert* with *args* in *cwd*, which must write *output* there.

    Raises:
        TrafficBackendError: It did not finish, could not be run, or was
            killed by a signal.
        _NetconvertFailed: It failed; the message says *failure* first.
    """
    timeout = _NETCONVERT_TIMEOUT_S
    try:
        proc = subprocess.run(  # noqa: S603 - a fixed tool invocation
            [netconvert, *args],
            cwd=cwd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TrafficBackendError(
            f"SUMO's netconvert ({netconvert}) did not finish within {timeout:g} s"
        ) from exc
    except OSError as exc:
        # Found but not runnable: gone since, not executable, or a script
        # whose interpreter is missing (#2321).
        raise TrafficBackendError(
            f"Could not run SUMO's netconvert ({netconvert}): {exc}"
        ) from exc
    if proc.returncode < 0:
        # Killed (the OOM killer, a SIGKILL): says nothing of the map, so no
        # reason to fall back -- and cache -- netconvert's own import.
        tail = proc.stderr.strip()[-2000:]
        raise TrafficBackendError(
            f"{failure}: SUMO's netconvert ({netconvert}) was killed by "
            f"{_signal_name(-proc.returncode)}" + (f": {tail}" if tail else "")
        )
    if proc.returncode != 0 or not (cwd / output).is_file():
        raise _NetconvertFailed(
            f"{failure} ({proc.returncode}): {proc.stderr.strip()[-2000:]}",
            proc.returncode,
            proc.stderr,
        )


def _random_trips(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    prefix: str,
    options: list[str],
    what: str = "",
) -> Path:
    """Run SUMO's ``randomTrips.py`` on *network*, validated routes into *out*
    (a ``.rou.xml``), with *options* beside the ones every demand shares.

    Raises:
        TrafficBackendError: It failed; *what* names the demand in the message.
    """
    tool = sumo_home() / "tools" / "randomTrips.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = random_trips_argv(
        sys.executable,
        tool,
        network.net_file,
        out,
        seed,
        period,
        end,
        prefix,
        options,
    )
    home = str(sumo_home())
    env = os.environ.copy()
    env["SUMO_HOME"] = home
    timeout = _RANDOM_TRIPS_TIMEOUT_S
    try:
        # In a session of its own: randomTrips.py runs duarouter as its own
        # child, which killing randomTrips.py alone would leave running.
        process = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        # The interpreter that runs it could not be started (#2321).
        raise TrafficBackendError(
            f"Could not run randomTrips.py{what} ({cmd[0]}): {exc}"
        ) from exc
    # Closes its pipes, and reaps it, however this ends.
    with process:
        try:
            _stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            kill_group(process)
            process.wait()
            raise TrafficBackendError(
                f"randomTrips.py{what} did not finish within {timeout:g} s"
            ) from exc
        except BaseException:
            # An interrupt: the group, in a session of its own, did not get
            # the terminal's SIGINT.
            kill_group(process)
            process.wait()
            raise
    if process.returncode != 0 or not out.is_file():
        tail = stderr.strip()[-2000:] if stderr else ""
        raise TrafficBackendError(
            f"randomTrips.py{what} failed ({process.returncode}): {tail}"
        )
    return out


def generate_trips(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    safe_weights: bool = True,
    fringe_factor: float = 5.0,
) -> Path:
    """Ambient demand for *network*, written to *out* (a ``.rou.xml``).

    Weighted by roadgen's ``network.safe.*`` files when *safe_weights* and the
    network has them, by *fringe_factor* otherwise.
    """
    found = safe_weights and Path(f"{network.weights_prefix}.src.xml").is_file()
    return _random_trips(
        network,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix="sumo",
        options=trip_options(network.weights_prefix, found, fringe_factor),
    )


def generate_walks(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    max_distance: float,
) -> Path:
    """Pedestrian demand for *network*, written to *out* (a ``.rou.xml``).

    Unweighted: roadgen's weights are for cars, and say nothing of where
    people walk.
    """
    return _random_trips(
        network,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix="sumoped",
        options=walk_options(max_distance),
        what=" --pedestrians",
    )


def generate_rides(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    min_distance: float = 0.0,
    max_distance: float | None = None,
    bicycle_type: Path | None = None,
) -> Path:
    """Bicycle demand for *network*, written to *out* (a ``.rou.xml``).

    Every ride is of SUMO's default bicycle type, ``DEFAULT_BIKETYPE``, and
    starts and ends on an edge a bicycle may use -- a sidewalk's bicycle edges
    among them, when the network has them.  *bicycle_type* is an additional
    file redefining that type, which the routing has to know.  Unweighted:
    roadgen's weights are for cars, and give every bicycle edge 0.
    """
    return _random_trips(
        network,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix="sumobike",
        options=ride_options(out, min_distance, max_distance, bicycle_type),
        what=" --vclass bicycle",
    )


def crossing_edges(net_file: Path) -> dict[str, frozenset[str]]:
    """Each pedestrian crossing of *net_file*, and the roads it crosses.

    Read off the ``crossingEdges`` of each ``function="crossing"`` edge, which
    sumolib does not keep.
    """
    from xml.etree import ElementTree  # noqa: PLC0415

    out: dict[str, frozenset[str]] = {}
    for _event, element in ElementTree.iterparse(str(net_file)):
        if element.tag == "edge" and element.get("function") == "crossing":
            out[str(element.get("id"))] = frozenset(
                (element.get("crossingEdges") or "").split()
            )
        element.clear()
    return out
