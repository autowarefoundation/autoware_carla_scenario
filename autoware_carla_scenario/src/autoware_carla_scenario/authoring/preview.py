"""Run a Scenario IR document as the web Scenario Editor's preview does.

The editor's preview (``web_editor/DESIGN.md``, #3570) runs the framework
itself in the browser, on Pyodide: this module is what its worker calls.  It
does what an exported scenario package and the ``scenario`` command do
together, in this interpreter and on a document it is given:

- registers the document's scenario (:class:`~..declarative.DeclarativeScenario`
  on the document), the document, and the Hydra config ``scenario-document
  compile`` prints for it, as the package's ``register()`` would;
- runs ``scenario`` on it (:func:`~..examples.run.main`) with the ego driven
  by the STL driver (``stl_driver.policy``, reached directly in this
  process), on the given simulator backend -- ``in_process`` in the browser,
  ``mini_carla`` for the same run natively (CI compares the two) -- with a
  Rerun recording of the run (``rerun.enabled=true``);
- drives the ego as the vehicle it is: its steering is the run's vehicle's,
  read off its physics as the session starts and lent to the policy
  (``driver.control.VehicleSteering``), and the tightest it may turn is the
  specification's (:func:`preview_policy_settings`, from the ego's
  :class:`~.models.SpecifiedVehicle`); a document whose ego gives no
  turning radius is refused (:class:`NoEgoTurning`) before anything is
  written, as the STL driver refuses to drive it; and other road users are
  driven against the bounds the document's parameters give
  (:mod:`.road_user_bounds`), a document lacking one for a kind it
  places refused as well (:class:`NoRoadUserBounds`);
- returns where the run's outputs are and what it decided.

Nothing here is specific to the browser: ``python -m
autoware_carla_scenario.authoring.preview DOC.yaml -o DIR`` runs the same
preview natively, on mini-carla: it prints the :class:`PreviewResult` as the
only line on stdout (the run's logs go to stderr) and exits non-zero when the
run left no result.  Each preview replaces the ``DIR/run`` a previous preview
left (and refuses a ``DIR/run`` it did not make), so what it reports is its
own run's, never a previous one's.  Two previews running at once into the
same ``DIR`` are not supported.  A ``DIR`` whose path holds a ``${`` is
refused before anything is written: Hydra would read it as an interpolation
in the run's output directory (#3665).  The map paths may hold one.  A
document that cannot be read or is no scenario document, and an output
directory that cannot be made or written, are reported as one ``Error: ...``
line on stderr with exit status 1, as ``scenario-document`` reports them
(#3763).  Ctrl-C before the run (reading the document, setting up ``DIR``)
prints ``preview: interrupted`` and exits 130; Ctrl-C during the run is the
run's, as ``scenario`` handles it: ``scenario: interrupted``, and the process
dies by ``SIGINT``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

from ..hydra_override import (
    OutputDirRefused,
    quote_output_dir,
    quote_value,
    refuse_interpolation,
)
from .models import ScenarioDocument
from .road_user_bounds import (
    EGO_ACCEL_PARAMETER,
    EGO_DECEL_PARAMETER,
    EGO_PACE_ACCEL_PARAMETER,
    EGO_PACE_DECEL_PARAMETER,
    bounds_of_document,
)

if TYPE_CHECKING:
    from ..coordinate import GroundProjectionConfig, Lanelet2Pose
    from ..scenario_base import BaseScenario, EgoConfig

__all__ = [
    "PREVIEW_POLICY",
    "POLICY_SETTINGS",
    "RUN_MARKER",
    "NoEgoTurning",
    "NoRoadUserBounds",
    "PreviewResult",
    "main",
    "preview_overrides",
    "preview_policy_settings",
    "run_preview",
]

#: The file a preview writes into the ``run/`` it creates: what marks a
#: ``run/`` as one a later preview may remove.
RUN_MARKER = ".autoware_carla_scenario_preview"

#: The ego's policy in a preview: the STL driver, loaded into this process.
PREVIEW_POLICY = "stl_driver.policy:EgoPolicy"


#: The policy's settings a preview writes into its ``conf/``
#: (``driver.policy_settings``, :func:`preview_policy_settings`).
POLICY_SETTINGS = "policy_settings.yaml"


class NoEgoTurning(ValueError):
    """The document says nothing of how tight its ego turns: the STL driver
    takes it from the specification and has no default, so it would refuse
    to drive the ego (``stl_driver.config.STLDriverConfig.check_ego``)."""


class NoRoadUserBounds(ValueError):
    """The document places a kind of road user and its parameters give no
    lateral or no braking bound for it: the STL driver takes them from the
    scenario and has no default, so it would refuse the session
    (``stl_driver.config.RoadUsers.check``)."""


def preview_policy_settings(document: ScenarioDocument) -> dict[str, Any]:
    """The STL driver's settings for a preview of *document*
    (``driver.policy_settings``): the tightest its ego may turn,
    ``limits.max_curvature_per_m``, from the turning radius the ego's
    :class:`~.models.SpecifiedVehicle` gives.

    The radius is the outer front wheel's centre's at full lock; the driver's
    bound is the curvature of the rear axle's centre's path. With the
    wheelbase *L* and the front track *T* given, that centre's radius is
    ``sqrt(R^2 - L^2) - T / 2``; without them, ``1 / R``, below the bound
    (the rear axle's circle is the smaller), so the ego is planned to turn
    no tighter than it can. (As a scenario generator takes it
    for a campaign.) The ego's steering is not here: it is the run's
    vehicle's, lent as the session starts.

    The hardest the ego plans to brake, ``limits.max_decel_mps2``, where the
    document gives it: the max of its ``ego_decel_max_mps2`` parameter (an
    ego standing in for a stack that brakes no harder); else the driver's own.
    And how hard it brakes for an ordinary slow-down, ``limits.pace_decel_mps2``:
    the value of its ``ego_pace_decel_mps2`` parameter, where given. Likewise
    up: ``limits.max_accel_mps2`` from the max of ``ego_accel_max_mps2``, and
    ``limits.pace_accel_mps2`` (how hard it pulls away to its pace) from the
    value of ``ego_pace_accel_mps2``.

    And what other road users may do, ``road_users``: the bounds the
    document's parameters give, by kind (:mod:`.road_user_bounds`).

    Raises:
        NoEgoTurning: The document has no ego, or its ego no
            ``specified_vehicle.minimum_turning_radius_m``.
        NoRoadUserBounds: A kind of road user the document places has no
            lateral or no braking bound.
    """
    ego = document.ego
    if ego is None:
        raise NoEgoTurning(
            f"{document.id}: no ego entity: a preview drives one, and needs "
            "to know how tight it turns"
        )
    vehicle = ego.specified_vehicle
    radius = None if vehicle is None else vehicle.minimum_turning_radius_m
    if vehicle is None or radius is None:
        what = (
            "no specified_vehicle"
            if vehicle is None
            else "a specified_vehicle with no minimum_turning_radius_m"
        )
        raise NoEgoTurning(
            f"{document.id}: the ego {ego.id!r} has {what}: the STL driver "
            "takes the tightest the ego may turn from the specification, and "
            "has no default (limits.max_curvature_per_m); give the ego's "
            "specified_vehicle a minimum_turning_radius_m"
        )
    wheelbase, track = vehicle.wheelbase_m, vehicle.wheel_tread_m
    if wheelbase is not None and track is not None and radius > wheelbase:
        rear_axle_m = math.sqrt(radius * radius - wheelbase * wheelbase) - track / 2.0
        if rear_axle_m <= 0.0:
            raise NoEgoTurning(
                f"{document.id}: the ego {ego.id!r}'s specified_vehicle turns "
                f"no circle: a {radius} m radius for a {wheelbase} m wheelbase "
                f"and a {track} m track leaves the rear axle's centre none"
            )
        curvature = 1.0 / rear_axle_m
    else:
        curvature = 1.0 / radius
    bounds = bounds_of_document(document.to_yaml_dict())
    if bounds["missing"]:
        raise NoRoadUserBounds(
            f"{document.id}: no lateral or no braking bound for "
            f"{', '.join(bounds['missing'])}: the STL driver takes what other "
            "road users may do from the scenario, and has no default; give "
            "the document's parameters <kind>_lateral_speed_max_mps or "
            "<kind>_lateral_accel_max_mps2, and <kind>_decel_max_mps2"
        )
    config: dict[str, Any] = {"limits": {"max_curvature_per_m": curvature}}
    given = {p.name: p for p in document.parameters}
    for name, setting, end in (
        (EGO_DECEL_PARAMETER, "max_decel_mps2", "max"),
        (EGO_PACE_DECEL_PARAMETER, "pace_decel_mps2", "default"),
        (EGO_ACCEL_PARAMETER, "max_accel_mps2", "max"),
        (EGO_PACE_ACCEL_PARAMETER, "pace_accel_mps2", "default"),
    ):
        parameter = given.get(name)
        if parameter is None:
            continue
        value = getattr(parameter, end)
        if value is None:
            value = parameter.default
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ):
            config["limits"][setting] = float(value)
    if bounds["road_users"]:
        config["road_users"] = bounds["road_users"]
    return {"config": config}


class RunDirectoryRefused(FileExistsError):
    """The output directory's ``run/`` is not a previous preview's."""


class RunDirectoryUnwritable(OSError):
    """The output directory, its ``conf/`` or ``run/`` cannot be made or
    written: a file in its place, a path under a file, no permission."""


@dataclass
class PreviewResult:
    """What a preview run left, and what it decided."""

    #: The run's output directory (``hydra.run.dir``).
    run_dir: str
    #: The run's Rerun recording, when it wrote one.
    recording: Optional[str]
    #: The trajectory log the recording was converted from.
    trajectory: Optional[str]
    #: The run's result (``<scenario>_result.json``: ``passed``,
    #: ``message``, ``condition_statuses``...), as written; ``None`` when the
    #: run wrote none.
    result: Optional[dict[str, Any]]
    #: The exit status ``scenario`` ended with (0: it ran and passed).
    exit_status: int
    #: Every file the run wrote, relative to :attr:`run_dir`.
    files: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def preview_overrides(
    document: ScenarioDocument,
    run_dir: Path,
    *,
    backend: str,
    xodr_path: Optional[str] = None,
    lanelet2_path: Optional[str] = None,
    policy_settings: Optional[Path] = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """The ``scenario`` command line a preview of *document* runs.

    *xodr_path* and *lanelet2_path* replace the map files the document's map
    group names (the editor's map, written into the interpreter's file
    system); *policy_settings* is the STL driver's settings file
    (:func:`preview_policy_settings`, written by :func:`run_preview`); *extra*
    goes last, so it wins.

    Raises:
        OutputDirRefused: *run_dir* holds a ``${``
            (:func:`~..hydra_override.refuse_interpolation`).
    """
    from .hydra_config import run_map_group  # noqa: PLC0415

    overrides = [
        f"scenario={document.id}",
        f"map={run_map_group(document)}",
        "server=mini_carla",
        f"server.backend={backend}",
        "ego.entity=carla_driver",
        f"driver.policy={PREVIEW_POLICY}",
        "driver.transport=direct",
        # mini-carla renders nothing, and the STL driver reads no camera.
        "driver.cameras=[]",
        # The renderer data stays on: it is not rendering but the ground truth
        # the STL driver drives on (the other road users, the lights, the
        # speed limit, a set_speed's velocity limit); without it the ego
        # drives blind into the traffic.
        # The plan is tracked on its own clock (stl_driver/README.md).
        "driver.control.longitudinal_controller=time_indexed",
        "rerun.enabled=true",
        # No type check: a document's scenario is the framework's own
        # DeclarativeScenario, and ty is not installed everywhere (Pyodide).
        "typecheck=off",
        # Paths quoted: an apostrophe, a `#` or a `(` breaks Hydra's parse,
        # and a comma makes the value a sweep (#3663); the map paths' `${`
        # escaped, the run directory's refused (#3665).
        f"hydra.run.dir={quote_output_dir(run_dir, 'the run directory')}",
    ]
    if xodr_path is not None:
        overrides.append(f"map.xodr_path={quote_value(str(xodr_path))}")
    if lanelet2_path is not None:
        overrides.append(f"map.lanelet2_path={quote_value(str(lanelet2_path))}")
    if policy_settings is not None:
        overrides.append(f"driver.policy_settings={quote_value(str(policy_settings))}")
    if backend == "mini_carla":
        # Ports of its own: previews side by side (a test suite's, several
        # documents') would otherwise share one server on the default port
        # and its TrafficManager's, and fail.  An in-process simulator
        # listens on none (and Pyodide binds no socket).
        overrides.append("server.port=auto")
    overrides.extend(extra)
    return overrides


def _on_given_files(
    document: ScenarioDocument, xodr_path: Optional[str], lanelet2_path: Optional[str]
) -> ScenarioDocument:
    """*document*, on the map files given instead of the ones it names.

    With both files the run needs nothing else of the map, but it would still
    look for what the document names: a ``map.directory`` of the user's
    computer, a ``map.source`` to clone, a ``map.group`` of a package not
    installed here -- none of which a browser has.  Such a document is
    previewed as one whose own map is these files; any other, and one without
    both files, is returned as it is.
    """
    from .hydra_config import map_group_shipped  # noqa: PLC0415

    map_ref = document.map
    if xodr_path is None or lanelet2_path is None:
        return document
    if not (map_ref.source or map_ref.directory) and map_group_shipped(map_ref.group):
        return document
    given = document.model_copy(deep=True)
    given.map.source = None
    # The .osm itself, which map.directory may name (maps.resolve_directory):
    # the preview then ships the document's own map group, as an export does.
    given.map.directory = lanelet2_path
    given.map.xodr_path = xodr_path
    given.map.lanelet2_path = lanelet2_path
    return given


def _register(document: ScenarioDocument, conf_dir: Path) -> None:
    """Register *document*'s scenario as an exported package's ``register()`` does."""
    from .. import (  # noqa: PLC0415
        register_conf_dir,
        register_scenario_builder,
        register_scenario_document,
    )
    from .hydra_config import (  # noqa: PLC0415
        dump_map_group_config,
        dump_scenario_config,
        run_map_group,
    )

    scenarios = conf_dir / "scenario"
    scenarios.mkdir(parents=True, exist_ok=True)
    (scenarios / f"{document.id}.yaml").write_text(
        dump_scenario_config(document), encoding="utf-8"
    )
    map_config = dump_map_group_config(document)
    if map_config is not None:
        maps = conf_dir / "map"
        maps.mkdir(parents=True, exist_ok=True)
        (maps / f"{run_map_group(document)}.yaml").write_text(
            map_config, encoding="utf-8"
        )

    def build(
        ego: "EgoConfig",
        scenario_dict: dict[str, Any],
        spawn_pose: "Lanelet2Pose",
        ground_projection: "GroundProjectionConfig",
    ) -> "BaseScenario":
        from ..declarative import (  # noqa: PLC0415
            DeclarativeScenario,
            DeclarativeScenarioConfig,
        )

        return DeclarativeScenario(
            ego,
            spawn_pose=spawn_pose,
            config=DeclarativeScenarioConfig(**scenario_dict),
            ground_projection=ground_projection,
            document=document.model_copy(deep=True),
        )

    register_scenario_builder(document.id, build)
    register_scenario_document(document.id, lambda: document)
    register_conf_dir(conf_dir)


def _run_scenario(argv: list[str]) -> int:
    """``scenario`` on *argv*, in this interpreter; its exit status."""
    from ..examples import run  # noqa: PLC0415

    saved = sys.argv
    sys.argv = ["scenario", *argv]
    try:
        run.main()
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    finally:
        sys.argv = saved
    return 0


def _clear(path: Path) -> None:
    """Remove *path*, a previous preview's ``run/``, and create it afresh.

    Only a directory holding :data:`RUN_MARKER` (a regular file) is removed:
    anything else at *path* -- a directory a preview did not make, a file, a
    symbolic link, which is never followed -- is refused, untouched.

    Raises:
        RunDirectoryRefused: *path* is there and is not a preview's ``run/``.
    """
    marker = path / RUN_MARKER
    if path.is_symlink() or path.exists():
        if (
            path.is_symlink()
            or not path.is_dir()
            or marker.is_symlink()
            or not marker.is_file()
        ):
            raise RunDirectoryRefused(
                f"{path} is not a previous preview's run directory (no "
                f"{RUN_MARKER}): refusing to replace it; choose another output "
                "directory or remove it"
            )
        shutil.rmtree(path)
    path.mkdir(parents=True)
    marker.write_text("", encoding="utf-8")


def _outputs(run_dir: Path, exit_status: int) -> PreviewResult:
    from ..run_outputs import RECORDING_SUFFIX, TRAJECTORY_SUFFIX  # noqa: PLC0415

    files = sorted(
        str(p.relative_to(run_dir))
        for p in run_dir.rglob("*")
        if p.is_file() and p != run_dir / RUN_MARKER
    )
    recordings = sorted(run_dir.rglob(f"*{RECORDING_SUFFIX}"))
    trajectories = sorted(run_dir.rglob(f"*{TRAJECTORY_SUFFIX}"))
    result: Optional[dict[str, Any]] = None
    results = sorted(run_dir.rglob("*_result.json"))
    if results:
        result = json.loads(results[-1].read_text(encoding="utf-8"))
    return PreviewResult(
        run_dir=str(run_dir),
        recording=str(recordings[-1]) if recordings else None,
        trajectory=str(trajectories[-1]) if trajectories else None,
        result=result,
        exit_status=exit_status,
        files=files,
    )


def run_preview(
    document: ScenarioDocument,
    run_dir: Path,
    *,
    backend: str = "in_process",
    xodr_path: Optional[str] = None,
    lanelet2_path: Optional[str] = None,
    extra: Sequence[str] = (),
) -> PreviewResult:
    """Run *document* as the editor's preview does, writing into *run_dir*.

    Args:
        document: The scenario.
        run_dir: The run's output directory; its ``conf/`` holds the Hydra
            config written for the document, its ``run/`` the run's outputs.
            The ``run/`` a previous preview left is removed first, so the
            result reports only what this run wrote; a ``run/`` no preview
            made is refused (:class:`RunDirectoryRefused`), never removed. Two
            previews running at once into the same *run_dir* are not
            supported.  One whose path holds a ``${`` is refused
            (:class:`~..hydra_override.OutputDirRefused`) before anything is
            written.  One that cannot be made or written to is refused
            (:class:`RunDirectoryUnwritable`) before the run.
        backend: ``server.backend``: ``in_process`` (Pyodide) or
            ``mini_carla``.
        xodr_path: The OpenDRIVE map to run on, instead of the map group's.
        lanelet2_path: The Lanelet2 map to run on, instead of the group's.
            With both, the map the document names need not be here
            (:func:`_on_given_files`).
        extra: More ``key=value`` overrides, applied last.

    Raises:
        NoEgoTurning: The document's ego gives no turning radius
            (:func:`preview_policy_settings`); nothing is written.
        NoRoadUserBounds: The document lacks a road user's bound
            (:func:`preview_policy_settings`); nothing is written.
    """
    document = _on_given_files(document, xodr_path, lanelet2_path)
    run_dir = _prepare(document, run_dir)
    return _run(
        document,
        run_dir,
        backend=backend,
        xodr_path=xodr_path,
        lanelet2_path=lanelet2_path,
        extra=extra,
    )


def _prepare(document: ScenarioDocument, run_dir: Path) -> Path:
    """Set up *run_dir* for a run of *document*: what :func:`run_preview`
    does before the run.  Returns *run_dir*, resolved.

    Raises:
        NoEgoTurning: The document's ego gives no turning radius; nothing is
            written.
        NoRoadUserBounds: The document lacks a road user's bound; nothing is
            written.
        OutputDirRefused: *run_dir* holds a ``${``; nothing is written.
        RunDirectoryRefused: Its ``run/`` is not a previous preview's.
        RunDirectoryUnwritable: It, its ``run/`` or its ``conf/`` cannot be
            made or written.
    """
    run_dir = Path(run_dir).resolve()
    # Before anything is written (#3665).
    refuse_interpolation(run_dir / "run", "the preview's output directory")
    settings = preview_policy_settings(document)
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        _clear(run_dir / "run")
        _register(document, run_dir / "conf")
        (run_dir / "conf" / POLICY_SETTINGS).write_text(
            json.dumps(settings, allow_nan=False), encoding="utf-8"
        )
    except RunDirectoryRefused:
        raise
    except OSError as exc:
        # Only the output directory's own setup: an OSError in the run is
        # the run's, never reported as the directory's.
        where = (
            f"{exc.filename}: "
            if exc.filename is not None and Path(exc.filename) != run_dir
            else ""
        )
        raise RunDirectoryUnwritable(
            f"{run_dir}: cannot be written: {where}{exc.strerror or exc}"
        ) from exc
    return run_dir


def _run(
    document: ScenarioDocument,
    run_dir: Path,
    *,
    backend: str,
    xodr_path: Optional[str],
    lanelet2_path: Optional[str],
    extra: Sequence[str],
) -> PreviewResult:
    """The run of *document* in *run_dir*, set up by :func:`_prepare`."""
    status = _run_scenario(
        preview_overrides(
            document,
            run_dir / "run",
            backend=backend,
            xodr_path=xodr_path,
            lanelet2_path=lanelet2_path,
            policy_settings=run_dir / "conf" / POLICY_SETTINGS,
            extra=extra,
        )
    )
    return _outputs(run_dir / "run", status)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m autoware_carla_scenario.authoring.preview``: one preview run,
    its :class:`PreviewResult` printed as a JSON line.

    The JSON line is all the command prints on stdout: what the run prints or
    logs there (Hydra's console log, the resolved config) goes to stderr.  A
    document or an output directory it cannot use is one ``Error: ...`` line
    on stderr and exit status 1 (#3763).  Ctrl-C while the document is read
    or the run directory set up prints ``preview: interrupted`` and returns
    130.  Ctrl-C during the run is left to the run: ``scenario``'s ``main``
    prints ``scenario: interrupted`` and re-raises the ``KeyboardInterrupt``,
    which this lets through, so the process dies by ``SIGINT``
    (``examples/run.py``, ``_quiet_interrupt``).
    """
    from ..carla_release import CARLA_REF_ENV, client_ref_for_backend  # noqa: PLC0415
    from .document_cli import _DocumentError, _load  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("document", help="the Scenario IR document (YAML)")
    parser.add_argument("-o", "--output", required=True, help="the run directory")
    parser.add_argument(
        "--backend", default="mini_carla", choices=("mini_carla", "in_process")
    )
    parser.add_argument("--xodr", default=None, help="the OpenDRIVE map to run on")
    parser.add_argument("--osm", default=None, help="the Lanelet2 map to run on")
    parser.add_argument("overrides", nargs="*", help="more key=value overrides")
    # Intermixed, so the overrides may come after the options: parse_args
    # refuses them there on Python 3.10 and the earlier 3.12 releases.
    args = parser.parse_intermixed_args(argv)
    # The client the backend speaks, selected before anything imports
    # typesafe_carla (carla_release): importing this package selected CARLA
    # 1.0's, which mini-carla does not speak. Once typesafe_carla is loaded
    # the client is the one it loaded, and the run's check says if it is not.
    ref = client_ref_for_backend(args.backend)
    if ref is not None and "typesafe_carla.carla" not in sys.modules:
        os.environ[CARLA_REF_ENV] = ref
    try:
        # Read as scenario-document reads it: its errors are the document's.
        document = _on_given_files(_load(args.document), args.xodr, args.osm)
        run_dir = _prepare(document, Path(args.output))
    except (
        _DocumentError,
        NoEgoTurning,
        NoRoadUserBounds,
        RunDirectoryRefused,
        RunDirectoryUnwritable,
        OutputDirRefused,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    except KeyboardInterrupt:
        # Before the run: nothing of the run's to stop, and no traceback.
        print("preview: interrupted", file=sys.stderr)  # noqa: T201
        return 130
    # Hydra's console handler writes to the sys.stdout it finds when the run
    # configures logging: the redirected one, so stderr.  A KeyboardInterrupt
    # from the run is the run's (scenario: interrupted, death by SIGINT).
    with contextlib.redirect_stdout(sys.stderr):
        result = _run(
            document,
            run_dir,
            backend=args.backend,
            xodr_path=args.xodr,
            lanelet2_path=args.osm,
            extra=args.overrides,
        )
    print(result.to_json())  # noqa: T201
    # A scenario that fails is a result; a run that left none is an error.
    return 0 if result.result is not None else 1


if __name__ == "__main__":
    sys.exit(main())
