"""The preview worker's side of Python: set up once, then run documents.

The worker (``worker.ts``) loads Pyodide and the bundled wheels, writes this
file and ``grpc_stub.py`` into ``/preview/`` and runs it; then each run calls
:func:`run` (through :func:`call`) with the document and the map files it wrote, and
:func:`prune_derived` before the worker saves :func:`derived_dir` to
IndexedDB.  The run itself is
the framework's (:mod:`autoware_carla_scenario.authoring.preview`): this file
only prepares the interpreter for it.  ``web_editor/pyodide/run.mjs`` runs
the same file under Node.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

ROOT = Path("/preview")
RUN_DIR = ROOT / "run"


def call(answer_path: str, name: str, *args: object) -> bool:
    """Call this module's function *name*, leaving the string it returns, or
    its traceback, in the file *answer_path*; whether it returned.

    A long string returned to JavaScript arrives as garbage once the wasm heap
    is past 2 GiB, which a run on a city-sized map reaches; a file does not."""
    try:
        answer, returned = globals()[name](*args), True
    except Exception:
        answer, returned = traceback.format_exc(), False
    Path(answer_path).write_text(answer, encoding="utf-8")
    return returned


def _install_grpc_stub() -> bool:
    """TEMPORARY: stand grpc_stub.py in for ``grpc``, which the direct
    driver transport's modules import and Pyodide has no build of (see
    grpc_stub.py).  Whether it did."""
    if importlib.util.find_spec("grpc") is not None:
        return False
    stub_dir = ROOT / "stubs" / "grpc"
    stub_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "grpc_stub.py", stub_dir / "__init__.py")
    if str(ROOT / "stubs") not in sys.path:
        sys.path.append(str(ROOT / "stubs"))
    return True


def setup() -> str:
    """Prepare the interpreter; what it set up, as JSON."""
    # The run's home and temporary files live in the in-memory file system.
    os.environ.setdefault("HOME", "/home/pyodide")
    # No crash reports leave the browser.
    os.environ["SENTRY_DSN"] = ""
    return json.dumps(
        {
            "grpc_stub": _install_grpc_stub(),
        }
    )


def derived_dir() -> str:
    """Where the framework keeps what it derives from a map
    (``maps.cache.DERIVED_SUBDIR``), which the worker keeps in IndexedDB
    across page loads.  Read after :func:`setup`, which sets the
    home it lies under."""
    from autoware_carla_scenario.maps.cache import DERIVED_SUBDIR, map_root

    return str(map_root() / DERIVED_SUBDIR)


def prune_derived(budget_bytes: int) -> str:
    """Keep :func:`derived_dir` within *budget_bytes*, the least recently
    used files (the oldest mtime)
    removed first: walking from the newest, the first file that does not fit
    and every file older than it go, even a smaller one that would still fit.
    What it kept and removed, as JSON."""
    root = Path(derived_dir())
    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    kept = 0
    removed: list[str] = []
    full = False
    for path in files:
        size = path.stat().st_size
        if not full and kept + size <= budget_bytes:
            kept += size
        else:
            full = True
            path.unlink()
            removed.append(str(path.relative_to(root)))
    return json.dumps({"kept_bytes": kept, "removed": removed})


def relabel(trajectory_path: str, light_labels: bool) -> str:
    """Convert the last run's trajectory log at *trajectory_path* again, with
    the traffic lights' labels shown in the 3D view as the recording opens,
    or hidden (``traffic_light_labels``); the new recording's path.

    The log names the map the run drew (``/preview/maps/map.osm``), which is
    still there."""
    import autoware_carla_scenario_rerun as converter

    out = RUN_DIR / ("labels.rrd" if light_labels else "no-labels.rrd")
    converter.convert(trajectory_path, str(out), traffic_light_labels=light_labels)
    return str(out)


def run(document_path: str, xodr_path: str, lanelet2_path: str) -> str:
    """Run the document at *document_path* on the map files given; the
    :class:`~autoware_carla_scenario.authoring.preview.PreviewResult` as JSON."""
    from autoware_carla_scenario.authoring.persistence import load_document
    from autoware_carla_scenario.authoring.preview import run_preview

    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    result = run_preview(
        load_document(document_path),
        RUN_DIR,
        backend="in_process",
        xodr_path=xodr_path,
        lanelet2_path=lanelet2_path,
    )
    return result.to_json()


def upgrade(package_dir: str, template_json: str) -> str:
    """Upgrade the exported package written at *package_dir* to this
    framework, in place, locking it from the release's lock template
    (``authoring.package_lock``) as there is no uv here: what changed, as
    JSON (:class:`~autoware_carla_scenario.authoring.package_upgrade.UpgradeResult`)."""
    from autoware_carla_scenario.authoring.package_lock import LockTemplate
    from autoware_carla_scenario.authoring.package_upgrade import upgrade_package

    result = upgrade_package(
        package_dir, lock_template=LockTemplate.from_json(template_json)
    )
    return json.dumps(
        {
            "document_format": list(result.document_format),
            "framework": list(result.framework),
            "added": result.added,
            "updated": result.updated,
            "removed": result.removed,
            "warnings": result.warnings,
        }
    )


def compare(before_dir: str, after_dir: str) -> str:
    """Compare the run in *before_dir* with the one in *after_dir*
    (``authoring.run_comparison``), as JSON."""
    from autoware_carla_scenario.authoring.run_comparison import compare_runs

    return compare_runs(before_dir, after_dir).to_json()


def import_ssv2(
    scenario_path: str,
    lanelet2_path: str,
    xodr_path: str,
    map_json: str,
    catalog_dir: str,
) -> str:
    """Convert the scenario_simulator_v2 scenario at *scenario_path*
    (``autoware_carla_scenario.ssv2``) on the map files given; the documents,
    as the Scenario IR's YAML, and what the conversion said, as JSON.

    *map_json* is the document's map block (``group`` / ``name``, or the
    file names the editor knows the map by); *catalog_dir* holds the files
    the scenario may name besides itself: its catalogs, and a distribution's
    scenario."""
    from autoware_carla_scenario.authoring.persistence import dump_document_yaml
    from autoware_carla_scenario.ssv2 import MapFiles, convert_text

    named = json.loads(map_json)
    others = sorted(Path(catalog_dir).iterdir()) if Path(catalog_dir).is_dir() else []
    referenced = {p.name: p.read_text(encoding="utf-8") for p in others}
    path = Path(scenario_path)
    conversions = convert_text(
        path.read_text(encoding="utf-8"),
        path.name,
        referenced=referenced,
        map_files=MapFiles(
            group=named.get("group"),
            name=named.get("name"),
            lanelet2=lanelet2_path,
            xodr=xodr_path,
            write_paths=False,
        ),
        catalog_files=[
            str(p) for p in others if p.suffix in (".xosc", ".yaml", ".yml")
        ],
    )
    # A map of the user's own is named by its files, as the editor writes it.
    paths = {k: named[k] for k in ("lanelet2_path", "xodr_path") if named.get(k)}

    def named_map(document: Any) -> Any:
        if not paths:
            return document
        return document.model_copy(
            update={"map": document.map.model_copy(update=paths)}
        )

    return json.dumps(
        [
            {
                "document": dump_document_yaml(named_map(c.document)),
                "diagnostics": [
                    {"severity": d.severity, "path": d.path, "message": d.message}
                    for d in c.diagnostics
                ],
            }
            for c in conversions
        ]
    )
