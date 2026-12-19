"""The preview worker's side of Python: set up once, then run documents.

The worker (``worker.ts``) loads Pyodide and the bundled wheels, writes this
file, ``grpc_stub.py`` and ``matplotlib_stub.py`` into ``/preview/`` and runs it; then each run calls
:func:`run` with the document and the map files it wrote.  The run itself is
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
from pathlib import Path

ROOT = Path("/preview")
RUN_DIR = ROOT / "run"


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


def _install_matplotlib_stub() -> bool:
    """Stand matplotlib_stub.py in for ``matplotlib``, which pyxodr imports
    for plotting only and the bundle leaves out (see matplotlib_stub.py).
    Whether it did."""
    if importlib.util.find_spec("matplotlib") is not None:
        return False
    stub_dir = ROOT / "stubs" / "matplotlib"
    stub_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "matplotlib_stub.py", stub_dir / "__init__.py")
    if str(ROOT / "stubs") not in sys.path:
        sys.path.append(str(ROOT / "stubs"))
    # The finder for stubs/ may have listed it before the directory above
    # was made (find_spec, within the file system's mtime resolution).
    importlib.invalidate_caches()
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
            "matplotlib_stub": _install_matplotlib_stub(),
        }
    )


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
