async function e(e){let t=new Uint8Array(e,0,Math.min(2,e.byteLength));if(t[0]===31&&t[1]===139){let t=new Blob([e]).stream().pipeThrough(new DecompressionStream(`gzip`));return new Uint8Array(await new Response(t).arrayBuffer())}return new Uint8Array(e)}const t=64*2**20;function n(e,t){return new Promise((n,r)=>e.syncfs(t,e=>e?r(e):n()))}var r=class e{fs;log;saving=Promise.resolve();constructor(e,t){this.fs=e,this.log=t}static async open(t,r,i){let a=t.filesystems.IDBFS;if(!a||typeof indexedDB>`u`)return i(`derived cache: no IndexedDB, kept in memory`),null;let o=!1;try{t.mkdirTree(r),t.mount(a,{},r),o=!0,await n(t,!0)}catch(e){if(i(`derived cache: IndexedDB not used (${String(e)}), kept in memory`),o)try{t.unmount(r)}catch{}return null}return i(`derived cache: ${r} read from IndexedDB`),new e(t,i)}save(e){return this.saving=this.saving.then(async()=>{try{this.log(`derived cache: pruned ${e()}`),await n(this.fs,!1)}catch(e){this.log(`derived cache: not saved (${String(e)})`)}}),this.saving}settled(){return this.saving}},i=`"""The preview worker's side of Python: set up once, then run documents.

The worker (\`\`worker.ts\`\`) loads Pyodide and the bundled wheels, writes this
file, \`\`grpc_stub.py\`\` and \`\`matplotlib_stub.py\`\` into \`\`/preview/\`\` and runs it; then each run calls
:func:\`run\` with the document and the map files it wrote, and
:func:\`prune_derived\` before the worker saves :func:\`derived_dir\` to
IndexedDB.  The run itself is
the framework's (:mod:\`autoware_carla_scenario.authoring.preview\`): this file
only prepares the interpreter for it.  \`\`web_editor/pyodide/run.mjs\`\` runs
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
    """TEMPORARY: stand grpc_stub.py in for \`\`grpc\`\`, which the direct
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
    """Stand matplotlib_stub.py in for \`\`matplotlib\`\`, which pyxodr imports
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


def derived_dir() -> str:
    """Where the framework keeps what it derives from a map (the OpenDRIVE
    roads pyxodr builds, the Lanelet2 z offset), which the worker keeps in
    IndexedDB across page loads.  Read after :func:\`setup\`, which sets the
    home it lies under."""
    from autoware_carla_scenario.maps.cache import DERIVED_SUBDIR, map_root

    return str(map_root() / DERIVED_SUBDIR)


def prune_derived(budget_bytes: int) -> str:
    """Keep :func:\`derived_dir\` within *budget_bytes*: remove the least
    recently used files (the oldest mtime: a cache entry read is touched)
    until the rest fit.  What it kept and removed, as JSON."""
    root = Path(derived_dir())
    files = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    kept = 0
    removed: list[str] = []
    for path in files:
        size = path.stat().st_size
        if kept + size <= budget_bytes:
            kept += size
        else:
            path.unlink()
            removed.append(str(path.relative_to(root)))
    return json.dumps({"kept_bytes": kept, "removed": removed})


def relabel(trajectory_path: str, light_labels: bool) -> str:
    """Convert the last run's trajectory log at *trajectory_path* again, with
    the traffic lights' labels shown in the 3D view as the recording opens,
    or hidden (\`\`traffic_light_labels\`\`); the new recording's path.

    The log names the map the run drew (\`\`/preview/maps/map.osm\`\`), which is
    still there."""
    import autoware_carla_scenario_rerun as converter

    out = RUN_DIR / ("labels.rrd" if light_labels else "no-labels.rrd")
    converter.convert(trajectory_path, str(out), traffic_light_labels=light_labels)
    return str(out)


def run(document_path: str, xodr_path: str, lanelet2_path: str) -> str:
    """Run the document at *document_path* on the map files given; the
    :class:\`~autoware_carla_scenario.authoring.preview.PreviewResult\` as JSON."""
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
`,a=`"""TEMPORARY: the part of grpcio's Python API the in-process driver channel uses.

grpcio has no Pyodide build.  The preview reaches the STL driver directly
(\`\`driver.transport=direct\`\`: carla_driver_interface's \`\`InProcessChannel\`\`),
through no socket and no gRPC runtime, but the modules on that path import
\`\`grpc\`\` all the same, for the base classes, \`\`StatusCode\`\`, \`\`RpcError\`\` and
the generated stubs' helpers: carla-driver-interface 2.9.0's \`\`service\`\`,
\`\`inprocess\`\` and \`\`contract\`\` modules (only its \`\`protocol\`\` module imports
without grpcio), and the framework's own \`\`driver/egodriver_client.py\`\`.
The worker installs this module as \`\`grpc\`\` only when no \`\`grpc\`\` is
importable (boot.py).  Remove it once those modules import without grpcio.

Nothing here talks to a network: \`\`insecure_channel\`\` and \`\`server\`\` raise.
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
`,o=`"""matplotlib, as far as the preview needs it: names, and nothing to draw.

pyxodr, which the framework reads OpenDRIVE maps with, imports
\`\`matplotlib.pyplot\`\` (and \`\`patches\`\` and \`\`text\`\`) at the top of its road
modules, for its \`\`plot*\`\` methods and their \`\`plt.Axes\`\` annotations.  The
preview never plots, so the bundle leaves matplotlib and its dependency
closure out (about 9 MB: web_editor/pyodide/bundle.py, \`\`EXCLUDED\`\`) and the
worker installs this module as \`\`matplotlib\`\` when no \`\`matplotlib\`\` is
importable (boot.py).

Every name these modules are asked for is a class that cannot be used:
subclassing it or naming it in an annotation works, and creating one or
calling it raises, so a run that does plot fails with a message saying why.
"""

from __future__ import annotations

import sys
import types
from typing import Any, NoReturn

__version__ = "0.0.0+acs-preview-stub"

#: The submodules pyxodr imports.
SUBMODULES = ("pyplot", "patches", "text")


def _unavailable(qualname: str) -> NoReturn:
    raise RuntimeError(
        f"{qualname}: matplotlib is not installed in the Scenario Editor's "
        "preview (nothing in a preview run plots)"
    )


class _Unavailable:
    """A matplotlib name: usable as a base class or an annotation only."""

    _qualname = "matplotlib"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _unavailable(type(self)._qualname)


def _name(module: str, attr: str) -> type:
    qualname = f"{module}.{attr}"
    return type(attr, (_Unavailable,), {"_qualname": qualname, "__module__": module})


def _module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    cache: dict[str, type] = {}

    def __getattr__(attr: str) -> type:
        if attr.startswith("__"):
            raise AttributeError(attr)
        if attr not in cache:
            cache[attr] = _name(name, attr)
        return cache[attr]

    module.__getattr__ = __getattr__  # type: ignore[method-assign]
    return module


for _sub in SUBMODULES:
    _full = f"{__name__}.{_sub}"
    sys.modules[_full] = _module(_full)
    globals()[_sub] = sys.modules[_full]
`;let s=[];function c(e){s.push(e),s.length>800&&(s=s.slice(-400))}let l=null;async function u(e,t){t(`Loading Python (Pyodide)…`);let n=await fetch(`${e}bundle.json`);if(!n.ok)throw Error(`The preview's Python bundle is not on this site (${e}bundle.json: HTTP ${n.status}). Build it with web_editor/pyodide/bundle.py (web_editor/DESIGN.md).`);let s=await n.json(),l=function(e,t){return{indexURL:t.index_url??e,lockFileURL:`${e}pyodide-lock.json`,packageBaseUrl:e}}(e,s),{loadPyodide:u}=await import(
/* @vite-ignore */
`${l.indexURL}pyodide.mjs`),d=await u({...l,stdout:c,stderr:c});t(`Installing the framework and its dependencies…`),await d.loadPackage(s.roots,{messageCallback:e=>{c(e),e.startsWith(`Loading `)&&t(e)}}),d.FS.mkdirTree(`/preview/maps`),d.FS.writeFile(`/preview/boot.py`,i),d.FS.writeFile(`/preview/grpc_stub.py`,a),d.FS.writeFile(`/preview/matplotlib_stub.py`,o),d.runPython(`import sys; sys.path.insert(0, '/preview')`);let f=d.pyimport(`boot`);return c(`setup: ${f.setup()}`),t(`Reading the map's cached data…`),{py:d,boot:f,cache:await r.open(d.FS,f.derived_dir(),c)}}async function d(e){if(!l)throw Error(`no run to convert again`);let{py:t,boot:n}=await l;return t.FS.readFile(n.relabel(e.trajectory,e.lightLabels)).slice()}async function f(n,r){l??=u(n.wheels,r);let i;try{i=await l}catch(e){throw l=null,e}let{py:a,boot:o,cache:c}=i;await c?.settled(),s=[],a.FS.writeFile(`/preview/document.yaml`,n.document),a.FS.writeFile(`/preview/maps/map.xodr`,n.xodr),a.FS.writeFile(`/preview/maps/map.osm`,await e(n.osm)),r(`Running the scenario…`);let d=JSON.parse(o.run(`/preview/document.yaml`,`/preview/maps/map.xodr`,`/preview/maps/map.osm`)),f=d.recording?a.FS.readFile(d.recording).slice():null;return c?.save(()=>o.prune_derived(t)),{result:d,recording:f,log:s.slice(-400).join(`
`)}}function p(e){return e instanceof Error?e.message:typeof e==`string`?e:JSON.stringify(e)}self.onmessage=async e=>{let t=e.data,n=(e,t=[])=>self.postMessage(e,t);try{if(t.type===`relabel`){let e=await d(t);n({type:`recording`,id:t.id,recording:e},[e.buffer]);return}let e=await f(t,e=>n({type:`progress`,id:t.id,message:e}));n({type:`ok`,id:t.id,...e},e.recording?[e.recording.buffer]:[])}catch(e){n({type:`error`,id:t.id,message:`${p(e)}
${s.slice(-40).join(`
`)}`})}};