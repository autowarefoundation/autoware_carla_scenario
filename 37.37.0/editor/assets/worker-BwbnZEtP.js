async function e(e){let t=new Uint8Array(e,0,Math.min(2,e.byteLength));if(t[0]===31&&t[1]===139){let t=new Blob([e]).stream().pipeThrough(new DecompressionStream(`gzip`));return new Uint8Array(await new Response(t).arrayBuffer())}return new Uint8Array(e)}const t=`map_projector_info.yaml`,n=`/preview/answer.txt`;function r(e,t,r,...i){let a=t.call(n,r,...i),o=e.FS.readFile(n,{encoding:`utf8`});if(!a)throw Error(o);return o}const i=64*2**20;function a(e,t){return new Promise((n,r)=>e.syncfs(t,e=>e?r(e):n()))}var o=class e{fs;log;saving=Promise.resolve();constructor(e,t){this.fs=e,this.log=t}static async open(t,n,r){let i=t.filesystems.IDBFS;if(!i||typeof indexedDB>`u`)return r(`derived cache: no IndexedDB, kept in memory`),null;let o=!1;try{t.mkdirTree(n),t.mount(i,{},n),o=!0,await a(t,!0)}catch(e){if(r(`derived cache: IndexedDB not used (${String(e)}), kept in memory`),o)try{t.unmount(n)}catch{}return null}return r(`derived cache: ${n} read from IndexedDB`),new e(t,r)}save(e){return this.saving=this.saving.then(async()=>{try{this.log(`derived cache: pruned ${e()}`),await a(this.fs,!1)}catch(e){this.log(`derived cache: not saved (${String(e)})`)}}),this.saving}settled(){return this.saving}},s=`"""The preview worker's side of Python: set up once, then run documents.

The worker (\`\`worker.ts\`\`) loads Pyodide and the bundled wheels, writes this
file and \`\`grpc_stub.py\`\` into \`\`/preview/\`\` and runs it; then each run calls
:func:\`run\` (through :func:\`call\`) with the document and the map files it wrote, and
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
    (\`\`maps.cache.DERIVED_SUBDIR\`\`), which the worker keeps in IndexedDB
    across page loads.  Read after :func:\`setup\`, which sets the
    home it lies under."""
    from autoware_carla_scenario.maps.cache import DERIVED_SUBDIR, map_root

    return str(map_root() / DERIVED_SUBDIR)


def prune_derived(budget_bytes: int) -> str:
    """Keep :func:\`derived_dir\` within *budget_bytes*, the least recently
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


def upgrade(package_dir: str, template_json: str) -> str:
    """Upgrade the exported package written at *package_dir* to this
    framework, in place, locking it from the release's lock template
    (\`\`authoring.package_lock\`\`) as there is no uv here: what changed, as
    JSON (:class:\`~autoware_carla_scenario.authoring.package_upgrade.UpgradeResult\`)."""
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
    (\`\`authoring.run_comparison\`\`), as JSON."""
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
    (\`\`autoware_carla_scenario.ssv2\`\`) on the map files given; the documents,
    as the Scenario IR's YAML, and what the conversion said, as JSON.

    *map_json* is the document's map block (\`\`group\`\` / \`\`name\`\`, or the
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
`,c=`"""TEMPORARY: the part of grpcio's Python API the in-process driver channel uses.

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
`;let l=[];function u(e){l.push(e),l.length>800&&(l=l.slice(-400))}let d=null;async function f(e,t,n){d??=p(e,t,n);try{return await d}catch(e){throw d=null,e}}async function p(e,t,n=!0){t(`Loading Python (Pyodide)…`);let r=await fetch(`${e}bundle.json`);if(!r.ok)throw Error(`The preview's Python bundle is not on this site (${e}bundle.json: HTTP ${r.status}). Build it with web_editor/pyodide/bundle.py (web_editor/DESIGN.md).`);let i=await r.json(),a=function(e,t){return{indexURL:t.index_url??e,lockFileURL:`${e}pyodide-lock.json`,packageBaseUrl:e}}(e,i),{loadPyodide:l}=await import(
/* @vite-ignore */
`${a.indexURL}pyodide.mjs`),d=await l({...a,stdout:u,stderr:u});t(`Installing the framework and its dependencies…`),await d.loadPackage(i.roots,{messageCallback:e=>{u(e),e.startsWith(`Loading `)&&t(e)}}),d.FS.mkdirTree(`/preview/maps`),d.FS.writeFile(`/preview/boot.py`,s),d.FS.writeFile(`/preview/grpc_stub.py`,c),d.runPython(`import sys; sys.path.insert(0, '/preview')`);let f=d.pyimport(`boot`);return u(`setup: ${f.setup()}`),n?(t(`Reading the map's cached data…`),{py:d,boot:f,cache:await o.open(d.FS,f.derived_dir(),u)}):{py:d,boot:f,cache:null}}async function m(e){if(!d)throw Error(`no run to convert again`);let{py:t,boot:n}=await d;return t.FS.readFile(r(t,n,`relabel`,e.trajectory,e.lightLabels)).slice()}const h=`/preview/maps/${t}`;async function g(t,n){let{py:a,boot:o,cache:s}=await f(t.wheels,n,t.cache??!0);await s?.settled(),l=[],a.FS.writeFile(`/preview/document.yaml`,t.document),a.FS.writeFile(`/preview/maps/map.xodr`,t.xodr),a.FS.writeFile(`/preview/maps/map.osm`,await e(t.osm)),t.projector===null?a.runPython(`import pathlib; pathlib.Path("${h}").unlink(missing_ok=True)`):a.FS.writeFile(h,t.projector),n(`Running the scenario…`);let c=JSON.parse(r(a,o,`run`,`/preview/document.yaml`,`/preview/maps/map.xodr`,`/preview/maps/map.osm`)),u=c.recording?a.FS.readFile(c.recording).slice():null;s?.save(()=>r(a,o,`prune_derived`,i));let d={};if(t.returnRun)for(let e of[c.trajectory,_(c)])e&&(d[e.split(`/`).pop()]=a.FS.readFile(e,{encoding:`utf8`}));return{result:c,recording:u,log:l.slice(-400).join(`
`),...t.returnRun?{run:d}:{}}}function _(e){let t=e.files.find(e=>e.endsWith(`_result.json`));return t?`${e.run_dir}/${t}`:null}function v(e,t){e.runPython(`import shutil; shutil.rmtree(${JSON.stringify(t)}, ignore_errors=True)`)}const y=`/upgrade/package`;async function b(e,t){let{py:n,boot:i}=await f(e.wheels,t,!0);v(n,y);for(let[t,r]of Object.entries(e.files)){let e=`${y}/${t}`;n.FS.mkdirTree(e.slice(0,e.lastIndexOf(`/`))),n.FS.writeFile(e,r)}t(`Upgrading the package…`),l=[];let a=r(n,i,`upgrade`,y,e.template),o=JSON.parse(a),s={};for(let e of[...o.added,...o.updated])s[e]=n.FS.readFile(`${y}/${e}`).slice();return{summary:a,files:s}}async function x(e){if(!d)throw Error(`no run to compare with`);let{py:t,boot:n}=await d,i=`/compare/before`;v(t,i),t.FS.mkdirTree(i);for(let[n,r]of Object.entries(e.before)){if(n.includes(`/`))throw Error(`not a file name: ${n}`);t.FS.writeFile(`${i}/${n}`,r)}return r(t,n,`compare`,i,`/preview/run`)}const S=`/import`;async function C(n,i){let{py:a}=await f(n.wheels,i,!0),o=(await d)?.boot;v(a,S),a.FS.mkdirTree(`${S}/others`),a.FS.mkdirTree(`${S}/maps`);for(let e of[n.name,...Object.keys(n.others)])if(e.includes(`/`))throw Error(`not a file name: ${e}`);for(let[e,t]of Object.entries(n.others))a.FS.writeFile(`${S}/others/${e}`,t);return a.FS.writeFile(`${S}/${n.name}`,n.scenario),a.FS.writeFile(`${S}/maps/map.osm`,await e(n.osm)),a.FS.writeFile(`${S}/maps/map.xodr`,n.xodr),n.projector!==null&&a.FS.writeFile(`${S}/maps/${t}`,n.projector),i(`Converting the scenario…`),l=[],r(a,o,`import_ssv2`,`${S}/${n.name}`,`${S}/maps/map.osm`,`${S}/maps/map.xodr`,JSON.stringify(n.map),`${S}/others`)}function w(e){return e instanceof Error?e.message:typeof e==`string`?e:JSON.stringify(e)}self.onmessage=async e=>{let t=e.data,n=(e,t=[])=>self.postMessage(e,t);try{let e=e=>n({type:`progress`,id:t.id,message:e});if(t.type===`upgrade`){let r=await b(t,e);n({type:`upgraded`,id:t.id,...r},Object.values(r.files).map(e=>e.buffer));return}if(t.type===`compare`){n({type:`compared`,id:t.id,comparison:await x(t)});return}if(t.type===`import_ssv2`){n({type:`imported`,id:t.id,conversions:await C(t,e)});return}if(t.type===`relabel`){let e=await m(t);n({type:`recording`,id:t.id,recording:e},[e.buffer]);return}let r=await g(t,e);n({type:`ok`,id:t.id,...r},r.recording?[r.recording.buffer]:[])}catch(e){n({type:`error`,id:t.id,message:`${w(e)}
${l.slice(-40).join(`
`)}`})}};