"""``scenario-alpasim``: run a driver policy in AlpaSim, NVIDIA's simulator.

A policy written for the ``carla_driver`` ego speaks AlpaSim's own driver contract,
so AlpaSim can drive it too. What that takes is described in one YAML file, a
:class:`DriverFile`, which lives with the policy::

    policy: my_policy.driver:MyPolicy
    install: [./my_policy]

``scenario-alpasim FILE`` builds an image that serves the policy (with
``carla_driver_interface.alpasim``), writes the driver config AlpaSim's wizard reads,
and starts the wizard. AlpaSim is not on PyPI, and its wizard mounts its own source
tree into the containers it starts, so it cannot be a dependency: the command keeps a
checkout of a fixed commit instead, made on first use. See
``docs/tutorial_autoe2e_alpasim.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml
from carla_driver_interface.alpasim import (
    DEFAULT_BASE_IMAGE,
    ImageSpec,
    WizardDriverConfig,
    build_image,
    default_context_dir,
    parse_policy_args,
    write_wizard_config,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .utils.cache_dir import user_cache_dir

__all__ = ["ALPASIM_COMMIT", "DriverFile", "RemoteFile", "load_driver_file", "main"]

logger = logging.getLogger(__name__)

ALPASIM_REPO = "https://github.com/NVlabs/alpasim.git"
#: The AlpaSim revision the generated config is tested against.
ALPASIM_COMMIT = "affc2eab209fa43bdfa2f26c0f8d437922d78a68"
#: AlpaSim's own default scene.
DEFAULT_SCENE = "clipgt-01d503d4-449b-46fc-8d78-9085e70d3554"

_TOOLS = ("git", "uv", "cargo", "docker")


class _Error(Exception):
    """A problem to report in one line."""


class RemoteFile(BaseModel):
    """A file to download once and mount into the policy's container."""

    model_config = ConfigDict(extra="forbid")

    url: str
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class DriverFile(BaseModel):
    """What it takes to run one policy in AlpaSim. Local paths are relative to the file."""

    model_config = ConfigDict(extra="forbid")

    #: ``package.module:Class``, a ``BaseDriver``.
    policy: str
    policy_args: dict[str, Any] = Field(default_factory=dict)
    #: pip requirements of the image. One that starts with ``.`` or ``/`` is a local
    #: project directory or wheel.
    install: list[str] = Field(default_factory=list)
    #: Debian packages of the image.
    apt: list[str] = Field(default_factory=list)
    base_image: str = DEFAULT_BASE_IMAGE
    #: ``HOST:CONTAINER[:ro]``, for code that is not a pip package, say.
    mounts: list[str] = Field(default_factory=list)
    environment: dict[str, str] = Field(default_factory=dict)
    #: Downloads, weights say, by their path in the container.
    files: dict[str, RemoteFile] = Field(default_factory=dict)
    #: AlpaSim's ``runtime`` settings: the cameras to render, the time the ego follows
    #: the recording before the policy drives, ...
    runtime: dict[str, Any] = Field(default_factory=dict)
    scenes: list[str] = Field(default_factory=lambda: [DEFAULT_SCENE], min_length=1)


def load_driver_file(path: Path) -> DriverFile:
    """Read *path*, with its local paths made absolute."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    driver = DriverFile.model_validate(data)
    base = path.resolve().parent
    driver.install = [
        str((base / item).resolve()) if item.startswith((".", "/")) else item
        for item in driver.install
    ]
    mounts = []
    for mount in driver.mounts:
        host, separator, container = mount.partition(":")
        if not separator or not container.startswith("/"):
            raise ValueError(f"mount {mount!r} is not HOST:CONTAINER[:ro]")
        mounts.append(f"{(base / Path(host).expanduser()).resolve()}:{container}")
    driver.mounts = mounts
    return driver


def _merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in over.items():
        current = base.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            _merge(current, value)
        else:
            base[key] = value
    return base


def write_config(
    driver: DriverFile, name: str, image: str, files: Mapping[str, Path], out: Path
) -> None:
    """Write the wizard's ``driver=<name>`` config group for *driver* under *out*."""
    written = write_wizard_config(
        WizardDriverConfig(
            name=name,
            image=image,
            policy=driver.policy,
            policy_args=driver.policy_args,
            volumes=[
                *driver.mounts,
                *(f"{host}:{path}:ro" for path, host in files.items()),
            ],
            environment=driver.environment,
        ),
        out,
    )
    if driver.runtime:
        service = next(p for p in written if p.name == f"{name}_service.yaml")
        document = yaml.safe_load(service.read_text(encoding="utf-8"))
        _merge(document, {"runtime": driver.runtime})
        # Hydra reads the package header from the first line only.
        service.write_text(
            "# @package _global_\n" + yaml.safe_dump(document, sort_keys=False),
            encoding="utf-8",
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(remote: RemoteFile, cache: Path) -> Path:
    """The local copy of *remote*, downloaded unless *cache* has it already."""
    target = cache / remote.sha256
    if target.is_file():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{remote.sha256}.{os.getpid()}.part"
    logger.info("downloading %s", remote.url)
    try:
        with urllib.request.urlopen(remote.url) as source, partial.open("wb") as sink:
            shutil.copyfileobj(source, sink, 1 << 20)
        found = _sha256(partial)
        if found != remote.sha256:
            raise _Error(f"{remote.url} has SHA-256 {found}, expected {remote.sha256}")
        partial.replace(target)
    except OSError as exc:
        raise _Error(f"cannot download {remote.url}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return target


def _run(command: list[str], cwd: Optional[Path] = None) -> None:
    env = dict(os.environ)
    # AlpaSim's scripts install into the active environment, which must be its own.
    env.pop("VIRTUAL_ENV", None)
    # Its LFS files are test data; the scenes come from Hugging Face.
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    try:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        raise _Error(f"{command[0]} failed (exit status {exc.returncode})") from exc


def prepare_alpasim(root: Path) -> None:
    """Clone and set up AlpaSim at *root*. A checkout already there is kept as it is."""
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--no-checkout", ALPASIM_REPO, str(root)])
        _run(["git", "checkout", "--quiet", ALPASIM_COMMIT], cwd=root)
    if not (root / ".venv" / "bin" / "alpasim_wizard").exists():
        # The script refuses to be executed, and reports most failures as warnings.
        _run(["bash", "-c", "source ./setup_local_env.sh"], cwd=root)
        if not (root / ".venv" / "bin" / "alpasim_wizard").exists():
            raise _Error(f"AlpaSim's setup_local_env.sh failed in {root}, see above")


def _check_host() -> None:
    missing = [tool for tool in _TOOLS if shutil.which(tool) is None]
    if missing:
        raise _Error(f"not installed: {', '.join(missing)}")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise _Error("docker does not answer: is it running, and may you use it?")
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    if not os.environ.get("HF_TOKEN") and not (Path(home) / "token").is_file():
        raise _Error(
            "set HF_TOKEN to the token of an account with access to "
            "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec, which holds the scenes"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scenario-alpasim",
        description="Run a driver policy in AlpaSim, as its driver service. Sets up "
        "AlpaSim and the policy's image on first use.",
        epilog="Any other argument is an override for AlpaSim's wizard, e.g. "
        "wizard.run_method=NONE to write the run's configs without starting it.",
    )
    parser.add_argument("driver", type=Path, help="the policy's driver file (YAML)")
    parser.add_argument(
        "overrides", nargs="*", help="overrides for the wizard (key=value)"
    )
    parser.add_argument(
        "--policy-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set an argument of the policy, over the file's (repeatable)",
    )
    parser.add_argument(
        "--scene",
        action="append",
        metavar="ID",
        help="a scene to run, instead of the file's (repeatable)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="the run's directory (default: outputs/alpasim/<name>/<time>)",
    )
    parser.add_argument(
        "--alpasim-root",
        type=Path,
        help="an AlpaSim checkout to use as it is (default: one kept in the user cache)",
    )
    return parser


def _main(argv: Optional[list[str]]) -> int:
    parser = _parser()
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path: Path = args.driver.expanduser()
    try:
        driver = load_driver_file(path)
        driver.policy_args.update(parse_policy_args(args.policy_arg))
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        parser.error(f"{path}: {exc}")
    bad = next((item for item in args.overrides if "=" not in item), None)
    if bad is not None:
        parser.error(f"{bad!r} is not an override (key=value)")

    name = re.sub(r"\W", "_", path.stem)
    time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output: Path = args.output_dir or Path("outputs") / "alpasim" / name / time
    output = output.expanduser().resolve()
    cache = user_cache_dir() / "autoware_carla_scenario" / "alpasim"
    root: Path = args.alpasim_root or cache / f"checkout-{ALPASIM_COMMIT[:12]}"
    root = root.expanduser().resolve()

    _check_host()
    prepare_alpasim(root)
    files = {
        target: fetch(remote, cache / "files")
        for target, remote in driver.files.items()
    }
    # An image name is lower case.
    image = f"scenario-alpasim-{name.lower()}:latest"
    build_image(
        ImageSpec(
            policy=driver.policy,
            install=driver.install,
            base_image=driver.base_image,
            apt_packages=driver.apt,
            # Mounted code is not there yet when the image is built.
            check_policy=not driver.mounts,
        ),
        image,
        default_context_dir(image),
    )
    config = output / "driver-config-group"
    write_config(driver, name, image, files, config)
    _run(
        [
            "uv",
            "run",
            "alpasim_wizard",
            "deploy=local",
            "topology=1gpu",
            f"driver={name}",
            f"hydra.searchpath=[file://{config}]",
            f"scenes.scene_ids=[{','.join(args.scene or driver.scenes)}]",
            f"wizard.log_dir={output}",
            *args.overrides,
        ],
        cwd=root,
    )
    print(output)  # noqa: T201
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Exit 1 if a step failed, 2 on a usage error; Ctrl-C exits 130."""
    try:
        return _main(argv)
    except (_Error, subprocess.CalledProcessError) as exc:
        print(f"scenario-alpasim: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    except KeyboardInterrupt:
        print("scenario-alpasim: interrupted", file=sys.stderr)  # noqa: T201
        return 130


if __name__ == "__main__":
    sys.exit(main())
