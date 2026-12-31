"""Unit tests for the preview's compare script: how it names simulator ids, and its tolerance.

``web_editor/pyodide/compare.py`` compares a native run with a Pyodide run,
renaming each actor id by its role since each server numbers its actors from
its own start.  Actors with an empty role, or sharing one, used to get one
name per role (or a number in the server's unordered listing order), so
reordered but identical runs failed and a difference in one of two same-role
actors' control went unseen (#3617).  These tests compare hand-written run
directories.

The framework's suite runs on Python 3.10 and imports the script by path.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "web_editor" / "pyodide" / "compare.py"


@pytest.fixture(scope="module")
def compare() -> ModuleType:
    """Import the script by path -- it ships with the web editor, not the package."""
    spec = importlib.util.spec_from_file_location("pyodide_compare_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(directory: Path, records: list[dict[str, Any]]) -> Path:
    directory.mkdir(parents=True)
    (directory / "x_result.json").write_text(json.dumps({"passed": True}))
    (directory / "x.trajectory.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    return directory


def _actor(actor_id: int, role: str) -> dict[str, Any]:
    return {
        "type": "actor",
        "id": actor_id,
        "type_id": "vehicle.test",
        "role": role,
        "extent": [2.0, 1.0, 0.8],
        "center": [0.0, 0.0, 0.8],
    }


def _row(actor_id: int, x: float) -> list[Any]:
    return [actor_id, x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _tick(
    frame: int, rows: list[list[Any]], control: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "type": "tick",
        "frame": frame,
        "t": 0.05 * frame,
        "actors": rows,
        "control": control or {},
    }


_BRAKE = {"throttle": 0.0, "steer": 0.0, "brake": 1.0}
_GO = {"throttle": 1.0, "steer": 0.0, "brake": 0.0}


def _two_actors(
    first: int,
    second: int,
    role: str,
    control: dict[int, Any] | None = None,
    *,
    reverse: bool = False,
) -> list[dict[str, Any]]:
    """Actors *first* (at x=0) and *second* (at x=5), listed in that order
    unless *reverse*."""
    keyed = {str(k): v for k, v in (control or {}).items()}
    order = [1, 0] if reverse else [0, 1]
    actors = [_actor(first, role), _actor(second, role)]
    rows = [
        [_row(first, 0.0), _row(second, 5.0)],
        [_row(first, 0.5), _row(second, 5.5)],
    ]
    return [
        *(actors[i] for i in order),
        _tick(1, [rows[0][i] for i in order], keyed),
        _tick(2, [rows[1][i] for i in order[::-1]], keyed),
    ]


@pytest.mark.parametrize("role", ["", "npc"])
def test_reordered_identical_actors_agree(
    compare: ModuleType, tmp_path: Path, role: str
) -> None:
    """The same actors listed in another order are the same run."""
    native = _run(tmp_path / "native", _two_actors(1, 2, role))
    pyodide = _run(tmp_path / "pyodide", _two_actors(1, 2, role, reverse=True))
    # Another server numbers them otherwise, and lists them in id order.
    renumbered = _run(tmp_path / "renumbered", _two_actors(7, 3, role, reverse=True))
    assert compare.compare(native, pyodide) == []
    assert compare.compare(native, renumbered) == []


@pytest.mark.parametrize("which", [0, 1])
def test_control_difference_of_one_same_role_actor_is_found(
    compare: ModuleType, tmp_path: Path, which: int
) -> None:
    """Each of two same-role actors' control is compared, not only the last's."""
    ids = (1, 2)
    native = _run(tmp_path / "native", _two_actors(1, 2, "npc", {1: _GO, 2: _BRAKE}))
    changed = {1: _GO, 2: _BRAKE}
    changed[ids[which]] = {"throttle": 0.5, "steer": 0.0, "brake": 0.0}
    pyodide = _run(tmp_path / "pyodide", _two_actors(1, 2, "npc", changed))
    differences = compare.compare(native, pyodide)
    assert differences
    assert all(f".control.npc #{which}." in d for d in differences)


def test_unique_roles_keep_their_names(compare: ModuleType, tmp_path: Path) -> None:
    """An actor with a role of its own is named by it alone, as before."""
    records = [
        _actor(4, "ego"),
        _actor(9, "lead"),
        _tick(1, [_row(9, 5.0), _row(4, 0.0)], {"4": _GO}),
    ]
    other = [
        _actor(9, "ego"),
        _actor(4, "lead"),
        _tick(1, [_row(4, 5.0), _row(9, 0.0)], {"9": _BRAKE}),
    ]
    differences = compare.compare(
        _run(tmp_path / "native", records), _run(tmp_path / "pyodide", other)
    )
    assert differences == [
        "trajectory[2](tick).control.ego.brake: 0.0 natively, 1.0 in Pyodide",
        "trajectory[2](tick).control.ego.throttle: 1.0 natively, 0.0 in Pyodide",
    ]


@pytest.mark.parametrize("key", ["angular_velocity", "acceleration"])
def test_id_keyed_vectors_are_named_by_actor(
    compare: ModuleType, tmp_path: Path, key: str
) -> None:
    """A per-tick vector keyed by actor id (the ego's measured acceleration,
    #4351) is compared by the actor's name, not by the server's id."""

    def records(ego: int, lead: int, vector: list[float]) -> list[dict[str, Any]]:
        tick = _tick(1, [_row(ego, 0.0), _row(lead, 5.0)])
        tick[key] = {str(ego): vector}
        return [_actor(ego, "ego"), _actor(lead, "lead"), tick]

    native = _run(tmp_path / "native", records(4, 9, [1.0, 0.0, 0.0]))
    same = _run(tmp_path / "same", records(9, 4, [1.0, 0.0, 0.0]))
    other = _run(tmp_path / "other", records(9, 4, [-1.0, 0.0, 0.0]))
    assert compare.compare(native, same) == []
    assert compare.compare(native, other) == [
        f"trajectory[2](tick).{key}.ego[0]: 1.0 natively, -1.0 in Pyodide",
    ]


def test_actors_that_cannot_be_told_apart_stop_the_comparison(
    compare: ModuleType, tmp_path: Path
) -> None:
    """Two same-role actors with the same first state would share a name."""
    records = [
        _actor(1, "npc"),
        _actor(2, "npc"),
        _tick(1, [_row(1, 0.0), _row(2, 0.0)]),
    ]
    native = _run(tmp_path / "native", records)
    pyodide = _run(tmp_path / "pyodide", records)
    with pytest.raises(SystemExit, match="cannot tell actor 1 and 2 apart"):
        compare.compare(native, pyodide)


def test_lights_sharing_an_opendrive_id_are_told_apart_by_location(
    compare: ModuleType, tmp_path: Path
) -> None:
    def light(light_id: int, x: float) -> dict[str, Any]:
        return {
            "type": "traffic_light",
            "id": light_id,
            "opendrive_id": "",
            "location": [x, 0.0, 0.0],
            "boxes": [],
            "stops": [],
        }

    def records(a: int, b: int, a_state: str) -> list[dict[str, Any]]:
        tick = _tick(1, [_row(5, 0.0)])
        tick["lights"] = {str(a): a_state, str(b): "Red"}
        return [light(a, 0.0), light(b, 10.0), _actor(5, "ego"), tick]

    native = _run(tmp_path / "native", records(1, 2, "Green"))
    same = _run(tmp_path / "same", records(3, 1, "Green"))
    other = _run(tmp_path / "other", records(3, 1, "Yellow"))
    assert compare.compare(native, same) == []
    assert compare.compare(native, other) == [
        "trajectory[3](tick).lights.light #0: 'Green' natively, 'Yellow' in Pyodide"
    ]


def _prop(prop_id: int, name: str | None, x: float) -> dict[str, Any]:
    return {
        "type": "prop",
        "frame": 1,
        "t": 0.05,
        "id": prop_id,
        "type_id": "static.prop.constructioncone",
        "name": name,
        "extent": [0.2, 0.2, 0.4],
        "center": [0.0, 0.0, 0.4],
        "pose": [x, 0.0, 0.0, 0.0, 0.0, 0.0],
    }


@pytest.mark.parametrize("names", [("zone#1/0/0", "zone#1/0/1"), (None, None)])
def test_props_listed_in_another_order_agree(
    compare: ModuleType, tmp_path: Path, names: tuple[Any, Any]
) -> None:
    """A prop is named by its name, or told apart by its pose without one."""

    def records(a: int, b: int, *, reverse: bool, gone_x: float) -> list[Any]:
        props = [_prop(a, names[0], 0.0), _prop(b, names[1], 5.0)]
        gone = a if gone_x == 0.0 else b
        return [
            _actor(9, "ego"),
            *(props[::-1] if reverse else props),
            _tick(1, [_row(9, 0.0)]),
            {"type": "prop_gone", "id": gone, "frame": 2, "t": 0.1},
            _tick(2, [_row(9, 0.5)]),
        ]

    native = _run(tmp_path / "native", records(1, 2, reverse=False, gone_x=0.0))
    same = _run(tmp_path / "same", records(8, 3, reverse=True, gone_x=0.0))
    other = _run(tmp_path / "other", records(8, 3, reverse=True, gone_x=5.0))
    assert compare.compare(native, same) == []
    differences = compare.compare(native, other)
    assert len(differences) == 1 and "(prop_gone).id" in differences[0]


@pytest.mark.parametrize(
    ("pyodide_throttle", "agree"), [(0.037, True), (0.038, True), (0.039, False)]
)
def test_the_log_agrees_to_one_step_of_its_rounding(
    compare: ModuleType, tmp_path: Path, pyodide_throttle: float, agree: bool
) -> None:
    """The trajectory log rounds to 1e-3: a throttle of 0.0374 natively and
    0.0378 in Pyodide (libm's last bits, carried through the policy's
    optimizer) is 0.037 and 0.038 in it, and the same run.  Two steps apart is
    a difference (#4327, the starter run after #4316, Web Editor run 52157530394)."""
    ego = _actor(1, "ego")
    native = _run(
        tmp_path / "native",
        [ego, _tick(1, [_row(1, 0.0)], {"1": [0.037, 0.0, 0.0, 1]})],
    )
    pyodide = _run(
        tmp_path / "pyodide",
        [ego, _tick(1, [_row(1, 0.0)], {"1": [pyodide_throttle, 0.0, 0.0, 1]})],
    )
    assert (compare.compare(native, pyodide) == []) is agree


def test_the_result_is_compared_to_the_last_bits(
    compare: ModuleType, tmp_path: Path
) -> None:
    """The result is not the rounded log: its floats keep the tight tolerance."""
    native = _run(tmp_path / "native", [_actor(1, "ego")])
    pyodide = _run(tmp_path / "pyodide", [_actor(1, "ego")])
    (native / "x_result.json").write_text(json.dumps({"passed": True, "v": 1.0}))
    (pyodide / "x_result.json").write_text(json.dumps({"passed": True, "v": 1.0005}))
    assert compare.compare(native, pyodide)


def test_the_traffic_port_is_not_compared(compare: ModuleType, tmp_path: Path) -> None:
    """A native preview's TrafficManager is on a port slot of its own
    (``server.port=auto``); the rest of the traffic block is compared."""
    native = _run(tmp_path / "native", [_actor(1, "ego")])
    pyodide = _run(tmp_path / "pyodide", [_actor(1, "ego")])
    traffic = {"backend": "traffic_manager", "random_seed": 0}
    (native / "x_result.json").write_text(
        json.dumps({"passed": True, "traffic": {**traffic, "port": 21113}})
    )
    (pyodide / "x_result.json").write_text(
        json.dumps({"passed": True, "traffic": {**traffic, "port": 8100}})
    )
    assert compare.compare(native, pyodide) == []
    (pyodide / "x_result.json").write_text(
        json.dumps({"passed": True, "traffic": {**traffic, "random_seed": 1}})
    )
    assert compare.compare(native, pyodide) == [
        "result.traffic.random_seed: 0 natively, 1 in Pyodide"
    ]


def test_an_egos_acceleration_is_keyed_by_its_role(
    compare: ModuleType, tmp_path: Path
) -> None:
    """A tick's ``acceleration`` (#4351), keyed by the ego's simulator id as
    ``angular_velocity`` is, is compared by the ego's role: another server's
    numbering is no difference, another value is."""

    def run(ego: int, other: int, accel: list[float]) -> list[dict[str, Any]]:
        tick = _tick(1, [_row(ego, 0.0), _row(other, 5.0)])
        tick["acceleration"] = {str(ego): accel}
        return [_actor(ego, "ego"), _actor(other, "lead"), tick]

    native = _run(tmp_path / "native", run(324, 325, [0.5, 0.0, 0.0]))
    renumbered = _run(tmp_path / "renumbered", run(629, 630, [0.5, 0.0, 0.0]))
    assert compare.compare(native, renumbered) == []
    changed = _run(tmp_path / "changed", run(629, 630, [0.7, 0.0, 0.0]))
    assert any(".acceleration.ego" in d for d in compare.compare(native, changed))
