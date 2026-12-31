"""A relation reads the case's timeout, ``scenario.timeout_seconds``.

A slow road user may take longer to clear than the run may last: the ego
waits for it, rightly, and the run times out.  A relation over the case's
timeout keeps such draws out -- the route search's ``timeout`` for the
match where it sets one, else the document's own ``timeout_seconds``.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from omegaconf import OmegaConf

from autoware_carla_scenario.authoring.hydra_config import build_scenario_config
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.sweeper.expand import TIMEOUT_KEY

#: A road user that has 40 m to clear, drawn as slow as 0.1 m/s.
DOCUMENT = """
id: slow_road_user
title: A road user that clears within the run's time
timeout_seconds: 90
parameters:
  - {name: vr_ms, default: 5, unit: m/s, min: 0.1, max: 10}
sweep:
  constraints:
    vr_ms: [{type: uniform, low: 0.1, high: 10}]
  relations:
    - "40 / vr_ms <= scenario.timeout_seconds"
  samples: 16
route:
  segments:
    - {kind: lane, length: {min: 20}}
    - {kind: junction, turn: straight}
entities:
  - {id: ego, kind: ego, driven_by: autopilot}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
"""


def _document(**changes: Any) -> ScenarioDocument:
    raw = yaml.safe_load(DOCUMENT)
    raw.update(changes)
    return ScenarioDocument.model_validate(raw)


def _errors(document: ScenarioDocument) -> list[str]:
    report = validate_document(document)
    return [f"{i.path}: {i.message}" for i in report.issues if i.severity == "error"]


def _speeds(
    document: ScenarioDocument, match: list[str], monkeypatch: pytest.MonkeyPatch
) -> list[float]:
    import autoware_carla_scenario.sweeper.expand as expand_module
    from autoware_carla_scenario.sweeper.expand import config_lookup, expand_sweep

    monkeypatch.setattr(expand_module, "expand_route", lambda *a, **k: [list(match)])
    config = build_scenario_config(document)
    config.setdefault("map", {})["no_3d_model_lanelet_ids"] = []
    cfg = OmegaConf.create(config)
    exported = OmegaConf.to_container(cfg.sweep, resolve=True)
    assert isinstance(exported, dict)
    cases = expand_sweep(exported, None, config_value=config_lookup(cfg))
    return [
        float(o.split("=", 1)[1])
        for case in cases
        for o in case
        if o.startswith("scenario.params.vr_ms=")
    ]


def test_a_document_s_relation_reads_the_case_s_timeout() -> None:
    assert _errors(_document()) == []


def test_the_export_gives_the_document_s_timeout_where_a_case_sets_none() -> None:
    defaults = build_scenario_config(_document())["sweep"]["defaults"]
    assert defaults[TIMEOUT_KEY] == 90


def test_no_relation_reading_it_leaves_the_defaults_as_they_were() -> None:
    raw = yaml.safe_load(DOCUMENT)
    raw["sweep"]["relations"] = ["vr_ms > 0.5"]
    defaults = build_scenario_config(ScenarioDocument.model_validate(raw))["sweep"][
        "defaults"
    ]
    assert TIMEOUT_KEY not in defaults


def test_the_draws_clear_within_the_document_s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speeds = _speeds(
        _document(), ["ego.spawn_lanelet_id=1", "ego.spawn_s=0"], monkeypatch
    )
    assert len(speeds) == 16
    assert min(speeds) >= 40 / 90 - 1e-9


def test_the_draws_clear_within_the_route_s_timeout_for_the_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    match = ["ego.spawn_lanelet_id=1", "ego.spawn_s=0", f"{TIMEOUT_KEY}=20.0"]
    speeds = _speeds(_document(), match, monkeypatch)
    assert len(speeds) == 16
    assert min(speeds) >= 40 / 20 - 1e-9
