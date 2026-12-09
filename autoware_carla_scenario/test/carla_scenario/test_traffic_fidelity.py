"""Tests for level of detail in traffic backends: the entity's flag, the
policy that moves vehicles between levels, and the mesoscopic queue model.

None of them needs a simulator; the SUMO backend's use of all three is in
``test_traffic_sumo.py``.
"""

from __future__ import annotations

import math
import random
import re
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario.entity import EgoVehicle, VehicleEntity
from autoware_carla_scenario.entity._spawn import SpawnPointIndex
from autoware_carla_scenario.entity.vehicle_entity import VehicleEntityConfig
from autoware_carla_scenario.perception_fault import (
    PerceivedCategory,
    PerceptionFault,
    perception_fault,
    reset_perception_faults,
    set_perception_fault,
)
from autoware_carla_scenario.traffic import (
    DrivenEntity,
    NullTrafficBackend,
    SimulationFidelity,
    TrafficBackend,
)
from autoware_carla_scenario.traffic.fidelity import (
    FidelityCandidate,
    MesoscopicConfig,
    closest_approach,
    plan_fidelity,
)
from autoware_carla_scenario.traffic.mesoscopic import MesoLink, MesoscopicTraffic
from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

MICRO = SimulationFidelity.MICROSCOPIC
MESO = SimulationFidelity.MESOSCOPIC


# ---------------------------------------------------------------------------
# The seam
# ---------------------------------------------------------------------------


def test_a_vehicle_is_microscopic_until_a_backend_says_otherwise() -> None:
    entity = DrivenEntity()
    backend = NullTrafficBackend()
    assert entity.simulation_fidelity is MICRO
    assert backend.require_microscopic(entity, world=None)  # type: ignore[arg-type]
    assert backend.fidelity_census() == {}

    backend._mark_fidelity(entity, MESO)
    assert entity.simulation_fidelity is MESO
    # A backend with one level cannot bring it back, and says so.
    assert not TrafficBackend.require_microscopic(backend, entity, None)  # type: ignore[arg-type]
    # The flag is the entity's own, not the class's.
    assert DrivenEntity().simulation_fidelity is MICRO


def test_an_npc_lets_a_backend_take_its_actor_and_an_ego_does_not() -> None:
    npc = VehicleEntity(VehicleEntityConfig("npc", SpawnPointIndex(0)))
    npc._vehicle = actor = SimpleNamespace(id=1)  # type: ignore[assignment]
    npc._lane_change_target = (1, -1)
    assert npc._replace_actor(None)
    assert npc.actor is None
    assert npc._lane_change_target is None  # the old actor's manoeuvre
    assert npc._replace_actor(actor)  # type: ignore[arg-type]
    assert npc.actor is actor

    ego = EgoVehicle()
    assert not ego._replace_actor(None)
    assert not DrivenEntity()._replace_actor(None)


def test_a_perception_fault_follows_the_actor_a_backend_brings_it_back_as() -> None:
    """#2701: a vehicle that went mesoscopic and came back as another actor is
    still reported to the policy as its fault says."""
    reset_perception_faults()
    try:
        fault = PerceptionFault(category=PerceivedCategory.BUS)
        npc = VehicleEntity(VehicleEntityConfig("npc", SpawnPointIndex(0)))
        npc._vehicle = SimpleNamespace(id=11)  # type: ignore[assignment]
        set_perception_fault(11, fault)
        assert npc._replace_actor(None)
        assert npc._replace_actor(SimpleNamespace(id=12))  # type: ignore[arg-type]
        assert perception_fault(12) == fault
        assert perception_fault(11) is None
        # Another trip out and back: it goes on following.
        assert npc._replace_actor(None)
        assert npc._replace_actor(SimpleNamespace(id=13))  # type: ignore[arg-type]
        assert perception_fault(13) == fault
        assert perception_fault(12) is None
    finally:
        reset_perception_faults()


def test_an_entity_asks_its_backend_to_be_microscopic() -> None:
    asked: list[Any] = []

    class Backend(TrafficBackend):
        name = "fake"

        def require_microscopic(self, entity: DrivenEntity, world: Any) -> bool:
            asked.append(entity)
            return True

    npc = VehicleEntity(VehicleEntityConfig("npc", SpawnPointIndex(0)))
    npc.set_traffic_backend(Backend())
    assert npc.require_microscopic(None)  # type: ignore[arg-type]
    assert asked == [npc]


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------


def test_the_policy_changes_level_with_hysteresis() -> None:
    config = MesoscopicConfig(enabled=True, micro_radius_m=100.0, meso_radius_m=150.0)
    assert config.decide(MICRO, 120.0) is MICRO  # in the band: kept
    assert config.decide(MICRO, 151.0) is MESO
    assert config.decide(MESO, 120.0) is MESO  # in the band: kept
    assert config.decide(MESO, 100.0) is MICRO
    assert MesoscopicConfig(micro_radius_m=80.0).demote_radius_m == 100.0


@pytest.mark.parametrize(
    "options",
    [
        {"micro_radius_m": 0.0},
        {"micro_radius_m": 100.0, "meso_radius_m": 50.0},
        {"update_interval_s": -1.0},
        {"headway_s": 0.0},
        {"jam_spacing_m": -1.0},
        # Non-finite: NaN fails every comparison, so it would silently never
        # demote (or decide again); nothing reads inf as "unbounded".
        {"micro_radius_m": math.nan},
        {"micro_radius_m": math.inf},
        {"meso_radius_m": math.nan},
        {"meso_radius_m": math.inf},
        {"update_interval_s": math.nan},
        {"update_interval_s": math.inf},
        {"headway_s": math.nan},
        {"headway_s": math.inf},
        {"jam_spacing_m": math.nan},
        {"jam_spacing_m": math.inf},
    ],
)
def test_the_policy_refuses_impossible_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        MesoscopicConfig(**options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"micro_radius_m": 0},
            "traffic.options.mesoscopic.micro_radius_m must be positive and "
            "finite (got 0)",
        ),
        (
            {"micro_radius_m": -5},
            "traffic.options.mesoscopic.micro_radius_m must be positive and "
            "finite (got -5)",
        ),
        (
            {"micro_radius_m": 100, "meso_radius_m": 50},
            "traffic.options.mesoscopic.meso_radius_m must be at least "
            "traffic.options.mesoscopic.micro_radius_m (got 50 < 100)",
        ),
        (
            {"meso_radius_m": math.inf},
            "traffic.options.mesoscopic.meso_radius_m must be finite or null "
            "(got inf)",
        ),
        (
            {"update_interval_s": -1},
            "traffic.options.mesoscopic.update_interval_s must be finite and "
            "not negative (got -1)",
        ),
        (
            {"headway_s": 0},
            "traffic.options.mesoscopic.headway_s must be positive and finite "
            "(got 0)",
        ),
        (
            {"jam_spacing_m": 0.0},
            "traffic.options.mesoscopic.jam_spacing_m must be positive and "
            "finite (got 0.0)",
        ),
        (
            {"segment_length_m": 0},
            "traffic.options.mesoscopic.segment_length_m must be positive and "
            "finite (got 0)",
        ),
        (
            {"horizon_s": -2},
            "traffic.options.mesoscopic.horizon_s must be finite and not "
            "negative (got -2)",
        ),
        (
            {"max_microscopic": -1},
            "traffic.options.mesoscopic.max_microscopic must be a whole number, "
            "not negative, or null (got -1)",
        ),
        (
            {"engine": ""},
            "traffic.options.mesoscopic.engine must be the name of a mesoscopic "
            "engine (got '')",
        ),
        (
            {"engine": False},
            "traffic.options.mesoscopic.engine must be the name of a mesoscopic "
            "engine (got False)",
        ),
    ],
)
def test_a_refused_option_is_named_by_its_full_key_and_shown_as_written(
    options: dict[str, Any], message: str
) -> None:
    """``micro_radius_m: 0`` was refused as ``micro_radius_m ... (got 0.0)``:
    no ``traffic.options.mesoscopic.``, and not the value written (#2221)."""
    for read in (
        MesoscopicConfig.from_mapping,
        lambda o: SumoBackendConfig.from_mapping({"mesoscopic": o}).mesoscopic,
    ):
        with pytest.raises(ValueError) as refused:
            read(options)
        assert str(refused.value) == message
    # Absent or null is the default.
    for key in options:
        default = getattr(MesoscopicConfig(), key)
        assert getattr(MesoscopicConfig.from_mapping({key: None}), key) == default
        assert getattr(MesoscopicConfig.from_mapping({}), key) == default


def test_a_nan_radius_from_a_mapping_is_refused_rather_than_never_demoting() -> None:
    message = r"^traffic\.options\.mesoscopic\.meso_radius_m must be finite"
    with pytest.raises(ValueError, match=message):
        MesoscopicConfig.from_mapping({"enabled": True, "meso_radius_m": math.nan})
    with pytest.raises(ValueError, match=message):
        SumoBackendConfig.from_mapping(
            {"mesoscopic": {"enabled": True, "meso_radius_m": math.nan}}
        )


_MESOSCOPIC_NUMBERS = (
    ("micro_radius_m", "must be positive and finite", False),
    ("meso_radius_m", "must be finite or null", True),
    ("update_interval_s", "must be finite and not negative", False),
    ("headway_s", "must be positive and finite", False),
    ("jam_spacing_m", "must be positive and finite", False),
)


@pytest.mark.parametrize(("key", "message", "nullable"), _MESOSCOPIC_NUMBERS)
def test_a_mesoscopic_number_refuses_what_is_no_number_by_its_key(
    key: str, message: str, nullable: bool
) -> None:
    # A bool passed as 0 or 1, and a string or a null in a required field
    # raised a TypeError naming no key (#1663); 10**400 an OverflowError.
    bad: list[Any] = [True, False, "2", "", [1.0], 10**400]
    # Named by its full key (#2221).
    name = re.escape(f"traffic.options.mesoscopic.{key}")
    if not nullable:
        # Null is the default in a mapping (#2174); the constructor refuses it.
        default = getattr(MesoscopicConfig(), key)
        assert getattr(MesoscopicConfig.from_mapping({key: None}), key) == default
        with pytest.raises(ValueError, match=f"^{name} {message}"):
            MesoscopicConfig(**{key: None})  # type: ignore[arg-type]
    for value in bad:
        with pytest.raises(ValueError, match=f"^{name} {message}"):
            MesoscopicConfig.from_mapping({"enabled": True, key: value})
        with pytest.raises(ValueError, match=f"^{name} {message}"):
            SumoBackendConfig.from_mapping(
                {"mesoscopic": {"enabled": True, key: value}}
            )
    with pytest.raises(ValueError, match=r"got an integer of about 10\*\*5000\)$"):
        MesoscopicConfig.from_mapping({key: 10**5000})


_MESOSCOPIC_SWITCHES = (
    ("enabled", False),
    ("scenario_vehicles", False),
    ("junction_control", True),
)


@pytest.mark.parametrize(("key", "default"), _MESOSCOPIC_SWITCHES)
def test_a_mesoscopic_switch_is_read_strictly_by_its_key(
    key: str, default: bool
) -> None:
    # Read by truthiness, "false" (a quoted override) was true and a typo
    # true as well (#1757).
    assert getattr(MesoscopicConfig(), key) is default
    assert getattr(MesoscopicConfig.from_mapping({}), key) is default
    for value, expected in (
        ("false", False),
        (" No ", False),
        ("0", False),
        (0, False),
        ("true", True),
        ("on", True),
        (1, True),
        (True, True),
    ):
        config = MesoscopicConfig.from_mapping({key: value})
        assert getattr(config, key) is expected
        sumo = SumoBackendConfig.from_mapping({"mesoscopic": {key: value}})
        assert getattr(sumo.mesoscopic, key) is expected
    # Null is the default in a mapping (#2174); the constructor refuses it.
    assert getattr(MesoscopicConfig.from_mapping({key: None}), key) is default
    with pytest.raises(ValueError, match=r"must be true or false, got None"):
        MesoscopicConfig(**{key: None})  # type: ignore[arg-type]
    for bad in ("maybe", 2, 0.0, [True]):
        message = rf"^traffic\.options\.mesoscopic\.{key} must be true or false, got "
        with pytest.raises(ValueError, match=message):
            MesoscopicConfig.from_mapping({key: bad})
        with pytest.raises(ValueError, match=message):
            SumoBackendConfig.from_mapping({"mesoscopic": {key: bad}})


def test_a_mesoscopic_whole_number_is_kept_as_its_float() -> None:
    config = MesoscopicConfig.from_mapping(
        {
            "enabled": True,
            "micro_radius_m": 100,
            "meso_radius_m": 150,
            "update_interval_s": 0,
            "headway_s": 2,
            "jam_spacing_m": 8,
        }
    )
    assert config == MesoscopicConfig(
        enabled=True,
        micro_radius_m=100.0,
        meso_radius_m=150.0,
        update_interval_s=0.0,
        headway_s=2.0,
        jam_spacing_m=8.0,
    )
    for value in (
        config.micro_radius_m,
        config.meso_radius_m,
        config.update_interval_s,
        config.headway_s,
        config.jam_spacing_m,
    ):
        assert type(value) is float
    assert MesoscopicConfig(meso_radius_m=None).meso_radius_m is None


def test_the_policy_is_an_option_of_the_sumo_backend() -> None:
    config = SumoBackendConfig.from_mapping(
        {"mesoscopic": {"enabled": True, "micro_radius_m": 50.0}}
    )
    assert config.mesoscopic == MesoscopicConfig(enabled=True, micro_radius_m=50.0)
    assert not SumoBackendConfig().mesoscopic.enabled
    with pytest.raises((TypeError, ValueError)):
        SumoBackendConfig.from_mapping({"mesoscopic": {"radius": 1.0}})


def test_the_plan_changes_the_ones_that_matter_most_first() -> None:
    config = MesoscopicConfig(enabled=True, micro_radius_m=10.0, meso_radius_m=20.0)
    candidates = [
        FidelityCandidate("near_micro", MICRO, 5.0, 0.0),
        FidelityCandidate("far_micro", MICRO, 100.0, 0.0),
        FidelityCandidate("farther_micro", MICRO, 0.0, -300.0),
        FidelityCandidate("near_meso", MESO, 9.0, 0.0),
        FidelityCandidate("nearer_meso", MESO, 0.0, 1.0),
        FidelityCandidate("far_meso", MESO, 500.0, 0.0),
    ]
    to_meso, to_micro = plan_fidelity(config, candidates, [(0.0, 0.0), (1000.0, 0.0)])
    assert to_meso == ["farther_micro", "far_micro"]
    assert to_micro == ["nearer_meso", "near_meso"]
    # Nothing to measure from, or switched off: nothing changes.
    assert plan_fidelity(config, candidates, []) == ([], [])
    config.enabled = False
    assert plan_fidelity(config, candidates, [(0.0, 0.0)]) == ([], [])


def test_the_closest_approach_is_within_the_horizon() -> None:
    # Now, without a horizon or a velocity.
    assert closest_approach(30.0, 40.0, 0.0, 0.0, 10.0) == pytest.approx(50.0)
    assert closest_approach(30.0, 40.0, -3.0, -4.0, 0.0) == pytest.approx(50.0)
    # Heading straight in at 5 m/s: 10 m off after 8 s, there after 10 s.
    assert closest_approach(30.0, 40.0, -3.0, -4.0, 8.0) == pytest.approx(10.0)
    assert closest_approach(30.0, 40.0, -3.0, -4.0, 20.0) == pytest.approx(0.0)
    # Moving away: now is the closest.
    assert closest_approach(30.0, 40.0, 3.0, 4.0, 20.0) == pytest.approx(50.0)
    # Passing by, 10 m off at the closest.
    assert closest_approach(-100.0, 10.0, 10.0, 0.0, 20.0) == pytest.approx(10.0)


def test_a_horizon_brings_a_vehicle_in_before_it_is_near() -> None:
    config = MesoscopicConfig(
        enabled=True, micro_radius_m=100.0, meso_radius_m=150.0, horizon_s=10.0
    )
    candidates = [
        # 200 m off, 15 m/s towards the ego: within 100 m in under 7 s.
        FidelityCandidate("coming", MESO, 200.0, 0.0, -15.0, 0.0),
        # As far, as fast, the other way.
        FidelityCandidate("going", MESO, 200.0, 0.0, 15.0, 0.0),
        # A microscopic one leaving the 150 m, that will be back within it.
        FidelityCandidate("returning", MICRO, 160.0, 0.0, -10.0, 0.0),
        FidelityCandidate("leaving", MICRO, 160.0, 0.0, 10.0, 0.0),
    ]
    to_meso, to_micro = plan_fidelity(config, candidates, [(0.0, 0.0)])
    assert to_micro == ["coming"]
    assert to_meso == ["leaving"]
    # Without the horizon, only where they are counts.
    config.horizon_s = 0.0
    to_meso, to_micro = plan_fidelity(config, candidates, [(0.0, 0.0)])
    assert to_micro == []
    assert sorted(to_meso) == ["leaving", "returning"]


def test_a_horizon_counts_the_focus_points_velocity_too() -> None:
    config = MesoscopicConfig(enabled=True, micro_radius_m=50.0, horizon_s=8.0)
    parked = [FidelityCandidate("parked", MESO, 150.0, 0.0)]
    assert plan_fidelity(config, parked, [(0.0, 0.0)]) == ([], [])
    # The ego drives at it at 15 m/s: 30 m off in 8 s.
    assert plan_fidelity(config, parked, [(0.0, 0.0)], [(15.0, 0.0)]) == (
        [],
        ["parked"],
    )
    # Only the focus points with a velocity given move.
    assert plan_fidelity(
        config, parked, [(0.0, 0.0), (1000.0, 0.0)], [(-15.0, 0.0)]
    ) == ([], [])


def test_at_most_max_microscopic_are_microscopic_the_nearest() -> None:
    config = MesoscopicConfig(
        enabled=True, micro_radius_m=100.0, meso_radius_m=150.0, max_microscopic=2
    )
    candidates = [
        FidelityCandidate("micro_10", MICRO, 10.0, 0.0),
        FidelityCandidate("micro_80", MICRO, 80.0, 0.0),
        FidelityCandidate("meso_5", MESO, 5.0, 0.0),
        FidelityCandidate("meso_50", MESO, 50.0, 0.0),
        FidelityCandidate("meso_500", MESO, 500.0, 0.0),
    ]
    to_meso, to_micro = plan_fidelity(config, candidates, [(0.0, 0.0)])
    # Within the radius, four would be; the two nearest are.
    assert to_micro == ["meso_5"]
    assert to_meso == ["micro_80"]
    config.max_microscopic = 0
    to_meso, to_micro = plan_fidelity(config, candidates, [(0.0, 0.0)])
    assert to_micro == [] and to_meso == ["micro_80", "micro_10"]
    config.max_microscopic = None
    to_meso, to_micro = plan_fidelity(config, candidates, [(0.0, 0.0)])
    assert to_micro == ["meso_5", "meso_50"] and to_meso == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"horizon_s": -1.0}, "horizon_s must be finite and not negative"),
        ({"horizon_s": math.inf}, "horizon_s must be finite and not negative"),
        ({"horizon_s": True}, "horizon_s must be finite and not negative"),
        ({"max_microscopic": -1}, "max_microscopic must be a whole number"),
        ({"max_microscopic": 2.5}, "max_microscopic must be a whole number"),
        ({"max_microscopic": True}, "max_microscopic must be a whole number"),
        (
            {"enabled": True, "engine": "vissim"},
            "engine must be one of sumo, queue (got 'vissim')",
        ),
    ],
)
def test_the_look_ahead_and_the_budget_are_checked(
    options: dict[str, Any], message: str
) -> None:
    message = "^" + re.escape(f"traffic.options.mesoscopic.{message}")
    with pytest.raises(ValueError, match=message):
        MesoscopicConfig.from_mapping(options)
    with pytest.raises(ValueError, match=message):
        SumoBackendConfig.from_mapping({"mesoscopic": options})


# ---------------------------------------------------------------------------
# The queue model
# ---------------------------------------------------------------------------


def _model(
    *, lanes: int = 1, gate: Optional[Any] = None, length: float = 100.0
) -> MesoscopicTraffic:
    links = {name: MesoLink(name, length, lanes, 10.0) for name in ("a", "b", "c")}
    return MesoscopicTraffic(links, headway_s=2.0, jam_spacing_m=10.0, gate=gate)


def _run(model: MesoscopicTraffic, until: float, dt: float = 0.1) -> list[str]:
    arrived = []
    t = 0.0
    while t <= until + 1e-9:
        arrived += [v.id for v in model.step(t)]
        t += dt
    return arrived


def test_a_free_vehicle_drives_each_road_at_its_speed() -> None:
    model = _model()
    model.add("v", ["a", "b"], now=0.0, offset_m=20.0)
    assert model.position("v", 5.0) == ("a", pytest.approx(70.0))
    assert model.speed("v", 5.0) == pytest.approx(10.0)
    _run(model, 8.5)
    assert model.vehicle("v").link == "b"  # 80 m at 10 m/s: on b at 8 s
    assert model.position("v", 13.0) == ("b", pytest.approx(50.0, abs=1.0))
    assert _run(model, 20.0) == ["v"]
    assert "v" not in model and len(model) == 0


def test_a_vehicle_drives_no_faster_than_itself_or_its_cap() -> None:
    model = _model()
    model.add("slow", ["a"], now=0.0, max_speed=5.0)
    assert model.vehicle("slow").exit_s == pytest.approx(20.0)
    model.set_speed_cap("slow", 0.0, now=10.0)
    assert model.position("slow", 30.0) == ("a", pytest.approx(50.0))
    assert model.speed("slow", 30.0) == 0.0
    assert _run(model, 60.0) == []  # told to stand, it stands
    model.set_speed_cap("slow", None, now=60.0)
    assert model.vehicle("slow").exit_s == pytest.approx(70.0)


def test_a_road_lets_one_vehicle_out_per_headway_per_lane() -> None:
    for lanes, gap in ((1, 2.0), (2, 1.0)):
        model = _model(lanes=lanes)
        for i in range(3):
            model.add(f"v{i}", ["a", "b", "c"], now=0.0, offset_m=95.0)
        entered: dict[str, float] = {}
        t = 0.0
        while len(entered) < 3:
            model.step(t)
            for i in range(3):
                if model.vehicle(f"v{i}").link == "b":
                    entered.setdefault(f"v{i}", t)
            t = round(t + 0.1, 6)
        # First in, first out, a headway per lane apart.
        assert entered["v0"] < entered["v1"] < entered["v2"]
        assert entered["v1"] - entered["v0"] == pytest.approx(gap, abs=0.11)


def test_a_full_road_holds_the_queue_behind_it() -> None:
    # 30 m at 10 m of jam spacing: three vehicles fill b.
    links = {
        "a": MesoLink("a", 100.0, 1, 10.0),
        "b": MesoLink("b", 30.0, 1, 10.0),
    }
    model = MesoscopicTraffic(links, headway_s=0.1, jam_spacing_m=10.0)
    for i in range(3):
        model.add(f"b{i}", ["b"], now=0.0, offset_m=30.0, speed_cap=0.0)
    model.add("v", ["a", "b"], now=0.0, offset_m=90.0)
    _run(model, 5.0)
    assert model.vehicle("v").link == "a"
    assert model.position("v", 5.0) == ("a", pytest.approx(100.0))
    assert model.speed("v", 5.0) == 0.0
    # Its queue backs up behind it: the second is a jam spacing short.
    model.add("w", ["a", "b"], now=5.0, offset_m=0.0)
    assert model.position("w", 30.0) == ("a", pytest.approx(90.0))
    model.remove("b0")
    _run(model, 6.0)
    assert model.vehicle("v").link == "b"


def test_a_vehicle_added_takes_its_place_in_the_queue_by_its_offset() -> None:
    # Put at the back whatever its offset, v was held 2 jam spacings short of
    # the end behind q0..q2, at 77.5 m and standing, and could leave only
    # after them (#2283).
    model = MesoscopicTraffic(
        {name: MesoLink(name, 100.0, 1, 10.0) for name in ("a", "b")},
        headway_s=2.0,
        jam_spacing_m=7.5,
    )
    for i, offset in enumerate((0.0, 10.0, 20.0)):
        model.add(f"q{i}", ["a", "b"], now=0.0, offset_m=offset)
    model.add("v", ["a", "b"], now=0.0, offset_m=90.0)
    assert model.position("v", 0.0) == ("a", pytest.approx(90.0))
    assert model.speed("v", 0.0) == pytest.approx(10.0)
    # The others keep their order, each still where it is.
    for i, offset in enumerate((0.0, 10.0, 20.0)):
        assert model.position(f"q{i}", 0.0) == ("a", pytest.approx(offset))
    model.step(1.0)
    assert model.vehicle("v").link == "b"
    assert all(model.vehicle(f"q{i}").link == "a" for i in range(3))
    # One between two others goes between them; one as far along as another
    # goes behind it, as one put at a road's start joins its back.
    model.add("m", ["a", "b"], now=1.0, offset_m=25.0)
    model.add("t", ["a", "b"], now=1.0, offset_m=30.0)
    model.add("z", ["a", "b"], now=1.0, offset_m=0.0)
    assert model._queues["a"].vehicles == ["q2", "t", "m", "q1", "q0", "z"]


def test_a_faster_vehicle_follows_a_slower_one_it_is_queued_behind() -> None:
    # Held only by its index, "fast" drove past "slow" to 600 m by 20 s and
    # stood at 992.5 m until "slow" left (#2928).
    model = MesoscopicTraffic(
        {"a": MesoLink("a", 1000.0, 1, 30.0), "b": MesoLink("b", 100.0, 1, 30.0)},
        jam_spacing_m=7.5,
    )
    model.add("slow", ["a", "b"], now=0.0, max_speed=10.0)
    model.add("fast", ["a", "b"], now=0.0)
    assert model.position("fast", 0.0) == ("a", 0.0)
    for t in (20.0, 40.0, 99.0):
        model.step(t)
        slow = model.position("slow", t)[1]
        assert slow == pytest.approx(10.0 * t)
        assert model.position("fast", t) == ("a", pytest.approx(slow - 7.5))
        assert model.speed("fast", t) == pytest.approx(10.0)
    # Two lanes: the second vehicle drives beside the first, the third
    # follows the first.
    model = MesoscopicTraffic({"a": MesoLink("a", 1000.0, 2, 30.0)}, jam_spacing_m=7.5)
    model.add("slow", ["a"], now=0.0, max_speed=10.0)
    model.add("beside", ["a"], now=0.0)
    model.add("behind", ["a"], now=0.0)
    assert model.position("beside", 20.0) == ("a", pytest.approx(600.0))
    assert model.position("behind", 20.0) == ("a", pytest.approx(192.5))
    assert model.speed("behind", 20.0) == pytest.approx(10.0)


def test_a_follower_drives_on_from_where_it_was_held_when_its_leader_goes() -> None:
    # Left with where it would be driving freely, "fast" jumped 507.5 m to
    # the road's end when "slow" went back to CARLA, and left the road on the
    # next step (#2928).
    model = MesoscopicTraffic(
        {"a": MesoLink("a", 1000.0, 1, 30.0), "b": MesoLink("b", 100.0, 1, 30.0)},
        jam_spacing_m=7.5,
    )
    model.add("slow", ["a", "b"], now=0.0, max_speed=10.0)
    model.add("fast", ["a", "b"], now=0.0)
    model.step(50.0)
    assert model.position("fast", 50.0) == ("a", pytest.approx(492.5))
    model.remove("slow")
    assert model.position("fast", 50.0) == ("a", pytest.approx(492.5))
    assert model.speed("fast", 50.0) == pytest.approx(30.0)
    model.step(50.1)
    assert model.vehicle("fast").link == "a"
    assert model.vehicle("fast").exit_s == pytest.approx(50.0 + 507.5 / 30.0)
    assert model.position("fast", 60.0) == ("a", pytest.approx(792.5))


def test_a_queued_follower_drives_on_from_where_it_stood_when_a_light_turns() -> None:
    # Left with its free course when its leader moved on, the follower
    # jumped 7.5 m to the road's end in one tick, said to stand (#3188).
    red = [True]
    model = MesoscopicTraffic(
        {"a": MesoLink("a", 100.0, 1, 10.0), "b": MesoLink("b", 100.0, 1, 10.0)},
        jam_spacing_m=7.5,
        gate=lambda a, b: not red[0],
    )
    model.add("lead", ["a", "b"], now=0.0)
    model.add("follow", ["a", "b"], now=0.0)
    model.step(20.0)
    assert model.position("follow", 20.0) == ("a", pytest.approx(92.5))
    red[0] = False
    model.step(20.05)
    assert model.vehicle("lead").link == "b"
    assert model.position("follow", 20.05) == ("a", pytest.approx(92.5))
    assert model.position("follow", 20.15) == ("a", pytest.approx(93.5))
    assert model.speed("follow", 20.15) == pytest.approx(10.0)


def test_a_follower_reaches_its_route_s_end_after_its_leader() -> None:
    # Its free arrival time kept, the fast follower held 7.75 m short of the
    # end left the model in the same step as the slow leader (#3188).
    model = MesoscopicTraffic({"a": MesoLink("a", 100.0, 1, 10.0)}, jam_spacing_m=7.5)
    model.add("slow", ["a"], now=0.0, max_speed=5.0)
    model.add("fast", ["a"], now=0.0)
    assert [v.id for v in model.step(20.0)] == ["slow"]
    assert model.position("fast", 20.0) == ("a", pytest.approx(92.5))
    assert model.step(20.7) == []
    assert [v.id for v in model.step(20.8)] == ["fast"]


def test_a_vehicle_with_no_room_behind_the_one_ahead_stands() -> None:
    model = MesoscopicTraffic({"a": MesoLink("a", 1000.0, 1, 30.0)})
    model.add("slow", ["a"], now=0.0, max_speed=10.0)
    model.add("fast", ["a"], now=0.0)
    assert model.position("fast", 0.3) == ("a", 0.0)
    assert model.speed("fast", 0.3) == 0.0
    assert model.speed("fast", 1.0) == pytest.approx(10.0)


def test_a_vehicle_added_to_a_jam_takes_its_place_by_where_the_others_stand() -> None:
    # Compared with where the others would drive freely -- the road's end,
    # every one of them -- D went to the back, 17.5 m behind where it was put
    # and behind a2, which stands 10 m behind it (#2928).  a0 and a1 fill the
    # road up to 92.5 m less a jam spacing, so D goes in behind them -- and
    # waits where it was put, with a2 where it stood: held a jam spacing
    # behind the one ahead, D went back to 85 m and pushed a2 back to 77.5 m.
    model = MesoscopicTraffic(
        {"a": MesoLink("a", 100.0, 1, 10.0), "b": MesoLink("b", 15.0, 1, 10.0)},
        jam_spacing_m=7.5,
    )
    for i in range(2):
        model.add(f"b{i}", ["b"], now=0.0, offset_m=15.0 - 7.5 * i, speed_cap=0.0)
    for i in range(3):
        model.add(f"a{i}", ["a", "b"], now=0.0, offset_m=90.0 - 5.0 * i)
    model.step(5.0)
    stand = [model.position(f"a{i}", 5.0)[1] for i in range(3)]
    assert stand == [pytest.approx(100.0), pytest.approx(92.5), pytest.approx(85.0)]
    model.add("D", ["a", "b"], now=5.0, offset_m=95.0)
    assert model._queues["a"].vehicles == ["a0", "a1", "D", "a2"]
    assert model.position("D", 5.0) == ("a", pytest.approx(95.0))
    assert model.speed("D", 5.0) == 0.0
    assert model.position("a2", 5.0) == ("a", pytest.approx(85.0))
    assert model.position("D", 10.0) == ("a", pytest.approx(95.0))
    assert model.position("a2", 10.0) == ("a", pytest.approx(87.5))


def test_a_vehicle_added_ahead_of_one_standing_just_behind_does_not_push_it_back() -> (
    None
):
    # Held a jam spacing behind A, put 3 m ahead of it, B went 4.5 m back.
    model = MesoscopicTraffic({"r": MesoLink("r", 200.0, 1, 20.0)}, jam_spacing_m=7.5)
    model.add("B", ["r"], now=0.0, offset_m=50.0, speed_cap=0.0)
    assert model.position("B", 1.0) == ("r", pytest.approx(50.0))
    model.add("A", ["r"], now=1.0, offset_m=53.0, speed_cap=0.0)
    assert model._queues["r"].vehicles == ["A", "B"]
    assert model.position("A", 1.0) == ("r", pytest.approx(53.0))
    assert model.position("B", 1.0) == ("r", pytest.approx(50.0))
    # Told to drive again, B drives on behind A from where it stood.
    model.set_speed_cap("A", None, now=2.0)
    model.set_speed_cap("B", None, now=2.0)
    assert model.position("B", 2.0) == ("r", pytest.approx(50.0))
    assert model.position("B", 3.0) == ("r", pytest.approx(65.5))


def test_a_vehicle_leaving_a_road_of_two_lanes_moves_none_of_the_others_back() -> None:
    # Held by whichever vehicle had moved up to two places ahead -- the slow
    # A instead of B --, D went back from 92.5 m to 2.5 m when B went back to
    # CARLA.
    model = MesoscopicTraffic({"r": MesoLink("r", 200.0, 2, 20.0)}, jam_spacing_m=7.5)
    model.add("A", ["r"], now=0.0, max_speed=2.0)
    for name in ("B", "C", "D"):
        model.add(name, ["r"], now=0.0, max_speed=20.0)
    assert [model.position(v, 5.0)[1] for v in "ABCD"] == [
        pytest.approx(10.0),
        pytest.approx(100.0),
        pytest.approx(2.5),
        pytest.approx(92.5),
    ]
    model.remove("B")
    assert [model.position(v, 5.0)[1] for v in "ACD"] == [
        pytest.approx(10.0),
        pytest.approx(2.5),
        pytest.approx(92.5),
    ]
    # C, the second now, drives on from where it was held, at its own speed;
    # D waits where it is until there is room behind A.
    assert [model.position(v, 5.1)[1] for v in "ACD"] == [
        pytest.approx(10.2),
        pytest.approx(4.5),
        pytest.approx(92.5),
    ]
    assert model.speed("D", 5.1) == 0.0


@pytest.mark.parametrize("change", ["add", "remove"])
def test_a_follower_released_at_its_limit_goes_the_speed_of_the_one_ahead(
    change: str,
) -> None:
    # Released where it was held, B was at its limit, not past it, and was
    # reported driving at its own speed 7.5 m behind A, which stands.
    model = MesoscopicTraffic({"r": MesoLink("r", 200.0, 1, 20.0)}, jam_spacing_m=7.5)
    model.add("A", ["r"], now=0.0, offset_m=50.0, speed_cap=0.0)
    model.add("B", ["r"], now=0.0)
    model.add("X", ["r"], now=0.0)
    assert model.position("B", 5.0) == ("r", pytest.approx(42.5))
    assert model.speed("B", 5.0) == 0.0
    if change == "add":
        model.add("C", ["r"], now=5.0, offset_m=0.0)
    else:
        model.remove("X")
    assert model.position("B", 5.0) == ("r", pytest.approx(42.5))
    assert model.speed("B", 5.0) == 0.0
    # Once A drives again, B follows at A's speed, and at its own once it
    # has room.
    model.set_speed_cap("A", 5.0, now=6.0)
    assert model.speed("B", 7.0) == pytest.approx(5.0)
    model.set_speed_cap("A", None, now=7.0)
    assert model.speed("B", 9.0) == pytest.approx(20.0)


@pytest.mark.parametrize("seed", range(40))
def test_the_queue_never_moves_a_vehicle_back(seed: int) -> None:
    # Random adds, removes, speed changes and steps: a vehicle is where it
    # was put, an add, a remove or a new speed moves no vehicle, and a step moves none back, nor
    # forward faster than the road's speed unless a vehicle left the road.
    rng = random.Random(seed)
    lanes = (1, 2, 3)[seed % 3]
    links = {
        name: MesoLink(name, rng.uniform(60.0, 250.0), lanes, rng.uniform(8.0, 25.0))
        for name in ("a", "b")
    }
    model = MesoscopicTraffic(links, jam_spacing_m=7.5)
    routes = (["a", "b"], ["a"], ["b"])
    t = 0.0
    added = 0

    def where() -> dict[str, tuple[str, float]]:
        return {v: model.position(v, t) for v in model}

    last = where()
    for _ in range(300):
        roll = rng.random()
        if roll < 0.15:
            added += 1
            name = f"v{added}"
            vehicle = model.add(
                name,
                rng.choice(routes),
                now=t,
                offset_m=rng.choice((0.0, rng.uniform(0.0, 250.0))),
                max_speed=rng.choice((rng.uniform(1.0, 30.0), 30.0)),
                speed_cap=rng.choice((None, None, None, 0.0)),
            )
            now = where()
            assert now[name][1] == pytest.approx(vehicle.start_m)
            for other, place in last.items():
                assert now[other] == (place[0], pytest.approx(place[1]))
        elif roll < 0.25 and len(model):
            model.remove(rng.choice(list(model)))
            now = where()
            for other, place in now.items():
                assert place == (last[other][0], pytest.approx(last[other][1]))
        elif roll < 0.3 and len(model):
            told = rng.choice(list(model))
            if rng.random() < 0.5:
                model.set_speed_cap(told, rng.choice((None, 0.0, 5.0)), now=t)
            else:
                model.set_max_speed(told, rng.uniform(1.0, 30.0), now=t)
            now = where()
            for other, place in now.items():
                assert place == (last[other][0], pytest.approx(last[other][1]))
        else:
            heads = {k: q.vehicles[0] for k, q in model._queues.items() if q.vehicles}
            t = round(t + 0.1, 6)
            model.step(t)
            now = where()
            for name, (link, offset) in now.items():
                if name not in last or last[name][0] != link:
                    continue
                assert offset >= last[name][1] - 1e-9
                head = heads.get(link, "")
                if head in model and model.vehicle(head).link == link:
                    assert offset - last[name][1] <= links[link].speed * 0.1 + 1e-6
        last = now


def test_a_red_light_holds_a_vehicle_at_the_end_of_its_road() -> None:
    green = {"value": False}
    model = _model(gate=lambda a, b: green["value"])
    model.add("v", ["a", "b"], now=0.0, offset_m=90.0)
    _run(model, 10.0)
    assert model.vehicle("v").link == "a"
    green["value"] = True
    model.step(10.0)
    assert model.vehicle("v").link == "b"


def test_a_vehicle_turns_where_it_is_told_to() -> None:
    model = _model()
    model.add("v", ["a", "b"], now=0.0)
    model.set_route("v", ["a", "c"])
    assert model.vehicle("v").remaining_route == ["a", "c"]
    with pytest.raises(ValueError):
        model.set_route("v", ["b", "c"])
    _run(model, 11.0)
    assert model.vehicle("v").link == "c"


def test_a_route_leaving_the_model_arrives_where_it_leaves() -> None:
    model = _model()
    model.add("v", ["a", "elsewhere"], now=0.0, offset_m=95.0)
    assert [v.id for v in model.step(1.0)] == ["v"]


def test_the_model_refuses_what_it_cannot_hold() -> None:
    model = _model()
    with pytest.raises(ValueError):
        model.add("v", [], now=0.0)
    with pytest.raises(ValueError):
        model.add("v", ["nowhere"], now=0.0)
    model.add("v", ["a"], now=0.0)
    with pytest.raises(ValueError):
        model.add("v", ["a"], now=0.0)
    assert model.remove("w") is None
    assert model.remove("v") is not None
    assert list(model) == []
    assert _run(model, 1.0) == []
    model.add("x", ["a"], now=0.0, max_speed=0.0)
    assert math.isinf(model.vehicle("x").exit_s)


def test_a_lookup_of_a_mesoscopic_entity_says_why_it_found_no_actor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A mesoscopic entity has no actor while it is far: a condition looking
    it up is told so, once, and again only after it has been back."""
    from types import SimpleNamespace

    from autoware_carla_scenario.conditions.base import find_actor_by_role_name

    class _Actors(list):  # type: ignore[type-arg]
        def filter(self, pattern: str) -> list[Any]:
            return list(self)

    world = SimpleNamespace(id=4242, get_actors=lambda: _Actors())
    npc = VehicleEntity(VehicleEntityConfig("far_npc", SpawnPointIndex(0)))
    backend = NullTrafficBackend()

    assert find_actor_by_role_name(world, "far_npc") is None  # type: ignore[arg-type]
    assert "mesoscopically" not in caplog.text  # gone, not far

    backend._mark_fidelity(npc, MESO)
    for _ in range(3):
        assert find_actor_by_role_name(world, "far_npc") is None  # type: ignore[arg-type]
    assert caplog.text.count("far_npc has no actor") == 1

    backend._mark_fidelity(npc, MICRO)
    caplog.clear()
    assert find_actor_by_role_name(world, "far_npc") is None  # type: ignore[arg-type]
    assert "mesoscopically" not in caplog.text
    backend._mark_fidelity(npc, MESO)
    find_actor_by_role_name(world, "far_npc")  # type: ignore[arg-type]
    assert caplog.text.count("far_npc has no actor") == 1
    backend._mark_fidelity(npc, MICRO)
