"""The environment action: what it applies, and what it leaves alone.

The whole point of the action is the partial update -- a scenario that wants
rain must not silently reset the time of day -- so that is what most of these
tests are about.
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    BaseScenario,
    EgoConfig,
    EnvironmentAction,
    SpawnPointIndex,
)
from autoware_carla_scenario.actions.environment import (
    apply_tire_friction,
    follow_tire_friction,
    forget_weather_conditions,
    tire_friction,
    tire_friction_range,
    world_tire_friction,
)
from autoware_carla_scenario.utils.vehicles import (
    CARLA_STEERING_CURVE_LEAD,
    CARLA_TORQUE_CURVE_LEAD,
)

from ._vehicle_physics import Carla010Curves


def _world(**current: float) -> MagicMock:
    """A world whose weather starts at *current*, defaulting to clear noon."""
    weather = carla.WeatherParameters(
        cloudiness=current.get("cloudiness", 0.0),
        precipitation=current.get("precipitation", 0.0),
        sun_altitude_angle=current.get("sun_altitude_angle", 70.0),
    )
    world = MagicMock()
    world.get_weather.return_value = weather
    return world


def _applied(world: MagicMock) -> carla.WeatherParameters:
    world.set_weather.assert_called_once()
    return world.set_weather.call_args[0][0]


class TestPartialUpdate:
    def test_only_the_named_fields_change(self) -> None:
        world = _world(sun_altitude_angle=15.0)
        EnvironmentAction(precipitation=60.0).execute(world)

        weather = _applied(world)
        assert math.isclose(weather.precipitation, 60.0)
        assert math.isclose(weather.sun_altitude_angle, 15.0)

    def test_the_action_reads_the_world_rather_than_a_default(self) -> None:
        """Building a fresh WeatherParameters would reset everything unset."""
        world = _world(cloudiness=80.0, sun_altitude_angle=-10.0)
        EnvironmentAction(fog_density=20.0).execute(world)

        weather = _applied(world)
        assert math.isclose(weather.cloudiness, 80.0)
        assert math.isclose(weather.sun_altitude_angle, -10.0)
        assert math.isclose(weather.fog_density, 20.0)

    def test_several_fields_at_once(self) -> None:
        world = _world()
        EnvironmentAction(
            cloudiness=90.0,
            precipitation=70.0,
            precipitation_deposits=50.0,
            fog_density=30.0,
            sun_altitude_angle=5.0,
        ).execute(world)

        weather = _applied(world)
        assert math.isclose(weather.cloudiness, 90.0)
        assert math.isclose(weather.precipitation, 70.0)
        assert math.isclose(weather.precipitation_deposits, 50.0)
        assert math.isclose(weather.fog_density, 30.0)
        assert math.isclose(weather.sun_altitude_angle, 5.0)


class TestNoSettings:
    def test_an_empty_action_touches_nothing(self) -> None:
        """Setting the weather to what it already is would look the same; this
        says so in the log instead, because an action that sets nothing is
        almost certainly an unfinished card rather than an intention."""
        world = _world()
        EnvironmentAction().execute(world)
        world.set_weather.assert_not_called()

    def test_an_empty_action_says_so(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING"):
            EnvironmentAction(label="unfinished").execute(_world())
        assert "unfinished" in caplog.text


class TestIntrospection:
    def test_settings_report_only_what_was_given(self) -> None:
        action = EnvironmentAction(precipitation=60.0, fog_density=20.0)
        assert action.settings == {"precipitation": 60.0, "fog_density": 20.0}

    def test_settings_are_a_copy(self) -> None:
        action = EnvironmentAction(precipitation=60.0)
        action.settings["precipitation"] = 0.0
        assert action.settings == {"precipitation": 60.0}


class TestConditions:
    """The conditions a run is set to are recorded, not applied: CARLA's
    fields render them, worked out before the run (resolve_environment)."""

    @pytest.fixture(autouse=True)
    def _forget(self) -> None:
        forget_weather_conditions()

    def test_they_are_recorded_for_the_odds_probes(self) -> None:
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = 7
        assert probes.rainfall_rate_mm_h(world) is None
        action = EnvironmentAction(rainfall_rate_mm_h=3.0, fog_visibility_range_m=400.0)
        assert action.sets_conditions and action.settings == {}
        action.execute(world)
        world.set_weather.assert_not_called()
        assert probes.rainfall_rate_mm_h(world) == 3.0
        assert probes.fog_visibility_range_m(world) == 400.0
        forget_weather_conditions()
        assert probes.rainfall_rate_mm_h(world) is None
        assert probes.fog_visibility_range_m(world) is None

    def test_carlas_fields_alone_record_none(self) -> None:
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = 7
        EnvironmentAction(precipitation=80.0).execute(world)
        assert probes.rainfall_rate_mm_h(world) is None

    def test_what_resolve_environment_works_out_is_applied(self) -> None:
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = _world()
        settings = resolve_environment({"rainfall_rate_mm_h": 25.0})
        EnvironmentAction(**settings).execute(world)
        weather = _applied(world)
        # Heavy rain: what CARLA's HardRain preset pairs with it.
        assert weather.precipitation == pytest.approx(97.5)
        assert weather.cloudiness == pytest.approx(97.5, abs=3.0)
        assert weather.wetness == pytest.approx(97.5, abs=3.0)

    @pytest.mark.parametrize(("fog", "warned"), [(5.0, True), (15.0, False)])
    def test_a_fog_below_the_rules_is_warned_of_when_it_runs(
        self, fog: float, warned: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The default rules read the fog visibility from 15 m: below it,
        the action records the range it is given and warns that the rules
        read it as 15 m (#4115)."""
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = 7
        action = EnvironmentAction(fog_visibility_range_m=fog, label="thick")
        with caplog.at_level("WARNING", logger="autoware_carla_scenario.weather_rules"):
            action.execute(world)
        warnings = [
            r.getMessage()
            for r in caplog.records
            if "below the lowest point" in r.getMessage()
        ]
        assert probes.fog_visibility_range_m(world) == fog
        if warned:
            (warning,) = warnings
            assert warning.startswith(
                "EnvironmentAction 'thick': fog_visibility_range_m 5 "
            )
        else:
            assert warnings == []

    def test_they_are_keyword_only(self) -> None:
        """A twelfth positional argument has nowhere to go."""
        positional: list = [None] * 11
        with pytest.raises(TypeError):
            EnvironmentAction(*positional, 50.0)  # type: ignore[call-arg]


#: Each recorded condition, the CARLA field that renders it, a value to
#: record, a value of the field, and the probe that reads the condition.
_RENDERED = [
    ("rainfall_rate_mm_h", "precipitation", 0.0, 80.0, "rainfall_rate_mm_h"),
    ("rainfall_rate_mm_h", "precipitation", 5.0, 0.0, "rainfall_rate_mm_h"),
    ("fog_visibility_range_m", "fog_density", 800.0, 90.0, "fog_visibility_range_m"),
    ("wind_speed_kmh", "wind_intensity", 0.0, 90.0, "wind_speed_kmh"),
]


class TestACarlaFieldSetWithoutItsCondition:
    """An action that sets the CARLA field rendering a recorded condition,
    and names no value for the condition: the ODD then measures nothing
    rather than a stale bucket (#3662), while the condition stays recorded as
    the cause the drivers' visibility, the road's water and the grip follow
    -- as ``_TIME_OF_DAY`` is kept apart from the ``time_of_day`` probe
    (#4308)."""

    @pytest.fixture(autouse=True)
    def _forget(self) -> Any:
        from autoware_carla_scenario.visibility import forget_visibility

        forget_weather_conditions()
        forget_visibility()
        yield
        forget_weather_conditions()
        forget_visibility()

    @staticmethod
    def _recorded(key: str, value: float) -> MagicMock:
        world = _world()
        world.id = next(_world_ids)
        EnvironmentAction(**dict[str, Any]({key: value})).execute(world)
        return world

    @staticmethod
    def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "WARNING" and "no longer measures" in r.getMessage()
        ]

    @pytest.mark.parametrize(("key", "field", "value", "raw", "probe"), _RENDERED)
    def test_the_field_alone_stops_the_odd_measuring_it_and_warns(
        self,
        key: str,
        field: str,
        value: float,
        raw: float,
        probe: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from autoware_carla_scenario.odd import probes

        world = self._recorded(key, value)
        assert getattr(probes, probe)(world) == value
        with caplog.at_level("WARNING"):
            EnvironmentAction(**dict[str, Any]({field: raw}), label="mid").execute(
                world
            )
        assert getattr(probes, probe)(world) is None
        (warning,) = self._warned(caplog)
        assert warning == (
            f"EnvironmentAction 'mid' sets {field} without {key}: "
            f"the ODD no longer measures the run's {key} of {value:g} (the "
            "drivers' visibility, the road's water and the grip still follow it)"
        )
        # Warned of once: set again, it has nothing more to stop measuring.
        caplog.clear()
        with caplog.at_level("WARNING"):
            EnvironmentAction(**dict[str, Any]({field: raw})).execute(world)
        assert self._warned(caplog) == []
        # Named again, it is measured again.
        EnvironmentAction(**dict[str, Any]({field: raw, key: value})).execute(world)
        assert getattr(probes, probe)(world) == value

    @pytest.mark.parametrize(("key", "field", "value", "raw", "probe"), _RENDERED)
    def test_the_field_with_its_condition_records_the_condition(
        self,
        key: str,
        field: str,
        value: float,
        raw: float,
        probe: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """What ``resolve_environment`` hands back names both: the condition
        named is the one recorded, and nothing is warned of."""
        from autoware_carla_scenario.odd import probes

        world = self._recorded(key, value)
        with caplog.at_level("WARNING"):
            EnvironmentAction(
                **dict[str, Any]({field: raw, key: value + 10.0})
            ).execute(world)
        assert getattr(probes, probe)(world) == value + 10.0
        assert self._warned(caplog) == []

    def test_a_mid_run_resolve_keeps_every_condition_it_names(self) -> None:
        from autoware_carla_scenario.odd import probes
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = self._recorded("rainfall_rate_mm_h", 0.0)
        EnvironmentAction(fog_visibility_range_m=800.0).execute(world)
        EnvironmentAction(
            **resolve_environment({"rainfall_rate_mm_h": 25.0, "cloud_cover": "clear"})
        ).execute(world)
        assert probes.rainfall_rate_mm_h(world) == 25.0
        assert probes.fog_visibility_range_m(world) == 800.0
        assert probes.cloud_cover(world) == "clear"

    def test_only_the_condition_the_field_renders_is_unmeasured(self) -> None:
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = next(_world_ids)
        EnvironmentAction(
            rainfall_rate_mm_h=5.0, fog_visibility_range_m=800.0, wind_speed_kmh=30.0
        ).execute(world)
        EnvironmentAction(precipitation=80.0).execute(world)
        assert probes.rainfall_rate_mm_h(world) is None
        assert probes.fog_visibility_range_m(world) == 800.0
        assert probes.wind_speed_kmh(world) == 30.0

    @pytest.mark.parametrize(
        "field",
        ["wetness", "precipitation_deposits", "fog_distance", "cloudiness"],
    )
    def test_a_field_rendering_no_condition_changes_nothing_measured(
        self, field: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The road's water stays after the rain, the fog's distance is not
        its visibility, and the cloudiness renders the rain's clouds as well
        as the sky (a rain-only resolve sets it): each keeps the run's."""
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = next(_world_ids)
        EnvironmentAction(
            rainfall_rate_mm_h=5.0,
            fog_visibility_range_m=800.0,
            wind_speed_kmh=30.0,
            cloud_cover="clear",
        ).execute(world)
        with caplog.at_level("WARNING"):
            EnvironmentAction(**dict[str, Any]({field: 90.0})).execute(world)
        assert probes.rainfall_rate_mm_h(world) == 5.0
        assert probes.fog_visibility_range_m(world) == 800.0
        assert probes.wind_speed_kmh(world) == 30.0
        assert probes.cloud_cover(world) == "clear"
        assert self._warned(caplog) == []

    def test_nothing_recorded_warns_of_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        world = _world()
        world.id = next(_world_ids)
        with caplog.at_level("WARNING"):
            EnvironmentAction(precipitation=80.0).execute(world)
        assert self._warned(caplog) == []

    def test_another_worlds_condition_is_kept(self) -> None:
        from autoware_carla_scenario.actions.environment import world_rainfall_rate

        world = self._recorded("rainfall_rate_mm_h", 5.0)
        other = _world()
        other.id = next(_world_ids)
        assert world_rainfall_rate(world.id) == 5.0
        # The field set alone in another world concerns only that world.
        EnvironmentAction(precipitation=80.0).execute(other)
        assert world_rainfall_rate(world.id) == 5.0
        assert world_rainfall_rate(other.id) is None

    def test_another_worlds_other_condition_keeps_it_unmeasured(self) -> None:
        """Another world naming a different condition leaves this world's
        rain unmeasured: a mark is dropped only with its own condition's
        value, as each condition's store drops another world's."""
        from autoware_carla_scenario.actions.environment import (
            world_rainfall_rate,
            world_wind_speed,
        )

        world = self._recorded("rainfall_rate_mm_h", 5.0)
        EnvironmentAction(precipitation=80.0).execute(world)
        assert world_rainfall_rate(world.id) is None
        other = self._recorded("wind_speed_kmh", 10.0)
        assert world_wind_speed(other.id) == 10.0
        assert world_rainfall_rate(world.id) is None
        # The rain named in the other world is measured there.
        EnvironmentAction(rainfall_rate_mm_h=2.0).execute(other)
        assert world_rainfall_rate(other.id) == 2.0

    def test_the_grip_still_reads_the_rate_last_named(self) -> None:
        """Only the ODD stops measuring it: the grip's rules read the rate
        last named, as they did before (#1938)."""
        from autoware_carla_scenario.actions.environment import _weather_inputs

        world = self._recorded("rainfall_rate_mm_h", 5.0)
        EnvironmentAction(precipitation=80.0).execute(world)
        assert _weather_inputs(world.id, world.get_weather())["rainfall_rate"] == 5.0

    @staticmethod
    def _rain_then_precipitation() -> MagicMock:
        """A run set to 5 mm/h, then CARLA's precipitation set alone."""
        from autoware_carla_scenario.visibility import world_visibility
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = _world()
        world.id = next(_world_ids)
        EnvironmentAction(**resolve_environment({"rainfall_rate_mm_h": 5.0})).execute(
            world
        )
        assert world_visibility(world.id) == pytest.approx(205.88, abs=0.01)
        EnvironmentAction(precipitation=80.0).execute(world)
        assert world_visibility(world.id) == pytest.approx(205.88, abs=0.01)
        return world

    def test_a_sun_moved_after_it_still_relights_the_rain(self) -> None:
        """The rain the ODD no longer measures is still the cause the
        visibility is seen through in the night (#4114), as on master."""
        from autoware_carla_scenario.visibility import world_visibility

        world = self._rain_then_precipitation()
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert world_visibility(world.id) == pytest.approx(100.0)

    def test_a_later_condition_is_still_merged_with_the_rain(self) -> None:
        """A mid-run fog merges with the rain last named, as on master
        (#2458)."""
        from autoware_carla_scenario.odd import probes
        from autoware_carla_scenario.visibility import world_visibility
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = self._rain_then_precipitation()
        EnvironmentAction(
            **resolve_environment({"fog_visibility_range_m": 800.0})
        ).execute(world)
        assert world_visibility(world.id) == pytest.approx(205.88, abs=0.01)
        assert probes.fog_visibility_range_m(world) == 800.0


#: Every numeric argument of EnvironmentAction.
_NUMERIC_ARGUMENTS = (
    "cloudiness",
    "precipitation",
    "precipitation_deposits",
    "wetness",
    "wind_intensity",
    "fog_density",
    "fog_distance",
    "sun_altitude_angle",
    "sun_azimuth_angle",
    "rainfall_rate_mm_h",
    "fog_visibility_range_m",
    "tire_friction",
    "tire_friction_quantile",
    "visibility_m",
)
_PERCENT_ARGUMENTS = (
    "cloudiness",
    "precipitation",
    "precipitation_deposits",
    "wetness",
    "wind_intensity",
    "fog_density",
)


def _given(name: str, value: float) -> dict[str, Any]:
    """*name* set to *value*, as keyword arguments."""
    return {name: value}


class TestRefusedValues:
    """A value CARLA or the weather rules cannot use fails at construction,
    naming the argument, not later inside the run (#1322)."""

    @pytest.mark.parametrize("name", (*_NUMERIC_ARGUMENTS, "wind_speed_kmh"))
    @pytest.mark.parametrize("value", [True, False])
    def test_a_boolean_is_refused(self, name: str, value: bool) -> None:
        # True would read as 1 (#2273).
        with pytest.raises(
            ValueError,
            match=rf"EnvironmentAction: {name} must be a number, not {value!r}",
        ):
            EnvironmentAction(**_given(name, value))

    @pytest.mark.parametrize("name", _NUMERIC_ARGUMENTS)
    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_a_non_finite_value_is_refused(self, name: str, value: float) -> None:
        with pytest.raises(ValueError, match=rf"{name} must be finite"):
            EnvironmentAction(**_given(name, value))

    @pytest.mark.parametrize("name", (*_NUMERIC_ARGUMENTS, "wind_speed_kmh"))
    @pytest.mark.parametrize("value", [10**400, -(10**400)], ids=["huge", "-huge"])
    def test_an_int_too_large_for_a_float_is_not_finite(
        self, name: str, value: int
    ) -> None:
        # math.isfinite() raises OverflowError on it (#2748).
        with pytest.raises(
            ValueError,
            match=rf"^EnvironmentAction: {name} must be finite, got -?1000+$",
        ):
            EnvironmentAction(**_given(name, value))

    def test_an_int_too_long_to_show_is_not_finite(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"^EnvironmentAction: cloudiness must be finite, got an integer of about 10\*\*",
        ):
            EnvironmentAction(cloudiness=10**5000)

    @pytest.mark.parametrize("name", _PERCENT_ARGUMENTS)
    @pytest.mark.parametrize("value", [-0.1, 100.1])
    def test_a_share_outside_0_100_is_refused(self, name: str, value: float) -> None:
        with pytest.raises(ValueError, match=rf"{name} must be within \[0, 100\]"):
            EnvironmentAction(**_given(name, value))

    @pytest.mark.parametrize("name", _PERCENT_ARGUMENTS)
    def test_the_ends_of_0_100_are_taken(self, name: str) -> None:
        assert EnvironmentAction(**_given(name, 0.0)).settings[name] == 0.0
        assert EnvironmentAction(**_given(name, 100.0)).settings[name] == 100.0

    def test_the_fog_distance_and_the_sun_take_carlas_ranges(self) -> None:
        settings = EnvironmentAction(
            fog_distance=0.0, sun_altitude_angle=-90.0, sun_azimuth_angle=360.0
        ).settings
        assert settings == {
            "fog_distance": 0.0,
            "sun_altitude_angle": -90.0,
            "sun_azimuth_angle": 360.0,
        }
        assert EnvironmentAction(fog_distance=1e6).settings["fog_distance"] == 1e6
        assert EnvironmentAction(sun_altitude_angle=90.0).settings == {
            "sun_altitude_angle": 90.0
        }
        assert EnvironmentAction(sun_azimuth_angle=0.0).settings == {
            "sun_azimuth_angle": 0.0
        }

    @pytest.mark.parametrize("value", [-0.001, -100.0])
    def test_a_negative_fog_distance_is_refused(self, value: float) -> None:
        """#2063: passed to CARLA unchanged."""
        with pytest.raises(ValueError, match="fog_distance must not be negative"):
            EnvironmentAction(fog_distance=value)

    @pytest.mark.parametrize("value", [-90.001, 90.001, 500.0, -500.0])
    def test_a_sun_altitude_outside_90_is_refused(self, value: float) -> None:
        with pytest.raises(
            ValueError, match=r"sun_altitude_angle must be within \[-90, 90\]"
        ):
            EnvironmentAction(sun_altitude_angle=value)

    @pytest.mark.parametrize("value", [-0.001, 360.001, 720.0, -720.0])
    def test_a_sun_azimuth_outside_0_360_is_refused(self, value: float) -> None:
        """Refused, not wrapped (#2063)."""
        with pytest.raises(
            ValueError, match=r"sun_azimuth_angle must be within \[0, 360\]"
        ):
            EnvironmentAction(sun_azimuth_angle=value)

    def test_a_negative_rainfall_rate_or_no_fog_visibility_is_refused(self) -> None:
        with pytest.raises(ValueError, match="rainfall_rate_mm_h must not be negative"):
            EnvironmentAction(rainfall_rate_mm_h=-1.0)
        with pytest.raises(ValueError, match="fog_visibility_range_m must be positive"):
            EnvironmentAction(fog_visibility_range_m=0.0)


class TestTheEnvironmentConfig:
    """``examples/run.py``'s ``environment`` config names the key it refuses."""

    @staticmethod
    def _add(environment: dict) -> list:
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import add_environment

        registered: list = []
        scenario = SimpleNamespace(register_init=registered.append)
        add_environment(OmegaConf.create({"environment": environment}), scenario)  # type: ignore[arg-type]
        return registered

    @pytest.mark.parametrize(
        "key",
        [
            "rainfall_rate_mm_h",
            "wetness",
            "fog_density",
            "tire_friction",
            "visibility_m",
        ],
    )
    @pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
    def test_a_non_finite_value_names_the_key(self, key: str, value: str) -> None:
        with pytest.raises(ValueError, match=rf"environment\.{key} must be finite"):
            self._add({key: float(value)})

    @pytest.mark.parametrize("value", [10**400, -(10**400)], ids=["huge", "-huge"])
    def test_a_whole_number_too_big_for_a_float_names_the_key(self, value: int) -> None:
        """#1652: ``float()`` raised OverflowError on it."""
        with pytest.raises(
            ValueError, match=r"^environment\.fog_density must be finite, got -?1000+$"
        ):
            self._add({"fog_density": value})

    @pytest.mark.parametrize(
        "key, value, message",
        [
            ("fog_distance", -100, "must not be negative"),
            ("sun_altitude_angle", 500, r"must be within \[-90, 90\]"),
            ("sun_azimuth_angle", -720, r"must be within \[0, 360\]"),
        ],
    )
    def test_fog_and_sun_out_of_range_name_the_key(
        self, key: str, value: float, message: str
    ) -> None:
        """#2063: passed to CARLA unchanged."""
        with pytest.raises(ValueError, match=rf"^environment\.{key} {message}"):
            self._add({key: value})

    def test_a_share_out_of_range_names_the_key(self) -> None:
        with pytest.raises(
            ValueError, match=r"environment\.cloudiness must be within \[0, 100\]"
        ):
            self._add({"cloudiness": 150})

    def test_a_value_that_is_not_a_number_names_the_key(self) -> None:
        with pytest.raises(ValueError, match=r"environment\.wetness must be a number"):
            self._add({"wetness": "soaked"})

    @pytest.mark.parametrize("value", [True, False, "15", "0.5"])
    def test_a_boolean_or_a_string_is_no_number(self, value: object) -> None:
        # float() read true as 1 and "15" as 15 (#1445).
        with pytest.raises(
            ValueError, match=r"^environment\.cloudiness must be a number"
        ):
            self._add({"cloudiness": value})

    @pytest.mark.parametrize(
        "override",
        ["environment.cloudiness=true", "environment.cloudiness='15'"],
    )
    def test_a_run_is_refused_for_it_before_anything_is_built(
        self, override: str
    ) -> None:
        from autoware_carla_scenario.examples import run

        from .test_video_removed import _shipped

        cfg = _shipped([override])
        with pytest.raises(
            run.RunConfigError, match=r"^environment\.cloudiness must be a number"
        ):
            run.check_run_config(cfg)

    @pytest.mark.parametrize("value", [80, None])
    def test_an_unknown_key_is_refused_naming_it(self, value: object) -> None:
        # `rain` let through to EnvironmentAction's TypeError (#2265).
        with pytest.raises(
            ValueError,
            match=r"^environment\.rain is no environment setting.*precipitation",
        ):
            self._add({"rain": value})

    def test_every_shipped_key_is_known(self) -> None:
        from autoware_carla_scenario.examples import run

        from .test_video_removed import _shipped

        cfg = _shipped([])
        assert run.environment_settings(cfg) == {}

    def test_a_run_is_refused_for_an_unknown_key_before_anything_is_built(
        self,
    ) -> None:
        from autoware_carla_scenario.examples import run

        from .test_video_removed import _shipped

        cfg = _shipped(["+environment.rain=80"])
        with pytest.raises(
            run.RunConfigError, match=r"^environment\.rain is no environment setting"
        ):
            run.check_run_config(cfg)

    def test_finite_values_are_taken(self) -> None:
        (action,) = self._add(
            {"rainfall_rate_mm_h": 25, "wetness": 40, "tire_friction": 0.8}
        )
        # Worked out from the rainfall rate, before the run.
        assert action.settings["precipitation"] == pytest.approx(97.5)
        # Set by the config: kept.
        assert action.settings["wetness"] == 40.0

    def test_a_time_of_day_is_one_of_the_taxonomys(self) -> None:
        (action,) = self._add({"time_of_day": "night"})
        assert action.settings["sun_altitude_angle"] < -6.0
        assert action.sets_visibility
        with pytest.raises(
            ValueError, match=r"environment\.time_of_day must be one of"
        ):
            self._add({"time_of_day": "noon"})


class _Vehicle:
    """A vehicle whose physics control is a copy each read, as CARLA's is."""

    def __init__(self, actor_id: int, friction: float = 3.5) -> None:
        self.id = actor_id
        self.frictions = [friction] * 4
        self.curves = Carla010Curves()
        self.applied = 0

    def get_physics_control(self) -> SimpleNamespace:
        return SimpleNamespace(
            wheels=[
                SimpleNamespace(friction_force_multiplier=f) for f in self.frictions
            ],
            **self.curves.read(),
        )

    def apply_physics_control(self, physics: SimpleNamespace) -> None:
        self.frictions = [w.friction_force_multiplier for w in physics.wheels]
        self.curves.write(physics)
        self.applied += 1


_world_ids = itertools.count(1000)


def _world_with(*vehicles: _Vehicle, **current: float) -> MagicMock:
    """A world (an episode of its own) holding *vehicles*, its road as *current*."""
    world = _world()
    weather = world.get_weather.return_value
    weather.wetness = current.get("wetness", 0.0)
    weather.precipitation_deposits = current.get("precipitation_deposits", 0.0)
    world.id = next(_world_ids)
    fleet = list(vehicles)
    world.fleet = fleet

    def actors(ids: "list[int] | None" = None) -> MagicMock:
        chosen = [v for v in fleet if ids is None or v.id in ids]
        listed = MagicMock()
        listed.filter.side_effect = lambda pattern: list(chosen)
        return listed

    world.get_actors.side_effect = actors
    world.get_snapshot.side_effect = lambda: [SimpleNamespace(id=v.id) for v in fleet]
    return world


class TestTireFrictionRange:
    def test_a_dry_road_is_centred_on_carlas_grip(self) -> None:
        assert tire_friction_range(0.0) == pytest.approx((0.90, 1.10))
        assert tire_friction(0.0, 0.0) == pytest.approx(1.0)

    def test_the_wetter_the_road_the_less_grip(self) -> None:
        wet = tire_friction_range(50.0)
        flooded = tire_friction_range(100.0, 90.0)
        assert wet == pytest.approx((0.65, 0.85))
        assert flooded == pytest.approx((0.45, 0.65))
        assert tire_friction_range(25.0) == pytest.approx((0.775, 0.975))

    def test_standing_water_counts_as_much_as_wetness(self) -> None:
        assert tire_friction_range(0.0, 50.0) == tire_friction_range(50.0, 0.0)

    def test_the_quantile_picks_a_point_in_the_range(self) -> None:
        assert tire_friction(100.0, 0.0, 0.0) == pytest.approx(0.45)
        assert tire_friction(100.0, 0.0, 1.0) == pytest.approx(0.65)
        assert tire_friction(100.0, 0.0, 2.0) == pytest.approx(0.65)


class TestTireFriction:
    def test_a_wet_road_scales_every_vehicles_wheels(self) -> None:
        world = _world_with(_Vehicle(1), _Vehicle(2, friction=2.0))
        EnvironmentAction(wetness=100.0, tire_friction_quantile=0.0).execute(world)

        # Wetness 100: the low end of a flooded road's range.
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.45] * 4)
        assert world.fleet[1].frictions == pytest.approx([2.0 * 0.45] * 4)

    def test_the_middle_of_the_range_by_default(self) -> None:
        world = _world_with(_Vehicle(1))
        EnvironmentAction(wetness=100.0).execute(world)
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.55] * 4)

    def test_a_dry_road_at_its_middle_leaves_the_vehicles_alone(self) -> None:
        world = _world_with(_Vehicle(1))
        EnvironmentAction(wetness=0.0, precipitation_deposits=0.0).execute(world)
        assert world.fleet[0].applied == 0

    def test_rain_alone_wets_the_road_and_sets_the_grip(self) -> None:
        """#2063: the rules' water for the rain, as the config's gets."""
        action = EnvironmentAction(precipitation=100.0)
        assert action.sets_tire_friction
        world = _world_with(_Vehicle(1))
        action.execute(world)
        weather = _applied(world)
        assert weather.precipitation == pytest.approx(100.0)
        assert weather.wetness == pytest.approx(97.5)
        assert weather.precipitation_deposits == pytest.approx(90.0)
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.56] * 4)
        assert world_tire_friction(world.id) == pytest.approx(0.56)
        # What the action was given is unchanged.
        assert action.settings == {"precipitation": 100.0}

    def test_stopping_the_rain_dries_the_road_at_once(self) -> None:
        """#2063: as a config's ``precipitation: 0`` does (docs/odd.md)."""
        world = _world_with(_Vehicle(1))
        EnvironmentAction(precipitation=100.0).execute(world)
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.56] * 4)
        EnvironmentAction(precipitation=0.0).execute(world)
        weather = world.set_weather.call_args[0][0]
        assert (weather.wetness, weather.precipitation_deposits) == (0.0, 0.0)
        assert world.fleet[0].frictions == pytest.approx([3.5] * 4)

    def test_rain_gives_the_grip_the_config_gives(self) -> None:
        """The same rain, set by the config or by an action, the same grip."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import add_environment

        registered: list = []
        scenario = SimpleNamespace(register_init=registered.append)
        add_environment(
            OmegaConf.create({"environment": {"precipitation": 100}}),
            scenario,  # type: ignore[arg-type]
        )
        (configured,) = registered
        by_config = _world_with(_Vehicle(1))
        configured.execute(by_config)
        by_action = _world_with(_Vehicle(1))
        EnvironmentAction(precipitation=100.0).execute(by_action)
        for field in ("precipitation", "wetness", "precipitation_deposits"):
            assert getattr(_applied(by_action), field) == pytest.approx(
                getattr(_applied(by_config), field)
            )
        assert by_action.fleet[0].frictions == pytest.approx(
            by_config.fleet[0].frictions
        )

    def test_water_given_wins_over_the_rains(self) -> None:
        world = _world_with(_Vehicle(1))
        EnvironmentAction(precipitation=100.0, wetness=10.0).execute(world)
        weather = _applied(world)
        assert weather.wetness == pytest.approx(10.0)
        # The one not given still follows the rain.
        assert weather.precipitation_deposits == pytest.approx(90.0)

        world = _world_with(_Vehicle(1))
        EnvironmentAction(
            precipitation=100.0, wetness=0.0, precipitation_deposits=0.0
        ).execute(world)
        weather = _applied(world)
        assert (weather.wetness, weather.precipitation_deposits) == (0.0, 0.0)
        assert world.fleet[0].applied == 0

    def test_puddles_alone_set_the_grip(self) -> None:
        assert EnvironmentAction(precipitation_deposits=80.0).sets_tire_friction

    def test_weather_off_the_road_does_not_touch_the_grip(self) -> None:
        action = EnvironmentAction(fog_density=50.0, sun_altitude_angle=-10.0)
        assert not action.sets_tire_friction
        world = _world_with(_Vehicle(1))
        action.execute(world)
        world.get_actors.assert_not_called()

    def test_a_fixed_friction_wins_over_the_weather(self) -> None:
        world = _world_with(_Vehicle(1))
        EnvironmentAction(
            wetness=100.0, tire_friction=0.3, tire_friction_quantile=1.0
        ).execute(world)
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.3] * 4)

    def test_the_grip_alone_needs_no_weather(self) -> None:
        world = _world_with(_Vehicle(1), wetness=50.0)
        EnvironmentAction(tire_friction_quantile=1.0).execute(world)
        world.set_weather.assert_not_called()
        # Read off the world's own wet road.
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.85] * 4)

    def test_a_second_factor_replaces_the_first(self) -> None:
        """Rain that starts mid-run must not compound the dry road's factor."""
        world = _world_with(_Vehicle(1))
        EnvironmentAction(tire_friction=0.5).execute(world)
        EnvironmentAction(tire_friction=0.8).execute(world)
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.8] * 4)

    def test_scaling_the_grip_leaves_the_curves_as_they_were(self) -> None:
        """CARLA 0.10 puts its curves' leading keys in front of every curve it is
        given: applied back as read, they would be in twice, and the steering
        weakened to two thirds (measured on a CARLA 0.10 server)."""
        vehicle = _Vehicle(1)
        before = (list(vehicle.curves.steering), list(vehicle.curves.torque))
        world = _world_with(vehicle)
        EnvironmentAction(tire_friction=0.5).execute(world)
        EnvironmentAction(tire_friction=0.8).execute(world)
        assert vehicle.frictions == pytest.approx([3.5 * 0.8] * 4)
        assert (vehicle.curves.steering, vehicle.curves.torque) == before
        lead = len(CARLA_STEERING_CURVE_LEAD)
        assert vehicle.curves.steering[:lead] == list(CARLA_STEERING_CURVE_LEAD)
        assert vehicle.curves.steering[lead : lead + 2] != list(
            CARLA_STEERING_CURVE_LEAD
        )
        assert vehicle.curves.torque[lead : lead + 2] != list(CARLA_TORQUE_CURVE_LEAD)

    def test_vehicles_spawned_later_follow(self) -> None:
        world = _world_with(_Vehicle(1))
        EnvironmentAction(tire_friction=0.6).execute(world)
        world.fleet.append(_Vehicle(2))

        follow_tire_friction(world)
        follow_tire_friction(world)

        assert world.fleet[1].frictions == pytest.approx([3.5 * 0.6] * 4)
        assert world.fleet[1].applied == 1
        assert world.fleet[0].applied == 1
        # The second call found nothing new, so asked the server for nothing.
        assert world.get_actors.call_args_list[-1].args == ([2],)

    def test_the_same_factor_again_only_reaches_new_vehicles(self) -> None:
        world = _world_with(_Vehicle(1))
        apply_tire_friction(world, 0.6)
        apply_tire_friction(world, 0.6)
        assert world.get_actors.call_count == 1

    def test_following_does_nothing_before_a_grip_is_set(self) -> None:
        world = _world_with(_Vehicle(1))
        follow_tire_friction(world)
        world.get_actors.assert_not_called()

    def test_a_vehicle_without_physics_is_skipped(self) -> None:
        broken = MagicMock()
        broken.id = 7
        broken.get_physics_control.side_effect = RuntimeError("destroyed")
        world = _world_with(_Vehicle(1))
        world.fleet.insert(0, broken)
        apply_tire_friction(world, 0.5)
        assert world.fleet[1].frictions == pytest.approx([3.5 * 0.5] * 4)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"tire_friction": 0.0}, "positive"),
            ({"tire_friction_quantile": 1.5}, r"\[0, 1\]"),
        ],
    )
    def test_out_of_range_is_refused(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            EnvironmentAction(**kwargs)


class TestTheGripReadBack:
    def test_the_grip_given_the_wheels_is_what_the_probe_reads(self) -> None:
        from autoware_carla_scenario.actions.environment import world_tire_friction

        world = _world_with(_Vehicle(1))
        assert world_tire_friction(world.id) is None
        apply_tire_friction(world, 0.55)
        assert world_tire_friction(world.id) == 0.55
        assert world_tire_friction(None) is None

    def test_forgetting_the_grip_leaves_none_for_the_next_run(self) -> None:
        """A soft world reset keeps the episode: the runner forgets the grip
        the last run set, as it forgets the visibility (#795)."""
        from autoware_carla_scenario.actions.environment import (
            forget_tire_friction,
            world_tire_friction,
        )

        world = _world_with()
        apply_tire_friction(world, 0.55)
        forget_tire_friction(world)
        assert world_tire_friction(world.id) is None
        # A vehicle the next run spawns keeps the grip it was spawned with.
        world.fleet.append(_Vehicle(2))
        follow_tire_friction(world)
        assert world.fleet[0].frictions == pytest.approx([3.5] * 4)
        # A grip the next run sets reaches every vehicle again rather than
        # only the unseen ones.
        apply_tire_friction(world, 0.55)
        assert world_tire_friction(world.id) == 0.55
        assert world.fleet[0].frictions == pytest.approx([3.5 * 0.55] * 4)

    def test_a_vehicle_outliving_the_run_gets_its_spawned_grip_back(self) -> None:
        """An ego attached to an actor someone else spawned, or any vehicle of
        a retried run (no reset), survives the forgetting: it gets back the
        grip it was spawned with, and the next run's grip scales that rather
        than compounding with the last one's (#795)."""
        from autoware_carla_scenario.actions.environment import (
            forget_tire_friction,
        )

        ego = _Vehicle(1)
        world = _world_with(ego)
        apply_tire_friction(world, 0.55)
        assert ego.frictions == pytest.approx([3.5 * 0.55] * 4)
        forget_tire_friction(world)
        assert ego.frictions == pytest.approx([3.5] * 4)
        apply_tire_friction(world, 0.55)
        assert ego.frictions == pytest.approx([3.5 * 0.55] * 4)

    def test_forgetting_no_grip_asks_nothing_of_the_server(self) -> None:
        from autoware_carla_scenario.actions.environment import (
            forget_tire_friction,
        )

        world = _world_with(_Vehicle(1))
        forget_tire_friction(world)
        world.get_actors.assert_not_called()


class TestFollowingTheGrip:
    """A scenario with an action that sets the grip follows it after every tick."""

    def _scenario(self) -> BaseScenario:
        class _Scenario(BaseScenario):
            def setup(self) -> None: ...

            def is_done(self) -> bool:
                return False

        return _Scenario(EgoConfig(spawn_location=SpawnPointIndex(0)))

    def test_a_wet_road_is_followed_once(self) -> None:
        scenario = self._scenario()
        scenario.register_init(EnvironmentAction(wetness=80.0))
        scenario.register_pre_tick(EnvironmentAction(tire_friction=0.5))
        assert scenario._post_tick_callbacks.count(follow_tire_friction) == 1

    def test_fog_is_not_followed(self) -> None:
        scenario = self._scenario()
        scenario.register_init(EnvironmentAction(fog_density=40.0))
        assert follow_tire_friction not in scenario._post_tick_callbacks


def test_scaling_a_vehicles_wheels_is_a_wheel_friction_change() -> None:
    """The grip the action applies is a change a follower's powertrain reads
    again (utils.powertrain.follow_wheel_grip, #2458); the same grip again
    is none."""
    from autoware_carla_scenario.actions.environment import forget_tire_friction
    from autoware_carla_scenario.utils import powertrain

    world = _world_with(_Vehicle(1))
    before = powertrain._WHEEL_FRICTION_CHANGES[0]
    apply_tire_friction(world, 0.5)
    after = powertrain._WHEEL_FRICTION_CHANGES[0]
    assert after > before
    apply_tire_friction(world, 0.5)
    assert powertrain._WHEEL_FRICTION_CHANGES[0] == after
    forget_tire_friction(world)
    assert powertrain._WHEEL_FRICTION_CHANGES[0] > after


class TestVisibility:
    """How far drivers see is the number the action is given: worked out from
    the conditions before the run (resolve_environment), not by the action."""

    @pytest.fixture(autouse=True)
    def _forget(self) -> None:
        from autoware_carla_scenario.visibility import forget_visibility

        forget_visibility()

    def _seen(self, world: MagicMock) -> float | None:
        from autoware_carla_scenario.visibility import world_visibility

        return world_visibility(world.id)

    def test_the_visibility_given_is_recorded(self) -> None:
        world = _world()
        world.id = 5
        action = EnvironmentAction(visibility_m=80.0)
        assert action.sets_visibility and not action.sets_tire_friction
        action.execute(world)
        world.set_weather.assert_not_called()
        assert self._seen(world) == 80.0

    def test_carlas_weather_alone_sets_none(self) -> None:
        world = _world()
        world.id = 5
        action = EnvironmentAction(fog_density=100.0, sun_altitude_angle=-30.0)
        assert not action.sets_visibility
        action.execute(world)
        assert self._seen(world) is None

    def test_the_conditions_give_it_before_the_run(self) -> None:
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = _world()
        world.id = 5
        settings = resolve_environment({"fog_visibility_range_m": 15.0})
        EnvironmentAction(**settings).execute(world)
        # Thick fog: 12-18 m, at its median.
        assert self._seen(world) == pytest.approx(15.0)

    def _mid_run(self, sun_altitude_angle: float, config: dict[str, Any]) -> MagicMock:
        """A world in its own episode, at night or by day, after the config's
        ``environment`` *config* ran (as the runner builds it)."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        forget_weather_conditions()
        world = _world(sun_altitude_angle=sun_altitude_angle)
        world.id = next(_world_ids)
        settings = resolve_environment(config)
        settings.pop("time_of_day", None)
        EnvironmentAction(**settings).execute(world)
        return world

    def test_a_mid_run_rain_keeps_the_runs_fog_at_night(self) -> None:
        """The issue's case: fog 50 m at night in the config, then a rain-only
        resolve mid-run -- the drivers keep the fog's 50 m, not the rain's
        206 m (#2458)."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = self._mid_run(
            -45.0, {"fog_visibility_range_m": 50.0, "time_of_day": "night"}
        )
        assert self._seen(world) == pytest.approx(50.0)
        rain = resolve_environment({"rainfall_rate_mm_h": 5.0})
        assert rain["visibility_m"] == pytest.approx(205.88, abs=0.01)
        EnvironmentAction(**rain).execute(world)
        assert self._seen(world) == pytest.approx(50.0)
        forget_weather_conditions()

    def test_a_mid_run_nightfall_keeps_the_runs_fog(self) -> None:
        """Thick fog by day in the config, then a time-of-day-only resolve
        mid-run: the drivers see what the fog leaves at night, not the clear
        night's sight (#3195)."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = self._mid_run(
            70.0, {"fog_visibility_range_m": 15.0, "time_of_day": "day"}
        )
        assert self._seen(world) == pytest.approx(15.0)
        night = resolve_environment({"time_of_day": "night"})
        expected = resolve_environment(
            {"fog_visibility_range_m": 15.0, "time_of_day": "night"}
        )
        assert night["visibility_m"] > 2 * expected["visibility_m"]
        EnvironmentAction(**night).execute(world)
        assert self._seen(world) == pytest.approx(expected["visibility_m"])
        forget_weather_conditions()

    @pytest.mark.parametrize(
        "config",
        [
            {"fog_visibility_range_m": 800.0},
            {"fog_visibility_range_m": 150.0},
            {"rainfall_rate_mm_h": 5.0},
            {"rainfall_rate_mm_h": 5.0, "visibility_quantile": 0.2},
        ],
    )
    def test_a_mid_run_sunset_keeps_the_runs_weather(
        self, config: dict[str, Any]
    ) -> None:
        """Fog or rain by day in the config, then an action that only moves
        the sun to night: the drivers see what the weather leaves at night,
        as the same config at night, or a mid-run ``time_of_day: night``,
        leaves them -- not the day's sight (#4114)."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = self._mid_run(70.0, config)
        day = self._seen(world)
        expected = resolve_environment({**config, "time_of_day": "night"})
        assert expected["visibility_m"] < day
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        relit = self._seen(world)
        assert relit == pytest.approx(expected["visibility_m"])
        # One world's visibility is kept at a time: read this one's first.
        by_label = self._mid_run(70.0, config)
        EnvironmentAction(
            **resolve_environment({"time_of_day": "night", "visibility_quantile": 0.5})
        ).execute(by_label)
        if "visibility_quantile" not in config:
            assert relit == pytest.approx(self._seen(by_label))
        forget_weather_conditions()

    def test_a_mid_run_sunrise_gives_the_day_back(self) -> None:
        from autoware_carla_scenario.weather_rules import resolve_environment

        config = {"rainfall_rate_mm_h": 5.0}
        world = self._mid_run(70.0, config)
        day = self._seen(world)
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        night = self._seen(world)
        assert day is not None and night is not None and night < day
        EnvironmentAction(sun_altitude_angle=70.0).execute(world)
        assert self._seen(world) == pytest.approx(
            resolve_environment(config)["visibility_m"]
        )
        forget_weather_conditions()

    def test_a_sun_with_its_own_visibility_keeps_it(self) -> None:
        world = self._mid_run(70.0, {"fog_visibility_range_m": 800.0})
        EnvironmentAction(sun_altitude_angle=-30.0, visibility_m=320.0).execute(world)
        assert self._seen(world) == 320.0
        forget_weather_conditions()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sun_altitude_angle": 30.0},
            {"sun_altitude_angle": 85.0, "sun_azimuth_angle": 200.0},
            {"sun_azimuth_angle": 10.0},
            {"sun_azimuth_angle": 350.0},
        ],
    )
    def test_a_sun_moved_within_the_day_leaves_it(self, kwargs: dict[str, Any]) -> None:
        world = self._mid_run(70.0, {"rainfall_rate_mm_h": 5.0})
        day = self._seen(world)
        EnvironmentAction(**kwargs).execute(world)
        seen = self._seen(world)
        assert day is not None and seen is not None and seen.hex() == day.hex()
        forget_weather_conditions()

    def test_a_sun_moved_within_the_night_leaves_it(self) -> None:
        world = self._mid_run(
            -45.0, {"fog_visibility_range_m": 50.0, "time_of_day": "night"}
        )
        night = self._seen(world)
        EnvironmentAction(sun_altitude_angle=-30.0, sun_azimuth_angle=90.0).execute(
            world
        )
        assert self._seen(world) == night
        forget_weather_conditions()

    def test_a_sunset_with_no_recorded_cause_leaves_it(self) -> None:
        """A visibility given outright, or none at all: nothing to see again."""
        forget_weather_conditions()
        world = _world(sun_altitude_angle=70.0)
        world.id = next(_world_ids)
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert self._seen(world) is None
        EnvironmentAction(visibility_m=320.0).execute(world)
        EnvironmentAction(sun_altitude_angle=70.0).execute(world)
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert self._seen(world) == 320.0
        forget_weather_conditions()

    def _by_light(self, config: dict[str, Any]) -> MagicMock:
        """A world in its own episode after the config's ``environment``
        *config* ran, ``time_of_day`` passed through as the runner does."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        forget_weather_conditions()
        world = _world()
        world.id = next(_world_ids)
        EnvironmentAction(**resolve_environment(config)).execute(world)
        return world

    @staticmethod
    def _light(world: MagicMock) -> str:
        from autoware_carla_scenario.weather_inputs import time_of_day_level

        weather = world.get_weather()
        return time_of_day_level(
            float(weather.sun_altitude_angle), float(weather.sun_azimuth_angle)
        )

    @pytest.mark.parametrize(
        ("time_of_day", "sun", "light", "before", "after"),
        [
            ("day", {"sun_altitude_angle": -30.0}, "night", 325.0, 100.0),
            ("night", {"sun_altitude_angle": 45.0}, "day", 100.0, 325.0),
            ("dusk", {"sun_altitude_angle": -30.0}, "night", 212.5, 100.0),
            ("dusk", {"sun_altitude_angle": 45.0}, "day", 212.5, 325.0),
            (
                "day",
                {"sun_altitude_angle": -3.0, "sun_azimuth_angle": 270.0},
                "dusk",
                325.0,
                212.5,
            ),
        ],
    )
    def test_a_sun_moved_after_a_time_of_day_alone_relights_it(
        self,
        time_of_day: str,
        sun: dict[str, Any],
        light: str,
        before: float,
        after: float,
    ) -> None:
        """The config names only the time of day: a sun moved into another
        light gives the drivers that light's sight, as the same config with
        any other cause recorded does (#4308)."""
        world = self._by_light({"time_of_day": time_of_day})
        assert self._seen(world) == pytest.approx(before)
        EnvironmentAction(**sun).execute(world)
        assert self._light(world) == light
        assert self._seen(world) == pytest.approx(after)
        forget_weather_conditions()

    def test_a_sunrise_after_a_time_of_day_alone_gives_the_day_back(self) -> None:
        """The recorded time of day follows the sun: a night then a day again
        is seen in each light, at the quantile the config drew."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        config = {"time_of_day": "day", "visibility_quantile": 0.2}
        world = self._by_light(config)
        day = self._seen(world)
        assert day == pytest.approx(280.0)
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert self._seen(world) == pytest.approx(
            resolve_environment({"time_of_day": "night", "visibility_quantile": 0.2})[
                "visibility_m"
            ]
        )
        EnvironmentAction(sun_altitude_angle=45.0).execute(world)
        assert self._seen(world) == pytest.approx(day)
        forget_weather_conditions()

    def test_a_visibility_given_outright_with_a_time_of_day_is_kept(self) -> None:
        """A visibility outside what the time of day leaves is one given
        outright: a sun moved into the night keeps it, in the config or
        from a later action."""
        world = self._by_light({"time_of_day": "day", "visibility_m": 1000.0})
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert self._seen(world) == 1000.0
        world = self._by_light({"time_of_day": "day"})
        EnvironmentAction(visibility_m=1000.0).execute(world)
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert self._seen(world) == 1000.0
        forget_weather_conditions()

    def test_forgetting_the_conditions_forgets_the_time_of_day(self) -> None:
        world = self._by_light({"time_of_day": "day"})
        forget_weather_conditions()
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        assert self._seen(world) == pytest.approx(325.0)

    def test_a_mid_run_rain_at_night_is_seen_in_the_nights_light(self) -> None:
        from autoware_carla_scenario.weather_rules import resolve_environment

        world = self._mid_run(-45.0, {"time_of_day": "night"})
        EnvironmentAction(**resolve_environment({"rainfall_rate_mm_h": 5.0})).execute(
            world
        )
        expected = resolve_environment(
            {"rainfall_rate_mm_h": 5.0, "time_of_day": "night"}
        )
        assert self._seen(world) == pytest.approx(expected["visibility_m"])
        forget_weather_conditions()

    def test_the_first_action_keeps_its_own(self) -> None:
        """Nothing recorded before it: the config's own visibility, as it was."""
        from autoware_carla_scenario.weather_rules import resolve_environment

        forget_weather_conditions()
        world = _world(sun_altitude_angle=-45.0)
        world.id = next(_world_ids)
        rain = resolve_environment({"rainfall_rate_mm_h": 5.0})
        EnvironmentAction(**rain).execute(world)
        assert self._seen(world) == pytest.approx(rain["visibility_m"])
        forget_weather_conditions()

    def test_a_visibility_given_outright_mid_run_is_kept(self) -> None:
        world = self._mid_run(
            -45.0, {"fog_visibility_range_m": 50.0, "time_of_day": "night"}
        )
        EnvironmentAction(rainfall_rate_mm_h=5.0, visibility_m=80.0).execute(world)
        assert self._seen(world) == 80.0
        EnvironmentAction(visibility_m=300.0).execute(world)
        assert self._seen(world) == 300.0
        forget_weather_conditions()

    def test_the_probe_reads_it(self) -> None:
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = 5
        assert probes.visibility(world) is None
        EnvironmentAction(visibility_m=60.0).execute(world)
        assert probes.visibility(world) == 60.0

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"visibility_m": 0.0}, "positive"),
            ({"tire_friction_quantile": -0.1}, r"\[0, 1\]"),
        ],
    )
    def test_out_of_range_is_refused(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            EnvironmentAction(**kwargs)


def test_the_wind_speed_is_recorded_and_the_cloud_cover_named() -> None:
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import add_environment
    from autoware_carla_scenario.odd import probes

    forget_weather_conditions()
    registered: list = []
    scenario = SimpleNamespace(register_init=registered.append)
    add_environment(
        OmegaConf.create(
            {"environment": {"wind_speed_kmh": 30, "cloud_cover": "overcast"}}
        ),
        scenario,  # type: ignore[arg-type]
    )
    (action,) = registered
    assert action.settings["cloudiness"] >= 70.0
    assert probes.intensity_level(action.settings["wind_intensity"]) == "moderate"
    world = _world()
    world.id = 9
    action.execute(world)
    assert probes.wind_speed_kmh(world) == 30.0
    with pytest.raises(ValueError, match=r"environment\.cloud_cover must be one of"):
        add_environment(
            OmegaConf.create({"environment": {"cloud_cover": "stormy"}}),
            scenario,  # type: ignore[arg-type]
        )
    forget_weather_conditions()


class TestCloudCover:
    """The cloud cover a run is set to is what the ODD measures (#1930)."""

    def _add(self, environment: dict) -> EnvironmentAction:
        from types import SimpleNamespace

        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import add_environment

        registered: list = []
        add_environment(
            OmegaConf.create({"environment": environment}),
            SimpleNamespace(register_init=registered.append),  # type: ignore[arg-type]
        )
        (action,) = registered
        return action

    def _measured(self, action: EnvironmentAction) -> Any:
        from autoware_carla_scenario.odd import probes

        world = _world()
        world.id = 11
        forget_weather_conditions()
        probes.reset_probes()
        action.execute(world)
        try:
            return probes.cloud_cover(world), world.get_weather().cloudiness
        finally:
            forget_weather_conditions()
            probes.reset_probes()

    @pytest.mark.parametrize("sky", ["clear", "partly_cloudy"])
    def test_a_sky_drawn_in_rain_is_measured_as_drawn(self, sky: str) -> None:
        from autoware_carla_scenario.odd import probes

        action = self._add({"rainfall_rate_mm_h": 5.0, "cloud_cover": sky})
        measured, cloudiness = self._measured(action)
        # The rain clouds CARLA's sky past the label...
        assert probes.cloud_cover_level(cloudiness) != sky
        # ...and the run is still measured as the sky it was set to.
        assert measured == sky

    def test_without_a_cloud_cover_carlas_cloudiness_is_measured(self) -> None:
        measured, _ = self._measured(EnvironmentAction(cloudiness=80.0))
        assert measured == "overcast"
        # Rain without a cloud cover: CARLA's cloudiness, which the rain sets.
        measured, cloudiness = self._measured(self._add({"rainfall_rate_mm_h": 5.0}))
        assert cloudiness >= 70.0 and measured == "overcast"

    def test_another_world_does_not_read_it(self) -> None:
        from autoware_carla_scenario.actions.environment import world_cloud_cover

        forget_weather_conditions()
        world = _world()
        world.id = 12
        action = EnvironmentAction(cloud_cover="clear")
        assert action.sets_conditions and action.settings == {}
        action.execute(world)
        world.set_weather.assert_not_called()
        assert world_cloud_cover(12) == "clear"
        assert world_cloud_cover(13) is None and world_cloud_cover(None) is None
        forget_weather_conditions()
        assert world_cloud_cover(12) is None

    def test_a_cover_not_in_the_taxonomy_is_refused(self) -> None:
        from autoware_carla_scenario.actions import environment
        from autoware_carla_scenario.odd import probes

        assert list(environment._CLOUD_COVERS) == probes.CLOUD_COVERS
        with pytest.raises(ValueError, match=r"cloud_cover must be one of"):
            EnvironmentAction(cloud_cover="stormy")


class TestWhatResolveEnvironmentPassesThrough:
    """``EnvironmentAction(**resolve_environment(...))`` builds whatever the
    conditions name, ``time_of_day`` and ``visibility_quantile`` included,
    which the action checks and does not apply (#2849)."""

    @pytest.mark.parametrize(
        "conditions",
        [
            {"time_of_day": "night"},
            {"time_of_day": "dusk", "rainfall_rate_mm_h": 5.0},
            {"rainfall_rate_mm_h": 5.0, "visibility_quantile": 0.2},
        ],
    )
    def test_the_documented_idiom_builds_and_runs(
        self, conditions: dict[str, Any]
    ) -> None:
        from autoware_carla_scenario.weather_rules import resolve_environment

        settings = resolve_environment(conditions)
        action = EnvironmentAction(**settings)
        assert "time_of_day" not in action.settings
        assert "visibility_quantile" not in action.settings
        action.execute(_world())

    def test_they_are_not_applied(self) -> None:
        world = _world(sun_altitude_angle=70.0)
        action = EnvironmentAction(time_of_day="night", visibility_quantile=0.2)
        assert action.settings == {} and not action.sets_conditions
        action.execute(world)
        world.set_weather.assert_not_called()

    def test_they_are_keyword_only(self) -> None:
        import inspect

        parameters = inspect.signature(EnvironmentAction.__init__).parameters
        for name in ("time_of_day", "visibility_quantile"):
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert parameters[name].default is None

    def test_a_time_of_day_not_in_the_taxonomy_is_refused(self) -> None:
        from autoware_carla_scenario.actions import environment
        from autoware_carla_scenario.odd import probes

        assert list(environment._TIMES_OF_DAY) == probes.TIMES_OF_DAY
        with pytest.raises(ValueError, match=r"time_of_day must be one of"):
            EnvironmentAction(time_of_day="midnight")

    @pytest.mark.parametrize("value", [-0.1, 1.5, math.nan, True])
    def test_a_visibility_quantile_outside_0_1_is_refused(self, value: float) -> None:
        with pytest.raises(ValueError, match=r"visibility_quantile"):
            EnvironmentAction(visibility_quantile=value)

    def test_the_run_config_passes_them_to_the_action(self) -> None:
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import add_environment

        registered: list[EnvironmentAction] = []
        scenario = SimpleNamespace(register_init=registered.append)
        cfg = OmegaConf.create(
            "environment: {time_of_day: night, rainfall_rate_mm_h: 5.0, "
            "visibility_quantile: 0.2}"
        )
        add_environment(cfg, scenario)  # type: ignore[arg-type]
        (action,) = registered
        assert action.settings["sun_altitude_angle"] < 0.0
