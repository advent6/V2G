"""测试公共夹具."""

from __future__ import annotations

import numpy as np
import pytest

from v2g.config import BatteryConfig, TimeConfig
from v2g.fleet import FleetDay, Vehicle
from v2g.tariff import Tariff, load_tariff


@pytest.fixture
def battery() -> BatteryConfig:
    return BatteryConfig()


@pytest.fixture
def time_config() -> TimeConfig:
    return TimeConfig()


@pytest.fixture
def flat_tariff() -> Tariff:
    return load_tariff("flat")


def make_vehicle(
    vid: str = "V1",
    *,
    arrival: int = 0,
    departure_declared: int = 8,
    departure_actual: int | None = None,
    e0: float = 10.0,
    e_req: float = 30.0,
    capacity: float = 60.0,
    p_ch: float = 7.0,
    p_dis: float = 7.0,
    willing: bool = True,
    bidirectional: bool = True,
) -> Vehicle:
    actual = departure_declared if departure_actual is None else departure_actual
    return Vehicle(
        vehicle_id=vid,
        arrival_step=arrival,
        departure_declared_step=departure_declared,
        departure_actual_step=actual,
        e0_kwh=e0,
        e_req_declared_kwh=e_req,
        e_req_actual_kwh=e_req,
        capacity_kwh=capacity,
        p_ch_max_kw=p_ch,
        p_dis_max_kw=p_dis,
        willing=willing,
        bidirectional=bidirectional,
        source="test",
        license="test",
    )


def make_fleet(
    vehicles: list[Vehicle],
    tariff: Tariff,
    *,
    steps: int = 96,
    n_evse: int | None = None,
    baseload: float | np.ndarray = 5.0,
    site_limit: float = 30.0,
    export_limit: float = 20.0,
    eta_ch: float = 0.92,
) -> FleetDay:
    base = (
        np.full(steps, float(baseload))
        if np.isscalar(baseload)
        else np.asarray(baseload, dtype=float)
    )
    return FleetDay(
        vehicles=vehicles,
        tariff=tariff,
        baseload_kw=base,
        n_evse=n_evse if n_evse is not None else max(len(vehicles), 1),
        site_limit_kw=site_limit,
        export_limit_kw=export_limit,
        steps=steps,
        dt_h=0.25,
        eta_ch=eta_ch,
    )
