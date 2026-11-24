"""车队实例与合成数据测试."""

from __future__ import annotations

import numpy as np

from v2g.config import BatteryConfig
from conftest import make_fleet, make_vehicle
from v2g.fleet import (
    Vehicle,
    default_baseload,
    enforce_evse_capacity,
    estimate_buffer_steps,
    generate_synthetic_fleet,
)
from v2g.tariff import load_tariff


def test_synthetic_fleet_is_valid() -> None:
    fleet = generate_synthetic_fleet(
        n_vehicles=20, n_evse=20, seed=42, tariff=load_tariff("gd_2026")
    )
    assert fleet.validate() == []
    assert len(fleet.vehicles) > 0
    assert fleet.baseload_kw.shape == (96,)
    assert fleet.site_limit_kw >= fleet.baseload_kw.max()
    occupancy = fleet.connected_matrix(actual=True).sum(axis=0)
    assert int(occupancy.max()) <= fleet.n_evse


def test_buffer_is_non_positive() -> None:
    fleet = generate_synthetic_fleet(
        n_vehicles=30, n_evse=30, seed=7, tariff=load_tariff("gd_2026")
    )
    buffer = estimate_buffer_steps(fleet, alpha=0.1)
    assert buffer <= 0


def test_enforce_evse_capacity() -> None:
    vehicles = [
        Vehicle(
            vehicle_id=f"V{i}",
            arrival_step=0,
            departure_declared_step=8,
            departure_actual_step=8,
            e0_kwh=20,
            e_req_declared_kwh=25,
            e_req_actual_kwh=25,
            capacity_kwh=60,
        )
        for i in range(5)
    ]
    kept = enforce_evse_capacity(vehicles, n_evse=1, steps=96)
    assert len(kept) == 5
    occupancy = np.zeros(96, dtype=int)
    for v in kept:
        occupancy[v.arrival_step : v.departure_actual_step] += 1
    assert int(occupancy.max()) <= 1


def test_horizon_vehicles_relative_indices() -> None:
    battery = BatteryConfig()
    fleet = generate_synthetic_fleet(
        n_vehicles=10, n_evse=10, seed=11, tariff=load_tariff("gd_2026")
    )
    t0 = min(v.arrival_step for v in fleet.vehicles)
    horizon = fleet.horizon_vehicles(
        t0, 32, battery, buffer_steps=0, soc_now={fleet.vehicles[0].vehicle_id: 30.0}
    )
    assert horizon
    for hv in horizon:
        assert 0 <= hv.a < 32
        assert hv.d > 0
        assert hv.soc_min <= hv.e0_kwh / hv.capacity_kwh <= hv.soc_max


def test_default_baseload_shape_and_scale() -> None:
    profile = default_baseload(70.0, steps=96, baseload_share=0.35)
    assert profile.shape == (96,)
    assert profile.min() >= 0
    assert profile.max() > 0


def test_actually_departed_vehicle_is_not_a_phantom() -> None:
    battery = BatteryConfig()
    vehicle = make_vehicle(
        "V1", arrival=0, departure_declared=10, departure_actual=4, e0=20, e_req=30
    )
    fleet = make_fleet([vehicle], load_tariff("flat"))
    horizon = fleet.horizon_vehicles(
        6, 8, battery, soc_now={}, connected_ids=set()
    )
    assert horizon == []


def test_post_declared_connected_vehicle_can_only_charge() -> None:
    battery = BatteryConfig()
    vehicle = make_vehicle(
        "V1", arrival=0, departure_declared=5, departure_actual=10, e0=20, e_req=30
    )
    fleet = make_fleet([vehicle], load_tariff("flat"))
    horizon = fleet.horizon_vehicles(
        6, 4, battery, soc_now={"V1": 25.0}, connected_ids={"V1"}
    )
    assert len(horizon) == 1
    assert horizon[0].discharge_allowed is False
    assert horizon[0].usable_p_dis == 0.0
