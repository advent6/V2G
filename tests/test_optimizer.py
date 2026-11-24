"""MILP 约束与目标测试."""

from __future__ import annotations

import numpy as np
import pytest

from v2g.config import BatteryConfig, OptimizationConfig
from v2g.optimizer import OptimizationError, solve_horizon
from v2g.tariff import Tariff, load_tariff

from conftest import make_fleet, make_vehicle


@pytest.fixture
def opt_config() -> OptimizationConfig:
    return OptimizationConfig(time_limit_s=10.0, mip_gap=0.001)


def test_terminal_soc_is_met(
    battery: BatteryConfig, opt_config: OptimizationConfig, flat_tariff: Tariff
) -> None:
    vehicle = make_vehicle(e0=10, e_req=20, departure_declared=8)
    fleet = make_fleet([vehicle], flat_tariff, site_limit=30, baseload=5)
    schedule = solve_horizon(
        fleet, 0, 8, battery, opt_config, buffer_steps=0, lambda_thr=0.0
    )
    assert schedule.vehicle_ids == ["V1"]
    assert schedule.soc_kwh[0, -1] >= 20.0 - 1e-6


def test_complementarity_and_site_mode(
    battery: BatteryConfig, opt_config: OptimizationConfig, flat_tariff: Tariff
) -> None:
    vehicles = [
        make_vehicle("V1", e0=40, e_req=10, departure_declared=8),
        make_vehicle("V2", e0=10, e_req=40, departure_declared=8),
    ]
    fleet = make_fleet(vehicles, flat_tariff, site_limit=30, baseload=5)
    schedule = solve_horizon(
        fleet, 0, 8, battery, opt_config, buffer_steps=0, lambda_thr=0.0
    )
    assert np.all(schedule.p_ch * schedule.p_dis < 1e-9)
    # 站点级不允许同时充放
    for t in range(schedule.horizon):
        assert not (
            schedule.p_ch[:, t].sum() > 1e-6
            and schedule.p_dis[:, t].sum() > 1e-6
        )


def test_no_energy_from_nothing(
    battery: BatteryConfig, opt_config: OptimizationConfig
) -> None:
    """平价且无外部能量时, 站点净交换为零不应产生净收益."""
    tariff = Tariff(
        name="test_flat",
        charge_price_24=tuple([0.6] * 24),
        feedin_price_24=tuple([0.3] * 24),
    )
    vehicles = [
        make_vehicle("V1", e0=30, e_req=30, departure_declared=8),
        make_vehicle("V2", e0=30, e_req=30, departure_declared=8),
    ]
    fleet = make_fleet(vehicles, tariff, site_limit=30, baseload=0.0)
    schedule = solve_horizon(
        fleet, 0, 8, battery, opt_config, buffer_steps=0, lambda_thr=0.0
    )
    net = schedule.p_imp - schedule.p_exp
    assert np.allclose(net, 0.0, atol=1e-6)
    assert abs(schedule.f1) < 1e-6


def test_site_overload_is_penalized_not_infeasible(
    battery: BatteryConfig, opt_config: OptimizationConfig, flat_tariff: Tariff
) -> None:
    vehicle = make_vehicle(e0=5, e_req=40, departure_declared=4)
    fleet = make_fleet([vehicle], flat_tariff, site_limit=8, baseload=5)
    schedule = solve_horizon(
        fleet, 0, 4, battery, opt_config, buffer_steps=0, lambda_thr=0.0
    )
    assert schedule.soc_kwh[0, -1] >= schedule.e_req_eff_kwh[0] - 1e-5
    assert schedule.shortfall_kwh[0] > 0
    assert schedule.site_overload_kw.max() > 0


def test_infeasible_request_is_reported(
    battery: BatteryConfig, opt_config: OptimizationConfig, flat_tariff: Tariff
) -> None:
    # 1 个时步最多充 6.44 kWh, 需求 50 kWh 物理不可行
    vehicle = make_vehicle(e0=0, e_req=50, departure_declared=1)
    fleet = make_fleet([vehicle], flat_tariff, site_limit=50, baseload=0)
    schedule = solve_horizon(
        fleet, 0, 1, battery, opt_config, buffer_steps=0, lambda_thr=0.0
    )
    assert schedule.shortfall_kwh[0] > 0
    assert abs(schedule.e_req_eff_kwh[0] - 1.61) < 0.02
    assert abs(schedule.shortfall_kwh[0] - 48.39) < 0.02


def test_robust_buffer_shortens_window(
    battery: BatteryConfig, opt_config: OptimizationConfig, flat_tariff: Tariff
) -> None:
    vehicle = make_vehicle(e0=10, e_req=20, departure_declared=8)
    fleet = make_fleet([vehicle], flat_tariff, site_limit=30, baseload=5)
    sched = solve_horizon(
        fleet,
        0,
        8,
        battery,
        opt_config,
        buffer_steps=-2,
        lambda_thr=0.0,
    )
    assert sched.soc_kwh[0, 6] >= sched.e_req_eff_kwh[0] - 1e-6


def test_long_stay_target_not_capped_by_horizon(
    battery: BatteryConfig, opt_config: OptimizationConfig, flat_tariff: Tariff
) -> None:
    # 离网时间超出滚动时域, 车辆可在时域后继续充电, 不应误报需求不可行.
    vehicle = make_vehicle(e0=10, e_req=50, departure_declared=40)
    fleet = make_fleet([vehicle], flat_tariff, site_limit=30, baseload=5)
    schedule = solve_horizon(
        fleet,
        0,
        16,
        battery,
        opt_config,
        buffer_steps=0,
        lambda_thr=0.0,
    )
    assert schedule.e_req_eff_kwh[0] >= 49.999
    assert schedule.shortfall_kwh[0] == 0
