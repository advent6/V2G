"""闭环仿真测试."""

from __future__ import annotations

import numpy as np
import pytest

from v2g.config import BatteryConfig, OptimizationConfig
from v2g.fleet import estimate_buffer_steps, generate_synthetic_fleet
from v2g.simulation import (
    calibrate_for_fleet,
    run_simulation,
    run_strategy_suite,
)
from v2g.tariff import load_tariff

from conftest import make_fleet, make_vehicle


def _setup(seed: int = 5, n: int = 8):
    battery = BatteryConfig()
    opt = OptimizationConfig(time_limit_s=10.0, mip_gap=0.005)
    fleet = generate_synthetic_fleet(
        n_vehicles=n, n_evse=n, seed=seed, tariff=load_tariff("gd_2026")
    )
    buffer = estimate_buffer_steps(fleet, alpha=0.1)
    calibration, _ = calibrate_for_fleet(fleet, battery, opt, buffer_steps=buffer)
    return fleet, battery, opt, buffer, calibration


def test_suite_runs_and_shapes() -> None:
    fleet, battery, opt, buffer, calibration = _setup()
    results = run_strategy_suite(
        fleet,
        battery,
        opt,
        strategies=("uncontrolled", "v1g", "deterministic", "robust"),
        buffer_steps=buffer,
        lambda_calibration=calibration,
        mpc_enabled=True,
        horizon_steps=32,
        day_ahead=False,
    )
    assert set(results) == {"uncontrolled", "v1g", "deterministic", "robust"}
    for result in results.values():
        n = len(fleet.vehicles)
        assert result.steps.shape[0] == 96
        assert result.soc_kwh.shape == (n, 97)
        assert result.p_ch_kw.shape == (n, 96)
        assert 0.0 <= result.metrics["soc_satisfaction_rate"] <= 1.0
        assert result.metrics["simultaneous_charge_discharge_steps"] == 0
        final = result.soc_kwh[:, -1]
        assert np.all(final >= -1e-6)


def test_uncontrolled_meets_demand_without_demand_noise() -> None:
    fleet = generate_synthetic_fleet(
        n_vehicles=10,
        n_evse=10,
        seed=21,
        tariff=load_tariff("gd_2026"),
        demand_noise=0.0,
    )
    result = run_simulation(
        fleet,
        BatteryConfig(),
        OptimizationConfig(),
        strategy="uncontrolled",
        mpc_enabled=False,
    )
    assert result.metrics["soc_satisfaction_rate"] >= 0.99


def test_robust_improves_or_matches_deterministic() -> None:
    fleet, battery, opt, buffer, calibration = _setup(seed=11)
    det = run_simulation(
        fleet,
        battery,
        opt,
        strategy="deterministic",
        mpc_enabled=True,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        horizon_steps=32,
        day_ahead=False,
    )
    rob = run_simulation(
        fleet,
        battery,
        opt,
        strategy="robust",
        mpc_enabled=True,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        horizon_steps=32,
        day_ahead=False,
    )
    assert rob.metrics["soc_satisfaction_rate"] >= det.metrics["soc_satisfaction_rate"]


def test_peak_is_capped_for_optimizer() -> None:
    fleet, battery, opt, buffer, calibration = _setup(seed=31, n=10)
    result = run_simulation(
        fleet,
        battery,
        opt,
        strategy="robust",
        mpc_enabled=True,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        horizon_steps=32,
        day_ahead=False,
    )
    assert result.metrics["peak_import_kw"] <= fleet.site_limit_kw * 1.02
    assert result.metrics["overload_kwh"] <= 10.0


def test_shortfall_penalty_excludes_infeasible_demand() -> None:
    """物理不可行缺口不应计入策略惩罚."""
    vehicle = make_vehicle(
        "V1", arrival=0, departure_declared=8, departure_actual=4,
        e0=5.0, e_req=40.0, capacity=60.0, p_ch=7.0,
    )
    fleet = make_fleet([vehicle], load_tariff("flat"))
    opt = OptimizationConfig(shortfall_penalty=5.0)
    result = run_simulation(
        fleet,
        BatteryConfig(),
        opt,
        strategy="deterministic",
        mpc_enabled=False,
    )
    m = result.metrics
    assert m["shortfall_kwh"] > 0
    assert m["infeasible_shortfall_kwh"] > 0
    assert m["avoidable_shortfall_kwh"] == pytest.approx(0.0)
    assert m["shortfall_penalty_cny"] == pytest.approx(0.0)
    assert m["net_cost_with_deg_cny"] == pytest.approx(
        m["net_energy_cost_cny"] + m["degradation_cost_cny"]
    )


def test_shortfall_penalty_is_wired_into_avoidable_cost() -> None:
    """可避免缺口应货币化计入净成本."""
    from v2g.tariff import Tariff

    charge = tuple([1.0] * 4 + [0.2] * 20)
    feedin = tuple([0.3] * 24)
    tariff = Tariff(name="test_avoidable", charge_price_24=charge, feedin_price_24=feedin)
    vehicle = make_vehicle(
        "V1", arrival=0, departure_declared=8, departure_actual=4,
        e0=30.0, e_req=35.0, capacity=60.0, p_ch=7.0,
    )
    fleet = make_fleet([vehicle], tariff)
    opt = OptimizationConfig(shortfall_penalty=5.0)
    result = run_simulation(
        fleet,
        BatteryConfig(),
        opt,
        strategy="deterministic",
        mpc_enabled=False,
    )
    m = result.metrics
    assert m["shortfall_kwh"] > 0
    assert m["infeasible_shortfall_kwh"] == pytest.approx(0.0)
    assert m["avoidable_shortfall_kwh"] > 0
    assert m["shortfall_penalty_cny"] == pytest.approx(
        5.0 * m["avoidable_shortfall_kwh"]
    )
    assert m["net_cost_with_deg_cny"] == pytest.approx(
        m["net_energy_cost_cny"] + m["degradation_cost_cny"] + m["shortfall_penalty_cny"]
    )


def test_energy_conservation_per_vehicle() -> None:
    """执行层单车 SOC 变化应精确等于充放电积分(eta 已换算)."""
    fleet, battery, opt, buffer, calibration = _setup(seed=7, n=8)
    result = run_simulation(
        fleet,
        battery,
        opt,
        strategy="robust",
        mpc_enabled=True,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        horizon_steps=32,
        day_ahead=False,
    )
    dt = fleet.dt_h
    for i, v in enumerate(fleet.vehicles):
        delta = float(result.soc_kwh[i, -1] - v.e0_kwh)
        expected = dt * (
            battery.eta_ch * float(result.p_ch_kw[i].sum())
            - float(result.p_dis_kw[i].sum()) / battery.eta_dis
        )
        assert abs(delta - expected) < 1e-6 * max(1.0, v.capacity_kwh)


def test_no_discharge_when_all_unwilling() -> None:
    """参与率为 0 时, 任何策略都不应放电, 参与率指标为 0."""
    battery = BatteryConfig()
    opt = OptimizationConfig()
    fleet = generate_synthetic_fleet(
        n_vehicles=6, n_evse=6, seed=5, participation=0.0,
        tariff=load_tariff("gd_2026"),
    )
    result = run_simulation(
        fleet,
        battery,
        opt,
        strategy="robust",
        mpc_enabled=True,
        horizon_steps=16,
        day_ahead=False,
    )
    assert result.metrics["discharge_kwh_ac"] == 0.0
    assert result.metrics["participation_rate"] == 0.0


def test_soc_stays_within_bounds() -> None:
    fleet, battery, opt, buffer, calibration = _setup(seed=41, n=6)
    result = run_simulation(
        fleet,
        battery,
        opt,
        strategy="robust",
        mpc_enabled=True,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        horizon_steps=32,
        day_ahead=False,
    )
    caps = np.array([v.capacity_kwh for v in fleet.vehicles])
    low = battery.soc_min * caps[:, None] - 1e-6
    high = battery.soc_max * caps[:, None] + 1e-6
    assert np.all(result.soc_kwh >= low)
    assert np.all(result.soc_kwh <= high)
