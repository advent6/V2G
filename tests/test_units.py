"""单位, 效率与退化口径测试."""

from __future__ import annotations

import math

import pytest

from v2g.battery import calendar_loss, posthoc_degradation
from v2g.config import BatteryConfig


def test_charge_efficiency_balance(battery: BatteryConfig) -> None:
    """7 kW 充电 1 h, eta=0.92 -> 电池侧 6.44 kWh."""
    p_ac = 7.0
    hours = 1.0
    assert math.isclose(battery.eta_ch * p_ac * hours, 6.44, rel_tol=1e-9)


def test_lambda_reference_formula(battery: BatteryConfig) -> None:
    expected_dis = 600.0 * 0.9 / (4000 * 0.8)
    assert math.isclose(battery.lambda_dis_ref(), expected_dis, rel_tol=1e-12)
    expected_thr = expected_dis / 2.0
    assert math.isclose(battery.lambda_thr_ref(), expected_thr, rel_tol=1e-12)


def test_lambda_dod_aware_penalizes_shallow_cycles(battery: BatteryConfig) -> None:
    shallow = battery.lambda_thr(dod_med=0.1)
    deep = battery.lambda_thr(dod_med=0.8)
    assert shallow > deep
    assert math.isclose(deep, battery.lambda_thr_ref(), rel_tol=0.05)


def test_custom_lambda_is_throughput(battery: BatteryConfig) -> None:
    custom = battery.model_copy(
        update={"lambda_mode": "custom", "lambda_custom": 0.123}
    )
    assert math.isclose(custom.lambda_thr(), 0.123, rel_tol=1e-12)
    assert math.isclose(custom.lambda_dis(), 0.123 * 2.0, rel_tol=1e-12)


def test_calendar_loss_monotonic() -> None:
    short = calendar_loss(0.5, 30, "LFP")
    long = calendar_loss(0.5, 365, "LFP")
    assert 0 < short < long
    high_soc = calendar_loss(0.9, 365, "NMC")
    low_soc = calendar_loss(0.5, 365, "NMC")
    assert high_soc > low_soc


def test_posthoc_degradation_returns_all_terms(battery: BatteryConfig) -> None:
    soc = [0.5, 0.6, 0.4, 0.5, 0.7, 0.55]
    result = posthoc_degradation(soc, battery, days=1.0)
    assert result["efc"] > 0
    assert result["cyclic_capacity_loss"] >= 0
    assert result["calendar_capacity_loss"] > 0
    assert result["lambda_dis_eq"] is not None


def test_throughput_lambda_full_cycle_consistency(battery: BatteryConfig) -> None:
    """一个电池侧满循环的成本应与 lambda_dis 口径一致."""
    q = 0.8 * battery.capacity_kwh
    cycle_cost = battery.lambda_thr_ref() * 2.0 * q
    assert math.isclose(cycle_cost, battery.lambda_dis_ref() * q, rel_tol=1e-12)
