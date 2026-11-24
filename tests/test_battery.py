"""雨流计数与 DoD 标定测试."""

from __future__ import annotations

import math

import numpy as np

from v2g.battery import calibrate_lambda, cycle_statistics, extract_cycles
from v2g.config import BatteryConfig


def test_rainflow_single_cycle(battery: BatteryConfig) -> None:
    cycles = extract_cycles([0.5, 0.6, 0.5], battery.capacity_kwh)
    assert len(cycles) >= 1
    assert math.isclose(float(cycles["count"].sum()), 1.0, rel_tol=1e-6)
    assert all(math.isclose(x, 0.1, rel_tol=1e-6) for x in cycles["dod"])


def test_cycle_statistics_damage_positive(battery: BatteryConfig) -> None:
    cycles = extract_cycles([0.2, 0.8, 0.2, 0.8, 0.2], battery.capacity_kwh)
    stats = cycle_statistics(cycles, battery)
    assert stats.efc > 0
    assert stats.damage > 0
    assert stats.degradation_cost_cny > 0
    assert stats.lambda_dis_eq is not None


def test_calibrate_lambda_shallow_cycles(battery: BatteryConfig) -> None:
    # 多次 10% DoD 浅循环
    soc = np.concatenate(
        [np.linspace(0.5, 0.6, 8), np.linspace(0.6, 0.5, 8)] * 4
    )
    cal = calibrate_lambda(soc.reshape(1, -1), battery)
    assert cal.dod_median is not None
    assert cal.dod_median < 0.2
    assert cal.lambda_thr > cal.reference_lambda_thr
    assert cal.ratio > 1.0


def test_calibrate_lambda_no_cycles_falls_back(battery: BatteryConfig) -> None:
    cal = calibrate_lambda(np.full((2, 20), 0.5), battery)
    assert math.isclose(cal.lambda_thr, cal.reference_lambda_thr, rel_tol=1e-9)
    assert cal.dod_median is None
