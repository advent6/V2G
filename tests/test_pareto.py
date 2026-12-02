"""Pareto 前沿测试."""

from __future__ import annotations

from v2g.config import BatteryConfig, OptimizationConfig
from v2g.fleet import estimate_buffer_steps, generate_synthetic_fleet
from v2g.pareto import pareto_front
from v2g.simulation import calibrate_for_fleet
from v2g.tariff import load_tariff


def test_pareto_front_is_non_dominated() -> None:
    battery = BatteryConfig()
    opt = OptimizationConfig(time_limit_s=10.0, mip_gap=0.005)
    fleet = generate_synthetic_fleet(
        n_vehicles=4, n_evse=4, seed=13, tariff=load_tariff("gd_2026")
    )
    buffer = estimate_buffer_steps(fleet, alpha=0.1)
    calibration, _ = calibrate_for_fleet(fleet, battery, opt, buffer_steps=buffer)
    result = pareto_front(
        fleet,
        battery,
        opt,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        points=4,
        methods=("epsilon",),
    )
    assert not result.points.empty
    assert result.payoff["f1_nadir"] >= result.payoff["f1_ideal"] - 1e-9
    assert result.payoff["f2_nadir"] >= result.payoff["f2_ideal"] - 1e-9
    points = result.points
    for i, row in points.iterrows():
        for j, other in points.iterrows():
            if i == j:
                continue
            dominated = (
                other["f1_cny"] <= row["f1_cny"] + 1e-6
                and other["f2_cny"] <= row["f2_cny"] + 1e-6
                and (
                    other["f1_cny"] < row["f1_cny"] - 1e-6
                    or other["f2_cny"] < row["f2_cny"] - 1e-6
                )
            )
            assert not dominated
    assert result.knee_index is not None
    assert abs(result.payoff["f1_ideal"] - points["f1_cny"].min()) < 1e-6
    assert abs(result.payoff["f1_nadir"] - points["f1_cny"].max()) < 1e-6
    assert abs(result.payoff["f2_ideal"] - points["f2_cny"].min()) < 1e-6
    assert abs(result.payoff["f2_nadir"] - points["f2_cny"].max()) < 1e-6
    assert "shortfall_penalty_cny" in points
    assert "f1_with_planned_shortfall_cny" in points
    assert (points["shortfall_penalty_cny"] >= 0).all()
    assert (
        (points["f1_with_planned_shortfall_cny"] - points["f1_cny"]
         - points["shortfall_penalty_cny"]).abs() < 1e-6
    ).all()


def test_weighted_pareto_is_non_dominated() -> None:
    """加权和方法也应返回非支配解(覆盖 epsilon 之外的另一条求解路径)."""
    battery = BatteryConfig()
    opt = OptimizationConfig(time_limit_s=10.0, mip_gap=0.005)
    fleet = generate_synthetic_fleet(
        n_vehicles=4, n_evse=4, seed=13, tariff=load_tariff("gd_2026")
    )
    buffer = estimate_buffer_steps(fleet, alpha=0.1)
    calibration, _ = calibrate_for_fleet(fleet, battery, opt, buffer_steps=buffer)
    result = pareto_front(
        fleet,
        battery,
        opt,
        buffer_steps=buffer,
        lambda_calibration=calibration,
        points=4,
        methods=("epsilon", "weighted"),
    )
    assert not result.points.empty
    points = result.points
    for i, row in points.iterrows():
        for j, other in points.iterrows():
            if i == j:
                continue
            dominated = (
                other["f1_cny"] <= row["f1_cny"] + 1e-6
                and other["f2_cny"] <= row["f2_cny"] + 1e-6
                and (
                    other["f1_cny"] < row["f1_cny"] - 1e-6
                    or other["f2_cny"] < row["f2_cny"] - 1e-6
                )
            )
            assert not dominated
