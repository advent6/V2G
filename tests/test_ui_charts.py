"""前端可视化模块与时轴偏移单元测试."""

from __future__ import annotations

import numpy as np
import pandas as pd

from v2g.config import BatteryConfig, OptimizationConfig
from v2g.fleet import estimate_buffer_steps, generate_synthetic_fleet
from v2g.pareto import pareto_front
from v2g.simulation import calibrate_for_fleet, run_simulation, run_strategy_suite
from v2g.tariff import load_tariff, rotate_tariff
from v2g.ui_charts import (
    battery_profile_figure,
    cost_breakdown_figure,
    dispatch_figure,
    format_pareto_table,
    format_suite_summary,
    pareto_figure,
    pareto_schedule_figure,
    soc_heatmap,
    step_to_clock,
    strategy_load_comparison_figure,
    tariff_figure,
    vehicle_figure,
)


def test_tariff_figure_monotonic_when_rotated() -> None:
    """北京 08:00 起点旋转后，电价阶梯图 X 轴应严格单调递增，不折返."""
    tariff = rotate_tariff(load_tariff("gd_2026"), start_hour=8)
    fig = tariff_figure(tariff, start_hour=8)
    assert len(fig.data) == 2
    xs = pd.to_datetime(fig.data[0].x)
    assert len(xs) == 25
    assert xs.is_monotonic_increasing
    assert xs[0].hour == 8
    assert xs[-1].hour == 8
    assert xs[-1] > xs[0]


def test_step_to_clock_and_simulation_day_start_hour() -> None:
    """班次起始时刻为 08:00 时，步骤时刻列应从 08:00 开始."""
    assert step_to_clock(0, 0.25, start_hour=8) == "08:00"
    assert step_to_clock(64, 0.25, start_hour=8) == "次日 00:00"

    tariff = rotate_tariff(load_tariff("gd_2026"), start_hour=8)
    fleet = generate_synthetic_fleet(n_vehicles=4, n_evse=4, seed=9, tariff=tariff)
    fleet.metadata["day_start_hour"] = 8
    res = run_simulation(
        fleet,
        BatteryConfig(),
        OptimizationConfig(),
        strategy="uncontrolled",
        mpc_enabled=False,
    )
    assert res.steps["时刻"].iloc[0] == "08:00"
    assert res.steps["时刻"].iloc[4] == "09:00"


def test_all_ui_charts_and_formatters() -> None:
    battery = BatteryConfig()
    opt = OptimizationConfig(time_limit_s=10.0, mip_gap=0.01)
    fleet = generate_synthetic_fleet(
        n_vehicles=6, n_evse=6, seed=13, tariff=load_tariff("gd_2026")
    )
    buf = estimate_buffer_steps(fleet, alpha=0.1)
    cal, _ = calibrate_for_fleet(fleet, battery, opt, buffer_steps=buf)
    results = run_strategy_suite(
        fleet,
        battery,
        opt,
        strategies=("uncontrolled", "v1g", "deterministic", "robust"),
        buffer_steps=buf,
        lambda_calibration=cal,
        mpc_enabled=True,
        horizon_steps=24,
        day_ahead=False,
    )

    # 主图、对比图、成本构成图
    fig_disp = dispatch_figure(results["robust"], fleet)
    assert any("变压器上限" in (tr.name or "") for tr in fig_disp.data)
    # gd_2026 谷时: 00:00-08:00 与 23:00-24:00 两段阴影必须真正出现在图上
    assert len(fig_disp.layout.shapes) == 2
    spans = sorted(
        (pd.Timestamp(s.x0).hour, pd.Timestamp(s.x1).hour, pd.Timestamp(s.x1).day)
        for s in fig_disp.layout.shapes
    )
    assert spans[0][:2] == (0, 8)
    assert spans[1][0] == 23 and spans[1][1] == 0

    fig_cmp = strategy_load_comparison_figure(results, fleet)
    assert len(fig_cmp.data) >= len(results)

    fig_cost = cost_breakdown_figure(results)
    assert any(tr.name == "车队总净成本" for tr in fig_cost.data)

    # 热力图未连接时段应置空为 NaN
    fig_heat = soc_heatmap(results["robust"], fleet)
    z = np.asarray(fig_heat.data[0].z, dtype=float)
    connected = fleet.connected_matrix(actual=True)
    assert np.all(np.isnan(z[~connected]))
    assert np.all(~np.isnan(z[connected]))

    # 单车图
    fig_veh = vehicle_figure(results["robust"], fleet, fleet.vehicles[0].vehicle_id, battery)
    assert len(fig_veh.data) >= 4

    # 中文汇总表
    summary_cn = format_suite_summary(results)
    assert "策略" in summary_cn.columns
    assert "净成本(元)" in summary_cn.columns
    assert len(summary_cn) == len(results)

    # Pareto 图与联动调度预览图
    pr = pareto_front(
        fleet,
        battery,
        opt,
        buffer_steps=buf,
        lambda_calibration=cal,
        points=4,
        methods=("epsilon",),
    )
    first_pid = int(pr.points["point_id"].iloc[0])
    fig_p = pareto_figure(pr, selected_point_id=first_pid)
    assert len(fig_p.data) >= 2
    fig_ps = pareto_schedule_figure(pr.schedules[first_pid], fleet, first_pid)
    assert len(fig_ps.data) >= 4
    assert len(fig_ps.layout.shapes) == 2

    # 平价电价无谷时，不应绘制任何阴影
    flat = load_tariff("flat")
    assert len(tariff_figure(flat).layout.shapes) == 0
    flat_fleet = generate_synthetic_fleet(n_vehicles=3, n_evse=3, seed=3, tariff=flat)
    flat_res = run_simulation(
        flat_fleet, battery, opt, strategy="uncontrolled", mpc_enabled=False
    )
    assert len(dispatch_figure(flat_res, flat_fleet).layout.shapes) == 0
    p_table = format_pareto_table(pr)
    assert "解编号" in p_table.columns
    assert "f1 净成本(元)" in p_table.columns

    # 实车电池画像图
    sample_profile = {
        "dod_hist": [
            {"dod_low": 0.0, "dod_high": 0.05, "cycles": 1108.0, "share": 0.667},
            {"dod_low": 0.05, "dod_high": 0.1, "cycles": 132.0, "share": 0.080},
        ]
    }
    fig_bp = battery_profile_figure(sample_profile)
    assert len(fig_bp.data) == 1
