"""多目标 Pareto 前沿: 归一化加权和 + epsilon-约束.

流程:
1. 解 min f1 与 min f2 得到 payoff table 的 ideal/nadir.
2. epsilon-约束在 f2 的 ideal 到 nadir 间扫描, 最小化 f1.
3. 加权和用归一化目标, 作为支持解对照.
4. 非支配过滤, 输出膝点与每个点的实际 gap.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .battery import LambdaCalibration
from .config import BatteryConfig, OptimizationConfig
from .fleet import FleetDay
from .optimizer import OptimizationError, Schedule, solve_horizon


@dataclass
class ParetoResult:
    """Pareto 前沿结果."""

    points: pd.DataFrame
    schedules: dict[int, Schedule]
    payoff: dict[str, float]
    knee_index: int | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def knee(self) -> pd.Series | None:
        if self.knee_index is None or self.knee_index not in self.points.index:
            return None
        return self.points.loc[self.knee_index]


def _schedule_metrics(
    schedule: Schedule,
    fleet: FleetDay,
    battery: BatteryConfig,
    point_id: int,
    *,
    method: str,
    weight: float | None = None,
    epsilon: float | None = None,
    shortfall_penalty_rate: float = 0.0,
) -> dict[str, Any]:
    cap_map = {v.vehicle_id: v.capacity_kwh for v in fleet.vehicles}
    caps = np.array([cap_map.get(vid, battery.capacity_kwh) for vid in schedule.vehicle_ids])
    throughput = battery.eta_ch * schedule.p_ch + schedule.p_dis / battery.eta_dis
    efc_total = (
        float(
            np.sum(
                throughput
                * fleet.dt_h
                / (2.0 * np.maximum(caps, 1e-9))[:, None]
            )
        )
        if len(caps)
        else 0.0
    )
    shortfall = float(np.sum(schedule.shortfall_kwh)) if schedule.shortfall_kwh.size else 0.0
    shortfall_penalty = float(shortfall_penalty_rate) * shortfall
    satisfied = (
        float(np.mean(schedule.shortfall_kwh <= 1e-6))
        if schedule.shortfall_kwh.size
        else 1.0
    )
    return {
        "point_id": point_id,
        "method": method,
        "weight": weight,
        "epsilon": epsilon,
        "f1_cny": schedule.f1,
        "f2_cny": schedule.f2,
        "efc_total": efc_total,
        "charge_kwh_ac": float(schedule.p_ch.sum() * fleet.dt_h),
        "discharge_kwh_ac": float(schedule.p_dis.sum() * fleet.dt_h),
        "peak_import_kw": float(schedule.p_imp.max()) if schedule.p_imp.size else 0.0,
        "shortfall_kwh": shortfall,
        "shortfall_penalty_cny": shortfall_penalty,
        "f1_with_planned_shortfall_cny": schedule.f1 + shortfall_penalty,
        "shortfall_basis": "planned_declared_or_robust",
        "satisfaction_rate": satisfied,
        "solve_time_s": float(schedule.solver.get("runtime_s", 0.0) or 0.0),
        "mip_gap": schedule.solver.get(
            "mip_gap_actual", schedule.solver.get("mip_rel_gap_requested")
        ),
        "status": schedule.solver.get("termination", ""),
    }


def compute_payoff(
    fleet: FleetDay,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    buffer_steps: int,
    lambda_thr: float,
    oracle: bool = False,
    horizon: int | None = None,
) -> tuple[dict[str, float], dict[str, Schedule]]:
    """求解 f1-only 与 f2-only, 得到 payoff table."""
    H = int(horizon if horizon is not None else fleet.steps)
    # 角点解用更严格的 gap, 减少把低质量 incumbent 当作 ideal/nadir.
    payoff_config = opt_config.model_copy(
        update={
            "mip_gap": min(0.001, float(opt_config.mip_gap)),
            "time_limit_s": max(float(opt_config.time_limit_s), 20.0),
        }
    )
    s_f1 = solve_horizon(
        fleet,
        0,
        H,
        battery,
        payoff_config,
        buffer_steps=buffer_steps,
        oracle=oracle,
        lambda_thr=lambda_thr,
        objective="f1",
    )
    s_f2 = solve_horizon(
        fleet,
        0,
        H,
        battery,
        payoff_config,
        buffer_steps=buffer_steps,
        oracle=oracle,
        lambda_thr=lambda_thr,
        objective="f2",
    )
    f1_ideal = float(s_f1.f1)
    f1_nadir = float(s_f2.f1)
    f2_ideal = float(s_f2.f2)
    f2_nadir = float(s_f1.f2)
    # nadir 必须不劣于 ideal; 数值退化时保持至少 1e-9 的区间
    if f1_nadir < f1_ideal:
        f1_ideal, f1_nadir = f1_nadir, f1_ideal
    if f2_nadir < f2_ideal:
        f2_ideal, f2_nadir = f2_nadir, f2_ideal
    payoff = {
        "f1_ideal": f1_ideal,
        "f1_nadir": f1_nadir,
        "f2_ideal": f2_ideal,
        "f2_nadir": f2_nadir,
        "f1_span": f1_nadir - f1_ideal,
        "f2_span": f2_nadir - f2_ideal,
    }
    return payoff, {"min_f1": s_f1, "min_f2": s_f2}


def _dominates(a: pd.Series, b: pd.Series, tol: float = 1e-6) -> bool:
    return (
        a["f1_cny"] <= b["f1_cny"] + tol
        and a["f2_cny"] <= b["f2_cny"] + tol
        and (
            a["f1_cny"] < b["f1_cny"] - tol
            or a["f2_cny"] < b["f2_cny"] - tol
        )
    )


def _dedupe_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """按目标值去重并做非支配过滤."""
    if df.empty:
        return df
    work = df.copy()
    work["_key"] = list(
        zip(np.round(work["f1_cny"], 6), np.round(work["f2_cny"], 6))
    )
    work = work.drop_duplicates(subset="_key", keep="first").drop(columns="_key")
    keep_mask = []
    for idx, row in work.iterrows():
        dominated = any(
            _dominates(other, row)
            for j, other in work.iterrows()
            if j != idx
        )
        keep_mask.append(not dominated)
    work = work.loc[keep_mask].copy()
    return work.sort_values(["f1_cny", "f2_cny"]).reset_index(drop=True)


def _payoff_from_front(df: pd.DataFrame, fallback: dict[str, float]) -> dict[str, float]:
    """用实际非支配前沿的极值重算 ideal/nadir, 修正单目标角点退化与 gap 影响."""
    if df.empty:
        return fallback
    f1_ideal = float(df["f1_cny"].min())
    f1_nadir = float(df["f1_cny"].max())
    f2_ideal = float(df["f2_cny"].min())
    f2_nadir = float(df["f2_cny"].max())
    return {
        "f1_ideal": f1_ideal,
        "f1_nadir": f1_nadir,
        "f2_ideal": f2_ideal,
        "f2_nadir": f2_nadir,
        "f1_span": max(f1_nadir - f1_ideal, 1e-9),
        "f2_span": max(f2_nadir - f2_ideal, 1e-9),
    }


def pareto_front(
    fleet: FleetDay,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    buffer_steps: int,
    lambda_calibration: LambdaCalibration | None = None,
    lambda_thr: float | None = None,
    points: int | None = None,
    methods: tuple[str, ...] = ("epsilon", "weighted"),
    oracle: bool = False,
) -> ParetoResult:
    """生成 Pareto 前沿."""
    lam = float(
        lambda_thr
        if lambda_thr is not None
        else (lambda_calibration.lambda_thr if lambda_calibration else battery.lambda_thr())
    )
    payoff0, seeds = compute_payoff(
        fleet,
        battery,
        opt_config,
        buffer_steps=buffer_steps,
        lambda_thr=lam,
        oracle=oracle,
    )
    n_points = int(points if points is not None else opt_config.pareto_points)
    rows: list[dict[str, Any]] = []
    schedules: dict[int, Schedule] = {}
    next_id = 0

    for key, sched in seeds.items():
        rows.append(
            _schedule_metrics(
                sched,
                fleet,
                battery,
                next_id,
                method=key,
                shortfall_penalty_rate=float(opt_config.shortfall_penalty),
            )
        )
        schedules[next_id] = sched
        next_id += 1

    if "epsilon" in methods:
        eps_values = np.linspace(payoff0["f2_ideal"], payoff0["f2_nadir"], n_points)
        for eps in eps_values:
            try:
                sched = solve_horizon(
                    fleet,
                    0,
                    fleet.steps,
                    battery,
                    opt_config,
                    buffer_steps=buffer_steps,
                    oracle=oracle,
                    lambda_thr=lam,
                    objective="epsilon",
                    epsilon=float(eps),
                )
            except OptimizationError:
                continue
            rows.append(
                _schedule_metrics(
                    sched,
                    fleet,
                    battery,
                    next_id,
                    method="epsilon",
                    epsilon=float(eps),
                    shortfall_penalty_rate=float(opt_config.shortfall_penalty),
                )
            )
            schedules[next_id] = sched
            next_id += 1

    # 先用 epsilon 前沿的实际极值修正 payoff, 再做加权和
    df = _dedupe_and_filter(pd.DataFrame(rows))
    payoff = _payoff_from_front(df, payoff0)
    f1_ref = (payoff["f1_ideal"], payoff["f1_nadir"])
    f2_ref = (payoff["f2_ideal"], payoff["f2_nadir"])

    if "weighted" in methods:
        for weight in np.linspace(0.0, 1.0, n_points):
            try:
                sched = solve_horizon(
                    fleet,
                    0,
                    fleet.steps,
                    battery,
                    opt_config,
                    buffer_steps=buffer_steps,
                    oracle=oracle,
                    lambda_thr=lam,
                    objective="weighted",
                    weight=float(weight),
                    f1_ref=f1_ref,
                    f2_ref=f2_ref,
                )
            except OptimizationError:
                continue
            rows.append(
                _schedule_metrics(
                    sched,
                    fleet,
                    battery,
                    next_id,
                    method="weighted",
                    weight=float(weight),
                    shortfall_penalty_rate=float(opt_config.shortfall_penalty),
                )
            )
            schedules[next_id] = sched
            next_id += 1

    df = _dedupe_and_filter(pd.DataFrame(rows))
    if df.empty:
        return ParetoResult(df, {}, payoff0, None)
    payoff = _payoff_from_front(df, payoff)
    # schedules 需要按保留后的 point_id 映射
    schedules = {int(pid): schedules[int(pid)] for pid in df["point_id"] if int(pid) in schedules}

    # 膝点: 归一化空间到两端点连线的最大垂直距离
    knee_index: int | None = None
    if len(df) >= 3:
        x = (df["f1_cny"] - payoff["f1_ideal"]) / max(payoff["f1_span"], 1e-9)
        y = (df["f2_cny"] - payoff["f2_ideal"]) / max(payoff["f2_span"], 1e-9)
        x0, y0 = float(x.iloc[0]), float(y.iloc[0])
        x1, y1 = float(x.iloc[-1]), float(y.iloc[-1])
        denom = np.hypot(x1 - x0, y1 - y0)
        if denom > 1e-12:
            dist = np.abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / denom
            knee_index = int(dist.idxmax())
    if knee_index is None and len(df) > 0:
        knee_index = int(df.index[0])

    return ParetoResult(
        points=df,
        schedules=schedules,
        payoff=payoff,
        knee_index=knee_index,
        metadata={
            "lambda_thr": lam,
            "buffer_steps": buffer_steps,
            "method": ",".join(methods),
            "n_points": len(df),
            "payoff0": payoff0,
        },
    )
