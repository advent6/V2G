"""闭环仿真: 车机智能体, 日前/滚动 MPC, 基线与指标.

设计要点:
- 优化只看到用户申报的离网时间与需求; 实际离网/需求是仿真隐藏真值.
- 滚动 MPC 每 replan_steps 重优化, 只执行第一个时步.
- 执行层重新施加功率/SOC 限幅, 不信任优化解.
- 基线共享同一车队实例与同一执行器, 保证可比.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .battery import LambdaCalibration, calibrate_lambda, posthoc_degradation
from .config import BatteryConfig, OptimizationConfig
from .fleet import FleetDay, Vehicle
from .optimizer import OptimizationError, Schedule, solve_horizon

STRATEGY_LABELS = {
    "uncontrolled": "B0 无序充电",
    "v1g": "B1 谷时 V1G",
    "deterministic": "B2 确定性 V2G",
    "no_degradation": "B3 无退化惩罚 V2G",
    "robust": "B4 鲁棒 V2G",
    "oracle": "B5 完美信息 Oracle",
}

OPTIMIZER_STRATEGIES = {"deterministic", "no_degradation", "robust", "oracle"}


@dataclass
class SimulationResult:
    """一次闭环仿真的完整结果."""

    strategy: str
    steps: pd.DataFrame
    vehicles: pd.DataFrame
    metrics: dict[str, Any]
    soc_kwh: np.ndarray
    p_ch_kw: np.ndarray
    p_dis_kw: np.ndarray
    vehicle_ids: list[str]
    day_ahead: Schedule | None = None
    lambda_calibration: LambdaCalibration | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return STRATEGY_LABELS.get(self.strategy, self.strategy)

    def soc_frame(self) -> pd.DataFrame:
        """宽表: 行为时段, 列为车辆 SOC."""
        data = {"时段": np.arange(self.soc_kwh.shape[1])}
        for i, vid in enumerate(self.vehicle_ids):
            data[vid] = self.soc_kwh[i]
        return pd.DataFrame(data)


def calibrate_for_fleet(
    fleet: FleetDay,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    buffer_steps: int = 0,
) -> tuple[LambdaCalibration, Schedule | None]:
    """用一轮参考调度标定 DoD 感知的退化成本.

    该轮只用于标定, 不作为最终策略结果. 若求解失败, 回退参考 lambda.
    """
    ref_thr = battery.lambda_thr_ref()
    ref_dis = battery.lambda_dis_ref()
    try:
        schedule = solve_horizon(
            fleet,
            0,
            fleet.steps,
            battery,
            opt_config,
            buffer_steps=buffer_steps,
            lambda_thr=ref_thr,
            objective="f1_deg",
        )
    except OptimizationError:
        return (
            LambdaCalibration(
                lambda_thr=ref_thr,
                lambda_dis=ref_dis,
                dod_median=None,
                reference_lambda_thr=ref_thr,
                reference_lambda_dis=ref_dis,
                ratio=1.0,
                n_cycles=0.0,
                note="标定调度失败, 回退参考退化成本",
            ),
            None,
        )
    if not schedule.vehicle_ids:
        return (
            LambdaCalibration(
                lambda_thr=ref_thr,
                lambda_dis=ref_dis,
                dod_median=None,
                reference_lambda_thr=ref_thr,
                reference_lambda_dis=ref_dis,
                ratio=1.0,
                n_cycles=0.0,
                note="标定时域内无车辆, 回退参考退化成本",
            ),
            schedule,
        )
    cap_map = {v.vehicle_id: v.capacity_kwh for v in fleet.vehicles}
    capacities = np.array([cap_map[vid] for vid in schedule.vehicle_ids], dtype=float)
    soc_fraction = schedule.soc_kwh / np.maximum(capacities, 1e-9)[:, None]
    calibration = calibrate_lambda(
        soc_fraction, battery, capacity_kwh=capacities
    )
    return calibration, schedule


def _limit_action(
    vehicle: Vehicle,
    soc_kwh: float,
    p_ch: float,
    p_dis: float,
    battery: BatteryConfig,
    dt_h: float,
) -> tuple[float, float]:
    """执行层限幅: 功率, SOC 上下界, 充放电互斥."""
    cap = vehicle.capacity_kwh
    max_ch = max(0.0, (cap * battery.soc_max - soc_kwh) / max(battery.eta_ch * dt_h, 1e-9))
    max_dis = max(
        0.0,
        (soc_kwh - cap * battery.soc_min) * battery.eta_dis / max(dt_h, 1e-9),
    )
    p_ch = min(max(float(p_ch), 0.0), vehicle.p_ch_max_kw, max_ch)
    p_dis = min(max(float(p_dis), 0.0), vehicle.p_dis_max_kw, max_dis)
    if not (vehicle.willing and vehicle.bidirectional):
        p_dis = 0.0
    if p_ch > 1e-9 and p_dis > 1e-9:
        p_dis = 0.0
    return p_ch, p_dis


def run_simulation(
    fleet: FleetDay,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    strategy: str = "robust",
    mpc_enabled: bool = True,
    buffer_steps: int = 0,
    lambda_calibration: LambdaCalibration | None = None,
    lambda_thr: float | None = None,
    replan_steps: int = 4,
    horizon_steps: int = 32,
    day_ahead: bool = True,
    oracle: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> SimulationResult:
    """运行一日闭环仿真."""
    if strategy not in STRATEGY_LABELS:
        raise ValueError(f"未知策略: {strategy}")
    steps = fleet.steps
    dt_h = fleet.dt_h
    n = len(fleet.vehicles)
    vehicle_ids = [v.vehicle_id for v in fleet.vehicles]
    index = {vid: i for i, vid in enumerate(vehicle_ids)}
    soc = np.array([v.e0_kwh for v in fleet.vehicles], dtype=float)
    soc_matrix = np.zeros((n, steps + 1), dtype=float)
    soc_matrix[:, 0] = soc
    p_ch_matrix = np.zeros((n, steps), dtype=float)
    p_dis_matrix = np.zeros((n, steps), dtype=float)
    connected = np.zeros(n, dtype=bool)
    departed = np.zeros(n, dtype=bool)
    final_soc = soc.copy()

    # 策略参数
    is_optimizer = strategy in OPTIMIZER_STRATEGIES
    oracle = bool(oracle or strategy == "oracle")
    if strategy == "deterministic":
        buffer_steps = 0
    if oracle:
        buffer_steps = 0
    if strategy == "no_degradation":
        lam = 0.0
    elif lambda_thr is not None:
        lam = float(lambda_thr)
    elif lambda_calibration is not None:
        lam = float(lambda_calibration.lambda_thr)
    else:
        lam = float(battery.lambda_thr())

    current_plan: Schedule | None = None
    day_ahead_schedule: Schedule | None = None
    solve_count = 0
    fallback_count = 0
    solve_time = 0.0
    gaps: list[float] = []
    var_max = 0
    bin_max = 0

    def _record_solver(schedule: Schedule) -> None:
        nonlocal solve_count, solve_time, var_max, bin_max
        solve_count += 1
        solve_time += float(schedule.solver.get("runtime_s", 0.0) or 0.0)
        gap = schedule.solver.get("mip_gap_actual", schedule.solver.get("mip_rel_gap_requested"))
        if gap is not None:
            gaps.append(float(gap))
        var_max = max(var_max, int(schedule.model_size.get("variables", 0)))
        bin_max = max(bin_max, int(schedule.model_size.get("binaries", 0)))

    # 日前计划: 可只用于展示; 若关闭 MPC, 它就是执行计划.
    if is_optimizer and (day_ahead or not mpc_enabled):
        try:
            day_ahead_schedule = solve_horizon(
                fleet,
                0,
                steps,
                battery,
                opt_config,
                buffer_steps=buffer_steps,
                oracle=oracle,
                lambda_thr=lam,
                objective="f1_deg",
            )
            _record_solver(day_ahead_schedule)
            current_plan = day_ahead_schedule
        except OptimizationError:
            fallback_count += 1
            day_ahead_schedule = None

    rows: list[dict[str, Any]] = []
    peak_so_far_kw = 0.0
    day_start_hour = int(fleet.metadata.get("day_start_hour", 0))
    for t in range(steps):
        event_trigger = False
        # 到达
        for i, v in enumerate(fleet.vehicles):
            if t == v.arrival_step:
                connected[i] = True
                soc[i] = v.e0_kwh
                event_trigger = True
        # 离网: 实际离网时刻起不再参与本时步
        for i, v in enumerate(fleet.vehicles):
            if t == v.departure_actual_step:
                connected[i] = False
                departed[i] = True
                final_soc[i] = float(soc[i])
                event_trigger = True
        soc_matrix[:, t] = soc

        # 滚动重优化: 固定周期或到达/离网事件触发. 事件触发避免新到车辆
        # 在两次重优化之间没有计划而被迫回退到最大功率充电.
        if is_optimizer and mpc_enabled and (
            t % max(1, replan_steps) == 0 or event_trigger
        ):
            soc_now = {
                vehicle_ids[i]: float(soc[i])
                for i in range(n)
                if connected[i]
            }
            try:
                current_plan = solve_horizon(
                    fleet,
                    t,
                    horizon_steps,
                    battery,
                    opt_config,
                    buffer_steps=buffer_steps,
                    oracle=oracle,
                    soc_now=soc_now,
                    lambda_thr=lam,
                    objective="f1_deg",
                    peak_floor_kw=peak_so_far_kw,
                )
                _record_solver(current_plan)
            except OptimizationError:
                fallback_count += 1

        # 第一遍: 计算期望动作, 暂不更新 SOC
        step_ch = np.zeros(n, dtype=float)
        step_dis = np.zeros(n, dtype=float)
        connected_count = 0
        for i, v in enumerate(fleet.vehicles):
            if not connected[i]:
                continue
            connected_count += 1
            p_ch = 0.0
            p_dis = 0.0
            target_e = v.e_req_actual_kwh if oracle else v.e_req_declared_kwh
            if strategy == "uncontrolled":
                needed = max(0.0, target_e - soc[i])
                p_ch = min(v.p_ch_max_kw, needed / max(battery.eta_ch * dt_h, 1e-9))
            elif strategy == "v1g":
                needed = max(0.0, target_e - soc[i])
                time_left = max(0.0, (v.departure_declared_step - t) * dt_h)
                urgent = needed > battery.eta_ch * v.p_ch_max_kw * time_left - 1e-9
                if bool(fleet.tariff.is_valley()[t]) or urgent:
                    p_ch = min(v.p_ch_max_kw, needed / max(battery.eta_ch * dt_h, 1e-9))
            else:
                action = None
                if current_plan is not None:
                    try:
                        j = current_plan.vehicle_ids.index(v.vehicle_id)
                        plan_step = t - current_plan.t0
                        if 0 <= plan_step < current_plan.horizon:
                            action = (
                                float(current_plan.p_ch[j, plan_step]),
                                float(current_plan.p_dis[j, plan_step]),
                            )
                    except ValueError:
                        action = None
                if action is None:
                    needed = max(0.0, target_e - soc[i])
                    p_ch = min(v.p_ch_max_kw, needed / max(battery.eta_ch * dt_h, 1e-9))
                    p_dis = 0.0
                    fallback_count += 1
                else:
                    p_ch, p_dis = action
                # 非 oracle 策略在声明离网之后只允许安全充电, 不再放电;
                # oracle 知道实际离网, 应执行到实际离网时刻.
                if not oracle and t >= v.departure_declared_step:
                    p_dis = 0.0
            step_ch[i] = p_ch
            step_dis[i] = p_dis

        # 优化策略直接执行计划. 站点越限已由 MILP 的软约束与惩罚项处理;
        # 执行层不再二次削减, 否则会把模型主动选择的越限方案改成用户缺口.
        # B0/B1 作为无管理基线同样不削减, 用于暴露越限风险.

        # 第二遍: 执行层限幅并更新 SOC
        for i, v in enumerate(fleet.vehicles):
            if not connected[i]:
                continue
            p_ch, p_dis = _limit_action(
                v, float(soc[i]), step_ch[i], step_dis[i], battery, dt_h
            )
            p_ch_matrix[i, t] = p_ch
            p_dis_matrix[i, t] = p_dis
            soc[i] = soc[i] + dt_h * (
                battery.eta_ch * p_ch - p_dis / battery.eta_dis
            )
            # 只做物理上限与零下限裁剪; 不向上抬到 soc_min, 避免注入能量
            soc[i] = float(
                min(max(soc[i], 0.0), v.capacity_kwh * battery.soc_max)
            )
        soc_matrix[:, t + 1] = soc

        ev_ch = float(p_ch_matrix[:, t].sum())
        ev_dis = float(p_dis_matrix[:, t].sum())
        net = float(fleet.baseload_kw[t] + ev_ch - ev_dis)
        p_imp = max(net, 0.0)
        p_exp = max(-net, 0.0)
        peak_so_far_kw = max(peak_so_far_kw, p_imp)
        charge_price = float(fleet.tariff.charge_96[t])
        feedin_price = float(fleet.tariff.feedin_96[t])
        total_minutes = int(round((day_start_hour + t * dt_h) * 60))
        clock_h = (total_minutes // 60) % 24
        clock_m = total_minutes % 60
        rows.append(
            {
                "时段": t,
                "时刻": f"{clock_h:02d}:{clock_m:02d}",
                "基础负荷 kW": float(fleet.baseload_kw[t]),
                "EV 充电 kW": ev_ch,
                "EV 放电 kW": ev_dis,
                "站点净负荷 kW": net,
                "净进口 kW": p_imp,
                "净出口 kW": p_exp,
                "充电价 元/kWh": charge_price,
                "放电价 元/kWh": feedin_price,
                "连接车辆数": connected_count,
                "谷时": bool(fleet.tariff.is_valley()[t]),
                "SOC 均值": float(np.mean(soc[connected])) if connected_count else np.nan,
            }
        )
        if progress is not None:
            progress(t + 1, steps)

    # 仍连接到日末的车辆
    for i, v in enumerate(fleet.vehicles):
        if not departed[i]:
            final_soc[i] = float(soc[i])

    steps_df = pd.DataFrame(rows)
    steps_df["电费 元"] = (
        steps_df["净进口 kW"] * steps_df["充电价 元/kWh"]
        - steps_df["净出口 kW"] * steps_df["放电价 元/kWh"]
    ) * dt_h

    vehicle_rows: list[dict[str, Any]] = []
    for i, v in enumerate(fleet.vehicles):
        battery_i = battery.model_copy(update={"capacity_kwh": float(v.capacity_kwh)})
        soc_fraction = soc_matrix[i] / max(v.capacity_kwh, 1e-9)
        deg = posthoc_degradation(soc_fraction, battery_i, days=1.0)
        throughput = float(
            np.sum(
                dt_h
                * (
                    battery.eta_ch * p_ch_matrix[i]
                    + p_dis_matrix[i] / battery.eta_dis
                )
            )
        )
        efc = throughput / (2.0 * v.capacity_kwh) if v.capacity_kwh > 0 else 0.0
        shortfall = max(0.0, v.e_req_actual_kwh - float(final_soc[i]))
        max_possible = v.e0_kwh + battery.eta_ch * v.p_ch_max_kw * max(
            0.0, (v.departure_actual_step - v.arrival_step) * dt_h
        )
        infeasible = max(0.0, v.e_req_actual_kwh - max_possible)
        infeasible_part = min(shortfall, infeasible)
        avoidable_part = max(0.0, shortfall - infeasible_part)
        vehicle_rows.append(
            {
                "车辆": v.vehicle_id,
                "到达时段": v.arrival_step,
                "声明离网": v.departure_declared_step,
                "实际离网": v.departure_actual_step,
                "到达 SOC": round(v.soc0, 4),
                "期望 SOC（声明）": round(v.soc_req_declared, 4),
                "期望 SOC（实际）": round(v.soc_req_actual, 4),
                "最终 SOC": round(float(final_soc[i]) / v.capacity_kwh, 4),
                "最终电量 kWh": round(float(final_soc[i]), 3),
                "缺口 kWh": round(shortfall, 4),
                "可避免缺口 kWh": round(avoidable_part, 4),
                "物理不可行缺口 kWh": round(infeasible_part, 4),
                "达标": bool(shortfall <= 1e-6),
                "物理不可行需求 kWh": round(infeasible, 4),
                "充电量 kWh": round(float(p_ch_matrix[i].sum() * dt_h), 3),
                "放电量 kWh": round(float(p_dis_matrix[i].sum() * dt_h), 3),
                "电池侧吞吐 kWh": round(throughput, 3),
                "EFC": round(efc, 4),
                "循环容量损失": round(float(deg["cyclic_capacity_loss"]), 6),
                "日历容量损失": round(float(deg["calendar_capacity_loss"]), 6),
                "退化成本 元": round(float(deg["degradation_cost_cny"]), 4),
                "DoD 中位数": round(float(deg["dod_median"]), 4) if deg["dod_median"] else None,
                "参与意愿": v.willing,
                "双向": v.bidirectional,
                "数据来源": v.source,
                "容量 kWh": round(v.capacity_kwh, 2),
            }
        )
    vehicles_df = pd.DataFrame(vehicle_rows)

    import_cost = float(
        np.sum(steps_df["净进口 kW"] * steps_df["充电价 元/kWh"] * dt_h)
    )
    export_revenue = float(
        np.sum(steps_df["净出口 kW"] * steps_df["放电价 元/kWh"] * dt_h)
    )
    net_energy_cost = import_cost - export_revenue
    deg_cost = float(vehicles_df["退化成本 元"].sum())
    p_imp_series = steps_df["净进口 kW"].to_numpy(dtype=float)
    peak_reference = float(fleet.uncontrolled_net_kw().max())
    peak_incentive_revenue = float(opt_config.peak_incentive_cny_per_kw_day) * (
        peak_reference - (float(p_imp_series.max()) if p_imp_series.size else 0.0)
    )
    # 站点净成本包含基础负荷; 车队侧增量成本用"站点净成本 - 基础负荷电费"
    # 归因给 EV, 便于回答车主/聚合商盈利问题.
    baseload_cost = float(
        np.sum(steps_df["基础负荷 kW"] * steps_df["充电价 元/kWh"] * dt_h)
    )
    ev_charge_cost = float(
        np.sum(steps_df["EV 充电 kW"] * steps_df["充电价 元/kWh"] * dt_h)
    )
    overload_kwh = float(
        np.sum(np.maximum(0.0, p_imp_series - fleet.site_limit_kw)) * dt_h
    )
    overload_penalty = float(opt_config.overload_penalty_cny_per_kwh) * overload_kwh
    # 未达标缺口货币化: 避免"靠不充满电省成本"的虚假收益. 与越限惩罚一样单列.
    shortfall_kwh = float(vehicles_df["缺口 kWh"].sum())
    infeasible_shortfall_kwh = float(vehicles_df["物理不可行缺口 kWh"].sum())
    avoidable_shortfall_kwh = float(vehicles_df["可避免缺口 kWh"].sum())
    # 用户需求是 MILP 硬约束; 缺口惩罚是评估层可靠性成本, 不作为决策变量.
    # 只惩罚策略可避免的缺口, 物理不可行部分单列, 避免把"用户请求本身不可达"
    # 算成策略责任.
    shortfall_cost = float(opt_config.shortfall_penalty) * avoidable_shortfall_kwh
    ev_net_cost = net_energy_cost - baseload_cost + deg_cost + shortfall_cost
    ev_net_cost_with_peak = ev_net_cost - peak_incentive_revenue + overload_penalty
    net_series = steps_df["站点净负荷 kW"].to_numpy(dtype=float)
    simultaneous_steps = int(
        np.sum(
            (steps_df["EV 充电 kW"].to_numpy() > 1e-6)
            & (steps_df["EV 放电 kW"].to_numpy() > 1e-6)
        )
    )
    metrics: dict[str, Any] = {
        "strategy": strategy,
        "strategy_label": STRATEGY_LABELS[strategy],
        "tariff": fleet.tariff.name,
        "n_vehicles": int(n),
        "n_evse": int(fleet.n_evse),
        "import_cost_cny": import_cost,
        "export_revenue_cny": export_revenue,
        "net_energy_cost_cny": net_energy_cost,
        "degradation_cost_cny": deg_cost,
        "net_cost_with_deg_cny": net_energy_cost + deg_cost + shortfall_cost,
        "peak_incentive_cny_per_kw_day": float(
            opt_config.peak_incentive_cny_per_kw_day
        ),
        "peak_reference_kw": peak_reference,
        "peak_incentive_revenue_cny": peak_incentive_revenue,
        "net_cost_with_deg_and_peak_cny": net_energy_cost + deg_cost + shortfall_cost - peak_incentive_revenue + overload_penalty,
        "overload_penalty_cny": overload_penalty,
        "shortfall_penalty_cny_per_kwh": float(opt_config.shortfall_penalty),
        "shortfall_penalty_cny": shortfall_cost,
        "shortfall_penalty_basis": "avoidable_only",
        "baseload_energy_cost_cny": baseload_cost,
        "ev_charge_cost_cny": ev_charge_cost,
        "ev_net_cost_cny": ev_net_cost,
        "ev_net_cost_with_peak_cny": ev_net_cost_with_peak,
        "charge_kwh_ac": float(steps_df["EV 充电 kW"].sum() * dt_h),
        "discharge_kwh_ac": float(steps_df["EV 放电 kW"].sum() * dt_h),
        "import_kwh": float(steps_df["净进口 kW"].sum() * dt_h),
        "export_kwh": float(steps_df["净出口 kW"].sum() * dt_h),
        "peak_import_kw": float(p_imp_series.max()) if p_imp_series.size else 0.0,
        "peak_net_kw": float(net_series.max()) if net_series.size else 0.0,
        "min_net_kw": float(net_series.min()) if net_series.size else 0.0,
        "peak_valley_diff_kw": float(net_series.max() - net_series.min()) if net_series.size else 0.0,
        "load_variance_kw2": float(np.var(net_series)) if net_series.size else 0.0,
        "load_factor": float(net_series.mean() / max(net_series.max(), 1e-9)) if net_series.size else 0.0,
        "overload_kwh": overload_kwh,
        "valley_charge_kwh": float(
            np.sum(steps_df.loc[steps_df["谷时"], "EV 充电 kW"]) * dt_h
        ),
        "simultaneous_charge_discharge_steps": simultaneous_steps,
        "soc_satisfaction_rate": float(vehicles_df["达标"].mean()) if n else 0.0,
        "shortfall_kwh": shortfall_kwh,
        "avoidable_shortfall_kwh": avoidable_shortfall_kwh,
        "infeasible_shortfall_kwh": infeasible_shortfall_kwh,
        "infeasible_request_rate": float((vehicles_df["物理不可行需求 kWh"] > 1e-6).mean()) if n else 0.0,
        "efc_total": float(vehicles_df["EFC"].sum()),
        "efc_mean": float(vehicles_df["EFC"].mean()) if n else 0.0,
        "cyclic_loss_mean": float(vehicles_df["循环容量损失"].mean()) if n else 0.0,
        "calendar_loss_mean": float(vehicles_df["日历容量损失"].mean()) if n else 0.0,
        "participation_rate": float(
            np.mean([v.willing and v.bidirectional for v in fleet.vehicles])
        ) if n else 0.0,
        "lambda_thr": float(lam),
        "lambda_dis": float(lam * 2.0),
        "solve_count": int(solve_count),
        "fallback_count": int(fallback_count),
        "solve_time_s": float(solve_time),
        "mip_gap_max": float(max(gaps)) if gaps else 0.0,
        "model_vars_max": int(var_max),
        "model_binaries_max": int(bin_max),
        "buffer_steps": int(buffer_steps),
        "mpc_enabled": bool(mpc_enabled),
    }
    if lambda_calibration is not None:
        metrics["dod_median_calibration"] = lambda_calibration.dod_median
        metrics["lambda_ratio"] = lambda_calibration.ratio
        metrics["lambda_note"] = lambda_calibration.note
    metadata = {
        "strategy": strategy,
        "buffer_steps": int(buffer_steps),
        "mpc_enabled": bool(mpc_enabled),
        "replan_steps": int(replan_steps),
        "horizon_steps": int(horizon_steps),
        "oracle": bool(oracle),
        "lambda_thr": float(lam),
        **fleet.provenance(),
    }
    return SimulationResult(
        strategy=strategy,
        steps=steps_df,
        vehicles=vehicles_df,
        metrics=metrics,
        soc_kwh=soc_matrix,
        p_ch_kw=p_ch_matrix,
        p_dis_kw=p_dis_matrix,
        vehicle_ids=vehicle_ids,
        day_ahead=day_ahead_schedule,
        lambda_calibration=lambda_calibration,
        metadata=metadata,
    )


def run_strategy_suite(
    fleet: FleetDay,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    strategies: tuple[str, ...] = (
        "uncontrolled",
        "v1g",
        "deterministic",
        "no_degradation",
        "robust",
        "oracle",
    ),
    buffer_steps: int = 0,
    lambda_calibration: LambdaCalibration | None = None,
    lambda_thr: float | None = None,
    mpc_enabled: bool = True,
    replan_steps: int = 4,
    horizon_steps: int = 32,
    day_ahead: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, SimulationResult]:
    """在同一车队实例上运行多个策略, 并计算相对基线增量."""
    results: dict[str, SimulationResult] = {}
    for strategy in strategies:
        callback = None
        if progress is not None:
            callback = lambda done, total, s=strategy: progress(s, done, total)
        results[strategy] = run_simulation(
            fleet,
            battery,
            opt_config,
            strategy=strategy,
            mpc_enabled=mpc_enabled,
            buffer_steps=buffer_steps,
            lambda_calibration=lambda_calibration,
            lambda_thr=lambda_thr,
            replan_steps=replan_steps,
            horizon_steps=horizon_steps,
            day_ahead=day_ahead,
            progress=callback,
        )

    base = results.get("uncontrolled")
    v1g = results.get("v1g")
    base_peak = (
        float(base.metrics["peak_import_kw"])
        if base is not None
        else float(fleet.uncontrolled_net_kw().max())
    )
    incentive = float(opt_config.peak_incentive_cny_per_kw_day)
    penalty_rate = float(opt_config.overload_penalty_cny_per_kwh)
    # 第一遍: 统一重算调峰结算, 越限惩罚与总成本
    for result in results.values():
        revenue = incentive * (base_peak - float(result.metrics["peak_import_kw"]))
        overload_cost = penalty_rate * float(result.metrics.get("overload_kwh", 0.0))
        result.metrics["peak_reference_kw"] = base_peak
        result.metrics["peak_incentive_revenue_cny"] = revenue
        result.metrics["overload_penalty_cny"] = overload_cost
        result.metrics["net_cost_with_deg_and_peak_cny"] = (
            result.metrics["net_cost_with_deg_cny"] - revenue + overload_cost
        )
        result.metrics["ev_net_cost_with_peak_cny"] = (
            result.metrics["ev_net_cost_cny"] - revenue + overload_cost
        )
        if base_peak > 1e-9:
            result.metrics["peak_reduction_vs_uncontrolled_pct"] = (
                (base_peak - result.metrics["peak_import_kw"]) / base_peak * 100.0
            )
    # 第二遍: 用最终的成本口径计算策略增量, 避免 B0 引用尚未更新的 V1G
    for result in results.values():
        if v1g is not None:
            result.metrics["net_benefit_vs_v1g_cny"] = (
                v1g.metrics["net_cost_with_deg_cny"]
                - result.metrics["net_cost_with_deg_cny"]
            )
            result.metrics["net_benefit_vs_v1g_total_cny"] = (
                v1g.metrics["net_cost_with_deg_and_peak_cny"]
                - result.metrics["net_cost_with_deg_and_peak_cny"]
            )
            result.metrics["discharge_increment_vs_v1g_kwh"] = (
                result.metrics["discharge_kwh_ac"]
                - v1g.metrics["discharge_kwh_ac"]
            )
        if base is not None:
            result.metrics["net_benefit_vs_uncontrolled_cny"] = (
                base.metrics["net_cost_with_deg_cny"]
                - result.metrics["net_cost_with_deg_cny"]
            )
            result.metrics["net_benefit_vs_uncontrolled_total_cny"] = (
                base.metrics["net_cost_with_deg_and_peak_cny"]
                - result.metrics["net_cost_with_deg_and_peak_cny"]
            )
    return results


def suite_summary(results: dict[str, SimulationResult]) -> pd.DataFrame:
    """把多策略指标整理为一张表."""
    rows = []
    keep = [
        "strategy_label",
        "tariff",
        "n_vehicles",
        "net_energy_cost_cny",
        "degradation_cost_cny",
        "net_cost_with_deg_cny",
        "net_cost_with_deg_and_peak_cny",
        "ev_charge_cost_cny",
        "ev_net_cost_cny",
        "ev_net_cost_with_peak_cny",
        "peak_incentive_revenue_cny",
        "net_benefit_vs_v1g_cny",
        "net_benefit_vs_v1g_total_cny",
        "net_benefit_vs_uncontrolled_cny",
        "peak_import_kw",
        "peak_reduction_vs_uncontrolled_pct",
        "overload_kwh",
        "discharge_kwh_ac",
        "soc_satisfaction_rate",
        "shortfall_kwh",
        "avoidable_shortfall_kwh",
        "infeasible_shortfall_kwh",
        "shortfall_penalty_cny",
        "efc_total",
        "solve_time_s",
        "mip_gap_max",
    ]
    for result in results.values():
        row = {"strategy": result.strategy}
        for key in keep:
            row[key] = result.metrics.get(key)
        rows.append(row)
    return pd.DataFrame(rows)
