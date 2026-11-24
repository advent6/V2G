"""V2G 车队 MILP 优化.

关键建模决策:
- 决策变量 p_ch/p_dis 为电网侧 AC kW; SOC 动态与退化吞吐按电池侧换算.
- 站点按计量点净进口/净出口结算, 不允许每车分别净额结算.
- 每车每时段保留充放电互斥二元变量 u; 可选全站充放互斥 z, 防止补贴价差套利.
- 终端 SOC 使用可达集包络: 允许离网前先放电再回充, 同时保证拔枪时能补回目标.
- 退化成本为线性吞吐项, 系数由 DoD 感知标定; 评估层另做雨流校核.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyomo.environ as pyo

from .battery import LambdaCalibration
from .config import BatteryConfig, OptimizationConfig, TimeConfig
from .fleet import FleetDay, HorizonVehicle


class OptimizationError(RuntimeError):
    """MILP 无可行解或求解器失败."""


@dataclass
class Schedule:
    """一次时域优化的结果."""

    t0: int
    horizon: int
    vehicle_ids: list[str]
    p_ch: np.ndarray
    p_dis: np.ndarray
    soc_kwh: np.ndarray
    p_imp: np.ndarray
    p_exp: np.ndarray
    f1: float
    f2: float
    objective_value: float
    shortfall_kwh: np.ndarray
    e_req_eff_kwh: np.ndarray
    site_overload_kw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    solver: dict[str, Any] = field(default_factory=dict)
    model_size: dict[str, int] = field(default_factory=dict)

    def actions_at(self, step: int = 0) -> dict[str, tuple[float, float]]:
        """取时域内某一时步的充放电动作."""
        if step < 0 or step >= self.horizon:
            raise IndexError("step 超出时域")
        return {
            vid: (float(self.p_ch[i, step]), float(self.p_dis[i, step]))
            for i, vid in enumerate(self.vehicle_ids)
        }

    def soc_at(self, step: int = 0) -> dict[str, float]:
        if step < 0 or step > self.horizon:
            raise IndexError("step 超出 SOC 时域")
        return {
            vid: float(self.soc_kwh[i, step])
            for i, vid in enumerate(self.vehicle_ids)
        }

    def totals(self, dt_h: float) -> dict[str, float]:
        return {
            "charge_kwh_ac": float(self.p_ch.sum() * dt_h),
            "discharge_kwh_ac": float(self.p_dis.sum() * dt_h),
            "import_kwh": float(self.p_imp.sum() * dt_h),
            "export_kwh": float(self.p_exp.sum() * dt_h),
            "f1": self.f1,
            "f2": self.f2,
        }

    @classmethod
    def empty(cls, t0: int, horizon: int, dt_h: float = 0.25) -> "Schedule":
        z = np.zeros((0, horizon))
        return cls(
            t0=t0,
            horizon=horizon,
            vehicle_ids=[],
            p_ch=z,
            p_dis=z,
            soc_kwh=np.zeros((0, horizon + 1)),
            p_imp=np.zeros(horizon),
            p_exp=np.zeros(horizon),
            f1=0.0,
            f2=0.0,
            objective_value=0.0,
            shortfall_kwh=np.zeros(0),
            e_req_eff_kwh=np.zeros(0),
            site_overload_kw=np.zeros(horizon),
            solver={"status": "empty"},
            model_size={},
        )


def _solver_options(config: OptimizationConfig) -> dict[str, Any]:
    return {
        "time_limit": float(config.time_limit_s),
        "mip_rel_gap": float(config.mip_gap),
        "threads": int(config.solver_threads),
        "load_solutions": True,
    }


def available_solver() -> bool:
    try:
        return pyo.SolverFactory("highs").available(exception_flag=False)
    except Exception:
        return False


def build_model(
    vehicles: list[HorizonVehicle],
    baseload_kw: np.ndarray,
    charge_price: np.ndarray,
    feedin_price: np.ndarray,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    lambda_thr: float,
    objective: str = "f1_deg",
    weight: float = 0.5,
    epsilon: float | None = None,
    f1_ref: tuple[float, float] | None = None,
    f2_ref: tuple[float, float] | None = None,
    dt_h: float = 0.25,
    demand_charge_cny_per_kw_month: float = 0.0,
    terminal_value_per_kwh: float = 0.0,
    peak_reference_kw: float = 0.0,
    peak_incentive_cny_per_kw_day: float = 0.0,
    peak_floor_kw: float = 0.0,
) -> tuple[pyo.ConcreteModel, dict[str, Any]]:
    """构建 MILP 模型.

    objective:
    - f1: 最小化运行净成本
    - f2: 最小化退化成本(仍满足终端 SOC)
    - f1_deg: 最小化 f1 + f2 (单目标调度, 用于闭环仿真)
    - weighted: 归一化加权和, 需给 f1_ref=(ideal,nadir), f2_ref=(ideal,nadir)
    - epsilon: 最小化 f1, 附加 f2<=epsilon
    """
    n = len(vehicles)
    H = int(len(baseload_kw))
    if H <= 0:
        raise ValueError("时域长度必须为正")
    if len(charge_price) != H or len(feedin_price) != H:
        raise ValueError("电价长度与时域不一致")
    if objective not in {"f1", "f2", "f1_deg", "weighted", "epsilon"}:
        raise ValueError(f"未知目标类型: {objective}")

    baseload = np.asarray(baseload_kw, dtype=float)
    charge = np.asarray(charge_price, dtype=float)
    feedin = np.asarray(feedin_price, dtype=float)

    model = pyo.ConcreteModel(name="v2g_fleet")
    model.V = pyo.RangeSet(0, max(n - 1, 0))
    model.T = pyo.RangeSet(0, H - 1)
    model.TE = pyo.RangeSet(0, H)

    model.p_ch = pyo.Var(model.V, model.T, within=pyo.NonNegativeReals)
    model.p_dis = pyo.Var(model.V, model.T, within=pyo.NonNegativeReals)
    model.u = pyo.Var(model.V, model.T, within=pyo.Binary)
    model.e = pyo.Var(model.V, model.TE, within=pyo.NonNegativeReals)
    model.p_imp = pyo.Var(model.T, within=pyo.NonNegativeReals)
    model.p_exp = pyo.Var(model.T, within=pyo.NonNegativeReals)
    model.site_overload = pyo.Var(model.T, within=pyo.NonNegativeReals)
    model.y = pyo.Var(model.T, within=pyo.Binary)
    model.z = pyo.Var(model.T, within=pyo.Binary)
    model.z_peak = pyo.Var(within=pyo.NonNegativeReals)
    model.peak_floor = pyo.Constraint(expr=model.z_peak >= float(peak_floor_kw))

    model.soc_balance = pyo.ConstraintList()
    model.soc_bounds = pyo.ConstraintList()
    model.power_limits = pyo.ConstraintList()
    model.envelope = pyo.ConstraintList()
    model.site_balance = pyo.ConstraintList()
    model.site_limits = pyo.ConstraintList()
    model.site_mode = pyo.ConstraintList()
    model.demand = pyo.ConstraintList()

    e_req_eff = np.zeros(n, dtype=float)
    shortfall = np.zeros(n, dtype=float)
    p_ch_cap = np.zeros(n, dtype=float)
    p_dis_cap = np.zeros(n, dtype=float)

    for i, v in enumerate(vehicles):
        cap = float(v.capacity_kwh)
        a = int(v.a)
        d = int(v.d)
        e0 = float(v.e0_kwh)
        d_eff = min(d, H)
        p_ch_cap[i] = float(v.p_ch_max_kw)
        p_dis_cap[i] = float(v.usable_p_dis)

        if a >= H or d_eff <= 0:
            for t in model.T:
                model.p_ch[i, t].fix(0.0)
                model.p_dis[i, t].fix(0.0)
                model.u[i, t].fix(0)
            for t in model.TE:
                model.e[i, t].fix(min(max(e0, battery.soc_min * cap), battery.soc_max * cap))
            e_req_eff[i] = 0.0
            continue

        model.e[i, 0].fix(e0)

        # 可达能量: 从当前电量出发, 在真正离网前以最大功率充电可达到的能量.
        # 注意使用 d 而不是 min(d,H): 若离网时间超出当前滚动时域, 车辆仍可在
        # 时域之后继续充电, 不能因为时域截断而误判为需求不可行.
        reachable = e0 + battery.eta_ch * float(v.p_ch_max_kw) * max(0, d - a) * dt_h
        e_req_eff[i] = float(min(v.e_req_kwh, cap * battery.soc_max, reachable))
        e_req_eff[i] = max(e_req_eff[i], 0.0)
        shortfall[i] = max(0.0, float(v.e_req_kwh) - e_req_eff[i])

        for t in range(H):
            connected = a <= t < d
            if not connected:
                model.p_ch[i, t].fix(0.0)
                model.p_dis[i, t].fix(0.0)
                model.u[i, t].fix(0)
            else:
                if v.usable_p_dis <= 1e-9:
                    model.u[i, t].fix(1)
                model.power_limits.add(model.p_ch[i, t] <= v.p_ch_max_kw * model.u[i, t])
                model.power_limits.add(
                    model.p_dis[i, t] <= v.usable_p_dis * (1 - model.u[i, t])
                )
            model.soc_balance.add(
                model.e[i, t + 1]
                == model.e[i, t]
                + dt_h
                * (
                    battery.eta_ch * model.p_ch[i, t]
                    - model.p_dis[i, t] / battery.eta_dis
                )
            )

        # SOC 下限使用"恢复轨迹": 若到达电量低于 soc_min, 允许从 e0 逐步
        # 充到下限, 而不是把 e0 静默抬到 soc_min 凭空注入能量.
        def _soc_floor(t: int) -> float:
            t_eff = min(t, min(d, H))
            recovery = e0 + battery.eta_ch * float(v.p_ch_max_kw) * max(0, t_eff - a) * dt_h
            return max(0.0, min(battery.soc_min * cap, recovery))

        for t in model.TE:
            model.soc_bounds.add(model.e[i, t] >= _soc_floor(t))
            model.soc_bounds.add(model.e[i, t] <= battery.soc_max * cap)

        # 终端与包络: 对任意 t <= min(d,H), 从 t 到离网以最大功率充电需能补回目标.
        for t in range(0, min(d, H) + 1):
            lower = max(
                _soc_floor(t),
                e_req_eff[i] - battery.eta_ch * float(v.p_ch_max_kw) * (d - t) * dt_h,
            )
            model.envelope.add(model.e[i, t] >= lower)

    # 站点净功率与计量点进出口. 容量参数先给宽松上界, 求解前由
    # _set_site_limits 写入真实值.
    model.site_limit_kw = pyo.Param(initialize=1e6, mutable=True)
    model.export_limit_kw = pyo.Param(initialize=1e6, mutable=True)
    for t in range(H):
        ev_net = sum(model.p_ch[i, t] - model.p_dis[i, t] for i in range(n))
        model.site_balance.add(
            model.p_imp[t] - model.p_exp[t] == float(baseload[t]) + ev_net
        )
        # 进口侧为软约束: 允许越限但按高惩罚计入目标, 避免模型因站点容量
        # 过紧而整体不可行. 出口侧保持硬约束, 防止无合同反送.
        model.site_limits.add(model.p_imp[t] <= 1e6 * model.y[t])
        model.site_limits.add(
            model.site_overload[t] >= model.p_imp[t] - model.site_limit_kw
        )
        model.site_limits.add(model.p_imp[t] <= model.site_limit_kw + model.site_overload[t])
        model.site_limits.add(model.p_exp[t] <= model.export_limit_kw * (1 - model.y[t]))
        model.site_limits.add(model.p_exp[t] <= model.export_limit_kw)
        model.demand.add(model.z_peak >= model.p_imp[t])

    if opt_config.prevent_site_simultaneous:
        m_ch = max(float(p_ch_cap.sum()), 1.0)
        m_dis = max(float(p_dis_cap.sum()), 1.0)
        for t in range(H):
            model.site_mode.add(
                sum(model.p_ch[i, t] for i in range(n)) <= m_ch * (1 - model.z[t])
            )
            model.site_mode.add(
                sum(model.p_dis[i, t] for i in range(n)) <= m_dis * model.z[t]
            )

    # 目标函数
    f1_operations = sum(
        dt_h
        * (
            float(charge[t]) * model.p_imp[t]
            - float(feedin[t]) * model.p_exp[t]
        )
        for t in range(H)
    )
    # 滚动时域末端储能价值. 若无此项, MPC 会在时域末端把电池放到最低 SOC,
    # 把未来回充成本留给下一个时域, 造成短视的过度放电.
    terminal_credit = 0.0
    if terminal_value_per_kwh > 0:
        terminal_credit = sum(
            float(terminal_value_per_kwh)
            * (model.e[i, H] - battery.soc_min * vehicles[i].capacity_kwh)
            for i, v in enumerate(vehicles)
            if v.d > H
        )
    overload_penalty = float(opt_config.overload_penalty_cny_per_kwh) * sum(
        model.site_overload[t] for t in range(H)
    ) * dt_h
    # 调峰容量结算: 相对无控基线的日峰值削减, 按元/kW/日计价.
    # 常数项 peak_reference 不影响 argmin, 因此目标中只保留 +incentive*z_peak.
    peak_term = float(peak_incentive_cny_per_kw_day) * (model.z_peak - float(peak_floor_kw))
    f1 = f1_operations - terminal_credit + overload_penalty + peak_term
    if demand_charge_cny_per_kw_month > 0:
        f1 = f1 + (float(demand_charge_cny_per_kw_month) / 30.0) * model.z_peak
    model.f1_operations_expr = f1_operations
    model.terminal_credit_expr = terminal_credit
    model.overload_penalty_expr = overload_penalty
    model.peak_term_expr = peak_term
    f2 = lambda_thr * sum(
        dt_h
        * (
            battery.eta_ch * sum(model.p_ch[i, t] for i in range(n))
            + (1.0 / battery.eta_dis) * sum(model.p_dis[i, t] for i in range(n))
        )
        for t in range(H)
    )
    model.f1_expr = f1
    model.f2_expr = f2

    if objective == "f1":
        expr = f1
    elif objective == "f2":
        # f2-only 也要避免无谓越限, 否则 payoff 的退化极值点可能不可执行
        expr = f2 + overload_penalty
    elif objective == "f1_deg":
        expr = f1 + f2
    elif objective == "weighted":
        if f1_ref is None or f2_ref is None:
            raise ValueError("weighted 目标需要 f1_ref 与 f2_ref")
        f1_ideal, f1_nadir = f1_ref
        f2_ideal, f2_nadir = f2_ref
        den1 = max(abs(f1_nadir - f1_ideal), 1e-9)
        den2 = max(abs(f2_nadir - f2_ideal), 1e-9)
        f1n = (f1 - f1_ideal) / den1
        f2n = (f2 - f2_ideal) / den2
        expr = weight * f1n + (1.0 - weight) * f2n
    else:  # epsilon
        if epsilon is None:
            raise ValueError("epsilon 目标需要 epsilon 值")
        model.epsilon_con = pyo.Constraint(expr=f2 <= float(epsilon))
        expr = f1

    model.obj = pyo.Objective(expr=expr, sense=pyo.minimize)
    meta = {
        "n_vehicles": n,
        "horizon": H,
        "e_req_eff_kwh": e_req_eff,
        "shortfall_kwh": shortfall,
        "lambda_thr": float(lambda_thr),
        "peak_reference_kw": float(peak_reference_kw),
        "objective": objective,
    }
    return model, meta


def _set_site_limits(model: pyo.ConcreteModel, site_limit_kw: float, export_limit_kw: float) -> None:
    model.site_limit_kw.set_value(float(site_limit_kw))
    model.export_limit_kw.set_value(float(export_limit_kw))


def _extract_schedule(
    model: pyo.ConcreteModel,
    meta: dict[str, Any],
    vehicles: list[HorizonVehicle],
    t0: int,
    H: int,
    solver_info: dict[str, Any],
) -> Schedule:
    n = len(vehicles)
    p_ch = np.zeros((n, H))
    p_dis = np.zeros((n, H))
    soc = np.zeros((n, H + 1))
    for i in range(n):
        for t in range(H):
            p_ch[i, t] = max(0.0, float(pyo.value(model.p_ch[i, t]) or 0.0))
            p_dis[i, t] = max(0.0, float(pyo.value(model.p_dis[i, t]) or 0.0))
        for t in range(H + 1):
            soc[i, t] = max(0.0, float(pyo.value(model.e[i, t]) or 0.0))
    p_imp = np.array([max(0.0, float(pyo.value(model.p_imp[t]) or 0.0)) for t in range(H)])
    p_exp = np.array([max(0.0, float(pyo.value(model.p_exp[t]) or 0.0)) for t in range(H)])
    site_overload = np.array(
        [max(0.0, float(pyo.value(model.site_overload[t]) or 0.0)) for t in range(H)]
    )
    f1 = float(pyo.value(model.f1_expr) or 0.0)
    f2 = float(pyo.value(model.f2_expr) or 0.0)
    obj = float(pyo.value(model.obj) or 0.0)
    model_size = {
        "variables": int(model.nvariables()),
        "constraints": int(model.nconstraints()),
        "binaries": int(sum(1 for v in model.component_data_objects(pyo.Var, active=True) if v.is_binary())),
    }
    return Schedule(
        t0=t0,
        horizon=H,
        vehicle_ids=[v.vehicle_id for v in vehicles],
        p_ch=p_ch,
        p_dis=p_dis,
        soc_kwh=soc,
        p_imp=p_imp,
        p_exp=p_exp,
        f1=f1,
        f2=f2,
        objective_value=obj,
        shortfall_kwh=np.asarray(meta["shortfall_kwh"], dtype=float),
        e_req_eff_kwh=np.asarray(meta["e_req_eff_kwh"], dtype=float),
        site_overload_kw=site_overload,
        solver=solver_info,
        model_size=model_size,
    )


def solve_horizon(
    fleet: FleetDay,
    t0: int,
    horizon: int,
    battery: BatteryConfig,
    opt_config: OptimizationConfig,
    *,
    buffer_steps: int = 0,
    oracle: bool = False,
    soc_now: dict[str, float] | None = None,
    lambda_thr: float | None = None,
    objective: str = "f1_deg",
    weight: float = 0.5,
    epsilon: float | None = None,
    f1_ref: tuple[float, float] | None = None,
    f2_ref: tuple[float, float] | None = None,
    time_config: TimeConfig | None = None,
    demand_charge_cny_per_kw_month: float = 0.0,
    peak_floor_kw: float = 0.0,
) -> Schedule:
    """求解一个滚动时域."""
    H = min(int(horizon), fleet.steps - int(t0))
    if H <= 0:
        raise OptimizationError("时域为空")
    if not available_solver():
        raise OptimizationError("HiGHS 求解器不可用, 请安装 highspy")
    vehicles = fleet.horizon_vehicles(
        t0,
        H,
        battery,
        buffer_steps=0 if oracle else buffer_steps,
        oracle=oracle,
        soc_now=soc_now,
        connected_ids=set(soc_now) if soc_now is not None else None,
    )
    if not vehicles:
        return Schedule.empty(t0, H, dt_h=fleet.dt_h)
    dt_h = float(time_config.dt_h if time_config is not None else fleet.dt_h)
    charge = fleet.tariff.charge_96[t0 : t0 + H]
    feedin = fleet.tariff.feedin_96[t0 : t0 + H]
    lam = float(lambda_thr if lambda_thr is not None else battery.lambda_thr())
    # 末端储能价值: 用剩余时段平均充电价折算, 避免 MPC 末端过度放电.
    remaining = fleet.tariff.charge_96[t0 + H : min(fleet.steps, t0 + H + 48)]
    if remaining.size == 0:
        remaining = charge
    terminal_value = float(np.mean(remaining)) / battery.eta_ch + lam
    peak_reference = float(fleet.uncontrolled_net_kw().max())
    model, meta = build_model(
        vehicles,
        fleet.baseload_kw[t0 : t0 + H],
        charge,
        feedin,
        battery,
        opt_config,
        lambda_thr=lam,
        objective=objective,
        weight=weight,
        epsilon=epsilon,
        f1_ref=f1_ref,
        f2_ref=f2_ref,
        dt_h=dt_h,
        demand_charge_cny_per_kw_month=demand_charge_cny_per_kw_month,
        terminal_value_per_kwh=terminal_value,
        peak_reference_kw=peak_reference,
        peak_incentive_cny_per_kw_day=float(
            opt_config.peak_incentive_cny_per_kw_day
        ),
        peak_floor_kw=float(peak_floor_kw),
    )
    _set_site_limits(model, fleet.site_limit_kw, fleet.export_limit_kw)

    solver = pyo.SolverFactory("highs")
    solver.options.update(_solver_options(opt_config))
    started = time.perf_counter()
    try:
        results = solver.solve(model, tee=False)
    except Exception as exc:  # pragma: no cover - 依赖外部求解器
        raise OptimizationError(f"HiGHS 求解失败: {exc}") from exc
    elapsed = time.perf_counter() - started

    termination = str(results.solver.termination_condition)
    status = str(results.solver.status)
    accepted = {
        "optimal",
        "convergenceCriteriaSatisfied",
        "feasible",
        "maxTimeLimit",
        "maxIterations",
    }
    if termination not in accepted:
        raise OptimizationError(f"求解未成功: status={status}, termination={termination}")

    try:
        obj_value = float(pyo.value(model.obj))
    except Exception as exc:
        raise OptimizationError(f"求解结果没有可用解: {exc}") from exc

    solver_info: dict[str, Any] = {
        "status": status,
        "termination": termination,
        "objective": obj_value,
        "time_limit_s": float(opt_config.time_limit_s),
        "mip_rel_gap_requested": float(opt_config.mip_gap),
        "solver": "HiGHS",
        "runtime_s": float(elapsed),
    }
    for attr in ("lower_bound", "upper_bound"):
        val = getattr(results.problem, attr, None)
        if val is not None:
            solver_info[attr] = float(val)
    if "lower_bound" in solver_info and "upper_bound" in solver_info:
        ub = solver_info["upper_bound"]
        lb = solver_info["lower_bound"]
        solver_info["mip_gap_actual"] = abs(ub - lb) / max(abs(ub), 1e-9)
    return _extract_schedule(model, meta, vehicles, t0, H, solver_info)


def schedule_to_frame(schedule: Schedule, fleet: FleetDay) -> Any:
    """把调度结果整理为逐时 DataFrame."""
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for k in range(schedule.horizon):
        t = schedule.t0 + k
        rows.append(
            {
                "时段": t,
                "时刻": f"{(t * fleet.dt_h) % 24:02.0f}:{int((t * fleet.dt_h % 1) * 60):02d}",
                "基础负荷 kW": float(fleet.baseload_kw[t]),
                "充电功率 kW": float(schedule.p_ch[:, k].sum()),
                "放电功率 kW": float(schedule.p_dis[:, k].sum()),
                "净进口 kW": float(schedule.p_imp[k]),
                "净出口 kW": float(schedule.p_exp[k]),
                "充电价 元/kWh": float(fleet.tariff.charge_96[t]),
                "放电价 元/kWh": float(fleet.tariff.feedin_96[t]),
                "连接车辆数": int(
                    sum(1 for i, vid in enumerate(schedule.vehicle_ids) if schedule.p_ch[i, k] + schedule.p_dis[i, k] > 1e-9)
                ),
            }
        )
    return pd.DataFrame(rows)
