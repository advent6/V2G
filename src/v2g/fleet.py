"""车队实例与合成数据.

车队实例是优化与仿真的共同输入. 关键不变量:
- 任意时刻连接车辆数不超过 EVSE 数.
- 到达 SOC 独立采样, 不用需求反推, 避免 s0 与需求完全负相关.
- 声明离网时间与期望 SOC 是车机智能体可见信息; 实际值是评估隐藏真值.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import BatteryConfig, TimeConfig
from .tariff import Tariff, load_tariff


@dataclass
class Vehicle:
    """单车单日会话与用户申报信息."""

    vehicle_id: str
    arrival_step: int
    departure_declared_step: int
    departure_actual_step: int
    e0_kwh: float
    e_req_declared_kwh: float
    e_req_actual_kwh: float
    capacity_kwh: float
    p_ch_max_kw: float = 7.0
    p_dis_max_kw: float = 7.0
    willing: bool = True
    bidirectional: bool = True
    source: str = "synthetic"
    license: str = "CC BY 4.0"
    note: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def soc0(self) -> float:
        return self.e0_kwh / self.capacity_kwh if self.capacity_kwh > 0 else 0.0

    @property
    def soc_req_declared(self) -> float:
        return self.e_req_declared_kwh / self.capacity_kwh

    @property
    def soc_req_actual(self) -> float:
        return self.e_req_actual_kwh / self.capacity_kwh

    @property
    def stay_hours_declared(self) -> float:
        return max(0.0, (self.departure_declared_step - self.arrival_step) * 0.25)

    @property
    def stay_hours_actual(self) -> float:
        return max(0.0, (self.departure_actual_step - self.arrival_step) * 0.25)

    def as_dict(self) -> dict[str, Any]:
        return {
            "车辆": self.vehicle_id,
            "到达时段": self.arrival_step,
            "声明离网": self.departure_declared_step,
            "实际离网": self.departure_actual_step,
            "到达 SOC": round(self.soc0, 4),
            "期望 SOC(声明)": round(self.soc_req_declared, 4),
            "期望 SOC(实际)": round(self.soc_req_actual, 4),
            "容量 kWh": round(self.capacity_kwh, 1),
            "充电功率 kW": round(self.p_ch_max_kw, 2),
            "放电功率 kW": round(self.p_dis_max_kw, 2),
            "参与意愿": self.willing,
            "双向": self.bidirectional,
            "数据来源": self.source,
        }


@dataclass
class HorizonVehicle:
    """滚动时域内的车辆视图, 相对时段索引."""

    vehicle_id: str
    a: int
    d: int
    e0_kwh: float
    e_req_kwh: float
    capacity_kwh: float
    p_ch_max_kw: float
    p_dis_max_kw: float
    soc_min: float
    soc_max: float
    willing: bool = True
    bidirectional: bool = True
    discharge_allowed: bool = True

    @property
    def usable_p_dis(self) -> float:
        if not self.discharge_allowed:
            return 0.0
        return self.p_dis_max_kw if (self.willing and self.bidirectional) else 0.0


@dataclass
class FleetDay:
    """一日车队实例."""

    vehicles: list[Vehicle]
    tariff: Tariff
    baseload_kw: np.ndarray
    n_evse: int
    site_limit_kw: float
    export_limit_kw: float
    steps: int = 96
    dt_h: float = 0.25
    eta_ch: float = 0.92
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.baseload_kw = np.asarray(self.baseload_kw, dtype=float)
        if self.baseload_kw.shape != (self.steps,):
            raise ValueError(f"基础负荷长度应为 {self.steps}")
        if len(self.tariff.charge_96) != self.steps:
            raise ValueError("电价分辨率与 steps 不一致")
        if not (0 < self.eta_ch <= 1):
            raise ValueError("eta_ch 必须在 (0,1]")

    def connected_matrix(self, *, actual: bool = True) -> np.ndarray:
        """(车辆数, 时段数) 的连接掩码."""
        matrix = np.zeros((len(self.vehicles), self.steps), dtype=bool)
        for i, v in enumerate(self.vehicles):
            departure = v.departure_actual_step if actual else v.departure_declared_step
            matrix[i, max(0, v.arrival_step) : min(self.steps, departure)] = True
        return matrix

    def uncontrolled_net_kw(self) -> np.ndarray:
        """无序充电场景下站点净负荷, 假设到达即满功率充到需求."""
        ev = np.zeros(self.steps, dtype=float)
        for v in self.vehicles:
            need = max(0.0, v.e_req_actual_kwh - v.e0_kwh)
            step = v.arrival_step
            while need > 1e-9 and step < min(self.steps, v.departure_actual_step):
                # need 为电池侧电量; 每步 AC 功率上限换算为电池侧增量
                ac_energy = min(need / self.eta_ch, v.p_ch_max_kw * self.dt_h)
                ev[step] += ac_energy / self.dt_h
                need -= ac_energy * self.eta_ch
                step += 1
        return self.baseload_kw + ev

    def validate(self) -> list[str]:
        """返回问题列表; 空列表表示通过."""
        errors: list[str] = []
        if len(self.baseload_kw) != self.steps:
            errors.append("基础负荷长度不匹配")
        if self.n_evse <= 0:
            errors.append("EVSE 数必须为正")
        if self.site_limit_kw <= 0 or self.export_limit_kw < 0:
            errors.append("站点功率上限必须为正")
        if np.any(self.baseload_kw < 0):
            errors.append("基础负荷不能为负")
        if float(self.baseload_kw.max()) > self.site_limit_kw + 1e-9:
            errors.append("基础负荷峰值超过站点变压器容量")
        for v in self.vehicles:
            if not (0 <= v.arrival_step < self.steps):
                errors.append(f"{v.vehicle_id}: 到达时段越界")
            if not (v.arrival_step < v.departure_declared_step <= self.steps):
                errors.append(f"{v.vehicle_id}: 声明离网时段越界")
            if not (v.arrival_step < v.departure_actual_step <= self.steps):
                errors.append(f"{v.vehicle_id}: 实际离网时段越界")
            if not (0 < v.capacity_kwh <= 200):
                errors.append(f"{v.vehicle_id}: 容量异常")
            if not (0 <= v.e0_kwh <= v.capacity_kwh + 1e-9):
                errors.append(f"{v.vehicle_id}: 到达电量越界")
            if not (0 <= v.e_req_declared_kwh <= v.capacity_kwh + 1e-9):
                errors.append(f"{v.vehicle_id}: 声明需求越界")
            if not (0 <= v.e_req_actual_kwh <= v.capacity_kwh + 1e-9):
                errors.append(f"{v.vehicle_id}: 实际需求越界")
        occupancy = self.connected_matrix(actual=True).sum(axis=0)
        if occupancy.size and int(occupancy.max()) > self.n_evse:
            errors.append(
                f"并发车辆数 {int(occupancy.max())} 超过 EVSE 数 {self.n_evse}"
            )
        return errors

    def assert_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("车队实例校验失败: " + "; ".join(errors))

    def horizon_vehicles(
        self,
        t0: int,
        horizon: int,
        battery: BatteryConfig,
        *,
        buffer_steps: int = 0,
        oracle: bool = False,
        soc_now: dict[str, float] | None = None,
        connected_ids: set[str] | None = None,
        include_future_arrivals: bool = True,
    ) -> list[HorizonVehicle]:
        """构造相对当前时刻的车辆视图.

        buffer_steps 为鲁棒离网裕度, 通常为负值(提前离网).
        oracle=True 时使用实际离网与实际需求, 仅作上界基线.
        connected_ids 为当前实际在网车辆; 传入后, 已实际离网但声明未到
        的车辆不会被当成"幻影车"纳入优化.
        """
        result: list[HorizonVehicle] = []
        end = min(t0 + horizon, self.steps)
        connected = set(connected_ids) if connected_ids is not None else None
        for v in self.vehicles:
            is_connected_now = connected is None or v.vehicle_id in connected
            # 已过到达时刻但不在当前连接集合: 说明已实际离网, 直接跳过.
            if connected is not None and v.arrival_step < t0 and not is_connected_now:
                continue
            departure_abs = v.departure_actual_step if oracle else v.departure_declared_step
            departure_abs += int(buffer_steps)
            departure_abs = max(v.arrival_step + 1, min(departure_abs, self.steps))
            e_req = v.e_req_actual_kwh if oracle else v.e_req_declared_kwh

            discharge_allowed = True
            if departure_abs <= t0:
                # 声明离网已过但仍实际在网; 只允许安全充电, 不再放电
                if is_connected_now and connected is not None:
                    departure_abs = t0 + 1
                    discharge_allowed = False
                else:
                    continue
            if v.arrival_step >= end:
                continue
            a_rel = max(0, v.arrival_step - t0)
            d_rel = departure_abs - t0
            if d_rel <= 0:
                continue
            e0 = (
                float(soc_now[v.vehicle_id])
                if soc_now is not None and v.vehicle_id in soc_now
                else float(v.e0_kwh)
            )
            # 不向上抬到 soc_min; 低于下限的到达电量在模型中通过恢复轨迹
            # 逐步充到下限, 避免凭空注入能量.
            e0 = float(min(max(e0, 0.0), battery.soc_max * v.capacity_kwh))
            result.append(
                HorizonVehicle(
                    vehicle_id=v.vehicle_id,
                    a=a_rel,
                    d=d_rel,
                    e0_kwh=e0,
                    e_req_kwh=float(e_req),
                    capacity_kwh=float(v.capacity_kwh),
                    p_ch_max_kw=float(v.p_ch_max_kw),
                    p_dis_max_kw=float(v.p_dis_max_kw),
                    soc_min=battery.soc_min,
                    soc_max=battery.soc_max,
                    willing=v.willing,
                    bidirectional=v.bidirectional,
                    discharge_allowed=discharge_allowed,
                )
            )
        return result

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame([v.as_dict() for v in self.vehicles])

    def provenance(self) -> dict[str, Any]:
        return {
            "tariff": self.tariff.name,
            "n_vehicles": len(self.vehicles),
            "n_evse": self.n_evse,
            "site_limit_kw": self.site_limit_kw,
            "export_limit_kw": self.export_limit_kw,
            **self.metadata,
        }


def departure_residuals_steps(fleet: FleetDay) -> np.ndarray:
    """声明离网与实际离网的残差, 单位: 15 分钟时段."""
    return np.array(
        [v.departure_actual_step - v.departure_declared_step for v in fleet.vehicles],
        dtype=float,
    )


def estimate_buffer_steps(fleet: FleetDay, alpha: float = 0.10) -> int:
    """用校准集残差的 alpha 分位数估计鲁棒离网裕度.

    d_rob = d_decl + q_alpha, q_alpha 为残差 alpha 分位数(通常为负).
    为保证保守, 不允许把离网窗口延长到声明值之后, 因此取 min(0, floor(q)).
    """
    residuals = departure_residuals_steps(fleet)
    if residuals.size == 0:
        return 0
    q = float(np.quantile(residuals, float(alpha)))
    steps = int(np.floor(q))
    return min(0, steps)


def default_baseload(
    ev_peak_kw: float,
    *,
    steps: int = 96,
    baseload_share: float = 0.35,
) -> np.ndarray:
    """构造一条办公楼/园区型基础负荷曲线.

    baseload_share 为无控 EV 峰值占站点总峰值的比例, 默认 0.35.
    仅用于合成站点与缺少建筑负荷的数据集, UI 必须标注.
    """
    share = float(min(max(baseload_share, 0.05), 0.90))
    t = np.arange(steps) * 0.25
    profile = (
        0.35
        + 0.45 * np.exp(-0.5 * ((t - 10.0) / 2.5) ** 2)
        + 0.55 * np.exp(-0.5 * ((t - 15.0) / 3.0) ** 2)
        + 0.25 * np.exp(-0.5 * ((t - 20.0) / 2.0) ** 2)
    )
    profile = profile / profile.max()
    ev_peak = max(float(ev_peak_kw), 1e-6)
    baseload_peak = ev_peak * (1.0 - share) / share
    return profile * baseload_peak


def enforce_evse_capacity(
    vehicles: list[Vehicle], n_evse: int, steps: int = 96
) -> list[Vehicle]:
    """贪心平移到达时段, 保证任意时刻并发不超过 EVSE 数.

    平移保持停留时长不变; 无法在日内安排的会话被丢弃. 这是数据构造假设,
    不是真实排队模型, 报告与 UI 必须标注.
    """
    if not vehicles:
        return []
    occupancy = np.zeros(steps, dtype=int)
    kept: list[Vehicle] = []
    for v in sorted(vehicles, key=lambda x: (x.arrival_step, x.vehicle_id)):
        duration = v.departure_actual_step - v.arrival_step
        duration = max(1, duration)
        start = max(0, v.arrival_step)
        placed = None
        for candidate in range(start, steps - duration + 1):
            if np.all(occupancy[candidate : candidate + duration] < n_evse):
                placed = candidate
                break
        if placed is None:
            continue
        shift = placed - v.arrival_step
        occupancy[placed : placed + duration] += 1
        kept.append(
            Vehicle(
                vehicle_id=v.vehicle_id,
                arrival_step=placed,
                departure_declared_step=min(steps, v.departure_declared_step + shift),
                departure_actual_step=min(steps, v.departure_actual_step + shift),
                e0_kwh=v.e0_kwh,
                e_req_declared_kwh=v.e_req_declared_kwh,
                e_req_actual_kwh=v.e_req_actual_kwh,
                capacity_kwh=v.capacity_kwh,
                p_ch_max_kw=v.p_ch_max_kw,
                p_dis_max_kw=v.p_dis_max_kw,
                willing=v.willing,
                bidirectional=v.bidirectional,
                source=v.source,
                license=v.license,
                note=v.note,
                meta=v.meta,
            )
        )
    return kept


def generate_synthetic_fleet(
    *,
    n_vehicles: int = 30,
    n_evse: int | None = None,
    seed: int = 42,
    participation: float = 0.6,
    bidirectional_share: float = 0.6,
    baseload_share: float = 0.35,
    demand_noise: float = 0.0,
    capacity_mean_kwh: float = 60.0,
    p_evse_kw: float = 7.0,
    steps: int = 96,
    dt_h: float = 0.25,
    tariff: Tariff | None = None,
    battery: BatteryConfig | None = None,
    time_config: TimeConfig | None = None,
) -> FleetDay:
    """生成中国通勤场景的合成车队.

    到达分布混合晚高峰, 早高峰与午间; 声明离网时间由实际离网加早走偏差生成.
    所有字段均为 synthetic, 用于离线演示与方法验证.
    """
    rng = np.random.default_rng(seed)
    n_evse = int(n_evse if n_evse is not None else n_vehicles)
    n_vehicles = int(n_vehicles)
    battery = battery or BatteryConfig()
    time_config = time_config or TimeConfig(steps=steps, dt_h=dt_h)
    tariff = tariff or load_tariff("gd_2026")
    steps = int(time_config.steps)
    dt_h = float(time_config.dt_h)

    vehicles: list[Vehicle] = []
    for idx in range(n_vehicles):
        scenario = rng.choice(["evening", "morning", "midday"], p=[0.55, 0.30, 0.15])
        if scenario == "evening":
            arrival_h = rng.uniform(17.0, 20.5)
            stay_h = rng.uniform(9.0, 13.5)
        elif scenario == "morning":
            arrival_h = rng.uniform(7.0, 9.5)
            stay_h = rng.uniform(7.0, 10.0)
        else:
            arrival_h = rng.uniform(11.0, 14.0)
            stay_h = rng.uniform(3.5, 7.0)
        arrival = int(np.clip(round(arrival_h / dt_h), 0, steps - 2))
        duration = max(1, int(round(stay_h / dt_h)))
        departure_declared = min(steps, arrival + duration)
        # 实际离网相对声明值有早走/晚走, 均值略偏早.
        residual_min = rng.normal(-12.0, 22.0)
        residual_steps = int(np.round(residual_min / (dt_h * 60.0)))
        departure_actual = int(
            np.clip(departure_declared + residual_steps, arrival + 1, steps)
        )

        capacity = float(np.clip(rng.normal(capacity_mean_kwh, 10.0), 40.0, 80.0))
        soc0 = float(
            np.clip(rng.beta(2.0, 2.5) * (battery.soc_max - battery.soc_min) + battery.soc_min, 0.12, 0.88)
        )
        e0 = soc0 * capacity
        target_soc = float(
            np.clip(rng.beta(4.0, 2.0) * (battery.soc_max - battery.soc_min) + battery.soc_min, 0.45, 0.95)
        )
        e_req_actual = target_soc * capacity
        max_charge = battery.eta_ch * p_evse_kw * (departure_actual - arrival) * dt_h
        e_req_actual = float(min(e_req_actual, capacity * battery.soc_max, e0 + max_charge))
        # 声明需求相对实际需求可加入噪声; 默认无噪声, 把不确定性聚焦在离网时间.
        if demand_noise > 0:
            e_req_declared = float(
                np.clip(
                    e_req_actual * (1.0 + rng.normal(0.0, demand_noise)),
                    0.0,
                    capacity * battery.soc_max,
                )
            )
        else:
            e_req_declared = float(e_req_actual)
        willing = bool(rng.random() < participation)
        bidirectional = bool(willing and rng.random() < bidirectional_share)
        p_dis = p_evse_kw if bidirectional else 0.0
        vehicles.append(
            Vehicle(
                vehicle_id=f"SYN-{idx + 1:04d}",
                arrival_step=arrival,
                departure_declared_step=departure_declared,
                departure_actual_step=departure_actual,
                e0_kwh=e0,
                e_req_declared_kwh=e_req_declared,
                e_req_actual_kwh=e_req_actual,
                capacity_kwh=capacity,
                p_ch_max_kw=p_evse_kw,
                p_dis_max_kw=p_dis,
                willing=willing,
                bidirectional=bidirectional,
                source="synthetic",
                license="CC BY 4.0",
                note=f"{scenario} 通勤场景",
                meta={"scenario": str(scenario), "seed": seed},
            )
        )

    vehicles = enforce_evse_capacity(vehicles, n_evse, steps=steps)
    if not vehicles:
        raise RuntimeError("合成车队为空, 请增大 n_vehicles 或 n_evse")

    connected = np.zeros((len(vehicles), steps), dtype=bool)
    for i, v in enumerate(vehicles):
        connected[i, v.arrival_step : v.departure_actual_step] = True
    ev_peak = float(
        (connected * np.array([v.p_ch_max_kw for v in vehicles])[:, None]).sum(axis=0).max()
    )
    baseload = default_baseload(ev_peak, steps=steps, baseload_share=baseload_share)
    # 用无序充电的实际净负荷峰值设定变压器容量, 使削峰约束真实存在.
    provisional = FleetDay(
        vehicles=vehicles,
        tariff=tariff,
        baseload_kw=baseload,
        n_evse=n_evse,
        site_limit_kw=1e9,
        export_limit_kw=1e9,
        steps=steps,
        dt_h=dt_h,
        eta_ch=battery.eta_ch,
    )
    uncontrolled_peak = float(provisional.uncontrolled_net_kw().max())
    site_limit = max(float(baseload.max()) * 1.02, uncontrolled_peak * 1.05)
    export_limit = max(ev_peak * 0.60, 1.0)
    return FleetDay(
        vehicles=vehicles,
        tariff=tariff,
        baseload_kw=baseload,
        n_evse=n_evse,
        site_limit_kw=site_limit,
        export_limit_kw=export_limit,
        steps=steps,
        dt_h=dt_h,
        eta_ch=battery.eta_ch,
        metadata={
            "data_source": "synthetic",
            "license": "CC BY 4.0 (本项目生成)",
            "seed": seed,
            "participation": participation,
            "bidirectional_share": bidirectional_share,
            "baseload_share": baseload_share,
            "demand_noise": demand_noise,
            "soc0_source": "synthetic Beta(2.0,2.5)",
            "site_limit_note": "按无控净负荷峰值的 105% 与基础负荷峰值的 1.02 倍取大, 不是真实变压器容量",
        },
    )
