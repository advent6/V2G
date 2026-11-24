"""电池退化模型.

优化层使用线性吞吐成本, 但成本系数按实际 DoD 分布标定, 避免把 80% DoD
循环寿命直接套用到 V2G 典型的 10-30% 浅循环. 评估层使用雨流计数 +
Miner 累积损伤做独立校核.

关键口径:
- 所有吞吐与放电量均为电池侧 kWh.
- lambda_dis: 元/kWh 电池侧放电.
- lambda_thr: 元/kWh 电池侧吞吐, lambda_thr = lambda_dis/(1+1/eta_dis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import rainflow

from .config import BatteryConfig

# 日历老化基准: 25 C, 50% SOC, 一年容量损失比例. 仅用于评估层, 不进优化.
CALENDAR_ANNUAL_LOSS = {"LFP": 0.015, "NMC": 0.025}
CALENDAR_SOC_ALPHA2 = {"LFP": 0.69, "NMC": 4.7}
CALENDAR_EA_J_PER_MOL = 30_000.0
GAS_CONSTANT = 8.314
T_REF_K = 298.15


@dataclass
class CycleStats:
    """一组雨流循环的统计结果."""

    cycles: pd.DataFrame
    dod_median: float | None
    efc: float
    damage: float
    capacity_loss_fraction: float
    degradation_cost_cny: float
    discharge_kwh: float
    lambda_dis_eq: float | None
    n_cycles: float


@dataclass
class LambdaCalibration:
    """DoD 感知的退化成本标定结果."""

    lambda_thr: float
    lambda_dis: float
    dod_median: float | None
    reference_lambda_thr: float
    reference_lambda_dis: float
    ratio: float
    n_cycles: float
    note: str = ""
    cycles: pd.DataFrame = field(default_factory=pd.DataFrame)


def extract_cycles(
    soc_series: np.ndarray | list[float],
    capacity_kwh: float,
    *,
    min_dod: float = 1e-4,
) -> pd.DataFrame:
    """对 SOC 序列做雨流计数.

    返回列: dod(0-1), count(1.0 全循环/0.5 半循环), mean_soc, range_kwh.
    """
    series = np.asarray(soc_series, dtype=float) * float(capacity_kwh)
    rows: list[dict[str, float]] = []
    if series.size < 3:
        return pd.DataFrame(columns=["dod", "count", "mean_soc", "range_kwh"])
    for rng, mean, count, _i, _j in rainflow.extract_cycles(series):
        dod = abs(float(rng)) / float(capacity_kwh)
        if dod < min_dod:
            continue
        rows.append(
            {
                "dod": min(dod, 1.0),
                "count": float(count),
                "mean_soc": float(mean / capacity_kwh),
                "range_kwh": abs(float(rng)),
            }
        )
    return pd.DataFrame(rows, columns=["dod", "count", "mean_soc", "range_kwh"])


def cycle_statistics(
    cycles: pd.DataFrame,
    config: BatteryConfig,
    *,
    full_cycles_only: bool = False,
) -> CycleStats:
    """由雨流循环计算 EFC, 损伤, 成本与等效放电成本."""
    if cycles is None or cycles.empty:
        return CycleStats(
            cycles=pd.DataFrame(),
            dod_median=None,
            efc=0.0,
            damage=0.0,
            capacity_loss_fraction=0.0,
            degradation_cost_cny=0.0,
            discharge_kwh=0.0,
            lambda_dis_eq=None,
            n_cycles=0.0,
        )

    data = cycles.copy()
    if full_cycles_only:
        data = data[data["count"] >= 1.0]
    if data.empty:
        return CycleStats(
            cycles=data,
            dod_median=None,
            efc=0.0,
            damage=0.0,
            capacity_loss_fraction=0.0,
            degradation_cost_cny=0.0,
            discharge_kwh=0.0,
            lambda_dis_eq=None,
            n_cycles=0.0,
        )

    dod = data["dod"].to_numpy(dtype=float)
    count = data["count"].to_numpy(dtype=float)
    # N(D) = N_ref * (D/D_ref)^(-k)
    n_at_dod = config.n_ref * (dod / config.dod_ref) ** (-config.k)
    damage = float(np.sum(count / n_at_dod))
    efc = float(np.sum(count * (dod / config.dod_ref) ** config.k))
    capacity_loss = damage * (1.0 - 0.80)  # EOL 定义为 80% SOH
    cost = config.c_pack * config.capacity_kwh * (1.0 - config.residual) * damage
    discharge_kwh = float(np.sum(count * dod * config.capacity_kwh))
    lambda_eq = cost / discharge_kwh if discharge_kwh > 1e-9 else None
    dod_median = weighted_median(dod, count)
    return CycleStats(
        cycles=data,
        dod_median=dod_median,
        efc=efc,
        damage=damage,
        capacity_loss_fraction=capacity_loss,
        degradation_cost_cny=cost,
        discharge_kwh=discharge_kwh,
        lambda_dis_eq=lambda_eq,
        n_cycles=float(np.sum(count)),
    )


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    """加权中位数."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size == 0 or weights.sum() <= 0:
        return None
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cumulative = np.cumsum(w)
    cutoff = 0.5 * cumulative[-1]
    idx = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(v[min(idx, v.size - 1)])


def calibrate_lambda(
    soc_matrix: np.ndarray,
    config: BatteryConfig,
    *,
    capacity_kwh: float | np.ndarray | list[float] | None = None,
) -> LambdaCalibration:
    """用实际 SOC 轨迹的 DoD 中位数标定退化成本.

    soc_matrix 形状为 (车辆数, 时段数) 或 (时段数,); 值为 SOC 小数.
    capacity_kwh 可为标量或与行数一致的数组. 若没有有效循环, 回退到参考 lambda.
    """
    matrix = np.asarray(soc_matrix, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if capacity_kwh is None:
        caps = np.full(matrix.shape[0], float(config.capacity_kwh))
    else:
        cap_arr = np.asarray(capacity_kwh, dtype=float)
        if cap_arr.ndim == 0:
            caps = np.full(matrix.shape[0], float(cap_arr))
        else:
            if cap_arr.size != matrix.shape[0]:
                raise ValueError("capacity_kwh 数组长度必须与 SOC 行数一致")
            caps = cap_arr
    frames: list[pd.DataFrame] = []
    for row, cap in zip(matrix, caps):
        cycles = extract_cycles(row, float(cap))
        if not cycles.empty:
            frames.append(cycles)
    all_cycles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    stats = cycle_statistics(all_cycles, config)
    dod_med = stats.dod_median
    lam_thr = config.lambda_thr(dod_med)
    lam_dis = config.lambda_dis(dod_med)
    ref_thr = config.lambda_thr_ref()
    ref_dis = config.lambda_dis_ref()
    ratio = lam_thr / ref_thr if ref_thr > 0 else 1.0
    note = ""
    if dod_med is None:
        note = "无有效雨流循环, 回退到参考退化成本"
    elif ratio > 1.5 or ratio < 0.67:
        note = "实际 DoD 与参考 DoD 差异较大, 已按实际 DoD 重标定"
    return LambdaCalibration(
        lambda_thr=lam_thr,
        lambda_dis=lam_dis,
        dod_median=dod_med,
        reference_lambda_thr=ref_thr,
        reference_lambda_dis=ref_dis,
        ratio=ratio,
        n_cycles=stats.n_cycles,
        note=note,
        cycles=all_cycles,
    )


def calendar_loss(
    mean_soc: float,
    days: float,
    chemistry: str,
    *,
    temperature_c: float = 25.0,
) -> float:
    """日历老化容量损失比例, 按 sqrt(t) 缩放.

    这是评估层的近似, 不进入日内优化. 参数以 25 C, 50% SOC 年损失为锚点.
    """
    annual = CALENDAR_ANNUAL_LOSS.get(chemistry.upper(), CALENDAR_ANNUAL_LOSS["LFP"])
    alpha2 = CALENDAR_SOC_ALPHA2.get(chemistry.upper(), CALENDAR_SOC_ALPHA2["LFP"])
    soc_factor = math.exp(alpha2 * (float(mean_soc) - 0.5))
    temp_k = float(temperature_c) + 273.15
    temp_factor = math.exp(
        -CALENDAR_EA_J_PER_MOL / GAS_CONSTANT * (1.0 / temp_k - 1.0 / T_REF_K)
    )
    loss = annual * math.sqrt(max(days, 0.0) / 365.0) * soc_factor * temp_factor
    return float(min(max(loss, 0.0), 1.0))


def posthoc_degradation(
    soc_series: np.ndarray | list[float],
    config: BatteryConfig,
    *,
    days: float = 1.0,
    temperature_c: float = 25.0,
) -> dict[str, float | None]:
    """单车事后退化核算, 用于报告与优化层标定对照."""
    s = np.asarray(soc_series, dtype=float)
    cycles = extract_cycles(s, config.capacity_kwh)
    stats = cycle_statistics(cycles, config)
    mean_soc = float(np.mean(s)) if s.size else 0.5
    cal = calendar_loss(mean_soc, days, config.chemistry, temperature_c=temperature_c)
    return {
        "efc": stats.efc,
        "damage": stats.damage,
        "cyclic_capacity_loss": stats.capacity_loss_fraction,
        "calendar_capacity_loss": cal,
        "total_capacity_loss": stats.capacity_loss_fraction + cal,
        "degradation_cost_cny": stats.degradation_cost_cny,
        "discharge_kwh": stats.discharge_kwh,
        "lambda_dis_eq": stats.lambda_dis_eq,
        "dod_median": stats.dod_median,
        "n_cycles": stats.n_cycles,
    }
