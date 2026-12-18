"""BatICM 20 辆实车充电数据画像与电池退化模型一致性校验.

数据来源:
- 仓库: https://github.com/BatICM/battery-charging-data-of-on-road-electric-vehicles
- 论文: Deng Z, Xu L, Liu H, Hu X, Duan Z, Xu Y. Prognostics of battery capacity
  based on charging data and data-driven methods for on-road vehicles.
  Applied Energy. 2023;339:120954. DOI: 10.1016/j.apenergy.2023.120954.
- 许可: MIT License (使用需引用原论文).

车辆与电池规格 (来自原仓库 README):
- 车型: 北汽 BAIC EU500 (20 辆运营电动车, #1-#20, 跨度约 29 个月).
- 电池: 宁德时代 CATL NCM 三元电池, 标称容量 145 Ah, 90 串, 32 个温度探针.

本模块执行三项离线分析 (原始 1.1 GB CSV 不入库, 只导出聚合统计 JSON):
1. 充电会话级画像 (dt > 600s 切分): 真实到达/结束 SOC 分布, Beta 参数拟合与
   本项目合成到达 SOC Beta(2.0, 2.5) 的对比, 单次充电深度 Delta SOC 与 24h 分布.
2. 精确 C-rate (以 145 Ah 标称容量计) 与多车四季温度暴露分布.
3. 容量提取与退化校验: 复现原论文安时积分法 (dt > 10s 无丢包片段) 提取月度容量,
   并与 `battery.py` 的 NMC 循环+日历老化模型做前向一致性量级校核.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .battery import calendar_loss
from .config import REPO_ROOT, BatteryConfig

BATICM_DIR = REPO_ROOT / "data" / "raw" / "other" / "baticm_ev_charging"
NOMINAL_CAPACITY_AH = 145.0
CELLS_IN_SERIES = 90
NOMINAL_CELL_VOLTAGE_V = 3.65
NOMINAL_PACK_ENERGY_KWH = round(
    NOMINAL_CAPACITY_AH * CELLS_IN_SERIES * NOMINAL_CELL_VOLTAGE_V / 1000.0, 2
)
TEMPERATURE_SENSORS = 32

DATASET_REPO = "https://github.com/BatICM/battery-charging-data-of-on-road-electric-vehicles"
DATASET_LICENSE = "MIT"
PAPER_CITATION = (
    "Deng Z, Xu L, Liu H, Hu X, Duan Z, Xu Y. "
    "Prognostics of battery capacity based on charging data and data-driven methods "
    "for on-road vehicles. Applied Energy. 2023;339:120954."
)
PAPER_DOI = "10.1016/j.apenergy.2023.120954"

# 与 data_battery.py 对齐的 DoD / Delta-SOC 区间边界
DOD_EDGES = (0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0001)
SOC_BIN_EDGES = tuple(i / 10.0 for i in range(11))

_TRAPZ = getattr(np, "trapezoid", None) or np.trapz
_NUM_RE = re.compile(r"(\d+)")


class BatICMDataError(RuntimeError):
    """BatICM 数据读取或解析异常."""


def _natural_vehicle_key(path: Path) -> tuple[int, str]:
    m = _NUM_RE.search(path.stem)
    return (int(m.group(1)) if m else 10**9, path.name)


def find_baticm_csvs(base_dir: str | Path | None = None) -> list[Path]:
    """查找 BatICM 车辆 CSV 文件, 按车号自然排序."""
    candidates: list[Path] = []
    if base_dir is not None:
        root = Path(base_dir)
        candidates.extend([root, root / "csv"])
    else:
        candidates.extend([BATICM_DIR / "csv", BATICM_DIR])

    for d in candidates:
        if not d.is_dir():
            continue
        files = sorted(d.glob("*.csv"), key=_natural_vehicle_key)
        if files:
            return files
    searched = ", ".join(str(c) for c in candidates)
    raise BatICMDataError(
        f"未找到 BatICM 车辆 CSV 文件 (已搜索: {searched}); "
        "请先解压 #1.rar-#20.rar 至 data/raw/other/baticm_ev_charging/csv/"
    )


def _resolve_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    """按精确或前缀匹配解析列名 (兼容带单位的表头如 'charge_current (A)')."""
    normalized = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    for col in columns:
        low = col.strip().lower()
        for cand in candidates:
            if low.startswith(cand):
                return col
    return None


def _load_vehicle_dataframe(path: Path) -> pd.DataFrame:
    """读取单车 CSV 并标准化核心列."""
    if not path.is_file():
        raise BatICMDataError(f"文件不存在: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        raise BatICMDataError(f"CSV 为空: {path}")

    cols = list(df.columns)
    col_time = _resolve_column(cols, ("record_time", "timestamp", "time"))
    col_soc = _resolve_column(cols, ("soc",))
    col_volt = _resolve_column(cols, ("pack_voltage", "totalvoltage", "voltage"))
    col_curr = _resolve_column(cols, ("charge_current", "current", "totalcurrent"))
    col_tmax = _resolve_column(cols, ("max_temperature", "tmax"))
    col_tmin = _resolve_column(cols, ("min_temperature", "tmin"))

    missing = [
        name
        for name, col in (
            ("record_time", col_time),
            ("soc", col_soc),
            ("pack_voltage", col_volt),
            ("charge_current", col_curr),
            ("max_temperature", col_tmax),
            ("min_temperature", col_tmin),
        )
        if col is None
    ]
    if missing:
        raise BatICMDataError(f"{path.name} 缺少必要字段: {missing}")

    out = pd.DataFrame(
        {
            "record_time": df[col_time],
            "soc": pd.to_numeric(df[col_soc], errors="coerce"),
            "pack_voltage": pd.to_numeric(df[col_volt], errors="coerce"),
            "charge_current": pd.to_numeric(df[col_curr], errors="coerce"),
            "max_temperature": pd.to_numeric(df[col_tmax], errors="coerce"),
            "min_temperature": pd.to_numeric(df[col_tmin], errors="coerce"),
        }
    )
    return out


def _parse_timestamps(series: pd.Series) -> pd.Series:
    """解析 YYYYMMDDHHMMSS 或 ISO 时间字符串为 datetime64[s]."""
    raw = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    ts = pd.to_datetime(raw, format="%Y%m%d%H%M%S", errors="coerce")
    if ts.isna().all():
        ts = pd.to_datetime(raw, errors="coerce")
    return ts


def _fit_beta_moments(values_01: np.ndarray) -> dict[str, float | None]:
    """对 [0, 1] 样本做 Beta(alpha, beta) 矩估计拟合."""
    arr = np.asarray(values_01, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0.0) & (arr < 1.0)]
    if arr.size < 10:
        return {"alpha": None, "beta": None, "mean": None, "std": None}
    mean = float(np.mean(arr))
    var = float(np.var(arr, ddof=1))
    max_var = mean * (1.0 - mean)
    if var <= 1e-9 or var >= max_var:
        return {"alpha": None, "beta": None, "mean": round(mean, 4), "std": round(math.sqrt(max(var, 0.0)), 4)}
    common = max_var / var - 1.0
    alpha = mean * common
    beta = (1.0 - mean) * common
    return {
        "alpha": round(float(alpha), 3),
        "beta": round(float(beta), 3),
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
    }


def _histogram_dict(
    values: np.ndarray,
    edges: tuple[float, ...],
    *,
    low_key: str = "low",
    high_key: str = "high",
) -> list[dict[str, float]]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    total = int(arr.size)
    out: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (arr >= lo) & (arr < hi)
        cnt = int(np.sum(mask))
        out.append(
            {
                low_key: round(float(lo), 4),
                high_key: round(float(min(hi, 1.0)), 4),
                "count": cnt,
                "share": round(float(cnt / total), 4) if total > 0 else 0.0,
            }
        )
    return out


def _quantiles(values: np.ndarray) -> dict[str, float | None]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": None, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None}
    q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p10": round(float(q10), 4),
        "p25": round(float(q25), 4),
        "p50": round(float(q50), 4),
        "p75": round(float(q75), 4),
        "p90": round(float(q90), 4),
    }


def analyze_vehicle_csv(
    path: str | Path,
    *,
    nominal_capacity_ah: float = NOMINAL_CAPACITY_AH,
    session_gap_s: float = 600.0,
    capacity_gap_s: float = 10.0,
    min_session_min: float = 5.0,
    min_session_delta_soc: float = 2.0,
    min_cap_points: int = 100,
    min_cap_delta_soc: float = 10.0,
    cap_bounds_ah: tuple[float, float] = (80.0, 165.0),
    nmc_config: BatteryConfig | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """分析单辆 BatICM 车辆 CSV.

    返回:
    - summary: 单车画像与 NMC 模型校验摘要 dict
    - arrays: 供车队级汇总的轻量数组 (会话起止 SOC, Delta SOC, 功率/C-rate 采样等)
    - monthly_records: 该车按月聚合的容量轨迹列表
    """
    p = Path(path)
    raw = _load_vehicle_dataframe(p)
    total_rows = int(len(raw))

    ts = _parse_timestamps(raw["record_time"])
    valid_mask = ts.notna() & raw["soc"].between(0.0, 100.0)
    df = raw.loc[valid_mask].copy()
    df["ts"] = ts.loc[valid_mask]
    df = df.sort_values("ts", kind="mergesort").drop_duplicates(subset=["ts"], keep="first")
    df.reset_index(drop=True, inplace=True)
    valid_rows = int(len(df))

    if valid_rows < 2:
        raise BatICMDataError(f"{p.name} 有效数据行不足 (<2)")

    t_sec = df["ts"].astype("datetime64[s]").astype("int64").to_numpy(dtype=float)
    soc = df["soc"].to_numpy(dtype=float)
    volt = df["pack_voltage"].to_numpy(dtype=float)
    curr = df["charge_current"].to_numpy(dtype=float)
    tmax = df["max_temperature"].to_numpy(dtype=float)
    tmin = df["min_temperature"].to_numpy(dtype=float)

    dt = np.diff(t_sec, prepend=t_sec[0])
    pos_dt = dt[dt > 0]
    dt_median_s = float(np.median(pos_dt)) if pos_dt.size else 0.0
    span_days = float((t_sec[-1] - t_sec[0]) / 86400.0)

    # 功率与 C-rate (有效充电点: 电压 > 0, |电流| < 500 A)
    valid_vi = np.isfinite(volt) & np.isfinite(curr) & (volt > 0.0) & (np.abs(curr) < 500.0)
    power_kw = np.abs(volt[valid_vi] * curr[valid_vi]) / 1000.0
    c_rate = np.abs(curr[valid_vi]) / float(nominal_capacity_ah)

    # 温度暴露 (剔除传感器异常值 <= -30 C 或 >= 100 C)
    valid_t = np.isfinite(tmax) & np.isfinite(tmin) & (tmin > -30.0) & (tmax < 100.0)
    tmax_v = tmax[valid_t]
    tmin_v = tmin[valid_t]
    tmid_v = 0.5 * (tmax_v + tmin_v) if valid_t.any() else np.array([25.0])
    high_temp_share = float(np.mean(tmax_v >= 35.0)) if tmax_v.size else 0.0
    low_temp_share = float(np.mean(tmin_v <= 0.0)) if tmin_v.size else 0.0
    mean_temp_c = float(np.mean(tmid_v)) if tmid_v.size else 25.0

    # ------------------------------------------------------------------
    # 1. 充电会话级切分 (dt > session_gap_s)
    # ------------------------------------------------------------------
    s_starts = np.r_[0, np.flatnonzero(dt > session_gap_s)]
    s_ends = np.r_[s_starts[1:] - 1, valid_rows - 1]

    sess_soc_start: list[float] = []
    sess_soc_end: list[float] = []
    sess_delta_soc: list[float] = []
    sess_dur_min: list[float] = []
    sess_start_hour: list[int] = []
    sess_charge_ah: list[float] = []
    sess_charge_kwh: list[float] = []

    hours_arr = df["ts"].dt.hour.to_numpy(dtype=int)

    for s, e in zip(s_starts, s_ends):
        dur_min = (t_sec[e] - t_sec[s]) / 60.0
        dsoc = soc[e] - soc[s]
        if dur_min < min_session_min or dsoc < min_session_delta_soc:
            continue
        sub_t = t_sec[s : e + 1] - t_sec[s]
        sub_i = np.abs(curr[s : e + 1])
        sub_v = volt[s : e + 1]
        if np.isnan(sub_i).any():
            sub_i = pd.Series(sub_i).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
        if np.isnan(sub_v).any():
            sub_v = pd.Series(sub_v).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
        # 限制单步积分间隔不超过 60s, 防止段内偶发长丢包高估积分电量
        step_dt = np.diff(sub_t)
        valid_step = (step_dt > 0.0) & (step_dt <= 60.0)
        if not np.any(valid_step):
            continue
        i_mid = 0.5 * (sub_i[:-1] + sub_i[1:])
        p_mid = 0.5 * (sub_i[:-1] * sub_v[:-1] + sub_i[1:] * sub_v[1:]) / 1000.0
        q_ah = float(np.sum(i_mid[valid_step] * step_dt[valid_step]) / 3600.0)
        q_kwh = float(np.sum(p_mid[valid_step] * step_dt[valid_step]) / 3600.0)
        if q_ah <= 0.0:
            continue

        sess_soc_start.append(float(soc[s]) / 100.0)
        sess_soc_end.append(float(soc[e]) / 100.0)
        sess_delta_soc.append(min(float(dsoc) / 100.0, 1.0))
        sess_dur_min.append(float(dur_min))
        sess_start_hour.append(int(hours_arr[s]))
        sess_charge_ah.append(q_ah)
        sess_charge_kwh.append(q_kwh)

    soc_start_arr = np.asarray(sess_soc_start, dtype=float)
    soc_end_arr = np.asarray(sess_soc_end, dtype=float)
    delta_soc_arr = np.asarray(sess_delta_soc, dtype=float)
    dur_min_arr = np.asarray(sess_dur_min, dtype=float)
    start_hour_arr = np.asarray(sess_start_hour, dtype=int)
    charge_ah_arr = np.asarray(sess_charge_ah, dtype=float)
    charge_kwh_arr = np.asarray(sess_charge_kwh, dtype=float)

    total_charge_ah = float(np.sum(charge_ah_arr))
    total_charge_kwh = float(np.sum(charge_kwh_arr))
    efc_from_charging = total_charge_ah / float(nominal_capacity_ah)

    # ------------------------------------------------------------------
    # 2. 原论文安时积分容量提取 (dt > capacity_gap_s 无丢包片段)
    # ------------------------------------------------------------------
    c_starts = np.r_[0, np.flatnonzero(dt > capacity_gap_s)]
    c_ends = np.r_[c_starts[1:] - 1, valid_rows - 1]
    month_strs = df["ts"].dt.strftime("%Y-%m").to_numpy()
    cap_lo, cap_hi = cap_bounds_ah

    cap_records: list[tuple[str, float]] = []
    for s, e in zip(c_starts, c_ends):
        if e - s + 1 < min_cap_points:
            continue
        sub_soc = soc[s : e + 1]
        ds = np.diff(sub_soc)
        if np.any(ds > 2.0) or np.any(ds < -0.1):
            continue
        d_soc = float(sub_soc[-1] - sub_soc[0])
        if d_soc < min_cap_delta_soc:
            continue
        sub_i = curr[s : e + 1]
        nan_mask = np.isnan(sub_i)
        if float(np.mean(nan_mask)) > 0.1:
            continue
        if np.any(nan_mask):
            sub_i = pd.Series(sub_i).ffill().bfill().to_numpy(dtype=float)
        sub_t = t_sec[s : e + 1] - t_sec[s]
        # 兼容充电电流为负 (原数据集约定) 或正 (测试构造)
        q_ah = float(_TRAPZ(-sub_i, sub_t) / 3600.0)
        if q_ah < 0.0 and float(np.mean(sub_i)) > 0.0:
            q_ah = -q_ah
        if q_ah <= 0.0:
            continue
        cap_est = q_ah / d_soc * 100.0
        if cap_lo <= cap_est <= cap_hi:
            cap_records.append((str(month_strs[e]), float(cap_est)))

    monthly_records: list[dict[str, Any]] = []
    if cap_records:
        cdf = pd.DataFrame(cap_records, columns=["month", "capacity_ah"])
        agg = (
            cdf.groupby("month", sort=True)["capacity_ah"]
            .agg(count="count", median_ah="median", mean_ah="mean")
            .reset_index()
        )
        for idx, r in agg.iterrows():
            med = float(r["median_ah"])
            monthly_records.append(
                {
                    "vehicle": p.stem,
                    "month": str(r["month"]),
                    "month_index": int(idx),
                    "segments": int(r["count"]),
                    "median_ah": round(med, 2),
                    "mean_ah": round(float(r["mean_ah"]), 2),
                    "soh_nominal_pct": round(med / float(nominal_capacity_ah) * 100.0, 2),
                }
            )

    initial_ah: float | None = None
    final_ah: float | None = None
    observed_loss_ah: float | None = None
    observed_loss_vs_nominal: float | None = None
    observed_loss_vs_initial: float | None = None
    if len(monthly_records) >= 2:
        k_win = min(3, len(monthly_records) // 2)
        initial_ah = float(np.mean([m["median_ah"] for m in monthly_records[:k_win]]))
        final_ah = float(np.mean([m["median_ah"] for m in monthly_records[-k_win:]]))
        observed_loss_ah = initial_ah - final_ah
        observed_loss_vs_nominal = observed_loss_ah / float(nominal_capacity_ah)
        observed_loss_vs_initial = observed_loss_ah / initial_ah if initial_ah > 0 else None
    elif len(monthly_records) == 1:
        initial_ah = float(monthly_records[0]["median_ah"])
        final_ah = initial_ah

    # ------------------------------------------------------------------
    # 3. 与本项目 battery.py (NMC) 退化模型的前向一致性校核
    # ------------------------------------------------------------------
    cfg = nmc_config if nmc_config is not None else BatteryConfig().with_chemistry("NMC")
    if delta_soc_arr.size > 0:
        n_at_dod = cfg.n_ref * (delta_soc_arr / cfg.dod_ref) ** (-cfg.k)
        cyclic_damage = float(np.sum(1.0 / n_at_dod))
        pred_cyclic_loss = cyclic_damage * (1.0 - 0.80)
    else:
        cyclic_damage = 0.0
        pred_cyclic_loss = 0.0

    # 观测窗口内的日历老化:
    # 充电段仅记录充电过程, 全天静置+行驶平均 SOC 取 0.50 作为温和代表值;
    # 同时考虑首期已有前期老化 (若 initial_ah < nominal, 按 sqrt(t) 反推等效前置天数 t0)
    cal_soc_assumed = 0.50
    pred_calendar_fresh = calendar_loss(
        cal_soc_assumed, span_days, cfg.chemistry, temperature_c=mean_temp_c
    )
    if initial_ah is not None and initial_ah < float(nominal_capacity_ah):
        prior_loss = max(0.0, 1.0 - initial_ah / float(nominal_capacity_ah))
        # 按 50% 前期损失归因日历老化反推前置等效老化天数 t0
        one_year_cal = max(
            calendar_loss(cal_soc_assumed, 365.0, cfg.chemistry, temperature_c=mean_temp_c),
            1e-6,
        )
        prior_cal_days = 365.0 * ((0.5 * prior_loss) / one_year_cal) ** 2
        pred_calendar_inc = max(
            0.0,
            calendar_loss(
                cal_soc_assumed,
                prior_cal_days + span_days,
                cfg.chemistry,
                temperature_c=mean_temp_c,
            )
            - calendar_loss(
                cal_soc_assumed, prior_cal_days, cfg.chemistry, temperature_c=mean_temp_c
            ),
        )
    else:
        pred_calendar_inc = pred_calendar_fresh

    pred_total_loss = pred_cyclic_loss + pred_calendar_inc
    ratio_pred_to_obs = (
        pred_total_loss / observed_loss_vs_nominal
        if observed_loss_vs_nominal is not None and observed_loss_vs_nominal > 1e-4
        else None
    )

    # 下采样功率/C-rate 供车队级分位数估算 (避免 1600 万行全量驻留内存)
    stride = max(1, power_kw.size // 20_000)
    summary: dict[str, Any] = {
        "vehicle": p.stem,
        "rows": total_rows,
        "valid_rows": valid_rows,
        "start_date": str(df["ts"].iloc[0].date()),
        "end_date": str(df["ts"].iloc[-1].date()),
        "span_days": round(span_days, 1),
        "dt_median_s": round(dt_median_s, 1),
        "sessions": int(delta_soc_arr.size),
        "capacity_segments": int(len(cap_records)),
        "months_with_capacity": int(len(monthly_records)),
        "total_charge_ah": round(total_charge_ah, 1),
        "total_charge_kwh": round(total_charge_kwh, 1),
        "efc_from_charging": round(efc_from_charging, 1),
        "soc_start_median": round(float(np.median(soc_start_arr)), 4) if soc_start_arr.size else None,
        "soc_end_median": round(float(np.median(soc_end_arr)), 4) if soc_end_arr.size else None,
        "delta_soc_median": round(float(np.median(delta_soc_arr)), 4) if delta_soc_arr.size else None,
        "duration_min_median": round(float(np.median(dur_min_arr)), 1) if dur_min_arr.size else None,
        "temperature_min_c": round(float(np.min(tmin_v)), 1) if tmin_v.size else None,
        "temperature_max_c": round(float(np.max(tmax_v)), 1) if tmax_v.size else None,
        "temperature_mean_c": round(mean_temp_c, 1),
        "high_temp_row_share": round(high_temp_share, 4),
        "low_temp_row_share": round(low_temp_share, 4),
        "power_kw_p50": round(float(np.quantile(power_kw, 0.50)), 2) if power_kw.size else None,
        "power_kw_p95": round(float(np.quantile(power_kw, 0.95)), 2) if power_kw.size else None,
        "c_rate_p50": round(float(np.quantile(c_rate, 0.50)), 3) if c_rate.size else None,
        "c_rate_p95": round(float(np.quantile(c_rate, 0.95)), 3) if c_rate.size else None,
        "initial_capacity_ah": round(initial_ah, 2) if initial_ah is not None else None,
        "final_capacity_ah": round(final_ah, 2) if final_ah is not None else None,
        "initial_soh_nominal_pct": round(initial_ah / nominal_capacity_ah * 100.0, 2)
        if initial_ah is not None
        else None,
        "final_soh_nominal_pct": round(final_ah / nominal_capacity_ah * 100.0, 2)
        if final_ah is not None
        else None,
        "observed_loss_ah": round(observed_loss_ah, 2) if observed_loss_ah is not None else None,
        "observed_loss_vs_nominal": round(observed_loss_vs_nominal, 4)
        if observed_loss_vs_nominal is not None
        else None,
        "observed_loss_vs_initial": round(observed_loss_vs_initial, 4)
        if observed_loss_vs_initial is not None
        else None,
        "predicted_cyclic_loss": round(pred_cyclic_loss, 4),
        "predicted_calendar_loss_inc": round(pred_calendar_inc, 4),
        "predicted_calendar_loss_fresh": round(pred_calendar_fresh, 4),
        "predicted_total_loss": round(pred_total_loss, 4),
        "pred_to_obs_ratio": round(ratio_pred_to_obs, 3) if ratio_pred_to_obs is not None else None,
    }

    arrays = {
        "soc_start": soc_start_arr,
        "soc_end": soc_end_arr,
        "delta_soc": delta_soc_arr,
        "dur_min": dur_min_arr,
        "start_hour": start_hour_arr,
        "power_kw_sample": power_kw[::stride],
        "c_rate_sample": c_rate[::stride],
        "temp_high_count": np.array([float(np.sum(tmax_v >= 35.0)), float(tmax_v.size)]),
        "temp_low_count": np.array([float(np.sum(tmin_v <= 0.0)), float(tmin_v.size)]),
    }
    return summary, arrays, monthly_records


def profile_baticm_fleet(
    base_dir: str | Path | None = None,
    *,
    max_vehicles: int | None = None,
    nominal_capacity_ah: float = NOMINAL_CAPACITY_AH,
    nmc_config: BatteryConfig | None = None,
) -> dict[str, Any]:
    """汇总全部 BatICM 实车充电数据并执行 NMC 退化模型一致性校核."""
    csv_files = find_baticm_csvs(base_dir)
    if max_vehicles is not None and max_vehicles > 0:
        csv_files = csv_files[: int(max_vehicles)]

    cfg = nmc_config if nmc_config is not None else BatteryConfig().with_chemistry("NMC")

    vehicle_summaries: list[dict[str, Any]] = []
    all_monthly: list[dict[str, Any]] = []
    soc_starts: list[np.ndarray] = []
    soc_ends: list[np.ndarray] = []
    delta_socs: list[np.ndarray] = []
    dur_mins: list[np.ndarray] = []
    start_hours: list[np.ndarray] = []
    power_samples: list[np.ndarray] = []
    crate_samples: list[np.ndarray] = []
    high_temp_num = 0.0
    high_temp_den = 0.0
    low_temp_num = 0.0
    low_temp_den = 0.0

    for path in csv_files:
        summary, arrays, monthly = analyze_vehicle_csv(
            path,
            nominal_capacity_ah=nominal_capacity_ah,
            nmc_config=cfg,
        )
        vehicle_summaries.append(summary)
        all_monthly.extend(monthly)
        if arrays["soc_start"].size:
            soc_starts.append(arrays["soc_start"])
            soc_ends.append(arrays["soc_end"])
            delta_socs.append(arrays["delta_soc"])
            dur_mins.append(arrays["dur_min"])
            start_hours.append(arrays["start_hour"])
        if arrays["power_kw_sample"].size:
            power_samples.append(arrays["power_kw_sample"])
            crate_samples.append(arrays["c_rate_sample"])
        high_temp_num += float(arrays["temp_high_count"][0])
        high_temp_den += float(arrays["temp_high_count"][1])
        low_temp_num += float(arrays["temp_low_count"][0])
        low_temp_den += float(arrays["temp_low_count"][1])

    all_soc_start = np.concatenate(soc_starts) if soc_starts else np.array([], dtype=float)
    all_soc_end = np.concatenate(soc_ends) if soc_ends else np.array([], dtype=float)
    all_delta_soc = np.concatenate(delta_socs) if delta_socs else np.array([], dtype=float)
    all_dur_min = np.concatenate(dur_mins) if dur_mins else np.array([], dtype=float)
    all_hours = np.concatenate(start_hours) if start_hours else np.array([], dtype=int)
    all_power = np.concatenate(power_samples) if power_samples else np.array([], dtype=float)
    all_crate = np.concatenate(crate_samples) if crate_samples else np.array([], dtype=float)

    hour_counts = np.bincount(all_hours, minlength=24) if all_hours.size else np.zeros(24, dtype=int)
    hour_total = int(hour_counts.sum())
    start_hour_hist = [
        {
            "hour": h,
            "count": int(hour_counts[h]),
            "share": round(float(hour_counts[h] / hour_total), 4) if hour_total > 0 else 0.0,
        }
        for h in range(24)
    ]

    # 车队月度容量衰减轨迹 (按日历月聚合, 仅保留至少覆盖 50% 车辆或 >=1 辆的月份)
    monthly_fleet: list[dict[str, Any]] = []
    if all_monthly:
        mdf = pd.DataFrame(all_monthly)
        min_veh = max(1, int(math.ceil(0.5 * len(vehicle_summaries))))
        for month, grp in mdf.groupby("month", sort=True):
            if len(grp) < min_veh:
                continue
            vals = grp["median_ah"].to_numpy(dtype=float)
            p25, med, p75 = np.quantile(vals, [0.25, 0.50, 0.75])
            monthly_fleet.append(
                {
                    "month": str(month),
                    "n_vehicles": int(len(vals)),
                    "median_ah": round(float(med), 2),
                    "mean_ah": round(float(np.mean(vals)), 2),
                    "p25_ah": round(float(p25), 2),
                    "p75_ah": round(float(p75), 2),
                    "soh_nominal_pct": round(float(med / nominal_capacity_ah * 100.0), 2),
                }
            )

    # 20 车容量衰减与 NMC 模型校验汇总
    obs_losses = [
        v["observed_loss_vs_nominal"]
        for v in vehicle_summaries
        if v["observed_loss_vs_nominal"] is not None
    ]
    pred_cyclic = [v["predicted_cyclic_loss"] for v in vehicle_summaries]
    pred_cal_inc = [v["predicted_calendar_loss_inc"] for v in vehicle_summaries]
    pred_totals = [v["predicted_total_loss"] for v in vehicle_summaries]
    ratios = [v["pred_to_obs_ratio"] for v in vehicle_summaries if v["pred_to_obs_ratio"] is not None]
    init_caps = [v["initial_capacity_ah"] for v in vehicle_summaries if v["initial_capacity_ah"] is not None]
    final_caps = [v["final_capacity_ah"] for v in vehicle_summaries if v["final_capacity_ah"] is not None]

    # Beta 拟合 vs 项目合成先验 Beta(2.0, 2.5) (截断 0.12-0.88 均值约 0.444)
    beta_fit = _fit_beta_moments(all_soc_start)

    c_slow = float(np.mean(all_crate <= 0.2)) if all_crate.size else 0.0
    c_mid = float(np.mean((all_crate > 0.2) & (all_crate <= 0.5))) if all_crate.size else 0.0
    c_fast = float(np.mean(all_crate > 0.5)) if all_crate.size else 0.0

    temps_min = [v["temperature_min_c"] for v in vehicle_summaries if v["temperature_min_c"] is not None]
    temps_max = [v["temperature_max_c"] for v in vehicle_summaries if v["temperature_max_c"] is not None]
    temps_mean = [v["temperature_mean_c"] for v in vehicle_summaries if v["temperature_mean_c"] is not None]

    return {
        "dataset": {
            "name": "BatICM On-Road EV Battery Charging Dataset",
            "repo": DATASET_REPO,
            "license": DATASET_LICENSE,
            "citation": PAPER_CITATION,
            "doi": PAPER_DOI,
            "vehicle_model": "BAIC EU500 (commercial EV)",
            "battery_chemistry": "CATL NCM",
            "nominal_capacity_ah": float(nominal_capacity_ah),
            "cells_in_series": CELLS_IN_SERIES,
            "nominal_pack_energy_kwh_est": NOMINAL_PACK_ENERGY_KWH,
            "temperature_sensors": TEMPERATURE_SENSORS,
            "n_vehicles": len(vehicle_summaries),
        },
        "fleet_summary": {
            "total_rows": int(sum(v["rows"] for v in vehicle_summaries)),
            "valid_rows": int(sum(v["valid_rows"] for v in vehicle_summaries)),
            "total_sessions": int(all_delta_soc.size),
            "total_capacity_segments": int(sum(v["capacity_segments"] for v in vehicle_summaries)),
            "mean_span_days": round(float(np.mean([v["span_days"] for v in vehicle_summaries])), 1),
            "mean_efc_from_charging": round(
                float(np.mean([v["efc_from_charging"] for v in vehicle_summaries])), 1
            ),
            "mean_total_charge_kwh": round(
                float(np.mean([v["total_charge_kwh"] for v in vehicle_summaries])), 1
            ),
            "soc_start": _quantiles(all_soc_start),
            "soc_start_beta_fit": beta_fit,
            "synthetic_beta_reference": {
                "alpha": 2.0,
                "beta": 2.5,
                "clip": [0.12, 0.88],
                "mean_theoretical": round(2.0 / (2.0 + 2.5), 4),
            },
            "soc_end": _quantiles(all_soc_end),
            "delta_soc": _quantiles(all_delta_soc),
            "duration_min": _quantiles(all_dur_min),
            "soc_start_hist": _histogram_dict(all_soc_start, SOC_BIN_EDGES),
            "soc_end_hist": _histogram_dict(all_soc_end, SOC_BIN_EDGES),
            "delta_soc_hist": _histogram_dict(
                all_delta_soc, DOD_EDGES, low_key="dod_low", high_key="dod_high"
            ),
            "start_hour_hist": start_hour_hist,
            "temperature_min_c": min(temps_min) if temps_min else None,
            "temperature_max_c": max(temps_max) if temps_max else None,
            "temperature_mean_c": round(float(np.mean(temps_mean)), 1) if temps_mean else None,
            "high_temp_row_share": round(high_temp_num / max(high_temp_den, 1.0), 4),
            "low_temp_row_share": round(low_temp_num / max(low_temp_den, 1.0), 4),
            "power_kw_p50": round(float(np.quantile(all_power, 0.50)), 2) if all_power.size else None,
            "power_kw_p95": round(float(np.quantile(all_power, 0.95)), 2) if all_power.size else None,
            "power_kw_max": round(float(np.max(all_power)), 2) if all_power.size else None,
            "c_rate_p50": round(float(np.quantile(all_crate, 0.50)), 3) if all_crate.size else None,
            "c_rate_p95": round(float(np.quantile(all_crate, 0.95)), 3) if all_crate.size else None,
            "c_rate_max": round(float(np.max(all_crate)), 3) if all_crate.size else None,
            "c_rate_tier_share": {
                "slow_le_0.2C": round(c_slow, 4),
                "medium_0.2_0.5C": round(c_mid, 4),
                "fast_gt_0.5C": round(c_fast, 4),
            },
        },
        "capacity_degradation": {
            "initial_capacity_ah_mean": round(float(np.mean(init_caps)), 2) if init_caps else None,
            "final_capacity_ah_mean": round(float(np.mean(final_caps)), 2) if final_caps else None,
            "initial_soh_nominal_pct_mean": round(
                float(np.mean(init_caps)) / nominal_capacity_ah * 100.0, 2
            )
            if init_caps
            else None,
            "final_soh_nominal_pct_mean": round(
                float(np.mean(final_caps)) / nominal_capacity_ah * 100.0, 2
            )
            if final_caps
            else None,
            "observed_loss_vs_nominal_mean": round(float(np.mean(obs_losses)), 4)
            if obs_losses
            else None,
            "observed_loss_vs_nominal_median": round(float(np.median(obs_losses)), 4)
            if obs_losses
            else None,
            "observed_loss_vs_nominal_p25": round(float(np.quantile(obs_losses, 0.25)), 4)
            if obs_losses
            else None,
            "observed_loss_vs_nominal_p75": round(float(np.quantile(obs_losses, 0.75)), 4)
            if obs_losses
            else None,
            "monthly_fleet_curve": monthly_fleet,
        },
        "model_validation": {
            "model_chemistry": cfg.chemistry,
            "model_params": {
                "n_ref": cfg.n_ref,
                "dod_ref": cfg.dod_ref,
                "k": cfg.k,
                "calendar_soc_assumed": 0.50,
            },
            "observed_loss_mean": round(float(np.mean(obs_losses)), 4) if obs_losses else None,
            "observed_loss_median": round(float(np.median(obs_losses)), 4) if obs_losses else None,
            "predicted_cyclic_loss_mean": round(float(np.mean(pred_cyclic)), 4) if pred_cyclic else None,
            "predicted_calendar_loss_mean": round(float(np.mean(pred_cal_inc)), 4) if pred_cal_inc else None,
            "predicted_total_loss_mean": round(float(np.mean(pred_totals)), 4) if pred_totals else None,
            "predicted_total_loss_median": round(float(np.median(pred_totals)), 4)
            if pred_totals
            else None,
            "pred_to_obs_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
            "pred_to_obs_ratio_mean": round(float(np.mean(ratios)), 3) if ratios else None,
        },
        "vehicles": vehicle_summaries,
        "notes": [
            "会话级统计按 dt > 600s 切分 (剔除 <5 min 或 Delta SOC < 2% 的碎片), 避免通信短丢包拆碎完整充电过程",
            "容量提取严格复现原论文安时积分法 (dt > 10s 无丢包片段, 点数 >=100, 单步 SOC 跳变过滤, Delta SOC >=10%, 容量范围 80-165 Ah)",
            "C-rate 直接按 |charge_current| / 145 Ah 计算, 不依赖电压假设; 标称能量 47.63 kWh 按 90 串 x 3.65 V 估算",
            "NMC 模型校验将每次真实充电深度作为 1 次等效完整循环计入 Miner 损伤, 叠加观测窗口增量日历老化; 未观测的行驶再生微循环未计入, 仅作量级一致性校核, 不等同于电芯实验室真值标定",
            "数据为商用运营电动车 (北汽 EU500, CATL NCM), 快充比例高且充电深度偏深, 与私家车夜间长停 V2G 场景存在行为差异",
        ],
    }


def write_baticm_profile_json(profile: dict[str, Any], path: str | Path) -> Path:
    """将聚合画像写入 JSON 文件."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
