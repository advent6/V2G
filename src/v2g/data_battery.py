"""实车电池工况数据画像.

数据: 长安 300EV 单车 `vin93.csv`, 列含时间, SOC, 车速, 里程, 充电状态,
总电压/电流, 单体电压, 温度与探针温度.
论文: Liu et al., Nature Communications 16, 1137 (2025),
DOI 10.1038/s41467-025-56485-7; 许可 CC BY-NC-ND 4.0.

本模块只做流式统计与雨流循环提取, 不复制原始行级数据; 用于校准/校核
DoD 分布, 温度暴露与 C-rate 量级. 文件很大, 不进入 git 和在线应用.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import rainflow

from .config import REPO_ROOT

CHANGAN_DIR = REPO_ROOT / "data" / "raw" / "other" / "changan_300ev"
STATUS_NAMES = {
    "3": "行驶",
    "1": "充电",
    "4": "充电相关/满电",
    "255": "无效/缺失",
}
DEFAULT_CAPACITY_KWH = 60.0


class BatteryDataError(RuntimeError):
    pass


def find_battery_csv(base_dir: str | Path | None = None) -> Path:
    directory = Path(base_dir) if base_dir is not None else CHANGAN_DIR
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise BatteryDataError(
            f"未找到电池 CSV: {directory}; 请把 vin93.csv 放入该目录"
        )
    return files[0]


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    if values.size == 0 or weights.sum() <= 0:
        return None
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cutoff = 0.5 * w.sum()
    idx = int(np.searchsorted(np.cumsum(w), cutoff, side="left"))
    return float(v[min(idx, v.size - 1)])


def profile_vehicle_csv(
    path: str | Path,
    *,
    capacity_kwh: float = DEFAULT_CAPACITY_KWH,
    gap_s: float = 7200.0,
) -> dict[str, Any]:
    """流式统计单车电池工况与 SOC 雨流循环.

    - 排除 chargestatus=255 与 SOC 不在 0-100 的行.
    - terminaltime 回退或间隔 > gap_s 时切分行程段, 避免跨段伪循环.
    - DoD 用 SOC 百分比变化做雨流; 容量仅用于 C-rate 换算, 不影响 DoD.
    """
    p = Path(path)
    if not p.exists():
        raise BatteryDataError(f"文件不存在: {p}")
    rows = 0
    valid_rows = 0
    invalid_rows = 0
    soc_anomalies = 0
    status_counts: Counter[str] = Counter()
    dt_counter: Counter[int] = Counter()
    resets = 0
    t_min = math.inf
    t_max = -math.inf
    od_min = math.inf
    od_max = -math.inf
    temp_min = math.inf
    temp_max = -math.inf
    soc_lo = math.inf
    soc_hi = -math.inf
    temp_high_rows = 0
    power_values: list[float] = []
    soc_abs_delta = 0.0
    transitions: Counter[str] = Counter()
    cycle_dods: list[float] = []
    cycle_weights: list[float] = []
    segment: list[float] = []
    last_t: float | None = None
    prev_soc: float | None = None
    elapsed_positive_dt = 0.0

    def close_segment() -> None:
        nonlocal segment
        if len(segment) >= 3:
            for rng, _mean, count, _i, _j in rainflow.extract_cycles(segment):
                dod = abs(float(rng)) / 100.0
                if dod > 1e-4:
                    cycle_dods.append(min(dod, 1.0))
                    cycle_weights.append(float(count))
        segment = []

    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        index = {name: i for i, name in enumerate(header)}
        required = {
            "terminaltime",
            "soc",
            "speed",
            "totalodometer",
            "chargestatus",
            "totalvoltage",
            "totalcurrent",
            "mintemperaturevalue",
            "maxtemperaturevalue",
        }
        missing = required - set(index)
        if missing:
            raise BatteryDataError(f"CSV 缺少字段: {sorted(missing)}")
        for row in reader:
            rows += 1
            try:
                t = float(row[index["terminaltime"]])
                soc = float(row[index["soc"]])
                speed = float(row[index["speed"]])
                odo = float(row[index["totalodometer"]])
                status = str(row[index["chargestatus"]]).strip()
                voltage = float(row[index["totalvoltage"]])
                current = float(row[index["totalcurrent"]])
                tmin = float(row[index["mintemperaturevalue"]])
                tmax = float(row[index["maxtemperaturevalue"]])
            except (TypeError, ValueError):
                invalid_rows += 1
                close_segment()
                prev_soc = None
                continue
            status_counts[status] += 1
            if status == "255":
                invalid_rows += 1
                close_segment()
                prev_soc = None
                continue
            if not (0.0 <= soc <= 100.0):
                soc_anomalies += 1
                close_segment()
                prev_soc = None
                continue
            valid_rows += 1
            soc_lo = min(soc_lo, soc)
            soc_hi = max(soc_hi, soc)
            if speed < 0 or not math.isfinite(speed):
                invalid_rows += 1
                close_segment()
                prev_soc = None
                continue
            t_min = min(t_min, t)
            t_max = max(t_max, t)
            od_min = min(od_min, odo)
            od_max = max(od_max, odo)
            if tmin > -30:
                temp_min = min(temp_min, tmin)
            if tmax > -30:
                temp_max = max(temp_max, tmax)
            if tmax >= 35:
                temp_high_rows += 1
            if voltage > 0 and math.isfinite(voltage) and math.isfinite(current):
                power_kw = abs(voltage * current) / 1000.0
                if power_kw < 500:
                    power_values.append(power_kw)
            if last_t is not None:
                dt = t - last_t
                if dt <= 0:
                    resets += 1
                    close_segment()
                    prev_soc = None
                else:
                    dt_counter[int(round(dt))] += 1
                    elapsed_positive_dt += dt
                    if dt > gap_s:
                        close_segment()
                        prev_soc = None
            last_t = t
            if prev_soc is not None:
                delta = soc - prev_soc
                if delta > 0:
                    transitions["up"] += 1
                elif delta < 0:
                    transitions["down"] += 1
                else:
                    transitions["flat"] += 1
                soc_abs_delta += abs(delta)
            prev_soc = soc
            segment.append(soc)
    close_segment()

    dod = np.asarray(cycle_dods, dtype=float)
    weights = np.asarray(cycle_weights, dtype=float)
    edges = np.array([0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0001])
    hist: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (dod >= lo) & (dod < hi)
        hist.append(
            {
                "dod_low": float(lo),
                "dod_high": float(min(hi, 1.0)),
                "cycles": float(weights[mask].sum()),
                "share": float(weights[mask].sum() / weights.sum()) if weights.sum() > 0 else 0.0,
            }
        )
    power = np.asarray(power_values, dtype=float)
    total_seconds = elapsed_positive_dt if elapsed_positive_dt > 0 else 0.0
    high_temp_hours = temp_high_rows * (
        float(np.median([int(k) for k in dt_counter.elements()])) / 3600.0
        if dt_counter else 0.0
    )
    return {
        "file": str(p),
        "capacity_kwh_assumed": float(capacity_kwh),
        "rows": int(rows),
        "valid_rows": int(valid_rows),
        "invalid_rows": int(invalid_rows),
        "soc_anomalies": int(soc_anomalies),
        "status_counts": {STATUS_NAMES.get(k, k): int(v) for k, v in status_counts.items()},
        "time_span_days": round(total_seconds / 86400.0, 2),
        "time_resets": int(resets),
        "dt_median_s": float(np.median([int(k) for k in dt_counter.elements()])) if dt_counter else None,
        "odometer_km": round(float(od_max - od_min), 1) if od_max >= od_min else None,
        "soc_min": float(soc_lo) if math.isfinite(soc_lo) else None,
        "soc_max": float(soc_hi) if math.isfinite(soc_hi) else None,
        "soc_abs_delta": round(float(soc_abs_delta), 1),
        "equivalent_full_cycles": round(float(soc_abs_delta / 200.0), 2),
        "transitions": {k: int(v) for k, v in transitions.items()},
        "temperature_min_c": round(float(temp_min), 1) if math.isfinite(temp_min) else None,
        "temperature_max_c": round(float(temp_max), 1) if math.isfinite(temp_max) else None,
        "high_temp_row_share": round(float(temp_high_rows / max(valid_rows, 1)), 4),
        "high_temp_hours_est": round(float(high_temp_hours), 1),
        "power_kw_p50": round(float(np.quantile(power, 0.5)), 2) if power.size else None,
        "power_kw_p95": round(float(np.quantile(power, 0.95)), 2) if power.size else None,
        "power_kw_max": round(float(power.max()), 2) if power.size else None,
        "c_rate_p95": round(float(np.quantile(power, 0.95) / capacity_kwh), 3) if power.size else None,
        "rainflow_cycles": round(float(weights.sum()), 2),
        "dod_median": round(float(_weighted_median(dod, weights) or 0.0), 4) if dod.size else None,
        "dod_mean": round(float((dod * weights).sum() / weights.sum()), 4) if weights.sum() > 0 else None,
        "dod_hist": hist,
        "notes": [
            "chargestatus=255 与 SOC 越界行已剔除; terminaltime 回退或间隔 >2h 切分行程段",
            "DoD 由 SOC 百分比雨流计数得到; capacity 仅用于 C-rate, 不影响 DoD",
            "高温小时数按行数 x 中位采样间隔估算, 不是精确驻留时间",
        ],
    }


def write_profile_json(profile: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
