"""北京公共充电交易数据加载与车队构造.

数据: `orders_2025-01/07_public.parquet` 与 `stations_public.parquet`.
字段含到达/离开时间, 电量, 电费, 服务费, 站点/桩 ID, 额定功率.
许可: 用户确认有开放许可, 具体条款待补充; 原始数据不再分发.

注意:
- 没有到达 SOC, 期望 SOC, 用户申报离网与参与意愿; 这些为派生/合成字段.
- 公共快充停留短, 直流桩默认不可双向; 默认只使用交流桩构造 V2G 场景.
- 订单日按 08:00 至次日 08:00 组织, 电价与时间轴同时旋转.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import REPO_ROOT, BatteryConfig
from .data_paths import diagnose_beijing_data, is_lfs_pointer
from .fleet import FleetDay, Vehicle, enforce_evse_capacity
from .tariff import Tariff, rotate_tariff

BEIJING_DIR = REPO_ROOT / "data" / "raw" / "other" / "beijing_public_charging"
DAY_START_HOUR = 8
DEFAULT_STATION = "ST_005278"
DEFAULT_DATE = "2025-01-15"


class BeijingDataError(RuntimeError):
    pass


def _lfs_error(path: Path) -> BeijingDataError:
    return BeijingDataError(f"检测到 Git LFS 指针文件而非实体 parquet 数据: {path}")


def _resolve_dir(base_dir: str | Path | None = None) -> Path:
    if base_dir is not None:
        directory = Path(base_dir)
        if not directory.exists():
            raise BeijingDataError(
                f"未找到北京数据目录: {directory}; 请把 orders_*.parquet 与 stations_public.parquet 放入该目录"
            )
        return directory
    status = diagnose_beijing_data()
    if status.status == "ready" and status.path is not None:
        return status.path
    if status.status == "lfs_pointer":
        raise _lfs_error(status.path or BEIJING_DIR)
    searched = "; ".join(str(p) for p in status.searched)
    raise BeijingDataError(
        f"未找到北京数据目录: 已查找 {searched}; "
        "可设置环境变量 V2G_BEIJING_DIR / V2G_DATA_DIR 指向数据位置"
    )


def available_order_months(base_dir: str | Path | None = None) -> list[str]:
    """返回目录中可用(非 LFS 指针)的订单月份 YYYY-MM 列表."""
    try:
        directory = _resolve_dir(base_dir)
    except BeijingDataError:
        return []
    months: list[str] = []
    for p in sorted(directory.glob("orders_*_public.parquet")):
        if is_lfs_pointer(p):
            continue
        months.append(p.name[len("orders_") : len("orders_") + 7])
    return months


def find_order_file(date: str, base_dir: str | Path | None = None) -> Path:
    directory = _resolve_dir(base_dir)
    try:
        month = pd.Timestamp(date).strftime("%Y-%m")
    except Exception as exc:
        raise BeijingDataError(f"日期格式无效: {date}") from exc
    matches = sorted(directory.glob(f"orders_{month}_public.parquet"))
    if not matches:
        available = sorted(p.name for p in directory.glob("orders_*_public.parquet"))
        raise BeijingDataError(f"没有 {month} 的订单文件; 可用: {available}")
    if is_lfs_pointer(matches[0]):
        raise _lfs_error(matches[0])
    return matches[0]


def load_stations(
    base_dir: str | Path | None = None,
    path: str | Path | None = None,
) -> pd.DataFrame:
    directory = _resolve_dir(base_dir)
    station_path = Path(path) if path is not None else directory / "stations_public.parquet"
    if not station_path.exists():
        raise BeijingDataError(f"未找到站点文件: {station_path}")
    if is_lfs_pointer(station_path):
        raise _lfs_error(station_path)
    return pq.read_table(station_path).to_pandas()


def _clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    required = {"charge_start_time", "charge_end_time", "total_elec_kwh", "station_id"}
    missing = required - set(work.columns)
    if missing:
        raise BeijingDataError(f"订单缺少字段: {sorted(missing)}")
    work = work.dropna(subset=["charge_start_time", "charge_end_time", "total_elec_kwh"])
    duration = (
        work["charge_end_time"] - work["charge_start_time"]
    ).dt.total_seconds() / 60.0
    work["duration_min"] = duration
    work = work[(work["duration_min"] > 0) & (work["total_elec_kwh"] > 0)].copy()
    if "equipment_classification" in work.columns:
        work["equipment_classification"] = work["equipment_classification"].fillna("未知")
    else:
        work["equipment_classification"] = "未知"
    if "rated_gun_power_kw" in work.columns:
        work["rated_gun_power_kw"] = pd.to_numeric(
            work["rated_gun_power_kw"], errors="coerce"
        ).fillna(7.0)
    else:
        work["rated_gun_power_kw"] = 7.0
    for col in ("total_elec_fee", "total_service_fee", "total_fee"):
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)
    return work.reset_index(drop=True)


def load_orders(
    path: str | Path | None = None,
    *,
    base_dir: str | Path | None = None,
    date: str | None = None,
    station_id: str | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """按日期/站点过滤读取订单, 避免整表加载."""
    if path is None:
        if date is None:
            raise BeijingDataError("读取订单需要 date 或 path")
        path = find_order_file(date, base_dir)
    p = Path(path)
    if is_lfs_pointer(p):
        raise _lfs_error(p)
    filters: list[tuple] = []
    if date is not None:
        filters.append(("transaction_date", "=", pd.Timestamp(date).date()))
    if station_id is not None:
        filters.append(("station_id", "=", station_id))
    table = pq.read_table(p, columns=columns, filters=filters or None)
    return _clean_orders(table.to_pandas())


def station_session_counts(
    orders: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    ac_only: bool = True,
    min_sessions: int = 1,
) -> pd.DataFrame:
    """统计站点当日会话数, 合并站点功率/枪数, 用于候选站点选择."""
    if orders.empty:
        return pd.DataFrame()
    agg = (
        orders.groupby("station_id")
        .agg(
            sessions=("station_id", "size"),
            ac_sessions=(
                "equipment_classification",
                lambda s: int((s == "交流设备").sum()),
            ),
            kwh=("total_elec_kwh", "sum"),
        )
        .reset_index()
    )
    merged = agg.merge(stations, on="station_id", how="inner", suffixes=("", "_station"))
    if ac_only:
        merged = merged[merged["ac_sessions"] >= min_sessions]
    else:
        merged = merged[merged["sessions"] >= min_sessions]
    return merged.sort_values(
        ["ac_sessions" if ac_only else "sessions", "sessions"], ascending=False
    ).reset_index(drop=True)


def derive_price_profile(
    orders: pd.DataFrame,
    *,
    day_start_hour: int = DAY_START_HOUR,
    feedin_ratio: float = 0.5,
    name: str = "beijing_derived",
) -> tuple[Tariff, dict[str, Any]]:
    """从订单的电费/服务费/电量推导 24h 分时充电价.

    充电价 = (电费 + 服务费)/电量, 按小时电量加权; 放电价为电价的 feedin_ratio 倍,
    这是合成假设, 不是北京 V2G 结算政策.
    """
    if orders.empty:
        raise BeijingDataError("订单为空, 无法推导电价")
    work = orders.copy()
    work["hour"] = work["charge_start_time"].dt.hour
    grouped = work.groupby("hour").agg(
        kwh=("total_elec_kwh", "sum"),
        elec=("total_elec_fee", "sum"),
        service=("total_service_fee", "sum"),
    )
    charge = np.full(24, np.nan, dtype=float)
    feedin = np.full(24, np.nan, dtype=float)
    for h in range(24):
        if h in grouped.index and grouped.loc[h, "kwh"] > 1e-9:
            kwh = float(grouped.loc[h, "kwh"])
            charge[h] = (float(grouped.loc[h, "elec"]) + float(grouped.loc[h, "service"])) / kwh
            feedin[h] = float(grouped.loc[h, "elec"]) / kwh * float(feedin_ratio)
    filled = int(np.isnan(charge).sum())
    charge_s = pd.Series(charge).interpolate(limit_direction="both").ffill().bfill()
    feedin_s = pd.Series(feedin).interpolate(limit_direction="both").ffill().bfill()
    charge_s = charge_s.clip(lower=0.0)
    feedin_s = feedin_s.clip(lower=0.0)
    base = Tariff(
        name=name,
        charge_price_24=tuple(float(x) for x in charge_s.to_numpy()),
        feedin_price_24=tuple(float(x) for x in feedin_s.to_numpy()),
        source="由北京公共充电订单的电费/服务费/电量按小时加权推导",
        valid_to="2025-01/2025-07 数据快照",
        note=f"放电价为电价的 {feedin_ratio:.2f} 倍，属合成假设；{filled} 个小时用插值补齐",
    )
    tariff = rotate_tariff(base, day_start_hour, name_suffix="")
    info = {
        "name": tariff.name,
        "rows_used": int(len(work)),
        "kwh_used": float(work["total_elec_kwh"].sum()),
        "avg_charge_cny_per_kwh": float(
            (work["total_elec_fee"].sum() + work["total_service_fee"].sum())
            / max(work["total_elec_kwh"].sum(), 1e-9)
        ),
        "feedin_ratio": float(feedin_ratio),
        "day_start_hour": int(day_start_hour),
        "hours_filled": filled,
        "source": "Beijing public charging orders (fee-weighted hourly average)",
    }
    return tariff, info


def _get(station: pd.Series | dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(station, pd.Series):
        value = station.get(key, default)
    else:
        value = station.get(key, default)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    return value


def filter_to_day_window(
    orders: pd.DataFrame,
    date: str,
    *,
    day_start_hour: int = DAY_START_HOUR,
) -> pd.DataFrame:
    """只保留落在 [date+day_start_hour, 次日同一时刻) 的会话.

    允许开始时间比窗口起点早 30 分钟, 以覆盖 08:00 前刚到的车.
    """
    if orders.empty:
        return orders
    anchor = pd.Timestamp(date) + pd.Timedelta(hours=day_start_hour)
    start = pd.to_datetime(orders["charge_start_time"])
    end = pd.to_datetime(orders["charge_end_time"])
    mask = (
        (start >= anchor - pd.Timedelta(minutes=30))
        & (start < anchor + pd.Timedelta(hours=24))
        & (end > anchor)
    )
    return orders.loc[mask].copy()


def build_fleet_from_beijing(
    orders: pd.DataFrame,
    station: pd.Series | dict[str, Any],
    tariff: Tariff,
    *,
    date: str,
    battery: BatteryConfig | None = None,
    n_vehicles: int = 30,
    n_evse: int | None = None,
    seed: int = 42,
    participation: float = 0.6,
    bidirectional_share: float = 0.6,
    ac_only: bool = True,
    day_start_hour: int = DAY_START_HOUR,
    demand_noise: float = 0.0,
    p_cap_ac_kw: float = 22.0,
    p_cap_dc_kw: float = 120.0,
    p_dis_cap_kw: float = 11.0,
    export_limit_kw: float | None = None,
) -> FleetDay:
    """从北京公共充电订单构造一日车队(默认 08:00 至次日 08:00)."""
    battery = battery or BatteryConfig()
    rng = np.random.default_rng(seed)
    if orders.empty:
        raise BeijingDataError("该站点/日期没有订单")
    work = filter_to_day_window(orders, date, day_start_hour=day_start_hour)
    if ac_only:
        work = work[work["equipment_classification"] == "交流设备"].copy()
    if work.empty:
        raise BeijingDataError("该站点/日期在 08:00-次日08:00 窗口内没有可用订单; 可关闭 ac_only 或换站点")
    if len(work) > n_vehicles:
        work = work.sample(n=n_vehicles, random_state=seed).sort_values("charge_start_time")

    station_id = str(_get(station, "station_id", "unknown"))
    total_power = float(_get(station, "station_total_power_kw", 0.0) or 0.0)
    guns = int(float(_get(station, "charging_gun_num", 0.0) or 0.0))
    if n_evse is None:
        n_evse = guns if guns > 0 else max(len(work), 1)
    n_evse = max(1, min(int(n_evse), 200))
    if total_power <= 0:
        total_power = max(7.0 * n_evse, 50.0)
    if export_limit_kw is None:
        export_limit_kw = min(total_power * 0.3, 200.0)

    anchor = pd.Timestamp(date) + pd.Timedelta(hours=day_start_hour)
    vehicles: list[Vehicle] = []
    for idx, row in work.reset_index(drop=True).iterrows():
        start = pd.Timestamp(row["charge_start_time"])
        end = pd.Timestamp(row["charge_end_time"])
        if start.tzinfo is not None:
            start = start.tz_localize(None)
        if end.tzinfo is not None:
            end = end.tz_localize(None)
        arrival_min = (start - anchor).total_seconds() / 60.0
        if arrival_min < -30:
            continue
        arrival_step = int(np.floor(max(0.0, arrival_min) / 15.0))
        departure_step = int(np.ceil((end - anchor).total_seconds() / 60.0 / 15.0))
        departure_step = min(96, max(arrival_step + 1, departure_step))
        if arrival_step >= 96:
            continue

        equipment = str(row.get("equipment_classification", "未知"))
        is_ac = equipment == "交流设备"
        rated = float(row.get("rated_gun_power_kw", 7.0) or 7.0)
        p_ch_max = min(rated, p_cap_ac_kw if is_ac else p_cap_dc_kw)
        p_ch_max = max(p_ch_max, 1.0)
        bidir = bool(is_ac and rng.random() < bidirectional_share)
        p_dis_max = min(rated, p_dis_cap_kw) if bidir else 0.0

        capacity = float(np.clip(rng.normal(60.0, 10.0), 40.0, 80.0))
        soc0 = float(
            np.clip(
                rng.beta(2.0, 2.5) * (battery.soc_max - battery.soc_min)
                + battery.soc_min,
                0.12,
                0.88,
            )
        )
        e0 = soc0 * capacity
        stay_h = max(0.25, (departure_step - arrival_step) * 0.25)
        delta_dc = battery.eta_ch * min(
            float(row["total_elec_kwh"]), p_ch_max * stay_h
        )
        delta_dc = float(min(delta_dc, max(0.0, capacity * battery.soc_max - e0)))
        e_req = float(min(capacity * battery.soc_max, e0 + max(0.0, delta_dc)))
        if demand_noise > 0:
            delta_actual = max(
                0.0, delta_dc * (1.0 + rng.normal(0.0, demand_noise))
            )
            e_req_actual = float(min(capacity * battery.soc_max, e0 + delta_actual))
        else:
            e_req_actual = e_req

        bias_steps = int(round(rng.normal(10.0, 15.0) / 15.0))
        d_decl = min(96, max(arrival_step + 1, departure_step + bias_steps))
        willing = bool(rng.random() < participation)
        if not willing:
            p_dis_max = 0.0
            bidir = False
        vehicles.append(
            Vehicle(
                vehicle_id=f"BJ-{idx + 1:04d}",
                arrival_step=arrival_step,
                departure_declared_step=d_decl,
                departure_actual_step=departure_step,
                e0_kwh=e0,
                e_req_declared_kwh=e_req,
                e_req_actual_kwh=e_req_actual,
                capacity_kwh=capacity,
                p_ch_max_kw=p_ch_max,
                p_dis_max_kw=p_dis_max,
                willing=willing,
                bidirectional=bidir,
                source="beijing_public",
                license="open access (user confirmed; exact terms pending)",
                note=f"{equipment}; station {station_id}",
                meta={
                    "station_id": station_id,
                    "date": date,
                    "equipment": equipment,
                    "rated_power_kw": rated,
                },
            )
        )
    if not vehicles:
        raise BeijingDataError("没有可构造的会话; 检查日期/站点/时间窗口")
    vehicles = enforce_evse_capacity(vehicles, n_evse, steps=96)
    if not vehicles:
        raise BeijingDataError("会话无法在 EVSE 容量内安排")
    baseload = np.zeros(96, dtype=float)
    return FleetDay(
        vehicles=vehicles,
        tariff=tariff,
        baseload_kw=baseload,
        n_evse=n_evse,
        site_limit_kw=float(total_power),
        export_limit_kw=float(export_limit_kw),
        steps=96,
        dt_h=0.25,
        eta_ch=battery.eta_ch,
        metadata={
            "data_source": "Beijing public charging transactions",
            "station_id": station_id,
            "date": date,
            "construction_site": str(_get(station, "construction_site", "")),
            "station_total_power_kw": float(total_power),
            "n_evse": int(n_evse),
            "day_start_hour": int(day_start_hour),
            "ac_only": bool(ac_only),
            "license": "open access (user confirmed; exact terms pending)",
            "soc0_source": "synthetic Beta(2.0,2.5)",
            "declared_departure_source": "synthetic bias from actual",
            "demand_source": "total_elec_kwh AC increment",
            "baseload_source": "zero (public charging station)",
        },
    )
