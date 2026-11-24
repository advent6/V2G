"""ACN-Data 官方 API 客户端, 清洗与车队构造.

许可: ACN-Data 仅限教育/研究用途, 原始会话不得再分发.
使用前需在 https://ev.caltech.edu/register 注册并把 token 放入 ACN_TOKEN 环境变量.

ACN 只提供到达/离开/交付电量与用户申报字段, 不提供到达 SOC 与电池容量.
本模块独立采样到达 SOC, 并在 metadata 中明确标注 synthetic 字段.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .config import BatteryConfig
from .fleet import (
    FleetDay,
    Vehicle,
    default_baseload,
    enforce_evse_capacity,
)
from .tariff import Tariff

ACN_API_BASE = "https://ev.caltech.edu/api/v1"
DEFAULT_SITE_TZ = {
    "caltech": "America/Los_Angeles",
    "jpl": "America/Los_Angeles",
    "office001": "America/Los_Angeles",
}


class AcnDataError(RuntimeError):
    pass


def _extract_sessions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    # Eve REST API 使用 _items; 旧版/文档示例可能用 _embedded.sessions.
    items = payload.get("_items")
    if isinstance(items, list):
        return items
    embedded = payload.get("_embedded") or {}
    for key in ("sessions", "_sessions", "session"):
        value = embedded.get(key)
        if isinstance(value, list):
            return value
    if isinstance(payload.get("sessions"), list):
        return payload["sessions"]
    return []


def fetch_acn_sessions(
    site: str = "caltech",
    *,
    start: str | None = None,
    end: str | None = None,
    token: str | None = None,
    max_pages: int = 200,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """分页拉取 ACN 会话元数据(不含时间序列).

    start/end 为 ISO 日期或时间字符串, 仅用于本地过滤, 因为不同版本的 API
    对日期查询参数支持不一致. 生产使用建议先小范围拉取并保存快照.
    """
    token = token or os.environ.get("ACN_TOKEN", "").strip()
    if not token:
        raise AcnDataError(
            "缺少 ACN_TOKEN. 请先注册 ACN-Data, 然后设置环境变量 ACN_TOKEN; "
            "没有 token 时可使用 ElaadNL 公开数据或合成车队完成演示."
        )
    if site not in DEFAULT_SITE_TZ:
        raise AcnDataError(f"不支持的站点: {site}")
    session = requests.Session()
    session.auth = (token, "")
    session.headers.update({"Accept": "application/json"})
    url = f"{ACN_API_BASE}/sessions/{site}"
    params: dict[str, Any] = {"max_results": 100}
    rows: list[dict[str, Any]] = []
    for page in range(max_pages):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            raise AcnDataError(f"ACN 请求失败: {exc}") from exc
        if resp.status_code == 401:
            raise AcnDataError("ACN API 返回 401, 请检查 ACN_TOKEN")
        if resp.status_code >= 400:
            raise AcnDataError(f"ACN API 返回 {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        rows.extend(_extract_sessions(payload))
        next_link = (payload.get("_links") or {}).get("next")
        if not next_link:
            break
        next_link = next_link.get("href") if isinstance(next_link, dict) else next_link
        if not next_link:
            break
        next_str = str(next_link)
        if next_str.startswith("http"):
            url = next_str
        elif next_str.startswith("/api/"):
            url = urljoin("https://ev.caltech.edu/", next_str)
        else:
            url = urljoin(ACN_API_BASE + "/", next_str.lstrip("/"))
        params = {}
        time.sleep(1.0)  # 官方未公布限流, 保守 1 req/s
    if not rows:
        raise AcnDataError("ACN 返回空会话; 请检查站点与访问权限")
    df = pd.DataFrame(rows)
    if start or end:
        parsed = pd.to_datetime(df["connectionTime"], utc=True, errors="coerce")
        mask = pd.Series(True, index=df.index)
        if start:
            mask &= parsed >= pd.Timestamp(start, tz="UTC")
        if end:
            mask &= parsed <= pd.Timestamp(end, tz="UTC")
        df = df.loc[mask].copy()
    return df.reset_index(drop=True)


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value
    if isinstance(value, datetime):
        return pd.Timestamp(value)
    text = str(value)
    try:
        dt = parsedate_to_datetime(text)
        return pd.Timestamp(dt)
    except Exception:
        try:
            return pd.Timestamp(text)
        except Exception:
            return None


def _latest_user_input(user_inputs: Any) -> dict[str, Any]:
    if not isinstance(user_inputs, list) or not user_inputs:
        return {}
    valid = [x for x in user_inputs if isinstance(x, dict)]
    if not valid:
        return {}

    def _key(x: dict[str, Any]) -> float:
        ts = _parse_timestamp(x.get("modifiedAt"))
        return ts.timestamp() if ts is not None else 0.0

    return max(valid, key=_key)


def clean_acn_sessions(
    df: pd.DataFrame,
    *,
    site: str = "caltech",
    default_capacity_kwh: float = 60.0,
    p_max_kw: float = 7.0,
) -> pd.DataFrame:
    """清洗 ACN 原始会话, 输出标准化字段."""
    if df.empty:
        return pd.DataFrame()
    work = df.copy()
    tz_name = str(work["timezone"].dropna().iloc[0]) if "timezone" in work and work["timezone"].notna().any() else DEFAULT_SITE_TZ.get(site, "America/Los_Angeles")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz_name = DEFAULT_SITE_TZ.get(site, "America/Los_Angeles")
        tz = ZoneInfo(tz_name)

    rows: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        arrival = _parse_timestamp(row.get("connectionTime"))
        departure = _parse_timestamp(row.get("disconnectTime"))
        if arrival is None or departure is None:
            continue
        if arrival.tzinfo is None:
            arrival = arrival.tz_localize("UTC")
        if departure.tzinfo is None:
            departure = departure.tz_localize("UTC")
        arrival_local = arrival.tz_convert(tz)
        departure_local = departure.tz_convert(tz)
        duration_h = (departure - arrival).total_seconds() / 3600.0
        if duration_h < 0.25 or duration_h > 48.0:
            continue
        energy = row.get("kWhDelivered")
        try:
            energy = float(energy)
        except (TypeError, ValueError):
            continue
        if energy <= 0 or energy > 100.0 or energy > p_max_kw * duration_h * 1.25:
            continue
        user_input = _latest_user_input(row.get("userInputs"))
        requested_departure = _parse_timestamp(user_input.get("requestedDeparture"))
        requested_kwh = user_input.get("kWhRequested")
        try:
            requested_kwh = float(requested_kwh) if requested_kwh is not None else None
        except (TypeError, ValueError):
            requested_kwh = None
        minutes_available = user_input.get("minutesAvailable")
        try:
            minutes_available = float(minutes_available) if minutes_available is not None else None
        except (TypeError, ValueError):
            minutes_available = None
        if requested_departure is not None:
            if requested_departure.tzinfo is None:
                requested_departure = requested_departure.tz_localize("UTC")
            requested_departure = requested_departure.tz_convert(tz)
            if requested_departure < arrival_local:
                requested_departure = None
        rows.append(
            {
                "session_id": str(row.get("sessionID", "")),
                "site": str(row.get("siteID", site)),
                "user_id": str(row.get("userID", "")),
                "arrival": arrival_local,
                "departure": departure_local,
                "duration_h": duration_h,
                "energy_kwh": energy,
                "requested_departure": requested_departure,
                "requested_kwh": requested_kwh,
                "minutes_available": minutes_available,
                "claimed": bool(user_input),
                "timezone": tz_name,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.drop_duplicates(subset=["session_id"], keep="first")
    out = out.sort_values("arrival").reset_index(drop=True)
    out["soc0_synthetic"] = np.nan  # 由车队构造阶段注入
    return out


def build_fleet_from_acn(
    sessions: pd.DataFrame,
    tariff: Tariff,
    *,
    battery: BatteryConfig | None = None,
    n_vehicles: int = 30,
    n_evse: int = 30,
    seed: int = 42,
    date: str | None = None,
    day_start_hour: int = 0,
    participation: float = 0.6,
    bidirectional_share: float = 0.6,
    baseload_share: float = 0.35,
    site_limit_kw: float = 200.0,
    export_limit_kw: float = 100.0,
    demand_noise: float = 0.0,
    p_max_kw: float = 7.0,
) -> FleetDay:
    """从 ACN 清洗会话构造一日车队.

    说明:
    - 到达 SOC 为 synthetic, 独立采样, 不由需求反推.
    - 未申报会话的需求用交付电量作下界, 并在 metadata 中标注截尾风险.
    - 跨夜会话截断到当日 24:00; 这是单日仿真的简化.
    """
    if sessions.empty:
        raise AcnDataError("ACN 会话为空")
    battery = battery or BatteryConfig()
    rng = np.random.default_rng(seed)
    work = sessions.copy()
    work["local_date"] = work["arrival"].dt.date.astype(str)
    if date is None:
        counts = work.groupby("local_date").size().sort_values(ascending=False)
        if counts.empty:
            raise AcnDataError("没有可用日期")
        date = str(counts.index[0])
    day = work[work["local_date"] == date].copy()
    if day.empty:
        raise AcnDataError(f"日期 {date} 没有 ACN 会话")
    if len(day) > n_vehicles:
        day = day.sample(n=n_vehicles, random_state=seed).sort_values("arrival")

    def _step(ts: pd.Timestamp) -> int:
        minutes = (ts.hour - day_start_hour) * 60 + ts.minute
        return int(minutes // 15)

    vehicles: list[Vehicle] = []
    for idx, row in day.reset_index(drop=True).iterrows():
        arrival = row["arrival"]
        departure = row["departure"]
        arrival_step = max(0, _step(arrival))
        departure_step = _step(departure)
        if departure_step <= arrival_step:
            departure_step = 96
        departure_step = min(96, max(arrival_step + 1, departure_step))
        if arrival_step >= 96:
            continue
        cap = float(np.clip(rng.normal(60.0, 10.0), 40.0, 80.0))
        soc0 = float(
            np.clip(
                rng.beta(2.0, 2.5) * (battery.soc_max - battery.soc_min) + battery.soc_min,
                0.12,
                0.88,
            )
        )
        e0 = soc0 * cap
        stay_h = max(0.25, (departure_step - arrival_step) * 0.25)
        declared_departure = row.get("requested_departure")
        minutes_available = row.get("minutes_available")
        declared_source = "requested_departure"
        if declared_departure is not None and not pd.isna(declared_departure):
            d_decl = _step(declared_departure)
            d_decl = min(96, max(arrival_step + 1, d_decl))
        elif minutes_available is not None and not pd.isna(minutes_available):
            d_decl = min(96, max(arrival_step + 1, arrival_step + int(float(minutes_available) / 15)))
            declared_source = "minutes_available"
        else:
            # 无申报: 用实际离网加晚申报偏差生成声明值, 不直接泄漏实际离网
            bias = int(round(rng.normal(10.0, 15.0) / 15.0))
            d_decl = min(96, max(arrival_step + 1, departure_step + bias))
            declared_source = "synthetic_bias_from_actual"
        available_h = max(0.25, (d_decl - arrival_step) * 0.25)
        requested = row.get("requested_kwh")
        if row.get("claimed") and requested is not None and not pd.isna(requested):
            delta_dc = battery.eta_ch * min(float(requested), p_max_kw * available_h)
            note = "claimed"
        else:
            # 未申报会话: 交付电量是右截尾增量下界, 不是绝对目标
            delta_dc = battery.eta_ch * min(float(row["energy_kwh"]), p_max_kw * stay_h)
            note = "unclaimed_right_censored"
        delta_dc = float(
            min(delta_dc, max(0.0, cap * battery.soc_max - e0), battery.eta_ch * p_max_kw * stay_h)
        )
        e_req_dc = float(min(cap * battery.soc_max, e0 + max(0.0, delta_dc)))
        if demand_noise > 0:
            delta_actual = max(0.0, delta_dc * (1.0 + rng.normal(0.0, demand_noise)))
            e_req_actual = float(min(cap * battery.soc_max, e0 + delta_actual))
        else:
            e_req_actual = e_req_dc
        willing = bool(rng.random() < participation)
        bidirectional = bool(willing and rng.random() < bidirectional_share)
        vehicles.append(
            Vehicle(
                vehicle_id=f"ACN-{idx + 1:04d}",
                arrival_step=arrival_step,
                departure_declared_step=d_decl,
                departure_actual_step=departure_step,
                e0_kwh=e0,
                e_req_declared_kwh=e_req_dc,
                e_req_actual_kwh=e_req_actual,
                capacity_kwh=cap,
                p_ch_max_kw=p_max_kw,
                p_dis_max_kw=p_max_kw if bidirectional else 0.0,
                willing=willing,
                bidirectional=bidirectional,
                source="acn",
                license="research-only (ACN-Data)",
                note=note,
                meta={
                    "date": date,
                    "session_id": row["session_id"],
                    "declared_departure_source": declared_source,
                },
            )
        )
    if not vehicles:
        raise AcnDataError("没有可构造的 ACN 会话")
    vehicles = enforce_evse_capacity(vehicles, n_evse, steps=96)
    connected = np.zeros((len(vehicles), 96), dtype=bool)
    for i, v in enumerate(vehicles):
        connected[i, v.arrival_step : v.departure_actual_step] = True
    ev_peak = float(
        (connected * np.array([v.p_ch_max_kw for v in vehicles])[:, None]).sum(axis=0).max()
    )
    baseload = default_baseload(ev_peak, steps=96, baseload_share=baseload_share)
    site_limit = max(float(site_limit_kw), float(baseload.max()) * 1.02)
    return FleetDay(
        vehicles=vehicles,
        tariff=tariff,
        baseload_kw=baseload,
        n_evse=n_evse,
        site_limit_kw=site_limit,
        export_limit_kw=export_limit_kw,
        steps=96,
        dt_h=0.25,
        eta_ch=battery.eta_ch,
        metadata={
            "data_source": "ACN-Data",
            "site": str(day["site"].iloc[0]) if "site" in day else "unknown",
            "date": date,
            "license": "research-only; 原始会话不得再分发",
            "soc0_source": "synthetic Beta(2.0,2.5)",
            "demand_source": "claimed kWhRequested / unclaimed kWhDelivered 下界",
            "baseload_source": "synthetic scaled profile",
        },
    )
