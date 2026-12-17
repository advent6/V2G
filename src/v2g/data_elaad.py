"""ElaadNL 4TU 公开充电会话数据.

数据: a.s.r. Utrecht 办公停车场, 55,379 条会话, 2020-08 至 2024-10.
DOI: 10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13.v2
许可: CC BY-NC-SA 4.0, 仅限非商业研究使用; 原始数据不进入仓库.

ElaadNL 不提供用户申报离网时间与期望 SOC. 本模块用实际离网加偏差生成
声明值, 并独立采样到达 SOC; 这些字段均标注 derived/synthetic.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import REPO_ROOT, BatteryConfig
from .data_paths import (
    get_writable_data_dir,
    is_lfs_pointer,
    resolve_elaad_file,
)
from .fleet import FleetDay, Vehicle, default_baseload, enforce_evse_capacity
from .tariff import Tariff

ELAAD_URL = (
    "https://data.4tu.nl/ndownloader/items/"
    "80ef3824-3f5d-4e45-8794-3b8791efbd13/versions/2"
)
DEFAULT_DIR = REPO_ROOT / "data" / "raw" / "elaad"
TZ = "Europe/Amsterdam"


class ElaadDataError(RuntimeError):
    pass


def find_elaad_csv(base_dir: str | Path | None = None) -> Path | None:
    """按多路径规则查找 ElaadNL CSV."""
    return resolve_elaad_file(base_dir)


def _default_download_dir() -> Path:
    env_elaad = os.environ.get("V2G_ELAAD_DIR", "").strip()
    if env_elaad and not Path(env_elaad).is_file():
        return Path(env_elaad)
    env_data = os.environ.get("V2G_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data) / "elaad"
    try:
        DEFAULT_DIR.mkdir(parents=True, exist_ok=True)
        if os.access(DEFAULT_DIR, os.W_OK):
            return DEFAULT_DIR
    except OSError:
        pass
    return get_writable_data_dir() / "elaad"


def download_elaad(dest_dir: str | Path | None = None, timeout: float = 30.0) -> Path:
    """下载并解压 ElaadNL CSV, 返回 CSV 路径 (自动跳过/覆盖 LFS 指针)."""
    directory = Path(dest_dir) if dest_dir is not None else _default_download_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        if dest_dir is not None:
            raise
        directory = get_writable_data_dir() / "elaad"
        directory.mkdir(parents=True, exist_ok=True)
    if dest_dir is None and not os.access(directory, os.W_OK):
        directory = get_writable_data_dir() / "elaad"
        directory.mkdir(parents=True, exist_ok=True)
    existing = [
        p
        for p in sorted(directory.glob("*.csv"))
        if not is_lfs_pointer(p) and p.stat().st_size > 0
    ]
    if existing:
        return existing[0]
    zip_path = directory / "elaad_sessions.zip"
    try:
        req_timeout = (min(5.0, timeout), timeout)
        with requests.get(ELAAD_URL, stream=True, timeout=req_timeout) as resp:
            if resp.status_code >= 400:
                raise ElaadDataError(f"下载失败: HTTP {resp.status_code}")
            with zip_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
    except requests.RequestException as exc:
        raise ElaadDataError(f"下载 ElaadNL 失败: {exc}") from exc
    try:
        with zipfile.ZipFile(zip_path) as zf:
            csv_members = [m for m in zf.infolist() if m.filename.lower().endswith(".csv")]
            if not csv_members:
                raise ElaadDataError("zip 中没有 CSV 文件")
            member = csv_members[0]
            target = directory / Path(member.filename).name
            tmp = target.with_suffix(".csv.tmp")
            with zf.open(member) as src, tmp.open("wb") as dst:
                dst.write(src.read())
            tmp.replace(target)
    except zipfile.BadZipFile as exc:
        raise ElaadDataError(f"下载文件不是有效 zip: {exc}") from exc
    return target


def load_elaad_sessions(path: str | Path) -> pd.DataFrame:
    """读取并清洗 ElaadNL 会话, 时间转为 Europe/Amsterdam 本地时."""
    path = Path(path)
    if not path.exists():
        raise ElaadDataError(f"未找到 ElaadNL 文件: {path}; 请先运行 fetch-elaad")
    if is_lfs_pointer(path):
        raise ElaadDataError(f"检测到 Git LFS 指针文件而非实体 CSV 数据: {path}")
    # 官方文件为分号分隔且带 UTF-8 BOM; 兼容逗号分隔的小样本/测试文件.
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        if df.shape[1] < 3:
            raise ValueError("分号分隔解析列数异常")
    except Exception:
        df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"start_datetime", "end_datetime", "total_energy"}
    missing = required - set(df.columns)
    if missing:
        raise ElaadDataError(f"ElaadNL 缺少字段: {sorted(missing)}")
    work = df.copy()
    work["start"] = pd.to_datetime(work["start_datetime"], errors="coerce")
    work["end"] = pd.to_datetime(work["end_datetime"], errors="coerce")
    work = work.dropna(subset=["start", "end", "total_energy"])
    work = work[work["total_energy"] > 0]
    duration_h = (work["end"] - work["start"]).dt.total_seconds() / 3600.0
    work = work[(duration_h >= 0.25) & (duration_h <= 24.0)].copy()
    work["duration_h"] = duration_h.loc[work.index]
    # 数据文档说明时间为本地时, 无时区列; DST 歧义/缺失时段直接丢弃.
    work["start"] = work["start"].dt.tz_localize(
        TZ, ambiguous="NaT", nonexistent="NaT"
    )
    work["end"] = work["end"].dt.tz_localize(
        TZ, ambiguous="NaT", nonexistent="NaT"
    )
    work = work.dropna(subset=["start", "end"])
    work["arrival"] = work["start"]
    work["departure"] = work["end"]
    work["local_date"] = work["arrival"].dt.date.astype(str)
    work["energy_kwh"] = work["total_energy"].astype(float)
    if "capacity_kwh" in work.columns:
        work["capacity_kwh_clean"] = pd.to_numeric(
            work["capacity_kwh"], errors="coerce"
        )
    else:
        work["capacity_kwh_clean"] = np.nan
    work = work.sort_values("arrival").reset_index(drop=True)
    return work


def build_fleet_from_elaad(
    sessions: pd.DataFrame,
    tariff: Tariff,
    *,
    battery: BatteryConfig | None = None,
    n_vehicles: int = 30,
    n_evse: int = 30,
    seed: int = 42,
    date: str | None = None,
    participation: float = 0.6,
    bidirectional_share: float = 0.6,
    baseload_share: float = 0.35,
    site_limit_kw: float = 300.0,
    export_limit_kw: float = 120.0,
    demand_noise: float = 0.0,
    p_max_kw: float = 7.0,
) -> FleetDay:
    """从 ElaadNL 会话构造一日车队."""
    if sessions.empty:
        raise ElaadDataError("ElaadNL 会话为空")
    battery = battery or BatteryConfig()
    rng = np.random.default_rng(seed)
    work = sessions.copy()
    if date is None:
        counts = work.groupby("local_date").size().sort_values(ascending=False)
        if counts.empty:
            raise ElaadDataError("没有可用日期")
        date = str(counts.index[0])
    day = work[work["local_date"] == date].copy()
    if day.empty:
        raise ElaadDataError(f"日期 {date} 没有 ElaadNL 会话")
    if len(day) > n_vehicles:
        day = day.sample(n=n_vehicles, random_state=seed).sort_values("arrival")

    vehicles: list[Vehicle] = []
    for idx, row in day.reset_index(drop=True).iterrows():
        arrival = row["arrival"]
        departure = row["departure"]
        arrival_step = int((arrival.hour * 60 + arrival.minute) // 15)
        departure_step = int((departure.hour * 60 + departure.minute) // 15)
        if departure_step <= arrival_step:
            departure_step = 96
        departure_step = min(96, max(arrival_step + 1, departure_step))
        if arrival_step >= 96:
            continue
        cap_value = row.get("capacity_kwh_clean")
        cap = (
            float(np.clip(cap_value, 30.0, 120.0))
            if cap_value is not None and not pd.isna(cap_value)
            else float(np.clip(rng.normal(60.0, 10.0), 40.0, 80.0))
        )
        soc0 = float(
            np.clip(
                rng.beta(2.0, 2.5) * (battery.soc_max - battery.soc_min) + battery.soc_min,
                0.12,
                0.88,
            )
        )
        e0 = soc0 * cap
        stay_h = max(0.25, (departure_step - arrival_step) * 0.25)
        # 声明离网由实际离网加晚申报偏差生成; 实际值通常早于声明值.
        bias_steps = int(round(rng.normal(10.0, 15.0) / 15.0))
        d_decl = min(96, max(arrival_step + 1, departure_step + bias_steps))
        # total_energy 是交付 AC 增量(右截尾), 不是绝对目标电量
        delta_dc = battery.eta_ch * min(float(row["energy_kwh"]), p_max_kw * stay_h)
        delta_dc = float(min(delta_dc, max(0.0, cap * battery.soc_max - e0)))
        e_req = float(min(cap * battery.soc_max, e0 + max(0.0, delta_dc)))
        e_req_actual = e_req
        if demand_noise > 0:
            delta_actual = max(0.0, delta_dc * (1.0 + rng.normal(0.0, demand_noise)))
            e_req_actual = float(min(cap * battery.soc_max, e0 + delta_actual))
        willing = bool(rng.random() < participation)
        bidirectional = bool(willing and rng.random() < bidirectional_share)
        vehicles.append(
            Vehicle(
                vehicle_id=f"ELAAD-{idx + 1:04d}",
                arrival_step=arrival_step,
                departure_declared_step=d_decl,
                departure_actual_step=departure_step,
                e0_kwh=e0,
                e_req_declared_kwh=e_req,
                e_req_actual_kwh=e_req_actual,
                capacity_kwh=cap,
                p_ch_max_kw=p_max_kw,
                p_dis_max_kw=p_max_kw if bidirectional else 0.0,
                willing=willing,
                bidirectional=bidirectional,
                source="elaad",
                license="CC BY-NC-SA 4.0 (research only)",
                note="declared departure/SOC derived; capacity partly self-reported",
                meta={"date": date, "evse": row.get("evse_uid")},
            )
        )
    if not vehicles:
        raise ElaadDataError("没有可构造的 ElaadNL 会话")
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
            "data_source": "ElaadNL 4TU",
            "date": date,
            "license": "CC BY-NC-SA 4.0；仅限非商业研究，不再分发原始数据",
            "doi": "10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13.v2",
            "soc0_source": "synthetic Beta(2.0,2.5)",
            "declared_departure_source": "derived actual + bias",
            "baseload_source": "synthetic scaled profile",
        },
    )
