"""V2G 车队多目标优化调度系统 - Streamlit 交互软件.

启动:
    streamlit run app.py

在线模式限制: 车队 <= 60 辆, Pareto <= 8 点, 单次求解 10 s 上限.
更大规模或完整实验请使用 CLI 离线运行.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# 允许未做 editable install 时直接 streamlit run app.py
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from v2g.battery import LambdaCalibration
from v2g.config import BatteryConfig, REPO_ROOT, load_config
from v2g.data_acn import (
    AcnDataError,
    build_fleet_from_acn,
    clean_acn_sessions,
    fetch_acn_sessions,
)
from v2g.data_elaad import (
    ElaadDataError,
    build_fleet_from_elaad,
    download_elaad,
    load_elaad_sessions,
)
from v2g.data_beijing import (
    BEIJING_DIR,
    BeijingDataError,
    build_fleet_from_beijing,
    derive_price_profile,
    filter_to_day_window,
    load_orders as load_beijing_orders,
    load_stations as load_beijing_stations,
    station_session_counts,
)
from v2g.fleet import FleetDay, estimate_buffer_steps, generate_synthetic_fleet
from v2g.pareto import ParetoResult, pareto_front
from v2g.simulation import (
    STRATEGY_LABELS,
    SimulationResult,
    calibrate_for_fleet,
    run_strategy_suite,
    suite_summary,
)
from v2g.tariff import list_tariffs, load_tariff

st.set_page_config(
    page_title="V2G 车队调度仿真",
    page_icon="🔌",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CONFIG = load_config()
DATA_DIR = REPO_ROOT / "data" / "raw"
DATE_ANCHOR = datetime(2026, 11, 24)


# ----------------------------------------------------------------------
# 数据与场景
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_tariff_names() -> list[str]:
    return list_tariffs()


@st.cache_data(show_spinner=False)
def cached_elaad(path_str: str, mtime: float) -> pd.DataFrame:
    return load_elaad_sessions(path_str)


@st.cache_data(show_spinner=False)
def cached_beijing_stations() -> pd.DataFrame:
    return load_beijing_stations()


@st.cache_data(show_spinner=False)
def cached_beijing_day(date: str) -> pd.DataFrame:
    return load_beijing_orders(date=date)


def _beijing_available() -> bool:
    return BEIJING_DIR.exists() and bool(list(BEIJING_DIR.glob("orders_*_public.parquet")))


def _elaad_file() -> Path | None:
    files = sorted((DATA_DIR / "elaad").glob("*.csv"))
    return files[0] if files else None


def _acn_cached_file() -> Path | None:
    path = DATA_DIR / "acn_sessions.csv"
    return path if path.exists() else None


def _load_acn_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("arrival", "departure", "requested_departure"):
        if col in df.columns:
            # 先统一到 UTC, 避免跨夏令时混合偏移导致 pandas 报错
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    if "timezone" in df.columns and df["timezone"].notna().any():
        tz = str(df["timezone"].dropna().iloc[0])
        for col in ("arrival", "departure", "requested_departure"):
            if col in df.columns:
                try:
                    df[col] = df[col].dt.tz_convert(tz)
                except Exception:
                    pass
    if "local_date" not in df.columns and "arrival" in df.columns:
        df["local_date"] = df["arrival"].dt.date.astype(str)
    return df


def _make_fleet(
    source: str,
    tariff: Any,
    battery: Any,
    *,
    n_vehicles: int,
    seed: int,
    participation: float,
    bidirectional: float,
    elaad_date: str | None,
    acn_date: str | None,
) -> tuple[FleetDay, str]:
    if source == "synthetic":
        fleet = generate_synthetic_fleet(
            n_vehicles=n_vehicles,
            n_evse=n_vehicles,
            seed=seed,
            participation=participation,
            bidirectional_share=bidirectional,
            tariff=tariff,
            battery=battery,
        )
        return fleet, "合成车队（中国通勤场景）"
    if source == "elaad":
        path = _elaad_file()
        if path is None:
            raise ElaadDataError("尚未下载 ElaadNL 数据")
        sessions = cached_elaad(str(path), path.stat().st_mtime)
        fleet = build_fleet_from_elaad(
            sessions,
            tariff,
            battery=battery,
            n_vehicles=min(n_vehicles, 60),
            n_evse=min(n_vehicles, 60),
            seed=seed,
            date=elaad_date,
            participation=participation,
            bidirectional_share=bidirectional,
        )
        return fleet, "ElaadNL 公开真实会话（声明离网与到达 SOC 为派生/合成）"
    if source == "acn":
        path = _acn_cached_file()
        if path is None:
            raise AcnDataError("尚未获取 ACN 数据；请设置 ACN_TOKEN 后拉取，或使用 CLI fetch-acn")
        sessions = _load_acn_csv(path)
        fleet = build_fleet_from_acn(
            sessions,
            tariff,
            battery=battery,
            n_vehicles=min(n_vehicles, 60),
            n_evse=min(n_vehicles, 60),
            seed=seed,
            date=acn_date,
            participation=participation,
            bidirectional_share=bidirectional,
        )
        return fleet, "ACN-Data 真实会话（到达 SOC 为合成）"
    raise ValueError(f"未知数据源：{source}")


def _calibration_fleet(
    source: str,
    fleet: FleetDay,
    *,
    n_vehicles: int,
    seed: int,
    participation: float,
    bidirectional: float,
    tariff: Any,
    battery: Any,
) -> FleetDay:
    if source == "synthetic":
        return generate_synthetic_fleet(
            n_vehicles=n_vehicles,
            n_evse=n_vehicles,
            seed=seed + 1000,
            participation=participation,
            bidirectional_share=bidirectional,
            tariff=tariff,
            battery=battery,
        )
    # 真实数据没有独立的训练/校准切分时, 使用同一车队做样本内标定并明确标注.
    return fleet


# ----------------------------------------------------------------------
# 图表
# ----------------------------------------------------------------------
def _time_index(steps: int, dt_h: float = 0.25, start_hour: int = 0) -> pd.DatetimeIndex:
    anchor = DATE_ANCHOR + pd.Timedelta(hours=int(start_hour))
    return pd.date_range(anchor, periods=steps, freq=f"{int(dt_h * 60)}min")


def _dispatch_figure(result: SimulationResult) -> go.Figure:
    df = result.steps
    x = _time_index(len(df), start_hour=int(result.metadata.get("day_start_hour", 0)))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=x, y=df["基础负荷 kW"], name="基础负荷", line=dict(color="#94a3b8", width=1.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=x, y=df["站点净负荷 kW"], name="站点净负荷", line=dict(color="#0f766e", width=2.4)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=x, y=df["EV 充电 kW"], name="EV 充电", marker_color="#2563eb", opacity=0.55),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=x, y=-df["EV 放电 kW"], name="EV 放电", marker_color="#dc2626", opacity=0.55),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["充电价 元/kWh"],
            name="充电价",
            line=dict(color="#f59e0b", width=1.4, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["放电价 元/kWh"],
            name="放电价",
            line=dict(color="#7c3aed", width=1.4, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        height=460,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        barmode="relative",
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="功率 kW", secondary_y=False)
    fig.update_yaxes(title_text="电价 元/kWh", secondary_y=True)
    return fig


def _soc_heatmap(result: SimulationResult, fleet: FleetDay) -> go.Figure:
    n = len(result.vehicle_ids)
    caps = np.array([v.capacity_kwh for v in fleet.vehicles])[:n]
    soc_pct = result.soc_kwh[:, : fleet.steps] / np.maximum(caps[:, None], 1e-9) * 100
    fig = go.Figure(
        data=go.Heatmap(
            z=soc_pct,
            x=_time_index(fleet.steps, start_hour=int(fleet.metadata.get("day_start_hour", 0))),
            y=result.vehicle_ids,
            colorscale="Teal",
            zmin=0,
            zmax=100,
            colorbar=dict(title="SOC %"),
        )
    )
    fig.update_layout(
        height=max(280, 18 * n + 120),
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _vehicle_figure(result: SimulationResult, fleet: FleetDay, vid: str, battery: BatteryConfig) -> go.Figure:
    idx = result.vehicle_ids.index(vid)
    vehicle = next(v for v in fleet.vehicles if v.vehicle_id == vid)
    cap = vehicle.capacity_kwh
    soc = result.soc_kwh[idx] / cap * 100
    start_hour = int(fleet.metadata.get("day_start_hour", 0))
    x = _time_index(fleet.steps + 1, start_hour=start_hour)
    t = _time_index(fleet.steps, start_hour=start_hour)
    # 可达性包络: 从当前时刻到声明离网, 以最大功率充电可补回目标
    envelope = []
    for step in range(fleet.steps + 1):
        left = max(0.0, (vehicle.departure_declared_step - step) * fleet.dt_h)
        lower = max(
            battery.soc_min,
            vehicle.soc_req_declared - battery.eta_ch * vehicle.p_ch_max_kw * left / cap,
        )
        envelope.append(lower * 100)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("SOC 与目标", "充放电功率"),
    )
    fig.add_trace(go.Scatter(x=x, y=soc, name="SOC", line=dict(color="#0f766e", width=2)), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=x, y=envelope, name="可达性下限", line=dict(color="#f97316", width=1.2, dash="dash")),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=vehicle.soc_req_declared * 100,
        line_dash="dot",
        line_color="#dc2626",
        annotation_text="期望 SOC",
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=t, y=result.p_ch_kw[idx], name="充电", marker_color="#2563eb", opacity=0.6),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=t, y=-result.p_dis_kw[idx], name="放电", marker_color="#dc2626", opacity=0.6),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="SOC %", row=1, col=1)
    fig.update_yaxes(title_text="功率 kW", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    return fig


def _pareto_figure(result: ParetoResult) -> go.Figure:
    df = result.points
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["f1_cny"],
            y=df["f2_cny"],
            mode="markers+text",
            text=[f"#{int(i)}" for i in df["point_id"]],
            textposition="top center",
            marker=dict(size=11, color="#0f766e"),
            name="非支配解",
        )
    )
    if result.knee_index is not None:
        row = df.loc[result.knee_index]
        fig.add_trace(
            go.Scatter(
                x=[row["f1_cny"]],
                y=[row["f2_cny"]],
                mode="markers",
                marker=dict(size=18, color="#f59e0b", symbol="star"),
                name="膝点",
            )
        )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="运行净成本 f1 元/日",
        yaxis_title="电池退化成本 f2 元/日",
    )
    return fig


def _kpi(result: SimulationResult) -> None:
    m = result.metrics
    cols = st.columns(6)
    cols[0].metric("车队净成本（含退化、缺口、越限与调峰）", f"{m.get('ev_net_cost_with_peak_cny', 0):.1f} 元/日")
    cols[1].metric("相对 V1G 总增量", f"{m.get('net_benefit_vs_v1g_total_cny', 0):+.1f} 元/日")
    cols[2].metric("峰值削减", f"{m.get('peak_reduction_vs_uncontrolled_pct', 0):.1f} %")
    cols[3].metric("SOC 达标率", f"{m.get('soc_satisfaction_rate', 0) * 100:.1f} %")
    cols[4].metric("调峰结算", f"{m.get('peak_incentive_revenue_cny', 0):+.1f} 元/日")
    cols[5].metric("求解时间", f"{m.get('solve_time_s', 0):.1f} s")


def _provenance_table(fleet: FleetDay, result: SimulationResult | None = None) -> pd.DataFrame:
    prov = fleet.provenance()
    rows = [{"项目": k, "取值/说明": str(v)} for k, v in prov.items()]
    if result is not None:
        rows.extend(
            [
                {"项目": "策略", "取值/说明": result.label},
                {"项目": "鲁棒离网缓冲", "取值/说明": f"{result.metrics.get('buffer_steps')} 步"},
                {"项目": "退化成本 lambda", "取值/说明": f"{result.metrics.get('lambda_thr', 0):.4f} 元/kWh 吞吐"},
                {"项目": "调峰容量结算", "取值/说明": f"{result.metrics.get('peak_incentive_cny_per_kw_day', 0):.2f} 元/kW/日（合成情景）"},
                {"项目": "MIP gap（实际最大）", "取值/说明": f"{result.metrics.get('mip_gap_max', 0):.4f}"},
            ]
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 运行
# ----------------------------------------------------------------------
def _run_scenario(
    *,
    source: str,
    tariff_name: str,
    n_vehicles: int,
    seed: int,
    participation: float,
    bidirectional: float,
    coverage: float,
    chemistry: str,
    strategy: str,
    mpc_enabled: bool,
    peak_incentive: float,
    elaad_date: str | None,
    acn_date: str | None,
    beijing_date: str | None,
    beijing_station: str | None,
    beijing_ac_only: bool,
) -> dict[str, Any]:
    battery = APP_CONFIG.battery.with_chemistry(chemistry)
    opt_config = APP_CONFIG.optimization.model_copy(
        update={"peak_incentive_cny_per_kw_day": float(peak_incentive)}
    )
    tariff_info = None
    if source == "beijing":
        if not beijing_date or not beijing_station:
            raise ValueError("北京数据源需要选择日期与站点")
        day_orders = cached_beijing_day(beijing_date)
        window = filter_to_day_window(day_orders, beijing_date, day_start_hour=8)
        stations = cached_beijing_stations()
        station_rows = stations[stations["station_id"] == beijing_station]
        if station_rows.empty:
            raise ValueError(f"站点不存在：{beijing_station}")
        station_row = station_rows.iloc[0]
        sub = window[window["station_id"] == beijing_station]
        if beijing_ac_only:
            sub = sub[sub["equipment_classification"] == "交流设备"]
        tariff, tariff_info = derive_price_profile(
            day_orders, day_start_hour=8, feedin_ratio=0.5
        )
        fleet = build_fleet_from_beijing(
            sub,
            station_row,
            tariff,
            date=beijing_date,
            battery=battery,
            n_vehicles=n_vehicles,
            seed=seed,
            participation=participation,
            bidirectional_share=bidirectional,
            ac_only=beijing_ac_only,
            day_start_hour=8,
        )
        source_label = f"北京公共充电 {beijing_station} / {beijing_date}"
    else:
        tariff = load_tariff(tariff_name)
        fleet, source_label = _make_fleet(
            source,
            tariff,
            battery,
            n_vehicles=n_vehicles,
            seed=seed,
            participation=participation,
            bidirectional=bidirectional,
            elaad_date=elaad_date,
            acn_date=acn_date,
        )
    cal_fleet = _calibration_fleet(
        source,
        fleet,
        n_vehicles=n_vehicles,
        seed=seed,
        participation=participation,
        bidirectional=bidirectional,
        tariff=tariff,
        battery=battery,
    )
    alpha_risk = 1.0 - float(coverage)
    buffer_steps = estimate_buffer_steps(cal_fleet, alpha=alpha_risk)
    calibration, _ = calibrate_for_fleet(
        cal_fleet, battery, opt_config, buffer_steps=buffer_steps
    )
    strategies = ["uncontrolled", "v1g"]
    if strategy not in strategies:
        strategies.append(strategy)
    if strategy == "robust" and "deterministic" not in strategies:
        strategies.append("deterministic")
    results = run_strategy_suite(
        fleet,
        battery,
        opt_config,
        strategies=tuple(strategies),
        buffer_steps=buffer_steps,
        lambda_calibration=calibration,
        mpc_enabled=mpc_enabled,
        replan_steps=APP_CONFIG.time.mpc_replan_steps,
        horizon_steps=APP_CONFIG.time.mpc_horizon_steps,
        day_ahead=False,
    )
    return {
        "fleet": fleet,
        "battery": battery,
        "tariff": tariff,
        "calibration": calibration,
        "opt_config": opt_config,
        "buffer_steps": buffer_steps,
        "results": results,
        "source_label": source_label,
        "tariff_info": tariff_info,
        "params": {
            "source": source,
            "tariff": tariff_name,
            "n_vehicles": n_vehicles,
            "seed": seed,
            "participation": participation,
            "bidirectional": bidirectional,
            "coverage": coverage,
            "alpha_risk": alpha_risk,
            "chemistry": chemistry,
            "peak_incentive": peak_incentive,
            "strategy": strategy,
            "mpc": mpc_enabled,
            "beijing_date": beijing_date,
            "beijing_station": beijing_station,
            "beijing_ac_only": beijing_ac_only,
        },
    }


def _ensure_default_run() -> dict[str, Any]:
    if "v2g_run" not in st.session_state:
        st.session_state["v2g_run"] = None
    return st.session_state["v2g_run"]


# ----------------------------------------------------------------------
# 页面
# ----------------------------------------------------------------------
def sidebar() -> dict[str, Any]:
    st.sidebar.title("V2G 调度仿真")
    st.sidebar.caption("感知—决策—执行闭环；开源求解器 HiGHS")
    source = st.sidebar.selectbox(
        "数据源",
        ["synthetic", "elaad", "acn", "beijing"],
        format_func=lambda x: {
            "synthetic": "合成车队（默认，离线）",
            "elaad": "ElaadNL 公开真实数据",
            "acn": "ACN-Data（需 Token）",
            "beijing": "北京公共充电订单",
        }[x],
    )

    elaad_date = None
    acn_date = None
    beijing_date = None
    beijing_station = None
    beijing_ac_only = True
    if source == "elaad":
        path = _elaad_file()
        if path is None:
            st.sidebar.warning("尚未下载 ElaadNL 数据（约 4.7 MB）。")
            if st.sidebar.button("下载 ElaadNL 数据"):
                try:
                    with st.sidebar.spinner("下载并解析……"):
                        download_elaad()
                    st.rerun()
                except ElaadDataError as exc:
                    st.sidebar.error(str(exc))
        else:
            sessions = cached_elaad(str(path), path.stat().st_mtime)
            counts = sessions.groupby("local_date").size().sort_values(ascending=False)
            dates = list(counts.index[:20])
            elaad_date = st.sidebar.selectbox(
                "会话日期",
                dates,
                format_func=lambda d: f"{d}（{int(counts.loc[d])} 条会话）",
            )
            st.sidebar.caption("ElaadNL 为荷兰办公停车场数据；许可 CC BY-NC-SA 4.0。")
    elif source == "acn":
        path = _acn_cached_file()
        token = os.environ.get("ACN_TOKEN", "").strip()
        if path is not None:
            sessions = _load_acn_csv(path)
            dates = (
                sessions.assign(local_date=sessions["arrival"].dt.date.astype(str))
                .groupby("local_date")
                .size()
                .sort_values(ascending=False)
            )
            if len(dates):
                acn_date = st.sidebar.selectbox(
                    "ACN 日期",
                    list(dates.index[:20]),
                    format_func=lambda d: f"{d}（{int(dates.loc[d])} 条会话）",
                )
            st.sidebar.caption("已加载本地 ACN 清洗快照；原始数据仅限研究使用。")
        elif token:
            st.sidebar.success("已检测到 ACN_TOKEN")
            site = st.sidebar.selectbox("站点", ["caltech", "jpl", "office001"])
            if st.sidebar.button("拉取 ACN 会话（前 5 页）"):
                try:
                    with st.sidebar.spinner("拉取 ACN API……"):
                        raw = fetch_acn_sessions(site=site, max_pages=5)
                        clean = clean_acn_sessions(raw, site=site)
                        DATA_DIR.mkdir(parents=True, exist_ok=True)
                        clean.to_csv(DATA_DIR / "acn_sessions.csv", index=False, encoding="utf-8-sig")
                    st.rerun()
                except AcnDataError as exc:
                    st.sidebar.error(str(exc))
        else:
            st.sidebar.info(
                "ACN-Data 需要注册 token。设置环境变量 ACN_TOKEN 后刷新，"
                "或先运行：python -m v2g.cli fetch-acn --site caltech"
            )
    elif source == "beijing":
        if not _beijing_available():
            st.sidebar.error(
                "未找到北京数据；请把 orders_*.parquet 与 stations_public.parquet "
                "放入 data/raw/other/beijing_public_charging/"
            )
        else:
            beijing_date = st.sidebar.selectbox(
                "北京日期",
                ["2025-01-15", "2025-01-16", "2025-07-15", "2025-07-16"],
            )
            beijing_ac_only = st.sidebar.checkbox("仅交流桩（可 V2G）", value=True)
            try:
                day_orders = cached_beijing_day(beijing_date)
                window = filter_to_day_window(day_orders, beijing_date, day_start_hour=8)
                stations = cached_beijing_stations()
                counts = station_session_counts(
                    window, stations, ac_only=beijing_ac_only, min_sessions=5
                )
                if counts.empty:
                    st.sidebar.warning("该日期在 08:00—次日 08:00 窗口内没有可用站点。")
                else:
                    options = counts.head(30)["station_id"].tolist()
                    labels = {
                        str(r["station_id"]): (
                            f"{r['station_id']} | {r.get('construction_site', '')} | "
                            f"{int(r.get('ac_sessions', 0))} 交流会话；"
                            f"{int(r.get('charging_gun_num', 0))} 枪"
                        )
                        for _, r in counts.head(30).iterrows()
                    }
                    beijing_station = st.sidebar.selectbox(
                        "站点", options, format_func=lambda x: labels.get(str(x), str(x))
                    )
                st.sidebar.caption(
                    "时间轴为 08:00—次日 08:00；充电价由当日订单电费/服务费/电量加权推导，"
                    "放电价为 0.5 倍电价的合成假设。"
                )
            except BeijingDataError as exc:
                st.sidebar.error(str(exc))

    with st.sidebar:
        st.divider()
        n_vehicles = st.slider("车队规模", 5, 40, 30, step=5)
        tariff_names = cached_tariff_names()
        default_tariff = APP_CONFIG.simulation.default_tariff
        default_tariff_index = tariff_names.index(default_tariff) if default_tariff in tariff_names else 0
        tariff_name = st.selectbox("电价场景", tariff_names, index=default_tariff_index)
        chemistry = st.selectbox("电池化学", ["LFP", "NMC"])
        participation = st.slider("用户参与率", 0.2, 1.0, 0.6, step=0.1)
        bidirectional = st.slider("双向桩比例", 0.0, 1.0, 0.6, step=0.1)
        coverage = st.slider("离网覆盖率 1-alpha", 0.80, 0.99, 0.90, step=0.01)
        peak_incentive = st.slider(
            "调峰容量结算 元/kW/日", 0.0, 5.0, 0.0, step=0.5,
            help="合成调峰容量补偿情景，默认 0；用于体现调峰收益，不是真实市场报价",
        )
        strategy_options = ["robust", "deterministic", "no_degradation"]
        default_strategy = APP_CONFIG.simulation.default_strategy
        strategy_index = strategy_options.index(default_strategy) if default_strategy in strategy_options else 0
        strategy = st.selectbox(
            "调度策略",
            strategy_options,
            index=strategy_index,
            format_func=lambda x: STRATEGY_LABELS[x],
        )
        mpc_enabled = st.checkbox("启用滚动 MPC", value=APP_CONFIG.simulation.mpc_enabled)
        seed = st.number_input("随机种子", min_value=0, max_value=99999, value=42, step=1)
        st.caption("在线建议 40 辆以内；单次求解 10 s。完整实验请用 CLI 离线运行。")
        run = st.button("运行仿真", type="primary", width="stretch")
    return {
        "source": source,
        "elaad_date": elaad_date,
        "acn_date": acn_date,
        "beijing_date": beijing_date,
        "beijing_station": beijing_station,
        "beijing_ac_only": beijing_ac_only,
        "n_vehicles": n_vehicles,
        "tariff": tariff_name,
        "chemistry": chemistry,
        "participation": participation,
        "bidirectional": bidirectional,
        "coverage": coverage,
        "peak_incentive": peak_incentive,
        "strategy": strategy,
        "mpc": mpc_enabled,
        "seed": int(seed),
        "run": run,
    }


def main() -> None:
    params = sidebar()
    run_data = _ensure_default_run()

    if params["run"]:
        try:
            with st.spinner("构建车队，标定退化成本并运行策略……"):
                run_data = _run_scenario(
                    source=params["source"],
                    tariff_name=params["tariff"],
                    n_vehicles=params["n_vehicles"],
                    seed=params["seed"],
                    participation=params["participation"],
                    bidirectional=params["bidirectional"],
                    coverage=params["coverage"],
                    chemistry=params["chemistry"],
                    strategy=params["strategy"],
                    mpc_enabled=params["mpc"],
                    peak_incentive=params["peak_incentive"],
                    elaad_date=params["elaad_date"],
                    acn_date=params["acn_date"],
                    beijing_date=params["beijing_date"],
                    beijing_station=params["beijing_station"],
                    beijing_ac_only=params["beijing_ac_only"],
                )
                st.session_state["v2g_run"] = run_data
                st.session_state.pop("v2g_pareto", None)
        except Exception as exc:  # pragma: no cover - UI 保护
            st.error(f"运行失败：{exc}")

    st.title("兼顾电池健康与用户意愿的 V2G 车队多目标优化调度系统")
    st.caption(
        "车机智能体上报离网时间与期望 SOC → MILP 决策充放电功率 → 闭环执行与结算。"
        "目标：电网调峰/套利收益最大化，电池折旧最小化。"
    )

    tab_overview, tab_scenario, tab_dispatch, tab_vehicle, tab_pareto, tab_data = st.tabs(
        ["总览", "场景与电价", "调度结果", "单车分析", "Pareto 前沿", "数据与假设"]
    )

    if run_data is None:
        with tab_overview:
            st.info("在左侧选择数据源与场景参数，然后点击「运行仿真」。")
            st.markdown(
                """
                **快速开始**
                1. 保持默认「合成车队」，选择电价「gd_2026」，点击运行。
                2. 在「调度结果」查看站点净负荷、充放电与电价。
                3. 在「单车分析」查看 SOC 包络与用户目标。
                4. 在「Pareto 前沿」计算收益—退化权衡。
                """
            )
        with tab_data:
            st.subheader("数据与许可")
            st.markdown(
                """
                - **ACN-Data**：仅限教育/研究用途，需注册 token；原始会话不再分发。
                - **ElaadNL**：CC BY-NC-SA 4.0，仅限非商业研究。
                - **合成车队**：本项目生成，用于离线演示与方法验证。
                - 到达 SOC、基础负荷、部分用户意愿为合成/派生字段，所有图表均标注。
                """
            )
        return

    fleet: FleetDay = run_data["fleet"]
    results: dict[str, SimulationResult] = run_data["results"]
    calibration: LambdaCalibration = run_data["calibration"]
    battery = run_data["battery"]
    source_label = run_data["source_label"]

    # 默认展示策略: 优先用户选择, 否则 robust
    default_strategy = run_data["params"]["strategy"]
    if default_strategy not in results:
        default_strategy = "robust" if "robust" in results else next(iter(results))

    with tab_overview:
        st.subheader("关键指标")
        _kpi(results[default_strategy])
        st.caption(
            f"数据源：{source_label}；电价：{run_data['tariff'].name}；"
            f"车辆：{len(fleet.vehicles)} 辆；策略：{results[default_strategy].label}"
        )
        st.plotly_chart(_dispatch_figure(results[default_strategy]), width="stretch", key="overview_dispatch")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**场景溯源**")
            st.dataframe(_provenance_table(fleet, results[default_strategy]), width="stretch", hide_index=True, key="overview_provenance")
        with col2:
            st.markdown("**标定信息**")
            st.write(
                f"- DoD 中位数：{calibration.dod_median:.3f}"
                if calibration.dod_median is not None
                else "- DoD 中位数：无有效循环"
            )
            st.write(f"- lambda：{calibration.lambda_thr:.4f} 元/kWh 吞吐")
            st.write(f"- 参考 lambda：{calibration.reference_lambda_thr:.4f} 元/kWh 吞吐")
            st.write(f"- 比值：{calibration.ratio:.2f}")
            st.write(f"- 鲁棒离网缓冲：{run_data['buffer_steps']} 步（{run_data['buffer_steps'] * 15} 分钟）")
            if calibration.note:
                st.caption(calibration.note)
            if run_data["params"]["source"] != "synthetic":
                st.caption("真实数据当前使用同一车队做样本内标定；正式结论需按日期/用户切分训练与测试。")

    with tab_scenario:
        st.subheader("电价场景")
        tariff = run_data["tariff"]
        tariff_info = run_data.get("tariff_info") or {}
        start_hour = int(tariff_info.get("day_start_hour", 0))
        st.write(f"来源：{tariff.source}")
        st.write(f"有效期：{tariff.valid_to}；备注：{tariff.note}")
        if tariff_info:
            st.caption(
                f"北京订单推导：{tariff_info.get('rows_used', 0)} 条订单，"
                f"{tariff_info.get('kwh_used', 0):.0f} kWh，"
                f"平均充电价 {tariff_info.get('avg_charge_cny_per_kwh', 0):.3f} 元/kWh；"
                f"放电价 = {tariff_info.get('feedin_ratio', 0):.2f} × 电价（合成）；"
                f"{tariff_info.get('hours_filled', 0)} 个小时用插值补齐。"
            )
        price_df = pd.DataFrame(tariff.table(start_hour=start_hour))
        st.dataframe(price_df, width="stretch", hide_index=True, key="scenario_price_table")
        fig = go.Figure()
        hours = [(h + start_hour) % 24 for h in range(24)]
        fig.add_trace(
            go.Scatter(
                x=hours,
                y=tariff.charge_price_24,
                name="充电价",
                line=dict(color="#2563eb", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=hours,
                y=tariff.feedin_price_24,
                name="放电价",
                line=dict(color="#dc2626", width=2),
            )
        )
        fig.update_layout(
            height=320,
            xaxis_title="小时（相对班次起点）",
            yaxis_title="元/kWh",
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig, width="stretch", key="scenario_price_chart")
        st.markdown("**多目标设置**")
        st.write(
            "仿真策略使用 f1 + f2 的单目标加权；Pareto 页使用 ε-约束扫描收益与退化成本。"
            "物理削峰与套利收益分开报告，不把未签约的调峰容量价值计入收益。"
        )
        st.markdown("**参数表**")
        st.dataframe(pd.DataFrame(battery.table()), width="stretch", hide_index=True, key="scenario_battery_table")

    with tab_dispatch:
        st.subheader("策略对比")
        summary = suite_summary(results)
        st.dataframe(summary, width="stretch", hide_index=True, key="dispatch_summary_table")
        selected = st.selectbox(
            "查看策略",
            list(results.keys()),
            format_func=lambda x: STRATEGY_LABELS.get(x, x),
            index=list(results.keys()).index(default_strategy),
            key="dispatch_strategy",
        )
        result = results[selected]
        _kpi(result)
        st.plotly_chart(_dispatch_figure(result), width="stretch", key="dispatch_main_chart")
        st.markdown("**车队 SOC 热力图**")
        st.plotly_chart(_soc_heatmap(result, fleet), width="stretch", key="dispatch_soc_heatmap")
        with st.expander("逐时明细"):
            st.dataframe(result.steps, width="stretch", hide_index=True, key="dispatch_steps_table")
        with st.expander("车辆明细"):
            st.dataframe(result.vehicles, width="stretch", hide_index=True, key="dispatch_vehicles_table")

    with tab_vehicle:
        st.subheader("单车 SOC 与功率")
        selected = st.selectbox(
            "查看策略",
            list(results.keys()),
            format_func=lambda x: STRATEGY_LABELS.get(x, x),
            index=list(results.keys()).index(default_strategy),
            key="vehicle_strategy",
        )
        result = results[selected]
        vid = st.selectbox("车辆", result.vehicle_ids, key="vehicle_id")
        st.plotly_chart(_vehicle_figure(result, fleet, vid, battery), width="stretch", key="vehicle_chart")
        row = result.vehicles[result.vehicles["车辆"] == vid].iloc[0]
        cols = st.columns(5)
        cols[0].metric("最终 SOC", f"{row['最终 SOC'] * 100:.1f} %")
        cols[1].metric("缺口", f"{row['缺口 kWh']:.2f} kWh")
        cols[2].metric("充电量", f"{row['充电量 kWh']:.2f} kWh")
        cols[3].metric("放电量", f"{row['放电量 kWh']:.2f} kWh")
        cols[4].metric("退化成本", f"{row['退化成本 元']:.2f} 元")

    with tab_pareto:
        st.subheader("收益—电池健康 Pareto 前沿")
        st.caption(
            "ε-约束：在退化成本的 ideal 到 nadir 之间扫描，最小化运行净成本。"
            "所有点共享同一车队实例与同一 lambda。"
            "Pareto 固定使用当前运行的鲁棒缓冲与校准 lambda；切换上方调度策略不会改变 Pareto 口径。"
        )
        n_points = st.slider("Pareto 点数", 4, 8, 6, key="pareto_points_slider")
        if st.button("计算 Pareto 前沿", type="primary"):
            try:
                with st.spinner("求解 payoff table 与 ε-约束……"):
                    pr = pareto_front(
                        fleet,
                        battery,
                        run_data["opt_config"],
                        buffer_steps=run_data["buffer_steps"],
                        lambda_calibration=calibration,
                        points=n_points,
                        methods=("epsilon",),
                    )
                    st.session_state["v2g_pareto"] = pr
            except Exception as exc:  # pragma: no cover - UI 保护
                st.error(f"Pareto 计算失败：{exc}")
        pr = st.session_state.get("v2g_pareto")
        if pr is not None and not pr.points.empty:
            st.plotly_chart(_pareto_figure(pr), width="stretch", key="pareto_chart")
            st.dataframe(
                pr.points[
                    [
                        "point_id",
                        "method",
                        "f1_cny",
                        "f1_with_planned_shortfall_cny",
                        "f2_cny",
                        "efc_total",
                        "peak_import_kw",
                        "shortfall_kwh",
                        "shortfall_penalty_cny",
                        "mip_gap",
                    ]
                ],
                width="stretch",
                hide_index=True,
                key="pareto_points_table",
            )
            point_id = st.selectbox("选择 Pareto 点", list(pr.points["point_id"].astype(int)), key="pareto_point")
            row = pr.points[pr.points["point_id"] == point_id].iloc[0]
            cols = st.columns(4)
            cols[0].metric("运行净成本", f"{row['f1_cny']:.1f} 元/日")
            cols[1].metric("退化成本", f"{row['f2_cny']:.1f} 元/日")
            cols[2].metric("EFC", f"{row['efc_total']:.2f}")
            cols[3].metric("峰值", f"{row['peak_import_kw']:.1f} kW")
            st.caption(
                "Pareto 点是日前全时域静态解，用于展示权衡；闭环执行结果见「调度结果」。"
            )
        else:
            st.info("点击上方按钮计算 Pareto 前沿。30 辆车约需 5-10 s。")

    with tab_data:
        st.subheader("数据溯源与许可")
        st.dataframe(_provenance_table(fleet), width="stretch", hide_index=True, key="data_provenance_table")
        st.markdown("**字段真实性**")
        st.markdown(
            """
            | 字段 | 来源 | 说明 |
            |---|---|---|
            | 到达/离开时间 | 真实/派生 | ACN 或 ElaadNL 会话；无申报时用实际离开 |
            | 期望 SOC | 真实/派生/合成 | ACN kWhRequested；ElaadNL 由交付电量派生 |
            | 到达 SOC | 合成 | Beta（2.0，2.5）截断，ACN/ElaadNL 均无该字段 |
            | 电池容量 | 合成/部分真实 | ElaadNL capacity_kwh 仅 6.9% 非空 |
            | 参与意愿/双向桩 | 合成 | Bernoulli，需外部问卷或示范数据校准 |
            | 基础负荷 | 合成 | 缺少建筑负荷数据，按比例缩放 |
            | 电价 | 真实/近似/推导 | 广东 2026 公告；江苏为近似；美国为合成；北京为订单加权推导 |
            | 北京公共充电 | 真实 | 订单到达/离开/电量/费用；到达 SOC、容量、意愿为合成；许可条款待补充 |
            """
        )
        st.markdown("**局限与边界**")
        st.markdown(
            """
            - 离网时间不确定性用分位数鲁棒处理；需求偏差默认关闭，可在合成数据中开启。
            - 退化成本采用 DoD 感知的线性吞吐代理，评估层雨流校核；不预测绝对 SOH。
            - 调峰收益按电费与反送结算；未计入未签约的容量/辅助服务收益。
            - 合成站点变压器容量为情景假设，不是真实设备参数。
            """
        )
        if results:
            selected = st.selectbox(
                "导出策略",
                list(results.keys()),
                format_func=lambda x: STRATEGY_LABELS.get(x, x),
                key="export_strategy",
            )
            result = results[selected]
            c1, c2, c3 = st.columns(3)
            c1.download_button(
                "下载逐时结果 CSV",
                result.steps.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"dispatch_{selected}.csv",
                mime="text/csv",
                width="stretch",
            )
            c2.download_button(
                "下载车辆结果 CSV",
                result.vehicles.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"vehicles_{selected}.csv",
                mime="text/csv",
                width="stretch",
            )
            c3.download_button(
                "下载策略汇总 CSV",
                suite_summary(results).to_csv(index=False).encode("utf-8-sig"),
                file_name="strategy_summary.csv",
                mime="text/csv",
                width="stretch",
            )


main()
