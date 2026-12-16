"""V2G 车队多目标优化调度系统 - Streamlit 交互软件.

启动:
    streamlit run app.py

在线模式限制: 车队 <= 40 辆, Pareto <= 8 点, 单次求解 10 s 上限.
更大规模或完整实验请使用 CLI 离线运行.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# 允许未做 editable install 时直接 streamlit run app.py
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from v2g.battery import LambdaCalibration
from v2g.config import REPO_ROOT, load_config, reload_config_with_overrides
from v2g.data_acn import (
    AcnDataError,
    build_fleet_from_acn,
    clean_acn_sessions,
    fetch_acn_sessions,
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
from v2g.data_elaad import (
    ElaadDataError,
    build_fleet_from_elaad,
    download_elaad,
    load_elaad_sessions,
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
from v2g.tariff import list_tariffs, load_tariff, price_spread
from v2g.ui_charts import (
    battery_profile_figure,
    cost_breakdown_figure,
    dispatch_figure,
    format_pareto_table,
    format_suite_summary,
    has_valley_periods,
    pareto_figure,
    pareto_schedule_figure,
    soc_heatmap,
    step_to_clock,
    strategy_load_comparison_figure,
    tariff_figure,
    vehicle_figure,
)

st.set_page_config(
    page_title="V2G 车队多目标优化调度系统",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CONFIG = load_config()
DATA_DIR = REPO_ROOT / "data" / "raw"
BATTERY_PROFILE_PATH = REPO_ROOT / "results" / "battery_profile.json"

TARIFF_DISPLAY_NAMES = {
    "gd_2026": "gd_2026 · 广东珠三角 2026（含 V2G 试点价）",
    "js_2026": "js_2026 · 江苏 2026 近似情景",
    "us_tou_synth": "us_tou_synth · 美国工作场所合成 TOU",
    "flat": "flat · 平价零套利校验",
}

LAMBDA_MODE_LABELS = {
    "dod_aware": "DoD 感知自动标定（推荐）",
    "reference": "参考 80% DoD 固定值",
    "custom": "自定义吞吐单价",
}


# ----------------------------------------------------------------------
# 样式注入
# ----------------------------------------------------------------------
def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* 主容器与留白优化：避开顶部 Streamlit 工具栏 */
        .block-container {
            padding-top: 3.6rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        header[data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.85);
            backdrop-filter: blur(8px);
        }

        /* 顶部 Hero Banner */
        .v2g-hero {
            background: linear-gradient(120deg, #0F766E 0%, #115E59 55%, #134E4A 100%);
            color: #FFFFFF;
            border-radius: 16px;
            padding: 1.35rem 1.7rem 1.25rem 1.7rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(15, 118, 110, 0.16);
            position: relative;
            overflow: hidden;
        }
        .v2g-hero::after {
            content: "";
            position: absolute;
            right: -60px;
            top: -60px;
            width: 240px;
            height: 240px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(94, 234, 212, 0.22) 0%, rgba(94, 234, 212, 0) 70%);
            pointer-events: none;
        }
        .v2g-hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .v2g-hero-sub {
            font-size: 0.90rem;
            color: rgba(240, 253, 250, 0.88);
            margin: 0 0 0.85rem 0;
            line-height: 1.5;
        }
        .v2g-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .v2g-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F0FDFA;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            backdrop-filter: blur(4px);
        }

        /* KPI 卡片美化 */
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F766E;
            border-radius: 12px;
            padding: 0.85rem 1rem 0.8rem 1rem;
            min-height: 112px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 14px rgba(15, 23, 42, 0.08);
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.32rem !important;
            font-weight: 700 !important;
            color: #0F172A !important;
            font-variant-numeric: tabular-nums;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.78rem !important;
        }

        /* 页签栏美化 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: #FFFFFF;
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .stTabs [data-baseweb="tab"] {
            height: 2.4rem;
            border-radius: 8px;
            padding: 0 1rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            background: #F0FDFA !important;
            color: #0F766E !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #0F766E !important;
            height: 2px !important;
        }

        /* 内容卡片与提示条 */
        .v2g-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .v2g-preset-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            align-items: stretch;
            margin-bottom: 0.55rem;
        }
        .v2g-preset-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F766E;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            min-height: 164px;
            height: 100%;
            width: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.07);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .v2g-preset-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 22px rgba(15, 23, 42, 0.12);
        }
        .v2g-preset-teal { border-top-color: #0F766E; }
        .v2g-preset-amber { border-top-color: #D97706; }
        .v2g-preset-blue { border-top-color: #2563EB; }
        .v2g-preset-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.12rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .v2g-badge-teal { background: #CCFBF1; color: #0F766E; }
        .v2g-badge-amber { background: #FEF3C7; color: #B45309; }
        .v2g-badge-blue { background: #DBEAFE; color: #1D4ED8; }
        .v2g-preset-meta {
            margin-top: 0.7rem;
            font-size: 0.76rem;
            color: #64748B;
            font-weight: 500;
        }
        .v2g-section-spacer { height: 0.75rem; }
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
            padding-top: 0.55rem;
            padding-bottom: 0.55rem;
            box-shadow: 0 4px 12px rgba(15, 118, 110, 0.25);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 18px rgba(15, 118, 110, 0.32);
        }
        .v2g-card-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.55rem 0;
        }
        .v2g-stale-banner {
            background: #FFFBEB;
            border: 1px solid #FCD34D;
            border-left: 4px solid #D97706;
            color: #92400E;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            margin-bottom: 0.9rem;
            font-size: 0.86rem;
            font-weight: 500;
        }
        .v2g-step-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            align-items: stretch;
        }
        @media (max-width: 960px) {
            .v2g-step-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        .v2g-step-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            display: flex;
            flex-direction: column;
            height: 100%;
            box-sizing: border-box;
        }
        .v2g-step-num {
            display: inline-block;
            background: #CCFBF1;
            color: #0F766E;
            font-weight: 700;
            font-size: 0.75rem;
            padding: 0.15rem 0.5rem;
            border-radius: 999px;
            margin-bottom: 0.4rem;
        }
        .v2g-step-title {
            font-weight: 700;
            font-size: 0.92rem;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .v2g-step-desc {
            font-size: 0.82rem;
            color: #475569;
            line-height: 1.5;
        }
        .v2g-side-section {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #64748B;
            text-transform: uppercase;
            margin: 0.75rem 0 0.35rem 0;
        }
        .v2g-veh-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.65rem 0.95rem;
            margin: 0.4rem 0 0.75rem 0;
            font-size: 0.84rem;
            color: #334155;
        }
        .v2g-veh-strip span b {
            color: #0F172A;
        }

        /* 侧边栏微调 */
        section[data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
            padding-top: 0.55rem;
            padding-bottom: 0.55rem;
            box-shadow: 0 4px 12px rgba(15, 118, 110, 0.22);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# 数据缓存与场景辅助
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


@st.cache_data(show_spinner=False)
def cached_battery_profile(path_str: str, mtime: float) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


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


def _init_session_defaults() -> None:
    tariff_names = cached_tariff_names()
    default_tariff = (
        APP_CONFIG.simulation.default_tariff
        if APP_CONFIG.simulation.default_tariff in tariff_names
        else tariff_names[0]
    )
    defaults: dict[str, Any] = {
        "cfg_source": "synthetic",
        "cfg_n_vehicles": 30,
        "cfg_tariff": default_tariff,
        "cfg_chemistry": APP_CONFIG.battery.chemistry,
        "cfg_participation": 0.6,
        "cfg_bidirectional": 0.6,
        "cfg_coverage": 0.90,
        "cfg_peak_incentive": 0.0,
        "cfg_strategy": APP_CONFIG.simulation.default_strategy,
        "cfg_mpc": APP_CONFIG.simulation.mpc_enabled,
        "cfg_lambda_mode": APP_CONFIG.battery.lambda_mode,
        "v2g_lambda_custom_saved": 0.15,
        "cfg_lambda_custom": float(st.session_state.get("v2g_lambda_custom_saved", 0.15)),
        "cfg_shortfall_penalty": float(APP_CONFIG.optimization.shortfall_penalty),
        "cfg_include_oracle": False,
        "cfg_seed": 42,
        "v2g_run": None,
        "v2g_pending_run": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(overrides: dict[str, Any]) -> None:
    for k, v in overrides.items():
        st.session_state[k] = v
    st.session_state["v2g_pending_run"] = True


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
            n_vehicles=min(n_vehicles, 40),
            n_evse=min(n_vehicles, 40),
            seed=seed,
            date=elaad_date,
            participation=participation,
            bidirectional_share=bidirectional,
        )
        return fleet, f"ElaadNL 公开真实会话（{elaad_date}）"
    if source == "acn":
        path = _acn_cached_file()
        if path is None:
            raise AcnDataError("尚未获取 ACN 数据；请设置 ACN_TOKEN 后拉取，或使用 CLI fetch-acn")
        sessions = _load_acn_csv(path)
        fleet = build_fleet_from_acn(
            sessions,
            tariff,
            battery=battery,
            n_vehicles=min(n_vehicles, 40),
            n_evse=min(n_vehicles, 40),
            seed=seed,
            date=acn_date,
            participation=participation,
            bidirectional_share=bidirectional,
        )
        return fleet, f"ACN-Data 真实会话（{acn_date}）"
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
    return fleet


# ----------------------------------------------------------------------
# KPI 与表格组件
# ----------------------------------------------------------------------
def _render_hero(run_data: dict[str, Any] | None) -> None:
    if run_data is None:
        pills = [
            "开源求解器 · HiGHS",
            "车网协同 · 滚动闭环调度",
            "兼顾电池健康与防提前离网",
            "支持收益—寿命多目标权衡",
        ]
    else:
        p = run_data["params"]
        fleet: FleetDay = run_data["fleet"]
        pills = [
            f"数据源 · {run_data['source_label']}",
            f"电价 · {run_data['tariff'].name}",
            f"车队 · {len(fleet.vehicles)} 辆 / {p['chemistry']}",
            f"策略 · {STRATEGY_LABELS.get(p['strategy'], p['strategy'])}",
            f"调度模式 · {'滚动重优化' if p['mpc'] else '日前开环'}",
            f"调峰结算 · {p['peak_incentive']:.1f} 元/kW/日",
        ]
    pills_html = "".join(f'<span class="v2g-pill">{text}</span>' for text in pills)
    st.markdown(
        f"""
        <div class="v2g-hero">
            <div class="v2g-hero-title">⚡ 兼顾电池健康与用户意愿的 V2G 车队多目标优化调度系统</div>
            <div class="v2g-hero-sub">
                读取车机上报的用车需求 → 统筹电价套利、电网削峰与电池寿命 → 滚动闭环调度与多维结算
            </div>
            <div class="v2g-pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_cards(result: SimulationResult) -> None:
    m = result.metrics
    total_cost = float(m.get("ev_net_cost_with_peak_cny", 0.0))
    v1g_delta = float(m.get("net_benefit_vs_v1g_total_cny", 0.0))
    b0_delta = float(m.get("net_benefit_vs_uncontrolled_total_cny", 0.0))
    peak_red = float(m.get("peak_reduction_vs_uncontrolled_pct", 0.0))
    peak_kw = float(m.get("peak_import_kw", 0.0))
    sat_pct = float(m.get("soc_satisfaction_rate", 0.0)) * 100.0
    avoidable_sf = float(m.get("avoidable_shortfall_kwh", 0.0))
    deg_cost = float(m.get("degradation_cost_cny", 0.0))
    efc_total = float(m.get("efc_total", 0.0))
    peak_inc_rate = float(m.get("peak_incentive_cny_per_kw_day", 0.0))
    peak_inc_rev = float(m.get("peak_incentive_revenue_cny", 0.0))
    solve_s = float(m.get("solve_time_s", 0.0))
    solve_cnt = int(m.get("solve_count", 0))

    row1 = st.columns(3)
    row1[0].metric(
        "车队总净成本",
        f"{total_cost:.1f} 元/日",
        delta=f"较 B0 省 {b0_delta:+.1f} 元" if result.strategy != "uncontrolled" else "基线参考",
        delta_color="normal" if b0_delta >= 0 else "inverse",
        help="EV 净电费 + 电池退化 + 可避免缺口罚金 + 越限罚金 - 调峰容量结算",
    )
    row1[1].metric(
        "较 V1G 净节省",
        f"{v1g_delta:+.1f} 元/日",
        delta="比单向充电更省" if v1g_delta > 0.05 else ("与单向充电持平" if abs(v1g_delta) <= 0.05 else "比单向充电更贵"),
        delta_color="normal" if v1g_delta >= -0.05 else "inverse",
        help="V1G 总净成本 − 当前策略总净成本（含电费、退化、缺口与调峰）；正值表示比谷时单向充电更省钱，负值表示更贵",
    )
    row1[2].metric(
        "峰值削减率",
        f"{peak_red:+.1f} %",
        delta=f"站点峰值 {peak_kw:.1f} kW",
        delta_color="off",
        help="相对 B0 无序充电站点最大进口功率的削减百分比",
    )
    row2 = st.columns(3)
    row2[0].metric(
        "SOC 达标率",
        f"{sat_pct:.1f} %",
        delta=f"可避免缺口 {avoidable_sf:.1f} kWh",
        delta_color="off" if avoidable_sf <= 1e-6 else "inverse",
        help="实际离网 SOC 满足实际期望需求的比例",
    )
    if peak_inc_rate > 0:
        row2[1].metric(
            "调峰容量结算",
            f"{peak_inc_rev:+.1f} 元/日",
            delta=f"电池退化 {deg_cost:.1f} 元",
            delta_color="off",
            help="合成调峰容量补偿情景（非真实市场报价）",
        )
    else:
        row2[1].metric(
            "电池退化成本",
            f"{deg_cost:.1f} 元/日",
            delta=f"车队总计 {efc_total:.2f} EFC",
            delta_color="off",
            help="事后雨流计数 + 日历老化折算的总电池退化成本",
        )
    row2[2].metric(
        "求解耗时",
        f"{solve_s:.2f} s",
        delta=f"HiGHS 求解 {solve_cnt} 次" if solve_cnt > 0 else "启发式基线",
        delta_color="off",
        help="HiGHS MILP 累计求解时间",
    )


def _format_prov_value(key: str, val: Any) -> str:
    if isinstance(val, float):
        if key in ("site_limit_kw", "export_limit_kw"):
            return f"{val:.1f} kW"
        if key in ("participation", "bidirectional_share", "demand_noise", "baseload_share"):
            return f"{val * 100:.0f}%"
        return f"{val:.4g}"
    if isinstance(val, bool):
        return "是" if val else "否"
    return str(val)


def _render_glossary(key_prefix: str) -> None:
    """术语与符号说明：总览页用通俗语言，公式符号集中放在这里。"""
    with st.expander("📖 核心术语与符号说明", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {"术语/符号": "SOC", "通俗解释": "电池剩余电量百分比", "专业口径": "State of Charge，0–1 小数或百分比"},
                    {"术语/符号": "DoD", "通俗解释": "一次充放电循环的深浅，越深损耗越大", "专业口径": "Depth of Discharge，雨流计数提取循环深度"},
                    {"术语/符号": "λ_thr", "通俗解释": "电池折旧单价（每充放 1 kWh 的损耗成本）", "专业口径": "元/kWh 电池侧吞吐，λ_thr = λ_dis / 2，按 DoD 标定"},
                    {"术语/符号": "1-α", "通俗解释": "防提前离网保障率", "专业口径": "离网时间分位数鲁棒缓冲的覆盖率"},
                    {"术语/符号": "EFC", "通俗解释": "等效满循环次数", "专业口径": "电池侧总吞吐 / (2 × 容量)"},
                    {"术语/符号": "V1G", "通俗解释": "只充电、不放电的谷时智能充电", "专业口径": "单向可控充电基线 (B1)"},
                    {"术语/符号": "V2G", "通俗解释": "车辆可向电网放电", "专业口径": "Vehicle-to-Grid，双向充放电"},
                    {"术语/符号": "MILP / MPC", "通俗解释": "把调度写成数学模型求最优，并随新信息滚动重算", "专业口径": "混合整数线性规划；模型预测控制"},
                    {"术语/符号": "ε-约束 / Pareto", "通俗解释": "在“省钱”和“保护电池”之间找出不再能同时变好的折中方案", "专业口径": "固定 f2 上限、最小化 f1，扫描得到非支配前沿"},
                ]
            ),
            width="stretch",
            hide_index=True,
            key=f"{key_prefix}_glossary_table",
        )


# 溯源表：左列（项目）固定窄宽，右列占满剩余空间
PROVENANCE_COLUMN_CONFIG = {
    "项目": st.column_config.TextColumn("项目", width=70),
    "取值 / 说明": st.column_config.TextColumn("取值 / 说明", width="large"),
}

SUMMARY_COLUMN_CONFIG = {
    "较V1G节省(元)": st.column_config.NumberColumn(
        "较V1G节省(元)",
        format="%+.1f",
        help="V1G 总净成本 − 当前策略总净成本（含电费、退化、缺口与调峰）；正值表示比谷时单向充电更省钱，负值表示更贵",
    ),
}


def _provenance_table(fleet: FleetDay, result: SimulationResult | None = None) -> pd.DataFrame:
    prov = fleet.provenance()
    label_map = {
        "data_source": "数据来源",
        "sources": "数据来源",
        "license": "数据许可",
        "licenses": "数据许可",
        "tariff": "电价方案",
        "tariff_source": "电价来源",
        "n_vehicles": "车辆数量",
        "n_evse": "充电桩数",
        "site_limit_kw": "变压器容量上限",
        "export_limit_kw": "最大反送功率",
        "day_start_hour": "班次起点",
        "arrival_soc": "到达 SOC 口径",
        "baseload": "基础负荷口径",
        "baseload_share": "基础负荷占比",
        "seed": "随机种子",
        "participation": "用户参与率",
        "bidirectional_share": "双向桩比例",
        "demand_noise": "需求偏差噪声",
        "date": "数据日期",
        "station_id": "站点编号",
        "ac_only": "仅交流桩",
        "site": "采样站点",
    }
    rows = [{"项目": label_map.get(k, k), "取值 / 说明": _format_prov_value(k, v)} for k, v in prov.items()]
    if result is not None:
        rows.extend(
            [
                {"项目": "当前展示策略", "取值 / 说明": result.label},
                {"项目": "鲁棒离网缓冲", "取值 / 说明": f"{result.metrics.get('buffer_steps')} 步（{int(result.metrics.get('buffer_steps', 0)) * 15} 分钟）"},
                {"项目": "退化成本 λ_thr", "取值 / 说明": f"{result.metrics.get('lambda_thr', 0):.3f} 元/kWh 吞吐"},
                {"项目": "调峰容量结算", "取值 / 说明": f"{result.metrics.get('peak_incentive_cny_per_kw_day', 0):.2f} 元/kW/日（合成情景）"},
                {"项目": "最大 MIP Gap", "取值 / 说明": f"{result.metrics.get('mip_gap_max', 0) * 100:.2f}%"},
            ]
        )
    return pd.DataFrame(rows)


def _matching_dod_lambda_thr(
    *,
    chemistry: str,
    source: str,
    tariff_name: str,
    n_vehicles: int,
    coverage: float,
    participation: float,
    bidirectional: float,
    seed: int,
    elaad_date: str | None,
    acn_date: str | None,
    beijing_date: str | None,
    beijing_station: str | None,
    beijing_ac_only: bool,
) -> float | None:
    """若当前车队配置与最近一次仿真一致，则返回按其 DoD 中位数标定的吞吐单价。"""
    run_data = st.session_state.get("v2g_run")
    if not run_data:
        return None
    cal: LambdaCalibration | None = run_data.get("calibration")
    p: dict[str, Any] = run_data.get("params") or {}
    if cal is None or cal.dod_median is None:
        return None
    checks = (
        ("source", source),
        ("tariff", tariff_name),
        ("n_vehicles", int(n_vehicles)),
        ("coverage", float(coverage)),
        ("participation", float(participation)),
        ("bidirectional", float(bidirectional)),
        ("chemistry", chemistry),
        ("seed", int(seed)),
        ("elaad_date", elaad_date),
        ("acn_date", acn_date),
        ("beijing_date", beijing_date),
        ("beijing_station", beijing_station),
        ("beijing_ac_only", bool(beijing_ac_only)),
    )
    if any(p.get(k) != v for k, v in checks):
        return None
    bat = APP_CONFIG.battery.with_chemistry(chemistry).model_copy(
        update={"lambda_mode": "dod_aware"}
    )
    return float(bat.lambda_thr(cal.dod_median))


def _params_comparable(params: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "source",
        "tariff",
        "n_vehicles",
        "seed",
        "participation",
        "bidirectional",
        "coverage",
        "chemistry",
        "peak_incentive",
        "strategy",
        "mpc",
        "lambda_mode",
        "lambda_custom",
        "shortfall_penalty",
        "include_oracle",
        "elaad_date",
        "acn_date",
        "beijing_date",
        "beijing_station",
        "beijing_ac_only",
    )
    return {k: params.get(k) for k in keys}


def _render_battery_profile_section(key_prefix: str) -> None:
    if not BATTERY_PROFILE_PATH.exists():
        return
    try:
        profile = cached_battery_profile(
            str(BATTERY_PROFILE_PATH), BATTERY_PROFILE_PATH.stat().st_mtime
        )
    except Exception:
        return
    with st.expander("🔋 实车电池工况佐证（长安 300EV · 120 万行雨流画像）", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("有效采样行数", f"{profile.get('valid_rows', 0):,}", delta=f"跨度 {profile.get('time_span_days', 0):.0f} 天", delta_color="off")
        c2.metric("雨流循环总数", f"{profile.get('rainflow_cycles', 0):,.0f}", delta=f"{profile.get('equivalent_full_cycles', 0):.1f} EFC", delta_color="off")
        c3.metric("DoD 中位数 / 均值", f"{profile.get('dod_median', 0) * 100:.1f}% / {profile.get('dod_mean', 0) * 100:.1f}%", delta="66.7% 循环 < 5% DoD", delta_color="off")
        c4.metric("温度范围 / p95 功率", f"{profile.get('temperature_min_c', 0):.0f}~{profile.get('temperature_max_c', 0):.0f} °C", delta=f"p95 {profile.get('power_kw_p95', 0):.1f} kW", delta_color="off")
        st.plotly_chart(
            battery_profile_figure(profile),
            width="stretch",
            key=f"{key_prefix}_battery_profile_chart",
        )
        st.caption(
            "来源：Liu et al., Nature Communications (2025), CC BY-NC-ND 4.0（仅本地聚合统计）。"
            "实车浅循环占主导，支撑本项目采用 DoD 感知退化修正；无 SOH 标签，仅作建模方向佐证。"
        )


# ----------------------------------------------------------------------
# 仿真执行引擎
# ----------------------------------------------------------------------
def _run_scenario(
    params: dict[str, Any],
    status_box: Any = None,
    progress_bar: Any = None,
) -> dict[str, Any]:
    source = params["source"]
    tariff_name = params["tariff"]
    n_vehicles = int(params["n_vehicles"])
    seed = int(params["seed"])
    participation = float(params["participation"])
    bidirectional = float(params["bidirectional"])
    coverage = float(params["coverage"])
    chemistry = str(params["chemistry"])
    strategy = str(params["strategy"])
    mpc_enabled = bool(params["mpc"])
    peak_incentive = float(params["peak_incentive"])
    lambda_mode = str(params["lambda_mode"])
    lambda_custom = float(params["lambda_custom"])
    shortfall_penalty = float(params["shortfall_penalty"])
    include_oracle = bool(params["include_oracle"])
    elaad_date = params.get("elaad_date")
    acn_date = params.get("acn_date")
    beijing_date = params.get("beijing_date")
    beijing_station = params.get("beijing_station")
    beijing_ac_only = bool(params.get("beijing_ac_only", True))

    cfg = reload_config_with_overrides(
        APP_CONFIG,
        chemistry=chemistry,
        lambda_mode=lambda_mode,
        lambda_custom=lambda_custom,
    )
    battery = cfg.battery
    opt_config = cfg.optimization.model_copy(
        update={
            "peak_incentive_cny_per_kw_day": peak_incentive,
            "shortfall_penalty": shortfall_penalty,
        }
    )

    if status_box is not None:
        status_box.write("1/3 正在构建车队与电价场景……")
    if progress_bar is not None:
        progress_bar.progress(0.08, text="构建车队与电价场景……")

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

    if status_box is not None:
        status_box.write("2/3 正在标定 DoD 感知退化成本与分位数鲁棒缓冲……")
    if progress_bar is not None:
        progress_bar.progress(0.22, text="标定 DoD 退化成本与鲁棒缓冲……")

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
    alpha_risk = 1.0 - coverage
    buffer_steps = estimate_buffer_steps(cal_fleet, alpha=alpha_risk)
    calibration, _ = calibrate_for_fleet(
        cal_fleet, battery, opt_config, buffer_steps=buffer_steps
    )

    strategies = ["uncontrolled", "v1g"]
    if strategy not in strategies:
        strategies.append(strategy)
    if strategy == "robust" and "deterministic" not in strategies:
        strategies.insert(2, "deterministic")
    if include_oracle and "oracle" not in strategies:
        strategies.append("oracle")

    total_strats = len(strategies)
    strat_idx = {s: idx for idx, s in enumerate(strategies)}

    def _on_progress(strat_name: str, step_done: int, step_total: int) -> None:
        if progress_bar is None:
            return
        if step_done == step_total or step_done % 12 == 0:
            base = strat_idx.get(strat_name, 0)
            frac = 0.25 + 0.75 * ((base + step_done / max(step_total, 1)) / max(total_strats, 1))
            label = STRATEGY_LABELS.get(strat_name, strat_name)
            progress_bar.progress(min(frac, 1.0), text=f"闭环仿真：{label}（{step_done}/{step_total} 时步）")

    if status_box is not None:
        status_box.write(f"3/3 正在运行 {total_strats} 组策略闭环仿真……")

    results = run_strategy_suite(
        fleet,
        battery,
        opt_config,
        strategies=tuple(strategies),
        buffer_steps=buffer_steps,
        lambda_calibration=calibration,
        mpc_enabled=mpc_enabled,
        replan_steps=cfg.time.mpc_replan_steps,
        horizon_steps=cfg.time.mpc_horizon_steps,
        day_ahead=False,
        progress=_on_progress,
    )
    if progress_bar is not None:
        progress_bar.progress(1.0, text="仿真完成")

    stored_params = _params_comparable(params)
    stored_params["alpha_risk"] = alpha_risk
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
        "params": stored_params,
    }


# ----------------------------------------------------------------------
# 侧边栏
# ----------------------------------------------------------------------
def sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown("### ⚡ V2G 调度仿真台")
        st.caption("HiGHS 开源求解 · 15 分钟步长 · 车队级 MILP")

        st.markdown('<div class="v2g-side-section">1. 数据源</div>', unsafe_allow_html=True)
        source = st.selectbox(
            "数据源",
            ["synthetic", "elaad", "acn", "beijing"],
            key="cfg_source",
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
                st.warning("尚未下载 ElaadNL 数据（约 4.7 MB）。")
                if st.button("下载 ElaadNL 数据", width="stretch"):
                    try:
                        with st.spinner("下载并解析……"):
                            download_elaad()
                        st.rerun()
                    except ElaadDataError as exc:
                        st.error(str(exc))
            else:
                sessions = cached_elaad(str(path), path.stat().st_mtime)
                counts = sessions.groupby("local_date").size().sort_values(ascending=False)
                dates = list(counts.index[:20])
                elaad_date = st.selectbox(
                    "会话日期",
                    dates,
                    format_func=lambda d: f"{d}（{int(counts.loc[d])} 条会话）",
                )
                st.caption("荷兰办公停车场真实会话；CC BY-NC-SA 4.0。")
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
                    acn_date = st.selectbox(
                        "ACN 日期",
                        list(dates.index[:20]),
                        format_func=lambda d: f"{d}（{int(dates.loc[d])} 条会话）",
                    )
                st.caption("已加载本地 ACN 清洗快照；仅限研究用途。")
            elif token:
                st.success("已检测到 ACN_TOKEN")
                site = st.selectbox("站点", ["caltech", "jpl", "office001"])
                if st.button("拉取 ACN 会话（前 5 页）", width="stretch"):
                    try:
                        with st.spinner("拉取 ACN API……"):
                            raw = fetch_acn_sessions(site=site, max_pages=5)
                            clean = clean_acn_sessions(raw, site=site)
                            DATA_DIR.mkdir(parents=True, exist_ok=True)
                            clean.to_csv(DATA_DIR / "acn_sessions.csv", index=False, encoding="utf-8-sig")
                        st.rerun()
                    except AcnDataError as exc:
                        st.error(str(exc))
            else:
                st.info(
                    "ACN-Data 需注册 token。设置环境变量 ACN_TOKEN 后刷新，"
                    "或先运行：python -m v2g.cli fetch-acn --site caltech"
                )
        elif source == "beijing":
            if not _beijing_available():
                st.error(
                    "未找到北京数据；请把 orders_*.parquet 与 stations_public.parquet "
                    "放入 data/raw/other/beijing_public_charging/"
                )
            else:
                beijing_date = st.selectbox(
                    "北京日期",
                    ["2025-01-15", "2025-01-16", "2025-07-15", "2025-07-16"],
                )
                beijing_ac_only = st.checkbox("仅交流桩（可 V2G）", value=True)
                try:
                    day_orders = cached_beijing_day(beijing_date)
                    window = filter_to_day_window(day_orders, beijing_date, day_start_hour=8)
                    stations = cached_beijing_stations()
                    counts = station_session_counts(
                        window, stations, ac_only=beijing_ac_only, min_sessions=5
                    )
                    if counts.empty:
                        st.warning("该日期在 08:00—次日 08:00 窗口内没有可用站点。")
                    else:
                        options = counts.head(30)["station_id"].tolist()
                        labels = {
                            str(r["station_id"]): (
                                f"{r['station_id']} | {r.get('construction_site', '')} | "
                                f"{int(r.get('ac_sessions', 0))} 交流；"
                                f"{int(r.get('charging_gun_num', 0))} 枪"
                            )
                            for _, r in counts.head(30).iterrows()
                        }
                        beijing_station = st.selectbox(
                            "站点", options, format_func=lambda x: labels.get(str(x), str(x))
                        )
                    st.caption(
                        "时间轴 08:00—次日 08:00；充电价由当日订单加权推导，放电价按 0.5 倍电价假设。"
                    )
                except BeijingDataError as exc:
                    st.error(str(exc))

        st.markdown('<div class="v2g-side-section">2. 车队与电池</div>', unsafe_allow_html=True)
        # 保持第一个 slider 为车队规模，兼容自动化测试与直觉操作
        n_vehicles = st.slider("车队规模（辆）", 5, 40, step=5, key="cfg_n_vehicles")
        tariff_names = cached_tariff_names()
        tariff_name = st.selectbox(
            "电价场景",
            tariff_names,
            key="cfg_tariff",
            disabled=(source == "beijing"),
            format_func=lambda x: TARIFF_DISPLAY_NAMES.get(x, x),
            help="选择北京数据源时，电价自动由当日真实订单加权推导",
        )
        chemistry = st.selectbox("电池化学体系", ["LFP", "NMC"], key="cfg_chemistry")
        participation = st.slider("用户参与意愿比例", 0.2, 1.0, step=0.1, key="cfg_participation")
        bidirectional = st.slider("双向 V2G 桩比例", 0.0, 1.0, step=0.1, key="cfg_bidirectional")

        st.markdown('<div class="v2g-side-section">3. 调度与经济性</div>', unsafe_allow_html=True)
        strategy_options = ["robust", "deterministic", "no_degradation"]
        strategy = st.selectbox(
            "主调度策略",
            strategy_options,
            key="cfg_strategy",
            format_func=lambda x: STRATEGY_LABELS[x],
        )
        coverage = st.slider(
            "防提前离网保障率",
            0.80,
            0.99,
            step=0.01,
            key="cfg_coverage",
            help="对应分位数鲁棒覆盖率 1-α：数值越高，系统为提前离网预留的充电缓冲越充裕，达标率越高，但会更保守。",
        )
        peak_incentive = st.slider(
            "调峰容量结算 (元/kW/日)",
            0.0,
            5.0,
            step=0.5,
            key="cfg_peak_incentive",
            help="合成调峰容量补偿情景，默认 0；用于体现调峰经济价值，非真实市场报价",
        )
        mpc_enabled = st.checkbox("启用滚动 MPC 重优化", key="cfg_mpc")

        with st.expander("高级设置（退化口径 / 罚金 / 对照）", expanded=False):
            lambda_mode = st.selectbox(
                "退化成本口径",
                ["dod_aware", "reference", "custom"],
                key="cfg_lambda_mode",
                format_func=lambda x: LAMBDA_MODE_LABELS[x],
            )
            prev_lambda_mode = st.session_state.get("_v2g_prev_lambda_mode", lambda_mode)
            st.session_state["_v2g_prev_lambda_mode"] = lambda_mode
            ref_thr = APP_CONFIG.battery.with_chemistry(chemistry).lambda_thr_ref()
            if lambda_mode == "custom":
                if prev_lambda_mode != "custom" or "cfg_lambda_custom" not in st.session_state:
                    st.session_state["cfg_lambda_custom"] = float(
                        st.session_state.get("v2g_lambda_custom_saved", 0.15)
                    )
                lambda_custom = st.number_input(
                    "自定义吞吐单价 (元/kWh)",
                    min_value=0.0,
                    max_value=2.0,
                    step=0.001,
                    format="%.3f",
                    key="cfg_lambda_custom",
                )
                st.session_state["v2g_lambda_custom_saved"] = float(lambda_custom)
            else:
                lambda_custom = float(st.session_state.get("v2g_lambda_custom_saved", 0.15))
                if lambda_mode == "reference":
                    st.number_input(
                        "当前吞吐单价 (元/kWh)",
                        min_value=0.0,
                        max_value=5.0,
                        value=round(ref_thr, 3),
                        step=0.001,
                        format="%.3f",
                        disabled=True,
                        key=f"cfg_lambda_disp_ref_{chemistry}",
                        help="按参考 80% DoD 循环寿命公式计算的固定吞吐单价",
                    )
                else:
                    dod_thr = _matching_dod_lambda_thr(
                        chemistry=chemistry,
                        source=source,
                        tariff_name=tariff_name,
                        n_vehicles=int(n_vehicles),
                        coverage=float(coverage),
                        participation=float(participation),
                        bidirectional=float(bidirectional),
                        seed=int(st.session_state.get("cfg_seed", 42)),
                        elaad_date=elaad_date,
                        acn_date=acn_date,
                        beijing_date=beijing_date,
                        beijing_station=beijing_station,
                        beijing_ac_only=beijing_ac_only,
                    )
                    if dod_thr is not None:
                        st.number_input(
                            "当前吞吐单价 (元/kWh)",
                            min_value=0.0,
                            max_value=5.0,
                            value=round(dod_thr, 3),
                            step=0.001,
                            format="%.3f",
                            disabled=True,
                            key=f"cfg_lambda_disp_dod_{dod_thr:.3f}",
                            help="按本轮实际循环 DoD 中位数自动标定的吞吐单价；修改车队或化学体系后重新运行仿真更新",
                        )
                    else:
                        st.text_input(
                            "当前吞吐单价 (元/kWh)",
                            value=f"运行后自动标定（参考值 {ref_thr:.3f}）",
                            disabled=True,
                            key=f"cfg_lambda_disp_dod_pending_{chemistry}",
                            help="DoD 感知口径需先运行参考调度提取典型充放电深度，点击「🚀 运行仿真」后自动更新",
                        )
            shortfall_penalty = st.slider(
                "可避免缺口罚金 (元/kWh)",
                0.0,
                15.0,
                step=1.0,
                key="cfg_shortfall_penalty",
                help="评估层可靠性成本，仅惩罚可避免缺口，不进入 MILP 硬约束决策",
            )
            include_oracle = st.checkbox(
                "同步运行 B5 完美信息 Oracle",
                key="cfg_include_oracle",
                help="开启后将额外求解全知上界对照，运行耗时略增",
            )
            seed = st.number_input("随机种子", min_value=0, max_value=99999, step=1, key="cfg_seed")

        st.divider()
        run = st.button("🚀 运行仿真", type="primary", width="stretch")
        st.caption("在线建议 ≤ 30 辆（约 3–8 秒）；更大规模批量实验请用 CLI 离线运行。")

    return {
        "source": source,
        "elaad_date": elaad_date,
        "acn_date": acn_date,
        "beijing_date": beijing_date,
        "beijing_station": beijing_station,
        "beijing_ac_only": beijing_ac_only,
        "n_vehicles": int(n_vehicles),
        "tariff": tariff_name,
        "chemistry": chemistry,
        "participation": float(participation),
        "bidirectional": float(bidirectional),
        "coverage": float(coverage),
        "peak_incentive": float(peak_incentive),
        "strategy": strategy,
        "mpc": bool(mpc_enabled),
        "lambda_mode": lambda_mode,
        "lambda_custom": float(lambda_custom),
        "shortfall_penalty": float(shortfall_penalty),
        "include_oracle": bool(include_oracle),
        "seed": int(seed),
        "run": run,
    }


# ----------------------------------------------------------------------
# 主页面
# ----------------------------------------------------------------------
def main() -> None:
    _inject_custom_css()
    _init_session_defaults()
    params = sidebar()

    should_run = bool(params["run"] or st.session_state.pop("v2g_pending_run", False))
    run_data: dict[str, Any] | None = st.session_state.get("v2g_run")

    _render_hero(run_data)

    if should_run:
        try:
            with st.status("正在执行 V2G 闭环优化仿真……", expanded=True) as status:
                pbar = st.progress(0.0, text="初始化仿真环境……")
                run_data = _run_scenario(params, status_box=status, progress_bar=pbar)
                st.session_state["v2g_run"] = run_data
                st.session_state.pop("v2g_pareto", None)
                status.update(label="仿真完成，已更新全部可视化视图", state="complete", expanded=False)
            st.rerun()
        except Exception as exc:  # pragma: no cover - UI 保护
            st.error(f"仿真运行失败：{exc}")

    # 参数变更未重跑提醒
    if run_data is not None:
        current_cmp = _params_comparable(params)
        saved_cmp = _params_comparable(run_data["params"])
        if current_cmp != saved_cmp:
            st.markdown(
                '<div class="v2g-stale-banner">'
                "⚠️ 左侧参数已修改，当前页面展示的仍是上一次仿真结果。请点击左侧「🚀 运行仿真」刷新。"
                "</div>",
                unsafe_allow_html=True,
            )

    tab_overview, tab_scenario, tab_dispatch, tab_vehicle, tab_pareto, tab_data = st.tabs(
        ["总览", "场景与电价", "调度结果", "单车分析", "Pareto 前沿", "数据与假设"]
    )

    # ------------------------------------------------------------------
    # 未运行前：提供预设场景引导 + 实时电价与参数预览
    # ------------------------------------------------------------------
    if run_data is None:
        with tab_overview:
            st.markdown("#### 快速体验：一键运行典型场景")
            st.caption("选择一个场景，系统会自动填入参数并完成求解；也可在左侧自定义后点击「运行仿真」。")
            presets = [
                {
                    "key": "preset_gd_default",
                    "tone": "teal",
                    "badge": "基础对照",
                    "title": "广东默认情景",
                    "desc": "按广东分时电价，看车队靠低价时段充电能省多少，同时是否影响用户按时用车。",
                    "meta": "20 辆 LFP · 广东分时价 · 无调峰补贴",
                    "button": "▶ 立即运行：广东默认情景",
                    "overrides": {"cfg_peak_incentive": 0.0, "cfg_chemistry": "LFP"},
                },
                {
                    "key": "preset_gd_peak",
                    "tone": "amber",
                    "badge": "电网价值",
                    "title": "调峰补偿情景",
                    "desc": "假设电网给削峰补贴，看车队参与后能把高峰负荷压低多少、多赚多少。",
                    "meta": "20 辆 LFP · 广东分时价 · 调峰 2 元/kW/日",
                    "button": "▶ 立即运行：调峰补偿情景",
                    "overrides": {"cfg_peak_incentive": 2.0, "cfg_chemistry": "LFP"},
                },
                {
                    "key": "preset_nmc",
                    "tone": "blue",
                    "badge": "电池健康",
                    "title": "NMC 电池对比",
                    "desc": "换成更不耐循环的三元电池，看系统如何为保护电池而少放电。",
                    "meta": "20 辆 NMC · 广东分时价 · 无调峰补贴",
                    "button": "▶ 立即运行：NMC 对比",
                    "overrides": {"cfg_peak_incentive": 0.0, "cfg_chemistry": "NMC"},
                },
            ]
            preset_cards_html = "".join(
                f'<div class="v2g-preset-card v2g-preset-{item["tone"]}">'
                f'<div>'
                f'<span class="v2g-preset-badge v2g-badge-{item["tone"]}">{item["badge"]}</span>'
                f'<div class="v2g-card-title">{item["title"]}</div>'
                f'<div class="v2g-step-desc">{item["desc"]}</div>'
                f'</div>'
                f'<div class="v2g-preset-meta">{item["meta"]}</div>'
                f'</div>'
                for item in presets
            )
            st.markdown(
                f'<div class="v2g-preset-grid">{preset_cards_html}</div>',
                unsafe_allow_html=True,
            )
            for col, item in zip(st.columns(3), presets):
                with col:
                    st.button(
                        item["button"],
                        type="primary",
                        width="stretch",
                        key=item["key"],
                        on_click=_apply_preset,
                        args=(
                            {
                                "cfg_source": "synthetic",
                                "cfg_n_vehicles": 20,
                                "cfg_tariff": "gd_2026",
                                "cfg_strategy": "robust",
                                "cfg_mpc": True,
                                **item["overrides"],
                            },
                        ),
                    )

            st.markdown('<div class="v2g-section-spacer"></div>', unsafe_allow_html=True)
            with st.expander("🧭 查看系统四步闭环工作原理（感知 → 标定 → 决策 → 评估）", expanded=False):
                steps_info = [
                    ("STEP 01", "感知用车需求", "收集每辆车上报的离网时间、期望电量和是否愿意参与放电。"),
                    ("STEP 02", "估算电池折旧与风险", "根据典型充放电深度估算电池损耗成本，并为用户提前离网预留缓冲时间。"),
                    ("STEP 03", "滚动优化充放电", "用 MILP 求解每辆车的充放电功率，并随新信息每小时滚动重算（MPC）。"),
                    ("STEP 04", "多目标评估", "统一结算电费、电池损耗和缺电罚金，并给出收益与寿命的 Pareto 权衡。"),
                ]
                cards_html = "".join(
                    f'<div class="v2g-step-card">'
                    f'<span class="v2g-step-num">{num}</span>'
                    f'<div class="v2g-step-title">{title}</div>'
                    f'<div class="v2g-step-desc">{desc}</div>'
                    f"</div>"
                    for num, title, desc in steps_info
                )
                st.markdown(
                    f'<div class="v2g-step-grid">{cards_html}</div>',
                    unsafe_allow_html=True,
                )

        with tab_scenario:
            st.subheader("电价与电池参数实时预览")
            st.caption("运行仿真前可先预览左侧所选电价曲线与电池化学参数；若选择北京数据源，电价将在运行时由订单推导。")
            preview_tariff = load_tariff(params["tariff"])
            preview_battery = reload_config_with_overrides(
                APP_CONFIG,
                chemistry=params["chemistry"],
                lambda_mode=params["lambda_mode"],
                lambda_custom=params["lambda_custom"],
            ).battery
            sp = price_spread(preview_tariff)
            mc = st.columns(5)
            mc[0].metric("最低充电价 (元/kWh)", f"{sp['charge_min']:.3f}")
            mc[1].metric("最高充电价 (元/kWh)", f"{sp['charge_max']:.3f}")
            mc[2].metric("充电峰谷差 (元/kWh)", f"{sp['max_charge_spread']:.3f}")
            mc[3].metric("最大套利差 (元/kWh)", f"{sp['max_arbitrage_spread']:.3f}")
            mc[4].metric("参考吞吐成本 (元/kWh)", f"{preview_battery.lambda_thr_ref():.3f}")
            st.plotly_chart(tariff_figure(preview_tariff, start_hour=0), width="stretch", key="preview_price_chart")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**逐时电价表**")
                st.dataframe(pd.DataFrame(preview_tariff.table(start_hour=0)), width="stretch", hide_index=True, key="preview_price_table")
            with c_right:
                st.markdown("**电池与退化参数表**")
                st.dataframe(pd.DataFrame(preview_battery.table()), width="stretch", hide_index=True, key="preview_battery_table")
            _render_battery_profile_section("preview_scenario")

        with tab_dispatch:
            st.info("请先在「总览」选择预设场景，或在左侧配置参数后点击「🚀 运行仿真」，此处将展示多策略净负荷叠加图、成本构成拆解与 SOC 热力图。")

        with tab_vehicle:
            st.info("请先运行仿真，此处将展示单车 SOC 轨迹、可达性下限包络、到达/离网关键时刻与逐时充放电功率。")

        with tab_pareto:
            st.info("请先运行仿真构建车队与退化标定，随后可在此一键求解收益—电池健康 Pareto 前沿并联动查看任意非支配解的调度计划。")

        with tab_data:
            st.subheader("数据来源与许可说明")
            st.markdown(
                """
                - **合成车队（默认）**：本项目确定性生成中国通勤场景，用于离线演示与方法验证（CC BY 4.0）。
                - **ElaadNL**：荷兰 a.s.r. 办公停车场 55,379 条公开真实会话，CC BY-NC-SA 4.0，仅限非商业研究。
                - **ACN-Data**：Caltech / JPL 真实会话，仅限教育/研究用途，需注册 token，原始数据不再分发。
                - **北京公共充电订单**：2025-01/07 公共充电交易数据（本地加载，原始数据不入库）。
                - **长安 300EV 实车电池工况**：120.35 万行实车采样聚合统计，CC BY-NC-ND 4.0，用于校验浅循环退化方向。
                """
            )
            _render_battery_profile_section("preview_data")
            _render_glossary("preview_data")
        return

    # ------------------------------------------------------------------
    # 已运行状态：渲染 6 个完整页签
    # ------------------------------------------------------------------
    fleet: FleetDay = run_data["fleet"]
    results: dict[str, SimulationResult] = run_data["results"]
    calibration: LambdaCalibration = run_data["calibration"]
    battery = run_data["battery"]
    source_label = run_data["source_label"]

    default_strategy = run_data["params"]["strategy"]
    if default_strategy not in results:
        default_strategy = "robust" if "robust" in results else next(iter(results))
    primary_result = results[default_strategy]

    # Tab 1: 总览
    with tab_overview:
        _render_kpi_cards(primary_result)
        st.markdown("##### 站点功率调度与分时电价全景")
        valley_note = (
            "浅青背景为谷时电价区间"
            if has_valley_periods(primary_result.steps["充电价 元/kWh"].to_numpy(dtype=float))
            else "当前电价无峰谷差"
        )
        st.caption(
            f"当前主策略：{primary_result.label} ｜ 数据源：{source_label} ｜ "
            f"变压器上限：{fleet.site_limit_kw:.0f} kW ｜ {valley_note}"
        )
        st.plotly_chart(dispatch_figure(primary_result, fleet), width="stretch", key="overview_dispatch")

        col1, col2 = st.columns([1.25, 1.0])
        with col1:
            st.markdown("**场景溯源与口径**")
            st.dataframe(
                _provenance_table(fleet, primary_result),
                width="stretch",
                hide_index=True,
                column_config=PROVENANCE_COLUMN_CONFIG,
                key="overview_provenance",
            )
        with col2:
            st.markdown("**核心风控与折旧口径**")
            dod_text = f"{calibration.dod_median * 100:.1f}%" if calibration.dod_median is not None else "无有效循环"
            st.markdown(
                f"""
                <div class="v2g-card">
                    <div class="v2g-card-title">电池折旧与防早走参数</div>
                    <p style="margin:0.25rem 0;font-size:0.88rem;color:#334155;">
                        • 典型充放电深度：<b>{dod_text}</b>（越浅，电池损耗越小）<br/>
                        • 电池折旧单价：<b>{calibration.lambda_thr:.3f} 元/kWh</b>（约为基准值的 <b>{calibration.ratio:.1f}</b> 倍）<br/>
                        • 防早走缓冲：提前 <b>{run_data['buffer_steps'] * 15} 分钟</b> 备足电量，保障率 <b>{run_data['params']['coverage']:.0%}</b><br/>
                        • 缺电罚金：每缺 1 kWh 计 <b>{run_data['opt_config'].shortfall_penalty:.1f} 元</b>（仅罚可避免部分）
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if calibration.note:
                st.caption(f"标定说明：{calibration.note}")
            if run_data["params"]["source"] != "synthetic":
                st.caption("注：真实数据当前使用同一车队做样本内标定；正式统计结论需按日期/用户切分训练与测试集。")

            # 简明策略核心对比快览
            st.markdown("**本轮策略速览**")
            quick_df = format_suite_summary(results)[
                ["策略", "净成本(元)", "较V1G节省(元)", "削峰(%)", "达标率(%)"]
            ]
            st.dataframe(
                quick_df,
                width="stretch",
                hide_index=True,
                column_config=SUMMARY_COLUMN_CONFIG,
                key="overview_quick_compare",
            )

    # Tab 2: 场景与电价
    with tab_scenario:
        st.subheader("分时电价与电池退化参数")
        tariff = run_data["tariff"]
        tariff_info = run_data.get("tariff_info") or {}
        start_hour = int(tariff_info.get("day_start_hour", fleet.metadata.get("day_start_hour", 0)))
        sp = price_spread(tariff)

        mc = st.columns(5)
        mc[0].metric("最低充电价 (元/kWh)", f"{sp['charge_min']:.3f}")
        mc[1].metric("最高充电价 (元/kWh)", f"{sp['charge_max']:.3f}")
        mc[2].metric("充电峰谷差 (元/kWh)", f"{sp['max_charge_spread']:.3f}")
        mc[3].metric("最大套利差 (元/kWh)", f"{sp['max_arbitrage_spread']:.3f}", help="最高放电价 - 最低充电价")
        mc[4].metric("谷时阈值 (元/kWh)", f"{tariff.valley_threshold:.3f}", help="充电价 40% 分位数")

        st.caption(f"来源：{tariff.source} ｜ 有效期：{tariff.valid_to} ｜ 备注：{tariff.note}")
        if tariff_info:
            st.caption(
                f"北京订单推导：{tariff_info.get('rows_used', 0):,} 条订单，"
                f"{tariff_info.get('kwh_used', 0):,.0f} kWh，"
                f"平均充电价 {tariff_info.get('avg_charge_cny_per_kwh', 0):.3f} 元/kWh；"
                f"放电价 = {tariff_info.get('feedin_ratio', 0):.2f} × 电价（合成）；"
                f"{tariff_info.get('hours_filled', 0)} 个小时由插值补齐。"
            )

        st.plotly_chart(tariff_figure(tariff, start_hour=start_hour), width="stretch", key="scenario_price_chart")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**逐时电价表**")
            st.dataframe(
                pd.DataFrame(tariff.table(start_hour=start_hour)),
                width="stretch",
                hide_index=True,
                key="scenario_price_table",
            )
        with col_r:
            st.markdown("**电池与退化参数表**")
            st.dataframe(
                pd.DataFrame(battery.table()),
                width="stretch",
                hide_index=True,
                key="scenario_battery_table",
            )
        st.info(
            "多目标设置：闭环仿真使用 f1 + f2 单目标加权；「Pareto 前沿」页签使用 ε-约束扫描运行净成本与电池退化权衡。"
            "物理削峰与套利收益分开报告，调峰容量结算默认 0，打开后单列标注。"
        )
        _render_battery_profile_section("scenario")

    # Tab 3: 调度结果
    with tab_dispatch:
        st.subheader("多策略全景对比")
        st.dataframe(
            format_suite_summary(results),
            width="stretch",
            hide_index=True,
            column_config=SUMMARY_COLUMN_CONFIG,
            key="dispatch_summary_table",
        )

        cmp_l, cmp_r = st.columns([1.25, 1.0])
        with cmp_l:
            st.markdown("**站点净负荷曲线叠加对比**")
            st.plotly_chart(
                strategy_load_comparison_figure(results, fleet),
                width="stretch",
                key="dispatch_load_compare",
            )
        with cmp_r:
            st.markdown("**车队净成本构成拆解**")
            st.plotly_chart(
                cost_breakdown_figure(results),
                width="stretch",
                key="dispatch_cost_breakdown",
            )

        st.divider()
        st.subheader("单策略详细调度剖析")
        selected = st.selectbox(
            "选择要剖析的策略",
            list(results.keys()),
            format_func=lambda x: STRATEGY_LABELS.get(x, x),
            index=list(results.keys()).index(default_strategy),
            key="dispatch_strategy",
        )
        result = results[selected]
        _render_kpi_cards(result)
        st.plotly_chart(dispatch_figure(result, fleet), width="stretch", key="dispatch_main_chart")

        st.markdown("**车队在桩 SOC 热力图**")
        st.caption("空白区域表示该车辆尚未到达或已实际离网，仅对在桩时段着色。")
        st.plotly_chart(soc_heatmap(result, fleet), width="stretch", key="dispatch_soc_heatmap")

        with st.expander("查看逐时明细表（96 时步）"):
            st.dataframe(result.steps, width="stretch", hide_index=True, key="dispatch_steps_table")
        with st.expander("查看车辆明细表"):
            st.dataframe(result.vehicles, width="stretch", hide_index=True, key="dispatch_vehicles_table")

    # Tab 4: 单车分析
    with tab_vehicle:
        st.subheader("单车 SOC 轨迹、可达性包络与充放电行为")
        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.6, 1.0])
        with ctrl1:
            selected = st.selectbox(
                "查看策略",
                list(results.keys()),
                format_func=lambda x: STRATEGY_LABELS.get(x, x),
                index=list(results.keys()).index(default_strategy),
                key="vehicle_strategy",
            )
        result = results[selected]
        veh_map = {v.vehicle_id: v for v in fleet.vehicles}
        veh_rows = result.vehicles.set_index("车辆")

        with ctrl3:
            only_issue = st.checkbox("仅看提前离网 / 有缺口车辆", value=False, key="vehicle_only_issue")

        candidate_ids = list(result.vehicle_ids)
        if only_issue:
            filtered = [
                vid
                for vid in candidate_ids
                if (veh_map[vid].departure_actual_step < veh_map[vid].departure_declared_step)
                or float(veh_rows.loc[vid, "缺口 kWh"]) > 1e-4
            ]
            if filtered:
                candidate_ids = filtered
            else:
                st.success("当前策略下无提前离网或未达标车辆，已展示全部车辆。")

        def _veh_label(vid: str) -> str:
            v = veh_map[vid]
            r = veh_rows.loc[vid]
            tags = []
            if v.departure_actual_step < v.departure_declared_step:
                tags.append("提前离网")
            elif v.departure_actual_step > v.departure_declared_step:
                tags.append("延后离网")
            sf = float(r["缺口 kWh"])
            if sf > 1e-3:
                tags.append(f"⚠️ 缺口 {sf:.1f} kWh")
            else:
                tags.append("✓ 达标")
            dis = float(r["放电量 kWh"])
            if dis > 0.1:
                tags.append(f"放电 {dis:.1f} kWh")
            return f"{vid} · " + " ｜ ".join(tags)

        with ctrl2:
            vid = st.selectbox("选择车辆", candidate_ids, format_func=_veh_label, key="vehicle_id")

        v = veh_map[vid]
        row = veh_rows.loc[vid]
        start_hour = int(fleet.metadata.get("day_start_hour", 0))
        arr_t = step_to_clock(v.arrival_step, fleet.dt_h, start_hour)
        dec_t = step_to_clock(v.departure_declared_step, fleet.dt_h, start_hour)
        act_t = step_to_clock(v.departure_actual_step, fleet.dt_h, start_hour)
        v2g_cap = "可双向 V2G" if (v.willing and v.bidirectional) else ("仅单向充电" if not v.bidirectional else "用户未参与 V2G")

        st.markdown(
            f"""
            <div class="v2g-veh-strip">
                <span>🚗 车辆：<b>{vid}</b></span>
                <span>🔋 容量：<b>{v.capacity_kwh:.1f} kWh</b></span>
                <span>🕒 到达：<b>{arr_t}</b></span>
                <span>📋 声明离网：<b>{dec_t}</b></span>
                <span>🏁 实际离网：<b>{act_t}</b></span>
                <span>⚡ 权限：<b>{v2g_cap}</b></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.plotly_chart(vehicle_figure(result, fleet, vid, battery), width="stretch", key="vehicle_chart")

        vr1 = st.columns(3)
        vr1[0].metric("最终 SOC", f"{row['最终 SOC'] * 100:.1f} %", delta=f"目标 {v.soc_req_actual * 100:.1f}%", delta_color="off")
        vr1[1].metric("可避免缺口", f"{row['可避免缺口 kWh']:.2f} kWh")
        vr1[2].metric("物理不可行缺口", f"{row['物理不可行缺口 kWh']:.2f} kWh")
        vr2 = st.columns(3)
        vr2[0].metric("总充电量", f"{row['充电量 kWh']:.2f} kWh")
        vr2[1].metric("总放电量", f"{row['放电量 kWh']:.2f} kWh")
        vr2[2].metric("电池退化成本", f"{row['退化成本 元']:.2f} 元", delta=f"{row['EFC']:.3f} EFC", delta_color="off")

    # Tab 5: Pareto 前沿
    with tab_pareto:
        st.subheader("收益—电池健康多目标 Pareto 前沿")
        st.caption(
            "ε-约束法在电池退化成本 f2 的理想点到最劣点间扫描，最小化运行净成本 f1。"
            "Pareto 固定使用当前运行的鲁棒离网缓冲与校准 λ_thr；所有点共享同一车队实例。"
        )
        pc1, pc2, pc3 = st.columns([1.4, 1.4, 1.0])
        with pc1:
            n_points = st.slider("Pareto 扫描点数", 4, 8, 6, key="pareto_points_slider")
        with pc2:
            pareto_mode = st.selectbox(
                "求解方法",
                ["epsilon", "both"],
                format_func=lambda x: "ε-约束（推荐，速度快）" if x == "epsilon" else "ε-约束 + 归一化加权和对照",
                key="pareto_method_select",
            )
        with pc3:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            calc_pareto = st.button("📈 计算 Pareto 前沿", type="primary", width="stretch")

        if calc_pareto:
            try:
                methods = ("epsilon",) if pareto_mode == "epsilon" else ("epsilon", "weighted")
                with st.spinner("正在求解 payoff table 与 Pareto 非支配前沿……"):
                    pr = pareto_front(
                        fleet,
                        battery,
                        run_data["opt_config"],
                        buffer_steps=run_data["buffer_steps"],
                        lambda_calibration=calibration,
                        points=n_points,
                        methods=methods,
                    )
                    st.session_state["v2g_pareto"] = pr
            except Exception as exc:  # pragma: no cover - UI 保护
                st.error(f"Pareto 计算失败：{exc}")

        pr: ParetoResult | None = st.session_state.get("v2g_pareto")
        if pr is not None and not pr.points.empty:
            point_ids = [int(x) for x in pr.points["point_id"].tolist()]
            knee_pid = (
                int(pr.points.loc[pr.knee_index, "point_id"])
                if pr.knee_index is not None and pr.knee_index in pr.points.index
                else point_ids[0]
            )
            default_idx = point_ids.index(knee_pid) if knee_pid in point_ids else 0
            point_id = st.selectbox(
                "选择非支配解（联动预览下方日前调度曲线）",
                point_ids,
                index=default_idx,
                format_func=lambda pid: f"解 #{pid}（⭐ 推荐膝点）" if pid == knee_pid else f"解 #{pid}",
                key="pareto_point",
            )

            st.plotly_chart(
                pareto_figure(pr, selected_point_id=point_id),
                width="stretch",
                key="pareto_chart",
            )

            row = pr.points[pr.points["point_id"].astype(int) == int(point_id)].iloc[0]
            cols = st.columns(5)
            cols[0].metric("运行净成本 f1", f"{row['f1_cny']:.1f} 元/日")
            cols[1].metric("电池退化 f2", f"{row['f2_cny']:.1f} 元/日")
            cols[2].metric("车队总 EFC", f"{row['efc_total']:.2f}")
            cols[3].metric("站点峰值功率", f"{row['peak_import_kw']:.1f} kW")
            cols[4].metric("计划缺口", f"{row['shortfall_kwh']:.2f} kWh")

            if int(point_id) in pr.schedules:
                st.markdown(f"**解 #{point_id} 日前计划充放电与站点净负荷预览**")
                st.plotly_chart(
                    pareto_schedule_figure(pr.schedules[int(point_id)], fleet, int(point_id)),
                    width="stretch",
                    key="pareto_schedule_chart",
                )

            st.markdown("**非支配解明细表**")
            st.dataframe(format_pareto_table(pr), width="stretch", hide_index=True, key="pareto_points_table")
            st.caption(
                "注：Pareto 点为日前全时域静态解（口径含计划缺口），用于展示成本与健康权衡；滚动闭环实际执行表现见「调度结果」。"
            )
        else:
            st.info("点击上方「📈 计算 Pareto 前沿」按钮即可求解。20–30 辆车约需 4–10 秒。")

    # Tab 6: 数据与假设
    with tab_data:
        st.subheader("数据溯源、建模边界与结果导出")
        st.dataframe(
            _provenance_table(fleet, primary_result),
            width="stretch",
            hide_index=True,
            column_config=PROVENANCE_COLUMN_CONFIG,
            key="data_provenance_table",
        )

        c_truth, c_limits = st.columns(2)
        with c_truth:
            st.markdown("**字段真实性与来源**")
            st.markdown(
                """
                | 字段 | 来源 | 说明 |
                |---|---|---|
                | 到达/离开时间 | 真实/派生 | ACN 或 ElaadNL 会话；无申报时构造声明离网 |
                | 期望 SOC | 真实/派生/合成 | ACN kWhRequested；ElaadNL/北京由交付电量派生 |
                | 到达 SOC | 合成 | Beta(2.0, 2.5) 截断，外部公开数据均缺失 |
                | 电池容量 | 合成/部分真实 | ElaadNL 仅 6.9% 非空，其余按车型分布采样 |
                | 参与意愿/双向桩 | 合成 | Bernoulli 采样，支持左侧参数敏感性分析 |
                | 基础负荷 | 合成 | 缺少建筑负荷表计，按车队规模比例缩放 |
                | 电价 | 真实/近似/推导 | 广东 2026 公告；江苏近似；美国合成；北京订单推导 |
                """
            )
        with c_limits:
            st.markdown("**模型局限与适用边界**")
            st.markdown(
                """
                - **不确定性处理**：离网时间采用分位数鲁棒缓冲；需求偏差默认关闭，可在离线实验中开启敏感性扫描。
                - **电池退化代理**：优化层采用 DoD 感知的线性吞吐单价，评估层用雨流计数 + 日历老化校核；用于策略排序，不预测绝对 SOH。
                - **电网与市场边界**：按计量点净进口/净出口结算并施加变压器软约束；未建模配网三相潮流与辅助服务市场出清。
                - **调峰容量结算**：默认 0（关闭）；打开后仅用于机制展示，不构成真实签约收益。
                """
            )

        _render_battery_profile_section("data")
        _render_glossary("data")

        st.divider()
        st.markdown("#### 📥 实验数据导出")
        selected = st.selectbox(
            "选择导出策略",
            list(results.keys()),
            format_func=lambda x: STRATEGY_LABELS.get(x, x),
            index=list(results.keys()).index(default_strategy),
            key="export_strategy",
        )
        exp_result = results[selected]
        e1, e2, e3, e4 = st.columns(4)
        e1.download_button(
            "下载逐时调度 CSV",
            exp_result.steps.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"dispatch_{selected}.csv",
            mime="text/csv",
            width="stretch",
        )
        e2.download_button(
            "下载车辆明细 CSV",
            exp_result.vehicles.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"vehicles_{selected}.csv",
            mime="text/csv",
            width="stretch",
        )
        e3.download_button(
            "下载策略汇总 CSV",
            suite_summary(results).to_csv(index=False).encode("utf-8-sig"),
            file_name="strategy_summary.csv",
            mime="text/csv",
            width="stretch",
        )
        config_snapshot = {
            "params": run_data["params"],
            "source_label": source_label,
            "tariff": run_data["tariff"].name,
            "buffer_steps": run_data["buffer_steps"],
            "lambda_thr": calibration.lambda_thr,
            "dod_median": calibration.dod_median,
        }
        e4.download_button(
            "下载场景配置 JSON",
            json.dumps(config_snapshot, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="scenario_config.json",
            mime="application/json",
            width="stretch",
        )
        pr_export: ParetoResult | None = st.session_state.get("v2g_pareto")
        if pr_export is not None and not pr_export.points.empty:
            st.download_button(
                "下载 Pareto 前沿 CSV",
                pr_export.points.to_csv(index=False).encode("utf-8-sig"),
                file_name="pareto_front.csv",
                mime="text/csv",
            )


main()
