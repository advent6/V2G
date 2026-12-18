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
from v2g.data_paths import (
    DataStatus,
    diagnose_beijing_data,
    diagnose_elaad_data,
    get_writable_data_dir,
    materialize_lfs_targets,
    resolve_acn_file,
    sync_modelscope_dataset,
)
from v2g.data_acn import (
    AcnDataError,
    build_fleet_from_acn,
    clean_acn_sessions,
    fetch_acn_sessions,
)
from v2g.data_beijing import (
    BeijingDataError,
    available_order_months,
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
    baticm_capacity_figure,
    baticm_soc_start_figure,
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
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CONFIG = load_config()
DATA_DIR = REPO_ROOT / "data" / "raw"
BATTERY_PROFILE_PATH = REPO_ROOT / "results" / "battery_profile.json"
BATICM_PROFILE_PATH = REPO_ROOT / "results" / "baticm_profile.json"

TARIFF_DISPLAY_NAMES = {
    "gd_2026": "gd_2026 · 广东珠三角 2026",
    "js_2026": "js_2026 · 江苏 2026 近似",
    "us_tou_synth": "us_tou_synth · 美国合成 TOU",
    "flat": "flat · 平价校验",
}

LAMBDA_MODE_LABELS = {
    "dod_aware": "DoD 感知自动标定（推荐）",
    "reference": "参考 80% DoD 固定值",
    "custom": "自定义吞吐单价",
}


# ----------------------------------------------------------------------
# 样式注入（精密电网调度台 · Swiss Grid Instrumentation）
# ----------------------------------------------------------------------
def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --v2g-bg: #F7F8F7;
            --v2g-surface: #FFFFFF;
            --v2g-border: #DDE2E5;
            --v2g-border-strong: #C5CED4;
            --v2g-ink: #111827;
            --v2g-muted: #52606D;
            --v2g-subtle: #7B8794;
            --v2g-accent: #0B5D56;
            --v2g-accent-soft: #EBF5F3;
            --v2g-warn-bg: #FEF9EC;
            --v2g-warn-border: #D97706;
            --v2g-sans: "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif;
            --v2g-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }

        /* 画布满展宽屏：仅隐藏 Deploy/菜单，完整保留侧边栏展开与折叠按钮（兼容 ModelScope/iframe/手机端） */
        .block-container {
            padding-top: 2.8rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
            padding-bottom: 2rem;
            max-width: 100%;
        }
        header[data-testid="stHeader"] {
            background: rgba(247, 248, 247, 0.92);
            backdrop-filter: blur(8px);
        }
        [data-testid="stAppDeployButton"],
        .stDeployButton,
        #MainMenu,
        [data-testid="stMainMenu"] {
            display: none !important;
        }

        /* 统一双行工程页眉（初始态与运行态结构一致，零跳动） */
        .v2g-masthead {
            margin-bottom: 0.75rem;
        }
        .v2g-masthead-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem 1.2rem;
            padding-bottom: 0.55rem;
            border-bottom: 1.5px solid var(--v2g-ink);
        }
        .v2g-masthead-kicker {
            font-family: var(--v2g-mono);
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            color: var(--v2g-accent);
            margin-bottom: 0.15rem;
        }
        .v2g-masthead-title {
            font-size: 1.42rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--v2g-ink);
            line-height: 1.18;
            margin: 0;
        }
        .v2g-masthead-telemetry {
            font-family: var(--v2g-sans);
            font-variant-numeric: tabular-nums;
            font-size: 0.78rem;
            color: var(--v2g-muted);
            white-space: nowrap;
        }
        .v2g-masthead-telemetry b {
            color: var(--v2g-ink);
            font-weight: 600;
        }
        .v2g-meta-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem 1.35rem;
            align-items: baseline;
            padding: 0.45rem 0;
            border-bottom: 1px solid var(--v2g-border);
        }
        .v2g-meta-item {
            font-size: 0.77rem;
            color: var(--v2g-muted);
            white-space: nowrap;
        }
        .v2g-meta-item b {
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: var(--v2g-ink);
            margin-left: 0.3rem;
        }
        /* 图表统一 1px 瑞士白底边框容器（height:auto 避免 padding 触发内部滚动条） */
        div[data-testid="stPlotlyChart"] {
            background: var(--v2g-surface);
            border: 1px solid var(--v2g-border);
            border-radius: 4px;
            padding: 0.35rem 0.45rem 0.2rem 0.45rem;
            height: auto !important;
        }
        .v2g-section-bar {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 1rem;
            margin: 0.95rem 0 0.45rem 0;
        }
        .v2g-section-meta {
            font-family: var(--v2g-sans);
            font-variant-numeric: tabular-nums;
            font-size: 0.78rem;
            color: var(--v2g-muted);
            white-space: nowrap;
        }

        /* 单行 5 列瑞士发丝线 KPI 指标带（零多余箭头与问号） */
        .v2g-kpi-strip {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            background: var(--v2g-surface);
            border: 1px solid var(--v2g-border);
            border-radius: 4px;
            margin-bottom: 0.75rem;
        }
        @media (max-width: 1024px) {
            .v2g-kpi-strip {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
            .v2g-kpi-cell {
                border-bottom: 1px solid var(--v2g-border);
            }
        }
        @media (max-width: 640px) {
            .v2g-kpi-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .v2g-kpi-cell:nth-child(even) {
                border-right: none;
            }
            .v2g-kpi-cell:last-child:nth-child(odd) {
                grid-column: 1 / -1;
                border-right: none;
                border-bottom: none;
            }
        }
        .v2g-kpi-cell {
            padding: 0.72rem 0.95rem 0.68rem 0.95rem;
            border-right: 1px solid var(--v2g-border);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-width: 0;
        }
        .v2g-kpi-cell:last-child {
            border-right: none;
        }
        .v2g-kpi-cell.is-alert {
            border-left: 2px solid #C81E1E;
        }
        .v2g-kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--v2g-muted);
            margin-bottom: 0.25rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .v2g-kpi-main {
            display: flex;
            align-items: baseline;
            gap: 0.28rem;
            margin-bottom: 0.22rem;
        }
        .v2g-kpi-val {
            font-family: var(--v2g-mono);
            font-size: 1.42rem;
            font-weight: 700;
            color: var(--v2g-ink);
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }
        .v2g-kpi-val.is-good { color: var(--v2g-accent); }
        .v2g-kpi-val.is-bad { color: #C81E1E; }
        .v2g-kpi-unit {
            font-size: 0.74rem;
            color: var(--v2g-subtle);
            white-space: nowrap;
        }
        .v2g-kpi-sub {
            font-size: 0.74rem;
            color: var(--v2g-muted);
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .v2g-kpi-sub.is-bad {
            color: #C81E1E;
            font-weight: 600;
        }

        /* 底线式工程页签 */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.4rem;
            background: transparent;
            padding: 0;
            border-bottom: 1px solid var(--v2g-border);
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 2.35rem;
            padding: 0 0.15rem;
            border-radius: 0;
            font-weight: 600;
            font-size: 0.88rem;
            color: var(--v2g-muted);
            background: transparent !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--v2g-ink) !important;
            background: transparent !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: var(--v2g-accent) !important;
            height: 2px !important;
        }

        /* 精密仪表指标卡 */
        div[data-testid="stMetric"] {
            background: var(--v2g-surface);
            border: 1px solid var(--v2g-border);
            border-radius: 6px;
            padding: 0.85rem 1rem 0.78rem 1rem;
            min-height: 102px;
            box-shadow: none;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: var(--v2g-muted) !important;
            letter-spacing: 0.01em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.40rem !important;
            font-weight: 700 !important;
            color: var(--v2g-ink) !important;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.75rem !important;
            font-variant-numeric: tabular-nums;
        }

        /* 区块眉标（现代中文无衬线 + 左侧细绿标，告别等宽中文字体回退） */
        .v2g-kicker {
            font-family: var(--v2g-sans);
            font-size: 0.84rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            color: #1F2937;
            border-left: 2.5px solid var(--v2g-accent);
            padding-left: 0.5rem;
            line-height: 1.25;
            margin: 0.35rem 0 0.7rem 0;
        }

        /* 预设情景卡片：桌面端按同列弹性拉齐等高（任意宽屏/iframe下零高度差），移动端自动全宽竖排 */
        @media (min-width: 641px) {
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) {
                align-items: stretch !important;
            }
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) > div[data-testid="stColumn"],
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) > div[data-testid="stColumn"] > div,
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) [data-testid="stVerticalBlock"],
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) [data-testid="stElementContainer"]:has(.v2g-preset-card),
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) [data-testid="stElementContainer"]:has(.v2g-preset-card) div:has(.v2g-preset-card) {
                display: flex !important;
                flex-direction: column !important;
                flex: 1 1 auto !important;
            }
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) [data-testid="stElementContainer"]:has(button) {
                flex: 0 0 auto !important;
            }
            div[data-testid="stHorizontalBlock"]:has(.v2g-preset-card) .v2g-preset-card {
                flex: 1 1 auto !important;
            }
        }
        .v2g-preset-card {
            background: var(--v2g-surface);
            border: 1px solid var(--v2g-border);
            border-radius: 6px;
            padding: 1.05rem 1.15rem 0.95rem 1.15rem;
            min-height: 158px;
            flex: 1 1 auto;
            width: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
            margin-bottom: 0.45rem;
        }
        .v2g-preset-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin-bottom: 0.55rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid #EEF1F3;
        }
        .v2g-preset-idx {
            font-family: var(--v2g-mono);
            font-size: 0.74rem;
            font-weight: 700;
            color: var(--v2g-accent);
        }
        .v2g-preset-tag {
            font-family: var(--v2g-mono);
            font-size: 0.70rem;
            color: var(--v2g-subtle);
            letter-spacing: 0.04em;
        }
        .v2g-preset-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--v2g-ink);
            margin: 0 0 0.35rem 0;
        }
        .v2g-preset-desc {
            font-size: 0.83rem;
            color: var(--v2g-muted);
            line-height: 1.5;
            margin: 0;
        }
        .v2g-preset-meta {
            margin-top: 0.75rem;
            padding-top: 0.5rem;
            border-top: 1px dashed var(--v2g-border);
            font-family: var(--v2g-sans);
            font-variant-numeric: tabular-nums;
            font-size: 0.76rem;
            font-weight: 500;
            color: var(--v2g-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* 按钮克制直角化 + 次级细线按钮区分层级 */
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"],
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
            padding-top: 0.46rem;
            padding-bottom: 0.46rem;
            box-shadow: none;
            border: 1px solid var(--v2g-accent);
        }
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"] {
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
            padding-top: 0.46rem;
            padding-bottom: 0.46rem;
            background: var(--v2g-surface);
            color: var(--v2g-accent);
            border: 1px solid var(--v2g-accent);
            box-shadow: none;
        }
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"]:hover {
            background: var(--v2g-accent-soft);
        }
        div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover,
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            filter: brightness(0.94);
        }

        /* 参数键值对板 */
        .v2g-kv-panel {
            background: var(--v2g-surface);
            border: 1px solid var(--v2g-border);
            border-radius: 6px;
            padding: 0.15rem 0.95rem;
            margin-bottom: 0.85rem;
        }
        .v2g-kv-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 1rem;
            padding: 0.52rem 0;
            border-bottom: 1px solid #EEF1F3;
            font-size: 0.84rem;
        }
        .v2g-kv-row:last-child {
            border-bottom: none;
        }
        .v2g-kv-key {
            color: var(--v2g-muted);
        }
        .v2g-kv-val {
            font-family: var(--v2g-sans);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--v2g-ink);
            text-align: right;
        }

        /* 单车状态条 */
        .v2g-veh-strip {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.5rem;
            background: var(--v2g-surface);
            border: 1px solid var(--v2g-border);
            border-radius: 6px;
            padding: 0.65rem 0.9rem;
            margin: 0.35rem 0 0.75rem 0;
        }
        @media (max-width: 960px) {
            .v2g-veh-strip {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }
        @media (max-width: 640px) {
            .v2g-veh-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        /* 移动端自适应精修 */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 2.8rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-bottom: 1.8rem;
            }
            .v2g-masthead-title {
                font-size: 1.2rem;
            }
            .v2g-masthead-telemetry,
            .v2g-meta-item,
            .v2g-section-meta,
            .v2g-preset-meta {
                white-space: normal;
            }
            .v2g-section-bar {
                flex-direction: column;
                align-items: flex-start;
                gap: 0.25rem;
            }
            .v2g-preset-card {
                min-height: auto;
            }
            .stTabs [data-baseweb="tab-list"] {
                gap: 0.85rem;
                overflow-x: auto;
                flex-wrap: nowrap;
                scrollbar-width: none;
            }
        }
        .v2g-veh-cell-k {
            font-size: 0.72rem;
            color: var(--v2g-subtle);
            margin-bottom: 0.1rem;
        }
        .v2g-veh-cell-v {
            font-family: var(--v2g-sans);
            font-variant-numeric: tabular-nums;
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--v2g-ink);
        }

        /* 过期参数提示条 */
        .v2g-stale-banner {
            background: var(--v2g-warn-bg);
            border: 1px solid #F3D19C;
            border-left: 3px solid var(--v2g-warn-border);
            color: #92400E;
            border-radius: 4px;
            padding: 0.55rem 0.9rem;
            margin-bottom: 0.85rem;
            font-size: 0.84rem;
            font-weight: 500;
        }

        /* 空状态简明提示 */
        .v2g-empty-note {
            background: var(--v2g-surface);
            border: 1px dashed var(--v2g-border-strong);
            border-radius: 6px;
            padding: 1.1rem 1.25rem;
            color: var(--v2g-muted);
            font-size: 0.86rem;
        }

        /* 侧边栏紧凑间距 + 底部操作按钮吸底可见，消除顶部多余留白 */
        section[data-testid="stSidebar"] {
            background: var(--v2g-surface);
            border-right: 1px solid var(--v2g-border);
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            min-height: 2.4rem;
            padding: 0.35rem 0.75rem 0 0.75rem;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 0.45rem;
            padding-bottom: 1.5rem;
        }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.55rem;
        }
        section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(button[kind="primary"]) {
            position: sticky;
            bottom: 0;
            z-index: 20;
            background: var(--v2g-surface);
            padding: 0.55rem 0 0.65rem 0;
            border-top: 1px solid var(--v2g-border);
            margin-top: 0.45rem;
        }
        .v2g-side-brand {
            font-family: var(--v2g-mono);
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            color: var(--v2g-accent);
            margin-bottom: 0.08rem;
        }
        .v2g-side-title {
            font-size: 1.00rem;
            font-weight: 700;
            color: var(--v2g-ink);
            margin: 0 0 0.35rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid var(--v2g-border);
        }
        .v2g-side-section {
            font-family: var(--v2g-sans);
            font-variant-numeric: tabular-nums;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: #334155;
            margin: 0.75rem 0 0.25rem 0;
            padding-top: 0.65rem;
            padding-bottom: 0.45rem;
            border-top: 1px solid var(--v2g-border);
        }
        .v2g-side-section.is-first {
            margin-top: 0.35rem;
            padding-top: 0;
            padding-bottom: 0.45rem;
            border-top: none;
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
def cached_beijing_stations(base_dir: str | None = None) -> pd.DataFrame:
    return load_beijing_stations(base_dir=base_dir)


@st.cache_data(show_spinner=False)
def cached_beijing_day(date: str, base_dir: str | None = None) -> pd.DataFrame:
    return load_beijing_orders(date=date, base_dir=base_dir)


@st.cache_resource(show_spinner=False)
def _auto_sync_modelscope_dataset(dataset_id: str, revision: str) -> tuple[str | None, str | None]:
    """进程内只同步一次 ModelScope 数据集, 返回 (目录, 错误信息)."""
    try:
        dest = sync_modelscope_dataset(dataset_id, revision=revision or None)
        return str(dest), None
    except Exception as exc:  # noqa: BLE001 - 将任意同步失败展示给用户
        return None, str(exc)


def _maybe_sync_dataset(status: DataStatus) -> str | None:
    """数据未就绪且配置了 V2G_MODELSCOPE_DATASET 时触发同步, 返回错误信息."""
    dataset_id = os.environ.get("V2G_MODELSCOPE_DATASET", "").strip()
    if status.status == "ready" or not dataset_id:
        return None
    revision = os.environ.get("V2G_MODELSCOPE_REVISION", "").strip()
    with st.spinner("正在从 ModelScope 数据集同步数据……"):
        _dir, err = _auto_sync_modelscope_dataset(dataset_id, revision)
    return err


@st.cache_resource(show_spinner=False)
def _auto_materialize_lfs(kind: str, target_strs: tuple[str, ...]) -> tuple[bool, str]:
    """进程内只自动尝试拉取一次 Git LFS 实体文件."""
    return materialize_lfs_targets(
        [Path(s) for s in target_strs],
        dataset_kind="beijing" if kind == "beijing" else "elaad",
    )


def _maybe_materialize_lfs(kind: str, status: DataStatus) -> str | None:
    """检测到 LFS 指针时自动尝试拉取实体, 失败时返回原因说明."""
    if status.status != "lfs_pointer":
        return None
    targets = status.lfs_candidates or ((status.path,) if status.path else ())
    if not targets:
        return None
    label = "北京订单" if kind == "beijing" else "ElaadNL"
    with st.spinner(f"正在拉取 {label} 实体数据……"):
        ok, msg = _auto_materialize_lfs(kind, tuple(str(p) for p in targets))
    return None if ok else msg


def _lfs_paths_text(status: DataStatus) -> str:
    paths = status.lfs_candidates or ((status.path,) if status.path else ())
    return "；".join(str(p) for p in paths)


def _search_hint(status: DataStatus) -> str:
    searched = "；".join(str(p) for p in status.searched[:6])
    return (
        f"已查找：{searched}。可设置环境变量 V2G_DATA_DIR、V2G_BEIJING_DIR、"
        "V2G_MODELSCOPE_STUDIO 或 V2G_MODELSCOPE_DATASET 指定数据来源。"
    )


@st.cache_data(show_spinner=False)
def cached_battery_profile(path_str: str, mtime: float) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


def _beijing_status() -> DataStatus:
    return diagnose_beijing_data()


def _beijing_available() -> bool:
    return _beijing_status().status == "ready"


def _elaad_status() -> DataStatus:
    return diagnose_elaad_data()


def _elaad_file() -> Path | None:
    st_ = _elaad_status()
    return st_.path if st_.status == "ready" else None


def _acn_cached_file() -> Path | None:
    return resolve_acn_file()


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
        "cfg_n_vehicles": 20,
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
        return fleet, "合成车队"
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
        return fleet, f"ElaadNL ({elaad_date})"
    if source == "acn":
        path = _acn_cached_file()
        if path is None:
            raise AcnDataError("尚未获取 ACN 数据；请设置 ACN_TOKEN 或使用 CLI fetch-acn")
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
        return fleet, f"ACN-Data ({acn_date})"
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
# 页眉、KPI 与表格组件
# ----------------------------------------------------------------------
def _render_masthead(run_data: dict[str, Any] | None, primary_result: SimulationResult | None = None) -> None:
    if run_data is None:
        telemetry = "求解器 <b>HiGHS MILP</b> · 步长 <b>15 min</b> · 状态 <b>待运行</b>"
        meta_items = [
            ("默认数据源", "合成车队"),
            ("默认电价", APP_CONFIG.simulation.default_tariff),
            ("默认策略", STRATEGY_LABELS.get(APP_CONFIG.simulation.default_strategy, "robust")),
        ]
    else:
        p = run_data["params"]
        fleet: FleetDay = run_data["fleet"]
        if primary_result is not None:
            solve_s = float(primary_result.metrics.get("solve_time_s", 0.0))
            solve_cnt = int(primary_result.metrics.get("solve_count", 0))
            telemetry = f"求解耗时 <b>{solve_s:.2f} s</b> · <b>{solve_cnt} 次 MILP</b> · 变压器上限 <b>{fleet.site_limit_kw:.0f} kW</b>"
        else:
            telemetry = f"变压器上限 <b>{fleet.site_limit_kw:.0f} kW</b>"
        meta_items = [
            ("数据", run_data["source_label"]),
            ("电价", run_data["tariff"].name),
            ("车队", f"{len(fleet.vehicles)} 辆 / {p['chemistry']}"),
            ("策略", STRATEGY_LABELS.get(p["strategy"], p["strategy"])),
            ("模式", "MPC" if p["mpc"] else "日前"),
            ("调峰", f"{p['peak_incentive']:.1f} 元/kW/日"),
        ]
    meta_html = "".join(
        f'<span class="v2g-meta-item">{k}<b>{v}</b></span>' for k, v in meta_items
    )
    st.markdown(
        f'<div class="v2g-masthead">'
        f'<div class="v2g-masthead-top">'
        f'<div>'
        f'<div class="v2g-masthead-kicker">V2G FLEET DISPATCH · MULTI-OBJECTIVE OPTIMIZATION</div>'
        f'<div class="v2g-masthead-title">V2G 车队多目标优化调度系统</div>'
        f'</div>'
        f'<div class="v2g-masthead-telemetry">{telemetry}</div>'
        f'</div>'
        f'<div class="v2g-meta-bar">{meta_html}</div>'
        f'</div>',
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

    b0_note = (
        "B0 无序基线"
        if result.strategy == "uncontrolled"
        else (f"较 B0 降 {b0_delta:.1f} 元" if b0_delta >= 0 else f"较 B0 增 {-b0_delta:.1f} 元")
    )
    v1g_cls = "is-good" if v1g_delta > 0.05 else ("is-bad" if v1g_delta < -0.05 else "")
    v1g_note = "优于单向谷充" if v1g_delta > 0.05 else ("持平单向谷充" if abs(v1g_delta) <= 0.05 else "高于单向谷充")
    sf_alert = avoidable_sf > 1e-4

    fifth = (
        (
            "调峰容量结算",
            f"{peak_inc_rev:+.1f}",
            "元/日",
            f"电池退化 {deg_cost:.1f} 元",
            "is-good" if peak_inc_rev > 0.05 else ("is-bad" if peak_inc_rev < -0.05 else ""),
            False,
        )
        if peak_inc_rate > 0
        else ("电池退化成本", f"{deg_cost:.1f}", "元/日", f"累计 {efc_total:.2f} EFC", "", False)
    )
    items = [
        ("车队总净成本", f"{total_cost:.1f}", "元/日", b0_note, "", False),
        ("较 V1G 净节省", f"{v1g_delta:+.1f}", "元/日", v1g_note, v1g_cls, False),
        ("峰值削减率", f"{peak_red:+.1f}", "%", f"站点峰值 {peak_kw:.1f} kW", "is-good" if peak_red > 0.05 else "", False),
        ("SOC 达标率", f"{sat_pct:.1f}", "%", f"可避免缺口 {avoidable_sf:.1f} kWh", "is-bad" if sf_alert else "", sf_alert),
        fifth,
    ]
    cells_html = "".join(
        f'<div class="v2g-kpi-cell{" is-alert" if is_alert else ""}">'
        f'<div class="v2g-kpi-label">{label}</div>'
        f'<div class="v2g-kpi-main">'
        f'<span class="v2g-kpi-val {val_cls}">{val}{"%" if unit == "%" else ""}</span>'
        f'{"" if unit == "%" else f"<span class=v2g-kpi-unit>{unit}</span>"}'
        f'</div>'
        f'<div class="v2g-kpi-sub{" is-bad" if is_alert else ""}">{sub}</div>'
        f'</div>'
        for label, val, unit, sub, val_cls, is_alert in items
    )
    st.markdown(f'<div class="v2g-kpi-strip">{cells_html}</div>', unsafe_allow_html=True)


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
    with st.expander("术语与符号口径", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {"符号": "SOC", "含义": "电池剩余电量比例（0–100%）"},
                    {"符号": "DoD", "含义": "单次循环放电深度，经雨流计数提取"},
                    {"符号": "λ_thr", "含义": "电池侧吞吐折旧单价（元/kWh），λ_thr = λ_dis / 2"},
                    {"符号": "1-α", "含义": "离网时间分位数鲁棒覆盖率"},
                    {"符号": "EFC", "含义": "等效满循环次数，电池侧总吞吐 / (2 × 容量)"},
                    {"符号": "V1G / V2G", "含义": "V1G 单向谷时充电；V2G 双向充放电"},
                    {"符号": "MILP / MPC", "含义": "混合整数线性规划；滚动时域重优化"},
                    {"符号": "ε-约束", "含义": "限定退化成本上限 f2 最小化净成本 f1，扫描 Pareto 前沿"},
                ]
            ),
            width="stretch",
            hide_index=True,
            key=f"{key_prefix}_glossary_table",
        )


PROVENANCE_COLUMN_CONFIG = {
    "项目": st.column_config.TextColumn("项目", width=70),
    "取值 / 说明": st.column_config.TextColumn("取值 / 说明", width="large"),
}

SUMMARY_COLUMN_CONFIG = {
    "较V1G节省(元)": st.column_config.NumberColumn(
        "较V1G节省(元)",
        format="%+.1f",
        help="V1G 总净成本 − 当前策略总净成本；正值表示更省，负值表示更贵",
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
                {"项目": "当前策略", "取值 / 说明": result.label},
                {"项目": "鲁棒缓冲", "取值 / 说明": f"{result.metrics.get('buffer_steps')} 步（{int(result.metrics.get('buffer_steps', 0)) * 15} min）"},
                {"项目": "退化成本 λ_thr", "取值 / 说明": f"{result.metrics.get('lambda_thr', 0):.3f} 元/kWh 吞吐"},
                {"项目": "调峰结算", "取值 / 说明": f"{result.metrics.get('peak_incentive_cny_per_kw_day', 0):.2f} 元/kW/日（合成）"},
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
    if BATTERY_PROFILE_PATH.exists():
        try:
            profile = cached_battery_profile(
                str(BATTERY_PROFILE_PATH), BATTERY_PROFILE_PATH.stat().st_mtime
            )
            with st.expander("实车电池工况画像（长安 300EV · 120 万行雨流统计）", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("有效采样行", f"{profile.get('valid_rows', 0):,}", delta=f"{profile.get('time_span_days', 0):.0f} 天", delta_color="off")
                c2.metric("雨流循环数", f"{profile.get('rainflow_cycles', 0):,.0f}", delta=f"{profile.get('equivalent_full_cycles', 0):.1f} EFC", delta_color="off")
                c3.metric("DoD 中位 / 均值", f"{profile.get('dod_median', 0) * 100:.1f}% / {profile.get('dod_mean', 0) * 100:.1f}%", delta="66.7% < 5% DoD", delta_color="off")
                c4.metric("温度 / p95 功率", f"{profile.get('temperature_min_c', 0):.0f}~{profile.get('temperature_max_c', 0):.0f} °C", delta=f"{profile.get('power_kw_p95', 0):.1f} kW", delta_color="off")
                st.plotly_chart(
                    battery_profile_figure(profile),
                    width="stretch",
                    config={"displayModeBar": False},
                    key=f"{key_prefix}_battery_profile_chart",
                )
                st.caption("来源：Liu et al., Nature Communications (2025)，CC BY-NC-ND 4.0（聚合统计，无 SOH 标签）。")
        except Exception:
            pass

    if BATICM_PROFILE_PATH.exists():
        try:
            baticm = cached_battery_profile(
                str(BATICM_PROFILE_PATH), BATICM_PROFILE_PATH.stat().st_mtime
            )
            ds = baticm.get("dataset", {})
            fs = baticm.get("fleet_summary", {})
            cd = baticm.get("capacity_degradation", {})
            mv = baticm.get("model_validation", {})
            with st.expander(
                f"实车多车退化与起始 SOC 校验（BatICM · {ds.get('n_vehicles', 20)} 辆北汽 EU500 · CATL NCM）",
                expanded=False,
            ):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "真实充电会话",
                    f"{fs.get('total_sessions', 0):,}",
                    delta=f"{ds.get('n_vehicles', 20)} 车 · 均 {fs.get('mean_span_days', 0):.0f} 天",
                    delta_color="off",
                )
                s0_med = (fs.get("soc_start", {}).get("p50") or 0.0) * 100.0
                dsoc_med = (fs.get("delta_soc", {}).get("p50") or 0.0) * 100.0
                c2.metric(
                    "起始 SOC / 单次充深",
                    f"{s0_med:.1f}% / {dsoc_med:.1f}%",
                    delta=f"p95 倍率 {fs.get('c_rate_p95', 0):.2f} C",
                    delta_color="off",
                )
                init_ah = cd.get("initial_capacity_ah_mean") or 0.0
                final_ah = cd.get("final_capacity_ah_mean") or 0.0
                c3.metric(
                    "实测容量衰减（均）",
                    f"{init_ah:.1f} → {final_ah:.1f} Ah",
                    delta=f"降 {(cd.get('observed_loss_vs_nominal_mean') or 0.0) * 100:.1f}% 标称",
                    delta_color="off",
                )
                pred_tot = (mv.get("predicted_total_loss_mean") or 0.0) * 100.0
                ratio_med = mv.get("pred_to_obs_ratio_median")
                c4.metric(
                    "NMC 模型预测衰减",
                    f"{pred_tot:.1f}%",
                    delta=f"预测/实测中位比 {ratio_med:.2f}" if ratio_med is not None else "量级校验",
                    delta_color="off",
                )
                col_l, col_r = st.columns(2)
                with col_l:
                    st.plotly_chart(
                        baticm_capacity_figure(baticm),
                        width="stretch",
                        config={"displayModeBar": False},
                        key=f"{key_prefix}_baticm_cap_chart",
                    )
                with col_r:
                    st.plotly_chart(
                        baticm_soc_start_figure(baticm),
                        width="stretch",
                        config={"displayModeBar": False},
                        key=f"{key_prefix}_baticm_soc_chart",
                    )
                st.caption(
                    "来源：Deng et al., Applied Energy 339 (2023), 120954，MIT 许可（引用原论文；商用运营 NCM 实车，仅作到达 SOC 先验与退化量级校核）。"
                )
        except Exception:
            pass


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
        status_box.write("1/3 构建车队与电价")
    if progress_bar is not None:
        progress_bar.progress(0.08, text="构建车队与电价")

    tariff_info = None
    if source == "beijing":
        if not beijing_date or not beijing_station:
            raise ValueError("北京数据源需要选择日期与站点")
        bj_dir = _beijing_status().path
        bj_dir_str = str(bj_dir) if bj_dir is not None else None
        day_orders = cached_beijing_day(beijing_date, bj_dir_str)
        window = filter_to_day_window(day_orders, beijing_date, day_start_hour=8)
        stations = cached_beijing_stations(bj_dir_str)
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
        source_label = f"北京 {beijing_station} / {beijing_date}"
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
        status_box.write("2/3 标定折旧单价与鲁棒缓冲")
    if progress_bar is not None:
        progress_bar.progress(0.22, text="标定折旧单价与鲁棒缓冲")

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
            progress_bar.progress(min(frac, 1.0), text=f"{label}（{step_done}/{step_total}）")

    if status_box is not None:
        status_box.write(f"3/3 求解 {total_strats} 组策略闭环仿真")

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
        progress_bar.progress(1.0, text="完成")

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
        st.markdown(
            '<div class="v2g-side-brand">CONTROL PANEL</div>'
            '<div class="v2g-side-title">调度参数配置</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="v2g-side-section is-first">01 / 数据源</div>', unsafe_allow_html=True)
        source = st.selectbox(
            "数据源",
            ["synthetic", "elaad", "acn", "beijing"],
            key="cfg_source",
            label_visibility="collapsed",
            format_func=lambda x: {
                "synthetic": "合成车队（离线）",
                "elaad": "ElaadNL 公开会话",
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
            elaad_status = _elaad_status()
            lfs_err = _maybe_materialize_lfs("elaad", elaad_status)
            if elaad_status.status == "lfs_pointer":
                elaad_status = _elaad_status()
            sync_err = _maybe_sync_dataset(elaad_status)
            if sync_err:
                st.error(f"ModelScope 数据集同步失败：{sync_err}")
            if elaad_status.status != "ready":
                elaad_status = _elaad_status()
            path = elaad_status.path if elaad_status.status == "ready" else None
            if path is None:
                if elaad_status.status == "lfs_pointer":
                    detail = f"自动拉取失败：{lfs_err}。" if lfs_err else ""
                    st.error(
                        f"检测到 Git LFS 指针文件而非实体数据：{_lfs_paths_text(elaad_status)}。"
                        f"{detail}请点击下方在线下载，或设置环境变量 V2G_MODELSCOPE_STUDIO（如 用户名/创空间名）。"
                    )
                st.warning("尚未下载 ElaadNL 数据（约 4.7 MB）。")
                st.caption(_search_hint(elaad_status))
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
                    format_func=lambda d: f"{d}（{int(counts.loc[d])} 条）",
                )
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
                        format_func=lambda d: f"{d}（{int(dates.loc[d])} 条）",
                    )
            elif token:
                site = st.selectbox("站点", ["caltech", "jpl", "office001"])
                if st.button("拉取 ACN 会话（前 5 页）", width="stretch"):
                    try:
                        with st.spinner("拉取 ACN API……"):
                            raw = fetch_acn_sessions(site=site, max_pages=5)
                            clean = clean_acn_sessions(raw, site=site)
                            acn_dir = get_writable_data_dir()
                            clean.to_csv(acn_dir / "acn_sessions.csv", index=False, encoding="utf-8-sig")
                        st.rerun()
                    except AcnDataError as exc:
                        st.error(str(exc))
            else:
                st.info("需设置环境变量 ACN_TOKEN，或运行 CLI fetch-acn。")
        elif source == "beijing":
            bj_status = _beijing_status()
            lfs_err = _maybe_materialize_lfs("beijing", bj_status)
            if bj_status.status == "lfs_pointer":
                bj_status = _beijing_status()
            sync_err = _maybe_sync_dataset(bj_status)
            if sync_err:
                st.error(f"ModelScope 数据集同步失败：{sync_err}")
            if bj_status.status != "ready":
                bj_status = _beijing_status()
            if bj_status.status == "lfs_pointer":
                detail = f"自动拉取失败：{lfs_err}。" if lfs_err else ""
                st.error(
                    f"检测到 Git LFS 指针文件而非实体数据：{_lfs_paths_text(bj_status)}。"
                    f"{detail}请设置环境变量 V2G_MODELSCOPE_STUDIO（如 用户名/创空间名）或 V2G_MODELSCOPE_DATASET。"
                )
                st.caption(_search_hint(bj_status))
            elif bj_status.status == "zip_only":
                st.error(
                    f"仅找到压缩包：{bj_status.path}，请解压为 orders_*_public.parquet 与 stations_public.parquet。"
                )
            elif bj_status.status != "ready":
                st.error("缺少北京数据目录：data/raw/other/beijing_public_charging/")
                st.caption(_search_hint(bj_status))
            else:
                bj_dir_str = str(bj_status.path)
                all_dates = ["2025-01-15", "2025-01-16", "2025-07-15", "2025-07-16"]
                months = available_order_months(bj_status.path)
                date_options = [d for d in all_dates if d[:7] in months] or all_dates
                beijing_date = st.selectbox("北京日期", date_options)
                beijing_ac_only = st.checkbox("仅交流桩（可 V2G）", value=True)
                try:
                    day_orders = cached_beijing_day(beijing_date, bj_dir_str)
                    window = filter_to_day_window(day_orders, beijing_date, day_start_hour=8)
                    stations = cached_beijing_stations(bj_dir_str)
                    counts = station_session_counts(
                        window, stations, ac_only=beijing_ac_only, min_sessions=5
                    )
                    if counts.empty:
                        st.warning("该日期 08:00—次日 08:00 无可用站点。")
                    else:
                        options = counts.head(30)["station_id"].tolist()
                        labels = {
                            str(r["station_id"]): (
                                f"{r['station_id']} | {r.get('construction_site', '')} | "
                                f"{int(r.get('ac_sessions', 0))} 交流 / {int(r.get('charging_gun_num', 0))} 枪"
                            )
                            for _, r in counts.head(30).iterrows()
                        }
                        beijing_station = st.selectbox(
                            "站点", options, format_func=lambda x: labels.get(str(x), str(x))
                        )
                except BeijingDataError as exc:
                    st.error(str(exc))

        st.markdown('<div class="v2g-side-section">02 / 车队与电价</div>', unsafe_allow_html=True)
        # 保持第一个 slider 为车队规模，兼容自动化测试
        n_vehicles = st.slider("车队规模（辆）", 5, 40, step=5, key="cfg_n_vehicles")
        tariff_names = cached_tariff_names()
        tariff_name = st.selectbox(
            "电价场景",
            tariff_names,
            key="cfg_tariff",
            disabled=(source == "beijing"),
            format_func=lambda x: TARIFF_DISPLAY_NAMES.get(x, x),
            help="北京数据源自动由当日订单加权推导充电价",
        )
        chemistry = st.selectbox("电池化学体系", ["LFP", "NMC"], key="cfg_chemistry")
        participation = st.slider("用户参与率", 0.2, 1.0, step=0.1, key="cfg_participation")
        bidirectional = st.slider("双向桩比例", 0.0, 1.0, step=0.1, key="cfg_bidirectional")

        st.markdown('<div class="v2g-side-section">03 / 策略与经济性</div>', unsafe_allow_html=True)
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
            help="分位数鲁棒覆盖率 1-α；越高越保守",
        )
        peak_incentive = st.slider(
            "调峰容量结算 (元/kW/日)",
            0.0,
            5.0,
            step=0.5,
            key="cfg_peak_incentive",
            help="合成情景参数，默认 0；非真实市场报价",
        )
        mpc_enabled = st.checkbox("启用滚动 MPC", key="cfg_mpc")

        with st.expander("高级参数", expanded=False):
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
                        help="按 80% DoD 参考循环寿命计算的固定单价",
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
                            help="按本轮实际循环 DoD 中位数标定",
                        )
                    else:
                        st.text_input(
                            "当前吞吐单价 (元/kWh)",
                            value=f"运行后标定（参考 {ref_thr:.3f}）",
                            disabled=True,
                            key=f"cfg_lambda_disp_dod_pending_{chemistry}",
                            help="运行参考调度后按 DoD 自动标定",
                        )
            shortfall_penalty = st.slider(
                "可避免缺口罚金 (元/kWh)",
                0.0,
                15.0,
                step=1.0,
                key="cfg_shortfall_penalty",
                help="仅在评估层计罚可避免缺口，不松弛 MILP 硬约束",
            )
            include_oracle = st.checkbox(
                "包含 B5 Oracle 对照",
                key="cfg_include_oracle",
                help="额外求解完美信息上界",
            )
            seed = st.number_input("随机种子", min_value=0, max_value=99999, step=1, key="cfg_seed")

        run = st.button("运行仿真", type="primary", width="stretch")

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

    primary_for_masthead = None
    if run_data is not None:
        r_map = run_data["results"]
        ds = run_data["params"]["strategy"]
        if ds not in r_map:
            ds = "robust" if "robust" in r_map else next(iter(r_map))
        primary_for_masthead = r_map[ds]

    _render_masthead(run_data, primary_for_masthead)

    if should_run:
        try:
            with st.status("正在求解闭环调度……", expanded=True) as status:
                pbar = st.progress(0.0, text="初始化")
                run_data = _run_scenario(params, status_box=status, progress_bar=pbar)
                st.session_state["v2g_run"] = run_data
                st.session_state.pop("v2g_pareto", None)
                status.update(label="求解完成", state="complete", expanded=False)
            st.rerun()
        except Exception as exc:  # pragma: no cover - UI 保护
            st.error(f"仿真失败：{exc}")

    # 参数变更提醒
    if run_data is not None:
        if _params_comparable(params) != _params_comparable(run_data["params"]):
            st.markdown(
                '<div class="v2g-stale-banner">'
                "左侧参数已修改，当前展示为上次运行结果；点击「运行仿真」刷新。"
                "</div>",
                unsafe_allow_html=True,
            )

    tab_overview, tab_scenario, tab_dispatch, tab_vehicle, tab_pareto, tab_data = st.tabs(
        ["总览", "场景与电价", "调度结果", "单车分析", "Pareto 前沿", "数据与假设"]
    )

    # ------------------------------------------------------------------
    # 未运行态
    # ------------------------------------------------------------------
    if run_data is None:
        with tab_overview:
            st.markdown('<div class="v2g-kicker">预设情景</div>', unsafe_allow_html=True)
            presets = [
                {
                    "key": "preset_gd_default",
                    "idx": "01",
                    "tag": "BASELINE",
                    "title": "广东基准情景",
                    "desc": "无调峰补贴，核验分时电价下的成本与达标率基线。",
                    "meta": "20 辆 LFP · gd_2026 · 调峰 0 元/kW/日",
                    "button": "运行广东基准",
                    "overrides": {"cfg_peak_incentive": 0.0, "cfg_chemistry": "LFP"},
                },
                {
                    "key": "preset_gd_peak",
                    "idx": "02",
                    "tag": "PEAK SHAVING",
                    "title": "调峰补偿情景",
                    "desc": "开启 2 元/kW/日 合成调峰结算，检验削峰与净增收。",
                    "meta": "20 辆 LFP · gd_2026 · 调峰 2 元/kW/日",
                    "button": "运行调峰补偿",
                    "overrides": {"cfg_peak_incentive": 2.0, "cfg_chemistry": "LFP"},
                },
                {
                    "key": "preset_nmc",
                    "idx": "03",
                    "tag": "DEGRADATION",
                    "title": "NMC 退化对照",
                    "desc": "切换三元电池高折旧参数，观察寿命约束对放电的抑制。",
                    "meta": "20 辆 NMC · gd_2026 · 调峰 0 元/kW/日",
                    "button": "运行 NMC 对照",
                    "overrides": {"cfg_peak_incentive": 0.0, "cfg_chemistry": "NMC"},
                },
            ]
            for idx, (col, item) in enumerate(zip(st.columns(3), presets)):
                with col:
                    st.markdown(
                        f'<div class="v2g-preset-card">'
                        f'<div>'
                        f'<div class="v2g-preset-head">'
                        f'<span class="v2g-preset-idx">{item["idx"]}</span>'
                        f'<span class="v2g-preset-tag">{item["tag"]}</span>'
                        f'</div>'
                        f'<div class="v2g-preset-title">{item["title"]}</div>'
                        f'<p class="v2g-preset-desc">{item["desc"]}</p>'
                        f'</div>'
                        f'<div class="v2g-preset-meta">{item["meta"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.button(
                        item["button"],
                        type="primary" if idx == 0 else "secondary",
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
            base_tariff = load_tariff(params["tariff"])
            base_sp = price_spread(base_tariff)
            st.markdown(
                f'<div class="v2g-section-bar">'
                f'<span class="v2g-kicker" style="margin:0;">当前电价基线（{base_tariff.name}）</span>'
                f'<span class="v2g-section-meta">'
                f'谷 {base_sp["charge_min"]:.3f} · 峰 {base_sp["charge_max"]:.3f} · '
                f'峰谷差 {base_sp["max_charge_spread"]:.3f} 元/kWh'
                f'</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                tariff_figure(base_tariff, start_hour=0),
                width="stretch",
                config={"displayModeBar": False},
                key="welcome_tariff_preview",
            )

        with tab_scenario:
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
            st.plotly_chart(tariff_figure(preview_tariff, start_hour=0), width="stretch", config={"displayModeBar": False}, key="preview_price_chart")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown('<div class="v2g-kicker">逐时电价表</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(preview_tariff.table(start_hour=0)), width="stretch", hide_index=True, key="preview_price_table")
            with c_right:
                st.markdown('<div class="v2g-kicker">电池与退化参数</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(preview_battery.table()), width="stretch", hide_index=True, key="preview_battery_table")
            _render_battery_profile_section("preview_scenario")

        with tab_dispatch:
            st.markdown('<div class="v2g-empty-note">尚未运行仿真。</div>', unsafe_allow_html=True)

        with tab_vehicle:
            st.markdown('<div class="v2g-empty-note">尚未运行仿真。</div>', unsafe_allow_html=True)

        with tab_pareto:
            st.markdown('<div class="v2g-empty-note">尚未运行仿真。</div>', unsafe_allow_html=True)

        with tab_data:
            st.markdown('<div class="v2g-kicker">数据来源与许可</div>', unsafe_allow_html=True)
            st.markdown(
                """
                | 数据源 | 范围 | 许可 |
                |---|---|---|
                | 合成车队 | 中国通勤场景（默认离线） | CC BY 4.0 |
                | ElaadNL | 荷兰办公停车场 55,379 条真实会话 | CC BY-NC-SA 4.0 |
                | ACN-Data | Caltech / JPL 真实会话（需 Token） | 仅教育/研究，不再分发 |
                | 北京公共充电 | 2025-01/07 交易订单（本地） | 原始数据不入库 |
                | 长安 300EV | 120.35 万行实车工况聚合统计 | CC BY-NC-ND 4.0 |
                """
            )
            _render_battery_profile_section("preview_data")
            _render_glossary("preview_data")
        return

    # ------------------------------------------------------------------
    # 已运行态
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
        st.plotly_chart(
            dispatch_figure(primary_result, fleet),
            width="stretch",
            config={"displayModeBar": False},
            key="overview_dispatch",
        )

        col1, col2 = st.columns([1.15, 1.0])
        with col1:
            st.markdown('<div class="v2g-kicker">场景溯源与口径</div>', unsafe_allow_html=True)
            st.dataframe(
                _provenance_table(fleet, primary_result),
                width="stretch",
                hide_index=True,
                column_config=PROVENANCE_COLUMN_CONFIG,
                key="overview_provenance",
            )
        with col2:
            st.markdown('<div class="v2g-kicker">折旧与风控参数</div>', unsafe_allow_html=True)
            dod_text = f"{calibration.dod_median * 100:.1f}%" if calibration.dod_median is not None else "无有效循环"
            cal_df = pd.DataFrame(
                [
                    {"项目": "DoD 中位数", "取值 / 说明": dod_text},
                    {"项目": "折旧 λ_thr", "取值 / 说明": f"{calibration.lambda_thr:.3f} 元/kWh（{calibration.ratio:.2f}× 基准）"},
                    {"项目": "防早走缓冲", "取值 / 说明": f"{run_data['buffer_steps'] * 15} min（保障率 {run_data['params']['coverage']:.0%}）"},
                    {"项目": "缺口罚金", "取值 / 说明": f"{run_data['opt_config'].shortfall_penalty:.1f} 元/kWh（仅罚可避免缺口）"},
                ]
            )
            st.dataframe(
                cal_df,
                width="stretch",
                hide_index=True,
                column_config=PROVENANCE_COLUMN_CONFIG,
                key="overview_cal_table",
            )
            if calibration.note:
                st.caption(calibration.note)
            if run_data["params"]["source"] != "synthetic":
                st.caption("真实数据当前为样本内标定；正式结论需按日期切分训练与测试。")

            st.markdown('<div class="v2g-kicker" style="margin-top:0.6rem;">本轮策略速览</div>', unsafe_allow_html=True)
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

        st.caption(f"来源：{tariff.source} ｜ 有效期：{tariff.valid_to}")
        if tariff_info:
            st.caption(
                f"北京订单推导：{tariff_info.get('rows_used', 0):,} 单 / "
                f"{tariff_info.get('kwh_used', 0):,.0f} kWh / "
                f"均价 {tariff_info.get('avg_charge_cny_per_kwh', 0):.3f} 元/kWh；"
                f"放电价 = {tariff_info.get('feedin_ratio', 0):.2f} × 电价（合成）。"
            )

        st.plotly_chart(tariff_figure(tariff, start_hour=start_hour), width="stretch", config={"displayModeBar": False}, key="scenario_price_chart")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown('<div class="v2g-kicker">逐时电价表</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame(tariff.table(start_hour=start_hour)),
                width="stretch",
                hide_index=True,
                key="scenario_price_table",
            )
        with col_r:
            st.markdown('<div class="v2g-kicker">电池与退化参数</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame(battery.table()),
                width="stretch",
                hide_index=True,
                key="scenario_battery_table",
            )
        _render_battery_profile_section("scenario")

    # Tab 3: 调度结果
    with tab_dispatch:
        st.markdown('<div class="v2g-kicker">多策略指标对比</div>', unsafe_allow_html=True)
        st.dataframe(
            format_suite_summary(results),
            width="stretch",
            hide_index=True,
            column_config=SUMMARY_COLUMN_CONFIG,
            key="dispatch_summary_table",
        )

        cmp_l, cmp_r = st.columns([1.25, 1.0])
        with cmp_l:
            st.markdown('<div class="v2g-kicker">站点净负荷叠加对比</div>', unsafe_allow_html=True)
            st.plotly_chart(
                strategy_load_comparison_figure(results, fleet),
                width="stretch",
                config={"displayModeBar": False},
                key="dispatch_load_compare",
            )
        with cmp_r:
            st.markdown('<div class="v2g-kicker">净成本构成拆解</div>', unsafe_allow_html=True)
            st.plotly_chart(
                cost_breakdown_figure(results),
                width="stretch",
                config={"displayModeBar": False},
                key="dispatch_cost_breakdown",
            )

        st.divider()
        selected = st.selectbox(
            "策略明细",
            list(results.keys()),
            format_func=lambda x: STRATEGY_LABELS.get(x, x),
            index=list(results.keys()).index(default_strategy),
            key="dispatch_strategy",
        )
        result = results[selected]
        _render_kpi_cards(result)
        st.plotly_chart(dispatch_figure(result, fleet), width="stretch", config={"displayModeBar": False}, key="dispatch_main_chart")

        st.markdown('<div class="v2g-kicker">在桩 SOC 热力图</div>', unsafe_allow_html=True)
        st.plotly_chart(soc_heatmap(result, fleet), width="stretch", config={"displayModeBar": False}, key="dispatch_soc_heatmap")

        with st.expander("逐时明细（96 时步）"):
            st.dataframe(result.steps, width="stretch", hide_index=True, key="dispatch_steps_table")
        with st.expander("车辆明细"):
            st.dataframe(result.vehicles, width="stretch", hide_index=True, key="dispatch_vehicles_table")

    # Tab 4: 单车分析
    with tab_vehicle:
        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.7, 1.0])
        with ctrl1:
            selected = st.selectbox(
                "策略",
                list(results.keys()),
                format_func=lambda x: STRATEGY_LABELS.get(x, x),
                index=list(results.keys()).index(default_strategy),
                key="vehicle_strategy",
            )
        result = results[selected]
        veh_map = {v.vehicle_id: v for v in fleet.vehicles}
        veh_rows = result.vehicles.set_index("车辆")

        with ctrl3:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            only_issue = st.checkbox("仅看早走 / 有缺口", value=False, key="vehicle_only_issue")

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
                st.caption("当前策略无提前离网或未达标车辆。")

        def _veh_label(vid: str) -> str:
            v = veh_map[vid]
            r = veh_rows.loc[vid]
            tags = []
            if v.departure_actual_step < v.departure_declared_step:
                tags.append("提前离网")
            elif v.departure_actual_step > v.departure_declared_step:
                tags.append("延后离网")
            sf = float(r["缺口 kWh"])
            tags.append(f"缺口 {sf:.1f} kWh" if sf > 1e-3 else "达标")
            dis = float(r["放电量 kWh"])
            if dis > 0.1:
                tags.append(f"放电 {dis:.1f} kWh")
            return f"{vid} · " + " / ".join(tags)

        with ctrl2:
            vid = st.selectbox("车辆", candidate_ids, format_func=_veh_label, key="vehicle_id")

        v = veh_map[vid]
        row = veh_rows.loc[vid]
        start_hour = int(fleet.metadata.get("day_start_hour", 0))
        arr_t = step_to_clock(v.arrival_step, fleet.dt_h, start_hour)
        dec_t = step_to_clock(v.departure_declared_step, fleet.dt_h, start_hour)
        act_t = step_to_clock(v.departure_actual_step, fleet.dt_h, start_hour)
        v2g_cap = "双向 V2G" if (v.willing and v.bidirectional) else ("单向桩" if not v.bidirectional else "未授权放电")

        veh_cells = [
            ("车辆编号", vid),
            ("电池容量", f"{v.capacity_kwh:.1f} kWh"),
            ("到达时刻", arr_t),
            ("声明离网", dec_t),
            ("实际离网", act_t),
            ("充放权限", v2g_cap),
        ]
        strip_html = "".join(
            f'<div><div class="v2g-veh-cell-k">{k}</div><div class="v2g-veh-cell-v">{val}</div></div>'
            for k, val in veh_cells
        )
        st.markdown(f'<div class="v2g-veh-strip">{strip_html}</div>', unsafe_allow_html=True)

        st.plotly_chart(vehicle_figure(result, fleet, vid, battery), width="stretch", config={"displayModeBar": False}, key="vehicle_chart")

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
        pc1, pc2, pc3 = st.columns([1.4, 1.4, 1.0])
        with pc1:
            n_points = st.slider("Pareto 扫描点数", 4, 8, 6, key="pareto_points_slider")
        with pc2:
            pareto_mode = st.selectbox(
                "求解方法",
                ["epsilon", "both"],
                format_func=lambda x: "ε-约束（推荐）" if x == "epsilon" else "ε-约束 + 加权和对照",
                key="pareto_method_select",
            )
        with pc3:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            calc_pareto = st.button("计算 Pareto 前沿", type="primary", width="stretch")

        if calc_pareto:
            try:
                methods = ("epsilon",) if pareto_mode == "epsilon" else ("epsilon", "weighted")
                with st.spinner("正在求解 Pareto 前沿……"):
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
                "选择非支配解",
                point_ids,
                index=default_idx,
                format_func=lambda pid: f"解 #{pid}（膝点）" if pid == knee_pid else f"解 #{pid}",
                key="pareto_point",
            )

            st.plotly_chart(
                pareto_figure(pr, selected_point_id=point_id),
                width="stretch",
                config={"displayModeBar": False},
                key="pareto_chart",
            )

            row = pr.points[pr.points["point_id"].astype(int) == int(point_id)].iloc[0]
            cols = st.columns(5)
            cols[0].metric("运行净成本 f1", f"{row['f1_cny']:.1f} 元/日")
            cols[1].metric("电池退化 f2", f"{row['f2_cny']:.1f} 元/日")
            cols[2].metric("车队总 EFC", f"{row['efc_total']:.2f}")
            cols[3].metric("站点峰值", f"{row['peak_import_kw']:.1f} kW")
            cols[4].metric("计划缺口", f"{row['shortfall_kwh']:.2f} kWh")

            if int(point_id) in pr.schedules:
                st.markdown(f'<div class="v2g-kicker" style="margin-top:0.85rem;">解 #{point_id} 日前计划调度</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    pareto_schedule_figure(pr.schedules[int(point_id)], fleet, int(point_id)),
                    width="stretch",
                    config={"displayModeBar": False},
                    key="pareto_schedule_chart",
                )

            st.markdown('<div class="v2g-kicker">非支配解明细</div>', unsafe_allow_html=True)
            st.dataframe(format_pareto_table(pr), width="stretch", hide_index=True, key="pareto_points_table")
            st.caption("口径：日前全时域静态解（固定使用本轮鲁棒缓冲与标定 λ_thr）。")
        else:
            st.markdown('<div class="v2g-empty-note">尚未计算 Pareto 前沿（固定使用本轮鲁棒缓冲与标定 λ_thr）。</div>', unsafe_allow_html=True)

    # Tab 6: 数据与假设
    with tab_data:
        st.markdown('<div class="v2g-kicker">场景溯源</div>', unsafe_allow_html=True)
        st.dataframe(
            _provenance_table(fleet, primary_result),
            width="stretch",
            hide_index=True,
            column_config=PROVENANCE_COLUMN_CONFIG,
            key="data_provenance_table",
        )

        c_truth, c_limits = st.columns(2)
        with c_truth:
            st.markdown('<div class="v2g-kicker">字段真实性</div>', unsafe_allow_html=True)
            st.markdown(
                """
                | 字段 | 来源 | 口径 |
                |---|---|---|
                | 到达/离网时间 | 真实 / 派生 | ACN / ElaadNL / 北京订单；无申报时构造声明离网 |
                | 期望 SOC | 真实 / 派生 / 合成 | ACN 请求量；ElaadNL 与北京由交付电量派生 |
                | 到达 SOC | 合成 | Beta(2.0, 2.5) 截断 |
                | 电池容量 | 合成 / 部分真实 | ElaadNL 仅 6.9% 非空 |
                | 参与意愿 / 双向桩 | 合成 | Bernoulli 采样 |
                | 基础负荷 | 合成 | 按车队规模比例缩放 |
                | 电价 | 真实 / 近似 / 推导 | 广东公告；江苏近似；美国合成；北京订单加权 |
                """
            )
        with c_limits:
            st.markdown('<div class="v2g-kicker">模型边界</div>', unsafe_allow_html=True)
            st.markdown(
                """
                - 离网时间不确定性用分位数鲁棒处理；需求偏差默认关闭。
                - 优化层用 DoD 标定的线性吞吐代理，评估层雨流 + 日历老化校核，不预测绝对 SOH。
                - 按计量点净进口/出口结算并施压变压器软约束，不含配网三相潮流。
                - 调峰容量结算默认 0，开启后为合成情景，不构成真实签约收益。
                """
            )

        _render_battery_profile_section("data")
        _render_glossary("data")

        st.divider()
        st.markdown('<div class="v2g-kicker">数据导出</div>', unsafe_allow_html=True)
        selected = st.selectbox(
            "导出策略",
            list(results.keys()),
            format_func=lambda x: STRATEGY_LABELS.get(x, x),
            index=list(results.keys()).index(default_strategy),
            key="export_strategy",
        )
        exp_result = results[selected]
        e1, e2, e3, e4 = st.columns(4)
        e1.download_button(
            "逐时调度 CSV",
            exp_result.steps.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"dispatch_{selected}.csv",
            mime="text/csv",
            width="stretch",
        )
        e2.download_button(
            "车辆明细 CSV",
            exp_result.vehicles.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"vehicles_{selected}.csv",
            mime="text/csv",
            width="stretch",
        )
        e3.download_button(
            "策略汇总 CSV",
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
            "场景配置 JSON",
            json.dumps(config_snapshot, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="scenario_config.json",
            mime="application/json",
            width="stretch",
        )
        pr_export: ParetoResult | None = st.session_state.get("v2g_pareto")
        if pr_export is not None and not pr_export.points.empty:
            st.download_button(
                "Pareto 前沿 CSV",
                pr_export.points.to_csv(index=False).encode("utf-8-sig"),
                file_name="pareto_front.csv",
                mime="text/csv",
            )


main()
