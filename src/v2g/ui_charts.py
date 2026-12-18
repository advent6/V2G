"""Streamlit 前端可视化图表与报表格式化模块.

统一图表视觉风格、时间轴格式化、中文表格口径与多维对比图。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import BatteryConfig
from .fleet import FleetDay
from .optimizer import Schedule
from .pareto import ParetoResult
from .simulation import STRATEGY_LABELS, SimulationResult, suite_summary
from .tariff import Tariff

# 使用中性参考日，配合 tickformat/hoverformat 仅展示 HH:MM，避免界面露出硬编码日期
_TIME_BASE = datetime(2000, 1, 1)

# 精密电网仪器色板（中性墨灰阶 + 单一深青主色 + 信号红告警/放电）
PALETTE = {
    "primary": "#0B5D56",
    "primary_light": "#2C7A73",
    "charge": "rgba(11, 93, 86, 0.30)",
    "charge_solid": "#374151",
    "discharge": "#C81E1E",
    "amber": "#6B7280",
    "violet": "#4B5563",
    "slate": "#52606D",
    "slate_light": "#9CA3AF",
    "limit": "#C81E1E",
    "grid": "#E6EAED",
    "text": "#111827",
    "muted": "#52606D",
    "valley_fill": "rgba(11, 93, 86, 0.08)",
    "soc_band": "rgba(11, 93, 86, 0.06)",
}

STRATEGY_COLORS: dict[str, str] = {
    "uncontrolled": "#9CA3AF",
    "v1g": "#4B5563",
    "deterministic": "#111827",
    "no_degradation": "#C81E1E",
    "robust": "#0B5D56",
    "oracle": "#6B7280",
}

STRATEGY_DASH: dict[str, str] = {
    "uncontrolled": "dash",
    "v1g": "solid",
    "deterministic": "dot",
    "no_degradation": "dashdot",
    "robust": "solid",
    "oracle": "dot",
}


def time_index(steps: int, dt_h: float = 0.25, start_hour: int = 0) -> pd.DatetimeIndex:
    """生成用于 Plotly 时间轴的等间隔索引。"""
    anchor = _TIME_BASE + pd.Timedelta(hours=int(start_hour))
    return pd.date_range(anchor, periods=steps, freq=f"{int(round(dt_h * 60))}min")


def step_to_clock(step: int, dt_h: float = 0.25, start_hour: int = 0) -> str:
    """把时段索引格式化为可读时刻（跨日加注次日）。"""
    total_min = int(round((int(start_hour) + step * dt_h) * 60))
    day_offset = total_min // (24 * 60)
    rem = total_min % (24 * 60)
    hh, mm = divmod(rem, 60)
    prefix = "次日 " if day_offset > 0 and int(start_hour) > 0 else ""
    return f"{prefix}{hh:02d}:{mm:02d}"


def _apply_base_layout(
    fig: go.Figure,
    *,
    height: int = 440,
    hovermode: str = "x unified",
    show_legend: bool = True,
    top_margin: int = 44,
) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.85)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif",
            size=12,
            color=PALETTE["text"],
        ),
        margin=dict(l=12, r=12, t=top_margin, b=16),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            font=dict(size=12, color=PALETTE["text"]),
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=False,
        linecolor="#CBD5E1",
        tickfont=dict(color=PALETTE["muted"]),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=True,
        zerolinecolor="#CBD5E1",
        linecolor="#CBD5E1",
        tickfont=dict(color=PALETTE["muted"]),
    )
    return fig


def _true_valley_mask(charge_prices: np.ndarray) -> np.ndarray:
    """识别真正的低谷电价区间（避免 40% 分位把平段也纳入阴影导致峰谷视觉颠倒）。"""
    arr = np.asarray(charge_prices, dtype=float)
    if arr.size == 0:
        return np.zeros(0, dtype=bool)
    lo = float(arr.min())
    hi = float(arr.max())
    spread = hi - lo
    if spread <= 1e-6:
        return np.zeros(arr.size, dtype=bool)
    return arr <= lo + 0.15 * spread


def has_valley_periods(charge_prices: np.ndarray) -> bool:
    """是否存在可着色的谷时区间（平价电价返回 False）。"""
    return bool(_true_valley_mask(charge_prices).any())


def _add_valley_shading(
    fig: go.Figure,
    x: pd.DatetimeIndex,
    valley_mask: np.ndarray,
    dt_h: float = 0.25,
) -> None:
    """在谷时电价区间叠加柔和浅青背景带。"""
    n = len(valley_mask)
    if n == 0 or len(x) < n:
        return
    step_delta = pd.Timedelta(minutes=int(round(dt_h * 60)))
    i = 0
    while i < n:
        if bool(valley_mask[i]):
            j = i
            while j < n and bool(valley_mask[j]):
                j += 1
            x0 = x[i]
            x1 = x[j - 1] + step_delta
            # 用 add_shape 而非 add_vrect: make_subplots 下 add_vrect 会因空子图被静默忽略
            fig.add_shape(
                type="rect",
                x0=x0,
                x1=x1,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                fillcolor=PALETTE["valley_fill"],
                line_width=0,
                layer="below",
            )
            i = j
        else:
            i += 1


def _add_time_marker(
    fig: go.Figure,
    x_pos: pd.Timestamp,
    label: str,
    color: str,
    *,
    dash: str = "dash",
    y_pos: float = 1.0,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """用 add_shape + add_annotation 避免 Plotly datetime add_vline 已知兼容问题。"""
    shape_kwargs: dict[str, Any] = dict(
        type="line",
        x0=x_pos,
        x1=x_pos,
        y0=0,
        y1=1,
        yref="paper" if row is None else f"y{'' if row == 1 else row} domain",
        line=dict(color=color, width=1.6, dash=dash),
    )
    if row is not None and col is not None:
        fig.add_shape(row=row, col=col, **shape_kwargs)
        fig.add_annotation(
            x=x_pos,
            y=y_pos,
            yref=f"y{'' if row == 1 else row} domain",
            text=label,
            showarrow=False,
            font=dict(size=11, color=color),
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor=color,
            borderwidth=1,
            borderpad=2,
            yanchor="top",
            row=row,
            col=col,
        )
    else:
        fig.add_shape(**shape_kwargs)
        fig.add_annotation(
            x=x_pos,
            y=y_pos,
            yref="paper",
            text=label,
            showarrow=False,
            font=dict(size=11, color=color),
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor=color,
            borderwidth=1,
            borderpad=2,
            yanchor="top",
        )


def _price_axis_config(prices: np.ndarray) -> dict[str, Any]:
    """生成规整的两位小数电价刻度（避免 1.079 / 0.853 等自动小数）。"""
    hi = float(np.nanmax(prices)) if prices.size else 1.2
    step = 0.2 if hi <= 0.8 else (0.4 if hi <= 1.6 else 0.5)
    top = max(step * 2, float(np.ceil((hi * 1.12) / step) * step))
    return dict(range=[0, top], dtick=step, tickformat=".2f")


def dispatch_figure(
    result: SimulationResult,
    fleet: FleetDay | None = None,
) -> go.Figure:
    """站点功率调度主图：上下共享时间轴双轨（上轨功率与红线，下轨分时电价），严格收束单主信号色。"""
    df = result.steps
    start_hour = int(result.metadata.get("day_start_hour", 0))
    dt_h = float(fleet.dt_h) if fleet is not None else 0.25
    x = time_index(len(df), dt_h=dt_h, start_hour=start_hour)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26],
    )

    charge_arr = (
        df["充电价 元/kWh"].to_numpy(dtype=float)
        if "充电价 元/kWh" in df.columns
        else np.zeros(len(df))
    )
    has_valley = has_valley_periods(charge_arr)
    if has_valley:
        _add_valley_shading(fig, x, _true_valley_mask(charge_arr), dt_h=dt_h)

    # 上轨：功率与变压器红线
    fig.add_trace(
        go.Bar(
            x=x,
            y=df["EV 充电 kW"],
            name="EV 充电",
            marker_color=PALETTE["charge"],
            marker_line_width=0,
            hovertemplate="EV 充电：%{y:.1f} kW<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x,
            y=-df["EV 放电 kW"],
            name="EV 放电",
            marker_color=PALETTE["discharge"],
            opacity=0.80,
            marker_line_width=0,
            hovertemplate="EV 放电：%{y:.1f} kW<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["基础负荷 kW"],
            name="基础负荷",
            line=dict(color=PALETTE["slate_light"], width=1.3, dash="dot"),
            hovertemplate="基础负荷：%{y:.1f} kW<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["站点净负荷 kW"],
            name="站点净负荷",
            line=dict(color=PALETTE["primary"], width=2.4),
            hovertemplate="站点净负荷：%{y:.1f} kW<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if fleet is not None and fleet.site_limit_kw > 0:
        fig.add_trace(
            go.Scatter(
                x=[x[0], x[-1]],
                y=[fleet.site_limit_kw, fleet.site_limit_kw],
                name=f"变压器上限 ({fleet.site_limit_kw:.0f} kW)",
                mode="lines",
                line=dict(color=PALETTE["limit"], width=1.6, dash="dash"),
                hovertemplate="变压器上限：%{y:.1f} kW<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # 下轨：分时电价（中性墨灰阶，不穿刺主功率曲线）
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["充电价 元/kWh"],
            name="充电价",
            line=dict(color=PALETTE["text"], width=1.7, shape="hv"),
            hovertemplate="充电价：%{y:.2f} 元/kWh<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["放电价 元/kWh"],
            name="放电价",
            line=dict(color=PALETTE["slate_light"], width=1.4, dash="dash", shape="hv"),
            hovertemplate="放电价：%{y:.2f} 元/kWh<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if has_valley:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, symbol="square", color="rgba(11, 93, 86, 0.22)"),
                name="谷时底色",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    _apply_base_layout(fig, height=440, top_margin=44)
    fig.update_layout(barmode="relative", plot_bgcolor="#FFFFFF")
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M")
    fig.update_yaxes(
        title_text="功率 (kW)",
        zeroline=True,
        zerolinecolor="#111827",
        zerolinewidth=1.1,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="电价<br>(元/kWh)",
        row=2,
        col=1,
        **_price_axis_config(charge_arr),
    )
    return fig


def tariff_figure(tariff: Tariff, start_hour: int = 0) -> go.Figure:
    """24 小时分时电价阶梯图（支持任意班次起点，无跨零点折返错乱）。"""
    x = time_index(25, dt_h=1.0, start_hour=start_hour)
    charge = list(tariff.charge_price_24) + [tariff.charge_price_24[-1]]
    feedin = list(tariff.feedin_price_24) + [tariff.feedin_price_24[-1]]
    valley_24 = _true_valley_mask(np.asarray(tariff.charge_price_24, dtype=float))

    fig = go.Figure()
    _add_valley_shading(fig, x[:24], valley_24, dt_h=1.0)

    fig.add_trace(
        go.Scatter(
            x=x,
            y=charge,
            name="充电价",
            line=dict(color=PALETTE["text"], width=2.2, shape="hv"),
            fill="tozeroy",
            fillcolor="rgba(17, 24, 39, 0.05)",
            hovertemplate="充电价：%{y:.3f} 元/kWh<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=feedin,
            name="V2G 放电价",
            line=dict(color=PALETTE["primary"], width=2.0, dash="dash", shape="hv"),
            hovertemplate="放电价：%{y:.3f} 元/kWh<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=320, top_margin=42)
    fig.update_layout(plot_bgcolor="#FFFFFF")
    fig.update_xaxes(
        title_text="时刻（浅青底色为谷时区间）" if bool(valley_24.any()) else "时刻（平价无峰谷差）",
        tickformat="%H:%M",
        hoverformat="%H:%M",
    )
    fig.update_yaxes(
        title_text="电价 (元/kWh)",
        **_price_axis_config(np.asarray(tariff.charge_price_24, dtype=float)),
    )
    return fig


def strategy_load_comparison_figure(
    results: dict[str, SimulationResult],
    fleet: FleetDay,
) -> go.Figure:
    """多策略站点净负荷叠加对比图。"""
    start_hour = int(fleet.metadata.get("day_start_hour", 0))
    x = time_index(fleet.steps, dt_h=fleet.dt_h, start_hour=start_hour)
    fig = go.Figure()
    _add_valley_shading(fig, x, _true_valley_mask(fleet.tariff.charge_96), dt_h=fleet.dt_h)

    for key, res in results.items():
        width = 2.9 if key == "robust" else (2.2 if key == "v1g" else 1.9)
        fig.add_trace(
            go.Scatter(
                x=x,
                y=res.steps["站点净负荷 kW"],
                name=res.label,
                line=dict(
                    color=STRATEGY_COLORS.get(key, PALETTE["primary"]),
                    width=width,
                    dash=STRATEGY_DASH.get(key, "solid"),
                ),
                hovertemplate=f"{res.label}：%{{y:.1f}} kW<extra></extra>",
            )
        )

    if fleet.site_limit_kw > 0:
        fig.add_trace(
            go.Scatter(
                x=[x[0], x[-1]],
                y=[fleet.site_limit_kw, fleet.site_limit_kw],
                name=f"变压器上限 ({fleet.site_limit_kw:.0f} kW)",
                mode="lines",
                line=dict(color=PALETTE["limit"], width=1.8, dash="dash"),
                hovertemplate="变压器上限：%{y:.1f} kW<extra></extra>",
            )
        )

    _apply_base_layout(fig, height=400, top_margin=52)
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M")
    fig.update_yaxes(title_text="站点净负荷 (kW)")
    return fig


def cost_breakdown_figure(results: dict[str, SimulationResult]) -> go.Figure:
    """多策略车队净成本构成堆叠柱状图 + 总净成本标注。"""
    labels = [r.label for r in results.values()]
    energy = [
        float(r.metrics.get("net_energy_cost_cny", 0.0))
        - float(r.metrics.get("baseload_energy_cost_cny", 0.0))
        for r in results.values()
    ]
    deg = [float(r.metrics.get("degradation_cost_cny", 0.0)) for r in results.values()]
    shortfall = [float(r.metrics.get("shortfall_penalty_cny", 0.0)) for r in results.values()]
    overload = [float(r.metrics.get("overload_penalty_cny", 0.0)) for r in results.values()]
    peak_rev = [-float(r.metrics.get("peak_incentive_revenue_cny", 0.0)) for r in results.values()]
    totals = [float(r.metrics.get("ev_net_cost_with_peak_cny", 0.0)) for r in results.values()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=energy,
            name="EV 净电费",
            marker_color=PALETTE["charge_solid"],
            hovertemplate="EV 净电费：%{y:.1f} 元<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=deg,
            name="电池退化成本",
            marker_color=PALETTE["slate_light"],
            hovertemplate="电池退化：%{y:.1f} 元<extra></extra>",
        )
    )
    if any(abs(v) > 1e-6 for v in shortfall):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=shortfall,
                name="可避免缺口惩罚",
                marker_color=PALETTE["discharge"],
                hovertemplate="缺口惩罚：%{y:.1f} 元<extra></extra>",
            )
        )
    if any(abs(v) > 1e-6 for v in overload):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=overload,
                name="变压器越限惩罚",
                marker_color="#991B1B",
                hovertemplate="越限惩罚：%{y:.1f} 元<extra></extra>",
            )
        )
    if any(abs(v) > 1e-6 for v in peak_rev):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=peak_rev,
                name="调峰容量结算（抵扣）",
                marker_color=PALETTE["primary_light"],
                hovertemplate="调峰抵扣：%{y:+.1f} 元<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=labels,
            y=totals,
            name="车队总净成本",
            mode="markers+text",
            marker=dict(size=10, color=PALETTE["text"], symbol="diamond"),
            text=[f"{t:.1f} 元" for t in totals],
            textposition="top center",
            textfont=dict(size=12, color=PALETTE["text"]),
            hovertemplate="总净成本：%{y:.1f} 元/日<extra></extra>",
        )
    )

    _apply_base_layout(fig, height=400, top_margin=52)
    fig.update_layout(barmode="relative")
    fig.update_yaxes(title_text="成本构成 (元/日)")
    return fig


def soc_heatmap(result: SimulationResult, fleet: FleetDay) -> go.Figure:
    """车队 SOC 热力图（未连接时段置空，突出在桩区间）。"""
    n = len(result.vehicle_ids)
    caps = np.array([v.capacity_kwh for v in fleet.vehicles])[:n]
    soc_pct = result.soc_kwh[:, : fleet.steps] / np.maximum(caps[:, None], 1e-9) * 100.0
    connected = fleet.connected_matrix(actual=True)[:n, : fleet.steps]
    masked = np.where(connected, soc_pct, np.nan)

    start_hour = int(fleet.metadata.get("day_start_hour", 0))
    x = time_index(fleet.steps, dt_h=fleet.dt_h, start_hour=start_hour)
    fig = go.Figure(
        data=go.Heatmap(
            z=masked,
            x=x,
            y=result.vehicle_ids,
            colorscale=[
                [0.0, "#FEF2F2"],
                [0.2, "#CCFBF1"],
                [0.5, "#2DD4BF"],
                [0.8, "#0F766E"],
                [1.0, "#115E59"],
            ],
            zmin=0,
            zmax=100,
            hoverongaps=False,
            hovertemplate="车辆 %{y}<br>时刻 %{x|%H:%M}<br>SOC：%{z:.1f}%<extra></extra>",
            colorbar=dict(title="SOC %", thickness=14),
        )
    )
    _apply_base_layout(
        fig,
        height=max(300, 20 * n + 110),
        hovermode="closest",
        show_legend=False,
        top_margin=24,
    )
    fig.update_xaxes(tickformat="%H:%M", title_text="时刻（空白表示未在桩）")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def vehicle_figure(
    result: SimulationResult,
    fleet: FleetDay,
    vid: str,
    battery: BatteryConfig,
) -> go.Figure:
    """单车 SOC 曲线、可达性包络、充放电功率及到达/离网关键时刻标注。"""
    idx = result.vehicle_ids.index(vid)
    vehicle = next(v for v in fleet.vehicles if v.vehicle_id == vid)
    cap = vehicle.capacity_kwh
    soc = result.soc_kwh[idx] / cap * 100.0
    start_hour = int(fleet.metadata.get("day_start_hour", 0))
    x = time_index(fleet.steps + 1, dt_h=fleet.dt_h, start_hour=start_hour)
    t = time_index(fleet.steps, dt_h=fleet.dt_h, start_hour=start_hour)

    # 仅在桩时段绘制可达性下限，避免全天拉平干扰视线
    envelope = []
    for step in range(fleet.steps + 1):
        if step < vehicle.arrival_step or step > max(vehicle.departure_declared_step, vehicle.departure_actual_step):
            envelope.append(np.nan)
        else:
            left = max(0.0, (vehicle.departure_declared_step - step) * fleet.dt_h)
            lower = max(
                battery.soc_min,
                vehicle.soc_req_declared - battery.eta_ch * vehicle.p_ch_max_kw * left / cap,
            )
            envelope.append(lower * 100.0)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.62, 0.38],
        subplot_titles=("SOC 轨迹与可达性包络", "单车充放电功率"),
    )

    # SOC 安全区间背景带
    fig.add_hrect(
        y0=battery.soc_min * 100.0,
        y1=battery.soc_max * 100.0,
        fillcolor=PALETTE["soc_band"],
        line_width=0,
        layer="below",
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=soc,
            name="实际 SOC",
            line=dict(color=PALETTE["primary"], width=2.6),
            hovertemplate="SOC：%{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=envelope,
            name="可达性下限",
            line=dict(color=PALETTE["amber"], width=1.6, dash="dash"),
            hovertemplate="可达性下限：%{y:.1f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=vehicle.soc_req_declared * 100.0,
        line_dash="dot",
        line_color=PALETTE["discharge"],
        line_width=1.6,
        annotation_text=f"声明期望 {vehicle.soc_req_declared * 100:.0f}%",
        annotation_position="top left",
        annotation_font=dict(size=11, color=PALETTE["discharge"]),
        row=1,
        col=1,
    )
    if abs(vehicle.soc_req_actual - vehicle.soc_req_declared) > 0.005:
        fig.add_hline(
            y=vehicle.soc_req_actual * 100.0,
            line_dash="dashdot",
            line_color=PALETTE["violet"],
            line_width=1.4,
            annotation_text=f"实际期望 {vehicle.soc_req_actual * 100:.0f}%",
            annotation_position="bottom left",
            annotation_font=dict(size=11, color=PALETTE["violet"]),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            x=t,
            y=result.p_ch_kw[idx],
            name="充电功率",
            marker_color=PALETTE["charge"],
            opacity=0.72,
            hovertemplate="充电：%{y:.2f} kW<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=t,
            y=-result.p_dis_kw[idx],
            name="放电功率",
            marker_color=PALETTE["discharge"],
            opacity=0.72,
            hovertemplate="放电：%{y:.2f} kW<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # 到达 / 声明离网 / 实际离网垂直标记线
    arr_idx = min(max(vehicle.arrival_step, 0), fleet.steps)
    dec_idx = min(max(vehicle.departure_declared_step, 0), fleet.steps)
    act_idx = min(max(vehicle.departure_actual_step, 0), fleet.steps)

    _add_time_marker(fig, x[arr_idx], "到达", PALETTE["slate"], dash="dot", y_pos=0.98, row=1, col=1)
    if act_idx == dec_idx:
        _add_time_marker(fig, x[act_idx], "离网", PALETTE["charge"], dash="dash", y_pos=0.98, row=1, col=1)
    else:
        early = act_idx < dec_idx
        _add_time_marker(
            fig,
            x[act_idx],
            "实际离网(提前)" if early else "实际离网(延后)",
            PALETTE["discharge"] if early else PALETTE["primary"],
            dash="solid",
            y_pos=0.98,
            row=1,
            col=1,
        )
        _add_time_marker(
            fig,
            x[dec_idx],
            "声明离网",
            PALETTE["charge"],
            dash="dash",
            y_pos=0.84,
            row=1,
            col=1,
        )

    _apply_base_layout(fig, height=560, top_margin=82)
    fig.update_layout(
        barmode="relative",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=12),
        ),
    )
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M")
    fig.update_yaxes(title_text="SOC (%)", range=[0, 102], row=1, col=1)
    fig.update_yaxes(title_text="功率 (kW)", row=2, col=1)
    return fig


def pareto_figure(
    result: ParetoResult,
    selected_point_id: int | None = None,
) -> go.Figure:
    """Pareto 前沿散点连线图：高亮膝点、当前选中点与理想点。"""
    df = result.points.sort_values("f1_cny")
    fig = go.Figure()

    custom = np.stack(
        [
            df["point_id"].astype(int),
            df["efc_total"].astype(float),
            df["peak_import_kw"].astype(float),
            df["shortfall_kwh"].astype(float),
        ],
        axis=-1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["f1_cny"],
            y=df["f2_cny"],
            mode="lines+markers+text",
            text=[f"#{int(i)}" for i in df["point_id"]],
            textposition="top center",
            textfont=dict(size=11, color=PALETTE["text"]),
            line=dict(color="rgba(15, 118, 110, 0.45)", width=2, dash="dash"),
            marker=dict(
                size=11,
                color=PALETTE["primary"],
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            customdata=custom,
            hovertemplate=(
                "<b>解 #%{customdata[0]:.0f}</b><br>"
                "运行净成本 f1：%{x:.2f} 元/日<br>"
                "退化成本 f2：%{y:.2f} 元/日<br>"
                "车队 EFC：%{customdata[1]:.2f}<br>"
                "站点峰值：%{customdata[2]:.1f} kW<br>"
                "计划缺口：%{customdata[3]:.2f} kWh<extra></extra>"
            ),
            name="非支配解",
        )
    )

    if result.payoff:
        fig.add_trace(
            go.Scatter(
                x=[result.payoff["f1_ideal"]],
                y=[result.payoff["f2_ideal"]],
                mode="markers",
                marker=dict(size=11, color=PALETTE["slate_light"], symbol="diamond-open", line=dict(width=2)),
                name="理想点 (Ideal)",
                hovertemplate="理想点：f1=%{x:.2f}, f2=%{y:.2f}<extra></extra>",
            )
        )

    if result.knee_index is not None and result.knee_index in result.points.index:
        row = result.points.loc[result.knee_index]
        fig.add_trace(
            go.Scatter(
                x=[row["f1_cny"]],
                y=[row["f2_cny"]],
                mode="markers",
                marker=dict(
                    size=18,
                    color=PALETTE["amber"],
                    symbol="star",
                    line=dict(width=1.2, color="#FFFFFF"),
                ),
                name=f"膝点 (#{int(row['point_id'])})",
                hovertemplate="推荐膝点：f1=%{x:.2f} 元, f2=%{y:.2f} 元<extra></extra>",
            )
        )

    if selected_point_id is not None:
        sel = result.points[result.points["point_id"].astype(int) == int(selected_point_id)]
        if not sel.empty:
            srow = sel.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[srow["f1_cny"]],
                    y=[srow["f2_cny"]],
                    mode="markers",
                    marker=dict(
                        size=22,
                        color="rgba(37, 99, 235, 0.14)",
                        line=dict(width=2.5, color=PALETTE["charge"]),
                    ),
                    name=f"当前选中 (#{int(selected_point_id)})",
                    hoverinfo="skip",
                )
            )

    _apply_base_layout(fig, height=430, hovermode="closest", top_margin=56)
    fig.update_layout(margin=dict(l=64, r=18, t=56, b=46))
    fig.update_xaxes(title_text="运行净成本 f1 (元/日)")
    fig.update_yaxes(title_text="电池退化成本 f2 (元/日)")
    return fig


def pareto_schedule_figure(
    schedule: Schedule,
    fleet: FleetDay,
    point_id: int,
) -> go.Figure:
    """选定 Pareto 点的日前计划充放电与站点负荷预览图。"""
    steps = schedule.horizon
    start_hour = int(fleet.metadata.get("day_start_hour", 0))
    x = time_index(steps, dt_h=fleet.dt_h, start_hour=start_hour)
    ev_ch = schedule.p_ch.sum(axis=0) if schedule.p_ch.size else np.zeros(steps)
    ev_dis = schedule.p_dis.sum(axis=0) if schedule.p_dis.size else np.zeros(steps)
    baseload = fleet.baseload_kw[schedule.t0 : schedule.t0 + steps]
    net = baseload + ev_ch - ev_dis
    charge_p = fleet.tariff.charge_96[schedule.t0 : schedule.t0 + steps]
    feedin_p = fleet.tariff.feedin_96[schedule.t0 : schedule.t0 + steps]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26],
    )
    if has_valley_periods(charge_p):
        _add_valley_shading(fig, x, _true_valley_mask(charge_p), dt_h=fleet.dt_h)

    fig.add_trace(
        go.Bar(x=x, y=ev_ch, name="计划充电", marker_color=PALETTE["charge"], marker_line_width=0),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=x, y=-ev_dis, name="计划放电", marker_color=PALETTE["discharge"], opacity=0.80, marker_line_width=0),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=baseload, name="基础负荷", line=dict(color=PALETTE["slate_light"], width=1.3, dash="dot")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=net, name=f"解 #{point_id} 净负荷", line=dict(color=PALETTE["primary"], width=2.4)),
        row=1,
        col=1,
    )
    if fleet.site_limit_kw > 0:
        fig.add_trace(
            go.Scatter(
                x=[x[0], x[-1]],
                y=[fleet.site_limit_kw, fleet.site_limit_kw],
                name=f"变压器上限 ({fleet.site_limit_kw:.0f} kW)",
                mode="lines",
                line=dict(color=PALETTE["limit"], width=1.6, dash="dash"),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(x=x, y=charge_p, name="充电价", line=dict(color=PALETTE["text"], width=1.6, shape="hv")),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=feedin_p, name="放电价", line=dict(color=PALETTE["slate_light"], width=1.3, dash="dash", shape="hv")),
        row=2,
        col=1,
    )
    _apply_base_layout(fig, height=400, top_margin=42)
    fig.update_layout(barmode="relative", plot_bgcolor="#FFFFFF")
    fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M")
    fig.update_yaxes(title_text="功率 (kW)", row=1, col=1)
    fig.update_yaxes(title_text="电价<br>(元/kWh)", row=2, col=1, **_price_axis_config(charge_p))
    return fig


def battery_profile_figure(profile: dict[str, Any]) -> go.Figure:
    """长安 300EV 实车雨流 DoD 分布直方图。"""
    hist = profile.get("dod_hist", [])
    labels = [f"{int(round(h['dod_low'] * 100))}–{int(round(h['dod_high'] * 100))}%" for h in hist]
    shares = [float(h["share"]) * 100.0 for h in hist]
    cycles = [float(h["cycles"]) for h in hist]
    colors = [PALETTE["primary"] if i == 0 else "#5EEAD4" if i == 1 else "#94A3B8" for i in range(len(hist))]

    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=shares,
            marker_color=colors,
            text=[f"{s:.1f}%" for s in shares],
            textposition="outside",
            customdata=cycles,
            hovertemplate="DoD 区间 %{x}<br>占比：%{y:.2f}%<br>循环数：%{customdata:.1f}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=310, hovermode="x", show_legend=False, top_margin=28)
    fig.update_xaxes(title_text="放电深度 DoD 区间")
    fig.update_yaxes(title_text="循环数占比 (%)", range=[0, max(shares, default=10) * 1.18])
    return fig


def baticm_capacity_figure(profile: dict[str, Any]) -> go.Figure:
    """BatICM 20 辆实车月度容量衰减轨迹（中位数与四分位带）。"""
    curve = profile.get("capacity_degradation", {}).get("monthly_fleet_curve", [])
    months = [c["month"] for c in curve]
    med = [float(c["median_ah"]) for c in curve]
    p25 = [float(c["p25_ah"]) for c in curve]
    p75 = [float(c["p75_ah"]) for c in curve]

    fig = go.Figure()
    if months:
        fig.add_trace(
            go.Scatter(
                x=months + months[::-1],
                y=p75 + p25[::-1],
                fill="toself",
                fillcolor="rgba(15, 118, 110, 0.14)",
                line=dict(color="rgba(0,0,0,0)"),
                name="25%–75% 分位带",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=months,
                y=med,
                mode="lines+markers",
                name="车队容量中位数",
                line=dict(color=PALETTE["primary"], width=2.4),
                marker=dict(size=5),
                hovertemplate="月份 %{x}<br>中位容量：%{y:.2f} Ah<extra></extra>",
            )
        )
    _apply_base_layout(fig, height=300, hovermode="x unified", show_legend=True, top_margin=36)
    fig.update_xaxes(title_text="月份")
    fig.update_yaxes(title_text="提取容量（Ah）")
    return fig


def baticm_soc_start_figure(profile: dict[str, Any]) -> go.Figure:
    """BatICM 实车到达（充电起始）SOC 分布直方图。"""
    hist = profile.get("fleet_summary", {}).get("soc_start_hist", [])
    labels = [f"{int(round(h['low'] * 100))}–{int(round(h['high'] * 100))}%" for h in hist]
    shares = [float(h["share"]) * 100.0 for h in hist]
    counts = [int(h["count"]) for h in hist]

    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=shares,
            marker_color=PALETTE["primary"],
            text=[f"{s:.1f}%" for s in shares],
            textposition="outside",
            customdata=counts,
            hovertemplate="起始 SOC %{x}<br>占比：%{y:.2f}%<br>会话数：%{customdata:,}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=300, hovermode="x", show_legend=False, top_margin=28)
    fig.update_xaxes(title_text="实车充电起始 SOC 区间")
    fig.update_yaxes(title_text="会话占比（%）", range=[0, max(shares, default=10) * 1.2])
    return fig


def format_suite_summary(results: dict[str, SimulationResult]) -> pd.DataFrame:
    """把多策略指标整理为简洁可读的中文展示表。"""
    raw = suite_summary(results)
    if raw.empty:
        return raw
    rows = []
    for _, r in raw.iterrows():
        sat = float(r["soc_satisfaction_rate"]) * 100.0 if pd.notna(r["soc_satisfaction_rate"]) else 0.0
        peak_red = float(r["peak_reduction_vs_uncontrolled_pct"]) if pd.notna(r["peak_reduction_vs_uncontrolled_pct"]) else 0.0
        v1g_delta = float(r["net_benefit_vs_v1g_total_cny"]) if pd.notna(r["net_benefit_vs_v1g_total_cny"]) else 0.0
        rows.append(
            {
                "策略": r["strategy_label"],
                "净成本(元)": round(float(r["ev_net_cost_with_peak_cny"]), 1),
                "较V1G节省(元)": round(v1g_delta, 1),
                "退化(元)": round(float(r["degradation_cost_cny"]), 1),
                "缺口罚金(元)": round(float(r["shortfall_penalty_cny"]), 1),
                "调峰结算(元)": round(float(r["peak_incentive_revenue_cny"]), 1),
                "峰值(kW)": round(float(r["peak_import_kw"]), 1),
                "削峰(%)": round(peak_red, 1),
                "放电(kWh)": round(float(r["discharge_kwh_ac"]), 1),
                "达标率(%)": round(sat, 1),
                "可避免缺口(kWh)": round(float(r["avoidable_shortfall_kwh"]), 2),
                "不可行缺口(kWh)": round(float(r["infeasible_shortfall_kwh"]), 2),
                "耗时(s)": round(float(r["solve_time_s"]), 2),
            }
        )
    return pd.DataFrame(rows)


def format_pareto_table(pr: ParetoResult) -> pd.DataFrame:
    """把 Pareto 前沿整理为中文展示表，标注膝点。"""
    if pr.points.empty:
        return pd.DataFrame()
    knee_pid = (
        int(pr.points.loc[pr.knee_index, "point_id"])
        if pr.knee_index is not None and pr.knee_index in pr.points.index
        else None
    )
    rows = []
    for _, r in pr.points.iterrows():
        pid = int(r["point_id"])
        tag = f"#{pid} 膝点" if pid == knee_pid else f"#{pid}"
        gap = r.get("mip_gap")
        rows.append(
            {
                "解编号": tag,
                "方法": {"min_f1": "角点(min f1)", "min_f2": "角点(min f2)", "epsilon": "ε-约束", "weighted": "加权和"}.get(
                    str(r["method"]), str(r["method"])
                ),
                "f1 净成本(元)": round(float(r["f1_cny"]), 2),
                "f1 含缺口(元)": round(float(r["f1_with_planned_shortfall_cny"]), 2),
                "f2 退化(元)": round(float(r["f2_cny"]), 2),
                "总 EFC": round(float(r["efc_total"]), 3),
                "峰值(kW)": round(float(r["peak_import_kw"]), 1),
                "计划缺口(kWh)": round(float(r["shortfall_kwh"]), 2),
                "缺口罚金(元)": round(float(r["shortfall_penalty_cny"]), 2),
                "Gap(%)": round(float(gap) * 100.0, 2) if pd.notna(gap) else None,
            }
        )
    return pd.DataFrame(rows)
