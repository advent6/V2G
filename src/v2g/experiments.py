"""实验矩阵, 汇总统计与敏感性分析."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from .battery import LambdaCalibration
from .config import AppConfig, REPO_ROOT, load_config
from .fleet import (
    FleetDay,
    estimate_buffer_steps,
    generate_synthetic_fleet,
)
from .simulation import (
    SimulationResult,
    calibrate_for_fleet,
    run_strategy_suite,
    suite_summary,
)
from .tariff import Tariff, load_tariff


class ExperimentConfig(BaseModel):
    """实验配置."""

    model_config = ConfigDict(extra="forbid")

    name: str = "demo"
    tariffs: list[str] = Field(default_factory=lambda: ["gd_2026"])
    fleet_sizes: list[int] = Field(default_factory=lambda: [10, 30])
    strategies: list[str] = Field(
        default_factory=lambda: ["v1g", "deterministic", "no_degradation", "robust"]
    )
    days: int = Field(2, ge=1)
    seed: int = 42
    participation: float = Field(0.6, ge=0, le=1)
    bidirectional_share: float = Field(0.6, ge=0, le=1)
    uncertainty_alpha: float = Field(0.1, gt=0, lt=1)
    mpc: bool = True
    replan_steps: int = Field(4, ge=1)
    horizon_steps: int = Field(32, ge=4)
    chemistry: str = "LFP"
    data_source: str = "synthetic"
    demand_noise: float = Field(0.0, ge=0, le=1)
    output_dir: str = "results/experiments"


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("rb") as f:
        data = tomllib.load(f)
    return ExperimentConfig(**data)


def _make_fleet(
    config: ExperimentConfig,
    tariff: Tariff,
    battery: Any,
    n_vehicles: int,
    seed: int,
) -> FleetDay:
    if config.data_source != "synthetic":
        raise NotImplementedError(
            "实验矩阵默认使用合成车队; 真实数据请在 UI 或脚本中单独构造 FleetDay"
        )
    return generate_synthetic_fleet(
        n_vehicles=n_vehicles,
        n_evse=n_vehicles,
        seed=seed,
        participation=config.participation,
        bidirectional_share=config.bidirectional_share,
        demand_noise=config.demand_noise,
        tariff=tariff,
        battery=battery,
    )


def _row_from_result(
    result: SimulationResult,
    *,
    experiment: str,
    tariff: str,
    fleet_size: int,
    day: int,
    seed: int,
    buffer_steps: int,
    calibration: LambdaCalibration | None,
) -> dict[str, Any]:
    row = {
        "experiment": experiment,
        "tariff": tariff,
        "fleet_size": fleet_size,
        "day": day,
        "seed": seed,
        "buffer_steps": buffer_steps,
    }
    row.update(result.metrics)
    if calibration is not None:
        row["lambda_dod_median"] = calibration.dod_median
        row["lambda_ratio"] = calibration.ratio
    return row


def run_experiment(
    config: ExperimentConfig,
    *,
    app_config: AppConfig | None = None,
    progress: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """运行实验矩阵, 返回逐次结果与聚合汇总."""
    app_config = app_config or load_config()
    battery = app_config.battery.with_chemistry(config.chemistry)
    out_dir = Path(config.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    total = len(config.tariffs) * len(config.fleet_sizes) * config.days
    done = 0
    for tariff_name in config.tariffs:
        tariff = load_tariff(tariff_name)
        for fleet_size in config.fleet_sizes:
            calibration_fleet = _make_fleet(
                config, tariff, battery, fleet_size, seed=config.seed + 10000
            )
            buffer_steps = estimate_buffer_steps(
                calibration_fleet, alpha=config.uncertainty_alpha
            )
            calibration, _ = calibrate_for_fleet(
                calibration_fleet,
                battery,
                app_config.optimization,
                buffer_steps=buffer_steps,
            )
            for day in range(config.days):
                seed = config.seed + 97 * day + fleet_size
                fleet = _make_fleet(config, tariff, battery, fleet_size, seed=seed)
                results = run_strategy_suite(
                    fleet,
                    battery,
                    app_config.optimization,
                    strategies=tuple(config.strategies),
                    buffer_steps=buffer_steps,
                    lambda_calibration=calibration,
                    mpc_enabled=config.mpc,
                    replan_steps=config.replan_steps,
                    horizon_steps=config.horizon_steps,
                    day_ahead=False,
                )
                for result in results.values():
                    rows.append(
                        _row_from_result(
                            result,
                            experiment=config.name,
                            tariff=tariff_name,
                            fleet_size=fleet_size,
                            day=day,
                            seed=seed,
                            buffer_steps=buffer_steps,
                            calibration=calibration,
                        )
                    )
                done += 1
                if progress is not None:
                    progress(done, total)

    detail = pd.DataFrame(rows)
    detail.to_csv(out_dir / "by_run.csv", index=False, encoding="utf-8-sig")
    summary = aggregate_results(detail)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    return detail, summary


def _ci95(series: pd.Series) -> tuple[float | None, float | None]:
    values = series.dropna().to_numpy(dtype=float)
    n = values.size
    if n < 2:
        return None, None
    mean = float(values.mean())
    sem = float(values.std(ddof=1) / np.sqrt(n))
    if sem <= 0:
        return mean, mean
    half = float(stats.t.ppf(0.975, n - 1) * sem)
    return mean - half, mean + half


def aggregate_results(detail: pd.DataFrame) -> pd.DataFrame:
    """按电价, 车队规模, 策略聚合, 给出均值与 95% CI."""
    if detail.empty:
        return pd.DataFrame()
    group_cols = ["tariff", "fleet_size", "strategy", "strategy_label"]
    metrics = [
        "net_energy_cost_cny",
        "degradation_cost_cny",
        "net_cost_with_deg_cny",
        "net_cost_with_deg_and_peak_cny",
        "ev_charge_cost_cny",
        "ev_net_cost_cny",
        "ev_net_cost_with_peak_cny",
        "peak_incentive_revenue_cny",
        "net_benefit_vs_v1g_cny",
        "net_benefit_vs_v1g_total_cny",
        "net_benefit_vs_uncontrolled_cny",
        "peak_import_kw",
        "peak_reduction_vs_uncontrolled_pct",
        "overload_kwh",
        "discharge_kwh_ac",
        "soc_satisfaction_rate",
        "shortfall_kwh",
        "avoidable_shortfall_kwh",
        "infeasible_shortfall_kwh",
        "shortfall_penalty_cny",
        "efc_total",
        "solve_time_s",
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in detail.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n"] = int(len(group))
        for metric in metrics:
            if metric not in group:
                continue
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean()) if values.notna().any() else None
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else None
            lo, hi = _ci95(values)
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def run_sensitivity(
    config: ExperimentConfig,
    *,
    app_config: AppConfig | None = None,
) -> pd.DataFrame:
    """单因素敏感性: lambda 倍数, 参与率, 电价倍数, 双向桩比例."""
    app_config = app_config or load_config()
    battery = app_config.battery.with_chemistry(config.chemistry)
    tariff = load_tariff(config.tariffs[0])
    n = max(config.fleet_sizes) if config.fleet_sizes else 20
    rows: list[dict[str, Any]] = []

    # 基准车队与标定
    cal_fleet = generate_synthetic_fleet(
        n_vehicles=n,
        n_evse=n,
        seed=config.seed + 10000,
        participation=config.participation,
        bidirectional_share=config.bidirectional_share,
        demand_noise=config.demand_noise,
        tariff=tariff,
        battery=battery,
    )
    base_fleet = generate_synthetic_fleet(
        n_vehicles=n,
        n_evse=n,
        seed=config.seed,
        participation=config.participation,
        bidirectional_share=config.bidirectional_share,
        demand_noise=config.demand_noise,
        tariff=tariff,
        battery=battery,
    )
    buffer_steps = estimate_buffer_steps(cal_fleet, alpha=config.uncertainty_alpha)
    calibration, _ = calibrate_for_fleet(
        cal_fleet, battery, app_config.optimization, buffer_steps=buffer_steps
    )

    def _run(label: str, fleet: FleetDay, lam_scale: float, tariff_obj: Tariff) -> None:
        lam = calibration.lambda_thr * lam_scale
        result = run_strategy_suite(
            fleet,
            battery,
            app_config.optimization,
            strategies=("uncontrolled", "v1g", "robust"),
            buffer_steps=buffer_steps,
            lambda_calibration=None,
            lambda_thr=lam,
            mpc_enabled=config.mpc,
            replan_steps=config.replan_steps,
            horizon_steps=config.horizon_steps,
            day_ahead=False,
        )
        for strategy, res in result.items():
            row = {
                "factor": label,
                "strategy": strategy,
                "lambda_scale": lam_scale,
                "lambda_thr": lam,
                "tariff": tariff_obj.name,
            }
            row.update(res.metrics)
            rows.append(row)

    for scale in (0.0, 0.5, 1.0, 2.0):
        _run("lambda_scale", base_fleet, scale, tariff)

    for participation in (0.4, 0.6, 0.8):
        fleet = generate_synthetic_fleet(
            n_vehicles=n,
            n_evse=n,
            seed=config.seed + 7,
            participation=participation,
            bidirectional_share=config.bidirectional_share,
            demand_noise=config.demand_noise,
            tariff=tariff,
            battery=battery,
        )
        _run("participation", fleet, 1.0, tariff)

    for share in (0.1, 0.3, 0.6, 1.0):
        fleet = generate_synthetic_fleet(
            n_vehicles=n,
            n_evse=n,
            seed=config.seed + 11,
            participation=config.participation,
            bidirectional_share=share,
            demand_noise=config.demand_noise,
            tariff=tariff,
            battery=battery,
        )
        _run("bidirectional_share", fleet, 1.0, tariff)

    for scale in (0.8, 1.0, 1.2):
        scaled = Tariff(
            name=f"{tariff.name}_x{scale}",
            charge_price_24=tuple(float(x * scale) for x in tariff.charge_price_24),
            feedin_price_24=tuple(float(x * scale) for x in tariff.feedin_price_24),
            source=tariff.source,
            valid_to=tariff.valid_to,
            note=f"价格倍数 {scale} 敏感性",
        )
        fleet = generate_synthetic_fleet(
            n_vehicles=n,
            n_evse=n,
            seed=config.seed + 13,
            participation=config.participation,
            bidirectional_share=config.bidirectional_share,
            demand_noise=config.demand_noise,
            tariff=scaled,
            battery=battery,
        )
        _run("price_scale", fleet, 1.0, scaled)

    df = pd.DataFrame(rows)
    out_dir = Path(config.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "sensitivity.csv", index=False, encoding="utf-8-sig")
    return df


def write_markdown_summary(summary: pd.DataFrame, path: str | Path) -> Path:
    """输出便于阅读的中文摘要."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# V2G 实验汇总", ""]
    if summary.empty:
        lines.append("没有实验结果.")
    else:
        lines.append(
            "本表为演示性实验, 车队与基础负荷含合成假设; 真实数据结论需在对应数据源下重跑."
        )
        lines.append("")
        cols = [
            "tariff",
            "fleet_size",
            "strategy_label",
            "ev_net_cost_with_peak_cny_mean",
            "net_benefit_vs_v1g_cny_mean",
            "peak_reduction_vs_uncontrolled_pct_mean",
            "soc_satisfaction_rate_mean",
            "shortfall_kwh_mean",
            "shortfall_penalty_cny_mean",
            "efc_total_mean",
        ]
        available = [c for c in cols if c in summary.columns]
        lines.append("| " + " | ".join(available) + " |")
        lines.append("|" + "|".join(["---"] * len(available)) + "|")
        for _, row in summary.iterrows():
            values = []
            for c in available:
                v = row[c]
                if isinstance(v, float):
                    values.append(f"{v:.3f}")
                else:
                    values.append(str(v))
            lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
