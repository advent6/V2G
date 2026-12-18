"""BatICM 实车充电数据画像与 NMC 退化校验测试 (小型合成 CSV fixture)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from v2g.data_baticm import (
    DATASET_LICENSE,
    NOMINAL_CAPACITY_AH,
    PAPER_DOI,
    analyze_vehicle_csv,
    find_baticm_csvs,
    profile_baticm_fleet,
    write_baticm_profile_json,
)
from v2g.ui_charts import baticm_capacity_figure, baticm_soc_start_figure


def _make_baticm_csv(path: Path, *, cap_month1: float, cap_month2: float) -> Path:
    """构造含两个月各 1 次完整充电会话的合成 BatICM CSV (8 秒采样)."""
    header = (
        ",record_time,soc,pack_voltage (V),charge_current (A),"
        "max_cell_voltage (V),min_cell_voltage (V),max_temperature (℃),"
        "min_temperature (℃),available_energy (kw),available_capacity (Ah)"
    )
    rows = [header]
    idx = 0

    def append_session(start_dt: datetime, true_cap_ah: float, soc0: float, soc1: float) -> None:
        nonlocal idx
        n_pts = 120  # > min_cap_points=100, 总时长 119*8s = 952s (~15.9 min)
        dt_s = 8.0
        duration_h = (n_pts - 1) * dt_s / 3600.0
        delta_soc = soc1 - soc0
        # 恒流充电: Q_ah = |I| * duration_h = true_cap_ah * delta_soc / 100
        current_a = -(true_cap_ah * (delta_soc / 100.0) / duration_h)
        for k in range(n_pts):
            t = start_dt + timedelta(seconds=k * dt_s)
            soc = soc0 + delta_soc * (k / (n_pts - 1))
            volt = 340.0 + 0.3 * (soc - 20.0)
            avail_cap = true_cap_ah * soc / 100.0
            avail_e = avail_cap * volt / 1000.0
            rows.append(
                f"{idx},{t.strftime('%Y%m%d%H%M%S')},{soc:.3f},{volt:.2f},{current_a:.4f},"
                f"3.90,3.88,36.0,32.0,{avail_e:.3f},{avail_cap:.3f}"
            )
            idx += 1

    append_session(datetime(2020, 1, 10, 8, 0, 0), cap_month1, 25.0, 85.0)
    append_session(datetime(2021, 1, 10, 20, 0, 0), cap_month2, 30.0, 90.0)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    return path


def test_analyze_single_vehicle_capacity_and_nmc_check(tmp_path: Path) -> None:
    csv_path = _make_baticm_csv(tmp_path / "#1.csv", cap_month1=135.0, cap_month2=125.0)
    summary, arrays, monthly = analyze_vehicle_csv(csv_path)

    assert summary["vehicle"] == "#1"
    assert summary["sessions"] == 2
    assert summary["capacity_segments"] == 2
    assert len(monthly) == 2
    assert abs(summary["initial_capacity_ah"] - 135.0) < 0.2
    assert abs(summary["final_capacity_ah"] - 125.0) < 0.2
    assert abs(summary["observed_loss_ah"] - 10.0) < 0.3
    assert summary["observed_loss_vs_nominal"] > 0.06
    assert summary["predicted_cyclic_loss"] > 0.0
    assert summary["predicted_calendar_loss_inc"] > 0.0
    assert summary["c_rate_p50"] > 0.0
    assert arrays["soc_start"].size == 2


def test_profile_fleet_natural_order_and_charts(tmp_path: Path) -> None:
    _make_baticm_csv(tmp_path / "#10.csv", cap_month1=134.0, cap_month2=124.0)
    _make_baticm_csv(tmp_path / "#2.csv", cap_month1=136.0, cap_month2=128.0)

    found = find_baticm_csvs(tmp_path)
    assert [p.name for p in found] == ["#2.csv", "#10.csv"]

    profile = profile_baticm_fleet(tmp_path)
    assert profile["dataset"]["license"] == DATASET_LICENSE
    assert profile["dataset"]["doi"] == PAPER_DOI
    assert profile["dataset"]["nominal_capacity_ah"] == NOMINAL_CAPACITY_AH
    assert profile["dataset"]["n_vehicles"] == 2
    assert profile["fleet_summary"]["total_sessions"] == 4
    assert len(profile["capacity_degradation"]["monthly_fleet_curve"]) == 2
    assert profile["model_validation"]["model_chemistry"] == "NMC"
    assert profile["model_validation"]["observed_loss_mean"] > 0.0

    out = write_baticm_profile_json(profile, tmp_path / "baticm_profile.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["dataset"]["n_vehicles"] == 2

    fig_cap = baticm_capacity_figure(loaded)
    fig_soc = baticm_soc_start_figure(loaded)
    assert len(fig_cap.data) >= 1
    assert len(fig_soc.data) == 1
