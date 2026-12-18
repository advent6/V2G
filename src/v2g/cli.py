"""命令行入口: 演示, 实验, 敏感性, 数据拉取与环境自检."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import REPO_ROOT, load_config
from .experiments import (
    ExperimentConfig,
    load_experiment_config,
    run_experiment,
    run_sensitivity,
    write_markdown_summary,
)
from .fleet import estimate_buffer_steps, generate_synthetic_fleet
from .optimizer import available_solver, solve_horizon
from .simulation import (
    STRATEGY_LABELS,
    calibrate_for_fleet,
    run_strategy_suite,
    suite_summary,
)
from .tariff import list_tariffs, load_tariff


def _strategy_tuple(value: str) -> tuple[str, ...]:
    items = [x.strip() for x in value.split(",") if x.strip()]
    unknown = [x for x in items if x not in STRATEGY_LABELS]
    if unknown:
        raise argparse.ArgumentTypeError(f"未知策略: {unknown}")
    return tuple(items)


def _ensure_output(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_demo(args: argparse.Namespace) -> int:
    config = load_config()
    battery = config.battery.with_chemistry(args.chemistry)
    tariff = load_tariff(args.tariff)
    opt_config = config.optimization.model_copy(
        update={"peak_incentive_cny_per_kw_day": float(args.peak_incentive)}
    )
    out_dir = _ensure_output(Path(args.out) if args.out else REPO_ROOT / "results" / "demo")
    strategies = list(args.strategies)
    if "uncontrolled" not in strategies:
        strategies.insert(0, "uncontrolled")
    if "v1g" not in strategies:
        strategies.insert(1, "v1g")

    all_rows: list[dict[str, Any]] = []
    last_results = None
    for day in range(args.days):
        fleet = generate_synthetic_fleet(
            n_vehicles=args.vehicles,
            n_evse=args.vehicles,
            seed=args.seed + day * 97,
            participation=args.participation,
            bidirectional_share=args.bidirectional,
            tariff=tariff,
            battery=battery,
        )
        calibration_fleet = generate_synthetic_fleet(
            n_vehicles=args.vehicles,
            n_evse=args.vehicles,
            seed=args.seed + 1000 + day,
            participation=args.participation,
            bidirectional_share=args.bidirectional,
            tariff=tariff,
            battery=battery,
        )
        buffer_steps = estimate_buffer_steps(calibration_fleet, alpha=args.alpha)
        calibration, _ = calibrate_for_fleet(
            calibration_fleet, battery, opt_config, buffer_steps=buffer_steps
        )
        results = run_strategy_suite(
            fleet,
            battery,
            opt_config,
            strategies=tuple(strategies),
            buffer_steps=buffer_steps,
            lambda_calibration=calibration,
            mpc_enabled=not args.no_mpc,
            replan_steps=config.time.mpc_replan_steps,
            horizon_steps=config.time.mpc_horizon_steps,
            day_ahead=False,
        )
        last_results = results
        for strategy, result in results.items():
            row = {
                "day": day,
                "seed": args.seed + day * 97,
                "tariff": tariff.name,
                "n_vehicles": args.vehicles,
                "buffer_steps": buffer_steps,
                "lambda_thr": calibration.lambda_thr,
                "dod_median": calibration.dod_median,
            }
            row.update(result.metrics)
            all_rows.append(row)
        print(
            f"[day {day + 1}/{args.days}] 车队 {len(fleet.vehicles)} 辆, "
            f"缓冲 {buffer_steps} 步, lambda {calibration.lambda_thr:.4f} 元/kWh 吞吐"
        )

    detail = pd.DataFrame(all_rows)
    detail.to_csv(out_dir / "by_day.csv", index=False, encoding="utf-8-sig")
    summary = (
        detail.groupby(["strategy", "strategy_label"], as_index=False)
        .agg(
            ev_net_cost_with_peak_cny=("ev_net_cost_with_peak_cny", "mean"),
            net_benefit_vs_v1g_total_cny=("net_benefit_vs_v1g_total_cny", "mean"),
            peak_incentive_revenue_cny=("peak_incentive_revenue_cny", "mean"),
            peak_reduction_pct=("peak_reduction_vs_uncontrolled_pct", "mean"),
            soc_satisfaction_rate=("soc_satisfaction_rate", "mean"),
            shortfall_kwh=("shortfall_kwh", "mean"),
            efc_total=("efc_total", "mean"),
            solve_time_s=("solve_time_s", "mean"),
        )
        .sort_values("strategy")
    )
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== 策略汇总(多日均值) ===")
    print(summary.to_string(index=False))

    if last_results is not None:
        for strategy, result in last_results.items():
            result.steps.to_csv(
                out_dir / f"steps_{strategy}.csv", index=False, encoding="utf-8-sig"
            )
            result.vehicles.to_csv(
                out_dir / f"vehicles_{strategy}.csv", index=False, encoding="utf-8-sig"
            )
    meta = {
        "tariff": tariff.to_dict(),
        "vehicles": args.vehicles,
        "days": args.days,
        "seed": args.seed,
        "chemistry": battery.chemistry,
        "mpc": not args.no_mpc,
        "notes": "合成车队与基础负荷为演示假设, 真实数据结论需在对应数据源下重跑",
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n结果已写入 {out_dir}")
    return 0




def cmd_demo_elaad(args: argparse.Namespace) -> int:
    from .data_elaad import (
        ElaadDataError,
        build_fleet_from_elaad,
        find_elaad_csv,
        load_elaad_sessions,
    )

    csv_file = find_elaad_csv()
    if csv_file is None:
        print("未找到 ElaadNL 数据; 请先运行: python -m v2g.cli fetch-elaad", file=sys.stderr)
        return 2
    try:
        sessions = load_elaad_sessions(csv_file)
    except ElaadDataError as exc:
        print(f"读取 ElaadNL 失败: {exc}", file=sys.stderr)
        return 2
    date = args.date
    if not date:
        counts = sessions.groupby("local_date").size().sort_values(ascending=False)
        date = str(counts.index[0])
    config = load_config()
    battery = config.battery.with_chemistry(args.chemistry)
    tariff = load_tariff(args.tariff)
    opt_config = config.optimization.model_copy(
        update={"peak_incentive_cny_per_kw_day": float(args.peak_incentive)}
    )
    try:
        fleet = build_fleet_from_elaad(
            sessions,
            tariff,
            battery=battery,
            n_vehicles=args.vehicles,
            n_evse=min(args.vehicles, 60),
            seed=args.seed,
            date=date,
            participation=args.participation,
            bidirectional_share=args.bidirectional,
        )
    except ElaadDataError as exc:
        print(f"构造车队失败: {exc}", file=sys.stderr)
        return 2
    buffer_steps = estimate_buffer_steps(fleet, alpha=args.alpha)
    calibration, _ = calibrate_for_fleet(
        fleet, battery, opt_config, buffer_steps=buffer_steps
    )
    results = run_strategy_suite(
        fleet,
        battery,
        opt_config,
        strategies=("uncontrolled", "v1g", "deterministic", "robust"),
        buffer_steps=buffer_steps,
        lambda_calibration=calibration,
        mpc_enabled=not args.no_mpc,
        replan_steps=config.time.mpc_replan_steps,
        horizon_steps=config.time.mpc_horizon_steps,
        day_ahead=False,
    )
    out_dir = _ensure_output(Path(args.out) if args.out else REPO_ROOT / "results" / "elaad_demo")
    summary = suite_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    for strategy, result in results.items():
        result.steps.to_csv(out_dir / f"steps_{strategy}.csv", index=False, encoding="utf-8-sig")
        result.vehicles.to_csv(out_dir / f"vehicles_{strategy}.csv", index=False, encoding="utf-8-sig")
    meta = {
        "data_source": "ElaadNL 4TU",
        "license": "CC BY-NC-SA 4.0, research only",
        "date": date,
        "vehicles": len(fleet.vehicles),
        "tariff": tariff.name,
        "buffer_steps": buffer_steps,
        "lambda_thr": calibration.lambda_thr,
        "note": "声明离网与到达 SOC 为派生/合成; 广东电价与荷兰行为组合仅作情景演示",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\n结果已写入 {out_dir}")
    return 0




def cmd_demo_beijing(args: argparse.Namespace) -> int:
    from .data_beijing import (
        BeijingDataError,
        build_fleet_from_beijing,
        derive_price_profile,
        filter_to_day_window,
        load_orders,
        load_stations,
        station_session_counts,
    )

    try:
        stations = load_stations(args.dir or None)
        orders_all = load_orders(base_dir=args.dir or None, date=args.date)
        window_orders = filter_to_day_window(orders_all, args.date, day_start_hour=8)
        ac_only = not args.include_dc
        counts = station_session_counts(
            window_orders, stations, ac_only=ac_only, min_sessions=5
        )
        if args.station:
            station_id = args.station
            station_row = stations[stations["station_id"] == station_id]
            if station_row.empty:
                print(f"站点不存在: {station_id}", file=sys.stderr)
                return 2
            station_row = station_row.iloc[0]
        else:
            if counts.empty:
                print("该日期没有可用站点", file=sys.stderr)
                return 2
            station_row = counts.iloc[0]
            station_id = str(station_row["station_id"])
        sub = window_orders[window_orders["station_id"] == station_id]
        if ac_only:
            sub = sub[sub["equipment_classification"] == "交流设备"]
        tariff, tariff_info = derive_price_profile(
            orders_all, day_start_hour=8, feedin_ratio=args.feedin_ratio
        )
        config = load_config()
        battery = config.battery.with_chemistry(args.chemistry)
        fleet = build_fleet_from_beijing(
            sub,
            station_row,
            tariff,
            date=args.date,
            battery=battery,
            n_vehicles=args.vehicles,
            seed=args.seed,
            participation=args.participation,
            bidirectional_share=args.bidirectional,
            ac_only=ac_only,
            day_start_hour=8,
        )
    except (BeijingDataError, ValueError) as exc:
        print(f"北京数据构造失败: {exc}", file=sys.stderr)
        return 2

    opt_config = config.optimization.model_copy(
        update={"peak_incentive_cny_per_kw_day": float(args.peak_incentive)}
    )
    buffer_steps = estimate_buffer_steps(fleet, alpha=args.alpha)
    calibration, _ = calibrate_for_fleet(
        fleet, battery, opt_config, buffer_steps=buffer_steps
    )
    results = run_strategy_suite(
        fleet,
        battery,
        opt_config,
        strategies=("uncontrolled", "v1g", "deterministic", "robust"),
        buffer_steps=buffer_steps,
        lambda_calibration=calibration,
        mpc_enabled=not args.no_mpc,
        replan_steps=config.time.mpc_replan_steps,
        horizon_steps=config.time.mpc_horizon_steps,
        day_ahead=False,
    )
    out_dir = _ensure_output(Path(args.out) if args.out else REPO_ROOT / "results" / "beijing_demo")
    summary = suite_summary(results)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    for strategy, result in results.items():
        result.steps.to_csv(out_dir / f"steps_{strategy}.csv", index=False, encoding="utf-8-sig")
        result.vehicles.to_csv(out_dir / f"vehicles_{strategy}.csv", index=False, encoding="utf-8-sig")
    meta = {
        "data_source": "Beijing public charging transactions",
        "date": args.date,
        "station_id": station_id,
        "construction_site": str(station_row.get("construction_site", "")),
        "station_total_power_kw": float(station_row.get("station_total_power_kw", 0.0)),
        "ac_only": ac_only,
        "vehicles": len(fleet.vehicles),
        "day_start_hour": 8,
        "tariff": tariff_info,
        "buffer_steps": buffer_steps,
        "lambda_thr": calibration.lambda_thr,
        "license": "open access (user confirmed; exact terms pending)",
        "note": "到达 SOC/容量/意愿为合成字段; 电价由订单推导, 放电价为合成假设",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"站点 {station_id} / {args.date}: {len(fleet.vehicles)} 辆, "
        f"{fleet.n_evse} 枪, {fleet.site_limit_kw:.0f} kW, 电价 {tariff.name}"
    )
    print(summary.to_string(index=False))
    print(f"\n结果已写入 {out_dir}")
    return 0




def cmd_battery_profile(args: argparse.Namespace) -> int:
    from .data_battery import (
        BatteryDataError,
        find_battery_csv,
        profile_vehicle_csv,
        write_profile_json,
    )

    try:
        path = Path(args.path) if args.path else find_battery_csv()
        profile = profile_vehicle_csv(path, capacity_kwh=args.capacity_kwh)
    except BatteryDataError as exc:
        print(f"电池画像失败: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "battery_profile.json"
    write_profile_json(profile, out)
    print(f"文件: {profile['file']}")
    print(f"行数: {profile['rows']} (有效 {profile['valid_rows']}, 无效 {profile['invalid_rows']})")
    print(f"时间跨度: {profile['time_span_days']} 天; 里程: {profile['odometer_km']} km")
    print(f"SOC: {profile['soc_min']}-{profile['soc_max']}%; 等效满循环: {profile['equivalent_full_cycles']}")
    print(f"温度: {profile['temperature_min_c']} ~ {profile['temperature_max_c']} C; 高温行占比: {profile['high_temp_row_share']}")
    print(f"功率 p95: {profile['power_kw_p95']} kW; C-rate p95(按 {args.capacity_kwh} kWh): {profile['c_rate_p95']}")
    print(f"雨流循环: {profile['rainflow_cycles']}; DoD 中位数: {profile['dod_median']}; 均值: {profile['dod_mean']}")
    print("DoD 分布:")
    for h in profile["dod_hist"]:
        print(f"  {h['dod_low']:.2f}-{h['dod_high']:.2f}: {h['cycles']:.1f} 次 ({h['share']*100:.1f}%)")
    print(f"写入 {out}")
    return 0


def cmd_baticm_profile(args: argparse.Namespace) -> int:
    from .data_baticm import (
        BatICMDataError,
        profile_baticm_fleet,
        write_baticm_profile_json,
    )

    try:
        profile = profile_baticm_fleet(
            args.dir or None,
            max_vehicles=args.max_vehicles or None,
        )
    except BatICMDataError as exc:
        print(f"BatICM 电池画像失败: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "baticm_profile.json"
    write_baticm_profile_json(profile, out)

    ds = profile["dataset"]
    fs = profile["fleet_summary"]
    cd = profile["capacity_degradation"]
    mv = profile["model_validation"]
    print(f"数据集: {ds['name']} ({ds['n_vehicles']} 辆 {ds['vehicle_model']}, {ds['battery_chemistry']} {ds['nominal_capacity_ah']} Ah)")
    print(f"许可: {ds['license']}; 引用: {ds['citation']}")
    print(f"总行数: {fs['total_rows']:,} (有效 {fs['valid_rows']:,}); 充电会话: {fs['total_sessions']:,}; 容量片段: {fs['total_capacity_segments']:,}")
    print(f"均观测跨度: {fs['mean_span_days']} 天; 均累计充电 EFC: {fs['mean_efc_from_charging']}")
    s0 = fs["soc_start"]
    se = fs["soc_end"]
    dsoc = fs["delta_soc"]
    bf = fs["soc_start_beta_fit"]
    print(
        f"起始 SOC 中位/均值: {s0['p50']*100:.1f}% / {s0['mean']*100:.1f}% "
        f"(Beta 拟合 alpha={bf['alpha']}, beta={bf['beta']}; 合成参考 Beta(2.0, 2.5))"
    )
    print(f"结束 SOC 中位: {se['p50']*100:.1f}%; 单次 Delta SOC 中位/均值: {dsoc['p50']*100:.1f}% / {dsoc['mean']*100:.1f}%")
    print(
        f"温度: {fs['temperature_min_c']} ~ {fs['temperature_max_c']} C (均值 {fs['temperature_mean_c']} C, "
        f">=35C 占比 {fs['high_temp_row_share']*100:.1f}%)"
    )
    print(f"功率 p50/p95: {fs['power_kw_p50']}/{fs['power_kw_p95']} kW; C-rate p50/p95: {fs['c_rate_p50']}/{fs['c_rate_p95']} C")
    if cd["initial_capacity_ah_mean"] is not None:
        print(
            f"容量衰减: {cd['initial_capacity_ah_mean']:.2f} Ah ({cd['initial_soh_nominal_pct_mean']:.1f}%) "
            f"-> {cd['final_capacity_ah_mean']:.2f} Ah ({cd['final_soh_nominal_pct_mean']:.1f}%)"
        )
    if mv["observed_loss_mean"] is not None:
        print(
            f"NMC 模型校验: 实测衰减均值 {mv['observed_loss_mean']*100:.2f}% (中位 {mv['observed_loss_median']*100:.2f}%) "
            f"vs 模型预测 {mv['predicted_total_loss_mean']*100:.2f}% "
            f"(循环 {mv['predicted_cyclic_loss_mean']*100:.2f}% + 日历 {mv['predicted_calendar_loss_mean']*100:.2f}%, "
            f"预测/实测中位比 {mv['pred_to_obs_ratio_median']})"
        )
    print(f"写入 {out}")
    return 0


def cmd_experiments(args: argparse.Namespace) -> int:
    config = load_experiment_config(args.config)
    if args.output:
        config = config.model_copy(update={"output_dir": args.output})
    print(f"运行实验 {config.name}: {len(config.tariffs)} 电价 x {len(config.fleet_sizes)} 规模 x {config.days} 天")
    detail, summary = run_experiment(config)
    out_dir = Path(config.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    write_markdown_summary(summary, out_dir / "summary.md")
    print(summary.to_string(index=False))
    print(f"\n明细: {out_dir / 'by_run.csv'}")
    print(f"汇总: {out_dir / 'summary.csv'}")
    return 0


def cmd_sensitivity(args: argparse.Namespace) -> int:
    config = load_experiment_config(args.config)
    print("运行单因素敏感性分析...")
    df = run_sensitivity(config)
    print(df[["factor", "strategy", "lambda_scale", "net_cost_with_deg_cny", "soc_satisfaction_rate"]].to_string(index=False))
    return 0


def cmd_fetch_elaad(args: argparse.Namespace) -> int:
    from .data_elaad import download_elaad, load_elaad_sessions

    path = download_elaad(args.dest or None)
    sessions = load_elaad_sessions(path)
    print(f"ElaadNL 会话: {len(sessions)} 条")
    print(f"文件: {path}")
    print("许可: CC BY-NC-SA 4.0, 仅限非商业研究, 不再分发原始数据")
    return 0


def cmd_fetch_acn(args: argparse.Namespace) -> int:
    from .data_acn import AcnDataError, clean_acn_sessions, fetch_acn_sessions

    try:
        raw = fetch_acn_sessions(
            site=args.site,
            start=args.start,
            end=args.end,
            max_pages=args.max_pages,
        )
    except AcnDataError as exc:
        print(f"ACN 拉取失败: {exc}", file=sys.stderr)
        print(
            "请先注册 https://ev.caltech.edu/register 并设置 ACN_TOKEN; "
            "没有 token 时可使用 ElaadNL 或合成车队.",
            file=sys.stderr,
        )
        return 2
    clean = clean_acn_sessions(raw, site=args.site)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"ACN 有效会话: {len(clean)} / 原始 {len(raw)}")
    print(f"写入 {out}")
    print("注意: ACN-Data 仅限教育/研究用途, 原始会话不得再分发.")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    print("=== 环境自检 ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"HiGHS 可用: {available_solver()}")
    tariffs = list_tariffs()
    print(f"电价场景: {tariffs}")
    for name in tariffs:
        tariff = load_tariff(name)
        assert len(tariff.charge_96) == 96 and len(tariff.feedin_96) == 96
    print("电价 96 点校验: OK")
    config = load_config()
    battery = config.battery
    fleet = generate_synthetic_fleet(
        n_vehicles=3, n_evse=3, seed=7, tariff=load_tariff("flat"), battery=battery
    )
    arrival = min(v.arrival_step for v in fleet.vehicles)
    schedule = solve_horizon(
        fleet,
        arrival,
        16,
        battery,
        config.optimization,
        buffer_steps=0,
        lambda_thr=battery.lambda_thr_ref(),
        objective="f1_deg",
    )
    print(
        f"最小 MILP: status={schedule.solver.get('termination')}, "
        f"f1={schedule.f1:.4f}, f2={schedule.f2:.4f}, "
        f"vars={schedule.model_size.get('variables')}, "
        f"binaries={schedule.model_size.get('binaries')}"
    )
    # 能量平衡断言
    if schedule.vehicle_ids:
        i = 0
        delta = schedule.soc_kwh[i, -1] - schedule.soc_kwh[i, 0]
        expected = (
            battery.eta_ch * schedule.p_ch[i].sum() * fleet.dt_h
            - schedule.p_dis[i].sum() * fleet.dt_h / battery.eta_dis
        )
        assert abs(delta - expected) < 1e-4, (delta, expected)
        print("能量平衡校验: OK")
    print("=== 自检完成 ===")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v2g",
        description="兼顾电池健康与用户意愿的 V2G 车队多目标优化调度系统",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="运行合成车队演示")
    demo.add_argument("--vehicles", type=int, default=30)
    demo.add_argument("--days", type=int, default=1)
    demo.add_argument("--tariff", default="gd_2026")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--participation", type=float, default=0.6)
    demo.add_argument("--bidirectional", type=float, default=0.6)
    demo.add_argument("--alpha", type=float, default=0.10)
    demo.add_argument("--chemistry", default="LFP", choices=["LFP", "NMC"])
    demo.add_argument("--strategies", type=_strategy_tuple, default=("v1g", "deterministic", "no_degradation", "robust"))
    demo.add_argument("--no-mpc", action="store_true")
    demo.add_argument("--peak-incentive", type=float, default=0.0, help="合成调峰容量结算 元/kW/日")
    demo.add_argument("--out", default="")
    demo.set_defaults(func=cmd_demo)


    demo_elaad = sub.add_parser("demo-elaad", help="用 ElaadNL 公开真实数据运行演示")
    demo_elaad.add_argument("--vehicles", type=int, default=30)
    demo_elaad.add_argument("--date", default="")
    demo_elaad.add_argument("--tariff", default="gd_2026")
    demo_elaad.add_argument("--seed", type=int, default=42)
    demo_elaad.add_argument("--participation", type=float, default=0.6)
    demo_elaad.add_argument("--bidirectional", type=float, default=0.6)
    demo_elaad.add_argument("--alpha", type=float, default=0.10)
    demo_elaad.add_argument("--chemistry", default="LFP", choices=["LFP", "NMC"])
    demo_elaad.add_argument("--no-mpc", action="store_true")
    demo_elaad.add_argument("--peak-incentive", type=float, default=0.0, help="合成调峰容量结算 元/kW/日")
    demo_elaad.add_argument("--out", default="")
    demo_elaad.set_defaults(func=cmd_demo_elaad)


    demo_bj = sub.add_parser("demo-beijing", help="用北京公共充电数据运行演示")
    demo_bj.add_argument("--dir", default="", help="包含 orders_*.parquet 的目录")
    demo_bj.add_argument("--date", default="2025-01-15")
    demo_bj.add_argument("--station", default="", help="站点 ID; 留空自动选择会话最多的交流桩站点")
    demo_bj.add_argument("--vehicles", type=int, default=30)
    demo_bj.add_argument("--seed", type=int, default=42)
    demo_bj.add_argument("--participation", type=float, default=0.6)
    demo_bj.add_argument("--bidirectional", type=float, default=0.6)
    demo_bj.add_argument("--alpha", type=float, default=0.10)
    demo_bj.add_argument("--chemistry", default="LFP", choices=["LFP", "NMC"])
    demo_bj.add_argument("--feedin-ratio", type=float, default=0.5)
    demo_bj.add_argument("--include-dc", action="store_true", help="包含直流桩(默认仅交流桩)")
    demo_bj.add_argument("--peak-incentive", type=float, default=0.0)
    demo_bj.add_argument("--no-mpc", action="store_true")
    demo_bj.add_argument("--out", default="")
    demo_bj.set_defaults(func=cmd_demo_beijing)


    bprof = sub.add_parser("battery-profile", help="统计实车电池工况与 DoD 分布")
    bprof.add_argument("--path", default="", help="vin93.csv 路径; 留空自动查找")
    bprof.add_argument("--capacity-kwh", type=float, default=60.0, help="用于 C-rate 换算的假设容量")
    bprof.add_argument("--out", default="")
    bprof.set_defaults(func=cmd_battery_profile)

    baticm = sub.add_parser("baticm-profile", help="统计 BatICM 20 辆实车充电画像与 NMC 退化校核")
    baticm.add_argument("--dir", default="", help="包含 #1.csv-#20.csv 的目录; 留空自动查找")
    baticm.add_argument("--max-vehicles", type=int, default=0, help="限制处理车辆数 (0 表示全部)")
    baticm.add_argument("--out", default="")
    baticm.set_defaults(func=cmd_baticm_profile)

    exp = sub.add_parser("experiments", help="运行实验矩阵")
    exp.add_argument("--config", default=str(REPO_ROOT / "config" / "experiments" / "demo.toml"))
    exp.add_argument("--output", default="")
    exp.set_defaults(func=cmd_experiments)

    sens = sub.add_parser("sensitivity", help="运行单因素敏感性分析")
    sens.add_argument("--config", default=str(REPO_ROOT / "config" / "experiments" / "demo.toml"))
    sens.set_defaults(func=cmd_sensitivity)

    elaad = sub.add_parser("fetch-elaad", help="下载 ElaadNL 公开数据")
    elaad.add_argument("--dest", default="")
    elaad.set_defaults(func=cmd_fetch_elaad)

    acn = sub.add_parser("fetch-acn", help="拉取 ACN-Data(需要 ACN_TOKEN)")
    acn.add_argument("--site", default="caltech")
    acn.add_argument("--start", default="")
    acn.add_argument("--end", default="")
    acn.add_argument("--max-pages", type=int, default=20)
    acn.add_argument("--out", default=str(REPO_ROOT / "data" / "raw" / "acn_sessions.csv"))
    acn.set_defaults(func=cmd_fetch_acn)

    verify = sub.add_parser("verify", help="环境与最小模型自检")
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
