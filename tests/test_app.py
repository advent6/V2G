"""Streamlit 应用冒烟测试."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_loads_and_runs_small_case() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "总览",
        "场景与电价",
        "调度结果",
        "单车分析",
        "Pareto 前沿",
        "数据与假设",
    ]
    # 用 10 辆车跑一次, 覆盖按钮 -> 车队构造 -> 标定 -> 仿真 -> 图表路径
    at.sidebar.slider[0].set_value(10)
    at.sidebar.button[0].click().run(timeout=180)
    assert not at.exception
    assert len(at.metric) > 0
    # 修改参数后应提示参数变更且不报错
    at.sidebar.slider[0].set_value(15).run(timeout=60)
    assert not at.exception
    assert any("左侧参数已修改" in m.value for m in at.markdown)


def test_app_preset_button_runs_without_widget_state_error() -> None:
    """点击首页预设按钮应通过 on_click 正常切换参数并完成仿真."""
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception
    preset_btn = at.button(key="preset_gd_peak")
    preset_btn.click().run(timeout=180)
    assert not at.exception
    assert at.session_state["cfg_n_vehicles"] == 20
    assert at.session_state["cfg_peak_incentive"] == 2.0
    assert at.session_state["v2g_run"] is not None


def test_app_lambda_mode_updates_displayed_unit_price() -> None:
    """自定义吞吐单价后切回参考或 DoD 口径时，下方展示的吞吐单价应随之更新并保留 3 位小数."""
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    # 先跑一次默认场景以获得 DoD 标定结果
    at.sidebar.slider[0].set_value(10)
    at.sidebar.button[0].click().run(timeout=180)
    assert not at.exception

    # 切到自定义并修改为 0.321
    at.sidebar.selectbox(key="cfg_lambda_mode").set_value("custom").run(timeout=60)
    at.sidebar.number_input(key="cfg_lambda_custom").set_value(0.321).run(timeout=60)
    assert not at.exception
    assert at.sidebar.number_input(key="cfg_lambda_custom").format == "%.3f"

    # 切到参考 80% DoD 固定值：LFP 为 0.084
    at.sidebar.selectbox(key="cfg_lambda_mode").set_value("reference").run(timeout=60)
    assert not at.exception
    assert at.sidebar.number_input(key="cfg_lambda_disp_ref_LFP").value == 0.084
    assert at.sidebar.number_input(key="cfg_lambda_disp_ref_LFP").format == "%.3f"

    # 切到 DoD 感知自动标定：应展示标定后的吞吐单价而非 0.321
    at.sidebar.selectbox(key="cfg_lambda_mode").set_value("dod_aware").run(timeout=60)
    assert not at.exception
    dod_thr = round(float(at.session_state["v2g_run"]["calibration"].lambda_thr), 3)
    disp = at.sidebar.number_input(key=f"cfg_lambda_disp_dod_{dod_thr:.3f}")
    assert disp.value == dod_thr
    assert disp.format == "%.3f"

    # 再切回自定义：仍保留 0.321
    at.sidebar.selectbox(key="cfg_lambda_mode").set_value("custom").run(timeout=60)
    assert not at.exception
    assert at.sidebar.number_input(key="cfg_lambda_custom").value == 0.321
