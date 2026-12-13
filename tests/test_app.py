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
