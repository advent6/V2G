"""配置读取与参数校验.

本模块是参数注册表的唯一入口. 代码不得在别处硬编码电池, 电价或求解参数.
单位约定: 功率 kW, 电量 kWh, 时间 h, 金额 元, SOC 为 0-1 小数.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# 仓库根目录: src/v2g/config.py -> parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "params.toml"

# 化学体系默认参数. 数值来源见 docs/MODEL.md 与 docs/DATA.md.
CHEMISTRY_DEFAULTS: dict[str, dict[str, float | int | str]] = {
    "LFP": {
        "chemistry": "LFP",
        "n_ref": 4000,
        "k": 0.30,
        "c_pack": 600.0,
        "soc_max": 0.90,
    },
    "NMC": {
        "chemistry": "NMC",
        "n_ref": 2000,
        "k": 0.90,
        "c_pack": 900.0,
        "soc_max": 0.90,
    },
}


class BatteryConfig(BaseModel):
    """电池与退化参数."""

    model_config = ConfigDict(extra="forbid")

    chemistry: Literal["LFP", "NMC"] = "LFP"
    capacity_kwh: float = Field(60.0, gt=0, description="额定容量 kWh")
    n_ref: int = Field(4000, gt=0, description="参考 DoD 下到 80% SOH 的循环次数")
    dod_ref: float = Field(0.8, gt=0, le=1, description="参考循环放电深度")
    k: float = Field(0.30, ge=0, description="DoD 幂律指数")
    c_pack: float = Field(600.0, gt=0, description="电池包成本 元/kWh")
    residual: float = Field(0.10, ge=0, lt=1, description="寿命终止残值比例")
    eta_ch: float = Field(0.92, gt=0, le=1, description="充电效率")
    eta_dis: float = Field(0.92, gt=0, le=1, description="放电效率")
    soc_min: float = Field(0.10, ge=0, lt=1)
    soc_max: float = Field(0.90, gt=0, le=1)
    lambda_mode: Literal["reference", "dod_aware", "custom"] = "dod_aware"
    lambda_custom: float = Field(
        0.0, ge=0, description="自定义退化成本 元/kWh 电池侧吞吐; 仅 custom 模式生效"
    )

    @model_validator(mode="after")
    def _check_soc_bounds(self) -> "BatteryConfig":
        if self.soc_min >= self.soc_max:
            raise ValueError("soc_min 必须小于 soc_max")
        return self

    # ------------------------------------------------------------------
    # 退化成本派生量. 所有成本均以电池侧电量为口径, 避免 AC/DC 混用.
    # ------------------------------------------------------------------
    def lambda_dis_ref(self) -> float:
        """参考 DoD 下每 kWh 电池侧放电的电池净成本, 元/kWh."""
        return self.c_pack * (1.0 - self.residual) / (self.n_ref * self.dod_ref)

    def lambda_thr_ref(self) -> float:
        """参考 DoD 下每 kWh 电池侧吞吐的成本, 元/kWh.

        优化层 f2 使用电池侧吞吐 eta_ch*p_ch + p_dis/eta_dis. 一次电池侧
        放电 q 再回充 q 的完整循环, 电池侧吞吐为 2q, 循环成本为
        lambda_dis*q, 因此 lambda_thr = lambda_dis/2.
        若改用 AC 充电口径 p_ch, 才使用 lambda_dis/(1+1/eta_ch) 的换算式.
        """
        return self.lambda_dis_ref() / 2.0

    def lambda_dis(self, dod_med: float | None = None) -> float:
        """按实际循环深度标定的每 kWh 放电成本, 元/kWh.

        DoD 损伤 N(D) = N_ref * (D/D_ref)^(-k),
        每 kWh 放电成本正比于 D^(k-1). 因此以 D_med 标定时:
        lambda_dis = lambda_dis_ref * (D_med/D_ref)^(k-1).
        """
        if self.lambda_mode == "custom":
            # 自定义值以电池侧吞吐计价, 换算为每 kWh 放电成本
            return self.lambda_custom * 2.0
        base = self.lambda_dis_ref()
        if self.lambda_mode == "dod_aware" and dod_med is not None:
            dod = min(max(float(dod_med), 1e-3), 1.0)
            base *= (dod / self.dod_ref) ** (self.k - 1.0)
        return base

    def lambda_thr(self, dod_med: float | None = None) -> float:
        """每 kWh 电池侧吞吐的退化成本, 元/kWh."""
        if self.lambda_mode == "custom":
            return self.lambda_custom
        return self.lambda_dis(dod_med) / 2.0

    def with_chemistry(self, chemistry: str) -> "BatteryConfig":
        """返回切换化学体系后的新配置, 保留容量与效率等用户设置."""
        chem = chemistry.upper()
        if chem not in CHEMISTRY_DEFAULTS:
            raise ValueError(f"不支持的化学体系: {chemistry}")
        data = self.model_dump()
        data.update(CHEMISTRY_DEFAULTS[chem])
        return BatteryConfig(**data)

    def table(self) -> list[dict[str, str]]:
        """用于 UI 与报告的参数表."""
        return [
            {"参数": "化学体系", "取值": self.chemistry, "单位": "-"},
            {"参数": "额定容量", "取值": f"{self.capacity_kwh:.1f}", "单位": "kWh"},
            {"参数": "参考循环寿命", "取值": str(self.n_ref), "单位": "次"},
            {"参数": "参考 DoD", "取值": f"{self.dod_ref:.2f}", "单位": "-"},
            {"参数": "DoD 指数 k", "取值": f"{self.k:.2f}", "单位": "-"},
            {"参数": "电池包成本", "取值": f"{self.c_pack:.0f}", "单位": "元/kWh"},
            {"参数": "残值比例", "取值": f"{self.residual:.2f}", "单位": "-"},
            {"参数": "充/放电效率", "取值": f"{self.eta_ch:.2f}/{self.eta_dis:.2f}", "单位": "-"},
            {"参数": "SOC 范围", "取值": f"{self.soc_min:.2f}-{self.soc_max:.2f}", "单位": "-"},
            {"参数": "参考放电成本", "取值": f"{self.lambda_dis_ref():.4f}", "单位": "元/kWh 放电"},
            {"参数": "参考吞吐成本", "取值": f"{self.lambda_thr_ref():.4f}", "单位": "元/kWh 吞吐"},
            {"参数": "自定义吞吐成本", "取值": f"{self.lambda_custom:.4f}", "单位": "元/kWh 吞吐"},
        ]


class TimeConfig(BaseModel):
    """时间离散参数."""

    model_config = ConfigDict(extra="forbid")

    dt_h: float = Field(0.25, gt=0, le=1)
    steps: int = Field(96, gt=0)
    mpc_horizon_steps: int = Field(32, gt=0)
    mpc_replan_steps: int = Field(4, gt=0)

    @model_validator(mode="after")
    def _check_steps(self) -> "TimeConfig":
        if self.mpc_horizon_steps > self.steps:
            raise ValueError("mpc_horizon_steps 不能大于 steps")
        if self.mpc_replan_steps <= 0:
            raise ValueError("mpc_replan_steps 必须为正")
        return self


class OptimizationConfig(BaseModel):
    """求解器与多目标参数."""

    model_config = ConfigDict(extra="forbid")

    time_limit_s: float = Field(10.0, gt=0)
    mip_gap: float = Field(0.005, ge=0, le=1)
    pareto_points: int = Field(8, ge=3, le=30)
    shortfall_penalty: float = Field(5.0, ge=0, description="元/kWh 未达标缺口")
    demand_charge_enabled: bool = False
    prevent_site_simultaneous: bool = True
    overload_penalty_cny_per_kwh: float = Field(
        1.0, ge=0, description="站点变压器越限惩罚, 元/kWh"
    )
    peak_incentive_cny_per_kw_day: float = Field(
        0.0, ge=0, description="合成调峰容量结算, 元/kW/日; 仅作情景参数"
    )
    solver_threads: int = Field(1, ge=1, le=8)


class SimulationConfig(BaseModel):
    """闭环仿真默认参数."""

    model_config = ConfigDict(extra="forbid")

    mpc_enabled: bool = True
    default_strategy: str = "robust"
    default_tariff: str = "gd_2026"


class AppConfig(BaseModel):
    """完整配置."""

    model_config = ConfigDict(extra="forbid")

    time: TimeConfig = Field(default_factory=TimeConfig)
    battery: BatteryConfig = Field(default_factory=BatteryConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    """从 TOML 读取配置并做 pydantic 校验."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("rb") as f:
        data = tomllib.load(f)
    return AppConfig(**data)


def reload_config_with_overrides(
    base: AppConfig,
    *,
    chemistry: str | None = None,
    capacity_kwh: float | None = None,
    lambda_mode: str | None = None,
    lambda_custom: float | None = None,
) -> AppConfig:
    """在 UI 中切换化学体系或退化口径时使用, 返回新配置."""
    battery = base.battery
    if chemistry is not None and chemistry != battery.chemistry:
        battery = battery.with_chemistry(chemistry)
    if capacity_kwh is not None:
        battery = battery.model_copy(update={"capacity_kwh": float(capacity_kwh)})
    if lambda_mode is not None:
        battery = battery.model_copy(update={"lambda_mode": lambda_mode})
    if lambda_custom is not None:
        battery = battery.model_copy(update={"lambda_custom": float(lambda_custom)})
    return base.model_copy(update={"battery": battery})
