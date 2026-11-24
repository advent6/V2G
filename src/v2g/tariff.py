"""分时电价与放电结算价.

充电价与放电价严格分离, 不允许按净额结算. 内部统一为 96 点 15 分钟分辨率.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import REPO_ROOT

TARIFF_DIR = REPO_ROOT / "config" / "tariffs"


@dataclass(frozen=True)
class Tariff:
    """24 点电价表, 充电价与放电价分离."""

    name: str
    charge_price_24: tuple[float, ...]
    feedin_price_24: tuple[float, ...]
    source: str = ""
    valid_to: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if len(self.charge_price_24) != 24:
            raise ValueError(f"{self.name}: 充电价必须是 24 点, 实际 {len(self.charge_price_24)}")
        if len(self.feedin_price_24) != 24:
            raise ValueError(f"{self.name}: 放电价必须是 24 点, 实际 {len(self.feedin_price_24)}")
        if any(p < 0 for p in self.charge_price_24):
            raise ValueError(f"{self.name}: 充电价不能为负")
        if any(p < 0 for p in self.feedin_price_24):
            raise ValueError(f"{self.name}: 放电价不能为负")

    @property
    def charge_96(self) -> np.ndarray:
        """扩展到 96 点, 每小时复制 4 份."""
        return np.repeat(np.asarray(self.charge_price_24, dtype=float), 4)

    @property
    def feedin_96(self) -> np.ndarray:
        return np.repeat(np.asarray(self.feedin_price_24, dtype=float), 4)

    @property
    def valley_threshold(self) -> float:
        """谷时判定阈值: 充电价的 40 分位数."""
        return float(np.quantile(self.charge_96, 0.40))

    def is_valley(self) -> np.ndarray:
        """96 点谷时掩码."""
        return self.charge_96 <= self.valley_threshold

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "source": self.source,
            "valid_to": self.valid_to,
            "note": self.note,
            "charge_price_24": list(self.charge_price_24),
            "feedin_price_24": list(self.feedin_price_24),
        }

    def table(self, start_hour: int = 0) -> list[dict[str, object]]:
        """用于 UI 展示的逐时电价表; start_hour 用于旋转后的班次口径."""
        rows: list[dict[str, object]] = []
        for h in range(24):
            hour = (h + int(start_hour)) % 24
            rows.append(
                {
                    "时段": f"{hour:02d}:00-{(hour + 1) % 24:02d}:00",
                    "充电价 元/kWh": round(self.charge_price_24[h], 5),
                    "放电价 元/kWh": round(self.feedin_price_24[h], 5),
                }
            )
        return rows


def load_tariff(name: str, tariff_dir: str | Path | None = None) -> Tariff:
    """按名称读取电价 TOML."""
    directory = Path(tariff_dir) if tariff_dir is not None else TARIFF_DIR
    path = directory / f"{name}.toml"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in directory.glob("*.toml")))
        raise FileNotFoundError(f"未找到电价场景 {name}; 可用: {available}")
    with path.open("rb") as f:
        data = tomllib.load(f)
    return Tariff(
        name=str(data.get("name", name)),
        charge_price_24=tuple(float(x) for x in data["charge_price_24"]),
        feedin_price_24=tuple(float(x) for x in data["feedin_price_24"]),
        source=str(data.get("source", "")),
        valid_to=str(data.get("valid_to", "")),
        note=str(data.get("note", "")),
    )


def list_tariffs(tariff_dir: str | Path | None = None) -> list[str]:
    directory = Path(tariff_dir) if tariff_dir is not None else TARIFF_DIR
    return sorted(p.stem for p in directory.glob("*.toml"))


def price_spread(tariff: Tariff) -> dict[str, float]:
    """电价统计, 用于 UI 与报告."""
    charge = tariff.charge_96
    feedin = tariff.feedin_96
    return {
        "charge_min": float(charge.min()),
        "charge_max": float(charge.max()),
        "feedin_min": float(feedin.min()),
        "feedin_max": float(feedin.max()),
        "max_charge_spread": float(charge.max() - charge.min()),
        "max_arbitrage_spread": float(feedin.max() - charge.min()),
    }


def rotate_tariff(
    tariff: Tariff,
    start_hour: int,
    *,
    name_suffix: str | None = None,
) -> Tariff:
    """把 24h 电价旋转到以 start_hour 为一天起点的口径.

    用于公共充电数据: 订单日按 08:00-次日 08:00 组织, 仿真时间轴也从 08:00 开始.
    """
    shift = int(start_hour * 4) % 96
    charge = np.roll(tariff.charge_96, -shift)
    feedin = np.roll(tariff.feedin_96, -shift)
    charge_24 = tuple(float(x) for x in charge.reshape(24, 4).mean(axis=1))
    feedin_24 = tuple(float(x) for x in feedin.reshape(24, 4).mean(axis=1))
    return Tariff(
        name=f"{tariff.name}{name_suffix or f'_from{int(start_hour):02d}'}",
        charge_price_24=charge_24,
        feedin_price_24=feedin_24,
        source=tariff.source,
        valid_to=tariff.valid_to,
        note=(tariff.note + "; " if tariff.note else "")
        + f"已旋转到 {int(start_hour):02d}:00 起点",
    )
