"""生成可随仓库部署的精简演示数据 data/demo/.

内容:
- 北京公共充电订单: 仅保留应用开放的 4 个日期 (2025-01-15/16, 2025-07-15/16), zstd 压缩
- 北京站点表: 原样复制
- ElaadNL 会话 CSV: 原样复制 (不含 zip)

不包含 changan_300ev (CC BY-NC-ND 4.0, 禁止再分发) 与任何 zip.
用法: python scripts/build_demo_data.py
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DEMO = ROOT / "data" / "demo"

BEIJING_SRC = RAW / "other" / "beijing_public_charging"
BEIJING_DST = DEMO / "beijing_public_charging"
ELAAD_SRC = RAW / "elaad" / "202410DatasetEVOfficeParking_v0.csv"
ELAAD_DST = DEMO / "elaad" / ELAAD_SRC.name

DAYS = {
    "2025-01": [dt.date(2025, 1, 15), dt.date(2025, 1, 16)],
    "2025-07": [dt.date(2025, 7, 15), dt.date(2025, 7, 16)],
}


def _report(path: Path, rows: int | None = None) -> None:
    size = path.stat().st_size / 1024 / 1024
    extra = f", {rows} 行" if rows is not None else ""
    print(f"{path.relative_to(ROOT)}: {size:.2f} MB{extra}")


def main() -> None:
    BEIJING_DST.mkdir(parents=True, exist_ok=True)
    ELAAD_DST.parent.mkdir(parents=True, exist_ok=True)
    for month, days in DAYS.items():
        name = f"orders_{month}_public.parquet"
        table = pq.read_table(BEIJING_SRC / name, filters=[("transaction_date", "in", days)])
        pq.write_table(table, BEIJING_DST / name, compression="zstd")
        _report(BEIJING_DST / name, table.num_rows)
    shutil.copy2(BEIJING_SRC / "stations_public.parquet", BEIJING_DST / "stations_public.parquet")
    _report(BEIJING_DST / "stations_public.parquet")
    shutil.copy2(ELAAD_SRC, ELAAD_DST)
    _report(ELAAD_DST)


if __name__ == "__main__":
    main()
