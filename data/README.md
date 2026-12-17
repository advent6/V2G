# 数据目录约定

原始数据与派生数据分开存放; `data/raw`, `data/interim`, `data/processed` 已在 `.gitignore` 中, 不会进入 git.

```
data/
  raw/                 原始数据, 只读, 不修改
    acn/               ACN-Data 快照或导出
    elaad/             ElaadNL 4TU 会话 CSV
    other/             其他数据集(按来源建子目录)
  interim/             清洗后的中间表(parquet/csv.gz)
  processed/           可直接建模的车队/电价/结果输入
  manifests/           快照清单, 行数, SHA256, 拉取日期(可入库)
```

## 演示快照 data/demo

`data/demo/` 随仓库提交 (约 17 MB), 供云端部署开箱即用: 北京公共充电订单仅含 2025-01-15/16 与 2025-07-15/16 四天, 加站点表与 ElaadNL CSV. 原始全月数据仍在 `data/raw/` 不入库, 长安 300EV 原始数据不入库. 由 `python scripts/build_demo_data.py` 生成; 加载时 `data/raw` 优先于 `data/demo`.

## 放置规则

1. 每个数据集一个来源子目录, 例如 `data/raw/acn/`, `data/raw/elaad/`, `data/raw/<source>/`.
2. 原始文件保持只读; 清洗脚本输出到 `data/interim/`, 建模输入输出到 `data/processed/`.
3. 文件名带来源与日期: `<source>_<content>_<yyyymmdd>.<ext>`, 例如 `acn_caltech_sessions_2019.parquet`.
4. 大文件优先 `parquet` 或 `csv.gz`; 不要提交原始数据.
5. 在 `data/manifests/` 记录来源 URL/DOI, 许可, 拉取日期, 行数与 SHA256.
6. 涉及用户标识时, 派生数据中移除或哈希化 `userID`, `sessionID`.

## 当前加载器

- ACN-Data: `python -m v2g.cli fetch-acn` 需要 `ACN_TOKEN`; 也可把导出的会话放入 `data/raw/acn/`.
- ElaadNL: `python -m v2g.cli fetch-elaad` 自动下载到 `data/raw/elaad/`; 分号分隔 CSV.
- 北京公共充电: 放 `data/raw/other/beijing_public_charging/`; `python -m v2g.cli demo-beijing` 或应用中选"北京公共充电订单"; 默认 08:00-次日 08:00, 交流桩 V2G.
- 长安 300EV 电池工况: 放 `data/raw/other/changan_300ev/`; `python -m v2g.cli battery-profile`; 仅聚合画像, 原始/派生行级数据不再分发 (CC BY-NC-ND 4.0).
- 其他会话级 CSV: 放入 `data/raw/other/<name>/`, 字段至少包含到达时间, 离开时间, 电量; 再在 `src/v2g/data_*.py` 中加一个 loader.
