# 北京公共充电交易数据集 - 快照清单

## 文件

- 原始压缩包: `data/raw/other/beijing_public_charging.zip`
- 大小: 220,560,592 bytes
- SHA256: `fbe4166ef404a046a1ff0cc4a06d5da18435e55c221dbca9cecaf85124fcc03b`
- 解压目录: `data/raw/other/beijing_public_charging/`
- 解压文件:
  - `orders_2025-01_public.parquet`
  - `orders_2025-07_public.parquet`
  - `stations_public.parquet`
  - `Readme.rtf`

## 来源与许可

Readme 原文: "A city-scale dataset of public electric vehicle charging transactions and infrastructure. Open access. Published: 21 July 2026."

用户确认该数据有明确开放许可; 具体条款(如 CC BY 4.0)与 DOI 待补充. 在补齐前, 原始数据仍只本地使用, 不再分发.

## 规模

| 文件 | 行数 | 日期范围 | 站点数 | 充电桩数 |
|---|---:|---|---:|---:|
| orders_2025-01 | 2,137,234 | 2025-01-01 至 2025-01-31 | 6,246 | 43,353 |
| orders_2025-07 | 6,407,461 | 2025-07-01 至 2025-07-31 | 7,972 | 62,936 |
| stations | 8,553 | - | 8,553 | - |

充电量与费用:

- 2025-01: 61.9 GWh, 总费用约 7,338 万元, 平均 1.186 元/kWh(电费 0.695 + 服务费 0.490).
- 2025-07: 176.0 GWh, 总费用约 19,205 万元, 平均 1.091 元/kWh(电费 0.707 + 服务费 0.385).

订单特征:

- 设备以直流为主: 2025-01 直流 1,938,830 条, 交流 197,225 条; 2025-07 直流 5,889,298 条, 交流 518,163 条.
- 时长中位数 50.2 min(1 月) / 40.5 min(7 月); 95 分位 227.5 / 177.7 min.
- 单次电量中位数 25.06 / 23.61 kWh; 95 分位 62.13 / 61.45 kWh.
- 1 月有 1,179 条订单缺少设备类型与额定功率, 其余字段完整.

站点特征:

- 建设场景: 其他 2,577, 公共机构 1,791, 居住区 1,208, 企事业单位 1,093, 大型建筑配建停车场 533, 写字楼 501, 居民区 339, 工业园区 159.
- 站点总功率分位数: 4 kW / 44 / 140 / 480 / 1,200 / 5,541 / 18,120 kW.
- 枪数分位数: 1 / 4 / 8 / 12 / 24 / 70 / 876.
- 交流枪合计 52,129; 直流枪合计 46,511.

## 字段

订单表:

```
transaction_date, equipment_classification, rated_gun_power_kw,
station_id, pile_id, duration_min, charge_start_time, charge_end_time,
total_elec_kwh, total_elec_fee, total_service_fee, total_fee
```

站点表:

```
geocoding, station_id, construction_site, station_total_power_kw,
piles_num, dc_piles_num, ac_piles_num,
charging_gun_num, dc_charging_gun_num, ac_charging_gun_num
```

## 对本项目的适用性

适合:

- 北京公共充电需求, 价格与服务费的真实分布校准.
- 站点级小时负荷曲线, 峰值与变压器容量分析.
- 交流桩子集可构造"公共慢充"V2G 场景; 直流快充默认按不可双向处理.
- 与合成车队/广东电价做中国场景的外部效度对照.

不适合直接作为主 V2G 车队:

- 没有用户申报离网时间, 期望 SOC, 到达 SOC, 参与意愿.
- 公共快充停留中位数 40-50 min, V2G 可用窗口短; 且直流快充通常不支持双向.
- 需要额外合成到达 SOC, 容量, 意愿, 并明确标注.

## 接入状态

已新增 `src/v2g/data_beijing.py` 与 `python -m v2g.cli demo-beijing`; Streamlit 应用可选"北京公共充电订单". 默认使用 2025-01-15 与交流桩站点 ST_007399, 时间轴 08:00-次日 08:00; 电价由订单加权推导, 放电价为 0.5 倍电价的合成假设.

## 后续接入建议

1. 新增 `src/v2g/data_beijing.py`: 读取 parquet, 按站点/日期筛选, 构造 `FleetDay`.
2. 站点功率上限用 `station_total_power_kw`, EVSE 数用 `charging_gun_num`.
3. 默认只用交流桩构造 V2G 场景; 直流桩用于负荷与价格校准.
4. 到达/离开时间用 `charge_start_time`/`charge_end_time`; 需求增量用 `total_elec_kwh`; 到达 SOC/容量/意愿为合成字段.
5. 增加离线 fixture 测试与 `data/README.md` 说明.
