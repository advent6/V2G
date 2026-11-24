# 长安 300EV 实车电池工况数据 - 快照清单

## 文件

- 原始压缩包: `data/raw/other/changan_300ev.zip`
- 大小: 113,479,654 bytes
- SHA256: `05af63bc5dc01709c0c79786b1c5dcdd9ba567734e03c45c3a41b8820aede79a`
- 解压目录: `data/raw/other/changan_300ev/`
- CSV: `vin93.csv`, 907,233,011 bytes

## 来源与许可

- 论文: Liu, H., Li, C., Hu, X. et al. Multi-modal framework for battery state of health evaluation using open-source electric vehicle data. *Nature Communications* 16, 1137 (2025).
- DOI: `10.1038/s41467-025-56485-7`
- 许可: **CC BY-NC-ND 4.0**(非商业, 禁止演绎/修改后再分发).
- 使用边界: 仅本地研究; 不复制原始行级数据; 只发布聚合统计, 代码与模型, 不再分发原始数据.

## 规模与画像

| 指标 | 数值 |
|---|---:|
| CSV 行数 | 1,203,513 |
| 有效行 | 1,194,100 |
| 无效/缺失行 | 9,395 |
| SOC 越界异常 | 18 |
| 时间跨度 | 约 1,365 天(3.74 年) |
| 里程 | 66,294.6 km |
| SOC 范围 | 1-100% |
| 等效满循环 | 210.23 |
| 雨流循环数 | 1,660 |
| DoD 中位数 / 均值 | 1.0% / 12.57% |
| 温度范围 | -14 ~ 45 C |
| 高温(>=35 C)行占比 | 4.61% |
| 功率 p95 | 22.39 kW |
| C-rate p95(按 60 kWh 假设) | 0.373 |

DoD 分布:

| DoD 区间 | 循环数 | 占比 |
|---|---:|---:|
| 0-5% | 1,108.0 | 66.7% |
| 5-10% | 132.0 | 8.0% |
| 10-20% | 98.5 | 5.9% |
| 20-40% | 121.0 | 7.3% |
| 40-60% | 61.0 | 3.7% |
| 60-80% | 76.0 | 4.6% |
| 80-100% | 63.5 | 3.8% |

## 字段

```
terminaltime, soc, speed, totalodometer, chargestatus,
totalvoltage, totalcurrent, minvoltagebattery, maxvoltagebattery,
mintemperaturevalue, maxtemperaturevalue, batteryvoltage, probetemperatures
```

`chargestatus`: 3 行驶, 1 充电, 4 充电相关/满电, 255 无效/缺失(推断).

## 接入状态

- loader/画像: `src/v2g/data_battery.py`
- CLI: `python -m v2g.cli battery-profile --capacity-kwh 60 --out results/battery_profile.json`
- 输出: 行数, 里程, SOC/温度/功率分布, 雨流循环与 DoD 直方图.

## 限制

- 单车数据, 无 SOH 标签, 不能直接标定 `N_ref`/`k`.
- 文件不含电池容量; C-rate 需假设容量(默认 60 kWh), 因此 C-rate 仅作量级参考.
- `terminaltime` 有 13,653 次回退; 画像按回退或 >2h 间隔切分行程段.
- 状态映射由字段样例推断, 未在 Readme 中给出.
- CC BY-NC-ND 4.0: 不再分发原始或修改后的行级数据.
