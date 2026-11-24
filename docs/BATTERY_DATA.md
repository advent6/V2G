# 实车电池工况数据画像

## 1. 来源

- 数据: 长安 300EV 单车 `vin93.csv`, 907 MB, 120.35 万行.
- 论文: Liu et al., Nature Communications 16, 1137 (2025), DOI `10.1038/s41467-025-56485-7`.
- 许可: CC BY-NC-ND 4.0; 仅本地研究, 不再分发原始或修改后的行级数据.
- 位置: `data/raw/other/changan_300ev/`; 清单: `data/manifests/changan_300ev.md`.

## 2. 字段

```
terminaltime, soc, speed, totalodometer, chargestatus,
totalvoltage, totalcurrent, minvoltagebattery, maxvoltagebattery,
mintemperaturevalue, maxtemperaturevalue, batteryvoltage, probetemperatures
```

`chargestatus` 由样例推断: 3 行驶, 1 充电, 4 充电相关/满电, 255 无效/缺失.

## 3. 画像结果

| 指标 | 数值 |
|---|---:|
| 有效行 | 1,194,100 |
| 时间跨度 | 约 1,365 天 |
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

| DoD | 循环数 | 占比 |
|---|---:|---:|
| 0-5% | 1,108.0 | 66.7% |
| 5-10% | 132.0 | 8.0% |
| 10-20% | 98.5 | 5.9% |
| 20-40% | 121.0 | 7.3% |
| 40-60% | 61.0 | 3.7% |
| 60-80% | 76.0 | 4.6% |
| 80-100% | 63.5 | 3.8% |

## 4. 对模型的意义

1. **浅循环占主导**: 66.7% 的雨流循环 DoD <5%, 中位数 1%. 用 80% DoD 循环寿命标定的单一线性退化成本会系统性低估浅循环损伤, 与 `battery.py` 的 DoD 感知修正方向一致.
2. **不能直接把 1% 当中位数塞进 lambda**: 实车 SOC 序列包含大量采样/附件波动, 不等同于 V2G 调度循环; 应使用 V2G 计划的 DoD 分布标定, 把实车分布作为保守性证据与敏感性区间.
3. **温度暴露存在**: 4.61% 的采样行 >=35 C, 最高 45 C; 温度乘子与高温敏感性是必要的.
4. **C-rate 量级**: 按 60 kWh 假设, p95 约 0.37C; 文件不含真实容量, 该值只作量级参考. 若真实容量约 31-42 kWh, p95 约 0.5-0.7C.
5. **无 SOH 标签**: 不能直接标定 `N_ref` 或 `k`; 只能校验 DoD/温度/C-rate 分布, 以及雨流实现的合理性.

## 5. 使用方式

```bash
python -m v2g.cli battery-profile --capacity-kwh 60 \
  --out results/battery_profile.json
```

输出 JSON 包含行数, 有效/无效行, 状态计数, 里程, SOC/温度/功率分布, 雨流循环数与 DoD 直方图.

## 6. 限制

- 单车, 单一车型/化学体系未知; 不能外推为车队统计.
- 容量未知, C-rate 依赖假设.
- `terminaltime` 有 13,653 次回退, 画像按回退或 >2h 间隔分段; 跨段循环会被切分.
- 状态字段含义为推断, 论文/数据说明未在 Readme 中给出.
- CC BY-NC-ND 4.0: 不发布原始或修改后的行级数据; 只发布聚合统计与代码.
