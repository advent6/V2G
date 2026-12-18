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

---

## 7. 多车实车充电与 NMC 退化校验 (BatICM 20 辆北汽 EU500)

为补齐长安 300EV 单车数据在"多车统计, 已知化学体系/标称容量, 实测容量衰减轨迹"三个维度的不足, 项目同步接入了 BatICM 公开的 20 辆实车充电数据集.

### 7.1 来源, 规格与许可

- 仓库: https://github.com/BatICM/battery-charging-data-of-on-road-electric-vehicles
- 论文 (使用必须引用): Deng Z, Xu L, Liu H, Hu X, Duan Z, Xu Y. Prognostics of battery capacity based on charging data and data-driven methods for on-road vehicles. *Applied Energy*. 2023;339:120954. DOI `10.1016/j.apenergy.2023.120954`.
- 许可: **MIT License**; 原始 1.1 GB CSV 保留在本地 `data/raw/other/baticm_ev_charging/csv/` (不入 git), 仅导出 40 KB 聚合画像 `results/baticm_profile.json` 供 UI 展示.
- 规格: 20 辆北汽 BAIC EU500 商用电动车 (`#1`~`#20`), 宁德时代 **CATL NCM** 电池, 标称容量 **145 Ah**, 90 串 (约 47.63 kWh), 32 个温度传感器; 清单见 `data/manifests/baticm_ev_charging.md`.

### 7.2 20 车画像与 NMC 模型一致性校验

| 指标 | 数值 |
|---|---:|
| 车辆数 / 观测跨度 | 20 辆 / 均 844.2 天 (2019-07 ~ 2021-11, 29 个月) |
| 总行数 / 有效行 | 16,100,728 / 16,063,805 |
| 真实充电会话 (dt>600s) | 30,626 (单车均 732.1 EFC) |
| 无丢包容量提取片段 (dt>10s) | 51,826 |
| 充电起始 SOC (p10 / 中位 / 均值 / p90) | 13.6% / 34.8% / 36.5% / 62.4% |
| 起始 SOC Beta 矩估计 vs 合成参考 | Beta(2.09, 3.64) vs 合成 Beta(2.0, 2.5) |
| 充电结束 SOC 中位 / 单次充深 Delta SOC 中位 | 97.6% / 58.0% |
| 温度范围 / 均值 / >=35 C 占比 | 0.0 ~ 49.0 C / 33.0 C / 49.88% |
| 功率 p50 / p95 | 18.09 / 25.76 kW |
| 精确 C-rate (145 Ah) p50 / p95 / max | 0.346 / 0.490 / 0.694 C |
| 20 车容量衰减 (首 3 月均 -> 末 3 月均) | 133.65 Ah (92.2%) -> 114.79 Ah (79.2%) |
| 观测窗口衰减 (相对 145 Ah 标称) | 均值 13.00% (中位 12.60%, IQR 12.07%-13.54%) |
| `battery.py` NMC 模型前向预测 | 均值 13.70% (循环 11.09% + 日历 2.61%) |
| 模型预测 / 实测中位比 | **1.083** |

### 7.3 与长安 300EV 的互补意义及边界

1. **NMC 退化量级背书**: 未对 `config/params.toml` 的 NMC 默认参数 (`N_ref=2000, D_ref=0.8, k=0.90`) 做任何拟合, 直接前向带入 20 辆车 29 个月的真实充电深度与温度, 模型预测总衰减均值 13.70% 与实车提取衰减均值 13.00% 高度一致 (中位比 1.083).
2. **到达 SOC 先验校核**: 30,626 次真实充电会话的起始 SOC 矩估计为 `Beta(2.09, 3.64)` (中位 34.8%), 验证了项目采用右偏 Beta 分布采样到达 SOC 的形态合理性; 商用车因高强度运营偏低约 8 个百分点, 合成私家车场景保留 `Beta(2.0, 2.5)` (理论均值 44.4%).
3. **高温与精确 C-rate 证据**: 实车充电期间 49.88% 的采样点最高温度 >=35 C (均值 33.0 C), p95 倍率 0.49 C (按已知 145 Ah 精确计算), 进一步支持日历老化温度乘子的必要性.
4. **明确边界**: BatICM 仅含商用运营 NCM 车辆的充电段 (无行驶微循环, 无站点并发与拔枪空闲时间), 不替代 ACN / ElaadNL / 北京订单做车队调度主仿真; 实车容量为安时积分估计值, 仅用于量级校核而非实验室真值参数反演.

### 7.4 使用方式

```bash
python -m v2g.cli baticm-profile --out results/baticm_profile.json
```
