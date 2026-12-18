# BatICM 20 辆实车电池充电数据 - 快照清单

## 文件与位置

- 原始仓库克隆目录: `data/raw/other/baticm_ev_charging/` (不入 git, 已在 `.gitignore`)
- 原始压缩包: `#1.rar` ~ `#20.rar` (合计约 222 MB)
- 解压 CSV 目录: `data/raw/other/baticm_ev_charging/csv/` (`#1.csv` ~ `#20.csv`, 合计 1.1 GB)
- 聚合画像输出: `results/baticm_profile.json` (40 KB, 供本地与 UI 离线展示; `results/` 目录默认由 `.gitignore` 忽略)

## 来源, 许可与引用要求

- 仓库: https://github.com/BatICM/battery-charging-data-of-on-road-electric-vehicles
- 许可: **MIT License** (Copyright (c) 2023 Michael Teng).
- **必须引用原论文**:
  > Deng Z, Xu L, Liu H, Hu X, Duan Z, Xu Y. Prognostics of battery capacity based on charging data and data-driven methods for on-road vehicles. *Applied Energy*. 2023;339:120954. DOI: `10.1016/j.apenergy.2023.120954`.

```bibtex
@article{deng2023prognostics,
  title={Prognostics of battery capacity based on charging data and data-driven methods for on-road vehicles},
  author={Deng, Zhongwei and Xu, Le and Liu, Hongao and Hu, Xiaosong and Duan, Zhixuan and Xu, Yu},
  journal={Applied Energy},
  volume={339},
  pages={120954},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.apenergy.2023.120954}
}
```

## 车辆与电池规格

- 车队: 20 辆商用运营电动车 (`#1` ~ `#20`), 车型为北汽 **BAIC EU500**.
- 电池: 宁德时代 **CATL NCM** 三元电池包.
- 标称容量: **145 Ah**, 90 串 (估算标称能量约 47.63 kWh, 按 3.65 V 单体标称电压), 32 个温度传感器.

## 规模与画像

| 指标 | 数值 |
|---|---:|
| 车辆数 | 20 辆 |
| 总行数 / 有效行 | 16,100,728 / 16,063,805 |
| 观测跨度 | 2019-07 ~ 2021-11 (均 844.2 天, 29 个月) |
| 真实充电会话数 (dt>600s, >=5 min, dSOC>=2%) | 30,626 |
| 无丢包容积提取片段 (dt>10s, 论文法) | 51,826 |
| 单车均累计充电吞吐 | 732.1 EFC (37,264.3 kWh) |
| 充电起始 SOC (p10 / 中位 / 均值 / p90) | 13.6% / 34.8% / 36.5% / 62.4% |
| 起始 SOC Beta 矩估计拟合 | Beta(2.087, 3.636) (项目合成先验为 Beta(2.0, 2.5)) |
| 充电结束 SOC 中位 / 均值 | 97.6% / 92.8% |
| 单次充电深度 Delta SOC 中位 / 均值 | 58.0% / 56.3% |
| 充电时长中位 / 均值 | 74.2 min / 78.4 min |
| 温度范围 / 均值 | 0.0 ~ 49.0 C / 33.0 C |
| 高温 (>=35 C) 行占比 | 49.88% |
| 功率 p50 / p95 / max | 18.09 / 25.76 / 37.15 kW |
| 精确 C-rate (145 Ah) p50 / p95 / max | 0.346 / 0.490 / 0.694 C |
| 20 车容量衰减 (首 3 月均 -> 末 3 月均) | 133.65 Ah (92.2%) -> 114.79 Ah (79.2%) |
| 观测窗口实测衰减 (相对 145 Ah 标称) | 均值 13.00% (中位 12.60%, IQR 12.07%-13.54%) |
| 本项目 NMC 模型前向预测衰减 | 均值 13.70% (循环 11.09% + 日历 2.61%) |
| 预测 / 实测中位比 | 1.083 |

## 字段

```
record_time, soc, pack_voltage (V), charge_current (A),
max_cell_voltage (V), min_cell_voltage (V),
max_temperature (℃), min_temperature (℃),
available_energy (kw), available_capacity (Ah)
```

`charge_current (A)` 为负值表示充电; 采样中位间隔 8-10 s.

## 接入状态

- 模块: `src/v2g/data_baticm.py`
- CLI: `python -m v2g.cli baticm-profile --out results/baticm_profile.json`
- UI: `app.py` 自动加载 `results/baticm_profile.json` 展示 20 车容量衰减轨迹与起始 SOC 分布.
- 测试: `tests/test_baticm.py`

## 边界与限制

- 仅包含充电段, 不包含行驶中的放电与再生制动微循环, 不能直接做全工况雨流计数 (与长安 300EV 互补).
- 车辆为商用运营 NCM 电动车, 偏中速/快充且单次充电深度深 (中位 58%), 不能直接把该习惯外推为夜间长停私家车.
- 提取的容量轨迹来自安时积分 + 月度统计滤波, 并非实验室拆包真值; NMC 模型对比仅用于量级一致性校核, 不应表述为精确反演电芯物理寿命参数 `N_ref`/`k`.
- 缺少站点级并发, 充电桩占有与拔枪空闲时长, 不替代 ACN / ElaadNL / 北京订单用于 V2G 车队调度主仿真.
