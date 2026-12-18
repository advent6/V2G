# V2G 车队多目标优化调度系统

兼顾电池健康与用户意愿的车网互动(V2G)车队调度仿真. 系统以车机智能体上报的离网时间与期望 SOC 为约束, 用 MILP 求解充放电功率曲线, 在调峰/套利收益与电池折旧之间做多目标权衡, 并提供 Streamlit 交互软件与可复跑实验.

## 核心能力

- **感知**: 车机智能体上报离网时间, 期望 SOC, 参与意愿与双向能力; 支持提前离网, 需求偏差与退出事件.
- **决策**: Pyomo + HiGHS 的车辆级 MILP; 充放电互斥, SOC 动态, EVSE/变压器约束, 终端 SOC 可达集包络, 站点净进口/净出口结算.
- **电池健康**: DoD 感知的线性吞吐退化成本 + 雨流计数/Miner 事后校核; LFP/NMC 参数可切换.
- **不确定性**: 离网时间分位数鲁棒缓冲; 需求噪声与参与率作为情景参数; 报告样本外覆盖率与缺口.
- **多目标**: payoff table + 归一化加权和 + ε-约束 Pareto 前沿; 输出膝点.
- **闭环仿真**: 日前计划 + 滚动 MPC; 执行层限幅; 6 类基线; 完整经济/电网/可靠性/电池指标.
- **交互软件**: 6 个页签, 支持场景配置, 调度回放, 单车分析, Pareto 前沿, 数据溯源与 CSV 导出.

## 快速开始

```bash
cd V2G
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m v2g.cli verify
python -m v2g.cli demo --vehicles 30 --days 2 --tariff gd_2026
streamlit run app.py
```

没有 `.venv` 时:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install pyomo==6.11.0 highspy==1.16.0 streamlit==1.67.0 plotly==7.1.0 rainflow==3.2.0
.venv/bin/pip install -e .
```

## Streamlit Community Cloud

仓库根目录的 `requirements.txt` 供云端 pip 安装依赖; `app.py` 通过 `sys.path` 直接使用 `src/v2g`, 不依赖 editable install. 云端默认使用合成车队, `data/raw` 不在仓库里.

部署时在 https://share.streamlit.io 选择仓库 `advent6/V2G`, 分支 `main`, 入口 `app.py`. 若云端仍误用 Poetry, 确认 `requirements.txt` 在仓库根目录且已被推送到 `main`.

如果日志出现 Python 3.14 的 `AttributeError: 'NoneType' object has no attribute '__dict__'` 或 `KeyError: 'v2g.xxx'`, 这是 Cloud 默认 Python 3.14 与本地模块加载的兼容问题. 我们在 dataclass 模块中去掉了 `from __future__ import annotations` 作为兼容; 若仍复现, 在部署的 Advanced settings 选择 Python 3.12 后重新部署(Python 版本部署后不能直接改, 需删除重建).

## 数据

### 合成车队(默认, 离线可复现)
确定性生成中国通勤场景: 晚高峰/早高峰/午间到达, 停留 4-14 h, 需求 8-45 kWh, 容量 40-80 kWh, 到达 SOC 独立采样. 站点变压器与基础负荷按比例缩放. 所有字段标注 synthetic.

### ACN-Data(官方路径, 需 Token)
1. 在 https://ev.caltech.edu/register 注册.
2. 设置 `export ACN_TOKEN=...`.
3. 运行 `python -m v2g.cli fetch-acn --site caltech --start 2019-01-01 --end 2019-11-30`.
4. 在应用中选择 ACN 数据源并选定日期.

ACN-Data 仅限教育/研究用途, 原始会话不得再分发. ACN 不提供到达 SOC 与电池容量, 本项目独立采样并在 UI 标注.

### ElaadNL 公开数据(无需 Token)
```bash
python -m v2g.cli fetch-elaad
```
数据为荷兰 a.s.r. 办公停车场 55,379 条真实会话, CC BY-NC-SA 4.0, 仅限非商业研究. 声明离网时间与到达 SOC 为派生/合成字段.

### 北京公共充电订单(真实, 无 Token)
- 位置: `data/raw/other/beijing_public_charging/`; 2025-01/07 共约 854 万条订单, 8,553 个站点.
- 时间轴默认按 08:00-次日 08:00 组织; 默认只用交流桩构造 V2G 场景, 直流桩用于负荷/价格校准.
- 充电价由当日订单的"电费 + 服务费"按小时电量加权推导; 放电价为 0.5 倍电价的合成假设.
- 到达 SOC, 容量, 参与意愿为合成字段; 原始数据不入库.
- 许可: 用户确认有开放许可, 具体条款待补充.

```bash
python -m v2g.cli demo-beijing --date 2025-01-15 --vehicles 30
```

### 实车电池工况(长安 300EV)
- 位置: `data/raw/other/changan_300ev/`; 120.35 万行, 3.74 年, 66,295 km.
- 画像: DoD 中位数 1%, 66.7% 雨流循环 <5% DoD; 温度 -14~45 C; 功率 p95 22.4 kW.
- 用途: 校核浅循环退化与温度/C-rate 假设; 无 SOH 标签, 不能直接标定 `N_ref`/`k`.
- 许可: CC BY-NC-ND 4.0; 仅本地研究, 不再分发原始或修改后的行级数据.

```bash
python -m v2g.cli battery-profile --capacity-kwh 60 --out results/battery_profile.json
```

### 实车多车充电与衰减校验(BatICM 20EV)
- 位置: `data/raw/other/baticm_ev_charging/csv/`; 20 辆北汽 EU500 (CATL NCM 145 Ah, 90 串), 1,610 万行, 29 个月, 30,626 次充电会话.
- 画像: 起始 SOC 中位 34.8% (拟合 `Beta(2.09, 3.64)`), 单次充深中位 58.0%, 温度均 33.0 C (>=35 C 占比 49.9%), 精确 C-rate p95 为 0.49 C.
- 校验: 20 车实测容量由 133.65 Ah 衰减至 114.79 Ah (均降 13.00% 标称) vs 本项目 NMC 模型前向预测 13.70% (循环 11.09% + 日历 2.61%, 预测/实测中位比 1.083).
- 许可与引用: **MIT License**, 使用需引用原论文 Deng et al., *Applied Energy* 339 (2023), 120954 (DOI `10.1016/j.apenergy.2023.120954`). 原始数据不入库, 仅保存聚合统计 `results/baticm_profile.json`.

```bash
python -m v2g.cli baticm-profile --out results/baticm_profile.json
```

### 电价场景
- `gd_2026`: 广东珠三角 2026-01 充电分时价 + V2G 放电上网价(广州/深圳试点, 2026-12-31 到期).
- `js_2026`: 江苏 2026-01 近似情景, 放电价用净计量近似, 仅作敏感性.
- `us_tou_synth`: 美国工作场所合成 TOU, 仅用于 ACN 行为对照.
- `flat`: 平价零套利校验.

内部统一 96 点, 充电价与放电价严格分离.

## 目录结构

```
app.py                      Streamlit 入口(6 个页签)
config/params.toml          唯一参数注册表
config/tariffs/*.toml       电价场景
config/experiments/*.toml   实验矩阵
src/v2g/config.py           配置校验与退化派生量
src/v2g/battery.py          雨流计数, DoD 标定, 日历老化
src/v2g/fleet.py            车队实例, 合成数据, 鲁棒缓冲
src/v2g/tariff.py           24/96 点电价
src/v2g/data_acn.py         ACN API 客户端与清洗
src/v2g/data_elaad.py       ElaadNL 下载与构造
src/v2g/data_battery.py     长安 300EV 实车工况雨流画像
src/v2g/data_baticm.py      BatICM 20 车充电画像与 NMC 退化校验
src/v2g/optimizer.py        Pyomo MILP
src/v2g/pareto.py           加权和/ε-约束 Pareto
src/v2g/simulation.py       闭环仿真, 基线, 指标
src/v2g/experiments.py      实验矩阵与统计
src/v2g/cli.py              命令行入口
tests/                      单元/集成/应用测试
docs/                       模型, 数据, 实验, 部署说明
```

## 关键口径

- 功率变量为电网侧 AC kW; SOC 动态与退化吞吐按电池侧换算.
- 站点只按计量点净进口/净出口结算, 不按每车净额结算.
- 退化成本统一为元/kWh 电池侧吞吐; `lambda_thr = lambda_dis/2`.
- 未达标缺口按 `shortfall_penalty`(默认 5 元/kWh)货币化, 但只惩罚可避免缺口; 物理不可行部分单列, 不惩罚策略. 用户需求在 MILP 中仍是硬约束.
- 终端 SOC 使用可达集包络, 允许离网前先放电再回充.
- 调峰容量结算是可关闭的合成情景参数, 默认 0; 打开后必须在 UI 与报告中标注, 不把未签约的容量/辅助服务收益写成真实收入.

## 演示结果(合成 30 辆, 广东电价, 2 日平均)

### 默认经济情景(调峰容量结算 0)

| 策略 | 车队净成本(含退化、缺口与越限) 元/日 | 相对 V1G 总增量 元/日 | 峰值削减 % | SOC 达标率 |
|---|---:|---:|---:|---:|
| B0 无序充电 | 426.5 | -12.2 | 0.0 | 100.0% |
| B1 谷时 V1G | 414.3 | 0.0 | -5.2 | 86.7% |
| B2 确定性 V2G | 471.6 | -57.3 | -4.7 | 68.3% |
| B4 鲁棒 V2G | 416.7 | -2.3 | -4.4 | 88.3% |

无调峰容量结算时, 鲁棒 V2G 比 V1G 贵约 2.4 元/日, 但达标率高 1.7 个百分点; 确定性 V2G 因提前离网缺口大(22.8 kWh), 计入缺口惩罚后反而比 V1G 贵 57.3 元/日. 上表含缺口惩罚与越限惩罚. 这说明"套利收益"与"用户可靠性"存在明确权衡, 不能只看电费.

### 合成调峰容量结算情景(2 元/kW/日)

| 策略 | 车队净成本(含退化、缺口、越限与调峰) 元/日 | 相对 V1G 总增量 元/日 | 峰值削减 % | SOC 达标率 | 调峰结算 元/日 |
|---|---:|---:|---:|---:|---:|
| B1 谷时 V1G | 439.7 | 0.0 | -5.2 | 86.7% | -25.4 |
| B2 确定性 V2G | 467.0 | -27.2 | 6.8 | 63.3% | +33.8 |
| B4 鲁棒 V2G | 401.5 | +38.3 | 5.9 | 88.3% | +29.3 |

车队净成本 = 站点净成本 - 基础负荷电费 + 退化成本 + 可避免缺口惩罚 + 越限惩罚 - 调峰容量结算. 调峰容量结算是可关闭的合成情景, 默认 0; 上表仅用于说明机制, 不是真实市场报价.

### 真实数据验证(ElaadNL)

ElaadNL a.s.r. 办公停车场会话, 2024-01-18, 20 辆, 广东电价. 默认情景下: 鲁棒 V2G 达标率 100%, 相对 V1G 净成本约 +22.0 元/日(缺口惩罚计入后, 鲁棒比 V1G 更便宜); 打开 2 元/kW/日 合成调峰结算后, 鲁棒 V2G 相对 V1G 总增量约 +110.6 元/日, 峰值削减 15.9%. 详见 `docs/RESULTS.md`.

### 北京公共充电(30 辆, 2025-01-15, 交流桩)

| 策略 | 车队净成本(含退化、缺口与越限) 元/日 | 相对 V1G 总增量 | 峰值削减 | SOC 达标率 |
|---|---:|---:|---:|---:|
| B0 无序 | 669.6 | -25.9 | 0.0% | 100.0% |
| B1 V1G | 643.8 | 0.0 | -6.8% | 93.3% |
| B2 确定性 V2G | 717.5 | -73.7 | 29.0% | 80.0% |
| B4 鲁棒 V2G | 632.9 | +10.9 | 7.1% | 93.3% |

推导电价下放电价较低, 优化器基本不放电; 收益来自充电时段优化与削峰. 鲁棒 V2G 比 V1G 便宜约 10.9 元/日, 达标率同为 93.3%; 确定性 V2G 因 25.8 kWh 缺口被罚, 净成本最高. 详见 `docs/RESULTS.md`.

### 实车电池工况画像

长安 300EV 单车数据: 120.35 万行, 3.74 年, 66,295 km, 210 等效满循环. 雨流计数 1,660 个循环, DoD 中位数 1%, 66.7% 循环 <5% DoD, 3.8% 循环 >80% DoD; 温度最高 45 C, 4.61% 采样行 >=35 C. 这支持"浅循环占主导, 不能只用 80% DoD 循环寿命"的建模判断.

BatICM 20 辆实车充电数据 (北汽 EU500, CATL NCM 145 Ah): 1,610 万行, 29 个月, 30,626 次充电会话. 起始 SOC 中位数 34.8% (拟合 Beta(2.09, 3.64)); 20 车实测容量由 133.65 Ah 衰减至 114.79 Ah (均降 13.00% 标称), 与本项目 NMC 模型开箱前向预测 13.70% (中位比 1.083) 高度吻合. 详见 `docs/BATTERY_DATA.md`.

## 测试

```bash
# 使用项目虚拟环境, 避免系统 Python 缺少 pyomo/highspy/rainflow
.venv/bin/python -m pytest -q
# 或
make test
```

如果直接运行系统 `pytest`, 请先 `source .venv/bin/activate`; 否则会报
`ModuleNotFoundError: No module named 'rainflow'/'pyomo'` 等依赖缺失.

覆盖单位换算, 雨流/DoD 标定, 电价展开, 车队约束, MILP 终端 SOC/互斥/零套利/站点软约束, 闭环仿真, Pareto 非支配, ACN/ElaadNL 离线 fixture, Streamlit AppTest.

## 许可

代码 MIT. 数据许可各自独立: ACN-Data 研究专用; ElaadNL CC BY-NC-SA 4.0; 长安 300EV CC BY-NC-ND 4.0; BatICM 20EV 为 MIT (需引用原论文 Deng et al., Applied Energy 2023); 合成数据 CC BY 4.0. 原始数据不进入仓库.
