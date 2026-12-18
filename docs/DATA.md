# 数据与许可

## 1. 数据源总览

| 数据源 | 级别 | 用途 | 许可 | 获取 |
|---|---|---|---|---|
| ACN-Data | 会话级 | 主真实数据路径: 到达/离开/交付电量/用户申报 | 仅教育/研究, 不再分发 | 注册 token + API |
| ElaadNL 4TU | 会话级 | 公开真实数据, 无 token 可复现 | CC BY-NC-SA 4.0 | 直接下载 zip |
| 北京公共充电 | 交易级 | 公共快充负荷/价格校准, 交流桩 V2G 场景 | 用户确认开放许可, 具体条款待补 | 本地 parquet |
| 长安 300EV | 电池工况 | 单车行驶+充电雨流 DoD 与温度分布校核 | CC BY-NC-ND 4.0, 仅本地研究 | 本地 CSV |
| BatICM 20EV | 电池充电 | 20 车到达 SOC 先验, 精确 C-rate 与 NMC 衰减量级校核 | MIT (需引用原论文) | GitHub 仓库 |
| 合成车队 | 车辆级 | 离线演示与方法验证 | 本项目生成 CC BY 4.0 | 代码生成 |
| UrbanEV | 站点聚合 | 外部负荷校验(未接入主流程) | CC0 1.0 | Dryad |
| 中国电价 | 表 | 广东/江苏情景 | 公开公告, 引用来源 | 文档内置 |

原始数据不进入 git 仓库; `data/raw/` 已加入 `.gitignore`.

## 2. ACN-Data

### 2.1 获取

```bash
export ACN_TOKEN=...
python -m v2g.cli fetch-acn --site caltech --start 2019-01-01 --end 2019-11-30
```

API: `https://ev.caltech.edu/api/v1/sessions/{site}`; 站点 `caltech`, `jpl`, `office001`.
认证: Basic `(token, "")` 或 Bearer; 分页 `_links.next`; 默认 25 条/页, 本项目用 100 条/页; 保守 1 req/s.

### 2.2 字段

- `connectionTime`, `disconnectTime`: RFC 1123 UTC; 用站点 `timezone` 转本地时.
- `kWhDelivered`: 实际交付电量.
- `userInputs`: 列表; 取 `modifiedAt` 最新; 含 `kWhRequested`, `requestedDeparture`, `minutesAvailable`.
- `sessionID`, `stationID`, `userID`, `timezone`.

ACN 不提供到达 SOC 与电池容量. 本项目:

- 到达 SOC 独立采样 `Beta(2.0,2.5)` 截断到 0.12-0.88, 与需求解耦.
- 容量采样 40-80 kWh, 标注 synthetic.
- 声明需求优先用 `kWhRequested`; 未申报会话用 `kWhDelivered` 作右截尾下界, 标注 `unclaimed_right_censored`.
- 实际离网用 `disconnectTime`; `doneChargingTime` 不可靠, 仅用于空闲分析.
- 声明离网优先用 `requestedDeparture`, 否则等于实际离网.

### 2.3 清洗

- 时长 < 15 min 或 > 48 h 丢弃.
- 电量 <= 0, > 100 kWh, 或 > 25 kW x 时长 x 1.25 丢弃.
- 按 `sessionID` 去重.
- 2019-10-10 之前 Web 界面有 7-8 h 时区 bug; 本项目只用 API, 不混用 Web 下载.
- 单日仿真将跨夜会话截断到 24:00; 这是简化, 报告需注明.

### 2.4 许可

注册页原文: "By registering you agree to use ACN-Data only for educational and research purposes."
引用: Lee, Li, Low, *ACN-Data: Analysis and Applications of an Open EV Charging Dataset*, e-Energy 2019, DOI 10.1145/3307772.3328313.

## 3. ElaadNL

### 3.1 获取

```bash
python -m v2g.cli fetch-elaad
```

DOI: `10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13.v2`
规模: 55,379 条会话, 3,409 个匿名 EV ID, 168 个 EVSE, 2020-08-25 至 2024-10-02.
时间: 文档说明为 Europe/Amsterdam 本地时; 无时区列; DST 歧义/缺失时段丢弃.

### 3.2 字段与派生

- `start_datetime`, `end_datetime`, `total_energy`, `evse_uid`, `capacity_kwh`.
- 无申报离网与期望 SOC: 声明离网 = 实际离网 + 晚申报偏差; 到达 SOC 独立采样; 标注 derived/synthetic.
- `capacity_kwh` 仅约 6.9% 非空; 非空时使用, 否则 40-80 kWh 采样.

### 3.3 许可

CC BY-NC-SA 4.0, 仅限非商业研究; 原始数据不再分发.

## 3.5 北京公共充电订单

### 3.5.1 文件与规模

- 位置: `data/raw/other/beijing_public_charging/`
- 文件: `orders_2025-01_public.parquet`(213.7 万行), `orders_2025-07_public.parquet`(640.7 万行), `stations_public.parquet`(8,553 站).
- SHA256: `fbe4166ef404a046a1ff0cc4a06d5da18435e55c221dbca9cecaf85124fcc03b`(zip).

订单字段:

```
transaction_date, equipment_classification, rated_gun_power_kw,
station_id, pile_id, duration_min, charge_start_time, charge_end_time,
total_elec_kwh, total_elec_fee, total_service_fee, total_fee
```

站点字段:

```
geocoding, station_id, construction_site, station_total_power_kw,
piles_num, dc_piles_num, ac_piles_num,
charging_gun_num, dc_charging_gun_num, ac_charging_gun_num
```

画像: 2025-01 平均 1.186 元/kWh(电费 0.695 + 服务费 0.490); 2025-07 平均 1.091 元/kWh. 时长中位数 40-50 min, 单次电量中位数约 24 kWh. 直流订单占多数; 交流枪合计 52,129, 直流枪 46,511.

### 3.5.2 接入方式

- loader: `src/v2g/data_beijing.py`.
- CLI: `python -m v2g.cli demo-beijing --date 2025-01-15 --vehicles 30`.
- Streamlit: 数据源选"北京公共充电订单", 选择日期/站点/是否仅交流桩.
- 时间轴: 默认 08:00 至次日 08:00; 交易日晚间的长时交流会话可完整落入窗口.
- 电价: 由当日订单的 (电费 + 服务费)/电量 按小时电量加权推导; 放电价为 0.5 倍电价的合成假设.

### 3.5.3 合成字段与限制

- 到达 SOC, 容量, 参与意愿, 双向能力为合成字段.
- 没有用户申报离网/期望 SOC; 声明离网由实际离网加偏差生成.
- 直流快充默认不可双向; 默认只用交流桩构造 V2G 场景.
- 公共快充停留短, V2G 可用窗口有限; 结论主要体现智能充电/削峰, 不是长时 V2G 套利.
- 许可: 用户确认有开放许可, 具体条款与 DOI 待补充; 补齐前原始数据只本地使用.

## 3.6 实车电池工况(长安 300EV)

- 位置: `data/raw/other/changan_300ev/vin93.csv`, 907 MB, 120.35 万行.
- 论文: Liu et al., Nature Communications 16, 1137 (2025), DOI `10.1038/s41467-025-56485-7`.
- 许可: CC BY-NC-ND 4.0; 仅本地研究, 不再分发原始或修改后的行级数据.
- 字段: 时间, SOC, 车速, 里程, 充电状态, 总电压/电流, 单体电压, 温度.
- 画像: 3.74 年, 66,295 km, 210 等效满循环; DoD 中位数 1%, 66.7% 循环 <5%; 温度 -14~45 C.
- 接入: `src/v2g/data_battery.py`; `python -m v2g.cli battery-profile`.
- 限制: 单车, 无 SOH 标签, 容量未知; 不能直接标定 `N_ref`/`k`, 只用于分布校核. 详见 `docs/BATTERY_DATA.md`.

## 3.7 实车多车充电与衰减数据 (BatICM 20EV)

- 仓库: https://github.com/BatICM/battery-charging-data-of-on-road-electric-vehicles
- 位置: `data/raw/other/baticm_ev_charging/csv/` (`#1.csv`~`#20.csv`, 合计 1.1 GB, 1,610 万行).
- 论文 (使用必须引用): Deng Z, Xu L, Liu H, Hu X, Duan Z, Xu Y. Prognostics of battery capacity based on charging data and data-driven methods for on-road vehicles. *Applied Energy*. 2023;339:120954. DOI `10.1016/j.apenergy.2023.120954`.
- 许可: **MIT License**; 原始数据不入 git, 仅导出 40 KB 聚合画像 `results/baticm_profile.json` 供本地与 UI 展示.
- 规格: 20 辆北汽 EU500 商用车, CATL NCM 145 Ah 90 串, 32 个温度传感器, 跨度 29 个月.
- 画像与校验: 30,626 次真实充电会话, 起始 SOC 中位 34.8% (拟合 `Beta(2.09, 3.64)`), 单次充深中位 58.0%, p95 倍率 0.49 C; 20 车容量由 133.65 Ah 衰减至 114.79 Ah (观测衰减均值 13.00% vs 本项目 NMC 模型前向预测 13.70%, 中位比 1.083).
- 接入: `src/v2g/data_baticm.py`; `python -m v2g.cli baticm-profile --out results/baticm_profile.json`.
- 限制: 仅含商用 NCM 充电段, 无行驶微循环与站点级并发/空闲停留信息, 不替代 V2G 调度主数据源. 详见 `docs/BATTERY_DATA.md` 与 `data/manifests/baticm_ev_charging.md`.

## 4. 合成车队

### 4.1 生成逻辑

- 到达场景: 晚高峰 55%, 早高峰 30%, 午间 15%.
- 停留: 晚 9-13.5 h, 早 7-10 h, 午 3.5-7 h.
- 容量: 正态 60 ± 10, 截断 40-80 kWh.
- 到达 SOC: Beta(2.0,2.5) 映射到 0.10-0.90, 截断 0.12-0.88.
- 期望 SOC: Beta(4.0,2.0) 映射, 需求按容量与最大充电功率可行性截断.
- 声明离网: 实际离网 + 残差 `N(-12 min, 22 min)`, 用于鲁棒标定.
- 参与意愿与双向桩: Bernoulli, 可配.
- 并发约束: 贪心平移到达时段, 保证任意时刻连接数 <= EVSE 数.

### 4.2 基础负荷与站点

- 办公/园区型 24 h 曲线, 按无控 EV 峰值与 `baseload_share` 缩放.
- 站点变压器: 无控净负荷峰值的 1.05 倍与基础负荷峰值 1.02 倍取大; 这是情景假设, 不是真实设备参数.
- 调峰容量结算默认 0; 2 元/kW/日 为可选的合成情景参数.

## 5. 电价场景

### 5.1 广东 2026-01

- 充电: 谷 0.27987, 平 0.69117, 峰 1.15557 元/kWh; 谷 0-8/23-24, 峰 10-12/14-19.
- 放电: 0.453 元/kWh 基准乘峰平谷系数; 谷 0.17214, 平 0.453, 峰 0.77010.
- 充电价为 2026-01 月度价格; V2G 放电试点仅广州/深圳认定, 有效期至 2026-12-31; 2027 年机制不确定, 需单列无补贴情景.
- 来源: 广东电网 2026-01 代理购电公告.

### 5.2 江苏 2026-01

- 充电: 谷 0.475, 平 0.7309, 尖峰 1.0065 元/kWh.
- 放电: 采用净计量近似; 正式结算请以江苏能监办/发改委原文为准.
- 原始公告为 23 个时段点, 第 24 点按相邻平段补齐; 仅作情景敏感性.

### 5.3 美国合成 TOU

- 谷 0.16, 平 0.28, 峰 0.52 元/kWh; 放电 0.7 倍.
- 仅用于 ACN 行为对照, 不是真实供电公司费率.

### 5.4 平价

- 充电 0.6, 放电 0.3; 用于零套利单元测试.

## 6. 字段真实性约定

- `real`: 原始数据字段.
- `derived`: 清洗/派生字段, 如声明离网由实际离网加偏差.
- `synthetic`: 合成字段, 如到达 SOC, 电池容量, 用户意愿, 基础负荷, 部分电价.

UI 与报告必须显示 provenance, 不把合成字段写成真实观测.

## 7. 商业使用

ACN-Data 与 ElaadNL 均不允许直接进入商业产品. 商业路径需:

1. 使用 CC0 的 UrbanEV 聚合数据 + 合成车队; 或
2. 取得 Caltech/PowerFlex 与 4TU 的书面商业授权.

授权费用单列, 不包含在 500 元软件预算内.
