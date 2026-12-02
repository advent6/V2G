# 数学模型

## 1. 单位与符号

- 时间: `dt=0.25 h`, 96 个时段/日.
- 功率: 电网侧 AC kW; 电量 kWh; 金额元; SOC 为 0-1 小数.
- 车辆 `i`, 时段 `t`, 电池容量 `E_i`, 充/放电效率 `eta_ch`, `eta_dis`.

所有优化变量中的 `p_ch`, `p_dis` 均为电网侧 AC 功率. 电池侧换算:

```
SOC 动态: e[i,t+1] = e[i,t] + dt*(eta_ch*p_ch[i,t] - p_dis[i,t]/eta_dis)
电池侧吞吐: eta_ch*p_ch[i,t] + p_dis[i,t]/eta_dis
```

## 2. 集合与参数

- `V`: 车辆; `T`: 时域; `T_i`: 车辆并网窗口.
- `a_i`: 到达时段; `d_i`: 离网时段; `e_i^0`: 到达电量.
- `e_i^req`: 期望电量(电池侧); `p_ch_max`, `p_dis_max`: 单桩功率.
- `L_t`: 基础负荷; `P_tx`: 变压器进口容量; `P_exp`: 反送容量.
- `pi_ch[t]`: 充电零售价; `pi_feed[t]`: 放电结算价; `c_deg`: 退化成本.
- `c_over`: 越限惩罚; `c_peak`: 调峰容量结算 元/kW/日.

## 3. 决策变量

```
p_ch[i,t] >= 0        充电 AC kW
p_dis[i,t] >= 0       放电 AC kW
u[i,t] in {0,1}       1=允许充电, 0=允许放电
e[i,t] >= 0           电池电量 kWh
p_imp[t], p_exp[t]    计量点进口/出口 kW
y[t] in {0,1}         进口/出口互斥
z[t] in {0,1}         全站充/放互斥
z_peak >= 0           日峰值进口 kW
s_over[t] >= 0        变压器越限 kW(软约束)
```

## 4. 约束

### 4.1 并网窗口与互斥

```
p_ch[i,t] = p_dis[i,t] = 0,  t not in T_i
0 <= p_ch[i,t] <= p_ch_max*u[i,t]
0 <= p_dis[i,t] <= p_dis_max*(1-u[i,t])
```

保留 `u` 二元变量, 防止补贴价差或 B3 无退化惩罚时出现同时充放套利.

### 4.2 SOC 动态与界

```
e[i,t+1] = e[i,t] + dt*(eta_ch*p_ch[i,t] - p_dis[i,t]/eta_dis)
SOC_min*E_i <= e[i,t] <= SOC_max*E_i
```

### 4.3 终端 SOC 可达集包络

先计算车辆在离网前以最大功率充电可达到的能量:

```
e_reach = e_i^0 + eta_ch*p_ch_max*(d_i - a_i)*dt
e_req_eff = min(e_i^req, SOC_max*E_i, e_reach)
```

对任意 `t <= min(d_i,H)` 施加包络:

```
e[i,t] >= max(SOC_min*E_i, e_req_eff - eta_ch*p_ch_max*(d_i - t)*dt)
```

这样允许车辆在离网前先放电到目标以下, 只要剩余时间足够以最大功率补回目标; 同时避免"放电后 SOC 不得低于目标+裕度"把 V2G 头寸压成零.

若 `e_req_eff < e_i^req`, 差额为物理不可行缺口, 单独报告, 不做静默投影.

### 4.4 站点计量点

```
p_imp[t] - p_exp[t] = L_t + sum_i(p_ch[i,t] - p_dis[i,t])
p_imp[t] <= 1e6*y[t]
p_exp[t] <= P_exp*(1-y[t])
s_over[t] >= p_imp[t] - P_tx
p_imp[t] <= P_tx + s_over[t]
```

进口侧越限为软约束, 以 `c_over` 惩罚; 出口侧为硬约束. 目标只对 `p_imp`/`p_exp` 结算, 不对每车分别净额结算, 避免"一部分车充电, 另一部分车放电, 站点净交换为零却赚价差"的内部套利.

### 4.5 全站充放互斥

```
sum_i p_ch[i,t] <= M_ch*(1-z[t])
sum_i p_dis[i,t] <= M_dis*z[t]
```

用于补贴价差情景, 防止同一时段全站一边充电一边放电.

## 5. 目标函数

### 5.1 运行净成本 f1

```
f1 = sum_t dt*(pi_ch[t]*p_imp[t] - pi_feed[t]*p_exp[t])
   + c_over*sum_t dt*s_over[t]
   + c_peak*z_peak
   - terminal_credit
```

- `terminal_credit` 仅用于滚动 MPC: 对离网时间超出时域的车辆, 按剩余时段平均充电价折算末端储能价值, 避免 MPC 在时域末端把电池放到最低 SOC.
- 调峰容量结算 `c_peak*(peak_ref - z_peak)` 中的常数项不影响 argmin, 目标中只保留 `+c_peak*z_peak`.
- 需求响应, 辅助服务, 容量补偿默认关闭; 如启用必须单列合同与考核规则.

### 5.2 电池退化成本 f2

```
f2 = lambda_thr * sum_t dt*(eta_ch*sum_i p_ch[i,t] + (1/eta_dis)*sum_i p_dis[i,t])
```

`lambda_thr` 为元/kWh 电池侧吞吐.

### 5.3 单目标与多目标

- 闭环仿真: `min f1 + f2`.
- Pareto: 先解 `min f1` 与 `min f2` 得 payoff table, 再做归一化加权和与 ε-约束.
- ε-约束: 在 `f2` 的 ideal 到 nadir 间取 N 个点, `min f1 s.t. f2 <= eps`.
- 非支配过滤后输出 f1/f2/EFC/峰值/缺口/求解时间/gap.

### 5.4 车队侧成本口径

站点净成本包含基础负荷电费, 不能直接回答"车主赚不赚钱". 报告同时给出:

```
ev_net_cost = (站点净电费 - 基础负荷电费) + 退化成本 + 缺口惩罚
ev_net_cost_with_peak = ev_net_cost - 调峰容量结算 + 越限惩罚
```

其中"站点净电费 - 基础负荷电费"把 V2G 对站点进口/出口的影响归因给车队. 缺口惩罚为 `shortfall_penalty`(元/kWh)乘以闭环**可避免缺口**(实际缺口减去物理不可行部分), 避免"靠不充满电省成本"的虚假收益; 越限惩罚为站点变压器越限电量按 `overload_penalty` 计价. 该口径仍不包含双向桩 CAPEX, 平台分成与用户补偿; 这些需在商业账本中单列.

## 6. 电池退化标定

参考循环:

```
lambda_dis_ref = c_pack*(1-residual)/(N_ref*D_ref)
lambda_thr_ref = lambda_dis_ref/2.0
```

DoD 损伤:

```
N(D) = N_ref*(D/D_ref)^(-k)
```

以实际循环 DoD 中位数 `D_med` 标定:

```
lambda_dis = lambda_dis_ref*(D_med/D_ref)^(k-1)
lambda_thr = lambda_dis/2.0
```

标定流程: 用参考 lambda 求一轮调度 -> 对 SOC 轨迹做雨流计数 -> 取 DoD 中位数 -> 更新 lambda. 当前实现为单次标定(不迭代), 因为 DoD 中位数对 lambda 的变化不敏感; 如需收敛可在此基础上再做固定点迭代. 测试日不调参.

评估层用雨流 + Miner 累积损伤独立校核, 报告 EFC, DoD 分布, 循环/日历容量损失, 等效 lambda 与优化 lambda 的比值. 线性吞吐是代理模型, 不预测绝对 SOH.

## 7. 离网时间鲁棒

校准集残差 `r = d_act - d_decl`, 取 alpha 分位数 `q_alpha`:

```
d_rob = d_decl + min(0, floor(q_alpha))
```

在可交换性假设下, 单边覆盖率约为 `1-alpha`. 报告样本外覆盖率, 样本量与分层结果.

需求不确定性默认关闭; 打开时用声明需求加噪声, 评估实际需求偏差. 参与意愿为外生 Bernoulli, 不作为优化决策变量.

## 8. 连续时间最优控制口径

连续时间形式:

```
dot e_i(t) = u_i(t)
u_i(t) in [-P_dis, P_ch]
e_i(T_i) >= e_req
min integral [pi(t)*(u^+/eta_ch - eta_dis*u^-) + lambda*|u(t)|] dt
```

Hamiltonian 的切换函数决定最优控制取边界或零, 形成 bang-bang/阈值结构. 本项目实现的是**连续时间最优控制的直接离散化** + MILP, 不实现变分法或 Euler-Lagrange 数值解. 正文口径写"连续时间最优控制的离散化", 不写"基于变分法求解".

## 9. 求解器

- `SolverFactory('highs')`, `threads=1`, `time_limit`, `mip_rel_gap`, `load_solutions=True`.
- 接受 `optimal` 或 `convergenceCriteriaSatisfied`; 断言可行性与实际 gap; 失败回退并记录.
- 30 辆车 x 96 时段约 3-5 s; 60 辆车约 8-15 s. 在线应用限制 60 辆 / 8 个 Pareto 点.
