"""V2G 车队多目标优化调度系统.

核心模块:
- config: 参数注册表与配置校验
- tariff: 分时电价与放电结算价
- fleet: 车队实例与合成数据
- battery: 电池退化成本与雨流校核
- optimizer: Pyomo + HiGHS 的 MILP
- pareto: 多目标 Pareto 前沿
- simulation: 车机智能体与闭环仿真
"""

__version__ = "0.1.0"
