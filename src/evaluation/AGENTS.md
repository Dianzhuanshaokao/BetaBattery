# Evaluation 规范（`src/evaluation/`）

## 1. 职责

Stage F 使用与训练隔离的 VITO-MJ1 P2D 场景进行闭环裁判，比较寿命—时间 Pareto、安全性、孪生保真度与策略排序；不得把旧 Kokam 数字当作 MJ1 结果。

## 2. 六策略套件

1. 0.5C CC-CV；
2. 1C CC-CV；
3. unconstrained SAC；
4. balanced safe SAC；
5. life-first safe SAC；
6. time-first safe SAC。

所有策略使用相同的 10→90% 终止规则：80% 后电流不超过 C4，到 4.2 V 转 CV，90% SOC 或 0.175 A 先到即停。CC-CV 基线映射为四段相同倍率。

## 3. 裁判指标

- 到 80% SOH 的物理循环数、相对 0.5C/1C 寿命变化；
- 平均/分位 10→90% 充电时间与 Pareto 前沿/膝点；
- 温度、4.2 V、`negative_electrode_potential_v>=0` 的违背数和幅度；
- shield 干预率、`no_safe_fast_charge`、P2D false-safe；
- 1/10/100/250 步代理误差、累积 bias、区间覆盖；
- P2D 与代理的策略排序相关和 top-1 一致性。

默认策略从三套 safe SAC 的 VITO P2D Pareto 膝点自动选择，但报告必须保留全部三套结果。

## 4. Joule 81-cell 边界

- 仅在 VITO Stage 0–F 完整冻结后执行外部盲验证。
- Joule 不通过不会阻止开发或删除 VITO 结果。
- 不通过后若使用 Joule 数据诊断、重新标定或训练，所有后续结果必须标为 `Joule-adapted`；同一数据不能再次声称 blind。
- 盲验证必须预注册指标、阈值和版本哈希，禁止看结果后改门槛。

## 5. 路径

- VITO evaluation：`results/evaluation/lg_mj1_25c/`。
- Joule blind：`results/evaluation/joule_mj1_blind/<frozen_version>/`。
- 每个报告必须记录 cell posterior version、degradation posterior、surrogate、actor、shield、reward profile 与 random seeds。

## 6. 验证

```bash
PYTHONPATH=src pytest tests/test_evaluation_replay.py -v
```

测试必须断言六策略完整性、相同终止规则、Pareto 膝点可复现、安全通道单位和 blind/adapted 状态机。
