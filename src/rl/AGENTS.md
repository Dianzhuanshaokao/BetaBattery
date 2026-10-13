# Reinforcement Learning 规范（`src/rl/`）

## 1. 环境合同

`LifecycleBatteryChargingEnv` 的目标是Joule-MJ1 25°C从有依据的初始状态到80%SOH的CMDP；当前Joule工厂/策略未验收，现有旧体系或VITO结果仅后线。根AGENTS规定当前优先级、命名、功能状态与清理。

- Actor observation：`LifecycleState[10]`；
- Critic privileged observation：6 维，以 `negative_electrode_potential_v` 开头；
- action：四维 MSCC，SOC 分段 10–20、20–40、40–60、60–80%；
- proposed 与 SafetyShield executed action 必须同时写入 replay；
- 每个物理循环暂定为一个RL decision step；Joule工厂动作激励/切换安排尚待确认，不能直接套VITO六层预算。

Joule源RPT为名义每100圈，不把旧约250圈写作已证实源间隔。RPT间只做代理传播，不把预测当观测；未来完整执行的P2D RPT不计控制EOL圈/奖励时间，当前未知准备状态和RPT退化不假赋为零。

## 2. Asymmetric SAC

- Actor 输入 `10` 维 macro belief，输出 `4` 维 proposed action。
- reward critic 输入 `10+6+4=20` 维。
- cost critics 分别建模时间、温度、电压、负极电位/析锂通道；SafetyShield 保持独立硬约束。
- batch 固定为 50% P2D offline + 50% surrogate online，并对 source 做显式标记。
- projected action 用于环境转移；Actor 另加归一化 projection-distance 辅助损失。

## 3. 三套预注册奖励

相对寿命损失和相对 10→90% 充电时间分别采用：

- balanced `(0.5,0.5)`；
- life-first `(0.7,0.3)`；
- time-first `(0.3,0.7)`。

`s_life/s_time` 只从当前Joule/P2D 1C train split估计并冻结，不能沿用VITO；安全代价不揉入这两个权重。三套策略独立训练/保存，默认由P2D Pareto膝点选择。

$$r_t=-\left(w_{life}\frac{\Delta life_t}{s_{life}}+w_{time}\frac{t_{10\rightarrow90,t}}{s_{time}}\right).$$

## 4. 视野与终止

- N_ref来自当前主线有合格EOL证据的物理循环分布，H=N_ref；Joule500圈终点不是默认EOL，当前值未确定。
- `gamma=clip(1-1/N_ref,0.995,0.9995)`，同一版本冻结。
- r_EOL为当前主线可行P2D单圈代价负q99，待数据确定。
- 80% SOH 和 `no_safe_fast_charge` 是 terminated；只有人工视野才 truncated。
- RUL 只在人工截断处提供正式 `V_tail`，不得污染即时奖励。

## 5. 路径

- 未来transitions：`results/transition_data/joule_mj1/`；
- 未来surrogate：`results/transition_model/joule_mj1/`；
- 未来outputs：`results/rl_training/joule_mj1/{balanced,life_first,time_first,unconstrained}/`；旧lg_mj1_25c结果不重标为Joule。
- 禁止把 `oxford_transitions*.npz` 作为默认输入。

## 6. 验证

**⚠ 2026-10-13：下列测试已随前 Joule 实现退役，命令不可执行。** 本包的骨架代码同日回滚保留，但**无测试、无 Joule 证据**；重建须按根 `AGENTS.md` §5/§6.4 补回测试。原文保留以登记当时的验证方式。

```bash
PYTHONPATH=src pytest tests/test_lifecycle_env.py \
  tests/test_asymmetric_sac.py \
  tests/test_rl_training_smoke.py tests/test_rl.py -v
```

测试必须覆盖 50/50 sampler、三套 reward、RPT 排除、proposal/execution 双动作、终止/截断和最小动作不安全路径。
