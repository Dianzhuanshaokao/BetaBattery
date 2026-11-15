# 强化学习规范（`src/rl/`）

## 1. 环境合同

`LifecycleBatteryChargingEnv` 的目标是Joule-MJ1 25°C从有依据的初始状态到80%SOH的CMDP；当前Joule工厂/策略未验收，现有旧体系或VITO结果仅后线。根AGENTS规定当前优先级、命名、功能状态与清理。

- Actor observation：`LifecycleState[10]`；
- Critic 的特权观测为 6 维，以 `negative_electrode_potential_v` 开头；
- action：四维 MSCC，SOC 分段 10–20、20–40、40–60、60–80%；
- proposed action 和 SafetyShield 执行后的动作都必须写入回放缓冲区；
- 每个物理循环暂定为一个RL decision step；Joule工厂动作激励/切换安排尚待确认，不能直接套VITO六层预算。

Joule源RPT为名义每100圈，不把旧约250圈写作已证实源间隔。RPT间只做代理传播，不把预测当观测；未来完整执行的P2D RPT不计控制EOL圈/奖励时间，当前未知准备状态和RPT退化不假赋为零。

## 2. 非对称 SAC

- Actor 输入 10 维宏观信念，输出 4 维 proposed action。
- reward critic 输入 `10+6+4=20` 维。
- cost critics 分别建模时间、温度、电压、负极电位/析锂通道；SafetyShield 保持独立硬约束。
- 每个 batch 固定包含 50% P2D 离线样本和 50% 代理模型在线样本，并明确标记样本来源。
- 投影后的动作用于环境转移；Actor 另使用归一化投影距离作为辅助损失。

## 3. 三套预注册奖励（Stage E–F 后续合同；当前 `JouleMj1MSCCEnv` `reward=0` 且禁用）

相对寿命损失和相对充电时间（对应单圈 MSCC 从 10% SOC 至 CV `0.175 A` 结束，无 `90% SOC` 截止）分别采用：

- balanced `(0.5,0.5)`；
- life-first `(0.7,0.3)`；
- time-first `(0.3,0.7)`。

`s_life/s_time` 只从当前Joule/P2D 1C train split估计并冻结，不能沿用VITO；安全代价不揉入这两个权重。三套策略独立训练/保存，默认由P2D Pareto膝点选择。

$$r_t=-\left(w_{life}\frac{\Delta life_t}{s_{life}}+w_{time}\frac{t_{charge,t}}{s_{time}}\right).$$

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

## 7. 最小 Joule-MJ1 MSCC 环境

当前最小环境入口为 `rl.joule_mj1_mscc_env.JouleMj1MSCCEnv`。生产调用必须显式注入真实 `JouleMj1MSCCEngine`，或传入无参 `engine_factory`；环境不加载默认代理、经验转移、旧工厂状态或猜测的退化隐态。配置和数据输入由调用方按当前候选合同组装。可注入已准备的 `prepared_engine` 与其原始 `preparation_result`，用于多个动作从同一 native 准备态分叉。

- `action` 是 `[C1,C2,C3,C4]`，范围分别为 `[0.5,2]`、`[0.5,2]`、`[0.5,1.5]`、`[0.5,1]`。一次 `step` 完成整个四段 MSCC 充电及 1C 放电回 10%；完成态原生 P2D 状态可续接到下一个 step。
- 观测固定为五个有单位的标量：`soc_fraction`（1）、`terminal_voltage_v`（V）、`current_a`（A，充电为正、放电为负）、`model_time_s`（s，从 RPT100 初态累计）及 `temperature_k`（K，等温 298.15）。任何字段缺失、无效或单位不符时不得补零：step 返回上一条有效观测并显式截断或结束，reset 准备失败时抛出包含失败上下文的异常。
- reward 恒为 `0`，info 中必须包含 `reward_enabled: false`。info 保留引擎原始结果、轨迹、充电时间、退化量、违规与 traceback；缺失退化/privileged 量不能填 0 冒充观测。环境不构造 10D belief、趋势或 6D privileged 向量。
- `protocol_infeasible` 只用于准备阶段在 10% SOC 前触及 4.2 V，或 1C 回 10% 时先触及 2.5 V。80% SOC 前触及 4.2 V 不是不可行，引擎应转入恒压。solver/物理状态/边界拒绝以 `truncated=True` 返回。显式 `max_episode_steps` 只表示人工截断；当前环境不声称 EOL 证据。结束后必须 reset 才能继续。
- 首次 `reset` 准备一次并缓存引擎；此后 `reset` 从该准备态 `fork`。Gymnasium seed 不更换物理隐态，环境也不另收隐态向量。五维观测是部分观测，不是完整退化状态；后续 Actor 不直接接收隐态包。
- 本环境是当前最小物理接口。上文 `LifecycleState[10]` belief、SafetyShield、SAC 与旧环境测试属于后续目标或历史接口，不得作为本环境的输入、缺失值填充值或已实现能力。

组件接口测试在 `tests/test_joule_mj1_mscc_env.py`；组件替身只核验 Gymnasium 接口，不证明真实 P2D 物理运行。真实运行与协议验真由独立验证入口负责。
