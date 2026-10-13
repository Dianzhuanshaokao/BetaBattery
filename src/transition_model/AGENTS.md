# Transition Model 规范（`src/transition_model/`）

## 1. 职责

以未来Joule-MJ1 P2D全寿命数据训练Deep Ensemble，提供逐物理循环的状态传播、风险预测和认知不确定度，用于belief、SafetyShield、RL与RUL rollout。此为目标合同，Joule工厂/权重尚未验收；VITO与旧体系保留后线，命名/功能状态/清理继承根AGENTS。

## 2. 输入合同

输入必须包含：

- 当前 `p2d_state[9]` 或对应 `belief_state[10]` 与 `belief_std[9]`；
- proposed/executed `LifecycleAction[4]`；
- 11维初始物理参数（fresh/BOL需明确依据，当前SBI是RPT有效状态）和7维退化参数；
- 环境温度与物理 discharge descriptors；
- 必要的历史/趋势上下文。

动作分段为 10–20、20–40、40–60、60–80% SOC，范围 `[0.5,0.5,0.5,0.5]` 到 `[2.0,2.0,1.5,1.0]`；CV 截止为 90% SOC 或 0.175 A 先到。

## 3. 21 维输出合同

$$y=[\Delta p2d\_state_9, diagnostics_3, risks_3, privileged_6]\in\mathbb R^{21}.$$

- diagnostics：10→90% 充电时间、峰值温度、峰值端电压。
- risks：单步寿命损失、负极电位/析锂风险、热风险。
- privileged 顺序为 `negative_electrode_potential_v, delta_l_sei, cs_surf_ne, cs_surf_pe, delta_phi_e, delta_temp_core_surf`。
- `LLI/LAM_NE/LAM_PE` 的预测增量必须非负。
- uncertainty 由 ensemble dispersion 与参数 posterior 传播得到，写入 `belief_std[9]` 并压缩成 10 维状态中的 score；不作为第 22 个监督目标。

## 4. 训练、切分与验证

- 训练/验证/测试按 parent trajectory 70/15/15 切分；反事实分叉跟随父主干。
- 归一化统计只能从当前Joule/P2D train split拟合，标准化输入裁剪到 `[-5,5]`；不能沿用VITO尺度。
- 代理验证必须同时报告 1、10、100、250 步 rollout 的误差、漂移、区间覆盖和物理违规率。
- 未加载权重、schema 不符或超出适用域时 fail closed；不得退回经验多项式。

## 5. 路径

- 未来输入：`results/transition_data/joule_mj1/`或经审计的共享存储manifest；现有lg_mj1_25c不重新标记为Joule。
- 未来输出：`results/transition_model/joule_mj1/`，包含成员权重、normalizer、schema hash、split manifest和评估。
- 禁止默认读取 `oxford_transitions*.npz`。

## 6. 验证

**⚠ 2026-10-13：下列测试已随前 Joule 实现退役，命令不可执行。** 本包的骨架代码同日回滚保留，但**无测试、无 Joule 证据**；重建须按根 `AGENTS.md` §5/§6.4 补回测试。原文保留以登记当时的验证方式。

```bash
PYTHONPATH=src pytest tests/test_transition_model.py \
  tests/test_surrogate_transition_model.py \
  tests/test_deep_ensemble_transition_model.py -v
```
