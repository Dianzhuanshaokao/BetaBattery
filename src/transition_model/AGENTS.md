# 转移模型规范（`src/transition_model/`）

## 1. 职责

以未来Joule-MJ1 P2D全寿命数据训练Deep Ensemble，提供逐物理循环的状态传播、风险预测和认知不确定度，用于belief、SafetyShield、RL与RUL rollout。此为目标合同，Joule工厂/权重尚未验收；VITO与旧体系保留后线，命名/功能状态/清理继承根AGENTS。

## 2. 输入合同

输入必须包含：

- 当前 `p2d_state[9]` 或对应 `belief_state[10]` 与 `belief_std[9]`；
- proposed/executed `LifecycleAction[4]`；
- 11维初始物理参数（fresh/BOL需明确依据，当前SBI是RPT有效状态）和7维退化参数；
- 环境温度与物理 discharge descriptors；
- 必要的历史/趋势上下文。

动作分段为 10–20、20–40、40–60、60–80% SOC，范围 `[0.5,0.5,0.5,0.5]` 到 `[2.0,2.0,1.5,1.0]`；到达 `80%` SOC 或提前触及 `4.2 V` 即转 `4.2 V` CV 至 `0.175 A`（无 `90% SOC` 截止，与根 `AGENTS.md §5.1` 对齐；本目录代理模块尚未按新 MSCC 协议实现）。

## 3. 21 维输出合同

$$y=[\Delta p2d\_state_9, diagnostics_3, risks_3, privileged_6]\in\mathbb R^{21}.$$

- diagnostics：单圈 MSCC 充电时间（10%→CV 至 `0.175 A` 结束，非 10→90%）、峰值温度、峰值端电压。
- risks：单步寿命损失、负极电位/析锂风险、热风险。
- privileged 顺序为 `negative_electrode_potential_v, delta_l_sei, cs_surf_ne, cs_surf_pe, delta_phi_e, delta_temp_core_surf`。
- `LLI/LAM_NE/LAM_PE` 的预测增量必须非负。
- 不确定度由 ensemble 离散度和参数后验传播得到，写入 `belief_std[9]`，再压缩为 10 维状态中的分数；不将其作为第 22 个监督目标。

## 4. 训练、切分与验证

- 训练/验证/测试按 parent trajectory 70/15/15 切分；反事实分叉跟随父主干。
- 归一化统计只能从当前Joule/P2D train split拟合，标准化输入裁剪到 `[-5,5]`；不能沿用VITO尺度。
- 代理验证必须同时报告 1、10、100、250 步 rollout 的误差、漂移、区间覆盖和物理违规率。
- 未加载权重、schema 不符或超出适用域时 fail closed；不得退回经验多项式。

## 5. 路径

- 未来输入：`results/transition_data/joule_mj1/`或经审计的共享存储manifest；现有lg_mj1_25c不重新标记为Joule。
- 未来结果写入 `results/transition_model/joule_mj1/`，包含成员权重、normalizer、schema 哈希、数据划分清单和评估结果。
- 禁止默认读取 `oxford_transitions*.npz`。

## 6. 验证

`21D` 规范布局、`LLI/LAM` 非负解包及显式 `load_legacy_22d_weights(..., schema_version="legacy_22d_v1")`（拒绝直接加载未迁移 22D 权重）已落地并通过 `tests/test_lifecycle_contracts.py` 回归测试；下列全量代理训练/多步 rollout 套件（`tests/test_transition_model.py` 等）及真实 Joule 全寿命数据权重仍待后续 P2D 数据产出后重建：

```bash
PYTHONPATH=src:. python -m pytest tests/test_lifecycle_contracts.py -q
```
