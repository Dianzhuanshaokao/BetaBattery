# RUL Prediction 规范（`src/rul_prediction/`）

## 1. 职责

预测在“后续持续重复候选动作”假设下到 80% SOH 的剩余物理循环数，并为人工截断提供尾部价值。RUL 不是即时奖励项。

## 2. 输入模式

- Actor mode 14D：`LifecycleState[10] + action[4]`，用于部署与正式 `V_tail`。
- Critic mode 20D：`LifecycleState[10] + privileged[6] + action[4]`，只作 teacher/辅助表征。
- privileged 第一维为 `negative_electrode_potential_v`；禁止新模型继续使用 `eta_plating` 名称。

## 3. 标签构建

- 对每个状态/候选动作，从 posterior 粒子出发，使用状态转移代理反复执行同一动作直至 80% SOH、无安全动作或固定视野。
- 标签为粒子 RUL 分布，不得用线性 `(SOH-80)/ΔSOH` 外推。
- 选定子集必须用真实 P2D repeated-action rollout 校验偏差、覆盖率和排序。
- RPT 圈不计入 RUL 的物理控制循环数。

## 4. 正式尾部价值

令 `N_ref` 为 VITO 25°C EOL 中位数，`H=N_ref`，`gamma=clip(1-1/N_ref,0.995,0.9995)`；令 `h=H-t`、`n=min(RUL,h)`：

$$V_{tail}=\mathbb{E}\left[\bar r_{alive}\frac{1-\gamma^n}{1-\gamma}+\mathbf 1_{n<h}\gamma^n r_{EOL}\frac{1-\gamma^{h-n}}{1-\gamma}\right].$$

`r_EOL` 是 VITO 可行单圈代价的负 q99。只有人工 `truncated=True` 使用该式；正常达到 H 时 `V_tail=0`，真实 EOL 不 bootstrap。

## 5. 训练与路径

- 训练数据来自 `results/transition_data/lg_mj1_25c/` 与版本匹配的 repeated-action labels。
- 输出 `results/rul_prediction/lg_mj1_25c/actor/` 和 `teacher/`，保存 normalizer、schema hash、N_ref、gamma、r_EOL 和数据版本。
- 寿命目标可采用 log10 变换，但反变换必须给出正值与不确定度。

## 6. 验证

```bash
PYTHONPATH=src pytest tests/test_rul.py \
  tests/test_action_conditioned_rul.py -v
```

测试必须覆盖 repeated-action 标签、P2D 抽检、Actor/teacher 隔离、吸收 EOL 项、人工截断和正常 H 的零尾值。
