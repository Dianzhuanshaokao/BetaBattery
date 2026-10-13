# RUL Prediction 规范（`src/rul_prediction/`）

## 1. 职责

预测在“后续持续重复候选动作”假设下到 80% SOH 的剩余物理循环数，并为人工截断提供尾部价值。RUL 不是即时奖励项。

当前主线为Joule LG_MJ1；此为后续目标，尚无经Joule工厂/真实P2D验证的RUL标签与权重。VITO/旧体系作为后线，命名/状态/清理继承根AGENTS。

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

令N_ref为当前主线有合格EOL证据的物理循环中位数（尚未确定，Joule500圈终点不自动为EOL），H=N_ref，gamma=clip(1-1/N_ref,0.995,0.9995)；令h=H-t、n=min(RUL,h)：

$$V_{tail}=\mathbb{E}\left[\bar r_{alive}\frac{1-\gamma^n}{1-\gamma}+\mathbf 1_{n<h}\gamma^n r_{EOL}\frac{1-\gamma^{h-n}}{1-\gamma}\right].$$

r_EOL是当前主线可行P2D单圈代价的负q99，不能沿用VITO。只有人工 `truncated=True` 使用该式；正常达到H时V_tail=0，真实EOL不bootstrap。

## 5. 训练与路径

- 未来训练数据来自 `results/transition_data/joule_mj1/` 与版本匹配的repeated-action labels。
- 未来输出 `results/rul_prediction/joule_mj1/actor/` 和 `teacher/`，保存normalizer、schema hash、N_ref、gamma、r_EOL和数据版本；旧lg_mj1_25c不重标为Joule。
- 寿命目标可采用 log10 变换，但反变换必须给出正值与不确定度。

## 6. 验证

**⚠ 2026-10-13：下列测试已随前 Joule 实现退役，命令不可执行。** 本包的骨架代码同日回滚保留，但**无测试、无 Joule 证据**；重建须按根 `AGENTS.md` §5/§6.4 补回测试。原文保留以登记当时的验证方式。

```bash
PYTHONPATH=src pytest tests/test_rul.py \
  tests/test_action_conditioned_rul.py -v
```

测试必须覆盖 repeated-action 标签、P2D 抽检、Actor/teacher 隔离、吸收 EOL 项、人工截断和正常 H 的零尾值。
