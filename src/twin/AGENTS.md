# Digital Twin 规范（`src/twin/`）

## 1. 职责

本模块维护本征/退化参数 posterior、9 维物理 belief、10 维 Actor belief state、RPT 粒子更新和代理—P2D 残差；不得把代理自身输出当成观测。

## 2. 后验结构

- BOL 本征参数：每颗电芯 11 维 posterior，population 层级汇总。
- 退化参数：25°C 全体共享一组 7 维 posterior。
- 每个物理循环重新从 posterior 采样，保留样本 lineage 与随机种子。
- 本征与退化参数必须分开序列化，防止 DVA 覆盖 `eps_s/theta`。

## 3. Belief 合同

- `p2d_state [9]`：`SOH,R,T,throughput,LLI,LAM_NE,LAM_PE,SOH_trend,R_trend`。
- `belief_state [10]`：九维 posterior mean 加 `uncertainty_score`。
- `belief_std [9]`：九维 posterior 标准差，单独保存。
- `uncertainty_score` 为每维 std 除以 VITO train split `q95-q05` 后的 RMS。尺度必须版本化并随 checkpoint 保存。

## 4. RPT 间传播与校正

- RPT 之间按每个物理循环使用代理非线性传播，`LLI/LAM` 增量必须非负。
- 代理预测不是观测，不得递归收窄 posterior。
- 到达真实 RPT checkpoint 时使用粒子似然/权重更新；退化量不得校正到上一次确认锚点以下。
- RPT 周期和时间单独记账，不计入控制 EOL 圈或奖励时间。
- 残差模型只能用真实 RPT 或真实 P2D 锚点更新；必须保存更新来源。

## 5. 路径

- 输入：`results/sbi_lg_mj1/`、`results/degradation_calibration/lg_mj1_25c/`。
- 输出：`results/twin/lg_mj1_25c/`，包含 posterior、belief scales、RPT updates、residual checkpoints。
- 禁止默认读取 `sbi_Pouches`、Oxford 或 Kokam 产物。

## 6. 验证

```bash
PYTHONPATH=src pytest tests/test_twin_posterior.py -v
```

测试必须覆盖每圈重采样、非负传播、RPT 单调锚点、无观测时不自校正、九维尺度归一化和可复现序列化。
