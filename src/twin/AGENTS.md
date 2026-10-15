# 数字孪生规范（`src/twin/`）

## 1. 职责

本模块维护本征/退化参数 posterior、9 维物理 belief、10 维 Actor belief state、RPT 粒子更新和代理—P2D 残差；不得把代理自身输出当成观测。

当前主线为Joule LG_MJ1；本文件是后续目标合同，尚无已验收的Joule posterior/belief链。新SBI输出为老化RPT有效11D状态，不冒充fresh BOL。VITO实现与结果仅显式后线；命名、状态与及时清理继承根AGENTS。

## 2. 后验结构

- 11D参数：每颗电芯/RPT有效参数posterior；fresh/BOL初始化需独立来源依据，层级汇总方案待确认。
- 退化参数：固定 7D 信息先验；Joule 跨电芯共享/分层结构尚待确认，目前没有已识别的后验。
- 每个物理循环重新从 posterior 采样，保留样本 lineage 与随机种子。
- 本征与退化参数必须分开序列化，防止 DVA 覆盖 `eps_s/theta`。

## 3. Belief 合同

- `p2d_state [9]`：`SOH,R,T,throughput,LLI,LAM_NE,LAM_PE,SOH_trend,R_trend`。
- `belief_state [10]`：九维 posterior mean 加 `uncertainty_score`。
- `belief_std [9]`：九维 posterior 标准差，单独保存。
- `uncertainty_score` 为每维 std 除以当前Joule/P2D train split `q95-q05` 后的 RMS。尺度待合格数据确定，不能借用VITO；须版本化并随checkpoint保存。

## 4. RPT 间传播与校正

- RPT 之间按每个物理循环使用代理非线性传播，`LLI/LAM` 增量必须非负。
- 代理预测不是观测，不得递归收窄 posterior。
- 到达真实 RPT checkpoint 时使用粒子似然/权重更新；退化量不得校正到上一次确认锚点以下。
- 完整执行的P2D RPT周期/时间单独记账，不计入控制EOL圈或奖励时间；当前Joule未知的准备状态/日历时间/退化不假赋为已知或零。
- 残差模型只能用真实 RPT 或真实 P2D 锚点更新；必须保存更新来源。

## 5. 路径

- 当前输入：`data/LG_MJ1/observations/` 的编码观测与 `results/SBI_0.1C/` 的forward诊断（尚无posterior）；将来的Joule7D输入须单独登记。
- 后续结果写入 `results/twin/joule_mj1/`，包含后验、信念尺度、RPT 更新和残差检查点；旧 `lg_mj1_25c` 结果仍属于 VITO 后线。
- 禁止默认读取 `sbi_Pouches`、Oxford 或 Kokam 产物。

## 6. 验证

**⚠ 2026-10-13：下列测试已随前 Joule 实现退役，命令不可执行。** 本包的骨架代码同日回滚保留，但**无测试、无 Joule 证据**；重建须按根 `AGENTS.md` §5/§6.4 补回测试。原文保留以登记当时的验证方式。

```bash
PYTHONPATH=src pytest tests/test_twin_posterior.py -v
```

测试必须覆盖每圈重采样、非负传播、RPT 单调锚点、无观测时不自校正、九维尺度归一化和可复现序列化。
