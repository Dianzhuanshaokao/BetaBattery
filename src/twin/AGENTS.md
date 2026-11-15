# 数字孪生规范（`src/twin/`）

## 1. 职责

本模块维护本征/退化参数 posterior、9 维物理 belief、10 维 Actor belief state、RPT 粒子更新和代理—P2D 残差；不得把代理自身输出当成观测。

当前主线为Joule LG_MJ1；本文件是后续目标合同，尚无已验收的Joule posterior/belief链。新SBI输出为老化RPT有效11D状态，不冒充fresh BOL。VITO实现与结果仅显式后线；命名、状态与及时清理继承根AGENTS。

## 2. 后验结构

- 11D参数：每颗电芯/RPT有效参数posterior；fresh/BOL初始化需独立来源依据，层级汇总方案待确认。
- 退化参数：采用 `7D` 先验（[7D prior](../../configs/joule_mj1_7d_prior.json)）；M/D/H 恒流老化区间已有实验性 7D 条件后验（见 `model/7D/joule_mj1_7d_interval_model_corrected/`），但 **MSCC 协议专属 7D 区间后验与跨电芯分层结构尚未建立**。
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

- 当前输入：`data/LG_MJ1/observations/` 编码观测、`results/11D/` 与 `results/MSCC/` 前向/后验诊断，以及 `results/7D/interval_posterior/` 实验性 M/D/H 7D 区间后验；`TwinEstimator` 与 `ResidualModel` 已落地粒子似然加权、非负 LLI/LAM 传播、真实 RPT 门控与单调锚点钳位，并通过 [TrackAClosedLoopCoordinator](../calibration/joule_mj1_mscc_track_a.py) 接入仅收缩两维 SEI（冻结 5 维弱先验库）的 Track A 区间更新；集群 `47650_[0-31] + 47651` 已完成 `cell_8` RPT200→300 `real_p2d_anchor` 32 粒子 100 圈实景 P2D 锚点同化验证（[track_a_summary](../../results/MSCC/track_a_cell8_200_300_p2d_anchor/track_a_summary.json)）；真实 MJ1 硬件多圈实测数据与硬件噪声/实测 `q95-q05` 尺度标定尚待接入（`parameter_truth_available=false`、`noise_calibrated_from_hardware=false`）。
- 后续结果写入 `results/twin/joule_mj1/`，包含后验、信念尺度、RPT 更新和残差检查点；旧 `lg_mj1_25c` 结果仍属于 VITO 后线。
- 禁止默认读取 `sbi_Pouches`、Oxford 或 Kokam 产物。

## 6. 验证

`tests/test_twin_posterior.py` 与 `tests/test_joule_mj1_mscc_track_a.py` 覆盖合成/离线单元回归（`TwinEstimator` 正交零均值传播、非负递增、`surrogate`/`unspecified` 拒收、RPT 单调锚点、离群粒子再生、9 维 `q95-q05` 归一化和含 RNG 序列化，以及 `TrackAClosedLoopCoordinator` 与仅有界 2D SEI 收缩），`47650/47651` 另给出 `real_p2d_anchor` 实算 P2D 联调闭环证据（尚未接入真实 MJ1 硬件多圈实测同化与 `q95-q05` 实测标定）：

```bash
PYTHONPATH=src:. python -m pytest tests/test_twin_posterior.py tests/test_joule_mj1_mscc_track_a.py -q
```
