# 当前任务

基础MSCC引擎V1已交付；终点SBI与跨cell校准独立推进，不阻塞现有引擎使用。[工程约束](AGENTS.md#1-范围与工程适度性)与[成果入口](Achieve.md)分别维护规则和交付事实。

## 跨cell终点SBI

目标：同RPT200满充相位，以完整原生条件训练共享11D后验。组别、seed及规模见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)；完整条件188D+QV200D，缩放仅6个训练cell等权fit，validation/test冻结。各cell使用自己的RPT100 11D起点与100→200 7D实际draw0，失败不补抽，不按真实残差选优。

当前进展（空间积修复 12×1000 + `47593` 已完成）：
- 空间积与精确空间平均修复后，12颗电芯 × 1,000 固定尝试全部完成（`47541` + 3 例 SIGSEGV `--recover-crashed-progress` 恢复 `47565_9`/`47566_6`/`47570_1`，见[新池索引](results/MSCC/endpoint_shared_prior_1000_spatial_product/README.md)）：`11,630/12,000` 完成，`370` `forward_failed`，`0` `state_mapping_failed`/`configuration_error`。
- 共享 388D→11D 训练与评价已完成（`47593`，[训练报告](results/MSCC/endpoint_sbi_shared_cross_cell_12cell/training_report.json)、[评价报告](results/MSCC/endpoint_sbi_shared_cross_cell_12cell/evaluation_report.json)、[模型目录](model/11D/endpoint_sbi_shared_cross_cell_12cell/)）：训练 loss `8.6535 → 1.5413`，`train` pairwise NLL `1.4944`（shuffled `50.8452`），但 held-out pairwise NLL 仍显著高于先验基线（`validation 66.8873`、`test 49.7800` vs `prior_only 6.0572`），跨电芯泛化未达标，`scientific_acceptance=false`、`verdict_emitted=false`。

## 待决策与下一步

- **11D 终点 SBI vs 后续 MSCC 推进路径**：`47593` 在仅 6 颗训练电芯上严重过拟合（held-out NLL 远差于先验基线）。待用户确认下一阶段优先级：
  1. 继续诊断/改进跨电芯条件缩放与条件特征设计（为何高维原生条件在仅 6 颗电芯上无法跨 cell 泛化）；或
  2. 先保留当前基础 MSCC 引擎与已发布的 `47593` 跨 cell 基线证据，推进 P2D MSCC 轨迹生成与 7D/Transition/RL 模块。

## MSCC实测电芯7D识别（已确认路线，未执行）

目标：接入MSCC工况实测电芯过程数据+终点RPT观测进行7D识别。Schema、防泄露清单与门控见[MSCC实测区间7D合同草案](src/calibration/joule_mj1_7d_mscc_interval_contract.md)（`design_draft_not_implemented`）。

- 小批量阶段：沿用热加载/[相邻RPT回放](src/degradation/joule_mj1_adjacent_rpt_mscc.py)+粒子/belief似然更新，不重训大型`.pt`；现`TwinEstimator.update`仅为对角Kalman占位，尚无粒子似然实现。
- 摊销阶段：待Transition/RL大规模P2D MSCC轨迹生成获批时共生成独立权重`model/7D/joule_mj1_7d_mscc_interval_model/`，不覆盖既有M/D/H权重[joule_mj1_7d_interval_model_corrected](model/7D/joule_mj1_7d_interval_model_corrected/)；训练前先做30–50样本可辨识性预检。
- 边界：仅路线与接口草案，未执行新P2D仿真、预检或7D `.pt`训练，不消耗预算；该目录尚不存在。

## 验证状态

- 引擎、`12×1000` 先验池、`47593` 共享模型与本次共享管线修复（3 项回归 + 崩溃恢复）及最新 `CPUcompute` 定向验证已通过；代码/测试由GPT-6-Luna max执行，主会话协调决策。详情与证据边界见[Achieve](Achieve.md)与[MSCC索引](results/MSCC/README.md#空间积修复后-121000-先验池与共享-388d-训练4754147593)。
