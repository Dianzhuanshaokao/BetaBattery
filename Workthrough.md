# 当前任务

基础MSCC引擎V1已交付；终点SBI与跨cell校准独立推进，不阻塞现有引擎使用。[工程约束](AGENTS.md#1-范围与工程适度性)与[成果入口](Achieve.md)分别维护规则和交付事实。

## 跨cell终点SBI

目标：同RPT200满充相位，以完整原生条件训练共享11D后验。组别、seed及规模见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)；完整条件188D+QV200D，缩放仅6个训练cell等权fit，validation/test冻结。各cell使用自己的RPT100 11D起点与100→200 7D实际draw0，失败不补抽，不按真实残差选优。

当前状态：12个[source](results/MSCC/endpoint_shared_native/native_checkpoint_index.json)已具备；初始化已修为accepted handoff→颗粒投影→一次DAE一致化，数据持久化和共享训练接口已交付。原4个完整数据池均为pre-fix诊断，不训练；原批次实际记录见[审计](results/MSCC/endpoint_shared_prior_1000/README.md)。当前没有共享权重。

## 待解决

- [24次修复后诊断](results/MSCC/endpoint_handoff_diagnostic/README.md)：10接受、13完成CC/CV后边界拒绝、1一致态失败。旧失败记录缺精确边界量和H/P/t0账本，无法追溯；新记录补丁仅适用于后续运行。
- 已确认t0一致化采用3.5A，首步RPT为0.35A；未证明这是cell60失败根因，不据此改参数。
- 后续需取得边界拒绝证据，判断是否要局部修复，再确定修复后数据生成/训练范围；不能以旧池替代或将test用于选模。

## MSCC实测电芯7D识别（已确认路线，未执行）

目标：接入MSCC工况实测电芯过程数据+终点RPT观测进行7D识别。Schema、防泄露清单与门控见[MSCC实测区间7D合同草案](src/calibration/joule_mj1_7d_mscc_interval_contract.md)（`design_draft_not_implemented`）。

- 小批量阶段：沿用热加载/[相邻RPT回放](src/degradation/joule_mj1_adjacent_rpt_mscc.py)+粒子/belief似然更新，不重训大型`.pt`；现`TwinEstimator.update`仅为对角Kalman占位，尚无粒子似然实现。
- 摊销阶段：待Transition/RL大规模P2D MSCC轨迹生成获批时共生成独立权重`model/7D/joule_mj1_7d_mscc_interval_model/`，不覆盖既有M/D/H权重[joule_mj1_7d_interval_model_corrected](model/7D/joule_mj1_7d_interval_model_corrected/)；训练前先做30–50样本可辨识性预检。
- 边界：仅路线与接口草案，未执行新P2D仿真、预检或7D `.pt`训练，不消耗预算；该目录尚不存在。

## 当前进展与近期验证

- 基础 MSCC 引擎已合并 `CC+CV` 成对锂账、解除 `cell_id == 1` 限制并打通 `JouleMj1MSCCEngine.from_rpt_endpoint`（环境 `reset()` 经 `prepare_from_rpt_endpoint()` 接入）；通用相邻 RPT 入口（[joule_mj1_adjacent_rpt_mscc.py](src/degradation/joule_mj1_adjacent_rpt_mscc.py)）及终点 `0.1C` 诊断已完成，并由 Slurm 作业 [47423](results/MSCC/47423/continuation_summary.json)（`cell 8`, `200→300`, `[1.5, 1.0, 0.75, 0.5]×100`）在 `CPUcompute` 上完成 `100/100` 圈与终点 `0.1C` 实算验证。
- 用户当前未授权新增跨 cell 共享 11D SBI 数值预算（原 24 次诊断预算已用完），待下一步决策后再确定共享训练/边界诊断数据生成或 RL 阶段任务。代码/测试由GPT-6-Luna max执行，主会话协调决策。
