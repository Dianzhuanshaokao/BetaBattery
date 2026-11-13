# 当前任务

基础MSCC引擎V1已交付；终点SBI与跨cell校准独立推进，不阻塞现有引擎使用。[工程约束](AGENTS.md#1-范围与工程适度性)与[成果入口](Achieve.md)分别维护规则和交付事实。

## 跨cell终点SBI

目标：同RPT200满充相位，以完整原生条件训练共享11D后验。组别、seed及规模见[共享配置](configs/joule_mj1_endpoint_sbi_shared.json)；完整条件188D+QV200D，缩放仅6个训练cell等权fit，validation/test冻结。各cell使用自己的RPT100 11D起点与100→200 7D实际draw0，失败不补抽，不按真实残差选优。

当前状态：12个[source](results/MSCC/endpoint_shared_native/native_checkpoint_index.json)已具备；初始化已修为accepted handoff→颗粒投影→一次DAE一致化，数据持久化和共享训练接口已交付。原4个完整数据池均为pre-fix诊断，不训练；原批次实际记录见[审计](results/MSCC/endpoint_shared_prior_1000/README.md)。当前没有共享权重。

## 待解决

- **跨cell终点SBI边界拒绝根因已定位**（[47180旧记录](results/MSCC/endpoint_handoff_diagnostic/README.md)、[47442结构化复跑](results/MSCC/endpoint_handoff_diagnostic_structured/README.md)）：同一 12×2 先验诊断在新目录中再现 `10 completed / 13 cycle_boundary_rejected / 1 cycle_solver_failed`。
  - 13 个 `cycle_boundary_rejected`（cells `12/21/38/60_k1/66/73/77`）均唯一因 `reaction_lithium_amount_balance_failed`（`1.471e-08`–`1.177e-07 mol > 2e-09 mol`）拒绝；根本原因已由 `cell 77 cand 0` 实算确认：原生 checkpoint 的 $\varepsilon_{s,n}(x)$ 空间非均匀（极差 `3.372e-06`–`1.983e-05`），而 PyBaMM 内置 `"Total lithium in negative electrode [mol]"` 按 $\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle$ 计算，放电前后漏计 $\Delta(V_n(\langle\varepsilon_{s,n}c_{s,n}\rangle - \langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle))$ 协方差漂移（`+5.015e-08 mol`，扣除后余量 `-1.479e-16 mol`）。
  - `cell 60 cand 0` 为极端先验样本（`theta_n_init=0.869366`、`D_s_p=3.319e-16 m2/s`）在首步 `cc_00` 的一致态初始化失败（`0.0668939 > 1e-06`）。
- **待用户决策**：当前未修改任何物理/边界守恒校验代码，也未提交全量 `12×1000` 或 `.pt` 训练。需确认是否在提取/守恒账本中使用精确空间积分 $\langle\varepsilon_{s,n}c_{s,n}\rangle$（而非放宽 `amount_tolerance_mol`）修复上述协方差偏差后，再重跑 24 点验证并推进 `12×1000` 数据集与共享训练。

## MSCC实测电芯7D识别（已确认路线，未执行）

目标：接入MSCC工况实测电芯过程数据+终点RPT观测进行7D识别。Schema、防泄露清单与门控见[MSCC实测区间7D合同草案](src/calibration/joule_mj1_7d_mscc_interval_contract.md)（`design_draft_not_implemented`）。

- 小批量阶段：沿用热加载/[相邻RPT回放](src/degradation/joule_mj1_adjacent_rpt_mscc.py)+粒子/belief似然更新，不重训大型`.pt`；现`TwinEstimator.update`仅为对角Kalman占位，尚无粒子似然实现。
- 摊销阶段：待Transition/RL大规模P2D MSCC轨迹生成获批时共生成独立权重`model/7D/joule_mj1_7d_mscc_interval_model/`，不覆盖既有M/D/H权重[joule_mj1_7d_interval_model_corrected](model/7D/joule_mj1_7d_interval_model_corrected/)；训练前先做30–50样本可辨识性预检。
- 边界：仅路线与接口草案，未执行新P2D仿真、预检或7D `.pt`训练，不消耗预算；该目录尚不存在。

## 当前进展与近期验证

- 基础 MSCC 引擎已合并 `CC+CV` 成对锂账、解除 `cell_id == 1` 限制并打通 `JouleMj1MSCCEngine.from_rpt_endpoint`（环境 `reset()` 经 `prepare_from_rpt_endpoint()` 接入）；通用相邻 RPT 入口（[joule_mj1_adjacent_rpt_mscc.py](src/degradation/joule_mj1_adjacent_rpt_mscc.py)）及终点 `0.1C` 诊断已完成，并由 Slurm 作业 [47423](results/MSCC/47423/continuation_summary.json)（`cell 8`, `200→300`, `[1.5, 1.0, 0.75, 0.5]×100`）在 `CPUcompute` 上完成 `100/100` 圈与终点 `0.1C` 实算验证。
- 工程回归与诊断最新验证：`tests/test_documentation_layout.py`、`tests/test_joule_mj1_*.py` 与 `tests/test_li2025_7d_parameters.py` 于 `CPUcompute` 全量通过（`1004 passed, 1 skipped`）；全仓同时存在 `tests/test_sbi_0p1c_closed_loop.py`（22）与 `tests/test_sbi_0p1c_real_identification.py`（18）共 40 项历史既有失败（未修改 `sbi_0p1c_*`）。已分 4 批本地提交全部改动（未 push，保留未提交 `.claude/`），下一步待确认固相积分口径修复方案后再决定全量 P2D 仿真与共享/MSCC 训练计划。代码/测试由GPT-6-Luna max执行，主会话协调决策。
