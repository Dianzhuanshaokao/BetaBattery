# 当前任务

## Issue #31 方案 1（P1 · `RPT100` 锚定）自治推进主控台（2026-12-01）

用户已正式裁决：**确认选项 1（P1：`RPT100` 锚定统一 7D 原生检查点链），完成项目清理，严格禁止 Codex 防御性编程——除「① 电芯切分、② Issue #31 核心合同、③ 三个里程碑（M1/M2/M3）」外不新增任何其他测试和门禁**；且已指示走第 1 条、恢复主控闭环工作流并吸纳 [CCCV Charge Protocol Simulation Check](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/2c4c6934-b076-44bb-a662-642462819dbb) 的协议与 Q–V 尾段证据。全程维持方案 2 关闭、不启 `test=[22,43,66]`、不改已注册 `configs/` 与 OCP、不 push、不合入 `master`、三标志全 `false`；合入前跨家族终审使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 22 轮 · Stage 2 `quarter → eighth → holdout → aggregate` 联合验收 M2/M3 · 2026-12-01）

1. **当前 SHA**：主树 `codex/mscc-engine` 待提交本轮文档记录（上一提交 `ac4e9b2`、`configs/` 零改动）；最新 Stage 2 工作树 `feat/mj1-p1-stage2-loo@007dc50`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-839eeac8-d3fa85fe97a529ca`，含单独提交 `9daae2a` 两处 `p1_02` 修复 + `007dc50` 四文件 Stage 2 实现，`pytest tests/test_joule_mj1_cccv_engine.py` `44 passed, 1 skipped`）
2. **对照 Issue #31 方向**：仍是**方案 1**（路径 I · 第 0 轮 §5 Stage 2 盒内 6 折 LOO；`coarse` 23×6=138 项 `0` 求解失败全部完成，全 6 芯在盒内均已括零；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（`< 5.0 mAh`）：✅ **`p1_02` `6/6` 全通过**（`c60@200 +2.964`、`c77@200 -0.130`、`c33@300 -0.024`、`c47@300 +3.491`、`c8@400 +2.902`、`c21@400 +0.311 mAh`；检查点 `24/24`；[p1_02 汇总](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json)）
   - **M2 单调**（`≤ 1e-6 Ah`）：`未跑`（`0/6`，本轮 `holdout` 阶段同次百圈采 101 点分叉 `probe_capacity` 实测）
   - **M3 终点**（`< 5.0 mAh`）：`coarse` 已完成 `138/138`（`holdout` 尚未执行，当前 `0/6`；本轮依次执行 `quarter → eighth → holdout → stage2-aggregate` 产出正式 6 折 LOO M2+M3 成绩）
4. **本轮类型**：**执行**（零代码改动复用 `feat/mj1-p1-stage2-loo@007dc50`，由新开 GPT-6-Luna-Max 顺序完成 `quarter → eighth → holdout → stage2-aggregate`）
5. **下一刀交给谁**：**新开 GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=shared`，只跑作业与汇总不改代码）

### 第 21 轮 `coarse`（23×6=138）实测证据（2026-12-01，`56110_0` + `56112_[1-137]` 均 `COMPLETED 0:0`）

- **作业与恒等复现**：`56108` 首跑因残差汇总参数错落盘 `solver_failed`，修复提交 `007dc50` 后唯一一次重跑 `56110_0`（10:36）精确复现 `c60/RPT300 e100=+14.677621 mAh`（Li `6.22e-14`/EC `3.01e-18` mol/Vol `1.93e-21 m³`）；`56112_[1-137]` `137/137` 全过，`138/138 completed`、`0` 求解失败，`squeue` 为空。汇总：[stage2_summary.json](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json)
- **`p1_02` 生成点全 6 芯首测完整基线（mAh）**：`c60 +14.678`、`c77 +11.968`、`c33 +13.628`、`c47 +15.975`、`c8 +12.791`（Lead A 预估 `+12.7–12.8`）、`c21 +10.474`（预估 `+9.5–10.6`），全部 6 芯聚在 `[+10.47, +15.98]`（极差 `5.50 mAh`）。
- **盒内括零与 6 折排行**：全部 6 折一致选 `u4=[0.28, 0, 1, 0]`（`D_SEI=-17.54, V_SEI=-4.522879, β_n=-8.00, k_cr=-25.00`：`+14.55/+11.84/+13.50/+15.85/+12.67/+10.36 mAh`，`max 15.85`）；`D_SEI=-17.00, V_SEI=-4.522879` 达 `-30.7~-56.0 mAh`、`D_SEI=-17.00, V_SEI=-4.282255` 达 `+0.32~-24.06 mAh`，严格括住零点。共同 `quarter` 方向：`D_SEI ±1/4`、`V_SEI +1/4`、`β_n -1/4`、`k_cr +1/4`（5 点 × 6 芯 = 30 项）。

### 硬工程纪律与防偏航收口红线（不可放宽）

- **防偏航硬收口（吸纳 [检查项目是否偏离主线](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/f8ea20e4-25cb-4b74-847c-7080f6f9973d)）**：本轮冻结 Stage 2 六折 LOO（`quarter` `30/30` 已落 `u4=[0.53,0,1,0]`，6 芯训练 `MAE 2.57 mAh / max 5.04 mAh`：`c60 +1.05, c77 -5.04, c33 +0.31, c47 +4.59, c8 +1.10, c21 -3.33 mAh`；`eighth` `56284` 运行中）结束后，**立刻按既定门槛给 P1 定结论，绝不在 6 芯 `5 mAh` 门槛上反复加码**：若 M1/M2/M3 各 `6/6` 则走跨家族终审合入，否则诚实定论 P1 边界收口；随后即回归项目主线 **Stage A 固定 324 个真实历史区间与 `[SOH, R, LLI, LAM_NE, LAM_PE]` 五类观测整芯验证**。
- **严禁防御性编程**：除「① 电芯切分、② Issue #31 核心合同、③ M1/M2/M3 三里程碑」外，不得新增任何测试、兼容矩阵、字段冲突矩阵或多余门禁。
- **合入触发**：同一冻结方案 **M1/M2/M3 各 `6/6`** 才触发 `claudeAgent`（DeepSeek 通道）跨家族只读终审并本地合入 `codex/mscc-engine`。
- **冻结红线**：M1 `< 5.0 mAh`、M2 `≤ 1e-6 Ah`、M3 `< 5.0 mAh`；4D 闭盒与冻结 OCP/`configs/` 零改动；`test=[22,43,66]` 零前向；原生 Slurm 禁 `rtk`；三标志全 `false`。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [Stage 2 汇总](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json) · [p1_02](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json)
