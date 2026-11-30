# 当前任务

## Issue #31 方案 1 自治推进主控台 — 硬停等待人工裁决（2026-11-30）

主控锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：按开发集 6 芯真实两段 CCCV 历史生成统一 7D 口径原生检查点，验收 M1（`6/6 < 5 mAh`）后执行盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2（`≤1e-6 Ah`）/ M3（`< 5 mAh`）。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`；引擎合入 `codex/mscc-engine` 前跨家族终审已获授权使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 14 轮 · Lead A 判硬停 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine@0cdf2c0`（本次提交文档后更新；代码基线 `a2f78f4`、`configs/` 零改动）；第 12 轮隔离 worktree `feat/mj1-attempt07-11d-profile-rpt-range@15d8193`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-be958258-53a4c3d14a60ed32`，相对 `fedde07` 零 `src/`/`configs/` 差异，5 套件 `203 passed, 1 skipped` + `CPUcompute` 真实跨进程 `55939` `1 passed`）
2. **对照 Issue #31 方向**：仍是**方案 1**，但**触发硬停**（第 13 轮 Lead A 裁定：`attempt_07` 盒内增衰角点双芯 `0/2` 未过 M1 且呈 `47.5 mAh` 异号劈裂，而改以 `RPT100` 锚定起步超出第 0 轮 Fresh-only 冻结契约，须由用户裁决是否变更初始化契约；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：**`0/6` 未通过**（`attempt_07` 盒内增衰上沿双芯 `55941_0`/`55940_5`/`55942` 均 `COMPLETED 0:0`，`6/24` 检查点合格、Li `≤1.521e-13 mol`、`H` 段均 `100/100` 零崩溃、选项 C 未触发，但 **`c60/RPT200 e0 = +32.895 mAh`**、**`c21/RPT400 e0 = -14.610 mAh`**，余 4 芯未跑）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**硬停报告**（已确认 `squeue` 清空，保留 worktree `t3-be958258@15d8193` 与 `attempt_06/07` 产物，不提交新作业、不改引擎）
5. **下一刀交给谁**：**停机等待用户三选一裁决**

### 第 13 轮 Lead A 终判摘要（2026-11-30 · 触发硬停）

> 来源：[第 13 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A44d819a1-5ac2-4916-91b2-01c89aebc63b%3Adelegate-task%3A40951005-4e5e-41f7-b3dc-50234796d50e)（只读，`src/`/`configs/` 零改动） · 实算依据：[attempt_06](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json) · [attempt_07](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_07/summary/m1_summary.json)。

1. **已严格排除 vs 尚未全域排除**：
   - 复算落盘 `0.1C` 两步净放电误差（mAh）：`attempt_06 c21`：`+98.811 / +101.042 / +95.935 / +91.192`（后三段总漂仅 `-7.619 mAh`）；`attempt_07 c60`：`+46.518 / +32.895`（`0→100` 欠衰 `46.411`、`H` 段过衰 `13.623`）；`attempt_07 c21`：`+48.876 / +32.225 / +0.134 / -14.610`（`0→100` 欠衰 `48.666`、后三段过衰 `63.486`）。两轮实测 `L_SEI,ref = 4.867061 nm`（非严格 `5.000 nm`）。
   - **严格排除**：`attempt_07` 角点及任何令 `c60/RPT200` 与 `c21/RPT400` 同向移动的微调（要同时过门，须 `c60` 降 `>27.895 mAh` 同时 `c21` 升 `>9.610 mAh`）。
   - **严谨保留**：因 `06/07` 均固定 `log10 V_SEI = -4.522879` 且 `06` 未跑 `c60`，尚未对整个连续 4D 闭盒（特别 `V_SEI` 方向耦合效应）给出全域不可达证明。
2. **三条候选路径边界评定**：
   - **P1（`RPT100` 锚定统一 7D 原生检查点链）— 须用户批准**：6 芯 M1 左端均严格晚于 `RPT100`（不触碰 M1/M3 目标），且 `06` 后三段斜率支持试验价值（即使零初偏下 `c21 RPT400` 仍约 `-7.6 mAh` 需盒内微调）；但将 `CYC=2 RPT100` 由评分数据改为初态输入超出第 0 轮 Fresh-only 冻结契约，且须先冻结有来源、相位一致、守恒的隐态构造规格。
   - **P2（改 `RPT0` 初始 SEI/裂纹/输运或扩盒界）— 须用户批准**：改变已冻结物理输入或越过第 0 轮闭盒 / 注册先验上限。
   - **P3（条件 11D 投影后再测 M1）— 否决（改 M1 定义）**：投影改写活性体积分数与颗粒场并重做 DAE，不计入冻结 M1。

### 待用户拍板的三项互斥选项

1. **选项 1 — 批准 P1（`RPT100` 锚定统一 7D 原生检查点链）**：仅允许各开发芯用本芯 `RPT100` 观测建立有效起点（不碰 `RPT200/300/400/500` M1/M3 目标），先由 Lead A 冻结隐态/守恒构造规格，再以 `c60/RPT200` 与 `c21/RPT400` 双芯先行，双过 M1 后扩至全 6 芯并进入 M2/M3。
2. **选项 2 — 保留 `RPT0` Fresh-only 契约，批准有预算上限的 4D 闭盒可达性核查**：探索冻结 4D 闭盒内其余方向（含 `V_SEI`）以求双芯同过点或建立严格全域排除界；预算耗尽仍未取得则以可达性未决收口。
3. **选项 3 — 维持冻结并收口**：保留 `attempt_06/07` 工程与诊断证据（可按既定 `claudeAgent+DS` 终审流程决定是否合入分段/选项 A 工具链），方案 1 记为 M1 未通过、闭盒可达性未决。

### 第 0 / 9 轮冻结红线（未变更）

- M1 `< 5.0 mAh`、M2 `≤ 1e-6 Ah`、M3 `< 5.0 mAh`、`test=[22,43,66]` 零前向封存、`configs/` 零改动、方案 2 关闭、三标志全 `false`。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_06](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json) · [attempt_07](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_07/summary/m1_summary.json)
