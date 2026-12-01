# 当前任务

## Issue #31 方案 1（P1 · `RPT100` 锚定）自治推进主控台（2026-12-01）

用户已正式裁决：**确认选项 1（P1：`RPT100` 锚定统一 7D 原生检查点链），完成项目清理，并严格禁止 Codex 防御性编程——除「① 电芯切分、② Issue #31 核心合同、③ 三个里程碑（M1/M2/M3）」外不新增任何其他测试和门禁**；且已指示**走第 1 条（查 M3 欠衰根因）、恢复 Antigravity 主控闭环工作流并吸纳 [CCCV Charge Protocol Simulation Check](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/2c4c6934-b076-44bb-a662-642462819dbb) 的协议与 Q–V 尾段证据**。全程维持方案 2 关闭、不启 `test=[22,43,66]`、不改已注册 `configs/`、不换 OCP、不 push、不合入 `master`、三标志全 `false`；引擎合入 `codex/mscc-engine` 前跨家族终审使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 20 轮 · M3 欠衰根因 + 尾段边界 + 第 0 轮 Stage 2 裁决 · 2026-12-01）

1. **当前 SHA**：主树 `codex/mscc-engine` 待提交本轮文档记录（上一提交 `c2a6fe9`、`configs/` 零改动）；P1 工作树 `feat/mj1-p1-rpt100-anchor@e1db152` 保留（含 2 处 `p1_02` 兼容未提交修改）
2. **对照 Issue #31 方向**：仍是**方案 1**（P1 `p1_02` 已达成 **M1 `6/6`**；现对照第 0 轮冻结 Stage 2 规则、Run 56 M3 欠衰根因及 Q–V 尾段证据裁决 M2/M3 达标路径；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（`< 5.0 mAh`，`c60/77@200, c33/47@300, c8/21@400`）：✅ **`p1_02` `6/6` 全通过**（`c60 +2.964`、`c77 -0.130`、`c33 -0.024`、`c47 +3.491`、`c8 +2.902`、`c21 +0.311 mAh`；检查点 `24/24`、满充 `18/18`、RPT100 尾 `6/6`；守恒 Li `9.36e-14`/EC `3.47e-18` mol/Vol `2.15e-21 m³`；见 [p1_02 汇总](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json)）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（`0/6`，须沿原生尾态带 101 点分叉 `probe_capacity` 重放）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：未做 Stage 2 7D 标定时 **`0/6`**（沿用 `p1_02` 上游固定 7D：`c60 200→300 M +14.678`、`c77 200→300 H +11.968`、`c33 300→400 D +13.628`、`c47 300→400 M +15.975 mAh` 聚在 `4.01 mAh` 窄带内同向欠衰，`c8/c21 RPT500` 未测）
4. **本轮类型**：**决策**（综合 `p1_02` 18 窗退化剖面、第 0 轮冻结 Stage 2 6 折 LOO 规则、Run 56 M3 根因及 `CCCV Charge Protocol Simulation Check` 协议核验与两向留尾段证据，交 Lead A 一次性裁决 M2/M3 路径与第 21 轮执行规格）
5. **下一刀交给谁**：**Lead A**（`codex / gpt-6.2-sol / reasoningEffort=xhigh`，`role=design`，`isolation=shared`，绝对只读）

### 关键证据汇合（供第 20 轮 Lead A 裁决）

- **`p1_02` 18 窗衰减剖面**：`RPT100` 以 `4.867 nm` 薄膜起跑使 `100→200` 过快（`c8/c21 M` 过衰 `+17.3/+15.2 mAh` 后被 `200→400` 欠衰抵消），进入 `10–15 nm` 厚膜后 `p1_02` 上游固定 `D_SEI=-17.54`（`β_n=-8.40, k_cr=-25.00` 令 LAM 仅 `0.1–0.3 mAh`、裂纹面积变化 `<0.03%`）在全部 4 个已测 M3 窗均匀欠衰 `11.7–13.7 mAh`（端误差 `+11.97~+15.98 mAh`，极差仅 `4.01 mAh`）。
- **协议与 Q–V 尾段证据（[Achieve 证据边界](Achieve.md#端点校准与消融证据边界)）**：① `c60`/`c47` 600 圈 / 3,600 步 100% 命中名义六步 CCCV 截止，右端 `0.1C` 末压吻合 `2.500 V`，排除协议选错/漏步；② 末 `100 mAh` 曲率反转（实测 `2.6→8.1–8.2` vs 仿真 `6.3–6.7→3.5–4.1 V/Ah`）约 86% 来自 NMC811 正极 OCP `θ_p≈0.950` `tanh` 项（仿真扫至 `θ_p≈0.972, U_p≈2.82–2.83 V` 低于 `3.0 V` 半电池测量下限）；③ 两向留尾段证实：固定 OCP 调窗口截止仍提前 `16–111 mAh`（需 `U_n≈0.67 V` vs 现 `0.31 V`），固定窗口改单条正极 OCP 仍留 `±7.8 mAh` 跨芯误差与 `141 mV` 差——因此**不改 OCP / `configs/`**，且保持三标志全 `false`。
- **待裁核心**：对照第 0 轮冻结规格（`666b05d` §5：M1 `6/6` 后冻结原生检查点与 11D，在左端 RPT 尾段后守恒切换冻结 4D 闭盒内 7D 做 6 折 LOO 联合验收 M2+M3），裁定走 **Option I（在 `p1_02` M1 `6/6` 检查点上执行第 0 轮 Stage 2 盒内 6 折 LOO 7D 标定 + M2/M3 联合实跑）**、**Option II（单共享 7D 盒内上调 `k_cr`/`β_n` 重建）**，或仅在两者均不可达时触发 **Option III（硬停报用户）**。

### 硬工程纪律与冻结红线（不可放宽）

- **严禁防御性编程**：除「① 电芯切分、② Issue #31 核心合同、③ M1/M2/M3 三里程碑」外，不得新增任何测试、兼容矩阵、字段冲突矩阵或多余门禁。
- **合入触发（第 19 轮冻结）**：仅同一冻结方案 **M1/M2/M3 各 `6/6`** 才触发合入；届时在工作树核验后交 `claudeAgent`（DeepSeek 通道）跨家族只读终审，通过后本地合入 `codex/mscc-engine`。
- **冻结红线**：M1 `< 5.0 mAh`、M2 `≤ 1e-6 Ah`、M3 `< 5.0 mAh`；选项 A 11D 模板与 4D 闭盒（`D_SEI ∈ [-17.75,-17.00]`, `V_SEI ∈ [-4.522879,-4.282255]`, `β_n ∈ [-9.00,-8.00]`, `k_cr ∈ [-25.00,-22.00]`；固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）；`configs/` 零改动；`test=[22,43,66]` 零前向；原生 Slurm 禁 `rtk`；三标志全 `false`。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [p1_02](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json) · [p1_01](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_01/summary/m1_summary.json) · [attempt_06](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json) · [attempt_07](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_07/summary/m1_summary.json)
