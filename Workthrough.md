# 当前任务

## Issue #31 方案 1（P1 · `RPT100` 锚定）自治推进主控台（2026-11-30）

用户已正式裁决：**确认选项 1（P1：`RPT100` 锚定统一 7D 原生检查点链），完成项目清理，并严格禁止 Codex 防御性编程——除「① 电芯切分、② Issue #31 核心合同、③ 三个里程碑（M1/M2/M3）」外不新增任何其他测试和门禁**。全程维持方案 2 关闭、不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、三标志全 `false`；引擎合入 `codex/mscc-engine` 前跨家族终审使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 17 轮 · `p1_01` 双芯同号复盘与 `p1_02` 盒内 7D 裁决 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine` 待提交本轮文档记录（上一提交 `dca82fb`、`configs/` 零改动）；最新 P1 代码工作树 `feat/mj1-p1-rpt100-anchor@e1db152`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-0ca8642a-6a5e7987028e79f9`，相对 `15d8193` `src/`/`configs/` 零改动，删 1,829 行死代码，3 组目标用例全过）
2. **对照 Issue #31 方向**：仍是**方案 1**（P1 `RPT100` 锚定首试 `p1_01` 消除双芯异号矛盾，双芯同号小幅欠衰；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（`< 5.0 mAh`，`c60/77@200, c33/47@300, c8/21@400`）：`p1_01` **`0/6`** 未通过（仅跑双芯先行未放行余 4 芯：`c60/RPT200 = +9.2621 mAh`，`c21/RPT400 = +11.0676 mAh`，同号且幅值接近，Li 残差 `≤ 9.80e-14 mol`；见 [p1_01 汇总](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_01/summary/m1_summary.json)）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**决策**（基于 `p1_01` 双芯实测与 `c21` 三龄段残差，交 Lead A 在冻结 4D 闭盒内定量选定 `p1_02` 唯一共享 7D，直指全 6 芯 M1 `< 5.0 mAh`）
5. **下一刀交给谁**：**Lead A**（`codex / gpt-6.2-sol / reasoningEffort=xhigh`，`role=design`，`isolation=shared`，绝对只读）

### `p1_01` 双芯先行实测证据（2026-11-30，`55964_0` / `55965_5` 均 `COMPLETED 0:0`）

- **参数与工作树**：`feat/mj1-p1-rpt100-anchor@e1db152`，`p1_01` 7D `[-17.60, -4.522879, -7.0, -10.0, -17.525828, -8.40, -25.00]`；首跑 `55960/55961` 因漏 `import csv` 失败，补修提交 `e1db152` 后各重试 1 次即全成（`18m03s` / `18m05s`，队列清空）；`6/24` 检查点（`2/6` RPT100 尾态 + `4/18` 满充），M1 `0/6`，三标志全 `false`。
- **`c60 (DHMDH)`**：`s_i=0.54671875`（RPT100 `+0.1140 mAh`），**`RPT200 (H, M1) = +9.2621 mAh`**（模拟降 `79.25 mAh` vs 实测 `88.40 mAh`）；尾态 SEI 平面/裂纹 `5.208/1.853 nm` → RPT200 检查点 `9.558/8.131 nm`。
- **`c21 (DMHMH)`**：`s_i=0.54843750`（RPT100 `+0.4714 mAh`），`RPT200 (M) = -9.2825 mAh`（降 `70.55` vs `60.79`）、`RPT300 (H) = +4.6058 mAh`（降 `41.84` vs `55.73`）、**`RPT400 (M, M1) = +11.0676 mAh`**（降 `24.68` vs `31.14`；`100→400` 总降 `137.07` vs 实测 `147.67 mAh`）；RPT400 检查点 SEI `13.989/13.080 nm`。
- **核心发现**：相对旧 `RPT0`（`attempt_07` `+32.9 / -14.6 mAh` 盒顶异号分裂），P1 `p1_01` 已彻底消除双芯异号矛盾，且 `D_SEI=-17.60` 距盒顶 `-17.00` 余量充足，温和上调即可同步覆盖 `c60 (+9.3)` 与 `c21 (+11.1)`。

### 硬工程纪律与冻结红线（不可放宽）

- **严禁防御性编程**：除「① 电芯切分、② Issue #31 核心合同、③ M1/M2/M3 三里程碑」外，不得新增任何测试、兼容矩阵、字段冲突矩阵或多余门禁；`p1_02` 优先复用 `e1db152` 零代码改动。
- **三里程碑**：M1 `< 5.0 mAh`（落盘重读 `batch 17` 隔离两步 `0.1C` 放电）、M2 `≤ 1e-6 Ah`（101 点分叉探测）、M3 `< 5.0 mAh`（终点完整 RPT `0.1C`）。
- **选项 A 11D 模板**：`[-13.301029995664, -12.301029995664, -5.0, -5.0, 2.073654564009, 1.276200888319, -3.0, s_i, s_i, 0.852, 0.200957520912]`，`s_i ∈ [0.48, 0.64]`。
- **4D 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [p1_01](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_01/summary/m1_summary.json) · [attempt_06](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json) · [attempt_07](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_07/summary/m1_summary.json)
