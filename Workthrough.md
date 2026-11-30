# 当前任务

## Issue #31 方案 1（P1 · `RPT100` 锚定）自治推进主控台（2026-11-30）

用户已正式裁决：**确认选项 1（P1：`RPT100` 锚定统一 7D 原生检查点链），完成项目清理，并严格禁止 Codex 防御性编程——除「① 电芯切分、② Issue #31 核心合同、③ 三个里程碑（M1/M2/M3）」外不新增任何其他测试和门禁**。全程维持方案 2 关闭、不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、三标志全 `false`；引擎合入 `codex/mscc-engine` 前跨家族终审使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 16 轮 · P1 极简实施与 `p1_01` 双芯先行执行 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine` 待提交本轮文档记录（上一提交 `7849cb5`、`configs/` 零改动）；代码基线 `feat/mj1-attempt07-11d-profile-rpt-range@15d8193`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-be958258-53a4c3d14a60ed32`）
2. **对照 Issue #31 方向**：仍是**方案 1**（Lead A 第 15 轮已冻结 P1 `RPT100` 锚定规格与 `p1_01` 共享 7D；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `c60/77:200, c33/47:300, c8/21:400` `< 5.0 mAh`）：`未跑`（本轮实跑 `p1_01` 双芯先行 `c60@200 + c21@400`，双过即放行余 4 芯并汇总 `6/6`；旧 `RPT0` `attempt_06/07` `0/6` 仅作历史对照）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**执行**（承接第 15 轮 Lead A 冻结规格，由新开 GPT-6-Luna-Max 在独立 worktree 零改动 `src/`/`configs/` 实施 P1 极简改动与死代码清理，并上 `CPUcompute` 实跑 `p1_01` 双芯先行→条件放行全 6 芯）
5. **下一刀交给谁**：**新开 GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=worktree`）

### 第 15 轮 Lead A 冻结 P1 规格（[裁决会话](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Afbef9774-e9a0-4d5b-aa00-68508a0564b1%3Adelegate-task%3Acb808879-ed78-4dc6-b9a0-9620dc7f132d)）

- **零侵入基线**：基于 `15d8193`，`src/` 与 `configs/` **零改动**；仅最小改动 `scripts/joule_mj1_cccv_uniform_native.py`、`slurm/joule_mj1_cccv_uniform_native.sbatch` 与受影响的既有用例，顺手删除已退役 `attempt_01..05` 默认值/兼容分支、`diagnose-c220` 与 `TASK_MODE=diagnostic`。
- **`RPT100` 有效起点**：每颗开发芯仅读本芯 `observations/cell_<id>/rpt_100/report.json`（`CYC=2`），在选项 A 11D 模板中令 `eps_s_n=eps_s_p=s_i ∈ [0.48, 0.64]`，先评两端再有符号二分（最多 16 中点），独立两步 `0.1C CC→2.5 V / CV→0.05C` 锁定首个 `abs(Q_sim−Q_exp) < 0.0005 Ah`，全年龄段复用；`RPT200/300/400/500` 仅在评分阶段读取。
- **隐态与守恒续接**：复用已注册转移假设（平面 SEI 内外层各 `2.4335303 nm`，`L_SEI,ref = 4.867061 nm`、注册裂纹/镀锂/死锂种子、可访问域全润湿 `c_e=1200 mol/m³`，`_initial_handoff` 读候选模型原生库存，历史容量差不折算为 SEI、不导入旧态）。调用 `run_nominal_rpt(rpt_cycle=100, starting_solution=None, handoff=None, anchor_at_0p1c_discharge=True, mode_c_rates=None)`（`rpt100_effective_full_charge_state`）完成 `20 批 / 74 步` 后落盘尾态，交 `run_coupled_m_cycle` 跑第 101 圈。全链共 **18 个 `RPT200/300/400` 满充检查点 + 6 个 `RPT100` 尾态锚点 = 24 项**，M1 分母固定 6。
- **`p1_01` 唯一共享 7D（`log10`）**：`[D_SEI, V_SEI, γ0, k_plating, β_p, β_n, k_cr]` = **`[-17.60, -4.522879, -7.0, -10.0, -17.525828, -8.40, -25.00]`**（严格在冻结 4D 闭盒内；较 `attempt_06` 仅降 `D_SEI` 至 `0.447×` 以抵消 `4.867 nm` 薄膜起跑的早期增厚速率，估算 `c21` 三段 `~71/51/28 = 150 mAh` vs 实测 `147.7 mAh`，`c60` H 段 `~86 mAh` vs 实测 `88.4 mAh`）。
- **双芯先行→余芯放行**：原生 `sbatch`（禁 `rtk`）并行提交 `c60 (--array=0, 100..200)` 与 `c21 (--array=5, 100..400)`；两者落盘 `.m1.strict_abs_lt_5_mAh == true` 方放行 `1-4 (100..400)` + `c60 (300..400)` + `aggregate`；任一未过则止于双芯并跑一次 `aggregate` 登记实测证据。

### 硬工程纪律与冻结红线（不可放宽）

- **严禁防御性编程**：除「① 电芯切分、② Issue #31 核心合同、③ M1/M2/M3 三里程碑」外，不得新增任何测试、profile/manifest 兼容矩阵、字段冲突矩阵或多余门禁。
- **三里程碑**：M1 `< 5.0 mAh`（落盘重读 `batch 17` 隔离两步 `0.1C` 放电）、M2 `≤ 1e-6 Ah`（101 点分叉探测）、M3 `< 5.0 mAh`（终点完整 RPT `0.1C`）。
- **选项 A 11D 模板**：`[-13.301029995664, -12.301029995664, -5.0, -5.0, 2.073654564009, 1.276200888319, -3.0, s_i, s_i, 0.852, 0.200957520912]`，`s_i ∈ [0.48, 0.64]`。
- **4D 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。
- **项目清理已完成（2026-11-30）**：已清 4 组过期 worktree/分支及 `attempt_01..05` / `diagnostic_c21_cyc220`（释放 ~1.36 GiB）；完整保留 `attempt_06/07` 与 Route A/B 证据。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_06](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json) · [attempt_07](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_07/summary/m1_summary.json)
