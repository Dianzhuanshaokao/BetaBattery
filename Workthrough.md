# 当前任务

## Issue #31 方案 1（P1 · `RPT100` 锚定）自治推进主控台（2026-12-01）

用户已正式裁决：**确认选项 1（P1：`RPT100` 锚定统一 7D 原生检查点链），完成项目清理，严格禁止 Codex 防御性编程——除「① 电芯切分、② Issue #31 核心合同、③ 三个里程碑（M1/M2/M3）」外不新增任何其他测试和门禁**；且已指示走第 1 条、恢复主控闭环工作流并吸纳 [CCCV Charge Protocol Simulation Check](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/2c4c6934-b076-44bb-a662-642462819dbb) 的协议与 Q–V 尾段证据。全程维持方案 2 关闭、不启 `test=[22,43,66]`、不改已注册 `configs/` 与 OCP、不 push、不合入 `master`、三标志全 `false`；合入前跨家族终审使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 21 轮 · 路径 I Stage 2 极简实施与 `coarse` 138 项实跑 · 2026-12-01）

1. **当前 SHA**：主树 `codex/mscc-engine` 待提交本轮文档记录（上一提交 `7fccb1f`、`configs/` 零改动）；上轮 P1 工作树 `feat/mj1-p1-rpt100-anchor@e1db152`（含 2 处 `p1_02` 修复待本轮新 worktree 单独提交）
2. **对照 Issue #31 方向**：仍是**方案 1**（第 20 轮 Lead A 裁决唯一主路为**路径 I**：冻结 `p1_02` M1 `6/6` 检查点与 11D，按第 0 轮 §5 在左端 `full_nominal_rpt` 尾态守恒切换盒内 7D，做 6 折按电芯 LOO 联合验收 M2+M3；路径 II 不排算力，路径 III 硬停未成立；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（`< 5.0 mAh`）：✅ **`p1_02` `6/6` 全通过**（`c60@200 +2.964`、`c77@200 -0.130`、`c33@300 -0.024`、`c47@300 +3.491`、`c8@400 +2.902`、`c21@400 +0.311 mAh`；检查点 `24/24`，Li `≤9.36e-14 mol`；[p1_02 汇总](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json)）
   - **M2 单调**（`≤ 1e-6 Ah`）：`未跑`（`0/6`，待 Stage 2 `holdout` 阶段同次百圈采 101 点分叉 `probe_capacity` 判定）
   - **M3 终点**（`< 5.0 mAh`）：基线未标定时 `0/6`（四芯 `+11.97~+15.98 mAh`、极差 `4.01 mAh`；本轮起启动 Stage 2 盒内 6 折 LOO 标定，输出落 `p1_02_stage2/`）
4. **本轮类型**：**执行**（承接第 20 轮 Lead A 路径 I 裁决，由新开 GPT-6-Luna-Max 在独立 worktree 完成极简 Stage 2 实现、定向测试与 `coarse` 23×6=138 项 `CPUcompute` 实跑）
5. **下一刀交给谁**：**新开 GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=worktree`）

### 第 20 轮 Lead A 路径 I 冻结规格（[裁决会话](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A1d8923f0-30c8-4443-bc46-31ca23b6e824%3Adelegate-task%3A53a2b0e6-77ce-487d-bd69-58897067c9ba)）

- **唯一主路与科学边界**：冻结 `p1_02` 上游链（M1 `6/6`、检查点 `24/24`）及注册 OCP（两向留尾段见 [Achieve 证据边界](Achieve.md#端点校准与消融证据边界)，M3 验收限于冻结 OCP 下 `2.5 V` CC–CV 放电容量）。在左端 `full_nominal_rpt`（38 批 / 144 步）尾态上经 `_rebind_engine_handoff_to_candidate` 守恒切换冻结 4D 闭盒内 7D（维持颗粒梯度、各锂池物质量、`L_SEI,ref`、外账、机械 LAM 与累计时间），重算本构 SEI 厚度/孔容/满液浓度。
- **极简代码边界（仅 4 文件，零防御编程）**：
  1. `src/mscc_simulation/cccv_engine.py`：构造入口接受经 `_m_cycle_start_provenance` 核实的 `full_nominal_rpt`；复用 `_rebind_engine_handoff_to_candidate`；`q[0]` 与首圈在各自状态分支应用同一 pending handoff（主链只推进一次）；沿用 `run_cycles`、`probe_capacity`、`run_terminal_rpt`（`batch_index=18` `q_pred_end_ah`）。
  2. `scripts/joule_mj1_cccv_uniform_native.py`：先单独提交 2 处 `p1_02` 兼容修复；新增 `stage2-plan`、`stage2-run-one`、`stage2-aggregate`（`p1_02_stage2/`）。
  3. `slurm/joule_mj1_cccv_uniform_native.sbatch`：新增 `TASK_MODE=stage2` 数组分支（1 CPU/任务、`%24` 并发）。
  4. `tests/test_joule_mj1_cccv_engine.py`：仅覆盖整芯切分与折内选参、Issue #31 尾态守恒续接、M1/M2/M3 口径及阈值边界。`configs/` 与 `ageing_forward.py` 零改动。
- **四阶段搜索合同（全上限 624 百圈，仅末 6 次 `holdout` 采 101 点 M2）**：
  - `coarse`（第 21 轮）：23 去重点（生成点 + 16 顶点 + 8 单轴边界去重）× 6 芯 = 138 百圈（不采 101 点探针；优先排 `p1_02` 与 `D_SEI`/`V_SEI` 单轴点在前，先验任务 0 复现 `c60/RPT300 +14.678 mAh` 后放行 `1-137%24`）；
  - `quarter` / `eighth` / `holdout` + `stage2-aggregate`（第 22 轮）：每折仅用其余 5 芯全部完成结果按 `(max |e100|, MAE, 归一化坐标字典序)` 排序，依次做归一化步长 `1/4`、`1/8` 单轴细化（跳过出盒、按 `(cell, 7D)` 复用），每折冻结所选点后对留出芯执行唯一一次联合前向同时取 101 点 M2（`≤ 1e-6 Ah`）与完整右端 RPT M3（`< 5.0 mAh`），汇总至 `results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/summary/stage2_summary.json`。

### 硬工程纪律与冻结红线（不可放宽）

- **严禁防御性编程**：除「① 电芯切分、② Issue #31 核心合同、③ M1/M2/M3 三里程碑」外，不得新增任何测试、兼容矩阵、字段冲突矩阵或多余门禁。
- **合入触发**：同一冻结方案 **M1/M2/M3 各 `6/6`** 才触发 `claudeAgent`（DeepSeek 通道）跨家族只读终审并本地合入 `codex/mscc-engine`。
- **冻结红线**：M1 `< 5.0 mAh`、M2 `≤ 1e-6 Ah`、M3 `< 5.0 mAh`；4D 闭盒 `D_SEI ∈ [-17.75,-17.00]`, `V_SEI ∈ [-4.522879,-4.282255]`, `β_n ∈ [-9.00,-8.00]`, `k_cr ∈ [-25.00,-22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）；`configs/` 零改动；`test=[22,43,66]` 零前向；原生 Slurm 禁 `rtk`；三标志全 `false`。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [p1_02](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/summary/m1_summary.json) · [p1_01](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_01/summary/m1_summary.json) · [attempt_06](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json) · [attempt_07](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_07/summary/m1_summary.json)
