# 当前任务

## Issue #31 方案 1 自治推进主控台（2026-11-30）

主控锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：按开发集 6 芯真实两段 CCCV 历史生成统一 7D 口径原生检查点（`RPT100/200/300/400`），验收 M1（`6/6 < 5 mAh`）后执行盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2（`≤1e-6 Ah`）/ M3（`< 5 mAh`）。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`；引擎合入 `codex/mscc-engine` 前跨家族终审已获授权使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 12 轮 · 执行 `attempt_07` 盒内增衰上沿与双芯先行门禁 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine`（本轮提交 `Workthrough.md` / `Achieve.md` 后以当前 HEAD 为准；代码基线 `a2f78f4`、`configs/` 零改动）；第 10 轮隔离 worktree 基线 `feat/mj1-attempt06-bol-11d-template@fedde07`（供本轮新 worktree 经 `git cherry-pick 35e7fc4..fedde07` 承接，本轮 `src/` 与 `configs/` 零改动）
2. **对照 Issue #31 方向**：仍是**方案 1**（第 11 轮 Lead A 裁定继续方案 1 执行 `attempt_07` 并行双芯门禁，`attempt_06` 复算未触发选项 C；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：**`0/6` 未通过**（`attempt_06` `c21` `4/4` 合格检查点、Li `≤6.015e-14 mol`、`100→400` 仅漂 `-7.6 mAh`，但 `RPT400` `e0 = +91.192 mAh` 未过；本轮实算 `attempt_07`）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**执行**（已落地第 11 轮 Lead A 裁决，交由新一轮 GPT-6-Luna-Max 完成 `--eleven-d-profile option_a_bol` 与 `RPT_START_AGE/RPT_END_AGE` 最小扩展，并在 `CPUcompute` 执行 `attempt_07` `c60 (100..200)` + `c21 (100..400)` 并行双芯门禁与条件放行）
5. **下一刀交给谁**：**新开 GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=worktree`，`mode=async`）

### 第 11 轮 Lead A 裁决（2026-11-30 · `attempt_07` 盒内增衰上沿与并行双芯门禁）

> 来源：[第 11 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A8c018f29-df39-41d6-a3af-d77625e70221%3Adelegate-task%3A06f757f8-47b6-4aad-8220-81cc389e98dc)（只读，**`src/`、`configs/` 零改动**）。

1. **Fresh vs RPT100 口径与选项 C 复算**：
   - `Retention_RPT.csv` 的 `CYC=1`（`3.429035 Ah`）与 `CYC=2`（`3.197514 Ah`，与 `D/D_21.csv` 端点逐值一致）系作者 `core/Data.py:get_Retention` 同口径 RPT 基准，`231.521 mAh` 为有效源数据容量差（注：Fresh 缺完整 Q–V/电流/Step 记录）。
   - `attempt_06` 未触发选项 C：首 5 个 `H` 圈与前 20 个 `M` 圈 SEI 增量均值比为 **`1.343×`**（阈值 `≥10×`），末 5 与首 5 个 `H` 圈之比为 **`0.803×`**（阈值 `≥1.5×`，正常减速），`H201→H300` 平均 `eps_n` 降幅 **`0.002685`**（阈值 `≥0.007`），且 `H` 全程 `100/100` 完成。
2. **`attempt_07` 唯一共享 7D（`log10`，冻结 4D 闭盒增衰上沿，固定最小 `V_SEI`）**：
   - `[D_SEI, V_SEI, γ0, k_plating, β_p, β_n, k_cr]` = **`[-17.00, -4.522879, -7.0, -10.0, -17.525828, -8.00, -22.00]`**（配合第 9 轮冻结选项 A 统一 BOL 11D 模板，每芯自 Fresh 标量重新二分锁定 `s_i`）。
   - 预期诊断意义：同时测试 `D_SEI` 上限（直接 SEI 当量 `+23.8~+51.4 mAh`，同比情景 `+44.4~+96.2 mAh`）与 `β_n/k_cr` 上限，借 `c60 (RPT200)` 与 `c21 (RPT400)` 双锚点一次性检验增衰幅度、跨龄协调性及 `H` 段孔隙稳定性。
3. **第 12 轮最小代码边界（相对 `fedde07` 仅改 3 个文件，`src/`/`configs/` 零差异）**：
   - `scripts/joule_mj1_cccv_uniform_native.py`：`prepare` 新增 `--eleven-d-profile option_a_bol` 并写入 manifest；`run-one` / 跨龄 tail 校验 / `aggregate` 统一从 manifest 解析 profile；向后兼容 `attempt_01..05` 旧模板与缺 profile 的 `attempt_06`（保留其固定 7D 校验）；对 `attempt_07+` 缺失或冲突 profile 拒绝。
   - `slurm/joule_mj1_cccv_uniform_native.sbatch`：仅增 `RPT_START_AGE` / `RPT_END_AGE`（默认 `100`/`400`），保留 watchdog 与拒绝覆盖。
   - `tests/test_joule_mj1_cccv_engine.py`：扩展新/旧 manifest、缺失/冲突 profile、续接 11D 不一致、真实跨进程显式 profile 覆盖。
4. **并行双芯先行门禁 → 条件放行余芯（全部原生 `sbatch`/`scancel`，严禁 `rtk`）**：
   - `CPUcompute` 真实跨进程回归通过后，并行提交 `c60/index 0`（`100..200`）与 `c21/index 5`（`100..400`）。
   - 仅当**两芯均满足** Fresh 括区与 `<0.5 mAh`、RPT0 `20/74`、各龄 `38/144` 与合格检查点、`c60 H101–200` 及 `c21 H201–300` 各 `100/100` 六事件、且 **`c60/RPT200` 与 `c21/RPT400` 隔离 M1 均 `|e0| < 5.0 mAh`** 时，才续跑 `c60 (300..400)` + 余 4 芯（`1-4`）并接 `--dependency=afterok` 汇总 `attempt_07/summary/m1_summary.json`；否则不放行余 4 芯，保留双芯实测与诊断摘要回 Lead A。

### 第 0 / 9 轮冻结红线（不可放宽）

- **M1**：开发集 6 芯左端（`60/77:200`, `33/47:300`, `8/21:400`）落盘重读隔离 `0.1C` 放电 `abs(1000*(Q_sim − Q_exp)) < 5.0 mAh`。
- **M2**：101 点分叉 `0.1C` 探测 `max_{k=1..100}(q[k] - q[k-1]) <= 1e-6 Ah`（`= 0.001 mAh`）。
- **M3**：同一前向终点完整 RPT `0.1C` 放电 `abs(1000*(Q_sim(100) − Q_exp(100))) < 5.0 mAh`。
- **选项 A 统一 11D 模板（`option_a_bol`）**：`[-13.301029995664, -12.301029995664, -5.0, -5.0, 2.073654564009, 1.276200888319, -3.0, s_i, s_i, 0.852, 0.200957520912]`，`s_i ∈ [0.48, 0.64]`。
- **4D 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_06 摘要](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_06/summary/m1_summary.json)
