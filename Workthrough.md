# 当前任务

## Issue #31 方案 1 自治推进主控台 — 硬停等待人工裁决（2026-11-29）

主控已锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：从 Fresh 容量约束的 RPT0 有效状态起步，沿开发集 6 芯真实两段 CCCV 历史以统一盒内 7D 与冻结 `Gr–SiOx` 力学生成 24 个原生检查点（`RPT100/200/300/400`），验收 M1（`6/6 < 5 mAh`）后在新检查点上执行 `S` 邻域盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2/M3。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

### 最新门禁（第 2 轮 · 硬停 · 2026-11-29）

1. **当前 SHA**：主树 `codex/mscc-engine@666b05d`（代码基线 `a2f78f4`、`configs/` 零改动）；第 1 轮隔离 worktree `t3/0c3ed5b3@30ee2e3`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-0c3ed5b3-64001330084aa9c7`，未合入主树，`212 passed, 1 skipped`）
2. **对照 Issue #31 方向**：仍是**方案 1**（方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：`未跑`（未通过；`attempt_01` `55883` 与重试 `attempt_02` `55902` 均在发布 RPT100 检查点前失败，已发布检查点 `0/24`，6 芯 Fresh 二分全部 `< 0.5 mAh` 且 `attempt_02` 全部跑通 `RPT0 20/74 → M1–M100 → RPT100 38/144`）
   - **M2 单调**（101 点分叉 `0.1C` 探测 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，第 0 轮已冻结不得放宽）：`未跑`（未通过）
   - **M3 终点**（同一前向终点完整 RPT `0.1C` 放电 `abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**硬停报告**（触发「同一作业失败重试一次后仍失败」硬停红线，不提交第 3 次运行；同步前置报告跨家族终审席 `DeepSeek` 不可用）
5. **下一刀交给谁**：**等待用户裁决**（`squeue` 已清空，保留 worktree `t3/0c3ed5b3@30ee2e3` 待复工）

### 硬停原因与已定位根因

1. **已触发硬停 — 同一作业失败重试一次后仍失败**：
   - `attempt_01`（数组 `55883`，`c6`，2:14–2:20，`6/6 FAILED 1:0`；汇总 `55889` 取消）：首圈后传递 dataclass 边界更新触发 `AttributeError: ... has no attribute 'get'`，已于 `30ee2e3` 修复。
   - 唯一重试 `attempt_02`（数组 `55902`，`c6`，19:24–20:16，`6/6 FAILED 1:0`；汇总 `55908` 取消）：6 芯均已通过 Fresh 二分（`s_i ∈ [0.59109375, 0.59421875]`，残差 `-0.187 ~ +0.458 mAh`）、`RPT0 20/74`、`M1–M100` 及完整 `RPT100 38/144`，但在发布检查点前 `scripts/joule_mj1_cccv_uniform_native.py:600,1097` 的 `_checkpoint_state_diagnostics` 将单时点 `last_state`（`staged[0]["solution"]`）传入要求递增时间序列的 `extract_wetted_domain_observables`，触发 `ValueError: dry-out extraction requires finite increasing solution time`（而 `rpt["batches"][17]["dryout_observables"]` 已包含该批完整时序观测值）。
   - 证据摘要：[attempt_01/m1_summary.json](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_01/summary/m1_summary.json) · [attempt_02/m1_summary.json](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_02/summary/m1_summary.json)。
2. **前置门禁提醒 — 跨家族终审席 `DeepSeek` 不可用**：
   - 本轮为支持 `RPT0 → 第 1 圈` 与冻结 `gr_siox_garrick2024_sturm2019` 导出/重载门禁，已在 `t3/0c3ed5b3@30ee2e3` 修改 4 个 `src/mscc_simulation/` 引擎文件；
   - `orchestrator_capabilities` 未列出 `deepseek` 席位（当前列出 `codex`、`codex_api`、`claudeAgent (claude-opus-5-5 / claude-fable-5-2)`、`cursor`、`grok`、`antigravity`）。合入 `codex/mscc-engine` 前需您同步裁定替代终审席（如 `claudeAgent / claude-opus-5-5`）或启用 DeepSeek。

### 第 0 轮 Lead A 已钉死规格（2026-11-29 · 方案 1 冻结口径，不可放宽）

> 来源：[第 0 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A196de3f2-66f4-4d5a-8755-3d49fed3d40f%3Adelegate-task%3A34ce07d9-035a-44f1-b9d5-e529d67446bd) · 第 1 轮实现线程：[第 1 轮 Luna-Max](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A196de3f2-66f4-4d5a-8755-3d49fed3d40f%3Adelegate-task%3A6e0b2143-6ddf-4e19-9590-24f0c2b6d9e5)。

- **M2 单调容差**：101 点分叉完整 `0.1C` CC–CV 探测（`k=0..100`，原始浮点），`max_{k=1..100}(q[k] - q[k-1]) <= 1e-6 Ah`（`= 0.001 mAh`）。
- **M1 热加载**：仅在目标区间左端（`c60/77: RPT200`, `c33/47: RPT300`, `c8/21: RPT400`）核验前 100 圈与完整两 mode RPT 凭据后，`load_endpoint_checkpoint` 落盘重读 `0.1C` 脉冲后满充状态并在隔离分支执行 `run_nominal_rpt(anchor_at_0p1c_discharge=True, mode_c_rates=(0.1,))`，`Q_sim = model_capacity_ah`、`Q_exp = observations/cell_<id>/rpt_<age>/report.json:endpoint_capacity_ah`，6 芯全部 `abs(1000*(Q_sim − Q_exp)) < 5.0 mAh`。
- **开发集 6 芯**：`60 (DHMDH, 200→300 M)`、`77 (DHHDD, 200→300 H)`、`33 (DDMDH, 300→400 D)`、`47 (DDHMD, 300→400 M)`、`8 (DMMHD, 400→500 D)`、`21 (DMHMH, 400→500 H)`；`test=[22,43,66]` 零前向封存。
- **统一原生检查点初始生成参数**：共享 7D `log10` = `[-17.25, -4.50, -7.0, -10.0, -17.525828, -8.546775, -24.276558]`、冻结 `gr_siox_garrick2024_sturm2019` + 原生 `stress-driven` LAM、25 °C、储液增量 `0 µL`；RPT0 11D 坐标 `[-14,-14,-5,-5,1,1,-3,s_i,s_i,0.82,0.19]` 按本芯 Fresh 标量在 `[0.48, 0.64]` 二分（`< 0.5 mAh`）后生成 20 批 / 74 步条件尾段接第 1 圈，连续生成 4 龄完整 `0.1C→0.5C` RPT（38 批 / 144 步）原生检查点。
- **M1 回炉与 M2/M3 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（其余三轴固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。M1 通过后执行 4D 顶点+边界+`1/4`/`1/8` 局部精搜与 6 折 LOO（留出芯同一次百圈前向同时判 M2 与终点完整 RPT `0.1C` M3）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_02 摘要](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_02/summary/m1_summary.json)
