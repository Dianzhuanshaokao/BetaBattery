# 当前任务

## Issue #31 方案 1 自治推进主控台（2026-11-30）

主控锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：从 Fresh 容量约束的 RPT0 有效状态起步，沿开发集 6 芯真实两段 CCCV 历史以统一盒内 7D 与冻结 `Gr–SiOx` 力学生成 24 个原生检查点（`RPT100/200/300/400`），验收 M1（`6/6 < 5 mAh`）后执行 `S` 邻域盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2/M3。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`；引擎合入 `codex/mscc-engine` 前跨家族终审已获用户授权使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 6 轮 · 执行 `attempt_05` 与分段加固 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine`（本轮提交 `Workthrough.md` 后以当前 HEAD 为准；代码基线 `a2f78f4`、`configs/` 零改动）；第 3 轮隔离 worktree 代码基线 `issue-31-plan1-attempt03@052593e`（供新 worktree 经 `git cherry-pick c4fb287..052593e` 承接，且本轮禁改 `src/`）
2. **对照 Issue #31 方向**：仍是**方案 1**（方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：**`0/6` 未通过**（`attempt_03` 产出 `12/24` 合格检查点，`cell_33/RPT300` 实测 `e0 = -47.423 mAh`，其余 5 芯缺测）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**执行**（已落地第 5 轮 Lead A 裁决，转交新一轮 Luna-Max 完成分段加固、旧点 `c21` 220 圈诊断、`attempt_05` 单芯先行与全 6 芯 M1 验收）
5. **下一刀交给谁**：**新开 GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=worktree`，`mode=async`）

### 第 5 轮 Lead A 裁决（2026-11-30 · 方案 1 闭盒内 `attempt_05` 与工程加固）

> 来源：[第 5 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A0b7ab154-a931-43ba-b87e-5b8e94d9ba04%3Adelegate-task%3A8c0aaae1-5585-4413-bd4d-d5c6b7cb4175)（只读）。

1. **崩溃归因定位要求**：`55911/55921` 末圈（`c60/77=123 H`, `c47=209 H`, `c21=219 H`, `c8=316 H`, `c33=376 D`）后至作业退出间隔 `1h36m–3h06m`，且缺少 IDAKLU 内部步数、RSS 曲线与内核 OOM/原生栈证据；需在**下一次未确认操作**布点并用旧点 `c21` 对比「连续短进程 vs 独立新进程重载第 219 圈态」执行第 220 圈，以区分状态触发求解困难与进程资源累积。
2. **`attempt_05` 唯一确定共享 7D（`log10`）**：
   - `[D_SEI, V_SEI, γ0, k_plating, β_p, β_n, k_cr]` = **`[-17.40, -4.40, -7.0, -10.0, -17.525828, -8.40, -25.00]`**（严格位于第 0 轮冻结 4D 闭盒内：`D_SEI × 0.708`, `V_SEI × 1.259`, `D_SEI/V_SEI × 0.562`, `β_n × 1.40`, `k_cr × 0.189` 取闭盒下界）。
3. **最小工程加固（不改 `src/` 与 `configs/`）**：
   - `scripts/joule_mj1_cccv_uniform_native.py`：新增 `prepare --seven-d-log10`（严格校验 7 有限值、3 固定轴与 4D 闭盒并写入 manifest，全链路读 manifest）；`run-one --rpt-age {100,200,300,400}` 每独立子进程跑 100 圈 + 目标龄完整 RPT，首段自 Fresh/RPT0 起步，后续段重读**同尝试上一龄完整 RPT 尾态**（原生序列化保存尾态、pending handoff、边界外账、`L_SEI,ref`、机械 LAM、累计时间与账本统计；`batch 17` 仅用于隔离 M1），段验收后原子发布；复用既有进度回调落盘圈/批/步起止时间、RSS、`wet`/孔隙/分账、可读 cgroup OOM 计数与有界无进展超时监测。
   - `slurm/joule_mj1_cccv_uniform_native.sbatch`：顺序拉起独立段进程，直接调用运行入口（禁 `rtk`），单核、48h、`--no-requeue`、启用 `--mail-type=END,FAIL`；用 `--dependency=afterok` 衔接汇总（若某路失败保留诊断并照实上报）。
   - 扩展 `tests/test_joule_mj1_cccv_engine.py`（含真实 PyBaMM 跨进程重读回归，在 `CPUcompute` 跑 `BETABATTERY_REAL_MODEL_TESTS=1`）。
4. **两步集群放行序列**：
   - **步骤 A（旧点单芯诊断）**：在独立目录 `results/MSCC/joule_mj1_cccv_stage_a_uniform_native/diagnostic_c21_cyc220/` 用 `attempt_03` `c21/RPT200` 检查点 + 旧 7D 复演 RPT200 尾段与 `201→219`，对比短进程连续 vs 全新进程重载第 219 圈执行第 220 圈。
   - **步骤 B（新点 `attempt_05` 单芯先行 → 余 5 芯）**：先在 `CPUcompute` 跑 `c21`（index `5`）通过 `RPT100→200→300`（并续至 `RPT400` + M1），确认越过旧停滞段与跨龄交接无误后，再放行其余 5 芯（`0..4` 错峰，保留 `c21` 已完成段）并汇总 `attempt_05/summary/m1_summary.json`（固定分母 `24` 检查点与 `6` M1）。
5. **跨芯展宽与分叉判据**：`RPT100` 同 `D` 历史已有 `11.045 mAh` 跨芯展宽（`c8 +0.915` vs `c33 +11.960 mAh`），`c60/c77` 同 `DH→RPT200` 交集为 `(3.100967, 3.104442) Ah`。`attempt_05` 若 `24/24` 且 M1 `6/6` 则进入 M2/M3；若生成完整但 M1 未全过，携 6 芯带符号目标龄偏差回 Lead A 评估是否仍有盒内方向；若须改固定 11D、改写物理场或用 aged 容量反推初值即触硬停。

### 第 0 轮冻结红线（不可放宽）

- **M1**：开发集 6 芯左端（`60/77:200`, `33/47:300`, `8/21:400`）落盘重读隔离 `0.1C` 放电 `abs(1000*(Q_sim − Q_exp)) < 5.0 mAh`。
- **M2**：101 点分叉 `0.1C` 探测 `max_{k=1..100}(q[k] - q[k-1]) <= 1e-6 Ah`（`= 0.001 mAh`）。
- **M3**：同一前向终点完整 RPT `0.1C` 放电 `abs(1000*(Q_sim(100) − Q_exp(100))) < 5.0 mAh`。
- **4D 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_03 摘要](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_03/summary/m1_summary.json)
