# 当前任务

## Issue #31 方案 1 自治推进主控台（2026-11-29）

主控已锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：从 Fresh 容量约束的 RPT0 有效状态起步，沿各开发芯真实两段 CCCV 历史以统一盒内 7D 与冻结 `Gr–SiOx` 力学生成 `RPT100/200/300/400` 原生检查点（6 芯共 24 个），验收 M1（`6/6 < 5 mAh`）后在新检查点上做 `S` 邻域盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2/M3。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。旧 Stage A 实算（`55806–55811`）仅作对照，不作新起点或热启动后验。

### 最新门禁（第 1 轮 · 2026-11-29）

1. **当前 SHA**：写入本轮裁决并提交 `Workthrough.md` 后以当前 `codex/mscc-engine` HEAD 为准（代码实现基线 `a2f78f4`，文档基线 `2f6fdb8`，`configs/` 零改动）
2. **对照 Issue #31 方向**：仍是**方案 1**（方案 2 关闭，不启 `test=[22,43,66]`）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯目标左端 `abs(1000*(Q_sim − Q_exp)) < 5.0 mAh`）：`未跑`（未通过）
   - **M2 单调**（101 点分叉 `0.1C` 探测 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，已冻结不得放宽）：`未跑`（未通过）
   - **M3 终点**（同一前向终点完整 RPT `0.1C` 放电 `abs(1000*(Q_sim(100) − Q_exp(100))) < 5.0 mAh`）：`未跑`（未通过）
4. **本轮类型**：**执行**（第 0 轮 Lead A 已完成规格冻结，进入第 1 轮统一检查点生成与 M1 验收）
5. **下一刀交给谁**：**GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=worktree`，`mode=async`）

### 第 0 轮 Lead A 已钉死规格（2026-11-29 · 方案 1 冻结口径）

> 来源：[第 0 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A196de3f2-66f4-4d5a-8755-3d49fed3d40f%3Adelegate-task%3A34ce07d9-035a-44f1-b9d5-e529d67446bd)（只读，已落地冻结）。

1. **M2 单调容差（一次性冻结，永不放宽）**：
   - 以每折所选 7D 完成起点 RPT 尾段接续后测 `q[0]`，每圈 6 事件与边界交接接受后从主轨迹分叉测 `q[k]`（`k=1..100`），每探针均调用 `probe_capacity` 执行完整 `0.1C` CC–CV 满充及满放（放电 CC 起点至 CV 截止净 Ah，探针状态/时间/退化留在分支）。
   - 须恰有 101 个按圈索引 `0..100` 的有限、成功、隔离测量（原始浮点，不平滑/补点），满足 `max_{k=1..100}(q[k] - q[k-1]) <= 1e-6 Ah`（`= 0.001 mAh`）。
2. **M1 热加载年龄与容量定义**：
   - 每芯仅在开发集表目标区间左端计 M1。核验前 100 圈名义历史、完整两 mode RPT 成功凭据与检查点模型身份后，用 `load_endpoint_checkpoint` 重读落盘的 **0.1C 脉冲后满充**状态（保留原 11D、生成 7D、冻结复合力学、原生场与 `pending_handoff`），在隔离分支调用 `run_nominal_rpt(anchor_at_0p1c_discharge=True, mode_c_rates=(0.1,))`（仅 `0.35 A → 2.5 V` + `2.5 V CV → 0.175 A`）。
   - `Q_sim` 取该批两步经 `compute_0p1c_qv_summary` 的 `model_capacity_ah`；`Q_exp` 取 `data/LG_MJ1/observations/cell_<id>/rpt_<age>/report.json` 的 `endpoint_capacity_ah`（cleaned 表作交叉核查）。
   - 判据：`e0_mAh = 1000 × (Q_sim − Q_exp)`，须 6 芯全部 `abs(e0_mAh) < 5.0`；`probe_capacity(0)`、生成过程缓存容量与 B2 投影均不参与 M1。
3. **开发集 6 芯名单与实测容量（Ah，核对自 `data/LG_MJ1/cleaned` 与标准 `report.json`）**：

| 电芯 | 五段历史 | M1 年龄 | 前向目标与协议 | RPT100 | RPT200 | RPT300 | RPT400 | RPT500 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 60 | `DHMDH` | 200 | `200→300 M` | 3.187844 | 3.099442 | 3.054312 | 2.993114 | 2.947483 |
| 77 | `DHHDD` | 200 | `200→300 H` | 3.191178 | 3.105967 | 3.052685 | 3.015194 | 2.983632 |
| 33 | `DDMDH` | 300 | `300→400 D` | 3.184155 | 3.104998 | 3.071101 | 3.027078 | 2.985760 |
| 47 | `DDHMD` | 300 | `300→400 M` | 3.188967 | 3.114086 | 3.063297 | 3.024682 | 2.977385 |
| 8 | `DMMHD` | 400 | `400→500 D` | 3.191230 | 3.132914 | 3.092233 | 3.040510 | 3.005054 |
| 21 | `DMHMH` | 400 | `400→500 H` | 3.197514 | 3.136720 | 3.080987 | 3.049848 | 3.009369 |

4. **统一原生检查点生成方案（`attempt_01`）**：
   - **共享 7D（`log10`）**：`[D_SEI, V_SEI, γ0, k_plating, β_p, β_n, k_cr]` = `[-17.25, -4.50, -7.0, -10.0, -17.525828, -8.546775, -24.276558]`（严格在注册闭盒内）。全阶段启用冻结 `gr_siox_garrick2024_sturm2019` 膨胀与应力 hook、原生 `stress-driven` LAM、25 °C、储液额外增量 `0 µL`、金属孔隙系数 `1.0`。
   - **RPT0 有效初态**：注册 11D 坐标序 `[-14, -14, -5, -5, 1, 1, -3, s_i, s_i, 0.82, 0.19]` 经联合物理域校验；每芯仅用本芯 `Retention_RPT.csv` 的 Fresh 容量标量对原生 0.1C 放电容量在 `[0.48, 0.64]` 上二分求 `s_i`（先测两端，最多 16 个中点，首次绝对残差 `< 0.5 mAh` 锁定）；隐态与边界取现行合同显式转移假设，`L_SEI,ref` 保留初始内外膜厚之和；生成 RPT0 的 20 批 / 74 步条件尾段（`conditioned_prefix_not_simulated=true`）后接第 1 圈；报告明示 Fresh 仅有容量标量与脉冲参考电压，全部 aged 容量仅用于评分。
   - **连续生成与路径**：沿各芯五段真实历史运行名义 6 步两段 CCCV，于 `100/200/300/400` 各执行完整 `0.1C→0.5C` 两 mode RPT（38 批 / 144 步，CV 截止 `0.05C/0.2C`），暂存 `batch_index=17` 并在全场通过后落盘主树 `results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_01/cell_<id>/rpt_<age>/endpoint_full_charge/{endpoint_checkpoint.json,native_state.pkl}` 及 `rpt_<age>/m_cycle_<n>.json`，汇总写入 `attempt_01/summary/m1_summary.json`（禁止覆盖已有尝试目录，后续批准重建按 `attempt_02` 递增）。
5. **M1 回炉与 M2/M3 拟合共用闭盒（`log10`，其余三轴固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）**：
   - `D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`。
   - **M1 回炉规则**：未过时仅由 Lead A 在该盒内裁定下一组全芯共享生成值，从 RPT0 重建并重测 6 芯 M1（11D 固定坐标、力学、储液与协议无回炉旋钮；禁止用 aged 容量反推某芯初值）。
   - **M2/M3 标定与 6 折 LOO 规则**：M1 达 `6/6` 后冻结该套物理状态与 11D；候选先用生成参数完成同龄 RPT 尾段再切换 7D（守恒重算本构厚度与孔容，保留颗粒场、各锂池物质量、`L_SEI,ref` 与外账）；搜索覆盖生成点 + 4D 盒 16 顶点 + 8 单轴边界点，归一化至 `[0,1]^4` 后围绕当前最优点依次做步长 `1/4`、`1/8` 单轴正负局部精搜；每折仅用其余 5 芯按 `(max(|e100|), MAE(|e100|), 归一化坐标字典序)` 排序（5 芯须全部完成）；留出芯仅运行所选点一次，由同一次百圈前向同时取 101 点 M2 与终点完整 RPT `0.1C` 放电 M3（`abs(1000*(Q_sim(100)−Q_exp(100))) < 5.0`）。

### 席位与引擎合入门禁

- 第 1 轮需在隔离 worktree 中扩展 `src/mscc_simulation/{ageing_forward,rpt_protocol,wetted_domain_forward,cccv_engine}.py` 与 `scripts/slurm/tests` 以支持 RPT0 条件尾段→第 1 圈及冻结复合力学检查点导出/重载。
- `orchestrator_capabilities` 核验（2026-11-29）：`codex`（`gpt-6.2-sol/xhigh`、`gpt-6-luna/max`）可用；`deepseek` 未出现在当前 `orchestrator_capabilities` 列表中（仅见 `claudeAgent` 的 `claude-opus-5-5` / `claude-fable-5-2`）。第 1 轮先在隔离 worktree 完成实现、单测与集群 M1 实算；**任何引擎代码合入 `codex/mscc-engine` 之前必须先按规则核查 DeepSeek 跨家族终审席可用性，不可用则触发硬停报告**。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [LOO 报告](results/MSCC/joule_mj1_cccv_stage_a_7d_scan/summary/stage_a_7d_loo_report.json)
