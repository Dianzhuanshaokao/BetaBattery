# 当前任务

## Issue #31 方案 1 自治推进主控台 — 硬停等待人工裁决（2026-11-30）

主控锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：按开发集 6 芯真实两段 CCCV 历史生成统一 7D 口径原生检查点（`RPT100/200/300/400`），验收 M1（`6/6 < 5 mAh`）后执行盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2（`≤1e-6 Ah`）/ M3（`< 5 mAh`）。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

### 最新门禁（第 8 轮 · 降级 Lead 判硬停 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine@482ebea`（本次提交文档后更新；代码基线 `a2f78f4`、`configs/` 零改动）；第 6 轮隔离 worktree `feat/mj1-segmented-rpt-handoff@f9c4c3b`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-04a57911-f5d397a5ea5222de`，相对 `052593e` `src/` 与 `configs/` 零差异，5 套件 `256 passed, 1 skipped` + `CPUcompute` 真实跨进程续接 `55933` `1 passed`）
2. **对照 Issue #31 方向**：仍是**方案 1**，但**触发硬停**（方案 2 关闭、`test=[22,43,66]` 零前向封存；第 7 轮降级 Lead 实证查明第 0 轮锁死的 RPT0 固定 11D 输运基线与 `interstitial-diffusion` 指数 SEI 动力学在 2C `H` 段存在结构性矛盾，盒内 7D 无解，改动固定 11D 或 SEI 方程超出降级 Lead 权限及第 0 轮边界）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：**`0/6` 未通过**（`attempt_05` `c21` 仅产 `2/24` 检查点 `RPT100 +70.59 mAh` / `RPT200 +89.19 mAh` 严重欠衰，并于 `M225 discharge_CV` 触发 `IDA_ERR_FAIL` 未达 `RPT400/M1`；`attempt_03` `c33/RPT300 = -47.423 mAh`）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**硬停报告**（同步汇报 Codex 撞周额度至 `2026-12-02 01:49 AM` 与降级 Lead 闭合证据链，不提交作业、不改引擎代码）
5. **下一刀交给谁**：**停机等待用户裁决**（`squeue` 已核实清空，保留 worktree `t3-04a57911@f9c4c3b` 待复工）

### 第 7 轮降级 Lead 闭合证据链（`claudeAgent / claude-opus-5-5` · 只读核查）

> 线程：[第 7 轮降级 Lead](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Aeda6e36c-b455-49f2-abb6-68924ea92681%3Adelegate-task%3A812bc497-737d-430c-bc52-e460847873e9)（接力撞限的 [第 7 轮 Lead A](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Aeda6e36c-b455-49f2-abb6-68924ea92681%3Adelegate-task%3A46286eb0-07d5-4c63-8db9-481be8f0ac47)）。

1. **核心机制（非代码 bug、非 OOM、非 Paris 裂纹扩展驱动）**：
   - `interstitial-diffusion limited` SEI 动力学含指数过电位项 `exp(-F·Δφ/RT)`（`F/RT ≈ 38.94 V⁻¹`，`Δφ` 负移 `59 mV` 即放大 `10×`），平面与裂纹 SEI 共用同一指数项。
   - **11D 输运坐标定量对照**（第 0 轮冻结 RPT0 固定 11D vs Route B `55809` 实际 `c21/c77` 后验均值）：
     - `log10 D_s_n`：**`-14.0`** vs **`-13.0385 / -13.029`**（偏慢 ~9×）
     - `log10 D_s_p`：**`-14.0`** vs **`-12.8022 / -12.8695`**（偏慢 ~15×）
     - `D_e`（线性缩放）：**`1.0`** vs **`2.8601 / 2.9683`**（偏慢 ~2.9×）
     - `σ_e`（线性缩放）：**`1.0`** vs **`1.5073 / 1.5592`**（偏低 ~1.5×）
     - `θ_n_init`：**`0.82`** vs **`0.6818 / 0.6835`**（偏高 ~0.14）
   - 偏慢的固/液相输运在 `2C H` 段（`2C → 4.0 V`）造成显著负极浓差过电位，经 `exp(-38.94·Δφ)` 放大为 ~`10×` SEI 失控（`attempt_05 c21 M201`: `26.48 / 51.11 μmol/圈` vs Route B `c21 M401`: `2.56 / 5.46 μmol/圈`）。
2. **空间场实锤（`attempt_05/cell_21/rpt_200/endpoint_full_charge/native_state.pkl`）**：
   - 负极 5 节点孔隙率（集流侧→隔膜侧）：`[0.26225, 0.26183, 0.26066, 0.25743, 0.24353]`（隔膜侧已先跌至 `0.2435`）；
   - 平面 SEI 浓度 `[75.7 → 233.0] mol/m³`（隔膜侧 ~3×），裂纹 SEI `[133.3 → 441.0] mol/m³`（~3.3×）；裂纹长度钉在初始 `~2.0e-8 m` 无显著扩展，解释了为何 `k_cr = -25.00` 下 `d_cSEI / d_pSEI` 仍恒为 `1.92×` 且同步加速，直至平均 `eps_n ≈ 0.2495` 隔膜侧堵塞致电解液方程刚度爆炸，在 `M225 discharge_CV` 抛 `IDA_ERR_FAIL`（`RSS = 1.27 GB`，`oom_kill` 增量 `0`）。注：`attempt_05` 使用冻结 `gr_siox_garrick2024_sturm2019` 而 Route B `55809` 使用默认 `Ai2020`，但 `native_state.pkl` 裂纹长度钉在 `~2.0e-8 m` 已排除 Paris 裂纹扩展主导 `10×` 失控。
3. **结构性矛盾（盒内 7D 无解）**：`attempt_05`（`D_SEI=-17.40, V_SEI=-4.40, k_cr=-25.00`）在 `D/M` 段已严重欠衰（`RPT100 +70.6 mAh`、`RPT200 +89.2 mAh`），却同时在 `H` 段发生 `10×` 失控并崩溃；继续压低 `D_SEI` 会加剧 `D/M` 欠衰且超出 4D 盒下界 `-17.75`。

### 待人类裁决选项

1. **选项 A（推荐，最贴合方案 1 且零 aged 泄漏）**：在已注册 11D 先验盒内重定一组**全芯统一**的 RPT0 11D 高倍率物理输运基线（仍只用各芯 Fresh 容量标量二分 `s_i`，不读任何 aged RPT 数据、不改 `configs/`、不改 M1/M2/M3 门槛），同时明确由 `claudeAgent`（或等 Codex 12 月 2 日恢复）执行后续迭代。
2. **选项 B**：改用逐芯 11D 后验均值起步（Route B 已证可跑通 100 圈 `H`，但会引入 aged Q–V 信息，需明确是否接受该规格变更）。
3. **选项 C**：更换 SEI 动力学方程（如 `ec reaction limited` / `solvent-diffusion limited`，属方程/架构级变更）。
4. **选项 D**：暂停至 `2026-12-02 01:49 AM` Codex 额度恢复后由 Lead A 复审裁决，或缩小方案 1 范围（将 `H` 段降为诊断）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_05 摘要](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_05/summary/m1_summary.json) · [c21 运行记录](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_05/cell_21/cell_run.json)
