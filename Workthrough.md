# 当前任务

## Issue #31 方案 1 自治推进主控台（2026-11-30）

主控锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：按开发集 6 芯真实两段 CCCV 历史生成统一 7D 口径原生检查点（`RPT100/200/300/400`），验收 M1（`6/6 < 5 mAh`）后执行盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2（`≤1e-6 Ah`）/ M3（`< 5 mAh`）。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`；引擎合入 `codex/mscc-engine` 前跨家族终审已获授权使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 10 轮 · 执行选项 A `attempt_06` · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine`（本轮提交 `Workthrough.md` 后以当前 HEAD 为准；代码基线 `a2f78f4`、`configs/` 零改动）；第 6 轮隔离 worktree 代码基线 `feat/mj1-segmented-rpt-handoff@f9c4c3b`（供本轮新 worktree 经 `git cherry-pick 482ebea..f9c4c3b` 承接，本轮禁改 `src/` 与 `configs/`）
2. **对照 Issue #31 方向**：仍是**方案 1**（已采纳用户「选项 A + 评估选项 C」裁决；第 9 轮 Lead A 裁定先执行选项 A、选项 C 按定量三条件有条件复审；方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：**`0/6` 未通过**（`attempt_05` `c21` `M225 IDA_ERR_FAIL` 未达 RPT400；`attempt_03` `c33/RPT300 = -47.423 mAh`；本轮实算选项 A `attempt_06`）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`，永不放宽）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**执行**（第 9 轮 Lead A 已冻结选项 A 统一 RPT0 11D 模板、`attempt_06` 共享 7D 与选项 C 复审触发判据，交由新一轮 GPT-6-Luna-Max 实现并执行 `c21` 先行 → 余 5 芯验收）
5. **下一刀交给谁**：**新开 GPT-6-Luna-Max**（`codex / gpt-6-luna / reasoningEffort=max`，`role=implementation`，`isolation=worktree`，`mode=async`）

### 第 9 轮 Lead A 裁决（2026-11-30 · 选项 A 唯一 11D 基线、选项 C 复审判据与 `attempt_06`）

> 来源：[第 9 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Ac8bfc48e-f2e5-4ebb-baa2-0695001b4887%3Adelegate-task%3Af8021a12-4032-43f9-bfa8-94b0ce56509a)（只读，**`src/`、`configs/` 零改动**）。

1. **先执行选项 A，选项 C 暂缓并设定量复审触发**：
   - 沿用 25 °C、注册 `"interstitial-diffusion limited"` SEI（`solvent-diffusion` / `ec reaction limited` 会使已注册第 0 轴 `sei_lithium_diffusivity` 退出 SEI 生长方程）、冻结 `gr_siox_garrick2024_sturm2019`、名义两段 CCCV、IDAKLU 与储液/守恒合同。
   - **选项 C 唯一复审触发（须三项同时成立）**：`c21` Fresh 与 RPT100/200 通过，但在第一 `H` 段（`201–300` 圈）再次发生求解失败且以每圈（平面+裂纹 SEI 锂损失之和）计：① `mean(201..205) >= 10× mean(181..200)`；② 失败前最后 5 个已接受 `H` 圈（与首 5 圈不重叠）均值 `>= 1.5× mean(201..205)`；③ 同一段平均负极孔隙率自第 201 圈末至最后已接受 `H` 圈末降幅 `>= 0.007`，且日志无 OOM/watchdog 退出证据（参照 `attempt_05` 三量约为 `12.34× / 1.65× / 0.00789`）。单独 M1 超限不触发 C。
2. **选项 A 唯一统一 RPT0 11D 模板（零 aged 泄漏，按注册采样轴序 `[D_s_n, D_s_p, k_n, k_p, D_e, σ_e, R_f, eps_s_n, eps_s_p, θ_n_init, θ_p_init]`）**：
   - `[-13.301029995664, -12.301029995664, -5.0, -5.0, 2.073654564009, 1.276200888319, -3.0, s_i, s_i, 0.852, 0.200957520912]`，`s_i ∈ [0.48, 0.64]`。
   - 来源：固相输运 Sturm 2019 表 A.13（`5e-14 / 5e-13 m²/s` 于 `sto=0.5`）；液相输运 Valøen–Reimers 方程 14/17（`1200 mol/m³, 298.15 K` 相对 Nyman/Chen 参考比值）；满充化学计量 Sturm `θ_n=0.852` + 本地 OCP 解 `U_p−U_n=4.199 V`；两端 `s_i=0.48/0.64` 均已通过 `domain_diagnostics` / `decode_parameters` / 7D 候选构造，静态平衡容量 `2.804679 / 3.739572 Ah` 严格括住 6 芯 Fresh 实值 `3.411104–3.429035 Ah`（仅用各芯 `CYC=1` Fresh 标量二分锁定 `< 0.5 mAh`）。
3. **`attempt_06` 唯一共享 7D（`log10`，严格在冻结 4D 闭盒内）**：
   - `[-17.25, -4.522879, -7.0, -10.0, -17.525828, -8.40, -25.00]`（相对 `attempt_05`：`D_SEI ×1.413`, `V_SEI ×0.754`, `√(D/V) ×1.369`, `√(DV) ×1.032`）。
4. **第 10 轮最小改动边界与单芯门禁**：
   - 仅改 `scripts/joule_mj1_cccv_uniform_native.py` 与 `tests/test_joule_mj1_cccv_engine.py`（`git diff --exit-code f9c4c3b -- src configs` 零差异；复用 `slurm/joule_mj1_cccv_uniform_native.sbatch`；**严禁调用 `rtk` 代理**）。
   - `prepare --attempt-id attempt_06` 校验固定 7D 与两端 11D 联合域并将 11D 模板/占位/括区/来源写入 manifest；`run-one` 从 manifest 构造候选并在跨龄续接前校验 11D 一致性。
   - 真实跨进程测试在 `CPUcompute` 跑通后，先单提交 `c21`（`--array=5`）：须同时满足 Fresh 括区与残差合格、RPT0 `20/74`、RPT100/200/300/400 各 `38/144`、4 份合格检查点、`H` 段第 225 圈六事件通过、以及 **`RPT400` 隔离 M1 `abs(e0_mAh) < 5.0`**，方放行 `--array=0-4` + `--dependency=afterok` 汇总至 `attempt_06/summary/m1_summary.json`；任一未达标即停在 `c21` 并产出诊断摘要回主控/Lead A。

### 第 0 轮冻结红线（不可放宽）

- **M1**：开发集 6 芯左端（`60/77:200`, `33/47:300`, `8/21:400`）落盘重读隔离 `0.1C` 放电 `abs(1000*(Q_sim − Q_exp)) < 5.0 mAh`。
- **M2**：101 点分叉 `0.1C` 探测 `max_{k=1..100}(q[k] - q[k-1]) <= 1e-6 Ah`（`= 0.001 mAh`）。
- **M3**：同一前向终点完整 RPT `0.1C` 放电 `abs(1000*(Q_sim(100) − Q_exp(100))) < 5.0 mAh`。
- **4D 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_05 摘要](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_05/summary/m1_summary.json)
