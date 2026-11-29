# 当前任务

## Issue #31 方案 1 自治推进主控台 — 硬停等待人工裁决（2026-11-30）

主控锁定执行**[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) 方案 1**（方案 2 关闭）：从 Fresh 容量约束的 RPT0 有效状态起步，沿开发集 6 芯真实两段 CCCV 历史以统一盒内 7D 与冻结 `Gr–SiOx` 力学生成 24 个原生检查点（`RPT100/200/300/400`），验收 M1（`6/6 < 5 mAh`）后执行 `S` 邻域盒内 7D 标定、6 折 LOO 与 100 圈前向验收 M2/M3。全程不启 `test=[22,43,66]`、不改已注册 `configs/`、不引入旁路物理、不 push、不合入 `master`、保持 `parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`；引擎合入 `codex/mscc-engine` 前跨家族终审已获用户授权使用 `claudeAgent`（DeepSeek 通道）。

### 最新门禁（第 4 轮 · 硬停 · 2026-11-30）

1. **当前 SHA**：主树 `codex/mscc-engine@c4fb287`（代码基线 `a2f78f4`、`configs/` 零改动）；第 3 轮隔离 worktree `issue-31-plan1-attempt03@052593e`（`/home/zxsun/.t3/worktrees/BetaBattery/t3-f348f577-7591f1864d5e753a`，未合入主树，本地 5 套件 `213 passed, 2 skipped` + 真实 PyBaMM 端到端 `1 passed`）
2. **对照 Issue #31 方向**：仍是**方案 1**（方案 2 关闭，`test=[22,43,66]` 零前向封存）
3. **M1 / M2 / M3 实测与状态**：
   - **M1 热加载**（开发集 6 芯左端 `abs(e0_mAh) < 5.0`）：**`0/6` 未通过**（`attempt_03` 产出 `12/24` 合格检查点，仅 `cell_33/RPT300` 抵达目标龄并实测 `Q_sim=3.023678` vs `Q_exp=3.071101 Ah`，**`e0 = -47.423 mAh`** 未通过；其余 5 芯在抵达 M1 年龄前崩溃未测）
   - **M2 单调**（冻结容差 `max_{k=1..100}(q[k] − q[k-1]) <= 1e-6 Ah = 0.001 mAh`）：`未跑`（未通过）
   - **M3 终点**（`abs(e100_mAh) < 5.0`）：`未跑`（未通过）
4. **本轮类型**：**硬停报告**（触发「同一作业失败重试一次后仍失败」红线：`attempt_03` `55911_[0-5]` 与唯一重试 `attempt_04` `55921_[0-5]` 均在相同物理边界出现 `SIGKILL 9:0` / `SIGSEGV 11:0`；已确认 `squeue` 清空、未发第 3 次运行）
5. **下一刀交给谁**：**停机等待用户裁决**（保留 worktree `t3-f348f577@052593e` 与 `attempt_03/04` 产物）

### 硬停根因与已核实物理证据（`attempt_03` `55911` + `attempt_04` `55921`）

1. **作业终态（`squeue` 已核实为空）**：
   - `attempt_03`（`55911_[0-5]`，`c6`，1:57–4:01）：`6/6 FAILED`（`c60/c77/c33/c21` `SIGKILL 9:0`，`c47/c8` `SIGSEGV 11:0`），汇总 `55917` 取消，手动生成不完整摘要 [attempt_03/m1_summary.json](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_03/summary/m1_summary.json)（`12/24` 合格检查点，最大守恒残差 Li `≤2.956e-13 mol`、EC `≤3.429e-18 mol`、Vol `≤1.998e-21 m³`）。
   - 唯一重试 `attempt_04`（`55921_[0-5]`，`c6`，已合入 `052593e` 压缩 `residual_records`）：`55921_5 (cell_21)` 仍于 `02:37:19` `FAILED 9:0 (SIGKILL)`，其余 5 路与汇总 `55927` 已取消终结。
2. **关键发现 — 确定性物理/求解崩溃边界（非单纯 Python 账本泄漏）**：
   - **两次尝试在完全相同的循环号卡死/崩溃**：`c60: 123 (H)`、`c77: 123 (H)`、`c47: 209 (H)`、`c21: 219 (H)`、`c8: 316 (H)`、`c33: 376 (D)`。
   - **统一临界特征**：全部 6 芯崩溃前最后一圈均处于 **`wet = 0.899–0.915`、`eps_n = 0.249–0.252`、`totSEI = 7.02–8.12 mmol`**（其中 **`crack_sei = 4.56–5.30 mmol`**，约为 `planar_sei` 的 2 倍），单圈 IDAKLU 步数膨胀至 `4,658–8,221` 步（`c33 cyc 376` `discharge_CV` 达 `5,019` 步），并在下一圈触发 OOM `SIGKILL` 或原生 `SIGSEGV`。
3. **12 个已合格检查点暴露的机理偏差（`attempt_01` 7D `[-17.25, -4.50, ..., k_cr=-24.276558]` + `gr_siox_garrick2024_sturm2019`）**：
   - **RPT100（全 6 芯 `D`）**：`err = +0.92 ~ +11.96 mAh`（`c8 +0.92`, `c47 +3.18`, `c77 +4.94`, `c60 +8.27`, `c21 +10.50`, `c33 +11.96 mAh`），`pSEI ≈ 1.57`, `cSEI ≈ 2.85 mmol`。
   - **`M` 段（`c8/c21 100→200`）**：误差漂移仅 **`-0.70 / +1.11 mAh`**（`c8 RPT200 +0.22 mAh`, `c21 RPT200 +11.61 mAh`；`c8 RPT300 -9.27 mAh`），`cSEI` 仅增 `+0.50–0.64 mmol`。
   - **`D` 段（`c33/c47 100→200`）**：`cSEI` 激增 **`+1.30 mmol`（`M` 的 2 倍）**，误差剧烈负漂 **`-46.3 / -50.3 mAh`**（`c33 RPT200 -34.30 → RPT300 -47.42 mAh`，`c47 RPT200 -47.07 mAh`）。
   - **`H` 段（`2C → 4.0 V`）**：`gr_siox_garrick2024_sturm2019`（拉应力幂 `2.63×`）叠加线性石墨众数 `k_cr=-24.276558` 使 `crack_sei` 在首段 `H` 9–23 圈内将湿润率压破 `0.91` 并触发崩溃。
4. **推断与复工路径**：在已冻结的方案 1 4D 闭盒内（`k_cr ∈ [-25.00, -22.00]`、`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`），应先交 **Lead A** 依据上述 12 个检查点与崩溃边界裁定下一组共享生成 7D（压低 `k_cr` 并重配 `D_SEI / V_SEI` 抑制裂纹 SEI 过衰与干涸奇点），同时由新 Luna worker 按 100 圈分段子进程/单步内存保护加固后再跑新尝试（不沿用原 `attempt_01` 7D 硬重试）。

### 第 0 轮 Lead A 已钉死规格（2026-11-29 · 不可放宽）

> 来源：[第 0 轮 Lead A 裁决](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3A196de3f2-66f4-4d5a-8755-3d49fed3d40f%3Adelegate-task%3A34ce07d9-035a-44f1-b9d5-e529d67446bd) · 第 3 轮实现记录：[第 3 轮 Luna-Max](t3-thread://v2/cea9093d-8592-4b09-b64f-87eec55a2bab/thread:delegated-task:command%3Amcp%3Ac473f2be-a2f4-415a-9ab9-1bf7801f9641%3Adelegate-task%3Ac543a4d6-5658-4aef-8164-7070146f5bfd)。

- **M1**：开发集 6 芯目标左端（`60/77:200`, `33/47:300`, `8/21:400`）落盘重读隔离 `0.1C` 放电 `abs(1000*(Q_sim − Q_exp)) < 5.0 mAh`。
- **M2**：101 点分叉 `0.1C` 探测 `max_{k=1..100}(q[k] - q[k-1]) <= 1e-6 Ah`（`= 0.001 mAh`）。
- **M3**：同一前向终点完整 RPT `0.1C` 放电 `abs(1000*(Q_sim(100) − Q_exp(100))) < 5.0 mAh`。
- **方案 1 4D 共用闭盒（`log10`）**：`D_SEI ∈ [-17.75, -17.00]`、`V_SEI ∈ [-4.522879, -4.282255]`、`β_n ∈ [-9.00, -8.00]`、`k_cr ∈ [-25.00, -22.00]`（固定 `γ0=-7.0, k_plating=-10.0, β_p=-17.525828`）。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Achieve](Achieve.md) · [MSCC 索引](results/MSCC/README.md) · [attempt_03 摘要](results/MSCC/joule_mj1_cccv_stage_a_uniform_native/attempt_03/summary/m1_summary.json)
