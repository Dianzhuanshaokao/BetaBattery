# 结果目录说明（先看这里）

本目录只放仿真结果、代表性图片、报告和 README，不放代码；脚本统一放在仓库根目录的 `scratch/`（已纳入 Git 跟踪，目录名与结果对应）。
2026-12-17 完成两件事：① 清理与主线无关的旧结果（阶段 A 旧 wave、MSCC 旧池/旧扫描、7D pilot 等，需恢复可用 `git show pre-governance-20261216:<路径>`）；② 目录名统一为小写短横线（kebab-case），按「类型前缀」命名——`issue-<N>-*` 对应 GitHub issue，`11d-*` / `7d-*` 对应模型层，`mscc-*` 对应 MSCC 引擎，`sensitivity/` 与 `parameter-shap/` 对应开题图 5。

## 一、顶层目录（命名 = 前缀 + 用途）

| 前缀 | 目录 | 作用 | 对应 Issue | 论文 |
| --- | --- | --- | --- | --- |
| `issue-` | `issue-index.md` | 按 GitHub issue 归档的专题结果总索引（原 `CCCV/`） | #31/#33/#36/#37/#39 | — |
| `issue-` | `issue-31-stage-a/` | Stage A 共用 11D/7D 组合运行：`p1_02/`、`p1_02_stage2/`、`stage_a_m1/`、`stage_a_cccv_18cells/` | #31 | — |
| `issue-` | `issue-33-digital-twin/` | 数字孪生：反事实分叉、动作条件化退化预测、早期寿命、第 2–5 轮实测精度 | #33 | — |
| `issue-` | `issue-36-perf/` | 加速仿真基准：基线 / 消融 / 16 核扩展 | #36 | — |
| `issue-` | `issue-37-nonlinear-degradation/` | 非线性衰减双支路小试（已关闭，作为 #39 历史证据） | #37 | — |
| `issue-` | `issue-39-heterogeneity/`、`issue-39-first-round/`、`issue-39-development/` | 非均质老化机制：机制轨迹、配对分析、首轮筛查、开发记录 | #39 | — |
| `11d-` | `11d-closed-loop/` | 401 条 0.1C 曲线闭环辨识（`metrics.csv`、`simulated_qv.npz`、`posterior_summary.npz`） | #5、#12 | 图 1 |
| `11d-` | `11d-simulations/` | 50,000 条登记先验候选的 DFN 正向仿真（`dataset/` 冻结训练集，`shards/` 原始输出） | #5、#10 | — |
| `11d-` | `11d-training/` | 200 epoch 训练产物（`estimator_spec.json`、`training_report.json` 等） | #5、#10 | — |
| `11d-` | `11d-real-identification/` | 单条实测曲线（cell 1 / RPT100）的 11D 反演叠加图 `overlay.png` | #10 | — |
| `11d-` | `11d-inputs/`、`11d-splits/`、`11d-source-semantics/`、`11d-posterior-evaluation/`、`11d-closed-loop-reproduction/` | 输入审计、57/12/12 电芯切分、RPT 语义审计、后验评估、闭环复现记录 | #5、#12 | — |
| `11d-` | `11d-index.md`、`11d-registration.json` | 11D 目录索引与登记信息 | — | — |
| `7d-` | `7d-interval-campaign/` | 81 芯 × 4 区间（每区间 8 个候选）的 7D 区间仿真数据集：`interval_index.json`、`dataset.npz`（2,540 行）、`candidates/`（约 43G 原始轨迹，只用于追溯） | #31 | — |
| `7d-` | `7d-interval-posterior/` | 7D 区间后验闭环：`summary.details.json`（图 2 数据来源）、`selection/`（代表候选 spec，端点 SBI 配置会读取）、`candidates/` | #29、#33 | 图 2 |
| `7d-` | `7d-degradation-priors/` | 7D 退化参数先验与来源审计（Li2025 参数桥接、单电芯机理检查等） | #15、#27、#29 | — |
| `7d-` | `7d-parameter-identifiability/` | 7D 参数可辨识性诊断图与数据 | #33、#13 | — |
| `7d-` | `7d-source-audit/`、`7d-index.md` | 放电数据来源审计、7D 目录索引 | #14、#15 | — |
| `mscc-` | `mscc-47013-run/` | cell 1 / RPT200 连续 1000 圈 MSCC 运行结果（`inputs.json`、`preparation.json`、逐圈 JSON、`summary.json`） | #29、#30 | 图 3 |
| `mscc-` | `mscc-endpoint-shared-prior-1000/` | 端点 SBI 的 12 芯 × 1000 候选先验池（每芯一个独立数据集） | #29、#30、#33 | — |
| `mscc-` | `mscc-endpoint-shared-native/` | 端点 SBI 使用的 12 芯 RPT200 满充原生状态 bundle | #29、#30、#33 | — |
| `mscc-` | `mscc-index.md` | MSCC 目录索引 | — | — |
| — | `sensitivity/` | 开题报告图 5 的单参数扰动敏感度（11D 与 7D 两组 OAT 前向） | 无（开题图 5） | 图 5 |
| — | `parameter-shap/` | 开题报告图 5/图 7 的 SHAP 参数贡献分析数据 | 无（开题图 5/图 7） | 图 5、图 7 |

> Issue 编号即 GitHub 仓库 `Dianzhuanshaokao/BetaBattery` 的 issue 号；`issue-` 前缀目录一一对应 issue，其余前缀标注了关联 issue。

## 二、各目录内部说明

- `issue-*`：每个 issue 目录内保留原来的子结构（`round2`–`round5`、`track_*`、`physical_accuracy`、`ledger` 等），详见 [issue-index.md](issue-index.md)。
- `11d-*`：详见 [11d-index.md](11d-index.md)。
- `7d-*`：详见 [7d-index.md](7d-index.md)。
- `mscc-*`：详见 [mscc-index.md](mscc-index.md)。
- `sensitivity/`：`11d/`、`7d/` 两组的输出与 spec，说明见 `sensitivity/README.md`。
- `parameter-shap/`：SHAP CSV / PNG / TIFF 导出文件。

## 三、结果与论文图的对应

开题报告图 1–图 5 的取数位置（`图/数据/README.md` 引用的路径已同步更新）：11D → `results/11d-closed-loop/`；7D → `results/7d-interval-posterior/summary.details.json`；MSCC → `results/mscc-47013-run/`；敏感度 → `results/sensitivity/`；SHAP → `results/parameter-shap/`。

## 四、约定

- 新结果按用途命名并写入对应前缀目录：有 issue 用 `results/issue-<N>-<用途>/`，模型层用 `11d-*` / `7d-*` / `mscc-*`，全部小写短横线。
- 本目录不放 `.py/.sh/.sbatch` 等代码文件；脚本放 `scratch/`（已跟踪）或 `scripts/`。
- 正式结论索引在 [issue-index.md](issue-index.md)、[mscc-index.md](mscc-index.md)、[7d-index.md](7d-index.md)、[11d-index.md](11d-index.md)。
