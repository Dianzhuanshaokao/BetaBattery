# results/ 索引

`results/` 保存仿真工步与科学运行结果；默认由 Git 忽略，只有显式选择的小型索引、报告和图表纳入版本管理。模型文件单独放在项目根 `model/`，不在此目录复制。

Stage A 两段 CCCV 的当前开发证据见 [CCCV 索引](CCCV/README.md)，其中链接到沿用旧路径的 Phase 3、P1 和 c29 产物。

## Issue #30 修复前输出归档

E1、E3 的两个 `pre_fix_revision_outputs` 共 48 项，已有同名的正式 `tasks/` 结果。原目录经压缩归档并逐项对比后移出 `results/`，占用由 1011.2 MiB 降至归档的 204.1 MiB。需要恢复时从项目根运行：

```bash
tar -I zstd --acls --xattrs --keep-old-files -xf \
  "${XDG_DATA_HOME:-$HOME/.local/share}/BetaBattery/archives/issue_30_pre_fix_revision_outputs.tar.zst" \
  -C results/MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic
```

## Issue 30 与 Issue 31 阶段归档

- `issue_31_p1_development_outputs.tar.zst` 含 `attempt_06`、`attempt_07`、`p1_01`、`p1_02` 的分段进度与日志、Stage 2 三批搜索输出。保留 `p1_02` 的 manifest、六芯原生检查点、资格记录、逐圈和 RPT 来源证据，以及 Stage 2 任务清单、留出结果和汇总。[Stage A 证据](MSCC/README.md#issue-31-stage-a-cccv-与-p1)
- `issue_30_superseded_model_experiments.tar.zst` 含 C2 四折权重及 v1、v2、v3、v4_ret、v4_rpt 冻结规格。按所需版本在复现实验工作树提取；常用工作树的模型见[模型索引](../model/README.md)。

两个压缩包均在迁移前与原件逐项比对。P1 输出以主检出为恢复根，旧模型以复现实验工作树为恢复根。下列命令分别恢复 P1 搜索结果及 v4_rpt 规格。

```bash
archives="${XDG_DATA_HOME:-$HOME/.local/share}/BetaBattery/archives"
tar -I zstd --acls --xattrs --keep-old-files -xf \
  "$archives/issue_31_p1_development_outputs.tar.zst" -C "$project" \
  results/MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2/coarse
tar -I zstd --acls --xattrs --keep-old-files -xf \
  "$archives/issue_30_superseded_model_experiments.tar.zst" -C "$historical_worktree" \
  model/7D/joule_mj1_mscc_7d_conditional_dev_frozen_v4_rpt
```

`$project` 为主检出绝对路径，`$historical_worktree` 为复现实验工作树绝对路径。查看全部成员时将 `-x` 改为 `-t`，并省略末尾成员路径。

## 2026-11-16 清理

按用户确认的探索与早期 `results` 清理范围共释放约 `51.88 GiB`（`30,979` 文件）：
- **`results/7D/degradation_priors/`**：仅删除 `16,769` 个未跟踪早期 `cell-1` 探测与诊断缓存文件（约 `50.60 GiB`），完整保留全部 `482` 个 Git 跟踪文件（含 `li2025_7d_source_audit.json`、`joule_mj1_7d_transfer_audit.json`、`tests/test_joule_mj1_porosity.py` 所引 `39872/summary.json` 及审计索引）。
- **`results/MSCC/` 与 `model/11D/`**：清理修复前单芯早期产物（`47011`、`47031`、`endpoint_sbi_prior_200_47033`、`endpoint_sbi_train_fixed_47039`、`endpoint_sbi_prior_1000_47040`、`endpoint_sbi_train_budget5000_47041`、`endpoint_sbi_train_formal1000_47042`、`endpoint_sbi_evaluation`、`endpoint_sbi_prior_200_47071`、`endpoint_sbi_generalization_200`、`endpoint_rpt200_endpoint_draw0_47048`、`endpoint_condition_schema.json`、`endpoint_inventory.json`、`endpoint_shared_prior_1000`、`endpoint_handoff_diagnostic*`）与旧模型 `47042`/`47045` 及被深化系列取代的 6 组 `47593`/`47605` 权重（`endpoint_sbi_shared_cross_cell_12cell` / `endpoint_sbi_shared_ablation_*`，追溯见 Git 历史）；裁剪 `endpoint_sbi_deepened/` 下 `206+206` 个淘汰中间网格/微调目录（保留 zero-shot 优胜 `stage1b_svd2_w_n015_d01`、3 种子 × 3 测试芯微调优胜 `stage3_emb_full_n150_seed*_cell_*` 与 21 组 `p2d_replay/`）；**保留**活跃依赖 `endpoint_rpt200_interval_mean/`、科研保留区 `kaiti_sensitivity/` 与 `scratch/kaiti_figs/`，及全部正式基线与深化结果（`47012/47013/47423`、`endpoint_shared_native`、`endpoint_shared_prior_1000_spatial_product`、`47593`、`47605`、`47606`、`47609/47610`、`47650/47651`）。
- **过期日志、临时目录与 `template/`**：删除 `<47400` 非引用 `slurm_logs/`（`12,458` 文件、`475.39 MiB`，保留 `44044_{48,102,132}` / `37206` / `38229` 文档引用与全部 `>=47400` 日志共 `349` 项）、`sbi-logs/`、`scratch/mj1_author_source.gsMH8l/`、`.claude/` 及已验证无活跃消费者的 `{scripts,slurm,tests,configs,src}/template/`。

## 2026-11-09 清理

按用户确认的“彻底”范围删除旧 7D GP/MCMC 探索线与 11D 旧探索产物：`candidate_campaign`、`interval_identification`、`posterior_forward`、`forward_residual`、`training_source`、`frozen_dataset`、`training`、`identification`、`posterior_sample`、`identification_single_rpt`、`closed_loop`、`mscc_baseline`、`simulation_comparison`、`degradation_calibration`、`log_governor_smoke`、`interval_campaign/formal_seed7_8_per_interval`、`interval_posterior/formal_seed7`，以及 `results/11D` 的 `legacy_sbi_lg_mj1`、`dfn_pilot`、`training.progress`、`region_exploration`、`diagnostics`、`joint_audit`、`transport_bounds`、`physical_prior`、`latest_pilot_*.json`；模型侧删除 `model/7D/joule_mj1_7d_interval_model`、`model/7D/invalid_epoch1_40511`、`model/7D/40543_40614_splitA_t54`。删除清单在 `scratch/results_cleanup_20261109/deleted_paths.txt`。保留的 11D 标准证据为 `simulations/`、`training/`、`posterior_evaluation/`、`real_identification/`、`closed_loop/`、`closed_loop_reproduction/`、`splits/`、`source_semantics/`、`inputs/`、`parameter_trajectory_cell_1/`；保留的 7D 标准证据为 `interval_pilot/`、`interval_campaign/formal_seed7_8_per_interval_corrected/`、`interval_posterior/formal_seed7_corrected/`、`degradation_priors/`、`source_audit/`。

## 目录布局

| 目录 | 用途 |
| --- | --- |
| `11D/` | 11D SBI_0.1C 初态来源：输入、DFN 仿真、训练、posterior 评估、闭环 |
| `7D/` | 7D 区间辨识与历史 cell-1 链路：候选前向、冻结数据、训练、辨识、后验前向、对比图表 |
| `legacy/` | 退役的 VITO / 早期 SBI 证据，仅供历史追溯 |
| [`MSCC/`](MSCC/README.md) | MSCC协议运行与长期诊断；逐作业范围、失败及锂账口径见该索引 |
| [11D/7D四响应 SHAP 组合图](parameter_shap/shap_11d_lli_lam_ne_lam_pe_composite.png) | 11D容量响应与7D LLI/LAM_NE/LAM_PE贡献图；Origin源数据见 `parameter_shap/*.csv`，图稿检查归档于 `scratch/kaiti_figs/parameter_shap_qa/` |

### 11D

| 子目录 | 配对信息 |
| --- | --- |
| `inputs/` | 来源登记、405 条记录与源成员路径 |
| `simulations/` | 50,000 次尝试的候选观测与失败记录 |
| `training/` | 200D→11D SNPE/NSF 训练报告、配置和 spec；权重在 `model/11D/SBI_0.1C/estimator.pt` |
| `posterior_evaluation/` | 验证集逐维描述量；使用 `model/11D/SBI_0.1C/estimator.pt` |
| [11D容量 SHAP 样本](parameter_shap/shap_beeswarm_capacity_origin.csv) | 11D validation 容量响应的 TreeSHAP 输入表（与7D共用合并表） |
| `real_identification/`、`closed_loop/`、`closed_loop_reproduction/` | 真实曲线反演、401 条闭环及其独立复现；输入来自 `data/LG_MJ1/observations/` |
| `splits/`、`source_semantics/`、`inputs/`、`parameter_trajectory_cell_1/` | 切分、来源语义、来源登记与 cell 1 参数轨迹 |

### 7D

| 子目录 | 配对信息 |
| --- | --- |
| [`interval_pilot/`](7D/interval_pilot/README.md) | 逐 cell / 相邻 RPT 100 圈 pilot：起点 SBI 初态 + M/D/H，终点完整 CC-CV Q–V/容量 |
| `interval_campaign/formal_seed7_8_per_interval_corrected/` | 旧物理版本的 320 个 ready 区间各 8 候选的训练源、`interval_index.json` 与 `dataset.npz`。权重按[模型索引](../model/README.md#历史模型恢复)恢复。 |
| `interval_posterior/formal_seed7_corrected/` | 观测 query、draw_index=0 的独立 P2D 验证、324 项汇总与三张闭环图 |
| [7D容量损失 SHAP 样本](parameter_shap/shap_7d_capacity_loss_samples_origin.csv)、[LLI/LAM SHAP 样本](parameter_shap/shap_7d_degradation_modes_samples_origin.csv) | 7D M/D/H intervals 的容量损失与三个退化模式 TreeSHAP 结果 |
| [`parameter_identifiability/`](7D/parameter_identifiability/README.md) | Joule M/D/H 仿真保留电芯的 7D 参数恢复，比较起点、终点容量、Q–V 与内部机理量 |
| `degradation_priors/` | Li2025 7D 来源审计、参数响应、可达域与历史诊断证据 |
| `source_audit/` | Joule 来源审计（`sbi_0p1c.py` 默认来源审计根） |

## 模型

运行模型分布、加载方法和历史复现见 [model/README.md](../model/README.md)。

| 模型 | 路径 | 状态 |
| --- | --- | --- |
| 11D SNPE/NSF（`SBI_0.1C`） | `model/11D/SBI_0.1C/estimator.pt` | 可用；`Sbi0p1cPosterior.load` 默认加载 |
| 多 RPT 条件 11D | `worktrees/mscc_simulation/model/11D/endpoint_sbi_multi_rpt_deepened/` | MSCC Mode A 默认端点模型 |
| 11D 端点 Zero-Shot 与目标微调 | `c22c366:model/11D/endpoint_sbi_deepened/` | 历史 202D 模型。零样本盲测 NLL `1.5232`、P2D `35.54 mV`，目标微调 `1.3306±0.0479`、`33.15 mV` |
| 7D 共享区间模型（corrected） | `c22c366:model/7D/joule_mj1_7d_interval_model_corrected/` | 2,540 行与 best epoch 8，适用旧物理版本 M/D/H |

## 已知边界

1. **7D 无参数真值**：`interval_posterior/formal_seed7_corrected` 的 293/320 通过只是开发判据，不证明 7D 参数正确或可辨识。
2. **全范围尚未逐项通过**：4 excluded、3 执行失败、24 项终点 Q–V 超 30 mV 仍保留；4 excluded 计入 324 预期范围。
3. **11D 描述性证据**：真实曲线没有 11D 参数真值，posterior、真实反演与闭环重合度不构成模型适用性或可辨识性验收。

## 迁移记录

- 2026-11-08：清理 `results/` 下 142,211 个 JSON 的历史 SHA 与审批字段，共移除 576,349 个键（`*_sha256`、`approved`、`authorization`、`budget_consumed`、`execution_approved`、`training_release` 等）；删除 4 个零字节 JSON。保留输入/输出路径、科学指标和失败记录。验证：0 个文件残留目标键，0 个 JSON 解析错误。清理日志在本机 `scratch/results_sha_cleanup_20261108/`。
- 2026-11-08：删除 `native_build/` 下的 `source`、`build`、`CMakeFiles` 中间树，共 14 个目录、约 1.56 GB；保留 build manifest、logs、capture、prefix 和 terminal audit。目录由 1.7 GB 降至 26 MB。
- 2026-11-07：`results/SBI_0.1C/` → `results/11D/`；`results/joule_mj1_7d_*/` → `results/7D/<去前缀>/`；`results/degradation_priors/`、`degradation_calibration/` → `results/7D/`；`VITO`/旧 SBI → `results/legacy/`。训练权重移到 `model/`。
- 2026-11-06：清理空目录与未引用诊断文件，归档到 `scratch/results_cleanup_20261106/`。
