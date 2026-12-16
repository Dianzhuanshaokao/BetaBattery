# 模型、权重归档与复现入口

[CCCV 区间入口](../scripts/joule_mj1_cccv_interval.py) 在 `--seven-d-mode cccv_model` 下**默认**使用条件 11D、容量代理与 **CCCV 7D-C**（注册 Li2025 先验，经 Dispatcher 批准方案 1B 提升；检查点需位于 `RPT200/300/400`，`RPT100` 对 7D-C 主动 fail-closed）。实验性 `7D-E` v6/v7 **不自动晋升为默认模型**。

## 0. 11D 模型规则

- **当前唯一在用的 11D 模型**：`model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/`（条件 11D，给 CCCV 区间 `--seven-d-mode cccv_model` 默认使用；模型已通过 M1 起点容量误差 <5 mAh 门槛：`results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/` 下 `m1_val9_anchored_q25_mmse` 9/9、`m1_dev12_q25_mmse` 24/24、`m1_p1_6_and_val6_q25_mmse` 12/12 通过）。
- **`model/11D/` 下只放这一个 11D 参数辨识模型**（包含 `estimator.pt`、`estimator_spec.json`、`README.md` 与容量代理 `.joblib`），不再放其他 11D 模型或实验版本。
- **开发版本**：在新分支/工作树里训练 11D 开发模型，必须先通过 M1 门槛（同芯起点 RPT 实测 0.1C Q–V 辨识后独立回放，模拟容量与实测容量之差绝对值 <5 mAh）。通过后，工作树合入 `feat/digital-twin` 时用开发版**覆盖** `model/11D/` 下的这一个模型（替换目录内容并更新本 README 的 SHA-256）。未过 M1 的版本不得进入 `model/11D/`。
- 历史模型（`SBI_0.1C` 快照、`endpoint_sbi_multi_rpt_deepened`、`endpoint_sbi_deepened` 等）不再放在 `model/11D/`，需要时从 git 历史恢复（如 `SBI_0.1C` 权重从 `c7ace8d` 提取）。

## 1. 默认与实验模型工件索引

大体积模型权重、代理与原始实验报告遵守“大文件不进 Git、raw 只读”原则，统一存放于本机归档路径并记录 SHA-256：

| 工件 | 角色 | 路径 | Git 跟踪 | SHA-256（前 16 位） |
| --- | --- | --- | --- | --- |
| 条件 11D 规范 | 默认 11D | [estimator_spec.json](11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/estimator_spec.json) | 是 | `94dc8cc6af5ffe17` |
| 条件 11D 权重（58.7 MB） | 默认 11D | `model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/estimator.pt` | 否（本机归档） | `fa4c53f70fdbf351` |
| 容量代理（9.5 MB） | 默认 11D 选样 | `model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2/train9_q25_local_phys_mmse_cell_equal.joblib` | 否（本机归档） | `49a67c1cbe9c8a94` |
| **CCCV 7D-C（现行默认）** | 默认 7D（注册先验） | [joule_mj1_cccv_interval_model.json](7D/joule_mj1_cccv_interval_model.json) | 是 | `9ed87d7666003a30` |

> **科学性质说明**：`7D-E`（v5/v6/v7）本质为**单轴有效 `D_SEI` 辨识 + 其余六维固定**（`BASE_SEVEN_D_LOG10[1:]`），并采用扩展先验 `[-17.75, -16.25]` 与零参数抛物线 SEI 参考常数 `Q0 = 0.100 Ah`；其容量预测准确不构成 7D 物理参数真值或新膝点机理证明（`parameter_truth_available=false, verdict_emitted=false, release_ready=false`）。

## 2. 复现与恢复说明

- **环境要求**：`pp` Conda 环境（Python `3.11.15`、PyBaMM `26.4.3`），`PYTHONPATH=src:.`，显式设置 `BETABATTERY_DATA_DIR` 与 `BETABATTERY_RESULTS_DIR`。
- **运行默认 `7D-C`（`RPT200–400`）**：
  ```bash
  PYTHONPATH=src:. BETABATTERY_DATA_DIR=$PWD/data BETABATTERY_RESULTS_DIR=$PWD/results \
    python scripts/joule_mj1_cccv_interval.py \
      --cell-id <id> --start-rpt <200|300|400> --end-rpt <300|400|500> \
      --seven-d-mode cccv_model --checkpoint-path <endpoint_checkpoint.json> \
      --output-dir results/CCCV/<run_name>
  ```
- **历史模型恢复**：实验性 7D-E v6/v7、Wave 3–9 的归档结果与脚本已在 2026-12-17 清理，需要时用 `git show pre-governance-20261216:<路径>` 或对应提交恢复。
- 快照模型 `SBI_0.1C`：权重可从 `c7ace8d` 提取到独立目录后经 `--model-dir` 指定。
