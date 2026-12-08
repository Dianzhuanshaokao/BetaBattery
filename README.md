# BetaBattery Joule MJ1 数字孪生与 CCCV 引擎

本仓库主线为 25°C Joule LG MJ1 原生 11D + 7D P2D 建模。当前分支 `feat/digital-twin`（[Issue #33](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33)）在已关单的 Stage A CCCV 引擎（`feat/cccv-engine @ 8cbd3ca`，[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)）基础上，扩展通用观测与状态接口、反事实分叉与多区间自主前推、动作条件化退化预测及早期寿命预测与智能充电衔接。

- 核心仿真与数字孪生模块：[src/cccv_simulation](src/cccv_simulation)（含 `twin_observation.py`、`cccv_engine.py`）
- 7D 区间退化模型：[src/identification_7d](src/identification_7d)
- CCCV 区间与验证 CLI：[joule_mj1_cccv_interval.py](scripts/joule_mj1_cccv_interval.py)
- Stage A 联合达标合同（起点 M1 `< 5 mAh`、百圈严格递减 M2、终点 M3 `< 5 mAh`）：[验收定义](AGENTS.md#stage-a-cccv-闭环)

## 数字孪生 API 与证据边界

- 观测、信念状态和动作合同见 [twin_observation.py](src/cccv_simulation/twin_observation.py)：`TwinObservationHistory`、`TwinBeliefState`、`TwinActionPlan`，以及 `assimilate_observation()`、`build_transition_context()`。`ObservationSource` 区分实测、模拟和无观测；真实同化只接收有实测来源的 Q–V/retention，并按 `as_of_cycle` 截断未来信息。
- 原生 CCCV 续接和反事实分叉见 [cccv_engine.py](src/cccv_simulation/cccv_engine.py)。名义协议仍由实际历史校验；反事实分支必须显式指定 M/D/H 动作，模拟 RPT/检查点带 `counterfactual_simulated` 来源标记，不能作为实芯名义历史续接。区间入口见 [CCCV CLI](scripts/joule_mj1_cccv_interval.py)。
- 动作支持域、OOD 回退、校准和轨迹评分入口见 [action_conditioned_degradation.py](src/identification_7d/action_conditioned_degradation.py)。未知动作会拒绝，合法但零样本的动作转移使用带放大不确定度的保守回退；这些 dev57 结果不证明未观测策略的实芯反事实表现。
- A–E 交付范围、评分口径和待核验项见 [Issue #33 阶段验收索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)。完整运行记录存放在本机 `results/CCCV/issue33_digital_twin/`（该目录按项目约定不进入 Git）。

## 环境与运行

- **已核验运行环境**：Conda 环境 `pp`（Python `3.11.15`、PyBaMM `26.4.3`、NumPy `2.3.5`、SciPy `1.17.1`、scikit-learn `1.8.0`、pytest `9.0.3`），运行前设置 `PYTHONPATH=src:.`、`BETABATTERY_DATA_DIR` 与 `BETABATTERY_RESULTS_DIR`。
- **默认区间模型**：`--seven-d-mode cccv_model` 默认使用条件 11D、容量代理与 **CCCV 7D-C**（注册 Li2025 先验，见 [model/README.md](model/README.md)）；实验性 `7D-E` v7 不自动晋升为默认模型，需显式 `--seven-d-model-dir` 指定（并按需传入 `--allow-extended-7d-prior` 及 `--online-assimilation-schedule 20,50`）。
- **RPT100 兼容**：`7D-E` schema v6 与 v7 均支持 `RPT100 K=0`（与冻结 v6 逐位等价），仍独立保持 `p1_capacity_bisected_tail` 语义而非通用条件 11D。
- **独立核验入口**：
  ```bash
  PYTHONPATH=src:. python scripts/joule_mj1_cccv_interval.py verify \
    --roster <roster.json> --reports-dir <reports_dir> \
    --assimilation-mode <open_loop|online_causal_cycle_20|online_causal_dual_k20_k50> \
    [--cohort p1_6,val6] [--expected-denominator 12] \
    [--data-access-mode strict_dev_val_only|allow_test_cohort]
  ```
  默认参数严格保持历史 `p1_6`/`val6` 合同与 3 向反混并校验；`data_access_policy` 与 `scoring`（含逐区间重算与整芯汇总）独立输出。
- **快速回归测试**：
  ```bash
  PYTHONPATH=src:. pytest -q tests/test_documentation_layout.py tests/test_joule_mj1_endpoint_state.py tests/test_joule_mj1_cccv_engine.py
  ```

## 当前状态与科学边界

- **Stage A（Issue #31 已关单，成果冻结保留）**：Wave 9 一次性预登记独立 `test` 48 区间终验达成 44/44 可运行全完成、M2 严格递减 `4,400/4,400`、连续守恒 `44/44`、3 向反混并 `44/44`，固定分母 48 下 M3/联合 `< 5 mAh` **`34/48`**（`< 10 mAh` **`41/48`**，可运行 MAE `2.9898 mAh`，`cell_74` 4 条排除项保留于分母；T1 `RPT200–400` 为条件 11D + `7D-E` v7 `K20→50`，T2 `RPT100→200` 为 P1 容量二分锚定 + `K=0`）。
- **已消耗测试集与未验收声明**：原独立 `test48` 已于 Wave 9 一次性消耗并冻结，**不再作为未见测试集**，禁止用于新模型开发、特征或超参选择。全量 81 芯部署尚未验收，全部结果保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。
- **Issue #33 状态**：A/E 接口与工程一致性改动已交付；B 的最小真实 DFN 冒烟通过，完整 M→H 两个百圈和模拟 RPT/重载链仍待核验；C 的 Ridge+ExtraTrees 是 dev57 按芯分组的交叉验证候选，D 的 EOL/策略结论仅限已观测窗口与模型模拟排序。7D-C 默认值、11D/M1/M2/M3 合同保持不变；`b0/e0` 坐标偏移只记录，最终复核待办见 [阶段验收索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)。

[当前任务](Workthrough.md) · [成果与验证](Achieve.md) · [模型与归档索引](model/README.md) · [CCCV 结果索引](results/CCCV/README.md) · [配置规范](configs/AGENTS.md)
