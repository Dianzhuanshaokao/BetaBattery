# BetaBattery Joule MJ1 数字孪生与 CCCV 引擎

本仓库主线为 25°C Joule LG MJ1 原生 11D + 7D P2D 建模。当前分支 `feat/digital-twin`（[Issue #33](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33)）在已关单的 Stage A CCCV 引擎（`feat/cccv-engine @ 8cbd3ca`，[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)）基础上，扩展通用观测与状态接口、反事实分叉与多区间自主前推、动作条件化退化预测及早期寿命预测与智能充电衔接。

- 核心仿真与数字孪生模块：[src/cccv_simulation](src/cccv_simulation)（含 `twin_observation.py`、`cccv_engine.py`）
- 7D 区间退化模型：[src/identification_7d](src/identification_7d)
- CCCV 区间与验证 CLI：[joule_mj1_cccv_interval.py](scripts/joule_mj1_cccv_interval.py)
- Stage A 联合达标合同（起点 M1 `< 5 mAh`、百圈严格递减 M2、终点 M3 `< 5 mAh`）：[验收定义](AGENTS.md#stage-a-cccv-闭环)

## 数字孪生 API 与证据边界

- 观测、信念状态和动作合同见 [twin_observation.py](src/cccv_simulation/twin_observation.py)：`TwinObservationHistory`、`TwinBeliefState`、`TwinActionPlan`，以及 `assimilate_observation()`、`build_transition_context()`。`ObservationSource` 区分实测、模拟和无观测；真实同化只接收有实测来源的 Q–V/retention，并按 `as_of_cycle` 截断未来信息。
- 原生 CCCV 续接和反事实分叉见 [cccv_engine.py](src/cccv_simulation/cccv_engine.py)。名义协议仍由实际历史校验；反事实分支必须显式指定 M/D/H 动作，模拟 RPT/检查点带 `counterfactual_simulated` 来源标记，不能作为实芯名义历史续接。区间入口见 [CCCV CLI](scripts/joule_mj1_cccv_interval.py)。
- 数字孪生原生前推通过 `build_transition_context()` 和 `execute_native_transition()` 接通。候选动作单独传入，真实观测锚点、模拟动作历史及物理库存账本随分支保留。真实同化核对同芯、同轨迹和已执行的观测窗口。[原生前推入口](src/cccv_simulation/twin_rollout.py) · [观测校验](src/cccv_simulation/twin_observation.py)
- `TwinChargingControlEnv` 的代理前推保留真实锚点和模拟前缀，释放旧的原生引用。策略枚举使用自主预测，按照完整动作前缀及已配置的特征域过滤候选。真实在线 K20/K50 与定期 RPT 更新使用结构化观测及执行记录，历史名义回放和假设性不确定度各有独立模式。[控制入口](src/cccv_simulation/early_rul_control.py)
- 动作支持域按已执行的完整前缀核验。未知动作会拒绝，前缀零样本或缺计数时要求保守回退，缺少回退校准器时拒绝预测。[退化预测与轨迹评分](src/identification_7d/action_conditioned_degradation.py)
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
- **Issue #33** 工程验证覆盖开发芯 `cell_8` 的 M→H 两个百圈、两模式模拟 RPT200/300 和 RPT200 原生检查点重载。按芯分组的候选模型评价使用 dev57。早期寿命结果限定于 500 圈观测窗口，充电策略排序来自模拟。[阶段验收索引](results/CCCV/README.md#issue-33-数字孪生阶段证据)

[当前任务](Workthrough.md) · [成果与验证](Achieve.md) · [模型与归档索引](model/README.md) · [CCCV 结果索引](results/CCCV/README.md) · [配置规范](configs/AGENTS.md)
