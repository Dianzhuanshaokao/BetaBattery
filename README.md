# AlphaLIB（BetaBattery）

面向 JOULE LG INR18650-MJ1、25 °C 数据的 **相邻 RPT 区间 7D 参数辨识**。当前开发单位是每个 cell 的每个相邻 RPT 区间。

## 开发主线

1. 取起点 RPT 的 11D SBI 等效状态和区间协议 M/D/H。11D 无参数真值，只作初态及端点特征。
2. 从该初态用 7D 候选按区间协议跑 100 圈，到终点 RPT。
3. 训练通用条件模型：输入端点 Q–V、容量、11D 特征与协议参数，输出该区间 7D。协议后续可替换为多阶段恒流充电。
4. 从同一起点 11D 状态按该区间协议前向 100 圈，比较终点完整 CC-CV Q–V 与容量。全部 cell/区间完成并逐项通过才算完成，失败及缺测单列。

数据入口为 `data/LG_MJ1/`。现有 11D 闭环覆盖 401 条已编码 RPT 曲线，为区间初态提供已存 posterior summary。真实曲线没有 11D/7D 参数真值；曲线误差通过不证明参数唯一或正确。VITO 数据/历史结果保留作后线证据。

开发限制：**禁止强绑定、SHA、门禁以及过度防御性的开发和验证行为**。当前用普通参数与明确路径连接流程，保留必要的求解、有限性、物理状态和协议完成检查。历史审批/哈希描述不作为当前开发要求。

## 实施状态

| 功能 | 状态 | 入口与说明 |
| --- | --- | --- |
| Joule Q–V 编码与 11D SBI | experimental | [11D 结果索引](results/11D/README.md)；401 条描述性闭环，无参数真值 |
| 逐 cell/RPT 的 11D 初态读取 | implemented | `src/degradation/joule_mj1_7d_fixed_parameters.py::load_cell_rpt_11d_draw`；使用 posterior mean，未传播 11D 不确定性 |
| 参数化 M/D/H 循环、RPT 与 trajectory | experimental | `src/degradation/joule_mj1_protocol.py`、`joule_mj1_rpt.py::run_nominal_rpt`、`joule_mj1_trajectory.py::run_nominal_trajectory`；兼容旧 cell-1 入口 |
| 独立 100 圈区间候选 | experimental | `src/calibration/joule_mj1_7d_simulator.py::simulate_interval_candidate`；每个候选从本 cell/起点 SBI 状态组装 |
| 非 cell-1 D 区间 pilot | experimental | [区间 pilot](results/7D/interval_pilot/README.md)；cell 2 RPT400→500 已完成100圈与终点RPT；容量判据未通过。Fresh F_2 参考，7D 注册 prior 众数技术控制 |
| 区间条件数据与共享 7D 模型接口 | experimental | [`joule_mj1_7d_interval_model.py`](src/calibration/joule_mj1_7d_interval_model.py)、[train](scripts/joule_mj1_7d_interval_train.py)/[infer](scripts/joule_mj1_7d_interval_infer.py)；corrected interval artifact 已训练2540行（dev/val/test=1805/359/376），best epoch 8；权重见[`model/7D`](model/7D/joule_mj1_7d_interval_model_corrected/estimator_state.pt)，模型无参数真值 |
| 全部 cell/相邻区间验证 | experimental | [query/selection入口](scripts/joule_mj1_7d_interval_closed_loop.py)、[验证器](src/calibration/joule_mj1_7d_interval_validation.py)和[CLI](scripts/joule_mj1_7d_interval_validate.py)按显式expected keys逐项比较；corrected summary保留324 expected/4 excluded，320 ready中317 completed、293通过、24终点Q–V超30mV、3执行失败。Q–V/容量开发阈值为30mV/10%；原1%历史结果保留，4 excluded仍计入范围 |
| corrected 7D 闭环可视化 | experimental | [结果与3 PNG/PDF](results/7D/interval_posterior/formal_seed7_corrected/README.md)、[绘图CLI](scripts/joule_mj1_7d_interval_visualize.py)；读取已保存summary、11D replay和candidate Q–V，不运行P2D |
| 历史 cell-1 GP/MCMC 与候选链 | experimental | [7D 历史结果](results/README.md)；宽 prior 下 LAM 仍不可辨识，文献窄 prior 结果为 prior-limited |
| Stage B–F / 控制 / RUL | defined_not_implemented | 保留后续入口；不在当前区间 pilot 范围 |
| VITO 旧生产线 | legacy | [VITO 数据规范](data/VITO_MJ1/AGENTS.md) |

7D 固定机理参数、隐态与储液池仍包含显式迁移假设。当前 pilot 复用现有 DFN、空间平均修正、IDAKLU 容差和物质体积孔隙率；不从 11D 声称完整恢复电化学历史。起点只执行 SBI 放电初态之后的条件 RPT 尾段，终点执行完整名义 RPT。

## 目录

| 目录 | 用途 |
| --- | --- |
| `src/`、`scripts/` | 可复用计算与 CLI |
| `configs/` | 11D/7D 的 simulation、prior、posterior、closed_loop 合同；共享块在 `internal/` |
| `data/LG_MJ1/` | 原始来源与标准 Q–V 观测；原始文件只读 |
| `results/11D/` | 11D 仿真、posterior 与闭环证据 |
| `results/7D/interval_pilot/` | 区间开发 pilot 输入、逐圈/逐批轨迹、误差和失败记录 |
| `results/7D/interval_posterior/formal_seed7_corrected/` | corrected interval posterior P2D summary、诊断README与闭环图 |
| `results/7D/`、`results/legacy/` | 7D 运行与历史证据 |
| `model/11D/`、`model/7D/` | 模型权重，见 [model/README.md](model/README.md) |
| `tests/`、`slurm/`、`slurm_logs/` | 回归、集群提交与日志 |
| `scratch/`、各 `template/` | 临时产物与隔离旧尝试，不作为新区间运行依赖 |
| `docs/` | 项目相关文献 |

新运行用 Slurm job ID 或稳定语义名区分，不在路径中加入日期/时间戳。每个运行保留一份索引及必要证据；不复制 raw 或模型权重。

## 环境与用法

使用 `pp` 环境，从项目根目录运行，设置 `PYTHONPATH=src:.`。依赖和 pytest 配置见 [pyproject.toml](pyproject.toml)。耗时 DFN 在 `CPUcompute` 执行，GPU 训练在 `GPUcompute` 执行。输入/结果根由 `--data-root`、`--results-root` 或 `BETABATTERY_DATA_DIR`、`BETABATTERY_RESULTS_DIR` 指定，默认 `data/`、`results/`。

区间配置位于 `configs/joule_mj1_7d_simulation.json` 的 `interval_pilot`。更换 cell/区间时同步设置 `cell_id`、`start_rpt_cycle`、`end_rpt_cycle` 和该 cell 的 `protocol_history`。

```bash
mkdir -p slurm_logs
sbatch slurm/joule_mj1_7d_interval_pilot.sbatch
```

该入口保存 `inputs.json`、逐步 JSON/NPZ、`progress.json`、`summary.json` 与失败诊断。终点指标使用完整 CC-CV 曲线；开发阶段比较阈值为 30 mV 与容量相对误差 10%；原有1%历史结果保留。

用已保存的 corrected run 数据生成闭环图，不会启动仿真、训练或 posterior sampling：

```bash
python scripts/joule_mj1_7d_interval_visualize.py --overwrite
```

默认读取 `formal_seed7_corrected` summary、source-matched 11D replay、candidate Q–V与 observations；4个输出写在该 run 目录。已有4图时命令需要 `--overwrite`。

## 文档索引

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 工程规范 | 当前路线、数据/物理边界、开发与 HPC 规则 | [AGENTS.md](AGENTS.md) |
| 区间 pilot | 当前区间入口与实际运行记录 | [results/7D/interval_pilot/README.md](results/7D/interval_pilot/README.md) |
| corrected 区间闭环与图表 | 首批全范围summary、限制及可视化 | [results/7D/interval_posterior/formal_seed7_corrected/README.md](results/7D/interval_posterior/formal_seed7_corrected/README.md) |
| 结果索引 | 11D/7D 运行与历史限制 | [results/README.md](results/README.md) |
| 11D 结果 | SBI 与标准初态来源 | [results/11D/README.md](results/11D/README.md) |
| 配置规范 | 配置职责 | [configs/AGENTS.md](configs/AGENTS.md) |
| 校准规范 | 7D 区间和 SBI 实现边界 | [src/calibration/AGENTS.md](src/calibration/AGENTS.md) |
| 退化规范 | DFN/RPT/trajectory 实现边界 | [src/degradation/AGENTS.md](src/degradation/AGENTS.md) |
| 标准观测 | Q–V 来源、编码与维护 | [data/LG_MJ1/observations/README.md](data/LG_MJ1/observations/README.md) |
| 工作记录 | 目标、阶段、进展和未决项 | [Workthrough.md](Workthrough.md) |
| 成果记录 | 交付物、验证与历史 | [Achieve.md](Achieve.md) |


## 当前并行开发

实现与测试由GPT-6-Luna / max在三个独立worktree执行，主会话负责信息中转和决策；[本地执行索引](.claude/worktrees/README.md)是本机工作区入口，不随clone提供。corrected首批链路已完成：2560个候选task由2550个array任务、3个代表单任务与7个同源既有候选组成；模型训练产出2540行artifact，后验验证对320个ready区间各用draw_index=0前向。结果为317 completed（293通过、24终点Q–V超限、3执行失败）及4 excluded；4 excluded仍在324 expected内，全范围尚未逐项通过。所有曲线仅为开发判据证据，不提供7D参数真值。


## Shared 11D/7D standard-cleanup worktree

This ignored local worktree is a snapshot of the main-root source/config state for the 11D/7D standard-call cleanup. It preserves the confirmed 11D and 7D scientific contracts and the Stage B–F skeleton. Do not copy data, model weights, results, logs, caches, or other worktrees here. Source owner scope: `src/`, `scripts/`, `slurm/`, `tests/`, `src/calibration/AGENTS.md`, and `src/degradation/AGENTS.md`. Configuration files belong to the configuration owner; results documentation belongs to the results owner. Synchronize only explicitly owned paths to the main root.
