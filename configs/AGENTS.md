# configs/ 配置合同目录

本目录只放运行合同，不放结果、日志或一次性脚本。11D 与 7D 各有四个顶层标准入口：仿真、先验、后验、闭环验证；MSCC 保留固定六圈验证和 cell 1 / RPT200 连续研究配置。配置不使用 SHA 绑定、审批字段或预算放行门；科学参数、路径和必要的物理检查保留。

## 1. 目录结构

| 目录 | 职责 | 规则 |
| --- | --- | --- |
| `configs/` 顶层 | 11D/7D 各四个标准入口及 MSCC 固定运行合同 | 标准 CLI 使用这些路径；科学参数变更须有相应记录 |
| `configs/internal/` | 标准入口需要的共享子合同 | 只保留当前运行链依赖的先验边际、RPT 方法、固定初态和边界条件等 |
| `configs/template/` | 已清理（2026-11-16） | 原探针与历史回归模板及配套 `scripts/tests/slurm/src/template/` 已移除；追溯见 Git 历史 |

## 2. 11D/7D 标准合同（8 个）

### 11D（SBI_0.1C）

| 文件 | 职责 |
| --- | --- |
| `sbi_0p1c_simulation.json` | DFN 仿真、候选/分片与 solver |
| `sbi_0p1c_prior.json` | 11D 先验、观测/表示、初态与协议 |
| `sbi_0p1c_posterior.json` | SNPE/NSF 训练与 posterior 输出 |
| `sbi_0p1c_closed_loop.json` | 真实曲线辨识与 401 条闭环验证 |

### 7D（逐 cell / 相邻 RPT 区间）

| 文件 | 职责 |
| --- | --- |
| `joule_mj1_7d_simulation.json` | DFN 前向、IDAKLU solver、RPT 协议与 `interval_pilot` 的 cell/起终点/协议参数 |
| `joule_mj1_7d_prior.json` | 注册的 7D 参数先验；数值定义见 `internal/joule_mj1_7d_prior_margins.json` |
| `joule_mj1_7d_posterior.json` | 共享相邻区间 SNPE-C/NSF `interval_model` 配方 |
| `joule_mj1_7d_closed_loop.json` | 全部预期相邻区间的 `interval_validation` 开发阈值与范围 |

`interval_model` 使用 dataset `interval_index.json` 中的动态特征轴。`interval_validation` 对完整 CC-CV 终点使用 Q–V RMSE ≤30 mV、容量相对误差 ≤10%；起点偏差和区间容量变化量只作诊断。完整范围为 81×4=324 个 expected keys；ready/excluded 是输入状态，不等于候选前向已完成。逐作业状态与证据见 `results/README.md` 和相应运行索引。

Stage B–F 的 `degradation_config.json`、`rl_lifecycle_config.json` 保留为 `defined_not_implemented` 入口，不属于 11D/7D 的四合同规则。

### MSCC 固定验证配置

| 文件 | 职责 |
| --- | --- |
| `joule_mj1_mscc.json` | cell 1 / RPT100 的固定两动作六循环真实 P2D 验证；使用一次共享准备态、最小 Gymnasium 环境和禁用的零 reward |
| `joule_mj1_mscc_cell1_rpt200.json` | 从 cell 1 / RPT200 11D posterior mean 和 RPT100→RPT200 7D posterior log10 mean 连续运行单动作研究；循环数由配置指定正整数，当前合同为1000圈 |
| `joule_mj1_endpoint_interval_candidate.json` | cell 1 100→200 区间 7D `interval_posterior_mean` 示例候选规格（`candidate_id=9000`），供端点连续运行/数据集/验证脚手架默认引用 |
| `joule_mj1_endpoint_long_run.json` | 从 `cell 1 / RPT200` 端点检查点触发多圈 MSCC 连续运行的研究配置（与 `scripts/joule_mj1_endpoint_long_run.py` 配对） |

该合同与 11D/7D 标准仿真、先验、后验、闭环配置分别维护。`source.initial_state` 通过 `data-root` 的 observation records 与 `results-root/11D/closed_loop/posterior_summary.npz` 选择 cell 1 / RPT100 的 11D posterior mean。cell 1 在 RPT100 之前没有 BOL 或更早的完整 Q–V，不存在终于 RPT100 的相邻区间，因此 `source.degradation` 使用已登记三角先验的众数，角色为 `explicit_prior_draw`，不加载 RPT100→RPT200 的区间后验。11D 与 7D 仍须同属 Joule cell 1 / RPT100 的起点身份，不依据结果拟合残差选择参数。

`source.hidden_state_hypotheses` 只显式引用现有 7D 隐态/储液池和 wetted boundary 假设；`source.li2025_source_audit_path` 与 `source.solver.transfer_audit_path` 从显式 `results-root` 读取固定参数来源记录，`source.solver` 继续引用当前 IDAKLU 设置。它们不另立 prior 或改变求解器/本构。`protocol` 记录额定容量、准备、MSCC 边界、倍率范围、尾段 CC–CV 和返回放电；`validation` 固定一份准备态、动作 `[1,1,1,1]` 与 `[1.5,1,0.75,0.5]`，各运行三圈，失败不重试/替换。

标准入口为 `scripts/joule_mj1_mscc.py` 与 `slurm/joule_mj1_mscc.sbatch`。数据和结果目录由 `--data-root`、`--results-root`、`--output-dir` 显式给出；配置内的项目相对隐藏态/solver 路径相对于代码根解析。新运行目录拒绝覆盖，包含一次准备、逐 branch/cycle 原始轨迹及失败 traceback。

RPT200 配置把七个 `theta_log10`、`posterior_sample_count` 和 `posterior_seed` 显式保存在配置中，运行时直接使用 theta 向量；样本数和 seed 只记录来源，不作为运行门。运行时不采样后验、不训练，也不要求读取历史运行目录。`cycles` 必须是正整数；每次运行只做一次准备态和一个 `[1.5,1,0.75,0.5]` branch，失败即停止，跨圈原生状态连续。配置中的 `purpose` 使用稳定研究名，同时兼容原 `cell1_rpt200_mscc_100cycles` 元数据。入口仍为 `scripts/joule_mj1_mscc.py`，CPU执行文件为 `slurm/joule_mj1_mscc_cell1_rpt200.sbatch`。

### 共享跨cell终点SBI合同

[joule_mj1_endpoint_sbi_shared.json](joule_mj1_endpoint_sbi_shared.json)是共享终点条件模型的专用合同，引用既有11D prior、NSF/training recipe和固定MJ1物理定义，不复制权威参数值。它定义本次同RPT200满充相位、完整原生微分物理状态/固定7D/参考/边界条件、训练cell等权缩放、整cell合成分组与固定尝试/更新次数。cell roster和每cell 7D spec以该配置为准；source checkpoint与pool数据根由普通显式路径传入，不绑定历史作业或源码hash。

2000指optimizer updates而不是2000次遍历所有train rows；共享trainer须精确计数，保留原Adam/loss/batch/clip，条件变换仅fit训练cell。配置存在不代表训练/泛化完成；实际产物与验证见[成果](../Achieve.md)及[MSCC索引](../results/MSCC/README.md)。

### Joule老化与RPT语义

来自Joule DOI `10.1016/j.joule.2026.102343` Methods/S13/S19，25°C、3.5Ah；名义协议不等于连续实测波形。

- M/D/H首段分别为0.5C→3.8V、2C→3.9V、2C→4.0V，CV至0.1C；再0.5C→4.2V/CV至0.05C；1C放电至2.5V/CV至0.1C，每100圈RPT。1C首段仅属原九种筛选设计，非81颗的协议代码；cell1历史DMMMM。
- RPT依S13按0.1C、0.5C分模式整段执行：各模式先40–80% SOC、步长2.5%的17点，Rest1分别10/30min、2C放电脉冲10s、Rest2 20min；随后该模式满充/满放，0.1C模式CV截止0.05C、0.5C模式0.2C。不改成每SOC交替两倍率。
- Fresh首行电压作CC截止代理，实际SOC为响应；通常两mode共144步，区间起点执行剩余74步且标注未执行前缀。代理资格见`internal/joule_mj1_rpt_protocol.json`，不擅自升级source_matched或停止/取样事件资格。单批或0.1C容量观测不等于整场RPT完成，整场完成才续M。
- 已发表数据温度25°C；10/40°C补测沿用协议，但不称论文已发表数据。放电前额外静置及Q=0事件未知，不补造。

## 3. 标准运行链依赖

标准链的跨文件输入为：

- 11D 固定 MJ1 几何、材料与 OCP 由 `cell_specs/lg_mj1_spec.py` 提供；作者 box 基线 `internal/sbi_0p1c.json` 与当前联合物理 prior `sbi_0p1c_prior.json` 是不同定义，不能合并或相互覆盖。
- 11D 整电芯 57/12/12 划分由 `internal/sbi_0p1c_real_split.json` 唯一定义，真实曲线辨识的 run 参数在 `internal/sbi_0p1c_real_identification.json`。
- 7D 三角 prior 的范围、众数和参数顺序由 `internal/joule_mj1_7d_prior_margins.json` 唯一定义；`joule_mj1_7d_prior.json` 只指向该块，不重复数值。
- 区间 pilot/campaign 使用 `internal/joule_mj1_7d_plating_scale_0p00001.json` 中登记的显式隐藏态与 solver 基础设置、`internal/joule_mj1_7d_wetted_domain_pilot.json` 中的边界假设/容差，以及 `internal/joule_mj1_rpt_protocol.json` 中的名义 RPT 方法。
- 区间 RPT Fresh 参考电压从 `data/LG_MJ1/raw/relaxation data/F/RAW CSV/F_<cell>.csv` 首行读取并记录来源行/列。cell-1 旧观测比较还使用 `data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json`；该manifest与raw来源不是配置副本，不在本目录清理。
- Stage B–F 尚未验收的配置入口 `degradation_config.json`、`rl_lifecycle_config.json` 保留于顶层 `configs/`，不属于当前 11D/7D 标准闭包。

旧模块可通过 [project_paths.py](../src/project_paths.py) 中的 `resolve_config_path` 解析历史配置名。新代码和标准 CLI 应直接引用实际存在的标准路径；旧路径兼容映射只为既有 artifact/provenance 使用，不新增依赖。遗留无引用的 `slurm/sbi_0p1c_dfn_pilot.sbatch` 已按阶段四授权清理（`scripts/run_sbi_0p1c_dfn_pilot.py` 保留并由 CLI 测试覆盖）。

## 4. `configs/template/` 清理与恢复

经依赖核查确认零活跃消费者后，`configs/template/` 先清理 16 个旧探针/旧阶段 JSON，继而于 2026-11-16 随 `scripts/template/`、`tests/template/`、`slurm/template/`、`src/template/` 一并清空移除（历史 8 个复现配置：6 个 `joule_mj1_7d_*.json` 与 `sbi_0p1c_joint_validation.json`、`posterior_sampling_config.json`）。若需追溯或恢复历史探针模板，请在提交前对应父提交执行 `git checkout <parent> -- configs/template/`。

## 5. 命名与变更规则

- 有效合同命名：`<domain>_<responsibility>.json`，例如 `joule_mj1_7d_prior.json`；禁止日期/时间戳、`new`、`final`、`tmp`、`v2` 后缀。
- 11D/7D 标准领域固定为 `sbi_0p1c` 与 `joule_mj1_7d`；职责固定为 `simulation`、`prior`、`posterior`、`closed_loop`。MSCC 仅有上述固定验证合同 `joule_mj1_mscc.json`，不据此扩展通用运行矩阵。
- 新增有效合同前先确认它不能归入已有四类；否则只更新对应文件。
- active 代码只能引用顶层有效合同或 `configs/internal/` 块；不得引用 `configs/template/`。
- 修改顶层合同的科学字段须在变更说明和结果 README 中记录，并同步 `README.md`、`Achieve.md` 与相关结果索引。

## 6. 历史

失败运行和退役配置的逐项清单在 `Achieve.md` 与 `results/README.md`；本文件不复制运行历史。
