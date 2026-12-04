# configs/ 配置合同目录

本目录只放运行合同，不放结果、日志或一次性脚本。保留 11D（`SBI_0.1C`）四个标准入口、7D 先验入口、`mscc_simulation.json` 统一 MSCC 仿真配置，以及多 cell / 多 RPT 端点条件 SBI 配置。配置不使用 SHA 绑定、审批字段或预算放行门；科学参数、路径和必要的物理检查保留。

## 1. 目录结构

| 目录 | 职责 | 规则 |
| --- | --- | --- |
| `configs/` 顶层 | 11D、7D 先验、端点条件 SBI 与统一 MSCC 运行合同 | 标准 CLI 使用这些路径；科学参数变更须有相应记录 |
| `configs/internal/` | 标准入口需要的共享子合同 | 只保留先验边际、RPT 方法、11D split 与真实辨识配置 |
| `configs/template/` | 已清理（2026-11-16） | 原探针与历史回归模板及配套 `scripts/tests/slurm/src/template/` 已移除；追溯见 Git 历史 |

## 2. 标准与研究合同目录

### 11D（SBI_0.1C 快照）

| 文件 | 职责 |
| --- | --- |
| `sbi_0p1c_simulation.json` | DFN 仿真、候选/分片与 solver |
| `sbi_0p1c_prior.json` | 11D 先验、观测/表示、初态与协议 |
| `sbi_0p1c_posterior.json` | SNPE/NSF 训练与 posterior 输出 |
| `sbi_0p1c_closed_loop.json` | 真实曲线辨识与 401 条单 RPT 快照回放 |

### 7D 与统一 MSCC 合同

| 文件 | 职责 |
| --- | --- |
| [joule_mj1_7d_prior.json](joule_mj1_7d_prior.json) | 注册的 7D 参数先验；数值定义见 [joule_mj1_7d_prior_margins.json](internal/joule_mj1_7d_prior_margins.json) |
| [mscc_simulation.json](mscc_simulation.json) | 统一 MSCC 运行合同：机理初态（含 `plating_state_scale_mol_m3`）、储液池与湿润域初值/容差、IDAKLU solver、MSCC 边界/倍率范围、M/D/H → MSCC 改写映射与外部来源路径 |
| [degradation_config.json](degradation_config.json)、[rl_lifecycle_config.json](rl_lifecycle_config.json) | Stage B–F 后续控制/退化合同入口 |

统一任意 RPT MSCC 向前仿真入口为 [scripts/joule_mj1_adjacent_rpt_mscc.py](../scripts/joule_mj1_adjacent_rpt_mscc.py) 与 [slurm/joule_mj1_adjacent_rpt_mscc.sbatch](../slurm/joule_mj1_adjacent_rpt_mscc.sbatch)，支持从任意 `start_rpt >= 0` 执行 Mode A 原生检查点热加载或 Mode B 纯外部 `0.1C Q-V` 冷启动，并默认以两 mode 名义 RPT + 终点原生检查点导出收尾；历史上固定 single-cell/M/D/H 区间脚本、配置与对应测试已随仓库梳理归档至 Git 历史。

### 共享跨cell终点SBI合同

[joule_mj1_endpoint_sbi_shared.json](joule_mj1_endpoint_sbi_shared.json)与[joule_mj1_endpoint_sbi_multi_rpt.json](joule_mj1_endpoint_sbi_multi_rpt.json)是共享/多 RPT 终点条件模型的专用合同，引用既有11D prior、NSF/training recipe和固定MJ1物理定义，不复制权威参数值。它们定义同相位完整原生微分物理状态/固定7D/参考/边界条件、训练cell等权缩放、整cell合成分组与固定尝试/更新次数。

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
- 机理初态、储液池、湿润域边界假设/容差与名义 RPT 方法分别由 [mscc_simulation.json](mscc_simulation.json) 与 [internal/joule_mj1_rpt_protocol.json](internal/joule_mj1_rpt_protocol.json) 显式登记。
- 区间 RPT Fresh 参考电压从 `data/LG_MJ1/raw/relaxation data/F/RAW CSV/F_<cell>.csv` 首行读取并记录来源行/列。
- Stage B–F 尚未验收的配置入口 `degradation_config.json`、`rl_lifecycle_config.json` 保留于顶层 `configs/`。

旧模块可通过 [project_paths.py](../src/project_paths.py) 中的 `resolve_config_path` 解析历史配置名。新代码和标准 CLI 应直接引用实际存在的标准路径（统一 11D 入口已并入 `scripts/sbi_0p1c.py`）。

## 4. `configs/template/` 清理与恢复

经依赖核查确认零活跃消费者后，`configs/template/` 先清理 16 个旧探针/旧阶段 JSON，继而于 2026-11-16 随 `scripts/template/`、`tests/template/`、`slurm/template/`、`src/template/` 一并清空移除（历史 8 个复现配置：6 个 `joule_mj1_7d_*.json` 与 `sbi_0p1c_joint_validation.json`、`posterior_sampling_config.json`）。若需追溯或恢复历史探针模板，请在提交前对应父提交执行 `git checkout <parent> -- configs/template/`。

## 5. 命名与变更规则

- 有效合同命名：`<domain>_<responsibility>.json`，例如 `joule_mj1_7d_prior.json`；禁止日期/时间戳、`new`、`final`、`tmp`、`v2` 后缀。
- 11D/7D 标准领域固定为 `sbi_0p1c` 与 `joule_mj1_7d`，使用已登记的 `simulation`、`prior`、`posterior`、`closed_loop` 合同。[mscc_simulation.json](mscc_simulation.json) 保存共享 Joule P2D 运行条件与 MSCC 协议项。MSCC 使用 `load_mscc_runtime_config`；CCCV 仅通过 `load_p2d_runtime_config` 读取协议无关的求解器/湿润域配置，不导入 MSCC 运行器、动作或历史检查点查找。[Stage A 合同](../AGENTS.md#stage-a-cccv-闭环)。
- 新增有效合同前先确认它不能归入已有四类；否则只更新对应文件。
- active 代码只能引用顶层有效合同或 `configs/internal/` 块；不得引用 `configs/template/`。
- 修改顶层合同的科学字段须在变更说明和结果 README 中记录，并同步 `README.md`、`Achieve.md` 与相关结果索引。

## 6. 历史

失败运行和退役配置的逐项清单在 `Achieve.md` 与 `results/README.md`；本文件不复制运行历史。
