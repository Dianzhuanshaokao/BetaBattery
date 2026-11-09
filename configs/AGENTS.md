# configs/ 配置合同目录

本目录只放运行合同，不放结果、日志或一次性脚本。11D 与 7D 各有四个顶层标准入口：仿真、先验、后验、闭环验证。配置不使用 SHA 绑定、审批字段或预算放行门；科学参数、路径和必要的物理检查保留。

## 1. 目录结构

| 目录 | 职责 | 规则 |
| --- | --- | --- |
| `configs/` 顶层 | 11D/7D 各四个标准入口 | 标准 CLI 使用这些路径；科学参数变更须有相应记录 |
| `configs/internal/` | 标准入口需要的共享子合同 | 只保留当前运行链依赖的先验边际、RPT 方法、固定初态和边界条件等 |
| `configs/template/` | 探针、历史输入及 Stage B–F 后续骨架配置 | 当前 11D/7D 标准 CLI 不引用；保留有后续骨架依赖或唯一复现价值的文件 |

## 2. 有效合同（8 个）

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

## 3. 标准运行链依赖

标准链的跨文件输入为：

- 11D 固定 MJ1 几何、材料与 OCP 由 `cell_specs/lg_mj1_spec.py` 提供；作者 box 基线 `internal/sbi_0p1c.json` 与当前联合物理 prior `sbi_0p1c_prior.json` 是不同定义，不能合并或相互覆盖。
- 11D 整电芯 57/12/12 划分由 `internal/sbi_0p1c_real_split.json` 唯一定义，真实曲线辨识的 run 参数在 `internal/sbi_0p1c_real_identification.json`。
- 7D 三角 prior 的范围、众数和参数顺序由 `internal/joule_mj1_7d_prior_margins.json` 唯一定义；`joule_mj1_7d_prior.json` 只指向该块，不重复数值。
- 区间 pilot/campaign 使用 `internal/joule_mj1_7d_plating_scale_0p00001.json` 中登记的显式隐藏态与 solver 基础设置、`internal/joule_mj1_7d_wetted_domain_pilot.json` 中的边界假设/容差，以及 `internal/joule_mj1_rpt_protocol.json` 中的名义 RPT 方法。
- 区间 RPT Fresh 参考电压从 `data/LG_MJ1/raw/relaxation data/F/RAW CSV/F_<cell>.csv` 首行读取并记录来源行/列。cell-1 旧观测比较还使用 `data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json`；该manifest与raw来源不是配置副本，不在本目录清理。
- Stage B–F 尚未验收的配置入口 `degradation_config.json`、`rl_lifecycle_config.json` 及其后续模板保留，不属于当前 11D/7D 标准闭包。

旧模块可通过 `src/project_paths.resolve_config_path` 解析历史配置名。新代码和标准 CLI 应直接引用实际存在的标准路径；旧路径兼容映射只为既有 artifact/provenance 使用，不新增依赖。

## 4. `configs/template/`

放以下三类，且只能被 `scripts/template/`、`tests/template/`、`slurm/template/` 或历史复现脚本引用：

1. 一次性探针：plating seed/scale、solver precision/scale、boundary precision、cycle diagnostic、dryout、wetting、response、coupled/continued、spatial average regression、accessible loss regression。
2. 已结束的历史运行合同。
3. legacy/Stage B-F 旧配置：`calibration_spec`、`rl_config`、`route_a_gate2b_eol_6000`、`rpt_long`、`rpt_short`、`posterior_sampling_config`。

template 配置仅在没有活跃消费者、不是唯一历史复现输入且不服务于保留的 Stage B–F 骨架时才可归档或删除；恢复方式见 `Achieve.md` 或 Git 历史。

## 5. 命名与变更规则

- 有效合同命名：`<domain>_<responsibility>.json`，例如 `joule_mj1_7d_prior.json`；禁止日期/时间戳、`new`、`final`、`tmp`、`v2` 后缀。
- 领域固定为 `sbi_0p1c` 与 `joule_mj1_7d`；职责固定为 `simulation`、`prior`、`posterior`、`closed_loop`。
- 新增有效合同前先确认它不能归入已有四类；否则只更新对应文件。
- active 代码只能引用顶层有效合同或 `configs/internal/` 块；不得引用 `configs/template/`。
- 修改顶层合同的科学字段须在变更说明和结果 README 中记录，并同步 `README.md`、`Achieve.md` 与相关结果索引。

## 6. 历史

失败运行和退役配置的逐项清单在 `Achieve.md` 与 `results/README.md`；本文件不复制运行历史。
