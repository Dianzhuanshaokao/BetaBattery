# configs/ 配置合同目录

本目录只放运行合同，不放结果、日志或一次性脚本。有效合同按领域固定为 **4 个**：仿真、先验、后验、闭环验证。

## 1. 目录结构

| 目录 | 职责 | 规则 |
| --- | --- | --- |
| `configs/` 顶层 | 有效合同（每领域 4 个） | 可被 active 代码引用；修改属于科学合同变更 |
| `configs/internal/` | 被冻结数据集/工件/仿真合同 SHA 绑定的内部块 | 字节不可改；active 代码可引用；历史路径通过 `src/project_paths.resolve_config_path` 解析 |
| `configs/template/` | 探针、尝试、已关闭预算、历史/legacy 配置 | active 代码与 active 配置**禁止引用**；只允许 template 内的脚本/测试引用 |

## 2. 有效合同（8 个）

### 11D（SBI_0.1C）

| 文件 | 职责 |
| --- | --- |
| `sbi_0p1c_simulation.json` | P2D 仿真预算、候选/分片与 solver |
| `sbi_0p1c_prior.json` | 11D 先验、观测/表示、初态与协议（原 physical prior） |
| `sbi_0p1c_posterior.json` | SNPE/NSF 训练与 posterior 输出（原 training） |
| `sbi_0p1c_closed_loop.json` | 真实曲线辨识与 401 条闭环验证 |

### 7D（cell 1）

| 文件 | 职责 |
| --- | --- |
| `joule_mj1_7d_simulation.json` | DFN 前向、IDAKLU 36 选项、源码 SHA 绑定、RPT 协议入口 |
| `joule_mj1_7d_prior.json` | 7D 先验、488D 观测、串联电阻校正的顶层入口 |
| `joule_mj1_7d_posterior.json` | GP/MCMC 辨识与训练合同（原 training；字节与工件 SHA 绑定） |
| `joule_mj1_7d_closed_loop.json` | 候选批次、标定流程、后验前向/对比的顶层入口 |

Stage B–F 的 `degradation_config.json`、`rl_lifecycle_config.json` 保留为 `defined_not_implemented` 入口，不属于 11D/7D 的四合同规则。

## 3. 内部块（`configs/internal/`）

| 文件 | 绑定方 | 说明 |
| --- | --- | --- |
| `joule_mj1_7d_prior_margins.json` | frozen dataset / artifact `prior_config_sha256` | 7 维 log10 三角先验 |
| `joule_mj1_7d_observation.json` | frozen dataset / artifact `observation_contract_sha256` | 488D 差分布局 |
| `joule_mj1_7d_series_resistance.json` | 绝对 R 比较 | 12.85 mΩ 观察级串联项 |
| `joule_mj1_7d_identification.json` | 40697 反演 provenance | GP/MCMC 参数 |
| `joule_mj1_7d_candidate_campaign.json` | 40543/40614 批次 | 候选/预算/授权 |
| `joule_mj1_7d_calibration_flow.json` | 后验/SBC/P2D 流程 | flow 设置 |
| `joule_mj1_7d_plating_scale_0p00001.json` | 仿真合同 | base pilot 参数/scale |
| `joule_mj1_7d_wetted_domain_pilot.json` | 仿真合同 | 可达域/容差 |
| `joule_mj1_rpt_protocol.json` | 仿真合同 | 两 mode RPT 协议 |
| `joule_mj1_7d_rpt_derivative_context.json` | 仿真合同 | IDAKLU solver recipe |
| `sbi_0p1c.json` | 11D 历史基线 | 作者 box 基线 |
| `sbi_0p1c_real_split.json` | 闭环验证 | 57/12/12 整电芯划分 |
| `sbi_0p1c_real_identification.json` | 闭环验证 | 单条真实 RPT 反演 |
| `sbi_0p1c_physical_pilot.json` | 闭环验证 | 32 候选物理 pilot |
| `sbi_0p1c_pilot.json` | 11D 历史 | 早期 pilot |

内部块不得编辑；需要改内容时新建版本并重新冻结数据集/工件，不能就地改字节。字节绑定的 `joule_mj1_7d_posterior.json` 和内部块仍可能保留旧路径字段，运行时由 `src/project_paths.resolve_config_path` 解析到当前内部块；不要为了路径整洁改写被 SHA 绑定的字节。

## 4. `configs/template/`

放以下三类，且只能被 `scripts/template/`、`tests/template/`、`slurm/template/` 或历史复现脚本引用：

1. 一次性探针：plating seed/scale、solver precision/scale、boundary precision、cycle diagnostic、dryout、wetting、response、coupled/continued、spatial average regression、accessible loss regression。
2. 已关闭预算合同：`budget_consumed` 非空或 `execution_approved=false` 的历史运行。
3. legacy/Stage B-F 旧配置：`calibration_spec`、`rl_config`、`route_a_gate2b_eol_6000`、`rpt_long`、`rpt_short`、`posterior_sampling_config`。

template 配置可以改名/删除；恢复方式见 `Achieve.md` 或 Git 历史。

## 5. 命名与变更规则

- 有效合同命名：`<domain>_<responsibility>.json`，例如 `joule_mj1_7d_prior.json`；禁止日期/时间戳、`new`、`final`、`tmp`、`v2` 后缀。
- 领域固定为 `sbi_0p1c` 与 `joule_mj1_7d`；职责固定为 `simulation`、`prior`、`posterior`、`closed_loop`。
- 新增有效合同前先确认它不能归入已有四类；否则只更新对应文件。
- active 代码只能引用顶层有效合同或 `configs/internal/` 块；不得引用 `configs/template/`。
- 修改顶层合同的科学字段必须单独确认，并同步 `README.md`、`Achieve.md` 与相关结果索引。
- 内部块的 SHA 由 `src/project_paths.resolve_config_path` 保持历史路径可解析；不要为了改名重写被绑定的字节。

## 6. 历史

已关闭预算、失败运行和退役配置的逐项清单在 `Achieve.md` 与 `results/README.md`；本文件不复制运行历史。
