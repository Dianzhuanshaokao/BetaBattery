# 完成记录

## 任务：使 BetaBattery 项目文档符合全局 AGENTS.md

**状态：** 已完成。

**范围：** 仅修改文档。交付物包括根目录 `README.md`、`AGENTS.md`、本任务记录，以及经确认存在断链的保留历史 Markdown。科学选择、代码、配置和实验数据不在范围内。

### 交付内容

- 修正 README 中过时的交接说明；旧文称 50,000 次模拟和训练尚未开始。当前概览总结了已完成的全曲线闭环，并将逐作业记录链接至结果索引，同时保留了不能据此验收模型的限制。
- 在根 README 和 AGENTS 中添加“文档 / 用途 / 链接”索引，指向当前项目/结果规范和配对任务记录。
- 在根 AGENTS §6.5 登记 2026-10-14 结果清理；被删除路径、数量、字节数、保留证据和旧 Stage B–F 输出依赖情况详列于本文件。
- 修正保留的 VITO 收尾记录：说明其引用的历史 OCP 报告未保留，不再链接至不存在的文件。

### 初次调整的验证

- 初次文档调整时检查了 scratch 快照之外的项目 Markdown 链接，并运行 `git diff --check`。
- 因修改仅涉及文档，未运行测试。
- VITO 收尾文件是保留的历史说明；未修改结果数据。

## 从根 AGENTS.md 移出的项目历史记录

### 2026-10-13 Joule 实现退役记录

- **第一轮，提交 `e4375ad`：** 通过检查测试套件之外的消费者，退役了 6 个校准/Oxford 模块及其 6 个测试（21 项测试）。
- **第二轮，提交 `dd8e952`：** 删除了 203 个受跟踪文件：46 个 scripts、14 个 Slurm 文件、74 个 `src/` 文件和 69 个测试。删除的 `src/` 文件包括校准模块（17）、退化模块（20）、数据摄取模块（11）、RL（6）、RUL 预测模块（4）、转移模型（4）、控制/评估/生命周期/孪生模块（各 3），以及包级 AGENTS 文件和 `__init__.py`。69 个测试覆盖旧 MJ1 识别（16）、VITO（14）、旧闭环行为（37），另含 `conftest.py` 和 VITO fixture。
- **按用户要求恢复：** 恢复了 `src/rl/` 和 `src/degradation/` 中的 26 个文件，随后恢复 20 个传递依赖：`src/lifecycle/{contracts,__init__,AGENTS.md}`、`src/control/{safety,__init__,AGENTS.md}`、`src/twin/{posterior,__init__,AGENTS.md}`、`src/transition_model/{model,deep_ensemble,__init__,AGENTS.md}`、`src/rul_prediction/{features,models,__init__,AGENTS.md}`、`src/data_ingestion/{mj1_ocp_source_audit.py,__init__.py}` 和 `scripts/plot_rl_training_curves.py`；导入冒烟检查发现 `vito_manifest` 的旧导出后，又恢复了一个仅依赖 Python 标准库的数据摄取依赖。恢复的 47 个文件属于未验证的 Stage B–F 脚手架，没有回归测试或 Joule 证据。恢复的源模块导入冒烟检查通过；剩余导入断链仅在 `scratch/` 隔离目录中。
- **净删除：** 162 个受跟踪文件，以及未跟踪的 `data/experimental_summary_sample.csv` 和 `data/experimental_traces_sample.csv`。两个 CSV 是虚构的加噪示例，不含实测电芯数据，也无法从 Git 恢复。退役生产者包括旧校准/VITO 摄取、`src/evaluation/`、46 个 scripts、14 个 Slurm 文件、69 个测试，以及以下 6 个数据处理脚本：`data/VITO_MJ1/process_vito_4tu.py`、`data/Oxford_Kokam/download_oxford_kokam.py`、`data/LG_M50T/{download,process}_lg_m50.py`、`data/Pouches/process_pouches.py` 和 `data/XJTU/process_xjtu.py`。raw 数据及 `data/LG_MJ1/process_lg_mj1.py` 均保留。
- **恢复方式：** 第二轮前的状态对应提交 `e4375ad`；可用 `git checkout e4375ad -- <path group>` 恢复受跟踪路径，必要时手动重建包级 `__init__.py`。独立配置清理删除的 3 个 JSON 配置和 2 个非主线 cell spec 记录于 `configs/AGENTS.md` §3.4。第二轮删除后及骨架恢复后的历史测试套件均为 265 项通过；这是历史记录，不代表本次文档调整运行过测试。

### 2026-10-14 结果清理

用户选定范围并完成只读清单后，删除了以下 7 个旧 Stage B–F/Pouches 结果根目录；这些目录内无 Git 跟踪文件或符号链接。

| 删除路径 | 文件数 | 字节数 | 用途 |
| --- | ---: | ---: | --- |
| `results/evaluation/` | 7 | 6,279,845 | 旧评估图表和报告 |
| `results/rl_training/` | 6 | 4,104,187 | 旧 RL 训练输出 |
| `results/rul_prediction/` | 4 | 12,722,438 | 旧 RUL 输出 |
| `results/sbi_Pouches/` | 1,951 | 35,395,826 | 非主线 Pouches SBI 输出 |
| `results/surrogate_calibration/` | 10 | 1,745,846 | 旧 surrogate 校准输出 |
| `results/transition_data/` | 30 | 399,819,037 | 旧转移数据集 |
| `results/transition_model/` | 5 | 3,813,484 | 旧转移模型输出 |

合计删除 2,013 个文件、463,880,663 字节。完整 `results/SBI_0.1C/` 均予保留，包括 149,848 个模拟 shards、合并训练集、权重及全部评估/闭环证据。`results/joule_mj1/`、`results/vito_mj1/`、`results/sbi_lg_mj1/`、`results/degradation_calibration/`、`results/degradation_priors/` 和根目录 OCP 检查文本也予保留。旧 Stage B–F 骨架中仍有部分默认输出路径指向已删除结果；今后使用前须重新生成对应输入/输出。

## 后续任务：使根 AGENTS.md 和 README.md 的职责符合全局要求

**状态：** 已完成。

根 AGENT 现在包含项目合同和开发/HPC 规则，不再逐作业记载运行时间线。README 现在包含项目概览、实施状态、目录结构、环境/用法和结构化文档链接。退役和清理历史保存在本文件，运行细节保存在结果索引。

### 后续交付

- 调整根 `AGENTS.md` §1 和 §3.3，保留项目边界与长期有效约束，移出详细作业时间线；将删除/恢复历史收敛为当前实现状态并链接至本记录。
- 将根 README 中重复的参数表和长篇运行过程改为项目概览、分类状态表、实际顶层目录图、环境/用法示例以及“文档 / 用途 / 链接”索引。科学数值和详细运行指标留在项目合同及 SBI 结果索引。
- 更正退役清单：`process_oxford_kokam.py` 不属于第二轮删除的 6 个数据处理脚本；删除的 Oxford 脚本是 `download_oxford_kokam.py`。

### 后续验证

- 在 50 份项目 Markdown 中检查 144 个相对链接和锚点；排除 `.git`、`.superpowers`、`scratch`、旧环境和缓存目录后，未发现断链或缺失锚点。
- `git diff --check` 通过。
- 未运行测试；该阶段仅修改文档。最终修改范围仅涉及根文档、本任务记录和保留的 VITO 收尾说明；未修改源代码、配置、raw 数据或结果数组。

## 任务：将项目 Markdown 叙述统一为中文

**状态：** 已完成。

**范围：** 项目范围内的 50 份 Markdown。把说明性正文、标题、表格说明和索引文字改为中文；保留代码、命令、API 和配置键、公式与科学符号、固定机器字段、正式名称和约定状态枚举。流程图语法和节点框架可使用英文。排除 `.git`、`.superpowers`、`scratch`、本机环境和缓存目录；不修改源代码、科学配置、科学数据或图片。若翻译已发布且含 Markdown 哈希的结果报告，仅同步相应完整性元数据。

### 完成内容

- 清点了 50 份项目 Markdown，将说明性正文、标题、表格表头和文档索引统一为中文；代码/命令、API 与配置键、数学公式、正式名称、机器字段和约定状态值保持原样。项目目录未发现流程图。
- 覆盖根文档、配置/数据/模块规范、SBI 结果索引、旧流程审计，以及被保留的 SBI、Joule、VITO 结果报告。对已发布报告仅翻译叙述文字，没有改动任何参数、数值、实验/模拟数组或图像。
- 对绑定报告 Markdown 的 manifest 和 verification 记录同步更新了报告 SHA-256 与字节数；split 清单改变后也更新了其校验记录。另更新观测误差历史提案在校验文件中的 SHA-256/字节统计。

### 验证

- 检查 50 份项目 Markdown 中的 146 个本地相对链接和锚点，未发现断链；README 必需章节齐全。
- 全量核对结果 JSON 中引用的 Markdown 哈希/字节记录，未发现不匹配；`git diff --check` 通过。
- 未运行测试，因为本任务只修改了 Markdown 叙述和对应的完整性元数据。源代码、科学配置、源数据、数值结果和图片均未改动。


## 2026-10-14 文档发布前核对与下一阶段规划

- 核对当前 `master` 与远端 `origin/master` 在提交前一致（`8b475bd`），本次发布范围为已跟踪文档及根 Workthrough/Achieve。忽略规则保护的本地报告、校验元数据和大数组不自动加入 Git。
- 已制定下一阶段顺序：#10 指标语义/兼容方案 → 既有 401 曲线闭环审计 → 经确认的新物理验证方案 → Joule 五通道/7D 及后续系统设计；具体交付物与决策门见 Workthrough.md。
- 代码、已发布评价 JSON 和 Issue #10 共同支持先纠正 `contraction` 解释；本次修正文档解读，未修改指标代码、阈值、权重或模拟预算。逐行读取闭环 `metrics.csv` 并与 `summary.json` 对照，修正失败标签为 high 5 次、low 1 次。
- 文档布局检查 `python -m pytest tests/test_documentation_layout.py -q`：3 项通过（本次运行）。既有完整套件和数值实验的结果仍仅作为历史证据，不计作本次验证。
- 清除中文化任务的重复状态，按配置清单修正历史配置删除数量为 3 个 JSON 和 2 个 cell spec；265 项测试记录明确为第二轮删除后和恢复后的历史规模。

- 提交前新增规划引用后，再检查 50 份项目 Markdown 的 149 个本地链接和锚点，全部有效；工作区与暂存差异格式检查通过。
