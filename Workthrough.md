# 工作记录

## 任务：使 BetaBattery 项目文档符合全局 AGENTS.md

### 目标与范围

调整项目概览和项目指令，使其符合当前全局协作与文档规则。保留所有科学合同、参数、数据边界和实现状态；除非是在修正已核实的状态或断链，不改变其内容。不修改源代码、科学配置或实验数据。

### 阶段

1. **审查现有文档与链接 — 已完成。** 阅读根 `AGENTS.md` 和 `README.md`，清点局部指令文件，检查过期执行状态和相对链接。
2. **调整项目文档职责 — 已完成。** 更新 README 当前状态，加入结构化文档索引，登记结果清理，并说明 VITO 历史报告未保留。
3. **验证并收尾 — 已完成。** 复核相对链接、锚点和差异；运行 `git diff --check`，并在 `Achieve.md` 记录验证范围。

### 完成标准

- README 当前状态与已完成的模拟、训练、后验评估、真实曲线识别和闭环记录一致。
- 根文档使用“文档 / 用途 / 链接”结构引用现有文件。
- 经检查的项目文档相对链接均指向现有文件；排除 scratch 中的历史检出快照。
- 科学选择以及代码、配置、数据保持不变。

## 后续任务：使根 AGENTS.md 和 README.md 的职责符合全局要求

### 目标与范围

初次调整虽补充了索引并修正状态，但文档结构仍未符合全局要求。本阶段让 `AGENTS.md` 聚焦项目合同和本地开发规则，把执行与退役历史放入 `Achieve.md` 或结果索引，并让 `README.md` 负责项目概览、目录、环境/用法和文档导航。保留科学合同及所有已核实结果。

### 阶段

1. **盘点重复和唯一内容 — 已完成。** 确认根 AGENT、README 和 SBI 结果索引各自已有的细节。
2. **按文档职责重排内容 — 已完成。** AGENTS 保留规范性合同；README 保留简明状态；历史细节按任务标题存于 Achieve 或结果索引。
3. **验证结构与链接 — 已完成。** 检查 README 必需章节、结构化索引、相对链接和锚点；50 份项目 Markdown 中检查了 144 个本地链接；`git diff --check` 通过。确认未修改科学、代码、配置或数据文件。

### 完成标准

- 根 `AGENTS.md` 包含项目范围、科学/数据合同以及开发和 HPC 规则，不充当运行时间线。
- 根 `README.md` 包含项目概览、目录结构、环境/用法、当前状态和结构化文档链接；详细科学合同链接至 AGENTS。
- 从根 AGENTS 移出的历史细节仍保存在规范结果/任务记录中，未增添未经核实的信息或改动科学参数。

## 当前任务：将项目 Markdown 文档的叙述统一为中文

### 目标与范围

把项目范围内的 Markdown 文档说明性文字改为中文，包括正文、标题、表格说明和文档索引。保留代码与命令、API 和配置键、数学/科学符号、来源正式名称、固定机器字段和约定的状态枚举；流程图语法及节点框架可保留英文。不得改变科学含义、数值、文件路径、数据和历史结论。

本轮盘点 50 份 Markdown。排除 `.git/`、`.superpowers/`、`scratch/`、本机 Python 环境和缓存目录；它们不是项目文档。源代码、配置、结果数据和图片不在翻译范围内。

### 阶段

1. **建立文档清单与术语边界 — 已完成。** 按项目规范排除本机内容并登记 50 份 Markdown；确定代码、字段、公式、状态枚举及流程图的保留规则。
2. **翻译根文档与规范文档 — 已完成。** README、AGENTS、Workthrough/Achieve、数据/配置/模块规范及 VITO 里程碑文档的标题、正文和文档索引已改为中文。
3. **翻译结果报告与历史记录 — 已完成。** 结果目录中的正文、标题和表头已改为中文，保留机器字段及技术标识；同步了受影响报告的 manifest/verification 哈希与字节数。
4. **检查并收尾 — 已完成。** 检查 50 份文档中的 146 个本地链接和锚点，均有效；README 必需章节齐全；所有结果报告哈希核验通过；`git diff --check` 通过。未运行测试（仅文档和完整性元数据变更）。

### 完成标准

- 50 份项目 Markdown 中所有说明性叙述均为中文；保留项仅限代码/数据标识、正式名称、英文枚举或约定允许的流程图框架。
- 科学事实、数值、公式、源/模拟数据、代码和科学配置均不改变；已发布报告只翻译说明文字，并按需同步完整性哈希/字节数，不改数值产物。
- 本地 Markdown 链接、锚点和文档结构检查通过；验证限制明确记录。
- `Achieve.md` 登记翻译范围、实际变更和验证结果。


## 下一阶段：401 条 Joule 闭环只读审计与物理验证提案

当前 P0 顺序为 [Issue #12](https://github.com/Dianzhuanshaokao/BetaBattery/issues/12) 的 401 条闭环只读审计，随后按 [Issue #13](https://github.com/Dianzhuanshaokao/BetaBattery/issues/13) 提交新的物理验证设计与有限预算提案。#13 只交方案，不授权计算。

[Issue #10](https://github.com/Dianzhuanshaokao/BetaBattery/issues/10) 已从 P0 移出，作为“是否以及如何改善真实 RPT Q–V 拟合效果”的非阻塞科学分支问题。真实曲线没有 11D 参数真值，因此拟合残差只能作描述性证据；后续须先说明拟合改善所回答的科学问题、与参数后验方差/正向电压误差的关系及评估代价。该分支不改变当前优先级，不授权重训 estimator、运行 DFN、重评 posterior 或新增预算。

Stage A2 与 B–F 依照 [Issue #5](https://github.com/Dianzhuanshaokao/BetaBattery/issues/5) 中的依赖继续。

## 当前任务：拆分 GitHub Issue #5 并核实 Stage A–F 进度

### 目标与范围

将 Issue #5 从覆盖 Stage A–F 的单一长任务改为路线图入口，并链接到按当前阶段及后续阶段拆分的执行 Issue。依据 GitHub 当前内容、根 `README.md`、`AGENTS.md`、`results/SBI_0.1C/README.md` 与本工作记录，明确实施状态和下一阶段 P0 事件。此任务只整理 Issue 和状态记录，不修改代码、科学配置或结果，不运行计算。

### 阶段

1. **读取现有合同与结果 — 已完成。** 核对 Issue #5/#10、README 实施状态、Stage A–F 合同、SBI 运行索引和当前工作记录。
2. **拆分执行边界 — 已完成。** #10 作为拟合改进的非阻塞科学分支；新增 #12–#13 跟踪 P0 闭环审计与物理验证方案门；新增 #14–#20 跟踪 Stage A2.1、A2.2、B、C、D、E、F。
3. **更新路线图、进度和 P0 — 已完成。** Issue #5 登记 2026-10-14 的阶段状态和依赖；#10 增加指回总任务的链接。
4. **回读验证与收尾 — 已完成。** 回读 #5、#10、#12–#20，确认均保持开放、父任务链接可见，且 #5 链接了全部执行 Issue；更新本记录和 `Achieve.md`，`git diff --check` 通过。

### 当前进度判断

- Stage A1 来源登记和 401 条观测编码已实现；物理先验、模拟、训练、posterior 描述评估和全曲线闭环已有运行产物，但仍是实验性描述证据，没有 11D 参数真值，未验收适用性或可辨识性。
- Stage A2 尚无 Joule 五通道合格 manifest 或 7D posterior。
- Stage B–F 的规范和骨架存在，但 Joule 回归测试及运行验收未完成，状态为 `defined_not_implemented`。
- 当前 P0：先只读审计 401 条闭环与逐曲线配对证据（#12），随后提交下一项有限预算物理验证提案（#13），提案不授权计算。#10 已移出 P0，作为拟合改进科学分支。

### 完成标准

- Issue #5 只负责路线图、进度、依赖和关闭条件；每个执行工作流有可点击、范围清晰的子 Issue。
- 当前进度与 README、AGENTS、SBI 结果索引一致；运行证据不被升级为科学验收结论。
- 明确未解决的用户决策和新增计算授权边界；不关闭 Issue、不提交 Slurm、不重跑已耗尽预算。

## 当前任务：生成 cell 1 的 11D posterior 参数轨迹图

### 目标与范围

按用户确认，绘制 cell 1 在 100–500 圈五个 RPT 的当前有效 11D posterior 参数变化，每个参数单独一图；点表示物理参数空间的 posterior 中位数，误差棒表示 10%–90% 区间。五个 log10 采样坐标还原为物理值并用对数纵轴，其余维度用线性纵轴。复用作业 38056 权重与 38121 的第一批 posterior draws，不重训、不运行 DFN。

### 阶段

1. **核对 cell/RPT 数据 — 已完成。** cell 1 的 100/200/300/400/500 圈五条观测均为 `encoded_not_inferred`，来源和 observation SHA 逐项登记。
2. **核对 posterior provenance 与范围 — 已完成。** 用 38056 estimator、闭环 seed 20261011 和首个 32 条条件批次重放 1,000 draws/RPT；均值和标准差与 38121 保存值的最大差分别为 `2.13e-6`、`3.72e-7`（model coordinates）。
3. **生成图表和结果索引 — 已完成。** 输出 11 张 PNG、物理单位 summary CSV、可复用 draws NPZ、metadata 和 SHA-256 manifest；为输出目录加入 README，并更新 SBI 结果索引和根 README。
4. **检查并收尾 — 已完成。** 检查 11 张图、55 行参数摘要、变换/坐标轴、15 项 manifest 哈希和文档链接；`git diff --check` 通过，完成记录见 `Achieve.md`。

### 完成标准

- 每个 RPT/参数组合由 1,000 个 region-valid posterior samples 汇总，图中中位数与区间使用物理参数值。
- `D_s_n`、`D_s_p`、`k_n`、`k_p`、`R_f` 的坐标解码与对数纵轴正确；其余参数保持线性。
- 输出能追溯到 cell 1 的五个观测文件、38056 training manifest、采样 seed、源码哈希和所有绘图文件哈希。
- 文档明确这些 11D 当前有效参数图不是 ageing 轨迹真值、参数可辨识性或模型适用性验收。

## 当前任务：将 Joule Q–V 编码观测纳入 data/LG_MJ1 并记录生成流程

### 目标与范围

按用户决定，将现有 `results/SBI_0.1C/observations/` 移至 `data/LG_MJ1/observations/` 并纳入 Git 管理。更新观测生成/读取默认路径、项目数据规范与结果索引；记录原始 Q–V CSV 来源、编码代码位置和逐阶段运行逻辑。只迁移现有 405 条记录及其 401 个编码数组，不重新编码、不修改源曲线、prior、posterior、模型权重或数值预算。

### 阶段

1. **核对来源、目录与调用点 — 已完成。** 核对 observations manifest（405 条记录、401 条编码、4 条未编码）、每条 report 的源成员/源 SHA/观测 SHA、数据目录规范、`.gitignore`、生成器和三个运行入口的默认路径。原始 CSV 来自已核验的 Joule v1.0.4 discharge 包；本项目的 `.npy` 由 `scripts/sbi_0p1c.py prepare` 经 `src/calibration/sbi_0p1c_preparation.py` 与 `encode_qv` 生成。
2. **迁移数据并调整运行默认值 — 已完成。** 将 observations 原样移到 `data/LG_MJ1/observations/`；让 `prepare` 写入该标准目录，让 split/explore、real identification 和 closed loop 从新位置读取。
3. **更新数据合同与导航 — 已完成。** 为新目录添加 README，更新 `.gitignore`、根及 LG_MJ1 数据规范、根 README、SBI 结果索引和涉及默认输入路径的模块说明。明确上游原始 CSV 不是由本地清洗器生成。
4. **核对并收尾 — 已完成。** 原有808个文件迁移前后路径集合、总字节数与SHA-256一致；401个数组均为有限 `(100, 2)` `float32` 且匹配逐条SHA，405份来源报告和4条未编码原因保留。活动脚本/测试不再默认读取旧 results 路径。5个Python文件语法解析通过，新增本地文档链接通过路径核对，暂存差异检查通过。Git索引已暂存825条本轮工作区路径，其中含809个 observations 文件；未提交或推送。未运行测试、训练、DFN或posterior。

### 完成标准

- 401 个编码数组、405 份来源报告、`records.csv` 与 `manifest.json` 原样移动且哈希一致；4 条未编码记录的原因保留。
- 默认生成与消费路径一致地指向 `data/LG_MJ1/observations/`，仍允许显式 `--observation-root` 覆盖。
- Git 忽略规则允许精确的 observations 数据树进入版本控制；raw、cleaned 和其他 `results/` 产物仍按既有规则忽略。
- 文档准确区分 Zenodo v1.0.4 原始 Q–V CSV、项目注册/编码入口、历史 cleaned traces 与当前 `.npy` 派生观测；无任何推造的时间/电流字段。

## 当前任务：登记 Stage A1 数据链阶段产物并判明 cleaned/observations 关系

### 目标与范围

将“实测 0.1C 放电数据 → Q–V 标准化编码 → 11D SBI 参数后验辨识”明确列为 Stage A1 阶段性产物，分别标明数据、编码和辨识阶段的完成状态与科学边界。核实历史 `data/LG_MJ1/cleaned/` 与 `data/LG_MJ1/observations/` 的共享身份、来源文件和内容差异，不将二者合并或互相替代。

### 阶段

1. **只读核对两条来源链 — 已完成。** `process_lg_mj1.py` 由 retention 与 relaxation 输入生成 cleaned summary/traces；SBI intake/prepare 消费官方 discharge Q–V 成员并编码。405 条记录的 protocol-prefix/cell/RPT 身份均与 cleaned 目录映射一致；401 个可编码 QV 端点中398个与 cleaned summary 容量相差不超过 `1e-6 Ah`，另3个为已登记的 400 圈 retention 差异（cell 61/62/63）。
2. **登记阶段产物和关系边界 — 已完成。** 在根 README、SBI 结果索引和 LG_MJ1 observation README 中分层呈现实测源曲线、标准化 Q–V 输入、11D SBI 后验产物；说明 cleaned 是并行脉冲/松弛与容量摘要分支。
3. **检查文档一致性并收尾 — 已完成。** 核查路径、数字、状态和已有合同一致，确认未把 cleaned 的合成时间/赋值电流、DCIR 或容量摘要误写为 SBI Q–V 输入或参数真值；`git diff --check` 通过，未运行测试或数值计算。

### 完成标准

- 清楚标出源 CSV、编码数组和 11D posterior/闭环结果三类阶段产物及各自入口。
- 说明 cleaned 与 observations 共享 cell/协议/RPT 身份，但来自不同测量文件及处理程序；容量对照不等于波形相同或时间同步。
- 记录 398/401 的端点容量一致性和3条已登记差异，不改变原数据或结果。
- 说明 11D SBI 属实验性描述证据；真实曲线无参数真值，不宣称正确性、可辨识性或适用性验收。

## 当前任务：按 SBI 流程合并 calibration 实现并规范化输出路径

### 目标与范围

将 `src/calibration` 中同一流程阶段的实现收拢到权威模块，保留必要的薄兼容入口；把 calibration 当前输出目录及已登记 SBI 结果中的时间戳路径改为语义稳定路径，路径命名中不再出现 `YYYYMMDDTHHMMSSZ` 一类标识。不得改 prior、预算、采样 seed、分割、solver、权重或输出数组内容；不得重训、重跑 DFN 或重算 posterior。

### 已核实的历史边界

- `src/calibration` 有17个 `.py` 文件。优先合并同阶段模块：intake/preparation/observation、prior/initial_state、DFN/diagnostics/simulation、dataset/training；posterior evaluator 与推理对象、real identification 与 closed loop、split 与 region exploration 保持职责独立。
- 训练/模拟结果按相对源码路径记录 SHA。旧模块入口会留薄兼容转发，权威实现收拢到流程模块；旧 estimator 不重训。源文件哈希变化须显式记录为源码迁移，后续使用旧权重评估仍受逐文件 source-drift 门约束。
- `results/SBI_0.1C/simulations/registered_recipe/` 含约13GB、149,860个文件；`configs/sbi_0p1c_training.json` 的 `dataset_root` 指向其 dataset。已在同一文件系统将其改名为该语义路径；tracked 配置路径字段已更新，历史 run-local config/manifest、随机种子及文件哈希原样保留。

### 阶段

1. **模块、输出与引用盘点 — 已完成。** 列出调用图、源哈希绑定、显式配置引用和8个时间戳目录；确认模拟结果目录与 `results/` 同一文件系统，目标路径尚不存在。
2. **按流程合并实现 — 已完成。** 来源/观测、prior/初态、模拟/诊断、dataset/training 已分别合入四个权威模块；CLI 与活跃消费者已改用新入口，旧模块为兼容转发。posterior/evaluator、split、region exploration、real identification、closed loop 保持独立。
3. **稳定化输出树与文件命名 — 已完成。** 8个结果目录和2个 SBI scratch 目录改为语义名；结果索引、根规范、校准规范和相关配置路径已更新。新增运行输出根校验会拒绝日期/时间戳式路径名。训练配置只允许 `dataset_root` 路径迁移且必须通过同一冻结 dataset manifest/files SHA 校验；历史 run-local config、manifest、种子和工件未改。
4. **静态核对与收尾 — 已完成。** 8个结果树和2个相关 scratch 目录均完成同文件系统改名；登记各树文件数/逻辑字节，冻结 dataset manifest SHA 及4个数据文件 SHA 与配置/manifest一致。4份 JSON 配置只改预期路径字段；历史 training config 与当前配置只在 `dataset_root` 不同，estimator 权重 SHA 与发布 manifest 相符。检查40个 Python 文件 AST、6个兼容 shim 的导出符号、7份文档中的本地链接、结果/scratch 名称和源码调用；`git diff --check`、`git diff --cached --check` 通过。未运行 pytest、训练、DFN、posterior 或 Slurm 作业。

### 完成标准

- 流程阶段各有单一权威实现；兼容模块不再复制算法代码。
- 当前 CLI、配置、Slurm 和文档使用稳定语义路径；当前 SBI_0.1C 文件名/目录名不含日期时间运行 ID，执行时间只作为 metadata。
- 8个已完成历史结果目录和2个相关 scratch 目录在不改动文件内容的情况下迁名；已消费预算和 run-local hash-bound 副本保持可追溯；未修改 `estimator.pt`。
- `configs/sbi_0p1c_training.json` 的 dataset 路径仍解析到原 50,000 候选冻结数据集；外部配置与历史 training config 仅允许 dataset_root 不同，且必须通过 manifest/files SHA 校验。

## 当前任务：确认 closed loop 与 cell 1 posterior 参数轨迹可复现

### 目标与范围

核对当前 calibration 代码是否能重现 `closed_loop/` 和 cell 1 的 11D 参数轨迹。先使用已发布 artifacts 做完整性/聚合核验，并以当前环境重放轨迹所用 posterior batch；不重训、不修改 `estimator.pt`。若要端到端重跑全部闭环，先等用户确认，因为原 1,604 次求解预算已由作业38121消耗。

### 阶段

1. **检查输入、工件和环境 — 已完成。** 现有 closed loop 的10个文件与 manifest SHA 一致；trajectory 的15个文件与 manifest SHA 一致。`pp` 环境的 NumPy/Pandas/PyBaMM/CasADi/Torch/sbi/Matplotlib 版本与作业38121及图表 metadata 登记值一致。训练 manifest source drift 在本次验证调用中逐文件附理由接受；没有修改 manifest 或发布新结果。
2. **重放 cell 1 posterior draws — 已完成。** 用当前 `sample_curves`、正式训练权重和当前 `data/LG_MJ1/observations`，按原 seed 20261011 重放第一个32条件批次。cell 1 的 100–500 圈5个 `(1000,11)` model-coordinate draws 与已保存 `posterior_draws.npz` 逐元素相同；sampling failures=0，当前物理参数解码与保存数组最大差为0。
3. **重算 closed-loop 聚合 — 已完成。** 当前 `aggregate`/`headline` 函数从已发布 `metrics.csv` 的1,604行重算，覆盖1,598成功、6失败记录；相对 `summary.json` 最大数值差为 `5.6e-14`。这验证统计汇总逻辑，没有重跑 DFN。
4. **核对完整求解与图表生产入口 — 部分完成。** 当前 closed-loop 求解路径仅在导入位置与输出目录校验上改动；当前实现已修正旧版 `failures.csv` 漏登 forward failures 的问题，因此重新发布时文件内容会不同。用户已批准重新执行1,604次DFN；新入口 [sbi_0p1c_closed_loop_reproduction.sbatch](slurm/sbi_0p1c_closed_loop_reproduction.sbatch) 固定输出到 `results/SBI_0.1C/closed_loop_reproduction/closed_loop/`，`bash -n` 通过，所需 `gnu9/9.3.0` 与 `Miniforge/3` 模块可用。但 `scontrol ping` 明确报告 `Slurmctld(primary) at yanli.cluster is DOWN`，`sbatch --test-only` 未能完成，当前未提交作业；不会改在登录节点运行。参数轨迹的draws和图表都有完整输出哈希，但仓库内没有单独重生11张PNG/CSV的生成脚本，且该目录 README 仍引用迁移前的 observations 路径。

### 待确认项与完成标准

- 已获用户批准新的1,604次DFN复现，等待 Slurm controller 恢复；作业输出到独立稳定路径，保留现有 `closed_loop/`，并如实接受重跑后 `failures.csv` 六行和运行元数据变化。
- 若要求整套参数轨迹图能从当前仓库再次生成，还需增加并核验持久化的 PNG/CSV 生成入口；目前已实测的是 posterior draws 与其物理解码，不是图像重绘。
