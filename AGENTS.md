@/home/zxsun/.codex/RTK.md

# AlphaLIB（BetaBattery）工程规范

本文档是项目级强类型契约、数据边界、开发流程与 HPC 运行规范的权威来源。根目录 `README.md` 负责解释科研设计与使用流程；两者必须同步维护。本轮架构基线由 GitHub Issue #5 定义。

## 1. 当前项目边界与优先级

- 当前主开发对象是 **VITO/4TU LG INR18650-MJ1，25°C**，数据 DOI 为 `10.4121/13739296.v1`。
- 第一阶段仅处理 Cell `78, 79, 82, 83, 85, 86, 87, 88, 89, 91`。
- `data/VITO_MJ1/` 是 VITO 下载、校验与 schema-v2 清洗的唯一规范入口。
- `data/LG_MJ1/` 中已有文件属于历史入口、Joule/Code Ocean 资产或迁移前资产；不得覆盖、移动或重新标记。
- 45°C VITO 参数在 25°C Stage 0–F 流程冻结后再标定；25°C 阶段固定温度相关参数。
- Joule 81-cell 仅用于项目完成后的外部盲验证，不参与当前训练、调参或模型选择。盲验证失败不阻止后续开发；一旦使用 Joule 数据适配，结果必须标记为 `Joule-adapted`，不得再称为盲验证。
- Oxford Kokam、LG M50T、XJTU、Pouches 等保留为归档、回归或跨体系验证资源，均不得继续作为 MJ1 默认路径或默认参数源。

## 2. 双文档与实施状态规则

当前里程碑验收边界已由用户确认：**完成 VITO MJ1 25°C 数据集清洗，按稀疏 RPT 观测交付；LLI/LAM 完整反演与填补属于后续开发，不阻断本次发布。** 保留 29 条已审阅标签和 113 个程序段缺口，不补零、不插值、不将缺测当完整观测。该验收不代表完整物理 RPT 项目、SBI posterior 或 Stage 0–F 全流程已完成，也不解锁 45°C/Joule。此前报告中“须填满全部标签才完成清洗”的条件仅作为历史记录，以本条最新确认范围为准。

1. 架构、状态/动作维度、物理安全边界、数据 schema 或模块接口发生变化时，必须先更新本文件，再同步更新根 `README.md` 和受影响的局部 `AGENTS.md`。
2. 文档中的 Issue #5 规格是**目标合同**。若当前代码尚未实现，必须明确视为待实现差距，严禁用旧 Kokam 代码行为反向修改规范。
3. 旧产物、旧指标和旧默认路径不得被描述为 VITO-MJ1 已完成结果。

### 文献与设计文档分离（含 Superpowers）

- `docs/` **只存放与项目相关的文献**，例如论文、补充材料和书目文件。不得写入设计方案、实施计划、任务分解、进度日志或工具生成的评审记录。
- 本项目对 Superpowers 及其他规划工具的默认路径作显式覆盖：要求写到 `docs/superpowers/specs/`、`docs/superpowers/plans/`、`docs/plans/` 或 `docs/specs/` 时，改为 `.superpowers/specs/`、`.superpowers/plans/` 或 `.superpowers/sdd/`；不要照搬技能模板路径。此项目约束优先于工具的默认目录建议。
- 正式设计决策仍记录于 GitHub Issue（当前主线 #5）并同步根 AGENTS/README；`.superpowers/` 是被 Git 忽略的本地执行材料，不取代正式合同。运行与审查结果写 `results/`，临时/撤回材料写 `scratch/`。
- 新建文档前先分类并检查目标路径。禁止用 `.gitignore` 的 `docs/**` 或 `docs/` 整体隐藏文献目录来掩盖错误放置；相关论文是否入 Git 仍须按许可证和大小单独判断。

## 3. VITO-MJ1 数据合同

### 3.0 ECU/SCU 清洗合同

- 按 EVERLASTING D2.3 §2.1 及原始步骤序列恢复 ECU（扩展检查）和 SCU（短检查）。两者均含名义 1C 容量及 30 s、1C 充放电脉冲；C/20 是 ECU 项目，不能决定 RPT 是否存在。计划频率不是实际循环数，按源时间记录实际间隔。
- 唯一数据路径为 `data/VITO_MJ1/raw/` 和 `data/VITO_MJ1/cleaned/cell_<id>/`，禁止用 v1/v2、schema、来源 ID 等再嵌套数据目录。处理版本记录于 metadata 和 Git，不体现在目录后缀。
- 每颗电芯仅保留八项：`summary.csv`、`traces.csv`、`measurements.csv`、`capacity_measurements.csv`（CC）、`cccv_capacity_measurements.csv`、`dcir_measurements.csv`、`rpt_coverage.csv`、`metadata.json`。全部实测时序按 source_row 合并为唯一 traces，phase 保留 RPT/ageing/initialization 区别，不靠事件计数伪造物理 cycle。
- metadata 合并协议、处理 provenance、覆盖审计和 SBI/DVA 测量 ID/资格；不再复制 DVA/SBI 曲线或测量表。按 measurement_id 从 traces 读取曲线，正式 observation/posterior 等下游产物写 results，不在 cleaned 增添缓存副本。
- 每条完整容量用本段计量增量计算，不设置 2.5 Ah 的下限；保留 SOH<80% 数据。首点带载电压不得替代满充状态判定，结合前置静置/充电、协议步骤和放电终止证据。异常/中断段保留并记录原因。
- 容量与 SOH 按实际倍率/测量类型分别保存。`summary.capacity_ah/soh_pct` 使用每个 RPT 首条合格名义 1C **CC+CV 完整放电**；`capacity_cc_ah/soh_cc_pct` 独立保留 CC 口径，C/20 另列。各自 SOH 分母为同协议、同边界首条合格参考容量，不取初始最大值强制 SOH<=100%；未证实为 BOL 时参考标签必须为 first_observed。
- DCIR 按每个可识别 30 s 脉冲的末端与紧邻静置末端计算 ΔV/ΔI，保存时长、方向、源行、前后电压电流及质量状态；summary 采用首个有效放电脉冲并保存测量 ID。没有源证据的 SOC 留空，不用推测值冒充实测。
- DVA 独立于 SBI：固定 MJ1 正负极 OCP，使用每个 RPT 首条合格 C/20 实测曲线建立诊断专用参考，计算相对 LLI/LAM_NE/LAM_PE。参考未证实 BOL 时称 first_observed；只发布经质量检查的实验反演标签，不填零、不伪装直接测量。无合格曲线或拟合失败时保留该 RPT，诊断为空，原因放 metadata。
- 写入只允许临时 staging 后原子发布到规范路径，不新建带版本后缀的目录。旧清洗副本移出规范入口；既有 C/20-only 函数仅供历史回归，不得作为默认 CLI 或全 RPT 验收依据。
- 启动/恢复 SOC 的 `0/1/2/319–322` 区段单独保存为 initialization，不能冒充 ECU；SCU 起始步骤重启必须拆分，即使没有中间老化段。`rpt_id` 标识源记录区段，不能保证每段都是完整或独立完成的物理检查。
- 已确认 Cell78/79/82/83/85 的 2020-10 SCU→ECU（当前 rpt_id 15→16）仅在 metadata.diagnostic_groups 中关联为同轮诊断，保留两个程序段及各测量时间。关联按已审阅源哈希和源行边界匹配，不推广为无老化行即自动合并；不回填、复制或新增标签，不视为同一时刻状态，不据此宣布最终物理 RPT 总数。Cell91、短暂 driving 边界及 ECU 重启暂不关联。
- `rpt_coverage.csv` 按每个 RPT 列出预期、已记录、缺失及提取无效的测量步骤。源行覆盖验收与物理协议完整性是两个结论；缺项、中断、限压脉冲必须明确保留。初始化时序使用 traces 的 phase 区分。
- 已确认 CC+CV 为 RPT 主容量/SOH：完整容量为相邻 CC 起始计数器到 2.5 V CV 末端计数器的增量，包含步骤切换增量。`cccv_capacity_measurements.csv` 保存 CC/CV 测量 ID、完整源行范围、计数器端点和质量状态；CV 缺失、复位、跨 RPT 或未见后续静置确认结束时主容量留空，禁止用 CC 回填。`capacity_measurements.csv` 的容量仍明确为 CC，SBI 资格只使用 CC 测量及源行，绝不拼入 CV；DVA C/20 选择不变。

- 主表保留 10 个实测/已算核心字段；有正式发布的 DVA 标签时才增加 LLI/LAM 三列。不得逐行输出 available/status、固定规则、重复时钟、参考值或空物理 cycle。成功科学明细才写诊断表；拒绝事件保留在测量清单及 metadata，不能丢失 RPT。八文件布局保持不变。
- 用户已接受当前 29 条固定 OCP DVA 试算的误差，允许将这批 LLI/LAM_NE/LAM_PE 写入对应 RPT 的 summary。授权仅限已审阅批次，不建立任意未来误差自动通过规则；metadata 保存报告哈希、源哈希、参考测量、误差及边界假设。没有 DVA 结果的 RPT 保持空值，不插值、不裁剪、不回写 SBI。
- 用户再次明确：剩余 RPT 只接受该 RPT 自身实测反演，禁止标签插值、边界保持或借用其他 RPT 数值。脉冲前静置端点可做稀疏准 OCV 只读试算，但须与同 RPT 的 C/20 结果配对验证；点数、覆盖或辨识不足的区段不能靠填数通过验收。
- 已批准推进 ECU 隐藏 C/20 的 SCU 等效输入验证、同 RPT 联合反演、通过验证后发布三步流程。试验输入与 C/20 对照必须隔离；先检查 OCP 有效域、极化处理和可辨识性，不把 1C 端电压当 OCV。新极化模型及发布门槛须另行确认；试验仅写 results，不覆盖已发布 29 条标签。
- 用户已选择静置端点基线与本 RPT 脉冲/松弛辨识的 R0＋单 RC 对照。先以 Cell78 为开发试验，不将其结果称盲验证；其他电芯留作后续验证。初始极化近零、RPT 内常数等效参数仅为试验假设，报告静置漂移、参数离散与可辨识性，不作为新标签自动发布依据。
- 增加模型复杂度前先核验官方 OCP/半电池资料。补充包登记于 manifests/ocp_supplements.json，原包保存在 raw（不改十个 CSV），分析写 results；不解包堆入 cleaned。Sturm 资料不是本批 VITO 老化观测，不能冒充缺失 RPT；来源曲线与本地 OCP 的坐标/方向/有效域须明确，未经确认不得替换 OCP 或放宽拟合边界。
- 已确认允许官方 Fig2b 正极插值的独立诊断对照：负极保持本地 OCP，正极使用源坐标覆盖域，不添加坐标变换或自由电压偏置。明确源为脱锂支路，先检查 Cell78 的 C/20 与重复 1C 反演；对重复横坐标处理作敏感性报告，不改 SBI/P2D 共享函数、旧 DVA 默认或已发布标签，结果需审阅后再决定发布。

### 3.1 目录

```text
data/VITO_MJ1/
├── AGENTS.md
├── raw/                                  # 十颗电芯原始 CSV；只读、Git 忽略
├── manifests/
│   ├── vito_4tu_2021_source.json         # 文件名、大小、MD5、URL
│   ├── schema.json
│   ├── verification_report.json
│   └── checksums.sha256                  # 下载后生成
└── cleaned/
    └── cell_<id>/
        ├── summary.csv
        ├── traces.csv
        ├── measurements.csv
        ├── capacity_measurements.csv
        ├── cccv_capacity_measurements.csv
        ├── dcir_measurements.csv
        ├── rpt_coverage.csv
        └── metadata.json

results/sbi_lg_mj1/                       # 后验及诊断
scratch/lg_mj1/                           # 临时文件
```

### 3.2 下载与清洗

- 下载前必须按 manifest 校验目标电芯、文件名、字节数和 MD5；下载完成后生成 SHA-256 审计记录。
- 原始大文件不得提交 Git。清洗器必须幂等，不得修改源文件。
- 项目数据电流符号统一为**充电为正、放电为负**；PyBaMM 边界适配器负责转换其内部符号。
- 每颗电芯必须输出上述八项产物；缺失观测按明确状态留空，必要测量非有限、源哈希不符或单位不明均应 fail closed。
- 容量明细使用连续事件的计量增量，保留 measurement_id、源行边界、电压电流与提取方法；不得把派生 cycle 内累计容量的最大值当成物理容量。
- 测量 ID、容量事件和 Step 回退计数不能冒充物理 cycle；summary 每 RPT 一行，物理循环不可恢复时留空并记录状态，同时记录真实 RPT 时间间隔。
- 每个 RPT 只使用首条完整 C/20。DVA 在清洗中执行，不等待 Stage 0；SBI 仅给出 11 维本征参数联合后验，不直接输出 LLI/LAM。DVA 的有效电极容量和对齐参考不回写或替代 SBI 的 eps_s/theta。
- SBI 数据候选范围保持 C/20、C/3、0.5C、1C 完整恒流放电；这是当前提取范围，不代表已有模型的训练倍率覆盖已验证。第一条候选用于 inference，下一条独立候选用于 blind check。dynamic driving/power-driving episode 禁止进入；归一化距离、张量形状和 prior 边界匹配均不能证明模型适用性。
- SBI 入口从 canonical 测量重建 observation 并核对测量身份、源行独立性和连续恒流平台。平台内部静置/反向电流/倍率切换不能由全段 90% 点比例掩盖；发现中断应拒绝并报告，不删除行后拼接为完整曲线。当前前置入口将输入与审计结果写入 `results/sbi_lg_mj1/identification/`，与既有清洗数据及归档 pilot 分开保存。
- VITO 45°C、Joule 81-cell、Stage C/D 代理数据或 RL 数据不得混入 25°C 数据清洗阶段。

### 3.3 100 点 SBI 观测

对完整恒流放电候选执行：保留真实倍率与协议元数据，时间归零，在完整持续时间上构造 100 点均匀时间轴并插值。2026-09-21 已核实本地 pickle 与作者公开 Drive 文件 SHA-256 相同；官方 Code Ocean v1.0 训练脚本固定 1C，采用 100 点均匀时间和 slinear 插值。作者实验原曲线到输入数组的生成脚本仍未取得，公开参数脚本与权重的 prior 存在差异，不能称为完整训练历史复现。候选前处理通过不等于 posterior predictive Gate 通过。动态 driving/power-driving 曲线禁止进入。

$$t_{\mathrm{typ}}=\frac{3600Q_{\mathrm{rated}}}{|I|}\,DOD,\quad t_{\mathrm{norm}}=t/t_{\mathrm{typ}},\quad V_{\mathrm{norm}}=(V-2.5)/(4.2-2.5),$$
$$y_{\mathrm{obs}}=\sqrt{t_{\mathrm{norm}}^2+V_{\mathrm{norm}}^2}.$$

其中 `Q_rated=3.5 Ah`、`I` 为该恒流 episode 的稳态电流中位数、`DOD=1`。输出必须为形状 `(1, 100)`、类型 `float32` 的 `observation_100.npy`。5 mV Gaussian noise 只用于论文的模拟训练曲线，实验观测不添加人工噪声。

## 4. 参数架构与标定

### 4.1 Stage 0：本征参数后验

本次用户已放行首轮原生调用：仅 Cell78，1C 主输入使用 `t/3600`（实测电流归一化仅作输入敏感性对照），固定 pickle 内 prior；种子 0/1/2 各最多 512 个接受样本，每种子 60 秒（含子进程启动/加载）、100,000 候选、单批最多 1,024，单 CPU 线程。硬超时/候选预算/异常先到即停；确定性错误停止后续种子。此有限验证授权覆盖下述此前“预算待确认”的计划状态，但不解锁正式 50,000×11、全电芯或 P2D。不得重训、裁剪或自动切换 MCMC/VI。

- SBI 参数辨识作为独立功能在 `codex/mj1-sbi-identification` 开发，不混入清洗 milestone。现有模型实际位置为 `data/VITO_MJ1/inference_MJ1_new_200.pkl`，SHA-256 与既有审计一致；旧 `data/LG_MJ1/` 模型路径已不存在，不据旧路径重新下载或替换模型。
- 首个增量为 canonical 测量 ID 输入绑定、100 点观测、只读模型加载/检查和 50,000×11 后验输出合同；正式采样与 blind posterior predictive 尚未实现或验证。已加载文件保存的是训练好的 SNPE_C/Flow，不含 posterior 对象或采样器配置，不能默认恢复 NUTS。
- 用户已确认并放行：以 **1C 为首个验证协议，保留 pickle 内 prior，使用原生 DirectPosterior**，不再沿 NUTS 调参方向推进。官方 v1.0 部署调用的默认路径为 DirectPosterior 拒绝采样，与补充材料 MCMC 表述分别记录。不得用公开 parameter_MJ1.py 的 theta_p_init 下界 0 替换模型内约 0.193 的下界；不裁剪、不重新训练、不扩展其他倍率。仅允许本节规定预算内的 Cell78 诊断，不自动解锁正式采样。证据见 `results/sbi_lg_mj1/provenance_audit/`；执行方案写 `.superpowers/plans/2026-09-21-mj1-direct-posterior-validation.md`。

- 当前阶段使用 **SBI raw-flow BOL 初始化**：每颗 canonical observation 在固定模型上抽取 1,024 个 raw conditional-flow 候选，按逐维中位数输出 `sbi_raw_flow_center` 并用于 BOL；不执行 rejection、不记录或按接受率筛选。该 11D 数值直接由 SBI 条件 flow 得到，允许进入开发性 BOL/P2D 对比；不重训、不微调、不替换模型，也不使用 DVA 覆盖 `eps_s/theta`。

- 直接加载现有 `inference_MJ1_new_200.pkl` 执行 posterior 推断；严禁重新训练或微调 SBI 网络。
- SBI 输出 11 维新鲜电芯本征参数；`eps_s` 与初始化学计量比 `theta` 只能由 SBI 给出，DVA 不得覆盖。
- 每颗 25°C VITO 电芯保存 `50,000 × 11` 后验样本、分位数/均值/协方差/相关矩阵与 posterior predictive blind check。
- 训练阶段用先验参数采样和大量 DFN 仿真学习条件密度；部署阶段仅对真实曲线前处理并条件化已有网络，随后从 learned posterior 采样。P2D 回放用于独立 posterior predictive 验证，不参与网络重训。
- Python 3.9 / `sbi==0.22.0` 是本地已验证可加载的隔离兼容环境，尚未证实为作者完整训练环境。论文报告 MCMC，但未由已取得材料确定其具体 sampler 为 NUTS。`36930` NUTS 试验未通过；相关未提交 SBI pilot 代码、配置、测试及结果已按用户要求移出活动目录作本地归档，当前清洗发布不提供正式 posterior 入口。后续实现必须先核验曲线/训练协议，不得自动恢复实验采样器、裁剪越界 NSF 样本或放宽 prior 掩盖问题。原模型、已安装环境、原始数据与已发布审查证据不因 pilot 清理被删除。
- 十颗电芯采用分层后验汇总，保留 cell-level 差异与 population posterior；下游每个循环从 posterior 重新采样。
- 标称容量为 `3.5 Ah`；BOL 容量基准取十颗电芯第一条合格 C/20 容量的中位数。
- BOL 直接接收 `sbi_raw_flow_center` 的 11 维模型坐标，不对 `theta_*_init` 执行 prior-support 裁剪或 Gate。11D 坐标按 `configs/cell_specs/lg_mj1_spec.py` 的同构 MJ1 参数化解码，绝不映射到 O'Kane/Marquis 或更改退化参数。BOL runner 固定使用作者一致的 `CasadiSolver(mode="safe", rtol=atol=1e-3)` 与 `x_n/x_p/r_n/r_p=20, x_s=10` 网格，DFN 仅保留固定 11D 参数与 constant SEI，不启用/标定退化参数。作者 SBI 的 `theta_*_init` 是高 SOC 放电起点，因此先以额定 `Q_rated=3.5 Ah` 定义的 `0.5C=1.75 A` 放至 `2.5 V` 建立 SOC=0 锚点，并将实际完成容量定义为该样本的 `Q_eff`。随后以 0.5C CC 充电；若 90% 库仑 SOC 先到则停止充电，若 80% 后先到 4.2 V 则转 4.2 V CV，并在 90% SOC 或 `0.175 A` 先到时结束。80% 前到 4.2 V 仍为不可行；若 CV 电流截止先到则保存实际 SOC、不得称达到 90%，并按实际充入量放电至 10%。锚定、CC、可选 CV 与放电均不计 EOL、奖励或训练标签，所有 SOC 以实际积分核对。

### 4.2 DVA 与 Stage 1：退化参数

本次已授权十颗保存 SBI raw-flow 中心的 Casadi-safe BOL/P2D 仿真与实测对比。以各自 canonical inference/held-out CC 测量的电流中位数独立重放至 2.5 V，比较公共真实时间轴上的电压误差、持续时间和 CC 容量；保留时间覆盖率，不伸缩时间、不拼 CV。0.5C BOL 的锚定、CC、可选 CV 与放电分别报告状态，无匹配实测协议时不直接宣称其误差。PyBaMM 新版 SEI 键由原内外层厚度之和及相同摩尔体积适配，保持 SBI 膜电阻与 theta；计算在 CPUcompute，结果写 results。

2026-09-23 的 CC-CV BOL 重放保存在 `results/sbi_lg_mj1/bol_comparison/20260923_cccv_run03/`：十颗均达到命名 90% 库仑 target 并放至 10%；Cell78/79/82/91 在 80% 后转 CV，其余六颗由 CC 直接达到目标；没有 0.175 A 先到或 80% 前到 4.2 V。CV target 接受 PyBaMM 命名 event 的 `1e-5 Ah` residual，但仅在 shortfall `<=2e-5 Ah` 时通过；报告保留实际积分 SOC，不裁剪为 0.9。

- DVA 使用完整 C/20 实测放电与固定 MJ1 OCP，独立识别诊断参考和相对 LLI/LAM；不依赖 SBI posterior，不把诊断有效容量/对齐参数解释为 SBI 本征参数。
- `src/degradation/` 必须提供可独立测试的五机理耦合模型：SEI、干涸/电解液损失、析锂-剥离-死锂、LAM、颗粒开裂及裂纹面 SEI。
- 机理依据为 DOI `10.1038/s41467-025-57968-3`，参考实现来源为 Zenodo `14995785`。
- 25°C 十颗电芯共享一组 7 维退化参数：SEI diffusivity、SEI partial molar volume、dead-lithium decay、plating rate、positive LAM、negative LAM、negative cracking。
- 7D informative prior 使用 Li et al. (2025) 五耦合 Table-3 best-fit 为众数、其 Zenodo `Full_Exp2_NC_SA` 扫描边界为截断三角分布端点；所有正值参数在 log10 坐标定义。LAM 直接使用 PyBaMM `Positive/Negative electrode LAM constant proportional term [s-1]`，不得使用旧 `[m.m-1]` 代理；negative cracking 以论文 `kcr` 值注入显式温度函数，替换当前硬编码常数。来源、单位和哈希审计写 `results/degradation_priors/li2025_7d_source_audit.json`。
- SEI activation energy 与 negative-diffusivity activation energy 在 25°C 阶段冻结，进入 45°C 阶段后再解冻。
- 标定采用信息先验 + 主动代理辅助贝叶斯反演；最终候选必须回到真实 P2D 验证。
- 观测损失的五通道为 `[SOH, R, LLI, LAM_NE, LAM_PE]`。先逐通道归一化；全局权重默认冻结。若后续学习权重，只允许无约束 logits 经 softmax 归一化并加弱正则，不得与噪声尺度绑定。
- 十颗电芯的五通道观测由 `scripts/build_mj1_degradation_observations.py` 从 canonical expanded audit view 构造，固定顺序为 `[soh_pct,resistance_ohm,lli_pct,lam_ne_pct,lam_pe_pct]`，发布到 `results/degradation_calibration/lg_mj1_25c/observation_manifest/`。全部 RPT 保留，每个通道有独立 mask 和测量 ID；空 LLI/LAM 必须保持空值及 `mask=false`，禁止零填充、插值、前向保持、跨 RPT/电芯借值。LLI/LAM 必须是与 metadata 已发布记录一致的三元组，否则生成失败。
- 7D likelihood 采用逐 cell/逐通道 reference 对齐：SOH 与 LLI/LAM 使用 `value-reference`，R 使用 `value/reference-1`；只在 mask=true 处计算 Student-t 残差，先按各通道有效点数平均，再等权组合通道，禁止只保留五通道齐全行。当前注册合同固定 `ν=4`，并用观测 q95-q05 作各通道尺度；`scripts/validate_mj1_masked_likelihood.py` 的报告写 `results/degradation_calibration/lg_mj1_25c/likelihood_validation/`。该 validation 确认观测/似然合同，不等于已有退化 posterior，也不运行 P2D。
- RPT 间 ageing exposure 从 canonical `traces.csv` 的 `phase=ageing` 原始充/放电容量计数器按 measurement 分别取正增量；计数器在同一 measurement 内复位则拒绝，不跨 measurement 作增量，也不跨稀疏采样空档对电流插值。只计算相邻 RPT 程序段末端到下一段起点之间的记录，不把 `rpt_id`、run 数或日历时长换算成物理循环。每段保存测量首末时间跨度、最大内部采样空档、source_row、measurement_id 和 canonical 波形引用；首个 RPT 前及最后 RPT 后的 ageing run 单独计算，排除在 RPT 间似然之外。测量跨度不能证明整段连续观测，间隔剩余日历时间不赋予电流。
- R 通道使用每个 RPT 的 `summary.resistance_measurement_id` 选出的首个有效 30 s 放电脉冲；实测与模拟均计算紧邻静置末点到脉冲末点的 `(V_p-V_r)/(I_p-I_r)`。模拟时先按源静置时长、实测放电电流和脉冲时长建 step，并在边界将 PyBaMM 放电正电流转为项目放电负电流。源文件未证明脉冲 SOC，保留空值；只有 forward replay 到该 RPT 的对应脉冲前状态后，模拟 R 才能进入 7D likelihood。
- 2026-09-23 的 exposure manifest 已审计十颗全部 58,899,632 条 trace：132 个相邻 RPT 间隔含 347,768 条 ageing run，选择 128 条与 summary 绑定的放电脉冲；10 个间隔无 ageing 记录。另有 Cell89 首个 RPT 前 2,777 条 ageing run（充/放电 381.18/381.48 Ah）和 Cell85 最后 RPT 后 469 条（4.55/4.78 Ah），分别保留，不参与 RPT 间似然。RPT 间正式计数器增量为充电 44,867.49 Ah、放电 45,873.81 Ah。128 条脉冲端点重算的 R 与已发布 summary 一致，SOC 均未推断。早期用稀疏电流端点跨空档插值产生的 Ah 结果已撤回；最长内部采样空档为 17.23 天，不能据同一 Step 名称假设电流在空档内连续。
- 对首个源 RPT 前已有 `phase=ageing` 记录的电芯，展示标签从 `RPT1` 开始。当前仅 Cell89 满足该条件：稳定的源 `rpt_id=0` 展示为 `RPT1`，后续源段标签顺延；其余电芯源 `rpt_id=0` 展示为 `RPT0`。`rpt_label` 只供报告与下游观测索引显示，不替换 `rpt_id`、不改 canonical 八文件或已发布 DVA/测量 ID，也不宣称各源段均是完整独立的物理检查。

## 5. 强类型状态、动作与特权信息合同

### 5.1 三种状态表示

- `p2d_state ∈ R^9`：`[SOH, R, T, throughput, LLI, LAM_NE, LAM_PE, SOH_trend, R_trend]`，代表 P2D/代理的物理宏观状态。
- `LifecycleState ∈ R^10`：上述 9 维加 `uncertainty_score`，是 Actor 可见的 belief state。
- `belief_std ∈ R^9`：九个物理状态维度的后验标准差，单独存储，不重复塞入 Actor 状态。
- `uncertainty_score` 是九维标准差按 VITO 训练集 `q95-q05` 尺度归一化后的 RMS，无量纲；不得直接平均不同单位的原始标准差。

### 5.2 四维 MSCC 动作

$$a=[C_1,C_2,C_3,C_4],\quad C_{\min}=[0.5,0.5,0.5,0.5],\quad C_{\max}=[2.0,2.0,1.5,1.0].$$

SOC 分段严格为：

1. `C1`: 10%→20%，`ΔSOC=0.10`；
2. `C2`: 20%→40%，`ΔSOC=0.20`；
3. `C3`: 40%→60%，`ΔSOC=0.20`；
4. `C4`: 60%→80%，`ΔSOC=0.20`。

80% 后继续以不超过 `C4` 的电流充至 4.2 V，再进入 CV；达到 90% SOC 或电流降至 `0.175 A` 时结束，以先发生者为准。若 80% SOC 前已达到 4.2 V，该动作判为不可行，严禁提前转 CV 掩盖过压。

### 5.3 Critic 特权信息

`PrivilegedObservations ∈ R^6` 顺序固定为：

1. `negative_electrode_potential_v`，相对 Li/Li+；
2. `delta_l_sei`；
3. `cs_surf_ne`；
4. `cs_surf_pe`；
5. `delta_phi_e`；
6. `delta_temp_core_surf`。

硬析锂判据为 `negative_electrode_potential_v >= 0 V`，端电压硬边界为 `<= 4.2 V`。旧字段 `eta_plating` 仅可出现在显式迁移适配层，不得用于新 schema。

## 6. P2D 全寿命数据工厂合同

### 6.1 固定规模与分层

- 生成固定 `6000` 条从 BOL 到 80% SOH EOL 的独立主干，六个 VITO 25°C duty strata 各 `1000` 条：
  1. 0.5C charge / 0.5C discharge；
  2. 0.5C charge / 1.5C discharge；
  3. 1C charge / 1.5C discharge；
  4. driving 10–90% SOC；
  5. driving 70–90% SOC；
  6. power-driving 10–90% SOC。
- 每层 `900` 条全局 Sobol、`50` 条 0.5C 锚点邻域、`50` 条 1C 锚点邻域；锚点是局部覆盖中心，不是重复的两条有效动作。
- 主干每 `100` 个物理循环更换一次动作。
- 在 SOH `97.5/95/90/85/82%` 五个检查点，从完全相同的内部状态各产生四个单循环反事实分叉：全局 Sobol、0.5C 邻域、1C 邻域、安全边界。分叉不得回写主干。
- 因此反事实总数固定为 `6000 × 5 × 4 = 120,000`。

### 6.2 数据集字段与切分

正式 transition schema 至少包含：

- `p2d_states [N,9]`, `belief_states [N,10]`, `belief_std [N,9]`；
- `actions_proposed [N,4]`, `actions_executed [N,4]`；
- `next_p2d_states [N,9]`, `next_belief_states [N,10]`；
- `diagnostics [N,3]`, `risks [N,3]`, `privileged_observations [N,6]`；
- BOL 11 维本征参数、7 维退化参数、环境温度与物理放电工况 descriptors；
- `parent_trajectory_id`, `source_kind`, `checkpoint_id`。

以主干为父组按 `70/15/15` 划分 train/validation/test；所有分叉必须跟随父主干，禁止泄漏。代理必须验证 1、10、100、250 步 rollout。

### 6.3 Stage C 代理输出

- Deep Ensemble 预测 21 维物理目标：9 维 `Δp2d_state` + 3 维 diagnostics + 3 维 risks + 6 维 privileged observations。
- 不确定度由 ensemble/posterior 外部计算，不作为第 22 个监督目标。
- `LLI/LAM_NE/LAM_PE` 增量必须非负。
- 输入归一化统计仅从 VITO train split 拟合，变换后裁剪到 `[-5,5]`。
- 未加载有效权重时必须抛错，不得使用经验多项式回退制造伪物理标签。

## 7. Belief、RPT 与决策频率

- RL 暂定每个物理循环决策一次；主数据工厂动作仍每 100 圈切换一次，以兼顾长期激励与局部辨识。
- VITO SCU 的来源计划约每月，实际 ECU/SCU 时间按源记录恢复；不得把约 250 圈作为已验证的源间隔。RPT 之间代理逐圈传播；不得把代理输出当成新观测自我校正。
- `LLI/LAM` 以非线性、非负增量传播。RPT 到来时通过粒子权重更新 belief，校正值不得低于上一次已确认锚点。
- RPT 是真实执行的物理过程，应单独记录其时间与微小退化；RPT 圈不计入 EOL 循环数，RPT 时间不进入控制奖励。

## 8. SafetyShield 合同

- 时间约束为单侧 `t_10→90 <= τ_max`；`τ_max` 由 VITO/P2D 1C 基线确定并冻结，不再使用对称时间窗口。
- 时间梯度使用 `ΔSOC=[0.10,0.20,0.20,0.20]`。
- 热、端电压和负极电位采用 99% 联合机会约束。
- 数据必须同时保存 proposed/executed action；Actor 以归一化投影距离作为辅助损失。
- 若最小动作仍不安全：先执行 `0 A` 暂停并提前触发一次 RPT/再估计；仍无安全快充动作则终止并标记 `no_safe_fast_charge`。
- 发布门槛：最终策略 shield 干预率 `<5%`、无常态 `no-feasible`、P2D false-safe 为 0。

## 9. 奖励、RUL 与训练合同

### 9.1 三套预注册策略

对相对寿命损失与相对充电时间采用三套固定权重：

- balanced: `(0.5, 0.5)`；
- life-first: `(0.7, 0.3)`；
- time-first: `(0.3, 0.7)`。

即时效用固定为

$$r_t=-\left(w_{life}\frac{\Delta life_t}{s_{life}}+w_{time}\frac{t_{10\rightarrow90,t}}{s_{time}}\right).$$

尺度 `s_life`、`s_time` 仅由 VITO/P2D 1C train split 估计并冻结；安全代价由独立 CMDP 通道处理。默认发布策略由 VITO P2D 寿命—时间 Pareto 膝点自动确定，但三套策略全部保留。

### 9.2 固定视野与尾部价值

- `N_ref` 为 VITO 25°C EOL 圈数中位数；`H=N_ref`。
- `γ=clip(1-1/N_ref, 0.995, 0.9995)`，同一数据/训练版本内冻结。
- `r_EOL` 为 VITO 可行动作单圈代价的负 `q99`。
- RUL 标签来自“重复当前候选动作”的代理粒子 rollout 至 EOL，并用一部分真实 P2D rollout 校验；禁止使用线性 `(SOH-80)/ΔSOH`。
- Actor 14 维 RUL 头用于实际 `V_tail`；Critic 20 维头只作 teacher/辅助监督。
- 对人工截断，令 `h=H-t`、`n=min(RUL,h)`：

$$V_{tail}=\mathbb{E}\left[\bar r_{alive}\frac{1-\gamma^n}{1-\gamma}+\mathbf{1}_{n<h}\gamma^n r_{EOL}\frac{1-\gamma^{h-n}}{1-\gamma}\right].$$

正常到达固定视野时 `V_tail=0`。RUL 预测不得直接混入即时奖励。

### 9.3 SAC 数据混合

训练批次固定为 50% P2D offline transitions + 50% surrogate online transitions，并记录来源标识。

## 10. Stage F 六策略裁判

P2D 回放必须比较六种策略：

1. 0.5C CC-CV；
2. 1C CC-CV；
3. unconstrained SAC；
4. balanced safe SAC；
5. life-first safe SAC；
6. time-first safe SAC。

裁判报告至少包含 EOL、充电时间、Pareto 位置、热/端电压/负极电位违背、shield 干预、false-safe、轨迹误差和策略排序。禁止复用旧 Kokam 五策略数值作为 MJ1 结果。

## 11. 路径与模块职责

- `data/`：只读实验输入和清洗产物；不得存训练检查点。
- `results/`：后验、代理权重、RL 检查点和评估结果。
- `/data/lab/simulation/BetaBattery/`：大规模 P2D 分片；写入前检查目录、权限和至少 5 GB 空间，失败时回退 `results/`。
- `scratch/`：临时文件和 IPC。
- `docs/`：仅项目相关文献；设计/计划按 §2 写 Issue、AGENTS/README 或 `.superpowers/`，不得写回 `docs/`。
- `src/` 禁止硬编码 `/home/zxsun/...`；使用项目根相对解析与 `BETABATTERY_DATA_DIR` / `BETABATTERY_RESULTS_DIR`。
- 独立脚本必须提供 `--data-root`、`--config`、`--output-dir`（适用时）并有安全默认值。

局部规范：

- `data/AGENTS.md` 与 `data/VITO_MJ1/AGENTS.md`：下载、清洗、schema；
- `src/calibration/AGENTS.md`：11D SBI 与 7D 退化标定；
- `src/twin/AGENTS.md`：分层 posterior、belief 与 RPT 更新；
- `src/degradation/AGENTS.md`：五机理 P2D 与 6000 主干工厂；
- `src/transition_model/AGENTS.md`：21D Deep Ensemble；
- `src/lifecycle/AGENTS.md`：强类型合同；
- `src/control/AGENTS.md`：99% 机会约束和 fail-safe；
- `src/rl/AGENTS.md`：三套 safe SAC；
- `src/rul_prediction/AGENTS.md`：重复动作 RUL 与正式 `V_tail`；
- `src/evaluation/AGENTS.md`：六策略裁判与 Joule 盲验证边界。

## 12. HPC 集群规范

- CPU 仿真使用 `CPUcompute`；GPU 训练使用 `GPUcompute`。
- 写 Slurm 脚本前必须通过 `module avail` 或 `module spider` 验证模块。
- 编译器模块为 `gnu9`，不是 `gcc`；生产 CUDA 模块为 `cuda/11.5`。
- Python 使用项目既定 `pp` 环境，并显式 `export PYTHONPATH=src:.`。
- 因集群 `RealMemory` 配置，Slurm 使用 `--mem=0` 或不写 `--mem`，建议 `--exclude=c[8,10-11]`；GPU 节点按实际健康状态排除。
- 日志写入 `slurm_logs/%x-%j.out` / `.err`。耗时 P2D、批量标定、RL 训练和回放不得在登录节点运行。

## 13. 开发与验证流程

- 科学模型、接口、动作/状态维度、安全边界、奖励权重和昂贵作业存在选择时，必须先向用户结构化确认；不得静默选择。
- 需要子代理时必须先获得用户明确许可。
- 计算与数据工程功能严格按 RED → GREEN → REFACTOR；错误诊断必须先读取完整 traceback。
- 修改前检查当前分支和工作区；保留用户未提交改动，不得使用破坏性 Git 命令。
- 完成前执行与修改范围相称的测试，并运行文档一致性检索，确认不存在活动合同中的旧默认：`Oxford/Kokam`、`0.15 A`、22 维目标、五策略等只允许出现在明确归档说明中。
