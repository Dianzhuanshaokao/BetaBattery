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

1. 架构、状态/动作维度、物理安全边界、数据 schema 或模块接口发生变化时，必须先更新本文件，再同步更新根 `README.md` 和受影响的局部 `AGENTS.md`。
2. 文档中的 Issue #5 规格是**目标合同**。若当前代码尚未实现，必须明确视为待实现差距，严禁用旧 Kokam 代码行为反向修改规范。
3. 旧产物、旧指标和旧默认路径不得被描述为 VITO-MJ1 已完成结果。

## 3. VITO-MJ1 数据合同

### 3.1 目录

```text
data/VITO_MJ1/
├── AGENTS.md
├── sources/vito_4tu_2021/
│   ├── raw/                              # 下载原始文件；Git 忽略
│   └── metadata/                         # 数据源说明与协议元数据
├── manifests/
│   ├── vito_4tu_2021_source.json         # 文件名、大小、MD5、URL
│   ├── schema_v2.json
│   └── checksums.sha256                  # 下载后生成
└── cleaned/schema_v2/vito_4tu_2021/
    └── cells/cell_<id>/
        ├── summary.csv
        ├── cycle_summary.csv
        ├── dva_input_curves.csv
        ├── traces.csv
        ├── protocol.json
        ├── inference_curve.csv
        ├── blind_check_curve.csv
        ├── observation_100.npy
        └── preprocessing_manifest.json

results/sbi_lg_mj1/                       # 后验及诊断
scratch/lg_mj1/                           # 临时文件
```

### 3.2 下载与清洗

- 下载前必须按 manifest 校验目标电芯、文件名、字节数和 MD5；下载完成后生成 SHA-256 审计记录。
- 原始大文件不得提交 Git。清洗器必须幂等，不得修改源文件。
- 项目数据电流符号统一为**充电为正、放电为负**；PyBaMM 边界适配器负责转换其内部符号。
- 每颗电芯必须输出上述九项产物；缺项、非有限值、源哈希不符或单位不明均应 fail closed。
- `cycle_summary.csv` 的容量只能来自连续完整放电 episode 的累计容量增量；不得将派生 cycle 内的累计 `Discharge_Capacity_Ah` 最大值当作物理容量。每个 event 必须保留 source cycle/step、source-row 范围、电压/电流统计和 extraction method。
- `cycle_summary.csv` 使用 `event_id` 标识容量事件；不得把 event ordinal 或 Step 回退计数写成物理 `cycle`。`summary.csv` 每个 RPT block 一行，使用 `rpt_id`；源数据不能可靠给出物理循环时，`cycle` 保持空值并写明 `physical_cycle_status=not_available_from_source`，同时记录可审计的 RPT 时间间隔。
- 每个 RPT block 只选择按 source-row 排序的第一条完整 C/20 放电写入 `dva_input_curves.csv`。DVA 是清洗流水线的 Stage 0 后置 enrichment：Stage 0 posterior 不存在时清洗成功，但必须标记 `dva_status=pending_stage0`，`LLI/LAM_NE/LAM_PE` 保持空值。
- SBI 曲线选择规则：当前只允许经论文公式和 pickle 训练上下文核验的 C/20、C/3、0.5C、1C 完整恒流放电；第一条合格候选用于 inference，下一条独立候选用于 blind check。其他倍率 fail closed，不得复用或伪装曲线。dynamic driving/power-driving episode 禁止进入，但 driving 电芯内独立执行的合格恒流 RPT 可进入。
- VITO 45°C、Joule 81-cell、Stage C/D 代理数据或 RL 数据不得混入 25°C 数据清洗阶段。

### 3.3 100 点 SBI 观测

对完整恒流放电候选执行：保留真实倍率与协议元数据，时间归零，在完整持续时间上构造 100 点均匀时间轴并插值。当前经论文公式与 pickle 训练上下文核验的倍率为 C/20、C/3、0.5C、1C；其他倍率 fail closed。动态 driving/power-driving 曲线不在论文 SBI 定量范围内，禁止进入该入口。

$$t_{\mathrm{typ}}=\frac{3600Q_{\mathrm{rated}}}{|I|}\,DOD,\quad t_{\mathrm{norm}}=t/t_{\mathrm{typ}},\quad V_{\mathrm{norm}}=(V-2.5)/(4.2-2.5),$$
$$y_{\mathrm{obs}}=\sqrt{t_{\mathrm{norm}}^2+V_{\mathrm{norm}}^2}.$$

其中 `Q_rated=3.5 Ah`、`I` 为该恒流 episode 的稳态电流中位数、`DOD=1`。输出必须为形状 `(1, 100)`、类型 `float32` 的 `observation_100.npy`。5 mV Gaussian noise 只用于论文的模拟训练曲线，实验观测不添加人工噪声。

## 4. 参数架构与标定

### 4.1 Stage 0：本征参数后验

- 直接加载现有 `inference_MJ1_new_200.pkl` 执行 posterior 推断；严禁重新训练或微调 SBI 网络。
- SBI 输出 11 维新鲜电芯本征参数；`eps_s` 与初始化学计量比 `theta` 只能由 SBI 给出，DVA 不得覆盖。
- 每颗 25°C VITO 电芯保存 `50,000 × 11` 后验样本、分位数/均值/协方差/相关矩阵与 posterior predictive blind check。
- 十颗电芯采用分层后验汇总，保留 cell-level 差异与 population posterior；下游每个循环从 posterior 重新采样。
- 标称容量为 `3.5 Ah`；BOL 容量基准取十颗电芯第一条合格 C/20 容量的中位数。
- BOL 条件化流程为 `0.5C` 充至 90% SOC、再 `0.5C` 放至 10% SOC；该过程只用于初始化，不计入 EOL、奖励或训练标签。

### 4.2 DVA 与 Stage 1：退化参数

- DVA 使用完整 C/20 放电、固定 OCP 与固定 BOL 本征参数，只识别相对 `LLI/LAM_NE/LAM_PE`；不得重新识别 `eps_s` 或 `theta`。
- `src/degradation/` 必须提供可独立测试的五机理耦合模型：SEI、干涸/电解液损失、析锂-剥离-死锂、LAM、颗粒开裂及裂纹面 SEI。
- 机理依据为 DOI `10.1038/s41467-025-57968-3`，参考实现来源为 Zenodo `14995785`。
- 25°C 十颗电芯共享一组 7 维退化参数：SEI diffusivity、SEI partial molar volume、dead-lithium decay、plating rate、positive LAM、negative LAM、negative cracking。
- SEI activation energy 与 negative-diffusivity activation energy 在 25°C 阶段冻结，进入 45°C 阶段后再解冻。
- 标定采用信息先验 + 主动代理辅助贝叶斯反演；最终候选必须回到真实 P2D 验证。
- 观测损失的五通道为 `[SOH, R, LLI, LAM_NE, LAM_PE]`。先逐通道归一化；全局权重默认冻结。若后续学习权重，只允许无约束 logits 经 softmax 归一化并加弱正则，不得与噪声尺度绑定。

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
- VITO RPT/诊断约每 250 圈或按实际源 checkpoint 发生。RPT 之间代理逐圈传播；不得把代理输出当成新观测自我校正。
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
