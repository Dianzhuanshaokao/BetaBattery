# BetaBattery MSCC 引擎开发规范

本文件定义 MSCC 开发分支的科学合同、接口边界和工程要求。项目概览与技术路线见 [README.md](README.md)；当前任务见 [Workthrough.md](Workthrough.md)；成果与验证见 [Achieve.md](Achieve.md)。作业、训练和逐曲线结果由对应 results 索引维护，不写入本文件。

## 1. 项目范围与基本要求

- 以 JOULE LG INR18650-MJ1、25 °C 为数据基础，结合 11D 等效初态与 7D 退化参数构建 MSCC（多阶段恒流充电）仿真及强化学习环境。11D 初态、7D 动力学和控制协议的职责须分开定义。
- 接受均质模型与真实电芯之间存在差距；真实 Q–V 的逐项拟合不作为 MSCC 开发前置条件。仍须记录模型假设、求解失败和适用范围，不把差距笼统当作具体数值故障的根因。
- Joule 数据已参与开发，统一称为 `Joule-adapted`；真实电芯按整电芯划分，不追溯称外部盲验证。曲线拟合不能证明 11D/7D 参数真值、模型适用性或可辨识性。
- `data/LG_MJ1/` 为主数据入口；`data/VITO_MJ1/` 保持独立来源身份，不能合并同编号电芯或迁入 Joule。VITO 45 °C、Oxford/Kokam、LG M50T、XJTU、Pouches 不作为默认参数源。
- 区间辨识须使用本 cell、本 RPT 的 11D 起点及相应协议；不得跨电芯借用演化态。MSCC 使用的未知机理隐态、储液池和准备状态须显式标注假设，不声称由 11D 完整恢复。
- **禁止强绑定、SHA、门禁及过度防御性开发。** 不新增源码/工件哈希、历史作业身份绑定、审批字段、预算放行门或复杂替身验收层；使用普通参数、明确路径、必要测试和实际运行证据。保留求解失败、非有限值、物理有效性及协议完成判断。

## 2. 数据证据与输入合同

1. 官方主数据为 Mendeley `10.17632/p5vbbytz3x.1`；discharge 分卷来自 Zenodo `10.5281/zenodo.17844207` / 官方代码 v1.0.4。记录公开来源、源成员路径与 cell/RPT 身份；原始文件只读，不引入 SHA 绑定。
2. Joule discharge 数据范围为 405 条 Q–V：81 颗 × 名义 100/200/300/400/500 圈。没有 fresh/F 完整 Q–V；fresh 容量/松弛资料不能冒充 BOL 放电曲线。
3. Q–V CSV 没有实测 I、时间、Step、温度字段。retention 是逐圈总容量，松弛表是局部时间/电压，不是完整 ageing 电流历史。不由容量/0.35 A、行号或名义协议生成“实测时间”，不拼成精确寿命轨迹。
4. 完整 CC-CV 编码须采用 `(100,2)`、`float32` 观测：源 Q 从 0 到末端均匀取 100 点，在线性 Q 轴插值 V，通道为 `[Q_Ah/3.5,(V_V-2.5)/1.7]`；网络显式展平 200D。不按自身容量归一化、不裁剪电压、不给实测加噪声。
5. 缺起点/容量复位曲线须保留源记录与未编码原因，不修剪拼接。cell 67/74/75/78 的100→200区间因 RPT100 `capacity_reset`/`nonzero_capacity_start` 且无可用11D起点，须标为 `excluded` 并保留在预期全范围中。retention 差异须保留备注，使用曲线自身 Q–V，不借表值补齐。缺失 LLI/LAM 不填零、不插值、不前向保持、不跨 RPT/电芯借用。
6. `data/LG_MJ1/cleaned/` 不作为标准 SBI 或真实长期时钟入口；规则赋电流、合成时钟、估算 throughput 或裁尾产物不能冒充实测。不得自动重写该目录，重建清洗 schema 须独立确认。
7. 数据电流符号为充电正、放电负；PyBaMM 边界显式转换。Joule 的 2C、10 s 脉冲与 VITO 的首个有效 1C、30 s 脉冲不是同一 R 定义；Joule adapter 必须保留 SOC、准备倍率、静置、端点和 source ID 后再比较。

## 3. 11D SBI 与固定物理模型

### 3.1 固定量

唯一同构参数化为 `configs/cell_specs/lg_mj1_spec.py`：固定本地 Si–graphite/NMC811 OCP，不替换为 O'Kane/Marquis，不增加自由 OCP 电压偏置或坐标变换。

- 额定容量 3.5 Ah；温度 298.15 K；电压 2.5–4.2 V；面积 0.076 m²。
- 负极/正极/隔膜厚度 85/72/15 μm；颗粒半径负极/正极 7.5/3 μm。
- 固定孔隙率负极/正极/隔膜为 0.27/0.36/0.393；最大固相浓度为 42102/50975 mol·m⁻³；初始电解液浓度 1200 mol·m⁻³。
- 固相电导率负极/正极 100/10 S·m⁻¹、迁移数 0.38、Bruggeman 2.2、热力学因子 2、熵系数 0 保持现有定义。固定几何不等于固定活性物质体积分数 `eps_s`。
- SBI 快照正向模型采用恒定 SEI（总厚度 5 nm，以 R_f 映射膜电阻），不启用或标定 7D 老化。

### 3.2 顺序、坐标与范围

训练目标使用物理 prior；`configs/internal/sbi_0p1c.json` 仅作为作者独立 box 基线，不就地覆盖。

| 顺序 | 坐标 | 采样坐标 | 作者基线范围 | 已确认物理 prior 范围 |
| --- | --- | --- | --- | --- |
| 1 | D_s_n [m²/s] | log10 | [-16,-10] | 不变 |
| 2 | D_s_p [m²/s] | log10 | [-16,-10] | 不变 |
| 3 | k_n [(A/m²)(mol/m³)^(-1.5)] | log10 | [-8,-2] | 不变 |
| 4 | k_p [(A/m²)(mol/m³)^(-1.5)] | log10 | [-8,-2] | 不变 |
| 5 | D_e | linear | [0.3,6.0] | 不变 |
| 6 | sigma_e | linear | [0.3,2.8] | 不变 |
| 7 | R_f [Ω·m²] | log10 | [-5,-1] | 不变 |
| 8 | eps_s_n | linear | [0.4,0.9] | [0.4,0.73] |
| 9 | eps_s_p | linear | [0.4,0.9] | [0.4,0.64] |
| 10 | theta_n_init | linear | [0.473,0.873] | 原 proposal + 联合 OCV 硬域 |
| 11 | theta_p_init | linear | [0,0.3755] | 原 proposal + 联合 OCV 硬域 |

`D_s_n/D_s_p` 为固定固相函数的系数，实际 `D(sto)=D_s·(1.5−sto)^1.5`；`D_e/sigma_e` 为浓度依赖传输函数的无量纲缩放系数，不解释为恒定 SI 扩散率/电导率。`R_f` 为活性界面比膜电阻Ω·m²，经5nm映射到SEI resistivity，不是端口Ω。log10 量在解码时取 10 的幂，顺序不得改变。

定义 `D_geom={eps_s_n+0.27≤1, eps_s_p+0.36≤1}`，`D_OCV={2.5≤U_p(theta_p)-U_n(theta_n)≤4.2 V}`：
`p_phys(z)=p_author(z)·1_D_geom·1_D_OCV/Z`。这是原作者采样坐标中均匀 box 的联合条件化分布，不是裁剪样本或独立缩窄两个 theta；条件化后 theta 相关，边缘分布也会变化。不得用“先均匀 n，再均匀可行 p”替代而不说明分布改变。

不额外猜测粘结剂/导电剂最小份额、N/P 比或固定锂库存；不强制 OCV=4.2 V/窄满充带，不把首个带载电压当 OCV。求解成功、带载起始电压与协议终止分别诊断，不以 solver success 偷换科学 prior。物理 prior v1 登记在 `configs/sbi_0p1c_prior.json`，统一用于采样、域判断与解码；对 theta 保留联合 proposal、有限候选上限和 RNG 记录。执行证据见 [SBI_0.1C 结果索引](results/11D/README.md)。

### 3.3 初始状态与模拟观测

- 采用 **11D 准平衡等效状态**：theta_n/theta_p 是该次 RPT 放电开始时的有效均匀化学计量比；固相浓度为 `c_s,max·theta`，电解液均匀 1200 mol·m⁻³，温度 298.15 K。
- 电势由 DFN 代数系统在放电电流下求解；不硬赋端电压、不调用 `initial_soc` 覆盖 theta、不补造充电/CV/静置历史。该状态不是证明电芯充分静置或新鲜 BOL。
- 论文名义 forward 为 0.1C=0.35 A CC 至 2.5 V，再以 2.5 V CV 至 0.05C=0.175 A。实测没有可靠切段字段，因此模拟和实测都按完整 CC-CV Q–V 比较。
- 名义 RPT 准备包含 SOC 40–80% 脉冲序列，随后充至 4.2 V 并 CV 至 0.05C，再做 0.1C 完整放电。Rest1/Rest2 属于 SOC 脉冲步骤，不是已证实的完整放电前静置；Methods/S13 未给出额外长静置或精确换向等待，不能设为 0 秒或断言梯度已消失。官方 v1.0.4 消费既有 Q–V，但未给出首行生成事件；Q=0 行不标记为 OCV、未加载或已加载。来源记录见 `results/11D/source_semantics/rpt_preparation/report.md`。
- DFN 诊断使用 Casadi safe、`rtol=atol=1e-3`、`x_n/x_p/r_n/r_p=20`、`x_s=10`。完成须到命名 voltage/current event；时长上限、非有限解或初始 event 失败均不算完成，失败不回填伪曲线。
#### 模拟与训练约束

- 模拟合同为 `configs/sbi_0p1c_simulation.json`：50,000 次固定尝试、失败不补抽、成功样本 90/10 划分。全局候选 ID 必须持久记账；已终止项不重跑；合并须等待全部 ID 终止且无配置异常，只将成功项映射入压紧数据集。保留完整轨迹、失败 traceback，并登记成功选择效应；不得按真实曲线残差筛样本或用训练 loss 代替验证。执行与数据集证据见 [SBI_0.1C 结果索引](results/11D/README.md)。
- 训练输入为确定性 DFN 的 200D observation / 11D theta。SNPE/NSF 配方由 `configs/sbi_0p1c_posterior.json` 控制。`validation_fraction=0` 通过外层 epoch 循环驱动 `NPE_C._train_epoch` 实现，round-0 loss 为 `-log q(theta|x)`；TARP 因物理区域掩码会改变统计量，保持 `UNSUPPORTED`。变更配方、网络或训练方法属于科学选择，须在变更说明和结果 README 中记录。
- 训练、评估和失败记录写入结果索引；不要求 SHA 清单、审批字段或预算放行门。物理有效性、有限性和协议事件检查保留。

#### 真实电芯评价与证据边界

- `configs/internal/sbi_0p1c_real_split.json` 冻结整电芯 57/12/12 开发/验证/测试划分；同一电芯的所有 RPT 始终同组。真实曲线不是有 11D 参数真值的训练对，也不能追溯称作盲测。
- posterior 评估、单曲线反演与全量闭环是描述性证据。无参数真值时不得据曲线重合度声称参数正确、模型适用性或 11D 可辨识性；这类报告必须保持 `parameter_truth_available: false`、`verdict_emitted: false`。
- Q–V 原始记录缺少实测时间、电流及可靠阶段字段；RPT 准备/静置和 Q=0 首行事件未完全确认。不得从容量、名义倍率、行号拼接精确寿命波形，不将 Q=0 解释为 OCV，也不将没有误差模型写成“实测无噪声”。来源和实际结果见 [SBI_0.1C 结果索引](results/11D/README.md)。

### 3.4 循环工况与 RPT 对齐 Joule MJ1 原文

用于 Joule 数据对照的老化循环和 RPT 必须使用 Kim et al., Joule 10, 102343 (2026) 的原文协议，DOI `10.1016/j.joule.2026.102343`，数据集 Mendeley DOI `10.17632/p5vbbytz3x.1`。已发表测试在恒温箱中保持 25 °C（Methods，印刷第 11 页 / PDF 第 12 页）。额定容量 3.5 Ah。本条不把名义协议对齐写成 `scientific_acceptance: true`；MSCC 控制协议另遵循 §5。

循环充电是两段 CC–CV。Methods 先设计九种首段：恒流 0.5C、1C 或 2C，截止电压 3.8 V、3.9 V 或 4.0 V，再恒压到 0.1C。81 颗电芯数据集只保留三个代表（Table S19，PDF 第 57 页；Table S1，PDF 第 44–46 页）：M 为 0.5C→3.8 V，D 为 2C→3.9 V，H 为 2C→4.0 V。1C 首段只属于这九种筛选设计，不是这 81 条序列的工况代码。第二段为 0.5C 恒流到 4.2 V，恒压到 0.05C。放电为 1C CC–CV 到 2.5 V，截止电流 0.1C。cell 1 的五段为 DMMMM。RPT 每 100 圈一次。

RPT 在 40%–80% SOC、步长 2.5%（17 点）取点，截止电压用新鲜电芯该 SOC 的对应电压。Figure S13（PDF 第 30 页）的时间剖面是分模式整段：先做完全部 0.1C 点（0.1C 充电 → Rest1 10 min → 2C 放电脉冲 10 s → Rest2 20 min），再以 0.1C CC–CV 充到 4.2 V（CV 截止 0.05C）并按同一 CC–CV 参数放到 2.5 V；然后做完全部 0.5C 点（Rest1 为 30 min，脉冲相同），满充/满放的 CV 截止为 0.2C。Methods 中“每个 SOC 点先 0.1C 再 0.5C”与 S13 对照后，执行顺序以 S13 的两段剖面为准。SBI 使用的 Q–V 是其中 0.1C 模式的完整放电。

为与 25 °C 数据对比而做的实测补测（10 °C、40 °C）沿用同一循环和 RPT 协议。所附论文只写明已发表测试为 25 °C，没有记载这两档温度的数据；此句约束补测，不把 10 °C 或 40 °C 写成已发表数据集的温度。

## 4. 7D 退化机理与信息先验

`configs/mj1_li2025_7d_informative_prior.json` 是 7D prior 的权威来源，不因数据集或控制协议变化而改维度、顺序或数值。机理覆盖 SEI、干涸/电解液损失、析锂/剥离/死锂、正负极 LAM、颗粒开裂及裂纹面 SEI；依据 Li et al. (2025)，DOI `10.1038/s41467-025-57968-3`、Zenodo `14995785`。

所有正参数在 log10 坐标采用有限支撑三角分布，Table-3 五耦合 best-fit 为众数而非均值，`Full_Exp2_NC_SA` LHS 边界为端点：

| 顺序 | 参数 | log10 下界 | log10 众数 | log10 上界 |
| --- | --- | ---: | ---: | ---: |
| 1 | SEI lithium interstitial diffusivity [m²/s] | -20 | -18.008423 | -17 |
| 2 | SEI partial molar volume [m³/mol] | -4.522879 | -4.282255 | -3.920819 |
| 3 | dead-lithium decay [s⁻¹] | -7.60206 | -7 | -5.60206 |
| 4 | plating rate [m/s] | -10.60206 | -10 | -8.60206 |
| 5 | positive LAM proportional term [s⁻¹] | -18 | -17.525828 | -8 |
| 6 | negative LAM proportional term [s⁻¹] | -18 | -8.546775 | -8 |
| 7 | negative cracking kcr（源参数律） | -25 | -24.276558 | -20 |

- prior 抽样与坐标转换共用登记值；Torch 密度针对 log10 坐标，调用者显式提供 Generator，不另加物理坐标 Jacobian 或未经确认的相关结构。
- LAM 使用 PyBaMM `Positive/Negative electrode LAM constant proportional term [s-1]`，不用旧 `[m.m-1]` 代理。负极 kcr 注入显式温度函数，不硬编码裂纹常数或擅自重标单位；25 °C 冻结 SEI 与负极扩散活化能。
- MJ1 ageing 所需的固定力学、析锂参数及初态假设须注明来源，不从 M50/O’Kane、VITO 或旧工厂默认值自动补齐。11D RPT 有效参数与 7D ageing 参数不是同一 posterior，DVA 不覆盖 SBI eps_s/theta。
- 跨电芯共享/分层结构须依据目标任务单独定义，不将 VITO 十颗共享结构直接外推至 Joule。
- 观测顺序为 `[SOH,R,LLI,LAM_NE,LAM_PE]`，每通道独立 mask；缺测 LLI/LAM 不置零、不插值、不前向保持、不跨 RPT/电芯借值。脉冲电阻须保留 SOC、准备倍率、静置、端点及来源，取样时刻未经核实不得称为10秒末端值。VITO Student-t 误差模型不直接迁作 Joule likelihood。
- 名义 M/D/H 仅支撑标明假设的前向研究，不作为公开连续 ageing waveform；未知 RPT 准备、静置、日历时间及退化不假定已知或为零。后验候选须通过实际 P2D 验证，代理拟合不替代前向证据。
- 区间条件模型的特征轴和数据行映射以 `interval_index.json` 为准。后验验证选实际样本 `draw_index=0`，不用 posterior mean 或真实曲线残差选优；验证候选根与训练候选根分离，不能 collect 回训练集。
- 相邻区间评价须保留81×4=324项预期范围，excluded 与失败不移出分母；终点完整 CC–CV Q–V RMSE≤30 mV、容量相对误差≤10%为开发判据，起点偏差与区间容量变化误差另列。只有全部预期区间完成且逐项通过，才可称该批全范围通过；这不构成参数真值，也不作为 MSCC 开发前置条件。
- 名义 RPT 电压代理遵循 `configs/internal/joule_mj1_rpt_protocol.json`：Fresh 两倍率各17个首行电压作 CC 截止代理，实际 SOC 作为响应；通常两 mode 共144步，区间起点从有效0.1C放电初态执行剩余74步，未执行前缀显式标注。0.1C容量观测与完整 RPT 完成分开；必须完成整场 RPT 才可续接 M，source_matched 与停止/取样事件资格不擅自升级。
- PyBaMM 26.4.3 的空间平均修正在项目内 `src/degradation/joule_mj1_spatial_average.py::corrected_spatial_averages` 实现，不编辑安装环境。区间仿真沿用既定 IDAKLU、分量容差和物质体积孔隙率；不得借接口重构改变 solver 或物理模型。

## 5. MSCC 与强化学习目标合同

### 5.1 基础引擎与环境要求

- 引擎必须执行真实 MJ1 11D + 7D P2D，不调用旧工厂的0.74 Ah、等长分段、经验退化、伪初始化或无权重代理作为替代。
- SOC 以额定3.5 Ah计量：实际0.1C CC–CV放电至2.5 V/0.175 A的终态定义为计量零点，累计净充入电量除以3.5 Ah。倍率电流也按3.5 Ah换算；不得用实测或模拟容量重新归一化SOC，不将11D放电初态直接标为100% SOC。
- 准备过程由11D有效初态与显式7D隐态执行完整0.1C放电，再以0.5C充到10%。每轮MSCC后以1C放电回10%，不额外静置。所有准备/放电过程的时间、状态与退化单独记账，不修改或重建均匀化学计量比。
- 四段动作与CC/CV边界沿用下述合同；80%前触及4.2 V须报告协议不可行，达到时长上限或求解错误不记作完成。两种动作可以从同一准备态独立分叉；各分支连续保持原生P2D状态，禁止分叉回写。
- 使用25°C等温模型及既定7D物理和solver设置。温度结果只能解释为等温条件，不宣称热安全验证。
- 最小Gymnasium环境须提供reset/step、真实可提取的观测、状态续接、终止/截断、完整轨迹与失败信息。reward明确为0，并标明奖励未启用；输出原始充电时间、退化及违规信息，不引入尚无有效权重的belief、SafetyShield、SAC、代理或RUL。
- 缺失的电阻/特权量不得填0冒充物理观测；观测含义、单位、可用性与计量基准须在接口中明确。不能把10D belief或未来21D代理合同冒充首版环境已经恢复的状态。
- CLI、配置和Slurm负责显式选择11D来源、7D向量、动作及输出位置；重复运行拒绝覆盖。实际验证保留成功、不可行、求解失败及未尝试阶段，不自动重试或更换候选。

### 5.2 后续学习与控制合同

本节规定引擎、环境及后续 Stage B–F 的目标接口和评价要求。MSCC 控制协议与 Joule 数据采集协议必须区分；代码、数据和验证须按以下合同对齐，不凭骨架或历史运行宣称实现完成。热阈值、时间尺度、数据规模等未冻结科学选择须在对应开发任务中明确。

- P2D 状态为 9D：`[SOH,R,T,throughput,LLI,LAM_NE,LAM_PE,SOH_trend,R_trend]`；Actor 信念为 10D，即九维均值加 `uncertainty_score`；另行保存 9D `belief_std`。信念分数为各维标准差除以当前主线训练集的 q95−q05 后取 RMS，不能直接平均不同单位。
- 动作 4D=`[C1,C2,C3,C4]`，SOC 10→20→40→60→80%，ΔSOC=`[.10,.20,.20,.20]`，Cmin=`[.5,.5,.5,.5]`，Cmax=`[2,2,1.5,1]`。80% 后 I≤C4 到 4.2 V 再 CV，90% SOC 或 0.175 A 先到即停；80% 前到 4.2 V 不可行。此控制协议不是 Joule 数据采集协议。
- 特权观测为 6D：`[negative_electrode_potential_v,delta_l_sei,cs_surf_ne,cs_surf_pe,delta_phi_e,delta_temp_core_surf]`。端电压须≤4.2 V，负极电位须≥0 V（相对于 Li/Li+）；旧 `eta_plating` 只可出现在显式迁移层。
- 代理输出为 21D，即 ΔP2D 状态 9D、诊断量 3D、风险量 3D 和特权观测 6D；不把不确定度设为第 22 个目标。LLI/LAM 增量须非负；没有有效权重时不得退回经验公式。
- 完整 P2D 主干/反事实按父轨迹 70/15/15 切分，分叉不回写、不泄漏；验证 1/10/100/250 步 rollout。旧 VITO 的六层、6000 主干/120000 分叉是后线设计，不自动套用 Joule；规模、M/D/H 分层及激励方案须单独确认。
- 真实 RPT/真实 P2D 锚点才能更新 belief，代理不能自造观测。未来完整执行的 RPT 时间/退化单独记账；未知源 RPT 退化不假定已知或为零。
- SafetyShield 保持热/电压/负极电位 99% 联合机会约束；时间单侧 t_10→90≤τ_max。Joule/P2D 1C 基线、热阈值及尺度须确认后冻结，不借用 VITO 数值。最小动作仍不安全时先 0 A 暂停/再估计，仍无解则 no_safe_fast_charge；目标干预率<5%、无常态无解、P2D false-safe=0。
- SAC 保留三套权重：balanced（.5,.5）、life-first（.7,.3）、time-first（.3,.7）。奖励为相对寿命损失和充电时间的负加权和，安全代价单独计算。`s_life`/`s_time` 只从当前主线 P2D 1C 训练集计算；每个 batch 含 50% P2D 离线样本和 50% 代理模型在线样本，并明确记录样本来源。
- RUL 通过重复执行候选动作并进行粒子模拟，估计达到 80% SOH 的剩余寿命，并抽样使用 P2D 验证；禁止采用线性 `(SOH-80)/ΔSOH` 外推。Actor 输入为 14D、teacher 输入为 20D。只有人工截断时使用尾部价值 `V_tail`，不把它混入即时奖励。`H=N_ref`、`γ=clip(1-1/N_ref,.995,.9995)`；`N_ref` 必须有合格 EOL 证据，不能把 Joule 的 500 圈终点当作 EOL；`r_EOL` 为可行单圈代价的负 q99。令 `h=H-t`、`n=min(RUL,h)`，则 `V_tail=E[r_alive_bar(1-γ^n)/(1-γ)+1_(n<h)γ^n r_EOL(1-γ^(h-n))/(1-γ)]`；正常达到 H 时该值为 0。
- Stage F 比较六种策略：0.5C CC-CV、1C CC-CV、无约束 SAC，以及 balanced/life-first/time-first 三种安全 SAC。统一终止边界，报告寿命、时间、Pareto、安全性、shield 介入、false-safe、保真度和策略排序；保留三种安全策略，默认依据 P2D Pareto 前沿膝点选择。

## 6. 文件组织与文档维护

### 6.1 最小且一致的文件结构

- 新文件先确定唯一职责和稳定入口，再创建；通用 Joule 文件用 `joule_mj1_<purpose>`，0.1C SBI 用 `sbi_0p1c_<purpose>`，Python/JSON/脚本采用 ASCII lower_snake_case，测试与模块对应为 `test_<module>.py`。
- 禁止无语义的 new/final/latest2/test2/tmp 副本或多套功能相同入口；版本写 metadata/Git，独立运行以 Slurm job ID 或稳定语义名区分。文件名、目录名及输出路径组件严禁包含日期/时间戳式 run ID（如 `20261007T145440Z`）；时间只写入 manifest 等 provenance 元数据。用户指定 `results/11D/`、官方 raw 名称与已有稳定接口为保留例外，不为美观批量改名。
- `src/` 放可复用计算，`scripts/` 放薄 CLI，`tests/` 是唯一测试目录，不另建 test/。探针/临时实现隔离在 `src/template/`、`scripts/template/`、`tests/template/`、`slurm/template/`；active 代码不得 import 或调用这些目录。`data/` 放源数据、source manifest、稳定的审核派生输入和清洗产物；当前唯一明确纳入 Git 的派生输入为 `data/LG_MJ1/observations/`。`configs/` 放运行合同，`results/` 放模拟、posterior、评估等科学运行产物，`scratch/` 放临时/撤回产物，`slurm_logs/` 放日志。
- `docs/` **只存放与项目相关的文献**；设计/计划写正式 Issue、AGENTS/README 或本地 `.superpowers/specs/`、`.superpowers/plans/`、`.superpowers/sdd/`。不得用整体忽略 docs 掩盖错放文件。`.superpowers/` 被 `.gitignore` 整体忽略，是**本机专用的设计工作区**：AGENTS/README 里形如 `.superpowers/specs/...` 的引用是有意写给本机读者的指针，在 clone 里解析不到；需要对外可见的内容必须在提交的 AGENTS/README/results 索引里复述或摘要，不能只留一个本地路径。
- 大数组、raw、日志、环境、scratch 不入 Git；results 默认忽略，检查点仅显式选择小型报告/审计/索引，禁止整目录 force-add。小型源 manifest 可提交，运行机私有绝对路径不是可移植合同。

### 6.2 功能状态与防止过度编辑

- 功能状态和验证范围写入 `Achieve.md` 或结果索引；`AGENTS.md` 只放项目要求，根 `README.md` 只放概览、路线、目录与用法。未开发功能不能因目录、类名或骨架存在就标为完成。
- 同一功能只有一份权威合同与入口；局部 AGENTS 只定义模块边界，不复制长运行历史。废弃入口明确 legacy，不继续和新入口双向维护。
- 不为未来可能需求扩建泛化框架、配置开关或重复文档；先交付当前最小可验证功能。改动必须关联当前任务/失败证据；范围外的问题先登记，不能顺手覆盖用户工作。
- 状态变化、接口/物理合同变化同步根双文档与受影响局部规范；已确定但代码未实现的差距必须可见。

### 6.3 每轮收尾的清理责任

- 每轮检查本轮新增/修改的 scripts、tests、results、scratch：列清路径、用途、状态、依赖、体量与保留/归档/删除决定；不要等到目录不可导航才清理。
- tests 只保留活跃行为或明确 legacy 回归；重复/撤回的临时测试在确认依赖后收束。一次性审查代码不积累成长期 CLI。
- results 保留每个有效检查点的一份索引、可审阅报告和必要数值证据；失败运行保留可诊断原因，不重复复制 raw/相同数组。历史快照标明时间/状态，不冒充 latest 结论。
- scratch 不是稳定运行依赖；已结束任务的临时文件应在无依赖且可恢复的前提下及时清理。作者源码 SHA 仅作登记 provenance，不得作为运行时强绑定要求；解包输入须显式 `--extracted-root`，不读取历史 verification 中的本机路径。删除或重布置解包缓存前须确认源输入依赖，不按文件名推定可删除。
- 清理须先完成只读清单与依赖核查，再按已确认范围小批归档或删除并登记原路径。禁止对工作区根、raw、全部 results/scratch 或未知用户文件做递归清除。
- 清理后验证引用、适用测试与 Git diff；说明删/移了什么及恢复方式。清理授权限于明确范围。

### 6.4 兼容与退役要求

- 退役代码不作为默认输入或活跃入口；恢复前按适用合同重新验证，不将旧数据集的结果迁为 Joule 结论。
- 退役与恢复的逐文件历史通过 Git 查询；运行证据由 results 索引维护，根文档不重复保存清单和时间线。
- `Workthrough.md` 只保留当前任务的目标、步骤和未决事项；`Achieve.md` 只保留仍有用途的成果入口、验证范围与限制。及时移除过时流水，不为精简文档新建平行历史副本。

### 6.5 结果保留与清理

`results/` 按领域分为 `11D/`、`7D/` 和 `legacy/`；训练/仿真运行各占一个子目录，配对信息写在该目录 README。训练后的模型文件统一放在项目根 `model/11D/`、`model/7D/`，`results/` 不复制权重。`results/` 运行产物默认由 Git 忽略，小型索引和报告可显式纳入版本管理；Joule Q–V 编码输入在 `data/LG_MJ1/observations/`。不得删除保留的模拟轨迹或历史证据。

## 7. 开发、路径与 HPC 执行

- 分支实现与测试由 GPT-6-Luna、max 推理档位执行，主会话负责接口协调、整合与决策。各执行者只修改所属路径，保留其他人的改动；不得擅自更换执行模型。
- 科学模型、prior、状态/动作、噪声/loss、切分、solver 等关键选择须用户确认；已确认的 §3/§4 合同不得被历史实现覆盖。需要子代理先获用户明确许可。
- 计算/数据工程严格 RED→GREEN→REFACTOR；错误诊断读取完整 traceback，失败不造值。完成前运行相关测试、diff-check 与文档一致性检索；结果须区分本次验证/历史证据。
- 修改前检查分支、工作区和索引；保留用户未提交改动，禁止破坏性 Git。提交显式列路径，排除无关修改；push/Issue 外部写入另行授权。
- `src/` 禁止硬编码用户 home 路径，应使用相对项目根目录或 `BETABATTERY_DATA_DIR`/`BETABATTERY_RESULTS_DIR`。CLI 应提供适用的 `--data-root`、`--config`、`--output-dir`；重复科学输出须拒绝覆盖，或先暂存再原子发布。
- CPU 仿真在 `CPUcompute` 分区运行，GPU 训练在 `GPUcompute` 分区运行；耗时计算不得在登录节点执行。项目使用 `pp` 环境和 `PYTHONPATH=src:.`；不要添加 `rtk proxy` 前缀。
- 在 Slurm 脚本中添加 `module load` 前，先用 `module avail` 或 `module spider` 核验模块。按集群实际可用项使用 `gnu9`（不是 `gcc`）、`Miniforge/3` 和 `cuda/11.5`。GPU 作业须核验 PyTorch 与 CUDA 的兼容性。
- Slurm 日志 slurm_logs/%x-%j.out/.err；提交前保证目录存在。RealMemory 限制用 --mem=0 或省略；节点健康以实时检查为准，历史资源选择不转化为未来默认。
- 数值作业省略过紧 --time 或采用宽裕上限；不得自动复用已消耗预算。写 /data/lab/simulation/BetaBattery 前核验创建、临时写探针和≥5 GB 空间，失败回退 results 并告警；不要直接创建 /data/lab 顶层。
- 数据局部规范见 `data/AGENTS.md`、`data/LG_MJ1/AGENTS.md` 和 `data/VITO_MJ1/AGENTS.md`；模块规范见各 `src/` 子目录的 `AGENTS.md`。局部规范继承本文件，历史实现不能覆盖当前主线合同。

## 8. 文档索引

| 文档 | 用途 | 链接 |
| --- | --- | --- |
| 项目说明 | 项目概览、技术路线、目录与用法 | [README.md](README.md) |
| 配置要求 | 配置职责与科学参数 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据要求 | 数据集身份、摄取与存储 | [data/AGENTS.md](data/AGENTS.md) |
| 校准要求 | 11D/7D 校准模块边界 | [src/calibration/AGENTS.md](src/calibration/AGENTS.md) |
| 退化要求 | DFN、循环与 RPT 模块边界 | [src/degradation/AGENTS.md](src/degradation/AGENTS.md) |
| 结果索引 | 运行产物与证据入口 | [results/README.md](results/README.md) |
| 当前任务 | 目标、步骤与未决事项 | [Workthrough.md](Workthrough.md) |
| 成果摘要 | 交付物、验证范围与限制 | [Achieve.md](Achieve.md) |
