# AlphaLIB（BetaBattery）工程规范

本文件只定义 BetaBattery 项目范围内的数据边界、科学参数、强类型合同、实现状态和本地开发/HPC 规则；跨项目协作流程遵循全局 `AGENTS.md`。根 `README.md` 面向项目概览、目录、环境/用法和文档入口；逐作业结果以 `results/11D/README.md` 为准，清理/迁移历史保存在 `Achieve.md`。当前主线为 **JOULE LG INR18650-MJ1、25°C 的相邻 RPT 区间 7D 参数辨识**。11D SBI 为初态与特征来源；Stage B–F 保留为后续范围。

## 1. 主线与数据边界

- 项目主线为 JOULE 提供的 LG INR18650-MJ1、25 °C 数据，入口 `data/LG_MJ1/`；当前研究任务为每个 cell、每个相邻 RPT 区间的 7D 参数辨识；完整 CC-CV Q–V 的 11D SBI 只提供起点有效初态和端点特征。根 README 维护实施状态摘要，逐作业证据见 `results/11D/README.md`。
- Joule 数据已参与开发，称为 `Joule-adapted`，不得再称同一数据集的外部盲验证。真实电芯按整电芯划分；闭环曲线没有 11D 参数真值，曲线拟合不能作为参数真值、模型适用性或可辨识性验收。
- `data/VITO_MJ1/` 是后线证据库：保留数据、来源身份和结果，不移入 Joule、不覆盖，也不把两来源同编号电芯视为同一实体。其旧生产者/消费者代码已退役，退役清单和恢复点见 [Achieve 历史记录](Achieve.md#2026-10-13-joule-实现退役记录)。
- VITO 45 °C、Oxford/Kokam、LG M50T、XJTU、Pouches 等不是当前默认输入或参数源；旧代码默认值属于迁移差距，不反向定义主线。
- 7D prior 的坐标转换和 PyBaMM 参数适配已有实验性组件实现及测试；完整 MJ1 ageing 参数集、Joule 五通道观测、训练后的共享 interval posterior、全寿命数据工厂与 Stage B–F 验证仍未验收。Stage B–F 相关骨架不代表已实现。cell2/RPT400→500 pilot已完成为开发证据；用户随后正式授权每个320个ready区间各8个候选（2560固定尝试、失败不补抽）及模型训练/P2D验证，4个excluded key继续留在324范围。

### 当前开发路线与限制（2026-11-08）

1. 对每个 cell、每个相邻 RPT 区间，使用该 cell 起点 RPT 的 11D SBI 等效状态和区间 M/D/H 协议。11D 无参数真值，只作为初态；每个区间独立初始化，不以 cell 1 的演化态代替其他 cell/RPT。
2. 每个 7D 候选从起点 RPT 跑 100 圈到终点 RPT。RPT 与 trajectory 的 cell、协议历史、起终点和 Fresh 参考必须可参数化；未知机理隐态/储液池使用显式假设，不能称为由 11D 完整恢复。
3. 用户已授权训练通用条件模型：输入端点 Q–V、容量、11D 特征与协议参数，输出该区间 7D 向量。当前433D模型接口为experimental，尚无正式interval权重或posterior；协议当前为 M/D/H，后续替换为多阶段恒流充电；尚未开发的模型/特征不得标为已实现。
4. 验证从同一 cell 起点 11D 初态按同一区间协议跑 100 圈，比较终点完整 CC-CV Q–V 与容量误差。必须全部 cell/区间完成并逐项通过才算总任务完成；失败/缺测单列，不能仅以已完成子集或平均误差替代。曲线通过不等于 7D 参数真值。
5. **禁止强绑定、SHA、门禁以及过度防御性的开发和验证行为。** 不新增源码/工件哈希、历史作业身份绑定、审批字段、预算放行门、复杂预检或替身验收层；使用普通参数、明确路径、必要测试和实际运行证据。保留求解失败、非有限值、物理有效性和协议是否实际完成的必要判断。历史记录中的 SHA/审批/门控描述只解释历史，不约束当前开发。

### 最新正式执行授权与恢复约定

2026-11-08用户已批准正式P2D仿真和模型训练，首批320个可用区间各8候选，共2560固定尝试、失败不补抽。原324范围/4排除项保留，容量10%与Q–V30mV不变。该新授权取代历史“本轮不运行新P2D/训练”的限制，不新增批准字段或预算门。执行模型仍为用户确认的GPT-6-Luna/max；此前usage-limit暂停现已恢复，继续续接各owner工作树与已确认范围，不切换模型。A已生成candidate_plan与array分块；代表M/D/H task提交由B负责，训练由B wrapper负责，训练artifact与完整campaign结果尚未完成。主会话只中转决策，不把plan或接口检查当作正式训练/P2D完成。

### 当前执行安排与开发判据

用户已指定：按“SBI初态误差”作为本轮开发依据继续7D主线；这是用户确认的工作前提，既有40957只直接展示起点/终点重放偏差，未新增误差分解实验。容量相对误差开发阈值已由用户选择从1%放宽至10%，Q–V仍为30mV；保留原始误差、起点偏差和区间容量变化量，历史1%产物不改写。开发标准通过不等于参数真值。用户已批准正式P2D仿真与模型训练，首批320个ready区间各8个固定尝试（共2560，失败不补抽）；4个excluded区间留在expected324中并以missing/incomplete汇总，不予替补。实际训练和P2D阵列尚未完成，按候选→SBI endpoint features→collect→train→观测query→实际posterior draw_index0→独立P2D→全324汇总的依赖链续接。draw选择使用真实样本，不用posterior mean或拟合残差选优；后验验证candidate root与训练candidate root分离。

主会话仅负责信息中转、接口协调和决策；实现及测试交给GPT-6-Luna / max（用户明确确认的执行型号与档位）。隔离工作树及职责见[本地worktree索引](.claude/worktrees/README.md)，该入口为本机执行工作区，不随clone交付；必要结果仍在本文件、README和双文档登记。分工为区间数据/候选工厂、通用条件模型、闭环验证。既有7d-closed-loop旧工作树保留，不覆盖。执行者不撤销其他人的工作，只修改所属文件；接口变化由主会话中转。正式P2D/训练已获明确授权，不重复询问授权；候选规模、失败策略和依赖顺序固定如上，尚无正式任务提交/训练结果。

本轮入口为 `scripts/joule_mj1_7d_interval_pilot.py`，配置为 `configs/joule_mj1_7d_simulation.json` 的 `interval_pilot`；结果见 [区间 pilot 索引](results/7D/interval_pilot/README.md)。

数据/campaign/pilot代码与入口已整合；A的正式plan登记81×4=324个预期相邻区间、320项`ready`、4项`excluded`，并生成2560任务表。`ready`只表示端点输入可用，不表示100圈候选数值完成；候选状态在候选记录中，只有调用方显式提供`forward_dir`才交给验证器核查JSON/NPZ与命名事件。4个excluded key（cell 67/74/75/78的RPT100→200）因RPT100 `capacity_reset`/`nonzero_capacity_start`、没有可用11D起点而保留未完成原因，仍属于324项预期范围。模型loader现使用`interval_index.json`作为特征轴/数据行权威manifest。主根前期236项及本轮validation/query定向14项检查通过；实际candidate outputs/collect/training artifact/P2D结果尚未完成，不能按plan或可用子集宣称全范围完成。

## 2. 数据证据与输入合同

1. 官方主数据为 Mendeley `10.17632/p5vbbytz3x.1`；discharge 分卷来自 Zenodo `10.5281/zenodo.17844207` / 官方代码 v1.0.4。记录公开来源、源成员路径与 cell/RPT 身份；原始文件只读，不引入 SHA 绑定。
2. 当前 discharge 包有 405 条 Q–V：81 颗 × 名义 100/200/300/400/500 圈。没有 fresh/F 完整 Q–V；fresh 容量/松弛资料不能冒充 BOL 放电曲线。
3. Q–V CSV 没有实测 I、时间、Step、温度字段。retention 是逐圈总容量，松弛表是局部时间/电压，不是完整 ageing 电流历史。不由容量/0.35 A、行号或名义协议生成“实测时间”，不拼成精确寿命轨迹。
4. 当前采用完整 CC-CV 的 `(100,2)`、`float32` 观测：源 Q 从 0 到末端均匀取 100 点，在线性 Q 轴插值 V，通道为 `[Q_Ah/3.5,(V_V-2.5)/1.7]`；网络显式展平 200D。不按自身容量归一化、不裁剪电压、不给实测加噪声。
5. 四条缺起点/容量复位曲线只保留源记录与未编码原因，不修剪拼接；当前区间 catalog 将对应 cell 67/74/75/78 的100→200区间列为 `excluded`，原因是 RPT100 `capacity_reset`/`nonzero_capacity_start` 且无可用11D起点；这些key仍留在预期全范围中。三条 retention 差异保留备注，使用该曲线自身 Q–V，不借表值补齐。缺失 LLI/LAM 不填零、不插值、不前向保持、不跨 RPT/电芯借用。
6. `data/LG_MJ1/cleaned/` 现有历史清洗器包含规则赋电流、合成累计时钟和估算 throughput，并截掉部分第二组松弛尾段；不作为标准 SBI/真实长期时钟入口，不自动重写该目录。Joule 清洗 schema 的重建需独立确认。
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

以下是已确认的训练目标 prior；旧 `configs/sbi_0p1c.json` 保留为作者独立 box 基线，不就地改为新 prior；历史证据见结果索引。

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

- `configs/sbi_0p1c_real_split.json` 冻结整电芯 57/12/12 开发/验证/测试划分；同一电芯的所有 RPT 始终同组。真实曲线不是有 11D 参数真值的训练对，也不能追溯称作盲测。
- posterior 评估、单曲线反演与全量闭环是描述性证据。无参数真值时不得据曲线重合度声称参数正确、模型适用性或 11D 可辨识性；这类报告必须保持 `parameter_truth_available: false`、`verdict_emitted: false`。
- Q–V 原始记录缺少实测时间、电流及可靠阶段字段；RPT 准备/静置和 Q=0 首行事件未完全确认。不得从容量、名义倍率、行号拼接精确寿命波形，不将 Q=0 解释为 OCV，也不将没有误差模型写成“实测无噪声”。来源和实际结果见 [SBI_0.1C 结果索引](results/11D/README.md)。

### 3.4 循环工况与 RPT 对齐 Joule MJ1 原文

仿真中的老化循环和 RPT 必须使用 Kim et al., Joule 10, 102343 (2026) 的原文协议，DOI `10.1016/j.joule.2026.102343`，数据集 Mendeley DOI `10.17632/p5vbbytz3x.1`。已发表测试在恒温箱中保持 25 °C（Methods，印刷第 11 页 / PDF 第 12 页）。额定容量 3.5 Ah。本条不把名义协议对齐写成 `scientific_acceptance: true`，也不新增数值预算。

循环充电是两段 CC–CV。Methods 先设计九种首段：恒流 0.5C、1C 或 2C，截止电压 3.8 V、3.9 V 或 4.0 V，再恒压到 0.1C。81 颗电芯数据集只保留三个代表（Table S19，PDF 第 57 页；Table S1，PDF 第 44–46 页）：M 为 0.5C→3.8 V，D 为 2C→3.9 V，H 为 2C→4.0 V。1C 首段只属于这九种筛选设计，不是这 81 条序列的工况代码。第二段为 0.5C 恒流到 4.2 V，恒压到 0.05C。放电为 1C CC–CV 到 2.5 V，截止电流 0.1C。cell 1 的五段为 DMMMM。RPT 每 100 圈一次。

RPT 在 40%–80% SOC、步长 2.5%（17 点）取点，截止电压用新鲜电芯该 SOC 的对应电压。Figure S13（PDF 第 30 页）的时间剖面是分模式整段：先做完全部 0.1C 点（0.1C 充电 → Rest1 10 min → 2C 放电脉冲 10 s → Rest2 20 min），再以 0.1C CC–CV 充到 4.2 V（CV 截止 0.05C）并按同一 CC–CV 参数放到 2.5 V；然后做完全部 0.5C 点（Rest1 为 30 min，脉冲相同），满充/满放的 CV 截止为 0.2C。Methods 中“每个 SOC 点先 0.1C 再 0.5C”与 S13 对照后，执行顺序以 S13 的两段剖面为准。SBI 使用的 Q–V 是其中 0.1C 模式的完整放电。

为与 25 °C 数据对比而做的实测补测（10 °C、40 °C）沿用同一循环和 RPT 协议。所附论文只写明已发表测试为 25 °C，没有记载这两档温度的数据；此句约束补测，不把 10 °C 或 40 °C 写成已发表数据集的温度。

## 4. 7D 退化机理与信息先验

保持 `configs/mj1_li2025_7d_informative_prior.json` 的 7D prior 不变，不因换数据集而改维度/数值。机理为 SEI、干涸/电解液损失、析锂-剥离-死锂、正负极 LAM、颗粒开裂/裂纹面 SEI；依据 Li et al. (2025)，DOI `10.1038/s41467-025-57968-3`、Zenodo `14995785`。

`src/calibration/joule_mj1_7d_prior.py`为同一注册prior的实验性Torch接口，密度针对log10坐标，调用者显式提供Generator；不重新登记数值/相关性。CPU接口验证范围与精度边界见[校准模块规范](src/calibration/AGENTS.md)。

本节同时约束 `src/degradation/` 的参数律实现（LAM 比例项、负极 kcr 温度函数、25 °C 活化能冻结等）。`src/degradation/li2025_7d_parameters.py` 已提供 prior 抽样/坐标转换、严格 PyBaMM 键映射和机理选项；对应组件测试不等同于完整 MJ1 ageing DFN、Joule 标定或 posterior 验收。当前 `get_base_params_mj1()` 仍是 11D BOL 参数底座，缺少老化模型所需键及若干固定力学/析锂参数；不得从 M50/O’Kane、VITO 或旧工厂默认值自动补齐。相关工厂/EOL 模块仍无活跃回归测试或 Joule 运行证据；7D 老化参数与 11D RPT 有效参数不是同一个后验。退役与恢复沿革见 [Achieve 历史记录](Achieve.md#2026-10-13-joule-实现退役记录)。

所有正参数在 log10 坐标采用有限支撑三角分布，Table-3 五耦合 best-fit 为众数（不是均值），`Full_Exp2_NC_SA` LHS 扫描边界为端点：

| 顺序 | 参数 | log10 下界 | log10 众数 | log10 上界 |
| --- | --- | ---: | ---: | ---: |
| 1 | SEI lithium interstitial diffusivity [m²/s] | -20 | -18.008423 | -17 |
| 2 | SEI partial molar volume [m³/mol] | -4.522879 | -4.282255 | -3.920819 |
| 3 | dead-lithium decay [s⁻¹] | -7.60206 | -7 | -5.60206 |
| 4 | plating rate [m/s] | -10.60206 | -10 | -8.60206 |
| 5 | positive LAM proportional term [s⁻¹] | -18 | -17.525828 | -8 |
| 6 | negative LAM proportional term [s⁻¹] | -18 | -8.546775 | -8 |
| 7 | negative cracking kcr（源参数律） | -25 | -24.276558 | -20 |

- LAM 直接使用 PyBaMM `Positive/Negative electrode LAM constant proportional term [s-1]`，不使用旧 `[m.m-1]` 代理；negative kcr 注入显式温度函数，不保留硬编码裂纹常数，不随意重标单位。
- 25°C 冻结 SEI 与负极扩散活化能。源/单位审计为 `results/7D/degradation_priors/li2025_7d_source_audit.json`。
- Joule 的跨电芯共享/分层 7D 结构尚待确认，不能直接将旧“十颗 VITO 共享一组”扩展为 81 颗结论。11D RPT 有效参数与 7D ageing 参数不是同一个 posterior；DVA 不覆盖 SBI eps_s/theta。
- 目标观测顺序保持 `[SOH,R,LLI,LAM_NE,LAM_PE]`，每通道独立 mask，仅在存在且来源合格时参与 loss。`data/LG_MJ1/observations/cell_1_ageing_observations.json`已冻结cell 1的逐圈容量、RPT容量与RPT100–400实际SOC对齐的源定义脉冲电阻部分通道；LLI/LAM为缺测mask，RPT500电阻排除，脉冲选中电压样点不是已核实的10秒末端。该快照不定义模型同口径R、误差尺度或7D likelihood。既有 VITO Student-t（ν=4、reference 对齐、逐通道尺度/等权）属于后线实现，不直接迁移为Joule科学合同。
- 名义 M/D/H 协议可支撑明确标注假设的前向研究，不是公开的连续 ageing waveform。RPT 准备状态、静置、日历时间及其退化未复原前，不称为真实长期精确重放/已识别 7D。最终候选须回到真实 P2D 验证。
- 名义RPT电压代理方法合同为`configs/internal/joule_mj1_rpt_protocol.json`：用已核验的Fresh两倍率各17个首行电压作CC截止代理，实际SOC保留为响应；通常两mode144步，区间起点RPT从有效0.1C放电起点执行剩余74步，未执行前缀显式标注。0.1C容量观测与整场完成后M续接分开，旧单mode放电或单批检查点不得放行下一M。source_matched及停止/取样事件资格保持false；该方法仅覆盖代码开发，不新增数值预算或训练。

安装版 PyBaMM 26.4.3 的空间平均问题使用项目内 `src/degradation/joule_mj1_spatial_average.py::corrected_spatial_averages` 修正；不编辑安装环境。当前区间入口复用现有 7D 固定参数、物质体积孔隙率、IDAKLU 与分量容差，不新增 solver 或物理模型选择。历史诊断与运行证据保留在 [7D 来源索引](results/7D/degradation_priors/README.md) 和 `Achieve.md`，不再作为新开发的流程门。

## 5. 后续 Stage B–F 目标合同（尚非 JOULE 完成结果）

以下为跨模块目标合同；实现或启动训练前须完成科学选择确认、测试和证据登记：

**本节是目标合同，仓库内的骨架代码尚未验收。** `src/{control,lifecycle,rl,rul_prediction,transition_model,twin}/` 与 `src/degradation/` 的工厂/EOL 模块目前没有相应回归测试或 Joule 运行证据，`src/evaluation/`、对应 scripts/slurm 入口也未实现。重启任一 Stage 须先确认本节合同，按 §7 的 RED→GREEN 重建测试和入口；不得因模块文件存在就视为实现完成，也不得把旧 VITO 设计或数值当作 Joule 结论。

- P2D 状态为 9D：`[SOH,R,T,throughput,LLI,LAM_NE,LAM_PE,SOH_trend,R_trend]`；Actor 信念为 10D，即九维均值加 `uncertainty_score`；另行保存 9D `belief_std`。信念分数为各维标准差除以当前主线训练集的 q95−q05 后取 RMS，不能直接平均不同单位。
- 动作 4D=`[C1,C2,C3,C4]`，SOC 10→20→40→60→80%，ΔSOC=`[.10,.20,.20,.20]`，Cmin=`[.5,.5,.5,.5]`，Cmax=`[2,2,1.5,1]`。80% 后 I≤C4 到 4.2 V 再 CV，90% SOC 或 0.175 A 先到即停；80% 前到 4.2 V 不可行。此控制协议不是 Joule 数据采集协议。
- 特权观测为 6D：`[negative_electrode_potential_v,delta_l_sei,cs_surf_ne,cs_surf_pe,delta_phi_e,delta_temp_core_surf]`。端电压须≤4.2 V，负极电位须≥0 V（相对于 Li/Li+）；旧 `eta_plating` 只可出现在显式迁移层。
- 代理输出为 21D，即 ΔP2D 状态 9D、诊断量 3D、风险量 3D 和特权观测 6D；不把不确定度设为第 22 个目标。LLI/LAM 增量须非负；没有有效权重时不得退回经验公式。
- 完整 P2D 主干/反事实按父轨迹 70/15/15 切分，分叉不回写、不泄漏；验证 1/10/100/250 步 rollout。旧 VITO 的六层、6000 主干/120000 分叉是后线设计，不自动套用 Joule；新规模、M/D/H 分层及激励方案待确认。
- 真实 RPT/真实 P2D 锚点才能更新 belief，代理不能自造观测。未来完整执行的 RPT 时间/退化单独记账；未知源 RPT 退化不假定已知或为零。
- SafetyShield 保持热/电压/负极电位 99% 联合机会约束；时间单侧 t_10→90≤τ_max。Joule/P2D 1C 基线、热阈值及尺度须确认后冻结，不借用 VITO 数值。最小动作仍不安全时先 0 A 暂停/再估计，仍无解则 no_safe_fast_charge；目标干预率<5%、无常态无解、P2D false-safe=0。
- SAC 保留三套权重：balanced（.5,.5）、life-first（.7,.3）、time-first（.3,.7）。奖励为相对寿命损失和充电时间的负加权和，安全代价单独计算。`s_life`/`s_time` 只从当前主线 P2D 1C 训练集计算；每个 batch 含 50% P2D 离线样本和 50% 代理模型在线样本，并明确记录样本来源。
- RUL 通过重复执行候选动作并进行粒子模拟，估计达到 80% SOH 的剩余寿命，并抽样使用 P2D 验证；禁止采用线性 `(SOH-80)/ΔSOH` 外推。Actor 输入为 14D、teacher 输入为 20D。只有人工截断时使用尾部价值 `V_tail`，不把它混入即时奖励。`H=N_ref`、`γ=clip(1-1/N_ref,.995,.9995)`；`N_ref` 必须有合格 EOL 证据，不能把 Joule 的 500 圈终点当作 EOL；`r_EOL` 为可行单圈代价的负 q99。令 `h=H-t`、`n=min(RUL,h)`，则 `V_tail=E[r_alive_bar(1-γ^n)/(1-γ)+1_(n<h)γ^n r_EOL(1-γ^(h-n))/(1-γ)]`；正常达到 H 时该值为 0。
- Stage F 比较六种策略：0.5C CC-CV、1C CC-CV、无约束 SAC，以及 balanced/life-first/time-first 三种安全 SAC。统一终止边界，报告寿命、时间、Pareto、安全性、shield 介入、false-safe、保真度和策略排序；保留三种安全策略，默认依据 P2D Pareto 前沿膝点选择。

## 6. 文件命名、功能状态与及时清理

### 6.1 最小且一致的文件结构

- 新文件先确定唯一职责和稳定入口，再创建；通用 Joule 文件用 `joule_mj1_<purpose>`，0.1C SBI 用 `sbi_0p1c_<purpose>`，Python/JSON/脚本采用 ASCII lower_snake_case，测试与模块对应为 `test_<module>.py`。
- 禁止无语义的 new/final/latest2/test2/tmp 副本或多套功能相同入口；版本写 metadata/Git，独立运行以 Slurm job ID 或稳定语义名区分。文件名、目录名及输出路径组件严禁包含日期/时间戳式 run ID（如 `20261007T145440Z`）；时间只写入 manifest 等 provenance 元数据。用户指定 `results/11D/`、官方 raw 名称与已有稳定接口为保留例外，不为美观批量改名。
- `src/` 放可复用计算，`scripts/` 放薄 CLI，`tests/` 是唯一测试目录，不另建 test/。探针/临时实现隔离在 `src/template/`、`scripts/template/`、`tests/template/`、`slurm/template/`；active 代码不得 import 或调用这些目录。`data/` 放源数据、source manifest、稳定的审核派生输入和清洗产物；当前唯一明确纳入 Git 的派生输入为 `data/LG_MJ1/observations/`。`configs/` 放运行合同，`results/` 放模拟、posterior、评估等科学运行产物，`scratch/` 放临时/撤回产物，`slurm_logs/` 放日志。
- `docs/` **只存放与项目相关的文献**；设计/计划写正式 Issue、AGENTS/README 或本地 `.superpowers/specs/`、`.superpowers/plans/`、`.superpowers/sdd/`。不得用整体忽略 docs 掩盖错放文件。`.superpowers/` 被 `.gitignore` 整体忽略，是**本机专用的设计工作区**：AGENTS/README 里形如 `.superpowers/specs/...` 的引用是有意写给本机读者的指针，在 clone 里解析不到；需要对外可见的内容必须在提交的 AGENTS/README/results 索引里复述或摘要，不能只留一个本地路径。
- 大数组、raw、日志、环境、scratch 不入 Git；results 默认忽略，检查点仅显式选择小型报告/审计/索引，禁止整目录 force-add。小型源 manifest 可提交，运行机私有绝对路径不是可移植合同。

### 6.2 功能状态与防止过度编辑

- README 维护 `implemented / experimental / defined_not_implemented / planned / legacy` 状态及代码/证据入口。未开发功能不能因有空目录、类名、伪实现或旧数据测试就标为完成。
- 同一功能只有一份权威合同与入口；局部 AGENTS 只定义模块边界，不复制长运行历史。废弃入口明确 legacy，不继续和新入口双向维护。
- 不为未来可能需求扩建泛化框架、配置开关或重复文档；先交付当前最小可验证功能。改动必须关联当前任务/失败证据；范围外的问题先登记，不能顺手覆盖用户工作。
- 状态变化、接口/物理合同变化同步根双文档与受影响局部规范；已确定但代码未实现的差距必须可见。

### 6.3 每轮收尾的清理责任

- 每轮检查本轮新增/修改的 scripts、tests、results、scratch：列清路径、用途、状态、依赖、体量与保留/归档/删除决定；不要等到目录不可导航才清理。
- tests 只保留活跃行为或明确 legacy 回归；重复/撤回的临时测试在确认依赖后收束。一次性审查代码不积累成长期 CLI。
- results 保留每个有效检查点的一份索引、可审阅报告和必要数值证据；失败运行保留可诊断原因，不重复复制 raw/相同数组。历史快照标明时间/状态，不冒充 latest 结论。
- scratch 不是稳定运行依赖；已结束任务的临时文件应在无依赖且可恢复的前提下及时清理。作者源码 SHA 仅作登记 provenance，不再要求运行时读取；解包输入须显式 `--extracted-root`，不读取历史 verification 中的本机路径。本机历史解包缓存仍承载真实源输入，未批准删除或新建永久解包布局。
- 清理须先完成只读清单与依赖核查，再按已确认范围小批归档或删除并登记原路径。禁止对工作区根、raw、全部 results/scratch 或未知用户文件做递归清除。
- 清理后验证引用、适用测试与 Git diff；说明删/移了什么及恢复方式。清理授权限于明确范围。

### 6.4 已退役实现的状态

Joule/VITO 旧流程的生产者、消费者和回归测试已退役。按用户决定，Stage B–F 骨架模块作为后续开发入口予以恢复；其状态仍为 `defined_not_implemented`，没有对应回归测试或 Joule 验证。不能因为模块或历史结果文件仍存在，就认定功能已实现。完整退役清单、恢复参考和历史数量见 [Achieve 退役记录](Achieve.md#2026-10-13-joule-实现退役记录)。

### 6.5 结果保留与清理

`results/` 按领域分为 `11D/`、`7D/` 和 `legacy/`；训练/仿真运行各占一个子目录，配对信息写在该目录 README。训练后的模型文件统一放在项目根 `model/11D/`、`model/7D/`，`results/` 不复制权重。`results/` 运行产物默认由 Git 忽略，小型索引和报告可显式纳入版本管理；Joule Q–V 编码输入在 `data/LG_MJ1/observations/`。已清除的 Stage B–F/Pouches 旧结果见 [Achieve 结果清理记录](Achieve.md#2026-10-14-结果清理)。不得删除保留的模拟轨迹或历史证据。

## 7. 开发、路径与 HPC 执行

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
| 项目概览与用法 | 当前状态、主线入口和结果导航 | [README.md](README.md) |
| 11D 初态来源 | SBI运行、指标、限制和保留证据 | [results/11D/README.md](results/11D/README.md) |
| 7D 区间 pilot | 参数化入口与非cell-1 100圈实测比较 | [results/7D/interval_pilot/README.md](results/7D/interval_pilot/README.md) |
| 配置规范 | 配置职责和科学参数 | [configs/AGENTS.md](configs/AGENTS.md) |
| 数据边界 | 数据集身份、摄取和存储规则 | [data/AGENTS.md](data/AGENTS.md) |
| SBI 校准模块 | SBI 实现边界和验证状态 | [src/calibration/AGENTS.md](src/calibration/AGENTS.md) |
| 当前工作记录 | 当前任务目标、阶段和未决事项 | [Workthrough.md](Workthrough.md) |
| 已核实成果 | 当前任务交付物和验证情况 | [Achieve.md](Achieve.md) |


## Shared 11D/7D standard-cleanup worktree

This ignored local worktree is a snapshot of the main-root source/config state for the 11D/7D standard-call cleanup. It preserves the confirmed 11D and 7D scientific contracts and the Stage B–F skeleton. Do not copy data, model weights, results, logs, caches, or other worktrees here. Source owner scope: `src/`, `scripts/`, `slurm/`, `tests/`, `src/calibration/AGENTS.md`, and `src/degradation/AGENTS.md`. Configuration files belong to the configuration owner; results documentation belongs to the results owner. Synchronize only explicitly owned paths to the main root.
