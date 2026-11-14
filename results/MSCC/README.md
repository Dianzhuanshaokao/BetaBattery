# MSCC仿真结果索引

本目录保存真实MJ1 P2D MSCC运行与诊断；每个作业使用独立目录，不覆盖旧数据。科学协议和参数要求见[项目规范](../../AGENTS.md)，当前工作见[Workthrough](../../Workthrough.md)。详细轨迹、输入与错误记录保留在各作业目录。

## 运行记录

| 运行 | 起点与输入 | 已核实结果 | 证据 |
| --- | --- | --- | --- |
| 47011 | cell1/RPT200；100→200 log10后验均值；动作[1.5,1,0.75,0.5] | Slurm FAILED/1:0，9分08秒；63完成、1失败、36未尝试。第64圈返回放电单批残差2.006314824e-9 mol触发原2e-9限制 | [summary](47011/summary.json)、[第64圈](47011/action_1p5_1_0p75_0p5_cycle_064.json) |
| 47012 | 恒定 SEI 快照 11D、100→200 的 7D log10 均值、RPT100 迁移隐态；动作[1.5,1,0.75,0.5] | Slurm COMPLETED/0:0，13分31秒；100/100完成，600个命名事件完成。这是引擎长期执行证据，不是固定 7D 后重做的终点 11D SBI | [summary](47012/summary.json)、[输入](47012/inputs.json)、[第100圈](47012/action_1p5_1_0p75_0p5_cycle_100.json) |
| 47013 | 与 47012 相同的三类输入；一次新准备，目标1000圈 | 已完成：1000/1000圈，失败0、未尝试0，准备完成；这是同一固定7D均值/动作/假设下的长期执行证据，不是终点SBI或EOL | [summary](47013/summary.json)、[运行说明](47013/README.md)、[输入](47013/inputs.json)、[配置](47013/config.json) |
| 47026 + 47030 终点验证 | cell1/RPT100 11D后验均值、100→200区间后验均值7D、显式隐态假设；RPT200 0.1C满充checkpoint；校正后RPT200 tail + 0.5C到10% + 动作[1.5,1,0.75,0.5] | 47026的interval阶段完成100圈M和完整RPT200并保存checkpoint，整个作业随后因模块导入错误FAILED；47030完成校正tail/准备/MSCC单圈，无违规。校正Q–V电压RMSE 31.97mV、容量相对误差1.52%；interval RPT200 RMSE 31.16mV。不是终点SBI或EOL | [运行说明](endpoint_rpt200_interval_mean/README.md)、[validation_summary_small](endpoint_rpt200_interval_mean/validation_summary_small.json)、[checkpoint](endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json)、[plots](endpoint_rpt200_interval_mean/interval/plots/) |
| 47033 端点SBI先验数据 | RPT200 checkpoint；200个注册11D先验候选；每候选只跑0.1C完整放电 | 116 completed / 84 forward_failed / 0 mapping/配置错误；104 train/12 validation；51:32；未训练 | [说明](endpoint_sbi_prior_200_47033/README.md)、[manifest](endpoint_sbi_prior_200_47033/manifest.json) |
| 47031 长跑验证 | 47030 checkpoint；校正后 RPT200 tail + 0.5C 到 10%；3 圈示例动作表 | 3/3 completed、失败0、未尝试0、无违规；逐圈 SOC 10%、电压约3.2916–3.2917 V；非策略/EOL结论 | [运行说明](47031/README.md)、[summary](47031/continuation_summary.json)、[plots](47031/plots/) |
| 47039 端点SBI 200D 修复 | 47033 数据集；整列 NaN 与零方差条件列丢弃（23 常量 + 1 NaN），输入 200D；2000 epochs/CPU/seed 0 | training_complete；train NLL -17.77 / validation 30.93；原始样本 82% 在 box 内，拒绝采样成功；104 行上过拟合，7/11 维无单曲线签名 | [说明](endpoint_sbi_train_fixed_47039/README.md)、[报告](endpoint_sbi_train_fixed_47039/training_report.json)、[spec](endpoint_sbi_train_fixed_47039/estimator_spec.json) |
| 47041 端点SBI 5000-epoch 预算 | 同上；5000 epochs/CPU/seed 0 | training_complete；train NLL -28.77 / validation 63.56（差距从 48.7 增至 92.3）；原始样本 88% 在 box 内；延长训练加重过拟合，瓶颈是 104 行 | [说明](endpoint_sbi_train_budget5000_47041/README.md)、[报告](endpoint_sbi_train_budget5000_47041/training_report.json) |
| 47040 端点SBI扩展数据 | 同一RPT200 checkpoint、固定7D；1000个注册11D先验候选 | 531 completed / 469 forward_failed；477 train/54 validation；映射失败/配置错误0，失败不补抽 | [说明](endpoint_sbi_prior_1000_47040/README.md)、[manifest](endpoint_sbi_prior_1000_47040/manifest.json)、[summary](endpoint_sbi_prior_1000_47040/smoke_summary.json) |
| 47042 端点SBI 5000步训练 | 47040成功样本；200D Q–V，CPU/seed0 | training_complete，5000 optimizer steps；最终训练批损失−11.7454；完整验证NLL 19.6997，劣于2000步和prior-only基线 | [说明](endpoint_sbi_train_formal1000_47042/README.md)、[报告](endpoint_sbi_train_formal1000_47042/training_report.json)、[权重位置](../../model/11D/endpoint_sbi_epochs_five_thousand_47042/README.md) |
| 47043 端点SBI 2000步训练 | 计划使用同一47040数据 | 输出路径在训练开始前被误拒，FAILED；没有训练工件 | [traceback](../../slurm_logs/joule_endpoint_sbi_train-47043.err) |
| 47045 补齐原2000步训练 | 同一47040数据、477/54切分、CPU/seed0、200D Q–V | COMPLETED/0:0，2:15；2000 optimizer steps，最终训练批损失−6.26235；完整验证NLL 13.5511，按预定规则被选中，仍劣于prior-only基线 | [工件说明](../../model/11D/endpoint_sbi_epochs_two_thousand_47045/README.md)、[报告](../../model/11D/endpoint_sbi_epochs_two_thousand_47045/training_report.json) |
| 47046 后验评价首次接线 | 47042/47045模型与47040固定切分 | FAILED/1:0，9秒；CLI错误读取inputs顶层input_dim导致KeyError，尚未NLL/后验采样/P2D | [traceback](../../slurm_logs/endpoint-sbi-eval-47046.err) |
| 47047 固定endpoint后验评价 | 47042/47045，47040完整477/54配对，raw各1000，固定seed | COMPLETED/0:0，16秒；2000步val NLL 13.551优于5000步19.700，但均差于prior-only 6.251；选2000步导出draw0，仅作描述性诊断 | [报告](endpoint_sbi_evaluation/evaluation_report.json)、[候选](endpoint_sbi_evaluation/draw0_candidate.json)、[说明](endpoint_sbi_evaluation/README.md) |
| 47048 所选posterior draw0 P2D诊断 | 47045模型、seed20261014 draw0；同一RPT200原生checkpoint/固定7D/动作 | FAILED/1:0，53秒；显式映射返回，RPT tail报IDA_ERR_FAIL，rpt_failed；准备和MSCC未尝试，不重试/不换候选 | [说明](endpoint_rpt200_endpoint_draw0_47048/README.md)、[summary](endpoint_rpt200_endpoint_draw0_47048/validation_summary.json)、[stderr](../../slurm_logs/joule_endpoint_validation-47048.err) |
| 47423 任意相邻RPT热加载MSCC验证 | cell8/RPT200→300；RPT200原生满充checkpoint+cell8 RPT200 11D+共享7D后验均值；动作[1.5,1,0.75,0.5]×100+终点0.1C充放 | COMPLETED/0:0，22:33 (c4)；100/100圈completed、失败0、非有限0；600批全池Li残差绝对值≤2.712e-9 mol、100圈和−1.372e-9 mol；anchor 3.1472 Ah→终点0.1C 3.1202 Ah (99.14%)；跨协议诊断，非M实测协议/EOL/参数真值 | [inputs](47423/inputs.json)、[summary](47423/continuation_summary.json)、[rpt200_tail](47423/rpt200_tail.json)、[终点0.1C](47423/endpoint_0p1c_diagnostic.json)、[stdout](../../slurm_logs/mj1_adj_mscc-47423.out) |

47011旧summary把未尝试数重复统计为72；本轮按100个周期索引核实实际为36，CLI已补回归修复，原summary不改写。47012计数与逐圈文件一致。47038 是修复前的 20000-epoch 诊断，在根因定位后取消，无发布产物；不再保留其权重或结论。47040已COMPLETED/0:0（3:15:19），1000次尝试得到531成功、469前向失败，477/54 train/validation；映射失败与配置错误均0。47042已COMPLETED/0:0（8:59），完成5000次Adam更新，实际200D Q–V输入，每轮随机256/477训练行；最终训练批损失−11.7454；这不是完整训练集NLL或验证性能。47043在训练前因输出标签`formal1000e2000_47043`被日期式路径检查误拒而FAILED/1:0（6秒），原日志保留。本轮按用户确认修正标签，47045已完成原定2000次更新训练；训练后README生成的shell展开提示保留在原stderr，README已按实际报告重写、后续脚本已修正，不重跑训练。47047已完成完整验证NLL比较及基线评价，不改变科学配方。

47013终态由`summary.json`核实：`expected/attempted/completed_cycle_count=1000`，`failed_cycle_count=0`，`not_attempted_count=0`，`preparation_status=completed`。它只覆盖cell 1、单一动作`[1.5,1,0.75,0.5]`、固定7D均值和既有隐态/边界假设；不表示EOL、多动作稳定性或参数重新辨识，也不把长时漂移线性外推为确定失败点。

47026/47030 的 Q–V 误差只读分解见[qv_diagnostic.md](endpoint_rpt200_interval_mean/qv_diagnostic.md)：主导项是末端膝部/中压平台形状错配，不是容量或起点偏置；30 mV 判据保持未通过，未调参、未放宽阈值。

47031 用长跑入口从同一校正 checkpoint 连续执行 3 圈示例动作，3/3 completed、无违规；它验证了长跑模块的重放/断点停止规则，但动作表是示例，不是训练策略，也没有 EOL 结论。

47026/47030 是首次实际跑通“RPT100→RPT200 满充 checkpoint → 显式 eps_s/theta 校正 → RPT200 tail → 0.5C 到 10% SOC → 一圈 MSCC”的链路。47026 interval 完成 100/100 圈和完整 RPT200，RPT200 0.1C Q–V RMSE 31.16 mV；47030 校正后 Q–V 电压 RMSE 31.97 mV、容量相对误差 1.52%，校正颗粒锂合计 +1.162e-3 mol、SEI/裂纹/镀锂/死锂差额 0，tail/准备/MSCC 单圈均 completed 且无违规。两个 RMSE 均略高于 30 mV 开发阈值，故只记为实际完成和诊断，不是 Q–V 逐项通过、终点条件 posterior、参数真值或 EOL。47025/47027–47029 为前置失败尝试，原因和修复保留在[运行说明](endpoint_rpt200_interval_mean/README.md)与Slurm日志中。

## 47012只读核查

逐圈检查了全部100个周期JSON、600个带锂账的批次：四个CC SOC事件、4.2V CV的0.175A电流事件及1C返回10%事件，各100次。所有accepted批次的physical_state_valid和boundary accepted为true。模型累计时间递增，返回SOC与0.1最大差约1.03e-14。两次作业stderr均保留SciPy插值RuntimeWarning；没有把无错误退出等同于全域连续时间证明。

| 统计量 | 第64圈 | 第100圈 |
| --- | ---: | ---: |
| 返回放电的单批Li identity差额 [mol] | 2.006314824e-9 | 3.127366960e-9 |
| 整圈Li identity带符号和 [mol] | 1.471787094e-11 | 1.456387386e-11 |
| MSCC充电时间 [s] | 3931.7243 | 3930.4792 |
| 1C返回放电时间 [s] | 2899.8124 | 2896.2066 |

100圈逐圈Li identity和范围为1.456387386e-11至1.508965916e-11 mol，累计+1.478251275e-9 mol。37个单批的绝对差超过2e-9，最大3.127366960e-9；通过依赖圈内有符号抵消，不代表所有单批都小于该阈值。

独立锂池重算包括湿区固体、干池固体、卷芯液相、储液池及机械LAM账：准备后首圈输入总量0.1554155339533425 mol，第100圈末0.15541553247509143 mol，变化-1.478251077e-9 mol。该值与600批whole-cell残差之和一致，与Li identity累计近乎反号；单批两量反号闭合最大差约1.12e-16 mol。相对初始总锂的变化约-9.51e-9。

## RPT200长期算例的非辨识输入

以下已逐项对照[47013实际inputs](47013/inputs.json)、[机理可行性配置](../../configs/internal/joule_mj1_7d_plating_scale_0p00001.json)、[润湿边界配置](../../configs/internal/joule_mj1_7d_wetted_domain_pilot.json)及[实际工厂](../../src/degradation/joule_mj1_mscc_inputs.py)核实。11D来源仍为cell1/RPT200的等效参数后验，7D为100→200的log10动力学后验均值；表中机理隐态和求解设置不属于这两份后验的辨识坐标。

| 输入 | 实际初始化/设置 | 来源含义 |
| --- | --- | --- |
| 平面/裂纹SEI | 内、外SEI各2.433530288 nm；裂纹面SEI为5e-13 m（0.5 pm） | 原RPT100可行性种子，直接加载；未由本次RPT200的R_f重新反演厚度 |
| 镀锂与死锂 | 镀锂0.1 mol/m³；死锂1e-6 mol/m³ | 显式初态假设，不是测量或后验恢复的浓度 |
| 裂纹几何 | 长2e-8 m、宽1.5e-8 m、密度3.18e15 m⁻² | 配置标注为Li2025 Table 9的M50T参考迁移 |
| 卷芯与外部储液 | 卷芯液体4.16214e-6 m³，Li为0.004994568 mol，EC为0.01890027774 mol；外部体积/Li/EC均为0 | 按1200 mol/m³及名义孔隙体积等设置的初始假设；不是储液量辨识结果 |
| 润湿、干池与机械LAM | 初始accessible/wetted fraction为1；干孔及干区固体增量为0；机械LAM增量锚点为0 | 未从RPT100积分至RPT200；相对账本增量为0不证明电芯历史损失为0 |
| 负极体积函数 | PyBaMM OKane2022 / graphite_volume_change_Ai2020 | 显式本构迁移假设 |
| 镀锂数值尺度 | plating_state_scale_mol_m3=1e-5 | 求解变量尺度，与物理镀锂初值0.1分开，不是实测浓度 |
| 账本容差与EC体积 | Li容差2e-9 mol、体积容差1e-11 m³、EC偏摩尔体积6.667e-5 m³/mol | 数值允许量与迁移常数，不是观测误差估计 |
| 求解器及离散 | IDAKLU；rtol=1e-7、基础atol=1e-12；x_n/x_p=5、x_s=3、r_n/r_p=10；单段模型时长上限48 h | 工厂只复用旧JSON的数值字段，不使用其CasadiSolver标签；既有分量容差适配继续沿用 |

这些是准备过程之前的输入；随后求解得到的SEI、库存、储液量及边界会继续演化，不应把初始0/1假设描述为全程恒定或实测事实。47013检验的是“11D等效参数 + 7D动力学均值 + 显式旧锚点隐态/边界假设 + 指定数值设置”的长期执行，不是RPT200完整机理状态的辨识或历史重建。

## 接受规则与证据边界

MSCC的record策略同时将单批反应Li identity和whole-cell Li残差幅度设为仅记录；非有限值仍拒绝。圈末实际检查前者带符号和，容差2e-9 mol。EC反应、储液池混合、体积、非负状态、物理有效性及命名事件判断仍运行；累计whole-cell变化是诊断，不是另一个已定义接受门。

47012的独立锂账审计覆盖100圈；47013另提供同组输入与动作下1000圈完成证据。历史动力学用于后续循环属于外推假设；尚无多动作长期、EOL或热安全验收，也没有确认单批差额的更深数值/物理根因。历史运行产物不回写。

## 后续运行的诊断输出

现有CLI在每个branch summary下输出`lithium_balance_diagnostics`，分别保留逐圈带符号差额、单批最大绝对值与超过原amount tolerance的批数，以及全池残差的signed累计/绝对和。不同fork分开统计；真实账本字段缺失或非有限时标partial，全无诊断标unavailable/null；合并CC/CV的非账本步记录不重复计数。该汇总不改变接受规则，也不回写上述历史作业文件。

## 本轮探索产物清理

用户已授权清理无活跃用途的探索/测试产物。依赖核查确认47032、47035–47037没有活跃代码或Slurm消费者，47039/47041旧权重不被本轮评价或闭环消费；正式测试与物理轨迹仍保留。以下范围已按依赖核查分三批删除；正式测试与保留轨迹未改。

| 原路径（相对本目录） | 用途与大小 | 处置范围 |
| --- | --- | --- |
| `endpoint_sbi_smoke_47032/` | 局部扰动12候选smoke，128,570 B / 10文件 | 整目录删除；保留此处12/12完成、10/2切分、224D接口诊断摘要 |
| `endpoint_sbi_train_smoke_47035/` | 修复前223D、5步训练，2,457,126 B / 5文件 | 整目录删除；历史final批损失200.1022，64轮无域内样本或spline inverse失败，采样不可用 |
| `endpoint_sbi_train_registered_47036/` | 修复前223D、200步训练，2,460,632 B / 5文件 | 整目录删除；历史final批损失91.5017，train/validation NLL 93.21/91.29，原始样本全在prior box外 |
| `endpoint_sbi_train_diagnostic_47037/` | 修复前223D、2000步训练，2,501,484 B / 5文件 | 整目录删除；历史train/validation NLL 45.8/49.7，原始样本全在box外 |
| `endpoint_sbi_train_fixed_47039/estimator.pt` | 104行旧诊断权重，2,437,335 B | 仅删除权重，保留小型报告/规格/manifest和过拟合诊断 |
| `endpoint_sbi_train_budget5000_47041/estimator.pt` | 同输入5000步旧诊断权重，2,437,335 B | 仅删除权重，保留小型报告/规格/manifest和过拟合诊断 |

四个目录及两个权重共12,422,482 B；另清除两处template缓存645,183 B，本轮合计51文件、13,067,665 B（逻辑大小，约13.1 MB）。修复前NaN/常量条件问题由本索引及保留的Slurm日志记录，47033原始候选/失败记录保留。47011/47012/47013长期轨迹、47031、终点原生checkpoint、47040当前数据与47042当前模型不在删除范围；其他项目的legacy/template科研证据不扩展清理。

已跟踪的小型README/manifest/spec/report可从本轮起点`524c637`按精确路径恢复；未跟踪的旧权重和数组删除后无法通过Git精确恢复。重训不能保证复原旧工件，也不会为清理自动重算。可再生的`scripts/template/__pycache__/`及`tests/template/__pycache__/`（项目相对路径）仅删除缓存，不删除源码与正式回归测试。47039/47041历史manifest仍描述运行时生成的estimator.pt，当前删除状态以各目录README为准，不回写历史JSON。

## 当前模型文件组织

47042唯一权重已移动至`model/11D/endpoint_sbi_epochs_five_thousand_47042/estimator.pt`，没有复制或symlink；原结果目录保留spec/manifest/training_report及说明。47045新训练直接写`model/11D/endpoint_sbi_epochs_two_thousand_47045/`。加载使用普通显式路径，见[模型索引](../../model/README.md)。两处README均区分训练时manifest与当前物理位置，历史JSON不改写。

## 当前后验评价结论

47047使用全部冻结配对行、CPU推理及相同诊断seed重新计算，数值见[正式报告](endpoint_sbi_evaluation/evaluation_report.json)：

| 模型 | 完整train NLL | 完整validation NLL | validation打乱Q–V基线 | 原始flow的作者box / 注册box / 物理域比例 |
| --- | ---: | ---: | ---: | --- |
| 5000次更新（47042） | -11.9678 | 19.6997 | 59.9864 | 90.8% / 90.4% / 87.2% |
| 2000次更新（47045） | -6.2539 | 13.5511 | 35.7517 | 90.3% / 89.5% / 84.0% |

prior-only NLL为6.25136，Monte Carlo标准误约0.06594（1000个作者box候选，187落在联合物理域）。两个flow虽优于各自打乱观测基线，仍劣于先验基线，不能称泛化合格、参数可辨识或后验科学验收。按预定验证NLL规则选择2000次更新模型，并用seed=20261014的有界采样序列draw_index=0导出完整11D候选，不用后验均值或真实曲线残差选优。

所选模型有界采样取得1000有效样本；4000个经过先验box拒绝后的外层提案中3807落在物理域，比例95.175%。该分母已受box拒绝条件化，不能替代原始flow的84.0%物理域比例。原始flow每模型1000样本使用seed=20261013，MC prior seed=20261010，先验拒绝seed=20261011，shuffle seed=20261012。查询与正式cell1/RPT200编码逐位一致，source_member为DM/DM_1.csv；source identity/Q0事件/source_matched资格保持false。

当前选择只用于一次P2D→MSCC诊断，不新增后验接受门，也不将模型相对胜出升级为有效辨识。后续泛化改进涉及数据/误差模型/网络或训练方法的科学选择，不自动延长预算或改配方。

## 所选后验候选的实际P2D诊断（47048）

47048使用47047导出的2000步模型draw0，未用后验均值或真实残差选优，未更换7D/solver/容差/网格。Slurm FAILED/1:0，53秒；summary中显式映射已返回`explicit_endpoint_state_correction`，颗粒锂差额+0.012884434586657782 mol单列。RPT tail返回`cycle_solver_failed`，stderr为IDA_ERR_FAIL（误差测试失败过多或达到最小步长）。没有准备/MSCC结果，也没有完整Q–V诊断，不能写为闭环通过。

当次CLI持久化只保留rpt状态，failure_message为null，未保存批次/步骤和完整RPT异常对象；仅凭现有summary与stderr无法恢复精确失败时刻或数值根因。原summary不补造、不覆盖。已完成最小工程修复：后续失败保留原RPT失败对象、错误与traceback及未尝试阶段，非有限诊断显式标记，不把它们填零或当作有效观测；RPT未完成时不绘图。针对性RED两项复现，最终validation20项通过；未重跑47048。该修复只有组件验证，不声称新增实际P2D证据。单次失败不能概括为所有后验候选不适用，也不支持将差距归因于任一特定物理机理。

## 独立泛化测试与共享跨cell开发

[独立性审计](endpoint_sbi_evaluation/README.md#后续泛化数据独立性审计)确认旧47033是47040精确前缀，不能当独立test。47056在抽样前因helper缺失FAILED（8秒），恢复必要helper并回归后实际dry-run通过；没有候选被重试。

| 作业/交付物 | 已核实结果 | 入口 |
| --- | --- | --- |
| 47071 新独立test数据 | COMPLETED/0:0，20:59；prior seed1，200固定尝试，104成功/96 forward_failed，mapping/config错误0；全部坐标与旧1000尝试交集0 | [说明](endpoint_sbi_prior_200_47071/README.md)、[manifest](endpoint_sbi_prior_200_47071/manifest.json) |
| 47077 冻结模型独立test | COMPLETED/0:0，12秒；全部104成功行NLL15.0231，shuffle47.3293，prior-only6.25136；source/Q0 flags不升级；未训练/选模 | [说明](endpoint_sbi_generalization_200/README.md)、[报告](endpoint_sbi_generalization_200/evaluation_report.json) |
| checkpoint可用性盘点 | 1标准bundle、32旧cell1 candidate-specific同相位state；旧prior角色/pre-remap格式不直接消费，未load legacy pickle | [endpoint_inventory.json](endpoint_inventory.json) |
| 47075标准native状态轴检查 | CPUcompute只读加载7秒，152 differential/29 algebraic/181 total；19 equation变量均可物理还原且finite；boundary16/handoff11有冗余，不是27自由参数；无构建/DAE/积分 | [endpoint_condition_schema.json](endpoint_condition_schema.json) |

独立test池内93/11仅保留原单endpoint数据格式，全部104成功行用于test，不得collect进训练或重新选模；失败96仍计200分母。成功NLL受solver选择条件化，prior-only未建模该选择，差值仅描述；结果未证明跨cell或真实参数正确。

用户已确认共享完整原生条件、仅训练cell等权缩放、同RPT200跨cell、6/3/3组别与每endpoint1000次（共12000）及2000更新。具体名单/源7D actual draw0见[共享配置](../../configs/joule_mj1_endpoint_sbi_shared.json)；修复后12×1000数据池与47593共享模型实际训练/评估结论见下节。

## 共享source、初始化修复与24次诊断

| 交付物/运行 | 已核实结果 | 入口 |
| --- | --- | --- |
| 47078 + 47105，12个原生source | 每cell本身的RPT100 11D summary mean、100→200实际7D draw0；100 M与完整RPT200均完成，保留同相位满充bundle | [source索引](endpoint_shared_native/native_checkpoint_index.json)、[说明](endpoint_shared_native/README.md) |
| 原12000批次 | 4池各1000尝试，共3840成功/160失败；其余5失败/3取消，缺ledger的actual未知。共同handoff顺序错误已确认，旧4池全部只作pre-fix诊断，不训练 | [说明](endpoint_shared_prior_1000/README.md)、[attempt审计](endpoint_shared_prior_1000/attempt_audit.json)、[handoff审计](endpoint_shared_prior_1000/handoff_audit.json)、[preflight](endpoint_shared_prior_1000/shared_preflight_report.json) |
| 47180，修复后12×2诊断 | 24 started/terminal：10接受、13两事件完成后boundary rejected、1 CC一致态solver failed；失败不补抽，不collect训练 | [说明](endpoint_handoff_diagnostic/README.md)、[逐点索引](endpoint_handoff_diagnostic/submission_index.json) |
| 47442，结构化12×2复跑 | 新目录复现：10完成/13 `reaction_lithium_amount_balance_failed`/1 consistent-state失败；已定位为PyBaMM固相平均之积协方差漂移 | [说明](endpoint_handoff_diagnostic_structured/README.md) |
| 47541 / 47565 / 47566 / 47570，空间积12×1000池 | 固相积分修复后全量12×1000固定尝试：11,630完成 / 370前向失败 / 0映射或配置错误；含3起原生SIGSEGV断点恢复 | [12池说明](endpoint_shared_prior_1000_spatial_product/README.md) |
| 47593，共享388D→11D训练与评估 | COMPLETED/0:0（00:03:20，c4）；2000 updates；train NLL 1.4944，val 66.8873，test 49.7800，prior 6.0572；仅描述性跨cell基线 | [结果说明](endpoint_sbi_shared_cross_cell_12cell/README.md)、[模型说明](../../model/11D/endpoint_sbi_shared_cross_cell_12cell/README.md) |

修复顺序为accepted handoff→eps_s/theta颗粒投影→一次DAE一致化，随后使用target identity handoff。旧cell1 source也不是完整identity，因此47030/47031、47033/47040、47042/47045、47047/47048及47071/47077只描述修复前endpoint路径，不能迁作修复后的物理适配或泛化证据。47012/47013使用独立的旧快照初始化路径，其长期执行证据保留既有范围。

47180接受点为cell8/33/47/22/43各2，whole-cell Li残差最大绝对值6.95756e-11 mol。随后于[47442](endpoint_handoff_diagnostic_structured/README.md)启用结构化失败账本在同一12×2先验采样上复跑：全部13个`cycle_boundary_rejected`均唯一报告`reaction_lithium_amount_balance_failed`（`rxn_res` `1.471e-08`–`1.177e-07 mol` > `2e-09 mol`，EC/混合残差均为`~1e-18 mol`/0）；经12个checkpoint空间极差对照及`cell 77 cand 0`实算核验，残差精确等于PyBaMM `"Total lithium in negative electrode [mol]"`（$V_n\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle$）漏记的$\Delta(V_n(\langle\varepsilon_{s,n}c_{s,n}\rangle-\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle))$协方差漂移（`+5.015175064e-08 mol`，扣减后余量`-1.479e-16 mol`）。`cell 60 cand 0`属极端先验抽样（`theta_n_init=0.869366`、`D_s_p=3.319e-16`）在`cc_00`的CasADi一致态初始化失败（`0.0668939 > 1e-06`）。

47180/47442的5个小池和7个`.progress`作为pre-spatial-fix诊断证据保留；在`ef8e7c4`采用精确空间积$\langle\varepsilon_{s,n}c_{s,n}\rangle$及作用域化`corrected_spatial_averages`后，于独立新目录[endpoint_shared_prior_1000_spatial_product](endpoint_shared_prior_1000_spatial_product/README.md)完成全量12×1000生产与`47593`共享训练。

## 任意相邻RPT热加载MSCC真实仿真验证（47423）

[47423](47423/continuation_summary.json) 由通用相邻 RPT 入口（[joule_mj1_adjacent_rpt_mscc.py](../../src/degradation/joule_mj1_adjacent_rpt_mscc.py)、[CLI](../../scripts/joule_mj1_adjacent_rpt_mscc.py)、[sbatch](../../slurm/joule_mj1_adjacent_rpt_mscc.sbatch)）在 `CPUcompute` 节点 `c4` 执行（22:33，ExitCode 0:0），验证了“任意 `(cell_id, start_rpt, end_rpt)` + 动作调度”从原生终点热加载续接的完整真实数值链路：

- 输入与初始化：加载 [cell8 RPT200 checkpoint](endpoint_shared_native/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json)（保留 `L_SEI,ref=4.867060575855003e-09 m`），采用 `cell_8` RPT200 11D 闭环物理参数、`results/7D/interval_posterior/formal_seed7_corrected` 查询行 `29`（`DMMHD`、`M`、`development`）经 [model/7D](../../model/7D/joule_mj1_7d_interval_model_corrected/artifact.json) 实时采样 1000 次（seed 1106）所得 7D 后验均值（标注 `posterior_mean_role="diagnostic_summary_only"`、`parameter_truth_available=false`、`verdict_emitted=false`）。先执行 accepted handoff→颗粒投影→一次 DAE 一致化，再完成 [RPT200 tail](47423/rpt200_tail.json)（`anchor_discharge_capacity_ah=3.147211 Ah`，编码 Q–V RMSE `0.012673`）与 `0.5C` 至 `10%` SOC 准备。
- 100 圈 MSCC 与终点诊断：连续执行 100 圈 `[1.5, 1.0, 0.75, 0.5]`，100/100 `completed`、0 失败、0 非有限值；SOC 零点保持 `3.147211 Ah`，`model_time_s` 单调递增至 `844278.29 s`，`boundary_accessible_fraction` 由 `0.979705` 降至 `0.977794`，100 圈合计 `mechanical_lam_increment_mol = 1.6590e-08 mol`（累计总增至 `1.7116e-08 mol`），600 个分段全池锂残差最大绝对值 `2.7121e-09 mol`、100 圈带符号和 `−1.3720e-09 mol`。随后在 [endpoint_0p1c_diagnostic.json](47423/endpoint_0p1c_diagnostic.json) 完成 0.1C 满充+满放诊断，实测模拟放电容量 `3.120205 Ah`（`nominal_soh=0.891487`，`soh_vs_anchor=0.991419`，`post_0p1c` 可访问比例 `0.977465`），与真实 `cell_8/rpt_300`（`observed_end_capacity_ah=3.092233 Ah`）编码 Q–V RMSE 为 `0.011641`；因仿真采用合成 MSCC 动作而非真实 `M` 协议，`source_matched=false`，仅作跨协议参考诊断。

## 空间积修复后 12×1000 先验池与共享 388D 训练（47541–47593）

在固相空间积 $\langle\varepsilon_{s,n}c_{s,n}\rangle$ 与作用域化 `corrected_spatial_averages` 修复（`ef8e7c4`）及未放松 `amount_tolerance_mol = 2e-09 mol` 条件下，独立生产 [12 池先验数据集](endpoint_shared_prior_1000_spatial_product/README.md) 并完成共享模型 [47593](endpoint_sbi_shared_cross_cell_12cell/README.md)（权重见[模型索引](../../model/11D/endpoint_sbi_shared_cross_cell_12cell/README.md)）：

- **12×1000 先验池**：Slurm 数组 `47541` 直接完成 `9/12`；`cell_22`（`47541_9`，`11:0` @ `cid=859`）、`cell_12`（`47541_6`，`11:0` @ `cid=529`）、`cell_21`（`47541_1`，`11:0` @ `cid=667`）均由原生 SUNDIALS `SIGSEGV`（无 `failure_report.json`）触发，经 `--recover-crashed-progress` 将尾部单条 `candidate_started` 闭环记为 `forward_failed`（不重抽、不替换）后由 `47565_9`（`00:13:48`）、`47566_6`（`02:47:09`）与 `47570_1`（`05:06:20`）`COMPLETED/0:0`。总计 `12,000` 次固定尝试，完成 `11,630`（`96.92%`）、`forward_failed 370`、`state_mapping_failed 0`、`configuration_error 0`、无残留 `.progress`，已检样本 `effective_wetted_fraction == 1.0`；旧 pre-fix 目录 [endpoint_shared_prior_1000](endpoint_shared_prior_1000/README.md) 保持隔离不复用。
  - 按组统计：训练集 `6` 池（cells `8, 21, 33, 47, 60, 77`）`5,823 / 6,000`；验证集 `3` 池（`12, 38, 73`）`2,892 / 3,000`；测试集 `3` 池（`22, 43, 66`）`2,915 / 3,000`。
- **共享 388D→11D 训练与分组评估（`47593`）**：修复共享流水线 3 处发布前缺陷（`load_query_provenance` `source_qv_path` 关键字、`_SingleBatchLoader`、`prepare_shared_inputs` 的 `cell_groups` 键；前置失败作业 `47581`/`47586`/`47589` 均未发布部分输出）后，`47593` 于 `c4` `COMPLETED/0:0`（`00:03:20`）。`200D Q–V + 训练cell等权标准化 188D`，精确 `2000` 次 Adam 更新（`batch_size=256`，`seed=0`，CPU，`first_update_loss=8.653481` → `last_update_loss=1.541270`）。
  - 冻结模型成对 NLL：`train`（`5,823`）均值 `1.4944`（打乱基线 `50.8452`）；`validation`（`2,892`）均值 `66.8873`（打乱 `68.7391`；`cell_12: 71.8196`, `cell_38: 52.5651`, `cell_73: 75.8180`）；`test`（`2,915`）均值 `49.7800`（打乱 `57.8838`；`cell_22: 39.5604`, `cell_43: 68.0556`, `cell_66: 41.8056`）；`prior_only_baseline` `6.0572`（`SE=0.0741`，`154/1000` 联合物理域）。
  - 验证/测试 query 原始 flow 采样（每电芯 `1000` 次、`finite=1.0`）联合域命中比例：validation（`cell_12: 0.869`, `cell_38: 0.571`, `cell_73: 0.489`），test（`cell_22: 0.750`, `cell_43: 0.884`, `cell_66: 0.868`）。
  - 边界与结论：6 颗训练电芯上显著收敛且在 `validation`/`test` 整体低于条件打乱基线，但未见电芯 NLL 显著劣于训练电芯及无选择条件化的先验基线，`parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
