# MSCC仿真结果索引

本目录保存真实MJ1 P2D MSCC运行与诊断；每个作业使用独立目录，不覆盖旧数据。科学协议和参数要求见[项目规范](../../AGENTS.md)，当前工作见[Workthrough](../../Workthrough.md)。详细轨迹、输入与错误记录保留在各作业目录。

## 运行记录

| 运行 | 起点与输入 | 已核实结果 | 证据 |
| --- | --- | --- | --- |
| 47011 | cell1/RPT200；100→200 log10后验均值；动作[1.5,1,0.75,0.5] | Slurm FAILED/1:0，9分08秒；63完成、1失败、36未尝试。第64圈返回放电单批残差2.006314824e-9 mol触发原2e-9限制 | [summary](47011/summary.json)、[第64圈](47011/action_1p5_1_0p75_0p5_cycle_064.json) |
| 47012 | 恒定 SEI 快照 11D、100→200 的 7D log10 均值、RPT100 迁移隐态；动作[1.5,1,0.75,0.5] | Slurm COMPLETED/0:0，13分31秒；100/100完成，600个命名事件完成。这是引擎长期执行证据，不是固定 7D 后重做的终点 11D SBI | [summary](47012/summary.json)、[输入](47012/inputs.json)、[第100圈](47012/action_1p5_1_0p75_0p5_cycle_100.json) |
| 47013 | 与 47012 相同的三类输入；一次新准备，目标1000圈 | 已完成：1000/1000圈，失败0、未尝试0，准备完成；这是同一固定7D均值/动作/假设下的长期执行证据，不是终点SBI或EOL | [summary](47013/summary.json)、[运行说明](47013/README.md)、[输入](47013/inputs.json)、[配置](47013/config.json) |
| 47026 + 47030 终点验证 | cell1/RPT100 11D后验均值、100→200区间后验均值7D、显式隐态假设；RPT200 0.1C满充checkpoint；校正后RPT200 tail + 0.5C到10% + 动作[1.5,1,0.75,0.5] | 47026完成100圈M和完整RPT200并保存checkpoint；47030完成校正tail/准备/MSCC单圈，无违规。校正Q–V电压RMSE 31.97mV、容量相对误差1.52%；interval RPT200 RMSE 31.16mV。不是终点SBI或EOL | [运行说明](endpoint_rpt200_interval_mean/README.md)、[validation_summary_small](endpoint_rpt200_interval_mean/validation_summary_small.json)、[checkpoint](endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json)、[plots](endpoint_rpt200_interval_mean/interval/plots/) |
| 47033 端点SBI先验数据 | RPT200 checkpoint；200个注册11D先验候选；每候选只跑0.1C完整放电 | 116 completed / 84 forward_failed / 0 mapping/配置错误；104 train/12 validation；51:32；未训练 | [说明](endpoint_sbi_prior_200_47033/README.md)、[manifest](endpoint_sbi_prior_200_47033/manifest.json) |
| 47032 端点SBI smoke | RPT200 checkpoint；RPT100后验均值+11轴小扰动；每个候选只跑0.1C完整放电 | 12/12 completed，0 failed；10 train/2 validation；224D适配器读入 (10,224)/(2,224)；不训练、不是正式后验 | [说明](endpoint_sbi_smoke_47032/README.md)、[manifest](endpoint_sbi_smoke_47032/manifest.json) |
| 47031 长跑验证 | 47030 checkpoint；校正后 RPT200 tail + 0.5C 到 10%；3 圈示例动作表 | 3/3 completed、失败0、未尝试0、无违规；逐圈 SOC 10%、电压约3.2916–3.2917 V；非策略/EOL结论 | [运行说明](47031/README.md)、[summary](47031/continuation_summary.json)、[plots](47031/plots/) |
| 47035 端点SBI训练 smoke（修复前） | 47033 数据集；200D Q–V + 23D 原始条件块；5 epochs/CPU/seed 0 | pre-fix：training_complete；104/12；final loss 200.10；223D 保存/加载/log-prob 通过；非可用 posterior | [说明](endpoint_sbi_train_smoke_47035/README.md)、[报告](endpoint_sbi_train_smoke_47035/training_report.json) |
| 47036 端点SBI注册预算（修复前） | 同上；注册 200 epochs/CPU/seed 0 | pre-fix：training_complete；200 步；final loss 91.50；采样仍在 prior box 外 | [说明](endpoint_sbi_train_registered_47036/README.md)、[报告](endpoint_sbi_train_registered_47036/training_report.json) |
| 47037 端点SBI 2000-epoch 诊断（修复前） | 同上；2000 epochs/CPU/seed 0 | pre-fix：training_complete；final loss 43.23；训练 NLL 45.8 / 验证 49.7；原始样本 100% 在 box 外 | [说明](endpoint_sbi_train_diagnostic_47037/README.md)、[报告](endpoint_sbi_train_diagnostic_47037/training_report.json) |
| 47039 端点SBI 200D 修复 | 47033 数据集；整列 NaN 与零方差条件列丢弃（23 常量 + 1 NaN），输入 200D；2000 epochs/CPU/seed 0 | training_complete；train NLL -17.77 / validation 30.93；原始样本 82% 在 box 内，拒绝采样成功；104 行上过拟合，7/11 维无单曲线签名 | [说明](endpoint_sbi_train_fixed_47039/README.md)、[报告](endpoint_sbi_train_fixed_47039/training_report.json)、[spec](endpoint_sbi_train_fixed_47039/estimator_spec.json) |
| 47041 端点SBI 5000-epoch 预算 | 同上；5000 epochs/CPU/seed 0 | training_complete；train NLL -28.77 / validation 63.56（差距从 48.7 增至 92.3）；原始样本 88% 在 box 内；延长训练加重过拟合，瓶颈是 104 行 | [说明](endpoint_sbi_train_budget5000_47041/README.md)、[报告](endpoint_sbi_train_budget5000_47041/training_report.json) |

47011旧summary把未尝试数重复统计为72；本轮按100个周期索引核实实际为36，CLI已补回归修复，原summary不改写。47012计数与逐圈文件一致。47038 是修复前的 20000-epoch 诊断，在根因定位后取消，无发布产物；不再保留其权重或结论。47040 是扩大到 1000 个先验候选的数据集作业（同 checkpoint/7D/协议，`prior` 模式）；47042（5000 epochs）与47043（2000 epochs）已按 `afterok:47040` 排队训练同一数据集，事后按validation NLL选择。完成前不补写结果计数或结论。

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

本记录只证明该cell/初态/固定历史区间7D均值/动作在现行规则下连续100圈完成。历史动力学用于后续循环属于外推假设；没有更长时域、多动作、EOL或热安全验收，也没有确认单批差额的更深数值/物理根因。本轮未新增求解或改写历史运行产物。

## 后续运行的诊断输出

现有CLI在每个branch summary下输出`lithium_balance_diagnostics`，分别保留逐圈带符号差额、单批最大绝对值与超过原amount tolerance的批数，以及全池残差的signed累计/绝对和。不同fork分开统计；真实账本字段缺失或非有限时标partial，全无诊断标unavailable/null；合并CC/CV的非账本步记录不重复计数。该汇总不改变接受规则，也不回写上述历史作业文件。
