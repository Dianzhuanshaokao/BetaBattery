# 退化与 P2D 模块规范（src/degradation/）

## 终点状态映射接口要求

`joule_mj1_endpoint_state.NativeEndpointContext.from_engine`只读携带原生对象、边界/LAM/handoff、SOC/时钟、固定7D和SEI参考量；原生Solution不复制或推进，来源元数据不认证状态可续接。`EndpointStateMappingRequest`分开携带11维采样坐标与物理值；`apply_endpoint_state_mapping`要求显式mapper，缺失时抛`EndpointStateMappingUnavailable`，不默认恒等或均匀化。

`project_particle_fields`只处理明确的`(x,)`活性分数、`(x,r)`浓度和轴向/径向体积权重。按根§5.1比例缩放eps_s、用新权重计算常数浓度偏移，保留相对活性分布和浓度梯度；越界候选不可应用，不裁剪。输出只包含建议数组和颗粒锂前后/差额，不冒充原生Solution或完整库存一致化。真实网格提取、同域handoff、IC写回、SEI/孔隙/电解液派生场和DAE初始化须由明确的模型适配实现，不因数组投影成功而自动视为具备这些能力。

真实初值适配由`joule_mj1_endpoint_initial_state`负责：先将源Solution应用既有accepted handoff，再提取颗粒字段并投影正负极活性物质体积分数及颗粒浓度四个IC，继承其余状态，以IDAKLU `calculate_consistent_state`构造一次一致初值。raw源库存、accepted-handoff基准与candidate投影差额分别记账；后续runner使用target→target identity handoff，不重复转移。checkpoint保存点须区分0.1C满充、放电结束与整场RPT结束，保留原batch事件与11D/7D及物理候选来源。显式校正后handoff须使用校正audit中的颗粒锂、电解液和孔隙体积目标；已有放电零点的端点进入MSCC准备时只执行0.5C到10%。数组、模型装配、一致初值与实际积分验证分别记录；运行状态见[成果摘要](../../Achieve.md)和[MSCC结果索引](../../results/MSCC/README.md)，不得由组件测试推断物理验收或参数真值。

## 当前主线：相邻 RPT 区间 7D（2026-11-08）

按根 AGENTS 的逐 cell/相邻 RPT 区间路线开发：11D SBI 为无真值初态/特征，M/D/H 为当前协议，每个候选独立跑 100 圈，终点比较完整 CC-CV Q–V 与容量。全部 cell/区间完成且通过后才完成总任务。禁止强绑定、SHA、门禁和过度防御性开发/验证；下文历史流程不再作为当前要求。

通用执行入口为 `joule_mj1_rpt.run_nominal_rpt`、`joule_mj1_trajectory.run_nominal_trajectory(start_rpt_cycle=...)`、`calibration.joule_mj1_7d_simulator.simulate_interval_candidate` 和 `calibration.joule_mj1_7d_interval_runner.run_interval_candidate`。正式区间 campaign 从 `scripts/joule_mj1_7d_interval_campaign.py run-candidate/run-task` 调用 source runner；`scripts/joule_mj1_7d_interval_pilot.py` 是同一 runner 的独立 CLI wrapper。旧 cell-1 名称与 GP/MCMC 路线已退役或退为历史参考；M/D/H 区间已有实验性 7D 权重（`model/7D/joule_mj1_7d_interval_model_corrected/`），现有固定机理隐态/储液池仍属显式迁移假设，MSCC 专属 7D 区间辨识尚未建立。

## MSCC 引擎接口

`joule_mj1_mscc.JouleMj1MSCCEngine`只消费调用方已组装的11D/7D候选、显式`AccessibleDomainBoundary`、IDAKLU solver factory和网格/守恒容差；它不选择posterior输入或补造机理隐态。`prepare()`按根§5.1先0.1C CC-CV放电至2.5V/0.175A，随后以额定3.5Ah、0.5C充至10%；低压终点是SOC零锚。`run_cycle(action)`按10→20→40→60→80%四段CC、到达80%或4.2V后恒压至0.175A，再1C回10%。分段造成的库存对副反应差额先记录，整圈合计仍用原`amount_tolerance_mol`拒绝；单段的电解液、体积和其余边界门不放宽。SOC使用有符号Discharge capacity积分/3.5Ah。命名事件缺失或物理/边界门失败均保留真实终止和失败信息，不把时长上限视作完成。

`fork()`复制当前引擎状态：原生解只作下一步只读起点，并保留边界、机械 LAM、待应用 handoff、SOC 零点、电量计量和累计时间。分支不回写主状态。CLI汇总现另存逐圈及分支累计锂账（`branch_cumulative_ledger`），只记录不新增阈值；`from_rpt_endpoint`保留`source_status`、`source_member`和可用的`eleven_d_draw_index`，缺失字段不伪造。热续接不把新的 `theta` 或 `eps_s` 写回浓度场。原生空间分布和全部机理/账本状态按既有续接保留，不调用额外均匀化或theta/eps_s校正算子。`R_f` 按 `rho=R_f/5 nm` 进入电阻率；死锂衰减参考厚度使用组装时的 `Initial SEI thickness [m]`，热续接不把后来的厚度写回该参数。电解液初值满足 `N_e=c_e,0 V_e`。可访问子域内部满液，干区只记在域缩小、干孔和干区固体账中。活性模型固定298.15K，并复用物质体积孔隙率、正极current候选、负极jtot分量容差`1e-10 A·m⁻²`及`corrected_spatial_averages`。`EngineResult`只暴露五个实际可提取观测及单位、当前调用轨迹/时间/退化增量和终止原因；原生Solution留在引擎内。组件回归不证明真实DFN可积分，实际求解证据由MSCC运行索引维护。


> 2026-11-07 起：active 仿真/训练路径不再使用 SHA 绑定、审批字段或预算放行门；只保留物理有效性、有限性、库存和协议事件检查。仿真结果在 `results/7D/`，模型权重在 `model/7D/`。下文涉及“批准/授权/SHA 绑定”的历史描述按此更新理解。

> 2026-11-09 标准链收束：本文提到的旧 7D 审计/干涸/比较 CLI（`scripts/joule_mj1_7d_{identify,lithium_audit,dryout_audit,continue,simulate,posterior_*,campaign,calibration_flow,evidence,acceptance,observation_manifest,select_posterior_draws,train,simulation_comparison,interval_identify,interval_11d_cache}.py`）已随旧线删除；对应库函数、历史结果与本文记录保留。标准区间链见 `calibration.joule_mj1_7d_interval_runner` 与 `scripts/joule_mj1_7d_interval_{campaign,pilot,train,infer,closed_loop,validate,visualize}.py`。

## 2026-11-06 退役（native/IDAKLU 诊断链）

已删除 degradation 侧 `joule_mj1_failure_equations.py`、`joule_mj1_ocp_expression.py`、`joule_mj1_idas_error_test.py`、`joule_mj1_idas_nonlinear_diagnostic.py`、`joule_mj1_time_diagnostic.py`、`joule_mj1_plating_projection.py` 及 patch/sha 文件。`joule_mj1_idaklu_diagnostic.py` 保留为主线 failure context，只移除 native reader 分支；Stage B-F/EOL 骨架不在本次范围。恢复：对退役提交的父提交执行 `git checkout <parent> -- <path>`。

步骤观察与时间校验诊断状态experimental：forward的可选progress_callback区分forward圈号和PyBaMM日志圈号；进度事件发布同一日志映射得到的零基step_index、phase与step_spec，无法映射时三者保留None，不从猜测补造步骤身份；step-end不是命名事件/物理接受，原SolverError优先于observer故障。failure_step_diagnostic只使用可信callback活动步骤，不从缺失solution猜相位。`joule_mj1_time_diagnostic.py`限定PyBaMM26.4.3，只在原静态时间校验ValueError时生成有界、精确浮点诊断，退出恢复原descriptor，拒绝嵌套/并行；不排序、去重、改时间或solver。原ValueError后可额外扫描至多48层注册调用帧，捕获可用safe窗口标量/有界t_window与Solution.__add__两侧段数、dtype、首尾精确值及比较；缺失明确标识，不保留frame/native引用，正常积分路径不扫描。原safe循环配替身integrator及静态数组复现只证明可能的零进展路径，不证明39065/39146的实际dt或物理原因；真实诊断仍需独立预算。

## 1. 职责与实施边界

`joule_mj1_failure_equations.py::audit_native_return_state`只接受26.4.3已离散模型、captured末返回行及显式输入；复用原诊断metadata，状态数、slice、scale/reference逐项匹配后才用关键字inputs求值。最多512状态/32变量，状态副本只读，不建模型、不调用solver。RHS是动态方程右端，yp未保存时ODE/完整DAE残差不可得；只描述原缩放代数块Jacobian，不设通过阈值。正式入口负责原四步模型重建及独立执行预算；接口/替身检查不证明真实求值成功，见[审计索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/README.md)。

`audit_native_expression_backends`复用该门，并要求同一39153参考的RHS/g/表面浓度精确相等，才在只读同一点比较已离散表达式的Symbol/CasADi值。命名inputs保持动态绑定，CasADi Function仅调用一次；两backend的sto分别核对高精度参照资格，缺失/形状不符/非有限值均不得标记完成。原生IDAKLU未被求值，完整DAE残差仍缺yp，差值不作物理门或根因证明。原静态CLI的新purpose及当前预算合同见[DFN表达式索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/README.md)。

`joule_mj1_idaklu_diagnostic.py`为原SolverError后的有界只读摘要：锁定26.4.3的实际IDAKLU后处理代码对象，只读取traceback中仍可访问的原生字段、末返回状态与模型变量切片元信息，不patch安装库、不求解或修改状态。基础/派生forward默认关闭capture_idaklu_failure_context，只有显式诊断分支启用；摘要自身失败不覆盖原异常。当前实现对y与yp都仅保存同一末返回时刻的≤512项raw scaled值，不复制完整大数组；yp为空/缺失/形状不符时标明不可用，非有限项记null并保留计数，不补造导数或残差。39150仅保存yp元数据，旧产物保持不变；39262已配对保存同一返回点y/yp；该读取器仅记录；质量矩阵/残差由独立静态入口评价。raw scaled状态/导数、原生返回时刻与字段可用性不作为物理接受、失败Newton态或真实失败时刻证明；实际观测仍需独立预算，见[诊断索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/README.md)。

单批诊断CLI已有experimental的IDAKLU对照分支，方法/代码开发已获批准；实际单批执行仅限独立合同登记的用户批准范围。使用同一SHA接受态与物理合同，容差从绑定base读取；精确限定PyBaMM26.4.3/pybammsolvers0.6.0，空构造的默认options与独立JSON比较。保留通用Solution时间错误观察，Casadi safe调用帧不适用；算法、代数一致初值与输出采样差异显式记录。空构造和替身回归不证明真实五机理模型可积分、跨solver交接或整场RPT通过；入口、合同与边界见[对照索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/README.md)。

同一CLI的nonlinear_probe分支直接读取SHA绑定的参考manifest，先核对实际36项默认options及root/IC设置，再只传主积分系数0.9；其余35项、容差和物理输入保持，失败不放行状态。数值路径影响整批含首CC，不称精度等价或生产solver切换。方法批准与独立执行预算分开，入口和资格见[探针索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/README.md)。

当前配对y/yp诊断复用该CLI及原SolverError读取器，冻结默认IDAKLU选项，不评价残差或增加异常后的求解；独立合同默认不授权执行，见[当前导数观测索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_derivative_context/README.md)。原39150仅yp元数据、39155仅无yp的静态表达式结果，均不追补历史数组。

`audit_native_returned_residuals`为当前静态返回态审计：严格配对y/yp与模型slice/scale/reference，读取实际离散mass_matrix.entries，使用完整yp计算F=[M_d@yp−rhs;g]，分别报告Symbol/CasADi及矩阵指纹。未知/非有限M、非零代数底行、错误布局或溢出均拒绝或标不完整，不默认单位阵或修状态；F是未加权返回样点描述，不是native IDA范数、失败Newton态或物理门。39263已有原185维返回点的实际M/F证据且预算关闭，完成标志只表示静态求值，不作为物理或native收敛验收；入口与独立预算见[当前残差索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_derivative_context/returned_residual_audit/README.md)。

`audit_ocp_expression_candidate`复用已有状态/metadata/M读取器，比较原式与候选的Symbol/CasADi RHS/g/三变量和同点未加权F，并给出CasADi的d(g)/d(raw_scaled_y_alg)差异；每模型各一次CasADi Function。原式Symbol须精确匹配39263，候选不得改变原slice/scale/reference或M；该块不是IDA完整Newton矩阵，不设atol/物理门。CLI负责常量原式/动态候选的构造来源，库不独立证明构造历史；入口、范围与独立静态预算见[对照索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/README.md)。

单批诊断的OCP候选分支复用同一forward/检查点/物理接受路径，只在参数副本中采用已审查的常量原式/动态稳定式；39065接受batch0为初态，39264保存点不参与积分续接。方法开发不授权新求解；包括原一致初值在内的单批计算须独立预算，单批完成也保持full_rpt_protocol_complete=false、next_m_cycle=None，见[单批索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/README.md)。

`joule_mj1_idas_error_test.py`是隔离原生观测补丁的有界读取接口，当前方法/补丁/接口代码开发已获批准；39302隔离构建/静态导出门/唯一导入检查通过且预算关闭，新DFN/IDASolve/IC执行尚未授权。只读同一原生IDASolve调用的主状态误差测试快照，最多512状态；masked WRMS按完整状态数归一化，ee/ewt/ck与分量排名不是DAE残差或物理接受。原生返回flag与C++无进展保护可能改写的Solution.flag分开登记；未捕获向量时仍保留返回身份，不把−3单独解释为原生error-test。现有失败读取器仅在隔离构建提供error_test_snapshot时附加该字段，原安装版默认输出保持。39302已通过隔离构建和导入；同一原生观测合同的rpt_capture独立预算块继承关闭39262输入，现有RPT CLI显式私有扩展模式设置一次exec环境并核对实际加载来源，默认路径不启用捕获。组件/预检不证明实际采集或REST1通过，新DFN/IDASolve/IC仍须独立批准。


`joule_mj1_idas_nonlinear_diagnostic.patch`与同名Python读取器是已批准开发、已完成39310/39352有界实际采集的C-only NLS观察组件。原39310/39352补丁仅叠加修改idas.c；当前获批的rate拒绝观测扩展涉及idas.c/idas_nls.c/idas_impl.h，IDAMem仅在私有尾部增加本次尝试的非拥有指针，公开ABI/头文件及原C++保持；IDANls返回后/Restore前有界复制，terminal同call一次结构化输出。读取器限制64KiB行和每缓冲区512项，绑定原生call/flag/状态数，缺失/重复/非有限值显式记录；不重建Newton态或评价残差/物理门。执行只由同一原生合同的nonlinear_diagnostic新预算门控制；构建/加载验收必须先于原单批调用，旧预算不恢复。详见[统一准备索引](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/README.md)。

本包分两层，**活性等级完全不同，不要混用**。

**SBI 主线底座（活）**：`initialization.py` 是 0.1C SBI 用的**准平衡初态执行器**——把根 §3.3 的 11D 准平衡等效状态（`c_s,max·theta`、电解液 1200 mol·m⁻³、298.15 K）真正跑成一次命名 CC-CV，提供 `decode_mj1_intrinsic_sample`、`BolConditioningPlan`、`CasadiSafeMj1BolRunner`、`execute_bol_initialization`、`require_leg_completion`。它是 SBI 的 forward 底座，不是老化/寿命工厂。

**Stage B–F 骨架（未验收）**：`simulator.py`、`data_factory.py`、`protocol.py`、`rpt_features.py`、`eol_*.py`、`boundary_discovery.py`、`capacity_calibration.py`、`mj1_{dva,official_positive,reference_audit,scu_rc}.py`、`transition_audit.py` 共 20 个恢复模块。它们在 2026-10-13 的清理中曾随旧管线删除，随后按用户判定（Stage B–F 属"还未实现的开发，保留入口"）**整组恢复**（根 §6.4）。**恢复的是代码，不是有效性**：这组旧模块没有相应回归测试或 Joule 运行证据，`mj1_*.py` 四个还依赖已删的 VITO 摄取线之外的 MJ1 标定模块。它们可读、可作为重建起点，但不得当作已实现功能调用，也不得用它们的旧 VITO 结果充当 Joule 结论。

面向 Joule LG_MJ1 25 °C 的物理正向模型和未来全寿命数据工厂仍属于目标；当前已确认 11D 模型/状态和 7D 信息先验，但这不代表已有 Joule BOL 或 7D 后验。

## 2. 当前物理模型

固定 `configs/cell_specs/lg_mj1_spec.py` 的 MJ1 OCP/几何，使用根 §3 的 11D 与联合物理域。snapshot 采用准平衡等效均匀 theta，不借 `initial_soc` 或 DVA 覆盖；0.1C CC-CV 只启用 constant SEI（总厚 5 nm 映射到 R_f），不标定 ageing。电势由 DFN 代数系统在放电电流下求解，不硬赋端电压、不补造充电/CV/静置历史。

`joule_mj1_ocp_expression.py::anode_ocp_mj1_stable`是已获方法/代码开发批准的独立算术候选，读取原函数字面系数，精确合并可表示的常数和；有界指数余项保持同一实函数，不拟合或裁剪状态。原规格文件及默认OCP绑定不变。7项无DFN/solver检查覆盖Symbol求导及CasADi原生一二阶AD、零点、相邻浮点、向量/参数函数和饱和尾部。采样算术一致不证明全域浮点等价、未知Newton域或REST1根因；原正指数项溢出限制仍在。实际模型评价/求解须独立合同与预算，见[候选审计](../../results/7D/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/ocp_expression_audit.json)。

Casadi safe、`rtol=atol=1e-3`、`x_n=x_p=r_n=r_p=20`、`x_s=10` 是当前 0.1C 诊断配置。失败时不得补造曲线，也不得把时长上限当作完成；求解必须到达命名的电压/电流事件。耗时模拟须通过 Slurm 在 `CPUcompute` 运行。向 `/data/lab/simulation/BetaBattery` 写入大分片前，先检查目录创建、写探针和至少 5 GB 可用空间；检查失败时回退到 `results/`。

## 3. 7D 老化与相邻 RPT MSCC 接续（实验与验证进展见 results/）

五机理保持 SEI、干涸/电解液损失、析锂/剥离/死锂、正负极 LAM、开裂/裂纹面 SEI；依据 Li et al. (2025)，DOI `10.1038/s41467-025-57968-3`、Zenodo `14995785`。7D prior、顺序和数值权威在根 `AGENTS.md` §4、[7D prior](../../configs/joule_mj1_7d_prior.json) 与 [7D prior 边际](../../configs/internal/joule_mj1_7d_prior_margins.json)（不引用已清理的旧名 `mj1_li2025_7d_informative_prior.json`）。通用相邻 RPT MSCC 接续入口见 [joule_mj1_adjacent_rpt_mscc.py](joule_mj1_adjacent_rpt_mscc.py)（薄 CLI 为 `scripts/joule_mj1_adjacent_rpt_mscc.py`）。

`li2025_7d_parameters.py` 是参数运行层：从唯一 JSON 读取 log10 三角边际，当前按独立边际抽样，提供显式 RNG、坐标编解码、已有 PyBaMM 键的严格赋值、25 °C 固定上下文及机理选项。死锂衰减和镀锂/剥离速率经 PyBaMM 26.4.3 O'Kane 函数桥接进入 DFN 所需键；这是明确的公式迁移假设，Li2025 定制实现等价与完整 MJ1 标定仍未验收。组件回归位于 `tests/test_li2025_7d_parameters.py`：18项覆盖严格键、显式SEI参考厚度和非众数参数依赖；三个桥接表达式与本机26.4.3官方函数的符号ID一致，见[桥接审计](../../results/7D/degradation_priors/li2025_7d_parameter_bridge_audit.json)。这只验证公式/接口，不证明完整DFN等价、非25°C物理有效性或7D可辨识性。配置未登记参数相关结构；独立边际只实现现有 prior contract，不表示已完成 Joule 标定。此层不自动补齐 MJ1 ageing 参数或潜状态，forward技术运行由显式候选组装及结果索引另行登记，7D posterior仍未交付。

`joule_mj1_7d_fixed_parameters.py`仅在显式11D joint draw、7D向量和100圈机理/储液状态下组装来源标注的迁移候选；`joule_mj1_7d_forward.py`执行单个M循环、明确时长的REST/脉冲及名义RPT子批次。旧`run_rpt_discharge_conditioning`只证明0.1C完整放电子段，`next_m_cycle=None`，不得用于新完整RPT续接。`joule_mj1_rpt.py::run_cell_1_nominal_rpt`使用SHA绑定的Fresh34个首行电压代理，按`joule_mj1_protocol.py`的两mode计划逐批守账：通常144步/38批；RPT100从已确认有效0.1C放电起点条件化，执行74步/20批，未执行的前缀必须显式标注。0.1C容量记录与最终两mode完成事件分开，完整成功后才放行下一M，RPT500无M501。模型SOC按官方充入量标签公式作为响应，不能强制等于老化源SOC；源首行停止事件与脉冲取样时刻仍未核实，source_matched保持false。方法批准不授权新求解，数值入口须另有独立预算。

`joule_mj1_trajectory.py::run_cell_1_nominal_trajectory`为同进程外层编排库，固定调用方提供的候选，复用单场RPT和单圈M生产者；按cell_1_stage_list先完成M101–200再RPT200，直至M500及RPT500，无M501。逐步推进同一状态/Boundary/Handoff/机械LAM/provenance，复核生产者的事件/物理/库存报告但不重算物理量。首次失败或回调异常停止，异常返回移除原生续接对象；公开进度不含native。该库不选择候选、不定义likelihood/预算、不提供跨作业RPT中途resume；当前只有无求解替身验证，实际完整轨迹仍未验收。

共享checkpoint读取器允许显式选择RPT的batch_index，但单批末态只具有技术续接资格，不能单独证明整场RPT完成；当前整场完成后的M交接由同一进程的完整编排完成。历史单mode→M技术链的源码/证据保留，不重标为新协议。`joule_mj1_dryout.py`为外部Li/EC/液量账的保守变体，未直接改写固定电极宽度。上述模块仍属实验性；组件检查、参数键齐全、初态已注入或单循环求解成功，均不能替代完整机理等价、7D识别和101–500圈闭环。

`joule_mj1_dryout_observables.py` 只从已完成的一段DFN Solution提取孔隙率、Li库存、总锂/副反应损失及SEI/裂纹面、正负极LAM损失，并报告库存与机理账残差；残差暂不设为科学通过门。旧 `scripts/joule_mj1_7d_lithium_audit.py`（已删除）能从已有SHA核验Solution的状态向量补读LAM并审计旧结果。PyBaMM当前模型没有动态EC物质量，不能从其轨迹伪造溶剂账。多循环拼接Solution须先选出一个完整cycle再交给该入口，避免把RPT与M的增量混算。

`joule_mj1_plating_projection.py` 是**仅用于数值续接诊断**的显式近零投影：要求原保存轨迹的全时空镀锂越零和最后状态转移锂量都低于调用方上限；将末态负镀锂节点投到零时，从同一负极网格节点的“孔隙率×电解液浓度”状态等量扣锂并核验局部锂账。原始轨迹/状态文件保持不变，另存投影副本和转移残差。38621/38622历史作业使用的是修改前仅记录加锂量、不扣电解液的非守恒版本，其源码SHA在各自manifest中；不得用新代码改称历史运行守恒。任一投影分支都不能冒充未修正五机理P2D的物理验收，或掩盖本周期历史轨迹的越零。

`scripts/joule_mj1_7d_continue.py` 对可信SHA绑定的保存状态，从离散向量、变量切片和scale/reference重建有名物理初值，绕开跨进程反序列化后PyBaMM延迟变量查找失败。38622证明该交接可完成M102六事件，但M102新出现局部负镀锂状态，仍按物理门拒绝传播。

在数值scale`0.00001 mol/m³`的显式候选中，RPT100与M101–M105已在CPUcompute逐圈完成命名事件并通过保存轨迹的局部状态门；这不等于连续时间非负证明或7D识别。`--compact-checkpoint`只保存已完成循环的PyBaMM最后状态，不删本次每步事件/轨迹；38627/38628分别验证了提取与跨作业重载，检查点稳定在约7.3MiB。外部干涸账由旧 `scripts/joule_mj1_7d_dryout_audit.py`（已删除）读SHA绑定的旧结果做独立审计，尚未反馈到DFN。

`scripts/template/joule_mj1_7d_rollout.py`（已于 2026-11-16 随 `template/` 清理移除，恢复见 Git 历史）在单个RPT区间内逐圈执行名义M协议，每圈保存事件、来源容量描述、局部状态门和独立精简检查点；任一失败停止，不跳过圈或跨越未执行的RPT边界。38629完成M106–M110，38630从其末态跨作业完成M111；仍属于同一单候选技术链，没有参数扰动、外部干涸反馈或真实脉冲R回验。

`joule_mj1_wetting.py`是实验性**传输部分**的干涸反馈：反应驱动孔体积以固定MJ1物理几何另存，边界润湿比例乘结构孔隙率形成液相填充体积分数供电解液浓度/Bruggeman传输使用；不把源脚本的有效宽度写入物理`Electrode width`。`JouleMj1SevenDForward(electrolyte_wetting_fraction=...)`仅对显式输入启用此模型。38631验证比例1与原DFN几乎重合、RPT100审计比例产生小容量响应；但该比例不是M111的已传播外部状态。反应有效面积、EC动力学和逐圈外部账尚未耦合，不能标为完整Li2025/MJ1干涸模型。

`joule_mj1_dryout_bridge.py`从完成的单循环物理孔体积、液相Li、SEI/裂纹面损失及LAM/镀锂变化构造一次有独立候选余额的Li/EC/液量更新。`scripts/template/joule_mj1_7d_dryout_transport_pilot.py`与`..._continue.py`（已于 2026-11-16 随 `template/` 清理移除）只在侧账与局部物理门接受后向下一圈传输DFN输入润湿比例，保存源/结果SHA、余额和精简状态。38667/38668分别核实RPT100→M101和M101→M102两个边界的Li/EC账及DFN液体体积交接；当前数值Li容许量`2e−9 mol`是实验性假设，不是测量噪声。该链仍未缩放嵌锂/SEI/镀锂反应有效面积或实现EC独立动力学。原`scripts/template/joule_mj1_7d_response.py`的8次固定扰动证明七个坐标可进入短协议响应，但正极LAM/负极开裂对容量极弱，不能据此宣称可辨识或后验成立。

`joule_mj1_lithium_balance.py`按RPT100锚点后的**增量**把活性颗粒、JR液相、外部储液、SEI、镀锂/死锂和非活性LAM锂池分账；不把100圈之前未知的非活性锂绝对库存置零。`results/7D/degradation_priors/cell_1_dryout_transport_feedback/lithium_pool_audit.json`用已接受的RPT100/M101/M102账和源SHA登记相对总锂余额；若以后改变反应面积模型或侧账规则，须重新核验该平衡，不能复用旧数值。

实验性润湿模型的`reaction_area_feedback=True`分支让主反应接口利用度、平面/裂纹面SEI的体积源及状态RHS、镀锂体积源使用同一润湿比例，保持plated→dead内部化学转移原式。`joule_mj1_7d_dryout_reaction_area_pilot.json`仅定义M101/M102各一次技术尝试；两圈的事件、局部状态与Li/EC/液量门已有技术证据，独立相对锂池审计位于对应结果目录。EC仍无独立动力学，初态/储液仍是迁移假设，不代表完整模型或后验验收。

所选`interstitial-diffusion limited` SEI速率没有EC浓度的直接动力学项，与官方Li2025扫描笔记本一致；不得为了补“EC动力学缺口”改成另一SEI机理。EC消费/液量仍须守账。干涸模型尚缺固定几何下可达活性物质量及可达/干燥非活性固相锂的守恒交换；仅改变传输与反应面积不能证明已实现源模型有效宽度减少的容量作用。依据与边界见[EC作用范围审计](../../results/7D/degradation_priors/ec_feedback_scope_audit.json)。

`joule_mj1_wetted_domain.py`是独立的可达域组件：固定宽/高/厚度、额定容量与温度，以单一可达面积比例同时定义电流密度、颗粒容量及Li库存，不叠加旧传输孔隙率/接口利用度倍率。`SolidLithiumInventory`与`transfer_solid_to_dry_domain`记录锚点后的六个干燥固相Li增量池；不把未知的此前库存置零，不凭聚合量重建重新润湿。`initialise_wetted_domain_from_state`保留局部固相状态，对电解液εc作统一倍率以满足给定前后总量，并显式标注空间形状保持的混合假设。可达面积比例是外部库存更新给定的边界状态，不是第八个待识别坐标，7D prior保持原样。机械LAM增量仍另行记账。当前已接入循环边界与独立DFN批次；38697完成M101事件但边界拒绝；修正后38698完成M101/M102各六事件、局部状态及逐批库存门，完整机理等价与长期数值行为仍未验收。PyBaMM26.4.3的SEI/镀锂损失输出使用物理宽×高，当前构建器在聚合前仅将这些mol/Ah输出乘可达比例，保持局部浓度/RHS及固定几何；LAM已使用可达A_cc，不重复缩放。

当前 `configs/cell_specs/lg_mj1_spec.py::get_base_params_mj1()` 是 11D BOL/快照底座，不含 7D 模型要求的 ageing keys 和所有固定裂纹/析锂力学参数。`build_li2025_7d_dfn` 由调用方显式提供完整 `ParameterValues`，遇缺少目标键会中止；不自动加载 M50/O’Kane/VITO 或旧 `degradation_config.json` 作为 MJ1 值。

已核对 Li2025 官方参考脚本：其干涸机理在 `Fun_NC.py::Cal_new_con_Update` 中跨循环更新电解液储液区体积、浓度和有效几何，不能用 PyBaMM 的 `SEI porosity change` 选项代替。`li2025_7d_model_options()` 仅启用 PyBaMM 内置的相关反应/孔隙率子模型；完整五机理模型和100圈内部状态续接仍待建立。来源差距与小批提案见 [7D 迁移审计](../../results/7D/degradation_priors/README.md)。

以下是**权威规格**。旧骨架（曾删除、2026-10-13 回滚）须继续逐条对齐本规格；组件测试仅覆盖参数层，不能代替机理级守恒、不变量、参考数值或 Joule 条件验收：

- 全部正参数在 **log10** 坐标取有限支撑三角分布，Table-3 五耦合 best-fit 为**众数**（不是均值），`Full_Exp2_NC_SA` LHS 扫描边界为端点。
- LAM 直接使用 PyBaMM `Positive/Negative electrode LAM constant proportional term [s-1]`，不使用旧 `[m.m-1]` 代理。
- negative kcr（源参数律）注入**显式温度函数**，不保留硬编码裂纹常数，不随意重标单位。当前注册量为固定 25 °C 标量且没有裂纹活化能；适配器只实现 PyBaMM 温度函数接口，不外推 Arrhenius 斜率。
- 25 °C 冻结 SEI 与负极扩散活化能。
- 源/单位/哈希审计为 `results/7D/degradation_priors/li2025_7d_source_audit.json`。
- 缺物理变量不以常数伪造。

Joule 的跨电芯共享/分层 7D 结构尚待确认，不能将旧"十颗 VITO 共享一组"扩展为 81 颗结论。11D RPT 有效参数与 7D ageing 参数不是同一个 posterior；DVA 只诊断不覆盖 eps_s/theta。

## 4. 工况、后续工厂与后线

- Joule 公开 M/D/H 为名义协议，未恢复完整 ageing waveform/静置/日历时间；不能把总容量或 500 圈表变成精确长期回放。每 100 圈 RPT 为观测身份；初始内部状态与准备过程未知时不强行赋 RPT 退化或置零。**Joule 现有 Q–V 始于 100 圈，不称真实 fresh BOL。**
- cell 1 的 `joule_mj1_ageing_observation.py` 候选电阻仅覆盖官方导出器处理且有实际SOC辅助表的 RPT100–400；500圈原始压差只作探索性记录。`joule_mj1_pulse_diagnostic.py` 只定义模型事件及取样资格，不凭名义SOC、Q–V或旧清洗时间生成波形；`joule_mj1_7d_comparison.py` 只输出容量/R的对齐残差，不定义似然或参数真值。
- pulse源loader另返回fresh/RPT100–400各模式18项原始充入电量与官方扣脉冲累计量、行列号及SHA，RPT500为NaN/false mask；Ah由官方公式和容量尺度推定，表内无单位明示。附加字段不改变冻结candidate观测/原SOC/R；缺少逐事件日志，不能据模式表块拼接真实时间/电流或偷偷替换模型SOC准备假设。
- 论文以fresh电芯各SOC对应电压确定诊断测量点，18项充入量的官方消费函数是响应整理而非控制器；不得将老化RPT的该项响应自动当作前瞻仿真控制指令。已发生RPT的条件重放与前瞻协议仿真应分别登记，不能凭来源可追溯就认定两者等价。比较完整R轴为136点，现有RPT100锚点34点、未来RPT200–400为102点；报告分别标注分母，不将RPT100记作未来验证。
- `joule_mj1_pulse_diagnostic.py::run_nominal_rpt_pulse` 另提供从显式PyBaMM状态运行单个rest–2C/10s–rest名义脉冲的入口，`extract_nominal_pulse_diagnostic` 分列模型首样点与10秒末端电压降；不能把任一值自动送入上述严格源对齐残差，源样点经过时间与目标SOC准备状态仍须核实。
- 共享/分层 7D 及工厂规模/分层待确认；旧 VITO 六层 6000 主干/120000 分叉、`sbi_lg_mj1/bol_comparison` 与 VITO 0.5C 锚定/90→10% 初始化的**实现**属 §1 的未验收骨架（曾删除、2026-10-13 回滚），其**结果**按根 §1/data §1 保留为后线证据，不自动迁移、不改名为 Joule。VITO 长期工况含 17.23 天空档/driving 未复原，不能默认补成连续寿命。
- 未来完整执行的 RPT 时间/退化单独记录，控制循环/EOL/reward 时间与 RPT 记账分开。数据字段保留 9D P2D、10D belief、9D std、4D 双动作、3D diagnostics/risks、6D privileged、11D/7D 参数与环境/来源——这些是 Stage B–F 的目标合同（根 §5），当前**无实现**。
- 未来控制 MSCC/CV 协议继承根 §5，不能误称 Joule 原采集协议；温度/安全变量/终止与 fail-safe 不能靠经验伪值回退。

新增机理/状态续接按 TDD，先小批 forward 再预算确认。完成前检查参数单位/膜电阻/浓度初态/event/符号/lineage 与相关回归，不以模块存在或 legacy 单测通过宣称全寿命工厂已开发。文件状态和清理遵循根 §6。

`joule_mj1_state_transfer.py::cache_physical_state`是新入口的物理状态缓存，按源inputs求数值scale/reference，并恢复独立/组合状态及空间元数据；不改写状态向量。旧CLI内同名私有逻辑保留为冻结历史运行依赖，新入口不再消费它。`joule_mj1_wetted_domain_boundary.py`只在原Li/EC侧账接受后收缩可达域，单独累计干燥孔与固相；`joule_mj1_wetted_domain_forward.py`复用命名协议事件，先对齐初态Li/孔量，再从映射初态新开批次，明示模型时钟归零。实际循环原入口为`scripts/template/joule_mj1_7d_wetted_domain_pilot.py`（已于 2026-11-16 随 `template/` 清理移除），其结果索引见[可达域两圈验证](../../results/7D/degradation_priors/cell_1_wetted_domain/coupled_cycles/README.md)；不能将代码存在视为运行验收。

`JouleMj1WettedDomainForward.run_coupled_m_cycle`为M循环的可复用完整接受入口：输入显式可达边界及锚点后的机械LAM增量，按事件→局部状态→Li/EC/体积侧账→相对全锂池门的顺序处理。失败保留诊断且`accepted_for_continuation=false`，去除原生`continuation_solution/final_state`；文件I/O、posterior和观测误差不属于该接口。原两圈CLI与八候选响应共用它。原平均实现的八候选及数学修复后的双候选均已有短协议运行证据，见[结果索引](../../results/7D/degradation_priors/README.md)；修复后全八候选、长期行为与参数辨识仍未验收。

`run_coupled_rpt_discharge`与M共用同一个接受实现，所有调用均要求已准备的原生Solution，不能利用父类RPT100参数态特例跳过准备。RPT完整放电范围包含500，M续接锚点仍仅100–400，RPT500的next_m_cycle=None且M501拒绝。该入口不生成SOC准备历史或满充状态；当前只有替身组件证据，没有后续RPT实际运行证据。

这里旧入口的“完整放电”仅指首个0.1C mode的CC-CV子段，不能用它证明两mode完成或放行新完整协议的下一M。完整两mode编排已经由本节前述run_cell_1_nominal_rpt实现，34点Fresh参考电压代理及完成门方法已获批准；实际39065/39146均在首个0.5C批次失败，整场数值验收仍未通过。旧99M技术链不得重标为含缺失RPT尾段的源生命周期；方法批准也不证明精确停止/取样事件或source_matched。

`joule_mj1_7d_comparison.py::build_cell_1_7d_candidate_prediction`仅接受序列化的已通过记录，沿完整来源轴组装预测；原生产者负责SHA与求解/库存门。容量子批次的RPT圈号须与所选来源圈号相同，Fresh电压参考身份复用协议的路径/行列/轴校验。未预测点必须为None及false mask，不借源值补齐；比较默认要求完整覆盖，显式部分比较只输出可用残差。已接受0.1C容量子段不要求整场RPT完成，也不因此放行M；RPT100为条件锚点，不计入未来比较计数。原两圈CLI与参数响应共用它，不据部分覆盖宣称全寿命或7D识别已完成。

同模块的`build_cell_1_7d_candidate_prediction_from_trajectory`消费外层编排的序列化记录，核对顺序/终态/计数与父子身份后委托原builder。失败RPT中已接受的0.1C容量可保留，拒绝M及失败之后的记录不纳入；RPT100未执行的17个0.1C脉冲不补造，RPT500的34个R只记排除来源，容量仍沿源轴。完整轨迹标志不等于全源轴覆盖；该适配器不认证检查点、重算库存门或定义likelihood。

参数响应CLI在候选构造前保存已开始尝试的case_index/running记录，并输出RPT/M阶段事件；中断记录不能被当作进程仍存活或求解完成的证据，后续状态仍查询Slurm。同目录已有summary时拒绝重跑，不能将未终态尝试静默重新计数。

PyBaMM26.4.3的空间平均独立性检查忽略辅助域，并会错误分解变量分母。`joule_mj1_spatial_average.py::corrected_spatial_averages`按上游PR5813作项目内作用域修复，仅注册26.4.3，覆盖整个顺序进程的模型构建/参数处理/离散化；退出/异常恢复，未修改安装文件。此上下文不用于共享PyBaMM状态的多线程并行。当前响应CLI仅在显式双候选修复回归合同获批时启用，旧结果的库存/LLI/LAM门须重新核验，不能借原通过记录声称新backend已验收。

响应CLI的精简检查点只在完整耦合门及boundary_update均接受后写出，保存外部边界重映射前的DFN末态；同周期边界账、机械LAM、forward provenance和候选合同是后续消费所需的共同依赖。round_trip_verified仅代表SHA/数组/物理状态缓存的保存重载核验，不构成resume预算或完整restart消费者验收。已有原生状态可用于无求解回放，不能从summary/轨迹补造历史检查点。

`joule_mj1_checkpoint.py::load_coupled_checkpoint`只消费显式project/source_run内的summary、manifest、native state及各SHA，按明确case/cycle核验事件/局部状态/边界/全锂残差/保存位置后才反序列化；支持响应cycles列表和单周期诊断cycle记录。返回原生末态及已接受的下一边界/Handoff，不执行remap、模型构造、求解或预算授权；调用方仍须绑定候选/运行合同。旧manifest源码SHA用于provenance，不要求当前wrapper逐文件等于旧运行源码。当前固定M152诊断逐case独立消费该接口；真实M151/M152仅完成无求解消费审计，不证明后续求解或跨RPT准备合格。

`JouleMj1SevenDForward._run`通过PyBaMM experiment-error callback保留原始SolverError及真实cycle/step/条件日志；PyBaMM返回部分Solution且未外抛时仍标失败，不提供continuation。`solver_error_event`只从真实日志定位failed_active_phase/not_attempted_phases，缺失索引不猜测；默认stderr日志保留。组件替身验证不等于真实故障重放，也不确定物理根因，不改变solver参数、状态或门限。

NLS观察的39310版本已完成实际编译/同call记录，但REST1仍失败、预算关闭。当前补丁仅在同点添加现有公开current-iteration getter的只读metadata，旧无该字段的日志保持兼容；39352计数版已构建并采集计数2/getter0，REST1仍失败，预算关闭；算法分支以该运行源码审计为准，物理根因未确定。

当前rate拒绝观测复用原判据的m、norm/rate/threshold/tol，delta与ewt各≤512；不额外计算norm/残差。内部尝试首轮清除旧记录，IDANls返回后解绑，仅raw902且回调/外层迭代号匹配时随同call终态输出。读取器保留旧记录兼容，输出不构成Newton态重建或物理通过。代码/组件及只读输入验证已完成；独立39359已完成实际编译/加载和同call rate记录，REST1仍失败且预算关闭；正极jtot的范数贡献不构成物理根因或模型验收。

`joule_mj1_positive_current.py`是已批准开发的实验性正极jtot局部消元组件：只适用登记的零正极SEI/析锂、单正极相/粒径、对称BV范围；本地options副本不改global/负极。只重建两个原jtot状态输出别名，既有total-average定义保持。状态投影只删除指定辅助变量，其他宽度/scale/reference和源索引必须一一保持；接受态资格由外层合同独立核验。组件测试使用符号子模型和合成185→180数据并拦截DFN构造；实际结构和同返回行比较已有39391静态证据；全域等价与继续仿真仍未验收，不接默认forward。

正极候选静态比较复用`joule_mj1_failure_equations.py::audit_positive_current_candidate`，只接收已构建模型和既有返回行；其调用须实际审计预算；39391实际同点比较已完成并关闭预算，不能据此恢复执行授权。wetted builder/forward的positive_current_candidate默认False，只在显式True且build_model前替换正极。比较器核验行序、StateVector依赖和按源索引投影，再描述RHS/保留g/登记输出差异，不恢复失败态、不宣称全域等价。

正极候选单批验证复用既有RPT诊断CLI及`positive_current_candidate=True`接线，默认路径不变。新mode只由原生统一合同的`positive_current_candidate.rpt_probe`独立批准门控制，使用原安装版IDAKLU/原式OCP；从39065接受batch0走既有润湿域IC/守恒审计至候选batch1，保留失败时y/yp观察。39392独立单批已完成四步含REST1，随后bridge体积边界拒绝、预算关闭；完整状态数组映射资格未升级，单批输出不放行完整RPT或下一M。39392的旧bridge将plated体积设0、DFN孔隙含plated/dead厚度；新计量方法已获开发批准，守恒门不变。

`advance_dryout_boundary`与`advance_accessible_domain_boundary`现要求显式正有限`lithium_metal_partial_molar_volume_m3_mol`；coupled forward从既有`Lithium metal partial molar volume [m3.mol-1]`取值，不新增待识别参数。输入的plating增量是已按可达域合计的plated+dead净摩尔变化，乘V_Li一次并保留符号；内部plated→dead转换不重复计量，不增加EC消耗，不再乘面积比例。39392保存标量在新账中通过属于组件回放，不改变旧拒绝或生成续接态；随后39393独立单批重验已通过全部门并关闭预算，原生180维检查点可读；该事实不放行完整RPT或下一M。

`run_cell_1_nominal_rpt(...positive_current_candidate=False)`在显式True时给初始库存模型和每个批次runner传相同候选，False保留旧调用。新RPT100统一尾段CLI从已登记参数锚点开始，原式OCP/原安装版IDAKLU36选项/新金属体积账逐批统一，仍经既有完整事件/物理/库存/边界门。方法/代码及替身核验完成；39394实际统一尾段在11批接受后batch11 REST2失败，预算关闭。完整74步条件尾段不是144步实测协议重放，成功不在此入口执行M101或改变生产solver。

统一尾段39394的batch11失败观察仅复用现有`capture_idaklu_failure_context=True`和同调用lastreturned y/yp≤512语义。新CLI模式`--rpt-tail-failure-context`从SHA绑定39394接受batch10加载状态，原模型/solver/门和candidate/V_Li账不变；旧39065输入只作39262 solver历史证据校验，目标checkpoint来源独立登记。该接线未新增observer/物理方法或原生接口，代码/替身与只读核验不授权新积分；失败返回行不是可续接态。

39400现已实际捕获当前180维失败返回行y/yp并关闭预算。它只确认public Solution.flag及末返回点，未取得被拒绝trial的主误差估计/权重或独立native返回身份；不从代数yp/raw量级推断根因。既有私有原生观察器若复用仍须显式新运行预算与加载来源记录，默认生产环境不变。

固定batch11私有误差观察仅复用`error_test_snapshot`既有接口及39302CPP/39359IDAS，不改C/C++、模型或solver配方。它在主误差拒绝、IDARestore之前保存ee/ewt/id/ck/time/h/order，再按同native终态callID资格输出；不支持quad/sensitivity保持明确。preflight文件SHA不等于当前加载映射或实际180-state采集；私有输出不证明public39400失败必现、全域等价或物理根因。原环境和production选择不变。

39408原生上下文的native0/outer−3，经对应CPP源与默认滑窗0/0设置核对，属于私有返回时间不再前进保护；其main-state EE是同call内局部拒绝，不是terminalnativeFAIL。normalizer原本已验证captured_solve_call_id与solve_call_id相等，现仅将该ID显式保留输出，不改capture资格、算法或旧JSON；不得从局部排名直接推导物理根因。

当前正极180模型上的stable-OCP单批组合只复用既有`_candidate_ocp_parameter_values`与原constant/dynamic分派，不改规格系数/默认绑定或数据prior。数值抵消是待检验假设，局部negativejtot排名不证明OCP根因；此前185模型候选失败与非逐点一致的标量改善均保留。新flag独立预算门；39426实际组合单批REST2仍失败，预算关闭且无接受态，不据代码/替身或局部排名宣称修复，新的实际执行须另批。

获批corrected-trial扩展仅在原LTE拒绝点、NLS已收敛而本地误差未接受时，按同一snapshot复制C私有y/yp各≤512；不读取失败Newton迭代或改变状态。新增path环境变量非空才捕获/覆盖有界单记录，Begin重置、End保存真实native flag（允许0），保持C++/公共header/快照结构。读取器`read_idas_corrected_trial`核对同call与trial元数据；`summarize_idaklu_failure`仅在原SolverError框架和显式path下读取，错误不替换原SolverError。新累计补丁涉及四份C私有源，旧39359快照三文件及其证据不改写；组件验证不代表实际库构建、加载或trial采集，实际编译/DFN/IC/积分遵循独立预算。

`audit_negative_current_corrected_trial`是保存trial点的静态审计API：只消费显式配对trial，严格匹配完整y_slices/scale/reference并先确认algebraic行映射；不把raw returned row伪装为trial，不重排/投影状态。仅评价代数g、注册负极反应分项和原缩放坐标5行AD Jacobian，不评价RHS/M/完整DAE F、求解或物理接受。toy检查只证明组件行为；39626完成独立实际图构建和单点评价后预算已关闭，新评价须独立批准，CLI另强制180/152/28。

PyBaMM `y_slices` 可同时包含拼接父变量及分区子变量的合法别名；静态caller保留全名称/顺序/范围/scale/reference逐项相等和180/152/28检查，覆盖检验使用索引并集，不要求变量标签互斥，不删除别名或变换state。已完成一次模型重建不等于点评价完成，manifest明确区分scope_limits与actual_budget_counters。

`JouleMj1WettedDomainForward(...negative_jtot_atol_a_m2=None)`默认不安装容差hook；显式候选在现有Simulation逐step离散模型取得后、首次setup前，以变量身份/坐标核验180/152/28及5项jtot的scale=1/reference=0，仅设置该model.atol的五项，保留原solver标量及其他175项。复用已有模型时核验已登记数组不再覆盖；每step记录审计。该方法的39627独立单批已完成实际映射/IC/积分且四步接受，预算关闭；新范围与求解仍须独立批准，不建立通用容差框架。

统一RPT尾段仅在显式`negative_jtot_atol_allow_cv=True`时按180或带一个CV Current variable [A]的181候选布局映射，jtot身份与scale/ref严格核验，原固定模式保留180/152/28与索引要求。每步数组按实际N建立，其他N−5项含CV电流保持原坐标atol，39640实际完成注册尾段的全部3个CV181布局，20批74步均通过；仅覆盖此条件尾段，不外推其他循环。`run_cell_1_nominal_rpt`的可选分量参数默认None时不转发新kwargs，显式时每批收集/核验完整映射后才接受；此开发不授权新求解。

储液池供体加入量在producer bridge及independent validator均按`N_before*(V_added/V_before)`计算，余额仍为原`N_before−N_added+N_squeezed`；既有分支保证转移体积不超过供体，完全取尽比例为1。该实现修正不截零、不增容差、不改均匀混合/EC/体积假设或原接受门；39632原拒绝保留，保存标量通过不作新DFN接受证据。

39640完成RPT100条件tail后，通用checkpoint loader仍只返回单批provenance。消费末批19必须经完整tail消费门核验聚合资格/20批74步/源state与结束boundary身份，不覆盖原单批provenance或重复remap；39681已独立完成M101接续且预算关闭。

`validate_completed_rpt_tail`只消费JSON元数据，核验20/74与全部事件/物理/边界/库存/分量容差和源身份；`load_completed_rpt_checkpoint`在此门后复用原batch19加载器，再核验原生行数与最后CV audit一致。返回对象采用聚合provenance但不修改原record的单批provenance，不改Y或提前remap；新M101实验入口及source contract不能改变默认production或授权本身。开发检查只用fake pickle与真实JSON，实际加载和M积分另批。

39681实际验证了full-tail消费门→一次状态映射→M101六步与6条分量审计，原门均通过；0M102。该结果只覆盖固定源/候选，不将通用loader存在视为M102–M200或RPT200已验收。RPT200按现有_incoming_state要求completed M200，计划38批144步；新的M102–M200/99圈与完整RPT200有界编排方法及代码开发已完成，用户随后批准独立c10/4CPU/24h/no-requeue单次预算，该次39864已FAILED关闭，当前to_rpt200执行门false；新实际模型或求解仍须独立预算。开发阶段只用JSON和替身，0真实pickle/实际DFN或求解；旧M199/Casadi入口与已关闭预算不沿用。

`validate_accepted_m101_checkpoint`在真实状态读取前只核验39681 JSON来源、六事件/六分量审计、公版solver与原物理边界门；`load_accepted_m101_checkpoint`随后复用通用M101 loader并核验181行，不提前remap。`run_cell_1_to_rpt200`从该接受态复用M runner逐圈执行M102–M200，再调用完整RPT200；按实际变量身份核验CC/CV分量容差，接受回调保留原记录schema、原生状态SHA/往返与handoff cache。失败保留已接受前缀但不返回可续接native对象。此实验入口只在新独立执行门后运行，代码/替身交付不授权99M/144步求解，不切换production。

`joule_mj1_volume_observation`只向既有单相未处理模型注册只读输出，按实际primary phase参数和先乘后平均的域积分拆分膜/金属占据体积与a_k/a_typ；不改模型方程、初态、参数或接受门。forward的`volume_diagnostic=False`默认不调用它；显式候选只在同一成功批次解上提取端点，并在原物理/体积门前保留数据。原SolverError路径保留原状态/traceback，不用缺少诊断替换失败。组件/替身验证不代表实际模型图或数值验收；该候选随后获独立单批两步方法/执行批准，39872已完成观测后因原体积门拒绝而关闭预算，execution=false。分解解释当前模型/账差异，不作物理正确性或候选修正验收；任何新本构/账定义仍需科学确认。

`joule_mj1_porosity.py::MaterialVolumePorosity`为默认关闭的物质体积孔隙率候选，仅通过wetted factory的`material_volume_porosity_candidate=True`替换未构建的原ReactionDriven子模型。单相/单粒径/full-cell/26.4.3限定；固定`a_typ*L_SEI0`初始层参考，金属用`V_Li*(c_plated+c_dead)`，裂纹项先乘后平均。原独立外账/参数/prior/solver/门保持，本构与反馈改变。`audit_material_volume_porosity_graphs`只供独立执行门后各构造一次两种未参数化图，比较符号坐标/参数名/其他子模型类与孔隙表达式，不处理参数、离散、评价方程或读取状态；组件检查不证明实际图、离散坐标、交接兼容或物理正确性。方法批准仅代码/组件，后续独立39885已完成两次未参数化图构造并关闭预算；参数化/离散化/状态交接或求解仍须独立预算。

`audit_material_volume_porosity_initial_state`复用两次wetted factory、原显式dead-Li接线和`evaluate_wetted_initial_state`；保留原参数/solver/网格/boundary，比较两模型初始六池固体Li、液相Li与总孔体积。两个原边界门只作描述，失败也不修状态、接受旧态或输出续接态；作用域覆盖构造/处理/离散/评价的空间平均修复。39887已独立完成原锚点初态库存静态对照并关闭预算；不覆盖局部孔隙率、代数一致性或物理验收，新的实际执行仍须独立预算。

名义RPT的`material_volume_porosity_candidate=False`为显式实验开关：仅True时给初态probe和每批wetted factory传相同候选，False保持原调用；原dead-Li、分量atol、边界/库存门与M技术资格保持。完成provenance记录候选身份。95项库替身验证后，39945独立实际运行已完成20批74步且预算关闭；M101技术资格不等于M执行授权。显式material M接续现复用既有loader/runner/循环：四个checkpoint API以严格bool选择候选，39945聚合/manifest/74步审计先于状态读取，不回写旧单批record；M101及M102–M200/RPT200的新输出保留候选身份，缺失或默认false遇到material来源即拒绝。仅组件/替身与JSON资格已验证，新M实际状态读取/模型/求解仍须独立预算。

40090已独立完成material M101六步，40113随后完成99M102–200/594步与完整名义RPT200/38批144步，独立预算均已关闭。137条接受记录/738条映射与原门核验通过；0M201/训练，不自动放行下一圈。下一段复用现有轨迹循环和专用RPT200聚合来源门进行组件开发，真实状态加载/模型/IC或积分另需独立预算。

完整RPT200跨作业消费入口为`validate_completed_rpt200_checkpoint`/`load_completed_rpt200_checkpoint`：先校验SHA绑定的聚合summary/manifest、显式Fresh参考、完整M/RPT接受链和末批37侧车，再复用通用loader读取一个原生接受态；返回聚合provenance并保留原单批记录，不提前remap。`run_cell_1_nominal_trajectory(completed_rpt200_checkpoint=...)`仅在显式material/正极/分量atol候选下从201执行到500，复用原三段M/RPT循环；产物标为post-RPT200片段，不将其单独称为完整cell轨迹，也不把500圈当EOL。代码/替身及真实JSON来源资格通过后，用户另行批准的40165已完成300M/3RPT并关闭预算；414接受态/NPZ与原门审计通过，四作业条件证据链到500圈。新φ求解或训练仍须新独立预算，不据此称7D识别或物理适用性已验收。

通用`load_coupled_checkpoint`支持writer产生的`accepted_rpt100_batch`与`accepted_rpt200_batch`直接wrapper，kind/cycle/case/batch须对应；直接wrapper的相对state路径以其JSON父目录解析，全部显式路径与解析结果仍限制在source_run内。legacy attempts仍沿原规则解析。单批保持full_rpt_protocol_complete=false/next_m_cycle=None，不把RPT100部分态升级为M101起点；稀疏source manifest缺少job字段时保留缺失，外层来源门单独绑定job/candidate身份。

RPT的`publish_progress`仅发布当前身份/状态/计数/current_batch及solver事件，省略累计batches/容量记录/汇总audit；失败保留当前失败记录与原traceback。完整返回和`on_accepted_batch`保持原结构，科学JSON/NPZ/state继续由原writer保存。该纯日志修改在40318终态后合入，组件测试不代表新DFN验收；40318原执行源码/结果保持历史快照。

原生IC步骤文本关联由`joule_mj1_idaklu_diagnostic.py::observe_idaklu_step_stderr`提供，方法/代码批准为`call_3c8080f90f7f4733aafd4a6db6aa0e64`。26.4.3限定、serial作用域临时观察`BaseSolver.step`并完整恢复；只读同一regular stderr的64KiB窗口，不改变原FD位置/内容或solver控制。`step_stderr_context`/`step_stderr_callback`成对显式传入base/wetted runner，默认关闭；真实callback身份缺失保持None。started写入失败在原调用前退出，terminal写入失败不覆盖原结果/异常，诊断消费者须核对成对记录，不能据缺失/截断声称无IC错误。RPT500直接单批wrapper已纳入原loader的显式cycle/name/index路径，不提升full-RPT/M资格。代码/替身验收不授权真实状态加载或新求解，独立入口与预算以唯一仿真合同的`ic_step_context`为准。
