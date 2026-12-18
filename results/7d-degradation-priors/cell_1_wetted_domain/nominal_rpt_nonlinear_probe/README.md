# REST1 非线性收敛常数受控探针

## 状态

**experimental：方法与代码开发已批准，入口及准备核验完成，39154已FAILED并关闭作业额度，未通过单批验收。** [当前约定](../../../../configs/joule_mj1_7d_rpt_nonlinear_probe.json)由[现有单批CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)消费，复用原Slurm脚本；关闭作业额度的旧IDAKLU配置仅为历史快照。此处是当前问题的唯一结果目录，原始summary/manifest/首CC轨迹及日志本机保留，没有可接受的native续接态；最终状态证据见下文。

## 本次运行：39154失败，作业额度已关闭

39154由c7b907e单次提交，CPUcompute/c8/4CPU，集群本地2026-10-24 10:53:46–11:04:03，FAILED/1:0、10分17秒，Requeue0/Restarts0。实际1批/2步：首CC事件完成，REST1报原始IDA_CONV_FAIL，pulse/Rest2未尝试；0整场RPT/0M/0重试，无接受native。原[summary](summary.json)及完整traceback、[最终状态检查](terminal_audit.json)分别保留原结果与关闭记账。617秒×4仅为0.6856分配核小时，实际CPU/RSS记账不可用，不把TotalCPU的零占位当实际零。

| 参照 | 主积分系数 | 原生日志失败t / h | 首CC保存点数 | 单批结果 |
| --- | ---: | --- | ---: | --- |
| 39150（既有参照） | 0.33 | 3140.65896946336 s / 2.70493375774639e−70 s | 798 | REST1失败 |
| 39154（本次） | 0.9 | 3144.88905327365 s / 5.81025884107841e−71 s | 769 | REST1失败 |

首CC结束时刻差−3.8935e−5秒、带符号放电容量增量差+1.8927e−8 Ah；保存网格不同，不能称逐元素等价。日志失败t差+4.2301秒只描述对判据的敏感性，不代表已接受的额外传播或已改善精度；本次唯一覆盖未通过四步验收。callback的experiment_time=2888.662662399945秒是保留的REST起点日志值，不能代替原生日志失败t；本次未启用原生状态抓取，不能声称持有失败Newton或末返回状态。

[提交清单](../nominal_rpt_nonlinear_probe_submission.json)在sbatch前核验54源/37输入/9安装源及二进制；运行glob另收录的`joule_mj1_failure_equations.py`未在原预检列表，按提交后补记登记。完整51项runtime SHA与c7b907e及未改的文件一致，原预检列表保留，没有将补记冒充提交前检查；配置/10直接输入/effective solver/git/RNG核验匹配。最终状态后才关闭作业额度，仅改execution_approved与budget_consumed，原批准由c7b907e保留，未用两步不能复用。实际关闭CLI退出1、不创输出或改原产物；合成fixture的历史消耗字段先RED再修正，107项定向回归通过。

预定停止规则已触发：停止枚举solver常数，转入CC→REST状态继承、一致初值及隐态/协议假设的结构诊断。没有新数值作业额度，不切换生产solver，也不把这一次失败归因为参数错误或某个机理。

## 已完成核验与使用边界

- 先复现未注册purpose/缺输入门/缺构造分支的RED，再完成106项定向回归及两文件py_compile；用例覆盖执行门、10输入SHA及39065/39150/39153来源资格、默认options/root/IC漂移、仅单键覆盖、四步接受和原错误保留。
- 实际pp 26.4.3/0.6.0通过入口的约定读取、10输入核验及空solver构造；36项选项仅主积分系数不同，35项及root/IC/容差保持。实际未批准CLI退出1，不创建输出；旧关闭作业额度仍拒绝复用。准备证据见[核查JSON](../nominal_rpt_nonlinear_probe_readiness.json)。
- 准备核验阶段没有检查点反序列化、模型构造、积分或Slurm提交；39154是后来独立批准的真实单批执行。主生产solver仍为原Casadi路径，单批结果不解除完整RPT验收门。

本次已结束的独立作业额度使用`slurm/joule_mj1_7d_rpt_diagnostic.sbatch`，参数为当前约定和本目录；脚本固定CPUcompute/4CPU/24h/no-requeue。约定execution_approved=false且budget_consumed登记39154；CLI拒绝复用。准备报告保留批准前快照，不改写成运行证据。

## 依据与可检验问题

39149/39150从同一39065接受源在REST1报告相同IDA_CONV_FAIL时刻和步长；[39153静态检查](../nominal_rpt_equation_audit/README.md)表明保存末返回行的方程有限、局部膜电流反馈单调，没有发现已证实的参数映射缺陷。没有失败Newton试探态或内部加权范数，不能凭g_max_abs大于标量atol、代数块条件数或时间尺度分离断言根因。

只检验一个数值选择：将IDAKLU的nonlinear_convergence_coefficient从参考0.33改为预先指定的0.9，其余35项有效选项、rtol/atol、网格、11D/7D/隐藏初态、prior及原事件/物理/2e−9 mol库存门保留。0.9是探针值，不是优化值，也不是非线性收敛率R的0.9截止值。

此设置作用于整批主积分，首个CC也会受到影响；后续REST比较包含此前轨迹变化，不能解释为只在REST1改变判据。独立的初值计算系数nonlinear_convergence_coefficient_ic保持0.0033。

该字段经[官方0.6.0 wrapper](https://github.com/pybamm-team/pybammsolvers/blob/6134cd973b06498bd54d0399cb41fa84f9d493c9/src/pybammsolvers/idaklu_source/IDAKLUSolverOpenMP.inl#L159)传给IDASetNonlinConvCoef。[SUNDIALS API](https://sundials.readthedocs.io/en/v7.4.0/idas/Usage/SIM.html#c.IDASetNonlinConvCoef)及[数学说明](https://sundials.readthedocs.io/en/v7.4.0/idas/Mathematics_link.html#nonlinear-solve)区分非线性修正测试和LTE测试；增大常数放宽前者，rtol/atol与误差权重公式不变。但计算路径、步长、误差分配和实际精度可能变化，不能称为精度等价；通过也不自动确立根因或生产默认设置。API文档为7.4.0参考，精确链接原生版本/源码到二进制构建关系未据此证明。

GPT-6-Luna-Max独立只能读取审阅已完成：在相同收敛率估计和误差权重下，此改动将非线性修正阈值放宽约2.73倍；现有返回行的残差与条件数不能推导应取0.9，也没有证据支持另一个更优数值。只将它作为预先声明的单次敏感性探针，不赋予安全或最优资格。

## 并行只能读取OCP源检查的边界

Luna按[固定规格](../../../../configs/cell_specs/lg_mj1_spec.py)的Si–C/NMC811解析式，在39153保存行可见范围做解析导数及每区间200001点纯算术网格/割线交叉检查：负极sto约0.31911–0.41205，导数约−0.05027至−0.02521 V/sto；正极可见粒子状态范围约0.614885–0.614901，导数约−0.67105至−0.67098 V/sto，后者不是单独确认的表面范围。抽查未见非有限值或正斜率；不证明失败Newton态/完整轨迹，也不验收拟合系数来源或模型适用性。这项范围审阅未构造模型或调用Symbol.evaluate/solver，未改固定OCP、源码或运行输入。随后根在同版PyBaMM→CasADi标量路径完成55项算术检查：与精确二进制系数/输入的100位mpmath参照相比，最大评估差约3.12e−13 V；1e−15 sto扰动的真实函数变化量约5e−17 V，而标量双精度跳变可达2.27e−13 V。此处只构建一维符号表达式和CasADi算术函数，0 DFN/0 ODE/0代数或IC求解；实际DFN联立残差/native实现与失败Newton态仍未检查，不把函数误差直接等同atol。详见[独立表达式检查](ocp_precision_audit.json)。

## 同实函数OCP候选（方法与代码开发已批准）

用户后续批准独立表达式候选开发，不允许新增DFN数值评价、求解或训练。[候选模块](../../../../src/degradation/joule_mj1_ocp_expression.py)从原规格读取字面系数，保留原文件和默认绑定。将饱和tanh拆成有界指数余项，共同缩放在实数值及商的一二阶导中抵消；精确系数常数和可用单个binary64表示，不增加自由电压偏置。d项也采用同一恒等式，避免原tanh二阶Symbol导数在已测负尾部的cosh/sinh溢出。

[算术检查](ocp_expression_audit.json)保存pp26.4.3/CasADi3.7.2、100位精确二进制系数参照及187条分组记录，覆盖原39155实际5个sto、101点网格、55个微扰点、18个转折/相邻浮点和8个域外点（分组之间有重复）。三路径分别为Symbol求导、求导后转换、转换后CasADi原生AD。7项正式回归通过，测试禁止构造DFN/Simulation/solver；首轮RED为候选模块缺失，开发中暴露的API、原d项二阶尾部、常量折叠及转折舍入问题均在检查中登记。

| CasADi值误差（V） | 原表达式 max abs | 候选 max abs | 改善点数 |
| --- | ---: | ---: | ---: |
| 5个实际保存sto | 2.6881e−13 | 1.0628e−14 | 5/5 |
| [0,1]的101点网格 | 7.0908e−13 | 6.4047e−13 | 86/101 |
| 55个保存sto及微扰 | 3.5198e−13 | 1.2399e−14 | 55/55 |

转折邻点仍有约8.08e−9的二阶导舍入差异：PyBaMM把乘法括号展开为仿射表达式，微小参数舍入被陡峭三阶导放大。测试使用显式采样算术误差余量，不将其称作严格全域界或DFN门。±最大有限浮点余项的输出/AD有限，但可先形成−inf中间值；原OCP正指数/多项式的表示范围也不改变。网格并非逐点改善，不能外推未知Newton试探域、实际DFN联立方程、原生权重、根因或完整RPT通过；不与atol比较，不替换默认模型。

## 已确认不变的比较与范围（历史约定）

后续只能读取结构诊断的当前入口与独立作业额度门见[DFN表达式比较索引](dfn_expression_audit/README.md)；其准备证据独立登记，不重开本探针作业额度。

本次已消耗的独立作业额度仅从39065 batch0接受态调用batch1一次、最多四步，0整场RPT/0M；不从39150失败末行续接，不重跑旧baseline，不补抽/重试或训练。39149/39150作为已有参照，分别报告CC事件、REST/脉冲/Rest2完成、物理/库存门、原始异常、成本及来源差异。失败不替补，单批接受仍不允许继续下一M。

本次CPUcompute/4CPU/24h、no-requeue作业额度现已关闭，原上限96分配核小时，不复用任何余额。成功要求四步全部完成并通过原事件/物理/库存门，之后仍须确认生产solver与完整协议验收；失败停止枚举solver常数，转入CC→REST过渡、一致初值及隐态/协议假设的结构诊断。单批成功不代表7D识别完成。保留原raw/检查点/日志；未来运行输出另有独立来源清单并拒绝覆盖。
