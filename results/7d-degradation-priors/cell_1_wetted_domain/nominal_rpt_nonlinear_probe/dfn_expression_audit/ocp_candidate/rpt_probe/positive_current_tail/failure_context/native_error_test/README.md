# 固定batch11原生误差与试探态观察

当前：39627局部jtot分量容差固定batch11四步已接受（含REST2），原物理/边界门通过，运行额度已用完；完整20批/74步尾段与下一M尚未允许。

历史39408阶段复用已构建的39302私有C++扩展和39359 IDAS观察库，从39394接受batch10独立诊断batch11四步。它在被拒绝主状态误差测试、恢复状态之前读取有界误差/权重/系数/mask及时间/步长/阶数，并绑定同一native最终状态调用；当时不新增C/C++补丁或编译。

权威子块为`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_native_error_test`，source仅薄引用已关闭public39400来源块。入口复用`--rpt-tail-native-error-test`，执行门默认false，代码阶段未导入私有模块、构造DFN或求解。未来执行须独立运行额度，先一次隔离exec/模块与加载库映射门，再执行原IC/四步；原安装环境保留。

该GNU9/MKL及12个导出局部化构件与publicwheel不声明二进制或数值等价；不保证39400原失败必现，不把私有采集的局部误差贡献当物理根因。无snapshot、unsupported或调用身份不符时明确拒绝采集资格；native与outer flag分别记录，不因flag不同就抹去同call局部拒绝，不补造数据。任何接受/失败都不允许完整尾段/M或切换生产solver。

固定1批/4步、0整段RPT/M/训练/新编译，失败停止、无调参/重试/旧的运行额度复用。原模型/正极候选/V_Li账/原式OCP/36选项/容差/网格/prior/隐态/门保持。原生状态/数组/日志本机保留，只选择小报告入Git；输出按新Slurm job ID隔离。公版基线见[39400报告](../39400/README.md)，既有构件见[39359报告](../../../native_build/39359/README.md)，准备事实见[统一记录](../../../native_error_test_readiness.json)。

接线7fcd017已交付，最终204项CLI/误差reader/文档检查及c10纯文件/JSON/环境预检通过；该接线准备时未导入private模块、未运行DFN；随后39408已执行并关闭，当前门false。运行时映射只会验证明确的private/CPP子集，不将文件哈希预检冒充全部动态依赖加载证明。

39408独立私有诊断已结束并用完运行额度：实际加载门通过，REST2外层−3/nativelast0；源代码确认CPP无时间前进保护。EE/EWT属于同调用的局部非最终状态拒绝，不能称native致命拒绝。见[39408结果](39408/README.md)。所有新运行继续需要独立批准。
## corrected trial有界观察（C-only39449完成，未运行采集）

用户批准的`positive_current_candidate.corrected_trial_observer`仅开发既有LTE拒绝点的C私有记录与读取：NLS成功后、Restore/重试前复制y/yp各≤512，按原误差快照绑定同一call/trial，EndSolve记录实际native返回（包括0）。新增`BETABATTERY_IDAS_ERROR_TRIAL_PATH`非空才捕获/覆盖单个≤131072字节文件；C++、公共header/快照结构和数值控制不变。新补丁增加私有`idas_io.c`目标，不改旧39359二进制或历史SHA。

核心交付`0d72e9c`，69项reader/原SolverError接线/补丁静态检查通过；整合后367项相关检查通过（366项整组通过，遗留3文件约束更新后1项定向通过），固定源真实apply/reverse检查通过，独立仅读取审查发现的capture opt-in缺口已补。新读取器严格配对call、native flag、维数、time/h/order/ck，拒绝旧调用和超限；native0/outer−3保留为局部恢复拒绝，不能称失败Newton态、native最终状态LTE失败或物理通过。

独立39449已完成C-only构建且运行额度已用完，525项公开导出相同；加载/实际DFN/IC/积分/训练仍为0，没有新trial数据。独立C-only编译薄入口已由`2b80c8c`交付：既有builder的`--corrected-trial-build`及Slurm的`corrected_trial_build`，仅编译IDAS shared目标并做静态导出对照，不导入或重放39065；后续实际编译及原39394接受batch10→11积分均须独立批准。来源、规则和准备范围只维护[统一记录](../../../native_error_test_readiness.json)。

C-only入口拟议运行额度为CPUcompute/c10/4CPU/4h/no-requeue（最多16分配核小时），执行门仍false。一次SUN导出、两补丁各一次、configure/IDAS目标各一次，静态导出核验后发布隔离库；0import/DFN/IC/积分/训练，不恢复历史运行额度。c10仅读取4基线源/4入口源/6工具SHA与源工件预检通过，真实关闭CLI拒绝且无输出；固定Git源commit存在。以上准备快照之后，39449实际编译已完成；运行验收仍未完成。

[39449构建结果](../../../native_build/39449/README.md)已核验库SHA、四份编译源码与525项公开导出集合；0import/IDASolve/DFN/IC/积分。下一步仅准备同一CLI的独立固定batch11 runtime 检查，实际一次隔离加载/映射和四步积分仍须新的运行额度，不能复用本次构建额度。

## 固定batch11 corrected-trial采集入口就绪（运行未批准）

`eb4b1da`在同一RPT CLI/Slurm增加`--rpt-tail-corrected-trial` / `rpt_tail_corrected_trial`。同一JSON的`corrected_trial_observer.rpt_capture`独立门false；继承已关闭39400的来源定义，从39394接受batch10只重做batch11四步。复用39302私有CPP与39449新C库，先隔离exec/import/property/实际库映射，成功后才原映射/初态检查/IC/积分；原OCP、180候选、VLi账、36选项/容差/网格/物理检查保持。

新mode强制run-owned `idas_corrected_trial.json`路径，原SolverError->_snapshot读取/配对并保留在failure context；成功不额外读取。385项相关回归、Python/Slurm语法、c10真实10源码/4构件/13历史solver输入与写探针通过，0private import/DFN/IC/积分；真实未批准CLI拒绝。实配预检发现的旧entrySHA残留已移回旧mode校验，新mode不伪造或重开旧的运行额度；独立审查补齐39400源关闭资格。

拟议新的运行额度为c10/4CPU/24h/no-requeue、最多96分配核小时，一次隔离加载门后最多1批/4步；0新编译/基线重跑/整场RPT/M/额外方程检查/训练，首次失败停止、不重试/修状态时间/调参/复用旧额度。运行未获批准，尚无新trial数据；接受也不允许完整尾段/M或production。来源与边界以[统一准备记录](../../../native_error_test_readiness.json)为准。

## 39486：trial采集资格已验证，批次仍失败且运行额度已用完

[唯一结果](39486/README.md)登记私有加载/依赖映射与call1189配对通过，180维trial的y/yp有限，前三步完成、REST2失败，没有接受态/整段RPT/M。新trial与返回行不同，不再用返回行代替它。新数值本次运行额度已用完；当时下一步静态负极电流闭合候选仅准备代码，方法/单点构建评价待独立确认；后续状态以本页39603章节为准，不追加RHS/M/F或状态扰动，不把trial当失败Newton态或续接态。

## 同点负极电流闭合静态入口（初始准备快照）

库`b038a39`与CLI/规则`e072c70`复用已有failure-equations入口，新增`--negative-current-trial-audit` / Slurm `negative_current_trial_audit`，同一权威JSON的`current_closure_audit`方法/执行均false。23输入/22源码把39486 trial、39394 batch10结束boundary和11D/7D常量绑定；不读pickle，不把record10起始handoff错用作结束边界。

570项相关组件/回归通过（568整组＋2定向复验），c10真实SHA/JSON/NPZ/NPY及boundary预检通过；只导入正常pp公共依赖，未激活隔离私有运行时，也未构建/评价实际DFN或OCP、求IC/积分。未来一次四步图仅选REST2，先严格核对180/152/28、全部state坐标与方程行映射，再评价本点Symbol/CasADi代数g、18项负极反应/膜压降变量及5×180原坐标ADJacobian。不评价RHS/完整DAEF/native加权残差，也不把缺失fingerprint的runtime M称作已匹配；没有物理接受或根因判定。

拟议独立范围为CPUcompute/c10/4CPU/1h/no-requeue（最多4分配核小时），一次现有模型重建和一个保存点，0积分/IC/代数求解/私有激活/原生调用/编译/训练/状态扰动，首次异常停止、不重试/修状态、不复用旧额度。实际方法与运行额度仍待用户确认；全部限制见[唯一准备记录](../../../native_error_test_readiness.json)。

## 39603：别名检查误拒绝，修复后未重跑

[唯一结果与证据](39603/README.md)确认一次重建后180/152/28及完整坐标比较已通过，额外覆盖检查把PyBaMM合法父/子拼接别名误当冲突，0g/分项/Jac评价。该错误属于检查器实现，不能解释RPT物理根因。本次运行额度已用完，原scope是批准上限、summary是实际计数；原文件未改。

`cfcd4d0`改为完整元数据精确匹配后的索引并集覆盖180，保留全部标签、顺序、range/scale/reference、无缺口与点/行映射门，不改变state或模型。135项CLI、59项库及3项文档检查通过；23输入/22源码纯预检与关闭CLI拒绝通过，没有修后实际重建或g评价。新manifest把scope_limits与actual_budget_counters分开。原方法仍已批准；再次实际检查需要新的c10/4CPU/1h/no-requeue独立运行额度，旧39603额度不可复用。

## 39626：同点闭合检查完成

[唯一结果](39626/README.md)保存一次四步重建/一点g与18项变量、5×180Jacobian；完整坐标/行映射通过，0积分/IC/原生调用/私有激活/RHS/M/F。分项求和与模型总和逐点一致，Symbol与CasADi的同点闭合结果已有报告；不据此断言原生误差来源、物理通过或完整RPT完成。独立运行额度已用完，新的方法/执行按根规范确认。

## 局部jtot分量容差方法（初始开发快照）

39626的本点g闭合与39486的LTE权重是不同证据，不据任一直接指定容差。仅读取评审建议下一步研究仅负极5个辅助jtot的物理单位分量atol，保持其他175个状态、rtol、方程/代数求解/物理检查；阈值及执行均未批准，不继续枚举非线性常数。该候选仅指向数值误差运行额度，不能替代电压/容量/R、命名事件、库存与电流闭合的后续验证。

PyBaMM26.4.3的IDAKLU支持数组atol，原5个jtot的scale=1/reference=0，原坐标对应A/m²；现有静态残差不能决定可接受的电流误差。全局`suppress_algebraic_error`则会排除全部28个代数状态的LTE，而非只5个；[SUNDIALS7.3.0官方接口说明](https://sundials.readthedocs.io/en/v7.3.0/idas/Usage/SIM.html)对index-1 DAE一般不建议该选项。本次未改变任何solver设置或增加求解，该方法开发现已按根AGENTS §7确认，具体容差与新执行仍须另批。

安装版26.4.3会在首次set_up前读取model.atol/self.atol，支持ndarray，未发现按变量名接口或自动scale换算；故本次开发复用现有数组路径并核验jtot身份/坐标。保留0.6.0源码Options.cpp→IDAKLUSolverOpenMP.inl亦确认全局选项转交IDASetSuppressAlg，但不据此宣称wheel二进制等价。源码登记见[准备记录](../../../native_error_test_readiness.json)的next_method_readonly_review；方法开发已批准，无阈值/执行批准。


唯一待确认候选为`1e-10 A/m²`（原`1e-12`），仅5项，其余175项、rtol和36选项保持。工程尺度提案将现有2e−9 mol库存检查的20%作为一电子等效量级参考：固定几何及prior负极eps_s上限得到全负极参考界面面积1.88632 m²，本批48 h CC上限＋1800/10/1200 s共175810 s；按`A_interface * δj * T / F_reference`折算，候选约3.43716e−10 mol。20%分配与候选值本身均是未批准提案，不是论文给定值；atol是局部误差权重，该折算不是全局误差/库存漂移上界，主反应电流也不等于锂损失。完整计算与源SHA在同一准备记录的`negative_jtot_atol_development`。

新入口复用`joule_mj1_7d_rpt_diagnostic.py --rpt-tail-jtot-atol-probe`与同一Slurm脚本mode `rpt_tail_jtot_atol_probe`，独立子规则`positive_current_candidate.rpt_jtot_atol_probe`默认执行false；方法批准不能代替候选值/数值运行额度批准。未来范围仍限39394接受batch10至batch11四步一次，原式OCP/public solver/正极候选/V_Li账与物理检查保持；本轮0实际DFN构造/评价、IC或积分，不产生接受态或允许后续M。

分量atol进入IDAS统一误差权重，可能同时影响非线性迭代、一致初值和LTE；保留root/calc_ic等选项不代表这些路径数值相同。后续独立单批如果批准，将包含原IC及积分，并保留原事件/库存/边界接受检查；本次没有执行。

开发交付`50b74c8`（身份映射/逐step数组）和`0b29d44`（CLI/规则/Slurm）。合计278项检查通过，实际未批准CLI拒绝且未创建输出，8份当前源码和6份source工件SHA通过，登记recipe36选项保持；未构造实际solver/DFN或反序列化pickle。接受必须四步完成并匹配四条映射检查，缺失记录不保存续接态。保留两份活跃正式测试、既有入口/规则/小型索引，无新临时目录/重复raw或结果数组。

## 39627：固定batch11四步已接受

[唯一结果](39627/README.md)完成批准的一批四步、四条容差映射与原物理/边界门，原接受态已由writer往返核验；运行额度已用完。20个导出数组有限、4条时间严格递增，保留两条SciPy插值警告及未确定来源。该结果不证明精度等价或全域根因；完整尾段需要单独范围/运行额度，不能直接执行后续M。

## 统一74步尾段开发（方法已批准、执行关闭）

建议从原登记draw942/7D众数/隐态锚点重做统一20批/74步条件尾段，每批同用原式OCP/public IDAKLU/正极候选/V_Li账及5项jtot分量atol，0M；不从39627继续拼成混合标量/分量容差前缀。仍保留未模拟前缀、source_matched=false与非144步来源重放资格。

需要处理的代码差异是CV控制：安装版step.voltage→VoltageFunctionControl会加入Current variable [A]及电压代数方程，原pulse固定180=152+28映射不能直接套到所有CV步。若其余布局相同，源码预计为181=152+29，但实际候选图尚未构造核验。建议仅让显式full-tail路径按实际离散维数/变量身份与scale构造atol数组，保留其余全部条目（含CV电流变量）和原检查；旧固定batch11门保留180要求。使用现有tail规则和入口，保留39394历史快照，不复制近似JSON。

本轮仅读取源码核查，0新DFN/pickle/IC/积分；方法开发已获单独批准，后续数值运行额度仍未批准；当前开发入口见[统一尾段](../../README.md)，来源SHA与边界见准备记录next_full_tail_scope_review。
