# cell 1 可达域与干燥固相库存组件

本目录核对固定MJ1几何下的可达电化学面积、颗粒/副反应固相锂及液相Li状态映射。来源是已完成RPT100 DFN候选的保存状态和接受的RPT100 Li/EC账，当前仅验证第一个域缩小边界；将该边界的液量比例解释为可达面积比例是显式迁移假设。固定局部固相状态，颗粒、SEI、镀锂/死锂退出可达域的量转入锚点后的干燥增量池；电解液按总量守恒作统一浓度倍率映射，保留空间形状。

initial_inventory_audit.json由模型离散化后的初态表达式直接计算，未执行ODE或代数一致性求解，不是前向循环结果或7D后验。此前绝对干燥库存仍未知，零仅表示本增量池的记录起点。小型检查与本索引保留；后续真实DFN、孔体积/外部储液交接及完整RPT仍待验证。

12项组件检查通过。RPT100首边界面积比例`1→0.9993969301313719`时，颗粒进入干燥增量池约`9.2180e−5 mol`；平面/裂纹SEI、镀锂与死锂独立分账。液相Li在映射前后约`0.004994568 mol`，总边界余额`−6.6787e−17 mol`。这些是候选模型的计算量，不能作为实测LLI/LAM或误差精度。入口为[`joule_mj1_wetted_domain.py`](../../../src/degradation/joule_mj1_wetted_domain.py)，组件检查为[`test_joule_mj1_wetted_domain.py`](../../../tests/test_joule_mj1_wetted_domain.py)。

可达面积比例是库存账决定的边界状态，不新增SBI识别维度；原7D prior未改变。首边界映射的18个非电解液初态数组、172个标量逐元素不变，源状态数组亦未改写。

## 循环集成与定义回归

[两圈集成38697](coupled_cycles/README.md)实际完成M101六事件及局部状态检查，但因副反应损失面积定义不一致而拒绝边界、未执行M102。新模型已在构建副反应聚合量前统一SEI/镀锂mol与Ah输出的可达面积；47项相关组件检查通过。原失败保留，[38698独立回归](loss_output_regression/README.md)已完成两圈各6/6事件、局部状态/侧账/全锂池逐批门与检查点重载；累计Li残差约+3.30e−9 mol。完整干涸模型等价、RPT电阻和7D posterior仍未验收。

## 名义RPT独立验证

[保存状态方程检查](nominal_rpt_equation_audit/README.md)已交付事后评价入口，重建原四步模型并核对原生185维坐标后才评价RHS/g/变量/代数Jacobian块，0积分/0IC求解/0RPT/0M；39153已COMPLETED/0、8秒，真实185坐标匹配，RHS/g及18变量有限，本次运行额度已用完；结果只描述末返回行，尚未确定故障根因。[方程源码检查](nominal_rpt_idaklu_failure_context/equation_source_audit.json)列出待区分路径，没有已证实的映射缺陷或根因。

[IDAKLU失败状态观察](nominal_rpt_idaklu_failure_context/README.md)补充39149失败后未保留REST1原生状态的诊断缺口；复用单批入口，仅在原SolverError后读取有界摘要，保持原算法/物理值/接受检查。39150已FAILED/1:0、6:10并用完运行额度，真实原生flag−4与末返回185维状态已捕获；坐标解码保留别名/空间/失败时刻资格，根因与物理接受未确定。

[IDAKLU单批对照](nominal_rpt_solver_comparison/README.md)的方法/代码已交付，[准备核验](nominal_rpt_solver_comparison_readiness.json)验证9项输入SHA、实际pp空构造的36项默认options及未批准早拒；354项相关回归通过。39149已FAILED/1:0、6:14，REST1出现IDA_CONV_FAIL，运行额度已用完；只有首个CC事件完成，无接受态/脉冲R/完整RPT。新的运行额度与39065/39146/39147的用完运行额度独立。

[RPT100尾段→M101](nominal_rpt_pilot/README.md)记录独立39065最终状态FAILED/1、73:06：0.1C batch0两步及库存检查接受，0.5C batch1跨segment时间顺序异常、活动步骤未核实，M0，运行额度已用完。该新协议使用Fresh电压代理、保留SOC响应，不能重标历史单mode技术链；后续诊断须独立运行额度，完整RPT、后续区间、跨作业完整RPT重启和7D posterior仍未验收。

[单批诊断39146](nominal_rpt_diagnostic/README.md)已失败并用完运行额度：REST1捕获重复的模型时间边界，无接受态/脉冲R/后验。下一[异常调用上下文规则](nominal_rpt_failure_context/README.md)只补原ValueError时的窗口/拼接两侧观察，复用现入口、最多1批4步、0整场RPT/0M；[准备核验](nominal_rpt_failure_context_readiness.json)通过不代表数值通过；39147已由用户批准停止并核实CANCELLED，运行额度已用完，原summary为取消前快照；IDAKLU方法/代码开发已获批准，新求解未获批准。
