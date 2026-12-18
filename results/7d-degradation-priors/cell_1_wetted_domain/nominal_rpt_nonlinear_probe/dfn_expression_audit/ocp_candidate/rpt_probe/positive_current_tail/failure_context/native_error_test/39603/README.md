# 39603：完整坐标匹配后被别名检查误拒绝（运行额度已用完）

执行提交`7a56d1e`；CPUcompute/c10/4CPU，FAILED/1:0，9秒、36分配CPU秒，requeue/restarts=0；实际CPU/RSS不可得。首次异常即停、未重跑，本次本次运行额度已用完。

[summary](summary.json)记录一次四步静态模型重建，180/152/28分区与完整y_slices逐项比较已通过；随后在额外覆盖检查中以`discretised y_slices ranges overlap or leave a state uncovered`失败。整体metadata门未完成，方程行映射/18变量/g/Jac尚未执行，selected_step_evaluations=0；0积分/IC/代数求解/IDASolve/私有激活/pickle/训练。

[别名证据](metadata_alias_audit.json)交叉核验保存metadata与PyBaMM26.4.3源：24个名称覆盖180个状态，无缺口、无重名；电解液拼接变量及子变量合法共享119–132与167–180区间。检查器把变量标签别名误当成多状态，这是本次检查器软件错误，不是RPT物理根因。修正仅允许与捕获完全一致的别名，保留所有名称/范围/scale/reference精确比较、无缺口与原状态顺序，不删别名、不改数值或模型。

原[来源manifest](source_manifest.json)的`scope.selected_step_evaluations=1`是批准上限，summary的0是实际未完成点评价，不能把上限当实际结果。原文件未改写；新代码会显式分开scope_limits与actual_budget_counters。没有g/闭合/Jac数值或物理通过结论。修正后代码/合成metadata检查不等于实际重建重跑，新增数值须新的独立运行额度，旧额度不复用。

本目录只保留README、原summary/manifest、别名证据和最终状态报告；日志为空亦本机保留。39486 trial/raw数据、39394状态与所有源/工具缓存未动。
