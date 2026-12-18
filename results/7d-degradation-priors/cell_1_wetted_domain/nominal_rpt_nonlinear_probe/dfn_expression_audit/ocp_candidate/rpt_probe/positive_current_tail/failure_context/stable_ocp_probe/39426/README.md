# 39426：稳定OCP组合仍在REST2失败（作业额度已关闭）

执行提交`3d5db50`，CPUcompute/c10/4CPU，FAILED/1:0，6秒、24分配CPU秒；requeue/restarts均0，实际CPU与RSS不可得。独立单批作业额度已关闭，未用额度不复用。

从39394接受batch10重做batch11一次：充电、REST1、2C/10s脉冲三个命名事件完成，REST2以`IDA_ERR_FAIL`停止，0接受态/整段RPT/M/训练。仅状态相关负极OCP用既有同实函数stable表达式，常量用原式；180模型、金属体积账与public IDAKLU全部36选项/容差/误差控制/时钟/网格/prior/隐态/物理门保持，未启私有后端或新编译。

[保存行检查](returned_row_audit.json)只能读取JSON/NPZ做算术：y/yp各180有限；最后返回t=2024.755643631568 s，距REST2开始约9.432267 s，原39400为约914.486449 s。两次停止的返回时间不同，不能据此对比同点状态或宣称精度变化；常数等价改写未使当前批次完成。末8返回时间最小间隔为1 ULP。记录的−3是public C++ Solution.flag，独立native IDASolve返回未知，不把39408私有CPP停止分支直接套用到本次。

[summary](summary.json)保留完整原traceback/四步结果，[source manifest](source_manifest.json)绑定本次批准配置、11份源码、原接受态和solver。状态返回样点不是失败Newton态或精确失败时刻，未评价新DFN方程；不证明OCP物理根因。217项关闭回归/文档检查通过；真实关闭CLI拒绝且不创建输出。SciPy插值和PyBaMM弃用warning保留在原stderr。

保留该目录的summary/manifest/context/执行声明/紧凑检查及README；NPZ约20KB与原Slurm日志本机保留，不纳入Git。没有新接受pkl，无临时状态待清理。源39394/39400/39408工件不改写。成功资格未允许继续，生产solver保持。

[负极膜耦合源码检查](negative_current_source_audit.json)绑定13份安装/项目源：负极g包含主反应、SEI、析锂和裂纹SEI，主反应及析锂反馈膜压降；与正极零SEI/零副反应条件不同，不能直接令负极jtot=main。此次未找到源码可证明的冗余变量或重复计量，未构造/评价模型。只能读取核查确认LTE拒绝点有NLS收敛的corrected trial y/yp；既有NLS writer会漏native0场景。下一提案只开发C私有有界记录与读取器，保持C++/公共ABI和数值控制；方法开发尚待批准，编译/实际DFN/积分与后续静态方程评价均另批。
