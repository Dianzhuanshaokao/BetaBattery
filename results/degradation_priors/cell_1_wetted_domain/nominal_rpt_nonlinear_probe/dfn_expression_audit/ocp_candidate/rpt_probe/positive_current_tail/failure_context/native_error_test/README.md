# 固定batch11私有原生误差检验观察

本阶段复用已构建的39302私有C++扩展和39359 IDAS观察库，从39394接受batch10独立诊断batch11四步。它在被拒绝主状态误差测试、恢复状态之前读取有界误差/权重/系数/mask及时间/步长/阶数，并绑定同一native终态调用；不新增C/C++补丁或编译。

权威子块为`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_native_error_test`，source仅薄引用已关闭public39400来源块。入口复用`--rpt-tail-native-error-test`，执行门默认false，代码阶段未导入私有模块、构造DFN或求解。未来执行须独立预算，先一次隔离exec/模块与加载库映射门，再执行原IC/四步；原安装环境保留。

该GNU9/MKL及12个导出局部化构件与publicwheel不声明二进制或数值等价；不保证39400原失败必现，不把私有采集的局部误差贡献当物理根因。无snapshot、unsupported或native/outer flag/call身份不符时明确拒绝采集资格，不补造数据。任何接受/失败都不放行完整尾段/M或切换生产solver。

固定1批/4步、0整段RPT/M/训练/新编译，失败停止、无调参/重试/旧预算复用。原模型/正极候选/V_Li账/原式OCP/36选项/容差/网格/prior/隐态/门保持。原生状态/数组/日志本机保留，只选择小报告入Git；输出按新Slurm job ID隔离。公版基线见[39400报告](../39400/README.md)，既有构件见[39359报告](../../../native_build/39359/README.md)，准备事实见[统一记录](../../../native_error_test_readiness.json)。

接线7fcd017已交付，最终204项CLI/误差reader/文档检查及c10纯文件/JSON/环境预检通过；当前未导入private模块、未运行DFN，执行门保持false。运行时映射只会验证明确的private/CPP子集，不将文件哈希预检冒充全部动态依赖加载证明。

39408独立私有诊断已结束并关闭预算：实际加载门通过，REST2外层−3/nativelast0；源代码确认CPP无时间前进保护。EE/EWT属于同调用的局部非终态拒绝，不能称native致命拒绝。见[39408结果](39408/README.md)。所有新运行继续需要独立授权。
