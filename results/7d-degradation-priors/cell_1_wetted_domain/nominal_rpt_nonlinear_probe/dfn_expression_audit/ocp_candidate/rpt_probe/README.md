# 等价OCP候选的单批RPT积分探针

## 正极辅助电流静态检查 39390

作业 39390 的独立静态检查已在 c10 上 `FAILED/1:0` 并关闭作业额度（5 秒、4 CPU、20 分配 CPU 秒）。基线和候选各进入一次四步重建，每次观察到 3 个离散步骤；异常发生在正极输出读取阶段，检查器直接评价未处理的 PyBaMM `FunctionParameter`。异常前的元数据、分区、行序、依赖和 RHS/g 检查已进入读取流程，但没有发布比较结果。详细证据见 [39390 最终状态](positive_current_audit/39390/terminal_audit.json)、[summary](positive_current_audit/39390/summary.json) 和 [统一提交记录](native_error_test_submission.json)。任何读取器修正后的实际重跑都需要新的独立作业额度。

## 状态与范围

experimental：入口准备完成，241项相关检查通过，本次独立候选积分由420bf3a执行，Slurm39265已FAILED/1:0，作业额度已关闭。39264只提供静态资格证据，其作业额度已关闭；积分初态来自39065经SHA绑定的已接受batch0检查点，不使用39262失败返回点续算。

复用现有单批诊断CLI和Slurm，只推进RPT100 batch1一次、最多四个原步骤。候选参数副本的常量OCP用原式保持参考坐标，状态相关OCP用已审查的稳定表达式。保持原IDAKLU36默认选项、容差/网格、11D/7D/隐态、prior及事件/局部状态/2e−9 mol库存门；默认生产solver不变。

本次执行范围包含原求解流程的一致初值计算与积分，不能登记为零IC求解。首次失败停止，不修状态/时间、不调参/补抽/重试或训练，不重跑baseline。单批成功也保持full_rpt_protocol_complete=false、next_m_cycle=null，0整场RPT/0M。

## 入口与准备证据

- [独立约定](../../../../../../../configs/joule_mj1_7d_rpt_ocp_probe.json)：只能读取继承关闭的39262约定和39264静态资格；39265已失败，execution_approved=false、budget_consumed已登记，禁止复用；原范围CPUcompute/4CPU/24h/no-requeue。
- [现有CLI](../../../../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)：无新增脚本，保留`--output-dir`和覆盖保护；本目录为本次建议输出位置。
- [准备核验](../rpt_probe_readiness.json)：17项解析后输入绑定和实际空IDAKLU的36项选项一致，rtol=1e−7/atol=1e−12/calc_ic=true；真实未批准入口拒绝且不创建输出，无DFN构建或求解。

新分支的mock回归覆盖参数副本、39065 batch0来源、只调用候选batch1和不允许继续 M。241项诊断/历史静态联合检查通过；初次联合检查发现mock包导入污染，已只修复fixture隔离，生产表达式未改。关闭历史约定的测试核验保留输入及拒绝门，当前运行时源码核验由新约定承担，未修改历史约定或其SHA。

## 保留与维护

本次单独批准只覆盖该候选单批，不扩展到整场RPT/M或其他作业。输出拒绝覆盖，保存唯一summary、manifest、接受/失败记录及必要状态/轨迹；不复制静态检查或历史原生全数组。时间只写元数据，历史作业额度和产物保持不变。

## 39265结果与关闭

[最终状态检查](terminal_audit.json)、[原始summary](summary.json)、[运行manifest](source_manifest.json)、[有界失败返回行](idaklu_failure_context.json)和[提交记录](../rpt_probe_submission.json)为唯一证据。CPUcompute/c4/4CPU运行12秒，FAILED/1:0，Requeue/Restarts为0；48分配CPU秒，实际CPU与峰值RSS不可得。

一次候选batch1实际尝试两步：首CC到命名电压事件，REST1以`IDA_ERR_FAIL`（C++ Solution.flag −3）失败；脉冲和REST2未尝试。原一致初值计算包含在流程内，其完成次数未单独测量。无接受状态、无baseline重跑/整场RPT/M/重试或训练，未用作业额度已关闭。

原生返回272个时间样点，最后t=2944.7361607201483 s，保存y/yp各185个有限值；状态元数据与39262一致。39262的末返回点为3140.658969463359 s、flag −4，因此这不是同点对照；更快失败不能作为精度或物理改善证据。原始失败traceback完整保留在summary，未修改状态或时间，也未评价新返回点M/F。

17项输入及52项实际运行源码与文件/420bf3a Git blob均核验；52项包含实际导入的静态helper，不混称提交前50项。关闭门先RED失败1项，关闭后138项诊断回归通过，真实CLI拒绝重复执行且不创建输出；241项为运行前相关检查，未重复运行未改动的静态检查。

当前候选没有打通REST1，不切换默认OCP或生产solver。下一步需定位原生误差检验量；末返回y/yp不代表被拒绝的试探步。原始小报告纳入Git；轨迹、执行claim和Slurm日志本机保留，不复制历史全数组。临时验证输出已清理，无删除源数据或历史证据。

## 后续方法审查

[只能读取源码与运行版本核查](native_error_test_observability.json)确认bundled core的`SUNDIALSGetVersion`返回7.3.0；v0.6.0 tag的SUNDIALS子模块也声明7.3.0，但实际wheel的源码/patch/build flags关系未证明。所用实现为IDAS。7.3.0官方API要求`IDAGetEstLocalErrors`仅在非负求解返回后有效，因此不能把−3之后的getter成功当作拒绝试探步误差证据。

参考0.6.0的无进展保护也可把成功的IDASolve返回改写为外层−3；39265没有单独记录原生IDASolve flag，不能确定该−3的产生层。旧wheel与参考source的构建关系仍未证明。[最终状态检查](terminal_audit.json)已更正此解释，原始summary/manifest/数组未改。

拟议观测位置为主状态误差测试失败之后、状态恢复之前；同一次记录ee/ewt/ck、实际mask及时间/步长/阶数，按solve调用绑定最终状态；另辨别quadrature/sensitivity分支。原生方法/补丁/接口代码开发已于2026-10-25获用户批准，39276和39283构建均已失败并关闭作业额度，新求解仍未获批准；39283仅编译安装SuiteSparse依赖，未修改原安装环境或执行新求解。版本/API及源码引用均在审查文件中，原39265产物保持不变。

## 原生观测器开发交付（2026-10-25）

**当前状态：39310联合诊断已在c10失败结束，作业额度已关闭。** IDAS构建/导出/加载成功，REST1仍失败；捕获唯一同call raw902/terminal−4及3×185有限缓冲区，902为可恢复非线性收敛返回，当前不能区分rate或迭代上限。下一次编译/积分未获批准。

方法、补丁与接口代码开发已获批准；39276作业额度保持关闭；39283执行至SUNDIALS配置失败，DFN/积分/IC求解/训练仍未获批准。该交付用于区分原生误差检验与外层无进展保护，没有解除REST1阻塞。

- [固定构建约定](../../../../../../../configs/joule_mj1_7d_native_error_test.json)：build_approved=false，39302及全部历史作业额度已关闭。与39265候选积分不同，只负责隔离构建，不消费39065状态或任何历史求解作业额度。
- [双库补丁](../../../../../../../src/degradation/joule_mj1_idas_error_test.patch)与[源SHA清单](../../../../../../../src/degradation/joule_mj1_idas_error_test_sources.sha256)：锁定pybammsolvers0.6.0及其SUNDIALS7.3.0；主状态拒绝后、恢复前复制≤512项ee/ewt/id及ck、时间/步长/阶数/调用ID，保留最后拒绝。默认关闭，quadrature/全部sensitivity配置标unsupported。
- [Python读取器](../../../../../../../src/degradation/joule_mj1_idas_error_test.py)：映射已有状态切片，按实际mask及完整N重算WRMS贡献；记录native/outer两层flag和原生norm差值。未捕获向量时仍保留调用/flag，排名不是根因或物理通过。
- [薄构建CLI](../../../../../../../scripts/joule_mj1_native_error_test_build.py)与[Slurm](../../../../../../../slurm/joule_mj1_native_error_test_build.sbatch)：CPUcompute/4CPU/4h/no-requeue拟议上限（16分配核小时，实际成本未知）。批准门在输入/输出/子进程前；固定commit归档后按SuiteSparse→IDAS→扩展直接CMake，每阶段一次，失败即停、不重试，不运行上游无界installer/setup.py，不安装进pp。
- [准备证据](native_error_test_readiness.json)：225项相关检查通过，其中构建子进程全mock；最新patch的干净应用、实际应用/反向检查及diff检查通过，10个源blob与patch SHA匹配。实际共享缓存的三commit、CMake/pybind SHA、GNU9/9.3.0/CasADi版本元数据核验；真实未批准CLI拒绝且不创建输出。没有原生采集验证。

构建工具缓存为`scratch/native_error_test_tools/`（约830 MiB），包含PyPI SHA核验的CMake3.27.9/pybind11 3.0.1及三个固定Git源，作为可重建输入保留，不作仿真运行依赖。39283的源码、构建树及私有prefix保留在`native_build/`；后续获批作业写入`native_build/<SlurmJobID>/`独立子目录，拒绝覆盖，不复用旧构建树。独立构建使用MKL LP64顺序库，与旧wheel的OpenBLAS依赖不同；不声称二进制或数值等价，后续DFN验证仍需独立作业额度。

原生路径的首步C++异常若发生于Solution构造之前，不会提供该属性；保持原异常，不假造快照。已检查所有权并移除本轮三个临时apply检查仓及两个中间diff，正式patch/SHA与共享源缓存保留，可由固定commit和patch重建；39265原始summary/manifest/context/轨迹与日志未改。

## 39276预检失败与修正

[唯一最终状态检查](native_error_test_build_audit.json)和[执行提交记录](native_error_test_submission.json)绑定cc499db的约定/源码SHA。作业CPUcompute/c4/4CPU，FAILED/2:0、1秒；原始stderr为`C/C++ compilers, patch, and ldd must be available`。退出发生于输出创建前，0源导出/配置/编译/导入/DFN/IDASolve/IC/训练；4分配CPU秒，实际CPU与RSS不可得，作业额度已关闭、未用额度不复用。

通过 SSH 仅读取实机核对发现c4缺少系统patch、make及Ninja，但GNU9编译器、Git、ldd、binutils和MKL LP64库存在。修正仅改变构建工程：使用已有Git对SHA绑定补丁在显式私有源码目录应用；三阶段CMake明确使用固定Ninja及`--parallel 4`，不依赖系统make。Ninja PyPI包1.11.1.1的wheel/二进制SHA已确认不变，未安装进pp。

修正后的5项定向mock检查、真实小文件Git apply及c4实际工具SHA/版本预检通过，真实关闭CLI拒绝且不创建输出；复用未改动组件的220项历史检查，不冒称本轮重跑全部225项。当时尚未配置/编译或采集原生快照，39276未创建native_build目录；正式最终状态/提交小报告、代码/工具缓存保留，无新临时构建残留。用户已独立批准39283构建；后续任何新增求解仍须独立作业额度，不将本次工程修正当作REST1修复或完整RPT通过。

## 39283构建失败与LAPACK探测修正

[最终状态检查](native_build/terminal_audit.json)绑定00cc5ac的约定/源码SHA及完整失败日志。CPUcompute/c4/4CPU，FAILED/2:0，17分17秒，Requeue/Restarts=0；4148分配CPU秒（约1.152核小时），实际CPU和RSS不可得。三份源码导出、一次patch应用完成；SuiteSparse配置/105项编译/安装各一次成功，SUNDIALS配置一次失败，后续编译/扩展/导入均为0；0DFN/IDASolve/IC/训练，作业额度已关闭且未用额度不复用。

日志显示KLU工作检查和MKL BLAS检测成功，致命错误为`Could NOT find LAPACK (missing: LAPACK_LIBRARIES)`。已核对SUNDIALS7.3.0与CMake3.27.9源码和实际cache：SUNDIALS预设`LAPACK_WORKS=OFF`，CMake的隐式MKL探测使用同名结果变量并因此跳过；随后独立`mkl_lapack`文件搜索失败。不能据此认定MKL缺少LAPACK。

修正只向SUNDIALS传入`LAPACK_mkl_lapack_LIBRARY:FILEPATH`，指向SHA已确认不变的GNU LP64 MKL接口库，保留原BLAS后端及真实`cheev`和SUNDIALS链接检查，不设置`LAPACK_WORKS=TRUE`。库中符号存在、5项定向mock回归和语法检查通过；此修正在独立39289中通过真实LAPACK链接检查，三阶段编译完成；导入检查失败，作业额度已关闭，不复用39276/39283作业额度。

[构建目录](native_build/README.md)保留39283约379MiB源码/构建树/私有库及日志，不删除或复用。后续Slurm入口第二参数为输出根目录，自动写入作业号子目录；历史作业不重提；新独立作业只按本次批准范围执行。

## 39289三阶段构建完成、导入检查失败

[唯一最终状态检查](native_build/39289/terminal_audit.json)和[构建目录](native_build/39289/README.md)绑定9617f7a执行SHA。CPUcompute/c4/4CPU，FAILED/2:0，19分25秒；4660分配CPU秒（约1.294核小时），实际CPU/RSS不可得，Requeue/Restarts=0。SuiteSparse配置/105项编译/安装、SUNDIALS配置/97项编译/安装和扩展配置/11项编译均完成；SUNDIALS真实LAPACK检查成功。

唯一导入/版本/属性检查返回非零，检查日志为0字节，原入口未保存子进程returncode；Slurm父进程exit2不能替代该未知值。现有证据不足以确定失败机制，不将编译通过当成扩展可用。按私有prefix/CasADi/MKL路径做的事后只能读取ldd未显示缺失库，但不证明原导入成功。无build_manifest，0DFN/IDASolve/IC/训练，首次失败作业额度已关闭，未重提/重跑导入。

工程修正仅在同一检查日志与异常中保留原始returncode；空输出/负returncode的mock先RED后GREEN，6项定向回归及语法检查通过，不把测试的−11写成39289事实。原始日志、已链接扩展、源码/构建树/私有库全部保留，原pp与39283不变；后续执行需独立批准。

## 39295独立导入诊断（作业额度已关闭）

用户于2026-10-25批准的单次导入诊断已由39295执行并失败关闭；同一构建约定的`import_diagnostic.approved=false`及`budget_consumed`控制拒绝重复执行，原`build_approved=false`保持。固定源最终状态检查和28个扩展/包入口/私有库文件SHA，不复制或重编译。

同一CLI使用`--import-diagnostic`，只启动一次带faulthandler和进度标记的导入/版本/属性检查；先保存解释器、模块环境、依赖解析路径与SHA，再保存原始退出码。加载来源必须为指定39289扩展，源目录禁止写入pycache，诊断输出在新的作业号目录。

Slurm提交使用同一入口的第三参数`import_diagnostic`，同时显式`--time=01:00:00 --job-name=mj1_native_import`；CPUcompute/4CPU/no-requeue，0配置/编译/安装/DFN/IDASolve/IC/训练。首次失败即停，不重试；导入成功只证明指定包加载与属性存在，不能证明原生观测、完整RPT或物理验收。39295已最终状态关闭，不复用余量，不重复导入。

[39295最终状态检查](native_build/39295/terminal_audit.json)、[原始诊断报告](native_build/39295/import_diagnostic.json)、[faulthandler日志](native_build/39295/import.log)和[依赖日志](native_build/39295/ldd.log)为本次唯一证据。CPUcompute/c4/4CPU，2秒，8分配CPU秒；实际CPU/RSS不可得，Requeue/Restarts=0。一次依赖检查和一次导入，0配置/编译/安装/DFN/IDASolve/IC/训练。

27个依赖均可解析；导入只输出before_import即SIGSEGV（−11），未到达版本/实际加载路径/属性断言。Python栈停在私有包`__init__.py:7`的exec_module，不能定位具体C++帧。只能读取源码、实际编译ABI定义和模块初始化检查未发现静态可证缺陷，不据此改模型或重编译。后续需要native backtrace；c4无系统GDB/模块，隔离GDB8.2与本机RPM非基础依赖/Guile数据缓存已准备，c4版本和显式数据路径启动核验通过；尚未验证ptrace或采集native栈。GDB工具环境须与39295被调试进程环境隔离，新增inferior/导入需独立批准。39289/39295原始产物和原pp保持不变。

工具准备只复制现有系统RPM文件，没有编译/安装系统或更换pp。已删除本轮生成的23个工具Python缓存文件，保留原RPM文件和全部运行证据；源码可重建这些临时缓存。工具缓存SHA与核验范围见[准备证据](native_error_test_readiness.json)。

## 39299单次原生回溯尝试（作业额度已关闭）

用户已批准同一约定`native_backtrace`子块的一次CPUcompute/4CPU/1h/no-requeue运行：一个GDB自有inferior、同一SHA扩展导入一次，首次SIGSEGV停止后采集每线程至多32帧和共享库映射，不continue/attach/重试。复用39295固定报告和原目标库环境，GDB私有库/Guile数据只给工具进程；0配置/编译/安装/DFN/IDASolve/IC/训练。旧build/import作业额度仍关闭。

同一CLI的`--native-backtrace`分支已由39299执行，失败于inferior启动前；新执行须独立批准，当前native_backtrace.approved=false。工具启动核验不证明ptrace或C++栈采集可用。诊断采栈成功也不是扩展导入、完整RPT或物理验收通过。

[39299最终状态检查](native_build/39299/terminal_audit.json)、[原始报告](native_build/39299/native_backtrace.json)、[GDB日志](native_build/39299/native_backtrace.log)和[命令文件](native_build/39299/commands.gdb)绑定836f60d。c4/4CPU运行5秒，FAILED/2:0，20分配CPU秒，实际CPU/RSS不可得。28来源文件、27节点依赖和GDB工具SHA检查完成；GDB8.2在run处理多行-c参数时报空白参数错误，0inferior/import/stack/DFN/IC/训练，作业额度已关闭。

修正只将同一39295检查代码UTF8 bytes原样写入新输出的`import_check.py`，原Python和flags改为执行该无空白路径；报告分开记录原-c命令、实际命令及代码SHA。调用方式改变会使main的argv[0]/__file__和traceback文件名不同，该检查代码不使用这些值；cwd与库环境不变，不启shell。21项mock回归、py_compile及diff检查通过，没有重跑GDB或inferior，不据此前命令语义静态审阅声称真实argv兼容。下一门为修正后的新独立回溯作业额度。

## 修正后独立回溯批准

用户已批准一次新的c4/4CPU/1h/no-requeue回溯，约定native_backtrace.approved=true；39299及旧作业额度保持关闭。只将同一代码字节改以运行目录脚本传递，仍单inferior/导入、首次SIGSEGV停后≤32帧/线程和库映射、不continue/attach/重试，0编译/DFN/IC/训练。该批准已由39301执行，采栈完成且作业额度已关闭；扩展导入失败，原生IDAS误差向量尚未采集。

## 39301原生栈与链接可见性候选

[最终状态检查](native_build/39301/terminal_audit.json)、[原始回溯](native_build/39301/native_backtrace.log)及[静态链接检查](native_build/39301/native_linkage_audit.json)为本次唯一证据。c4/4CPU，7秒、28分配CPU秒，诊断COMPLETED/0:0、Requeue/Restarts=0；实际CPU/RSS不可得。单inferior/导入在before_import后SIGSEGV，GDB取得每线程32帧、实际库映射后quit，没有continue/重试/DFN/IC/训练，作业额度已关闭。脚本882字节与原-c内容逐字节一致。

正确扩展ELF帧地址为0x67cfb/0x5e8d1/0x60d38（PT_LOAD load bias0x146e73924000）；#4对应pybind的replace_newlines_and_squash中substr调用。libstdc++返回点0xeb239之前经PLT0xb6750/GOT0x1edb68查找GLIBCXX_3.4.14的_S_construct符号；新扩展同名项为零值WEAK ABS，原wheel没有该导出。没有读取GOT值或动态绑定决定，所以这是具体可检验风险，不是已确认因果或泛化ABI结论。

实际inferior映射pp的libstdc++.so.6.0.34/libgcc_s，旧独立ldd解析系统6.0.28，二者不可混同。下一候选拟用匿名GNU ld脚本仅局部化已登记12个零weakABS名字，其余导出策略/GNU9/MKL/源码/补丁保持；复用既有三阶段隔离构建入口各执行一次，包含新编译/LTO代码生成，最后一次strip/候选导入及绑定日志，0DFN/IC/训练。此处为39301提出时的历史判断；候选已获独立批准并由39302执行，结果见下节。原.so和pp保留，不宣称数值等价或默认生产可用。

## 39302：12符号局部化候选通过构建与导入

用户已批准同一约定的symbol_localization策略和一次新独立构建：c4/4CPU/4h/no-requeue，三阶段各导出/配置/构建一次，包含新编译及LTO代码生成、原POST_BUILD strip一次；静态验收后候选导入/版本/属性一次，并保留loader绑定日志。源码/patch/GNU9/MKL不变，仅在模块链接时局部化检查的12个名字。原.so、pp及旧作业额度保留。

原39301链接检查保持方法批准前历史快照。39302以9c04f63执行，CPUcompute/c4/4CPU、COMPLETED/0:0，22分钟、5280分配CPU秒（1.467核小时），Requeue/Restarts=0；实际CPU/RSS不可得。三源各导出一次，三阶段各配置/编译一次（105/97/11项），SuiteSparse与SUNDIALS各安装一次，模块POST_BUILD strip一次，真实LAPACK检查通过。

[唯一最终状态检查](native_build/39302/terminal_audit.json)、[构建manifest](native_build/39302/build_manifest.json)、[静态导出报告](native_build/39302/export_audit.json)与[导入报告](native_build/39302/import_check.json)保存源/工具/产物SHA；12个登记名字不再公开，公开零WEAK ABS为0，33个非目标公开定义的名字/类型/绑定/可见性集合一致，PyInit保留。唯一候选导入返回0，到达after_property并通过0.6.0版本与私有路径断言。

[loader摘录](native_build/39302/loader_binding_excerpt.log)保存完整约14MB日志的行号：故障相关_S_construct@GLIBCXX_3.4.14由pp libstdc++绑定到自身。这支持旧导入故障的符号抢占解释，但旧39289进程的GOT值未观测；本次仍不能归因REST1。候选.so SHA为`13b41e18c8b45b79e48ab67cf791a3392d69cc39f780b28d1baa7e63116d4e93`。

28项定向mock、实际reference负例与五项执行Git blob SHA匹配通过；关闭后真实CLI在源/输出访问前拒绝。源码/构建/私有库与完整loader日志保留本机，仅选小型报告/摘录入Git；原39289和pp保持。build_approved=false且budget_consumed登记，0baseline重跑/DFN/IDASolve/IC/训练，不复用作业额度、不允许继续生产solver或后续DFN。

## 39303：原生误差单批采集已失败关闭

沿用同一原生观测约定的`rpt_capture`独立作业额度块，引用关闭39262的输入约定及SHA，不重置旧批准/作业额度。现有RPT诊断CLI的显式`--native-error-test`模式使用39302私有扩展与库；在一次exec前配置环境，重启后核验实际加载文件、SHA、版本和属性，再走原batch1四步路径及既有失败摘要器。该模式保留原式OCP、默认36项（主积分系数0.33）、容差/网格、39065接受态及物理门；新后端含GNU9/MKL与导出局部化，不宣称旧wheel等价。

方法与接口开发在既有批准范围内；用户已批准本子块的单次执行并指定c10，现已`execution_approved=false`且登记`budget_consumed`；39303已失败关闭，不允许其他DFN/训练。计划范围为同一RPT100 batch0接受态后的batch1一次、最多4步，0整场RPT/0M，首次失败停止；实际原生返回与最后一次同call误差拒绝记录分开解释，不把历史拒绝当终止根因或物理接受。

入口145项CLI回归通过（41项定向＋其余104项，各运行一次），AST/Slurm语法及diff检查通过；c4标准库预检核对8项显式绑定、3个私有包/扩展文件、26项构建依赖及继承13项输入SHA，未导入PyBaMM/候选、未反序列化或求解。登录节点缺少c4系统libgcc路径，不放宽实际门；最初直接导入CLI的预检在“无间接PyBaMM导入”断言失败，后改为独立标准库核验。真实未批准CLI返回1且不创建输出、不exec/求解；39302实际导入证据沿用，不重复导入。详情见[同一准备证据](native_error_test_readiness.json)。

已批准的独立范围：CPUcompute/c10/4CPU/24h/no-requeue（最多96分配核小时），39065同一batch0接受态后的batch1一次至多4步，0整场RPT/0M；包括本批原有一致初值和积分，仅原SolverError后由既有reader读取同call快照，0额外求解/旧wheel对照/编译/训练。首次失败停止，不修状态/时间、不调参/重试或复用旧作业额度。本次已提交入口如下：

```bash
sbatch --job-name=mj1_native_capture --nodelist=c10 \
  slurm/joule_mj1_7d_rpt_diagnostic.sbatch \
  configs/joule_mj1_7d_native_error_test.json \
  results/7d-degradation-priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build \
  native_error_test
```

输出为上述既有native_build下的新Slurm作业号目录，默认两参数Slurm调用的输出语义保持。实际环境由一次exec在启动前设置，随后实际加载路径/版本/属性核验；原生库来源与旧wheel数值等价性单独标记。读取不到快照时保留不可用原因，不伪造误差或将外层−3等同于原生error-test失败。

39303提交前按用户指定c10独立预检：25项依赖与39302构建SHA一致，系统libstdc++文件由c4的6.0.28路径变为c10的6.0.25；保存两者来源/SHA，不改39302历史报告。共享pp6.0.34 SHA另绑，求解前须在进程映射中确认该库。c10实际输入helper/13继承输入及写探针通过；节点差异新增2项RED后实现、9项原生定向＋1项节点门通过，其他138项旧CLI证据沿用。没有重编译或预先激活候选。

本次执行代码/批准提交`4f4695e`，39303初次scontrol/sacct确认RUNNING、c10/4CPU、Requeue/Restarts=0。输出native_build/39303，日志slurm_logs/mj1_native_capture-39303.out/.err；这里只登记启动资格，该初始快照已由最终状态取代，见下述最终状态检查。

39303最终FAILED/1:0、371秒，1484分配CPU秒，实际CPU/RSS不可得；1批/2步、0整场RPT/M、0接受批次、无重试，作业额度已关闭。[最终状态检查](native_build/39303/terminal_audit.json)与[结果入口](native_build/39303/README.md)记录完整异常链/原始文件SHA/资格；Git选择上下文和来源等必要小报告，summary重复向量及轨迹/原始日志留本机。

原生−4与外层一致，no_main_state_reject限定这次IDASolve调用，没有ee/ewt等LTE拒绝向量，不能据此排序贡献或称误差检验通过。末返回t、y/yp各185项及模型metadata与39262一致，[返回行比较](native_build/39303/returned_row_comparison.json)只作描述。固定源码显示IDANls先于error test，原始corrector返回可被汇总为−4；[源检查](native_build/39303/convergence_source_audit.json)给出新增观察点，该NLS方案已另获代码开发批准，当前交付和未批准执行门见下节。关闭后10项原生回归及真实CLI拒绝通过，不重复未变138项证据或新增求解。

39303源检查当时提出的下一方法（现已获代码开发批准）：只在隔离IDAS的C代码中，于IDANls非零返回后/Restore前有界保存raw nflag、call身份、tn/h/order/cj及predictor y/yp和correction（每向量≤512），仅terminal同call convergence failure输出一份结构化记录。缓冲区不自动称为失败Newton态。保留现有C++扩展和公开ABI，优先复用已确认不变SuiteSparse/扩展，后续只对IDAS做独立构建；readelf确认扩展按SONAME引用IDAS且未写死39302前缀，实际替换加载与新数值运行仍须另行验收。当前仅提出方法/代码开发，0新编译/DFN/IDASolve/IC/训练批准。

## C-only NLS观察代码及39310独立联合运行

用户已批准方法/补丁/读取及入口开发，同一约定新增`nonlinear_diagnostic`独立未批准执行块；39303的`rpt_capture`作业额度保持关闭，规范化SHA仅作父输入绑定。批准前的[39303源检查](native_build/39303/convergence_source_audit.json)保持历史原文，当前批准状态以本节和约定为准；用户已另批准39310的独立联合执行。

- [C-only补丁](../../../../../../../src/degradation/joule_mj1_idas_nonlinear_diagnostic.patch)：只改叠加LTE后的idas.c，在IDANls后/Restore前复制raw nflag、call、tn/h/order/cj及3个≤512缓冲区；仅同call最终状态负flag输出一行，retry不输出。公开头、IDAMem布局及原C++扩展保持。
- [纯Python读取器](../../../../../../../src/degradation/joule_mj1_idas_nonlinear_diagnostic.py)：64KiB行上界，call/native flag/model state_count精确匹配唯一记录；不符/缺失/重复/超限/非有限null计数明确标识，保留负零，不计算残差或重建Newton态。
- [原构建CLI](../../../../../../../scripts/joule_mj1_native_error_test_build.py)的`--nonlinear-diagnostic`模式：显式`--sundials-root`，固定SUN归档/两patch/单次configure/单次IDAS target（含必需依赖），只发布新IDAS；复用原Cpp/SuiteSparse/其他私有库。公共导出与marker检查及一次真实加载核验通过后，才调用同一作业的单批RPT入口。
- [原RPT CLI](../../../../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)的`--native-nls-diagnostic`模式：绑定同job构建manifest、新IDAS SHA和实际映射，保持原式OCP/默认36项/0.33/容差/网格/状态/prior/物理门；只在原SolverError上下文中取得身份后解析build-owned stderr，不增加求解或残差评价。后续M/full RPT仍禁止。

[唯一准备记录](native_error_test_readiness.json)登记33项reader/patch检查、195项两CLI检查；收尾后11项build模式与8项RPT模式重验通过。6文件AST/Slurm语法通过，真实补丁链在临时副本应用后C SHA与约定一致；无实际编译或native wire输出验证。

应用后C文件权威SHA为`4f06dae44736e3fd78d3eecfa696ad503b33f95ad380bdf2a1b82a38e38e57f6`，以约定`patched_sundials_c_sha256`为准。补丁文件SHA与C文件SHA是不同对象，均由准备记录登记。

c10实际只能读取输入helper、GNU9/MKL/CMake/Ninja/ELF工具及13继承输入/14复用私有库检查通过；旧39303日志回放返回missing，未补造NLS数据。登录节点readelf不同而c10与旧pin一致，保留目标门。发现并修正Git子目录apply返回0但未修改源码的问题，临时源副本已清理；旧39302/39303原件未改。

已批准的39310联合执行：c10/CPUcompute/4CPU/24h/no-requeue，最多96分配核小时；仅1次SUN导出、两patch各1次、configure/IDAS target各1次（含必需依赖），0Cpp/SuiteSparse构建或全局安装；静态门及一次import资格通过后，仅同一39065接受态后batch1一次至多4步，0整场RPT/0M/训练。首个失败停止，不重试或补抽，不复用历史作业额度；build/import与RPT实际调用资格分开登记，不因日志缺失而覆盖原SolverError。39310已最终状态关闭（execution_approved=false），其执行时命令如下：

```bash
sbatch --job-name=mj1_native_nls --nodelist=c10 --time=24:00:00 \
  slurm/joule_mj1_native_error_test_build.sbatch \
  configs/joule_mj1_7d_native_error_test.json \
  results/7d-degradation-priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build \
  nonlinear_diagnostic
```

39310提交代码/批准由`c3d3d08`保存；提交前c10正式门与只能读取工具/13输入/14私有库、显式源码仓库和写探针通过，未在预检编译或求解。执行八项文件SHA均匹配Git blob，单次提交已核实RUNNING/c10/4CPU、24h、Requeue/Restarts=0。后续以新作业目录各阶段报告及最终状态为准，现阶段不宣称编译/ABI/加载或REST1通过；执行约定在作业结束前保持不变。

## 39310：构建与观察通过，REST1仍失败

[唯一运行索引](native_build/39310/README.md)与[最终状态](native_build/39310/terminal_audit.json)登记FAILED/1:0、647秒、2588分配CPU秒，实际CPU/RSS不可得；1次SUN导出、两patch各1、配置/IDAS target各1（含必需C依赖），静态导出与一次加载核验通过。原Cpp/14私有库实际复用；RPT1批/2步、0整场RPT/M/接受批次/重试，c10单次作业额度已关闭。

新[同call记录](native_build/39310/capture/idas_nonlinear_failure.json)为native/outer−4、raw902、call3021837，tn/h/cj/order及3×185缓冲区全部有限；这完成了C-only observer的实际采集验证，不解除REST1。[源码语义](native_build/39310/return_code_source_audit.json)确认902有rate cutoff与maxiter两条来源；不能排除此前内部线性重试，不称为失败Newton态。保存上下文与39303逐字节相同，只在Git引用既有上下文；完整116M现场留本机，无删除。

沿用已批准的同一点观察，代码正补充现有公开SUNNonlinSolGetCurIter的只能读取计数及getter返回码，作为可选metadata，保留旧39310日志兼容性。它不改变算法/容差/状态/ABI或新增求解；小于配置上限时可进一步限定来源，达到40边界仍可能两者。39310原源码/新库/日志保持，任何新编译或积分仍需新作业额度。

## 同观察点的迭代计数完善（历史准备；39352已执行关闭）

`41cd725`在既有post-IDANls/pre-Restore点读取公开的SUNNonlinSolGetCurIter；只增加`nls_current_iteration`/`nls_iteration_getter_flag`两项可选metadata。getter非零时计数null，旧39310记录明确not_recorded，默认模型/算法/容差/状态/ABI和三缓冲上界保持。不添加新观测点或求解；原39310 source/库/log不改，完整旧执行约定归档在同一配置的previous_nonlinear_diagnostics，当时nonlinear_diagnostic是独立未批准提案。

43项reader/静态wire检查与8项交接检查通过；新patch实际应用临时副本并匹配C SHA `602a57804861d9bc46fe43f2d5bb71f7c27012d3f15f06651a96dcbf0698740f`，副本清理。c10只能读取输入/14库SHA与真实39310日志兼容回放通过，无新编译/候选导入/求解。详情见[统一准备记录](native_error_test_readiness.json)。配置的maxiter为40；C源码在CTest后递增curiter，故小于40可缩小来源，40边界仍不能区分callback与上限，不能预称已定位根因。

新提案保持c10/4CPU/24h/no-requeue、单次源/两patch/配置/IDAS目标（含必要依赖）及加载门后的一次batch1≤4步；0Cpp/SuiteSparse重建、0整场RPT/M/训练，首败停，不复用39310作业额度。该提案随后获单独批准并执行39352，现已关闭；见下节。

## 39352：迭代计数采集完成，REST1仍失败

[最终状态与保留范围](native_build/39352/README.md)、[最终状态检查](native_build/39352/terminal_audit.json)登记c10/4CPU、FAILED/1:0、659秒；静态ABI/一次加载门通过，batch1第2步REST1失败，0整场RPT/M/重试。832fbce保留执行批准字节，当前作业额度已关闭。

新增同call计数为2/getter返回0，raw902/native−4；原有三组185维缓冲及返回上下文与39310/39303完全相同，仅记录迭代metadata。[比较](native_build/39352/buffer_comparison.json)不包含新模型求值或求解。[固定源码检查](native_build/39352/iteration_source_audit.json)将最终902定位到CTest收敛率拒绝，排除40次上限；这些缓冲区不代表失败Newton态、物理通过或完整RPT完成。

## CTest收敛率拒绝观测（39359已FAILED关闭）

39352之后用户已批准该分支的只能读取观察方法/代码开发；旧39352源码检查中的“未批准”保留为当时快照。仍使用同一约定、补丁和CLI，不新增近似运行规则。原判据`rate > RATEMAX`保持，只复制m、当前/首轮norm、rate、threshold、tol及delta/ewt各≤512。delta是末次Newton增量，区别于既有累积correction；tol只作上下文，未把旧ida_ss当本轮判据。

补丁仅涉及三份私有IDAS文件。IDAMem尾部增加非拥有指针，原公开头和C++保持；调用前绑定、返回立即清空，首轮重置旧观测，仅raw902且回调/外层迭代相符时随同call最终状态输出。读取器兼容缺省/显式null记录，非有限值保持null+计数，不重建失败Newton态或允许继续物理门。

197项CLI回归、56项读取/既有wire检查、6项patch检查通过；Git真实语法/check/apply及三源SHA核验、c10只能读取输入和旧39310/39352日志回放通过。Git验收发现并修复尾hunk计数错误，临时副本已清理。64KiB行上限容纳五组512项的最坏有限数字布局（64914 bytes）；没有执行C编译或实际DFN/IDASolve/IC/训练。完整准备证据见[统一记录](native_error_test_readiness.json)。

独立39359在c622ec4批准下执行并FAILED关闭（0a2952c），当前execution_approved=false。39352关闭约定仍归档于previous_nonlinear_diagnostics，旧库/源码/日志不改。静态/加载及同call rate观测完成，REST1仍失败；不切换生产solver或允许继续下一M。

## 39359：直接确认rate拒绝，正极jtot主导本次范数

[运行报告](native_build/39359/README.md)与[最终状态](native_build/39359/terminal_audit.json)登记FAILED/1:0、787秒、3148分配CPU秒；实际CPU/RSS未知。唯一batch1两步尝试、0整场RPT/M/重试，作业额度已关闭。原生current norm0.0610423、initial0.0357851、rate1.7058015>0.9；保存delta/ewt复算完全一致。[加权检查](native_build/39359/weighted_correction_audit.json)将99.8871%的平方范数定位到正极jtot，其中index159约94.7156%；这是数值收敛贡献，不是物理根因证明。下一步仅只能读取追溯正极电流代数表达式及权重，不恢复作业额度或枚举solver常数。

[正极辅助电流源码检查](native_build/39359/positive_current_source_audit.json)给出局部显式消元候选：仅在正极无SEI/析锂且a_p非零等条件成立时，以jtot_p=j_main,p替代正极辅助状态，保留负极distributed film；公开选项不能分极切换。这是方法批准前的源码快照；随后方法/组件开发已获批准，39390实际静态检查在输出读取处失败，未发布状态映射或数值比较结果，不继续枚举solver常数。

## 正极辅助电流局部消元候选（4df95bf组件交付，实际模型未验收）

用户已批准方法/组件开发；39359源码检查中的“未批准”是批准前的历史快照。同一约定的`positive_current_candidate`登记本阶段，当前actual_model_audit_approved/execution_approved均false；实际静态检查39390已执行并失败关闭，修正后重建/评价待新独立作业额度，旧数值作业额度均关闭。

[唯一组件](../../../../../../../src/degradation/joule_mj1_positive_current.py)提供正极局部options工厂、未built模型的显式正极替换、按metadata投影的三个接口。正极BV/OCP/j0沿用原实现，只将本地零膜项和辅助状态显式化；负极对象及global options保持。两个旧jtot状态输出名作为表达式别名保留，既有由施加电流/平均面积定义的total-average输出保持原式。

21项[组件检查](../../../../../../../tests/test_joule_mj1_positive_current.py)与Python语法检查通过；DFN构造在测试中直接拦截。合成185→180仅移除指定5维辅助量，其他变量宽度/scale/reference及源索引一一对应；别名即使当前值均零也必须源索引一致。此处不含真实检查点或实际DFN构造/参数处理/离散化/求值/积分/IC/原生编译/训练。实际依赖关闭、DAE等价和接受态交接尚未验证；全模型维数和WRMS变化目前是预期值。准备证据见[统一记录](native_error_test_readiness.json)。

## 正极候选的实际模型静态检查入口（39390已失败关闭）

复用现有failure-equations库、CLI和Slurm；显式`--positive-current-audit`，同一约定positive_current_candidate.actual_model_audit登记新范围。wetted builder/forward仅在显式True时替换正极，默认False保留原调用。入口先核验独立批准/作业额度，再验证版本、6输入/6源码及50份历史运行源（5个明确漂移），最后检查计算节点；未批准时拒绝，不构造模型或写科学输出。

拟在CPUcompute/c10/4CPU/1h下将原四步实验和候选各重建一次，静态比较39359同一返回行。重建包含现有参数键检查、基座及wetted工厂、参数处理/离散化；源码调用链预计每例4次DFN factory构造，未实测。运行报告将记录实际unique-step模型数。检查185→180、剩余StateVector依赖、RHS与保留g行，以及jtot别名/total-average/正比表面积；不改返回行，不将其续接，不引入差值验收容差。单点比较不等于全域证明。

180项相关检查、Python/Slurm语法和c10真实只能读取预检通过（DFN构造被拦截，尝试数0）；原生编译/实际DFN构造/评价/积分/IC/训练均为0。上述为执行前准备记录；随后39390已执行并失败关闭，结果见下方索引，新实际执行须独立批准。源码/输入指纹和验证见[统一准备记录](native_error_test_readiness.json)。

## 39390输出读取修正（准备快照；随后39391完成）

检查器改为调用`get_processed_variable_or_event`，由PyBaMM处理惰性输出；不改模型、状态、solver或物理门。新增惰性输出回归先复现异常，修正后181项相关检查和3项文档布局检查通过；未批准CLI真实拒绝，c10仅读取核验6输入/50历史源且DFN构造尝试0。旧39390约定保留已消耗状态及原执行SHA，修正源码指纹与同范围新作业额度提案登记于[统一准备证据](native_error_test_readiness.json)。没有再次实际重建/评价或求解。

## 39391：正极消元实际模型同点检查完成

[39391报告](positive_current_audit/39391/README.md)登记c10/4CPU、COMPLETED/0:0、3秒，作业额度已关闭。原式/候选各重建一次四步实验；185→180只删除正极5个jtot辅助状态，152维RHS和28维保留g、登记正极输出逐元素相同。0积分/代数或IC求解/RPT/M/原生编译/训练。该返回点静态证据不证明全域等价、接受态交接或REST1修复；后续积分须新单独批准。

下一步方法提案：复用单批CLI，从SHA绑定的39065接受batch0只推进正极候选batch1（最多4步），使用原安装版IDAKLU/36默认选项，原物理接受门保持。状态由既有`set_initial_conditions_from`按变量身份/名称导入，不截断原向量或使用失败行；185→180会改变WRMS维数。用户已批准本提案方法/接线开发；新的实际积分/IC须入口就绪后另批，不自动切换生产solver。

## 正极候选单批入口（8a7927d就绪，尚未数值执行）

[阶段索引](positive_current_probe/README.md)与同一约定`positive_current_candidate.rpt_probe`提供独立默认关闭入口，薄继承39262的原式IDAKLU约定，从39065接受batch0只进候选batch1≤4步。新mode绑定39391及5项当前入口源SHA；成功也保持整场RPT未完成、下一M为空。

165项诊断、26项组件、3项文档检查和语法检查通过，另在c10仅读取核验13继承输入/4新输入/5源码、实际空solver36选项与原容差；0DFN构造/评价、0检查点反序列化/积分/IC/编译/训练。真实未批准CLI拒绝、写探针已删除。旧OCP测试明确保留当前源码漂移拒绝，仅其历史成功夹具使用固定SHA。详细准备证据见[统一记录](native_error_test_readiness.json)。下一步实际单批积分与IC作业额度仍须独立批准，未提交新作业。

## 39392：REST1及四步完成，体积边界拒绝

[39392结果](positive_current_probe/39392/README.md)登记c10/4CPU、FAILED/1:0、5秒，独立作业额度已关闭。候选四步均到达命名终止，随后固体位移与孔隙变化残差−8.31084e−10 m³超出原1e−11门，0接受续接态/整场RPT/M/重试。锂账残差小，不覆盖体积拒绝。

[保存标量与源码检查](positive_current_probe/39392/boundary_volume_audit.json)定位到DFN含镀锂/死锂孔隙体积而bridge该项置0的迁移定义差异异。登记V_Li乘净plated+dead增量约8.31089e−10 m³，计入后的纯算术余量5.14e−15 m³；未改模型、旧判定或恢复状态。该金属固体体积计量现已获开发批准并交付，尚无新的数值作业额度。

## 金属锂固体体积计量（ffdc6a5交付，未新求解）

bridge/boundary要求显式模型V_Li；forward与旧transport调用者均传入已注册参数，净plated+dead体积一次计入，EC规则/原守恒门不变。核心测试先18项RED后62项GREEN，另195项诊断/组件/文档检查通过；入口显式登记forward的ledger-only源变化，39391两份模型工厂源保持。

[保存标量回放](positive_current_probe/metal_volume_replay.json)重现旧规则拒绝，新规则在原1e−11 m³门下通过，余量5.14e−15 m³且EC消费完全相同。原39392工件/拒绝未改，没有生成原生续接态。c10只能读取17输入/7源码/36选项和真实未批准CLI拒绝通过，0新DFN/积分/IC。新的候选重验须独立作业额度，见[准备记录](native_error_test_readiness.json)。

## 39393：金属体积重验单批接受

[39393结果](positive_current_probe/39393/README.md)登记c10/4CPU、COMPLETED/0:0、5秒；四步/物理状态/外部账/边界/全锂门均接受，独立作业额度已关闭。体积残差5.14e−15 m³，全锂2.78e−17 mol；保存8.89MB原生state（本机），只能读取loader确认180×1有限、152微分/28代数且无正极辅助jtot。20条曲线与39392逐元素相同。169项关闭回归/文档检查、真实CLI拒绝与工件SHA核验通过；SciPy warning保留，实际CPU/RSS未知。

下一方法选择：现有完整RPT执行器可从已登记参数锚点执行20批/74步条件尾段；39393以后剩余18批/68步，但部分续跑需要新前缀校验与汇总，且前两批混用Casadi/base与IDAKLU/candidate来源。建议复用完整循环，以统一候选/IDAKLU/新账执行74步（比续跑多6步），0M；统一74步方法/代码开发已批准并交付，新数值作业额度另批。不能把该74步条件尾段写成已模拟完整144步来源协议。

## 统一74步条件尾段入口（a4c70bf就绪，未求解）

[阶段索引](positive_current_tail/README.md)复用现有完整RPT循环，从同一参数锚点执行20批/74步，各被积分批次统一正极候选/原安装IDAKLU/金属体积账，0M；39393只作资格证据，不读取其原生态或拼接旧前缀。

23库+29CLI+3文档检查通过，先RED后GREEN；全段缺批/缺事件拒绝完成、旧模式兼容，源manifest保留全部物理依赖与solver来源。c10只能读取9输入/9源码/36选项及20/74计划、真实未批准CLI拒绝通过，0新DFN/原生态读取/积分/IC。当前rpt_tail.execution_approved=false；原prior/隐态/OCP/门保持，前缀未模拟且非144步来源重放，独立数值作业额度未批准。详见[统一准备记录](native_error_test_readiness.json)。

## 39394：统一尾段batch11失败，作业额度已关闭

[39394结果](positive_current_tail/39394/README.md)登记c10/4CPU、FAILED/1:0、38秒：11批/42步接受，batch11名义SOC65%前三步完成，最后REST2 IDA_ERR_FAIL；0整段完成/M/重试。最后接受batch10的180维检查点经loader仅读取核验，210条已接受曲线均有限。原始1.07MB summary、11份原生态及NPZ/日志本机保留；Git只选14KB紧凑检查、manifest/最终状态/读取核验。现有日志没有原生y/yp返回上下文，不能确定物理根因。下一步复用既有512项有界y/yp读取到固定batch11，数值须新独立作业额度。

## 固定batch11返回态观察（7e5dca9就绪，执行未批）

[阶段入口](positive_current_tail/failure_context/README.md)复用已有IDAKLU有界y/yp方法，从39394接受batch10单独执行batch11四步，保持candidate/原式OCP/原36选项与金属体积账/门；不是从失败REST2内部态续算。174项诊断+3项文档检查通过（新mode先8项RED后GREEN），c10只能读取6新工件/1观察recipe/8代码/13历史solver输入及空solver36选项通过，0新DFN/原生态读取/积分/IC。

新子块`rpt_failure_context.execution_approved=false`，0整段RPT/M，独立作业额度未批准；源39394的作业额度保持关闭。历史39065只为旧solver证据hash，不作为实际checkpoint；manifest独立登记目标39394。详情见[统一准备记录](native_error_test_readiness.json)。

## 39400：固定batch11再现REST2失败并捕获返回y/yp

[39400报告](positive_current_tail/failure_context/39400/README.md)登记c10/4CPU、FAILED/1:0、5秒，作业额度已关闭。前三步数组与39394逐元素相同，REST2仍IDA_ERR_FAIL；同点返回y/yp各180全finite，t_last2929.80983 s。末8返回采样最小1ULP，未读取内部h；−3为public C++ Solution.flag，非独立确认的nativeIDASolve身份。177项关闭回归/文档及真实CLI拒绝通过，0接受态/整段RPT/M。

[返回行检查](positive_current_tail/failure_context/39400/returned_row_audit.json)只能读取保存值/数值metadata，不计算DFN方程、加权误差或物理通过。现存39302CPP+39359IDAS观察器可在被拒绝主误差测试/Restore前记录ee/ewt/id/ck/time/h/order及call身份；c10所需文件与已登记CPP覆盖路径已只能读取核SHA，尚未导入。复用代码准备将明确私有GNU9/MKL和publicwheel非二进制/数值等价，不预称公版失败必现或根因；新实际运行仍须独立作业额度。

## 固定batch11既有原生误差观察接线（7fcd017就绪，未执行）

[阶段入口](positive_current_tail/failure_context/native_error_test/README.md)将已构建39302CPP/39359IDAS绑定到同一39394接受batch10→11来源，独立`rpt_native_error_test`门关闭；同原模型/36选项/OCP/体积账/守恒门，不编译、不安装、不切生产。私有GNU9/MKL不声明public39400数值等价或失败必现。

先RED后GREEN，最终204项CLI/原生误差reader/文档检查、语法/Slurm和c10文件/JSON/环境预检通过；私有16文件+10外部依赖、既有node/pp CPP覆盖SHA匹配。旧build节点sysstd路径缺失由已登记node/pp覆盖规则处理；实际当前private加载映射未验证。此阶段0privateimport/DFN/IC/积分，原生EE/EWT/h/call身份仍待新独立数值作业额度，见[统一准备记录](native_error_test_readiness.json)。

## 39408：私有C++无时间前进停止已确认，作业额度已关闭

[39408结果](positive_current_tail/failure_context/native_error_test/39408/README.md)登记c10/4CPU、FAILED/1:0、7秒；实际CPP/IDAS/private/ppCpp映射门通过，前三步完成、REST2停止，0接受态/整尾段/M。native最后flag0、outer−3；对应CPP唯一−3赋值和禁用的滑窗guard确认私有`t_prev==t_val`分支，不能把generic文字当native最终状态错误。

[局部trial](positive_current_tail/failure_context/native_error_test/39408/local_trial_audit.json)复算metric1.44079一致，negativejtot占平方weighted99.999998%、index153占99.860044%，但不是terminalerror-test失败；[源码检查](positive_current_tail/failure_context/native_error_test/39408/cpp_stop_audit.json)确认call1189关联，旧normalizer验证capturedID后省略输出，新reader只补显式元数据。raw y/yp和尾8时间与public39400相同，不声明binary/numeric全域等价或物理根因。下一步拟在当前180模型复用已有state-dependent stableOCP候选，保持原全部误差控制和时钟；新实际评价/积分仍待独立批准。
## 39426：稳定OCP组合未完成当前批次，作业额度已关闭

[39426唯一结果](positive_current_tail/failure_context/stable_ocp_probe/39426/README.md)登记执行提交3d5db50，c10/4CPU、FAILED/1:0、6秒。原public solver与全部36选项保持，前三步完成，REST2仍IDA_ERR_FAIL，0接受态/整尾段/M；该同实函数表达候选不足以打通此批次。最后返回y/yp各180有限，停止返回时间与39400不同，不能据此宣称同点状态或精度等价；public外层−3的native身份未独立观察。217项关闭回归/文档及真实关闭CLI拒绝通过，作业额度已关闭不复用。下一步只能读取核查负极膜耦合代数结构，新的科学方法/实际数值执行仍须独立确认，见[准备及关闭记录](native_error_test_readiness.json)。

## corrected-trial观察组件与C-only构建完成（采集未运行）

[同一阶段入口](positive_current_tail/failure_context/native_error_test/README.md)登记获批的C私有trial记录/读取方法，核心`0d72e9c`、C-only入口`2b80c8c`；367项相关检查、固定源apply/reverse与c10只能读取的来源/工具检查通过。捕获NLS收敛但LTE拒绝的y/yp，不当作失败Newton态。独立[39449构建](native_build/39449/README.md)已完成并关闭作业额度，静态公开导出核验通过；未导入新库、未采集trial或执行新DFN/IC/积分。下一门为固定batch11运行入口与独立作业额度，39426等历史结果保持。

## 固定batch11 corrected-trial运行入口就绪（未执行）

[同一阶段入口](positive_current_tail/failure_context/native_error_test/README.md)由`eb4b1da`增加独立关闭的采集门，385项相关检查与c10真实工件/输入预检通过。后续仅拟一次私有加载门及39394接受batch10→batch11四步，原数值/物理控制保持；0实际导入/DFN/IC/积分，新作业额度待批。39449的静态构建成功不允许运行此作业。

## 39486试探态采集完成，静态电流闭合入口准备中

[39486结果](positive_current_tail/failure_context/native_error_test/39486/README.md)已验证同调用corrected trial与私有映射；RPT批次仍失败、作业额度已关闭。当前缺口转为该trial点的负极电流闭合与局部Jac，而不是再重跑返回态或枚举solver常数；当时静态入口仅准备代码；后续方法已获确认，39603执行失败关闭，当前修复后的新作业额度待确认。

## 保存trial的负极电流闭合静态候选（初始准备快照）

[同一检查阶段](positive_current_tail/failure_context/native_error_test/README.md)的`current_closure_audit`由`b038a39/e072c70`交付，570项相关检查与c10真实23输入/22源码预检通过；只准备重建一次四步图和REST2 trial的g/分项/局部ADJac，0实际图建构或点评价。方法与4CPU/1h独立作业额度均未批准，原RPT失败/作业额度记录保持，未宣称完整闭环或根因。

## 静态39603与别名覆盖修复

[39603](positive_current_tail/failure_context/native_error_test/39603/README.md)在完整坐标比较后被检查器误拒绝，0g评价、作业额度已关闭。修正`cfcd4d0`保留全部坐标与无遗漏要求，允许与捕获一致的合法别名；197项相关检查通过，修后未实际重建/评价。方法仍有效，新的独立数值作业额度待批，原失败证据不改写，完整7D闭环未验收。

## corrected trial同点静态39626已完成

[39626](positive_current_tail/failure_context/native_error_test/39626/README.md)完成一次原四步建图、REST2保存trial的g/18项反应膜变量及5×180Jacobian，作业额度已关闭。登记分项与模型总和在本点相同，没有求解或物理接受；REST2/完整尾段仍未打通，后续方法与作业额度独立确认。

## 局部jtot分量atol入口开发就绪（数值未批准）

`50b74c8/0b29d44`复用现有forward与单批CLI，5项身份/scale映射、逐step数组及独立新门已交付；278项相关检查通过，真实未批准拒绝、8代码/6来源工件SHA及36项recipe检查完成。仅候选1e−10 A/m²，其余175项保持原1e−12；工程误差尺度、NLS/IC/LTE影响与执行边界见[同一阶段索引](positive_current_tail/failure_context/native_error_test/README.md)。本轮无新DFN/IC/积分，不称为REST2修复或完整闭环。

## 局部jtot分量容差单批39627已接受

[39627](positive_current_tail/failure_context/native_error_test/39627/README.md)在`c4089af`独立作业额度下完成固定batch11四步含REST2、四条映射与原物理/库存/体积门；作业额度已关闭，保存态往返核验通过。完整RPT尾段及下一M未允许继续，原39394仍保留原失败，未自动修改production。数值精度与SciPy插值警告边界见唯一报告。

## 统一74步分量容差入口就绪（执行未批准）

`7167e00/65577ca`扩展CV变量身份映射并接入原20批/74步循环，保留原固定batch11的180维验收及39394完整关闭快照。348项相关检查和真实计划/SHA检查通过，当前无新实际DFN或求解；CV181布局只由替身验证。方法与执行资格见[统一尾段入口](positive_current_tail/README.md)，新作业额度独立确认。

## 统一分量容差尾段39632作业额度已关闭

[39632](positive_current_tail/39632/README.md)FAILED/1:0：5批/18步接受，batch5四求解事件完成后储液池边界拒绝；首个0.1C CV实际181维与22条映射已记录。完整74步仍未通过，无M资格；原严格门/拒绝保留，后续只对保存标量定位算术实现，不复用旧作业额度。

## 统一条件尾段39640完成并关闭作业额度

[39640](positive_current_tail/39640/README.md)在`d3b8b56`独立作业额度下20批/74步全部接受，74条映射与原物理/库存/体积门通过；0.1C容量及17个0.5C R候选已输出。只获得M101技术资格，0M/训练，source_matched=false与未模拟前缀保持；不称144步实测重放或7D识别完成。完整报告含跨作业接续和R似然限制。

## 完成RPT后的M101入口开发就绪（未执行）

`c7b9a24/8799678`提供显式full-tail消费门与同一pilot的`--post-rpt-m101`，98项相关检查和真实JSON/15源SHA检查通过。仅39640聚合资格被消费，末批记录不升级，不重复remap；M101仍0实际尝试/作业额度未批，production未改。[入口、来源与限制](positive_current_tail/README.md)。

## 39681：已完成条件RPT后的M101验证

[39681](positive_current_tail/39681/README.md)在`d84294b`独立作业额度下从39640完整tail接入M101，6事件/6映射与原接受门通过；0RPT回放、0M102，作业额度已关闭。固定候选技术链与7D识别/未来RPT仍分开，原条件前缀/source_matched=false资格保留，下一首个RPT200需先完成M200。
