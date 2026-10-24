# 等价OCP候选的单批RPT积分探针

## 状态与范围

experimental：入口准备完成，241项相关检查通过，本次独立候选积分由420bf3a执行，Slurm39265已FAILED/1:0，预算关闭。39264只提供静态资格证据，其预算已关闭；积分初态来自39065经SHA绑定的已接受batch0检查点，不使用39262失败返回点续算。

复用现有单批诊断CLI和Slurm，只推进RPT100 batch1一次、最多四个原步骤。候选参数副本的常量OCP用原式保持参考坐标，状态相关OCP用已审查的稳定表达式。保持原IDAKLU36默认选项、容差/网格、11D/7D/隐态、prior及事件/局部状态/2e−9 mol库存门；默认生产solver不变。

本次执行范围包含原求解流程的一致初值计算与积分，不能登记为零IC求解。首次失败停止，不修状态/时间、不调参/补抽/重试或训练，不重跑baseline。单批成功也保持full_rpt_protocol_complete=false、next_m_cycle=null，0整场RPT/0M。

## 入口与准备证据

- [独立合同](../../../../../../../configs/joule_mj1_7d_rpt_ocp_probe.json)：只读继承关闭的39262合同和39264静态资格；39265已失败，execution_approved=false、budget_consumed已登记，禁止复用；原范围CPUcompute/4CPU/24h/no-requeue。
- [现有CLI](../../../../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)：无新增脚本，保留`--output-dir`和覆盖保护；本目录为本次建议输出位置。
- [准备核验](../rpt_probe_readiness.json)：17项解析后输入绑定和实际空IDAKLU的36项选项一致，rtol=1e−7/atol=1e−12/calc_ic=true；真实未批准入口拒绝且不创建输出，无DFN构建或求解。

新分支的mock回归覆盖参数副本、39065 batch0来源、只调用候选batch1和无M放行。241项诊断/历史静态联合检查通过；初次联合检查发现mock包导入污染，已只修复fixture隔离，生产表达式未改。关闭历史合同的测试核验保留输入及拒绝门，当前运行时源码核验由新合同承担，未修改历史合同或其SHA。

## 保留与维护

本次独立授权只覆盖该候选单批，不扩展到整场RPT/M或其他作业。输出拒绝覆盖，保存唯一summary、manifest、接受/失败记录及必要状态/轨迹；不复制静态审计或历史原生全数组。时间只写元数据，历史预算和产物保持不变。

## 39265结果与关闭

[终态审计](terminal_audit.json)、[原始summary](summary.json)、[运行manifest](source_manifest.json)、[有界失败返回行](idaklu_failure_context.json)和[提交记录](../rpt_probe_submission.json)为唯一证据。CPUcompute/c4/4CPU运行12秒，FAILED/1:0，Requeue/Restarts为0；48分配CPU秒，实际CPU与峰值RSS不可得。

一次候选batch1实际尝试两步：首CC到命名电压事件，REST1以`IDA_ERR_FAIL`（flag −3）失败；脉冲和REST2未尝试。原一致初值计算包含在流程内，其完成次数未单独测量。无接受状态、无baseline重跑/整场RPT/M/重试或训练，未用预算关闭。

原生返回272个时间样点，最后t=2944.7361607201483 s，保存y/yp各185个有限值；状态元数据与39262一致。39262的末返回点为3140.658969463359 s、flag −4，因此这不是同点对照；更快失败不能作为精度或物理改善证据。原始失败traceback完整保留在summary，未修改状态或时间，也未评价新返回点M/F。

17项输入及52项实际运行源码与文件/420bf3a Git blob均核验；52项包含实际导入的静态helper，不混称提交前50项。关闭门先RED失败1项，关闭后138项诊断回归通过，真实CLI拒绝重复执行且不创建输出；241项为运行前相关检查，未重复运行未改动的静态检查。

当前候选没有打通REST1，不切换默认OCP或生产solver。下一步需定位原生误差检验量；末返回y/yp不代表被拒绝的试探步。原始小报告纳入Git；轨迹、执行claim和Slurm日志本机保留，不复制历史全数组。临时验证输出已清理，无删除源数据或历史证据。

## 后续方法审查

[只读源码与运行版本核查](native_error_test_observability.json)确认bundled core的`SUNDIALSGetVersion`返回7.3.0；v0.6.0 tag的SUNDIALS子模块也声明7.3.0，但实际wheel的源码/patch/build flags关系未证明。所用实现为IDAS。7.3.0官方API要求`IDAGetEstLocalErrors`仅在非负求解返回后有效，因此不能把−3之后的getter成功当作拒绝试探步误差证据。

拟议观测位置为主状态误差测试失败之后、状态恢复之前；同一次记录ee/ewt/ck、实际mask及时间/步长/阶数，按solve调用绑定终态；另辨别quadrature/sensitivity分支。原生方法开发待用户确认，未编译、修改安装环境或执行新求解。版本/API及源码引用均在审查文件中，原39265产物保持不变。
