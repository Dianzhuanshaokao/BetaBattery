# 39310：C-only NLS联合诊断最终状态

**FAILED/1:0，c10/4CPU，647秒；本次作业额度已关闭。** SUN归档/两patch/配置/IDAS target及静态导出/加载核验成功；仅新IDAS发布，旧C++及14个私有依赖实际复用。RPT100 batch1在REST1（第2/4步）失败，0整场RPT/0M，无重试。

| 证据 | 入口 |
| --- | --- |
| 唯一最终状态、计数与完整异常链 | [terminal_audit.json](terminal_audit.json) |
| 构建来源、ABI/import资格 | [build_manifest.json](build_manifest.json) |
| 原始子进程返回码 | [rpt_capture.json](rpt_capture.json) |
| 唯一同call原生缓冲记录 | [capture/idas_nonlinear_failure.json](capture/idas_nonlinear_failure.json) |
| RPT来源及实际加载/线程环境 | [capture/source_manifest.json](capture/source_manifest.json) |
| 已保存缓冲区的比较与变量名 | [buffer_comparison.json](buffer_comparison.json) |
| raw902源码语义与判别边界 | [return_code_source_audit.json](return_code_source_audit.json) |

原生/外层flag均−4；raw nflag=902是SUN_NLS_CONV_RECVR，最终不是直接的线性setup/solve +2/+3，但此前内部线性重试未排除。记录call3021837、tn=3140.658969463359、h=2.704933757746389e−70、cj=3.69694820487267e69、order1，cj×h=1；predictor y/yp/correction各185且均finite。现有记录不能区分rate cutoff与maxiter。

数据只是solver缓冲区，不自动作为失败Newton态、精确失败状态或物理通过。绝对raw correction最大的分量为总正/负极界面电流密度变量；该顺序不是加权误差、物理贡献或因果排名。predictor_y与末返回y相同，predictor_yp最大差1.85e−13；末返回上下文与39303逐字节相同，Git复用[39303上下文](../39303/idaklu_failure_context.json)避免重复数组，39310原件仍留本机。

完整源码/build/新库/summary/上下文/轨迹/stdout/stderr（约116M）全部保留本机；Git只选必要小报告和NLS记录，不发布重复summary/raw log数组，无删除。旧39302/39303保持。下一代码完善只在同一已批准点读取既有公开current-iteration getter，计数达到40仍有来源歧义；新编译/积分必须另获作业额度，禁止复用本次未用步骤或允许继续后续M。
