# 正极辅助电流候选单批验证

本目录用于同一REST1科学问题的候选积分阶段；每次独立批准的Slurm作业使用其job ID子目录，禁止覆盖历史结果。39392独立运行已结束并用完运行额度：四步积分完成，批末体积边界拒绝，未保存接受续接态。详见[39392报告](39392/README.md)。

入口为项目根`scripts/joule_mj1_7d_rpt_diagnostic.py --positive-current-probe`；权威规则位于`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_probe`。从SHA绑定的39065接受batch0仅尝试候选batch1，最多4步，保留原式OCP、原安装版IDAKLU/36默认选项与物理检查；失败停止，无重试、基线重跑、整场RPT、后续M或训练。

状态通过既有润湿域helper导入。当前目标模型未离散，安装版PyBaMM实际按目标IC变量名读取源Solution.last_state；不截断原185维数组，不使用39359失败行。185→180会改变WRMS接受几何，39391单点静态相同不代表轨迹精度等价。

运行后保留summary/source_manifest、必要状态/轨迹和最终状态检查；Git仅选择小型索引/报告，大数组和native检查点本机保留。准备与运行状态统一见上级[准备记录](../native_error_test_readiness.json)。

当前金属体积计量方法已获开发批准并交付：V_Li从现有模型参数显式输入，净plated+dead体积有符号计入一次。新方法的[保存标量回放](metal_volume_replay.json)通过原记录检查，但39392原判定不变；当前候选重验执行门仍false，尚无新积分或接受态。

39393独立重验已接受batch1并用完运行额度，原生180维检查点可由现有loader读取；详见[39393结果](39393/README.md)。本阶段仍只有单批接受，完整RPT100条件尾段/下一M未执行，不复用本运行额度。
