# 39627：局部jtot分量容差单批验证

2026-10-28（客户端日期）；执行版本`c4089af`，独立批准`call_dded42e5783f4cbe80165a885ca221dd`。CPUcompute/c10/4CPU/24h/no-requeue；COMPLETED/0:0，17秒，68分配核秒。实际CPU时间与峰值RSS不可得，不把sacct的0解释为实际CPU为0；本次运行额度已用完。

## 实际结果

从SHA绑定的39394接受batch10进入batch11，四步全部到达命名终止：0.5C充至3.951003 V参考截止代理、Rest1 1800 s、2C放电10 s、Rest2 1200 s。名义SOC目标65%，不是soc_index=10%的实测SOC。此前REST2停止的本固定批次现已完成，最终状态模型时间3215.323380472181 s。

- 四条逐step检查均核验180=152+28、变量身份、scale=1/reference=0及索引152:157；仅5个jtot atol为1e−10 A/m²，其余175为1e−12。
- scalar rtol=1e−7、原36项IDAKLU选项、原式OCP、正极候选及V_Li体积账保持；新分量权重可影响NLS/IC/LTE，不称数值路径或精度等价。
- 原物理状态检查与boundary门通过，整电芯锂残差−8.326672684688674e−17 mol（原检查2e−9 mol），固体位移/孔隙体积残差+1.7430093614918448e−15 m³（原检查1e−11 m³）。
- 20个输出轨迹数组全部有限，4条时间数组严格递增；接受态由原作业内writer完成逐元素往返核验及有限物理状态cache。本轮只核对SHA，不额外反序列化或求解。

## 证据与保留

| 文件 | 用途 |
| --- | --- |
| [summary.json](summary.json) | 4事件、物理/边界接受、逐step容差检查 |
| [source_manifest.json](source_manifest.json) | 配置与源码、原solver36选项、实际运行额度计数 |
| [run_audit.json](run_audit.json) | 数组有限性、原检查残差、接受态SHA与范围核验 |
| [terminal_audit.json](terminal_audit.json) | 最终状态、批准记录和运行额度已用完 |
| [execution_claim.json](execution_claim.json) | 作业与配置声明 |

本机保留9,334,945字节`rpt100_batch_11_state.pkl`、`trajectories.npz`及Slurm日志，不纳入Git、不复制原始数据。stderr有两条SciPy插值除法RuntimeWarning，来源`scipy/interpolate/_interpolate.py:501`；输出轨迹与writer检查的物理状态有限，但警告原因尚未确认，日志保留，未屏蔽或修改采样。0基线重跑、0私有加载/编译、0整场RPT/M/训练。

该结果证明本次单候选、单批可通过原接受检查；不证明全局数值精度、物理模型正确或失败唯一根因。source_matched=false、parameter_truth_available=false、verdict_emitted=false。整段20批/74步条件尾段与完整144步来源重放仍未完成，未允许后续M或切换生产solver。

后续如扩展统一尾段，须另行确认开发范围与数值运行额度；不复用本作业剩余额度。阶段入口见[上层索引](../README.md)。
