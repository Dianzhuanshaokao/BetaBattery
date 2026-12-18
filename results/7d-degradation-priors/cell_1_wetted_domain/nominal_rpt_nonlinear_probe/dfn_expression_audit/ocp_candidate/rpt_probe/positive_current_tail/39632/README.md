# 39632：统一分量容差RPT100条件尾段

2026-10-28（客户端日期）；执行版本`d73a5fe`，独立批准`call_a713290b122445ab90264519a8627f11`。CPUcompute/c10/4CPU/24h/no-requeue，FAILED/1:0，52秒，208分配核秒；实际CPU时间/RSS不可得。首次边界拒绝即停，运行额度已用完，未用余量不可复用。

## 实际结果

一次尾段尝试，6批被调用：batch0–4接受（5批、18步），batch5的4个命名求解事件均完成，但随后外部储液池收支检查拒绝；因此已完成求解事件为22，不把失败批4步计入已接受步数。没有SolverError或求解器traceback。

- 22条逐步容差检查匹配：21条180=152+28，1条181=152+29。首次0.1C完整放电CV的电流状态位于index180并保留1e−12；5个jtot仍为152:157、1e−10。其他未运行的CV工作点未验收。
- 原36项IDAKLU选项、rtol1e−7、原式OCP、正极候选、V_Li账及原物理检查保持。失败批的DFN物理状态检查通过，外部boundary未接受，没有batch5可续接态。
- 拒绝为`negative_reservoir_state`及`nonzero_reservoir_amount_with_zero_volume`：reservoir volume=0，validator Li=−1.6543612251060553e−24 mol；bridge candidate Li=0。完整保存标量见run_audit。
- 只对已接受batch0–4导出了90个有限轨迹数组，时间数组严格递增；5份接受态已由原writer往返核验，本轮仅核对SHA，没有额外反序列化或求解。

## 证据和保留

| 文件 | 用途 |
| --- | --- |
| [source_manifest.json](source_manifest.json) | 执行配置/源码、scalar与分量容差、solver recipe |
| [run_audit.json](run_audit.json) | 紧凑计数、CV实际布局、失败标量、已接受态SHA及轨迹有限性 |
| [terminal_audit.json](terminal_audit.json) | 最终状态、批准记录、运行额度已用完与完整summary SHA |
| [execution_claim.json](execution_claim.json) | 作业声明 |

本机完整summary.json约910KB、5份原生接受态约44.9MB、trajectories.npz及Slurm日志保留，不入Git。stderr有一条SciPy插值除法RuntimeWarning，原因未确认；已导出数组有限不等于证明该警告无害。

本结果只建立已记录工作点的布局与18步接受证据，完整20批/74步未完成，M不具备资格、0M/训练/production切换。source_matched=false、未模拟前缀和非144步来源重放限制保持；不据此判断物理参数真值或全局精度。不截零、不放宽门，不改原拒绝或从失败内部态续接。

本次拒绝的供体转移浮点运算正在做保存标量检查；后续代码修正不改变本作业结果，新DFN必须独立运行额度。[上层入口](../README.md)。

## 同一保存标量的算术实现修正

[算术检查](reservoir_transfer_arithmetic_audit.json)复现旧校验顺序`V_added*(N/V)`使Li余额为负1ULP；producer bridge的旧顺序不同，本点候选余额为0。两处现统一为`N*(V_added/V)`，余额仍按原减法收支计算，完全取尽时转移比例为1、余额精确为0。没有截零、新容差、混合假设/solver/参数变更；34项标量/边界和60项RPT/CLI回归通过。同一external_batch的组件回放通过不改变原39632拒绝，也不证明全尾段通过；新求解仍需独立运行额度。
