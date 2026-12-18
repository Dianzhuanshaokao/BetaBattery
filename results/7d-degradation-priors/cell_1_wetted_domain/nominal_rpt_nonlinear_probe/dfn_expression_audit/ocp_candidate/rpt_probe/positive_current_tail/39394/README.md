# 统一RPT100条件尾段39394：batch11 REST2失败

39394在CPUcompute/c10/4CPU运行38秒后`FAILED/1:0`，独立作业额度已关闭。12批已进入尝试，batch0–10共11批接受、42个步骤接纳；batch11（名义SOC65%）前三步完成，最后1200s REST2返回`IDA_ERR_FAIL`。共45个命名事件完成（含未接受失败批中的3个），46个计划步骤落在已尝试批次内；该数目不表示内部自适应步或IC调用数。

完整尾段未完成，M执行数0、M资格false。失败发生在求解器，batch11没有边界接受或原生续接态；最后接受态为batch10。不能仅凭`IDA_ERR_FAIL`判断具体物理根因或原生误差分量；本次未启用有界返回y/yp观察，缺少失败调用的返回状态。

[紧凑运行检查](run_audit.json)保留11批的门限/库存/体积与状态SHA、完整失败traceback和资格边界；[manifest](source_manifest.json)、[最终状态记账](terminal_audit.json)、[batch10只能读取loader核验](checkpoint_read_audit.json)为复现入口。batch10为180×1有限、152微分/28代数，无正极辅助jtot，可由现有loader核验读取；这不允许新求解。

原始`summary.json`约1.07MB（含失败前三步数组）、210条全部有限的已接受曲线、11份原生接受态及Slurm日志均本机保留，不入Git；Git只选紧凑报告/索引/manifest。原始summary及状态SHA登记于最终状态，禁止覆盖或伪造失败态。stderr含SciPy插值warning和原始IDA_ERR_FAIL，实际CPU/RSS未知；分配CPU时间152秒。

下一步复用已批准的同调用有界y/yp读取方法，准备从batch10接受态单独诊断batch11四步；保持原模型/solver/门，不从REST2失败内部态续算。它属于新的独立作业额度，不能借用本次未执行的28个计划步骤。source_matched=false、verdict=false，完整7D闭环仍未验收。
