# Stage A CCCV 结果索引

CCCV 结果统一存放于本目录；运行通过 `BETABATTERY_RESULTS_DIR` 指向主工作树的 `results/`。本目录仅收录具名 CCCV 协议下的产物，不搬迁或重命名既有 MSCC 结果。

## 已有有效证据

- 六芯 P1 开发验证：M1 `6/6`、M2 `6/6`、M3 完成 `6/6`，严格 `<5 mAh` 达标 `4/6`，终点 MAE `2.985 mAh`。来源与限制见 [Stage A 结果索引](../MSCC/README.md#issue-31-stage-a-cccv-与-p1) 和 [Issue #31 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31#issuecomment-7316106846)。
- 独立 `test=[22,43,66]` 保持封存，`release_ready=false`。开发结果不构成全量科学验收。

## 当前状态

CCCV 专用 7D 模型尚待开发。此处暂不登记未运行的训练或前向结果。新结果按芯、RPT 区间与流程阶段组织，并保留失败、缺测及固定评价分母。

CCCV 起点检查点的默认路径为 `CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/endpoint_checkpoint.json`。历史归档可通过 CLI 的 `--checkpoint-path` 显式读取，不从 `results/MSCC/` 自动搜索。

## 下一项 Stage A 开发任务（P2）

### CCCV 专用 7D 区间模型与前向评估

**任务目标**：使用各芯有效 11D 起点和同芯原生 RPT 热续接，在已注册的 Joule M/D/H 六步两段 CCCV 历史下，建立独立于 MSCC 权重的 7D 区间辨识模型；随后评估从起点出发预测下一 RPT 的容量与 Q–V。

**输入/输出**

- 当前区间上下文：cell/RPT、注册 11D prior 坐标/模型来源、同相位完整原生 checkpoint、经 M1 验证的起点容量/Q–V、名义 CCCV 协议来源和六步控制事件。模型调用使用完整 native checkpoint 与边界/外账；24D 摘要不能替代原生状态。
- 同区间拟合只在该区间完成后使用该段起终点容量和 Q–V，输出注册 7D prior 坐标上的后验样本及 lineage；这些样本只可更新后续区间预测。
- 下一 RPT 前向预测在运行前只使用当时已有的起点和先前区间信息，向 P2D 引擎交付显式 7D 参数/后验样本及来源；输出预测的下一 RPT 容量/Q–V。被预测区间的终点观测仅用于 M3 评分，不能进入模型条件、选样或重训。

**训练数据与状态传递**

- 沿用 `configs/joule_mj1_7d_prior.json` 登记的七个 log10 三角边际，不改变轴、众数、边界、温度合同或物理机理。样本在经确认预算内按固定尝试数生成；保留失败和求解选择效应，不按成功条件补抽。
- 仅从合格的同芯 CCCV 原生状态开始；用现有 CCCV 引擎按源记录中的 `M/D/H` 六步协议推进，原生传递微分场、边界、外账、机械 LAM、handoff 与累计时间。不得从 MSCC 检查点/动作/模型隐式初始化，也不得用缺失 Fresh 数据补造起点。
- 起点 11D 用同芯起点 RPT 的 Q–V 辨识输出，经已登记 endpoint 映射后独立执行 M1 容量回放；通过后完整完成该起点 RPT，再接续老化区间。未达 M1 的输入不得进入前向预测或模型评价。

**切分与验收**

- 按已登记整芯 split `configs/internal/sbi_0p1c_real_split.json`：57 芯开发、12 芯验证、12 芯测试。先只用开发芯拟合和筛选，验证芯做固定 draw0 评价；独立 test 不运行/不解封，既有 `[22,43,66]` 继续封存。
- 保持固定预期分母 405 端点 / 324 区间；缺观测、排除项、缺合格 checkpoint、M1 失败、M2 失败和求解失败分别记录且不从分母移除。分通道按可用 mask；容量和 Q–V 为当前主要输入/指标，其他通道仅在真实可用时纳入。
- 报告逐区间终点绝对误差、整芯留出 MAE、严格 `<5 mAh` 达标数/比例及超差个例和 Q–V；预测只从起点及此前可获得观测生成。M1/M3 使用同一 `<5 mAh` 口径，M2 保留第 0–100 圈每对相邻读数 `Q[k+1] < Q[k]`。
- 始终记录 `parameter_truth_available=false, verdict_emitted=false`。合成参数可作为已知模拟输入标签，不冒充真实电芯参数真值、唯一辨识或可辨识性结论。

**启动前置条件**：当前没有获准的新增 7D 训练/前向预算。本任务当前交付为接口和预算方案；启动训练前需单独确认固定尝试量、CPU/GPU 资源与时长，以及合格 CCCV 原生起点清单。不得自动提交 Slurm 或复用已耗尽预算。
