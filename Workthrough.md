# 当前工作

## 终点RPT条件SBI与一致状态校正接口

用户已确认：全部11个坐标保持自由，先重新明确原生状态校正映射；恢复GPT-6-Luna / max，仅做接口实现和组件测试，不启动新的P2D、训练或SBI数据生产。旧theta-only/均匀化方案仍撤回，不恢复为默认映射。

- 条件输入：端点RPT完整CC-CV观测、选定固定7D、同cell/RPT/相位原生状态，以及边界、LAM、handoff、SOC/时钟和动力学参考量。
- 两个源码owner分别负责校准侧condition/11D候选请求接口，以及退化侧endpoint状态/mapping契约；在既有隔离worktree写全新模块，主会话协调并只同步明确归属路径，不覆盖主根用户未提交工作。
- 首期接口及数组组件已交付：两个新模块与两个测试已从各自owner工作树精准同步到主根，主根联合28项通过、0skip，四文件编译与格式检查通过。全部11轴进入真实请求类型；无新P2D/训练、无stage/commit。
- 用户已确认映射：eps_s按比例缩放原生空间分布至目标体积加权均值；theta以按新eps权重求得的常数浓度偏移实现，保留梯度，越界不可应用且不clip。其他Li池物质量保留，SEI厚度/孔隙体积/c_e允许按现有本构变化，Lref/7D/冻结几何不刷新。
- 2026-11-10 已接线：真实Solution的`(x,)`/`(x,r)`提取、粒子场投影、四个初值写回、IDAKLU一致y0与t=0原生Solution、库存差额、RPT 0.1C满充checkpoint保存点、anchor门接受`explicit_endpoint_state_correction`、MSCC `from_rpt_endpoint`/`prepare_from_rpt_endpoint`和终点RPT200 tail编排。组件测试与验证范围见[Achieve](Achieve.md)。
- 已验证：真实粗网格7D DFN构建/离散/IDAKLU一致初值组件检查通过（不积分时间）；checkpoint事件、per-batch anchor gate、candidate身份和handoff重建已修复并回归。
- 2026-11-11 并行开发：新增端点条件 SBI 数据工厂（15 项测试）和长跑/多动作入口（16 项测试）；47031 从同一校正 checkpoint 连续 3 圈示例动作，3/3 completed、无违规。Q–V 误差只读分解见[qv_diagnostic.md](results/MSCC/endpoint_rpt200_interval_mean/qv_diagnostic.md)，30 mV 判据保持未通过、未调参。
- 2026-11-11 端点SBI训练通路：先修复47034的NaN失败（整列NaN按未定义丢弃、部分缺失拒绝、不填零/插值），随后定位到更根本的问题——23个原生条件列在该单cell/RPT上零方差且量级跨越6.7e4到4.9e-9，在`z_score_x='none'`下压过Q–V信号，导致flow塌缩。适配器现将整列NaN或零方差的条件列一并丢弃，47033输入回到200D Q–V；47035–47037保留为修复前失败诊断。[47039](results/MSCC/endpoint_sbi_train_fixed_47039/README.md)（2000 epochs）train NLL -17.77、validation 30.93，82%原始样本在prior box内、拒绝采样成功，但104行上过拟合，且单条0.1C Q–V对7/11维无可用签名。47041（5000 epochs）train NLL -28.77、validation 63.56，差距从48.7增至92.3，确认不是epoch预算问题；本轮决定扩大到1000个先验候选，47040已提交（同checkpoint/7D/协议，预计约4h、约500–600个成功样本）。已按本对话决策排队47042（5000 epochs）与47043（2000 epochs），均在47040成功后训练同一1000候选数据集（`--dependency=afterok:47040`），事后按validation NLL选择，不更改loss/切分。验证口径包括validation逐对NLL、prior-only与condition-shuffled基线、train−validation差距、raw样本prior box/物理域比例及拒绝采样成功率；仍保持`parameter_truth_available=false`、`verdict_emitted=false`。200D单endpoint Q–V posterior可接受，但不得称为跨endpoint条件化；跨endpoint数据和误差模型仍需独立确认。
- 2026-11-11 实际求解验证 47026/47030 完成：47026 从 RPT100 11D 后验均值 + 100→200 区间7D均值跑完 100 圈 M 和完整 RPT200，保存 RPT200 0.1C 满充 checkpoint；47030 完成显式 eps_s/theta 校正、RPT200 tail、0.5C 到 10% SOC 和一帧 MSCC 单圈，均 completed、无违规。校正 Q–V 电压 RMSE 31.97 mV、容量相对误差 1.52%；interval RPT200 RMSE 31.16 mV。两者均略高于 30 mV 开发阈值，故是链路实际完成与诊断，不是 Q–V 逐项通过。仍未完成：终点条件 11D posterior 训练/推断、EOL/多动作/长期外推。证据见[MSCC索引](results/MSCC/README.md)和[运行说明](results/MSCC/endpoint_rpt200_interval_mean/README.md)。

## MSCC长期仿真跟进与开发

分支为`codex/mscc-engine`，Git HEAD已推进到本轮终点适配实现提交；用户既有未提交修改仍保留，不能用旧worktree覆盖或误认已提交。以主根现有文件为准，保留用户全部修改及历史结果。

### 已接续的合同

- 四段SOC10→20→40→60→80%，任一CC段先到4.2V或到80%即进入4.2V CV至0.175A，无90%停止；额定3.5Ah计量SOC，25°C等温、reward禁用。
- 47012/47013 使用的是既有恒定 SEI 快照 11D、100→200 的 7D log10 均值，以及 RPT100 迁移隐态假设。它们只证明这组输入下的引擎续接和长期执行，不是“继承终态后固定 7D、重做终点 11D SBI”的结果。
- 单批两类Li残差幅度只记录；逐圈库存对副反应残差带符号和仍按2e-9 mol拒绝，其他EC/混合/体积/状态/事件检查保持。累计账本仅诊断，不新增累计拒绝门。
- 用户明确47013的SEI/裂纹/镀锂/死锂、储液/润湿/干池及机械LAM增量=0沿用RPT100可行性假设，未辨识或从RPT100演化恢复；1e-5是镀锂数值尺度。实际factory为IDAKLU，旧JSON的Casadi kind未使用。已与inputs核实并集中登记MSCC索引；仅改说明，不改代码、运行配置或作业。

### 本轮进展

1. 已核对Git差异、Slurm终态和既有结果：47011在第64圈返回放电被单批Li判断拒绝，63圈完成；47012全部100圈、600个命名步骤完成。
2. 已从全部47012轨迹重算逐批、逐圈和累计残差，并用首末wet/dry/liquid/reservoir/LAM池交叉核对；详细数值见MSCC结果索引。
3. 已修复CLI未尝试圈数重复统计并补分支独立的逐批/逐圈/累计锂账输出；CLI组件共15项通过。新helper对47011/47012的实际JSON只读后处理与独立审计一致，47011正确标为部分账本可用，不改历史summary或物理接受规则。
4. README保留路线和接口说明，AGENTS保留科学/工程要求；结果与本轮验证写入Achieve及results索引。

### 待继续

- 分支累计诊断与缺失覆盖回归已完成；后续新运行将保存这些汇总，历史运行仍使用本轮只读核查记录。
- 2026-11-11 审计后已实现并提交：`branch_cumulative_ledger`（逐批/逐圈/分支累计，只记录不新增阈值）与 `from_rpt_endpoint` 的 `source_status`/`eleven_d_draw_index`/`source_member` 保留；49项MSCC测试通过。审计建议的 study-config 额外门禁（prepare_count/verdict flags）与AGENTS §1冲突，明确不采纳。真实`prepare()`、cycle identity集成和env物理/边界拒绝路径的测试已补齐（8个新用例，MSCC三文件72项通过）；无生产代码改动。
- 用户已通过对话框明确确认新增一次1000圈。沿用47012的RPT200同源11D初态、已保存的100→200 log10后验均值和动作[1.5,1,0.75,0.5]，另做一次准备后连续1000圈，不重抽后验、不改变物理/solver/逐圈容差，失败停止、不自动重跑。
- RPT200入口已支持正整数循环数并兼容旧purpose，显式均值不再抽样；CLI22项、编译/bash/module检查通过。47013已在CPUcompute/c8（4CPU、24h、no-requeue）完成：1000/1000圈、失败0、未尝试0、准备完成，输出`results/MSCC/47013`；终态见summary与结果索引。
- 100圈/1000圈成功仅覆盖当前cell、初态、固定7D均值和单一动作，不代表EOL、多动作或更长时间稳定性已经验证；不线性外推当前漂移作为根因或确定失败时点。

实现、回归与数值提交由GPT-6-Luna / max执行，主会话协调及维护文档。已有审计没有新求解；47013终态已按`summary.json`登记。未更换科学参数或阈值，不提交/推送用户工作区。

### 前一轮回退决定（新接口授权已覆盖暂停）

前一轮用户保留原生热续接并撤回均匀化/theta-only方案，当时暂停全部子智能体。随后已按本文件顶部确认的新11D条件接口范围恢复两名owner。没有创建校正模块或对应测试，既有MSCC引擎、用户代码/配置和原生状态续接不回滚；47013作业保持原状。

已移除根/局部规范与README中的校正执行条款、撤回本轮校正计划。现有原生c_s(x,r)、eps_s字段、机理隐态、边界/handoff和计量状态保留。终点SBI的参数参与方式与结果应用边界留待以后确认，不因这次回退自行改SBI维度或启动新训练/仿真。用户随后已明确恢复接口实现与组件测试；具体授权和范围见本文件顶部。旧均匀化算子仍不恢复。
