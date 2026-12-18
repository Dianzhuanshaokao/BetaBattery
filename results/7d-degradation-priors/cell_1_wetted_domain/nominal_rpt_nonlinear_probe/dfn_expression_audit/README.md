# 实际DFN表达式的静态精度检查

## 状态与范围

experimental：39155已完成（COMPLETED/0:0、6秒、c8/4CPU、无requeue/restart），本次独立作业额度已关闭。执行时约定与源码由53d3584保留；[当前约定](../../../../../configs/joule_mj1_7d_expression_precision.json)为execution_approved=false且budget_consumed已登记，不可复用。复用[现有静态CLI](../../../../../scripts/joule_mj1_7d_failure_equations.py)与Slurm，不新增模拟入口。

[准备证据](../dfn_expression_audit_readiness.json)：库20项、CLI51项定向回归及语法检查通过；实际10输入、50项原运行源码（48项未变、2项明确登记非物理差异）、33项原物理输入及安装环境核验通过。准备检查发现并修正两个安装源码路径，新增回归先失败再通过，实际四文件哈希成功。真实未批准CLI于输出/构建前拒绝，旧39153作业额度仍拒绝。六状态算术接口检查仅验证真实Symbol/CasADi接线，非原DFN验收。

与已关闭39153静态方程约定的科学差异是：同一39150保存行通过185状态/slice/scale/reference及原39153 RHS/g/表面浓度匹配后，比较实际已离散DFN的Symbol和CasADi表达式，并与已有100位OCP参照对应；不是改变solver常数、原模型、prior或作业额度后重跑。原39153/39154约定和输出作为历史快照固定，不覆盖。

只重建原四步实验，选择原REST模型；一次保存点、无状态扰动，0积分/0代数与一致初值求解/0RPT/0M/0训练。不读取pickle、不修/重排状态。原生pybammsolvers Function未暴露独立数值调用接口，本入口不调用native solver/setup，也不声称比较了native IDA残差。

输出只描述同一输入的表达式差值和高精度参照的输入匹配资格，不设atol/物理通过阈值，不把RHS当ODE残差或条件数当Newton因果证明。准备报告保留批准前快照，本次批准不复用39153/39154作业额度；本次提交与来源见[提交清单](../dfn_expression_audit_submission.json)，实际结果以本目录产物和最终状态核验为准。

## 39155实际结果与资格

[最终状态检查](terminal_audit.json)、[比较报告](expression_comparison.json)、[summary](summary.json)、[运行来源](source_manifest.json)为本次唯一证据。实际一次四步实验重建、一次185维保存态评价、一次CasADi函数调用；0积分/0代数或IC求解/0RPT/0M/0状态扰动/0重试，原39153参照核对全部匹配。

| 比较项 | 数量 | 最大绝对差：CasADi−Symbol |
| --- | ---: | ---: |
| RHS | 152 | 5.2880e−14（原方程坐标） |
| 代数方程g | 33 | 1.0795e−11（原方程坐标） |
| 负极表面浓度 | 5 | 0 mol·m⁻³ |
| 负极表面sto | 5 | 0 |
| 负极OCP | 5 | 2.2737e−13 V |

全部形状匹配且有限。Symbol的max|g|为1.1463e−11，CasADi为1.0979e−12；两者是该保存点的静态代数表达式值，不是native IDA的完整Newton矩阵、加权残差或验收门。高精度参照仅节点0–2的sto精确相同，同输入最大OCP差约1.0865e−13 V；节点3/4与旧标量参照相差±1 ULP，报告明确标为包含输入差，不能合并为五点纯同输入误差。

`reference_comparison.matched=true`指39153保存点/方程参照匹配；`source_matched=false`指尚未核实的源协议/采样事件资格，两者语义不同，后者保持false。没有native后端求值、失败Newton试探态或yp，不能由本检查确定REST1根因、证明物理有效性或允许继续M/完整RPT，也不据此更换OCP或solver常数。

提交前与关闭前10输入、50运行源码、33原物理输入、安装源码及二进制均匹配；原始产物未改写。关闭回归先失败1项，记账后52项通过；真实关闭CLI在输出/重建前拒绝。Slurm TotalCPU为零占位、MaxRSS空缺，不解释为零资源使用；分配核时为6×4/3600≈0.00667，仅作分配量记账。当前阻塞转为原生REST初值/失败态及yp观测缺口，新增求解或算法变更仍须独立确认。

## 已完成的只能读取路径核对

项目runner将CC/REST放在同一Experiment中，REST为PyBaMM零电流显式步骤。安装版26.4.3的legacy experiment按模型关系使用上一解末态、state mapper或按名导入状态；没有找到项目自行清零REST差分态的接线证据。39154实际traceback进入`BaseSolver.step → IDAKLU._integrate`，Python root初始化分支未抛错；不等于记录了实际映射后的向量或native calc_ic结果。

依据为项目`joule_mj1_7d_forward.py::_simulation`以及已核验安装源码`simulation/simulation.py`、`solvers/base_solver.py`、`solvers/idaklu_solver.py`；`models/base_model.py`提供状态mapper/按名导入路径。39154的callback experiment_time保留REST起点，原生日志t不是失败Newton态/接受传播证明，二者不可混用。当前静态入口只能检验旧39150保存行的表达式；CC→REST实际向量及native初值状态仍需另行观测，不能由本检查宣称通过。

## 保留与维护

未来运行在本独立子目录原子claim并拒绝覆盖；保留唯一summary、来源清单和表达式报告。当前不复制原始状态/数组，准备核验报告放父目录，运行时间只记metadata。

## 等价表达式候选对照入口

后续[候选对照](ocp_candidate/README.md)只能读取使用39262保存点及39263原式参照，39264已完成原式/候选四步实验的静态比较并关闭作业额度；不重开本目录39155作业额度，不覆盖原式历史报告。方法与代码开发已批准，静态对照不作为候选积分或REST1修复证据。
