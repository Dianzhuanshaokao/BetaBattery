# 实际DFN表达式的静态精度审计

## 状态与范围

experimental：入口25cfee5及准备核验已交付；2026-10-24用户已明确批准本次独立静态审计，尚待提交。复用[现有静态CLI](../../../../../scripts/joule_mj1_7d_failure_equations.py)与Slurm，不新增模拟入口；[当前合同](../../../../../configs/joule_mj1_7d_expression_precision.json)执行批准为true，仅限一次CPUcompute/4CPU/1h、no-requeue重建与同点求值。

[准备证据](../dfn_expression_audit_readiness.json)：库20项、CLI51项定向回归及语法检查通过；实际10输入、50项原运行源码（48项未变、2项明确登记非物理差异）、33项原物理输入及安装环境核验通过。准备检查发现并修正两个安装源码路径，新增回归先失败再通过，实际四文件哈希成功。真实未批准CLI于输出/构建前拒绝，旧39153预算仍拒绝。六状态算术接口检查仅验证真实Symbol/CasADi接线，非原DFN验收。

与已关闭39153静态方程合同的科学差异是：同一39150保存行通过185状态/slice/scale/reference及原39153 RHS/g/表面浓度匹配后，比较实际已离散DFN的Symbol和CasADi表达式，并与已有100位OCP参照对应；不是改变solver常数、原模型、prior或预算后重跑。原39153/39154合同和输出作为历史快照冻结，不覆盖。

只重建原四步实验，选择原REST模型；一次保存点、无状态扰动，0积分/0代数与一致初值求解/0RPT/0M/0训练。不读取pickle、不修/重排状态。原生pybammsolvers Function未暴露独立数值调用接口，本入口不调用native solver/setup，也不声称比较了native IDA残差。

输出只描述同一输入的表达式差值和高精度参照的输入匹配资格，不设atol/物理通过阈值，不把RHS当ODE残差或条件数当Newton因果证明。准备报告保留批准前快照，本次批准不复用39153/39154预算；当前目录仅本README。

## 已完成的只读路径核对

项目runner将CC/REST放在同一Experiment中，REST为PyBaMM零电流显式步骤。安装版26.4.3的legacy experiment按模型关系使用上一解末态、state mapper或按名导入状态；没有找到项目自行清零REST差分态的接线证据。39154实际traceback进入`BaseSolver.step → IDAKLU._integrate`，Python root初始化分支未抛错；不等于记录了实际映射后的向量或native calc_ic结果。

依据为项目`joule_mj1_7d_forward.py::_simulation`以及已核验安装源码`simulation/simulation.py`、`solvers/base_solver.py`、`solvers/idaklu_solver.py`；`models/base_model.py`提供状态mapper/按名导入路径。39154的callback experiment_time保留REST起点，原生日志t不是失败Newton态/接受传播证明，二者不可混用。当前静态入口只能检验旧39150保存行的表达式；CC→REST实际向量及native初值状态仍需另行观测，不能由本审计宣称通过。

## 保留与维护

未来运行在本独立子目录原子claim并拒绝覆盖；保留唯一summary、来源清单和表达式报告。当前不复制原始状态/数组，准备核验报告放父目录，运行时间只记metadata。
