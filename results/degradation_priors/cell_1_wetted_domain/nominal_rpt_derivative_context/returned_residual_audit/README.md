# 配对返回态的静态DAE残差审计

## 状态与科学差异

experimental：入口ec999bb与[准备证据](../returned_residual_readiness.json)已交付，本次独立静态预算已于2026-10-24获明确批准，尚未重建原185维DFN或评价其质量矩阵/残差。目标是39150/39262完全相同的末返回状态，使用39262新保存的yp；不是失败Newton态或精确失败时刻。

[当前合同](../../../../../configs/joule_mj1_7d_returned_residual.json)只读继承已关闭39155表达式合同的输入/重建信息，另绑定39262的配对摘要、manifest、终态与39155比较报告/终态；不恢复旧授权或复用预算。区别于39153的RHS/g与39155的backend差值，新审计在绑定真实离散质量矩阵后计算明确约定的自定义未加权F=[(M@yp)[:nrhs]−rhs;g]。M不是默认单位阵，完整185维yp参与乘法；代数质量矩阵底行须为零。

复用[原静态CLI](../../../../../scripts/joule_mj1_7d_failure_equations.py)、[库](../../../../../src/degradation/joule_mj1_failure_equations.py)与[原Slurm](../../../../../slurm/joule_mj1_7d_failure_equations.sbatch)，不增加CLI或脚本。拟CPUcompute/4CPU/1h、no-requeue，一次原四步模型重建、一次原返回点评价；0积分/0代数及一致初值求解/0native IDAKLU调用/0RPT/M，不读pickle、不改/重排状态，不重试/训练。execution_approved=true、具名authorization、budget_consumed=false，仅限本次独立运行。

## 输入与资格门

六个显式SHA绑定与十个继承输入逐项核验。39262必须是已关闭的原SolverError，y/yp各185有限且同一t/layout；y/t/样点数/slice/scale/reference须与39150完全一致，与39155静态输入及参考方程匹配。物理源及installed环境沿原链核验；三项固定的诊断/观察身份工程差异逐SHA登记，不放宽旧39155用途的两路径白名单。

准备预检已实际通过：50项原运行源码中47项保持、3项工程差异精确登记；原33输入、9项安装源码/9包版本和native二进制通过继承链核验，另登记4项表达式及3项质量矩阵构建相关安装源码SHA。真实未批准CLI在版本/输入/原模型构造及输出前拒绝，旧39155预算仍为关闭状态。

读取实际mass_matrix.entries，维度与状态数匹配、全部有限、代数底行零；记录矩阵指纹/稀疏COO概况，并分别报告Symbol/CasADi的微分差和g。不缺省M/yp，不以截断或重排弥补缺测。缺字段/非有限/溢出/不完整backend均不标为完成。

F只用于该返回样点的方程一致性描述，不是native IDA加权残差、加权误差测试、锂守恒门、失败Newton矩阵或物理验收；不直接对比atol。parameter_truth_available、verdict_emitted、source_matched和physical_acceptance_evaluated保持false；完成此审计也不放行完整RPT或下一M。

## 已完成的代码验证

库33项、CLI81项回归及语法检查通过；包括非单位/非对角M、代数yp进入微分行、稠密/稀疏一致、错误尺寸/非有限与溢出不完成、历史预算拒绝和跨作业点/SHA门。旧独立表达式报告语义保持；新父报告已拥有yp，嵌套expression-only报告不再误称yp未保存。

实际安装版PyBaMM Matrix/StateVector与CasADi六状态算术载体通过：一次CasADi函数调用、实际Matrix接口及F输出；它不是原DFN，没有离散化或求解。首个载体缺少模型变量lookup接口，被参照门拒绝；补齐载体接口后通过，未据此修改生产代码。实际原模型的质量矩阵与残差仍未评价。

## 保留与维护

本目录使用独立原子claim拒绝覆盖，保留唯一summary、来源与残差报告；准备证据放父目录。39150/39155/39262历史产物保持不变，原完整y/yp数组不复制。时间只写metadata，不用作文件名/目录名。
