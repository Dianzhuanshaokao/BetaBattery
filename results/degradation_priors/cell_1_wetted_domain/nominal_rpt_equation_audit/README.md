# 保存末返回状态的方程审计

## 状态与入口

代码与替身验证已交付，本次独立重建/求值预算已获用户明确批准；当前提交准备，没有真实模型评价结果。入口为[joule_mj1_7d_failure_equations.py](../../../../scripts/joule_mj1_7d_failure_equations.py)，合同为[joule_mj1_7d_failure_equations.json](../../../../configs/joule_mj1_7d_failure_equations.json)，库为[joule_mj1_failure_equations.py](../../../../src/degradation/joule_mj1_failure_equations.py)。这是保存状态的事后检查，不是RPT重放或续接。

输入来自[39150原生失败上下文](../nominal_rpt_idaklu_failure_context/README.md)。[方程源码审计](../nominal_rpt_idaklu_failure_context/equation_source_audit.json)未确立物理根因，重点待区分负极总反应电流的代数块、SEI膜耦合及镀锂/裂纹SEI支路；有限末行不足以排除更早的越界或失败Newton试探值。

## 重建与求值合同

只进行一次重建尝试、一次保存状态审计；重建原batch的四步实验并选择原第2步REST，保留原参数、网格、空间平均修复、domain输入及版本。根据同版Simulation构建输入，使用首CC末时刻作为步骤起点。状态数、全部y_slices、scale/reference必须与原始快照完全一致，不一致直接拒绝，不重排、重标定或修正状态。

只有匹配后才评价该行的RHS、代数方程、已登记变量和代数状态Jacobian块。RHS是动态方程右端，不是ODE残差；未保存yp，因此ODE和完整DAE残差保持unavailable。Jacobian奇异值/条件数只描述原缩放坐标下的代数块，不是IDA线性系统，不设rank阈值或科学通过门。缺少的变量和不能计算的Jacobian明确unavailable，不填零。

不运行ODE/DAE积分、代数求解、一致初值求解、任何RPT/M循环或训练，不读取pickle或重放源初始条件。失败不重试/补抽，不允许续接；technical audit_completed不表示物理接受、模型适用性或根因已确定。

## 提议资源与存储

实际执行须按根AGENTS.md §7单独批准：CPUcompute、4CPU、1小时上限（最多4分配核小时）、no-requeue。此为静态构建与求值，0次ODE/DAE/IC求解，不复用39150预算。输出拒绝覆盖；本目录目前只保留README，准备报告置父目录。将来保留summary、source_manifest与equations，只有小型报告显式入Git。


## 准备验证

[准备审计](../nominal_rpt_equation_audit_readiness.json)验证七输入SHA、原50项运行源码/33项物理输入、9个包版本/9份安装源码及扩展二进制。真实未批准CLI退出1，不建立输出、不改变39150原产物；没有构建或评价真实模型。初始16模块411项相关回归通过；增加backend漂移拒绝和准确RHS/Jacobian语义后，最终34项定向检查、4文件py_compile及Slurm bash语法通过。

审阅以真实Symbol.evaluate(t,y,y_dot,inputs)签名替身先复现位置参数错误，再统一用关键字inputs，避免把字典误传给y_dot。FakeSimulation回归覆盖原四步模型、原REST步骤及控制输入构建，拒绝任何solve/step；这仍不能代替实际185维模型重建验收。
