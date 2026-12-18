# 保存末返回状态的方程检查

## 状态与入口

代码与替身验证已交付，**39153已COMPLETED/0:0，8秒完成静态检查**，CPUcompute/c8/4CPU；实际模型重建与求值已完成，作业额度已关闭，未用资源上限不可复用。入口为[joule_mj1_7d_failure_equations.py](../../../../scripts/joule_mj1_7d_failure_equations.py)，约定为[joule_mj1_7d_failure_equations.json](../../../../configs/joule_mj1_7d_failure_equations.json)，库为[joule_mj1_failure_equations.py](../../../../src/degradation/joule_mj1_failure_equations.py)。这是保存状态的事后检查，不是RPT重放或续接。

输入来自[39150原生失败上下文](../nominal_rpt_idaklu_failure_context/README.md)。[方程源码检查](../nominal_rpt_idaklu_failure_context/equation_source_audit.json)未确立物理根因，重点待区分负极总反应电流的代数块、SEI膜耦合及镀锂/裂纹SEI支路；有限末行不足以排除更早的越界或失败Newton试探值。

## 重建与求值约定

只进行一次重建尝试、一次保存状态检查；重建原batch的四步实验并选择原第2步REST，保留原参数、网格、空间平均修复、domain输入及版本。根据同版Simulation构建输入，使用首CC末时刻作为步骤起点。状态数、全部y_slices、scale/reference必须与原始快照完全一致，不一致直接拒绝，不重排、重标定或修正状态。

只有匹配后才评价该行的RHS、代数方程、已登记变量和代数状态Jacobian块。RHS是动态方程右端，不是ODE残差；未保存yp，因此ODE和完整DAE残差保持unavailable。Jacobian奇异值/条件数只描述原缩放坐标下的代数块，不是IDA线性系统，不设rank阈值或科学通过门。缺少的变量和不能计算的Jacobian明确unavailable，不填零。

不运行ODE/DAE积分、代数求解、一致初值求解、任何RPT/M循环或训练，不读取pickle或重放源初始条件。失败不重试/补抽，不允许续接；technical audit_completed不表示物理接受、模型适用性或根因已确定。

## 本次资源与存储

实际执行须按根AGENTS.md §7单独批准：CPUcompute、4CPU、1小时上限（最多4分配核小时）、no-requeue。此为静态构建与求值，0次ODE/DAE/IC求解，不复用39150作业额度。输出拒绝覆盖；本目录目前只保留README，准备报告置父目录。将来保留summary、source_manifest与equations，只有小型报告显式入Git。


## 准备验证

[准备检查](../nominal_rpt_equation_audit_readiness.json)验证七输入SHA、原50项运行源码/33项物理输入、9个包版本/9份安装源码及扩展二进制。真实未批准CLI退出1，不建立输出、不改变39150原产物；没有构建或评价真实模型。初始16模块411项相关回归通过；增加backend漂移拒绝和准确RHS/Jacobian语义后，最终34项定向检查、4文件py_compile及Slurm bash语法通过。

审阅以真实Symbol.evaluate(t,y,y_dot,inputs)签名替身先复现位置参数错误，再统一用关键字inputs，避免把字典误传给y_dot。FakeSimulation回归覆盖原四步模型、原REST步骤及控制输入构建，拒绝任何solve/step；这仍不能代替实际185维模型重建验收。


## 39153 实际结果

[提交清单](../nominal_rpt_equation_audit_submission.json)在单次sbatch前固化执行源33eef71、54源码/38输入/12安装源码及求解二进制SHA。首查即最终状态COMPLETED/0，00:58:51–00:58:59集群本地，CPUcompute/c8/4CPU，1h上限、Requeue=0/Restarts=0。静态构建一次、保存行检查一次，0积分/0代数与IC求解/0RPT/0M/0重试。[最终状态核验](terminal_audit.json)核对原四步模型、REST步骤/输入、185坐标metadata、全部来源及输出SHA；原批准约定由33eef71保留，当前执行关闭。

[原始方程结果](equations.json)有152个有限RHS值、33个有限代数方程值，18/18变量全部可用且有限，状态未修改。代数最大绝对值1.1463e−11，33×33原缩放代数Jacobian块条件数约4.5513e6；未设通过阈值，也不把g与标量atol直接比较。Current为0，负极电解液浓度1200.38–1201.81 mol/m³，planar/crack SEI厚度约4.90nm/0.575–0.607nm，负极表面应力为压应力，开裂率为0。

[只用既有数值的算术解释](interpretation_audit.json)逐点重构plating/stripping双支，净流最大误差2.17e−19 A/m²，双支相消比最高约19.6；导数仍为正。按裂纹面积加权重构负极总反应电流，最大误差约4.30e−12 A/m²。固定其他状态时，本点局部膜-jtotal反馈的单变量导数约1.0171–1.0181，没有显示局部折叠；这不证明完整DAE或失败迭代的可解性。R²/D量级负极约4.9–5.5h、正极约0.378s，提示时间尺度分离，不作为失败归因。

完整ODE/DAE残差、IDA内部误差权重和失败Newton试探态仍缺失。该作业没有修复REST1或允许继续下一M，未交付7D posterior或完整闭环。下一诊断优先级转向数值求解/完整Newton信息；不据这些端点读数修改机理、prior或solver。

原始summary/source_manifest/equations保留，另有最终状态/解释检查；均为小型报告，没有复制原生历史大数组。两日志为空，分配核小时约0.0089，不能当作实测CPU利用率。真实关闭CLI已拒绝重用且不改原产物。前置准备记录仍是批准前证据，不重标为本次实际结果。


系数定义检查：本候选实际SEI resistivity来自11D底座R_f/5nm，为194682.423 Ωm，五节点膜降关系均支持该值；Li2025表中的200000 Ωm是参考值。显式初态厚度此前按参考rho提供，和actual rho为分开的迁移输入，初始planar膜阻约为输入R_f的0.9734倍。解释报告已使用实际rho，不替换任何模型值；该区别不是已证实的IDA根因，若以后统一这两个初始化定义，仍属独立科学选择。
