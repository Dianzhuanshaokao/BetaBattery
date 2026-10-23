# REST1 非线性收敛常数受控探针

## 状态

**experimental：方法与代码开发已批准，入口及准备核验完成，数值执行未批准。** [当前合同](../../../../configs/joule_mj1_7d_rpt_nonlinear_probe.json)由[现有单批CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)消费，复用原Slurm脚本；关闭预算的旧IDAKLU配置仅为历史快照。此处是当前问题的唯一结果目录，目前只有README，没有新数值产物。

## 已完成核验与使用边界

- 先复现未注册purpose/缺输入门/缺构造分支的RED，再完成106项定向回归及两文件py_compile；用例覆盖执行门、10输入SHA及39065/39150/39153来源资格、默认options/root/IC漂移、仅单键覆盖、四步接受和原错误保留。
- 实际pp 26.4.3/0.6.0通过入口的合同读取、10输入核验及空solver构造；36项选项仅主积分系数不同，35项及root/IC/容差保持。实际未批准CLI退出1，不创建输出；旧关闭预算仍拒绝复用。准备证据见[核查JSON](../nominal_rpt_nonlinear_probe_readiness.json)。
- 无检查点反序列化、模型构造、积分或Slurm提交。主生产solver仍为原Casadi路径；这项入口交付不解除完整RPT数值阻塞。

预算另行获批后，统一使用`slurm/joule_mj1_7d_rpt_diagnostic.sbatch`，参数为当前合同和本目录；脚本固定CPUcompute/4CPU/24h/no-requeue。当前直接调用CLI会在任何输入/backend/output之前拒绝执行，不修改execution字段来做准备核验。

## 依据与可检验问题

39149/39150从同一39065接受源在REST1报告相同IDA_CONV_FAIL时刻和步长；[39153静态审计](../nominal_rpt_equation_audit/README.md)表明保存末返回行的方程有限、局部膜电流反馈单调，没有发现已证实的参数映射缺陷。没有失败Newton试探态或内部加权范数，不能凭g_max_abs大于标量atol、代数块条件数或时间尺度分离断言根因。

只检验一个数值选择：将IDAKLU的nonlinear_convergence_coefficient从参考0.33改为预先指定的0.9，其余35项有效选项、rtol/atol、网格、11D/7D/隐藏初态、prior及原事件/物理/2e−9 mol库存门保留。0.9是探针值，不是优化值，也不是非线性收敛率R的0.9截止值。

此设置作用于整批主积分，首个CC也会受到影响；后续REST比较包含此前轨迹变化，不能解释为只在REST1改变判据。独立的初值计算系数nonlinear_convergence_coefficient_ic保持0.0033。

该字段经[官方0.6.0 wrapper](https://github.com/pybamm-team/pybammsolvers/blob/6134cd973b06498bd54d0399cb41fa84f9d493c9/src/pybammsolvers/idaklu_source/IDAKLUSolverOpenMP.inl#L159)传给IDASetNonlinConvCoef。[SUNDIALS API](https://sundials.readthedocs.io/en/v7.4.0/idas/Usage/SIM.html#c.IDASetNonlinConvCoef)及[数学说明](https://sundials.readthedocs.io/en/v7.4.0/idas/Mathematics_link.html#nonlinear-solve)区分非线性修正测试和LTE测试；增大常数放宽前者，rtol/atol与误差权重公式不变。但计算路径、步长、误差分配和实际精度可能变化，不能称为精度等价；通过也不自动确立根因或生产默认设置。API文档为7.4.0参考，精确链接原生版本/源码到二进制构建关系未据此证明。

GPT-6-Luna-Max独立只读审阅已完成：在相同收敛率估计和误差权重下，此改动将非线性修正阈值放宽约2.73倍；现有返回行的残差与条件数不能推导应取0.9，也没有证据支持另一个更优数值。只将它作为预先声明的单次敏感性探针，不赋予安全或最优资格。

## 预定比较与范围

新预算若将来获批，只从39065 batch0接受态调用batch1一次、最多四步，0整场RPT/0M；不从39150失败末行续接，不重跑旧baseline，不补抽/重试或训练。39149/39150作为已有参照，分别报告CC事件、REST/脉冲/Rest2完成、物理/库存门、原始异常、成本及来源差异。失败不替补，单批接受仍不放行下一M。

拟CPUcompute/4CPU/24h、no-requeue；此处没有算力授权。成功要求四步全部完成并通过原事件/物理/库存门，之后仍须确认生产solver与完整协议验收；失败停止枚举solver常数，转入CC→REST过渡、一致初值及隐态/协议假设的结构诊断。单批成功不代表7D识别完成。保留原raw/检查点/日志；未来运行输出另有独立来源清单并拒绝覆盖。
