# IDAKLU末返回状态与导数观测

## 状态与目的

experimental：有界导数记录库已提交e6426ab，独立CLI合同已实现并通过127项回归，未授权或执行新求解。原39150与39155已关闭，不复用其预算。

39150的原生yp包含559039845个float64值，但历史摘要只保留数组元数据，没有保存末返回行；39155因此只能比较静态RHS/g，缺少完整DAE残差的导数输入。当前科学问题是配对记录同一末返回时刻的y与yp，不是更换solver常数或重复原性能对照。历史合同及原始产物保持不变。

复用[原诊断CLI](../../../../scripts/joule_mj1_7d_rpt_diagnostic.py)、[有界读取库](../../../../src/degradation/joule_mj1_idaklu_diagnostic.py)和[原Slurm](../../../../slurm/joule_mj1_7d_rpt_diagnostic.sbatch)；[当前合同](../../../../configs/joule_mj1_7d_rpt_derivative_context.json)为execution_approved=false、authorization=null、budget_consumed=false。只有获得新的独立预算才可从同一39065 SHA接受batch0调用batch1一次、最多四步。原IDAKLU默认36选项、参数/prior/隐藏状态/网格/容差和事件/库存门保持；0整场RPT/0M，不修时间或状态、不重试/补抽/训练。

## 观测及解释边界

在原SolverError之后，按原生返回t和同一模型状态数，只读取y与yp末行各≤512项，不复制整条大数组。空/缺失/布局不符不补造值；非有限项保留null及计数。继续默认关闭诊断观察，摘要自身失败不替换原SolverError，也不放行失败状态。

末返回y/yp不是失败Newton迭代，也未证实等于失败时刻。本次预算若获批准，将执行原单批积分及其既有一致初值计算；异常后的观察器只记录，不额外积分/IC/代数求解，也不评价RHS/g或完整残差。捕获导数并不证明根因、物理通过或完整RPT完成。后续残差评价应严格配对时间/状态/尺度与质量矩阵，另行界定其执行范围。

## 准备核验

入口ff4ca5d及[准备证据](../nominal_rpt_derivative_context_readiness.json)已交付。实际13输入SHA及39150/39155终态资格核验通过；空IDAKLU构造的36项选项、rtol=1e−7、atol=1e−12与39150完全相同，未构建DFN。原50项运行源码中47项未变，3项已登记工程差异为诊断用途/导数记录/既有观测身份修复，物理参数与协议源保持；安装环境及native二进制与39150一致。

真实未批准CLI在版本查询、输入/原生态读取及输出前拒绝。库17项、forward默认关闭/异常隔离3项、CLI127项回归通过；CLI新用途另用e6426ab旧实现回查为RED，再以当前实现确认GREEN。该回查是事后基线验证，不冒充子代理开发时未保留的完整RED记录。准备过程未反序列化状态、构建原DFN、积分或提交作业。

## 保留与维护

本目录只保留当前问题的一份索引、必要小型审计与运行证据，运行使用原子claim拒绝覆盖。准备报告放父目录，不复制历史原始状态或完整y/yp数组；时间只记metadata，不用于文件名或目录名。
