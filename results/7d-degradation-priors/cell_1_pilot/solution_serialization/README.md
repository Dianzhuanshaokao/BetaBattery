# MJ1 局部函数序列化后的状态续接

本目录只运行同一显式RPT100→M101候选，使用`cloudpickle`保存包含MJ1局部参数函数的完整PyBaMM Solution；保存文件在下一阶段按SHA核验后才可加载。`state_continuation/`的标准pickle失败证据保持原样。本目录还要从实际求解cycle提取孔隙率、Li库存、SEI与裂纹面损失；EC溶剂量仍是外部状态，未反馈完整干涸机理。

作业38605技术上完成RPT100与M101全部八个事件，并保存两份状态与干涸可观测量；但其RPT/M末端镀锂浓度为负，**不允许以此状态续接M102**。后续敏感性分支见`../plating_state_sensitivity/`，原结果作为模型/数值诊断证据保留。
