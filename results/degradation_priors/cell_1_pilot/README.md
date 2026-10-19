# cell 1 7D 单循环可行性试运行

本目录只存放 `configs/joule_mj1_7d_pilot.json` 定义的 RPT100 名义 0.1C 放电与后续 M101 循环的 CPUcompute 数值证据。`scripts/joule_mj1_7d_pilot.py` 写入 `summary.json` 和必要的求解轨迹；失败时保留 traceback 与阶段状态，不填造曲线。重复试运行应使用新的稳定语义子目录并登记来源，不能覆盖本次结果。

`expected_observations.json` 只登记来源哈希及本次候选将对照的实测RPT100容量、cycle101容量和100圈0.5C/0.1C准备模式脉冲R摘要；它不作为参数真值或噪声模型。

第一次作业38584的`summary.json`记录了计算节点`np.power`一ULP舍入导致的输入检查误报，未进入DFN；修正后的独立试运行保存在[`cpu_roundoff/`](cpu_roundoff/README.md)，原失败证据不覆盖。

`cpu_roundoff/`中的38587作业通过了11D输入与模型构造，但在PyBaMM处理阶段发现缺少状态缩放键 `Typical plated lithium concentration [mol.m-3]`，仍未求解。补齐该有来源标记的数值缩放量后，独立运行进入[`parameter_processing/`](parameter_processing/README.md)。

`parameter_processing/`中的38588作业完成RPT100两步和M101六步事件；下一独立运行进入[`state_continuation/`](state_continuation/README.md)，保存可续接的PyBaMM Solution并提取实际DFN的干涸观测量。

`state_continuation/`中的38604再次完成RPT100两步，但标准pickle无法序列化MJ1局部参数函数，未执行M101；不完整的`.pending`文件在记录SHA及traceback后已清除。改用本机可用的`cloudpickle`并完成无求解模型round-trip后，独立运行进入[`solution_serialization/`](solution_serialization/README.md)。

`solution_serialization/`中的38605完成八个事件并保存两份SHA绑定的状态，但端点镀锂浓度为负，不能作为物理可接受的M102起点。独立[`plating_state_sensitivity/`](plating_state_sensitivity/README.md)只改变显式RPT100镀锂初态并加入全过程非负拒绝门，不把原负值裁剪为零。

`plating_state_sensitivity/`中的38606虽完成RPT100两步，镀锂轨迹仍到达负值，物理门阻断M101；[`solver_scale/`](solver_scale/README.md)随后只对数值状态缩放与求解容差作显式诊断，不改变11D draw或7D物理参数。

`solver_scale/`中的38607使RPT100全程镀锂非负，但M101仍有`−2.95e-9 mol/m³`的近零负值；[`solver_precision/`](solver_precision/README.md)进一步仅收紧Casadi容差，检查该越零是否为数值精度限制。

`solver_precision/`中的38608把M101最小负值缩至`−2.12e-10 mol/m³`，但严格非负门仍拒绝状态；最后一个纯容差诊断见[`boundary_precision/`](boundary_precision/README.md)。

`boundary_precision/`的38620在RPT初始一致性求解失败，故停止单纯提高精度。一个保留原始状态文件、逐节点记录近零投影与锂量修正的**技术续接诊断**见[`m102_projection/`](m102_projection/README.md)，不能冒充未投影物理闭环。

38621 的投影量符合登记的数值界限，但跨进程读取的 PyBaMM `Solution` 在映射裂纹长度初值时失败，M102 未启动。按有名状态向量恢复初值的后续诊断见[`m102_state_handoff/`](m102_state_handoff/README.md)。

38622完成跨进程交接与M102全部6个事件，但新cycle局部镀锂最小值仍为`−9.78e−11 mol/m³`，物理门拒绝继续传播；这不构成7D闭环验收。

从38608的SHA核验状态提取正负极LAM累计量后，已形成[锂账审计](solver_precision/lithium_balance_audit.json)：RPT100/M101的库存减SEI、镀锂及LAM损失残差分别约`−2.07e−10`/`−1.60e−9 mol`。该账尚未包含外部EC与储液区，也不能覆盖负镀锂物理门。

配置中的 SEI、镀锂、死锂、裂纹和储液区数值是明确的可行性假设，**不是**100圈电芯测量或7D识别结果。本目录的任何单循环成功都不能证明Li2025五机理等价、参数可辨识性或101–500圈闭环。结果与限制由父目录 `README.md` 和根 `Achieve.md` 维护。
