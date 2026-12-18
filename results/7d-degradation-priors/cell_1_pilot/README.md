# cell 1 7D 条件仿真可行性试运行

本目录存放从 `configs/joule_mj1_7d_pilot.json` 的 RPT100 名义 0.1C 放电出发，逐步续接 cell 1 M 协议的 CPUcompute 数值证据。`scripts/joule_mj1_7d_pilot.py` 与 `scripts/joule_mj1_7d_continue.py` 写入 summary、源SHA和必要轨迹；失败时保留 traceback 与阶段状态，不填造曲线。重复运行使用新的稳定语义子目录，不覆盖本次结果。

`expected_observations.json` 只登记来源哈希及本次候选将对照的实测RPT100容量、cycle101容量和100圈0.5C/0.1C准备模式脉冲R摘要；它不作为参数真值或噪声模型。

第一次作业38584的`summary.json`记录了计算节点`np.power`一ULP舍入导致的输入检查误报，未进入DFN；修正后的独立试运行保存在[`cpu_roundoff/`](cpu_roundoff/README.md)，原失败证据不覆盖。

`cpu_roundoff/`中的38587作业通过了11D输入与模型构造，但在PyBaMM处理阶段发现缺少状态缩放键 `Typical plated lithium concentration [mol.m-3]`，仍未求解。补齐该有来源标记的数值缩放量后，独立运行进入[`parameter_processing/`](parameter_processing/README.md)。

`parameter_processing/`中的38588作业完成RPT100两步和M101六步事件；下一独立运行进入[`state_continuation/`](state_continuation/README.md)，保存可续接的PyBaMM Solution并提取实际DFN的干涸观测量。

`state_continuation/`中的38604再次完成RPT100两步，但标准pickle无法序列化MJ1局部参数函数，未执行M101；不完整的`.pending`文件在记录SHA及traceback后已清除。改用本机可用的`cloudpickle`并完成无求解模型round-trip后，独立运行进入[`solution_serialization/`](solution_serialization/README.md)。

`solution_serialization/`中的38605完成八个事件并保存两份SHA绑定的状态，但端点镀锂浓度为负，不能作为物理可接受的M102起点。独立[`plating_state_sensitivity/`](plating_state_sensitivity/README.md)只改变显式RPT100镀锂初态并加入全过程非负拒绝门，不把原负值裁剪为零。

`plating_state_sensitivity/`中的38606虽完成RPT100两步，镀锂轨迹仍到达负值，物理检查阻断M101；[`solver_scale/`](solver_scale/README.md)随后只对数值状态缩放与求解容差作显式诊断，不改变11D draw或7D物理参数。

`solver_scale/`中的38607使RPT100全程镀锂非负，但M101仍有`−2.95e-9 mol/m³`的近零负值；[`solver_precision/`](solver_precision/README.md)进一步仅收紧Casadi容差，检查该越零是否为数值精度限制。

`solver_precision/`中的38608把M101最小负值缩至`−2.12e-10 mol/m³`，但严格非负门仍拒绝状态；最后一个纯容差诊断见[`boundary_precision/`](boundary_precision/README.md)。

`boundary_precision/`的38620在RPT初始一致性求解失败，故停止单纯提高精度。一个保留原始状态文件、逐节点记录近零投影与锂量修正的**技术续接诊断**见[`m102_projection/`](m102_projection/README.md)，不能冒充未投影物理闭环。

38621 的投影量符合登记的数值界限，但跨进程读取的 PyBaMM `Solution` 在映射裂纹长度初值时失败，M102 未启动。按有名状态向量恢复初值的后续诊断见[`m102_state_handoff/`](m102_state_handoff/README.md)。

38622完成跨进程交接与M102全部6个事件，但新cycle局部镀锂最小值仍为`−9.78e−11 mol/m³`，物理检查拒绝继续传播；这不构成7D闭环验收。

从38608的SHA核验状态提取正负极LAM累计量后，已形成[锂账检查](solver_precision/lithium_balance_audit.json)：RPT100/M101的库存减SEI、镀锂及LAM损失残差分别约`−2.07e−10`/`−1.60e−9 mol`。该账尚未包含外部EC与储液区，也不能覆盖负镀锂物理检查。

数值尺度终点：38623在[`plating_scale_0p001/`](plating_scale_0p001/README.md)仅将镀锂状态scale改为`0.001 mol/m³`，M101局部负值缩至`−1.12e−11`但仍拒绝；38624在[`plating_scale_0p00001/`](plating_scale_0p00001/README.md)继续仅改scale至`0.00001 mol/m³`，RPT100 2/2和M101 6/6事件及局部非负门首次全部通过。容量/电压响应相对上一步几乎重合。该分支的[内部锂账](plating_scale_0p00001/lithium_balance_audit.json)和[外部干涸账](plating_scale_0p00001/dryout_accounting_audit.json)分别保存；按显式`1e−9 mol/1e−11 m³`门，RPT100外部账接受，M101因`−1.60e−9 mol`锂残差拒绝，未向DFN反馈。

未投影逐圈续接：38625[`M102`](m102_unprojected_scale_0p00001/README.md)、38626[`M103`](m103_unprojected_scale_0p00001/README.md)均完成六事件并通过保存轨迹的局部状态检查。完整Solution从M102约110MiB增长至M103约154MiB，因而38627[`M104最终状态检查点`](m104_compact_checkpoint/README.md)只保存7.3MiB最后状态；38628[`M105重载`](m105_compact_reload/README.md)跨作业读取该检查点后再次完成六事件/局部状态检查，新的检查点仅多17B。这确认了短链技术续接和存储格式，仍未覆盖101–500圈、RPT脉冲、外部干涸反馈或7D条件推断。

38629从M105精简状态[有界续算M106–M110](m106_m110_rollout/README.md)，五圈各完成6/6事件并通过保存轨迹的局部状态检查，逐圈精简检查点约7.94MB；38630从该批次最后M110状态[跨作业恢复M111](m111_compact_resume/README.md)，再完成6/6事件和状态检查。批次不跨下一个RPT边界；这些运行仍未应用干涸反馈，也不能据容量趋势识别7D参数。

38631从M111同一未投影状态运行[实验性润湿传输探针](m112_wetting_probe/README.md)：原DFN、润湿比例1与RPT100检查比例的新模型均完成M112六事件及局部状态检查。比例1与原模型容量差仅`−1.27e−9 Ah`；检查比例与原模型差`−4.83e−6 Ah`。新模型把结构孔体积和液相填充体积分开输出，尚未把M101–M111的外部账逐圈传播，也未缩放反应有效面积或耦合EC动力学。

配置中的 SEI、镀锂、死锂、裂纹和储液区数值是明确的可行性假设，**不是**100圈电芯测量或7D识别结果。本目录的短链成功不能证明Li2025五机理等价、参数可辨识性或101–500圈闭环。结果与限制由父目录 `README.md` 和根 `Achieve.md` 维护。
