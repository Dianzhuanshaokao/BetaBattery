# Joule MJ1 7D 来源审计与条件化试运行提案

**状态：来源审计完成；参数迁移、7D 识别与 P2D 闭环尚未执行。** 本目录的 [Li2025 源审计](li2025_7d_source_audit.json) 登记了七维信息先验；[MJ1 迁移审计](joule_mj1_7d_transfer_audit.json) 记录全部缺键、文献参考值和未决状态。后者是审查报告，不是可运行参数配置。

## 原始依据与 cell 1 输入

- Joule 论文 PDF `data/LG_MJ1/1-s2.0-S2542435126000279-mmc3.pdf` 的 SHA-256 为 `920b86c8bbac7e2ec2945a2ca007f9c4836619e557877d7df687c6f562bf1bcd`。Table S19（PDF 第57页）定义 M＝0.5C→3.8 V、D＝2C→3.9 V、H＝2C→4.0 V 的首段充电；Methods（第12页）给出共同的 CV1 截止 0.1C、CC2 0.5C→4.2 V、CV2 截止 0.05C，以及 1C→2.5 V、CV 截止 0.1C 的放电；Table S1（第44–46页）给出 cell 1 的 DMMMM。代码入口为 [`joule_mj1_protocol.py`](../../src/degradation/joule_mj1_protocol.py)，`cell_1_stage_list(start_cycle=101)` 返回后400圈四段 M。图 S13 和 Methods 中的 RPT 脉冲/静置另由 `rpt_mode_list()` 表示，不插入日常循环的未知静置。
- [`joule_mj1_11d_input.py`](../../src/degradation/joule_mj1_11d_input.py) 读取 cell 1 / 100圈的1000个联合11D posterior draws，核验训练 manifest、结果 SHA、源 Q–V SHA、参数顺序和联合物理域。它们是100圈有效快照，不是 fresh 或老化内部状态。
- [`joule_mj1_ageing_observation.py`](../../src/degradation/joule_mj1_ageing_observation.py) 从已核验的 raw Retention.csv 读取 1–500 圈逐圈容量，从 Retention_RPT.csv 读取 fresh 与100–500圈 RPT 容量；两组容量基线不同，保持分列。电阻从六份原始 relaxation CSV 按[来源清单](../../data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json)逐文件验 SHA 后提取，每个 RPT 保留两种准备倍率×17个名义 SOC 点。`load_cell_1_7d_candidate_observations()` 对齐100圈条件起点及101–500圈容量/电阻，并显式标注LLI/LAM缺测；它不定义likelihood。原论文说明施加了2C/10s脉冲，官方 v1.0.4 `Process.DCIR_Data` 使用0.1C模式第300/301行、0.5C模式第900/901行压差除以7 A；这六份文件的0.5C平均值与旧 cleaned `Resistance_mean` 四舍五入相符（最大差4.96×10⁻⁷ Ω）。旧 cleaned 的时间/电流仍是合成字段，不能据此证明脉冲采样时刻或实际SOC。500圈文件没有SOC辅助表，故所有17点仅标名义目标SOC。可读源没有完整逐循环 I(t)、日历时间或可靠的 LLI/LAM 真值。

## Li2025 固定值的适用边界

[Li et al. (2025)](https://doi.org/10.1038/s41467-025-57968-3) 的补充材料 [Tables 6、8、9 与 Note 9](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-57968-3/MediaObjects/41467_2025_57968_MOESM1_ESM.pdf) 和 [Zenodo 参考脚本](https://zenodo.org/records/14995785) 是本审计的原始来源。脚本包 SHA-256 `b97ec00f...`、补充 PDF SHA-256 `a9442673...` 均与既有源审计一致。

| 来源 | 可作为显式迁移假设的参考项 | 不能直接当作 MJ1/100圈初态的项 |
| --- | --- | --- |
| Table 8 | `z_SEI=2`、锂间隙参考浓度 15 mol/m³、SEI 电阻率 2×10⁵ Ω·m、镀锂转移系数 0.65、Li 金属摩尔体积 1.3×10⁻⁵ m³/mol；储液区初始量需另建状态 | M50 的初始内/外 SEI 各 1.23625×10⁻⁸ m、初始镀锂浓度 0、初始电解液 1000 mol/m³及 EC 4541 mol/m³ |
| Table 9 | LAM 指数 2、Paris 定律 `b=1.12`/`m=2.2`、临界应力正/负极 375/60 MPa；裂纹密度 3.18×10¹⁵ m⁻²仅为参考 | M50 fresh 裂纹长度 2×10⁻⁸ m、宽度 1.5×10⁻⁸ m，不能代表 cell 1 的100圈状态 |
| Table 6 | 正/负极 Poisson 比 0.2/0.3、Young 模量 375/15 GPa、颗粒偏摩尔体积 1.25×10⁻⁵/3.1×10⁻⁶ m³/mol可作为待审查假设 | M50 的5 Ah 几何、OCP、初态、孔隙率和容量不能覆盖固定 MJ1 参数化 |

Li2025 在 M50 上以 `5−4.865=0.135 Ah` 容量差推导初始 SEI 与负极孔隙率（Note 9）；cell 1 的100圈11D `R_f` 在快照模型中通过固定5 nm映射为膜电阻率。这两种定义不能直接相加或互换。

在 PyBaMM 26.4.3 下，启用当前 SEI、镀锂、LAM、裂纹等选项的 DFN 需82个参数名。把 MJ1 11D 底座经 PyBaMM 别名规范化后仍缺33个，清单见迁移审计 JSON。七维 prior 仅提供其中部分速率/体积，不能补足 `Dead lithium decay rate`、镀锂/剥离交换电流函数、正负极体积变化函数等。Zenodo 脚本的 readme 指向 `OKane2023` 基参数集，但该文件不在脚本包内，当前 `pp`/PyBaMM 26.4.3 也无该命名集。将标准 `OKane2022` 替换进去会成为新的模型假设。

逐项核对 `model.parameters` 还发现关键断点：当前7D prior 中的 `dead_lithium_decay_constant` 和 `plating_rate_constant` 目标键没有直接出现在启用选项的 DFN 参数集合里。PyBaMM要求的是 `Dead lithium decay rate [s-1]` 以及镀锂/剥离交换电流密度函数；仅把这两个标量写入 `ParameterValues` 不代表它们影响求解。迁移时必须给出来源合格的函数映射，并用参数扰动验证输出确实响应。

**干涸模型还缺独立实现。** 源 `Fun_NC.py::Cal_new_con_Update` 在每批循环后按 SEI 消耗、孔隙变化和储液区混合更新电解液总体积、浓度与有效几何；PyBaMM 的 `SEI porosity change` 选项只覆盖其中一部分。移植前须复核体积、EC/锂物质的量守恒，以及数值失败时的状态续接。源脚本采用 `thermal=lumped`、`current sigmoid` OCP，而本项目冻结 MJ1 OCP/几何和25°C条件；这些差异必须显式处理。

## 小批实施门

1. **冻结来源与初态方案。** 对33个缺键逐项决定“保留 MJ1 / 文献迁移假设 / 待测”，登记 PyBaMM 版本；给100圈的 SEI、镀锂、裂纹、电解液储液区状态明确先验及条件化规则。不得将未知状态置零，也不得把 M50 fresh 初态称作 MJ1 的100圈状态。
2. **补全组件。** 实现 PyBaMM 所需函数和储液区干涸续接，加入锂/EC/体积守恒、非负状态、温度与事件终止的回归；完成后先做参数 key 处理与单步数值检查。当前 [`build_li2025_7d_dfn`](../../src/degradation/li2025_7d_parameters.py) 会在缺键时中止。
3. **有限数值 pilot（提案，尚未授权）。** 以 cell 1 / 100圈的一个已记录11D posterior draw 和两个7D prior 内点为候选，先在 `CPUcompute` 各运行1个协议 M 循环；只验求解终止、状态续接、守恒与资源占用。通过后再拟定十循环扩展与完整400循环/多候选预算。历史 M50 作业耗时不能直接当作 MJ1 成本。
4. **识别与闭环分开。** 按用户选择，以逐圈1C容量与上述源定义的2C脉冲电阻作为候选识别通道；在模型中执行相同准备倍率、名义SOC和2C脉冲/取点定义后，才能计算 R 残差。不可把17点均值直接同模型单个SOC的R比较。100–500圈 RPT 容量与0.1C Q–V 可用于同电芯 posterior predictive 检查；训练/检查点划分、容量与电阻误差尺度及 mask 仍待确认。Li2025 指出容量与电阻可由多种机理组合共同解释，因此即使形成7D条件 posterior，也不能据拟合验收机理唯一性。LLI/LAM 缺测，保持 mask 关闭。

本提案不授权 Slurm、重训或发布7D posterior。`Issue #15` 应保持开放，直到模型、观测、数值对照及真实 P2D 回验满足其验收标准。
