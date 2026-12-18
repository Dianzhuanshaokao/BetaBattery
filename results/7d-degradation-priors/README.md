# Joule MJ1 7D 来源检查与条件化试运行提案

**状态：Li2025 文献参考值、MJ1 33 个缺键的逐项迁移候选和 cell 1 / RPT100 初态候选已登记；7D 识别尚未执行。** 本目录的 [Li2025 源检查](li2025_7d_source_audit.json) 登记了七维信息先验；[MJ1 迁移检查](joule_mj1_7d_transfer_audit.json) 是当前逐键来源类型、可迁移性、PyBaMM 函数映射和状态拒绝规则的完整机器可读规则，不是可运行参数配置。

## 原始依据与 cell 1 输入

- Joule 论文 PDF `data/LG_MJ1/1-s2.0-S2542435126000279-mmc3.pdf` 的 SHA-256 为 `920b86c8bbac7e2ec2945a2ca007f9c4836619e557877d7df687c6f562bf1bcd`。Table S19（PDF 第57页）定义 M＝0.5C→3.8 V、D＝2C→3.9 V、H＝2C→4.0 V 的首段充电；Methods（第12页）给出共同的 CV1 截止 0.1C、CC2 0.5C→4.2 V、CV2 截止 0.05C，以及 1C→2.5 V、CV 截止 0.1C 的放电；Table S1（第44–46页）给出 cell 1 的 DMMMM。代码入口为 [`joule_mj1_protocol.py`](../../src/degradation/joule_mj1_protocol.py)，`cell_1_stage_list(start_cycle=101)` 返回后400圈四段 M。图 S13 和 Methods 中的 RPT 脉冲/静置另由 `rpt_mode_list()` 表示，不插入日常循环的未知静置。
- [`joule_mj1_11d_input.py`](../../src/degradation/joule_mj1_11d_input.py) 读取 cell 1 / 100圈的1000个联合11D posterior draws，核验训练 manifest、结果 SHA、源 Q–V SHA、参数顺序和联合物理域。它们是100圈有效快照，不是 fresh 或老化内部状态。
- [`joule_mj1_ageing_observation.py`](../../src/degradation/joule_mj1_ageing_observation.py) 从已核验的 raw `Retention.csv` 读取1–500圈逐圈容量，从 `Retention_RPT.csv` 读取fresh与100–500圈RPT容量；两组容量基线不同，保持分列。六个检查点的原始压差仍保留，但官方 `DCIR_Extractor.py` 只产出RPT100–400（data path i=1..4）的正式电阻序列。cell 1 的100–400圈 `SOC_Data` 辅助表经官方0.019344 Ah脉冲修正后提供实际SOC，候选电阻张量是4×2×17；例如RPT100的0.5C准备模式首点实际SOC为37.56%，名义标签为40%。因此模型比较必须对齐实际SOC，不能把17点均值当作单SOC。RPT500没有SOC辅助表且不在官方DCIR提取覆盖内；原始ΔV/7 A仅供探索图，不进入似然。源文件时间戳仍不能证明电压样本的精确经过时间。`load_cell_1_7d_candidate_observations()` 返回100圈条件起点及后续容量和合格的100–400圈电阻观测，不定义likelihood；LLI/LAM仍缺测。

## Li2025 固定值的适用边界

[Li et al. (2025)](https://doi.org/10.1038/s41467-025-57968-3) 的补充材料 [Tables 6、8、9 与 Note 9](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-57968-3/MediaObjects/41467_2025_57968_MOESM1_ESM.pdf) 和 [Zenodo 参考脚本](https://zenodo.org/records/14995785) 是本检查的原始来源。脚本包 SHA-256 `b97ec00f...`、补充 PDF SHA-256 `a9442673...` 均与既有源检查一致。

| 来源 | 可作为显式迁移假设的参考项 | 不能直接当作 MJ1/100圈初态的项 |
| --- | --- | --- |
| Table 8 | `z_SEI=2`、锂间隙参考浓度 15 mol/m³、SEI 电阻率 2×10⁵ Ω·m、镀锂转移系数 0.65、Li 金属摩尔体积 1.3×10⁻⁵ m³/mol；储液区初始量需另建状态 | M50 的初始内/外 SEI 各 1.23625×10⁻⁸ m、初始镀锂浓度 0、初始电解液 1000 mol/m³及 EC 4541 mol/m³ |
| Table 9 | LAM 指数 2、Paris 定律 `b=1.12`/`m=2.2`、临界应力正/负极 375/60 MPa；裂纹密度 3.18×10¹⁵ m⁻²仅为参考 | M50 fresh 裂纹长度 2×10⁻⁸ m、宽度 1.5×10⁻⁸ m，不能代表 cell 1 的100圈状态 |
| Table 6 | 正/负极 Poisson 比 0.2/0.3、Young 模量 375/15 GPa、颗粒偏摩尔体积 1.25×10⁻⁵/3.1×10⁻⁶ m³/mol可作为待审查假设 | M50 的5 Ah 几何、OCP、初态、孔隙率和容量不能覆盖固定 MJ1 参数化 |

Li2025 在 M50 上以 `5−4.865=0.135 Ah` 容量差推导初始 SEI 与负极孔隙率（Note 9）；cell 1 的100圈11D `R_f` 在快照模型中通过固定5 nm映射为膜电阻率。这两种定义不能直接相加或互换。

本地 `pp` 环境的 PyBaMM package metadata 确认为26.4.3；该环境含[版本化 `OKane2022.py` 源码](https://github.com/pybamm-team/PyBaMM/blob/00f622f09e0ce77c8fddab8a5d32026fc1b35a03/packages/pybamm/src/pybamm/input/parameters/lithium_ion/OKane2022.py)，不含 `OKane2023.py`。该参数集明确以LG M50论文拟合参数为背景，不声称是真值。迁移检查保留已生成的DFN键清点：82个参数名中，规范化后的MJ1 11D底座有63个、缺33个；逐项映射见迁移JSON。现有MJ1底座另有已存在键冲突：SEI内/外偏摩尔体积为0.1 m³/mol、Li/SEI摩尔比为0.1，以及2.5+2.5 nm初始SEI；均不能不加审查地带入7D。`R_f/5 nm`是11D有效膜阻抗映射，并非cycle-100厚度测量。

[`li2025_7d_parameters.py`](../../src/degradation/li2025_7d_parameters.py) 编码了3个按PyBaMM26.4.3 `OKane2022.py` 公式建立的函数桥：死锂衰减 `γ=γ₀·L_SEI,0/L_SEI`、镀锂交换电流 `F·k_Li·c_e`、剥离交换电流 `F·k_Li·c_Li`。这是将M50机制公式迁移为MJ1候选的明确假设；下文登记的条件技术运行不能替代完整Li2025等价或MJ1可辨识性验收。7D负极裂纹率已在25°C将prior参数包装成显式温度函数，prior未登记裂纹活化能，不额外构造Arrhenius斜率。

[桥接组件检查](li2025_7d_parameter_bridge_audit.json)补齐上述函数的正式验证：旧fixture未同步严格函数键/SEI参考，原文件9项通过、2项失败；修正fixture并补变量独立变化后18项通过。三个桥接与本机PyBaMM26.4.3 `OKane2022.py`的符号表达式ID相同；独立改变L、L₀、γ₀和k的检查保留原注册prior。该证据限定于公式/接口，不能称Li2025完整DFN或MJ1模型已验收，未新增求解、运行额度或训练。

逐项矩阵按源类型区分了：Table 3的7D拟合参数先验、Tables 6/9的力学/材料参考值、Table 8的SEI/镀锂机理常数、参数函数、BOL初始条件和cycle-100潜状态。Li2025主文说明M50T与MJ1广义上均为SiOx-doped graphite / NMC811，故不能仅凭负极化学组成不同而拒绝Table 6/9迁移；仍需核对源脚本的复合负极实现、有效参数含义和MJ1 SiOx比例。已检查的PyBaMM 26.4.3 `OKane2022.py` 使用graphite-specific体积变化函数，这说明的是现有函数近似的边界，不证明它与Li2025脚本或MJ1电芯完全不匹配。正极体积变化也必须以显式stoichiometry函数映射，不是缺键时填一个表值即可。

**干涸模型还缺独立实现。** 已重新下载并按登记SHA `b97ec00f…` 校验官方Zenodo脚本包，逐行核对 `Fun_NC.py::Cal_new_con_Update`（277–455行）。其外部更新将SEI与裂纹面SEI的LLI之和用于EC消耗体积，却在补液分支的EC物质的量公式中只减平面SEI的LLI；源代码还明示SEI体积增量与孔隙体积减少的差额 `Test_V` 应为零但实际不是零。该函数会以干涸比例改写 `Electrode width [m]`，与本项目已确认不变的 MJ1物理几何规则冲突。移植时必须把有效润湿比例与物理宽度分开，明确EC/Li/体积守恒方程并报告 `Test_V`；不能逐行复制源函数后宣称守恒或完整五机理等价。PyBaMM 的 `SEI porosity change` 选项也只覆盖其中一部分。精确源式与冲突登记在迁移JSON。

## Cell 1 / RPT100 初态候选

RPT100的11D联合posterior draw锚定有效电化学参数和`theta_n/theta_p`，不提供SEI、死锂、镀锂、裂纹或储液区真值。最小snapshot候选可从一个已核验的cell-1 RPT100 11D draw和一个7D prior点开始；对SEI总厚度暂以`L_eff=R_f/ρ_SEI`、`ρ_SEI=2×10⁵ Ω·m`生成一个明确的等效状态假设，内外层以`α`分配，`α=0.5`仅作M50参考种子并应作为状态变量剖面。该转换假设全部`R_f`来自SEI，不能称厚度测量。

裂纹SEI必须独立剖面；镀锂与死锂保持两个非负潜状态并通过物质守恒方程耦合；Table 9的初始裂纹长/宽/密度只可作为M50参考分支的BOL种子，不能直接作为RPT100状态。储液区需显式保存体积、Li量和EC量，浓度从量/体积计算。Table 8的M50储液浓度、M50初始镀锂为零、以及Table 9裂纹初值均不得复制成MJ1 cycle-100状态。备选历史路径是从cycle 1按cell 1名义D协议传播到100圈，并分支模拟RPT准备；这仍是带假设的敏感性burn-in，不是测得的逐秒历史。

候选被拒绝的条件包括：非有限/负状态或孔隙率；Li、EC、总电解液体积账不守恒；状态剖面无界、只在边界取得最优或被现有通道无法区分；需假设未记录的rest/time、把M50起点当作100圈真值、把RPT500电阻纳入SOC对齐似然，或不说明地把graphite-only膨胀近似当作已验证的MJ1复合负极律。M50T与MJ1的广义材料相似性允许保留明确的转移假设；是否能接受要看源函数、材料比例和响应检查。完整候选、函数映射和逐项拒绝条件见JSON中的`missing_parameter_transfer_matrix`与`cell_1_rpt100_state_initialization_proposal`。目前仍无数值RPT100潜状态、似然或7D posterior。

## 小批实施门

1. **固定来源与初态方案。** 对33个缺键逐项决定“保留 MJ1 / 文献迁移假设 / 待测”，登记 PyBaMM 版本；给100圈的 SEI、镀锂、裂纹、电解液储液区状态明确先验及条件化规则。不得将未知状态置零，也不得把 M50 fresh 初态称作 MJ1 的100圈状态。
2. **补全组件。** 实现 PyBaMM 所需函数和储液区干涸续接，加入锂/EC/体积守恒、非负状态、温度与事件终止的回归；完成后先做参数 key 处理与单步数值检查。当前 [`build_li2025_7d_dfn`](../../src/degradation/li2025_7d_parameters.py) 会在缺键时中止。
3. **有限数值 pilot（提案，尚未获批准）。** 以 cell 1 / 100圈的一个已记录11D posterior draw 和两个7D prior 内点为候选，先在 `CPUcompute` 各运行1个协议 M 循环；只验求解终止、状态续接、守恒与资源占用。通过后再拟定十循环扩展与完整400循环/多候选运行额度。历史 M50 作业耗时不能直接当作 MJ1 成本。
4. **识别与闭环分开。** 候选通道是逐圈容量、100–500圈RPT容量和仅RPT100–400实际SOC对齐的2C脉冲电阻。模型侧事件/取点规则已有实现，但尚无实际DFN执行；源电压样点elapsed-time未核实，likelihood也未定义。训练/检查点划分及误差尺度仍未定义。容量和电阻可由多种机理组合共同解释；即使以后形成条件posterior，也不能据拟合验收机理唯一性。LLI/LAM缺测，保持mask关闭。

本提案不允许 Slurm、重训或发布7D posterior。`Issue #15` 应保持开放，直到模型、观测、数值对照及真实 P2D 回验满足其验收标准。

## cell 1 单候选求解可行性

用户后续要求继续打通7D仿真闭环；已在[独立结果目录](cell_1_pilot/README.md)登记有界CPUcompute可行性种子和后续逐圈诊断。`configs/joule_mj1_7d_pilot.json`明确指定RPT100联合11D draw、7D prior众数和逐字段来源标记的100圈潜在状态；它不是测得初态或7D posterior。`joule_mj1_7d_fixed_parameters.py`补齐当前DFN候选参数键，`joule_mj1_7d_forward.py`执行RPT100名义0.1C放电与逐圈M协议，`joule_mj1_dryout.py`提供独立保守储液账但尚未反馈进DFN。经数值尺度诊断，38624–38630的未投影RPT100/M101–M111保存轨迹均完成命名事件并通过`−1e−12 mol/m³`局部状态检查；38629单作业执行五圈，38630从批次末态跨作业恢复，精简检查点保持在约7–8MiB。各作业来源、原始SHA、失败和数值证据见结果子目录。十一圈事件与状态检查通过仍不代表完整五机理、101–500圈、RPT电阻或7D参数识别完成。

38631进一步用M111同一状态做三案M112模型形式探针：原DFN、润湿比例1和假设RPT100比例的实验性传输模型都完成六事件/局部状态检查。新模型分开结构与液相孔体积，后两案相对原模型容量差约`−1.27e−9`/`−4.83e−6 Ah`。RPT100比例未传播到M111，且有效反应面积、EC动力学尚未耦合，因此仍不能称外部干涸闭环。

后续[七维参数响应目录](cell_1_parameter_response/README.md)登记38666的固定8次、无补抽单坐标RPT100→M101检查；[干涸传输反馈目录](cell_1_dryout_transport_feedback/README.md)登记38667/38668的RPT100→M101→M102圈间Li/EC/液量账及润湿输入。两者均未使用真实电阻似然或产生7D posterior；干涸分支尚无反应面积和EC直接动力学反馈。

## 反应面积与模型侧脉冲补齐

[M112四案探针](cell_1_pilot/m112_reaction_area_probe/README.md)38672已核验面积反馈的数值响应与保存轨迹状态检查；[Li/EC/液量和面积圈间链](cell_1_dryout_reaction_area_feedback/README.md)38688/38689完成M101/M102及独立相对锂池检查。固定MJ1几何、7D prior与11D条件输入沿用原规则，EC只经液量与润湿比例间接反馈。容量定义SOC假设下的[模型脉冲探针](cell_1_pulse_probe/README.md)用于补齐数值接口；源准备状态、样点时间与相同定义R似然仍需解决，当前没有7D posterior。

[EC作用范围核对](ec_feedback_scope_audit.json)核验了[官方Li2025脚本](https://zenodo.org/records/14995785)与当前PyBaMM方程：选定间隙扩散限速SEI没有EC浓度直接速率项，因此不以新增EC反应限速机理作为完成检查。干涸的实际剩余缺口是固定几何下可达活性物质量与干燥非活性固相锂的守恒交换；传输/面积反馈尚不覆盖这一作用。

状态交接修复逐次保留运行源码：38690的`joule_mj1_7d_continue.py`可从`e746d4a`恢复，38692对应`2da7bb5`、38693对应`60e5ebb`、38694对应`54d5fe8`；这些恢复点均与各自manifest登记SHA核对一致。旧报告不随源码修复改写为成功。

[可达域与固液库存组件](cell_1_wetted_domain/README.md)提供固定物理几何下的单一面积比例、六类固相干燥增量池及液相总量映射。RPT100首边界初态表达式核对已完成；[38697集成](cell_1_wetted_domain/coupled_cycles/README.md)完成M101六事件/局部状态检查但拒绝锂量边界。损失输出面积定义修正后47项组件检查通过，[38698回归](cell_1_wetted_domain/loss_output_regression/README.md)已通过两圈各6/6事件、局部状态、逐批库存检查与精简检查点重载，累计Li残差+3.30e−9 mol；仅为单候选两圈技术证据，不能替代7D后验或长期验收。

可复用`run_coupled_m_cycle`已由两圈CLI与参数响应共用；59项组件检查和38698实际状态的[无求解回放](cell_1_wetted_domain/loss_output_regression/response_api_replay.json)通过。新的`configs/joule_mj1_7d_coupled_response.json`拟执行固定8候选各一次RPT100及两个M循环，范围独立于历史运行额度，当前拒绝未批准执行。原38666的无外部耦合响应不能冒充此最终耦合模型的结果。

独立审阅后已封闭38666旧purpose的重复执行，追加执行异常非零退出与拒绝状态去续接对象保护；当前相关检查63项通过。前述59项及回放是各自执行时的历史验证范围，不新增模拟运行额度。

[已接受记录的观测轴适配](cell_1_wetted_domain/loss_output_regression/prediction_alignment_audit.json)已接入原CLI与响应，缺项保持None/mask，默认全覆盖门保持；RPT100锚点与未来验证计数分离。当前只有未来容量2/400、未来RPT0/4、未来脉冲R0/102（全源轴0/136），120项相关组件检查不替代剩余前向/识别范围。

[38703最终耦合响应](cell_1_wetted_domain/parameter_response/README.md)已全8候选最终状态，8 RPT＋15 M、7候选原两圈检查通过，负极LAM M101余额超门拒绝。空间平均检查在本机26.4.3复现与[上游5810](https://github.com/pybamm-team/PyBaMM/issues/5810)/[5813修复](https://github.com/pybamm-team/PyBaMM/pull/5813)一致的库存/LAM平均问题；原检查结果保持历史状态。项目内作用域修复与135项组件检查已完成，随后获批的独立双候选回归结果见下，运行额度不复用。

[38704独立空间平均回归](cell_1_wetted_domain/spatial_average_regression/README.md)已完成2候选/2 RPT/4 M，均通过原检查，反应Li余额约1e−12 mol，源/输入/安装文件及28事件140数组核验通过。旧38703数据保留，未自动重跑其余候选；该短协议受控证据不能代替长期/7D后验。

[源脉冲采样与SOC检查](cell_1_pulse_probe/README.md#源电阻样点与soc标签检查)核实官方DCIR/松弛函数共用边界索引，六份CSV时间列为拼接布局；电压回弹和论文10秒DCIR说明支持脉冲结束边界解释，但精确取样时刻/电流切换先后仍无事件日志。官方函数重放与136个R、136个SOC固定值逐元素一致；SOC属于容量累计归一化标签，不能代替准备状态重建。该证据不自动批准10秒端点R似然或新计算。

[后续观测规则检查](cell_1_pulse_probe/observation_contract_audit.json)用已接受M101–152记录无求解重组，核实未来轴为400容量/4 RPT容量/102 R，完整R源轴136含RPT100锚点34；历史文字中未来 R 总数136更正为102，原summary/数值不改。论文fresh电压参考点与官方SOC消费函数不支持把老化RPT实测充入量当作已知控制设定值；是否采用条件重放须独立科学规则，不据来源追溯自动替换当前准备假设。

耦合响应入口已补接受检查后的精简检查点保存及逐圈summary发布，[已有原生状态回放](cell_1_wetted_domain/loss_output_regression/README.md#响应检查点保存与重载)核实SHA、数组、状态缓存及拒绝覆盖。该产物保存能力不等于完整restart入口；38704旧结果没有原生末态，无法直接推进M103，运行额度也不复用。

[首个长M区间38705](cell_1_wetted_domain/bounded_trajectory/README.md)已停止于M152 CC2求解失败：实际1 RPT/52 M、M101–151共51圈接受，运行额度已用完，47次未用M不可复用；1550个轨迹数组与51个原生检查点SHA已核查，最大逐圈Li余额约8e−13 mol。接受前缀回放仅提供51/400未来容量，未完成99圈、未来RPT或7D后验；原失败不改写。

[M152受控诊断38708](cell_1_wetted_domain/cycle_diagnostic/README.md)已完成2 M/0RPT、两个case均接受，运行额度已用完；原设置5也完成，未复现旧故障，10不是已证实的必要修复。原设置的描述性接受链到M152、未来容量52/400，未来RPT/R缺失；不升级为7D后验或完整闭环。

[共享接受态消费检查](cell_1_wetted_domain/cycle_diagnostic/checkpoint_consumer_audit.json)以新读取器从真实M151/M152文件重建原生态与待映射边界，保持源文件/186维数组不变，未新求解。读取器已用于固定M152诊断，33项相关替身检查通过；该能力不允许新执行，也不证明后续RPT准备或全区间续跑。

[M153–199独立续接提案](cell_1_wetted_domain/continued_trajectory/README.md)已交付入口、13项替身回归及真实来源准备检查，运行规则仍未批准。只拟从原设置M152接受态推进最多47M/0RPT，失败即停，到199止；不复用历史未用次数，不把入口验证当作数值完成或7D识别。

该续接现已获用户明确批准并单次提交38945，批准提交bcfc487；32源/11输入/4安装backend的清单在提交前写入核验。首查RUNNING/c11/4CPU，不代表已完成47圈，运行依赖保持不变，Luna负责仅查询；未重提或复用旧的运行额度。

[38945最终状态检查](cell_1_wetted_domain/continued_trajectory/trajectory_audit.json)确认47M/0RPT全部接受/保存，44分52秒；282步/1410数组、47native SHA与跨圈交接及最后186维状态消费通过。最大逐圈Li余额6.48e−13 mol，99圈技术链累计−4.42e−11 mol；未来容量99/400，未来RPT0/4、R0/102。运行额度已用完、未M200/重试，初始I/O等待和告警不改写为故障。该技术链未包含完整RPT100的0.5C段，不升级为源生命周期或7D posterior。

[Fresh电压代理与完整名义RPT](cell_1_pulse_probe/README.md#名义rptfresh电压代理与两mode完成检查)的方法/代码开发已获确认，144步两mode计划、逐批耦合、SOC响应、单批checkpoint和M完成检查已有组件实现；100圈从原11D有效放电起点执行剩余74步。[独立pilot39065](cell_1_wetted_domain/nominal_rpt_pilot/README.md)已FAILED/1，73:06：0.1C两步接受，首个0.5C批次跨segment时间顺序ValueError、未记录确切活动步，M0；运行额度已用完，未用次数不可复用。最终状态检查保留源/轨迹/状态与锚点描述性容量比较，不构成完整RPT或7D posterior通过。

[38694脉冲回归最终状态](cell_1_pulse_whole_cell_handoff/README.md#最终状态与运行额度)为24h TIMEOUT，无summary/轨迹；0.1C/0.5C实际模式与停止阶段均不可定位，没有模型R结果。运行额度用完、不自动重提。最终状态后已集成forward原始SolverError捕获9f64827（22项组件/替身检查），未改变本次历史结论。

- [Fixed-condition cell-1 7D candidate production](joule_mj1_7d_simulation/README.md): experimental eight-case forward pilot; independent execution approved and uniquely submitted as40196; no posterior training.

- [7D conditional working-error component check](joule_mj1_7d_working_error_audit.json): fixed covariance/sampler preparation at commit `c6c22a4`; three Gaussian discrepancy scenarios, not calibrated sensor noise.

- [7D network and inference-interface check](joule_mj1_7d_network_audit.json): approved nominal-R working proxy, fixed whitening, three CPU-built NSF networks and a checked single-scenario wrapper; no trained weights, training or real posterior execution.

- [7D候选级固定、trainer与工件接口检查](joule_mj1_7d_trainer_audit.json)：固定已批准误差/NSF定义，47项相关检查及最终真实NSF CPU权重往返通过；真实训练、物理新求解和后验抽样为0，数据使用/数值配方/执行运行额度保持待批准。

- [cell 1 7D 候选前向批次](../joule_mj1_7d_candidate_campaign/README.md)：pilot 40519（回调规则缺陷，失败）、pilot 40542（candidate 8 完成 500 圈）与正式阵列 40543（candidate 8–47）已登记；正式阵列 28 完成 / 12 失败，失败在各 M 圈 `CC2` 或 RPT 准备步报 `IDA_ERR_FAIL`/`IDA_CONV_FAIL`。含作业元数据、逐候选已接受进度、日志映射与解读边界；无参数真值、无似然，不进入 7D posterior。

- [7D 辨识 GP/MCMC 运行 40697](../joule_mj1_7d_identification/40697/README.md)：19 维固定摘要（SHA `45b1aea6…`）上的真实 cell-1 反演；GP 验证 RMSE/基线 0.441，MCMC 2,560 样本，后验均值/分位数已登记。`parameter_truth_available=false`；SEI 两维后验明显收窄（sd 比 0.10/0.32），dead-Li/plating/LAM 两维基本先验主导。后验 P2D 对比见 [任务 40697 前向索引](../joule_mj1_7d_posterior_forward/40697/README.md)。单 RPT 版本 40811（RPT400 + 逐圈容量历史，11 维子集）见[单 RPT 索引](../joule_mj1_7d_identification_single_rpt/40811/README.md)：GP 验证 0.396，SEI 两维仍收窄（sd 比 0.15/0.50），LAM/plating 仍先验主导。：3 draw 中 2 个完成，RPT400/500 容量残差 −2.15σ/−2.73σ，后验均值 draw 在 M 循环数值失败；闭环成立但模型低估 RPT 容量衰减；容量/RPT容量、Q–V、ΔV、脉冲电阻与残差图见[可视化索引](../joule_mj1_7d_simulation_comparison/README.md)。
