# configs/ 配置合同目录

## 2026-11-06 退役

删除 `joule_mj1_7d_failure_equations.json`、`joule_mj1_7d_ocp_expression.json`、`joule_mj1_7d_rpt_diagnostic.json`、`joule_mj1_7d_rpt_failure_context.json`、`joule_mj1_7d_rpt_idaklu_failure_context.json`、`joule_mj1_7d_rpt_solver_comparison.json`、`joule_mj1_7d_expression_precision.json`、`joule_mj1_7d_rpt_nonlinear_probe.json`、`joule_mj1_7d_native_error_test.json`、`joule_mj1_7d_rpt_pilot.json`、`joule_mj1_7d_rpt_ocp_probe.json`、`joule_mj1_7d_returned_residual.json`；`joule_mj1_7d_simulation.json` 删除 `rpt_batch_diagnostic`、`candidate_trajectory_verification`、`ic_step_context` 三块。历史结果与索引保留。

`joule_mj1_7d_rpt_diagnostic.json`是已获用户明确批准一次执行的独立单批合同：SHA绑定39065接受的batch0原生状态/终态summary/运行manifest，只推进batch1一次、最多4个计划步骤，0次整场RPT/0M，不重跑0.1C放电，不借旧预算。模型/prior/隐态/solver与库存门保持原定义；仅记录步骤callback及原时间校验抛错时的边界值，不修复时间，不重设NumPy随机状态。39146已终态失败且预算关闭：execution_approved=false并登记budget_consumed，实际仅1批/0整场RPT/0M；REST1捕获重复时间边界，后续两步未尝试、无接受状态。执行时批准合同由775521d保留，失败不重跑；原39065预算同样不可复用。

`joule_mj1_7d_rpt_failure_context.json`为39146后已获用户明确批准一次执行的独立合同，复用同一单批CLI/Slurm，另绑39146终态summary/时间异常SHA与原39065接受态；最多1批4步、0整场RPT/0M，科学字段不变。只有原时间ValueError发生后读取注册调用帧的safe窗口和Solution拼接两侧有界元数据；不修时间或改solver。39147已由用户批准operator_stop并核实CANCELLED，execution_approved=false、budget_consumed已登记；原summary保持取消前快照，不能当作job仍存活或SolverError。执行时合同由d71ab03保留，原三个预算均不可复用；用户另批准IDAKLU方法/代码开发，不授权新求解。


`joule_mj1_7d_identification.json`为路线A的GP/MCMC反演合同：固定19维线性摘要（算子SHA 45b1aea6…）、GP与有界Metropolis设置、冻结数据集与训练配置路径；默认execution_approved=false，真实执行须独立具名授权。`joule_mj1_7d_series_resistance.json`登记观察级串联电阻12.85 mΩ（RPT100–400/0.1C/0.5C/17SOC共238点的source−model中位偏移，p10–p90 11.5–13.9，最大残差2.34 mΩ）：只用于绝对脉冲电阻比较，精确抵消于target−reference差分，不改488D摘要、冻结数据集或7D后验；不是DFN参数或7D后验维度，scientific_acceptance=false。

## 名义RPT方法与独立验证预算

`joule_mj1_7d_native_error_test.json`为获批开发的隔离原生观测构建合同，固定三仓源commit、patch、工具和MKL GNU LP64候选库SHA。39276/39283/39289预算均关闭，当前39302及全部历史预算均关闭，build_approved=false；39289三阶段编译/链接及真实LAPACK检查完成，唯一导入检查失败且原子进程退出码未知，扩展未验收。入口保留真实链接检查、单次导入及退出码，输出按作业号隔离，不替换pp或宣称旧wheel等价。import_diagnostic子块的39295已SIGSEGV（−11）失败关闭，approved=false并登记独立budget_consumed；实际一次依赖检查/一次导入、0配置/编译/安装/DFN/IDASolve/IC/训练，原build预算保持关闭。native_backtrace子块的39299在inferior前因GDB8.2空白参数限制FAILED并关闭预算，approved=false；实际GDB1次、inferior/import0，27节点依赖/来源/工具SHA校验完成。接口修正将相同代码bytes改为run-owned脚本路径，不启shell，仍最多一inferior/import、32帧/线程，无continue/attach/重试；旧预算保持关闭。修正后39301已诊断COMPLETED并关闭预算，native_backtrace.approved=false；实际单inferior导入SIGSEGV，采栈成功不放行扩展/DFN。symbol_localization已获一次三阶段隔离构建/单次导入授权（c4/4CPU/4h/no-requeue）：只局部化审计登记12名，其余源码/patch/GNU9/MKL保持；旧39289已迁previous_builds关闭。39302已完成三阶段构建/静态验收/单次导入返回0，12名不再公开、其余33项导出集合及PyInit保留；build_approved=false并登记budget_consumed。原生误差采集及REST1未验收，不授权DFN/IC/训练，仍用同一合同。其他新增执行须独立批准，不复用历史预算。唯一证据见[原生观测入口](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/README.md)。

同一原生观测合同的`rpt_capture`为独立采集预算块，薄继承关闭39262输入并绑定39302私有构建；现有RPT诊断CLI显式模式及一次exec环境准备已交付，145项CLI回归/c4只读SHA预检通过；用户另批准c10单批，39303已FAILED并关闭预算，execution_approved=false，budget_consumed已登记。c10系统C++依赖另绑，pp实际映射在求解前检查；同call原生−4/no_main_state_reject未提供LTE向量，不恢复本次或其他DFN/IDASolve/IC预算。该块不恢复build/import/backtrace或任何历史预算。


原生合同的`nonlinear_diagnostic`子块已获C-only NLS方法/代码开发批准，用户批准的c10联合39310已FAILED并关闭预算，execution_approved=false；它规范化绑定关闭39303的rpt_capture输入，不重置旧预算。只定义一次IDAS隔离构建/静态导出/加载资格后的一次原batch1至多4步，复用Cpp/SuiteSparse/其余私有库，0训练/重试/M/full RPT；resources为本次单独批准的c10/4CPU/24h/no-requeue。编译或数值执行前必须有单独授权，源码/patch/基线C与应用后C SHA统一在本子块登记。

`joule_mj1_7d_rpt_ocp_probe.json`是等价OCP候选的单批积分合同：只读继承关闭的39262输入，新增39264静态合同/报告/终态绑定；区别于静态评价，它从39065接受batch0执行一次batch1（至多四步），包含原IDAKLU一致初值和积分。原36选项及全部物理门保持，常量原式/动态候选作用于参数副本，0baseline重跑/0整场RPT/M，不修状态/时间或重试训练。39265已FAILED并关闭预算，execution_approved=false、budget_consumed已登记，未用步骤不可复用；执行时批准合同由420bf3a保留，旧静态合同保持历史快照，见[唯一探针索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/README.md)。

`joule_mj1_7d_ocp_expression.json`是已关闭39264的历史静态对照合同，绑定同一39262保存y/yp点与原式/等价OCP候选：继承已关闭39263输入链，另外绑定其报告/终态及候选源码/算术证据，不复制旧合同或恢复旧授权。39264已完成并关闭预算，禁止复用；原授权范围为原式/候选各一次四步重建、同点各一次评价，0积分/IC/代数求解/native求解调用/RPT/M，CPUcompute4CPU1h/no-requeue。常量OCP用原式保持原坐标、状态相关用候选；不改默认模型，不修状态/重试/训练。新当前源码漂移与39262历史来源分别核验，见[唯一对照索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/README.md)。

`joule_mj1_7d_returned_residual.json`为39263已关闭的返回态静态残差合同，单次独立静态预算已完成并耗尽；只读继承已关闭39155合同的输入/重建信息，另绑39262配对y/yp和终态及39155比较/终态，不复活旧授权。新量为实际质量矩阵参与的自定义未加权F=[M_d@yp−rhs;g]，不是native IDA加权残差。固定一重建/一点、0积分/代数及IC求解/native调用/RPT/M，4CPU/1h/no-requeue，不改/重排状态或训练；三项固定源码工程差异逐SHA登记，旧用途仍保持原白名单。资格与唯一索引见[返回态残差审计](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_derivative_context/returned_residual_audit/README.md)。

`joule_mj1_7d_rpt_derivative_context.json`为39262已关闭的配对y/yp观测合同，用户批准的单次运行现已失败终态并耗尽预算，复用原单批CLI/Slurm，另绑已关闭39150与39155的证据。区别于历史只保存yp数组元数据的合同：在原SolverError之后记录同一末返回时刻的有界状态/导数，以补后续残差审计的输入缺口；不改算法或求残差。固定同一39065接受态、batch1一次至多四步、原36选项/容差/物理门；每行≤512项，0整场RPT/0M、无修复/重试/训练，CPUcompute/4CPU/24h/no-requeue。execution_approved=false且budget_consumed已登记，末返回y/yp已捕获但不作为物理通过；见[唯一索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_derivative_context/README.md)。旧合同/产物均为冻结历史，不双向维护。

`joule_mj1_7d_expression_precision.json`为39155已关闭的静态表达式比较合同；用户批准的独立CPUcompute/4CPU/1h、no-requeue单次预算已消耗，execution_approved=false且budget_consumed登记；复用原静态CLI/Slurm。区别于已关闭39153只报告Symbol方程值的历史合同：新合同增加39153方程/终态和标量高精度参照SHA链，固定原39150同一行，比较RHS/g及三项变量的Symbol/CasADi表达式；不是更换solver常数或复用旧预算。原物理源保持，仅两项已登记工程差异按reference/current SHA精确核对。0积分/0代数或IC求解/0RPT/0M，不扰动或修复状态，不调用native solver；来源及资格见[唯一输出子目录](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/README.md)。

`joule_mj1_7d_rpt_nonlinear_probe.json`是当前experimental单批探针合同，方法/代码开发已获批准，复用原CLI/Slurm，39154已FAILED并关闭预算，execution_approved=false、budget_consumed已登记；本合同为该单次执行的冻结记录，未用步骤不能复用。与历史默认IDAKLU合同的差异是：直接从SHA绑定的39150 manifest读取36项选项，仅覆盖主积分nonlinear_convergence_coefficient 0.33→0.9；其余35项、IC/root设置、容差/网格和原物理/库存门保持，作用于整批含首CC。另绑定39153静态审计，10个输入在读取原生态前核验；不重跑baseline，不从失败末行续接。0.9无优化/安全资格，实际积分与生产solver变更均须另行确认，见[唯一索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/README.md)。本节已关闭预算的旧诊断合同均为只读历史快照，不与当前合同双向维护。

`joule_mj1_7d_failure_equations.json`是39150保存末返回行的事后方程审计合同，39153已执行并关闭预算，当前execution_approved=false、budget_consumed已登记，原授权由33eef71保留：一次原四步实验重建/一次保存行评价，0积分/0代数求解/0一致初值求解/0RPT/0M，不重试/修状态/训练。七个输入SHA加原50源/33输入/安装backend和版本核验，先于真实构建；状态数/slice/scale/reference不符直接拒绝，不重新排序。RHS不当作ODE残差，代数块Jacobian不当作IDA系统或验收门。拟CPUcompute/4CPU/1h、no-requeue，需独立批准；见[审计索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_equation_audit/README.md)。

`joule_mj1_7d_rpt_idaklu_failure_context.json`复用同一CLI/Slurm，增加绑定39149终态审计与summary，在同一候选/源态/IDAKLU设置下只观察原SolverError之后仍可访问的原生返回字段。capture_idaklu_failure_context必须为true，数值执行只限独立登记的单次用户批准；最多1批4步、0整场RPT/0M，无重试/替补/调参/训练或旧预算复用。39150已FAILED并关闭预算，执行时授权由f48f4bb保留，未用步骤不可复用。该合同不允许on_failure=warn、发布失败Solution或状态修正，失败摘要不是物理接受；来源与字段资格见[诊断索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context/README.md)。

`joule_mj1_7d_rpt_solver_comparison.json`登记已获批准的IDAKLU方法与代码开发及本次独立单批执行授权。复用单批诊断CLI/Slurm，绑定原39065 batch0及39147 operator_stop终态/微小窗口证据；同一候选只提议batch1一次、最多4步、0整场RPT/0M。容差/网格/状态与接受门从SHA绑定原合同读取；新JSON冻结PyBaMM26.4.3/pybammsolvers0.6.0的默认有效options，不传Casadi减步参数。版本或options漂移在反序列化/候选/输出前拒绝；方法批准与非空具名执行授权分开。算法、一致初值与输出采样差异须保留在manifest，不能称为所有数值设置等价。39149已终态失败，execution_approved=false并登记budget_consumed；原批准字节由30f55b2保留，不复用任何旧余额；状态及准备核验见[对照索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/README.md)。

`joule_mj1_rpt_protocol.json`登记已获用户确认的方法/代码开发范围：Fresh首行电压代理、两mode完成门及SOC响应语义；不授权新增求解或训练。`joule_mj1_7d_rpt_pilot.json`为独立数值合同，已获用户明确批准一次执行，SHA绑定原draw942/7D众数/隐态候选、可达域与prior及方法合同；最多一次RPT100条件尾段（20批/74步）和一次M101，原solver/网格/库存门不变，每个RPT批次后做相同边界更新，4CPU/24h。失败停止、不重试/替补，不M102、不RPT200、不训练，不复用历史预算。执行门在输入/backend/输出前，重复输出拒绝，消费入口为`scripts/joule_mj1_7d_rpt_pilot.py`；授权字段登记单次范围，不自动扩展后续运行。

39065现已终态关闭：实际1次协议/2批尝试，batch0接受2步、batch1时间顺序异常，M0；execution_approved=false并登记budget_consumed，余18批/1M不可复用。执行时批准合同由144df58保留；后续诊断必须新合同/预算，不从旧配置或isolated开发副本推断授权。

继承根 `AGENTS.md`。本文件只定义本目录的边界、命名与现行清单；长运行历史、作业结论、验收数值一律写在根 `AGENTS.md` / `README.md` / `results/SBI_0.1C/README.md`，不在此复制。

## 1. 职责与边界

- `configs/` 存放**运行合同**：一次运行需要哪些科学选择、预算、切分、认证门，以及每份产物的绑定哈希。不放数据（`data/`）、不放结果（`results/`）、不放可复用计算（`src/`）。
- 唯一例外是 `cell_specs/`：固定物理模型的同构参数化本身就是代码，因此以 Python 模块形式留在本目录。
- 本目录的文件多为**科学选择**（prior、边界、切分、预算、solver、loss）。按根 §7，改动这些值须用户确认；本轮已确定的 §3/§4 不反复询问。
- 配置只描述"要做什么"，不描述"已经做了什么"。作业号、耗时、节点、验收数值属于证据，写在根双文档与 `results/` 索引里。

## 2. 命名规范

| 适用对象 | 规则 | 例 |
| --- | --- | --- |
| 0.1C SBI 主线 | `sbi_0p1c_<purpose>.json` | `sbi_0p1c_physical_prior.json` |
| 通用 Joule 文件 | `joule_mj1_<purpose>` | `joule_mj1_<purpose>.json` |
| RPT 协议 | `rpt_<name>.json`，`<name>` 是**运行期 key** | `rpt_short.json` |
| 电芯参数化 | `cell_specs/<vendor>_<model>_spec.py`，模块内符号带型号后缀 | `lg_mj1_spec.py` → `get_base_params_mj1` |
| 其它 | ASCII lower_snake_case，`.json` | `rl_lifecycle_config.json` |

禁止：

- 文件名写版本号、`new`/`final`/`latest`/`v2`/`test2`、`_tmp` 或日期/时间戳式运行标识。版本和执行时间进 metadata/Git；重复运行以 Slurm 作业号或稳定语义名区分，文件名、目录名与输出路径组件不得含 `20261007T145440Z` 一类字符串。
- 用两份文件表达同一个合同。同一功能只有一份权威配置和入口；旧入口显式标 legacy，不与新入口双向维护。
- 就地改写已冻结的科学配置。新的科学决定→新文件，旧文件留作历史快照并登记哈希。
- 因"看起来没人用"就删除 `configs/` 下的文件。见 §5 的两条陷阱。

## 3. 现行清单

### 3.1 主线（SBI_0.1C，Joule LG INR18650-MJ1 25 °C）

| 文件 | 角色 | 状态 |
| --- | --- | --- |
| `sbi_0p1c_physical_prior.json` | 11D 物理 prior v1，`--config` 默认值；登记作者来源 SHA 与固定模型 SHA；联合拒绝采样域 | 主线（mainline） |
| `sbi_0p1c_real_split.json` | 冻结 57/12/12 电芯 ID 切分 | 主线（mainline） |
| `sbi_0p1c_simulation.json` | 50,000 数学候选预算、100×500 分片、`seed20261007`/`split_seed20261008`，绑定候选与源码哈希 | 主线（mainline） |
| `sbi_0p1c_training.json` | 训练配方（SNPE/NSF 200D→11D）+ **认证三元组** + `max_evaluation_points` | 主线（mainline） |
| `sbi_0p1c_real_identification.json` | 真实单曲线 11D 反演合同（development/100 圈/cell 1、1,000 抽样、3 次 DFN 正向）+ `approved` 门与 `base_config_sha256` | 主线（mainline） |
| `cell_specs/lg_mj1_spec.py` | 唯一同构参数化；根 §3.1 全部固定量 | 主线（mainline） |
| `mj1_li2025_7d_informative_prior.json` | 7D 退化机理三角先验（根 §4）；由 `src/degradation/li2025_7d_parameters.py` 读取，当前仅支持组件级编码/参数映射，不消费于标定训练 | 主线（mainline） |
| `joule_mj1_7d_pilot.json` | cell 1／RPT100联合11D draw 942、显式100圈机理/储液状态假设、7D prior众数与CPUcompute单候选RPT100→M101求解合同；只检查数值可行性，不是参数识别或寿命预算 | 实验性（experimental） |
| `joule_mj1_7d_plating_seed.json` | 仅改变pilot的100圈镀锂初始浓度为显式0.1 mol/m³，并启用全过程非负状态门；不是MJ1实测初态 | 实验性（experimental） |
| `joule_mj1_7d_solver_scale.json` | 沿用上一候选物理状态，仅改变PyBaMM镀锂变量数值scale及Casadi容差以检查非负性；不修改7D prior或物理参数 | 实验性（experimental） |
| `joule_mj1_7d_solver_precision.json` | 沿用solver_scale物理状态与scale，进一步收紧Casadi容差以核验M101近零镀锂负值是否为数值误差 | 实验性（experimental） |
| `joule_mj1_7d_boundary_precision.json` | 同一物理候选和数值scale，最后一次进一步收紧Casadi容差；若仍未通过非负门，不据求解事件推进M102 | 实验性（experimental） |
| `joule_mj1_7d_plating_scale_0p001.json` / `joule_mj1_7d_plating_scale_0p00001.json` | 保持同一物理候选与solver容差，仅依次设镀锂状态数值scale为0.001/0.00001 mol·m⁻³；文件名中的数值是实际scale，不是版本号；每次结果独立登记 | 实验性（experimental） |
| `joule_mj1_7d_response.json` | 已由38666消耗的固定八候选设计，保留为耦合响应的SHA绑定设计来源；当前CLI拒绝将此旧purpose再次执行，不是posterior预算 | 历史设计（legacy） |
| `joule_mj1_7d_dryout_transport_pilot.json` | SHA绑定RPT100起点、Li2025 EC体积参考、保守1:1 EC/SEI账、`2e−9 mol/1e−11 m³`明示数值门与传输润湿律；只授权当前有界技术pilot，不代表反应面积或EC动力学完成 | 实验性（experimental） |
| `joule_mj1_7d_dryout_reaction_area_pilot.json` | 沿用上一合同的输入、Li/EC账与数值门，同时以统一润湿比例缩放主反应利用度及SEI/镀锂体积源；固定M101/M102各一次尝试，失败不补抽；EC仍只通过液量间接作用 | 实验性（experimental） |
| `joule_mj1_7d_wetted_domain_pilot.json` | 同一RPT100源状态与候选下，M101/M102最多各一次可达域/干燥固相/储液闭环；保留原侧账与数值门，不叠加旧孔隙率/利用度倍率，失败即停止 | 实验性（experimental） |

只有 `sbi_0p1c_training.json` 携带**训练授权门**：`approved`/`training_allowed` 必须为 true 且 `authorization` 是具名人类字符串，`authorization_scope ∈ ("registered_recipe","smoke")`。校验器在任何 torch 代码之前抛错；`smoke` 必须显式给 `--epochs` 且 ≤ `SMOKE_EPOCH_CAP`。授权只允许运行，不代替排期。`sbi_0p1c_real_identification.json` 另有自己的审批字段：`approved` 必须为 true、`training_allowed`/`replace_failed_candidates` 必须为 false、`base_config_sha256` 须与 `sbi_0p1c_physical_prior.json` 相符，且协议/prior/观测**不在本文件复写**——由 `load_config` 与 base 合并，base 是唯一权威。

### 3.2 旧管线配置：随骨架回滚部分重新获得消费者

2026-10-13 的清理先退役了前 Joule 的 src/scripts/slurm/tests，随后又按用户判定（Stage B–F 属尚未实现的开发，保留入口）回滚了 `src/{rl,degradation,control,lifecycle,twin,transition_model,rul_prediction}/`（根 §6.4）。因此下表分两类，**两类都保留、都不删**——§2 的禁令在此完全适用，它们是旧管线的科学选择记录。

| 文件 | 消费者 | 2026-10-13 最终状态 |
| --- | --- | --- |
| `degradation_config.json` | `src/degradation/{simulator,eol_backend,data_factory}.py`（随骨架回滚恢复）；内含 RPT 调度的 `default_rpt_config` | 旧流程仍引用（legacy-but-live；无测试或 Joule 证据） |
| `rl_lifecycle_config.json` | `src/rl/train_agent.py`（随骨架回滚恢复）；其 `constraints` 块曾是 SafetyShield 的活性来源 | 旧流程仍引用（legacy-but-live；无测试） |
| `rpt_short.json` / `rpt_long.json` | `degradation_config.json` 的 `default_rpt_config` 经 `simulator._load_rpt_config` 解析——**源码里零字面量** | legacy-but-live（间接引用，见 §5 陷阱 2） |
| `calibration_spec.json` | 消费者 `src/calibration/{plot_simulation_results,plot_sbi_posterior}.py` 仍删除 | 孤儿配置（orphaned，保留） |
| `rl_config.json` | 消费者 `tests/test_rl.py` 仍删除 | 孤儿配置（orphaned，保留） |
| `route_a_gate2b_eol_6000.json` | 消费者 `scripts/{build_eol_simulation_inventory,submit_eol_matrix,calibrate_eol_capacity}.py` 仍删除 | 孤儿配置（orphaned，保留） |
| `posterior_sampling_config.json` | 产出者 `run_surrogate_calibration.py --export-posterior-config` 已于第 1 轮删除 | 孤儿配置（orphaned，保留，待单独确认） |

`rl_lifecycle_config.json["constraints"]` 与 `src/evaluation/replay.py:DEFAULT_SHIELD_CONFIG` 曾逐字节同值（2026-10-13 核验），`src/evaluation/` 现已整体退役，该比对不再有仓库内一端。若将来重启 Stage E 安全层，须把该文件视作**唯一**存世副本重新审阅，不能假定还有第二份交叉校验。

### 3.2.1 主线配置的消费者（删除后复核）

删除后消费者审计时，主线配置的原有消费者数量为：`sbi_0p1c_physical_prior.json`（19）、`sbi_0p1c_training.json`（8）、`sbi_0p1c_real_split.json`（6）、`sbi_0p1c.json`（5，测试/CLI 显式 `--config`）、`sbi_0p1c_simulation.json`（3）、`sbi_0p1c_real_identification.json`（3）、`sbi_0p1c_closed_loop.json`（3）、`sbi_0p1c_pilot.json`（3）、`sbi_0p1c_physical_pilot.json`（2）、`sbi_0p1c_joint_validation.json`（1）、`mj1_li2025_7d_informative_prior.json`（新增参数模块与组件测试）、`cell_specs/lg_mj1_spec.py`（5）。此处数量记录反映先前 SBI 消费者复核，不是当前全库新计数。

### 3.3 已结束预算（冻结，只读）

以下文件由用户逐次单独批准的作业消耗完毕，被根 `AGENTS.md`、`README.md`、`results/SBI_0.1C/README.md` **按路径引用**，因此不得删除、不得就地改哈希、不得自动重交：

- `sbi_0p1c.json`（作者 box 基线，作业 37206）
- `sbi_0p1c_pilot.json`
- `sbi_0p1c_physical_pilot.json`（作业 37226，32 候选/seed1）
- `sbi_0p1c_region_validation.json`（作业 37254）
- `sbi_0p1c_transport_endpoint.json`（作业 37256）
- `sbi_0p1c_joint_validation.json`（作业 37261）

"已结束"是科学记账：失败不补抽，成功选择效应须显式登记（根 §3.3）。

**2026-10-13 退役后须特别留意**：`sbi_0p1c_region_validation.json` 与 `sbi_0p1c_transport_endpoint.json` 的代码消费者（作业 37254/37256 的入口脚本与测试）已随旧管线删除，**它们在代码里现在是零引用**。这正是 §2 禁令的意义所在——它们的"活性"来自本节的**按路径保护**，不是来自 import 图。消费者审计把它们报成孤儿时不得据此删除；判活要看本节，不看 grep。

### 3.4 本轮删除（2026-10-13）

| 文件 | 删除依据 | 恢复 |
| --- | --- | --- |
| `constraints_config.json` | 与 `rl_lifecycle_config.json["constraints"]` 逐字节相同，无独立消费者 | `git checkout 0caecb1 -- configs/constraints_config.json` |
| `experiment_plan_config.json` | `mvp-closed-loop-v1`（Oxford Kokam 计划），全仓库零引用 | 同上 |
| `state_schema.json` | `schema_version 2.0.0`，全仓库零引用 | 同上 |
| `cell_specs/oxford_kokam_spec.py` | 用户确认过时；仅被 `cell_specs/__init__.py` 导入，符号零外部消费者 | `git checkout ba4cd803714a5fb4e6b397f313391c0141f0193e -- configs/cell_specs/oxford_kokam_spec.py` |
| `cell_specs/lg_hg2_spec.py` | 非主线电芯；仓库内零消费者。`data/LG_HG2/` 数据集仍在盘上但无任何处理代码读它 | `git checkout fa67a4124f69323a885df993098ac0aa8bb77117 -- configs/cell_specs/lg_hg2_spec.py` |

删除后 `cell_specs/` 只余 `lg_mj1_spec.py` 与 `__init__.py`，与根 §3.1"唯一同构参数化为 `configs/cell_specs/lg_mj1_spec.py`"一致。非主线数据集（`data/LG_HG2/`、`LG_M50T/`、`Oxford_Kokam/`、`Pouches/`、`XJTU/`）按根 §1 保留在 `data/`，不在 `configs/` 下为它们保留参数化。

### 3.5 2026-10-13 前 Joule 实现退役：本目录未删任何文件

两轮退役（根 §6.4）删的是 src/scripts/slurm/tests，**这两轮本身没有改动 `configs/`**：主线配置全有活跃消费者（§3.2.1），旧管线配置按 §3.2 分类保留，冻结预算按 §3.3 保护。独立配置清理及其删除清单见 §3.4；不要把它与前 Joule 生产线退役合并成同一操作。骨架回滚后 `degradation_config.json`/`rl_lifecycle_config.json`/`rpt_*.json` 重新有了消费者，但那些消费者没有测试也没有 Joule 证据，**配置"有消费者"不等于其科学选择已被验证**。逐组清单见根 `AGENTS.md` §6.4。

## 4. 发布与覆盖

- 运行产物经 staging 后原子发布，拒绝覆盖已有科学输出；失败运行保留可诊断原因，不留半成品。
- 配置若绑定源码/候选/数据集哈希，发布前重算并在报告中登记漂移。
- 配置异常（解析失败、缺字段、域不一致）应中止本次运行，不静默回退默认值。

## 5. 两条会误判的陷阱

1. **按符号找消费者，不要按文件名找。** `configs/cell_specs/__init__.py` 用 `from .<module> import` 重导出，`from configs.cell_specs import lg_mj1_spec` 这类写法既绕开重导出名，也让"文件名 grep"漏掉真实依赖。确认某电芯参数化是否死代码，要 grep 符号名（如 `get_base_params_mj1`）与 `cell_specs` 两者。
2. **RPT 配置是算出来的路径。** `src/degradation/simulator.py:_load_rpt_config` 把无后缀的 `name` 解析为 `configs/rpt_<name>.json`，因此 `rpt_long.json` 在源码里没有任何字面量出现却仍是活配置——它在源码中零引用，判死会删掉运行期依赖。该解析器在 2026-10-13 曾随旧管线删除、后随骨架回滚恢复，`rpt_*.json` 现在重新是活配置。教训：**零 grep 命中不等于死配置**，要查配置的 `default_rpt_config` 与调用点实参这类间接引用。
3. **零引用也可能受按路径保护。** `sbi_0p1c_region_validation.json`、`sbi_0p1c_transport_endpoint.json` 在退役后无任何代码消费者，但 §3.3 按路径冻结。判死之前先查 §3.3。

## 6. 收尾责任

新增或修改本目录文件后，须同步本清单与根双文档中的状态行，并在同一轮说明：新增/修改/删除了哪些文件、依据、消费者、恢复方式。删除只做小批、可恢复、已登记的操作；不得递归清除目录。

`joule_mj1_7d_accessible_loss_regression.json`为38697边界失败后的独立技术回归合同，SHA绑定原两圈合同和原失败summary；不重复定义科学参数，仅限定修复后M101/M102各一次的运行范围。失败保留、不补抽、不复用已消耗预算；不生成posterior或辨识性结论。

`joule_mj1_7d_coupled_response.json`以SHA继承已登记八候选扰动设计和可达域物理合同，范围是每候选自己的RPT100与M101/M102，最多8次RPT放电和16次M尝试，失败不补抽；本次独立预算已由用户明确批准并登记在authorization中；消费者仍须在`execution_approved`非true时于构造候选/求解前拒绝。它不授权7D posterior、观测误差或训练配方。

`joule_mj1_7d_coupled_response.json`本次38703预算已消费关闭（8 RPT/15 M，未用1 M不可复用），运行合同快照由提交21a3c4c与source_manifest保留；消费者同时拒绝budget_consumed，即使误置批准flag也不可重跑。

`joule_mj1_7d_spatial_average_regression.json`为上游空间平均数学修复后的独立双候选提案，SHA绑定38703原summary及原设计/物理合同，限定base与negative_lam_rate、最多2 RPT＋4 M，显式启用26.4.3回移植。本次用户已明确批准并登记authorization，不复用/替补38703；不授权prior/solver/门限变化或posterior。

空间平均双候选38704预算已消费关闭（2 RPT/4 M、无补抽），原批准合同与源码由567c9ab/source_manifest保留。当前execution_approved=false并记录budget_consumed，后续新增运行需独立合同和授权。

`joule_mj1_7d_bounded_trajectory.json`继承相同参数设计/可达域合同，提议独立固定基准候选的RPT100→M101–M199，最多1次RPT/99次M，启用已回归的空间平均修复。失败停止、无补抽/重试，不跨RPT200、不训练posterior；execution_approved=false时必须在候选与backend构造前拒绝。它不扩展旧预算，也不把名义协议升级为实测波形。

该长区间合同已获用户明确批准，authorization登记本次固定范围；批准只覆盖这一次独立执行，不授权失败重试、替补、RPT200或posterior。

38705长区间预算已终态关闭：实际1 RPT＋52 M，M101–151接受、M152求解失败。execution_approved=false，budget_consumed记账，47次未用M不可复用；原批准配置由a5fe6a2保留，不将Slurm COMPLETED当作99圈完成。

`joule_mj1_7d_cycle_diagnostic.json`为M152的独立受控合同：SHA绑定38705的接受M151原生状态、summary/manifest和原科学输入，固定original_solver/extended_backtracking两case，各执行M152一次，唯一对照量为Casadi safe的max_step_decrease_count=5/10。最多2 M/0RPT，不执行M153，不替补、不训练；本次已获明确批准，不能复用剩余47次。消费入口为`scripts/joule_mj1_7d_cycle_diagnostic.py`。

用户曾明确批准本次M152诊断的5/10控制与独立2M预算，authorization登记单次范围；不授权额外重跑、替补、M153或posterior。70ed7ea保留最初false提案，c2d943a保留本次执行时true合同。

38708两case预算已耗尽关闭（2 M、0RPT、0M153，两个case均接受但未复现旧故障），execution_approved=false并登记budget_consumed；执行时批准合同由c2d943a保留。结果不自动采用10为全局设置，也不授权继续推进。

`joule_mj1_7d_continued_trajectory.json`是独立未批准续接提案：明确绑定38708 original_solver/M152的summary、own source_manifest及native state SHA，仅推进M153–199最多47 M/0RPT，失败即停，无重试/替补，到199止。base/domain/prior以原SHA继承，减步上限5及所有科学设置沿原case；execution_approved和budget_consumed均显式false，不能借已关闭38705/38708预算执行。消费者是独立续接CLI，批准门在反序列化、候选构造及科学输出前；不授权RPT200、7D posterior或训练。原生state与待映射边界分别消费，禁止重复remap。

该独立续接预算已于2026-10-22获用户明确批准，authorization登记固定47M/0RPT、4CPU/24h及失败即停；原false准备合同由319837b保留。批准不复用任何历史剩余预算，不授权重试、M200/RPT200或posterior。

38945独立续接现已终态关闭：M153–199共47M全部接受/保存，0RPT/0M200/0重试；execution_approved=false并登记budget_consumed。执行时true合同及源由bcfc487保留，当前只有授权/预算记账字段变更；CLI拒绝再次执行，不扩展至新协议、M200或训练。

同一nonlinear_diagnostic已将39310完整闭合合同归档至previous_nonlinear_diagnostics；当前只读current-iteration metadata完善保持原捕获点/公开ABI/控制，作为独立未批准提案（execution_approved=false,budget_consumed=false）。旧记录兼容，真实getter输出和新编译/积分尚未验收，不得据此复用任何旧预算。

同观察点迭代metadata的独立39352已FAILED并关闭预算，nonlinear_diagnostic.execution_approved=false；构建/ABI/import通过，REST1同call raw902/计数2/getter0。执行字节在832fbce，39310旧合同仍在previous_nonlinear_diagnostics。新增执行仍须独立预算，不能复用本次未用步骤；详见唯一原生索引。

同一nonlinear_diagnostic现登记已批准开发的CTest rate拒绝观测；39352关闭合同归档于previous_nonlinear_diagnostics。当前独立39359已FAILED关闭，execution_approved=false、具名authorization保留且budget_consumed登记终态，不恢复任何历史预算；新增两个私有源的base/patched SHA纳入additional_sundials_sources，构建和RPT交接均须匹配。

同一合同的`positive_current_candidate`子块登记正极辅助电流局部消元组件；默认forward不启用。`actual_model_audit`的39390失败与39391完成预算均已关闭，原授权和执行SHA保留；实际185→180及同点方程/输出证据见[39391索引](../results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/positive_current_audit/39391/README.md)。单点一致不代表全域等价或接受态交接。

`positive_current_candidate.rpt_probe`是同一问题的独立单批子合同，方法/代码开发已批准、execution_approved=false；薄继承已关闭39262的原式IDAKLU/36默认选项与39065接受batch0来源，另外绑定39391静态证据与候选入口源SHA。候选batch1最多4步，0基线重跑/整场RPT/M/训练，首失败停止；IC沿用按变量身份/名称映射，不截断原状态数组。39392独立预算已运行并关闭，四步积分完成但体积边界拒绝；本次执行不恢复静态或历史预算。计量规则变更及新预算须单独确认。

同一`rpt_probe`现登记获批的`metal_volume_method=signed_net_plated_dead_times_model_v_li`及独立方法来源；39392完整关闭子合同保留于`previous_rpt_probes`，当前新方法39393独立预算已接受单批并关闭，execution_approved=false，具名authorization和budget_consumed保留；新运行不能复用。当前源SHA覆盖7文件；39391的正极组件/模型工厂两份图源须保持一致，forward的已批准变化只在外部体积账接线，旧静态manifest不改写。新积分须独立预算。

`positive_current_candidate.rpt_tail`登记统一20批/74步RPT100条件尾段的方法/代码批准，薄继承关闭39065参数锚点与关闭39262的IDAKLU配方，并绑定39393三份JSON资格和9项入口/模型源SHA。39394独立预算已在batch11失败关闭，execution_approved=false，具名authorization与budget_consumed保留；0M/训练，不读取39393原生态续跑、不复用历史预算。新CLI模式为`--positive-current-tail`；完整条件尾段完成与前缀未模拟/144步来源未重放分别记录，完整循环成功只产生M资格，M执行仍须新预算。

`positive_current_candidate.rpt_failure_context`复用关闭39262的既有有界y/yp方法与原IDAKLU配方，仅将固定观察来源移到39394接受batch10、目标batch11。来源6个工件/1份recipe合同与8份当前代码逐SHA绑定，39394及旧recipe预算保持关闭；39400单次预算已失败关闭，execution_approved=false，authorization与budget_consumed保留。最多1批/4步、0整段RPT/M/训练，接受/失败均不放行整尾段；新数值执行须独立预算。

`positive_current_candidate.rpt_native_error_test`薄引用已关闭的public39400子块及其规范化SHA，另绑定已构建39302CPP/39359IDAS资格文件与当前8份代码。它只复用既有pre-Restore主误差观察，不新增编译；39408独立运行已失败关闭，新执行门false，具名authorization和budget_consumed保留；不能提升39302/39303/39359/39400旧预算。私有GNU9/MKL/导出局部化构件不宣称publicwheel二进制或数值等价；运行须先独立预算、隔离exec与实际private加载映射门，再执行原IC/固定batch11四步，0整段RPT/M。

`positive_current_candidate.rpt_stable_ocp_probe`仅复用已登记同实函数稳定负极OCP候选至当前180模型的固定batch11对照，薄引用关闭public39400来源块。39426独立运行已在REST2失败关闭，门false并保留具名授权与已消耗记录，冻结原8代码及OCP表达式/包装工厂/规格3份来源（共11）。常量OCP保持原式，状态相关才走stable式；原public solver/36选项/误差控制/时钟/网格/prior/隐态及守恒门不变。不激活私有后端，不重开39400/39408预算；新实际模型评价/积分与候选选用须独立确认。

`positive_current_candidate.corrected_trial_observer`登记已批准的C私有corrected-trial只读方法开发，独立执行门控制，不恢复任何历史预算，实际已执行范围以本子块消费字段与唯一结果索引为准。新补丁在原主状态LTE拒绝点复制有界y/yp，EndSolve按同call记录包括native0，C++/公共结构保持；编译范围另限隔离IDAS shared目标和静态导出检查，0import/DFN/IC/积分/训练，实际执行须另批。当前组件/静态/替身验证不证明新库编译、ABI运行或trial采集。旧nonlinear_diagnostic三文件及旧SHA为历史快照，不随新四文件补丁更新。

同一观察方法的`corrected_trial_observer.rpt_capture`是独立、默认关闭的固定batch11采集门。只读继承关闭39400的来源定义，核验39449静态构建/库及当前10份源码，不能重开39303/39359/39408或C-only预算；隔离加载与真实map门先于39394接受batch10映射、原IC和四步积分。新mode强制run-owned trial路径，沿原SolverError读取器记录同call corrected trial；接受也不放行尾段/M/production。代码/静态工件预检不等于实际加载或求解，运行须另批。

`corrected_trial_observer.current_closure_audit`是保存trial的静态候选合同，方法已获独立确认，数值按逐次授权门控制，不能借任何关闭的运行/构建/静态预算。23个来源输入与22份代码绑定39486的合格trial和39394 batch10结束boundary；一次四步建图仅取REST2一点，180/152/28及全部坐标/行映射先于代数g评价。只报告负极电流分项与5×180原坐标AD Jacobian；不计算RHS、完整DAE F或native加权残差，不做求解/扰动/投影/截断/重排/续接/物理接受，也不宣称未记录的runtime M已经相等。正常公共依赖导入不等于私有诊断运行时激活；实际数值须独立确认。

`positive_current_candidate.rpt_jtot_atol_probe`复用已关闭public39400来源，独立登记已批准的方法及5项jtot分量atol，39627单批接受后执行预算关闭；历史预算不重开。其他175项/rtol/36选项及物理门保持，工程电荷尺度与候选值须区别于物理误差保证；默认执行关闭，组件/替身检查不授权实际模型或求解。

`positive_current_candidate.rpt_tail`现登记统一5项jtot分量atol方法的开发批准及执行关闭门，沿用原purpose/入口/20批74步范围；原39394全部授权、消费和源SHA作为`previous_rpt_tails`不可变历史快照保留。新增唯一数值字段negative_jtot_atol_a_m2=1e−10，其余状态原坐标atol不变。方法开发不授权新预算或重用原余额。

统一分量容差tail的39632独立预算已执行并在储液池边界拒绝后关闭；完整消费记录保留于previous_rpt_tails，0M。后续同物理收支的浮点运算实现修正只以保存标量/组件检验，不截零或放宽门；新的求解仍须独立授权，不复用39632未用批次。

同一tail的供体转移算术修正保持原物理合同；当前source_sha256增加直接依赖的joule_mj1_dryout.py，共10份源码。39632关闭快照不可改写；新proposal的authorization=null、budget_consumed=false表示尚未批准独立新预算，不表示可复用39632额度。

修正后39640统一条件尾段20批/74步已COMPLETED并关闭独立预算，当前消费记录保留；M资格不等于M授权。不能借旧39065未用M或RPT预算执行M101，跨作业full-tail消费方法/新预算另批，条件前缀与source_matched=false保持。

`positive_current_candidate.m101_continuation`是完成条件RPT100后M101实验的独立预算门，method批准，39681消费后execution=false且完整授权/消费记录保留；不复用39065或39640未用M。source_tail_contract_sha256绑定已关闭39640 tail对象的canonical摘要，source manifest/terminal中的执行config SHA另行核验，二者不得混用。基座和solver recipe只读继承原冻结输入，采用新M授权适配数值factory，不改写源预算或授权；源state在完整JSON资格通过且新执行批准后才允许读取。

M101独立39681已COMPLETED并关闭预算，当前authorization保留作历史且execution=false、budget_consumed记录1圈/6步，0RPT/M102。下一未来RPT200必须从M200完整M态入场，旧M199和任何旧未用额度不能替代新范围/新授权。

同一原生合同的`positive_current_candidate.to_rpt200`登记从39681已接受M101出发的有界开发：99圈M102–M200后再运行完整名义RPT200（38批/144步），不重置为RPT100参数锚点。方法/代码的JSON/替身回归已完成；用户随后独立批准99M＋RPT200的c10/4CPU/24h/no-requeue单次运行，该次39864在RPT200体积边界拒绝后FAILED关闭，当前execution_approved=false并登记budget_consumed，授权历史保留且余量不可复用；0M201/训练/生产solver切换，历史39640/39681合同及预算保持关闭。

`positive_current_candidate.rpt_volume_context`是39864后同批体积分解的候选合同：从其batch17接受态仅重做batch18两步，输出同图起止分项；用户随后独立批准一次c10/4CPU/24h/no-requeue单批两步诊断，该次39872已完成两步观测并在原体积门FAILED关闭，当前execution=false并登记budget_consumed；方法授权历史保留，新的实际状态读取、DFN或求解须另批。原39864合同与失败保持关闭，不借本候选修改计量方法或原门。

`positive_current_candidate.material_porosity_candidate`登记用户批准的隔离物质体积孔隙率方法/组件开发，默认candidate false，原模型参照与独立账/门保持，不假定旧checkpoint兼容。其`graph_audit`只准备两次未参数化DFN图构造，绑定39872小报告与7份源码SHA，用户call_5529813d57964af98c311785eb9749d9批准的一次两图预算已由39885 COMPLETED消费关闭，当前execution=false且保留授权/消费记录；0参数处理/离散化/方程评价/IC/积分/pickle/训练。独立入口`--material-porosity-graph-audit`和`slurm/joule_mj1_7d_porosity_audit.sbatch`为CPUcompute/c10/4CPU/1h/no-requeue，不复用关闭预算。图检查即使通过也不放行参数化/离散交接或积分。

同一候选的`initial_state_audit`是同锚点初态静态对照合同，用户call_d59c3aedb35f41ae8692c0443d177c59批准的一次独立39887已COMPLETED并消费关闭，当前执行门false：直接冻结15源码/7输入及39885图报告；只拟复用原draw942/7D mode/隐态/储液/网格，1次标准参数键DFN+2次wetted工厂、1公共IDAKLU主对象（含既有root对象但不调用）、两套参数处理/离散化/初态库存评价，0IC/积分/pickle/训练。差异只报告，不修状态或放行旧态。入口`--material-porosity-initial-audit`与现有porosity Slurm的显式initial mode复用；组件/替身通过不授权新执行。

`material_porosity_candidate.rpt_tail`为独立20批/74步条件尾段合同，用户call_e858c758bbd54490a91abdd74bfb1060批准的一次执行已由39945完成并关闭，当前执行门false且消费记录保留；用户call_1eb4032cf20b4bddb94d0b20f4f60138另批准同一未启动39945从c10原地改c9，4CPU/24h与原单次预算保持：canonical SHA绑定已关闭39640方法输入，并绑定39887已完成/预算关闭的初态报告与21当前源码。新运行时视图只用于新独立授权入口，历史body、源SHA与消费记录不回写；原method只标为继承输入来源，当前material方法/执行授权分别记录。开关贯穿初态和每批；0M，仅登记M101技术资格。本次20批74步/0M预算已消耗；新M方法/代码及数值预算另批，其他已关闭预算不恢复。

`material_porosity_candidate.m101_continuation`与`.to_rpt200`复用原薄入口和协议/solver输入，方法已由call_1e8e4f0adad0465c9b3d92daa83c8491批准。用户call_d7b2928608804c27b98453723a8dd74a独立批准的40090已完成c9/4CPU/24h范围内1M101/6步、0RPT/0M102并关闭预算，execution=false，原22源码/来源与授权保留。to-RPT200已通过JSON-only来源门，显式绑定40090接受态、四份侧车、23份当前源码与执行/闭合后两种M101摘要；源字段不再为null，用户call_ee21206f9a1440ca8514bd09aee40f4d另批准一次独立c9/4CPU/24h/no-requeue的99M102–200＋完整RPT200/38批144步预算，该次40113已完成99圈/594步＋38批/144步并关闭预算，execution=false且消费记录保留；0M201/训练/production切换，不冒用39681或复用旧预算。

同一权威JSON的`material_porosity_candidate.to_rpt500`消费已关闭40113的完整RPT200，区别于旧to_rpt200的M101起点；执行合同摘要与预算关闭后canonical摘要分别冻结。复用既有参数/solver/protocol输入与唯一轨迹循环，范围为M201–500及RPT300/400/500，0M501；初始提案默认关闭，用户call_2f95448521cb4016a0a91376983aea6b随后独立批准同范围c9/4CPU/24h/no-requeue单次预算并提交40165，40165已COMPLETED完成300M/3RPT并关闭预算，execution=false且消费记录保留；不恢复任何旧预算。源码SHA与源侧车/末态身份须先验证，实际状态读取、模型/IC/积分仅限这次授权，首次失败停止、0M501/训练。

`joule_mj1_7d_simulation.json`是固定条件多候选前向生产的唯一新合同，区别于旧两圈响应及已关闭的单众数接续：每个显式φ从同一RPT100 draw942/物理坐标锚点重新组装库存，复用既有400M＋5RPT循环。用户只确认固定条件目标和接口开发；用户call_1e8a1cc68fcc49a58d601f93c6eddd4c已独立批准所列8候选（众数对照＋seed7七个prior draw）、逐候选失败停止策略及c9/4CPU/24h/no-requeue单次预算，已唯一提交40196；该作业现COMPLETED/0:0，8候选终态、7完成/1数值失败，execution=false/budget_consumed=true并绑定执行快照和终态receipt，不复用未尝试余量。原prior/solver/物理门不变，raw容量/R与mask输出不定义R似然、噪声或训练配方，dataset_ready_for_training=false；训练仍未授权。

`joule_mj1_7d_observation.json`是488维确定性差分表示的唯一方法合同，与前向生产合同分别负责表征与求解；用户call_95042a95896b42c495e53f59586f903a只批准独立后处理/合同/替身开发。固定reference/模式/SOC轴、Ah/ohm、source/模型mask与raw506互斥规则，不选择噪声/协方差/R likelihood或网络；训练与新数值执行授权均false。当前loader成功输出的源三轴均可用，非有限/缺失源输入拒绝，不伪造源值。

`joule_mj1_7d_training.json`是7D条件推断训练准备的唯一统计合同，初始stage为用户call_637a20644a314e6fa173d69a3890990d批准的working-error协方差/采样组件；引用prior和488维观测合同，不复制物理仿真预算。四块DKDᵀ高斯差异与low/base/high幅度情景按已批数值固定，校准测量误差资格false；不按真实残差拟合幅度/挑情景、不启用jitter。用户call_3a5a5d3d8f3e44d18965aef45cb274fe随后批准名义R工作代理进入接口、base Cholesky固定白化与SNPE-C/NSF网络配方开发，network_recipe.approved=true；包括替身与小型CPU构建/前向，不含优化器更新或真实后验抽样。training_execution与posterior执行门仍关闭；训练超参、切分与失败选择目标未冻结，不把40196自动升级为训练集。 用户`call_3e9b7ac5c0b04a15a77c119edb7bebbb`新增批准候选级数据冻结、NPE_C round-0 NLL/Adam固定epoch和权重/前处理保存加载的代码开发，当前stage为`dataset_and_trainer_interfaces`。`trainer_method`与既有误差/network授权分别登记；`dataset_policy`及`training_hyperparameters`显式未批准且数值待定，不继承11D配方或40318准入。此次不授权实际优化器更新、训练、求解或真实后验执行。 接口交付与验证范围见[trainer审计](../results/degradation_priors/joule_mj1_7d_trainer_audit.json)。

同一`joule_mj1_7d_simulation.json`的`rpt_batch_diagnostic`是candidate5 batch8→9独立单批诊断的准备范围：源job/candidate/claim/wrapper/state与SHA显式绑定，拟最多1批4步、0整场RPT/0M，保留原科学参数与门并使用已合入的电压round-trip修复。用户call_5a78b7fd595d420995a4dd04df34e316已批准该方法及一次独立c9/4CPU/24h/no-requeue单批运行；授权快照ad96e33，唯一提交40296已在首步回调ContractError处FAILED/1:0并关闭预算（55a242e）；method_approved=true/execution_approved=false、budget_consumed=true。0步完成、无接受态，未检验到原REST1数值失败；修复回调字段不恢复预算。用户call_4817c677767744bf8f6cbfe2365bc518随后批准同一单批范围的新独立运行；1d95425仅更新e567266元数据源码SHA并登记新授权，唯一提交40305已COMPLETED/0:0，四步/原门接受后以a1b9fed关闭预算；当前method=true/execution=false、budget_consumed=true，40296关闭对象由55a242e及原产物保留。单批不放行完整candidate轨迹。父40196的consumed_execution与关闭状态不变，不改旧claim；不通过改父8候选开关恢复旧预算。

`joule_mj1_7d_simulation.json::candidate_trajectory_verification`复用同一CLI/Slurm及固定候选工厂，只选择原candidate5，从原RPT100 draw942/物理坐标锚点重新组装；40305三份JSON/SHA仅作前置单批资格，不消费其native态。范围400M101–500及RPT100条件尾段/200–500，总172批650RPT步；新执行门默认false、authorization=null，不恢复父40196或旧40305预算。新分支从原五份RPT record聚合完成计数，原8候选默认摘要保持；首失败保留诊断并返回非零，0补抽/训练/M501。用户call_5dc056be01a34a70ae85529a8703943d已独立批准同一范围一次c9/4CPU/24h/no-requeue运行，授权快照3dcef98，唯一提交40318；40318已COMPLETED/0:0并由9250fc6关闭预算，当前execution_approved=false/budget_consumed=true且原授权与执行快照保留。完整固定点已按原门核验，但原生IC诊断未关联，不授予训练准入或恢复旧父/40305预算；新执行须独立批准。

`joule_mj1_7d_simulation.json::ic_step_context`是独立方法开发批准、实际执行关闭的子范围：拟从40318 candidate5的RPT500 batch17接受态只调用batch18两步，复用原φ/11D/隐态、公有IDAKLU/分量容差与物理门。源native SHA目前为writer登记值加stat核对，本轮未打开/反序列化；未来执行须先核验真实SHA。原stderr只读窗口与真实callback身份用于调用关联，不改变solver或解释为native返回码/IC恢复；resource_proposal不构成数值授权，任何新状态加载/模型/IC/积分须另批。
