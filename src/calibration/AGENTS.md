# 校准模块规范（src/calibration/）

## 终点RPT条件SBI接口要求

`joule_mj1_endpoint_sbi.EndpointRPTCondition`只封装完整CC-CV的float32 `(100,2)`观测与`NativeEndpointContext`，不复制原生物理上下文。观测通道按`[Q_Ah/3.5,(V-2.5)/1.7]`，源Q均匀取点，不加噪声或裁剪。

`decode_endpoint_11d_candidate`复用注册域检查并区分完整11维采样坐标和命名物理值；`build_endpoint_state_mapping_request`完整传递全部坐标，不静默固定theta/eps_s，不调用旧snapshot或estimator来代替新条件后验。源身份/相位是上下文声明，接口包装不证明实测Q=0事件或来源匹配。映射、物理前向、训练与后验工件的资格须分别记录，不能以请求成功或组件测试充当物理校正结果。

端点数据工厂、0.1C runner、训练适配器和trainer/sampler遵循同一完整11D候选合同。条件特征整列未定义或零方差时丢弃，部分缺失拒绝，不填零、插值或静默改变标准化；所有条件列被丢弃时输入为200D Q–V，只能解释为固定endpoint下的后验。训练损失、完整训练集NLL、验证集逐对NLL及抽样域诊断分别报告。评价不得据曲线重合度声称参数真值或可辨识性，不能根据真实残差挑候选。功能状态、预算比较及运行证据统一见[成果摘要](../../Achieve.md)与[MSCC结果索引](../../results/MSCC/README.md)，本文件不维护进度副本。

## 共享跨cell终点SBI边界

共享模型使用同相位原生微分状态物理场、固定7D/参考量及边界/外账条件，不以24D总量摘要冒充完整原生态。原生数值按variable scale/reference还原，不把镀锂数值scale当物理浓度；代数变量由候选DAE一致化重算。cell/RPT/source用于分组和provenance，不能作为连续物理ID输入。完整条件轴须随工件保存，实际布局由真实checkpoint核验，不能仅凭模型名称推定。

条件mean/std仅由训练cell等权拟合并冻结，QV编码和11D目标顺序不变；validation/test/query禁止fit预处理、补缺测或clip。训练恒定字段在新context变化须报告不支持，不能默默删除差异来声称泛化。合成数据按整cell分组，所有预期endpoint与失败/未尝试保留；同endpoint独立test不能复用已参与训练/选模的数据，不按pool-local candidate ID判断独立性。科学选择与当前运行状态分别见[Workthrough](../../Workthrough.md)及[Achieve](../../Achieve.md)。

## 当前主线：相邻 RPT 区间 7D（2026-11-08）

按根 AGENTS 的逐 cell/相邻 RPT 区间路线开发：11D SBI 为无真值初态/特征，M/D/H 为当前协议，每个候选独立跑 100 圈，终点比较完整 CC-CV Q–V 与容量。全部 cell/区间完成且通过后才完成总任务。禁止强绑定、SHA、门禁和过度防御性开发/验证；下文历史流程不再作为当前要求。

通用执行入口为 `joule_mj1_rpt.run_nominal_rpt`、`joule_mj1_trajectory.run_nominal_trajectory(start_rpt_cycle=...)`、`calibration.joule_mj1_7d_simulator.simulate_interval_candidate` 与 `calibration.joule_mj1_7d_interval_runner.run_interval_candidate`。正式 campaign 用 `scripts/joule_mj1_7d_interval_campaign.py run-candidate/run-task` 分派候选；`scripts/joule_mj1_7d_interval_pilot.py` 保留为调用同一 source runner 的独立兼容 CLI。旧 cell-1 名称为兼容入口，特殊 RPT200 检查点接口仍限历史 cell-1 路线。现有固定机理隐态/储液池属于显式迁移假设；区间条件模型状态见下文，不把 cell-1 GP 结果推广到全部电芯。

### 相邻区间模型、数据与闭环状态

- `joule_mj1_7d_interval_model.py` 与 `scripts/joule_mj1_7d_interval_train.py`/`joule_mj1_7d_interval_infer.py` 提供 M/D/H 恒流老化区间 7D 条件模型接口（特征轴由 `interval_index.json` 定义：两端完整 Q–V、容量、两端 11D 特征及协议参数）。当前已存在 M/D/H 实验性权重（`model/7D/joule_mj1_7d_interval_model_corrected/`）与开发评估报告（`results/7D/interval_posterior/formal_seed7_corrected/`），但仍属 experimental（非盲测、无真值），**MSCC 协议专属 7D 区间数据集与后验尚未建立**（接口草案见 [joule_mj1_7d_mscc_interval_contract.md](joule_mj1_7d_mscc_interval_contract.md)）。
- `joule_mj1_7d_interval_validation.py` 与 `scripts/joule_mj1_7d_interval_validate.py --index` 实现区间比较。`configs/joule_mj1_7d_closed_loop.json` 的开发阈值只作用于终点：Q–V RMSE≤30mV、容量相对误差≤10%；起点偏差与区间容量变化误差单列。旧1%历史结果保持原样。只有显式 expected keys 精确覆盖81×4并且每个预期项完成且逐项通过，才可标记全范围完成。
- `scripts/joule_mj1_7d_interval_closed_loop.py query` 从权威`interval_index.json`构造inference-only实测433D query（含起终点Q–V/capacity/11D和协议），保留query_row及不可query原因；`select-draws`只使用调用方显式列出的keys和真实posterior样本，首轮固定draw_index=0，并导出与campaign `candidate_spec`字段兼容的JSON及`selected_draws.json` overlay。后验candidate输出根与训练candidate根分开，禁止collect回训练集。该CLI不训练/推理模型，也不提交P2D任务。
- 当前 catalog 快照为324个expected keys、320 `ready`、4 `excluded`；`ready`仅代表输入可用，数值候选状态在 `candidates`。`forward_dir`只有显式选中后才提供，验证时仍检查实际完整CC-CV step和命名事件。4条excluded为cell67/74/75/78的100→200区间，RPT100有`capacity_reset`/`nonzero_capacity_start`且无可用11D起点，需保留原因并作为未完成项计入全范围。data/campaign/pilot代码已整合；模型loader现使用`interval_index.json`并读取索引特征轴。相关主根检查236项通过，但无正式候选campaign/pilot结果，完整324区间尚未数值完成。
- 模型worktree报告的45项及验证worktree的11项均为各自隔离工作树中的组件检查；不等同主根整合后的联合回归。主根最终定向联合检查待data/campaign/pilot整合后运行。


> 2026-11-07 起：active 训练/仿真路径不再使用 SHA 绑定、审批字段、`execution_approved`、`budget_consumed`、`training_release_allowed` 等门控；只保留物理有效性、有限性、库存和协议事件检查。训练结果在 `results/11D/`、`results/7D/`，模型权重在 `model/11D/`、`model/7D/`。下文涉及“批准/授权/SHA 绑定”的历史描述按此更新理解；具体历史运行仍可在 `Achieve.md` 查阅。

## 2026-11-09 标准链收束

calibration 只保留 11D SBI 与相邻 RPT 区间 7D 标准链：

- 11D：`sbi_0p1c_observation`、`sbi_0p1c_prior`、`sbi_0p1c_simulation`、`sbi_0p1c_training`、`sbi_0p1c_posterior`、`sbi_0p1c_posterior_eval`、`sbi_0p1c_split`、`sbi_0p1c_region_exploration`、`sbi_0p1c_real_identification`、`sbi_0p1c_closed_loop`（原 `intake`/`preparation`/`initial_state`/`dfn_pilot`/`diagnostics`/`dataset` 兼容转发壳已按阶段四授权清理，恢复见 Git 历史），以及端点条件 11D 模块：`joule_mj1_endpoint_sbi`、`joule_mj1_endpoint_sbi_condition`、`joule_mj1_endpoint_sbi_dataset`、`joule_mj1_endpoint_sbi_evaluation`、`joule_mj1_endpoint_sbi_runner`、`joule_mj1_endpoint_sbi_shared`、`joule_mj1_endpoint_sbi_train`、`joule_mj1_endpoint_sbi_training`。
- 7D：`joule_mj1_7d_prior`、`joule_mj1_7d_interval`、`joule_mj1_7d_interval_dataset`、`joule_mj1_7d_interval_model`、`joule_mj1_7d_interval_runner`、`joule_mj1_7d_interval_validation`、`joule_mj1_7d_simulator`。

旧 GP/MCMC 路线（`joule_mj1_7d_gp`、`joule_mj1_7d_summary`、`joule_mj1_7d_training`、`joule_mj1_7d_posterior`、`joule_mj1_7d_calibration_flow`、`joule_mj1_7d_campaign`、`joule_mj1_7d_observation`、`joule_mj1_7d_series_resistance`、`joule_mj1_7d_solver_recipe`、`joule_mj1_7d_training_release`）及其脚本、测试、Slurm 与合同已删除。恢复方式：对删除提交的父提交执行 `git checkout <parent> -- <path>`。下文历史段落仍描述旧流程，其入口文件已不在当前树内。

## 2026-11-06 退役（native/IDAKLU 诊断链）

退役的是 native/IDAKLU 诊断链的对外入口（rpt 诊断 CLI、rpt pilot、failure/OCP/IDAS 脚本与合同）。当时保留的 `joule_mj1_7d_solver_recipe.py` 与 `scripts/joule_mj1_7d_acceptance.py` 已在 2026-11-09 随旧 7D 线一并删除。恢复退役文件：对退役提交的父提交执行 `git checkout <parent> -- <path>`。

## 1. 当前职责与状态

当前主线是 Joule LG_MJ1 25°C 的区间 7D；SBI_0.1C 的 SNPE/NSF 提供名义100–500圈 RPT 的11D有效参数初态。不是调用旧1C权重得到新鲜BOL，也不是已识别7D ageing。

`joule_mj1_7d_prior.py`另提供实验性7D Torch先验适配，仅复用唯一注册JSON及`load_li2025_7d_prior()`，供后续7D SBI接口使用；M/D/H 恒流老化区间已有实验性 7D 权重与后验评估（见 `model/7D/joule_mj1_7d_interval_model_corrected/` 与 `results/7D/interval_posterior/formal_seed7_corrected/`），而 **MSCC 协议专属 7D 后验及双闭环识别仍未实现**。此组件不改变本节11D已执行合同。

用户call_16f310a18bfd4400b0d5c2072b5068b8批准单电芯7D首版固定条件目标和候选工厂/接口开发：固定RPT100 joint draw942与显式物理初态坐标，逐φ重算其派生库存，从同一参数锚点运行既有条件轨迹；不以基准候选的演化state替换新φ的初态。`joule_mj1_7d_simulator.py::simulate_cell_1_7d_candidate`已交付experimental单候选接口，输入为显式7D向量；每次公开builder重组参数后从RPT100锚点调用既有全窗轨迹与raw容量/R预测，不接收native/checkpoint。接口保留未模拟前缀、条件身份及未传播11D/h不确定性的标记，不选择采样设计或定义误差、R似然与网络。5项新增替身回归通过（并与既有comparison/trajectory共143项通过），0真实新模型/IC/积分；实际候选调用或训练仍须独立预算，不据此称posterior完成。

当前权威实现按流程收拢：`sbi_0p1c_observation.py` 负责来源登记与 Q–V 编码，`sbi_0p1c_prior.py` 负责 prior、参数坐标解码和初态映射，`sbi_0p1c_simulation.py` 负责 DFN、pilot、正向诊断和候选模拟，`sbi_0p1c_training.py` 负责冻结数据集校验与 SNPE/NSF 训练。posterior/evaluator、split、region exploration、real identification、closed loop 保持独立职责。旧 `intake`、`preparation`、`initial_state`、`dfn_pilot`、`diagnostics`、`dataset` 模块仅保留兼容转发，不再承载算法。

完成405条来源登记、401条观测编码及64候选原作者box诊断。联合prior与准平衡初态通过既有检查；新prior作业37226的32/32候选完成实际DFN初始化和完整命名CC-CV终止，无几何/起始过压/采样反向。实测经验包络32.7%，模型适用性/11D可辨识性未验收；本小批预算已结束，不自动放量。**2026-10-13 已交付并执行**：训练作业38056、posterior评估作业38073；这只是**权重与逐维描述量**，Joule 7D 标定、模型适用性与11D可辨识性仍未交付。同日 `sbi_0p1c_real_identification` 以作业38078首次合上“实测→反演→正向”闭环（development cell 1 第100圈，3次DFN，全Q RMS 33.1–46.1 mV）——真实曲线无11D真值，同样不构成验收。根AGENTS §3/§4是参数权威，不在此复写范围表。

## 2. 11D与初始状态

- 固定lg_mj1_spec的OCP、几何、孔隙率和浓度等；eps_s仍待识别。坐标顺序与log10标记保持11D，D_e/sigma_e是函数倍率。
- 新物理先验是作者 box 在 `eps_s_n≤0.73`、`eps_s_p≤0.64` 和 `2.5≤Up(theta_p)-Un(theta_n)≤4.2V` 约束下的联合条件分布；不裁剪抽样，也不将两个 theta 分别改为独立均匀分布。
- 准平衡等效初始状态：均匀固相c_s,max×theta、电解液1200mol/m³、298.15K；电势代数求解，不用initial_soc/硬赋4.2V覆盖theta，不补充未证实的充电或静置历史。
- configs/sbi_0p1c.json和pilot.json保留原作者box/已完成37206预算，不能就地改哈希或再次自动提交。新prior v1登记在configs/sbi_0p1c_prior.json，默认不授权计算；用户独立批准configs/sbi_0p1c_physical_pilot.json的32候选/seed1小批forward，绑定候选和源码，失败不补抽。采样与解码均检查联合域，有限proposal预算耗尽即报错，不改变prior。起始带载V、电流方向、带符号电荷积分和命名终止是独立forward诊断；正式模拟数量与切分的后续确认见根AGENTS §3.3；作业37614已于2026-10-08按用户指定资源（c6、每节点48并发、单模拟1核）提交并在c6执行，训练与sample48重放未执行。
- 0.35A CC到2.5V后CV到0.175A，constant SEI；Q–V100×2 float32展平200D，不构造时间、不裁剪、不按自身容量归一化。
- 不混入旧1C的100D输入，不重训/微调旧pickle，不借DVA覆盖eps_s/theta。
- sbi_0p1c_simulation只报告共同物理Q区间的容量/V差与闭模型固相库存必要上限；库存会随eps/theta变化，不固定总Li或据数据独立裁剪prior。已有32点共同变化关联不称局部导数/全域敏感指数，不以小相关冻结11D维度。
- sbi_0p1c_region_exploration提供已确认的准静态候选定位：实际最小/中位/最大容量曲线、完整源容量范围的100点均匀物理Q网格、无偏置电压RMS排序、全区间sto检查。20,000数学draw/seed12证据已发布；保留11D、三条源身份/备注/哈希及unsupported状态。前1/10/100仅为有限池顺序统计，不是新prior或posterior；七个传输维未由骨架估计。用户批准的独立region_validation预算/作业37254已结束，12/12数值完成，起点差距保留；局部差分/边界/步长与后续预算尚未批准。
- `sbi_0p1c_simulation` 的 pilot 路径支持fixed_diagnostic_design：按已批准配置中的完整坐标表执行，检查count/联合域/坐标SHA，不从prior重新抽样；每个设计点最多尝试一次。源码/配置/候选哈希在现有Slurm CLI启动时绑定。设计点不是IID prior训练样本，两套传输块对照不等于各维局部灵敏度；历史37206/37226预算/配置保留不重放。
- 七维边界静态审查和transport_endpoint作业37256已结束：30/30数值完成（2个baseline、28个逐维端点），两个骨架下的端点响应已登记。Ds为sto函数系数，D_e/sigma_e为浓度函数倍率，R_f为活性界面比膜电阻；端点响应不充当局部导数，数值完成不自动作为新prior缩窄/参数冻结依据。微小响应需保留数值/量化/误差模型限制，不当成零或已识别上界。
- sbi_0p1c_simulation的qv_residual_components保留首点并分解共同Q平方误差，零误差比例/无剩余覆盖用None；pareto_curve_start_indices是全曲线RMS/起点绝对差的无权重诊断，排除未评分点、保留相等身份，不定义新loss或prior。联合审计确认源/编码一致、源早期Q–V过渡标签未知；joint_validation/37261已结束，45/45新点完成+7旧点复用，全52设计验收。实际DFN排序/容量覆盖与骨架近似有差别，未推断唯一边界或永久固定维度；首点/准备状态保留为验证限制，不将设计点当IID训练样本。

- 名义CV充电→完整放电前史已核实，未确认额外静置/首行事件/实际内部状态。10/30min Rest1仅为SOC脉冲准备，不借作均匀放电初态的证据。2026-09-30用户明确当前SBI训练输入不需误差结构；.superpowers/specs/sbi_0p1c_observation_error.md仅为可选研究备忘，不阻塞确定性forward训练开发。统计分布/尺度未标定，当前不实现误差生成器或变更训练loss；若日后建模容量误差，100点共享端点不确定性，不默认200D独立白噪声。

## 3. 新训练与7D边界

- 新SNPE/NSF训练路线已授权开发，采用确定性DFN的`(theta,x)`训练对；已确认50,000固定尝试/no-refill/成功样本90%/10%，不重复询问。sbi_0p1c_simulation已实现冻结、单次尝试分片和合并；复用run_dfn，不改变prior/solver/观测。claim原子持久化后才调用runner；同分片flock互斥，终止记录不可覆盖，旧未完成claim计interrupted、不重跑；配置异常停止其分片。完整压缩轨迹/观测与失败traceback保留。全部终止ID校验后只合并成功样本，train_ids/validation_ids为全局候选ID，经candidate_ids映射至行号；ready_for_training只表示两个子集非空，不表示科学验收。CLI prepare-simulations/collect-simulations与CPUcompute薄worker为唯一入口，真实电芯切分已落实，作业37614执行中。
- 训练器于2026-10-09交付审阅、2026-10-13**用户签署批准并已执行**（签署只授权不排期，提交时机由用户决定，用户随后以作业38056执行了登记配方；`configs/sbi_0p1c_posterior.json` 为 `approved=true`/`training_allowed=true` 并填入授权记录，校验器仍在任何torch代码之前检查这三项）：`sbi_0p1c_training` 同时校验冻结数据集（文件集/哈希/ID覆盖/非连续候选ID映射/有限theta/成功条件化）并训练200D→11D SNPE/NSF（FCEmbedding 200→64；`validation_fraction=0`经外层200轮循环驱动sbi自身的`NPE_C._train_epoch`，加载配方照抄sbi的`v=0`路径），`sbi_0p1c_posterior`是唯一发布推理对象（盒先验交给sbi，物理区域`D_geom`+联合`D_OCV`事后掩码、绝不裁剪、泄漏比如实上报），`sbi_0p1c_posterior_eval`产出逐维描述量与阈值注释且`verdict_emitted: false`。CLI动作为train-posterior/evaluate-posterior，重导入延迟到动作分支内。重复输出拒绝覆盖、staging后原子发布。签署记录（含三条确认内容与两项附带决定：提交时机、训练后全量评估`max_evaluation_points` 512→4,975）见`.superpowers/specs/sbi_0p1c_trainer.md` §0，合同摘要见根AGENTS §3.3。
- `Sbi0p1cPosterior` 的两个工程不变量（2026-10-13 由失败作业发现，各配RED→GREEN测试）：(1) **设备归属**——包装器记录 estimator 所在设备，并在 `sample`/`sample_batched`/`estimator_log_prob`/`log_prob` 入口把调用方张量搬过去；sbi 的批量路径把条件直接送进 flow，CPU 的 `x` 落到 CUDA flow 上是硬 `RuntimeError`（作业38068）。(2) **条件分块**——`sample_batched` 按 `CONDITION_CHUNK=32` 分块调用 sbi；sbi `accept_reject_sample` 以 `num_accepted.min()` 跨全部条件推进，一次 4,975 列调用几乎不能推进（作业38072，日志的 `0.000%` 是它对被内存上限压到 20 样本的单批取 min，不是模型退化）。分块只决定多少条件同行，抽样分布不变，`max_sampling_time` 因此按块而非按整次评估计。
- `verify_training_run` 默认拒绝源码漂移；`accepted_source_drift` 是唯一的放行方式，逐文件、必须给非空理由，接受未漂移文件同样报错，运行 manifest 不被改写，理由与两份哈希进入报告 `source_verification`。**不重训**是 2026-10-13 的选择：重训在 `deterministic_algorithms: false` 下会换权重，是比漂移更大的变化。
- 抽样与对数密度的两个缺陷已修：`log_prob`/`estimator_log_prob` 现每个 (theta,x) 对返回一个值（sbi 的 `(1, batch)` 轴不再外泄，多余维度抛错）；`Sbi0p1cPosterior` 默认 `max_sampling_time=600` 秒/轮，因为 `DirectPosterior` 的盒外拒绝循环在 `None` 下永不退出，而 `build_estimator` 的零探针重建会把全部样本映射到盒外的原点——它只是 `load` 的模板，不可用于抽样。
- 训练运行期可观测性与可恢复性（2026-10-09 用户批准）：每轮向 stdout 与 `<output_root>/training.progress/epochs.jsonl`（逐条 fsync）写一行损失/耗时；每 `checkpoint_every_epochs` 轮把网络/优化器状态、损失序列、RNG 状态、estimator spec 与 seed 原子重写为 `training.progress/checkpoint.pt`。该目录是某一次尝试的审计痕迹，位于发布目录之外、不进入已发布工件，失败时保留且重试时拒绝复用；`resume_supported` 恒为 false，无任何读取路径（恢复必须逐位重现 sampler 的 RNG 流，否则不再是登记配方，属另行决定）。`estimator.pt` 仍是已发布工件的权威末轮权重；快照落在每个完整间隔上，登记配方（200轮/间隔10）的最后一份正好也在第200轮，这份重复是有意保留的（`results/` 被 git 忽略，它是第二份权重）。授权分两级：`authorization_scope` 取 `registered_recipe` 或 `smoke`，后者必须显式给 `--epochs` 且不超过模块常量 `SMOKE_EPOCH_CAP=5`，因此冒烟授权无法被拉伸成正式配方。这是工程改动，不改动 loss/行/切分/权重。
- 2026-10-13工程收尾（不改动科学选择）：`source_sha256` 在训练开始前快照、发布前重算，差异记入 `source_drift_during_training`（此前的哈希描述的是发布时刻而非开始时刻，发现不了中途改动；`verify_training_run` 的 `enforce_source` 依赖开始时刻语义）；两份配置复制改为 flush+fsync 后原子发布（此前 `shutil.copyfile` 掉电可能留空文件）；`verify_training_run`/`evaluate_posterior` 新增 `config_path`/`training_config_path`，与运行目录发布的两份逐字节比对；report 新增 `device_identity`（GPU 型号/显存/驱动/cuDNN/CUDA、`deterministic_algorithms` 状态，未启用即如实记 false）；删除无人读取的 `validation.run_sbc` 与 `resources`。`results/11D/smoke*` 与 `configs/sbi_0p1c_training_smoke.json` 已退役删除，证据见 `results/11D/README.md`。
- sbi_0p1c_split与CLI split动作依据唯一configs/sbi_0p1c_real_split.json生成整电芯开发/验证/测试清单，保留未编码记录和备注、校验观测哈希与协议前缀/完整RPT身份、审计阶段和阶段对覆盖；不移动或复制源数组，不依赖作者scratch/旧权重/prior。输出staging后发布且拒绝覆盖；比例及具体ID以根合同/配置为准，真实曲线不直接参与参数监督训练。
- `sbi_0p1c_real_identification`（作业38078）把已发布posterior接到真实观测：`load_config` 先校验 `approved`/`training_allowed=false`/`replace_failed_candidates=false`/`base_config_sha256`，再把本文件与 `sbi_0p1c_physical_prior.json` 合并，**base 是协议/prior/观测的唯一权威**，本文件不得复写；`select_observation` 只用 `sbi_0p1c_split` 的 owner 表按登记规则（`piece`+`nominal_checkpoint_cycles`，取最小 cell id）选芯，把 `expected_cell_id` 当护栏、逐字段比对 `report.json` 与 `records.csv` 行、校验观测 SHA 后才编码，绝不看曲线挑电芯；`posterior_sampler` 复用 `Sbi0p1cPosterior.load`；`identify` 要求全部抽样与 posterior 均值都在联合物理域内（`domain_diagnostics`），均值出域即报错而不在此修补，再取均值 + `spread_dimension` 上两个分位的最近抽样作为三个正向坐标；`run_forwards` 逐行调用既有 `run_dfn`，solver/协议来自 base。**真实曲线不是有11D真值的NSF训练对**：重合度好只说明这条0.1C曲线可被该先验内的某点复现，区分不了“参数正确”与“恰好复现”，未识别维（`D_e`/`sigma_e`/`log10_R_f`）在此读作 prior 而非数据。报告固定 `parameter_truth_available: false`、`verdict_emitted: false`，产物 staging 后原子发布、拒绝覆盖，证据见 `results/11D/real_identification/` 与根AGENTS §3.3。
- `sbi_0p1c_closed_loop`（2026-10-13 新增，作业38121）把同一闭环扩到**全部 401 条**编码曲线并出指标汇总。与 `sbi_0p1c_real_identification` 是**两个职责、两份预算**，不是同一入口的两个模式：单曲线版按登记规则锁定一条曲线并冻结 `piece`/`expected_cell_id`，本模块则要求 `identification.piece == "all"`、按 `records.csv` 登记顺序取每一条 `encoded_not_inferred` 行（`enumerate_observations` 逐条比对 `report.json` 字段、源成员与观测 SHA，4 条未编码记录只保留原因不作修补），**按曲线本身的观感挑入选或排除都会被拒绝**。协议不额外推断：登记成员路径 `<prefix>/<prefix>_<cell>.csv` 的前缀就是该电芯到本圈的协议史，`protocol_of` 取该圈对应的字母（对全部 405 行核验 `prefix == history[:k+1]`，0 处不符）。抽样用 `sample_batched` 按 `condition_chunk`（默认32）分块，某块抛错时**降级为逐列重试**，因此 sbi 的 `num_accepted.min()` 跨条件卡死只会拖慢而不会让整批作废；仍失败的曲线记入 `failures.csv` 并计数，**不补抽、不替换**。`failures.csv` 收录**每个阶段**的所有非 ok 记录：`posterior_sampling`、`forward_coordinate_selection`、以及正向求解失败 `forward_solve`（带 `label` 列，因为同一曲线按标签可失败多次）；正向失败同时以 `status=failed` 整行留在 `metrics.csv`。每条曲线 3 次正向（均值 + `theta_p_init` 10%/90% 分位抽样）加 1 次共享参数基线；基线取各曲线 posterior 均值的逐维均值，出域时退回距其最近的单曲线均值并登记 `mode`/`source_index`，**基线是本次运行的派生量，不是新拟合、新先验或新预算**。汇总按 overall/分片/圈数/协议四组给出 median 与 q10–q90，`verdict_emitted: false`、`parameter_truth_available: false`、`acceptance_threshold: null`，开发片按片单列（38078 已用过其中一条，**不是盲测**）。正向经 `multiprocessing` spawn 池并行（每 worker 重建 PyBaMM 模型，`maxtasksperchild=64` 限内存），单次失败只影响该 (曲线,标签)。产物 `results/11D/closed_loop/`，`summary.json` 不带自身哈希表、`manifest.json` 收全量 `files_sha256`。**作业38121 结果**（CPUcompute/c9，`00:57:31`）：1604 次求解 1598 成功 / 6 失败——2026-10-14 按 `metrics.csv` 复核为 `posterior_draw_high` 5 次、`posterior_draw_low` 1 次（cell 22 / 200 圈）；历史原因记录为 `'Event exceeded in initial conditions'`（起点已越过 2.5 V），以 `status=failed` 整行留在 `metrics.csv`；**38121 发布时 `failures.csv` 只登记"从未走到正向"的曲线，故该文件为 0 行**——这不代表零失败，6 条在 `metrics.csv` 里。此分工已按用户决定在代码中修正（`forward_solve` 记录写进 `failures.csv`，`forward_solves_failed` 与文件读同一来源），**但已发布的 38121 产物不改写、不重跑**，因此那份 `failures.csv` 仍是表头-only，须按本节说明读。全 Q RMS 中位 `posterior_mean` 57.4 / `draw_low` 27.0 / `draw_high` 31.3 / 基线 60.4 mV，均值是三者最差且随圈数单调变差（46.6→62.3 mV）；基线只在 100/200 圈反优于均值。
- 诊断可辨识性、独立模拟覆盖和真实Q–V predictive后再发布posterior；弱辨识维度保留不确定性，不静默冻结/改维度。
- 7D Li2025 对数坐标三角信息先验及 LAM/kcr 参数律保持不变；Joule 跨电芯共享/分层结构待确认。LLI/LAM 缺测按通道独立掩码处理，不借用 VITO 标签。Joule 的 2C/10 s/SOC 分组 R 适配器和参考值仍待验证。
- `JouleMj1SevenDPrior`实现原七个独立log10三角边际的Torch Distribution，event_shape=(7,)、batch_shape=()；显式注入Torch Generator，sample/log_prob/support/mean/variance只使用原登记顺序和数值。众数不当作均值，log_prob针对log10坐标，不附加物理单位Jacobian。原分布保留float64；sbi0.26.1的process_prior会包装为float32，某些端点往返后可能在原支撑外，保持严格域判断，不裁剪或放宽边界。当前验证范围仅Torch2.11.0+cu128/sbi0.26.1的CPU数学与接口，未验证GPU、训练或DFN。
- 不将逐RPT有效11D变化自动视为已辨识7D动力学。公开名义协议不是连续真实ageing时序，未知空档/准备状态/RPT退化不猜测为零。

## 4. 路径、债务与后线

输出目录使用固定流程名或稳定语义名，并由 `sbi_0p1c_observation.validate_output_root` 拒绝含日期/时间戳运行标识的路径组件。一次性运行可用 Slurm 作业号标识；时间写入 manifest 元数据。当前 SBI_0.1C 历史检查点目录按其用途命名，具体索引见 `results/11D/README.md`。

默认数据目录为 `data/LG_MJ1/`，标准观测目录为 `data/LG_MJ1/observations/`，模拟、训练与评估结果目录为 `results/11D/`；轻量入口为 `scripts/sbi_0p1c.py`，默认使用新物理先验配置。`prior`/`explore` 操作只进行数学抽样或静态检查；`explore`、`split` 使用 `--observation-root` 读取已登记观测，默认跟随 `--data-root/observations`；`prepare` 将编码结果发布到 `--data-root/observations`，`register`/`prepare` 都必须显式提供 `--extracted-root`。来源审计位于 `results/7D/source_audit/discharge_source_audit`，不得读取 verification 中的本机路径。作者来源 SHA 仅作 provenance 登记，运行不依赖 scratch 中的源码；只有旧 VITO 模型存在时才对其只读校验。继续核验来源身份、分卷和成员；输出暂存后发布，失败时不留半成品。永久解包布局尚未确定，历史解包缓存未迁移或删除。

VITO 的 1C 模型、raw-flow BOL、masked likelihood、exposure 及 DVA 的**实现**（`mj1_*.py`、`vito_observation.py`、`sbi_engine.py` 等）已于 2026-10-13 退役；保留的是它们的**数据/结果**与科学边界记录，不作为 Joule 默认。旧模型 theta_p prior 约 0.193 属历史 provenance，新 proposal 下界 0 从不取自该值。唯一残留的运行时接触点是 `scripts/sbi_0p1c.py` / `run_sbi_0p1c_dfn_pilot.py` 对 `data/VITO_MJ1/inference_MJ1_new_200.pkl` 的**只读存在性/哈希核验**，不是加载推理。

**2026-10-13 退役（surrogate/Oxford 校准线）**：`run_surrogate_calibration.py`、`surrogate_result_index.py`、`visualize_sampling_shard.py`、`oxford_cp_window_comparison.py` 及对应四个测试已删除。判据是依赖审计：这四个模块在测试之外零消费者（`run_surrogate_calibration` 只被同样已死的 `visualize_sampling_shard` 引用），且不属于根§1/data §1 保护的 legacy 回归。它们是 Oxford/VITO 时代的代理模型标定线，根§4 已判定不套用 Joule。恢复：`git checkout <父提交> -- src/calibration/{run_surrogate_calibration,surrogate_result_index,visualize_sampling_shard,oxford_cp_window_comparison}.py tests/test_{surrogate_calibration,surrogate_result_index,visualize_sampling_shard,oxford_cp_window_comparison}.py`。连带后果：原 `configs/posterior_sampling_config.json` 已于后续清理移除；`configs/AGENTS.md` 当前章节结构为 §1–§6（无 §3.2）。相邻的 `run_single_comparison`/`run_sequential_calibration`/`plot_predictive_check` 在**第一轮**仍有活性消费者（含 `slurm/run_single_comparison.sbatch`），当时未删；它们在**第二轮**随旧闭环线整体退役。

**2026-10-13 退役（前 Joule 实现，第二轮）**：`src/calibration/` 除 `__init__.py` 与本文件 §1/§3 列出的 15 个 `sbi_0p1c_*.py` 外全部删除（17 个文件，含 `mj1_*.py`、`sbi_engine.py`、`vito_observation.py` 与第一轮留下的上述三个），对应 `scripts/`、`slurm/` 与测试同步退役。判据同第一轮：AST 求被测模块 → 求跨 `src/scripts/slurm/configs/data` 的消费者集合 → ⊆ 删除集合者判死；套件删除前后全绿，故"过期"按"被测主体已死"定义。逐组清单、data/ 断链登记与恢复命令见根 `AGENTS.md` §6.4。当前运行主线仍为SBI_0.1C，新增7D先验适配为独立实验性组件，不恢复旧VITO校准线。

## 5. 验证与卫生

轻量验证命令：`PYTHONPATH=src:. python -m pytest tests/test_sbi_0p1c_*.py -q`。初始状态检查只处理模型参数/初始条件，禁止实际求解；CLI 使用不含 scratch 或旧权重的隔离检出和合成 fixture。

7D先验适配的独立组件检查：`PYTHONPATH=src:. python -m pytest tests/test_joule_mj1_7d_prior.py -q`，仅数学/接口，不生成DFN训练集或训练posterior。

DFN耗时计算只经CPUcompute；结束预算不自动重跑。新增联合采样应测试顺序/分布/几何/OCV域/可复现性与解码，不能只测shape。命名、状态、及时清理继承根AGENTS，不积累重复CLI或一次性审查测试。

（已退役，2026-11-09 删除）固定条件候选前向入口原为`scripts/joule_mj1_7d_simulate.py`，唯一合同`configs/joule_mj1_7d_simulation.json`。父8候选运行40196已终态并关闭预算；`rpt_batch_diagnostic`的40305只验收candidate5的一批四步，亦已关闭，不放行完整候选。`candidate_trajectory_verification`复用同一adapter/轨迹循环，只从原RPT100锚点重新组装已登记candidate5，0旧状态续接，新范围的默认门关闭；用户随后call_5dc056批准的40318已完成固定点并关闭预算，原授权保留但执行门关闭；同job编码已终态后补齐，不恢复父/40305预算或自动成为训练集。未关联的原生IC诊断仍需在数据准入政策中处理。claim、接受态/NPZ、raw容量/R/mask与失败诊断沿原writer保留；候选失败不重试或补抽，存储/全局异常停止。运行状态、预算与源码准备证据见[唯一结果索引](../../results/7D/degradation_priors/joule_mj1_7d_simulation/README.md)，不从旧授权推断新执行权限。

`joule_mj1_7d_observation.py::build_cell_1_7d_difference_observation`实现用户call_95042a95896b42c495e53f59586f903a批准的488维确定性差分，复用现有comparison核验source/模型轴与pulse资格，独立返回raw506和difference488、source/prediction/paired mask、Ah/ohm及reference/SOC元数据。当前源loader成功时三轴全可用，缺失源值拒绝；预测target或对应reference缺失时仅屏蔽实际依赖项。6项新增替身和既有comparison84项检查通过；对已完成四作业JSON的纯后处理覆盖506/488配对项且全部有限，未新增模型/solver/IC/积分。两表征不能叠加计分；该算子不生成noise/cov/loss，也不授予训练权限。工作差异与网络接口的后续授权见下文，40196原执行快照不改写。

`joule_mj1_7d_training.py`的working-error准备已交付：`build_working_error_model()`生成488维float64四块DKDᵀ及可复用Cholesky，`WorkingErrorModel.sample()`显式消费调用方np.random.Generator；三幅度情景、无jitter/拟合残差选场景，测量校准/真实参数资格false。8项新增数学组件与6项既有观测检查通过，三情景实际Cholesky/复现/幅度平方缩放核验通过；该历史工作误差阶段不含网络/trainer/训练或posterior执行，后续接口与trainer范围见下段。唯一统计合同为configs/joule_mj1_7d_posterior.json。

用户call_3a5a5d3d8f3e44d18965aef45cb274fe已批准7D名义R工作代理、base协方差固定白化与SNPE-C/NSF接口开发；权威配方仍在`configs/joule_mj1_7d_posterior.json`。`joule_mj1_7d_training.py`负责误差/前处理与network builder；用户`call_3e9b7ac5c0b04a15a77c119edb7bebbb`另批准的候选级冻结/读取、NPE_C round-0条件NLL与Adam固定epoch trainer已交付，训练/验证先按候选ID分组再合成增广，末批不丢行，验证只记录且固定保留末轮权重。`joule_mj1_7d_posterior.py`负责显式情景包装及权重/前处理工件保存加载；严格加载state_dict与共享base因子，构造只保留两条训练行。保存的顶层 `network_recipe` 保持注册的 128/5/128；`resolve_trained_network_recipe()` 是容量调度宽度的唯一解析入口（少于 128 个候选时为 32/3/32），显式传入非整数 `n_train_candidates` 直接报错，不再静默回退。工件 metadata 同时写入 `effective_network_recipe`，加载时与配置重算值比对；旧工件缺少该字段时按配置与 trainer metadata 重建。base Cholesky 比较使用 `1e-12` 绝对容差而不是逐位相等，因为跨节点/BLAS 可差 1 ULP。释放门新增 `validation_improvement`：启用 early stopping 时，选中 epoch 必须 ≥2，否则 `training_release_allowed=false`。失败训练保留逐epoch日志、原trace和已完成情景，不提供resume。source_matched=false，四块误差情景不混合；候选清单/准入、超参/设备与实际执行仍未批准；训练/真实后验调用必须独立授权，不能由网络构建或替身检查推导授权。验证及边界见[trainer接口审计](../../results/7D/degradation_priors/joule_mj1_7d_trainer_audit.json)。

## 5a. 已退役：7D 辨识路线 A（固定摘要 + GP/MCMC，2026-11-09 删除）

`joule_mj1_7d_summary.py`把注册的488D差分投影为固定19维线性摘要（容量检查点/斜率、RPT容量、0.5C脉冲均值与SOC跨度、0.1C脉冲均值）。算子无自由参数、不在真实曲线上拟合；working-error协方差按同一线性算子精确投影。缺失通道只使接触它的特征失效，不污染其他特征。`joule_mj1_7d_gp.py`在训练候选上拟合逐维GP（constant×Matern2.5+white），用有界随机游走Metropolis在log10先验支撑内采样；似然按对角GP方差+投影working-error方差处理，明确登记为近似而非精确likelihood。`scripts/joule_mj1_7d_identify.py`接受外部19维摘要或`--observations`（由`build_source_difference_488`从冻结cell-1快照生成source-side 488D差分），不读取真实曲线拟合超参；合同`configs/joule_mj1_7d_identification.json`默认`execution_approved=false`。2026-11-06在40543+40614的42训练/8验证候选上只读核查：GP验证RMSE/基线均值0.40（19维中17维优于基线）。闭环后验仿真对比由`scripts/joule_mj1_7d_select_posterior_draws.py`（均值+q10/q90最近样本行）、`scripts/joule_mj1_7d_posterior_forward.py`（复用`run_forward_draw`）与`scripts/joule_mj1_7d_posterior_compare.py`（预测488D→19D摘要对比）组成；三draw只是描述性范围，不是posterior coverage。单RPT模式（`--rpt-cycle`）复用同一GP/MCMC，输入为逐圈容量历史加该RPT的容量/脉冲子集；40811（RPT400，11维）显示SEI两维仍收窄（sd比0.15/0.50），LAM/plating仍先验主导。

`joule_mj1_7d_interval.py` 的相邻 RPT 路线使用 95 维区间特征：两端 RPT 绝对容量与容量差、10 点归一化 Q–V 起止/差值、区间内 20 点逐圈容量（按起点容量归一）、区间长度、相邻 11D 后验均值、脉冲 span/变化。11D 特征使用实际 posterior std（start/end；delta 用平方和）而不是统一的 0.5，避免把可用信息压平。全局 GP/MCMC 后验在注册 prior 下仍不能把 LAM_PE/LAM_NE 收窄到一个数量级；不得把这些维度报告为已辨识。`scripts/joule_mj1_7d_interval_identify.py --lam-prior-width W` 提供独立的文献数量级 prior 情景（当前对 k_dead、LAM_PE、LAM_NE、k_cr 取 Table-3 众数 ±W decade），结果必须标记 `prior_scenario`，不能与注册 prior 结果混同。`--anchor-candidate <id>` 提供显式局部 trust-region 模式：采样域为注册 prior ∩ 已完成候选支撑 ∩ 锚点 ± 半宽，结果标记 `posterior_kind=local_trust_region_around_validated_p2d_anchor`、`global_identification=false`。它用于局部 refinement 和闭环验证，不是全局 7D 参数真值或可辨识性结论。锚点候选须先有完整 P2D 轨迹证据。

## 6. 11D/7D 闭环的当前缺口

M/D/H 恒流老化区间已存在实验性 7D 权重与开发后验摘要（`model/7D/joule_mj1_7d_interval_model_corrected/` 与 `results/7D/interval_posterior/formal_seed7_corrected/`，非盲测、无真值），相邻 RPT+MSCC 单电芯热加载演示 `47423` 也已打通，核心前置现状与剩余缺口如下：
1. **MSCC 协议专属 7D 全局区间训练依 §5.2 保持冻结（已完成 5 圈 `47606` 与 100 圈 `47609/47610` 预检对比）**：预检支持顺序及 `--prepare-design`/`--sample-index`/`--aggregate` 单核 Slurm 数组分片；40 样本在 5 圈与 100 圈下均完成 `39/40`（`early_cv_triggered=0/39`）。延长至完整 RPT 100 圈后，`sei_lithium_diffusivity` SNR 提高 `5.75×`（`0.2686 → 1.5450`，`post/prior std 0.9659 → 0.5575`），`inner_outer_sei_partial_molar_volume` 升至 `0.9779`（`0.7334`）；但 5 个非 SEI 弱维仍 >99.95% 先验主导（`SNR <= 0.036`，`positive_lam_rate` 仍因 25 °C 正极应力远低于 `375 MPa` 临界应力而精确为 `0.0`，`plating_rate_constant`–`negative_lam_rate` 共线性达 `+0.8957`，条件数 `2.589e12`）。依据 [joule_mj1_7d_mscc_interval_contract.md](joule_mj1_7d_mscc_interval_contract.md) §5.2，严禁盲目放大 Track B 全局 7D 训练或收缩/冻结该 5 维不确定度，后续须保留完整先验分布（如 Track A 粒子滤波 / 仅对 SEI 两维做 MSCC 后验收缩）。
2. **跨电芯 388D→11D 终点 SBI 已打通 zero-shot 与真实 `0.1C` P2D 回放验证**：针对 `47593` 的 6 维近常量放大与验证集第 5 奇异模态 `+6.573σ` 跨芯外推，[47605](../../results/MSCC/README.md#47605-缩放噪声屏蔽svd-秩-5-与目标电芯轻量微调消融) 后进一步通过白化 SVD 秩-2 + 条件噪声 `0.15` + dropout `0.1`（`47683/47686`, `stage1b_svd2_w_n015_d01`）将 zero-shot `val/test NLL` 降至 `1.4365 / 1.5232`（`raw_phys 0.832–0.885`），纯 `_embedding_net`（`34,240` 参数）`N=150` 测试芯微调降至 `1.3306±0.0479`（`47695`, `117/117`）；`0.1C RPT200` 真实 P2D 回放（`47711`/`47699`, `21/21`）将测试芯均值电压 RMSE 由 `68.38 mV` 降至 `35.54 mV`（zero-shot）/ `33.15 mV`（`emb_full N=150`），仍保留 `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
3. **Track A SEI 2D 粒子滤波与实景 P2D 锚点同化闭环已验证**：[TwinEstimator.update](../twin/posterior.py) 已切换为粒子似然加权与单调锚点钳位，`21D` / `negative_electrode_potential_v` 迁移已由回归测试覆盖；在此基础上，[joule_mj1_mscc_track_a.py](joule_mj1_mscc_track_a.py)（及 CLI [scripts/joule_mj1_mscc_track_a.py](../../scripts/joule_mj1_mscc_track_a.py)、单核 Slurm 数组脚本 [worker](../../slurm/joule_mj1_mscc_track_a_array.sbatch)/[汇总](../../slurm/joule_mj1_mscc_track_a_aggregate.sbatch)）实现因子化 Rao-Blackwellized 更新（仅用零 oracle 外部观测量收缩 SEI 两维并保留 5 维先验，经 `TrackAClosedLoopCoordinator` 接入 `TwinEstimator` 与 `ResidualModel`）。集群 `47650_[0-31] + 47651` 已完成 `cell_8` RPT200→300 `47423` 实景 P2D 锚点 32 粒子 100 圈同化（`32/32`, `ESS=18.464`, SEI `post/prior=0.7285 / 0.6083`, `90% CI` 覆盖目标 `z=-0.811 / +0.961`, 5 弱维 `0.9768–1.0106`, Twin `SOH=89.167%±0.269%`）；仍待接入真实电芯多圈 MSCC 实测数据与硬件噪声 / `q95-q05` 实验尺度标定（`parameter_truth_available=false`、`weak_dimensions_contracted=false`、`noise_calibrated_from_hardware=false`）。

后续新训练/后验/SBC/MSCC 7D 扩展应统一先确定协议统计合同与资源范围，避免混用旧区间规则。
