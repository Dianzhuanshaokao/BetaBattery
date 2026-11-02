# 校准模块规范（src/calibration/）

## 1. 当前职责与状态

主线是 Joule LG_MJ1 25°C 的 SBI_0.1C：新 SNPE/NSF 识别名义100–500圈 RPT 的11D当前有效参数。不是调用旧1C权重得到新鲜BOL，也不是已识别7D ageing。

`joule_mj1_7d_prior.py`另提供实验性7D Torch先验适配，仅复用唯一注册JSON及`load_li2025_7d_prior()`，供后续7D SBI接口使用；当前没有7D训练器、posterior或识别后闭环。此组件不改变本节11D已执行合同。

用户call_16f310a18bfd4400b0d5c2072b5068b8批准单电芯7D首版固定条件目标和候选工厂/接口开发：固定RPT100 joint draw942与显式物理初态坐标，逐φ重算其派生库存，从同一参数锚点运行既有条件轨迹；不以基准候选的演化state替换新φ的初态。`joule_mj1_7d_simulator.py::simulate_cell_1_7d_candidate`已交付experimental单候选接口，输入为显式7D向量；每次公开builder重组参数后从RPT100锚点调用既有全窗轨迹与raw容量/R预测，不接收native/checkpoint。接口保留未模拟前缀、条件身份及未传播11D/h不确定性的标记，不选择采样设计或定义误差、R似然与网络。5项新增替身回归通过（并与既有comparison/trajectory共143项通过），0真实新模型/IC/积分；实际候选调用或训练仍须独立预算，不据此称posterior完成。

当前权威实现按流程收拢：`sbi_0p1c_observation.py` 负责来源登记与 Q–V 编码，`sbi_0p1c_prior.py` 负责 prior、参数坐标解码和初态映射，`sbi_0p1c_simulation.py` 负责 DFN、pilot、正向诊断和候选模拟，`sbi_0p1c_training.py` 负责冻结数据集校验与 SNPE/NSF 训练。posterior/evaluator、split、region exploration、real identification、closed loop 保持独立职责。旧 `intake`、`preparation`、`initial_state`、`dfn_pilot`、`diagnostics`、`dataset` 模块仅保留兼容转发，不再承载算法。

完成405条来源登记、401条观测编码及64候选原作者box诊断。联合prior与准平衡初态通过既有检查；新prior作业37226的32/32候选完成实际DFN初始化和完整命名CC-CV终止，无几何/起始过压/采样反向。实测经验包络32.7%，模型适用性/11D可辨识性未验收；本小批预算已结束，不自动放量。**2026-10-13 已交付并执行**：训练作业38056、posterior评估作业38073；这只是**权重与逐维描述量**，Joule 7D 标定、模型适用性与11D可辨识性仍未交付。同日 `sbi_0p1c_real_identification` 以作业38078首次合上“实测→反演→正向”闭环（development cell 1 第100圈，3次DFN，全Q RMS 33.1–46.1 mV）——真实曲线无11D真值，同样不构成验收。根AGENTS §3/§4是参数权威，不在此复写范围表。

## 2. 11D与初始状态

- 固定lg_mj1_spec的OCP、几何、孔隙率和浓度等；eps_s仍待识别。坐标顺序与log10标记保持11D，D_e/sigma_e是函数倍率。
- 新物理先验是作者 box 在 `eps_s_n≤0.73`、`eps_s_p≤0.64` 和 `2.5≤Up(theta_p)-Un(theta_n)≤4.2V` 约束下的联合条件分布；不裁剪抽样，也不将两个 theta 分别改为独立均匀分布。
- 准平衡等效初始状态：均匀固相c_s,max×theta、电解液1200mol/m³、298.15K；电势代数求解，不用initial_soc/硬赋4.2V覆盖theta，不补充未证实的充电或静置历史。
- configs/sbi_0p1c.json和pilot.json保留原作者box/已完成37206预算，不能就地改哈希或再次自动提交。新prior v1登记在configs/sbi_0p1c_physical_prior.json，默认不授权计算；用户独立批准configs/sbi_0p1c_physical_pilot.json的32候选/seed1小批forward，绑定候选和源码，失败不补抽。采样与解码均检查联合域，有限proposal预算耗尽即报错，不改变prior。起始带载V、电流方向、带符号电荷积分和命名终止是独立forward诊断；正式模拟数量与切分的后续确认见根AGENTS §3.3；作业37614已于2026-10-08按用户指定资源（c6、每节点48并发、单模拟1核）提交并在c6执行，训练与sample48重放未执行。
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
- 训练器于2026-10-09交付审阅、2026-10-13**用户签署批准并已执行**（签署只授权不排期，提交时机由用户决定，用户随后以作业38056执行了登记配方；`configs/sbi_0p1c_training.json` 为 `approved=true`/`training_allowed=true` 并填入授权记录，校验器仍在任何torch代码之前检查这三项）：`sbi_0p1c_training` 同时校验冻结数据集（文件集/哈希/ID覆盖/非连续候选ID映射/有限theta/成功条件化）并训练200D→11D SNPE/NSF（FCEmbedding 200→64；`validation_fraction=0`经外层200轮循环驱动sbi自身的`NPE_C._train_epoch`，加载配方照抄sbi的`v=0`路径），`sbi_0p1c_posterior`是唯一发布推理对象（盒先验交给sbi，物理区域`D_geom`+联合`D_OCV`事后掩码、绝不裁剪、泄漏比如实上报），`sbi_0p1c_posterior_eval`产出逐维描述量与阈值注释且`verdict_emitted: false`。CLI动作为train-posterior/evaluate-posterior，重导入延迟到动作分支内。重复输出拒绝覆盖、staging后原子发布。签署记录（含三条确认内容与两项附带决定：提交时机、训练后全量评估`max_evaluation_points` 512→4,975）见`.superpowers/specs/sbi_0p1c_trainer.md` §0，合同摘要见根AGENTS §3.3。
- `Sbi0p1cPosterior` 的两个工程不变量（2026-10-13 由失败作业发现，各配RED→GREEN测试）：(1) **设备归属**——包装器记录 estimator 所在设备，并在 `sample`/`sample_batched`/`estimator_log_prob`/`log_prob` 入口把调用方张量搬过去；sbi 的批量路径把条件直接送进 flow，CPU 的 `x` 落到 CUDA flow 上是硬 `RuntimeError`（作业38068）。(2) **条件分块**——`sample_batched` 按 `CONDITION_CHUNK=32` 分块调用 sbi；sbi `accept_reject_sample` 以 `num_accepted.min()` 跨全部条件推进，一次 4,975 列调用几乎不能推进（作业38072，日志的 `0.000%` 是它对被内存上限压到 20 样本的单批取 min，不是模型退化）。分块只决定多少条件同行，抽样分布不变，`max_sampling_time` 因此按块而非按整次评估计。
- `verify_training_run` 默认拒绝源码漂移；`accepted_source_drift` 是唯一的放行方式，逐文件、必须给非空理由，接受未漂移文件同样报错，运行 manifest 不被改写，理由与两份哈希进入报告 `source_verification`。**不重训**是 2026-10-13 的选择：重训在 `deterministic_algorithms: false` 下会换权重，是比漂移更大的变化。
- 抽样与对数密度的两个缺陷已修：`log_prob`/`estimator_log_prob` 现每个 (theta,x) 对返回一个值（sbi 的 `(1, batch)` 轴不再外泄，多余维度抛错）；`Sbi0p1cPosterior` 默认 `max_sampling_time=600` 秒/轮，因为 `DirectPosterior` 的盒外拒绝循环在 `None` 下永不退出，而 `build_estimator` 的零探针重建会把全部样本映射到盒外的原点——它只是 `load` 的模板，不可用于抽样。
- 训练运行期可观测性与可恢复性（2026-10-09 用户批准）：每轮向 stdout 与 `<output_root>/training.progress/epochs.jsonl`（逐条 fsync）写一行损失/耗时；每 `checkpoint_every_epochs` 轮把网络/优化器状态、损失序列、RNG 状态、estimator spec 与 seed 原子重写为 `training.progress/checkpoint.pt`。该目录是某一次尝试的审计痕迹，位于发布目录之外、不进入已发布工件，失败时保留且重试时拒绝复用；`resume_supported` 恒为 false，无任何读取路径（恢复必须逐位重现 sampler 的 RNG 流，否则不再是登记配方，属另行决定）。`estimator.pt` 仍是已发布工件的权威末轮权重；快照落在每个完整间隔上，登记配方（200轮/间隔10）的最后一份正好也在第200轮，这份重复是有意保留的（`results/` 被 git 忽略，它是第二份权重）。授权分两级：`authorization_scope` 取 `registered_recipe` 或 `smoke`，后者必须显式给 `--epochs` 且不超过模块常量 `SMOKE_EPOCH_CAP=5`，因此冒烟授权无法被拉伸成正式配方。这是工程改动，不改动 loss/行/切分/权重。
- 2026-10-13工程收尾（不改动科学选择）：`source_sha256` 在训练开始前快照、发布前重算，差异记入 `source_drift_during_training`（此前的哈希描述的是发布时刻而非开始时刻，发现不了中途改动；`verify_training_run` 的 `enforce_source` 依赖开始时刻语义）；两份配置复制改为 flush+fsync 后原子发布（此前 `shutil.copyfile` 掉电可能留空文件）；`verify_training_run`/`evaluate_posterior` 新增 `config_path`/`training_config_path`，与运行目录发布的两份逐字节比对；report 新增 `device_identity`（GPU 型号/显存/驱动/cuDNN/CUDA、`deterministic_algorithms` 状态，未启用即如实记 false）；删除无人读取的 `validation.run_sbc` 与 `resources`。`results/SBI_0.1C/smoke*` 与 `configs/sbi_0p1c_training_smoke.json` 已退役删除，证据见 `results/SBI_0.1C/README.md`。
- sbi_0p1c_split与CLI split动作依据唯一configs/sbi_0p1c_real_split.json生成整电芯开发/验证/测试清单，保留未编码记录和备注、校验观测哈希与协议前缀/完整RPT身份、审计阶段和阶段对覆盖；不移动或复制源数组，不依赖作者scratch/旧权重/prior。输出staging后发布且拒绝覆盖；比例及具体ID以根合同/配置为准，真实曲线不直接参与参数监督训练。
- `sbi_0p1c_real_identification`（作业38078）把已发布posterior接到真实观测：`load_config` 先校验 `approved`/`training_allowed=false`/`replace_failed_candidates=false`/`base_config_sha256`，再把本文件与 `sbi_0p1c_physical_prior.json` 合并，**base 是协议/prior/观测的唯一权威**，本文件不得复写；`select_observation` 只用 `sbi_0p1c_split` 的 owner 表按登记规则（`piece`+`nominal_checkpoint_cycles`，取最小 cell id）选芯，把 `expected_cell_id` 当护栏、逐字段比对 `report.json` 与 `records.csv` 行、校验观测 SHA 后才编码，绝不看曲线挑电芯；`posterior_sampler` 复用 `Sbi0p1cPosterior.load`；`identify` 要求全部抽样与 posterior 均值都在联合物理域内（`domain_diagnostics`），均值出域即报错而不在此修补，再取均值 + `spread_dimension` 上两个分位的最近抽样作为三个正向坐标；`run_forwards` 逐行调用既有 `run_dfn`，solver/协议来自 base。**真实曲线不是有11D真值的NSF训练对**：重合度好只说明这条0.1C曲线可被该先验内的某点复现，区分不了“参数正确”与“恰好复现”，未识别维（`D_e`/`sigma_e`/`log10_R_f`）在此读作 prior 而非数据。报告固定 `parameter_truth_available: false`、`verdict_emitted: false`，产物 staging 后原子发布、拒绝覆盖，证据见 `results/SBI_0.1C/real_identification/` 与根AGENTS §3.3。
- `sbi_0p1c_closed_loop`（2026-10-13 新增，作业38121）把同一闭环扩到**全部 401 条**编码曲线并出指标汇总。与 `sbi_0p1c_real_identification` 是**两个职责、两份预算**，不是同一入口的两个模式：单曲线版按登记规则锁定一条曲线并冻结 `piece`/`expected_cell_id`，本模块则要求 `identification.piece == "all"`、按 `records.csv` 登记顺序取每一条 `encoded_not_inferred` 行（`enumerate_observations` 逐条比对 `report.json` 字段、源成员与观测 SHA，4 条未编码记录只保留原因不作修补），**按曲线本身的观感挑入选或排除都会被拒绝**。协议不额外推断：登记成员路径 `<prefix>/<prefix>_<cell>.csv` 的前缀就是该电芯到本圈的协议史，`protocol_of` 取该圈对应的字母（对全部 405 行核验 `prefix == history[:k+1]`，0 处不符）。抽样用 `sample_batched` 按 `condition_chunk`（默认32）分块，某块抛错时**降级为逐列重试**，因此 sbi 的 `num_accepted.min()` 跨条件卡死只会拖慢而不会让整批作废；仍失败的曲线记入 `failures.csv` 并计数，**不补抽、不替换**。`failures.csv` 收录**每个阶段**的所有非 ok 记录：`posterior_sampling`、`forward_coordinate_selection`、以及正向求解失败 `forward_solve`（带 `label` 列，因为同一曲线按标签可失败多次）；正向失败同时以 `status=failed` 整行留在 `metrics.csv`。每条曲线 3 次正向（均值 + `theta_p_init` 10%/90% 分位抽样）加 1 次共享参数基线；基线取各曲线 posterior 均值的逐维均值，出域时退回距其最近的单曲线均值并登记 `mode`/`source_index`，**基线是本次运行的派生量，不是新拟合、新先验或新预算**。汇总按 overall/分片/圈数/协议四组给出 median 与 q10–q90，`verdict_emitted: false`、`parameter_truth_available: false`、`acceptance_threshold: null`，开发片按片单列（38078 已用过其中一条，**不是盲测**）。正向经 `multiprocessing` spawn 池并行（每 worker 重建 PyBaMM 模型，`maxtasksperchild=64` 限内存），单次失败只影响该 (曲线,标签)。产物 `results/SBI_0.1C/closed_loop/`，`summary.json` 不带自身哈希表、`manifest.json` 收全量 `files_sha256`。**作业38121 结果**（CPUcompute/c9，`00:57:31`）：1604 次求解 1598 成功 / 6 失败——2026-10-14 按 `metrics.csv` 复核为 `posterior_draw_high` 5 次、`posterior_draw_low` 1 次（cell 22 / 200 圈）；历史原因记录为 `'Event exceeded in initial conditions'`（起点已越过 2.5 V），以 `status=failed` 整行留在 `metrics.csv`；**38121 发布时 `failures.csv` 只登记"从未走到正向"的曲线，故该文件为 0 行**——这不代表零失败，6 条在 `metrics.csv` 里。此分工已按用户决定在代码中修正（`forward_solve` 记录写进 `failures.csv`，`forward_solves_failed` 与文件读同一来源），**但已发布的 38121 产物不改写、不重跑**，因此那份 `failures.csv` 仍是表头-only，须按本节说明读。全 Q RMS 中位 `posterior_mean` 57.4 / `draw_low` 27.0 / `draw_high` 31.3 / 基线 60.4 mV，均值是三者最差且随圈数单调变差（46.6→62.3 mV）；基线只在 100/200 圈反优于均值。
- 诊断可辨识性、独立模拟覆盖和真实Q–V predictive后再发布posterior；弱辨识维度保留不确定性，不静默冻结/改维度。
- 7D Li2025 对数坐标三角信息先验及 LAM/kcr 参数律保持不变；Joule 跨电芯共享/分层结构待确认。LLI/LAM 缺测按通道独立掩码处理，不借用 VITO 标签。Joule 的 2C/10 s/SOC 分组 R 适配器和参考值仍待验证。
- `JouleMj1SevenDPrior`实现原七个独立log10三角边际的Torch Distribution，event_shape=(7,)、batch_shape=()；显式注入Torch Generator，sample/log_prob/support/mean/variance只使用原登记顺序和数值。众数不当作均值，log_prob针对log10坐标，不附加物理单位Jacobian。原分布保留float64；sbi0.26.1的process_prior会包装为float32，某些端点往返后可能在原支撑外，保持严格域判断，不裁剪或放宽边界。当前验证范围仅Torch2.11.0+cu128/sbi0.26.1的CPU数学与接口，未验证GPU、训练或DFN。
- 不将逐RPT有效11D变化自动视为已辨识7D动力学。公开名义协议不是连续真实ageing时序，未知空档/准备状态/RPT退化不猜测为零。

## 4. 路径、债务与后线

输出目录使用固定流程名或稳定语义名，并由 `sbi_0p1c_observation.validate_output_root` 拒绝含日期/时间戳运行标识的路径组件。一次性运行可用 Slurm 作业号标识；时间写入 manifest 元数据。当前 SBI_0.1C 历史检查点目录按其用途命名，具体索引见 `results/SBI_0.1C/README.md`。

默认数据目录为 `data/LG_MJ1/`，标准观测目录为 `data/LG_MJ1/observations/`，模拟、训练与评估结果目录为 `results/SBI_0.1C/`；轻量入口为 `scripts/sbi_0p1c.py`，默认使用新物理先验配置。`prior`/`explore` 操作只进行数学抽样或静态检查；`explore`、`split` 使用 `--observation-root` 读取已登记观测，默认跟随 `--data-root/observations`；`prepare` 将编码结果发布到 `--data-root/observations`，`register`/`prepare` 都必须显式提供 `--extracted-root`。来源审计位于 `results/joule_mj1/discharge_source_audit`，不得读取 verification 中的本机路径。作者来源 SHA 仅作 provenance 登记，运行不依赖 scratch 中的源码；只有旧 VITO 模型存在时才对其只读校验。继续核验来源身份、分卷和成员；输出暂存后发布，失败时不留半成品。永久解包布局尚未确定，历史解包缓存未迁移或删除。

VITO 的 1C 模型、raw-flow BOL、masked likelihood、exposure 及 DVA 的**实现**（`mj1_*.py`、`vito_observation.py`、`sbi_engine.py` 等）已于 2026-10-13 退役；保留的是它们的**数据/结果**与科学边界记录，不作为 Joule 默认。旧模型 theta_p prior 约 0.193 属历史 provenance，新 proposal 下界 0 从不取自该值。唯一残留的运行时接触点是 `scripts/sbi_0p1c.py` / `run_sbi_0p1c_dfn_pilot.py` 对 `data/VITO_MJ1/inference_MJ1_new_200.pkl` 的**只读存在性/哈希核验**，不是加载推理。

**2026-10-13 退役（surrogate/Oxford 校准线）**：`run_surrogate_calibration.py`、`surrogate_result_index.py`、`visualize_sampling_shard.py`、`oxford_cp_window_comparison.py` 及对应四个测试已删除。判据是依赖审计：这四个模块在测试之外零消费者（`run_surrogate_calibration` 只被同样已死的 `visualize_sampling_shard` 引用），且不属于根§1/data §1 保护的 legacy 回归。它们是 Oxford/VITO 时代的代理模型标定线，根§4 已判定不套用 Joule。恢复：`git checkout <父提交> -- src/calibration/{run_surrogate_calibration,surrogate_result_index,visualize_sampling_shard,oxford_cp_window_comparison}.py tests/test_{surrogate_calibration,surrogate_result_index,visualize_sampling_shard,oxford_cp_window_comparison}.py`。连带后果：`configs/posterior_sampling_config.json` 失去唯一产出者，现为零引用孤儿（见 configs/AGENTS §3.2）。相邻的 `run_single_comparison`/`run_sequential_calibration`/`plot_predictive_check` 在**第一轮**仍有活性消费者（含 `slurm/run_single_comparison.sbatch`），当时未删；它们在**第二轮**随旧闭环线整体退役。

**2026-10-13 退役（前 Joule 实现，第二轮）**：`src/calibration/` 除 `__init__.py` 与本文件 §1/§3 列出的 15 个 `sbi_0p1c_*.py` 外全部删除（17 个文件，含 `mj1_*.py`、`sbi_engine.py`、`vito_observation.py` 与第一轮留下的上述三个），对应 `scripts/`、`slurm/` 与测试同步退役。判据同第一轮：AST 求被测模块 → 求跨 `src/scripts/slurm/configs/data` 的消费者集合 → ⊆ 删除集合者判死；套件删除前后全绿，故"过期"按"被测主体已死"定义。逐组清单、data/ 断链登记与恢复命令见根 `AGENTS.md` §6.4。当前运行主线仍为SBI_0.1C，新增7D先验适配为独立实验性组件，不恢复旧VITO校准线。

## 5. 验证与卫生

轻量验证命令：`PYTHONPATH=src:. python -m pytest tests/test_sbi_0p1c_*.py -q`。初始状态检查只处理模型参数/初始条件，禁止实际求解；CLI 使用不含 scratch 或旧权重的隔离检出和合成 fixture。

7D先验适配的独立组件检查：`PYTHONPATH=src:. python -m pytest tests/test_joule_mj1_7d_prior.py -q`，仅数学/接口，不生成DFN训练集或训练posterior。

DFN耗时计算只经CPUcompute；结束预算不自动重跑。新增联合采样应测试顺序/分布/几何/OCV域/可复现性与解码，不能只测shape。命名、状态、及时清理继承根AGENTS，不积累重复CLI或一次性审查测试。

固定条件候选前向入口为`scripts/joule_mj1_7d_simulate.py`，唯一合同`configs/joule_mj1_7d_simulation.json`。父8候选运行40196已终态并关闭预算；`rpt_batch_diagnostic`的40305只验收candidate5的一批四步，亦已关闭，不放行完整候选。`candidate_trajectory_verification`复用同一adapter/轨迹循环，只从原RPT100锚点重新组装已登记candidate5，0旧状态续接，新范围的默认门关闭；用户随后call_5dc056批准的40318已完成固定点并关闭预算，原授权保留但执行门关闭；同job编码已终态后补齐，不恢复父/40305预算或自动成为训练集。未关联的原生IC诊断仍需在数据准入政策中处理。claim、接受态/NPZ、raw容量/R/mask与失败诊断沿原writer保留；候选失败不重试或补抽，存储/全局异常停止。运行状态、预算与源码准备证据见[唯一结果索引](../../results/degradation_priors/joule_mj1_7d_simulation/README.md)，不从旧授权推断新执行权限。

`joule_mj1_7d_observation.py::build_cell_1_7d_difference_observation`实现用户call_95042a95896b42c495e53f59586f903a批准的488维确定性差分，复用现有comparison核验source/模型轴与pulse资格，独立返回raw506和difference488、source/prediction/paired mask、Ah/ohm及reference/SOC元数据。当前源loader成功时三轴全可用，缺失源值拒绝；预测target或对应reference缺失时仅屏蔽实际依赖项。6项新增替身和既有comparison84项检查通过；对已完成四作业JSON的纯后处理覆盖506/488配对项且全部有限，未新增模型/solver/IC/积分。两表征不能叠加计分；该算子不生成noise/cov/loss，也不授予训练权限。工作差异与网络接口的后续授权见下文，40196原执行快照不改写。

`joule_mj1_7d_training.py`的working-error准备已交付：`build_working_error_model()`生成488维float64四块DKDᵀ及可复用Cholesky，`WorkingErrorModel.sample()`显式消费调用方np.random.Generator；三幅度情景、无jitter/拟合残差选场景，测量校准/真实参数资格false。8项新增数学组件与6项既有观测检查通过，三情景实际Cholesky/复现/幅度平方缩放核验通过；该阶段不含网络/trainer/训练或posterior执行，后续接口范围见下段。文件名不代表训练器已实现，唯一统计合同为configs/joule_mj1_7d_training.json。

用户call_3a5a5d3d8f3e44d18965aef45cb274fe已批准7D名义R工作代理、base协方差固定白化与SNPE-C/NSF接口开发；权威配方仍在`configs/joule_mj1_7d_training.json`。`joule_mj1_7d_training.py`负责误差/前处理与network builder，`joule_mj1_7d_posterior.py`负责显式情景的薄推断包装。source_matched=false，四块误差情景不混合；训练/真实后验调用必须独立授权，不能由网络构建或替身检查推导授权。

## 6. 7D闭环的当前缺口

网络builder与推断包装不是训练器；当前没有7D优化器循环、冻结训练数据/候选级切分、已发布estimator或真实后验P2D闭环证据。训练规模/超参、失败选择目标及训练/后验/SBC/P2D执行范围仍须在唯一统计合同中确认，不能沿用11D训练预算。全程重验和后续训练应冻结同一数值规则；旧40196轨迹与修复截止值后的新结果不能静默混合。纯JSON/源码预检可在执行批准前读取来源元数据；CLI实际执行必须先过独立授权门，预检不读取native状态或构造/运行DFN。
