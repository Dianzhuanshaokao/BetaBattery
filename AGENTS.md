# AlphaLIB（BetaBattery）工程规范

本文件是项目级数据边界、科学参数、强类型合同与开发规范的权威来源；根 `README.md` 解释流程和实际实施状态。2026-09-28 用户确认将主线切换为 **JOULE 提供的 LG INR18650-MJ1，25°C**。Issue #5 已按此同步 Stage A–F 主线与实施里程碑；此前 VITO 主线/“Joule 仅盲验证”安排为历史基线，现已被取代。Issue 保持开放，目标合同与已完成证据分别登记。

## 1. 主线、后线与完成状态

- 主数据入口为 `data/LG_MJ1/`，论文 DOI `10.1016/j.joule.2026.102343`；81 颗电芯、M/D/H 名义充电协议、500 圈与每 100 圈 RPT。当前主任务是 `SBI_0.1C`：从完整 CC-CV Q–V 识别老化 RPT 的 11D 当前有效参数。
- Joule 数据已用于开发，结果为 `Joule-adapted`，不再称同一数据集的外部盲验证。2026-10-07用户确认并已落实真实电芯57/12/12开发/验证/测试切分；同一电芯全部RPT同组，未来模型选择与最终评价用途隔离。各阶段协议数量平衡、全部两阶段协议对覆盖，不称完整历史或未知协议外推验收。
- `data/VITO_MJ1/` 退为后线：保留十颗 25°C 电芯的清洗、29 条 DVA 标签、稀疏观测、旧 1C pickle 与 BOL 证据（数据/结果层），供显式回归/后续研究。**2026-10-13 起这些证据的仓库内生产者与消费者代码已退役**：`src/calibration/mj1_*.py`、`sbi_engine.py`、`vito_observation.py`、`src/data_ingestion/` 的 8 个 `vito_*.py`、对应 scripts/slurm 及其测试已删除；`data/VITO_MJ1/process_vito_4tu.py` 与 `data/Oxford_Kokam/`、`LG_M50T/`、`XJTU/`、`Pouches/` 的处理脚本一并删除（见 §6.4）。不得移走、覆盖、混入 Joule 或把两来源同编号电芯当同一实体。
- VITO 45°C、Oxford/Kokam、LG M50T、XJTU、Pouches 等均非当前默认输入/参数源。旧代码默认值属于迁移差距，不反向定义主线。
- 已实现并试算：官方 Q–V 来源绑定、405 条清单、401 条编码、原作者 prior 的 64 个 DFN forward 诊断（作业 37206：60 个数值完成、4 个失败）。
- 已实现：§3 的版本化联合物理 prior 采样/解码、准平衡初态映射与静态检查、可移植 CLI；作业37226的新prior小批32/32完成实际DFN初始化和完整CC-CV命名终止，无几何警告、起始带载过压或采样电流反向。此为小批数值/基础诊断证据，实测Q–V经验包络仅32.7%，模型适用性/11D可辨识性未验收。2026-10-13 已交付并执行 SNPE/NSF 训练器（作业38056，200 epoch，`registered_recipe_reproduced: true`）与全量 posterior 评估（作业38073，4,975/4,975 点）——这是**权重与描述性评估**，不是适用性/可辨识性验收。同日 **作业38078** 首次把闭环合上：取 development 切分 cell 1 的**实测** 100 圈 RPT 曲线反演 11D，再解 3 次 DFN 正向叠加（全 Q RMS 33.1/36.7/46.1 mV，全部命名终止）——真实曲线没有 11D 真值，重合度区分不了“参数正确”与“恰好复现这一条曲线”，同样不是验收。同日另交付**全部 401 条编码曲线的闭环 + 指标汇总**入口（`sbi_0p1c_closed_loop`，作业38121，1604 次求解），已执行完成。其基线是运行内派生量而非新拟合。尚未交付：Joule 五通道观测合同实现、7D posterior、Joule 全寿命数据工厂及 Stage C–F 验证。旧模块存在或单测通过不代表这些功能完成。

## 2. 数据证据与输入合同

1. 官方主数据为 Mendeley `10.17632/p5vbbytz3x.1`；discharge 分卷来自 Zenodo `10.5281/zenodo.17844207` / 官方代码 v1.0.4。下载须核验公开大小/校验和，再登记本地 SHA-256、成员 CRC、源成员路径与 cell/RPT 身份；原始文件只读。
2. 当前 discharge 包有 405 条 Q–V：81 颗 × 名义 100/200/300/400/500 圈。没有 fresh/F 完整 Q–V；fresh 容量/松弛资料不能冒充 BOL 放电曲线。
3. Q–V CSV 没有实测 I、时间、Step、温度字段。retention 是逐圈总容量，松弛表是局部时间/电压，不是完整 ageing 电流历史。不由容量/0.35 A、行号或名义协议生成“实测时间”，不拼成精确寿命轨迹。
4. 当前采用完整 CC-CV 的 `(100,2)`、`float32` 观测：源 Q 从 0 到末端均匀取 100 点，在线性 Q 轴插值 V，通道为 `[Q_Ah/3.5,(V_V-2.5)/1.7]`；网络显式展平 200D。不按自身容量归一化、不裁剪电压、不给实测加噪声。
5. 四条缺起点/容量复位曲线只保留源记录与未编码原因，不修剪拼接；三条 retention 差异保留备注，使用该曲线自身 Q–V，不借表值补齐。缺失 LLI/LAM 不填零、不插值、不前向保持、不跨 RPT/电芯借用。
6. `data/LG_MJ1/cleaned/` 现有历史清洗器包含规则赋电流、合成累计时钟和估算 throughput，并截掉部分第二组松弛尾段；不作为标准 SBI/真实长期时钟入口，不自动重写该目录。Joule 清洗 schema 的重建需独立确认。
7. 数据电流符号为充电正、放电负；PyBaMM 边界显式转换。Joule 的 2C、10 s 脉冲与 VITO 的首个有效 1C、30 s 脉冲不是同一 R 定义；Joule adapter 必须保留 SOC、准备倍率、静置、端点和 source ID 后再比较。

## 3. 11D SBI 与固定物理模型

### 3.1 固定量

唯一同构参数化为 `configs/cell_specs/lg_mj1_spec.py`：固定本地 Si–graphite/NMC811 OCP，不替换为 O'Kane/Marquis，不增加自由 OCP 电压偏置或坐标变换。

- 额定容量 3.5 Ah；温度 298.15 K；电压 2.5–4.2 V；面积 0.076 m²。
- 负极/正极/隔膜厚度 85/72/15 μm；颗粒半径负极/正极 7.5/3 μm。
- 固定孔隙率负极/正极/隔膜为 0.27/0.36/0.393；最大固相浓度为 42102/50975 mol·m⁻³；初始电解液浓度 1200 mol·m⁻³。
- 固相电导率负极/正极 100/10 S·m⁻¹、迁移数 0.38、Bruggeman 2.2、热力学因子 2、熵系数 0 保持现有定义。固定几何不等于固定活性物质体积分数 `eps_s`。
- SBI snapshot forward 使用 constant SEI（总厚度 5 nm，以 R_f 映射膜电阻），不启用/标定 7D ageing。

### 3.2 顺序、坐标与范围

以下是已确认的训练目标 prior；旧 `configs/sbi_0p1c.json` 保留作业 37206 的作者独立 box 基线与哈希，不就地改为新 prior。

| 顺序 | 坐标 | 采样坐标 | 作者基线范围 | 已确认物理 prior 范围 |
| --- | --- | --- | --- | --- |
| 1 | D_s_n [m²/s] | log10 | [-16,-10] | 不变 |
| 2 | D_s_p [m²/s] | log10 | [-16,-10] | 不变 |
| 3 | k_n [(A/m²)(mol/m³)^(-1.5)] | log10 | [-8,-2] | 不变 |
| 4 | k_p [(A/m²)(mol/m³)^(-1.5)] | log10 | [-8,-2] | 不变 |
| 5 | D_e | linear | [0.3,6.0] | 不变 |
| 6 | sigma_e | linear | [0.3,2.8] | 不变 |
| 7 | R_f [Ω·m²] | log10 | [-5,-1] | 不变 |
| 8 | eps_s_n | linear | [0.4,0.9] | [0.4,0.73] |
| 9 | eps_s_p | linear | [0.4,0.9] | [0.4,0.64] |
| 10 | theta_n_init | linear | [0.473,0.873] | 原 proposal + 联合 OCV 硬域 |
| 11 | theta_p_init | linear | [0,0.3755] | 原 proposal + 联合 OCV 硬域 |

`D_s_n/D_s_p` 为固定固相函数的系数，实际 `D(sto)=D_s·(1.5−sto)^1.5`；`D_e/sigma_e` 为浓度依赖传输函数的无量纲缩放系数，不解释为恒定 SI 扩散率/电导率。`R_f` 为活性界面比膜电阻Ω·m²，经5nm映射到SEI resistivity，不是端口Ω。log10 量在解码时取 10 的幂，顺序不得改变。

定义 `D_geom={eps_s_n+0.27≤1, eps_s_p+0.36≤1}`，`D_OCV={2.5≤U_p(theta_p)-U_n(theta_n)≤4.2 V}`：
`p_phys(z)=p_author(z)·1_D_geom·1_D_OCV/Z`。这是原作者采样坐标中均匀 box 的联合条件化分布，不是裁剪样本或独立缩窄两个 theta；条件化后 theta 相关，边缘分布也会变化。不得用“先均匀 n，再均匀可行 p”替代而不说明分布改变。

不额外猜测粘结剂/导电剂最小份额、N/P 比或固定锂库存；不强制 OCV=4.2 V/窄满充带，不把首个带载电压当 OCV。数值求解成功、带载起始电压与协议终止须独立诊断，不暗中用 solver-success 条件化替代科学 prior。物理 prior v1 登记于 `configs/sbi_0p1c_physical_prior.json`，由 `sbi_0p1c_prior` 联合拒绝采样并接入解码/入口；先收缩独立几何域，保留联合 theta proposal、有限候选上限与 RNG 状态。默认配置不授权计算；2026-09-28 用户另行批准 `configs/sbi_0p1c_physical_pilot.json` 的32候选/seed1小批forward，失败不补抽，绑定候选/源码哈希。正式模拟数量与模拟切分的后续确认见§3.3；大规模模拟（作业37614）已提交并合并为冻结数据集，训练（作业38056）与全量评估（作业38073）见§3.3；sample48重放未执行，旧box/37206配置不变。

### 3.3 初始状态与模拟观测

- 采用 **11D 准平衡等效状态**：theta_n/theta_p 是该次 RPT 放电开始时的有效均匀化学计量比；固相浓度为 `c_s,max·theta`，电解液均匀 1200 mol·m⁻³，温度 298.15 K。
- 电势由 DFN 代数系统在放电电流下求解；不硬赋端电压、不调用 `initial_soc` 覆盖 theta、不补造充电/CV/静置历史。该状态不是证明电芯充分静置或新鲜 BOL。
- `sbi_0p1c_initial_state` 已验证浓度/固定量/5 nm 膜电阻映射；不求解的 DFN 参数处理检查不等于实际代数初始化或 forward 验收。
- 论文名义 forward：0.1C=0.35 A CC 至 2.5 V，再 2.5 V CV 至 0.05C=0.175 A；实测没有可靠切段字段，因此模拟与实测都按完整 CC-CV Q–V 比较。
- 名义RPT准备过程已回源核实：SOC40–80%脉冲序列后继续充至4.2V并CV到0.05C，再做0.1C完整放电；10/30min Rest1与20min Rest2属于SOC脉冲步骤，不是已证实的完整放电前静置。Methods/S13未给出额外长静置或精确换向等待，不能设为0秒或认为梯度已消失。官方v1.0.4只消费已存在Q–V，未给出首行生成事件；Q=0行仍不赋OCV/未加载/加载标签。证据 `results/SBI_0.1C/source_semantics/20260929T133833Z/report.md`。
- 当前诊断 solver 为 Casadi safe、rtol=atol=1e-3、x_n/x_p/r_n/r_p=20、x_s=10。完成须到命名 voltage/current event；时长上限、非有限解或初始 event 失败不是完成，失败不回填伪曲线。
- 新模型路线为 SNPE/NSF，输入200D、输出固定11D。2026-09-30用户明确训练输入不要求误差结构；采用确定性DFN的`(theta,x)`训练对，不以噪声分布/尺度确认为前置。2026-10-07已确认**50,000次固定尝试、失败不补抽、成功样本90%/10%训练/验证**；数量/比例不重复确认。大规模入口已按TDD实现，50,000个数学候选已冻结为100×500分片，seed20261007、split_seed20261008；独立预算configs/sbi_0p1c_simulation.json与代码/候选哈希绑定，旧诊断配置不变。冻结入口prepare-simulations只做数学抽样，CPUcompute worker按全局ID持久记账，已完成/失败不重跑，无终止结果的旧claim记interrupted且不补抽，配置异常中止其分片。合并要求全部ID终止且无配置异常，只收集成功曲线；全局train/validation ID须经completed_samples.candidate_ids映射至压紧数组行号。完整轨迹压缩保存，失败traceback保留，成功选择效应显式登记，不用真实拟合残差筛选或训练loss充当验证。入口/执行差距见 `.superpowers/plans/sbi_0p1c_paper_scale_budget.md`；工程检查点results/SBI_0.1C/simulations/20261007T145440Z/simulation已冻结；2026-10-08按用户指定资源（c6、每节点48并发、单模拟1核）提交唯一作业37614，冻结脚本字节未改、资源经sbatch命令行覆盖下发，登记见results/SBI_0.1C/README.md。真实电芯切分已落实。
- 训练器/配方已于2026-10-09交付审阅：`configs/sbi_0p1c_training.json`、`src/calibration/sbi_0p1c_training.py`（200D→11D SNPE/NSF）、`sbi_0p1c_dataset`（冻结数据集校验）、`sbi_0p1c_posterior`/`sbi_0p1c_posterior_eval`（区域感知封装与逐维描述性验证）、`scripts/run_sbi_0p1c_training.py`、`slurm/sbi_0p1c_training.sbatch` 及对应tests。签署清单见 `.superpowers/specs/sbi_0p1c_trainer.md`，其中两条偏离与§3的flow规格须用户逐条确认（**已由2026-10-13签署记录确认，见本条目后段**）：(1) `validation_fraction=0` 无法经 `inference.train()` 表达，故用外层200轮循环驱动 `sbi` 自己的 `NPE_C._train_epoch`，数据加载照抄 sbi 的 `v=0` 配方，round-0损失 `-log q(theta|x)` 不含先验项，报告记录 `sbi_train_entry_point_used: false`；(2) TARP 不实现（发布的 `log_prob` 只在物理区域内有限，先验↔保留坐标线段会离开区域，统计量会度量区域掩码），登记为 `UNSUPPORTED`。**2026-10-13用户签署批准**（三条偏离逐条确认：外层循环、TARP不实现、`z_score_x='none'`/`hidden_features=128`/`num_transforms=5`/`num_bins=10`/`device=cuda`），并决定两件事：授权写入config但**由用户自己决定何时提交**，本轮不提交作业；训练完成后做**全量**posterior评估（`validation.max_evaluation_points` 512→4,975，覆盖全部冻结保留坐标）。因此`configs/sbi_0p1c_training.json`现为 `approved=true`/`training_allowed=true`/`authorization="2026-10-13 project-owner sign-off …"`，**训练随后由用户以作业38056执行**（详见本条目末段）；校验器仍在任何torch代码之前检查这三项，删掉即重新锁死。**配方与2026-10-09交付逐字节相同**，本轮只改授权字段与评估上限。提交路径同步复核（2026-10-13）：撤销`slurm/sbi_0p1c_training.sbatch`的`--exclude=c1,c2`——该2026-10-09绕过所依据的c1/c2缺`/home`挂载已修复（实测三节点都能读到哈希等于登记值的冻结数据集），而c3自2026-10-12起`IDLE+DRAIN`，保留排除会让作业永久排队而非报错；`sbatch --test-only`通过。真实电芯不参与训练，训练报告里 `scientific_acceptance`/`posterior_generated` 恒为 false（训练产出权重，posterior 由 `evaluate-posterior` 另行发布）。同时修复两个缺陷：`log_prob` 不再泄漏 sbi 的 `sample_dim` 轴（每对 theta/x 一个值，多余维度抛错）；`DirectPosterior` 的盒外拒绝循环在 `max_sampling_time=None` 下无出口、会被零探针重建的 flow 永久挂住，现默认600秒/轮超时抛错。50,000次尝试的冻结成功子集为49,748完成/252前向失败，train 44,773/validation 4,975。
- **2026-10-13 训练与评估执行（工程记录，不改动科学选择）**：用户以**作业38056**运行登记配方（GPUcompute/c1，`wall_time_s=1413.66`，`registered_recipe_reproduced: true`，`registered_recipe_deviations: []`，`source_drift_during_training: []`，`final_train_loss=-4.1570`，`device_identity` 记 `deterministic_algorithms: false`——**重跑不保证同一份权重**）。全量 posterior 评估由 `slurm/sbi_0p1c_posterior_eval.sbatch` 执行，前三份提交各暴露一个真实缺陷并已修复：(1) **38068** 失败——`Sbi0p1cPosterior` 从不记录 estimator 设备，CUDA 下把 CPU 的 `x` 送进 flow；现记录设备并在每个入口搬运张量。(2) **38071** 失败——`verify_training_run` **正确拒绝**，因为(1)的修复改了 `sbi_0p1c_posterior.py` 与 38056 发布的源码哈希不符；**未重训**（重训会换权重，是比漂移更大的变化），改为新增 `accepted_source_drift`：逐文件、必须给非空理由，其它漂移文件仍拒、接受未漂移文件也拒、运行 manifest 不改写，CLI 为可重复的 `--accept-source-drift NAME=RATIONALE`，理由与两份哈希原样进入报告的 `source_verification`。(3) **38072** 失败——sbi `accept_reject_sample` 按 `num_accepted.min()` 跨**全部**条件前进，4,975 列一次调用几乎不可能推进（日志里 `0.000%` 是它对单个被自身内存上限压到 20 样本的批次取 min 的结果，**不是**模型坏了：实测全保留集盒内比例 均值0.8688/中位0.9250/最差0.0350，无一个为 0）；现 `sample_batched` 按 `CONDITION_CHUNK=32` 分块调用 sbi，分布不变。(4) **38073** COMPLETED 3分40秒并发布 `results/SBI_0.1C/posterior_evaluation/`：4,975/4,975 点、泄漏0.0148、`verdict_emitted: false`。结果只说明形状——仅 `sigma_e`(0.908)/`log10_R_f`(0.910) 收缩过0.9，`eps_s_n`/`eps_s_p`/`theta_n_init`/`theta_p_init` 收缩0.08–0.35，SBC秩χ² 11维中9维超9自由度95%临界值16.919——**不构成模型适用性、11D可辨识性或7D验收**，保留坐标来自成功条件化区域故SBC/覆盖率只读形状。证据见 `results/SBI_0.1C/README.md`。补记：上述按 `收缩` 列判读“只有两维被约束”的方向是反的，该列实际是 `1 − std(posterior 均值)/std(真值)`、数值大表示**未**被识别，见 Issue [#10](https://github.com/Dianzhuanshaokao/BetaBattery/issues/10)；38078 的真实曲线运行未引用该列。
- 2026-10-09用户批准两项工程改动并先跑极短GPU冒烟（非正式训练）：(1) 每轮向stdout与 `<output_root>/training.progress/epochs.jsonl`（逐条fsync）写损失/耗时，使挂死与正常训练在Slurm日志里可区分；(2) 每 `checkpoint_every_epochs` 轮原子重写 `training.progress/checkpoint.pt`（网络/优化器状态、损失序列、RNG状态、estimator spec、seed）。该目录是单次尝试的审计痕迹，位于发布目录之外、不进入已发布工件，失败时保留、重试时拒绝复用；`resume_supported` 恒为false且无读取路径。授权新增必填 `authorization_scope`：`registered_recipe` 覆盖正式配方及更短运行，`smoke` 必须显式给 `--epochs` 且不超过 `SMOKE_EPOCH_CAP=5`，故冒烟授权无法被拉伸成正式运行。科学配方（loss/行/切分/权重/先验/区域）未改动。GPU身份（型号/显存/驱动/cuDNN/CUDA版本）现已写入report的`device_identity`。
- 2026-10-13工程收尾（同样不改动任何科学选择）：(1) `source_sha256`改为在训练**开始前**快照、发布前重算，`source_drift_during_training`登记中途被改的源文件——此前哈希在`train_flow`返回之后才计算，描述的是发布时刻的工作树，无法发现中途改动；(2) `base_config.json`/`training_config.json`的复制由`shutil.copyfile`改为flush+fsync后原子发布；(3) `evaluate-posterior`/`verify_training_run`把调用方传入的base与training config同运行目录发布的两份逐字节比对，配置不一致直接拒绝；(4) 删除无人读取的`validation.run_sbc`与`resources`块（训练资源以sbatch为准，唯一被读取的`resources`在模拟预算里）。冒烟产物`results/SBI_0.1C/smoke`、`smoke.attempt1`与已被消费却仍写`training_allowed: true`的`configs/sbi_0p1c_training_smoke.json`已于同日退役删除，逐文件SHA-256与逐轮日志保全在`results/SBI_0.1C/README.md`。
- 真实电芯切分由 `configs/sbi_0p1c_real_split.json` 冻结ID，`sbi_0p1c_split`及现有CLI的split动作已实现。57/12/12颗的有效Q–V分别284/58/59条，4条未编码记录/原因和全部405源身份保留，不复制或修改观测数组。每个可变阶段的M/D/H各19/4/4颗；验证/测试在六个阶段对中都覆盖全部9种协议对，每种1或2颗。只依据名义协议历史选ID，不用电压/容量残差或质量备注挑电芯；三/四阶段完整组合平衡未保证。清单与验收见 `results/SBI_0.1C/splits/20261007T140826Z/real_split/`。输出拒绝覆盖，来源/报告/观测SHA绑定，真实曲线不是有11D真值的NSF训练对；已有诊断暴露不能追溯恢复为外部盲测试。
- **2026-10-13 真实 RPT 单曲线 11D 反演 + DFN 正向叠加（作业38078，工程执行，不改动科学选择）**：新增 `src/calibration/sbi_0p1c_real_identification.py`、`scripts/run_sbi_0p1c_real_identification.py`、`slurm/sbi_0p1c_real_identification.sbatch`、`configs/sbi_0p1c_real_identification.json` 及 `tests/test_sbi_0p1c_real_identification.py`（17 项；同日清理前后本仓全量 `pytest tests/` 依次为 701 → 680 → 265 项，末次为 §6.4 退役前 Joule 实现后的**唯一**套件规模）。选点完全由登记规则决定：development 片、`nominal_checkpoint_cycles=100`、`expected_cell_id=1`，规则是“该片最小 cell id 且在该圈有已编码记录”，**不看曲线**挑电芯；落点为 cell 1 / rpt_100 / 源成员 `D/D_1.csv`。采样前先过 `verify_training_run`（同一份 `accepted_source_drift` 只覆盖 `sbi_0p1c_posterior.py` 的采样包装修复），故读到的是 38056 的权重。1,000 个后验抽样（seed20261011、cpu），每次抽取都要落在联合物理域内（`D_geom`+`D_OCV`），posterior 均值出域即报错、**不在此处修补**。三次正向 = posterior 均值 + `theta_p_init`（第 11 维，index 10）的 10%/90% 分位最近抽样，solver/协议逐字节复用 `configs/sbi_0p1c_physical_pilot.json`（CasadiSafe、rtol=atol=1e-3、20/20/10、0.35 A CC→2.5 V→CV 到 0.175 A），复用设置不等于重跑已消耗预算。结果：模拟容量 3.2135/3.2033/3.1915 Ah（实测 3.1947 Ah），全 Q RMS **46.11/36.67/33.07 mV**，起点偏差 −19.05/−13.45/−50.23 mV，三条都走到命名终止且各省略 1 行边界。**关键读法**：三条坐标在 `log10_D_s_n`/`D_e`/`log10_R_f` 上分别跨 3.15/2.59/0.51 个数量级，全 Q RMS 却只差 13.0 mV，且 posterior 均值**不是**最贴合的一条（最好容量反而起点最差）——这是 38073 弱辨识性的真实曲线复现，不是“参数正确”。残差在 2.85–3.2 Ah 膝部（11 点）模拟系统性偏高（均值坐标 +60…+184 mV），膝部以外全在 ±50 mV 内。**真实曲线没有 11D 真值，重合度不是模型适用性/可辨识性验收**；未识别维在此读作 prior 而非数据。证据 `results/SBI_0.1C/real_identification/`（`overlay.png`/`posterior_draws.npy`/`forwards.npz`/`identification_report.json`/`manifest.json`），索引见 `results/SBI_0.1C/README.md`。
- **2026-10-13 全部 RPT 曲线闭环 + 指标汇总（作业38121，已执行完成，工程执行，不改动科学选择）**：新增 `src/calibration/sbi_0p1c_closed_loop.py`、`scripts/run_sbi_0p1c_closed_loop.py`、`slurm/sbi_0p1c_closed_loop.sbatch`、`configs/sbi_0p1c_closed_loop.json` 及 `tests/test_sbi_0p1c_closed_loop.py`（26 项；全量 `pytest tests/` 291 项通过）。覆盖范围是 `records.csv` 里**全部 401 条**已编码曲线（4 条未编码只保留原因，不修补），按登记顺序取行、逐条比对 `report.json` 字段与观测 SHA，**按曲线观感挑选或排除会被拒绝**。协议不额外推断：登记成员路径 `<prefix>/<prefix>_<cell>.csv` 的前缀即该电芯到本圈的协议史，`protocol_of` 取本圈字母（对全部 405 行核验前缀与协议史一致，0 处不符）。每条曲线 3 次 DFN 正向（后验均值 + `theta_p_init` 10%/90% 分位最近抽样，与 38078 同规则）外加 1 次**共享参数基线**（各曲线后验均值的逐维均值；出域时退回最近单曲线均值并登记 `mode`/`source_index`）= **1604 次求解**。基线是本次运行的派生量，不是新拟合、新先验或新预算。抽样按 `condition_chunk=32` 分块，块抛错降级为逐列重试，故 sbi `num_accepted.min()` 卡死只拖慢不作废整批；仍失败的曲线记入 `failures.csv`，**不补抽、不替换**。汇总按 overall/分片/圈数/协议四组给 median 与 q10–q90，开发片按片单列（38078 已用过其中一条，**不是盲测**）。报告固定 `parameter_truth_available: false`、`verdict_emitted: false`、`acceptance_threshold: null`，**不构成适用性、11D 可辨识性或 7D 验收**。正向经 spawn 池并行（`maxtasksperchild=64`），solver/协议逐字节复用 `configs/sbi_0p1c_physical_pilot.json`，只接受 38078 那份 `sbi_0p1c_posterior.py` source drift。产物 `results/SBI_0.1C/closed_loop/`（`metrics.csv`/`failures.csv`/`summary.json`/`report.md`/`posterior_summary.npz`/`simulated_qv.npz`/四张图/`manifest.json`），索引见 `results/SBI_0.1C/README.md`。**执行结果（2026-10-13，CPUcompute/c9，`00:57:31`，退出码 0:0）**：1604 次求解 1598 成功 / 6 失败，抽样与坐标失败均为 0，401/401 条曲线出指标。6 次失败全部是 `posterior_draw_high` 的 `ForwardModelFailure: 'Event exceeded in initial conditions'`（起点已越过 2.5 V，cell 15/21/22/27/50/56 的 200–500 圈），以 `status=failed` 整行留在 `metrics.csv`——**失败不作废、不补抽、不回填**。**读产物文件须知的分工**：38121 发布时 `failures.csv` 只登记"从未走到正向"的曲线，故该文件为 0 行而**非"零失败"**（6 条只在 `metrics.csv`）。2026-10-13 已按用户决定在代码中修正：`forward_solve` 失败现也写入 `failures.csv`（带 `label` 列），`forward_solves_failed` 与文件读同一来源，测试覆盖全失败与单条失败两种形状；**已发布产物不改写、不重跑**，故那份 `failures.csv` 保持表头-only。全 Q RMS 中位（mV）：`posterior_mean` **57.4**、`posterior_draw_low` **27.0**、`posterior_draw_high` **31.3**、`shared_coordinate_baseline` **60.4**；逐曲线反演相对基线中位增益 **−2.9 mV**。三点读法：(1) **后验均值是三个坐标里最差的一个**，且只有它系统性高估容量（Δ容量中位 +41 mAh），两个分位抽样落在零附近（−1.0/+1.4 mAh）。(2) 随圈数单调变差：均值 RMS 46.6（100 圈）→ 62.3 mV（500），起点偏差 −22.4 → −42.4 mV，Δ容量 20.7 → 47.6 mAh——固定物理对越老的曲线越高估。(3) 基线只在低圈数可用（100/200 圈 42.0/27.6 mV 反优于均值，300–500 圈崩到 60.4/85.3/99.8 mV、Δ容量中位最高 +138 mAh）。分片间几乎无差别（57.3/57.7/57.6），**但不构成盲测**：无 11D 真值且 38078 已反演过 development 的一条曲线。**不构成适用性、11D 可辨识性或 7D 验收**。
- 已结束的 64 候选预算不自动重跑/补抽；旧 1C pickle 不重训、不微调、不覆盖，其内部 theta_p 下界约 0.193 不改为新模型的 0。
- 新物理prior的32候选/seed1预算亦已结束（37226，CPUcompute/c5，16分49秒，32/32数值完成）。保留诊断差距，不将稀疏min/max包络当posterior coverage或因数值成功自动放量；sample48未重放。证据见 `results/SBI_0.1C/dfn_pilot/37226/acceptance/report.md`。
- `sbi_0p1c_diagnostics` 已提供共同Ah区间的分开V/容量差及constant-SEI闭模型库存必要上限，使用实际DFN的fundamental F；不定义新prior、加权loss或误差模型。401×32描述性诊断不等于拟合域、控制灵敏度或Fisher可辨识性，证据见 `results/SBI_0.1C/diagnostics/20260928T130945Z/report.md`。
- 2026-09-29 用户确认准静态区域探索及三条真实容量最小/中位/最大曲线的完整Q电压RMS排序；`sbi_0p1c_region_exploration`/CLI explore 已实现并筛查20,000个数学prior样本（seed12）。骨架仅用四个库存/初态维度，其余七维保留，prior/11D不变；全Q使用既有100点均匀编码网格。数学sto支持与排名不等于带载可行、参数真值或posterior，证据见 `results/SBI_0.1C/region_exploration/20260929T064458Z/regions/report.md`。用户随后“批准”12个固定完整11D候选的DFN验证，独立预算 `configs/sbi_0p1c_region_validation.json`；作业37254在CPUcompute/c9耗时7分50秒，12/12完成命名CC-CV，预算已结束。保持骨架、换两套七维传输块时容量差185–273mAh；各目标容量最近点差−0.703/+0.925/−1.356mAh，起点仍低72.78/88.06/86.59mV。该整体块对照不是单维局部灵敏度，不冻结11D；验收见 `results/SBI_0.1C/dfn_pilot/37254/acceptance/report.md`。有限差分步长/边界/新增预算及正式训练另行确认。
- 七维传输边界静态审查及逐维端点验证已完成：静态28映射检查见 `results/SBI_0.1C/transport_bounds/20260929T084633Z/report.md`；用户“批准验证”的30个固定端点（含2个baseline）登记于 `configs/sbi_0p1c_transport_endpoint.json`。唯一作业37256在CPUcompute/c9耗时18分15秒，30/30数值完成，预算已结束。负/正扩散低端在两背景下分别少约1.44/0.46–0.55Ah；k低端显著降低电压，上端响应存在较小区域；这是端点控制响应，不是局部导数或新边界。单维调传输后两背景起点仍至少低84.88/83.49mV，11D/prior不变，不自动收缩或冻结。验收 `results/SBI_0.1C/dfn_pilot/37256/acceptance/report.md`；原提案false保留历史快照，内部扫描/差分/误差模型/训练另行确认。
- 联合来源/编码/骨架/传输审计及DFN验证已完成：3分卷/405源成员核验、401重编码一致，源首步0.189mAh伴随25–40mV下降，I/time/Step未知，不赋为OCV或重建时钟。审计见 `results/SBI_0.1C/joint_audit/20260929T100210Z/report.md`。用户批准的45个新DFN（`configs/sbi_0p1c_joint_validation.json`）在CPUcompute/c9作业37261耗时19分12秒，45/45完成，7点只复用，全52设计验收；预算已结束。三代表的全Q最小RMS18.04/21.80/31.81mV，对应起点低52.12/33.69/26.88mV；起点最近参考低6.53/6.86/7.00mV但主体误差更大，未识别唯一参数/新边界。验收 `results/SBI_0.1C/dfn_pilot/37261/acceptance/report.md`；不裁首点、改loss/prior/观测或自动训练。首点/准备状态的未知语义保留为验证限制，不再要求先确认误差合同。

- 观测误差原结构提案已归档为历史快照；当前 `.superpowers/specs/sbi_0p1c_observation_error.md` 是可选研究备忘，**不是SBI训练前置合同**。Q编码100点由一个末端容量生成；若以后建模容量误差，须共享传播，仪器误差、模型/准备偏差、首点对齐及数值/编码误差分开。CSV精度/float32/基准复现/积分残差/最优DFN RMS都不是实验sigma标定；CRC05-10实际量程/版本/校准未获得，不采用二手CRC2规格。没有分布/尺度时不生成正式噪声，不将缺值设0、自动裁点/降权或修改OCP/11D；这不阻塞确定性forward的训练开发。历史来源审查见 `results/SBI_0.1C/source_semantics/20260929T133833Z/report.md`，其中旧训练门槛已被2026-09-30用户决定取代。

## 4. 7D 退化机理与 informative prior

保持 `configs/mj1_li2025_7d_informative_prior.json` 的 7D prior 不变，不因换数据集而改维度/数值。机理为 SEI、干涸/电解液损失、析锂-剥离-死锂、正负极 LAM、颗粒开裂/裂纹面 SEI；依据 Li et al. (2025)，DOI `10.1038/s41467-025-57968-3`、Zenodo `14995785`。

**⚠ 已确定但无 Joule 验收（2026-10-13 起可见，按 §6.2 登记）**：本节同时约束 `src/degradation/` 的**参数律实现**（LAM proportional term、negative kcr 温度函数、25 °C 活化能冻结等）。该实现（`simulator.py`/`data_factory.py`/`eol_*.py` 等）曾于当日随旧管线删除，后按用户判定（Stage B–F 属尚未实现的开发，保留入口）**整组恢复**，现与 `initialization.py` 并存于 `src/degradation/`。**恢复的是代码，不是有效性**：这些模块没有测试（对应测试仍退役），也没有任何 Joule 标定证据，7D ageing parameter 与 11D RPT 有效参数仍不是同一个 posterior。重启 7D 前须先按本节与 `results/degradation_priors/li2025_7d_source_audit.json` 复核实现是否仍符合本节规格、补回测试，不得因"文件在仓库里"就当它已验证。

所有正参数在 log10 坐标采用有限支撑三角分布，Table-3 五耦合 best-fit 为众数（不是均值），`Full_Exp2_NC_SA` LHS 扫描边界为端点：

| 顺序 | 参数 | log10 下界 | log10 众数 | log10 上界 |
| --- | --- | ---: | ---: | ---: |
| 1 | SEI lithium interstitial diffusivity [m²/s] | -20 | -18.008423 | -17 |
| 2 | SEI partial molar volume [m³/mol] | -4.522879 | -4.282255 | -3.920819 |
| 3 | dead-lithium decay [s⁻¹] | -7.60206 | -7 | -5.60206 |
| 4 | plating rate [m/s] | -10.60206 | -10 | -8.60206 |
| 5 | positive LAM proportional term [s⁻¹] | -18 | -17.525828 | -8 |
| 6 | negative LAM proportional term [s⁻¹] | -18 | -8.546775 | -8 |
| 7 | negative cracking kcr（源参数律） | -25 | -24.276558 | -20 |

- LAM 直接使用 PyBaMM `Positive/Negative electrode LAM constant proportional term [s-1]`，不使用旧 `[m.m-1]` 代理；negative kcr 注入显式温度函数，不保留硬编码裂纹常数，不随意重标单位。
- 25°C 冻结 SEI 与负极扩散活化能。源/单位/哈希审计为 `results/degradation_priors/li2025_7d_source_audit.json`。
- Joule 的跨电芯共享/分层 7D 结构尚待确认，不能直接将旧“十颗 VITO 共享一组”扩展为 81 颗结论。11D RPT 有效参数与 7D ageing 参数不是同一个 posterior；DVA 不覆盖 SBI eps_s/theta。
- 目标观测顺序保持 `[SOH,R,LLI,LAM_NE,LAM_PE]`，每通道独立 mask，仅在存在且来源合格时参与 loss。既有 VITO Student-t（ν=4、reference 对齐、逐通道尺度/等权）属于后线实现，Joule reference、R 定义和可用诊断须验证后登记，不能直接套路径冒充已构建 manifest。
- 名义 M/D/H 协议可支撑明确标注假设的前向研究，不是公开的连续 ageing waveform。RPT 准备状态、静置、日历时间及其退化未复原前，不称为真实长期精确重放/已识别 7D。最终候选须回到真实 P2D 验证。

## 5. 后续 Stage B–F 目标合同（尚非 JOULE 完成结果）

保留以下跨模块目标，不因本轮文档切换而实现或启动训练：

**⚠ 本节是目标合同，仓库内的骨架代码一律未验收。** 2026-10-13 的清理先删后回滚：`src/{control,lifecycle,rl,rul_prediction,transition_model,twin}/` 与 `src/degradation/` 的工厂/EOL 模块按用户判定（Stage B–F 属尚未实现的开发，保留入口）**已恢复到仓库**，但**对应测试、`src/evaluation/`、scripts 与 slurm 仍是删除状态**（§6.4）。因此：骨架可读、可改，但无回归测试、无 Joule 运行证据、无 driver。重启任一 Stage 须先逐条确认本节合同，按 §7 的 RED→GREEN 重建测试与入口，不得因文件存在就当作已实现，也不得把下面各条里的"旧 VITO 设计/旧数值"当成 Joule 结论。

- P2D 状态 9D：`[SOH,R,T,throughput,LLI,LAM_NE,LAM_PE,SOH_trend,R_trend]`；Actor belief 10D=九维均值+uncertainty_score；belief_std 9D 单独保存。score 为各维 std 除以当前主线 train split q95-q05 的 RMS，不能平均不同单位。
- 动作 4D=`[C1,C2,C3,C4]`，SOC 10→20→40→60→80%，ΔSOC=`[.10,.20,.20,.20]`，Cmin=`[.5,.5,.5,.5]`，Cmax=`[2,2,1.5,1]`。80% 后 I≤C4 到 4.2 V 再 CV，90% SOC 或 0.175 A 先到即停；80% 前到 4.2 V 不可行。此控制协议不是 Joule 数据采集协议。
- privileged 6D：`[negative_electrode_potential_v,delta_l_sei,cs_surf_ne,cs_surf_pe,delta_phi_e,delta_temp_core_surf]`。端电压≤4.2 V、负极电位≥0 V vs Li/Li+；旧 eta_plating 只在显式迁移层出现。
- 代理输出 21D=ΔP2D 9+diagnostics 3+risks 3+privileged 6；uncertainty 不作为第 22 个目标。LLI/LAM 增量非负，无有效权重时不得经验公式回退。
- 完整 P2D 主干/反事实按父轨迹 70/15/15 切分，分叉不回写、不泄漏；验证 1/10/100/250 步 rollout。旧 VITO 的六层、6000 主干/120000 分叉是后线设计，不自动套用 Joule；新规模、M/D/H 分层及激励方案待确认。
- 真实 RPT/真实 P2D 锚点才能更新 belief，代理不能自造观测。未来完整执行的 RPT 时间/退化单独记账；未知源 RPT 退化不假定已知或为零。
- SafetyShield 保持热/电压/负极电位 99% 联合机会约束；时间单侧 t_10→90≤τ_max。Joule/P2D 1C 基线、热阈值及尺度须确认后冻结，不借用 VITO 数值。最小动作仍不安全时先 0 A 暂停/再估计，仍无解则 no_safe_fast_charge；目标干预率<5%、无常态无解、P2D false-safe=0。
- SAC 三套权重保持 balanced(.5,.5)、life-first(.7,.3)、time-first(.3,.7)；reward 为相对寿命损失/充电时间的负加权和，安全代价独立。s_life/s_time 只从当前主线 P2D 1C train split 得到；batch 为 50% P2D offline+50% surrogate online，来源显式记录。
- RUL 为重复候选动作到 80% SOH 的粒子 rollout，并抽样 P2D 验证，禁止线性 (SOH-80)/ΔSOH。Actor 输入 14D、teacher 20D；仅人工截断用 V_tail，不混入即时 reward。H=N_ref、γ=clip(1-1/N_ref,.995,.9995)，N_ref 须有合格 EOL 证据，不能把 Joule 500 圈终点当 EOL；r_EOL 为可行单圈代价负 q99。h=H-t、n=min(RUL,h)，V_tail=E[r_alive_bar(1-γ^n)/(1-γ)+1_(n<h)γ^n r_EOL(1-γ^(h-n))/(1-γ)]，正常达到 H 时为 0。
- Stage F 六策略：0.5C CC-CV、1C CC-CV、unconstrained SAC、balanced/life-first/time-first safe SAC。统一终止边界，报告寿命、时间、Pareto、安全、shield、false-safe、保真度及排序；三套安全策略均保留，默认由 P2D Pareto 膝点选择。

## 6. 文件命名、功能状态与及时清理

### 6.1 最小且一致的文件结构

- 新文件先确定唯一职责和稳定入口，再创建；通用 Joule 文件用 `joule_mj1_<purpose>`，0.1C SBI 用 `sbi_0p1c_<purpose>`，Python/JSON/脚本采用 ASCII lower_snake_case，测试与模块对应为 `test_<module>.py`。
- 禁止无语义的 new/final/latest2/test2/tmp 副本或多套功能相同入口；版本写 metadata/Git，独立运行以 job ID 或 UTC run ID 区分。用户指定 `results/SBI_0.1C/`、官方 raw 名称与已有稳定接口为保留例外，不为美观批量改名。
- `src/` 放可复用计算，`scripts/` 放薄 CLI，`tests/` 是唯一测试目录，不另建 test/。`data/` 放源/清洗产物，`configs/` 放运行合同，`results/` 放科学产物，`scratch/` 放临时/撤回产物，`slurm_logs/` 放日志。
- `docs/` **只存放与项目相关的文献**；设计/计划写正式 Issue、AGENTS/README 或本地 `.superpowers/specs/`、`.superpowers/plans/`、`.superpowers/sdd/`。不得用整体忽略 docs 掩盖错放文件。`.superpowers/` 被 `.gitignore` 整体忽略，是**本机专用的设计工作区**：AGENTS/README 里形如 `.superpowers/specs/...` 的引用是有意写给本机读者的指针，在 clone 里解析不到；需要对外可见的内容必须在提交的 AGENTS/README/results 索引里复述或摘要，不能只留一个本地路径。
- 大数组、raw、日志、环境、scratch 不入 Git；results 默认忽略，检查点仅显式选择小型报告/审计/索引，禁止整目录 force-add。小型源 manifest 可提交，运行机私有绝对路径不是可移植合同。

### 6.2 功能状态与防止过度编辑

- README 维护 `implemented / experimental / defined_not_implemented / planned / legacy` 状态及代码/证据入口。未开发功能不能因有空目录、类名、伪实现或旧数据测试就标为完成。
- 同一功能只有一份权威合同与入口；局部 AGENTS 只定义模块边界，不复制长运行历史。废弃入口明确 legacy，不继续和新入口双向维护。
- 不为未来可能需求扩建泛化框架、配置开关或重复文档；先交付当前最小可验证功能。改动必须关联当前任务/失败证据；范围外的问题先登记，不能顺手覆盖用户工作。
- 状态变化、接口/物理合同变化同步根双文档与受影响局部规范；已确定但代码未实现的差距必须可见。

### 6.3 每轮收尾的清理责任

- 每轮检查本轮新增/修改的 scripts、tests、results、scratch：列清路径、用途、状态、依赖、体量与保留/归档/删除决定；不要等到目录不可导航才清理。
- tests 只保留活跃行为或明确 legacy 回归；重复/撤回的临时测试在确认依赖后收束。一次性审查代码不积累成长期 CLI。
- results 保留每个有效检查点的一份索引、可审阅报告和必要数值证据；失败运行保留可诊断原因，不重复复制 raw/相同数组。历史快照标明时间/状态，不冒充 latest 结论。
- scratch 不是稳定运行依赖；已结束任务的临时文件应在无依赖且可恢复的前提下及时清理。作者源码 SHA 仅作登记 provenance，不再要求运行时读取；解包输入须显式 `--extracted-root`，不读取历史 verification 中的本机路径。本机历史解包缓存仍承载真实源输入，未批准删除或新建永久解包布局。
- 清理权限以本轮明确范围为准：先只读清单与依赖核查，再小批可恢复归档（登记原路径）或已确认删除。禁止对工作区根、raw、全部 results/scratch 或未知用户文件做递归清除；旧约 19 GB VITO 归档不在本轮清理范围。
- 清理后验证引用、测试与 Git diff；说明删/移了什么及恢复方式。本轮只修订治理要求，不隐含批准大规模历史删除。

### 6.4 2026-10-13 前 Joule 实现的退役登记

用户明确要求退役前 Joule 的全部过期测试及其被测源模块。判据是**依赖审计**，不是"测试失败"——当时全量套件是绿的，删除后仍全绿，所以过期必须按"被测主体已死"定义：把每个测试的被测模块用 AST 解析出来，再求该模块跨 `src/scripts/slurm/configs/data` 的消费者集合，消费者集合 ⊆ 删除集合者判死。哨兵检查：删除后现存模块不 import 任何被删模块。

**本登记分两轮，且第二轮先删后回滚，最终态如下。**

**第 1 轮（提交 `e4375ad`）**：6 个代理标定/Oxford 模块与其 6 个测试（21 项），判据是"测试之外零消费者"。

**第 2 轮（提交 `dd8e952`）**：203 个受跟踪文件。scripts 46、slurm 14、src 74、tests 69。

- **src 74**：`calibration/` 17、`degradation/` 20、`data_ingestion/` 11、`rl/` 6、`rul_prediction/` 4、`transition_model/` 4、`control/`+`evaluation/`+`lifecycle/`+`twin/` 各 3，加 7 个包的 `AGENTS.md`；包级 `__init__.py` 随之删除。
- **tests 69**：MJ1 旧辨识线 16、VITO 电芯线 14、旧闭环线 37，加 `conftest.py` 与 `fixtures/vito_mini/cell78.csv`。

**回滚（用户判定 Stage B–F 属"还未实现的开发，保留入口"）**：`src/rl/` 与 `src/degradation/` 共 26 个文件整组恢复；因其跨包依赖失效，再按传递闭包恢复 **20 个**文件——`src/lifecycle/{contracts,__init__,AGENTS}.md`、`src/control/{safety,__init__,AGENTS}`、`src/twin/{posterior,__init__,AGENTS}`、`src/transition_model/{model,deep_ensemble,__init__,AGENTS}`、`src/rul_prediction/{features,models,__init__,AGENTS}`、`src/data_ingestion/{mj1_ocp_source_audit,__init__}`、`scripts/plot_rl_training_curves.py`；导入冒烟又暴露 `data_ingestion/__init__.py` 重导出 `vito_manifest`，再补 1 个（该模块只用 stdlib）。共 **47 个文件回到仓库**，`src/` 下 26 个被恢复模块**全部 import 成功**（唯一残留断链在 `scratch/` 隔离目录内，不属活代码）。

**最终净删除 162 个受跟踪文件**（156 + 本目录 `data/` 的 6 个处理脚本，见下），加 **2 个未跟踪文件**。

- **仍删除**：`src/calibration/{mj1_*.py, sbi_engine.py, vito_observation.py, plot_*.py, run_*.py, generate_sample_data.py}`（17）、`src/data_ingestion/` 的 8 个 `vito_*.py`、`src/evaluation/`（3）、全部 69 个 tests、46 个 scripts、14 个 slurm。
- **`data/` 处理脚本（2026-10-13 第二轮，用户选定）**：`data/VITO_MJ1/process_vito_4tu.py`（此前已断链 `vito_manifest`/`rebuild_vito_rpt`）、`data/Oxford_Kokam/download_oxford_kokam.py`、`data/LG_M50T/{download,process}_lg_m50.py`、`data/Pouches/process_pouches.py`、`data/XJTU/process_xjtu.py`。**未动**：`data/LG_MJ1/process_lg_mj1.py`（主线数据集的清洗器是 `cleaned/` 的 provenance，根 §2.6 保护其历史）与 `data/Pouches/raw/Parquet_analysis.py`（位于 data §2.3 保护的 `raw/` 内）。
- **`data/experimental_{summary,traces}_sample.csv` 已删（未跟踪）**：由已删的一次性 `generate_sample_data.py` 写出的虚构带噪数据（SOH 100.02→95.86 的合成圈），仓库内零引用。**删除不可恢复**（未跟踪），内容已确认为合成——不是真实电芯测量。

**本轮前 Joule 退役保留未动**：`src/calibration/{__init__.py, 16×sbi_0p1c_*.py}`、`src/degradation/initialization.py`、`scripts/{sbi_0p1c.py, run_sbi_0p1c_*.py}`、`slurm/sbi_0p1c_*.sbatch` 与全部 `results/`。本 PR 前置的独立配置清理删除了 `constraints_config.json`、`experiment_plan_config.json`、`state_schema.json` 和两个非主线 cell spec；理由与恢复命令见 `configs/AGENTS.md` §3.4。该配置清理与前 Joule 生产线退役是两项不同工作。

**恢复**：第 2 轮前提交为 `e4375ad`。单组回退 `git checkout e4375ad -- <路径组>`；包级恢复后需手动重建 `__init__.py` 与目录。**本次恢复的是代码，不是有效性**——回滚回来的骨架没有测试、没有 Joule 证据，见 §5。

套件：删除与恢复后均为 **265 passed**（16 个 `test_sbi_0p1c_*.py` + `test_documentation_layout.py`）；回滚的 46 个文件不带测试，因此套件规模不随回滚变化。

## 7. 开发、路径与 HPC 执行

- 科学模型、prior、状态/动作、噪声/loss、切分、solver、预算等关键选择须用户确认；本轮已确定的 §3/§4 不反复询问。需要子代理先获用户明确许可。
- 计算/数据工程严格 RED→GREEN→REFACTOR；错误诊断读取完整 traceback，失败不造值。完成前运行相关测试、diff-check 与文档一致性检索；结果须区分本次验证/历史证据。
- 修改前检查分支、工作区和索引；保留用户未提交改动，禁止破坏性 Git。提交显式列路径，排除无关修改；push/Issue 外部写入另行授权。
- src 禁止硬编码用户 home，使用相对根与 BETABATTERY_DATA_DIR/BETABATTERY_RESULTS_DIR；CLI 提供适用的 --data-root/--config/--output-dir，重复科学输出拒绝覆盖或 staging 后原子发布。
- CPU 仿真在 CPUcompute、GPU 训练在 GPUcompute；耗时计算不在登录节点执行。项目使用 pp、PYTHONPATH=src:.；不用 rtk proxy 前缀。
- 写 module load/Slurm GPU 脚本前 module avail/spider 核验；gnu9（非 gcc）、Miniforge/3、cuda/11.5 按实际可用模块。GPU job 核验 PyTorch/CUDA 兼容性。
- Slurm 日志 slurm_logs/%x-%j.out/.err；提交前保证目录存在。RealMemory 限制用 --mem=0 或省略；节点健康以实时检查为准，用户指定 c8 的历史作业不转化为未来默认。
- 数值作业省略过紧 --time 或采用宽裕上限；不得自动复用已消耗预算。写 /data/lab/simulation/BetaBattery 前核验创建、临时写探针和≥5 GB 空间，失败回退 results 并告警；不要直接创建 /data/lab 顶层。
- 局部合同见 data/AGENTS、data/LG_MJ1/AGENTS、data/VITO_MJ1/AGENTS 与 src 各模块 AGENTS。继承本文件；历史实现不能覆盖当前主线合同。
