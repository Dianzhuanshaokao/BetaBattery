# SBI_0.1C 主线检查点

本目录保存0.1C MJ1 Q–V SBI结果。2026-09-28用户已将Joule data/LG_MJ1提升为主开发对象，VITO退为后线；原1C模型/VITO BOL保持原样。科学合同以根AGENTS/README为准，本目录保留历史运行证据。

> 2026-11-09 清理：按用户确认的彻底范围删除 `legacy_sbi_lg_mj1/`、`dfn_pilot/`、`training.progress/`、`region_exploration/`、`diagnostics/`、`joint_audit/`、`transport_bounds/`、`physical_prior/`、`latest_pilot_*.json`。保留 `simulations/`、`training/`、`posterior_evaluation/`、`real_identification/`、`closed_loop/`、`closed_loop_reproduction/`、`splits/`、`source_semantics/`、`inputs/`、`parameter_trajectory_cell_1/` 作为标准证据。下文历史段落仍描述已删除的运行，其路径不再解析。

- 数据角色：`Joule-adapted`，不是 Joule 外部盲验证。
- 目标：名义 100–500 圈 RPT 的当前有效 11D 参数，不称为 BOL；7D 退化参数不变。
- 已确认观测：完整 CC-CV，100 点双通道 `[Q_Ah/3.5,(V-2.5)/1.7]`、float32，源容量均匀取点并线性插值，不裁剪、不伪造时间、不加实验噪声。
- 已确认 prior：作者公开训练脚本原 11D 范围，仅为诊断基线；配置及源哈希在 `configs/sbi_0p1c.json`，不改变旧 pickle prior。
- Stage A1 阶段链：405条实测名义0.1C完整CC–CV放电Q–V源记录 → `data/LG_MJ1/observations/` 中401条标准输入 → 11D SBI参数posterior及正向闭环。前两步为 `implemented`，辨识/闭环仍为 `experimental`；无真实参数真值，不构成科学验收。旧 `cleaned/` 是平行的retention/relaxation脉冲数据分支，关系与容量差异见[观测目录说明](../../data/LG_MJ1/observations/README.md)。
- `inputs/`：全部 405 条源文件的身份、哈希与异常清单；不删去不完整记录。
- 原 `observations/` 已按用户决定迁至并纳入 Git 管理的 [`data/LG_MJ1/observations/`](../../data/LG_MJ1/observations/README.md)：逐记录 Q–V 编码或未编码原因；编码成功不等于推断/物理验证完成。
- 首轮已完成：405 条源记录全部登记，401 条生成 `(100,2)` float32 观测；D/D_67、D/D_74、D/D_75、D/D_78 的四条不完整/复位曲线保留失败报告而不生成伪观测。三条 retention 差异仍带备注，编码取源 Q/V，不借表值补齐。
- 首轮输入入口与原1C回归的历史14项测试通过；逐个核验了401个观测的shape、dtype、有限性和哈希。此为当时验证，不等于新prior/训练已实现。
- 首轮 DFN 已完成：作业 `37206`，c8，39 分 53 秒，退出码 0；64 个原始候选全部尝试，60 个数值完成、4 个初始最大电压事件失败，没有补抽或配置错误。结果写 `dfn_pilot/37206/`，日志写 `slurm_logs/sbi01-dfn-pilot-37206.out/.err`。初期 `registration.json` 与 `latest_pilot_submission.json` 是历史快照；验收见 [报告](dfn_pilot/37206/acceptance/report.md)及 `latest_pilot_acceptance.json`。
- 本条为 37206 当时状态。网络训练与 posterior 已于 2026-10-13 执行，见下文"登记配方训练与全量 posterior 评估"。64 个候选中 47 个带体积分数组合警告；60 个完成结果中仅 16 个无此警告，sample 48 还出现 CV 起始采样电流方向异常。24 个完成结果起始带载电压高于协议 4.2 V。没有据此自动改 prior、裁剪、补值或重跑；数值完成不等于物理有效或正式训练验收。
- 联合物理prior v1已实现：eps_s_n∈[0.4,0.73]、eps_s_p∈[0.4,0.64]，theta保留proposal范围且满足2.5≤Up−Un≤4.2V；联合拒绝采样、域内解码及准平衡初态参数检查已接入入口。configs/sbi_0p1c_prior.json为新版本；用户独立批准的32候选forward作业37226已结束并完成数值/基础诊断验收。正式大规模/训练未授权，模型适用性/可辨识性待验证；configs/sbi_0p1c.json仍为37206历史基线。
- Git检查点只显式选择本索引和小型验收证据；raw、逐样本trace、模型大数组、scratch与日志不整目录提交。标准化 Joule Q–V 输入是独立受控数据集，现位于 `data/LG_MJ1/observations/`；registration/submission是历史快照，不能当最新完成状态。

入口（项目根目录、pp 环境）：

```bash
PYTHONPATH=src:. python scripts/sbi_0p1c.py register --extracted-root /path/to/audited/extracted --output-dir results/11D/source_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py prepare --extracted-root /path/to/audited/extracted --output-dir results/11D/source_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py prior --count 32 --seed 7 --output-dir results/11D/math_run
```

重复输出拒绝覆盖，可用 `--output-dir` 指定另一独立运行目录。源目录、审查目录及解包缓存可分别通过 `--data-root`、`--source-audit-root`、`--extracted-root` 指定。所有源文件只读。

## 主线文档切换检查点（历史）

2026-09-28：根README/AGENTS及相关局部规范切换Joule主线；新文件命名、功能状态、每轮依赖核查与及时清理成为项目要求。0.1C源/配置/CLI/Slurm/四个对应测试进入同一检查点；本次轻量回归16项通过，没有新增DFN。

保留的科学证据为405条输入索引、来源校验/成员清单、37206汇总与小型验收报告/图/CSV。观测NPY、逐样本trace和大数组仅本地保留；scratch中作者源、解包和审查证据仍有依赖，未删除。旧VITO固定1C未提交文件、既有OCP文件删除及约19GB历史归档不纳入此提交/清理。没有为整理新建平行输出目录或复制raw。

小型verification中的绝对路径是历史运行provenance，不是可移植默认；此文档切换时点尚未收束依赖。原registration/submission快照不作为最新完成状态；以37206验收为准。

## 联合物理先验数学与静态检查点

2026-09-28：[报告](physical_prior/author_box_baseline/report.md)、[数学诊断](physical_prior/author_box_baseline/mathematical_diagnostics.json)和[CLI 登记](physical_prior/author_box_baseline/prior/report.json)。512 个数学抽样完成静态映射检查；另用 20,000 个纯数学样本和 1001×1001 联合 OCV 域网格核对边缘分布。本检查点未运行 DFN 求解、sample48 重放、训练或后验计算。

默认 CLI 使用新物理先验；`register`/`prepare` 要求显式指定解包根目录，不读取本机历史路径。作者源码 SHA 只作为登记来源信息，旧权重缺失不阻断流程；官方分卷、成员、CRC 和身份核验保持不变。pilot 默认新配置无法匹配旧 37206 的审批哈希；新预算须另行确认并登记。下一批建议见 [.superpowers 计划](../../.superpowers/plans/sbi_0p1c_forward_budget.md)。

本检查点只保留一份报告、配置、候选矩阵和小型诊断证据；不重复保存 20,000 个样本数组。既有 401 条观测、37206 产物、raw/cleaned 和历史 scratch 均保持原样，未清理历史数据。数学域内抽样不等于有效正向训练样本，更不代表后验有效或 11D 可辨识。

## 新先验 32 个候选的 DFN 检查点

用户以“确认推进”批准了独立预算 `configs/sbi_0p1c_physical_pilot.json`：32 个候选、seed 1、提议上限 4096，失败不补抽，不含训练、后验计算或 sample48 重放。唯一作业 37226 在 CPUcompute/c5 运行 16 分 49 秒，状态为 COMPLETED/0:0；32/32 个样本均达到数值完成条件。两段命名事件、trace 重新编码和合并数组、401 条实测编码哈希及保护哈希均已核验。无几何警告、起始带载电压高于 4.2 V 或已保存采样点电流反向。详见[验收报告](dfn_pilot/37226/acceptance/report.md)、[审计记录](dfn_pilot/37226/acceptance/audit.json)和[诊断图](dfn_pilot/37226/acceptance/prior_predictive.png)。

这 32 条曲线的有限样本最小/最大包络覆盖 32.678% 的实测编码点，不能视为后验覆盖率或模型适用性验收。实测附近的参数区域、状态近似、模型误差和低倍率灵敏度仍待诊断。sample48 的 OCV 约为 4.925 V，位于新域之外；只读核查不等于重放或解决其 CV 异常。该预算已耗尽，不自动重交、补抽或启动正式规模运行。

保留 37226 约 31 MiB 的单份作业索引、配置、32 条轨迹/观测/结果、合并数组和小型验收证据。提交临时记录收录于作业的 `submission.json`；一次性审查源码只作为该检查点证据保留，未增加长期 CLI 或 scratch 依赖。未覆盖、迁移或删除原 37206、401 条编码、raw/cleaned 或历史缓存。

## 实测附近区域与灵敏度准备（新增正向求解为 0）

[已有数据诊断](diagnostics/measured_region/report.md)核验了 401 条实测曲线和 32 条已完成的正向模拟，并分别报告真实 Ah 轴上的容量差、共同容量覆盖及 V-RMSE。32点仅6个库存上限能达到最小实测容量、2个达到中位数/最大值；实际达到为3/2/2。全部实测起点高于32点最高带载V，差13.645–18.346mV；296条略超4.2V的源值保留，不clip、不据此认定噪声或偏置。

完整容量覆盖参考的最小V-RMSE中位数约89.293mV。必要库存产品域与多参数同时变化的相关仅是诊断线索，不是参数识别结果；不能因原始Q与D_s相关低而冻结扩散维度。局部/全域灵敏度未实施；准静态数学候选探索已在下一检查点实现，真实DFN验证预算仍待确认，未授权正式规模/训练。

当前只新增小型库函数/8项测试与一份诊断索引、CSV、两图/源码；未复制raw/观测数组或重写旧结果。两张图的未验收标签/颜色版本、库存舍入常数复核前小件可恢复归档到scratch/SBI_0.1C/diagnostics_20260928T130945Z_*，各origin.json登记原路径；正确重复表已核验后清理。这些归档不是运行依赖，不扩大到历史scratch/raw清理。

## 准静态候选区域探索（2026-09-29，新增正向求解为 0）

用户确认数学区域探索、三条实际容量最小/中位/最大代表曲线，以及按全 Q 电压 RMS 排序。[报告/图](region_exploration/parameter_backbones/regions/report.md)、[机器报告](region_exploration/parameter_backbones/regions/report.json)、[四维顺序统计](region_exploration/parameter_backbones/regions/rank_order_statistic_bounds.csv)保留401条源检查、20,000×11原prior数学池（seed12）和三条全Q评分；不改变prior、加偏置/噪声或造时间。全Q表示完整源容量范围的既有100点均匀网格。最低/中位/最高曲线的库存支持候选为4438/1817/980，最佳RMS为22.73/30.65/40.10mV，最佳起点仍低66.56/81.87/80.61mV；数学支持不等于带载可行或完整CC-CV完成。

新增 `sbi_0p1c_region_exploration` 和对应的 13 项测试，复用 CLI `explore`（并测试独立路径）；近似骨架只使用四个库存/初态维度，七个传输维度保留但未估计。前 1/10/100 的范围仅是有限样本池的顺序统计，不是可信区间或新先验范围。[12点完整DFN提案](region_exploration/parameter_backbones/regions/dfn_validation_proposal.json)发布时approved=false，保留该历史快照；后续批准与完成见下一节，局部差分及正式大规模仍待确认。

本检查点只保留一份候选池/评分、两张图、报告/哈希/版本信息、候选 CSV 和小型一次性审查源码；未复制 raw 或 401 条编码，也未增加对 scratch 的稳定依赖。既有源、37206/37226、旧权重与7D保持原样；自身临时绘图缓存/collect日志收尾清理。

## 骨架候选12点完整DFN验证（2026-09-29，预算已结束）

用户以“批准”授权上述 12 点提案；原提案 `approved=false` 作为历史状态保留，新执行预算 `configs/sbi_0p1c_region_validation.json` 登记了批准和完整固定坐标表。唯一作业 37254 于 15:28:52+08:00 在 CPUcompute/c9 启动，15:36:42 结束，耗时 7 分 50 秒，状态为 COMPLETED/0:0；单 worker、1 CPU、mem=0、no-requeue。原协议、求解器、网格和 period 均未改变；12/12 个样本达到数值完成条件，无补抽。两个已完成历史参考只用于提供传输块，不重算旧 sample6/19，也不永久冻结 11D；新设计点不作为 IID 先验训练样本。

固定坐标表的数量、联合域和坐标 SHA、原执行入口的源码绑定与失败保留均按 RED→GREEN 流程通过；相关回归测试 91 项通过，全仓库收集到 525 项测试。复用现有正向计算 CLI/Slurm 入口；预算已结束，不自动重交。见[验收/比较报告](dfn_pilot/37254/acceptance/report.md)、[审计记录](dfn_pilot/37254/acceptance/audit.json)及[控制对照图](dfn_pilot/37254/acceptance/dfn_backbone_comparison.png)。命名事件、CSV重编码、合并数组、401实测/保护哈希通过；无几何/起始过压/保存采样点电流反向。

三个目标容量最近点为新候选1/5/9，差−0.703/+0.925/−1.356mAh，带载起点仍低72.78/88.06/86.59mV。最低/中位/最高目标严格完整容量覆盖数为0/1/0；候选5完整Q的V-RMS30.09mV，候选1/9为99点共同Q的19.03/35.39mV，不外推端点。同骨架两传输块容量差185–273mAh、起点差43.69–47.79mV；这是整体七维块对照，不是单维灵敏度或因果归因。采样积分最大差2.393mAh保留；差分、正式规模、训练/posterior未授权。

只保留37254约14MiB的一份候选/配置/12条trace及观测、合并数组、submission/验收索引/图和一次性审查源码；自身临时review/collect/font cache收尾清理。未新增scratch稳定依赖，raw/旧结果/权重/7D未改动或清理。

## 七维传输参数边界静态审查（2026-09-29，新增forward=0）

[报告](transport_bounds/endpoint_response/report.md)、[端点映射读数](transport_bounds/endpoint_response/endpoint_mapping_checks.csv)和[已有范围覆盖](transport_bounds/endpoint_response/bounds.csv)核验了 11D 前七维。两个实测附近参考背景下的 28 项低/高端映射、单维倍率和无需求解 DFN 的参数处理检查均通过；`D_s` 是 sto 函数系数，`D_e`/`sigma_e` 是浓度函数倍率，`R_f` 是活性界面比膜电阻。未改变先验、模型、求解器或科学预算。

新物理prior已验收的44次forward只含32套不同七维块，每维精确端点的已有forward数量均为0；不能从本证据收缩真实参数范围。候选5背景的负/正极扩散低端初始R²/D约203/17.3小时，而原候选5实际模拟CC为8.748小时，这是渐近线索，不是排除阈值。正函数证明不等于经验浓度全域有效或带载可行。

具体[30点单维端点DFN提案](transport_bounds/endpoint_response/endpoint_proposal.json)发布时approved=false，完整坐标/CSV已静态核验；该历史快照保留，后续批准与执行见下一节。此为端点响应检查，不是局部导数/全域敏感指数；不永久冻结骨架，不当IID训练样本。

本次只保留约58KiB的一份报告、静态CSV/哈希、44条已有记录索引、30点未授权候选及一次性审查源码；无新增src/CLI/tests/scratch或raw副本。相关初态/观测/prior回归29项通过，保护哈希及清理清单见该检查点verification.json。

## 七维逐维端点DFN验证（2026-09-29，预算已结束）

用户“批准验证”授权固定30点：37254参考5/9各1次baseline重算+7维各上下端=15点，总30；独立configs/sbi_0p1c_transport_endpoint.json登记完整坐标、源码/提案SHA及批准。唯一作业37256于17:33:26+08:00在CPUcompute/c9启动，17:51:41结束，18分15秒、COMPLETED/0:0、30/30数值完成；1CPU/单worker/mem=0/no-requeue，原协议/solver/网格/period，未补抽/扩大扫描或训练。

复用现有固定设计执行分支和唯一 Slurm 入口，未改动 DFN 计算代码；入口回归测试 24 项通过，全仓库收集到 525 项测试。详见[验收报告](dfn_pilot/37256/acceptance/report.md)、[同 Q 响应 CSV](dfn_pilot/37256/acceptance/endpoint_responses.csv)和[响应图](dfn_pilot/37256/acceptance/endpoint_response_summary.png)。命名完成事件、CSV 重编码、合并数组、401 条实测哈希、候选/源码/保护哈希均核验通过；无几何警告、起始过压或保存采样点电流反向。两个基线重算的容量差≤1.10e-10 Ah、起始电压差为 0、编码差≤5.23e-16；该复现结果不代表求解器绝对误差界限。

两个骨架下负/正扩散低端分别少1.435–1.440/0.460–0.550Ah；k_n/k_p低端起始电压分别降低170.8–176.4/138.3–139.2mV。D_e低端容量变化小但同Q响应36.4–36.5mV；R_f高端同Q响应19.0–20.7mV。Ds/k部分上端响应较小，但无数值网格/容差对照或观测误差模型，不能当成零或确定的上界。各维baseline到端点距离不同，不用该表做等幅度灵敏度排名；原prior/11D不变。

本两背景全部单维端点仍至少有84.88/83.49mV的起点差，不能单靠七维端点检查消除当前骨架起点问题。保留37256约35MiB的一份候选/配置/30条trace/观测、合并数组、submission/Slurm记账/验收与一次性review源码；清理自己的临时collect/review/font cache，无scratch稳定依赖、raw/旧结果删除或Git提交。

## 联合审计诊断（2026-09-29，新增forward=0）

[报告与图](joint_audit/qv_forward_consistency/report.md)、[源起点与编码核验](joint_audit/qv_forward_consistency/source_start_encoding_audit.csv)、[74 条正向模拟的三目标比较](joint_audit/qv_forward_consistency/existing_joint_residuals.csv)和[骨架折衷](joint_audit/qv_forward_consistency/backbone_tradeoffs.csv)确认 3 个分卷的 405 个源成员哈希及 401 条重编码逐元素一致，保留 4 条未编码原因和 3 条 retention 备注。源曲线首步 0.189 mAh 伴随 25.004–40.109 mV 下降，编码起点舍入差≤0.0001012 mV；没有实测电流、时间或 Step，因此不为首行赋予 OCV/加载标签，也不据此生成时间。首点只占三条参考曲线共同 Q 区间平方误差的 6.05–14.77%，其余点仍有 17.7–34.5 mV RMS；不删除或修剪标准观测。

复用20,000数学池，无权重比较完整Q RMS与起点绝对差，三代表12/8/7个非支配条目去重26个骨架；中位曲线pool18789的骨架RMS32.93mV/起点化学差7.17mV，不能把此前RMS最优骨架起点差当全域不适用证明。52点骨架×R_f控制设计有7个精确旧坐标，原[提案](joint_audit/qv_forward_consistency/joint_forward_proposal.json)approved=false保留历史快照，后续批准/执行见下一节。它是诊断设计，不是posterior/new prior/IID训练样本，也不覆盖全部七维联合变化。

既有diagnostics模块新增两项描述性函数及10项活跃测试，RED→GREEN后相关回归40项通过；全仓库collect-only535项。保留一份小型CSV/两图/完整设计与执行子集/映射、提案和一次性审查源码；未复制raw/401观测，无新CLI、训练/噪声/切分/7D或scratch稳定依赖。源解包仍须显式输入，历史源缓存未删除。最终保留清单及保护哈希见检查点verification.json。

## 骨架×R_f联合DFN验证（2026-09-29，预算已结束）

用户“批准”45点新预算，独立configs/sbi_0p1c_joint_validation.json绑定完整执行坐标/提案/映射/复用观测/源码SHA。7个旧结果只复用不重放；全设计26骨架×2传输块=52，两个块仅R_f不同，六个传输维仅在控制对照中保持，不永久固定。唯一作业37261于19:27:23+08:00在CPUcompute/c9启动，19:46:35结束，19分12秒、COMPLETED/0:0、45/45新点完成；1CPU/单worker/mem=0/no-requeue，原协议/solver/网格/period，无补抽。

入口 24 项回归、全仓库收集的 535 项测试，以及候选、复用、源码和保护哈希检查均通过。[验收报告](dfn_pilot/37261/acceptance/report.md)、[52×3 诊断表](dfn_pilot/37261/acceptance/joint_design_diagnostics.csv)、[实际加载前沿](dfn_pilot/37261/acceptance/loaded_tradeoffs.csv)、[R_f 成对响应](dfn_pilot/37261/acceptance/Rf_pair_responses.csv)和两张图均已发布。命名事件、CSV 重编码、45 点合并数组、7 条复用记录和 401 条实测哈希核验通过；没有几何警告、起始过压或保存采样点电流反向。45 条 Casadi 警告恢复后均完成；积分最大残差为 0.567 mAh，不应将其视为求解器误差容差。

三目标严格完整容量覆盖46/27/4个设计点，全Q RMS最小参考为新job样本21/42/34（design23/47/39），RMS18.04/21.80/31.81mV、Q差+0.634/+0.425/+8.043mAh、起点低52.12/33.69/26.88mV。完整容量下起点最近的参考低6.53/6.86/7.00mV，RMS却为74.29/82.39/41.02mV；不设权重强选唯一骨架。最大目标容量最近仍是复用37256/15，欠1.356mAh/99点，不能当全100点误差。

全Q RMS参考在原始首个正Q=0.189mAh处的电压差为−13.18/−2.94/−0.78mV，起点语义值得审阅，但没有实测I/time/Step，不能裁首行或改观测/initial_soc/OCV。只保留37261约52MiB的一份45新曲线/数组、52点引用索引/比较/两图/审查源码，7旧曲线不复制；临时collect/review/font cache收尾清理，无raw/旧结果/scratch清理或Git提交。prior/训练预算不变。

## 源起点/RPT准备与误差结构核实（2026-09-29，新增forward=0）

[报告](source_semantics/rpt_preparation/report.md)、[证据](source_semantics/rpt_preparation/evidence.json)和 [S13](source_semantics/rpt_preparation/figure_s13.png)用于核对本地登记论文（PDF 第 12 页对应印刷版 Methods 第 11 页，S13 位于 PDF 第 30 页）、Mendeley 说明和 Zenodo v1.0.4 文件字节。名义脉冲诊断后充至 4.2 V 并 CV 至 0.05C，再按同一参数完整放电；10/30 分钟 Rest1 与 20 分钟 Rest2 属于 SOC 脉冲步骤，文献未记载满充后额外长时间静置。S13 低分辨率图不能排除短暂停顿，因此既不假定等待为 0 秒，也不据此断言浓度梯度已消失。只读扫描了 37 个官方 Python/Notebook 文件，未找到原 Q–V 生成流程或首行事件筛选链。

Q=0源行仍不赋OCV/加载/末次CV标签，无I/time/Step，不能重构实际准备状态；设备CRC05-10确认但实际版本/量程/校准未取得，官网403且未采用二手CRC2参数。401条Q网格与单一末端容量构造逐元素相同，不能按100个独立容量测量加噪。昨日[误差结构提案](source_semantics/rpt_preparation/observation_error_proposal.md)是历史快照；2026-09-30用户明确当前SBI训练无需先确认误差结构，[当前备忘](../../.superpowers/specs/sbi_0p1c_observation_error.md)仅供可选后续研究。未设Gaussian/Student-t或尺度，不用拟合残差标定sigma，不改原数据/观测/prior/loss。

此检查点保留报告、证据/代码扫描索引、容量构造检查CSV、一张原论文截图和一份已撤回前置地位的历史误差提案；原PDF/代码/原始数据不复制，无新src/CLI/tests/Slurm或scratch依赖。提案原字节SHA由该检查点verification.json登记；该清单是2026-09-29快照，所记当时「训练不允许」结论已被2026-09-30用户决定取代。该检查点没有新DFN、误差生成或训练，后续数量与切分决定见下一节；误差结构不是训练前置条件。

## 论文规模模拟数量与模拟集切分（2026-10-07，defined_not_implemented）

用户已确认 **50,000次固定forward尝试、失败不补抽、成功样本按90%/10%分训练/验证**，见[论文规模计划](../../.superpowers/plans/sbi_0p1c_paper_scale_budget.md)。全部成功时为45,000/5,000；有失败时只对实际成功样本切分，保留失败原因和选择效应，不用真实曲线拟合误差额外筛选。随后真实电芯57/12/12也已确认并落实，见下一节；训练配方仍为论文参考草案。

该模拟预算确认时点只同步计划与合同/索引，未提交模拟/训练作业；后续候选冻结及大规模工程实现见下方正式模拟检查点，旧诊断设计点和已耗预算未复用。

## 真实电芯57/12/12清单冻结（2026-10-07，implemented，新增forward=0）

用户确认按 57/12/12 颗电芯划分开发集、验证集和测试集。唯一[配置](../../configs/sbi_0p1c_real_split.json)和 [sbi_0p1c_split](../../src/calibration/sbi_0p1c_split.py) 经现有 CLI 的 `split` 操作生成了[报告](splits/real_cell_split/real_split/report.md)、[清单](splits/real_cell_split/real_split/manifest.json)、[电芯清单](splits/real_cell_split/real_split/cells.csv)、[记录清单](splits/real_cell_split/real_split/records.csv)和[验收记录](splits/real_cell_split/real_split/verification.json)。同一电芯五个RPT不跨集合，源记录285/60/60条、有效观测284/58/59条、未编码1/2/1条；全部405身份、质量备注/拒绝原因保留，401数组和报告哈希一致，不复制观测。

只依据四阶段名义M/D/H历史选ID；每阶段M/D/H各19/4/4颗，三个集合都覆盖任意两阶段的全部9种协议对，验证/测试每种1或2颗。此前测试末两阶段只有3/9覆盖的候选已替换；新选择不使用电压/容量值、拟合残差或质量备注。全历史高阶平衡未保证，已有诊断暴露不恢复为外部盲验证，真实曲线没有11D真值、不直接作为NSF监督训练对。

保留一个小型检查点（manifest、两个CSV、报告、verification），稳定依赖仅为唯一配置/模块和现有CLI；活跃测试验证隔离、完整来源、失败记录、阶段/阶段对覆盖、哈希漂移拒绝、输出不可覆盖和无scratch/旧权重/prior依赖。无新数组、Slurm、GPU训练、posterior或scratch依赖，无raw/历史结果删除。候选数量和模拟90/10合同保持已确认，大规模模拟/训练尚未启动。

## 正式模拟工程与50000数学候选（2026-10-07，implemented，DFN尝试=0）

[工程报告](simulations/registered_recipe/simulation/report.md)、[冻结清单](simulations/registered_recipe/simulation/manifest.json)和[验收记录](simulations/registered_recipe/simulation/verification.json)对应唯一[预算配置](../../configs/sbi_0p1c_simulation.json)、`sbi_0p1c_simulation` 模块、现有 `prepare-simulations`/`collect-simulations` CLI，以及轻量 CPUcompute worker/Slurm array。50,000 个候选彼此不同且均位于联合数学域内；100×500 分片完整且无重叠，seed 为 20261007，生成了 102,400 个数学提议样本。完整 RNG 状态、源码、配置和候选矩阵的 SHA 均已冻结。新模块没有改变物理先验、求解器、编码或既有诊断预算。

单次尝试账本先持久化claim，再forward；同分片互斥，完成/失败不重跑，旧未完成claim记interrupted不补抽，配置异常中止分片并保留完整traceback。成功完整轨迹/原编码无损压缩；只有全体终止ID验证后才合并真实成功样本，按固定split_seed20261008分90/10。训练ID是全局候选ID，须映射至压紧数组行号；失败选择效应单列，工程非空标志不等于模型科学验收。99项相关回归通过，合成runner验收没有真实DFN求解。

GNU9/Miniforge 和 `pp` 环境导入检查、CPUcompute 实时查询、bash 语法检查及 `sbatch --test-only` 均通过；test-only 预测的作业 ID 不代表实际作业。当前使用共享 home 下的 results 目录，冻结写入探针和 64 GiB 空间检查通过（当时约有 21,575 GiB 可用）；冻结时 lab 路径检查失败会回退到本地结果目录。正式 array 模板包含 100 个任务、最多 8 个并发、每任务 1 CPU，设置 no-requeue，且不设过短的 time/mem 限制。本检查点未提交 DFN 或 GPU 训练/posterior 作业。

保留一个约4.2MiB候选检查点（50000×11矩阵、两份冻结配置、manifest、工程报告与verification）；未来成功的原轨迹仅在各自分片保留，合并不再复制轨迹。新增配置/模块/薄worker/Slurm脚本与活跃测试均为稳定入口，未生成一次性CLI或scratch依赖；raw、401实测、旧模型/诊断结果未改删。默认结果忽略，未整目录加入Git。

## 正式模拟作业提交（2026-10-08，DFN执行中）

用户指定使用 c6 节点、每节点并发 48 个任务、每个模拟使用 1 核。唯一作业 **37614** 于 2026-10-08T11:18:10+08:00 提交；`ArrayTaskId=0-99`、`ArrayTaskThrottle=48`、`ReqNodeList=c6`、`NumTasks=1`、`NumCPUs=1`、`CPUs-Task=1`、`no-requeue`。提交后 c6 有 48 个已分配和 4 个空闲 CPU。提交记录见 `simulations/registered_recipe/simulation/submission.json`。

- 冻结脚本 `slurm/sbi_0p1c_simulation.sbatch` 的SHA在冻结manifest的`source_sha256`中被绑定，且`_load_run`每个分片启动都校验；因此**未修改该脚本字节**，资源以sbatch命令行覆盖下发：`sbatch --array=0-99%48 --nodelist=c6 slurm/sbi_0p1c_simulation.sbatch`。脚本内默认仍为`%8`，运行根内`simulation_config.json`快照仍记`array_concurrency:8`，二者均保持不变；实际节流48记录在submission.json。
- 提交前核验：冻结运行`_load_run`通过（50000候选、100分片、候选/源码/包版本哈希一致）；相关回归76项通过；`sbatch --test-only`在c6通过；结果盘约22TiB可用（冻结前要求64GiB、分片前5GiB）。
- 提交后~80秒：48个分片目录、232条结果全部`completed`、0 `forward_failed`、0 `configuration_error`，232个npz工件。这是执行进度，不是数值/科学验收；失败不补抽，配置异常只中止其分片。
- 结束后须在CPUcompute执行`collect-simulations`（需读取完整工件核验SHA），不在登录节点做正式50000项收集；合并前要求全部ID有终止记录且无配置异常。

## 冻结训练数据集（2026-10-09，已合并，训练未执行）

`collect-simulations` 已执行，[冻结数据集](simulations/registered_recipe/simulation/dataset/manifest.json)落在模拟运行根下：50,000次固定尝试中**49,748条完成 / 252条前向失败**，成功样本按split_seed 20261008 分为 **train 44,773 / validation 4,975**，`solver_success_conditioned_dataset: true`，失败选择效应为 `success-only data; mathematical prior unchanged; all failures retained by candidate ID`。产物为 `completed_samples.npz`（候选ID + 11D坐标 + 100×2编码观测）、`train_ids.npy`、`validation_ids.npy`、`attempts.json`（约89MB，完整失败记录）及逐文件SHA的manifest。

训练ID是全局候选ID，不是压紧数组行号，须经`candidate_ids`用`searchsorted`映射（成功子集ID不连续）。数据集只读：训练器只校验哈希与覆盖，从不改写该目录。此检查点只是把已完成的模拟工程收口，训练与posterior仍未执行。

## 200D→11D SNPE/NSF 训练器交付（2026-10-09 交付审阅；2026-10-13 签署批准，训练已于同日执行）

签署清单与签署记录（含三条已确认条目）见 [.superpowers/specs/sbi_0p1c_trainer.md](../../.superpowers/specs/sbi_0p1c_trainer.md) §0。**2026-10-13 用户签署批准**：`configs/sbi_0p1c_posterior.json` 现为 `approved=true`/`training_allowed=true`/`authorization="2026-10-13 project-owner sign-off …"`；签署只授权、不排期，提交时机由用户决定，用户随后以**作业 38056** 执行了登记配方。校验器仍在任何 torch 代码之前检查这三项。同时决定训练后做全量 posterior 评估（`max_evaluation_points` 512→4,975），该评估以**作业 38073** 完成并发布。**配方与 2026-10-09 交付逐字节相同**，当时只改授权字段与评估上限。

- 稳定入口：`sbi_0p1c_training`（冻结数据集校验与 SNPE/NSF）、`sbi_0p1c_training`（200D→11D SNPE/NSF，FCEmbedding 200→64）、`sbi_0p1c_posterior`（唯一发布推理对象，区域感知）、`sbi_0p1c_posterior_eval`（逐维描述性验证），CLI动作为 `train-posterior`/`evaluate-posterior`，执行走 `slurm/sbi_0p1c_training.sbatch`（GPUcompute）。
- `configs/sbi_0p1c_posterior.json` 的**训练超参**逐字取自作者公开 `generate_model_MJ1.py` 第138–139行的 `inference.train(...)`：`max_num_epochs=200`、`learning_rate=5e-4`、`training_batch_size=256`、`clip_max_norm=21.0`、`validation_fraction=0`（作者自己写 0）。**flow 规格不是作者的**：作者第112–117行声明 `flow_step=9`/`bin=9`/`tail_bound=3.0`/`res_block=9`/`hidden_feature=256`，但第128行只调用 `posterior_nn(model="nsf", z_score_x='structured')`，这些值一个都没传入；因此 `num_transforms=5`、`num_bins=10` 是 sbi 0.26.1 默认值，`hidden_features=128` 是在默认 50 之上抬高的。两处已注明的偏离：`z_score_x` 由 `structured` 强制为 `none`（会丢掉 200 维通道结构），`hidden_features` 50→128（条件200D）。
- 待批准偏离（**2026-10-13 均已确认**）：`validation_fraction=0` 只能由外层200轮循环表达（round-0损失 `-log q(theta|x)` 不含先验项）；TARP 不实现（区域外密度恒为 `-inf`，先验↔保留坐标线段会离开区域）。两条都登记在配置/模块/报告中，不静默处理。
- 验证产物（`evaluate-posterior`）为逐维 posterior均值偏差/RMSE、收缩、覆盖率、SBC秩直方图与χ²、区域外泄漏比、保留集负对数密度，全部带阈值注释且 `verdict_emitted: false`；SBC/覆盖率是描述性的（保留坐标来自成功条件化区域，校准保证不成立）。成本上限 `max_evaluation_points=4975`（共4,975，已等于全集）为成本而非科学选择，2026-10-13 由 512 提高，评估不再丢点。
- 真实电芯不参与训练（`real_cells_used_for_training: false`），训练报告里 `posterior_generated`/`scientific_acceptance` 恒为 false——训练产出权重，posterior 由 `evaluate-posterior` 另行发布。重复输出拒绝覆盖，staging后原子发布；源码漂移默认拒载，只有调用方逐文件给出理由才放行，且理由与两份哈希一并进报告（见下文 `source_verification`）。

## 登记配方训练与全量 posterior 评估（2026-10-13）

### 作业 38056：200 epoch 训练（用户提交）

`slurm/sbi_0p1c_training.sbatch`，GPUcompute/c1，**COMPLETED**，`wall_time_s=1413.66`（约 23.6 分钟）。产物落在本目录 [`training/`](training/)：`estimator.pt`、`estimator_spec.json`、`manifest.json`、`training_report.json`、`base_config.json`、`training_config.json`；逐轮审计痕迹留在 `training.progress/`（该目录不进发布件，见上文冒烟小节）。

`registered_recipe_reproduced: true`、`registered_recipe_deviations: []`、`source_drift_during_training: []`、`epochs=200`/`epochs_planned=200`、`rows_per_epoch=44,544`、`training_example_count=44,773`/`validation_example_count=4,975`、`checkpoints_written=20`、`final_train_loss=-4.1570`（首轮 `6.5170`）。`device_identity` 记录 RTX 3080 Ti / 驱动 570.133.07 / CUDA 12.8 / cuDNN 91900，且 `deterministic_algorithms: false`——**重跑同一配方不保证得到同一份权重**，这一点决定了下面漂移处理的取舍。`posterior_generated`/`scientific_acceptance` 在该报告里仍为 `false`：训练产出的是权重，不是验收结论。

### 评估链路上的三个缺陷（作业 38068 / 38071 / 38072 失败，38073 完成）

全量评估由 `slurm/sbi_0p1c_posterior_eval.sbatch` 执行。前三次提交都失败，且**每次失败都暴露一个真实缺陷**，不是环境问题：

| 作业 | 结果 | 失败原因 | 处理 |
|---|---|---|---|
| 38068 | FAILED 17 s | `Sbi0p1cPosterior` 从不记录 estimator 所在设备，`--device cuda` 下把 CPU 的 `x` 送进 CUDA flow | 记录设备并在每个入口搬运张量；`tests/test_sbi_0p1c_posterior.py` 用 meta 设备固定该不变量 |
| 38071 | FAILED 立即 | `verify_training_run` 正确拒绝：修复改了 `sbi_0p1c_posterior.py`，与 38056 发布的源码哈希不符 | 不绕过检查，改为**逐文件、必须带理由**的显式接受（见下） |
| 38072 | FAILED 10:40 | sbi 的批量拒绝采样按 `num_accepted.min()` 跨**全部**条件前进，4,975 列一次调用几乎不可能推进 | `sample_batched` 按 `CONDITION_CHUNK=32` 分块调用 sbi |
| 38073 | **COMPLETED 3:40** | — | 发布 `posterior_evaluation/` |

38072 的失败值得记下机理，因为它表面上看起来像"模型坏了"：日志里是 `Only 0.000% proposal samples are accepted`。实测并非如此——在全 4,975 个保留条件上，flow 原始 draw 的盒内比例是 **均值 0.8688 / 中位 0.9250 / 最差 0.0350，没有任何一个条件是 0**。0.000% 是 sbi 在"4,975 个条件、`max_sampling_batch_size` 被自身内存上限压到 20"时，对**单个 20 样本批次**取 `.min()` 的结果：最差条件 3.5% 的接受率意味着它有一半概率在该批次里一个都不中。改成 32 列一块之后，`32 × 4,000` 落在 sbi 的 `2**21` 内存上限内，不再触发它缩小批次，每块一趟走完。分块只决定多少条件同行，条件之间独立采样，**抽样分布不变**。

### 漂移接受（`source_verification`）

38071 的失败是检查在正常工作：`sbi_0p1c_posterior.py` 同时装着训练入口和推理包装器，修复落在后者，但哈希覆盖整个文件。**没有重训**，理由是重训带来的变化比漂移本身更大（`deterministic_algorithms: false`，重训会换一份权重），而两处修复只搬张量、只分批，不改权重、prior、区域掩码、样本数与 seed。因此 `verify_training_run` 增加 `accepted_source_drift`：逐文件、必须给非空理由，**其它任何漂移文件仍被拒**，**接受一个并未漂移的文件也报错**（防止过期接受悄悄放宽下次评估），运行自身的 manifest 不被改写。CLI 为可重复的 `--accept-source-drift NAME=RATIONALE`。

评估报告原样登记了这两个哈希与理由：

```json
"source_verification": {"enforce_source": true, "accepted_source_drift": {
  "src/calibration/sbi_0p1c_posterior.py": {
    "recorded_sha256": "24d3f8c82dcaafdf7d6c35dd7f092eb9c4dfaa3d4b89886125659d60ed93bef6",
    "found_sha256":    "a422764462ff9937d4d4a6e03d0d85afb997f6124975d86a1d55beb7f157c434",
    "rationale": "sampling-wrapper only: device placement (job 38068) and condition chunking (job 38072); no weight, prior, region mask, sample count or seed is affected"}}}
```

### 结果：[`posterior_evaluation/`](posterior_evaluation/)

设备 `cuda`、seed 20261010、**4,975/4,975 个保留点全评**（`evaluation_points_are_subset: false`）、区域外泄漏比 **0.0148**（阈值 0.05，未触发）、保留集负对数密度 `-3.6126`（联合量，非逐维）。全部为逐维描述量，`verdict_emitted: false`，不构成通过/不通过。

| 维度 | 历史 contraction（非宽度收缩） | 均值偏差 | 均值 RMSE | 保留坐标真值标准差 | SBC χ² |
|---|---:|---:|---:|---:|---:|
| log10_D_s_n | 0.313 | 0.036 | 1.381 | 1.734 | 70.1 |
| log10_D_s_p | 0.451 | 0.018 | 1.494 | 1.733 | 44.1 |
| log10_k_n | 0.388 | −0.181 | 1.428 | 1.745 | 57.0 |
| log10_k_p | 0.586 | −0.191 | 1.612 | 1.727 | 98.5 |
| D_e | 0.872 | −0.111 | 1.649 | 1.657 | 38.9 |
| sigma_e | **0.908** | −0.015 | 0.718 | 0.716 | 14.6 |
| log10_R_f | **0.910** | 0.043 | 1.161 | 1.161 | 17.4 |
| eps_s_n | 0.291 | −0.001 | 0.070 | 0.094 | 7.4 |
| eps_s_p | 0.161 | −0.001 | 0.035 | 0.071 | 222.7 |
| theta_n_init | 0.350 | −0.005 | 0.081 | 0.115 | 35.1 |
| theta_p_init | 0.081 | 0.005 | 0.019 | 0.055 | 906.9 |

2026-10-14 发布前勘误：原文把历史 `contraction` 当作后验宽度收缩，方向判读错误。依据当前 `_summarize` 源码及 38073 的 `evaluation_report.json`，该列实际为 `1 − std_i(后验均值_i) / std_i(保留坐标真值_i)`；它没有使用每个条件下的后验宽度。上表保留已发布数值，撤回此前“电解液/膜电阻维已被约束、库存/化学计量维基本未被约束”的解读。

- 用已发布的 `posterior_std_mean / prior_std_over_points` 直接复算，`theta_p_init` 和 `eps_s_p` 的宽度比约为 0.2565、0.4079；`D_e`、`sigma_e`、`log10_R_f` 分别约为 0.9852、1.0101、0.9981。后面三维的平均后验宽度接近保留坐标真值的经验散布，前面两维较窄。
- 这些比值只描述成功模拟子集上的后验形状；分母不是解析先验标准差，较窄也不能证明校准良好、参数正确或真实电芯可辨识。近似后验和该条件化样本集不保证满足理想总方差分解或标准 SBC 的适用条件。
- SBC 秩 χ² 中 9 维超过原登记的参考值 16.919；`theta_p_init` 与 `eps_s_p` 分别为 906.9、222.7。秩统计和覆盖率应单独描述，不能与历史 `contraction` 合成可辨识性验收。

[Issue #10](https://github.com/Dianzhuanshaokao/BetaBattery/issues/10) 的 evaluator schema/指标迁移未实施（相关 schema v2 代码、测试和文档改动已于 2026-10-14 回退）。该 Issue 现作为“是否以及如何改善真实 RPT Q–V 拟合效果”的非阻塞科学分支问题；它不在当前 P0 路径中，也不授权训练、DFN 或新增预算。当前 evaluator 与 38073 历史产物保持 schema v1；本节仅记录历史字段的语义勘误。后续主线见根 [Workthrough.md](../../Workthrough.md)。模型适用性、11D 可辨识性、7D 老化及真实电芯外部盲验证仍未验收。

## 真实 RPT 曲线 11D 反演与 DFN 正向叠加（2026-10-13，作业 38078）

第一次把闭环合上：一条**实测**曲线进 posterior，出来的 11D 再进 DFN 正向，看模拟落在离实测多远处。预算 `configs/sbi_0p1c_real_identification.json`，代码 `src/calibration/sbi_0p1c_real_identification.py` + `scripts/run_sbi_0p1c_real_identification.py`，Slurm `slurm/sbi_0p1c_real_identification.sbatch`。

**选谁**：development 切分、100 圈。电芯由登记规则决定——development 中在 100 圈有已编码记录的最小 cell id，即 **cell 1**（源成员 `D/D_1.csv`），只看身份不看曲线；validation/test 未触碰。求解器与协议逐字取自 `configs/sbi_0p1c_physical_pilot.json`（同一 constant-SEI 固定物理），复用设置不等于重跑那份已结束的预算。

**做了什么**：38056 的权重经 `verify_training_run` 钉死（沿用 38073 的那一条 `accepted_source_drift`，理由与两份哈希原样记入报告）；对这条真实曲线抽 1,000 个区域内 11D 样本；取 posterior 均值，加上在最强维度 `theta_p_init` 上 10%/90% 分位的两个**真实抽样**，共 3 个坐标各解一次 DFN。

| 正向 | 模拟容量 | Δ容量 | 起始 ΔV | 全 Q RMS | 起点残差 | 余下 RMS |
|---|---:|---:|---:|---:|---:|---:|
| `posterior_mean` | 3.2135 Ah | +18.8 mAh | −19.05 mV | **46.11 mV** | −19.05 mV | 46.30 mV |
| `posterior_draw_low` | 3.2033 Ah | +8.6 mAh | −13.45 mV | **36.67 mV** | −13.45 mV | 36.83 mV |
| `posterior_draw_high` | 3.1915 Ah | −3.2 mAh | −50.23 mV | **33.07 mV** | −50.23 mV | 32.85 mV |

实测 3.1947 Ah、4.1975→2.4985 V。三次正向都走到命名终止（`Voltage < 2.5 V` + `abs(Current) < 0.175 A`），公共容量覆盖 0.990–1.000，无失败、无补抽。图见 [`real_identification/overlay.png`](real_identification/overlay.png)，逐点数值见同目录 `identification_report.json` 与 `forwards.npz`。

**这次运行说明的最强的一件事，恰恰是不是"拟合好"**：三个坐标在传输/电阻维上相隔极远——`log10_D_s_n` 跨 3.15 个数量级（−14.20…−11.05）、`D_e` 跨 2.59（2.85…5.44）、`log10_R_f` 跨 0.51（−3.00…−2.50）——而三条曲线的全 Q RMS 只差 **13.0 mV**（33.07–46.11）。这是 38073 那条结论（`D_e`/`sigma_e`/`log10_R_f` 在该观测下几乎无信息）在真实曲线上的直接复现：**曲线根本不在乎这几个维度取值**。同时，posterior 均值并不是三个里拟合最好的那个（46.11 mV vs `draw_high` 的 33.07 mV），而容量最接近的 `draw_high`（−3.2 mAh）起点偏差最大（−50.23 mV）——容量与起点之间也存在取舍。

失配的形状在残差面板上很集中：膝部以外的 89 点残差全在 ±50 mV 内，膝部（2.85–3.2 Ah 的 11 点）模拟系统性偏高——`posterior_mean` +60…+184 mV、`draw_low` −51…+156 mV、`draw_high` −84…+101 mV。

**这次运行说明不了什么**：真实 RPT 没有 11D 真值，所以重合度是**唯一**可得的证据，而它无法把"参数正确"与"这组参数恰好复现了这一条曲线"区分开。报告里 `parameter_truth_available: false`、`verdict_emitted: false`，没有阈值、没有通过/不通过。它也不构成模型适用性验收：起点偏低、膝部偏差都指向固定物理（constant SEI，无 7D ageing）与这条老化曲线的差距。弱辨识维度上的 posterior 宽度仍是先验宽度，不是数据给出的结论。


## 全部 RPT 曲线闭环与指标汇总（2026-10-13，作业 38121，COMPLETED）

把 38078 的单曲线闭环扩到**全部 401 条**已编码曲线。预算 `configs/sbi_0p1c_closed_loop.json`，代码 `src/calibration/sbi_0p1c_closed_loop.py` + `scripts/run_sbi_0p1c_closed_loop.py`，Slurm `slurm/sbi_0p1c_closed_loop.sbatch`，产物目录 [`closed_loop/`](closed_loop/)。CPUcompute/c9，`00:57:31`，退出码 `0:0`。

**选谁**：`records.csv` 里全部 `encoded_not_inferred` 行，按登记顺序逐条取，逐条比对 `report.json` 字段与观测 SHA（4 条未编码只保留原因，不修补）。**没有按曲线观感选入或排除的余地**。协议不额外推断——登记成员路径 `<prefix>/<prefix>_<cell>.csv` 的前缀就是该电芯到本圈的协议史，对全部 405 行核验一致、0 处不符。求解器与协议逐字取自 `configs/sbi_0p1c_physical_pilot.json`；权重仍经 38078 那条唯一的 `accepted_source_drift` 钉死，读到的还是 38056 的 posterior。

**做了什么**：每条曲线 3 次 DFN 正向（后验均值 + `theta_p_init` 10%/90% 分位最近抽样，与 38078 同规则）加 1 次**共享参数基线**（各曲线后验均值的逐维均值）= 1,604 次求解。

| 覆盖量 | 值 |
|---|---:|
| 登记行 / 已编码 / 未编码 | 405 / 401 / 4 |
| 成功识别曲线 | 401 |
| 抽样失败 / 坐标失败 | 0 / 0 |
| 正向尝试 / 成功 / 失败 | 1604 / 1598 / **6** |

2026-10-14 按 `metrics.csv` 复核：6 次失败中，`posterior_draw_high` 为 5 次（cell 15/21/27/50/56），`posterior_draw_low` 为 1 次（cell 22 的 200 圈）；此前“全部为 high”的说明有误。历史诊断记录的失败为初始条件触发终止事件。**失败不作废、不补抽、不回填**；每次失败以 `status=failed` 整行保留在 `metrics.csv`，总计仍为 1598 成功、6 失败。

> **读 `failures.csv` 时注意**：本次发布的 `closed_loop/failures.csv` **只有表头（0 行）**，而这**不代表零失败**——它是 38121 发布时的分工，当时 `failures.csv` 只登记"从未走到正向"的曲线（抽样/坐标失败，本次确为 0），6 次正向求解失败只写在 `metrics.csv` 里，`report.md` 的覆盖表也照实报了 6。2026-10-13 已按用户决定在代码里修正：`forward_solve` 失败现在也写进 `failures.csv`（带 `label` 列），`forward_solves_failed` 与文件同源，报告文本同步说明。**已发布的 38121 产物不改写、不重跑**，故这份文件保持原样。

**指标汇总（全 Q 电压 RMS 中位数，mV）**

| 标签 | 总体 | 开发集 | 验证集 | 测试集 |
|---|---:|---:|---:|---:|
| `posterior_mean` | 57.4 | 57.3 | 57.7 | 57.6 |
| `posterior_draw_low` | 27.0 | 27.1 | 26.7 | 27.1 |
| `posterior_draw_high` | 31.3 | 30.9 | 32.7 | 31.0 |
| `shared_coordinate_baseline` | 60.4 | 60.3 | 60.2 | 61.5 |

逐曲线反演相对共享基线的中位增益：**−2.9 mV**（负=反演更贴合）。

三点读法：

1. **后验均值是三个坐标里最差的一个**（57.4 mV vs 27.0/31.3），而且只有它系统性高估容量（中位 Δ容量 +41 mAh），两个分位抽样反而落在零附近（−1.0/+1.4 mAh）。均值不是这套指标下的最佳点估计，这是 38078"均值不是最好那条"在 401 条曲线上的确认。
2. **随老化圈数单调变差**：`posterior_mean` 中位 RMS 46.6（100 圈）→ 62.3 mV（500），起点偏差 −22.4 → −42.4 mV，Δ容量 20.7 → 47.6 mAh。固定物理（constant SEI、无 7D ageing）对越老的曲线越是高估电压与容量。
3. **基线只在低圈数可用**：100/200 圈它反而比后验均值更贴合（42.0/27.6 mV），到 300/400/500 圈崩掉（60.4/85.3/99.8 mV，Δ容量中位最高 +138 mAh）。逐曲线反演的退化比共享坐标平缓得多。

分片之间几乎无法区分（development/validation/test 的均值 57.3/57.7/57.6，低分位 27.1/26.7/27.1）——**但这不构成盲测结果**：没有 11D 真值，且 38078 已反演过 development 里的一条曲线。`verdict_emitted: false`、`acceptance_threshold: null`，不构成适用性、11D 可辨识性或 7D 验收。

产物：`metrics.csv`（1,604 行，含失败行）、`failures.csv`、`summary.json`、`report.md`、`posterior_summary.npz`、`simulated_qv.npz`、`rms_by_checkpoint.png`、`capacity_delta.png`、`rms_by_piece.png`、`representative_overlays.png`、`manifest.json`。

## 单电芯 11D posterior 参数轨迹：cell 1（100–500 圈）

新增图表位于 [`parameter_trajectory_cell_1/`](parameter_trajectory_cell_1/)，包含 cell 1 五个已编码 RPT 的 11 个参数图。每个点是物理参数空间中的 posterior 中位数，误差棒为 10%–90% posterior 区间；这是参数后验范围，不是观测误差条或真实参数置信区间。

数据入口为 [`data/LG_MJ1/observations/README.md`](../../data/LG_MJ1/observations/README.md) 及 `data/LG_MJ1/observations/cell_1/rpt_<cycle>/observation_qv.npy`，源成员依次是 `D/D_1.csv`、`DM/DM_1.csv`、`DMM/DMM_1.csv`、`DMMM/DMMM_1.csv`、`DMMMM/DMMMM.csv`。后验来自已发布的 38056 estimator；每个 RPT 抽 1,000 个样本，使用配置 seed 20261011，在 CPU 上重放闭环作业 38121 的第一个 32 条条件批次。重放得到的五条曲线均值/标准差与 `closed_loop/posterior_summary.npz` 对应行最大差异分别为 `2.13e-6` 和 `3.72e-7`（model-coordinate space）。该作业没有重训 estimator 或运行 DFN。

`D_s_n`、`D_s_p`、`k_n`、`k_p`、`R_f` 先按 `10**z` 还原成物理值，再使用对数纵轴；其余六维保留线性坐标和线性纵轴。十一幅 PNG、长表 `posterior_summary.csv`、采样数组 `posterior_draws.npz`、来源/配置/代码哈希及输出哈希清单均在该目录；目录内 README 说明口径和限制。

| 参数 | 图 |
| --- | --- |
| `D_s_n` | [D_s_n.png](parameter_trajectory_cell_1/d_s_n.png) |
| `D_s_p` | [D_s_p.png](parameter_trajectory_cell_1/d_s_p.png) |
| `k_n` | [k_n.png](parameter_trajectory_cell_1/k_n.png) |
| `k_p` | [k_p.png](parameter_trajectory_cell_1/k_p.png) |
| `D_e` | [D_e.png](parameter_trajectory_cell_1/d_e.png) |
| `sigma_e` | [sigma_e.png](parameter_trajectory_cell_1/sigma_e.png) |
| `R_f` | [R_f.png](parameter_trajectory_cell_1/r_f.png) |
| `eps_s_n` | [eps_s_n.png](parameter_trajectory_cell_1/eps_s_n.png) |
| `eps_s_p` | [eps_s_p.png](parameter_trajectory_cell_1/eps_s_p.png) |
| `theta_n_init` | [theta_n_init.png](parameter_trajectory_cell_1/theta_n_init.png) |
| `theta_p_init` | [theta_p_init.png](parameter_trajectory_cell_1/theta_p_init.png) |

这些是每次 RPT 条件化后验的描述，不构成真实 11D 参数轨迹或 ageing 识别结论；参数随 RPT 的差异也可能包含状态近似、RPT 准备状态和固定模型失配。

### 当前源码复现核验（作业 38229）

用户授权的复现作业 38229 使用当前 calibration 源码，在 CPUcompute/c4、16 workers 完成1,604次 DFN 求解。输出另存于 [`closed_loop_reproduction/closed_loop/`](closed_loop_reproduction/closed_loop/)，不覆盖38121；作业日志见 `slurm_logs/sbi01-loop-repro-38229.out`。manifest 的10项输出 SHA 全部匹配当前文件，运行源码 SHA 与工作树一致；环境版本和38121登记值相同。

覆盖数值与38121相同：405条登记、401条编码、4条拒绝、1,604次求解、1,598成功/6失败，且失败的 `(index,label)` 集合相同。复现 `posterior_summary.npz` 四个数组逐元素一致；`simulated_qv.npz` 的归一化 Q 最大差 `5.96e-8`、归一化 V 最大差 `6.56e-7`（约 `1.11e-6 V`）。逐指标 RMS 最大差 `6.54e-8 V`，容量差最大差 `2.09e-7 Ah`；主体汇总按展示精度相同。

38121 的 `failures.csv` 当时只有表头；当前代码已修复 forward-failure 登记，38229 的该文件包含6条失败记录。运行时间、日志、manifest 和这些修复后的记录会因重跑而不同，不属于数值计算差异。没有修改38121输出或训练权重。

参数轨迹方面，当前代码按同一 seed/首个32条件批次重放 cell 1 五个 `(1000,11)` draws，与 `parameter_trajectory_cell_1/posterior_draws.npz` 逐元素一致，物理解码最大差为0。该目录所有15项输出 SHA 均匹配。不过，当前仓库仍没有 11 张 PNG/CSV 的持久化生成入口；已确认后验 draws 和图表文件完整，尚不能从仓库代码一键重绘整套图。目录 README 的 observations 示例路径仍是迁移前位置；当前观测入口为 [`data/LG_MJ1/observations/README.md`](../../data/LG_MJ1/observations/README.md)。

详细审计记录见根 [Workthrough](../../Workthrough.md) 与 [Achieve](../../Achieve.md)。

## 训练器 GPU 冒烟（2026-10-09 执行，产物于 2026-10-13 退役）

用户批准了两项工程改动，并同意先运行极短 GPU 冒烟：**逐轮记录日志**和**周期性保存 checkpoint**。两项改动均不触及科学选择（loss、训练样本行、切分、先验、区域或权重），详见 [.superpowers 训练规范](../../.superpowers/specs/sbi_0p1c_trainer.md) §8/§9。

冒烟用专用配置（`authorization_scope: "smoke"`、`checkpoint_every_epochs: 1`），`--epochs 2`，跑完整 44,773 行训练集，**不是正式配方**。

| 作业 | 节点 | 结果 | 退役前路径 |
|---|---|---|---|
| 37747 | c3 | FAILED 退出1（训练成功并完整发布，worker 摘要在其后崩溃） | `smoke.attempt1/` |
| 37748 | c3 | COMPLETED 退出0 | `smoke/` |

两次运行的共同报告值：`epochs=2`、`epochs_planned=200`、`epochs_overridden=true`、`registered_recipe_reproduced=false`、`steps_per_epoch=174`、`rows_per_epoch=44,544`、`rows_withheld_from_training=229`、`optimizer_steps=348`、`training_example_count=44,773`、`validation_example_count=4,975`、`checkpoints_written=2`、`solver_success_conditioned_dataset=true`、`posterior_generated=false`、`scientific_acceptance=false`、`real_cells_used_for_training=false`。`rows_withheld_from_training=229` 是 **每个 epoch** 被 `drop_last=True` 舍弃的随机尾批行数；它不是永久从训练集划走的 holdout。该 loader 保持注册的 sbi `validation_fraction=0` 数据加载约定。**这两次运行不构成 posterior、辨识性或适用性证据**，也不是 200-epoch 配方的复现。

- 实测每 epoch 中位数 **8.08 s**（37748 first/median/last = 8.369 / 8.079 / 7.789 s，wall 18.5 s；attempt1 = 10.289 / 9.015 / 7.740 s，wall 23.0 s），登记配方 200 epoch 外推 **26–28 分钟**（12 小时上限宽裕）。该外推只在同节点 c3、同驱动（570.133.07）下测得，且冒烟把 `checkpoint_every_epochs` 设为 1（每轮写 7.3 MB 快照），正式配方每 10 轮一次——因此偏保守。唯一可能使其变慢的机制是 27 分钟尺度上的热降频，2-epoch 运行看不到。
- 逐轮损失两次完全相同：`6.517032754832301` → `4.6880222339739746`（`optimizer_steps` 174 → 348）。
- 两次独立作业的 `estimator.pt` **逐字节相同**（SHA-256 `75b9005639df7cfab5dafc1769f7b54153a33330b42a23fee554405d7a1b84ec`）；8 个源码哈希中 7 个一致，唯一差异是修复过的 worker 包装脚本（`1f25429d…` → `78e2177d…`），`base_config.json` 与 `estimator_spec.json` 哈希一致。未设 `torch.use_deterministic_algorithms`，跨节点未验证。
- 冒烟暴露并修掉一个真实缺陷：worker 在训练成功后打印摘要时从 manifest 取只存在于 report 的字段而 `KeyError` 退出。此前该路径无测试覆盖。

### 退役（2026-10-13，工程清理）

删除 `results/11D/smoke/`、`results/11D/smoke.attempt1/` 与 `configs/sbi_0p1c_training_smoke.json`（共约 19 MB，含两份 2.4 MB `estimator.pt` 与两份 7.3 MB `checkpoint.pt`）。

理由是它们正是签署清单 §8.2 第 8/9/10/11 条描述的混淆源：发布件内嵌 `approved: true`、`status: "training_complete"` 与 `epochs: 2` 并排、`smoke.attempt1` 内嵌路径仍指向 37748 的目录、`estimator.pt` 本身是可加载的完整 11D NSF。正式训练会在同一 `results/11D/` 下发布同名 `training/` 目录，留着这两份半成品只会让"哪一个是真结果"必须逐字比对哈希才能回答。退役同时回收了 `configs/sbi_0p1c_training_smoke.json` 里那份已被消费、却仍写着 `training_allowed: true` 的授权令牌。

`results/` 被 Git 忽略，两个产物目录**不可从版本控制恢复**，故逐文件 SHA-256 与逐轮日志保全如下（冒烟配置与 37748 发布的 `training_config.json` 逐字节相同，SHA-256 `78c70343398433c14f1532090602a99bc6ff3070c74e29ad7fa3237357686d0c`）。

`smoke/`（37748）：

    75b9005639df7cfab5dafc1769f7b54153a33330b42a23fee554405d7a1b84ec  training/estimator.pt
    be9d17a337ecd46fb7ad8c70f42bd79d798be7f62cc07d6b58a27a55b612289b  training/base_config.json
    cc0adaa35d7775d9e4d9f8fc1cb9344a0fd71b02f387d2dd3ab28c395d945870  training/estimator_spec.json
    d1a92650e1d9a9cc6ad585ca14b859502fdff3ef1673bca2e731f31bb7706b9d  training/manifest.json
    bc3caf87feb9763466dfc43813375bdbddee5d3d973ca5c31ff080134510c34b  training/training_report.json
    78c70343398433c14f1532090602a99bc6ff3070c74e29ad7fa3237357686d0c  training/training_config.json
    5cf1e9b8b76c3fbcc2ea0c288d30475131a0152b5f657d4f318591cc266394b6  training.progress/epochs.jsonl
    f62397f6f525c109732f2710dddeef2abb2c2ea8ba6987ddabcffc2b5b03cd4a  training.progress/checkpoint.pt

`smoke.attempt1/`（37747）：`estimator.pt`、`base_config.json`、`estimator_spec.json`、`training_config.json` 四个文件与上一组逐字节相同，其余五个如下。

    7b49f28e466d8abc20c44b23b20f1c970679e817be7518cabda43a6a6ad527eb  training/manifest.json
    21491034dcc93e5004eacac42e11b1c940fa38e357da06b1fc3c01bc9d8ae92c  training/training_report.json
    1fac5b673c21ac6f71c9753c080c851e4236a6b4ab35cb59e6ddab4db85e9ed4  training.progress/checkpoint.pt
    13516100c1c9d0177e327bb18c150821eab336d1b8524c107ebe9090fa5bff8f  training.progress/epochs.jsonl
    1165dabb07138ec616389072673a51f6adc1e4adee375efdedfaea49dae971c0  moved_into_place.json

逐轮日志原文（`epochs.jsonl`，两目录各两行）：

    # smoke/ (37748)
    {"epoch": 1, "of": 2, "loss": 6.517032754832301, "elapsed_s": 8.36929988861084, "median_elapsed_s": 8.36929988861084, "optimizer_steps": 174}
    {"epoch": 2, "of": 2, "loss": 4.6880222339739746, "elapsed_s": 7.788573265075684, "median_elapsed_s": 8.078936576843262, "optimizer_steps": 348}
    # smoke.attempt1/ (37747)
    {"epoch": 1, "of": 2, "loss": 6.517032754832301, "elapsed_s": 10.288880109786987, "median_elapsed_s": 10.288880109786987, "optimizer_steps": 174}
    {"epoch": 2, "of": 2, "loss": 4.6880222339739746, "elapsed_s": 7.740312814712524, "median_elapsed_s": 9.014596462249756, "optimizer_steps": 348}

退役带走的四条混淆（签署清单 §8.2 第 8/9/10/11 条）是**靠删除产物**而不是靠新增护栏解决的：`estimator.pt` 不再存在，`approved: true` 的复制件不再存在，过期内嵌路径不再存在。这四条的剩余风险只在于"未来某次冒烟又会留下一份同样够格的 `training/`"，因此重跑冒烟时仍应遵守 §9 的退役约定。

- 登记配方 200 epoch 训练由用户在 2026-10-13 签署批准并以**作业 38056** 执行，全量 posterior 评估（4,975 点）以**作业 38073** 完成，均见上文"登记配方训练与全量 posterior 评估"。

## 2026-10-14 calibration 流程模块合并与结果路径规范化

### 权威模块

- `sbi_0p1c_observation.py` 集中来源登记、Q–V 编码和观测报告。
- `sbi_0p1c_prior.py` 集中物理 prior、参数坐标解码、初始状态映射与静态检查。
- `sbi_0p1c_simulation.py` 集中 DFN/pilot、Q–V 正向诊断、固定候选模拟、分片和数据集发布。
- `sbi_0p1c_training.py` 集中冻结数据集校验/加载与 SNPE/NSF 训练。
- posterior/evaluator、real identification、closed loop、split 与 region exploration 保持独立职责。旧 `intake`、`preparation`、`initial_state`、`dfn_pilot`、`diagnostics`、`dataset` 文件仅作兼容导出。

### 语义稳定的结果目录

| 阶段 | 当前路径 | 文件数 | 逻辑字节 |
| --- | --- | ---: | ---: |
| 实测附近诊断 | `diagnostics/measured_region/` | 12 | 2,445,687 |
| Q–V 联合正向审计 | `joint_audit/qv_forward_consistency/` | 15 | 783,206 |
| 作者盒 prior 静态基线 | `physical_prior/author_box_baseline/` | 6 | 62,250 |
| 参数骨架区域探索 | `region_exploration/parameter_backbones/` | 15 | 3,000,704 |
| 登记配方模拟与冻结数据集 | `simulations/registered_recipe/simulation/` | 149,860 | 10,400,110,191 |
| RPT 准备语义审计 | `source_semantics/rpt_preparation/` | 7 | 126,572 |
| 真实电芯切分 | `splits/real_cell_split/real_split/` | 5 | 144,375 |
| 传输参数端点响应 | `transport_bounds/endpoint_response/` | 10 | 58,710 |

目录在同一文件系统内改名，未复制或重写输出文件；两个相关 scratch 归档目录也已去除日期式路径名。当前 `results/11D/` 与 `scratch/SBI_0.1C/` 下的文件名和目录名不含日期/时间戳运行 ID。执行时间保留在历史 manifest/report 元数据中。

`configs/sbi_0p1c_posterior.json` 的 `dataset_root` 现在指向 `results/11D/simulations/registered_recipe/simulation/dataset`。数据集 manifest SHA-256 仍为 `f313488c…43b03c`，4 个数据文件哈希均与配置/manifest 相符；`estimator.pt` 与发布 manifest 的哈希相符，没有改写权重。历史 training config 与当前配置仅 `dataset_root` 字符串不同；posterior verifier 现在只在其余字段完全相同、且新路径重新通过冻结 manifest/文件哈希核验时接受此路径迁移。

流程合并改变了旧 training manifest 记录的 `src/calibration/sbi_0p1c_training.py`、`sbi_0p1c_dataset.py`、`sbi_0p1c_prior.py`、`sbi_0p1c_observation.py` 与 `scripts/run_sbi_0p1c_training.py` 源码哈希。该 manifest 对 `sbi_0p1c_posterior.py` 也已有源码漂移，但本次未修改该文件。使用旧 38056 estimator 时，源码漂移门仍要求调用者对发生变化的文件逐项提供 `--accept-source-drift NAME=RATIONALE`；没有自动放行或重训。已完成模拟预算不重跑；它的原始 source/config 哈希保留在历史 manifest，当前代码不会假装为旧源码版本。

本次仅做静态源码/配置/路径核对；未运行 pytest、训练、DFN、posterior 或 Slurm 作业。日期式目录名仍存在于独立的 `results/11D/legacy_sbi_lg_mj1/` 等历史 legacy 树中，它们不属于当前 `src/calibration` 的 SBI_0.1C 结果流，未在本次迁移范围内改动。
