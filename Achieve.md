# 成果与验证

## Issue #32 整改状态

- 已确认 `origin/codex/mscc-engine` 最新仍为 `c7ace8d`，并从该提交建立本地 `feat/cccv-engine`。本次转换为项目主检出分支；原 MSCC 检出的预存修改保存在命名 stash 中，结果与模型未迁移。CCCV 工程改动已提交到本地分支，未推送。
- 分支转换收口：本地提交 `cd2896b` 已成为主检出 `feat/cccv-engine` 的 HEAD，已解除对 `origin/codex/mscc-engine` 的跟踪，未推送。原 `codex/mscc-engine` 的 36 项修改保存在 `stash@{0}`，对象 `41ab60afae474519ba443597d9193b4892ba5c2b`，可用 `git stash apply stash@{0}` 恢复。
- CCCV 专用 7D 尚未训练；既有 P1 六芯开发证据为 M1 `6/6`、M2 `6/6`、M3 严格 `<5 mAh` `4/6`、MAE `2.985 mAh`。独立 test `[22,43,66]` 保持封存，`release_ready=false`。[Issue #31 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31#issuecomment-7316106846)
- 现有未提交 MSCC 文件清理与证据索引保留于原工作区；本分支只纳入 CCCV 所需规则、模型归属和入口文档，不覆盖原有工作。
- Codex CLI `0.174.0`、T3 CLI `v0.1.13`；T3 Goal 已完成，执行期间线程保持运行且无挂起请求/后台任务。Codex CLI 帮助中无独立 `/goal` 命令；本次以 T3 Goal 完成了无 HPC 多步推进和一轮 Worker 回传，未等待人工 continue。
- P0 Team 审查：首轮只读 Worker 指出“人工 continue”和 Lead 席位接替文字残留，主控已按最小范围修复；一次复核未发现剩余停顿冲突。项目及用户全局 Team 规则已统一 Active Leader、自动衔接、默认一轮/必要时一次复核及局部隔离。相关 Codex、Gemini、Claude 提示规则已删除额外审批、强制 TDD/全套测试与三轮互审要求；Gemini TDD/Code Review 与 Superpowers TDD/writing-plans 技能改为按明确需求启用。保留只限制对应操作的 `/fork` 授权门槛。
- Issue #5 总路线图、#30 MSCC 工程/4D/同协议评价、#31 Stage A CCCV 实芯数字孪生正文已更新；三者仍开放，原评论条数未变，#15 未改动并保持关闭。未推送未发布的分支不提供虚假 GitHub 文件链接。
- 项目指令累计 `56,663` 字节，超过默认 `32 KiB`；保留 `.codex/config.toml` 的 `131072` 字节上限，未缩减。
- 2026-12-04 工作树清理：14 个注册工作树中移除 606 个 `.pytest_cache` / `__pycache__` 目录，共 153,795,313 字节；`git worktree prune` 未发现陈旧登记。由于其余工作树均含独有提交、未提交修改或模型/科学证据，本次未删除整棵工作树，也未动其数据与模型。

Issue #32 的 P0/P1/P2 工程验收已完成并关闭；本节只记有证据的交付与范围。

### P1：CCCV/MSCC 入口解耦

- `scripts/joule_mj1_cccv_interval.py` 与 CCCV screen/scan 不再导入 MSCC arbitrary-RPT runner 或其 MSCC 专用检查点搜索；默认起点路径固定为 `results/CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/endpoint_checkpoint.json`，历史归档必须通过 `--checkpoint-path` 显式传入。
- CCCV 使用共享 `load_p2d_runtime_config`、协议无关的 11D/RPT/端点组装模块；旧 `load_mscc_runtime_config` 作为 MSCC 调用入口保留。`mscc_simulation.__init__` 惰性导出，`endpoint_initial_state.py` 不再引用 `JouleMj1MSCCEngine`；MSCC 专用引擎组装移至 `mscc_endpoint_runtime.py`，所有当前调用点已迁移。
- 在主检出共享只读数据、由本分支源码运行：文档布局、CCCV/端点续接/MSCC 核心回归和相邻 RPT/容量验收入口共 **`291 passed, 1 skipped`**（21 条 PyBaMM 参数重命名弃用警告）。未提交 HPC 作业或数值科学运行。
- 新增两项现有测试文件内的行为检查：CCCV import 不加载 MSCC runner/engine；缺少 CCCV checkpoint 时不会从 `MSCC/` 自动取值，但仍可显式传入历史路径。

### P2：下一项 Stage A 开发任务方案

- `results/CCCV/README.md` 已给出 7D 后验模型输入/输出、同区间拟合与下一 RPT 前向预测隔离、注册 prior 仿真数据生成、完整原生状态输入、57/12/12 整芯 split、405/324 固定分母和 `<5 mAh`/M2 指标。
- 明确模型不读取被预测区间的终点观测；验证用固定 draw0，独立 test 及现有 `[22,43,66]` 保持封存。`parameter_truth_available=false, verdict_emitted=false`。
- 没有启动 CCCV 7D 训练、P2D 科学运行、Slurm 作业或独立 test 前向。唯一后续工作是获得固定尝试量、资源上限/时长和合格 CCCV 原生起点清单的单独授权。

## 可用基线

**基础MSCC引擎V1已完成开发，可用于既定输入条件下的仿真实验。** 已包含真实11D+7D P2D、准备/SOC计量、四段CC/CV与返回放电、原生续接/分叉、最小Gymnasium及轨迹/失败记录。47012/47013分别完成100/1000圈，证据限于指定输入和单一动作，不扩展为任意场景稳定、EOL或热安全。

**Stage A 两段 CCCV DFN 已具备开发级前向与原生 RPT 热加载能力。** 可用同芯有效 11D 初态与显式 7D 参数执行名义 M/D/H 老化。P1 六芯证据见下表，首版电芯孪生待接入 CCCV 专用 7D 辨识并完成整链回放。

端点校准、跨cell泛化及后续学习控制独立推进。研究指标不作为基础引擎门槛；运行保留必要求解/物理/协议及原逐圈锂账检查，单批锂账幅度和累计漂移只记录。稳定要求见[AGENTS](AGENTS.md)，当前待办见[Workthrough](Workthrough.md)。

## 交付入口

| 交付物 | 入口 | 验证范围/限制 |
| --- | --- | --- |
| Stage A 两段 CCCV DFN | [引擎](src/mscc_simulation/cccv_engine.py)、[区间 CLI](scripts/joule_mj1_cccv_interval.py)、[复合力学](src/mscc_simulation/composite_anode_mechanics.py)、[筛选与扫描证据](results/MSCC/README.md#issue-31-stage-a-cccv-与-p1) | 名义 M/D/H 连续前向与原生 RPT 热续接已交付，冻结 Gr–SiOx 有效力学。主干定向回归 `308 passed, 1 skipped`，历史 48 路开发扫描 `48/48` 完成。 |
| Issue #31 P1 开发收口 | [M1 与 Stage 2 证据](results/MSCC/README.md#issue-31-stage-a-cccv-与-p1)、[Issue 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31#issuecomment-7316106846) | M1 `6/6`、M2 `6/6`、M3 `4/6`，终点 MAE `2.985 mAh`。P1 扩展保留在 `feat/mj1-p1-stage2-loo@3277b36`。 |
| MSCC引擎、最小环境与统一运行器 | [引擎](src/mscc_simulation/mscc_engine.py)、[环境](src/rl/joule_mj1_mscc_env.py)、[运行器](src/mscc_simulation/arbitrary_rpt_runner.py) | 五维有单位观测；25°C等温，reward=0禁用；支持任意 `cell_id`、`from_rpt_endpoint` 原生环境接入、`CC+CV` 成对锂账合并及 `0.1C` 终点诊断 |
| 任意 RPT 热加载/冷启动 MSCC | [模块](src/mscc_simulation/arbitrary_rpt_runner.py)、[CLI](scripts/joule_mj1_adjacent_rpt_mscc.py)、[配置](configs/mscc_simulation.json)、[sbatch](slurm/joule_mj1_adjacent_rpt_mscc.sbatch)、[47423](results/MSCC/47423/continuation_summary.json) | 支持 `start_rpt >= 0` Mode A 原生检查点热加载与 Mode B 外源 `0.1C Q-V` 冷启动，支持 `--action` 或 `--mdh-protocol M\|D\|H` 协议改写（注：`exact_waveform_match=false`），并导出终点两 mode 名义 RPT 原生检查点；实算含 `47423`（100/100 圈、`soh_vs_anchor=0.9914`）与 `47996`（5 圈 + `RPT300` 检查点、`nominal_soh=0.9658`，其临时结果目录 `adjacent_rpt_mscc_cell8_default_verify/` 已于 2026-11-18 清理） |
| 长跑与锂账 | [47012](results/MSCC/47012/summary.json)、[47013](results/MSCC/47013/README.md)、[MSCC索引](results/MSCC/README.md) | 100/1000圈完成；100圈全池累计残差−1.478e-9 mol，单批超差可发生，逐圈规则保留 |
| Issue #30 MSCC 验收与冻结模型 | [验收 CLI](scripts/joule_mj1_mscc_capacity_acceptance.py)、[结果索引](results/MSCC/README.md#issue-30-分阶段证据)、[模型分布](model/README.md)、[Issue 签认](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30#issuecomment-7316104536) | 有 405 端点 / 324 区间验收入口。B2 端点验证 `28/33`，v5 在 `n8_s44` 起点的百圈验证 `13/24`，B2 与 v5 组合待测。全量验收仍开放。 |
| Issue #30 E1–E3 与 Direction A | [诊断证据](results/MSCC/README.md#issue-30-分阶段证据) | 工程合并 `7531ac1`，回归 `260 passed`。Direction A 新跑 `33/33` 完成百圈与终点 RPT，`32/33` 有完整 101 点，`1/33` 命中双门槛。科学范围限于 MSCC 改写和单相纯石墨设置。 |
| 11D与7D基础 | [11D模块](src/identification_11d/)、[7D模块](src/identification_7d/)、[11D结果](results/11D/README.md)、[模型](model/README.md) | 统一 [sbi_0p1c.py](scripts/sbi_0p1c.py)（14 子命令）；401 条 11D 描述性闭环与 7D 协议相关基线 |
| 原生端点与冷启动初始化 | [初始化](src/mscc_simulation/endpoint_initial_state.py)、[runner](src/identification_11d/endpoint_runner.py) | accepted H→eps/theta投影→一次DAE；target identity防重复转移，保留源状态与分账；新增 `run_bol_rpt_and_prepare` Mode B 冷启动、`REGISTERED_ALGEBRAIC_ROOT_TOL=1e-10` 与两 mode 名义 RPT 导出 |
| 完整条件与数据记录 | [condition](src/identification_11d/endpoint_condition.py)、[dataset](src/identification_11d/endpoint_dataset.py)、[sbatch](slurm/joule_mj1_endpoint_sbi_shared_dataset.sbatch) | 188D物理条件；支持 `std<=1e-10` 近常量屏蔽与训练集 SVD 投影；RPT200 `12×1000` 池 [11,630/12,000](results/MSCC/endpoint_shared_prior_1000_spatial_product/README.md) 与多 RPT（`200/300/400`）`36×1000` 池 `34,793/36,000` |
| 共享跨cell终点模型与消融深化 | [配置](configs/joule_mj1_endpoint_sbi_shared.json)、[多RPT配置](configs/joule_mj1_endpoint_sbi_multi_rpt.json)、[模块](src/identification_11d/endpoint_shared.py)、[微调模块](src/identification_11d/endpoint_training.py)、[评价模块](src/identification_11d/endpoint_evaluation.py)、[回放CLI](scripts/joule_mj1_endpoint_posterior_replay.py) | 单端点 RPT200：`stage1b_svd2_w_n015_d01`（`val/test 1.4365/1.5232`，P2D `35.54 mV`）与 `emb_full N=150`（`1.3306±0.0479`，P2D `33.15 mV`）；多 RPT（`RPT200/300/400`）：[多 RPT 模型](model/README.md)（`47977`，`204D` SVD 秩-4 白化，`train/val/test 1.7192/1.8396/1.8489`，`47978..47995` 验证+盲测 `90/90` P2D 回放 `42.15–47.81 mV`）；权重置于 [model/11D/](model/README.md) |
| 固定模型评价与旧11D修复 | [评估模块](src/identification_11d/endpoint_evaluation.py)、[闭环模块](src/identification_11d/sbi_0p1c_closed_loop.py) | 实际forward语义不匹配则不评分；修复 `sbi_0p1c` 配置键漂移与CUDA查询评价张量设备对齐 |
| 在线Twin与21D强类型合同 | [Twin](src/twin/posterior.py)、[契约](src/lifecycle/contracts.py)、[转移](src/transition_model/model.py)、[集成](src/transition_model/deep_ensemble.py)、[环境](src/rl/env.py)、[RUL特征](src/rul_prediction/features.py) | 粒子似然加权、真实RPT门控、单调锚点钳位、`negative_electrode_potential_v` 与 `21D` 全链路迁移（含 `legacy_v1`/`legacy_22d_v1` 显式迁移）；`src/transition_model/` 吸收协议/审计辅助并保留独立合规回归 |
| MSCC 7D 可辨识性预检（含单核并行数组） | [模块](src/identification_7d/mscc_precheck.py)、[CLI](scripts/joule_mj1_mscc_7d_precheck.py)、[单核数组sbatch](slurm/joule_mj1_mscc_7d_precheck_array.sbatch)、[汇总sbatch](slurm/joule_mj1_mscc_7d_precheck_aggregate.sbatch)、[100c结果](results/MSCC/mscc_7d_precheck_40_100c/precheck_summary.json)、[verified结果](results/MSCC/mscc_7d_precheck_40_verified/precheck_summary.json) | 40 样本零 oracle 预检（5 圈修复前 `47606` 与 100 圈 `47609/47610` `39/40`，根容差修复后 `47859/47860` `40/40` 完成、含 `cell_33`）：证明 100 圈将 `sei_lithium_diffusivity` SNR 提升至 `1.545`，但 5 弱维仍先验主导（`parameter_truth_available=false`、`verdict_emitted=false`） |
| MSCC Track A SEI 2D 粒子滤波与实景闭环 | [Track A模块](src/identification_7d/mscc_track_a.py)、[CLI](scripts/joule_mj1_mscc_track_a.py)、[worker sbatch](slurm/joule_mj1_mscc_track_a_array.sbatch)、[汇总sbatch](slurm/joule_mj1_mscc_track_a_aggregate.sbatch)、[单测](tests/test_joule_mj1_mscc_track_a.py) | 因子化 Rao-Blackwellized 粒子滤波仅收缩 SEI 两维（有界 2D Liu-West）并冻结 5 维弱先验库；集群 `47650_[0-31] + 47651` 完成 `cell_8` RPT200→300（`47423`）32 粒子 100 圈零 oracle 同化（`32/32`, `ESS=18.464`）；仍用未标定尺度（`noise_calibrated_from_hardware=false`） |
| Issue #29 RPT 门控多区间滚动双闭环与对照可视化 | [编排模块](src/identification_7d/mscc_closed_loop.py)、[闭环CLI](scripts/joule_mj1_mscc_closed_loop.py)、[绘图CLI](scripts/plot_mscc_closed_loop_capacity.py)、[sbatch](slurm/joule_mj1_mscc_closed_loop.sbatch)、[48002摘要](results/MSCC/closed_loop_cell8_rpt200_400_pm50/closed_loop_summary.json)、[cell_20对照](results/MSCC/closed_loop_cell20_capacity_comparison/README.md) | 串联“多 RPT 11D（Mode B 冷启动 / Mode A 热加载）→ Track A 7D SEI 粒子更新 → MSCC 前向 + 名义 RPT 导出 → 门控核验 → 下一 RPT 条件 11D 重辨识”；`48002` 完成零泄漏 `p2d_anchor` `cell_8` `RPT200→300→400`；`48174–48177`（`c10`/`c11`）完成 `cell_20` 从 `RPT100/200/300/400` 四起点至 `RPT500` 的全实测 `0.1C RPT` 100 圈/段闭环滚动（`10/10` 区间及 `32/32` 粒子全部完成，MAE `0.093–0.139 Ah`，含 `M/D/H→MSCC` 协议改写 `exact_waveform_match=false` 与 `RPT500 snapshot_0p1c` 诚信回退）并产出 [容量对照图](results/MSCC/closed_loop_cell20_capacity_comparison/cell_20_rolling_capacity_comparison.png)。以逐段回放基线计，10/10 段仿真容量上升，其中六个热续接段增加 82.1–121.3 mAh。该批结果作为待校准基线，归因与矫正见 [Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) |

## 验证边界

- CCCV P1 只有开发侧证据，保持 `exact_waveform_match=false, parameter_truth_available=false, verdict_emitted=false`。 两个复放端点的容量吻合伴随 Q–V 尾部形状差异。诊断与检查点见 [Stage A 证据索引](results/MSCC/README.md#issue-31-stage-a-cccv-与-p1)。
- MSCC 起点准备、11D 投影与终点老化分账，以及拟合回放和独立验证的证据见 [Issue #30 分阶段结果](results/MSCC/README.md#issue-30-分阶段证据)。

## 验证与维护

- 工作树模型迁移与阶段归档后，文档布局、CCCV 引擎及 MSCC 相邻 RPT 定向回归 `49 passed`。P1 的 24 份资格检查点和 6 个留出续接尾态仍可定位，18 个满充检查点通过名义协议来源校验。[归档与恢复](results/README.md#issue-30-与-issue-31-阶段归档) · [模型分布](model/README.md)
- 合并后全量 `10` 套件定向回归于 `codex/mscc-engine@a2f78f4` 实跑通过 **`308 passed, 1 skipped`**（预存跳过 `tests/test_joule_mj1_endpoint_initial_state.py:991`，未设 `BETABATTERY_REAL_MODEL_TESTS=1`），覆盖文档布局、7D 先验、共享条件 11D 准备层与状态、冻结 `gr_siox_garrick2024_sturm2019` PCHIP 曲线与真实 IDAKLU DFN 迁移、应力遥测诊断、名义/反事实 6 步两段 CCCV 引擎、14/15 行筛选与 48 路 7D 扫描/LOO 套件、MSCC 引擎与 405/324 验收入口。

## 尚未交付

Stage A 全量 405 端点 / 324 区间与五类观测验证（P1 六芯开发联验已以 M1 `6/6`、M2 `6/6`、M3 `4/6` 收口且未合入主干，缺口盘点见 [Workthrough](Workthrough.md)）、独立 `test=[22,43,66]` 验收、Stage B–F 两段 CCCV 控制引擎、真实多圈 MSCC 充电遥测与观测噪声标定、MSCC 区间 7D 模型（全局 Track B 暂缓）、多 RPT 11D 适配，以及代理、安全控制、SAC、RUL 和六策略比较。

- 本次工作树整理只移除 14 个注册工作树里的 `.pytest_cache` / `__pycache__`：606 个目录，约 154 MB。`git worktree prune` 未发现陈旧登记；所有工作树各含独有提交、未提交改动或模型/科学证据，均保留。
