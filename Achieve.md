# 成果与验证

## 可用基线

**基础MSCC引擎V1已完成开发，可用于既定输入条件下的仿真实验。** 已包含真实11D+7D P2D、准备/SOC计量、四段CC/CV与返回放电、原生续接/分叉、最小Gymnasium及轨迹/失败记录。47012/47013分别完成100/1000圈，证据限于指定输入和单一动作，不扩展为任意场景稳定、EOL或热安全。

终点校准、跨cell泛化及后续学习控制独立推进。研究指标不作为基础引擎门槛；运行保留必要求解/物理/协议及原逐圈锂账检查，单批锂账幅度和累计漂移只记录。稳定要求见[AGENTS](AGENTS.md)，当前待办见[Workthrough](Workthrough.md)。

## 交付入口

| 交付物 | 入口 | 验证范围/限制 |
| --- | --- | --- |
| MSCC引擎、最小环境与CLI | [引擎](src/degradation/joule_mj1_mscc.py)、[环境](src/rl/joule_mj1_mscc_env.py)、[CLI](scripts/joule_mj1_mscc.py) | 五维有单位观测；25°C等温，reward=0禁用；支持任意 `cell_id`、`from_rpt_endpoint` 原生环境接入、`CC+CV` 成对锂账合并及 `0.1C` 终点诊断 |
| 任意相邻RPT热加载MSCC | [模块](src/degradation/joule_mj1_adjacent_rpt_mscc.py)、[CLI](scripts/joule_mj1_adjacent_rpt_mscc.py)、[sbatch](slurm/joule_mj1_adjacent_rpt_mscc.sbatch)、[47423](results/MSCC/47423/continuation_summary.json) | 任意 `(cell_id, start_rpt, end_rpt)`（200→300/300→400/400→500）+ 动作表；cell8 200→300 实算100/100圈及终点 `0.1C` 完成（`soh_vs_anchor=0.9914`，`source_matched=false`） |
| 长跑与锂账 | [47012](results/MSCC/47012/summary.json)、[47013](results/MSCC/47013/README.md)、[MSCC索引](results/MSCC/README.md) | 100/1000圈完成；100圈全池累计残差−1.478e-9 mol，单批超差可发生，逐圈规则保留 |
| 11D与7D基础 | [11D](results/11D/README.md)、[7D](results/7D/interval_posterior/formal_seed7_corrected/README.md)、[模型](model/README.md) | 401条11D描述性闭环；7D corrected 2540行/best epoch8，无参数真值或全范围通过结论 |
| 原生端点映射 | [初始化](src/degradation/joule_mj1_endpoint_initial_state.py)、[runner](src/calibration/joule_mj1_endpoint_sbi_runner.py) | accepted H→eps/theta投影→一次DAE；target identity防重复转移，保留源状态与分账 |
| 完整条件与数据记录 | [condition](src/calibration/joule_mj1_endpoint_sbi_condition.py)、[dataset](src/calibration/joule_mj1_endpoint_sbi_dataset.py)、[sbatch](slurm/joule_mj1_endpoint_sbi_shared_dataset.sbatch) | 188D物理条件；仅训练cell缩放；逐候选持久化、失败保留原trace/t0/结构化诊断，支持 `--recover-crashed-progress`；空间积修复 `12×1000` 池 [11,630/12,000](results/MSCC/endpoint_shared_prior_1000_spatial_product/README.md) |
| 共享跨cell终点模型 | [配置](configs/joule_mj1_endpoint_sbi_shared.json)、[模块](src/calibration/joule_mj1_endpoint_sbi_shared.py)、[CLI](scripts/joule_mj1_endpoint_sbi_shared.py)、[模型](model/11D/endpoint_sbi_shared_cross_cell_12cell/estimator.pt)、[评价](results/MSCC/endpoint_sbi_shared_cross_cell_12cell/evaluation_report.json) | 整cell分组、388D输入、2000 updates（`47593`）：`train` `1.4944`、`validation` `66.8873`、`test` `49.7800`（`prior_only 6.0572`）；`verdict_emitted: false` |
| 固定模型评价 | [评价](scripts/joule_mj1_endpoint_sbi_evaluate.py)、[泛化CLI](scripts/joule_mj1_endpoint_sbi_generalization.py) | 实际forward语义不匹配则不评分；两侧legacy均缺记录时仅作明确标注的历史描述 |

## 端点校准的证据边界

- [12个source](results/MSCC/endpoint_shared_native/native_checkpoint_index.json)各自100 M及完整RPT200完成；checkpoint单批状态不等于整场完成，源资格/参数真值标志不升级。188D提取、训练cell缩放与heldout变换已核验。
- 原共享4池（pre-fix）仅诊断不训练，记录见[原批次索引](results/MSCC/endpoint_shared_prior_1000/README.md)。[47180诊断](results/MSCC/endpoint_handoff_diagnostic/README.md)与结构化复跑[47442](results/MSCC/endpoint_handoff_diagnostic_structured/README.md)定位的 `13/24` boundary 拒绝根因（PyBaMM固相锂变量按 $\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle$ 漏计 $\varepsilon_{s,n}(x)$ 空间协方差）已由 [干涸/空间平均模块](src/degradation/joule_mj1_dryout_observables.py) 等提交修复并落地 `effective_wetted_fraction == 1.0`。
- 空间积修复后已完成全部 `12×1000` 固定尝试（`47541` 及 3 例 SIGSEGV `--recover-crashed-progress` 恢复 `47565_9`/`47566_6`/`47570_1`，见[新池索引](results/MSCC/endpoint_shared_prior_1000_spatial_product/README.md)）：`11,630/12,000` 完成（`train 5,823/6,000`、`val 2,892/3,000`、`test 2,915/3,000`），`370` `forward_failed`，`0` `state_mapping_failed`/`configuration_error`。据此完成 `47593` 共享 388D→11D 训练与评价（[训练报告](results/MSCC/endpoint_sbi_shared_cross_cell_12cell/training_report.json)、[评价报告](results/MSCC/endpoint_sbi_shared_cross_cell_12cell/evaluation_report.json)、[模型说明](model/README.md)）：训练 loss 从 `8.6535` 降至 `1.5413`，`train` pairwise NLL `1.4944`，但 held-out（`validation 66.8873`、`test 49.7800`）仍大幅高于训练均值与先验基线（`6.0572`，`154/1000` 联合有效），尚未实现跨电芯泛化；`parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`。
- t0的3.5A与RPT首步0.35A条件差异已由代码核实，尚非失败根因。旧cell1 endpoint路径也受pre-fix问题影响；47030/31接续及47042/45模型、47077独立test均只描述旧forward。旧54条validation已参与选模，47033又是47040精确前缀，均不能充当新独立test。历史指标/曲线与局限统一见[MSCC索引](results/MSCC/README.md)。

## 验证与维护

最新 `CPUcompute` 定向验证：`tests/test_documentation_layout.py`、`tests/test_joule_mj1_dryout_observables.py`、`tests/test_joule_mj1_endpoint_sbi_dataset.py` 与 `tests/test_joule_mj1_endpoint_sbi_shared.py` 共 `47 passed`（含真实 `NPE_C` + evaluator 实跑及 `12` 池严格 JSON 序列化闭环）；本批改动前 `ef8e7c4` 基线在 `CPUcompute` 运行 `tests/test_documentation_layout.py`、`tests/test_joule_mj1_*.py` 与 `tests/test_li2025_7d_parameters.py` 为 `1004 passed, 1 skipped`（跳过 `test_real_coarse_model_corrected_state_is_consistent`），且全仓同时存在 `tests/test_sbi_0p1c_closed_loop.py`（22）与 `tests/test_sbi_0p1c_real_identification.py`（18）共40项未改动基线的历史既有失败。组件测试与单次训练均不替代跨cell泛化达标或真值辨识；[47423](results/MSCC/47423/continuation_summary.json) 已提供 cell8 RPT200→300 + 100圈 `[1.5,1.0,0.75,0.5]` + 终点 `0.1C` 实算执行证据（`COMPLETED/0:0`, `22:33`），但不代表真实 M 协议验证、EOL 或参数真值。

早期探索产物已按依赖清理51文件/13,067,665 B，清单及恢复边界见[清理索引](results/MSCC/README.md#本轮探索产物清理)。正式测试、源checkpoint、pre-fix诊断池、新空间积先验池、`47593` 模型及评价与必要日志保留；不重复列体量快照或逐轮过程。

## 尚未交付

跨电芯终点 SBI 泛化改善与实测 endpoint 验证；MSCC 区间 7D 实作（仅草案）；belief、代理、SafetyShield、SAC、RUL/EOL 与六策略比较。完整原生条件不是由实测 QV 恢复的真值。
