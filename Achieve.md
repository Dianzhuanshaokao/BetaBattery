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
| 完整条件与数据记录 | [condition](src/calibration/joule_mj1_endpoint_sbi_condition.py)、[dataset](src/calibration/joule_mj1_endpoint_sbi_dataset.py) | 188D物理条件；仅训练cell缩放；逐候选持久化，失败保留原trace/t0/结构化诊断 |
| 共享模型接口 | [配置](configs/joule_mj1_endpoint_sbi_shared.json)、[模块](src/calibration/joule_mj1_endpoint_sbi_shared.py)、[CLI](scripts/joule_mj1_endpoint_sbi_shared.py) | 整cell分组、388D输入、原NSF/loss、精确2000 optimizer updates；未执行共享训练 |
| 固定模型评价 | [评价](scripts/joule_mj1_endpoint_sbi_evaluate.py)、[泛化CLI](scripts/joule_mj1_endpoint_sbi_generalization.py) | 实际forward语义不匹配则不评分；两侧legacy均缺记录时仅作明确标注的历史描述 |

## 端点校准的证据边界

- [12个source](results/MSCC/endpoint_shared_native/native_checkpoint_index.json)各自100 M及完整RPT200完成；checkpoint单批状态不等于整场完成，源资格/参数真值标志不升级。188D提取、训练cell缩放与heldout变换已核验。
- 原共享批次4池共4000完整尝试、3840成功/160失败，其余实际总数未知。共同初始化顺序缺陷已修复，旧4池仅诊断，不进入新训练；失败/取消/重复任务及原因见[原批次索引](results/MSCC/endpoint_shared_prior_1000/README.md)。
- [47180诊断](results/MSCC/endpoint_handoff_diagnostic/README.md)与结构化复跑[47442](results/MSCC/endpoint_handoff_diagnostic_structured/README.md)保留同一 12×2 诊断终态：10接受、13两事件完成后boundary rejected、1 CC一致态失败；接受点全池锂残差最大绝对值6.958e-11 mol。47442 结构化账本与 `cell 77 cand 0` 核验确认全部13个boundary拒绝均为`reaction_lithium_amount_balance_failed`（`1.471e-08`–`1.177e-07 mol` > `2e-09 mol`），系PyBaMM固相锂变量用$\langle\varepsilon_{s,n}\rangle\langle c_{s,n}\rangle$漏记$\varepsilon_{s,n}(x)$空间非均匀导致的协方差漂移所致（扣减后余量 `-1.479e-16 mol`）；`cell 60 cand 0`为极端先验样本`cc_00`一致态失败（`0.0668939 > 1e-06`）。
- t0的3.5A与RPT首步0.35A条件差异已由代码核实，尚非失败根因。旧cell1 endpoint路径也受pre-fix问题影响；47030/31接续及47042/45模型、47077独立test均只描述旧forward。旧54条validation已参与选模，47033又是47040精确前缀，均不能充当新独立test。历史指标/曲线与局限统一见[MSCC索引](results/MSCC/README.md)。

## 验证与维护

历史工程验证：mapping/runner 29通过、1默认skip；独立coarse非identity H的t0一致化1通过（未积分）；dataset journal27项及失败payload定向回归1项通过；condition/shared/builder组合15项、报告语义5项通过。最新forward语义回归[47395](slurm_logs/endpoint_forward_semantics_tests_47395.out)为9通过，含真实producer结构与旧数据不兼容、不评分路径。按`CPUcompute`最新执行结果：`tests/test_documentation_layout.py`、`tests/test_joule_mj1_*.py`与`tests/test_li2025_7d_parameters.py`合计 `1004 passed, 1 skipped`（跳过 `test_real_coarse_model_corrected_state_is_consistent`，未设置 `BETABATTERY_REAL_MODEL_TESTS`）；全仓同时存在 `tests/test_sbi_0p1c_closed_loop.py`（22）与 `tests/test_sbi_0p1c_real_identification.py`（18）共40项未改动基线的历史既有失败。这些组件证据不替代P2D积分或跨cell统计校准；[47423](results/MSCC/47423/continuation_summary.json) 已提供 cell8 RPT200→300 + 100圈 `[1.5,1.0,0.75,0.5]` + 终点 `0.1C` 实算执行证据（`COMPLETED/0:0`, `22:33`），但不代表真实 M 协议验证、EOL 或参数真值。

早期探索产物已按依赖清理51文件/13,067,665 B，清单及恢复边界见[清理索引](results/MSCC/README.md#本轮探索产物清理)。正式测试、源checkpoint、pre-fix诊断池、失败journal及必要轨迹/日志保留，无新增共享权重；不重复列体量快照或逐轮过程。

## 尚未交付

修复后的共享训练及跨cell泛化；belief、代理、SafetyShield、SAC、RUL/EOL与六策略比较。完整原生条件不是由实测QV恢复的真值。
