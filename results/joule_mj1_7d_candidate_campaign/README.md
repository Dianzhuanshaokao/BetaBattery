# Joule MJ1 7D 候选前向批次索引（40519 / 40542 / 40543）

**状态：已登记、预算已关闭、未重跑；`experimental`，不是 7D 训练、posterior 或科学验收。** 本目录保存 cell 1 在 Li2025 7D 先验下按固定工况（DMMMM + RPT100/200/300/400/500）执行的前向候选轨迹。每个候选都从独立的 7D prior 抽样点开始，沿名义协议推进到 500 圈；完成只表示求解到达命名事件，不表示物理有效、模型适用或参数可辨识。

## 1. 合同与授权

| 项 | 值 | 位置 |
| --- | --- | --- |
| 批次合同 | `purpose=joule_mj1_7d_candidate_campaign`，`execution_approved=false`，`authorization=null` | [configs/joule_mj1_7d_candidate_campaign.json](../../configs/joule_mj1_7d_candidate_campaign.json) |
| 抽样 | `campaign_seed=1104`，`SeedSequence([1104, candidate_id])`，`generator_fingerprint=cell1_rpt100_draw942_fresh_phi_no_native_continuation` | 同上 |
| 候选范围 | id 8–47（40 个），`closed_candidate_ids=[0..7]`，`closed_jobs=[40196,40305,40318,40341,40511]`，`attempt_policy=one_attempt_no_refill` | 同上 |
| 仿真合同 | `configs/joule_mj1_7d_simulation.json`（IDAKLUSolver，rtol=1e-7，atol=1e-12，默认 36 项 options 记录于每份 `summary.json` 的 `solver_provenance`） | [configs/joule_mj1_7d_simulation.json](../../configs/joule_mj1_7d_simulation.json) |
| 执行入口 | `scripts/joule_mj1_7d_campaign.py --execute`，Slurm `slurm/joule_mj1_7d_campaign_{pilot,formal}.sbatch` | [scripts/joule_mj1_7d_campaign.py](../../scripts/joule_mj1_7d_campaign.py) |
| 运行授权 | 仓库合同保持 `false`；获批副本在本机 `/home/zxsun/betabattery_run_configs/joule_mj1_7d_candidate_campaign.{pilot8_authorized,formal8_47_authorized}.json`，通过 `CAMPAIGN_CONFIG` 传入 | 仓库外，**不入 Git** |

授权文本（formal）：

> aoer_li chat approval 2026-11-04 14:42: formal array candidates 8-47 only (slurm/joule_mj1_7d_campaign_formal.sbatch); pilot 40542 completed; protocol verified PR #23

**注意：** 本批没有落盘 `submission.json` 或逐运行源码 SHA 清单（此前 7D 作业的惯例）。可核实的代码基线只能由时间推断：40519 提交于 2026-11-04 14:37:42（+0800），早于 `b1185d8`（RPT 完成回调修复，2026-11-04 20:20:04 合入 `5a7d6a4`）；40542 与 40543 提交于该修复之后，40543 另在 PR #23 (`23970ce`) 之后。

## 2. 作业

| 作业 | 名称 | 范围 | 提交 | 开始–结束 | 耗时 | 节点 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40519 | `mj1_7d_camp_pilot` | pilot，candidate 8 | 2026-11-04 14:37:42 | 17:33:32–17:34:39 | 1:07 | c10 | **FAILED**（回调合同错误，见 §3） |
| 40542 | `mj1_7d_camp_pilot` | pilot，candidate 8 | 2026-11-05 02:12:03 | 02:12:03–02:45:34 | 33:31 | c11 | **COMPLETED**，candidate 8 走完 500 圈 |
| 40543 | `mj1_7d_camp_formal` | 正式阵列 `--array=8-47`（40 任务） | 2026-11-05 03:32:26 | 03:32–06:08 | 单任务 4–54 分 | c6 / c8 | **28 COMPLETED / 12 FAILED** |

candidate 8 在 40542（pilot）与 40543（正式）各执行一次，输出分别落在独立目录，未覆盖。

## 3. 40519 pilot 失败（已修复的合同缺陷）

40519 在 RPT100 全部 20 批接受后、发布 `rpt_complete` 事件时抛出：

```
scripts.joule_mj1_7d_simulate.ContractError: unsupported accepted-step callback kind: 'rpt_complete'
```

根因是持久化回调未登记 `rpt_complete` 事件；`b1185d8`（PR #22）补齐回调并对正式测试补了 361 行。40519 原失败记录、179 MiB 产物和日志保留，不改写、不重跑；后续 pilot 40542 是修复后的独立运行。

## 4. 正式阵列 40543 结果

### 4.1 完成（28 个）

`8 9 10 11 12 13 15 16 18 20 22 24 25 26 28 31 32 33 34 35 36 37 38 39 41 42 45 46`

每个目录含 M101–M500 与 RPT100–500，`terminal.json` 记 `status=completed`、`full_cell_1_trajectory_complete=true`。

### 4.2 失败（12 个）

失败点取自各 `.out` 的 `pybamm_experiment_solver_error` 事件；已接受进度取自目录内实际存在的轨迹文件。

| candidate | task job | 失败事件圈 | 已接受进度 | 失败阶段 | 求解器消息 |
| ---: | ---: | ---: | --- | --- | --- |
| 14 | 40550 | M128 | M101–127，RPT100 | `CC2` | `IDA_ERR_FAIL` |
| 17 | 40553 | RPT200 | M101–200，RPT100 | `rpt200_0p1c_soc_10_rest2` | `IDASolve at t0: IDA_ERR_FAIL (flag: -3)` |
| 19 | 40555 | M216 | M101–215，RPT100/200 | `CC2` | `IDA_ERR_FAIL` |
| 21 | 40557 | RPT200 | M101–200，RPT100 | `rpt200_0p1c_soc_12_charge_to_reference_voltage` | `IDA_CONV_FAIL` |
| 23 | 40559 | M342 | M101–341，RPT100–300 | `CC2` | `IDA_CONV_FAIL` |
| 27 | 40563 | M329 | M101–328，RPT100–300 | `CC2` | `IDA_ERR_FAIL` |
| 29 | 40565 | M225 | M101–224，RPT100/200 | `CC2` | `IDA_CONV_FAIL` |
| 30 | 40566 | RPT200 | M101–200，RPT100 | `rpt200_0p1c_full_discharge_cc_00` | `IDA_CONV_FAIL` |
| 40 | 40576 | RPT400 | M101–400，RPT100–300 | `rpt400_0p5c_soc_11_rest1` | `IDA_ERR_FAIL` |
| 43 | 40579 | M239 | M101–238，RPT100/200 | `CC2` | `IDA_ERR_FAIL` |
| 44 | 40580 | M409 | M101–408，RPT100–400 | `CC2` | `IDA_ERR_FAIL` |
| 47 | 40543 | M374 | M101–373，RPT100–300 | `CC2` | `IDA_ERR_FAIL` |

- 8 个失败发生在日常 M 循环的 `CC2`（0.5C → 4.2 V）步；4 个发生在 RPT 准备阶段的 REST/CC 步。
- `IDA_ERR_FAIL` = 误差检验反复失败或达到最小步长；`IDA_CONV_FAIL` = 收敛检验反复失败。SUNDIALS 原始 stderr 另含 `Newton/Linesearch algorithm failed to converge`。
- 两类消息与此前 7D 单批作业（39065/39146/39147/39149/39150）的收敛失败同族，但**本批未做根因诊断**，不能把某一条消息当作机理结论。
- 失败即停、不补抽、不回填轨迹；`terminal.json` 记 `status=stopped_at_m_cycle_failure` 或 `stopped_at_rpt_failure`，`parameter_truth_available=false`、`verdict_emitted=false`。

## 5. 解读边界

- 28 个完成轨迹是**固定先验抽样下的前向实现**，没有 11D/7D 参数真值；曲线覆盖度不能被当作参数正确、模型适用或可辨识性证据。
- `summary.json` 全部记录 `source_matched=false`、`likelihood_defined=false`、`scientific_acceptance=false`、`dataset_identity=joule_adapted`；本批不定义似然，不进入 7D posterior，也不放行训练。
- `full_cell_1_trajectory_complete=true` 仅表示 500 圈与 5 次 RPT 都到达命名事件并通过接受门，不等于物理有效或与实测一致。
- 12 个失败是真实终态；按 `one_attempt_no_refill` 不得自动补抽或重跑，新的诊断或重试需要独立的科学确认与预算。

## 6. 产物与检查入口

每个候选目录（例如 `40543/candidate_45/`）：

| 文件 | 内容 |
| --- | --- |
| `summary.json` | 候选 7D `log10` 向量、状态、`solver_provenance`、预测/比较字段 |
| `terminal.json` | 终态记录（completed / stopped_at_*） |
| `m_cycle_<n>.json/.pkl/.npz` | 第 n 圈事件记录、原生状态、轨迹数组 |
| `rpt<n>_batch_<b>.json/.pkl/.npz` | RPT 第 b 批记录、状态、轨迹 |

Slurm 日志为 `slurm_logs/mj1_7d_camp_formal-<task_job_id>.out/.err`，task job id 为 40543–40582；**文件名不是 candidate id**，映射如下（由各日志内 `candidate_id` 字段核出）：

```
40543:47 40544:8  40545:9  40546:10 40547:11 40548:12 40549:13 40550:14
40551:15 40552:16 40553:17 40554:18 40555:19 40556:20 40557:21 40558:22
40559:23 40560:24 40561:25 40562:26 40563:27 40564:28 40565:29 40566:30
40567:31 40568:32 40569:33 40570:34 40571:35 40572:36 40573:37 40574:38
40575:39 40576:40 40577:41 40578:42 40579:43 40580:44 40581:45 40582:46
```

常用只读检查（项目根）：

```bash
# 终态一览
for d in results/joule_mj1_7d_candidate_campaign/40543/candidate_*; do
  printf '%s ' "$(basename "$d")"; python3 -c "import json;print(json.load(open('$d/terminal.json'))['status'])"; done
# 某个失败的结束位置
tail -c 2000 slurm_logs/mj1_7d_camp_formal-40550.out
```

## 7. 保留与清理

- 40519 179 MiB、40542 5.2 GiB、40543 185 GiB；全部轨迹、原生检查点与日志**本机保留**，不入 Git（results 默认忽略）。
- 本 README 作为小型索引显式纳入 Git；提交需显式 `git add -f`，不得整目录 force-add。
- 未做任何清理或重跑；原失败终态、预算关闭状态与本机授权副本均不改动。
