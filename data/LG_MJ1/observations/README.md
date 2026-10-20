# Joule LG_MJ1 已审计观测输入

本目录保存从官方 Joule 源记录确定性整理而来的观测输入快照。0.1C Q–V 编码供11D SBI使用；cell 1 的逐圈容量/RPT容量/源定义脉冲电阻快照供后续7D候选使用。数据与来源报告纳入Git，是派生观测输入，不是原始数据、参数标签或推断结果。

## 当前内容

- 405 条登记的 cell/RPT 源记录，覆盖 81 颗电芯和名义 100、200、300、400、500 圈。
- 401 个 `observation_qv.npy`，每个为有限 `(100, 2)` `float32`；共用约 0.69 MB 文件内容。
- 405 份 `report.json`、汇总 `records.csv` 和全局 `manifest.json`。
- 4 条不可编码的 100 圈曲线保留报告，不生成伪数组：`D/D_67.csv`、`D/D_74.csv`、`D/D_75.csv`、`D/D_78.csv`。报告记录其容量复位和非零起点。

每条报告包含 cell/RPT 身份、源成员路径、源 SHA-256、质量备注、编码状态和（如已编码）观测 SHA-256。manifest 记录 405/401/4 数量、100×2 shape、200D 网络展平维度，以及配置和 intake manifest 哈希。全部编码记录状态为 `encoded_not_inferred`；编码成功不表示参数已反演或模型已验证。

## cell 1 7D 候选观测

[`cell_1_ageing_observations.json`](cell_1_ageing_observations.json)由[`scripts/joule_mj1_7d_observation_manifest.py`](../../../scripts/joule_mj1_7d_observation_manifest.py)调用SHA校验的[`joule_mj1_ageing_observation.py`](../../../src/degradation/joule_mj1_ageing_observation.py)从`raw/retention`和原始relaxation/DCIR源确定性导出。它保存：

- 101–500圈400个逐圈放电容量；100、200、300、400、500圈5个RPT容量。两种容量来源与基线分开。
- RPT100–400的2种准备倍率×17个实际SOC点的源定义`(V_pre−V_pulse)/7 A`，共`4×2×17`个电阻；RPT500因缺SOC辅助表且官方抽取未覆盖而排除。
- 原始来源SHA、逐通道可用mask和取点语义。LLI/LAM_NE/LAM_PE缺测为`null`、mask为`false`，不填零；电阻所选pulse-row的实际elapsed-time未核实，不称10秒末端值。

快照不重建连续ageing电流或日历时间，不定义似然、噪声、7D posterior或参数真值；cell 1属Joule-adapted条件数据，不称外部盲验证。维护时由生产者读取已核验raw并拒绝覆盖，不能手改JSON或从历史`cleaned/traces.csv`回填缺失时间。

## 原始 Q–V 来源与本地处理边界

原始 Q–V CSV 不是由本项目代码合成的。它们来自 Joule 官方 v1.0.4 放电包，解包成员形如 `D/D_1.csv`；来源 DOI、包体校验、成员身份和验证结果见 [`../manifests/joule_discharge_source.json`](../manifests/joule_discharge_source.json) 与 [`../manifests/joule_discharge_verification.json`](../manifests/joule_discharge_verification.json)。公开的 Mendeley Data 第 1 版记录同一研究数据并标示 CC BY 4.0，引用时应保留该数据集署名与 DOI：[Mendeley Data 10.17632/p5vbbytz3x.1](https://data.mendeley.com/datasets/p5vbbytz3x/1)。放电包的归档版本为 [Zenodo 10.5281/zenodo.17844207 v1.0.4](https://zenodo.org/records/17844207)。

`data/LG_MJ1/process_lg_mj1.py` 是历史 cleaned 数据处理器，不生成本目录中的 SBI 输入；其中的规则电流、合成时钟和 throughput 估计不属于此编码流程。当前 SBI 直接消费已审计的源成员，不读取 `cleaned/traces.csv`。

## 与历史 cleaned 数据的关系

两条数据链来自同一 Joule LG_MJ1 数据集，并按相同的 cell、协议历史前缀和名义 RPT 圈数对齐；405 条 observation 记录的协议前缀均与对应 cleaned cell 目录的协议代码匹配。但它们读取不同源文件，表达不同测量：

- `observations/` 来自官方 discharge 包中的完整 0.1C 放电 Q–V CSV，经 source SHA 校验后取 100 个容量点编码。它是 SBI 的 Q–V 输入。
- `cleaned/summary.csv` 的检查点容量来自 `Retention_RPT.csv`，DCIR 来自 relaxation 记录末端的 2C 脉冲；`cycle_summary.csv` 来自 500 圈 retention 表。
- `cleaned/traces.csv` 是 17 个 SOC 点的脉冲/松弛电压序列，不含 Q 轴，不能重建为完整 0.1C 放电 Q–V。处理器把各片段时间累加为 `time_s`，按规则赋 `current_a`（静置为0、末端脉冲为−7 A），并用名义倍率估算 throughput；这些列不是实测的连续寿命时钟或放电电流。

在401条成功编码记录中，398条的 observation 末端容量与同 cell/RPT 的 cleaned summary 容量差不超过 `1e-6 Ah`。3条差异全部发生在400圈，且对应报告已有 `retention_counter_mismatch` 标记：

| Cell / 圈数 | cleaned summary (Ah) | Q–V 末端容量 (Ah) | Q–V − cleaned (mAh) |
| --- | ---: | ---: | ---: |
| 61 / 400 | 2.976824 | 2.984794 | +7.970 |
| 62 / 400 | 3.003878 | 3.001239 | −2.639 |
| 63 / 400 | 2.993114 | 2.980928 | −12.186 |

这些容量对照支持 checkpoint 身份关联，但不证明两条波形相同、逐点对应或时间同步。例：cell 1 / 500 圈的 `DMMMM/DMMMM.csv` 与 `raw/relaxation data/DMMMM/RAW CSV/DMMMM.csv` 虽有相同文件名，来源路径和 SHA-256 不同。不要将 cleaned 数据当作 observation 的上游输入，或用其推造观测缺失的时间、电流、完整放电曲线。

## 产生这些编码文件的代码与运行逻辑

入口是 [`scripts/sbi_0p1c.py`](../../../scripts/sbi_0p1c.py)：

1. `register` 调用 [`sbi_0p1c_intake.register_inputs`](../../../src/calibration/sbi_0p1c_intake.py)。它读取 LG_MJ1 来源验证清单和 discharge source audit，核对归档分卷大小/SHA、成员 CRC/SHA、cell/RPT 唯一身份和异常备注；结果 intake manifest 与 `records.csv` 写入指定 `--output-dir/inputs`，不改写源数据。
2. `prepare` 调用 [`sbi_0p1c_preparation.prepare_observations`](../../../src/calibration/sbi_0p1c_preparation.py)。它校验 intake manifest 和记录表哈希，要求显式的 `--extracted-root`，逐条确认 source member 位于解包根下且 SHA 与登记值一致，再读取 CSV 的 Q/V 两列。
3. [`sbi_0p1c_observation.encode_qv`](../../../src/calibration/sbi_0p1c_observation.py) 检查 Q/V 为有限、等长的一维数据，且 Q 从 0 开始并严格递增；随后在源容量范围内均匀取 100 个 Q 点，对 V 做线性插值，并输出两通道：`Q_Ah/3.5` 与 `(V_V-2.5)/1.7`。结果转为 `float32`，不裁剪、不加噪声、不重建时间或电流，也不借 retention 表修补曲线。
4. 有效曲线写为 `cell_<id>/rpt_<cycle>/observation_qv.npy`，每条记录都写报告；起点非零、容量复位或其它不符合完整 Q–V 合同的记录只留下拒绝原因。

本快照 manifest 中的配置 SHA 对应 [`configs/sbi_0p1c.json`](../../../configs/sbi_0p1c.json)；其 observation/protocol 字段与当前 CLI 默认的 `configs/sbi_0p1c_physical_prior.json` 相同，编码所用点数、尺度和端点定义未变。`prepare` 默认把目录发布到 `--data-root/observations`（默认为 `data/LG_MJ1/observations`）；若目标已存在，会拒绝覆盖。`split`、`explore`、真实单曲线反演和全曲线闭环默认从该目录读取，也可以用 `--observation-root` 显式覆盖。以上准备与登记不运行 DFN、不训练 estimator、不抽 posterior。

## 维护规则

- 将此目录视为只读、经审核的输入数据快照；不要手工改数组或报告。
- 若编码合同需要变化，应先更新代码/配置并单独审核科学影响，在临时数据根生成新快照、逐项核对 source SHA、状态数、数组 contract 与 output SHA 后，再整体替换此数据集。
- 原始包、解包缓存、训练/模拟/后验数组和运行日志不存放于此目录。
