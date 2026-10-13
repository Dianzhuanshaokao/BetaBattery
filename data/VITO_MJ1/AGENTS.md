# VITO LG MJ1 数据目录规范

此目录是 VITO/4TU LG INR18650-MJ1 的冻结后线入口，受父级 `data/AGENTS.md` 与根 `AGENTS.md` 约束。2026-09-28 主线已切换为 Joule data/LG_MJ1；本目录保留只读证据与显式回归，不自动重跑、填补或恢复旧试验。

当前 milestone 已按用户确认完成清洗验收：以稀疏 RPT 交付十颗 25°C 电芯，保留 29 条已审阅诊断标签和 113 段空缺；LLI/LAM 完整反演为后续开发，不阻断本次发布。稀疏/缺项不伪造成完整物理检查，NaN 不补零；本验收不代表 Stage 0–F 完成。

## 固定范围

- 数据 DOI：`10.4121/13739296.v1`。
- 当前温度：`298.15 K`。
- 当前电芯：`78,79,82,83,85,86,87,88,89,91`。
- 45°C 与 Joule 81-cell 不得放入本目录当前 schema-v2 数据流。

## 目录职责

- `raw/`：经 manifest 下载和校验的只读源文件；不得提交 Git。
- OCP/半电池补充原包也存 raw，独立登记于 manifests/ocp_supplements.json；保持官方字节与许可证，不解包到 cleaned，不作为当前十颗电芯的补充老化时序或标签。
- `manifests/`：可提交的源清单、schema 和 checksum 索引。
- `cleaned/cell_<id>/`：唯一清洗入口，不使用版本后缀或额外来源/schema 目录层级。

每颗电芯仅保留八文件：`summary.csv`、`traces.csv`、`measurements.csv`、`capacity_measurements.csv`、`cccv_capacity_measurements.csv`、`dcir_measurements.csv`、`rpt_coverage.csv`、`metadata.json`。协议、处理 provenance、覆盖审计和 DVA/SBI 选择合并进 metadata；曲线按 measurement_id 从 traces 读取，不保存副本。

## 安全规则

- 完整 ECU/SCU 清洗保持本文件及已提交的历史 VITO 合同；根规范现在定义 Joule 主线，不套用新的 Q–V schema 覆盖本目录。旧版本和中间副本不得堆入 cleaned；临时处理使用 scratch。全部 RPT、老化与初始化时序存为一个 traces.csv，使用 phase 区分。
- 保留逐 RPT `rpt_coverage.csv`；SCU 重启不得与上段合并，源行覆盖通过不等于物理检查项目全部有效。主容量/SOH 已确认使用完整 CC+CV，`capacity_cc_ah/soh_cc_pct` 独立保存；新增 `cccv_capacity_measurements.csv` 记录完整边界及 CV 资格。CV 不合格时不得用 CC 回填主容量；SBI 输入仍只使用恒流段。

- 下载先写 `.part`，通过大小和 MD5 后原子发布；原始文件禁止人工编辑。
- 电流符号固定为充电正、放电负。
- 原始 `Discharge_Capacity_Ah` 是累计量；容量明细保留 CC/CV 测量 ID、源行边界、电压电流与提取方法，不能按派生 cycle 取累计最大值。
- 测量 ID、容量事件和 rpt_id 不能冒充物理 cycle；物理循环不可恢复时留空并记录状态，RPT 间隔按源时间计算。
- 仅将已审阅 Cell78/79/82/83/85 的 2020-10 SCU→ECU 关联于 metadata.diagnostic_groups；源哈希和边界必须匹配，保留原 rpt_id、源行与测量时间。关联不是标签回填或同一时刻状态假设，不新增 CSV/文件；其余边界不自动合并。
- 每个 RPT 首条完整 C/20 进入独立 DVA；固定 MJ1 OCP，以实测曲线建立诊断参考，不等待 SBI。不合格原因存 metadata，不填零、不回写 SBI eps_s/theta。
- inference 与 blind-check 必须来自两条不同的完整恒流数据候选；C/20、C/3、0.5C、1C 为提取范围，不等于已验证训练倍率。训练协议未核验时不得发布正式 posterior。dynamic driving/power-driving episode 禁止进入 SBI。
- `observation_100.npy` 必须为 `(1,100)` `float32`，采用均匀时间轴，不加人工噪声。
- SBI provenance以manifests/sbi_mj1_model_provenance.json及后续来源审计为准。2026-09-21已核实本地pickle与作者公开文件SHA-256相同；这不补足完整训练历史或源码/权重prior差异，不把旧“官方哈希尚不可得”的历史表述当当前结论。
- 清洗、审计或重跑不得删除未知文件、覆盖历史 `data/LG_MJ1/`，也不得写训练结果到本目录。

当前 29 条 DVA 试算经用户接受，允许写入 summary 的 lli_pct、lam_ne_pct、lam_pe_pct；仅对应 RPT 填值，批次来源和授权记录于 metadata，不新增状态列。

剩余 RPT 只接受本 RPT 自身实测反演，禁止插值、边界保持或邻近标签复制。稀疏静置点试算须与同 RPT C/20 配对检查；不能只凭较小电压残差将跨协议不一致的退化量写成同类标签。源记录截断或辨识不足必须保留缺口，不以填满表格作为完成标准。

已批准的 SCU 补全开发试验：在 Cell78 ECU 隐藏 C/20，以标称容量和脉冲/松弛作输入，对照静置基线与 R0＋单 RC 修正；C/20 只在拟合完成后比较。试验输出 results，不覆盖 cleaned 或原 29 条标签；其他电芯不用于调方法，批量反演及发布取决于后续验证。

官方 Fig2b 正极插值仅在独立诊断试验注入其源坐标域；负极、SBI/P2D 不变。重复横坐标均值/末值敏感性和脱锂支路限制必须保留；试验标签不自动写入 summary。

## 命令

**2026-10-13 起本目录没有仓库内处理入口。** 原先的后线审计命令已随脚本退役，不能再执行：

```bash
# 已退役（根 AGENTS §6.4）：scripts/data_processing/{download_vito_mj1,audit_vito_mj1_layout,
# audit_vito_rpt,rebuild_vito_rpt,export_vito_observations,refine_vito_columns,
# pilot_vito_dva,pilot_vito_rest_dva,pilot_vito_scu_rc,publish_vito_dva,plot_vito_dva_trial}.py
# 及整包 src/data_ingestion/。恢复：git checkout e4375ad -- <路径>
```

`process_vito_4tu.py` 仍在本目录但因上述删除而断链（`import vito_manifest`/`rebuild_vito_rpt` 失效）。本目录当前的用途是**只读证据**：`cleaned/cell_<id>/` 八文件、29 条已审阅 DVA 标签、`manifests/` 源清单。要重新处理这些数据须先按根 §7 确认科学选择并重建入口。

## 冻结证据与限制

142个源程序段、133个主容量/SOH、128个R、29条DVA三元组、113段全空诊断，58,899,632条trace；后线五通道manifest/Student-t ν=4 loss不构成已识别7D posterior（其实现已于 2026-10-13 退役，见根 §6.4）。独立DVA/OCP对照及发布仍受本文件边界约束，不因主线切换而写入新标签。

exposure使用measurement内计数器正增量，不跨时间空档插值电流；132个RPT间隔、347,768条ageing run，充/放电44,867.49/45,873.81Ah，10个间隔无ageing记录。Cell89首RPT前381.18/381.48Ah、Cell85末RPT后4.55/4.78Ah另存、不进入间隔似然。最大run内空档17.23天、driving尚未完整复原，不用等效循环/假设0A拼成真实长期回放。

Cell89有首源RPT前ageing，源rpt_id=0显示RPT1，其余九颗显示RPT0；源ID/测量/DVA不重编号。128个R是首个有效30s放电脉冲相对紧邻静置端点ΔV/ΔI，SOC未知留空；不迁移为Joule10s脉冲R。旧1C raw-flow中心/BOL结果继续保留，不称正式受限posterior。缺失与回退详情见本目录MILESTONE及历史Git/已发布results，不要求本轮清理补齐。
