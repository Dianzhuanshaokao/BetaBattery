# VITO LG MJ1 数据目录规范

此目录是 VITO/4TU LG INR18650-MJ1 数据在本项目中的唯一新入口，受父级 `data/AGENTS.md` 与根 `AGENTS.md` 约束。

## 固定范围

- 数据 DOI：`10.4121/13739296.v1`。
- 当前温度：`298.15 K`。
- 当前电芯：`78,79,82,83,85,86,87,88,89,91`。
- 45°C 与 Joule 81-cell 不得放入本目录当前 schema-v2 数据流。

## 目录职责

- `sources/vito_4tu_2021/raw/`：经 manifest 下载和校验的只读源文件；不得提交 Git。
- `sources/vito_4tu_2021/metadata/`：数据集协议、许可证和来源元数据。
- `manifests/`：可提交的源清单、schema 和 checksum 索引。
- `cleaned/schema_v2/vito_4tu_2021/cells/cell_<id>/`：幂等清洗产物。

每颗电芯必须有 `summary.csv`、`cycle_summary.csv`、`dva_input_curves.csv`、`traces.csv`、`protocol.json`、`inference_curve.csv`、`blind_check_curve.csv`、`observation_100.npy`、`preprocessing_manifest.json`。

## 安全规则

- 下载先写 `.part`，通过大小和 MD5 后原子发布；原始文件禁止人工编辑。
- 电流符号固定为充电正、放电负。
- 原始 `Discharge_Capacity_Ah` 是累计量；`cycle_summary.csv` 必须按连续完整放电 episode 的容量增量生成，并保留 source cycle/step、source-row 范围、电压/电流统计和 extraction method。
- 容量 event 使用 `event_id`，RPT block 使用 `rpt_id`；二者均不得冒充物理 `cycle`。物理循环不可恢复时留空并记录 `physical_cycle_status`，RPT 时间间隔从源时间计算。
- 每个 RPT block 只取第一条完整 C/20 放电作为 DVA 输入。Stage 0 posterior 缺失时 `dva_status=pending_stage0` 且 LLI/LAM 保持 NaN。
- inference 与 blind-check 必须来自两条不同的合格完整恒流放电；当前允许 C/20、C/3、0.5C、1C，其他倍率 fail closed。dynamic driving/power-driving episode 禁止进入 SBI，但 driving 电芯内独立的合格恒流 RPT 可进入。
- `observation_100.npy` 必须为 `(1,100)` `float32`，采用均匀时间轴，不加人工噪声。
- SBI provenance 以 `manifests/sbi_mj1_model_provenance.json` 为准；其中必须区分论文/内容签名已验证与官方发布哈希尚不可得。
- 清洗、审计或重跑不得删除未知文件、覆盖历史 `data/LG_MJ1/`，也不得写训练结果到本目录。

## 命令

```bash
python scripts/data_processing/download_vito_mj1.py \
  --data-root data/VITO_MJ1 --dry-run

python scripts/data_processing/audit_vito_mj1_layout.py \
  --data-root data/VITO_MJ1
```
