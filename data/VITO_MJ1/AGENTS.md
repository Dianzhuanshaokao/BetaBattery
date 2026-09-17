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

每颗电芯必须有 `summary.csv`、`cycle_summary.csv`、`traces.csv`、`protocol.json`、`inference_curve.csv`、`blind_check_curve.csv`、`observation_100.npy`、`preprocessing_manifest.json`。

## 安全规则

- 下载先写 `.part`，通过大小和 MD5 后原子发布；原始文件禁止人工编辑。
- 电流符号固定为充电正、放电负。
- inference 与 blind-check 必须来自两条不同的合格近 1C 恒流放电；不足两条则失败。
- `observation_100.npy` 必须为 `(1,100)` `float32`，采用均匀时间轴，不加人工噪声。
- 清洗、审计或重跑不得删除未知文件、覆盖历史 `data/LG_MJ1/`，也不得写训练结果到本目录。

## 命令

```bash
python scripts/data_processing/download_vito_mj1.py \
  --data-root data/VITO_MJ1 --dry-run

python scripts/data_processing/audit_vito_mj1_layout.py \
  --data-root data/VITO_MJ1
```
