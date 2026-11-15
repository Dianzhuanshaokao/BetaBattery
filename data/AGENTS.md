# 数据接入与治理规范（data/）

当前主入口为 data/LG_MJ1（JOULE，25°C）；data/VITO_MJ1 是只读后线/显式回归。科学参数、实施状态及全项目治理由根 AGENTS/README 定义；各来源的细则放对应数据目录，不在此复制运行历史。

## 1. 来源角色与身份

- Joule 的 81 颗电芯数据已用于当前 SBI_0.1C 开发，结果属于 Joule-adapted，不再视为同一数据集的外部盲验证。论文 DOI 为 10.1016/j.joule.2026.102343，主数据 DOI 为 10.17632/p5vbbytz3x.1，官方软件及放电数据 DOI 为 10.5281/zenodo.17844207。
- VITO/4TU 25°C 的清洗和已发布标签保持冻结；45°C 非当前主线。来源 10.4121/13739296.v1，十颗 78/79/82/83/85/86/87/88/89/91。
- 同为 MJ1 或相同 cell 数字不能跨来源复用身份、标签、容量 reference 或测量 ID。
- Oxford/Kokam、M50T、XJTU、Pouches 等保留历史回归数据，不作为主线默认。Oxford/Kokam 的**处理代码**已于 2026-10-13 退役（`process_oxford_kokam.py`、`src/degradation/ocv_fitting.py`、`src/calibration/oxford_cp_window_comparison.py` 及其测试），raw/cleaned 数据仍在盘上但不再有仓库内处理入口。
- VITO 的**摄取/处理代码**同样已于 2026-10-13 退役：`src/data_ingestion/` 的 8 个 `vito_*.py`（`vito_rpt`、`vito_columns`、`vito_dva_publication` 等；`mj1_ocp_source_audit.py` 与 `vito_manifest.py` 因骨架回滚连带保留）与 `scripts/data_processing/*` 删除，清洗产物（`cleaned/cell_<id>/` 八文件、29 条 DVA 标签）保持冻结可用。
- 各非主线数据目录的**处理脚本**同轮删除：`data/VITO_MJ1/process_vito_4tu.py`（此前已断链）、`data/Oxford_Kokam/download_oxford_kokam.py`、`data/LG_M50T/{download,process}_lg_m50.py`、`data/Pouches/process_pouches.py`、`data/XJTU/process_xjtu.py`。raw/cleaned 数据全部保留。**未动**：`data/LG_MJ1/process_lg_mj1.py`（主线数据集清洗器，是 `cleaned/` 的 provenance，根 §2.6 保护）与 `data/Pouches/raw/Parquet_analysis.py`（当前工作树 `data/Pouches/raw/` 下该历史脚本已不存在，需历史追溯见 Git 记录）。`data/experimental_{summary,traces}_sample.csv` 两个由已删 `generate_sample_data.py` 写出的**虚构合成数据**已删除（未跟踪，不可恢复）。逐组清单见根 §6.4。

## 2. 下载、校验与只读边界

1. 下载前登记官方 URL/DOI、版本、许可、文件大小与公开 checksum（如有）；无公开 checksum 时不得把本地计算值称为独立官方认证。
2. 下载使用 .part，通过校验后原子发布；生成 SHA-256、成员 CRC/哈希和可追溯身份索引。审计失败不得假修复后进入观测。
3. raw 与已有实验数据只读；清洗器幂等、staging 后发布，不就地改源。原始大文件、PDF/解包副本和环境不因本轮检查点进入 Git。
4. 小型 source manifest/schema 可提交；运行机的绝对解包路径、缓存和大 verification 结果不是可移植源合同。用户确认的规范化 Joule 输入集中于`LG_MJ1/observations/`：405条已登记记录的401个小型 `(100,2)` float32 Q–V 编码及逐条报告，另有cell 1从原始retention/DCIR/SOC表经SHA核验导出的容量/电阻候选JSON；均作为可复用输入纳入Git。不得据此提交运行缓存、后验或原始大数组。
5. OCP/半电池参考不是对应电芯 ageing 观测，不制造 cell-level 标签；更换 OCP 属于需确认的科学决定。

## 3. 测量与缺测合同

- 电流符号充电正/放电负；PyBaMM 边界显式转换。单位写入字段或 metadata。
- 实测、名义协议、推导量、反演标签与预测必须区分；不得把行号、累计容量、源程序段数或估算 throughput 当真实时间/物理循环。
- 缺少 I/time/Step 时不重建“实测时钟”；缺失 LLI/LAM 留空+独立 mask，不补零、不插值、不前向保持、不跨记录转移。
- Joule Q–V 标准为完整 CC-CV 的100×2 float32，在源 Q=0→末端取均匀点、线性插值，通道 Q_Ah/3.5 和 (V-2.5)/1.7；保留尺度，不加实验噪声，不裁剪。
- 数据异常保留记录和原因；缺起始/复位曲线不截掉坏行拼接。对 retention 差异记录证据，不替换该曲线的 Q。
- 训练/验证/测试切分是建模合同，尚待确认；观测编码成功不意味着可用于已训练模型或真实 posterior 发布。

## 4. 目录、命名与清理

- `data/<dataset>/{raw,manifests,observations,cleaned}` 按数据来源隔离；Joule 现有 `cleaned` 属历史处理，不套用 VITO 的八文件结构。重新清洗须另行确认。
- 运行评估、posterior、模型和报告写入 `results/`；标准化的 Joule Q–V 编码与合格的小型容量/电阻候选快照专存于 `data/LG_MJ1/observations/`；临时解包写入 `scratch/`，不得在 `cleaned/` 中保存重复缓存。
- 新文件遵循根 AGENTS 命名与功能状态规则；不创建同功能 new/final/version 后缀的平行目录。已有来源文件名不批量改名。
- CLI 使用项目相对路径或 `BETABATTERY_DATA_DIR`，并按需提供 `--data-root`、`--config`、`--output-dir`。`src/` 禁止硬编码 home 路径。
- 清理先检查依赖；作者源码仅为登记provenance，已解除运行依赖；解包根须显式--extracted-root，历史缓存仍承载真实源输入，未迁移/批准删除。禁止删除未知源文件或覆盖历史用户改动。
- 计算/数据工程按 RED→GREEN→REFACTOR；相关测试、来源绑定与重复执行检查必须通过。

详细边界见 [LG_MJ1 规范](LG_MJ1/AGENTS.md)和 [VITO 后线规范](VITO_MJ1/AGENTS.md)。
