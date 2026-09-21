# 数据接入与治理规范（`data/`）

本文件约束实验数据的下载、来源审计、清洗和 schema。当前唯一主开发入口是 `data/VITO_MJ1/`；各算法模块的参数、训练与评估合同由根 `AGENTS.md` 及对应 `src/*/AGENTS.md` 定义。

## 1. 数据源角色

| 数据源 | 当前角色 | 是否允许参与 25°C 主标定 |
| --- | --- | --- |
| VITO/4TU LG MJ1 25°C | 主开发、Stage 0–F 数据底座 | 是 |
| VITO/4TU LG MJ1 45°C | 后续温度参数校准 | 否，25°C 冻结前隔离 |
| Joule LG MJ1 81-cell | 最终外部盲验证 | 否 |
| Oxford Kokam、LG M50T、XJTU、Pouches | 历史回归或跨体系验证 | 否 |
| LG HG2 | 无 RPT 的宽温动态参考 | 否 |

Joule 数据一旦进入适配或调参，后续只能报告为 `Joule-adapted`。现有 `data/LG_MJ1/` 不得被自动迁移、覆盖或误标为 VITO 主入口。

## 2. VITO 规范目录

```text
data/VITO_MJ1/
├── AGENTS.md
├── raw/                                  # 原始下载；只读、Git 忽略
├── manifests/
│   ├── vito_4tu_2021_source.json
│   ├── schema.json
│   └── checksums.sha256
└── cleaned/
    └── cell_<id>/
```

第一阶段电芯固定为 `78,79,82,83,85,86,87,88,89,91`，环境温度固定 `298.15 K`。数据 DOI 固定为 `10.4121/13739296.v1`。

## 3. 下载与来源审计

1. 所有远程文件必须先在 source manifest 中登记 `cell_id`、温度、协议族、文件名、URL、字节数和 MD5。
2. 下载写入 `.part`，完成大小与 MD5 校验后原子发布；支持断点续传。
3. 下载后记录 SHA-256 和 verification report。源文件验证失败时不得进入清洗。
4. 原始文件、`.part`、验证报告中的大体量副本不得提交 Git；manifest 与 schema 应提交。
5. 清洗器只读 raw，幂等写入 cleaned；不得就地修复或覆盖源数据。
6. OCP/半电池等非老化时序参考资料独立登记于 `manifests/ocp_supplements.json`，记录官方 DOI、文件 ID、许可证、字节数和 MD5，下载后记 SHA-256。它们不是 cell-level 老化记录，不给虚构 cell_id，不并入主源清单或 cleaned。

## 4. 每电芯清洗产物

完整 RPT 清洗以根 AGENTS §3.0 为准。规范目录只有 raw/ 与 cleaned/cell_<id>/，禁止再创建版本后缀目录。每颗电芯仅有八项：

| 文件 | 内容 |
|---|---|
| summary.csv | RPT 主容量/SOH（CC+CV）、独立 CC/C20 与诊断状态 |
| traces.csv | 全部实测记录，按 source_row 排序，以 phase 区分 RPT/ageing/initialization |
| measurements.csv | 完整 Step 测量清单及源行边界 |
| capacity_measurements.csv | CC 容量明细 |
| cccv_capacity_measurements.csv | CC+CV 完整事件 |
| dcir_measurements.csv | 独立脉冲 DCIR |
| rpt_coverage.csv | 逐 RPT 项目覆盖 |
| metadata.json | 协议、provenance、覆盖审计、DVA/SBI 测量 ID 及资格 |

DVA/SBI 曲线按 ID 读取 traces，不存重复曲线或测量表；正式观测缓存写 results。旧副本与临时结果不得放在 cleaned。

核心列名采用小写带单位后缀：`time_s`, `current_a`, `voltage_v`, `temperature_k`, `cycle`, `capacity_ah`, `soh_pct`, `resistance_ohm`, `lli_pct`, `lam_ne_pct`, `lam_pe_pct`。缺失诊断量应显式为空并记录原因，不得用零伪造。

## 5. 物理与曲线选择规则

- 电流统一为充电正、放电负。
- 容量积分与阶段识别必须同时使用电流符号、步类型和电压边界，不能仅靠单一阈值猜测。VITO `Discharge_Capacity_Ah` 是录制过程中的累计量；物理容量必须按连续放电 episode 的增量提取，不能按派生 cycle 直接取最大值。
- inference 曲线必须是第一条完整、真实倍率、恒流放电候选；下一条独立候选用于 blind check。C/20、C/3、0.5C、1C 仅为数据提取范围，不证明本地 pickle 的训练覆盖。训练协议仍待核验，禁止以归一化距离作为模型适用性证据。
- 论文明确未报告 driving profile 的 SBI 定量结果；driving/power-driving 动态 episode 禁止进入 SBI，但 driving 电芯内独立执行的合格恒流 RPT 可进入。
- 容量测量 ID、`summary.csv.rpt_id` 与物理 `cycle` 必须严格分离。物理循环不可恢复时留空并记录状态；RPT 间隔使用源时间计算，不得用 event 数量代替。
- 同一 RPT 多条 C/20 时只用最早完整合格曲线。DVA 独立于 SBI。用户已接受当前 29 条试算，允许发布至对应 RPT；其余 RPT 留空。授权仅限已审阅批次，保留原误差与边界假设。
- 少于两条合格曲线时 fail closed。不得复用、拼接不同循环或用 EFC0/EFC50 名称推断物理含义。
- 100 点观测在完整曲线持续时间上采用均匀时间轴：

$$t_{typ}=3600Q_{rated}DOD/|I|,\quad t_n=t/t_{typ},\quad V_n=(V-2.5)/1.7,\quad y=\sqrt{t_n^2+V_n^2}.$$

- `Q_rated=3.5 Ah`，`I` 为恒流平台中位数；`observation_100.npy` 为 `(1,100)` `float32`，DOD=1。实验曲线不添加人工噪声。
- 模型来源、pickle 内容签名、论文公式、允许倍率和已知 provenance 限制记录在 `data/VITO_MJ1/manifests/sbi_mj1_model_provenance.json`；在获得 Code Ocean 官方模型哈希前，只能声明内容签名匹配，不能声明 bit-for-bit 官方身份。
- 标称容量为 `3.5 Ah`；BOL 容量参考取十颗电芯首条合格 C/20 容量的中位数。

## 6. RPT 与循环数据边界

- RPT 是 belief 的真实诊断锚点。D2.3 计划 SCU 约每月，但实际间隔按文件记录；不得把约 250 圈、固定天数或 Step 回退当成物理循环真值。
- RPT 的时间与微小退化单独记账；RPT 圈不进入 EOL 循环计数，RPT 时间不进入快充奖励。
- metadata.diagnostic_groups 仅保存已审阅的跨程序段诊断关联（根 AGENTS §3.0）；不合并 summary、不复制标签，不将程序段数量当作已确认物理检查次数。
- `summary.csv` 不得把代理预测混成实验观测；预测列必须有显式 `predicted_` 前缀并仅写入结果目录，而不是清洗数据目录。

## 7. 参数归属

- 11 维本征参数由已有 SBI posterior 给出；数据清洗只生成观测，不训练 SBI。
- DVA 固定 MJ1 OCP，以实测 C/20 建立独立诊断参考；不等待 SBI，不回写 eps_s/theta。
- 25°C 退化标定的五通道为 `[SOH,R,LLI,LAM_NE,LAM_PE]`。

## 8. 路径与实现卫生

- 独立脚本必须接受 `--data-root`，VITO 默认目标应逐步迁移到 `data/VITO_MJ1/`。
- 代码不得硬编码用户 home 路径；使用项目根、`BETABATTERY_DATA_DIR` 和 `pathlib.Path`。
- 数据文件写入采用临时文件 + 原子替换；审计脚本只读且不得自动修复。
- 大规模仿真产物不写入 `data/`，而写 `results/` 或 `/data/lab/simulation/BetaBattery/`。

## 9. 验证

```bash
python scripts/data_processing/download_vito_mj1.py \
  --data-root data/VITO_MJ1 --dry-run

python scripts/data_processing/audit_vito_mj1_layout.py \
  --data-root data/VITO_MJ1
```

数据处理功能采用 RED → GREEN → REFACTOR；测试必须覆盖 checksum 失败、重复执行、单位/符号、曲线不足、100 点形状与 train/blind 独立性。
