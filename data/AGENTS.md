# 数据接入与治理规范（`data/`）

本文件约束实验数据的下载、来源审计、清洗和 schema。当前唯一主开发入口是 `data/VITO_MJ1/`；各算法模块的参数、训练与评估合同由根 `AGENTS.md` 及对应 `src/*/AGENTS.md` 定义。

当前数据与实现快照见 §10：清洗代码以回退后的 `131cd7f` 为基线。用户已确认本 milestone 为“数据集清洗完成、稀疏 RPT 交付”；保留 29 条已审阅诊断标签和 113 个程序段缺口，LLI/LAM 完整反演作为后续开发，不阻断本次发布。这不代表全标签完成、完整物理 RPT 或 Stage 0–F 冻结。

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
│   ├── verification_report.json
│   ├── diagnostic_groups.json
│   ├── ocp_supplements.json
│   ├── sbi_mj1_model_provenance.json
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
| summary.csv | 程序段主容量/SOH（CC+CV）、独立 CC/C20 容量与已发布诊断量；状态/原因放 metadata |
| traces.csv | 全部实测记录，按 source_row 排序，以 phase 区分 RPT/ageing/initialization |
| measurements.csv | 完整 Step 测量清单及源行边界 |
| capacity_measurements.csv | CC 容量明细 |
| cccv_capacity_measurements.csv | CC+CV 完整事件 |
| dcir_measurements.csv | 独立脉冲 DCIR |
| rpt_coverage.csv | 逐 RPT 项目覆盖 |
| metadata.json | 协议、provenance、覆盖审计、DVA/SBI 测量 ID 及资格 |

DVA/SBI 曲线按 ID 读取 traces，不存重复曲线或测量表；正式观测缓存写 results。旧副本与临时结果不得放在 cleaned。

列名采用小写并按适用量带单位后缀，如 `time_s`、`current_a`、`voltage_v`、`capacity_ah`、`resistance_ohm`。这不是要求每张表都包含全部列；当前精简 summary 不保留空物理 cycle、逐行 available/status 或温度占位列，实际列见 §10.2。缺失诊断量应显式为空并在 metadata 记录原因，不得用零伪造。

## 5. 物理与曲线选择规则

- 电流统一为充电正、放电负。
- 容量积分与阶段识别必须同时使用电流符号、步类型和电压边界，不能仅靠单一阈值猜测。VITO `Discharge_Capacity_Ah` 是录制过程中的累计量；物理容量必须按连续放电 episode 的增量提取，不能按派生 cycle 直接取最大值。
- inference 曲线必须是第一条完整、真实倍率、恒流放电候选；下一条独立候选用于 blind check。C/20、C/3、0.5C、1C 仅为数据提取范围，不证明本地 pickle 的训练覆盖。训练协议仍待核验，禁止以归一化距离作为模型适用性证据。
- 论文明确未报告 driving profile 的 SBI 定量结果；driving/power-driving 动态 episode 禁止进入 SBI，但 driving 电芯内独立执行的合格恒流 RPT 可进入。
- 容量测量 ID、`summary.csv.rpt_id` 与物理 `cycle` 必须严格分离。物理循环不可恢复时留空并记录状态；RPT 间隔使用源时间计算，不得用 event 数量代替。
- 同一 RPT 多条 C/20 时只用最早完整合格曲线。DVA 独立于 SBI。用户已接受当前 29 条试算，允许发布至对应 RPT；其余 RPT 留空。授权仅限已审阅批次，保留原误差与边界假设。
- SBI inference/blind-check 少于两条独立合格曲线时 fail closed；这不是要求单个 RPT 的 DVA 必须有两条 C/20。不得复用、拼接不同循环或用 EFC0/EFC50 名称推断物理含义。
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

## 10. 当前数据集详细状态与阶段收束（2026-09-21）

### 10.1 数据来源、实验分层与下载边界

主来源为 [VITO 生命周期数据 v1](https://doi.org/10.4121/13739296.v1)，主 CSV 许可为 CC BY-NC 4.0。当前十个 25°C CSV 总大小为 **5,382,728,255 bytes**（约 5.01 GiB）；此前逐文件重算的大小/MD5 与官方清单一致，SHA-256 同时与校验记录及 cleaned provenance 一致。文件完整性通过不代表每次实验完整执行，也不代表项目集合或作者内部资料已全部取得。

| 电芯 | 老化工况（不是 RPT 的诊断倍率） |
|---|---|
| 78、79 | 0.5C 充电 / 0.5C 放电，SOC10–90% |
| 82、83 | 0.5C 充电 / 1.5C 放电，SOC10–90% |
| 85 | 1C 充电 / 1.5C 放电，SOC10–90% |
| 86、87 | driving，SOC70–90% |
| 88、89 | driving，SOC10–90% |
| 91 | power-driving，SOC10–90% |

官方条目公开文件清单为 19 项：当前十个 25°C CSV、七个 45°C CSV、一个与已下载 Cell91 同大小/同 MD5 的重复文件项，以及 README。45°C 按既定阶段边界不接入；重复 Cell91 不是额外时间段。不得因总文件数不等于 10 而重复下载本地 CSV，也不得据此宣称整个 EVERLASTING 项目资料齐全。

补充包已独立登记并校验，原包保存在 raw：

- `sturm_fast_charging.zip`：4,842,312 bytes；官方 DOI `10.4121/uuid:e8735cd2-e478-4db5-80bc-b5051961a0ab`，CC BY 4.0；含半电池 OCP 和全电芯/模型图表数据。
- `sturm_model_suitability.zip`：616,990 bytes；官方 DOI `10.4121/uuid:6590260b-244c-4a17-b134-f7a7cda5b8b5`，CC BY-NC-ND 4.0；保留完整原包作模型对照参考。
- `README_2.txt`：1,616 bytes；VITO 数据说明，含作者历史公开联系线索。

上述资料不是 Cell78–91 的补录 RPT 时序，不能被直接写成缺失标签。每个包的 MD5、SHA-256、许可和成员证据分别见 supplements manifest 与 [OCP 来源核验](../results/vito_mj1/ocp_source_audit/report.md)。

### 10.2 当前清洗结果与计量含义

十颗电芯合计 **58,899,632 条实测时序记录**，保留原始日期、source_row 和 measurement_id，RPT、老化和初始化统一存入 traces。该行数来自已完成的逐行审计及当前 metadata，不是本次文档编辑重新运行清洗的结果。

当前每颗 summary 均为以下 13 列：

```text
rpt_id, rpt_type, timestamp_start_s, rpt_duration_s, interval_days,
capacity_ah, soh_pct, capacity_cc_ah, capacity_c20_ah, resistance_ohm,
lli_pct, lam_ne_pct, lam_pe_pct
```

- `rpt_id` 是从 0 开始的源程序区段编号，不是物理循环数，也不保证一段对应一次完整独立检查。
- `interval_days` 是相邻程序段起始时间之差；`rpt_duration_s` 是该段源时间首末跨度，可能包含记录空白/暂停，不能等同于实际连续测试时长。来源未明确时区时不得自行强标 UTC。
- `capacity_ah/soh_pct` 来自首条合格标称 1C CC+CV 放电及同口径首个参考；CC 与 C/20 容量另列，不能相互回填。SOH 不强制截断为不超过 100%，容量不设置 2.5 Ah 的人为下限。
- `resistance_ohm` 是首个有效放电脉冲的 DCIR 摘要，不代表所有 SOC 下电阻相同。脉冲方向、源行、ΔV/ΔI 保留在明细，未证实的 SOC 不推测填入。
- 三个退化标签是已审阅的固定 OCP 实验反演量，不是仪器直接测得的化学真值。参考为 first_observed 时，零值只表示相对于该参考，不证明电芯新鲜或无退化。

| Cell | ECU 段 | SCU 段 | 总段数 | 有主容量/SOH | 有 summary 内阻 | 三标签齐全 | 三标签全空 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 78 | 3 | 14 | 17 | 17 | 17 | 3 | 14 |
| 79 | 3 | 14 | 17 | 17 | 17 | 3 | 14 |
| 82 | 3 | 14 | 17 | 16 | 16 | 3 | 14 |
| 83 | 3 | 14 | 17 | 17 | 17 | 3 | 14 |
| 85 | 3 | 14 | 17 | 17 | 17 | 3 | 14 |
| 86 | 3 | 8 | 11 | 11 | 8 | 3 | 8 |
| 87 | 3 | 7 | 10 | 10 | 10 | 3 | 7 |
| 88 | 5 | 7 | 12 | 12 | 9 | 4 | 8 |
| 89 | 2 | 7 | 9 | 9 | 9 | 2 | 7 |
| 91 | 3 | 12 | 15 | 7 | 8 | 2 | 13 |
| 合计 | 31 | 111 | 142 | 133 | 128 | 29 | 113 |

当前没有只填了部分退化标签的行：113 段的三列均为空，共 339 个空值。其中 111 段为 SCU，两个 ECU 缺口为 Cell88 RPT4、Cell91 RPT1。不得把 142 或旧 Step 回退计数用于生成未经证实的寿命循环数、N_ref 或 RUL 标签。

### 10.3 ECU/SCU 流程及物理归组

[EVERLASTING D2.3 §2.1](https://everlasting-project.eu/wp-content/uploads/2020/03/EVERLASTING_D2.3_final_20200228.pdf) 规定 SCU 包含标称容量及 30 s、1C 双向脉冲，ECU 增加 C/20、DST 和倍率测试。来源计划 SCU 约每月，ECU 位于初始/终点及理想情况下的中期；不以计划替代实际时间或强造约 250 圈间隔。

以下为 Cell78 初始 ECU 的实测典型映射，不是要求每个文件逐一出现所有整数 Step：

| 顺序 | 测量项目 | 典型 Step |
|---|---|---|
| 1 | 长静置、预处理 CC/CV 放电及静置 | 0–2、7–11 |
| 2 | 两次充满后标称 1C CC+CV 放电 | 16–21、26–30，随后静置 |
| 3 | 充电准备和 DST 动态循环 | 62–64、69–88（内部可重复） |
| 4 | 充电准备、C/20 放电—充电—放电及静置 | 91–110；放电 98/108，充电 101 |
| 5 | 倍率性能及各自充电/CV/静置 | 115–150；放电 118/128/138/148 |
| 6 | 充电脉冲与状态调整/静置 | 脉冲 156、162、…、222 |
| 7 | 充满准备后放电脉冲与状态调整/静置 | 225–227；脉冲 233、239、…、299 |
| 8 | 检查后状态调整和稳定 | 306–322 |

需要保留的差异：D2.3 概述提到 C/5，而 Cell78 Step118 实测约 -1.165 A，接近 C/3；不能将实测电流改称 C/5。该例不少 CV 段的末端电流幅值约 0.05 A，不能套用后续快充控制的 0.175 A 截止规则。脉冲计划位置有 12 个，不代表每个都保持了完整 1C；限压/缺项应保留。

Cell78/79/82/83/85 的 2020-10 SCU→ECU（rpt_id 15→16）已在 metadata 关联为同轮诊断，原段和测量时间不变。其他重启/短暂 driving 边界不自动归并；不得复制 ECU 标签到前一 SCU，也不得按 142−5 宣布最终物理 RPT 数。详见 [归组审查](../results/vito_mj1/diagnostic_group_review.md)。

### 10.4 非 C/20 数据的用途与可辨识性边界

**关键是该 RPT 自身的测量组合能否稳定区分 LLI、LAM_NE、LAM_PE，而不是每个 RPT 是否有 C/20。** 当前 29 条的发布路径使用 C/20，不构成排除其他实测方法的物理定律，也不表示新的组合反演已经实现。

当前 113 个缺口中的输入盘点如下；各项重叠，不能相加，也不是标签资格通过数：

| 测量 | 程序段数 | 可支持的分析 |
|---|---:|---|
| 标称 1C 充电段有记录 | 112 | 主曲线候选；包含部分/未完成段，仍需核验 |
| 标称放电通过现有 CC 提取检查 | 104 | 主电压—容量曲线候选，不能直接忽略极化 |
| 至少 8 个充电侧计划静置测量 | 106 | 离散准 OCV 约束，需真实充电计量器 |
| 至少 8 个放电侧计划静置测量 | 103 | 放电方向准 OCV 约束 |
| 至少一个有效 DCIR 脉冲（任一方向） | 105 | 电阻/部分极化约束，不直接等于 summary 放电内阻或 LLI/LAM |

静置计数按源步骤、约 300 s 时长及近零电流的已有筛选口径统计，8 点不是已批准的发布阈值。完整 1C 曲线可作主观测，脉冲/松弛用于约束极化，静置电压和 CC+CV 容量可交叉校验；这只是待验证的组合思路，不得自动启用已回退的程序或写标签。

缺口必须区分三类，不得统称“RPT 无效”：

1. 段内缺少所需测量：如 Cell82 RPT15 只到 Step354，后续关联 ECU 中存在诊断并不等于本段同一时刻已有标签。
2. 有其他测量但方法尚未验证：如 Cell88 RPT4 到 Step87，仍有两次标称容量和部分 DST，但缺后续低倍率/脉冲，不能称整段无数据。
3. 测量存在但解不稳定：部分静置试算电压残差不大，近等优解却给出很不同的 LAM_NE；短容量窗口、极化、迟滞、OCP 坐标或数值搜索都可能参与。

Cell91 某些片段仅有几十秒、约十余点的充电，不能直接认作充分覆盖电极特征的完整诊断；亦不能仅凭点数断言所有替代方法均不可能。没有可靠 BOL 不一定阻止 first_observed 相对诊断，但不得称为绝对全寿命损失。

### 10.5 当前活动实现、回退与已知问题

- 数据集/DVA 设计基线是 **`131cd7f`**，不是整个工作区无未提交文件的声明；无关 SBI/环境工作未被回滚或自动纳入数据结果。
- 随后用户要求清理未提交 SBI pilot：相关脚本、适配器、配置、测试及输入审计/密度试验结果已作本地可恢复归档，不属于活动清洗入口。保留原模型、已安装兼容环境、raw/cleaned 和已发布 DVA 证据；此清理不改变本节统计或 milestone 验收。
- 活动代码仍有八文件清洗、容量/DCIR 提取、DVA 发布边界、补充源审计、官方正极独立对照和参考解审计。官方正极对照不是共享 SBI/P2D OCP 的替换。
- 提交后的优化/选解口径修复、Step101 专用入口、充电侧静置方法和 Cell79 扩展已撤回。本地可恢复归档为 `scratch/rollback_131cd7f.OBjDBD/README.md`；scratch 被 Git 忽略，不是发布数据或稳定依赖。不得从 IDE 旧标签页、归档报告或数值解推断当前代码已经支持它们。
- 回退时相关回归为 **133 passed**；历史 139/143 等计数属于随后被回退的实现，不应标为当前测试结果。本次文档更新不表示重新运行了全部计算或原始文件哈希。
- 当前代码仍存在“均匀容量轴优化、原始采样 RMSE 选解”的口径差异；22 条已有对照中 15 条候选排序不同。此问题已记录但修复已撤回，不得描述为已解决。
- 官方 Fig2 数据为 SiC 嵌锂/NMC811 脱锂路径，对应全电芯充电方向；同坐标对照显示本地正极差异及边界覆盖问题。低残差、局部满秩、优化器 success 或重复曲线某一次改善都不足以确认标签可发布。
- 已归档试验曾观察到 Step101 充电拟合改善、充电侧静置存在多解及反向跳变；这些可作为研究线索，不能作为当前已验收或独立盲验证结果，也不得覆盖原 29 条。

### 10.6 补充诊断资料与下一阶段边界

D2.3 说明检查结果曾另存于 EVERLASTING 服务器的 Excel，但尚未找到可公开下载且对应当前十颗电芯的文件，亦未证实包含 LLI/LAM。官方条目关联 `10.4121/14113139` 的 Figshare/DataCite 查询曾返回 404，不能据此断言资料不存在。索取草稿见 [RPT Excel 请求](../results/vito_mj1/ocp_source_audit/rpt_excel_request.md)，未发送；联系作者或仓库管理员需用户授权。

用户现已验收“来源与清洗结构已有审计、已发布批次及缺口可追溯、问题与回退状态明确”，据此发布数据清洗 milestone。RPT 以稀疏观测交付：既有非均匀检查时间，也有段内缺项和诊断量缺测；下游只使用实际存在的观测通道，不能把 NaN 当零或把模型预测当新观测。LLI/LAM 完整反演、逐 RPT 可辨识性与统一参考/OCP/数值目标列为后续开发，不阻断本次清洗发布。原 29 条保留；新旧参考体系不得无说明混用，不插值、不边界保持、不复制相邻标签，不以 SOH 或内阻比例直接制造 LLI/LAM。本 milestone 不解锁 45°C/Joule，也不关闭 Issue #5 的其他工作流。

详细证据入口：[清洗收敛记录](../results/vito_mj1/cleaning_closeout.md)、[OCP 来源核验](../results/vito_mj1/ocp_source_audit/report.md)、[固定正极诊断对照](../results/vito_mj1/positive_ocp_trial/report.md)、[参考多解/边界审查](../results/vito_mj1/reference_fit_audit/report.md)。这些报告记录的是各自时点的结果；当前有效状态以本节及已确认的回退边界为准。
