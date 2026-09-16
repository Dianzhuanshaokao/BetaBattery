# 数据集前处理与管理规范 (Data Ingestion & Preprocessing Specification)

> [!IMPORTANT]
> **定位说明 (Scope & Role)**:
> 本文件定义项目 `./data/` 目录下的数据集管理、前处理流程、特征清洗标准与电芯本征参数规范，**仅作为数据集管理和前处理的指导规范文档，不负责直接运行处理代码**。

---

## 1. 数据集分类判定与处理原则 (Dataset Classification Protocol)

任何新数据集接入项目前，必须首先通读其基本实验信息与测试协议，严格依据**是否存在周期性参考性能测试 (Reference Performance Test, RPT)** 进行分类分流处理：

| 数据集类别 | 判定标准 | 处理策略与在 AlphaLIB 中的定位 | 典型数据集 |
| :--- | :--- | :--- | :--- |
| **含 RPT 数据集 (Category A - Aging Benchmark)** | 包含周期性容量测试（低倍率放电）、内阻脉冲（HPPC/GITT）或电化学弛豫数据 | **优先且深度处理**。必须清洗出全生命周期 `summary.csv` 与诊断 Checkpoint 的 `traces.csv`，作为 Stage A 参数反演、Stage B 仿真标定及 Stage D 强化学强物理裁判的基础。 | `LG_MJ1` (优先)<br>`Oxford_Kokam`<br>`LG_M50T`<br>`XJTU`<br>`Pouches` |
| **无 RPT 数据集 (Category B - Characterization Only)** | 仅包含单温度/多温度下的动态驾驶工况（UDDS, LA92, HWFET 等）或连续低倍率充放，缺乏周期性健康状态诊断 | **不执行全寿命周期清洗**。但必须解压并保留其 `raw/` 原始目录结构，仅作为宽温区（如 -20°C 极低温）电热特性验证、OCV 标定或短时动态泛化测试的备用底座。 | `LG_HG2`<br>(即 LG18650-HG2) |

---

## 2. 目录组织与解压规范 (Directory & Extraction Standards)

所有数据集的存储、解压与前处理脚本必须严格遵循以下层级命名与路径隔离规范：

```
data/
├── <数据集名称>/
│   ├── raw/                  # 原始解压数据目录（彻底解压所有嵌套压缩包）
│   ├── cleaned/              # 标准化清洗产物目录（包含电芯子文件夹）
│   │   ├── cell_<id_1>/
│   │   │   ├── summary.csv   # 周期级健康衰退与阻抗诊断特征
│   │   │   └── traces.csv    # 诊断 Checkpoint 高频时间序列
│   │   └── cell_<id_2>/...
│   └── process_<数据集名称>.py # 独立幂等的前处理执行脚本
└── AGENTS.md                 # 数据集规范指南（本文档）
```

### 2.1 嵌套压缩包解压规则
1. **自动递归解压**：若原始包内存在多层嵌套压缩包（例如 `LG_MJ1.zip` 内部嵌套 `The Dataset for Rapid and non-destructive diagnosi/Battery dataset.zip`），解压脚本必须完整解压外层与内层，并将有效数据展平归档至 `./data/<数据集名称>/raw/` 目录下；
2. **原始完整性**：严禁在解压过程中丢弃原始通道或元数据说明文件（如 `.xlsx`, `.txt`, `.m` 脚本），确保数据可追溯。

---

## 3. 清洗特征提取规范 (`summary.csv` 与 `traces.csv`)

对于所有含 RPT 的数据集，前处理脚本 `process_<数据集名称>.py` 遍历所有电芯并生成对应的 `cell_<id>` 文件夹，且产出的文件格式必须严格符合以下强类型规范：

### 3.1 `summary.csv`：诊断特征提取标准
每个电芯的 `summary.csv` 记录其全生命周期的衰退轨迹，核心列包含：
1. **`Cycle`**：老化循环圈数或诊断 Checkpoint 索引（对齐 RPT 周期）；
2. **`SOH`**：标称容量保留率（以第 1 圈可用容量为基准，范围 $[0, 1]$ 或百分比）；
3. **`Resistance`（直流内阻 DCIR 计算标准）**：
   - 从 RPT 中的恒流脉冲步（如 2C 10s 脉冲）直接提取直流内阻：
     $$R_{\text{DCIR}} = \frac{|\Delta V|}{|\Delta I|} = \frac{|V_{\text{pulse\_end}} - V_{\text{rest\_end}}|}{|I_{\text{pulse}}|}$$
   - **多形态脉冲维度扩展原则**：
     - 若 RPT 协议中仅包含一种脉冲形式，直接写入单列 **`Resistance`**；
     - 若 RPT 协议中包含多种脉冲形式（如不同倍率 0.5C/1C/2C 或不同 SOC 阶跃），必须计算各脉冲测得内阻的统计特征，扩展记录**平均内阻（`Resistance_mean`）**与**内阻方差（`Resistance_var`）**，以便为贝叶斯数字孪生注入阻抗不确定度信息。

### 3.2 `traces.csv`：RPT Checkpoint 时序定义
1. **完整时序保留**：保留原始 RPT 测试中的完整时间序列，涵盖充放电阶段、静置弛豫（Rest 阶段）及脉冲瞬态响应；
2. **字段对齐**：必须标准化包含 `Time [s]`, `Step_Index`, `Current [A]`, `Voltage [V]`, `Temperature [degC]`；
3. **物理定位原则**：
   - **RPT 并不参与长周期的连续状态转移仿真**；
   - 其唯一核心定位是作为数字孪生状态估计的 **Checkpoint 物理锚点**，用于提取微观特征（LLI、LAM、OCV 峰值偏移）以及对转移代理模型与 RL 策略进行周期性金标物理对齐验证。

---

## 4. 两阶段电化学参数架构准则 (Two-Stage Parameter Architecture)

在 AlphaLIB 仿真底座中，电芯物理建模必须解耦为两阶段参数层级：

```text
[ 文献几何/传输基准 ] ────────► Stage 0: 固化新电芯本征参数 (Base Cell Parameters)
                                               │
                                               ▼
[ RPT 诊断特征 (summary/traces) ] ──► Stage A: 反演叠加退化机理 (OKane2023 Degradation)
                                               │
                                               ▼
                                      高保真 PyBaMM P2D 仿真底座
```

1. **Stage 0：固化新电芯本征基准模型（Base Cell Parameters）**：
   - 电极几何尺寸（长、宽、厚度 $L_n, L_p, L_s$、横截面积）、孔隙率 $\epsilon_n, \epsilon_p, \epsilon_s$、活性颗粒半径 $R_n, R_p$、最大固相锂浓度 $C_{s,\max}$、正负极 OCP 函数，以及 11 个本征电化学传输参数（固相扩散率 $D_s$、动力学反应常数 $k$、液相电导率 $\sigma_e$、液相扩散率 $D_e$、膜阻抗 $R_f$、活性物质体积分数 $\epsilon_s$、初始化学计量比 $\theta_{\text{init}}$）；
   - **此 11 个参数属于新鲜电芯（Fresh Cell）的设计与传输常数，必须在建模前先行固化**，严禁与老化参数混淆。
2. **Stage 1：叠加 OKane2023 退化机理**：
   - 在固化的 Base Cell 物理底座之上，引入 SEI 溶剂扩散率、死锂生成率、负极裂纹扩展系数、LAM 速率等老化参数，由 `src/calibration/` 模块依据经验 RPT 数据执行贝叶斯反演。
3. **模块化接口规范**：
   - 本文档中提供的电极尺寸、OCP 曲线和参数函数仅为从文献中获得的基准配置；
   - 后续各数据集应在独立脚本或工具中保留转换接口，将其导出为标准的模块化配置（如 `configs/cell_specs/<数据集名称>_spec.py` 或 JSON），供 `src/degradation/simulator.py` 无缝装载。

---

## 5. 核心数据集基本信息与基准参数配置 (Reference Cell Specs)

### 5.1 数据集概况与定位 (Dataset Taxonomy & Overview)

当前 `./data/` 目录涵盖以下 6 项核心电池数据集，依据 RPT 存在性分别执行分流管理：

#### 1. Oxford_Kokam (Category A - 知名公认基准)
- **规格**：Kokam SLPB533459H4 软包电池（标称容量 740 mAh，正极 NMC/LCO 复合，负极石墨）；
- **环境**：40 °C 恒温箱；
- **工况协议**：连续 Artemis 城市行车动态放电（Urban Artemis drive-cycle）与 CCCV 充电循环（1C 充至 4.2 V，截止电流 100 mA）；
- **RPT 协议**：每 100 个循环进行一次完整 RPT 特征诊断（包含 1C 恒流充放电循环与开路电压/阻抗特性记录）；
- **核心价值**：学术界广泛引用的经典电芯退化基准，提供完整的动态衰减轨迹与周期性 RPT 校验锚点。

#### 2. LG_M50T (Category A - 知名公认基准)
- **规格**：LG Chem INR21700-M50T 商业圆柱电芯（标称容量 5.0 Ah，正极高镍 NMC811，负极石墨/SiOx 复合材料）；
- **环境**：涵盖 10 °C、25 °C、40 °C 宽温区；
- **数据来源**：包含 Imperial College London / Faraday Institution（40 颗电芯全面退化循环数据）与 Stanford SECL（真实行车工况与储能梯次利用数据）；
- **RPT 协议**：周期性（每 25/50 圈或固定安时通量）执行低倍率（C/10 或 C/20）容量标定、25-pulse GITT 或 HPPC 脉冲阻抗测试，提供详细的微观退化特征（LLI, LAM-PE, LAM-NE）；
- **核心价值**：高镍/硅碳体系最著名的公认金标全寿命退化数据集，直接对齐 PyBaMM `Chen2020` / `OKane2022` 电化学参数集。

#### 3. XJTU (Category A - 知名公认基准)
- **规格**：西安交通大学发布的动力锂电池循环衰退数据集，涵盖高品质商用三元动力电池；
- **环境**：25 °C 恒温实验；
- **工况协议**：包含标准化恒流充放电及特定卫星电源动态工况循环；
- **RPT 协议**：具备周期性容量校准与特征记录，具备清晰的容量线性退化与拐点（knee point）特征；
- **核心价值**：公认的高保真循环寿命与容量衰减基准。

#### 4. Pouches (Category A - 高通量软包数据集)
- **规格与来源**：高通量商用锂离子软包电芯全寿命循环与诊断数据集，数据来源于 Zenodo 开放获取仓储：[https://doi.org/10.5281/zenodo.17654407](https://doi.org/10.5281/zenodo.17654407)；
- **实验设计**：涵盖多种快充倍率、放电倍率与温控条件下的高通量并行寿命加速衰退实验；
- **RPT 协议**：周期性充放电诊断、容量积分标定与阻抗电压响应记录；
- **核心价值**：大规模软包电芯统计退化数据，为离线经验代理模型预训练与强化学习策略泛化提供大规模数据底座。

#### 5. LG_MJ1 (Category A - 优先处理)
- **规格**：81 个商用高镍 NMC811/Gr-SiOx 18650 电池（LG Chem，INR18650-MJ1，标称容量 3.5 Ah，标称电压 3.635 V，工作区间 2.5 V ~ 4.2 V）；
- **环境**：25 °C 恒温；
- **RPT 协议**：每 100 个循环进行一次 RPT 诊断。在 40%–80% SOC 范围内（步长 2.5% SOC），施加两类测试序列：
  - 序列 (i)：0.1C 充电，10 分钟静置 Rest1，2C 10 秒脉冲，随后 20 分钟静置 Rest2；
  - 序列 (ii)：0.5C 充电，30 分钟静置 Rest1，2C 10 秒脉冲，随后 20 分钟静置 Rest2；
- **核心价值**：包含极高价值的高镍/硅碳体系弛豫电压和周期性容量保持率，完全匹配项目长寿命退化建模与微观参数反演需求。

#### 6. LG_HG2 (Category B - 仅保留 raw 解压)
- **规格**：LG INR18650-HG2 锂离子电池（标称容量 3.0 Ah，最大持续放电电流 20 A，工作区间 2.5 V ~ 4.2 V）；
- **环境**：宽温区覆盖（-20 °C, -10 °C, 0 °C, 10 °C, 25 °C, 40 °C）；
- **数据内容**：高频电压、电流、温度和安时积分真实 SOC，主要包含动态行车工况，**不包含任何周期性 RPT 测试**；
- **处理策略**：解压保留原始 `raw/` 目录结构，作为宽温区（如 -20 °C 极低温）电热特性验证与动态工况泛化测试参考，不生成全生命周期清洗产物。

---

### 5.2 电芯基准参数规范与加载接口 (Base Cell Parameter Architecture & Schema)

> [!NOTE]
> **规范性原则说明 (Decoupling Policy)**:
> 1. 本文档 `data/AGENTS.md` 专职阐述数据前处理与管理规范，**不作为具体参数代码的存储载体**；
> 2. 所有电芯的几何尺寸、物理常数、正负极 OCP 函数以及 11 个待标定本征传输参数，全部在项目配置目录 [`configs/cell_specs/`](file:///home/zxsun/BetaBattery/configs/cell_specs/) 中独立模块化定义：
>    - LG_MJ1 参数集：[`configs/cell_specs/lg_mj1_spec.py`](file:///home/zxsun/BetaBattery/configs/cell_specs/lg_mj1_spec.py)
>    - LG_HG2 参数集：[`configs/cell_specs/lg_hg2_spec.py`](file:///home/zxsun/BetaBattery/configs/cell_specs/lg_hg2_spec.py)
>    - 统一模块入口：[`configs/cell_specs/__init__.py`](file:///home/zxsun/BetaBattery/configs/cell_specs/__init__.py)

#### 5.2.1 11 维本征电化学传输参数架构 (11 Intrinsic Parameters)

Stage 0 新鲜电芯（Base Cell）必须预先定义并固化 11 个本征传输参数的物理搜索边界：

| 参数名称 | 物理意义 | 单位 | 缩放方式 (`PARAMS_LOG_FLAG`) | 默认搜索下界 | 默认搜索上界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `D_s_n` | 负极固相扩散系数 | $\text{m}^2/\text{s}$ | 对数 ($\log_{10}$) | $10^{-16}$ | $10^{-10}$ |
| `D_s_p` | 正极固相扩散系数 | $\text{m}^2/\text{s}$ | 对数 ($\log_{10}$) | $10^{-16}$ | $10^{-10}$ |
| `k_n` | 负极反应动力学常数 | $(\text{A}/\text{m}^2)(\text{mol}/\text{m}^3)^{-1.5}$ | 对数 ($\log_{10}$) | $10^{-8}$ | $10^{-2}$ |
| `k_p` | 正极反应动力学常数 | $(\text{A}/\text{m}^2)(\text{mol}/\text{m}^3)^{-1.5}$ | 对数 ($\log_{10}$) | $10^{-8}$ | $10^{-2}$ |
| `D_e` | 电解液扩散率乘子 | 无量纲 | 线性 | $0.3$ | $6.0$ |
| `sigma_e` | 电解液电导率乘子 | $\text{S}/\text{m}$ | 线性 | $0.3$ | $2.8$ |
| `R_f` | 初始电极表面膜阻抗 | $\Omega\cdot\text{m}^2$ | 对数 ($\log_{10}$) | $10^{-5}$ | $10^{-1}$ |
| `eps_s_n` | 负极活性物质体积分数 | 无量纲 | 线性 | $0.4$ | $0.9$ |
| `eps_s_p` | 正极活性物质体积分数 | 无量纲 | 线性 | $0.4$ | $0.9$ |
| `theta_n_init` | 负极初始嵌锂化学计量比 | 无量纲 | 线性 | $\theta_{n,\min}$ | $\theta_{n,\min} + 0.4$ |
| `theta_p_init` | 正极初始嵌锂化学计量比 | 无量纲 | 线性 | $\theta_{p,\max} - 0.4$ | $\theta_{p,\max}$ |

#### 5.2.2 PyBaMM 参数装载实例占位符 (Instantiation Placeholder)

在物理仿真器（`src/degradation/simulator.py`）或贝叶斯参数标定流程（`src/calibration/`）中，通过统一模块接口调用电芯参数：

```python
import pybamm
from configs.cell_specs import (
    get_base_params_mj1,
    get_base_params_hg2,
    PARAMS_LOG_MJ1,
    PARAMS_LOG_FLAG_MJ1,
)

# 1. 获取新鲜电芯基准参数字典 (可传入已标定的 11 维参数数组 params)
#    若 params=None，则使用工程默认的标称新鲜态参数
mj1_param_dict = get_base_params_mj1(params=None)

# 2. 注入 PyBaMM ParameterValues 对象
parameter_values = pybamm.ParameterValues(mj1_param_dict)

# 3. 在 Stage 0 Base Cell 基础之上，叠加 OKane2023 宏观衰退机理
#    parameter_values.update({...}, check_already_exists=False)
```

---

## 6. 公开电池老化数据集审计与全景对比归档 (Public Battery Aging Dataset Audit Archive)

*原文档归档：基于 2026-06-25 针对学术界 14 项公开放电与寿命衰退数据集的系统性电化学机理适用性调研与审计。*

### 6.1 核心审计结论与材料体系适用性
1. **Gr-SiOx || NMC811 体系**：具有丰富周期性 RPT 诊断测试的公开数据集较充裕，以 Imperial/Faraday 与 Stanford SECL 的 LG M50T 系列为代表；
2. **纯石墨 || NMC811 体系**：公开文献中纯石墨与明确指定 NMC811 组分的深度老化且完全开源原始通道数据（Raw MPR/MPT）较为稀缺，多数标为通用 NMC 或采用不同电池形态；
3. **数字孪生标定结论**：对于 AlphaLIB 的高保真数字孪生底座，采用 LG M50T (21700) 与 LG MJ1 (18650) 配合文献固化参数可构建高质量的贝叶斯退化参数反演与强化学习快充控制验证。

### 6.2 14 项公开电池老化数据集全景对比

| 数据集名称 | 材料体系 (负极/正极) | 纯石墨负极? | NMC811 正极? | 含周期性 RPT? | RPT 核心诊断内容 | 阻抗/脉冲诊断类型 | 原始数据公开度 | 循环老化实验协议 | 环境温度 | 样本规模 | AlphaLIB 适配度判定 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Stanford SECL LG M50T** | Graphite-SiOx / NMC | 否 | 是 (M50T) | 是 | C/20 低倍率放电容量标定 (每 25/50 圈) | HPPC 与多 SOC (20/50/80%) EIS | 是 (OSF xlsx/mat) | CC-CV 充电 (C/4~3C) / UDDS 动态放电 (80%~20% SOC) | 23 °C | 10 cells | 极高 (Gr-SiOx/NMC811) |
| **Imperial/Faraday LG M50T** | Graphite-SiOx / NMC811 | 否 | 是 | 是 | BoL 与定期 RPT；C/10 放电容量、C/2 容量、25 脉冲 GITT；提供 LLI, LAM 导出量 | GITT 脉冲阻抗 | 是 (Zenodo raw mpr/mpt/csv) | 0.3C 充电 / 1C 放电；窗口：0-30%, 70-85%, 85-100%, 0-100% 及行车动态 | 10, 25, 40 °C | 40 cells | **金标匹配 (基准标定首选)** |
| **Stanford SECL 梯次 M50T** | 退役 Graphite-SiOx / NMC | 否 | 是 (M50T) | 是 | 容量标定与脉冲测试，部分包含 EIS | 脉冲阻抗与多电压 EIS (4.00, 3.63, 3.26 V) | 是 (OSF) | 住宅/商业电网储能合成工况，含梯次日历存储 | 20, 35 °C 循环；室温存储 | 6 cells | 适用于第二生命诊断，参数基线未知 |
| **Stanford/Onori NMC/Graphite** | Graphite / NMC | 是 | 未明确 811 | 是 | 周期性容量标定 | 0%, 25%, 50%, 75%, 100% SOC 下 25°C EIS | 是 (OSF) | 日历老化与循环老化，变截止电压与双充放倍率 | 0, 25, 40 °C 老化；25 °C RPT | 22 cells | 阻抗建模极优，但老化仅 90 天 |
| **UConn-ILCC NMC/Gr** | Panasonic UR18650AA NMC/Gr | 是 | 否 (常规 NMC) | 是 | 周期性 RPT 容量测量 | 100s 1C 恒流脉冲 (10%~90% SOC) | 是 (原始 zip) | 11 种循环工况至 65% 容量；每 3.5 天或 100 圈执行 RPT | 室温 (~22 °C) | 44 cells | 纯石墨/NMC 强基准，但非 811 |
| **ISU-ILCC NMC/Gr** | 502030 软包 NMC/Gr | 是 | 否 (常规 NMC) | 是 | 定期低倍率全充放 RPT | 无深入 EIS/HPPC | 是 (Figshare raw) | 63 种老化条件，涵盖不同充放倍率与 DOD | 30 °C | 238+ cells | 寿命预测极优，微观标定信息弱 |
| **INL/ANL NMC 系列** | 单层软包 NMC532, 811/Gr | 是 | 部分是 | 是 | C/20 充放电用于 dQ/dV 与衰退模式 | 侧重周期间特征，非公开 EIS/HPPC | 限制 (需邮件申请) | 5 种充电倍率，两种正极体系与面容量 | 未全量公开 | 44 cells | 纯石墨/811 关键机理，开源度受限 |
| **CALCE Battery Data** | 多体系 (圆柱/软包 NMC, LCO, LFP) | 部分是 | 未明确 811 | 部分 | OCV、容量、存储特性 | 存储数据含阻抗，动态曲线丰富 | 是 (CALCE 开放) | 连续充放、动态行车工况 (DST, FUDS, US06) | -40 ~ 50 °C | 多子集 | 通用电热验证与动态工况测试 |
| **Oxford Degradation 1** | Kokam SLPB533459H4 软包 | 未详/偏石墨 | 否 (LCO/NMC) | 是 | 每 100 圈执行特征诊断 (RPT) | 无全量 EIS 强调 | 是 (Oxford ORA) | CCCV 充电后接 Artemis 城市动态放电 | 40 °C | 8 cells | 算法基准优秀，体系偏离 |
| **Oxford Path-Dependence** | 18650 NCA / Graphite | 是 | 否 (NCA) | 是 | 包含定期参考性能测试 (RPT) | 包含 EIS 测量 | 是 (Oxford ORA) | 4 组电芯交叉日历与循环老化 (C/2, C/4) | 未详 | 12 cells | 路径依赖特性强，非 NMC |
| **NASA Ames PCoE** | 18650 Li-ion | 未详 | 否 | 部分 | 连续充放至 EOL，记录容量衰退 | 包含电化学阻抗谱 (EIS) 监测 | 需老旧镜像 | 变负载循环至 30% 衰退 | 多温区 | 多组 | 经典 RUL 基准，机理参数弱 |
| **Severson MIT-Stanford** | A123 APR18650M1A LFP/Gr | 是 | 否 (LFP) | 否 | 无正式低倍率 RPT，仅周期间放电量 | 无 EIS/HPPC | 是 (公开) | 快充策略寻优，恒定放电；寿命 150~2300 圈 | 30 °C | 124 cells | 机器学习寿命预测基准，无微观机理 |
| **UConn-ISU LFP/Gr** | APR18650M1B LFP/Gr | 是 | 否 (LFP) | 是 | 包含周期性 RPT 容量测量 | 三种 SOC 下多次 100s 恒流脉冲 | 是 (公开 zip) | 11 种工况至 80% 终止；每 3.5 天或 100 圈 RPT | 室温 | 64 cells | 脉冲结构优良，但化学体系为 LFP |
| **SNL 商业 18650 系列** | 商业 18650 (NCA, NMC, LFP) | 大部是 | 未详 | 部分 | 老化前后 3 圈 0.5C 全充放容量核验 | 阻抗非核心公开指标 | 是 (BatteryArchive) | 宽温区、变 DOD、变放电倍率至 80% 容量 | 变温 | 大批量 | 宏观统计验证辅助基准 |

### 6.3 针对当前科研问题的公开数据优先级排序
1. **针对 Gr-SiOx / NMC811 路线（AlphaLIB 主选路线）**：
   - 首选：Imperial/Faraday LG M50T 综合循环数据集（微观退化模式与多温区 RPT 最丰富）；
   - 次选：Stanford SECL LG M50T 真实驾驶数据集；
   - 补充：LG MJ1 (18650 NMC811/Gr-SiOx) 81 电芯高镍/硅碳弛豫数据集。
2. **针对纯石墨 / NMC 路线**：
   - 首选：Stanford/Onori NMC/Graphite 多 SOC EIS 数据集；
   - 次选：UConn-ILCC NMC/Gr 44 电池脉冲数据集；
   - 备选：ISU-ILCC 238 电池大样本集。

### 6.4 标定级自建数据集设计最低规范建议
若需针对纯石墨 || NMC811 建立完全可控的 PyBaMM 高精度数字孪生标定集，必须满足以下最低实验准则：
- **体系一致性**：高纯石墨负极与 NMC811 正极，出厂前具备完整的面容量与涂覆厚度参数；
- **样本重复性**：每种老化工况至少设置 3~5 颗平行电芯；
- **老化工况覆盖**：涵盖 3~5 种关键应力条件（跨越 SOC 窗口、充电倍率、放电倍率及温区）；
- **RPT 周期固定**：严格按照安时通量或循环圈数间隔触发（如每 50/100 圈），避免按随机日历时间；
- **RPT 诊断套餐**：必须包含低倍率容量标定（C/20 或 C/10）、多 SOC 阶跃脉冲（HPPC/GITT）及微分容量特征（$\text{d}Q/\text{d}V$）；
- **全通道原始数据落盘**：以固定时间步长保存完整 Time, Current, Voltage, Temperature, Step Index。

### 6.5 关键数据源与文献追溯
- PyBaMM 官方参数集：`Chen2020`, `OKane2022`, `Chen2020_composite`；
- Stanford SECL LG M50T: *Data in Brief* (2022), DOI: [10.1016/j.dib.2022.108003](https://doi.org/10.1016/j.dib.2022.108003)；
- Imperial/Faraday LG M50T: Zenodo Dataset, DOI: [10.5281/zenodo.10637534](https://doi.org/10.5281/zenodo.10637534)；
- Stanford SECL 梯次 M50T: *Data in Brief* (2024), DOI: [10.1016/j.dib.2024.110825](https://doi.org/10.1016/j.dib.2024.110825)；
- Stanford/Onori NMC/Gr EIS: *Data in Brief* (2026), DOI: [10.1016/j.dib.2026.111452](https://doi.org/10.1016/j.dib.2026.111452)；
- UConn-ILCC NMC/Gr: UConn REIL Datasets, DOI: [10.15760/reil_datasets/2](https://digitalcommons.lib.uconn.edu/reil_datasets/2/)；
- Pouches 高通量软包数据集: Zenodo, DOI: [10.5281/zenodo.17654407](https://doi.org/10.5281/zenodo.17654407)。

---

## 7. 特殊工况代号与典型数据集架构归档 (Special Operating Conditions & Dataset Architecture Archive)

*原文档归档：定义 `./data/` 下特殊运行工况命名缩写、物理内涵及以 LG_M50T 为代表的五大实验退化敏感度映射。*

### 7.1 特殊运行工况分类与命名规范
文件夹命名标准化规范：
- **常规老化循环**：`{Temperature}T_{DischargeRate}C`（例如 `25T_1C`, `45T_2C`）；
- **特殊测试工况**：`{Temperature}T_{SpecialCondition}`（例如 `25T_DST`, `45T_FC`）。

#### 核心特殊工况目录
1. **DST (Dynamic Stress Test, 动态应力测试)**：
   - **机理描述**：基于美国联邦城市行车规范（FUDS）的高动态、宽倍率充放电脉冲轮廓；
   - **物理用途**：激发并评估电芯机械力学损伤（电极裂纹扩展）与瞬态局部热效应；
   - **目录示例**：`25T_DST`（25 °C 环境下的 DST 动态应力循环）。
2. **FC (Fast Charging, 析锂诱发快充)**：
   - **机理描述**：高倍率快充（如 3C 或多段阶梯充电 4C $\to$ 3C $\to$ 1C）配合低倍率放电（0.5C）；
   - **物理用途**：定向诱发负极固液界面析锂（Lithium Plating），用于标定析锂反应速率常数 `plating_rate_constant`；
   - **目录示例**：`45T_FC`（45 °C 高温快充加速循环）。
3. **HPPC (Hybrid Pulse Power Characterization, 混合脉冲功率特性)**：
   - **机理描述**：在多个指定 SOC 阶跃点施加短时充放电恒流脉冲；
   - **物理用途**：提取开路电压（OCV）、欧姆直流内阻（DCIR）及电荷转移反应动力学特征；
   - **目录示例**：`15T_HPPC`（15 °C 下的混合脉冲特性测试）。

### 7.2 典型数据集结构与机理映射规范 (以 LG_M50T 为典范)

在 LG_M50T 数据集体系中，实验根据退化机理被划分为五个核心子实验（`Expt1` ~ `Expt5`），其与 OKane2023 退化模型的参数敏感性及在强化学习/标定管线中的定位如下：

| 实验代号 | 实验名称与工况 | 核心物理应力区间 | 最敏感的 OKane2023 标定参数 | 额外敏感但暂未显式反演的机理 | 在 AlphaLIB 中的推荐角色 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Expt1_Si`** | 负极硅基退化实验 | 0% ~ 30% 低 SOC 循环 | `negative_lam_rate`<br>`negative_critical_stress`<br>`sei_lithium_diffusivity` | 硅相选择性脱落 (LAM NE_Si)、新生裂纹面 SEI 二次生长、电极体积膨胀滞后 | **序贯标定首选**：追踪负极机械应力损伤参数沿 Checkpoint 的时序漂移 |
| **`Expt2_C`** | 石墨基准退化实验 | 70% ~ 85% 中高 SOC 循环 | `negative_lam_rate`<br>`sei_lithium_diffusivity` | 石墨相基准活性物质损失、常规 SEI 膜热力学增厚、电解液消耗 | **静态标定首选**：拟合基准无硅干扰的阳极老化参数与 SEI 溶剂扩散率 |
| **`Expt3_Cathode_Plating`** | 正极退化与低温析锂 | 85% ~ 100% 高 SOC 循环 | `plating_rate_constant`<br>`positive_lam_rate`<br>`sei_lithium_diffusivity` | 可逆/不可逆死锂转化、正极微观相变与表面重构、高电位电解液氧化 | **静态标定首选**：定向标定析锂动力学常数与正极脱落常数；兼作析锂压力测试集 |
| **`Expt4_DriveCycle`** | 动态行车工况循环 | EV 真实动态工况 (Control) | 混合参数响应 (无单一主导参数) | 瞬态温升响应、倍率极化过电位、非稳态死锂重吸收与应力松弛 | **域外泛化验证集**：检验标定模型在非稳态动态驾驶下的跨工况外推能力 |
| **`Expt5_StandardCycle`** | 全量程标准循环实验 | 0% ~ 100% 完整全区间循环 | `sei_lithium_diffusivity`<br>`negative_lam_rate`<br>`positive_lam_rate` | 全区间正负极化学计量比漂移、累计电解液枯竭、全生命周期综合衰退模式 | **系统级闭环验证基准**：检验全寿命综合宏观衰减趋势与真实性 |

### 7.3 清洗规范与脚本输出标准
前处理脚本（如 `process_lg_m50.py`, `process_lg_mj1.py`）标准化清洗产物包含：
- `cleaned/cell_<id>/summary.csv`：包含 `Cycle`, `SOH`, `Resistance` (或 `Resistance_mean`, `Resistance_var`)；
- `cleaned/cell_<id>/traces.csv`：包含 `Time [s]`, `Step_Index`, `Current [A]`, `Voltage [V]`, `Temperature [degC]`。