# AlphaLIB（BetaBattery）

基于 LG INR18650-MJ1 物理建模、模拟式贝叶斯识别与安全快充控制的研究平台。

**当前主线：JOULE LG_MJ1，25°C；当前开发任务：0.1C Q–V SBI。** VITO 退为后线回归与证据库，不搬迁、不覆盖。2026-09-28 用户确认此次切换；[工程合同](AGENTS.md) 是权威来源，旧 Issue #5 的 VITO 主线是历史基线，尚未同步远端。

当前能做的是：读取官方放电 Q–V、构造标准观测、诊断 11D DFN forward。还没有训练完成的新 SBI、Joule 11D posterior 或 7D 退化 posterior。现有老化曲线从名义 100 圈开始，识别目标是 **RPT 当前有效参数/准平衡等效初始状态**，不是已有真实 BOL 曲线的识别成果。

## 1. 数据与证据边界

主数据入口是 [data/LG_MJ1](data/LG_MJ1/AGENTS.md)。来源为 [Joule 论文](https://doi.org/10.1016/j.joule.2026.102343)、[Mendeley 数据](https://doi.org/10.17632/p5vbbytz3x.1)与[官方软件/放电分卷](https://doi.org/10.5281/zenodo.17844207)。

- 81 颗 MJ1、25°C、500 圈；首 100 圈为 D，后四段按 M/D/H 组合改变名义充电条件。RPT 名义间隔 100 圈。
- 已验证 discharge 包 405 条 Q–V（81×5），没有 fresh/F 完整放电 Q–V。四条缺起点/复位曲线保留报告但不编码；三条 retention 差异保留质量备注；401 条标准观测已生成。
- Q–V 只有容量、电压，没有完整时间、电流或可靠 CC/CV 切段字段。retention 是逐圈总容量，松弛表只有局部时间，不构成连续 ageing 工况。
- 所有数据适配与评价标记为 `Joule-adapted`；不再把已参与开发的同一数据称为外部盲验证。后续训练/验证/测试需独立切分，不能随机拆同一电芯 RPT 后声称跨电芯泛化。
- 现有 LG_MJ1 历史 cleaned 文件包含合成时钟/规则电流/估算 throughput，且部分松弛尾段截断；保留原样，不作为当前标准 SBI 或真实长期时钟入口。

VITO 后线保留十颗 25°C 电芯、142 个源程序段、133 个容量/SOH、128 个 R、29 条已审阅 DVA 三元组，113 段诊断为空。见 [VITO 局部规范](data/VITO_MJ1/AGENTS.md)和[清洗 milestone](data/VITO_MJ1/MILESTONE.md)。旧 1C pickle、raw-flow 中心和 BOL 对比继续保留，不替换、不移植成 Joule 结果；不同来源同编号不是同一电芯。

## 2. 当前路线与实施状态

当前路线是：官方 Q–V → 标准观测 → 联合物理 prior/初始状态 → 0.1C DFN 模拟集 → 新 SNPE/NSF → RPT 11D posterior → 独立 posterior predictive。11D 识别与 7D ageing 标定分开；后者还需要合格观测、工况及状态续接证据。

| 功能 | 当前状态 | 入口/证据 |
| --- | --- | --- |
| 官方源身份、哈希与异常绑定 | implemented | sbi_0p1c_intake；405 条记录 |
| 完整 CC-CV Q–V 100×2 编码 | implemented | sbi_0p1c_observation/preparation；401 条编码 |
| 作者 11D box 的 DFN 诊断 | experimental，预算已结束 | sbi_0p1c_dfn_pilot；作业 37206 |
| 联合物理 prior、准平衡状态合同 | defined_not_implemented | AGENTS §3；当前采样器仍是作者独立 box |
| 新 SBI 模拟集/训练器/权重/posterior | planned | 不自动启动 50,000 模拟 |
| Joule 五通道 masked 观测与 7D posterior | planned | R 定义、reference、共享/分层结构待确认 |
| 全寿命工厂、21D 代理、safe SAC/RUL/六策略裁判 | 目标合同，未完成 Joule 验证 | AGENTS §5 与局部模块规范 |
| VITO 清洗/1C raw-flow/BOL/稀疏 loss；旧体系代码 | legacy 后线 | 显式回归，不作为 Joule 默认 |

37206 在 c8 运行 39 分 53 秒：64 个原始候选，60 数值完成、4 初始最大电压事件失败；未补抽、未训练。47 个候选有体积分数组合警告，24 个完成结果带载起始电压>4.2 V；sample 48 还有 CV 起始电流方向异常。数值完成不是物理 prior 验收。见 [SBI_0.1C 索引](results/SBI_0.1C/README.md)和[试算验收](results/SBI_0.1C/dfn_pilot/37206/acceptance/report.md)。

## 3. 11D 参数、固定 OCP/几何与初始状态

固定模型见 [lg_mj1_spec.py](configs/cell_specs/lg_mj1_spec.py)：本地 Si–graphite/NMC811 OCP；面积 0.076 m²；负/正/隔膜厚度 85/72/15 μm；颗粒半径 7.5/3 μm；孔隙率 0.27/0.36/0.393；最大固相浓度 42102/50975 mol·m⁻³。额定 3.5 Ah、25°C、电压 2.5–4.2 V。几何固定，eps_s 仍是待识别的活性体积分数，不替换 OCP 或借 DVA 修改 eps_s/theta。

| 顺序 | 参数 | 坐标 | 新训练目标范围 |
| --- | --- | --- | --- |
| 1–2 | D_s_n、D_s_p [m²/s] | log10 | 各 [-16,-10] |
| 3–4 | k_n、k_p [(A/m²)(mol/m³)^(-1.5)] | log10 | 各 [-8,-2] |
| 5 | D_e（传输函数倍率） | linear | [0.3,6.0] |
| 6 | sigma_e（传输函数倍率） | linear | [0.3,2.8] |
| 7 | R_f [Ω·m²] | log10 | [-5,-1] |
| 8 | eps_s_n | linear | [0.4,0.73] |
| 9 | eps_s_p | linear | [0.4,0.64] |
| 10 | theta_n_init | linear proposal | [0.473,0.873] |
| 11 | theta_p_init | linear proposal | [0,0.3755] |

新物理 prior 是作者 box 在 `eps_s+eps_e≤1` 及
`2.5≤U_p(theta_p)-U_n(theta_n)≤4.2 V` 上的联合条件化分布。两个 theta 不再独立均匀；不裁剪越界 draw，也不把 theta_p 改成统一的固定下界。没有另加未知粘结剂份额、N/P、锂库存或“OCV必须4.2 V”假设。

`configs/sbi_0p1c.json` 是不可就地改写的 **原作者诊断基线**（eps_s 上界均 0.9），绑定已完成试算哈希；上述新联合 prior 尚未实现。下一次开发先实现联合采样/状态验证并测试，再登记新运行配置，不重写历史报告。旧 1C 模型内部 theta_p 下界约 0.193 仍保持原样。

初始状态采用准平衡等效定义：两极固相浓度均匀为 c_s,max×theta，电解液均匀 1200 mol·m⁻³，温度 298.15 K；电势由 DFN 求解。theta 描述本次 RPT 放电起点，不强制 SOC=100%、不调用 initial_soc 重设、不模拟没有证据的充电/静置准备。带载起始电压与 solver success 单独报告，不静默改成 prior 的筛选标准。

## 4. 标准观测与 DFN 协议

完整 CC-CV 观测为 100×2 float32：

`x=[Q_Ah/3.5,(V_V-2.5)/1.7]`

在源容量 0→末端均匀取点，线性插值 V，保留容量尺度，网络展平 200D。实验不加噪声、不裁剪电压、不按曲线自身末端容量归一化、不伪造时间。该输入不同于旧 1C 的 100D 时间—电压压缩输入，不能送给旧权重。

名义 forward 为 0.35 A CC 放电至 2.5 V，随后 2.5 V CV 至 0.175 A。当前诊断使用 Casadi safe、1e-3 容差、20/10/20/20/20 网格及 constant SEI；失败曲线不以固定低电压回填，未到命名 event 不算完成。模拟协议来自论文，不冒充测得 I/Step。

轻量入口（项目根目录、pp 环境；目标已存在则拒绝覆盖）：

```bash
PYTHONPATH=src:. python scripts/sbi_0p1c.py register
PYTHONPATH=src:. python scripts/sbi_0p1c.py prepare
PYTHONPATH=src:. python -m pytest tests/test_sbi_0p1c_intake.py tests/test_sbi_0p1c_observation.py tests/test_sbi_0p1c_preparation.py tests/test_sbi_0p1c_dfn_pilot.py -q
```

结果根固定为用户指定的 `results/SBI_0.1C/`；--data-root/--config/--output-dir/--source-audit-root/--extracted-root 可显式选择。DFN 必须经 CPUcompute Slurm，历史脚本/配置用于追溯，不是再次执行授权。

当前可移植性债务：CLI 仍核验 scratch 中的作者源脚本，并由本机 verification 读取解包根；pilot CLI 还要求旧 VITO 模型作为保护哈希检查。这些不是新主线的科学依赖，应在后续入口收束时解除并补回归；此检查点没有声称 clean clone 即可运行或已完成训练。

## 5. 7D 退化 prior 保持不变

五耦合机理来自 [Li et al., Nature Communications (2025)](https://doi.org/10.1038/s41467-025-57968-3)及[官方 Zenodo](https://doi.org/10.5281/zenodo.14995785)：SEI、干涸、析锂/剥离/死锂、LAM、开裂及裂纹面 SEI。

[7D informative prior 配置](configs/mj1_li2025_7d_informative_prior.json)在 log10 坐标取有限支撑三角分布，Table-3 best-fit 为众数，原 LHS 扫描范围为端点：

| 参数 | log10 范围 | log10 众数 |
| --- | --- | ---: |
| SEI lithium interstitial diffusivity [m²/s] | [-20,-17] | -18.008423 |
| SEI partial molar volume [m³/mol] | [-4.522879,-3.920819] | -4.282255 |
| dead-lithium decay [s⁻¹] | [-7.60206,-5.60206] | -7 |
| plating rate [m/s] | [-10.60206,-8.60206] | -10 |
| positive LAM [s⁻¹] | [-18,-8] | -17.525828 |
| negative LAM [s⁻¹] | [-18,-8] | -8.546775 |
| negative cracking kcr（源参数律） | [-25,-20] | -24.276558 |

LAM 对齐 PyBaMM proportional-term [s-1]；kcr 采用显式温度函数。25°C 冻结温度活化能，不更换 7D 顺序/参数律。本轮没有改 prior 数值或运行 ageing 反演。

Joule 后续目标观测仍为 [SOH,R,LLI,LAM_NE,LAM_PE]，缺测逐通道 mask；缺 LLI/LAM 不补零、不插值、不从 VITO 转移。Joule 10 s、2C、SOC 分组脉冲须建立独立 R 定义，不能直接复用 VITO 30 s 电阻摘要。81 颗共享还是分层 7D、各通道 reference 与 loss 需结合真实观测另行确认。

名义 M/D/H 可用于明确假设的机制研究，但公开数据不足以精确重放连续 ageing/RPT 历史；11D 有效参数的变化也不自动等于 7D 动力学辨识。在状态续接与工况核验前，不发布完整物理寿命 posterior。

## 6. 后续系统设计，不以目录存在宣称完成

Stage B–F 保留以下目标：9D P2D、10D belief+独立9D std、4D MSCC、6D privileged、21D Deep Ensemble、99%联合安全约束、动作条件化 RUL、六策略 P2D 裁判。控制协议的 80% 后 CV/90% 或 0.175 A 截止与 Joule 数据采集协议分开。

旧 VITO 六工况、6000 主干/120000 分叉不自动搬成 Joule 数据工厂；新分层/规模待确认。500 圈结束不是默认 EOL，N_ref、奖励/不确定度尺度及 τ_max 不能借用 VITO。各模块当前是否满足这些合同需独立验收，详见 [AGENTS §5](AGENTS.md#5-后续-stage-bf-目标合同尚非-joule-完成结果)。

最近的推进顺序：

1. 实现已确认的联合物理 prior 与准平衡状态验证，保留作者基线对照。
2. 经用户确认小批预算做新 prior forward/灵敏度诊断，不重跑 37206。
3. 确认可辨识性、观测误差模型和隔离切分后，批准模拟/训练预算，训练专用 SNPE/NSF。
4. 做独立模拟覆盖与真实 Q–V posterior predictive，再进入 Joule 诊断/7D ageing 设计。

## 7. 仓库治理与检查点规则

目录分类之外，必须维护命名和功能生命周期：

- 新 Python/JSON/脚本用 ASCII lower_snake_case；一般 Joule 入口 joule_mj1_<purpose>，0.1C 路线 sbi_0p1c_<purpose>，测试 test_<module>.py。官方源名、历史稳定名和 results/SBI_0.1C 是保留例外，不批量改名。
- 先复用唯一入口，避免 new/final/test2/tmp/v2 副本、重复封装、空实现和过度设计。版本进 Git/metadata，运行以 job/UTC ID 区分。
- tests 是唯一测试根；每个模块明确 implemented/experimental/defined_not_implemented/planned/legacy。一次性审查代码不能不断升级成长期入口，旧体系测试不代表 Joule 已验证。
- 每轮收尾核查本轮 scripts/tests/results/scratch 的用途、状态、依赖、体量与保留/归档/删除决定；及时清理无依赖临时副本，保留必要科学证据与失败原因。
- 历史大目录清理先列清单再确认，优先可恢复归档；不删 raw、未知用户改动或整根 results/scratch。当前 scratch 仍有运行依赖，修复前不能删。旧约19 GB VITO归档不属本轮清理。
- data 只放实验源/清洗，results 放模型/报告，scratch 放临时，docs 只放文献；计划在 Issue 或 .superpowers，不能放 docs。
- Git 仅显式提交相关源/配置/测试与小型来源、验收证据；raw、环境、日志、大数组和 scratch 不提交。不要整目录 force-add results。

HPC：耗时 DFN/训练仅在 Slurm；CPUcompute/GPUcompute，pp 与 PYTHONPATH=src:.；提交前检查模块/节点/空间。禁止 rtk proxy 前缀，不自动重新消耗已结束预算。完整规范见 [AGENTS §7](AGENTS.md#7-开发路径与-hpc-执行)。
