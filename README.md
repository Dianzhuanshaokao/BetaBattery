# AlphaLIB（BetaBattery）

基于 LG INR18650-MJ1 物理建模、模拟式贝叶斯识别与安全快充控制的研究平台。

**当前主线：JOULE LG_MJ1，25°C；当前开发任务：0.1C Q–V SBI。** VITO 退为后线回归与证据库，不搬迁、不覆盖。2026-09-28 用户确认此次切换；[工程合同](AGENTS.md) 是权威来源，[Issue #5](https://github.com/Dianzhuanshaokao/BetaBattery/issues/5) 已同步 Stage A–F 主线与实施里程碑，旧 VITO 解锁顺序保留为历史基线。

当前能做的是：读取官方放电 Q–V、构造标准观测、抽取联合物理 prior、映射准平衡初态，并运行11D DFN诊断。新prior的32候选已完成真实forward及数值/基础诊断验收，实测适用性和可辨识性仍待验证；50,000次论文规模模拟已执行并合并为冻结训练集（49,748成功/252前向失败，train 44,773/validation 4,975），200D→11D SNPE/NSF 训练器已交付审阅、于 2026-10-13 经用户签署批准，并由用户以**作业 38056** 执行了登记配方（200 epoch，约 23.6 分钟），全量 posterior 评估以**作业 38073** 完成并发布（逐维数值与方向判读见 `results/SBI_0.1C/README.md` 与 Issue [#10](https://github.com/Dianzhuanshaokao/BetaBattery/issues/10)）。随后**作业 38078** 第一次把闭环合上：取 development 切分的 cell 1 第 100 圈**实测** RPT 曲线反演 11D，再解 3 次 DFN 正向叠加比较（全 Q RMS 33.1–46.1 mV，都走到命名终止）。**这仍不是模型适用性、11D 可辨识性或 7D 退化 posterior 的证据**，`scientific_acceptance` 不存在；真实 RPT 没有 11D 真值，重合度无法区分"参数正确"与"恰好复现这一条曲线"。现有老化曲线从名义 100 圈开始，识别目标是 **RPT 当前有效参数/准平衡等效初始状态**，不是已有真实 BOL 曲线的识别成果。

## 1. 数据与证据边界

主数据入口是 [data/LG_MJ1](data/LG_MJ1/AGENTS.md)。来源为 [Joule 论文](https://doi.org/10.1016/j.joule.2026.102343)、[Mendeley 数据](https://doi.org/10.17632/p5vbbytz3x.1)与[官方软件/放电分卷](https://doi.org/10.5281/zenodo.17844207)。

- 81 颗 MJ1、25°C、500 圈；首 100 圈为 D，后四段按 M/D/H 组合改变名义充电条件。RPT 名义间隔 100 圈。
- 已验证 discharge 包 405 条 Q–V（81×5），没有 fresh/F 完整放电 Q–V。四条缺起点/复位曲线保留报告但不编码；三条 retention 差异保留质量备注；401 条标准观测已生成。
- Q–V 只有容量、电压，没有完整时间、电流或可靠 CC/CV 切段字段。retention 是逐圈总容量，松弛表只有局部时间，不构成连续 ageing 工况。
- 所有数据适配与评价标记为 `Joule-adapted`；不再把已参与开发的同一数据称为外部盲验证。真实评价已按[整电芯57/12/12](configs/sbi_0p1c_real_split.json)划分开发/验证/测试，同一电芯全部RPT同组；真实曲线不是有11D参数标签的NSF训练对。
- 现有 LG_MJ1 历史 cleaned 文件包含合成时钟/规则电流/估算 throughput，且部分松弛尾段截断；保留原样，不作为当前标准 SBI 或真实长期时钟入口。

VITO 后线保留十颗 25°C 电芯、142 个源程序段、133 个容量/SOH、128 个 R、29 条已审阅 DVA 三元组，113 段诊断为空。见 [VITO 局部规范](data/VITO_MJ1/AGENTS.md)和[清洗 milestone](data/VITO_MJ1/MILESTONE.md)。旧 1C pickle、raw-flow 中心和 BOL 对比的**数据与结果**继续保留，不替换、不移植成 Joule 结果；不同来源同编号不是同一电芯。

**2026-10-13 退役（前 Joule 实现）**：删除的是**测试与两条已死生产线**。判据是依赖审计（消费者集合 ⊆ 删除集合）+ 归属判定；测试全绿 ⇒ "过期"不等于"失败"。最终删除 162 个受跟踪文件 + 2 个未跟踪的虚构 CSV：MJ1 旧辨识线与 VITO 摄取线（`src/calibration/mj1_*.py`、`sbi_engine.py`、`vito_observation.py`、`src/data_ingestion/` 的 8 个 `vito_*.py`）及其 scripts/slurm；旧闭环线；`src/evaluation/`；以及 67 个 `tests/*`、`tests/conftest.py`、`tests/fixtures/vito_mini/`。**已恢复并保留**：`src/{degradation,rl,control,lifecycle,twin,transition_model,rul_prediction}/` 与 `src/data_ingestion/mj1_ocp_source_audit.py`、`scripts/plot_rl_training_curves.py`——按用户判定它们是 Stage B–F 尚未实现的开发脚手架，入口保留（`src/rl` 与 `src/degradation` 及其 21 个传递依赖先删后按用户指示整组回滚，共 47 个文件，全部 import 成功）。`src/` 现含 `calibration/`（16 个 `sbi_0p1c_*.py`）与上述 8 个包。本轮退役没有改动数据、raw、results 或 configs；本 PR 前置的独立配置清理另删除 3 个 JSON 配置和 2 个非主线 cell spec，见 [`configs/AGENTS.md` §3.4](configs/AGENTS.md#34-2026-10-13)。逐组清单、断链登记与恢复命令见 [AGENTS §6.4](AGENTS.md#64-2026-10-13-前-joule-实现的退役登记)。

## 2. 当前路线与实施状态

当前路线是：官方 Q–V → 标准观测 → 联合物理 prior/初始状态 → 0.1C DFN 模拟集 → 新 SNPE/NSF → RPT 11D posterior → 独立 posterior predictive。11D 识别与 7D ageing 标定分开；后者还需要合格观测、工况及状态续接证据。

| 功能 | 当前状态 | 入口/证据 |
| --- | --- | --- |
| 官方源身份、哈希与异常绑定 | implemented | sbi_0p1c_intake；405 条记录 |
| 完整 CC-CV Q–V 100×2 编码 | implemented | sbi_0p1c_observation/preparation；401 条编码 |
| 作者 11D box 的 DFN 诊断 | experimental，预算已结束 | sbi_0p1c_dfn_pilot；作业 37206 |
| 联合物理 prior v1、准平衡参数映射/静态检查 | implemented | sbi_0p1c_prior/initial_state；独立版本配置；37226有小批初始化数值证据 |
| 新prior的32候选 DFN诊断 | experimental，预算已结束 | 37226，32/32数值完成；无几何/起始过压/采样反向；实测经验包络32.7% |
| 实测差距/库存必要域/已有样本关联 | implemented（描述性诊断） | sbi_0p1c_diagnostics；401×32比较；真正局部/全域灵敏度待设计和新预算确认 |
| 准静态骨架候选区域探索 | implemented（数学近似诊断） | sbi_0p1c_region_exploration；20,000数学draw/seed12；12点DFN已验证，可辨识性未完成 |
| 骨架候选的12点完整DFN控制验证 | experimental，预算已结束 | 37254，CPUcompute/c9，7分50秒，12/12数值完成；起点差距保留，不是IID训练样本 |
| 七维传输边界映射与已有覆盖审查 | implemented（静态/描述性审查） | 28端点映射及模型处理通过；现有范围不变 |
| 七维逐维上下端点DFN验证 | experimental，预算已结束 | 37256，CPUcompute/c9，18分15秒，30/30数值完成；新参数边界/局部导数未确定 |
| 联合来源/起点/骨架与传输审计 | implemented（描述性诊断） | 405源核验/401重编码一致；26非支配骨架，prior/观测不变 |
| 骨架×膜电阻联合DFN验证 | experimental，预算已结束 | 37261，CPUcompute/c9，19分12秒，45/45新点完成+7引用；全Q RMS18.04/21.80/31.81mV，起点/主体折衷保留 |
| 源起点/RPT准备及观测误差 | 来源审查implemented；误差建模optional_future_study | Methods/S13/官方代码回源；Q=0事件与实际噪声尺度未定，误差合同不再是训练前置条件 |
| 无作者 scratch/旧权重的显式路径 CLI | implemented | sbi_0p1c.py prior/register/prepare/explore/split/prepare-simulations/collect-simulations/train-posterior/evaluate-posterior；隔离checkout测试 |
| 真实电芯57/12/12开发/验证/测试切分 | implemented | sbi_0p1c_split；有效Q–V284/58/59；全部405源记录和4条未编码原因保留；阶段/阶段对覆盖已核验 |
| 正式模拟候选冻结/分片恢复/成功集90/10合并 | implemented，DFN已执行并合并 | sbi_0p1c_simulation；作业37614完成50,000次尝试；成功子集49,748完成/252失败，train 44,773/validation 4,975 已冻结 |
| 200D→11D SNPE/NSF 训练器与验证 | **executed**（2026-10-13，作业 38056，用户提交） | sbi_0p1c_training/dataset/posterior/posterior_eval；签署清单与签署记录见 `.superpowers/specs/sbi_0p1c_trainer.md`（§0）；2-epoch 冒烟在 c3 通过，冒烟产物与其专用配置已于 2026-10-13 退役删除；200-epoch 正式运行 `registered_recipe_reproduced: true`、`wall_time_s=1413.66`，证据见 `results/SBI_0.1C/README.md` |
| 新 SBI 权重与 posterior 抽样 | **experimental**（作业 38056 + 38073） | 全量 posterior 评估（4,975/4,975 点）已发布到 `results/SBI_0.1C/posterior_evaluation/`：泄漏 0.0148（阈 0.05）、`verdict_emitted: false`；逐维数值与 `contraction` 列的方向判读见 Issue #10。**不构成适用性/11D 可辨识性验收**；保留坐标来自成功条件化区域，SBC/覆盖率只读形状 |
| 真实 RPT 曲线 11D 反演 + DFN 正向叠加 | **experimental**（作业 38078，`real_identification`） | cell 1（development，规则选号）第 100 圈实测曲线 → 38056 posterior 1,000 抽样 → posterior 均值 + 2 个分位抽样共 3 次 DFN，全部命名终止；全 Q RMS 33.1/36.7/46.1 mV，起点 −13…−50 mV，膝部模拟高 +60…+184 mV。三坐标在 `log10_D_s_n`/`D_e`/`log10_R_f` 上跨 3.15/2.59/0.51 个数量级而 RMS 只差 13 mV，是弱辨识性的直接复现。**真实曲线无 11D 真值，不构成验收** |
| 全部 RPT 曲线闭环 + 指标汇总 | **executed**（2026-10-13，作业 38121，COMPLETED，`closed_loop`） | 同一闭环扩到**全部 401 条**编码曲线（4 条未编码只留原因）：每条 3 次 DFN 正向（后验均值 + `theta_p_init` 10%/90% 分位抽样）+ 1 次共享参数基线 = 1604 次求解（1598 成功/6 失败，失败不补抽）；协议由登记成员路径前缀推出（405 行零不符）。全 Q RMS 中位：`posterior_mean` **57.4**、`draw_low` **27.0**、`draw_high` **31.3**、基线 **60.4** mV——**后验均值是三者里最差的**，且随圈数单调变差（46.6→62.3 mV）；基线只在 100/200 圈反优于均值。基线是本次运行的派生量，不是新拟合/新先验。分片间几乎无差别（57.3/57.7/57.6）但**不是盲测**（38078 已用过 development 一条）；`verdict_emitted: false`、`acceptance_threshold: null`，**不构成适用性/可辨识性验收** |
| Joule 五通道 masked 观测与 7D posterior | planned | R 定义、reference、共享/分层结构待确认 |
| 全寿命工厂、21D 代理、safe SAC/RUL/六策略裁判 | **defined_not_implemented**（目标合同，无 Joule 验证） | 骨架代码留在 `src/{degradation,rl,control,lifecycle,twin,transition_model,rul_prediction}/`（2026-10-13 按用户判定为未来开发脚手架而保留），但**无测试、无 Joule 运行证据**；合同见 AGENTS §5 |
| VITO 清洗/1C raw-flow/BOL/稀疏 loss；旧闭环线 | **retired**（2026-10-13 代码层退役） | 数据/结果/配置保留在后线，处理与训练**代码**已删除；恢复见 AGENTS §6.4 |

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

`configs/sbi_0p1c.json` 是不可就地改写的 **原作者诊断基线**（eps_s 上界均 0.9），绑定已完成试算哈希。新联合 prior v1 使用独立的 [sbi_0p1c_physical_prior.json](configs/sbi_0p1c_physical_prior.json)，记录作者来源 SHA 与固定模型 SHA；采样、域判断和解码均使用同一联合域。几何范围先等价收缩，再对两个 theta 联合拒绝采样，记录 seed/RNG 状态、proposal 上限和拒绝统计，耗尽即失败。默认配置不授权计算；用户独立批准的 [32候选/seed1预算](configs/sbi_0p1c_physical_pilot.json)已结束，作业37226在CPUcompute/c5耗时16分49秒，32/32数值完成；[验收报告](results/SBI_0.1C/dfn_pilot/37226/acceptance/report.md)保留实测经验包络32.7%等差距，不自动重交/补抽。正式模拟候选和分片入口已落实，见[论文规模计划](.superpowers/plans/sbi_0p1c_paper_scale_budget.md)。旧 1C 模型内部 theta_p 下界约 0.193 是历史 provenance：该模型、加载与验证代码已于 2026-10-13 退役，其新 proposal 下界 0 从不取自该值。

初始状态采用准平衡等效定义：两极固相浓度均匀为 c_s,max×theta，电解液均匀 1200 mol·m⁻³，温度 298.15 K；电势由 DFN 求解。theta 描述本次 RPT 放电起点，不强制 SOC=100%、不调用 initial_soc 重设、不模拟没有证据的充电/静置准备。带载起始电压与 solver success 单独报告，不静默改成 prior 的筛选标准。

`sbi_0p1c_initial_state` 已接入 forward 的参数构造，验证固定量、均匀浓度和 R_f/5 nm 映射；静态测试处理 DFN 初始条件时禁止调用 solve/initial-state override。随后作业37226的32/32候选完成实际初始化与两段命名终止事件；这不证明源RPT真实准备状态已复原或全prior均数值可靠。

## 4. 标准观测与 DFN 协议

完整 CC-CV 观测为 100×2 float32：

`x=[Q_Ah/3.5,(V_V-2.5)/1.7]`

在源容量 0→末端均匀取点，线性插值 V，保留容量尺度，网络展平 200D。实验不加噪声、不裁剪电压、不按曲线自身末端容量归一化、不伪造时间。该输入不同于旧 1C 的 100D 时间—电压压缩输入；旧 1C 权重与加载代码已于 2026-10-13 退役，不再有任何仓库内路径把 200D 观测送进旧权重。

名义 forward 为 0.35 A CC 放电至 2.5 V，随后 2.5 V CV 至 0.175 A。当前诊断使用 Casadi safe、1e-3 容差、20/10/20/20/20 网格及 constant SEI；失败曲线不以固定低电压回填，未到命名 event 不算完成。模拟协议来自论文，不冒充测得 I/Step。

轻量入口（项目根目录、pp 环境；目标已存在则拒绝覆盖）：

```bash
PYTHONPATH=src:. python scripts/sbi_0p1c.py register --extracted-root /path/to/audited/extracted --output-dir results/SBI_0.1C/source_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py prepare --extracted-root /path/to/audited/extracted --output-dir results/SBI_0.1C/source_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py prior --count 32 --seed 7 --output-dir results/SBI_0.1C/math_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py explore --observation-root results/SBI_0.1C/observations --count 20000 --seed 12 --max-proposals 100000 --output-dir results/SBI_0.1C/region_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py split --observation-root results/SBI_0.1C/observations --split-config configs/sbi_0p1c_real_split.json --output-dir results/SBI_0.1C/split_run
PYTHONPATH=src:. python scripts/sbi_0p1c.py prepare-simulations --output-dir results/SBI_0.1C/simulation_run
PYTHONPATH=src:. python -m pytest tests/test_sbi_0p1c_*.py -q
```

结果根固定为用户指定的 `results/SBI_0.1C/`；--data-root/--config/--output-dir/--source-audit-root/--extracted-root/--observation-root/--split-config可显式选择。explore只产生数学骨架/排序；split只发布整电芯分组与源引用、不复制数组，两者不调用DFN。DFN必须经CPUcompute Slurm，历史脚本/配置用于追溯，不是再次执行授权。

默认配置为新物理 prior；历史 box 可显式 `--config configs/sbi_0p1c.json`。`prior` 只做数学抽样/静态映射，不需要实验数据；`register/prepare` 必须提供真实的 `--extracted-root`，不使用历史 verification 的绝对路径。仍核验分卷 SHA/字节数、成员 CRC/SHA、cell/RPT 唯一身份。作者来源 SHA 标记为登记 provenance，不冒充现场读取；旧 VITO 权重缺失不会阻断入口，存在时仍只读核验保护哈希。输出经 staging 发布，写入异常清除半成品；已发布的失败 forward 报告保留可诊断原因。没有新增解压器、永久解包布局或 Joule cleaned schema。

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

1. 已实现联合物理 prior 与准平衡映射，并完成32候选DFN数值/基础诊断，保留作者基线对照。
2. 已完成已有曲线差距/库存诊断、[20,000数学骨架探索](results/SBI_0.1C/region_exploration/20260929T064458Z/regions/report.md)与用户批准的[12点完整DFN验证](results/SBI_0.1C/dfn_pilot/37254/acceptance/report.md)。37254在CPUcompute/c9耗时7分50秒，12/12数值完成；容量最近点差−0.703/+0.925/−1.356mAh，但起点仍低72.78/88.06/86.59mV。同骨架换传输块的容量差185–273mAh，0.1C不保证整个prior准静态；后续局部差分仍须独立预算，诊断证据见 [.superpowers计划](.superpowers/plans/sbi_0p1c_near_data_sensitivity.md)。正式模拟数量/切分的最新决定见下一项，不自动重跑结束预算。
3. [50,000次固定尝试与成功样本90/10入口](.superpowers/plans/sbi_0p1c_paper_scale_budget.md)已完成TDD，[数学候选/工程检查点](results/SBI_0.1C/simulations/20261007T145440Z/simulation/report.md)已冻结；下一步实际CPUcompute执行与数值验收。失败不补抽，数量/比例不重复确认；[真实电芯切分](results/SBI_0.1C/splits/20261007T140826Z/real_split/report.md)已冻结，训练配方待冻结。观测误差合同不阻塞训练开发。
4. 做独立模拟覆盖与真实 Q–V posterior predictive，再进入 Joule 诊断/7D ageing 设计。

七维边界的[30点端点验收](results/SBI_0.1C/dfn_pilot/37256/acceptance/report.md)已完成；两背景下扩散低端显著减少容量、k低端增加电压损失，部分上端响应较小。端点跑通不代表实测可行域或上界已识别；单维传输调整后起点仍至少低84.88/83.49mV。下一阶段继续审阅库存/初态联合区域及误差来源，现有11D/prior保持不变，不直接放量训练。

[联合审计](results/SBI_0.1C/joint_audit/20260929T100210Z/report.md)确认编码没有制造当前差距：401源首步0.189mAh伴随25–40mV下降，阶段/电流/准备状态仍未知，不裁首点或强赋OCV。[联合DFN验收](results/SBI_0.1C/dfn_pilot/37261/acceptance/report.md)完成45/45新点+7旧结果复用，三目标全Q RMS参考18.04/21.80/31.81mV、容量差+0.634/+0.425/+8.043mAh，起点仍低52.12/33.69/26.88mV；起点最近的参考主体误差更大。当前保持200D/11D/prior/loss；源首点语义继续作为模型验证限制记录，联合细化与训练预算仍需独立决定。

[起点/准备回源报告](results/SBI_0.1C/source_semantics/20260929T133833Z/report.md)确认名义CV充电后转完整放电，未找到另设长静置的说明；首行事件/精确等待仍未知，不能借脉冲Rest1/Rest2证明均匀初态。2026-09-30 用户决定当前SBI训练不需确认误差结构；[误差来源备忘](.superpowers/specs/sbi_0p1c_observation_error.md)仅供可选后续研究，原提案与报告是决策前历史快照。可沿用无噪声DFN训练输入，但不由此宣称实测无噪声或posterior已经校准。2026-10-07已确认模拟尝试数量与成功样本切分；真实电芯57/12/12切分已冻结，训练配方待冻结，未启动模拟或训练。

## 7. 仓库治理与检查点规则

目录分类之外，必须维护命名和功能生命周期：

- 新 Python/JSON/脚本用 ASCII lower_snake_case；一般 Joule 入口 joule_mj1_<purpose>，0.1C 路线 sbi_0p1c_<purpose>，测试 test_<module>.py。官方源名、历史稳定名和 results/SBI_0.1C 是保留例外，不批量改名。
- 先复用唯一入口，避免 new/final/test2/tmp/v2 副本、重复封装、空实现和过度设计。版本进 Git/metadata，运行以 job/UTC ID 区分。
- tests 是唯一测试根；每个模块明确 implemented/experimental/defined_not_implemented/planned/legacy。一次性审查代码不能不断升级成长期入口，旧体系测试不代表 Joule 已验证。
- 每轮收尾核查本轮 scripts/tests/results/scratch 的用途、状态、依赖、体量与保留/归档/删除决定；及时清理无依赖临时副本，保留必要科学证据与失败原因。
- 历史大目录清理先列清单再确认，优先可恢复归档；不删 raw、未知用户改动或整根 results/scratch。作者源码已解除运行依赖，历史解包仍承载真实输入且未迁移，不能自动删。旧约19 GB VITO归档不属本轮清理。
- data 只放实验源/清洗，results 放模型/报告，scratch 放临时，docs 只放文献；计划在 Issue 或 .superpowers，不能放 docs。
- Git 仅显式提交相关源/配置/测试与小型来源、验收证据；raw、环境、日志、大数组和 scratch 不提交。不要整目录 force-add results。

HPC：耗时 DFN/训练仅在 Slurm；CPUcompute/GPUcompute，pp 与 PYTHONPATH=src:.；提交前检查模块/节点/空间。禁止 rtk proxy 前缀，不自动重新消耗已结束预算。完整规范见 [AGENTS §7](AGENTS.md#7-开发路径与-hpc-执行)。
