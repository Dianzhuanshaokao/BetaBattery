# Degradation / P2D 规范（src/degradation/）

## 1. 职责与实施边界（2026-10-13 起）

本包分两层，**活性等级完全不同，不要混用**。

**SBI 主线底座（活）**：`initialization.py` 是 0.1C SBI 用的**准平衡初态执行器**——把根 §3.3 的 11D 准平衡等效状态（`c_s,max·theta`、电解液 1200 mol·m⁻³、298.15 K）真正跑成一次命名 CC-CV，提供 `decode_mj1_intrinsic_sample`、`BolConditioningPlan`、`CasadiSafeMj1BolRunner`、`execute_bol_initialization`、`require_leg_completion`。它是 SBI 的 forward 底座，不是老化/寿命工厂。

**Stage B–F 骨架（未验收）**：`simulator.py`、`data_factory.py`、`protocol.py`、`rpt_features.py`、`eol_*.py`、`boundary_discovery.py`、`capacity_calibration.py`、`mj1_{dva,official_positive,reference_audit,scu_rc}.py`、`transition_audit.py` 共 20 个模块。它们在 2026-10-13 的清理中曾随旧管线删除，随后按用户判定（Stage B–F 属"还未实现的开发，保留入口"）**整组恢复**（根 §6.4）。**恢复的是代码，不是有效性**：这些模块**没有任何测试**（对应测试仍退役），没有任何 Joule 运行证据，`mj1_*.py` 四个还依赖已删的 VITO 摄取线之外的 MJ1 标定模块。它们可读、可作为重建起点，但不得当作已实现功能调用，也不得用它们的旧 VITO 结果充当 Joule 结论。

面向 Joule LG_MJ1 25 °C 的物理 forward 与未来全寿命工厂仍是目标；当前已确认 11D 模型/状态与 7D informative prior，不代表已获得 Joule BOL 或 7D posterior。

## 2. 物理模型（现行）

固定 `configs/cell_specs/lg_mj1_spec.py` 的 MJ1 OCP/几何，使用根 §3 的 11D 与联合物理域。snapshot 采用准平衡等效均匀 theta，不借 `initial_soc` 或 DVA 覆盖；0.1C CC-CV 只启用 constant SEI（总厚 5 nm 映射到 R_f），不标定 ageing。电势由 DFN 代数系统在放电电流下求解，不硬赋端电压、不补造充电/CV/静置历史。

Casadi safe / rtol=atol=1e-3 / x_n=x_p=r_n=r_p=20 / x_s=10 是当前 0.1C 诊断配置；失败不补造曲线、不以 duration 上限当完成，须走到命名 voltage/current event。耗时模拟必须 Slurm CPUcompute；大分片写 `/data/lab/simulation/BetaBattery` 前做创建/写探针/5 GB 预检，失败回退 results。

## 3. 7D ageing：合同保留，实现已退役

五机理保持 SEI、干涸/电解液损失、析锂/剥离/死锂、正负极 LAM、开裂/裂纹面 SEI；依据 Li et al. (2025)，DOI `10.1038/s41467-025-57968-3`、Zenodo `14995785`。7D prior、顺序和数值权威在根 §4 与 `configs/mj1_li2025_7d_informative_prior.json`。

以下是**权威规格**。§1 的骨架实现（曾删除、2026-10-13 回滚）可作起点，但**未经复核对齐本规格**；重启 7D ageing 时必须逐条比对，不得凭记忆假定单位/函数形式正确：

- 全部正参数在 **log10** 坐标取有限支撑三角分布，Table-3 五耦合 best-fit 为**众数**（不是均值），`Full_Exp2_NC_SA` LHS 扫描边界为端点。
- LAM 直接使用 PyBaMM `Positive/Negative electrode LAM constant proportional term [s-1]`，不使用旧 `[m.m-1]` 代理。
- negative kcr（源参数律）注入**显式温度函数**，不保留硬编码裂纹常数，不随意重标单位。
- 25 °C 冻结 SEI 与负极扩散活化能。
- 源/单位/哈希审计为 `results/degradation_priors/li2025_7d_source_audit.json`。
- 缺物理变量不以常数伪造。

Joule 的跨电芯共享/分层 7D 结构尚待确认，不能将旧"十颗 VITO 共享一组"扩展为 81 颗结论。11D RPT 有效参数与 7D ageing 参数不是同一个 posterior；DVA 只诊断不覆盖 eps_s/theta。

## 4. 工况、后续工厂与后线

- Joule 公开 M/D/H 为名义协议，未恢复完整 ageing waveform/静置/日历时间；不能把总容量或 500 圈表变成精确长期回放。每 100 圈 RPT 为观测身份；初始内部状态与准备过程未知时不强行赋 RPT 退化或置零。**Joule 现有 Q–V 始于 100 圈，不称真实 fresh BOL。**
- 共享/分层 7D 及工厂规模/分层待确认；旧 VITO 六层 6000 主干/120000 分叉、`sbi_lg_mj1/bol_comparison` 与 VITO 0.5C 锚定/90→10% 初始化的**实现**属 §1 的未验收骨架（曾删除、2026-10-13 回滚），其**结果**按根 §1/data §1 保留为后线证据，不自动迁移、不改名为 Joule。VITO 长期工况含 17.23 天空档/driving 未复原，不能默认补成连续寿命。
- 未来完整执行的 RPT 时间/退化单独记录，控制循环/EOL/reward 时间与 RPT 记账分开。数据字段保留 9D P2D、10D belief、9D std、4D 双动作、3D diagnostics/risks、6D privileged、11D/7D 参数与环境/来源——这些是 Stage B–F 的目标合同（根 §5），当前**无实现**。
- 未来控制 MSCC/CV 协议继承根 §5，不能误称 Joule 原采集协议；温度/安全变量/终止与 fail-safe 不能靠经验伪值回退。

新增机理/状态续接按 TDD，先小批 forward 再预算确认。完成前检查参数单位/膜电阻/浓度初态/event/符号/lineage 与相关回归，不以模块存在或 legacy 单测通过宣称全寿命工厂已开发。文件状态和清理遵循根 §6。
