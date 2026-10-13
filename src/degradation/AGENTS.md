# Degradation / P2D 规范（src/degradation/）

## 1. 职责与实施边界

面向Joule LG_MJ1 25°C的物理forward与未来全寿命工厂；当前已确认11D模型/状态与7D informative prior，不代表已获得Joule BOL或7D posterior。现有VITO BOL/寿命工厂设计和其他体系代码是后线，不作为主线完成证据。

## 2. 物理模型

固定configs/cell_specs/lg_mj1_spec.py的MJ1 OCP/几何，使用根AGENTS §3的11D与联合物理域。snapshot采用准平衡等效均匀theta，不借initial_soc或DVA覆盖；0.1C CC-CV只启用constant SEI，不标定ageing。

ageing五机理保持SEI、干涸/电解液损失、析锂/剥离/死锂、正负LAM、开裂/裂纹SEI；依据Li2025 DOI10.1038/s41467-025-57968-3、Zenodo14995785。7D prior、顺序和参数律继承根§4：LAM proportional term [s-1]，negative kcr显式温度函数，25°C活化能冻结。缺物理变量不以常数伪造。

## 3. 工况、诊断与后续工厂

- Joule公开M/D/H为名义协议，未恢复完整ageing waveform/静置/日历时间；不能将总容量或500圈表变成精确长期回放。
- 每100圈RPT为观测身份；初始内部状态与准备过程未知时不强行赋RPT退化或置零。2C/10s脉冲的R定义必须与相应SOC、准备倍率、静置和端点一致。
- Joule现有Q–V始于100圈，不称真实fresh BOL。共享/分层7D及工厂规模/分层待确认，旧VITO六层6000主干/120000分叉不自动迁移。
- 未来完整执行的RPT时间/退化单独记录，控制循环/EOL和reward时间与RPT记账分开；DVA只诊断不覆盖eps_s/theta。
- 主干/反事实保存相同内部状态lineage，分叉不回写，父组70/15/15切分。数据字段保留9D P2D、10D belief、9D std、4D双动作、3D diagnostics/risks、6D privileged、11D/7D参数与环境/来源。
- 未来控制MSCC/CV协议继承根§5，不能误称Joule原采集协议；温度/安全变量/终止与fail-safe不能靠经验伪值回退。

## 4. 验证、路径与后线

Casadi safe/1e-3/20-10-20-20-20是当前0.1C诊断配置；失败不补造曲线或以duration上限算完成。耗时模拟必须Slurm CPUcompute；大分片写/data/lab/simulation/BetaBattery前做创建/写探针/5GB预检，失败回退results。

当前结果results/SBI_0.1C；未来Joule工厂独立使用joule_mj1命名。旧results/sbi_lg_mj1/bol_comparison和VITO初始化0.5C锚定/90→10%协议保留后线，不改名为Joule。VITO长期工况含17.23天空档/driving未复原，不能默认补成连续寿命。

新增机理/状态续接按TDD，先小批forward再预算确认。完成前检查参数单位/膜电阻/浓度初态/event/符号/lineage与相关回归，不以模块存在或legacy单测通过宣称全寿命工厂已开发。文件状态和清理遵循根§6。

`ocv_fitting.py`（从 OCV 轨迹拟合 LAM/LLI）已于 2026-10-13 连同其唯一消费者 `data/Oxford_Kokam/process_oxford_kokam.py` 与单测 `tests/test_ocv_fitting.py` 一起退役：它只服务 Oxford/Kokam 后线，不是主线退化路径。恢复用 `git checkout <父提交> -- src/degradation/ocv_fitting.py data/Oxford_Kokam/process_oxford_kokam.py tests/test_ocv_fitting.py`。
