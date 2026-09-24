# Degradation / P2D 规范（`src/degradation/`）

## 1. 职责

本模块是 VITO LG MJ1 25°C 的 P2D/DFN 物理裁判与全寿命数据工厂。它接收 11 维 BOL posterior 与共享 7 维退化 posterior，输出可追溯的主干、反事实分叉和物理标签。

## 2. 五机理模型

必须在独立、可测试组件中实现并耦合：

1. SEI 生长；
2. 干涸/电解液损失；
3. 析锂、剥离与死锂；
4. 正负极 LAM；
5. 颗粒开裂与裂纹面 SEI。

机理依据为 DOI `10.1038/s41467-025-57968-3`，参考实现为 Zenodo `14995785`。缺失物理变量不得用代数常数替代。

## 3. 协议合同

- BOL 初始化直接使用 `sbi_raw_flow_center`：从每颗 canonical observation 固定抽取 1,024 个 raw flow 候选的逐维中位数，不作 rejection/接受率筛选。样本按 `configs/cell_specs/lg_mj1_spec.py` 的同构 MJ1 参数化解码，严禁映射至 O'Kane/Marquis 或改动退化参数。BOL runner 固定为作者一致的 Casadi safe（`rtol=atol=1e-3`、`x_n/x_p/r_n/r_p=20, x_s=10`），只保留固定 11D 参数与 constant SEI。作者 SBI `theta_*_init` 是高 SOC 放电起点：先以 0.5C 放至 2.5 V 建立 SOC=0 锚点与样本 `Q_eff`，再以 0.5C CC 充电；80% 后先到 4.2 V 时转 CV，90% 库仑 SOC 或 0.175 A 先到即停。电流截止先到时保留实际 SOC并按实际充入量放至 10%，不得伪称达到 90%；80% 前到 4.2 V仍失败。全部初始化步骤不计寿命和奖励。
- 动作 `[C1,C2,C3,C4]` 分别控制 10–20、20–40、40–60、60–80% SOC。
- `Cmin=[0.5,0.5,0.5,0.5]`，`Cmax=[2.0,2.0,1.5,1.0]`。
- 80% 后电流不超过 C4，升至 4.2 V 后 CV；90% SOC 或 0.175 A 先到即停。
- 80% 前到达 4.2 V 为不可行，严禁提前 CV。
- 数据/实验电流为充电正；PyBaMM 适配器在边界显式变换符号。

## 4. 6000 主干与反事实

六个 25°C VITO duty strata 各 1000 条主干：0.5/0.5C、0.5/1.5C、1/1.5C、driving 10–90、driving 70–90、power-driving 10–90。每层由 900 全局 Sobol、50 个 0.5C 邻域和 50 个 1C 邻域构成。

- 每 100 圈更换主干动作。
- SOH 97.5/95/90/85/82% 各生成四个单循环分叉：全局 Sobol、0.5C 邻域、1C 邻域、安全边界。
- 分叉从相同内部状态复制，不得改变主干。
- 预期 6000 个完整主干与 120,000 个分叉；未全部到 EOL 或审计失败时不得发布 canonical dataset。

## 5. Transition schema

至少保存 `p2d_states[9]`、`belief_states[10]`、`belief_std[9]`、proposed/executed actions、next states、diagnostics[3]、risks[3]、privileged[6]、11D BOL、7D degradation、ambient temperature、discharge descriptors、parent/source/checkpoint IDs。

`PrivilegedObservations` 第一维是 `negative_electrode_potential_v`，不是旧 `eta_plating`。硬判据为负极电位 `>=0 V vs Li/Li+`、端电压 `<=4.2 V`。

按 parent trajectory 以 70/15/15 切分，分叉跟随父主干。每条轨迹独立分片，聚合采用临时文件 + 原子替换。大规模输出优先 `/data/lab/simulation/BetaBattery/lg_mj1_25c/`，预检失败回退 `results/transition_data/lg_mj1_25c/`。

## 6. RPT 与 DVA

RPT 仅在真实 checkpoint 执行，产出 SOH、R、LLI、LAM_NE、LAM_PE 锚点；RPT 自身的时间/退化单独记录。DVA 不得改变本征 `eps_s/theta`。

VITO 每个 RPT 的首条完整 C/20 用于独立 DVA：固定 MJ1 OCP，建立诊断专用参考并输出相对 LLI/LAM 标签；不依赖 SBI，不回写 eps_s/theta。质量与可辨识性不足时不发布标签。

SCU 补全试验已批准静置端点基线与本 RPT 脉冲/松弛辨识的 R0＋单 RC 对照；ECU 的 C/20 必须从输入中隐藏，仅事后比较。Cell78 用于开发，其他电芯暂不用于调参；等效 RC 不是 SBI 本征参数，试验假设与离散程度须报告，结果不自动发布到 cleaned。

正极 OCP 允许显式注入官方 Fig2b 插值及其源坐标域，限独立 DVA 对照；负极不变。保持旧 fit_curve 默认及共享 SBI/P2D OCP，禁止自由坐标变换/电压偏置；源脱锂支路与重复点处理风险须报告。

## 7. 验证

已授权的 SBI 中心 BOL 对比按各自 canonical inference/held-out CC 的电流中位数独立重放，保持真实时间、CC 边界并报告覆盖率。0.5C BOL 的锚定、CC、可选 CV 和放电分别保存状态及终止原因。当前 PyBaMM 的总 SEI 厚度键取源内外层之和，摩尔体积保留原相同值，不借用其他参数集。真实求解提交 CPUcompute。

`20260923_cccv_run03` 已完成十颗 CC-CV BOL：Cell78/79/82/91 使用 CV，其余六颗由 CC 达到 90%，十颗均随后放至 10%。CV 命名 target event 只允许 `2e-5 Ah` 内的求解器 residual；保存实际 SOC，不把 event 结果硬裁剪成 0.9。

```bash
PYTHONPATH=src pytest tests/test_simulator.py \
  tests/test_p2d_data_factory.py \
  tests/test_idaklu_solver.py \
  tests/test_ocv_fitting.py -v
```

大规模 Slurm 作业前必须通过串行 pilot 与 fail-closed audit，并验证六层覆盖、分叉不回写、EOL 完整性、非有限值、符号、shape 和 resume 幂等性。
