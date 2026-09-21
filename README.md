# AlphaLIB（BetaBattery）

**基于 VITO LG MJ1 数字孪生与安全约束强化学习的全生命周期快充研究平台**

AlphaLIB 以 VITO/4TU 的 LG INR18650-MJ1 25°C 生命周期数据为当前主开发对象，构建从本征参数后验、退化机理标定、高保真 P2D 数据工厂、状态转移代理，到安全强化学习和 P2D 回放裁判的完整链路。

> [!IMPORTANT]
> 当前架构以 GitHub Issue #5 和根目录 [`AGENTS.md`](AGENTS.md) 为权威合同。本文解释科研设计与工作流；代码中尚未迁移的 Kokam 默认值属于实施差距，不代表当前设计。Oxford Kokam 等历史资产继续保留，但不再是默认训练或标定对象。

## 1. 当前研究范围

- 主数据源：VITO/4TU LG INR18650-MJ1，DOI [`10.4121/13739296.v1`](https://doi.org/10.4121/13739296.v1)。
- 第一阶段温度：25°C。
- 第一阶段电芯：`78, 79, 82, 83, 85, 86, 87, 88, 89, 91`。
- 45°C 路线：等 25°C Stage 0–F 流程冻结后，再解冻温度相关参数进行校准。
- Joule 81-cell：仅在完整开发后做外部盲验证；不通过也不阻断开发。一旦用于适配，后续结果标记为 `Joule-adapted`。
- 新 VITO 数据根：`data/VITO_MJ1/`。已有 `data/LG_MJ1/` 不迁移、不覆盖，保留为历史或其他来源资产。

## 2. 六阶段闭环

```mermaid
flowchart LR
    V["VITO 25°C schema-v2<br/>10 cells"] --> A["Stage 0/A<br/>11D 本征后验 + 7D 退化标定"]
    A --> B["Stage B<br/>五机理 P2D<br/>6000 全寿命主干"]
    B --> C["Stage C<br/>21D Deep Ensemble<br/>belief propagation"]
    C --> D["Stage D<br/>Asymmetric SAC<br/>99% chance-constrained shield"]
    C --> E["Stage E<br/>Action-conditioned RUL<br/>formal V_tail"]
    E --> D
    D --> F["Stage F<br/>六策略 P2D 回放裁判"]
    F -. RPT/残差校正 .-> A
```

### Stage 0/A：本征参数与退化参数分离

项目不重新训练 SBI。已有 `inference_MJ1_new_200.pkl` 直接对每颗电芯的 100 点放电观测执行 11 维 posterior 推断，每颗保存 50,000 个样本，再进行分层后验汇总。`eps_s` 和初始化学计量比 `theta` 只由 SBI 给出。

SBI 的大量 DFN 仿真发生在预训练阶段；真实使用时将放电电压—时间曲线按训练约定变换，条件化固定网络并从 learned posterior 采样。论文报告使用 MCMC，但当前取得的材料未确定具体 sampler 为 NUTS。P2D 仅用于后续独立 predictive check。

当前 Python 3.9 / SBI 0.22 已通过本地加载兼容检查，尚不等于完整恢复作者环境。`36930` NUTS pilot 未通过，自动采样已暂停；旧 pilot NPZ/JSON 已按用户要求删除，Slurm 日志保留。默认先运行 `scripts/run_mj1_stage0_pilot.py` 的输入审计；报告区分曲线前处理有效、训练协议未核验、后验物理验证待完成。

当前输入审计可用 `PYTHONPATH=src:. python scripts/run_mj1_stage0_pilot.py --cell-id 78` 执行，输出到 `results/sbi_lg_mj1/input_audit/cell_78/input_audit.json`。默认不会加载 pickle 或采样；它从实测 CSV 重建 observation，并检查缓存、连续恒流平台和 blind 源行隔离。即使数值检查通过，`posterior_ready` 仍为 false，直到训练协议与物理验证完成。

本地部署验证入口为 `scripts/experiment_mj1_density_local.py --output-dir <新实验目录>`，使用 `.venv-sbi-legacy/bin/python`。固定 seed、每个 context 512 个 raw NSF proposals，以 pickle 内已保存的训练输入为控制，对比十颗实测输入，并在训练控制输入上验证原生 `DirectPosterior`。它不运行 MCMC、DFN 仿真或网络训练；输出 `experiment.json` 和 `diagnostic_draws.npz`，用于定位输入差异，不能用作 DVA 的参数后验。

DVA 使用固定 MJ1 OCP 和独立实验参考定义相对 LLI/LAM，不依赖 SBI posterior，也不回写本征参数。25°C 十颗电芯共享 7 维退化参数，温度活化能冻结。

### Stage B：五机理 P2D 与全寿命数据工厂

PyBaMM DFN/P2D 同时建模 SEI、干涸、析锂/剥离/死锂、LAM、颗粒开裂及裂纹面 SEI。退化机理依据为 [`10.1038/s41467-025-57968-3`](https://doi.org/10.1038/s41467-025-57968-3)，参考实现来源为 Zenodo `14995785`。

正式数据集为六个 VITO duty strata 各 1000 条 BOL→80% SOH 主干，共 6000 条。每层包含 900 条全局 Sobol、50 条 0.5C 邻域和 50 条 1C 邻域；动作每 100 圈更换。每条主干在 SOH `97.5/95/90/85/82%` 处产生四个不回写主干的单循环反事实，因此共 120,000 个分叉。

### Stage C：状态转移代理

Deep Ensemble 输入电芯本征/退化参数、工况上下文、9 维 P2D 宏观状态和动作，监督 21 个物理目标：

$$9\;\Delta s_{P2D}+3\;diagnostics+3\;risks+6\;privileged=21.$$

认知不确定度由 ensemble/posterior 另行计算，不作为第 22 个监督目标。代理需验证 1、10、100、250 步 rollout；禁止经验公式回退。

### Stage D：安全约束强化学习

Actor 只看 10 维 belief state，Critic 额外接收 6 维 P2D 特权量。训练 batch 固定混合 50% P2D offline transitions 与 50% surrogate online transitions。

SafetyShield 使用 99% 联合机会约束保护温度、端电压与负极电位。若最小快充动作也不安全，先执行 0 A 暂停并触发一次提前 RPT；仍不安全则以 `no_safe_fast_charge` 结束。

### Stage E：动作条件化寿命预测

RUL 标签通过重复候选动作的代理粒子 rollout 到 EOL 构建，并抽样回到真实 P2D 校验。Actor 14 维头用于部署和尾部价值；Critic 20 维头只作 teacher。RUL 不直接混入即时奖励。

### Stage F：P2D 裁判

最终比较六种策略：

1. 0.5C CC-CV；
2. 1C CC-CV；
3. unconstrained SAC；
4. balanced safe SAC；
5. life-first safe SAC；
6. time-first safe SAC。

裁判以 EOL、10→90% 充电时间、Pareto 位置、温度/电压/负极电位违背、shield 干预率、false-safe、轨迹误差和策略排序为核心指标。旧 Kokam 五策略数值不作为 MJ1 结果。

## 3. VITO 数据目录与清洗

规范目录只有 `data/VITO_MJ1/raw/` 和 `data/VITO_MJ1/cleaned/cell_<id>/`，不再按 v1/v2、schema 或来源 ID 嵌套。版本记录在 Git 与 metadata，中间结果使用 scratch。

```text
data/VITO_MJ1/
├── raw/                         # 十颗电芯原始 CSV，只读
├── manifests/                   # 来源、schema.json、校验报告和 SBI provenance
└── cleaned/
    └── cell_<id>/
        ├── summary.csv
        ├── traces.csv
        ├── measurements.csv
        ├── capacity_measurements.csv
        ├── cccv_capacity_measurements.csv
        ├── dcir_measurements.csv
        ├── rpt_coverage.csv
        └── metadata.json
```

每颗电芯只保留上述八文件。全部 RPT、老化、初始化时序按 source_row 存入唯一 traces.csv，通过 phase 区分。metadata 合并协议、处理 provenance、覆盖审计和 DVA/SBI 测量 ID/资格；曲线按 measurement_id 读取，不再复制曲线或测量表。CC、CC+CV、DCIR 科学明细分别保留。

列采用精简展示：summary 只保留 RPT 标识、时间、主容量/SOH、CC/C20 容量和内阻共 10 列；有正式发布的 DVA 结果才增加 LLI/LAM 三列。CC、CC+CV、DCIR 表只输出合格数值，不重复写 available/status；拒绝 ID 与原因放 metadata。固定规则、参考量及可由测量 ID 关联的重复信息不再逐行保存。测量清单与 traces 保留全部源数据；按需审计视图可以重建关联，不能覆盖 CSV 中的实际数值。

DVA 独立于 SBI，以固定 MJ1 OCP 和实验 C/20 曲线建立诊断参考。用户已接受当前 29 条试算误差，允许写入对应 RPT 的 lli_pct、lam_ne_pct、lam_pe_pct 三列（主表共 13 列）；其余 RPT 留空。该授权仅限已审阅批次，不建立未来任意误差自动通过规则：

```bash
rtk env PYTHONPATH=src:. python scripts/data_processing/pilot_vito_dva.py
rtk env PYTHONPATH=src:. python scripts/data_processing/publish_vito_dva.py --accept-reviewed-batch
```

试算写 results/vito_mj1/dva_trial；不加载 SBI、不回写 eps_s/theta、不裁剪负损失，也不加自由电压偏置。使用仓库电芯化学计量窗口作为当前试算边界，尚未验证它等同于半电池 OCP 的有效范围；误差、多起点差异和碰边情况需要共同审查。

剩余诊断标签禁止插值或边界保持。已检查同 RPT 放电前静置端点的稀疏准 OCV 反演，但与已接受 C/20 标签的跨协议一致性尚未通过，不能自动填入主表。完整审计与具体缺口见 `results/vito_mj1/cleaning_closeout.md`；工程审计通过不等于所有 RPT 的退化标签都可辨识。

- summary 主容量/SOH 使用每个 RPT 首条合格名义 1C CC+CV 完整放电；capacity_cc_ah/soh_cc_pct 独立保存 CC 口径，C/20 另列，各自使用首条同口径合格参考容量。
- 完整容量为 CV 末端累计值减 CC 起始累计值，包含步骤切换增量。CV 缺失、计数器复位或结束证据不足时主容量留空，不用 CC 回填。
- CC 摘要与 CC+CV 摘要独立选择，须按各自测量 ID 溯源，不能无条件用两列之差代表 CV 容量。
- ECU/SCU 按源步骤和真实时间恢复；初始化、重启、中断及缺失项目均保留。rpt_id 与物理 cycle 不同，无法可靠恢复的 cycle 留空。
- `rpt_id` 是程序区段，不等于独立物理检查。已审阅的 Cell78/79/82/83/85、2020-10 SCU→ECU 在 metadata.diagnostic_groups 中关联为同轮诊断；summary 不合行，测量时间不改，ECU 标签不复制给 SCU。其他无老化行/短暂 driving/重启边界不自动推广，142 段不作为已冻结的物理检查次数。
- 标签补全按 ECU 隐藏 C/20 的 SCU 等效输入验证 → 同 RPT 实测联合反演 → 通过验证后发布推进。C/20 只作隔离对照，不混入等效输入；OCP 域、极化模型和可辨识性先验证，新试验不自动覆盖已接受的 29 条标签。
- 首个开发试验使用 Cell78，对比静置端点基线与本 RPT 脉冲/松弛辨识的 R0＋单 RC 修正；其他电芯留作后续验证。RC 参数仅为诊断辅助参数，不读写 SBI；常数参数和初始极化近零假设须报告，不把开发结果称为盲验证。
- 在增加反演复杂度前核验官方 OCP/半电池资料。`manifests/ocp_supplements.json` 登记补充包，原包放 raw、核验结果放 results；不混入 VITO 老化观测，不自动替换 OCP/边界或补写标签。
- 已批准官方 Fig2b 正极插值仅作 DVA 对照：使用其源坐标范围、保持本地负极，不平移坐标或添加电压偏置；先在 Cell78 检查 C/20 和重复 1C 标签。脱锂支路对放电诊断的适用性仍需验证，不修改 SBI/P2D 或旧默认，不自动发布新标签。
- DCIR 按 30 s 脉冲提取；没有来源证据的 SOC 留空，不用推测值代替测量。
- 每个 RPT 首条完整 C/20 用于独立 DVA，固定 MJ1 OCP、建立诊断专用参考。成功才写 LLI/LAM；拟合失败或无 C/20 的 RPT 保留空值，原因仅写 metadata，不依赖 SBI。
- SBI 只使用 CC 曲线；C/20、C/3、0.5C、1C 是数据候选而非已验证训练域。动态 driving/DST 禁止进入；训练协议未核验时禁止正式 posterior。

```bash
rtk env PYTHONPATH=src:. python scripts/data_processing/download_vito_mj1.py --verify-only
rtk env PYTHONPATH=src:. python scripts/data_processing/rebuild_vito_rpt.py
rtk env PYTHONPATH=src:. python scripts/data_processing/audit_vito_rpt.py
```

清洗器拒绝覆盖已有 cell；暂存通过后才发布到规范路径，不自动创建版本目录。旧 `data/VITO_MJ1/process_vito_4tu.py` 命令转发到同一清洗器，不再默认生成旧格式。验收器核对逐源行覆盖、测量归属、端点与 CC/CC+CV 分母，覆盖通过不等于原始协议全部完整有效。

SBI 曲线与 100 点观测仅在显式导出时写 `results/sbi_lg_mj1/inputs/cell_<id>/`，不回写 cleaned。观测仍采用：

$$t_{typ}=3600Q_{rated}DOD/|I|,\quad t_n=t/t_{typ},\quad V_n=(V-2.5)/1.7,\quad y=\sqrt{t_n^2+V_n^2}.$$

其中 Q_rated=3.5 Ah、DOD=1、I 为实际恒流平台中位数；均匀时间轴 100 点、float32、shape (1,100)，实验观测不加人工噪声。归一化或 shape 通过不能证明模型适用性。

## 4. 状态、动作与安全边界

### 4.1 状态

P2D/代理的宏观物理状态是 9 维：

$$s_{P2D}=[SOH,R,T,Ah,LLI,LAM_{NE},LAM_{PE},\nabla SOH,\nabla R].$$

Actor 的 `LifecycleState` 在此基础上增加一个无量纲 `uncertainty_score`，共 10 维。九维 `belief_std` 单独保存。`uncertainty_score` 是各维标准差经 VITO train split 的 `q95-q05` 缩放后的 RMS。

### 4.2 四维 MSCC 动作

```text
10% ──C1──> 20% ──C2──> 40% ──C3──> 60% ──C4──> 80%
                                                        │
                         I <= C4，升至 4.2 V ──CV───────┤
                                                        ▼
                                      90% SOC 或 0.175 A，先到即停
```

$$C_{min}=[0.5,0.5,0.5,0.5],\qquad C_{max}=[2.0,2.0,1.5,1.0].$$

若 80% SOC 之前触及 4.2 V，则说明该工况不可行，不能用提前 CV 将它伪装为安全动作。BOL 初始化先以 0.5C 充至 90%，再以 0.5C 放至 10%；这段过程不计入寿命或奖励。

### 4.3 特权信息与析锂判据

Critic 的 6 维特权向量为：

```text
[negative_electrode_potential_v, delta_l_sei,
 cs_surf_ne, cs_surf_pe, delta_phi_e, delta_temp_core_surf]
```

负极电位必须保持 `>= 0 V vs Li/Li+`，端电压必须保持 `<= 4.2 V`。

## 5. RPT、belief 与 RL 决策频率

- RL 暂定每个物理循环决策；P2D 主干动作每 100 圈变化。
- VITO RPT 按真实 ECU/SCU checkpoint 进入 belief 更新；来源中的 SCU 计划约每月，不能用约 250 圈替代真实间隔。
- 两次 RPT 之间由代理逐圈非线性传播 `LLI/LAM`，但代理预测不是新观测，不能自我校正。
- RPT 到来时通过粒子权重修正，且 `LLI/LAM` 不得退回上一次已确认锚点以下。
- RPT 的微小退化和时间单独记账；RPT 圈不计 EOL，RPT 时间不进入充电奖励。

## 6. 奖励、默认策略与正式尾部价值

项目预注册三套寿命—时间权重：

| 策略 | 相对寿命损失 | 相对充电时间 |
| --- | ---: | ---: |
| balanced | 0.5 | 0.5 |
| life-first | 0.7 | 0.3 |
| time-first | 0.3 | 0.7 |

即时效用为

$$r_t=-\left(w_{life}\frac{\Delta life_t}{s_{life}}+w_{time}\frac{t_{10\rightarrow90,t}}{s_{time}}\right).$$

归一化尺度 `s_life/s_time` 由 VITO/P2D 1C train split 估计后冻结，安全代价保留在独立 CMDP 通道中。三套策略全部训练和保留，默认策略由 VITO P2D Pareto 膝点决定。

令 `N_ref` 为 VITO 25°C EOL 中位数，`H=N_ref`，并固定

$$\gamma=clip(1-1/N_{ref},0.995,0.9995).$$

对人工截断，`h=H-t`，`n=min(RUL,h)`，正式尾部价值为

$$V_{tail}=\mathbb E\left[\bar r_{alive}\frac{1-\gamma^n}{1-\gamma}+\mathbf 1_{n<h}\gamma^n r_{EOL}\frac{1-\gamma^{h-n}}{1-\gamma}\right].$$

正常到达固定视野时 `V_tail=0`。

## 7. 工程运行约束

- 本地快速检查可以在登录节点运行；P2D 全寿命生成、批量标定、RL 训练和策略裁判必须提交 Slurm。
- CPU 作业使用 `CPUcompute`，GPU 作业使用 `GPUcompute`。
- 模块名为 `gnu9`，不是 `gcc`；GPU 前先验证并加载 `cuda/11.5`。
- Slurm 使用 `--mem=0` 或不指定内存，并将日志写入 `slurm_logs/`。
- 大规模产物优先写 `/data/lab/simulation/BetaBattery/`，写入前检查权限与剩余空间；失败时回退 `results/`。

## 8. 验证

文档与 schema 审计：

```bash
python scripts/data_processing/audit_vito_mj1_layout.py \
  --data-root data/VITO_MJ1

rg -n "Oxford|Kokam|0\\.15 A|22 维|五种策略" \
  AGENTS.md README.md data/AGENTS.md src/*/AGENTS.md
```

旧名称仅可出现在明确的归档或迁移说明中。实现阶段的模块测试命令记录在各自的 `AGENTS.md`。

## 9. 关键参考

1. VITO/4TU LG MJ1 lifecycle dataset: [`10.4121/13739296.v1`](https://doi.org/10.4121/13739296.v1).
2. Li et al., degradation mode analysis and lifetime-model parameterisation: [`10.1038/s41467-025-57968-3`](https://doi.org/10.1038/s41467-025-57968-3).
3. Discovery Learning battery cycle-life prediction: [`10.1038/s41586-025-09951-7`](https://doi.org/10.1038/s41586-025-09951-7).
4. Attia et al., closed-loop fast-charging optimization: [`10.1038/s41586-020-1994-5`](https://doi.org/10.1038/s41586-020-1994-5).
5. Severson et al., early cycle-life prediction: [`10.1038/s41560-019-0356-8`](https://doi.org/10.1038/s41560-019-0356-8).

## 10. License

项目代码遵循 [MIT License](LICENSE)。实验数据受各自数据源许可证约束；VITO manifest 记录的源许可证必须随下载审计保留。
