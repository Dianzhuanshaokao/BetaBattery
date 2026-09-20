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

DVA 只在固定 OCP 和固定 BOL 本征参数下定义相对 `LLI/LAM_NE/LAM_PE`。25°C 十颗电芯共享一组 7 维退化参数；温度活化能在本阶段冻结。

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

## 3. VITO 数据入口

```text
data/VITO_MJ1/
├── sources/vito_4tu_2021/
│   ├── raw/                              # 原始下载文件，Git 忽略
│   └── metadata/
├── manifests/
│   ├── vito_4tu_2021_source.json
│   ├── schema_v2.json
│   └── checksums.sha256
└── cleaned/schema_v2/vito_4tu_2021/
    └── cells/cell_<id>/
        ├── summary.csv
        ├── cycle_summary.csv
        ├── dva_input_curves.csv
        ├── traces.csv
        ├── protocol.json
        ├── inference_curve.csv
        ├── blind_check_curve.csv
        ├── observation_100.npy
        └── preprocessing_manifest.json
```

下载前先做无写入计划检查：

```bash
python scripts/data_processing/download_vito_mj1.py \
  --data-root data/VITO_MJ1 \
  --dry-run
```

正式下载会将文件写到 `data/VITO_MJ1/sources/vito_4tu_2021/raw/`，逐文件验证 manifest 中的大小和 MD5，并生成验证报告：

```bash
python scripts/data_processing/download_vito_mj1.py \
  --data-root data/VITO_MJ1 \
  --resume
```

清洗、导出 SBI 观测和只读审计：

```bash
python data/VITO_MJ1/process_vito_4tu.py \
  --data-root data/VITO_MJ1 \
  --temperature-k 298.15

python scripts/data_processing/export_vito_observations.py \
  --data-root data/VITO_MJ1

python scripts/data_processing/audit_vito_mj1_layout.py \
  --data-root data/VITO_MJ1 \
  --json-out data/VITO_MJ1/manifests/vito_4tu_2021_audit.json
```

处理器脚本与所有新数据输入输出均位于 `data/VITO_MJ1/`；`data/LG_MJ1/` 仅保留历史或其他来源资产。

### 3.1 清洗与 SBI 观测规则

- 电流符号：充电为正，放电为负。
- `Discharge_Capacity_Ah` 在 VITO 原始记录中是测试过程累计量；`cycle_summary.csv` 只记录连续完整放电 episode 的容量增量，并保留 source cycle/step、source-row 范围、电压/电流统计和提取方法。不得按派生 cycle 直接取累计容量最大值。
- `cycle_summary.csv` 以 `event_id` 标识容量事件；`summary.csv` 以 `rpt_id` 标识 RPT block。若源数据不能可靠恢复物理循环，`cycle` 留空并用 `physical_cycle_status` 明示，不以 event ordinal 或 Step 回退计数代替。
- 每个 RPT block 仅取第一条完整 C/20 放电作为 `dva_input_curves.csv` 输入。DVA 属于清洗流水线的 Stage 0 后置 enrichment；posterior 未生成时记录 `dva_status=pending_stage0`，不伪造 LLI/LAM。
- 经论文公式和 pickle 训练上下文核验，C/20、C/3、0.5C、1C 的真实完整恒流放电可作为 SBI 候选；第一条合格候选用于 inference，下一条独立候选用于 blind check。其他倍率 fail closed。论文未给出 driving profile 的 SBI 定量结果，因此 dynamic driving/power-driving 禁止进入。
- 曲线时间归零，并在完整持续时间上均匀插值到 100 点。
- 归一化与观测为：

$$t_{typ}=3600Q_{rated}DOD/|I|,\qquad t_n=t/t_{typ},\qquad V_n=(V-2.5)/1.7,\qquad y=\sqrt{t_n^2+V_n^2}.$$

- `Q_rated=3.5 Ah`，`I` 取恒流平台中位数；`observation_100.npy` 必须为 `(1,100)` 的 `float32`，DOD=1。论文的 5 mV Gaussian noise 仅加在模拟训练曲线上，实验观测不加人工噪声。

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
- VITO RPT 按真实 checkpoint（约 250 圈）进入 belief 更新。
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
