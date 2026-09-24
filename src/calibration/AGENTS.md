# Calibration 规范（`src/calibration/`）

## 1. 职责

本模块负责两条严格分离的推断链：Stage 0 使用已有 SBI 模型识别 11 维新鲜电芯本征参数；Stage A 使用 VITO 25°C 诊断数据识别一组全体电芯共享的 7 维退化参数。

## 2. Stage 0：只做现有 posterior 推断

- 加载现有只读模型 `data/VITO_MJ1/inference_MJ1_new_200.pkl`（可由 CLI 覆盖路径但必须匹配已审计 SHA-256）；旧 `data/LG_MJ1/` 模型路径已不存在。不得重新训练、微调或替换 density estimator。
- 实测来源为 `data/VITO_MJ1/cleaned/cell_<id>/` 的 traces 和 metadata；DVA/SBI 曲线按测量 ID 读取。当前前置入口的 100 点输入与审计报告写 `results/sbi_lg_mj1/identification/cell_<id>/`，模型只读检查写其 `model/` 子目录，不复制原始曲线，不得污染 cleaned。
- 输入合同为 `(1,100)` `float32`；其构造由 `data/AGENTS.md` 定义。
- 每颗电芯生成 `50,000 × 11` posterior samples，并保存均值、标准差、分位数、协方差、相关矩阵和采样配置。
- 使用项目内隔离环境 `.venv-sbi-legacy`（Python 3.9、SBI 0.22、CPU-only PyTorch）原生加载 pickle；当前 `pp` 环境不得承担 legacy posterior 构建。
- `36930` 是失败/取消的 NUTS 探索，不能作为正式采样方案。入口先从真实曲线重建并核验 observation；本地模型训练协议未核验时 fail closed。论文的 MCMC 描述不证明 NUTS 是原始方法，也不授权以重训、裁剪或放宽 prior 修复 leakage。
- 已放行 §5 的 1C 原生 DirectPosterior 有限验证；prior 必须来自固定 pickle，不从作者 parameter_MJ1.py 重建并覆盖，尤其不能将 theta_p_init 下界从约 0.193 改为 0。显式选择 rejection/DirectPosterior，不响应库警告自动切换 MCMC/VI；不设置 NUTS 参数。输入来源、样本有限性/支持域、拒绝率/耗时与独立物理预测分别验收；小样本不调用强制 50,000 行的正式后验发布合同，不伪造或补齐样本数。
- 既往固定网络对照实验仅是输入/部署诊断，不是正式 posterior。其未提交的 pilot/适配器/输入 gate/密度统计代码、配置和测试，以及 input_audit/local_experiments 结果已移出活动目录作本地可恢复归档；不得将归档自动恢复为默认入口。原 pickle、已安装兼容环境和已有历史日志保留；当前清洗 milestone 不提供正式 SBI 采样入口。
- 当前开发里程碑为“SBI raw-flow BOL 初始化”：每颗 canonical observation 固定抽取 1,024 个 raw conditional-flow 候选，以逐维中位数发布 `sbi_raw_flow_center`；不作 rejection、不记录接受率。它直接作为 BOL/P2D 对比的 11D 初始参数，不重训、微调或替换模型。
- 第一条恒流数据候选用于 inference，第二条独立候选留作 blind check；C/20、C/3、0.5C、1C 为数据候选范围，训练覆盖仍待核验。当前 RMS 距离检查不得用来宣称任何倍率已验证。dynamic driving/power-driving episode 禁止进入。
- 十颗电芯进行分层后验汇总，保留 cell-level posterior 和 population posterior；下游按循环重新采样。
- `eps_s` 与 `theta` 仅由此 posterior 决定，任何 DVA/退化反演不得覆盖。
- VITO 清洗直接用固定 MJ1 OCP 与首条合格 C/20 建立 DVA 专用参考，再输出相对 LLI/LAM 标签；无需等待 Stage 0，也不能将诊断参考回写为 SBI 本征参数。

规范输出：

```text
results/sbi_lg_mj1/
├── cells/cell_<id>/{posterior_samples.npy,summary.json,correlation.npy,blind_check.json}
└── hierarchical/{population_posterior.npz,summary.json}
```

## 3. Stage A：7 维退化参数

25°C 十颗电芯共享以下 7 维参数：SEI diffusivity、SEI partial molar volume、dead-lithium decay、plating rate、positive LAM、negative LAM、negative cracking。SEI activation energy 和 negative-diffusivity activation energy 冻结到 45°C 阶段。

- 先验使用论文/源域的信息先验，再由 VITO 本地数据更新。
- Li et al. (2025) 7D prior 在 log10 坐标采用截断三角分布：Table-3 五耦合 best fit 为 mode，Zenodo `Full_Exp2_NC_SA` 扫描端点为 bounds。正/负 LAM target 是 `[s-1]` proportional term；negative cracking 采用论文 `kcr` 的显式温度函数。审计来源为 `results/degradation_priors/li2025_7d_source_audit.json`。
- 使用主动代理辅助贝叶斯标定，但最终 posterior 候选必须真实 P2D 验证。
- 五通道标定目标固定为 `[SOH,R,LLI,LAM_NE,LAM_PE]`。
- 五通道代码顺序固定为 `[soh_pct,resistance_ohm,lli_pct,lam_ne_pct,lam_pe_pct]`。生成器 `scripts/build_mj1_degradation_observations.py` 从十颗 canonical summary/audit view 原子发布 `results/degradation_calibration/lg_mj1_25c/observation_manifest/{observations.csv,manifest.json}`；每通道单独 mask 并保留测量 ID、源哈希、SBI center 与 BOL 状态。全部 RPT 保留，缺失 LLI/LAM 只能为空且 mask=false，禁止插值、补零、保持或跨记录转移；部分 DVA 三元组或未登记标签必须报错。
- mask-aware likelihood 对每颗 cell 分通道取首个有效 reference，R 转成 `value/reference-1`，SOH/LLI/LAM 转成 `value-reference`；Student-t NLL 只索引 mask=true 数据并先按通道有效数平均。注册合同固定 `ν=4`、观测 q95-q05 通道尺度与五通道等权；validation 为零 P2D 的观测/数学检查，不得描述为退化 posterior 或 P2D predictive 通过。
- `mj1_ageing_exposure.py` 分别计算 RPT 程序段之间、首个 RPT 前与最后 RPT 后 `phase=ageing` 的容量计数器正增量，按 measurement 隔离充/放电 Ah；前置与尾部结果不进入 RPT 间似然。测量首末跨度与最大内部采样空档另列，禁止跨稀疏样本用电流端点插值制造 Ah。逐 run 源行引用供后续 P2D 按原工况重放，不伪造 cycle。`mj1_resistance_protocol.py` 将首个有效 30 s 放电脉冲绑定到紧邻静置末点，实测和模拟都用同一 ΔV/ΔI 端点差。脉冲 SOC 未验证时保留为空；模拟值只有在匹配 RPT 脉冲前状态后才能参与联合似然。
- 十颗 exposure 审计共 132 个相邻 RPT 间隔、347,768 条 ageing run、128 条已选中放电脉冲；10 个间隔无 ageing run。Cell89 首个 RPT 前 2,777 条 run 为充/放电 381.18/381.48 Ah，Cell85 最后 RPT 后 469 条为 4.55/4.78 Ah，均不纳入 RPT 间拟合。RPT 间源计数器增量为充/放电 44,867.49/45,873.81 Ah。最长内部采样空档 17.23 天；128 个源端点 R 与 canonical summary 完全一致，未知空档不作为零电流或物理 cycle。
- 下游 `rpt_label` 依据首个源 RPT 前是否有 ageing run 给定显示偏移：Cell89 的源 `rpt_id=0` 显示 `RPT1`，其他电芯源 `rpt_id=0` 显示 `RPT0`。后续源段顺延；源 `rpt_id`、measurement ID 与 DVA published_records 不重编号。标签不等于物理检查完整性判断。
- 每通道先归一化；全局通道权重默认不动。若明确批准学习，只允许 logits→softmax + 弱正则，并与观测噪声尺度解耦。
- DVA 只提供相对 LLI/LAM 标签，不得被误用为本征参数反演。

## 4. 路径与失败策略

- 输入默认 `data/VITO_MJ1/cleaned/`。
- 输出使用 `results/sbi_lg_mj1/` 与 `results/degradation_calibration/lg_mj1_25c/`。
- 临时文件使用 `scratch/lg_mj1/`。
- 禁止将 Oxford/Kokam 设为默认输入；旧脚本只能作为显式 legacy 路径运行。
- 模型/数据缺失、shape 不符、曲线不独立或 P2D 验证失败时 fail closed。

## 5. 验证

最新执行授权：Cell78，种子 0/1/2，各 512 接受样本、60 秒/100,000 候选上限，单批 1,024、CPU 单线程；1C 主输入固定 t_typ=3600 s，原生 DirectPosterior 使用 pickle 内 prior。只放行有限诊断入口，不改变其他入口的正式发布 gate；此前预算待确认表述属于计划历史。超时/预算退出只保留诊断，不能补齐样本或改换采样器。

当前独立功能分支：`codex/mj1-sbi-identification`。新入口必须独立于旧 `sbi_engine.py` 重训练/裁剪流程，直接从 canonical 测量 ID 构造输入，不恢复已归档 pilot。官方训练/部署源码已核验到 1C 与 DirectPosterior 路径，但确切实验前处理仍有缺口；仅放行本节预算内验证，正式采样仍阻断，不能把输入准备、单测或有界调用通过称为参数辨识完成。

```bash
PYTHONPATH=src pytest tests/test_sbi.py \
  tests/test_hybrid_priors.py \
  tests/test_surrogate_calibration.py \
  tests/test_sequential_resume.py -v
```

新增实现必须先补测试，覆盖 pickle 兼容性、100 点输入、50k 采样、分层汇总、blind check 隔离与 7 维参数顺序。
