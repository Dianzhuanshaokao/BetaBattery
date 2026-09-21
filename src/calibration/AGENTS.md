# Calibration 规范（`src/calibration/`）

## 1. 职责

本模块负责两条严格分离的推断链：Stage 0 使用已有 SBI 模型识别 11 维新鲜电芯本征参数；Stage A 使用 VITO 25°C 诊断数据识别一组全体电芯共享的 7 维退化参数。

## 2. Stage 0：只做现有 posterior 推断

- 加载现有只读模型 `data/LG_MJ1/inference_MJ1_new_200.pkl`（可由 CLI 覆盖路径）；不得重新训练、微调或替换 density estimator。该历史路径只承载模型资产，不改变 VITO 数据根。
- 实测来源为 `data/VITO_MJ1/cleaned/cell_<id>/` 的 traces 和 metadata；DVA/SBI 曲线按测量 ID 读取。独立导出的 SBI 曲线、100 点缓存写 `results/sbi_lg_mj1/inputs/cell_<id>/`，不得污染 cleaned。
- 输入合同为 `(1,100)` `float32`；其构造由 `data/AGENTS.md` 定义。
- 每颗电芯生成 `50,000 × 11` posterior samples，并保存均值、标准差、分位数、协方差、相关矩阵和采样配置。
- 使用项目内隔离环境 `.venv-sbi-legacy`（Python 3.9、SBI 0.22、CPU-only PyTorch）原生加载 pickle；当前 `pp` 环境不得承担 legacy posterior 构建。
- `36930` 是失败/取消的 NUTS 探索，不能作为正式采样方案。入口先从真实曲线重建并核验 observation；本地模型训练协议未核验时 fail closed。论文的 MCMC 描述不证明 NUTS 是原始方法，也不授权以重训、裁剪或放宽 prior 修复 leakage。
- 既往固定网络对照实验仅是输入/部署诊断，不是正式 posterior。其未提交的 pilot/适配器/输入 gate/密度统计代码、配置和测试，以及 input_audit/local_experiments 结果已移出活动目录作本地可恢复归档；不得将归档自动恢复为默认入口。原 pickle、已安装兼容环境和已有历史日志保留；当前清洗 milestone 不提供正式 SBI 采样入口。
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
- 使用主动代理辅助贝叶斯标定，但最终 posterior 候选必须真实 P2D 验证。
- 五通道标定目标固定为 `[SOH,R,LLI,LAM_NE,LAM_PE]`。
- 每通道先归一化；全局通道权重默认不动。若明确批准学习，只允许 logits→softmax + 弱正则，并与观测噪声尺度解耦。
- DVA 只提供相对 LLI/LAM 标签，不得被误用为本征参数反演。

## 4. 路径与失败策略

- 输入默认 `data/VITO_MJ1/cleaned/`。
- 输出使用 `results/sbi_lg_mj1/` 与 `results/degradation_calibration/lg_mj1_25c/`。
- 临时文件使用 `scratch/lg_mj1/`。
- 禁止将 Oxford/Kokam 设为默认输入；旧脚本只能作为显式 legacy 路径运行。
- 模型/数据缺失、shape 不符、曲线不独立或 P2D 验证失败时 fail closed。

## 5. 验证

```bash
PYTHONPATH=src pytest tests/test_sbi.py \
  tests/test_hybrid_priors.py \
  tests/test_surrogate_calibration.py \
  tests/test_sequential_resume.py -v
```

新增实现必须先补测试，覆盖 pickle 兼容性、100 点输入、50k 采样、分层汇总、blind check 隔离与 7 维参数顺序。
