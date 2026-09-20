# Calibration 规范（`src/calibration/`）

## 1. 职责

本模块负责两条严格分离的推断链：Stage 0 使用已有 SBI 模型识别 11 维新鲜电芯本征参数；Stage A 使用 VITO 25°C 诊断数据识别一组全体电芯共享的 7 维退化参数。

## 2. Stage 0：只做现有 posterior 推断

- 加载现有只读模型 `data/LG_MJ1/inference_MJ1_new_200.pkl`（可由 CLI 覆盖路径）；不得重新训练、微调或替换 density estimator。该历史路径只承载模型资产，不改变 VITO 数据根。
- 输入来自 `data/VITO_MJ1/cleaned/schema_v2/vito_4tu_2021/cells/cell_<id>/observation_100.npy`。
- 输入合同为 `(1,100)` `float32`；其构造由 `data/AGENTS.md` 定义。
- 每颗电芯生成 `50,000 × 11` posterior samples，并保存均值、标准差、分位数、协方差、相关矩阵和采样配置。
- 第一条合格的真实倍率恒流曲线用于 inference，第二条独立曲线只做 posterior predictive blind check；当前允许 C/20、C/3、0.5C、1C，其他倍率 fail closed。dynamic driving/power-driving episode 禁止进入，但 driving 电芯的独立恒流 RPT 不受此禁令影响。
- 十颗电芯进行分层后验汇总，保留 cell-level posterior 和 population posterior；下游按循环重新采样。
- `eps_s` 与 `theta` 仅由此 posterior 决定，任何 DVA/退化反演不得覆盖。
- VITO 原始清洗先按 RPT block 选择 source-row 最早的完整 C/20 放电写入 `dva_input_curves.csv`。Stage 0 posterior 完成后，DVA 作为清洗流水线的 enrichment 执行；缺少 posterior 时状态为 `pending_stage0`，不得填充零值或运行自由窗口拟合。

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

- 输入默认 `data/VITO_MJ1/cleaned/schema_v2/vito_4tu_2021/`。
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
