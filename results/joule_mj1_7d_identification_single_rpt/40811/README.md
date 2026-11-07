# 单 RPT 辨识（RPT400 + 逐圈容量历史）40811

**状态：experimental；描述性条件反演，无参数真值，不构成科学验收。** 输入是**一个 RPT 检查点**（RPT400）加已知 RPT100 锚点和逐个循环的容量历史；不使用 RPT200/300/500 的脉冲电阻，也不使用 Q–V 形状。

## 输入（11 维）

固定 19 维摘要的子集：

| 特征 | 来源 | 维数 |
| --- | --- | ---: |
| m_capacity_200/300/400/500 | 逐圈容量（不需要 RPT） | 4 |
| m_capacity_slope_200_300/300_400/400_500 | 逐圈容量 | 3 |
| rpt_capacity_400 | RPT400 | 1 |
| pulse_r_0p5c_mean_400 | RPT400 17 点 0.5C 脉冲 | 1 |
| pulse_r_0p5c_soc_span_400 | RPT400 0.5C SOC 跨度 | 1 |
| pulse_r_0p1c_mean_400 | RPT400 17 点 0.1C 脉冲 | 1 |

RPT100 锚点固定（11D draw 942 + 真实参考），不参与反演。RPT500 没有脉冲电阻；RPT200 没有 0.1C 脉冲；对应子集分别 10/8 维。

## 运行

- 作业 40811，CPUcompute/c10，COMPLETED/0:38。
- 合同：`configs/joule_mj1_7d_identification.json`（仓库默认关闭）；运行授权在仓库外 `joule_mj1_7d_single_rpt_identification.authorized.json`。
- 训练：42 个冻结候选；GP 验证 RMSE/基线 **0.396**。
- MCMC：20,000 步，burn-in 5,000，thin 5，接受率 0.138，保留 2,559 样本。
- 输出：`posterior_samples_log10.npy`（2,559 × 7）、`summary.json`、`provenance.json`。

## 后验与可辨识性

| 参数 | 后验均值 | 后验 sd | 先验 sd | 后验/先验 sd |
| --- | ---: | ---: | ---: | ---: |
| SEI Li diffusivity | −18.183 | 0.095 | 0.623 | **0.15** |
| SEI molar volume | −4.378 | 0.062 | 0.124 | **0.50** |
| dead-Li decay | −6.764 | 0.374 | 0.419 | 0.89 |
| plating rate | −9.628 | 0.392 | 0.419 | 0.94 |
| positive LAM | −14.253 | 2.136 | 2.303 | 0.93 |
| negative LAM | −11.286 | 1.973 | 2.295 | 0.86 |
| negative cracking | −23.536 | 0.782 | 1.103 | 0.71 |

与 19D 全 RPT 版本（40697）对比：

| 参数 | 40697 均值/sd | 40811 均值/sd | 差值 |
| --- | --- | --- | ---: |
| D_SEI | −18.190 / 0.064 | −18.183 / 0.095 | +0.007 |
| Ω_SEI | −4.416 / 0.040 | −4.378 / 0.062 | +0.038 |
| k_dead | −6.813 / 0.369 | −6.764 / 0.374 | +0.049 |
| k_plating | −9.609 / 0.385 | −9.628 / 0.392 | −0.019 |
| LAM_PE | −13.591 / 2.217 | −14.253 / 2.136 | −0.662 |
| LAM_NE | −11.505 / 2.074 | −11.286 / 1.973 | +0.220 |
| k_cr | −23.725 / 0.579 | −23.536 / 0.782 | +0.189 |

**结论：**
1. 一个 RPT400 + 逐圈容量历史可以复现 19D 版本的约束子空间：SEI 两维仍明显收窄（sd 比 0.15/0.50），cracking 中等（0.71）。
2. 额外 RPT 的主要作用是把 D_SEI/Ω_SEI/k_cr 的后验收紧约 26–35%；均值几乎不变。
3. dead-Li、plating、正/负 LAM 仍由先验主导（sd 比 0.86–0.94）。**单 RPT 不能辨识 LAM_NE/LAM_PE 的分配，也不能辨识镀锂/dead-Li 动力学**；需要 Q–V/dVdQ 或弛豫/CE 通道。
4. 这是条件后验，不是“用一个 RPT 得到完整 7D 参数”。

## 边界

`source_matched=false`、`parameter_truth_available=false`、`verdict_emitted=false`、`scientific_acceptance=false`；无 SBC/P2D；未定义 likelihood 的精确形式（对角 GP + working-error 投影）。

## 复现

```bash
RPT_CYCLE=400 sbatch slurm/joule_mj1_7d_identify_single_rpt.sbatch
```
