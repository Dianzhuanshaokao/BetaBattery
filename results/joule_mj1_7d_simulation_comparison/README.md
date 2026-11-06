# 11D+7D 仿真 vs 真实 cell 1：可视化对比

**状态：描述性图表，不是 posterior coverage，也不是科学验收。** 数据来自辨识 40697 的后验前向（candidate 401 q10、402 q90；均值 draw 400 数值失败），先验带为 40543/40614 的 50 个完成先验 draw 的 5–95% 区间。

## 图与结论

| 图 | 内容 | 主要结论 |
| --- | --- | --- |
| [capacity_fade.png](capacity_fade.png) | 每圈容量与 RPT 容量相对 RPT100 的变化 | 模型在 RPT500 的衰减比实测少；实测每圈容量在 RPT 圈有跳变（RPT 协议切换），模型曲线平滑 |
| [rpt_qv.png](rpt_qv.png) | 5 次 RPT 的 0.1C 完整 CC-CV Q–V | 曲线整体重合；差异主要在末端容量与约 ±50 mV 的电压形状 |
| [rpt_qv_delta.png](rpt_qv_delta.png) | 同一 Q 网格上的 V_sim − V_real | 0–2.75 Ah 内残差约 −50…+30 mV；RPT400/500 中段系统性偏低约 30–50 mV |
| [pulse_resistance.png](pulse_resistance.png) | 0.5C 脉冲电阻绝对值 vs SOC | **模型整体比实测低约 11 mΩ（0.029–0.032 vs 0.040–0.043 Ω）**；差分摘要会抵消这个偏移 |
| [pulse_resistance_delta.png](pulse_resistance_delta.png) | 同 SOC 下 R(target) − R(RPT100) | 模型预测 +1–3 mΩ 的电阻增长，实测仅 0–0.6 mΩ —— 与 19 维摘要的 −1.76σ 一致 |
| [residuals.png](residuals.png) | 19 维摘要残差（观测 − 后验前向） | RPT400/500 容量 −2.15/−2.73σ；0.5C RPT200 脉冲均值 −1.76σ；其余 \|z\| < 1.5 |
| [posterior_marginals.png](posterior_marginals.png) | 后验 vs 先验边际 | SEI 两维明显收窄；LAM 两维仍接近先验 |

## 读图注意

1. **脉冲电阻绝对值偏移不在 likelihood 内**：注册的 488D 摘要使用 target − reference 的差分，RPT100 的共同偏移被抵消；因此绝对 R 的 ~11 mΩ 差异不会进入反演，也不应被解释为已识别。差分后的增长才是被约束的量，见 `pulse_resistance_delta.png`。
2. **RPT 末端容量差异**：`rpt_qv_delta.png` 截到 2.75 Ah，避免把“曲线在不同容量处结束”误读为电压形状误差；容量终点差异看 `capacity_fade.png` 与残差图。
3. **实测每圈容量的 RPT 跳变**：实测 retention 在 RPT 圈切换协议，曲线出现尖峰；模型每圈容量是名义 M 循环，不含这一采样效应。比较趋势，不比较尖峰。
4. **两个后验 draw 几乎重合**：q10/q90 沿 LAM 正极率轴分开，但该轴对瞬时 Q–V 影响很小；参数后验宽度不等于预测宽度。
5. **颜色**：真实=蓝，posterior q10=橙实线，q90=绿虚线，先验带=灰，残差负值=红；线型是颜色之外的二级编码。

## 复现

```bash
PYTHONPATH=src:. python scripts/joule_mj1_7d_simulation_comparison.py
```

脚本只读 `data/LG_MJ1/observations/cell_1/`、`results/joule_mj1_7d_posterior_forward/40697/forward/` 与 50 个先验候选的 summary/trajectory 文件，不运行 DFN、不改变任何科学合同。
