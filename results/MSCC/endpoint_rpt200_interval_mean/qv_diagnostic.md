# RPT200 0.1C Q–V 误差分解（cell 1，interval posterior mean）

本报告是只读诊断：仅用 numpy 读取已有结果数组，不修改 11D/7D、prior、solver 或端点映射，不运行 P2D。它不证明参数真值、可辨识性或模型适用性。

输入：
- `results/MSCC/endpoint_rpt200_interval_mean/interval/validation_summary.json`（校正后 `continuation.qv_diagnostic`）
- `results/MSCC/endpoint_rpt200_interval_mean/interval/summary.json`（interval `rpt_comparisons["200"]`）
- `data/LG_MJ1/observations/cell_1/rpt_200/observation_qv.npy`（与 summary 中 observed 编码逐位一致）

## 结论先行

- 31.97 mV **不是**容量/起点偏置主导。常数偏置只占 MSE 的 **3.1%**；去掉常数+线性趋势后仍剩 **30.49 mV RMS（占 MSE 91.0%）**。
- 误差是**局部形状误差**：归一化容量 `x≥0.85`（V≲3.4 V）的末端膝部贡献 **78.97%** 的 MSE。模型在 3.4→3.0 V 区间系统性偏高（+52…+70 mV），随后在 2.98→2.5 V 又偏低（−57 mV）；膝部在归一化容量轴上向右移约 **+0.023（约 +72 mAh @3.2 V，扣除容量尺度后）**。
- 容量尺度不进入报告的 RMSE 定义（两端都按各自容量归一化），容量本身单独判定且通过（1.52% ≪ 10%）。若改按绝对电量对齐，RMSE 反而恶化到 **61.16 mV**，说明容量尺度在绝对电量意义上是额外的真实误差，但不是 31.97 mV 这个判据的成因。
- 端点显式校正把容量误差从 52.586 降到 47.577 mAh，但使整曲线 RMSE **变差 0.81 mV**（31.161→31.967）；它不是本误差的修复手段。
- 30 mV 判据按定义**未通过**（31.97 > 30，超 6.6%），但属于**边缘、局部失败**：去掉末端 2 个采样点仍为 30.13 mV，去掉末端 5 个点则为 26.06 mV。不应据此放行，也不应事后降低阈值。

## 指标定义（避免误读）

`summary.json` 的 `rpt_qv_rmse_v` 由 `resample_qv` 在**各自容量的归一化 Q 轴**上逐点相减得到；模型和实测编码 Q 都是各自绝对 Q 的均匀 100 点，因此索引 `i` 等于各自容量的 `i/99` 比例。所以 31.97 mV 是**归一化容量上的形状 RMSE**，容量尺度被规则本身消去。校正曲线的“电压 RMSE 31.9668 mV”等于编码 V 通道 RMSE ×1.7；本次复算与发布值完全一致（编码合并 RMS 0.014413463924）。

## 1. 总体分解

| 量 | 校正后 | interval | 说明 |
| --- | ---: | ---: | --- |
| 全曲线 RMSE | **31.9668 mV** | 31.1608 mV | interval 复算 31.160832，与 summary 31.160852 差 2e-5 mV（浮点/重采样） |
| 平均偏置 (model−obs) | +5.598 mV | +8.530 mV | 只占 MSE **3.1%** |
| 残差标准差 | 31.473 mV | 29.971 mV | 波动主导 |
| 常数+线性趋势 RMS | 9.598 mV | 11.064 mV | 占 MSE **9.0%** |
| 去趋势后非线性形状 RMS | **30.492 mV** | 29.130 mV | 占 MSE **91.0%** |
| 线性趋势 | a=−7.772, slope=+26.740 mV/整Q | | 早段偏低、末段偏高的缓变 |
| 排除首点 (i=0) | 32.096 mV | | 首点不是误差来源 |
| 排除 `x≥0.98`（末 2 点） | 30.127 mV | | 仍超 30 mV |
| 排除 `x≥0.95`（末 5 点） | 26.061 mV | | 低于 30 mV |

## 2. 容量与起点容量

| 量 | 模型 | 实测 | 差 | 相对误差 |
| --- | ---: | ---: | ---: | ---: |
| RPT100 容量 | 3.213297 Ah | 3.194710 Ah | +18.587 mAh | 0.5818% |
| RPT200 interval | 3.191404 Ah | 3.138818 Ah | +52.586 mAh | 1.6754% |
| RPT200 校正后 | 3.186395 Ah | 3.138818 Ah | **+47.577 mAh** | **1.5158%** |
| 100→200 模型容量变化 | −21.892 mAh | | | |
| 100→200 实测容量变化 | −55.892 mAh | | 变化误差 34.000 mAh | |

`summary.json` 里的 `start_capacity_bias_ah=0.018587` 是 **RPT100 起点的**偏差，不是 RPT200 的容量偏差；RPT200 的模型−实测差是上表的 +47.6/+52.6 mAh。容量相对误差均通过 10% 开发判据。模型的 100 圈容量损失比实测少约 34 mAh，说明区间退化斜率偏弱；这属于容量/斜率项，不进入归一化 Q–V RMSE。

## 3. 区域分解（校正后 / interval，按归一化容量）

| x 区间 | n | RMSE 校正/interval (mV) | 偏置 校正/interval (mV) | MSE 占比（校正） |
| --- | ---: | ---: | ---: | ---: |
| [0.00,0.10) | 10 | 24.33 / 28.80 | +20.82 / +26.19 | 5.79% |
| [0.10,0.25) | 15 | 7.99 / 11.10 | +5.42 / +9.81 | 0.94% |
| [0.25,0.40) | 15 | 21.25 / 18.79 | −16.73 / −13.60 | 6.63% |
| [0.40,0.55) | 15 | 20.59 / 17.49 | −18.61 / −15.48 | 6.23% |
| [0.55,0.70) | 15 | 7.45 / 8.34 | +6.34 / +7.56 | 0.82% |
| [0.70,0.85) | 15 | 6.55 / 6.25 | +5.56 / +4.75 | 0.63% |
| [0.85,0.95) | 10 | 65.60 / 64.31 | +52.46 / +51.72 | **42.11%** |
| [0.95,0.98) | 3 | 90.23 / 95.91 | +70.39 / +85.79 | **23.90%** |
| [0.98,1.00) | 2 | 81.37 / 56.95 | −56.88 / −39.61 | **12.96%** |

宽区间 MSE 占比：`x<0.10` 5.79%，中段 `0.10≤x<0.85` **15.24%**，末端 `x≥0.85` **78.97%**。

- **中压区形状**：0.25–0.55 区间偏置约 −17…−19 mV，而 0.55–0.70 转为 +6 mV、0.10–0.25 为 +5 mV；符号交替说明是约 15–21 mV 的曲率/平台形状差异，不是常数偏移。
- **末端/膝部**：模型在 3.4→3.0 V 偏高 +52…+70 mV，过膝后（<2.98 V）转为偏低 −57 mV，即膝部位置和陡度不匹配，而不是容量整体平移。

## 4. 绝对电量交叉点（区分容量尺度与形状）

`dQ` 为同一电压下模型−实测的绝对放电量；`cap-only dQ` 是“若只有总容量 +47.6 mAh、形状相同”时的预期差；`shape dQ` 是扣除容量尺度后的形状差；`dx` 是归一化容量轴上的交叉点位移。

| V | Q模型 (mAh) | Q实测 (mAh) | dQ | cap-only dQ | shape dQ | dx |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.1 | 189.4 | 86.2 | +103.1 | +1.3 | +101.8 | +0.0320 |
| 4.0 | 594.6 | 581.4 | +13.2 | +8.8 | +4.4 | +0.0014 |
| 3.9 | 904.2 | 899.5 | +4.7 | +13.6 | −8.9 | −0.0028 |
| 3.8 | 1170.3 | 1250.4 | −80.1 | +19.0 | −99.1 | −0.0311 |
| 3.6 | 2046.6 | 1968.6 | +78.0 | +29.8 | +48.2 | +0.0151 |
| 3.4 | 2798.7 | 2709.5 | +89.2 | +41.1 | +48.1 | +0.0151 |
| 3.2 | 3066.5 | 2949.6 | +116.9 | +44.7 | +72.2 | +0.0227 |
| 3.0 | 3113.8 | 3060.1 | +53.7 | +46.4 | +7.4 | +0.0023 |
| 2.8 | 3142.7 | 3109.9 | +32.8 | +47.1 | −14.3 | −0.0045 |
| 2.6 | 3171.3 | 3129.1 | +42.2 | +47.4 | −5.2 | −0.0016 |

模型在 3.8–3.2 V 之间比实测多放出约 **197 mAh**（+48.2 与 −99.1 之差的量级），即中压平台“更平/更长”，随后才出现膝部。这不是一个全局水平平移：最优刚性 x 平移仅 −0.0010（−3.1 mAh），RMSE 只从 31.97 降到 31.74 mV。

## 5. 端点校正的影响（校正后 − interval 模型）

| 量 | 值 |
| --- | ---: |
| 容量变化 | −5.009 mAh（3.191404→3.186395 Ah） |
| 容量误差 | 52.586→47.577 mAh（1.6754%→1.5158%） |
| 曲线差 RMS | 5.93 mV（均值 −2.93 mV） |
| 全曲线 RMSE | 31.161→31.967 mV（**+0.806 mV**） |
| 区域影响 | 早段改善约 3–4.5 mV；中段 0.25–0.55 恶化 +2.5/+3.1 mV；末 2 点恶化 +20.6/+24.4 mV RMS |
| 首点 V(0) | 校正 4.183200 V，实测 4.197432 V，interval 4.194461 V（校正把首点偏差从 −2.97 拉到 −14.23 mV） |
| 末段两点残差 | x=0.98: 校正 −6.40 mV / interval +26.99 mV；x=0.99: 校正 −115.06 mV / interval −80.52 mV |

校正整体把曲线略往下移（尤其末段和首点），早期残差为正时略有帮助、中段残差为负时反而恶化，末端膝部又把 0.99 点推得更低；净效果是容量误差改善、RMSE 轻微变差。校正 RMS 5.93 mV 与 RMSE 变化 0.81 mV 的差异来自正负抵消。

## 6. 起点/初始电压

- 首点模型−实测：校正 **−14.23 mV**，interval −2.97 mV；实测首点 4.197432 V，模型 4.183200 V。
- 实测在首个 1% Q 内下降 **−72.96 mV**，模型仅 −26.11 mV（interval −27.84 mV）。实测 Q=0 行不是已确认的 OCV/加载事件，该首点更像采样/准备伪影，不应解释为物理初态偏差。
- 删除首点后 RMSE 变为 32.096 mV（略差），因此首点不是 31.97 mV 的成因。

## 主要误差项与判据判断

**主导项：末端膝部/中压平台的非线性形状错配**（`x≥0.85` 占 78.97% MSE；去常数+线性后仍占 91.0%）。容量/起点偏置和容量尺度都不是主导项：偏置只占 3.1%，容量尺度在归一化判据中按定义贡献为 0。31.97 mV 应判定为**按定义失败（边缘、局部失败）**：容量判据通过、中压平台约 15–21 mV，但末端 5 个陡降采样点把全曲线 RMSE 推过 30 mV；去掉末 2 点仍有 30.13 mV。既不能称为通过，也不应事后放宽 30 mV 或按残差挑选采样点。

## 建议（不实施）

1. **不要**为了这条曲线去调 11D/7D、prior 或端点映射。误差是局部电压形状而非标量偏置/容量，按残差反推参数会越界，也不能构成参数真值。
2. 若要做科学改进，目标应是中压平台到末端膝部的电压形状（电极配平/固定 MJ1 OCP 平台表示/端点 `eps_s`-`theta` 状态），这属于需用户确认的科学选择，并须独立正向验证；本次显式端点校正已证明“只改容量/端点标量”不能修复，反而略增 RMSE。
3. 工程/求解器接口无需改动：链路完成，容量判据通过，失败前置作业记录保留。
4. 若要把 30 mV 当作正式判据，应在合同中**预先**明确指标定义（是否包含未确认的 Q=0 加载首行、末端重采样点的处理、是否按区域报告），而不是在看到结果后排除末端点；当前结论应保留为 `passes_curve_criteria: false`，并同时登记区域分解。
5. 不声称参数真值、11D/7D 可辨识性或模型适用性。

## 精确分析命令

在仓库根目录运行（只读，numpy + json，无 P2D）：

```bash
cd /home/zxsun/BetaBattery && python -I - <<'EOF'
import json, numpy as np
R = "results/MSCC/endpoint_rpt200_interval_mean/interval/"
val = json.load(open(R + "validation_summary.json"))
sm  = json.load(open(R + "summary.json"))
q   = val["continuation"]["qv_diagnostic"]
c100, c200 = sm["rpt_comparisons"]["100"], sm["rpt_comparisons"]["200"]
mc = np.asarray(q["model_encoded_qv"], float)
ob = np.asarray(q["observed_encoded_qv"], float)
im = np.asarray(c200["simulated_qv_encoded"], float)
Vm, Vo, Vi = 2.5 + 1.7*mc[:,1], 2.5 + 1.7*ob[:,1], 2.5 + 1.7*im[:,1]
cm, ci, co = mc[-1,0]*3.5, im[-1,0]*3.5, ob[-1,0]*3.5
x = np.linspace(0, 1, 100); d = Vm - Vo; di = Vi - Vo
print("CAPACITY")
print(f"RPT100 model/real {c100['model_capacity_ah']:.6f}/{c100['real_capacity_ah']:.6f} bias {(c100['model_capacity_ah']-c100['real_capacity_ah'])*1e3:+.3f} mAh rel {c100['capacity_relative_error']*100:.4f}%")
print(f"RPT200 interval {ci:.6f}/{co:.6f} bias {(ci-co)*1e3:+.3f} mAh rel {c200['capacity_relative_error']*100:.4f}%")
print(f"RPT200 corrected {cm:.6f}/{co:.6f} bias {(cm-co)*1e3:+.3f} mAh rel {(cm-co)/co*100:.4f}%")
print(f"model change {ci-c100['model_capacity_ah']:.6f} obs change {co-c100['real_capacity_ah']:.6f} err {c200['capacity_change_abs_error_ah']*1e3:.3f} mAh")
print("\nRMSE")
print(f"corrected full {np.sqrt(np.mean(d**2))*1e3:.4f} mV bias {d.mean()*1e3:+.3f} std {d.std()*1e3:.3f}")
print(f"interval  full {np.sqrt(np.mean(di**2))*1e3:.4f} mV bias {di.mean()*1e3:+.3f} std {di.std()*1e3:.3f}")
print(f"encoded combined {np.sqrt(np.mean((mc-ob)**2)):.9f}; corrected V-channel*1.7 {np.sqrt(np.mean((1.7*(mc[:,1]-ob[:,1]))**2))*1e3:.4f} mV")
print(f"bias^2 share {100*d.mean()**2/np.mean(d**2):.1f}%")
A = np.column_stack([np.ones(100), x]); coef = np.linalg.lstsq(A, d, rcond=None)[0]; res = d - A@coef
print(f"linear trend a={coef[0]*1e3:+.3f} slope={coef[1]*1e3:+.3f} mV/fullQ trendRMS={np.sqrt(np.mean((A@coef)**2))*1e3:.3f} residualRMS={np.sqrt(np.mean(res**2))*1e3:.3f} ({100*np.mean((A@coef)**2)/np.mean(d**2):.1f}% of MSE)")
print(f"exclude index0 {np.sqrt(np.mean(d[1:]**2))*1e3:.3f} mV; exclude x>=0.98 {np.sqrt(np.mean(d[x<0.98]**2))*1e3:.3f} mV; exclude x>=0.95 {np.sqrt(np.mean(d[x<0.95]**2))*1e3:.3f} mV")
print("\nREGIONS corrected/interval")
edges = [0,.10,.25,.40,.55,.70,.85,.95,.98,1.0]; Mc = np.sum(d**2)
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (x >= lo) & (x < (hi if hi < 1 else 1.0001))
    print(f"[{lo:.2f},{hi:.2f}) n={m.sum():2d} RMS {np.sqrt(np.mean(d[m]**2))*1e3:6.2f}/{np.sqrt(np.mean(di[m]**2))*1e3:6.2f} bias {d[m].mean()*1e3:+7.2f}/{di[m].mean()*1e3:+7.2f} share {np.sum(d[m]**2)/Mc*100:5.2f}%")
print("broad MSE share:", [(f"{lo}-{hi}", f"{np.sum(d[(x>=lo)&(x<hi)]**2)/Mc*100:.2f}%") for lo, hi in [(0,.1),(.1,.85),(.85,1.01)]])
print("\nABSOLUTE-Q")
Vabs = np.interp(x*co/cm, x, Vm); da = Vabs - Vo
print(f"abs-Q aligned RMSE {np.sqrt(np.mean(da**2))*1e3:.2f} mV bias {da.mean()*1e3:+.2f}; stretch effect RMS {np.sqrt(np.mean((Vabs-Vm)**2))*1e3:.2f} mV")
print("\nCROSSINGS V | Qm Qo dQ cap-only shape | dx")
def cx(V, t):
    i = np.where(V <= t)[0]
    if not len(i): return np.nan
    j = i[0]
    return 0.0 if j == 0 else x[j-1] + (t - V[j-1])/(V[j] - V[j-1])*(x[j] - x[j-1])
for t in [4.1,4.0,3.9,3.8,3.6,3.4,3.2,3.0,2.8,2.6]:
    xm, xo = cx(Vm, t), cx(Vo, t); caponly = xo*(cm-co)*1e3
    print(f"{t:.1f} {xm*cm*1e3:7.1f} {xo*co*1e3:7.1f} {(xm*cm-xo*co)*1e3:+7.1f} {caponly:+7.1f} {(xm*cm-xo*co)*1e3-caponly:+7.1f} {xm-xo:+.4f}")
print("\nCORRECTION EFFECT")
dc = Vm - Vi
print(f"RMS {np.sqrt(np.mean(dc**2))*1e3:.2f} mV mean {dc.mean()*1e3:+.2f}; cap delta {(cm-ci)*1e3:+.3f} mAh")
for i in [0,1,95,96,97,98,99]:
    print(f" idx {i:2d} x={x[i]:.3f}: corr-int {dc[i]*1e3:+7.2f} mV; residual corrected {d[i]*1e3:+7.2f} vs interval {di[i]*1e3:+7.2f}")
print(f"V(0): corrected {Vm[0]:.6f} obs {Vo[0]:.6f} interval {Vi[0]:.6f}; drop first 1% Q obs {(Vo[1]-Vo[0])*1e3:+.2f} corrected {(Vm[1]-Vm[0])*1e3:+.2f} interval {(Vi[1]-Vi[0])*1e3:+.2f} mV")
g = np.linspace(-.03, .03, 601); srm = np.array([np.sqrt(np.mean((np.interp(np.clip(x-s,0,1), x, Vm)-Vo)**2)) for s in g]); k = srm.argmin()
print(f"optimal constant x-shift {g[k]:+.4f} ({g[k]*co*1e3:+.1f} mAh) RMSE {srm[k]*1e3:.2f} vs {np.sqrt(np.mean(d**2))*1e3:.2f} mV")
EOF
```
