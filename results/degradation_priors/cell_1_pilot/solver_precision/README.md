# 近零镀锂状态的高精度诊断

本目录保持`solver_scale/`的11D draw、7D物理参数、100圈机理初态、PyBaMM镀锂变量尺度`0.1 mol/m³`和名义RPT→M协议，只把Casadi safe容差从`rtol=1e-5`/`atol=1e-8`收紧到`rtol=1e-7`/`atol=1e-12`。上一分支RPT全程非负，M101的最小镀锂浓度为`−2.95e-9 mol/m³`；本次检查越零是否随求解精度收敛到非负门以内。未裁剪、重置或借用任何镀锂状态，也未应用外部干涸反馈。

[`lithium_balance_audit.json`](lithium_balance_audit.json)是从本目录两份SHA核验的保存状态读取LAM累计状态，再与已有`summary.json`中的颗粒/电解液库存和SEI/镀锂损失对账。RPT100和M101的库存减机理残差分别为`−2.07e−10`、`−1.60e−9 mol`。这只检查PyBaMM内部锂账，不包含EC、外部储液区或镀锂非负状态的验收。
