# cell 1 可达域七参数响应：38703已最终状态

CPUcompute/c5，4 CPU，14分22秒，Slurm COMPLETED / 0。用户批准的固定8候选全部最终状态，实际执行8次RPT100放电＋15次M循环；7候选完成两圈接受检查，负极LAM候选在M101锂量门拒绝后停止，未补跑M102。程序异常0次、替补0次。本次运行额度已用完，未用的1次M额度不可复用。

## 原实现下的有限扰动响应

基准M101/M102容量为3.1570035346 / 3.1534009162 Ah。步长为各自log10众数至上界的中点，数值不同，表中只描述各自有限扰动。

| 参数 | Δlog10 | ΔQ101 [Ah] | ΔQ102 [Ah] | 原接受状态 |
| --- | ---: | ---: | ---: | --- |
| sei_lithium_diffusivity | 0.5042115 | -4.250330e-03 | -7.470589e-03 | 两圈原检查通过 |
| inner_outer_sei_partial_molar_volume | 0.180718 | +1.431532e-03 | +2.713933e-03 | 两圈原检查通过 |
| dead_lithium_decay_constant | 0.69897 | -2.119278e-05 | -2.771397e-05 | 两圈原检查通过 |
| plating_rate_constant | 0.69897 | -7.770872e-04 | -6.964568e-04 | 两圈原检查通过 |
| positive_lam_rate | 4.762914 | -7.294063e-10 | -6.972992e-09 | 两圈原检查通过 |
| negative_lam_rate | 0.2733875 | — | — | M101锂量门拒绝 |
| negative_cracking_rate_factor | 2.138279 | -1.670574e-08 | -1.261314e-07 | 两圈原检查通过 |

负极LAM候选已完成RPT 2/2与M101 6/6事件且保存轨迹局部状态有效；M101反应锂余额−3.029878e−9 mol，超过原2e−9 mol门。拒绝原因是`reaction_lithium_amount_balance_failed`，无程序异常；未放宽门限或填造M102结果。

## 空间平均缺陷与适用限制

本机PyBaMM26.4.3的平均表达式忽略粒子变量的辅助电极域，可能把⟨ε_s c_s⟩和⟨c_s·dε_s/dt⟩拆成均值乘积。制造场离线检查报告0.800，直接有限体积积分为0.864。该缺陷与[上游Issue5810](https://github.com/pybamm-team/PyBaMM/issues/5810)及[已合并修复PR5813](https://github.com/pybamm-team/PyBaMM/pull/5813)一致。当前尚未定量隔离它对本次负极LAM拒绝的全部贡献，不能把原检查通过改称修正后守恒通过。

已实现项目内、单进程作用域的数学修复，安装文件不变，退出或异常时恢复原backend；乘积/变量分母、辅助域、项目正负极颗粒库存与LAM表达式检查通过。基准＋负极LAM的独立回归规则`configs/joule_mj1_7d_spatial_average_regression.json`已获批准并提交38704，[独立运行记录](../spatial_average_regression/README.md)已通过基准与负极LAM两候选的原两圈检查；最多2次RPT＋4次M，prior/solver/门限保持原值。

正极LAM的容量响应与已见基准跨运行差同量级；负极开裂的短期响应也很小。源脉冲R取点时间仍未知，本批未输出R预测、likelihood或7D posterior；不能从这八次短协议响应判断全寿命可辨识性。

## 证据与保留

[小型检查](response_audit.json)保留逐候选指标、拒绝、SHA核对和制造场证据；[来源清单](source_manifest.json)绑定执行时commit21a3c4c。原summary约1.1MiB、轨迹约388KiB保留本机；106个事件步骤/530个轨迹数组均已核对有限值、形状和递增时间。日志仍有Newton/linesearch与mxstep告警，留在`slurm_logs/mj1_7d_response-38703.out/.err`。原摘要与轨迹未改写。
