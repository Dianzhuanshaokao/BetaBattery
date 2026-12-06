# 当前任务

在 `feat/cccv-engine` 推进 Issue #31 的 Stage A CCCV 闭环（[验收定义](AGENTS.md#stage-a-cccv-闭环)）。**当前 Active Leader：Lead B（`antigravity / gemini-4-neon`）**。**本轮 Wave 1 离线诊断 + Wave 2A 数值收敛归档已按门控收口**，Wave 2B 未触发（`0/12`），独立 `test` 0/48 继续封存，冻结 `val6` 禁调参，Wave 2C 与 Wave 3 保持关闭。

## 本轮已归档结论

- **Wave 1 离线诊断（跨家族盲审 `claude-opus-5-5` `PASS_WITH_CAVEATS`，0 P0 / 0 P1）**：7D-B 误差由 Stage-1 主导（57 dev 芯 LOO MAE 11.74 mAh；18 折双 LOO 等芯 MAE 11.83 mAh），候选 A/B 均恶化双 LOO，不进入 Wave 2C；1C 复现评论 #10 全部基准，可核实组 2 慢松弛尾段（`600–1798 s`，量程 ~2.0–3.5 mV）压降与实测 $J$ 控制 RPT 阶段后偏相关 `r=0.916–0.921`；锁定配对 `c29@RPT200` + `c14@RPT300`。
- **Wave 2A 数值收敛 8 路实跑（`59631_[0-7]` + `59639`，Lead A `gpt-6.2-sol xhigh` 终审签认）**：`gate_passed=false`、`wave2b_triggered=false`、`numerical_convergence_verified=false`（8/8 预算用尽、零重试；`59622` 0 秒日志路径失误已另行归档）。
  - 有效留档：B 档 4/4 完成 20/20 批 74/74 步锚定 RPT（~100 s/路，Li 残差 `≤9.69e-15 mol`、孔体积残差 `0`），Arm4 2/2 通过 10/10 尾态精确往返（`exact_roundtrip=true`，RPT 与 Arm1 差 `0.0 mAh`）；Arm3 2/2 通过 152→500 守恒有限体积重映射与单次显式 DAE 一致化（`alg_inf = 9.427e-11` / `6.674e-12`，`diff_unchanged=true`）。
  - 失败归因：B 档 4 路在首圈老化前因驱动读取不存在的 `engine.pending_handoff` 报错中止；S 档 4 路（统一 `atol=1e-14` 且关闭负极 `jtot` 分量容差）全部在 RPT 积分中触发 `IDA_ERR_FAIL`（负极 `jtot` 是合理嫌疑，但因多容差同改且缺逐变量误差日志，单因果未证实）。时间容差、网格与 10 圈重载收敛均仍为 `UNVERIFIED`。[结果索引](results/CCCV/README.md) · [成果总览](Achieve.md)

## 下一项待授权（Lead A 最小数值与工程处方）

- 隔离保留未合入的 `feat/wave2a-convergence @ ec6a94b`（位于 `.t3/worktrees/BetaBattery/t3-06bec939-58b6a62a69d16d6f`），待新预算授权后：① 修复驱动两处 handoff 读取（复用引擎快照 `.handoff`）；② 首个 S 档对照保持 `rtol=1e-9`、基础 `atol=1e-14` 及现行求根容差，仅按 `y_slices` 变量名在粗/细网与 CC/CV 模型上动态恢复负极 `jtot` 分量 `atol=1e-10`（CV 电流保持 `1e-14`），先复核原失败批次再执行完整 2A 门控。

## 阻塞与边界

- 新一轮 `CPUcompute` 实算预算、Wave 2B 重开、修改 `configs/` 或合入 `feat/wave2a-convergence` 均须 Dispatcher 新授权。
- 严禁触碰独立 `test`（0/48）或用 `val6` 调参；`release_ready=false, parameter_truth_available=false, verdict_emitted=false`。
