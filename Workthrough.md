# 当前任务

在 `feat/cccv-engine` 推进 Issue #31 的 Stage A CCCV 闭环（[验收定义](AGENTS.md#stage-a-cccv-闭环)）。**当前 Active Leader：Lead B（`antigravity / gemini-4-neon`）**，已获 Dispatcher 授权执行 **Wave 1 团队离线诊断阶段**（零新 Slurm 实算，独立 `test` 0/48 继续封存，冻结 `val6` 仅只读诊断不调参，Wave 3 控制/RL 原型暂不开启）。

## 冻结基线与待解问题

- Phase 3 冻结闭环（作业 `58964`）完成 12 个区间：M1、M2 各 12/12，M3 与联合各 9/12（`p1_6` 5/6，`val6` 4/6；`c60`/`c12`/`c26` 超差，`c30` 上界抵消）。[实跑证据](results/CCCV/README.md) · [实现与模型位置](Achieve.md)
- Issue #31 评论 #10 证实：1C 早期弯曲 $E_{10}$ 在 Phase 3（12/12）与 Phase 2B（24/24）均被显著低估，同协议过 RPT 9/9 实测首圈回升，c29 11D 热加载造成 −57.042 mAh 跳降，慢池扫描降级。须先离线对齐误差与松弛窗，再做数值收敛与热加载正交短窗检验。

## 已授权下一步（Wave 1 · 零新求解）

1. **Slice 1A（`codex / gpt-6-luna max`，只读代码）**：纯开发集 7D-B Stage-1/Stage-2/上界截断误差分解，输出至 `results/CCCV/stage_a_diagnostics/seven_d_error_audit/`。
2. **Slice 1B（`antigravity / gemini-4-hydrogen high`，只读代码）**：已有开发记录 1C 分段指标（$J$、$E_{10}$、前后段斜率、同/换协议分层）与 `raw/relaxation data/` 可用脉冲/松弛窗同源对齐，输出至 `results/CCCV/stage_a_diagnostics/one_c_and_relaxation_audit/`。
3. **跨家族只读盲审（`claudeAgent / claude-opus-5-5`）**：核验无 `test` 泄漏、无 `val6` 调参、口径一致与时间列合规后，冻结 Wave 2 小型正交 `CPUcompute` 实算清单提交 Dispatcher 拍板。

## 阻塞与边界

- 任何新增 `CPUcompute`/`GPUcompute` 实算（Wave 2）、修改 `configs/` 物理模型或启动 Wave 3 均须新授权。
- 当前 T3 `orchestrator_capabilities` 可用 `codex` / `claudeAgent` / `antigravity`（未暴露 `deepseek` / 独立 `argon`），Lead A 数值复核与阶段接任由 `codex / gpt-6.2-sol (xhigh)` 承担。
