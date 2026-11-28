# 当前任务

## P0 Stage A 纠偏收口与下一波实算审批（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · 2026-11-29）

Stage A（`#5 / #15 / #31`）与 Stage B–F 双引擎合同及基础工程已落地合并至 `codex/mscc-engine`；`test=[22,43,66]` 保持 0 前向封存（`release_ready=false`，`configs/` 零改动，`parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`）。详情见 [Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)、[Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) 与 [Achieve](Achieve.md)。

### 已完成基线（2026-11-29）

1. **止损与资产边界**：`CPUcompute` 在途 `55693_[0-10]` 已 `scancel`（队列已空）；`t3-4e4b952d` 的 4 个遗留未提交文件已封存为独立归档分支 `issue-30-inbox-asym-stress-controls@a2be3d1`；旧 MSCC `v1..v5_rpt`、`B0`、`E1–E3`、`Direction A` 保留工程与同协议参考证据，退出 Stage A 实芯归因。
2. **协议与材料合同落地（Worker 1 `ec57060` → `e2b76d2` + Worker 2 `5c06eac` / `200a610` → `c5dde35` + 隔离修复）**：
   - [AGENTS.md](AGENTS.md) 已校准为：Stage A 按各芯真实历史 6 步两段 CCCV 执行，MJ1 注册材料明确为 `NMC811 / Gr–SiOx`（解禁 `equation_diagnostic.py` 中 `siox/silicon/composite` 误阻断并修正力学诊断口径），Stage B–F 中 CCCV 与 MSCC 两类控制引擎优先级平级。
   - [endpoint_initial_state.py](src/mscc_simulation/endpoint_initial_state.py) 抽出引擎无关准备层 `prepare_post_rpt_state`；[cccv_engine.py](src/mscc_simulation/cccv_engine.py) 与 [CLI](scripts/joule_mj1_cccv_interval.py) 实现连续历史 CCCV 闭环与严格来源核验（拒绝 MSCC 上游及非相邻/缺失历史检查点，override 路径禁导续接检查点）。
   - 全量 10 组回归（含 `test_documentation_layout.py` 与 CCCV/MSCC/endpoint 全套）已于合并后实跑通过 **`308 passed, 1 skipped`（`0` failed）**；`18/18` dev 检查点与 `L8` 导出 `rpt_500_checkpoint` 通过来源核验；两个已合并临时 worktree 已清理。
3. **`L8` 名义两段 CCCV 实跑验证（[joule_mj1_cccv_preflight_l8](results/MSCC/joule_mj1_cccv_preflight_l8/)）**：`cell_8 R400→500 (D)`、`B2 draw0` + 未标定 `B0 7D` 在 `CPUcompute` 全程跑通 `1 → 3 → 10 → 100 圈 + 完整两 mode RPT500`：`step_d` 完成 **`100/100` 圈 / `600/600` 命名事件**（总耗时 `724.71 s`，含 `RPT500` `38/144` `96.36 s`），Li/EC/体积最大残差 `9.162e-13 mol` / `3.469e-18 mol` / `0.0 m³`；起点重载 `-2.125 mAh`，100 圈探针衰减 `142.054 mAh`，终点 `RPT500` `2.909340` vs `3.005054 Ah`（`-95.714 mAh`），导出 `rpt_500_checkpoint` 可继续下一区间。

### 待人类拍板 / 下一步

1. **批准 Stage A 新一波基线与四项单因子机理对照（Lead A + Lead B 共识方案）**：
   - **切片 1（`10` 条 `10 圈 B0` 基线）**：6 颗 `train` 芯跨 3 RPT × 名义 `M/D/H`（`cell_60/R200 M`, `cell_77/R200 H`, `cell_33/R300 D`, `cell_47/R300 M`, `cell_8/R400 D` 复用 `step_c`, `cell_21/R400 H`）+ `cell_8/R400`、`cell_47/R300` 各 2 条同状态反事实协议分叉，核实真实两段 CCCV 下的容量衰减、电压窗口与 `M/D/H` 排序基准。
   - **切片 2（`L8/D` 四项单因子对照）**：① `prior_mode` 7D；② `+150 μL` 匹配储液；③ 对称 `log10 β_n = β_p = -8` 非对称应力速率校准核对；④ 引入基于 **Pegel 2022（Gr–SiOx 混合膨胀）+ Garrick 2024 + Sturm/Willenberg MJ1（~3.5 wt% Si）** 有来源单相有效 `v_eff(θ)` 复合力学（含零应力/线性等效/质量守恒单测）并与 CCCV 应力-LAM 遥测接线。
2. **Stage A 7D 再辨识入口扩展**：待切片 1/2 确认名义 CCCV 排序与 `Gr–SiOx` 有效力学后再评估是否对 `development` 子集重启 7D 敏感度与推理验证；`test=[22,43,66]` 暂保持封存。

入口：[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31) · [Issue #30](https://github.com/Dianzhuanshaokao/BetaBattery/issues/30) · [Issue #5](https://github.com/Dianzhuanshaokao/BetaBattery/issues/5) · [MSCC 索引](results/MSCC/README.md)
