# 当前任务

在 `feat/cccv-engine` 推进 Issue #31 的 Stage A CCCV 闭环（[验收定义](AGENTS.md#stage-a-cccv-闭环)）。**当前 Active Leader：Lead B（`antigravity / gemini-4-neon`）**。**Wave 1 离线诊断已收口**（跨家族盲审 `claude-opus-5-5` 结论 `PASS_WITH_CAVEATS`，0 P0 / 0 P1），现等待 Dispatcher 审批 **Wave 2 小型正交 `CPUcompute` 短窗实算清单**；独立 `test` 0/48 继续封存，冻结 `val6` 禁调参，Wave 3 控制/RL 原型暂不开启。

## Wave 1 已交付结论（零新求解）

- **7D-B 误差分解（Slice 1A）**：57 dev 芯 / 170 区间 Stage-1 LOO MAE **11.74 mAh**（最大 77.64）；18 折双 LOO 等芯 MAE **11.83 mAh**（Stage-1 项 13.67 vs 截断 2.17 vs Stage-2 代理 2.11）。候选 A（协议切换旗标）与候选 B（Stage-2 归一化 `log10(D_sei)` 轴）在纯 dev 双 LOO 上均恶化（+0.62 / +0.53 mAh），**均不进入 Wave 2C**。
- **1C 分段与松弛窗对齐（Slice 1B）**：精确复现评论 #10 全部基准；57 dev 芯 228 段中位 $J=+27.83$、$E_{10}=12.66$ mAh；108 原始松弛文件确认 `0..901` 有效时钟、行 `902..1501` 缺钟、RPT500 缺 SOC 表；可核实组 2 慢松弛尾段（`600–1798 s`，量程 ~2.0–3.5 mV）压降与实测 $J$ 在控制 RPT 阶段后偏相关仍达 **`r=0.916–0.921`**（留一法稳健）。
- **冻结配对样本**：`c29@RPT200`（`DDMMD` D→M）+ **`c14@RPT300`（`DMDDD` 纯 D 同协议，复用既有 `exp_a_rpt_fork/c14_300` 与 `pilot_1b_b3_forensic`）**。[结果索引与诊断详情](results/CCCV/README.md) · [成果总览](Achieve.md)

## 待批下一步（Wave 2 · 小型正交 `CPUcompute` 短窗实算）

固定 7D、短窗（10 圈 + 边界 RPT）、去重已有法医资产、按门控串联，**本轮不开 Wave 2C**：
1. **Wave 2A（数值收敛三联检，8 条短窗：`c29@RPT200` ×4 + `c14@RPT300` ×4）**：基准复现、严时间/代数容差（`rtol=1e-9, atol=1e-14, root_tol=1e-12`）、加密网格（`10/6/10 + 20/20`，同历史或守恒重映射）、连续推进 vs 检查点重载。**硬分叉门**：若数值偏差与实测 $E_{10}$/$J$ 同量级则停修离散/续接；若远小于实测（如 `<1 mAh`）则进 2B。
2. **Wave 2B（11D 热加载拆解 + 多 M1 后验分散度，12 条短窗）**：`c29@RPT200` 补 2 条热加载拆解臂（`c14` 已有三臂不重跑）+ `c29`/`c14` 各 5 个独立 M1 合格（`<5 mAh`）条件 11D 后验候选跑 10 圈与松弛/脉冲残差对照，判定优先增强 11D 观测选参还是试探可逆物理。

## 阻塞与边界

- Wave 2 涉及新增 `CPUcompute` 实算预算与阶段边界（可选切 Lead A `codex / gpt-6.2-sol xhigh` 主控复杂数值任务），须获 Dispatcher 明确授权后启动。
- 严禁触碰独立 `test`（0/48）、严禁对 `val6` 调参或改写 `configs/` 冻结物理参数。
