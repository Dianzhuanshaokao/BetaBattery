# 当前任务

## Issue #33 第五轮（科学主线）

Issue #33 第五轮 `issue33-r5-start-anchor-j-and-early-1c` 首轮诊断与预登记评分基础设施已完成。本 worktree 新增只读源/检查点审计和评分 CLI；60492 基线已复核，预登记六芯仅核对动作码、Retention 圈号行和 Q–V 记录存在性。

- 主树结果：[源与状态审计 JSON](results/CCCV/issue33_digital_twin/round5/round5_source_and_state_audit.json)、[60492 评分复核 JSON](results/CCCV/issue33_digital_twin/round5/round5_60492_scorer_check.json)、[首轮诊断报告](results/CCCV/issue33_digital_twin/round5/round5_round1_diagnostic_report.md)。
- 60492 的 0.1C 起/终误差、1C 曲线、J、raw Q1−Q10、冻结 Wave E10、斜率和曲率均由原始归档复算；除 50–100 圈斜率外未过门槛。J 的 Q200 来源为 60377 已接受 M200，后续经完整 RPT200 检查点续入 60492。
- 实测 Q–V 不含电流、时间或 Step，Retention 只记录每个实际 `CYC` 的单值容量；source/protocol 边界及 CC/CV 可验证范围见 round5 审计产物。
- 下一切片已登记为两个 cell 8 开发对照：RPT400 同一前态上的 11D 物理起点锚定/未锚定隔离容量探针，以及完整 RPT 与等时、负极平均颗粒化学计量匹配的 no-RPT sham。规格含输入检查点、固定 7D、协议、观测、单核 CPUcompute 预算；本轮没有提交 Slurm 或运行前向模拟。

### 尚待下一切片

只按 round5 产物中已写明的规格运行 cell 8 两项开发对照。六芯 cell 9/13/69/80/77/21 仍禁止拟合、选模、评分或前向模拟；其源表预检不得用于设计决策。现有 SOC 只以保存的两极平均颗粒化学计量作代理，不能称为校准的全电芯 SOC；0.1C Q–V 的实际 CC/CV 分段和源端截止事件仍无法从文件恢复。

## V2.5 工作流架构升级（workflows）

V2.5 架构重构 Slice 3（单主对话原生 `subagent` 树 + 多 Issue 并行 Worktree 自治闭环）已完成审查指出的 P1 与 P2 修复并通过 62 项测试与 live T3 正反双向实跑，等待跨家族只读最终复核（`claudeAgent / deepseek-v4-flash`, `effort=high`）。

- **已核验**：`node --test tests/test_t3_team_workflows.ts`（62/62）、`deploy --variant=v25`（SHA-256 `99929c9d46b5c10cc3f8075b6fc60cc52ddd33d93a9a60bf035911a806d887e9`）、`deploy --variant=v242 --check`、`git diff --check`、live T3 跨轮省略 pending 阻断反例（`b46159a345879c34fe275307e1e8a2ea`）与 Reviewer 消解 + 合流后闭环正例（`9c7c3a41a9dcd8a86ebe468231e2dbab`）。
- **V2.4.2 保护**：活跃/历史 V2.4.2 归属、`2fa9a96e...`、主树、定时任务及 `~/.t3/workflows/betabattery-team-v242.ts`（`a89c5bb...`）均未改动。
- **待办**：完成最终只读复核并收尾汇报。
