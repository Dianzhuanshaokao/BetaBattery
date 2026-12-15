# 当前任务

## Issue #37 非线性退化机理（本对话唯一主开发，首轮+夜间授权已完成，待收尾/后续授权）

- Worktree：`/home/zxsun/.t3/worktrees/BetaBattery/feat-issue-37-nonlinear-7503a4cc2ea1f5ca`，分支 `feat/issue-37-nonlinear-degradation`，基线 `c340829`（含 #36 合入）；结果统一写主树 `results/CCCV/issue37_nonlinear_degradation/`。
- 已完成：
  1. Dev51 实测诊断（51 芯，15 clear sustained acceleration / 10 insufficient / 26 no clear；204/204 RPT 边界首圈回容为正，中位 +27.60 mAh；0.1C 80% EOL 0/51，1C 80% EOL 4/51: 17,53,54,71）。图/表/报告见 `measured_diagnosis/`。
  2. 最小双支路耦合 + P0/P1 一致性全部通过（cell55 RPT200, DHMMM cycle201；P0 对齐官方归档 cycle201 时长差 5.4e-5 s、容量差 2.0e-5 mAh；P1 同参双支路最大相位时长差 4.0e-5 s、容量差 8.9e-6 mAh、电压差 1.5e-13 V、总 Li 差 2.17e-13 mol、孔体积差 1.28e-18 m3，rest/reload 差 0）。见 `twin_consistency/`。
  3. 20 圈 pilot + 230 圈延长（cycles 201–430，覆盖实测 knee 427.5）：U0/T1/P3 r=4 容量衰减 6.97624/6.97624/6.97634 mAh；P3−U0 最大 |ΔQ| 1.04e-4 mAh、末值 −1.03e-4 mAh；局部 LAM B/A=4.001，面积加权总 LAM 与 U0 一致（早期比 1.000081），支路份额偏离面积权重线性增至 4.93e-4（A 份额升、B 降，弱负反馈），析锂过电位保持正 ~0.30–0.32 V。匹配早期校准的均匀基线（k/k0=1.000081）与 P3 最大 |ΔQ| 9.48e-5 mAh、末值 −8.66e-5 mAh，无容量拐点/加速曲率。结论：最小模型中局部 LAM 异质性单独不足以诱发容量跳水；真实 MJ1 主因仍需考虑当前最小模型未含的每圈 wetting/dryout 边界、接触电阻/压力演化与析锂等（本模型基线 230 圈衰减弱于官方归档/实测，限制已记录）。见 `p3_extended_230cyc_analysis/` 与 `p3_uniform_match_230cyc_analysis/`。
- 预算：Slurm 62372(20m)+62373(30m)+62374(120m)+62375(failed,20m)+62376(failed,15m)+62377(15m) = 按申请 **3.67 核时 / 8 核时**（1 CPU 单线程，CPUcompute，--no-requeue，省略 mem），无运行中作业。
- 下一步（待用户确认）：若继续，需决定是否把现有 `advance_accessible_domain_boundary`/wetting 逐圈更新和 P2 接触电阻双向耦合纳入双支路（恢复官方基线绝对衰减尺度）并做新授权预算；当前不合流、不关单。
- 阻塞：无。

## 当前主线（`feat/digital-twin`）

- 已完成并合入：Stage A CCCV 引擎（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)，成果冻结保留）、数字孪生 Path 1 科学边界（Issue #33，保持 `release_ready=false`，并非全精度通过）与数值等价的单核优化及多进程吞吐基准（[Issue #36](https://github.com/Dianzhuanshaokao/BetaBattery/issues/36)，单核热态单圈 `5.304→1.977 s` / **2.68×**、完整 RPT400 `111.61→68.42 s` / **1.63×**、16 物理核 `1,541.6 轨/小时` / **26.3×** 相对未优化单核且位级一致；运行时缓存强制启用，旧速度基线回退已移除）。六芯 `9/13/69/80/77/21` 评分及未执行的配对 overhang smoke 已退役；本阶段没有再次使用 `test48`。科学证据与数据边界见 [CCCV 结果索引](results/CCCV/README.md#issue-33-第五轮实测精度) 与 [Issue #36 基准索引](results/CCCV/README.md#issue-36-单核优化与多进程吞吐基准)。
- 当前主线按 Issue #37（双支路局部损伤/非线性拐点机理）、#38（非等温/可逆容量机制与干净 Dev51 11D+7D 重建、条件六芯评估）推进；活动工作树、交接与阻塞见对应 Issue 与 T3 线程。

### 后续事项（新 Issue）

- 扩展冻结的 11D+7D 基线物理，覆盖非等温、未记录静置和可逆镀锂动力学。
- 可选执行干净 Dev51 `3×128` 11D 试点；任何未来六芯评分前先完成该 lineage 门控。

## V2.5 工作流架构升级（workflows）

V2.5 架构重构 Slice 3（单主对话原生 `subagent` 树 + 多 Issue 并行 Worktree 自治闭环）已完成审查指出的 P1 与 P2 修复并通过 62 项测试与 live T3 正反双向实跑，等待跨家族只读最终复核（`claudeAgent / deepseek-v4-flash`, `effort=high`）。

- **已核验**：`node --test tests/test_t3_team_workflows.ts`（62/62）、`deploy --variant=v25`（SHA-256 `99929c9d46b5c10cc3f8075b6fc60cc52ddd33d93a9a60bf035911a806d887e9`）、`deploy --variant=v242 --check`、`git diff --check`、live T3 跨轮省略 pending 阻断反例（`b46159a345879c34fe275307e1e8a2ea`）与 Reviewer 消解 + 合流后闭环正例（`9c7c3a41a9dcd8a86ebe468231e2dbab`）。
- **V2.4.2 保护**：活跃/历史 V2.4.2 归属、`2fa9a96e...`、主树、定时任务及 `~/.t3/workflows/betabattery-team-v242.ts`（`a89c5bb...`）均未改动。
- **待办**：完成最终只读复核并收尾汇报。

## 仓库维护（2026-12-14，已完成）

- Issue #33 遗留工作树（A 组 R5 子代理 20 个；B 组早期 R1–R4 20 个）已全部清理：移除 40 个工作树、删除 40 个本地分支（其中 B 组 18 个 patch 等价分支经授权后 `-D`，2 个脏工作树经授权丢弃草稿后强制移除）；清单见 `results/workflows_cleanup_v25/worktree_cleanup_issue33_postpush.json`。
- 后续分支、远端与旧工作树清理：删除 7 个冗余本地分支（`feat/cccv-engine`、`codex/7d-degradation-parameters`、`codex/mscc-core`、`codex/mscc-env`、`codex/sbi-0p1c-physical-prior`、`feat/t3-team-workflow-v25`、`feat/stage-a-11d-train`）与 7 个已合入/patch 等价 `origin` 远端分支；移除 8 个旧工作树（6 个干净旧树的对应分支保留，`feat/t3-team-workflow-v25` 与归档旧模型后的 `feat/stage-a-11d-train` 分支一并删除）。归档日志与旧模型分别在 `results/workflows_cleanup_v25/preserved_slurm_logs/` 与 `preserved_models/stage-a-11d-train/`（均被 `.gitignore` 忽略）。
- 当前状态：工作树 11（主树 + 7 个 Issue #36 相关 + 3 个保留旧树 `feat/mj1-p1-rpt100-anchor`、`mscc-n8-v5`、`stage-a-nonlinear-m3`），本地分支 23，远端分支 3；主工作树干净且 Issue #36 开发树未触碰。
