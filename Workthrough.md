# 当前任务

**当前主线：[GitHub Issue #33](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33)（分支 `feat/digital-twin`，继承 `feat/cccv-engine @ 8cbd3ca`）**

- **Active Leader**：Gemini 4 Neon（High）（Lead B 主控；跨家族终审由 Lead A `gpt-6.2-sol xhigh` 承担）。
- **核心目标**：将已验收的 CCCV 相邻 RPT 名义协议容量预测基线升级为动作条件化数字孪生基础设施（通用观测与状态接口、反事实分叉与多区间自主前推、动作条件化非线性退化预测、早期寿命预测与智能充电衔接，以及工程一致性修复）。
- **冻结基线与红线**：保留 Issue #31 Wave 1–9 成果、默认 `model/7D/`（注册先验 `7D-C`）、注册先验与 M1/M2/M3 合同；Wave 9 `test48` 已一次性终验不再作为未见测试集，新开发与候选选择严格限于纯 `dev`（57 芯）；保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 任务依赖图与当前阶段（Wave 1 启动）

1. **Wave 1（并行，零文件冲突）**：
   - **Track A（P0，独立 worktree）**：`src/cccv_simulation/twin_observation.py` 通用观测/状态/动作边界 + `src/identification_7d/cccv_interval_model.py` 纯计算解耦与旧 CSV 适配回归。
   - **Track E（P1，独立 worktree + 主控文档同步）**：`scripts/joule_mj1_cccv_interval.py` 统一 v7 `RPT100 K=0` 兼容、`verify` 分离评分口径与数据访问权限、`b0/e0` 与 Stage-2 坐标解析复核测试；主控同步 `README.md`、`model/README.md`、`results/CCCV/README.md` 与归档恢复说明。
   - **Track C & D 离线预研（P1，纯 dev 零新 DFN 求解）**：动作支持域/可辨识性审计、1C 轨迹与多区间滚动误差基线对照、Joule EOL/右删失标签资格核查。
2. **Wave 2（依赖 Wave 1 合入）**：
   - **Track B（P0）**：反事实分叉（M/D/H）、独立反事实检查点语义、至少 2 区间自主前推与守恒/隔离验证（含最小物理 DFN 验证）。
   - **Track C（P1）**：动作条件化退化与不确定度/OOD 评价套件及对照报告。
   - **Track D（P1）**：早期 RUL 口径、多区间 SOH/不确定度传播接口、MPC/RL 状态动作约束接口与 M/D/H 基线对照。
3. **Wave 3（收口与终审）**：全套回归验证 → Lead A 跨家族盲审 → 文档与交付汇总（不未经 Dispatcher 签认关单或合并发布）。

## 当前阻塞与待决事项

- 无。
