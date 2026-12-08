# 当前任务

**当前主线：[GitHub Issue #33](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33)（分支 `feat/digital-twin`，继承 `feat/cccv-engine @ 8cbd3ca`）**

- **Active Leader**：Gemini 4 Neon（High）（Lead B 主控；跨家族终审由 Lead A `gpt-6.2-sol xhigh` 承担）。
- **核心目标**：将已验收的 CCCV 相邻 RPT 名义协议容量预测基线升级为动作条件化数字孪生基础设施（Track A 通用观测/状态接口、Track B 反事实分叉与多区间自主前推、Track C 动作条件化退化预测、Track D 早期寿命预测与智能充电衔接、Track E 工程一致性修复）。
- **冻结基线与红线**：保留 Issue #31 Wave 1–9 成果、默认 `model/7D/`（注册先验 `7D-C`）、注册先验与 M1/M2/M3 合同；Wave 9 `test48` 已一次性终验并冻结，新开发与候选选择严格限于纯 `dev57`；保持 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

## 当前进展（`103 passed`）

- ✅ **Track A（P0，已合入）**：新增 [twin_observation.py](src/cccv_simulation/twin_observation.py) 并解耦 [cccv_interval_model.py](src/identification_7d/cccv_interval_model.py) 文件读取与纯特征计算，保留旧 CSV 适配器与数值回归，扩展 [test_joule_mj1_endpoint_state.py](tests/test_joule_mj1_endpoint_state.py)（`29 passed`）。
- ✅ **Track E（P1，已合入）**：在 [joule_mj1_cccv_interval.py](scripts/joule_mj1_cccv_interval.py) 统一 `7D-E` v7 `RPT100 K=0` 兼容（与冻结 v6 30 次实测最大 `|Δd_sei|=0.0`）、解耦 `verify` 评分口径与数据访问权限（兼容历史 `p1_6`/`val6` 与 3 向反混并）、锁定 `b0/e0`/Stage-2 坐标代数审计单测（K=0 无重复计入；在线线性律与抛物线路径中 `q_m1_ah=q_obs_m1` 引入 `O(e0)` 偏移，按“不擅改冻结公式”原则保留原公式并单测锁定，待 Dispatcher 按需裁决）；已同步 [README.md](README.md)、[model/README.md](model/README.md) 与 [results/CCCV/README.md](results/CCCV/README.md)（联合回归 `103 passed`）。
- ⏳ **进行中（独立 worktree 并行）**：
  - **Track B（P0）**：反事实分叉（M/D/H）、独立反事实检查点语义与至少 2 区间自主前推。
  - **Track C & D 纯 dev 离线审计（P1）**：动作支持域、7D 可辨识性、1C 非线性轨迹与多区间滚动基线 B0–B4 整芯 LOO 对照、EOL 与右删失资格核查。

## 下一步

1. 合入并核验 Track B 与 Track C/D 离线审计结果。
2. 基于离线审计结论实现 Track C（动作条件化退化评价与不确定度/OOD 套件）与 Track D（早期 RUL 口径、多区间预测传播与 MPC/RL 衔接接口及 M/D/H 基线）。
3. 提交最小物理 DFN 2 区间反事实分叉验证（`CPUcompute` 单核）与完整回归测试，最后由 Lead A（`gpt-6.2-sol xhigh`）执行跨家族终审。

## 当前阻塞与待决事项

- `b0/e0` 审计结论（非阻塞）：`predict()` K=0 无 `e0` 重复/遗漏；在线更新路径因 CLI 传入 `q_m1_ah = q_obs_m1` 而非 `q_sim_m1`，在 `e0 != 0` 时产生 `O(e0)` 坐标混合（线性 `alpha=0.7725` 律固定点偏移 `(1-α)(predicted_delta - 2*e0)/α`，抛物线律 `target_probe_fade_mag` 含 `+e0`）。当前已锁定测试且**未改冻结 Wave 4–9 公式**；是否于新模型中改用 `q_sim_m1` 将随最终交付提交 Dispatcher 确认。
