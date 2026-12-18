# BetaBattery：Joule MJ1 数字孪生与 CCCV 引擎

25°C Joule LG MJ1 电芯的 11D + 7D P2D 建模。主线分支 `feat/digital-twin` 已收尾 Stage A CCCV 引擎（[Issue #31](https://github.com/Dianzhuanshaokao/BetaBattery/issues/31)）与数字孪生 Path 1 边界（[Issue #33](https://github.com/Dianzhuanshaokao/BetaBattery/issues/33)），当前推进 Issue #38 / #39。

- 核心仿真与数字孪生：[src/cccv_simulation](src/cccv_simulation)（`twin_observation.py`、`cccv_engine.py`）
- 7D 区间退化模型：[src/identification_7d](src/identification_7d)
- CCCV 区间与验证 CLI：[scripts/joule_mj1_cccv_interval.py](scripts/joule_mj1_cccv_interval.py)
- Stage A 验收定义（M1 起点 <5 mAh、M2 逐圈递减、M3 终点 <5 mAh）：[AGENTS.md](AGENTS.md#stage-a-cccv-闭环)

## 数字孪生 API 与边界

- 观测、信念状态、动作：`src/cccv_simulation/twin_observation.py`（`TwinObservationHistory`、`TwinBeliefState`、`TwinActionPlan`、`assimilate_observation()`、`build_transition_context()`）；真实同化只接收实测 Q–V/retention，并按 `as_of_cycle` 截断未来信息。
- 原生续接与反事实分叉：`src/cccv_simulation/cccv_engine.py`；区间入口见 CLI。原生前推见 `twin_rollout.py`，控制环境见 `early_rul_control.py`，动作条件化退化预测见 `src/identification_7d/action_conditioned_degradation.py`。
- 证据边界：全量 81 芯部署未验收，结果标注 `release_ready=false, parameter_truth_available=false, verdict_emitted=false, exact_waveform_match=false`。

### 连续 CCCV 数值研究入口

```python
from cccv_simulation.rpt_protocol import ContinuousCCCVAction

action = ContinuousCCCVAction(c_rate=1.5, cutoff_voltage_v=3.9, action_id="A5")
branch = engine.fork_continuous_actions([action])
result = branch.run_continuous_action_interval([action])
```

## 环境与运行

- Conda 环境 `pp`（Python 3.11.15、PyBaMM 26.4.3、NumPy 2.3.5、SciPy 1.17.1、scikit-learn 1.8.0、pytest 9.0.3）；运行前设置 `PYTHONPATH=src:.`、`BETABATTERY_DATA_DIR`、`BETABATTERY_RESULTS_DIR`。
- 默认区间模型：`--seven-d-mode cccv_model` 使用条件 11D、容量代理与 CCCV 7D-C（见 [model/README.md](model/README.md)）；`7D-E` v7 需显式 `--seven-d-model-dir` 指定。
- 独立核验入口：
  ```bash
  PYTHONPATH=src:. python scripts/joule_mj1_cccv_interval.py verify \
    --roster <roster.json> --reports-dir <reports_dir> \
    --assimilation-mode <open_loop|online_causal_cycle_20|online_causal_dual_k20_k50>
  ```
- 快速回归测试：
  ```bash
  PYTHONPATH=src:. pytest -q tests/test_documentation_layout.py tests/test_joule_mj1_endpoint_state.py tests/test_joule_mj1_cccv_engine.py
  ```

## 当前状态

- Stage A（Issue #31）：Wave 9 test48 终验 44/44 完成，M3 `<5 mAh` 34/48、`<10 mAh` 41/48，MAE 2.9898 mAh；test48 已用完且不再使用，不再用于新模型。
- Issue #33：数字孪生 Path 1 边界（cell_8 等工程验证），早期寿命结论限于 500 圈窗口。
- Issue #36：单核热态单圈 2.68×（5.304→1.977 s），16 核 1541.6 轨/小时。
- 当前推进 Issue #38（非等温/可逆容量机制）、#39（非均质老化机制），见 [Workthrough.md](Workthrough.md)。

[当前进展](Workthrough.md) · [成果与验证](Achieve.md) · [模型索引](model/README.md) · [结果索引](results/README.md) · [协作约定](TEAM.md)