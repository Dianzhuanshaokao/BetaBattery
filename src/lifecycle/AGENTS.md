# 生命周期强类型合同（`src/lifecycle/`）

本文件保留跨模块目标维度；当前主线为Joule LG_MJ1，尚未验收Joule全寿命状态链。旧代码行为不代表目标完成，命名/状态/清理遵循根AGENTS。

## 1. 权威维度

### `P2DState` / `p2d_states`：9 维

`[soh, resistance_ohm, temperature_k, throughput_ah, lli_pct, lam_ne_pct, lam_pe_pct, soh_trend, resistance_trend]`。

### `LifecycleState`：10 维

九维后验均值加 `uncertainty_score` 构成状态。该分数是九维 `belief_std` 按当前 Joule/P2D 训练集的 `q95-q05` 缩放后计算的 RMS；尺度未确认前不得借用 VITO 数值。`belief_std[9]` 单独传递。

### `LifecycleAction`：4 维

```python
@dataclass
class LifecycleAction:
    c_rate_1: float  # 10-20% SOC
    c_rate_2: float  # 20-40% SOC
    c_rate_3: float  # 40-60% SOC
    c_rate_4: float  # 60-80% SOC
```

`Cmin=[0.5,0.5,0.5,0.5]`，`Cmax=[2.0,2.0,1.5,1.0]`，`ΔSOC=[0.10,0.20,0.20,0.20]`；到达 `80%` SOC 或提前触及 `4.2 V` 即转 `4.2 V` CV 至 `0.175 A`（无 `90% SOC` 截止，见根 `AGENTS.md §5.1`）。

### `PrivilegedObservations`：6 维

```python
@dataclass
class PrivilegedObservations:
    negative_electrode_potential_v: float
    delta_l_sei: float
    cs_surf_ne: float
    cs_surf_pe: float
    delta_phi_e: float
    delta_temp_core_surf: float
```

新序列化禁止使用 `eta_plating`；如需读取旧 checkpoint，必须通过显式版本化迁移器。

## 2. 转移样本

`EpisodeStepSample` 必须区分：

- `p2d_state[9]`, `belief_state[10]`, `belief_std[9]`；
- `action_proposed[4]`, `action_executed[4]`；
- 对应 next states；
- 诊断量 `[3]`、风险量 `[3]`、约束和特权观测 `[6]`；
- 内禀参数 `[11]`、退化参数 `[7]`、上下文/放电特征；
- 父轨迹、来源和检查点元数据。

跨模块严禁使用无 schema 的松散 ndarray 或匿名 dict。序列化必须携带 `schema_version` 和 field order。

## 3. 终止与截断

- `terminated=True`：80% SOH EOL、`no_safe_fast_charge` 或真实不可恢复物理终止。
- `truncated=True`：仅人工训练视野/运行预算截断，可使用 RUL `V_tail`。
- 正常达到固定视野时尾部价值为 0；不得混淆 EOL 与人工截断。

## 4. 验证

`tests/test_lifecycle_contracts.py` 已重建实现（验证字段顺序、`negative_electrode_potential_v`、显式 `migrate_legacy_dict(..., schema_version="legacy_v1")`、拒绝直接反序列化旧 `eta_plating`、21D 输出合同迁移及 `LifecycleBatteryChargingEnv.step` 不调用 `twin.update`；尚未有已验收的 Joule 全寿命训练轨迹）：

```bash
PYTHONPATH=src:. python -m pytest tests/test_lifecycle_contracts.py -q
```

后续扩展仍需确保 proposed/executed 动作不会混淆。
