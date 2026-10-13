# Lifecycle 强类型合同（`src/lifecycle/`）

本文件保留跨模块目标维度；当前主线为Joule LG_MJ1，尚未验收Joule全寿命状态链。旧代码行为不代表目标完成，命名/状态/清理遵循根AGENTS。

## 1. 权威维度

### `P2DState` / `p2d_states`：9 维

`[soh, resistance_ohm, temperature_k, throughput_ah, lli_pct, lam_ne_pct, lam_pe_pct, soh_trend, resistance_trend]`。

### `LifecycleState`：10 维

九维posterior mean加 `uncertainty_score`。score是九维 `belief_std` 经当前Joule/P2D train `q95-q05` 缩放后的RMS；尺度未确定前不借用VITO，`belief_std[9]` 单独传递。

### `LifecycleAction`：4 维

```python
@dataclass
class LifecycleAction:
    c_rate_1: float  # 10-20% SOC
    c_rate_2: float  # 20-40% SOC
    c_rate_3: float  # 40-60% SOC
    c_rate_4: float  # 60-80% SOC
```

`Cmin=[0.5,0.5,0.5,0.5]`，`Cmax=[2.0,2.0,1.5,1.0]`，`ΔSOC=[0.10,0.20,0.20,0.20]`。80% 后以 `I<=C4` 到 4.2 V 再 CV，90% SOC 或 0.175 A 先到即停。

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

## 2. Transition sample

`EpisodeStepSample` 必须区分：

- `p2d_state[9]`, `belief_state[10]`, `belief_std[9]`；
- `action_proposed[4]`, `action_executed[4]`；
- 对应 next states；
- diagnostics[3], risks[3], constraints, privileged[6]；
- intrinsic[11], degradation[7], context/discharge descriptors；
- parent/source/checkpoint metadata。

跨模块严禁使用无 schema 的松散 ndarray 或匿名 dict。序列化必须携带 `schema_version` 和 field order。

## 3. 终止与截断

- `terminated=True`：80% SOH EOL、`no_safe_fast_charge` 或真实不可恢复物理终止。
- `truncated=True`：仅人工训练视野/运行预算截断，可使用 RUL `V_tail`。
- 正常达到固定视野时尾部价值为 0；不得混淆 EOL 与人工截断。

## 4. 验证

**⚠ 2026-10-13：下列测试已随前 Joule 实现退役，命令不可执行。** 本包的骨架代码同日回滚保留，但**无测试、无 Joule 证据**；重建须按根 `AGENTS.md` §5/§6.4 补回测试。原文保留以登记当时的验证方式。

```bash
PYTHONPATH=src pytest tests/test_lifecycle_contracts.py -v
```

测试必须断言字段顺序、shape、单位、round-trip、旧字段迁移和 proposed/executed 动作不混淆。
