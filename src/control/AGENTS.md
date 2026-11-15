# 安全控制规范（`src/control/`）

## 1. 职责

`SafetyShield` 将Actor proposed action转为满足MJ1物理和时间合同的executed action，并提供可审计的介入原因、机会约束裕度和fail-safe结果。Joule主线尚未完成安全模型/尺度验收；本文件为后续目标，旧VITO/其他体系为后线。命名、状态与清理继承根AGENTS。

## 2. 动作边界与协议可行性

- `Cmin=[0.5,0.5,0.5,0.5]`；`Cmax=[2.0,2.0,1.5,1.0]`。
- `ΔSOC=[0.10,0.20,0.20,0.20]` 对应 10→20→40→60→80% SOC。
- CC 阶段按四段动作充至 `80%` SOC 或提前触及 `4.2 V`，随后即转 `4.2 V` CV 充至 `0.175 A`；无 `90% SOC` 截止，提前转 CV 不算不可行（与根 `AGENTS.md §5.1` 及 `JouleMj1MSCCEnv` 对齐；`Stage B–F` 模块尚未重接入实现）。

## 3. 约束

- 时间为单侧充电时长 `t_charge <= τ_max`（覆盖 10%→80%/提前 4.2 V CV 结束，非 10→90%）；`τ_max` 由合格 Joule/P2D 1C 控制基线确定并冻结，尚未建立，不借 VITO 值。热阈值亦需确认，不能静默指定。
- 时间投影灵敏度使用 `g_i≈-ΔSOC_i/C_i²`，不得再假设四段均为 0.20。
- 热、端电压和负极电位实施 99% 联合机会约束。
- 端电压 `<=4.2 V`；`negative_electrode_potential_v >=0 V vs Li/Li+`。
- 代理不确定度必须进入机会约束；只检查均值视为错误。

## 4. 投影与 fail-safe

1. 裁剪到动作超矩形。
2. 执行单侧时间可行性调整。
3. 在候选动作与最小动作之间搜索满足联合机会约束的最大安全动作。
4. 同时返回 proposed、executed、归一化投影距离和逐通道裕度。
5. 若最小动作不安全，执行 0 A 暂停并提前触发一次 RPT/再估计；仍不安全则 `terminated=True, reason=no_safe_fast_charge`。

禁止无限暂停、反复 RPT、静默接受不安全最小动作或将无解伪装为 clip 成功。

## 5. 发布门槛

- 单次在线投影目标 `<5 ms`；
- 评估集 shield 干预率 `<5%`；
- 常态无 `no-feasible`；
- P2D false-safe 为 0。

Actor 辅助损失使用归一化 `||a_proposed-a_executed||`，但不得替代硬屏障。

## 6. 验证

**⚠ 2026-10-13：下列测试已随前 Joule 实现退役，命令不可执行。** 本包的骨架代码同日回滚保留，但**无测试、无 Joule 证据**；重建须按根 `AGENTS.md` §5/§6.4 补回测试。原文保留以登记当时的验证方式。

```bash
PYTHONPATH=src pytest tests/test_safety_shield.py \
  tests/test_lifecycle_env.py tests/test_rl.py \
  -k "shield or constraint or safe" -v
```
