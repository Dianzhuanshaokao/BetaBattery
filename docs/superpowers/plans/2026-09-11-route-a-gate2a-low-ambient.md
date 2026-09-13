# Route A Gate 2A 低环境温度扩展执行计划

- [x] 为低温状态矩阵和环境温度参数转发编写测试，先观察 RED。
- [x] 将 `ambient_temperature_k` 贯穿真实 PyBaMM 单步接口，并允许 283.15 K 初始温度。
- [x] 扩展边界发现 CLI 与 Slurm 包装，生成独立的 32-case NPZ/manifest。
- [x] 运行 32 个真实 P2D 案例并独立复核结构审计。
- [x] 更新报告，保持正式代理/RL 训练冻结。

## 验证

- `PYTHONPATH=src pytest tests/test_boundary_discovery.py tests/test_p2d_data_factory.py -q`
- 低温 manifest 与 `audit_transition_arrays` 输出一致。

## 实际验证结果

- 首轮 RED：缺失低温案例构造器和 `ambient_temperature_k` 参数转发；
- `PYTHONPATH=src pytest tests/test_boundary_discovery.py tests/test_p2d_data_factory.py -q`：13 passed；
- 低温 PyBaMM：32/32 成功，`audit_error=null`；
- 独立结构审计：32 samples，负析锂过电位 28 个，非零析锂风险 28 个，正/负两侧均存在；
- `formal_training_release=false`，代理模型和 RL 训练未启动。
