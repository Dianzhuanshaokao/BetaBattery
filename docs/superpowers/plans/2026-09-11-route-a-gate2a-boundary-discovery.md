# Route A Gate 2A 执行计划

## Tasks

- [x] 为确定性动作、状态、48 个案例和边界摘要编写单元测试，先观察 RED。
- [x] 实现纯 Python 边界案例构造器和放行摘要函数。
- [x] 实现真实 PyBaMM 批量运行 CLI，逐案例记录成功/失败并写入 NPZ 与 manifest。
- [x] 增加符合集群规范的 CPU Slurm 包装脚本，同时保留本地 `--jobs` 入口。
- [x] 运行 Gate 2A，执行结构审计并更新试点报告。
- [x] 只报告 Gate 2A 结论；不在本计划内启动正式数据生产、代理训练或 RL 重训。

## 验证

- `pytest tests/test_boundary_discovery.py -q`
- Gate 2A CLI 退出码、manifest 失败清单与 `audit_transition_arrays` 输出一致。

## 实际验证结果

- `PYTHONPATH=src pytest tests/test_boundary_discovery.py tests/test_transition_audit.py -q`：9 passed；
- 48/48 PyBaMM 案例成功，`audit_error=null`；
- 独立 `scripts/audit_transition_dataset.py`：结构审计通过；
- Gate 2A 退出码为 2（安全激励不足），因此正式训练保持冻结。
