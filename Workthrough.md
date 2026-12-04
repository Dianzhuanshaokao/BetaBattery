# 当前任务

## Issue #32 · CCCV 主线独立化

- **负责人**：本会话 Active Leader；项目主检出分支 `feat/cccv-engine`。
- **本次接续与清理**：此分支现作为项目主检出。已移除 14 个注册工作树中的 `.pytest_cache` / `__pycache__` 共 606 个目录（约 154 MB），`git worktree prune` 无陈旧登记；保留其余工作树，因均含独有提交、未提交改动或模型/科学证据。
- **基线**：从已同步的 `origin/codex/mscc-engine@c7ace8d` 建立。原分支、P1 分支、MSCC 工作树和结果保持原位。
- **目标顺序**：P0 团队持续执行和需求解耦 → P1 CCCV/MSCC 代码依赖解耦与必要回归 → P2 交付下一项 CCCV 专用 7D 开发方案。
- **边界**：不启动新增科学计算或集群作业，不解封独立 test，不改冻结物理合同，不混用 CCCV/MSCC 权重、检查点和实测结论。
- **P0 已完成**：单 Active Leader/自动续接与限轮只读审查写入项目及全局协作规则；本地 T3/Codex 版本与活动 Goal 核验；一个无 HPC 多步 Goal 和一个 Worker 回传/复核；#5/#30/#31 正文已按现行职责收窄，评论与开放状态保留。改动与证据见 [Achieve](Achieve.md)。
- **P1 已完成**：CCCV 不再导入 `arbitrary_rpt_runner`、MSCC 配置加载器或 MSCC Engine；端点检查点只按 `results/CCCV/` 默认解析，旧归档需显式传路径。MSCC 包根改为惰性导出，MSCC 包装函数从共享 `endpoint_initial_state.py` 移出。P1 验证见 [Achieve](Achieve.md)。
- **P2 已交付**：`results/CCCV/README.md` 定义 CCCV 专用 7D 拟合/前向隔离、模型 I/O、固定整芯 split、先验 P2D 数据生成与原生 checkpoint 传递，不包含新科学计算。
- **当前负责人**：本会话 Active Leader。
- **唯一下一任务（等待单独预算授权）**：按 `results/CCCV/README.md` 的方案确认 CCCV 专用 7D 固定训练尝试量、资源上限/时长和可用的合格原生起点清单；在此之前不启动训练、前向仿真或集群作业。其他 P0–P2 整改均已完成。
