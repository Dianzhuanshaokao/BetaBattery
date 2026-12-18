# VITO MJ1 25°C 清洗里程碑：稀疏 RPT 交付

## 发布结论与范围

用户确认本阶段完成数据集清洗并发布。主源 DOI：`10.4121/13739296.v1`；电芯：78、79、82、83、85、86、87、88、89、91；仅 25°C。

GitHub 跟踪：[清洗 milestone #1](https://github.com/Dianzhuanshaokao/BetaBattery/milestone/1)；[LLI/LAM 后续开发 #7](https://github.com/Dianzhuanshaokao/BetaBattery/issues/7)。Issue #5 保留为整个 Stage 0–F 的总任务。

本里程碑交付清洗代码、schema、来源/校验清单、核验证据与稀疏 RPT 约定。原始 CSV、补充 ZIP、完整 cleaned 大文件不提交 Git；通过官方来源清单取得输入并按脚本重建。软件发布不改变数据原许可证。已有本地 cleaned 中的 29 条 DVA 标签属于人工审阅的指定批次，新重建/试算不自动获得发布批准。

| 项目 | 当前快照 |
|---|---:|
| 25°C 主电芯 | 10 |
| 原始 CSV 字节数 | 5,382,728,255 |
| 保留实测时序行数 | 58,899,632 |
| 程序段（不是物理循环数） | 142：31 ECU + 111 SCU |
| 有主容量/SOH | 133 |
| 有 summary 内阻 | 128 |
| 三项 DVA 标签已有值 | 29 |
| 三项 DVA 标签缺失 | 113 |

每颗电芯八文件：summary、traces、measurements、CC 容量、CC+CV 容量、DCIR、RPT 覆盖表、metadata。容量采用源计量增量；主容量为 CC+CV，CC 另列。缺项和无效测量保留原因，不用累计最大值伪造容量，不补零。

“稀疏 RPT”包含非均匀检查时间、部分程序段缺项及诊断量缺测；下游不得假定每行五通道完整，也不得把代理预测当作实测补齐。

## 验收与非目标

- 来源大小/MD5/SHA-256、规范布局、可追溯测量和已有清洗回归构成本次验收。
- 数据集/DVA 实现基于 `131cd7f`；提交后曾试验的 Step101/充电静置扩展及目标定义修复已回退，不自动恢复。
- `full_protocol_acceptance=false` 等物理覆盖限制仍如实保留，不为发布改成 true。
- 113 个程序段的 LLI/LAM 反演与可辨识性属于后续开发，不阻断本次里程碑。
- OCP 支路/坐标、参考多解和优化/选解指标差异仍待处理；已有 29 条标签是实验反演值，不是直接化学测量真值。
- 不宣称 SBI 训练协议/正式 posterior 已通过；不重训既有 SBI。
- 不关闭整个 Issue #5，不解锁 45°C 或 Joule，不合并 PR 或修改分支保护规则。

## 验证入口

**2026-10-13 起本节命令全部不可执行**：下列测试与脚本已随前 Joule 实现退役（根 `AGENTS.md` §6.4），保留原文仅为登记当时的验证方式。

```bash
# 已退役，勿执行：
PYTHONPATH=src:. pytest tests/test_vito_*.py tests/test_mj1_dva.py \
  tests/test_mj1_scu_rc.py tests/test_mj1_ocp_source_audit.py \
  tests/test_mj1_official_positive.py tests/test_mj1_reference_audit.py -q

PYTHONPATH=src:. python scripts/data_processing/audit_vito_mj1_layout.py --data-root data/VITO_MJ1
```

完整时序检查原由 `scripts/data_processing/audit_vito_rpt.py` 提供；重建入口原为 `scripts/data_processing/rebuild_vito_rpt.py`——两者均已退役。详细数据说明见 [data/AGENTS.md](../AGENTS.md)，历史审查结论保存在 `results/legacy/vito_mj1/` 的已提交小型报告中。

本次发布前相关回归 133 passed，当前 layout audit 为 ok=true；此前全时序检查保留 58,899,632 行的覆盖证据。本次未重新运行全部时序检查或重新反演标签。自动代码审核请求和 PR 状态以 GitHub 实际记录为准，测试通过不等于 PR 已获批准。
