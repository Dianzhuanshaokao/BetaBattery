# SBI_0.1C 主线检查点

本目录保存0.1C MJ1 Q–V SBI结果。2026-09-28用户已将Joule data/LG_MJ1提升为主开发对象，VITO退为后线；原1C模型/VITO BOL保持原样。科学合同以根AGENTS/README为准，本目录保留历史运行证据。

- 数据角色：`Joule-adapted`，不是 Joule 外部盲验证。
- 目标：名义 100–500 圈 RPT 的当前有效 11D 参数，不称为 BOL；7D 退化参数不变。
- 已确认观测：完整 CC-CV，100 点双通道 `[Q_Ah/3.5,(V-2.5)/1.7]`、float32，源容量均匀取点并线性插值，不裁剪、不伪造时间、不加实验噪声。
- 已确认 prior：作者公开训练脚本原 11D 范围，仅为诊断基线；配置及源哈希在 `configs/sbi_0p1c.json`，不改变旧 pickle prior。
- `inputs/`：全部 405 条源文件的身份、哈希与异常清单；不删去不完整记录。
- `observations/`：逐记录 Q–V 编码或未编码原因；编码成功不等于推断/物理验证完成。
- 首轮已完成：405 条源记录全部登记，401 条生成 `(100,2)` float32 观测；D/D_67、D/D_74、D/D_75、D/D_78 的四条不完整/复位曲线保留失败报告而不生成伪观测。三条 retention 差异仍带备注，编码取源 Q/V，不借表值补齐。
- 首轮输入入口与原1C回归的历史14项测试通过；逐个核验了401个观测的shape、dtype、有限性和哈希。此为当时验证，不等于新prior/训练已实现。
- 首轮 DFN 已完成：作业 `37206`，c8，39 分 53 秒，退出码 0；64 个原始候选全部尝试，60 个数值完成、4 个初始最大电压事件失败，没有补抽或配置错误。结果写 `dfn_pilot/37206/`，日志写 `slurm_logs/sbi01-dfn-pilot-37206.out/.err`。初期 `registration.json` 与 `latest_pilot_submission.json` 是历史快照；验收见 [报告](dfn_pilot/37206/acceptance/report.md)及 `latest_pilot_acceptance.json`。
- 尚未运行网络训练或 posterior。64 个候选中 47 个带体积分数组合警告；60 个完成结果中仅 16 个无此警告，sample 48 还出现 CV 起始采样电流方向异常。24 个完成结果起始带载电压高于协议 4.2 V。没有据此自动改 prior、裁剪、补值或重跑；数值完成不等于物理有效或正式训练验收。
- 后续已确认联合物理prior：eps_s_n∈[0.4,0.73]、eps_s_p∈[0.4,0.64]，theta保留proposal范围且满足2.5≤Up−Un≤4.2V；准平衡均匀初始浓度，不强制OCV=4.2或回放未知准备历史。该合同尚未接入采样器；configs/sbi_0p1c.json仍为37206作者box历史基线。已消耗预算不自动重跑。
- Git检查点只显式选择本索引和小型验收证据；raw、observations数组、逐样本trace、模型大数组、scratch与日志不整目录提交。registration/submission是历史快照，不能当最新完成状态。

入口（项目根目录、pp 环境）：

```bash
PYTHONPATH=src:. python scripts/sbi_0p1c.py register
PYTHONPATH=src:. python scripts/sbi_0p1c.py prepare
```

重复输出拒绝覆盖，可用 `--output-dir` 指定另一独立运行目录。源目录、审查目录及解包缓存可分别通过 `--data-root`、`--source-audit-root`、`--extracted-root` 指定。所有源文件只读。

## 本轮检查点与清理范围

2026-09-28：根README/AGENTS及相关局部规范切换Joule主线；新文件命名、功能状态、每轮依赖核查与及时清理成为项目要求。0.1C源/配置/CLI/Slurm/四个对应测试进入同一检查点；本次轻量回归16项通过，没有新增DFN。

保留的科学证据为405条输入索引、来源校验/成员清单、37206汇总与小型验收报告/图/CSV。观测NPY、逐样本trace和大数组仅本地保留；scratch中作者源、解包和审查证据仍有依赖，未删除。旧VITO固定1C未提交文件、既有OCP文件删除及约19GB历史归档不纳入此提交/清理。没有为整理新建平行输出目录或复制raw。

小型verification中的绝对路径是历史运行provenance，不是可移植默认；当前依赖收束尚待开发。原registration/submission快照不作为最新状态进入本检查点；以37206验收为准。
