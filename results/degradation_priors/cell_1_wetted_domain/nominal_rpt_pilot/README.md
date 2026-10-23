# Cell 1 名义RPT100尾段与M101独立验证

状态：独立Slurm作业39065已提交并核实RUNNING，CPUcompute/c4，4CPU，24h上限，StartTime为2026-10-23 09:02:28（cluster local）；本文件不代表运行成功。源码提交144df582e82f20a10be9d682e86d02a537060efa，Requeue=0、核验时Restarts=0，失败不重提。

## 运行合同

- [独立合同](../../../../configs/joule_mj1_7d_rpt_pilot.json)固定同一11D joint draw942、7D众数、原100圈隐态、solver/减步5、网格及库存门，4CPU/24h，最多一次RPT100尾段（20批/74步）和完整成功后的一次M101（6步）。
- [方法合同](../../../../configs/joule_mj1_rpt_protocol.json)采用Fresh34点首行电压代理，RPT100的0.1C前缀条件化且未模拟；0.1C容量观测与全部规定步骤完成后的M续接分开，source_matched及源停止/取样时刻资格仍false。
- 每个RPT批次后应用同一可达域/库存边界更新。首次失败停止，不重试、补抽或替补，不M102、不RPT200、不训练，不复用任何历史预算。原技术M101–199链不改称已包含该RPT尾段。

## 入口与保留内容

| 内容 | 用途 |
| --- | --- |
| [薄CLI](../../../../scripts/joule_mj1_7d_rpt_pilot.py) / [Slurm入口](../../../../slurm/joule_mj1_7d_rpt_pilot.sbatch) | 已批准单次运行，拒绝重复输出和范围扩展 |
| `summary.json`（运行后生成） | 逐批尝试、事件/库存门、源/模型SOC响应、M101及失败信息 |
| `source_manifest.json`（运行后生成） | 首次数值尝试前的运行源、配置与输入SHA |
| `trajectories.npz`、`*_state.pkl`（运行后生成） | 轨迹与通过耦合门的批次原生末态，保留本机，不整目录纳入Git |

提交前[快照](../nominal_rpt_submission.json)登记48源/20输入/4安装后端SHA与版本，提交后只绑定job39065及关闭默认requeue的scheduler记录，保留pre_submission时间/来源；它存放在父目录，避免触发CLI的空输出门。运行中不修改冻结源码/科学输入，结束后登记实际调用数、终态和未验证项；失败证据与已消费预算不得自动清除或复用。新协议尚无实际DFN通过结论，不能据组件通过宣称7D识别、完整寿命或参数可辨识性成立。
