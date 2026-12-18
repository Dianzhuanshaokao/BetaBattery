# 正极候选计量重验39393：单批接受

39393在CPUcompute/c10/4CPU运行5秒后`COMPLETED/0:0`，独立运行额度已用完。1次候选batch1、4个步骤/命名终止均完成：代理电压CC充电、1800s REST1、2C放电10s、1200s REST2。局部物理状态、外部Li/EC/体积账、可达域边界与全锂库存检查均接受。

| 证据 | 实测结果 |
| --- | --- |
| 固体位移/孔隙残差 | 5.137555435766823e−15 m³；原检查1e−11 m³ |
| 全锂库存残差 | 2.7755575615628914e−17 mol；原检查2e−9 mol |
| 金属固体体积项 | 8.310888639928147e−10 m³，净plated+dead只计一次 |
| 20条保存曲线 | 全部有限，与39392逐元素相同 |
| 已保存原生检查点 | 8,890,870 bytes，SHA/round-trip通过；不入Git |
| 独立仅读取loader核验 | 实际180×1有限状态，152微分/28代数；无正极jtot辅助状态，22个命名状态cache通过 |

[summary](summary.json)、[manifest](source_manifest.json)、[检查点读取核验](checkpoint_read_audit.json)、[最终状态记账](terminal_audit.json)保留依据。本次仅外部金属体积账按批准方法更正，既有source Test_V诊断仍保留为−8.310837264373791e−10 m³，不伪装为Li2025源码精确等价。旧39392拒绝和工件不改。

接受态位于已完成DFN批次末、下一次已接受边界重映射之前。该状态可由现有loader核验读取，未执行下一批/M，也未证明所有初始空间场逐点映射或全域等价。仍为`full_rpt_protocol_complete=false`、`next_m_cycle=null`、source_matched=false、verdict_emitted=false；7D posterior/完整闭环未完成。

stderr及仅读取状态核验出现同一SciPy插值RuntimeWarning，20条保存曲线与180态均有限；未单独定位warning触发点。实际CPU/RSS未知，分配CPU时间20秒。保留本机pkl/NPZ/日志；Git只选小报告与索引，不覆盖旧运行或复用运行额度。
