# cell 1 可达域 M101–M199 基准轨迹提案

**状态：用户已批准并提交Slurm作业38705；尚无终态结论。** 本目录为独立技术轨迹，运行合同为[`joule_mj1_7d_bounded_trajectory.json`](../../../../configs/joule_mj1_7d_bounded_trajectory.json)。不复用38703/38704预算或补造其检查点。[源码与输入快照](source_manifest.json)登记提交源码a5fe6a2、27项源文件与8项输入SHA、安装backend SHA及环境版本。

## 范围与接受标准

- 固定一个基准候选，沿用同一11D联合draw、RPT100隐藏状态假设、7D prior众数、MJ1参数/几何、solver/网格及`2e−9 mol / 1e−11 m³`逐批门；使用已回归的26.4.3空间平均作用域修复。
- 从该候选自己的RPT100名义完整放电起步，最多1次RPT放电与99次M尝试（101–199）。任一事件、局部状态、侧账或全锂池门拒绝即停止；失败不补抽、不重试；24小时到时不自动续跑。
- 每个接受周期保存六步事件/轨迹、接受边界账、机械LAM、来源provenance以及SHA绑定的精简DFN末态；核验保存/重载状态逐元素相同，逐圈发布summary。保存末态位于外部边界映射前，不能跳过边界重映射或仅凭pkl启动新预算。
- 到M199停止，不执行M200或跨越RPT200；不生成未来RPT电阻/容量预测，不定义误差模型、posterior或参数正确性结论。若99周期全部接受，未来逐圈容量的预期覆盖仅99/400。

本次目标是验证耦合模型在首个较长M区间的守恒、状态传播与计算成本，为7D识别的纵向前向模型提供依据；它不替代7D后验与101–500完整闭环。名义M协议不是实测连续I(t)，未知准备/日历历史继续保留限制。

[执行准备核查](readiness_audit.json)对应提交7ed0f01的未批准合同，核实继承合同SHA、JSON/AST和未批准CLI拒绝：退出码1，未生成summary、轨迹或状态。用户随后明确批准本次独立预算，当前合同授权变更不改写该历史核查。获批后的长区间数值运行尚未验证，未运行测试套件。响应入口的`all_fixed_attempts_terminal`只表示固定尝试终态；验收99圈仍须逐项核对实际周期覆盖与接受门。

## 拟用资源与产物

沿用[`joule_mj1_7d_response.sbatch`](../../../../slurm/joule_mj1_7d_response.sbatch)：CPUcompute、4CPU、24小时、mem=0。既有精简检查点约8MB/圈；99圈约0.8GB是根据现存产物的量级估计，不是硬性输出上限。原状态、raw和历史报告均保留。

已获批的提交命令（执行状态以Slurm和后续运行记录为准）：

```bash
sbatch slurm/joule_mj1_7d_response.sbatch \
  configs/joule_mj1_7d_bounded_trajectory.json \
  results/degradation_priors/cell_1_wetted_domain/bounded_trajectory
```

本目录README及小型manifest/审计可选择入Git；native状态、轨迹、完整summary和Slurm日志保留本机复现。失败保留完整traceback和最后已接受记录，不能将开始记录当作完成事件。

本次stdout/stderr为`slurm_logs/mj1_7d_response-38705.out/.err`。38705与38694交同一GPT-6-Luna-Max代理至少60秒间隔只读监控，失败不自动重提；27项运行源和输入保持冻结，终态后才核对实际覆盖、接受门、检查点与预算关闭。

首次权威查询已确认38705为RUNNING/c5、4CPU/1任务、24h上限（elapsed00:01:15）；该调度状态不代表RPT或任一M周期完成。27项源与8项输入SHA复查一致。

## 运行中的首两圈检查点核查

[交接审计](checkpoint_handoff_audit.json)读取本作业实际接受的M101/M102精简状态，核实SHA、186维有限状态、缓存不改数组、边界与handoff重建、机械LAM及provenance，M101边界目标与M102原生起点比例一致。未新建模型、运行ODE/DAE或restart作业；27项源/8项输入SHA保持。审计的summary哈希只标识当时读入的运行快照，后续summary会更新；首两圈核查不替代99圈终态验收。
