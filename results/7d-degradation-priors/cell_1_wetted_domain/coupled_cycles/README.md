# 可达域RPT100→M102两圈验证

使用已保存的RPT100 DFN候选状态和同一11D draw/7D prior众数，执行可达孔体积、储液Li/EC、六类干燥固相及DFN初态的联合交接。M101/M102最多各一次尝试，任一事件、局部状态、侧账、总Li或初态对齐失败立即停止，不补抽。规则为`configs/joule_mj1_7d_wetted_domain_pilot.json`，入口`scripts/joule_mj1_7d_wetted_domain_pilot.py`。

每批模拟时钟从0开始，名义累计时长另行记录；源准备、初始隐藏状态和混合均为明确候选假设，不称实测精确重放。只验证技术闭环，不生成7D posterior或参数真值判定。小型summary/source manifest和索引保留；精简状态、轨迹和日志留在本机用于复现，不纳入Git。

## 作业38697：边界拒绝，未完成两圈

CPUcompute/c5，4分14秒，退出码1。M101完成六个命名事件、保存轨迹局部状态检查通过，模拟放电容量3.1570035355 Ah；循环边界因`reaction_lithium_amount_balance_failed`拒绝，未执行M102。初态Li与孔容量对齐不等于动态守恒。原报告为[summary.json](summary.json)，源码绑定为[source_manifest.json](source_manifest.json)。日志保留Newton/linesearch、mxstep与插值warning，没有异常traceback。

[面积定义检查](loss_area_audit.json)定位PyBaMM26.4.3的SEI/裂纹面SEI及镀锂/死锂损失输出仍使用完整宽×高，而颗粒/电解液库存与LAM使用可达面积。原残差`−4.78543675e−8 mol`中约`4.62401449e−8 mol`来自这一定义差；仅静态换算后为`−1.61422254e−9 mol`。这不改变原作业拒绝状态。修正只作用于mol/Ah输出，局部浓度与速率、固定物理几何、prior、solver和门限保持原规则；[独立技术回归](../loss_output_regression/README.md)以38698核验实际循环交接。

### 源码恢复

原运行开始时新增入口尚未提交；[恢复元数据](source_recovery.json)与[精确补丁](source_recovery.patch)可在独立检出的`6934786`上恢复38697实际执行的两个源码差异。恢复字节和其余全部源文件均逐项核对原manifest SHA；`git apply --check --unidiff-zero`通过。补丁只用于独立恢复失败运行，不应应用到正在使用修复代码的工作区。
