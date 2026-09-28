# Evaluation 规范（src/evaluation/）

## 1. 当前主线与评价身份

主线是Joule LG_MJ1，SBI_0.1C输入和forward诊断为Joule-adapted；同一数据已用于开发，不能再称外部盲验证。VITO评估与旧体系结果为显式后线/回归，不复用为Joule数值。

当前评价证据仅有源/Q–V/原作者box DFN诊断；联合物理prior、posterior predictive及Stage F尚未验收。训练/验证/测试的cell/协议隔离方案须确认，不将随机拆同一cell的RPT描述为跨电芯盲验证。

## 2. SBI评价

区分编码资格、几何/OCV prior、solver完成、协议终止、带载起始电压、可辨识性与posterior覆盖。min/max prior-predictive包络不是posterior校准/拟合指标；60数值完成不等于60物理有效。4不完整源曲线不以修剪造输入，失败DFN不回填伪曲线。

posterior发布须独立模拟验证与真实Q–V predictive；没有实测时间则比较容量坐标，不伪造t误差。fresh/BOL Q–V未取得，不把100圈状态命名BOL。

## 3. 后续Stage F目标

六策略保留0.5C CC-CV、1C CC-CV、unconstrained SAC及balanced/life-first/time-first safe SAC；统一根AGENTS §5的10→90%控制边界，80%前到4.2V不可行，80%后CV在90%或0.175A先到终止。

报告80%SOH EOL、寿命/时间Pareto、温度/电压/负极电位、安全屏障介入、false-safe、1/10/100/250步保真度与策略排序。三安全策略均保留，默认P2D Pareto膝点；Joule的500圈不是默认EOL，未完成Joule训练/工厂前不发布此裁判结论。

## 4. 结果治理

当前SBI报告results/SBI_0.1C；后续评价使用results/evaluation/joule_mj1/<run_id>，不要写入旧joule_mj1_blind。报告记录数据/配置/模型/prior/切分版本、seed、协议及适用范围。历史VITO路径保持不动。

验收测试、失败原因、必要数值证据保留；重复图表/撤回报告及时清理但先查依赖，raw与未知用户资产不删除。根AGENTS的功能状态/命名/检查点规则适用。
