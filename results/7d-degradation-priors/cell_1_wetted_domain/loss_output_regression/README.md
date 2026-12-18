# 可达域副反应损失面积定义回归

继承原两圈科学约定，以独立技术回归约定运行M101/M102最多各一次，失败停止、不补抽。修正PyBaMM SEI/镀锂mol与Ah输出的全面积定义，使其与可达域库存一致；不改局部速率、固定几何、prior、solver或容差。原38697失败保留于相邻coupled_cycles目录。

入口：`scripts/joule_mj1_7d_wetted_domain_pilot.py --config configs/joule_mj1_7d_accessible_loss_regression.json --output-dir results/7d-degradation-priors/cell_1_wetted_domain/loss_output_regression`。CPUcompute/c5作业38698最终状态COMPLETED，4分36秒、退出码0；顶层状态`accessible_domain_two_cycle_completed`。小型报告/索引保留，轨迹和精简状态只留本机复现，不入Git；不生成7D posterior或同一计算方式下的电阻似然。

## 已核实结果

| 项目 | M101 | M102 |
| --- | ---: | ---: |
| 命名事件完成 | 6/6 | 6/6 |
| 保存轨迹局部状态 / 边界账 | 接受 / 接受 | 接受 / 接受 |
| 末端可达面积比例 | 0.9986513336 | 0.9981686806 |
| Li反应余额 [mol] | −1.614219466e−9 | −1.689613802e−9 |
| 全锂池单批残差 [mol] | +1.614219453e−9 | +1.689613754e−9 |
| 模拟放电容量 [Ah] | 3.1570035353 | 3.1534009118 |
| 源容量 [Ah]（仅描述） | 3.186629 | 3.183750 |

[summary.json](summary.json)保留初态对齐、Li/EC/体积账、六类固相干燥池、事件与容量；[source_manifest.json](source_manifest.json)的20个源码SHA及原约定/原失败报告SHA全部核对一致。两个精简检查点SHA与summary一致，脚本保存后重载并逐元素核对状态向量，再允许下一圈。累计全锂池残差为`+3.303833207e−9 mol`；`2e−9 mol`是逐批数值门，不能将累计残差描述为低于同一全程阈值或严格零。

日志仍有Newton/linesearch、mxstep及插值warning；没有宣称求解器无问题。结果只覆盖单个11D联合draw、7D众数、假设的RPT100隐状态及两圈名义M协议，不验证这些隐状态真实、Li2025定制模型等价、同一计算方式下的 R或参数可辨识性。`parameter_truth_available=false`、`verdict_emitted=false`、`seven_d_posterior_produced=false`。原38697仍是失败，静态修正不覆盖原报告。

## 可复用入口回放

后续把接受门移入`run_coupled_m_cycle`，并由原CLI/参数响应入口共用。[耦合API回放](coupled_api_replay.json)与[响应适配回放](response_api_replay.json)使用SHA绑定的实际检查点、源观测和记录的forward payload；只计算初态/末态表达式、以记录替换求解调用，未运行ODE/代数求解器。面积比例完全相同，Li残差差异<1e−15 mol，M101/M102容量重现。这证明接口对已有证据的处理一致，不能代替新八候选的数值运行。

## 观测轴对齐检查

[对齐检查](prediction_alignment_audit.json)将原38698已接受记录与SHA核验的raw观测组装到完整源轴；未预测条目保留None/false，默认完整比较拒绝，显式部分比较只计算已有点。覆盖为未来逐圈容量2/400、未来RPT0/4、未来脉冲R0/102（全源轴0/136）；RPT100容量锚点单列1点，不作为未来验证。M101/M102残差与原容量描述完全一致。该步骤没有新增求解，也没有定义噪声/似然；120项相关检查通过，其中57项新比较检查为合成契约数据。

同份检查中的`response_adapter_integration`用记录替换数值求解调用，实际经过响应生产者、完整耦合接受门、预测组装、部分比较与JSON序列化；未来比较计数仍为2/0/0。该检查不消耗新DFN作业额度。

## 响应检查点保存与重载

响应入口后续增加了门接受后的精简检查点保存、SHA/数组/状态缓存核对及逐圈summary发布。[检查点回放](response_checkpoint_audit.json)仅复用本目录已有M102原生状态，重载186维状态逐元素相同；拒绝的周期或边界不生成文件，同名状态和孤儿检查点目录拒绝复用。临时约8MB副本在回放后删除，源状态/轨迹保持原样，未重跑DFN。

检查点是外部边界映射前的DFN末态，后续消费必须同时取得该周期已接受的boundary_update、机械LAM、来源记录和候选输入。round_trip_verified只表示保存/重载核验；restart消费者及完整响应生产者的新数值执行尚未验收。38704没有原生状态，不能从本目录的回放或旧轨迹补造其检查点。

## 条件轨迹观测汇总

[轨迹适配检查](trajectory_prediction_audit.json)记录序列化完整/失败轨迹到同一prediction builder的无求解回归；不改38698历史结果。合成全轨迹提供400个M容量、5个RPT容量与119个源轴R点，严格未来计数400/4/102；RPT100未执行的17点保留None/false，RPT500的34个R显式排除。失败RPT已接受容量可保留，拒绝M不纳入。124项比较/编排/RPT回归在pp通过，实际完整轨迹仍未运行，无likelihood/posterior。
