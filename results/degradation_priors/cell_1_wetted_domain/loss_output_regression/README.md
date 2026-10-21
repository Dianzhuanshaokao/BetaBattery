# 可达域副反应损失面积口径回归

继承原两圈科学合同，以独立技术回归合同运行M101/M102最多各一次，失败停止、不补抽。修正PyBaMM SEI/镀锂mol与Ah输出的全面积口径，使其与可达域库存一致；不改局部速率、固定几何、prior、solver或容差。原38697失败保留于相邻coupled_cycles目录。

入口：`scripts/joule_mj1_7d_wetted_domain_pilot.py --config configs/joule_mj1_7d_accessible_loss_regression.json --output-dir results/degradation_priors/cell_1_wetted_domain/loss_output_regression`。CPUcompute作业38698已提交，实际结果待核验。小型报告/索引保留，轨迹和精简状态只留本机复现，不入Git；不生成7D posterior或同口径电阻似然。
