# cell 1 可达域七参数响应

本次由用户明确批准：固定8个候选（众数基准及七个单坐标众数至上界中点），每个候选重新执行自己的RPT100放电，再执行M101/M102；最多8次RPT＋16次M，CPUcompute、4 CPU、24小时上限，失败不补抽。合同为`configs/joule_mj1_7d_coupled_response.json`；复用`scripts/joule_mj1_7d_response.py`与已有Slurm入口。

科学输入、11D draw/隐状态假设、prior、solver及库存门保持已登记合同。历史38666/38698预算独立保留。本次核验最终耦合模型参数响应，未授权posterior训练或全寿命运行。summary保存开始尝试和阶段状态，未预测观测保持None/mask；时间只作模拟/provenance。

源码与合同SHA见source_manifest.json；小型报告/索引纳入Git，轨迹留本机复现。已提交CPUcompute作业38703；代理首轮核实38703已RUNNING于c5，分配4CPU；尚无候选终态，终态结果待核验。
