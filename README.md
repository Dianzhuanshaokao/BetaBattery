# BetaBattery Joule MJ1 CCCV 引擎

本分支开发 25°C Joule MJ1 两段 CCCV 区间闭环。引擎在 [src/cccv_simulation](src/cccv_simulation)，运行入口为 [joule_mj1_cccv_interval.py](scripts/joule_mj1_cccv_interval.py)。

同一运行链通过三项才计为联合达标。**起点模拟容量与实测相差小于 5 mAh，百圈容量严格逐圈下降，终点模拟容量与实测相差小于 5 mAh。** [验收定义](AGENTS.md#stage-a-cccv-闭环)

## 运行

在项目的 `pp` 环境使用 `PYTHONPATH=src:.`。区间入口指定 `--seven-d-mode cccv_model`，默认使用 [条件 11D、容量代理和 CCCV 7D-B](model/README.md)。显式提供同芯起点原生检查点，或将检查点放在 `results/CCCV/cell_<id>/rpt_<cycle>/endpoint_full_charge/`。运行参数可通过 `--help` 查看。

运行目录由 `--output-dir` 指定。已有报告可用同一入口的 `verify --roster … --reports-dir …` 重新评分。模型、配置与数据说明见 [配置规范](configs/AGENTS.md)及[模型路径](model/README.md)。

## 当前进度

冻结的 Phase 3 开发基线完成 12 个区间，M1、M2 各通过 12 个，M3 和联合各通过 9 个。三段终点超差待解决。独立测试集继续封存。

[当前任务](Workthrough.md) · [成果与验证](Achieve.md) · [CCCV 结果索引](results/CCCV/README.md)
