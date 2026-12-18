# MSCC 引擎可视化与检查脚本 (`scratch/mscc_figs/`)

本目录保存基于 `results/mscc-*` 既有实算产物设计的 MSCC 引擎科学可视化与出版级 QA 脚本；最终图表与 Origin 数据导出至 [`results/mscc-engine-visualization/`](../../results/mscc-engine-visualization/README.md)。

## 脚本清单

1. [`extract_mscc_closed_loop_metrics.py`](extract_mscc_closed_loop_metrics.py)：只能读取汇总 `48002`（`cell_8`）、`48174–48177`（`cell_20` 四起点）、`endpoint_shared_native` 36 个 M/D/H 原生训练/评估端点及 `model/11D/endpoint_sbi_multi_rpt_deepened/estimator_spec.json` 投影参数，导出 Origin 就绪 CSV 与汇总 JSON。
2. [`build_mscc_engine_schematic.py`](build_mscc_engine_schematic.py)：构建纯矢量可编辑 MSCC 引擎双模状态迁移与闭环架构图（`mscc_engine_state_architecture.svg/.pdf/.png/.tiff`），并通过 SVG 规范、PDF 字号与几何碰撞检查。
3. [`plot_mscc_closed_loop_comparison.py`](plot_mscc_closed_loop_comparison.py)：基于导出 CSV 绘制 2×2 跨电芯闭环精度与条件分布外漂移对照图（`mscc_closed_loop_accuracy_ood.png/.pdf/.svg/.tiff`），对齐 `15 × 15 cm` 面板几何标准并执行多面板对齐、源码预检、PDF 字号与几何碰撞检查。

## 复现命令

```bash
PYTHONPATH=src:. /home/zxsun/miniconda3/envs/pp/bin/python scratch/mscc_figs/extract_mscc_closed_loop_metrics.py
scratch/kaiti_figs/.venv_shap/bin/python scratch/mscc_figs/build_mscc_engine_schematic.py
scratch/kaiti_figs/.venv_shap/bin/python scratch/mscc_figs/plot_mscc_closed_loop_comparison.py
```
