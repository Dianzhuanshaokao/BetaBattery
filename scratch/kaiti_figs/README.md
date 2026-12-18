# 11D / 7D 物理响应 SHAP 分析

`shap_physical.py` 使用既有P2D前向结果拟合多输出随机森林代理，并用TreeSHAP解释模拟容量和100点电压曲线。11D按已登记成功候选的90/10固定切分；7D只用development cell拟合，在独立test cell上解释，起点Q–V、起点11D状态、协议和RPT阶段作为背景特征。输出电压保持样本原生Q网格，不按自身容量重新归一化。

项目 `pp` 环境中原先没有SHAP。`.venv_shap` 基于 `pp` 并安装固定版本 `shap==0.48.0`；它保留在本机 `scratch/`，不改项目环境。SHAP采用TreeExplainer的tree-path-dependent路径语义，TreeSHAP加和关系写入metadata。每个分析作业使用1核：

```bash
mkdir -p slurm_logs
sbatch --nodelist=c11 scratch/kaiti_figs/shap_physical.sbatch 11d
sbatch --nodelist=c10 scratch/kaiti_figs/shap_physical.sbatch 7d
```

本地运行示例：

```bash
scratch/kaiti_figs/.venv_shap/bin/python scratch/kaiti_figs/shap_physical.py --domain 11d
```

结果分别写入 `results/parameter-shap/`。两条路径的本地运行记录、Origin CSV及PNG说明均放在结果目录内。脚本拒绝覆盖既有结果。

11D/7D容量相关SHAP的1×2绘图脚本为 `plot_shap_beeswarm_nature.py`，目前左图是11D容量响应、右图是7D容量损失贡献。`results/parameter-shap/` 保存PDF、PNG/TIFF、Origin输入CSV及排版检查；PDF/SVG保留可编辑文字与轴，散点层为600 dpi。

每个数据面板绘图区为15×15 cm。轴线3 pt，刻度标签20 pt加粗，坐标轴标签和面板标题22 pt；上、右边框显示但不画刻度。图中不显示a/b字母，7D散点面积22 pt²，colorbar距右面板18 mm。主字体优先Arial；当前Linux未安装Arial，实际采用Liberation Sans。详细数值和限制见 `results/parameter-shap/README.md`。

## 7D 参数恢复诊断

参数恢复诊断使用已确认不变的 Joule M/D/H 仿真数据，计算以单核作业执行。绘图脚本读取 Origin 汇总表，输出 1×2 图。 [计算脚本](diagnose_7d_identifiability.py) · [单核作业](diagnose_7d_identifiability.sbatch) · [绘图脚本](plot_joule_mj1_7d_identifiability.py) · [结果说明](../../results/7d-parameter-identifiability/README.md)

## 7D 容量损失 SHAP

`shap_7d_capacity_loss.py` 以起点容量减去模拟终点容量重新拟合 7D TreeSHAP；[单核作业](shap_7d_capacity_loss.sbatch) 复用已有 P2D 前向记录。输出为 7D capacity-loss SHAP 样本/汇总 CSV，并更新 `results/parameter-shap/` 中的 1×2 图右面板。详细目标、数据切分和误差见[结果说明](../../results/parameter-shap/README.md)。

## LLI / LAM_NE / LAM_PE SHAP

`shap_7d_degradation_modes.py` 从同一批已保存 M/D/H 区间提取 LLI 总锂损失和 LAM 相关锂损失，按 development/test 电芯切分拟合三个 TreeSHAP 目标。[单核作业](shap_7d_degradation_modes.sbatch) 不重新运行 P2D。输出以 µmol Li 表示，来源字段、accessible-domain 限制和加和检查见[结果说明](../../results/parameter-shap/README.md)。
