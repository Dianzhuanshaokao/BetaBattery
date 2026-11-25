# model/ 模型发布、微调与使用说明

本目录统一保存项目已发布的模型权重与推理规格，不与 `results/` 重复存放权重；训练日志、逐轮损失与独立评价报告位于对应的 `results/` 目录。任何现有模型目录均冻结只读，重新训练或微调须写入新的独立目录。

---

## 1. 当前发布清单（2026-11-16 更新）

### 1.1 11D 与端点条件模型（`model/11D/`）

| 模型工件 | 条件与结构 | 已验证表现（`parameter_truth_available=false`） | 角色 / 加载入口 |
| --- | --- | --- | --- |
| [`11D/SBI_0.1C/estimator.pt`](11D/SBI_0.1C/estimator.pt) | `200D` 展平 `Q–V` → `11D` SNPE/NSF；恒定 `5 nm` SEI 快照、无 7D 演化；结构在 [`estimator_spec.json`](../results/11D/training/estimator_spec.json) | 57/12/12 整芯切分；401 条 11D 描述性闭环与 M/D/H 起点基准 | **标准 `0.1C` 快照基线**；`Sbi0p1cPosterior.load(...)` 默认加载 |
| [`11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01/`](11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01/README.md) | `202D`（`200D Q–V` + `projected_native_endpoint_v1` `2D` 白化 SVD-2，`std<=1e-10` 屏蔽）；训练加噪 `0.15` + dropout `0.1` + cosine LR + `wd=1e-4` | **Zero-shot**：`train=0.9888`、`val=1.4365`、盲测 `test=1.5232`（打乱 `48.0378`、先验 `6.0572`）；raw 物理域 `val 0.832–0.885` / `test 0.848–0.868`；真实 `0.1C RPT200` P2D 回放测试集均方差 `35.54 mV`（中位 `30.23 mV`，容量误差 `0.0655 Ah`） | **当前推荐 RPT200 Zero-Shot 主发布模型**；`EndpointSbiPosterior.load(...)` |
| [`11D/endpoint_sbi_deepened/stage3_emb_full_n150_seed0_cell_22/`](11D/endpoint_sbi_deepened/stage3_emb_full_n150_seed0_cell_22/README.md)（共 9 份：`seed{0,1,2}` × `cell_{22,43,66}`） | 基于 `stage1b_svd2_w_n015_d01` 冻结条件投影与流主干，仅微调 `_embedding_net`（`34,240 / 598,144` 参数）；每芯互斥 `N=150` 前向样本 × `80` 步 cosine 微调 | 3 种子 × 3 测试芯盲测 held-out NLL **`1.3306±0.0479`**（单芯均 `1.3345 / 1.2706 / 1.3866`）；`seed=0` P2D 回放均值 **`33.15 mV`**（中位 `30.46 mV`，**`std=4.94 mV`**，`26.11–40.83 mV`，`prop_phys=1.000`，容量误差 `0.0727 Ah`） | **当前目标电芯小样本微调优胜示例**；同流程可迁移至新目标电芯 |
| [`11D/endpoint_sbi_multi_rpt_deepened/`](11D/endpoint_sbi_multi_rpt_deepened/README.md) | `204D`（`200D Q–V` + `projected_native_endpoint_v1` `4D` 白化 SVD-4，`std<=1e-10` 屏蔽）；在 `RPT200/300/400` 36 端点池（`34,793/36,000` 样本、`598,400` 参数）上以 noise `0.15` + dropout `0.1` + cosine LR 训练 `2000` 步（[`47977`](../results/MSCC/endpoint_sbi_multi_rpt_deepened/training_report.json)） | 跨 3 RPT 群体 NLL：`train=1.7192`、`val=1.8396`、`test=1.8489`（打乱 `28.3426`、先验 `6.0572`）；raw 物理域 `0.851–0.905`；[`47978..47995`](../results/MSCC/endpoint_sbi_multi_rpt_deepened/evaluation_report.json) 验证+测试芯 `RPT200/300/400` `0.1C` P2D 回放 `90/90` 完成（`42.15–47.81 mV`，容量误差 `0.0643–0.0764 Ah`） | **多 RPT（`200/300/400`）默认热加载条件 11D 模型**（`joule_mj1_adjacent_rpt_mscc.py` 与 `joule_mj1_mscc_closed_loop.py` 默认加载） |

> 说明：端点深化系列仅依据验证电芯 `[12, 38, 73]` 选定配方并冻结，盲测电芯 `[22, 43, 66]` 不参与任何训练或选模。完整 NLL 报告与 21 组 P2D 回放详情见 [stage1b 评价](../results/MSCC/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01/evaluation_report.json)、[cell_22 微调报告](../results/MSCC/endpoint_sbi_deepened/stage3_emb_full_n150_seed0_cell_22/finetune_report.json) 与 [MSCC 结果索引](../results/MSCC/README.md)。

### 1.2 7D 区间模型（`model/7D/`）

| 模型工件 | 条件与结构 | 已验证表现与适用范围 | 角色 / 加载入口 |
| --- | --- | --- | --- |
| [`7D/joule_mj1_7d_interval_model_corrected/`](7D/joule_mj1_7d_interval_model_corrected/artifact.json) | `433D` 动态区间特征（`x_scaler.npz` + `artifact.json`）→ `7D log10` SNPE-C/NSF；按整芯切分 `2,540` 行合成样本，在 `best_epoch=8`（共 `28` epoch）恢复最优验证权重 | `best_validation_nll=5.0792`、`test_nll=5.0738`；**仅覆盖名义 M/D/H 恒流老化区间**（用于 [`joule_mj1_adjacent_rpt_mscc.py`](../scripts/joule_mj1_adjacent_rpt_mscc.py) 读取源 M/D/H 区间后验） | `load_interval_posterior(...)`；**严禁直接作为 MSCC 协议后验** |

> MSCC 7D 边界：Cluster `47606`/`47609`/`47610` 已证实 25 °C MSCC 外部观测下仅两维 SEI 可辨识、5 维弱退化仍先验主导（`SNR <= 0.036`）。依据 [AGENTS.md §5.2](../AGENTS.md#52-端点映射与条件sbi)，Track B 全局 `model/7D/joule_mj1_7d_mscc_interval_model/` 保持冻结未发布；MSCC 在线同化请使用 Track A SEI 2D 粒子滤波 [`scripts/joule_mj1_mscc_track_a.py`](../scripts/joule_mj1_mscc_track_a.py)。

### 1.3 已淘汰与删除的旧模型（清理归档）

- **2026-11-16 第二批清理（已删除旧跨芯/消融端点权重，共 `~16 MiB` / 6 目录）**：移除被 `stage1b_svd2_w_n015_d01` 与 `stage3_emb_full_n150` 全面替代的早期 `47593`/`47605` 目录：
  - `model/11D/endpoint_sbi_shared_cross_cell_12cell`（`47593` 原生 188D 基线：`val=66.8873 / test=49.7800`）
  - `model/11D/endpoint_sbi_shared_ablation_noise_floor_188d`（`47605` 188D 近常量屏蔽：`val=23.6016 / test=27.2817`）
  - `model/11D/endpoint_sbi_shared_ablation_svd_rank5`（`47605` 未白化 SVD 秩-5：`val=12.1337 / test=13.4604`，P2D `68.38 mV`）
  - `model/11D/endpoint_sbi_shared_ablation_svd_rank5_ft_cell_{22,43,66}`（`47605` 秩-5 微调；已被 `stage3_emb_full_n150` 替代）
  - 其实验摘要已合入 [`results/MSCC/README.md`](../results/MSCC/README.md) 并于 `2026-11-18` 清理冗余中间报告目录（`endpoint_sbi_shared_cross_cell_12cell/`、`endpoint_sbi_shared_ablation_*` 及 `endpoint_sbi_deepened/p2d_replay/` 中 12 个被优胜模型取代的对照子目录）；如需追溯旧 `.pt` 权重或报告，可检索 Git 提交历史或对应 Slurm 日志。
- **2026-11-16 第一批清理**：删除修复前单芯 200D 模型 `endpoint_sbi_epochs_five_thousand_47042`、`endpoint_sbi_epochs_two_thousand_47045` 与 `endpoint_sbi_deepened/` 下 `206` 个中间消融/微调网格目录；`results/11D/training/` 的旧复制权重也已于 2026-11-07 迁至 `model/11D/SBI_0.1C/`。
- **2026-11-09 清理**：删除旧 GP/MCMC 与未修正 7D 目录 `7D/40543_40614_splitA_t54/`、`7D/invalid_epoch1_40511/` 与未入库的 `7D/joule_mj1_7d_interval_model/`。

---

## 2. 发布规范与工件结构

### 2.1 目录与防覆盖约束

1. **单一副本**：权重仅保存在 `model/<domain>/<model_name>/`，对应训练报告、逐组评价与输入索引位于 `results/<domain>/...`。
2. **原子发布与禁覆盖**：发布 CLI 通过临时 staging 目录完成 `estimator.pt`、`estimator_spec.json` 与 `README.md` 写入后再原子重命名；目标模型目录或结果目录只要任一已存在即直接拒绝（`FileExistsError`），`47593` 冻结路径与基础预训练目录亦禁止覆写。
3. **分组与变换冻结**：所有标准化均值/标准差（`condition_scaler`）与白化 SVD 投影矩阵（`condition_projector`）**仅在训练电芯等权条件行上拟合**，验证/测试/查询电芯严禁重拟合、裁剪或外推修正；若遇到训练集常量列在新电芯发生偏离，推理期会主动抛出 `EndpointConditionUnsupported`。

### 2.2 端点模型工件结构（`estimator.pt` + `estimator_spec.json`）

每个端点发布目录均包含三个标准文件：

- `estimator.pt`：PyTorch `state_dict`（由 `torch.load(..., weights_only=True)` 加载，内含独立 `z_score_theta` 缓冲区）。
- `estimator_spec.json`：完整架构与条件自描述清单，核心字段包括：
  - 流与嵌入配置：`method="SNPE"`, `model="nsf"`, `hidden_features=128`, `num_transforms=5`, `num_bins=10`, `embedding={kind:"fc", input_dim:202, output_dim:64, num_layers:2, num_hiddens:128}`, `z_score_theta="independent"`, `z_score_x="none"`。
  - 坐标与先验：`parameter_count=11`，`sampling_bounds`（注册 11D 顺序见 [`configs/sbi_0p1c_prior.json`](../configs/sbi_0p1c_prior.json)：`D_s_n`, `D_s_p`, `k_n`, `k_p`, `D_e`, `sigma_e`, `R_f`, `eps_s_n`, `eps_s_p`, `theta_n_init`, `theta_p_init`）。
  - 冻结条件变换：`observation_dim=202`、`condition_dim=2`、`condition_schema="projected_native_endpoint_v1"`、`condition_scaler`（188D 原生物理条件布局签名、字段名/单位、`near_constant_std_threshold=1e-10` 屏蔽掩码与训练电芯均值/标准差）及 `condition_projector`（SVD 投影矩阵 `projection_matrix`、白化 `whiten=true` 与 `component_scales`）。
  - 微调溯源（仅微调模型）：`finetune_provenance` 记录 `base_model_dir`、`adapt_mode`、`adapt_layers`、`target_cell_id`、`adapt_budget`、`updates`、`learning_rate`、`weight_anchor`、`weight_decay`、`lr_schedule`、`seed`、`condition_scaler_refitted=false`。
- `README.md`：由发布脚本依据 `estimator_spec.json` 与报告自动生成的模型卡。

---

## 3. 训练与目标电芯微调指南

统一 CLI 入口为 [`scripts/joule_mj1_endpoint_sbi_shared.py`](../scripts/joule_mj1_endpoint_sbi_shared.py)（多 RPT 训练 Slurm 参考：[`slurm/joule_mj1_endpoint_sbi_multi_rpt_train.sbatch`](../slurm/joule_mj1_endpoint_sbi_multi_rpt_train.sbatch)；单芯探索脚本 `joule_mj1_endpoint_sbi_train.{py,sbatch}` 已于 `2026-11-18` 清理归档）。

### 3.1 发布新的跨电芯 Zero-Shot 基模型

以 [`configs/joule_mj1_endpoint_sbi_shared.json`](../configs/joule_mj1_endpoint_sbi_shared.json) 为群体合同，使用白化 SVD 秩-2 + 条件微扰（`stage1b_svd2_w_n015_d01` 配方）从头训练并原子发布：

```bash
PYTHONPATH=src:. python -u scripts/joule_mj1_endpoint_sbi_shared.py \
  --config configs/joule_mj1_endpoint_sbi_shared.json \
  --data-root data \
  --condition-mode svd \
  --condition-rank 2 \
  --condition-whiten \
  --near-constant-std-threshold 1e-10 \
  --condition-noise-std 0.15 \
  --condition-dropout-prob 0.1 \
  --weight-decay 1e-4 \
  --lr-schedule cosine \
  --device cuda \
  --model-dir model/11D/endpoint_sbi_deepened/<new_base_name> \
  --output-dir results/MSCC/endpoint_sbi_deepened/<new_base_name> \
  --train \
  --pool 8=results/MSCC/endpoint_shared_prior_1000_spatial_product/cell_8 \
  --native-checkpoint 8=results/MSCC/endpoint_shared_native/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json \
  ... # 依次传入全部 12 颗 train/validation/test 电芯的 --pool 与 --native-checkpoint
```

> 若仅验证配置与 12 池完整性而不训练，省略 `--train` 即可输出预检状态；测试组电芯不参与 `condition_scaler`/`condition_projector` 拟合、梯度更新或模型选择。

### 3.2 对新目标电芯进行小样本微调（推荐配方 `emb_full`）

当已有目标电芯同相位 RPT 原生检查点与少量（推荐 `N=150`）互不重叠的合成前向数据时，**推荐冻结 `stage1b_svd2_w_n015_d01` 的条件投影、流主干与 `condition_scaler`，仅微调 `_embedding_net`（`34,240` 参数）**：

```bash
PYTHONPATH=src:. python -u scripts/joule_mj1_endpoint_sbi_shared.py \
  --finetune-base-model model/11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01 \
  --target-cell-id <CELL_ID> \
  --target-dataset <PATH_TO_TARGET_POOL> \
  --target-checkpoint <PATH_TO_ENDPOINT_CHECKPOINT_JSON> \
  --adapt-mode finetune \
  --adapt-layers embedding_only \
  --adapt-budget 150 \
  --updates 80 \
  --batch-size 32 \
  --learning-rate 1e-4 \
  --weight-anchor 1e-3 \
  --weight-decay 1e-4 \
  --lr-schedule cosine \
  --seed 0 \
  --device cuda \
  --model-dir model/11D/endpoint_sbi_deepened/<new_ft_model_dir> \
  --output-dir results/MSCC/endpoint_sbi_deepened/<new_ft_results_dir>
```

等价 Python API 位于 [`finetune_endpoint_posterior_on_target_cell`](../src/identification_11d/endpoint_shared.py#L2219)：

- 若未单独传 `eval_dataset`，`target_dataset` 必须严格多于 `adapt_budget` 行（前 `adapt_budget` 行用于自适应，其余严格互斥样本用于评估）。
- **切忌在小样本（`N<=150`）下微调全网（`--adapt-layers all`）或从头训练（`--adapt-mode from_scratch`）**：Stage-3 实验表明，`N=50/150` 下全网微调或从头训练均严重过拟合并显著劣于 zero-shot（P2D 回放退化至 `86.56 mV`，而 `emb_full N=150` 稳定在 `33.15 mV`）。

---

## 4. 模型加载与推理使用说明

### 4.1 端点 11D 后验加载与条件抽样（`stage1b_svd2_w_n015_d01` / `stage3_emb_full_*`）

推理时须完成五步：加载 `EndpointSbiPosterior` → 读取 `estimator_spec.json` 重建条件变换器 → 提取同相位 `NativeEndpointContext` 原生条件 → 拼接 `[200D Q–V | 2D projected condition]` → 执行联合物理域拒绝采样（`Physical Domain Mask`，不做参数裁剪）。

```python
import json
from pathlib import Path
import numpy as np
import torch

from data_processing.mj1_raw_qv import load_config as load_prior_config
from identification_11d.endpoint_condition import extract_endpoint_native_condition
from identification_11d.endpoint_evaluation import bounded_posterior_draws
from identification_11d.endpoint_shared import _condition_transformer_from_spec
from identification_11d.endpoint_train import EndpointSbiPosterior
from mscc_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint

model_dir = Path("model/11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01")
prior_config = load_prior_config("configs/sbi_0p1c_prior.json")
spec = json.loads((model_dir / "estimator_spec.json").read_text(encoding="utf-8"))

# 1. 重建后验与冻结的条件变换器（EndpointConditionProjector / EndpointConditionScaler）
posterior = EndpointSbiPosterior.load(model_dir, prior_config, device="cpu")
transformer = _condition_transformer_from_spec(spec)

# 2. 提取同一 RPT 满充检查点的原生 188D 条件并投影至 2D（或完整 188D）
checkpoint = load_endpoint_checkpoint(
    "results/MSCC/endpoint_shared_native/cell_22/interval/endpoint_full_charge/endpoint_checkpoint.json"
)
native_condition = extract_endpoint_native_condition(NativeEndpointContext.from_rpt_checkpoint(checkpoint))
cond_vec = np.asarray(transformer.transform(native_condition), dtype=np.float32)  # shape=(2,)

# 3. 与已注册 (100, 2) float32 实测 0.1C 放电 Q-V 编码拼接成 202D 查询向量
measured_qv = np.zeros((100, 2), dtype=np.float32)  # 替换为 [Q_Ah/3.5, (V-2.5)/1.7]
query_x = np.concatenate((measured_qv.reshape(200), cond_vec), axis=0).astype(np.float32)

# 4. 联合物理域拒绝抽样（作者 box ∩ 几何孔隙 ∩ 联合 OCV）
draws, rejection_report = bounded_posterior_draws(posterior, query_x, count=5, seed=0, max_time_s=600.0)
# 或直接使用 posterior.sample((5,), x=torch.as_tensor(query_x), reject_outside_prior=True)
```

> **重要警告**：`build_endpoint_estimator(spec)` 与 `build_estimator(spec)` 仅用全零张量初始化流结构供 `load_state_dict` 覆盖使用，**严禁直接对其返回的未加载网络调用抽样**。

### 4.2 真实 `0.1C RPT200` P2D 闭环回放（CLI）

将发布的端点后验抽样经 `accepted handoff -> eps/theta 颗粒投影 -> 一次 DAE 一致化 -> 0.1C 放电` 直接在真实 P2D 模型上验证电压 RMSE 与容量误差：

```bash
PYTHONPATH=src:. python -u scripts/joule_mj1_endpoint_posterior_replay.py \
  --model-dir model/11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01 \
  --cell-id 22 \
  --draw-count 5 \
  --draw-seed 0 \
  --output-dir results/MSCC/p2d_replay_custom/cell_22
```

### 4.3 其他常驻模型加载与入口

1. **标准 `0.1C` 快照 11D 模型（`model/11D/SBI_0.1C/`）**：
   ```python
   from data_processing.mj1_raw_qv import load_config
   from identification_11d.sbi_0p1c_posterior import Sbi0p1cPosterior

   config = load_config("configs/sbi_0p1c_prior.json")
   posterior = Sbi0p1cPosterior.load("results/11D/training", config, device="cpu")
   # 默认读取 results/11D/training/estimator_spec.json 与 model/11D/SBI_0.1C/estimator.pt
   ```
   配套统一 CLI 入口为 [`scripts/sbi_0p1c.py`](../scripts/sbi_0p1c.py)。

2. **7D M/D/H 共享区间参考权重（`model/7D/joule_mj1_7d_interval_model_corrected/`）**：
   - 该目录仅保留冻结的 M/D/H 恒流区间参考权重与 `x_scaler.npz`（`433D` 动态区间特征），**严禁作为 MSCC 协议后验**。
   - **默认多 RPT / 任意 RPT 端到端热加载（Mode A）与外源 `0.1C Q-V` 冷启动（Mode B）入口**：[`scripts/joule_mj1_adjacent_rpt_mscc.py`](../scripts/joule_mj1_adjacent_rpt_mscc.py) 默认启用多 RPT `conditional_sbi`（加载 `model/11D/endpoint_sbi_multi_rpt_deepened/`）与 `track_a`（注册 7D 先验），支持 `--action` 或 `--mdh-protocol M|D|H` 改写；跨多轮 RPT 的双闭环滚动编排请使用 [`scripts/joule_mj1_mscc_closed_loop.py`](../scripts/joule_mj1_mscc_closed_loop.py)。
   - **MSCC 在线 SEI 2D 同化入口**：请使用 [`scripts/joule_mj1_mscc_track_a.py`](../scripts/joule_mj1_mscc_track_a.py)（基于 `JouleMj1SevenDPrior` 32 粒子 2D Liu-West 更新，冻结 5 维弱退化先验，不误用 M/D/H 全局权重）。
