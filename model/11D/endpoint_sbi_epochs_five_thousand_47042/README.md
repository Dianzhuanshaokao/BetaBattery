# 端点条件 SBI 权重（47042）

本目录保存47042唯一的训练权重：基于47040数据集、200D完整Q–V输入训练的11D SNPE/NSF estimator。该权重与配套规格和训练记录分开放置，遵循模型权重集中存入`model/`的项目约定。

## 运行信息

- 数据集：[47040扩展先验数据manifest](../../../results/MSCC/endpoint_sbi_prior_1000_47040/manifest.json)（531个成功候选，477 train / 54 validation）。
- 训练配方：`configs/sbi_0p1c_posterior.json`；CPU、seed 0、5000个optimizer updates。
- 每步随机呈现256/477个训练样本；`training_report.json`中的final loss是最后训练批损失，不是完整训练集NLL或验证指标。
- `parameter_truth_available=false`、`scientific_acceptance=false`、`verdict_emitted=false`；权重本身不构成参数真值、模型适用性或可辨识性结论。

## 文件与配套记录

- `estimator.pt`：本模型唯一的权重副本。
- [estimator_spec.json](../../../results/MSCC/endpoint_sbi_train_formal1000_47042/estimator_spec.json)：网络结构和200D输入定义。
- [training_report.json](../../../results/MSCC/endpoint_sbi_train_formal1000_47042/training_report.json)：逐epoch训练记录、数据切分及运行状态。
- [manifest.json](../../../results/MSCC/endpoint_sbi_train_formal1000_47042/manifest.json)：原运行工件清单及科学状态。

`EndpointSbiPosterior.load`从配套结果目录读取`estimator_spec.json`，并通过`model_path`单独读取本目录的权重；不要把权重复制回`results/`。结果目录中的manifest按原运行保留，记录当时生成的文件，不表示其目录内仍有`estimator.pt`。
