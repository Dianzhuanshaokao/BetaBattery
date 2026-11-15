# Shared endpoint SBI model (projected_native_endpoint_v1)

- **Input**: `observation_dim=202` (`200D` flattened `Q-V` + `2D` condition)
- **Condition transform**: `training-cell equal-weight mean/std + svd_whitened(2D); QV block unchanged` (fit on training cells only; frozen in `estimator_spec.json`)
- **Training**: `2000` round-0 SNPE-C updates, `lr_schedule=cosine`, `weight_decay=0.0001`, `condition_noise_std=0.15`, `condition_dropout_prob=0.1`, `trainable_parameter_count=598144`; no test rows used for training or model selection.
- **Usage & Fine-Tuning**: load via `EndpointSbiPosterior.load(model_dir, prior_config)` and `_condition_transformer_from_spec(spec)`; see `model/README.md`.
- **Scientific boundary**: `parameter_truth_available=false`, `scientific_acceptance=false`, `verdict_emitted=false`.
