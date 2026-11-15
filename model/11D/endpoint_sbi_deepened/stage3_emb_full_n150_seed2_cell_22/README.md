# Target-cell fine-tuned endpoint SBI model (cell_22)

- **Base model**: `model/11D/endpoint_sbi_deepened/stage1b_svd2_w_n015_d01`
- **Input**: `observation_dim=202` (`200D` `Q-V` + `2D` `projected_native_endpoint_v1`, condition transform frozen)
- **Adaptation**: `adapt_mode=finetune`, `adapt_layers=embedding_only`, `adapt_budget=150` (`eval_example_count=814`), `updates=80`, `lr=0.0001`, `lr_schedule=cosine`, `weight_anchor=0.001`, `weight_decay=0.0001`, `seed=2`, `trainable_parameter_count=34240`
- **Held-out pairwise NLL (before -> after)**: `1.4104 -> 1.3310`
- **Usage**: load via `EndpointSbiPosterior.load(model_dir, prior_config)` and `_condition_transformer_from_spec(spec)`; see `model/README.md`.
- **Scientific boundary**: `parameter_truth_available=false`, `scientific_acceptance=false`, `verdict_emitted=false`.
