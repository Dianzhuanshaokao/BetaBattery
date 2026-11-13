# Endpoint-conditioned SBI model

- Training data: `results/MSCC/endpoint_sbi_prior_1000_47040`.
- Device and seed: `cpu`, `0`.
- Training count: `epochs=2000` and `optimizer_steps=2000` (`steps_per_epoch=1`); epochs equal optimizer updates in this run. Each epoch had `256` row presentations from `477` training examples, so the epoch count does not promise a full pass through all training rows.
- Recipe: `configs/sbi_0p1c_posterior.json`; the objective remains the registered round-0 SNPE-C conditional NLL.
- `estimator.pt` is the model state dict. `estimator_spec.json`, the full per-epoch `training_report.json`, and `manifest.json` record the model and run details.
- Final train loss: `-6.26235294342041`. Parameter truth is unavailable, and no scientific acceptance verdict was emitted.
