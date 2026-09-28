#!/usr/bin/env python
"""Read-only training-observation and conditioning audit. No posterior sampling."""

import argparse
import json
from pathlib import Path

import numpy as np

from calibration.mj1_pretrained_model import MODEL_SHA256, _sha256, _load_native
from calibration.mj1_direct_validation import write_json, _state_hash

PARAMETERS = [
    "log10_D_s_n",
    "log10_D_s_p",
    "log10_k_n",
    "log10_k_p",
    "D_e_scale",
    "conductivity_scale",
    "log10_R_f",
    "eps_s_n",
    "eps_s_p",
    "theta_n_init",
    "theta_p_init",
]
CANDIDATES_PER_CONDITION = 1024


def support_audit(values, low, high):
    x, low, high = np.asarray(values), np.asarray(low), np.asarray(high)
    if (
        x.ndim != 2
        or x.shape[1] != 11
        or len(x) == 0
        or low.shape != (11,)
        or high.shape != (11,)
    ):
        raise ValueError("expected N x 11 and 11D bounds")
    if not all(np.isfinite(a).all() for a in [x, low, high]) or np.any(high <= low):
        raise ValueError("finite values and ordered bounds required")
    below, above = x < low, x > high
    outside = below | above
    counts = outside.sum(axis=1)
    excess = np.maximum(np.maximum(low - x, x - high), 0.0) / (high - low)
    return dict(
        count=len(x),
        parameter_order=PARAMETERS,
        joint_in_support=int((counts == 0).sum()),
        below=below.sum(0).tolist(),
        above=above.sum(0).tolist(),
        outside_fraction=outside.mean(0).tolist(),
        only_this_dimension_outside=(outside & (counts[:, None] == 1)).sum(0).tolist(),
        violated_dimension_count_histogram=np.bincount(counts, minlength=12).tolist(),
        max_excess_over_prior_width=excess.max(0).tolist(),
        quantile_levels=[0.01, 0.5, 0.99],
        quantiles=np.quantile(x, [0.01, 0.5, 0.99], axis=0).tolist(),
    )


def candidate_audit(candidates_by_condition, low, high):
    """Summarize exactly three fixed raw-flow candidate batches."""
    if len(candidates_by_condition) != 3:
        raise ValueError("expected exactly three diagnostic conditions")
    reports = {}
    for name, values in candidates_by_condition.items():
        values = np.asarray(values)
        if values.size != CANDIDATES_PER_CONDITION * 11:
            raise ValueError(
                f"condition {name} must contain exactly {CANDIDATES_PER_CONDITION} x 11 candidates"
            )
        values = values.reshape(CANDIDATES_PER_CONDITION, 11)
        reports[name] = support_audit(values, low, high)
    return dict(
        condition_order=list(candidates_by_condition),
        candidate_count_per_condition=CANDIDATES_PER_CONDITION,
        generated_candidate_count=len(candidates_by_condition)
        * CANDIDATES_PER_CONDITION,
        conditions=reports,
    )


def observation_audit(training, observed, mean, std):
    x, y = np.asarray(training, dtype=float), np.asarray(observed, dtype=float)
    if x.ndim != 2 or x.shape[1] != 100 or len(x) < 2 or y.shape != (1, 100):
        raise ValueError("expected training N x 100 and observation 1 x 100")
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite([mean, std]).all()
        or std <= 0
    ):
        raise ValueError(
            "finite observations and positive saved embedding scale required"
        )
    distance = np.sqrt(np.mean(((x - y) / std) ** 2, axis=1))
    index = int(np.argmin(distance))
    quantiles = np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99], axis=0)
    return dict(
        training_count=len(x),
        nearest_training_index=index,
        nearest_rms_in_embedding_units=float(distance[index]),
        rms_distance_quantiles=np.quantile(distance, [0, 0.01, 0.5, 0.99, 1]).tolist(),
        outside_pointwise_training_range_count=int(
            ((y[0] < x.min(0)) | (y[0] > x.max(0))).sum()
        ),
        outside_pointwise_q01_q99_count=int(
            ((y[0] < quantiles[0]) | (y[0] > quantiles[-1])).sum()
        ),
        observed_pointwise_percentiles=(x <= y).mean(0).tolist(),
        training_pointwise_quantile_levels=[0.01, 0.05, 0.5, 0.95, 0.99],
        training_pointwise_quantiles=quantiles.tolist(),
        observed=y[0].tolist(),
        nearest_training_observation=x[index].tolist(),
        observed_embedding_range=[
            float(((y - mean) / std).min()),
            float(((y - mean) / std).max()),
        ],
        rate_applicability_certified=False,
        distance_limit="Descriptive distance only; no covariance correction or applicability gate.",
    )


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=root / "data/VITO_MJ1/inference_MJ1_new_200.pkl"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root
        / "results/sbi_lg_mj1/direct_validation/cell_78/20260921T145556760102Z/observation_100.npy",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results/sbi_lg_mj1/conditioning_audit",
    )
    parser.add_argument(
        "--run-fixed-candidate-diagnosis",
        action="store_true",
        help=(
            "draw exactly 1,024 raw flow candidates for each of the three "
            "authorized diagnostic conditions"
        ),
    )
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to((root / "data").resolve()):
        raise ValueError("cannot write diagnostics under data")
    if args.output_dir.exists():
        raise FileExistsError("refusing to overwrite audit")
    if _sha256(args.model) != MODEL_SHA256:
        raise ValueError("unapproved model")
    model = _load_native(args.model)
    before = _state_hash(model)
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x = model._x_roundwise[0].detach().cpu()
    theta = model._theta_roundwise[0].detach().cpu()
    flow = model._neural_net
    standard = flow._embedding_net[0]
    mean, std = float(standard._mean), float(standard._std)
    observed = np.load(args.input, allow_pickle=False)
    if observed.dtype != np.float32:
        raise ValueError("observation dtype must be float32")
    low = model._prior.base_dist.low.cpu().numpy()
    high = model._prior.base_dist.high.cpu().numpy()
    report = dict(
        model_sha256=MODEL_SHA256,
        input_sha256=_sha256(args.input),
        training_performed=False,
        posterior_constructed=False,
        generated_candidate_count=0,
        old_run_dimension_counts_available=False,
        embedding=dict(saved_mean=mean, saved_std=std, refit=False),
        observations=observation_audit(x.numpy(), observed, mean, std),
        training_theta=support_audit(
            theta.numpy(),
            low,
            high,
        ),
    )
    nearest = report["observations"]["nearest_training_index"]
    # Fixed recorded pairs: deterministic probes, not draws or optimized parameters.
    ids = list(range(32))
    if nearest not in ids:
        ids.append(nearest)
    probe_theta = theta[ids]
    native_context = x[ids]
    actual_context = torch.from_numpy(observed).repeat(len(ids), 1)
    with torch.no_grad():
        latent = flow.transform_to_noise(probe_theta, context=native_context)
        recovered, _ = flow._transform.inverse(
            latent, context=flow._embedding_net(native_context)
        )
        own_logp = flow.log_prob(probe_theta, context=native_context)
        actual_logp = flow.log_prob(probe_theta, context=actual_context)
        embedded = flow._embedding_net(torch.from_numpy(observed))
        report["embedding"]["max_formula_difference"] = float(
            abs(embedded - (torch.from_numpy(observed) - mean) / std).max()
        )
        width = model._prior.base_dist.high.cpu() - model._prior.base_dist.low.cpu()
        report["recorded_pair_probes"] = dict(
            indices=ids,
            own_context_log_density=own_logp.tolist(),
            actual_context_log_density=actual_logp.tolist(),
            forward_inverse_max_error_over_prior_width=float(
                ((recovered - probe_theta).abs() / width).max()
            ),
            log_density_kind="unrestricted flow log density in saved model coordinates; not normalized bounded posterior",
            selected_training_observations_are_not_holdout=True,
        )
        # Inspect the serialized parameter normalization without changing it.
        affine = flow._transform._transforms[0]
        report["parameter_affine_buffers"] = {
            k: v.detach().cpu().tolist() for k, v in affine.named_buffers()
        }
        if args.run_fixed_candidate_diagnosis:
            conditions = {
                "cell78_actual": observed,
                f"nearest_training_{nearest}": x[nearest : nearest + 1].numpy(),
                "fixed_training_0": x[:1].numpy(),
            }
            candidates = {}
            for name, condition in conditions.items():
                # Reuse seed 0 for every condition so the comparison shares a draw stream.
                torch.manual_seed(0)
                values = flow.sample(
                    CANDIDATES_PER_CONDITION,
                    context=torch.from_numpy(condition),
                )
                candidates[name] = values.detach().cpu().numpy()
            report["candidate_diagnostic"] = candidate_audit(candidates, low, high)
            report["candidate_diagnostic"].update(
                random_seed=0,
                candidate_kind="unrestricted_raw_flow_draws_before_prior_rejection",
                posterior_constructed=False,
                prior_modified=False,
            )
            report["generated_candidate_count"] = report["candidate_diagnostic"][
                "generated_candidate_count"
            ]
    current = flow.state_dict()
    best = model._best_model_state_dict
    report["current_vs_saved_best_differing_tensor_keys"] = [
        k
        for k, v in current.items()
        if k in best and not torch.equal(v.cpu(), best[k].cpu())
    ]
    report["model_unchanged"] = (
        _state_hash(model) == before and _sha256(args.model) == MODEL_SHA256
    )
    if not report["model_unchanged"]:
        raise ValueError("model changed")
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "deterministic.json", report)
    print(
        json.dumps(
            dict(
                output=str(args.output_dir),
                nearest_training_index=nearest,
                nearest_rms=report["observations"]["nearest_rms_in_embedding_units"],
                outside_range=report["observations"][
                    "outside_pointwise_training_range_count"
                ],
                outside_q01_q99=report["observations"][
                    "outside_pointwise_q01_q99_count"
                ],
                training_parameters_in_prior=report["training_theta"][
                    "joint_in_support"
                ],
                roundtrip_error=report["recorded_pair_probes"][
                    "forward_inverse_max_error_over_prior_width"
                ],
                different_best_tensor_count=len(
                    report["current_vs_saved_best_differing_tensor_keys"]
                ),
                generated_candidates=report["generated_candidate_count"],
                model_unchanged=report["model_unchanged"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
