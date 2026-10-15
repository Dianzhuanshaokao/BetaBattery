"""Describe what the trained 11D posterior actually does; never score it as pass/fail.

Every quantity here is per-dimension and carries a threshold annotation rather than a
verdict. The holdout coordinates are draws from the success-conditioned physical region,
not from a distribution the posterior was calibrated against, so SBC and coverage
guarantees do not formally hold: they are read for gross shape, not as a test.

TARP is not implemented. The published log density is only defined on the physical
region, and the segment between a holdout coordinate and a prior draw leaves that region,
so a TARP statistic over such segments would measure the region mask rather than
calibration. Reporting it would be worse than reporting nothing.
"""

import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone

import numpy as np

from calibration.sbi_0p1c_observation import load_config, sha256, validate_output_root
from calibration.sbi_0p1c_training import (load_frozen_dataset, resolve_dataset_root,
                                           verify_frozen_dataset)
from calibration.sbi_0p1c_posterior import Sbi0p1cPosterior, physical_domain_mask


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_NAME = "posterior_evaluation"
DIMENSION_NAMES = ("log10_D_s_n", "log10_D_s_p", "log10_k_n", "log10_k_p", "D_e", "sigma_e",
                   "log10_R_f", "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init")
ARTIFACTS = ("estimator.pt", "estimator_spec.json")
REQUIRED_ARTIFACTS = ARTIFACTS + ("training_report.json", "manifest.json")
SBC_BINS = 10
SBC_CRITICAL_95_DOF9 = 16.919
PACKAGES = ("numpy", "torch", "sbi", "nflows")
UNSUPPORTED = {
    "tarp": "the region-conditional log density is undefined off the physical region, so TARP segments would "
            "measure the mask rather than calibration",
    "calibration_guarantee": "the holdout coordinates are draws from the success-conditioned region, so no "
                             "calibration guarantee is claimed by SBC or coverage",
}


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", prefix=".atomic_", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validated_acceptances(accepted_source_drift, manifest):
    """Normalise a caller's per-file source-drift acceptances, or refuse them.

    An acceptance is a claim that a named file drifted in a way that cannot change the
    evaluated posterior. It is deliberately per file and must carry a rationale: a blanket
    "ignore source drift" switch would be the silent weakening this check exists to prevent.
    """
    if accepted_source_drift is None:
        return {}
    if not isinstance(accepted_source_drift, dict):
        raise ValueError("accepted_source_drift must map a source path to a rationale")
    known = manifest["source_sha256"]
    for name, rationale in accepted_source_drift.items():
        if name not in known:
            raise ValueError(f"accepted_source_drift names {name}, which this run recorded no hash for; "
                             "an acceptance has to point at a source the run actually tracked")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"accepted_source_drift[{name}] needs a non-empty rationale: "
                             "an unexplained acceptance is indistinguishable from a bypass")
    return {name: rationale.strip() for name, rationale in accepted_source_drift.items()}


def _verify_training_config_path(training_config_path, published_config_path):
    """Allow only a dataset-root relocation whose frozen content hashes still match."""
    supplied = Path(training_config_path)
    if sha256(supplied) == sha256(published_config_path):
        return "byte_identical"

    published = json.loads(Path(published_config_path).read_text())
    current = json.loads(supplied.read_text())
    if "dataset_root" not in published or "dataset_root" not in current:
        raise ValueError(f"inference was handed a different training config: {supplied} is not "
                         f"{published_config_path}")
    published_root = published.pop("dataset_root")
    current_root = current.pop("dataset_root")
    if published != current or published_root == current_root:
        raise ValueError(f"inference was handed a different training config: {supplied} is not "
                         f"{published_config_path}")

    dataset_root = validate_output_root(resolve_dataset_root(current_root))
    verify_frozen_dataset(dataset_root, manifest_sha256=current.get("dataset_manifest_sha256"),
                          files_sha256=current.get("dataset_files_sha256"))
    return "dataset_root_relocated_content_hashes_verified"


def verify_training_run(run_root, *, enforce_source=True, config_path=None, training_config_path=None,
                        accepted_source_drift=None):
    """Re-hash a published training run; refuse anything that no longer matches.

    ``config_path`` and ``training_config_path`` are the files the caller is about to reason with.
    Handing them over ties inference to the run: the run published its own copies, so a caller
    config that is not byte-identical to one of those describes a different prior, a different
    physical region or a different validation block than the weights were trained under.

    ``accepted_source_drift`` maps a tracked source path to the reason its hash no longer matches.
    Anything drifted that is not named still raises, and naming a file that did *not* drift raises
    too, so a stale acceptance cannot accumulate into a broader tolerance. The run's own manifest
    is never rewritten: the acceptance is reported, not published back into the artifact.
    """
    root = Path(run_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing training manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    for name in REQUIRED_ARTIFACTS:
        if not (root / name).is_file():
            raise ValueError(f"training run is incomplete: missing {name}")
    for name, digest in manifest["files_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"trained artifact changed: {name}")
    training_config_verification = "not_supplied"
    if config_path is not None and sha256(Path(config_path)) != sha256(root / "base_config.json"):
        raise ValueError(f"inference was handed a different base config than the run published: "
                         f"{config_path} is not {root / 'base_config.json'}")
    if training_config_path is not None:
        training_config_verification = _verify_training_config_path(
            training_config_path, root / "training_config.json")
    if not enforce_source and accepted_source_drift:
        raise ValueError("accepted_source_drift does nothing while enforce_source is off; the source check is "
                         "not running, so there is no mismatch to accept")
    acceptances = _validated_acceptances(accepted_source_drift, manifest)
    drift = {}
    if enforce_source:
        for name, digest in manifest["source_sha256"].items():
            found = sha256(ROOT / name)
            if found == digest:
                if name in acceptances:
                    raise ValueError(f"accepted_source_drift names {name}, but it did not drift; a stale "
                                     "acceptance would widen what the next evaluation tolerates")
                continue
            if name not in acceptances:
                raise ValueError(f"inference source changed since training: {name}")
            drift[name] = {"recorded_sha256": digest, "found_sha256": found, "rationale": acceptances[name]}
    return manifest, sha256(manifest_path), {
        "enforce_source": bool(enforce_source), "accepted_source_drift": drift,
        "training_config_verification": training_config_verification,
    }


def _summarize(posterior, config, theta_true, x, num_samples, seed, levels):
    import torch

    if num_samples < SBC_BINS:
        raise ValueError(f"SBC needs at least {SBC_BINS} draws to fill {SBC_BINS} rank bins; got {num_samples}")
    torch.manual_seed(seed)
    draws = posterior.sample_batched((num_samples,), torch.as_tensor(x, dtype=torch.float32),
                                     show_progress_bars=False)
    sampled = draws.detach().cpu().numpy().astype(np.float64)
    truth = np.asarray(theta_true, dtype=np.float64)
    if not physical_domain_mask(truth, config).all():
        raise ValueError("a holdout coordinate left the physical region; it cannot be ranked under the "
                         "region-conditional posterior")

    means = sampled.mean(axis=0)
    stds = sampled.std(axis=0)
    ranks = (sampled < truth[None, :, :]).sum(axis=0)
    coverage = {}
    for level in levels:
        low = np.quantile(sampled, (1 - level) / 2, axis=0)
        high = np.quantile(sampled, (1 + level) / 2, axis=0)
        coverage[f"{level:g}"] = ((truth >= low) & (truth <= high)).mean(axis=0)

    bins = np.clip((ranks * SBC_BINS) // (num_samples + 1), 0, SBC_BINS - 1)
    histogram = np.stack([np.bincount(bins[:, dim], minlength=SBC_BINS) for dim in range(11)], axis=1)
    expected = histogram.sum(axis=0) / SBC_BINS
    chi2 = ((histogram - expected) ** 2 / expected).sum(axis=0)
    return {
        "posterior_mean_bias": (means - truth).mean(axis=0).tolist(),
        "posterior_mean_rmse": np.sqrt(((means - truth) ** 2).mean(axis=0)).tolist(),
        "posterior_std_mean": stds.mean(axis=0).tolist(),
        "prior_std_over_points": truth.std(axis=0).tolist(),
        "contraction": (1 - (means.std(axis=0) / truth.std(axis=0))).tolist(),
        "coverage": {level: values.tolist() for level, values in coverage.items()},
        "sbc_rank_histogram": histogram.tolist(),
        "sbc_chi2": chi2.tolist(),
        "sample_count": int(num_samples),
    }


def evaluate_posterior(config_path, training_config_path, run_root, output_root, *, device="cpu",
                       max_points=None, num_samples=None, accepted_source_drift=None):
    """Sample the published posterior on the frozen holdout and publish descriptive metrics."""
    config_path = Path(config_path)
    output = validate_output_root(output_root)
    target = output / OUTPUT_NAME
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    training = json.loads(Path(training_config_path).read_text())
    validation = training["validation"]
    config = load_config(config_path)
    manifest, manifest_hash, source_verification = verify_training_run(
        run_root, config_path=config_path, training_config_path=training_config_path,
        accepted_source_drift=accepted_source_drift)

    dataset = load_frozen_dataset(Path(training["dataset_root"]) if Path(training["dataset_root"]).is_absolute()
                                  else ROOT / training["dataset_root"],
                                  manifest_sha256=training["dataset_manifest_sha256"],
                                  files_sha256=training["dataset_files_sha256"])
    theta_holdout, x_holdout = dataset["theta_validation"], dataset["x_validation"]
    seed = int(validation.get("seed", training["training"]["seed"]))
    cap = validation.get("max_evaluation_points") if max_points is None else max_points
    total_points = int(theta_holdout.shape[0])
    if cap is not None and int(cap) < total_points:
        chosen = np.random.default_rng(seed).choice(total_points, size=int(cap), replace=False)
        chosen.sort()
    else:
        chosen = np.arange(total_points)
    samples = int(validation["num_samples"]) if num_samples is None else int(num_samples)

    import torch

    posterior = Sbi0p1cPosterior.load(run_root, config, device=device)
    metrics = _summarize(posterior, config, theta_holdout[chosen], x_holdout[chosen], samples, seed,
                         list(validation["levels"]))
    if not physical_domain_mask(theta_holdout, config).all():
        raise ValueError("a frozen validation coordinate left the physical region")

    nll = float(-posterior.estimator_log_prob(theta_holdout[chosen],
                                              torch.as_tensor(x_holdout[chosen])).detach().mean())
    contraction_threshold = float(validation["contraction_flag_threshold"])
    leakage_threshold = float(validation["leakage_flag_threshold"])
    leakage = float(posterior.leakage if posterior.leakage is not None else 0.0)
    level_key = f"{float(validation['levels'][-1]):g}"

    report = {
        "schema_version": 1, "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "posterior_evaluation_complete", "created_utc": _utc(),
        "run_root": str(run_root), "training_manifest_sha256": manifest_hash,
        "source_verification": source_verification,
        "device": device, "seed": seed,
        "evaluation_point_count": int(len(chosen)), "holdout_point_count": total_points,
        "evaluation_points_are_subset": bool(len(chosen) != total_points),
        "subset_selection": "uniform without replacement, seeded", "real_cells_used": False,
        "dimension_names": list(DIMENSION_NAMES),
        "metrics": metrics,
        "held_out_negative_log_density": nll,
        "held_out_negative_log_density_note": "joint, not per-dimension: -log q(theta|x) is the round-0 SNPE-C "
                                              "training objective evaluated on held-out pairs",
        "region_leakage_fraction": leakage,
        "region_leakage_definition": "fraction of unfiltered posterior draws that fell outside the physical region",
        "annotations": {
            "contraction_below_threshold": [DIMENSION_NAMES[dim] for dim, value in
                                            enumerate(metrics["contraction"]) if value < contraction_threshold],
            "contraction_flag_threshold": contraction_threshold,
            "coverage_deviation_above_0p05": {level: [DIMENSION_NAMES[dim] for dim, value in
                                                      enumerate(values) if abs(value - float(level)) > 0.05]
                                              for level, values in metrics["coverage"].items()},
            "sbc_chi2_above_95pct_critical": [DIMENSION_NAMES[dim] for dim, value in
                                              enumerate(metrics["sbc_chi2"]) if value > SBC_CRITICAL_95_DOF9],
            "sbc_critical_95_dof9": SBC_CRITICAL_95_DOF9,
            "sbc_bins": SBC_BINS,
            "leakage_above_threshold": leakage > leakage_threshold,
            "leakage_flag_threshold": leakage_threshold,
            "widest_coverage_level": level_key,
            "verdict_emitted": False,
        },
        "unsupported": UNSUPPORTED,
        "interpretation": ("Per-dimension descriptive values with threshold annotations. No single pass/fail is "
                           "emitted and none should be inferred: contraction and posterior-mean RMSE carry the "
                           "interpretable signal, while SBC/coverage are read for gross shape only."),
        "dataset_manifest_sha256": dataset["metadata"]["dataset_manifest_sha256"],
        "estimator_files_sha256": {name: sha256(Path(run_root) / name) for name in ARTIFACTS},
        "package_versions": {name: importlib.metadata.version(name) for name in PACKAGES},
    }

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".evaluation_staging_", dir=output) as staging:
        stage = Path(staging)
        shutil.copyfile(Path(run_root) / "estimator_spec.json", stage / "estimator_spec.json")
        _write_json(stage / "evaluation_report.json", report)
        header = ["dimension", "posterior_mean_rmse", "posterior_mean_bias", "posterior_std_mean",
                  "prior_std_over_points", "contraction", "sbc_chi2"] + \
                 [f"coverage_{level:g}" for level in validation["levels"]]
        rows = [",".join(header)]
        for dim, name in enumerate(DIMENSION_NAMES):
            values = [name, f"{metrics['posterior_mean_rmse'][dim]:.6g}",
                      f"{metrics['posterior_mean_bias'][dim]:.6g}",
                      f"{metrics['posterior_std_mean'][dim]:.6g}",
                      f"{metrics['prior_std_over_points'][dim]:.6g}",
                      f"{metrics['contraction'][dim]:.6g}", f"{metrics['sbc_chi2'][dim]:.6g}"]
            values += [f"{metrics['coverage'][f'{level:g}'][dim]:.6g}" for level in validation["levels"]]
            rows.append(",".join(values))
        (stage / "per_dimension.csv").write_text("\n".join(rows) + "\n")
        report["files_sha256"] = {name: sha256(stage / name)
                                  for name in ("estimator_spec.json", "evaluation_report.json", "per_dimension.csv")}
        _write_json(stage / "manifest.json", report)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return report
