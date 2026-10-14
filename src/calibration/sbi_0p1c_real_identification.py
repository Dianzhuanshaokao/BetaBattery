"""Identify 11D effective parameters from one real RPT Q-V, then forward the DFN and overlay it.

This closes the loop the fixed physics has never been closed on: a measured Joule discharge
curve goes in, the published posterior returns 11D coordinates, and the DFN is solved forward
at those coordinates so the simulated curve can be laid over the measurement.

What this deliberately does not claim. A real RPT has no 11D truth, so nothing here says the
identified parameters are the cell's parameters. The published evaluation already showed that
a 0.1C curve does not identify the electrolyte transport and film-resistance dimensions at all
(posterior width equal to the prior, correlation with truth near zero), so several coordinates
of any answer are prior, not data. A close overlay is therefore necessary and nowhere near
sufficient: it is the only evidence available, and it cannot separate "the parameters are right"
from "these parameters happen to reproduce this one curve".

Two boundaries are enforced rather than assumed. The cell is derived from the registered split
by identity alone -- never by looking at a curve, a residual or a quality note -- and the
search-holdout pieces are refused. And the forwards run under the base contract's own protocol,
prior and fixed physics: this module supplies the solver settings and the forward coordinates,
never a second copy of the model.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

import numpy as np

from calibration.sbi_0p1c_diagnostics import qv_pair_metrics, qv_residual_components
from calibration.sbi_0p1c_intake import sha256
from calibration.sbi_0p1c_observation import load_config as load_base_config
from calibration.sbi_0p1c_prior import domain_diagnostics
from calibration.sbi_0p1c_split import _cell_owners


ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT / "configs/sbi_0p1c_physical_prior.json"
PILOT_CONFIG = ROOT / "configs/sbi_0p1c_physical_pilot.json"
SCOPE = "real_observation_11d_identification_and_forward_overlay"
FORWARD_LABELS = ("posterior_mean", "posterior_draw_low", "posterior_draw_high")
SPREAD_DIMENSION = 10
CHECKPOINTS = (100, 200, 300, 400, 500)
OBSERVATION_NAME = "observation_qv.npy"
OUTPUT_NAME = "real_identification"
REQUIRED_ARTIFACTS = ("identification_report.json", "posterior_draws.npy", "forwards.npz",
                      "overlay.png", "manifest.json")
DIMENSION_NAMES = ("log10_D_s_n", "log10_D_s_p", "log10_k_n", "log10_k_p", "D_e", "sigma_e",
                   "log10_R_f", "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_config(path, base_config_path=BASE_CONFIG):
    """Validate the identification budget and merge it onto the base observation/prior contract.

    The base contract stays the single authority for the protocol, prior and fixed physics.
    Solver settings are repeated in this budget for provenance, then checked against the
    registered physical pilot before any forwards can run.
    """
    base_config_path = Path(base_config_path)
    own = json.loads(Path(path).read_text())
    if own.get("experiment") != "SBI_0.1C" or own.get("scope") != SCOPE:
        raise ValueError("unexpected SBI_0.1C real-identification contract")
    if own.get("approved") is not True:
        raise ValueError("the real-identification budget is not approved")
    if own.get("training_allowed") is not False or own.get("replace_failed_candidates") is not False:
        raise ValueError("real identification neither trains nor replaces failed candidates")
    if own.get("base_config_sha256") != sha256(base_config_path):
        raise ValueError("base observation/prior contract changed since this budget was written")
    pilot = json.loads(PILOT_CONFIG.read_text())
    if (own.get("solver") != pilot.get("solver")
            or own.get("output_period_s") != pilot.get("output_period_s")):
        raise ValueError("solver and output period must match the registered physical-pilot contract")
    forwards = own["forwards"]
    if tuple(forwards["labels"]) != FORWARD_LABELS or forwards["spread_dimension"] != SPREAD_DIMENSION:
        raise ValueError("forward labels or spread dimension changed")
    return {**load_base_config(base_config_path), **own}


def _registered_record(root, cell_id, cycle):
    """The one registry row for this cell and checkpoint, with its source identity."""
    with (root / "records.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if int(row["cell_id"]) == cell_id and int(row["nominal_checkpoint_cycles"]) == cycle]
    if len(rows) != 1:
        raise ValueError(f"expected exactly one registry row for cell {cell_id} at {cycle} cycles")
    return rows[0]


def select_observation(config, observation_root, split_config_path):
    """Take the registered curve for this budget, choosing the cell by identity alone."""
    identification = config["identification"]
    root, piece = Path(observation_root), identification["piece"]
    cycle = int(identification["nominal_checkpoint_cycles"])
    if cycle not in CHECKPOINTS:
        raise ValueError(f"checkpoint {cycle} is not one of the registered RPT cycles")
    owners = _cell_owners(json.loads(Path(split_config_path).read_text()))
    eligible = sorted(cell for cell, owner in owners.items()
                      if owner == piece and (root / f"cell_{cell}" / f"rpt_{cycle}" / OBSERVATION_NAME).is_file())
    if not eligible:
        raise ValueError(f"no encoded {piece} observation at {cycle} cycles under {root}")
    cell = eligible[0]
    expected = identification["expected_cell_id"]
    if cell != expected:
        raise ValueError(f"expected_cell_id is {expected}, but the registered selection rule derives cell {cell}")

    directory = root / f"cell_{cell}" / f"rpt_{cycle}"
    path = directory / OBSERVATION_NAME
    report = json.loads((directory / "report.json").read_text())
    record = _registered_record(root, cell, cycle)
    for field, value in (("experiment", "SBI_0.1C"), ("dataset_role", "Joule-adapted"),
                         ("cell_id", cell), ("nominal_checkpoint_cycles", cycle),
                         ("status", "encoded_not_inferred")):
        if report.get(field) != value:
            raise ValueError(f"observation report {field} is not {value!r}")
    if record["status"] != "encoded_not_inferred" or report.get("source_member") != record["source_member"]:
        raise ValueError("observation registry and report disagree on source identity or status")
    digest = sha256(path)
    if digest != report["observation_sha256"]:
        raise ValueError(f"observation sha256 changed since encoding: {path}")
    observation = np.load(path)
    if observation.shape != (100, 2) or observation.dtype != np.float32 or not np.isfinite(observation).all():
        raise ValueError("expected the frozen finite (100,2) float32 observation encoding")
    return {"cell_id": cell, "piece": piece, "nominal_checkpoint_cycles": cycle,
            "source_member": record["source_member"], "observation": observation,
            "observation_sha256": digest, "observation_path": str(path)}


def posterior_sampler(config, run_root, *, device="cpu"):
    """The published posterior as a plain callable, so the solve path stays injectable."""
    import torch

    from calibration.sbi_0p1c_posterior import Sbi0p1cPosterior

    settings = config["identification"]
    posterior = Sbi0p1cPosterior.load(Path(run_root), config, device=device)
    torch.manual_seed(int(settings["seed"]))

    def sample(observation):
        return posterior.sample((int(settings["num_samples"]),), x=np.asarray(observation)).detach().cpu().numpy()

    return sample


def identify(observation, config, *, sampler):
    """Reduce the posterior over this curve to the forwarded coordinates.

    The first coordinate is the posterior mean, which is a summary and not a sample; it is
    refused rather than repaired if it leaves the joint physical region. The other two are real
    draws sitting at the low and high quantiles of the best-identified dimension, so the overlay
    shows the spread the data cannot resolve rather than an invented perturbation.
    """
    values = np.asarray(sampler(np.asarray(observation)), dtype=float)
    if values.ndim != 2 or values.shape[1] != 11 or values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("the posterior sampler must return a finite (n, 11) array of model coordinates")
    if not domain_diagnostics(values, config)["valid"].all():
        raise ValueError("posterior draws left the joint physical region; the region mask is part of the contract")
    mean = values.mean(axis=0)
    if not domain_diagnostics(mean[None, :], config)["valid"][0]:
        raise ValueError("the posterior mean left the joint physical region and is not repaired into one here")
    dimension = int(config["forwards"]["spread_dimension"])
    low_quantile, high_quantile = (float(q) for q in config["forwards"]["quantiles"])
    column = values[:, dimension]

    def nearest(quantile):
        return values[int(np.argmin(np.abs(column - np.quantile(column, quantile))))]

    coordinates = np.vstack([mean, nearest(low_quantile), nearest(high_quantile)])
    return {"draws": values, "posterior_mean": mean, "posterior_std": values.std(axis=0),
            "candidate_coordinates": coordinates, "labels": list(config["forwards"]["labels"])}


def run_forwards(coordinates, config, *, runner):
    """Solve the DFN forward once per coordinate under the registered solver and protocol."""
    from calibration.sbi_0p1c_dfn_pilot import run_dfn

    runner = run_dfn if runner is None else runner
    return [runner(np.asarray(row, dtype=float), config, config) for row in np.asarray(coordinates, dtype=float)]


def overlap_report(measured, results, config):
    """Per-forward capacity and voltage discrepancies on shared physical capacity."""
    summary = {}
    for label, result in zip(config["forwards"]["labels"], results):
        simulated = np.asarray(result["observation"])
        summary[label] = {**qv_pair_metrics(measured, simulated, config),
                          **qv_residual_components(measured, simulated, config)}
    return summary


def plot_overlap(measured, results, path, config):
    """Overlay the measurement with every forward, plus the voltage residual of each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocol = config["protocol"]
    low, span = protocol["lower_voltage_v"], protocol["upper_voltage_v"] - protocol["lower_voltage_v"]
    nominal = protocol["nominal_capacity_ah"]

    def physical(observation):
        values = np.asarray(observation, dtype=float)
        return values[:, 0] * nominal, values[:, 1] * span + low

    figure, (top, bottom) = plt.subplots(2, 1, figsize=(8.0, 8.0), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 1]})
    q_measured, v_measured = physical(measured)
    top.plot(q_measured, v_measured, color="black", lw=2.2, label="measured RPT", zorder=5)
    colors = ("#1f77b4", "#2ca02c", "#d62728")
    summary = overlap_report(measured, results, config)
    for (label, result), color in zip(zip(config["forwards"]["labels"], results), colors):
        q_simulated, v_simulated = physical(result["observation"])
        entry = summary[label]
        top.plot(q_simulated, v_simulated, color=color, lw=1.4, alpha=0.85,
                 label=f"{label}: RMS {entry['voltage_rmse_v'] * 1000:.1f} mV, "
                       f"capacity {entry['capacity_delta_ah'] * 1000:+.0f} mAh")
        common = (q_measured >= q_simulated[0]) & (q_measured <= q_simulated[-1])
        bottom.plot(q_measured[common],
                    (np.interp(q_measured[common], q_simulated, v_simulated) - v_measured[common]) * 1000,
                    color=color, lw=1.4, alpha=0.85, label=label)
    top.set_ylabel("terminal voltage [V]")
    top.set_title(f"cell {config['identification']['expected_cell_id']} RPT discharge: "
                  f"measurement vs DFN at identified 11D")
    top.legend(loc="lower left", fontsize=8)
    top.grid(alpha=0.3)
    bottom.axhline(0.0, color="black", lw=0.8)
    bottom.set_xlabel("discharge capacity [Ah]")
    bottom.set_ylabel("simulated - measured [mV]")
    bottom.legend(loc="upper left", fontsize=8)
    bottom.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def identify_real_observation(config_path, split_config_path, observation_root, run_root, output_root,
                              *, sampler=None, runner=None, device="cpu", metadata=None,
                              before_publish=None):
    """Identify one real curve, forward it, compare and publish the overlay."""
    config = load_config(config_path)
    output = Path(output_root)
    target = output / OUTPUT_NAME
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    chosen = select_observation(config, observation_root, split_config_path)
    sampler = posterior_sampler(config, run_root, device=device) if sampler is None else sampler
    identified = identify(chosen["observation"], config, sampler=sampler)
    results = run_forwards(identified["candidate_coordinates"], config, runner=runner)
    summary = overlap_report(chosen["observation"], results, config)

    report = {
        "schema_version": 1, "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "real_identification_complete", "created_utc": _utc(),
        "cell_id": chosen["cell_id"], "split_piece": chosen["piece"],
        "nominal_checkpoint_cycles": chosen["nominal_checkpoint_cycles"],
        "source_member": chosen["source_member"], "observation_sha256": chosen["observation_sha256"],
        "selection_rule": config["identification"]["selection_rule"],
        "posterior_run_root": str(run_root), "device": device, "seed": config["identification"]["seed"],
        "run_verification": metadata,
        "dimension_names": list(DIMENSION_NAMES),
        "identification": {
            "sample_count": int(identified["draws"].shape[0]),
            "posterior_mean": identified["posterior_mean"].tolist(),
            "posterior_std": identified["posterior_std"].tolist(),
            "forward_coordinates": identified["candidate_coordinates"].tolist(),
            "forward_labels": list(identified["labels"]),
            "spread_dimension": DIMENSION_NAMES[SPREAD_DIMENSION],
        },
        "overlap": summary,
        "forward_diagnostics": {label: result["diagnostics"]
                                for label, result in zip(identified["labels"], results)},
        "real_cells_used": True,
        "parameter_truth_available": False,
        "worst_forward_voltage_rmse_v": max(entry["voltage_rmse_v"] for entry in summary.values()),
        "annotations": {
            "verdict_emitted": False,
            "fit_is_not_identification": "A real RPT has no 11D truth, so agreement is the only "
                                         "evidence available and it cannot distinguish correct "
                                         "parameters from parameters that reproduce one curve.",
            "unidentified_dimensions_are_prior_not_data": [
                "D_e", "sigma_e", "log10_R_f"],
        },
        "interpretation": ("One measured RPT curve inverted to 11D and solved forward again. "
                           "Descriptive only: no truth, no acceptance threshold and no claim that "
                           "the identified coordinates are the cell's parameters."),
        "package_versions": {},
    }
    try:
        import importlib.metadata

        report["package_versions"] = {name: importlib.metadata.version(name)
                                      for name in ("numpy", "pandas", "pybamm", "casadi", "torch", "sbi")}
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - environment dependent
        pass

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".identification_staging_", dir=output) as staging:
        stage = Path(staging)
        np.save(stage / "posterior_draws.npy", identified["draws"])
        arrays = {"measured_qv": np.asarray(chosen["observation"])}
        for label, result in zip(identified["labels"], results):
            arrays[f"observation_{label}"] = np.asarray(result["observation"])
            trace = result["trace"]
            for column in ("time_s", "capacity_ah", "voltage_v", "current_a"):
                arrays[f"trace_{label}_{column}"] = np.asarray(trace[column])
        np.savez_compressed(stage / "forwards.npz", **arrays)
        plot_overlap(chosen["observation"], results, stage / "overlay.png", config)
        report["files_sha256"] = {}
        _write_json(stage / "identification_report.json", report)
        for name in ("posterior_draws.npy", "forwards.npz", "overlay.png", "identification_report.json"):
            report["files_sha256"][name] = sha256(stage / name)
        _write_json(stage / "manifest.json", report)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        if before_publish is not None:
            before_publish()
        stage.rename(target)
    return {**report, "output_directory": str(target)}
