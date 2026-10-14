"""Close the measured-to-simulated loop on every encoded RPT curve and summarize the metrics.

The single-curve closure (``sbi_0p1c_real_identification``, job 38078) answers "can this one
0.1C curve be reproduced?" for one registered curve. This module answers the corpus question:
for all 401 encoded Joule RPT discharge curves, invert the measured Q-V with the published
posterior, solve the DFN forward at the identified coordinates, and reduce the whole thing to
one metric table plus an aggregate summary.

What the summary is and is not. A real RPT has no 11D truth, so every number here is
descriptive. A low voltage RMS means the DFN at those coordinates reproduces that measured
curve; it does not mean the coordinates are the cell's parameters, and a per-curve difference
between two cells mixes parameter difference with everything the 11D snapshot cannot express
(initial state, RPT preparation, cell-to-cell manufacturing spread). The summary therefore
carries no threshold, no verdict and no truth, and it never silently drops a curve: a curve
whose posterior draws or forward solve fail is counted and listed, not skipped.

Two controls keep the comparison honest. The curves are enumerated from the registry alone,
in registry order, so nothing is included or excluded by looking at it; and every metric is
grouped by split piece as well as overall, because the 57 development cells are not a blind
evaluation set -- 38078 already inverted one of them.

One shared-coordinate baseline runs alongside the per-curve identification, so the summary can
say how much the per-curve inversion buys over a single fixed parameter set. That baseline is
derived from the run's own posterior means; it is not an extra fit and not a new prior.
"""

import csv
import multiprocessing
import os
from pathlib import Path
import tempfile
import traceback
from datetime import datetime, timezone

import numpy as np

from calibration.sbi_0p1c_diagnostics import _physical_qv, qv_pair_metrics, qv_residual_components
from calibration.sbi_0p1c_intake import sha256
from calibration.sbi_0p1c_observation import load_config as load_base_config
from calibration.sbi_0p1c_prior import domain_diagnostics
from calibration.sbi_0p1c_split import _cell_owners


ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT / "configs/sbi_0p1c_physical_prior.json"
PILOT_CONFIG = ROOT / "configs/sbi_0p1c_physical_pilot.json"
SCOPE = "all_rpt_closed_loop_identification_and_metric_summary"
FORWARD_LABELS = ("posterior_mean", "posterior_draw_low", "posterior_draw_high")
SPREAD_DIMENSION = 10
CHECKPOINTS = (100, 200, 300, 400, 500)
PIECES = ("development", "validation", "test")
OBSERVATION_NAME = "observation_qv.npy"
OUTPUT_NAME = "closed_loop"
DIMENSION_NAMES = ("log10_D_s_n", "log10_D_s_p", "log10_k_n", "log10_k_p", "D_e", "sigma_e",
                   "log10_R_f", "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init")
SUMMARY_METRICS = ("voltage_rmse_v", "mean_voltage_delta_v", "capacity_delta_ah",
                   "initial_voltage_delta_v", "common_capacity_point_fraction", "max_abs_residual_v")
METRIC_COLUMNS = (
    "index", "cell_id", "split_piece", "nominal_checkpoint_cycles", "nominal_protocol",
    "source_member", "label", "status",
    "measured_capacity_ah", "simulated_capacity_ah", "capacity_delta_ah", "capacity_relative_error",
    "initial_voltage_delta_v", "voltage_rmse_v", "mean_voltage_delta_v",
    "common_capacity_point_count", "common_capacity_point_fraction", "full_measured_capacity_covered",
    "start_voltage_residual_v", "start_squared_error_fraction", "remaining_common_voltage_rmse_v",
    "max_abs_residual_v", "residual_capacity_ah_at_max",
    "termination_ok", "terminations", "cv_duration_s", "endpoint_capacity_ah", "duration_s",
    "error_type", "error")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json_dump(payload, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def json_dump(payload, handle):
    import json

    json.dump(payload, handle, indent=2, sort_keys=False, default=_json_default)


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _to_numpy(values):
    """Accept either a torch tensor or a plain array, so the solve path stays injectable."""
    detached = values.detach().cpu().numpy() if hasattr(values, "detach") else values
    return np.asarray(detached, dtype=float)


def load_config(path, base_config_path=BASE_CONFIG):
    """Validate the corpus budget and merge it onto the base observation/prior contract.

    The base contract stays the single authority for the protocol, prior and fixed physics.
    Solver settings are repeated in this budget for provenance, then checked against the
    registered physical pilot before any forwards can run.
    """
    base_config_path = Path(base_config_path)
    own = json_load(Path(path))
    if own.get("experiment") != "SBI_0.1C" or own.get("scope") != SCOPE:
        raise ValueError("unexpected SBI_0.1C closed-loop contract")
    if own.get("approved") is not True:
        raise ValueError("the closed-loop budget is not approved")
    if own.get("training_allowed") is not False or own.get("replace_failed_candidates") is not False:
        raise ValueError("closed-loop evaluation neither trains nor replaces failed candidates")
    if own.get("base_config_sha256") != sha256(base_config_path):
        raise ValueError("base observation/prior contract changed since this budget was written")
    pilot = json_load(PILOT_CONFIG)
    if (own.get("solver") != pilot.get("solver")
            or own.get("output_period_s") != pilot.get("output_period_s")):
        raise ValueError("solver and output period must match the registered physical-pilot contract")
    forwards = own["forwards"]
    if tuple(forwards["labels"]) != FORWARD_LABELS or forwards["spread_dimension"] != SPREAD_DIMENSION:
        raise ValueError("forward labels or spread dimension changed")
    identification = own["identification"]
    if identification.get("piece") != "all":
        raise ValueError("the closed loop covers every encoded record, not a split piece")
    if int(identification.get("num_samples", 0)) < 1:
        raise ValueError("the posterior sample count must be positive")
    baseline = own["baseline"]
    if baseline.get("enabled") is not True or not str(baseline.get("label", "")).strip():
        raise ValueError("the shared-coordinate baseline is part of this contract and cannot be disabled")
    if baseline["label"] in FORWARD_LABELS:
        raise ValueError("the baseline label must not collide with a per-curve forward label")
    return {**load_base_config(base_config_path), **own}


def json_load(path):
    import json

    return json.loads(Path(path).read_text())


def protocol_of(source_member, cycle):
    """The nominal protocol of one RPT, read from the registered source member path.

    Registered members are ``<prefix>/<prefix>_<cell>.csv`` where the prefix is the cell's
    protocol history up to and including this checkpoint, so the letter at the checkpoint's
    index is this curve's protocol. Nothing is inferred beyond the registered path.
    """
    prefix = str(source_member).split("/")[0]
    index = CHECKPOINTS.index(int(cycle))
    if len(prefix) <= index:
        raise ValueError(f"source member {source_member!r} does not reach checkpoint {cycle}")
    return prefix[index]


def _registered_rows(root):
    manifest = json_load(root / "manifest.json")
    if manifest.get("experiment") != "SBI_0.1C" or manifest.get("dataset_role") != "Joule-adapted":
        raise ValueError("observations require SBI_0.1C Joule-adapted identities")
    with (root / "records.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(int(row["cell_id"]), int(row["nominal_checkpoint_cycles"])) for row in rows]
    expected = {(cell, cycle) for cell in range(1, 82) for cycle in CHECKPOINTS}
    if len(rows) != 405 or set(keys) != expected or len(set(keys)) != 405:
        raise ValueError("expected 405 unique cell/RPT records covering all five checkpoints")
    return manifest, sorted(rows, key=lambda row: (int(row["cell_id"]), int(row["nominal_checkpoint_cycles"])))


def enumerate_observations(observation_root, split_config_path):
    """Every encoded curve in registry order, verified against its own report and hash.

    Encoding status, not the curve, decides inclusion: a rejected record is reported as
    rejected with its registered reason and is never repaired or re-encoded here.
    """
    root = Path(observation_root)
    manifest, rows = _registered_rows(root)
    owners = _cell_owners(json_load(split_config_path))
    observations, rejected = [], []
    for row in rows:
        cell, cycle = int(row["cell_id"]), int(row["nominal_checkpoint_cycles"])
        if owners[cell] not in PIECES:
            raise ValueError(f"cell {cell} has no registered split piece")
        if row["status"] != "encoded_not_inferred":
            rejected.append({"cell_id": cell, "nominal_checkpoint_cycles": cycle,
                             "source_member": row["source_member"], "status": row["status"],
                             "quality_notes": row["quality_notes"]})
            continue
        directory = root / f"cell_{cell}" / f"rpt_{cycle}"
        if row["report"] != (Path(f"cell_{cell}") / f"rpt_{cycle}" / "report.json").as_posix():
            raise ValueError("registered report path does not match cell/RPT identity")
        report = json_load(directory / "report.json")
        for field, value in (("experiment", "SBI_0.1C"), ("dataset_role", "Joule-adapted"),
                             ("cell_id", cell), ("nominal_checkpoint_cycles", cycle),
                             ("status", "encoded_not_inferred"), ("source_member", row["source_member"])):
            if report.get(field) != value:
                raise ValueError(f"observation report {field} is not {value!r}")
        path = directory / OBSERVATION_NAME
        digest = sha256(path)
        if digest != report["observation_sha256"]:
            raise ValueError(f"observation sha256 changed since encoding: {path}")
        observation = np.load(path)
        if observation.shape != (100, 2) or observation.dtype != np.float32 or not np.isfinite(observation).all():
            raise ValueError("expected the frozen finite (100,2) float32 observation encoding")
        observations.append({
            "index": len(observations), "cell_id": cell, "nominal_checkpoint_cycles": cycle,
            "split_piece": owners[cell], "nominal_protocol": protocol_of(row["source_member"], cycle),
            "source_member": row["source_member"], "observation": observation,
            "observation_sha256": digest, "path": str(path)})
    return {"observations": observations, "rejected": rejected, "manifest": manifest}


def load_posterior(run_root, config, device="cpu"):
    """The published posterior, seeded once so the corpus draws are reproducible."""
    import torch

    from calibration.sbi_0p1c_posterior import Sbi0p1cPosterior

    torch.manual_seed(int(config["identification"]["seed"]))
    return Sbi0p1cPosterior.load(Path(run_root), config, device=device)


def _failure(entry, stage, error):
    return {"index": entry["index"], "cell_id": entry["cell_id"],
            "nominal_checkpoint_cycles": entry["nominal_checkpoint_cycles"],
            "source_member": entry["source_member"], "stage": stage, "label": None,
            "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc()}


def _forward_failure(entry, result):
    """A solve that never produced a curve, keyed by (curve, label).

    Forward failures are recorded next to the sampling and coordinate failures rather than only
    as ``status=failed`` rows in ``metrics.csv``: they are the reason a curve is missing from
    the aggregate, and a ``failures.csv`` that omits them reads as "nothing failed".
    """
    return {"index": entry["index"], "cell_id": entry["cell_id"],
            "nominal_checkpoint_cycles": entry["nominal_checkpoint_cycles"],
            "source_member": entry["source_member"], "stage": "forward_solve",
            "label": result["label"], "error_type": result.get("error_type"),
            "error": result.get("error"), "traceback": result.get("traceback", "")}


def sample_curves(posterior, observations, config):
    """Draw the posterior for every curve, isolating a failure to the curve that caused it.

    ``sbi``'s batched sampler advances on the minimum accepted count across all conditions in
    the call, so a whole batch can stall on one column. Chunking limits the blast radius, and a
    failing chunk is retried column by column so only the offending curve is recorded as
    failed -- never filled with a substitute.
    """
    settings = config["identification"]
    total = int(settings["num_samples"])
    chunk = max(1, int(settings.get("condition_chunk", 32)))
    x = np.stack([entry["observation"].reshape(-1) for entry in observations]).astype(np.float32)
    draws = np.full((len(observations), total, 11), np.nan, dtype=float)
    filled, failures = [], []
    for start in range(0, len(observations), chunk):
        block = list(range(start, min(start + chunk, len(observations))))
        try:
            drawn = _to_numpy(posterior.sample_batched((total,), x[block]))
            if drawn.shape != (total, len(block), 11):
                raise ValueError(f"the posterior sampler returned {drawn.shape}, expected "
                                 f"{(total, len(block), 11)}")
            for offset, index in enumerate(block):
                draws[index] = drawn[:, offset, :]
                filled.append(index)
        except Exception:
            for index in block:
                try:
                    single = _to_numpy(posterior.sample_batched((total,), x[index:index + 1]))
                    if single.shape != (total, 1, 11):
                        raise ValueError(f"the posterior sampler returned {single.shape}, expected "
                                         f"{(total, 1, 11)}")
                    draws[index] = single[:, 0, :]
                    filled.append(index)
                except Exception as error:
                    failures.append(_failure(observations[index], "posterior_sampling", error))
    return {"draws": draws, "sampled": sorted(set(filled)), "failures": failures}


def select_forward_coordinates(draws, config):
    """Reduce one curve's posterior to the forwarded coordinates.

    The first coordinate is the posterior mean, which is a summary and not a sample; it is
    refused rather than repaired if it leaves the joint physical region. The other two are real
    draws sitting at the low and high quantiles of the best-identified dimension, so the
    overlay shows the spread the data cannot resolve rather than an invented perturbation.
    """
    values = np.asarray(draws, dtype=float)
    if values.ndim != 2 or values.shape[1] != 11 or values.shape[0] < 1 or not np.isfinite(values).all():
        raise ValueError("expected a finite (n, 11) matrix of model coordinates")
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


def baseline_coordinates(means, config):
    """One shared coordinate set, derived from this run without fitting anything new.

    The pooled mean of the per-curve posterior means is the natural single parameter set, but
    the joint physical region is not convex, so the pooled mean can fall outside it. When it
    does, the nearest individual posterior mean is used and the substitution is recorded rather
    than repaired: the baseline must stay inside the same region every per-curve answer obeys.
    """
    values = np.asarray(means, dtype=float)
    if values.ndim != 2 or values.shape[1] != 11 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("expected a finite (n, 11) matrix of posterior means")
    pooled = values.mean(axis=0)
    if domain_diagnostics(pooled[None, :], config)["valid"][0]:
        return {"coordinates": pooled, "mode": "pooled_posterior_mean", "distance": 0.0}
    distance = np.linalg.norm(values - pooled[None, :], axis=1)
    nearest = int(np.argmin(distance))
    return {"coordinates": values[nearest], "mode": "nearest_curve_posterior_mean",
            "distance": float(distance[nearest]), "source_index": nearest}


def _solve(entry, label, coordinates, config, runner):
    try:
        if runner is None:
            from calibration.sbi_0p1c_dfn_pilot import run_dfn

            runner = run_dfn
        result = runner(np.asarray(coordinates, dtype=float), config, config)
        return {"index": entry["index"], "label": label, "status": "ok",
                "observation": np.asarray(result["observation"]), "diagnostics": result["diagnostics"]}
    except Exception as error:
        return {"index": entry["index"], "label": label, "status": "failed",
                "error_type": type(error).__name__, "error": str(error),
                "traceback": traceback.format_exc()}


def _solve_task(payload):
    entry, label, coordinates, config = payload
    return _solve(entry, label, coordinates, config, None)


def run_solves(tasks, config, *, runner=None, workers=1, progress=None):
    """One DFN solve per (curve, label); a failed solve is recorded, never replaced.

    ``tasks`` is a list of ``(entry, label, coordinates)``. With ``runner`` given the solves run
    in this process, which is what the tests use; otherwise they are spread over ``workers``
    spawned processes, because each solve rebuilds a PyBaMM model and a worker restart bounds
    the memory that accumulates.
    """
    if not tasks:
        return []
    if runner is not None:
        return [_solve(entry, label, coordinates, config, runner)
                for entry, label, coordinates in tasks]
    payloads = [(entry, label, np.asarray(coordinates, dtype=float), config)
                for entry, label, coordinates in tasks]
    results = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=max(1, int(workers)), maxtasksperchild=64) as pool:
        for done, result in enumerate(pool.imap_unordered(_solve_task, payloads, chunksize=1), 1):
            results.append(result)
            if progress is not None and done % 25 == 0:
                progress(done, len(payloads))
    return results


def curve_metrics(measured, simulated, config):
    """Per-forward capacity and voltage discrepancies on shared physical capacity."""
    entry = {**qv_pair_metrics(measured, simulated, config),
             **qv_residual_components(measured, simulated, config)}
    q_measured, v_measured = _physical_qv(measured, config)
    q_simulated, v_simulated = _physical_qv(simulated, config)
    common = (q_measured >= q_simulated[0]) & (q_measured <= q_simulated[-1])
    residual = np.interp(q_measured[common], q_simulated, v_simulated) - v_measured[common]
    worst = int(np.argmax(np.abs(residual)))
    entry["max_abs_residual_v"] = float(abs(residual[worst]))
    entry["residual_capacity_ah_at_max"] = float(q_measured[common][worst])
    entry["capacity_relative_error"] = (entry["capacity_delta_ah"] / entry["measured_capacity_ah"]
                                        if entry["measured_capacity_ah"] else None)
    return entry


def metric_rows(results, observations, config):
    """One row per (curve, forward), including the failures, in registry then label order."""
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    measured = {entry["index"]: entry["observation"] for entry in observations}
    rows = []
    for result in sorted(results, key=lambda item: (item["index"], labels.index(item["label"]))):
        entry = observations[result["index"]]
        row = {"index": entry["index"], "cell_id": entry["cell_id"],
               "split_piece": entry["split_piece"],
               "nominal_checkpoint_cycles": entry["nominal_checkpoint_cycles"],
               "nominal_protocol": entry["nominal_protocol"],
               "source_member": entry["source_member"], "label": result["label"],
               "status": result["status"], "error_type": result.get("error_type"),
               "error": result.get("error")}
        if result["status"] == "ok":
            diagnostics = result["diagnostics"]
            terminations = diagnostics.get("terminations") or []
            row.update({**curve_metrics(measured[result["index"]], result["observation"], config),
                        "termination_ok": bool(terminations),
                        "terminations": "; ".join(terminations),
                        "cv_duration_s": diagnostics.get("cv_duration_s"),
                        "endpoint_capacity_ah": diagnostics.get("endpoint_capacity_ah"),
                        "duration_s": diagnostics.get("duration_s")})
        rows.append(row)
    return rows


def _stats(values):
    finite = np.asarray([value for value in values if value is not None], dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return {"n": int(finite.size), "mean": float(finite.mean()), "std": float(finite.std()),
            "median": float(np.median(finite)), "q10": float(np.quantile(finite, 0.10)),
            "q90": float(np.quantile(finite, 0.90)), "min": float(finite.min()),
            "max": float(finite.max())}


def _group(items):
    return {"curves": len(items),
            "metrics": {name: _stats([item.get(name) for item in items]) for name in SUMMARY_METRICS},
            "full_measured_capacity_covered_fraction": float(np.mean(
                [bool(item.get("full_measured_capacity_covered")) for item in items])) if items else None,
            "termination_ok_fraction": float(np.mean(
                [bool(item.get("termination_ok")) for item in items])) if items else None}


def aggregate(rows):
    """Group every metric by piece, checkpoint and protocol, always alongside the overall row."""
    ok = [row for row in rows if row["status"] == "ok"]
    groupings = {"overall": lambda row: "all",
                 "by_piece": lambda row: row["split_piece"],
                 "by_checkpoint": lambda row: str(row["nominal_checkpoint_cycles"]),
                 "by_protocol": lambda row: row["nominal_protocol"]}
    summary = {}
    for name, key in groupings.items():
        grouped = {}
        for row in ok:
            grouped.setdefault(row["label"], {}).setdefault(key(row), []).append(row)
        summary[name] = {label: {group: _group(items) for group, items in sorted(groups.items())}
                         for label, groups in grouped.items()}
    return summary


def headline(summary, config):
    """The one comparison the summary exists for: per-curve inversion against the baseline."""
    mean_label = config["forwards"]["labels"][0]
    baseline_label = config["baseline"]["label"]
    labels = list(config["forwards"]["labels"]) + [baseline_label]

    def median_rms(block, label, group):
        stats = block.get(label, {}).get(group, {}).get("metrics", {}).get("voltage_rmse_v")
        return None if stats is None else stats["median"]

    entry = {"by_piece": {}}
    for label in labels:
        entry[label] = median_rms(summary["overall"], label, "all")
    entry["overall_median_rms_delta_mv"] = (
        None if entry[mean_label] is None or entry[baseline_label] is None
        else (entry[mean_label] - entry[baseline_label]) * 1000.0)
    for piece in PIECES:
        row = {label: median_rms(summary["by_piece"], label, piece) for label in labels}
        row["median_rms_delta_mv"] = (None if row[mean_label] is None or row[baseline_label] is None
                                      else (row[mean_label] - row[baseline_label]) * 1000.0)
        entry["by_piece"][piece] = row
    return entry


def _plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _ok_rows(rows, label):
    return [row for row in rows if row["status"] == "ok" and row["label"] == label
            and row.get("voltage_rmse_v") is not None]


def plot_rms_by_checkpoint(rows, path, config):
    """Full-Q RMS in mV per checkpoint, per-curve inversion beside the shared baseline."""
    plt = _plotting()
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    colors = ("#1f77b4", "#2ca02c", "#d62728", "#7f7f7f")
    figure, axes = plt.subplots(1, len(labels), figsize=(4.0 * len(labels), 4.2), sharey=True)
    for axis, label, color in zip(axes, labels, colors):
        data = [[row["voltage_rmse_v"] * 1000.0 for row in _ok_rows(rows, label)
                 if row["nominal_checkpoint_cycles"] == cycle] for cycle in CHECKPOINTS]
        if any(values for values in data):
            axis.boxplot(data, showfliers=False, patch_artist=True,
                         boxprops={"facecolor": color, "alpha": 0.55})
            for position, values in enumerate(data, start=1):
                if values:
                    axis.scatter(np.full(len(values), position), values, s=5, color=color,
                                 alpha=0.5, zorder=3)
        axis.set_title(label, fontsize=10)
        axis.set_xticks(range(1, len(CHECKPOINTS) + 1))
        axis.set_xticklabels([str(cycle) for cycle in CHECKPOINTS])
        axis.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("full-Q voltage RMS [mV]")
    for axis in axes:
        axis.set_xlabel("RPT cycle")
    figure.suptitle("Measured RPT Q-V reproduced by the DFN at the identified 11D "
                    "(401 encoded curves)", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_capacity_delta(rows, path, config):
    """Signed simulated-minus-measured capacity in mAh, per-curve inversion beside the baseline."""
    plt = _plotting()
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    colors = ("#1f77b4", "#2ca02c", "#d62728", "#7f7f7f")
    figure, axes = plt.subplots(1, len(labels), figsize=(4.0 * len(labels), 4.0), sharex=True, sharey=True)
    for axis, label, color in zip(axes, labels, colors):
        values = np.asarray([row["capacity_delta_ah"] * 1000.0 for row in _ok_rows(rows, label)
                             if row.get("capacity_delta_ah") is not None])
        if values.size:
            span = max(abs(values.min()), abs(values.max()), 1.0)
            bins = np.linspace(-span, span, 41)
            axis.hist(values, bins=bins, color=color, alpha=0.7)
            axis.axvline(np.median(values), color="black", lw=1.2,
                         label=f"median {np.median(values):+.1f} mAh")
            axis.legend(fontsize=8)
        axis.set_title(label, fontsize=10)
        axis.axvline(0.0, color="black", lw=0.8, ls=":")
        axis.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("curves")
    for axis in axes:
        axis.set_xlabel("simulated - measured capacity [mAh]")
    figure.suptitle("Discharge-capacity agreement over the 401 encoded RPT curves", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_rms_by_piece(rows, path, config):
    """Median full-Q RMS per split piece, so the held-out pieces stay visible on their own."""
    plt = _plotting()
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    colors = ("#1f77b4", "#2ca02c", "#d62728", "#7f7f7f")
    figure, axis = plt.subplots(figsize=(7.5, 4.4))
    width = 0.2
    for offset, (label, color) in enumerate(zip(labels, colors)):
        positions, medians, spreads = [], [], []
        for index, piece in enumerate(PIECES):
            values = [row["voltage_rmse_v"] * 1000.0 for row in _ok_rows(rows, label)
                      if row["split_piece"] == piece]
            positions.append(index + (offset - 1.5) * width)
            medians.append(np.median(values) if values else np.nan)
            spreads.append((np.quantile(values, 0.10), np.quantile(values, 0.90)) if values else (np.nan, np.nan))
        low = [spread[0] for spread in spreads]
        high = [spread[1] for spread in spreads]
        axis.bar(positions, medians, width=width, color=color, alpha=0.8, label=label)
        axis.errorbar(positions, medians, yerr=[np.array(medians) - low, np.array(high) - np.array(medians)],
                      fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
    axis.set_xticks(range(len(PIECES)))
    axis.set_xticklabels([f"{piece}\n({len({row['index'] for row in rows if row['split_piece'] == piece})} curves)"
                          for piece in PIECES])
    axis.set_ylabel("full-Q voltage RMS [mV] (median, 10-90%)")
    axis.set_title("Reproduction of the RPT discharge by split piece; development is not blind",
                   fontsize=11)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3, axis="y")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_representative_overlays(rows, measured, simulated, path, config):
    """For each piece, the best, median and worst reproducing curve, measurement versus DFN."""
    plt = _plotting()
    protocol = config["protocol"]
    low, upper = protocol["lower_voltage_v"], protocol["upper_voltage_v"]
    nominal = protocol["nominal_capacity_ah"]
    mean_label = config["forwards"]["labels"][0]

    def physical(observation):
        values = np.asarray(observation, dtype=float)
        return values[:, 0] * nominal, values[:, 1] * (upper - low) + low

    figure, axes = plt.subplots(len(PIECES), 3, figsize=(12.0, 3.4 * len(PIECES)), sharex=True, sharey=True)
    for row_index, piece in enumerate(PIECES):
        candidates = sorted(_ok_rows(rows, mean_label), key=lambda row: row["voltage_rmse_v"])
        candidates = [row for row in candidates if row["split_piece"] == piece]
        if not candidates:
            continue
        picks = {"best": candidates[0], "median": candidates[len(candidates) // 2], "worst": candidates[-1]}
        for column, (name, row) in enumerate(picks.items()):
            axis = axes[row_index][column]
            key = (row["index"], mean_label)
            q_measured, v_measured = physical(measured[row["index"]])
            q_simulated, v_simulated = physical(simulated[key])
            axis.plot(q_measured, v_measured, color="black", lw=2.0, label="measured")
            axis.plot(q_simulated, v_simulated, color="#1f77b4", lw=1.3,
                      label=f"DFN RMS {row['voltage_rmse_v'] * 1000:.1f} mV")
            axis.set_title(f"{piece} {name}: cell {row['cell_id']} RPT {row['nominal_checkpoint_cycles']}",
                           fontsize=9)
            axis.grid(alpha=0.3)
            axis.legend(fontsize=7, loc="lower left")
            if column == 0:
                axis.set_ylabel("terminal voltage [V]")
    for axis in axes[-1]:
        axis.set_xlabel("discharge capacity [Ah]")
    figure.suptitle("Representative closed-loop overlays: measured RPT versus DFN at the identified 11D",
                    fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_csv(path, rows, columns):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def _render_report(report, rows, path):
    counts, summary = report["counts"], report["aggregate"]
    labels = report["labels"]
    lines = ["# SBI_0.1C closed-loop summary over every encoded MJ1 RPT curve", "",
             f"Created: `{report['created_utc']}`", "",
             "## Coverage", "",
             "| quantity | value |", "| --- | ---: |"]
    for name in ("registry_rows", "encoded_curves", "rejected_records", "identified_curves",
                 "posterior_sampling_failures", "coordinate_failures", "forward_solves_attempted",
                 "forward_solves_ok", "forward_solves_failed"):
        lines.append(f"| {name} | {counts[name]} |")
    lines += ["", "Every curve in the registry is accounted for: rejected records keep their "
                  "registered reason, and no failed curve is dropped or filled in. "
                  "`failures.csv` carries one row per non-ok record at every stage it can fail "
                  "at -- `posterior_sampling`, `forward_coordinate_selection` and `forward_solve` "
                  "(keyed by label) -- so a failed solve appears both there and as a "
                  "`status=failed` row in `metrics.csv`.", "",
              "## Headline", "",
              "Median full-Q voltage RMS over the encoded curves:", "",
              "| label | overall [mV] | " + " | ".join(f"{piece} [mV]" for piece in PIECES) + " |",
              "| --- | ---: | " + " | ".join("---: " for _ in PIECES) + "|"]
    for label in labels:
        overall = report["headline"][label]
        pieces = [report["headline"]["by_piece"][piece][label] for piece in PIECES]
        lines.append(f"| {label} | " + (f"{overall * 1000:.1f}" if overall is not None else "-") + " | "
                     + " | ".join(f"{value * 1000:.1f}" if value is not None else "-" for value in pieces) + " |")
    delta = report["headline"]["overall_median_rms_delta_mv"]
    if delta is not None:
        lines += ["", f"Per-curve inversion minus shared baseline, overall: **{delta:+.1f} mV** "
                      "(negative means the per-curve inversion reproduces the measured curve better)."]
    for name, title in (("by_checkpoint", "By RPT cycle"), ("by_protocol", "By nominal protocol"),
                        ("by_piece", "By split piece")):
        lines += ["", f"## {title}", "",
                  "| group | label | curves | RMS median [mV] | RMS q10-q90 [mV] | "
                  "mean bias [mV] | capacity delta median [mAh] | start bias median [mV] |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label in labels:
            for group, entry in summary[name].get(label, {}).items():
                metrics = entry["metrics"]

                def render(metric, scale):
                    stats = metrics.get(metric)
                    if stats is None:
                        return "-", "-"
                    return (f"{stats['median'] * scale:.1f}",
                            f"{stats['q10'] * scale:.1f} to {stats['q90'] * scale:.1f}")

                rms, rms_range = render("voltage_rmse_v", 1000.0)
                bias, _ = render("mean_voltage_delta_v", 1000.0)
                capacity, _ = render("capacity_delta_ah", 1000.0)
                start, _ = render("initial_voltage_delta_v", 1000.0)
                lines.append(f"| {group} | {label} | {entry['curves']} | {rms} | {rms_range} | "
                             f"{bias} | {capacity} | {start} |")
    lines += ["", "## What this is not", "",
              "- There is no 11D truth for a measured RPT, so nothing here identifies the cells' "
              "parameters. A close overlay is necessary and nowhere near sufficient.",
              "- The published posterior was trained on simulated DFN samples only; real cells never "
              "entered training. The development piece is still not a blind evaluation, because "
              "job 38078 already inverted one of its curves.",
              "- Dimensions the evaluation could not constrain (`D_e`, `sigma_e`, `log10_R_f`) read as "
              "prior wherever they appear; a per-cell difference is not evidence of a per-cell parameter.",
              "- No acceptance threshold, weighting or noise model is defined, and no verdict is emitted."]
    Path(path).write_text("\n".join(lines) + "\n")


def run_closed_loop(config_path, split_config_path, observation_root, run_root, output_root, *,
                    posterior=None, runner=None, device="cpu", workers=1, metadata=None,
                    progress=None, before_publish=None):
    """Invert every encoded curve, forward it, summarize the metrics and publish."""
    config = load_config(config_path)
    output = Path(output_root)
    target = output / OUTPUT_NAME
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    store = enumerate_observations(observation_root, split_config_path)
    observations = store["observations"]
    if posterior is None:
        posterior = load_posterior(run_root, config, device=device)

    sampling = sample_curves(posterior, observations, config)
    failures = list(sampling["failures"])
    identifications = {}
    for index in sampling["sampled"]:
        try:
            identifications[index] = select_forward_coordinates(sampling["draws"][index], config)
        except Exception as error:
            failures.append(_failure(observations[index], "forward_coordinate_selection", error))
    if not identifications:
        raise RuntimeError(f"every curve failed before a single forward could run: {len(failures)} "
                           "recorded failures, and no failed curve is replaced here")

    ordered = sorted(identifications)
    means = np.stack([identifications[index]["posterior_mean"] for index in ordered])
    stds = np.stack([identifications[index]["posterior_std"] for index in ordered])
    baseline = baseline_coordinates(means, config)

    tasks = [(observations[index], label, coordinates)
             for index in ordered
             for label, coordinates in zip(identifications[index]["labels"],
                                           identifications[index]["candidate_coordinates"])]
    tasks += [(observations[index], config["baseline"]["label"], baseline["coordinates"])
              for index in ordered]
    results = run_solves(tasks, config, runner=runner, workers=workers, progress=progress)

    rows = metric_rows(results, observations, config)
    failures += [_forward_failure(observations[result["index"]], result)
                 for result in results if result["status"] != "ok"]
    measured = {entry["index"]: entry["observation"] for entry in observations}
    simulated = {(result["index"], result["label"]): result["observation"]
                 for result in results if result["status"] == "ok"}
    summary = aggregate(rows)
    by_stage = {stage: sum(1 for failure in failures if failure["stage"] == stage)
                for stage in ("posterior_sampling", "forward_coordinate_selection",
                              "forward_solve")}
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    report = {
        "schema_version": 1, "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "all_rpt_closed_loop_complete", "created_utc": _utc(),
        "interpretation": ("Every encoded RPT discharge curve inverted to 11D with the published "
                           "posterior, solved forward under the registered solver and protocol, and "
                           "reduced to one metric table. Descriptive only: no 11D truth exists, no "
                           "threshold is applied and no verdict is emitted."),
        "labels": labels, "dimension_names": list(DIMENSION_NAMES),
        "counts": {"registry_rows": len(observations) + len(store["rejected"]),
                   "encoded_curves": len(observations), "rejected_records": len(store["rejected"]),
                   "identified_curves": len(identifications),
                   "posterior_sampling_failures": by_stage["posterior_sampling"],
                   "coordinate_failures": by_stage["forward_coordinate_selection"],
                   "forward_solves_attempted": len(tasks),
                   "forward_solves_ok": sum(1 for result in results if result["status"] == "ok"),
                   # read from the same records failures.csv is written from, so the table and
                   # the file can never disagree about how many solves failed
                   "forward_solves_failed": by_stage["forward_solve"]},
        "rejected_records": store["rejected"],
        "baseline": {"label": config["baseline"]["label"], "mode": baseline["mode"],
                     "coordinates": baseline["coordinates"].tolist(),
                     "distance_from_pooled_mean": baseline["distance"],
                     "source_index": baseline.get("source_index")},
        "headline": headline(summary, config),
        "aggregate": summary,
        "real_cells_used": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "acceptance_threshold": None,
        "annotations": {
            "fit_is_not_identification": "A real RPT has no 11D truth, so agreement is the only "
                                         "evidence available and it cannot distinguish correct "
                                         "parameters from parameters that reproduce one curve.",
            "unidentified_dimensions_are_prior_not_data": ["D_e", "sigma_e", "log10_R_f"],
            "development_piece_is_not_blind": "The development curves are reported alongside the "
                                              "validation and test curves because every metric is "
                                              "grouped by split piece; job 38078 already inverted one "
                                              "development curve, so that piece is not a blind test.",
            "baseline_is_not_a_fit": "The shared-coordinate baseline reuses this run's own posterior "
                                     "means and adds no fit, prior or budget."},
        "run_verification": metadata, "package_versions": {},
    }
    try:
        import importlib.metadata

        report["package_versions"] = {name: importlib.metadata.version(name)
                                      for name in ("numpy", "pandas", "pybamm", "casadi", "torch", "sbi")}
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - environment dependent
        pass

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".closed_loop_staging_", dir=output) as staging:
        stage = Path(staging)
        _write_csv(stage / "metrics.csv", rows, METRIC_COLUMNS)
        _write_csv(stage / "failures.csv", failures,
                   ("index", "cell_id", "nominal_checkpoint_cycles", "source_member", "stage",
                    "label", "error_type", "error", "traceback"))
        arrays = {"index": np.asarray(ordered), "posterior_mean": means, "posterior_std": stds,
                  "baseline_coordinates": np.asarray(baseline["coordinates"])}
        np.savez_compressed(stage / "posterior_summary.npz", **arrays)
        curves = {f"{observations[index]['cell_id']}_{observations[index]['nominal_checkpoint_cycles']}_measured":
                  np.asarray(measured[index]) for index in ordered}
        for (index, label), observation in simulated.items():
            entry = observations[index]
            curves[f"{entry['cell_id']}_{entry['nominal_checkpoint_cycles']}_{label}"] = np.asarray(observation)
        np.savez_compressed(stage / "simulated_qv.npz", **curves)
        plot_rms_by_checkpoint(rows, stage / "rms_by_checkpoint.png", config)
        plot_capacity_delta(rows, stage / "capacity_delta.png", config)
        plot_rms_by_piece(rows, stage / "rms_by_piece.png", config)
        plot_representative_overlays(rows, measured, simulated, stage / "representative_overlays.png", config)
        _render_report(report, rows, stage / "report.md")
        # summary.json carries the numbers and no hash table of itself; the manifest is the copy
        # that closes over every published file, which is the only way the hashes can be complete.
        _write_json(stage / "summary.json", report)
        hashes = {name: sha256(stage / name) for name in
                  ("metrics.csv", "failures.csv", "summary.json", "report.md", "posterior_summary.npz",
                   "simulated_qv.npz", "rms_by_checkpoint.png", "capacity_delta.png",
                   "rms_by_piece.png", "representative_overlays.png")}
        manifest = {**report, "files_sha256": hashes}
        _write_json(stage / "manifest.json", manifest)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        if before_publish is not None:
            before_publish()
        stage.rename(target)
    return {**manifest, "output_directory": str(target)}
