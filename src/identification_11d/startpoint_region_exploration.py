"""Quasi-static OCP-Q candidate exploration; no kinetics, clock or DFN solve."""

import numpy as np
import pybamm
import json
from pathlib import Path
import tempfile

import pandas as pd

from identification_11d.startpoint_prior import domain_diagnostics, sample_prior
from identification_11d.startpoint_simulation import _physical_qv, solid_inventory_limits
from data_processing.mj1_raw_qv import sha256, validate_output_root
from data_processing.mj1_raw_qv import load_config
from configs.cell_specs import lg_mj1_spec as mj1


def backbone_profiles(capacity_ah, coordinates, config):
    """Evaluate mean-sto OCP backbones on the supplied physical Q axis.

    These are not complete CC-CV simulation observations. All eleven coordinates
    remain attached to each candidate; only the four inventory/initial-state
    coordinates enter this diagnostic approximation. Unsupported sto is retained
    for diagnosis and its voltage is NaN, never clipped or padded to a cutoff.
    """
    q = np.asarray(capacity_ah, dtype=float)
    if (q.ndim != 1 or len(q) == 0 or not np.isfinite(q).all()
            or q[0] < 0 or np.any(np.diff(q) <= 0)):
        raise ValueError("capacity axis must be finite, nonnegative and strictly increasing")
    values = np.asarray(coordinates, dtype=float)
    if not domain_diagnostics(values, config)["valid"].all():
        raise ValueError("backbone candidates must remain in the joint prior domain")
    faraday = float(pybamm.constants.F.evaluate())
    n_scale = mj1.AREA * mj1.L_N * mj1.CS_MAX_N * faraday / 3600
    p_scale = mj1.AREA * mj1.L_P * mj1.CS_MAX_P * faraday / 3600
    theta_n = values[:, 9, None] - q[None, :] / (n_scale * values[:, 7, None])
    theta_p = values[:, 10, None] + q[None, :] / (p_scale * values[:, 8, None])
    valid = (theta_n >= 0) & (theta_n <= 1) & (theta_p >= 0) & (theta_p <= 1)
    voltage = np.full(theta_n.shape, np.nan)
    if valid.any():
        voltage[valid] = (mj1.cathode_ocp_mj1(pybamm.Array(theta_p[valid]))
                          - mj1.anode_ocp_mj1(pybamm.Array(theta_n[valid]))).evaluate().ravel()
    return {"theta_n": theta_n, "theta_p": theta_p, "voltage_v": voltage,
            "valid_sto": valid, "full_capacity_supported": valid.all(axis=1)}


def rank_backbones(capacity_ah, voltage_v, coordinates, config):
    """A descriptive full-Q voltage RMS ranking, not a likelihood or fit gate."""
    q = np.asarray(capacity_ah, dtype=float)
    measured = np.asarray(voltage_v, dtype=float)
    if measured.shape != q.shape or not np.isfinite(measured).all():
        raise ValueError("source voltage must be finite and match the capacity axis")
    values = np.asarray(coordinates, dtype=float)
    # Validate the axis/domain even for an empty pool; bound memory for real pools.
    backbone_profiles(q, values[:0], config)
    scores = np.full(len(values), np.inf)
    supported = np.zeros(len(values), dtype=bool)
    for start in range(0, len(values), 512):
        stop = min(start + 512, len(values))
        profiles = backbone_profiles(q, values[start:stop], config)
        complete = profiles["full_capacity_supported"]
        supported[start:stop] = complete
        indices = np.flatnonzero(complete) + start
        difference = profiles["voltage_v"][complete] - measured[None, :]
        scores[indices] = np.sqrt(np.mean(difference**2, axis=1))
    return {"voltage_rmse_v": scores, "full_capacity_supported": supported,
            "ranking": np.argsort(scores, kind="stable")}


def explore_regions(config_path, observation_root, output_root, *, count=20000, seed=12, max_proposals=100000):
    """Publish a finite-pool diagnostic ranking, never change or train a prior."""
    config = load_config(config_path)
    observation_root, output_root = Path(observation_root), validate_output_root(output_root)
    target = output_root / "11d-regions"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    manifest_path, records_path = observation_root / "manifest.json", observation_root / "records.csv"
    manifest = json.loads(manifest_path.read_text())
    records = pd.read_csv(records_path)
    if (len(records) != manifest["record_count"]
            or records.duplicated(["cell_id", "nominal_checkpoint_cycles"]).any()):
        raise ValueError("registered observation count or identity changed")
    curves = []
    for row in records.itertuples(index=False):
        if row.status != "encoded_not_inferred":
            continue
        report_path = observation_root / row.report
        if not report_path.resolve().is_relative_to(observation_root.resolve()):
            raise ValueError("observation report escapes its root")
        source = json.loads(report_path.read_text())
        path = report_path.parent / "observation_qv.npy"
        if (not path.resolve().is_relative_to(observation_root.resolve())
                or sha256(path) != source["observation_sha256"]):
            raise ValueError(f"registered observation changed: {path.name}")
        if (source["cell_id"] != row.cell_id or source["nominal_checkpoint_cycles"] != row.nominal_checkpoint_cycles
                or source["time_reconstructed"] or source["experimental_noise_added"]):
            raise ValueError("observation identity or source representation changed")
        observation = np.load(path)
        q, v = _physical_qv(observation, config)
        if np.float32(source["endpoint_capacity_ah"] / config["protocol"]["nominal_capacity_ah"]) != observation[-1, 0]:
            raise ValueError("observation capacity and source endpoint disagree")
        curves.append((source, q, v, sha256(report_path)))
    if len(curves) != manifest["encoded_count"] or not curves:
        raise ValueError("registered encoded observation count changed")
    curves.sort(key=lambda curve: (curve[0]["endpoint_capacity_ah"], curve[0]["source_member"]))
    representatives = [curves[0], curves[len(curves) // 2], curves[-1]]
    pool, sampling = sample_prior(config, count, seed=seed, max_proposals=max_proposals)
    inventory = solid_inventory_limits(pool, config)
    ocv = domain_diagnostics(pool, config)["ocv_v"]
    scores, masks, candidates, bounds, details = [], [], [], [], []
    names = [p["name"] for p in config["prior"]["parameters"]][7:]
    for label, (source, q, v, source_report_hash) in zip(("minimum", "median", "maximum"), representatives):
        result = rank_backbones(q, v, pool, config)
        scores.append(result["voltage_rmse_v"])
        masks.append(result["full_capacity_supported"])
        finite = result["ranking"][np.isfinite(result["voltage_rmse_v"][result["ranking"]])]
        identity = {"target": label, "cell_id": source["cell_id"],
                    "nominal_checkpoint_cycles": source["nominal_checkpoint_cycles"],
                    "source_member": source["source_member"], "quality_notes": source["quality_notes"]}
        details.append({**identity, "source_endpoint_capacity_ah": source["endpoint_capacity_ah"],
                        "encoded_endpoint_capacity_ah": float(q[-1]), "observation_sha256": source["observation_sha256"],
                        "source_report_sha256": source_report_hash, "whole_capacity_supported_count": len(finite),
                        "best_voltage_rmse_v": float(result["voltage_rmse_v"][finite[0]]) if len(finite) else None})
        for rank, index in enumerate(finite[:100], 1):
            candidates.append({**identity, "rank": rank, "pool_id": int(index),
                               "voltage_rmse_v": float(result["voltage_rmse_v"][index]),
                               "initial_ocv_v": float(ocv[index]),
                               "capacity_ceiling_ah": float(inventory["capacity_ceiling_ah"][index]),
                               **{name: float(pool[index, j + 7]) for j, name in enumerate(names)}})
        for limit in (1, 10, 100):
            selected = finite[:limit]
            if not len(selected):
                continue
            for j, name in enumerate(names):
                values = pool[selected, j + 7]
                bounds.append({"target": label, "diagnostic_top_count": len(selected), "parameter": name,
                               "minimum": float(values.min()), "median": float(np.median(values)),
                               "maximum": float(values.max()),
                               "worst_voltage_rmse_v": float(result["voltage_rmse_v"][selected[-1]])})
    endpoints = np.asarray([curve[0]["endpoint_capacity_ah"] for curve in curves])
    starts = np.asarray([curve[2][0] for curve in curves])
    ends = np.asarray([curve[2][-1] for curve in curves])
    report = {"experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
              "status": "finite_pool_backbone_candidate_exploration_not_parameter_identification",
              "observed_curve_count": len(curves), "pool_count": len(pool), "sampling": sampling,
              "representative_rule": "actual capacity minimum/median/maximum, stable source-member tie order",
              "ranking_rule": "unweighted voltage RMS on the registered 100-point uniform physical Q grid covering the full source capacity; unsupported sto not scored",
              "all_observed_curves": {
                  "capacity_minimum_ah": float(endpoints.min()),
                  "capacity_median_ah": float(np.median(endpoints)),
                  "capacity_maximum_ah": float(endpoints.max()),
                  "start_voltage_minimum_v": float(starts.min()),
                  "start_voltage_maximum_v": float(starts.max()),
                  "start_voltage_above_4p2_count": int((starts > 4.2).sum()),
                  "end_voltage_below_2p5_count": int((ends < 2.5).sum()),
              },
              "representatives": details, "backbone_parameter_indices": [7, 8, 9, 10],
              "parameter_order": [p["name"] for p in config["prior"]["parameters"]],
              "seven_other_coordinates": "retained in pool, omitted from backbone, not estimated or permanently frozen",
              "rank_groups": "finite-pool order statistics, not posterior intervals or a new prior box",
              "backbone_is_complete_cccv": False, "new_forward_count": 0,
              "experimental_noise_added": False, "voltage_clipped": False, "time_reconstructed": False,
              "prior_changed": False, "training_started": False, "posterior_generated": False,
              "config_sha256": sha256(config_path), "module_sha256": sha256(__file__),
              "observation_manifest_sha256": sha256(manifest_path), "observation_records_sha256": sha256(records_path)}
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".regions_staging_", dir=output_root) as staging:
        stage = Path(staging)
        np.save(stage / "pool_coordinates_11.npy", pool)
        np.savez_compressed(stage / "backbone_scores.npz", voltage_rmse_v=np.asarray(scores),
                            full_capacity_supported=np.asarray(masks))
        pd.DataFrame(candidates).to_csv(stage / "ranked_candidates.csv", index=False)
        pd.DataFrame(bounds).to_csv(stage / "rank_order_statistic_bounds.csv", index=False)
        report["pool_sha256"] = sha256(stage / "pool_coordinates_11.npy")
        report["scores_sha256"] = sha256(stage / "backbone_scores.npz")
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return report
