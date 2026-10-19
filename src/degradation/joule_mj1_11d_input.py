"""Load the registered cell 1, 100-cycle 11D posterior for conditional ageing work."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from calibration.sbi_0p1c_observation import load_config as load_sbi_config
from calibration.sbi_0p1c_prior import domain_diagnostics


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cell_1_100_cycle_11d_input(
    *,
    data_root: str | Path | None = None,
    results_root: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict:
    """Return the 100-cycle posterior draws and measured Q–V with verified lineage.

    The 11D values are effective RPT snapshot parameters. They are not a
    fresh-cell state or the 7D ageing parameters. The full 1,000 joint draws
    are returned, so a future inference can propagate their dependence.
    """
    data_root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
    results_root = Path(
        results_root or os.getenv("BETABATTERY_RESULTS_DIR", PROJECT_ROOT / "results")
    )
    config_path = Path(config_path or PROJECT_ROOT / "configs/sbi_0p1c_physical_prior.json")
    posterior_root = results_root / "SBI_0.1C/parameter_trajectory_cell_1"
    metadata_path = posterior_root / "metadata.json"
    draws_path = posterior_root / "posterior_draws.npz"
    manifest = json.loads((posterior_root / "manifest.json").read_text(encoding="utf-8"))
    for path in (metadata_path, draws_path):
        if _sha256(path) != manifest["files_sha256"][path.name]:
            raise ValueError(f"cell 1 posterior artifact hash mismatch: {path.name}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        metadata.get("cell_id") != 1
        or metadata.get("dataset_role") != "Joule-adapted"
        or metadata.get("parameter_semantics") != "current_RPT_effective_parameters_not_BOL"
        or metadata.get("rpt_cycles") != [100, 200, 300, 400, 500]
    ):
        raise ValueError("cell 1 posterior metadata has an unexpected identity or parameter meaning")
    if _sha256(config_path) != metadata["source_sha256"]["configs/sbi_0p1c_physical_prior.json"]:
        raise ValueError("11D SBI prior/observation contract changed")
    training_manifest = results_root / "SBI_0.1C/training/manifest.json"
    if _sha256(training_manifest) != metadata["training_manifest_sha256"]:
        raise ValueError("11D SBI training manifest changed")

    observation_dir = data_root / "LG_MJ1/observations/cell_1/rpt_100"
    observation_path = observation_dir / "observation_qv.npy"
    observation_report = json.loads((observation_dir / "report.json").read_text(encoding="utf-8"))
    source = metadata["rpt_source_records"][0]
    if (
        source.get("rpt_cycle") != 100
        or source.get("source_member") != "D/D_1.csv"
        or observation_report.get("cell_id") != 1
        or observation_report.get("nominal_checkpoint_cycles") != 100
        or observation_report.get("source_member") != source["source_member"]
    ):
        raise ValueError("100-cycle observation identity differs from posterior source")
    observation_sha = _sha256(observation_path)
    if observation_sha != source["observation_sha256"] or observation_sha != observation_report["observation_sha256"]:
        raise ValueError("100-cycle measured Q–V hash differs from posterior source")
    observation = np.load(observation_path, allow_pickle=False)
    if observation.shape != (100, 2) or observation.dtype != np.float32 or not np.isfinite(observation).all():
        raise ValueError("100-cycle measured Q–V must be finite float32 (100, 2)")

    with np.load(draws_path, allow_pickle=False) as archive:
        if (
            archive["cell_id"].tolist() != [1]
            or archive["rpt_cycles"].tolist() != metadata["rpt_cycles"]
            or archive["source_members"][0] != source["source_member"]
        ):
            raise ValueError("posterior NPZ identity differs from metadata")
        model = np.asarray(archive["model_coordinate_draws"][0], dtype=np.float64)
        physical = np.asarray(archive["physical_parameter_draws"][0], dtype=np.float64)
        names = tuple(archive["parameter_names"].tolist())

    expected_names = tuple(entry["key"] for entry in metadata["parameters"])
    expected_draws = int(metadata["sampling"]["draws_per_rpt"])
    if (
        names != expected_names
        or model.shape != (expected_draws, 11)
        or physical.shape != model.shape
        or not np.isfinite(model).all()
        or not np.isfinite(physical).all()
    ):
        raise ValueError("cell 1 posterior draws have an unexpected dimension or nonfinite values")

    config = load_sbi_config(config_path)
    log_indices = [index for index, entry in enumerate(config["prior"]["parameters"]) if entry["log10"]]
    if log_indices != metadata["log10_parameter_indices"]:
        raise ValueError("11D log10 coordinate flags differ from posterior metadata")
    decoded = model.copy()
    decoded[:, log_indices] = np.power(10.0, decoded[:, log_indices])
    linear_indices = [index for index in range(model.shape[1]) if index not in log_indices]
    # NumPy's vectorised pow can differ by one float64 ULP across CPU nodes.
    # Keep linear coordinates exact and allow only roundoff in log decoding.
    if not np.array_equal(decoded[:, linear_indices], physical[:, linear_indices]) or not np.allclose(
        decoded[:, log_indices],
        physical[:, log_indices],
        rtol=8 * np.finfo(np.float64).eps,
        atol=0.0,
    ):
        raise ValueError("stored 11D physical draws do not decode from model coordinates")
    if not domain_diagnostics(model, config)["valid"].all():
        raise ValueError("cell 1 posterior draws leave the registered 11D physical domain")

    return {
        "cell_id": 1,
        "rpt_cycle": 100,
        "parameter_semantics": metadata["parameter_semantics"],
        "parameter_names": names,
        "model_coordinate_draws": model,
        "physical_parameter_draws": physical,
        "observation_qv": observation,
        "source_member": source["source_member"],
        "observation_sha256": observation_sha,
        "posterior_sha256": _sha256(draws_path),
        "training_manifest_sha256": metadata["training_manifest_sha256"],
    }
