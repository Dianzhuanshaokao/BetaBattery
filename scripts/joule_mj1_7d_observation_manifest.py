"""Publish source-qualified capacity and pulse-R inputs for cell-1 7D work."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from degradation.joule_mj1_ageing_observation import (
    load_cell_1_capacity_observations,
    load_cell_1_pulse_resistance_observations,
)
from degradation.joule_mj1_protocol import rpt_mode_list


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_name(f".{output.name}.pending").exists():
        raise FileExistsError(f"ageing observation snapshot exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"observation output directory does not exist: {output.parent}")
    capacity = load_cell_1_capacity_observations(data_root=args.data_root)
    pulse = load_cell_1_pulse_resistance_observations(data_root=args.data_root)
    if (
        capacity["cell_id"] != pulse["cell_id"]
        or capacity["protocol_code"] != pulse["protocol_code"]
        or not np.array_equal(capacity["rpt_cycles"], pulse["rpt_cycles"])
        or capacity["protocol_code"] != "DMMMM"
    ):
        raise ValueError("cell 1 capacity and pulse source identities differ")
    future = capacity["cycling_cycles"] > 100
    qualified_rpt = slice(1, 5)
    modes = rpt_mode_list()
    if len(modes) != 2 or any(
        mode["pulse_c_rate"] != 2.0 or mode["pulse_duration_s"] != 10
        for mode in modes
    ):
        raise ValueError("registered source pulse protocol differs from the observation contract")
    snapshot = {
        "kind": "joule_mj1_cell_1_7d_candidate_observations",
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "conditioning_rpt_cycle": 100,
        "cycling_capacity": {
            "cycle": capacity["cycling_cycles"][future].tolist(),
            "discharge_capacity_ah": capacity["cycling_discharge_capacity_ah"][future].tolist(),
            "source_sha256": capacity["source_sha256"]["cycling"],
            "available_mask": [True] * int(future.sum()),
        },
        "rpt_capacity": {
            "rpt_cycle": capacity["rpt_cycles"][1:].tolist(),
            "discharge_capacity_ah": capacity["rpt_discharge_capacity_ah"][1:].tolist(),
            "source_sha256": capacity["source_sha256"]["rpt"],
            "available_mask": [True] * 5,
        },
        "pulse_resistance": {
            "rpt_cycle": pulse["rpt_cycles"][qualified_rpt].tolist(),
            "preparation_charge_c_rate": pulse["preparation_charge_c_rate"].tolist(),
            "nominal_soc_target_pct": pulse["nominal_soc_targets_pct"].tolist(),
            "actual_soc_target_pct": pulse["actual_soc_targets_pct"][qualified_rpt].tolist(),
            "resistance_ohm": pulse["resistance_ohm"][qualified_rpt].tolist(),
            "source_sha256_by_relative_path": pulse["source_sha256"],
            "source_formula": pulse["extraction"],
            "nominal_pulse_c_rate": modes[0]["pulse_c_rate"],
            "nominal_pulse_duration_s": modes[0]["pulse_duration_s"],
            "selected_voltage_sample_elapsed_time_verified": False,
            "available_mask": [[[True] * 17 for _ in range(2)] for _ in range(4)],
            "rpt500_exclusion_reason": "official_extractor_and_actual_soc_auxiliary_absent",
        },
        "unavailable_channels": {
            "LLI": {"available_mask": False, "value": None},
            "LAM_NE": {"available_mask": False, "value": None},
            "LAM_PE": {"available_mask": False, "value": None},
        },
        "calendar_time_or_full_ageing_current_available": False,
        "source_voltage_sample_is_verified_10s_endpoint": False,
        "parameter_truth_available": False,
        "likelihood_or_posterior_defined": False,
        "raw_or_cleaned_rewritten": False,
        "source_audit_sha256": {
            "dcir": _sha256(args.data_root / "LG_MJ1/manifests/joule_mj1_cell_1_dcir.json"),
            "discharge_verification": _sha256(
                args.data_root / "LG_MJ1/manifests/joule_discharge_verification.json"
            ),
        },
    }
    pending = output.with_name(f".{output.name}.pending")
    pending.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, output)
    print(json.dumps({"output": str(output), "cell_id": 1, "cycling_points": int(future.sum())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
