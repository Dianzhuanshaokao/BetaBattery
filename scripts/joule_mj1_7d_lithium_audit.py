"""Audit saved MJ1 7D cycle lithium bookkeeping without rerunning DFN."""

from __future__ import annotations

import argparse
import cloudpickle
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


_LAM_STATES = {
    "negative_lam_lithium_loss_mol": (
        "Loss of lithium due to loss of active material in negative electrode [mol]"
    ),
    "positive_lam_lithium_loss_mol": (
        "Loss of lithium due to loss of active material in positive electrode [mol]"
    ),
}
_SIDE_REACTION_KEYS = (
    "planar_sei_lithium_loss_mol",
    "crack_sei_lithium_loss_mol",
    "plating_lithium_loss_mol",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scalar_state(model, vector: np.ndarray, variable_name: str) -> float:
    matches = [
        (variable, slices)
        for variable, slices in model.y_slices.items()
        if variable.name == variable_name
    ]
    if len(matches) != 1 or len(matches[0][1]) != 1:
        raise ValueError(f"saved state must have one slice for {variable_name!r}")
    variable, slices = matches[0]
    raw = np.asarray(vector[slices[0]], dtype=np.float64)
    physical = np.asarray(
        variable.reference.evaluate() + variable.scale.evaluate() * raw,
        dtype=np.float64,
    ).reshape(-1)
    if physical.size != 1 or not np.isfinite(physical).all():
        raise ValueError(f"saved state {variable_name!r} is not a finite scalar")
    return float(physical.item())


def _phase_audit(run_dir: Path, summary: dict, phase: str) -> dict:
    if summary.get(phase, {}).get("status") != "completed":
        raise ValueError(f"{phase} must have completed named solver events")
    info = summary[f"{phase}_state"]
    state_path = run_dir / info["path"]
    if state_path.name != info["path"] or _sha256(state_path) != info["sha256"]:
        raise ValueError(f"{phase} saved state path or SHA differs from its summary")
    if info.get("serialization") != "cloudpickle_trusted_local_pybamm_solution":
        raise ValueError(f"{phase} serialization provenance is not trusted-local Solution")
    with state_path.open("rb") as handle:
        solution = cloudpickle.load(handle)
    import pybamm

    if not isinstance(solution, pybamm.Solution) or not solution.cycles:
        raise ValueError(f"{phase} is not a completed PyBaMM cycle Solution")
    cycle = solution.cycles[-1]
    first_model, last_model = cycle.all_models[0], cycle.all_models[-1]
    first_state = np.asarray(cycle.all_ys[0][:, 0], dtype=np.float64)
    last_state = np.asarray(cycle.all_ys[-1][:, -1], dtype=np.float64)
    lam = {
        key: {
            "start_mol": _scalar_state(first_model, first_state, variable),
            "end_mol": _scalar_state(last_model, last_state, variable),
        }
        for key, variable in _LAM_STATES.items()
    }
    for entry in lam.values():
        entry["increment_mol"] = entry["end_mol"] - entry["start_mol"]
    old = summary[f"{phase}_dryout_observables"]
    values = old["endpoint_values"]
    losses = old["loss_increments_mol"]
    inventory_loss = sum(
        values[key][0] - values[key][1]
        for key in ("particle_lithium_mol", "electrolyte_lithium_mol")
    )
    side_reaction_loss = sum(losses[key] for key in _SIDE_REACTION_KEYS)
    lam_loss = sum(entry["increment_mol"] for entry in lam.values())
    residual = inventory_loss - side_reaction_loss - lam_loss
    if not all(math.isfinite(x) for x in (inventory_loss, side_reaction_loss, lam_loss, residual)):
        raise ValueError(f"{phase} lithium audit is nonfinite")
    return {
        "state_sha256": info["sha256"],
        "source_cycle_status": summary[phase]["status"],
        "lam_state_endpoints": lam,
        "particle_plus_electrolyte_inventory_loss_mol": inventory_loss,
        "recorded_sei_plus_plating_loss_mol": side_reaction_loss,
        "lam_loss_mol": lam_loss,
        "inventory_minus_mechanism_residual_mol": residual,
        "external_reservoir_and_ec_included": False,
        "physical_state_valid": old["physical_state_valid"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.from_run.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"audit output already exists: {output}")
    source_path = run_dir / "summary.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        source.get("rpt100", {}).get("cell_id") != 1
        or source.get("m101", {}).get("cell_id") != 1
        or source.get("rpt100", {}).get("cycle_number") != 100
        or source.get("m101", {}).get("cycle_number") != 101
    ):
        raise ValueError("this audit is restricted to the registered cell 1 pilot")
    report = {
        "kind": "saved_state_lithium_balance_audit",
        "source_summary_sha256": _sha256(source_path),
        "source_config_sha256": source["config_sha256"],
        "rpt100": _phase_audit(run_dir, source, "rpt100"),
        "m101": _phase_audit(run_dir, source, "m101"),
        "claim": "descriptive DFN lithium accounting only; no EC or reservoir closure",
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if not output.parent.is_dir():
        raise FileNotFoundError(f"audit output directory does not exist: {output.parent}")
    temporary = output.with_name(f".{output.name}.pending")
    if temporary.exists():
        raise FileExistsError(f"audit temporary output already exists: {temporary}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"output": str(output), "source_summary_sha256": report["source_summary_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
