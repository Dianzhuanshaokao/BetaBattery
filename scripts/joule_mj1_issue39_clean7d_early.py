#!/usr/bin/env python3
"""Issue #39 clean Dev51 7D early-conditioning research CLI (no DFN/raw data reads)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_clean7d_early import (  # noqa: E402
    Clean7DEarlyError,
    build_frozen_early_contract,
    synthetic_recovery_suite,
    validate_early_observations,
)


def _mechanism_identifiability(linearity_json: Path, screening_csv: Path | None) -> dict:
    payload = json.loads(Path(linearity_json).read_text(encoding="utf-8"))
    by_label = {entry["label"]: entry for entry in payload["driver_checks"]}
    clean = {}
    for cell_id, label, protocol in (
        (54, "cell54_clean11d_DDHHH", "DDHHH"),
        (55, "cell55_clean11d_DHMMM", "DHMMM"),
        (71, "cell71_clean11d_DHDHD", "DHDHD"),
    ):
        arm = by_label[label]["arms"]["u0_uniform_k0"]
        clean[cell_id] = {
            "label": label,
            "protocol_history": protocol,
            "last_cycle": arm["last_cycle"],
            "rate_101_200_mol_s_per_cycle": arm["mean_exposure_rate_101_200"],
            "rate_101_242_mol_s_per_cycle": arm["mean_exposure_rate_101_242"],
            "rate_201_242_mol_s_per_cycle": arm["mean_exposure_rate_201_242"],
        }
    # Approved measured screening reference (only annotation/compatibility; not used for fitting)
    measured_knee = {54: 308.5, 55: 427.5, 71: None}
    if screening_csv is not None and Path(screening_csv).is_file():
        import csv
        with Path(screening_csv).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("cell_id") in {"54", "55", "71"} and row.get("knee_cycle_k5"):
                    try:
                        measured_knee[int(row["cell_id"])] = float(row["knee_cycle_k5"])
                    except ValueError:
                        pass
    comparisons = {}
    for key, a, b in (("c54_over_c55", 54, 55), ("c71_over_c54", 71, 54), ("c71_over_c55", 71, 55)):
        comparisons[key] = {
            "rate_101_200_ratio": clean[a]["rate_101_200_mol_s_per_cycle"] / clean[b]["rate_101_200_mol_s_per_cycle"],
            "rate_101_242_ratio": clean[a]["rate_101_242_mol_s_per_cycle"] / clean[b]["rate_101_242_mol_s_per_cycle"],
            "rate_201_242_ratio": clean[a]["rate_201_242_mol_s_per_cycle"] / clean[b]["rate_201_242_mol_s_per_cycle"],
        }
    required_ratio_for_knee_separation = (
        measured_knee[55] / measured_knee[54]
        if measured_knee[55] and measured_knee[54]
        else None
    )
    # Under D(t)=r_i*(t-100) with shared damage threshold, crossing-cycle ratio = r_other/r_self.
    observed_ratio_early = clean[54]["rate_101_200_mol_s_per_cycle"] / clean[55]["rate_101_200_mol_s_per_cycle"]
    observed_ratio_late = clean[54]["rate_201_242_mol_s_per_cycle"] / clean[55]["rate_201_242_mol_s_per_cycle"]
    return {
        "schema_version": 1,
        "artifact_kind": "issue39_shared_threshold_mechanism_identifiability",
        "data_role": "approved mechanism-level fixed-k drivers only; measured knee labels used only for compatibility annotation, never for fitting or per-cell threshold inversion",
        "clean11d_early_rates": clean,
        "ratios": comparisons,
        "measured_knee_reference_cycles": measured_knee,
        "shared_threshold_compatibility": {
            "assumption": "under a shared Dc/m/phi_max threshold and near-linear common-window exposure D_i(t)=r_i*(t-100)+D_0, crossing cycle scales as 1/r_i; candidate grid phi_max/m/Dc cannot change the required rate ratio",
            "required_rate_ratio_c54_over_c55_for_knee_ratio": required_ratio_for_knee_separation,
            "observed_rate_ratio_c54_over_c55_101_200": observed_ratio_early,
            "observed_rate_ratio_c54_over_c55_201_242": observed_ratio_late,
            "compatible_with_shared_threshold": False,
            "reason": "observed C54/C55 early rate ratio ~1.00-1.05 vs required ~1.386 for measured 308.5 vs 427.5 knee separation; C71 (no robust knee) has highest early rate ~115 mol.s/cycle; protocol and cell 11D differences are confounded",
        },
        "identifiability_verdict": {
            "shared_threshold_identifiable_from_early_window": False,
            "early_phenotype_separation_supported": False,
            "formal_parameter_fit_performed": False,
            "note": "no post-hoc knee fitting or per-cell threshold inversion; formal 7D calibration requires authorized training observations, clean 7D cell-conditioned forward/initial states, and approved whole-cell holdout scoring",
        },
        "driver_rate_ratios_within_same_lineage": {
            "cell54_synthetic_t3_over_u3": by_label["cell54_synthetic_DDHHH"]["ratio_t3_over_u3"],
            "cell81_synthetic_t3_over_u3": by_label["cell81_synthetic_DHHHH"]["ratio_t3_over_u3"],
            "cell55_historical_t3_over_u3": by_label["cell55_historical_DHMMM"]["ratio_t3_over_u3"],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_contract = sub.add_parser("audit-contract")
    p_contract.add_argument("--output", type=Path, required=True)
    p_contract.add_argument("--issue38-manifest", type=Path, default=None)
    p_syn = sub.add_parser("synthetic-recovery")
    p_syn.add_argument("--output", type=Path, required=True)
    p_syn.add_argument("--issue38-manifest", type=Path, default=None)
    p_mech = sub.add_parser("mechanism-identifiability")
    p_mech.add_argument("--linearity-json", type=Path, required=True)
    p_mech.add_argument("--screening-csv", type=Path, default=None)
    p_mech.add_argument("--output", type=Path, required=True)
    p_val = sub.add_parser("validate-observations")
    p_val.add_argument("--input", type=Path, required=True)
    p_val.add_argument("--training-cells", default="")
    p_val.add_argument("--allow-holdout", action="store_true")
    p_val.add_argument("--holdout-authorized", action="store_true")
    p_val.add_argument("--issue38-manifest", type=Path, default=None)
    p_val.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "audit-contract":
        if args.output.exists():
            print(json.dumps({"status": "rejected", "error": "refusing overwrite"})); return 3
        payload = build_frozen_early_contract(issue38_manifest_path=args.issue38_manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "completed", "output": str(args.output), "missing_approvals": payload["authorization_audit"]["missing_inputs_and_approvals"]}, ensure_ascii=False))
        return 0
    if args.command == "synthetic-recovery":
        if args.output.exists():
            print(json.dumps({"status": "rejected", "error": "refusing overwrite"})); return 3
        contract = build_frozen_early_contract(issue38_manifest_path=args.issue38_manifest)
        payload = synthetic_recovery_suite(contract)
        payload["contract_authorization_audit"] = contract["authorization_audit"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "completed", "output": str(args.output), "all_passed": payload["all_passed"]}, ensure_ascii=False))
        return 0 if payload["all_passed"] else 3
    if args.command == "mechanism-identifiability":
        if args.output.exists():
            print(json.dumps({"status": "rejected", "error": "refusing overwrite"})); return 3
        payload = _mechanism_identifiability(args.linearity_json, args.screening_csv)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "completed", "output": str(args.output), "compatible": payload["shared_threshold_compatibility"]["compatible_with_shared_threshold"]}, ensure_ascii=False))
        return 0
    if args.command == "validate-observations":
        if args.output.exists():
            print(json.dumps({"status": "rejected", "error": "refusing overwrite"})); return 3
        contract = build_frozen_early_contract(issue38_manifest_path=args.issue38_manifest)
        import json as _json
        records = _json.loads(args.input.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = records.get("records", [])
        training = [int(v) for v in args.training_cells.split(",") if v.strip()] or None
        try:
            result = validate_early_observations(
                records,
                contract,
                training_cells=training,
                allow_holdout=bool(args.allow_holdout),
                holdout_scoring_authorized=bool(args.holdout_authorized),
            )
        except Clean7DEarlyError as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False)); return 3
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "completed", "output": str(args.output)}, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
