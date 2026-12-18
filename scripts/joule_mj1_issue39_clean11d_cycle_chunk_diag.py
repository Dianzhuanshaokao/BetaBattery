#!/usr/bin/env python3
"""Run one clean cycle through the actual chunked runner for several chunk sizes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.endpoint_state import load_endpoint_checkpoint  # noqa: E402
from cccv_simulation.issue37_experiments import build_shared_components  # noqa: E402
from cccv_simulation.issue37_twin import LAM_PARAMETER  # noqa: E402
from cccv_simulation.issue39_clean_gate import validate_clean_dev51_checkpoint  # noqa: E402
from cccv_simulation.issue39_history import build_checkpoint_identity, load_continuous_runner_state  # noqa: E402
from cccv_simulation.issue39_twin import build_pairing_config, pairing_arm_specs  # noqa: E402
from cccv_simulation.issue39_twin_rpt import OfficialTwinRPTExperiment  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--protocol-code", required=True)
    parser.add_argument("--chunk-sizes", default="600,300,120,60,30")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        print(json.dumps({"status": "rejected", "error": "refusing overwrite"})); return 3
    tier = "clean_dev51_cell_conditioned_11d_prior7d_mechanism"
    gate = validate_clean_dev51_checkpoint(
        args.checkpoint, clean_manifest_path=None, results_root=Path("/home/zxsun/BetaBattery/results"),
        project_root=ROOT, lineage_tier=tier, expected_protocol_history=args.protocol_history,
    )
    identity = build_checkpoint_identity(
        args.checkpoint, cell_id=int(gate["cell_id"]), rpt_cycle=int(gate["rpt_cycle"]),
        protocol_history=str(gate["protocol_history"]), clean_lineage_verified=bool(gate["clean_lineage_verified"]),
        lineage_tier=tier, lineage_label=gate.get("lineage_label"),
    )
    checkpoint = load_endpoint_checkpoint(args.checkpoint)
    comps = build_shared_components(checkpoint, protocol_history=args.protocol_history, data_root=Path("/home/zxsun/BetaBattery/data"), repo_root=ROOT)
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    config = build_pairing_config(base_lam, f=0.2, lambdas=(1.0, 3.0), t2_ratio=4.0)
    arm = next(a for a in pairing_arm_specs(config) if str(a.name) == "u0_uniform_k0")
    comps = dict(comps); sc = dict(comps["solver_cfg"]); sc["branch_current_atol_a"] = 1e-10; comps["solver_cfg"] = sc
    results = []
    for chunk_s in [float(v) for v in args.chunk_sizes.split(",") if v.strip()]:
        runner = OfficialTwinRPTExperiment.create(
            checkpoint=checkpoint, protocol_history=args.protocol_history, arm=arm, comps=comps,
            data_root=Path("/home/zxsun/BetaBattery/data"), repo_root=ROOT, phase_chunk_duration_s=chunk_s,
        )
        loaded = load_continuous_runner_state(runner, args.state, expected_checkpoint_identity=identity, expected_next_cycle=args.cycle)
        try:
            rec = runner.run_cycle(args.cycle, args.protocol_code)
            results.append({"chunk_s": chunk_s, "status": "completed", "capacity_mah": rec["discharge_capacity_mah"],
                            "charge_capacity_mah": rec["charge_capacity_mah"],
                            "phases": [{"phase": p["phase"], "duration_s": p["duration_s"], "chunks": p.get("chunk_count")} for p in rec["phases"]],
                            "branch_audit_passed": all(bool((b.get("audit") or {}).get("passed", False)) for b in rec["boundary_update"]["branches"]),
                            "li_residual": rec["boundary_update"]["whole_cell_lithium_residual_sum_mol"]})
        except Exception as exc:
            results.append({"chunk_s": chunk_s, "status": "failed", "error": str(exc)[:200]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema_version": 1, "cell_id": int(gate["cell_id"]), "cycle": args.cycle, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(args.output), "results": results}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
