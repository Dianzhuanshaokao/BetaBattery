#!/usr/bin/env python3
"""
Physical PyBaMM State Transition Dataset Generator.

Generates action-conditioned charging transitions (s_t, a_t) -> (s_{t+1}, t, T_max, plating_risk, priv_obs)
using true PyBaMM DFN simulations under diverse MSCC+CV protocols, fully coupled with
Stage A calibrated parameters (OKane2022 + Marquis2019) and physical degradation states.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure CUDA probe is disabled on login node to prevent driver hangs
os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from degradation.data_factory import TransitionDatasetFactory
from degradation.transition_audit import audit_transition_arrays


def main():
    parser = argparse.ArgumentParser(description="Generate Physical PyBaMM State Transition Dataset")
    parser.add_argument("--n-samples", type=int, default=500, help="Number of physical transition samples")
    parser.add_argument("--jobs", type=int, default=16, help="Parallel CPU workers")
    parser.add_argument(
        "--output",
        type=str,
        default="results/transition_data/oxford_transitions_physics.npz",
        help="Path to save compressed .npz dataset",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--capacity-ah", type=float, default=0.74, help="Nominal cell capacity (Ah)")
    parser.add_argument(
        "--audit-output",
        type=str,
        default=None,
        help="Optional JSON path for the fail-closed transition audit",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"================================================================================")
    print(f"Generating {args.n_samples} True Physical Transitions with Calibrated PyBaMM DFN")
    print(f"Workers: {args.jobs} | Capacity: {args.capacity_ah} Ah | Output: {out_path}")
    print(f"================================================================================")

    t0 = time.time()
    factory = TransitionDatasetFactory(
        nominal_capacity_ah=args.capacity_ah,
        use_mock=False,
    )

    dataset = factory.generate_random_dataset(
        n_samples=args.n_samples,
        c_rate_bounds=((0.5, 3.0), (0.5, 2.5), (0.5, 2.0), (0.4, 1.5)),
        soh_bounds=(80.0, 100.0),
        temp_bounds=(293.15, 318.15),
        seed=args.seed,
        n_jobs=args.jobs,
    )

    elapsed = time.time() - t0
    print(f"\nCompleted {len(dataset)} PyBaMM physical simulations in {elapsed:.1f}s ({elapsed/len(dataset):.2f}s/sample)!")

    # Save to npz
    factory.save_dataset(dataset, out_path)
    print(f"Successfully saved physical dataset to {out_path}")

    # Print summary statistics
    arrays = factory.dataset_to_arrays(dataset)
    if args.audit_output:
        audit = audit_transition_arrays(arrays)
        audit_path = Path(args.audit_output)
        if not audit_path.is_absolute():
            audit_path = PROJECT_ROOT / audit_path
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2) + "\n")
        print(f"Transition audit passed and saved to {audit_path}")
    soh_drops = arrays["states"][:, 0] - arrays["next_states"][:, 0]
    c_rates = arrays["actions"]
    print("\nDataset Summary Statistics:")
    print(f"  Samples: {len(dataset)}")
    print(f"  SOH Initial Range: [{arrays['states'][:, 0].min():.2f}%, {arrays['states'][:, 0].max():.2f}%]")
    print(f"  SOH Drop Range: [{soh_drops.min():.5f}%, {soh_drops.max():.5f}%] (mean={soh_drops.mean():.5f}%, std={soh_drops.std():.5f}%)")
    print(f"  C1 Range: [{c_rates[:, 0].min():.2f}C, {c_rates[:, 0].max():.2f}C]")
    print(f"  Charge Time Range: [{arrays['diagnostics'][:, 0].min():.2f}h, {arrays['diagnostics'][:, 0].max():.2f}h]")
    print(f"  T_max Range: [{arrays['diagnostics'][:, 1].min():.2f}K, {arrays['diagnostics'][:, 1].max():.2f}K]")
    if "priv_obs" in arrays:
        print(f"  Privileged Obs Shape: {arrays['priv_obs'].shape} (eta_plating min={arrays['priv_obs'][:, 0].min():.4f}V)")


if __name__ == "__main__":
    main()
