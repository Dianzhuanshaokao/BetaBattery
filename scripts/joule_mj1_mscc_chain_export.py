"""Generate continuous native-identity MSCC chains (RPT100->200->300->400->500) for Phase 2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from data_processing.mj1_raw_qv import load_config as load_prior_config
from identification_7d.mscc_closed_loop import _derive_native_identity_physical_11d
from mscc_simulation.arbitrary_rpt_runner import run_mscc_from_rpt
from mscc_simulation.endpoint_continuation import load_endpoint_continuation_context, write_json_atomic
from project_paths import PROJECT_ROOT, data_root, results_root


CHAIN_EDGES = ((100, 200), (200, 300), (300, 400), (400, 500))

# Deterministic per-cell MSCC 4D [C1, C2, C3, C4] action presets per interval (100->200..400->500)
# covering balanced, tapered, aggressive fast-charge, conservative, and staged protocols.
DEFAULT_GROUP_CELLS = {
    "train": [1, 2, 3, 4, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 29],
    "validation": [5, 7, 26, 30, 45, 49],
    "test": [22, 43, 66],
}

TEST_CELL_ACTIONS: dict[int, list[list[float]]] = {
    22: [[1.8, 1.5, 1.1, 0.7], [1.7, 1.4, 1.0, 0.65], [1.6, 1.3, 0.95, 0.6], [1.5, 1.2, 0.9, 0.6]],
    43: [[1.5, 1.2, 0.9, 0.6], [1.5, 1.2, 0.9, 0.6], [1.4, 1.15, 0.85, 0.55], [1.4, 1.15, 0.85, 0.55]],
    66: [[2.0, 1.7, 1.25, 0.8], [1.85, 1.55, 1.15, 0.75], [1.7, 1.4, 1.05, 0.7], [1.5, 1.3, 0.95, 0.65]],
}


def interval_actions_for_cell(cell_id: int) -> list[list[float]]:
    """Return a deterministic 4-interval sequence of legal 4D [C1, C2, C3, C4] actions."""
    if int(cell_id) in TEST_CELL_ACTIONS:
        return [list(a) for a in TEST_CELL_ACTIONS[int(cell_id)]]
    rng = np.random.default_rng(7000 + int(cell_id))
    regime = int(cell_id) % 5
    actions: list[list[float]] = []
    for _ in CHAIN_EDGES:
        if regime == 0:  # Aggressive tapered
            c1 = float(np.round(rng.uniform(1.6, 2.0), 3))
            c2 = float(np.round(rng.uniform(1.2, min(c1, 1.8)), 3))
            c3 = float(np.round(rng.uniform(0.85, min(c2, 1.35)), 3))
            c4 = float(np.round(rng.uniform(0.55, min(c3, 0.95)), 3))
        elif regime == 1:  # Moderate balanced
            c1 = float(np.round(rng.uniform(1.1, 1.6), 3))
            c2 = float(np.round(rng.uniform(0.95, min(c1, 1.5)), 3))
            c3 = float(np.round(rng.uniform(0.75, min(c2, 1.2)), 3))
            c4 = float(np.round(rng.uniform(0.55, min(c3, 0.85)), 3))
        elif regime == 2:  # Mild / conservative
            c1 = float(np.round(rng.uniform(0.6, 1.1), 3))
            c2 = float(np.round(rng.uniform(0.55, 1.05), 3))
            c3 = float(np.round(rng.uniform(0.5, 0.9), 3))
            c4 = float(np.round(rng.uniform(0.5, 0.75), 3))
        elif regime == 3:  # Peak mid-SOC boost
            c1 = float(np.round(rng.uniform(0.8, 1.3), 3))
            c2 = float(np.round(rng.uniform(1.3, 1.85), 3))
            c3 = float(np.round(rng.uniform(0.8, 1.3), 3))
            c4 = float(np.round(rng.uniform(0.55, 0.9), 3))
        else:  # Wide random uniform within safe legal envelope
            c1 = float(np.round(rng.uniform(0.65, 1.95), 3))
            c2 = float(np.round(rng.uniform(0.65, 1.85), 3))
            c3 = float(np.round(rng.uniform(0.55, 1.35), 3))
            c4 = float(np.round(rng.uniform(0.5, 0.95), 3))
        actions.append([c1, c2, c3, c4])
    return actions


def _load_interval_initial_11d(interval_index_path: Path, *, cell_id: int, start_rpt: int, end_rpt: int) -> dict[str, Any]:
    index_data = json.loads(interval_index_path.read_text(encoding="utf-8"))
    for row in index_data.get("intervals", ()):
        if (row.get("cell_id"), row.get("start_rpt_cycle"), row.get("end_rpt_cycle")) == (
            int(cell_id),
            int(start_rpt),
            int(end_rpt),
        ):
            init_11d = row.get("initial_11d") or {}
            coords = init_11d.get("sampling_coordinates")
            if row.get("status") != "ready" or not coords or len(coords) != 11:
                raise ValueError(f"cell {cell_id} RPT{start_rpt}->{end_rpt} lacks valid initial_11d")
            return {
                "sampling_coordinates_11d": [float(v) for v in coords],
                "eleven_d_source": "interval_index_posterior_summary_mean",
                "role": init_11d.get("source"),
            }
    raise KeyError(f"missing interval ({cell_id}, {start_rpt}, {end_rpt}) in {interval_index_path}")


def run_cell_mscc_chain(
    *,
    cell_id: int,
    group: str,
    output_root: Path,
    interval_actions: list[list[float]] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run continuous MSCC chain 100->200->300->400->500 using native_identity physics."""
    root = PROJECT_ROOT.resolve()
    data_dir = data_root().resolve()
    res_dir = results_root().resolve()
    prior_cfg_path = (root / "configs/sbi_0p1c_prior.json").resolve()
    prior_cfg = load_prior_config(prior_cfg_path)
    interval_index_path = (
        res_dir / "7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json"
    ).resolve()
    cand_root = (
        res_dir / "7D/interval_posterior/formal_seed7_corrected/selection/candidate_specs"
    ).resolve()

    cell_dir = (output_root / f"cell_{int(cell_id)}").resolve()
    if not dry_run and cell_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing chain directory: {cell_dir}")

    actions_list = interval_actions or interval_actions_for_cell(cell_id)
    if len(actions_list) != len(CHAIN_EDGES):
        raise ValueError(f"expected {len(CHAIN_EDGES)} interval actions, got {len(actions_list)}")

    start_11d_100 = _load_interval_initial_11d(
        interval_index_path, cell_id=int(cell_id), start_rpt=100, end_rpt=200
    )
    if dry_run:
        return {
            "status": "dry_run_ready",
            "cell_id": int(cell_id),
            "group": group,
            "cell_dir": str(cell_dir),
            "actions_by_interval": [
                {"start_rpt": s, "end_rpt": e, "action": a}
                for (s, e), a in zip(CHAIN_EDGES, actions_list, strict=True)
            ],
            "initial_11d_100": start_11d_100["sampling_coordinates_11d"],
        }

    cell_dir.mkdir(parents=True, exist_ok=False)
    current_ckpt: Path | None = None
    current_qv: np.ndarray | None = None
    base_11d_ref = dict(start_11d_100)
    endpoints: list[dict[str, Any]] = []
    chain_status = "completed"
    failure_detail: dict[str, Any] | None = None

    for idx, ((start_rpt, end_rpt), action) in enumerate(zip(CHAIN_EDGES, actions_list, strict=True)):
        spec_7d_path = cand_root / f"cell_{int(cell_id)}_rpt_{start_rpt}_{end_rpt}_draw_0.json"
        spec_7d = json.loads(spec_7d_path.read_text(encoding="utf-8"))
        theta_7d = [float(v) for v in spec_7d["theta_log10"]]
        interval_dir = cell_dir / f"interval_{start_rpt}_{end_rpt}"

        if idx == 0:
            step_11d = dict(start_11d_100)
            init_mode = "cold_qv"
            source_11d = "snapshot_0p1c"
        else:
            assert current_ckpt is not None
            _, ctx = load_endpoint_continuation_context(current_ckpt)
            step_11d = _derive_native_identity_physical_11d(
                ctx, base_11d_info=base_11d_ref, prior_cfg=prior_cfg
            )
            init_mode = "native_checkpoint"
            source_11d = "conditional_sbi"

        try:
            summary = run_mscc_from_rpt(
                cell_id=int(cell_id),
                start_rpt_cycle=start_rpt,
                end_rpt_cycle=end_rpt,
                action=action,
                checkpoint_path=current_ckpt,
                initialization_mode=init_mode,
                eleven_d_source=source_11d,
                eleven_d_info=step_11d,
                start_observation_qv=current_qv,
                seven_d_source="explicit",
                seven_d_log10=theta_7d,
                run_terminal_nominal_rpt=True,
                export_terminal_rpt_checkpoint=True,
                output_dir=interval_dir,
                data_dir=data_dir,
                results_dir=res_dir,
                project_root=root,
            )
        except Exception as exc:
            chain_status = f"failed_at_rpt_{start_rpt}_{end_rpt}"
            failure_detail = {
                "interval": [start_rpt, end_rpt],
                "error": f"{type(exc).__name__}: {exc}",
            }
            break

        term_rpt_path = interval_dir / "terminal_nominal_rpt.json"
        if not term_rpt_path.is_file():
            chain_status = f"missing_terminal_rpt_{start_rpt}_{end_rpt}"
            failure_detail = {
                "interval": [start_rpt, end_rpt],
                "summary_status": summary.get("status"),
                "first_failure": summary.get("first_failure"),
            }
            break
        term_rpt = json.loads(term_rpt_path.read_text(encoding="utf-8"))
        qv_block = term_rpt.get("qv_summary") or {}
        if (
            summary.get("status") != "completed"
            or term_rpt.get("full_rpt_protocol_complete") is not True
            or term_rpt.get("checkpoint_exported") is not True
            or qv_block.get("status") != "completed"
            or qv_block.get("model_encoded_qv") is None
        ):
            chain_status = f"incomplete_rpt_{start_rpt}_{end_rpt}"
            failure_detail = {
                "interval": [start_rpt, end_rpt],
                "summary_status": summary.get("status"),
                "rpt_status": term_rpt.get("status"),
                "failure_message": term_rpt.get("failure_message"),
            }
            break

        qv_arr = np.asarray(qv_block["model_encoded_qv"], dtype=np.float32)
        if qv_arr.shape != (100, 2) or not np.isfinite(qv_arr).all():
            chain_status = f"invalid_qv_{start_rpt}_{end_rpt}"
            failure_detail = {"interval": [start_rpt, end_rpt], "shape": list(qv_arr.shape)}
            break

        ckpt_path = Path(term_rpt["checkpoint_path"]).resolve()
        obs_qv_path = interval_dir / "observation_qv.npy"
        obs_report_path = interval_dir / "report.json"
        np.save(obs_qv_path, qv_arr)
        ckpt_meta = json.loads(ckpt_path.read_text(encoding="utf-8"))
        proto_code = str(ckpt_meta["provenance"]["protocol_code"])
        write_json_atomic(
            obs_report_path,
            {
                "cell_id": int(cell_id),
                "nominal_checkpoint_cycles": int(end_rpt),
                "source_member": proto_code,
                "protocol_source": "mscc",
                "discharge_capacity_ah": float(term_rpt["discharge_capacity_ah"]),
                "action": list(action),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
        )
        _, next_ctx = load_endpoint_continuation_context(ckpt_path)
        end_native_11d = _derive_native_identity_physical_11d(
            next_ctx, base_11d_info=step_11d, prior_cfg=prior_cfg
        )

        endpoints.append(
            {
                "cell_id": int(cell_id),
                "group": group,
                "start_rpt_cycle": int(start_rpt),
                "target_rpt_cycle": int(end_rpt),
                "protocol_source": "mscc",
                "protocol_code": "MSCC",
                "protocol_history": proto_code,
                "action": list(action),
                "checkpoint_path": str(ckpt_path),
                "observation_qv_path": str(obs_qv_path),
                "observation_report_path": str(obs_report_path),
                "source_7d_spec_path": str(spec_7d_path),
                "discharge_capacity_ah": float(term_rpt["discharge_capacity_ah"]),
                "initial_11d_coordinates": [float(v) for v in step_11d["sampling_coordinates_11d"]],
                "endpoint_native_identity_11d": [
                    float(v) for v in end_native_11d["sampling_coordinates_11d"]
                ],
                "model_time_s": float(term_rpt.get("model_time_s", 0.0)),
            }
        )
        current_ckpt = ckpt_path
        current_qv = qv_arr

    chain_summary = {
        "schema_version": 1,
        "status": chain_status,
        "cell_id": int(cell_id),
        "group": group,
        "completed_endpoint_count": len(endpoints),
        "endpoints": endpoints,
        "failure": failure_detail,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    write_json_atomic(cell_dir / "chain_summary.json", chain_summary)
    return chain_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True)
    parser.add_argument("--group", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Enforce 1 CPU core per simulation if caller forgot to export OMP_NUM_THREADS=1.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    result = run_cell_mscc_chain(
        cell_id=args.cell_id,
        group=args.group,
        output_root=args.output_root,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
