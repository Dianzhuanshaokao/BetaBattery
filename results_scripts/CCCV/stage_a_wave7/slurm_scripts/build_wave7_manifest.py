#!/usr/bin/env python
"""Seal the Wave 7 dual K20->50 closed-loop manifest from the Wave 4 dev15 pool."""
import hashlib
import json
import sys
from pathlib import Path

WAVE4_MANIFEST = Path(
    "/home/zxsun/BetaBattery/results/CCCV/stage_a_wave4/dev_7de_closed_loop/phase6_7de_dev15_manifest.json"
)
LOO_MODELS_DIR = Path(
    "/home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/model_7de_v7_fit/seven_d_loo_models_7de_v7"
)
OUT = Path(
    "/home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/dev15_dual_k20_k50_closed_loop/wave7_dev15_manifest.json"
)

# The 57 development cells from the registered real split.
SPLIT = Path("/home/zxsun/.t3/worktrees/BetaBattery/t3-a5d4e3a2-a202b8c846849347/configs/internal/sbi_0p1c_real_split.json")


def main() -> int:
    wave4 = json.loads(WAVE4_MANIFEST.read_text(encoding="utf-8"))
    tasks = wave4["tasks"]
    if len(tasks) != 15:
        raise SystemExit(f"expected 15 Wave 4 dev15 tasks, got {len(tasks)}")

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    dev_cells = {int(v) for v in split["cell_ids"]["development"]}
    val_cells = {int(v) for v in split["cell_ids"]["validation"]}
    test_cells = {int(v) for v in split["cell_ids"]["test"]}

    new_tasks = []
    for index, task in enumerate(tasks):
        cell_id = int(task["cell_id"])
        start_rpt = int(task["start_rpt"])
        end_rpt = int(task["end_rpt"])
        if cell_id in test_cells or cell_id in val_cells:
            raise SystemExit(f"task {index} cell {cell_id} is not a development cell")
        if cell_id not in dev_cells:
            raise SystemExit(f"task {index} cell {cell_id} is outside the 57 development cells")
        if end_rpt != start_rpt + 100 or start_rpt not in (200, 300, 400):
            raise SystemExit(f"task {index} interval {cell_id}@{start_rpt}-{end_rpt} is not a valid online interval")

        model_dir = LOO_MODELS_DIR / f"cell_{cell_id}"
        model_path = model_dir / "joule_mj1_cccv_interval_model.json"
        if not model_path.is_file():
            raise SystemExit(f"missing Wave 7 v7 LOO model for cell {cell_id}: {model_path}")
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 7:
            raise SystemExit(f"cell {cell_id} LOO model is not schema-v7: schema_version={payload.get('schema_version')}")
        model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

        new_tasks.append({
            "task_index": index,
            "cohort": task["cohort"],
            "cell_id": cell_id,
            "start_rpt": start_rpt,
            "end_rpt": end_rpt,
            "checkpoint_path": task["checkpoint_path"],
            "seven_d_model_dir": str(model_dir),
            "seven_d_model_role": "strict_double_loo_7de_v7_dual_k20_k50",
            "seven_d_model_sha256": model_sha256,
            "output_dir": (
                "/home/zxsun/BetaBattery/results/CCCV/stage_a_wave7/"
                f"dev15_dual_k20_k50_closed_loop/intervals/"
                f"{task['cohort']}_cell_{cell_id}_rpt_{start_rpt}_{end_rpt}"
            ),
        })

    manifest = {
        "status": "sealed_pre_execution",
        "purpose": "Wave 7 pure-dev end-to-end online_causal_dual_k20_k50 (K20->50) + Parabolic SEI closed-loop verification of 7D-E schema v7 (strict double-LOO)",
        "git_commit": "95543ef",
        "assimilation_mode": "online_causal_dual_k20_k50",
        "online_assimilation_schedule": [20, 50],
        "inversion_law": "parabolic_sei",
        "parabolic_sei_q0_ah": 0.100,
        "allow_extended_7d_prior": True,
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "test_cells_excluded": sorted(test_cells),
        "validation_cells_excluded": sorted(val_cells),
        "eleven_d_model_dir": "/home/zxsun/BetaBattery/model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2",
        "surrogate_path": "/home/zxsun/BetaBattery/results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
        "release_ready": False,
        "tasks": new_tasks,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "sealed", "path": str(OUT), "interval_count": len(new_tasks)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
