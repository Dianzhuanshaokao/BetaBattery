"""Compare posterior forward 19D summaries with the real cell-1 summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_paths import data_root as _data_root

import numpy as np

from calibration.joule_mj1_7d_observation import (
    build_cell_1_7d_difference_observation,
    build_source_difference_488,
)
from calibration.joule_mj1_7d_summary import FEATURE_NAMES, summarize
from degradation.joule_mj1_ageing_observation import (
    load_cell_1_7d_candidate_observations,
    load_cell_1_rpt_reference_voltages,
)


def _template(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _predicted_summary(summary: dict, observations: dict, reference_voltages: dict, template: dict):
    difference = build_cell_1_7d_difference_observation(
        observations, summary["prediction"], reference_voltages=reference_voltages, config=template
    )
    view = difference["representations"]["difference_488"]
    prediction = np.concatenate([
        np.asarray(view["predicted_values"][name], dtype=np.float64)
        for name in view["channel_order"]
    ])
    mask = np.concatenate([
        np.asarray(view["prediction_available"][name], dtype=bool)
        for name in view["channel_order"]
    ])
    if prediction.shape != (488,) or mask.shape != (488,):
        raise ValueError("predicted difference does not match the 488D layout")
    values, valid = summarize(prediction, mask)
    return values, valid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument(
        "--observations", type=Path,
        default=_data_root() / "LG_MJ1/observations/cell_1_ageing_observations.json",
    )
    parser.add_argument(
        "--observation-config", type=Path,
        default=Path("configs/internal/joule_mj1_7d_observation.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    observations = load_cell_1_7d_candidate_observations()
    reference_voltages = load_cell_1_rpt_reference_voltages()
    template = _template(args.observation_config)
    observed_difference = build_source_difference_488(
        json.loads(args.observations.read_text(encoding="utf-8"))
    )
    observed, observed_valid = summarize(
        observed_difference["difference_488"], observed_difference["mask_488"]
    )

    predictions = {}
    failures = []
    for draw in selection["draws"]:
        directory = args.forward_root / "forward" / f"candidate_{draw['candidate_id']}"
        summary_path = directory / "summary.json"
        if not summary_path.is_file():
            failures.append({"candidate_id": draw["candidate_id"], "reason": "missing summary"})
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "completed" or not isinstance(summary.get("prediction"), dict):
            failures.append({
                "candidate_id": draw["candidate_id"],
                "reason": summary.get("status"),
                "traceback": summary.get("failure_traceback"),
            })
            continue
        values, valid = _predicted_summary(summary, observations, reference_voltages, template)
        predictions[str(draw["candidate_id"])] = {
            "selection": draw["selection"],
            "sample_row": draw["sample_row"],
            "seven_d_log10": draw["seven_d_log10"],
            "summary": values.tolist(),
            "valid": valid.tolist(),
        }

    per_feature = {}
    for index, name in enumerate(FEATURE_NAMES):
        rows = {
            candidate: entry["summary"][index]
            for candidate, entry in predictions.items()
            if entry["valid"][index]
        }
        predicted = np.asarray(list(rows.values()), dtype=np.float64)
        per_feature[name] = {
            "observed": float(observed[index]) if observed_valid[index] else None,
            "observed_valid": bool(observed_valid[index]),
            "predicted": rows,
            "predicted_min": float(predicted.min()) if predicted.size else None,
            "predicted_max": float(predicted.max()) if predicted.size else None,
            "observed_inside_three_draw_range": (
                bool(predicted.min() <= observed[index] <= predicted.max())
                if predicted.size and observed_valid[index] else None
            ),
            "median_absolute_error": (
                float(np.median(np.abs(predicted - observed[index])))
                if predicted.size and observed_valid[index] else None
            ),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "purpose": "joule_mj1_7d_posterior_forward_comparison",
        "authorization_ref": selection.get("authorization_ref"),
        "draws": selection["draws"],
        "predicted_draws": predictions,
        "failures": failures,
        "per_feature": per_feature,
        "complete_draw_count": len(predictions),
        "requested_draw_count": len(selection["draws"]),
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "likelihood_defined": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "note": "Three descriptive posterior draws; the observed-inside-range flag is not posterior coverage.",
    }
    (args.output_dir / "posterior_predictive.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "posterior_comparison_complete", "output": str(args.output_dir)}))
    # Partial completion is a scientific outcome recorded in failures, not a job error.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
