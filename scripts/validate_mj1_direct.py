#!/usr/bin/env python
"""Execute only the approved bounded Cell78 1C DirectPosterior validation."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from calibration.mj1_identification import prepare_input
from calibration.mj1_pretrained_model import MODEL_SHA256, _sha256
from calibration.mj1_direct_validation import (
    one_c_observation,
    run_worker,
    supervise,
    write_json,
)
from data_ingestion.vito_compact import measurement_curves

CELL78_SHA256 = "dce625cd551625cc285dd75c512936997835ea25e64895ff11dd7ffb3aad9a81"


def prepare_cell78(data_root, provenance):
    directory = data_root / "cleaned/cell_78"
    prepared = prepare_input(directory, provenance)
    report = prepared.report
    if report["cell_id"] != 78:
        raise ValueError("only Cell78 is authorized")
    if report["source_sha256"] != CELL78_SHA256:
        raise ValueError("Cell78 source identity differs from audited data")
    records = [report["inference"], report["blind"]]
    if [r["measurement_id"] for r in records] != [11, 17]:
        raise ValueError("Cell78 inference/held-out measurement identities changed")
    curves = measurement_curves(directory, [11, 17])
    converted = []
    for r in records:
        record = SimpleNamespace(
            measurement_id=r["measurement_id"],
            source_row_start=r["source_rows"][0],
            source_row_end=r["source_rows"][1],
        )
        observation, info = one_c_observation(curves[r["measurement_id"]], record)
        converted.append(observation)
        r.update(info)
    report.update(
        time_normalization="t/3600",
        normalization_current_a=3.5,
        formal_posterior_ready=False,
        posterior_ready=False,
        blind_used_for_conditioning=False,
        validation_authorized=True,
        validation_scope="Cell78 1C native DirectPosterior bounded call",
        historical_prepare_blockers=report.pop("sampling_blockers", []),
        applicability_limitations=[
            "experimental_array_generation_unavailable",
            "public_source_prior_differs_from_model",
            "first_observed_not_proven_bol",
        ],
        held_out_role="development_holdout_not_external_blind",
        measured_current_sensitivity_max_abs=[
            float(np.max(abs(x - y)))
            for x, y in zip(converted, [prepared.inference, prepared.blind])
        ],
    )
    return converted[0], converted[1], report


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-approved-cell78", action="store_true")
    parser.add_argument("--data-root", type=Path, default=root / "data/VITO_MJ1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--legacy-python", type=Path, default=root / ".venv-sbi-legacy/bin/python"
    )
    # Internal child invocation: no tunable budget/prior/rate/sampler switches.
    parser.add_argument("--worker", type=int, choices=[0, 1, 2], help=argparse.SUPPRESS)
    parser.add_argument("--observation", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    model = args.data_root / "inference_MJ1_new_200.pkl"
    if args.output_dir is not None and any(
        args.output_dir.resolve().is_relative_to(p.resolve())
        for p in (args.data_root, root / "data")
    ):
        raise ValueError("validation outputs cannot be written into data")
    if args.worker is not None:
        if (
            not args.execute_approved_cell78
            or args.observation is None
            or args.output_dir is None
        ):
            parser.error(
                "worker requires the approved invocation and input/output paths"
            )
        raise SystemExit(
            run_worker(model, args.observation, args.worker, args.output_dir)
        )
    if not args.execute_approved_cell78:
        parser.error(
            "requires --execute-approved-cell78; formal sampling remains disabled"
        )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (
        args.output_dir
        or root / "results/sbi_lg_mj1/direct_validation/cell_78" / run_id
    )
    if output.exists():
        raise FileExistsError("refusing to overwrite validation run")
    if _sha256(model) != MODEL_SHA256:
        raise ValueError("unapproved model SHA256")
    if not args.legacy_python.is_file():
        raise FileNotFoundError("legacy Python missing")
    provenance_path = args.data_root / "manifests/sbi_mj1_model_provenance.json"
    observation, blind, report = prepare_cell78(
        args.data_root, json.loads(provenance_path.read_text())
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".direct-input-", dir=output.parent
    ) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        np.save(stage / "observation_100.npy", observation)
        np.save(stage / "held_out_observation_100.npy", blind)
        report["input_sha256"] = _sha256(stage / "observation_100.npy")
        report["held_out_sha256"] = _sha256(stage / "held_out_observation_100.npy")
        write_json(stage / "input_report.json", report)
        stage.rename(output)
    env = dict(
        os.environ,
        PYTHONPATH=str(root / "src") + os.pathsep + str(root),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLCONFIGDIR=str(output / "matplotlib_cache"),
    )
    manifest = dict(
        run_id=run_id,
        model_sha256=MODEL_SHA256,
        input_sha256=report["input_sha256"],
        prior_source="pickle",
        time_normalization="t/3600",
        seeds=[0, 1, 2],
        samples_per_seed=512,
        seconds_per_seed=60,
        candidates_per_seed=100000,
        max_batch=1024,
        cpu_threads=1,
        parent_python=platform.python_version(),
        legacy_python=str(args.legacy_python),
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        git_status=subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ),
        source_sha256={
            str(p.relative_to(root)): _sha256(p)
            for p in [
                Path(__file__).resolve(),
                root / "src/calibration/mj1_direct_validation.py",
                root / "src/calibration/mj1_pretrained_model.py",
                root / "src/calibration/mj1_identification.py",
            ]
        },
        formal_posterior_ready=False,
        posterior_predictive_status="not_performed",
        results=[],
    )
    write_json(output / "run.json", manifest)
    print("Validation output:", output, flush=True)
    for seed in (0, 1, 2):
        target = output / f"seed_{seed}"
        command = [
            str(args.legacy_python.absolute()),
            str(Path(__file__).resolve()),
            "--execute-approved-cell78",
            "--worker",
            str(seed),
            "--data-root",
            str(args.data_root.absolute()),
            "--observation",
            str((output / "observation_100.npy").absolute()),
            "--output-dir",
            str(target.absolute()),
        ]
        result = supervise(command, target, timeout=60.0, env=env)
        result["seed"] = seed
        manifest["results"].append(result)
        write_json(output / "run.json", manifest)
        print(
            json.dumps(
                {
                    k: result.get(k)
                    for k in (
                        "seed",
                        "status",
                        "candidates",
                        "in_support",
                        "returned_sample_count",
                        "acceptance_rate",
                        "wall_seconds",
                    )
                }
            ),
            flush=True,
        )
        if result["status"] == "error":
            manifest["stopped_after_error"] = True
            break
    manifest["model_file_unchanged"] = _sha256(model) == MODEL_SHA256
    successful = [r for r in manifest["results"] if r["status"] == "completed"]
    if len(successful) > 1:
        means = np.asarray([r["statistics"]["mean"] for r in successful])
        widths = np.asarray(successful[0]["prior_high"]) - np.asarray(
            successful[0]["prior_low"]
        )
        manifest["repeat_mean_range_over_prior_width"] = (
            np.ptp(means, axis=0) / widths
        ).tolist()
    write_json(output / "run.json", manifest)
    lines = [
        "# Cell78 1C DirectPosterior bounded validation",
        "",
        "Diagnostic execution only; not a formal 50,000-sample posterior or predictive validation.",
        "",
        "| Seed | Status | Candidates | In support | Returned | Wall seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in manifest["results"]:
        lines.append(
            f"| {r['seed']} | {r['status']} | {r.get('candidates')} | {r.get('in_support')} | "
            f"{r.get('returned_sample_count',0)} | {r['wall_seconds']:.3f} |"
        )
    lines += [
        "",
        f"Model file unchanged: {manifest['model_file_unchanged']}",
        "See input_report.json and run.json for source identities, budgets, limitations and full diagnostics.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    return 0 if manifest["model_file_unchanged"] and len(successful) == 3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
