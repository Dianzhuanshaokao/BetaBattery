import argparse
import json
from pathlib import Path

import numpy as np

from calibration.run_single_comparison import (
    compare_and_plot,
    load_calibration_spec,
    run_simulation_with_overrides,
)
from calibration.run_surrogate_calibration import theta_to_parameter_dict


project_root = Path(__file__).resolve().parents[2]


def load_shard_theta(shard_path: Path, sample_index: int) -> np.ndarray:
    with np.load(shard_path) as shard:
        if "theta_train" not in shard:
            raise ValueError(f"{shard_path} does not contain theta_train.")
        theta = np.asarray(shard["theta_train"], dtype=float)

    if theta.ndim != 2:
        raise ValueError(f"theta_train in {shard_path} must be two-dimensional.")
    if not 0 <= sample_index < theta.shape[0]:
        raise IndexError(f"sample index {sample_index} is outside [0, {theta.shape[0]})")
    return theta[sample_index]


def theta_to_parameter_overrides(theta_raw: np.ndarray, spec: list[dict]) -> dict[str, float]:
    if len(theta_raw) != len(spec):
        raise ValueError("theta length does not match calibration specification.")

    overrides = {}
    for raw, item in zip(theta_raw, spec):
        value = 10 ** float(raw) if item.get("transform", "linear") == "log10" else float(raw)
        for target in item.get("targets", []):
            overrides[target] = value
    return overrides


def visualization_paths(shard_path: Path, sample_index: int, output_dir: Path) -> tuple[Path, Path]:
    token = shard_path.stem.replace("_", "")
    stem = f"successful_sample_{token}_idx{sample_index:03d}"
    return output_dir / f"{stem}.png", output_dir / f"{stem}.json"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize one valid theta from a sampling shard.")
    parser.add_argument(
        "--shard",
        type=Path,
        default=project_root / "results" / "surrogate_calibration" / "sample_shards" / "shard_000.npz",
    )
    parser.add_argument("--sample-index", type=int, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "results" / "surrogate_calibration" / "visualizations",
    )
    parser.add_argument("--cell-folder", default="40T_DriveCycle_Oxford_Kokam_cell_1")
    parser.add_argument("--n-checkpoints", type=int, default=77)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    shard_path = args.shard.resolve()
    output_dir = args.output_dir.resolve()
    theta_raw = load_shard_theta(shard_path, args.sample_index)
    spec = load_calibration_spec()
    parameter_values = theta_to_parameter_dict(theta_raw, spec)
    overrides = theta_to_parameter_overrides(theta_raw, spec)
    output_plot, metadata_path = visualization_paths(shard_path, args.sample_index, output_dir)

    print(
        f"Visualizing shard={shard_path.name}, sample={args.sample_index}, output={output_plot}",
        flush=True,
    )
    sim_summary, sim_traces, _ = run_simulation_with_overrides(
        overrides=overrides,
        cell_folder=args.cell_folder,
        n_checkpoints=args.n_checkpoints,
        cycles_per_checkpoint=78,
    )
    compare_and_plot(sim_summary, sim_traces, args.cell_folder, output_plot)

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "source_shard": str(shard_path),
                "sample_index": args.sample_index,
                "theta_raw": theta_raw.tolist(),
                "parameters": parameter_values,
                "cell_folder": args.cell_folder,
                "n_checkpoints": args.n_checkpoints,
                "output_plot": str(output_plot),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved metadata to {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
