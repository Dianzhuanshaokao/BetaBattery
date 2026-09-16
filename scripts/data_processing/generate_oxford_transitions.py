#!/usr/bin/env python3
"""
Oxford Kokam P2D Transition Dataset Generator & Shard Aggregator.

Supports:
1. Slurm array execution: Each array task processes one shard of 100 samples.
2. Two-tier storage health checks: Probes /data/lab/simulation/BetaBattery/ with fallback to results/.
3. Automatic aggregation: Merges all shards into a unified .npz dataset for DeepEnsemble training.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# Dynamic root resolution
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from degradation.data_factory import TransitionDatasetFactory


def setup_logger(task_name: str = "oxford_transitions") -> logging.Logger:
    """Setup standardized logger printing to console and saving to logs/."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{task_name}_{timestamp}.log"

    logger = logging.getLogger(task_name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def probe_and_resolve_output_dir(requested_dir: str | Path | None, logger: logging.Logger) -> Path:
    """Resolve destination directory with Tier-2 probe check and local fallback."""
    if requested_dir is not None:
        target = Path(requested_dir)
        target.mkdir(parents=True, exist_ok=True)
        return target

    # Tier 2 Cluster Storage
    tier2_root = Path("/data/lab/simulation/BetaBattery/transition_shards")
    fallback_dir = PROJECT_ROOT / "results" / "transition_data" / "shards"

    try:
        tier2_root.mkdir(parents=True, exist_ok=True)
        # Probe write permissions
        probe_file = tier2_root / f".write_probe_{os.getpid()}.tmp"
        with open(probe_file, "w") as f:
            f.write("probe")
        probe_file.unlink()

        # Probe free disk space (> 5 GB)
        total, used, free = shutil.disk_usage(tier2_root)
        free_gb = free / (1024**3)
        if free_gb < 5.0:
            logger.warning(f"Tier 2 storage disk space low ({free_gb:.1f} GB < 5.0 GB). Falling back to {fallback_dir}")
            fallback_dir.mkdir(parents=True, exist_ok=True)
            return fallback_dir

        logger.info(f"Using Tier 2 Cluster Shared Storage: {tier2_root} (Free: {free_gb:.1f} GB)")
        return tier2_root

    except (PermissionError, OSError) as e:
        logger.warning(f"Tier 2 storage probe failed ({e}). Falling back to local results: {fallback_dir}")
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir


def run_shard_generation(
    shard_id: int,
    num_shards: int,
    samples_per_shard: int,
    output_dir: Path,
    use_mock: bool,
    capacity_ah: float,
    jobs: int,
    base_seed: int,
    logger: logging.Logger,
) -> Path:
    """Run simulation generation for a single partition shard."""
    logger.info(f"Starting Shard {shard_id}/{num_shards}: {samples_per_shard} samples (use_mock={use_mock}, jobs={jobs})")
    factory = TransitionDatasetFactory(
        nominal_capacity_ah=capacity_ah,
        use_mock=use_mock,
    )

    dataset = factory.generate_shard(
        shard_id=shard_id,
        num_shards=num_shards,
        samples_per_shard=samples_per_shard,
        base_seed=base_seed,
        n_jobs=jobs,
    )

    shard_path = output_dir / f"shard_{shard_id:03d}.npz"
    factory.save_dataset(dataset, shard_path)
    logger.info(f"Shard {shard_id} generated successfully: {len(dataset)} samples saved to {shard_path}")
    return shard_path


def run_merge(
    shards_dir: Path,
    output_file: Path,
    logger: logging.Logger,
) -> Path:
    """Find all shard .npz files across Tier 2 and local storage and concatenate into a single verified dataset."""
    search_dirs = [
        shards_dir,
        PROJECT_ROOT / "results" / "transition_data" / "shards",
        Path("/data/lab/simulation/BetaBattery/transition_shards"),
    ]
    shards_map: dict[str, Path] = {}
    for d in search_dirs:
        if d.exists():
            for p in sorted(d.glob("shard_*.npz")):
                if p.name not in shards_map:
                    shards_map[p.name] = p

    shard_files = [shards_map[k] for k in sorted(shards_map.keys())]
    if not shard_files:
        raise FileNotFoundError(f"No shard files found matching shard_*.npz in any searched directory: {search_dirs}")

    logger.info(f"Found {len(shard_files)} unique shards across storage tiers. Merging into {output_file}...")
    merged = TransitionDatasetFactory.merge_shards(shard_files, output_file)

    n_samples = merged["states"].shape[0]
    logger.info(f"Successfully merged {n_samples} total transition samples!")
    logger.info(f"  states shape: {merged['states'].shape}")
    logger.info(f"  actions shape: {merged['actions'].shape}")
    logger.info(f"  next_states shape: {merged['next_states'].shape}")
    if "priv_obs" in merged:
        logger.info(f"  priv_obs shape: {merged['priv_obs'].shape}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Generate Oxford Kokam P2D Transition Dataset & Shards")
    parser.add_argument("--shard-id", type=int, default=0, help="Shard index (e.g. SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--num-shards", type=int, default=20, help="Total number of shards")
    parser.add_argument("--samples-per-shard", type=int, default=100, help="Number of samples per shard (default 100)")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel worker threads for PyBaMM simulation")
    parser.add_argument("--capacity-ah", type=float, default=0.74, help="Oxford Kokam nominal capacity in Ah")
    parser.add_argument("--use-mock", action="store_true", help="Use analytical mock for fast testing")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to write shard files")
    parser.add_argument("--base-seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--merge", action="store_true", help="Merge all existing shards instead of generating a shard")
    parser.add_argument("--merge-output", type=str, default="results/transition_data/oxford_transitions_2000.npz", help="Output path for merged file")

    args = parser.parse_args()
    logger = setup_logger("generate_oxford_transitions")

    output_dir = probe_and_resolve_output_dir(args.output_dir, logger)

    if args.merge:
        merge_out = Path(args.merge_output)
        run_merge(shards_dir=output_dir, output_file=merge_out, logger=logger)
    else:
        run_shard_generation(
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            samples_per_shard=args.samples_per_shard,
            output_dir=output_dir,
            use_mock=args.use_mock,
            capacity_ah=args.capacity_ah,
            jobs=args.jobs,
            base_seed=args.base_seed,
            logger=logger,
        )


if __name__ == "__main__":
    main()
