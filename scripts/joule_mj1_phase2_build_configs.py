"""Build Phase 2 MSCC pool manifests, replay evaluation manifests, and A1 ablation configs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from project_paths import PROJECT_ROOT


DEFAULT_TIERS = [[None, 0.20], [4.14, 0.30], [4.175, 0.50]]

TARGETED_VARIANT_NAMES = (
    "importance_weighted",
    "r2_only",
    "v_dropout_015",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def collect_mscc_endpoints(chains_root: Path) -> dict[str, list[dict[str, Any]]]:
    by_group: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for summary_path in sorted(chains_root.glob("cell_*/chain_summary.json")):
        doc = _load_json(summary_path)
        group = str(doc["group"])
        for ep in doc.get("endpoints", ()):
            cid = int(ep["cell_id"])
            tr = int(ep["target_rpt_cycle"])
            seed = 10000 + cid + 100000 * (tr // 100 - 2)
            by_group[group].append({
                "slug": f"mscc_cell_{cid}_rpt_{tr}",
                "pool_subdir": f"mscc/cell_{cid}_rpt_{tr}",
                "cell_id": cid,
                "group": group,
                "start_rpt_cycle": int(ep["start_rpt_cycle"]),
                "target_rpt_cycle": tr,
                "protocol_source": "mscc",
                "protocol_code": "MSCC",
                "protocol_history": str(ep["protocol_history"]),
                "source_11d_role": "mscc_continuous_native_chain",
                "source_7d_role": "posterior_validation_draw",
                "source_7d_draw_index": 0,
                "candidate_count": 1200,
                "prior_seed": seed,
                "checkpoint_path": str(ep["checkpoint_path"]),
                "observation_qv_path": str(ep["observation_qv_path"]),
                "observation_report_path": str(ep["observation_report_path"]),
                "source_7d_spec_path": str(ep["source_7d_spec_path"]),
                "initial_11d_coordinates": list(ep["initial_11d_coordinates"]),
            })
    return by_group


def collect_mdh_eval_endpoints(shared_cfg: dict[str, Any], *, groups: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for e in shared_cfg["cell_endpoints"]:
        if e["group"] not in groups:
            continue
        cid = int(e["cell_id"])
        tr = int(e["target_rpt_cycle"])
        ckpt = (
            f"results/MSCC/endpoint_shared_native/cell_{cid}/interval/endpoint_full_charge/endpoint_checkpoint.json"
            if tr == 200
            else f"results/MSCC/endpoint_shared_native/multi_rpt/rpt_{tr}/cell_{cid}/interval/endpoint_full_charge/endpoint_checkpoint.json"
        )
        rows.append({
            "slug": f"mdh_cell_{cid}_rpt_{tr}",
            "cell_id": cid,
            "group": e["group"],
            "start_rpt_cycle": int(e["source_rpt_cycle"]),
            "target_rpt_cycle": tr,
            "protocol_source": "mdh",
            "protocol_code": e["protocol_code"],
            "protocol_history": e["protocol_history"],
            "checkpoint_path": ckpt,
            "observation_qv_path": f"data/LG_MJ1/observations/cell_{cid}/rpt_{tr}/observation_qv.npy",
            "source_7d_spec_path": e["source_7d_spec_path"],
        })
    return rows


def build_ablation_config(
    *,
    title: str,
    excluded_field_names: list[str],
    all_train_val_endpoints: list[dict[str, Any]],
    model_dir: str,
    results_dir: str,
    rank: int = 20,
    num_atoms: int = 64,
    updates: int = 18000,
) -> dict[str, Any]:
    train_cells = sorted({int(e["cell_id"]) for e in all_train_val_endpoints if e["group"] == "train"})
    val_cells = sorted({int(e["cell_id"]) for e in all_train_val_endpoints if e["group"] == "validation"})
    target_rpts = sorted({int(e["target_rpt_cycle"]) for e in all_train_val_endpoints})
    return {
        "schema_version": 1,
        "experiment": "SBI_endpoint_shared_ablation",
        "title": title,
        "expected_initialization_semantics": "accepted_handoff_then_particle_projection",
        "source_contracts": {
            "prior": "configs/sbi_0p1c_prior.json",
            "training_recipe": "configs/sbi_0p1c_posterior.json",
            "fixed_physics": "configs/cell_specs/lg_mj1_spec.py",
            "source_11d_interval_index": "results/7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json",
            "source_7d_candidate_root": "results/7D/interval_posterior/formal_seed7_corrected/selection/candidate_specs",
        },
        "scope": {
            "target_rpt_cycles": target_rpts,
            "attempts_per_endpoint": 1200,
            "sampling_mode": "p_phys_ocv_mixture",
            "candidate_seed_base": 10000,
            "candidate_seed_policy": "1000 + cell_id + 100000 * (target_rpt_cycle // 100 - 2)",
            "fixed_attempts_no_retry_or_replacement": True,
        },
        "cell_groups": {
            "train": train_cells,
            "validation": val_cells,
            "test": [],
            "group_key": "cell_id",
        },
        "condition_projection": {
            "mode": "svd",
            "rank": int(rank),
            "whiten": True,
            "near_constant_std_threshold": 1e-10,
            "excluded_field_names": list(excluded_field_names),
        },
        "flow": {
            "hidden_features": 256,
            "num_transforms": 8,
            "num_bins": 16,
            "embedding": {
                "kind": "endpoint_dual_stream",
                "output_dim": 128,
                "q_hidden": 64,
                "v_hidden": 128,
                "cond_hidden": 128,
                "v_dropout": 0.05,
            },
        },
        "training": {
            "updates": int(updates),
            "seed": 0,
            "device": "cuda",
            "training_batch_size": 256,
            "learning_rate": 0.0005,
            "clip_max_norm": 5.0,
            "weight_decay": 0.0001,
            "lr_schedule": "cosine",
            "condition_noise_std": 0.01,
            "condition_dropout_prob": 0.02,
            "loss_mode": "atomic_proposal",
            "num_atoms": int(num_atoms),
            "early_stopping": True,
            "eval_interval": 500,
        },
        "model_artifact_root": model_dir,
        "results_root": results_dir,
        "cell_endpoints": all_train_val_endpoints,
    }


def build_targeted_variant_configs(
    base_config: dict[str, Any],
    *,
    model_root: str = "model/11D",
    results_root: str = "results/MSCC/joule_mj1_phase2_targeted",
) -> dict[str, dict[str, Any]]:
    """Build three single-factor variants from the completed Model I contract.

    The returned configs retain Model I's split, pool ordering, seeds, optimizer
    settings, and flow shape. Each variant changes exactly one training/data
    factor and writes to an isolated model/results root. The R2-only variant
    selects the already-merged R2 pool recorded in ``extra_pools`` for every
    endpoint and removes the R1 pool from its input contract.
    """
    if not isinstance(base_config, dict):
        raise TypeError("base_config must be a JSON object")
    endpoints = base_config.get("cell_endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        raise ValueError("base_config.cell_endpoints must be a non-empty list")
    if any(not isinstance(entry, dict) for entry in endpoints):
        raise ValueError("base_config.cell_endpoints must contain JSON objects")

    variants: dict[str, dict[str, Any]] = {}
    specs = {
        "importance_weighted": {
            "title": "Phase 2 targeted I: importance-weighted loss",
            "training_updates": {"loss_mode": "importance_weighted"},
        },
        "r2_only": {
            "title": "Phase 2 targeted I: R2-only pool",
            "training_updates": {},
        },
        "v_dropout_015": {
            "title": "Phase 2 targeted I: voltage dropout 0.15",
            "training_updates": {},
        },
    }
    for name, spec in specs.items():
        cfg = deepcopy(base_config)
        cfg["title"] = str(spec["title"])
        cfg["targeted_variant"] = {
            "base_config": "model_i_r1r2_pcv16_vdrop05.json",
            "name": name,
            "single_factor": name,
        }
        cfg["model_artifact_root"] = f"{model_root}/joule_mj1_phase2_targeted_{name}"
        cfg["results_root"] = f"{results_root}/{name}"
        training = cfg.setdefault("training", {})
        training.update(dict(spec["training_updates"]))
        if name == "v_dropout_015":
            flow = cfg.setdefault("flow", {})
            embedding = flow.setdefault("embedding", {})
            embedding["v_dropout"] = 0.15
        elif name == "r2_only":
            # R2 pool manifests were generated with the same target-cycle
            # schedule as Model I and a 2,010,000 seed base. The training
            # contract must declare that policy so prepare_shared_inputs
            # verifies the existing R2 manifests instead of treating them as
            # replacement rows from the R1 pool.
            scope = cfg.setdefault("scope", {})
            scope["candidate_seed_base"] = 2_010_000
            for entry in cfg["cell_endpoints"]:
                extras = entry.get("extra_pools")
                if not isinstance(extras, list) or len(extras) != 1:
                    raise ValueError(
                        "R2-only variant requires exactly one extra_pools entry "
                        f"for {entry.get('slug', '<unknown>')}"
                    )
                r2_entry = extras[0]
                if not isinstance(r2_entry, dict) or not r2_entry.get("pool_dir"):
                    raise ValueError(
                        "R2-only variant requires a pool_dir in extra_pools "
                        f"for {entry.get('slug', '<unknown>')}"
                    )
                entry["pool_dir"] = str(r2_entry["pool_dir"])
                for field in ("candidate_count", "prior_seed"):
                    if field in r2_entry:
                        entry[field] = r2_entry[field]
                entry.pop("extra_pools", None)
        variants[name] = cfg
    return variants


def write_targeted_variant_configs(
    *,
    base_config_path: Path,
    output_dir: Path,
) -> dict[str, str]:
    """Write exactly the three targeted configs and return their paths."""
    base_config = _load_json(base_config_path)
    variants = build_targeted_variant_configs(base_config)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, config in variants.items():
        path = output_dir / f"model_targeted_{name}.json"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite targeted config: {path}")
        _write_json(path, config)
        paths[name] = str(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains-root", type=Path, default=Path("results/MSCC/joule_mj1_phase2_mscc_chains"))
    parser.add_argument("--mdh-manifest", type=Path, default=Path("results/MSCC/joule_mj1_phase2_pools/mdh_manifest.json"))
    parser.add_argument("--pools-root", type=Path, default=Path("results/MSCC/joule_mj1_phase2_pools/pools"))
    parser.add_argument("--out-root", type=Path, default=Path("results/MSCC/joule_mj1_phase2_ablation"))
    parser.add_argument("--mscc-num-shards", type=int, default=4)
    parser.add_argument("--num-atoms", type=int, default=32)
    parser.add_argument("--updates", type=int, default=15000)
    parser.add_argument(
        "--targeted-variants",
        action="store_true",
        help="Write the three single-factor variants from Model I and exit.",
    )
    parser.add_argument(
        "--targeted-base-config",
        type=Path,
        default=Path("results/MSCC/joule_mj1_phase2_ablation/configs/model_i_r1r2_pcv16_vdrop05.json"),
    )
    parser.add_argument(
        "--targeted-output-dir",
        type=Path,
        default=Path("results/MSCC/joule_mj1_phase2_ablation/configs/targeted"),
    )
    args = parser.parse_args()

    if args.targeted_variants:
        paths = write_targeted_variant_configs(
            base_config_path=(PROJECT_ROOT / args.targeted_base_config).resolve(),
            output_dir=(PROJECT_ROOT / args.targeted_output_dir).resolve(),
        )
        print(json.dumps(paths, indent=2))
        return

    chains_root = (PROJECT_ROOT / args.chains_root).resolve()
    mdh_manifest = _load_json((PROJECT_ROOT / args.mdh_manifest).resolve())
    pools_root = (PROJECT_ROOT / args.pools_root).resolve()
    out_root = (PROJECT_ROOT / args.out_root).resolve()
    shared_cfg = _load_json(PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_multi_rpt.json")

    mscc_by_group = collect_mscc_endpoints(chains_root)
    mscc_train_val = mscc_by_group["train"] + mscc_by_group["validation"]

    mscc_r345 = [e for e in mscc_train_val if int(e["target_rpt_cycle"]) in (300, 400, 500)]
    mscc_manifest_path = PROJECT_ROOT / "results/MSCC/joule_mj1_phase2_pools/mscc_r345_manifest.json"
    _write_json(
        mscc_manifest_path,
        {
            "schema_version": 1,
            "num_shards": int(args.mscc_num_shards),
            "prior_config_path": "configs/sbi_0p1c_prior.json",
            "simulation_config_path": "configs/mscc_simulation.json",
            "mixture_tiers": DEFAULT_TIERS,
            "endpoints": mscc_r345,
        },
    )

    val_manifest = {
        "schema_version": 1,
        "endpoints": collect_mdh_eval_endpoints(shared_cfg, groups=("validation",)) + mscc_by_group["validation"],
    }
    test_manifest = {
        "schema_version": 1,
        "endpoints": collect_mdh_eval_endpoints(shared_cfg, groups=("test",)) + mscc_by_group["test"],
    }
    _write_json(out_root / "eval_manifests/validation_manifest.json", val_manifest)
    _write_json(out_root / "eval_manifests/test_manifest.json", test_manifest)

    # Combine MDH train+val (using base+10000 seed policy) and MSCC train+val (using base+20000? Wait: unify seed!).
    # Note: endpoint_shared._endpoint_seed computes base + cell_id + 100000*(tr//100-2).
    # For MSCC pools, use candidate_seed_base = 10000 too OR record consistent seeds cleanly!
    all_tv_entries = []
    for e in mdh_manifest["endpoints"]:
        all_tv_entries.append({
            **e,
            "pool_dir": str((pools_root / e["pool_subdir"]).relative_to(PROJECT_ROOT)),
        })
    for e in mscc_train_val:
        all_tv_entries.append({
            **e,
            "pool_dir": str((pools_root / e["pool_subdir"]).relative_to(PROJECT_ROOT)),
        })

    cfg_a = build_ablation_config(
        title="Phase 2 A1 Model A: exclude y0 only (keep Throughput_ah y1)",
        excluded_field_names=["native_differential_state.Discharge capacity [A.h][0]"],
        all_train_val_endpoints=all_tv_entries,
        model_dir="model/11D/joule_mj1_phase2_ablation_a_keep_y1",
        results_dir="results/MSCC/joule_mj1_phase2_ablation/model_a_keep_y1",
        num_atoms=int(args.num_atoms),
        updates=int(args.updates),
    )
    cfg_b = build_ablation_config(
        title="Phase 2 A1 Model B: exclude y0 and y1 (pure 186D physical states)",
        excluded_field_names=[
            "native_differential_state.Discharge capacity [A.h][0]",
            "native_differential_state.Throughput capacity [A.h][0]",
        ],
        all_train_val_endpoints=all_tv_entries,
        model_dir="model/11D/joule_mj1_phase2_ablation_b_drop_y1",
        results_dir="results/MSCC/joule_mj1_phase2_ablation/model_b_drop_y1",
        num_atoms=int(args.num_atoms),
        updates=int(args.updates),
    )
    _write_json(out_root / "configs/model_a_keep_y1.json", cfg_a)
    _write_json(out_root / "configs/model_b_drop_y1.json", cfg_b)

    print(json.dumps({
        "mscc_counts": {k: len(v) for k, v in mscc_by_group.items()},
        "mscc_r345_count": len(mscc_r345),
        "mscc_r345_tasks": len(mscc_r345) * int(args.mscc_num_shards),
        "mdh_train_val_count": len(mdh_manifest["endpoints"]),
        "val_eval_count": len(val_manifest["endpoints"]),
        "test_eval_count": len(test_manifest["endpoints"]),
        "mscc_manifest": str(mscc_manifest_path),
    }, indent=2))


if __name__ == "__main__":
    main()
