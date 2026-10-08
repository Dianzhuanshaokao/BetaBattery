"""Frozen prior draws, durable single-attempt shards and success-only datasets."""

from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
import traceback
import warnings

import numpy as np

from calibration.sbi_0p1c_dfn_pilot import ForwardModelFailure, run_dfn
from calibration.sbi_0p1c_intake import sha256
from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_prior import PHYSICAL_PRIOR, domain_diagnostics, sample_prior


ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"completed", "forward_failed", "interrupted", "configuration_error"}
SOURCE_PATHS = (
    "src/calibration/sbi_0p1c_simulation.py", "src/calibration/sbi_0p1c_dfn_pilot.py",
    "src/calibration/sbi_0p1c_prior.py", "src/calibration/sbi_0p1c_initial_state.py",
    "src/calibration/sbi_0p1c_observation.py", "src/degradation/initialization.py",
    "configs/cell_specs/lg_mj1_spec.py", "configs/mj1_li2025_7d_informative_prior.json",
    "configs/sbi_0p1c_real_split.json",
    "scripts/run_sbi_0p1c_simulation.py", "slurm/sbi_0p1c_simulation.sbatch",
)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _coordinate_hash(theta):
    return hashlib.sha256(np.asarray(theta, dtype="<f8").tobytes()).hexdigest()


def _versions():
    return {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pybamm", "casadi")}


def _probe_storage(path, minimum_gib):
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < minimum_gib * 1024**3:
        raise OSError(f"insufficient free space: require {minimum_gib} GiB at {path}")
    with tempfile.TemporaryFile(prefix=".write_probe_", dir=path) as probe:
        probe.write(b"SBI_0.1C write probe")
        probe.flush()
        os.fsync(probe.fileno())
    return free


def _write_json(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", prefix=".atomic_", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_npz(path, **arrays):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".atomic_", suffix=".tmp", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_budget(config_path, budget):
    if (budget.get("scope") != "independent_prior_forward_dataset" or budget.get("approved") is not True
            or budget.get("replace_failed_candidates") is not False or budget.get("training_allowed") is not False
            or budget.get("validation_fraction") != .1):
        raise ValueError("expected approved independent-prior no-refill forward-only 90/10 budget")
    for key in ("candidate_count", "shard_size", "max_proposals", "seed", "split_seed"):
        if type(budget.get(key)) is not int or budget[key] < (0 if key.endswith("seed") else 1):
            raise ValueError(f"invalid integer budget field: {key}")
    if budget["candidate_count"] > 50000 or budget["max_proposals"] < budget["candidate_count"]:
        raise ValueError("simulation budget exceeds confirmed 50000 attempts or invalid proposal cap")
    if sha256(config_path) != budget["base_config_sha256"]:
        raise ValueError("base prior/protocol changed")
    config = load_config(config_path)
    if config["prior"]["kind"] != PHYSICAL_PRIOR:
        raise ValueError("formal simulations require the confirmed joint physical prior")
    expected = {"class": "CasadiSolver", "mode": "safe", "rtol": .001, "atol": .001,
                "return_solution_if_failed_early": False,
                "var_pts": {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}}
    if budget["solver"] != expected or budget["output_period_s"] != 2:
        raise ValueError("confirmed solver/grid/period changed")
    return config


def prepare_simulations(config_path, budget_path, output_root):
    """Freeze mathematics and provenance only; never solve the DFN here."""
    config_path, budget_path, output = Path(config_path), Path(budget_path), Path(output_root)
    target = output / "simulation"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    budget = json.loads(budget_path.read_text())
    config = _validate_budget(config_path, budget)
    try:
        free = _probe_storage(output, budget["resources"]["minimum_free_gib_before_freeze"])
        fallback = False
    except OSError as error:
        if not output.resolve().is_relative_to(Path("/data/lab")):
            raise
        results = Path(os.getenv("BETABATTERY_RESULTS_DIR", ROOT / "results"))
        output = results / "SBI_0.1C/simulations" / output.name
        target = output / "simulation"
        warnings.warn(f"lab storage unavailable ({error}); fallback to {output}", RuntimeWarning)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        free = _probe_storage(output, budget["resources"]["minimum_free_gib_before_freeze"])
        fallback = True
    theta, sampling = sample_prior(config, budget["candidate_count"], seed=budget["seed"], max_proposals=budget["max_proposals"])
    n, size = len(theta), budget["shard_size"]
    manifest = {
        "schema_version": 1, "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "frozen_unexecuted", "candidate_count": n,
        "shards": [[start, min(start + size, n)] for start in range(0, n, size)],
        "sampling": sampling, "candidate_coordinates_sha256": _coordinate_hash(theta),
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCE_PATHS},
        "package_versions": _versions(), "created_utc": _utc(),
        "storage": {"lab_fallback_used": fallback, "free_bytes_at_freeze": free},
        "simulation_started": False, "training_started": False, "posterior_generated": False,
    }
    with tempfile.TemporaryDirectory(prefix=".simulation_staging_", dir=output) as staging:
        stage = Path(staging)
        np.save(stage / "candidates_11.npy", theta.astype("<f8"))
        shutil.copyfile(config_path, stage / "base_config.json")
        _write_json(stage / "simulation_config.json", budget)
        manifest["files_sha256"] = {name: sha256(stage / name) for name in ("candidates_11.npy", "base_config.json", "simulation_config.json")}
        _write_json(stage / "manifest.json", manifest)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return dict(manifest, run_root=target.as_posix())


def _load_run(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"frozen file changed: {name}")
    for name, digest in manifest["source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"forward source changed: {name}")
    if _versions() != manifest["package_versions"]:
        raise ValueError("forward package versions changed")
    budget = json.loads((root / "simulation_config.json").read_text())
    config = _validate_budget(root / "base_config.json", budget)
    theta = np.load(root / "candidates_11.npy", allow_pickle=False)
    if (theta.shape != (budget["candidate_count"], 11) or theta.dtype != np.float64
            or _coordinate_hash(theta) != manifest["candidate_coordinates_sha256"]
            or not domain_diagnostics(theta, config)["valid"].all()):
        raise ValueError("frozen candidates changed")
    size = budget["shard_size"]
    expected = [[i, min(i + size, len(theta))] for i in range(0, len(theta), size)]
    if manifest["shards"] != expected or manifest["candidate_count"] != len(theta):
        raise ValueError("frozen shard allocation changed")
    return config, budget, theta, manifest, sha256(root / "manifest.json")


def _read_result(directory, cid, theta, run_hash):
    claim = json.loads((directory / f"{cid:06d}.claim.json").read_text())
    result = json.loads((directory / f"{cid:06d}.result.json").read_text())
    for item in (claim, result):
        if (item["candidate_id"] != cid or item["coordinates_sha256"] != _coordinate_hash(theta)
                or item["run_manifest_sha256"] != run_hash):
            raise ValueError(f"candidate identity changed: {cid}")
    if result["status"] not in TERMINAL:
        raise ValueError(f"terminal status changed: {cid}")
    if result["status"] == "completed":
        if sha256(directory / f"{cid:06d}.npz") != result["artifact_sha256"]:
            raise ValueError(f"completed artifact changed: {cid}")
    return result


def _summary(records, count):
    statuses = Counter(r["status"] for r in records)
    return {"status": "aborted_configuration_error" if statuses["configuration_error"] else "completed_shard",
            "attempted_count": len(records), "pending_count": count - len(records),
            "completed_count": statuses["completed"], "forward_failed_count": statuses["forward_failed"],
            "interrupted_count": statuses["interrupted"], "configuration_error_count": statuses["configuration_error"]}


def run_shard(run_root, shard_id, runner=run_dfn, runtime=None):
    """Resume a shard; a committed claim always consumes its one forward attempt."""
    root = Path(run_root)
    config, budget, theta, manifest, run_hash = _load_run(root)
    if type(shard_id) is not int or shard_id not in range(len(manifest["shards"])):
        raise ValueError("invalid shard ID")
    _probe_storage(root, budget["resources"]["minimum_free_gib_before_shard"])
    start, stop = manifest["shards"][shard_id]
    directory = root / "shards" / f"{shard_id:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"shard {shard_id} already running") from error
        records = []
        for cid in range(start, stop):
            if (directory / f"{cid:06d}.result.json").exists():
                records.append(_read_result(directory, cid, theta[cid], run_hash))
        if any(r["status"] == "configuration_error" for r in records):
            return _summary(records, stop - start)
        existing = {r["candidate_id"] for r in records}
        for cid in range(start, stop):
            if cid in existing:
                continue
            claim_path = directory / f"{cid:06d}.claim.json"
            record = {"candidate_id": cid, "coordinates_sha256": _coordinate_hash(theta[cid]),
                      "run_manifest_sha256": run_hash, "claimed_utc": _utc(), "runtime": runtime or {}}
            if claim_path.exists():
                claim = json.loads(claim_path.read_text())
                if any(claim.get(k) != record[k] for k in ("candidate_id", "coordinates_sha256", "run_manifest_sha256")):
                    raise ValueError(f"candidate claim identity changed: {cid}")
                record = dict(claim, status="interrupted", elapsed_s=None,
                              error="claimed candidate has no terminal result; not retried", traceback=None)
            else:
                _write_json(claim_path, record)
                begin = perf_counter()
                try:
                    result = runner(theta[cid].copy(), config, budget)
                    observation = np.asarray(result["observation"])
                    trace = result["trace"]
                    if (observation.shape != (100, 2) or observation.dtype != np.float32
                            or not np.isfinite(observation).all() or set(trace.phase) != {"cc", "cv"}):
                        raise ValueError("forward result violates observation/trace contract")
                    numeric = trace.select_dtypes(include=[np.number])
                    if not np.isfinite(numeric.to_numpy()).all():
                        raise ValueError("forward trace is nonfinite")
                    record.update(status="completed", diagnostics=result["diagnostics"])
                except ForwardModelFailure as error:
                    record.update(status="forward_failed", error=str(error), traceback=traceback.format_exc())
                except Exception as error:
                    record.update(status="configuration_error", error=str(error), traceback=traceback.format_exc())
                record["elapsed_s"] = perf_counter() - begin
                if record["status"] == "completed":
                    artifact = directory / f"{cid:06d}.npz"
                    _write_npz(artifact, candidate_id=np.int64(cid), theta=theta[cid], observation=observation,
                               trace_numeric=numeric.to_numpy(dtype="<f8"), trace_columns=np.asarray(numeric.columns, dtype="U32"),
                               trace_phase=np.asarray(trace.phase, dtype="U2"))
                    record["artifact_sha256"] = sha256(artifact)
            _write_json(directory / f"{cid:06d}.result.json", record)
            records.append(record)
            print(json.dumps({"candidate_id": cid, "status": record["status"], "elapsed_s": record["elapsed_s"]}), flush=True)
            gc.collect()
            if record["status"] == "configuration_error":
                break
        return dict(_summary(records, stop - start), shard_id=shard_id, run_manifest_sha256=run_hash)


def collect_simulations(run_root):
    """Require every terminal ID and publish success-only 90/10 datasets atomically."""
    root = Path(run_root)
    target = root / "dataset"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    config, budget, theta, manifest, run_hash = _load_run(root)
    records, ids, observations = [], [], []
    for sid, (start, stop) in enumerate(manifest["shards"]):
        directory = root / "shards" / f"{sid:03d}"
        expected = {f"{cid:06d}.result.json" for cid in range(start, stop)}
        actual = {p.name for p in directory.glob("*.result.json")}
        if actual - expected:
            raise ValueError("shard candidate identity changed")
        if expected - actual:
            raise ValueError(f"unfinished candidates in shard {sid}; dataset not published")
        for cid in range(start, stop):
            record = _read_result(directory, cid, theta[cid], run_hash)
            if record["status"] == "configuration_error":
                raise ValueError("configuration errors prevent dataset publication")
            records.append(record)
            if record["status"] == "completed":
                with np.load(directory / f"{cid:06d}.npz", allow_pickle=False) as data:
                    obs = data["observation"]
                    if (int(data["candidate_id"]) != cid or not np.array_equal(data["theta"], theta[cid])
                            or obs.shape != (100, 2) or obs.dtype != np.float32 or not np.isfinite(obs).all()):
                        raise ValueError("completed sample identity or observation changed")
                    ids.append(cid)
                    observations.append(obs.copy())
    ids = np.asarray(ids, dtype=np.int64)
    obs = np.asarray(observations, dtype=np.float32).reshape(-1, 100, 2)
    permutation = np.random.default_rng(budget["split_seed"]).permutation(ids)
    ntrain = 9 * len(ids) // 10
    report = dict(_summary(records, len(theta)), status="simulation_dataset_complete", candidate_count=len(theta),
                  training_count=ntrain, validation_count=len(ids) - ntrain, ready_for_training=0 < ntrain < len(ids),
                  run_manifest_sha256=run_hash, split_seed=budget["split_seed"], solver_success_conditioned_dataset=True,
                  failure_selection_effect="success-only data; mathematical prior unchanged; all failures retained by candidate ID",
                  training_started=False, posterior_generated=False)
    with tempfile.TemporaryDirectory(prefix=".dataset_staging_", dir=root) as staging:
        stage = Path(staging)
        _write_npz(stage / "completed_samples.npz", candidate_ids=ids, theta=theta[ids], observations=obs)
        np.save(stage / "train_ids.npy", permutation[:ntrain])
        np.save(stage / "validation_ids.npy", permutation[ntrain:])
        _write_json(stage / "attempts.json", records)
        report["files_sha256"] = {p.name: sha256(p) for p in stage.iterdir()}
        _write_json(stage / "manifest.json", report)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return report
