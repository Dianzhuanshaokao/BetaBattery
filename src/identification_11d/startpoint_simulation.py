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

from project_paths import lab_root as _lab_root
import shutil
import tempfile
import time
from time import perf_counter
import traceback
import warnings

import numpy as np
import pandas as pd
import pybamm

from data_processing.mj1_raw_qv import encode_qv, load_config, sha256, validate_output_root
from identification_11d.startpoint_prior import (PHYSICAL_PRIOR, domain_diagnostics, sample_prior,
                                        decode_parameters, snapshot_parameters)
from configs.cell_specs import lg_mj1_spec as mj1
from configs.cell_specs.lg_mj1_spec import EPSE_N, EPSE_P


ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {"completed", "forward_failed", "interrupted", "configuration_error"}
SOURCE_PATHS = (
    "src/identification_11d/startpoint_simulation.py", "src/identification_11d/startpoint_prior.py",
    "src/data_processing/mj1_raw_qv.py", "src/identification_11d/bol_initialization.py",
    "configs/cell_specs/lg_mj1_spec.py", "configs/internal/joule_mj1_7d_prior_margins.json",
    "configs/internal/sbi_0p1c_real_split.json",
    "scripts/startpoint.py", "slurm/startpoint_simulation.sbatch",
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
    if (budget.get("scope") != "independent_prior_forward_dataset"
            or budget.get("replace_failed_candidates") is not False or budget.get("training_allowed") is not False
            or budget.get("validation_fraction") != .1):
        raise ValueError("expected independent-prior no-refill forward-only 90/10 budget")
    for key in ("candidate_count", "shard_size", "max_proposals", "seed", "split_seed"):
        if type(budget.get(key)) is not int or budget[key] < (0 if key.endswith("seed") else 1):
            raise ValueError(f"invalid integer budget field: {key}")
    if budget["candidate_count"] > 50000 or budget["max_proposals"] < budget["candidate_count"]:
        raise ValueError("simulation budget exceeds confirmed 50000 attempts or invalid proposal cap")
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
    config_path, budget_path = Path(config_path), Path(budget_path)
    output = validate_output_root(output_root)
    target = output / "11d-simulations"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    budget = json.loads(budget_path.read_text())
    config = _validate_budget(config_path, budget)
    try:
        free = _probe_storage(output, budget["resources"]["minimum_free_gib_before_freeze"])
        fallback = False
    except OSError as error:
        lab = _lab_root()
        if lab is None or not output.resolve().is_relative_to(lab):
            raise
        results = Path(os.getenv("BETABATTERY_RESULTS_DIR", ROOT / "results"))
        run_name = output.name
        output = results / "11d-simulations"
        target = output / run_name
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
    root = validate_output_root(root)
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


def run_shard(run_root, shard_id, runner=None, runtime=None):
    """Resume a shard; a committed claim always consumes its one forward attempt."""
    if runner is None:
        runner = run_dfn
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


# Forward model, diagnostic pilot and Q-V comparison utilities share this workflow module.
class ForwardModelFailure(RuntimeError):
    """One candidate failed its forward solve or complete-observation contract."""


def draw_candidates(config, pilot):
    if pilot["replace_failed_candidates"] or pilot["training_allowed"]:
        raise ValueError("expected a diagnostic-only, no-refill pilot budget")
    if pilot.get("sampling") == "fixed_diagnostic_design":
        values = np.asarray(pilot["candidate_coordinates"], dtype=float)
        if (config["prior"]["kind"] != PHYSICAL_PRIOR or pilot["candidate_count"] < 1
                or values.shape != (pilot["candidate_count"], 11)
                or not domain_diagnostics(values, config)["valid"].all()):
            raise ValueError("fixed diagnostic coordinates must match count and joint physical domain")
        return values
    if config["prior"]["kind"] == PHYSICAL_PRIOR:
        return sample_prior(config, pilot["candidate_count"], seed=pilot["seed"],
                            max_proposals=pilot["max_proposals"])[0]
    low = np.array([p["low"] for p in config["prior"]["parameters"]])
    high = np.array([p["high"] for p in config["prior"]["parameters"]])
    return np.random.default_rng(pilot["seed"]).uniform(low, high, (pilot["candidate_count"], 11))


def protocol_spec(config, pilot):
    protocol = config["protocol"]
    return {
        "current_a": protocol["discharge_current_a"],
        "voltage_v": protocol["lower_voltage_v"],
        "cv_cutoff_a": protocol["cv_current_cutoff_a"],
        "temperature_k": protocol["temperature_k"],
        "period_s": pilot["output_period_s"],
        "leg_duration_s": 3 * int(3700 * protocol["nominal_capacity_ah"] / protocol["discharge_current_a"]),
    }


def combine_steps(cc, cv, config):
    """Preserve raw traces; resolve only the two steps' shared encoding boundary."""
    if cc.empty or cv.empty:
        raise ForwardModelFailure("both CC and CV steps must be present")
    if not np.isclose(cc.capacity_ah.iloc[-1], cv.capacity_ah.iloc[0], rtol=0, atol=1e-12):
        raise ForwardModelFailure("CC/CV capacity continuity failed")
    trace = pd.concat([cc.assign(phase="cc"), cv.assign(phase="cv")], ignore_index=True)
    if (not np.isfinite(trace[["time_s", "capacity_ah", "voltage_v", "current_a"]]).all().all()
            or np.any(np.diff(trace.time_s) < 0)):
        raise ForwardModelFailure("simulated trace must be finite and nondecreasing in physical time")
    # The original trace still contains both boundary rows, including the solver event residual.
    encoding = pd.concat([cc.iloc[:-1], cv], ignore_index=True)
    try:
        observation = encode_qv(encoding.capacity_ah.to_numpy(), encoding.voltage_v.to_numpy(), config)
    except ValueError as error:
        raise ForwardModelFailure(f"simulated Q/V cannot be encoded: {error}") from error
    return trace, observation, 1


def build_experiment(pybamm, config, pilot):
    spec = protocol_spec(config, pilot)
    common = {"duration": spec["leg_duration_s"], "period": spec["period_s"],
              "temperature": spec["temperature_k"], "direction": "discharge", "skip_ok": False}
    cc = pybamm.step.current(spec["current_a"], termination=f'{spec["voltage_v"]:g} V', **common)
    cv = pybamm.step.voltage(spec["voltage_v"], termination=f'{spec["cv_cutoff_a"]:g} A', **common)
    return pybamm.Experiment([(cc, cv)]), cc, cv


def trace_diagnostics(trace, config):
    """Report loaded voltage and signed charge; these do not filter the prior."""
    cc, cv = trace[trace.phase.eq("cc")], trace[trace.phase.eq("cv")]
    integral = float(-np.trapezoid(trace.current_a, trace.time_s) / 3600)
    capacity = float(trace.capacity_ah.iloc[-1] - trace.capacity_ah.iloc[0])
    initial_voltage = float(trace.voltage_v.iloc[0])
    return {
        "initial_loaded_voltage_v": initial_voltage,
        "initial_loaded_voltage_above_upper_limit": initial_voltage > config["protocol"]["upper_voltage_v"],
        "voltage_range_v": [float(trace.voltage_v.min()), float(trace.voltage_v.max())],
        "sampled_charging_current_count": int(trace.current_a.gt(0).sum()),
        "cv_initial_project_current_a": float(cv.current_a.iloc[0]),
        "cv_endpoint_abs_current_a": float(abs(cv.current_a.iloc[-1])),
        "cv_duration_s": float(cv.time_s.iloc[-1] - cv.time_s.iloc[0]),
        "cc_max_current_deviation_a": float(abs(cc.current_a + config["protocol"]["discharge_current_a"]).max()),
        "signed_discharge_current_integral_ah": integral,
        "capacity_state_delta_ah": capacity,
        "current_integral_minus_capacity_state_ah": integral - capacity,
    }


_RUN_DFN_PROFILE_FIELDS = (
    "parameter_processing_s",
    "model_build_and_discretization_s",
    "solver_setup_s",
    "integration_s",
    "postprocessing_s",
)


def _new_run_dfn_profile(profile):
    if profile is None:
        profile = {}
    profile.clear()
    profile.update({name: 0.0 for name in _RUN_DFN_PROFILE_FIELDS})
    profile.update(cache_hit=None, cache_key=None, total_wall_s=0.0)
    return profile


def _finalize_run_dfn_profile(profile, started):
    profile["total_wall_s"] = perf_counter() - started
    elapsed = sum(profile[name] for name in _RUN_DFN_PROFILE_FIELDS)
    # Attribute small Python dispatch/cleanup time to parameter processing so
    # the five measured phases account for the complete run_dfn wall time.
    profile["parameter_processing_s"] += max(0.0, profile["total_wall_s"] - elapsed)


def _startpoint_step_specs(config, pilot):
    spec = protocol_spec(config, pilot)
    return [
        {
            "phase": "discharge_CC",
            "control": "CC",
            "direction": "discharge",
            "c_rate": float(spec["current_a"]) / 3.5,
            "until_voltage_v": float(spec["voltage_v"]),
            "termination_kind": "event",
        },
        {
            "phase": "discharge_CV",
            "control": "CV",
            "direction": "discharge",
            "voltage_v": float(spec["voltage_v"]),
            "until_current_c_rate": float(spec["cv_cutoff_a"]) / 3.5,
            "termination_kind": "event",
        },
    ]


def _install_startpoint_runtime_cache(simulation, model, parameters, config, pilot, solver):
    from cccv_simulation.step_runtime_cache import StepRuntimeCache, install_step_runtime_cache

    settings = pilot["solver"]
    cache = StepRuntimeCache()
    context_key = StepRuntimeCache.context_key(
        parameter_values=pybamm_parameter_values(parameters),
        log10_7d_parameters=(),
        solver=solver,
        var_pts=settings["var_pts"],
        physics_options={
            "builder": "startpoint_dfn",
            "model_options": {"SEI": "constant", "SEI film resistance": "distributed"},
        },
    )
    steps = list(simulation.experiment.steps)
    specs = _startpoint_step_specs(config, pilot)
    install_step_runtime_cache(
        simulation,
        cache=cache,
        context_key=context_key,
        specs=specs,
        steps=steps,
        max_step_duration="48 hours",
    )


def pybamm_parameter_values(parameters):
    import pybamm

    return pybamm.ParameterValues(parameters)


def _postprocess_dfn_solution(solution, cc_step, cv_step, config, pybamm):
    steps = solution.cycles[0].steps
    if len(steps) != 2:
        raise ForwardModelFailure("CC-CV solution did not retain both steps")
    expected = ["event: " + step.termination[0].get_event_name(step) for step in (cc_step, cv_step)]
    terminations = [getattr(step, "termination", "") for step in steps]
    if terminations != expected:
        raise ForwardModelFailure(f"CC-CV duration/termination incomplete: {terminations}; expected {expected}")
    frames = []
    event_elapsed_s = []
    capacity_offset = float(steps[0]["Discharge capacity [A.h]"].entries[0])
    for step in steps:
        capacity = np.asarray(step["Discharge capacity [A.h]"].entries).ravel()
        step_time = np.asarray(step["Time [s]"].entries, dtype=np.float64).ravel()
        event_elapsed_s.append(float(step_time[-1] - step_time[0]))
        frames.append(pd.DataFrame({
            "time_s": step_time,
            "capacity_state_ah": capacity, "capacity_ah": capacity - capacity_offset,
            "voltage_v": np.asarray(step["Terminal voltage [V]"].entries).ravel(),
            "current_a": -np.asarray(step["Current [A]"].entries).ravel(),
        }))
    trace, observation, omitted = combine_steps(*frames, config)
    terminal_state = np.asarray(steps[-1].y[:, -1], dtype=np.float64).copy()
    return {"trace": trace, "observation": observation,
            "terminal_state": terminal_state,
            "diagnostics": {**trace_diagnostics(trace, config),
                            "algebraic_initialization_status": "solved_as_part_of_completed_DFN",
                            "terminations": terminations, "pybamm_version": pybamm.__version__,
                            "cc_termination_elapsed_s": event_elapsed_s[0],
                            "cv_termination_elapsed_s": event_elapsed_s[1],
                            "encoding_boundary_rows_omitted": omitted,
                            "capacity_state_offset_ah": capacity_offset,
                            "cc_capacity_ah": float(frames[0].capacity_ah.iloc[-1]),
                            "cv_capacity_ah": float(frames[1].capacity_ah.iloc[-1] - frames[1].capacity_ah.iloc[0]),
                            "endpoint_capacity_ah": float(trace.capacity_ah.iloc[-1]),
                            "duration_s": float(trace.time_s.iloc[-1] - trace.time_s.iloc[0])}}


def _run_dfn_uncached(coordinates, config, pilot, profile, pybamm, *, allow_opt_in_solver=False):
    from identification_11d.dfn_11d_runtime_cache import install_runtime_timing

    started = perf_counter()
    try:
        phase_started = perf_counter()
        parameters = snapshot_parameters(coordinates, config)
        parameter_values = pybamm.ParameterValues(parameters)
        profile["parameter_processing_s"] = perf_counter() - phase_started

        phase_started = perf_counter()
        experiment, cc_step, cv_step = build_experiment(pybamm, config, pilot)
        model = pybamm.lithium_ion.DFN(
            options={"SEI": "constant", "SEI film resistance": "distributed"}
        )
        settings = pilot["solver"]
        solver_started = perf_counter()
        solver_class = settings.get("class", "CasadiSolver") if allow_opt_in_solver else "CasadiSolver"
        if solver_class == "CasadiSolver":
            solver = pybamm.CasadiSolver(
                mode=settings["mode"], rtol=settings["rtol"], atol=settings["atol"],
                return_solution_if_failed_early=settings["return_solution_if_failed_early"]
            )
        elif solver_class == "IDAKLUSolver":
            solver = pybamm.IDAKLUSolver(rtol=settings["rtol"], atol=settings["atol"])
        else:
            raise ValueError(f"unsupported 11D solver class: {solver_class}")
        profile["solver_setup_s"] += perf_counter() - solver_started
        simulation = pybamm.Simulation(
            model, parameter_values=parameter_values, experiment=experiment,
            solver=solver, var_pts=settings["var_pts"]
        )
        profile["model_build_and_discretization_s"] += perf_counter() - phase_started

        _install_startpoint_runtime_cache(simulation, model, parameters, config, pilot, solver)
        state = {"active_profile": None}
        install_runtime_timing(simulation, state)
        state["active_profile"] = profile
        build_before = profile["model_build_and_discretization_s"]
        setup_before = profile["solver_setup_s"]
        solve_started = perf_counter()
        try:
            solution = simulation.solve(calc_esoh=False)
        except pybamm.SolverError as error:
            raise ForwardModelFailure(str(error)) from error
        finally:
            solve_wall = perf_counter() - solve_started
            build_during_solve = profile["model_build_and_discretization_s"] - build_before
            setup_during_solve = profile["solver_setup_s"] - setup_before
            profile["integration_s"] += max(
                0.0, solve_wall - build_during_solve - setup_during_solve
            )
            state["active_profile"] = None

        phase_started = perf_counter()
        try:
            return _postprocess_dfn_solution(solution, cc_step, cv_step, config, pybamm)
        finally:
            profile["postprocessing_s"] += perf_counter() - phase_started
    finally:
        _finalize_run_dfn_profile(profile, started)


def _run_dfn_cached(coordinates, config, pilot, profile, pybamm, runtime_cache):
    from identification_11d.dfn_11d_runtime_cache import (
        make_input_parameter_values,
        runtime_context_key,
        validate_runtime_inputs,
        install_runtime_timing,
        input_values_from_physical_parameters,
    )

    started = perf_counter()
    entry = None
    context_key = None
    succeeded = False
    try:
        phase_started = perf_counter()
        # Keep the same prior, OCV, and static-parameter checks as the original path.
        snapshot_parameters(coordinates, config)
        physical_parameters = decode_parameters(coordinates, config)
        inputs = validate_runtime_inputs(
            input_values_from_physical_parameters(physical_parameters)
        )
        template_parameters = make_input_parameter_values(config, pybamm)
        context_key = runtime_context_key(
            parameters=template_parameters, config=config, pilot=pilot, pybamm=pybamm
        )
        profile["parameter_processing_s"] = perf_counter() - phase_started

        def build_runtime():
            runtime = {"timing_state": {"active_profile": None}}
            parameter_started = perf_counter()
            parameter_values = pybamm.ParameterValues(template_parameters)
            parameter_values_s = perf_counter() - parameter_started

            model_started = perf_counter()
            experiment, cc_step, cv_step = build_experiment(pybamm, config, pilot)
            model = pybamm.lithium_ion.DFN(
                options={"SEI": "constant", "SEI film resistance": "distributed"}
            )
            settings = pilot["solver"]
            solver_started = perf_counter()
            solver = pybamm.CasadiSolver(
                mode=settings["mode"], rtol=settings["rtol"], atol=settings["atol"],
                return_solution_if_failed_early=settings["return_solution_if_failed_early"]
            )
            solver_constructor_s = perf_counter() - solver_started
            simulation = pybamm.Simulation(
                model, parameter_values=parameter_values, experiment=experiment,
                solver=solver, var_pts=settings["var_pts"]
            )
            simulation.build_for_experiment(inputs=inputs, solve_kwargs={"calc_esoh": False})
            model_build_s = perf_counter() - model_started
            runtime.update(
                simulation=simulation,
                cc_step=cc_step,
                cv_step=cv_step,
                timing_state=runtime["timing_state"],
                cache_build_profile={
                    "parameter_values_s": parameter_values_s,
                    "model_build_and_discretization_s": model_build_s,
                    "solver_constructor_s": solver_constructor_s,
                },
            )
            install_runtime_timing(simulation, runtime["timing_state"])
            return runtime

        entry, cache_hit = runtime_cache.acquire(context_key, build_runtime)
        profile["cache_hit"] = cache_hit
        profile["cache_key"] = context_key
        build_profile = entry["cache_build_profile"] if not cache_hit else {}
        profile["parameter_processing_s"] += build_profile.get("parameter_values_s", 0.0)
        profile["model_build_and_discretization_s"] += build_profile.get(
            "model_build_and_discretization_s", 0.0
        )
        profile["solver_setup_s"] += build_profile.get("solver_constructor_s", 0.0)

        state = entry["timing_state"]
        state["active_profile"] = profile
        build_before = profile["model_build_and_discretization_s"]
        setup_before = profile["solver_setup_s"]
        solve_started = perf_counter()
        try:
            solution = entry["simulation"].solve(calc_esoh=False, inputs=inputs)
        except pybamm.SolverError as error:
            raise ForwardModelFailure(str(error)) from error
        finally:
            solve_wall = perf_counter() - solve_started
            build_during_solve = profile["model_build_and_discretization_s"] - build_before
            setup_during_solve = profile["solver_setup_s"] - setup_before
            profile["integration_s"] += max(
                0.0, solve_wall - build_during_solve - setup_during_solve
            )
            state["active_profile"] = None

        phase_started = perf_counter()
        try:
            result = _postprocess_dfn_solution(
                solution, entry["cc_step"], entry["cv_step"], config, pybamm
            )
        finally:
            profile["postprocessing_s"] += perf_counter() - phase_started
        succeeded = True
        return result
    finally:
        _finalize_run_dfn_profile(profile, started)
        if not succeeded and entry is not None and context_key is not None:
            runtime_cache.discard(context_key, entry)


def run_dfn(coordinates, config, pilot, *, use_runtime_cache=False, runtime_cache=None, timing=None):
    """Run the registered 11D DFN, optionally reusing an input-parameterized runtime.

    ``use_runtime_cache=False`` is an explicit uncached reference path. The
    default remains uncached until the CPUcompute equivalence gate has passed.
    """
    import pybamm

    profile = _new_run_dfn_profile(timing)
    if use_runtime_cache:
        from identification_11d.dfn_11d_runtime_cache import (
            DEFAULT_DFN_RUNTIME_CACHE,
            DFNRuntimeCache,
        )

        selected_cache = DEFAULT_DFN_RUNTIME_CACHE if runtime_cache is None else runtime_cache
        if not isinstance(selected_cache, DFNRuntimeCache):
            raise TypeError("runtime_cache must be a DFNRuntimeCache instance")
        with selected_cache.exclusive_execution():
            return _run_dfn_cached(coordinates, config, pilot, profile, pybamm, selected_cache)
    return _run_dfn_uncached(coordinates, config, pilot, profile, pybamm)


FAST_FORWARD_OPT_IN_PRESETS = {
    "idaklu_rtol1e-3_atol1e-3_period2s": {
        "solver_class": "IDAKLUSolver", "rtol": 1e-3, "atol": 1e-3, "output_period_s": 2,
    },
    "casadi_safe_rtol1e-3_atol1e-3_period20s": {
        "solver_class": "CasadiSolver", "mode": "safe", "rtol": 1e-3, "atol": 1e-3,
        "output_period_s": 20,
    },
    "idaklu_rtol1e-3_atol1e-3_period20s": {
        "solver_class": "IDAKLUSolver", "rtol": 1e-3, "atol": 1e-3, "output_period_s": 20,
    },
    "idaklu_rtol1e-5_atol1e-6_period2s": {
        "solver_class": "IDAKLUSolver", "rtol": 1e-5, "atol": 1e-6, "output_period_s": 2,
    },
    "idaklu_rtol1e-5_atol1e-6_period20s": {
        "solver_class": "IDAKLUSolver", "rtol": 1e-5, "atol": 1e-6, "output_period_s": 20,
    },
}


def build_fast_opt_in_pilot(pilot, preset_name):
    """Copy the frozen baseline pilot and apply one explicit solver/output preset."""
    if preset_name not in FAST_FORWARD_OPT_IN_PRESETS:
        raise ValueError(f"unknown opt-in forward preset: {preset_name}")
    baseline_solver = pilot.get("solver", {})
    baseline_contract = {
        "class": "CasadiSolver", "mode": "safe", "rtol": 1e-3, "atol": 1e-3,
        "return_solution_if_failed_early": False,
    }
    if (any(baseline_solver.get(key) != value for key, value in baseline_contract.items())
            or pilot.get("output_period_s") != 2
            or not isinstance(baseline_solver.get("var_pts"), dict)):
        raise ValueError("fast opt-in presets require the frozen safe/2 s baseline pilot")

    preset = FAST_FORWARD_OPT_IN_PRESETS[preset_name]
    solver = {"class": preset["solver_class"], "rtol": preset["rtol"],
              "atol": preset["atol"], "var_pts": dict(baseline_solver["var_pts"])}
    if preset["solver_class"] == "CasadiSolver":
        solver.update(mode=preset["mode"], return_solution_if_failed_early=False)
    return {**pilot, "solver": solver, "output_period_s": preset["output_period_s"]}


def run_dfn_fast_opt_in(coordinates, config, pilot, *, preset_name, timing=None):
    """Run one explicitly selected forward-only preset; the default path is unchanged."""
    import pybamm

    fast_pilot = build_fast_opt_in_pilot(pilot, preset_name)
    profile = _new_run_dfn_profile(timing)
    return _run_dfn_uncached(
        coordinates, config, fast_pilot, profile, pybamm, allow_opt_in_solver=True,
    )


def geometry_warnings(coordinates):
    warnings = []
    if coordinates[7] + EPSE_N > 1:
        warnings.append("negative_active_plus_electrolyte_fraction_exceeds_one")
    if coordinates[8] + EPSE_P > 1:
        warnings.append("positive_active_plus_electrolyte_fraction_exceeds_one")
    return warnings


def run_pilot(config, pilot, output_dir, runner=run_dfn, metadata=None):
    output_dir = validate_output_root(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    candidates = draw_candidates(config, pilot)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}_staging_", dir=output_dir.parent) as staging:
        stage = Path(staging)
        report = _write_pilot(config, pilot, stage, candidates, runner, metadata)
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite {output_dir}")
        stage.rename(output_dir)
    return report


def _write_pilot(config, pilot, output_dir, candidates, runner, metadata):
    np.save(output_dir / "candidates_11.npy", candidates)
    (output_dir / "base_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output_dir / "pilot_config.json").write_text(json.dumps(pilot, indent=2) + "\n")
    if metadata is not None:
        (output_dir / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    records, completed_theta, completed_observations = [], [], []
    started = datetime.now(timezone.utc).isoformat()
    fatal = False
    for index, coordinates in enumerate(candidates):
        directory = output_dir / f"sample_{index:03d}"
        directory.mkdir()
        record = {"sample_id": index, "parameters_model_coordinates": coordinates.tolist(),
                  "geometry_warnings": geometry_warnings(coordinates), "training_started": False}
        begin = perf_counter()
        try:
            result = runner(coordinates, config, pilot)
            result["trace"].to_csv(directory / "trace.csv", index=False)
            np.save(directory / "observation_qv.npy", result["observation"])
            record.update(status="completed", **result["diagnostics"])
            completed_theta.append(coordinates)
            completed_observations.append(result["observation"])
        except ForwardModelFailure as error:
            record.update(status="forward_failed", error=str(error))
            (directory / "traceback.txt").write_text(traceback.format_exc())
        except Exception as error:
            record.update(status="configuration_error", error=str(error))
            (directory / "traceback.txt").write_text(traceback.format_exc())
            fatal = True
        record["elapsed_s"] = perf_counter() - begin
        (directory / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
        print(json.dumps({"sample_id": index, "status": record["status"], "elapsed_s": record["elapsed_s"],
                          "error": record.get("error")}), flush=True)
        gc.collect()
        if fatal:
            break
    for index in range(len(records), len(candidates)):
        records.append({"sample_id": index, "status": "not_attempted_configuration_error",
                        "geometry_warnings": geometry_warnings(candidates[index]), "elapsed_s": None})
    if completed_theta:
        np.savez_compressed(output_dir / "completed_forward_samples.npz",
                            theta=np.asarray(completed_theta), observations=np.asarray(completed_observations))
    rows = [{"sample_id": r["sample_id"], "status": r["status"], "elapsed_s": r["elapsed_s"],
             "geometry_warnings": json.dumps(r["geometry_warnings"]), "error": r.get("error")}
            for r in records]
    pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)
    report = {
        "experiment": "SBI_0.1C", "scope": pilot["scope"], "seed": pilot["seed"],
        "status": "aborted_configuration_error" if fatal else "completed_forward_diagnostic",
        "candidate_count": len(candidates),
        "attempted_count": sum(r["status"] != "not_attempted_configuration_error" for r in records),
        "completed_count": len(completed_theta),
        "failed_count": sum(r["status"] == "forward_failed" for r in records),
        "configuration_error_count": int(fatal),
        "not_attempted_count": sum(r["status"] == "not_attempted_configuration_error" for r in records),
        "candidates_with_geometry_warnings": sum(bool(r["geometry_warnings"]) for r in records),
        "replace_failed_candidates": False, "training_started": False, "posterior_generated": False,
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol_spec(config, pilot), "solver": pilot["solver"],
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def solid_inventory_limits(coordinates, config):
    """Charge ceilings for the closed constant-SEI snapshot, not a new prior.

    An electrode's initial solid lithium or vacant sites can limit discharge.
    Passing these ceilings is necessary, not sufficient for a voltage curve fit;
    gradients, polarization and the voltage/current events can terminate earlier.
    """
    values = np.asarray(coordinates, dtype=float)
    if not domain_diagnostics(values, config)["valid"].all():
        raise ValueError("inventory diagnostic requires coordinates in the joint prior domain")
    # LithiumIonParameters.F uses this constant; the spec's rounded FARADAY
    # is not injected into the forward model's fundamental constants.
    faraday = float(pybamm.constants.F.evaluate())
    negative_full = mj1.AREA * mj1.L_N * mj1.CS_MAX_N * faraday / 3600
    positive_full = mj1.AREA * mj1.L_P * mj1.CS_MAX_P * faraday / 3600
    negative = negative_full * values[:, 7] * values[:, 9]
    positive = positive_full * values[:, 8] * (1 - values[:, 10])
    return {"negative_initial_capacity_ah": negative,
            "positive_vacancy_capacity_ah": positive,
            "capacity_ceiling_ah": np.minimum(negative, positive)}


def _physical_qv(observation, config):
    values = np.asarray(observation)
    if (values.shape != (100, 2) or values.dtype != np.float32
            or not np.isfinite(values).all()):
        raise ValueError("expected a finite (100,2) float32 observation")
    protocol = config["protocol"]
    q = values[:, 0].astype(float) * protocol["nominal_capacity_ah"]
    v = values[:, 1].astype(float) * (protocol["upper_voltage_v"] - protocol["lower_voltage_v"]) + protocol["lower_voltage_v"]
    if q[0] != 0 or np.any(np.diff(q) <= 0):
        raise ValueError("observation requires zero start and strictly increasing capacity")
    return q, v


def qv_pair_metrics(measured, simulated, config):
    """Separate Ah and V discrepancies on shared physical capacity, no weighting.

    Use only the measured grid points inside the simulated capacity range. Always
    report that overlap so a short curve cannot masquerade as a full-curve fit.
    No noise model, fit threshold, objective or posterior is defined here.
    """
    q_measured, v_measured = _physical_qv(measured, config)
    q_simulated, v_simulated = _physical_qv(simulated, config)
    common = (q_measured >= q_simulated[0]) & (q_measured <= q_simulated[-1])
    difference = np.interp(q_measured[common], q_simulated, v_simulated) - v_measured[common]
    return {"measured_capacity_ah": float(q_measured[-1]),
            "simulated_capacity_ah": float(q_simulated[-1]),
            "capacity_delta_ah": float(q_simulated[-1] - q_measured[-1]),
            "initial_voltage_delta_v": float(v_simulated[0] - v_measured[0]),
            "voltage_rmse_v": float(np.sqrt(np.mean(difference**2))),
            "mean_voltage_delta_v": float(difference.mean()),
            "common_capacity_point_count": int(common.sum()),
            "common_capacity_point_fraction": float(common.mean()),
            "full_measured_capacity_covered": bool(q_simulated[-1] >= q_measured[-1])}


def qv_residual_components(measured, simulated, config):
    """Expose start/body squared-error contributions without changing the grid."""
    q, v = _physical_qv(measured, config)
    qs, vs = _physical_qv(simulated, config)
    common = (q >= qs[0]) & (q <= qs[-1])
    residual = np.interp(q[common], qs, vs) - v[common]
    squared_sum = float(np.sum(residual**2))
    return {"common_point_count": len(residual),
            "start_voltage_residual_v": float(residual[0]),
            "squared_voltage_error_sum_v2": squared_sum,
            "start_squared_error_fraction": float(residual[0]**2 / squared_sum) if squared_sum else None,
            "remaining_common_voltage_rmse_v": float(np.sqrt(np.mean(residual[1:]**2))) if len(residual) > 1 else None}


def pareto_curve_start_indices(curve_rmse_v, initial_abs_residual_v):
    """Descriptive two-criterion frontier, no weighting or prior conditioning.

    Positive infinity represents an unsupported/unscored candidate. Exact ties
    keep every original identity, ordered by curve RMS, start error, then index.
    """
    curve, start = np.asarray(curve_rmse_v, dtype=float), np.asarray(initial_abs_residual_v, dtype=float)
    if (curve.ndim != 1 or start.shape != curve.shape or np.isnan(curve).any()
            or np.isnan(start).any() or np.any(curve < 0) or np.any(start < 0)):
        raise ValueError("diagnostic coordinates must be equally sized nonnegative vectors")
    indices = np.flatnonzero(np.isfinite(curve) & np.isfinite(start))
    indices = indices[np.lexsort((indices, start[indices], curve[indices]))]
    frontier, best_start, best_curve = [], np.inf, np.inf
    for i in indices:
        if start[i] < best_start:
            frontier.append(i)
            best_start, best_curve = start[i], curve[i]
        elif start[i] == best_start and curve[i] == best_curve:
            frontier.append(i)
    return np.asarray(frontier, dtype=int)
