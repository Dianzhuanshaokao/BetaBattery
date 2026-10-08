"""Bounded, diagnostic-only prior-predictive DFN trials; no posterior or training."""

from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter
import tempfile
import traceback

import numpy as np
import pandas as pd

from calibration.sbi_0p1c_observation import encode_qv
from calibration.sbi_0p1c_prior import PHYSICAL_PRIOR, domain_diagnostics, sample_prior
from calibration.sbi_0p1c_initial_state import snapshot_parameters
from configs.cell_specs.lg_mj1_spec import EPSE_N, EPSE_P


class ForwardModelFailure(RuntimeError):
    """One candidate failed its forward solve or complete-observation contract."""


def draw_candidates(config, pilot):
    if not pilot["approved"] or pilot["replace_failed_candidates"] or pilot["training_allowed"]:
        raise ValueError("expected an approved diagnostic-only, no-refill pilot budget")
    if pilot.get("sampling") == "fixed_diagnostic_design":
        values = np.asarray(pilot["candidate_coordinates"], dtype=float)
        if (config["prior"]["kind"] != PHYSICAL_PRIOR or pilot["candidate_count"] < 1
                or values.shape != (pilot["candidate_count"], 11)
                or not domain_diagnostics(values, config)["valid"].all()):
            raise ValueError("fixed diagnostic coordinates must match count and joint physical domain")
        digest = hashlib.sha256(values.astype("<f8").tobytes()).hexdigest()
        if digest != pilot["candidate_coordinates_sha256"]:
            raise ValueError("fixed diagnostic coordinates hash changed since approval")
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


def run_dfn(coordinates, config, pilot):
    import pybamm

    parameters = snapshot_parameters(coordinates, config)
    experiment, cc_step, cv_step = build_experiment(pybamm, config, pilot)
    model = pybamm.lithium_ion.DFN(options={"SEI": "constant", "SEI film resistance": "distributed"})
    settings = pilot["solver"]
    solver = pybamm.CasadiSolver(mode=settings["mode"], rtol=settings["rtol"], atol=settings["atol"],
                                return_solution_if_failed_early=settings["return_solution_if_failed_early"])
    simulation = pybamm.Simulation(model, parameter_values=pybamm.ParameterValues(parameters),
                                   experiment=experiment, solver=solver, var_pts=settings["var_pts"])
    try:
        solution = simulation.solve(calc_esoh=False)
    except pybamm.SolverError as error:
        raise ForwardModelFailure(str(error)) from error
    steps = solution.cycles[0].steps
    if len(steps) != 2:
        raise ForwardModelFailure("CC-CV solution did not retain both steps")
    expected = ["event: " + step.termination[0].get_event_name(step) for step in (cc_step, cv_step)]
    terminations = [getattr(step, "termination", "") for step in steps]
    if terminations != expected:
        raise ForwardModelFailure(f"CC-CV duration/termination incomplete: {terminations}; expected {expected}")
    frames = []
    capacity_offset = float(steps[0]["Discharge capacity [A.h]"].entries[0])
    for step in steps:
        capacity = np.asarray(step["Discharge capacity [A.h]"].entries).ravel()
        frames.append(pd.DataFrame({
            "time_s": np.asarray(step["Time [s]"].entries).ravel(),
            "capacity_state_ah": capacity, "capacity_ah": capacity - capacity_offset,
            "voltage_v": np.asarray(step["Terminal voltage [V]"].entries).ravel(),
            "current_a": -np.asarray(step["Current [A]"].entries).ravel(),
        }))
    trace, observation, omitted = combine_steps(*frames, config)
    return {"trace": trace, "observation": observation,
            "diagnostics": {**trace_diagnostics(trace, config),
                            "algebraic_initialization_status": "solved_as_part_of_completed_DFN",
                            "terminations": terminations, "pybamm_version": pybamm.__version__,
                            "encoding_boundary_rows_omitted": omitted,
                            "capacity_state_offset_ah": capacity_offset,
                            "cc_capacity_ah": float(frames[0].capacity_ah.iloc[-1]),
                            "cv_capacity_ah": float(frames[1].capacity_ah.iloc[-1] - frames[1].capacity_ah.iloc[0]),
                            "endpoint_capacity_ah": float(trace.capacity_ah.iloc[-1]),
                            "duration_s": float(trace.time_s.iloc[-1] - trace.time_s.iloc[0])}}


def geometry_warnings(coordinates):
    warnings = []
    if coordinates[7] + EPSE_N > 1:
        warnings.append("negative_active_plus_electrolyte_fraction_exceeds_one")
    if coordinates[8] + EPSE_P > 1:
        warnings.append("positive_active_plus_electrolyte_fraction_exceeds_one")
    return warnings


def run_pilot(config, pilot, output_dir, runner=run_dfn, metadata=None):
    output_dir = Path(output_dir)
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
