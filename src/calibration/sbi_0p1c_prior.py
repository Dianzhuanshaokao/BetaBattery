"""Author-coordinate uniform box conditioned on fixed MJ1 geometry and OCV."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import numpy as np
import pybamm

from configs.cell_specs import lg_mj1_spec as mj1
from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from degradation.initialization import mj1_runtime_parameters


AUTHOR_BOX = "independent_uniform_in_model_coordinates"
PHYSICAL_PRIOR = "joint_uniform_conditioned_author_box"
INITIAL_STATE = {
    "kind": "quasi_equilibrium_effective_RPT_snapshot",
    "uniform_solid_concentrations": "c_s_max*theta",
    "electrolyte_concentration_mol_m3": mj1.C_E_TYP,
    "temperature_k": 298.15,
    "potentials": "DFN_algebraic_system_under_discharge_current",
    "initial_soc_override": False, "preparation_history_reconstructed": False,
}


def validate_prior(config):
    prior = config["prior"]
    parameters = prior["parameters"]
    if ([p["name"] for p in parameters] != list(mj1.PARAMS_LOG_FLAG)
            or [p["log10"] for p in parameters] != list(map(bool, mj1.PARAMS_LOG_FLAG.values()))):
        raise ValueError("unexpected 11D prior coordinates")
    bounds = np.array([[p["low"], p["high"]] for p in parameters], dtype=float)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("prior bounds must be finite and ordered")
    if prior["kind"] == AUTHOR_BOX:
        return bounds
    expected = np.array(list(mj1.PARAMS_LOG.values()), dtype=float)
    expected[7, 1] = 1 - mj1.EPSE_N
    expected[8, 1] = 1 - mj1.EPSE_P
    model_hash = hashlib.sha256(Path(mj1.__file__).read_bytes()).hexdigest()
    fixed_protocol = {"temperature_k": 298.15, "nominal_capacity_ah": mj1.CAPA_NOM,
                      "discharge_c_rate": 0.1, "discharge_current_a": 0.35,
                      "lower_voltage_v": mj1.V_CUT_LB, "upper_voltage_v": mj1.V_CUT_UB,
                      "mode": "CC-CV", "cv_current_cutoff_a": 0.175}
    if (prior["kind"] != PHYSICAL_PRIOR or prior.get("version") != 1
            or not np.array_equal(bounds, expected)
            or prior.get("ocv_bounds_v") != [mj1.V_CUT_LB, mj1.V_CUT_UB]
            or prior.get("fixed_model_sha256") != model_hash
            or config.get("initial_state") != INITIAL_STATE
            or any(config["protocol"].get(key) != value for key, value in fixed_protocol.items())):
        raise ValueError("unexpected physical prior definition/version or fixed MJ1 model")
    return bounds


def domain_diagnostics(coordinates, config):
    """Report independent rejection reasons; never mutate or clip coordinates."""
    bounds = validate_prior(config)
    values = np.asarray(coordinates, dtype=float)
    if values.ndim != 2 or values.shape[1] != 11:
        raise ValueError("expected an N by 11 model-coordinate matrix")
    finite = np.isfinite(values).all(axis=1)
    outside_box = finite & np.any((values < bounds[:, 0]) | (values > bounds[:, 1]), axis=1)
    outside_geometry = finite & ((values[:, 7] + mj1.EPSE_N > 1)
                                 | (values[:, 8] + mj1.EPSE_P > 1))
    ocv = np.full(len(values), np.nan)
    if finite.any():
        ocv[finite] = (mj1.cathode_ocp_mj1(pybamm.Array(values[finite, 10]))
                       - mj1.anode_ocp_mj1(pybamm.Array(values[finite, 9]))).evaluate().ravel()
    outside_ocv = finite & (~np.isfinite(ocv) | (ocv < mj1.V_CUT_LB) | (ocv > mj1.V_CUT_UB))
    return {"valid": finite & ~outside_box & ~outside_geometry & ~outside_ocv,
            "nonfinite": ~finite, "outside_box": outside_box,
            "outside_geometry": outside_geometry, "outside_ocv": outside_ocv, "ocv_v": ocv}


def decode_parameters(coordinates, config):
    """Decode the registered 11D model coordinates after checking their prior domain."""
    parameters = config["prior"]["parameters"]
    values = np.asarray(coordinates, dtype=float)
    if values.shape != (11,) or not np.isfinite(values).all():
        raise ValueError("expected a finite 11D model-coordinate vector")
    bounds = validate_prior(config)
    if np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
        raise ValueError("parameter coordinates outside this new model's prior")
    if config["prior"]["kind"] == PHYSICAL_PRIOR:
        domain = domain_diagnostics(values[None, :], config)
        if not domain["valid"][0]:
            raise ValueError("parameter coordinates outside joint geometry/OCV prior domain")
    result = values.copy()
    logs = np.array([p["log10"] for p in parameters], dtype=bool)
    result[logs] = 10 ** result[logs]
    return result


def sample_prior(config, count, *, seed=None, rng=None, max_proposals=None):
    """Joint rejection from the geometry-restricted box, with a finite draw budget.

    Restricting the two independent geometry coordinates is exactly equivalent to
    rejecting them from the author box. Both theta are still proposed jointly.
    Statistics include every proposal in the final RNG batch, including unused
    accepted proposals; the returned matrix is the first `count` accepted rows.
    """
    bounds = validate_prior(config)
    if config["prior"]["kind"] != PHYSICAL_PRIOR:
        raise ValueError("sample_prior requires the versioned physical prior")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("count must be a positive integer")
    if max_proposals is None:
        max_proposals = 100 * count
    if (isinstance(max_proposals, bool) or not isinstance(max_proposals, (int, np.integer))
            or max_proposals < count):
        raise ValueError("max_proposals must be an integer at least count")
    if seed is not None and rng is not None:
        raise ValueError("provide seed or rng, not both")
    generator = np.random.default_rng(seed) if rng is None else rng
    if not isinstance(generator, np.random.Generator):
        raise ValueError("rng must be a NumPy Generator")
    report = {"seed": seed, "bit_generator": type(generator.bit_generator).__name__,
              "rng_state_before": generator.bit_generator.state,
              "requested_count": int(count), "max_proposals": int(max_proposals),
              "proposals_drawn": 0, "accepted_proposals": 0,
              "rejected_ocv": 0, "rejected_geometry": 0, "rejected_box": 0,
              "rejected_nonfinite": 0, "solver_success_conditioned": False,
              "sampling": "joint_rejection_from_geometry_restricted_author_box"}
    accepted = []
    while report["proposals_drawn"] < max_proposals:
        size = min(4096, max_proposals - report["proposals_drawn"])
        proposals = generator.uniform(bounds[:, 0], bounds[:, 1], (size, 11))
        domain = domain_diagnostics(proposals, config)
        accepted.append(proposals[domain["valid"]])
        report["proposals_drawn"] += size
        report["accepted_proposals"] += int(domain["valid"].sum())
        for reason, key in (("ocv", "outside_ocv"), ("geometry", "outside_geometry"),
                            ("box", "outside_box"), ("nonfinite", "nonfinite")):
            report[f"rejected_{reason}"] += int(domain[key].sum())
        if report["accepted_proposals"] >= count:
            report["proposal_acceptance_fraction"] = report["accepted_proposals"] / report["proposals_drawn"]
            report["rng_state_after"] = generator.bit_generator.state
            return np.concatenate(accepted)[:count], report
    raise ValueError(f"proposal budget exhausted: accepted {report['accepted_proposals']}/{count} "
                     f"after {max_proposals} proposals; rejected_ocv={report['rejected_ocv']}; "
                     "prior unchanged, no clipping or refill")


def _mapped_parameters(coordinates, config):
    physical = decode_parameters(coordinates, config)
    parameters = mj1_runtime_parameters(get_base_params_mj1(physical))
    parameters.update({"Current function [A]": config["protocol"]["discharge_current_a"],
                       "Ambient temperature [K]": config["protocol"]["temperature_k"],
                       "Initial temperature [K]": config["protocol"]["temperature_k"]})
    return parameters


def validate_initial_state(parameters, coordinates, config):
    """Check fixed scalars, uniform concentrations and the R_f/5nm mapping."""
    expected = _mapped_parameters(coordinates, config)
    for name, value in expected.items():
        if callable(value):
            continue
        actual = parameters.get(name)
        if (not isinstance(actual, (int, float, np.number)) or not np.isfinite(actual)
                or not np.isclose(actual, value, rtol=1e-12, atol=0)):
            raise ValueError(f"initial state parameter mapping changed: {name}")
    for electrode in ("Negative", "Positive"):
        name = f"{electrode} electrode OCP [V]"
        if parameters.get(name) is not expected[name]:
            raise ValueError(f"initial state fixed OCP changed: {name}")
    ocv = domain_diagnostics(np.asarray(coordinates)[None, :], config)["ocv_v"][0]
    return {"status": "static_mapping_validated_not_solved", "ocv_v": float(ocv),
            "uniform_concentrations": True, "algebraic_initialization_solved": False,
            "initial_soc_overridden": False, "preparation_history_reconstructed": False,
            "potential_initialization": "DFN_algebraic_system_under_discharge_current"}


def snapshot_parameters(coordinates, config):
    parameters = _mapped_parameters(coordinates, config)
    validate_initial_state(parameters, coordinates, config)
    return parameters


def prepare_prior(config_path, count, seed, output_root, max_proposals=None):
    """Publish mathematical draws and static checks; no forward or posterior."""
    from calibration.sbi_0p1c_observation import load_config, sha256, validate_output_root

    config = load_config(config_path)
    output_root = validate_output_root(output_root)
    target = output_root / "prior"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    coordinates, sampling = sample_prior(config, count, seed=seed, max_proposals=max_proposals)
    domain = domain_diagnostics(coordinates, config)
    for sample in coordinates:
        snapshot_parameters(sample, config)
    report = {
        "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "mathematical_prior_and_static_mapping_validated_not_solved",
        "prior_kind": config["prior"]["kind"], "prior_version": config["prior"]["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": {"numpy": np.__version__, "pybamm": pybamm.__version__},
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                        ("sbi_0p1c_prior.py", "sbi_0p1c_observation.py")},
        "prior": config["prior"], "config_sha256": sha256(config_path),
        "author_source_status": "registered_provenance_not_read_at_runtime",
        "sampling": sampling, "candidate_count": len(coordinates),
        "static_mapping_checked_count": len(coordinates),
        "ocv_range_v": [float(domain["ocv_v"].min()), float(domain["ocv_v"].max())],
        "algebraic_initialization_solved": False, "simulation_started": False,
        "training_started": False, "posterior_generated": False,
        "compute_budget": config["compute_budget"],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prior_staging_", dir=output_root) as staging:
        stage = Path(staging)
        np.save(stage / "candidates_11.npy", coordinates)
        report["candidates_sha256"] = sha256(stage / "candidates_11.npy")
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return report
