"""Approved full CC-CV Q/V representation and versioned 11D prior decoding."""

import json
from pathlib import Path

import numpy as np

from calibration.sbi_0p1c_prior import PHYSICAL_PRIOR, domain_diagnostics, validate_prior


def load_config(path):
    config = json.loads(Path(path).read_text())
    if (config["experiment"] != "SBI_0.1C"
            or config["observation"]["shape"] != [100, 2]
            or config["observation"]["points"] != 100
            or config["observation"]["dtype"] != "float32"
            or config["observation"]["channels"] != ["Q_Ah/3.5", "(V_V-2.5)/1.7"]
            or config["observation"]["network_flattened_dimension"] != 200
            or any(config["observation"][key] is not False for key in
                   ("time_reconstructed", "experimental_noise_added", "clipping"))
            or config["protocol"]["mode"] != "CC-CV"):
        raise ValueError("unexpected independent SBI_0.1C contract")
    validate_prior(config)
    return config


def encode_qv(capacity_ah, voltage_v, config):
    """Interpolate the full source Q/V record; never invent time or rescale its capacity."""
    q = np.asarray(capacity_ah, dtype=float)
    v = np.asarray(voltage_v, dtype=float)
    if (q.ndim != 1 or v.shape != q.shape or len(q) < 2
            or not np.isfinite(q).all() or not np.isfinite(v).all()):
        raise ValueError("Q/V must be finite equally sized 1D arrays")
    if q[0] != 0 or np.any(np.diff(q) <= 0):
        raise ValueError("full Q/V requires zero capacity start and strictly increasing capacity")
    protocol = config["protocol"]
    q_grid = np.linspace(0, q[-1], config["observation"]["points"])
    v_grid = np.interp(q_grid, q, v)
    observation = np.column_stack((
        q_grid / protocol["nominal_capacity_ah"],
        (v_grid - protocol["lower_voltage_v"])
        / (protocol["upper_voltage_v"] - protocol["lower_voltage_v"]),
    ))
    return observation.astype(np.float32)


def decode_parameters(coordinates, config):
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
