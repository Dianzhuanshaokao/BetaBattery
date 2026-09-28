"""Approved full CC-CV Q/V representation and independent author-prior baseline."""

import json
from pathlib import Path

import numpy as np

from configs.cell_specs.lg_mj1_spec import PARAMS_LOG_FLAG


def load_config(path):
    config = json.loads(Path(path).read_text())
    parameters = config["prior"]["parameters"]
    if (config["experiment"] != "SBI_0.1C"
            or [p["name"] for p in parameters] != list(PARAMS_LOG_FLAG)
            or [int(p["log10"]) for p in parameters] != list(PARAMS_LOG_FLAG.values())
            or config["observation"]["shape"] != [100, 2]
            or config["protocol"]["mode"] != "CC-CV"):
        raise ValueError("unexpected independent SBI_0.1C contract")
    bounds = np.array([[p["low"], p["high"]] for p in parameters], dtype=float)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("prior bounds must be finite and ordered")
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
    bounds = np.array([[p["low"], p["high"]] for p in parameters], dtype=float)
    if np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
        raise ValueError("parameter coordinates outside this new model's prior")
    result = values.copy()
    logs = np.array([p["log10"] for p in parameters], dtype=bool)
    result[logs] = 10 ** result[logs]
    return result
