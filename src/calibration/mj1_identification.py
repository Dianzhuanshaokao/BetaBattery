"""Production input/output contracts for fixed-model MJ1 SBI; never trains or samples."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibration.vito_observation import CANDIDATE_SBI_C_RATES, resample_observation_100
from data_ingestion.vito_compact import read_cell, measurement_curves


@dataclass
class PreparedInput:
    inference: np.ndarray
    blind: np.ndarray
    report: dict


def _observation(curve, record):
    rows = curve.source_row.to_numpy()
    if not np.array_equal(
        rows, np.arange(int(record.source_row_start), int(record.source_row_end) + 1)
    ):
        raise ValueError("source row gap, duplicate or wrong order")
    if not curve.measurement_id.eq(record.measurement_id).all():
        raise ValueError("measurement identity mismatch")
    t = curve.time_s.to_numpy(dtype=float)
    v = curve.voltage_v.to_numpy(dtype=float)
    i = curve.current_a.to_numpy(dtype=float)
    if len(t) < 2 or not all(np.isfinite(x).all() for x in [t, v, i]):
        raise ValueError("nonfinite or short curve")
    if np.any(np.diff(t) < 0) or t[-1] <= t[0]:
        raise ValueError("invalid time axis")
    if np.any(i >= 0):
        raise ValueError("not a continuous discharge")
    median = float(np.median(i))
    platform = np.abs(i - median) <= abs(median) * 0.05
    indices = np.flatnonzero(platform)
    if (
        platform.mean() < 0.9
        or not len(indices)
        or not platform[indices[0] : indices[-1] + 1].all()
    ):
        raise ValueError("internal current change: not a continuous CC platform")
    rate = abs(median) / 3.5
    if not any(abs(rate - target) <= target * 0.05 for target in CANDIDATE_SBI_C_RATES):
        raise ValueError("rate outside current candidate contract")
    if v[-1] > 2.6 or np.ptp(v) <= 0:
        raise ValueError("incomplete discharge endpoint")
    observation = resample_observation_100(curve)
    return observation, dict(
        measurement_id=int(record.measurement_id),
        source_rows=[int(rows[0]), int(rows[-1])],
        point_count=len(curve),
        current_a=median,
        c_rate=rate,
        duration_s=float(t[-1] - t[0]),
        full_charge_basis="canonical_measurement_qualification",
    )


def prepare_input(cell_dir: Path, provenance: dict) -> PreparedInput:
    tables, meta = read_cell(cell_dir)
    if meta["protocol"].get("ambient_temperature_k") != 298.15:
        raise ValueError("only VITO 25C is in scope")
    candidates = tables["sbi"][
        tables["sbi"].sbi_status.eq("training_protocol_unverified")
    ].sort_values("source_row_start")
    if len(candidates) < 2:
        raise ValueError("fewer than two independently qualified CC measurements")
    first, second = list(candidates.iloc[:2].itertuples())
    if (
        first.measurement_id == second.measurement_id
        or first.source_row_end >= second.source_row_start
    ):
        raise ValueError("inference and blind source rows overlap")
    curves = measurement_curves(
        cell_dir, [int(first.measurement_id), int(second.measurement_id)]
    )
    inference, inf_report = _observation(curves[int(first.measurement_id)], first)
    blind, blind_report = _observation(curves[int(second.measurement_id)], second)
    rates = provenance.get("rate_contract", {})
    blockers = []
    if rates.get("training_protocol_status") != "verified":
        blockers.append("training_protocol_unverified")
    validated = rates.get("validated_c_rates", [])
    if any(
        not any(abs(r["c_rate"] - x) <= x * 0.05 for x in validated)
        for r in [inf_report, blind_report]
    ):
        blockers.append("rate_support_unverified")
    if (
        provenance.get("preprocessing_contract", {}).get(
            "author_implementation_verified"
        )
        is not True
    ):
        blockers.append("author_preprocessing_unverified")
    if (
        provenance.get("deployment_contract", {}).get("sampling_protocol_status")
        != "verified"
    ):
        blockers.append("sampling_configuration_unverified")
    blockers.append("sampling_backend_not_enabled_in_this_increment")
    report = dict(
        cell_id=int(meta["cell_id"]),
        source_sha256=meta["preprocessing"]["source_sha256"],
        input_status="prepared_from_canonical_measurements",
        inference=inf_report,
        blind=blind_report,
        observation_shape=[1, 100],
        observation_dtype="float32",
        experimental_noise_added=False,
        rated_capacity_ah=3.5,
        dod=1.0,
        time_normalization="t/(3600*3.5/abs(I))",
        voltage_normalization="(V-2.5)/1.7",
        freshness_status=meta.get("diagnostic_reference", {}).get(
            "kind", "not_verified"
        ),
        posterior_ready=False,
        blind_used_for_conditioning=False,
        sampling_blockers=blockers,
        posterior_predictive_status="not_performed",
    )
    return PreparedInput(inference, blind, report)


def posterior_statistics(samples, prior_low, prior_high):
    """Validate the formal 50k x 11 model-coordinate contract; never clip draws."""
    x = np.asarray(samples)
    lo = np.asarray(prior_low, float)
    hi = np.asarray(prior_high, float)
    if (
        x.shape != (50000, 11)
        or not np.issubdtype(x.dtype, np.floating)
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "posterior must contain 50000 x 11 finite floating-point samples"
        )
    if (
        lo.shape != (11,)
        or hi.shape != (11,)
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or np.any(lo >= hi)
    ):
        raise ValueError("invalid prior bounds")
    if np.any(x < lo) or np.any(x > hi):
        raise ValueError("posterior samples outside prior support")
    x = x.astype(np.float64)
    std = x.std(axis=0, ddof=1)
    cov = np.cov(x, rowvar=False)
    denominator = np.outer(std, std)
    correlation = np.divide(
        cov, denominator, out=np.full((11, 11), np.nan), where=denominator > 0
    )
    return dict(
        sample_count=50000,
        parameter_dimension=11,
        parameter_space="model_prior_coordinates",
        mean=x.mean(axis=0).tolist(),
        std=std.tolist(),
        covariance=cov.tolist(),
        quantile_levels=[0.025, 0.05, 0.5, 0.95, 0.975],
        quantiles=np.quantile(x, [0.025, 0.05, 0.5, 0.95, 0.975], axis=0).tolist(),
        correlation=[
            [float(v) if np.isfinite(v) else None for v in row] for row in correlation
        ],
        zero_variance_dimensions=np.flatnonzero(std == 0).tolist(),
        posterior_predictive_status="not_performed",
    )
