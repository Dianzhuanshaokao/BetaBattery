"""Joule Q-V observation registration, external arbitrary-RPT loading, and RPT references."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

from project_paths import PROJECT_ROOT


NOMINAL_CAPACITY_AH = 3.5
LOWER_VOLTAGE_V = 2.5
UPPER_VOLTAGE_V = 4.2
QV_POINTS = 100
CC_CV_BOUNDARY_TOLERANCE_AH = 1e-12
FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED = {
    "0.1C": list(range(1, 18)),
    "0.5C": list(range(18, 35)),
}
_DATE_PATH_COMPONENT = re.compile(r"20\d{2}(?:[-_]?\d{2}){2}")


def validate_output_root(path: str | Path) -> Path:
    """Refuse date-stamped run identifiers in output path components."""
    output = Path(path)
    if any(_DATE_PATH_COMPONENT.search(part) for part in output.parts):
        raise ValueError(f"date-like output path component is forbidden: {output}")
    return output


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path, *, prior_validator=None) -> dict[str, Any]:
    """Load and validate an 11D SBI_0.1C prior/observation contract."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        config["experiment"] != "SBI_0.1C"
        or config["observation"]["shape"] != [100, 2]
        or config["observation"]["points"] != 100
        or config["observation"]["dtype"] != "float32"
        or config["observation"]["channels"] != ["Q_Ah/3.5", "(V_V-2.5)/1.7"]
        or config["observation"]["network_flattened_dimension"] != 200
        or any(
            config["observation"][key] is not False
            for key in ("time_reconstructed", "experimental_noise_added", "clipping")
        )
        or config["protocol"]["mode"] != "CC-CV"
    ):
        raise ValueError("unexpected independent SBI_0.1C contract")
    validator = prior_validator
    if validator is None:
        from identification_11d.sbi_0p1c_prior import validate_prior

        validator = validate_prior
    validator(config)
    return config


def encode_qv(capacity_ah: Any, voltage_v: Any, config: Mapping[str, Any] | None = None) -> np.ndarray:
    """Interpolate a full 0.1C Q-V curve onto 100 points in [Q_Ah/3.5, (V-2.5)/1.7] float32.

    Never invents time, adds synthetic noise, clips, or normalizes Q by its own end capacity.
    """
    q = np.asarray(capacity_ah, dtype=float)
    v = np.asarray(voltage_v, dtype=float)
    if (
        q.ndim != 1
        or v.shape != q.shape
        or len(q) < 2
        or not np.isfinite(q).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Q/V must be finite equally sized 1D arrays")
    if q[0] != 0 or np.any(np.diff(q) <= 0):
        raise ValueError("full Q/V requires zero capacity start and strictly increasing capacity")
    if config is not None:
        protocol = config["protocol"]
        points = int(config["observation"]["points"])
        nom_cap = float(protocol["nominal_capacity_ah"])
        v_low = float(protocol["lower_voltage_v"])
        v_span = float(protocol["upper_voltage_v"]) - v_low
    else:
        points = QV_POINTS
        nom_cap = NOMINAL_CAPACITY_AH
        v_low = LOWER_VOLTAGE_V
        v_span = UPPER_VOLTAGE_V - LOWER_VOLTAGE_V
    q_grid = np.linspace(0.0, float(q[-1]), points)
    v_grid = np.interp(q_grid, q, v)
    observation = np.column_stack((q_grid / nom_cap, (v_grid - v_low) / v_span))
    return observation.astype(np.float32)


def concatenate_cc_cv_discharge_steps(
    step_results: Sequence[Mapping[str, Any]],
    *,
    boundary_tolerance_ah: float = CC_CV_BOUNDARY_TOLERANCE_AH,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Join accepted CC/CV discharge segments across their shared boundary event."""
    if not step_results:
        raise ValueError("CC-CV discharge requires at least one accepted step")
    tolerance = float(boundary_tolerance_ah)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("boundary_tolerance_ah must be finite and non-negative")
    q_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    boundary_deltas: list[float] = []
    previous_q: float | None = None
    for index, step in enumerate(step_results):
        try:
            q = np.asarray(step["discharge_capacity_ah"], dtype=np.float64)
            v = np.asarray(step["terminal_voltage_v"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CC-CV step {index} is missing Q-V arrays") from exc
        if (
            q.ndim != 1
            or q.size < 2
            or v.shape != q.shape
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError(f"CC-CV step {index} must contain finite paired one-dimensional Q-V arrays")
        if np.any(np.diff(q) <= 0):
            raise ValueError(f"discharge capacity is not strictly increasing within CC-CV step {index}")
        if previous_q is not None:
            delta = float(q[0] - previous_q)
            boundary_deltas.append(delta)
            if abs(delta) > tolerance:
                raise ValueError(
                    f"CC-CV boundary Q discontinuity {delta:.17g} Ah exceeds {tolerance:.17g} Ah"
                )
            q = q[1:]
            v = v[1:]
        if q.size:
            q_parts.append(q)
            v_parts.append(v)
            previous_q = float(q[-1])
    if not q_parts:
        raise ValueError("CC-CV discharge has no Q-V points after boundary reconciliation")
    capacity = np.concatenate(q_parts)
    voltage = np.concatenate(v_parts)
    if np.any(np.diff(capacity) <= 0):
        raise ValueError("concatenated CC-CV discharge capacity is not strictly increasing")
    metadata = {
        "shared_boundary_count": len(boundary_deltas),
        "boundary_q_delta_ah": boundary_deltas,
        "max_abs_roundoff_ah": max((abs(value) for value in boundary_deltas), default=0.0),
        "tolerance_ah": tolerance,
        "reconciled_samples": len(boundary_deltas),
    }
    return capacity, voltage, metadata


def resample_qv(capacity: np.ndarray, voltage: np.ndarray, points: int = 10) -> np.ndarray:
    """Resample a discharge Q-V curve onto normalized discharged capacity grid."""
    q = np.asarray(capacity, dtype=np.float64)
    v = np.asarray(voltage, dtype=np.float64)
    if (
        q.ndim != 1
        or v.shape != q.shape
        or q.size < 2
        or not np.isfinite(q).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Q-V arrays must be finite, equally sized and non-empty")
    if np.any(np.diff(q) <= 0):
        raise ValueError("Q-V capacity must be strictly increasing")
    normalized = (q - q[0]) / (q[-1] - q[0])
    grid = np.linspace(0.0, 1.0, int(points))
    return np.interp(grid, normalized, v)


def load_observation_qv(data_dir: Path, *, cell_id: int, rpt_cycle: int) -> np.ndarray:
    """Load and validate an encoded float32 (100, 2) Joule RPT Q-V observation."""
    path = Path(data_dir) / "LG_MJ1/observations" / f"cell_{cell_id}/rpt_{rpt_cycle}/observation_qv.npy"
    if not path.is_file():
        raise FileNotFoundError(f"missing encoded RPT Q-V observation: {path}")
    values = np.load(path, allow_pickle=False)
    if values.shape != (100, 2) or values.dtype != np.float32:
        raise ValueError(
            f"cell {cell_id} / RPT{rpt_cycle} observation must be float32 (100, 2), got {values.dtype} {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"cell {cell_id} / RPT{rpt_cycle} observation contains non-finite values")
    return values


def load_external_rpt_qv(
    source: str | Path | np.ndarray | Mapping[str, Any],
    *,
    prior_config: Mapping[str, Any] | None = None,
    capacity_unit: str = "auto",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load or encode arbitrary external RPT 0.1C Q-V input into canonical float32 (100, 2).

    Accepts:
    - in-memory numpy arrays: encoded ``(100, 2)`` (in normalized ``[Q/3.5, (V-2.5)/1.7]``)
      or raw ``(N, 2)`` ``(capacity_ah, voltage_v)`` when ``N >= 2`` and column 0 looks like
      physical capacity or if array is already `(100, 2)` normalized;
    - mappings with ``encoded_qv`` OR raw ``capacity_ah`` + ``voltage_v`` (or ``q_ah``/``v_v``);
    - paths to ``.npy``, ``.npz``, ``.json``, or ``.csv`` files.
    """
    unit = str(capacity_unit).lower()
    if unit not in {"auto", "ah", "mah"}:
        raise ValueError(f"capacity_unit must be 'auto', 'ah', or 'mah', got {capacity_unit!r}")

    def _encode_raw_pair(q_arr: np.ndarray, v_arr: np.ndarray, *, origin: str) -> tuple[np.ndarray, dict[str, Any]]:
        q = np.asarray(q_arr, dtype=np.float64).reshape(-1)
        v = np.asarray(v_arr, dtype=np.float64).reshape(-1)
        if q.shape != v.shape or q.size < 2:
            raise ValueError(f"raw RPT Q-V arrays must have matching length >= 2, got {q.shape} and {v.shape}")
        applied_unit = unit
        if unit == "mah" or (unit == "auto" and float(np.nanmax(q)) > 10.0):
            q = q / 1000.0
            applied_unit = "mAh_to_Ah"
        else:
            applied_unit = "Ah"
        if abs(float(q[0])) <= 1e-12 and float(q[0]) != 0.0:
            q = q.copy()
            q[0] = 0.0
        encoded = encode_qv(q, v, prior_config)
        return encoded, {
            "origin": origin,
            "input_format": "raw_qv_pair",
            "capacity_unit_applied": applied_unit,
            "raw_point_count": int(q.size),
            "discharge_capacity_ah": float(q[-1]),
            "start_voltage_v": float(v[0]),
            "end_voltage_v": float(v[-1]),
        }

    if isinstance(source, Mapping):
        if "encoded_qv" in source or "observation_qv" in source:
            raw_enc = np.asarray(source.get("encoded_qv", source.get("observation_qv")), dtype=np.float32)
            if raw_enc.shape != (100, 2) or not np.isfinite(raw_enc).all():
                raise ValueError(f"encoded_qv mapping entry must be finite (100, 2), got {raw_enc.shape}")
            return raw_enc, {
                "origin": "mapping",
                "input_format": "encoded_100x2",
                "discharge_capacity_ah": float(raw_enc[-1, 0]) * NOMINAL_CAPACITY_AH,
            }
        q_val = source.get("capacity_ah", source.get("q_ah", source.get("Q")))
        v_val = source.get("voltage_v", source.get("v_v", source.get("V")))
        if q_val is None or v_val is None:
            raise ValueError("RPT mapping input must provide encoded_qv or capacity_ah + voltage_v")
        return _encode_raw_pair(np.asarray(q_val), np.asarray(v_val), origin="mapping")

    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
            raise ValueError(f"numpy RPT Q-V array must be finite (N, 2) with N>=2, got {arr.shape}")
        if arr.shape == (100, 2) and float(arr[-1, 0]) <= 1.25 and float(np.max(arr[:, 1])) <= 1.25:
            enc = arr.astype(np.float32, copy=False)
            return enc, {
                "origin": "ndarray",
                "input_format": "encoded_100x2",
                "discharge_capacity_ah": float(enc[-1, 0]) * NOMINAL_CAPACITY_AH,
            }
        return _encode_raw_pair(arr[:, 0], arr[:, 1], origin="ndarray")

    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"external RPT Q-V file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        enc, meta = load_external_rpt_qv(arr, prior_config=prior_config, capacity_unit=capacity_unit)
        meta["path"] = str(path)
        meta["sha256"] = sha256(path)
        return enc, meta
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as zf:
            if "observation_qv" in zf or "encoded_qv" in zf:
                key = "observation_qv" if "observation_qv" in zf else "encoded_qv"
                arr = np.asarray(zf[key], dtype=np.float32)
                if arr.shape != (100, 2) or not np.isfinite(arr).all():
                    raise ValueError(f"{path} {key} must be finite (100, 2)")
                return arr, {
                    "origin": "npz",
                    "path": str(path),
                    "sha256": sha256(path),
                    "input_format": "encoded_100x2",
                    "discharge_capacity_ah": float(arr[-1, 0]) * NOMINAL_CAPACITY_AH,
                }
            q_key = next((k for k in ("capacity_ah", "q_ah", "capacity", "Q", "q") if k in zf), None)
            v_key = next((k for k in ("voltage_v", "v_v", "voltage", "V", "v") if k in zf), None)
            if q_key is None or v_key is None:
                raise ValueError(f"{path} npz lacks recognized Q/V keys: {sorted(zf.files)}")
            enc, meta = _encode_raw_pair(zf[q_key], zf[v_key], origin="npz")
            meta["path"] = str(path)
            meta["sha256"] = sha256(path)
            return enc, meta
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        enc, meta = load_external_rpt_qv(payload, prior_config=prior_config, capacity_unit=capacity_unit)
        meta["path"] = str(path)
        meta["sha256"] = sha256(path)
        return enc, meta
    if suffix == ".csv":
        df = pd.read_csv(path)
        cols_lower = {c.lower().strip(): c for c in df.columns}
        q_col = next(
            (cols_lower[k] for k in ("capacity_ah", "q_ah", "discharge_capacity_ah", "capacity", "q", "0") if k in cols_lower),
            None,
        )
        v_col = next(
            (cols_lower[k] for k in ("voltage_v", "v_v", "terminal_voltage_v", "voltage", "v", "1") if k in cols_lower),
            None,
        )
        if q_col is None or v_col is None:
            if len(df.columns) == 2:
                q_col, v_col = df.columns[0], df.columns[1]
            elif len(df.columns) >= 3 and list(df.columns[:3]) == ["", "0", "1"]:
                q_col, v_col = "0", "1"
            else:
                raise ValueError(f"cannot identify capacity and voltage columns in CSV {path}: {list(df.columns)}")
        enc, meta = _encode_raw_pair(
            df[q_col].to_numpy(dtype=np.float64),
            df[v_col].to_numpy(dtype=np.float64),
            origin="csv",
        )
        meta["path"] = str(path)
        meta["sha256"] = sha256(path)
        return enc, meta
    raise ValueError(f"unsupported external RPT Q-V file extension: {suffix!r}")


def rpt_mode_spec_list() -> list[dict[str, Any]]:
    """Nominal two-mode RPT spec: 0.1C then 0.5C (17 pulse SOCs 40..80% + full charge/discharge)."""
    targets = [40.0 + 2.5 * index for index in range(17)]
    modes = []
    for charge_c_rate, rest1_min, full_cv_cutoff in ((0.1, 10, 0.05), (0.5, 30, 0.2)):
        modes.append(
            {
                "charge_c_rate": charge_c_rate,
                "soc_targets_pct": list(targets),
                "rest_before_pulse_min": rest1_min,
                "pulse_direction": "discharge",
                "pulse_c_rate": 2.0,
                "pulse_duration_s": 10,
                "rest_after_pulse_min": 20,
                "full_charge_steps": [
                    {
                        "phase": "RPT_charge_CC",
                        "control": "CC",
                        "direction": "charge",
                        "c_rate": charge_c_rate,
                        "nominal_current_a": charge_c_rate * NOMINAL_CAPACITY_AH,
                        "until_voltage_v": 4.2,
                    },
                    {
                        "phase": "RPT_charge_CV",
                        "control": "CV",
                        "direction": "charge",
                        "voltage_v": 4.2,
                        "until_current_c_rate": full_cv_cutoff,
                        "nominal_cutoff_current_a": full_cv_cutoff * NOMINAL_CAPACITY_AH,
                    },
                ],
                "full_discharge_steps": [
                    {
                        "phase": "RPT_discharge_CC",
                        "control": "CC",
                        "direction": "discharge",
                        "c_rate": charge_c_rate,
                        "nominal_current_a": charge_c_rate * NOMINAL_CAPACITY_AH,
                        "until_voltage_v": 2.5,
                    },
                    {
                        "phase": "RPT_discharge_CV",
                        "control": "CV",
                        "direction": "discharge",
                        "voltage_v": 2.5,
                        "until_current_c_rate": full_cv_cutoff,
                        "nominal_cutoff_current_a": full_cv_cutoff * NOMINAL_CAPACITY_AH,
                    },
                ],
            }
        )
    return modes


def validated_rpt_reference(reference: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate Fresh/external 2x17 voltage proxy for two-mode nominal RPT."""
    if not isinstance(reference, Mapping):
        raise ValueError("RPT voltage reference must be a mapping")
    cell_id = reference.get("cell_id")
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("RPT voltage reference cell_id must be a positive integer")
    ref_id = reference.get("reference_id")
    if not isinstance(ref_id, str) or not ref_id.strip():
        raise ValueError("RPT voltage reference_id is required")
    if reference.get("source_matched") is not False:
        raise ValueError("unverified Fresh reference must keep source_matched=false")
    if reference.get("controller_stop_event_verified") is not False:
        raise ValueError("unverified Fresh reference must keep controller_stop_event_verified=false")

    source = reference.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("RPT voltage reference provenance is required")
    if source.get("kind") != "external_explicit_proxy":
        expected_rel = f"raw/relaxation data/F/RAW CSV/F_{cell_id}.csv"
        if (
            ref_id != f"cell_{cell_id}_fresh_first_logged_voltage"
            or source.get("relative_path") != expected_rel
            or isinstance(source.get("row_zero_based"), bool)
            or source.get("row_zero_based") != 0
            or source.get("columns_zero_based_by_mode") != FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED
        ):
            raise ValueError("RPT voltage reference source row or columns are not registered")

    modes = rpt_mode_spec_list()
    expected_targets = np.asarray(modes[0]["soc_targets_pct"], dtype=np.float64)
    expected_rates = np.asarray([mode["charge_c_rate"] for mode in modes], dtype=np.float64)
    try:
        targets = np.asarray(reference["nominal_soc_targets_pct"], dtype=np.float64)
        rates = np.asarray(reference["charge_c_rates"], dtype=np.float64)
        voltages = np.asarray(reference["reference_voltage_v"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("RPT voltage reference axes or values are invalid") from exc
    if (
        targets.shape != (17,)
        or not np.array_equal(targets, expected_targets)
        or rates.shape != (2,)
        or not np.array_equal(rates, expected_rates)
    ):
        raise ValueError("RPT voltage reference axes do not match the registered modes")
    if (
        voltages.shape != (2, 17)
        or not np.isfinite(voltages).all()
        or np.any(np.diff(voltages, axis=1) <= 0)
        or np.any(voltages < 2.5)
        or np.any(voltages > 4.2)
    ):
        raise ValueError("RPT reference voltages must be finite, increasing, and within 2.5–4.2 V")
    return targets, rates, voltages


def load_rpt_reference_voltages(
    cell_id: int,
    protocol_code: str = "MSCC",
    *,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Read a Joule cell's Fresh first-row voltage proxy, falling back only if explicitly absent? No: explicit."""
    root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
    relative = f"raw/relaxation data/F/RAW CSV/F_{cell_id}.csv"
    csv_path = root / "LG_MJ1" / relative
    if not csv_path.is_file():
        raise FileNotFoundError(f"Fresh RPT voltage proxy CSV not found for cell {cell_id}: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        row = next(csv.reader(handle))
    reference = {
        "cell_id": int(cell_id),
        "protocol_code": str(protocol_code or "MSCC"),
        "reference_id": f"cell_{int(cell_id)}_fresh_first_logged_voltage",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.array([0.1, 0.5]),
        "reference_voltage_v": np.asarray(
            [
                [float(value) for value in row[1:18]],
                [float(value) for value in row[18:35]],
            ]
        ),
        "source": {
            "relative_path": relative,
            "row_zero_based": 0,
            "columns_zero_based_by_mode": dict(FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED),
        },
        "source_matched": False,
        "controller_stop_event_verified": False,
    }
    validated_rpt_reference(reference)
    return reference


def build_custom_rpt_reference_proxy(
    *,
    cell_id: int = 1,
    protocol_code: str = "MSCC",
    reference_voltage_v: Any | None = None,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build or load a valid 2x17 voltage proxy for nominal RPT on any external or registered cell."""
    if reference_voltage_v is None:
        root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
        f_csv = root / f"LG_MJ1/raw/relaxation data/F/RAW CSV/F_{int(cell_id)}.csv"
        if f_csv.is_file():
            return load_rpt_reference_voltages(int(cell_id), protocol_code, data_root=root)
        raise FileNotFoundError(
            f"no explicit reference_voltage_v and Fresh proxy CSV not found for cell {int(cell_id)}: {f_csv}"
        )

    ref = {
        "cell_id": int(cell_id),
        "protocol_code": str(protocol_code or "MSCC"),
        "reference_id": f"cell_{int(cell_id)}_custom_fresh_proxy",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.array([0.1, 0.5]),
        "reference_voltage_v": np.asarray(reference_voltage_v, dtype=np.float64),
        "source": {"kind": "external_explicit_proxy"},
        "source_matched": False,
        "controller_stop_event_verified": False,
    }
    validated_rpt_reference(ref)
    return ref


def register_inputs(data_root, audit_root, extracted_root, output_root):
    """Retain all source records and facts; do not infer phases, time or parameters."""
    data_root, audit_root = Path(data_root), Path(audit_root)
    extracted_root, output_root = Path(extracted_root), validate_output_root(output_root)
    target = output_root / "inputs"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    verification_path = data_root / "manifests/joule_discharge_verification.json"
    verification = json.loads(verification_path.read_text())
    if not verification["container"]["bytes_and_md5_match"]:
        raise ValueError("official source container was not verified")
    verified_volumes = []
    for volume in verification["volumes"]:
        filename = volume["filename"]
        if Path(filename).name != filename:
            raise ValueError("unsafe volume filename")
        path = data_root / "raw/discharge" / filename
        if (
            not volume["git_blob_sha1_match"]
            or path.stat().st_size != volume["bytes"]
            or sha256(path) != volume["sha256"]
        ):
            raise ValueError(f"source volume changed: {path}")
        verified_volumes.append({"filename": filename, "bytes": volume["bytes"], "sha256": volume["sha256"]})
    inventory_path = audit_root / "file_inventory.csv"
    segments_path = audit_root / "capacity_segments.csv"
    members_path = audit_root / "archive_members.json"
    summary_path = audit_root / "audit.json"
    inventory = pd.read_csv(inventory_path)
    segments = pd.read_csv(segments_path)
    summary = json.loads(summary_path.read_text())
    members = {row["path"]: row for row in json.loads(members_path.read_text())}
    if (
        inventory.path.duplicated().any()
        or inventory.duplicated(["cell_id", "nominal_checkpoint_cycles"]).any()
    ):
        raise ValueError("duplicate source or cell/RPT identity")
    if (
        set(inventory.path) != set(members)
        or len(inventory) != summary["archive_file_count"]
        or summary["crc_verified_files"] != len(inventory)
        or summary["fresh_F_directory_present"]
    ):
        raise ValueError("Joule source audit coverage differs from the approved non-BOL archive")
    first_segments = segments[segments.segment_index.eq(0)].set_index("path")
    if not first_segments.index.is_unique:
        raise ValueError("duplicate first source segment")
    differences = {
        row["path"]: row["delta_ah"]
        for row in verification["retention_crosscheck"]["unresolved_source_differences"]
    }
    records = []
    for row in inventory.itertuples(index=False):
        relative = PurePosixPath(row.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe source member path")
        path = extracted_root / str(relative)
        if not path.resolve().is_relative_to(extracted_root.resolve()):
            raise ValueError("source member escapes extracted root")
        raw = path.read_bytes()
        member = members[row.path]
        if (
            not row.crc_verified
            or len(raw) != row.bytes
            or len(raw) != member["bytes"]
            or zlib.crc32(raw) != member["crc32"]
            or row.crc32 != member["crc32"]
            or hashlib.sha256(raw).hexdigest() != row.sha256
        ):
            raise ValueError(f"source member changed: {row.path}")
        first_q = float(first_segments.loc[row.path, "q_first_mah"])
        notes = []
        if row.capacity_reset_count:
            notes.append("capacity_reset")
        if first_q != 0:
            notes.append("nonzero_capacity_start")
        if row.path in differences:
            notes.append("retention_counter_mismatch")
        records.append(
            {
                "source_member": row.path,
                "source_sha256": row.sha256,
                "source_bytes": row.bytes,
                "row_count": row.row_count,
                "cell_id": row.cell_id,
                "nominal_checkpoint_cycles": row.nominal_checkpoint_cycles,
                "capacity_reset_count": row.capacity_reset_count,
                "q_first_mah": first_q,
                "retention_delta_ah": differences.get(row.path),
                "quality_notes": json.dumps(notes),
                "time_axis_status": "absent_in_source",
                "phase_boundary_status": "not_observed",
                "bol_available": False,
            }
        )
    frame = pd.DataFrame(records)
    manifest = {
        "experiment": "SBI_0.1C",
        "dataset_role": "Joule-adapted",
        "parameter_dimension": 11,
        "parameter_semantics": "current_RPT_effective_parameters",
        "record_count": len(frame),
        "cell_count": int(frame.cell_id.nunique()),
        "records_with_quality_notes": int(frame.quality_notes.ne("[]").sum()),
        "bol_available": False,
        "observation_status": "not_encoded",
        "training_started": False,
        "simulation_started": False,
        "verified_volumes": verified_volumes,
        "source_audits": {
            str(path): sha256(path)
            for path in (verification_path, inventory_path, segments_path, members_path, summary_path)
        },
        "source_values_modified": False,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inputs_staging_", dir=output_root) as staging:
        stage = Path(staging)
        frame.to_csv(stage / "records.csv", index=False)
        manifest["records_sha256"] = sha256(stage / "records.csv")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return manifest


def prepare_observations(config_path, intake_root, extracted_root, output_root):
    config = load_config(config_path)
    intake_root, extracted_root = Path(intake_root), Path(extracted_root)
    output_root = validate_output_root(output_root)
    target = output_root / "observations"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    intake_manifest = json.loads((intake_root / "manifest.json").read_text())
    records_path = intake_root / "records.csv"
    if sha256(records_path) != intake_manifest["records_sha256"]:
        raise ValueError("registered source records changed")
    records = pd.read_csv(records_path)
    if len(records) != intake_manifest["record_count"]:
        raise ValueError("source record count changed")
    output_root.mkdir(parents=True, exist_ok=True)
    encoded = 0
    summaries = []
    with tempfile.TemporaryDirectory(prefix=".observations_staging_", dir=output_root) as staging:
        stage = Path(staging)
        for row in records.itertuples(index=False):
            source = extracted_root / row.source_member
            if (
                not source.resolve().is_relative_to(extracted_root.resolve())
                or sha256(source) != row.source_sha256
            ):
                raise ValueError(f"registered source member changed: {row.source_member}")
            curve = pd.read_csv(source, index_col=0)
            if curve.columns.tolist() != ["0", "1"]:
                raise ValueError("unexpected Q/V source columns")
            relative = Path(f"cell_{row.cell_id}") / f"rpt_{row.nominal_checkpoint_cycles}"
            directory = stage / relative
            directory.mkdir(parents=True)
            report = {
                "experiment": "SBI_0.1C",
                "dataset_role": "Joule-adapted",
                "cell_id": row.cell_id,
                "nominal_checkpoint_cycles": row.nominal_checkpoint_cycles,
                "source_member": row.source_member,
                "source_sha256": row.source_sha256,
                "quality_notes": json.loads(row.quality_notes),
                "bol_available": False,
                "protocol_provenance": "paper nominal CC-CV, not measured I/Step",
                "time_reconstructed": False,
                "experimental_noise_added": False,
            }
            try:
                observation = encode_qv(curve["0"].to_numpy() / 1000, curve["1"].to_numpy(), config)
            except ValueError as error:
                report.update(status="source_curve_not_encodable", error=str(error))
            else:
                path = directory / "observation_qv.npy"
                np.save(path, observation)
                encoded += 1
                report.update(
                    status="encoded_not_inferred",
                    observation_shape=[100, 2],
                    observation_dtype="float32",
                    observation_sha256=sha256(path),
                    endpoint_capacity_ah=float(curve["0"].iloc[-1] / 1000),
                    endpoint_voltage_v=float(curve["1"].iloc[-1]),
                )
            (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            summaries.append(
                {
                    "cell_id": row.cell_id,
                    "nominal_checkpoint_cycles": row.nominal_checkpoint_cycles,
                    "source_member": row.source_member,
                    "status": report["status"],
                    "quality_notes": row.quality_notes,
                    "report": str(relative / "report.json"),
                }
            )
        pd.DataFrame(summaries).to_csv(stage / "records.csv", index=False)
        manifest = {
            "experiment": "SBI_0.1C",
            "dataset_role": "Joule-adapted",
            "record_count": len(records),
            "encoded_count": encoded,
            "not_encoded_count": len(records) - encoded,
            "observation_shape": [100, 2],
            "network_dimension": 200,
            "config_sha256": sha256(config_path),
            "intake_manifest_sha256": sha256(intake_root / "manifest.json"),
            "bol_available": False,
            "training_started": False,
            "simulation_started": False,
            "posterior_generated": False,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return manifest
