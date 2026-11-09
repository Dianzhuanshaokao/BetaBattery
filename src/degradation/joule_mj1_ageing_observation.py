"""Source-backed capacity and pulse-resistance observations for MJ1 cell 1."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from degradation.joule_mj1_protocol import (
    CELL_1_STAGE_CODES,
    FRESH_RPT_REFERENCE_ID,
    FRESH_RPT_REFERENCE_RELATIVE_PATH,
    rpt_mode_list,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOC_PULSE_CHARGE_CORRECTION_AH = 0.019344


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cell_1_column(path: Path, expected_rows: int) -> tuple[np.ndarray, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if (
        len(rows) != expected_rows + 2
        or rows[0][0] != ""
        or rows[0][1] != "1"
        or rows[1][0] != "CYC"
        or rows[1][1] != "".join(CELL_1_STAGE_CODES)
    ):
        raise ValueError(f"unexpected cell 1 identity or row count in {path.name}")
    if [int(row[0]) for row in rows[2:]] != list(range(1, expected_rows + 1)):
        raise ValueError(f"unexpected source row numbers in {path.name}")
    values = np.asarray([float(row[1]) for row in rows[2:]], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"cell 1 capacity must be finite and positive in {path.name}")
    return values, rows[1][1]


def load_cell_1_capacity_observations(
    *,
    data_root: str | Path | None = None,
) -> dict:
    """Load source capacities without constructing time, current or resistance.

    ``Retention.csv`` has one cycling-discharge capacity for cycles 1..500.
    ``Retention_RPT.csv`` has fresh and 100..500 RPT capacities. Their tests
    and normalisation baselines differ, so both series stay distinct.
    """
    data_root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
    lg_root = data_root / "LG_MJ1"
    raw_root = lg_root / "raw/retention"
    verification = json.loads(
        (lg_root / "manifests/joule_discharge_verification.json").read_text(encoding="utf-8")
    )["retention_crosscheck"]
    if verification.get("official_zip_retention_equals_existing_local_files") is not True:
        raise ValueError("retention source verification is incomplete")
    paths = {
        "cycling": raw_root / "Retention.csv",
        "rpt": raw_root / "Retention_RPT.csv",
    }
    expected_hashes = {
        "cycling": verification["retention_sha256"],
        "rpt": verification["retention_rpt_sha256"],
    }
    for kind, path in paths.items():
        if _sha256(path) != expected_hashes[kind]:
            raise ValueError(f"{path.name} differs from the verified source")

    cycling, cycling_code = _cell_1_column(paths["cycling"], 500)
    rpt, rpt_code = _cell_1_column(paths["rpt"], 6)
    if cycling_code != rpt_code:
        raise ValueError("cell 1 protocol identity differs between capacity sources")
    return {
        "cell_id": 1,
        "protocol_code": cycling_code,
        "cycling_cycles": np.arange(1, 501, dtype=np.int64),
        "cycling_discharge_capacity_ah": cycling,
        "cycling_soh_pct_first_cycle_baseline": 100.0 * cycling / cycling[0],
        "rpt_cycles": np.asarray([0, 100, 200, 300, 400, 500], dtype=np.int64),
        "rpt_discharge_capacity_ah": rpt,
        "rpt_soh_pct_fresh_rpt_baseline": 100.0 * rpt / rpt[0],
        "source_sha256": {kind: expected_hashes[kind] for kind in paths},
        "time_or_current_reconstructed": False,
        "resistance_available_from_this_loader": False,
    }


def load_cell_1_rpt_reference_voltages(
    *, data_root: str | Path | None = None,
) -> dict:
    """Load the Fresh cell's first logged voltage row as an RPT reference proxy.

    Row 0's acquisition event is unverified. The returned voltages therefore
    remain a nominal reference proxy, not verified cycler stop thresholds.
    """
    data_root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
    lg_root = data_root / "LG_MJ1"
    audit = json.loads(
        (lg_root / "manifests/joule_mj1_cell_1_dcir.json").read_text(encoding="utf-8")
    )
    if audit.get("cell_id") != 1 or audit.get("protocol_code") != "DMMMM":
        raise ValueError("cell 1 reference-voltage source identity is not registered")
    fresh_records = [record for record in audit["sources"] if record["rpt_cycle"] == 0]
    if len(fresh_records) != 1:
        raise ValueError("Fresh reference-voltage source must identify one RPT 0 record")
    record = fresh_records[0]
    expected_relative_path = FRESH_RPT_REFERENCE_RELATIVE_PATH
    if record["relative_path"] != expected_relative_path:
        raise ValueError("Fresh reference-voltage source path is not registered")
    path = lg_root / record["relative_path"]
    digest = _sha256(path)
    if digest != record["sha256"]:
        raise ValueError(f"fresh source hash mismatch: {path.name}")

    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) != 1502 or any(len(row) != 35 for row in rows):
        raise ValueError(f"unexpected Fresh pulse source shape: {path.name}")

    modes = rpt_mode_list()
    nominal_targets = np.asarray(modes[0]["soc_targets_pct"], dtype=np.float64)
    charge_c_rates = np.asarray([mode["charge_c_rate"] for mode in modes], dtype=np.float64)
    if nominal_targets.shape != (17,) or any(
        mode["soc_targets_pct"] != modes[0]["soc_targets_pct"] for mode in modes[1:]
    ):
        raise ValueError("RPT modes do not share the registered nominal SOC axis")
    if charge_c_rates.shape != (2,):
        raise ValueError("RPT reference source must contain two charging modes")

    columns = {"0.1C": list(range(1, 18)), "0.5C": list(range(18, 35))}
    try:
        reference_voltage = np.asarray(
            [[float(rows[0][column]) for column in columns[label]] for label in columns],
            dtype=np.float64,
        )
    except (ValueError, IndexError) as exc:
        raise ValueError("invalid Fresh first-row reference voltages") from exc
    if (
        reference_voltage.shape != (2, 17)
        or not np.isfinite(reference_voltage).all()
        or np.any(np.diff(reference_voltage, axis=1) <= 0)
        or np.any(reference_voltage < 2.5)
        or np.any(reference_voltage > 4.2)
    ):
        raise ValueError("Fresh reference voltages must increase within 2.5–4.2 V")

    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "nominal_soc_targets_pct": nominal_targets,
        "charge_c_rates": charge_c_rates,
        "reference_voltage_v": reference_voltage,
        "reference_id": FRESH_RPT_REFERENCE_ID,
        "source": {
            "relative_path": record["relative_path"],
            "sha256": digest,
            "row_zero_based": 0,
            "columns_zero_based_by_mode": columns,
        },
        "source_matched": False,
        "controller_stop_event_verified": False,
    }


def load_cell_1_pulse_resistance_observations(
    *, data_root: str | Path | None = None,
) -> dict:
    """Extract source-defined 2C pulse DCIR at six RPT checkpoints.

    The official v1.0.4 ``DCIR_Data`` uses row 300 minus 301 for the
    0.1C-preparation mode and row 900 minus 901 for the 0.5C mode, then
    divides by 7 A. ``SOC_Data`` yields cell-specific SOC for RPT 100..400;
    the official extractor omits RPT 500, whose SOC auxiliary file is absent.
    The elapsed time of the voltage sample is not inferred from raw rows:
    rows 300/301 share the first-column value 600 s, and the second mode
    continues after that column becomes blank. The 10 s nominal pulse
    duration is not a verified endpoint timestamp for the source delta-V.
    """
    data_root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
    lg_root = data_root / "LG_MJ1"
    audit = json.loads(
        (lg_root / "manifests/joule_mj1_cell_1_dcir.json").read_text(encoding="utf-8")
    )
    if audit.get("cell_id") != 1 or audit.get("protocol_code") != "DMMMM":
        raise ValueError("cell 1 DCIR source identity is not registered")
    if audit.get("official_dcir_extractor_cycles") != [100, 200, 300, 400]:
        raise ValueError("official DCIR extractor cycle coverage is not registered")
    time_evidence = audit.get("raw_first_column_time_evidence", {})
    expected_first_column = time_evidence.get("rows_300_301_900_901")
    if expected_first_column != ["600", "600", "1798", "1800"] or time_evidence.get(
        "row_902_first_column"
    ) != "":
        raise ValueError("pulse row time-column evidence differs from the registered audit")
    resistance = np.empty((6, 2, 17), dtype=np.float64)
    actual_soc = np.full((6, 2, 17), np.nan, dtype=np.float64)
    source_charge_increment = np.full((6, 2, 18), np.nan, dtype=np.float64)
    source_cumulative_net_charge = np.full((6, 2, 18), np.nan, dtype=np.float64)
    source_charge_available = np.zeros((6, 2), dtype=bool)
    source_sha256 = {}
    source_charge_sources = [
        {
            "rpt_cycle": record["rpt_cycle"],
            "relative_path": record["soc_relative_path"],
            "sha256": record["soc_sha256"],
            "available": False,
        }
        for record in audit["sources"]
    ]
    for checkpoint, record in enumerate(audit["sources"]):
        if record["rpt_cycle"] != checkpoint * 100:
            raise ValueError("cell 1 DCIR checkpoint order differs from source audit")
        path = lg_root / record["relative_path"]
        digest = _sha256(path)
        if digest != record["sha256"]:
            raise ValueError(f"cell 1 DCIR source hash mismatch: {path.name}")
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        if len(rows) != 1502 or any(len(row) != 35 for row in rows):
            raise ValueError(f"unexpected pulse source shape: {path.name}")
        if [rows[index][0] for index in (300, 301, 900, 901)] != expected_first_column or rows[902][0] != "":
            raise ValueError(f"pulse source time-column boundary changed: {path.name}")
        # These row indices come from official Process.DCIR_Data, not a
        # reconstructed clock. The last 600 second-mode rows have blank time.
        for mode_index, (pre, pulse, first) in enumerate(((300, 301, 1), (900, 901, 18))):
            try:
                before = np.asarray([float(rows[pre][first + i]) for i in range(17)])
                during = np.asarray([float(rows[pulse][first + i]) for i in range(17)])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"invalid pulse sample in {path.name}") from exc
            values = (before - during) / 7.0
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"nonpositive or nonfinite pulse resistance in {path.name}")
            resistance[checkpoint, mode_index] = values
        source_sha256[record["relative_path"]] = digest
        if record["soc_relative_path"] is None:
            if checkpoint != 5 or record["soc_sha256"] is not None:
                raise ValueError("missing cell 1 SOC source outside RPT 500")
            continue
        soc_path = lg_root / record["soc_relative_path"]
        soc_digest = _sha256(soc_path)
        if soc_digest != record["soc_sha256"]:
            raise ValueError(f"cell 1 SOC source hash mismatch: {soc_path.name}")
        with soc_path.open(newline="", encoding="utf-8-sig") as handle:
            soc_rows = list(csv.reader(handle))
        if len(soc_rows) != 37 or any(not row for row in soc_rows):
            raise ValueError(f"unexpected cell 1 SOC source shape: {soc_path.name}")
        try:
            # Official Data.get_DCIR selects column zero for cell 1's DMMMM
            # suffix in every stage-prefix group. SOC_Data integrates each
            # 18-row mode with the source's 0.019344 Ah pulse correction.
            for mode_index in range(2):
                charge_increment = np.asarray(
                    [float(soc_rows[mode_index * 18 + row + 1][0]) for row in range(18)],
                    dtype=np.float64,
                )
                if not np.isfinite(charge_increment).all() or np.any(charge_increment <= 0):
                    raise ValueError("nonpositive or nonfinite SOC source charge")
                cumulative_net_charge = charge_increment.copy()
                for row in range(1, 18):
                    cumulative_net_charge[row] += (
                        cumulative_net_charge[row - 1] - SOC_PULSE_CHARGE_CORRECTION_AH
                    )
                actual_soc[checkpoint, mode_index] = np.round(
                    100.0 * cumulative_net_charge[:-1] / cumulative_net_charge[-1], 2
                )
                source_charge_increment[checkpoint, mode_index] = charge_increment
                source_cumulative_net_charge[checkpoint, mode_index] = cumulative_net_charge
        except (ValueError, IndexError) as exc:
            raise ValueError(f"invalid cell 1 SOC source: {soc_path.name}") from exc
        if (
            not np.isfinite(actual_soc[checkpoint]).all()
            or np.any(np.diff(actual_soc[checkpoint], axis=1) <= 0)
            or np.any(actual_soc[checkpoint] <= 0)
            or np.any(actual_soc[checkpoint] >= 100)
        ):
            raise ValueError(f"cell 1 SOC extraction is outside valid increasing range: {soc_path.name}")
        source_charge_available[checkpoint] = True
        source_charge_sources[checkpoint]["available"] = True
        source_sha256[record["soc_relative_path"]] = soc_digest
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "rpt_cycles": np.arange(0, 501, 100, dtype=np.int64),
        "preparation_charge_c_rate": np.asarray([0.1, 0.5]),
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "actual_soc_targets_pct": actual_soc,
        "resistance_ohm": resistance,
        "source_charge_increment_ah": source_charge_increment,
        "source_cumulative_net_charge_ah": source_cumulative_net_charge,
        "source_charge_available": source_charge_available,
        "source_charge_provenance": {
            "sources_by_rpt_cycle": source_charge_sources,
            "column_index_zero_based": 0,
            "column_number_one_based": 1,
            "row_numbers_1based_by_mode": {
                "0.1C": list(range(2, 20)),
                "0.5C": list(range(20, 38)),
            },
            "unit": "Ah",
            "unit_basis": (
                "Inferred, not explicit in the headerless source table: official v1.0.4 "
                "SOC_Data treats these values as charge increments and subtracts "
                "Q_pulse=0.019344 in the same unit; the scale is consistent with the "
                "source cell's Retention_RPT capacity and the 3.5 Ah, 2C pulse context."
            ),
            "pulse_charge_correction_ah": SOC_PULSE_CHARGE_CORRECTION_AH,
            "time_axis_available": False,
            "current_samples_available": False,
            "time_or_current_reconstructed": False,
            "chronology_verified": False,
            "chronology_note": (
                "The source table groups 18 charge values by mode but has no timestamp, "
                "current, or event column; cross-mode execution chronology remains unknown."
            ),
        },
        "source_sha256": source_sha256,
        "extraction": "official_v1.0.4_pre_minus_pulse_voltage_over_7_a",
        "official_extractor_rpt_cycles": np.asarray([100, 200, 300, 400], dtype=np.int64),
        "actual_soc_available_all_checkpoints": False,
        "pulse_sample_elapsed_time_verified": False,
        "pulse_voltage_sample_semantics": "source_pre_minus_first_selected_pulse_row_not_verified_10s_endpoint",
        "time_or_current_reconstructed": False,
    }


def load_cell_1_7d_candidate_observations(*, data_root: str | Path | None = None) -> dict:
    """Align capacity and source-defined resistance after the 100-cycle input.

    This is an observation bundle, not a likelihood or a claim that all R
    points are independent. The 100-cycle RPT remains a conditioning anchor;
    cycles 101..500 are the future ageing interval. Only RPT 100..400 pulse
    resistance has the official extractor and actual SOC auxiliary source;
    RPT 500 raw delta-V is excluded from the candidate R channel. Missing
    LLI/LAM channels are never filled with numerical placeholders.
    """
    capacity = load_cell_1_capacity_observations(data_root=data_root)
    pulse = load_cell_1_pulse_resistance_observations(data_root=data_root)
    if capacity["protocol_code"] != pulse["protocol_code"] or not np.array_equal(
        capacity["rpt_cycles"], pulse["rpt_cycles"]
    ):
        raise ValueError("cell 1 capacity and resistance checkpoint identities differ")
    future = capacity["cycling_cycles"] > 100
    return {
        "cell_id": 1,
        "conditional_start_cycle": 100,
        "protocol_code": capacity["protocol_code"],
        "cycling_cycles": capacity["cycling_cycles"][future],
        "cycling_discharge_capacity_ah": capacity["cycling_discharge_capacity_ah"][future],
        "rpt_cycles": capacity["rpt_cycles"][1:],
        "rpt_discharge_capacity_ah": capacity["rpt_discharge_capacity_ah"][1:],
        "pulse_rpt_cycles": pulse["official_extractor_rpt_cycles"],
        "pulse_preparation_charge_c_rate": pulse["preparation_charge_c_rate"],
        "pulse_nominal_soc_targets_pct": pulse["nominal_soc_targets_pct"],
        "pulse_actual_soc_targets_pct": pulse["actual_soc_targets_pct"][1:5],
        "pulse_resistance_ohm": pulse["resistance_ohm"][1:5],
        "available_channels": ("cycling_capacity", "rpt_capacity", "pulse_resistance"),
        "unavailable_channels": ("LLI", "LAM_NE", "LAM_PE"),
        "likelihood_defined": False,
        "model_side_matching_pulse_diagnostic_available": False,
    }


def load_rpt_reference_voltages(cell_id: int, history_code: str, *, data_root=None) -> dict:
    """Read this cell's Fresh first-row proxy without a hash/approval dependency."""
    from degradation.joule_mj1_protocol import _validated_rpt_reference

    root = Path(data_root or os.getenv("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
    relative = f"raw/relaxation data/F/RAW CSV/F_{cell_id}.csv"
    with (root / "LG_MJ1" / relative).open(newline="", encoding="utf-8-sig") as handle:
        row = next(csv.reader(handle))
    reference = {
        "cell_id": cell_id, "protocol_code": history_code,
        "reference_id": f"cell_{cell_id}_fresh_first_logged_voltage",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.array([.1, .5]),
        "reference_voltage_v": np.asarray([
            [float(value) for value in row[1:18]],
            [float(value) for value in row[18:35]],
        ]),
        "source": {"relative_path": relative, "row_zero_based": 0,
                   "columns_zero_based_by_mode": {
                       "0.1C": list(range(1, 18)), "0.5C": list(range(18, 35))}},
        "source_matched": False, "controller_stop_event_verified": False,
    }
    _validated_rpt_reference(reference)
    return reference
