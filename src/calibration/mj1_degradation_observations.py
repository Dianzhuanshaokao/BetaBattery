"""Build the sparse five-channel VITO MJ1 degradation observation manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_ingestion.vito_compact import read_cell


MJ1_CELL_IDS = (78, 79, 82, 83, 85, 86, 87, 88, 89, 91)
DEGRADATION_FEATURE_NAMES = (
    "soh_pct",
    "resistance_ohm",
    "lli_pct",
    "lam_ne_pct",
    "lam_pe_pct",
)
FEATURE_MASK_NAMES = {
    "soh_pct": "soh_mask",
    "resistance_ohm": "resistance_mask",
    "lli_pct": "lli_mask",
    "lam_ne_pct": "lam_ne_mask",
    "lam_pe_pct": "lam_pe_mask",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _optional_int(value):
    return int(value) if pd.notna(value) else pd.NA


def rpt_display_label(source_rpt_id: int, *, pre_first_ageing_runs: int) -> str:
    """Offset display labels only when ageing precedes the first source RPT."""
    if source_rpt_id < 0 or pre_first_ageing_runs < 0:
        raise ValueError("RPT ID and pre-first ageing count must be nonnegative")
    return f"RPT{source_rpt_id + int(pre_first_ageing_runs > 0)}"


def build_cell_observations(
    summary: pd.DataFrame,
    metadata: dict,
    *,
    center_path: str,
    center_sha256: str,
    bol_outcome: str,
    bol_charge_end_soc: float,
    pre_first_ageing_runs: int = 0,
    summary_sha256: str | None = None,
    metadata_sha256: str | None = None,
) -> pd.DataFrame:
    """Project one expanded cell summary without filling any missing observation."""
    missing = set(DEGRADATION_FEATURE_NAMES) - set(summary.columns)
    if missing:
        raise ValueError(f"summary is missing degradation features: {sorted(missing)}")
    if summary["rpt_id"].duplicated().any():
        raise ValueError("summary contains duplicate RPT IDs")

    dva_masks = summary[["lli_pct", "lam_ne_pct", "lam_pe_pct"]].notna()
    if not (dva_masks.nunique(axis=1) == 1).all():
        raise ValueError("LLI/LAM DVA triplet must be wholly present or wholly missing")

    published = {
        int(record["rpt_id"]): record
        for record in metadata.get("dva", {}).get("published_records", [])
    }
    labeled_rpts = set(summary.loc[dva_masks.all(axis=1), "rpt_id"].astype(int))
    if labeled_rpts != set(published):
        raise ValueError("manifest labels do not match the published DVA RPT set")

    records = []
    for row in summary.sort_values("rpt_id").itertuples(index=False):
        rpt_id = int(row.rpt_id)
        label_values = np.asarray([row.lli_pct, row.lam_ne_pct, row.lam_pe_pct], dtype=float)
        if np.isfinite(label_values).all():
            source = published[rpt_id]
            if (
                not np.allclose(label_values, np.asarray(source["values"], dtype=float))
                or int(row.dva_measurement_id) != int(source["measurement_id"])
            ):
                raise ValueError(f"RPT {rpt_id} does not match its published DVA record")

        values = {name: float(getattr(row, name)) for name in DEGRADATION_FEATURE_NAMES}
        masks = {FEATURE_MASK_NAMES[name]: bool(np.isfinite(value)) for name, value in values.items()}
        if masks["soh_mask"] and pd.isna(row.capacity_measurement_id):
            raise ValueError(f"RPT {rpt_id} SOH lacks a source measurement ID")
        if masks["resistance_mask"] and pd.isna(row.resistance_measurement_id):
            raise ValueError(f"RPT {rpt_id} resistance lacks a source measurement ID")

        records.append(
            {
                "cell_id": int(row.cell_id),
                "rpt_id": rpt_id,
                "rpt_label": rpt_display_label(
                    rpt_id, pre_first_ageing_runs=pre_first_ageing_runs
                ),
                "rpt_type": str(row.rpt_type),
                "timestamp_start_s": float(row.timestamp_start_s),
                "rpt_duration_s": float(row.rpt_duration_s),
                "interval_days": float(row.interval_days),
                **values,
                **masks,
                "soh_measurement_id": _optional_int(row.capacity_measurement_id),
                "resistance_measurement_id": _optional_int(row.resistance_measurement_id),
                "dva_measurement_id": _optional_int(row.dva_measurement_id),
                "source_sha256": metadata["preprocessing"]["source_sha256"],
                "summary_sha256": summary_sha256,
                "metadata_sha256": metadata_sha256,
                "sbi_center_path": center_path,
                "sbi_center_sha256": center_sha256,
                "bol_outcome": bol_outcome,
                "bol_charge_end_soc": float(bol_charge_end_soc),
            }
        )
    return pd.DataFrame.from_records(records)


def build_manifest(
    *,
    project_root: Path,
    data_root: Path,
    centers_root: Path,
    bol_summary_path: Path,
    output_dir: Path,
    cell_ids: tuple[int, ...] = MJ1_CELL_IDS,
) -> dict:
    """Build and atomically publish the ten-cell sparse observation manifest."""
    project_root = project_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(data_root.resolve()):
        raise ValueError("observation manifest cannot be written under data")
    stage = output_dir.with_name(output_dir.name + ".partial")
    if output_dir.exists() or stage.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir} or {stage}")

    bol = pd.read_csv(bol_summary_path)
    bol = bol[bol["kind"].eq("sbi_raw_flow_center")].set_index("cell_id")
    if set(bol.index.astype(int)) != set(cell_ids):
        raise ValueError("BOL summary does not contain exactly the requested SBI-centre cells")

    frames = []
    source_files = {}
    label_offsets = {}
    for cell_id in cell_ids:
        cell_dir = data_root / "cleaned" / f"cell_{cell_id}"
        tables, metadata = read_cell(cell_dir)
        first_rpt_source_row = int(tables["summary"].source_row_start.min())
        pre_first_ageing_runs = int((
            tables["measurements"].phase.eq("ageing")
            & tables["measurements"].source_row_end.lt(first_rpt_source_row)
        ).sum())
        label_offsets[str(cell_id)] = int(pre_first_ageing_runs > 0)
        center_path = centers_root / f"cell_{cell_id}" / "center_11.npy"
        center_report = json.loads((center_path.parent / "report.json").read_text())
        if center_report.get("kind") != "sbi_raw_flow_center":
            raise ValueError(f"Cell {cell_id} does not have an SBI raw-flow center")
        bol_row = bol.loc[cell_id]
        summary_path = cell_dir / "summary.csv"
        metadata_path = cell_dir / "metadata.json"
        relative_center = str(center_path.resolve().relative_to(project_root))
        frames.append(
            build_cell_observations(
                tables["summary"],
                metadata,
                center_path=relative_center,
                center_sha256=sha256(center_path),
                bol_outcome=str(bol_row["outcome"]),
                bol_charge_end_soc=float(bol_row["charge_end_soc"]),
                pre_first_ageing_runs=pre_first_ageing_runs,
                summary_sha256=sha256(summary_path),
                metadata_sha256=sha256(metadata_path),
            )
        )
        source_files[str(cell_id)] = {
            "summary": str(summary_path.resolve().relative_to(project_root)),
            "summary_sha256": sha256(summary_path),
            "metadata": str(metadata_path.resolve().relative_to(project_root)),
            "metadata_sha256": sha256(metadata_path),
            "raw_source_sha256": metadata["preprocessing"]["source_sha256"],
            "pre_first_ageing_runs": pre_first_ageing_runs,
            "rpt_label_offset": label_offsets[str(cell_id)],
            "sbi_center": relative_center,
            "sbi_center_sha256": sha256(center_path),
        }

    observations = pd.concat(frames, ignore_index=True).sort_values(["cell_id", "rpt_id"])
    counts = {
        name: int(observations[FEATURE_MASK_NAMES[name]].sum())
        for name in DEGRADATION_FEATURE_NAMES
    }
    per_cell = {
        str(cell_id): {
            "rows": int(len(group)),
            "observed": {
                name: int(group[FEATURE_MASK_NAMES[name]].sum())
                for name in DEGRADATION_FEATURE_NAMES
            },
        }
        for cell_id, group in observations.groupby("cell_id", sort=True)
    }

    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    csv_path = stage / "observations.csv"
    observations.to_csv(csv_path, index=False, na_rep="")
    manifest = {
        "schema_version": 2,
        "dataset": "VITO_MJ1_25C",
        "cell_ids": list(cell_ids),
        "rpt_label_policy": "RPT{source_rpt_id + 1} if ageing precedes first source RPT; otherwise RPT{source_rpt_id}",
        "rpt_label_offsets": label_offsets,
        "feature_order": list(DEGRADATION_FEATURE_NAMES),
        "mask_columns": [FEATURE_MASK_NAMES[name] for name in DEGRADATION_FEATURE_NAMES],
        "missing_value_policy": "empty_value_with_false_mask; no interpolation, zero-fill, carry-forward, or cross-RPT transfer",
        "dva_policy": "only metadata.dva.published_records are present; LLI/LAM are an all-or-none triplet",
        "row_count": int(len(observations)),
        "observed_counts": counts,
        "fully_observed_rows": int(observations[list(FEATURE_MASK_NAMES.values())].all(axis=1).sum()),
        "per_cell": per_cell,
        "source_files": source_files,
        "bol_summary": str(bol_summary_path.resolve().relative_to(project_root)),
        "bol_summary_sha256": sha256(bol_summary_path),
        "observations_csv": "observations.csv",
        "observations_sha256": sha256(csv_path),
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    stage.rename(output_dir)
    return manifest
