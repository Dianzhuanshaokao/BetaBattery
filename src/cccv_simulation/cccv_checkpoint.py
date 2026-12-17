"""CCCV-native RPT checkpoint lookup."""

from __future__ import annotations

from pathlib import Path


def resolve_cccv_checkpoint_path(
    *,
    results_dir: Path,
    cell_id: int,
    rpt_cycle: int,
    checkpoint_path: str | Path | None = None,
    allow_missing: bool = False,
) -> Path | None:
    """Resolve a CCCV full-charge checkpoint, or validate an explicit historical path."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError(f"cell_id must be a positive integer, got {cell_id!r}")
    if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle < 0:
        raise ValueError(f"rpt_cycle must be a non-negative integer, got {rpt_cycle!r}")
    if checkpoint_path is not None:
        explicit = Path(checkpoint_path).expanduser().resolve()
        if not explicit.is_file():
            if allow_missing:
                return None
            raise FileNotFoundError(f"CCCV endpoint checkpoint not found: {explicit}")
        return explicit

    candidate = (
        Path(results_dir)
        / f"issue-33-digital-twin/cell_{cell_id}/rpt_{rpt_cycle}/endpoint_full_charge/endpoint_checkpoint.json"
    ).resolve()
    if candidate.is_file():
        return candidate
    if allow_missing:
        return None
    raise FileNotFoundError(
        f"no CCCV RPT{rpt_cycle} endpoint checkpoint found for cell {cell_id}; "
        f"expected {candidate} or pass --checkpoint-path for a historical archive"
    )
