"""Audit the external Li/EC/volume ledger after saved cell-1 DFN cycles."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

from degradation.joule_mj1_dryout import (
    DryoutConsumption,
    JouleMj1DryoutBatch,
    update_joule_mj1_dryout,
)


_SOURCE_EC_MOLAR_VOLUME_M3_MOL = 6.667e-5
_SOURCE_SUPPLEMENT = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-57968-3/"
    "MediaObjects/41467_2025_57968_MOESM1_ESM.pdf"
)
_SOURCE_ARCHIVE_SHA256 = "b97ec00f7e063ecfa8eb3b3f727a764381fb89fc95415a586cf4a87b04db20cc"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _zero_reservoir(state: dict) -> bool:
    return all(
        state[key] == 0
        for key in (
            "external_reservoir_volume_m3",
            "external_reservoir_lithium_mol",
            "external_reservoir_ec_mol",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--lithium-audit", type=Path, required=True)
    parser.add_argument("--amount-tolerance-mol", type=float, required=True)
    parser.add_argument("--volume-tolerance-m3", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_name(f".{output.name}.pending").exists():
        raise FileExistsError(f"dry-out audit output already exists: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"dry-out audit output directory does not exist: {output.parent}")

    source_path = args.from_run.resolve() / "summary.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    lithium_path = args.lithium_audit.resolve()
    lithium = json.loads(lithium_path.read_text(encoding="utf-8"))
    if source["config_sha256"] != _sha256(args.config):
        raise ValueError("pilot configuration differs from saved DFN run")
    if lithium["source_summary_sha256"] != _sha256(source_path):
        raise ValueError("lithium audit differs from saved DFN summary")
    if source.get("external_dryout_update_applied") is not False:
        raise ValueError("source DFN run already contains external dry-out feedback")
    if any(source[phase]["status"] != "completed" for phase in ("rpt100", "m101")):
        raise ValueError("both saved DFN phases must have completed named events")
    seed = config["reservoir_state"]["values"]
    if not _zero_reservoir(seed):
        raise ValueError("this audit requires the registered zero-excess reservoir seed")
    state = {
        "jelly_roll_lithium_mol": seed["jelly_roll_lithium_mol"],
        "jelly_roll_ec_mol": seed["jelly_roll_ec_mol"],
        "effective_wetted_fraction": seed["effective_wetted_fraction"],
    }
    sei_molar_volume = 10 ** config["seven_d_log10"][1]
    report = {
        "kind": "external_dryout_accounting_audit_without_dfn_feedback",
        "source_summary_sha256": _sha256(source_path),
        "source_config_sha256": _sha256(args.config),
        "source_lithium_audit_sha256": _sha256(lithium_path),
        "source_model_script_archive_sha256": _SOURCE_ARCHIVE_SHA256,
        "source_ec_molar_volume": {
            "value_m3_mol": _SOURCE_EC_MOLAR_VOLUME_M3_MOL,
            "reference": _SOURCE_SUPPLEMENT,
            "location": "Supplementary Table 8",
        },
        "ec_stoichiometry": "one EC mole per SEI lithium mole for planar and crack SEI",
        "sei_solid_volume_rule": "0.5 * lithium_moles_to_sei * seven_d_sei_partial_molar_volume",
        "plated_lithium_solid_volume_rule": "zero, matching commented-out source term",
        "zero_excess_reservoir_hypothesis": True,
        "amount_tolerance_mol": args.amount_tolerance_mol,
        "volume_tolerance_m3": args.volume_tolerance_m3,
        "external_dryout_feedback_applied_to_dfn": False,
        "phases": {},
    }
    for phase in ("rpt100", "m101"):
        observation = source[f"{phase}_dryout_observables"]
        values = observation["endpoint_values"]
        loss = observation["loss_increments_mol"]
        planar_li = loss["planar_sei_lithium_loss_mol"]
        crack_li = loss["crack_sei_lithium_loss_mol"]
        lam_li = lithium[phase]["lam_loss_mol"]
        particle_change = (
            values["particle_lithium_mol"][1] - values["particle_lithium_mol"][0]
        )
        other_pool_change = (
            particle_change + loss["plating_lithium_loss_mol"] + lam_li
        )
        batch = JouleMj1DryoutBatch(
            pore_volume_before_m3=observation["pore_volume_m3"][0],
            pore_volume_after_m3=observation["pore_volume_m3"][1],
            effective_wetted_fraction_before=state["effective_wetted_fraction"],
            reservoir_volume_before_m3=0.0,
            reservoir_lithium_before_mol=0.0,
            reservoir_ec_before_mol=0.0,
            jelly_roll_lithium_before_reaction_mol=state["jelly_roll_lithium_mol"],
            jelly_roll_lithium_after_reaction_before_mixing_mol=(
                values["electrolyte_lithium_mol"][1]
            ),
            jelly_roll_ec_before_reaction_mol=state["jelly_roll_ec_mol"],
            jelly_roll_ec_after_reaction_before_mixing_mol=(
                state["jelly_roll_ec_mol"] - planar_li - crack_li
            ),
            planar_sei=DryoutConsumption(
                planar_li, planar_li, 0.5 * planar_li * sei_molar_volume
            ),
            crack_sei=DryoutConsumption(
                crack_li, crack_li, 0.5 * crack_li * sei_molar_volume
            ),
            other_lithium_pool_change_mol=other_pool_change,
            plated_lithium_solid_volume_change_m3=0.0,
            other_solid_volume_change_m3=0.0,
            sei_partial_molar_volume_m3_mol=sei_molar_volume,
            ec_partial_molar_volume_m3_mol=_SOURCE_EC_MOLAR_VOLUME_M3_MOL,
            reservoir_volume_after_candidate_m3=0.0,
            reservoir_lithium_after_candidate_mol=0.0,
            reservoir_ec_after_candidate_mol=0.0,
            volume_tolerance_m3=args.volume_tolerance_m3,
            amount_tolerance_mol=args.amount_tolerance_mol,
            source_test_v_policy="record_only",
        )
        update = update_joule_mj1_dryout(batch)
        report["phases"][phase] = {
            "accepted": update.accepted,
            "rejection_reasons": update.rejection_reasons,
            "input": asdict(batch),
            "diagnostics": update.diagnostics,
            "post_mixing_state": None if update.state is None else asdict(update.state),
            "dfn_physical_state_valid": observation["physical_state_valid"],
        }
        if not update.accepted:
            break
        state = {
            "jelly_roll_lithium_mol": update.state.jelly_roll_lithium_mol,
            "jelly_roll_ec_mol": update.state.jelly_roll_ec_mol,
            "effective_wetted_fraction": update.state.effective_wetted_fraction,
        }
    temporary = output.with_name(f".{output.name}.pending")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"output": str(output), "phases": list(report["phases"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
