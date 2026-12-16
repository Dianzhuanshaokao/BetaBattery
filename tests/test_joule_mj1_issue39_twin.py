from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cccv_simulation.issue39_history import (
    HistoryStateError,
    build_checkpoint_identity,
    load_continuous_runner_state,
    save_continuous_runner_state,
)
from cccv_simulation.issue39_twin import (
    PairingConfigurationError,
    build_pairing_config,
    calculate_pairing_effects,
    compare_same_param_consistency,
    extract_diagnostic_rows,
    summarize_conservation,
    write_diagnostic_bundle,
)


@dataclass
class _FakeArm:
    name: str
    weights: list[float]
    lam_values: list[float]
    contact_resistances_ohm_m2: list[float] | None = None

    def record(self, base_lam: float) -> dict:
        return {
            "name": self.name,
            "weights": list(self.weights),
            "lam_values": list(self.lam_values),
            "contact_resistances_ohm_m2": self.contact_resistances_ohm_m2 or [0.0] * len(self.weights),
        }


class _FakeRunner:
    def __init__(self, arm, base_lam=1.0):
        self.arm = arm
        self.base_lam = base_lam
        self.X = np.array([1.0, 2.0])
        self.Z = np.array([0.5, -0.5])
        self.model_time_s = 10.0
        self.cumulative_discharge_ah = 0.25
        self.current_fractions = [0.8, 0.2]
        self.saved_payload = None

    def save_state(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=self.X, Z=self.Z)
        meta = path.with_suffix(".json")
        meta.write_text(
            json.dumps(
                {
                    "model_time_s": self.model_time_s,
                    "cumulative_discharge_ah": self.cumulative_discharge_ah,
                    "current_fractions": self.current_fractions,
                }
            ),
            encoding="utf-8",
        )
        self.saved_payload = (path, meta)
        return {"path": str(path), "metadata": str(meta)}

    def load_state(self, path: Path):
        path = Path(path)
        payload = np.load(path)
        self.X = np.asarray(payload["X"], dtype=float)
        self.Z = np.asarray(payload["Z"], dtype=float)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.model_time_s = float(meta["model_time_s"])
        self.cumulative_discharge_ah = float(meta["cumulative_discharge_ah"])
        self.current_fractions = [float(v) for v in meta["current_fractions"]]
        return {"path": str(path), "metadata": str(path.with_suffix(".json"))}


def test_pairing_config_t3_u3_definitions_and_area_weight_once() -> None:
    base = 3.981072e-9
    config = build_pairing_config(
        base,
        f=0.2,
        lambdas=(1.0, 3.0),
        t2_ratio=4.0,
        u3_recal_lam_ratio=1.07,
    )
    arms = {item["label"]: item for item in config["arms"]}
    assert set(arms) == {
        "u0_uniform_k0",
        "t1_twin_r1",
        "t2_twin_r4",
        "t3_twin_lambda3",
        "u3_uniform_lambda3",
        "u3_recal_uniform",
    }
    assert len(config["skipped_aliases"]) == 1
    assert config["skipped_aliases"][0]["lambda"] == 1.0
    assert np.isclose(arms["u0_uniform_k0"]["area_weighted_mean_ratio"], 1.0)
    assert np.isclose(arms["t1_twin_r1"]["area_weighted_mean_ratio"], 1.0)
    assert np.isclose(arms["t2_twin_r4"]["lam_ratios_to_base"][0], 0.625)
    assert np.isclose(arms["t2_twin_r4"]["lam_ratios_to_base"][1], 2.5)
    assert np.isclose(arms["t2_twin_r4"]["area_weighted_mean_ratio"], 1.0)
    assert np.isclose(arms["t3_twin_lambda3"]["lam_ratios_to_base"][0], 1.0)
    assert np.isclose(arms["t3_twin_lambda3"]["lam_ratios_to_base"][1], 3.0)
    assert np.isclose(arms["u3_uniform_lambda3"]["lam_ratios_to_base"][0], 1.4)
    assert np.isclose(arms["t3_twin_lambda3"]["area_weighted_mean_ratio"], 1.4)
    assert np.isclose(arms["u3_uniform_lambda3"]["area_weighted_mean_ratio"], 1.4)
    assert np.isclose(arms["u3_recal_uniform"]["lam_ratios_to_base"][0], 1.07)
    # Area weights are applied once: sum(w_i * k_i), not w_i applied to both branches.
    assert np.isclose(
        arms["t3_twin_lambda3"]["area_weighted_mean_lam"],
        base * (0.8 * 1.0 + 0.2 * 3.0),
    )
    arm_spec = next(arm for arm in config["arms"] if arm["role"] == "t3_fixed_normal_region")
    assert arm_spec["weights"] == [0.8, 0.2]


def test_pairing_config_rejects_invalid_inputs() -> None:
    with pytest.raises(PairingConfigurationError):
        build_pairing_config(1.0, f=0.0)
    with pytest.raises(PairingConfigurationError):
        build_pairing_config(1.0, f=1.0)
    with pytest.raises(PairingConfigurationError):
        build_pairing_config(1.0, f=0.2, lambdas=(0.0,))
    with pytest.raises(PairingConfigurationError):
        build_pairing_config(-1.0, f=0.2)


def test_spatial_increment_and_mean_coefficient_effect_are_separated() -> None:
    config = build_pairing_config(1.0, f=0.2, lambdas=(3.0,), u3_recal_lam_ratio=1.07)
    capacity = {
        "u0_uniform_k0": [3.0, 2.99, 2.90],  # L = 0.10
        "t1_twin_r1": [3.0, 2.99, 2.90],
        "t2_twin_r4": [3.0, 2.98, 2.88],  # L = 0.12
        "t3_twin_lambda3": [3.0, 2.97, 2.87],  # L = 0.13
        "u3_uniform_lambda3": [3.0, 2.99, 2.895],  # L = 0.105
        "u3_recal_uniform": [3.0, 2.985, 2.89],  # L = 0.11
    }
    effects = calculate_pairing_effects(capacity, config)["effects"]
    item = effects["lambda_3"]
    assert np.isclose(item["mean_coefficient_effect_mah"], 0.005)
    assert np.isclose(item["spatial_increment_mah"], 0.025)
    assert np.isclose(item["first_capacity_difference_mah"], 0.0)
    assert np.isclose(item["final_capacity_difference_mah"], -0.025)
    assert np.isclose(item["relative_to_first_final_mah"], -0.025)
    assert np.isclose(effects["t2_fixed_mean"]["spatial_increment_vs_u0_mah"], 0.02)
    assert np.isclose(effects["recalibrated_uniform"]["effect_vs_u0_mah"], 0.01)


def test_diagnostic_rows_and_conservation_summary() -> None:
    report = {
        "arms": [
            {
                "name": "u0_uniform_k0",
                "weights": [1.0],
                "initial_diagnostics": {
                    "branches": [
                        {
                            "variables": {
                                "Loss of lithium due to loss of active material in negative electrode [mol]": {"mean": 0.0},
                                "Negative electrode active material volume fraction": {"mean": 0.5},
                            }
                        }
                    ]
                },
                "cycles": [
                    {
                        "cycle_number": 401,
                        "discharge_capacity_mah": 3.0,
                        "end_diagnostics": {"branches": [{}]},
                        "boundary_update": {"branches": [{"new_fraction": 0.95, "beta": 1.0, "dry_pore_after_m3": 0.0, "next_local": {"pore_volume_m3": 1.0}}]},
                    },
                    {
                        "cycle_number": 402,
                        "discharge_capacity_mah": 2.99,
                        "end_diagnostics": {"branches": [{}]},
                        "boundary_update": {"branches": [{"new_fraction": 0.95, "external_diagnostics": {"reaction_ec_balance_residual_mol": 0.0, "physical_pore_volume_conservation_residual_m3": 0.0}, "audit": {"passed": True}}]},
                    },
                ],
            },
            {
                "name": "t3_twin_lambda3",
                "weights": [0.8, 0.2],
                "initial_diagnostics": {
                    "branches": [
                        {
                            "variables": {
                                "Loss of lithium due to loss of active material in negative electrode [mol]": {"mean": 0.0},
                                "Negative electrode active material volume fraction": {"mean": 0.5},
                            }
                        },
                        {
                            "variables": {
                                "Loss of lithium due to loss of active material in negative electrode [mol]": {"mean": 0.0},
                                "Negative electrode active material volume fraction": {"mean": 0.5},
                            }
                        },
                    ]
                },
                "cycles": [
                    {
                        "cycle_number": 401,
                        "discharge_capacity_mah": 3.0,
                        "end_diagnostics": {
                            "branches": [
                                {
                                    "fraction": 0.76,
                                    "current_share": 0.8001,
                                    "variables": {
                                        "Loss of lithium due to loss of active material in negative electrode [mol]": {"mean": 0.0004},
                                        "Negative electrode active material volume fraction": {"mean": 0.49999},
                                        "X-averaged negative electrode lithium plating reaction overpotential [V]": {"min": 0.3},
                                        "Loss of lithium to negative lithium plating [mol]": {"mean": 1.0e-5},
                                        "Negative dead lithium concentration [mol.m-3]": {"mean": 2.0},
                                    },
                                },
                                {
                                    "fraction": 0.19,
                                    "current_share": 0.1999,
                                    "variables": {
                                        "Loss of lithium due to loss of active material in negative electrode [mol]": {"mean": 0.0012},
                                        "Negative electrode active material volume fraction": {"mean": 0.49997},
                                        "X-averaged negative electrode lithium plating reaction overpotential [V]": {"min": 0.29},
                                        "Loss of lithium to negative lithium plating [mol]": {"mean": 1.0e-5},
                                        "Negative dead lithium concentration [mol.m-3]": {"mean": 2.0},
                                    },
                                },
                            ]
                        },
                        "boundary_update": {
                            "whole_cell_lithium_residual_sum_mol": 1e-13,
                            "branches": [
                                {
                                    "new_fraction": 0.7601,
                                    "beta": 0.999,
                                    "dry_pore_after_m3": 1e-7,
                                    "next_local": {"pore_volume_m3": 1e-6},
                                    "external_diagnostics": {
                                        "reaction_ec_balance_residual_mol": 1e-17,
                                        "physical_pore_volume_conservation_residual_m3": 0.0,
                                    },
                                    "audit": {"passed": True},
                                },
                                {
                                    "new_fraction": 0.1900,
                                    "beta": 0.999,
                                    "dry_pore_after_m3": 2.5e-8,
                                    "next_local": {"pore_volume_m3": 2.5e-7},
                                    "external_diagnostics": {
                                        "reaction_ec_balance_residual_mol": 1e-17,
                                        "physical_pore_volume_conservation_residual_m3": 0.0,
                                    },
                                    "audit": {"passed": True},
                                },
                            ],
                        },
                    }
                ],
            },
        ]
    }
    rows = extract_diagnostic_rows(report)
    t3_rows = [row for row in rows if row["arm"] == "t3_twin_lambda3"]
    assert len(t3_rows) == 1
    row = t3_rows[0]
    assert np.isclose(row["capacity_diff_vs_u0_mah"], 0.0)
    assert np.isclose(row["max_abs_share_minus_weight"], 1e-4)
    assert np.isclose(row["b0_lam_areal_increment_mol_per_weight"], 0.0004 / 0.8)
    assert np.isclose(row["b1_lam_areal_increment_mol_per_weight"], 0.0012 / 0.2)
    assert np.isclose(row["b1_wetting_fraction_share_minus_weight"], 0.1900 / (0.7601 + 0.1900) - 0.2)
    conservation = summarize_conservation(report)
    assert conservation["t3_twin_lambda3"]["all_branch_audits_passed"] is True
    assert np.isclose(
        conservation["t3_twin_lambda3"]["max_whole_cell_lithium_residual_mol"], 1e-13
    )


def test_same_param_consistency_comparator_pass_and_fail() -> None:
    metrics = {
        "capacity_abs_diff_mah": 1e-6,
        "phase_duration_abs_diff_s": 1e-4,
        "phase_dq_abs_diff_mah": 1e-4,
        "voltage_abs_diff_v": 1e-12,
        "fraction_sum_abs_diff": 1e-10,
        "dry_pore_sum_abs_diff_m3": 1e-16,
        "lam_sum_abs_diff_mol": 1e-12,
        "whole_cell_lithium_residual_mol": 1e-14,
        "conserved_ec_diff_mol": 1e-13,
    }
    assert compare_same_param_consistency(metrics, dict(metrics))["passed"] is True
    bad = dict(metrics)
    bad["capacity_abs_diff_mah"] = 0.01
    result = compare_same_param_consistency(metrics, bad)
    assert result["passed"] is False
    assert result["gates"]["capacity_abs_diff_mah"] is False
    missing = dict(metrics)
    missing.pop("voltage_abs_diff_v")
    assert compare_same_param_consistency(metrics, missing)["passed"] is False


def test_diagnostic_bundle_write_refuses_overwrite(tmp_path: Path) -> None:
    report = {"arms": [{"name": "u0_uniform_k0", "weights": [1.0], "cycles": [{"cycle_number": 1, "discharge_capacity_mah": 3.0}]}]}
    out = tmp_path / "diag"
    summary = write_diagnostic_bundle(report, out)
    assert summary["rows"] == 1
    assert (out / "issue39_twin_diagnostics.csv").is_file()
    with pytest.raises(FileExistsError):
        write_diagnostic_bundle(report, out)


def _identity(tmp_path: Path):
    checkpoint = tmp_path / "endpoint_checkpoint.json"
    checkpoint.write_text('{"cell_id": 55, "rpt_cycle": 200}', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"heldout_cells_excluded_verified": true}', encoding="utf-8")
    return build_checkpoint_identity(
        checkpoint,
        cell_id=55,
        rpt_cycle=200,
        protocol_history="DHMMM",
        clean_lineage_verified=True,
        clean_manifest_path=manifest,
    )


def test_continuous_history_save_load_roundtrip_and_validation(tmp_path: Path) -> None:
    identity = _identity(tmp_path)
    arm = _FakeArm("t3_twin_lambda3", [0.8, 0.2], [1.0, 3.0])
    runner = _FakeRunner(arm)
    runner.model_time_s = 20.0
    runner.cumulative_discharge_ah = 0.5
    rows = [
        {"cycle": 401, "model_time_s": 10.0, "capacity_mah": 3.0},
        {"cycle": 402, "model_time_s": 20.0, "capacity_mah": 2.99},
    ]
    state_path = tmp_path / "state.npz"
    saved = save_continuous_runner_state(
        runner,
        state_path,
        checkpoint_identity=identity,
        history_rows=rows,
        last_cycle=402,
    )
    assert Path(saved["history_path"]).is_file()
    with pytest.raises(FileExistsError):
        save_continuous_runner_state(
            runner,
            state_path,
            checkpoint_identity=identity,
            history_rows=rows,
            last_cycle=402,
        )
    restored = _FakeRunner(_FakeArm("t3_twin_lambda3", [0.8, 0.2], [1.0, 3.0]))
    loaded = load_continuous_runner_state(
        restored,
        state_path,
        expected_checkpoint_identity=identity,
        expected_next_cycle=403,
    )
    assert loaded["next_cycle"] == 403
    assert restored.model_time_s == 20.0
    assert np.array_equal(restored.X, runner.X)
    assert len(loaded["history_payload"]["history_rows"]) == 2
    # Arm mismatch, cycle gap, and wrong next cycle must fail closed.
    wrong_arm = _FakeRunner(_FakeArm("p3", [0.8, 0.2], [1.0, 3.0]))
    with pytest.raises(HistoryStateError):
        load_continuous_runner_state(wrong_arm, state_path, expected_checkpoint_identity=identity)
    with pytest.raises(HistoryStateError):
        save_continuous_runner_state(
            runner,
            tmp_path / "gap.npz",
            checkpoint_identity=identity,
            history_rows=[{"cycle": 401, "model_time_s": 1.0}, {"cycle": 403, "model_time_s": 2.0}],
            last_cycle=403,
        )
    with pytest.raises(HistoryStateError):
        save_continuous_runner_state(
            runner,
            tmp_path / "time_back.npz",
            checkpoint_identity=identity,
            history_rows=[{"cycle": 401, "model_time_s": 2.0}, {"cycle": 402, "model_time_s": 1.0}],
            last_cycle=402,
        )
    with pytest.raises(HistoryStateError):
        load_continuous_runner_state(
            restored, state_path, expected_checkpoint_identity=identity, expected_next_cycle=404
        )


def test_unclean_checkpoint_identity_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "endpoint_checkpoint.json"
    checkpoint.write_text('{"cell_id": 55}', encoding="utf-8")
    with pytest.raises(HistoryStateError):
        build_checkpoint_identity(
            checkpoint,
            cell_id=55,
            rpt_cycle=200,
            protocol_history="DHMMM",
            clean_lineage_verified=False,
        )


class _FakeCycleRunner(_FakeRunner):
    def __init__(self, arm, base_lam=1.0):
        super().__init__(arm, base_lam)
        self.initial_diagnostics = {"branches": [{"variables": {}} for _ in arm.weights]}
        self._cycle = 200
        self.model_time_s = 0.0
        self.cumulative_discharge_ah = 0.0
        self.current_fractions = [0.8, 0.2][: len(arm.weights)]

    def run_cycle(self, cycle, protocol_code):
        self._cycle = cycle
        self.model_time_s += 100.0
        self.cumulative_discharge_ah += 0.0027
        branches = [
            {
                "fraction": 0.7,
                "current_share": self.arm.weights[i],
                "variables": {
                    "Loss of lithium due to loss of active material in negative electrode [mol]": {"mean": 0.0},
                    "Negative electrode active material volume fraction": {"mean": 0.5},
                },
            }
            for i in range(len(self.arm.weights))
        ]
        boundary_branches = [
            {
                "new_fraction": 0.7,
                "beta": 1.0,
                "dry_pore_after_m3": 0.0,
                "next_local": {"pore_volume_m3": 1e-6},
                "audit": {"passed": True},
                "external_diagnostics": {
                    "reaction_ec_balance_residual_mol": 0.0,
                    "physical_pore_volume_conservation_residual_m3": 0.0,
                },
            }
            for _ in self.arm.weights
        ]
        return {
            "cycle_number": cycle,
            "discharge_capacity_mah": 3.0 - 0.001 * (cycle - 200),
            "charge_capacity_mah": 3.0,
            "wall_time_s": 1.0,
            "phases": [],
            "end_diagnostics": {"branches": branches},
            "boundary_update": {
                "branches": boundary_branches,
                "whole_cell_lithium_residual_sum_mol": 1e-14,
            },
        }


def test_clean_gated_runner_writes_history_and_diagnostics(tmp_path: Path) -> None:
    from cccv_simulation.issue39_runner import run_issue39_pairing

    results = tmp_path / "results"
    base = results / "CCCV/clean/cell_54/rpt_200"
    checkpoint = base / "continuation_tail" / "endpoint_checkpoint.json"
    checkpoint.parent.mkdir(parents=True)
    (checkpoint.parent / "native_state.pkl").write_bytes(b"state")
    payload = {
        "cell_id": 54,
        "rpt_cycle": 200,
        "provenance": {
            "cell_id": 54,
            "rpt_cycle": 200,
            "protocol_code": "DDHHH",
            "heldout_cells_excluded_verified": True,
            "test48_read": False,
            "sealed_cells_accessed": [],
        },
    }
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    manifest = tmp_path / "clean_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "scope": "issue38_track_b_clean_dev51",
                "heldout_cells_excluded_verified": True,
                "test48_read": False,
                "sealed_cells_accessed": [],
                "checkpoint_json_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "run_out"
    summary = run_issue39_pairing(
        checkpoint_path=checkpoint,
        clean_manifest_path=manifest,
        results_root=results,
        data_root=tmp_path / "data",
        repo_root=Path(__file__).resolve().parents[1],
        output_dir=output,
        protocol_history="DDHHH",
        protocol_code="H",
        start_cycle=201,
        cycles=2,
        lambdas=(3.0,),
        base_lam=1.0,
        runner_factory=lambda **kwargs: _FakeCycleRunner(kwargs["arm"], base_lam=1.0),
        arm_spec_factory=lambda config: [
            _FakeArm(item["label"], item["weights"], item["lam_values"]) for item in config["arms"]
        ],
    )
    assert summary["diagnostics"]["rows"] == 10  # 5 arms x 2 cycles
    assert (output / "diagnostics" / "issue39_twin_diagnostics.csv").is_file()
    assert (output / "run_summary.json").is_file()
    assert any((output / "states").rglob("*.history.json"))


def test_continuation_stages_preserve_real_protocol_order():
    from cccv_simulation.issue39_twin_rpt import continuation_stages

    # Resuming from a state saved at cycle339 (after RPT300): cycles340-400, RPT400, cycles401-458.
    stages = continuation_stages("DHMMM", last_cycle=339, end_cycle=458)
    assert stages == [
        {"type": "cycles", "protocol_code": "M", "start_cycle": 340, "end_cycle": 400},
        {"type": "rpt", "rpt_cycle": 400},
        {"type": "cycles", "protocol_code": "M", "start_cycle": 401, "end_cycle": 458},
    ]
    # Resuming immediately after cycle200 but before RPT200 keeps RPT200 before cycle201.
    stages200 = continuation_stages("DHMMM", last_cycle=200, end_cycle=201)
    assert stages200 == [
        {"type": "rpt", "rpt_cycle": 200},
        {"type": "cycles", "protocol_code": "M", "start_cycle": 201, "end_cycle": 201},
    ]
    # Resuming after cycle300 keeps RPT300 before cycles301-303.
    stages300 = continuation_stages("DHMMM", last_cycle=300, end_cycle=303)
    assert stages300 == [
        {"type": "rpt", "rpt_cycle": 300},
        {"type": "cycles", "protocol_code": "M", "start_cycle": 301, "end_cycle": 303},
    ]
    with pytest.raises(Exception):
        continuation_stages("DHMMM", last_cycle=339, end_cycle=339)


def test_rpt_conservation_summary_flags_branch_audit_failure():
    from cccv_simulation.issue39_twin_rpt import _rpt_conservation_summary

    good = {
        "batches": [
            {
                "boundary_update": {
                    "whole_cell_lithium_residual_sum_mol": 2e-14,
                    "branches": [
                        {
                            "audit": {"passed": True},
                            "external_diagnostics": {
                                "reaction_ec_balance_residual_mol": 1e-18,
                                "physical_pore_volume_conservation_residual_m3": 0.0,
                            },
                        }
                    ],
                }
            }
        ]
    }
    summary = _rpt_conservation_summary([good])
    assert summary["all_branch_audits_passed"] is True
    assert summary["batches_checked"] == 1
    bad = {
        "batches": [
            {
                "boundary_update": {
                    "branches": [{"audit": {"passed": False}, "external_diagnostics": {}}]
                }
            }
        ]
    }
    assert _rpt_conservation_summary([bad])["all_branch_audits_passed"] is False


def test_history_load_accepts_legacy_identity_missing_nonactive_tier_flag(tmp_path):
    from cccv_simulation.issue39_history import build_checkpoint_identity, load_continuous_runner_state, save_continuous_runner_state

    checkpoint = tmp_path / "endpoint_checkpoint.json"
    checkpoint.write_text("{}", encoding="utf-8")
    identity = build_checkpoint_identity(
        checkpoint,
        cell_id=55,
        rpt_cycle=100,
        protocol_history="DHMMM",
        clean_lineage_verified=False,
        lineage_tier="historical_mechanism",
        lineage_label="historical_mechanism_stage_a_cell55_lineage_limited",
    )
    # Simulate an old saved history whose identity predates the clean-11D tier flag.
    saved_identity = dict(identity)
    saved_identity.pop("clean_cell_conditioned_11d_prior7d_mechanism_only")
    arm = _FakeArm("t1_twin_r1", [0.8, 0.2], [1.0, 1.0])
    base = _FakeRunner(arm, base_lam=1.0)
    runner = _FakeRunner(arm, base_lam=1.0)
    # FakeRunner must expose the historical tier flag for save validation.
    saved_identity["historical_mechanism_only"] = True
    path = tmp_path / "cycle_0101.npz"
    save_continuous_runner_state(
        runner,
        path,
        checkpoint_identity=saved_identity,
        history_rows=[{"cycle": 101, "model_time_s": 1.0}],
        last_cycle=101,
        next_cycle=102,
    )
    # Rewrite metadata identity exactly as an older file lacking the new flag.
    history_path = path.with_suffix(".history.json")
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    payload["checkpoint_identity"].pop("clean_cell_conditioned_11d_prior7d_mechanism_only", None)
    history_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_continuous_runner_state(
        base,
        path,
        expected_checkpoint_identity=identity,
        expected_next_cycle=102,
    )
    assert loaded["next_cycle"] == 102
