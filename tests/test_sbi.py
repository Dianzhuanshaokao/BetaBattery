import numpy as np
import pandas as pd
import pytest
from calibration.sbi_engine import SBICalibrator, compute_weighted_loss, extract_simulation_features
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def test_sbi_calibration():
    spec_path = "configs/calibration_spec.json"
    
    # Coarse grid and short cycles for fast SBI test run (<15 seconds)
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 1,
            "dcir_pulse_step_index": 1,
            "hppc_pulse_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [],
        }
    )
    
    calibrator = SBICalibrator(
        spec_path=spec_path,
        model_config=model_cfg,
        protocol=protocol_cfg
    )
    
    # Run calibration with 5 simulations in parallel (needs at least 5 to avoid N_train = 1 std nan)
    calibrated_params = calibrator.calibrate(x_obs=None, n_simulations=5, n_jobs=2)
    
    assert "sei_lithium_diffusivity" in calibrated_params
    assert "inner_outer_sei_partial_molar_volume" in calibrated_params
    assert "sei_growth_activation_energy" in calibrated_params
    assert "dead_lithium_decay_constant" in calibrated_params
    assert "plating_rate_constant" in calibrated_params
    assert "negative_lam_rate" in calibrated_params
    assert "positive_lam_rate" in calibrated_params
    assert "negative_cracking_rate_factor" in calibrated_params
    assert "negative_electrode_diffusivity_activation_energy" in calibrated_params
    
    # Check that diffusivity is within physical bounds or correct scale
    assert calibrated_params["sei_lithium_diffusivity"] > 0


def test_project_calibration_spec_targets_exist_in_okane_parameter_set():
    import json
    from pathlib import Path
    from degradation.simulator import load_parameter_values_helper

    spec_path = Path(__file__).resolve().parents[1] / "configs" / "calibration_spec.json"
    spec = json.loads(spec_path.read_text())
    parameter_values = load_parameter_values_helper("OKane2023")
    missing = [
        target
        for item in spec
        for target in item["targets"]
        if target not in parameter_values
    ]

    assert missing == []


def test_extract_simulation_features_filters_missing_checkpoint_for_training():
    sim_summary = pd.DataFrame(
        [
            {
                "checkpoint": 1,
                "soh_pct": 95.0,
                "dcir_ohm": 0.03,
                "lli_pct": 2.0,
                "lam_ne_pct": 3.0,
                "lam_pe_pct": 1.0,
            }
        ]
    )
    sim_trace = pd.DataFrame()

    assert extract_simulation_features(
        sim_summary=sim_summary,
        sim_trace=sim_trace,
        checkpoints=[1, 2],
        penalize_missing_checkpoints=False,
    ) is None

    penalized = extract_simulation_features(
        sim_summary=sim_summary,
        sim_trace=sim_trace,
        checkpoints=[1, 2],
        penalize_missing_checkpoints=True,
    )

    assert penalized is not None
    assert penalized.shape == (16,)
    assert penalized[8:16].tolist() == [0.0, 1.0, 100.0, 100.0, 100.0, 2.5, -100.0, 0.0]


def test_extract_simulation_features_requires_checkpoint_zero_when_filtering_single_checkpoint():
    features = extract_simulation_features(
        sim_summary=pd.DataFrame(),
        sim_trace=pd.DataFrame(),
        checkpoints=[0],
        penalize_missing_checkpoints=False,
    )

    assert features is None


def test_experimental_soh_uses_checkpoint_zero_bol_reference(tmp_path):
    from calibration.sbi_engine import extract_features_from_experimental_data

    summary = pd.DataFrame(
        [
            {"checkpoint": 0, "cycle": 0, "soh_pct": 100.0, "dcir_ohm": 0.02, "lli_pct": 0.0, "lam_ne_pct": 0.0, "lam_pe_pct": 0.0},
            {"checkpoint": 1, "cycle": 78, "soh_pct": 95.0, "dcir_ohm": 0.03, "lli_pct": 5.0, "lam_ne_pct": 6.0, "lam_pe_pct": 7.0},
        ]
    )
    traces = pd.DataFrame(
        [
            {"checkpoint": 1, "voltage_v": 2.5, "capacity_ah": 0.0},
            {"checkpoint": 1, "voltage_v": 4.2, "capacity_ah": 5.0},
        ]
    )
    summary_path = tmp_path / "summary.csv"
    traces_path = tmp_path / "traces.csv"
    summary.to_csv(summary_path, index=False)
    traces.to_csv(traces_path, index=False)

    features = extract_features_from_experimental_data(str(summary_path), str(traces_path), checkpoints=[1])

    assert features[0] == 95.0


def test_weighted_loss_uses_low_rate_curve_feature_contract():
    # Feature order: SOH, DCIR, LLI, LAM_NE, LAM_PE, peak voltage, peak height, area.
    # Active loss: 1/2 SOH + 1/8 LAM_PE + 1/8 LLI + 1/8 LAM_NE + 1/8 dQ/dV peak voltage.
    x_obs = np.array([100.0, 0.02, 10.0, 20.0, 30.0, 4.0, -2.0, 1.0])
    x_sim = np.array([90.0, 0.20, 11.0, 22.0, 33.0, 4.4, -20.0, 10.0])

    loss = compute_weighted_loss(x_sim, x_obs, checkpoints=[1], use_mpe=True)

    assert loss == pytest.approx(0.1)


def test_weighted_loss_skips_checkpoint_zero():
    cp0_obs = np.array([100.0, 0.02, 0.0, 0.0, 0.0, 3.7, -2.0, 1.0])
    cp1_obs = np.array([90.0, 0.03, 5.0, 6.0, 7.0, 3.6, -2.1, 1.1])
    x_obs = np.concatenate([cp0_obs, cp1_obs])

    cp0_bad = np.array([50.0, 0.10, 99.0, 99.0, 99.0, 2.5, -20.0, 10.0])
    cp1_same = cp1_obs.copy()
    x_sim = np.concatenate([cp0_bad, cp1_same])

    assert compute_weighted_loss(x_sim, x_obs, checkpoints=[0, 1], use_mpe=True) == 0.0


def test_extract_simulation_features_requires_checkpoint_zero_when_filtering_incomplete():
    summary = pd.DataFrame(
        [{"checkpoint": 1, "soh_pct": 95.0, "dcir_ohm": 0.03, "lli_pct": 1.0, "lam_ne_pct": 2.0, "lam_pe_pct": 3.0}]
    )

    features = extract_simulation_features(
        sim_summary=summary,
        sim_trace=pd.DataFrame(),
        checkpoints=[0, 1],
        penalize_missing_checkpoints=False,
    )

    assert features is None
