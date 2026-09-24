import numpy as np
import pandas as pd
import pytest
from calibration.sbi_engine import SBICalibrator, compute_weighted_loss, extract_simulation_features
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def test_sbi_calibration(tmp_path):
    spec_path = tmp_path / "stable_spec.json"
    spec_path.write_text(
        """
[
  {
    "name": "sei_kinetic_rate_constant",
    "targets": ["SEI kinetic rate constant [m.s-1]"],
    "bounds": [-12.2, -11.8],
    "transform": "log10"
  }
]
""".strip()
    )
    
    # Coarse grid and short cycles for fast SBI test run (<15 seconds)
    model_cfg = DegradationModelConfig(
        parameter_set="Marquis2019",
        model_options={"SEI": "ec reaction limited", "thermal": "lumped"},
        parameter_updates={
            "Ambient temperature [K]": 313.15,
            "Initial temperature [K]": 313.15,
            "Nominal cell capacity [A.h]": 0.740,
            "Lower voltage cut-off [V]": 2.7,
            "Upper voltage cut-off [V]": 4.2,
        },
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 5, "r_p": 5},
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Charge at 1C for 1 second or until 4.2 V",
            "Discharge at 1C for 1 second or until 2.7 V",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 0,
            "include_resistance": True,
            "dcir_measure_step_index": 1,
            "power_step_index": 1,
            "fixed_r50_ohm": 0.03,
            "pulse_pairs": [],
        }
    )
    
    calibrator = SBICalibrator(
        spec_path=str(spec_path),
        model_config=model_cfg,
        protocol=protocol_cfg
    )
    
    # Run calibration with 5 simulations in parallel (needs at least 5 to avoid N_train = 1 std nan)
    calibrated_params = calibrator.calibrate(x_obs=None, n_simulations=5, n_jobs=2)
    
    assert "sei_kinetic_rate_constant" in calibrated_params
    assert calibrated_params["sei_kinetic_rate_constant"] > 0


def test_project_calibration_spec_targets_exist_in_configured_parameter_set():
    import json
    from pathlib import Path
    from degradation.simulator import load_parameter_values_helper

    spec_path = Path(__file__).resolve().parents[1] / "configs" / "calibration_spec.json"
    config_path = Path(__file__).resolve().parents[1] / "configs" / "degradation_config.json"
    spec = json.loads(spec_path.read_text())
    parameter_set = json.loads(config_path.read_text())["parameter_set"]
    parameter_values = load_parameter_values_helper(parameter_set)
    missing = [
        target
        for item in spec
        for target in item["targets"]
        if target not in parameter_values
    ]

    assert missing == []


def test_active_degradation_config_uses_okane_full_mechanisms():
    import json
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[1] / "configs" / "degradation_config.json"
    config = json.loads(config_path.read_text())

    assert config["parameter_set"] == "OKane2023"
    assert config["initial_soc"] is None
    assert config["initial_stoichiometry_soc"] == pytest.approx(0.002)
    assert config["options"] == {
        "SEI": "interstitial-diffusion limited",
        "SEI on cracks": "true",
        "lithium plating": "partially reversible",
        "lithium plating porosity change": "true",
        "particle mechanics": [
            "swelling and cracking",
            "swelling only",
        ],
        "loss of active material": "stress-driven",
        "contact resistance": "true",
        "SEI film resistance": "distributed",
        "SEI porosity change": "true",
        "thermal": "lumped",
    }
    assert config["ocp_parameter_set"] == "Marquis2019"
    assert "open-circuit potential" not in config["options"]
    assert config["parameter_updates"]["Electrode height [m]"] == pytest.approx(0.0585)
    assert config["parameter_updates"]["Electrode width [m]"] == pytest.approx(0.0335)
    assert config["parameter_updates"]["Cell volume [m3]"] == pytest.approx(9.79875e-6)
    assert config["parameter_updates"]["Number of electrodes connected in parallel to make a cell"] == 11
    assert config["parameter_updates"]["Negative electrode active material volume fraction"] == pytest.approx(0.716)
    assert config["parameter_updates"]["Positive electrode active material volume fraction"] == pytest.approx(0.635)
    assert config["parameter_updates"]["Negative electrode porosity"] == pytest.approx(0.25639316407624945)
    assert config["parameter_updates"]["Positive electrode porosity"] == pytest.approx(0.365)
    assert config["parameter_updates"]["Separator porosity"] == pytest.approx(0.47)
    assert config["parameter_updates"]["Maximum concentration in negative electrode [mol.m-3]"] == pytest.approx(32544.0)
    assert config["parameter_updates"]["Maximum concentration in positive electrode [mol.m-3]"] == pytest.approx(52787.0)


def test_extract_simulation_features_filters_missing_checkpoint_for_training():
    sim_summary = pd.DataFrame(
        [
            {
                "checkpoint": 1,
                "soh_pct": 95.0,
                "r50_ohm": 0.03,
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
    assert penalized.shape == (10,)
    assert penalized[:5].tolist() == [95.0, 0.03, 2.0, 3.0, 1.0]
    assert penalized[5:10].tolist() == [0.0, 1.0, 100.0, 100.0, 100.0]


def test_extract_simulation_features_requires_checkpoint_zero_when_filtering_single_checkpoint():
    features = extract_simulation_features(
        sim_summary=pd.DataFrame(),
        sim_trace=pd.DataFrame(),
        checkpoints=[0],
        penalize_missing_checkpoints=False,
    )

    assert features is None


def test_extract_simulation_features_requires_resistance_for_five_channel_contract():
    summary = pd.DataFrame(
        [
            {
                "checkpoint": 1,
                "soh_pct": 95.0,
                "lli_pct": 1.0,
                "lam_ne_pct": 2.0,
                "lam_pe_pct": 3.0,
            }
        ]
    )

    assert extract_simulation_features(
        sim_summary=summary,
        sim_trace=pd.DataFrame(),
        checkpoints=[1],
        penalize_missing_checkpoints=False,
    ) is None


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

    assert features.tolist() == [95.0, 0.03, 5.0, 6.0, 7.0]


def test_experimental_features_keep_missing_dva_as_nan(tmp_path):
    from calibration.sbi_engine import extract_features_from_experimental_data

    summary = pd.DataFrame(
        [
            {
                "checkpoint": 1,
                "soh_pct": 95.0,
                "resistance_ohm": 0.03,
                "lli_pct": np.nan,
                "lam_ne_pct": np.nan,
                "lam_pe_pct": np.nan,
            }
        ]
    )
    summary_path = tmp_path / "summary.csv"
    traces_path = tmp_path / "traces.csv"
    summary.to_csv(summary_path, index=False)
    pd.DataFrame().to_csv(traces_path, index=False)

    features = extract_features_from_experimental_data(
        str(summary_path), str(traces_path), checkpoints=[1]
    )

    assert features[:2].tolist() == [95.0, 0.03]
    assert np.isnan(features[2:]).all()


def test_weighted_loss_uses_available_resistance_without_filling_missing_dva():
    x_obs = np.array([100.0, 0.05, np.nan, np.nan, np.nan])
    x_sim = np.array([90.0, 0.055, 99.0, 99.0, 99.0])

    assert compute_weighted_loss(x_sim, x_obs, checkpoints=[1], use_mpe=True) == pytest.approx(0.1)


def test_weighted_loss_uses_five_feature_degradation_contract():
    # Feature order: SOH, resistance, LLI, LAM_NE, LAM_PE.
    x_obs = np.array([100.0, 0.05, 10.0, 20.0, 30.0])
    x_sim = np.array([90.0, 0.055, 11.0, 22.0, 33.0])

    loss = compute_weighted_loss(x_sim, x_obs, checkpoints=[1], use_mpe=True)

    assert loss == pytest.approx(0.1)


def test_weighted_loss_skips_checkpoint_zero():
    cp0_obs = np.array([100.0, 0.02, 0.0, 0.0, 0.0])
    cp1_obs = np.array([90.0, 0.03, 5.0, 6.0, 7.0])
    x_obs = np.concatenate([cp0_obs, cp1_obs])

    cp0_bad = np.array([50.0, 0.9, 99.0, 99.0, 99.0])
    cp1_same = cp1_obs.copy()
    x_sim = np.concatenate([cp0_bad, cp1_same])

    assert compute_weighted_loss(x_sim, x_obs, checkpoints=[0, 1], use_mpe=True) == 0.0


def test_extract_simulation_features_requires_checkpoint_zero_when_filtering_incomplete():
    summary = pd.DataFrame(
        [{"checkpoint": 1, "soh_pct": 95.0, "r50_ohm": 0.03, "lli_pct": 1.0, "lam_ne_pct": 2.0, "lam_pe_pct": 3.0}]
    )

    features = extract_simulation_features(
        sim_summary=summary,
        sim_trace=pd.DataFrame(),
        checkpoints=[0, 1],
        penalize_missing_checkpoints=False,
    )

    assert features is None
