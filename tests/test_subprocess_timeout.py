import pytest
import numpy as np
from calibration.sbi_engine import run_sbi_single_simulation_worker
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def get_test_spec_and_theta():
    calibration_spec = [
        {
            "name": "sei_lithium_diffusivity",
            "targets": ["Inner SEI lithium interstitial diffusivity [m2.s-1]"],
            "transform": "log10",
            "bounds": [-22.0, -17.0]
        },
        {
            "name": "plating_rate_constant",
            "targets": ["Lithium plating kinetic rate constant [m.s-1]"],
            "transform": "log10",
            "bounds": [-12.0, -7.0]
        },
        {
            "name": "negative_lam_rate",
            "targets": ["Negative electrode LAM constant proportional term [s-1]"],
            "transform": "log10",
            "bounds": [-13.0, -7.0]
        },
        {
            "name": "negative_critical_stress",
            "targets": ["Negative electrode critical stress [Pa]"],
            "transform": "log10",
            "bounds": [6.0, 9.0]
        },
        {
            "name": "positive_lam_rate",
            "targets": ["Positive electrode LAM constant proportional term [s-1]"],
            "transform": "log10",
            "bounds": [-13.0, -7.0]
        }
    ]
    # Use physical parameters right in the middle of their bounds (converges very fast)
    theta_np = np.array([-19.5, -9.5, -10.0, 7.5, -10.0])
    return calibration_spec, theta_np

def test_subprocess_simulation_success():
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
    
    spec, theta = get_test_spec_and_theta()
    
    # Using a 60-second timeout which is more than enough for a converging simulation
    features = run_sbi_single_simulation_worker(
        theta_np=theta,
        calibration_spec=spec,
        model_config=model_cfg,
        protocol=protocol_cfg,
        checkpoints=[1],
        timeout=60
    )
    
    # 1 checkpoint with 5 degradation channels (SOH, R, LLI, LAM_NE, LAM_PE)
    assert len(features) == 5
    # The soh_pct should be around 100
    assert features[0] > 0.0


def test_subprocess_simulation_timeout():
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

    spec, theta = get_test_spec_and_theta()

    # When penalize_missing_checkpoints=False, timeout returns None
    features_none = run_sbi_single_simulation_worker(
        theta_np=theta,
        calibration_spec=spec,
        model_config=model_cfg,
        protocol=protocol_cfg,
        checkpoints=[1],
        timeout=0.1,
        penalize_missing_checkpoints=False,
    )
    assert features_none is None

    # When penalize_missing_checkpoints=True, timeout returns default penalty array
    features_penalized = run_sbi_single_simulation_worker(
        theta_np=theta,
        calibration_spec=spec,
        model_config=model_cfg,
        protocol=protocol_cfg,
        checkpoints=[1],
        timeout=0.1,
        penalize_missing_checkpoints=True,
    )
    assert np.array_equal(features_penalized, [0.0, 1.0, 100.0, 100.0, 100.0])
