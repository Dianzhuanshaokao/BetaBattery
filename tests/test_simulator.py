import pytest
import numpy as np
from degradation.protocol import parse_protocol
from degradation.simulator import DegradationModelConfig, ProtocolConfig, CoupledDegradationSimulator

def test_parse_protocol_simple():
    cfg = {"charge_c_rate": 1.5, "max_voltage_v": 4.2, "cutoff_current_a": 0.05}
    steps = parse_protocol(cfg)
    assert len(steps) == 2
    assert "Charge at 1.5C until 4.2V" in steps[0]
    assert "Hold at 4.2V until 0.05A" in steps[1]

def test_simulator_run():
    # Coarse grid and extremely short steps to run pybamm in <3 seconds
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 5, "r_p": 5}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
            "Rest for 1 second",
            "Charge at 0.1C for 1 second",
            "Hold at 4.2 V until C/100",
            "Rest for 1 second",
            "Discharge at 1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 5,
            "dcir_pulse_step_index": 6,
            "hppc_pulse_step_index": 6,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 3,
            "pulse_pairs": [],
        }
    )
    
    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    summary, traces, features = sim.run()
    
    assert len(summary) == 1
    assert "soh_pct" in summary.columns
    assert "dcir_ohm" in summary.columns
    assert "capacity_01c_ah" in summary.columns
