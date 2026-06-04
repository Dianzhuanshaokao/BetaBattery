import pytest
from degradation.simulator import DegradationModelConfig, select_solver, CoupledDegradationSimulator, ProtocolConfig
import pybamm

def test_idaklu_solver_config_default():
    config = DegradationModelConfig()
    assert config.solver_preference == "idaklu"

def test_select_solver_idaklu():
    config = DegradationModelConfig(solver_preference="idaklu")
    solver = select_solver(config)
    assert isinstance(solver, pybamm.IDAKLUSolver)

def test_idaklu_simulator_run():
    model_cfg = DegradationModelConfig(
        solver_preference="idaklu",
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
    
    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    summary, traces, features = sim.run()
    
    assert len(summary) == 1
    assert "soh_pct" in summary.columns
