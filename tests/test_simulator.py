import pytest
import numpy as np
from degradation.protocol import parse_protocol
from degradation.simulator import CoupledDegradationSimulator

def test_parse_protocol_simple():
    cfg = {"charge_c_rate": 1.5, "max_voltage_v": 4.2, "cutoff_current_a": 0.05}
    steps = parse_protocol(cfg)
    assert len(steps) == 2
    assert "Charge at 1.5C until 4.2V" in steps[0]
    assert "Hold at 4.2V until 0.05A" in steps[1]

def test_simulator_run():
    sim = CoupledDegradationSimulator()
    protocol = {
        "steps": [
            "Charge at 1C for 1 minute"
        ]
    }
    df_ts, df_cycle = sim.run_simulation(protocol, cycles=1)
    assert not df_ts.empty
    assert "Current [A]" in df_ts.columns
    assert len(df_cycle) == 1
    assert "Capacity [A.h]" in df_cycle.columns
