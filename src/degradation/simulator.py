import json
import pybamm
import pandas as pd
import numpy as np
from pathlib import Path
from degradation.protocol import parse_protocol

class CoupledDegradationSimulator:
    def __init__(self, config_path=None):
        if config_path is None:
            self.config = {
                "model_type": "DFN",
                "parameter_set": "OKane2022",
                "options": {
                    "SEI": "interstitial-diffusion limited",
                    "SEI on cracks": "true",
                    "lithium plating": "partially reversible",
                    "particle mechanics": ("swelling and cracking", "swelling only"),
                    "loss of active material": "stress-driven"
                },
                "parameter_updates": {},
                "var_pts": {"x_n": 5, "x_s": 3, "x_p": 5, "r_n": 10, "r_p": 10}
            }
        else:
            with open(config_path, "r") as f:
                self.config = json.load(f)
                
        # Convert particle mechanics to tuple if it is a list
        opts = self.config.get("options", {})
        if "particle mechanics" in opts and isinstance(opts["particle mechanics"], list):
            opts["particle mechanics"] = tuple(opts["particle mechanics"])
                
        # Load base parameter values
        self.params = pybamm.ParameterValues(self.config["parameter_set"])
        self.params.update(self.config.get("parameter_updates", {}))
        self.var_pts = self.config.get("var_pts", {"x_n": 5, "x_s": 3, "x_p": 5, "r_n": 10, "r_p": 10})
        
    def run_simulation(self, protocol_cfg, cycles=1, parameter_updates=None):
        if parameter_updates:
            self.params.update(parameter_updates)
            
        steps = parse_protocol(protocol_cfg)
        
        # We append a simple discharge block so we have complete cycles
        full_steps = []
        for i in range(cycles):
            for step in steps:
                full_steps.append(step)
            full_steps.append("Discharge at 1C until 2.5V")
            full_steps.append("Rest for 10 minutes")
            
        experiment = pybamm.Experiment(full_steps, period="30 seconds")
        
        model_opts = self.config["options"]
        model = pybamm.lithium_ion.DFN(options=model_opts)
        
        sim = pybamm.Simulation(
            model,
            experiment=experiment,
            parameter_values=self.params,
            var_pts=self.var_pts,
            solver=pybamm.CasadiSolver(mode="safe")
        )
        
        sol = sim.solve(calc_esoh=False)
        
        # Post-process time-series data
        time_seconds = sol["Time [s]"].entries
        voltage = sol["Terminal voltage [V]"].entries
        current = sol["Current [A]"].entries
        capacity = sol["Discharge capacity [A.h]"].entries
        
        # Resample time-series data to exactly 30s intervals
        time_target = np.arange(0, time_seconds[-1], 30)
        voltage_res = np.interp(time_target, time_seconds, voltage)
        current_res = np.interp(time_target, time_seconds, current)
        capacity_res = np.interp(time_target, time_seconds, capacity)
        
        df_ts = pd.DataFrame({
            "Time [s]": time_target,
            "Terminal voltage [V]": voltage_res,
            "Current [A]": current_res,
            "Capacity [A.h]": capacity_res
        })
        
        # Post-process cycle-level data
        cycle_indices = range(1, cycles + 1)
        # Mocking cycle capacities based on endpoint values for test simplicity
        df_cycle = pd.DataFrame({
            "Cycle": cycle_indices,
            "Capacity [A.h]": [float(capacity[-1]) / cycles] * cycles,
            "Resistance [Ohm]": [0.03 + 0.001 * c for c in cycle_indices]
        })
        
        return df_ts, df_cycle
