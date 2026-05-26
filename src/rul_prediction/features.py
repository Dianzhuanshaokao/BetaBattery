import numpy as np

def extract_early_life_features(cycle_data):
    capacities = np.array(cycle_data["Capacity [A.h]"])
    resistances = np.array(cycle_data["Resistance [Ohm]"])
    cycles = np.array(cycle_data["Cycle"])
    
    # Linear fits to extract rate of capacity fade and resistance growth
    cap_slope, _ = np.polyfit(cycles, capacities, 1)
    res_slope, _ = np.polyfit(cycles, resistances, 1)
    
    # Compute relative changes
    cap_change = (capacities[-1] - capacities[0]) / capacities[0]
    res_change = (resistances[-1] - resistances[0]) / resistances[0]
    
    return {
        "capacity_slope": float(cap_slope),
        "resistance_slope": float(res_slope),
        "capacity_change": float(cap_change),
        "resistance_change": float(res_change)
    }
