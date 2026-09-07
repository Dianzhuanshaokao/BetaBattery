import sys
import pickle
import traceback
from degradation.simulator import CoupledDegradationSimulator

def main():
    if len(sys.argv) < 3:
        print("Usage: python run_single_simulation_subproc.py <input_pkl> <output_pkl>")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    try:
        with open(input_path, "rb") as f:
            data = pickle.load(f)
            
        model_config = data["model_config"]
        protocol = data["protocol"]
        parameter_updates = data["parameter_updates"]
        
        simulator = CoupledDegradationSimulator(model_config, protocol)
        sim_summary, sim_trace, _ = simulator.run(parameter_overrides=parameter_updates)
        
        # Save output
        with open(output_path, "wb") as f:
            pickle.dump({
                "sim_summary": sim_summary,
                "sim_trace": sim_trace,
                "success": True
            }, f)
            
    except Exception as e:
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        sys.stderr.flush()
        try:
            with open(output_path, "wb") as f:
                pickle.dump({
                    "success": False,
                    "error": str(e),
                    "traceback": tb
                }, f)
        except Exception:
            pass
        sys.exit(1)

if __name__ == "__main__":
    main()
