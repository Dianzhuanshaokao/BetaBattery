# IDAKLU Solver Integration and Simulation Timeout Removal Design

This design specifies the changes required to solve the solver non-convergence and simulation timeout issues during the calibration of the BetaBattery coupled degradation model (OKane2023).

## 1. Background & Problem Statement
During sequential RPT calibration on the remote server (`calibration_fresh` task), the majority of the simulations (185 out of 200) hit the 300-second timeout. Additionally, at least 1 simulation failed with `ValueError: Solution time vector must be strictly increasing` after generating Sundials corrector convergence and linesearch errors.
* **Stiffness**: The OKane2023 model couples mechanics, cracking, distributed SEI resistance, reversible plating, and stress-driven LAM. Randomly sampled parameters from the prior bounds (e.g. low critical stress, high LAM rate) cause fast capacity drop, SEI growth, and electrode pore clogging.
* **Clogging**: As porosity $\epsilon$ drops near zero at the separator interface, the effective electrolyte transport property equations become singular/highly stiff.
* **Solver issue**: The default `CasadiSolver` in safe mode struggles under these stiff conditions, leading to tiny step sizes ($10^{-16}$) and infinite-loop-like slow progress or step limit breaches.

## 2. Selected Approach: C (IDAKLUSolver)
We will switch the solver to `pybamm.IDAKLUSolver`, which is written in C++ and uses Sundials IDA with sparse KLU linear solver. It is more robust against stiff DAE systems and executes faster under stiff mechanical-chemical coupled degradation equations.

Additionally, as requested by the user, we will remove the simulation timeout limit so that the solver is allowed to run without hard timing constraints.

## 3. Detailed Changes

### A. Update `src/degradation/simulator.py`
1. Update `DegradationModelConfig`'s default `solver_preference` from `"casadi"` to `"idaklu"`.
2. Update `from_config_file` classmethod to load `solver_preference` from JSON, defaulting to `"idaklu"`.
3. Update `select_solver` to return `pybamm.IDAKLUSolver` when `solver_preference` is `"idaklu"`:
   ```python
   def select_solver(model_config: DegradationModelConfig) -> pybamm.BaseSolver:
       if model_config.solver_preference == "idaklu":
           return pybamm.IDAKLUSolver(
               rtol=model_config.solver_rtol,
               atol=model_config.solver_atol,
           )
       else:
           return pybamm.CasadiSolver(
               mode="safe",
               rtol=model_config.solver_rtol,
               atol=model_config.solver_atol,
               dt_max=model_config.solver_dt_max,
               max_step_decrease_count=model_config.solver_max_step_decrease_count,
               return_solution_if_failed_early=model_config.return_solution_if_failed_early,
               extra_options_setup={"max_num_steps": 100000},
           )
   ```

### B. Remove Simulation Time Limits
1. In `src/calibration/sbi_engine.py`:
   - Change `timeout` parameter in `run_sbi_single_simulation_worker` to default to `None`.
   - In `SBICalibrator.calibrate`, remove the `timeout` parameter passing to `run_sbi_single_simulation_worker` or set it to `None`.
2. In `src/calibration/run_sequential_calibration.py`:
   - In `run_multi_condition_simulation`, change the `timeout` parameter passing to `run_sbi_single_simulation_worker` to `None`.
3. In `sbi_engine.py`'s `run_sbi_single_simulation_worker`:
   - If `timeout is None`, `subprocess.run` does not receive a timeout parameter.

## 4. Verification Plan
1. Check that PyBaMM SPMe can solve with `IDAKLUSolver` (Verified).
2. Test a single sequential calibration simulation with `IDAKLUSolver` using a script.
3. Verify that removing the timeout does not crash/hang the pipeline runner.
