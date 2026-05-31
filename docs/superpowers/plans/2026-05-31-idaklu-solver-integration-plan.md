# IDAKLU Solver Integration and Simulation Timeout Removal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Integrate the `pybamm.IDAKLUSolver` as the default solver for BetaBattery coupled degradation simulations and completely remove simulation time limits to resolve timeouts and convergence issues during calibration.

**Architecture:**
* Modify `DegradationModelConfig` in `src/degradation/simulator.py` to add and default `solver_preference` to `"idaklu"`.
* Update `select_solver` function in `src/degradation/simulator.py` to instantiate `pybamm.IDAKLUSolver` when `solver_preference == "idaklu"`.
* Modify `src/calibration/sbi_engine.py` and `src/calibration/run_sequential_calibration.py` to remove `timeout` limits passed to `run_sbi_single_simulation_worker` and `subprocess.run`.

**Tech Stack:** PyBaMM, SBI, Python, joblib, pytest.

---

### Task 1: Create Test for IDAKLU Solver Integration

**Files:**
- Create: `z:\BetaBattery\tests\test_idaklu_solver.py`

- [ ] **Step 1: Write the failing test**
  Create `z:\BetaBattery\tests\test_idaklu_solver.py` with the following test case:
  ```python
  import pytest
  import pybamm
  from degradation.simulator import DegradationModelConfig, select_solver, CoupledDegradationSimulator
  from degradation.protocol import ProtocolConfig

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
          var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 5, "r_p": 5}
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
  ```

- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/test_idaklu_solver.py -v`
  Expected: FAIL (assertion error since default `solver_preference` is `"casadi"` and `IDAKLUSolver` is not instantiated).

---

### Task 2: Implement IDAKLU Solver Support in Simulator

**Files:**
- Modify: `z:\BetaBattery\src\degradation\simulator.py`

- [ ] **Step 1: Modify `DegradationModelConfig` and `select_solver`**
  Apply the following modifications to `z:\BetaBattery\src\degradation\simulator.py`:
  Replace the block defining `DegradationModelConfig` (approx lines 86-110):
  ```python
  @dataclass
  class DegradationModelConfig:
      parameter_set: str = "OKane2023"
      ambient_temperature_c: float = 25.0
      initial_soc: float = 0.0
      solver_preference: str = "idaklu"
      solver_rtol: float = 1e-6
      solver_atol: float = 1e-6
      solver_dt_max: float | None = None
      solver_max_step_decrease_count: int = 10
      return_solution_if_failed_early: bool = True
      model_options: Dict[str, Any] = field(default_factory=_default_model_options)
      var_pts: Dict[str, int] = field(default_factory=_default_var_pts)
      parameter_updates: Dict[str, Any] = field(default_factory=dict)

      @classmethod
      def from_config_file(cls, config_path: Path | str) -> DegradationModelConfig:
          with open(config_path, "r") as f:
              data = json.load(f)
          temp_k = data.get("parameter_updates", {}).get("Ambient temperature [K]", 298.15)
          return cls(
              parameter_set=data.get("parameter_set", "OKane2023"),
              ambient_temperature_c=temp_k - 273.15,
              model_options=data.get("options", _default_model_options()),
              parameter_updates=data.get("parameter_updates", {}),
              solver_preference=data.get("solver_preference", "idaklu"),
          )
  ```

  And modify `select_solver` (approx lines 130-139) to return `pybamm.IDAKLUSolver` when `solver_preference == "idaklu"`:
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

- [ ] **Step 2: Run test to verify it passes**
  Run: `pytest tests/test_idaklu_solver.py -v`
  Expected: PASS.

- [ ] **Step 3: Commit solver changes**
  ```bash
  git add src/degradation/simulator.py tests/test_idaklu_solver.py
  git commit -m "feat: integrate IDAKLUSolver as default solver"
  ```

---

### Task 3: Remove Simulation Time Limit from Calibration Engine and Script

**Files:**
- Modify: `z:\BetaBattery\src\calibration\sbi_engine.py`
- Modify: `z:\BetaBattery\src\calibration\run_sequential_calibration.py`

- [ ] **Step 1: Write test for timeout removal**
  Open `z:\BetaBattery\tests\test_subprocess_timeout.py` to see the current tests, and verify if we need to modify them.
  Wait, the file `tests/test_subprocess_timeout.py` checks for timeout logic. We should review it or disable the timeout assertion.
  Let's see what is inside it. (Will view it during task execution).

- [ ] **Step 2: Modify `sbi_engine.py` to remove time limits**
  Change the `timeout` parameter default to `None` in `run_sbi_single_simulation_worker` definition:
  ```python
  def run_sbi_single_simulation_worker(
      theta_np: np.ndarray,
      calibration_spec: list,
      model_config: Any,
      protocol: Any,
      checkpoints: list,
      timeout: float | None = None
  ) -> np.ndarray:
  ```
  And in `run_sbi_single_simulation_worker`, only pass timeout if it is not None:
  ```python
      try:
          runner_path = project_root / "src" / "calibration" / "run_single_simulation_subproc.py"
          env = dict(os.environ)
          env["PYTHONPATH"] = str(project_root / "src")
          
          run_kwargs = {
              "capture_output": True,
              "text": True,
              "env": env
          }
          if timeout is not None:
              run_kwargs["timeout"] = timeout
              
          result = subprocess.run(
              [sys.executable, str(runner_path), str(input_path), str(output_path)],
              **run_kwargs
          )
  ```
  In `SBICalibrator.calibrate`, remove `timeout` parameter passing or set it to `None`:
  ```python
          results = Parallel(n_jobs=n_jobs, verbose=10)(
              delayed(run_sbi_single_simulation_worker)(
                  theta_np=theta.numpy(),
                  calibration_spec=self.spec,
                  model_config=self.model_config,
                  protocol=self.protocol,
                  checkpoints=checkpoints,
                  timeout=None
              )
              for theta in theta_samples
          )
  ```

- [ ] **Step 3: Modify `run_sequential_calibration.py` to remove time limits**
  Change `run_multi_condition_simulation`'s invocation of `run_sbi_single_simulation_worker` (approx line 181):
  ```python
          features = run_sbi_single_simulation_worker(
              theta_np=theta_np,
              calibration_spec=calibration_spec,
              model_config=model_config,
              protocol=protocol,
              checkpoints=checkpoints,
              timeout=None
          )
  ```

- [ ] **Step 4: Run existing test suite**
  Run: `pytest tests/test_simulator.py -v`
  Run: `pytest tests/test_idaklu_solver.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit timeout removal changes**
  ```bash
  git add src/calibration/sbi_engine.py src/calibration/run_sequential_calibration.py
  git commit -m "feat: remove simulation timeout limit from calibration engine and script"
  ```
