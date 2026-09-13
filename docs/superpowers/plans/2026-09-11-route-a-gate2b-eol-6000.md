# Route A Gate 2B EOL-6000 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Use superpowers:subagent-driven-development only when the user explicitly requests delegated agents. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute a resumable two-node Slurm task matrix that produces 6000 independent PyBaMM BOL→EOL backbone trajectories, matched-state counterfactual transitions, retained cycle-level trajectory shards, and an audited atomic replacement for `results/transition_data/oxford_transitions_physics.npz`.

**Architecture:** A deterministic inventory layer generates six balanced Latin-hypercube strata plus a separate Sobol replacement pool. A single-core trajectory worker owns one logical trajectory, streams one physical cycle at a time through a PyBaMM backend, checkpoints every 25 cycles, and performs same-state counterfactual branches at five SOH thresholds. Storage and aggregation remain separate from simulation so partial, failed, or unaudited runs cannot overwrite the canonical dataset.

**Tech Stack:** Python 3.11, NumPy, SciPy `qmc`, PyBaMM 26.4.3, pytest, JSONL/NPZ, Slurm job arrays.

**Spec:** `docs/superpowers/specs/2026-09-11-route-a-gate2b-eol-6000-design.md`

## Global Constraints

- Preserve the existing dirty worktree and all unrelated user changes; do not commit, reset, or rewrite unrelated files.
- `LifecycleState` remains 10-dimensional and `LifecycleAction` remains 4-dimensional.
- Ambient temperature is a separate one-dimensional context; it is not appended to `LifecycleState`.
- Temperatures are exactly `283.15 K`, `298.15 K`, and `313.15 K`; EOL is `SOH <= 80%` from the 1C discharge capacity.
- CCCV uses `[C,C,C,C]` with `C ∈ [0.5,1.5]`; MSCCCV uses the canonical per-stage bounds.
- Every Slurm array element requests exactly one CPU and runs exactly one logical backbone trajectory.
- All Gate 2B arrays are restricted to at most two healthy nodes selected from `c4,c5,c6,c7,c9`; excess elements remain pending.
- Full trajectory files are cycle-resolution NPZ shards, not raw intra-cycle spatial/time-grid solutions.
- Do not train the surrogate or RL agent in this plan.
- Do not overwrite `results/transition_data/oxford_transitions_physics.npz` until all 6000 logical trajectories reach EOL and the final audit passes.

---

### Task 1: Typed context, configuration, and deterministic simulation inventory

**Files:**
- Create: `configs/route_a_gate2b_eol_6000.json`
- Create: `src/degradation/eol_inventory.py`
- Modify: `src/lifecycle/contracts.py`
- Create: `tests/test_eol_inventory.py`
- Modify: `tests/test_lifecycle_contracts.py`

**Interfaces:**
- Produces: `LifecycleContext(ambient_temperature_k: float)` with `to_array() -> list[float]` and `from_array(values) -> LifecycleContext`.
- Produces: `EOLTrajectorySpec`, `build_primary_inventory(config)`, `build_replacement_inventory(config)`, `write_inventory_jsonl(rows, path)`, and `load_inventory_row(path, matrix_index)`.
- Consumes: canonical action bounds from `degradation.transition_audit` and `LifecycleAction` from `lifecycle.contracts`.

- [x] **Step 1: Add RED tests for the context contract**

  Add tests asserting `LifecycleContext(283.15).to_array() == [283.15]`, rejecting non-finite/non-positive Kelvin values, and round-tripping through `from_array` with exactly one value.

- [x] **Step 2: Run the context tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_lifecycle_contracts.py -q`

  Expected: import or attribute failure because `LifecycleContext` does not exist.

- [x] **Step 3: Implement the context contract**

  Add the following public shape without changing `LifecycleState` or `LifecycleAction`:

  ```python
  @dataclass(frozen=True)
  class LifecycleContext:
      ambient_temperature_k: float

      def __post_init__(self) -> None:
          if not math.isfinite(self.ambient_temperature_k) or self.ambient_temperature_k <= 0.0:
              raise ValueError("ambient_temperature_k must be finite and greater than 0 K")

      def to_array(self) -> list[float]:
          return [float(self.ambient_temperature_k)]
  ```

- [x] **Step 4: Add RED inventory tests**

  Assert all of the following:

  - exactly 6000 primary rows and 1200 replacement rows;
  - six primary strata with 1000 rows each and six replacement strata with 200 rows each;
  - globally unique `trajectory_id`, `matrix_index`, and `simulation_attempt_id`;
  - CCCV actions have four equal values in `[0.5,1.5]`;
  - MSCCCV actions satisfy `[0.5,0.5,0.5,0.4]` through `[3.0,2.5,2.0,1.5]`;
  - primary rows report `sampler="latin_hypercube"` and replacements report `sampler="sobol_replacement"`;
  - repeated construction with seed `20260911` is byte-for-byte deterministic;
  - no replacement action duplicates a primary action in the same stratum after rounding to 12 decimals.

- [x] **Step 5: Run inventory tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_inventory.py -q`

  Expected: module import failure because `eol_inventory.py` does not exist.

- [x] **Step 6: Create the exact Gate 2B config**

  Encode these values in `configs/route_a_gate2b_eol_6000.json`:

  ```json
  {
    "schema_version": "route-a-gate2b-eol-6000-v1",
    "seed": 20260911,
    "nominal_capacity_ah": 0.74,
    "eol_soh_pct": 80.0,
    "max_cycles": 5000,
    "checkpoint_interval_cycles": 25,
    "branch_soh_pct": [97.5, 95.0, 90.0, 85.0, 82.0],
    "counterfactual_actions_per_checkpoint": 5,
    "ambient_temperatures_k": [283.15, 298.15, 313.15],
    "protocol_families": ["cccv", "mscccv"],
    "primary_per_stratum": 1000,
    "replacement_per_stratum": 200,
    "discharge_c_rate": 1.0,
    "lower_voltage_v": 2.7,
    "upper_voltage_v": 4.2,
    "cv_cutoff_a": 0.15,
    "rest_minutes": 30,
    "action_low": [0.5, 0.5, 0.5, 0.4],
    "action_high": [3.0, 2.5, 2.0, 1.5],
    "cccv_rate_bounds": [0.5, 1.5],
    "original_failure_stop_fraction": 0.05,
    "max_replacement_attempts": 5,
    "max_nodes": 2,
    "allowed_nodes": ["c4", "c5", "c6", "c7", "c9"]
  }
  ```

- [x] **Step 7: Implement deterministic inventory generation**

  Use `scipy.stats.qmc.LatinHypercube` independently for each primary stratum and `scipy.stats.qmc.Sobol(scramble=True)` independently for each replacement stratum. Derive per-stratum seeds as `seed + stratum_index * 100003`. Store actions as four floats and use `temperature_index * 2000 + protocol_index * 1000 + local_index` for stable primary `trajectory_id` values.

- [x] **Step 8: Run Task 1 tests and inspect the diff**

  Run:

  ```bash
  PYTHONPATH=src pytest tests/test_lifecycle_contracts.py tests/test_eol_inventory.py -q
  git diff --check
  ```

  Expected: all selected tests pass and no whitespace errors.

---

### Task 2: CCCV/MSCCCV full-cycle protocol builder

**Files:**
- Create: `src/degradation/eol_protocol.py`
- Create: `tests/test_eol_protocol.py`
- Modify: `src/degradation/AGENTS.md`
- Modify: `AGENTS.md`
- Modify: `README.md`

**Interfaces:**
- Produces: `validate_protocol_action(protocol_family, action) -> None`.
- Produces: `build_charge_steps(protocol_family, action, config) -> tuple[str, ...]`.
- Produces: `build_full_cycle_steps(protocol_family, action, config) -> tuple[str, ...]`.
- Consumes: `LifecycleAction` and the JSON config from Task 1.

- [x] **Step 1: Add RED protocol tests**

  Test exact protocol strings and ordering:

  ```python
  assert build_full_cycle_steps("cccv", LifecycleAction(1, 1, 1, 1), cfg) == (
      "Charge at 1C until 4.2V",
      "Hold at 4.2V until 0.15A",
      "Rest for 30 minutes",
      "Discharge at 1C until 2.7V",
      "Rest for 30 minutes",
  )
  ```

  For MSCCCV, assert four 20% duration-limited stages, C4 continuation to 4.2 V, CV, rest, 1C discharge, and final rest. Reject CCCV actions whose four rates differ and reject any action outside canonical bounds.

- [x] **Step 2: Run protocol tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_protocol.py -q`

- [x] **Step 3: Implement the protocol builder**

  Reuse the duration convention `0.2 / C_i` hours from `build_mscc_protocol_steps`, but keep the long-cycle protocol in the new focused module. Return immutable tuples suitable for `pybamm.Experiment([cycle_tuple])`.

- [x] **Step 4: Synchronize engineering and design documentation**

  Document the two protocol families, fixed 1C discharge, context array, five branch thresholds, and cycle-resolution trajectory files in `AGENTS.md`, `src/degradation/AGENTS.md`, and `README.md` without changing the 10D/4D lifecycle contract.

- [x] **Step 5: Run Task 2 tests**

  Run:

  ```bash
  PYTHONPATH=src pytest tests/test_eol_protocol.py tests/test_p2d_data_factory.py -q
  git diff --check
  ```

---

### Task 3: Bounded-memory PyBaMM cycle backend and physical extraction

**Files:**
- Create: `src/degradation/capacity_calibration.py`
- Create: `tests/test_capacity_calibration.py`
- Create: `scripts/calibrate_eol_capacity.py`
- Create: `src/degradation/eol_backend.py`
- Create: `tests/test_eol_backend.py`
- Modify: `src/degradation/data_factory.py`

**Interfaces:**
- Produces: `calibrate_effective_width(capacity_fn, target_ah, bounds_m, relative_tolerance) -> CapacityCalibrationResult` and a frozen JSON calibration record.
- Produces: `PhysicalCycleResult` containing the exact next `LifecycleState`, diagnostics, risks, privileged observations, discharge capacity, and `last_solution`.
- Produces: `PyBaMMCycleBackend.run_cycle(spec, state, starting_solution, solver_profile) -> PhysicalCycleResult`.
- Produces: `SolverProfile` values `idaklu_default` and `casadi_conservative`.
- Consumes: `build_full_cycle_steps`, Stage A calibrated parameters, and `extract_required_solution_signal`.

- [x] **Step 0A: Add RED effective-width calibration tests**

  With a monotonic hand-checked capacity function, verify deterministic bisection reaches the requested capacity, rejects an unbracketed target, and fails closed when the final relative error exceeds 1%. Verify that the backend applies one frozen `effective_electrode_width_m` for every temperature and protocol.

- [x] **Step 0B: Run calibration tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_capacity_calibration.py -q`

- [x] **Step 0C: Implement and run the physical capacity calibration**

  Calibrate only under `298.15 K`, `[1,1,1,1]` CCCV, `0.15 A` CV cutoff and 1C discharge to 2.7 V. Search `Electrode width [m]` deterministically, require `|Q_BOL-0.740|/0.740 <= 0.01`, write the result and hashes to `results/transition_data/gate2b_eol_6000/capacity_calibration.json`, then freeze the accepted width in `configs/route_a_gate2b_eol_6000.json`. Never calibrate per trajectory.

- [x] **Step 1: Add RED extraction tests with fake PyBaMM signals**

  Cover required signals for 1C discharge capacity, `Resistance [Ohm]`, LLI, LAM-NE, LAM-PE, temperature, voltage, charging time, plating overpotential, SEI increment, particle surface concentrations, and electrolyte potential drop. Missing/non-finite required signals must raise `RuntimeError`; no empirical constant fallback is permitted.

- [x] **Step 2: Run backend tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_backend.py -q`

- [x] **Step 3: Implement the two solver profiles**

  - `idaklu_default`: `IDAKLUSolver(rtol=1e-4, atol=1e-4)`.
  - `casadi_conservative`: `CasadiSolver(mode="safe", rtol=1e-5, atol=1e-6, dt_max=60, max_step_decrease_count=20, return_solution_if_failed_early=False, extra_options_setup={"max_num_steps": 100000})`.

- [x] **Step 4: Implement one-cycle execution with bounded history**

  Build one `pybamm.Experiment([cycle_steps], period="30 seconds")` per protocol/action and call `Simulation.solve(starting_solution=starting_solution.last_state)` after the first cycle. Return only `solution.last_state` to the caller for continuation so prior time-series history is not accumulated in memory.

- [x] **Step 5: Implement physical state extraction**

  Define next SOH from the completed 1C discharge capacity relative to `0.74 Ah`; read `Resistance [Ohm]`, LLI, and both LAM values directly from the solution; derive trends by subtracting the input state. Measure plating overpotential only over charging steps and use the existing risk mapping. Set `uncertainty_score=0.0` for P2D truth records.

- [x] **Step 6: Run backend tests and one real-cycle integration test**

  Run:

  ```bash
  PYTHONPATH=src pytest tests/test_eol_backend.py -q
  PYTHONPATH=src pytest tests/test_p2d_data_factory.py::test_simulate_single_charge_transition_pybamm_physics -q
  ```

---

### Task 4: Atomic trajectory shards and resumable checkpoints

**Files:**
- Create: `src/degradation/eol_storage.py`
- Create: `tests/test_eol_storage.py`

**Interfaces:**
- Produces: `resolve_eol_storage_root(preferred, fallback, min_free_gb=5.0) -> Path`.
- Produces: `atomic_save_npz(path, arrays)`, `save_checkpoint(...)`, `load_checkpoint(...)`, `save_trajectory_shard(...)`, and `append_jsonl_locked(...)`.
- Consumes: `PhysicalCycleResult` arrays and PyBaMM `Solution.last_state` pickle.

- [x] **Step 1: Add RED storage tests**

  Use `tmp_path` to verify write-probe cleanup, free-space fallback, atomic temp-file replacement, round-trip checkpoint state, refusal to load a mismatched config/inventory hash, and idempotent shard completion.

- [x] **Step 2: Run storage tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_storage.py -q`

- [x] **Step 3: Implement storage preflight and atomic files**

  Probe `.write_probe_<pid>.tmp`, require 5 GB free, and fall back to `results/transition_data/gate2b_eol_6000`. Write NPZ/JSON/pickle files to a same-directory `.tmp.<pid>` path, flush and `os.fsync`, then use `os.replace`.

- [x] **Step 4: Implement checkpoint schema**

  Store cycle index, current 10D state, crossed branch thresholds, accumulated cycle arrays, solver profile, attempt metadata, config hash, inventory hash, and serialized `last_solution`. Reject partial or incompatible checkpoints.

- [x] **Step 5: Run Task 4 tests**

  Run: `PYTHONPATH=src pytest tests/test_eol_storage.py -q`

---

### Task 5: EOL backbone runner and matched-state counterfactual branches

**Files:**
- Create: `src/degradation/eol_trajectory.py`
- Create: `tests/test_eol_trajectory.py`

**Interfaces:**
- Produces: `EOLTrajectoryRunner.run(spec, attempt, resume=True) -> TrajectoryRunSummary`.
- Produces backbone and counterfactual arrays conforming to the keys in the design spec.
- Consumes: Tasks 1–4 interfaces and an injectable cycle backend for tests.

- [x] **Step 1: Add RED tests using a deterministic fake cycle backend**

  Verify that the runner:

  - starts from BOL and stops on the first cycle with SOH `<=80%`;
  - marks a 5000-cycle non-EOL run as `incomplete`;
  - keeps one fixed backbone action;
  - triggers each of `97.5,95,90,85,82%` exactly once;
  - runs five branches from the identical pre-branch state/solution without changing the backbone continuation;
  - emits `contexts[:,0]` equal to ambient temperature;
  - checkpoints at cycles 25, 50, and final completion;
  - resumes without duplicating a cycle or branch.

- [x] **Step 2: Run trajectory tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_trajectory.py -q`

- [x] **Step 3: Implement the backbone loop**

  Execute one complete cycle at a time, append one backbone transition, checkpoint every 25 cycles, and stop only at true EOL or the 5000-cycle guard. Do not use projected EOL.

- [x] **Step 4: Implement branch generation**

  Derive branch seeds from `(trajectory_id, threshold_index)`. Generate exactly two CCCV and three MSCCCV alternative actions per checkpoint. Run each from the same `last_solution` and state snapshot, tag it `sample_kind=1`, and discard its resulting solution.

- [x] **Step 5: Run Task 5 tests**

  Run: `PYTHONPATH=src pytest tests/test_eol_trajectory.py tests/test_eol_storage.py -q`

---

### Task 6: Failure classification, conservative retry, and Sobol replacement

**Files:**
- Create: `src/degradation/eol_recovery.py`
- Create: `tests/test_eol_recovery.py`
- Create: `scripts/run_eol_trajectory_task.py`

**Interfaces:**
- Produces: `run_logical_trajectory(matrix_index, inventory, replacements, config, storage_root) -> int`.
- Produces: failure records with `trajectory_id`, `simulation_attempt_id`, `attempt_index`, `replacement_of`, `sampler`, `solver_profile`, traceback, cycle, state, and classification.
- Consumes: replacement rows only from the same temperature/protocol stratum.

- [x] **Step 1: Add RED recovery tests**

  With fake runner outcomes, verify same-parameter resume, conservative solver retry, deterministic replacement selection, maximum five replacements, no replacement across strata, permanent original failure records, branch-only replacement, and `exhausted` status.

- [x] **Step 2: Add RED global-stop tests**

  Verify that 300 unique original failures do not stop allocation, the 301st does, and the stop marker prevents an unstarted task from entering PyBaMM.

- [x] **Step 3: Run recovery tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_recovery.py -q`

- [x] **Step 4: Implement recovery state machine**

  Keep logical `trajectory_id` stable, allocate unique attempt IDs, lock replacement claims atomically, and return distinct exit codes: `0=complete`, `10=retryable infrastructure`, `20=exhausted`, `30=global failure stop`, `40=invalid inventory`.

- [x] **Step 5: Implement the single-index CLI**

  Support:

  ```text
  --config configs/route_a_gate2b_eol_6000.json
  --inventory <primary.jsonl>
  --replacements <replacements.jsonl>
  --matrix-index <0..5999>
  --matrix-offset <optional non-negative physical-array offset>
  --storage-root <resolved path>
  --max-cycles-override <optional smoke-only integer>
  ```

  Read `SLURM_ARRAY_TASK_ID` only when `--matrix-index` is omitted, then resolve the global index as `matrix_offset + SLURM_ARRAY_TASK_ID`. Accept `MATRIX_OFFSET` as the Slurm default for `--matrix-offset`, and reject any resolved index outside `0..5999`.

- [x] **Step 6: Run Task 6 tests**

  Run: `PYTHONPATH=src pytest tests/test_eol_recovery.py tests/test_eol_trajectory.py -q`

---

### Task 7: Dataset audit, grouped split, streaming aggregation, and atomic canonical replacement

**Files:**
- Create: `src/degradation/eol_audit.py`
- Create: `src/degradation/eol_aggregate.py`
- Create: `tests/test_eol_audit.py`
- Create: `tests/test_eol_aggregate.py`
- Create: `scripts/audit_eol_dataset.py`
- Create: `scripts/aggregate_eol_transitions.py`

**Interfaces:**
- Produces: `audit_eol_shards(...) -> dict`, `build_grouped_split(trajectory_ids, seed) -> dict`, and `aggregate_eol_shards(...) -> Path`.
- Consumes: completed trajectory shards only; aggregation never consumes checkpoint or failed-attempt files.

- [x] **Step 1: Add RED audit tests**

  Reject missing/duplicate IDs, non-EOL backbones, wrong stratum counts, non-finite arrays, action/context bounds, missing positive or negative plating labels, absent branches, branch-parent split leakage, and any primary failure rate above 5%.

- [x] **Step 2: Add RED aggregation tests**

  In `tmp_path`, verify streaming order by `trajectory_id/cycle_index/sample_kind`, exact metadata dtypes, 70/15/15 group membership, archive creation, no overwrite on audit failure, and atomic replacement only after a passing audit.

- [x] **Step 3: Run audit/aggregation tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_audit.py tests/test_eol_aggregate.py -q`

- [x] **Step 4: Implement fail-closed audit and group split**

  Use deterministic trajectory-level permutation with seed `20260911`: 4200 train IDs, 900 validation IDs, and 900 test IDs. All rows sharing `parent_trajectory_id` inherit the parent's split.

- [x] **Step 5: Implement streaming aggregation**

  Precompute row counts from shard headers, fill temporary NumPy memmaps, then produce `oxford_transitions_physics.gate2b.staging.npz`. Write the audit JSON before touching the canonical file.

- [x] **Step 6: Implement safe canonical replacement**

  Copy the current canonical NPZ to `results/transition_data/archive/oxford_transitions_physics.<UTC timestamp>.npz`, fsync the archive and staging file, then call `os.replace(staging, canonical)`. Preserve the archive path in the final manifest.

- [x] **Step 7: Run Task 7 tests**

  Run: `PYTHONPATH=src pytest tests/test_eol_audit.py tests/test_eol_aggregate.py tests/test_transition_audit.py -q`

---

### Task 8: Two-node Slurm task-matrix renderer and submitter

**Files:**
- Create: `slurm/run_eol_trajectory_array.sbatch`
- Create: `src/degradation/eol_slurm.py`
- Create: `tests/test_eol_slurm.py`
- Create: `scripts/build_eol_simulation_inventory.py`
- Create: `scripts/submit_eol_matrix.py`

**Interfaces:**
- Produces: `select_two_nodes(sinfo_text, allowed_nodes)`, `parse_max_array_size(scontrol_text)`, `split_matrix_chunks(6000, max_array_size)`, and `build_sbatch_commands(...)`.
- Consumes: an already-audited inventory and resolved storage root.

- [x] **Step 1: Add RED Slurm parsing/rendering tests**

  With fixture output, verify selection of exactly two healthy allowed nodes by free CPU count, refusal when fewer than two are queryable, correct chunk splitting, one CPU per task, alternating single-node `--nodelist` pinning, and per-array `%concurrency` equal to that pinned node's total reported CPU count. For every physical chunk, assert that the Slurm array indices start at zero, remain below `MaxArraySize`, and map through `MATRIX_OFFSET` to each global index exactly once across `0..5999`.

- [x] **Step 2: Run Slurm tests and observe RED**

  Run: `PYTHONPATH=src pytest tests/test_eol_slurm.py -q`

- [x] **Step 3: Implement the array wrapper**

  The SBATCH file must contain `--partition=CPUcompute`, `--ntasks=1`, `--cpus-per-task=1`, no concrete `--mem`, `--exclude=c[8,10-11]`, standard log paths, `gnu9`, verified `Miniforge/3`, the `pp` Python interpreter, and `OMP/MKL/OPENBLAS_NUM_THREADS=1`.

- [x] **Step 4: Implement the inventory CLI**

  Build primary/replacement JSONL plus SHA-256 manifest and refuse to overwrite an inventory whose hash differs unless `--new-run-id` is supplied. This CLI does not submit jobs.

- [x] **Step 5: Implement the fail-closed submitter**

  Query `sinfo` and `scontrol show config`, select exactly two nodes, calculate array chunks, and alternate physical arrays between commands of the form `sbatch --parsable --nodelist=<one-selected-node> --array=0-(chunk_size-1)%<that-node-cpus> --export=ALL,MATRIX_OFFSET=<global_start>`. The single-node pin is required because this cluster interprets a two-host nodelist as a two-node minimum that conflicts with `--nodes=1`. Write the commands and every local-to-global range mapping to the submission manifest, surface Slurm stderr on failure, and submit only when `--submit` is present. Default behavior is dry-run.

- [x] **Step 6: Run Task 8 tests and dry-run**

  Run:

  ```bash
  PYTHONPATH=src pytest tests/test_eol_slurm.py -q
  PYTHONPATH=src python scripts/build_eol_simulation_inventory.py --config configs/route_a_gate2b_eol_6000.json
  PYTHONPATH=src python scripts/submit_eol_matrix.py --config configs/route_a_gate2b_eol_6000.json --mode dry-run
  ```

  Inspect that all commands request one CPU, alternate between the same selected pair, and never name a third node.

---

### Task 9: Full verification, gated smoke/EOL pilots, and formal submission

**Files:**
- Modify: `docs/reports/2026-09-11-route-a-gate1-pilot-report.md`
- Modify: `docs/superpowers/plans/2026-09-11-route-a-gate2b-eol-6000.md`

**Interfaces:**
- Produces: verified inventory, smoke artifacts, six full-EOL pilot artifacts, Slurm job IDs, and a report checkpoint.
- Does not aggregate or overwrite the canonical NPZ until the 6000-job matrix finishes.

- [ ] **Step 1: Run the complete relevant test suite**

  Run:

  ```bash
  PYTHONPATH=src pytest \
    tests/test_lifecycle_contracts.py \
    tests/test_p2d_data_factory.py \
    tests/test_transition_audit.py \
    tests/test_eol_inventory.py \
    tests/test_eol_protocol.py \
    tests/test_eol_backend.py \
    tests/test_eol_storage.py \
    tests/test_eol_trajectory.py \
    tests/test_eol_recovery.py \
    tests/test_eol_audit.py \
    tests/test_eol_aggregate.py \
    tests/test_eol_slurm.py -v
  ```

- [ ] **Step 2: Verify cluster modules and storage before submission**

  Run `module avail`, `module spider gnu9`, `module spider Miniforge/3`, the Tier-2 write/free-space probe, and the `pp` imports for NumPy/SciPy/PyBaMM. Save results in the run manifest.

- [x] **Step 3: Submit and monitor the six-stratum three-cycle smoke matrix**

  Run:

  ```bash
  PYTHONPATH=src python scripts/submit_eol_matrix.py \
    --config configs/route_a_gate2b_eol_6000.json \
    --mode smoke \
    --storage-root /home/zxsun/BetaBattery/results/transition_data/gate2b_eol_6000 \
    --submit
  ```

  Require six completed shards, zero missing protocol steps, correct one-core allocation, correct two-node restriction, and successful serialization/resume before continuing.

- [ ] **Step 4: Submit and monitor six full-EOL pilot trajectories**

  Run:

  ```bash
  PYTHONPATH=src python scripts/submit_eol_matrix.py \
    --config configs/route_a_gate2b_eol_6000.json \
    --mode eol-pilot \
    --storage-root /home/zxsun/BetaBattery/results/transition_data/gate2b_eol_6000 \
    --submit
  ```

  Require all six to reach EOL, all five branch thresholds to fire, no state-shape drift, and an observed resource estimate before formal submission.

  Status at 2026-09-13: submitted as jobs `35133`–`35138`. The two `283.15 K` pilots reached EOL at 3870/3270 cycles with 25 branches each. The four `298.15/313.15 K` pilots reached the 5000-cycle cap without EOL and entered recovery retries, so this gate remains failed/open and formal submission is prohibited.

- [ ] **Step 5: Submit the formal 6000-row task matrix**

  Only after Steps 3–4 pass, run:

  ```bash
  PYTHONPATH=src python scripts/submit_eol_matrix.py \
    --config configs/route_a_gate2b_eol_6000.json \
    --mode formal \
    --storage-root /home/zxsun/BetaBattery/results/transition_data/gate2b_eol_6000 \
    --submit
  ```

  Record every returned Slurm array job ID. Verify with `squeue` that running elements are confined to the selected two nodes, each element requests one CPU, and remaining elements are `PD(Resources)`.

- [ ] **Step 6: Update the report without claiming dataset completion**

  Record implementation tests, inventory hashes, selected nodes, smoke/pilot results, formal job IDs, and current completion counts. State explicitly that the canonical NPZ remains unchanged until the terminal aggregation gate passes.

- [ ] **Step 7: Run final pre-handoff verification**

  Run `git diff --check`, re-run `tests/test_eol_slurm.py tests/test_eol_recovery.py tests/test_eol_audit.py`, inspect live Slurm status, and compare the canonical NPZ hash against its pre-run hash to prove it has not yet been overwritten.

## Terminal aggregation after all formal jobs finish

This terminal step is intentionally not run at initial submission time. When all 6000 logical slots report `complete`, execute:

```bash
PYTHONPATH=src python scripts/audit_eol_dataset.py \
  --config configs/route_a_gate2b_eol_6000.json \
  --storage-root /data/lab/simulation/BetaBattery/route_a_gate2b_eol_6000

PYTHONPATH=src python scripts/aggregate_eol_transitions.py \
  --config configs/route_a_gate2b_eol_6000.json \
  --storage-root /data/lab/simulation/BetaBattery/route_a_gate2b_eol_6000 \
  --canonical-output results/transition_data/oxford_transitions_physics.npz
```

If storage preflight selected the local fallback, pass the resolved path recorded in the run manifest instead of the Tier-2 path. The aggregation command must independently repeat the audit before performing the archive and atomic replacement.
