# Route A Gate 0–1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify the four-stage charging contract and create a fail-closed P2D pilot/audit so invalid physical labels cannot reach surrogate or RL training.

**Architecture:** The lifecycle contract is the single source of action dimensions and protocol metadata. PyBaMM extraction uses explicit solution-variable access and raises on missing physics channels. A pure NumPy audit validates generated datasets before they are consumed by later stages.

**Tech Stack:** Python 3.11, dataclasses, NumPy, PyBaMM, pytest, JSON metadata, Slurm only after the local pilot passes.

**Spec:** `docs/superpowers/specs/2026-09-11-route-a-gate0-gate1-design.md`

## Global Constraints

- Action is exactly four continuous C-rates; fixed `I_cut=0.15 A` is not an action channel.
- Protocol semantics are three fixed 20% SOC CC intervals plus C4 continuation to 4.2 V, then CV.
- P2D required variables must be read explicitly; no physical safety fallback constants.
- Generator bounds and SafetyShield bounds must be identical.
- Existing uncommitted user changes must be preserved.
- No surrogate/RL retraining or large Slurm submission before the pilot audit passes.

---

### Task 1: Establish failing contract tests

**Files:**
- Modify: `tests/test_lifecycle_contracts.py`
- Modify: `tests/test_p2d_data_factory.py`
- Modify: `tests/test_deep_ensemble_transition_model.py`
- Modify: `tests/test_asymmetric_sac.py`
- Modify: `tests/test_action_conditioned_rul.py`
- Create: `tests/test_transition_audit.py`

**Interfaces:** Tests define the required four-action behavior, protocol metadata, runtime cutoff preservation, fail-closed plating extraction, and dataset audit API.

- [x] Update action fixtures and model defaults in tests to four channels; add a test that `LifecycleAction.from_array([1,2,3])` raises `ValueError`.
- [x] Change the protocol test to assert four timed CC strings, one C4-to-voltage string, one CV string, and `0.15A`.
- [x] Add a test constructing an ensemble checkpoint with `config={"i_cut_fixed_a":0.15}` and loading it with runtime config `{"i_cut_fixed_a":0.20}`; the runtime value must remain 0.20.
- [x] Add a test with a fake solution exposing `Negative electrode lithium plating reaction overpotential [V]`; assert the minimum value is returned.
- [x] Add a test with no required plating variable; assert a descriptive `KeyError`/`RuntimeError`.
- [x] Add `audit_transition_arrays()` tests for valid data and constant/invalid plating labels.
- [x] Run the focused tests and observe the expected RED failures before production edits.

### Task 2: Make the lifecycle and RL contracts strictly four-dimensional

**Files:**
- Modify: `src/lifecycle/contracts.py`
- Modify: `configs/state_schema.json`
- Modify: `configs/rl_lifecycle_config.json`
- Modify: `src/rl/agent.py`
- Modify: `src/rl/replay_buffer.py`
- Modify: `src/rul_prediction/features.py`
- Modify: `src/rul_prediction/models.py`

**Interfaces:** `LifecycleAction.from_array()` accepts exactly four values; Actor, Critic, ReplayBuffer, and RUL defaults use action dimension 4 and feature dimensions 14/20.

- [x] Remove silent three-channel padding from `LifecycleAction.from_array()`.
- [x] Set RL action lower bounds to `[0.5,0.5,0.5,0.4]`.
- [x] Set all RL/replay/critic defaults to action dimension 4.
- [x] Update RUL feature validation and documentation to 14D actor and 20D critic.
- [x] Run contract and RL shape tests; keep unrelated legacy tests out of this task until their fixtures are updated.

### Task 3: Preserve runtime physics configuration in loaded ensembles

**Files:**
- Modify: `src/transition_model/deep_ensemble.py`
- Modify: `src/transition_model/model.py`
- Modify: `tests/test_deep_ensemble_transition_model.py`

**Interfaces:** `load_weights()` merges checkpoint metadata into existing runtime config without overwriting runtime safety-critical values. `TransitionOutput.diagnostics` exposes both `temperature_k` and `t_max_k` aliases.

- [x] Write the failing config-preservation test from Task 1.
- [x] Merge checkpoint config as defaults, with runtime config taking precedence.
- [x] Emit `t_max_k` alongside `temperature_k`.
- [x] Ensure `i_cut_a` is 0.15 for the configured environment after load.
- [x] Run focused ensemble and environment tests.

### Task 4: Make P2D physical extraction fail closed

**Files:**
- Modify: `src/degradation/data_factory.py`
- Modify: `scripts/simulate_single_charge_transients.py`
- Modify: `tests/test_p2d_data_factory.py`

**Interfaces:** Add a small pure helper that extracts a required solution variable by explicit key and raises if unavailable. `_simulate_with_pybamm()` uses the helper for plating overpotential and no longer substitutes `+0.05 V`.

- [x] Write and run the fake-solution RED tests.
- [x] Implement explicit candidate order with the canonical negative-electrode plating overpotential key first.
- [x] Restrict extraction to active CC sub-solutions when available; fail if no CC trace can be obtained.
- [x] Keep CV cutoff at 0.15 A and pass it explicitly through protocol construction.
- [x] Update the transient script to use the same helper rather than a separate fallback.
- [x] Run the physical extraction tests and one real PyBaMM single-transition test.

### Task 5: Add a pilot dataset audit and bounded generator defaults

**Files:**
- Create: `src/degradation/transition_audit.py`
- Create: `scripts/audit_transition_dataset.py`
- Modify: `scripts/generate_physics_transitions.py`
- Create: `tests/test_transition_audit.py`

**Interfaces:** `audit_transition_arrays(data: Mapping[str, np.ndarray], action_low, action_high) -> dict[str, Any]` returns counts/ranges and raises `ValueError` for non-finite, out-of-bound, missing, or constant safety channels. The CLI reads `.npz`, writes a JSON report, and exits nonzero on failure.

- [x] Write RED tests for valid arrays, constant eta, NaN values, and out-of-bound actions.
- [x] Implement the pure audit with no PyBaMM dependency.
- [x] Set generator C-rate bounds to canonical SafetyShield bounds and add `--audit-output`.
- [x] Run a local pilot with `--n-samples 3 --jobs 1` only after Tasks 1–4 pass.
- [x] Inspect the JSON audit and record whether the pilot has non-constant plating/thermal/time channels.

### Task 6: Synchronize specifications and stop conditions

**Files:**
- Modify: `AGENTS.md`
- Modify: `README.md`
- Modify: `src/degradation/AGENTS.md`
- Modify: `src/transition_model/AGENTS.md`
- Modify: `src/rl/AGENTS.md`

**Interfaces:** Documentation states the same four-action protocol, physical-label fail-closed behavior, and pilot gate.

- [x] Update stale three-action and `[C1,C2,C3,Icut]` passages.
- [x] Add the Gate 1 pilot command and explicit “no retraining before audit” stop condition.
- [x] Run the full focused verification suite and inspect `git diff` for unrelated edits.
