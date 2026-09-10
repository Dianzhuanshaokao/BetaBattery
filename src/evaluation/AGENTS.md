# Evaluation Module Agent Guidelines (`src/evaluation/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage F (P2D Replay Referee & 5-Policy Benchmark Evaluation)
- **Core Objective**: Verify policy validity, safety compliance, and digital twin fidelity by executing closed-loop multi-cycle aging rollouts across candidate fast-charging policies against the ground-truth PyBaMM P2D physics solver.

---

## 2. Key Components & Classes (`replay.py`)

### 2.1 Standardized 5-Policy Suite
1. **`CCCVPolicy` (1C CC-CV)**: Industrial reference baseline (1.0C CC to 4.2V, 0.05A CV cutoff).
2. **`FastCCCVPolicy` (1.5C CC-CV)**: Aggressive fast-charging baseline (1.5C CC to 4.2V, 0.05A CV cutoff).
3. **`Attia2020MSCCPolicy` (Attia 2020 MSCC)**: Nature 2020 Bayesian optimization benchmark static 4-stage protocol ([2.4C, 1.8C, 1.2C, 0.8C] to 4.2V, 0.15A CV cutoff).
4. **`UnconstrainedSACPolicy` (Unconstrained SAC)**: Data-driven RL ablation baseline without safety shield and without Lagrangian costs ($\lambda = 0$).
5. **`AlphaLIBPolicy` (AlphaLIB Proposed, Ours)**: Full closed-loop Constrained RL policy combining Asymmetric SAC-Lagrangian, 2-Stage `SafetyShield` (deadline gradient alignment + bisection contraction), and digital twin periodic anchor calibration.

### 2.2 Closed-Loop Physics Referee (`P2DPolicyReferee`)
- **`evaluate_policy(policy, initial_state, max_cycles, eol_soh)`**:
  - Rolls out closed-loop aging against PyBaMM P2D (or calibrated DFN simulation).
  - Logs cycle-level history: SOH, charging time, peak temperature $T_{\max}$, plating overpotential $\eta_{\text{plating}}$, and constraint violations.
  - Returns $N_{\text{EOL}}$ (cycles to 80% SOH) and zero-violation compliance status.
- **`run_benchmark(policies, max_cycles, eol_soh)`**:
  - Executes benchmark across all 5 policies.
  - Evaluates cross-policy life extension (%) and charging speedup (%).

### 2.3 Trajectory Consistency & Ranking Concordance
- **`compute_replay_consistency(predicted, observed)`**:
  - Computes RMSE, MAE, and systematic cumulative drift Bias.
- **`compare_strategy_rankings(twin_scores, real_scores)`**:
  - Evaluates Spearman rank correlation coefficient ($\rho > 0.95$).
  - Evaluates Top-1 optimal policy agreement flag (`same_top1 = True`).

---

## 3. Benchmark CLI & Visualization Artifacts
- **CLI Runner**:
  ```bash
  python scripts/evaluate_policy_benchmarks.py --n-cycles 60 --actor-path results/rl_training/best_actor.pt
  ```
- **Generated Outputs (`results/evaluation/`)**:
  - `benchmark_summary.json`: Detailed cycle histories and scalar metrics.
  - `benchmark_report.md`: Markdown summary table and quantitative verdicts.
  - `benchmark_comparison_dashboard.png`: Publication-grade 6-panel comparison figure.

---

## 4. Submodule Dependencies
- **Upstream**: Consumes trained agent weights from `src/rl/` and physics simulation from `src/degradation/`.
- **Downstream**: Confirms digital twin ranking reliability for `src/twin/`.

---

## 5. Verification & Test Commands
Run evaluation tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_evaluation_replay.py -v
```
