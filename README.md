# BetaBattery

BetaBattery calibrates a physics-based lithium-ion degradation model against LG M50T ageing data. The active workflow is **surrogate-first calibration**: sample degradation parameters, run the full PyBaMM protocol, retain only complete simulations, train a forward surrogate, invert it against the experimental RPT vector, and validate the proposed parameter vector with PyBaMM.

The current focus condition is `25T_1C_Expt5_StandardCycle_cell_D` (nominal capacity 5 Ah, 25 C).

## Active Calibration Contract

The simulator uses the PyBaMM DFN model with the `OKane2023` parameter set and the configured degradation physics: interstitial-diffusion-limited SEI, SEI on cracks, partially reversible plating, stress-driven LAM, particle mechanics, contact resistance, and lumped thermal dynamics. The active solver preference for large sampling runs is `IDAKLUSolver`.

The calibration vector contains nine parameters from `configs/calibration_spec.json`: SEI lithium diffusivity, SEI partial molar volume, SEI activation energy, dead-lithium decay, plating rate, positive/negative LAM rates, negative cracking-rate factor, and negative-electrode diffusivity activation energy. All sampled theta values are fixed for one complete simulated life; the current workflow does not fit a parameter trajectory over ageing.

### Full PyBaMM Protocol

```mermaid
flowchart TD
    Start[Initial cell state\n25 C, 5 Ah nominal capacity] --> CP0

    subgraph CP0[Checkpoint 0: real BOL diagnostic]
        B0[Rest 30 min] --> B1[Charge 0.1C to 4.2 V]
        B1 --> B2[CV hold at 4.2 V to C/100]
        B2 --> B3[Rest 30 min]
        B3 --> B4[Discharge 0.1C to 2.5 V]
        B4 --> B5[Rest 30 min]
        B5 --> B6[Charge 0.3C to 4.2 V]
        B6 --> B7[CV hold at 4.2 V to C/100]
        B7 --> B8[Rest 30 min]
        B8 --> B9[Discharge 0.3C to 2.5 V]
    end

    CP0 --> CP1

    subgraph CPk[Checkpoint k = 1 ... 15]
        A0[Compute ageing-cycle count from\nexperimental throughput increment] --> A1
        subgraph Ageing[Repeat ageing cycle n_k times]
            A1[Charge 0.3C to 4.2 V] --> A2[CV hold at 4.2 V to C/100]
            A2 --> A3[Rest 30 min]
            A3 --> A4[Discharge 1C to 2.5 V]
            A4 --> A5[Rest 30 min]
        end
        A5 --> R0
        subgraph RPT[Two-rate full-cycle RPT]
            R0[Rest 30 min] --> R1[Charge 0.1C to 4.2 V]
            R1 --> R2[CV hold at 4.2 V to C/100]
            R2 --> R3[Rest 30 min]
            R3 --> R4[Discharge 0.1C to 2.5 V]
            R4 --> R5[Rest 30 min]
            R5 --> R6[Charge 0.3C to 4.2 V]
            R6 --> R7[CV hold at 4.2 V to C/100]
            R7 --> R8[Rest 30 min]
            R8 --> R9[Discharge 0.3C to 2.5 V]
        end
        R9 --> F[Extract five calibration features]
    end

    CP1 --> CPk
```

`include_bol_rpt=True` makes CP0 a real instance of the same two-rate RPT, not a placeholder feature vector. The simulator carries the solved state forward from CP0 through all later checkpoints.

For checkpoint `k`, the number of ageing cycles is derived from the increase in experimental cumulative throughput. The Expt5 estimate is 10 Ah per ageing cycle (0.3C charge plus 1C discharge); if no usable experimental throughput target is available, the configured fallback is 78 ageing cycles per checkpoint. RPT throughput is included in the simulator's cumulative throughput reporting.

There are no PUL or HPPC pulse trains in the active Expt5 protocol.

### Features and Loss

Each checkpoint contributes exactly five calibration features:

| Feature | Definition | Used in loss |
| --- | --- | --- |
| `SOH` | 0.1C discharge capacity normalized by the CP0 0.1C discharge capacity | Yes |
| `R_50` | Differential resistance at 50% SOC from the 0.1C and 0.3C discharge curves | Yes |
| `LLI` | PyBaMM loss of lithium inventory | Yes |
| `LAM_NE` | PyBaMM negative-electrode loss of active material | Yes |
| `LAM_PE` | PyBaMM positive-electrode loss of active material | Yes |

`R_50` is calculated at matched 50% SOC as:

```text
R_50 = |V_0.3C(50% SOC) - V_0.1C(50% SOC)| / |mean(I_0.3C) - mean(I_0.1C)|
```

The active loss is evaluated at CP1 onward; CP0 is an initial-state anchor and is not included in the average:

```text
L = mean_CP [
  1/2 MPE_SOH
  + 1/8 MPE_R50
  + 1/8 MPE_LLI
  + 1/8 MPE_LAM_NE
  + 1/8 MPE_LAM_PE
]
```

Terms with a near-zero experimental denominator are skipped and the remaining weights are renormalized. dQ/dV is retained only as a visual diagnostic in comparison figures; it is not an SBI feature and is not part of this loss.

## Calibration Workflow

```mermaid
flowchart LR
    P[Sample theta from prior\nor feasible proposal] --> S[Run full PyBaMM protocol]
    S -->|CP0 to CP15 complete| D[Store theta_train and x_train]
    S -->|solver failure or incomplete RPT| X[Discard candidate]
    D --> V[Re-run selected theta values\nand inspect comparison plots]
    D --> T[Train forward surrogate\nx = f(theta)]
    T --> I[Optimize theta against\nexperimental five-feature vector]
    I --> R[Validate inferred theta\nwith full PyBaMM]
```

Sampling is a feasibility filter as well as a data-generation step. A candidate is valid only if it reaches every requested checkpoint and its RPT completes. The retained shard stores raw theta in `theta_train` and the flattened checkpoint features in `x_train`.

The comparison plots generated from retained samples are a model-plausibility check. They verify that a selected theta can be re-run deterministically and make it possible to inspect SOH, `R_50`, LLI, LAM, and dQ/dV trends against experiment. They do not independently validate the physics because they use the same PyBaMM model; quantitative loss ranking, parameter identifiability, and hold-out validation are still required before using a calibrated model in a decision or RL loop.

## Current Progress

- The corrected Expt5 ageing protocol is active: 0.3C charge and 1C discharge.
- CP0 is simulated with the real BOL RPT through `include_bol_rpt=True`.
- The active RPT is two complete low-rate cycles, at 0.1C then 0.3C; PUL has been removed from active sampling, features, and loss.
- The active feature contract has five values per checkpoint: `SOH`, `R_50`, `LLI`, `LAM_NE`, and `LAM_PE`.
- Sampling job `32003` attempted 200 prior samples across CP0..CP15 and retained 42 complete samples in `results/surrogate_calibration/sample_shards/shard_000.npz`.
- The 42 retained theta values are being re-run as Slurm array job `32026` to populate `results/surrogate_calibration/visualizations/`.

The current 42 samples are a feasibility and diagnostic set, not a sufficient 9-parameter surrogate-training set. Before increasing the sampling budget, inspect the completed plots, compute and rank their losses, and decide whether to sample from a narrower feasible proposal rather than the original broad prior.

## Running the Workflow

### Environment

```bash
conda activate pp
export PYTHONPATH=src
```

### Sample Full-Protocol Training Data

The sampling script defaults to 1,000 candidate draws and 64 workers. Override these values deliberately for a smaller run:

```bash
SIMULATIONS=200 \
JOBS=8 \
FOLDERS=25T_1C_Expt5_StandardCycle_cell_D \
MAX_CHECKPOINTS=all \
SOLVER=idaklu \
SHARD_INDEX=0 \
SHARD_COUNT=1 \
sbatch -w c10 slurm/sampling_cpu.sbatch
```

Results are written to:

- `results/surrogate_calibration/sample_shards/shard_000.npz`
- `results/surrogate_calibration/sample_index.json`
- `results/surrogate_calibration/index.html`

After a broad-prior shard has enough valid samples, constrain later draws to the observed feasible theta region:

```bash
PROPOSAL_FROM_EXISTING=1 \
SHARD_INDEX=1 \
sbatch -w c10 slurm/sampling_cpu.sbatch
```

The proposal limits use `PROPOSAL_Q_LOW`, `PROPOSAL_Q_HIGH`, and `PROPOSAL_MARGIN`. Sampling refuses to overwrite an existing shard.

### Re-run Every Valid Row in the Active Shard

The visualization array is fixed to `c10` and uses Slurm child IDs such as `32026_1` through `32026_42`. It maps array task `1..42` to zero-based shard row `0..41`.

```bash
sbatch slurm/visualize_sampling_shard.sbatch
```

Each child writes a PNG and a JSON provenance record under `results/surrogate_calibration/visualizations/` using names such as `successful_sample_shard000_idx000.png`. An index-refresh job should be submitted with an `afterok` dependency once the array is accepted.

### Train, Invert, and Validate the Surrogate

After enough valid and well-covered samples exist:

```bash
sbatch slurm/train_validate_gpu.sbatch
```

This reads all active shards, trains the forward surrogate, optimizes theta against the experimental observation vector, and runs a final full PyBaMM validation. The legacy sequential calibration entry point remains available for analysis, but it is not the primary calibration path.

## Repository Map

| Path | Responsibility |
| --- | --- |
| `configs/calibration_spec.json` | Nine calibrated parameter bounds and transforms |
| `configs/degradation_config.json` | DFN options, parameter set, temperature, capacity, and protocol notes |
| `configs/rpt_short.json` / `configs/rpt_long.json` | Active two-rate RPT definition |
| `src/degradation/simulator.py` | Protocol construction, PyBaMM execution, CP0 handling, and feature extraction |
| `src/calibration/sbi_engine.py` | Feature vector contract, clipping, and weighted loss |
| `src/calibration/run_surrogate_calibration.py` | Shard sampling, surrogate training, inversion, and validation |
| `src/calibration/visualize_sampling_shard.py` | Re-run one stored theta and write its comparison plot/provenance |
| `src/calibration/surrogate_result_index.py` | Static JSON/HTML index of active shards and visualizations |
| `slurm/sampling_cpu.sbatch` | CPU sampling job |
| `slurm/visualize_sampling_shard.sbatch` | Fixed-node visualization array |
| `slurm/train_validate_gpu.sbatch` | GPU surrogate training and validation |

## Verification Criteria Before Larger Sampling

Do not treat a low-loss sample alone as evidence that the model is ready for RL. The next sampling decision should be based on all of the following:

1. Re-run results are complete and agree with their stored feature vectors.
2. Multiple, not merely one, parameter vectors achieve low weighted loss with physically credible trajectories.
3. The best parameters are not consistently pinned at prior bounds.
4. The valid-simulation rate improves under a documented feasible proposal.
5. The inferred model is validated on ageing conditions or checkpoints excluded from fitting.

Only then is it reasonable to grow the surrogate dataset and evaluate whether the resulting digital twin has enough predictive fidelity for an RL environment.
