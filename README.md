# BetaBattery

BetaBattery calibrates a physics-based lithium-ion degradation model against public battery ageing data. The active workflow is **surrogate-first calibration**: sample degradation parameters, run the full PyBaMM protocol, retain only complete simulations, train a forward surrogate, invert it against the experimental RPT vector, and validate the proposed parameter vector with PyBaMM.

The current focus dataset is `data/Oxford_Kokam/cleaned`, starting from `40T_DriveCycle_Oxford_Kokam_cell_1` (Kokam SLPB533459H4, nominal capacity 0.740 Ah, 40 C).

## Active Calibration Contract

The simulator uses the PyBaMM DFN model with the `OKane2023` degradation parameter set and the original full degradation mechanisms: interstitial-diffusion-limited SEI, SEI on cracks, partially reversible lithium plating, plating porosity change, particle mechanics, stress-driven LAM, contact resistance, distributed SEI film resistance, SEI porosity change, and lumped thermal dynamics. The positive and negative electrode OCP functions are overwritten from `Marquis2019`. The geometry uses the Kokam SLPB533459H4 envelope width and height, eleven equivalent parallel electrode pairs, and lightly rebalanced active material volume fractions/porosities to keep the diagnostic capacity near 0.740 Ah. The active initial state sets electrode stoichiometries near full discharge at SOC = 0.002 before solving, rather than relying on a runtime `initial_soc` override. The small nonzero value avoids the exact-boundary IDA initial-condition singularity. The active solver preference for large sampling runs is `IDAKLUSolver`.

The calibration vector contains nine `OKane2023` degradation parameters from `configs/calibration_spec.json`: SEI lithium diffusivity, SEI partial molar volume, SEI activation energy, dead-lithium decay, plating rate, positive/negative LAM rates, negative cracking-rate factor, and negative-electrode diffusivity activation energy. All sampled theta values are fixed for one complete simulated life; the current workflow does not fit a parameter trajectory over ageing.

### Full PyBaMM Protocol

```mermaid
flowchart TB
    Start["Initial cell state<br/>40 C, 0.740 Ah nominal capacity"]

    subgraph Columns[" "]
        direction LR

        subgraph LeftCol["Checkpoint 0: real Oxford diagnostic"]
            direction TB
            B0["C1ch: charge 1C for 3 h or to 4.2 V"] --> B1["C1dc: discharge 1C for 3 h or to 2.7 V"]
            B1 --> B2["OCVch: charge C/18.5 for 24 h or to 4.2 V"]
            B2 --> B3["OCVdc: discharge C/18.5 for 24 h or to 2.7 V"]
        end

        subgraph RightCol["Checkpoint k = 1 ... available Oxford checkpoints"]
            direction TB

            CP1["Checkpoint 1"] --> A0["Compute ageing-cycle count from<br/>experimental throughput increment"]

            subgraph Ageing["Repeat ageing cycle n_k times"]
                direction TB
                A1["Charge 2C for 3 h or to 4.2 V"] --> A2["CV hold at 4.2 V to C/100"]
                A2 --> A3["Rest 30 min"]
                A3 --> A4["Discharge 1C for 3 h or to 2.7 V<br/>(Urban Artemis approximated)"]
                A4 --> A5["Rest 30 min"]
            end

            A0 --> A1
            A5 --> R0

            subgraph RPT["Oxford characterisation RPT"]
                direction TB
                R0["C1ch: charge 1C for 3 h or to 4.2 V"] --> R1["C1dc: discharge 1C for 3 h or to 2.7 V"]
                R1 --> R2["OCVch: charge C/18.5 for 24 h or to 4.2 V"]
                R2 --> R3["OCVdc: discharge C/18.5 for 24 h or to 2.7 V"]
            end

            R3 --> F["Extract four calibration features"]
        end
    end

    Start --> B0
    B3 --> CP1

    style Columns fill:transparent,stroke:transparent
```

`include_bol_rpt=True` makes CP0 a real instance of the same Oxford characterisation RPT, not a placeholder feature vector. The simulator carries the solved state forward from CP0 through all later checkpoints.

For checkpoint `k`, the number of ageing cycles is derived from the increase in experimental cumulative throughput. The cleaned Oxford summary uses `cycle_count * 2 * 0.740 Ah`; if no usable experimental throughput target is available, the fallback estimate is one full 0.740 Ah charge plus one full 0.740 Ah discharge per ageing cycle.

The source Oxford dataset records four characterisation groups every 100 drive cycles: `C1ch`, `C1dc`, `OCVch`, and `OCVdc`. The 1C current is 740 mA and the pseudo-OCV current is 40 mA, so the simulated pseudo-OCV rate is `C/18.5`. It does not contain HPPC/EIS in the active workflow. The real Urban Artemis discharge is approximated by an equivalent 1C discharge in the PyBaMM ageing block.

### Features and Loss

Each checkpoint contributes exactly four calibration features:

| Feature | Definition | Used in loss |
| --- | --- | --- |
| `SOH` | 1C diagnostic discharge capacity normalized by CP0 | Yes |
| `LLI` | PyBaMM loss of lithium inventory | Yes |
| `LAM_NE` | PyBaMM negative-electrode loss of active material | Yes |
| `LAM_PE` | PyBaMM positive-electrode loss of active material | Yes |

For Oxford, `R_50` is not a measured target. `configs/rpt_short.json` and `configs/rpt_long.json` set `include_resistance=false`, so no resistance step is extracted and no ohmic term is included in the active loss.

The active loss is evaluated at CP1 onward; CP0 is an initial-state anchor and is not included in the average:

```text
L = mean_CP [
  1/2 MPE_SOH
  + 1/6 MPE_LLI
  + 1/6 MPE_LAM_NE
  + 1/6 MPE_LAM_PE
]
```

Terms with a near-zero experimental denominator are skipped and the remaining weights are renormalized. dQ/dV is retained only as a visual diagnostic in comparison figures; it is not an SBI feature and is not part of this loss.

## Calibration Workflow

```mermaid
flowchart TB
    P["Sample theta from prior<br/>or feasible proposal"] --> S["Run full PyBaMM protocol"]
    S -->|"requested Oxford checkpoints complete"| D["Store theta_train and x_train"]
    S -->|"solver failure or incomplete RPT"| X["Discard candidate"]
    D --> V["Re-run selected theta values<br/>and inspect comparison plots"]
    D --> T["Train forward surrogate<br/>x = f(theta)"]
    T --> I["Optimize theta against<br/>experimental four-feature vector"]
    I --> R["Validate inferred theta<br/>with full PyBaMM"]
```

Sampling is a feasibility filter as well as a data-generation step. A candidate is valid only if it reaches every requested checkpoint and its RPT completes. The retained shard stores raw theta in `theta_train` and the flattened checkpoint features in `x_train`.

The comparison plots generated from retained samples are a model-plausibility check. They verify that a selected theta can be re-run deterministically and make it possible to inspect SOH, LLI, LAM, and dQ/dV trends against experiment. They do not independently validate the physics because they use the same PyBaMM model; quantitative loss ranking, parameter identifiability, and hold-out validation are still required before using a calibrated model in a decision or RL loop.

## Current Progress

- Results and logs have been cleared for the Oxford reset.
- The active dataset root is `data/Oxford_Kokam/cleaned`.
- The default condition is `40T_DriveCycle_Oxford_Kokam_cell_1`.
- The active RPT is Oxford's four recorded characterisation groups: `C1ch`, `C1dc`, `OCVch`, and `OCVdc`; PUL and two-rate LG RPT logic are not active.
- The active feature contract has four values per checkpoint: `SOH`, `LLI`, `LAM_NE`, and `LAM_PE`.
- Resistance and R_50 loss are disabled for Oxford because the dataset path used here does not provide HPPC/EIS or an ohmic target.

The Oxford reset is a smoke-test baseline. `OKane2023` full degradation mechanisms with `Marquis2019` OCP and small-pouch geometry must still be checked by short smoke shards before large sampling. The parameterization is not yet a validated Oxford Kokam digital twin.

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
FOLDERS=40T_DriveCycle_Oxford_Kokam_cell_1 \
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

The visualization array is fixed to `c10`. Set the Slurm array range to the number of valid rows in the current shard; each task maps `SLURM_ARRAY_TASK_ID - 1` to the zero-based shard row.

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
| `configs/calibration_spec.json` | Nine OKane degradation parameter bounds and transforms |
| `configs/degradation_config.json` | DFN options, parameter set, temperature, capacity, and protocol notes |
| `configs/rpt_short.json` / `configs/rpt_long.json` | Active Oxford characterisation RPT definition |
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
