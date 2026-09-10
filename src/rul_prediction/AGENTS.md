# RUL Prediction Module Agent Guidelines (`src/rul_prediction/`)

## 1. Module Role & Pipeline Stage
- **Pipeline Stage**: Stage E (Action-Conditioned Remaining Useful Life Prediction & Discovery Learning)
- **Core Objective**: Predict battery cycle lifetime and remaining useful life (RUL) conditioned on both early-life physical degradation features and prospective repeated charging protocol actions ($a_{\text{repeat}}$), providing mean lifetime estimates $\mu$ and predictive uncertainty $\sigma$.

---

## 2. Key Components & Models

### 2.1 Dual-Mode Input Dimensioning Contract
The prediction head natively supports two input sources with auto-detection:
1. **Actor Mode (14-dim)**:
   $$x_{\text{actor}} = [s_{\text{macro}} \in \mathbb{R}^{10}, a_{\text{MSCC}} \in \mathbb{R}^4]$$
   Macroscopic observable state (SOH, $R$, $T$, Ah, LLI, $\text{LAM}_{\text{NE}}$, $\text{LAM}_{\text{PE}}$, trends, $\sigma$) + candidate 4-stage MSCC action ($C_1, C_2, C_3, C_4$). Suitable for onboard BMS edge execution.
2. **Critic Mode (20-dim)**:
   $$x_{\text{critic}} = [s_{\text{macro}} \in \mathbb{R}^{10}, p_{\text{priv}} \in \mathbb{R}^6, a_{\text{MSCC}} \in \mathbb{R}^4]$$
   Injects 6-dim microscopic physical privileged observations ($\eta_{\text{plating}}$, $\Delta l_{\text{SEI}}$, $c_{s,\text{surf,ne}}$, $c_{s,\text{surf,pe}}$, $\Delta \Phi_e$, $\Delta T_{\text{core-surf}}$) + candidate 4-stage MSCC action. Suitable for cloud digital twin simulation.

### 2.2 Feature Engineering (`features.py`)
- **`extract_severson_features()`** (Severson et al., *Nature Energy* 2019):
  - Capacity decay slope ($\Delta \text{SOH} / \Delta k$) and relative fade rate.
  - Internal resistance growth rate ($\Delta R / \Delta k$) and jump ratio ($\Delta R / R_0$).
  - Differential capacity curve variance proxy $\log_{10}(\text{Var}(\Delta Q(V)))$, minimum, and skewness.
- **`extract_zhang_discovery_features()`** (Zhang et al., *Nature* 2025/2026):
  - Overpotential plating margin $\min(0, \eta_{\text{plating}})$ and severity.
  - SEI layer growth velocity $\Delta l_{\text{SEI}} / \Delta t$.
  - Core-to-surface thermal strain $\Delta T_{\text{core-surf}}$ and liquid ohmic drop $\Delta \Phi_e$.
  - Degradation Mode Analysis (DMA) features: LLI, $\text{LAM}_{\text{NE}}$, $\text{LAM}_{\text{PE}}$.
- **`build_composite_rul_features()`**:
  - Unified builder outputting `(N, 13)` or `(N, 19)` arrays for training and inference.

### 2.3 Prediction Models (`models.py`)
- **`ActionConditionedRULPredictor`**:
  - Dual ensemble: primary mean regressor + residual uncertainty regressor.
  - Target formulation: supports `target_transform="log10"` per Severson 2019 ($y = \log_{10}(\text{RUL}_{\text{repeat}})$) or `"linear"`.
  - Analytical variance inversion guaranteeing positive cycle outputs.
  - Persistence: `save(filepath)` and `load(filepath)` via joblib.
- **`NeuralRULPredictorHead`** (`nn.Module`):
  - Lightweight PyTorch MLP outputting $(\mu, \sigma)$ with Gaussian negative log-likelihood (NLL) loss.
  - Deployed standalone or as auxiliary multi-task supervision for SAC shared state encoders.
- **`RULPredictor`**: GPR/RF baseline for cycle-level feature regression.

### 2.4 RL Integration & Truncation Bootstrap ($V_{\text{tail}}$)
- **Zero Immediate Reward Corruption**: RUL predictions are strictly prohibited from being linearly blended into single-step transition rewards $r_t = -d_{\text{life}}$.
- **Tail Value Bootstrap**: When an episode hits maximum steps (`truncated = True`), the RUL head provides the asymptotic tail value:
  $$V_{\text{tail}}(s, a) = \frac{\mu_{\text{RUL}}(s, a)}{1 - \gamma} \bar{r}_{\text{step}}$$
  mitigating finite-horizon truncation bias.

---

## 3. Path Conventions & Pretrained Checkpoints
- Training Data: `results/transition_data/oxford_transitions_2000.npz`
- Pretrained Models:
  - Actor mode (13-dim): `results/rul_prediction/rul_predictor_actor.joblib`
  - Critic mode (19-dim): `results/rul_prediction/rul_predictor_critic.joblib`
- Training CLI: `python scripts/train_rul_predictors.py --data results/transition_data/oxford_transitions_2000.npz`

---

## 4. Verification & Test Commands
Run RUL prediction tests with `PYTHONPATH=src`:

```bash
PYTHONPATH=src pytest tests/test_rul.py \
                     tests/test_action_conditioned_rul.py -v
```
