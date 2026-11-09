#!/usr/bin/env bash
# Build observed query features, sample trained interval posterior draw 0, and export specs.
# Submit after the interval training job; add --nodelist=c1 for the currently tested GPU.
# The pp PyTorch wheel carries CUDA 12.8 and was checked on c1; do not load cuda/11.5.
#SBATCH --job-name=joule_7d_interval_query
#SBATCH --partition=GPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the BetaBattery project root}"
cd "$REPO_ROOT"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

: "${INTERVAL_INDEX:?set INTERVAL_INDEX to the collected interval_index.json}"
: "${INTERVAL_MODEL_ARTIFACT:?set INTERVAL_MODEL_ARTIFACT to the trained model artifact directory}"
: "${INTERVAL_RUN_ROOT:?set INTERVAL_RUN_ROOT to a new posterior-validation results directory}"
: "${POSTERIOR_CANDIDATE_ROOT:?set POSTERIOR_CANDIDATE_ROOT separate from the training candidate root}"

DATA_ROOT="${BETABATTERY_DATA_DIR:-$REPO_ROOT/data}"
RESULTS_ROOT="${BETABATTERY_RESULTS_DIR:-$REPO_ROOT/results}"
PYTHON_BIN="${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}"
QUERY_DIR="$INTERVAL_RUN_ROOT/queries"
SELECTION_DIR="$INTERVAL_RUN_ROOT/selection"
DRAW_FILE="$QUERY_DIR/posterior_draws.npz"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable is not available: $PYTHON_BIN" >&2
    exit 2
fi

mkdir -p "$INTERVAL_RUN_ROOT"
if [[ ! -f "$INTERVAL_RUN_ROOT/README.md" ]]; then
    cat > "$INTERVAL_RUN_ROOT/README.md" <<'EOF'
# Shared 7D interval posterior validation

This run keeps observed inference queries, posterior draw selections, and independent P2D validation evidence. Its candidate root is separate from the training candidate root and is never collected into the training dataset.
EOF
fi

export BETABATTERY_DATA_DIR="$DATA_ROOT"
export BETABATTERY_RESULTS_DIR="$RESULTS_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1

nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader

"$PYTHON_BIN" scripts/joule_mj1_7d_interval_closed_loop.py query \
    --index "$INTERVAL_INDEX" \
    --data-root "$DATA_ROOT" \
    --results-root "$RESULTS_ROOT" \
    --output-dir "$QUERY_DIR"

"$PYTHON_BIN" scripts/joule_mj1_7d_interval_infer.py \
    --artifact-dir "$INTERVAL_MODEL_ARTIFACT" \
    --features "$QUERY_DIR/features.npy" \
    --manifest "$QUERY_DIR/query_manifest.json" \
    --output "$DRAW_FILE" \
    --num-samples 1 \
    --seed 1106 \
    --device cuda

"$PYTHON_BIN" scripts/joule_mj1_7d_interval_closed_loop.py select-draws \
    --query-manifest "$QUERY_DIR/query_manifest.json" \
    --features "$QUERY_DIR/features.npy" \
    --posterior-draws "$DRAW_FILE" \
    --all-queryable \
    --candidate-root "$POSTERIOR_CANDIDATE_ROOT" \
    --output-dir "$SELECTION_DIR" \
    --draw-index 0 \
    --inference-seed 1106
