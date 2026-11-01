#!/usr/bin/env bash
#SBATCH --job-name=mj1_7d_rpt
#SBATCH --partition=CPUcompute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Submit material_to_rpt500 with `sbatch --nodelist=c9` (runtime enforces c9).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p slurm_logs

if command -v module >/dev/null 2>&1; then
    module purge 2>/dev/null || true
    module load gnu9/9.3.0
    module load Miniforge/3
fi

export PYTHONPATH=src:.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ $# -ne 2 && $# -ne 3 ]]; then
    echo "usage: sbatch [--nodelist=c9] slurm/joule_mj1_7d_rpt_pilot.sbatch CONFIG OUTPUT_DIR [positive_current_tail|material_porosity_tail|post_rpt_m101|material_post_rpt_m101|to_rpt200|material_to_rpt200|material_to_rpt500|rpt_volume_context]" >&2
    exit 2
fi

if [[ $# -eq 3 && "$3" != "positive_current_tail" && "$3" != "material_porosity_tail" && "$3" != "post_rpt_m101" && "$3" != "material_post_rpt_m101" && "$3" != "to_rpt200" && "$3" != "material_to_rpt200" && "$3" != "material_to_rpt500" && "$3" != "rpt_volume_context" ]]; then
    echo "unsupported RPT pilot mode: $3" >&2
    exit 2
fi
if [[ $# -eq 3 ]]; then
    if [[ ! "$SLURM_JOB_ID" =~ ^[0-9]+$ ]]; then
        echo "$3 requires a numeric SLURM_JOB_ID" >&2
        exit 2
    fi
    python_bin="/home/zxsun/miniconda3/envs/pp/bin/python"
    if [[ -v BETABATTERY_PYTHON ]]; then
        python_bin="$BETABATTERY_PYTHON"
    fi
    if [[ "$3" == "positive_current_tail" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --positive-current-tail --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    elif [[ "$3" == "material_porosity_tail" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --material-porosity-tail --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    elif [[ "$3" == "post_rpt_m101" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --post-rpt-m101 --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    elif [[ "$3" == "material_post_rpt_m101" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --post-rpt-m101 --material-porosity --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    elif [[ "$3" == "rpt_volume_context" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --rpt-volume-context --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    elif [[ "$3" == "material_to_rpt200" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --to-rpt200 --material-porosity --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    elif [[ "$3" == "material_to_rpt500" ]]; then
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --to-rpt500 --material-porosity --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    else
        "$python_bin" -u scripts/joule_mj1_7d_rpt_pilot.py --to-rpt200 --config "$1" --output-dir "$2/$SLURM_JOB_ID"
    fi
    exit $?
fi
"${BETABATTERY_PYTHON:-/home/zxsun/miniconda3/envs/pp/bin/python}" -u scripts/joule_mj1_7d_rpt_pilot.py \
    --config "$1" \
    --output-dir "$2"
