#!/bin/bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
upstream_job=${1:-56334}
shard_job=$(sbatch --parsable --dependency=afterok:$upstream_job "$script_dir/run_shards.sbatch" | cut -d ";" -f1)
merge_job=$(sbatch --parsable --dependency=afterok:$shard_job "$script_dir/merge_pools.sbatch" | cut -d ";" -f1)
train_job=$(sbatch --parsable --dependency=afterok:$merge_job "$script_dir/train_shared.sbatch" | cut -d ";" -f1)
printf "shards=%s merge=%s train=%s\n" "$shard_job" "$merge_job" "$train_job"
