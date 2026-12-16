#!/bin/bash
set -euo pipefail
if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
    echo "usage: $0 <completed-native-job-id>" >&2
    exit 2
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
native_job="$1"
shard_job=$(sbatch --parsable --dependency="afterok:${native_job}" "$script_dir/run_shards.sbatch" | cut -d ";" -f1)
merge_job=$(sbatch --parsable --dependency="afterok:${shard_job}" "$script_dir/merge_pools.sbatch" | cut -d ";" -f1)
train_job=$(sbatch --parsable --dependency="afterok:${merge_job}" "$script_dir/train_shared.sbatch" | cut -d ";" -f1)
q25_job=$(sbatch --parsable --dependency="afterok:${train_job}" "$script_dir/fit_q25.sbatch" | cut -d ";" -f1)
printf "native=%s shards=%s merge=%s train=%s q25=%s\n" "$native_job" "$shard_job" "$merge_job" "$train_job" "$q25_job"
