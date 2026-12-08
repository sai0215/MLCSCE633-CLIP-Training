#!/bin/bash
# Submit the experiments of one group from configs/experiments.txt.
#   bash slurm/submit.sh core            # submit
#   DRY_RUN=1 bash slurm/submit.sh all   # only print the commands
# Extra sbatch options: SBATCH_OPTS="--time=12:00:00" bash slurm/submit.sh core
set -eo pipefail
GROUP="${1:?usage: bash slurm/submit.sh <core|optim|ablation|followup|seeds|tuning|round3|round4|round5|round5x|all>}"
LIST="${LIST:-configs/experiments.txt}"
mkdir -p logs

count=0
while read -r group name args; do
    case "$group" in ''|\#*) continue ;; esac
    [ "$GROUP" = all ] || [ "$GROUP" = "$group" ] || continue
    cmd="sbatch $SBATCH_OPTS --job-name=$name slurm/train.slurm $name $args"
    echo "$cmd"
    [ -n "$DRY_RUN" ] || $cmd
    count=$((count + 1))
done < "$LIST"
echo "$count job(s)${DRY_RUN:+ (dry run)}"
[ "$count" -gt 0 ]
