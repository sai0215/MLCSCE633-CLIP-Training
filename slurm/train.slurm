#!/bin/bash
# One 30-epoch run. Submit from the repository root:
#   sbatch slurm/train.slurm <run_name> [train.py arguments]
#   sbatch slurm/train.slurm sogclr_adamw --loss sogclr --optimizer adamw
# If the job runs out of time, submit the identical command again to resume.
#SBATCH --job-name=clip-train
#SBATCH --output=logs/%x.%j.out
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
activate_env
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

RUN_NAME="${1:?usage: sbatch slurm/train.slurm <run_name> [train.py args]}"
shift
OUT="$RUNS_DIR/$RUN_NAME"
if [ -f "$OUT/final.pt" ]; then
    echo "$RUN_NAME already finished"
    exit 0
fi

nvidia-smi
stage_data
python train.py --output_dir "$OUT" --workers 16 "$@"
