#!/bin/bash
# Evaluate one checkpoint. Submit from the repository root:
#   sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run_name>/best.pt
#SBATCH --job-name=clip-eval
#SBATCH --output=logs/%x.%j.out
#SBATCH --time=01:00:00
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
CHECKPOINT="${1:?usage: sbatch slurm/eval.slurm <checkpoint> [eval.py args]}"
shift
stage_data
python eval.py --checkpoint "$CHECKPOINT" --workers 16 "$@"
