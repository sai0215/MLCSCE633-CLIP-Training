#!/bin/bash
# Any script that needs a GPU and the data. Submit from the repository root:
#   sbatch slurm/gpu_job.slurm <script.py> [arguments]
#   sbatch slurm/gpu_job.slurm scripts/greedy_soup.py OUT.pt A.pt B.pt --workers 16
#   sbatch slurm/gpu_job.slurm eval.py --checkpoint A.pt B.pt C.pt --workers 16
# The data is unpacked once per job, so several checkpoints in one job are faster than
# one job each.
#SBATCH --job-name=clip-job
#SBATCH --output=logs/%x.%j.out
#SBATCH --time=02:00:00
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
SCRIPT="${1:?usage: sbatch slurm/gpu_job.slurm <script.py> [arguments]}"
shift
stage_data
python "$SCRIPT" "$@"
