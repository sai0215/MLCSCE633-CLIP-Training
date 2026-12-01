#!/bin/bash
# Short end-to-end check on a real GPU. Submit from the repository root:
#   sbatch slurm/smoke.slurm
#SBATCH --job-name=clip-smoke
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
nvidia-smi
time stage_data

OUT="$RUNS_DIR/smoke_$SLURM_JOB_ID"
COMMON="--output_dir $OUT --workers 16 --epochs 2 --limit_train 12800 --eval_every 2 --limit_zeroshot 2000"
# First call stops after one epoch, the second resumes: this tests checkpointing.
python train.py $COMMON --stop_after_epoch 1
python train.py $COMMON
python eval.py --checkpoint "$OUT/best.pt" --workers 16

echo
echo "Full run estimate: 'train_seconds' above covers 12,800 pairs. Multiply by 7.8 for one"
echo "full epoch, then by 30, and add six full evaluations. Set --time in train.slurm from that."
