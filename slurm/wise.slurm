#!/bin/bash
# Idea 1: blend the greedy soup's image encoder towards the pretrained weights, plus
# the plain average of r_bb005 + r_bb01. Builds the checkpoints, then evaluates them.
#SBATCH --job-name=wise
#SBATCH --output=logs/%x.%j.out
#SBATCH --time=01:30:00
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
R=$RUNS_DIR; M=$WORK_ROOT/merges; mkdir -p $M
python scripts/wise_blend.py --soup $M/greedy_all.pt --init $R/r5_plain_ds1/init.pt --out_dir $M --alphas 0.97 0.95 0.9 0.8 --both 0.9
python scripts/soup.py $M/soup_bb005_bb01.pt $R/r_bb005/best.pt $R/r_bb01/best.pt
stage_data
python eval.py --checkpoint $M/wise_vis_0.97.pt $M/wise_vis_0.95.pt $M/wise_vis_0.9.pt $M/wise_vis_0.8.pt $M/wise_both_0.9.pt $M/soup_bb005_bb01.pt --workers 16
