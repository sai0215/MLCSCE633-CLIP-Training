#!/bin/bash
#SBATCH --job-name=merges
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
S7="$R/r5_plain_ds1/best.pt $R/r5_plain_ds2/best.pt $R/r5_gcos_ds3/best.pt $R/r5_gcos_ds4/best.pt $R/r5_gcos04_ds5/best.pt $R/r5_vis02_ds6/best.pt $R/r5_cyclip_ds7/best.pt"
python scripts/soup.py $M/soup_r5.pt $S7
python scripts/model_stock.py $M/stock_r5.pt --init $R/r5_plain_ds1/init.pt $S7
python scripts/soup.py $M/soup_gcos.pt $R/r5_gcos04_ds5/best.pt $R/r5_gcos_ds3/best.pt $R/r5_gcos_ds4/best.pt
stage_data
python eval.py --checkpoint $M/soup_r5.pt $M/stock_r5.pt $M/soup_gcos.pt --workers 16
