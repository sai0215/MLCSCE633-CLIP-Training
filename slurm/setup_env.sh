#!/bin/bash
# One-time setup. Run on a login node from the repository root:
#   bash slurm/setup_env.sh
set -eo pipefail
source slurm/env.sh

mkdir -p "$ARCHIVE_DIR" "$RUNS_DIR" "$HF_HOME" "$PIP_CACHE_DIR" logs

ml purge
ml WebProxy
ml ModuLair
modulair create "$VENV_NAME" -t "$TOOLCHAIN"
modulair activate "$VENV_NAME"

# The PyPI Linux wheels of torch 2.7.0 include the CUDA runtime.
pip install -r requirements.txt

python -c "import torch, torchvision, timm, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
python -m unittest discover tests
python scripts/prefetch_models.py
echo "environment ready. Next: bash scripts/download_data.sh"
