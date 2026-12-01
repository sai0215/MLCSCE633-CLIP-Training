# Shared settings, sourced by every script. Edit here if your paths differ.
# Values can be overridden from the shell, e.g.  VENV_NAME=other sbatch ...

: "${SCRATCH:?SCRATCH is not set; are you on an HPRC cluster?}"

export VENV_NAME="${VENV_NAME:-clip633}"
export TOOLCHAIN="${TOOLCHAIN:-GCC/13.2.0 OpenMPI/4.1.6 Python/3.11.5}"

export WORK_ROOT="${WORK_ROOT:-$SCRATCH/clip_project}"
export ARCHIVE_DIR="$WORK_ROOT/archives"      # the four course .tar(.gz) files
export RUNS_DIR="$WORK_ROOT/runs"             # checkpoints and logs
export HF_HOME="$WORK_ROOT/hf_cache"          # pretrained weights (keeps $HOME small)
export PIP_CACHE_DIR="$WORK_ROOT/pip_cache"

activate_env() {
    ml purge
    ml WebProxy
    ml ModuLair
    modulair activate "$VENV_NAME"
}

# Unpack the dataset onto the compute node's local disk. This keeps roughly
# 155,000 small files off $SCRATCH (file-count quota) and reads faster.
stage_data() {
    export DATA_ROOT="${TMPDIR:?TMPDIR is not set}/data"
    mkdir -p "$DATA_ROOT/imagenet"
    local free_gb
    free_gb=$(df -Pk "$DATA_ROOT" | awk 'NR==2 {print int($4/1048576)}')
    echo "staging data to $DATA_ROOT (${free_gb} GB free)"
    if [ "$free_gb" -lt 15 ]; then
        echo "not enough space in TMPDIR for the dataset (need about 15 GB)" >&2
        return 1
    fi
    tar -xzf "$ARCHIVE_DIR/clip_train.tar.gz" -C "$DATA_ROOT" &&
    tar -xzf "$ARCHIVE_DIR/cc3m_subset_100k.tar.gz" -C "$DATA_ROOT" &&
    tar -xzf "$ARCHIVE_DIR/mscoco_val.tar.gz" -C "$DATA_ROOT" &&
    tar -xf "$ARCHIVE_DIR/val.tar" -C "$DATA_ROOT/imagenet"
}
