# Improving CLIP Training (CSCE 633, Fall 2026)

Train a ResNet-50 + DistilBERT image-text model on the 100k CC3M subset
(batch size 128, 30 epochs) and compare loss functions and optimizers.
Score = mean of COCO image-to-text R@1, COCO text-to-image R@1 and ImageNet
zero-shot top-1.

## Layout

| Path | Contents |
|---|---|
| `train.py`, `eval.py` | training (resumable) and evaluation |
| `clipx/` | model, losses, optimizers, data, metrics |
| `slurm/` | HPRC setup and job scripts; paths and modules are in `slurm/env.sh` |
| `configs/experiments.txt` | the list of runs |
| `scripts/` | data download, weight prefetch, result tables, weight averaging (`soup.py`, `greedy_soup.py`, `model_stock.py`) |
| `tests/` | checks of the losses against the formulas |

## Running on HPRC

For the remaining runs, with run counts, time estimates and troubleshooting, follow
[README_HPRC.md](README_HPRC.md). The steps below are the original first-time setup.

The scripts target **Grace** (A100, `gpu` partition) and use ModuLair, following
HPRC's Spring 2026
[environment training](https://hprc.tamu.edu/files/training/2026/Spring/Setting_Up_Coding_Environments_for_HPC.pdf).
Check module names (`ml spider Python`), partition and GPU names against the
current HPRC documentation before the first submission.

### 1. Copy the code (from your laptop)

```bash
rsync -av --exclude venv --exclude .git --exclude __pycache__ \
  ./ <netid>@grace.hprc.tamu.edu:/scratch/user/<netid>/clip_project/code/
```

Or push to a private Git repository and clone it on the cluster.

### 2. One-time setup (login node)

```bash
cd $SCRATCH/clip_project/code
bash slurm/setup_env.sh          # venv, packages, tests, pretrained weights
bash scripts/download_data.sh    # about 10.6 GB into $SCRATCH/clip_project/archives
```

`setup_env.sh` creates the environment, so run it once. To redo only the package
step, activate the environment and run `pip install -r requirements.txt`.

### 3. Smoke test (always do this first)

```bash
sbatch slurm/smoke.slurm
squeue --me
tail -f logs/clip-smoke.<jobid>.out
```

It stages the data, trains on 12,800 pairs, resumes from a checkpoint and
evaluates. Use the reported `train_seconds` to choose `--time` and to check
your SU balance (`myproject`) **before** submitting many runs.

### 4. Experiments

```bash
sbatch slurm/train.slurm sogclr_adamw --loss sogclr      # one run (baseline)
DRY_RUN=1 bash slurm/submit.sh all                       # preview all runs
bash slurm/submit.sh core                                # 6 loss functions
bash slurm/submit.sh optim                               # 4 more optimizers
bash slurm/submit.sh ablation                            # hyperparameters and ideas
bash slurm/submit.sh followup                            # Adam fix, tau controls, final candidate
bash slurm/submit.sh seeds                               # second seed: baseline and isogclr
bash slurm/submit.sh tuning                              # Lion and SGD learning rates
bash slurm/submit.sh round3                              # final-model candidates, Lion lr 1e-5
bash slurm/submit.sh round4                              # SGD + DLR, temperature warm start, seeds
bash slurm/submit.sh round5                              # runs for averaging: other data orders, gamma schedule
bash slurm/submit.sh round5x                             # optional: gamma floor, image encoder lr, CyCLIP
```

`train.slurm` asks for 4 hours. If a run hits the time limit, submit the same
command again: it resumes from the last finished epoch. Do not submit a run name
that is already queued or running. `submit.sh core` includes `sogclr_adamw`, so
skip it there if you started it by hand and it is still running. A run that has
already finished exits at once, so resubmitting a group only reruns what is missing.

### 5. Results

```bash
python scripts/collect_results.py $SCRATCH/clip_project/runs
python scripts/collect_results.py $SCRATCH/clip_project/runs --latex
python scripts/collect_results.py $SCRATCH/clip_project/runs --full    # R@5/R@10, top-5, final tau
sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run>/best.pt
sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run>/best.pt --zs_norm clip
```

`best.pt` holds `{"model": state_dict}` with the same module names as the course
codebase. Submit it together with the code. Before submitting, check with
`eval.slurm` that it reproduces the numbers in its `log.jsonl`.

To plot learning curves locally, copy the logs (small files; `runs/` is gitignored):

```bash
rsync -av --include '*/' --include 'log.jsonl' --include 'config.json' --exclude '*' \
  <netid>@grace.hprc.tamu.edu:/scratch/user/<netid>/clip_project/runs/ ./runs/
```

## Suggested order

1. **Reproduce the baseline.** Run `sogclr_adamw`. The course notebook reports,
   for SogCLR: I2T 14.38, T2I 10.73, ImageNet 24.54, average 16.55 (CLIP:
   average 14.22). Investigate a large gap before running anything else.
2. **core**, then **optim**.
3. Tune the learning rate of each optimizer you report. The defaults in
   `clipx/optim.py` are starting points, so an untuned comparison is not fair.
4. **ablation**, then combine whatever helped into a final model.
5. **followup**, **seeds** and **tuning**: controls and repeats that the first
   results call for (see the comments in `configs/experiments.txt`).
6. **round3**: candidates for the final model and a second seed of the current best.
7. **round4**: changes on top of the best model (discriminative learning rates with
   SGD, a temperature warm start for iSogCLR, both), its second seed, and checks of
   the warm start and the temperature finding.
8. **round5**: runs that share the starting weights (`--seed 42`) but see the data in a
   different order (`--data_seed`), to be averaged; two of them use FastCLIP's gamma
   schedule. How to merge and evaluate them is in
   [README_HPRC.md](README_HPRC.md#round-5-independent-runs-for-averaging).

## Differences from the course codebase

This is a separate implementation; cite the
[course codebase](https://github.com/xywei00/csce689_iSogCLR) in the report.

- Kept: encoders, 256-d linear heads, image size, caption cleaning, 30 tokens,
  evaluation preprocessing, 80 ImageNet prompts, AdamW 2e-4 with weight decay
  0.02, warmup then cosine, SogCLR `tau=0.01`, `gamma=0.8`.
- Augmentation is a torchvision version of theirs, so it is close but not identical.
- The learning-rate schedule is applied per iteration.
- iSogCLR is written from equation (4), with its own `rho` and `eta` defaults.
- Validation runs every 5 epochs to select `best.pt`.

ImageNet evaluation uses ImageNet mean/std, as the course code does, although
training uses CLIP mean/std. `--zs_norm clip` measures the other choice, but the
graders may use their own preprocessing.

## Rules to respect

- Train only on the provided CC3M subset.
- Keep ResNet-50 and DistilBERT, batch size 128 and 30 epochs. The `--epochs`,
  `--batch_size` and `--limit_*` flags are for debugging; `collect_results.py`
  hides such runs.
- The ImageNet and COCO validation sets are for model selection only.

## Local development

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests
```

All training and evaluation for the project runs on HPRC; this is only for
editing and running the tests. On macOS, pass `--workers 0` to `train.py` and `eval.py`. With worker processes
the script can hang at exit, waiting on PyTorch's `torch_shm_manager` helper.

## Report

`template/template.tex` loads `neurips_2023`, so rename
`template/neurips_2023 (1).sty` to `neurips_2023.sty` before compiling. The
report needs 5+ pages and a description of every member's contribution.
