# Improving CLIP Training (CSCE 633, Fall 2026)

Train a ResNet-50 + DistilBERT image-text model on the 100k CC3M subset
(batch size 128, 30 epochs) and compare loss functions and optimizers.
Score = mean of COCO image-to-text R@1, COCO text-to-image R@1 and ImageNet
zero-shot top-1.

## Final model: `best_soup.pt`

Our submitted model is `best_soup.pt` (363 MB, submitted alongside this code; model
files are not in git). It is a temperature-diverse weight average (TDWA): the uniform
average of the weights of three 30-epoch runs that share the seed and differ only in
how the contrastive temperature is set. See Section 3.5 of the report.

| Ingredient (weight ⅓ each) | Run | Validation average |
|---|---|---|
| A: iSogCLR, per-sample τ from 0.01, SGD lr 5e-2 | `isogclr_sgd_lr5e-2` | 19.68 |
| B: iSogCLR, per-sample τ warm-started at 0.02, SGD lr 5e-2 | `isogclr_sgd_tauwarm` | 19.63 |
| C: SogCLR, fixed τ = 0.02, SGD lr 5e-2 | `sogclr_sgd_tau0.02` | 19.58 |

Validation results of `best_soup.pt`, evaluated twice on HPRC with identical results:

| I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | ImageNet top-1 | top-5 | **Average** |
|---|---|---|---|---|---|---|---|---|
| 17.74 | 38.86 | 50.18 | 11.77 | 29.00 | 39.75 | 30.04 | 50.54 | **19.85** |

SHA-256: `45e034c2471285504bb23cad46e348630063971e22a3a3edcc779958e53cc36c`
(check with `shasum -a 256 -c SHA256SUMS`).

**Load it.** The file holds `{"model": state_dict, "soup": recipe}`, with the same module
names as the course codebase (`visual_encoder`, `vision_proj`, `text_encoder`,
`text_proj`). The network has no temperature parameter; evaluation ranks by cosine
similarity of the normalized embeddings.

```python
import torch
from clipx.model import DualEncoder

model = DualEncoder(pretrained=False)
model.load_state_dict(torch.load("best_soup.pt", map_location="cpu", weights_only=True)["model"])
```

**Evaluate it.**

```bash
python eval.py --checkpoint best_soup.pt --data_root <data>     # any machine with the data
sbatch slurm/eval.slurm /path/to/best_soup.pt                   # on HPRC
```

**Rebuild it** from the three runs' checkpoints (the weights are normalized to sum to 1):

```bash
R=$SCRATCH/clip_project/runs
python scripts/soup.py best_soup.pt \
  $R/isogclr_sgd_lr5e-2/best.pt:1 $R/isogclr_sgd_tauwarm/best.pt:1 $R/sogclr_sgd_tau0.02/best.pt:1
```

The instructor approved submitting a weight-averaged model as long as it can be loaded
and evaluated like a single checkpoint. Our best single run, `isogclr_sgd_lr5e-2/best.pt`
(19.68), is reported in the paper but is not the submitted model.

## Results

41 training runs, all at batch size 128 for 30 epochs. Every run's validation scores
are in [results_table.md](results_table.md) (main metrics),
[results_table_full.md](results_table_full.md) (R@5, R@10, ImageNet top-5, final τ)
and [results_table.tex](results_table.tex); the analysis is in the
[report](report/report.pdf). Highlights (validation average, %):

| Model | Average |
|---|---|
| Course SogCLR baseline (reported by the course) | 16.55 |
| Our SogCLR reproduction (AdamW) | 17.03 |
| iSogCLR (AdamW) | 17.88 |
| SogCLR + SGD, lr 5e-2 | 18.82 |
| iSogCLR + SGD, lr 5e-2: best single run of the main study | 19.68 |
| iSogCLR + SGD, 3× temperature step (`isogclr_sgd_etatau3e-4`) | 19.85 |
| **TDWA of three SGD runs: submitted final model** | **19.85** |

- Global contrastive losses (SogCLR, iSogCLR) beat every mini-batch loss by 2.2–3.8 points.
- Most of iSogCLR's gain is a higher temperature: a fixed τ recovers most of it with
  AdamW and all of it with SGD.
- Optimizer rankings depend on the learning rate and on decoupled weight decay: Adam
  with L2 decay collapses, tuned SGD beats AdamW by 1.8 points.
- iSogCLR's per-sample temperatures are still rising after their 30 updates; a 3×
  larger step moves them to 0.033 and ties the final model.
- TDWA, our method: every weight-averaged blend beats its ingredients (+0.17 over
  the best single run, within our 0.4 noise threshold).

## Team

We worked on the project together and jointly conceived TDWA; each member led one part
(details in the report).

- **Harshal Muthiyan**: training system, SogCLR baseline and loss comparison; TDWA
  averaging code.
- **Manikanta Naga Pavan Sai Preetam Jonnakuti**: experimental study on HPRC and its
  findings; every TDWA blend run.
- **Surya Venkata Naga Sai Vignesh Guturu**: temperature warm start, best single model;
  TDWA formulation and final model.

## Layout

| Path | Contents |
|---|---|
| `train.py`, `eval.py` | training (resumable) and evaluation |
| `clipx/` | model, losses, optimizers, data, metrics |
| `slurm/` | HPRC setup and job scripts; paths and modules are in `slurm/env.sh` |
| `configs/experiments.txt` | the list of runs |
| `scripts/` | data download, weight prefetch, result tables, `soup.py` (TDWA weight averaging) |
| `tests/` | checks of the losses against the formulas |
| `results_table*.md`, `results_table.tex` | validation results of all 41 runs |
| `report/` | the report (`report.pdf`) and its LaTeX source |
| `presentation/` | the slides (`CLIP_presentation.pptx` and `.pdf`), built by `build_deck.js` with speaker notes from `notes.json` |
| `README_HPRC.md` | the HPRC guide: every run, time estimates, troubleshooting, the final model |

## Running on HPRC

For the full list of runs, with time estimates and troubleshooting, follow
[README_HPRC.md](README_HPRC.md). The steps below are the original first-time setup.

The scripts target **FASTER** (`gpu` partition; A100 for most of our runs, A40 for a few) and use ModuLair, following
HPRC's Spring 2026
[environment training](https://hprc.tamu.edu/files/training/2026/Spring/Setting_Up_Coding_Environments_for_HPC.pdf).
Check module names (`ml spider Python`), partition and GPU names against the
current HPRC documentation before the first submission.

### 1. Copy the code (from your laptop)

```bash
rsync -av --exclude venv --exclude .git --exclude __pycache__ \
  ./ <netid>@faster.hprc.tamu.edu:/scratch/user/<netid>/clip_project/code/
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
sbatch --job-name=isogclr_sgd_etatau3e-4 slurm/train.slurm isogclr_sgd_etatau3e-4 \
  --loss isogclr --rho 2.0 --optimizer sgd --lr 5e-2 --eta_tau 3e-4   # 3x temperature step (by hand)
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

Each run's `best.pt` holds `{"model": state_dict}` with the same module names as the
course codebase. The submitted model is the TDWA average of three of them (see
[Final model](#final-model-best_souppt)); check any checkpoint with `eval.slurm` before
relying on it.

To plot learning curves locally, copy the logs (small files; `runs/` is gitignored):

```bash
rsync -av --include '*/' --include 'log.jsonl' --include 'config.json' --exclude '*' \
  <netid>@faster.hprc.tamu.edu:/scratch/user/<netid>/clip_project/runs/ ./runs/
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
8. **TDWA**: average the weights of three of the best SGD runs with `scripts/soup.py`
   (see [Final model](#final-model-best_souppt)), and evaluate the result.
9. **Step-size run**: `isogclr_sgd_etatau3e-4`, which tests whether iSogCLR's
   temperatures are limited by their step size.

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

## Report and presentation

- Report: [report/report.pdf](report/report.pdf) (14 pages, NeurIPS style). Rebuild with
  `cd report && tectonic report.tex`.
- Slides: [presentation/CLIP_presentation.pdf](presentation/CLIP_presentation.pdf), and the
  `.pptx` with speaker notes. Rebuild with `node presentation/build_deck.js` (needs
  `pptxgenjs`), then `python3 presentation/postprocess.py presentation/CLIP_presentation.pptx`.
