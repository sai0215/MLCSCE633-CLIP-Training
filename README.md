# Improving CLIP Training (CSCE 633, Fall 2026)

Train a ResNet-50 + DistilBERT image-text model on the 100k CC3M subset
(batch size 128, 30 epochs) and compare loss functions and optimizers.
Score = mean of COCO image-to-text R@1, COCO text-to-image R@1 and ImageNet
zero-shot top-1.

## Final model: `best_module_soup_v6.pt`

Our submitted model is `best_module_soup_v6.pt` (363 MB, submitted alongside this code;
model files are not in git). It is a **per-encoder greedy soup** of 11 SGD runs: the
image encoder (ResNet-50 + projection) averages 8 runs and the text encoder
(DistilBERT + projection) averages 11. All runs share the starting weights
(`--seed 42`) and differ in their data order (`--data_seed`) and recipe. See Sections
3.7 and 4.10 of the [report](report/report.pdf).

Validation results of `best_module_soup_v6.pt` (evaluated from the saved file with
`eval.py`):

| I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | ImageNet top-1 | top-5 | **Average** |
|---|---|---|---|---|---|---|---|---|
| 19.18 | 41.62 | 53.04 | 12.79 | 30.30 | 41.31 | 30.58 | 51.37 | **20.85** |

SHA-256: `f5f87eb50ebeda995714e13e748775f66ccdc68326a8ecb2afee7ba58a07faa5`
(check with `shasum -a 256 -c SHA256SUMS`).

| Side | Ingredients (run names under `$SCRATCH/clip_project/runs/`, each `best.pt`) |
|---|---|
| Image and text | `r5_gcos04_ds5`, `r6_gcos04_ds22`, `r6_et5_g04_ds23`, `r6_et5_g04_ds24`, `r5_cyclip_ds7`, `r8_ema_et4_ds43`, `r9_cyc_et5_ds51`, `r9_lr4e2_ds54` |
| Text only | `r10_cyc_et4_ds65`, `r10_cyc_et4_ds66`, `r10_cyc_et4_ds68` |

**Load it.** The file holds `{"model": state_dict, "metrics": ..., "module_soup": recipe}`,
with the same module names as the course codebase (`visual_encoder`, `vision_proj`,
`text_encoder`, `text_proj`). The network has no temperature parameter; evaluation ranks
by cosine similarity of the normalized embeddings.

```python
import torch
from clipx.model import DualEncoder

model = DualEncoder(pretrained=False)
model.load_state_dict(torch.load("best_module_soup_v6.pt", map_location="cpu", weights_only=True)["model"])
```

**Evaluate it.**

```bash
python eval.py --checkpoint best_module_soup_v6.pt --data_root <data>   # any machine with the data
sbatch slurm/eval.slurm /path/to/best_module_soup_v6.pt                 # on HPRC
```

**Rebuild it.** First the greedy soup of the eight shared ingredients
(`scripts/greedy_soup.py`, which writes `greedy_v5.pt`, 20.78), then the per-encoder step,
which tries each new run on the image side and on the text side and keeps it only where
the validation average does not drop:

```bash
R=$SCRATCH/clip_project/runs; M=$SCRATCH/clip_project/merges
sbatch slurm/gpu_job.slurm scripts/module_soup.py $M/module_v6.pt $M/greedy_v5.pt \
  $R/r9_cyc_et4_ds52/best.pt $R/r10_cyc_et4_ds65/best.pt $R/r10_cyc_et4_ds66/best.pt \
  $R/r10_cyc_et4_ds67/best.pt $R/r10_cyc_et4_ds68/best.pt --workers 16
```

The instructor approved submitting a weight-averaged model as long as it can be loaded
and evaluated like a single checkpoint. Ingredients were chosen on the validation sets,
so the hidden test score will likely be somewhat lower.

**Earlier models** (also kept, with checksums, in `final_model/` on HPRC):
`best.pt` (best single run of the main study, 19.67), `best_soup.pt` (TDWA of three runs,
19.85), and greedy soups `best_greedy_soup*.pt` (20.47 to 20.78).

## Results

90 training runs, all at batch size 128 for 30 epochs. Rounds 1-4 are in
[results_table.md](results_table.md), [results_table_full.md](results_table_full.md) and
[results_table.tex](results_table.tex); round 5 in [results/round5.md](results/round5.md);
rounds 6-10 and the full analysis in the [report](report/report.pdf). Highlights
(validation average, %):

| Model | Average |
|---|---|
| Course SogCLR baseline (reported by the course) | 16.55 |
| Our SogCLR reproduction (AdamW) | 17.03 |
| iSogCLR (AdamW) | 17.88 |
| SogCLR + SGD, lr 5e-2 | 18.82 |
| iSogCLR + SGD, lr 5e-2: best single run of the main study | 19.68 |
| TDWA of three SGD runs (`best_soup.pt`) | 19.85 |
| + gamma schedule 1 → 0.4 (mean of 9 runs) | 20.04 |
| + temperature step 4e-4 (mean of 3 runs) | 20.15 |
| + CyCLIP, lambda 0.01 (mean of 5 runs; best single run 20.65) | 20.54 |
| Greedy soup of 8 runs with their own data orders | 20.78 |
| **Per-encoder greedy soup: submitted final model** | **20.85** |

- Global contrastive losses (SogCLR, iSogCLR) beat every mini-batch loss by 2.2–3.8 points.
- Most of iSogCLR's gain is a higher temperature: a fixed τ recovers most of it with
  AdamW and all of it with SGD.
- Optimizer rankings depend on the learning rate and on decoupled weight decay: Adam
  with L2 decay collapses, tuned SGD beats AdamW by 1.8 points.
- FastCLIP's decaying gamma, a faster temperature step and CyCLIP add 0.36, 0.11 and 0.39.
- Runs that share the initialization but not the data order average far better than runs
  that share both (TDWA +0.17; greedy soup of 8 runs +0.45 over its best ingredient).
- Letting each encoder choose its own soup ingredients adds 0.07: three CyCLIP runs
  helped only the text side.
- Did not help: EMA of the weights, blending towards the pretrained weights, mixing AdamW
  and SGD runs, learned soup weights, and frozen BatchNorm statistics (collapses to ~14.5).

## Team

We worked on the project together and jointly conceived TDWA; each member led one part
(details in the report).

- **Harshal Muthiyan**: training system, SogCLR baseline and loss comparison; TDWA
  averaging code.
- **Manikanta Naga Pavan Sai Preetam Jonnakuti**: experimental study on HPRC and its
  findings; every TDWA blend run; rounds 5-10, data seeds, greedy and per-encoder soups,
  final model.
- **Surya Venkata Naga Sai Vignesh Guturu**: temperature warm start, best single model;
  TDWA formulation.

## Layout

| Path | Contents |
|---|---|
| `train.py`, `eval.py` | training (resumable) and evaluation |
| `clipx/` | model, losses, optimizers, data, metrics |
| `slurm/` | HPRC setup and job scripts; paths and modules are in `slurm/env.sh` |
| `configs/experiments.txt` | the list of runs |
| `scripts/` | data download, weight prefetch, result tables, weight averaging: `soup.py` (TDWA), `greedy_soup.py`, `module_soup.py` (per-encoder greedy soup, final model), `model_stock.py`, `learned_soup.py`, `wise_blend.py` |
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
bash slurm/submit.sh round5                              # runs for averaging: other data orders, gamma schedule
bash slurm/submit.sh round5b                             # more round-5 runs
bash slurm/submit.sh round5x                             # optional: gamma floor, image encoder lr, CyCLIP
bash slurm/submit.sh round6                              # more data orders, faster temperature step, AdamW slowed backbone
bash slurm/submit.sh round7                              # gamma floor 0.5, temperature step 4e-4 / 5e-4, replicas
bash slurm/submit.sh round8                              # EMA of the weights
bash slurm/submit.sh round9                              # CyCLIP + temperature step, learning rates, augmentation
bash slurm/submit.sh round10                             # CyCLIP replicas (ds 65-68), frozen BatchNorm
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
[Final model](#final-model-best_module_soup_v6pt)); check any checkpoint with `eval.slurm` before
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
   (see the [report](report/report.pdf)), and evaluate the result.
9. **Step-size run**: `isogclr_sgd_etatau3e-4`, which tests whether iSogCLR's
   temperatures are limited by their step size.
10. **round5**: runs that share the starting weights (`--seed 42`) but see the data in a
   different order (`--data_seed`), to be averaged; two of them use FastCLIP's gamma
   schedule. How to merge and evaluate them is in
   [README_HPRC.md](README_HPRC.md#round-5-independent-runs-for-averaging).
11. **rounds 6-10**: the improved recipe (gamma schedule to 0.4, temperature step 4e-4,
   CyCLIP with lambda 0.01), more data orders, EMA and frozen-BatchNorm tests; then the
   greedy soups (`scripts/greedy_soup.py`) and the per-encoder greedy soup
   (`scripts/module_soup.py`) that gives the final model.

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
