# Running the experiments on HPRC

All training and evaluation for this project runs on **FASTER** (TAMU HPRC). This
guide says which runs exist, how long they take, and how to submit, watch and
collect them. For what the code does, see [README.md](README.md).

## At a glance

| | |
|---|---|
| Runs in total | 90: rounds 1-4 and the step-size run (41), then rounds 5-10 (49), all in `configs/experiments.txt` except the step-size run |
| Finished | All 90. Rounds 1-4 in `results_table.md`; rounds 5-10 in `results/round5.md` and the report |
| Still to run | None |
| One run | 30 epochs of about 781 steps (100k pairs, batch 128), validation every 5 epochs |
| Resources per run | 1 GPU (A100 for most runs, A40 for a few), 24 CPU cores, 180 GB memory |
| Time limit per job | 4 hours. A run that is cut off continues where it stopped when resubmitted |

| Round | Group | Runs | Status |
|---|---|---|---|
| 1 | `core` | 6: loss functions | Finished |
| 1 | `optim` | 4: more optimizers | Finished |
| 1 | `ablation` | 8: hyperparameters and ideas | Finished |
| 2 | `followup` | 5: Adam fix, fixed tau 0.025 / 0.03 / 0.05, `isogclr_slowbackbone` | Finished |
| 2 | `seeds` | 2: second seed of the baseline and of `isogclr` | Finished |
| 2 | `tuning` | 4: Lion and SGD learning rates | Finished |
| 3 | `round3` | 4: final-model candidates, Lion at a lower learning rate | Finished |
| 4 | `round4` | 7: changes on top of the best model `isogclr_sgd_lr5e-2`, its second seed, checks of our warm-start idea, Lion's peak | Finished |
| 5 | `round5` | 4: the best single run with two other data orders, and two more with FastCLIP's gamma schedule | To run |
| 5 | `round5x` | 3, optional: gamma floor 0.4, image encoder slowed alone, CyCLIP | To run if GPUs are free |

Submit everything from **one HPRC account**. Each account has its own
`$SCRATCH/clip_project/runs`, and the results script only reads one of them.

## How long it takes

| Job | Most it can take | Notes |
|---|---|---|
| One training run | 4 h | Includes copying the data to the GPU node and the 6 evaluations |
| The 7 round-4 runs | about 2–4 h | Round 3's 4 runs finished in about 2 h, all at once. If only 4 GPUs run at a time, round 4 takes two waves |
| The 7 round-4 runs, one after another | 28 h | Worst case, if every run hits the limit |
| GPU hours for round 4 | about 14 (28 at most) | Check the SU balance with `myproject` before submitting |
| Evaluating one checkpoint | 1 h | `slurm/eval.slurm` |
| Smoke test | 1 h | Only after a fresh setup or a code change |

These are the job time limits, so they are upper bounds. In practice, round 2
(11 runs) took about 11 hours from the code commit to the results commit, queue
wait included. Two ways to get exact numbers:

- **From earlier runs.** `Elapsed` is the wall time of each job; `TIMEOUT` in
  `State` means that job hit the limit and the run needed resubmitting.

  ```bash
  sacct -X -S 2026-11-30 --format=JobName%24,Elapsed,State
  ```

- **From a running job.** Its log prints `s/step` every 50 steps.
  `s/step × 781 × 30 ÷ 3600` is the training time in hours; the data copy and
  six evaluations add some minutes on top. If that comes out above 4 hours, ask
  for more time when submitting:
  `SBATCH_OPTS="--time=06:00:00" bash slurm/submit.sh round4`.

## 0. One-time setup (skip if already done on your account)

```bash
mkdir -p $SCRATCH/clip_project && cd $SCRATCH/clip_project
git clone https://github.com/sai0215/Mavel.git code   # needs access to the repository
cd code
bash slurm/setup_env.sh          # Python environment, packages, tests, pretrained weights
bash scripts/download_data.sh    # about 10.6 GB of course data into $SCRATCH/clip_project/archives
sbatch slurm/smoke.slurm         # short end-to-end test on a GPU; check logs/clip-smoke.<jobid>.out
```

## 1. Get the latest code

```bash
cd $SCRATCH/clip_project/code
git pull
```

## 2. Submit round 4

Preview the commands first; nothing is submitted:

```bash
DRY_RUN=1 bash slurm/submit.sh round4
```

Then submit all seven:

```bash
bash slurm/submit.sh round4
```

If SUs are short, submit the four that matter most, in this order:

```bash
sbatch --job-name=isogclr_sgd_dlr slurm/train.slurm isogclr_sgd_dlr --loss isogclr --rho 2.0 --optimizer sgd --lr 1.25e-1 --backbone_lr_mult 0.2
sbatch --job-name=isogclr_sgd_tauwarm slurm/train.slurm isogclr_sgd_tauwarm --loss isogclr --rho 2.0 --optimizer sgd --lr 5e-2 --tau 0.02
sbatch --job-name=isogclr_sgd_lr5e-2_seed1 slurm/train.slurm isogclr_sgd_lr5e-2_seed1 --loss isogclr --rho 2.0 --optimizer sgd --lr 5e-2 --seed 1
sbatch --job-name=isogclr_tauwarm slurm/train.slurm isogclr_tauwarm --loss isogclr --rho 2.0 --tau 0.025
```

The starting point is the best model so far, `isogclr_sgd_lr5e-2` (19.68: iSogCLR
trained with SGD at lr 5e-2). The **temperature warm start** is our own idea:
iSogCLR updates each sample's temperature only when that sample is in the batch,
30 times over training, so the temperatures climb slowly from 0.01. Our results
show that a temperature of 0.02–0.03 is what helps, so the warm start begins there.

| Run | What it is | Why |
|---|---|---|
| `isogclr_sgd_dlr` | Best model + discriminative learning rates: heads 1.25e-1, encoders 2.5e-2 | Our slower-encoders, faster-heads change added 0.8 with AdamW on SogCLR and 1.3 on iSogCLR. Same multipliers as with AdamW: heads 2.5x the base lr, encoders 0.5x |
| `isogclr_sgd_tauwarm` | Best model + warm start: temperatures start at 0.02, where its run ended | Tests the warm start on the best model |
| `isogclr_sgd_dlr_tauwarm` | Best model + both changes | The candidate for the highest score |
| `isogclr_sgd_lr5e-2_seed1` | Best model, seed 1 | It is the only top model with a single seed. Shows 19.68 is not luck |
| `isogclr_tauwarm` | iSogCLR with AdamW + warm start at 0.025, where that run ended | Does the warm start work with a second optimizer? |
| `sogclr_sgd_tau0.02` | SogCLR with SGD at a fixed temperature of 0.02 | With AdamW, a fixed higher temperature recovered most of iSogCLR's gain. Does that hold with SGD? |
| `sogclr_lion_lr5e-6` | SogCLR with Lion at lr 5e-6 | Lion was still improving as its lr fell (16.56 at 1e-5). Finds its peak |

The two `dlr` runs train the heads at 1.25e-1. If a log stops with `non-finite
loss`, the learning rate is too high. That is a result, not a bug: report it as
diverged.

Every earlier group has finished. Its runs, and the reason for each, are
commented in `configs/experiments.txt`.

## 3. Watch the jobs

```bash
squeue --me                                                  # PD = waiting, R = running
tail -f logs/<run_name>.<jobid>.out                          # live log
tail -1 $SCRATCH/clip_project/runs/<run_name>/log.jsonl      # last finished epoch
scancel <jobid>                                              # stop a job
```

A healthy run prints a line every 50 steps with the loss, learning rate and
`s/step`, and a JSON line at the end of every epoch. At epochs 5, 10, …, 30 that
line also has `txt_r1`, `img_r1`, `zeroshot_top1` and `average`. The last line is
`done. best validation average: …`.

## 4. When something goes wrong

| What you see | Cause | What to do |
|---|---|---|
| `State` is `TIMEOUT`, or the log ends with `DUE TO TIME LIMIT` | Hit the 4-hour limit | Resubmit that run (below); it continues from the last finished epoch |
| `already finished` | The run has `final.pt` | Nothing |
| `was started with different settings` | Arguments differ from the run's first launch | Use the exact line from `configs/experiments.txt`, or a new run name |
| `non-finite loss` | Training diverged, e.g. learning rate too high | Don't resubmit, it will most likely diverge again. Report it as diverged |
| CUDA out of memory, node failure | | Resubmit |

To resubmit one run, use its line from `configs/experiments.txt`:

```bash
sbatch --job-name=sogclr_lion_lr1e-5 slurm/train.slurm sogclr_lion_lr1e-5 --loss sogclr --optimizer lion --lr 1e-5
```

Don't rerun `submit.sh <group>` while any job of that group is still queued or
running: two jobs would write to the same run directory. Once all of the group's
jobs have ended it is safe. Finished runs exit at once and the rest continue.

## 5. Collect the results

```bash
source slurm/env.sh && activate_env
python scripts/collect_results.py $SCRATCH/clip_project/runs          > results_table.md
python scripts/collect_results.py $SCRATCH/clip_project/runs --latex  > results_table.tex
python scripts/collect_results.py $SCRATCH/clip_project/runs --full   > results_table_full.md
```

Runs still in progress appear with their best epoch so far, so check that every
row of **Best / done** ends in `/ 30` before the table goes into the report. Then
commit and push the tables, or copy them to your laptop.

## 6. TDWA and the step-size run

The submitted model is now `best_module_soup_v6.pt` (20.85; see
[Rounds 6-10 and the final model](#rounds-6-10-and-the-final-model)). The earlier final
model, kept as `best_soup.pt`, is a temperature-diverse weight average (TDWA)
of three runs' `best.pt`, ⅓ each: `isogclr_sgd_lr5e-2` (19.68), `isogclr_sgd_tauwarm`
(19.63) and `sogclr_sgd_tau0.02` (19.58). It scores **19.85**. Build and check it:

```bash
R=$SCRATCH/clip_project/runs
python scripts/soup.py best_soup.pt \
  $R/isogclr_sgd_lr5e-2/best.pt:1 $R/isogclr_sgd_tauwarm/best.pt:1 $R/sogclr_sgd_tau0.02/best.pt:1
sha256sum best_soup.pt      # 45e034c2471285504bb23cad46e348630063971e22a3a3edcc779958e53cc36c
sbatch slurm/eval.slurm best_soup.pt
```

The evaluation should print an average of 19.85; it did, twice. See the
[README](README.md#final-model-best_module_soup_v6pt) for what TDWA is and how to load the file.

After TDWA was fixed, one more run tested a three times larger
temperature step. It is not in `configs/experiments.txt`; it was submitted by hand:

```bash
sbatch --job-name=isogclr_sgd_etatau3e-4 slurm/train.slurm isogclr_sgd_etatau3e-4 --loss isogclr --rho 2.0 --optimizer sgd --lr 5e-2 --eta_tau 3e-4
```

It reached 19.85 with final temperatures 0.033 / 0.032, a tie with TDWA.

To evaluate any single run on its own, or with CLIP normalisation for ImageNet:

```bash
sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run>/best.pt
sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run>/best.pt --zs_norm clip
```

Results are in `logs/clip-eval.<jobid>.out`.

For the report, also print how the learned temperatures moved during training.
This shows how slowly they climb, which is the reason for the warm start. Send
the output along with the tables:

```bash
for r in isogclr isogclr_tauwarm isogclr_sgd_lr5e-2 isogclr_sgd_tauwarm isogclr_sgd_dlr isogclr_sgd_dlr_tauwarm; do
  echo "== $r"
  python -c "import json,sys; [print(d['epoch'], round(d['tau_img'],4), round(d['tau_txt'],4)) for d in map(json.loads, open(sys.argv[1]))]" \
    $SCRATCH/clip_project/runs/$r/log.jsonl
done
```

## Round 5: independent runs for averaging

**Why.** In rounds 1 to 4, `--seed` set both the starting weights of the projection heads
and the data order, so every seed-42 run saw the same batches with the same
augmentations. Averaging such runs gains little (our three-run average: +0.17). Model
soups, DiWA and Model Stock all average runs that share their starting weights but are
otherwise independent. `--data_seed` gives that: `--seed` stays 42, so the heads start
from the same weights as every earlier run, and only the batch order, augmentation and
dropout change. Two of the four runs also use FastCLIP's schedule for SogCLR's gamma
(1 down to 0.2 over the first 15 epochs).

**Rules.** Every run is still 30 epochs at batch size 128 on the provided CC3M subset
only, with the same model and the same evaluation. The merges below use nothing but
checkpoints of our own runs and the weights those runs started from (the pretrained
encoders the course prescribes and the seed-42 heads). The instructor approved
submitting an averaged model; say in the report which checkpoints went into it and that
the ingredients were chosen on the validation sets. We deliberately do **not** recompute
BatchNorm statistics after averaging: that would be one more pass over the training
images after the 30 epochs, so ask the instructor before adding it.

### Submit

From a login shell that does **not** have the environment active:

```bash
cd $SCRATCH/clip_project/code && git pull
DRY_RUN=1 bash slurm/submit.sh round5
SBATCH_OPTS="--cpus-per-task=16 --mem=64G --time=03:00:00" bash slurm/submit.sh round5
# if A100s are busy:
# SBATCH_OPTS="--cpus-per-task=16 --mem=64G --gres=gpu:a40:1 --time=05:00:00" bash slurm/submit.sh round5
# only if more GPUs are free:
# SBATCH_OPTS="..." bash slurm/submit.sh round5x
```

Within the first two minutes each log (`logs/<run>.<jobid>.out`) must show a line like

```
seed=42 (initial weights), data_seed=1 (batch order, augmentation), gamma=0.8, cyclip_lambda=0.0, learning rates=[0.05]
```

with `data_seed` 1 to 4, and `gamma=cosine 1 -> 0.2 over 15 epochs` for the two `gcos`
runs. Each also prints `saved the initial weights to .../init.pt` (the file is the same
in all four; the commands below use the one of `r5_plain_ds1`). These runs
evaluate only after epoch 30 (`--eval_every 30`), which saves about 40 minutes each.

### Merge and evaluate

Building a merge needs no GPU. Run these on the login node in a shell **with** the
environment (`source slurm/env.sh && activate_env`):

```bash
R=$SCRATCH/clip_project/runs
M=$SCRATCH/clip_project/merges && mkdir -p $M

# uniform soup of the four new runs
python scripts/soup.py $M/soup_r5.pt $R/r5_plain_ds1/best.pt $R/r5_plain_ds2/best.pt $R/r5_gcos_ds3/best.pt $R/r5_gcos_ds4/best.pt

# Model Stock: the average, pulled back towards the starting weights where runs disagree
python scripts/model_stock.py $M/stock_plain.pt --init $R/r5_plain_ds1/init.pt $R/r5_plain_ds1/best.pt $R/r5_plain_ds2/best.pt
python scripts/model_stock.py $M/stock_r5.pt --init $R/r5_plain_ds1/init.pt $R/r5_plain_ds1/best.pt $R/r5_plain_ds2/best.pt $R/r5_gcos_ds3/best.pt $R/r5_gcos_ds4/best.pt
```

`model_stock.py` prints `cos`, how similar the runs' changes from the starting weights
are. Near 1 means the runs are nearly the same and averaging gains little; clearly
lower means they are independent, which is what a soup needs. To see how similar the
old same-data-order runs are, run it on two of them and compare the `cos` column:

```bash
python scripts/model_stock.py $M/stock_old.pt --init $R/r5_plain_ds1/init.pt $R/isogclr_sgd_lr5e-2/best.pt $R/isogclr_sgd_tauwarm/best.pt
```

Evaluating needs a GPU. Submit from a shell **without** the environment. Several
checkpoints in one job share the unpacked data:

```bash
OPTS="--cpus-per-task=16 --mem=64G --time=01:30:00"   # add --gres=gpu:a40:1 if A100s are busy
sbatch $OPTS --job-name=eval_r5 slurm/gpu_job.slurm eval.py --checkpoint $M/soup_r5.pt $M/stock_plain.pt $M/stock_r5.pt --workers 16

# greedy soup over the new runs and the four best old ones: one evaluation per checkpoint
sbatch $OPTS --time=03:00:00 --job-name=greedy_r5 slurm/gpu_job.slurm scripts/greedy_soup.py $M/greedy_r5.pt \
    $R/r5_plain_ds1/best.pt $R/r5_plain_ds2/best.pt $R/r5_gcos_ds3/best.pt $R/r5_gcos_ds4/best.pt \
    $R/isogclr_sgd_etatau3e-4/best.pt $R/isogclr_sgd_lr5e-2/best.pt $R/isogclr_sgd_tauwarm/best.pt $R/sogclr_sgd_tau0.02/best.pt \
    --workers 16
```

The greedy soup tries the checkpoints from best to worst and keeps one only if the
average does not get worse, so it never ends below the best single checkpoint on the
validation sets. Its log prints one JSON line per checkpoint tried, and `greedy_r5.pt`
always holds the best soup found so far. Only pass checkpoints of runs with `--seed 42`:
the two `_seed1` runs start from different heads and cannot be averaged with the rest.

Submit whichever file has the highest validation average, if it beats `best_soup.pt`
(19.85). Fingerprint it (`sha256sum`) and back it up before the deadline.

## Rounds 6-10 and the final model

All finished. These runs used Grace (A100s), which shares `/scratch` with FASTER.
`train.py` already contains the EMA (`--ema`, `--ema_start_epoch`), CyCLIP
(`--cyclip_lambda`) and frozen-BatchNorm (`--freeze_bn`, `--freeze_stages`) options;
`scripts/patch_ema.py` and `scripts/patch_freeze.py` are the patches that added them
and do not need to be run again.

```bash
SBATCH_OPTS='--time=03:00:00 --gres=gpu:a100:1' bash slurm/submit.sh round10   # likewise round6 ... round9
```

| Round | What | Best |
|---|---|---|
| round6 | more data orders with gamma 1 → 0.4; temperature step 5e-4; AdamW with slowed backbone; no weight decay | 20.15 |
| round7 | gamma floor 0.5; temperature step 4e-4 / 5e-4; replicas | 20.10 |
| round8 | EMA of the weights (decay 0.9998 / 0.9999) | 20.21 (live weights) |
| round9 | CyCLIP + temperature step; learning rates 4e-2 / 6e-2; crop-and-flip augmentation; gamma floor 0.3 | 20.54 |
| round10 | CyCLIP + step 4e-4 replicas; frozen BatchNorm (collapses to ~14.5) | 20.65 |

Soups (scores and ingredients are stored in each file under `merges/`):

```bash
M=$SCRATCH/clip_project/merges; R=$SCRATCH/clip_project/runs
sbatch slurm/gpu_job.slurm scripts/greedy_soup.py $M/greedy_v5.pt <candidate best.pt files> --workers 16   # 20.78
sbatch slurm/gpu_job.slurm scripts/module_soup.py $M/module_v6.pt $M/greedy_v5.pt <new runs> --workers 16  # 20.85
sbatch slurm/gpu_job.slurm eval.py --checkpoint $SCRATCH/clip_project/final_model/best_module_soup_v6.pt --workers 16
```

`final_model/` (read-only, with `SHA256SUMS`) holds `best.pt`, `best_soup.pt`,
`best_greedy_soup*.pt` and the submitted `best_module_soup_v6.pt`; a copy is in
`~/clip_final_model/` on Grace.

## Where things are

| Path | Contents |
|---|---|
| `$SCRATCH/clip_project/code` | This repository. Job logs go to `logs/` here |
| `$SCRATCH/clip_project/archives` | Course data. Each job unpacks it onto the GPU node's local disk |
| `$SCRATCH/clip_project/runs/<run>` | `config.json` (arguments), `log.jsonl` (one line per epoch), `best.pt` (best validation weights; three of them are averaged into the submitted `best_soup.pt`), `final.pt` (after epoch 30), `last.pt` (resume state, deleted when the run ends) |

## Rules

- Keep batch size 128 and 30 epochs. `--epochs`, `--batch_size` and `--limit_*`
  are for debugging only, and `collect_results.py` hides runs that use them.
- Train only on the provided CC3M subset. The COCO and ImageNet validation sets
  are for choosing models only.
