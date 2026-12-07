# Running the experiments on HPRC

All training and evaluation for this project runs on **FASTER** (TAMU HPRC). This
guide says which runs exist, how long they take, and how to submit, watch and
collect them. For what the code does, see [README.md](README.md).

## At a glance

| | |
|---|---|
| Runs in total | 41: the 40 in `configs/experiments.txt`, plus `isogclr_sgd_etatau3e-4` submitted by hand (see below) |
| Finished | All 41 (rounds 1 to 4 and the step-size run). Results in `results_table.md` and `results_table_full.md` |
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

## 6. The final model and the step-size run

The submitted model is **`best_soup.pt`**, a temperature-diverse weight average (TDWA)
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
[README](README.md#final-model-best_souppt) for what TDWA is and how to load the file.

After the final model was fixed, one more run tested a three times larger
temperature step. It is not in `configs/experiments.txt`; it was submitted by hand:

```bash
sbatch --job-name=isogclr_sgd_etatau3e-4 slurm/train.slurm isogclr_sgd_etatau3e-4 --loss isogclr --rho 2.0 --optimizer sgd --lr 5e-2 --eta_tau 3e-4
```

It reached 19.85 with final temperatures 0.033 / 0.032, a tie with the final model.
It is reported in the paper as an experiment, not submitted.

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
