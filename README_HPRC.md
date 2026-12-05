# Running the experiments on HPRC

All training and evaluation for this project runs on **Grace** (TAMU HPRC). This
guide says which runs exist, how long they take, and how to submit, watch and
collect them. For what the code does, see [README.md](README.md).

## At a glance

| | |
|---|---|
| Runs in total | 33, one per line in `configs/experiments.txt` |
| Finished | 29 (rounds 1 and 2). Results in `results_table.md` and `results_table_full.md` |
| Still to run | 4: group `round3` |
| One run | 30 epochs of about 781 steps (100k pairs, batch 128), validation every 5 epochs |
| Resources per run | 1 A100 GPU, 24 CPU cores, 180 GB memory |
| Time limit per job | 4 hours. A run that is cut off continues where it stopped when resubmitted |

| Round | Group | Runs | Status |
|---|---|---|---|
| 1 | `core` | 6: loss functions | Finished |
| 1 | `optim` | 4: more optimizers | Finished |
| 1 | `ablation` | 8: hyperparameters and ideas | Finished |
| 2 | `followup` | 5: Adam fix, fixed tau 0.025 / 0.03 / 0.05, `isogclr_slowbackbone` | Finished |
| 2 | `seeds` | 2: second seed of the baseline and of `isogclr` | Finished |
| 2 | `tuning` | 4: Lion and SGD learning rates | Finished |
| 3 | `round3` | 4: final-model candidates, Lion at a lower learning rate | **To run** |

Submit everything from **one HPRC account**. Each account has its own
`$SCRATCH/clip_project/runs`, and the results script only reads one of them.

## How long it takes

| Job | Most it can take | Notes |
|---|---|---|
| One training run | 4 h | Includes copying the data to the GPU node and the 6 evaluations |
| The 4 round-3 runs, all at once | about 4 h plus queue wait | Needs 4 free GPUs; the queue and account limits decide how many start together |
| The 4 round-3 runs, one after another | 16 h | Worst case |
| GPU hours for round 3 | 16 | Check the SU balance with `myproject` before submitting |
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
  `SBATCH_OPTS="--time=06:00:00" bash slurm/submit.sh round3`.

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

## 2. Submit round 3

Preview the commands first; nothing is submitted:

```bash
DRY_RUN=1 bash slurm/submit.sh round3
```

Then submit all four:

```bash
bash slurm/submit.sh round3
```

If SUs are short, submit only the first two, which matter most for the final model:

```bash
sbatch --job-name=isogclr_sgd_lr5e-2 slurm/train.slurm isogclr_sgd_lr5e-2 --loss isogclr --rho 2.0 --optimizer sgd --lr 5e-2
sbatch --job-name=isogclr_slowbackbone_seed1 slurm/train.slurm isogclr_slowbackbone_seed1 --loss isogclr --rho 2.0 --lr 5e-4 --backbone_lr_mult 0.2 --seed 1
```

| Run | What it is | Why |
|---|---|---|
| `isogclr_sgd_lr5e-2` | iSogCLR trained with SGD at lr 5e-2 | Combines the two best runs so far: `isogclr_slowbackbone` (18.86) and `sogclr_sgd_lr5e-2` (18.82) |
| `isogclr_slowbackbone_seed1` | The current best, with seed 1 | Checks that 18.86 holds before it is submitted. A second seed has moved the average by 0.1–0.2 so far |
| `sogclr_sgd_lr1e-1` | SogCLR with SGD at lr 1e-1 | SGD improved at every learning rate tried: 15.05 (1e-2), 17.11 (2e-2), 18.82 (5e-2) |
| `sogclr_lion_lr1e-5` | SogCLR with Lion at lr 1e-5 | Lion got worse as its learning rate went up: 15.99 (2e-5), 10.29 (5e-5), 0.05 (1e-4) |

`sogclr_sgd_lr1e-1` may diverge, in which case its log stops with `non-finite
loss`. That is a result, not a bug: it marks the upper end of SGD's learning rate.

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

## 6. Pick and check the final model

The final model is `best.pt` of the run with the highest **Average**. The current
candidate is `isogclr_slowbackbone` (18.86). Switch only if a round-3 run beats it
by more than about 0.3; smaller gaps are within seed-to-seed noise. Before
submitting it, evaluate it on its own. The first command should reproduce the
numbers in its `log.jsonl`; the second shows how much ImageNet changes with CLIP
normalisation, since the graders may preprocess differently:

```bash
sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run>/best.pt
sbatch slurm/eval.slurm $SCRATCH/clip_project/runs/<run>/best.pt --zs_norm clip
```

Results are in `logs/clip-eval.<jobid>.out`. If the final model is a run without
a second seed, add a `--seed 1` line for it to `configs/experiments.txt` and submit it.

## Where things are

| Path | Contents |
|---|---|
| `$SCRATCH/clip_project/code` | This repository. Job logs go to `logs/` here |
| `$SCRATCH/clip_project/archives` | Course data. Each job unpacks it onto the GPU node's local disk |
| `$SCRATCH/clip_project/runs/<run>` | `config.json` (arguments), `log.jsonl` (one line per epoch), `best.pt` (best validation weights: the file to submit), `final.pt` (after epoch 30), `last.pt` (resume state, deleted when the run ends) |

## Rules

- Keep batch size 128 and 30 epochs. `--epochs`, `--batch_size` and `--limit_*`
  are for debugging only, and `collect_results.py` hides runs that use them.
- Train only on the provided CC3M subset. The COCO and ImageNet validation sets
  are for choosing models only.
