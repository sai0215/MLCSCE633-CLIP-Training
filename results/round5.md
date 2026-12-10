# Round 5 results and the greedy soup (Dec 7, 2026)

Validation scores (MSCOCO I2T R@1, T2I R@1, ImageNet zero-shot top-1, average), epoch 30.
Trained on Grace (A100) except r_bb005 (FASTER, A100). Checkpoints: `$SCRATCH/clip_project/runs/<run>/best.pt`.

## New single runs

| Run | Optimizer | I2T | T2I | IN | Avg | Final tau |
|---|---|---|---|---|---|---|
| r5_gcos04_ds5 | SGD | 18.29 | 12.35 | 29.92 | **20.19** | 0.031 |
| r_bb005 | AdamW | 16.82 | 11.69 | 31.42 | 19.97 | 0.036 |
| r5_gcos_ds3 | SGD | 18.99 | 12.03 | 28.80 | 19.94 | 0.031 |
| r5_gcos_ds4 | SGD | 18.87 | 12.09 | 28.64 | 19.87 | 0.031 |
| r5_cyclip_ds7 | SGD | 17.39 | 11.51 | 30.55 | 19.82 | 0.034 |
| r5_plain_ds2 | SGD | 17.23 | 11.91 | 29.90 | 19.68 | 0.034 |
| r5_plain_ds1 | SGD | 17.31 | 11.81 | 29.89 | 19.67 | 0.035 |
| r_bb01 | AdamW | 15.83 | 11.62 | 31.17 | 19.54 | 0.038 |
| r_sgd3e2 | SGD | 17.37 | 11.37 | 29.26 | 19.33 | 0.031 |
| r5_vis02_ds6 | SGD | 17.18 | 10.70 | 29.24 | 19.04 | 0.034 |
| r_bb02 | AdamW | 15.19 | 10.90 | 30.45 | 18.85 | 0.041 |

Previous best single run: isogclr_sgd_etatau3e-4 19.85. Previous submitted soup (best_soup.pt): 19.85.

## Merges

| Merge | Ingredients | I2T | T2I | IN | Avg |
|---|---|---|---|---|---|
| **greedy_all** (submitted as best_greedy_soup.pt) | uniform: r5_gcos04_ds5, r5_gcos_ds3, isogclr_sgd_etatau3e-4, r5_cyclip_ds7, r5_plain_ds2, isogclr_sgd_lr5e-2 | 18.48 | 12.49 | 30.45 | **20.47** |
| soup_gcos | uniform: r5_gcos04_ds5, r5_gcos_ds3, r5_gcos_ds4 | 18.76 | 12.56 | 29.59 | 20.30 |
| soup_r5 | uniform: the 7 r5_* runs | | | 29.73 | 19.79 |
| stock_r5 | Model Stock of the 7 r5_* runs | 17.74 | 11.81 | 29.74 | 19.77 |

## Greedy soup trace (scripts/greedy_soup.py, job greedy.20854162)

| Step | Candidate | Kept | Size | I2T | T2I | IN | Avg |
|---|---|---|---|---|---|---|---|
| 0 | r5_gcos04_ds5 | start | 1 | 18.30 | 12.36 | 29.93 | 20.19 |
| 1 | r_bb005 (AdamW) | no | 1 | 15.24 | 10.68 | 28.97 | 18.30 |
| 2 | r5_gcos_ds3 | yes | 2 | 18.58 | 12.60 | 29.73 | 20.30 |
| 3 | r5_gcos_ds4 | no | 2 | 18.76 | 12.56 | 29.59 | 20.30 |
| 4 | isogclr_sgd_etatau3e-4 | yes | 3 | 18.40 | 12.50 | 30.09 | 20.33 |
| 5 | r5_cyclip_ds7 | yes | 4 | 18.18 | 12.60 | 30.34 | 20.37 |
| 6 | r5_plain_ds2 | yes | 5 | 18.20 | 12.52 | 30.43 | 20.38 |
| 7 | isogclr_sgd_lr5e-2 | yes | 6 | 18.48 | 12.49 | 30.45 | 20.47 |
| 8 | r5_plain_ds1 | no | 6 | 18.26 | 12.40 | 30.35 | 20.34 |
| 9 | isogclr_sgd_tauwarm | no | 6 | 18.20 | 12.48 | 30.41 | 20.36 |
| 10 | sogclr_sgd_tau0.02 | no | 6 | 18.22 | 12.43 | 30.36 | 20.34 |

## Findings

- FastCLIP's cosine gamma schedule helps: the three gcos runs (19.87-20.19) beat the plain runs with new data orders (19.67-19.68), mostly on retrieval.
- AdamW with a very slow backbone gives the best ImageNet (31.42 at backbone x0.05; it rises as the backbone slows), at a cost in retrieval.
- AdamW and SGD runs cannot be averaged: adding r_bb005 to the SGD soup drops it to 18.30.
- Model Stock: cosine between runs' changes from init is 1.000 / 0.999 for the encoders and 0.82-0.84 for the projection heads, so t is about 1 and Model Stock equals the plain average. The encoder cosines come from coupled weight decay: with wd 1e-4 and momentum 0.9 the SGD recipe shrinks the weights to about 0.56x their starting norm, so every run's change is about -0.44 w0. In a ResNet with BatchNorm after every conv this rescaling does not change the output (its effect is a higher effective learning rate), and the cosine says nothing about how independent the runs are.
- Mixing temperature levels (A at tau 0.020, E at 0.033) raises ImageNet in the soup while keeping retrieval.
- Ingredients were chosen on the validation sets, so 20.47 is an optimistic estimate of the test score.

## Model files (not in git)

`$SCRATCH/clip_project/final_model/` (read-only) and `~/clip_final_model/` on Grace. Verify with `sha256sum -c SHA256SUMS`.

```
814fb8f8f2307966378a7968aec1800a002ea46eedd47686677cd6f1153946b3  best.pt
45e034c2471285504bb23cad46e348630063971e22a3a3edcc779958e53cc36c  best_soup.pt
ed773d067452d09bae0a0e05ced2f59ed0e32245d3ca8508fb7ec9eb398c41f0  best_greedy_soup.pt
```
