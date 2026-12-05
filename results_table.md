| Run | Loss | Optimizer | Best / done | COCO I2T R@1 | COCO T2I R@1 | ImageNet Top-1 | Average |
|---|---|---|---|---|---|---|---|
| isogclr | isogclr | adamw | 30 / 30 | 14.36 | 10.62 | 28.65 | 17.88 |
| isogclr_rho1 | isogclr | adamw | 30 / 30 | 14.44 | 10.64 | 28.49 | 17.86 |
| sogclr_slowbackbone | sogclr | adamw | 30 / 30 | 14.46 | 11.02 | 27.91 | 17.80 |
| isogclr_rho3.5 | isogclr | adamw | 30 / 30 | 14.06 | 10.72 | 28.42 | 17.73 |
| sogclr_tau0.02 | sogclr | adamw | 25 / 30 | 13.76 | 10.70 | 28.22 | 17.56 |
| sogclr_gamma0.9 | sogclr | adamw | 30 / 30 | 14.40 | 10.98 | 26.89 | 17.42 |
| sogclr_sgd | sogclr | sgd | 30 / 30 | 15.66 | 9.96 | 25.72 | 17.11 |
| sogclr_radam | sogclr | radam | 30 / 30 | 14.60 | 10.62 | 26.01 | 17.08 |
| sogclr_basicaug | sogclr | adamw | 30 / 30 | 13.92 | 10.66 | 26.53 | 17.03 |
| sogclr_adamw | sogclr | adamw | 30 / 30 | 13.86 | 10.85 | 26.38 | 17.03 |
| sogclr_tauanneal | sogclr | adamw | 20 / 30 | 13.74 | 10.19 | 26.77 | 16.90 |
| sogclr_gamma0.6 | sogclr | adamw | 30 / 30 | 14.36 | 10.44 | 25.25 | 16.68 |
| sogclr_lion | sogclr | lion | 30 / 30 | 13.26 | 9.98 | 24.74 | 15.99 |
| clip_learnable | clip | adamw | 30 / 30 | 12.30 | 9.32 | 22.74 | 14.79 |
| dcl | dcl | adamw | 5 / 30 | 11.82 | 7.74 | 24.24 | 14.60 |
| siglip | siglip | adamw | 20 / 30 | 11.98 | 8.62 | 22.47 | 14.36 |
| clip_fixed | clip | adamw | 30 / 30 | 11.56 | 9.23 | 21.61 | 14.13 |
| sogclr_adam | sogclr | adam | 30 / 30 | 0.30 | 0.29 | 0.55 | 0.38 |
