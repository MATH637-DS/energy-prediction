# Feature and model analysis

Data through 2026-12-01 21:45 UTC. 5 expanding-window folds of 2 days. d_mae = MAE change vs the full Ridge model on the same fold (negative = better); folds_better counts folds (of 50 per horizon pooled) where the variant beat full.

## ablation (mean over buildings)

| variant | horizon | mae_kw | d_mae | folds_better | folds |
|---|---|---|---|---|---|
| schedule only | 6 | 23.76 | 14.14 | 0 | 25 |
| schedule only | 24 | 23.87 | 13.05 | 0 | 25 |
| + temperature (1 slope) | 6 | 9.81 | 0.18 | 10 | 25 |
| + temperature (1 slope) | 24 | 10.8 | -0.03 | 14 | 25 |
| + per-block slopes | 6 | 9.87 | 0.24 | 9 | 25 |
| + per-block slopes | 24 | 10.72 | -0.1 | 14 | 25 |
| full | 6 | 9.63 | 0.0 | 0 | 25 |
| full | 24 | 10.82 | 0.0 | 0 | 25 |

## blocks (mean over buildings)

| variant | horizon | mae_kw | d_mae | folds_better | folds |
|---|---|---|---|---|---|
| 1 slope | 6 | 9.61 | -0.01 | 10 | 25 |
| 1 slope | 24 | 10.82 | 0.0 | 12 | 25 |
| full | 6 | 9.63 | 0.0 | 0 | 25 |
| full | 24 | 10.82 | 0.0 | 0 | 25 |
| 24 hourly slopes | 6 | 9.83 | 0.2 | 10 | 25 |
| 24 hourly slopes | 24 | 11.18 | 0.36 | 9 | 25 |

## models (mean over buildings)

| variant | horizon | mae_kw | d_mae | folds_better | folds |
|---|---|---|---|---|---|
| seasonal naive | 6 | 33.57 | 23.94 | 0 | 25 |
| seasonal naive | 24 | 33.57 | 22.74 | 0 | 25 |
| OLS | 6 | 9.59 | -0.04 | 13 | 25 |
| OLS | 24 | 10.82 | 0.0 | 14 | 25 |
| Lasso | 6 | 9.84 | 0.21 | 9 | 25 |
| Lasso | 24 | 10.91 | 0.09 | 10 | 25 |
| full | 6 | 9.63 | 0.0 | 0 | 25 |
| full | 24 | 10.82 | 0.0 | 0 | 25 |

## Ridge penalties chosen (alpha, grid 1e-2 to 1e4)

| building | horizon | min | median | max |
|---|---|---|---|---|
| classroom | 6 | 0.178 | 0.178 | 0.178 |
| classroom | 24 | 0.178 | 0.316 | 0.316 |
| laboratory | 6 | 17.783 | 17.783 | 17.783 |
| laboratory | 24 | 10.0 | 17.783 | 17.783 |
| library | 6 | 0.1 | 0.1 | 0.1 |
| library | 24 | 0.056 | 0.1 | 0.178 |
| recreation | 6 | 0.056 | 0.1 | 0.1 |
| recreation | 24 | 0.032 | 0.056 | 0.1 |
| residence | 6 | 0.1 | 0.1 | 0.178 |
| residence | 24 | 0.056 | 0.1 | 0.1 |

## Coefficient spread across folds (standardized units)

| building | horizon | OLS | full |
|---|---|---|---|
| classroom | 6 | 0.403 | 0.402 |
| classroom | 24 | 0.373 | 0.351 |
| laboratory | 6 | 0.108 | 0.112 |
| laboratory | 24 | 0.132 | 0.119 |
| library | 6 | 0.358 | 0.357 |
| library | 24 | 0.332 | 0.356 |
| recreation | 6 | 0.38 | 0.39 |
| recreation | 24 | 0.526 | 0.535 |
| residence | 6 | 0.51 | 0.554 |
| residence | 24 | 0.51 | 0.526 |

## Lasso: inputs kept (mean over folds)

| building | horizon | n_nonzero | n_inputs |
|---|---|---|---|
| classroom | 6 | 49.8 | 57.0 |
| classroom | 24 | 50.4 | 57.0 |
| laboratory | 6 | 36.4 | 53.0 |
| laboratory | 24 | 35.6 | 53.0 |
| library | 6 | 54.8 | 59.0 |
| library | 24 | 55.6 | 59.0 |
| recreation | 6 | 55.4 | 59.0 |
| recreation | 24 | 54.8 | 59.0 |
| residence | 6 | 57.2 | 59.0 |
| residence | 24 | 55.0 | 59.0 |
