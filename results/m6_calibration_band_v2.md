# Calibration, part 2: the band and the average, on airfoils none of the networks saw

- commit `33a8aee`
- data `data/processed/m3_dataset_v2.parquet`
- nested predictions `results/m6_nested_oof_v2.parquet`; networks trained at commit `33a8aee`, seed 42, params `{'hidden': [1024, 1024, 1024, 1024, 1024], 'lr': 0.001, 'weight_decay': 0.01, 'batch_size': 1024, 'max_epochs': 500, 'patience': 30}`
- for each fold, 4 networks trained without it (each also without one more fold), scored on it

## Gate

One network's cl MAE on the unseen fold 0.0360 (20 networks, each on its own unseen fold: 0.0332–0.0397); the served networks' committed 0.0337.

## The average against one network

Best and worst: of the 4 networks on each fold, picked after scoring, per target.

| target   |   best network |   typical network |   worst network |   average of 4 |   % vs typical |   % vs worst |
|:---------|---------------:|------------------:|----------------:|---------------:|---------------:|-------------:|
| cl       |       0.03484  |          0.036    |        0.0371   |       0.02964  |         -17.67 |       -20.12 |
| log10_cd |       0.03488  |          0.03578  |        0.03663  |       0.03075  |         -14.07 |       -16.07 |
| cm       |       0.004754 |          0.004911 |        0.005129 |       0.004143 |         -15.65 |       -19.23 |
| cd       |       0.001983 |          0.002044 |        0.002095 |       0.001783 |         -12.79 |       -14.92 |

## Does the spread track the error of the average?

Spread: standard deviation over the 4 networks, ddof=0, as surrogate.py computes it. The page's is over five, which on average reads about 3 % wider for the same disagreement.

| target   |   rank corr, rows |   rank corr, airfoils |   median error / median spread |   error ≤ spread |   error ≤ 2 × spread |   k for 68 % |   k for 95 % |
|:---------|------------------:|----------------------:|-------------------------------:|-----------------:|---------------------:|-------------:|-------------:|
| cl       |            0.4978 |                0.8032 |                         0.8167 |           0.5618 |               0.8053 |        1.364 |        4.442 |
| log10_cd |            0.4474 |                0.7678 |                         1.003  |           0.4922 |               0.751  |        1.632 |        5.411 |
| cm       |            0.5126 |                0.8373 |                         0.9031 |           0.5228 |               0.7769 |        1.506 |        4.694 |

| spread quintile (cl)   |   rows |   mean spread |   cl MAE |   MAE / spread |
|:-----------------------|-------:|--------------:|---------:|---------------:|
| 1 (0.0002–0.0091)      | 59,066 |      0.006275 |  0.01122 |          1.788 |
| 2 (0.0091–0.0140)      | 59,065 |      0.01151  |  0.01576 |          1.369 |
| 3 (0.0140–0.0205)      | 59,065 |      0.01704  |  0.02222 |          1.304 |
| 4 (0.0205–0.0320)      | 59,065 |      0.0255   |  0.03176 |          1.246 |
| 5 (0.0320–0.4242)      | 59,065 |      0.05543  |  0.06721 |          1.212 |

## The average's error by distance to the other folds

| distance to closest airfoil in the other folds (chord)   |   airfoils |    rows |      cl |       cd |       cm |   median airfoil cl MAE |
|:---------------------------------------------------------|-----------:|--------:|--------:|---------:|---------:|------------------------:|
| 0–0.002                                                  |        128 |  23,586 | 0.0213  | 0.001514 | 0.002572 |                 0.01348 |
| 0.002–0.005                                              |        452 |  84,006 | 0.02017 | 0.001277 | 0.002344 |                 0.01463 |
| 0.005–0.01                                               |        782 | 143,308 | 0.02789 | 0.001627 | 0.003948 |                 0.02148 |
| 0.01–0.02                                                |        222 |  40,453 | 0.04889 | 0.00281  | 0.007695 |                 0.04327 |
| 0.02–inf                                                 |         25 |   3,973 | 0.1462  | 0.009238 | 0.02236  |                 0.117   |

Rank correlation, per airfoil: 0.501.
