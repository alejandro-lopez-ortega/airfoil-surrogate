# M3 Session C: MLP tails, fold0_s42_mae

- commit: `72479c1`

## 1. Tails on test

Normal errors would give rmse/mae ~1.25 and top1%_share ~0.1.

|               |      mae |     rmse |   rmse/mae |     p99 |    max |   top1%_share |
|:--------------|---------:|---------:|-----------:|--------:|-------:|--------------:|
| ('cl', 'gbm') | 0.06128  | 0.09574  |      1.562 | 0.354   | 1.02   |        0.2598 |
| ('cl', 'mlp') | 0.03916  | 0.0688   |      1.757 | 0.273   | 1.001  |        0.3755 |
| ('cd', 'gbm') | 0.003296 | 0.008828 |      2.679 | 0.04031 | 0.1467 |        0.6287 |
| ('cd', 'mlp') | 0.002432 | 0.007144 |      2.937 | 0.02971 | 0.16   |        0.6984 |
| ('cm', 'gbm') | 0.01092  | 0.01611  |      1.475 | 0.05725 | 0.1353 |        0.1975 |
| ('cm', 'mlp') | 0.005413 | 0.009397 |      1.736 | 0.03888 | 0.1096 |        0.3588 |

## 2. cl MAE by distance from the training distribution

max |z| over the 18 CST features, standardised by train, per test airfoil.

| max_abs_z   |   airfoils |    gbm |     mlp |   mlp/gbm |
|:------------|-----------:|-------:|--------:|----------:|
| (0.0, 2.0]  |        238 | 0.0487 | 0.02937 |    0.603  |
| (2.0, 3.0]  |         49 | 0.0801 | 0.05196 |    0.6487 |
| (3.0, 4.0]  |         24 | 0.1036 | 0.06941 |    0.6698 |
| (4.0, 6.0]  |          6 | 0.1671 | 0.09224 |    0.5519 |
| (6.0, inf]  |          7 | 0.1428 | 0.1698  |    1.189  |

Rank correlation with max|z|: gbm +0.59, mlp +0.63, mlp/gbm +0.10.

### 10 worst test airfoils for the MLP

| airfoil            |     gbm |    mlp |   max_abs_z |   mlp/gbm |
|:-------------------|--------:|-------:|------------:|----------:|
| naca23024.dat      | 0.2432  | 0.3352 |      11.18  |    1.378  |
| e49.dat            | 0.09994 | 0.2023 |       3.401 |    2.024  |
| e1212mod.dat       | 0.1738  | 0.1996 |       7.052 |    1.149  |
| goe462.dat         | 0.1803  | 0.1961 |      10.55  |    1.088  |
| glennmartin4.dat   | 0.1424  | 0.1863 |       4.33  |    1.309  |
| goe802a.dat        | 0.1343  | 0.1779 |      11.3   |    1.324  |
| daytonwrightt1.dat | 0.1759  | 0.1725 |       1.144 |    0.9806 |
| goe531.dat         | 0.3176  | 0.1639 |       3.246 |    0.5162 |
| ist-mt1-24.dat     | 0.2093  | 0.1349 |       2.689 |    0.6447 |
| ah93w300.dat       | 0.1274  | 0.1348 |       5.333 |    1.058  |

## 3. Who drives the validation loss

258 val airfoils; top 5 carry 56% of squared error (even spread: 1.9%). Rank corr of share with max|z|: +0.51.

| airfoil        |   share |   max_abs_z |
|:---------------|--------:|------------:|
| b707b.dat      | 0.4312  |    127.8    |
| goe802b.dat    | 0.06604 |     15.05   |
| s9104.dat      | 0.03045 |     10.23   |
| bambino6.dat   | 0.01771 |      6.612  |
| dbln526.dat    | 0.01408 |      9.335  |
| dga1182.dat    | 0.01189 |      4.562  |
| goe652.dat     | 0.01186 |      2.409  |
| m9.dat         | 0.0116  |      6.855  |
| ist-mt1-21.dat | 0.01134 |      2.687  |
| eiffel385.dat  | 0.01105 |      0.9925 |
