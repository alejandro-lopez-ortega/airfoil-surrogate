# M3 Session C: MLP tails, fold0_s0_mae

- commit: `72479c1`

## 1. Tails on test

Normal errors would give rmse/mae ~1.25 and top1%_share ~0.1.

|               |      mae |     rmse |   rmse/mae |     p99 |    max |   top1%_share |
|:--------------|---------:|---------:|-----------:|--------:|-------:|--------------:|
| ('cl', 'gbm') | 0.06128  | 0.09574  |      1.562 | 0.354   | 1.02   |        0.2598 |
| ('cl', 'mlp') | 0.039    | 0.06764  |      1.734 | 0.2533  | 1.353  |        0.405  |
| ('cd', 'gbm') | 0.003296 | 0.008828 |      2.679 | 0.04031 | 0.1467 |        0.6287 |
| ('cd', 'mlp') | 0.002637 | 0.009979 |      3.785 | 0.03102 | 0.3033 |        0.8382 |
| ('cm', 'gbm') | 0.01092  | 0.01611  |      1.475 | 0.05725 | 0.1353 |        0.1975 |
| ('cm', 'mlp') | 0.005643 | 0.00984  |      1.744 | 0.03925 | 0.1231 |        0.3777 |

## 2. cl MAE by distance from the training distribution

max |z| over the 18 CST features, standardised by train, per test airfoil.

| max_abs_z   |   airfoils |    gbm |     mlp |   mlp/gbm |
|:------------|-----------:|-------:|--------:|----------:|
| (0.0, 2.0]  |        238 | 0.0487 | 0.03111 |    0.6387 |
| (2.0, 3.0]  |         49 | 0.0801 | 0.04693 |    0.586  |
| (3.0, 4.0]  |         24 | 0.1036 | 0.0695  |    0.6707 |
| (4.0, 6.0]  |          6 | 0.1671 | 0.08515 |    0.5096 |
| (6.0, inf]  |          7 | 0.1428 | 0.1335  |    0.9354 |

Rank correlation with max|z|: gbm +0.59, mlp +0.65, mlp/gbm -0.05.

### 10 worst test airfoils for the MLP

| airfoil            |    gbm |    mlp |   max_abs_z |   mlp/gbm |
|:-------------------|-------:|-------:|------------:|----------:|
| goe802a.dat        | 0.1343 | 0.2156 |      11.3   |    1.605  |
| jn153.dat          | 0.2208 | 0.2077 |       3.364 |    0.9405 |
| naca23024.dat      | 0.2432 | 0.189  |      11.18  |    0.7772 |
| m8.dat             | 0.1126 | 0.1765 |       3.5   |    1.567  |
| daytonwrightt1.dat | 0.1759 | 0.1632 |       1.144 |    0.9277 |
| e1212mod.dat       | 0.1738 | 0.1525 |       7.052 |    0.8771 |
| goe462.dat         | 0.1803 | 0.1481 |      10.55  |    0.821  |
| glennmartin4.dat   | 0.1424 | 0.1336 |       4.33  |    0.9384 |
| ma409.dat          | 0.0841 | 0.1314 |       1.578 |    1.563  |
| ist-mt1-24.dat     | 0.2093 | 0.1163 |       2.689 |    0.5558 |

## 3. Who drives the validation loss

258 val airfoils; top 5 carry 68% of squared error (even spread: 1.9%). Rank corr of share with max|z|: +0.49.

| airfoil        |    share |   max_abs_z |
|:---------------|---------:|------------:|
| b707b.dat      | 0.556    |    127.8    |
| dbln526.dat    | 0.07012  |      9.335  |
| s9104.dat      | 0.02038  |     10.23   |
| goe802b.dat    | 0.01642  |     15.05   |
| ist-mt1-21.dat | 0.01212  |      2.687  |
| m9.dat         | 0.01052  |      6.855  |
| bambino6.dat   | 0.009389 |      6.612  |
| goe652.dat     | 0.009122 |      2.409  |
| eiffel385.dat  | 0.00786  |      0.9925 |
| ua2-180sm.dat  | 0.007668 |      3.86   |
