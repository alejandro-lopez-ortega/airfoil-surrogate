# M3 Session C: MLP tails, fold0_s2_mae

- commit: `6b1125f`

## 1. Tails on test

Normal errors would give rmse/mae ~1.25 and top1%_share ~0.1.

|               |      mae |     rmse |   rmse/mae |     p99 |    max |   top1%_share |
|:--------------|---------:|---------:|-----------:|--------:|-------:|--------------:|
| ('cl', 'gbm') | 0.06191  | 0.09623  |      1.554 | 0.3536  | 0.9944 |        0.2524 |
| ('cl', 'mlp') | 0.04136  | 0.06819  |      1.649 | 0.2505  | 0.982  |        0.3412 |
| ('cd', 'gbm') | 0.003253 | 0.008884 |      2.731 | 0.03993 | 0.1539 |        0.6353 |
| ('cd', 'mlp') | 0.002946 | 0.01546  |      5.247 | 0.03517 | 1.097  |        0.9191 |
| ('cm', 'gbm') | 0.01061  | 0.01592  |      1.499 | 0.05642 | 0.1242 |        0.2182 |
| ('cm', 'mlp') | 0.006029 | 0.009973 |      1.654 | 0.0391  | 0.1082 |        0.3106 |

## 2. cl MAE by distance from the training distribution

max |z| over the 18 CST features, standardised by train, per test airfoil.

| max_abs_z   |   airfoils |     gbm |     mlp |   mlp/gbm |
|:------------|-----------:|--------:|--------:|----------:|
| (0.0, 2.0]  |        224 | 0.04714 | 0.03375 |    0.7159 |
| (2.0, 3.0]  |         53 | 0.07594 | 0.04268 |    0.5619 |
| (3.0, 4.0]  |         30 | 0.0925  | 0.07303 |    0.7895 |
| (4.0, 6.0]  |          8 | 0.174   | 0.09078 |    0.5218 |
| (6.0, inf]  |          8 | 0.1613  | 0.1     |    0.6202 |

Rank correlation with max|z|: gbm +0.59, mlp +0.58, mlp/gbm -0.17.

### 10 worst test airfoils for the MLP

| airfoil            |     gbm |    mlp |   max_abs_z |   mlp/gbm |
|:-------------------|--------:|-------:|------------:|----------:|
| goe531.dat         | 0.2982  | 0.2395 |       4.536 |    0.8032 |
| m8.dat             | 0.09733 | 0.1923 |       3.325 |    1.976  |
| naca23024.dat      | 0.3211  | 0.1711 |      11.27  |    0.5326 |
| jn153.dat          | 0.2009  | 0.1578 |       3.51  |    0.7854 |
| daytonwrightt1.dat | 0.1462  | 0.1367 |       1.178 |    0.9348 |
| ist-mt1-24.dat     | 0.1963  | 0.1296 |       2.837 |    0.6603 |
| us1000root.dat     | 0.1555  | 0.1239 |       3.272 |    0.7968 |
| ma409.dat          | 0.1049  | 0.1227 |       1.722 |    1.17   |
| glennmartin4.dat   | 0.1503  | 0.1217 |       7.213 |    0.81   |
| coanda2.dat        | 0.05977 | 0.1201 |       3.437 |    2.01   |

## 3. Who drives the validation loss

257 val airfoils; top 5 carry 17% of squared error (even spread: 1.9%). Rank corr of share with max|z|: +0.63.

| airfoil        |   share |   max_abs_z |
|:---------------|--------:|------------:|
| s9104.dat      | 0.05033 |      11.58  |
| th25816.dat    | 0.03497 |       7.515 |
| fx08s176.dat   | 0.02839 |       1.724 |
| goe440.dat     | 0.02794 |       9.727 |
| ist-mt1-21.dat | 0.02596 |       3.037 |
| chen.dat       | 0.02416 |       5.7   |
| lnv109a.dat    | 0.02126 |       2.5   |
| ua2-180sm.dat  | 0.017   |       4.031 |
| goe329.dat     | 0.01666 |       2.637 |
| la2573a.dat    | 0.01515 |       2.062 |
