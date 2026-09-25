# M3 Session C: MLP tails, fold0_s1_mae

- commit: `6b1125f`

## 1. Tails on test

Normal errors would give rmse/mae ~1.25 and top1%_share ~0.1.

|               |      mae |     rmse |   rmse/mae |     p99 |    max |   top1%_share |
|:--------------|---------:|---------:|-----------:|--------:|-------:|--------------:|
| ('cl', 'gbm') | 0.06191  | 0.09623  |      1.554 | 0.3536  | 0.9944 |        0.2524 |
| ('cl', 'mlp') | 0.03983  | 0.06864  |      1.723 | 0.2584  | 1.144  |        0.3702 |
| ('cd', 'gbm') | 0.003253 | 0.008884 |      2.731 | 0.03993 | 0.1539 |        0.6353 |
| ('cd', 'mlp') | 0.002429 | 0.007696 |      3.168 | 0.0282  | 0.2468 |        0.7631 |
| ('cm', 'gbm') | 0.01061  | 0.01592  |      1.499 | 0.05642 | 0.1242 |        0.2182 |
| ('cm', 'mlp') | 0.005344 | 0.009045 |      1.692 | 0.037   | 0.1057 |        0.3172 |

## 2. cl MAE by distance from the training distribution

max |z| over the 18 CST features, standardised by train, per test airfoil.

| max_abs_z   |   airfoils |     gbm |     mlp |   mlp/gbm |
|:------------|-----------:|--------:|--------:|----------:|
| (0.0, 2.0]  |        224 | 0.04714 | 0.03054 |    0.6478 |
| (2.0, 3.0]  |         53 | 0.07594 | 0.04267 |    0.5619 |
| (3.0, 4.0]  |         30 | 0.0925  | 0.06828 |    0.7381 |
| (4.0, 6.0]  |          8 | 0.174   | 0.09965 |    0.5728 |
| (6.0, inf]  |          8 | 0.1613  | 0.1417  |    0.8785 |

Rank correlation with max|z|: gbm +0.59, mlp +0.62, mlp/gbm +0.01.

### 10 worst test airfoils for the MLP

| airfoil            |     gbm |    mlp |   max_abs_z |   mlp/gbm |
|:-------------------|--------:|-------:|------------:|----------:|
| goe462.dat         | 0.2256  | 0.2568 |      10.07  |    1.138  |
| naca23024.dat      | 0.3211  | 0.2566 |      11.27  |    0.7992 |
| goe777.dat         | 0.1425  | 0.182  |       5.626 |    1.277  |
| k3.dat             | 0.07559 | 0.1717 |       3.09  |    2.272  |
| goe531.dat         | 0.2982  | 0.157  |       4.536 |    0.5265 |
| sc1012r8.dat       | 0.049   | 0.1538 |       2.525 |    3.138  |
| glennmartin4.dat   | 0.1503  | 0.1497 |       7.213 |    0.9961 |
| daytonwrightt1.dat | 0.1462  | 0.144  |       1.178 |    0.9847 |
| m8.dat             | 0.09733 | 0.14   |       3.325 |    1.438  |
| t16.dat            | 0.1124  | 0.1394 |       8.148 |    1.24   |

## 3. Who drives the validation loss

257 val airfoils; top 5 carry 20% of squared error (even spread: 1.9%). Rank corr of share with max|z|: +0.61.

| airfoil        |   share |   max_abs_z |
|:---------------|--------:|------------:|
| goe440.dat     | 0.05358 |       9.727 |
| fx08s176.dat   | 0.04846 |       1.724 |
| s9104.dat      | 0.04117 |      11.58  |
| th25816.dat    | 0.03009 |       7.515 |
| ua2-180sm.dat  | 0.02649 |       4.031 |
| whitcomb.dat   | 0.02348 |       3.5   |
| ist-mt1-21.dat | 0.02276 |       3.037 |
| chen.dat       | 0.02198 |       5.7   |
| lnv109a.dat    | 0.0214  |       2.5   |
| eiffel430.dat  | 0.02096 |       2.408 |
