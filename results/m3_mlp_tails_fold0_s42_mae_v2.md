# M3 Session C: MLP tails, fold0_s42_mae

- commit: `6b1125f`

## 1. Tails on test

Normal errors would give rmse/mae ~1.25 and top1%_share ~0.1.

|               |      mae |     rmse |   rmse/mae |     p99 |    max |   top1%_share |
|:--------------|---------:|---------:|-----------:|--------:|-------:|--------------:|
| ('cl', 'gbm') | 0.06191  | 0.09623  |      1.554 | 0.3536  | 0.9944 |        0.2524 |
| ('cl', 'mlp') | 0.04043  | 0.06807  |      1.684 | 0.264   | 0.8048 |        0.3346 |
| ('cd', 'gbm') | 0.003253 | 0.008884 |      2.731 | 0.03993 | 0.1539 |        0.6353 |
| ('cd', 'mlp') | 0.002757 | 0.01479  |      5.366 | 0.03122 | 1.053  |        0.9238 |
| ('cm', 'gbm') | 0.01061  | 0.01592  |      1.499 | 0.05642 | 0.1242 |        0.2182 |
| ('cm', 'mlp') | 0.005864 | 0.01004  |      1.712 | 0.03861 | 0.1291 |        0.3755 |

## 2. cl MAE by distance from the training distribution

max |z| over the 18 CST features, standardised by train, per test airfoil.

| max_abs_z   |   airfoils |     gbm |     mlp |   mlp/gbm |
|:------------|-----------:|--------:|--------:|----------:|
| (0.0, 2.0]  |        224 | 0.04714 | 0.03143 |    0.6669 |
| (2.0, 3.0]  |         53 | 0.07594 | 0.0461  |    0.6071 |
| (3.0, 4.0]  |         30 | 0.0925  | 0.0665  |    0.7189 |
| (4.0, 6.0]  |          8 | 0.174   | 0.09029 |    0.519  |
| (6.0, inf]  |          8 | 0.1613  | 0.128   |    0.7938 |

Rank correlation with max|z|: gbm +0.59, mlp +0.58, mlp/gbm -0.07.

### 10 worst test airfoils for the MLP

| airfoil            |     gbm |    mlp |   max_abs_z |   mlp/gbm |
|:-------------------|--------:|-------:|------------:|----------:|
| goe462.dat         | 0.2256  | 0.269  |      10.07  |    1.192  |
| naca23024.dat      | 0.3211  | 0.2123 |      11.27  |    0.6611 |
| glennmartin4.dat   | 0.1503  | 0.1581 |       7.213 |    1.052  |
| m8.dat             | 0.09733 | 0.158  |       3.325 |    1.624  |
| ist-mt1-24.dat     | 0.1963  | 0.1576 |       2.837 |    0.803  |
| daytonwrightt1.dat | 0.1462  | 0.1505 |       1.178 |    1.029  |
| ma409.dat          | 0.1049  | 0.146  |       1.722 |    1.392  |
| sp4621hp.dat       | 0.1375  | 0.145  |       4.407 |    1.055  |
| sc1012r8.dat       | 0.049   | 0.143  |       2.525 |    2.919  |
| goe531.dat         | 0.2982  | 0.1288 |       4.536 |    0.432  |

## 3. Who drives the validation loss

257 val airfoils; top 5 carry 19% of squared error (even spread: 1.9%). Rank corr of share with max|z|: +0.61.

| airfoil        |   share |   max_abs_z |
|:---------------|--------:|------------:|
| goe440.dat     | 0.07487 |       9.727 |
| s9104.dat      | 0.04313 |      11.58  |
| th25816.dat    | 0.02929 |       7.515 |
| ua2-180sm.dat  | 0.02368 |       4.031 |
| ist-mt1-21.dat | 0.02312 |       3.037 |
| chen.dat       | 0.02127 |       5.7   |
| fx75vg166.dat  | 0.01945 |       3.97  |
| lnv109a.dat    | 0.01871 |       2.5   |
| goe329.dat     | 0.01804 |       2.637 |
| goe188.dat     | 0.01527 |       2.18  |
