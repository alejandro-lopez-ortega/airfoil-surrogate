# M3 fold 0: floor vs GBM

- commit: `8ad1875`
- dataset: `data/processed/m3_dataset_v1.parquet` (295,653 rows)
- folds: `configs/m3_folds_v1.csv`
- test: 59,476 rows / 324 airfoils
- train: 188,631 / 1030, val: 47,546 / 258
- params: `{'n_estimators': 20000, 'learning_rate': 0.05, 'num_leaves': 63, 'random_state': 42, 'verbose': -1}`, early stopping 50
- trees used: {'cl': 3282, 'log10_cd': 2562, 'cm': 2912}

| target              |   ('mae', 'floor') |   ('mae', 'gbm') |   ('rmse', 'floor') |   ('rmse', 'gbm') |   ('ratio', 'mae') |
|:--------------------|-------------------:|-----------------:|--------------------:|------------------:|-------------------:|
| cd (original units) |         0.00590323 |       0.00329571 |           0.014093  |        0.00882773 |            1.79118 |
| cl                  |         0.187807   |       0.061274   |           0.241693  |        0.0957352  |            3.06504 |
| cm                  |         0.0398362  |       0.0109155  |           0.0521704 |        0.0161053  |            3.6495  |
| log10_cd            |         0.0980657  |       0.0548781  |           0.136659  |        0.0841466  |            1.78697 |
