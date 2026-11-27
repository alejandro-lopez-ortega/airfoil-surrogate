# Calibration, part 1: distance to the closest training airfoil against error

- commit `33a8aee`
- data `data/processed/m3_dataset_v2.parquet`
- predictions `results/m3_oof_mlp_tuned_v2.parquet` (each airfoil scored by the network that never saw it)
- distance: the page's measure (corpus.py), LE term included, TE thickness excluded; to the train split of that airfoil's fold, as run_cv drew it
- per-airfoil table: `results/m6_calibration_airfoils_v2.csv`

## Gate

within 0.002 chord of an airfoil in another fold, no LE term: 81 (leak_check: 81)  
within 0.005 chord of an airfoil in another fold, no LE term: 417 (leak_check: 417)

## The leak check, with the page's distance

Airfoils with a twin in another fold. cl MAE over all airfoils: 0.0337.

|   within (chord) |   airfoils, LE term on |   airfoils, LE term off (leak_check) |   cl MAE without them, LE on |   cl MAE without them, LE off |
|-----------------:|-----------------------:|-------------------------------------:|-----------------------------:|------------------------------:|
|            0.002 |                    128 |                                   81 |                      0.03432 |                       0.03403 |
|            0.005 |                    580 |                                  417 |                      0.03936 |                       0.03783 |

## Error by distance

Distance quantiles: 10 % 0.0028, median 0.0063, 90 % 0.0119 chord.

| distance to closest training airfoil (chord)   |   airfoils |    rows |      cl |       cd |       cm |   median airfoil cl MAE |
|:-----------------------------------------------|-----------:|--------:|--------:|---------:|---------:|------------------------:|
| 0–0.002                                        |        100 |  18,551 | 0.02564 | 0.001666 | 0.002854 |                 0.0157  |
| 0.002–0.005                                    |        417 |  77,549 | 0.02259 | 0.001376 | 0.002612 |                 0.01835 |
| 0.005–0.01                                     |        805 | 147,571 | 0.03147 | 0.001729 | 0.004152 |                 0.02541 |
| 0.01–0.02                                      |        261 |  47,488 | 0.05227 | 0.002842 | 0.007558 |                 0.04487 |
| 0.02–inf                                       |         26 |   4,167 | 0.1438  | 0.008698 | 0.0236   |                 0.117   |

Rank correlation, per airfoil, distance against MAE: cl 0.521, log10_cd 0.368, cm 0.566.
