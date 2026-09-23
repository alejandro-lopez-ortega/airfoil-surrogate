# M3 Session B: linear gate (hidden=[])

- commit: `8668b46`
- fold 0, 59,476 test rows, device `cuda`
- {'hidden': [], 'lr': 0.01, 'weight_decay': 0.0, 'batch_size': 1024, 'max_epochs': 300, 'cosine': True}
- 50.0s, final train loss 0.175645 (z-units)

| target              |      lstsq |      torch |    ratio |
|:--------------------|-----------:|-----------:|---------:|
| cd (original units) | 0.00756025 | 0.00756007 | 0.999976 |
| cl                  | 0.123429   | 0.123433   | 1.00003  |
| cm                  | 0.0150339  | 0.0150339  | 1        |
| log10_cd            | 0.142341   | 0.142338   | 0.999977 |
