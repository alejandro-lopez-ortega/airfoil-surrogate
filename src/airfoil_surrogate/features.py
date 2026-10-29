"""The column contract every model, script and the serving path share."""
CST_COLS = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)] + ["le_weight", "te_thickness"]
FEATURES = CST_COLS + ["log10_re", "alpha"]
TARGETS = ["cl", "log10_cd", "cm"]

ALPHA_RANGE = (-5.0, 15.0)    # degrees, from the chord line
RE_RANGE = (1e5, 1e7)