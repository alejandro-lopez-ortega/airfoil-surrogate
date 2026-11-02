"""The column contract every model, script and the serving path share."""
CST_COLS = [f"u{i}" for i in range(8)] + [f"l{i}" for i in range(8)] + ["le_weight", "te_thickness"]
FEATURES = CST_COLS + ["log10_re", "alpha"]
TARGETS = ["cl", "log10_cd", "cm"]

ALPHA_RANGE = (-5.0, 15.0)    # degrees, from the chord line
RE_RANGE = (1e5, 1e7)

class OutsideTrainingGrid(ValueError):
    """alpha outside ALPHA_RANGE or Re outside RE_RANGE: the serving path refuses
    these (M5 week 1, decision 4). A ValueError, so every existing `except
    ValueError` and `pytest.raises(ValueError)` still holds; its own class, so the
    API can turn exactly this refusal into a 422 and nothing else."""