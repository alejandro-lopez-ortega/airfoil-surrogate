"""
The one place the M3 dataset version lives.

Added 23 Sep (M3 week 2) for the v2 dataset. Two kinds of "_v1" exist in this
repo, and only one of them moves:

  INPUTS that v2 reuses unchanged. They keep their own names and never read
  this file:
      data/processed/m2_polars_v1.csv       XFOIL output -- v2 only drops airfoils
      data/processed/qc_m2_polars_v1.csv
      data/processed/geometry_cst18_v1.csv  CST fits -- coefficients unchanged
      data/processed/cst_shape_check_v1.csv
      configs/m3_folds_v1.csv               the fold anchor -- v2 is a subset
      results/neuralfoil_v1.parquet         per airfoil -- v2 joins a subset

  OUTPUTS keyed to the dataset. Everything below derives from DATA_VERSION:
      data/processed/m3_dataset_<v>.parquet
      results/m3_*_<v>.*                    via versioned()
      figures: results/figs/ for v1, exactly where they were committed;
               results/figs/<v>/ for anything later, so v1's tracked PNGs
               are never overwritten

To move: change `data_version` under [protocol] in configs/train.toml, commit,
run. DATA_VERSION below is read from that file (M4 week 2). The version is in
every output file's name, and the commit hash is in every report, so any
number traces back to both.
"""

from __future__ import annotations

from pathlib import Path

from train_config import PROTOCOL

DATA_VERSION = PROTOCOL["data_version"]

# Which manifest defines each dataset version. v1 is the list XFOIL actually
# ran on; v2 is a strict subset of it (build_manifest.py asserts that), so v2
# reuses v1's polars and needs no XFOIL rerun.
MANIFESTS = {
    "v1": Path("configs/airfoils_m2.txt"),
    "v2": Path("configs/airfoils_m2_v2.txt"),
}
MANIFEST = MANIFESTS[DATA_VERSION]

RESULTS = Path("results")
DATASET = Path(f"data/processed/m3_dataset_{DATA_VERSION}.parquet")
FIGS = RESULTS / "figs" if DATA_VERSION == "v1" else RESULTS / "figs" / DATA_VERSION


def versioned(stem: str, ext: str) -> Path:
    """results/<stem>_<DATA_VERSION>.<ext>. Every versioned result path goes
    through here; a literal "_v1" in a results path is now a bug."""
    return RESULTS / f"{stem}_{DATA_VERSION}.{ext}"
