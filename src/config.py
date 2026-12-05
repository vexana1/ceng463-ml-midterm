"""Shared constants: seed, paths, split ratios."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "data" / "splits"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

BANK_CSV = DATA_RAW / "bank" / "bank" / "bank-full.csv"

# train / validation / test fractions (stratified)
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20
CV_FOLDS = 5

for _d in (SPLITS_DIR, TABLES, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
