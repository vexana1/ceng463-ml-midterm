"""Dataset loading and the fixed train/validation/test split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import BANK_CSV, SEED, SPLITS_DIR, TRAIN_FRAC, VAL_FRAC, TEST_FRAC

TARGET = "y"

# 'unknown' that really means "value not recorded"
UNKNOWN_AS_MISSING = ["job", "education", "contact"]
# 'duration' is only known after the call ends -> target leakage (Moro et al., 2011)
LEAKY = ["duration"]

NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]


def load_bank_raw() -> pd.DataFrame:
    """Raw file, untouched (used for the data audit)."""
    return pd.read_csv(BANK_CSV, sep=";")


def clean_bank(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise recoding only (no statistics learned from data -> leakage-free)."""
    df = df.copy()
    for c in UNKNOWN_AS_MISSING:
        df[c] = df[c].replace("unknown", np.nan)
    df["pdays"] = df["pdays"].replace(-1, np.nan).astype(float)  # -1 = never contacted
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    return df


def make_split(y: pd.Series, seed: int = SEED, stratify: bool = True):
    """Return (train_idx, val_idx, test_idx) as numpy arrays of row positions."""
    idx = np.arange(len(y))
    strat = y if stratify else None
    tr_val, test = train_test_split(idx, test_size=TEST_FRAC, random_state=seed, stratify=strat)
    val_rel = VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)
    strat2 = y.iloc[tr_val] if stratify else None
    train, val = train_test_split(tr_val, test_size=val_rel, random_state=seed, stratify=strat2)
    return np.sort(train), np.sort(val), np.sort(test)


def save_split(train, val, test, name="bank"):
    """Store the row indices of each partition in data/splits/ so every notebook uses the same split."""
    for part, arr in (("train", train), ("val", val), ("test", test)):
        np.save(SPLITS_DIR / f"{name}_{part}_idx.npy", arr)


def load_bank_split(include_test: bool = False):
    """Fixed split used by the whole classification study.

    The test part is only returned when include_test=True (final evaluation).
    """
    df = clean_bank(load_bank_raw())
    X = df.drop(columns=[TARGET] + LEAKY)
    y = df[TARGET]
    tr = np.load(SPLITS_DIR / "bank_train_idx.npy")
    va = np.load(SPLITS_DIR / "bank_val_idx.npy")
    out = {"X_train": X.iloc[tr], "y_train": y.iloc[tr],
           "X_val": X.iloc[va], "y_val": y.iloc[va]}
    if include_test:
        te = np.load(SPLITS_DIR / "bank_test_idx.npy")
        out.update({"X_test": X.iloc[te], "y_test": y.iloc[te]})
    return out


# ---------------------------------------------------------------- regression
from .config import DATA_RAW  # noqa: E402

CAL_TARGET = "MedHouseVal"   # median house value of the block group, in units of $100,000


def load_california() -> pd.DataFrame:
    """California Housing from the local scikit-learn cache in data/raw/california/."""
    from sklearn.datasets import fetch_california_housing
    home = DATA_RAW / "california"
    home.mkdir(parents=True, exist_ok=True)
    return fetch_california_housing(data_home=str(home), as_frame=True).frame


def make_california_split(n, seed: int = SEED):
    """Plain random 60/20/20 split of row positions (continuous target -> no stratification)."""
    idx = np.arange(n)
    tr_val, test = train_test_split(idx, test_size=TEST_FRAC, random_state=seed)
    train, val = train_test_split(tr_val, test_size=VAL_FRAC / (TRAIN_FRAC + VAL_FRAC), random_state=seed)
    for part, arr in (("train", train), ("val", val), ("test", test)):
        np.save(SPLITS_DIR / f"california_{part}_idx.npy", np.sort(arr))
    return np.sort(train), np.sort(val), np.sort(test)
