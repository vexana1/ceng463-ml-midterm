"""Leakage-safe preprocessing. Everything is fitted inside sklearn Pipelines,
so in cross-validation each transformer is fitted on the training fold only."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import NUMERIC, CATEGORICAL


def make_preprocessor(scale: bool = True, numeric=NUMERIC, categorical=CATEGORICAL):
    """scale=True for distance/linear models (k-NN, LR); trees do not need it."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(numeric)),
        ("cat", Pipeline(cat_steps), list(categorical)),
    ])


def make_model_pipeline(model, scale: bool = True):
    """Preprocessing + model in one Pipeline, so CV refits the preprocessing on each training fold."""
    return Pipeline([("prep", make_preprocessor(scale=scale)), ("model", model)])
