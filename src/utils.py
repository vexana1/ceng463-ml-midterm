"""Shared helpers: saving tables, evaluation metrics, train-only oversampling."""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)

from .config import TABLES, ROOT

RESULTS = ROOT / "results"


def save_table(df, name, index=True, floatfmt="%.4f"):
    """Save a result table as CSV and as a LaTeX table in results/tables/."""
    df.to_csv(TABLES / f"{name}.csv", index=index)
    df.to_latex(TABLES / f"{name}.tex", index=index, float_format=floatfmt.__mod__, escape=True)
    return df


def save_json(obj, name):
    """Write a summary dictionary to results/<name>.json."""
    with open(RESULTS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(name):
    """Read results/<name>.json written by an earlier notebook."""
    with open(RESULTS / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def scores_of(model, X):
    """Positive-class score: predict_proba if available, else decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def binary_report(y_true, y_pred, y_score=None, labels=("no", "yes")):
    """Accuracy, Macro-F1, per-class P/R/F1, ROC-AUC, PR-AUC as a flat dict."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro"),
           "balanced_acc": (r[0] + r[1]) / 2}
    for i, lab in enumerate(labels):
        out.update({f"precision_{lab}": p[i], f"recall_{lab}": r[i], f"f1_{lab}": f[i]})
    if y_score is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"TN": tn, "FP": fp, "FN": fn, "TP": tp})
    return out


class RandomOversampler(BaseEstimator, ClassifierMixin):
    """Wraps a classifier; randomly duplicates minority rows to a 1:1 ratio in fit() only.

    Because resampling happens inside fit(), cross-validation applies it to the training
    fold only; validation/test rows are never resampled.
    """

    def __init__(self, estimator=None, random_state=0):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        idx = [np.arange(len(y))]
        for c, n in zip(classes, counts):
            if n < counts.max():
                idx.append(rng.choice(np.where(y == c)[0], counts.max() - n, replace=True))
        idx = np.concatenate(idx)
        Xr = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
