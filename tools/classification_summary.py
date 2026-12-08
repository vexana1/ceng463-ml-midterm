"""Validation metrics of all eight classifiers at their frozen thresholds (one consistent source for the report).

Uses the saved models (fitted on the training partition) and the validation partition only; the test set is not loaded.
Output: results/tables/clf_all_models_validation.csv
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_bank_split          # noqa: E402
from src.utils import binary_report, scores_of  # noqa: E402

d = load_bank_split()
X_val, y_val = d["X_val"], d["y_val"]
clf = json.loads((ROOT / "results" / "clf_summary.json").read_text())
trees = json.loads((ROOT / "results" / "trees_summary.json").read_text())
thr = {"Dummy": 0.5, **clf["chosen_thresholds_oof"],
       **{k: v for k, v in trees["thresholds_oof"].items() if not k.startswith("LogReg")}}
files = {"Dummy": "clf_Dummy", "LogReg": "clf_LogReg", "NaiveBayes": "clf_NaiveBayes", "kNN": "clf_kNN",
         "DecisionTree": "trees_DecisionTree", "RandomForest": "trees_RandomForest",
         "AdaBoost": "trees_AdaBoost", "GradientBoosting": "trees_GradientBoosting"}
rows = []
for name, f in files.items():
    m = joblib.load(ROOT / "results" / "models" / f"{f}.joblib")
    s = scores_of(m, X_val)
    rows.append({"model": name, "threshold": thr[name], **binary_report(y_val, (s >= thr[name]).astype(int), s)})
out = pd.DataFrame(rows).set_index("model")
out.to_csv(ROOT / "results" / "tables" / "clf_all_models_validation.csv")
print(out[["threshold", "accuracy", "macro_f1", "precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc", "TN", "FP", "FN", "TP"]].round(3).to_string())
