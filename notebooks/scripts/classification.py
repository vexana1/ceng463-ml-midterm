# %% [markdown]
# # Question 2 – Classification Algorithms and Error Analysis
# Same dataset and fixed split as the data-preparation notebook. Hyper-parameters are tuned with 5-fold stratified CV on the
# **training partition**; the **validation partition** is used for reporting and error analysis.
# The test partition is not loaded in this notebook.
#
# **Selection metric:** Macro-F1 (class imbalance 88/12 makes accuracy uninformative; Macro-F1 weighs both classes equally).

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore", category=UserWarning)   # KBinsDiscretizer: merged quantile bins
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, KBinsDiscretizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
                             f1_score, confusion_matrix)

from src.config import SEED, TABLES, FIGURES, CV_FOLDS, ROOT
from src.data import load_bank_split, NUMERIC, CATEGORICAL
from src.pipeline import make_preprocessor, make_model_pipeline
from src.utils import save_table, save_json, binary_report, scores_of, RandomOversampler

pd.set_option("display.width", 180); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
MODELS_DIR = ROOT / "results" / "models"; MODELS_DIR.mkdir(parents=True, exist_ok=True)

d = load_bank_split()
X_train, y_train, X_val, y_val = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
print("train", X_train.shape, "pos rate %.4f" % y_train.mean(), "| val", X_val.shape, "pos rate %.4f" % y_val.mean())

skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc",
           "pr_auc": "average_precision", "balanced_acc": "balanced_accuracy"}

# %% [markdown]
# ## (a) Models and representations
# * **Dummy** – majority class baseline.
# * **Logistic Regression** – standardised numerics (+ missing indicators), one-hot categoricals.
# * **Naive Bayes** – two representations compared as a hyper-parameter:
#   * `GaussianNB` on the standard (scaled numeric + one-hot) representation (assumes per-class Gaussian features – violated by the binary one-hot columns and skewed numerics);
#   * `BernoulliNB` on a fully binary representation: numerics discretised into quantile bins (fitted on the training fold) and one-hot encoded, plus one-hot categoricals – matches the Bernoulli event model.
# * **k-NN** – standardised representation (distance-based, scaling is essential).

# %%
def binned_preprocessor(n_bins=10):
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense", strategy="quantile",
                                             quantile_method="averaged_inverted_cdf"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])

searches = {
    "LogReg": (make_model_pipeline(LogisticRegression(max_iter=3000)),
               {"model__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "model__class_weight": [None, "balanced"]}),
    "NaiveBayes": (Pipeline([("prep", make_preprocessor(scale=True)), ("model", GaussianNB())]),
                   [{"prep": [make_preprocessor(scale=True)], "model": [GaussianNB()],
                     "model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 0.3]},
                    {"prep": [binned_preprocessor(5), binned_preprocessor(10)], "model": [BernoulliNB()],
                     "model__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]}]),
    "kNN": (make_model_pipeline(KNeighborsClassifier(n_jobs=1)),
            {"model__n_neighbors": [1, 5, 15, 31, 51, 101],
             "model__weights": ["uniform", "distance"]}),
}

grid_results, best = {}, {}
for name, (pipe, grid) in searches.items():
    t = time.time()
    gs = GridSearchCV(pipe, grid, cv=skf, scoring=SCORING, refit="macro_f1", n_jobs=-1,
                      return_train_score=True)
    gs.fit(X_train, y_train)
    grid_results[name] = pd.DataFrame(gs.cv_results_)
    best[name] = gs
    print(f"{name:10s}  best CV Macro-F1 = {gs.best_score_:.4f}  ({time.time()-t:.0f}s)  params = "
          f"{ {k: (type(v).__name__ if hasattr(v, 'fit') else v) for k, v in gs.best_params_.items()} }")

# %%
# Readable grid tables (all candidates, all CV metrics)
def tidy(name):
    r = grid_results[name].copy()
    pcols = [c for c in r.columns if c.startswith("param_")]
    def show(v):
        if hasattr(v, "fit") and hasattr(v, "transformers"):
            nb = [t[1].named_steps["bin"].n_bins for t in v.transformers if t[0] == "num" and "bin" in t[1].named_steps]
            return f"binned(n_bins={nb[0]})" if nb else "scaled+onehot"
        return type(v).__name__ if hasattr(v, "fit") else v
    out = r[pcols].map(show)
    out.columns = [c.replace("param_", "").replace("model__", "") for c in pcols]
    for m in SCORING:
        out[f"cv_{m}"] = r[f"mean_test_{m}"].round(4)
        out[f"cv_{m}_std"] = r[f"std_test_{m}"].round(4)
    out["train_macro_f1"] = r["mean_train_macro_f1"].round(4)
    out["fit_s"] = r["mean_fit_time"].round(2)
    return out.sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)

for name in searches:
    save_table(tidy(name), f"clf_grid_{name}", index=False)
    display(tidy(name).head(8))

# %%
# Hyper-parameter effect plots (CV Macro-F1)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
r = tidy("LogReg")
for cw, g in r.groupby(r["class_weight"].astype(str)):
    g = g.sort_values("C"); axes[0].plot(g["C"], g["cv_macro_f1"], "o-", label=f"class_weight={cw}")
axes[0].set_xscale("log"); axes[0].set_xlabel("C"); axes[0].set_title("Logistic Regression"); axes[0].legend()
r = tidy("NaiveBayes")
g = r[r["model"] == "GaussianNB"].sort_values("var_smoothing")
axes[1].plot(g["var_smoothing"].astype(float), g["cv_macro_f1"], "o-", label="GaussianNB vs var_smoothing")
for rep, gg in r[r["model"] == "BernoulliNB"].groupby("prep"):
    gg = gg.sort_values("alpha"); axes[1].plot(gg["alpha"].astype(float), gg["cv_macro_f1"], "s-", label=f"BernoulliNB {rep} vs alpha")
axes[1].set_xscale("log"); axes[1].set_xlabel("smoothing (var_smoothing / alpha)"); axes[1].set_title("Naive Bayes"); axes[1].legend(fontsize=8)
r = tidy("kNN")
for w, g in r.groupby("weights"):
    g = g.sort_values("n_neighbors")
    axes[2].plot(g["n_neighbors"], g["cv_macro_f1"], "o-", label=f"{w} (validation folds)")
    axes[2].plot(g["n_neighbors"], g["train_macro_f1"], "x--", alpha=.6, label=f"{w} (training folds)")
axes[2].set_xlabel("n_neighbors"); axes[2].set_title("k-NN"); axes[2].legend(fontsize=8)
for ax in axes: ax.set_ylabel("Macro-F1"); ax.grid(alpha=.3)
fig.savefig(FIGURES / "clf_hyperparameter_effects.png"); plt.show()

# %% [markdown]
# ## (c) Finalised candidates: CV and validation metrics

# %%
final = {"Dummy (majority)": make_model_pipeline(DummyClassifier(strategy="most_frequent"))}
final.update({n: best[n].best_estimator_ for n in searches})

cv_rows, val_rows, val_scores, val_preds = [], [], {}, {}
for name, est in final.items():
    cv = cross_validate(est, X_train, y_train, cv=skf, scoring=SCORING, n_jobs=-1)
    cv_rows.append({"model": name, **{f"{m}_mean": cv[f"test_{m}"].mean() for m in SCORING},
                    **{f"{m}_std": cv[f"test_{m}"].std() for m in SCORING}})
    est.fit(X_train, y_train)
    t = time.time(); s = scores_of(est, X_val); p = est.predict(X_val); inf = time.time() - t
    val_scores[name], val_preds[name] = s, p
    val_rows.append({"model": name, **binary_report(y_val, p, s), "inference_s": inf})
    joblib.dump(est, MODELS_DIR / f"clf_{name.split()[0]}.joblib")

cv_tab = save_table(pd.DataFrame(cv_rows).set_index("model"), "clf_cv_final")
val_tab = save_table(pd.DataFrame(val_rows).set_index("model"), "clf_validation_metrics")
display(cv_tab.round(4)); display(val_tab.round(4))

# %%
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
for ax, (name, p) in zip(axes, val_preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_val, p), display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(name)
fig.suptitle("Confusion matrices – validation set (threshold 0.5)")
fig.savefig(FIGURES / "clf_confusion_matrices.png"); plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, s in val_scores.items():
    RocCurveDisplay.from_predictions(y_val, s, ax=axes[0], name=name)
    PrecisionRecallDisplay.from_predictions(y_val, s, ax=axes[1], name=name)
axes[1].axhline(y_val.mean(), ls=":", c="gray", label="prevalence"); axes[1].legend(fontsize=8)
axes[0].set_title("ROC – validation"); axes[1].set_title("Precision–Recall – validation")
fig.savefig(FIGURES / "clf_roc_pr_curves.png"); plt.show()

# %% [markdown]
# ### Decision threshold
# The default 0.5 threshold is not necessarily optimal under imbalance. The threshold is chosen on
# **out-of-fold training predictions** (never on validation), then applied once to the validation set.

# %%
thr_grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
thr_rows, chosen_thr, thr_curves = [], {}, {}
for name in searches:
    est = final[name]
    oof = cross_val_predict(est, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    f1s = np.array([f1_score(y_train, (oof >= t).astype(int), average="macro") for t in thr_grid])
    t_best = float(thr_grid[f1s.argmax()]); chosen_thr[name] = t_best; thr_curves[name] = f1s
    pv = (val_scores[name] >= t_best).astype(int)
    thr_rows.append({"model": name, "chosen_threshold (OOF)": t_best, "OOF macro_f1 @0.5": f1s[np.where(thr_grid == 0.5)[0][0]],
                     "OOF macro_f1 @chosen": f1s.max(),
                     "VAL macro_f1 @0.5": f1_score(y_val, val_preds[name], average="macro"),
                     "VAL macro_f1 @chosen": f1_score(y_val, pv, average="macro"),
                     "VAL recall_yes @chosen": binary_report(y_val, pv)["recall_yes"],
                     "VAL precision_yes @chosen": binary_report(y_val, pv)["precision_yes"]})
thr_tab = save_table(pd.DataFrame(thr_rows).set_index("model"), "clf_threshold_tuning")
display(thr_tab.round(4))

fig, ax = plt.subplots(figsize=(7, 4))
for name, f1s in thr_curves.items():
    ax.plot(thr_grid, f1s, label=f"{name} (best t={chosen_thr[name]:.2f})")
ax.axvline(0.5, ls=":", c="gray"); ax.set_xlabel("decision threshold"); ax.set_ylabel("OOF Macro-F1 (training CV)")
ax.legend(); ax.grid(alpha=.3); ax.set_title("Macro-F1 vs. decision threshold")
fig.savefig(FIGURES / "clf_threshold_curves.png"); plt.show()

# %% [markdown]
# ## (d) Class imbalance – controlled interventions
# Each model keeps its tuned hyper-parameters; only the imbalance treatment changes.
# * **class weights** (`class_weight="balanced"`) – Logistic Regression;
# * **training-only random oversampling** (minority duplicated to 1:1 inside `fit`, i.e. only in the training fold) – all three models;
# * **NB prior adjustment** (uniform class priors) – Naive Bayes.

# %%
from sklearn.base import clone

def with_model_params(pipe, **kw):
    p = clone(pipe); p.set_params(**kw); return p

lr_best, nb_best, knn_best = final["LogReg"], final["NaiveBayes"], final["kNN"]
nb_model = nb_best.named_steps["model"]
nb_prior_kw = {"model__priors": [0.5, 0.5]} if isinstance(nb_model, GaussianNB) else {"model__class_prior": [0.5, 0.5]}

variants = {
    ("LogReg", "none"): with_model_params(lr_best, model__class_weight=None),
    ("LogReg", "class_weight=balanced"): with_model_params(lr_best, model__class_weight="balanced"),
    ("LogReg", "oversampling (train only)"): RandomOversampler(with_model_params(lr_best, model__class_weight=None), random_state=SEED),
    ("NaiveBayes", "none"): clone(nb_best),
    ("NaiveBayes", "uniform priors"): with_model_params(nb_best, **nb_prior_kw),
    ("NaiveBayes", "oversampling (train only)"): RandomOversampler(clone(nb_best), random_state=SEED),
    ("kNN", "none"): clone(knn_best),
    ("kNN", "oversampling (train only)"): RandomOversampler(clone(knn_best), random_state=SEED),
}
imb_rows = []
for (m, v), est in variants.items():
    cv = cross_validate(est, X_train, y_train, cv=skf, scoring={"macro_f1": "f1_macro"}, n_jobs=-1)
    est.fit(X_train, y_train)
    p = est.predict(X_val); s = scores_of(est, X_val)
    rep = binary_report(y_val, p, s)
    imb_rows.append({"model": m, "intervention": v, "cv_macro_f1": cv["test_macro_f1"].mean(),
                     **{k: rep[k] for k in ["accuracy", "macro_f1", "recall_no", "recall_yes",
                                            "precision_yes", "f1_yes", "roc_auc", "pr_auc", "FN", "FP"]}})
imb = save_table(pd.DataFrame(imb_rows).set_index(["model", "intervention"]), "clf_imbalance")
display(imb.round(4))

# %%
fig, ax = plt.subplots(figsize=(11, 4))
lab = [f"{m}\n{v}" for m, v in imb.index]
x = np.arange(len(imb)); w = .27
ax.bar(x - w, imb["accuracy"], w, label="accuracy")
ax.bar(x, imb["macro_f1"], w, label="Macro-F1")
ax.bar(x + w, imb["recall_yes"], w, label="recall (yes)")
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylim(0, 1); ax.legend(); ax.grid(axis="y", alpha=.3)
ax.set_title("Imbalance interventions – validation set (Dummy: accuracy %.3f, recall(yes) 0)" % val_tab.loc["Dummy (majority)", "accuracy"])
fig.savefig(FIGURES / "clf_imbalance.png"); plt.show()

# %%
# Validation metrics of the finalised candidates = tuned hyper-parameters + OOF-chosen threshold
tuned_rows = []
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, name in zip(axes, searches):
    pv = (val_scores[name] >= chosen_thr[name]).astype(int)
    tuned_rows.append({"model": name, "threshold": chosen_thr[name], **binary_report(y_val, pv, val_scores[name])})
    ConfusionMatrixDisplay(confusion_matrix(y_val, pv), display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"{name} (t={chosen_thr[name]:.2f})")
fig.suptitle("Confusion matrices – validation set, OOF-chosen thresholds")
fig.savefig(FIGURES / "clf_confusion_matrices_tuned_threshold.png"); plt.show()
display(save_table(pd.DataFrame(tuned_rows).set_index("model"), "clf_validation_metrics_tuned_threshold").round(4))

# %% [markdown]
# **Finalised-candidate rule (fixed before looking at validation results):** a candidate is
# (hyper-parameters with the best CV Macro-F1) + (decision threshold maximising out-of-fold Macro-F1 on the
# training partition). The strongest non-tree model is the one with the highest **OOF** Macro-F1 at its chosen threshold.

# %% [markdown]
# ## (e) Error analysis on validation examples

# %%
cand = thr_tab["OOF macro_f1 @chosen"].idxmax()
est = final[cand]
print("finalised candidate for error analysis:", cand, "threshold", chosen_thr[cand])
s = val_scores[cand]; p = (s >= chosen_thr[cand]).astype(int)
ev = X_val.copy(); ev["y_true"] = y_val.values; ev["p_yes"] = s; ev["y_pred"] = p
ev["error"] = np.select([(ev.y_true == 1) & (ev.y_pred == 0), (ev.y_true == 0) & (ev.y_pred == 1)], ["FN", "FP"], "correct")
print(ev["error"].value_counts())

# %%
# 20 most confident errors (10 FN with the lowest p_yes, 10 FP with the highest p_yes)
fn = ev[ev.error == "FN"].nsmallest(10, "p_yes")
fp = ev[ev.error == "FP"].nlargest(10, "p_yes")
mis = pd.concat([fn, fp])
save_table(mis.reset_index().rename(columns={"index": "row_id"}), "clf_misclassified_examples", index=False, floatfmt="%.3f")
mis

# %%
# Error patterns by input characteristics (validation set): error rate and composition per group
ev["prev_contacted"] = np.where(ev["previous"] > 0, "yes", "no")
ev["balance_band"] = pd.cut(ev["balance"], [-np.inf, 0, 500, 2000, np.inf], labels=["<=0", "0-500", "500-2000", ">2000"])
ev["campaign_band"] = pd.cut(ev["campaign"], [0, 1, 3, 6, np.inf], labels=["1", "2-3", "4-6", ">6"])
grp_rows = []
for col in ["poutcome", "contact", "month", "housing", "loan", "prev_contacted", "balance_band", "campaign_band", "job"]:
    for val, g in ev.groupby(ev[col].astype(object).fillna("missing").astype(str)):
        grp_rows.append({"feature": col, "value": val, "n": len(g), "pos_rate": g.y_true.mean(),
                         "mean_p_yes": g.p_yes.mean(),
                         "FN_rate_among_pos": (g.error == "FN").sum() / max(g.y_true.sum(), 1),
                         "FP_rate_among_neg": (g.error == "FP").sum() / max((g.y_true == 0).sum(), 1),
                         "share_of_all_FN": (g.error == "FN").sum() / (ev.error == "FN").sum()})
grp = save_table(pd.DataFrame(grp_rows).set_index(["feature", "value"]), "clf_error_by_group")
grp.round(3)

# %%
# Numeric profile: true positives vs false negatives, true negatives vs false positives
ev["outcome"] = np.select([(ev.y_true == 1) & (ev.y_pred == 1), ev.error == "FN", ev.error == "FP"], ["TP", "FN", "FP"], "TN")
prof = ev.groupby("outcome")[["age", "balance", "day", "campaign", "previous", "pdays", "p_yes"]].median()
prof["n"] = ev.outcome.value_counts()
save_table(prof, "clf_error_numeric_profile", floatfmt="%.3f")
prof

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for o, c in (("TP", "#55A868"), ("FN", "#C44E52")):
    axes[0].hist(ev.loc[ev.outcome == o, "p_yes"], bins=40, alpha=.6, label=o, color=c, density=True)
for o, c in (("TN", "#4C72B0"), ("FP", "#DD8452")):
    axes[1].hist(ev.loc[ev.outcome == o, "p_yes"], bins=40, alpha=.6, label=o, color=c, density=True)
for ax, t in zip(axes, ("actual 'yes'", "actual 'no'")):
    ax.axvline(chosen_thr[cand], ls='--', c='k', lw=1); ax.set_xlabel("predicted P(yes)"); ax.set_title(f"{cand}: score distribution, {t}"); ax.legend()
fig.savefig(FIGURES / "clf_error_score_distributions.png"); plt.show()

# %%
# Persist choices for the tree-ensemble and model-selection notebooks
save_json({"best_params": {n: {k: (repr(v) if hasattr(v, "fit") else v) for k, v in best[n].best_params_.items()} for n in best},
           "cv_best_macro_f1": {n: best[n].best_score_ for n in best},
           "chosen_thresholds_oof": chosen_thr,
           "strongest_non_tree": cand,
           "selection_rule": "best CV Macro-F1 hyper-parameters + threshold maximising OOF Macro-F1"}, "clf_summary")
print("strongest non-tree model (OOF Macro-F1 at chosen threshold):", cand)
