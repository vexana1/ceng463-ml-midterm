# %% [markdown]
# # Question 4 – Decision Trees, Bagging, and Boosting
# Same classification task, fixed split and protocol as the classification notebook: hyper-parameters by 5-fold stratified CV on the training
# partition (Macro-F1), decision threshold chosen on out-of-fold training predictions, validation partition for
# reporting, permutation importance and plots. The test partition is not loaded.
# Reference model: the strongest classical (non-tree) classifier (Logistic Regression with its OOF threshold).

# %%
import sys, time, warnings, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, accuracy_score, average_precision_score

from src.config import SEED, FIGURES, CV_FOLDS, ROOT
from src.data import load_bank_split
from src.pipeline import make_model_pipeline
from src.utils import save_table, save_json, load_json, binary_report

pd.set_option("display.width", 180); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
MODELS_DIR = ROOT / "results" / "models"; MODELS_DIR.mkdir(parents=True, exist_ok=True)

d = load_bank_split()
X_train, y_train, X_val, y_val = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
THR_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)

def tree_pipe(model):
    return make_model_pipeline(model, scale=False)   # trees: imputation + one-hot, no scaling

def run_grid(name, pipe, grid):
    t = time.time()
    gs = GridSearchCV(pipe, grid, cv=skf, scoring=SCORING, refit="macro_f1", n_jobs=-1, return_train_score=True)
    gs.fit(X_train, y_train)
    r = pd.DataFrame(gs.cv_results_)
    out = r[[c for c in r.columns if c.startswith("param_")]].rename(columns=lambda c: c.replace("param_model__", ""))
    for m in SCORING:
        out[f"cv_{m}"] = r[f"mean_test_{m}"]; out[f"cv_{m}_std"] = r[f"std_test_{m}"]
    out["train_macro_f1"] = r["mean_train_macro_f1"]; out["fit_s"] = r["mean_fit_time"]
    out = out.sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
    save_table(out, f"trees_grid_{name}", index=False)
    print(f"{name:14s} best CV Macro-F1 {gs.best_score_:.4f}  {gs.best_params_}  ({time.time()-t:.0f}s, {len(out)} configs)")
    return gs, out

# %% [markdown]
# ## (b) Single decision tree: Gini vs. entropy, depth, leaf size, cost-complexity pruning, class weights

# %%
dt_gs, dt_tab = run_grid("DecisionTree", tree_pipe(DecisionTreeClassifier(random_state=SEED)), {
    "model__criterion": ["gini", "entropy"],
    "model__max_depth": [3, 5, 7, 9, 12, None],
    "model__min_samples_leaf": [1, 10, 50, 100],
    "model__ccp_alpha": [0.0, 1e-4, 1e-3],
    "model__class_weight": [None, "balanced"],
})
dt_tab.head(10).round(4)

# %%
# Gini vs entropy: best configuration of each criterion, and depth curves for both
crit = dt_tab.loc[dt_tab.groupby("criterion")["cv_macro_f1"].idxmax()]
save_table(crit.set_index("criterion"), "trees_dt_gini_vs_entropy")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for c, g in dt_tab[(dt_tab.min_samples_leaf == 1) & (dt_tab.ccp_alpha == 0.0) & (dt_tab.class_weight == "balanced")].groupby("criterion"):
    g = g.assign(depth=g.max_depth.fillna(30).astype(int)).sort_values("depth")
    axes[0].plot(g.depth, g.cv_macro_f1, "o-", label=f"{c} – CV"); axes[0].plot(g.depth, g.train_macro_f1, "x--", label=f"{c} – training")
axes[0].set_xlabel("max_depth (30 = unlimited)"); axes[0].set_title("Tree depth (min_samples_leaf=1, no pruning, balanced)")
for leaf, g in dt_tab[(dt_tab.criterion == dt_gs.best_params_["model__criterion"]) & (dt_tab.ccp_alpha == 0.0) & (dt_tab.class_weight == "balanced")].groupby("min_samples_leaf"):
    g = g.assign(depth=g.max_depth.fillna(30).astype(int)).sort_values("depth")
    axes[1].plot(g.depth, g.cv_macro_f1, "o-", label=f"min_samples_leaf={leaf}")
axes[1].set_xlabel("max_depth (30 = unlimited)"); axes[1].set_title("Leaf size regularises deep trees (CV)")
for ax in axes: ax.set_ylabel("Macro-F1"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.savefig(FIGURES / "trees_dt_complexity.png"); plt.show()

# %%
# A small, readable tree (depth 3) for interpretation of decision paths
small = tree_pipe(DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED)).fit(X_train, y_train)
fnames = [n.replace("num__", "").replace("cat__", "") for n in small.named_steps["prep"].get_feature_names_out()]
fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(small.named_steps["model"], feature_names=fnames, class_names=["no", "yes"], filled=True,
          impurity=True, proportion=False, rounded=True, fontsize=9, ax=ax)
ax.set_title("Depth-3 decision tree (class_weight=balanced; values are class-weighted sample sums)")
fig.savefig(FIGURES / "trees_small_tree.png"); plt.show()
rules = export_text(small.named_steps["model"], feature_names=fnames, show_weights=True)
(ROOT / "results" / "trees_small_tree_rules.txt").write_text(rules)
print(rules)

# %%
# Decision paths: every leaf of the small tree with its rule, size, and validation outcome rate
tm = small.named_steps["model"]
Ztr = small.named_steps["prep"].transform(X_train); Zva = small.named_steps["prep"].transform(X_val)
leaf_tr, leaf_va = tm.apply(Ztr), tm.apply(Zva)
t = tm.tree_
def path_to(leaf):
    parent = {c: (i, "<=") for i, c in enumerate(t.children_left) if c != -1}
    parent.update({c: (i, ">") for i, c in enumerate(t.children_right) if c != -1})
    conds, node = [], leaf
    while node in parent:
        p, op = parent[node]; conds.append(f"{fnames[t.feature[p]]} {op} {t.threshold[p]:.2f}"); node = p
    return " AND ".join(reversed(conds))
rows = []
for leaf in np.unique(leaf_tr):
    rows.append({"leaf": leaf, "rule": path_to(leaf), "n_train": int((leaf_tr == leaf).sum()),
                 "train_yes_rate": y_train.values[leaf_tr == leaf].mean(),
                 "n_val": int((leaf_va == leaf).sum()),
                 "val_yes_rate": y_val.values[leaf_va == leaf].mean() if (leaf_va == leaf).any() else np.nan,
                 "predicted": ["no", "yes"][int(t.value[leaf][0].argmax())]})
paths = save_table(pd.DataFrame(rows).sort_values("train_yes_rate", ascending=False), "trees_small_tree_paths", index=False)
paths

# %% [markdown]
# ## (c) Random Forest: number of trees, depth, max_features

# %%
rf_gs, rf_tab = run_grid("RandomForest", tree_pipe(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)), {
    "model__max_depth": [8, 16, None],
    "model__max_features": ["sqrt", 0.3, 0.6],
    "model__min_samples_leaf": [1, 5],
    "model__class_weight": [None, "balanced_subsample"],
})
rf_tab.head(10).round(4)

# %%
# Training vs validation behaviour as each factor varies (others at their tuned values)
bp = {k.replace("model__", ""): v for k, v in rf_gs.best_params_.items()}
def rf_with(**kw):
    p = dict(bp, n_estimators=200); p.update(kw)
    return tree_pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1, **p))
def tr_val_scores(est, thr=0.5):
    est.fit(X_train, y_train)
    pt, pv = est.predict_proba(X_train)[:, 1], est.predict_proba(X_val)[:, 1]
    return (f1_score(y_train, pt >= thr, average="macro"), f1_score(y_val, pv >= thr, average="macro"), pv)

rf_study = []
for n in [10, 25, 50, 100, 200, 400]:
    a, b, _ = tr_val_scores(rf_with(n_estimators=n)); rf_study.append({"factor": "n_estimators", "value": n, "train_macro_f1": a, "val_macro_f1": b})
for md in [2, 4, 8, 12, 16, 24, None]:
    a, b, _ = tr_val_scores(rf_with(max_depth=md)); rf_study.append({"factor": "max_depth", "value": md if md else 99, "train_macro_f1": a, "val_macro_f1": b})

# max_features: accuracy AND correlation between the trees' predicted probabilities on validation
for mf in [1, "sqrt", 0.3, 0.6, 1.0]:
    est = rf_with(max_features=mf)
    a, b, _ = tr_val_scores(est)
    Zv = est.named_steps["prep"].transform(X_val)
    P = np.array([tr.predict_proba(Zv)[:, 1] for tr in est.named_steps["model"].estimators_[:60]])
    C = np.corrcoef(P); mean_corr = C[np.triu_indices_from(C, 1)].mean()
    single = np.mean([f1_score(y_val, p >= 0.5, average="macro") for p in P])
    rf_study.append({"factor": "max_features", "value": str(mf), "train_macro_f1": a, "val_macro_f1": b,
                     "mean_pairwise_tree_corr": mean_corr, "mean_single_tree_val_macro_f1": single})
rf_study = save_table(pd.DataFrame(rf_study), "trees_rf_factor_study", index=False)
rf_study.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for ax, f in zip(axes, ["n_estimators", "max_depth", "max_features"]):
    g = rf_study[rf_study.factor == f]
    x = range(len(g)); ax.plot(x, g.train_macro_f1, "o--", label="training"); ax.plot(x, g.val_macro_f1, "s-", label="validation")
    if f == "max_features":
        ax2 = ax.twinx(); ax2.plot(x, g.mean_pairwise_tree_corr, "^:", c="gray", label="mean tree correlation"); ax2.set_ylabel("tree correlation")
        ax2.legend(loc="lower right", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels([("None" if v in (99, "99") else v) for v in g.value]); ax.set_xlabel(f)
    ax.set_ylabel("Macro-F1 (threshold 0.5)"); ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=.3)
fig.suptitle("Random Forest: training vs validation behaviour")
fig.savefig(FIGURES / "trees_rf_factors.png"); plt.show()

# %% [markdown]
# ## (d) Boosting: AdaBoost and Gradient Boosting – number of estimators and learning rate

# %%
ada_gs, ada_tab = run_grid("AdaBoost", tree_pipe(AdaBoostClassifier(random_state=SEED)), {
    "model__n_estimators": [50, 100, 200, 400],
    "model__learning_rate": [0.05, 0.1, 0.5, 1.0],
    "model__estimator": [DecisionTreeClassifier(max_depth=1), DecisionTreeClassifier(max_depth=2)],
})
gb_gs, gb_tab = run_grid("GradientBoosting", tree_pipe(GradientBoostingClassifier(random_state=SEED)), {
    "model__n_estimators": [100, 200, 400],
    "model__learning_rate": [0.03, 0.1, 0.3],
    "model__max_depth": [2, 3],
    "model__subsample": [1.0],
})
display(ada_tab.head(6).round(4)); display(gb_tab.head(6).round(4))

# %%
# Performance vs ensemble size for several learning rates (staged predictions; training and validation)
def staged_curves(make, lrs, n_max):
    out = {}
    for lr in lrs:
        est = make(lr, n_max).fit(X_train, y_train)
        prep, mdl = est.named_steps["prep"], est.named_steps["model"]
        Zt, Zv = prep.transform(X_train), prep.transform(X_val)
        # threshold-free metric (PR-AUC): AdaBoost probabilities are compressed around 0.5, so any fixed
        # threshold would make the curves meaningless; PR-AUC compares all stages and both models fairly
        tr = [average_precision_score(y_train, p[:, 1]) for p in mdl.staged_predict_proba(Zt)]
        va = [average_precision_score(y_val, p[:, 1]) for p in mdl.staged_predict_proba(Zv)]
        out[lr] = (np.array(tr), np.array(va))
    return out

gb_md = gb_gs.best_params_["model__max_depth"]
gb_curves = staged_curves(lambda lr, n: tree_pipe(GradientBoostingClassifier(n_estimators=n, learning_rate=lr, max_depth=gb_md, random_state=SEED)),
                          [0.03, 0.1, 0.3, 1.0], 600)
ada_est = ada_gs.best_params_["model__estimator"]
ada_curves = staged_curves(lambda lr, n: tree_pipe(AdaBoostClassifier(estimator=clone(ada_est), n_estimators=n, learning_rate=lr, random_state=SEED)),
                           [0.05, 0.1, 0.5, 1.0], 600)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, (title, curves) in zip(axes, [("Gradient Boosting", gb_curves), ("AdaBoost", ada_curves)]):
    for lr, (tr, va) in curves.items():
        l, = ax.plot(np.arange(1, len(va) + 1), va, label=f"lr={lr} validation")
        ax.plot(np.arange(1, len(tr) + 1), tr, ls="--", lw=.8, color=l.get_color(), label=f"lr={lr} training")
    ax.set_xscale("log"); ax.set_xlabel("number of estimators (boosting stage)"); ax.set_ylabel("PR-AUC (average precision)")
    ax.set_title(title); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
fig.savefig(FIGURES / "trees_boosting_stages.png"); plt.show()

# %% [markdown]
# ## (a, e) Final comparison: Macro-F1, accuracy, training/inference time

# %%
clf_sum = load_json("clf_summary")
lr_ref = joblib.load(MODELS_DIR / "clf_LogReg.joblib")
final = {
    f"LogReg (reference)": clone(lr_ref),
    "DecisionTree": dt_gs.best_estimator_,
    "RandomForest": rf_gs.best_estimator_,
    "AdaBoost": ada_gs.best_estimator_,
    "GradientBoosting": gb_gs.best_estimator_,
}
rows, thresholds, val_proba = [], {}, {}
for name, est in final.items():
    oof = cross_val_predict(est, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    f1s = [f1_score(y_train, oof >= t, average="macro") for t in THR_GRID]
    thr = float(THR_GRID[int(np.argmax(f1s))]); thresholds[name] = thr
    cv = cross_validate(est, X_train, y_train, cv=skf, scoring={"macro_f1": "f1_macro"}, n_jobs=-1)
    t0 = time.time(); est.fit(X_train, y_train); fit_s = time.time() - t0
    t0 = time.time(); pv = est.predict_proba(X_val)[:, 1]; inf_s = time.time() - t0
    val_proba[name] = pv
    rep = binary_report(y_val, (pv >= thr).astype(int), pv)
    rows.append({"model": name, "cv_macro_f1@0.5": cv["test_macro_f1"].mean(), "cv_macro_f1_std": cv["test_macro_f1"].std(),
                 "threshold (OOF)": thr, "oof_macro_f1@thr": max(f1s),
                 "val_macro_f1@thr": rep["macro_f1"], "val_accuracy@thr": rep["accuracy"],
                 "val_macro_f1@0.5": f1_score(y_val, pv >= 0.5, average="macro"),
                 "val_accuracy@0.5": accuracy_score(y_val, pv >= 0.5),
                 "val_recall_yes@thr": rep["recall_yes"], "val_roc_auc": rep["roc_auc"], "val_pr_auc": rep["pr_auc"],
                 "train_time_s": fit_s, "inference_time_ms_per_1k": 1000 * inf_s / len(X_val) * 1000})
    if name != "LogReg (reference)":
        joblib.dump(est, MODELS_DIR / f"trees_{name}.joblib")
comp = save_table(pd.DataFrame(rows).set_index("model"), "trees_final_comparison")
comp.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
c = comp.copy(); idx = np.arange(len(c))
axes[0].bar(idx - .2, c["val_macro_f1@thr"], .4, label="Macro-F1 (OOF threshold)"); axes[0].bar(idx + .2, c["val_accuracy@thr"], .4, label="Accuracy")
axes[0].set_ylim(0.5, 1); axes[0].legend(fontsize=8); axes[0].set_title("Validation performance")
axes[1].bar(idx, c["train_time_s"]); axes[1].set_yscale("log"); axes[1].set_title("Training time (s, log)")
axes[2].bar(idx, c["inference_time_ms_per_1k"]); axes[2].set_yscale("log"); axes[2].set_title("Inference time (ms per 1,000 rows, log)")
for ax in axes: ax.set_xticks(idx); ax.set_xticklabels(c.index, rotation=25, ha="right", fontsize=8); ax.grid(axis="y", alpha=.3)
fig.savefig(FIGURES / "trees_comparison.png"); plt.show()

# %% [markdown]
# ## (e) Feature importance: built-in (impurity, MDI) vs. permutation importance on validation data
# Built-in importance is defined on the one-hot/indicator columns; it is summed back to the original input column.
# Permutation importance permutes the **original** columns of the validation set (Macro-F1 at the OOF threshold,
# 10 repeats), so the two are comparable per input attribute.

# %%
orig_cols = list(X_train.columns)
def mdi_by_original(est):
    names = est.named_steps["prep"].get_feature_names_out()
    imp = est.named_steps["model"].feature_importances_
    agg = {}
    for n, v in zip(names, imp):
        base = n.split("__", 1)[1]
        col = next((c for c in sorted(orig_cols, key=len, reverse=True) if base == c or base.startswith(c + "_") or base == f"missingindicator_{c}"), base)
        agg[col] = agg.get(col, 0) + v
    return pd.Series(agg)

class Thresholded:
    """Scorer helper: Macro-F1 at a fixed threshold."""
    def __init__(self, thr): self.thr = thr
    def __call__(self, est, X, y): return f1_score(y, est.predict_proba(X)[:, 1] >= self.thr, average="macro")

imp_rows = {}
for name in ["DecisionTree", "RandomForest", "GradientBoosting", "AdaBoost"]:
    est = final[name]
    pi = permutation_importance(est, X_val, y_val, scoring=Thresholded(thresholds[name]), n_repeats=10, random_state=SEED, n_jobs=-1)
    imp_rows[(name, "MDI (built-in)")] = mdi_by_original(est).reindex(orig_cols).fillna(0)
    imp_rows[(name, "permutation mean")] = pd.Series(pi.importances_mean, index=orig_cols)
    imp_rows[(name, "permutation std")] = pd.Series(pi.importances_std, index=orig_cols)
imp = pd.DataFrame(imp_rows)
save_table(imp, "trees_feature_importance")
imp.round(4)

# %%
fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
order = imp[("RandomForest", "permutation mean")].sort_values().index
for ax, name in zip(axes, ["DecisionTree", "RandomForest", "GradientBoosting", "AdaBoost"]):
    mdi = imp[(name, "MDI (built-in)")].reindex(order); pm = imp[(name, "permutation mean")].reindex(order)
    ps = imp[(name, "permutation std")].reindex(order)
    y = np.arange(len(order))
    ax.barh(y - .2, mdi / mdi.sum(), .4, label="MDI (normalised)")
    ax.barh(y + .2, pm / max(pm.clip(lower=0).sum(), 1e-12), .4, xerr=ps / max(pm.clip(lower=0).sum(), 1e-12), label="permutation (normalised)")
    ax.set_yticks(y); ax.set_yticklabels(order); ax.set_title(name); ax.axvline(0, c="k", lw=.5)
axes[0].legend(fontsize=8)
fig.suptitle("Built-in (impurity) vs permutation importance on validation data")
fig.savefig(FIGURES / "trees_feature_importance.png"); plt.show()

# %%
# Controlled demonstration of a misleading-importance case: add a pure-noise continuous column
# (high cardinality, no signal) and compare MDI vs permutation importance for a Random Forest.
from src.pipeline import make_preprocessor
from src.data import NUMERIC, CATEGORICAL
from sklearn.pipeline import Pipeline
rng = np.random.RandomState(SEED)
Xtr_n, Xva_n = X_train.copy(), X_val.copy()
Xtr_n["noise"] = rng.randn(len(Xtr_n)); Xva_n["noise"] = rng.randn(len(Xva_n))
rf_noise = Pipeline([("prep", make_preprocessor(scale=False, numeric=NUMERIC + ["noise"], categorical=CATEGORICAL)),
                     ("model", clone(final["RandomForest"].named_steps["model"]))]).fit(Xtr_n, y_train)
orig_cols_n = orig_cols + ["noise"]
names = rf_noise.named_steps["prep"].get_feature_names_out(); mdi_raw = rf_noise.named_steps["model"].feature_importances_
mdi_noise = {c: sum(v for n, v in zip(names, mdi_raw) if n.split("__", 1)[1] == c or n.split("__", 1)[1].startswith(c + "_")
                    or n.split("__", 1)[1] == f"missingindicator_{c}") for c in orig_cols_n}
pi_n = permutation_importance(rf_noise, Xva_n, y_val, scoring=Thresholded(thresholds["RandomForest"]), n_repeats=10, random_state=SEED, n_jobs=-1)
noise_demo = pd.DataFrame({"MDI": pd.Series(mdi_noise), "permutation_mean": pd.Series(pi_n.importances_mean, index=orig_cols_n),
                           "permutation_std": pd.Series(pi_n.importances_std, index=orig_cols_n)})
noise_demo["MDI_rank"] = noise_demo.MDI.rank(ascending=False).astype(int)
noise_demo["perm_rank"] = noise_demo.permutation_mean.rank(ascending=False).astype(int)
noise_demo = save_table(noise_demo.sort_values("MDI", ascending=False), "trees_importance_noise_demo")
noise_demo.round(4)

# %%
save_json({"best_params": {n: {k: repr(v) for k, v in g.best_params_.items()} for n, g in
                           [("DecisionTree", dt_gs), ("RandomForest", rf_gs), ("AdaBoost", ada_gs), ("GradientBoosting", gb_gs)]},
           "thresholds_oof": thresholds}, "trees_summary")
