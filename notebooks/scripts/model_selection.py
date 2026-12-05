# %% [markdown]
# # Question 5 – Robustness, Statistical Comparison, and Model Selection
# Candidates are the finalised classical and tree-based models (hyper-parameters tuned by CV, decision threshold chosen on
# out-of-fold training predictions). Sections (a)–(d) use only training (CV / OOF) and validation data.
# Section (e) freezes everything, writes the frozen configuration to disk, and only then loads the test partition once.

# %%
import sys, time, warnings, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from src.config import SEED, FIGURES, CV_FOLDS, ROOT
from src.data import load_bank_split, NUMERIC, CATEGORICAL
from src.utils import save_table, save_json, load_json, binary_report

pd.set_option("display.width", 180); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
MODELS_DIR = ROOT / "results" / "models"

d = load_bank_split()                    # train + validation only
X_train, y_train, X_val, y_val = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

clf_sum, trees_sum = load_json("clf_summary"), load_json("trees_summary")
CANDIDATES = {
    "LogReg":           ("clf_LogReg.joblib",           clf_sum["chosen_thresholds_oof"]["LogReg"]),
    "NaiveBayes":       ("clf_NaiveBayes.joblib",       clf_sum["chosen_thresholds_oof"]["NaiveBayes"]),
    "DecisionTree":     ("trees_DecisionTree.joblib",     trees_sum["thresholds_oof"]["DecisionTree"]),
    "RandomForest":     ("trees_RandomForest.joblib",     trees_sum["thresholds_oof"]["RandomForest"]),
    "GradientBoosting": ("trees_GradientBoosting.joblib", trees_sum["thresholds_oof"]["GradientBoosting"]),
}
models = {n: joblib.load(MODELS_DIR / f) for n, (f, _) in CANDIDATES.items()}   # fitted on the training partition
THR = {n: t for n, (_, t) in CANDIDATES.items()}
pd.Series(THR, name="frozen decision threshold (OOF)")

# %% [markdown]
# ## (a) Cross-validation comparison: mean and standard deviation over folds

# %%
fold_rows, oof = [], {}
for name, est in models.items():
    o = np.zeros(len(y_train))
    for k, (tr, te) in enumerate(skf.split(X_train, y_train)):
        m = clone(est).fit(X_train.iloc[tr], y_train.iloc[tr])
        p = m.predict_proba(X_train.iloc[te])[:, 1]; o[te] = p; yt = y_train.iloc[te]
        fold_rows.append({"model": name, "fold": k, "macro_f1@thr": f1_score(yt, p >= THR[name], average="macro"),
                          "macro_f1@0.5": f1_score(yt, p >= 0.5, average="macro"),
                          "accuracy@thr": accuracy_score(yt, p >= THR[name]),
                          "roc_auc": roc_auc_score(yt, p), "pr_auc": average_precision_score(yt, p)})
    oof[name] = o
folds = pd.DataFrame(fold_rows)
cv_summary = folds.drop(columns="fold").groupby("model").agg(["mean", "std"])
cv_summary.columns = [f"{a}_{b}" for a, b in cv_summary.columns]
cv_summary = save_table(cv_summary.sort_values("macro_f1@thr_mean", ascending=False), "selection_cv_summary")
save_table(folds, "selection_cv_folds", index=False)
cv_summary.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
order = cv_summary.index.tolist()
for ax, m in zip(axes, ["macro_f1@thr", "pr_auc"]):
    data = [folds.loc[folds.model == n, m] for n in order]
    ax.boxplot(data, tick_labels=order, showmeans=True)
    for i, v in enumerate(data): ax.scatter(np.full(len(v), i + 1) + np.random.RandomState(i).uniform(-.08, .08, len(v)), v, s=12, c="k", alpha=.6)
    ax.set_title(f"{m} across the {CV_FOLDS} CV folds"); ax.tick_params(axis="x", rotation=20); ax.grid(alpha=.3)
fig.savefig(FIGURES / "selection_cv_folds.png"); plt.show()

# %% [markdown]
# ## (b) Controlled robustness study on validation data
# **Scenario (realistic for CRM data): values missing at random at increasing rates** – every input cell of the
# validation set is independently replaced by a missing value with probability *r* ∈ {0, 0.1, 0.2, 0.3, 0.5}.
# The same masks (5 repetitions per severity, fixed seeds) are applied to the same validation rows for all models;
# the models and thresholds stay frozen. A secondary scenario adds Gaussian noise to numeric attributes
# (σ = severity × training standard deviation).

# %%
SEVERITIES = [0.0, 0.1, 0.2, 0.3, 0.5]
N_REP = 5
cols = list(X_val.columns)
masks = {(r, k): np.random.RandomState(1000 * k + int(100 * r)).rand(*X_val.shape) < r for r in SEVERITIES for k in range(N_REP)}

def corrupt_missing(r, k):
    Xc = X_val.copy()
    m = masks[(r, k)]
    for j, c in enumerate(cols):
        if m[:, j].any():
            Xc[c] = Xc[c].astype(float if c in NUMERIC else object)
            Xc.loc[m[:, j], c] = np.nan
    return Xc

rob_rows = []
for r in SEVERITIES:
    for k in range(N_REP if r > 0 else 1):
        Xc = corrupt_missing(r, k)
        for name, est in models.items():
            p = est.predict_proba(Xc)[:, 1]
            rob_rows.append({"scenario": "missing values", "severity": r, "rep": k, "model": name,
                             "macro_f1": f1_score(y_val, p >= THR[name], average="macro"), "roc_auc": roc_auc_score(y_val, p)})

NOISE = [0.0, 0.25, 0.5, 1.0, 2.0]
sd = X_train[NUMERIC].std()
for s in NOISE:
    for k in range(N_REP if s > 0 else 1):
        Xc = X_val.copy()
        noise = np.random.RandomState(5000 + 1000 * k + int(100 * s)).randn(len(Xc), len(NUMERIC))
        Xc[NUMERIC] = Xc[NUMERIC].astype(float) + s * noise * sd.values
        for name, est in models.items():
            p = est.predict_proba(Xc)[:, 1]
            rob_rows.append({"scenario": "numeric noise", "severity": s, "rep": k, "model": name,
                             "macro_f1": f1_score(y_val, p >= THR[name], average="macro"), "roc_auc": roc_auc_score(y_val, p)})
rob = pd.DataFrame(rob_rows)
rob_summary = rob.groupby(["scenario", "model", "severity"])["macro_f1"].agg(["mean", "std"]).unstack("severity")
save_table(rob_summary, "selection_robustness")
rob_summary.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, sc, xlab in zip(axes, ["missing values", "numeric noise"], ["missing-value rate r", "noise σ (× training std)"]):
    g = rob[rob.scenario == sc].groupby(["model", "severity"])["macro_f1"].agg(["mean", "std"]).reset_index()
    for name, gg in g.groupby("model"):
        ax.errorbar(gg.severity, gg["mean"], yerr=gg["std"].fillna(0), marker="o", capsize=3, label=name)
    ax.set_xlabel(xlab); ax.set_ylabel("validation Macro-F1 (frozen threshold)"); ax.set_title(f"Robustness – {sc}")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.savefig(FIGURES / "selection_robustness.png"); plt.show()

# %%
# Robustness summary used later: relative Macro-F1 retained at r = 0.3 missing and area under the missing-value curve
base = rob[(rob.scenario == "missing values") & (rob.severity == 0)].set_index("model")["macro_f1"]
at30 = rob[(rob.scenario == "missing values") & (rob.severity == 0.3)].groupby("model")["macro_f1"].mean()
curve = rob[rob.scenario == "missing values"].groupby(["model", "severity"])["macro_f1"].mean().unstack()
auc_curve = pd.Series(np.trapezoid(curve.values, x=curve.columns.values, axis=1) / (max(SEVERITIES) - min(SEVERITIES)), index=curve.index)
rob_metric = pd.DataFrame({"clean_macro_f1": base, "macro_f1@30%missing": at30, "retained@30%": at30 / base,
                           "mean_macro_f1_over_curve": auc_curve})
save_table(rob_metric, "selection_robustness_summary")
rob_metric.round(4)

# %% [markdown]
# ## (c) Paired bootstrap confidence interval for a difference between two models
# * **Models compared:** the two best candidates by mean CV Macro-F1 (section a).
# * **Statistic:** Δ = Macro-F1(A) − Macro-F1(B) at the frozen thresholds.
# * **Sampling unit:** one client contact (one row). Each resample draws *n* rows with replacement and evaluates
#   **both** models on the **same** rows (paired), preserving the correlation between their errors.
# * **Resamples:** B = 5,000; percentile 95% interval. Done on the validation predictions and, as a check, on the
#   out-of-fold training predictions.

# %%
B = 5000
A_name, B_name = cv_summary.index[0], cv_summary.index[1]
print("A =", A_name, "| B =", B_name)

def macro_f1_fast(y, yhat):
    tp = np.sum((y == 1) & (yhat == 1)); fp = np.sum((y == 0) & (yhat == 1)); fn = np.sum((y == 1) & (yhat == 0)); tn = len(y) - tp - fp - fn
    f1p = 2 * tp / max(2 * tp + fp + fn, 1); f1n = 2 * tn / max(2 * tn + fn + fp, 1)
    return (f1p + f1n) / 2

def paired_bootstrap(y, pa, pb, B=B, seed=SEED):
    rng = np.random.RandomState(seed); n = len(y); d = np.empty(B)
    for b in range(B):
        i = rng.randint(0, n, n); d[b] = macro_f1_fast(y[i], pa[i]) - macro_f1_fast(y[i], pb[i])
    return d

pred_val = {n: (models[n].predict_proba(X_val)[:, 1] >= THR[n]).astype(int) for n in models}
pred_oof = {n: (oof[n] >= THR[n]).astype(int) for n in models}
yv, yt = y_val.values, y_train.values
boot_rows, dists = [], {}
for src, y, P in (("validation", yv, pred_val), ("OOF training", yt, pred_oof)):
    for other in [n for n in models if n != A_name]:
        dd = paired_bootstrap(y, P[A_name], P[other])
        obs = macro_f1_fast(y, P[A_name]) - macro_f1_fast(y, P[other])
        lo, hi = np.percentile(dd, [2.5, 97.5])
        boot_rows.append({"data": src, "A": A_name, "B": other, "n_rows": len(y), "B_resamples": B, "delta_observed": obs,
                          "ci95_low": lo, "ci95_high": hi, "P(delta<=0)": (dd <= 0).mean(), "CI_excludes_0": (lo > 0) or (hi < 0)})
        dists[(src, other)] = dd
boot = save_table(pd.DataFrame(boot_rows).set_index(["data", "B"]), "selection_paired_bootstrap")
boot.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, src in zip(axes, ["validation", "OOF training"]):
    dd = dists[(src, B_name)]; lo, hi = np.percentile(dd, [2.5, 97.5])
    ax.hist(dd, bins=60, color="#4C72B0", alpha=.8); ax.axvline(0, c="k", lw=1)
    ax.axvline(lo, c="r", ls="--"); ax.axvline(hi, c="r", ls="--", label=f"95% CI [{lo:.4f}, {hi:.4f}]")
    ax.set_title(f"{src}: Macro-F1({A_name}) − Macro-F1({B_name}), B={B}"); ax.set_xlabel("Δ Macro-F1"); ax.legend(fontsize=8)
fig.savefig(FIGURES / "selection_paired_bootstrap.png"); plt.show()

# %% [markdown]
# ## (d) Multi-criteria selection table and weight-sensitivity analysis
# Measured criteria: predictive performance (mean CV Macro-F1 at the frozen threshold), robustness (mean Macro-F1 over
# the missing-value curve), training time and inference time (measured below).
# **Judgement-based criteria (author's ordinal scores, 1 = worst … 5 = best) – to be justified in the report:**
# interpretability and implementation simplicity.

# %%
INTERPRETABILITY = {"LogReg": 5, "NaiveBayes": 4, "DecisionTree": 3, "RandomForest": 2, "GradientBoosting": 1}
SIMPLICITY       = {"LogReg": 5, "NaiveBayes": 5, "DecisionTree": 4, "RandomForest": 3, "GradientBoosting": 2}
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "training_cost": 0.075,
           "inference_cost": 0.075, "simplicity": 0.10}

cost_rows = []
for name, est in models.items():
    t0 = time.time(); clone(est).fit(X_train, y_train); fit_s = time.time() - t0
    t0 = time.time()
    for _ in range(5): est.predict_proba(X_val)
    inf_ms = 1000 * (time.time() - t0) / 5 / len(X_val) * 1000
    cost_rows.append({"model": name, "train_time_s": fit_s, "inference_ms_per_1k": inf_ms})
cost = pd.DataFrame(cost_rows).set_index("model")

raw = pd.DataFrame({
    "performance": cv_summary["macro_f1@thr_mean"],
    "robustness": rob_metric["mean_macro_f1_over_curve"],
    "interpretability": pd.Series(INTERPRETABILITY),
    "training_cost": cost["train_time_s"],
    "inference_cost": cost["inference_ms_per_1k"],
    "simplicity": pd.Series(SIMPLICITY),
}).loc[list(models)]

def normalise(df):
    n = pd.DataFrame(index=df.index)
    for c in df.columns:
        v = np.log10(df[c]) if c in ("training_cost", "inference_cost") else df[c]
        n[c] = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else 1.0
        if c in ("training_cost", "inference_cost"):
            n[c] = 1 - n[c]          # lower cost = better
    return n

norm = normalise(raw)
w = pd.Series(WEIGHTS)
score = (norm[w.index] * w).sum(1).sort_values(ascending=False)
mc = raw.copy(); mc.columns = [f"{c} (raw)" for c in mc.columns]
mc = mc.join(norm.add_suffix(" (norm.)")); mc["weighted_score"] = score; mc["rank"] = score.rank(ascending=False).astype(int)
mc = save_table(mc.sort_values("rank"), "selection_multicriteria")
selected = score.idxmax()
print("weights:", WEIGHTS); print("selected model:", selected)
mc.round(3)

# %%
# Sensitivity 1: one-at-a-time – scale each weight by ×0, ×0.5, ×1.5, ×2 and renormalise
sens_rows = []
for crit in w.index:
    for f in [0.0, 0.5, 1.5, 2.0]:
        ww = w.copy(); ww[crit] *= f; ww /= ww.sum()
        s = (norm[ww.index] * ww).sum(1)
        sens_rows.append({"criterion": crit, "factor": f, "winner": s.idxmax(), "winner_score": s.max(),
                          "runner_up": s.sort_values().index[-2], "margin": s.max() - s.sort_values().iloc[-2]})
# Sensitivity 2: a few named weighting philosophies
named = {"performance only": {"performance": 1},
         "performance + robustness": {"performance": .6, "robustness": .4},
         "equal weights": {c: 1 for c in w.index},
         "deployment-oriented": {"performance": .3, "robustness": .2, "training_cost": .15, "inference_cost": .15, "simplicity": .2},
         "explainability-oriented": {"performance": .3, "robustness": .1, "interpretability": .4, "simplicity": .2}}
for lab, dct in named.items():
    ww = pd.Series({c: dct.get(c, 0) for c in w.index}, dtype=float); ww /= ww.sum()
    s = (norm[ww.index] * ww).sum(1)
    sens_rows.append({"criterion": f"scheme: {lab}", "factor": np.nan, "winner": s.idxmax(), "winner_score": s.max(),
                      "runner_up": s.sort_values().index[-2], "margin": s.max() - s.sort_values().iloc[-2]})
sens = save_table(pd.DataFrame(sens_rows), "selection_weight_sensitivity", index=False)

# Sensitivity 3: 10,000 random weight vectors from a Dirichlet distribution centred on the chosen weights
rng = np.random.RandomState(SEED)
W = rng.dirichlet(20 * w.values, size=10_000)
wins = pd.Series(norm[w.index].values.dot(W.T).argmax(0)).map(dict(enumerate(norm.index))).value_counts(normalize=True)
W_u = rng.dirichlet(np.ones(len(w)), size=10_000)
wins_u = pd.Series(norm[w.index].values.dot(W_u.T).argmax(0)).map(dict(enumerate(norm.index))).value_counts(normalize=True)
win_freq = save_table(pd.DataFrame({"P(win) - Dirichlet around chosen weights": wins,
                                    "P(win) - uniform random weights": wins_u}).fillna(0), "selection_weight_win_frequency")
display(sens.round(3)); display(win_freq.round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
names_ = list(norm.index)
for name in names_:
    vals = [((norm[w.index] * (lambda ww: ww / ww.sum())(w.copy().where(w.index != crit, w[crit] * f))).sum(1))[name]
            for crit in ["performance"] for f in np.linspace(0, 3, 31)]
    axes[0].plot(np.linspace(0, 3, 31) * w["performance"], vals, label=name)
axes[0].axvline(w["performance"], ls="--", c="gray", label="chosen weight (before renorm.)")
axes[0].set_xlabel("weight on predictive performance (others fixed, then renormalised)"); axes[0].set_ylabel("weighted score")
axes[0].set_title("Sensitivity of the ranking to the performance weight"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
win_freq.plot.bar(ax=axes[1]); axes[1].set_ylabel("share of weight vectors where the model wins")
axes[1].set_title("Random-weight sensitivity (10,000 draws)"); axes[1].tick_params(axis="x", rotation=20); axes[1].legend(fontsize=8)
fig.savefig(FIGURES / "selection_weight_sensitivity.png"); plt.show()

# %% [markdown]
# ## (e) Freeze, then a single evaluation on the untouched test partition
# The frozen configuration (models fitted on the training partition, thresholds, selection rule, weights, selected
# model) is written to `results/selection_frozen_config.json` **before** the test data are loaded. No change is made after.

# %%
frozen = {
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "candidates": {n: {"model_file": CANDIDATES[n][0], "threshold": THR[n],
                       "sha256_of_model_file": hashlib.sha256((MODELS_DIR / CANDIDATES[n][0]).read_bytes()).hexdigest()[:16]}
                   for n in models},
    "selection_rule": "maximise weighted multi-criteria score (normalised criteria) with the weights below",
    "weights": WEIGHTS, "interpretability_scores": INTERPRETABILITY, "simplicity_scores": SIMPLICITY,
    "selected_model": selected,
}
save_json(frozen, "selection_frozen_config")
print(json.dumps(frozen, indent=1))

# %%
# ---- the only place in the project where the test partition is loaded ----
dt_ = load_bank_split(include_test=True)
X_test, y_test = dt_["X_test"], dt_["y_test"]
print("test partition:", X_test.shape, "positive rate %.4f" % y_test.mean())
test_rows, test_pred = [], {}
for name, est in models.items():
    p = est.predict_proba(X_test)[:, 1]; yhat = (p >= THR[name]).astype(int); test_pred[name] = yhat
    test_rows.append({"model": name, "selected": name == selected, "threshold": THR[name],
                      "val_macro_f1": f1_score(y_val, pred_val[name], average="macro"),
                      **{f"test_{k}": v for k, v in binary_report(y_test, yhat, p).items()}})
test_tab = save_table(pd.DataFrame(test_rows).set_index("model"), "selection_test_results")
test_tab.round(4)

# %%
fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
for ax, (name, yhat) in zip(axes, test_pred.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, yhat), display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(name + (" (selected)" if name == selected else ""), fontsize=10)
fig.suptitle("Final, single test-set evaluation of all frozen candidates")
fig.savefig(FIGURES / "selection_test_confusion_matrices.png"); plt.show()

# %%
# Paired bootstrap on the test predictions as well (selected vs. each other candidate), for the uncertainty of the final claim
yte = y_test.values; trows = []
for other in [n for n in models if n != selected]:
    dd = paired_bootstrap(yte, test_pred[selected], test_pred[other])
    lo, hi = np.percentile(dd, [2.5, 97.5])
    trows.append({"A (selected)": selected, "B": other, "delta_observed": macro_f1_fast(yte, test_pred[selected]) - macro_f1_fast(yte, test_pred[other]),
                  "ci95_low": lo, "ci95_high": hi, "CI_excludes_0": (lo > 0) or (hi < 0)})
save_table(pd.DataFrame(trows).set_index("B"), "selection_test_bootstrap").round(4)
