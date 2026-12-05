# %% [markdown]
# # Question 1 – Data Preparation, Leakage, and Experimental Design
# Dataset: UCI Bank Marketing (`bank-full.csv`, Moro et al., 2011). Target `y`: client subscribed a term deposit (yes/no).

# %%
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.config import SEED, TABLES, FIGURES, CV_FOLDS, SPLITS_DIR
from src.data import (load_bank_raw, clean_bank, make_split, save_split, load_bank_split,
                      NUMERIC, CATEGORICAL, TARGET)
from src.pipeline import make_preprocessor, make_model_pipeline

pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})

from src.utils import save_table

# %% [markdown]
# ## (a) Dataset description and audit

# %%
raw = load_bank_raw()
print("shape:", raw.shape)
print(raw.dtypes)
raw.head()

# %%
cls = raw[TARGET].value_counts().to_frame("count")
cls["proportion"] = cls["count"] / len(raw)
save_table(cls, "prep_class_distribution")

# %%
# Audit table: one row per column
rows = []
for c in raw.columns:
    s = raw[c]
    num = pd.api.types.is_numeric_dtype(s)
    rows.append({
        "column": c,
        "type": "numeric" if num else ("binary" if s.nunique() == 2 else "categorical"),
        "n_unique": s.nunique(),
        "n_NaN": int(s.isna().sum()),
        "n_unknown": int((s == "unknown").sum()) if not num else 0,
        "pct_unknown": 100 * (s == "unknown").mean() if not num else 0.0,
        "min": s.min() if num else "",
        "median": s.median() if num else "",
        "max": s.max() if num else "",
        "top_value": s.mode().iloc[0],
    })
audit = pd.DataFrame(rows).set_index("column")
special = {
    "pdays": "-1 is a sentinel = never contacted before (%.1f%% of rows)" % (100 * (raw.pdays == -1).mean()),
    "duration": "known only AFTER the call -> target leakage, excluded from valid models",
    "balance": "negative values present (%d rows): overdrafts, valid but heavy-tailed" % (raw.balance < 0).sum(),
    "campaign": "heavy right tail (max %d contacts)" % raw.campaign.max(),
    "previous": "heavy right tail (max %d)" % raw.previous.max(),
    "poutcome": "'unknown' = no previous campaign (structural, kept as category)",
    "day": "day-of-month; rows are time-ordered (May 2008 - Nov 2010)",
    "month": "proxy for time/campaign period",
}
audit["note"] = [special.get(c, "") for c in audit.index]
save_table(audit, "prep_audit", floatfmt="%.2f")

# %%
# Duplicates: full rows, and after dropping the leaky 'duration' column (what the models actually see)
dup_full = raw.duplicated().sum()
dup_wo_dur = raw.drop(columns=["duration"]).duplicated().sum()
dup_X_conflict = (raw.drop(columns=["duration"]).groupby(list(raw.columns.drop(["duration", TARGET])))[TARGET]
                  .nunique().gt(1).sum())
print(f"exact duplicate rows: {dup_full}")
print(f"duplicates after dropping duration: {dup_wo_dur}")
print(f"identical feature vectors with conflicting labels: {dup_X_conflict}")

# %%
# Anomalous values: IQR rule on numeric columns
num_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
iqr_rows = []
for c in num_cols:
    s = raw[c] if c != "pdays" else raw.loc[raw.pdays != -1, c]
    p25, p75 = s.quantile([.25, .75]); iqr = p75 - p25
    lo, hi = p25 - 1.5 * iqr, p75 + 1.5 * iqr
    iqr_rows.append({"column": c, "P25": p25, "P75": p75, "lower": lo, "upper": hi,
                     "n_outliers": int(((s < lo) | (s > hi)).sum()),
                     "pct_outliers": 100 * ((s < lo) | (s > hi)).mean(),
                     "skew": s.skew()})
save_table(pd.DataFrame(iqr_rows).set_index("column"), "prep_outliers_iqr", floatfmt="%.2f")

# %%
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, c in zip(axes.ravel(), num_cols):
    ax.hist(raw[c], bins=50, color="#4C72B0")
    ax.set_title(c); ax.set_yscale("log")
axes.ravel()[-1].bar(cls.index, cls["count"], color=["#4C72B0", "#DD8452"]); axes.ravel()[-1].set_title("y (class counts)")
fig.suptitle("Bank Marketing – numeric distributions (log count)")
fig.savefig(FIGURES / "prep_numeric_distributions.png"); plt.show()

# %%
# Problematic predictor check: how strongly does 'duration' alone separate the classes?
from sklearn.metrics import roc_auc_score
y01 = (raw[TARGET] == "yes").astype(int)
single_auc = {c: roc_auc_score(y01, raw[c]) for c in num_cols}
pd.Series(single_auc, name="single-feature ROC-AUC (train+val+test, descriptive only)").sort_values(ascending=False)

# %% [markdown]
# _Interpretation: see the report._

# %% [markdown]
# ## (b) Partitions; stratified vs. ordinary random sampling

# %%
df = clean_bank(raw)
y = df[TARGET]
tr, va, te = make_split(y, seed=SEED, stratify=True)
save_split(tr, va, te)
sizes = pd.DataFrame({
    "n": [len(tr), len(va), len(te), len(y)],
    "share": [len(tr) / len(y), len(va) / len(y), len(te) / len(y), 1.0],
    "n_pos": [y.iloc[tr].sum(), y.iloc[va].sum(), y.iloc[te].sum(), y.sum()],
}, index=["train", "validation", "test", "total"])
sizes["pos_rate"] = sizes["n_pos"] / sizes["n"]
save_table(sizes, "prep_split_sizes")

# %%
# Quantify class-proportion deviation over many seeds, for the full data and for small subsamples
def deviation_study(y_full, n_rows, n_seeds=200):
    rng_master = np.random.RandomState(SEED)
    p_ref = y_full.mean()
    rec = []
    for s in range(n_seeds):
        if n_rows < len(y_full):
            sub = rng_master.choice(len(y_full), n_rows, replace=False)
            ys = y_full.iloc[sub].reset_index(drop=True)
        else:
            ys = y_full.reset_index(drop=True)
        for strat in (True, False):
            a, b, c = make_split(ys, seed=s, stratify=strat)
            for part, idx in (("train", a), ("val", b), ("test", c)):
                rec.append({"n_rows": n_rows, "sampling": "stratified" if strat else "random",
                            "seed": s, "part": part,
                            "abs_dev_pp": 100 * abs(ys.iloc[idx].mean() - ys.mean()),
                            "n_pos_part": int(ys.iloc[idx].sum())})
    return pd.DataFrame(rec)

dev = pd.concat([deviation_study(y, n) for n in (len(y), 2000, 300)], ignore_index=True)
dev_summary = (dev.groupby(["n_rows", "sampling", "part"])["abs_dev_pp"]
               .agg(["mean", "std", "max"]).unstack("part"))
save_table(dev_summary, "prep_stratified_vs_random", floatfmt="%.3f")

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=False)
for ax, n in zip(axes, (len(y), 2000, 300)):
    d = dev[(dev.n_rows == n) & (dev.part == "test")]
    for samp, col in (("random", "#DD8452"), ("stratified", "#4C72B0")):
        ax.hist(d[d.sampling == samp].abs_dev_pp, bins=30, alpha=.7, label=samp, color=col)
    ax.set_title(f"n = {n}: test-set |pos. rate − overall| (pp)"); ax.set_xlabel("percentage points")
axes[0].legend()
fig.savefig(FIGURES / "prep_stratified_vs_random.png"); plt.show()

# %%
# Smallest number of positives in a test part at n=300 (failure mode of random sampling for rare classes)
dev[(dev.n_rows == 300) & (dev.part == "test")].groupby("sampling")["n_pos_part"].describe()

# %% [markdown]
# _Interpretation: see the report._

# %% [markdown]
# ## (c) Leakage-safe preprocessing pipeline

# %%
d = load_bank_split()
X_train, y_train, X_val, y_val = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
prep = make_preprocessor(scale=True).fit(X_train)          # fitted on TRAINING rows only
names = prep.get_feature_names_out()
print("input columns:", X_train.shape[1], "-> transformed features:", len(names))
print(list(names))

# %%
# Learned statistics come from the training data only
imp = prep.named_transformers_["num"].named_steps["impute"]
sc = prep.named_transformers_["num"].named_steps["scale"]
pd.DataFrame({"train_median_used_for_imputation": imp.statistics_,
              }, index=NUMERIC).assign(scaler_mean_first=sc.mean_[:len(NUMERIC)],
                                       scaler_std_first=sc.scale_[:len(NUMERIC)])

# %%
# Unknown-category handling: a category never seen in training is encoded as all-zeros (no crash)
probe = X_val.iloc[:2].copy()
probe.loc[probe.index[0], "job"] = "astronaut"
enc = prep.transform(probe)
job_cols = [i for i, n in enumerate(names) if n.startswith("cat__job_")]
print("one-hot 'job' block for unseen category:", enc[0, job_cols])
print("one-hot 'job' block for a known category:", enc[1, job_cols])

# %%
relevance = pd.DataFrame({
    "Logistic Regression": ["needed", "needed (coef. scale, regularisation)", "needed", "yes"],
    "Naive Bayes": ["needed", "not needed (Gaussian NB per-feature variance)", "needed (or CategoricalNB)", "yes"],
    "k-NN": ["needed", "critical (distance)", "needed", "yes"],
    "Trees / ensembles": ["needed by sklearn trees*", "not needed (split invariance)", "one-hot or ordinal", "yes"],
}, index=["imputation", "scaling", "categorical encoding", "fit on train fold only"]).T
save_table(relevance, "prep_transform_relevance")

# %% [markdown]
# _Interpretation: see the report._

# %% [markdown]
# ## (d) Controlled leakage demonstration
# All runs: 5-fold stratified CV **on the training partition only** (test set never touched), same folds, same Logistic Regression.
# Procedures labelled **INVALID** are deliberately wrong and used only to demonstrate the problem.

# %%
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
scoring = {"roc_auc": "roc_auc", "macro_f1": "f1_macro", "accuracy": "accuracy"}
lr = lambda: LogisticRegression(max_iter=2000, class_weight="balanced")

def cv_summary(estimator, X, y, label):
    t = time.time()
    r = cross_validate(estimator, X, y, cv=skf, scoring=scoring)
    return {"procedure": label, **{f"{k}_mean": r[f"test_{k}"].mean() for k in scoring},
            **{f"{k}_std": r[f"test_{k}"].std() for k in scoring}, "seconds": time.time() - t}

leak_rows = []
# 1) VALID baseline
leak_rows.append(cv_summary(make_model_pipeline(lr()), X_train, y_train, "VALID: pipeline (no duration)"))

# 2) INVALID-A: target-leaking post-outcome feature 'duration'
raw_tr = clean_bank(raw).iloc[np.load(SPLITS_DIR / "bank_train_idx.npy")]
X_train_dur = raw_tr.drop(columns=[TARGET])
prep_dur = make_preprocessor(scale=True, numeric=NUMERIC + ["duration"])
leak_rows.append(cv_summary(Pipeline([("prep", prep_dur), ("model", lr())]), X_train_dur, y_train,
                            "INVALID-A: + 'duration' (post-outcome feature)"))
pd.DataFrame(leak_rows).set_index("procedure")

# %%
# INVALID-B: feature selection (and scaling) fitted on ALL rows before CV.
# To make the mechanism visible we append the same 500 pure-noise columns for both procedures,
# and repeat on a small subsample (n=500) and the full training partition.
rng = np.random.RandomState(SEED)

def selection_demo(n_rows, n_noise=500, k=20):
    idx = rng.choice(len(X_train), n_rows, replace=False) if n_rows < len(X_train) else np.arange(len(X_train))
    Xs, ys = X_train.iloc[idx], y_train.iloc[idx]
    Z = make_preprocessor(scale=True).fit_transform(Xs)   # (only used inside the INVALID path below)
    noise = np.random.RandomState(SEED + 1).randn(len(Xs), n_noise)
    # VALID: preprocessing + selection inside each training fold
    from sklearn.compose import ColumnTransformer
    Xs_aug = Xs.copy()
    for j in range(n_noise):
        Xs_aug[f"noise_{j}"] = noise[:, j]
    noise_cols = [f"noise_{j}" for j in range(n_noise)]
    prep_aug = ColumnTransformer([("base", make_preprocessor(scale=True), list(Xs.columns)),
                                  ("noise", StandardScaler(), noise_cols)])
    valid = Pipeline([("prep", prep_aug), ("select", SelectKBest(f_classif, k=k)), ("model", lr())])
    r_valid = cv_summary(valid, Xs_aug, ys, f"VALID: select k={k} inside folds (n={n_rows})")
    # INVALID: scale + select on all rows, then cross-validate only the classifier
    Z_all = np.hstack([Z, StandardScaler().fit_transform(noise)])
    Z_sel = SelectKBest(f_classif, k=k).fit_transform(Z_all, ys)
    r_invalid = cv_summary(lr(), Z_sel, ys, f"INVALID-B: scale+select k={k} on all rows (n={n_rows})")
    return [r_valid, r_invalid]

for n in (500, len(X_train)):
    leak_rows += selection_demo(n)

leak = pd.DataFrame(leak_rows).set_index("procedure")
save_table(leak, "prep_leakage_demo")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
lk = leak[["roc_auc_mean", "roc_auc_std"]]
colors = ["#C44E52" if i.startswith("INVALID") else "#4C72B0" for i in lk.index]
ax.barh(lk.index, lk.roc_auc_mean, xerr=lk.roc_auc_std, color=colors)
ax.set_xlabel("5-fold CV ROC-AUC (training partition)"); ax.invert_yaxis(); ax.set_xlim(0.4, 1.0)
ax.set_title("Leakage demonstration (red = deliberately INVALID)")
fig.savefig(FIGURES / "prep_leakage_demo.png"); plt.show()

# %% [markdown]
# _Interpretation: see the report._

# %% [markdown]
# ## (e) Experimental-protocol diagram

# %%
fig, ax = plt.subplots(figsize=(12, 5.2)); ax.axis("off")
def box(x, y, w, h, text, color):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, ec="black", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, wrap=True)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3))
box(0.00, 0.40, 0.14, 0.22, "bank-full.csv\n45,211 rows\nrow-wise recoding\n(drop 'duration')", "#EAEAF2")
box(0.20, 0.40, 0.14, 0.22, f"Stratified split\nseed={SEED}\n60 / 20 / 20", "#EAEAF2")
box(0.40, 0.70, 0.18, 0.22, f"TRAIN ({len(tr):,})\n{CV_FOLDS}-fold stratified CV\npipeline fit per fold\n→ hyper-parameter\ntuning", "#CFE2F3")
box(0.40, 0.38, 0.18, 0.22, f"VALIDATION ({len(va):,})\nerror analysis,\nrobustness, permutation\nimportance, bootstrap CI", "#D9EAD3")
box(0.40, 0.04, 0.18, 0.22, f"TEST ({len(te):,})\nlocked until\nfinal evaluation", "#F4CCCC")
box(0.64, 0.55, 0.15, 0.22, "Freeze models +\nselection rule\n(multi-criteria)", "#FFF2CC")
box(0.84, 0.25, 0.15, 0.22, "ONE final test\nevaluation of all\nfrozen candidates", "#F4CCCC")
arrow(0.14, 0.51, 0.20, 0.51)
for yy in (0.81, 0.49, 0.15): arrow(0.34, 0.51, 0.40, yy)
arrow(0.58, 0.81, 0.64, 0.68); arrow(0.58, 0.49, 0.64, 0.62)
arrow(0.79, 0.62, 0.86, 0.47); arrow(0.58, 0.15, 0.84, 0.33)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title("Experimental protocol (classification study)")
fig.savefig(FIGURES / "prep_protocol_diagram.png"); plt.show()

# %% [markdown]
# _Interpretation: see the report._
