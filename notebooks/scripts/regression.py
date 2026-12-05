# %% [markdown]
# # Question 3 – Numerical Regression, Regularization, and Generalization
# Dataset: California Housing (1990 U.S. census, block groups; Pace & Barry, 1997), via `sklearn.datasets`.
# Target `MedHouseVal`: median house value in **units of \$100,000**. All error metrics are additionally
# reported in US dollars.
#
# Protocol: random 60/20/20 train/validation/test split (seed 42). Hyper-parameters and complexity are chosen by
# 5-fold CV on the training partition (selection metric: RMSE); the validation partition is used for reporting and
# residual analysis. The test partition is not used in this notebook.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV, cross_validate, validation_curve, learning_curve
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import SEED, FIGURES, CV_FOLDS
from src.data import load_california, make_california_split, CAL_TARGET
from src.utils import save_table, save_json

pd.set_option("display.width", 180); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
USD = 100_000

# %% [markdown]
# ## (a) Audit, target distribution, correlations, outliers, partitions

# %%
df = load_california()
FEATURES = [c for c in df.columns if c != CAL_TARGET]
print(df.shape, "| missing values:", int(df.isna().sum().sum()), "| duplicate rows:", int(df.duplicated().sum()))
desc = df.describe().T
desc["skew"] = df.skew()
desc["n_missing"] = df.isna().sum()
p25, p75 = df.quantile(.25), df.quantile(.75); iqr = p75 - p25
desc["n_IQR_outliers"] = ((df < p25 - 1.5 * iqr) | (df > p75 + 1.5 * iqr)).sum()
desc["pct_IQR_outliers"] = 100 * desc["n_IQR_outliers"] / len(df)
save_table(desc, "reg_audit", floatfmt="%.3f")

# %%
cap = df[CAL_TARGET].max()
n_cap = int((df[CAL_TARGET] >= cap - 1e-6).sum())
print(f"target max = {cap:.5f} (x $100k); rows at the cap: {n_cap} ({100*n_cap/len(df):.2f}%)")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(df[CAL_TARGET], bins=80, color="#4C72B0"); axes[0].set_title("MedHouseVal (x $100k)")
axes[0].axvline(cap, c="r", ls="--", label=f"cap: {n_cap} rows"); axes[0].legend()
axes[1].hist(np.log(df[CAL_TARGET]), bins=80, color="#55A868"); axes[1].set_title("log(MedHouseVal)")
fig.savefig(FIGURES / "reg_target_distribution.png"); plt.show()

# %%
corr = df.corr()
save_table(corr, "reg_correlation", floatfmt="%.2f")
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im); ax.set_title("Pearson correlation (all rows, descriptive)")
fig.savefig(FIGURES / "reg_correlation.png"); plt.show()

pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().rename("r").reset_index()
         .assign(abs_r=lambda d: d.r.abs()).sort_values("abs_r", ascending=False))
pairs = pairs[(pairs.level_0 != CAL_TARGET) & (pairs.level_1 != CAL_TARGET)].head(5)
save_table(pairs.set_index(["level_0", "level_1"]), "reg_high_corr_pairs", floatfmt="%.3f")

# %%
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, c in zip(axes.ravel(), FEATURES):
    ax.boxplot(df[c], vert=False, flierprops={"markersize": 2}); ax.set_title(c); ax.set_yticks([])
fig.suptitle("Feature distributions (boxplots; extreme outliers visible in AveRooms, AveBedrms, Population, AveOccup)")
fig.savefig(FIGURES / "reg_feature_boxplots.png"); plt.show()

# %%
tr, va, te = make_california_split(len(df))
X, y = df[FEATURES], df[CAL_TARGET]
X_train, y_train, X_val, y_val = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
part = pd.DataFrame({"n": [len(tr), len(va), len(te)],
                     "target_mean": [y.iloc[tr].mean(), y.iloc[va].mean(), y.iloc[te].mean()],
                     "target_std": [y.iloc[tr].std(), y.iloc[va].std(), y.iloc[te].std()],
                     "pct_capped": [100 * (y.iloc[i] >= cap - 1e-6).mean() for i in (tr, va, te)]},
                    index=["train", "validation", "test"])
save_table(part, "reg_split_sizes")

# %% [markdown]
# ## (b) Models (all preprocessing inside pipelines → fitted on training folds only)
# `SimpleImputer` is included for safety (the data has no missing values); `StandardScaler` is used for the
# linear models (required for a fair L1/L2 penalty), not for trees.

# %%
kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

def lin(model):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", model)])
def tree(model):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])

ALPHAS = np.logspace(-4, 3, 36)
searches = {
    "Ridge": (lin(Ridge()), {"model__alpha": ALPHAS}),
    "Lasso": (lin(Lasso(max_iter=50_000)), {"model__alpha": np.logspace(-5, 0.5, 34)}),
    "DecisionTree": (tree(DecisionTreeRegressor(random_state=SEED)),
                     {"model__max_depth": [4, 6, 8, 10, 12, 15, None], "model__min_samples_leaf": [1, 5, 10, 20, 50]}),
    "RandomForest": (tree(RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1)),
                     {"model__max_depth": [10, 20, None], "model__min_samples_leaf": [1, 5],
                      "model__max_features": [0.33, 0.6, 1.0]}),
}
best = {}
for name, (pipe, grid) in searches.items():
    t = time.time()
    gs = GridSearchCV(pipe, grid, cv=kf, scoring=SCORING, refit="rmse", n_jobs=-1, return_train_score=True)
    gs.fit(X_train, y_train); best[name] = gs
    print(f"{name:12s} CV RMSE = {-gs.best_score_:.4f}  params={gs.best_params_}  ({time.time()-t:.0f}s)")
    r = pd.DataFrame(gs.cv_results_)
    cols = [c for c in r.columns if c.startswith("param_")]
    out = r[cols].rename(columns=lambda c: c.replace("param_model__", ""))
    out["cv_rmse"] = -r["mean_test_rmse"]; out["cv_rmse_std"] = r["std_test_rmse"]
    out["train_rmse"] = -r["mean_train_rmse"]; out["cv_r2"] = r["mean_test_r2"]
    save_table(out.sort_values("cv_rmse").reset_index(drop=True), f"reg_grid_{name}", index=False)

final = {
    "Dummy (mean)": tree(DummyRegressor(strategy="mean")),
    "OLS": lin(LinearRegression()),
    "Ridge": best["Ridge"].best_estimator_,
    "Lasso": best["Lasso"].best_estimator_,
    "DecisionTree": best["DecisionTree"].best_estimator_,
    "RandomForest": best["RandomForest"].best_estimator_,
}

# %% [markdown]
# ## (c) Under- and over-fitting: complexity curves and a learning curve

# %%
# (c1) Polynomial degree for an (almost) unregularised linear model
degrees = [1, 2, 3, 4]
poly_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                      ("poly", PolynomialFeatures(include_bias=False)), ("scale2", StandardScaler()),
                      ("model", LinearRegression())])
tr_s, va_s = validation_curve(poly_pipe, X_train, y_train, param_name="poly__degree", param_range=degrees,
                              cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
poly_curve = pd.DataFrame({"degree": degrees, "n_features": [PolynomialFeatures(d, include_bias=False).fit(X_train).n_output_features_ for d in degrees],
                           "train_rmse": -tr_s.mean(1), "cv_rmse_median": -np.median(va_s, 1),
                           "cv_rmse_mean": -va_s.mean(1), "cv_rmse_max_fold": -va_s.min(1)})
save_table(poly_curve.set_index("degree"), "reg_poly_complexity")
poly_curve

# %%
# (c2) Decision-tree depth
depths = list(range(1, 26))
tr_d, va_d = validation_curve(tree(DecisionTreeRegressor(random_state=SEED)), X_train, y_train,
                              param_name="model__max_depth", param_range=depths, cv=kf,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
depth_curve = pd.DataFrame({"max_depth": depths, "train_rmse": -tr_d.mean(1), "cv_rmse": -va_d.mean(1),
                            "cv_rmse_std": va_d.std(1)})
save_table(depth_curve.set_index("max_depth"), "reg_tree_depth_complexity")

# (c3) Learning curve (training-set size) for OLS and the tuned tree
sizes = np.linspace(0.05, 1.0, 10)
lc = {}
for name in ("OLS", "DecisionTree"):
    n, trs, vas = learning_curve(final[name], X_train, y_train, train_sizes=sizes, cv=kf,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1, shuffle=True, random_state=SEED)
    lc[name] = (n, -trs.mean(1), -vas.mean(1))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
ax = axes[0]
ax.plot(poly_curve.degree, poly_curve.train_rmse, "o-", label="training")
ax.plot(poly_curve.degree, poly_curve.cv_rmse_median, "s-", label="CV (median of folds)")
ax.plot(poly_curve.degree, poly_curve.cv_rmse_max_fold, "x:", label="CV (worst fold)")
ax.set_yscale("log"); ax.set_xticks(degrees); ax.set_xlabel("polynomial degree"); ax.set_title("Polynomial OLS")
ax = axes[1]
ax.plot(depth_curve.max_depth, depth_curve.train_rmse, "o-", ms=3, label="training")
ax.plot(depth_curve.max_depth, depth_curve.cv_rmse, "s-", ms=3, label="CV")
ax.fill_between(depth_curve.max_depth, depth_curve.cv_rmse - depth_curve.cv_rmse_std,
                depth_curve.cv_rmse + depth_curve.cv_rmse_std, alpha=.2)
bd = depth_curve.loc[depth_curve.cv_rmse.idxmin(), "max_depth"]
ax.axvline(bd, ls="--", c="gray", label=f"min CV RMSE at depth {bd}"); ax.set_xlabel("max_depth"); ax.set_title("Decision tree")
ax = axes[2]
for name, (n, a, b) in lc.items():
    l, = ax.plot(n, a, "o--", ms=3, label=f"{name} training")
    ax.plot(n, b, "s-", ms=3, color=l.get_color(), label=f"{name} CV")
ax.set_xlabel("training-set size"); ax.set_title("Learning curves")
for ax in axes: ax.set_ylabel("RMSE (x $100k)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.savefig(FIGURES / "reg_complexity_learning_curves.png"); plt.show()

# %% [markdown]
# ## (d) Ridge vs. Lasso: regularisation strength, shrinkage, sparsity, correlated predictors

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, name in zip(axes, ("Ridge", "Lasso")):
    r = pd.DataFrame(best[name].cv_results_)
    a = r["param_model__alpha"].astype(float)
    ax.plot(a, -r["mean_train_rmse"], "o-", ms=3, label="training")
    ax.plot(a, -r["mean_test_rmse"], "s-", ms=3, label="CV")
    ax.axvline(best[name].best_params_["model__alpha"], ls="--", c="gray",
               label=f"chosen alpha = {best[name].best_params_['model__alpha']:.3g}")
    ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("RMSE (x $100k)"); ax.set_title(f"{name}: CV over alpha")
    ax.legend(); ax.grid(alpha=.3)
fig.savefig(FIGURES / "reg_alpha_cv.png"); plt.show()

# %%
# Coefficient paths on standardised features (fitted on the training partition)
Xs = StandardScaler().fit_transform(X_train)
path_alphas = {"Ridge": np.logspace(-3, 5, 60), "Lasso": np.logspace(-4, 0.3, 60)}
paths = {}
for name, M in (("Ridge", Ridge), ("Lasso", lambda alpha: Lasso(alpha=alpha, max_iter=50_000))):
    paths[name] = np.array([M(alpha=a).fit(Xs, y_train).coef_ for a in path_alphas[name]])
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
for ax, name in zip(axes, ("Ridge", "Lasso")):
    for j, f in enumerate(FEATURES):
        ax.plot(path_alphas[name], paths[name][:, j], label=f, lw=2.2 if f in ("AveRooms", "AveBedrms", "Latitude", "Longitude") else 1)
    ax.axvline(best[name].best_params_["model__alpha"], ls="--", c="gray")
    ax.axhline(0, c="k", lw=.6); ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("standardised coefficient")
    ax.set_title(f"{name} coefficient path (dashed: CV-chosen alpha)")
axes[1].legend(fontsize=8, ncol=2)
fig.savefig(FIGURES / "reg_coefficient_paths.png"); plt.show()

# %%
coef = pd.DataFrame({name: final[name].fit(X_train, y_train).named_steps["model"].coef_
                     for name in ("OLS", "Ridge", "Lasso")}, index=FEATURES)
coef.loc["n_nonzero"] = (coef.abs() > 1e-10).sum()
coef.loc["L2_norm"] = np.sqrt((coef.iloc[:-1] ** 2).sum())
save_table(coef, "reg_coefficients")
nz = pd.DataFrame({"alpha": path_alphas["Lasso"], "n_nonzero": (np.abs(paths["Lasso"]) > 1e-10).sum(1)})
save_table(nz.iloc[::6].set_index("alpha"), "reg_lasso_sparsity", floatfmt="%.4g")
coef

# %%
# Correlated predictors: coefficient stability over 200 bootstrap resamples of the training data
B = 200
rng = np.random.RandomState(SEED)
strong = {"Ridge": 30.0, "Lasso": 0.02}   # fixed, moderately strong penalties to make the contrast visible
models_bs = {"OLS": lambda: LinearRegression(),
             "Ridge (CV alpha)": lambda: Ridge(alpha=best["Ridge"].best_params_["model__alpha"]),
             f"Ridge (alpha={strong['Ridge']})": lambda: Ridge(alpha=strong["Ridge"]),
             "Lasso (CV alpha)": lambda: Lasso(alpha=best["Lasso"].best_params_["model__alpha"], max_iter=50_000),
             f"Lasso (alpha={strong['Lasso']})": lambda: Lasso(alpha=strong["Lasso"], max_iter=50_000)}
bs = {k: [] for k in models_bs}
for b in range(B):
    i = rng.randint(0, len(Xs), len(Xs))
    for k, M in models_bs.items():
        bs[k].append(M().fit(Xs[i], y_train.values[i]).coef_)
rows = []
for k, arr in bs.items():
    arr = np.array(arr)
    for f in ("AveRooms", "AveBedrms", "Latitude", "Longitude", "MedInc"):
        j = FEATURES.index(f)
        rows.append({"model": k, "feature": f, "coef_mean": arr[:, j].mean(), "coef_std": arr[:, j].std(),
                     "pct_zero": 100 * (np.abs(arr[:, j]) < 1e-10).mean()})
stab = save_table(pd.DataFrame(rows).set_index(["model", "feature"]), "reg_coef_bootstrap_stability")
stab.round(4)

# %%
fig, axes = plt.subplots(1, len(bs), figsize=(18, 3.6), sharex=True, sharey=True)
jr, jb = FEATURES.index("AveRooms"), FEATURES.index("AveBedrms")
for ax, (k, arr) in zip(axes, bs.items()):
    arr = np.array(arr); ax.scatter(arr[:, jr], arr[:, jb], s=6, alpha=.6)
    ax.set_title(k, fontsize=9); ax.set_xlabel("coef AveRooms"); ax.axhline(0, c="k", lw=.5); ax.axvline(0, c="k", lw=.5)
axes[0].set_ylabel("coef AveBedrms")
fig.suptitle(f"Bootstrap ({B} resamples) of the coefficients of two correlated predictors (r = {corr.loc['AveRooms','AveBedrms']:.2f})")
fig.savefig(FIGURES / "reg_correlated_coef_bootstrap.png"); plt.show()

# %% [markdown]
# ## (e) Validation metrics, diagnostic plots, residual analysis

# %%
rows, preds = [], {}
for name, est in final.items():
    cv = cross_validate(est, X_train, y_train, cv=kf, scoring=SCORING, n_jobs=-1)
    t = time.time(); est.fit(X_train, y_train); fit_s = time.time() - t
    p = est.predict(X_val); preds[name] = p
    rmse = np.sqrt(mean_squared_error(y_val, p)); mae = mean_absolute_error(y_val, p)
    rows.append({"model": name, "cv_rmse": -cv["test_rmse"].mean(), "cv_rmse_std": cv["test_rmse"].std(),
                 "cv_r2": cv["test_r2"].mean(),
                 "val_MAE": mae, "val_RMSE": rmse, "val_R2": r2_score(y_val, p),
                 "val_MAE_usd": mae * USD, "val_RMSE_usd": rmse * USD, "fit_s": fit_s})
res = save_table(pd.DataFrame(rows).set_index("model"), "reg_results", floatfmt="%.4f")
res.round(4)

# %%
best_name = res.drop(index="Dummy (mean)")["cv_rmse"].idxmin()   # chosen by CV, not validation
print("best model by CV RMSE:", best_name)
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for row, name in zip(axes, ("OLS", best_name)):
    p = preds[name]; r = y_val.values - p
    row[0].scatter(y_val, p, s=4, alpha=.3); lim = [min(y_val.min(), p.min()), max(y_val.max(), p.max())]
    row[0].plot(lim, lim, "r--", lw=1); row[0].set_xlabel("actual (x $100k)"); row[0].set_ylabel("predicted")
    row[0].set_title(f"{name}: predicted vs actual (validation)")
    row[1].scatter(p, r, s=4, alpha=.3); row[1].axhline(0, c="r", lw=1)
    row[1].set_xlabel("predicted (x $100k)"); row[1].set_ylabel("residual = actual − predicted")
    row[1].set_title(f"{name}: residuals vs predictions")
fig.savefig(FIGURES / "reg_pred_vs_actual_residuals.png"); plt.show()

# %%
# Residual patterns: error by actual-value band and for capped targets (best model)
p = preds[best_name]; r = y_val.values - p
ev = X_val.copy(); ev["actual"] = y_val.values; ev["predicted"] = p; ev["residual"] = r; ev["abs_res"] = np.abs(r)
ev["capped"] = ev["actual"] >= cap - 1e-6
band = pd.cut(ev["actual"], [0, 1, 2, 3, 4, 4.99, 5.01], labels=["<1", "1-2", "2-3", "3-4", "4-4.99", "capped (5.0)"])
bands = ev.groupby(band, observed=True).agg(n=("residual", "size"), mean_residual=("residual", "mean"),
                                            MAE=("abs_res", "mean"), RMSE=("residual", lambda s: np.sqrt((s ** 2).mean())))
save_table(bands, "reg_residuals_by_band")
bands

# %%
top = ev.sort_values("abs_res", ascending=False).head(10)
save_table(top.reset_index().rename(columns={"index": "row_id"}), "reg_top_residuals", index=False, floatfmt="%.3f")
top

# %%
fig, ax = plt.subplots(figsize=(7, 5.5))
sc = ax.scatter(ev.Longitude, ev.Latitude, c=ev.residual, cmap="RdBu", vmin=-2, vmax=2, s=5)
ax.scatter(top.Longitude, top.Latitude, facecolors="none", edgecolors="k", s=80, label="10 largest |residual|")
fig.colorbar(sc, label="residual (x $100k)"); ax.legend(); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_title(f"{best_name}: spatial distribution of validation residuals")
fig.savefig(FIGURES / "reg_residual_map.png"); plt.show()

# %%
save_json({"best_params": {k: v.best_params_ for k, v in best.items()}, "best_by_cv_rmse": best_name,
           "target_cap": cap, "n_capped": n_cap}, "reg_summary")
