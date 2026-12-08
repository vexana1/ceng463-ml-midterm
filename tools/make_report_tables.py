"""Build compact, report-ready LaTeX tables from the saved result CSVs.

Every number comes from results/tables/*.csv produced by the notebooks; nothing is typed by hand.
Output: results/tables/report/*.tex   Run: python tools/make_report_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = T / "report"
OUT.mkdir(parents=True, exist_ok=True)


def rd(name, **kw):
    return pd.read_csv(T / f"{name}.csv", **kw)


def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def tex(df, name, index=False, col_format=None):
    s = df.to_latex(index=index, escape=False, column_format=col_format, na_rep="--")
    (OUT / f"{name}.tex").write_text(s, encoding="utf-8")


def num(v):
    """Compact number for tables: 18.0 -> 18, 448.0 -> 448, blank for missing."""
    if pd.isna(v) or v == "":
        return ""
    return f"{float(v):g}"


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


# ---------------------------------------------------------------- data preparation
sizes = rd("prep_split_sizes", index_col=0)
tex(pd.DataFrame({"Partition": sizes.index.str.capitalize(), "Rows": sizes["n"].map("{:,}".format),
                  "Share": sizes["share"].map("{:.3f}".format), "Positives": sizes["n_pos"].map("{:,}".format),
                  "Pos.\\ rate": sizes["pos_rate"].map("{:.4f}".format)}), "t_split")

dev = pd.read_csv(T / "prep_stratified_vs_random.csv", header=[0, 1], index_col=[0, 1])
rows = []
for n in [45211, 2000, 300]:
    r = {"$n$": f"{n:,}"}
    for samp in ["random", "stratified"]:
        r[f"{samp} mean"] = f"{dev.loc[(n, samp), ('mean', 'test')]:.3f}"
        r[f"{samp} max"] = f"{dev.loc[(n, samp), ('max', 'test')]:.3f}"
    rows.append(r)
tex(pd.DataFrame(rows), "t_stratified")

leak = rd("prep_leakage_demo")
tex(pd.DataFrame({"Procedure": leak["procedure"].map(esc),
                  "ROC-AUC": [pm(m, s) for m, s in zip(leak.roc_auc_mean, leak.roc_auc_std)],
                  "Macro-F1": [pm(m, s) for m, s in zip(leak.macro_f1_mean, leak.macro_f1_std)]}),
    "t_leakage", col_format="lcc")

audit = rd("prep_audit")
tex(pd.DataFrame({"Column": audit["column"].map(esc), "Type": audit["type"], "Unique": audit["n_unique"],
                  "Unknown (\\%)": audit["pct_unknown"].map("{:.1f}".format),
                  "Min": audit["min"].map(num), "Median": audit["median"].map(num), "Max": audit["max"].map(num),
                  "Note": audit["note"].fillna("").map(esc).str.replace("->", r"$\rightarrow$", regex=False)}),
    "t_audit", col_format="llrrrrrp{6.5cm}")

# ---------------------------------------------------------------- classification
clf_sum = json.loads((ROOT / "results" / "clf_summary.json").read_text())
cv = rd("clf_cv_final", index_col=0); thr = rd("clf_threshold_tuning", index_col=0)
v05 = rd("clf_validation_metrics", index_col=0); vthr = rd("clf_validation_metrics_tuned_threshold", index_col=0)
params = {"Dummy (majority)": "most frequent", "LogReg": "$C{=}10$, balanced",
          "NaiveBayes": "Bernoulli, 5 bins, $\\alpha{=}0.01$", "kNN": "$k{=}5$, uniform"}
rows = []
for m in cv.index:
    r = {"Model": m, "Selected setting": params[m], "CV Macro-F1": pm(cv.loc[m, "macro_f1_mean"], cv.loc[m, "macro_f1_std"]),
         "Thr.": f"{thr.loc[m, 'chosen_threshold (OOF)']:.2f}" if m in thr.index else "--",
         "Val F1@0.5": f"{v05.loc[m, 'macro_f1']:.3f}",
         "Val F1@thr": f"{vthr.loc[m, 'macro_f1']:.3f}" if m in vthr.index else "--",
         "Val Acc@thr": f"{vthr.loc[m, 'accuracy']:.3f}" if m in vthr.index else f"{v05.loc[m, 'accuracy']:.3f}",
         "Recall yes": f"{vthr.loc[m, 'recall_yes']:.3f}" if m in vthr.index else f"{v05.loc[m, 'recall_yes']:.3f}",
         "ROC-AUC": f"{v05.loc[m, 'roc_auc']:.3f}", "PR-AUC": f"{v05.loc[m, 'pr_auc']:.3f}"}
    rows.append(r)
tex(pd.DataFrame(rows), "t_clf_summary")

pc = vthr.reset_index()
tex(pd.DataFrame({"Model": pc["model"], "Thr.": pc["threshold"].map("{:.2f}".format),
                  "P(no)": pc["precision_no"].map("{:.3f}".format), "R(no)": pc["recall_no"].map("{:.3f}".format),
                  "F1(no)": pc["f1_no"].map("{:.3f}".format), "P(yes)": pc["precision_yes"].map("{:.3f}".format),
                  "R(yes)": pc["recall_yes"].map("{:.3f}".format), "F1(yes)": pc["f1_yes"].map("{:.3f}".format)}),
    "t_clf_perclass")

imb = rd("clf_imbalance")
tex(pd.DataFrame({"Model": imb["model"], "Intervention": imb["intervention"].map(esc),
                  "CV F1": imb["cv_macro_f1"].map("{:.3f}".format), "Acc.": imb["accuracy"].map("{:.3f}".format),
                  "Macro-F1": imb["macro_f1"].map("{:.3f}".format), "R(yes)": imb["recall_yes"].map("{:.3f}".format),
                  "P(yes)": imb["precision_yes"].map("{:.3f}".format), "FN": imb["FN"], "FP": imb["FP"]}), "t_clf_imbalance")

grp = rd("clf_error_by_group")
sel = grp[grp.feature.isin(["poutcome", "contact", "prev_contacted", "campaign_band", "housing"])]
tex(pd.DataFrame({"Feature": sel["feature"].map(esc), "Value": sel["value"].map(esc), "$n$": sel["n"],
                  "Pos.\\ rate": sel["pos_rate"].map("{:.3f}".format),
                  "FN rate (pos.)": sel["FN_rate_among_pos"].map("{:.3f}".format),
                  "FP rate (neg.)": sel["FP_rate_among_neg"].map("{:.3f}".format),
                  "Share of FN": sel["share_of_all_FN"].map("{:.3f}".format)}), "t_clf_error_groups")

mis = rd("clf_misclassified_examples")
cols = ["error", "p_yes", "age", "job", "balance", "contact", "month", "campaign", "previous", "poutcome", "housing", "loan"]
m2 = mis[cols].copy(); m2["p_yes"] = m2["p_yes"].map("{:.3f}".format)
m2 = m2.astype(str).map(esc).replace("nan", "missing")
m2.columns = [esc(c) for c in m2.columns]
tex(m2, "t_clf_misclassified")

# ---------------------------------------------------------------- regression
reg = rd("reg_results")
tex(pd.DataFrame({"Model": reg["model"], "CV RMSE": [pm(m, s) for m, s in zip(reg.cv_rmse, reg.cv_rmse_std)],
                  "Val MAE (\\$)": reg["val_MAE_usd"].map("{:,.0f}".format), "Val RMSE (\\$)": reg["val_RMSE_usd"].map("{:,.0f}".format),
                  "Val $R^2$": reg["val_R2"].map(lambda v: f"{v:.3f}".replace("-0.000", "0.000")), "Fit (s)": reg["fit_s"].map("{:.2f}".format)}), "t_reg_results")

poly = rd("reg_poly_complexity")
tex(pd.DataFrame({"Degree": poly["degree"], "Features": poly["n_features"], "Train RMSE": poly["train_rmse"].map("{:.3f}".format),
                  "CV RMSE (median)": poly["cv_rmse_median"].map("{:.3f}".format),
                  "CV RMSE (worst fold)": poly["cv_rmse_max_fold"].map(lambda v: f"{v:.3g}")}), "t_reg_poly")

coef = rd("reg_coefficients", index_col=0)
tex(coef.map(lambda v: f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}").rename(index=lambda s: esc(s)), "t_reg_coef", index=True)

stab = rd("reg_coef_bootstrap_stability")
stab = stab[stab.feature.isin(["AveRooms", "AveBedrms"])]
tex(pd.DataFrame({"Model": stab["model"].map(esc), "Feature": stab["feature"],
                  "Mean coef.": stab["coef_mean"].map("{:.3f}".format), "Std": stab["coef_std"].map("{:.3f}".format)}), "t_reg_stability")

band = rd("reg_residuals_by_band")
tex(pd.DataFrame({"Actual value band (\\$100k)": band.iloc[:, 0].map(esc), "$n$": band["n"],
                  "Mean residual": band["mean_residual"].map("{:.3f}".format), "MAE": band["MAE"].map("{:.3f}".format),
                  "RMSE": band["RMSE"].map("{:.3f}".format)}), "t_reg_bands")

top = rd("reg_top_residuals").head(10)
tex(pd.DataFrame({"MedInc": top.MedInc.map("{:.2f}".format), "HouseAge": top.HouseAge.map("{:.0f}".format),
                  "AveRooms": top.AveRooms.map("{:.2f}".format), "AveOccup": top.AveOccup.map("{:.2f}".format),
                  "Lat": top.Latitude.map("{:.2f}".format), "Lon": top.Longitude.map("{:.2f}".format),
                  "Actual": top.actual.map("{:.2f}".format), "Pred.": top.predicted.map("{:.2f}".format),
                  "Residual": top.residual.map("{:.2f}".format), "Capped": top.capped.map({True: "yes", False: "no"})}), "t_reg_top_residuals")

# ---------------------------------------------------------------- trees and ensembles
ge = rd("trees_dt_gini_vs_entropy")
tex(pd.DataFrame({"Criterion": ge["criterion"], "max\\_depth": ge["max_depth"], "min\\_leaf": ge["min_samples_leaf"],
                  "ccp\\_alpha": ge["ccp_alpha"], "CV Macro-F1": [pm(m, s) for m, s in zip(ge.cv_macro_f1, ge.cv_macro_f1_std)],
                  "Train F1": ge["train_macro_f1"].map("{:.3f}".format)}), "t_trees_criterion")

paths = rd("trees_small_tree_paths")
tex(pd.DataFrame({"Rule": paths["rule"].map(esc).str.replace(" AND ", r" $\wedge$ ", regex=False),
                  "$n_{\\mathrm{train}}$": paths["n_train"], "Train yes-rate": paths["train_yes_rate"].map("{:.3f}".format),
                  "Val yes-rate": paths["val_yes_rate"].map(lambda v: "--" if pd.isna(v) else f"{v:.3f}"),
                  "Pred.": paths["predicted"]}), "t_trees_paths", col_format="p{8.2cm}rrrc")

rf = rd("trees_rf_factor_study")
tex(pd.DataFrame({"Factor": rf["factor"].map(esc), "Value": rf["value"].astype(str).replace({"99": "None"}),
                  "Train F1": rf["train_macro_f1"].map("{:.3f}".format), "Val F1": rf["val_macro_f1"].map("{:.3f}".format),
                  "Tree corr.": rf["mean_pairwise_tree_corr"].map(lambda v: "--" if pd.isna(v) else f"{v:.3f}"),
                  "Single-tree F1": rf["mean_single_tree_val_macro_f1"].map(lambda v: "--" if pd.isna(v) else f"{v:.3f}")}), "t_trees_rf")

trees_sum = json.loads((ROOT / "results" / "trees_summary.json").read_text())
p4 = {"LogReg (reference)": "$C{=}10$, balanced", "DecisionTree": "gini, depth 9, leaf 10, $\\alpha_{ccp}{=}10^{-3}$, bal.",
      "RandomForest": "200 trees, depth None, mf 0.3, leaf 5, bal.", "AdaBoost": "400 depth-2 trees, lr 1.0",
      "GradientBoosting": "400 trees, depth 3, lr 0.3"}
fc = rd("trees_final_comparison")
tex(pd.DataFrame({"Model": fc["model"].str.replace(" (reference)", "$^\\dagger$", regex=False), "Setting": fc["model"].map(p4),
                  "CV F1@0.5": [pm(m, s) for m, s in zip(fc["cv_macro_f1@0.5"], fc["cv_macro_f1_std"])],
                  "Thr.": fc["threshold (OOF)"].map("{:.2f}".format), "Val F1@thr": fc["val_macro_f1@thr"].map("{:.3f}".format),
                  "Val Acc@thr": fc["val_accuracy@thr"].map("{:.3f}".format), "PR-AUC": fc["val_pr_auc"].map("{:.3f}".format),
                  "Train (s)": fc["train_time_s"].map("{:.2f}".format), "Infer.\\ (ms/1k)": fc["inference_time_ms_per_1k"].map("{:.1f}".format)}),
    "t_trees_comparison")

nd = rd("trees_importance_noise_demo")
tex(pd.DataFrame({"Feature": nd.iloc[:, 0].map(esc), "MDI": nd["MDI"].map("{:.3f}".format), "MDI rank": nd["MDI_rank"],
                  "Perm.\\ mean": nd["permutation_mean"].map("{:.4f}".format), "Perm.\\ rank": nd["perm_rank"]}), "t_trees_noise")

# ---------------------------------------------------------------- model selection
cs = rd("selection_cv_summary")
tex(pd.DataFrame({"Model": cs["model"], "Macro-F1@thr": [pm(m, s) for m, s in zip(cs["macro_f1@thr_mean"], cs["macro_f1@thr_std"])],
                  "Accuracy@thr": [pm(m, s) for m, s in zip(cs["accuracy@thr_mean"], cs["accuracy@thr_std"])],
                  "ROC-AUC": [pm(m, s) for m, s in zip(cs["roc_auc_mean"], cs["roc_auc_std"])],
                  "PR-AUC": [pm(m, s) for m, s in zip(cs["pr_auc_mean"], cs["pr_auc_std"])]}), "t_selection_cv")

rs = rd("selection_robustness_summary")
tex(pd.DataFrame({"Model": rs["model"], "Clean F1": rs["clean_macro_f1"].map("{:.3f}".format),
                  "F1 @30\\% missing": rs["macro_f1@30%missing"].map("{:.3f}".format),
                  "Retained": rs["retained@30%"].map("{:.1%}".format).str.replace("%", r"\%"),
                  "Mean over curve": rs["mean_macro_f1_over_curve"].map("{:.3f}".format)}), "t_selection_robust")

bs = rd("selection_paired_bootstrap")
tex(pd.DataFrame({"Data": bs["data"], "Comparison ($A-B$)": bs["A"] + " $-$ " + bs["B"],
                  "$\\Delta$ obs.": bs["delta_observed"].map("{:+.4f}".format),
                  "95\\% CI": [f"[{l:+.4f}, {h:+.4f}]" for l, h in zip(bs.ci95_low, bs.ci95_high)],
                  "Excl.\\ 0": bs["CI_excludes_0"].map({True: "yes", False: "no"})}), "t_selection_bootstrap")

mc = rd("selection_multicriteria")
tex(pd.DataFrame({"Model": mc.iloc[:, 0], "Perf.": mc["performance (raw)"].map("{:.3f}".format),
                  "Robust.": mc["robustness (raw)"].map("{:.3f}".format), "Interp.": mc["interpretability (raw)"],
                  "Train (s)": mc["training_cost (raw)"].map("{:.2f}".format), "Infer.": mc["inference_cost (raw)"].map("{:.1f}".format),
                  "Simpl.": mc["simplicity (raw)"], "Score": mc["weighted_score"].map("{:.3f}".format), "Rank": mc["rank"]}), "t_selection_mcda")

sens = rd("selection_weight_sensitivity")
sch = sens[sens.criterion.str.startswith("scheme")]
tex(pd.DataFrame({"Weighting scheme": sch["criterion"].str.replace("scheme: ", "", regex=False), "Winner": sch["winner"],
                  "Runner-up": sch["runner_up"], "Margin": sch["margin"].map("{:.3f}".format)}), "t_selection_schemes")
wf = rd("selection_weight_win_frequency", index_col=0)
wf.columns = ["P(win), Dirichlet around chosen", "P(win), uniform weights"]
tex(wf.map(lambda v: f"{v:.3f}"), "t_selection_winfreq", index=True)

tr = rd("selection_test_results")
tex(pd.DataFrame({"Model": tr["model"] + np.where(tr["selected"], r" $\star$", ""), "Thr.": tr["threshold"].map("{:.2f}".format),
                  "Val F1": tr["val_macro_f1"].map("{:.3f}".format), "Test F1": tr["test_macro_f1"].map("{:.3f}".format),
                  "Test Acc.": tr["test_accuracy"].map("{:.3f}".format), "R(yes)": tr["test_recall_yes"].map("{:.3f}".format),
                  "P(yes)": tr["test_precision_yes"].map("{:.3f}".format), "ROC-AUC": tr["test_roc_auc"].map("{:.3f}".format),
                  "PR-AUC": tr["test_pr_auc"].map("{:.3f}".format)}), "t_selection_test")

# boosting grids: CV Macro-F1@0.5 and CV PR-AUC by learning rate x number of estimators
rows = []
for name, filt in (("AdaBoost (depth-2)", lambda g: g[g.estimator.str.contains("max_depth=2")]),
                   ("Gradient Boosting (depth 3)", lambda g: g[g.max_depth == 3])):
    g = filt(rd("trees_grid_" + ("AdaBoost" if name.startswith("Ada") else "GradientBoosting")))
    f1 = g.pivot_table(index="learning_rate", columns="n_estimators", values="cv_macro_f1")
    pr = g.pivot_table(index="learning_rate", columns="n_estimators", values="cv_pr_auc")
    for lr in f1.index:
        r = {"Model": name, "lr": f"{lr:g}"}
        for n in [50, 100, 200, 400]:
            r[f"$n{{=}}{n}$"] = f"{f1.loc[lr, n]:.3f} / {pr.loc[lr, n]:.3f}" if n in f1.columns else "--"
        rows.append(r)
tex(pd.DataFrame(rows), "t_trees_boost_grid")

# transformation relevance per model family
rel = rd("prep_transform_relevance")
rel.columns = ["Model family"] + [c.capitalize() for c in rel.columns[1:]]
tex(rel.map(esc), "t_relevance", col_format="p{2.2cm}p{1.8cm}p{3cm}p{2.4cm}p{1.6cm}")

print("written:", sorted(p.name for p in OUT.glob("*.tex")))
