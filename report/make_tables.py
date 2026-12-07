"""Builds the compact LaTeX tables used in the report from results/tables/*.csv.

Run from the repository root after the notebooks:  python report/make_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "report" / "tables"
OUT.mkdir(exist_ok=True)


def read(name, **kw):
    return pd.read_csv(T / f"{name}.csv", **kw)


def tex_escape(s):
    return (str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("±", r"$\pm$").replace("Δ", r"$\Delta$").replace("<", r"$<$").replace(">", r"$>$"))


def write(name, header, rows, colspec, caption=None):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        if r == "MID":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


f2, f3, f4 = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.3f}"), (lambda v: f"{v:.4f}")
usd = lambda v: f"{v:,.0f}"
pm = lambda s: tex_escape(s)

# ---------------------------------------------------------------- Q1
a = read("q1_dataset_audit", index_col=0)
rows = []
for c, r in a.iterrows():
    rng = "" if pd.isna(r["min"]) else f"{r['min']:g} / {r['median']:g} / {r['max']:g}"
    rows.append([tex_escape(c), r["type"], str(int(r["n_unique"])),
                 "" if r["n_unknown"] == 0 else f"{int(r['n_unknown'])} ({r['pct_unknown']:.1f}\\%)",
                 rng, tex_escape(r["note"]) if isinstance(r["note"], str) else ""])
write("q1_audit", ["Column", "Type", "Unique", "`unknown'", "Min / median / max", "Note"], rows,
      "llrrlp{6.2cm}")

p = read("q1_partition_sizes", index_col=0)
rows = [[i, f"{int(r.n_rows):,}", f"{int(r.n_yes):,}", f"{r.pct_yes:.2f}"] for i, r in p.iterrows()]
write("q1_partitions", ["Partition", "Rows", "Yes", "Yes (\\%)"], rows, "lrrr")

d = read("q1_stratification_deviation")
rows = []
for (scen, meth), g in d.groupby(["scenario", "method"], sort=False):
    g = g.set_index("partition")
    rows.append([tex_escape(scen), meth] + [f"{g.loc[p_, 'mean_dev_pp']:.3f} / {g.loc[p_, 'max_dev_pp']:.2f}" for p_ in ["train", "validation", "test"]])
write("q1_stratification", ["Data", "Sampling", "Train", "Validation", "Test"], rows, "llccc")

l = read("q1_leakage_demo", index_col=0)
labels = {"V   valid pipeline": "V: valid pipeline",
          "L1  INVALID: preprocess+select on all rows": "L1: scaling + selection on all rows (invalid)",
          "V2  valid pipeline, n=500 + 2000 noise cols": "V2: valid, $n=500$, 2000 noise columns",
          "L2  INVALID: select on all rows, n=500 + 2000 noise": "L2: as V2, selection on all rows (invalid)",
          "L3  INVALID: + duration (target leakage)": "L3: valid pipeline + \\texttt{duration} (invalid)"}
rows = [[labels[i], pm(r.cv_roc_auc), pm(r.cv_pr_auc), f4(r.val_roc_auc), f4(r.val_pr_auc)] for i, r in l.iterrows()]
write("q1_leakage", ["Procedure", "CV ROC-AUC", "CV PR-AUC", "Val ROC-AUC", "Val PR-AUC"], rows, "lcccc")

# ---------------------------------------------------------------- Q2
b = read("q2_best_cv", index_col=0)
rows = [[tex_escape(i), tex_escape(r["best hyperparameters"]), pm(r["CV pr_auc"]), pm(r["CV macro_f1"])] for i, r in b.iterrows()]
write("q2_cv", ["Model", "Selected hyperparameters", "CV PR-AUC", "CV Macro-F1 (0.5)"], rows, "llcc")

v = read("q2_validation_metrics")
rows = []
for _, r in v.iterrows():
    rows.append([tex_escape(r.model), tex_escape(r.threshold), f3(r.accuracy), f3(r.macro_f1), f3(r.precision_no), f3(r.recall_no),
                 f3(r.f1_no), f3(r.precision_yes), f3(r.recall_yes), f3(r.f1_yes), f3(r.roc_auc), f3(r.pr_auc)])
write("q2_val", ["Model", "Threshold", "Acc.", "Macro-F1", "Prec.\\ no", "Rec.\\ no", "F1 no", "Prec.\\ yes", "Rec.\\ yes", "F1 yes",
                 "ROC-AUC", "PR-AUC"], rows, "llrrrrrrrrrr")

ex = read("q2_error_examples")
rows = [[r.outcome, f"{r.p_yes:.3f}", str(int(r.age)), tex_escape(r.job) if isinstance(r.job, str) else "missing", r.contact, r.month,
         str(int(r.campaign)), r.poutcome, f"{r.euribor3m:.3f}", f"{r['nr.employed']:.0f}"] for _, r in ex.iterrows()]
write("q2_examples", ["Type", "P(yes)", "Age", "Job", "Contact", "Month", "Calls", "poutcome", "euribor3m", "nr.employed"], rows,
      "lrrllrrlrr")

im = read("q2_imbalance_intervention")
rows, prev = [], None
for _, r in im.iterrows():
    if prev is not None and r.model != prev:
        rows.append("MID")
    rows.append([tex_escape(r.model) if r.model != prev else "", tex_escape(r.intervention), f3(r.val_accuracy),
                 f3(r.val_macro_f1), f3(r.val_recall_yes), f3(r.val_precision_yes), pm(r.cv_macro_f1)])
    prev = r.model
write("q2_imbalance", ["Model", "Intervention", "Acc.", "Macro-F1", "Rec.\\ yes", "Prec.\\ yes", "CV Macro-F1"], rows, "llrrrrc")

s = read("q2_error_segments", index_col=0)
keep = ["contacted_before=0", "contacted_before=1", "contact=cellular", "contact=telephone", "euribor_bin=low (<1.5)",
        "euribor_bin=mid", "euribor_bin=high (>4.5)", "month=may", "month=mar", "campaign_bin=1", "campaign_bin=>6"]
rows = [[tex_escape(k), f"{int(s.loc[k, 'n']):,}", f"{s.loc[k, 'pct_yes']:.1f}", f3(s.loc[k, 'FNR (missed yes)']),
         f3(s.loc[k, 'FPR (false alarm)'])] for k in keep]
write("q2_segments", ["Segment (validation)", "Rows", "Yes (\\%)", "Missed yes (FNR)", "False alarm (FPR)"], rows, "lrrrr")

# ---------------------------------------------------------------- Q4
c = read("q4_dt_gini_vs_entropy", index_col=0)
rows = [[i, str(int(r.max_depth)), str(int(r.min_samples_leaf)), f"{r.ccp_alpha:g}", f"{r.cv_pr_auc_mean:.4f} $\\pm$ {r.cv_pr_auc_std:.4f}",
         f4(r.train_pr_auc_mean)] for i, r in c.iterrows()]
write("q4_criterion", ["Criterion", "Depth", "Min.\\ leaf", "$\\alpha_{ccp}$", "CV PR-AUC", "Train PR-AUC"], rows, "lrrrcc")

pt = read("q4_small_tree_paths", index_col=0)
rows = [[str(i), tex_escape(r.rule).replace("  AND  ", " $\\wedge$ "), r.prediction, f"{int(r.train_n):,}", f"{r.train_pct_yes:.1f}",
         f"{int(r.val_n):,}", f"{r.val_pct_yes:.1f}"] for i, r in pt.iterrows()]
write("q4_paths", ["\\#", "Path", "Pred.", "Train $n$", "Yes \\%", "Val $n$", "Yes \\%"], rows, "rp{8.3cm}lrrrr")

tc = read("q4_rf_tree_correlation", index_col=0)
rows = [[tex_escape(i), str(int(r.features_per_split)), f3(r.mean_pairwise_tree_corr), f3(r.single_tree_roc_auc),
         f3(r.forest_roc_auc), f3(r.forest_pr_auc)] for i, r in tc.iterrows()]
write("q4_treecorr", ["max\\_features", "Features/split", "Tree corr.", "Single-tree ROC", "Forest ROC", "Forest PR-AUC"], rows, "lrcccc")

bd = read("q4_boosting_depth")
rows = [[r.model, str(int(r["tree depth"])), str(int(r["best n_estimators"])), pm(r.cv_pr_auc), f4(r.train_pr_auc)] for _, r in bd.iterrows()]
write("q4_boostdepth", ["Model", "Tree depth", "Best stages", "CV PR-AUC", "Train PR-AUC"], rows, "lrrcc")

fc = read("q4_final_cv", index_col=0)
vv = read("q4_validation_metrics")
vt = vv[vv.threshold.str.startswith("tuned")].set_index("model")
rows = []
for i, r in fc.iterrows():
    t = vt.loc[i]
    rows.append([tex_escape(i), pm(r["CV pr_auc"]), tex_escape(t.threshold.replace("tuned ", "")), f3(t.macro_f1), f3(t.accuracy),
                 f3(t.pr_auc), f"{t.train_time_s:.2f}", f"{t.inference_ms_per_1k_rows:.1f}"])
write("q4_final", ["Model", "CV PR-AUC", "Thr.", "Val Macro-F1", "Val Acc.", "Val PR-AUC", "Train (s)", "ms / 1k rows"], rows, "lcrrrrrr")

g = read("q4_importance_correlated_group", index_col=0)
rows = [[i, f4(r["perm(emp.var.rate)"]), f4(r["perm(euribor3m)"]), f4(r["perm(nr.employed)"]), f4(r["sum of individual"]),
         f"{r['joint permutation of the group']:.4f}"] for i, r in g.iterrows()]
write("q4_group", ["Model", "emp.var.rate", "euribor3m", "nr.employed", "Sum", "Joint"], rows, "lrrrrr")

n = read("q4_importance_noise_check")
rows = [[r.model, tex_escape(r.feature), f"{100*r['MDI share']:.1f}\\%", str(int(r["MDI rank (of 22)"])), f"{r['permutation PR-AUC drop']:.4f}",
         str(int(r["permutation rank (of 22)"]))] for _, r in n.iterrows()]
write("q4_noise", ["Model", "Feature", "MDI share", "MDI rank", "Perm.\\ drop", "Perm.\\ rank"], rows, "llrrrr")

# ---------------------------------------------------------------- Q3
pc = read("q3_polynomial_complexity")
rows = []
for rep in ["rank-Gaussianized", "standardized"]:
    for m in ["OLS", "Ridge (alpha=10)"]:
        g_ = pc[(pc.representation == rep) & (pc.model == m)].sort_values("degree")
        rows.append([rep if m == "OLS" else "", tex_escape(m)] + [usd(x) for x in g_.cv_rmse_mean])
    if rep == "rank-Gaussianized":
        rows.append("MID")
write("q3_poly", ["Inputs", "Model", "Degree 1", "Degree 2", "Degree 3", "Degree 4"], rows, "llrrrr")

cf = read("q3_coefficients", index_col=0)
keep = ["median_income", "total_rooms", "total_bedrooms", "population", "households", "rooms_per_household", "bedrooms_per_room",
        "population_per_household", "ocean_proximity_INLAND"]
st = read("q3_correlated_coefficient_stability", index_col=0)
rows = []
for k in keep:
    r = cf.loc[k]
    vif = f"{st.loc[k, 'VIF']:.1f}" if k in st.index else ""
    rows.append([tex_escape(k)] + [usd(x) for x in r.values] + [vif])
import re
def nice(c):
    m = re.match(r"(.*) \(alpha=([^)]*)\)", c)
    return c if not m else f"{m.group(1)} ($\\alpha={float(m.group(2)):g}$)"
hdr = ["Feature"] + [nice(c) for c in cf.columns] + ["VIF"]
write("q3_coef", hdr, rows, "lrrrrr")

vm = read("q3_validation_metrics", index_col=0)
te = read("q3_test_metrics", index_col=0)
rows = [[tex_escape(i), pm(r["CV RMSE (USD)"]), usd(r["val MAE (USD)"]), usd(r["val RMSE (USD)"]), f3(r["val R2"]), usd(r["train RMSE (USD)"]),
         usd(te.loc[i, "RMSE (USD)"]), f3(te.loc[i, "R2"])] for i, r in vm.iterrows()]
write("q3_results", ["Model", "CV RMSE", "Val MAE", "Val RMSE", "Val $R^2$", "Train RMSE", "Test RMSE", "Test $R^2$"], rows, "lcrrrrrr")

lr_ = read("q3_largest_residuals", index_col=0).head(6)
rows = [[str(i), usd(r.actual), usd(r.predicted), usd(r.residual), usd(r.pred_Ridge), f"{r.median_income:.2f}", f"{int(r.housing_median_age)}",
         tex_escape(r.ocean_proximity)] for i, r in lr_.iterrows()]
write("q3_residuals", ["Row", "Actual", "RF pred.", "Residual", "Ridge pred.", "Income", "Age", "Proximity"], rows, "rrrrrrrl")

# ---------------------------------------------------------------- Q5
cv = read("q5_cv_comparison", index_col=0)
rows = [[i, r.family, pm(r.macro_f1), pm(r.pr_auc), pm(r.roc_auc), pm(r.threshold)] for i, r in cv.iterrows()]
write("q5_cv", ["Model", "Family", "Macro-F1", "PR-AUC", "ROC-AUC", "Threshold"], rows, "llcccc")

rs = read("q5_robustness_summary", index_col=0)
rows = [[i, f3(r.clean_macro_f1), f3(r["retained_noise (sev 1.0)"]), f3(r["retained_missing (sev 0.4)"]), f3(r["retained_noise (mean sev>0)"]),
         f3(r["retained_missing (mean sev>0)"]), f3(r.robustness_score)] for i, r in rs.iterrows()]
write("q5_robust", ["Model", "Clean Macro-F1", "Noise 1.0", "Missing 0.4", "Noise (mean)", "Missing (mean)", "Score"], rows, "lrrrrrr")

bt = read("q5_paired_bootstrap")
rows = []
for _, r in bt.iterrows():
    rows.append([r["source"], f"{r['model A']} -- {r['model B']}", f"{r['Δ macro-F1 (A−B)']:+.4f}",
                 f"[{r['95% CI low']:+.4f}, {r['95% CI high']:+.4f}]", f"{r['Δ PR-AUC (A−B)']:+.4f}",
                 f"[{r['PR-AUC CI low']:+.4f}, {r['PR-AUC CI high']:+.4f}]"])
write("q5_boot", ["Predictions", "A -- B", "$\\Delta$ Macro-F1", "95\\% CI", "$\\Delta$ PR-AUC", "95\\% CI"], rows, "llrcrc")

mc = read("q5_multicriteria", index_col=0)
crit = ["performance", "ranking", "robustness", "interpretability", "training_cost", "inference_cost", "simplicity"]
rows = [[i] + [f2(r[f"norm: {c}"]) for c in crit] + [f3(r["weighted score"]), str(int(r["rank"]))] for i, r in mc.iterrows()]
w = json.load(open(ROOT / "results" / "q5_frozen.json"))["base_weights"]
rows.append("MID")
rows.append(["Weight"] + [f2(w[c]) for c in crit] + ["", ""])
write("q5_mc", ["Model", "Perf.", "Rank.", "Robust.", "Interp.", "Train cost", "Inf.\\ cost", "Simpl.", "Score", "Rank"], rows, "lrrrrrrrrr")

ws = read("q5_weight_sampling_wins", index_col=0)
rows = [[i, f"{100*r.iloc[0]:.1f}\\%", f"{100*r.iloc[1]:.1f}\\%"] for i, r in ws.iterrows()]
write("q5_wins", ["Model", "Dirichlet around base", "Uniform on simplex"], rows, "lrr")

tm = read("q5_test_metrics", index_col=0)
rows = [[i + (" (selected)" if r.selected else ""), f"{r.threshold:.2f}", f3(r.macro_f1), tex_escape(r["macro_f1 95% CI"]), f3(r.accuracy),
         f3(r.precision_yes), f3(r.recall_yes), f3(r.roc_auc), f3(r.pr_auc), f3(r.val_macro_f1)] for i, r in tm.iterrows()]
write("q5_test", ["Model", "Thr.", "Macro-F1", "95\\% CI", "Acc.", "Prec.\\ yes", "Rec.\\ yes", "ROC-AUC", "PR-AUC", "Val Macro-F1"], rows,
      "lrrcrrrrrr")

print("written:", sorted(p.name for p in OUT.glob("*.tex")))
