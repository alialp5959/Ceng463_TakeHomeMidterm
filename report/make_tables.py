"""Builds the LaTeX tables used in the report (report/tables/*.tex) from results/tables/*.csv.

Run from the repository root after the notebooks:  python report/make_tables.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "report" / "tables"
OUT.mkdir(exist_ok=True)


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")


def write(name, header, rows, spec):
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [(r"\midrule" if row == "MID" else " & ".join(row) + r" \\") for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def r(name, **kw):
    return pd.read_csv(T / f"{name}.csv", **kw)


f3 = lambda v: f"{v:.3f}"

p = r("q1_partition_sizes", index_col=0)
write("q1_partitions", ["Partition", "Rows", "Yes", "Yes (\\%)"],
      [[i, f"{int(x.n_rows):,}", f"{int(x.n_yes):,}", f"{x.pct_yes:.2f}"] for i, x in p.iterrows()], "lrrr")

v = r("q2_validation_metrics")
write("q2_val", ["Model", "Threshold", "Acc.", "Macro-F1", "Prec.\\ no", "Rec.\\ no", "F1 no", "Prec.\\ yes", "Rec.\\ yes", "F1 yes",
                 "ROC-AUC", "PR-AUC"],
      [[esc(x.model), esc(x.threshold), f3(x.accuracy), f3(x.macro_f1), f3(x.precision_no), f3(x.recall_no), f3(x.f1_no),
        f3(x.precision_yes), f3(x.recall_yes), f3(x.f1_yes), f3(x.roc_auc), f3(x.pr_auc)] for _, x in v.iterrows()], "llrrrrrrrrrr")

a = r("q1_dataset_audit", index_col=0)
notes = {"job": "missing values", "education": "missing values", "default": "many missing, only 3 `yes'",
         "housing": "missing values", "loan": "missing values (same rows as housing)",
         "duration": "only known after the call $\\rightarrow$ removed", "pdays": "999 = never contacted before",
         "emp.var.rate": "very similar to euribor3m and nr.employed", "euribor3m": "very similar to emp.var.rate",
         "nr.employed": "very similar to emp.var.rate", "y": "target, 11.3\\% yes"}
write("audit", ["Column", "Type", "`unknown' values", "Comment"],
      [[esc(c), a.loc[c, "type"], f"{int(a.loc[c,'n_unknown']):,}" if a.loc[c, "n_unknown"] else "--", notes[c]] for c in notes], "llrl")

l = r("q1_leakage", index_col=0) if False else r("q1_leakage_demo", index_col=0)
lab = {"V   valid pipeline": "Correct: everything learned on training folds only",
       "L1  INVALID: preprocess+select on all rows": "Wrong: scaling + feature selection on all rows",
       "L3  INVALID: + duration (target leakage)": "Wrong: \\texttt{duration} included"}
write("leakage", ["Procedure", "CV ROC-AUC", "Validation ROC-AUC"],
      [[lab[i], l.loc[i, "cv_roc_auc"].split(" ")[0], f"{l.loc[i,'val_roc_auc']:.3f}"] for i in lab], "lcc")

b = r("q2_best_cv", index_col=0)
write("q2_settings", ["Model", "Chosen settings", "CV PR-AUC"],
      [[esc(i), esc(x["best hyperparameters"]), x["CV pr_auc"].split(" ")[0]] for i, x in b.iterrows()], "llc")

im = r("q2_imbalance_intervention")
im = im[im.model.isin(["LogReg", "kNN"])]
rows, prev = [], None
for _, x in im.iterrows():
    if prev and x.model != prev: rows.append("MID")
    rows.append([x.model if x.model != prev else "", esc(x.intervention), f"{x.val_accuracy:.3f}", f"{x.val_macro_f1:.3f}", f"{x.val_recall_yes:.3f}", f"{x.val_precision_yes:.3f}"])
    prev = x.model
write("q2_imbalance", ["Model", "Method", "Accuracy", "Macro-F1", "Recall (yes)", "Precision (yes)"], rows, "llrrrr")

ex = r("q2_error_examples")
ex = pd.concat([ex[ex.outcome == "FN"].head(5), ex[ex.outcome == "FP"].head(5)])
write("q2_examples", ["Error", "P(yes)", "Age", "Job", "Contact", "Month", "Previous outcome", "euribor3m"],
      [[x.outcome, f"{x.p_yes:.2f}", str(int(x.age)), esc(x.job), x.contact, x.month, x.poutcome, f"{x.euribor3m:.2f}"] for _, x in ex.iterrows()],
      "lrrllllr")

v = r("q3_validation_metrics", index_col=0); t = r("q3_test_metrics", index_col=0)
write("q3_results", ["Model", "Val MAE", "Val RMSE", "Val $R^2$", "Test RMSE", "Test $R^2$"],
      [[esc(i), f"{x['val MAE (USD)']:,.0f}", f"{x['val RMSE (USD)']:,.0f}", f"{x['val R2']:.3f}", f"{t.loc[i,'RMSE (USD)']:,.0f}", f"{t.loc[i,'R2']:.3f}"]
       for i, x in v.iterrows()], "lrrrrr")

c = r("q3_coefficients", index_col=0)
cols = [c.columns[0], c.columns[1], c.columns[3]]
write("q3_coef", ["Feature", "Linear regression", "Ridge", "Lasso (strong penalty)"],
      [[esc(f)] + [f"{c.loc[f, k]:,.0f}" for k in cols] for f in ["median_income", "total_rooms", "total_bedrooms", "population", "households"]], "lrrr")

g = r("q3_largest_residuals", index_col=0).head(5)
write("q3_residuals", ["Actual (USD)", "Predicted (USD)", "Error (USD)", "Income", "Location"],
      [[f"{x.actual:,.0f}", f"{x.predicted:,.0f}", f"{x.residual:,.0f}", f"{x.median_income:.2f}", esc(x.ocean_proximity)] for _, x in g.iterrows()], "rrrrl")

pt = r("q4_small_tree_paths", index_col=0)
write("q4_paths", ["Path", "Rule", "Prediction", "Train rows", "Train \\% yes", "Val \\% yes"],
      [[str(i), esc(x.rule).replace("  AND  ", " and "), x.prediction, f"{int(x.train_n):,}", f"{x.train_pct_yes:.1f}", f"{x.val_pct_yes:.1f}"] for i, x in pt.iterrows()],
      "rp{8.5cm}lrrr")

f = r("q4_final_cv", index_col=0); vv = r("q4_validation_metrics"); vt = vv[vv.threshold.str.startswith("tuned")].set_index("model")
write("q4_compare", ["Model", "CV PR-AUC", "Val Macro-F1", "Val accuracy", "Training time (s)", "Inference (ms / 1,000 rows)"],
      [[esc(i), x["CV pr_auc"].split(" ")[0], f"{vt.loc[i,'macro_f1']:.3f}", f"{vt.loc[i,'accuracy']:.3f}", f"{vt.loc[i,'train_time_s']:.2f}",
        f"{vt.loc[i,'inference_ms_per_1k_rows']:.1f}"] for i, x in f.iterrows()], "lccccc")

q = r("q5_cv_comparison", index_col=0)
write("q5_cv", ["Model", "Macro-F1 (mean $\\pm$ std)", "PR-AUC (mean $\\pm$ std)"],
      [[i, esc(x.macro_f1), esc(x.pr_auc)] for i, x in q.iterrows()], "lcc")

m = r("q5_multicriteria", index_col=0)
w = json.load(open(T.parent / "q5_frozen.json"))["base_weights"]
crit = [("performance", "Macro-F1"), ("ranking", "PR-AUC"), ("robustness", "Robustness"), ("interpretability", "Interpret."),
        ("training_cost", "Train time"), ("inference_cost", "Pred.\\ time"), ("simplicity", "Simplicity")]
rows = [[i] + [f"{x['norm: '+k]:.3f}" for k, _ in crit] + [f"{sum(round(x['norm: '+k],3)*w[k] for k,_ in crit):.3f}"] for i, x in m.iterrows()]
rows += ["MID", ["Weight"] + [f"{w[k]:.2f}" for k, _ in crit] + ["1.00"]]
write("q5_mc", ["Model"] + [h for _, h in crit] + ["Total"], rows, "lrrrrrrrr")
raw = [("raw: performance", "CV Macro-F1", "{:.4f}"), ("raw: ranking", "CV PR-AUC", "{:.4f}"), ("raw: robustness", "Robustness", "{:.3f}"),
       ("raw: interpretability", "Interpret.\\ (1--5)", "{:.0f}"), ("raw: training_cost", "Train time (s)", "{:.1f}"),
       ("raw: inference_cost", "Pred.\\ (ms/1k)", "{:.1f}"), ("raw: simplicity", "Simplicity (1--5)", "{:.0f}")]
write("q5_raw", ["Model"] + [h for _, h, _ in raw], [[i] + [f.format(x[k]) for k, _, f in raw] for i, x in m.iterrows()], "lrrrrrrr")
sens = r("q5_sensitivity"); sm = sens[sens.normalization == "minmax"]
nice = {"performance": "Macro-F1", "ranking": "PR-AUC", "robustness": "Robustness", "interpretability": "Interpretability",
        "training_cost": "Training time", "inference_cost": "Prediction time", "simplicity": "Simplicity"}
rows = []
for k in nice:
    lo = sm[sm.analysis == f"{k} weight x0.5"].iloc[0]; hi = sm[sm.analysis == f"{k} weight x1.5"].iloc[0]
    rows.append([nice[k], lo.winner, hi.winner])
write("q5_sens", ["Weight changed", "Winner with weight $\\times$0.5", "Winner with weight $\\times$1.5"], rows, "lll")
sc = {"scenario: performance only": "Only Macro-F1", "scenario: performance + ranking": "Macro-F1 + PR-AUC (equal)",
      "scenario: deployment (cost + robustness)": "Deployment (robustness 0.3, costs 0.3, perf.\\ 0.3, simpl.\\ 0.1)",
      "scenario: regulated / explainability": "Explainability (interpret.\\ 0.4, simpl.\\ 0.2, perf.\\ 0.3, robust.\\ 0.1)",
      "scenario: equal weights": "All seven criteria equal"}
rows = []
for k, lab in sc.items():
    a_ = sens[(sens.analysis == k) & (sens.normalization == "minmax")].iloc[0]; b_ = sens[(sens.analysis == k) & (sens.normalization == "ratio")].iloc[0]
    rows.append([lab, a_.winner, b_.winner])
write("q5_scen", ["Scenario", "Winner (min--max)", "Winner (ratio to best)"], rows, "lll")
ws = r("q5_weight_sampling_wins", index_col=0)
write("q5_wins", ["Model", "Random weights near mine", "Fully random weights"],
      [[i, f"{100*x.iloc[0]:.1f}\\%", f"{100*x.iloc[1]:.1f}\\%"] for i, x in ws.iterrows()], "lrr")

te = r("q5_test_metrics", index_col=0)
write("q5_test", ["Model", "Macro-F1", "Accuracy", "Precision (yes)", "Recall (yes)", "PR-AUC"],
      [[i + (" (selected)" if x.selected else ""), f"{x.macro_f1:.3f}", f"{x.accuracy:.3f}", f"{x.precision_yes:.3f}", f"{x.recall_yes:.3f}", f"{x.pr_auc:.3f}"]
       for i, x in te.iterrows()], "lrrrrr")
print(sorted(p.name for p in OUT.glob("*.tex")))
