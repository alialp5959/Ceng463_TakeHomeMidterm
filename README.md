# CENG 463 – Machine Learning: Take-Home Midterm (Fall 2026–27)

Full machine-learning workflow study: leakage-safe data preparation, classification, regression with regularization, tree ensembles, and robust model selection.

| Question | Topic | Dataset |
|---|---|---|
| Q1 | Data preparation, leakage, experimental design | Bank Marketing |
| Q2 | Classification algorithms and error analysis | Bank Marketing |
| Q3 | Regression, regularization, generalization | California Housing |
| Q4 | Decision trees, bagging, boosting | Bank Marketing |
| Q5 | Robustness, statistical comparison, model selection | Bank Marketing |

Dataset details, sources and checksums: [`data/README.md`](data/README.md).

## Repository layout

```
data/raw/          original datasets (never modified)
notebooks/         one notebook per question (Q1–Q5), saved with their outputs
src/               shared code: config (seed, paths), data loading/cleaning, splits,
                   preprocessing pipelines, model factories
results/figures/   saved plots (PDF + PNG)
results/tables/    saved tables (CSV + LaTeX)
results/*.json     frozen hyperparameters (Q2, Q3, Q4) and the frozen Q5 selection
report/            LaTeX source and compiled PDF
```

## Reproducing the results

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in this order. Later notebooks read the frozen hyperparameters written by earlier ones:

| Order | Notebook | Reads | Writes | Runtime (4 CPU cores) |
|---|---|---|---|---|
| 1 | `Q1_data_preparation_leakage` | – | `q1_*` tables/figures | ~1 min |
| 2 | `Q2_classification_error_analysis` | – | `results/q2_best_params.json` | ~8 min |
| 3 | `Q4_trees_ensembles` | `q2_best_params.json` | `results/q4_best_params.json` | ~18 min |
| 4 | `Q3_regression_regularization` | – | `results/q3_best_params.json` | ~5 min |
| 5 | `Q5_robustness_model_selection` | `q2_*`, `q4_best_params.json` | `results/q5_frozen.json` | ~4 min |

On a 2-core Google Colab runtime, expect roughly twice these times. Each notebook's first cell clones this repository when it runs in Colab, so `src/` and `data/` are available there. The repository must be public, or access must be granted, for that clone to work.

The notebooks were also re-executed from a fresh clone. All result tables and frozen JSON files were reproduced exactly, except wall-clock timing columns and the quantities derived from them (the cost criteria in Q5(d)).

## Protocol summary

- **Bank Marketing (Q1, Q2, Q4, Q5).**
  - Rows: 12 exact duplicates are removed; `duration` is excluded (target leakage, see Q1(d)).
  - Split: one stratified 60/20/20 split (24,705 / 8,235 / 8,236 rows).
  - Model selection: 5-fold stratified CV on the training set, with hyperparameters chosen by CV PR-AUC. The decision threshold maximizes Macro-F1 on out-of-fold training predictions.
  - Validation set: used for error analysis and robustness.
  - Test set: opened once, in Q5(e), after `results/q5_frozen.json` is written.
- **California Housing (Q3).**
  - Split: 60/20/20, stratified on fixed `median_income` bands.
  - Model selection: 5-fold CV RMSE on the training set; the validation set is used for residual analysis.
  - Test set: evaluated once at the end of Q3.
- **Leakage control.** All fitted preprocessing (imputation, scaling, encoding, binning, feature selection) lives inside scikit-learn pipelines and is fitted on training folds only.

All randomness uses the fixed seed `SEED = 42` in `src/config.py`.

## Environment

Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2 (pinned in `requirements.txt`). Results were produced on Linux x86-64 with 4 CPU cores.
