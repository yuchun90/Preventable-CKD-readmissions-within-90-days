# CKD Preventable Admissions — ML Pipeline

Machine-learning pipeline for predicting preventable admissions in patients with chronic kidney disease (CKD). Target journal: JAMIA Open.

## Outcomes

**Outcome: readmission within 90 days.**

The data contains several outcome columns:

| Column | Meaning |
|---|---|
| `Outcome` | Primary outcome: readmission within 90 days. Hyperparameters are tuned on this column. |
| `Outcome_SID` | Outcome defined as an inpatient hospitalization (readmission), i.e. the event is observed in the inpatient data. |
| `Outcome_ED` | Outcome defined as an emergency department (ED) visit. |
| `Outcome_6m`, `Outcome_1y` | The same outcome as `Outcome`, but observed over a 6-month / 1-year window instead of 90 days. |

Hyperparameters are tuned **once**, on the primary `Outcome` column, and the resulting best parameters are shared by every outcome that is evaluated (`Outcome_SID`, `Outcome_ED`, `Outcome_6m`, `Outcome_1y`). Bootstrap evaluation is then run separately for each outcome column listed in `OUTCOME_COLS`.

## Architecture

```
src/ckd_pipeline/
├── config.py               # data paths, feature columns, race groups, outcome columns
├── metrics.py              # evaluation metrics (confusion-matrix metrics, bootstrap CI)
├── data_utils.py           # race-subgroup filtering (single interface)
├── models.py               # model definitions shared by tuning and evaluation; reads config/best_params
├── search_spaces.py        # Grid / Bayesian search spaces, number of seeds, CV folds
├── tune_common.py          # shared tuning helpers (split, standardizing pipeline, resumable runs)
├── tune_grid_search.py     # Grid Search tuning
├── tune_bayesian.py        # Bayesian (Optuna) tuning
├── select_best_params.py   # pick the best parameters from the tuning results
├── bootstrap_evaluation.py # core of the 100-split bootstrap evaluation
├── run_bootstrap.py        # main entry point
├── shap_analysis.py        # SHAP importance of the representative model of each algorithm
├── feature_names.py        # display names of the features (tables and figures)
├── multicollinearity.py    # VIF / correlation / condition-number diagnostics
├── make_tables.py          # paper-ready tables from the bootstrap confidence intervals
├── fairness.py             # subgroup metrics, each subgroup with its own Youden threshold
├── fairness_evaluation.py  # fairness evaluation over repeated splits + summary
└── run_fairness.py         # fairness entry point

config/best_params/         # best hyperparameters: <model>.json (shared); <outcome>/<model>.json overrides if present
tests/                      # unit tests
```

This replaces the original flat structure (`LGR_bootstrapping.py`, `RF_KNN_XGBoost_bootstrapping.py`, etc., each standalone with duplicated logic) with a single, testable, reusable pipeline.

## Installation

```bash
pip install -e ".[dev]"
```

## Data path

By default the pipeline reads `data/final_data.csv`. To point it elsewhere, set environment variables:

```bash
export CKD_PROJECT_ROOT=/path/to/project
export CKD_DATA_FILENAME=your_data_file.csv
```

The column used for tuning defaults to `Outcome`; override it with `CKD_TUNING_OUTCOME` if needed.

## Workflow: tune → select best parameters → bootstrap evaluation

```bash
# 1. Run both methods once on the primary Outcome column
#    (10 seeds x 4 models; resumable: re-running skips what is already done)
python -m ckd_pipeline.tune_grid_search
python -m ckd_pipeline.tune_bayesian

# 2. Pool both methods and all seeds; for each model take the run with the highest test AUROC
#    and write it to config/best_params/<model>.json.
#    The selection record is saved to results/tuning/selection_summary.csv
python -m ckd_pipeline.select_best_params

# 3. Bootstrap evaluation loads the shared parameters automatically
#    (<outcome>/<model>.json if present, else <model>.json, else the built-in defaults)
python -m ckd_pipeline.run_bootstrap

# Only some models / outcomes
python -m ckd_pipeline.run_bootstrap --models LogisticRegression RF --outcomes Outcome_SID Outcome_ED
```

Bootstrap results are written to `results/<today's date>/`; each row carries an `outcome` column, so results of different outcomes never overwrite or mix with each other.

Paper-ready tables (rows = outcome x model, columns = race group, cells = `mean (95% CI)`):

```bash
python -m ckd_pipeline.make_tables --input results/<date>/bootstrap_100splits_confidence_intervals.csv
```

This writes one csv per metric plus `all_metrics.csv` to a `tables/` folder next to the input file. Use `--metrics` to choose metrics and `--digits` for rounding.

Notes:

- Both tuning and evaluation standardize with `StandardScaler`. During tuning the scaler is part of the Pipeline and is fit inside each CV fold, so no validation-fold information leaks.
- Grid and Bayesian use the same protocol (full training set, 3-fold CV, roc_auc), so their results are directly comparable.
- Parameters that are not tuned (e.g. LR `solver`, `class_weight`) are defined only in `models.FIXED_PARAMS` and shared by tuning and evaluation; the json files store only tuned hyperparameters.
- Tuning results live in `results/tuning/` with a fixed, date-free path (resuming depends on it).
- If an outcome ever needs its own parameters, run `python -m ckd_pipeline.select_best_params --outcomes <outcome> --per-outcome` after tuning on that column.

## Fairness (race subgroup) evaluation

```bash
python -m ckd_pipeline.run_fairness [--models LogisticRegression RF] [--outcomes Outcome_SID]
```

Same splits, scaling and hyperparameters as the bootstrap evaluation, but every race subgroup (White, African American, Other, ALL) gets its **own Youden threshold**, so the results show how the model behaves on each group. How that threshold is computed is chosen with `--threshold-mode`:

| Mode | Threshold of a subgroup is computed on | Notes |
|---|---|---|
| `train_group` (default) | the training rows of that subgroup | no test information is used to pick the threshold |
| `test_group` | the test rows of that subgroup | same as `run_bootstrap`; optimistic because the threshold is tuned on the data it is evaluated on |
| `train_all` | the whole training set (one threshold for everyone) | the same decision rule for all groups; hides group differences |

If a subgroup contains a single class (so no threshold can be computed), the whole-training-set threshold is used and the `thr_source` column says `fallback_train_all`. Outputs: `fairness_100splits_results.csv` (one row per outcome / model / split / subgroup, including `thr` and `thr_source`) and `fairness_summary.csv` (mean, median, std and 95% CI per subgroup and metric) in `results/<today's date>/`.

## Adding or changing the evaluated outcomes

`OUTCOME_COLS` in `config.py` lists the outcome columns evaluated by `run_bootstrap`:

```python
OUTCOME_COLS = ["Outcome", "Outcome_SID", "Outcome_ED", "Outcome_6m", "Outcome_1y"]
```

Add a column name to predict another target. The `--outcomes` command-line option overrides the list temporarily.

## SHAP feature importance

```bash
pip install -e ".[shap]"
python -m ckd_pipeline.shap_analysis --results results/<date>/bootstrap_100splits_results.csv --outcome Outcome
```

For each model (default: LogisticRegression, RF, XGBoost) the script takes the bootstrap split whose AUROC is closest to the median (the representative split) and rebuilds exactly the model evaluated in that split: same partition (`random_state = split_id - 1`), same scaler and the same hyperparameters (`config/best_params`). It checks that the rebuilt model reproduces the AUROC logged in the bootstrap results (`matches_logged_auroc` in `representative_splits.csv`). SHAP values are computed on a sample of that split's test set (`--n-samples`, default 500) and written to `results/shap/`: beeswarm and bar plots per model, `shap_importance_<model>.csv`, `shap_comparison.csv` and a comparison figure.

SHAP values are exact by default; `--approximate` switches tree models to the faster Saabas approximation, which is not a Shapley value. The logistic-regression explainer uses the whole training set as its background. Tree models are processed in chunks with progress output; use `--n-samples 0` to explain every test row.

**Reading the comparison table.** The SHAP unit differs by model: log-odds for LogisticRegression and XGBoost, probability for RF. Absolute values are therefore not comparable across models; compare the feature ranking (or each feature's share of the total importance) instead.

## Multicollinearity diagnostics

```bash
python -m ckd_pipeline.multicollinearity --input path/to/x_train.csv [--output-dir results/multicollinearity]
```

Reports highly correlated feature pairs (|r| >= 0.8), VIF with an intercept (ok < 5, moderate < 10, severe >= 10, perfect collinearity = inf), and the condition number of the standardized features. Saves `vif.csv`, `high_corr_pairs.csv`, `correlation_matrix.png` and `vif_report.png` to the output folder (`--no-plots` skips the figures; the figures need `pip install -e ".[diagnostics]"`).

## Running the tests

```bash
pytest tests/ -v
```

## Methodological note

- No independent external test set is available (the sample size is too small to hold one out),
  so both tuning and evaluation use repeated random 80/20 splits of the same data
  (`random_state=i`, stratified by the outcome).
- Hyperparameters are tuned on seeds 0-9: for each seed, a grid search / Bayesian
  optimization is run with 3-fold CV on the 80% training part, and scored on the 20%
  held-out part. For each model, the parameter set from the seed and method with the
  highest held-out AUROC is selected (both methods and all seeds are pooled).
- The first 10 bootstrap evaluation splits use the same partitions as the tuning seeds, so
  the held-out rows used for selection overlap with the test rows of those splits when the
  evaluated outcome is the tuning outcome. The reported performance should therefore be
  interpreted as internal validation and may be slightly optimistic.

- The optimal threshold (Youden's J = TPR - FPR) is computed on each evaluated test set, so
  the `*_optimal` metrics describe the best achievable operating point on that data rather than
  a threshold fixed in advance. `tests/test_bootstrap_evaluation.py` checks that the logged
  threshold maximizes J.
- SHAP explains one representative split per model (AUROC closest to the median across the
  100 splits), not an average over splits. The number of explained rows (`--n-samples`) should be
  reported in the methods.

## Next steps

- [ ] Remove the old root-level files (`tuning.py`, `grid_search_tuning.py`, `bayesian_optimization.py`, old `models.py`) with `git rm` once the new pipeline is verified
- [ ] Remove the `legacy/` folder with `git rm` (replaced by `fairness.py`, `multicollinearity.py` and `shap_analysis.py`)
- [ ] (Backup option) Sensitivity analysis: recompute the bootstrap CIs excluding the first 10 splits (the ones that share partitions with the tuning seeds)
